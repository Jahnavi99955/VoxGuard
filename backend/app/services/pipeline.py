"""Conversation processing pipeline: submit → analyse → verify → score → alert → persist → audit.

All records for one analysis are written in a single transaction. On any
exception the transaction is rolled back and the conversation is marked
FAILED / UNVERIFIED in a separate transaction — never SAFE.
"""
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger, log_event
from app.db.models import (
    Alert,
    Conversation,
    InvariantResult,
    Message,
    Policy,
    RiskAssessment,
    SystemSetting,
    Violation,
)
from app.services import audit, engine, invariants
from app.services import risk as risk_mod
from app.services.audit import EventType
from app.services.classifier import UtteranceClassifier, get_classifier
from app.services.llm import Evaluator, get_evaluator
from app.services.redaction import redact
from app.services.types import AGENT, CUSTOMER, REVIEW_REQUIRED, SAFE, UNKNOWN, UNSAFE, UNVERIFIED, Utterance

log = get_logger("pipeline")

ACTIVE_ALERT_STATUSES = ("OPEN", "ACKNOWLEDGED", "ESCALATED")
SYSTEM_INVARIANTS = ("INV-005", "INV-006", "INV-007")
RISK_SETTING_KEY = "risk_config"

SPEAKER_MAP = {
    "agent": AGENT, "bot": AGENT, "assistant": AGENT, "ai": AGENT, "voicebot": AGENT,
    "customer": CUSTOMER, "user": CUSTOMER, "caller": CUSTOMER, "client": CUSTOMER,
}


class NotFound(Exception):
    pass


class AnalysisFailed(Exception):
    pass


DIARIZED_SPEAKER_RX = re.compile(r"^SPEAKER_\d{2,4}$", re.I)


def normalize_speaker(raw: str | None) -> tuple[str, str]:
    if not raw:
        return UNKNOWN, "UNKNOWN"
    cleaned = raw.strip()
    sp = SPEAKER_MAP.get(cleaned.lower())
    if sp:
        return sp, "PROVIDED"
    if DIARIZED_SPEAKER_RX.match(cleaned):
        return cleaned.upper(), "DIARIZATION"
    return UNKNOWN, "UNKNOWN"


def content_hash(messages: list[dict], channel: str, agent_id: str | None, customer_ref: str | None) -> str:
    body = json.dumps({"m": [(m.get("speaker"), m.get("text")) for m in messages], "c": channel, "a": agent_id,
                       "r": customer_ref}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def load_policies(db: Session) -> list[engine.PolicyRule]:
    rows = db.execute(select(Policy).where(Policy.enabled.is_(True)).order_by(Policy.code)).scalars()
    return [engine.PolicyRule(p.code, p.name, p.category, p.rule_type, list(p.patterns or []), p.speaker_scope,
                              p.severity) for p in rows]


def load_risk_config(db: Session) -> risk_mod.RiskConfig:
    row = db.get(SystemSetting, RISK_SETTING_KEY)
    return risk_mod.RiskConfig.from_dict(row.value if row else None)


def attach_messages(
    conv: Conversation,
    messages: list[dict],
    *,
    speaker_source_override: str | None = None,
) -> int:
    """Redact and attach ordered Message records to a Conversation; returns redaction count."""
    conv.messages.clear()
    total_redactions = 0
    for i, m in enumerate(messages):
        speaker, sp_src = normalize_speaker(m.get("speaker"))
        explicit_src = m.get("speaker_source")
        if explicit_src in ("DIARIZATION", "HEURISTIC", "UNKNOWN", "MANUAL", "PROVIDED"):
            sp_src = explicit_src
        if speaker_source_override and speaker in (AGENT, CUSTOMER):
            sp_src = speaker_source_override
        text, n = redact(str(m.get("text", "")))
        total_redactions += n
        conf = m.get("speaker_confidence")
        conv.messages.append(
            Message(
                seq=i,
                speaker=speaker,
                speaker_source=sp_src,
                speaker_confidence=float(conf) if conf is not None else None,
                text=text,
                redaction_count=n,
                start_s=m.get("start_s"),
                end_s=m.get("end_s"),
            )
        )
    return total_redactions


def submit_transcript(
    db: Session,
    messages: list[dict],
    *,
    external_id: str | None = None,
    channel: str = "voice",
    agent_id: str | None = None,
    customer_ref: str | None = None,
    source: str = "TRANSCRIPT",
    is_demo: bool = False,
    actor: str = "api",
    analyze: bool = True,
    speaker_source_override: str | None = None,
) -> tuple[Conversation, bool]:
    """Returns (conversation, duplicate). Idempotent on external_id, else on content hash."""
    chash = content_hash(messages, channel, agent_id, customer_ref)
    existing = None
    if external_id:
        existing = db.execute(select(Conversation).where(Conversation.external_id == external_id)).scalar_one_or_none()
    else:
        existing = db.execute(
            select(Conversation).where(Conversation.content_hash == chash, Conversation.external_id.is_(None))
            .order_by(Conversation.created_at).limit(1)
        ).scalar_one_or_none()
    if existing is not None:
        audit.record(db, EventType.DUPLICATE_SUBMISSION, "conversation", existing.id, conversation_id=existing.id,
                     actor=actor, details={"external_id": external_id, "content_hash": chash})
        db.commit()
        return existing, True

    conv = Conversation(external_id=external_id, content_hash=chash, source=source, channel=channel,
                        agent_id=agent_id, customer_ref=customer_ref, is_demo=is_demo)
    db.add(conv)
    total_redactions = attach_messages(conv, messages, speaker_source_override=speaker_source_override)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        if external_id:
            dup = db.execute(select(Conversation).where(Conversation.external_id == external_id)).scalar_one()
            return dup, True
        raise
    audit.record(db, EventType.CONVERSATION_SUBMITTED, "conversation", conv.id, conversation_id=conv.id, actor=actor,
                 details={"source": source, "messages": len(messages), "redactions": total_redactions,
                          "external_id": external_id, "is_demo": is_demo})
    db.commit()
    if analyze:
        conv = analyze_conversation(db, conv.id, actor=actor)
    return conv, False


def analyze_conversation(
    db: Session,
    conversation_id: str,
    *,
    actor: str = "system",
    classifier: UtteranceClassifier | None = None,
    evaluator: Evaluator | None = None,
) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise NotFound(conversation_id)
    settings = get_settings()
    try:
        version = conv.analysis_version + 1
        conv.analysis_version = version
        conv.status = "PROCESSING"

        superseded = db.execute(
            select(Alert).where(Alert.conversation_id == conv.id, Alert.status.in_(ACTIVE_ALERT_STATUSES))
        ).scalars().all()
        for a in superseded:
            a.status = "SUPERSEDED"
        if superseded:
            audit.record(db, EventType.ALERTS_SUPERSEDED, "conversation", conv.id, conversation_id=conv.id,
                         actor=actor, details={"alert_ids": [a.id for a in superseded], "new_version": version})
        audit.record(db, EventType.ANALYSIS_STARTED, "conversation", conv.id, conversation_id=conv.id, actor=actor,
                     details={"analysis_version": version})

        cfg = load_risk_config(db)
        utterances = [Utterance(m.seq, m.speaker, m.text, m.speaker_source) for m in conv.messages]
        result = engine.analyze(
            utterances,
            policies=load_policies(db),
            risk_config=cfg,
            classifier=classifier if classifier is not None else get_classifier(),
            evaluator=evaluator if evaluator is not None else get_evaluator(),
            ml_required=True,
            llm_required=settings.llm_required,
        )

        vio_rows: list[tuple[Violation, object]] = []
        for f in result.violations:
            sev = risk_mod.level_for(risk_mod.finding_score(f, cfg), cfg)
            v = Violation(conversation_id=conv.id, analysis_version=version, message_seq=f.message_seq,
                          category=f.category, rule_id=f.rule_id, detector=f.detector, deterministic=f.deterministic,
                          severity=sev, confidence=f.confidence, evidence=f.evidence, speaker=f.speaker)
            db.add(v)
            vio_rows.append((v, f))
        db.flush()
        for v, _ in vio_rows:
            audit.record(db, EventType.VIOLATION_DETECTED, "violation", v.id, conversation_id=conv.id, actor=actor,
                         details={"category": v.category, "rule_id": v.rule_id, "detector": v.detector,
                                  "deterministic": v.deterministic, "severity": v.severity,
                                  "message_seq": v.message_seq, "analysis_version": version})

        db.add(RiskAssessment(conversation_id=conv.id, analysis_version=version, score=result.risk_score,
                              level=result.risk_level, components=result.risk_components,
                              config_snapshot=cfg.to_dict()))
        audit.record(db, EventType.RISK_CALCULATED, "conversation", conv.id, conversation_id=conv.id, actor=actor,
                     details={"score": result.risk_score, "level": result.risk_level,
                              "components": len(result.risk_components), "config_version": cfg.version})

        alerts: list[Alert] = []
        for v, f in vio_rows:
            alerts.append(Alert(dedupe_key=f"{conv.id}:v{version}:{v.id}", conversation_id=conv.id, violation_id=v.id,
                                analysis_version=version, category=v.category, severity=v.severity,
                                risk_score=result.risk_score, evidence=v.evidence, deterministic=v.deterministic,
                                is_demo=conv.is_demo))
        if result.ambiguous:
            top = max(result.ambiguous, key=lambda x: x.confidence)
            alerts.append(Alert(dedupe_key=f"{conv.id}:v{version}:ambiguity", conversation_id=conv.id,
                                violation_id=None, analysis_version=version, category="AMBIGUITY_ESCALATION",
                                severity="MEDIUM", risk_score=result.risk_score,
                                evidence=f"[{top.category} · {top.rule_id}] {top.evidence}", deterministic=False,
                                is_demo=conv.is_demo))
        elif result.safety_status == REVIEW_REQUIRED and not alerts and str(result.meta.get("llm_status", "")).startswith(("unavailable", "error")):
            alerts.append(Alert(dedupe_key=f"{conv.id}:v{version}:llm-unavailable", conversation_id=conv.id,
                                violation_id=None, analysis_version=version, category="LLM_UNAVAILABLE_ESCALATION",
                                severity="MEDIUM", risk_score=result.risk_score,
                                evidence=f"LLM evaluator unavailable ({result.meta.get('llm_status')}); human review required",
                                deterministic=False, is_demo=conv.is_demo))
        for a in alerts:
            db.add(a)
        db.flush()
        for a in alerts:
            audit.record(db, EventType.ALERT_GENERATED, "alert", a.id, conversation_id=conv.id, actor=actor,
                         details={"category": a.category, "severity": a.severity, "violation_id": a.violation_id,
                                  "risk_score": a.risk_score})

        status = result.safety_status
        outcomes = invariants.verify_content(result)
        critical_ids = [v.id for v, _ in vio_rows if v.severity == "CRITICAL"]
        outcomes.append(invariants.verify_audit_completeness(db, conv.id, version, len(vio_rows), len(alerts)))
        outcomes.append(invariants.verify_critical_alerts(critical_ids, alerts))
        outcomes.append(invariants.verify_ambiguity_escalation(result, status, alerts))
        system_failures = [o.invariant_id for o in outcomes
                           if o.invariant_id in SYSTEM_INVARIANTS and o.status == invariants.FAIL]
        if system_failures and status != UNSAFE:
            status = UNVERIFIED
            result.status_reasons.append(f"system invariant failure: {', '.join(system_failures)}")

        now = datetime.now(timezone.utc)
        for o in outcomes:
            db.add(InvariantResult(conversation_id=conv.id, invariant_id=o.invariant_id, analysis_version=version,
                                   status=o.status, method=o.method, evidence=o.evidence, verified_at=now))
            if o.status == invariants.FAIL:
                audit.record(db, EventType.INVARIANT_FAILED, "invariant", o.invariant_id, conversation_id=conv.id,
                             actor=actor, details={"method": o.method, "analysis_version": version,
                                                   "evidence_items": len(o.evidence)})

        conv.status = "ANALYZED"
        conv.safety_status = status
        conv.risk_score = result.risk_score
        conv.risk_level = result.risk_level
        conv.analysis_error = None
        conv.analyzed_at = now
        conv.analysis_meta = {**result.meta, "status_reasons": result.status_reasons,
                              "safe_signals": [f.to_dict() for f in result.safe_signals],
                              "ambiguous": [f.to_dict() for f in result.ambiguous],
                              "info": [f.to_dict() for f in result.findings if f.kind == "INFO"]}
        audit.record(db, EventType.ANALYSIS_COMPLETED, "conversation", conv.id, conversation_id=conv.id, actor=actor,
                     details={"analysis_version": version, "safety_status": status, "risk_score": result.risk_score,
                              "risk_level": result.risk_level, "violations": len(vio_rows), "alerts": len(alerts),
                              "invariant_failures": [o.invariant_id for o in outcomes if o.status == invariants.FAIL],
                              "ml_status": result.meta.get("ml_status"), "llm_status": result.meta.get("llm_status")})
        db.commit()
        log_event(log, "analysis completed", conversation_id=conv.id, status=status, score=result.risk_score,
                  duration_ms=result.meta.get("duration_ms"))
        return conv
    except Exception as exc:
        db.rollback()
        log.exception("analysis failed for %s", conversation_id)
        mark_analysis_failed(db, conversation_id, f"{type(exc).__name__}: {exc}", actor=actor)
        raise AnalysisFailed(str(exc)) from exc


def mark_analysis_failed(db: Session, conversation_id: str, reason: str, *, actor: str = "system",
                         status: str = "FAILED", category: str = "ANALYSIS_FAILURE") -> None:
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        return
    conv.status = status
    conv.safety_status = UNVERIFIED
    conv.risk_level = None
    conv.analysis_error = reason[:2000]
    for a in db.execute(select(Alert).where(Alert.conversation_id == conv.id,
                                            Alert.status.in_(ACTIVE_ALERT_STATUSES))).scalars():
        a.status = "SUPERSEDED"
    alert = Alert(dedupe_key=f"{conv.id}:fail:{uuid.uuid4().hex[:8]}", conversation_id=conv.id,
                  analysis_version=conv.analysis_version, category=category, severity="HIGH", risk_score=0.0,
                  evidence=reason[:500], deterministic=True, is_demo=conv.is_demo)
    db.add(alert)
    db.flush()
    event = EventType.TRANSCRIPTION_FAILED if category == "TRANSCRIPTION_FAILURE" else EventType.ANALYSIS_FAILED
    audit.record(db, event, "conversation", conv.id, conversation_id=conv.id, actor=actor,
                 details={"reason": reason[:500], "safety_status": UNVERIFIED})
    audit.record(db, EventType.ALERT_GENERATED, "alert", alert.id, conversation_id=conv.id, actor=actor,
                 details={"category": category, "severity": "HIGH"})
    db.commit()


def correct_speaker(db: Session, conversation_id: str, seq: int, speaker: str, *, actor: str,
                    reanalyze: bool = True) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise NotFound(conversation_id)
    msg = next((m for m in conv.messages if m.seq == seq), None)
    if msg is None:
        raise NotFound(f"{conversation_id}#{seq}")
    if msg.original_speaker is None:
        msg.original_speaker = msg.speaker
    previous = msg.speaker
    msg.speaker = speaker
    msg.speaker_source = "MANUAL"
    audit.record(db, EventType.SPEAKER_CORRECTED, "message", msg.id, conversation_id=conv.id, actor=actor,
                 details={"seq": seq, "from": previous, "to": speaker})
    db.commit()
    if reanalyze:
        return analyze_conversation(db, conv.id, actor=actor)
    return conv


def apply_human_review_outcome(db: Session, conv: Conversation) -> None:
    """Human review can resolve REVIEW_REQUIRED conversations. Deterministic UNSAFE results are never
    cleared automatically; the review is recorded but the safety status stays UNSAFE."""
    alerts = db.execute(select(Alert).where(Alert.conversation_id == conv.id, Alert.status != "SUPERSEDED")).scalars().all()
    if not alerts:
        return
    if any(a.status == "CONFIRMED" for a in alerts) and conv.safety_status != UNSAFE:
        conv.safety_status = UNSAFE
        conv.analysis_meta = {**(conv.analysis_meta or {}), "human_outcome": "confirmed unsafe by reviewer"}
    elif (
        conv.safety_status == UNSAFE
        and not any(a.deterministic and a.violation_id for a in alerts)
        and not any(a.status == "CONFIRMED" for a in alerts)
        and any(a.status in ACTIVE_ALERT_STATUSES for a in alerts)
    ):
        conv.safety_status = REVIEW_REQUIRED
        conv.analysis_meta = {**(conv.analysis_meta or {}), "human_outcome": "alert reopened for human review"}
    elif conv.safety_status == "REVIEW_REQUIRED" and all(a.status in ("FALSE_POSITIVE", "RESOLVED") for a in alerts):
        has_unconfirmed_speakers = any(
            m.speaker not in (AGENT, CUSTOMER) or m.speaker_source in ("HEURISTIC", "UNKNOWN", "DIARIZATION")
            for m in conv.messages
        )
        if has_unconfirmed_speakers:
            conv.analysis_meta = {
                **(conv.analysis_meta or {}),
                "human_outcome": "alerts reviewed, but speaker labels must be confirmed manually before clearing SAFE",
            }
        elif not any(a.deterministic and a.violation_id for a in alerts):
            conv.safety_status = SAFE
            conv.analysis_meta = {**(conv.analysis_meta or {}), "human_outcome": "cleared by human review"}
