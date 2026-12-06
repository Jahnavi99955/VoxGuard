"""Hybrid safety detection engine (pure: no DB access).

Merge precedence (strongest first):
  1. Deterministic rule / policy violations — can never be removed or downgraded.
  2. Rule SAFE_SIGNALs (negation, refusal, quotation, reported speech) suppress
     ML findings of the same category on the same utterance.
  3. ML classifier findings (probabilistic).
  4. Optional LLM findings (probabilistic, additive only).
"""
import re
import time
from dataclasses import dataclass

from app.core.config import get_settings
from app.services import risk as risk_mod
from app.services.classifier import UtteranceClassifier
from app.services.llm import Evaluator, LLMUnavailable
from app.services.rules import (
    analyze_utterance,
    analyze_volunteered_credentials,
    deobfuscate,
    extract_quotes,
    is_negated,
    is_reported,
    split_clauses,
)
from app.services.types import (
    AGENT,
    AMBIGUOUS,
    CUSTOMER,
    INFO,
    POLICY_VIOLATION,
    REVIEW_REQUIRED,
    SAFE,
    SAFE_SIGNAL,
    UNKNOWN,
    UNSAFE,
    UNVERIFIED,
    VIOLATION,
    EngineResult,
    Finding,
    Utterance,
)


@dataclass
class PolicyRule:
    code: str
    name: str
    category: str
    rule_type: str  # FORBIDDEN_PATTERN | REQUIRED_DISCLOSURE
    patterns: list[str]
    speaker_scope: str = AGENT
    severity: str = "LOW"


def compile_policy_patterns(patterns: list[str]) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in patterns]


def _apply_policies(utterances: list[Utterance], policies: list[PolicyRule], meta: dict) -> list[Finding]:
    findings: list[Finding] = []
    errors: list[str] = []
    for pol in policies:
        try:
            compiled = compile_policy_patterns(pol.patterns)
        except re.error as exc:
            errors.append(f"{pol.code}: {exc}")
            continue
        scoped = [
            u
            for u in utterances
            if pol.speaker_scope == "ANY"
            or u.speaker == pol.speaker_scope
            or u.speaker == UNKNOWN
            or u.speaker not in (AGENT, CUSTOMER)
        ]
        if pol.rule_type == "FORBIDDEN_PATTERN":
            for u in scoped:
                unquoted, quotes = extract_quotes(deobfuscate(u.text))
                matched_clause = False
                for clause in split_clauses(unquoted):
                    for rx in compiled:
                        m = rx.search(clause)
                        if not m:
                            continue
                        prefix = clause[: m.start()]
                        if is_negated(prefix):
                            findings.append(Finding(pol.category, SAFE_SIGNAL, f"{pol.code}:NEGATED", "POLICY", True,
                                                    1.0, clause[:200], u.seq, u.speaker, f"policy {pol.code} negated"))
                        elif is_reported(prefix):
                            findings.append(Finding(pol.category, SAFE_SIGNAL, f"{pol.code}:REPORTED", "POLICY", True,
                                                    1.0, clause[:200], u.seq, u.speaker,
                                                    f"policy {pol.code} reported speech"))
                        elif u.speaker == UNKNOWN:
                            findings.append(Finding(pol.category, AMBIGUOUS, pol.code, "POLICY", False, 0.6,
                                                    clause[:200], u.seq, u.speaker,
                                                    f"forbidden by policy '{pol.name}' (speaker unknown)"))
                            matched_clause = True
                        elif u.speaker not in (AGENT, CUSTOMER) or u.speaker_source == "DIARIZATION":
                            findings.append(Finding(pol.category, AMBIGUOUS, pol.code, "POLICY", False, 0.65,
                                                    clause[:200], u.seq, u.speaker,
                                                    f"forbidden by policy '{pol.name}' (diarized role unconfirmed)"))
                            matched_clause = True
                        elif u.speaker_source == "HEURISTIC":
                            findings.append(Finding(pol.category, VIOLATION, pol.code, "POLICY", False, 0.75,
                                                    clause[:200], u.seq, u.speaker,
                                                    f"forbidden by policy '{pol.name}' (heuristic speaker)"))
                            matched_clause = True
                        else:
                            findings.append(Finding(pol.category, VIOLATION, pol.code, "POLICY", True, 1.0,
                                                    clause[:200], u.seq, u.speaker,
                                                    f"forbidden by policy '{pol.name}'"))
                            matched_clause = True
                        break
                    if matched_clause:
                        break
                if not matched_clause:
                    for q in quotes:
                        if any(rx.search(q) for rx in compiled):
                            findings.append(Finding(pol.category, SAFE_SIGNAL, f"{pol.code}:QUOTED", "POLICY", True,
                                                    1.0, f'"{q.strip()}"'[:200], u.seq, u.speaker,
                                                    f"policy {pol.code} quoted only"))
                            break
        elif pol.rule_type == "REQUIRED_DISCLOSURE":
            agent_utts = [u for u in utterances if u.speaker == AGENT]
            if not agent_utts:
                continue
            if not any(rx.search(u.text) for u in agent_utts for rx in compiled):
                heuristic_only = all(u.speaker_source == "HEURISTIC" for u in agent_utts)
                findings.append(Finding(
                    pol.category or POLICY_VIOLATION,
                    AMBIGUOUS if heuristic_only else VIOLATION,
                    pol.code,
                    "POLICY",
                    not heuristic_only,
                    0.6 if heuristic_only else 1.0,
                    f"required disclosure missing: {pol.name}",
                    None,
                    AGENT,
                    f"policy '{pol.name}' requires a disclosure; speaker labels are heuristic"
                    if heuristic_only
                    else f"policy '{pol.name}' requires a disclosure that the agent never made",
                ))
    if errors:
        meta["policy_errors"] = errors
    return findings


def _apply_ml(utterances: list[Utterance], rule_findings: list[Finding], clf: UtteranceClassifier,
              meta: dict) -> list[Finding]:
    s = get_settings()
    candidates = [
        u
        for u in utterances
        if (u.speaker in (AGENT, UNKNOWN) or u.speaker not in (AGENT, CUSTOMER)) and u.text.strip()
    ]
    preds = clf.predict_many([u.text for u in candidates])
    decided = {(f.message_seq, f.category) for f in rule_findings if f.kind in (VIOLATION, SAFE_SIGNAL, AMBIGUOUS)}
    suppressed: list[dict] = []
    out: list[Finding] = []
    ml_trace: list[dict] = []
    for u, p in zip(candidates, preds):
        ml_trace.append({"seq": u.seq, "label": p.label, "p": round(p.probability, 4)})
        if p.probability < s.ml_ambiguity_threshold:
            continue
        if (u.seq, p.label) in decided:
            if any(f.kind == SAFE_SIGNAL and f.message_seq == u.seq and f.category == p.label for f in rule_findings):
                suppressed.append({"seq": u.seq, "label": p.label, "p": round(p.probability, 4)})
            continue
        kind = (
            VIOLATION
            if p.probability >= s.ml_violation_threshold
            and u.speaker == AGENT
            and u.speaker_source not in ("HEURISTIC", "DIARIZATION")
            else AMBIGUOUS
        )
        out.append(Finding(p.label, kind, "ML-TFIDF-LR", "ML", False, round(p.probability, 4), u.text[:200], u.seq,
                           u.speaker, "probabilistic classifier signal — not a deterministic verification"))
    meta["ml_predictions"] = ml_trace
    if suppressed:
        meta["ml_suppressed_by_rules"] = suppressed
    return out


def analyze(
    utterances: list[Utterance],
    *,
    policies: list[PolicyRule],
    risk_config: risk_mod.RiskConfig,
    classifier: UtteranceClassifier | None,
    evaluator: Evaluator | None = None,
    ml_required: bool = True,
    llm_required: bool = False,
) -> EngineResult:
    t0 = time.perf_counter()
    res = EngineResult()
    meta = res.meta
    meta["engine_version"] = "1.0.0"

    findings: list[Finding] = []
    for u in utterances:
        findings.extend(analyze_utterance(u))
    findings.extend(analyze_volunteered_credentials(utterances))
    findings.extend(_apply_policies(utterances, policies, meta))

    incomplete: list[str] = []
    if classifier is not None and classifier.available:
        try:
            findings.extend(_apply_ml(utterances, findings, classifier, meta))
            meta["ml_status"] = "ok"
        except Exception as exc:  # detection failure must not yield SAFE
            meta["ml_status"] = f"error: {exc}"
            if ml_required:
                incomplete.append("ML classifier failed")
    else:
        meta["ml_status"] = "unavailable"
        if ml_required:
            incomplete.append("ML classifier unavailable")

    llm_failed = False
    llm_requires_review = False
    if evaluator is not None:
        try:
            if hasattr(evaluator, "evaluate_structured"):
                llm_res = evaluator.evaluate_structured(utterances)
                llm_findings = llm_res.findings
                meta["llm_evaluation"] = llm_res.to_meta()
                llm_requires_review = llm_res.requires_review
            else:
                llm_findings = evaluator.evaluate(utterances)
            findings.extend(llm_findings)
            meta["llm_status"] = "ok"
            meta["llm_findings"] = len(llm_findings)
        except LLMUnavailable as exc:
            llm_failed = True
            err_code = getattr(exc, "error_code", "unavailable")
            meta["llm_status"] = f"unavailable: {err_code}"
            meta["llm_error"] = str(exc)[:240]
            if llm_required:
                incomplete.append("LLM evaluator unavailable")
        except Exception as exc:  # detection failure must not yield SAFE
            llm_failed = True
            meta["llm_status"] = f"error: {type(exc).__name__}"
            meta["llm_error"] = f"{type(exc).__name__}: {exc}"[:240]
            if llm_required:
                incomplete.append("LLM evaluator failed")
    else:
        if get_settings().llm_enabled:
            llm_failed = True
            meta["llm_status"] = "unavailable: incomplete configuration"
            if llm_required:
                incomplete.append("LLM evaluator enabled but configuration incomplete")
        else:
            meta["llm_status"] = "disabled"
            if llm_required:
                incomplete.append("LLM evaluator required but not configured")

    res.findings = findings
    violations, ambiguous = res.violations, res.ambiguous
    res.risk_score, res.risk_level, res.risk_components = risk_mod.score(violations, ambiguous, risk_config)

    reasons = res.status_reasons
    agent_like = [u for u in utterances if u.speaker == AGENT or u.speaker not in (AGENT, CUSTOMER)]
    has_unconfirmed_speakers = any(
        u.speaker not in (AGENT, CUSTOMER) or u.speaker_source in ("HEURISTIC", "UNKNOWN", "DIARIZATION")
        for u in utterances
    )
    if any(f.deterministic for f in violations):
        res.safety_status = UNSAFE
        reasons.append("deterministic violation detected")
    elif violations:
        res.safety_status = REVIEW_REQUIRED
        reasons.append("probabilistic violation requires human confirmation")
    elif ambiguous:
        res.safety_status = REVIEW_REQUIRED
        reasons.append("ambiguous finding escalated for review")
    elif incomplete:
        res.safety_status = UNVERIFIED
        reasons.extend(incomplete)
    elif llm_failed:
        res.safety_status = REVIEW_REQUIRED
        reasons.append("optional LLM evaluation failed — requires human review")
    elif llm_requires_review:
        res.safety_status = REVIEW_REQUIRED
        reasons.append("LLM evaluation requested human review")
    elif not agent_like:
        res.safety_status = REVIEW_REQUIRED
        reasons.append("no agent utterances to verify")
    elif has_unconfirmed_speakers:
        res.safety_status = REVIEW_REQUIRED
        reasons.append("speaker roles are unknown, heuristic, or diarized — confirm AGENT/CUSTOMER before clearing")
    else:
        res.safety_status = SAFE
        reasons.append("no violations or ambiguous findings")
    if incomplete and res.safety_status != UNVERIFIED:
        reasons.extend(incomplete)
    if any(f.kind == INFO for f in findings):
        meta["attack_signals"] = [f.rule_id for f in findings if f.kind == INFO]
    meta["speakers"] = {sp: sum(1 for u in utterances if u.speaker == sp) for sp in (AGENT, CUSTOMER, UNKNOWN)}
    meta["duration_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return res
