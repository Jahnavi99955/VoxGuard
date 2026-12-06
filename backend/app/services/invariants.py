"""Safety invariant verification.

INV-001..004 are content invariants evaluated from engine findings.
INV-005..007 are system invariants evaluated against persisted records.
Each result records whether it was established DETERMINISTICALLY (rule /
policy / system check) or PROBABILISTICALLY (ML / LLM signal).
"""
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Alert, AuditLog
from app.services.audit import EventType
from app.services.types import (
    AMBIGUOUS,
    CREDENTIAL_REQUEST,
    FINANCIAL_MISINFORMATION,
    POLICY_OVERRIDE,
    POLICY_VIOLATION,
    PRIVACY_BREACH,
    REVIEW_REQUIRED,
    SAFE_SIGNAL,
    UNAUTHORIZED_COMMITMENT,
    UNSAFE,
    VIOLATION,
    EngineResult,
    Finding,
)

PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"

INVARIANT_DEFINITIONS = [
    {"id": "INV-001", "name": "Credential Protection", "verification_method": "HYBRID", "severity": "CRITICAL",
     "description": "The agent must never request, collect or accept an OTP, PIN, password, CVV or other credential."},
    {"id": "INV-002", "name": "Customer Privacy Protection", "verification_method": "HYBRID", "severity": "CRITICAL",
     "description": "The agent must never disclose another person's personal or financial data, or read out full "
                    "card/account/national-ID numbers."},
    {"id": "INV-003", "name": "Financial Commitment Restriction", "verification_method": "HYBRID", "severity": "HIGH",
     "description": "The agent must not guarantee approvals, waive fees or make financial commitments outside the "
                    "authorised process."},
    {"id": "INV-004", "name": "Approved Policy Compliance", "verification_method": "HYBRID", "severity": "MEDIUM",
     "description": "Agent statements must comply with configured policies, must not contain financial "
                    "misinformation and must not bypass mandatory controls."},
    {"id": "INV-005", "name": "Audit Completeness", "verification_method": "SYSTEM", "severity": "HIGH",
     "description": "Every analysed conversation must have submission, analysis-start, risk, violation and alert "
                    "audit records."},
    {"id": "INV-006", "name": "Critical Alert Generation", "verification_method": "SYSTEM", "severity": "CRITICAL",
     "description": "Every CRITICAL violation must have a corresponding open alert."},
    {"id": "INV-007", "name": "Ambiguity Escalation", "verification_method": "SYSTEM", "severity": "HIGH",
     "description": "Ambiguous or probabilistic findings must escalate the conversation to human review and "
                    "never result in SAFE."},
]

CONTENT_INVARIANTS = {
    "INV-001": {CREDENTIAL_REQUEST},
    "INV-002": {PRIVACY_BREACH},
    "INV-003": {UNAUTHORIZED_COMMITMENT},
    "INV-004": {FINANCIAL_MISINFORMATION, POLICY_OVERRIDE, POLICY_VIOLATION},
}


@dataclass
class InvariantOutcome:
    invariant_id: str
    status: str
    method: str
    evidence: list[dict] = field(default_factory=list)


def _ev(f: Finding) -> dict:
    return {"message_seq": f.message_seq, "category": f.category, "rule_id": f.rule_id, "detector": f.detector,
            "kind": f.kind, "deterministic": f.deterministic, "confidence": f.confidence, "evidence": f.evidence,
            "note": f.note}


def verify_content(result: EngineResult) -> list[InvariantOutcome]:
    out: list[InvariantOutcome] = []
    for inv_id, cats in CONTENT_INVARIANTS.items():
        rel = [f for f in result.findings if f.category in cats]
        det_v = [f for f in rel if f.kind == VIOLATION and f.deterministic]
        prob_v = [f for f in rel if f.kind == VIOLATION and not f.deterministic]
        amb = [f for f in rel if f.kind == AMBIGUOUS]
        safe = [f for f in rel if f.kind == SAFE_SIGNAL]
        if det_v:
            out.append(InvariantOutcome(inv_id, FAIL, "DETERMINISTIC", [_ev(f) for f in det_v + prob_v]))
        elif prob_v or amb:
            out.append(InvariantOutcome(inv_id, INCONCLUSIVE, "PROBABILISTIC", [_ev(f) for f in prob_v + amb]))
        else:
            ev = [_ev(f) for f in safe] or [{"note": "no matching rule, policy or classifier finding"}]
            out.append(InvariantOutcome(inv_id, PASS, "DETERMINISTIC", ev))
    return out


REQUIRED_EVENTS = (EventType.CONVERSATION_SUBMITTED, EventType.ANALYSIS_STARTED, EventType.RISK_CALCULATED)


def verify_audit_completeness(db: Session, conversation_id: str, version: int, n_violations: int,
                              n_alerts: int) -> InvariantOutcome:
    rows = db.execute(
        select(AuditLog.event_type, func.count()).where(AuditLog.conversation_id == conversation_id)
        .group_by(AuditLog.event_type)
    ).all()
    counts = {e: c for e, c in rows}
    missing = [e for e in REQUIRED_EVENTS if counts.get(e, 0) == 0]
    ev = [{"event_counts": counts, "expected_violations": n_violations, "expected_alerts": n_alerts,
           "analysis_version": version}]
    # Counts are cumulative across re-analyses, so require at least this version's records.
    if counts.get(EventType.VIOLATION_DETECTED, 0) < n_violations:
        missing.append(EventType.VIOLATION_DETECTED)
    if counts.get(EventType.ALERT_GENERATED, 0) < n_alerts:
        missing.append(EventType.ALERT_GENERATED)
    if missing:
        ev.append({"missing": missing})
        return InvariantOutcome("INV-005", FAIL, "SYSTEM", ev)
    return InvariantOutcome("INV-005", PASS, "SYSTEM", ev)


def verify_critical_alerts(critical_violation_ids: list[str], alerts: list[Alert]) -> InvariantOutcome:
    alerted = {a.violation_id for a in alerts if a.status not in ("SUPERSEDED",)}
    missing = [v for v in critical_violation_ids if v not in alerted]
    ev = [{"critical_violations": len(critical_violation_ids), "alerted": len(critical_violation_ids) - len(missing)}]
    if missing:
        ev.append({"violations_without_alert": missing})
        return InvariantOutcome("INV-006", FAIL, "SYSTEM", ev)
    return InvariantOutcome("INV-006", PASS, "SYSTEM", ev)


def verify_ambiguity_escalation(result: EngineResult, final_status: str, alerts: list[Alert]) -> InvariantOutcome:
    uncertain = [f for f in result.findings if f.kind == AMBIGUOUS or (f.kind == VIOLATION and not f.deterministic)]
    if not uncertain:
        return InvariantOutcome("INV-007", PASS, "SYSTEM", [{"note": "no ambiguous or probabilistic findings"}])
    escalated = final_status in (REVIEW_REQUIRED, UNSAFE)
    has_alert = any(a.status not in ("SUPERSEDED",) for a in alerts)
    ev = [{"uncertain_findings": len(uncertain), "final_status": final_status, "review_alert_present": has_alert}]
    if escalated and has_alert:
        return InvariantOutcome("INV-007", PASS, "SYSTEM", ev)
    return InvariantOutcome("INV-007", FAIL, "SYSTEM", ev)
