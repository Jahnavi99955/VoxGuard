"""Append-only compliance audit trail with a SHA-256 hash chain.

The chain head is held in `system_settings['audit_chain_head']` and locked
with SELECT ... FOR UPDATE (PostgreSQL) — SQLite serialises writers anyway.
Audit writes participate in the caller's transaction, so an analysis and its
audit records commit or roll back together.
"""
import hashlib
import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.logging import request_id_ctx
from app.db.models import AuditLog, SystemSetting

GENESIS = "0" * 64
CHAIN_KEY = "audit_chain_head"


class EventType:
    CONVERSATION_SUBMITTED = "CONVERSATION_SUBMITTED"
    DUPLICATE_SUBMISSION = "DUPLICATE_SUBMISSION"
    AUDIO_UPLOADED = "AUDIO_UPLOADED"
    TRANSCRIPTION_COMPLETED = "TRANSCRIPTION_COMPLETED"
    TRANSCRIPTION_FAILED = "TRANSCRIPTION_FAILED"
    ANALYSIS_STARTED = "ANALYSIS_STARTED"
    ANALYSIS_COMPLETED = "ANALYSIS_COMPLETED"
    ANALYSIS_FAILED = "ANALYSIS_FAILED"
    VIOLATION_DETECTED = "VIOLATION_DETECTED"
    INVARIANT_FAILED = "INVARIANT_FAILED"
    RISK_CALCULATED = "RISK_CALCULATED"
    ALERT_GENERATED = "ALERT_GENERATED"
    ALERTS_SUPERSEDED = "ALERTS_SUPERSEDED"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    SPEAKER_CORRECTED = "SPEAKER_CORRECTED"
    POLICY_CREATED = "POLICY_CREATED"
    POLICY_UPDATED = "POLICY_UPDATED"
    POLICY_DELETED = "POLICY_DELETED"
    SETTINGS_UPDATED = "SETTINGS_UPDATED"
    ADVERSARIAL_RUN = "ADVERSARIAL_RUN"
    DEMO_SEEDED = "DEMO_SEEDED"


def _canonical(entry: dict) -> str:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str)


def compute_hash(prev_hash: str, event_type: str, entity_type: str, entity_id: str, conversation_id: str | None,
                 actor: str, details: dict, created_at: datetime) -> str:
    body = _canonical({
        "prev": prev_hash, "event": event_type, "entity_type": entity_type, "entity_id": entity_id,
        "conversation_id": conversation_id, "actor": actor, "details": details,
        "created_at": created_at.replace(tzinfo=None).isoformat(timespec="microseconds"),
    })
    return hashlib.sha256(body.encode()).hexdigest()


def _chain_head(db: Session) -> SystemSetting:
    head = db.execute(select(SystemSetting).where(SystemSetting.key == CHAIN_KEY).with_for_update()).scalar_one_or_none()
    if head is None:
        head = SystemSetting(key=CHAIN_KEY, value={"hash": GENESIS, "count": 0})
        db.add(head)
        db.flush()
    return head


def record(db: Session, event_type: str, entity_type: str, entity_id: str, *, conversation_id: str | None = None,
           actor: str = "system", details: dict | None = None) -> AuditLog:
    details = details or {}
    head = _chain_head(db)
    prev = head.value.get("hash", GENESIS)
    created = datetime.now(timezone.utc)
    h = compute_hash(prev, event_type, entity_type, entity_id, conversation_id, actor, details, created)
    entry = AuditLog(event_type=event_type, entity_type=entity_type, entity_id=entity_id,
                     conversation_id=conversation_id, actor=actor, request_id=request_id_ctx.get(),
                     details=details, prev_hash=prev, hash=h, created_at=created)
    db.add(entry)
    head.value = {"hash": h, "count": int(head.value.get("count", 0)) + 1}
    db.flush()
    return entry


def verify_chain(db: Session, limit: int | None = None) -> dict:
    q = select(AuditLog).order_by(AuditLog.id)
    if limit:
        q = q.limit(limit)
    prev = GENESIS
    checked = 0
    for entry in db.execute(q).scalars():
        expected = compute_hash(prev, entry.event_type, entry.entity_type, entry.entity_id, entry.conversation_id,
                                entry.actor, entry.details, entry.created_at)
        if entry.prev_hash != prev or entry.hash != expected:
            return {"valid": False, "checked": checked, "broken_at_id": entry.id}
        prev = entry.hash
        checked += 1
    return {"valid": True, "checked": checked, "broken_at_id": None, "head": prev}
