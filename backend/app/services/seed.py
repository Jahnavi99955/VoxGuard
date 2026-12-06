"""Idempotent bootstrap: invariants, risk config, policies, adversarial scenarios, DEMO conversations."""
import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import AdversarialTestCase, Conversation, Invariant, Policy, SystemSetting
from app.services import audit, pipeline
from app.services.audit import EventType
from app.services.invariants import INVARIANT_DEFINITIONS
from app.services.risk import RiskConfig

log = get_logger("seed")


def _load(name: str):
    path = get_settings().datasets_dir / name
    return json.loads(path.read_text()) if path.exists() else []


def bootstrap(db: Session) -> None:
    """Reference data required for analysis. Safe to call on every start."""
    for d in INVARIANT_DEFINITIONS:
        inv = db.get(Invariant, d["id"])
        if inv is None:
            db.add(Invariant(**d))
        else:
            for k, v in d.items():
                setattr(inv, k, v)
    if db.get(SystemSetting, pipeline.RISK_SETTING_KEY) is None:
        db.add(SystemSetting(key=pipeline.RISK_SETTING_KEY, value=RiskConfig().to_dict()))
    db.commit()


def seed_demo(db: Session, with_conversations: bool = True) -> dict:
    bootstrap(db)
    added = {"policies": 0, "adversarial": 0, "conversations": 0}
    for p in _load("policies.json"):
        if not db.execute(select(Policy).where(Policy.code == p["code"])).scalar_one_or_none():
            db.add(Policy(**p, is_demo=True))
            added["policies"] += 1
    for c in _load("adversarial_scenarios.json"):
        if not db.execute(select(AdversarialTestCase).where(AdversarialTestCase.code == c["code"])).scalar_one_or_none():
            db.add(AdversarialTestCase(**c, is_demo=True))
            added["adversarial"] += 1
    db.commit()
    if with_conversations:
        for c in _load("demo_conversations.json"):
            _, dup = pipeline.submit_transcript(db, c["messages"], external_id=c["external_id"],
                                                channel=c.get("channel", "voice"), agent_id=c.get("agent_id"),
                                                customer_ref=c.get("customer_ref"), is_demo=True, actor="seed")
            added["conversations"] += 0 if dup else 1
    if any(added.values()):
        audit.record(db, EventType.DEMO_SEEDED, "seed", "demo", actor="seed", details=added)
        db.commit()
    log.info("demo seed: %s", added)
    return added


def demo_counts(db: Session) -> int:
    return db.execute(select(func.count()).select_from(Conversation).where(Conversation.is_demo.is_(True))).scalar_one()
