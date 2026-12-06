import re

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.common import Pagination, get_or_404, paginate
from app.core.config import get_settings
from app.db.models import Invariant, InvariantResult, Policy, SystemSetting
from app.db.session import get_db
from app.schemas import (
    InvariantResultOut,
    InvariantStats,
    Page,
    PolicyIn,
    PolicyOut,
    PolicyTestIn,
    PolicyUpdate,
    RiskConfigIn,
)
from app.services import audit, pipeline
from app.services.audit import EventType
from app.services.llm import llm_config_status
from app.services.risk import RiskConfig

router = APIRouter(tags=["governance"])


# ---- policies ----
@router.get("/policies", response_model=list[PolicyOut])
def list_policies(enabled: bool | None = None, db: Session = Depends(get_db)):
    stmt = select(Policy).order_by(Policy.code)
    if enabled is not None:
        stmt = stmt.where(Policy.enabled == enabled)
    return db.execute(stmt).scalars().all()


@router.post("/policies", response_model=PolicyOut, status_code=201)
def create_policy(body: PolicyIn, db: Session = Depends(get_db)):
    if db.execute(select(Policy).where(Policy.code == body.code)).scalar_one_or_none():
        raise HTTPException(409, f"policy code {body.code} already exists")
    pol = Policy(**body.model_dump(exclude={"actor"}))
    db.add(pol)
    db.flush()
    audit.record(db, EventType.POLICY_CREATED, "policy", pol.id, actor=body.actor,
                 details={"code": pol.code, "rule_type": pol.rule_type, "patterns": pol.patterns})
    db.commit()
    return pol


@router.patch("/policies/{policy_id}", response_model=PolicyOut)
def update_policy(policy_id: str, body: PolicyUpdate, db: Session = Depends(get_db)):
    pol = get_or_404(db, Policy, policy_id, "policy")
    changes = body.model_dump(exclude_unset=True, exclude={"actor"})
    diff = {k: {"from": getattr(pol, k), "to": v} for k, v in changes.items() if getattr(pol, k) != v}
    for k, v in changes.items():
        setattr(pol, k, v)
    if diff:
        pol.version += 1
        audit.record(db, EventType.POLICY_UPDATED, "policy", pol.id, actor=body.actor,
                     details={"code": pol.code, "version": pol.version, "changes": diff})
    db.commit()
    return pol


@router.delete("/policies/{policy_id}", status_code=204)
def delete_policy(policy_id: str, actor: str = "admin", db: Session = Depends(get_db)):
    pol = get_or_404(db, Policy, policy_id, "policy")
    audit.record(db, EventType.POLICY_DELETED, "policy", pol.id, actor=actor,
                 details={"code": pol.code, "version": pol.version})
    db.delete(pol)
    db.commit()


@router.post("/policies/test", summary="Test regex patterns against sample text")
def test_policy(body: PolicyTestIn):
    out = []
    for p in body.patterns:
        try:
            m = re.search(p, body.text, re.I)
        except re.error as exc:
            raise HTTPException(422, f"invalid regex '{p}': {exc}") from exc
        out.append({"pattern": p, "matched": bool(m), "match": m.group(0) if m else None})
    return {"results": out}


# ---- invariants ----
@router.get("/invariants", response_model=list[InvariantStats])
def list_invariants(db: Session = Depends(get_db)):
    counts = {(i, s): c for i, s, c in db.execute(
        select(InvariantResult.invariant_id, InvariantResult.status, func.count())
        .group_by(InvariantResult.invariant_id, InvariantResult.status)).all()}
    out = []
    for inv in db.execute(select(Invariant).order_by(Invariant.id)).scalars():
        out.append(InvariantStats(id=inv.id, name=inv.name, description=inv.description,
                                  verification_method=inv.verification_method, severity=inv.severity,
                                  enabled=inv.enabled, passed=counts.get((inv.id, "PASS"), 0),
                                  failed=counts.get((inv.id, "FAIL"), 0),
                                  inconclusive=counts.get((inv.id, "INCONCLUSIVE"), 0)))
    return out


@router.get("/invariants/results", response_model=Page[InvariantResultOut])
def invariant_results(p: Pagination = Depends(), invariant_id: str | None = None, status: str | None = None,
                      conversation_id: str | None = None, db: Session = Depends(get_db)):
    stmt = select(InvariantResult)
    for col, val in ((InvariantResult.invariant_id, invariant_id), (InvariantResult.status, status),
                     (InvariantResult.conversation_id, conversation_id)):
        if val is not None:
            stmt = stmt.where(col == val)
    return paginate(db, stmt.order_by(InvariantResult.verified_at.desc()), p, InvariantResultOut)


# ---- settings ----
@router.get("/settings")
def get_settings_view(db: Session = Depends(get_db)):
    s = get_settings()
    return {
        "risk_config": pipeline.load_risk_config(db).to_dict(),
        "runtime": {"environment": s.environment, "database": s.database_url.split(":")[0],
                    "ml_violation_threshold": s.ml_violation_threshold,
                    "ml_ambiguity_threshold": s.ml_ambiguity_threshold, "whisper_model": s.whisper_model,
                    "llm_enabled": s.llm_enabled, "llm_configured": llm_config_status()["configured"],
                    "llm_provider": s.llm_provider,
                    "llm_required": s.llm_required, "max_upload_mb": s.max_upload_mb,
                    "rate_limit_per_minute": s.rate_limit_per_minute},
        "note": "Runtime values come from environment variables (see .env.example) and are read-only here.",
    }


@router.put("/settings/risk")
def update_risk(body: RiskConfigIn, db: Session = Depends(get_db)):
    current = pipeline.load_risk_config(db)
    cfg = RiskConfig.from_dict({**body.model_dump(exclude={"actor"}), "version": current.version + 1})
    try:
        cfg.validate()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    row = db.get(SystemSetting, pipeline.RISK_SETTING_KEY)
    if row is None:
        db.add(SystemSetting(key=pipeline.RISK_SETTING_KEY, value=cfg.to_dict()))
    else:
        row.value = cfg.to_dict()
    audit.record(db, EventType.SETTINGS_UPDATED, "setting", pipeline.RISK_SETTING_KEY, actor=body.actor,
                 details={"from": current.to_dict(), "to": cfg.to_dict()})
    db.commit()
    return cfg.to_dict()
