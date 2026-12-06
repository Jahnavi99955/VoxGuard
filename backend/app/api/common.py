from typing import Any

from fastapi import HTTPException, Query
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from app.db.models import Alert, Conversation, InvariantResult, RiskAssessment, Violation
from app.schemas import ConversationDetail, Page


class Pagination:
    def __init__(self, page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200)):
        self.page, self.page_size = page, page_size


def paginate(db: Session, stmt: Select, p: Pagination, schema: Any) -> Page:
    total = db.execute(select(func.count()).select_from(stmt.order_by(None).subquery())).scalar_one()
    rows = db.execute(stmt.offset((p.page - 1) * p.page_size).limit(p.page_size)).scalars().all()
    return Page(items=[schema.model_validate(r) for r in rows], total=total, page=p.page, page_size=p.page_size)


def get_or_404(db: Session, model, key, label: str):
    obj = db.get(model, key)
    if obj is None:
        raise HTTPException(404, f"{label} '{key}' not found")
    return obj


def conversation_detail(db: Session, conv: Conversation) -> ConversationDetail:
    v = conv.analysis_version
    base = ConversationDetail.model_validate(conv, from_attributes=True).model_dump(
        exclude={"violations", "invariant_results", "risk", "alerts"})
    vios = db.execute(select(Violation).where(Violation.conversation_id == conv.id, Violation.analysis_version == v)
                      .order_by(Violation.message_seq)).scalars().all()
    invs = db.execute(select(InvariantResult).where(InvariantResult.conversation_id == conv.id,
                                                    InvariantResult.analysis_version == v)
                      .order_by(InvariantResult.invariant_id)).scalars().all()
    risk = db.execute(select(RiskAssessment).where(RiskAssessment.conversation_id == conv.id,
                                                   RiskAssessment.analysis_version == v)).scalars().first()
    alerts = db.execute(select(Alert).where(Alert.conversation_id == conv.id)
                        .order_by(Alert.created_at.desc())).scalars().all()
    return ConversationDetail(**base, violations=vios, invariant_results=invs, risk=risk, alerts=alerts)
