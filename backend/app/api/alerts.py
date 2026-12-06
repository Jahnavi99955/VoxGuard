from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.common import Pagination, get_or_404, paginate
from app.db.models import Alert, Conversation, HumanReview
from app.db.session import get_db
from app.schemas import AlertDetail, AlertOut, Page, ReviewIn, ReviewOut
from app.services import audit, pipeline
from app.services.audit import EventType

router = APIRouter(prefix="/alerts", tags=["alerts & review"])

TRANSITIONS = {
    "ACKNOWLEDGE": ({"OPEN", "ESCALATED"}, "ACKNOWLEDGED"),
    "ESCALATE": ({"OPEN", "ACKNOWLEDGED"}, "ESCALATED"),
    "CONFIRM": ({"OPEN", "ACKNOWLEDGED", "ESCALATED"}, "CONFIRMED"),
    "FALSE_POSITIVE": ({"OPEN", "ACKNOWLEDGED", "ESCALATED"}, "FALSE_POSITIVE"),
    "RESOLVE": ({"OPEN", "ACKNOWLEDGED", "ESCALATED", "CONFIRMED"}, "RESOLVED"),
    "REOPEN": ({"RESOLVED", "FALSE_POSITIVE", "CONFIRMED"}, "OPEN"),
}


@router.get("", response_model=Page[AlertOut])
def list_alerts(p: Pagination = Depends(), status: str | None = None, severity: str | None = None,
                category: str | None = None, conversation_id: str | None = None, is_demo: bool | None = None,
                db: Session = Depends(get_db)):
    stmt = select(Alert)
    for col, val in ((Alert.status, status), (Alert.severity, severity), (Alert.category, category),
                     (Alert.conversation_id, conversation_id), (Alert.is_demo, is_demo)):
        if val is not None:
            stmt = stmt.where(col == val)
    return paginate(db, stmt.order_by(Alert.created_at.desc()), p, AlertOut)


@router.get("/{alert_id}", response_model=AlertDetail)
def get_alert(alert_id: str, db: Session = Depends(get_db)):
    return get_or_404(db, Alert, alert_id, "alert")


@router.post("/{alert_id}/review", response_model=ReviewOut, summary="Human review action")
def review_alert(alert_id: str, body: ReviewIn, db: Session = Depends(get_db)):
    alert = get_or_404(db, Alert, alert_id, "alert")
    if alert.status == "SUPERSEDED":
        raise HTTPException(409, "alert was superseded by a newer analysis and is read-only")
    allowed, new_status = TRANSITIONS[body.action]
    if alert.status not in allowed:
        raise HTTPException(409, f"cannot {body.action} an alert in status {alert.status}")
    if body.action in ("FALSE_POSITIVE", "REOPEN") and len(body.notes.strip()) < 5:
        raise HTTPException(422, f"{body.action} requires a justification note (min 5 characters)")
    rev = HumanReview(alert_id=alert.id, conversation_id=alert.conversation_id, reviewer=body.reviewer,
                      action=body.action, notes=body.notes, previous_status=alert.status, new_status=new_status)
    db.add(rev)
    alert.status = new_status
    db.flush()
    conv = db.get(Conversation, alert.conversation_id)
    before = conv.safety_status
    pipeline.apply_human_review_outcome(db, conv)
    audit.record(db, EventType.HUMAN_REVIEW, "alert", alert.id, conversation_id=alert.conversation_id,
                 actor=body.reviewer, details={"action": body.action, "from": rev.previous_status, "to": new_status,
                                               "notes": body.notes[:500], "deterministic": alert.deterministic,
                                               "conversation_safety_before": before,
                                               "conversation_safety_after": conv.safety_status})
    db.commit()
    db.refresh(rev)
    return rev


@router.get("/{alert_id}/reviews", response_model=list[ReviewOut])
def alert_reviews(alert_id: str, db: Session = Depends(get_db)):
    get_or_404(db, Alert, alert_id, "alert")
    return db.execute(select(HumanReview).where(HumanReview.alert_id == alert_id)
                      .order_by(HumanReview.created_at)).scalars().all()
