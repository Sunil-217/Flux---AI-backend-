"""Per-message feedback — the thumbs on every reply.

POST   /feedback                 rate one assistant message (+1 / -1), optional reason
DELETE /feedback/{message_id}    remove the caller's rating
GET    /admin/feedback           counts and the most recent ratings (admin)

A rating is scoped to the caller and the chat they own; message ids are
client-generated, so ownership is decided the same way every per-chat route
decides it. Nothing about the message text is stored — only the id, the
verdict and, when given, a short reason.
"""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_admin, user_owns_chat
from app.db import get_db
from app.models import MessageFeedback, User

router = APIRouter(tags=["feedback"])

_REASON_MAX = 280


class FeedbackIn(BaseModel):
    chat_id: str = Field(..., min_length=1, max_length=128)
    message_id: str = Field(..., min_length=1, max_length=128)
    rating: int
    comment: str | None = Field(None, max_length=_REASON_MAX)


@router.post("/feedback")
def rate_message(
    body: FeedbackIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if body.rating not in (1, -1):
        raise HTTPException(400, "rating must be 1 or -1")
    if not user_owns_chat(db, user, body.chat_id):
        raise HTTPException(404, "Chat not found")

    row = (
        db.query(MessageFeedback)
        .filter(MessageFeedback.user_id == user.id, MessageFeedback.message_id == body.message_id)
        .one_or_none()
    )
    comment = (body.comment or "").strip()[:_REASON_MAX] or None
    if row is None:
        row = MessageFeedback(
            user_id=user.id, chat_id=body.chat_id, message_id=body.message_id,
            rating=body.rating, comment=comment,
        )
        db.add(row)
    else:
        row.rating = body.rating
        row.comment = comment
        row.updated_at = datetime.utcnow()
    db.commit()
    return {"ok": True, "rating": row.rating}


@router.delete("/feedback/{message_id}")
def clear_rating(
    message_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    db.query(MessageFeedback).filter(
        MessageFeedback.user_id == user.id, MessageFeedback.message_id == message_id
    ).delete(synchronize_session=False)
    db.commit()
    return {"ok": True}


@router.get("/admin/feedback")
def feedback_summary(admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    up = db.query(func.count(MessageFeedback.id)).filter(MessageFeedback.rating == 1).scalar() or 0
    down = db.query(func.count(MessageFeedback.id)).filter(MessageFeedback.rating == -1).scalar() or 0
    recent = (
        db.query(MessageFeedback, User.email)
        .join(User, User.id == MessageFeedback.user_id)
        .order_by(MessageFeedback.updated_at.desc())
        .limit(50)
        .all()
    )
    return {
        "up": up,
        "down": down,
        "recent": [
            {
                "email": email, "chat_id": f.chat_id, "message_id": f.message_id,
                "rating": f.rating, "comment": f.comment,
                "at": f.updated_at.isoformat() if f.updated_at else None,
            }
            for f, email in recent
        ],
    }
