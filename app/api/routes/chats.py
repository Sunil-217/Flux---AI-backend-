"""Server-side per-user chat storage (load / save the user's sessions)."""

import json
from datetime import datetime
from typing import Any, List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_db
from app.core.security import get_current_user
from app.models import User, UserChats

router = APIRouter(tags=["chats"])


class ChatsPayload(BaseModel):
    data: List[Any]  # the sessions array (opaque to the backend)


@router.get("/chats")
def get_chats(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rec = db.get(UserChats, user.id)
    if rec is None:
        return {"data": []}
    try:
        return {"data": json.loads(rec.data)}
    except Exception:
        return {"data": []}


@router.put("/chats")
def save_chats(
    payload: ChatsPayload,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    serialized = json.dumps(payload.data)
    if len(serialized) > 30_000_000:
        raise HTTPException(status_code=413, detail="Chat history is too large. Delete some old chats.")
    rec = db.get(UserChats, user.id)
    if rec is None:
        db.add(UserChats(user_id=user.id, data=serialized))
    else:
        rec.data = serialized
        rec.updated_at = datetime.utcnow()
    db.commit()
    return {"ok": True}


class ChatsPatch(BaseModel):
    upsert: List[Any] = []
    delete: List[str] = []


@router.patch("/chats")
def patch_chats(
    payload: ChatsPatch,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Apply one client's changes and leave every other chat alone, so two tabs
    or devices don't overwrite each other the way replacing the whole list did."""
    # Row lock (Postgres) so simultaneous patches don't lose each other.
    rec = db.get(UserChats, user.id, with_for_update=True)
    try:
        stored = json.loads(rec.data) if rec else []
    except Exception:
        stored = []

    changed = {s["id"]: s for s in payload.upsert if isinstance(s, dict) and s.get("id")}
    removed = set(payload.delete)
    merged = []
    for chat in stored:
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        if chat_id not in removed:
            merged.append(changed.pop(chat_id, chat))
    merged = [c for i, c in changed.items() if i not in removed] + merged

    serialized = json.dumps(merged)
    if len(serialized) > 30_000_000:
        raise HTTPException(status_code=413, detail="Chat history is too large. Delete some old chats.")
    if rec is None:
        db.add(UserChats(user_id=user.id, data=serialized))
    else:
        rec.data = serialized
        rec.updated_at = datetime.utcnow()
    db.commit()
    return {"ok": True}
