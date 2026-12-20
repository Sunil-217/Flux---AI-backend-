"""POST /friday/command: Friday for devices that only have a browser. The Windows desktop app does not use this."""
from typing import List, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.rate_limit import limiter
from app.core.security import get_current_user
from app.db import get_db
from app.models import User
from app.services.feature_service import get_effective_features
from app.services.friday_service import run_command

router = APIRouter(tags=["friday"])


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class CommandRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    history: List[Turn] = Field(default=[], max_length=12)
    utc_offset: int = Field(default=0, ge=-840, le=840)


@router.post("/friday/command")
@limiter.limit("30/minute")
async def command(request: Request, body: CommandRequest, user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    if not get_effective_features(db).get("friday_mode", True):
        raise HTTPException(403, "Friday is switched off.")
    try:
        result = await run_in_threadpool(run_command, body.text, [t.model_dump() for t in body.history], body.utc_offset)
    except Exception:
        raise HTTPException(503, "Friday could not think right now. Try again in a moment.")
    if not result["say"] and not result["action"]:
        raise HTTPException(503, "Friday could not think right now. Try again in a moment.")
    return result
