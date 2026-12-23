"""Server-side guards for costly routes: per-user throttling and the admin
feature switches (hiding a button in the UI does not stop a direct request)."""

import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.rate_limit import limiter
from app.core.security import get_current_user
from app.db import get_db
from app.models import User
from app.services.feature_service import get_effective_features

# In-memory, like the slowapi limiter: correct for a single worker.
_windows: dict[tuple, deque] = defaultdict(deque)


def throttle(bucket: str, per_minute: int):
    def guard(user: User = Depends(get_current_user)) -> None:
        if not limiter.enabled:
            return
        now = time.time()
        window = _windows[(bucket, user.id)]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= per_minute:
            raise HTTPException(429, "Too many requests. Please wait a minute and try again.")
        window.append(now)

    return Depends(guard)


def feature(key: str):
    def guard(db: Session = Depends(get_db)) -> None:
        if not get_effective_features(db).get(key, True):
            raise HTTPException(403, "This feature has been turned off by the administrator.")

    return Depends(guard)
