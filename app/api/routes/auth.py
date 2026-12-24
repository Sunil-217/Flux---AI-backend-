from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from app.db import get_db
from app.core.security import create_access_token, get_current_user
from app.core.rate_limit import limiter
from app.models import User
from app.services import auth_service
from app.services.email_service import send_otp_email
from app.services.webhook_service import dispatch_event

router = APIRouter(prefix="/auth", tags=["auth"])


def _email_code_or_503(email: str, code: str) -> None:
    """Send while the request is open, so a mail failure is reported instead of claiming the code was sent."""
    try:
        send_otp_email(email, code)
    except ValueError as exc:
        raise HTTPException(503, str(exc))


# ── Request bodies ──
class SignupRequest(BaseModel):
    name: str
    email: EmailStr
    password: str
    phone: str


class VerifyRequest(BaseModel):
    email: EmailStr
    code: str


class ResendRequest(BaseModel):
    email: EmailStr


class SigninRequest(BaseModel):
    email: EmailStr
    password: str


class ForgotRequest(BaseModel):
    email: EmailStr


class ResetRequest(BaseModel):
    email: EmailStr
    code: str
    new_password: str


def _user_out(user: User) -> dict:
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "phone": user.phone,
        "is_admin": bool(getattr(user, "is_admin", False)),
        "avatar": getattr(user, "avatar", None),
    }


def _token_response(user: User) -> dict:
    return {
        "access_token": create_access_token(user.id, user.password_hash),
        "token_type": "bearer",
        "user": _user_out(user),
    }


@router.post("/signup")
@limiter.limit("5/minute")
def signup(
    request: Request,
    req: SignupRequest,
    db: Session = Depends(get_db),
):
    if len(req.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    if not req.name.strip():
        raise HTTPException(400, "Name is required.")
    try:
        user, auto_verified, code = auth_service.signup(
            db, req.name.strip(), req.email.lower(), req.password, req.phone.strip()
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    # Notify any subscribed platform webhooks (fire-and-forget, never blocks).
    dispatch_event(
        "user.signup",
        {
            "id": user.id,
            "email": user.email,
            "name": user.name,
            "is_admin": bool(getattr(user, "is_admin", False)),
        },
    )
    if auto_verified:
        # Designated admin — verified on creation, log in immediately (no OTP).
        return {"auto_login": True, **_token_response(user)}
    if code:
        _email_code_or_503(req.email.lower(), code)
    return {"message": "Verification code sent to your email.", "email": req.email.lower()}


@router.post("/verify-otp")
@limiter.limit("10/minute")
def verify_otp(request: Request, req: VerifyRequest, db: Session = Depends(get_db)):
    try:
        user = auth_service.verify_otp(db, req.email.lower(), req.code.strip())
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return _token_response(user)


@router.post("/resend-otp")
@limiter.limit("3/minute")
def resend_otp(
    request: Request,
    req: ResendRequest,
    db: Session = Depends(get_db),
):
    try:
        code = auth_service.resend_otp(db, req.email.lower())
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    _email_code_or_503(req.email.lower(), code)
    return {"message": "A new verification code was sent to your email."}


@router.post("/signin")
@limiter.limit("10/minute")
def signin(request: Request, req: SigninRequest, db: Session = Depends(get_db)):
    try:
        user = auth_service.signin(db, req.email.lower(), req.password)
    except ValueError as exc:
        raise HTTPException(401, str(exc))
    return _token_response(user)


@router.post("/forgot-password")
@limiter.limit("3/minute")
def forgot_password(
    request: Request,
    req: ForgotRequest,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
):
    # Stay generic AND never 500 (a raw 500 strips CORS headers → the browser
    # shows a confusing "CORS blocked" instead of a real error). The email send
    # is backgrounded so SMTP latency never blocks the response.
    try:
        code = auth_service.request_password_reset(db, req.email.lower())
        if code:
            background.add_task(send_otp_email, req.email.lower(), code)
    except Exception:
        pass
    # Always generic — never reveal whether the email is registered.
    return {"message": "If an account exists for this email, a reset code has been sent."}


@router.post("/reset-password")
@limiter.limit("10/minute")
def reset_password(request: Request, req: ResetRequest, db: Session = Depends(get_db)):
    if len(req.new_password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    try:
        user = auth_service.reset_password(
            db, req.email.lower(), req.code.strip(), req.new_password
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return _token_response(user)


@router.get("/me")
def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Self-heal admin rights: a designated ADMIN_EMAILS account is promoted on
    # its next session check, so an already-logged-in admin only needs to
    # refresh — no re-login or backend restart required.
    user = auth_service.ensure_admin_status(db, user)
    return _user_out(user)


class UpdateProfileRequest(BaseModel):
    name: str
    phone: str | None = None
    avatar: str | None = None


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@router.post("/profile")
def update_profile(
    req: UpdateProfileRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        updated = auth_service.update_profile(db, user, req.name, req.phone, req.avatar)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return _user_out(updated)


@router.post("/change-password")
def change_password(
    req: ChangePasswordRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        auth_service.change_password(db, user, req.current_password, req.new_password)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {
        "message": "Password updated successfully.",
        "access_token": create_access_token(user.id, user.password_hash),
    }
