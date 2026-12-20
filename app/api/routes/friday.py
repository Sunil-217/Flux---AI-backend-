"""Friday from any device: a relay between a signed-in phone/tablet/laptop and Friday on the user's own PC.

Friday operates a real PC, so this module only carries messages, and only between one account and its own PCs:

* The PC connects out to us (no open port at home) and gets a one-time code for the page that the person there allowed.
* The Flux page on that PC redeems the code as the signed-in user, by itself. That ties the PC to their account.
* From then on the same account reaches it from any device, and nobody else's account does. The PC shows a notice when a
  device connects, can switch this off, and still asks before risky steps.
* Messages are passed through in memory and never stored or logged.

PC socket      /friday/pc      register{token?,name} | new_code | data{client,data} | drop{client} | unlink
               <- code{code,expires_in} | linked{token,device_id} | ready{device_id} | unlinked | open{client}
               | data{client,data} | close{client}
Phone socket   /friday/remote  auth{token,device_id}, then Friday's own protocol (see friday/friday/bridge.py)
               <- relay_ready | pc_offline | relay_error{message}, then whatever the PC sends

State lives in this process: run one worker (as on Render), or the phone and the PC may land on different ones.
"""
import asyncio
import hashlib
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.rate_limit import limiter
from app.core.security import decode_token, get_current_user
from app.db import get_db
from app import db as database
from app.models import FridayDevice, User
from app.services.feature_service import get_effective_features

router = APIRouter(tags=["friday"])

ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"      # no look-alikes (I, L, O, 0, 1)
CODE_LEN = 8
CODE_TTL_S = 300
HELLO_TIMEOUT_S = 10
MAX_MSG = 64 * 1024            # PC -> phone
MAX_PHONE_MSG = 8 * 1024       # phone -> PC (a task is at most 2000 characters)
MAX_CLIENTS = 5                # phones connected to one PC at a time
MAX_DEVICES = 5                # PCs per account
MAX_UNLINKED = 200             # PCs waiting for a code to be typed, in total
PHONE_RATE = 20                # messages per second from one phone
RECHECK_S = 60                 # how often an open phone connection re-checks its account


@dataclass(eq=False)
class PcLink:
    ws: WebSocket
    name: str
    device_id: int | None = None
    code: str | None = None
    code_expires: float = 0.0
    clients: dict[str, WebSocket] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send(self, msg: dict[str, Any]) -> bool:
        try:
            async with self.lock:
                await self.ws.send_text(json.dumps(msg, ensure_ascii=False))
            return True
        except Exception:
            return False


class Relay:
    def __init__(self) -> None:
        self.online: dict[int, PcLink] = {}      # device id -> PC
        self.codes: dict[str, PcLink] = {}       # live one-time code -> PC
        self.unlinked = 0

    def issue_code(self, link: PcLink) -> str:
        self.forget_code(link)
        code = "".join(secrets.choice(ALPHABET) for _ in range(CODE_LEN))
        link.code, link.code_expires = code, time.monotonic() + CODE_TTL_S
        self.codes[code] = link
        return code

    def forget_code(self, link: PcLink) -> None:
        if link.code and self.codes.get(link.code) is link:
            del self.codes[link.code]
        link.code = None

    def find_code(self, code: str) -> PcLink | None:
        link = self.codes.get(code)
        if link is None:
            return None
        if time.monotonic() > link.code_expires:
            self.forget_code(link)
            return None
        return link


relay = Relay()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _clean_code(code: str) -> str:
    return "".join(ch for ch in code.upper() if ch.isalnum())


async def _close(ws: WebSocket, code: int = 1000) -> None:
    try:
        await ws.close(code)
    except Exception:
        pass


# ── database helpers (run in a worker thread: the sockets live on the event loop) ─────────────────
def _device_by_token(token: str) -> tuple[int, str] | None:
    with database.SessionLocal() as db:
        d = db.query(FridayDevice).filter(FridayDevice.token_hash == _hash(token)).first()
        if d is None:
            return None
        owner = db.get(User, d.user_id)
        return (d.id, d.name) if owner is not None and not owner.is_banned else None


def _delete_device(device_id: int) -> None:
    with database.SessionLocal() as db:
        db.query(FridayDevice).filter(FridayDevice.id == device_id).delete()
        db.commit()


def _phone_allowed(token: str, device_id: int) -> bool:
    """Valid, unexpired login of an active account that owns this PC, with Friday mode switched on."""
    try:
        user_id = int(decode_token(token)["sub"])
    except Exception:
        return False
    with database.SessionLocal() as db:
        user = db.get(User, user_id)
        device = db.get(FridayDevice, device_id)
        return bool(user and not user.is_banned and device and device.user_id == user_id
                    and get_effective_features(db).get("friday_mode", True))


# ── the account's PCs ─────────────────────────────────────────────────────────────────────────────
class LinkRequest(BaseModel):
    code: str = Field(max_length=32)


def _public(d: FridayDevice) -> dict[str, Any]:
    return {"id": d.id, "name": d.name, "online": d.id in relay.online, "created_at": d.created_at.isoformat()}


@router.get("/friday/devices")
def list_devices(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(FridayDevice).filter(FridayDevice.user_id == user.id).order_by(FridayDevice.id).all()
    return {"devices": [_public(d) for d in rows]}


@router.post("/friday/link")
@limiter.limit("5/minute")
async def link_device(request: Request, body: LinkRequest, user: User = Depends(get_current_user),
                      db: Session = Depends(get_db)):
    """Redeem the code Friday gave the page on that PC: the PC becomes one of this account's devices."""
    bad = HTTPException(400, "That code is wrong or has expired.")
    link = relay.find_code(_clean_code(body.code))
    if link is None:
        raise bad
    relay.forget_code(link)                                   # one use, whatever happens next

    if link.device_id is not None:                            # known PC
        d = await run_in_threadpool(db.get, FridayDevice, link.device_id)
        if d is None:
            raise bad
        if d.user_id != user.id:                              # the person at the PC signed in with another account
            d.user_id = user.id
            await run_in_threadpool(db.commit)
            await run_in_threadpool(db.refresh, d)
            for phone in list(link.clients.values()):         # the previous account loses it at once
                await _close(phone, 4403)
        return {"device": _public(d)}

    def create() -> tuple[FridayDevice, str] | None:
        # The same PC after a reinstall: replace its old, dead entry.
        for old in db.query(FridayDevice).filter(FridayDevice.user_id == user.id, FridayDevice.name == link.name):
            if old.id not in relay.online:
                db.delete(old)
        db.flush()
        if db.query(FridayDevice).filter(FridayDevice.user_id == user.id).count() >= MAX_DEVICES:
            return None
        token = secrets.token_urlsafe(32)
        d = FridayDevice(user_id=user.id, name=link.name, token_hash=_hash(token))
        db.add(d)
        db.commit()
        db.refresh(d)
        return d, token
    made = await run_in_threadpool(create)
    if made is None:
        raise HTTPException(400, f"You can link up to {MAX_DEVICES} PCs. Remove one first.")
    d, token = made
    if not await link.send({"type": "linked", "token": token, "device_id": d.id}):
        await run_in_threadpool(_delete_device, d.id)
        raise HTTPException(409, "The PC disconnected. Try again with a new code.")
    link.device_id = d.id
    relay.online[d.id] = link
    return {"device": _public(d)}


@router.delete("/friday/devices/{device_id}")
async def remove_device(device_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    d = await run_in_threadpool(db.get, FridayDevice, device_id)
    if d is None or d.user_id != user.id:
        raise HTTPException(404, "PC not found")
    await run_in_threadpool(_delete_device, device_id)
    await _drop_pc(device_id)
    return {"ok": True}


async def _drop_pc(device_id: int) -> None:
    link = relay.online.pop(device_id, None)
    if link is not None:
        await link.send({"type": "unlinked"})
        for phone in list(link.clients.values()):              # now, not when the PC gets round to hanging up
            await _close(phone, 4403)
        link.clients.clear()
        await _close(link.ws)


# ── sockets ───────────────────────────────────────────────────────────────────────────────────────
async def _first(ws: WebSocket) -> dict[str, Any] | None:
    try:
        raw = await asyncio.wait_for(ws.receive_text(), HELLO_TIMEOUT_S)
    except (asyncio.TimeoutError, WebSocketDisconnect, RuntimeError, KeyError):
        return None
    return _parse(raw, MAX_PHONE_MSG)


def _parse(raw: str, limit: int) -> dict[str, Any] | None:
    if len(raw) > limit:
        return None
    try:
        msg = json.loads(raw)
    except ValueError:
        return None
    return msg if isinstance(msg, dict) and isinstance(msg.get("type"), str) else None


@router.websocket("/friday/pc")
async def pc_socket(ws: WebSocket):
    await ws.accept()
    hello = await _first(ws)
    if not hello or hello["type"] != "register":
        await _close(ws, 4400)
        return
    link = PcLink(ws, (str(hello.get("name") or "").strip() or "My PC")[:60])
    waiting = False
    token = hello.get("token")
    if isinstance(token, str) and token:
        found = await run_in_threadpool(_device_by_token, token)
        if found is None:
            await link.send({"type": "unlinked"})
            await _close(ws, 4403)
            return
        link.device_id = found[0]
        old = relay.online.get(link.device_id)
        relay.online[link.device_id] = link
        if old is not None:                                    # a half-dead connection of the same PC
            await _close(old.ws)
        await link.send({"type": "ready", "device_id": link.device_id})
    else:
        if relay.unlinked >= MAX_UNLINKED:
            await _close(ws, 4429)
            return
        relay.unlinked += 1
        waiting = True
        await link.send({"type": "code", "code": relay.issue_code(link), "expires_in": CODE_TTL_S})
    try:
        while True:
            # A PC that never gets linked must not hold a connection forever.
            timeout = CODE_TTL_S + 30 if link.device_id is None else None
            raw = await asyncio.wait_for(ws.receive_text(), timeout)
            msg = _parse(raw, MAX_MSG)
            if msg is None:
                continue
            kind = msg["type"]
            if kind == "data":
                phone = link.clients.get(str(msg.get("client")))
                if phone is not None and isinstance(msg.get("data"), str):
                    try:
                        await phone.send_text(msg["data"])
                    except Exception:
                        link.clients.pop(str(msg.get("client")), None)
            elif kind == "drop":
                phone = link.clients.pop(str(msg.get("client")), None)
                if phone is not None:
                    await _close(phone)
            elif kind == "new_code":
                await link.send({"type": "code", "code": relay.issue_code(link), "expires_in": CODE_TTL_S})
            elif kind == "cancel_code":
                relay.forget_code(link)
            elif kind == "unlink" and link.device_id is not None:
                await run_in_threadpool(_delete_device, link.device_id)
                break
    except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError, KeyError):
        pass
    finally:
        if waiting:
            relay.unlinked -= 1
        relay.forget_code(link)
        if link.device_id is not None and relay.online.get(link.device_id) is link:
            del relay.online[link.device_id]
        for phone in list(link.clients.values()):
            await _close(phone, 4404)
        link.clients.clear()
        await _close(ws)


@router.websocket("/friday/remote")
async def phone_socket(ws: WebSocket):
    """The login token comes in the first message, not the URL, so it never reaches an access log."""
    await ws.accept()

    async def say(msg: dict[str, Any]) -> None:
        await ws.send_text(json.dumps(msg))

    hello = await _first(ws)
    token, device_id = (hello or {}).get("token"), (hello or {}).get("device_id")
    if not hello or hello["type"] != "auth" or not isinstance(token, str) or type(device_id) is not int:
        await _close(ws, 4400)
        return
    if not await run_in_threadpool(_phone_allowed, token, device_id):
        await say({"type": "relay_error", "message": "Sign in again, or link this PC again."})
        await _close(ws, 4403)
        return
    link = relay.online.get(device_id)
    if link is None:
        await say({"type": "pc_offline"})
        await _close(ws, 4404)
        return
    if len(link.clients) >= MAX_CLIENTS:
        await say({"type": "relay_error", "message": "Too many devices are connected to this PC."})
        await _close(ws, 4429)
        return
    client = secrets.token_hex(8)
    link.clients[client] = ws
    try:
        await say({"type": "relay_ready"})
        await link.send({"type": "open", "client": client})
        window, count, checked = time.monotonic(), 0, time.monotonic()
        while True:
            raw = await ws.receive_text()
            now = time.monotonic()
            if now - window > 1:
                window, count = now, 0
            count += 1
            if len(raw) > MAX_PHONE_MSG or count > PHONE_RATE:
                break
            if now - checked > RECHECK_S:                      # signed out elsewhere, banned, unlinked or expired
                if not await run_in_threadpool(_phone_allowed, token, device_id):
                    break
                checked = now
            if not await link.send({"type": "data", "client": client, "data": raw}):
                break
    except (WebSocketDisconnect, RuntimeError, KeyError):
        pass
    finally:
        if link.clients.pop(client, None) is not None:
            await link.send({"type": "close", "client": client})
        await _close(ws)
