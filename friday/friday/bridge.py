"""Local bridge: lets the Flux web app (a browser tab) drive Friday, which runs on this PC.

A web page cannot move the mouse or capture the screen, so Friday stays a desktop program and this module opens a small
WebSocket server that ONLY listens on 127.0.0.1. Because it can operate the whole PC, it is locked down:

* Browsers must come from an allowed origin (Flux, by default http://localhost:3000 and the live site). A website you happen to
  visit sends its own Origin and is refused before any message is read. Clients with no Origin (scripts on this PC)
  can only use a token that was issued earlier.
* The first time Flux connects, the user must click Allow in a dialog on the PC. That issues a random token which the
  browser keeps; later connections present it. Tokens are stored in the Friday data folder and can be revoked there.
* Unauthenticated connections can do nothing but say hello (10 s to do it). Sizes and rates are capped.
* Risky actions still ask for approval exactly as before, and the approval is also shown in the Flux page.

Protocol (JSON text frames)
  client -> server: hello{token?} | task{text} | stop | pause | resume | voice{on} | approve{id,allow} | ping
  server -> client: welcome{paired,token?,version,state} | pair_pending | pair_denied | phase{kind,text} | caption{text}
                    | heard{text} | step{text,state} | approval{id,text,ms} | approval_closed | running{value}
                    | paused{value} | error{message} | pong
  account linking (pages on this PC only): link_account{server} -> link_code{code|null}; see remote.py
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol

DEFAULT_PORT = 8765
DEFAULT_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000", "https://close-ai-ai.vercel.app")   # dev, and the live site
MAX_TASK_CHARS = 2000
HELLO_TIMEOUT_S = 10.0
PAIR_TIMEOUT_S = 60.0
MAX_STEPS_KEPT = 8


class Controller(Protocol):
    """What the bridge may ask Friday to do. Implemented by the app (and by fakes in tests)."""
    def start_task(self, text: str) -> None: ...
    def stop(self) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def set_voice(self, on: bool) -> None: ...
    def resolve_approval(self, allow: bool) -> None: ...


class TokenStore:
    """Paired browsers. A token is 256 random bits; only its owner origin is recorded next to it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.tokens: dict[str, dict[str, Any]] = {}
        try:
            data = json.loads(path.read_text("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("tokens"), dict):
                self.tokens = {k: v for k, v in data["tokens"].items() if isinstance(k, str) and isinstance(v, dict)}
        except (OSError, ValueError):
            pass

    def issue(self, origin: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self.tokens[token] = {"origin": origin, "created": int(time.time())}
            self._save()
        return token

    def valid(self, token: Any, origin: str | None) -> bool:
        if not isinstance(token, str) or not token:
            return False
        with self._lock:
            ok = False
            for known, meta in self.tokens.items():      # constant-time compare against every stored token
                if hmac.compare_digest(known, token):
                    ok = True if origin is None or meta.get("origin") == origin else ok
            return ok

    def revoke_all(self) -> None:
        with self._lock:
            self.tokens.clear()
            self._save()

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"tokens": self.tokens}), "utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass


def allowed_origins(extra: list[str] | None = None) -> list[str]:
    """Flux's own origins plus anything the user added (settings or FRIDAY_ALLOWED_ORIGINS)."""
    out = list(DEFAULT_ORIGINS)
    for o in (extra or []) + [x.strip() for x in os.environ.get("FRIDAY_ALLOWED_ORIGINS", "").split(",")]:
        o = (o or "").strip().rstrip("/")
        if o.startswith(("http://", "https://")) and o not in out:
            out.append(o)
    return out


class FridayBridge:
    def __init__(self, controller: Controller, token_store: TokenStore, version: str,
                 ask_pair: Callable[[str], "concurrent.futures.Future[bool]"], *, port: int = DEFAULT_PORT,
                 origins: list[str] | None = None, host: str = "127.0.0.1") -> None:
        self.controller = controller
        self.tokens = token_store
        self.version = version
        self.ask_pair = ask_pair
        self.host = host
        self.port = port
        self.origins = allowed_origins(origins)
        self.state: dict[str, Any] = {"running": False, "paused": False, "voice": False, "phase": "idle", "text": "",
                                      "caption": "", "steps": [], "approval": None}
        self._clients: set[Any] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self.error: str | None = None
        self._pairing = False
        self.remote: Any = None              # RemoteLink, when phones may reach this PC
        self._approval_seq = 0

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self, timeout: float = 5.0) -> bool:
        self._thread = threading.Thread(target=self._run, name="friday-bridge", daemon=True)
        self._thread.start()
        self._ready.wait(timeout)
        return self.error is None and self._ready.is_set()

    def stop(self) -> None:
        loop, ev = self._loop, self._stop
        if loop and ev:
            loop.call_soon_threadsafe(ev.set)
        if self._thread:
            self._thread.join(3)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except Exception as e:                       # port busy, etc.
            self.error = str(e)
            self._ready.set()
        finally:
            loop.close()

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve
        self._stop = asyncio.Event()
        async with serve(self._handler, self.host, self.port, origins=[*self.origins, None], max_size=64 * 1024,
                         ping_interval=20, ping_timeout=20) as server:
            self.port = server.sockets[0].getsockname()[1]          # the real port when 0 was asked for
            self._ready.set()
            await self._stop.wait()

    # ---- events from Friday (any thread) ---------------------------------------------------
    def publish(self, msg: dict[str, Any]) -> None:
        self._track(msg)
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._broadcast, msg)

    def _track(self, msg: dict[str, Any]) -> None:
        t, st = msg.get("type"), self.state
        if t == "phase" and msg.get("kind") != "said":      # speech is shown as a caption; it is not a different activity
            st["phase"], st["text"] = msg.get("kind", ""), msg.get("text", "")
        elif t == "caption":
            st["caption"] = (st["caption"] + msg.get("text", ""))[-300:]
        elif t == "step":
            steps = st["steps"]
            if msg["state"] != "running" and steps and steps[-1]["text"] == msg["text"] and steps[-1]["state"] == "running":
                steps[-1]["state"] = msg["state"]
            else:
                steps.append({"text": msg["text"], "state": msg["state"]})
            del steps[:-MAX_STEPS_KEPT]
        elif t == "running":
            st["running"] = bool(msg.get("value"))
            if not st["running"]:
                st["voice"] = False
        elif t == "paused":
            st["paused"] = bool(msg.get("value"))
        elif t == "approval":
            st["approval"] = {"id": msg["id"], "text": msg["text"], "ms": msg["ms"]}
        elif t == "approval_closed":
            st["approval"] = None
        elif t == "voice":
            st["voice"] = bool(msg.get("value"))
        if t == "phase" and msg.get("kind") in ("connecting",) and not msg.get("text"):
            st["steps"], st["caption"] = [], ""

    def next_approval_id(self) -> str:
        self._approval_seq += 1
        return f"a{self._approval_seq}"

    def _broadcast(self, msg: dict[str, Any]) -> None:
        data = json.dumps(msg, ensure_ascii=False)
        for ws in list(self._clients):
            asyncio.ensure_future(self._send(ws, data))

    @staticmethod
    async def _send(ws, data: str) -> None:
        try:
            await ws.send(data)
        except Exception:
            pass

    # ---- one browser connection ------------------------------------------------------------
    async def _handler(self, ws) -> None:
        remote = getattr(ws, "remote", False)                  # a phone, carried by the Flux server (see remote.py)
        origin = ws.request.headers.get("Origin") if getattr(ws, "request", None) else None
        try:
            raw = await asyncio.wait_for(ws.recv(), HELLO_TIMEOUT_S)
            hello = self._parse(raw)
            if not hello or hello.get("type") != "hello":
                await self._err(ws, "Say hello first.")
                return
            token = hello.get("token")
            if remote or self.tokens.valid(token, origin):     # remote: the server checked it is this PC's own account
                await self._welcome(ws, paired=True)
            elif origin is None:
                await self._err(ws, "Not paired. Connect from the Flux page and allow it on the PC.")
                return
            else:
                if self._pairing:
                    await self._err(ws, "Another pairing request is already waiting on the PC.")
                    return
                self._pairing = True
                try:
                    await ws.send(json.dumps({"type": "pair_pending"}))
                    fut = self.ask_pair(origin)
                    allowed = await asyncio.wait_for(asyncio.wrap_future(fut), PAIR_TIMEOUT_S)
                except (asyncio.TimeoutError, Exception):
                    allowed = False
                finally:
                    self._pairing = False
                if not allowed:
                    await ws.send(json.dumps({"type": "pair_denied"}))
                    return
                await self._welcome(ws, paired=True, token=self.tokens.issue(origin))
            self._clients.add(ws)
            async for raw in ws:
                msg = self._parse(raw)
                if msg is None:
                    await self._err(ws, "Unreadable message.")
                    continue
                await self._dispatch(ws, msg)
        except asyncio.TimeoutError:
            pass
        except Exception:
            pass
        finally:
            self._clients.discard(ws)

    @staticmethod
    def _parse(raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, str):
            return None
        try:
            msg = json.loads(raw)
        except ValueError:
            return None
        return msg if isinstance(msg, dict) and isinstance(msg.get("type"), str) else None

    async def _welcome(self, ws, paired: bool, token: str | None = None) -> None:
        msg: dict[str, Any] = {"type": "welcome", "paired": paired, "version": self.version, "state": self.state}
        if self.remote is not None and not getattr(ws, "remote", False):
            msg["device_id"] = self.remote.device_id      # so the page knows whether its account already has this PC
        if token:
            msg["token"] = token
        await ws.send(json.dumps(msg, ensure_ascii=False))

    @staticmethod
    async def _err(ws, message: str) -> None:
        try:
            await ws.send(json.dumps({"type": "error", "message": message}))
        except Exception:
            pass

    async def _link_account(self, ws, server: Any) -> None:
        """The signed-in page on this PC ties the PC to its account, so the same account works from a phone."""
        code = await self.remote.link_code(server) if self.remote is not None else None
        try:
            await ws.send(json.dumps({"type": "link_code", "code": code}))
        except Exception:
            pass

    async def _dispatch(self, ws, msg: dict[str, Any]) -> None:
        t, c = msg["type"], self.controller
        try:
            if t == "ping":
                await ws.send('{"type":"pong"}')
            elif t == "task":
                text = msg.get("text")
                if not isinstance(text, str) or not text.strip():
                    await self._err(ws, "Task text is empty.")
                elif len(text) > MAX_TASK_CHARS:
                    await self._err(ws, f"Task is too long (max {MAX_TASK_CHARS} characters).")
                else:
                    c.start_task(text.strip())
            elif t == "stop":
                c.stop()
            elif t == "pause":
                c.pause()
            elif t == "resume":
                c.resume()
            elif t == "link_account" and not getattr(ws, "remote", False):
                asyncio.ensure_future(self._link_account(ws, msg.get("server")))
            elif t == "voice" and getattr(ws, "remote", False):      # nobody switches on this PC's microphone from afar
                await self._err(ws, "Voice on the PC can only be started at the PC.")
            elif t == "voice":
                c.set_voice(bool(msg.get("on")))
            elif t == "approve":
                pending = self.state.get("approval")
                if pending and msg.get("id") == pending["id"]:      # only the question that is actually open
                    c.resolve_approval(bool(msg.get("allow")))
                else:
                    await self._err(ws, "That approval is no longer open.")
            else:
                await self._err(ws, f"Unknown message type '{t[:30]}'.")
        except Exception as e:                       # a controller problem must not drop the connection
            await self._err(ws, f"Friday could not do that: {e}")
