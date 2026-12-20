"""Friday from your phone: this PC connects OUT to the Flux server, so no port is opened on your network.

Same account, any device. The Flux page on this PC, which the person here allowed, ties the PC to the signed-in account
by itself (link_account: we fetch a one-time code from the server and the page redeems it; nobody types anything). After
that, devices signed in to that account reach Friday without further steps. That makes the account login the key, so:

* the server only lets the owning account through (backend/app/api/routes/friday.py),
* this PC shows a notice whenever another device connects, and phone access can be switched off here,
* another device can never switch on this PC's microphone, and risky steps still need an approval.

The server address must be https (plain http is accepted for this PC only, for development).
"""
from __future__ import annotations

import asyncio
import json
import platform
from typing import Any, Callable
from urllib.parse import urlsplit

from .bridge import FridayBridge

SERVICE = "friday-remote"
CODE_WAIT_S = 90.0            # a sleeping free server can take a minute to wake up
MAX_PHONES = 5
RETRY_MAX_S = 60.0


class RemoteError(ValueError):
    pass


def socket_url(server: str) -> str:
    """https://host -> wss://host/friday/pc. Refuses anything that would travel unencrypted over a network."""
    u = urlsplit(server.strip().rstrip("/"))
    host = u.hostname or ""
    if u.username or u.password or u.query or u.fragment or not host:
        raise RemoteError("Enter the Flux server address, for example https://your-server.example")
    if u.scheme == "https":
        scheme = "wss"
    elif u.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        scheme = "ws"
    else:
        raise RemoteError("The server address must start with https://")
    return f"{scheme}://{u.netloc}{u.path}/friday/pc"


class KeyringSecret:
    """The PC's own server token, in Windows Credential Manager."""

    def get(self) -> str | None:
        try:
            import keyring
            return keyring.get_password(SERVICE, "device-token")
        except Exception:
            return None

    def set(self, value: str | None) -> None:
        import keyring
        if value:
            keyring.set_password(SERVICE, "device-token", value)
            return
        try:
            keyring.delete_password(SERVICE, "device-token")
        except Exception:
            pass


class PhoneSocket:
    """One phone, seen by the bridge as if it were a websocket connection."""
    remote = True

    def __init__(self, link: "RemoteLink", client: str) -> None:
        self.link, self.client = link, client
        self.inbox: asyncio.Queue[str | None] = asyncio.Queue(maxsize=100)

    async def send(self, data: str) -> None:
        await self.link.send({"type": "data", "client": self.client, "data": data})

    async def recv(self) -> str:
        item = await self.inbox.get()
        if item is None:
            raise ConnectionError("phone disconnected")
        return item

    def __aiter__(self) -> "PhoneSocket":
        return self

    async def __anext__(self) -> str:
        item = await self.inbox.get()
        if item is None:
            raise StopAsyncIteration
        return item


class RemoteLink:
    """Keeps the outgoing connection alive on the bridge's event loop. Public methods are safe from any thread.
    on_change(status, info): off | connecting | online | offline | unlinked | error (info=why)."""

    def __init__(self, bridge: FridayBridge, server: str, secret: Any = None,
                 on_change: Callable[[str, str], None] | None = None, name: str | None = None,
                 enabled: bool = True) -> None:
        self.bridge, self.server = bridge, server
        self.secret = secret or KeyringSecret()
        self.on_change = on_change or (lambda status, info: None)
        self.on_phone: Callable[[], None] = lambda: None      # another device just connected
        self.name = name or platform.node() or "My PC"
        self.status, self.info = "off", ""
        self.enabled = enabled                # the person can switch phone access off; pages then cannot link
        self.device_id: int | None = None
        self.phones: dict[str, PhoneSocket] = {}
        self._code: asyncio.Future[str] | None = None
        self._ws: Any = None
        self._want_code = False
        self._task: asyncio.Task | None = None

    # ---- from the UI (any thread) -----------------------------------------------------------
    @property
    def linked(self) -> bool:
        return bool(self.secret.get())

    def start(self) -> None:
        """Reconnect at startup. Does nothing unless this PC was linked before."""
        if self.enabled and self.linked:
            self._call(self._ensure)

    def turn_off(self) -> None:
        self.enabled = False
        self._call(self._unlink)

    def stop(self) -> None:
        self._call(self._stop)

    def _call(self, fn: Callable[[], Any]) -> None:
        loop = self.bridge._loop
        if loop is not None and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(fn(), loop)

    # ---- on the bridge loop -------------------------------------------------------------------
    def _set(self, status: str, info: str = "") -> None:
        self.status, self.info = status, info
        self.on_change(status, info)

    async def _ensure(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self._run())

    async def link_code(self, server: Any) -> str | None:
        """A one-time code for the page that asked. None when phone access is off, the page uses another server than
        this PC trusts (the page never chooses where we connect), or the server cannot be reached."""
        if not self.enabled or not isinstance(server, str) or server.rstrip("/") != self.server.rstrip("/"):
            return None
        if self._code is None or self._code.done():
            self._code = asyncio.get_running_loop().create_future()
            self._want_code = True
            if self._ws is not None:
                await self.send({"type": "new_code"})
            else:
                await self._stop(quiet=True)                    # do not sit out a long reconnect delay
                await self._ensure()
        try:
            return await asyncio.wait_for(asyncio.shield(self._code), CODE_WAIT_S)
        except asyncio.TimeoutError:
            return None
        finally:
            self._want_code = False

    async def _unlink(self) -> None:
        await self.send({"type": "unlink"})
        self._forget()
        await self._stop()

    def _forget(self) -> None:
        self.secret.set(None)
        self.device_id = None

    async def _stop(self, quiet: bool = False) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._hang_up()
        if not quiet:
            self._want_code = False
            self._set("off")

    def _hang_up(self) -> None:
        self._ws = None
        for phone in self.phones.values():
            self._close_phone(phone)
        self.phones.clear()

    @staticmethod
    def _close_phone(phone: PhoneSocket) -> None:
        while phone.inbox.full():
            phone.inbox.get_nowait()
        phone.inbox.put_nowait(None)

    async def send(self, msg: dict[str, Any]) -> None:
        ws = self._ws
        if ws is not None:
            try:
                await ws.send(json.dumps(msg, ensure_ascii=False))
            except Exception:
                pass

    async def _run(self) -> None:
        from websockets.asyncio.client import connect
        delay = 1.0
        try:
            url = socket_url(self.server)
        except RemoteError as e:
            self._set("error", str(e))
            return
        while self.linked or self._want_code:
            self._set("connecting")
            try:
                async with connect(url, max_size=128 * 1024, ping_interval=20, ping_timeout=20, open_timeout=60) as ws:
                    token = self.secret.get()
                    await ws.send(json.dumps({"type": "register", "name": self.name, **({"token": token} if token else {})}))
                    self._ws = ws
                    async for raw in ws:
                        msg = FridayBridge._parse(raw)
                        if msg is None:
                            continue
                        if msg["type"] in ("ready", "linked"):
                            delay = 1.0
                        if await self._on(msg) is False:
                            return
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            finally:
                self._hang_up()
            if not self.linked:
                # The page did not finish, or the server could not be reached: the next page visit tries again.
                self._want_code = False
                self._set("error", "Could not reach the Flux server. It is tried again when you open Friday in Flux.")
                return
            self._set("offline")
            await asyncio.sleep(delay)
            delay = min(delay * 2, RETRY_MAX_S)

    async def _on(self, msg: dict[str, Any]) -> bool | None:
        kind, client = msg["type"], str(msg.get("client"))
        if kind == "code":
            if self._code is not None and not self._code.done():
                self._code.set_result(str(msg.get("code")))
        elif kind == "linked":
            self.device_id = int(msg["device_id"])
            self.secret.set(str(msg["token"]))
            self._set("online")
        elif kind == "ready":
            self.device_id = int(msg["device_id"])
            self._set("online")
            if self._want_code:
                await self.send({"type": "new_code"})
        elif kind == "unlinked":                                # removed from the account on the web side
            self._forget()
            self._want_code = False
            self._set("unlinked")
            return False
        elif kind == "open" and self.device_id is not None and len(self.phones) < MAX_PHONES:
            phone = self.phones[client] = PhoneSocket(self, client)
            asyncio.ensure_future(self._serve_phone(phone))
            self.on_phone()
        elif kind == "data" and client in self.phones and isinstance(msg.get("data"), str):
            phone = self.phones[client]
            if phone.inbox.full():
                self._close_phone(phone)
            else:
                phone.inbox.put_nowait(msg["data"])
        elif kind == "close" and client in self.phones:
            self._close_phone(self.phones.pop(client))
        return None

    async def _serve_phone(self, phone: PhoneSocket) -> None:
        try:
            await self.bridge._handler(phone)
        finally:
            if self.phones.get(phone.client) is phone:          # we ended it (refused): tell the server
                del self.phones[phone.client]
                await self.send({"type": "drop", "client": phone.client})
