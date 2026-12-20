"""Phone access: what the PC accepts through the Flux server. A small fake server stands in for the real relay."""
import asyncio
import concurrent.futures
import json
import threading
import time

import pytest

from friday.bridge import FridayBridge, TokenStore
from friday.remote import RemoteError, RemoteLink, socket_url
from tests.test_bridge import FakeController


class MemorySecret:
    def __init__(self, value=None): self.value = value
    def get(self): return self.value
    def set(self, v): self.value = v


class FakeServer:
    """Speaks the PC side of /friday/pc."""
    def __init__(self):
        self.got, self.ws, self.registers = [], None, []
        self.ready = threading.Event()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_until_complete, args=(self._main(),), daemon=True).start()
        assert self.ready.wait(5)

    async def _main(self):
        from websockets.asyncio.server import serve
        async with serve(self._handle, "127.0.0.1", 0) as s:
            self.port = s.sockets[0].getsockname()[1]
            self.ready.set()
            await asyncio.Future()

    async def _handle(self, ws):
        self.ws = ws
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "register":
                self.registers.append(m)
                await ws.send(json.dumps({"type": "ready", "device_id": 7} if m.get("token") else
                                         {"type": "code", "code": "ABCD2345", "expires_in": 300}))
            elif m["type"] == "new_code":
                await ws.send(json.dumps({"type": "code", "code": "WXYZ6789", "expires_in": 300}))
            else:
                self.got.append(m)

    def send(self, **m):
        asyncio.run_coroutine_threadsafe(self.ws.send(json.dumps(m)), self.loop).result(5)

    def phone(self, client, **m):
        self.send(type="data", client=client, data=json.dumps(m))

    def replies(self, client):
        return [json.loads(m["data"]) for m in self.got if m["type"] == "data" and m["client"] == client]


def wait(pred, sec=5):
    end = time.time() + sec
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def env(tmp_path):
    ctl = FakeController()

    def never(origin):
        f = concurrent.futures.Future()
        f.set_result(origin.startswith("http"))
        return f
    bridge = FridayBridge(ctl, TokenStore(tmp_path / "bridge.json"), "build test", never, port=0)
    assert bridge.start()
    server = FakeServer()
    seen = []
    link = RemoteLink(bridge, f"http://127.0.0.1:{server.port}", MemorySecret(), lambda s, i: seen.append((s, i)), "Home PC")
    bridge.remote = link
    yield ctl, bridge, server, link, seen
    link.stop()
    time.sleep(0.1)
    bridge.stop()


def get_code(link, server=None):
    fut = asyncio.run_coroutine_threadsafe(link.link_code(server or link.server), link.bridge._loop)
    return fut.result(5)


def pair(server, link, client="p1"):
    assert get_code(link) in ("ABCD2345", "WXYZ6789")
    server.send(type="linked", token="pc-token", device_id=7)
    server.send(type="open", client=client)
    server.phone(client, type="hello")
    assert wait(lambda: server.replies(client))
    return server.replies(client)[0]


@pytest.mark.parametrize("bad", ["http://192.168.1.5:8000", "http://example.com", "ftp://x.example", "", "example.com",
                                 "https://user:pw@example.com", "https://example.com?x=1"])
def test_only_encrypted_servers_are_accepted(bad):
    with pytest.raises(RemoteError):
        socket_url(bad)


def test_server_addresses():
    assert socket_url("https://flux.example/") == "wss://flux.example/friday/pc"
    assert socket_url("http://127.0.0.1:8000") == "ws://127.0.0.1:8000/friday/pc"


def test_nothing_connects_until_the_person_asks(env):
    _, _, server, link, seen = env
    link.start()
    time.sleep(0.3)
    assert server.registers == [] and seen == []


def test_same_account_works_at_once_and_the_pc_is_told(env):
    ctl, bridge, server, link, _ = env
    told = []
    link.on_phone = lambda: told.append(1)
    welcome = pair(server, link)
    assert welcome["type"] == "welcome" and "token" not in welcome and "device_id" not in welcome
    assert link.status == "online" and link.secret.get() == "pc-token" and told == [1]
    server.phone("p1", type="task", text="open Notepad")
    assert wait(lambda: ("task", "open Notepad") in ctl.calls)
    bridge.publish({"type": "caption", "text": "hi"})
    assert wait(lambda: {"type": "caption", "text": "hi"} in server.replies("p1"))


def test_a_page_cannot_pick_another_server_or_link_when_switched_off(env):
    _, _, server, link, _ = env
    assert get_code(link, "https://evil.example") is None
    link.enabled = False
    assert get_code(link) is None and server.registers == []


def test_the_page_on_this_pc_gets_the_code_but_a_phone_does_not(env):
    from tests.test_bridge import hello, recv
    _, bridge, server, link, _ = env

    async def go():
        ws = await hello(bridge)
        _, welcome = await recv(ws, 2)
        assert welcome["device_id"] is None
        await ws.send(json.dumps({"type": "link_account", "server": link.server}))
        assert await recv(ws) == [{"type": "link_code", "code": "ABCD2345"}]
        await ws.close()
    asyncio.run(go())
    pair(server, link)
    server.phone("p1", type="link_account", server=link.server)
    assert wait(lambda: any(r["type"] == "error" for r in server.replies("p1")))


def test_phone_cannot_switch_on_the_pc_microphone(env):
    ctl, _, server, link, _ = env
    pair(server, link)
    server.phone("p1", type="voice", on=True)
    assert wait(lambda: any(r["type"] == "error" for r in server.replies("p1")))
    assert not any(c[0] == "voice" for c in ctl.calls)


def test_reconnects_by_itself_and_unlink_forgets_everything(env):
    _, bridge, server, link, _ = env
    pair(server, link)
    asyncio.run_coroutine_threadsafe(server.ws.close(), server.loop).result(5)
    assert wait(lambda: len(server.registers) == 2 and link.status == "online", 8)
    assert server.registers[1]["token"] == "pc-token"
    assert get_code(link) == "WXYZ6789"                          # another account page on a PC that is linked already
    link.turn_off()
    assert wait(lambda: link.status == "off")
    assert link.secret.get() is None
    assert {"type": "unlink"} in server.got


def test_removed_on_the_web_stops_for_good(env):
    _, _, server, link, _ = env
    pair(server, link)
    server.send(type="unlinked")
    assert wait(lambda: link.status == "unlinked")
    time.sleep(0.3)
    assert link.secret.get() is None and len(server.registers) == 1
