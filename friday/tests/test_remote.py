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
        f.set_result(False)
        return f
    bridge = FridayBridge(ctl, TokenStore(tmp_path / "bridge.json"), "build test", never, port=0)
    assert bridge.start()
    server = FakeServer()
    seen = []
    link = RemoteLink(bridge, f"http://127.0.0.1:{server.port}", MemorySecret(), lambda s, i: seen.append((s, i)), "Home PC")
    yield ctl, bridge, server, link, seen
    link.stop()
    time.sleep(0.1)
    bridge.stop()


def pair(server, link, client="p1"):
    link.request_code()
    assert wait(lambda: link.status == "waiting")
    server.send(type="linked", token="pc-token", device_id=7)
    server.send(type="open", client=client)
    server.phone(client, type="hello", code=link.info)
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


def test_code_pairs_a_phone_and_its_token_works_later(env):
    ctl, bridge, server, link, _ = env
    welcome = pair(server, link)
    assert welcome["type"] == "welcome" and welcome["token"] and link.status == "online"
    assert link.secret.get() == "pc-token"
    server.phone("p1", type="task", text="open Notepad")
    assert wait(lambda: ("task", "open Notepad") in ctl.calls)
    bridge.publish({"type": "caption", "text": "hi"})
    assert wait(lambda: {"type": "caption", "text": "hi"} in server.replies("p1"))
    server.send(type="open", client="p2")
    server.phone("p2", type="hello", token=welcome["token"])
    assert wait(lambda: server.replies("p2"))
    assert server.replies("p2")[0]["type"] == "welcome" and "token" not in server.replies("p2")[0]


def test_phone_without_code_or_token_gets_nothing(env):
    ctl, _, server, link, _ = env
    pair(server, link)
    for i, hello in enumerate([{}, {"code": "ABCD2345"}, {"token": "x" * 40}, {"code": 5}]):      # the code was used up
        c = f"bad{i}"
        server.send(type="open", client=c)
        server.phone(c, type="hello", **hello)
        server.phone(c, type="task", text="evil")
        assert wait(lambda: {"type": "drop", "client": c} in server.got)
        assert [r["type"] for r in server.replies(c)] == ["need_code"]
    assert ("task", "evil") not in ctl.calls


def test_a_few_wrong_tries_burn_the_code(env):
    _, _, server, link, _ = env
    link.request_code()
    assert wait(lambda: link.status == "waiting")
    server.send(type="linked", token="t", device_id=7)
    code = link.info
    for i in range(6):
        c = f"g{i}"
        server.send(type="open", client=c)
        server.phone(c, type="hello", code="AAAAAAAA" if i < 5 else code)
        assert wait(lambda: server.replies(c))
        assert server.replies(c)[0]["type"] == "need_code"


def test_phone_cannot_switch_on_the_pc_microphone(env):
    ctl, _, server, link, _ = env
    pair(server, link)
    server.phone("p1", type="voice", on=True)
    assert wait(lambda: any(r["type"] == "error" for r in server.replies("p1")))
    assert not any(c[0] == "voice" for c in ctl.calls)


def test_reconnects_by_itself_and_unlink_forgets_everything(env):
    _, bridge, server, link, _ = env
    token = pair(server, link)["token"]
    asyncio.run_coroutine_threadsafe(server.ws.close(), server.loop).result(5)
    assert wait(lambda: len(server.registers) == 2 and link.status == "online", 8)
    assert server.registers[1]["token"] == "pc-token"
    link.request_code()                                          # a second phone on a linked PC
    assert wait(lambda: link.info == "WXYZ6789")
    link.unlink()
    assert wait(lambda: link.status == "off")
    assert link.secret.get() is None and not bridge.tokens.valid(token, "flux-remote:7")
    assert {"type": "unlink"} in server.got


def test_removed_on_the_web_stops_for_good(env):
    _, _, server, link, _ = env
    pair(server, link)
    server.send(type="unlinked")
    assert wait(lambda: link.status == "unlinked")
    time.sleep(0.3)
    assert link.secret.get() is None and len(server.registers) == 1
