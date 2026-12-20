import asyncio
import concurrent.futures
import json

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from friday.bridge import FridayBridge, TokenStore, allowed_origins

FLUX = "http://localhost:3000"


class FakeController:
    def __init__(self): self.calls = []
    def start_task(self, text): self.calls.append(("task", text))
    def stop(self): self.calls.append(("stop",))
    def pause(self): self.calls.append(("pause",))
    def resume(self): self.calls.append(("resume",))
    def set_voice(self, on): self.calls.append(("voice", on))
    def resolve_approval(self, allow): self.calls.append(("approve", allow))


@pytest.fixture
def bridge(tmp_path):
    ctl = FakeController()
    answers = {"allow": True, "asked": []}

    def ask(origin):
        answers["asked"].append(origin)
        f = concurrent.futures.Future()
        f.set_result(answers["allow"])
        return f
    b = FridayBridge(ctl, TokenStore(tmp_path / "bridge.json"), "build test", ask, port=0)
    assert b.start()
    b.ctl, b.answers = ctl, answers
    yield b
    b.stop()


def run(coro):
    return asyncio.run(coro)


async def hello(b, origin=FLUX, token=None):
    ws = await connect(f"ws://127.0.0.1:{b.port}", origin=origin)
    await ws.send(json.dumps({"type": "hello", **({"token": token} if token else {})}))
    return ws


async def recv(ws, n=1):
    return [json.loads(await asyncio.wait_for(ws.recv(), 5)) for _ in range(n)]


def test_unknown_website_origin_is_refused_before_anything_is_read(bridge):
    async def go():
        with pytest.raises(InvalidStatus) as e:
            await connect(f"ws://127.0.0.1:{bridge.port}", origin="https://evil.example")
        assert e.value.response.status_code == 403
    run(go())
    assert bridge.answers["asked"] == []


def test_first_connection_needs_the_user_to_allow_then_a_token_works_without_asking(bridge):
    async def go():
        ws = await hello(bridge)
        pending, welcome = await recv(ws, 2)
        assert pending["type"] == "pair_pending"
        assert welcome["type"] == "welcome" and welcome["paired"] and welcome["token"] and welcome["version"] == "build test"
        await ws.close()
        ws2 = await hello(bridge, token=welcome["token"])
        (w2,) = await recv(ws2)
        assert w2["type"] == "welcome" and "token" not in w2
        await ws2.close()
    run(go())
    assert bridge.answers["asked"] == [FLUX]          # asked once, not on the reconnect


def test_denied_pairing_gets_no_token_and_cannot_send_tasks(bridge):
    bridge.answers["allow"] = False

    async def go():
        ws = await hello(bridge)
        pending, denied = await recv(ws, 2)
        assert denied["type"] == "pair_denied"
        with pytest.raises(ConnectionClosed):
            await ws.send(json.dumps({"type": "task", "text": "open notepad"}))
            await asyncio.wait_for(ws.recv(), 3)
    run(go())
    assert bridge.ctl.calls == []


def test_a_token_only_works_for_the_origin_it_was_issued_to(bridge):
    bridge.origins.append("http://localhost:4000")
    bridge.origins = bridge.origins                    # allowed in the handshake list below
    async def go():
        ws = await hello(bridge)
        *_, welcome = await recv(ws, 2)
        await ws.close()
        token = welcome["token"]
        assert bridge.tokens.valid(token, FLUX)
        assert not bridge.tokens.valid(token, "http://localhost:4000")
        assert not bridge.tokens.valid("x" * 43, FLUX)
    run(go())


def test_script_without_origin_and_without_token_is_refused(bridge):
    async def go():
        ws = await connect(f"ws://127.0.0.1:{bridge.port}")
        await ws.send(json.dumps({"type": "hello"}))
        (err,) = await recv(ws)
        assert err["type"] == "error"
    run(go())
    assert bridge.answers["asked"] == []              # no dialog for something that is not a browser page


def test_commands_reach_friday_and_bad_input_is_rejected(bridge):
    async def go():
        ws = await hello(bridge)
        *_, w = await recv(ws, 2)
        for m in ({"type": "task", "text": "  open calculator  "}, {"type": "pause"}, {"type": "resume"},
                  {"type": "voice", "on": True}, {"type": "stop"}):
            await ws.send(json.dumps(m))
        await ws.send(json.dumps({"type": "task", "text": "   "}))
        await ws.send(json.dumps({"type": "task", "text": "x" * 5000}))
        await ws.send("not json")
        await ws.send(json.dumps({"type": "launch_missiles"}))
        errs = await recv(ws, 4)
        assert all(e["type"] == "error" for e in errs)
    run(go())
    assert bridge.ctl.calls == [("task", "open calculator"), ("pause",), ("resume",), ("voice", True), ("stop",)]


def test_events_are_broadcast_and_new_clients_get_the_current_state(bridge):
    async def go():
        ws = await hello(bridge)
        *_, w = await recv(ws, 2)
        bridge.publish({"type": "phase", "kind": "acting", "text": "Typing"})
        bridge.publish({"type": "step", "text": "Open calculator", "state": "running"})
        bridge.publish({"type": "step", "text": "Open calculator", "state": "ok"})
        bridge.publish({"type": "running", "value": True})
        got = await recv(ws, 4)
        assert [g["type"] for g in got] == ["phase", "step", "step", "running"]
        await asyncio.sleep(0.1)
        ws2 = await hello(bridge, token=w["token"])
        (w2,) = await recv(ws2)
        st = w2["state"]
        assert st["phase"] == "acting" and st["running"] is True
        assert st["steps"] == [{"text": "Open calculator", "state": "ok"}]
    run(go())


def test_approval_can_only_answer_the_question_that_is_open(bridge):
    async def go():
        ws = await hello(bridge)
        await recv(ws, 2)
        await ws.send(json.dumps({"type": "approve", "id": "a1", "allow": True}))
        (err,) = await recv(ws)
        assert err["type"] == "error" and bridge.ctl.calls == []
        bridge.publish({"type": "approval", "id": "a1", "text": "Click Send?", "ms": 15000})
        await recv(ws)
        await ws.send(json.dumps({"type": "approve", "id": "a0", "allow": True}))      # stale id
        await recv(ws)
        await ws.send(json.dumps({"type": "approve", "id": "a1", "allow": False}))
        await asyncio.sleep(0.2)
    run(go())
    assert bridge.ctl.calls == [("approve", False)]


def test_extra_origins_come_from_settings_and_environment(monkeypatch):
    monkeypatch.setenv("FRIDAY_ALLOWED_ORIGINS", "https://flux.example.com/, not-a-url")
    assert allowed_origins(["http://localhost:4000"]) == [
        "http://localhost:3000", "http://127.0.0.1:3000", "https://close-ai-ai.vercel.app", "http://localhost:4000", "https://flux.example.com"]


def test_token_store_survives_restart_and_can_be_revoked(tmp_path):
    a = TokenStore(tmp_path / "t.json")
    tok = a.issue(FLUX)
    b = TokenStore(tmp_path / "t.json")
    assert b.valid(tok, FLUX)
    b.revoke_all()
    assert not TokenStore(tmp_path / "t.json").valid(tok, FLUX)


def test_speech_does_not_replace_the_current_activity(bridge):
    bridge.publish({"type": "phase", "kind": "acting", "text": "Typing"})
    bridge.publish({"type": "phase", "kind": "said", "text": "On it"})
    assert bridge.state["phase"] == "acting" and bridge.state["text"] == "Typing"
