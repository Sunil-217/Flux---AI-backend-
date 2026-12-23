import threading
import time

import pytest

from friday import config, screen, winutil
from friday.agent import Agent, build_config
from friday.executor import Executor
from tests.conftest import FakeConnect, FakeInput, FakeSession, make_frame, server_content, tool_call


def make_agent(script, approve=None, persistent=False, auto_resume=True, **kw):
    s = config.Settings(settle=0.2, log_level="off", persistent=persistent, auto_resume=auto_resume)
    fake_in = FakeInput()
    ex = Executor(fake_in, capture_fn=lambda: make_frame())
    sess = FakeSession(script)
    agent = Agent(s, ex, connect=FakeConnect(sess), api_key=lambda: "k", **kw)
    events = []
    agent.on_phase = lambda k, t: events.append((k, t))
    agent.on_request_approval = lambda text, ms: events.append(("approval", text)) or (
        approve is not None and agent.resolve_approval(approve))
    return agent, sess, fake_in, events


def wait_for(cond, timeout=8):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def obs_of(sess):
    # observation id is in the text of the last content turn
    for kind, *rest in reversed(sess.sent):
        if kind == "content":
            for part in rest[0].parts:
                if part.text and "observationID:" in part.text:
                    return part.text.split("observationID:")[1].split()[0]


def test_build_config_is_valid():
    cfg = build_config(config.Settings(), "handle123")
    assert cfg.session_resumption.handle == "handle123"
    assert cfg.tools[0].function_declarations[0].name == "computer"


def test_full_task_runs_batch_then_done():
    holder = {}

    def first(sess):
        return [tool_call("press tab\nclick 500,500\ntype hello", obs_of(sess))]

    def second(sess):
        return [tool_call("done Typed hello", obs_of(sess), "c2")]

    agent, sess, fake_in, events = make_agent([first, second])
    agent.start("type hello")
    assert wait_for(lambda: any(k == "finished" for k, _ in events)), events
    kinds = [c[0] for c in fake_in.calls]
    assert "click" in kinds and ("type", "hello") in fake_in.calls and ("press", ("tab",), 1) in fake_in.calls
    assert ("finished", "Typed hello") in events
    assert agent.running is False


def test_stale_observation_id_is_rejected_without_acting():
    def first(sess):
        return [tool_call("click 500,500", "wrong-id")]

    def second(sess):
        return [tool_call("done ok", obs_of(sess), "c2")]

    agent, sess, fake_in, events = make_agent([first, second])
    agent.start("x")
    assert wait_for(lambda: any(k == "finished" for k, _ in events)), events
    assert not any(c[0] == "click" for c in fake_in.calls)
    texts = [p.text for kind, *r in sess.sent if kind == "content" for p in r[0].parts if p.text]
    assert any("did not match" in t for t in texts)


def test_enter_needs_approval_and_denial_blocks_it():
    def first(sess):
        return [tool_call("press enter", obs_of(sess))]

    def second(sess):
        return [tool_call("done stopped", obs_of(sess), "c2")]

    agent, sess, fake_in, events = make_agent([first, second], approve=False)
    agent.start("x")
    assert wait_for(lambda: any(k == "finished" for k, _ in events)), events
    assert any(k == "approval" for k, _ in events)
    assert not any(c[0] == "press" for c in fake_in.calls)
    texts = [p.text for kind, *r in sess.sent if kind == "content" for p in r[0].parts if p.text]
    assert any("Approval declined" in t for t in texts)


def test_enter_runs_after_approval():
    def first(sess):
        return [tool_call("press enter", obs_of(sess))]

    def second(sess):
        return [tool_call("done sent", obs_of(sess), "c2")]

    agent, sess, fake_in, events = make_agent([first, second], approve=True)
    agent.start("x")
    assert wait_for(lambda: any(k == "finished" for k, _ in events)), events
    assert ("press", ("enter",), 1) in fake_in.calls


def test_failure_skips_rest_and_releases():
    def first(sess):
        return [tool_call("type a\nbogus command\ntype b", obs_of(sess))]

    def second(sess):
        return [tool_call("done ok", obs_of(sess), "c2")]

    agent, sess, fake_in, events = make_agent([first, second])
    agent.start("x")
    assert wait_for(lambda: any(k == "finished" for k, _ in events)), events
    assert ("type", "a") in fake_in.calls and ("type", "b") not in fake_in.calls
    assert ("release",) in fake_in.calls


def test_stop_cancels_and_reports_idle():
    agent, sess, fake_in, events = make_agent([])
    agent.start("never answered")
    assert wait_for(lambda: agent.running)
    agent.stop()
    assert wait_for(lambda: not agent.running)
    assert ("idle", "") in events


def test_missing_key_fails_fast():
    s = config.Settings(log_level="off")
    a = Agent(s, Executor(FakeInput()), api_key=lambda: None)
    ev = []
    a.on_phase = lambda k, t: ev.append((k, t))
    a.start("x")
    assert ev and ev[0][0] == "failed" and "API key" in ev[0][1]


def test_informational_answer_finishes_after_explicit_done():
    from types import SimpleNamespace as NS

    def first(sess):
        return [server_content(output_transcription=NS(text="It means disk is full.")),
                server_content(turn_complete=True)]

    agent, sess, fake_in, events = make_agent([first, lambda s: [tool_call("done It means disk is full.", obs_of(s))]])
    agent.start("what does this error mean")
    assert wait_for(lambda: any(k == "finished" for k, _ in events)), events


def test_client_uses_live_api_version():
    from friday.agent import API_VERSION, make_client
    c = make_client("x")
    assert API_VERSION == "v1beta" and c._api_client._http_options.api_version == "v1beta"


def test_pick_model_prefers_current_then_live():
    from friday.agent import pick_model
    assert pick_model(["a-live", "b"], "b") == "b"
    assert pick_model(["x-flash", "m-live-001", "m-live-002"], "gemini-4-live") == "m-live-002"
    assert pick_model(["x-native-audio-1", "x-flash"], "z") == "x-native-audio-1"
    assert pick_model([], "z") is None


def test_unknown_model_switches_automatically_and_retries():
    from tests.conftest import FakeConnect
    s = config.Settings(settle=0.2, log_level="off", model="gemini-4-live")
    sess = FakeSession([lambda se: [tool_call("done ok", obs_of(se), "c1")]])
    ok = FakeConnect(sess)
    calls = []

    def connect(key, model, cfg):
        calls.append(model)
        if model == "gemini-4-live":
            raise Exception("1007 models/gemini-4-live is not found for API version v1beta")
        return ok(key, model, cfg)

    ag = Agent(s, Executor(FakeInput(), capture_fn=lambda: make_frame()), connect=connect,
               api_key=lambda: "k", list_models=lambda k: ["gemini-9-flash", "gemini-9-live-preview"])
    ev = []
    ag.on_phase = lambda k, t: ev.append((k, t))
    ag.start("x")
    assert wait_for(lambda: any(k == "finished" for k, _ in ev)), ev
    assert calls == ["gemini-4-live", "gemini-9-live-preview"]
    assert s.model == "gemini-9-live-preview"
    assert any("Switching" in t for k, t in ev)


# ---------------------------------------------------------------------------------------------
# persistent session: it only ends when the user ends it
def test_persistent_session_survives_done_and_takes_next_request():
    def first(sess):
        return [tool_call("type one", obs_of(sess), "c1")]

    def second(sess):
        return [tool_call("done first finished", obs_of(sess), "c2")]

    def third(sess):          # triggered by the NEXT request, sent into the same session
        return [tool_call("type two\ndone second finished", obs_of(sess), "c3")]

    agent, sess, fake_in, events = make_agent([first, second, third], persistent=True)
    agent.start("first task")
    assert wait_for(lambda: ("finished", "first finished") in events), events
    assert agent.running is True and sess.closed is False
    agent.start("second task")      # no new connection: goes into the open session
    assert wait_for(lambda: ("finished", "second finished") in events), events
    assert ("type", "one") in fake_in.calls and ("type", "two") in fake_in.calls
    assert agent.running is True and sess.closed is False
    texts = [p.text for kind, *r in sess.sent if kind == "content" for p in r[0].parts if p.text]
    assert any("New request from the user: second task" in t for t in texts)
    agent.stop()
    assert wait_for(lambda: not agent.running)


def test_persistent_survives_failed_action_and_step_limit():
    def first(sess):
        return [tool_call("bogus", obs_of(sess), "c1")]      # a failing batch is reported, not fatal

    def second(sess):
        return [tool_call("done still here", obs_of(sess), "c2")]

    agent, sess, fake_in, events = make_agent([first, second], persistent=True)
    agent.start("x")
    assert wait_for(lambda: ("finished", "still here") in events), events
    assert agent.running is True
    agent.stop()


def test_persistent_reconnects_after_server_closes_session():
    from tests.conftest import FakeConnect
    s = config.Settings(settle=0.2, log_level="off", persistent=True)
    first = FakeSession([lambda se: [None]])            # server drops the stream right after the first message
    second = FakeSession([lambda se: [tool_call("done back", obs_of(se), "c1")]])
    sessions, calls = [first, second], []

    class Conn:
        def __call__(self, key, model, cfg):
            calls.append(model)
            return FakeConnect(sessions[min(len(calls) - 1, 1)])(key, model, cfg)

    ag = Agent(s, Executor(FakeInput(), capture_fn=lambda: make_frame()), connect=Conn(), api_key=lambda: "k")
    ev = []
    ag.on_phase = lambda k, t: ev.append((k, t))
    ag.start("x")
    assert wait_for(lambda: len(calls) >= 2), (calls, ev)
    assert ag.running is True
    ag.stop()


def test_cancel_task_keeps_session_open():
    agent, sess, fake_in, events = make_agent([], persistent=True)
    agent.start("long task")
    assert wait_for(lambda: agent.running and sess.sent)
    agent.cancel_task()
    assert wait_for(lambda: any(
        "cancelled" in (p.text or "") for kind, *r in sess.sent if kind == "content" for p in r[0].parts))
    assert agent.running and not sess.closed
    agent.stop()


def test_start_voice_attaches_mic_to_open_typed_session():
    class Hub:
        def __init__(self): self.sub, self.pre, self.muted = None, None, False
        def start(self): pass
        def subscribe(self, cb, preroll=0.0): self.sub, self.pre = cb, preroll
        def unsubscribe(self): self.sub = None

    hub = Hub()
    agent, sess, fake_in, events = make_agent([], persistent=True, mic_hub=hub)
    agent.start("typed task")
    assert wait_for(lambda: agent.running and sess.sent)
    assert agent.voice is False
    agent.start_voice()
    assert wait_for(lambda: hub.sub is not None)
    assert agent.voice is True and 0.4 <= hub.pre <= 1.5
    agent.stop()
    assert wait_for(lambda: hub.sub is None)


def test_voice_session_survives_many_completed_turns_without_reconnecting():
    """The real SDK's receive() ends after every model turn; that must not look like a closed connection."""
    agent, sess, fake_in, events = make_agent([], persistent=True)
    agent.start("hello")
    assert wait_for(lambda: agent.running and sess.sent)
    for i in range(3):
        agent._loop.call_soon_threadsafe(sess.queue.put_nowait, server_content(turn_complete=True))
        time.sleep(0.15)
    assert agent.running is True
    assert sess.closed is False
    agent.stop()


def test_silent_model_gets_asked_again():
    """If Gemini says nothing for a while after a request, the agent re-sends it instead of hanging."""
    Agent.SILENCE_S, Agent.POLL_S = 0.4, 0.1
    try:
        agent, sess, fake_in, events = make_agent([], persistent=True)
        agent.start("click the thing")
        assert wait_for(lambda: agent.running and sess.sent)
        n0 = len(sess.sent)
        assert wait_for(lambda: len(sess.sent) > n0, timeout=4), "no retry was sent"
        texts = [p.text for kind, *r in sess.sent if kind == "content" for p in r[0].parts if p.text]
        assert any("No reply arrived" in t for t in texts)
        agent.stop()
    finally:
        Agent.SILENCE_S, Agent.POLL_S = 25.0, 1.5


def test_repeated_identical_batch_gets_a_warning_and_no_change_note():
    def call(n):
        return lambda sess: [tool_call("click 500,500", obs_of(sess), f"c{n}")]
    agent, sess, fake_in, events = make_agent([call(1), call(2), call(3), lambda s: [tool_call("done ok", obs_of(s), "c4")]], persistent=True)
    agent.start("click it")
    assert wait_for(lambda: ("finished", "ok") in events, timeout=15), events
    texts = [p.text for kind, *r in sess.sent if kind == "content" for p in r[0].parts if p.text]
    assert any("WARNING: this exact batch has now run 2 times" in t for t in texts)
    assert any("Screen change after this batch: none detected" in t for t in texts)
    agent.stop()


def test_empty_model_turn_is_nudged_instead_of_hanging():
    """Gemini sometimes ends a turn with no words and no action. The agent must ask again."""
    def empty(sess):
        return [server_content(turn_complete=True)]

    agent, sess, fake_in, events = make_agent([lambda s: [], lambda s: [tool_call("done ok", obs_of(s), "c1")]], persistent=True)
    agent.start("do it")
    assert wait_for(lambda: agent.running and sess.sent)
    agent._loop.call_soon_threadsafe(sess.queue.put_nowait, server_content(turn_complete=True))   # empty turn
    assert wait_for(lambda: any("did not act" in (p.text or "") for kind, *r in sess.sent if kind == "content"
                                for p in r[0].parts), timeout=5)
    agent.stop()


def test_user_moving_the_mouse_stops_the_agent_instead_of_retrying():
    from friday.inputs import Interrupted

    def first(sess):
        return [tool_call("click 500,500", obs_of(sess), "c1")]

    agent, sess, fake_in, events = make_agent([first], persistent=True, auto_resume=False)

    def grabbed(x, y, speed=0):
        raise Interrupted("you moved the mouse (expected (1, 1), now (30, 30))")
    fake_in.move = grabbed
    agent.start("click it")
    assert wait_for(lambda: any(k == "said" and "took over" in t for k, t in events), timeout=8), events
    time.sleep(0.5)
    texts = [str(r) for kind, *r in sess.sent if kind == "tool_response"]
    assert any("took control" in t for t in texts)
    assert sum(1 for kind, *r in sess.sent if kind == "content") == 1      # no new screenshot turn was sent
    assert agent.running
    agent.stop()


@pytest.mark.parametrize("where", ["close", "context"])
def test_done_survives_transport_shutdown_error(where):
    class Session(FakeSession):
        async def close(self):
            await super().close()
            if where == "close":
                raise RuntimeError("1000 normal closure")
    class Connect(FakeConnect):
        async def __aexit__(self, *args):
            if where == "context":
                raise RuntimeError("1000 normal closure")
            return False
    session = Session([lambda s: [tool_call("done completed", obs_of(s))]])
    agent = Agent(config.Settings(persistent=False, log_level="off"),
                  Executor(FakeInput(), capture_fn=make_frame), connect=Connect(session), api_key=lambda: "k")
    events = []
    agent.on_phase = lambda k, t: events.append((k, t))
    try:
        agent.start("test")
        assert wait_for(lambda: ("finished", "completed") in events), events
        assert not any(k == "failed" for k, t in events)
    finally:
        agent.stop()


def test_one_shot_empty_turn_is_retried():
    agent, sess, inp, events = make_agent([
        lambda s: [server_content(turn_complete=True)],
        lambda s: [tool_call("done recovered", obs_of(s))],
    ])
    try:
        agent.start("test")
        assert wait_for(lambda: ("finished", "recovered") in events), events
        assert len([s for s in sess.sent if s[0] == "content"]) == 2
    finally:
        agent.stop()


def test_repeated_empty_one_shot_turns_fail_with_a_bound():
    agent, sess, inp, events = make_agent([lambda s: [server_content(turn_complete=True)]] * 5)
    try:
        agent.start("test")
        assert wait_for(lambda: any(k == "failed" for k, t in events)), events
        assert len([s for s in sess.sent if s[0] == "content"]) == 4
        assert not inp.calls or all(c[0] == "release" for c in inp.calls)
    finally:
        agent.stop()


def test_metadata_does_not_disarm_reply_watchdog(monkeypatch):
    monkeypatch.setattr(Agent, "SILENCE_S", 0.1)
    monkeypatch.setattr(Agent, "POLL_S", 0.02)
    agent, sess, inp, events = make_agent([
        lambda s: [server_content()],
        lambda s: [tool_call("done recovered", obs_of(s))],
    ])
    try:
        agent.start("test")
        assert wait_for(lambda: ("finished", "recovered") in events), events
    finally:
        agent.stop()


@pytest.mark.parametrize("recovers", [True, False])
def test_one_shot_announcement_is_not_success_without_action(recovers):
    from types import SimpleNamespace as NS
    def announcement(s):
        return [server_content(output_transcription=NS(text="I will do that now.")), server_content(turn_complete=True)]
    follow = (lambda s: [tool_call("type hello\ndone typed", obs_of(s))]) if recovers else announcement
    agent, sess, inp, events = make_agent([announcement, follow, follow])
    try:
        agent.start("type hello")
        assert wait_for(lambda: any(k in ("finished", "failed") for k, t in events)), events
        assert (("type", "hello") in inp.calls) is recovers
        assert any(k == ("finished" if recovers else "failed") for k, t in events)
    finally:
        agent.stop()


def test_one_shot_stops_after_user_moves_pointer():
    from friday.inputs import Interrupted
    agent, sess, inp, events = make_agent([lambda s: [tool_call("click 500,500", obs_of(s))]], auto_resume=False)
    def grabbed(*args, **kwargs):
        raise Interrupted("you moved the mouse")
    inp.move = grabbed
    try:
        agent.start("click")
        assert wait_for(lambda: any(k == "failed" for k, t in events)), events
        assert any("Pointer movement" in t for k, t in events)
        assert len([s for s in sess.sent if s[0] == "content"]) == 1
    finally:
        agent.stop()


def test_loop_guard_buckets_nearby_clicks_and_warns_on_no_change():
    from types import SimpleNamespace
    from friday.agent import Agent
    a = Agent.__new__(Agent)
    a._last_batch, a._repeat, a._still = "", 0, 0
    res = SimpleNamespace(touched_desktop=True, failed=False)
    same = lambda *x: True
    import friday.screen as screen
    orig = screen.screen_changed
    screen.screen_changed = lambda b, c: False
    try:
        outs = [a._loop_guard(f"click left {300 + d},612", object(), object(), res) for d in (0, 5, 12, 19)]
    finally:
        screen.screen_changed = orig
    assert "exact batch" in outs[1]                 # nearly the same spot counts as a repeat
    assert "WARNING: this exact batch" in outs[2]
    assert "STOP" in outs[3]


def test_voice_request_that_gets_no_action_is_pushed_and_a_finished_answer_ends_the_pill():
    """Voice: the model heard a request but only talked -> nudge with the heard words. After it worked and spoke -> finished."""
    from types import SimpleNamespace as NS

    class Hub:
        def __init__(self): self.sub, self.muted = None, False
        def start(self): pass
        def subscribe(self, cb, preroll=0.0): self.sub = cb
        def unsubscribe(self): self.sub = None

    def say_only(sess):
        return [server_content(input_transcription=NS(text="open calculator please")),
                server_content(output_transcription=NS(text="Sure!")), server_content(turn_complete=True)]
    def act(sess):
        return [tool_call("click 500,500", obs_of(sess), "v1")]
    def answer(sess):
        return [server_content(output_transcription=NS(text="It is open.")), server_content(turn_complete=True)]
    agent, sess, fake_in, events = make_agent([say_only, act, answer], persistent=True, mic_hub=Hub())
    agent.start_voice()
    assert wait_for(lambda: any(k == "finished" for k, *_ in events), timeout=15), events
    texts = [p.text for kind, *r in sess.sent if kind == "content" for p in r[0].parts if p.text]
    assert any("You heard the user say" in t and "open calculator please" in t for t in texts), texts
    agent.stop()


def test_grabbing_the_mouse_pauses_then_resumes_from_a_fresh_screenshot():
    """Skydive-style takeover: pause while the user has the mouse, carry on from the new screen once they let go."""
    from friday.inputs import Interrupted
    agent, sess, inp, events = make_agent(
        [lambda s: [tool_call("click 500,500", obs_of(s), "c1")],
         lambda s: [tool_call("done finished it", obs_of(s), "c2")]], persistent=True)
    agent.TAKEOVER_IDLE_S = 0.1
    paused = []
    agent.on_paused = paused.append
    calls = {"n": 0}

    def move(x, y, speed=0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Interrupted("you moved the mouse (expected (1, 1), now (300, 300))")
        inp.calls.append(("move", x, y))
    inp.move = move
    agent.start("click it")
    try:
        assert wait_for(lambda: paused[:2] == [True, False], timeout=8), (paused, events)
        assert wait_for(lambda: any(k == "finished" for k, t in events), timeout=8), events
        texts = [str(r) for kind, *r in sess.sent if kind == "tool_response"]
        assert not any("Do not call computer again" in t for t in texts)
        contents = [str(r) for kind, *r in sess.sent if kind == "content"]
        assert any("PAUSED" in c for c in contents)          # the model was told, together with a new screenshot
    finally:
        agent.stop()


def test_keyboard_only_batch_runs_even_when_the_screenshot_predates_the_request():
    import time as _t
    agent, sess, inp, events = make_agent([lambda s: [tool_call("type hello", obs_of(s), "c1")]], persistent=True)
    agent.start("type hello")
    try:
        assert wait_for(lambda: ("type", "hello") in inp.calls, timeout=8), inp.calls
        agent._request_started = _t.monotonic() + 1          # pretend a newer spoken request began after the frame
        assert agent._pixels_stale("type x") is False
        assert agent._pixels_stale("click 500,500") is True
        assert agent._pixels_stale("open calculator\npress enter") is False
    finally:
        agent.stop()


def test_stale_screenshot_is_replaced_before_pointer_commands_run():
    import time as _t
    holder = {}

    def first(s):
        _t.sleep(0.05)                                           # (Windows clock ticks are ~16 ms)
        holder["agent"]._request_started = _t.monotonic()      # the user's request began after the frame was taken
        return [tool_call("click 500,500", obs_of(s), "c1")]

    agent, sess, inp, events = make_agent(
        [first, lambda s: [tool_call("click 500,500", obs_of(s), "c2")], lambda s: [tool_call("done ok", obs_of(s), "c3")]],
        persistent=True)
    holder["agent"] = agent
    agent.start("click")
    try:
        assert wait_for(lambda: any(k == "finished" for k, t in events), timeout=8), events
        texts = [str(r) for kind, *r in sess.sent if kind == "tool_response"]
        assert any("older than the user's request" in t for t in texts) or any(
            "older than the user's request" in str(r) for kind, *r in sess.sent if kind == "content")
        assert len([c for c in inp.calls if c[0] == "click"]) == 1       # only the second, fresh-aimed click ran
    finally:
        agent.stop()


def test_url_opens_default_browser_when_no_browser_is_in_front(monkeypatch):
    import asyncio, webbrowser
    from friday import winutil
    from friday.executor import Executor
    from tests.conftest import FakeInput, make_frame
    opened = []
    state = {"browser": False}
    monkeypatch.setattr(webbrowser, "open", lambda url, new=0: opened.append(url) or state.update(browser=True))
    monkeypatch.setattr(winutil, "foreground", lambda: winutil.WinInfo(1, 2, "chrome" if state["browser"] else "notepad", "x"))
    ex = Executor(FakeInput(), capture_fn=make_frame)
    res = asyncio.run(ex.run_batch("url https://example.com", make_frame()))
    assert not res.failed and opened == ["https://example.com"], (res.text, opened)


def test_header_tells_the_model_where_the_mouse_is():
    from types import SimpleNamespace
    from friday.agent import Agent
    frame = SimpleNamespace(observation_id="o", width=1920, height=1080, left=0, top=0)
    fake = SimpleNamespace(executor=SimpleNamespace(input=SimpleNamespace(position=lambda: (960, 270))))
    assert Agent._pointer_line(fake, frame) == "Mouse pointer: 500,250\n"
    fake.executor.input.position = lambda: (-10, 5)          # on another display
    assert Agent._pointer_line(fake, frame) == ""


def test_typing_pauses_a_batch_but_only_keys_pressed_during_it():
    import time
    from friday.inputs import InputDriver, Interrupted
    d = InputDriver()
    d.user_typed()
    time.sleep(0.02)
    d.arm()
    d.check()                       # typed before the batch: ignored
    time.sleep(0.02)
    d.user_typed()
    with pytest.raises(Interrupted, match="used the keyboard"):
        d.check()
