import asyncio
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from PIL import Image

from friday import config, executor, safety, screen
from friday.executor import Executor
from tests.conftest import FakeInput, make_frame

# Keep the implementation: the shared fixture replaces screen.capture for agent tests.
real_capture = screen.capture


@pytest.mark.parametrize("value", [True, None])
def test_password_or_unknown_blocks_typing(monkeypatch, value):
    monkeypatch.setattr(safety, "focused_is_password", lambda: value)
    inp = FakeInput()
    ex = Executor(inp, capture_fn=make_frame)
    result = asyncio.run(ex.run_batch("type secret\npress tab", make_frame()))
    assert result.failed
    assert not any(c[0] in ("type", "press") for c in inp.calls)


def test_password_probe_failure_is_unknown(monkeypatch):
    future = Future()
    future.set_exception(RuntimeError("UI Automation unavailable"))
    monkeypatch.setattr(safety, "_pool", SimpleNamespace(submit=lambda *a: future))
    assert safety.focused_is_password() is None


def test_password_probe_timeout_is_unknown(monkeypatch):
    monkeypatch.setattr(safety, "_pool", SimpleNamespace(submit=lambda *a: Future()))
    assert safety.focused_is_password(timeout=0.001) is None


@pytest.mark.parametrize("command", ["click 500,500", "drag 10,10 100,100", "type hello", "press tab"])
def test_changed_display_prevents_input(command):
    before = make_frame()
    after = make_frame()
    after.left = -1920
    inp = FakeInput()
    result = asyncio.run(Executor(inp, capture_fn=lambda: after).run_batch(command, before))
    assert result.failed
    assert all(c[0] == "release" for c in inp.calls)
    assert screen.change(before, after) == 255


def test_negative_origin_grid_roundtrip():
    frame = screen.Frame(Image.new("RGB", (100, 100)), -2560, -200, 2560, 1440)
    assert frame.to_pixels(0, 0) == (-2560, -200)
    assert frame.to_pixels(1000, 1000) == (-1, 1239)
    assert frame.to_grid(-1, 1239) == (1000, 1000)


@pytest.mark.parametrize("index", [0, -1, True, 2])
def test_capture_never_falls_back(monkeypatch, index):
    class Capture:
        monitors = [{}, {"left": 0, "top": 0, "width": 100, "height": 100}]
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def grab(self, mon): pytest.fail("Must not capture a substituted display")
    monkeypatch.setattr(screen.mss, "mss", Capture)
    with pytest.raises(screen.CaptureError):
        real_capture(index)


def test_capture_refreshes_topology_and_closes(monkeypatch):
    positions = iter([0, -100])
    closed = []
    class Capture:
        def __init__(self):
            self.monitors = [{}, {"left": next(positions), "top": 0, "width": 2, "height": 2}]
        def __enter__(self): return self
        def __exit__(self, *args): closed.append(True)
        def grab(self, mon): return SimpleNamespace(size=(2, 2), bgra=bytes(16))
    monkeypatch.setattr(screen.mss, "mss", Capture)
    a, b = real_capture(), real_capture()
    assert a.geometry != b.geometry
    assert len(closed) == 2


def test_display_setting_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    config.Settings(monitor_index=2).save(path)
    assert config.Settings.load(path).monitor_index == 2
    for value in (0, -1, True):
        settings = config.Settings(monitor_index=value)
        settings.validate()
        assert settings.monitor_index == 1


def test_session_pins_layout_until_explicit_reset(monkeypatch):
    before, after = make_frame(), make_frame()
    after.width = 2560
    frames = iter([before, after, after])
    monkeypatch.setattr(screen, "capture", lambda index: next(frames))
    capture = screen.DisplayCapture(2)
    assert capture() is before
    with pytest.raises(screen.CaptureError, match="Display layout changed"):
        capture()
    capture.reset(2)
    assert capture() is after


def test_capture_failure_does_not_reconnect():
    from friday.agent import Agent
    from tests.conftest import FakeConnect, FakeSession
    from tests.test_agent import wait_for
    sessions = []
    def fail_capture():
        raise screen.CaptureError("Selected display is unavailable")
    def connect(*args):
        sessions.append(True)
        return FakeConnect(FakeSession([]))
    agent = Agent(config.Settings(persistent=True, log_level="off"),
                  Executor(FakeInput(), capture_fn=fail_capture), connect=connect, api_key=lambda: "k")
    events = []
    agent.on_phase = lambda k, text: events.append((k, text))
    try:
        agent.start("test")
        assert wait_for(lambda: any(k == "failed" for k, text in events))
        assert len(sessions) == 1
        assert any("Selected display" in text for k, text in events if k == "failed")
    finally:
        agent.stop()


def test_unverifiable_field_types_only_after_approval(monkeypatch):
    monkeypatch.setattr(safety, "focused_is_password", lambda: None)
    asked = []

    async def yes(text, ms):
        asked.append(text)
        return True

    inp = FakeInput()
    ex = Executor(inp, capture_fn=make_frame)
    ex.on_confirm = yes
    result = asyncio.run(ex.run_batch("type hello", make_frame()))
    assert not result.failed and asked and "verify" in asked[0].lower()
    assert any(c[0] == "type" for c in inp.calls)


def test_targets_under_fridays_own_panel_are_clicked_through(monkeypatch):
    """The status panel is hidden from screenshots, so the model cannot avoid it: clicks must reach the app below."""
    import contextlib
    aside = []

    @contextlib.contextmanager
    def see_through(*points):
        aside.append(points)
        yield
        aside.pop()
    monkeypatch.setattr(executor.winutil, "see_through", see_through)
    monkeypatch.setattr(executor.winutil, "window_at", lambda x, y: SimpleNamespace(
        pid=1 if aside else executor.winutil.OWN_PID, exe="chrome", title="YouTube", hwnd=1))
    inp = FakeInput()
    inp.click = lambda *a: inp.calls.append(("click", bool(aside)))
    result = asyncio.run(Executor(inp, capture_fn=make_frame).run_batch("click 500,40", make_frame()))
    assert not result.failed, result.lines
    assert ("click", True) in inp.calls and aside == []
