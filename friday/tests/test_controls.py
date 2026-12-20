import asyncio
import pytest
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from friday import commands, config
from friday.executor import Executor
from tests.conftest import FakeInput, make_frame


def run_batch(ex, text):
    box = {}

    def go():
        box["r"] = asyncio.run(ex.run_batch(text, make_frame()))
    t = threading.Thread(target=go)
    t.start()
    return t, box


def test_describe_steps():
    d = lambda s: commands.describe(commands.parse(s))
    assert d("click 500,300") == "Click at (500, 300)"
    assert d("doubleclick 1,2") == "Double-click at (1, 2)"
    assert d("type hello") == "Type “hello”"
    assert d("press ctrl+l") == "Press Ctrl+L"
    assert d("open Notepad") == "Open Notepad"
    assert d("scroll 500,500 down 3") == "Scroll down ×3"


def test_step_events_in_order():
    ex = Executor(FakeInput(), capture_fn=lambda: make_frame())
    events = []
    ex.on_step = lambda t, s: events.append((t, s))
    asyncio.run(ex.run_batch("type a\nbogus\ntype b", make_frame()))
    assert events[0] == ("Type “a”", "running") and events[1] == ("Type “a”", "ok")
    assert ("bogus", "failed") in events
    assert ("Type “b”", "skipped") in events


def test_pause_holds_next_command_then_resume_continues():
    fi = FakeInput()
    ex = Executor(fi, capture_fn=lambda: make_frame())
    ex.pause()
    t, box = run_batch(ex, "type a\ntype b")
    time.sleep(0.4)
    assert fi.calls == [] and t.is_alive()
    ex.resume()
    t.join(5)
    assert ("type", "a") in fi.calls and ("type", "b") in fi.calls
    assert ("forgive",) in fi.calls


def test_stop_while_paused_ends_batch():
    fi = FakeInput()
    ex = Executor(fi, capture_fn=lambda: make_frame())
    ex.pause()
    t, box = run_batch(ex, "type a")
    time.sleep(0.2)
    ex.interrupt()
    t.join(5)
    assert not t.is_alive() and box["r"].interrupted and fi.calls == [("release",)]


def test_speed_factor_scales_pointer_speed():
    for name in ("slow", "balanced", "fast"):
        fi = FakeInput()
        ex = Executor(fi, capture_fn=lambda: make_frame())
        ex.speed_factor = commands.SPEED_FACTORS[name]
        asyncio.run(ex.run_batch("move 500,500", make_frame()))
        assert abs(fi.speeds[0] - 1900.0 * commands.SPEED_FACTORS[name]) < 1e-6
    assert commands.SPEED_FACTORS["slow"] < 1 < commands.SPEED_FACTORS["fast"]


def test_settings_pointer_validation(tmp_path):
    p = tmp_path / "s.json"
    config.Settings(pointer_speed="warp").save(p)
    assert config.Settings.load(p).pointer_speed == "balanced"
    config.Settings(pointer_speed="slow", pointer_glow=False).save(p)
    r = config.Settings.load(p)
    assert r.pointer_speed == "slow" and r.pointer_glow is False


def test_pill_steps_and_pause_ui():
    from PySide6 import QtWidgets
    from friday import theme
    from friday.ui import StatusPill
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply_app_style(app)
    pill = StatusPill()
    pill.add_step("Open Notepad", "running")
    pill.add_step("Open Notepad", "ok")
    assert len(pill._steps) == 1 and pill._steps[0][1] == "ok"
    for i in range(10):
        pill.add_step(f"Step {i}", "ok")
    assert len(pill._steps) == 6
    assert "Step 9" in pill.steps_label.text() and not pill.steps_label.isHidden()
    pill.add_step("<b>x</b>", "failed")
    assert "&lt;b&gt;" in pill.steps_label.text()
    pill.set_paused(True)
    assert pill.pause.text() == "Resume" and pill.status.text() == "Paused"
    pill.set_paused(False)
    assert pill.pause.text() == "Pause"
    got = []
    pill.pause_clicked.connect(lambda: got.append(1))
    pill.pause.click()
    assert got == [1]
    pill.clear_steps()
    assert pill.steps_label.isHidden()


def test_drawing_reaches_overlay_and_never_touches_input():
    import asyncio
    from friday.executor import Executor
    from tests.conftest import FakeInput, make_frame
    ex = Executor(FakeInput(), capture_fn=lambda: make_frame())
    drawn = []
    ex.on_draw = lambda kind, pts, text, r: drawn.append((kind, pts, text, r))
    res = asyncio.run(ex.run_batch("rect 100,100 300,300\ncircle 500,500 50\nlabel 200,200 Here\nclear\ndone ok", make_frame()))
    assert not res.failed and not res.touched_desktop
    assert [d[0] for d in drawn] == ["rect", "circle", "label", "clear"]
    assert len(drawn[0][1]) == 2 and drawn[1][3] > 0 and drawn[2][2] == "Here"
    assert ex.input.calls == []


def test_lone_mouse_blip_is_ignored_but_a_real_grab_interrupts(monkeypatch):
    from friday import inputs
    d = inputs.InputDriver()
    cursor = {"p": (500, 500)}
    monkeypatch.setattr(d, "position", lambda: cursor["p"])
    monkeypatch.setattr(inputs.user32, "SetCursorPos", lambda x, y: cursor.__setitem__("p", (x, y)), raising=False)
    d._expected = (500, 500)
    cursor["p"] = (520, 497)                  # one 20 px blip (hardware noise)
    d.check()                                 # ignored ...
    assert cursor["p"] == (500, 500)          # ... and the cursor was put back
    for _ in range(2):                        # continuous movement by the user: three quick deviations
        cursor["p"] = (530, 500)
        if _ == 1:
            with pytest.raises(inputs.Interrupted):
                d.check()
        else:
            d.check()
    d._expected = (500, 500); cursor["p"] = (900, 700)    # a big jump is a takeover at once
    with pytest.raises(inputs.Interrupted):
        d.check()


def test_zoom_returns_region_to_the_agent_and_changes_nothing():
    from friday import screen
    ex = Executor(FakeInput(), capture_fn=lambda: make_frame())
    res = asyncio.run(ex.run_batch("zoom 700,100 300,400", make_frame()))
    assert res.zoom == (300, 100, 700, 400) and not res.failed and not res.touched_desktop
    jpeg = screen.capture_region(make_frame(), res.zoom)
    assert jpeg is None or jpeg[:2] == b"\xff\xd8"           # a real JPEG (None only if the grab is unavailable)


def test_typing_still_works_after_the_hotkey_library_is_loaded(monkeypatch):
    """The real app loads pynput (hotkeys) and uiautomation. Both change ctypes.windll.user32 for the whole process."""
    import uiautomation                          # noqa: F401
    from pynput import keyboard                  # noqa: F401
    from friday import inputs
    sent = []
    monkeypatch.setattr(inputs, "_send", lambda *a: sent.extend(a))
    inputs.InputDriver().type_text("Hi தமிழ்")
    assert len(sent) == 2 + 2 + 2 + 2 + 10       # Shift down/up, H, i, space, five Tamil characters
    array = (inputs.INPUT * 1)(sent[0])
    inputs.user32.SendInput.argtypes[1].from_param(array)      # our own argument types are still in place


def test_typing_stops_when_another_window_comes_forward(monkeypatch):
    from friday import inputs
    windows = iter([1, 1, 1, 2])
    class User32:
        def GetForegroundWindow(self): return next(windows)
        def __getattr__(self, name): return getattr(real, name)
    real = inputs.user32
    monkeypatch.setattr(inputs, "user32", User32())
    monkeypatch.setattr(inputs, "_send", lambda *a: None)
    with pytest.raises(inputs.InputError, match="Only 'ab' was typed"):
        inputs.InputDriver().type_text("abcd")


@pytest.mark.parametrize("value,wrong", [
    ("control of his PC", True), ("control of this PC", False), ("notes\ncontrol of this PC", False),
    ("something else entirely", False), (None, False)])
def test_lost_characters_are_noticed(monkeypatch, value, wrong):
    from friday import safety
    monkeypatch.setattr(safety, "_focused_value", lambda: value)
    assert bool(safety.typed_wrong("control of this PC")) is wrong
