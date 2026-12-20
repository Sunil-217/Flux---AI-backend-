import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets

from friday import config, theme
from friday.agent import Agent
from friday.executor import Executor
from friday.overlay import PointerOverlay
from friday.ui import Bridge, Composer, MainWindow, Onboarding, SettingsDialog, StatusPill
from tests.conftest import FakeInput



@pytest.fixture(autouse=True)
def offscreen_monitor(monkeypatch):
    # The offscreen Qt platform has a synthetic screen, unrelated to real monitors.
    from friday import winutil
    def monitor_at(x, y):
        scr = QtWidgets.QApplication.primaryScreen()
        g, dpr = scr.geometry(), scr.devicePixelRatio()
        return winutil.Monitor(scr.name(), g.x(), g.y(),
                               g.x() + round(g.width() * dpr), g.y() + round(g.height() * dpr))
    monkeypatch.setattr(winutil, "monitor_at", monitor_at)


def make():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply_app_style(app)
    s = config.Settings(log_level="off")
    agent = Agent(s, Executor(FakeInput()), api_key=lambda: "k")
    bridge, pill, comp, ov = Bridge(), StatusPill(), Composer(), PointerOverlay()
    win = MainWindow(agent, bridge, pill, comp, ov)
    return app, agent, bridge, pill, win, comp, ov


def test_window_handles_events():
    app, agent, bridge, pill, win, comp, ov = make()
    for kind, text in [("connecting", ""), ("thinking", ""), ("listening", ""), ("acting", "Clicking"),
                       ("said", "hi"), ("finished", "ok"), ("failed", "boom"), ("idle", "")]:
        bridge.phase.emit(kind, text)
    bridge.caption.emit("hello ")
    app.processEvents()
    feed = win.feed_text()
    assert "boom" in feed and "hi" in feed and "Stopped by you" in feed
    assert win.chip.text() == "Ready"


def test_approval_roundtrip():
    app, agent, bridge, pill, win, comp, ov = make()
    got = []
    pill.decided.connect(got.append)
    pill.ask_approval("Click “Send”?", 5000)
    assert not pill.ask.isHidden()
    pill.ok.click()
    assert got == [True] and pill.ask.isHidden()
    pill.ask_approval("x", 5000)
    pill.no.click()
    assert got == [True, False]


def test_settings_save_roundtrip(tmp_path, monkeypatch):
    app, agent, bridge, pill, win, comp, ov = make()
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    d = SettingsDialog(agent.settings, bridge)
    d.settle.setValue(2.5)
    d.monitor.setValue(2)
    d.strict.setChecked(True)
    d.model.setCurrentText("some-live-model")
    d._accept()
    again = config.Settings.load()
    assert again.monitor_index == 2
    assert again.settle == 2.5 and again.strict_clicks and again.model == "some-live-model"


def test_composer_submits_and_remembers(tmp_path, monkeypatch):
    from friday import ui
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    app, agent, bridge, pill, win, comp, ov = make()
    got = []
    comp.submitted.connect(got.append)
    comp.line.setText("open notepad")
    comp.run.click()
    assert got == ["open notepad"]
    ui.remember("open notepad")
    assert ui.load_recent() == ["open notepad"]


def test_overlay_follows_pointer_and_hides():
    app, agent, bridge, pill, win, comp, ov = make()
    ov.on_pointer(400, 300, "move")
    ov.on_pointer(420, 320, "click")
    for _ in range(5):
        ov._tick()
    assert ov.isVisible() and len(ov.ripples) == 1
    ov.stop()
    assert not ov.isVisible()


def test_onboarding_marks_done(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply_app_style(app)
    s = config.Settings()
    d = Onboarding(s)
    for _ in range(3):
        d._next()
    assert s.onboarded and config.Settings.load().onboarded


class FakeWake:
    def __init__(self): self.started = self.stopped = 0
    def start(self): self.started += 1
    def stop(self): self.stopped += 1


class FakeHub:
    def __init__(self): self.started = self.stopped = 0
    def start(self): self.started += 1
    def stop(self): self.stopped += 1


def make_wake(monkeypatch):
    app, agent, bridge, pill, win, comp, ov = make()
    w, h = FakeWake(), FakeHub()
    win.wake, win.hub = w, h
    calls = []
    monkeypatch.setattr(agent, "start_voice", lambda: calls.append("voice"))
    monkeypatch.setattr(agent, "cancel_task", lambda: calls.append("cancel"))
    monkeypatch.setattr(agent, "pause", lambda: calls.append("pause"))
    monkeypatch.setattr(agent, "resume", lambda: calls.append("resume"))
    monkeypatch.setattr(agent, "stop", lambda *a: calls.append("stop"))
    return app, win, bridge, w, h, calls


def test_wake_commands_route_to_agent(monkeypatch):
    app, win, bridge, w, h, calls = make_wake(monkeypatch)
    for c in ("wake", "stop", "pause", "resume"):
        bridge.wake.emit(c)
    app.processEvents()
    assert calls == ["voice", "cancel", "pause", "resume"]


def test_friday_shutdown_turns_everything_off(monkeypatch):
    app, win, bridge, w, h, calls = make_wake(monkeypatch)
    quit_calls = []
    monkeypatch.setattr(QtWidgets.QApplication, "quit", staticmethod(lambda: quit_calls.append(1)))
    bridge.wake.emit("shutdown")
    app.processEvents()
    import time
    end = time.time() + 3
    while not quit_calls and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    assert quit_calls and "stop" in calls
    assert w.stopped == 1 and h.stopped == 1


def test_closing_window_keeps_listening_but_quit_does_not(monkeypatch):
    app, win, bridge, w, h, calls = make_wake(monkeypatch)
    monkeypatch.setattr(win.tray, "isVisible", lambda: True)
    win.show()
    win.close()
    assert win.isHidden() and w.stopped == 0      # still listening from the tray


def test_settings_toggle_starts_and_stops_listener(monkeypatch):
    app, win, bridge, w, h, calls = make_wake(monkeypatch)
    win.agent.settings.wake_word = True
    win.apply_settings()
    assert w.started == 1 and h.started == 1 and "Friday" in win.chip.text()
    win.agent.settings.wake_word = False
    win.apply_settings()
    assert w.stopped == 1 and h.stopped == 1 and win.chip.text() == "Ready"


def test_legacy_migration_copies_without_deleting(tmp_path, monkeypatch):
    import json
    appdata = tmp_path / "ad"
    (appdata / config.LEGACY_APP).mkdir(parents=True)
    (appdata / config.LEGACY_APP / "settings.json").write_text(json.dumps({"pointer_speed": "fast"}))
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setattr(config, "data_dir", lambda: appdata / "FridayWin" if (appdata / "FridayWin").mkdir(exist_ok=True) is None else None)
    store = {}
    import types, sys
    fake = types.SimpleNamespace(get_password=lambda svc, u: store.get(svc), set_password=lambda svc, u, v: store.__setitem__(svc, v))
    monkeypatch.setitem(sys.modules, "keyring", fake)
    store[config.LEGACY_SERVICE] = "KEY"
    done = config.migrate_legacy()
    assert "settings.json" in done and "api key" in done
    assert store[config.SERVICE] == "KEY" and store[config.LEGACY_SERVICE] == "KEY"
    assert (appdata / config.LEGACY_APP / "settings.json").exists()
    assert json.loads((appdata / "FridayWin" / "settings.json").read_text())["pointer_speed"] == "fast"
    assert config.migrate_legacy() == []          # second run changes nothing


def test_overlay_draws_and_clears_annotations():
    app, agent, bridge, pill, win, comp, ov = make()
    bridge.draw.emit("rect", [(100, 100), (300, 300)], "", 0)
    bridge.draw.emit("label", [(120, 90)], "Click here", 0)
    app.processEvents()
    assert len(ov.shapes) == 2
    ov.grab()                                   # paints without raising
    bridge.draw.emit("clear", [], "", 0)
    app.processEvents()
    assert ov.shapes == []


def test_overlay_window_uses_resolved_screen_and_reapplies_capture_exclusion(monkeypatch):
    from friday import winutil
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ov = PointerOverlay()
    excluded = []
    monkeypatch.setattr(winutil, "exclude_from_capture", lambda hwnd: excluded.append(hwnd) or True)
    try:
        ov.on_pointer(100, 100, "move")
        assert ov.windowHandle().screen() is ov._mapping.screen
        assert ov.geometry() == ov._mapping.screen.geometry()
        assert ov.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        assert len(excluded) == 1
        ov.stop()
        ov.on_draw("circle", [(200, 200)], "", 30)
        assert len(excluded) == 2
    finally:
        ov.stop()
        ov.close()


def test_dock_and_hero_follow_the_agent_state_and_settings():
    from friday.ui import Dock
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply_app_style(app)
    s = config.Settings(log_level="off")
    agent = Agent(s, Executor(FakeInput()), api_key=lambda: "k")
    bridge, pill, comp, ov, dock = Bridge(), StatusPill(), Composer(), PointerOverlay(), Dock()
    win = MainWindow(agent, bridge, pill, comp, ov, None, None, dock)
    win.show()
    clicked = []
    dock.clicked.connect(lambda: clicked.append(1))
    bridge.phase.emit("listening", "")
    app.processEvents()
    assert dock.state == "listening" and win.hero.state == "listening"
    bridge.phase.emit("finished", "ok")
    assert dock.state == "done"
    s.show_dock = False
    win.apply_settings()
    assert not dock.isVisible()
    s.show_dock = True
    win.apply_settings()
    assert dock.isVisible()
    dock.clicked.emit()
    assert clicked
    win.shutdown = lambda: None
    dock.hide()


def test_flux_link_forwards_agent_events_and_runs_web_requests():
    from friday.ui import FluxLink
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply_app_style(app)
    agent = Agent(config.Settings(log_level="off"), Executor(FakeInput()), api_key=lambda: "k")
    bridge, pill, comp, ov = Bridge(), StatusPill(), Composer(), PointerOverlay()

    class FakeFlux:
        def __init__(self): self.sent, self.n = [], 0
        def publish(self, m): self.sent.append(m)
        def next_approval_id(self): self.n += 1; return f"a{self.n}"
        def stop(self): pass

    link, flux = FluxLink(), FakeFlux()
    win = MainWindow(agent, bridge, pill, comp, ov, None, None, None, link, flux)
    started = []
    agent.start = started.append
    bridge.phase.emit("acting", "Typing")
    bridge.step.emit("Open calculator", "running")
    bridge.approval.emit("Click Send?", 15000)
    bridge.running.emit(True)
    app.processEvents()
    kinds = [m["type"] for m in flux.sent]
    assert kinds[:3] == ["phase", "step", "approval"] and flux.sent[2]["id"] == "a1" and "running" in kinds
    link.start_task("open calculator")                 # as the bridge thread would
    app.processEvents()
    QtCore.QTimer.singleShot(0, lambda: None)
    import time
    deadline = time.time() + 2
    while not started and time.time() < deadline:
        app.processEvents(); time.sleep(0.02)
    assert started == ["open calculator"]

    answers = []
    agent.resolve_approval = answers.append
    link.resolve_approval(False)
    app.processEvents()
    assert answers == [False]
    win.hide()


def test_phone_dialog_shows_the_code_and_drops_it_when_closed(monkeypatch):
    from friday.ui import PhoneDialog
    app = make()[0]

    class Remote:
        status, info, linked, server, calls = "off", "", False, "", []
        def request_code(self): self.calls.append("code")
        def cancel_code(self): self.calls.append("cancel")
        def unlink(self): self.calls.append("unlink")
    r, s = Remote(), config.Settings(log_level="off")
    monkeypatch.setattr(config.Settings, "save", lambda self, path=None: None)
    d = PhoneDialog(r, s)
    d.server.setText("http://192.168.1.9:8000")
    d.get.click()
    assert r.calls == [] and "https" in d.state.text()
    d.server.setText("https://flux.example/")
    d.get.click()
    assert r.calls == ["code"] and s.remote_server == r.server == "https://flux.example"
    d.changed.emit("waiting", "ABCD2345")
    app.processEvents()
    assert d.code.text() == "ABCD 2345" and not d.code.isHidden()
    d.show()
    d.close()
    assert r.calls == ["code", "cancel"]
