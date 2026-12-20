import ctypes
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from friday import overlay, winutil


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def mapping(name, left, top, dpr, width=2560, height=1440):
    geometry = QtCore.QRect(left, top, round(width / dpr), round(height / dpr))
    scr = SimpleNamespace(name=lambda: name, geometry=lambda: geometry, devicePixelRatio=lambda: dpr)
    return overlay.ScreenMapping(scr, winutil.Monitor(name, left, top, left + width, top + height), dpr)


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 1.75, 2.0])
@pytest.mark.parametrize("origin", [(0, 0), (1920, 240), (-2560, -360), (0, -1440)])
def test_physical_to_local_subtracts_origin_before_scaling(dpr, origin):
    left, top = origin
    m = mapping("display", left, top, dpr)
    assert m.local(left, top) == QtCore.QPointF(0, 0)
    p = m.local(left + 375, top + 225)
    assert p.x() == pytest.approx(375 / dpr)
    assert p.y() == pytest.approx(225 / dpr)
    # Round-trip the last physical pixel, including fractional logical coordinates.
    edge = m.local(m.monitor.right - 1, m.monitor.bottom - 1)
    assert edge.x() * dpr + left == pytest.approx(m.monitor.right - 1)
    assert edge.y() * dpr + top == pytest.approx(m.monitor.bottom - 1)


def test_resolver_matches_native_device_not_qt_logical_bounds(monkeypatch, app):
    primary = mapping("DISPLAY1", 0, 0, 1.0, 1920, 1080)
    secondary = mapping("DISPLAY2", 1920, 0, 2.0)
    # This point lies within physical display 2 but outside its Qt logical rectangle.
    px, py = 4200, 100
    assert not secondary.screen.geometry().contains(px, py)
    monkeypatch.setattr(winutil, "monitor_at", lambda x, y: secondary.monitor)
    monkeypatch.setattr(QtGui.QGuiApplication, "screens", lambda: [primary.screen, secondary.screen])
    result = overlay.screen_at(px, py)
    assert result.screen is secondary.screen
    assert result.local(px, py) == QtCore.QPointF(1140, 50)


def test_resolver_hides_for_missing_or_unmatched_monitor(monkeypatch, app):
    monkeypatch.setattr(winutil, "monitor_at", lambda x, y: None)
    assert overlay.screen_at(0, 0) is None
    monkeypatch.setattr(winutil, "monitor_at", lambda x, y: winutil.Monitor("removed", 0, 0, 10, 10))
    assert overlay.screen_at(0, 0) is None


@pytest.fixture
def view(app, monkeypatch):
    ov = overlay.PointerOverlay()
    covered = []
    monkeypatch.setattr(ov, "cover_screen", lambda: covered.append(ov._mapping))
    monkeypatch.setattr(winutil, "exclude_from_capture", lambda hwnd: True)
    yield ov, covered
    ov.stop()
    ov.close()
    ov.deleteLater()
    app.processEvents()


def test_pointer_moves_window_and_discards_old_monitor_coordinates(view, monkeypatch):
    ov, covered = view
    first = mapping("main", 0, 0, 1.0)
    second = mapping("left", -2560, -200, 1.5)
    monkeypatch.setattr(overlay, "screen_at", lambda x, y: first if x >= 0 else second)
    ov.on_pointer(400, 300, "click")
    ov.trail.append((QtCore.QPointF(400, 300), 0))
    ov.on_draw("label", [(400, 300)], "old", 0)
    ov.on_pointer(-2260, 100, "click")
    assert covered == [first, second]
    assert ov.pos_now == ov.target == QtCore.QPointF(200, 200)
    assert ov.trail == [] and ov.shapes == []
    assert len(ov.ripples) == 1 and ov.ripples[0][0] == QtCore.QPointF(200, 200)
    assert ov.isVisible() and ov.timer.isActive()


def test_annotations_select_monitor_and_scale_radius(view, monkeypatch):
    ov, covered = view
    m = mapping("left", -2560, -200, 1.25)
    monkeypatch.setattr(overlay, "screen_at", lambda x, y: m)
    ov.on_draw("circle", [(-2310, 50)], "", 125)
    assert covered == [m]  # drawing before any pointer event must position the window
    assert ov.shapes[0]["pts"] == [QtCore.QPointF(200, 200)]
    assert ov.shapes[0]["r"] == 100
    ov.on_draw("rect", [(-2435, -75), (-2185, 175)], "", 0)
    assert ov.shapes[1]["pts"] == [QtCore.QPointF(100, 100), QtCore.QPointF(300, 300)]
    ov.grab()  # render all annotations using the mapped logical coordinates
    ov.on_draw("clear", [], "", 0)
    assert ov.shapes == []


def test_scaling_change_rebuilds_mapping(view, monkeypatch):
    ov, covered = view
    first = mapping("same", 1920, 0, 1.0)
    second = mapping("same", 1920, 0, 2.0)
    current = [first]
    monkeypatch.setattr(overlay, "screen_at", lambda x, y: current[0])
    ov.on_pointer(2320, 200, "click")
    current[0] = second
    ov.on_pointer(2320, 200, "move")
    assert covered == [first, second]
    assert ov.pos_now == ov.target == QtCore.QPointF(200, 100)
    assert not ov.ripples
    ov._layout_changed()
    assert ov.isHidden() and not ov.timer.isActive() and ov._mapping is None


def test_gap_hides_overlay_instead_of_using_primary(view, monkeypatch):
    ov, _ = view
    m = mapping("main", 0, 0, 1.0)
    monkeypatch.setattr(overlay, "screen_at", lambda x, y: m)
    ov.on_pointer(100, 100, "click")
    monkeypatch.setattr(overlay, "screen_at", lambda x, y: None)
    ov.on_pointer(99999, 99999, "move")
    assert ov.isHidden() and not ov.ripples and ov._mapping is None


def test_native_monitor_binding_preserves_negative_rect_and_device(monkeypatch):
    calls = []
    def from_point(point, flags):
        calls.append((point.x, point.y, flags))
        return 123
    def get_info(handle, pointer):
        info = ctypes.cast(pointer, ctypes.POINTER(winutil._MONITORINFOEXW)).contents
        assert info.cbSize == ctypes.sizeof(info)
        info.rcMonitor = winutil.wt.RECT(-2560, -200, 0, 1240)
        info.szDevice = "DISPLAY2"
        return True
    monkeypatch.setattr(winutil.user32, "MonitorFromPoint", from_point)
    monkeypatch.setattr(winutil.user32, "GetMonitorInfoW", get_info)
    assert winutil.monitor_at(-100, -100) == winutil.Monitor("DISPLAY2", -2560, -200, 0, 1240)
    assert calls == [(-100, -100, 0)]
    monkeypatch.setattr(winutil.user32, "GetMonitorInfoW", lambda *a: False)
    assert winutil.monitor_at(-100, -100) is None
    monkeypatch.setattr(winutil.user32, "MonitorFromPoint", lambda *a: 0)
    assert winutil.monitor_at(-100, -100) is None
