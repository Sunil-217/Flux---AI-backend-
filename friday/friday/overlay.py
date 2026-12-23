"""Pointer companion: a click-through, capture-hidden overlay that glows around the agent's cursor,
leaves a fading trail, ripples on clicks and carries a small "Friday" tag."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
import time

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme, winutil


@dataclass(frozen=True)
class ScreenMapping:
    screen: QtGui.QScreen
    monitor: winutil.Monitor
    dpr: float

    @property
    def signature(self) -> tuple:
        g = self.screen.geometry()
        return (self.monitor, self.dpr, g.x(), g.y(), g.width(), g.height())

    def local(self, px: int, py: int) -> QtCore.QPointF:
        # Windows screen origins remain in physical desktop coordinates. Only the
        # offset within this monitor is scaled, never the desktop origin itself.
        return QtCore.QPointF((px - self.monitor.left) / self.dpr,
                             (py - self.monitor.top) / self.dpr)


def screen_at(px: int, py: int) -> ScreenMapping | None:
    monitor = winutil.monitor_at(px, py)
    if monitor is None:
        return None
    for scr in QtGui.QGuiApplication.screens():
        if scr.name().casefold() == monitor.name.casefold():
            dpr = scr.devicePixelRatio() if sys.platform == "win32" else 1.0   # elsewhere both use the same units
            if math.isfinite(dpr) and dpr > 0:
                return ScreenMapping(scr, monitor, dpr)
    # A removed monitor or a Windows/Qt topology update can temporarily disagree.
    # Hide instead of placing the indicator on an unrelated display.
    return None


class PointerOverlay(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                         Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.pos_now = QtCore.QPointF(-200, -200)
        self.target = QtCore.QPointF(-200, -200)
        self.trail: list[tuple[QtCore.QPointF, float]] = []
        self.ripples: list[tuple[QtCore.QPointF, float]] = []
        self.label = "Friday"
        self.shapes: list[dict] = []   # drawings the agent made: {kind, pts, text, r, t}
        self.last_event = 0.0
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self._excluded = False
        self._mapping: ScreenMapping | None = None
        self._mapping_signature = None
        app = QtGui.QGuiApplication.instance()
        app.screenAdded.connect(self._screen_added)
        app.screenRemoved.connect(self._layout_changed)
        for scr in app.screens():
            self._watch_screen(scr)

    def _watch_screen(self, scr) -> None:
        scr.geometryChanged.connect(self._layout_changed)
        scr.logicalDotsPerInchChanged.connect(self._layout_changed)
        scr.physicalDotsPerInchChanged.connect(self._layout_changed)

    def _screen_added(self, scr) -> None:
        self._watch_screen(scr)
        self._layout_changed()

    def _layout_changed(self, *args) -> None:
        self.stop()
        self._mapping = None
        self._mapping_signature = None

    def cover_screen(self) -> None:
        if self._mapping is None:
            return
        # A top-level overlay must adopt the destination screen's backing-store DPR.
        self.winId()
        self.windowHandle().setScreen(self._mapping.screen)
        self.setGeometry(self._mapping.screen.geometry())
        self._excluded = False

    def _select_screen(self, px: int, py: int) -> bool:
        mapping = screen_at(px, py)
        if mapping is None:
            self._layout_changed()
            return False
        signature = mapping.signature
        if signature != self._mapping_signature:
            self.stop()  # old local coordinates must not animate onto the next screen
            self._mapping = mapping
            self._mapping_signature = signature
            self.cover_screen()
            self.pos_now = self.target = mapping.local(px, py)
        return True

    def showEvent(self, e) -> None:
        super().showEvent(e)
        # Moving between screens can recreate the native window. Reapply each show.
        self._excluded = winutil.exclude_from_capture(int(self.winId()))

    def _to_local(self, px: int, py: int) -> QtCore.QPointF:
        if self._mapping is None:
            raise RuntimeError("Select the overlay display before mapping coordinates")
        return self._mapping.local(px, py)

    @QtCore.Slot(int, int, str)
    def on_pointer(self, px: int, py: int, kind: str) -> None:
        if not self._select_screen(px, py):
            return
        pt = self._to_local(px, py)
        self.last_event = time.monotonic()
        if not self.isVisible():
            self.pos_now = QtCore.QPointF(pt)
            self.show()
        self.target = pt
        if kind == "click":
            self.ripples.append((pt, time.monotonic()))
        if not self.timer.isActive():
            self.timer.start()

    DRAW_LIFETIME = 12.0

    @QtCore.Slot(str, list, str, int)
    def on_draw(self, kind: str, pts: list, text: str, r: int) -> None:
        """Annotations the agent draws to point things out (Skydive-style). Hidden from screenshots like the rest."""
        if kind == "clear":
            self.shapes.clear()
            self.update()
            return
        if not pts or not self._select_screen(*pts[0]):
            return
        self.last_event = time.monotonic()
        self.shapes.append({"kind": kind, "pts": [self._to_local(x, y) for x, y in pts], "text": text,
                            "r": r / self._mapping.dpr,
                            "t": time.monotonic()})
        self.shapes = self.shapes[-24:]
        self.show()
        if not self.timer.isActive():
            self.timer.start()

    def _paint_shapes(self, p: QtGui.QPainter, now: float) -> None:
        for s in self.shapes:
            age = now - s["t"]
            a = 1.0 if age < self.DRAW_LIFETIME - 1.5 else max(0.0, (self.DRAW_LIFETIME - age) / 1.5)
            grow = min(1.0, age / 0.25)             # quick draw-in
            col = theme.qcolor(theme.ACCENT_2, a)
            pen = QtGui.QPen(col, 3.2)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            k, pts = s["kind"], s["pts"]
            if k == "rect":
                a1, b1 = pts[0], pts[0] + (pts[1] - pts[0]) * grow
                p.setBrush(theme.qcolor(theme.ACCENT_2, 0.10 * a))
                p.drawRoundedRect(QtCore.QRectF(a1, b1).normalized(), 6, 6)
            elif k == "circle":
                p.setBrush(theme.qcolor(theme.ACCENT_2, 0.08 * a))
                p.drawEllipse(pts[0], s["r"] * grow, s["r"] * grow)
            elif k in ("line", "arrow"):
                end = pts[0] + (pts[1] - pts[0]) * grow
                p.drawLine(pts[0], end)
                if k == "arrow" and grow >= 1.0:
                    d = pts[1] - pts[0]
                    ang = math.atan2(d.y(), d.x())
                    for off in (2.65, -2.65):
                        tip = QtCore.QPointF(pts[1].x() + 16 * math.cos(ang + off), pts[1].y() + 16 * math.sin(ang + off))
                        p.drawLine(pts[1], tip)
            elif k == "label":
                f = QtGui.QFont(theme.FONT, 11)
                f.setWeight(QtGui.QFont.DemiBold)
                p.setFont(f)
                fm = QtGui.QFontMetrics(f)
                rect = QtCore.QRectF(pts[0].x(), pts[0].y(), fm.horizontalAdvance(s["text"]) + 24, 30)
                p.setPen(Qt.NoPen)
                p.setBrush(theme.qcolor(theme.ACCENT_2, 0.95 * a))
                p.drawRoundedRect(rect, 10, 10)
                p.setPen(theme.qcolor("#0b0b14", a))
                p.drawText(rect, Qt.AlignCenter, s["text"])

    def stop(self) -> None:
        self.shapes.clear()
        self.timer.stop()
        self.trail.clear()
        self.ripples.clear()
        self.hide()

    def _tick(self) -> None:
        now = time.monotonic()
        d = self.target - self.pos_now
        self.pos_now += d * 0.28
        if math.hypot(d.x(), d.y()) > 1.5:
            self.trail.append((QtCore.QPointF(self.pos_now), now))
        self.trail = [(p, t) for p, t in self.trail if now - t < 0.45][-40:]
        self.ripples = [(p, t) for p, t in self.ripples if now - t < 0.7]
        self.shapes = [s for s in self.shapes if now - s["t"] < self.DRAW_LIFETIME]
        if now - self.last_event > 2.5 and not self.ripples and not self.trail and not self.shapes:
            self.stop()
            return
        self.update()

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        now = time.monotonic()
        self._paint_shapes(p, now)
        for i, (pt, t) in enumerate(self.trail):  # fading comet trail
            a = max(0.0, 1 - (now - t) / 0.45)
            r = 3 + 9 * a
            g = QtGui.QRadialGradient(pt, r)
            g.setColorAt(0, theme.qcolor(theme.ACCENT, 0.35 * a))
            g.setColorAt(1, theme.qcolor(theme.ACCENT, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(g)
            p.drawEllipse(pt, r, r)
        for pt, t in self.ripples:  # click ripples
            k = (now - t) / 0.7
            r = 10 + 38 * (1 - (1 - k) ** 3)
            p.setBrush(Qt.NoBrush)
            p.setPen(QtGui.QPen(theme.qcolor(theme.ACCENT, 0.8 * (1 - k)), 2.5))
            p.drawEllipse(pt, r, r)
            p.setPen(QtGui.QPen(theme.qcolor(theme.ACCENT_2, 0.5 * (1 - k)), 1.5))
            p.drawEllipse(pt, r * 0.6, r * 0.6)
        c = self.pos_now
        glow = QtGui.QRadialGradient(c, 34)  # soft halo around the real cursor
        glow.setColorAt(0, theme.qcolor(theme.ACCENT, 0.6))
        glow.setColorAt(1, theme.qcolor(theme.ACCENT, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(c, 34, 34)
        ring = 15 + 1.6 * math.sin(now * 5)
        p.setBrush(Qt.NoBrush)
        p.setPen(QtGui.QPen(theme.qcolor(theme.ACCENT, 1.0), 2.4))
        p.drawEllipse(c, ring, ring)
        # name tag
        f = QtGui.QFont(theme.FONT, 9)
        f.setWeight(QtGui.QFont.DemiBold)
        p.setFont(f)
        fm = QtGui.QFontMetrics(f)
        w, h = fm.horizontalAdvance(self.label) + 22, 22
        rect = QtCore.QRectF(c.x() + 16, c.y() + 18, w, h)
        grad = QtGui.QLinearGradient(rect.topLeft(), rect.topRight())
        grad.setColorAt(0, QtGui.QColor(theme.ACCENT))
        grad.setColorAt(1, QtGui.QColor(theme.ACCENT_2))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(rect, 11, 11)
        p.setBrush(QtGui.QColor("white"))
        p.drawEllipse(QtCore.QPointF(rect.x() + 11, rect.center().y()), 2.6, 2.6)
        p.setPen(QtGui.QColor("white"))
        p.drawText(rect.adjusted(19, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, self.label)
