"""Design tokens, the global stylesheet and the animated status orb."""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

ACCENT = "#2f6bff"
ACCENT_2 = "#46a0ff"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f87171"
BG = "#05070d"
SURFACE = "#0d1120"
SURFACE_2 = "#141a2e"
BORDER = "#232b44"
TEXT = "#e8ecf6"
MUTED = "#8a96b4"
FONT = "Segoe UI Variable Text"


def fit_height(w) -> None:
    """Resize a fixed-width top-level widget to exactly the height its layout needs for that width.
    adjustSize() mis-sizes windows with word-wrapped labels, so Qt kept re-resizing them (and logged
    'Unable to set geometry') on every step update."""
    lay = w.layout()
    lay.activate()
    width = w.width()
    h = lay.totalHeightForWidth(width) if lay.hasHeightForWidth() else lay.sizeHint().height()
    h = max(h, lay.minimumSize().height())
    if h != w.height():
        w.setMinimumHeight(0)
        w.resize(width, h)


def qcolor(hex_: str, alpha: float = 1.0) -> QtGui.QColor:
    c = QtGui.QColor(hex_)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def apply_app_style(app: QtWidgets.QApplication) -> None:
    f = QtGui.QFont(FONT, 10)
    f.setStyleStrategy(QtGui.QFont.PreferAntialias)
    if not QtGui.QFontInfo(f).exactMatch():
        f = QtGui.QFont("Segoe UI", 10)
    app.setFont(f)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE + _check_style())


def _check_style() -> str:
    """Checked checkbox needs a tick image; draw it once into the data folder."""
    try:
        from . import config
        path = config.data_dir() / "check.png"
        pm = QtGui.QPixmap(18, 18)
        pm.fill(Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor("white"), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline([QtCore.QPointF(4.5, 9.5), QtCore.QPointF(7.8, 12.8), QtCore.QPointF(13.5, 5.5)])
        p.end()
        pm.save(str(path))
        return f"QCheckBox::indicator:checked {{ image: url({path.as_posix()}); }}"
    except Exception:
        return ""


STYLE = f"""
QWidget {{ color: {TEXT}; }}
QMainWindow, QDialog, #root {{ background: {BG}; }}
QLabel {{ background: transparent; }}
#muted {{ color: {MUTED}; }}
#h1 {{ font-size: 22px; font-weight: 700; }}
#h2 {{ font-size: 15px; font-weight: 600; }}
#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px 10px;
    selection-background-color: {ACCENT}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER}; selection-background-color: {ACCENT}; outline: 0; }}
QPushButton {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 10px; padding: 8px 16px; }}
QPushButton:hover {{ background: #222c47; border-color: #34426a; }}
QPushButton:pressed {{ background: #1a2238; }}
QPushButton:disabled {{ color: #566079; }}
QPushButton#primary {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {ACCENT}, stop:1 {ACCENT_2});
    border: none; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #7aa0ff, stop:1 #b08aff); }}
QPushButton#danger {{ background: #7f1d1d; border: none; color: white; }}
QPushButton#danger:hover {{ background: #b91c1c; }}
QPushButton#ghost {{ background: transparent; border: none; color: {MUTED}; }}
QPushButton#ghost:hover {{ color: {TEXT}; }}
QCheckBox {{ spacing: 10px; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid {BORDER}; background: {SURFACE_2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: none; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item {{ padding: 6px 12px; background: transparent; }}
QMenuBar::item:selected {{ background: {SURFACE_2}; border-radius: 6px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; }}
QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ padding: 10px 14px; border-radius: 10px; margin: 2px 0; color: {MUTED}; }}
QListWidget::item:selected {{ background: {SURFACE_2}; color: {TEXT}; }}
QListWidget::item:hover:!selected {{ background: #151c30; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2b3757; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 8px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {SURFACE_2}; }}
QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
"""


# ---- the Friday cloud: a soft scalloped blue blob with a navy "play" cursor inside -----------------------
CLOUD_DEEP = "#0a1966"
CLOUD_MID = "#2457f0"
CLOUD_SKY = "#4b98ff"
CLOUD_LIGHT = "#a6ecff"
HERO_BG = "#04060d"


def cloud_path(cx: float, cy: float, r: float, t: float, lobes: int = 8, amp: float = 0.062, speed: float = 0.5) -> QtGui.QPainterPath:
    """Scalloped blob: radius wobbles around the circle, and the lobes slowly drift with time."""
    path = QtGui.QPainterPath()
    n = 96
    for i in range(n + 1):
        th = 2 * math.pi * i / n
        rr = r * (1 + amp * math.cos(lobes * th + t * speed * 2.0) + amp * 0.28 * math.cos((lobes + 3) * th - t * speed * 1.4))
        pt = QtCore.QPointF(cx + rr * math.cos(th), cy + rr * math.sin(th))
        path.moveTo(pt) if i == 0 else path.lineTo(pt)
    path.closeSubpath()
    return path


def _cloud_colors(state: str) -> tuple[str, str, str, str]:
    if state == "error":
        return "#5a0d14", "#d93a4a", "#ff7b86", "#ffd0d4"
    if state == "done":
        return "#07455b", "#119fb3", "#37d6c8", "#c8fff0"
    return CLOUD_DEEP, CLOUD_MID, CLOUD_SKY, CLOUD_LIGHT


def paint_cloud(p: QtGui.QPainter, cx: float, cy: float, R: float, t: float, state: str = "idle", glow: bool = True) -> None:
    """Draw the Friday cloud with state-dependent motion. R is the body radius."""
    p.save()
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    deep, mid, sky, light = _cloud_colors(state)
    speed = {"idle": 0.5, "connecting": 1.6, "listening": 1.0, "thinking": 2.2, "acting": 1.4}.get(state, 0.4)
    amp = {"listening": 0.095, "thinking": 0.085, "acting": 0.078}.get(state, 0.062)
    pulse = 1.0
    if state == "idle":
        pulse = 1 + 0.018 * math.sin(t * 1.6)
    elif state in ("listening", "acting"):
        pulse = 1 + 0.045 * math.sin(t * 4.2)
    elif state == "connecting":
        pulse = 1 + 0.03 * math.sin(t * 3.0)
    c = QtCore.QPointF(cx, cy)
    if glow:                                    # soft outer glow
        g = QtGui.QRadialGradient(c, R * 1.9)
        g.setColorAt(0.0, qcolor(sky, 0.34))
        g.setColorAt(0.55, qcolor(sky, 0.10))
        g.setColorAt(1.0, qcolor(sky, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawEllipse(c, R * 1.9, R * 1.9)
    if state == "listening":                    # sound rings
        for i in range(3):
            ph = (t * 0.7 + i / 3) % 1.0
            p.setPen(QtGui.QPen(qcolor(light, 0.5 * (1 - ph)), max(1.0, R * 0.05)))
            p.setBrush(Qt.NoBrush)
            rr = R * (1.12 + ph * 0.75)
            p.drawEllipse(c, rr, rr)
    body = cloud_path(cx, cy, R * pulse, t, amp=amp, speed=speed)
    g = QtGui.QRadialGradient(QtCore.QPointF(cx - R * 0.12, cy - R * 0.1), R * 1.18)
    g.setColorAt(0.0, qcolor(deep))
    g.setColorAt(0.34, qcolor(mid))
    g.setColorAt(0.72, qcolor(sky))
    g.setColorAt(1.0, qcolor(light))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawPath(body)
    rim = QtGui.QPen(qcolor("#ffffff", 0.55), max(1.0, R * 0.035))
    p.setPen(rim)
    p.setBrush(Qt.NoBrush)
    p.drawPath(body)
    hl = QtGui.QRadialGradient(QtCore.QPointF(cx - R * 0.45, cy - R * 0.55), R * 0.7)   # glass highlight
    hl.setColorAt(0.0, qcolor("#ffffff", 0.38))
    hl.setColorAt(1.0, qcolor("#ffffff", 0.0))
    p.setPen(Qt.NoPen)
    p.setBrush(hl)
    p.drawPath(body)
    # the glyph in the middle
    gl = QtGui.QPainterPath()
    k = R * 0.40
    shift = (math.sin(t * 5.0) * R * 0.07) if state == "acting" else 0.0
    gx = cx - k * 0.12 + shift
    if state == "done":
        pen = QtGui.QPen(qcolor("#ffffff"), max(2.0, R * 0.16), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline([QtCore.QPointF(cx - R * 0.30, cy + R * 0.02), QtCore.QPointF(cx - R * 0.08, cy + R * 0.25),
                        QtCore.QPointF(cx + R * 0.34, cy - R * 0.22)])
    elif state == "error":
        pen = QtGui.QPen(qcolor("#ffffff"), max(2.0, R * 0.15), Qt.SolidLine, Qt.RoundCap)
        p.setPen(pen)
        d = R * 0.26
        p.drawLine(QtCore.QPointF(cx - d, cy - d), QtCore.QPointF(cx + d, cy + d))
        p.drawLine(QtCore.QPointF(cx + d, cy - d), QtCore.QPointF(cx - d, cy + d))
    else:
        p.translate(gx, cy)
        if state in ("thinking", "connecting"):
            p.rotate(math.sin(t * 2.4) * 14)
        gl.moveTo(-k * 0.62, -k * 0.82)
        gl.lineTo(k * 0.98, k * 0.04)
        gl.lineTo(-k * 0.62, k * 0.86)
        gl.closeSubpath()
        fill = QtGui.QLinearGradient(-k, -k, k, k)
        fill.setColorAt(0, qcolor("#0b1b6e"))
        fill.setColorAt(1, qcolor("#050c3a"))
        p.setBrush(fill)
        p.setPen(QtGui.QPen(qcolor("#071348"), max(1.0, k * 0.34), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(gl)
    p.restore()


class Orb(QtWidgets.QWidget):
    """The Friday cloud as a state indicator: idle, connecting, listening, thinking, acting, done, error."""
    def __init__(self, size: int = 30, parent=None, always_animate: bool = False) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.state = "idle"
        self.always = always_animate
        self.t = 0.0
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        if always_animate:
            self.timer.start()

    def set_state(self, state: str) -> None:
        self.state = state
        if state in ("idle", "done", "error") and not self.always:
            self.timer.stop()
        elif not self.timer.isActive():
            self.timer.start()
        self.update()

    def hideEvent(self, e) -> None:
        self.timer.stop()
        super().hideEvent(e)

    def showEvent(self, e) -> None:
        if self.always or self.state not in ("idle", "done", "error"):
            self.timer.start()
        super().showEvent(e)

    def _tick(self) -> None:
        self.t += 0.033
        self.update()

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        w = self.width()
        paint_cloud(p, w / 2, w / 2, w * 0.30, self.t, self.state)


def paint_shadow(painter: QtGui.QPainter, rect: QtCore.QRectF, radius: float, spread: int = 12, alpha: int = 70,
                 dy: int = 4) -> None:
    """Soft drop shadow painted inside the window's own margins.
    (QGraphicsDropShadowEffect bleeds past the window edge on a translucent top-level: Windows then rejects every
    repaint with "UpdateLayeredWindowIndirect failed", which made the status pill lag and hang.)"""
    painter.setPen(Qt.NoPen)
    for i in range(spread, 0, -1):
        a = int(alpha * (1 - i / (spread + 1)) ** 2 / 3)
        painter.setBrush(QtGui.QColor(0, 0, 0, a))
        painter.drawRoundedRect(rect.adjusted(-i, -i + dy, i, i + dy), radius + i, radius + i)


class FadeMixin:
    """Fade + slight slide when a frameless window appears or disappears."""
    def fade_in(self, y_from: int | None = None) -> None:
        self.setWindowOpacity(0.0)
        self.show()
        a = QtCore.QPropertyAnimation(self, b"windowOpacity", self)
        a.setDuration(180)
        a.setStartValue(0.0)
        a.setEndValue(1.0)
        a.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        a.start(QtCore.QAbstractAnimation.DeleteWhenStopped)
        self._anim = a

    def fade_out(self) -> None:
        if not self.isVisible():
            return
        a = QtCore.QPropertyAnimation(self, b"windowOpacity", self)
        a.setDuration(160)
        a.setStartValue(self.windowOpacity())
        a.setEndValue(0.0)
        a.finished.connect(self.hide)
        a.start(QtCore.QAbstractAnimation.DeleteWhenStopped)
        self._anim = a
