"""PySide6 UI: home window, floating command bar, status pill, pointer overlay, settings, onboarding."""
from __future__ import annotations

import html
import json
import math
import sys
import threading
import time

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal

from . import config, theme, winutil
from .agent import Agent, list_live_models
from .overlay import PointerOverlay
from . import autostart
from .bridge import FridayBridge, TokenStore
from .remote import RemoteError, RemoteLink, socket_url
from .voice import MicHub
from .wake import WakeListener
from .theme import ACCENT, ACCENT_2, AMBER, BORDER, GREEN, MUTED, RED, FadeMixin, Orb


def icon_pixmap(size: int = 128) -> QtGui.QPixmap:
    """The Friday app icon: a soft white squircle with the blue cloud in it."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    m = size * 0.04
    g = QtGui.QLinearGradient(0, 0, 0, size)
    g.setColorAt(0, QtGui.QColor("#ffffff"))
    g.setColorAt(1, QtGui.QColor("#dfe7f7"))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(QtCore.QRectF(m, m, size - 2 * m, size - 2 * m), size * 0.24, size * 0.24)
    theme.paint_cloud(p, size / 2, size / 2, size * 0.28, 0.6, "idle", glow=False)
    p.end()
    return pm


def app_icon() -> QtGui.QIcon:
    ic = QtGui.QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(icon_pixmap(s))
    return ic


def load_recent() -> list[str]:
    try:
        return [str(x) for x in json.loads((config.data_dir() / "recent.json").read_text("utf-8"))][:8]
    except (OSError, ValueError):
        return []


def remember(task: str) -> None:
    items = [task] + [t for t in load_recent() if t != task]
    try:
        (config.data_dir() / "recent.json").write_text(json.dumps(items[:8], ensure_ascii=False), "utf-8")
    except OSError:
        pass


class Bridge(QtCore.QObject):
    """Agent callbacks run on the agent thread; signals hop them onto the UI thread."""
    phase = Signal(str, str)
    caption = Signal(str)
    heard = Signal(str)
    approval = Signal(str, int)
    approval_closed = Signal()
    running = Signal(bool)
    pointer = Signal(int, int, str)
    step = Signal(str, str)
    paused = Signal(bool)
    wake = Signal(str)
    draw = Signal(str, list, str, int)
    wake_error = Signal(str)
    models = Signal(list, str)


# ---------------------------------------------------------------------------------------------
class StatusPill(QtWidgets.QWidget, FadeMixin):
    """Always-on-top, never takes focus, invisible to screenshots."""
    stop_clicked = Signal()
    pause_clicked = Signal()
    decided = Signal(bool)

    def __init__(self) -> None:
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.setFixedWidth(560)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(24, 14, 24, 30)   # the painted shadow lives inside these margins
        self.box = QtWidgets.QFrame()
        self.box.setStyleSheet(f"QFrame#pill {{ background: rgba(12,17,31,0.95); border: 1px solid rgba(91,140,255,0.38);"
                               f" border-radius: 22px; }}")
        self.box.setObjectName("pill")
        outer.addWidget(self.box)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(16, 12, 14, 12)
        lay.setSpacing(8)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(12)
        self.orb = Orb(34)
        self.status = QtWidgets.QLabel("Ready")
        self.status.setStyleSheet("font-size:15px;font-weight:600;")
        self.stop = QtWidgets.QPushButton("Stop")
        self.stop.setObjectName("danger")
        self.stop.setFocusPolicy(Qt.NoFocus)
        self.stop.setCursor(Qt.PointingHandCursor)
        self.stop.setStyleSheet("padding:6px 16px;border-radius:14px;")
        self.stop.clicked.connect(self.stop_clicked)
        self.pause = QtWidgets.QPushButton("Pause")
        self.pause.setFocusPolicy(Qt.NoFocus)
        self.pause.setCursor(Qt.PointingHandCursor)
        self.pause.setStyleSheet("padding:6px 16px;border-radius:14px;")
        self.pause.clicked.connect(self.pause_clicked)
        self.steps_btn = QtWidgets.QPushButton("Steps")
        self.steps_btn.setCheckable(True)
        self.steps_btn.setChecked(True)
        self.steps_btn.setObjectName("ghost")
        self.steps_btn.setFocusPolicy(Qt.NoFocus)
        self.steps_btn.setCursor(Qt.PointingHandCursor)
        self.steps_btn.toggled.connect(self._toggle_steps)
        top.addWidget(self.orb)
        top.addWidget(self.status, 1)
        top.addWidget(self.steps_btn)
        top.addWidget(self.pause)
        top.addWidget(self.stop)
        lay.addLayout(top)
        self.steps_label = QtWidgets.QLabel("")
        self.steps_label.setTextFormat(Qt.RichText)
        self.steps_label.setStyleSheet("padding-left:46px;padding-right:6px;font-size:12px;")
        self.steps_label.hide()
        lay.addWidget(self.steps_label)
        self._steps: list[list[str]] = []
        self._paused = False
        self.caption = QtWidgets.QLabel("")
        self.caption.setWordWrap(True)
        self.caption.setStyleSheet(f"color:{theme.TEXT};font-size:13px;padding-left:46px;padding-right:6px;")
        self.caption.hide()
        lay.addWidget(self.caption)

        self.ask = QtWidgets.QFrame()
        self.ask.setStyleSheet("QFrame#ask { background: rgba(251,191,36,0.09); border: 1px solid rgba(251,191,36,0.45);"
                               " border-radius: 14px; }")
        self.ask.setObjectName("ask")
        a = QtWidgets.QVBoxLayout(self.ask)
        a.setContentsMargins(14, 10, 14, 12)
        a.setSpacing(8)
        head = QtWidgets.QLabel("NEEDS YOUR APPROVAL")
        head.setStyleSheet(f"color:{AMBER};font-size:10px;font-weight:700;letter-spacing:1px;")
        self.ask_text = QtWidgets.QLabel("")
        self.ask_text.setWordWrap(True)
        self.ask_text.setStyleSheet("font-size:14px;font-weight:600;")
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.setStyleSheet(f"QProgressBar{{background:#2a2f45;border:none;border-radius:2px;}}"
                               f"QProgressBar::chunk{{background:{AMBER};border-radius:2px;}}")
        row = QtWidgets.QHBoxLayout()
        self.ok = QtWidgets.QPushButton("Approve")
        self.ok.setStyleSheet(f"QPushButton{{background:{GREEN};color:#04130d;border:none;font-weight:700;"
                              f"border-radius:12px;padding:7px 22px;}}QPushButton:hover{{background:#5eead4;}}")
        self.no = QtWidgets.QPushButton("Deny")
        self.no.setStyleSheet("padding:7px 22px;border-radius:12px;")
        self.count = QtWidgets.QLabel("")
        self.count.setStyleSheet(f"color:{MUTED};")
        for b in (self.ok, self.no):
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.ok)
        row.addWidget(self.no)
        row.addStretch(1)
        row.addWidget(self.count)
        for w in (head, self.ask_text, self.bar):
            a.addWidget(w)
        a.addLayout(row)
        self.ask.hide()
        lay.addWidget(self.ask)
        self.ok.clicked.connect(lambda: self._decide(True))
        self.no.clicked.connect(lambda: self._decide(False))
        self._deadline = 0.0
        self._total = 1.0
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._hide = QtCore.QTimer(self)
        self._hide.setSingleShot(True)
        self._hide.timeout.connect(self.fade_out)
        self._excluded = False

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._excluded:
            self._excluded = winutil.exclude_from_capture(int(self.winId()))
        self.place()

    # -- live step list --------------------------------------------------------------------
    _ICON = {"running": ("●", ACCENT), "ok": ("✓", GREEN), "failed": ("✕", RED), "skipped": ("–", MUTED)}

    def clear_steps(self) -> None:
        self._steps.clear()
        self._render_steps()

    def add_step(self, text: str, state: str) -> None:
        if state != "running" and self._steps and self._steps[-1][0] == text and self._steps[-1][1] == "running":
            self._steps[-1][1] = state
        else:
            self._steps.append([text, state])
        del self._steps[:-6]
        self._render_steps()

    def _render_steps(self) -> None:
        rows = []
        for text, state in self._steps:
            icon, color = self._ICON.get(state, ("•", MUTED))
            tcol = {"running": theme.TEXT, "failed": RED}.get(state, MUTED)
            rows.append(f'<span style="color:{color}">{icon}</span>&nbsp;&nbsp;'
                        f'<span style="color:{tcol}">{html.escape(text)}</span>')
        self.steps_label.setText("<br>".join(rows))
        self.steps_label.setVisible(bool(rows) and self.steps_btn.isChecked())
        if self.isVisible():
            self.place()

    def _toggle_steps(self, on: bool) -> None:
        self.steps_label.setVisible(on and bool(self._steps))
        self.place()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.pause.setText("Resume" if paused else "Pause")
        self.pause.setObjectName("primary" if paused else "")
        self.pause.setStyleSheet("padding:6px 16px;border-radius:14px;")
        self.pause.style().unpolish(self.pause)
        self.pause.style().polish(self.pause)
        if paused:
            self.orb.set_state("idle")
            self.status.setText("Paused")
            self.caption.setText("Take your time. Press Resume to continue, or Stop to cancel.")
            self.caption.show()
        self.place()

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        theme.paint_shadow(p, QtCore.QRectF(self.box.geometry()), 22, spread=10, alpha=90, dy=4)

    def place(self) -> None:
        theme.fit_height(self)
        geo = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.top() + 4)

    def set_state(self, state: str) -> None:
        self.orb.set_state(state)

    def set_status(self, text: str, caption: str | None = None, keep: int = 0, state: str | None = None) -> None:
        self.status.setText(text)
        if state:
            self.orb.set_state(state)
        if caption is not None:
            self.caption.setText(caption)
            self.caption.setVisible(bool(caption))
        self._hide.stop()
        if keep:
            self._hide.start(keep)
        if not self.isVisible():
            self.fade_in()
        else:
            self.setWindowOpacity(1.0)
        self.place()

    def ask_approval(self, text: str, ms: int) -> None:
        self.ask_text.setText(text)
        self.ask.show()
        self._total = ms / 1000
        self._deadline = time.monotonic() + self._total
        self._timer.start(50)
        self._tick()
        self._hide.stop()
        if not self.isVisible():
            self.fade_in()
        self.place()
        QtWidgets.QApplication.beep()

    def close_approval(self) -> None:
        self._timer.stop()
        self.ask.hide()
        self.place()

    def _tick(self) -> None:
        left = max(0.0, self._deadline - time.monotonic())
        self.bar.setValue(int(1000 * left / self._total))
        self.count.setText(f"{left:.0f}s")

    def _decide(self, ok: bool) -> None:
        self.close_approval()
        self.decided.emit(ok)


# ---------------------------------------------------------------------------------------------
class Composer(QtWidgets.QWidget, FadeMixin):
    """Spotlight-style command bar (Ctrl+Alt+Space)."""
    submitted = Signal(str)
    voice = Signal()

    def __init__(self) -> None:
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedWidth(700)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(30, 20, 30, 40)
        self.box = QtWidgets.QFrame()
        self.box.setObjectName("bar")
        self.box.setStyleSheet("QFrame#bar { background: rgba(12,17,31,0.97); border: 1px solid #2c3860; border-radius: 24px; }")
        outer.addWidget(self.box)
        lay = QtWidgets.QVBoxLayout(self.box)
        lay.setContentsMargins(18, 14, 14, 12)
        lay.setSpacing(10)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(12)
        self.orb = Orb(36)
        self.orb.set_state("acting")
        self.line = QtWidgets.QLineEdit()
        self.line.setPlaceholderText("Ask Friday to do something on this PC…")
        self.line.setStyleSheet("QLineEdit{background:transparent;border:none;font-size:20px;padding:6px 2px;}"
                                "QLineEdit:focus{border:none;}")
        self.mic = QtWidgets.QPushButton("🎤")
        self.mic.setToolTip("Start a voice session")
        self.mic.setStyleSheet("QPushButton{border-radius:18px;padding:8px 12px;font-size:15px;}")
        self.mic.setCursor(Qt.PointingHandCursor)
        self.run = QtWidgets.QPushButton("Run  ↵")
        self.run.setObjectName("primary")
        self.run.setCursor(Qt.PointingHandCursor)
        self.run.setStyleSheet("border-radius:18px;padding:9px 18px;")
        row.addWidget(self.orb)
        row.addWidget(self.line, 1)
        row.addWidget(self.mic)
        row.addWidget(self.run)
        lay.addLayout(row)
        self.recents = QtWidgets.QListWidget()
        self.recents.setFixedHeight(0)
        self.recents.setCursor(Qt.PointingHandCursor)
        lay.addWidget(self.recents)
        self.hint = QtWidgets.QLabel("Enter to run   ·   Esc to close   ·   Esc twice anywhere stops a running task")
        self.hint.setObjectName("muted")
        self.hint.setStyleSheet(f"color:{MUTED};font-size:11px;padding-left:4px;")
        lay.addWidget(self.hint)
        self.line.returnPressed.connect(self._submit)
        self.run.clicked.connect(self._submit)
        self.mic.clicked.connect(lambda: (self.fade_out(), self.voice.emit()))
        self.recents.itemClicked.connect(lambda it: (self.line.setText(it.data(Qt.UserRole)), self._submit()))
        self._shown_at = 0.0
        self._excluded = False

    def _submit(self) -> None:
        t = self.line.text().strip()
        if not t:
            return
        self.fade_out()
        self.submitted.emit(t)

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        theme.paint_shadow(p, QtCore.QRectF(self.box.geometry()), 24, spread=14, alpha=100, dy=6)

    def present(self) -> None:
        self.line.clear()
        items = load_recent()[:4]
        self.recents.clear()
        for t in items:
            it = QtWidgets.QListWidgetItem("↺   " + t)
            it.setData(Qt.UserRole, t)
            self.recents.addItem(it)
        self.recents.setFixedHeight(min(len(items), 4) * 44 + 6 if items else 0)
        theme.fit_height(self)
        geo = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.move(geo.center().x() - self.width() // 2, geo.top() + int(geo.height() * 0.2))
        self._shown_at = time.monotonic()
        self.fade_in()
        if not self._excluded:
            self._excluded = winutil.exclude_from_capture(int(self.winId()))
        winutil.activate(int(self.winId()))
        self.activateWindow()
        self.line.setFocus()

    def toggle(self) -> None:
        if self.isVisible():
            self.fade_out()
        else:
            self.present()

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:
        if e.key() == Qt.Key_Escape:
            self.fade_out()
        else:
            super().keyPressEvent(e)

    def changeEvent(self, e: QtCore.QEvent) -> None:
        if (e.type() == QtCore.QEvent.ActivationChange and self.isVisible() and not self.isActiveWindow()
                and time.monotonic() - self._shown_at > 0.5):
            self.fade_out()
        super().changeEvent(e)


# ---------------------------------------------------------------------------------------------
def card() -> QtWidgets.QFrame:
    f = QtWidgets.QFrame()
    f.setObjectName("card")
    return f


def label(text: str, name: str = "", wrap: bool = False) -> QtWidgets.QLabel:
    l = QtWidgets.QLabel(text)
    if name:
        l.setObjectName(name)
    l.setWordWrap(wrap)
    return l


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, settings: config.Settings, bridge: Bridge, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Friday Settings")
        self.setMinimumSize(720, 520)
        self.s = settings
        self.bridge = bridge
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 16)
        body = QtWidgets.QHBoxLayout()
        self.nav = QtWidgets.QListWidget()
        self.nav.setFixedWidth(170)
        self.pages = QtWidgets.QStackedWidget()
        body.addWidget(self.nav)
        body.addSpacing(10)
        body.addWidget(self.pages, 1)
        root.addLayout(body, 1)
        for name in ("Account", "Model", "Pointer", "Voice", "Safety & privacy"):
            self.nav.addItem(name)
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)

        # Account
        self.key = QtWidgets.QLineEdit()
        self.key.setEchoMode(QtWidgets.QLineEdit.Password)
        self.key.setPlaceholderText("Paste your Gemini API key")
        self.key_state = label("", "muted")
        save = QtWidgets.QPushButton("Save key")
        save.setObjectName("primary")
        rem = QtWidgets.QPushButton("Remove")
        save.clicked.connect(self._save_key)
        rem.clicked.connect(self._remove_key)
        kb = QtWidgets.QHBoxLayout()
        kb.addWidget(self.key, 1)
        kb.addWidget(save)
        kb.addWidget(rem)
        self.pages.addWidget(self._page("Account", "Your key is stored in Windows Credential Manager and never logged.",
                                        [kb, self.key_state]))
        # Model
        self.model = QtWidgets.QComboBox()
        self.model.setEditable(True)
        self.model.addItem(settings.model)
        self.model.setCurrentText(settings.model)
        detect = QtWidgets.QPushButton("Detect models")
        detect.clicked.connect(self._detect)
        mrow = QtWidgets.QHBoxLayout()
        mrow.addWidget(self.model, 1)
        mrow.addWidget(detect)
        self.detect_state = label("", "muted")
        bridge.models.connect(self._models)
        self.res = QtWidgets.QComboBox()
        self.res.addItems(["LOW", "MEDIUM", "HIGH"])
        self.res.setCurrentText(settings.media_resolution.upper())
        self.settle = QtWidgets.QDoubleSpinBox()
        self.settle.setRange(0.2, 5.0)
        self.settle.setSingleStep(0.1)
        self.settle.setValue(settings.settle)
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(1, 200)
        self.steps.setValue(settings.max_steps)
        self.pages.addWidget(self._page("Model", "Pick a Gemini Live model and how much detail it sees.", [
            mrow, self.detect_state, self._field("Screenshot detail", self.res),
            self._field("Max wait for the screen to settle (s)", self.settle),
            self._field("Max steps per task", self.steps)]))
        # Pointer
        self.speed = QtWidgets.QComboBox()
        for key, name in (("slow", "Slow, easy to follow"), ("balanced", "Balanced"), ("fast", "Fast")):
            self.speed.addItem(name, key)
        self.speed.setCurrentIndex(max(0, self.speed.findData(settings.pointer_speed)))
        self.monitor = QtWidgets.QSpinBox()
        self.monitor.setRange(1, 64)
        self.monitor.setValue(settings.monitor_index)
        self.glow = QtWidgets.QCheckBox("Show the glow, trail and name tag around the agent's pointer")
        self.glow.setChecked(settings.pointer_glow)
        self.pages.addWidget(self._page("Pointer", "Friday moves your real cursor. Choose how fast, and whether to "
                                        "highlight it so you can follow along.", [
            self._field("Pointer speed", self.speed), self.glow,
            self._field("Display number (1 is the default)", self.monitor),
            label("Select a connected display. A missing display stops capture; Friday never switches automatically.", "muted", True)]))
        # Voice
        self.voice = QtWidgets.QCheckBox("Speak replies aloud (the mic is muted while it talks)")
        self.voice.setChecked(settings.voice_replies)
        self.silence = QtWidgets.QSpinBox()
        self.silence.setRange(100, 3000)
        self.silence.setValue(settings.silence_ms)
        self.wake = QtWidgets.QCheckBox("Listen for \u201cFriday\u201d (runs on this PC; nothing is sent until you say it)")
        self.wake.setChecked(settings.wake_word)
        self.persistent = QtWidgets.QCheckBox("Keep the session open after a task and wait for my next request")
        self.persistent.setChecked(settings.persistent)
        self.dock_box = QtWidgets.QCheckBox("Show the floating Friday button (click it to open the command bar)")
        self.dock_box.setChecked(settings.show_dock)
        self.pages.addWidget(self._page("Voice", "Say \u201cFriday\u201d to start. Say \u201cFriday stop\u201d to cancel the "
                                        "current task, \u201cFriday pause\u201d or \u201cFriday shutdown\u201d to turn me off.", [
            self.wake, self.persistent, self.dock_box, self.voice, self._field("Silence that ends your turn (ms)", self.silence)]))
        # Safety
        self.strict = QtWidgets.QCheckBox("Ask before clicking controls Friday can't identify")
        self.strict.setChecked(settings.strict_clicks)
        self.log = QtWidgets.QComboBox()
        self.log.addItems(["off", "metrics", "debug"])
        self.log.setCurrentText(settings.log_level)
        self.login_box = QtWidgets.QCheckBox("Start Friday in the background when I sign in to Windows")
        self.login_box.setChecked(settings.start_with_windows)
        self.resume_box = QtWidgets.QCheckBox("Pause when I touch the mouse and carry on once I let go (otherwise Friday stops)")
        self.resume_box.setChecked(settings.auto_resume)
        self.bridge_box = QtWidgets.QCheckBox("Let the Flux web app on this PC give Friday tasks (asks you to allow it first)")
        self.bridge_box.setChecked(settings.bridge)
        forget = QtWidgets.QPushButton("Forget all paired web pages")
        live = getattr(parent, "flux", None)      # the running bridge keeps its own copy: clear that one
        store = live.tokens if live is not None else TokenStore(config.data_dir() / "bridge.json")
        forget.clicked.connect(lambda: (store.revoke_all(),
                                        QtWidgets.QMessageBox.information(self, "Friday", "All paired web pages were removed.")))
        self.pages.addWidget(self._page("Safety & privacy", "Friday always asks before Enter, risky shortcuts and "
                                        "buttons like Send, Delete or Pay.", [
            self.strict, self.resume_box, self.login_box, self.bridge_box, forget, self._field("Task logs (stay on this PC)", self.log),
            label("metrics keeps timings and command names. debug also keeps every screenshot the model saw.", "muted", True)]))

        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        box.button(QtWidgets.QDialogButtonBox.Save).setObjectName("primary")
        box.accepted.connect(self._accept)
        box.rejected.connect(self.reject)
        root.addWidget(box)
        self.nav.setCurrentRow(0)
        self._refresh_key_state()

    def _page(self, title: str, sub: str, rows: list) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(12)
        v.addWidget(label(title, "h1"))
        v.addWidget(label(sub, "muted", True))
        v.addSpacing(6)
        for r in rows:
            v.addLayout(r) if isinstance(r, QtWidgets.QLayout) else v.addWidget(r)
        v.addStretch(1)
        return w

    def _field(self, title: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        v.addWidget(label(title, "muted"))
        v.addWidget(widget)
        return w

    def _refresh_key_state(self) -> None:
        k, where = config.get_api_key()
        self.key_state.setText(f"✓ Key in use: {where}" if k else "No key saved yet.")

    def _save_key(self) -> None:
        if self.key.text().strip():
            try:
                config.save_api_key(self.key.text())
                self.key.clear()
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Friday", f"Could not save the key: {e}")
        self._refresh_key_state()

    def _remove_key(self) -> None:
        config.delete_api_key()
        self._refresh_key_state()

    def _detect(self) -> None:
        k, _ = config.get_api_key()
        if not k:
            self.detect_state.setText("Save an API key first.")
            return
        self.detect_state.setText("Asking Google…")

        def work():
            try:
                self.bridge.models.emit(list_live_models(k), "")
            except Exception as e:
                self.bridge.models.emit([], str(e)[:160])
        threading.Thread(target=work, daemon=True).start()

    def _models(self, names: list, err: str) -> None:
        if err:
            self.detect_state.setText("Failed: " + err)
            return
        cur = self.model.currentText()
        self.model.clear()
        self.model.addItems(names)
        self.model.setCurrentText(cur if cur in names else (names[0] if names else cur))
        self.detect_state.setText(f"{len(names)} Live models available." if names else "No Live models for this key.")

    def _accept(self) -> None:
        s = self.s
        s.model = self.model.currentText().strip() or s.model
        s.settle = self.settle.value()
        s.silence_ms = self.silence.value()
        s.media_resolution = self.res.currentText()
        s.log_level = self.log.currentText()
        s.voice_replies = self.voice.isChecked()
        s.wake_word = self.wake.isChecked()
        s.persistent = self.persistent.isChecked()
        s.show_dock = self.dock_box.isChecked()
        s.monitor_index = self.monitor.value()
        s.pointer_speed = self.speed.currentData()
        s.pointer_glow = self.glow.isChecked()
        s.strict_clicks = self.strict.isChecked()
        s.bridge = self.bridge_box.isChecked()
        s.start_with_windows = self.login_box.isChecked()
        s.auto_resume = self.resume_box.isChecked()
        s.max_steps = self.steps.value()
        s.save()
        self.accept()


class Onboarding(QtWidgets.QDialog):
    """Three-step first run: what it is, connect a key, how to stay in control."""

    def __init__(self, settings: config.Settings, parent=None) -> None:
        super().__init__(parent)
        self.s = settings
        self.setWindowTitle("Welcome to Friday")
        self.setFixedSize(620, 480)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 24)
        self.stack = QtWidgets.QStackedWidget()
        root.addWidget(self.stack, 1)

        def page(title, sub, widgets):
            w = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(w)
            v.setSpacing(14)
            orb = Orb(64)
            orb.set_state("acting")
            v.addWidget(orb, 0, Qt.AlignLeft)
            v.addWidget(label(title, "h1"))
            v.addWidget(label(sub, "muted", True))
            v.addSpacing(6)
            for x in widgets:
                v.addWidget(x)
            v.addStretch(1)
            self.stack.addWidget(w)

        page("Your PC, on voice.", "Friday looks at your screen, moves the mouse, clicks and types for you. "
             "Tell it what you want in plain words, typed or spoken.",
             [self._tip("👀", "It sees", "A screenshot of your main display goes to Google Gemini to decide each step."),
              self._tip("🖱", "It acts", "It uses your real mouse and keyboard, with a glowing pointer so you can follow it.")])
        self.key = QtWidgets.QLineEdit()
        self.key.setEchoMode(QtWidgets.QLineEdit.Password)
        self.key.setPlaceholderText("Paste your Gemini API key")
        self.key_msg = label("", "muted", True)
        k, where = config.get_api_key()
        if k:
            self.key_msg.setText(f"✓ A key is already available ({where}). You can continue.")
        page("Connect Gemini", "Friday uses your own Gemini API key (aistudio.google.com/apikey). It is stored in "
             "Windows Credential Manager and never logged.", [self.key, self.key_msg])
        page("You stay in control", "Supervise it like you would a new assistant.",
             [self._tip("⎋", "Esc twice", "Stops everything, from any app."),
              self._tip("✋", "Move the mouse", "Interrupts the current action immediately."),
              self._tip("🛡", "It asks first", "Approve or deny Enter, Send, Delete, Pay and similar steps.")])
        nav = QtWidgets.QHBoxLayout()
        self.dots = [QtWidgets.QLabel("●") for _ in range(3)]
        for d in self.dots:
            nav.addWidget(d)
        nav.addStretch(1)
        self.back = QtWidgets.QPushButton("Back")
        self.next = QtWidgets.QPushButton("Next")
        self.next.setObjectName("primary")
        nav.addWidget(self.back)
        nav.addWidget(self.next)
        root.addLayout(nav)
        self.back.clicked.connect(lambda: self._go(self.stack.currentIndex() - 1))
        self.next.clicked.connect(self._next)
        self._go(0)

    def _tip(self, icon: str, title: str, text: str) -> QtWidgets.QFrame:
        f = card()
        h = QtWidgets.QHBoxLayout(f)
        h.setContentsMargins(16, 12, 16, 12)
        i = QtWidgets.QLabel(icon)
        i.setStyleSheet("font-size:22px;")
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label(title, "h2"))
        col.addWidget(label(text, "muted", True))
        h.addWidget(i)
        h.addSpacing(8)
        h.addLayout(col, 1)
        return f

    def _go(self, i: int) -> None:
        i = max(0, min(i, self.stack.count() - 1))
        self.stack.setCurrentIndex(i)
        self.back.setVisible(i > 0)
        self.next.setText("Get started" if i == self.stack.count() - 1 else "Next")
        for n, d in enumerate(self.dots):
            d.setStyleSheet(f"color:{ACCENT if n == i else BORDER};font-size:10px;")

    def _next(self) -> None:
        i = self.stack.currentIndex()
        if i == 1 and self.key.text().strip():
            try:
                config.save_api_key(self.key.text())
                self.key.clear()
                self.key_msg.setText("✓ Key saved to Windows Credential Manager.")
            except Exception as e:
                self.key_msg.setText(f"Could not save the key: {e}")
                return
        if i == self.stack.count() - 1:
            self.s.onboarded = True
            self.s.save()
            self.accept()
        else:
            self._go(i + 1)


# ---------------------------------------------------------------------------------------------
class FluxLink(QtCore.QObject):
    """Qt side of the Flux bridge. The bridge calls these from its own thread; each call becomes a signal so the work
    runs on the GUI thread. New browsers must be allowed by the user in a dialog before they get a token."""
    sig_task = Signal(str)
    sig_stop = Signal()
    sig_pause = Signal()
    sig_resume = Signal()
    sig_voice = Signal(bool)
    sig_approve = Signal(bool)
    sig_pair = Signal(str, object)

    def start_task(self, text: str) -> None: self.sig_task.emit(text)
    def stop(self) -> None: self.sig_stop.emit()
    def pause(self) -> None: self.sig_pause.emit()
    def resume(self) -> None: self.sig_resume.emit()
    def set_voice(self, on: bool) -> None: self.sig_voice.emit(on)
    def resolve_approval(self, allow: bool) -> None: self.sig_approve.emit(allow)

    def ask_pair(self, origin: str):
        import concurrent.futures
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.sig_pair.emit(origin, fut)
        return fut


class PhoneDialog(QtWidgets.QDialog):
    """Use Friday from a phone: shows the one-time code and whether this PC is reachable."""
    changed = Signal(str, str)          # RemoteLink reports from its own thread

    TEXT = {"off": "Phone access is off.", "connecting": "Connecting to the Flux server… (a sleeping server can take a minute)",
            "waiting": "Type this code in Friday mode on your phone. Keep this window open. It works once, for 5 minutes.",
            "online": "Phone access is on. Open Flux on your phone and choose Friday.",
            "offline": "The Flux server is not reachable. Trying again…",
            "unlinked": "This PC was removed from your Flux account."}

    def __init__(self, remote: RemoteLink, settings: config.Settings, parent=None) -> None:
        super().__init__(parent)
        self.remote, self.s = remote, settings
        self.setWindowTitle("Use Friday from your phone")
        self.setMinimumWidth(500)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(28, 24, 28, 20)
        v.setSpacing(14)
        v.addWidget(label("Use Friday from your phone", "h1"))
        v.addWidget(label("Open Flux on your phone, sign in, choose Friday and type the code. Your phone can then give Friday "
                          "tasks on this PC and answer its approval questions. Messages travel through your Flux server; "
                          "your screen and microphone are not sent to the phone.", "muted", True))
        self.code = QtWidgets.QLabel("")
        self.code.setAlignment(Qt.AlignCenter)
        self.code.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.code.setStyleSheet(f"font-size:34px;font-weight:700;letter-spacing:6px;padding:18px;border-radius:18px;"
                                f"background:{theme.SURFACE_2};border:1px solid {BORDER};")
        v.addWidget(self.code)
        self.state = label("", "muted", True)
        v.addWidget(self.state)
        v.addWidget(label("Flux server", "muted"))
        self.server = QtWidgets.QLineEdit(settings.remote_server)
        v.addWidget(self.server)
        row = QtWidgets.QHBoxLayout()
        self.off = QtWidgets.QPushButton("Turn off phone access")
        self.off.clicked.connect(self._turn_off)
        self.get = QtWidgets.QPushButton("Get a code")
        self.get.setObjectName("primary")
        self.get.clicked.connect(self._get_code)
        row.addWidget(self.off)
        row.addStretch(1)
        row.addWidget(self.get)
        v.addLayout(row)
        self.changed.connect(self.show_state)
        self.show_state(remote.status, remote.info)

    def show_state(self, status: str, info: str) -> None:
        self.code.setVisible(status == "waiting")
        self.code.setText(f"{info[:4]} {info[4:]}" if status == "waiting" else "")
        self.state.setText(info if status == "error" else self.TEXT.get(status, ""))
        linked = self.remote.linked
        self.off.setVisible(linked)
        self.server.setEnabled(not linked and status not in ("connecting", "waiting"))
        self.get.setEnabled(status != "connecting")
        self.get.setText("New code" if status == "waiting" else "Link another phone" if linked else "Get a code")
        self.adjustSize()

    def _get_code(self) -> None:
        if not self.remote.linked:
            address = self.server.text().strip().rstrip("/")
            try:
                socket_url(address)
            except RemoteError as e:
                self.show_state("error", str(e))
                return
            self.s.remote_server = self.remote.server = address
            self.s.save()
        self.remote.request_code()

    def _turn_off(self) -> None:
        self.remote.unlink()

    def done(self, r: int) -> None:
        self.remote.cancel_code()           # closing the window: the code on it stops working
        super().done(r)


class Hero(QtWidgets.QWidget):
    """'Meet Friday': a dark stage, the cloud in the middle, little app windows drifting around it."""
    WINDOWS = [  # centre x, centre y (fractions), width, height, kind
        (0.20, 0.54, 96, 118, "phone"), (0.10, 0.80, 128, 80, "notes"), (0.30, 0.86, 176, 100, "photo"),
        (0.83, 0.54, 138, 96, "sheet"), (0.72, 0.88, 236, 112, "editor"), (0.74, 0.30, 100, 66, "cards"),
    ]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(330)
        self.state = "idle"
        self.t = 0.0
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)

    def set_state(self, state: str) -> None:
        self.state = state
        self.update()

    def showEvent(self, e) -> None:
        self.timer.start()
        super().showEvent(e)

    def hideEvent(self, e) -> None:
        self.timer.stop()
        super().hideEvent(e)

    def _tick(self) -> None:
        self.t += 0.04
        self.update()

    def _window(self, p: QtGui.QPainter, r: QtCore.QRectF, kind: str, i: int) -> None:
        p.setPen(QtGui.QPen(theme.qcolor("#2a3247"), 1))
        p.setBrush(theme.qcolor("#0d1220", 0.96))
        p.drawRoundedRect(r, 9, 9)
        for k, col in enumerate(("#ff5f57", "#febc2e", "#28c840")):
            p.setPen(Qt.NoPen)
            p.setBrush(theme.qcolor(col, 0.9))
            p.drawEllipse(QtCore.QPointF(r.left() + 9 + k * 9, r.top() + 8), 2.4, 2.4)
        inner = r.adjusted(8, 18, -8, -8)
        p.setPen(Qt.NoPen)
        if kind == "phone":
            for j in range(3):
                p.setBrush(theme.qcolor(("#2457f0", "#34d399", "#fbbf24")[j], 0.85))
                p.drawRoundedRect(QtCore.QRectF(inner.left(), inner.top() + j * 28, inner.width(), 22), 5, 5)
        elif kind == "notes":
            for j in range(4):
                p.setBrush(theme.qcolor("#fbbf24" if j == 0 else "#39425c", 0.9))
                p.drawRoundedRect(QtCore.QRectF(inner.left(), inner.top() + j * 12, inner.width() * (0.9 - 0.15 * j), 5), 2.5, 2.5)
        elif kind == "sheet":
            p.setBrush(theme.qcolor("#16a34a", 0.85))
            p.drawRect(QtCore.QRectF(inner.left(), inner.top(), inner.width(), 12))
            p.setPen(QtGui.QPen(theme.qcolor("#2a3247"), 1))
            for j in range(1, 4):
                p.drawLine(QtCore.QPointF(inner.left(), inner.top() + 12 + j * 14), QtCore.QPointF(inner.right(), inner.top() + 12 + j * 14))
            for j in range(1, 4):
                p.drawLine(QtCore.QPointF(inner.left() + j * inner.width() / 4, inner.top() + 12), QtCore.QPointF(inner.left() + j * inner.width() / 4, inner.bottom()))
        elif kind == "cards":
            for j in range(2):
                p.setBrush(theme.qcolor(("#2457f0", "#7c3aed")[j], 0.8))
                p.drawRoundedRect(QtCore.QRectF(inner.left() + j * inner.width() / 2, inner.top(), inner.width() / 2 - 4, inner.height()), 4, 4)
        elif kind == "photo":
            g = QtGui.QLinearGradient(inner.topLeft(), inner.bottomRight())
            g.setColorAt(0, theme.qcolor("#1e3a8a"))
            g.setColorAt(1, theme.qcolor("#0ea5e9"))
            p.setBrush(g)
            p.drawRoundedRect(QtCore.QRectF(inner.left(), inner.top(), inner.width(), inner.height() * 0.62), 5, 5)
            p.setBrush(theme.qcolor("#39425c", 0.9))
            p.drawRoundedRect(QtCore.QRectF(inner.left(), inner.bottom() - 10, inner.width() * 0.7, 6), 3, 3)
        elif kind == "editor":
            g = QtGui.QLinearGradient(inner.topLeft(), inner.bottomLeft())
            g.setColorAt(0, theme.qcolor("#0f2a52"))
            g.setColorAt(1, theme.qcolor("#102040"))
            p.setBrush(g)
            p.drawRoundedRect(QtCore.QRectF(inner.left(), inner.top(), inner.width(), inner.height() * 0.5), 5, 5)
            for j, col in enumerate(("#16a34a", "#2457f0", "#16a34a")):
                p.setBrush(theme.qcolor(col, 0.75))
                p.drawRoundedRect(QtCore.QRectF(inner.left() + j * 9, inner.top() + inner.height() * 0.56 + j * 9, inner.width() * (0.92 - j * 0.12), 6), 3, 3)

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        bg = QtGui.QRadialGradient(QtCore.QPointF(w / 2, h * 0.62), max(w, h) * 0.75)
        bg.setColorAt(0, theme.qcolor("#0b1740"))
        bg.setColorAt(0.55, theme.qcolor("#060a18"))
        bg.setColorAt(1, theme.qcolor(theme.HERO_BG))
        p.setBrush(bg)
        p.drawRoundedRect(QtCore.QRectF(0, 0, w, h), 22, 22)
        p.setPen(theme.qcolor("#ffffff"))
        f = QtGui.QFont(self.font())
        f.setPointSizeF(21)
        f.setWeight(QtGui.QFont.DemiBold)
        p.setFont(f)
        p.drawText(QtCore.QRectF(0, 18, w, 38), Qt.AlignHCenter | Qt.AlignVCenter, "Meet Friday")
        f.setPointSizeF(10.5)
        f.setWeight(QtGui.QFont.Normal)
        p.setFont(f)
        p.setPen(theme.qcolor("#9aa6c4"))
        p.drawText(QtCore.QRectF(0, 56, w, 22), Qt.AlignHCenter | Qt.AlignVCenter, "Use your computer at the speed of thought.")
        for i, (fx, fy, ww, wh, kind) in enumerate(self.WINDOWS):
            cx = w * fx + 3 * math.cos(self.t * 0.7 + i * 1.7)
            cy = 70 + (h - 78) * (fy - 0.18) / 0.82 * 1.0 + 4 * math.sin(self.t * 0.9 + i * 2.1)
            if cx - ww / 2 < 6 or cx + ww / 2 > w - 6:
                continue                                   # narrow window: skip what would not fit
            self._window(p, QtCore.QRectF(cx - ww / 2, cy - wh / 2, ww, wh), kind, i)
        theme.paint_cloud(p, w / 2, h * 0.60, min(58.0, h * 0.19), self.t, self.state)


class Dock(QtWidgets.QWidget):
    """Floating Friday button, always on top, never takes focus, invisible to screenshots. Click = command bar."""
    clicked = Signal()
    moved = Signal(int, int)
    menu_requested = Signal(QtCore.QPoint)

    def __init__(self) -> None:
        super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self.setFixedSize(78, 78)
        self.state = "idle"
        self.t = 0.0
        self.hover = False
        self._press: QtCore.QPoint | None = None
        self._drag = False
        self._excluded = False
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.tip = QtWidgets.QLabel("Open Friday", None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                                    | Qt.WindowDoesNotAcceptFocus)
        self.tip.setAttribute(Qt.WA_ShowWithoutActivating)
        self.tip.setAttribute(Qt.WA_TranslucentBackground)
        self.tip.setStyleSheet("background:#0b0d14;color:white;border-radius:16px;padding:8px 16px;font-size:14px;font-weight:600;")

    def set_state(self, state: str) -> None:
        self.state = state
        if state in ("idle", "done", "error") and not self.hover:
            self.timer.stop()
        elif self.isVisible():
            self.timer.start()
        self.update()

    def place_default(self, pos: list | None = None) -> None:
        geo = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        if pos and len(pos) == 2 and geo.adjusted(-40, -40, 40, 40).contains(int(pos[0]), int(pos[1])):
            self.move(int(pos[0]), int(pos[1]))
        else:
            self.move(geo.right() - self.width() - 24, geo.bottom() - self.height() - 24)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._excluded:
            self._excluded = winutil.exclude_from_capture(int(self.winId()))
            winutil.exclude_from_capture(int(self.tip.winId()))
        if self.state not in ("idle", "done", "error"):
            self.timer.start()

    def hideEvent(self, e) -> None:
        self.timer.stop()
        self.tip.hide()
        super().hideEvent(e)

    def _tick(self) -> None:
        self.t += 0.033
        self.update()

    def enterEvent(self, e) -> None:
        self.hover = True
        self.timer.start()
        self.tip.adjustSize()
        self.tip.move(self.x() - self.tip.width() - 8, self.y() + (self.height() - self.tip.height()) // 2)
        self.tip.show()
        self.update()

    def leaveEvent(self, e) -> None:
        self.hover = False
        self.tip.hide()
        if self.state in ("idle", "done", "error"):
            self.timer.stop()
        self.update()

    def paintEvent(self, e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        box = QtCore.QRectF(self.rect()).adjusted(9, 7, -9, -11)
        theme.paint_shadow(p, box, 20, spread=8, alpha=80, dy=3)
        g = QtGui.QLinearGradient(0, box.top(), 0, box.bottom())
        g.setColorAt(0, QtGui.QColor("#ffffff"))
        g.setColorAt(1, QtGui.QColor("#e4eaf8"))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawRoundedRect(box, 20, 20)
        scale = 1.06 if self.hover else 1.0
        theme.paint_cloud(p, box.center().x(), box.center().y(), 19 * scale, self.t, self.state, glow=False)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            self._press = e.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self._drag = False
        elif e.button() == Qt.RightButton:
            self.menu_requested.emit(e.globalPosition().toPoint())

    def mouseMoveEvent(self, e) -> None:
        if self._press is not None and e.buttons() & Qt.LeftButton:
            target = e.globalPosition().toPoint() - self._press
            if self._drag or (target - self.frameGeometry().topLeft()).manhattanLength() > 6:
                self._drag = True
                self.tip.hide()
                self.move(target)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._press is not None:
            self._press = None
            if self._drag:
                self.moved.emit(self.x(), self.y())
            else:
                self.clicked.emit()


class MainWindow(QtWidgets.QMainWindow):
    """Home: start a task, see recent activity, open settings."""
    KINDS = {"task": ("▶", ACCENT), "said": ("💬", MUTED), "done": ("✓", GREEN), "stopped": ("■", RED),
             "you": ("🗣", ACCENT_2), "info": ("•", MUTED)}

    def __init__(self, agent: Agent, bridge: Bridge, pill: StatusPill, composer: Composer, overlay: PointerOverlay,
                 wake: WakeListener | None = None, hub: MicHub | None = None, dock: "Dock | None" = None,
                 link: "FluxLink | None" = None, flux: "FridayBridge | None" = None,
                 remote: "RemoteLink | None" = None) -> None:
        super().__init__()
        self.agent, self.bridge, self.pill, self.composer, self.overlay = agent, bridge, pill, composer, overlay
        self.wake, self.hub, self.dock = wake, hub, dock
        self.link, self.flux, self.remote = link, flux, remote
        self.phone_dialog: PhoneDialog | None = None
        self.setWindowTitle("Friday")
        self.setWindowIcon(app_icon())
        self.resize(780, 680)
        self.last_hwnd: int | None = None
        self.caption_buf = ""
        self._feed_rows = 0

        root = QtWidgets.QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        v = QtWidgets.QVBoxLayout(root)
        v.setContentsMargins(32, 26, 32, 22)
        v.setSpacing(18)

        head = QtWidgets.QHBoxLayout()
        head.setSpacing(10)
        logo = QtWidgets.QLabel()
        logo.setPixmap(icon_pixmap(56).scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        head.addWidget(logo)
        head.addWidget(label("Friday", "h2"))
        self.chip = QtWidgets.QLabel(self.idle_text())
        self.chip.setStyleSheet(f"background:{theme.SURFACE_2};border:1px solid {BORDER};border-radius:13px;"
                                f"padding:5px 14px;color:{MUTED};")
        phone = QtWidgets.QPushButton("Phone")
        phone.setToolTip("Use Friday from your phone")
        phone.clicked.connect(self.open_phone)
        gear = QtWidgets.QPushButton("Settings")
        gear.clicked.connect(self.open_settings)
        head.addStretch(1)
        head.addWidget(self.chip)
        head.addWidget(phone)
        head.addWidget(gear)
        v.addLayout(head)

        self.hero = Hero()
        self.orb = self.hero                      # the cloud on the stage shows Friday's state
        v.addWidget(self.hero)

        hero = QtWidgets.QFrame()
        hero.setObjectName("askbar")
        hero.setStyleSheet(f"QFrame#askbar {{ background:{theme.SURFACE}; border:1px solid {BORDER}; border-radius:26px; }}")
        hv = QtWidgets.QVBoxLayout(hero)
        hv.setContentsMargins(14, 10, 12, 10)
        hv.setSpacing(8)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.task = QtWidgets.QLineEdit()
        self.task.setPlaceholderText("Ask Friday to do something…  (or just say \u201cFriday\u201d)")
        self.task.setStyleSheet("font-size:15px;padding:10px 12px;background:transparent;border:none;")
        self.task.returnPressed.connect(self.run_task)
        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.setObjectName("primary")
        self.run_btn.setStyleSheet("padding:8px 24px;border-radius:16px;")
        self.run_btn.clicked.connect(self.run_task)
        self.mic = QtWidgets.QPushButton("🎤  Voice")
        self.mic.setCheckable(True)
        self.mic.setStyleSheet("padding:8px 16px;border-radius:16px;")
        self.mic.clicked.connect(self.toggle_voice)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setStyleSheet("padding:8px 18px;border-radius:16px;")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.setEnabled(False)
        for w, st in ((self.task, 1), (self.run_btn, 0), (self.mic, 0), (self.stop_btn, 0)):
            row.addWidget(w, st)
        hv.addLayout(row)
        chips = QtWidgets.QHBoxLayout()
        for ex in ("Open Notepad and type hello", "Open the Calculator", "Calculator open pannu"):
            b = QtWidgets.QPushButton(ex)
            b.setStyleSheet(f"QPushButton{{background:transparent;border:1px solid {BORDER};border-radius:11px;"
                            f"padding:3px 12px;color:{MUTED};font-size:12px;}}QPushButton:hover{{color:white;border-color:{ACCENT};}}")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, t=ex: self.task.setText(t))
            chips.addWidget(b)
        chips.addStretch(1)
        hv.addLayout(chips)
        v.addWidget(hero)

        v.addWidget(label("Recent activity", "h2"))
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.viewport().setStyleSheet("background: transparent;")
        self.feed_host = QtWidgets.QWidget()
        self.feed_host.setStyleSheet("background: transparent;")
        self.feed = QtWidgets.QVBoxLayout(self.feed_host)
        self.feed.setContentsMargins(0, 0, 6, 0)
        self.feed.setSpacing(6)
        self.empty = label("Nothing yet. Type a task above, or press Ctrl+Alt+Space from any app.", "muted", True)
        self.feed.addWidget(self.empty)
        self.feed.addStretch(1)
        self.scroll.setWidget(self.feed_host)
        v.addWidget(self.scroll, 1)

        tips = QtWidgets.QHBoxLayout()
        for k, t in (("Esc Esc", "stop"), ("Move mouse", "interrupt"), ("Ctrl+Alt+Space", "command bar")):
            tips.addWidget(self._kbd(k, t))
        tips.addStretch(1)
        self.build_label = label(config.build_stamp(), "muted")
        self.build_label.setToolTip("If this time is older than your last update, close Friday (tray > Quit) and run it again.")
        tips.addWidget(self.build_label)
        v.addLayout(tips)

        m = self.menuBar().addMenu("&Friday")
        m.addAction("Command bar", self.composer.present)
        m.addAction("Settings…", self.open_settings)
        m.addAction("Use Friday from your phone…", self.open_phone)
        m.addAction("Open task logs folder", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(config.log_dir()))))
        m.addSeparator()
        m.addAction("Quit Friday", self.shutdown)

        self.tray = QtWidgets.QSystemTrayIcon(app_icon(), self)
        tm = QtWidgets.QMenu()
        tm.addAction("Command bar", self.composer.present)
        tm.addAction("Show Friday", self.bring_back)
        tm.addAction("Use Friday from your phone…", self.open_phone)
        tm.addAction("Pause / Resume", self.toggle_pause)
        tm.addAction("Stop task", self.stop)
        tm.addSeparator()
        tm.addAction("Quit Friday", self.shutdown)
        self.tray.setContextMenu(tm)
        self.tray.setToolTip("Friday")
        self.tray.activated.connect(lambda r: self.composer.present() if r == QtWidgets.QSystemTrayIcon.Trigger else None)
        self.tray.show()

        b = bridge
        b.phase.connect(self.on_phase)
        b.caption.connect(self.on_caption)
        b.heard.connect(lambda t: self.add_log("you", t))
        b.approval.connect(self.pill.ask_approval)
        b.approval_closed.connect(self.pill.close_approval)
        b.running.connect(self.on_running)
        b.pointer.connect(self.overlay.on_pointer)
        b.draw.connect(self.overlay.on_draw)
        b.step.connect(self.pill.add_step)
        b.paused.connect(self.on_paused)
        self.pill.stop_clicked.connect(self.stop)
        self.pill.pause_clicked.connect(self.toggle_pause)
        self.pill.decided.connect(self.agent.resolve_approval)
        self.composer.submitted.connect(self.submit_from_bar)
        self.composer.voice.connect(lambda: self.toggle_voice(True))
        b.wake.connect(self.on_wake)
        b.wake_error.connect(lambda m: self.add_log("info", m))

        if self.link is not None and self.flux is not None:
            self._wire_flux()
        if self.dock is not None:
            self.dock.clicked.connect(self.composer.present)
            self.dock.moved.connect(self._save_dock_pos)
            self.dock.menu_requested.connect(self._dock_menu)
        self.poll = QtCore.QTimer(self)
        self.poll.timeout.connect(self._track_foreground)
        self.poll.start(300)

    # -- Flux web app bridge ---------------------------------------------------------------
    def _wire_flux(self) -> None:
        ln, fx, b = self.link, self.flux, self.bridge
        ln.sig_task.connect(lambda t: self.run_text(t))
        ln.sig_stop.connect(self.stop)
        ln.sig_pause.connect(lambda: self.agent.pause())
        ln.sig_resume.connect(lambda: self.agent.resume())
        ln.sig_voice.connect(self.toggle_voice)
        ln.sig_approve.connect(lambda allow: self.agent.resolve_approval(allow))
        ln.sig_pair.connect(self._ask_pair)
        b.phase.connect(lambda k, t: fx.publish({"type": "phase", "kind": k, "text": t}))
        b.caption.connect(lambda t: fx.publish({"type": "caption", "text": t}))
        b.heard.connect(lambda t: fx.publish({"type": "heard", "text": t}))
        b.step.connect(lambda t, s: fx.publish({"type": "step", "text": t, "state": s}))
        b.approval.connect(lambda t, ms: fx.publish({"type": "approval", "id": fx.next_approval_id(), "text": t, "ms": ms}))
        b.approval_closed.connect(lambda: fx.publish({"type": "approval_closed"}))
        b.paused.connect(lambda p: fx.publish({"type": "paused", "value": bool(p)}))

        def running(r: bool) -> None:
            fx.publish({"type": "running", "value": bool(r)})
            fx.publish({"type": "voice", "value": bool(r and self.agent.voice)})
        b.running.connect(running)

    def _ask_pair(self, origin: str, fut) -> None:
        """A browser page wants to control Friday. Only the person at the PC can allow it."""
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Friday", "Let this web page control Friday?")
        box.setInformativeText(
            f"{origin}\n\nIt will be able to give Friday tasks, which operate this PC (mouse, keyboard, screen). "
            "Risky steps will still ask you first. Only allow your own Flux app.")
        box.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        box.setDefaultButton(QtWidgets.QMessageBox.No)
        box.button(QtWidgets.QMessageBox.Yes).setText("Allow")
        box.button(QtWidgets.QMessageBox.No).setText("Don't allow")
        box.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        # Friday often starts in the background, so Windows will not hand the dialog focus by itself. Show it on
        # top and flash its taskbar button so the person at the PC actually sees it before the 60 s pairing timeout.
        box.show()
        box.raise_()
        box.activateWindow()
        QtWidgets.QApplication.alert(box, 0)
        ok = box.exec() == QtWidgets.QMessageBox.Yes
        if not fut.done():
            fut.set_result(ok)
        self.add_log("info", f"{origin} was {'allowed' if ok else 'refused'} as a Friday controller")

    def _save_dock_pos(self, x: int, y: int) -> None:
        self.agent.settings.dock_pos = [x, y]
        try:
            self.agent.settings.save()
        except Exception:
            pass

    def _dock_menu(self, pos: QtCore.QPoint) -> None:
        m = QtWidgets.QMenu()
        m.addAction("Command bar", self.composer.present)
        m.addAction("Show Friday", self.bring_back)
        m.addAction("Pause / Resume", self.toggle_pause)
        m.addAction("Stop task", self.stop)
        m.addSeparator()
        m.addAction("Hide this button", lambda: (self.dock.hide(), setattr(self.agent.settings, "show_dock", False),
                                                  self.agent.settings.save()))
        m.addAction("Quit Friday", self.shutdown)
        m.exec(pos)

    def _kbd(self, key: str, text: str) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 14, 0)
        h.setSpacing(6)
        k = QtWidgets.QLabel(key)
        k.setStyleSheet(f"background:{theme.SURFACE_2};border:1px solid {BORDER};border-radius:6px;padding:2px 8px;font-size:11px;")
        h.addWidget(k)
        h.addWidget(label(text, "muted"))
        return w

    # -- wake word -------------------------------------------------------------------------
    def idle_text(self) -> str:
        return "Say \u201cFriday\u201d" if self.agent.settings.wake_word and self.wake is not None else "Ready"

    def apply_settings(self) -> None:
        s = self.agent.settings
        self.agent.executor.strict_clicks = s.strict_clicks
        autostart.ensure(s.start_with_windows)
        if self.dock is not None:
            if s.show_dock and not self.dock.isVisible():
                self.dock.place_default(s.dock_pos)
                self.dock.show()
            elif not s.show_dock:
                self.dock.hide()
        if self.wake is not None:
            if s.wake_word:
                self.wake.start()
                if self.hub is not None:
                    try:
                        self.hub.start()   # always-on mic: only a 4 s in-memory buffer until a session attaches
                    except Exception as e:
                        self.add_log("info", f"Microphone unavailable: {e}")
            else:
                self.wake.stop()
                if self.hub is not None and not self.agent.running:
                    self.hub.stop()
        if not self.agent.running:
            self._set_chip(self.idle_text(), "idle")

    def on_wake(self, cmd: str) -> None:
        """Voice commands heard locally: wake | stop | pause | resume | shutdown."""
        if cmd == "wake":
            if self.agent.running and self.agent.voice:
                return
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_OK)
            except Exception:
                pass
            self.add_log("info", "Heard \u201cFriday\u201d")
            self.agent.start_voice()
        elif cmd == "stop":
            self.add_log("info", "Cancelled by voice")
            self.agent.cancel_task()
            self.pill.set_status("Stopped", "Okay. I'm still listening.", keep=3000, state="listening")
        elif cmd == "pause":
            self.agent.pause()
        elif cmd == "resume":
            self.agent.resume()
        elif cmd == "shutdown":
            self.add_log("info", "Shutting down")
            self.pill.set_status("Goodbye", "Shutting down. Say \u201cFriday\u201d after you start me again.", state="done")
            QtCore.QTimer.singleShot(900, self.shutdown)

    def shutdown(self) -> None:
        """Turn Friday completely off: end the session, stop listening, close the microphone, quit."""
        self._quitting = True
        try:
            self.agent.stop()
        finally:
            if self.wake is not None:
                self.wake.stop()
            if self.hub is not None:
                self.hub.stop()
            self.overlay.stop()
            if self.remote is not None:
                self.remote.stop()
            if self.flux is not None:
                self.flux.stop()
            if self.dock is not None:
                self.dock.hide()
            self.tray.hide()
            QtWidgets.QApplication.quit()

    # -- helpers ---------------------------------------------------------------------------
    def _track_foreground(self) -> None:
        fg = winutil.foreground()
        if fg and fg.pid != winutil.OWN_PID and fg.title:
            self.last_hwnd = fg.hwnd

    def add_log(self, kind: str, text: str) -> None:
        icon, color = self.KINDS.get(kind, self.KINDS["info"])
        self.empty.hide()
        f = card()
        f.setStyleSheet(f"QFrame#card{{background:{theme.SURFACE};border:1px solid {BORDER};border-radius:12px;}}")
        h = QtWidgets.QHBoxLayout(f)
        h.setContentsMargins(14, 9, 14, 9)
        i = QtWidgets.QLabel(icon)
        i.setStyleSheet(f"color:{color};font-size:14px;")
        i.setFixedWidth(22)
        t = label(text, wrap=True)
        ts = label(time.strftime("%H:%M"), "muted")
        h.addWidget(i)
        h.addWidget(t, 1)
        h.addWidget(ts)
        self.feed.insertWidget(0, f)
        f.feed_text = text
        self._feed_rows += 1
        if self._feed_rows > 100:
            old = self.feed.itemAt(self.feed.count() - 2).widget()
            if old:
                old.deleteLater()
                self._feed_rows -= 1

    def feed_text(self) -> str:
        out = []
        for i in range(self.feed.count()):
            w = self.feed.itemAt(i).widget()
            if w is not None and hasattr(w, "feed_text"):
                out.append(w.feed_text)
        return "\n".join(out)

    @QtCore.Slot()
    def bring_back(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def open_phone(self) -> None:
        if self.remote is None:
            QtWidgets.QMessageBox.information(self, "Friday", "Turn on \u201cLet the Flux web app give Friday tasks\u201d in "
                                              "Settings > Safety & privacy, then restart Friday.")
            return
        if self.phone_dialog is None:
            self.phone_dialog = PhoneDialog(self.remote, self.agent.settings, self)
            self.remote.on_change = lambda status, info: self.phone_dialog.changed.emit(status, info)
        self.phone_dialog.show_state(self.remote.status, self.remote.info)
        self.phone_dialog.show()
        self.phone_dialog.raise_()
        self.phone_dialog.activateWindow()

    def open_settings(self) -> None:
        self.agent.stop()
        SettingsDialog(self.agent.settings, self.bridge, self).exec()
        self.apply_settings()

    # -- actions ---------------------------------------------------------------------------
    def _hand_back_focus(self) -> None:
        self.showMinimized()
        if self.last_hwnd:
            winutil.activate(self.last_hwnd)

    def submit_from_bar(self, text: str) -> None:
        self.task.setText(text)
        self.run_task(from_bar=True)

    def run_task(self, from_bar: bool = False) -> None:
        text = self.task.text().strip()
        if not text:
            return
        self.task.clear()
        self.run_text(text, from_bar)

    def run_text(self, text: str, from_bar: bool = False) -> None:
        if self.agent.running and not self.agent.voice:
            self.agent.steer(text)
            self.add_log("you", "Steer: " + text)
            return
        remember(text)
        self.add_log("task", text)
        self.caption_buf = ""
        if not from_bar:
            self._hand_back_focus()
        elif self.last_hwnd:
            winutil.activate(self.last_hwnd)
        QtCore.QTimer.singleShot(350, lambda: self.agent.start(text))

    def toggle_voice(self, on: bool) -> None:
        if on:
            self.add_log("info", "Voice session starting")
            self.caption_buf = ""
            self._hand_back_focus()
            QtCore.QTimer.singleShot(350, self.agent.start_voice)
        else:
            self.stop()

    def stop(self) -> None:
        threading.Thread(target=self.agent.stop, daemon=True).start()

    def toggle_pause(self) -> None:
        if self.agent.executor.paused:
            self.agent.resume()
        else:
            self.agent.pause()

    def on_paused(self, paused: bool) -> None:
        self.pill.set_paused(paused)
        if paused:
            self._set_chip("Paused", "idle")
        else:
            self._set_chip("Working…", "acting")
            self.pill.set_status("Resuming…", "", state="acting")

    # -- agent events ----------------------------------------------------------------------
    def on_running(self, running: bool) -> None:
        self.stop_btn.setEnabled(running)
        self.mic.setChecked(running and self.agent.voice)
        if not running:
            self.overlay.stop()

    def on_caption(self, text: str) -> None:
        self.caption_buf = (self.caption_buf + text)[-240:]
        self.pill.set_status(self.pill.status.text(), self.caption_buf.strip())

    def _set_chip(self, text: str, state: str) -> None:
        self.chip.setText(text)
        self.orb.set_state(state)
        if self.dock is not None:
            self.dock.set_state(state)

    def on_phase(self, kind: str, text: str) -> None:
        cap = self.caption_buf.strip()
        if kind == "connecting":
            if not text:
                self.pill.clear_steps()
            msg = text or "Connecting…"
            self._set_chip(msg, "connecting")
            self.pill.set_status(msg, cap, state="connecting")
        elif kind == "thinking":
            self._set_chip("Thinking…", "thinking")
            self.pill.set_status("Thinking…", cap, state="thinking")
        elif kind == "listening":
            self._set_chip("Listening…", "listening")
            self.pill.set_status("Listening…", cap, state="listening")
        elif kind == "acting":
            msg = text or "Working…"
            self._set_chip(msg, "acting")
            self.pill.set_status(msg, cap, state="acting")
        elif kind == "said":
            self.caption_buf = text
            self.pill.set_status(self.pill.status.text(), text)
            self.add_log("said", text)
        elif kind == "finished":
            self._set_chip("Done · listening" if self.agent.running else "Done", "done")
            self.add_log("done", text)
            self.pill.set_status("Done", text, keep=6000, state="done")
            self.caption_buf = ""
        elif kind == "failed":
            self._set_chip("Stopped", "error")
            self.add_log("stopped", text)
            self.pill.set_status("Stopped", text, keep=9000, state="error")
            self.caption_buf = ""
        elif kind == "idle":
            self._set_chip(self.idle_text(), "idle")
            self.pill.fade_out()
            self.add_log("stopped", "Stopped by you")

    def closeEvent(self, e: QtGui.QCloseEvent) -> None:
        # Closing the window must not turn Friday off: it keeps listening from the tray.
        # Only "Friday shutdown" or Quit in the tray menu does that.
        if self.agent.settings.wake_word and self.tray.isVisible() and not getattr(self, "_quitting", False):
            e.ignore()
            self.hide()
            return
        e.accept()
        self.shutdown()


def install_hotkeys(agent: Agent, composer: Composer) -> object | None:
    """Esc twice stops the agent from anywhere; Ctrl+Alt+Space opens the command bar."""
    try:
        from pynput import keyboard
    except Exception:
        return None
    last = {"t": 0.0}

    def on_press(key):
        if key == keyboard.Key.esc and agent.running and not agent.executor.pressing_escape:
            now = time.monotonic()
            if now - last["t"] < 0.6:
                last["t"] = 0.0
                threading.Thread(target=agent.stop, daemon=True).start()
            else:
                last["t"] = now

    kl = keyboard.Listener(on_press=on_press)
    kl.daemon = True
    kl.start()
    hk = keyboard.GlobalHotKeys({"<ctrl>+<alt>+<space>": lambda: QtCore.QMetaObject.invokeMethod(
        composer, "toggle", Qt.QueuedConnection)})
    hk.daemon = True
    hk.start()
    return kl, hk


def _quiet_qt_geometry_noise() -> None:
    """Qt prints a harmless 'Unable to set geometry' line when Windows clamps a window to its minimum size.
    Drop just that line so real errors in the terminal stay visible."""
    def handler(mode, ctx, msg):
        if "Unable to set geometry" in msg:
            return
        sys.stderr.write(msg + "\n")
    QtCore.qInstallMessageHandler(handler)


def run(background: bool = False) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName("Friday")
    app.setQuitOnLastWindowClosed(False)
    if not winutil.single_instance():
        if background:                                 # started by a link or at sign-in: already running is fine
            return 0
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "Friday", "Friday is already running.")
        box.setInformativeText(
            "It may be an OLDER copy started before an update: then you would keep testing the old version.\n\n"
            "Close that copy and start this one now? (Only Friday's own program is closed.)")
        box.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        box.setDefaultButton(QtWidgets.QMessageBox.Yes)
        if box.exec() != QtWidgets.QMessageBox.Yes:
            return 0
        winutil.stop_pids(winutil.other_friday_pids())
        for _ in range(40):                            # wait for Windows to release the old copy's lock
            if winutil.single_instance():
                break
            time.sleep(0.25)
        else:
            QtWidgets.QMessageBox.warning(None, "Friday", "The old copy is still running. Close it from the tray icon "
                                          "(Quit Friday) and start Friday again.")
            return 0
    theme.apply_app_style(app)
    _quiet_qt_geometry_noise()
    config.migrate_legacy()
    settings = config.Settings.load()
    autostart.ensure(settings.start_with_windows)
    bridge = Bridge()
    hub = MicHub()
    agent = Agent(settings, mic_hub=hub)
    agent.on_phase = lambda k, t: bridge.phase.emit(k, t)
    agent.on_caption = lambda t: bridge.caption.emit(t)
    agent.on_heard = lambda t: bridge.heard.emit(t)
    agent.on_request_approval = lambda t, ms: bridge.approval.emit(t, ms)
    agent.on_approval_closed = lambda: bridge.approval_closed.emit()
    agent.on_running = lambda r: bridge.running.emit(r)
    agent.on_pointer = lambda x, y, k: bridge.pointer.emit(x, y, k) if settings.pointer_glow else None
    agent.on_draw = lambda k, pts, t, r: bridge.draw.emit(k, pts, t, r)
    agent.on_step = lambda t, st: bridge.step.emit(t, st)
    agent.on_paused = lambda p: bridge.paused.emit(p)
    pill, composer, overlay = StatusPill(), Composer(), PointerOverlay()
    dock = Dock()
    link, flux = FluxLink(), None
    if settings.bridge:
        flux = FridayBridge(link, TokenStore(config.data_dir() / "bridge.json"), config.build_stamp(), link.ask_pair,
                            port=settings.bridge_port, origins=list(settings.bridge_origins))
        if not flux.start():
            print(f"Flux bridge could not start on port {settings.bridge_port}: {flux.error}", file=sys.stderr)
            flux = None
    remote = None
    if flux is not None:
        remote = RemoteLink(flux, settings.remote_server)
        remote.start()                                 # only if this PC was linked to a phone before
    listener = WakeListener(on_command=lambda c: bridge.wake.emit(c), on_error=lambda m: bridge.wake_error.emit(m))
    win = MainWindow(agent, bridge, pill, composer, overlay, listener, hub, dock, link, flux, remote)
    if settings.show_dock:
        dock.place_default(settings.dock_pos)
        dock.show()
    keep = install_hotkeys(agent, composer)
    if not background or not settings.onboarded:       # background start: just the dock, no window in your face
        win.show()
    win.apply_settings()
    if not settings.onboarded:
        QtCore.QTimer.singleShot(250, lambda: Onboarding(settings, win).exec())
    code = app.exec()
    listener.stop()
    hub.stop()
    agent.stop()
    return code
