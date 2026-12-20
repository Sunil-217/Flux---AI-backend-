"""Render the Friday windows to PNG files in preview/ (offscreen; no Gemini, no desktop capture)."""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6 import QtCore, QtGui, QtWidgets
from friday import config, theme
from friday.agent import Agent
from friday.executor import Executor
from friday.overlay import PointerOverlay
from friday.ui import Bridge, Composer, Dock, MainWindow, StatusPill, icon_pixmap
from tests.conftest import FakeInput

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preview")
app = QtWidgets.QApplication([])
theme.apply_app_style(app)
agent = Agent(config.Settings(log_level="off"), Executor(FakeInput()), api_key=lambda: "k")
bridge, pill, comp, ov, dock = Bridge(), StatusPill(), Composer(), PointerOverlay(), Dock()
win = MainWindow(agent, bridge, pill, comp, ov, None, None, dock)
win.resize(860, 760)
win.show()
for _ in range(25):
    app.processEvents()
win.grab().save(os.path.join(out, "home_skydive.png"))
bridge.phase.emit("listening", "")
for _ in range(25):
    app.processEvents()
win.grab().save(os.path.join(out, "home_listening.png"))
bridge.phase.emit("idle", "")
pill.show(); pill.set_status("Opening calculator", "Sure, opening it now.", state="acting")
pill.add_step("Open calculator", "ok"); pill.add_step("Type 25*4", "running")
for _ in range(15):
    app.processEvents()
pill.grab().save(os.path.join(out, "pill_skydive.png"))
# launcher + its tooltip on a blue backdrop like the Skydive launch image
canvas = QtGui.QPixmap(420, 240)
g = QtGui.QRadialGradient(QtCore.QPointF(210, 120), 260)
g.setColorAt(0, QtGui.QColor("#7fe3ff")); g.setColorAt(1, QtGui.QColor("#1857e0"))
p = QtGui.QPainter(canvas); p.fillRect(canvas.rect(), g)
dock.show(); dock.set_state("idle")
for _ in range(5): app.processEvents()
p.drawPixmap(300, 80, dock.grab())
tip = QtWidgets.QLabel("Open Friday"); tip.setStyleSheet(dock.tip.styleSheet()); tip.adjustSize()
p.drawPixmap(170, 105, tip.grab())
p.drawPixmap(40, 150, icon_pixmap(64))
p.end(); canvas.save(os.path.join(out, "launcher_skydive.png"))
comp.present()
for _ in range(10): app.processEvents()
comp.grab().save(os.path.join(out, "composer_skydive.png"))
print("saved")
