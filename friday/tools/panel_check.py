"""Real check: a button of ANOTHER app sits under Friday's status panel. Can the agent still click it?
Uses the real panel, real capture, real mouse (about 3 seconds). No model, no network."""
import asyncio, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import winutil
winutil.set_dpi_aware()
TARGET = r'''
import sys
from PySide6 import QtWidgets, QtCore
a = QtWidgets.QApplication([])
b = QtWidgets.QPushButton("Search box"); b.setWindowTitle("panel-check-target")
b.clicked.connect(lambda: (print("CLICKED", flush=True), a.quit()))
g = a.primaryScreen().availableGeometry(); b.setGeometry(g.center().x() - 400, g.top() + 30, 800, 300); b.show()
QtCore.QTimer.singleShot(12000, a.quit); a.exec()
'''
from PySide6 import QtCore, QtWidgets
from friday import screen, ui
from friday.executor import Executor
from friday.inputs import InputDriver
app = QtWidgets.QApplication([])
child = subprocess.Popen([sys.executable, "-c", TARGET], stdout=subprocess.PIPE, text=True)
pill = ui.StatusPill()
stopped = []
pill.stop_clicked.connect(lambda: stopped.append(1))
res = {}
def agent():
    time.sleep(2.5)
    r = pill.frameGeometry(); dpr = pill.devicePixelRatioF()
    px, py = int((r.x() + r.width() / 2) * dpr), int((r.y() + 45) * dpr)
    res["panel covers the target"] = winutil.window_at(px, py).pid == winutil.OWN_PID
    ex = Executor(InputDriver()); ex.on_confirm = None
    f = screen.capture(); gx, gy = f.to_grid(px, py)
    out = asyncio.run(ex.run_batch(f"click {gx:.0f},{gy:.0f}", f))
    res["lines"] = out.lines
    time.sleep(0.5)
    res["panel solid again"] = winutil.window_at(px, py).pid == winutil.OWN_PID
    QtCore.QMetaObject.invokeMethod(app, "quit", QtCore.Qt.QueuedConnection)
QtCore.QTimer.singleShot(1500, lambda: pill.set_status("Working…", "checking"))
threading.Thread(target=agent, daemon=True).start()
app.exec()
try:
    got = child.communicate(timeout=2)[0]
except subprocess.TimeoutExpired:
    child.kill(); got = ""
res["other app received the click"] = "CLICKED" in got
res["Friday's Stop not pressed"] = not stopped
for k, v in res.items(): print(f"{k}: {v}")
