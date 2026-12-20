"""Plain fullscreen window used behind real apps during benchmarks, so screenshots show only the app under test."""
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
app = QtWidgets.QApplication([])
w = QtWidgets.QLabel("Friday benchmark backdrop")
w.setAlignment(Qt.AlignCenter)
w.setStyleSheet("background:#20242e;color:#667;font-size:28px")
w.setWindowFlags(Qt.FramelessWindowHint)
w.setGeometry(app.primaryScreen().geometry()); w.show(); w.activateWindow()
app.exec()
