"""Fullscreen target app for accuracy benchmarks. Runs in its own process (the agent refuses to click its own windows).
Writes its state to a JSON file after every change, so a harness can check outcomes."""
import json, sys, os
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

STATE = sys.argv[1]
state = {"_pid": os.getpid(), "clicked": [], "name": "", "email": "", "subscribed": False, "country": "Select…", "item": "",
         "banner_closed": False, "submitted": False, "phone": "555-0100", "dark": False, "applied": False, "opened": "", "saved": False, "slider": 0, "volume_max": 100}

def save():
    json.dump(state, open(STATE, "w", encoding="utf-8"))

app = QtWidgets.QApplication([])
w = QtWidgets.QWidget()
w.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
w.setStyleSheet("QWidget{background:#f4f4f6;color:#111;font-size:16px} QPushButton{background:#fff;border:1px solid #999;padding:8px 14px;border-radius:6px}"
                "QLineEdit,QComboBox,QListWidget{background:#fff;border:1px solid #999;padding:6px}")
g = QtWidgets.QGridLayout(w); g.setContentsMargins(40, 30, 40, 30); g.setSpacing(18)

status = QtWidgets.QLabel(""); status.setStyleSheet("color:#0a7a2f;font-weight:600")
title = QtWidgets.QLabel("Account console"); title.setStyleSheet("font-size:26px;font-weight:600"); g.addWidget(title, 0, 0, 1, 3); g.addWidget(status, 0, 3)
for i, name in enumerate(["Save draft", "Save", "Archive", "Settings", "Refresh", "Export CSV", "Help"]):
    b = QtWidgets.QPushButton(name)
    def clicked(_=False, n=name):
        state["clicked"].append(n)
        status.setText(f"{n} clicked")
        if n == "Save": state["saved"] = True
        if n == "Settings": panel.setVisible(not panel.isVisible())
        save()
    b.clicked.connect(clicked)
    g.addWidget(b, 1 if i < 4 else 2, i % 4)
banner = QtWidgets.QFrame(); banner.setStyleSheet("QFrame{background:#fff4c2;border:1px solid #d9b300;border-radius:6px}")
bl = QtWidgets.QHBoxLayout(banner); bl.addWidget(QtWidgets.QLabel("Notification: your trial ends soon")); bl.addStretch()
x = QtWidgets.QToolButton(); x.setText("×"); x.setFixedSize(20, 20)
x.clicked.connect(lambda: (state.update(banner_closed=True), banner.hide(), save())); bl.addWidget(x)
g.addWidget(banner, 3, 0, 1, 4)
panel = QtWidgets.QFrame(); panel.setStyleSheet("QFrame{background:#e8eefc;border:1px solid #6b8cff;border-radius:6px}"); panel.hide()
pl = QtWidgets.QHBoxLayout(panel); pl.addWidget(QtWidgets.QLabel("Preferences"))
dark = QtWidgets.QCheckBox("Dark mode"); dark.toggled.connect(lambda v: (state.update(dark=v), save())); pl.addWidget(dark)
apply_b = QtWidgets.QPushButton("Apply"); apply_b.clicked.connect(lambda: (state.update(applied=True), status.setText("Preferences applied"), save())); pl.addWidget(apply_b); pl.addStretch()
g.addWidget(panel, 12, 0, 1, 4)

g.addWidget(QtWidgets.QLabel("Name"), 4, 0); name = QtWidgets.QLineEdit(); g.addWidget(name, 4, 1, 1, 3)
g.addWidget(QtWidgets.QLabel("Email"), 5, 0); email = QtWidgets.QLineEdit(); g.addWidget(email, 5, 1, 1, 3)
phone = QtWidgets.QLineEdit("555-0100"); phone.textChanged.connect(lambda t: (state.update(phone=t), save()))
g.addWidget(QtWidgets.QLabel("Phone"), 13, 0); g.addWidget(phone, 13, 1, 1, 3)
name.textChanged.connect(lambda t: (state.update(name=t), save())); email.textChanged.connect(lambda t: (state.update(email=t), save()))
cb = QtWidgets.QCheckBox("Subscribe to news"); cb.toggled.connect(lambda v: (state.update(subscribed=v), save())); g.addWidget(cb, 6, 1)
combo = QtWidgets.QComboBox(); combo.addItems(["Select…", "Brazil", "Germany", "India", "Japan", "Kenya"])
combo.currentTextChanged.connect(lambda t: (state.update(country=t), save())); g.addWidget(QtWidgets.QLabel("Country"), 7, 0); g.addWidget(combo, 7, 1, 1, 2)
lst = QtWidgets.QListWidget(); lst.addItems([f"Invoice {i}" for i in range(1, 13)]); lst.setFixedHeight(130)
lst.itemDoubleClicked.connect(lambda it: (state.update(opened=it.text()), status.setText("Opened " + it.text()), save()))
lst.currentTextChanged.connect(lambda t: (state.update(item=t), save())); g.addWidget(QtWidgets.QLabel("Documents"), 8, 0); g.addWidget(lst, 8, 1, 1, 2)
sl = QtWidgets.QSlider(Qt.Horizontal); sl.setRange(0, 100); sl.valueChanged.connect(lambda v: (state.update(slider=v), save()))
g.addWidget(QtWidgets.QLabel("Volume"), 9, 0); g.addWidget(sl, 9, 1, 1, 2)
sub = QtWidgets.QPushButton("Submit"); sub.setStyleSheet("QPushButton{background:#2563eb;color:white;border:none;padding:10px 22px}")
sub.clicked.connect(lambda: (state.update(submitted=True), save())); g.addWidget(sub, 10, 3)
g.setRowStretch(11, 1)
scr = app.primaryScreen().geometry(); w.setGeometry(scr); w.show(); w.raise_(); w.activateWindow(); save()
app.exec()
