"""Typing reliability in real Windows 11 Notepad: one window, clear, type, read back, repeated."""
import sys, time, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import winutil; winutil.set_dpi_aware()
from friday.inputs import InputDriver
import uiautomation as auto
text = "Hello from Friday. Fast Brown Fox, ABC DEF Ghi! Jump வணக்கம்"
before = {w.NativeWindowHandle for w in auto.GetRootControl().GetChildren()}
subprocess.Popen(["notepad.exe"]); time.sleep(3)
w = [x for x in auto.GetRootControl().GetChildren() if x.NativeWindowHandle not in before and "Notepad" in (x.Name or "")][0]
d = InputDriver(); bad = 0
def read():
    for _ in range(5):
        try: return [c for c, _ in auto.WalkControl(w, maxDepth=6) if c.ControlTypeName == "DocumentControl"][0].GetValuePattern().Value
        except Exception: time.sleep(0.4)
for i in range(8):
    w.SetFocus(); time.sleep(0.3)
    d.press(["ctrl", "a"]); d.press(["delete"]); time.sleep(0.2)
    d.type_text(text); time.sleep(0.4)
    v = read(); ok = v == text; bad += not ok
    print(i, "OK" if ok else f"BAD {v!r}")
print("bad:", bad, "of 8")
