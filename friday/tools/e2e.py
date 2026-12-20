"""End-to-end run of the REAL client stack (SDK websocket, real screen capture, real mouse/keyboard, real Notepad)
against the local fake Live server. No API key, nothing leaves this PC."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_live import FakeLive
from friday import config, winutil
winutil.set_dpi_aware()
from friday.agent import Agent
from friday.executor import Executor
from friday.inputs import InputDriver

SCRIPTS = {
    "write": ["open Notepad\nwait 1500", "type Hello from Friday end to end", "done Typed the text in Notepad."],
    "second": ["say working on the second request\ndone Second request finished."],
}
def script(task, step):
    seq = SCRIPTS["second"] if "second" in task else SCRIPTS["write"]
    return seq[step] if step < len(seq) else None

import uiautomation as auto
before = {w.NativeWindowHandle for w in auto.GetRootControl().GetChildren()}
srv = FakeLive(script).start()
os.environ["FRIDAY_GEMINI_BASE_URL"] = srv.base_url
os.environ["SSL_CERT_FILE"] = srv.cert
s = config.Settings(log_level="off", persistent=True, model="gemini-test-live", settle=0.6)
events = []
a = Agent(s, Executor(InputDriver()), api_key=lambda: "fake-key")
a.on_phase = lambda k, t: events.append((round(time.time() - t0, 1), k, t))
a.on_step = lambda t, st: events.append((round(time.time() - t0, 1), "step", f"{st}: {t}"))
t0 = time.time()
def wait(pred, sec):
    end = time.time() + sec
    while time.time() < end:
        if pred(): return True
        time.sleep(0.2)
    return False
res = {}
a.start("write hello in notepad")
res["task1 done"] = wait(lambda: any(e[1] == "finished" and "Typed" in e[2] for e in events), 40)
res["session still open after task1"] = a.running
n_before = srv.connections
a.start("second request please")
res["task2 done (same session)"] = wait(lambda: any(e[1] == "finished" and "Second" in e[2] for e in events), 25)
res["no new connection for task2"] = srv.connections == n_before == 1
# server drops the socket: persistent client must reconnect by itself
srv.drop_next = True
a.start("second request again")
res["reconnected after drop"] = wait(lambda: srv.connections >= 2, 25)
res["still running after drop"] = a.running
def new_notepad_text():
    for w in auto.GetRootControl().GetChildren():
        if w.NativeWindowHandle not in before and "Notepad" in (w.Name or ""):
            for c, _ in auto.WalkControl(w, maxDepth=6):
                if c.ControlTypeName == "DocumentControl":
                    return c.GetValuePattern().Value
text = new_notepad_text()
res["Notepad received the exact text"] = text == "Hello from Friday end to end"
print("notepad text:", repr(text))
a.stop()
res["stop ends session"] = wait(lambda: not a.running, 10)
for e in events: print(e)
print("server saw:", [l for l in srv.log][:12])
print("setup keys:", list(srv.setups[0].keys()) if srv.setups else None, "| model:", srv.setups[0].get("model") if srv.setups else None)
print()
for k, v in res.items(): print(("PASS " if v else "FAIL ") + k)
