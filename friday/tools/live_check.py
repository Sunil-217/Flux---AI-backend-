"""Real Gemini check: one small task. Sends screenshots of the primary display to Google while it runs."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import config, winutil
winutil.set_dpi_aware()
from friday.agent import Agent
from friday.executor import Executor
from friday.inputs import InputDriver
import uiautomation as auto

s = config.Settings.load()
s.log_level = "off"; s.persistent = True; s.max_steps = 14
key, where = config.get_api_key()
print("key:", "found via " + where if key else "MISSING", "| model:", s.model)
before = {w.NativeWindowHandle for w in auto.GetRootControl().GetChildren()}
ev = []; t0 = time.time()
ex = Executor(InputDriver())
_orig = ex.run_batch
async def _rb(text, seen):
    r = await _orig(text, seen)
    ev.append((round(time.time() - t0, 1), 'BATCH', ' || '.join(r.lines)[:300]))
    return r
ex.run_batch = _rb
a = Agent(s, ex)
a.on_phase = lambda k, t: ev.append((round(time.time() - t0, 1), k, t[:140]))
a.on_step = lambda t, st: ev.append((round(time.time() - t0, 1), "step", f"{st}: {t}"[:120]))
a.on_request_approval = lambda text, ms: None
a.start("Open Notepad and type: Hello from Friday")
end = time.time() + 90
while time.time() < end and not any(e[1] in ("finished", "failed") and e[0] > 8 for e in ev):
    time.sleep(0.3)
time.sleep(1)
for e in ev: print(e)
for w in auto.GetRootControl().GetChildren():
    if w.NativeWindowHandle not in before and "Notepad" in (w.Name or ""):
        for c, _ in auto.WalkControl(w, maxDepth=6):
            if c.ControlTypeName == "DocumentControl":
                print("NEW NOTEPAD TEXT:", repr(c.GetValuePattern().Value))
print("still running (persistent):", a.running, "| model now:", s.model)
a.stop(); time.sleep(1); print("stopped:", not a.running)
