"""Real-app accuracy benchmark (Windows Calculator) against real Gemini, over a plain backdrop so the rest of your
desktop is not in the screenshots. Don't touch the mouse while it runs."""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import config, winutil
winutil.set_dpi_aware()
from friday.agent import Agent
from friday.executor import Executor
from friday.inputs import InputDriver
import uiautomation as auto

TASKS = [
    ("add numbers",    "Open Calculator and calculate 123 + 456.",               "579"),
    ("multiply",       "Open Calculator and multiply 12 by 12.",                  "144"),
    ("divide",         "Open Calculator and divide 144 by 12.",                   "12"),
    ("natural phrase", "Use the Calculator to work out 1000 minus 275.",          "725"),
    ("Tamil script",   "கால்குலேட்டரைத் திறந்து 25 ஐ 4 ஆல் பெருக்கு.",                 "100"),
    ("Tanglish",       "calculator open pannu, 45 um 38 um add pannu da.",        "83"),
    ("Hindi",          "कैलकुलेटर खोलो और 15 को 6 से गुणा करो।",                     "90"),
    ("Spanish",        "Abre la calculadora y suma 250 más 175.",                 "425"),
    ("Tanglish mult",  "Calculator la 14 ku 5 multiply pannunga.",                "70"),
]

def calc_window():
    for _ in range(3):
        try:
            for w in auto.GetRootControl().GetChildren():
                try:
                    if "Calculator" in (w.Name or ""):
                        return w
                except Exception:
                    continue
            return None
        except Exception:
            time.sleep(0.4)
    return None

def calc_display(w):
    try:
        for c, _ in auto.WalkControl(w, maxDepth=12):
            if c.AutomationId == "CalculatorResults":
                return (c.Name or "").replace("Display is", "").replace(",", "").strip()
    except Exception:
        pass
    return None

def close_calc():
    w = calc_window()
    if w:
        try: w.GetWindowPattern().Close()
        except Exception: pass
        time.sleep(1.0)

def run(label, text, want):
    close_calc()
    back = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backdrop.py")])
    time.sleep(2.5)
    s = config.Settings.load(); s.log_level = "off"; s.persistent = True; s.max_steps = 16
    s.media_resolution = os.environ.get("FRIDAY_BENCH_RES", s.media_resolution)
    ev = []; batches = []; t0 = time.time()
    ex = Executor(InputDriver()); orig = ex.run_batch
    async def rb(txt, seen):
        r = await orig(txt, seen)
        batches.append(txt.replace("\n", " ; ")[:80] + ((" => " + " | ".join(l for l in r.lines if l.startswith("✗"))[:120]) if r.failed else ""))
        return r
    ex.run_batch = rb
    a = Agent(s, ex)
    a.on_phase = lambda k, t: ev.append((round(time.time() - t0, 1), k, t[:90]))
    a.on_request_approval = lambda *x: None
    a.start(text)
    end = time.time() + 80
    while time.time() < end and not any(e[1] in ("finished", "failed") for e in ev): time.sleep(0.3)
    secs = round(time.time() - t0, 1)         # measured before the (slow) UI Automation read below
    time.sleep(1.0)
    got = calc_display(calc_window()) if calc_window() else None
    a.stop(); time.sleep(0.8); back.kill(); close_calc()
    return got == want, got, secs, batches, ev

if __name__ == "__main__":
    pick = [int(x) for x in sys.argv[1:]] or list(range(1, len(TASKS) + 1))
    res = []
    for n in pick:
        label, text, want = TASKS[n - 1]
        ok, got, secs, batches, ev = run(label, text, want)
        res.append((ok, secs, len(batches)))
        print(f"{'PASS' if ok else 'FAIL'}  {label:16} want={want} got={got}  {secs}s  batches={len(batches)}")
        for b in batches: print("        ", b)
        if not ok or os.environ.get("FRIDAY_BENCH_VERBOSE"): print("         timeline:", ev)
    print(f"\nscore: {sum(r[0] for r in res)}/{len(res)}  avg {sum(r[1] for r in res)/len(res):.1f}s  avg batches {sum(r[2] for r in res)/len(res):.1f}")
