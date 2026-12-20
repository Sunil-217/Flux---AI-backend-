"""Accuracy benchmark against real Gemini using a fullscreen test app.
Screenshots include display 1; keep unrelated windows closed. See --help."""
import json, os, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import config, winutil
winutil.set_dpi_aware()
from friday.agent import Agent
from friday.executor import Executor, ActionError
from friday.inputs import InputDriver

TASKS = [
    ("click Export CSV",       "Click the Export CSV button.",                                   lambda s: s["clicked"] == ["Export CSV"]),
    ("type name",              "Type Kesavan in the Name field.",                                lambda s: s["name"] == "Kesavan"),
    ("checkbox",               "Tick the Subscribe to news checkbox.",                           lambda s: s["subscribed"] is True),
    ("dropdown",               "Set the Country dropdown to India.",                             lambda s: s["country"] == "India"),
    ("list needs scroll",      "In the Documents list select 'Invoice 11'.",                     lambda s: s["item"] == "Invoice 11"),
    ("tiny close icon",        "Close the yellow notification banner.",                          lambda s: s["banner_closed"] is True),
    ("form + submit",          "Fill Name with Asha and Email with asha@example.com, then press the Submit button.",
                               lambda s: s["name"] == "Asha" and s["email"] == "asha@example.com" and s["submitted"]),
    ("slider drag",            "Drag the Volume slider all the way to the right.",               lambda s: s["slider"] >= 98),
    ("replace prefilled",      "Change the Phone number to 555-0199.",                           lambda s: s["phone"] == "555-0199"),
    ("navigate + apply",       "Open Settings, turn on Dark mode and press Apply.",              lambda s: s["dark"] and s["applied"]),
    ("double-click",           "Open Invoice 3 by double-clicking it.",                          lambda s: s["opened"] == "Invoice 3"),
    ("similar buttons",        "Click the Save button (not Save draft).",                        lambda s: s["saved"] and "Save draft" not in s["clicked"]),
    ("special characters",     "Type the name O'Brien-Smith & Sons (UK) in the Name field.",     lambda s: s["name"] == "O'Brien-Smith & Sons (UK)"),
]

def guard_target(command, seen, target_pid, input_driver):
    """Allow a verified click to acquire focus; keyboard input needs existing focus."""
    if not command.touches_desktop or command.kind == "release":
        return
    if command.kind in {"open", "url", "hold"}:
        raise ActionError("Command is outside the benchmark app scope.")
    if command.kind == "press" and any(k.lower() in {"win", "windows", "super", "meta", "alt"} for k in command.keys):
        raise ActionError("System shortcuts are outside the benchmark app scope.")
    points = [(x, y) for x, y in ((command.x, command.y), (command.x2, command.y2))
              if x is not None and y is not None]
    for x, y in points:
        target = winutil.window_at(*seen.to_pixels(x, y))
        if not target or target.pid != target_pid:
            raise ActionError("Target is outside the benchmark app; no input sent.")
    if command.kind in {"click", "scroll"} and not points:
        target = winutil.window_at(*input_driver.position())
        if not target or target.pid != target_pid:
            raise ActionError("Pointer is outside the benchmark app; no input sent.")
    if command.kind in {"type", "press"}:
        fg = winutil.foreground()
        if not fg or fg.pid != target_pid:
            raise ActionError("Benchmark target lost focus; click its text field before typing.")


def run_task(i, label, text, check, approve_test_actions=False):
    with tempfile.TemporaryDirectory(prefix="friday-bench-") as folder:
        st = os.path.join(folder, "state.json")
        p = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_app.py"), st])
        a = None
        try:
            target_pid = None
            for _ in range(60):                       # the test app can take a few seconds to appear on a busy PC
                time.sleep(0.25)
                if p.poll() is not None:
                    raise RuntimeError(f"benchmark app exited early (code {p.returncode})")
                try:
                    with open(st, encoding="utf-8") as f:
                        target_pid = json.load(f)["_pid"]
                    break
                except (OSError, ValueError, KeyError):
                    continue
            if target_pid is None:
                raise RuntimeError("benchmark app did not start within 15 s")
            time.sleep(1.0)                           # let it take focus
            s = config.Settings.load()
            s.log_level = "off"
            s.persistent = False
            s.max_steps = 14
            s.monitor_index = 1  # test app opens on the default display
            s.media_resolution = os.environ.get("FRIDAY_BENCH_RES", s.media_resolution)
            ev, approvals, batches, captions = [], [], [], []
            t0 = time.monotonic()
            a = Agent(s)
            a.on_caption = lambda text: captions.append(text)
            a.on_phase = lambda k, t: ev.append((round(time.monotonic() - t0, 1), k, t[:100]))
            def approve(text, ms):
                fg = winutil.foreground()
                allowed = approve_test_actions and fg is not None and fg.pid == target_pid
                approvals.append({"description": text[:60], "approved": allowed})
                a.resolve_approval(allowed)
            a.on_request_approval = approve
            run_one = a.executor._run_one
            async def confined(command, seen, result):
                guard_target(command, seen, target_pid, a.executor.input)
                return await run_one(command, seen, result)
            a.executor._run_one = confined
            orig = a.executor.run_batch
            async def rb(txt, seen):
                started = time.monotonic()
                result = await orig(txt, seen)
                batches.append({"commands": txt, "failed": result.failed,
                                "results": result.lines, "interrupted": result.interrupted, "seconds": round(time.monotonic() - started, 3)})
                return result
            a.executor.run_batch = rb
            a.start(text)
            deadline = t0 + 75
            while time.monotonic() < deadline and not any(e[1] in ("finished", "failed") for e in ev):
                time.sleep(0.3)
            terminal = next((e[1] for e in reversed(ev) if e[1] in ("finished", "failed")), "timeout")
            seconds = round(time.monotonic() - t0, 2)
            a.stop()
            time.sleep(0.8)
            try:
                with open(st, encoding="utf-8") as f:
                    state = json.load(f)
                outcome = bool(state) and bool(check(state))
            except (OSError, ValueError, KeyError, TypeError):
                outcome = False
            passed = outcome and terminal == "finished"
            failure_kind = (None if passed else "user_interrupted" if any(b.get("interrupted") for b in batches) else "approval_denied" if any(not item["approved"] for item in approvals)
                            else "timeout" if terminal == "timeout" else "session_error" if terminal == "failed"
                            else "outcome_mismatch")
            return {"failure_kind": failure_kind, "task": i, "label": label, "passed": passed, "outcome_verified": outcome,
                    "terminal": terminal, "seconds": seconds, "batches": len(batches),
                    "failed_batches": sum(b["failed"] for b in batches),
                    "approval_requests": len(approvals),
                    "autonomous_pass": passed and not approvals,
                    "model": s.model, "resolution": s.media_resolution,
                    "events": ev, "actions": batches, "approvals": approvals, "captions": captions}
        finally:
            if a is not None:
                a.stop()
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)


def main():
    import argparse
    import platform
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Friday UI benchmark. Uses Gemini and controls the real desktop.")
    parser.add_argument("tasks", nargs="*", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Save machine-readable JSON results")
    parser.add_argument("--approve-test-actions", action="store_true",
                        help="Allow automatic approvals in this test harness; passes are reported as assisted")
    args = parser.parse_args()
    pick = args.tasks or list(range(1, len(TASKS) + 1))
    if args.repeat < 1 or any(n < 1 or n > len(TASKS) for n in pick):
        parser.error("Use --repeat >= 1 and task numbers 1 through " + str(len(TASKS)))
    rows = []
    print("Approval mode:", "assisted (test actions auto-approved)" if args.approve_test_actions else "autonomous (approval requests denied)")
    print("Keep other windows closed. Screenshots of display 1 are sent to Gemini; do not touch the mouse.")
    for trial in range(1, args.repeat + 1):
        for n in pick:
            row = run_task(n, *TASKS[n - 1], approve_test_actions=args.approve_test_actions)
            row["trial"] = trial
            rows.append(row)
            print(f"{'PASS' if row['passed'] else 'FAIL'} {row['label']}: {row['seconds']}s, approvals={row['approval_requests']}, terminal={row['terminal']}")
            if args.output:
                report = {"platform": platform.platform(), "python": platform.python_version(),
                          "approval_mode": "assisted" if args.approve_test_actions else "autonomous",
                          "results": rows}
                args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified passes: {sum(r['passed'] for r in rows)}/{len(rows)}; "
          f"autonomous passes: {sum(r['autonomous_pass'] for r in rows)}/{len(rows)}; "
          f"mean time: {sum(r['seconds'] for r in rows)/len(rows):.1f}s")


if __name__ == "__main__":
    main()
