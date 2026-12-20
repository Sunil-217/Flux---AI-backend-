import json
from types import SimpleNamespace

import pytest

from tools import bench


@pytest.mark.parametrize("terminal,approval,allow,passed,autonomous", [
    ("finished", False, False, True, True),
    ("finished", True, True, True, False),
    ("failed", False, False, False, False),
    (None, False, False, False, False),
    ("failed", True, False, False, False),
])
def test_benchmark_scores_verified_terminal_outcomes(monkeypatch, terminal, approval, allow, passed, autonomous):
    processes, decisions, agents = [], [], []
    class Process:
        def __init__(self, args):
            self.pid = 123
            self.terminated = False
            self.waited = False
            with open(args[-1], "w", encoding="utf-8") as f:
                json.dump({"name": "Asha", "_pid": 123}, f)
            processes.append(self)
        def poll(self): return None
        def terminate(self): self.terminated = True
        def wait(self, timeout): self.waited = True
    class Agent:
        def __init__(self, settings):
            self.executor = SimpleNamespace(run_batch=lambda *a: None, _run_one=lambda *a: None, input=None)
            self.stopped = False
            agents.append(self)
        def start(self, text):
            if approval:
                self.on_request_approval("Submit", 1000)
            if terminal:
                self.on_phase(terminal, "test")
        def resolve_approval(self, allowed): decisions.append(allowed)
        def stop(self): self.stopped = True
    ticks = iter(range(0, 10000, 30))
    monkeypatch.setattr(bench.winutil, "foreground", lambda: SimpleNamespace(pid=123))
    monkeypatch.setattr(bench, "Agent", Agent)
    monkeypatch.setattr(bench.subprocess, "Popen", Process)
    monkeypatch.setattr(bench.time, "sleep", lambda n: None)
    monkeypatch.setattr(bench.time, "monotonic", lambda: next(ticks))
    row = bench.run_task(1, "name", "Type Asha", lambda s: s["name"] == "Asha", allow)
    assert row["passed"] is passed
    assert row["autonomous_pass"] is autonomous
    assert row["batches"] == 0  # approvals must never inflate action counts
    assert row["approval_requests"] == int(approval)
    assert row["terminal"] == (terminal or "timeout")
    assert decisions == ([allow] if approval else [])
    assert processes[0].terminated and processes[0].waited and agents[0].stopped


@pytest.mark.parametrize("line,inside,focused,allowed", [
    ("click 500,500", True, False, True),
    ("click 500,500", False, True, False),
    ("type hello", True, False, False),
    ("type hello", True, True, True),
    ("press win+r", True, True, False),
    ("open Notepad", True, True, False),
    ("click", False, True, False),
])
def test_benchmark_scope_allows_focus_acquisition_only_inside_target(monkeypatch, line, inside, focused, allowed):
    from friday.commands import parse
    from tests.conftest import FakeInput, make_frame
    monkeypatch.setattr(bench.winutil, "window_at", lambda *a: SimpleNamespace(pid=123 if inside else 999))
    monkeypatch.setattr(bench.winutil, "foreground", lambda: SimpleNamespace(pid=123 if focused else 999))
    if allowed:
        bench.guard_target(parse(line), make_frame(), 123, FakeInput())
    else:
        with pytest.raises(bench.ActionError):
            bench.guard_target(parse(line), make_frame(), 123, FakeInput())
