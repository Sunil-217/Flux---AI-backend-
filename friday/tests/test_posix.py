"""macOS / Linux code, checked with fakes so it runs on any OS (the real devices are not exercised here)."""
import subprocess
import sys
from pathlib import Path

import pytest

from friday import posix_autostart, posix_win
from friday.inputs import InputError
from friday.posix_input import PosixInputDriver

ROOT = Path(__file__).resolve().parent.parent


class Rec:
    def __init__(self):
        self.calls = []

    def press(self, k): self.calls.append(("down", k))
    def release(self, k): self.calls.append(("up", k))


def driver():
    d = PosixInputDriver()
    d._kb, d._mouse = Rec(), Rec()
    return d


def test_shortcut_presses_in_order_and_releases_in_reverse():
    d = driver()
    d.press(["cmd", "l"])
    assert d._kb.calls == [("down", d._Key.cmd), ("down", "l"), ("up", "l"), ("up", d._Key.cmd)]
    with pytest.raises(InputError):
        d.press(["nosuchkey"])


def test_held_keys_are_released():
    d = driver()
    d.hold("shift")
    d.hold("left")          # a mouse button
    assert d.describe_held() == "shift, left"
    d.release_all()
    assert d.describe_held() == "nothing"


def test_finds_other_copies_of_friday():
    ps = "  10 python -m friday\n 11 /usr/bin/python3 /x/friday/launcher.py --background\n 12 vim friday.txt\n 13 python -m friday"
    assert posix_win.parse_friday_pids(ps, {13}) == [10, 11]


@pytest.mark.parametrize("os_name", ["darwin", "linux"])
def test_login_entry_is_written_and_removed(monkeypatch, tmp_path, os_name):
    monkeypatch.setattr(sys, "platform", os_name)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert posix_autostart.set_login_start(True) and posix_autostart.login_start_enabled()
    assert "launcher.py" in posix_autostart._entry().read_text("utf-8")
    assert posix_autostart.set_login_start(False) and not posix_autostart.login_start_enabled()


@pytest.mark.parametrize("os_name,word", [("darwin", "Mac"), ("linux", "Linux PC")])
def test_package_picks_the_right_modules_off_windows(os_name, word):
    code = f"""
import sys, ctypes, asyncio, subprocess, PIL.Image, mss, google.genai
sys.platform = {os_name!r}
if hasattr(ctypes, "WinDLL"): del ctypes.WinDLL
from friday import agent, autostart, inputs, safety, wake, winutil
assert winutil.__name__ == "friday.posix_win"
assert inputs.InputDriver.__name__ == "PosixInputDriver"
assert {word!r} in agent.SYSTEM_PROMPT and "This is Windows" not in agent.SYSTEM_PROMPT
assert autostart.ensure.__module__ == "friday.posix_autostart"
said = []
wake.WakeListener(on_command=None, on_error=said.append).start()
assert "needs Windows" in said[0]
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("os_name,counted", [("darwin", 1), ("linux", 0)])
def test_only_real_key_presses_pause_friday_on_mac(monkeypatch, os_name, counted):
    from types import SimpleNamespace as NS

    from pynput import keyboard

    from friday import ui

    made = {}

    class Fake:
        def __init__(self, *a, **kw): made.setdefault("kw", kw)
        def start(self): pass

    monkeypatch.setattr(keyboard, "Listener", Fake)
    monkeypatch.setattr(keyboard, "GlobalHotKeys", Fake)
    monkeypatch.setattr(sys, "platform", os_name)
    typed = []
    agent = NS(running=False, executor=NS(input=NS(user_typed=lambda: typed.append(1))))
    ui.install_hotkeys(agent, None)
    made["kw"]["on_press"]("a", False)          # the user
    made["kw"]["on_press"]("b", True)           # Friday's own typing
    assert len(typed) == counted
