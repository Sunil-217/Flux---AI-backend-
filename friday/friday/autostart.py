"""Make Friday start by itself, so nobody has to run a .bat file.

* `friday://` link: registers a URL protocol for the current user (no admin needed). The Flux web page opens
  `friday://start` when it finds Friday offline, and Windows launches Friday in the background. The link carries no
  data: it can only start the program, and every connection still has to be allowed on the PC.
* Start with Windows: a Run-key entry, on by default, switchable in Settings.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROTOCOL_KEY = r"Software\Classes\friday"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_NAME = "Friday"


def launch_command() -> str:
    """Command line that starts Friday in the background, without a console window."""
    if getattr(sys, "frozen", False):                       # packaged exe
        return f'"{sys.executable}" --background'
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    py = pyw if pyw.exists() else exe
    launcher = Path(__file__).resolve().parent.parent / "launcher.py"
    return f'"{py}" "{launcher}" --background'


def _winreg():
    import winreg
    return winreg


def register_protocol(command: str | None = None) -> bool:
    cmd = command or launch_command()
    try:
        w = _winreg()
        with w.CreateKey(w.HKEY_CURRENT_USER, PROTOCOL_KEY) as k:
            w.SetValueEx(k, None, 0, w.REG_SZ, "URL:Friday")
            w.SetValueEx(k, "URL Protocol", 0, w.REG_SZ, "")
        with w.CreateKey(w.HKEY_CURRENT_USER, PROTOCOL_KEY + r"\shell\open\command") as k:
            w.SetValueEx(k, None, 0, w.REG_SZ, cmd)
        return True
    except OSError:
        return False


def protocol_command() -> str | None:
    try:
        w = _winreg()
        with w.OpenKey(w.HKEY_CURRENT_USER, PROTOCOL_KEY + r"\shell\open\command") as k:
            return w.QueryValueEx(k, None)[0]
    except OSError:
        return None


def set_login_start(on: bool, command: str | None = None) -> bool:
    try:
        w = _winreg()
        with w.CreateKey(w.HKEY_CURRENT_USER, RUN_KEY) as k:
            if on:
                w.SetValueEx(k, RUN_NAME, 0, w.REG_SZ, command or launch_command())
            else:
                try:
                    w.DeleteValue(k, RUN_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError:
        return False


def login_start_enabled() -> bool:
    try:
        w = _winreg()
        with w.OpenKey(w.HKEY_CURRENT_USER, RUN_KEY) as k:
            w.QueryValueEx(k, RUN_NAME)
            return True
    except OSError:
        return False


def ensure(start_with_windows: bool) -> None:
    """Called on every start: keeps both entries pointing at this copy of Friday (e.g. after the folder moved)."""
    cmd = launch_command()
    if protocol_command() != cmd:
        register_protocol(cmd)
    if start_with_windows:
        set_login_start(True, cmd)
    else:
        set_login_start(False)


if sys.platform != "win32":
    from .posix_autostart import ensure, login_start_enabled, set_login_start  # noqa: E402,F811
