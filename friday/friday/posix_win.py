"""macOS and Linux (X11) versions of the `winutil` helpers: windows, monitors, app launching, single instance.

Same names and signatures as winutil.py, which is Windows only; friday/__init__.py picks one. macOS needs pyobjc
(in requirements.txt); Linux needs `xdotool` and an X11 session.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MAC = sys.platform == "darwin"
OWN_PID = os.getpid()
SHELLS = {"terminal", "iterm2", "iterm", "warp", "kitty", "alacritty", "wezterm", "gnome-terminal-server", "konsole",
          "xfce4-terminal", "xterm", "tilix", "bash", "zsh"}
BROWSERS = {"safari", "google chrome", "chrome", "chromium", "chromium-browser", "firefox", "firefox-esr", "brave",
            "brave browser", "microsoft edge", "msedge", "opera", "vivaldi", "arc"}


@dataclass(frozen=True)
class Monitor:
    name: str
    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True)
class WinInfo:
    hwnd: int
    pid: int
    exe: str      # lower-case app or process name
    title: str


def _run(*cmd: str) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def monitor_at(x: int, y: int) -> Monitor | None:
    from PySide6 import QtCore, QtGui
    scr = QtGui.QGuiApplication.screenAt(QtCore.QPoint(int(x), int(y)))
    if scr is None:
        return None
    g = scr.geometry()
    return Monitor(scr.name(), g.x(), g.y(), g.x() + g.width(), g.y() + g.height())


def set_dpi_aware() -> None:
    if not MAC:                                  # X11: keep Qt, mss and the mouse on the same pixel grid
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")


def _mac_windows() -> list[dict]:
    """Normal on-screen windows, front first."""
    import Quartz
    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    return [w for w in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
            if w.get("kCGWindowLayer") == 0]


def _mac_info(w) -> WinInfo:
    return WinInfo(int(w.get("kCGWindowNumber", 0)), int(w.get("kCGWindowOwnerPID", 0)),
                   str(w.get("kCGWindowOwnerName", "")).lower(), str(w.get("kCGWindowName") or ""))


def info(hwnd) -> WinInfo | None:
    if not hwnd:
        return None
    if MAC:
        return next((_mac_info(w) for w in _mac_windows() if w.get("kCGWindowNumber") == hwnd), None)
    pid = _run("xdotool", "getwindowpid", str(hwnd))
    try:
        exe = Path(f"/proc/{int(pid)}/comm").read_text().strip().lower()
    except (OSError, ValueError):
        exe = ""
    return WinInfo(int(hwnd), int(pid or 0), exe, _run("xdotool", "getwindowname", str(hwnd)))


def foreground() -> WinInfo | None:
    try:
        if MAC:
            wins = _mac_windows()
            return _mac_info(wins[0]) if wins else None
        return info(int(_run("xdotool", "getactivewindow") or 0))
    except Exception:
        return None


def window_at(x: int, y: int) -> WinInfo | None:
    """The window under a point. On Linux this moves nothing but can only tell for the active window."""
    try:
        if MAC:
            for w in _mac_windows():
                b = w.get("kCGWindowBounds") or {}
                if (b.get("X", 0) <= x < b.get("X", 0) + b.get("Width", 0)
                        and b.get("Y", 0) <= y < b.get("Y", 0) + b.get("Height", 0)):
                    return _mac_info(w)
            return None
        w = foreground()
        if not w:
            return None
        g = dict(line.split("=", 1) for line in _run("xdotool", "getwindowgeometry", "--shell", str(w.hwnd)).split())
        inside = int(g["X"]) <= x < int(g["X"]) + int(g["WIDTH"]) and int(g["Y"]) <= y < int(g["Y"]) + int(g["HEIGHT"])
        return w if inside else None
    except Exception:
        return None


def cursor_pos() -> tuple[int, int]:
    from pynput.mouse import Controller
    x, y = Controller().position
    return int(x), int(y)


def activate(hwnd: int) -> bool:
    if MAC:
        w = info(hwnd)
        if not w:
            return False
        from AppKit import NSRunningApplication
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(w.pid)
        return bool(app and app.activateWithOptions_(2))
    _run("xdotool", "windowactivate", "--sync", str(hwnd))
    return _run("xdotool", "getactivewindow") == str(hwnd)


def exclude_from_capture(hwnd: int, on: bool = True) -> bool:
    """Not available here: Friday's panel shows in screenshots, and clicks on it are refused."""
    return False


@contextlib.contextmanager
def see_through(*points: tuple[int, int]):
    yield


def screen_size() -> tuple[int, int]:
    import mss
    with mss.mss() as sct:
        m = sct.monitors[1]
        return m["width"], m["height"]


def _desktop_entry(name: str) -> str | None:
    """Linux: the .desktop file whose Name (or file name) matches the spoken app name."""
    want, best = name.lower().strip(), []
    for d in (Path.home() / ".local/share/applications", Path("/usr/share/applications"),
              Path("/var/lib/snapd/desktop/applications"), Path("/var/lib/flatpak/exports/share/applications")):
        for f in d.glob("*.desktop"):
            try:
                lines = f.read_text("utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            title = next((ln[5:] for ln in lines if ln.startswith("Name=")), f.stem).lower()
            for rank, hit in enumerate((title == want or f.stem.lower() == want, title.startswith(want), want in title)):
                if hit:
                    best.append((rank, len(title), f.name))
                    break
    return min(best)[2] if best else None


def launch(name: str) -> str:
    """Start an app by name; returns what was launched. Raises FileNotFoundError."""
    if MAC:
        app = {"calc": "Calculator", "file explorer": "Finder", "explorer": "Finder", "settings": "System Settings",
               "notepad": "TextEdit", "task manager": "Activity Monitor"}.get(name.lower().strip(), name)
        if subprocess.run(["open", "-a", app], capture_output=True).returncode == 0:
            return app
    else:
        entry = _desktop_entry(name)
        cmd = ["gtk-launch", entry] if entry and shutil.which("gtk-launch") else None
        exe = shutil.which(name.lower().strip())
        if cmd or exe:
            subprocess.Popen(cmd or [exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return name
    raise FileNotFoundError(f"no app named '{name}'")


def parse_friday_pids(ps_text: str, own: set[int]) -> list[int]:
    """PIDs of Friday processes from `ps -eo pid=,args=` output, never our own (or our parent's)."""
    out = []
    for line in ps_text.splitlines():
        pid, _, args = line.strip().partition(" ")
        if pid.isdigit() and int(pid) not in own and ("-m friday" in args or "friday/launcher.py" in args):
            out.append(int(pid))
    return out


def other_friday_pids() -> list[int]:
    return parse_friday_pids(_run("ps", "-eo", "pid=,args="), {os.getpid(), os.getppid()})


def stop_pids(pids: list[int]) -> None:
    import signal
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)


_lock = None


def single_instance(name: str = "Friday.SingleInstance") -> bool:
    global _lock
    import fcntl
    import tempfile
    f = open(Path(tempfile.gettempdir()) / f"{name}.{os.getuid()}.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    _lock = f
    return True
