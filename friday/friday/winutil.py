"""Thin Win32 helpers: DPI, foreground/under-pointer windows, capture exclusion, app launching."""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.wintypes as wt
import os
import time
from dataclasses import dataclass
from pathlib import Path

# Our own handle. ctypes.windll is shared by the whole process, and pynput and uiautomation set their argument types on it:
# once Friday's hotkeys were on, every typed character failed with "argument 1: TypeError: wrong type".
user32 = ctypes.WinDLL("user32")
kernel32 = ctypes.WinDLL("kernel32")

user32.GetForegroundWindow.restype = wt.HWND
user32.WindowFromPoint.argtypes = [wt.POINT]
user32.WindowFromPoint.restype = wt.HWND
user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
user32.GetAncestor.restype = wt.HWND
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.SetForegroundWindow.argtypes = [wt.HWND]
user32.IsWindow.argtypes = [wt.HWND]
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
user32.GetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_ssize_t]
user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
kernel32.CloseHandle.argtypes = [wt.HANDLE]

OWN_PID = os.getpid()
SHELLS = {"cmd", "powershell", "pwsh", "windowsterminal", "wt", "conhost", "bash", "wsl", "mintty", "alacritty"}
BROWSERS = {"chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "iexplore", "arc"}



class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT),
                ("dwFlags", wt.DWORD), ("szDevice", wt.WCHAR * 32)]


user32.MonitorFromPoint.argtypes = [wt.POINT, wt.DWORD]
user32.MonitorFromPoint.restype = wt.HANDLE
user32.GetMonitorInfoW.argtypes = [wt.HANDLE, ctypes.POINTER(_MONITORINFOEXW)]
user32.GetMonitorInfoW.restype = wt.BOOL


@dataclass(frozen=True)
class Monitor:
    name: str
    left: int
    top: int
    right: int
    bottom: int


def monitor_at(x: int, y: int) -> Monitor | None:
    """Physical desktop bounds and device name, without falling back across gaps."""
    handle = user32.MonitorFromPoint(wt.POINT(int(x), int(y)), 0)
    if not handle:
        return None
    info = _MONITORINFOEXW()
    info.cbSize = ctypes.sizeof(info)
    if not user32.GetMonitorInfoW(handle, ctypes.byref(info)):
        return None
    rect = info.rcMonitor
    return Monitor(info.szDevice, rect.left, rect.top, rect.right, rect.bottom)


def set_dpi_aware() -> None:
    """Physical pixels everywhere, so screenshot, cursor and SendInput agree."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass(frozen=True)
class WinInfo:
    hwnd: int
    pid: int
    exe: str      # lower-case process name without .exe
    title: str


def process_name(pid: int) -> str:
    h = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(520)
        size = wt.DWORD(520)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return Path(buf.value).stem.lower()
    finally:
        kernel32.CloseHandle(h)
    return ""


def info(hwnd) -> WinInfo | None:
    if not hwnd:
        return None
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    title = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(hwnd, title, 256)
    return WinInfo(int(hwnd), int(pid.value), process_name(pid.value), title.value)


def foreground() -> WinInfo | None:
    return info(user32.GetForegroundWindow())


def window_at(x: int, y: int) -> WinInfo | None:
    h = user32.WindowFromPoint(wt.POINT(int(x), int(y)))
    if not h:
        return None
    return info(user32.GetAncestor(h, 2) or h)  # GA_ROOT


def cursor_pos() -> tuple[int, int]:
    p = wt.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def activate(hwnd: int) -> bool:
    """Bring a window forward. Windows only allows this right after our own input, so tap Alt first."""
    if not user32.IsWindow(hwnd):
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.keybd_event(0x12, 0, 0, 0)
    user32.keybd_event(0x12, 0, 2, 0)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.05)
    return user32.GetForegroundWindow() == hwnd


def exclude_from_capture(hwnd: int, on: bool = True) -> bool:
    """Hide a window from screenshots (WDA_EXCLUDEFROMCAPTURE, Windows 10 2004+)."""
    return bool(user32.SetWindowDisplayAffinity(int(hwnd), 0x11 if on else 0))


def _own_overlays_at(points: tuple[tuple[int, int], ...]) -> list[int]:
    """Friday's floating panels (hidden from screenshots) that cover any of these screen points."""
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(hwnd, _):
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == OWN_PID and user32.IsWindowVisible(hwnd):
            affinity, r = wt.DWORD(), wt.RECT()
            user32.GetWindowDisplayAffinity(wt.HWND(hwnd), ctypes.byref(affinity))
            user32.GetWindowRect(wt.HWND(hwnd), ctypes.byref(r))
            if affinity.value == 0x11 and any(r.left <= x < r.right and r.top <= y < r.bottom for x, y in points):
                found.append(int(hwnd))
        return True
    user32.EnumWindows(visit, 0)
    return found


@contextlib.contextmanager
def see_through(*points: tuple[int, int]):
    """Let mouse input at these points pass through Friday's own floating panels to the app underneath.

    The panels are hidden from screenshots, so the model cannot know they are there: without this, a target behind the
    status panel (a site's search box, a tab, a title bar) could never be clicked. It also means the agent can never
    press Friday's own Approve button. Windows the model CAN see (the main window, dialogs) are not affected."""
    changed: list[tuple[int, int]] = []
    try:
        for hwnd in _own_overlays_at(points):
            style = user32.GetWindowLongPtrW(wt.HWND(hwnd), -20)            # GWL_EXSTYLE
            if not style & 0x20:                                              # WS_EX_TRANSPARENT
                user32.SetWindowLongPtrW(wt.HWND(hwnd), -20, style | 0x20 | 0x80000)   # + WS_EX_LAYERED
                changed.append((hwnd, style))
        yield
    finally:
        for hwnd, style in changed:
            user32.SetWindowLongPtrW(wt.HWND(hwnd), -20, style)


def screen_size() -> tuple[int, int]:
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


# --- launching apps -------------------------------------------------------------------------

def _start_menu_dirs() -> list[Path]:
    dirs = []
    for env in ("ProgramData", "APPDATA"):
        base = os.environ.get(env)
        if base:
            dirs.append(Path(base) / "Microsoft/Windows/Start Menu/Programs")
    return dirs


def find_app(name: str) -> Path | None:
    """Best Start Menu shortcut for a spoken app name: exact stem, then prefix, then substring."""
    want = name.lower().strip()
    if want.endswith(".exe"):
        want = want[:-4]
    scored: list[tuple[int, int, Path]] = []
    for d in _start_menu_dirs():
        if not d.exists():
            continue
        for lnk in d.rglob("*.lnk"):
            stem = lnk.stem.lower()
            if "uninstall" in stem:
                continue
            if stem == want:
                scored.append((0, len(stem), lnk))
            elif stem.startswith(want):
                scored.append((1, len(stem), lnk))
            elif want in stem:
                scored.append((2, len(stem), lnk))
    return min(scored)[2] if scored else None


BUILTIN = {"notepad": "notepad.exe", "calculator": "calc.exe", "calc": "calc.exe", "paint": "mspaint.exe",
           "file explorer": "explorer.exe", "explorer": "explorer.exe", "settings": "ms-settings:",
           "task manager": "taskmgr.exe", "snipping tool": "snippingtool.exe", "wordpad": "write.exe"}


def launch(name: str) -> str:
    """Start an app by name; returns what was launched. Raises FileNotFoundError."""
    key = name.lower().strip()
    target = BUILTIN.get(key)
    if target is None:
        lnk = find_app(name)
        if lnk is not None:
            os.startfile(str(lnk))
            return lnk.stem
        target = name
    try:
        os.startfile(target)
    except OSError as e:
        raise FileNotFoundError(f"no app named '{name}'") from e
    return target


def parse_friday_pids(csv_text: str, own: set[int]) -> list[int]:
    """PIDs of Friday processes from `PID,CommandLine` CSV rows, never our own (or our parent's)."""
    import csv
    import io
    out: list[int] = []
    for row in csv.reader(io.StringIO(csv_text)):
        if len(row) < 2 or not row[0].strip().isdigit():
            continue
        pid, cmd = int(row[0]), row[1].lower()
        if pid in own:
            continue
        if "-m friday" in cmd or any(x in cmd.replace("/", "\\") for x in ("friday\\__main__", "friday\\launcher.py")):
            out.append(pid)
    return out


def other_friday_pids() -> list[int]:
    """Other running Friday app processes (an old copy from before an update, for example)."""
    import subprocess
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine } | "
          "ForEach-Object { '{0},\"{1}\"' -f $_.ProcessId, ($_.CommandLine -replace '\"','') }")
    try:
        res = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                             text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        return []
    own = {os.getpid(), os.getppid()}
    return parse_friday_pids(res.stdout, own)


def stop_pids(pids: list[int]) -> None:
    """Stop those processes and everything they started (their wake-word helper, for example)."""
    import subprocess
    for pid in pids:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


_instance_handle = None


def single_instance(name: str = "Friday.SingleInstance") -> bool:
    """True for the first Friday in this Windows session, False if one is already running.
    (Several copies would all hear "Friday", all open sessions and fight over the mouse.)"""
    global _instance_handle
    k = kernel32
    k.CreateMutexW.restype = wt.HANDLE
    h = k.CreateMutexW(None, False, "Local\\" + name)
    if not h:
        return True                                # could not tell: do not block the user
    if ctypes.get_last_error() == 183 or k.GetLastError() == 183:    # ERROR_ALREADY_EXISTS
        k.CloseHandle(h)
        return False
    _instance_handle = h
    return True
