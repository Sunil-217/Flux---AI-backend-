"""Thin Win32 helpers: DPI, foreground/under-pointer windows, capture exclusion, app launching."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import time
from dataclasses import dataclass
from pathlib import Path

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32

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
        if "-m friday" in cmd or "friday\\__main__" in cmd.replace("/", "\\"):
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
    k = ctypes.windll.kernel32
    k.CreateMutexW.restype = wt.HANDLE
    h = k.CreateMutexW(None, False, "Local\\" + name)
    if not h:
        return True                                # could not tell: do not block the user
    if ctypes.get_last_error() == 183 or k.GetLastError() == 183:    # ERROR_ALREADY_EXISTS
        k.CloseHandle(h)
        return False
    _instance_handle = h
    return True
