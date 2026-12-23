"""Mouse and keyboard through SendInput. Blocking; run in a worker thread."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import math
import sys
import threading
import time

# Our own handle. ctypes.windll is shared by the whole process, and pynput and uiautomation set their argument types on it:
# once Friday's hotkeys were on, every typed character failed with "argument 1: TypeError: wrong type".
user32 = ctypes.WinDLL("user32") if sys.platform == "win32" else None
ULONG_PTR = ctypes.c_size_t

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 1, 2, 4
MOUSE_DOWN = {"left": 0x0002, "right": 0x0008, "middle": 0x0020}
MOUSE_UP = {"left": 0x0004, "right": 0x0010, "middle": 0x0040}
WHEEL, HWHEEL = 0x0800, 0x1000


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wt.DWORD), ("u", _U)]


if user32:
    user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]

VK = {"ctrl": 0x11, "control": 0x11, "cmd": 0x11, "command": 0x11, "shift": 0x10, "alt": 0x12, "option": 0x12,
      "win": 0x5B, "windows": 0x5B, "super": 0x5B, "meta": 0x5B,
      "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
      "backspace": 0x08, "delete": 0x2E, "del": 0x2E, "forwarddelete": 0x2E, "insert": 0x2D,
      "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
      "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
      "capslock": 0x14, "printscreen": 0x2C}
VK.update({f"f{i}": 0x6F + i for i in range(1, 13)})
EXTENDED = {0x25, 0x26, 0x27, 0x28, 0x24, 0x23, 0x21, 0x22, 0x2E, 0x2D, 0x5B}
MODIFIERS = {0x11, 0x10, 0x12, 0x5B}


class InputError(Exception):
    pass


class Interrupted(Exception):
    """The user moved the mouse or typed, pressed Stop, or sent a new instruction."""


def vk_for(name: str) -> int:
    n = name.lower().strip()
    if n in VK:
        return VK[n]
    if len(n) == 1:
        if n.isalnum() and n.isascii():
            return ord(n.upper())
        r = user32.VkKeyScanW(ord(n))
        if r != -1 and (r & 0xFF) != 0xFF:
            return r & 0xFF
    raise InputError(f"unknown key '{name}'")


def _send(*inputs: INPUT) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    if user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)) != len(inputs):
        raise InputError("Windows blocked the input (a higher-privilege window is in front?)")


def _key(vk: int, up: bool) -> INPUT:
    flags = (KEYEVENTF_KEYUP if up else 0) | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED else 0)
    return INPUT(INPUT_KEYBOARD, ki=KEYBDINPUT(vk, user32.MapVirtualKeyW(vk, 0), flags, 0, 0))


def _mouse(flags: int, data: int = 0) -> INPUT:
    return INPUT(INPUT_MOUSE, mi=MOUSEINPUT(0, 0, data & 0xFFFFFFFF, flags, 0, 0))


class InputDriver:
    """Moves the real cursor. If the user grabs the mouse mid-action, raises Interrupted."""

    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.held_keys: set[int] = set()
        self.held_buttons: set[str] = set()
        self._expected: tuple[int, int] | None = None

    # -- bookkeeping ----------------------------------------------------------------------
    # A person taking over moves the mouse continuously or far. Mice, touchpads and drivers also emit single
    # 10-25 px blips while we move the cursor (seen on a PC nobody was touching: 11 of 40 moves), so a lone small
    # deviation is put back and ignored; only repeated or large ones count as the user grabbing the mouse.
    BLIP_PX = 12
    GRAB_PX = 90
    GRAB_COUNT = 3
    GRAB_WINDOW = 0.6

    # The keyboard counts as taking over too. `typed_at` is set by the hotkey listener for real key presses only
    # (never the ones Friday sends); keys pressed before the current batch was armed do not count.
    typed_at = 0.0
    armed_at = 0.0

    def user_typed(self) -> None:
        self.typed_at = time.monotonic()

    def arm(self) -> None:
        self.armed_at = time.monotonic()

    def check(self) -> None:
        if self.cancel.is_set():
            raise Interrupted("stopped")
        if self.typed_at > self.armed_at:
            raise Interrupted("you used the keyboard")
        if self._expected is None:
            return
        x, y = self.position()
        off = max(abs(x - self._expected[0]), abs(y - self._expected[1]))
        if off <= self.BLIP_PX:
            return
        now = time.monotonic()
        self._blips = [t for t in getattr(self, "_blips", []) if now - t < self.GRAB_WINDOW] + [now]
        if off > self.GRAB_PX or len(self._blips) >= self.GRAB_COUNT:
            exp, self._expected = self._expected, None
            self._blips = []
            raise Interrupted(f"you moved the mouse (expected {exp}, now {(x, y)})")
        self._warp(*self._expected)                   # a blip: put the cursor back and carry on

    def forgive(self) -> None:
        """Forget where we last put the cursor (after a pause, the user may have moved it)."""
        self._expected = None
        self.arm()

    def position(self) -> tuple[int, int]:
        p = wt.POINT()
        user32.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def _warp(self, x: int, y: int) -> None:
        user32.SetCursorPos(int(x), int(y))

    def _set(self, x: int, y: int) -> None:
        self._warp(int(x), int(y))
        self._expected = (int(x), int(y))

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.check()
            time.sleep(min(left, 0.02))

    # -- mouse -----------------------------------------------------------------------------
    def move(self, x: int, y: int, speed: float = 1900.0) -> None:
        x0, y0 = self.position()
        if self._expected is None:
            self._expected = (x0, y0)
        dist = math.hypot(x - x0, y - y0)
        steps = max(1, min(int(dist / max(speed, 1) * 120), 90))
        for i in range(1, steps + 1):
            self.check()
            t = i / steps
            t = t * t * (3 - 2 * t)  # ease in/out
            self._set(round(x0 + (x - x0) * t), round(y0 + (y - y0) * t))
            time.sleep(1 / 120)
        self._set(x, y)

    def click(self, button: str = "left", count: int = 1) -> None:
        for _ in range(count):
            self.check()
            _send(_mouse(MOUSE_DOWN[button]))
            time.sleep(0.03)
            _send(_mouse(MOUSE_UP[button]))
            time.sleep(0.06)

    def drag(self, x1: int, y1: int, x2: int, y2: int, speed: float = 1200.0) -> None:
        self.move(x1, y1)
        _send(_mouse(MOUSE_DOWN["left"]))
        self.held_buttons.add("left")
        try:
            time.sleep(0.08)
            self.move(x2, y2, speed)
            time.sleep(0.08)
        finally:
            _send(_mouse(MOUSE_UP["left"]))
            self.held_buttons.discard("left")

    def scroll(self, direction: str, notches: int) -> None:
        for _ in range(notches):
            self.check()
            if direction in ("up", "down"):
                _send(_mouse(WHEEL, 120 if direction == "up" else -120))
            else:
                _send(_mouse(HWHEEL, 120 if direction == "right" else -120))
            time.sleep(0.03)

    # -- keyboard --------------------------------------------------------------------------
    def type_text(self, text: str) -> None:
        """Type one line. Stops if another window comes to the front, so the rest never lands in the wrong place. Characters on the current keyboard layout go out as real key presses (apps such as the new
        Windows 11 Notepad garble fast Unicode packets: "from end" became "rrrrrr dddd"). Anything else
        (Tamil, emoji, AltGr symbols) falls back to Unicode input, slower and one character at a time."""
        window = user32.GetForegroundWindow()
        for n, ch in enumerate(text):
            self.check()
            if user32.GetForegroundWindow() != window:
                raise InputError(f"Another window came to the front while typing. Only {text[:n]!r} was typed. "
                                 "Go back to the right window and check the field before typing the rest.")
            if ch in "\r\n":
                raise InputError("type takes one line; use press enter for a line break")
            r = user32.VkKeyScanW(ord(ch)) if ord(ch) < 0x10000 else -1
            vk, state = (r & 0xFF, (r >> 8) & 0xFF) if r != -1 else (0, 0xFF)
            if vk and not state & 0b110 and not state & 0xF8:       # plain or shifted only (no Ctrl/Alt/AltGr)
                shift = bool(state & 1)
                try:
                    if shift:
                        _send(_key(0x10, False))
                        time.sleep(0.012)       # let the app see Shift as held before the letter arrives
                    _send(_key(vk, False))
                    time.sleep(0.006)
                    _send(_key(vk, True))
                    if shift:
                        time.sleep(0.008)
                finally:
                    if shift:
                        _send(_key(0x10, True))
                time.sleep(0.012)
                continue
            units = ch.encode("utf-16-le")
            for i in range(0, len(units), 2):
                u = int.from_bytes(units[i:i + 2], "little")
                _send(INPUT(INPUT_KEYBOARD, ki=KEYBDINPUT(0, u, KEYEVENTF_UNICODE, 0, 0)))
                time.sleep(0.01)
                _send(INPUT(INPUT_KEYBOARD, ki=KEYBDINPUT(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0)))
            time.sleep(0.03)

    def press(self, keys: list[str], count: int = 1) -> None:
        vks = [vk_for(k) for k in keys]
        mods = [v for v in vks[:-1] if v in MODIFIERS] if len(vks) > 1 else []
        main = [v for v in vks if v not in mods] or vks[-1:]
        for _ in range(count):
            self.check()
            try:
                for m in mods:
                    _send(_key(m, False))
                for k in main:
                    _send(_key(k, False))
                for k in reversed(main):
                    _send(_key(k, True))
            finally:
                for m in reversed(mods):
                    _send(_key(m, True))
            time.sleep(0.05)

    def hold(self, what: str) -> None:
        if what in MOUSE_DOWN:
            _send(_mouse(MOUSE_DOWN[what]))
            self.held_buttons.add(what)
        else:
            vk = vk_for(what)
            _send(_key(vk, False))
            self.held_keys.add(vk)

    def release_all(self) -> None:
        for vk in list(self.held_keys):
            try:
                _send(_key(vk, True))
            except InputError:
                pass
        for b in list(self.held_buttons):
            try:
                _send(_mouse(MOUSE_UP[b]))
            except InputError:
                pass
        self.held_keys.clear()
        self.held_buttons.clear()

    def describe_held(self) -> str:
        names = [n for n, v in VK.items() if v in self.held_keys and n in ("ctrl", "shift", "alt", "win")]
        return ", ".join(sorted(set(names)) + sorted(self.held_buttons)) or "nothing"


if sys.platform != "win32":
    from .posix_input import PosixInputDriver as InputDriver  # noqa: E402,F811
