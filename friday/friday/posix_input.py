"""Mouse and keyboard on macOS and Linux (X11) through pynput. Same behaviour as the Windows InputDriver: it only
replaces the calls that talk to the operating system, so takeover detection and held-key tracking are shared.

macOS asks for Accessibility permission for the program that runs Friday (System Settings > Privacy & Security).
"""
from __future__ import annotations

import time

from . import inputs, winutil

ALIASES = {"ctrl": "ctrl", "control": "ctrl", "cmd": "cmd", "command": "cmd", "win": "cmd", "windows": "cmd",
           "super": "cmd", "meta": "cmd", "shift": "shift", "alt": "alt", "option": "alt", "enter": "enter",
           "return": "enter", "tab": "tab", "esc": "esc", "escape": "esc", "space": "space", "backspace": "backspace",
           "delete": "delete", "del": "delete", "forwarddelete": "delete", "insert": "insert", "left": "left",
           "up": "up", "right": "right", "down": "down", "home": "home", "end": "end", "pageup": "page_up",
           "pagedown": "page_down", "capslock": "caps_lock", "printscreen": "print_screen",
           **{f"f{i}": f"f{i}" for i in range(1, 13)}}


class PosixInputDriver(inputs.InputDriver):
    def __init__(self) -> None:
        super().__init__()
        from pynput import keyboard, mouse
        self._kb, self._mouse = keyboard.Controller(), mouse.Controller()
        self._Key, self._Button = keyboard.Key, mouse.Button

    def position(self) -> tuple[int, int]:
        x, y = self._mouse.position
        return int(x), int(y)

    def _warp(self, x: int, y: int) -> None:
        self._mouse.position = (x, y)

    def _key_for(self, name: str):
        n = name.lower().strip()
        if n in ALIASES:
            key = getattr(self._Key, ALIASES[n], None)       # some keys do not exist on every OS (insert on macOS)
            if key is not None:
                return key
        if len(n) == 1:
            return n
        raise inputs.InputError(f"unknown key '{name}'")

    def click(self, button: str = "left", count: int = 1) -> None:
        self.check()
        self._mouse.click(getattr(self._Button, button), count)
        time.sleep(0.06)

    def drag(self, x1: int, y1: int, x2: int, y2: int, speed: float = 1200.0) -> None:
        self.move(x1, y1)
        self._mouse.press(self._Button.left)
        try:
            time.sleep(0.08)
            self.move(x2, y2, speed)
            time.sleep(0.08)
        finally:
            self._mouse.release(self._Button.left)

    def scroll(self, direction: str, notches: int) -> None:
        dx, dy = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}[direction]
        for _ in range(notches):
            self.check()
            self._mouse.scroll(dx, dy)
            time.sleep(0.03)

    def type_text(self, text: str) -> None:
        window = winutil.foreground()
        for n, ch in enumerate(text):
            self.check()
            if ch in "\r\n":
                raise inputs.InputError("type takes one line; use press enter for a line break")
            if n and n % 8 == 0:                              # asking the OS is slow here, so not before every letter
                now = winutil.foreground()
                if window and now and now.hwnd != window.hwnd:
                    raise inputs.InputError(f"Another window came to the front while typing. Only {text[:n]!r} was typed. "
                                            "Go back to the right window and check the field before typing the rest.")
            self._kb.type(ch)
            time.sleep(0.012)

    def press(self, keys: list[str], count: int = 1) -> None:
        resolved = [self._key_for(k) for k in keys]
        for _ in range(count):
            self.check()
            down = []
            try:
                for k in resolved:
                    self._kb.press(k)
                    down.append(k)
            finally:
                for k in reversed(down):
                    self._kb.release(k)
            time.sleep(0.05)

    def hold(self, what: str) -> None:
        if what in inputs.MOUSE_DOWN:
            self._mouse.press(getattr(self._Button, what))
            self.held_buttons.add(what)
        else:
            self._kb.press(self._key_for(what))
            self.held_keys.add(what)

    def release_all(self) -> None:
        for name in list(self.held_keys):
            self._kb.release(self._key_for(name))
        for b in list(self.held_buttons):
            self._mouse.release(getattr(self._Button, b))
        self.held_keys.clear()
        self.held_buttons.clear()

    def describe_held(self) -> str:
        return ", ".join(sorted(self.held_keys) + sorted(self.held_buttons)) or "nothing"
