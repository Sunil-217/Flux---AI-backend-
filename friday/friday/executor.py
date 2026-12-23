"""Runs a batch of command lines in order. The first failure skips the rest and releases held input."""
from __future__ import annotations

import asyncio
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import commands, safety, screen, winutil
from .commands import Command, CommandError
from .inputs import InputDriver, InputError, Interrupted

ConfirmFn = Callable[[str, int], Awaitable[bool]]

TARGET_CHANGED = 14.0  # mean gray difference around a click target that means "the screen moved"


class ActionError(Exception):
    pass


@dataclass
class BatchResult:
    lines: list[str] = field(default_factory=list)
    done_text: str | None = None
    failed: bool = False
    interrupted: bool = False
    touched_desktop: bool = False
    last_point: tuple[float, float] | None = None   # grid point of the last pointer action
    ran: list[str] = field(default_factory=list)
    zoom: tuple[float, float, float, float] | None = None   # grid rectangle the model asked to see close up

    @property
    def text(self) -> str:
        return "\n".join(self.lines) if self.lines else "(no commands)"


class Executor:
    def __init__(self, input_driver: InputDriver | None = None, capture_fn=None,
                 strict_clicks: bool = False) -> None:
        self.input = input_driver or InputDriver()
        self.capture_fn = capture_fn or screen.capture
        self.strict_clicks = strict_clicks
        self.on_confirm: ConfirmFn | None = None
        self.on_say: Callable[[str], None] = lambda s: None
        self.on_draw: Callable[[str, list, str, int], None] = lambda kind, pts, text, r: None  # physical px
        self.on_status: Callable[[str], None] = lambda s: None
        self.on_pointer: Callable[[int, int, str], None] = lambda x, y, kind: None  # physical px; kind: move|click
        self.on_step: Callable[[str, str], None] = lambda text, state: None        # state: running|ok|failed|skipped
        self.paused = False
        self.speed_factor = 1.0
        self._approved = False
        self.target: int | None = None   # hwnd the task started in; focus is restored to it
        self.pixel_scale = 1.0

    def reset(self) -> None:
        self.input.cancel.clear()
        getattr(self.input, "arm", lambda: None)()
        self._approved = False

    def interrupt(self) -> None:
        self.input.cancel.set()

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        getattr(self.input, "forgive", lambda: None)()
        self.paused = False

    async def _wait_if_paused(self) -> None:
        while self.paused:
            if self.input.cancel.is_set():
                raise Interrupted("stopped")
            await asyncio.sleep(0.05)

    # ------------------------------------------------------------------------------------
    async def run_batch(self, text: str, seen: screen.Frame) -> BatchResult:
        out = BatchResult()
        self._approved = False
        parsed = commands.parse_all(text)
        stop = False
        for line, cmd, err in parsed:
            label = line.strip()
            step = commands.describe(cmd) if cmd is not None else label
            if stop:
                out.lines.append(f"- skipped: {label}")
                if cmd is not None and cmd.kind != "ignored":
                    self.on_step(step, "skipped")
                continue
            if err or cmd is None:
                out.lines.append(f"✗ {label}: {err}")
                self.on_step(label, "failed")
                out.failed = stop = True
                continue
            if cmd.kind == "ignored":
                out.lines.append(f"- ignored: {label}" + (f" ({cmd.text})" if cmd.text else ""))
                continue
            try:
                await self._wait_if_paused()
                self.on_step(step, "running")
                if cmd.touches_desktop and cmd.kind != "release":
                    current = await self._thread(self.capture_fn)
                    if current.geometry != seen.geometry:
                        raise ActionError("Display layout changed. Inspect a fresh screenshot before acting.")
                await self._run_one(cmd, seen, out)
                out.lines.append(f"✓ {label}")
                out.ran.append(cmd.kind)
                self.on_step(step, "ok")
                if cmd.touches_desktop:
                    out.touched_desktop = True
                if cmd.kind == "done":
                    stop = True
            except Interrupted as e:
                out.lines.append(f"✗ {label}: interrupted ({e})")
                self.on_step(step, "failed")
                out.failed = out.interrupted = stop = True
            except (ActionError, InputError, CommandError, FileNotFoundError, screen.CaptureError) as e:
                out.lines.append(f"✗ {label}: {e}")
                self.on_step(step, "failed")
                out.failed = stop = True
        if out.failed:
            self.input.release_all()
        self._approved = False
        return out

    # ------------------------------------------------------------------------------------
    MIN_APPROVAL_MS = 30000

    async def _ask(self, text: str, ms: int = 15000) -> bool:
        if self.on_confirm is None:
            return False
        if self.input.cancel.is_set():
            raise Interrupted("stopped")
        # A person needs time to look over, find the window and click: never give less than MIN_APPROVAL_MS.
        return await self.on_confirm(text, max(ms, self.MIN_APPROVAL_MS))

    async def _approve(self, why: str) -> None:
        """Approval for a risky step. A prior `confirm` in this batch covers exactly one step."""
        if self._approved:
            self._approved = False
            return
        if not await self._ask(why):
            raise ActionError("Approval declined or expired. Do not retry without new instructions from the user.")

    async def _thread(self, fn, *args):
        return await asyncio.to_thread(fn, *args)

    def _px(self, seen: screen.Frame, gx: float, gy: float) -> tuple[int, int]:
        return seen.to_pixels(gx, gy)

    def _guard_target(self, seen: screen.Frame, gx: float, gy: float, px: int, py: int) -> safety.Probe:
        with winutil.see_through((px, py)):
            w = winutil.window_at(px, py)
            if w and w.pid == winutil.OWN_PID:
                raise ActionError("That is Friday's own window. Work in the other app, or press alt+tab to reach it.")
            fut = safety.probe_async(px, py)     # the UI Automation lookup runs while we re-capture the screen
            now = self.capture_fn()
            if screen.change(seen, now, around=(gx, gy), radius=36) > TARGET_CHANGED:
                raise ActionError("The screen changed near that target since your last screenshot. Look at the new one.")
            return safety.probe_result(fut)

    @staticmethod
    def _through(points: tuple, fn, *args) -> None:
        """Run a mouse action with Friday's own floating panels out of the way at those points."""
        with winutil.see_through(*points):
            fn(*args)

    async def _run_one(self, c: Command, seen: screen.Frame, out: BatchResult) -> None:
        k = c.kind
        inp = self.input
        if k == "wait":
            end = time.monotonic() + c.ms / 1000
            while time.monotonic() < end:
                inp.check()
                await asyncio.sleep(0.05)
        elif k in commands.DRAW:
            if k == "clear":
                self.on_draw("clear", [], "", 0)
            else:
                pts = [self._px(seen, c.x, c.y)]
                if c.x2 is not None:
                    pts.append(self._px(seen, c.x2, c.y2))
                r = 0
                if k == "circle":
                    a, b = self._px(seen, c.x, c.y), self._px(seen, min(c.x + c.count, 1000), c.y)
                    r = max(8, abs(b[0] - a[0]) or abs(self._px(seen, max(c.x - c.count, 0), c.y)[0] - a[0]))
                self.on_draw(k, pts, c.text, r)
        elif k == "zoom":
            out.zoom = (min(c.x, c.x2), min(c.y, c.y2), max(c.x, c.x2), max(c.y, c.y2))
        elif k == "say":
            self.on_say(c.text)
        elif k == "done":
            out.done_text = c.text or "Done."
        elif k == "confirm":
            if not await self._ask(c.text, c.ms):
                raise ActionError("Approval declined or expired. Do not retry without new instructions from the user.")
            self._approved = True
        elif k == "open":
            self.on_status(f"Opening {c.text}")
            low = c.text.lower().removesuffix(".exe")
            if low in winutil.SHELLS or low in ("powershell", "terminal", "command prompt"):
                await self._approve(f"Open a command shell ({c.text})?")
            await self._thread(self._open, c.text)
        elif k == "url":
            fg = winutil.foreground()
            if not fg or not safety.is_browser(fg.exe):
                # No browser in front: open the address in the default browser instead of failing a round trip.
                if not re.match(r"^https?://", c.text.strip(), re.I):
                    raise ActionError("url needs a full http:// or https:// address.")
                self.on_status("Opening address")
                await self._thread(self._open_url_default, c.text.strip())
                return
            self.on_status("Opening address")
            await self._thread(inp.press, ["cmd" if sys.platform == "darwin" else "ctrl", "l"], 1)
            await asyncio.sleep(0.15)
            await self._thread(inp.type_text, c.text)
            await asyncio.sleep(0.1)
            await self._thread(inp.press, ["enter"], 1)
        elif k == "move":
            px, py = self._px(seen, c.x, c.y)
            self.on_status("Moving")
            self.on_pointer(px, py, "move")
            await self._thread(inp.move, px, py, c.speed * self.speed_factor)
            out.last_point = (c.x, c.y)
        elif k == "click":
            await self._click(c, seen, out)
        elif k == "drag":
            p1, p2 = self._px(seen, c.x, c.y), self._px(seen, c.x2, c.y2)
            with winutil.see_through(p1, p2):
                for p in (p1, p2):
                    w = winutil.window_at(*p)
                    if w and w.pid == winutil.OWN_PID:
                        raise ActionError("That is Friday's own window.")
            self.on_status("Dragging")
            self.on_pointer(p1[0], p1[1], "move")
            await self._thread(self._through, (p1, p2), inp.drag, p1[0], p1[1], p2[0], p2[1], 1200.0 * self.speed_factor)
            self.on_pointer(p2[0], p2[1], "move")
            out.last_point = (c.x2, c.y2)
        elif k == "scroll":
            if c.x is not None:
                px, py = self._px(seen, c.x, c.y)
                await self._thread(inp.move, px, py, 3000.0)
                out.last_point = (c.x, c.y)
            self.on_status("Scrolling")
            await self._thread(self._through, (inp.position(),), inp.scroll, c.direction, c.count)
        elif k == "type":
            await self._type(c)
        elif k == "press":
            fg = winutil.foreground()
            if fg and fg.pid == winutil.OWN_PID:
                raise ActionError("Friday's own window has focus. Click the target app first.")
            if safety.risky_shortcut(c.keys, fg.exe if fg else "", fg.title if fg else ""):
                where = f" in {fg.title or fg.exe}" if fg else ""
                await self._approve(f"Press {'+'.join(c.keys)}{where}?")
            self.on_status("Pressing " + "+".join(c.keys))
            esc = [x.lower() for x in c.keys] in (["esc"], ["escape"])
            self.pressing_escape = esc
            try:
                await self._thread(inp.press, c.keys, c.count)
            finally:
                self.pressing_escape = False
        elif k == "hold":
            await self._thread(inp.hold, c.text)
        elif k == "release":
            await self._thread(inp.release_all)
        else:
            raise ActionError(f"unsupported command {k}")

    pressing_escape = False

    def _open_url_default(self, url: str) -> None:
        import webbrowser
        webbrowser.open(url, new=0)
        for _ in range(50):                  # wait (up to 5 s) for a browser window to come to the front
            time.sleep(0.1)
            self.input.check()
            now = winutil.foreground()
            if now and safety.is_browser(now.exe):
                break
        for _ in range(8):                   # let the page start loading before the next command
            time.sleep(0.1)
            self.input.check()

    def _open(self, name: str) -> None:
        winutil.launch(name)
        before = winutil.foreground()
        for _ in range(30):
            time.sleep(0.1)
            self.input.check()
            now = winutil.foreground()
            if now and before and now.hwnd != before.hwnd and now.pid != winutil.OWN_PID:
                # The window is in front, but the app may still be loading its content (Calculator, Office): keys
                # sent in the same batch would be lost. A short pause makes "open X / type ..." safe in one batch.
                for _ in range(6):
                    time.sleep(0.1)
                    self.input.check()
                return

    async def _click(self, c: Command, seen: screen.Frame, out: BatchResult) -> None:
        inp = self.input
        if c.x is not None:
            px, py = self._px(seen, c.x, c.y)
            gx, gy = c.x, c.y
        else:
            px, py = inp.position()
            gx, gy = seen.to_grid(px, py)
        probe = await self._thread(self._guard_target, seen, gx, gy, px, py)
        needs = probe.risky or (self.strict_clicks and not probe.known)
        if needs:
            what = f"“{probe.label}”" if probe.label else "an unlabeled control"
            await self._approve(f"Click {what}?")
        self.on_status("Clicking")
        self.on_pointer(px, py, "move")
        if c.x is not None:
            await self._thread(inp.move, px, py, c.speed * self.speed_factor)
        self.on_pointer(px, py, "click")
        await self._thread(self._through, ((px, py),), inp.click, c.button, c.count)
        out.last_point = (gx, gy)

    async def _type(self, c: Command) -> None:
        fg = winutil.foreground()
        if fg and fg.pid == winutil.OWN_PID:
            raise ActionError("Friday's own window has focus. Click the target app first.")
        password = await self._thread(safety.focused_is_password)
        if password:
            raise ActionError("A password field is focused. Ask the user to type it themselves.")
        if password is None:
            # Windows cannot tell us what kind of field this is (browsers, custom editors). Don't dead-end the task:
            # one short approval from the person at the PC, who can see whether it is a password box.
            await self._approve(f"Can't verify this field. Type into {fg.title or fg.exe if fg else 'the focused field'}: {c.text[:80]}")
        elif fg and safety.is_shell(fg.exe):
            await self._approve(f"Type into {fg.title or fg.exe}: {c.text[:80]}")
        self.on_status("Typing")
        await self._thread(self.input.type_text, c.text)
        wrong = await self._thread(safety.typed_wrong, c.text)
        if wrong:
            raise ActionError(f"The text came out wrong. The field ends with {wrong!r}. Correct it, then continue.")
