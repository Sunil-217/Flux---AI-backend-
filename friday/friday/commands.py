"""Command language the model uses through the single `computer(commands)` tool.

Coordinates are on a 0-1000 grid over the screenshot. One command per line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

REFERENCE = """\
open APP                 open or activate an app by name (e.g. open Notepad)
url ADDRESS              in the frontmost browser: focus the address bar, type ADDRESS, press Enter
move X,Y [SPEED]         move the pointer; SPEED is fast, balanced (default) or deliberate
click [BUTTON] [N]       click where the pointer is; BUTTON is left (default), right or middle
click X,Y [BUTTON] [N]   move there, then click (also doubleclick X,Y and rightclick X,Y)
drag X1,Y1 X2,Y2         press at the first point, move, release at the second
hold KEY|BUTTON          hold a key (shift, ctrl, alt) or a mouse button; release lets go
release                  release everything held
scroll X,Y DIR [N]       DIR is up, down, left or right; N notches (default 5)
type TEXT                type one line of text
press KEYS [N]           a key or shortcut, N repeats: enter tab esc space backspace delete up down left right
                         home end pageup pagedown f1-f12 a-z 0-9, combos like ctrl+l, alt+tab, win+d
wait MS                  wait up to 5000 milliseconds
confirm MS X,Y TEXT      before a risky step: ask the user for approval within MS (1000-30000); timeout = denied
zoom X1,Y1 X2,Y2        get a sharp close-up of that area with the next screenshot (small text, tiny rows or icons); changes nothing
rect X1,Y1 X2,Y2        draw a rectangle on the screen overlay (points things out; changes nothing)
circle X,Y [R]          draw a circle, R = radius on the 0-1000 grid (default 40)
line X1,Y1 X2,Y2        draw a line
arrow X1,Y1 X2,Y2       draw an arrow pointing at the second point
label X,Y TEXT          write a short note at that point
clear                   remove all drawings
say TEXT                a short message shown to the user
done TEXT                the task is complete; TEXT is the answer or summary
"""

SPEEDS = {"fast": 4500.0, "balanced": 1900.0, "deliberate": 800.0}
SPEED_FACTORS = {"slow": 0.6, "balanced": 1.8, "fast": 3.2}
BUTTONS = {"left", "right", "middle"}
DIRECTIONS = {"up", "down", "left", "right"}
DRAW = {"rect", "circle", "line", "arrow", "label", "clear"}
UNSUPPORTED = {"display", "screen"}


@dataclass
class Command:
    kind: str
    x: float | None = None
    y: float | None = None
    x2: float | None = None
    y2: float | None = None
    button: str = "left"
    count: int = 1
    text: str = ""
    keys: list[str] = field(default_factory=list)
    direction: str = ""
    ms: int = 0
    speed: float = SPEEDS["balanced"]
    raw: str = ""

    @property
    def touches_desktop(self) -> bool:
        return self.kind in {"open", "url", "move", "click", "drag", "scroll", "type", "press", "hold", "release"}


class CommandError(Exception):
    pass


_NUM = r"[+-]?\d+(?:\.\d+)?"
_COORD = re.compile(rf"^\(?\s*({_NUM})\s*[, ]\s*({_NUM})\s*\)?$")


def _coord(token: str) -> tuple[float, float] | None:
    m = _COORD.match(token.strip())
    if not m:
        return None
    x, y = float(m.group(1)), float(m.group(2))
    return x, y


def _grid(v: float) -> float:
    if not 0 <= v <= 1000:
        raise CommandError(f"coordinate {v:g} is outside the 0-1000 grid")
    return v


def split_lines(commands: str) -> list[str]:
    """Models sometimes write a literal backslash-n instead of a newline."""
    text = commands
    if "\n" not in text and "\\n" in text:
        text = text.replace("\\n", "\n")
    return text.splitlines()


def parse(raw: str) -> Command | None:
    """Parse one line. None for blank lines and code fences; raises CommandError."""
    line = raw.strip()
    if not line or line.startswith("```"):
        return None
    for prefix in ("- ", "* ", "> "):
        if line.startswith(prefix):
            line = line[2:].strip()
    line = re.sub(r"^\d+[.)]\s+", "", line)
    if line.startswith("#") or line.startswith("//"):
        return Command("ignored", raw=raw)
    line = re.sub(r"^(move|scroll|sleep|wait)(?=[-+\d])", r"\1 ", line, flags=re.I)

    name, _, rest = line.partition(" ")
    if ":" in name and " " not in line.split(":")[0]:
        name, _, rest = line.partition(":")
    name = name.lower().strip()
    rest = rest.strip()
    cmd = Command(name, raw=raw)

    if name in UNSUPPORTED:
        return Command("ignored", raw=raw, text=f"{name} is not supported on Windows")

    if name == "open":
        if not rest:
            raise CommandError("open needs an app name")
        cmd.text = rest
    elif name in ("url", "goto", "navigate"):
        cmd.kind = "url"
        if not re.match(r"^https?://\S+$", rest, re.I):
            raise CommandError("url needs a full http:// or https:// address")
        cmd.text = rest
    elif name in ("move", "hover"):
        cmd.kind = "move"
        words = rest.split()
        speed = None
        if words and (words[-1].lower() in SPEEDS):
            speed = SPEEDS[words.pop().lower()]
        c = _coord(" ".join(words))
        if not c:
            raise CommandError("move needs X,Y")
        cmd.x, cmd.y = _grid(c[0]), _grid(c[1])
        if speed:
            cmd.speed = speed
    elif name in ("click", "doubleclick", "rightclick", "middleclick", "tap"):
        cmd.kind = "click"
        if name == "doubleclick":
            cmd.count = 2
        if name == "rightclick":
            cmd.button = "right"
        if name == "middleclick":
            cmd.button = "middle"
        # Models write this many ways: "click 300,655", "click left 300, 655 2", "click double 300 655", "click x2 (300,655)".
        low = re.sub(r"\bx(\d)\b", r"\1", rest.lower().replace("(", " ").replace(")", " ").replace(",", " "))
        nums: list[float] = []
        for w in low.split():
            if re.fullmatch(_NUM, w):
                nums.append(float(w))
            elif w in BUTTONS:
                cmd.button = w
            elif w in ("double", "dbl", "twice", "doubleclick"):
                cmd.count = 2
            elif w == "triple":
                cmd.count = 3
            elif w in ("single", "once"):
                cmd.count = 1
            elif w in ("at", "on", "to", "the", "button", "mouse", "click"):
                continue
            else:
                raise CommandError(f"click: unexpected '{w}'")
        if len(nums) == 1:
            cmd.count = max(1, min(int(nums[0]), 5))
        elif len(nums) == 2:
            cmd.x, cmd.y = _grid(nums[0]), _grid(nums[1])
        elif len(nums) == 3:
            if nums[0] <= 5 and nums[1] > 5:                 # "click 2 300 655": count first
                cmd.count = max(1, int(nums[0]))
                cmd.x, cmd.y = _grid(nums[1]), _grid(nums[2])
            else:                                            # "click 300 655 2": count last
                cmd.x, cmd.y = _grid(nums[0]), _grid(nums[1])
                cmd.count = max(1, min(int(nums[2]), 5))
        elif len(nums) > 3:
            raise CommandError("click takes X,Y and an optional count")
    elif name in ("rect", "line", "arrow", "zoom"):
        nums = re.findall(_NUM, rest)
        if len(nums) != 4:
            raise CommandError(f"{name} needs X1,Y1 X2,Y2")
        cmd.x, cmd.y, cmd.x2, cmd.y2 = (_grid(float(v)) for v in nums)
    elif name == "circle":
        nums = re.findall(_NUM, rest)
        if len(nums) not in (2, 3):
            raise CommandError("circle needs X,Y [RADIUS]")
        cmd.x, cmd.y = _grid(float(nums[0])), _grid(float(nums[1]))
        cmd.count = max(5, min(int(float(nums[2])) if len(nums) == 3 else 40, 500))
    elif name == "label":
        m = re.match(rf"^\(?({_NUM})\s*[, ]\s*({_NUM})\)?\s+(.+)$", rest)
        if not m:
            raise CommandError("label needs X,Y TEXT")
        cmd.x, cmd.y = _grid(float(m.group(1))), _grid(float(m.group(2)))
        cmd.text = m.group(3).strip()[:80]
    elif name == "clear":
        pass
    elif name == "drag":
        nums = re.findall(_NUM, rest)
        if len(nums) != 4:
            raise CommandError("drag needs X1,Y1 X2,Y2")
        a = [float(n) for n in nums]
        cmd.x, cmd.y, cmd.x2, cmd.y2 = (_grid(v) for v in a)
    elif name == "scroll":
        words = rest.split()
        if len(words) >= 2 and words[1].lower() in DIRECTIONS and _coord(words[0]):
            pass
        m = re.match(rf"^\(?({_NUM})\s*[, ]\s*({_NUM})\)?\s+(up|down|left|right)(?:\s+(\d+))?$", rest, re.I)
        if m:
            cmd.x, cmd.y = _grid(float(m.group(1))), _grid(float(m.group(2)))
            cmd.direction = m.group(3).lower()
            cmd.count = max(1, min(int(m.group(4) or 5), 30))
        else:
            m = re.match(rf"^({_NUM})(?:\s*,\s*({_NUM}))?$", rest)
            if not m:
                raise CommandError("scroll needs X,Y up|down|left|right [N]")
            dy = float(m.group(1))
            dx = float(m.group(2) or 0)
            if abs(dy) >= abs(dx):
                cmd.direction = "down" if dy > 0 else "up"
                cmd.count = max(1, min(round(abs(dy) / 100) or 1, 30))
            else:
                cmd.direction = "right" if dx > 0 else "left"
                cmd.count = max(1, min(round(abs(dx) / 100) or 1, 30))
    elif name in ("type", "text"):
        cmd.kind = "type"
        if not rest:
            raise CommandError("type needs text")
        cmd.text = rest
    elif name in ("press", "key", "hotkey"):
        cmd.kind = "press"
        words = rest.split()
        if words and words[-1].isdigit() and len(words) > 1:
            cmd.count = max(1, min(int(words.pop()), 30))
        if not words:
            raise CommandError("press needs a key")
        cmd.keys = [k for k in re.split(r"\s*\+\s*", "+".join(words).replace(" ", "+")) if k]
        if not cmd.keys:
            raise CommandError("press needs a key")
    elif name == "hold":
        if not rest:
            raise CommandError("hold needs a key or button")
        cmd.text = rest.strip().lower()
    elif name == "release":
        if rest:
            raise CommandError("release takes no arguments")
    elif name in ("wait", "sleep"):
        cmd.kind = "wait"
        m = re.match(r"^(\d+)", rest)
        if not m:
            raise CommandError("wait needs milliseconds")
        cmd.ms = min(int(m.group(1)), 5000)
    elif name == "confirm":
        m = re.match(rf"^(\d+)\s+\(?({_NUM})\s*[, ]\s*({_NUM})\)?\s*(.*)$", rest)
        if not m:
            raise CommandError("confirm needs MS X,Y TEXT")
        cmd.ms = max(1000, min(int(m.group(1)), 30000))
        cmd.x, cmd.y = _grid(float(m.group(2))), _grid(float(m.group(3)))
        cmd.text = m.group(4).strip() or "Approve the next action?"
    elif name == "say":
        cmd.text = rest
    elif name in ("done", "finish"):
        cmd.kind = "done"
        cmd.text = rest
    else:
        raise CommandError(f"unknown command '{name}'")
    return cmd


def parse_all(commands: str) -> list[tuple[str, Command | None, str | None]]:
    """(line, command, error) for every non-empty line."""
    out = []
    for line in split_lines(commands):
        try:
            cmd = parse(line)
        except CommandError as e:
            out.append((line, None, str(e)))
            continue
        if cmd is not None:
            out.append((line, cmd, None))
    return out


def describe(c: Command) -> str:
    """Human-readable step text for the live step list."""
    k = c.kind
    if k == "open":
        return f"Open {c.text}"
    if k == "url":
        return f"Go to {c.text[:60]}"
    if k == "move":
        return f"Move pointer to ({c.x:.0f}, {c.y:.0f})"
    if k == "click":
        verb = {1: "Click", 2: "Double-click"}.get(c.count, f"Click ×{c.count}")
        if c.button != "left":
            verb = f"{c.button.capitalize()}-click"
        return f"{verb} at ({c.x:.0f}, {c.y:.0f})" if c.x is not None else f"{verb} here"
    if k == "zoom":
        return "Zoom in"
    if k in ("rect", "line", "arrow"):
        return f"Draw {k}"
    if k == "circle":
        return "Draw circle"
    if k == "label":
        return f"Note: {c.text[:40]}"
    if k == "clear":
        return "Clear drawings"
    if k == "drag":
        return f"Drag ({c.x:.0f}, {c.y:.0f}) → ({c.x2:.0f}, {c.y2:.0f})"
    if k == "scroll":
        return f"Scroll {c.direction}" + (f" ×{c.count}" if c.count != 1 else "")
    if k == "type":
        t = c.text if len(c.text) <= 48 else c.text[:45] + "…"
        return f"Type “{t}”"
    if k == "press":
        keys = "+".join(x.capitalize() if len(x) > 1 else x.upper() for x in c.keys)
        return f"Press {keys}" + (f" ×{c.count}" if c.count != 1 else "")
    if k == "hold":
        return f"Hold {c.text}"
    if k == "release":
        return "Release held keys"
    if k == "wait":
        return f"Wait {c.ms} ms"
    if k == "confirm":
        return "Ask for your approval"
    if k == "say":
        return "Say: " + c.text[:60]
    if k == "done":
        return "Finish"
    return k
