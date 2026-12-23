"""Local checks for irreversible actions. Heuristic, not a universal classifier: supervise the agent."""
from __future__ import annotations

import concurrent.futures
import sys
from dataclasses import dataclass

from . import winutil

_VERBS = ["send", "delete", "erase", "empty recycle bin", "empty trash", "pay", "buy", "purchase", "allow",
          "grant access", "authorize", "share", "post", "reply all", "subscribe", "place order", "publish",
          "submit", "remove", "uninstall", "format", "transfer", "confirm order", "checkout", "check out",
          "sign out", "log out", "install", "run as administrator", "yes, delete"]
_OTHER = [  # Chinese, Hindi, Tamil, Spanish, French, German: prefix match
    "允许", "授权", "共享", "订阅", "发送", "删除", "永久删除", "清空", "付款", "支付", "购买", "提交", "发布", "转账",
    "भेज", "हटा", "मिटा", "खरीद", "भुगतान", "जमा", "अनुमति", "साझा",
    "அனுப்பு", "நீக்கு", "அழி", "வாங்கு", "செலுத்து", "சமர்ப்பி", "அனுமதி", "பகிர்",
    "enviar", "eliminar", "borrar", "pagar", "comprar", "permitir", "envoyer", "supprimer", "payer", "acheter",
    "autoriser", "senden", "löschen", "bezahlen", "kaufen", "erlauben"]


def risky_label(label: str) -> bool:
    text = label.strip().lower()
    if not text:
        return False
    for verb in _VERBS:
        if text.startswith(verb):
            rest = text[len(verb):]
            if not rest or not rest[0].isalnum():
                return True
    return any(text.startswith(w) for w in _OTHER)


# Enter only edits or calculates here. Everywhere else (browsers, mail/chat, shells, unknown apps) it can submit or send.
ENTER_SAFE_EXES = {"notepad", "mspaint", "wordpad", "winword", "excel", "powerpnt", "code", "notepad++", "sublime_text",
                   "onenote", "calc", "calculatorapp", "win32calc"}


def enter_is_safe(exe: str, title: str = "") -> bool:
    exe = (exe or "").lower()
    if exe in ENTER_SAFE_EXES:
        return True
    return exe == "applicationframehost" and (title or "").lower().startswith("calculator")


def risky_shortcut(keys: list[str], foreground_exe: str = "", title: str = "") -> bool:
    names = {k.lower() for k in keys}
    if names & {"enter", "return"}:
        return not enter_is_safe(foreground_exe, title)
    if sys.platform == "darwin" and "q" in names and names & {"cmd", "command"}:
        return True
    if "f4" in names and "alt" in names:
        return True
    if names & {"win", "windows", "super", "meta"} and "r" in names:
        return True
    if names & {"delete", "del", "forwarddelete", "backspace"}:
        if names & {"ctrl", "cmd", "command", "shift"}:
            return True
        if "delete" in names and foreground_exe == "explorer":
            return True
    return False


@dataclass
class Probe:
    known: bool = False          # a button-like control was identified under the point
    label: str = ""
    risky: bool = False


_BUTTONLIKE = {"ButtonControl", "MenuItemControl", "HyperlinkControl", "SplitButtonControl", "CheckBoxControl",
               "ListItemControl", "TabItemControl"}
_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="uia")


def _probe(x: int, y: int) -> Probe:
    import uiautomation as auto
    with auto.UIAutomationInitializerInThread():
        c = auto.ControlFromPoint(x, y)
        for _ in range(5):
            if c is None:
                break
            if c.ControlTypeName in _BUTTONLIKE:
                label = " / ".join(s for s in (c.Name or "", getattr(c, "HelpText", "") or "") if s)
                return Probe(True, label, risky_label(c.Name or "") or not label)
            c = c.GetParentControl()
    return Probe(False)


def probe_point(x: int, y: int, timeout: float = 0.8) -> Probe:
    """Identify the control at a screen point through UI Automation. Never raises."""
    try:
        return _pool.submit(_probe, x, y).result(timeout)
    except Exception:
        return Probe(False)


def probe_async(x: int, y: int):
    """Start the UI Automation lookup without waiting for it. Collect with probe_result()."""
    return _pool.submit(_probe, x, y)


def probe_result(fut, timeout: float = 0.8) -> Probe:
    try:
        return fut.result(timeout)
    except Exception:
        return Probe(False)


def _focused_password() -> bool | None:
    import uiautomation as auto
    with auto.UIAutomationInitializerInThread():
        c = auto.GetFocusedControl()
        if c is None:
            return None
        value = c.GetPropertyValue(auto.PropertyId.IsPasswordProperty)
        return bool(value) if isinstance(value, (bool, int)) and value in (0, 1) else None


def warm_up() -> None:
    """The first UI Automation call takes about a second. Make it before anyone is waiting for it."""
    focused_is_password(10.0)


def focused_is_password(timeout: float = 3.0) -> bool | None:
    """True/False when known; None when UI Automation cannot verify the field. Normally answers in a few ms; an app that is
    still opening can take a second or two, and waiting is better than asking the user about an ordinary text box."""
    try:
        return _pool.submit(_focused_password).result(timeout)
    except Exception:
        return None


def _focused_value() -> str | None:
    import uiautomation as auto
    with auto.UIAutomationInitializerInThread():
        c = auto.GetFocusedControl()
        p = c.GetPattern(auto.PatternId.ValuePattern) if c is not None else None
        return p.Value if p is not None else None


def typed_wrong(text: str, timeout: float = 0.5) -> str | None:
    """What the field really says when typing lost or swapped a few characters, else None (also when it cannot be read).
    Only near misses count: forms that reformat what you type, or search boxes that complete it, are not mistakes."""
    import difflib
    try:
        value = _pool.submit(_focused_value).result(timeout)
    except Exception:
        return None
    if not value or len(text) < 4 or text.lower() in value.lower():
        return None
    tail = value.rstrip("\r\n")[-len(text) - 2:]
    return tail if difflib.SequenceMatcher(None, text, tail).ratio() >= 0.8 else None


def is_shell(exe: str) -> bool:
    return exe in winutil.SHELLS


def is_browser(exe: str) -> bool:
    return exe in winutil.BROWSERS


if sys.platform != "win32":
    from . import posix_a11y  # noqa: E402

    _probe, _focused_password, _focused_value = posix_a11y.probe, posix_a11y.focused_password, posix_a11y.focused_value
    ENTER_SAFE_EXES |= {"textedit", "calculator", "notes", "gedit", "gnome-text-editor", "gnome-calculator", "kwrite"}
