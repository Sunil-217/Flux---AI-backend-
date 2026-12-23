"""What is under the pointer / which field has focus, on macOS through the Accessibility API.

Linux has no dependable equivalent here, so every answer is "don't know": clicks follow the strict-clicks setting and
typing asks for approval, exactly like an unreadable field on Windows.
"""
from __future__ import annotations

import sys


def _attr(element, name: str):
    from ApplicationServices import AXUIElementCopyAttributeValue
    err, value = AXUIElementCopyAttributeValue(element, name, None)
    return value if err == 0 else None


def _system():
    from ApplicationServices import AXUIElementCreateSystemWide
    return AXUIElementCreateSystemWide()


def probe(x: int, y: int):
    from .safety import Probe, risky_label
    if sys.platform != "darwin":
        return Probe(False)
    from ApplicationServices import AXUIElementCopyElementAtPosition
    err, el = AXUIElementCopyElementAtPosition(_system(), x, y, None)
    for _ in range(5):
        if el is None or err:
            break
        if _attr(el, "AXRole") in ("AXButton", "AXMenuItem", "AXLink", "AXCheckBox", "AXRadioButton", "AXMenuButton"):
            title = str(_attr(el, "AXTitle") or _attr(el, "AXDescription") or "")
            return Probe(True, title, risky_label(title) or not title)
        el = _attr(el, "AXParent")
    return Probe(False)


def focused_password() -> bool | None:
    if sys.platform != "darwin":
        return None
    el = _attr(_system(), "AXFocusedUIElement")
    if el is None:
        return None
    return _attr(el, "AXSubrole") == "AXSecureTextField"


def focused_value() -> str | None:
    if sys.platform != "darwin":
        return None
    el = _attr(_system(), "AXFocusedUIElement")
    value = _attr(el, "AXValue") if el is not None else None
    return str(value) if value is not None else None
