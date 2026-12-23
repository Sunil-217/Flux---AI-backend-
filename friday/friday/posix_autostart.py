"""Start Friday at sign-in on macOS (LaunchAgent) and Linux (XDG autostart). The friday:// link is Windows only."""
from __future__ import annotations

import shlex
import sys
from pathlib import Path
from xml.sax.saxutils import escape


def _entry() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library/LaunchAgents/ai.flux.friday.plist"
    return Path.home() / ".config/autostart/friday.desktop"


def _content() -> str:
    args = [sys.executable, str(Path(__file__).resolve().parent.parent / "launcher.py"), "--background"]
    if sys.platform == "darwin":
        items = "".join(f"<string>{escape(a)}</string>" for a in args)
        return ('<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict>'
                "<key>Label</key><string>ai.flux.friday</string>"
                f"<key>ProgramArguments</key><array>{items}</array><key>RunAtLoad</key><true/></dict></plist>\n")
    return f"[Desktop Entry]\nType=Application\nName=Friday\nExec={shlex.join(args)}\n"


def set_login_start(on: bool, command: str | None = None) -> bool:
    path = _entry()
    try:
        if on:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_content(), "utf-8")
        else:
            path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def login_start_enabled() -> bool:
    return _entry().exists()


def ensure(start_with_windows: bool) -> None:
    set_login_start(start_with_windows)
