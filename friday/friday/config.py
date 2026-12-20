"""Settings (JSON in %APPDATA%) and the Gemini API key (env, Windows Credential Manager, .env)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP = "FridayWin"
SERVICE = "friday-gemini"


def data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    p = Path(base) / APP
    p.mkdir(parents=True, exist_ok=True)
    return p


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    p = Path(base) / APP / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Settings:
    model: str = "gemini-4-live"
    settle: float = 1.0                 # max seconds to wait for the screen to settle
    silence_ms: int = 350               # silence that ends a spoken turn
    media_resolution: str = "MEDIUM"    # LOW | MEDIUM | HIGH (HIGH was ~40% slower with no accuracy gain in tests)
    log_level: str = "metrics"          # off | metrics | debug
    voice_replies: bool = False         # speak replies aloud
    strict_clicks: bool = False         # ask approval when the clicked control can't be identified
    max_steps: int = 60
    pointer_speed: str = "balanced"    # slow | balanced | fast
    pointer_glow: bool = True           # glow, trail and name tag around the agent's cursor
    wake_word: bool = True              # listen locally for "Friday" (needs the microphone)
    persistent: bool = True             # keep the session open after a task and wait for the next request
    start_with_windows: bool = True      # start Friday in the background when you sign in to Windows
    auto_resume: bool = True             # Skydive-style: pause when you grab the mouse, carry on once you let go
    bridge: bool = True                 # let the Flux web app (this PC only, after you allow it) drive Friday
    bridge_port: int = 8765
    bridge_origins: list = field(default_factory=list)   # extra web origins allowed besides http://localhost:3000
    remote_server: str = "https://flux-ai-backend-k3h0.onrender.com"   # carries phone <-> PC; unused until you link a phone
    phone_access: bool = True           # devices signed in to your Flux account can use Friday on this PC
    show_dock: bool = True              # floating Friday button (click to open the command bar)
    dock_pos: list = field(default_factory=list)   # [x, y] where you dragged it
    onboarded: bool = False
    monitor_index: int = 1             # one selected display; never capture the combined desktop

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or data_dir() / "settings.json"
        s = cls()
        try:
            raw = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return s
        for f in fields(cls):
            if f.name in raw and isinstance(raw[f.name], type(getattr(s, f.name))):
                setattr(s, f.name, raw[f.name])
        s.validate()
        return s

    def validate(self) -> None:
        if type(self.monitor_index) is not int or self.monitor_index < 1:
            self.monitor_index = 1
        self.settle = min(max(self.settle, 0.2), 5.0)
        self.silence_ms = min(max(self.silence_ms, 100), 3000)
        self.max_steps = min(max(self.max_steps, 1), 200)
        if self.media_resolution.upper() not in {"LOW", "MEDIUM", "HIGH"}:
            self.media_resolution = "MEDIUM"
        if self.pointer_speed not in {"slow", "balanced", "fast"}:
            self.pointer_speed = "balanced"
        if self.log_level not in {"off", "metrics", "debug"}:
            self.log_level = "metrics"

    def save(self, path: Path | None = None) -> None:
        self.validate()
        path = path or data_dir() / "settings.json"
        path.write_text(json.dumps(asdict(self), indent=2), "utf-8")


def _dotenv_key() -> str | None:
    here = Path(__file__).resolve().parent.parent
    custom = os.environ.get("FRIDAY_CREDENTIALS_FILE")
    for p in ([Path(custom).expanduser()] if custom else []) + [here / ".env", Path.cwd() / ".env"]:
        try:
            for line in p.read_text("utf-8").splitlines():
                k, _, v = line.partition("=")
                if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                    return v.strip().strip("'\"")
        except OSError:
            continue
    return None


def get_api_key() -> tuple[str | None, str]:
    """(key, where it came from). Environment overrides the saved key, .env is the fallback."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            return os.environ[name], "environment"
    try:
        import keyring
        k = keyring.get_password(SERVICE, "api-key")
        if k:
            return k, "Credential Manager"
    except Exception:
        pass
    k = _dotenv_key()
    return (k, ".env") if k else (None, "")


def build_stamp() -> str:
    """When this copy of the code was last changed, so you can tell at a glance which version is running."""
    import time
    try:
        newest = max(p.stat().st_mtime for p in Path(__file__).parent.glob("*.py"))
        return time.strftime("build %d %b %H:%M", time.localtime(newest))
    except (OSError, ValueError):
        return "build ?"


def save_api_key(key: str) -> None:
    import keyring
    keyring.set_password(SERVICE, "api-key", key.strip())


def delete_api_key() -> None:
    import keyring
    try:
        keyring.delete_password(SERVICE, "api-key")
    except Exception:
        pass


LEGACY_APP = "OpenDiveWin"
LEGACY_SERVICE = "opendive-win-gemini"


def migrate_legacy() -> list[str]:
    """Carry over data from the old OpenDive Windows build (settings, recent tasks, saved API key). Never deletes."""
    done: list[str] = []
    base = os.environ.get("APPDATA")
    if base:
        old, new = Path(base) / LEGACY_APP, data_dir()
        for name in ("settings.json", "recent.json"):
            if (old / name).exists() and not (new / name).exists():
                try:
                    (new / name).write_bytes((old / name).read_bytes())
                    done.append(name)
                except OSError:
                    pass
    try:
        import keyring
        if not keyring.get_password(SERVICE, "api-key"):
            k = keyring.get_password(LEGACY_SERVICE, "api-key")
            if k:
                keyring.set_password(SERVICE, "api-key", k)
                done.append("api key")
    except Exception:
        pass
    return done
