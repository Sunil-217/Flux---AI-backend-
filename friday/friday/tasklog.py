"""Task logs in %LOCALAPPDATA%/FridayWin/logs. Default keeps timings and command verbs only."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config


class TaskLog:
    def __init__(self, level: str = "metrics", directory: Path | None = None) -> None:
        self.level = level
        self.t0 = time.monotonic()
        self.file = None
        self.dir = directory or config.log_dir()
        if level != "off":
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.dir.mkdir(parents=True, exist_ok=True)
            self.path = self.dir / f"task-{stamp}.jsonl"
            self.file = self.path.open("a", encoding="utf-8")
        self._n = 0

    def event(self, kind: str, data: dict | None = None, debug: dict | None = None) -> None:
        if self.file is None:
            return
        rec = {"t": round(time.monotonic() - self.t0, 3), "event": kind, **(data or {})}
        if self.level == "debug" and debug:
            rec.update(debug)
        self.file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.file.flush()

    def screenshot(self, jpeg: bytes) -> None:
        if self.level != "debug" or self.file is None:
            return
        self._n += 1
        (self.dir / f"{self.path.stem}-{self._n:03d}.jpg").write_bytes(jpeg)

    def close(self) -> None:
        if self.file:
            self.file.close()
            self.file = None
