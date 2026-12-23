"""Screenshots (mss), the 0-1000 grid mapping and cheap change detection."""
from __future__ import annotations

import io
import time
import uuid
from dataclasses import dataclass, field

import mss
from PIL import Image, ImageChops, ImageStat

MAX_WIDTH = 1440
THUMB_WIDTH = 480


@dataclass
class Frame:
    image: Image.Image                  # what the model sees (already downscaled)
    left: int                           # screen rectangle in physical pixels
    top: int
    width: int
    height: int
    captured_at: float = field(default_factory=time.monotonic)
    observation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    topology: tuple = ()
    _jpeg: bytes | None = None
    _gray: Image.Image | None = None

    @property
    def geometry(self) -> tuple:
        return (self.left, self.top, self.width, self.height, self.topology)

    @property
    def jpeg(self) -> bytes:
        if self._jpeg is None:
            buf = io.BytesIO()
            self.image.save(buf, "JPEG", quality=72)
            self._jpeg = buf.getvalue()
        return self._jpeg

    @property
    def gray(self) -> Image.Image:
        if self._gray is None:
            h = max(1, round(THUMB_WIDTH * self.height / self.width))
            self._gray = self.image.convert("L").resize((THUMB_WIDTH, h), Image.BILINEAR)
        return self._gray

    def to_pixels(self, gx: float, gy: float) -> tuple[int, int]:
        """0-1000 grid -> absolute screen pixels."""
        return (self.left + round(gx / 1000 * (self.width - 1)),
                self.top + round(gy / 1000 * (self.height - 1)))

    def to_grid(self, px: int, py: int) -> tuple[float, float]:
        return ((px - self.left) / max(self.width - 1, 1) * 1000, (py - self.top) / max(self.height - 1, 1) * 1000)


class CaptureError(RuntimeError):
    pass


class DisplayCapture:
    """Pin display geometry for one session; require a restart after layout changes."""
    def __init__(self, monitor_index: int = 1):
        self.reset(monitor_index)

    def reset(self, monitor_index: int):
        self.monitor_index = monitor_index
        self.geometry = None

    def __call__(self) -> Frame:
        frame = capture(self.monitor_index)
        if self.geometry is not None and frame.geometry != self.geometry:
            raise CaptureError("Display layout changed. Check the display in Settings and start a new session.")
        self.geometry = frame.geometry
        return frame


def capture(monitor_index: int = 1) -> Frame:
    """Capture one display with fresh topology; never substitute another display."""
    if type(monitor_index) is not int or monitor_index < 1:
        raise CaptureError("Choose a display number of 1 or greater in Settings > Pointer.")
    try:
        # A fresh context avoids MSS's cached topology after docking or unplugging.
        with mss.mss() as sct:
            mons = sct.monitors
            if monitor_index >= len(mons):
                raise CaptureError("Selected display is unavailable. Reconnect it or choose another in Settings > Pointer.")
            mon = mons[monitor_index]
            topology = tuple((m["left"], m["top"], m["width"], m["height"]) for m in mons[1:])
            shot = sct.grab(mon)
    except CaptureError:
        raise
    except Exception as exc:
        raise CaptureError("Screen capture failed. Unlock the computer and check the selected display (macOS: allow Screen Recording).") from exc
    img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    w, h = img.size
    if w > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, max(1, round(h * MAX_WIDTH / w))), Image.BILINEAR, reducing_gap=2.0)
    return Frame(img, mon["left"], mon["top"], mon["width"], mon["height"], topology=topology)


def capture_region(frame: Frame, grid: tuple[float, float, float, float], max_side: int = 1100) -> bytes | None:
    """JPEG close-up of a grid rectangle (0-1000) at the display's native resolution, for reading small details."""
    x1, y1, x2, y2 = (max(0.0, min(1000.0, v)) for v in grid)
    if x2 - x1 < 8 or y2 - y1 < 8:                       # too small to be a real region: widen around its centre
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        x1, x2, y1, y2 = max(0, cx - 60), min(1000, cx + 60), max(0, cy - 60), min(1000, cy + 60)
    box = {"left": frame.left + round(x1 / 1000 * frame.width), "top": frame.top + round(y1 / 1000 * frame.height),
           "width": max(16, round((x2 - x1) / 1000 * frame.width)), "height": max(16, round((y2 - y1) / 1000 * frame.height))}
    try:
        with mss.mss() as sct:
            shot = sct.grab(box)
    except Exception:
        return None
    img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    w, h = img.size
    scale = min(max_side / max(w, h), 2.5)               # enlarge small regions up to 2.5x so text is easy to read
    if abs(scale - 1) > 0.05:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def change(a: Frame, b: Frame, around: tuple[float, float] | None = None, radius: float = 350) -> float:
    """Mean absolute pixel difference (0-255) between two frames, optionally near a grid point."""
    if a.geometry != b.geometry:
        return 255.0
    ga, gb = a.gray, b.gray
    if ga.size != gb.size:
        return 255.0
    if around is not None:
        w, h = ga.size
        x, y = around[0] / 1000 * w, around[1] / 1000 * h
        rx, ry = radius / 1000 * w, radius / 1000 * h
        box = (max(0, int(x - rx)), max(0, int(y - ry)), min(w, int(x + rx) + 1), min(h, int(y + ry) + 1))
        if box[2] <= box[0] or box[3] <= box[1]:
            return 0.0
        ga, gb = ga.crop(box), gb.crop(box)
    return float(ImageStat.Stat(ImageChops.difference(ga, gb)).mean[0])


def screen_changed(a: "Frame", b: "Frame", threshold: float = 0.35) -> bool:
    """Did anything visible change between two frames? (mean grey difference on a small copy)"""
    if a.geometry != b.geometry:
        return True
    sa = a.image.convert("L").resize((96, 54))
    sb = b.image.convert("L").resize((96, 54))
    return ImageStat.Stat(ImageChops.difference(sa, sb)).mean[0] > threshold
