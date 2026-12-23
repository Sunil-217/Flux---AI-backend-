"""Compare Gemini Live models on the thing Friday needs most: look at a screen, click the right spot, quickly.

Uses drawn screens with known target positions, so it never captures your desktop or touches your mouse or
keyboard. Uses your Gemini key.

    .venv\\Scripts\\python tools\\model_bench.py gemini-4-live gemini-3.8-live --resolution MEDIUM HIGH
"""
from __future__ import annotations

import argparse
import asyncio
import io
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont          # noqa: E402

from friday import agent, commands, config           # noqa: E402

W, H = 1440, 810                                     # the size Friday sends for a 1920x1080 display


def font(size: int):
    return ImageFont.truetype("segoeui.ttf", size)


def screen(title: str, boxes: list[tuple[str, int, int, int, int]], size: int) -> bytes:
    img = Image.new("RGB", (W, H), "#f3f3f3")
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 40), fill="#202020")
    d.text((14, 9), title, font=font(16), fill="white")
    for label, x, y, w, h in boxes:
        d.rectangle((x, y, x + w, y + h), fill="white", outline="#909090")
        d.text((x + 8, y + h / 2), label, font=font(size), fill="#111111", anchor="lm")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def cases():
    toolbar = [(n, 30 + i * 112, 60, 100, 32) for i, n in enumerate(["New", "Open", "Save", "Save As", "Print", "Share", "Export"])]
    files = [(n, 60, 130 + i * 24, 520, 22) for i, n in enumerate(
        ["report_final.docx", "report_final_v2.docx", "report_draft.docx", "budget_2025.xlsx", "budget_2026.xlsx",
         "invoice_0417.pdf", "invoice_0471.pdf", "notes.txt", "todo.txt", "photo_001.jpg", "photo_010.jpg", "setup.exe"])]
    dialog = [("Delete", 760, 520, 120, 36), ("Cancel", 900, 520, 120, 36), ("Don't save", 620, 520, 120, 36)]
    icons = [("X", 1400, 6, 28, 26), ("_", 1330, 6, 28, 26), ("[]", 1365, 6, 28, 26)]
    search = [("Search settings", 480, 70, 480, 34), ("Display", 60, 160, 260, 40), ("Sound", 60, 210, 260, 40),
              ("Bluetooth", 60, 260, 260, 40), ("Battery", 60, 310, 260, 40)]
    return [
        ("toolbar", "Click the Save As button.", screen("Editor", toolbar, 15), toolbar[3]),
        ("thin row", "Click the file invoice_0471.pdf", screen("Files", files, 13), files[6]),
        ("similar name", "Click the file report_final_v2.docx", screen("Files", files, 13), files[1]),
        ("dialog", "Click Cancel.", screen("Unsaved changes", dialog, 16), dialog[1]),
        ("small icon", "Click the minimize button of the window.", screen("Window", icons, 14), icons[1]),
        ("sidebar", "Open the Bluetooth section.", screen("Settings", search, 16), search[3]),
    ]


def inside(cmd_text: str, box) -> bool:
    _, x, y, w, h = box
    for _, c, _ in commands.parse_all(cmd_text):
        if c is not None and c.kind == "click" and c.x is not None:
            px, py = c.x / 1000 * W, c.y / 1000 * H
            return x - 3 <= px <= x + w + 3 and y - 3 <= py <= y + h + 3
    return False


async def one(key: str, model: str, cfg, task: str, jpeg: bytes) -> tuple[str, float]:
    from google.genai import types
    async with agent.default_connect(key, model, cfg) as session:
        t0 = time.monotonic()
        await session.send_client_content(turns=types.Content(role="user", parts=[
            types.Part(inline_data=types.Blob(data=jpeg, mime_type="image/jpeg")),
            types.Part(text=f"observationID: bench\nTask: {task}{agent.TYPED_HINT}")]), turn_complete=True)
        async for msg in session.receive():
            if msg.tool_call and msg.tool_call.function_calls:
                return str((msg.tool_call.function_calls[0].args or {}).get("commands", "")), time.monotonic() - t0
    return "", time.monotonic() - t0


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--resolution", nargs="+", default=["MEDIUM"])
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()
    key, _ = config.get_api_key()
    if not key:
        raise SystemExit("No Gemini API key.")
    for model in args.models:
        for res in args.resolution:
            settings = config.Settings(model=model, media_resolution=res)
            hits, total, times, errors = 0, 0, [], set()
            for _ in range(args.repeat):
                for name, task, jpeg, box in cases():
                    total += 1
                    try:
                        text, took = await asyncio.wait_for(
                            one(key, model, agent.build_config(settings, None), task, jpeg), 40)
                    except Exception as e:
                        errors.add(f"{type(e).__name__}: {str(e)[:120]}")
                        continue
                    ok = inside(text, box)
                    hits += ok
                    times.append(took)
                    if not ok:
                        errors.add(f"{name}: {text[:60]!r}")
            median = f"{statistics.median(times):.2f}s" if times else "-"
            print(f"{model:40} {res:6} correct {hits}/{total}  median first action {median}", flush=True)
            for e in sorted(errors)[:5]:
                print("    ", e)


if __name__ == "__main__":
    asyncio.run(main())
