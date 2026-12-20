import sys


def selftest() -> int:
    """Read-only checks: no mouse or keyboard input is sent."""
    import time
    from . import config, screen, winutil, safety
    winutil.set_dpi_aware()
    print("screen size:", winutil.screen_size())
    t = time.monotonic()
    f = screen.capture()
    print(f"capture: {f.width}x{f.height} -> {f.image.size}, jpeg {len(f.jpeg)//1024} KB, {(time.monotonic()-t)*1000:.0f} ms")
    fg = winutil.foreground()
    print("foreground:", fg.exe if fg else None)
    t = time.monotonic()
    p = safety.probe_point(f.left + f.width // 2, f.top + f.height // 2)
    print(f"UI Automation probe at center: known={p.known} label={p.label!r} ({(time.monotonic()-t)*1000:.0f} ms)")
    moved = config.migrate_legacy()
    if moved:
        print("carried over from the old OpenDive build:", ", ".join(moved))
    key, where = config.get_api_key()
    print("api key:", f"found ({where})" if key else "not set")
    if key and "--models" in sys.argv:
        from .agent import list_live_models
        print("live models:", list_live_models(key))
    from . import wake
    try:
        import tempfile, os
        w = os.path.join(tempfile.mkdtemp(), "w.wav")
        wake.synthesize("Friday", w)
        heard = [wake.classify(g, c, t) for g, c, t in wake.recognize_wav(w)]
        print("wake word engine:", "OK" if "wake" in heard else f"heard {heard}")
    except Exception as e:
        print("wake word engine: unavailable:", e)
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    from .ui import run
    raise SystemExit(run(background="--background" in sys.argv))
