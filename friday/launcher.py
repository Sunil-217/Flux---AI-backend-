"""Entry point for the packaged exe (PyInstaller can't run a package's __main__ with relative imports)."""
import sys

if "--selftest" in sys.argv:
    from friday.__main__ import selftest
    raise SystemExit(selftest())

from friday.ui import run

raise SystemExit(run(background="--background" in sys.argv))
