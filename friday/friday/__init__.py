import sys as _sys

if _sys.platform != "win32":                  # winutil.py is Win32 only: macOS and Linux get the same names from posix_win
    from . import posix_win as winutil
    _sys.modules[__name__ + ".winutil"] = winutil
