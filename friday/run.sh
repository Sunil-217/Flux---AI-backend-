#!/bin/sh
# macOS / Linux: creates .venv on first run, then starts Friday.
cd "$(dirname "$0")" || exit 1
if [ ! -d .venv ]; then
  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; echo "Setup failed (need Python 3.10+)."; exit 1; }
fi
exec .venv/bin/python -m friday "$@"
