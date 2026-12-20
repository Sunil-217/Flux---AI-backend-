"""Offline wake word ("Friday") through Windows' built-in speech recognizer (System.Speech).

Nothing is sent anywhere: a small PowerShell child process listens to the microphone locally and prints the
phrases it recognizes. Random speech is absorbed by a dictation grammar so it can't be mistaken for a command.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

# spoken phrase -> command
PHRASES: dict[str, str] = {
    "friday": "wake",
    "hey friday": "wake",
    "okay friday": "wake",
    "wake up friday": "wake",
    "friday stop": "stop",
    "stop friday": "stop",
    "friday cancel": "stop",
    "friday pause": "pause",
    "friday resume": "resume",
    "friday continue": "resume",
    "friday shutdown": "shutdown",
    "friday shut down": "shutdown",
    "shut down friday": "shutdown",
    "shutdown friday": "shutdown",
    "goodbye friday": "shutdown",
    "friday turn off": "shutdown",
}

SCRIPT = r'''
param([string]$Wav = "", [string]$Phrases = "")
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
function Say($s) { [Console]::Out.WriteLine($s); [Console]::Out.Flush() }
try {
  Add-Type -AssemblyName System.Speech
  $info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
          Where-Object { $_.Culture.Name -like "en-*" } | Select-Object -First 1
  if (-not $info) { Say "ERROR|No English speech recognizer is installed (Settings > Time & language > Speech)"; exit 2 }
  $rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine($info)
  $choices = New-Object System.Speech.Recognition.Choices
  foreach ($p in $Phrases.Split("|")) { if ($p) { $choices.Add($p) } }
  $gb = New-Object System.Speech.Recognition.GrammarBuilder
  $gb.Culture = $info.Culture
  $gb.Append($choices)
  $cmd = New-Object System.Speech.Recognition.Grammar($gb)
  $cmd.Name = "cmd"
  $rec.LoadGrammar($cmd)
  $dict = New-Object System.Speech.Recognition.DictationGrammar
  $dict.Name = "dict"
  $rec.LoadGrammar($dict)
  if ($Wav) { $rec.SetInputToWaveFile($Wav) } else { $rec.SetInputToDefaultAudioDevice() }
  Say "READY"
  while ($true) {
    try { $r = $rec.Recognize([TimeSpan]::FromSeconds(20)) }
    catch { if ($Wav) { break } else { throw } }
    if ($r -eq $null) { if ($Wav) { break } else { continue } }
    Say ("HEARD|" + $r.Grammar.Name + "|" + [math]::Round($r.Confidence, 3) + "|" + $r.Text)
  }
  Say "DONE"
} catch { Say ("ERROR|" + $_.Exception.Message); exit 1 }
'''


_LEADS = ("friday", "hey friday", "okay friday", "ok friday")


def classify(grammar: str, confidence: float, text: str, threshold: float = 0.7) -> str | None:
    """Map one recognition result to a command, or None.

    A bare command phrase must clear `threshold`. Free speech that merely *starts* with the wake word
    ("Friday open Notepad") also wakes, at a lower bar; "see you on Friday" does not, since it doesn't start with it.
    """
    t = text.strip().lower()
    if grammar == "cmd":
        return PHRASES.get(t) if confidence >= threshold else None
    if grammar == "dict" and confidence >= 0.45:
        for lead in _LEADS:
            if t == lead or t.startswith(lead + " "):
                return "wake"
    return None


def parse_line(line: str) -> tuple[str, str, float, str] | None:
    """'HEARD|cmd|0.93|friday' -> ('HEARD', 'cmd', 0.93, 'friday'); other lines -> (kind, '', 0, rest)."""
    line = line.strip()
    if not line:
        return None
    kind, _, rest = line.partition("|")
    if kind != "HEARD":
        return kind, "", 0.0, rest
    parts = rest.split("|", 2)
    if len(parts) != 3:
        return None
    try:
        return kind, parts[0], float(parts[1]), parts[2]
    except ValueError:
        return None


def script_path() -> Path:
    from . import config
    p = config.data_dir() / "wake.ps1"
    if not p.exists() or p.read_text("utf-8") != SCRIPT:
        p.write_text(SCRIPT, "utf-8")
    return p


def _spawn(wav: str = "") -> subprocess.Popen:
    cmd = ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
           "-File", str(script_path()), "-Phrases", "|".join(PHRASES)]
    if wav:
        cmd += ["-Wav", wav]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def recognize_wav(path: str, timeout: float = 60.0) -> list[tuple[str, float, str]]:
    """Test helper: run the exact same grammar over a wav file. Returns (grammar, confidence, text) per utterance."""
    p = _spawn(path)
    out: list[tuple[str, float, str]] = []
    end = time.monotonic() + timeout
    try:
        for line in p.stdout:
            r = parse_line(line)
            if r is None:
                continue
            if r[0] == "ERROR":
                raise RuntimeError(r[3])
            if r[0] == "HEARD":
                out.append((r[1], r[2], r[3]))
            if r[0] == "DONE" or time.monotonic() > end:
                break
    finally:
        p.kill()
    return out


class WakeListener:
    """Runs the recognizer child process and reports commands: wake | stop | pause | resume | shutdown."""

    def __init__(self, on_command: Callable[[str], None], on_error: Callable[[str], None] = lambda m: None,
                 threshold: float = 0.7) -> None:
        self.on_command = on_command
        self.on_error = on_error
        self.threshold = threshold
        self.ready = False
        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="wake", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        p = self._proc
        if p and p.poll() is None:
            p.kill()
        self.ready = False

    def _run(self) -> None:
        fails = 0
        while not self._stop.is_set():
            try:
                self._proc = p = _spawn()
            except OSError as e:
                self.on_error(f"Wake word unavailable: {e}")
                return
            started = time.monotonic()
            for line in p.stdout:
                r = parse_line(line)
                if r is None:
                    continue
                kind, grammar, conf, text = r
                if kind == "READY":
                    self.ready = True
                elif kind == "ERROR":
                    self.on_error("Wake word: " + text)
                elif kind == "HEARD":
                    cmd = classify(grammar, conf, text, self.threshold)
                    if cmd:
                        self.on_command(cmd)
            self.ready = False
            if self._stop.is_set():
                return
            fails = fails + 1 if time.monotonic() - started < 10 else 0
            if fails >= 3:
                self.on_error("Wake word stopped (the Windows speech recognizer keeps failing).")
                return
            time.sleep(1.0 * fails)


def synthesize(text: str, wav_path: str) -> None:
    """Test helper: speak TEXT into a wav file with a built-in Windows voice (no microphone involved)."""
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SetOutputToWaveFile('{wav_path}'); $s.Speak('{text}'); $s.Dispose()")
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], check=True,
                   capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
