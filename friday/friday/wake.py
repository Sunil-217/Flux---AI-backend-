"""Offline wake word ("Friday") through Windows' built-in speech recognizer (System.Speech).

Nothing is sent anywhere: a small PowerShell child process listens to the microphone locally and prints the
phrases it recognizes. Similar words and other talk are absorbed by decoy grammars so they are not mistaken for "Friday".
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple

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

LEADS = ("friday", "hey friday", "okay friday")     # the "lead" grammar hears these, with or without a request after them

# Windows only ships a US English recognizer, so the name is spelled out in the ways people here say it (UPS phones).
# Without these, "Friday" in an Indian accent was heard as "Freddy" or "pride" and ignored.
PRONUNCIATIONS = ("F R AI D EI", "F R AI D I", "F R AI D EH", "P R AI D EI", "P R AI D EH", "P R AI D I")

# Everyday words that sound close. They compete with the name, so "fried rice" does not wake Friday.
DECOYS = """fried fry fryer fright frightened bright brightly pride proud price prices prize private priority pray prayer try
trying tried dry dried drive driver right write ride five fire friend friends freddy fred brady brian bride frame frankly
finally fly flight find fine from front free first why hi high my by buy bye time tiny today tomorrow monday tuesday sunday
apply please play plate prime pie pipe bridge bread brought problem product program""".split() + [
    f"{w} friday" for w in ("on", "by", "every", "black", "next", "last", "this", "good")]

SCRIPT = r'''
param([string]$Wav = "", [string]$Phrases = "", [string]$Prons = "", [string]$Decoys = "", [int]$Parent = 0)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
function Say($s) { [Console]::Out.WriteLine($s); [Console]::Out.Flush() }
function New-Srgs([string]$Name, [string]$Rules) {
  $xml = '<?xml version="1.0" encoding="utf-8"?><grammar version="1.0" xml:lang="en-US" mode="voice" root="top" ' +
         'xmlns="http://www.w3.org/2001/06/grammar" xmlns:sapi="http://schemas.microsoft.com/Speech/2002/06/SRGSExtensions" ' +
         'sapi:alphabet="x-microsoft-ups">' + $Rules + '</grammar>'
  $reader = [System.Xml.XmlReader]::Create((New-Object System.IO.StringReader($xml)))
  $g = New-Object System.Speech.Recognition.Grammar((New-Object System.Speech.Recognition.SrgsGrammar.SrgsDocument($reader)))
  $g.Name = $Name
  $g
}
try {
  Add-Type -AssemblyName System.Speech
  $info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
          Where-Object { $_.Culture.Name -like "en-*" } | Select-Object -First 1
  if (-not $info) { Say "ERROR|No English speech recognizer is installed (Settings > Time & language > Speech)"; exit 2 }
  $rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine($info)
  $tokens = ($Prons.Split("|") | ForEach-Object { '<item><token sapi:pron="' + $_ + '">friday</token></item>' }) -join ""
  $nameRule = '<rule id="name"><one-of>' + $tokens + '</one-of></rule>'
  $lead = '<item repeat="0-1"><one-of><item>hey</item><item>okay</item><item>hello</item></one-of></item>'
  $rest = '<ruleref special="GARBAGE"/>'
  $rec.LoadGrammar((New-Srgs "lead" ($nameRule + '<rule id="top" scope="public">' + $lead + '<ruleref uri="#name"/></rule>')))
  $rec.LoadGrammar((New-Srgs "lead" ($nameRule + '<rule id="top" scope="public">' + $lead + '<ruleref uri="#name"/>' + $rest + '</rule>')))
  $items = ($Phrases.Split("|") | ForEach-Object { '<item>' + $_.Replace("friday", '<ruleref uri="#name"/>') + '</item>' }) -join ""
  $rec.LoadGrammar((New-Srgs "cmd" ($nameRule + '<rule id="top" scope="public"><one-of>' + $items + '</one-of></rule>')))
  $items = ($Decoys.Split("|") | ForEach-Object { '<item>' + $_ + '</item>' }) -join ""
  $rec.LoadGrammar((New-Srgs "decoy" ('<rule id="top" scope="public"><item repeat="0-1"><one-of><item>hey</item><item>okay</item>' +
    '<item>hello</item><item>the</item><item>i</item><item>a</item></one-of></item><one-of>' + $items + '</one-of>' + $rest + '</rule>')))
  $rec.UpdateRecognizerSetting("CFGConfidenceRejectionThreshold", 10)     # we judge the confidence ourselves
  if ($Wav) { $rec.SetInputToWaveFile($Wav) } else { $rec.SetInputToDefaultAudioDevice() }
  Say "READY"
  while ($true) {
    # Friday is gone (crashed or was ended): let go of the microphone.
    if ($Parent -and -not (Get-Process -Id $Parent -ErrorAction SilentlyContinue)) { exit 0 }
    try { $r = $rec.Recognize([TimeSpan]::FromSeconds(5)) }
    catch { if ($Wav) { break } else { throw } }
    if ($r -eq $null) {
      if ($Wav -and $rec.AudioState -eq "Stopped") { break }
      continue
    }
    $secs = if ($r.Audio) { $r.Audio.Duration.TotalSeconds } else { 0 }
    $name = $r.Words | Where-Object { $_.Text -eq "friday" } | Select-Object -First 1
    $sure = if ($name) { $name.Confidence } else { 0 }
    Say ([string]::Format([Globalization.CultureInfo]::InvariantCulture, "HEARD|{0}|{1:0.000}|{2:0.000}|{3:0.00}|{4}",
         $r.Grammar.Name, $r.Confidence, $sure, $secs, $r.Text))
  }
  Say "DONE"
} catch { Say ("ERROR|" + $_.Exception.Message); exit 1 }
'''


class Heard(NamedTuple):
    grammar: str           # lead | cmd | decoy
    confidence: float      # in the whole sentence
    name: float            # in the word "Friday" alone
    seconds: float
    text: str


def classify(h: Heard, threshold: float = 0.8) -> str | None:
    """Map one recognition result to a command, or None."""
    if h.grammar == "cmd" and h.confidence >= 0.85:
        return PHRASES.get(h.text.strip().lower())
    # A request that merely sounded a little like a command ("Friday, play a song" / "Friday stop") still wakes.
    return "wake" if h.grammar in ("lead", "cmd") and h.name >= threshold else None


def parse_line(line: str) -> tuple[str, Heard | None, str] | None:
    """'HEARD|cmd|0.93|0.91|0.80|friday stop' -> ('HEARD', Heard(...), ''); other lines -> (kind, None, rest)."""
    line = line.strip()
    if not line:
        return None
    kind, _, rest = line.partition("|")
    if kind != "HEARD":
        return kind, None, rest
    parts = rest.split("|", 4)
    if len(parts) != 5:
        return None
    try:
        return kind, Heard(parts[0], float(parts[1]), float(parts[2]), float(parts[3]), parts[4]), ""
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
           "-File", str(script_path()), "-Phrases", "|".join(p for p in PHRASES if p not in LEADS),
           "-Prons", "|".join(PRONUNCIATIONS), "-Decoys", "|".join(DECOYS), "-Parent", str(os.getpid())]
    if wav:
        cmd += ["-Wav", wav]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def recognize_wav(path: str, timeout: float = 60.0) -> list[Heard]:
    """Test helper: run the exact same grammars over a wav file."""
    p = _spawn(path)
    out: list[Heard] = []
    end = time.monotonic() + timeout
    try:
        for line in p.stdout:
            r = parse_line(line)
            if r is None:
                continue
            kind, heard, rest = r
            if kind == "ERROR":
                raise RuntimeError(rest)
            if heard:
                out.append(heard)
            if kind == "DONE" or time.monotonic() > end:
                break
    finally:
        p.kill()
    return out


class WakeListener:
    """Runs the recognizer child process and reports commands: wake | stop | pause | resume | shutdown."""

    def __init__(self, on_command: Callable[[str], None], on_error: Callable[[str], None] = lambda m: None,
                 threshold: float = 0.8) -> None:
        self.on_command = on_command
        self.on_error = on_error
        self.threshold = threshold
        self.ready = False
        self.spoken_at = 0.0         # time.monotonic() when the last heard sentence began, so none of it is lost
        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if sys.platform != "win32":
            self.on_error("The wake word needs Windows. Use the Voice button or Ctrl+Alt+Space.")
            return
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
                kind, heard, rest = r
                if kind == "READY":
                    self.ready = True
                elif kind == "ERROR":
                    self.on_error("Wake word: " + rest)
                elif heard:
                    cmd = classify(heard, self.threshold)
                    if cmd:
                        self.spoken_at = time.monotonic() - heard.seconds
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
