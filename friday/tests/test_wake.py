import os
import tempfile

import pytest

from friday import wake
from friday.voice import MicHub


def test_parse_line():
    assert wake.parse_line("HEARD|cmd|0.93|friday shutdown") == ("HEARD", "cmd", 0.93, "friday shutdown")
    assert wake.parse_line("READY")[0] == "READY"
    assert wake.parse_line("HEARD|cmd|bad|x") is None and wake.parse_line("") is None


def test_classify_commands_and_threshold():
    c = wake.classify
    assert c("cmd", 0.97, "friday") == "wake"
    assert c("cmd", 0.5, "friday") is None
    assert c("cmd", 0.92, "friday shutdown") == "shutdown"
    assert c("cmd", 0.9, "shut down friday") == "shutdown"
    assert c("cmd", 0.9, "friday stop") == "stop" and c("cmd", 0.9, "friday pause") == "pause"
    assert c("cmd", 0.9, "friday resume") == "resume"


def test_wake_word_must_lead_free_speech():
    c = wake.classify
    assert c("dict", 0.67, "Friday open notepad and type hello") == "wake"
    assert c("dict", 0.7, "Hey Friday what time is it") == "wake"
    assert c("dict", 0.64, "See you on Friday for lunch") is None
    assert c("dict", 0.3, "friday") is None
    assert c("dict", 0.9, "Hello how are you today") is None


def test_every_phrase_maps_to_a_known_command():
    assert set(wake.PHRASES.values()) == {"wake", "stop", "pause", "resume", "shutdown"}
    assert all("friday" in p for p in wake.PHRASES)


def test_mic_hub_preroll_and_mute():
    class Stream:
        started = False
        def start(self): self.started = True
        def stop(self): pass
        def close(self): pass

    hub = MicHub(buffer_seconds=1.0, stream_factory=lambda cb: Stream())
    hub.start()
    for i in range(15):                       # buffer holds 10 chunks (1 s)
        hub._callback(bytes([i]) * 4, 1600, None, None)
    got = []
    hub.subscribe(got.append, preroll=0.3)    # last 3 chunks first
    assert got == [bytes([12]) * 4, bytes([13]) * 4, bytes([14]) * 4]
    hub._callback(b"\x63" * 4, 1600, None, None)
    assert got[-1] == b"\x63" * 4
    hub.muted = True
    hub._callback(b"\x64" * 4, 1600, None, None)
    assert got[-1] == b"\x63" * 4
    hub.unsubscribe()
    hub.muted = False
    hub._callback(b"\x65" * 4, 1600, None, None)
    assert got[-1] == b"\x63" * 4


def _speech_available() -> bool:
    try:
        d = tempfile.mkdtemp()
        wake.synthesize("hello", os.path.join(d, "x.wav"))
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _speech_available(), reason="Windows speech engine not available")
@pytest.mark.parametrize("text,expected", [
    ("Friday", "wake"), ("Friday shutdown", "shutdown"), ("Friday stop", "stop"),
    ("Friday open notepad and type hello", "wake"),
    ("Hello how are you today", None), ("See you on Friday for lunch", None), ("The weather is good", None)])
def test_real_windows_recognizer_on_synthesized_speech(text, expected, tmp_path):
    """Speak the phrase with a built-in Windows voice into a wav, run the real recognizer over it."""
    for attempt in range(2):          # the speech engine is occasionally late on a busy machine
        path = str(tmp_path / f"s{attempt}.wav")
        wake.synthesize(text, path)
        results = wake.recognize_wav(path)
        cmds = [wake.classify(g, c, t) for g, c, t in results]
        if (expected in cmds) if expected else all(c is None for c in cmds):
            return
    assert False, results
