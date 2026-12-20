"""Voice-path benchmark against real Gemini. Speech is synthesized with a built-in Windows voice and fed to the real
live session through a fake microphone (real time, 16 kHz), over a plain backdrop so the rest of your desktop is not
captured. Reports: speech end -> first action -> finished, and checks the Calculator result.
Don't touch the mouse while it runs."""
import os, subprocess, sys, tempfile, threading, time, wave
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from friday import config, winutil, wake
winutil.set_dpi_aware()
from friday.agent import Agent
from friday.executor import Executor
from friday.inputs import InputDriver
from friday.voice import MicHub
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_bench as rb

PHRASES = [
    ("English",  "Friday, open calculator and multiply twelve by twelve.", "144"),
    ("English 2", "Friday, use the calculator to add one hundred and twenty three and four hundred and fifty six.", "579"),
    ("Tanglish", "Friday, calculator open pannunga, forty five plus thirty eight.", "83"),
]

def load_pcm16k(path):
    with wave.open(path, "rb") as w:
        rate, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    import audioop                                    # Python 3.11: no numpy needed
    assert width == 2
    if ch > 1:
        frames = audioop.tomono(frames, 2, 1, 0)
    if rate != 16000:
        frames, _ = audioop.ratecv(frames, 2, 1, rate, 16000, None)
    return frames

class FakeStream:
    """Plays PCM into the MicHub callback in real time: silence, then the speech, then silence."""
    def __init__(self, cb, pcm, lead_in):
        self.cb, self.pcm, self.lead_in = cb, pcm, lead_in
        self.t_speech_start = self.t_speech_end = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
    def start(self): self._t.start()
    def stop(self): self._stop.set()
    def close(self): pass
    def _run(self):
        chunk = 3200                                   # 0.1 s of 16 kHz int16
        silence = bytes(chunk)
        t0 = time.monotonic(); n = 0
        data = silence * int(self.lead_in / 0.1) + self.pcm
        data += bytes((-len(data)) % chunk)
        self.t_speech_start = t0 + self.lead_in
        self.t_speech_end = t0 + len(data) / 32000
        while not self._stop.is_set():
            piece = data[n * chunk:(n + 1) * chunk] if n * chunk < len(data) else silence
            self.cb(piece, 1600, None, None)
            n += 1
            wait = t0 + n * 0.1 - time.monotonic()
            if wait > 0: time.sleep(wait)

def run(label, phrase, want, lead_in=1.2):
    rb.close_calc()
    wav = os.path.join(tempfile.mkdtemp(prefix="friday-voice-"), "say.wav")
    wake.synthesize(phrase.replace("'", ""), wav)
    pcm = load_pcm16k(wav)
    back = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backdrop.py")])
    time.sleep(2.5)
    s = config.Settings.load(); s.log_level = "off"; s.persistent = True; s.voice_replies = False; s.max_steps = 16
    stream = {}
    def factory(cb):
        stream["s"] = FakeStream(cb, pcm, lead_in); return stream["s"]
    hub = MicHub(stream_factory=factory)
    ev, heard = [], []
    a = Agent(s, Executor(InputDriver()), mic_hub=hub)
    t0 = time.monotonic()
    a.on_phase = lambda k, t: ev.append((round(time.monotonic() - t0, 1), k, t[:60]))
    a.on_heard = lambda t: heard.append((round(time.monotonic() - t0, 1), t[:80]))
    a.on_request_approval = lambda *x: None
    a.start_voice()
    end = time.monotonic() + 70
    while time.monotonic() < end:
        if any(e[1] == "finished" for e in ev): break
        time.sleep(0.2)
    done_at = next((e[0] for e in ev if e[1] == "finished"), None)
    first_act = next((e[0] for e in ev if e[1] == "acting"), None)
    sp_end = round(stream["s"].t_speech_end - t0, 1) if stream.get("s") and stream["s"].t_speech_end else None
    time.sleep(1.0)
    got = rb.calc_display(rb.calc_window()) if rb.calc_window() else None
    a.stop(); hub.stop(); time.sleep(0.8); back.kill(); rb.close_calc()
    return got == want, got, sp_end, first_act, done_at, heard, ev

if __name__ == "__main__":
    pick = [int(x) for x in sys.argv[1:]] or list(range(1, len(PHRASES) + 1))
    for n in pick:
        label, phrase, want = PHRASES[n - 1]
        ok, got, sp_end, first, done, heard, ev = run(label, phrase, want)
        lag1 = round(first - sp_end, 1) if first and sp_end else None
        lag2 = round(done - sp_end, 1) if done and sp_end else None
        print(f"{'PASS' if ok else 'FAIL'} {label:10} want={want} got={got} | speech ends {sp_end}s -> first action +{lag1}s -> finished +{lag2}s")
        print("      heard:", heard[:3])
        if not ok or os.environ.get("FRIDAY_BENCH_VERBOSE"): print("      timeline:", ev)
