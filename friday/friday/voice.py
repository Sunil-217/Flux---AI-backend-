"""Microphone capture (16 kHz PCM) and playback of the model's voice (24 kHz PCM)."""
from __future__ import annotations

import collections
import queue
import threading
from typing import Callable

import sounddevice as sd

MIC_RATE, OUT_RATE = 16000, 24000


class Mic:
    def __init__(self, on_chunk: Callable[[bytes], None]) -> None:
        self.on_chunk = on_chunk
        self.muted = False
        self._stream: sd.RawInputStream | None = None

    def start(self) -> None:
        def cb(indata, frames, t, status):
            if not self.muted:
                self.on_chunk(bytes(indata))
        self._stream = sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                                         blocksize=1600, callback=cb)  # 100 ms
        self._stream.start()

    def stop(self) -> None:
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None


class MicHub:
    """One always-on microphone stream shared by everything that needs it.

    It keeps the last few seconds in memory only (a ring buffer, never written to disk) so that when "Friday" is
    heard, the words spoken right after it ("Friday, open Notepad") are not lost while the live session connects.
    Nothing leaves the PC until a subscriber (the live session) is attached.
    """
    CHUNK_S = 0.1

    def __init__(self, buffer_seconds: float = 12.0, stream_factory=None) -> None:
        self.ring: collections.deque[bytes] = collections.deque(maxlen=max(1, round(buffer_seconds / self.CHUNK_S)))
        self.muted = False
        self._sub: Callable[[bytes], None] | None = None
        self._lock = threading.Lock()
        self._stream = None
        self._factory = stream_factory

    @property
    def running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        factory = self._factory or (lambda cb: sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                                                                 blocksize=1600, callback=cb))
        self._stream = factory(self._callback)
        self._stream.start()

    def stop(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self.unsubscribe()
        self.ring.clear()

    def _callback(self, indata, frames, t, status) -> None:
        if self.muted:
            return
        chunk = bytes(indata)
        with self._lock:
            self.ring.append(chunk)
            sub = self._sub
        if sub is not None:
            sub(chunk)

    def subscribe(self, cb: Callable[[bytes], None], preroll: float = 0.0) -> None:
        """Send the last `preroll` seconds to cb, then every new chunk."""
        with self._lock:
            n = round(preroll / self.CHUNK_S)
            backlog = list(self.ring)[-n:] if n > 0 else []
            self._sub = cb
        for c in backlog:
            cb(c)

    def unsubscribe(self) -> None:
        with self._lock:
            self._sub = None


class Speaker:
    """Plays model audio on a worker thread; flush() drops what is queued when the user interrupts."""

    def __init__(self, on_busy: Callable[[bool], None] = lambda b: None) -> None:
        self.q: queue.Queue[bytes | None] = queue.Queue()
        self.on_busy = on_busy
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="speaker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            stream = sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16")
            stream.start()
        except Exception:
            return
        busy = False
        try:
            while not self._stop.is_set():
                try:
                    chunk = self.q.get(timeout=0.25)
                except queue.Empty:
                    if busy:
                        busy = False
                        self.on_busy(False)
                    continue
                if chunk is None:
                    break
                if not busy:
                    busy = True
                    self.on_busy(True)
                stream.write(chunk)
        finally:
            stream.stop()
            stream.close()
            if busy:
                self.on_busy(False)

    def play(self, pcm: bytes) -> None:
        self.q.put(pcm)

    def flush(self) -> None:
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def stop(self) -> None:
        self._stop.set()
        self.flush()
        self.q.put(None)
