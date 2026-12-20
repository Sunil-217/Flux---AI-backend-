import asyncio
import threading
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from friday import screen


def make_frame(color=(240, 240, 240), size=(1920, 1080)):
    img = Image.new("RGB", (1440, 810), color)
    return screen.Frame(img, 0, 0, size[0], size[1])


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """No test may ever touch the real %APPDATA%/%LOCALAPPDATA% folders."""
    from friday import config
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "log_dir", lambda: tmp_path)


@pytest.fixture(autouse=True)
def fake_foreground(monkeypatch):
    """Tests must not depend on which real window happens to be in front (Enter is only guarded in browsers etc.)."""
    from friday import winutil
    monkeypatch.setattr(winutil, "foreground", lambda: winutil.WinInfo(1, 999999, "msedge", "Test page"))


@pytest.fixture(autouse=True)
def known_text_field(monkeypatch):
    from friday import safety
    monkeypatch.setattr(safety, "_focused_password", lambda: False)


@pytest.fixture(autouse=True)
def fake_capture(monkeypatch):
    monkeypatch.setattr(screen, "capture", lambda monitor_index=1: make_frame())


class FakeInput:
    """Records calls instead of touching the real mouse and keyboard."""
    def __init__(self):
        self.cancel = threading.Event()
        self.calls = []
        self.speeds = []
        self.held_keys, self.held_buttons = set(), set()

    def check(self):
        from friday.inputs import Interrupted
        if self.cancel.is_set():
            raise Interrupted("stopped")

    def position(self): return (100, 100)
    def move(self, x, y, speed=0):
        self.calls.append(("move", x, y))
        self.speeds.append(speed)
    def forgive(self): self.calls.append(("forgive",))
    def click(self, button="left", count=1): self.calls.append(("click", button, count))
    def drag(self, *a, **k): self.calls.append(("drag",) + a)
    def scroll(self, d, n): self.calls.append(("scroll", d, n))
    def type_text(self, t): self.calls.append(("type", t))
    def press(self, keys, count=1): self.calls.append(("press", tuple(keys), count))
    def hold(self, w): self.calls.append(("hold", w))
    def release_all(self): self.calls.append(("release",))
    def describe_held(self): return "nothing"


class FakeSession:
    """Scripted Gemini Live session. `script` is a list of callables(session) -> list of server messages."""
    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.queue = asyncio.Queue()
        self.closed = False

    async def send_client_content(self, turns=None, turn_complete=True):
        self.sent.append(("content", turns, turn_complete))
        await self._advance()

    async def send_tool_response(self, function_responses=None):
        self.sent.append(("tool_response", function_responses))

    async def send_realtime_input(self, **kw):
        self.sent.append(("realtime", kw))

    async def close(self):
        self.closed = True
        await self.queue.put(None)

    async def _advance(self):
        if self.script:
            for m in self.script.pop(0)(self):
                await self.queue.put(m)

    async def receive(self):
        while True:
            m = await self.queue.get()
            if m is None:
                self.queue.put_nowait(None)      # closed: every further receive() ends at once
                return
            yield m
            sc = getattr(m, "server_content", None)
            if sc is not None and getattr(sc, "turn_complete", None):
                return                           # like the real SDK: receive() ends after each completed turn


class FakeConnect:
    def __init__(self, session): self.session = session
    def __call__(self, key, model, cfg): return self
    async def __aenter__(self): return self.session
    async def __aexit__(self, *a): return False


def tool_call(commands, obs, call_id="c1"):
    call = NS(id=call_id, name="computer", args={"commands": commands, "observationID": obs})
    return NS(session_resumption_update=None, go_away=None, tool_call_cancellation=None,
              tool_call=NS(function_calls=[call]), server_content=None)


def server_content(**kw):
    sc = NS(interrupted=False, input_transcription=None, output_transcription=None, model_turn=None,
            turn_complete=False)
    for k, v in kw.items():
        setattr(sc, k, v)
    return NS(session_resumption_update=None, go_away=None, tool_call_cancellation=None, tool_call=None,
              server_content=sc)
