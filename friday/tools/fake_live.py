"""A tiny local stand-in for Gemini Live, for end-to-end testing of the real client without a key or network.

It speaks the BidiGenerateContent JSON protocol the google-genai SDK uses and plays a script: for each user task it
answers with computer() tool calls, then `done`. It cannot see the screen, so scripts use keyboard-only commands.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
import subprocess
import tempfile
import threading

import websockets


class FakeLive:
    def __init__(self, script):
        self.script = script          # callable(task_text, step) -> commands string | None
        self.port = 0
        self.log: list[str] = []
        self.connections = 0
        self.setups: list[dict] = []
        self._loop = None
        self._ready = threading.Event()
        self.drop_next = False         # close the socket once, to test reconnect

    def start(self):
        threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True).start()
        self._ready.wait(10)
        return self

    async def _main(self):
        self._loop = asyncio.get_running_loop()
        d = tempfile.mkdtemp()
        self.cert = os.path.join(d, "c.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", os.path.join(d, "k.pem"),
                        "-out", self.cert, "-days", "2", "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
                       check=True, capture_output=True)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(self.cert, os.path.join(d, "k.pem"))
        async with websockets.serve(self._handler, "127.0.0.1", 0, ssl=ctx) as srv:
            self.port = srv.sockets[0].getsockname()[1]
            self._ready.set()
            await asyncio.Future()

    @property
    def base_url(self):
        return f"https://127.0.0.1:{self.port}"

    async def _handler(self, ws):
        self.connections += 1
        task, step, n_calls = "", 0, 0
        async for raw in ws:
            m = json.loads(raw if isinstance(raw, str) else raw.decode())
            _camel = lambda k: re.sub(r"_([a-z])", lambda x: x.group(1).upper(), k)
            m = {_camel(k): v for k, v in m.items()}
            if "setup" in m:
                self.setups.append(m["setup"])
                await ws.send(json.dumps({"setupComplete": {}}))
                await ws.send(json.dumps({"sessionResumptionUpdate": {"newHandle": f"h{self.connections}", "resumable": True}}))
                continue
            self.log.append(("raw", list(m.keys())))
            texts, has_img = [], False
            for turn in (m.get("clientContent") or {}).get("turns", []):
                for p in turn.get("parts", []):
                    if "text" in p: texts.append(p["text"])
                    if "inlineData" in p or "inline_data" in p: has_img = True
            if m.get("realtimeInput"):
                self.log.append("realtime-input")
                continue
            if "toolResponse" in m:
                self.log.append("tool-response")
                continue
            if not texts:
                continue
            text = "\n".join(texts)
            obs = re.search(r"observationID:\s*(\S+)", text)
            self.log.append(("client", text[:80].replace("\n", " | "), has_img))
            if "Task:" in text or "New request from the user:" in text:
                task = re.split(r"Task:|New request from the user:", text)[-1].strip().splitlines()[-1]
                step = 0
            elif not has_img:
                continue
            if self.drop_next:
                self.drop_next = False
                await ws.close()
                return
            cmds = self.script(task, step)
            step += 1
            if cmds is None:
                await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))
                continue
            if obs is None:
                continue
            await ws.send(json.dumps({"toolCall": {"functionCalls": [{
                "id": f"c{self.connections}-{len(self.log)}", "name": "computer",
                "args": {"commands": cmds, "observationID": obs.group(1)}}]}}))
