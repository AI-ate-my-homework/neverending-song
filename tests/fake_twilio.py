"""A pretend Twilio: signs webhooks, follows our TwiML, and plays a scripted caller. No phone, no cost."""
from __future__ import annotations

import asyncio
import base64
import json
import xml.etree.ElementTree as ET

import aiohttp
import numpy as np
from twilio.request_validator import RequestValidator

from song.audio import SR, mulaw_encode, phone_line

TOKEN, HOST = "test-token", "song.test"


class Caller:
    """replies: what the caller says each time Barnaby finishes a line. A string is speech, '#1' a key press,
    None is silence, 'HANGUP' ends the call. takes: audio for each time they are asked to sing."""

    def __init__(self, http: aiohttp.ClientSession, base: str, replies=(), takes=(), sid="CA1", number="+15550001111"):
        self.http, self.base, self.sid, self.number = http, base, sid, number
        self.replies, self.takes = list(replies), list(takes)
        self.cues: dict[str, list[dict]] = {}   # raw messages to send when Barnaby says something containing the key
        self.heard: list[str] = []      # everything Barnaby said
        self.played: list[bytes] = []   # audio we were sent, one entry per studio visit
        self.path: list[str] = []
        self.hung_up = False

    async def post(self, path: str, sign=True, **extra) -> tuple[int, str]:
        form = {"CallSid": self.sid, "From": self.number, "CallStatus": "in-progress", **extra}
        sig = RequestValidator(TOKEN).compute_signature(f"https://{HOST}{path}", form) if sign else "nope"
        async with self.http.post(self.base + path, data=form, headers={"X-Twilio-Signature": sig}) as r:
            return r.status, await r.text()

    async def call(self, max_steps: int = 14) -> "Caller":
        _, xml = await self.post("/voice")
        for _ in range(max_steps):
            root = ET.fromstring(xml)
            con = root.find("Connect")
            if con is None:
                self.path.append("hangup" if root.find("Hangup") is not None else "empty")
                self.heard += [s.text for s in root.findall("Say")]
                return self
            node = con[0]
            params = {p.get("name"): p.get("value") for p in node.findall("Parameter")}
            self.path.append(node.tag)
            await (self.relay if node.tag == "ConversationRelay" else self.studio)(node, params)
            if self.hung_up:
                await self.post("/status", CallStatus="completed")
                return self
            _, xml = await self.post("/next", SessionStatus="ended")
        raise AssertionError(f"call never ended: {self.path}")

    @staticmethod
    def route(node) -> str:
        assert node.get("url").startswith(f"wss://{HOST}/")
        return node.get("url").removeprefix(f"wss://{HOST}")

    async def relay(self, node, params) -> None:
        async with self.http.ws_connect(self.base + self.route(node)) as ws:
            await ws.send_json({"type": "setup", "callSid": self.sid, "customParameters": params})
            if node.get("welcomeGreeting"):
                self.heard.append(node.get("welcomeGreeting"))
                await self.answer(ws)
            async for m in ws:
                if m.type != aiohttp.WSMsgType.TEXT:
                    break
                d = json.loads(m.data)
                if d["type"] == "text":
                    self.heard.append(d["token"])
                    await self.answer(ws)
                elif d["type"] == "end":
                    break
                if self.hung_up:
                    break

    async def answer(self, ws) -> None:
        for cue in [c for c in self.cues if c in self.heard[-1]]:
            for m in self.cues.pop(cue):
                if "sleep" in m:
                    await asyncio.sleep(m["sleep"])
                else:
                    await ws.send_json(m)
            return
        if not self.replies:
            return
        said = self.heard[-1]
        if not (said.rstrip().endswith("?") or "yes or no" in said or "Press 1" in said or "say go" in said):
            return
        r = self.replies.pop(0)
        if r is None:
            return
        if r == "HANGUP":
            self.hung_up = True
            return
        # the caller answers just as the sentence ends
        await ws.send_json({"type": "interrupt", "utteranceUntilInterrupt": said, "durationUntilInterruptMs": 1})
        if r.startswith("#"):
            await ws.send_json({"type": "dtmf", "digit": r[1:]})
        else:
            await ws.send_json({"type": "prompt", "voicePrompt": r, "lang": "en-US", "last": True})

    async def studio(self, node, params) -> None:
        got = bytearray()
        async with self.http.ws_connect(self.base + self.route(node)) as ws:
            await ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
            await ws.send_json({"event": "start", "streamSid": "MZ1", "start": {"callSid": self.sid, "customParameters": params}})
            async for m in ws:
                if m.type != aiohttp.WSMsgType.TEXT:
                    break
                d = json.loads(m.data)
                if d["event"] == "media":
                    got += base64.b64decode(d["media"]["payload"])
                elif d["event"] == "clear":
                    got.clear()
                elif d["event"] == "mark":
                    await ws.send_json({"event": "mark", "mark": d["mark"]})
                    if d["mark"]["name"] == "sing":
                        x = self.takes.pop(0) if self.takes else np.zeros(6 * SR)
                        if x is None:
                            self.hung_up = True
                            await ws.close()
                            break
                        b = mulaw_encode(phone_line(np.r_[x, np.zeros(6 * SR)][:6 * SR]) if np.any(x) else x).tobytes()
                        for i in range(0, len(b), 160):
                            await ws.send_json({"event": "media", "media": {"track": "inbound",
                                                "payload": base64.b64encode(b[i:i + 160]).decode()}})
        self.played.append(bytes(got))
