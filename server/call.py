"""One phone call. It alternates between two Twilio connections:

  Conversation Relay  Barnaby talks and listens (speech in, text out)
  Media Streams       the studio: raw audio, so we can hear the singing itself

/next is asked for the next step each time one of them closes."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from xml.sax.saxutils import quoteattr

import numpy as np
from aiohttp import WSMsgType, web

from song import band, make
from song.audio import SR, mulaw_decode, mulaw_encode

from .host import AGAIN, consent, takes_it_back, wants_delete, wants_out, yes_no
from .songfile import song_so_far

log = logging.getLogger("call")
SING_SECONDS = 5.6
MAX_TAKES = 3
TAKE_NEEDS = 75         # seconds a take, its playback and the consent question can need
NUMBER = re.compile(r"\+[1-9]\d{6,14}")
# what Twilio sends as the caller when the number is withheld
WITHHELD = {"+266696687", "+7378742833", "+2562533", "+8566696", "+8656696", "+86282452253"}
REJECT = '<Response><Reject reason="busy"/></Response>'      # not answered, so not billed
OVER = (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR)
KEEP_Q = "So, may I keep your voice in the song, for the next callers to hear? Say yes or no."
KEEP_Q2 = "I want to be sure. Press 1 and I keep your voice in the song. Press 2 and I don't."
DELETE_HOW = "To delete every recording of yours, press 9."
GREETING = ("Hey hey! Barnaby Brass here, the last bandleader in town. I'm an A.I., the band's a computer, but the song "
            "is all people, and it never ends. Give me five seconds of la la la and I'll put you in it. "
            "I only keep your voice if you say so. Ready?")


@dataclass
class Session:
    sid: str
    caller: str
    earlier_calls: int = 0
    phase: str = "intro"            # intro, sing, react, listen, bye
    started: float = field(default_factory=time.monotonic)
    takes: int = 0
    silent: int = 0
    result: dict | None = None
    comment: asyncio.Task | None = None
    nonce: str = ""
    failures: int = 0
    repeats: int = 0
    given: str = ""                 # the phase our last TwiML was for
    hidden: bool = False            # number withheld, so we could never delete on request
    deleted: int | None = None      # pressed 9 in the studio: how many voices that removed


class Calls:
    def __init__(self, settings, store, host):
        self.s, self.store, self.host = settings, store, host
        self.live: dict[str, Session] = {}
        self.groove = mulaw_encode(band.groove()).tobytes()
        self.vamp = mulaw_encode(band.limit(band.drums(False) * 0.5)).tobytes()

    # ---- passes: each socket needs a fresh one-time code that only our TwiML carries
    def _pass(self, call: Session) -> str:
        call.nonce = secrets.token_hex(12)
        return self._sign(call)

    def _sign(self, call: Session) -> str:
        msg = f"{call.sid}|{call.phase}|{call.nonce}".encode()
        return hmac.new(self.s.secret.encode(), msg, hashlib.sha256).hexdigest()

    def _holder(self, request: web.Request, phases) -> Session:
        """Who this socket belongs to. Checked before the upgrade, so strangers never get a socket at all."""
        call = self.live.get(request.match_info["sid"])
        if not call or not call.nonce or call.phase not in phases or not hmac.compare_digest(
                self._sign(call).encode(), request.match_info["code"].encode("utf-8", "replace")):
            raise web.HTTPForbidden(text="no pass")
        return call

    @staticmethod
    def _use(call: Session, nonce: str, sid) -> bool:
        """A pass opens one socket, once."""
        if sid != call.sid or not nonce or call.nonce != nonce:
            return False
        call.nonce = ""
        return True

    # ---- TwiML
    def twiml(self, call: Session) -> str:
        host = self.s.public_host
        call.given = call.phase
        ticket = f"{call.sid}/{self._pass(call)}"
        if call.phase in ("intro", "react"):
            attrs = {"url": f"wss://{host}/relay/{ticket}", "dtmfDetection": "true", "ignoreBackchannel": "true",
                     "interruptible": "any", "language": "en-US",
                     "hints": "la la la, boom, Barnaby, yes, no, again, keep it, delete my voice"}
            if self.s.voice:
                attrs["voice"] = self.s.voice
            if call.phase == "intro":
                attrs["welcomeGreeting"] = GREETING
            body = "<ConversationRelay " + " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items())
            tail = "</ConversationRelay>"
        elif call.phase in ("sing", "listen"):
            body, tail = f'<Stream url="wss://{host}/studio/{ticket}"', "</Stream>"
        else:
            return "<Response><Hangup/></Response>"
        return (f'<?xml version="1.0" encoding="UTF-8"?><Response><Connect action="https://{host}/next">{body}>'
                f'{tail}</Connect></Response>')

    @staticmethod
    def say(text: str) -> str:
        return f"<Response><Say>{text}</Say><Hangup/></Response>"

    def begin(self, sid: str, number: str) -> str:
        self.sweep()
        if sid in self.live:                       # Twilio retried the webhook
            return self.twiml(self.live[sid])
        hidden = not NUMBER.fullmatch(number) or number in WITHHELD
        caller = self.store.caller_id("withheld" if hidden else number)
        if self.store.calls_today(caller) >= self.s.calls_per_caller * (4 if hidden else 1):
            log.warning("refused: caller limit")
            return REJECT
        if self.store.minutes_today(self.s.max_call_seconds) >= self.s.daily_minutes:
            log.warning("refused: daily minutes used up")
            return REJECT
        earlier = self.store.start_call(sid, caller)
        if len(self.live) >= self.s.concurrent_calls:
            self.store.end_call(sid, 10)            # answered, so it counts towards the limits
            return self.say("Barnaby's studio is full this very second. Give him five minutes and call right back!")
        call = self.live[sid] = Session(sid, caller, 0 if hidden else earlier, hidden=hidden)
        return self.twiml(call)

    def next(self, sid: str, status: str) -> str:
        call = self.live.get(sid)
        if not call:
            return self.say("Thanks for calling. Goodbye!")
        if status == "failed":
            call.failures += 1
            if call.failures > 1:
                self.finish(sid)
                return self.say("The band has hit a wrong note. Please call again in a minute!")
        elif call.phase != call.given:
            call.failures = call.repeats = 0
        else:
            # Nothing moved on. An unused pass is most likely Twilio asking twice, so be patient with that.
            if call.nonce:
                call.repeats += 1
            else:
                call.failures += 1
            if call.failures > 2 or call.repeats > 8:
                self.finish(sid)
                return self.say("The band has hit a wrong note. Please call again in a minute!")
        if call.phase not in ("react", "bye") and self.left(call) < 40:
            self.finish(sid)
            return self.say("That's our time, superstar! Call again soon. Goodbye!")
        xml = self.twiml(call)
        if call.phase == "bye":
            self.finish(sid)
        return xml

    def finish(self, sid: str) -> None:
        call = self.live.pop(sid, None)
        if call:
            if call.comment:
                call.comment.cancel()
            self.store.end_call(sid, min(time.monotonic() - call.started, self.s.max_call_seconds + 30))

    def sweep(self) -> None:
        """Drop calls whose hang-up we never heard about."""
        for sid, c in list(self.live.items()):
            if time.monotonic() - c.started > self.s.max_call_seconds + 30:
                self.finish(sid)

    def left(self, call: Session) -> float:
        return self.s.max_call_seconds - (time.monotonic() - call.started)

    async def wait(self, seconds: float) -> None:
        await asyncio.sleep(seconds * self.s.clock)

    async def _first(self, ws, want: str, key: str):
        """The opening message, which must arrive quickly."""
        async with asyncio.timeout(5):
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    return None
                d = parse(m.data)
                if d.get(key) == want:
                    return d
                if d.get(key) != "connected":
                    return None
        return None

    # ---- Conversation Relay: Barnaby talks
    async def relay(self, request: web.Request) -> web.WebSocketResponse:
        call = self._holder(request, ("intro", "react"))
        nonce = call.nonce
        ws = web.WebSocketResponse(max_msg_size=64 * 1024, heartbeat=30)
        await ws.prepare(request)
        try:
            d = await self._first(ws, "setup", "type")
        except TimeoutError:
            d = None
        if not d or not self._use(call, nonce, d.get("callSid")):
            await ws.close(code=1008)
            return ws
        try:
            await Talk(self, ws, call).run()
        except (ConnectionError, RuntimeError):
            log.info("caller left while talking")
        except Exception:
            log.exception("talk failed")
            call.phase = "bye"
        if not ws.closed:
            with contextlib.suppress(Exception):
                await ws.close()
        return ws

    # ---- Media Streams: the caller sings
    async def studio(self, request: web.Request) -> web.WebSocketResponse:
        call = self._holder(request, ("sing", "listen"))
        nonce = call.nonce
        ws = web.WebSocketResponse(max_msg_size=256 * 1024, heartbeat=30)
        await ws.prepare(request)
        try:
            d = await self._first(ws, "start", "event")
        except TimeoutError:
            d = None
        if not d or not self._use(call, nonce, sub(d, "start").get("callSid")):
            await ws.close(code=1008)
            return ws
        try:
            await Studio(self, ws, call, str(d.get("streamSid", ""))).run()
        except (ConnectionError, RuntimeError):
            log.info("caller left while singing")
        except Exception:
            log.exception("studio failed")
            call.result, call.phase = {"kind": "error", "facts": {}}, "react"
        if not ws.closed:
            with contextlib.suppress(Exception):
                await ws.close()
        return ws


def parse(data: str) -> dict:
    try:
        d = json.loads(data)
    except (ValueError, RecursionError):
        return {}
    return d if isinstance(d, dict) else {}


def sub(d: dict, key: str) -> dict:
    v = d.get(key)
    return v if isinstance(v, dict) else {}


class Talk:
    def __init__(self, calls: Calls, ws, call: Session):
        self.c, self.ws, self.call = calls, ws, call
        self.quiet_until = 0.0
        self.turns = self.refusals = self.nudges = self.asked = 0
        self.done = False
        self.question_heard = True      # False when the caller cut in before the consent question
        self.question_at = 0.0          # earliest moment the question can have been spoken
        self.kept: int | None = None
        self.withdrawn = False
        self.keys_only = False          # after "can you delete my voice?" a spoken yes could mean either

    async def say(self, text: str) -> None:
        await self.ws.send_str(json.dumps({"type": "text", "token": text, "last": True}))
        self.question_heard = True
        start = max(time.monotonic(), self.quiet_until)
        self.question_at = start + 0.6 * speaking_time(text.partition("keep your voice")[0]) * self.c.s.clock
        self.quiet_until = start + speaking_time(text) * self.c.s.clock

    async def leave(self, phase: str) -> None:
        """Let the last sentence finish, then move the call on."""
        self.done = True
        self.call.phase = phase
        while (left := self.quiet_until - time.monotonic() + 0.3 * self.c.s.clock) > 0 and self.c.left(self.call) > -20:
            try:
                m = await asyncio.wait_for(self.ws.receive(), left)
            except TimeoutError:
                break
            if m.type in OVER:
                return
            if m.type == WSMsgType.TEXT:
                await self.last_words(parse(m.data))
        await self.ws.send_str(json.dumps({"type": "end", "handoffData": json.dumps({"next": phase})}))

    def asked_already(self) -> bool:
        """Has the caller really been asked? A yes to something else is not consent."""
        return self.question_heard and time.monotonic() >= self.question_at

    async def last_words(self, d: dict) -> None:
        """People change their minds while Barnaby says goodbye. That still counts."""
        kind, text = d.get("type"), str(d.get("voicePrompt") or "")[:500]
        if kind == "interrupt":
            self.quiet_until = time.monotonic() + 8 * self.c.s.clock        # their words come next
        elif kind == "prompt" and text:
            done = wants_out(text) or "thank" in text.lower()
            self.quiet_until = time.monotonic() + (2 if done else 8) * self.c.s.clock   # "hold on..." needs room
        delete = wants_delete(text)
        if delete == "ask" and not self.withdrawn and not self.keys_only:
            self.keys_only = True
            await self.say(DELETE_HOW)
            self.quiet_until += 6 * self.c.s.clock
            return
        everything = delete == "yes" or (kind == "dtmf" and str(d.get("digit")) == "9")
        regret = self.kept is not None and ((kind == "dtmf" and str(d.get("digit")) == "2") or takes_it_back(text))
        if self.withdrawn or not (everything or regret):
            return
        self.withdrawn = True
        if everything and not self.call.hidden:
            await asyncio.to_thread(self.c.store.delete_bars, self.call.caller)
        elif self.kept is not None:
            await asyncio.to_thread(self.c.store.delete_bar, self.kept)
        await self.say("Understood. Your voice is deleted.")

    async def run(self) -> None:
        if self.call.phase == "intro":
            self.quiet_until = time.monotonic() + speaking_time(GREETING) * self.c.s.clock
        else:
            await self.open_react()
        while not self.done:
            if self.c.left(self.call) < 20:
                await self.goodbye("That's our time, superstar!")
                break
            wait = max(0.0, self.quiet_until - time.monotonic()) + 7 * self.c.s.clock
            try:
                m = await asyncio.wait_for(self.ws.receive(), wait)
            except TimeoutError:
                await self.nudge()
                continue
            if m.type in OVER:
                return
            if m.type != WSMsgType.TEXT:
                continue
            d = parse(m.data)
            if d.get("type") == "interrupt":
                self.quiet_until = time.monotonic()
                self.question_heard = "keep your voice" in str(d.get("utteranceUntilInterrupt") or "").lower()
                if self.question_heard:
                    self.question_at = 0.0
            elif d.get("type") == "error":
                log.warning("relay error: %.200s", d.get("description"))
            elif d.get("type") == "dtmf":
                await self.key(str(d.get("digit")))
            elif d.get("type") == "prompt" and d.get("last", True):
                text = str(d.get("voicePrompt") or "").strip()[:500]
                if text:
                    self.nudges = 0
                    await self.heard(text)

    async def key(self, digit: str) -> None:
        if digit == "9":
            await self.delete()
        elif self.call.phase == "react" and self.keepable():
            if digit == "1":
                await (self.keep(True) if self.asked > 1 or self.asked_already() else self.ask_again())
            elif digit == "2":
                await self.keep(False)
        elif digit == "1":
            await self.to_singing("Here we go!")

    async def heard(self, text: str) -> None:
        delete = wants_delete(text)
        if delete == "yes":
            return await self.delete()
        if delete == "ask":
            self.keys_only = True
            return await self.say(DELETE_HOW + (" Otherwise, are you ready to sing?" if self.call.phase == "intro" else " Otherwise: " + KEEP_Q2))
        if wants_out(text):
            return await self.goodbye("")
        await (self.intro(text) if self.call.phase == "intro" else self.react(text))

    # intro
    async def intro(self, text: str) -> None:
        answer = yes_no(text)
        self.turns += 1
        if answer is True:
            return await self.to_singing("Beautiful! Listen to the band, wait for the count, then sing when it goes quiet.")
        if answer is False:
            self.refusals += 1
            if self.refusals == 1:
                return await self.say(self.c.host.script("persuade") + " Shall we?")
            return await self.listen_instead()
        if self.turns >= 3:
            return await self.to_singing("Enough of my chatter! Wait for the count, then sing when it goes quiet.")
        line = await self.c.host.line("answer", "The caller said something before singing. Answer briefly, then stop.", said=text)
        await self.say(line + " Now, are you ready to sing?")

    async def to_singing(self, text: str) -> None:
        if self.call.takes >= MAX_TAKES:
            return await self.goodbye("My band needs a breather after all that!")
        if self.c.left(self.call) < TAKE_NEEDS:
            return await self.goodbye("That's our time, superstar!")
        await self.say(text)
        await self.leave("sing")

    async def listen_instead(self) -> None:
        if self.c.store.voices():
            await self.say("Fair enough! Then sit back and hear what the others made.")
            return await self.leave("listen")
        await self.goodbye("Fair enough! The microphone stays warm for you.")

    # after singing
    def keepable(self) -> bool:
        return not self.call.hidden and (self.call.result or {}).get("stem") is not None

    async def open_react(self) -> None:
        if self.call.deleted is not None:
            return await self.delete(self.call.deleted)
        r = self.call.result or {"kind": "error"}
        if r["kind"] == "listened":
            return await self.goodbye("That's them. Every one a stranger. Change your mind, and there's a spot for you!")
        if r["kind"] == "error":
            self.call.silent += 1
            if self.call.silent > 1:
                return await self.goodbye("My tape machine has given up on me tonight. Please try me again later!")
            return await self.to_singing("Oh dear, that was my old tape machine, not you! Once more, after the count.")
        if r["kind"] == "silence":
            self.call.silent += 1
            if self.call.silent > 1:
                return await self.goodbye("I still can't hear you, and I blame this old telephone. Do try me again from another one!")
            return await self.to_singing("I couldn't hear you there, and I blame my microphone! Nice and loud this time. "
                                         "Even just boom, tss, boom, tss. After the count!")
        kind = "react_rhythm" if r["kind"] != "sung" else "react_sung"
        line = self.c.host.script(kind)
        if self.call.comment:
            with contextlib.suppress(Exception):
                line = await asyncio.wait_for(asyncio.shield(self.call.comment), 1.0)
        if self.call.hidden:
            return await self.goodbye(f"{line} Your number is hidden, so I could never find your voice again to delete it. "
                                      "That means I won't keep it. Call with your number showing to join the song!")
        if self.c.left(self.call) < 35:
            return await self.goodbye(f"{line} We're out of time, so I won't keep that one. Call again!")
        self.asked = 1
        await self.say(f"{line} {KEEP_Q}")

    async def react(self, text: str) -> None:
        if AGAIN.search(text) and yes_no(text) is not False:
            return await self.to_singing("Again! That's the spirit. Wait for the count.")
        if not self.keepable():
            return await self.goodbye("")
        answer = consent(text)
        if answer is False or (answer and self.asked_already() and not self.keys_only):
            return await self.keep(answer)
        await self.ask_again()

    async def ask_again(self) -> None:
        self.asked += 1
        if self.asked > 2:
            return await self.keep(False)       # no clear yes means no
        await self.say(KEEP_Q2)

    async def keep(self, ok: bool) -> None:
        r, self.call.result = self.call.result, {"kind": "kept"}
        if ok:
            self.kept = await asyncio.to_thread(self.c.store.add_bar, self.call.caller, r["kind"], r["stem"])
            text = ("Wonderful! My producer listens first, then you join the song. Call back and hear who sings with you. "
                    "And if you ever want out, just say, delete my voice.")
        else:
            text = "Then it stays between you, me and the drummer. It's already gone."
        await self.goodbye(text)

    async def delete(self, n: int = 0) -> None:
        self.withdrawn = True
        n += 0 if self.call.hidden else await asyncio.to_thread(self.c.store.delete_bars, self.call.caller)
        self.call.result = {"kind": "deleted"}
        await self.goodbye("Done. Your voice is out of the song and deleted." if n
                           else "I have no recording of yours. Nothing to delete, and nothing kept.")

    async def goodbye(self, text: str) -> None:
        await self.say((text + " " + self.c.host.script("bye") + " Goodbye!").strip())
        await self.leave("bye")

    async def nudge(self) -> None:
        self.nudges += 1
        if self.call.phase == "intro":
            if self.nudges == 1:
                return await self.say("Shy? So was I, in nineteen seventy never. Just say go, and I'll count you in.")
            return await self.to_singing("I'll take that silence as nerves. Listen for the count, then sing!")
        await self.ask_again()


def speaking_time(text: str) -> float:
    return 0.6 + len(text) / 14


class Studio:
    def __init__(self, calls: Calls, ws, call: Session, stream: str):
        self.c, self.ws, self.call, self.stream = calls, ws, call, stream
        self.marks: set[str] = set()
        self.audio = bytearray()
        self.capturing = False
        self.gone = False
        self.news = asyncio.Event()

    async def play(self, audio: bytes, mark: str) -> None:
        for i in range(0, len(audio), SR):
            await self.ws.send_str(json.dumps({"event": "media", "streamSid": self.stream,
                                               "media": {"payload": base64.b64encode(audio[i:i + SR]).decode()}}))
        await self.ws.send_str(json.dumps({"event": "mark", "streamSid": self.stream, "mark": {"name": mark}}))

    async def reader(self) -> None:
        async for m in self.ws:
            if m.type != WSMsgType.TEXT:
                continue
            d = parse(m.data)
            e = d.get("event")
            if e == "media" and self.capturing:
                with contextlib.suppress(ValueError, TypeError):
                    self.audio += base64.b64decode(sub(d, "media").get("payload") or "")
                if len(self.audio) >= SING_SECONDS * SR:
                    self.capturing = False
                    self.news.set()
            elif e == "mark":
                name = str(sub(d, "mark").get("name"))
                if name == "sing" and name not in self.marks:
                    self.capturing = True       # here, not in sing(): audio can already be queued behind the mark
                self.marks.add(name)
                self.news.set()
            elif e == "dtmf" and str(sub(d, "dtmf").get("digit")) == "9":
                n = 0 if self.call.hidden else await asyncio.to_thread(self.c.store.delete_bars, self.call.caller)
                self.call.deleted = (self.call.deleted or 0) + n
            elif e == "stop":
                break
        self.gone = True
        self.news.set()

    async def until(self, ready, seconds: float) -> bool:
        """Wait for something from Twilio, but never for ever. This is a safety limit, so it always runs in
        real seconds: cutting it short under load would throw away a good take."""
        end = time.monotonic() + seconds
        while not ready():
            if self.gone:
                raise ConnectionError("caller hung up")
            left = end - time.monotonic()
            if left <= 0:
                return False
            self.news.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.news.wait(), left)
        return True

    async def run(self) -> None:
        task = asyncio.create_task(self.reader())
        try:
            await (self.listen() if self.call.phase == "listen" else self.sing())
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def listen(self) -> None:
        stems = await asyncio.to_thread(self.c.store.stems, 4)
        mix = await asyncio.to_thread(song_so_far, stems)
        await self.play(mulaw_encode(mix).tobytes(), "done")
        await self.until(lambda: "done" in self.marks, len(mix) / SR + 6)
        self.call.result, self.call.phase = {"kind": "listened", "facts": {}}, "react"

    async def sing(self) -> None:
        self.call.takes += 1
        await self.play(self.c.groove, "sing")
        if not await self.until(lambda: "sing" in self.marks, len(self.c.groove) / SR + 6):
            self.capturing = True               # the mark got lost: listen anyway
        await self.until(lambda: len(self.audio) >= SING_SECONDS * SR, SING_SECONDS + 4)
        self.capturing = False
        await self.play(self.c.vamp, "vamp")        # the band keeps time while we mix
        x = mulaw_decode(np.frombuffer(bytes(self.audio), np.uint8))
        self.audio = bytearray()
        others = await asyncio.to_thread(self.c.store.stems, 4, self.call.caller)
        r = await asyncio.to_thread(make, x, others)
        self.call.result = {"kind": r["kind"], "facts": r["facts"], "stem": r["stem"]}
        await self.ws.send_str(json.dumps({"event": "clear", "streamSid": self.stream}))
        if r["mix"] is not None:
            # write Barnaby's reaction while the caller listens, so there is no pause after it
            self.call.comment = asyncio.create_task(self.comment(r))
            out = mulaw_encode(r["mix"]).tobytes()
            await self.play(out, "done")
            await self.until(lambda: "done" in self.marks, len(out) / SR + 6)
        self.call.phase = "react"

    async def comment(self, r: dict) -> str:
        f = r["facts"]
        if r["kind"] != "sung":
            kind = "react_rhythm"
        elif f.get("tempo") == "rushing":
            kind = "react_rushing"
        elif f.get("timing_loose_ms", 0) > 60 or f.get("tempo") == "dragging":
            kind = "react_late"
        else:
            kind = "react_sung"
        told = {k: f[k] for k in ("notes", "range_semitones", "tempo", "off_pitch_cents", "timing_loose_ms") if k in f}
        # The engine takes talking for singing about one time in seven, so never insist on "sang".
        told["did"] = "sang, or perhaps spoke musically" if r["kind"] == "sung" else "spoke or made drum sounds"
        told["earlier_calls"] = self.call.earlier_calls
        return await self.c.host.line(kind, "The caller just heard themselves mixed into the band. React with delight to "
                                            "one specific thing about how they did it. Do not ask a question.", told)

