"""HTTP side: Twilio webhooks, the public song page and the approval page."""
from __future__ import annotations

import asyncio
import base64
import hmac
import html
import logging
import contextlib

from aiohttp import web
from twilio.request_validator import RequestValidator

from .call import Calls
from .config import Settings
from .host import Host
from .songfile import song_so_far, wav
from .store import Store

log = logging.getLogger("app")
STYLE = ("<meta charset=utf-8><meta name=viewport content='width=device-width'><style>body{font:18px/1.55 system-ui;max-width:680px;"
         "margin:48px auto;padding:0 20px;background:#17120f;color:#f6ead9}a{color:#e8a33d}h1{font-size:40px;line-height:1.1}"
         "audio{width:100%}button{font:inherit;padding:8px 16px;border:0;border-radius:8px;background:#e8a33d;margin-right:8px}</style>")


@web.middleware
async def headers(request, handler):
    try:
        r = await handler(request)
    except web.HTTPException as e:
        r = e
    except Exception:
        log.exception("request failed")
        r = web.Response(status=500, text="Something went wrong.")
    if not r.prepared:
        r.headers.update({"X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin", "X-Frame-Options": "DENY",
                          "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; media-src 'self'; "
                                                     "form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
                          "Strict-Transport-Security": "max-age=31536000"})
    if isinstance(r, web.HTTPException):
        raise r
    return r


class App:
    def __init__(self, s: Settings, host: Host | None = None):
        self.s, self.store = s, Store(s.data_dir, s.secret)
        self.calls = Calls(s, self.store, host or Host(s))
        self.validator = RequestValidator(s.auth_token)
        self.cache: tuple = (None, b"")
        self.building = asyncio.Lock()

    async def _twilio(self, request: web.Request, path: str) -> dict:
        """Only Twilio may start or steer a call."""
        try:
            form = dict(await request.post())
        except (LookupError, ValueError):
            raise web.HTTPBadRequest(text="bad form")
        sig = request.headers.get("X-Twilio-Signature", "")
        if any(not isinstance(v, str) for v in form.values()) or not self.validator.validate(
                f"https://{self.s.public_host}{path}", form, sig):
            raise web.HTTPForbidden(text="bad signature")
        if not form.get("CallSid"):
            raise web.HTTPBadRequest(text="no call")
        return form

    async def voice(self, request):
        f = await self._twilio(request, "/voice")
        return web.Response(text=self.calls.begin(f["CallSid"], f.get("From", "unknown")), content_type="text/xml")

    async def next(self, request):
        f = await self._twilio(request, "/next")
        if f.get("CallStatus") in ("completed", "failed", "canceled", "busy", "no-answer"):
            self.calls.finish(f["CallSid"])
            return web.Response(text="<Response/>", content_type="text/xml")
        return web.Response(text=self.calls.next(f["CallSid"], f.get("SessionStatus", "")), content_type="text/xml")

    async def status(self, request):
        f = await self._twilio(request, "/status")
        if f.get("CallStatus") in ("completed", "failed", "canceled", "busy", "no-answer"):
            self.calls.finish(f["CallSid"])
        return web.Response(status=204)

    async def home(self, request):
        n = self.store.voices()
        return web.Response(content_type="text/html", text=(
            f"<!doctype html><html lang=en><title>The Neverending Song</title>{STYLE}<h1>The Neverending Song</h1>"
            f"<p>Call Barnaby Brass, sing him five bad seconds, and hear yourself in the band.</p>"
            f"<p><b>{n}</b> {'voice' if n == 1 else 'voices'} so far.</p><audio controls preload=none src=/song.wav></audio>"
            "<p>Barnaby is an A.I. character. We keep a voice only when its caller says yes, and a person listens before it "
            "joins the song. Phone numbers are stored only as a scrambled code. To leave the song, call and say "
            "&ldquo;delete my voice&rdquo;, or press 9.</p></html>"))

    async def song(self, request):
        v = self.store.version
        async with self.building:
            if self.cache[0] != v:
                stems = await asyncio.to_thread(self.store.stems, 12)
                self.cache = (v, await asyncio.to_thread(lambda: wav(song_so_far(stems))))
        return web.Response(body=self.cache[1], content_type="audio/wav", headers={"Cache-Control": "no-cache"})

    # ---- approval page
    async def _admin(self, request):
        given = ""
        head = request.headers.get("Authorization", "")
        if head.startswith("Basic "):
            try:
                given = base64.b64decode(head[6:]).decode().partition(":")[2]
            except ValueError:
                pass
        if not hmac.compare_digest(given.encode(), self.s.admin_password.encode()):
            if head:
                await asyncio.sleep(1)      # slow guessing down without locking the owner out
            raise web.HTTPUnauthorized(headers={"WWW-Authenticate": 'Basic realm="Barnaby"'})

    async def admin(self, request):
        await self._admin(request)
        rows = "".join(
            f"<p>#{i} {html.escape(kind)} <audio controls preload=none src=/admin/bar/{i}.wav></audio><form method=post action=/admin/bar/{i}>"
            "<button name=status value=approved>Add to the song</button><button name=status value=rejected>Reject</button></form></p>"
            for i, kind, _ in self.store.pending())
        return web.Response(content_type="text/html", headers={"Cache-Control": "no-store"}, text=(
            f"<!doctype html><html lang=en><title>Approve voices</title>{STYLE}<h1>Waiting for you</h1>"
            f"<p>Reject swearing, names, private details and tunes you recognise.</p>{rows or '<p>Nothing waiting.</p>'}</html>"))

    async def bar_audio(self, request):
        await self._admin(request)
        x = self.store.stem(int(request.match_info["id"]))
        if x is None:
            raise web.HTTPNotFound()
        return web.Response(body=wav(x * 3), content_type="audio/wav", headers={"Cache-Control": "no-store"})

    async def judge_bar(self, request):
        await self._admin(request)
        if request.headers.get("Origin") != f"https://{self.s.public_host}":
            raise web.HTTPForbidden(text="wrong origin")
        status = (await request.post()).get("status")
        if status not in ("approved", "rejected"):
            raise web.HTTPBadRequest()
        change = self.store.approve if status == "approved" else self.store.delete_bar
        await asyncio.to_thread(change, int(request.match_info["id"]))
        raise web.HTTPSeeOther("/admin")

    async def health(self, request):
        return web.json_response({"ok": True, "live_calls": len(self.calls.live)})

    def build(self) -> web.Application:
        app = web.Application(middlewares=[headers], client_max_size=64 * 1024)
        app.add_routes([
            web.post("/voice", self.voice), web.post("/next", self.next), web.post("/status", self.status),
            web.get("/relay/{sid}/{code}", self.calls.relay), web.get("/studio/{sid}/{code}", self.calls.studio),
            web.get("/", self.home), web.get("/song.wav", self.song), web.get("/health", self.health),
            web.get("/admin", self.admin), web.get(r"/admin/bar/{id:\d{1,9}}.wav", self.bar_audio),
            web.post(r"/admin/bar/{id:\d{1,9}}", self.judge_bar)])

        async def sweeper(_):
            async def loop():
                while True:
                    await asyncio.sleep(15)
                    self.calls.sweep()
            task = asyncio.create_task(loop())
            yield
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        app.cleanup_ctx.append(sweeper)

        async def close(_):
            self.store.close()
        app.on_cleanup.append(close)
        return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    s = Settings.load()
    web.run_app(App(s).build(), port=s.port, access_log=None)
