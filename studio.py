"""Local test studio: sing into the computer's microphone, hear yourself in the band.
Listens on this computer only. Recordings stay in the recordings folder."""
import csv
import datetime
import io
import json
import pathlib
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf

from song import band, make
from song.audio import SR, phone_line, resample, save

ROOT = pathlib.Path(__file__).resolve().parent
REC = ROOT / "recordings"
NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[a-z0-9]{1,20}")
LOCK = threading.Lock()

PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>The Neverending Song: test studio</title>
<style>body{font:18px/1.5 system-ui;max-width:640px;margin:40px auto;padding:0 20px;background:#17120f;color:#f6ead9}
button{font:inherit;padding:12px 22px;border:0;border-radius:8px;background:#e8a33d;color:#17120f;cursor:pointer;margin:6px 6px 6px 0}
button:disabled{opacity:.4}input{font:inherit;padding:10px;border-radius:8px;border:1px solid #6b5a48;background:#241c17;color:inherit}
#big{font-size:44px;min-height:70px;font-weight:700}audio{width:100%}[hidden]{display:none!important}label{display:block;margin:14px 0 4px}</style>
<h1>The Neverending Song</h1>
<p>Press start. The band plays, then counts <b>1, 2, 3, 4</b>. When it goes quiet, sing <b>la la la</b> or do <b>boom-tss</b> for about five seconds. Any tune. Badly is fine.</p>
<label for=who>Your first name</label><input id=who maxlength=20 autocomplete=off>
<p><button id=go>Start</button></p><div id=big role=status></div>
<div id=res hidden><p>You, in the band:</p><audio id=mix controls></audio><p>What the phone heard:</p><audio id=raw controls></audio>
<p>Did you recognise yourself?<br><button data-q=recognised data-v=yes>Yes</button><button data-q=recognised data-v=no>No</button></p>
<p>Would you want to hear it again or show a friend?<br><button data-q=again data-v=yes>Yes</button><button data-q=again data-v=no>No</button></p>
<p id=thanks></p></div>
<script>
const $=i=>document.getElementById(i);let id='';
$('go').onclick=async()=>{$('go').disabled=true;$('res').hidden=true;$('thanks').textContent='';let s,c;
 try{s=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
  c=new AudioContext();const src=c.createMediaStreamSource(s),p=c.createScriptProcessor(4096,1,1),bits=[];let on=false;
  p.onaudioprocess=e=>{if(on)bits.push(new Float32Array(e.inputBuffer.getChannelData(0)))};src.connect(p);p.connect(c.destination);
  $('big').textContent='Listen...';const a=new Audio('/groove.wav');
  await new Promise((ok,no)=>{a.onended=ok;a.onerror=()=>no(Error('could not play the band'));a.play().catch(no)});
  on=true;$('big').textContent='SING!';await new Promise(r=>setTimeout(r,6300));on=false;
  $('big').textContent='Mixing...';const r=await fetch('/take?sr='+c.sampleRate+'&who='+encodeURIComponent($('who').value),{method:'POST',body:new Blob(bits)});
  const j=await r.json();if(!r.ok)throw Error(j.error);
  if(j.kind==='silence'){$('big').textContent="I couldn't hear you. Move closer and try again.";return}
  id=j.id;$('mix').src='/f/'+id+'-mix.wav';$('raw').src='/f/'+id+'-phone.wav';$('res').hidden=false;$('big').textContent='That was you!';$('mix').play().catch(()=>{});
 }catch(e){$('big').textContent='Problem: '+e.message}finally{if(s)s.getTracks().forEach(t=>t.stop());if(c)c.close();$('go').disabled=false}};
document.querySelectorAll('[data-q]').forEach(b=>b.onclick=async()=>{const r=await fetch('/vote',{method:'POST',body:JSON.stringify({id,q:b.dataset.q,v:b.dataset.v})});$('thanks').textContent=r.ok?'Saved, thank you.':'That did not save.'});
</script></html>"""


def wav(x: np.ndarray) -> bytes:
    b = io.BytesIO()
    sf.write(b, np.clip(x, -1, 1), SR, format="WAV", subtype="PCM_16")
    return b.getvalue()


def take(x: np.ndarray, who: str) -> dict:
    who = re.sub(r"[^a-z0-9]", "", who.lower())[:20] or "guest"
    key = f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{who}"
    heard = phone_line(x) if np.abs(x).max(initial=0) > 0.004 else np.zeros(max(len(x), SR))
    with LOCK:
        REC.mkdir(exist_ok=True)
        # earlier singers join in, one voice per person
        latest = {p.name.split("-")[2]: p for p in sorted(REC.glob("*-stem.wav"))}
        latest.pop(who, None)
        r = make(heard, [sf.read(p)[0] for p in list(latest.values())[-4:]])
        save(str(REC / f"{key}-original.wav"), x)
        save(str(REC / f"{key}-phone.wav"), heard)
        if r["mix"] is not None:
            save(str(REC / f"{key}-mix.wav"), r["mix"])
            save(str(REC / f"{key}-stem.wav"), r["stem"])
        (REC / f"{key}-facts.json").write_text(json.dumps(r["facts"], indent=1), encoding="utf-8")
    return {"id": key, "kind": r["kind"], "facts": r["facts"]}


class Handler(BaseHTTPRequestHandler):
    def out(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self) -> bool:
        """Refuse other websites that try to talk to this page."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        good = host in (f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}")
        return good and origin in (None, f"http://{host}")

    def do_GET(self):
        if not self.local():
            return self.out(403, b"{}")
        if self.path == "/":
            return self.out(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/groove.wav":
            return self.out(200, wav(band.groove()), "audio/wav")
        m = re.fullmatch(r"/f/(%s)-(mix|phone)\.wav" % NAME.pattern, self.path)
        if m and (p := REC / f"{m[1]}-{m[2]}.wav").exists():
            return self.out(200, p.read_bytes(), "audio/wav")
        self.out(404, b"{}")

    def do_POST(self):
        from urllib.parse import parse_qs, urlparse
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not self.local() or n > 8_000_000:
                return self.out(403, b'{"error":"refused"}')
            body, u = self.rfile.read(n), urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/take":
                sr = int(float(q["sr"][0]))
                if not 8000 <= sr <= 192000:
                    raise ValueError("odd sample rate")
                x = np.frombuffer(body, "<f4").astype(float)
                if len(x) < sr or not np.isfinite(x).all():
                    raise ValueError("the recording was too short or damaged")
                return self.out(200, json.dumps(take(resample(x, sr), q.get("who", [""])[0])).encode())
            if u.path == "/vote":
                v = json.loads(body)
                if not NAME.fullmatch(v["id"]) or v["q"] not in ("recognised", "again") or v["v"] not in ("yes", "no"):
                    raise ValueError("bad vote")
                with LOCK, open(REC / "votes.csv", "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([v["id"], v["q"], v["v"]])
                return self.out(200, b"{}")
            self.out(404, b"{}")
        except Exception as e:
            self.out(400, json.dumps({"error": str(e)}).encode())

    def log_message(self, *a):
        pass


def server(port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    s = server()
    print("Test studio is open at http://localhost:8765  (close this window to stop)")
    if "--quiet" not in sys.argv:
        webbrowser.open("http://localhost:8765")
    s.serve_forever()
