import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from scipy.signal import resample_poly

import studio
from song.fake_singer import sing


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "REC", tmp_path)
    s = studio.server(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def post(url, data, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, data, headers or {})) as r:
        return json.loads(r.read())


def test_sing_listen_vote(base, tmp_path):
    x = resample_poly(sing(seed=2)[0], 6, 1).astype("<f4")
    a = post(base + "/take?sr=48000&who=Asha%2F..", x.tobytes())
    b = post(base + "/take?sr=48000&who=ben", x.tobytes())
    assert a["kind"] == b["kind"] == "sung" and a["id"].endswith("-asha")
    for kind in ("mix", "phone"):
        with urllib.request.urlopen(f"{base}/f/{b['id']}-{kind}.wav") as r:
            assert r.read(4) == b"RIFF"
    post(base + "/vote", json.dumps({"id": a["id"], "q": "again", "v": "yes"}).encode())
    assert "again,yes" in (tmp_path / "votes.csv").read_text()


def test_silence_and_bad_input(base):
    assert post(base + "/take?sr=48000", np.zeros(300000, "<f4").tobytes())["kind"] == "silence"
    for path, body, h in (("/take?sr=48000", b"1234", {}), ("/vote", b'{"id":"../x","q":"again","v":"yes"}', {}),
                          ("/vote", b"{}", {"Origin": "http://evil.example"})):
        with pytest.raises(urllib.error.HTTPError):
            post(base + path, body, h)
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(base + "/f/..%2Fstudio-mix.wav")
    with urllib.request.urlopen(base + "/") as r:
        assert b"SING!" in r.read()
