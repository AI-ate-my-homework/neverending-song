"""Run the engine on real voices through a simulated phone line and score it.

    python bench/real_voices.py <data folder> --split dev [--only sung|rhythm|speech]
                                [--lines good,noisy] [--shard 0/2] [--out rows.json]

The data folder holds vocadito/, avp/ and fleurs/ (see RESULTS.md for sources). Tune on
`dev` only; `test` holds different singers and beatboxers. SONG_ROOT picks another copy
of the engine, which is how the "before" numbers are made."""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = pathlib.Path(os.environ.get("SONG_ROOT", pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from song import make  # noqa: E402
from song.analyze import pitch_track  # noqa: E402
from song.audio import SR, load, phone_line, rms_env  # noqa: E402
from song.fix import LOOP, SLOT  # noqa: E402

CLIP = 5.5
LINES = {
    "good": {"noise_db": -50},
    "noisy": {"noise_db": -32, "loss": 0.01},
    "gated": {"noise_db": -40, "loss": 0.02, "gate": True},
    "bad": {"noise_db": -27, "loss": 0.05},
}


def midi(f):
    return 69 + 12 * np.log2(np.asarray(f, float) / 440)


def table(path, cols):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return np.array([[float(v) for v in r[:cols]] for r in csv.reader(f) if r and r[0].strip()])


def clips(data: pathlib.Path, split: str) -> list[dict]:
    out = []
    half = 0 if split == "dev" else 1
    voc = data / "vocadito"
    with open(voc / "vocadito_metadata.csv", newline="", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    for r in meta:
        if int(r["singer_id"][1:]) % 2 != half:
            continue
        i = r["track_id"]
        notes = table(voc / "Annotations" / "Notes" / f"vocadito_{i}_notesA1.csv", 3)
        # a caller starts singing soon after the beep: begin each clip just before a note
        at, k = -1.0, 0
        for s in notes[:, 0]:
            if s >= at and k < 3 and s + 3.5 < notes[-1, 0] + notes[-1, 2]:
                out.append({"want": "sung", "wav": str(next((voc / "Audio").glob(f"vocadito_{i}.wav"))),
                            "id": i, "at": max(0.0, s - 0.3), "voc": str(voc)})
                at, k = s + CLIP, k + 1
    for p in sorted((data / "avp").rglob("*Improvisation_Personal.wav")):
        n = int(p.name.split("_")[0][1:])
        if n % 2 == half:
            on = np.array([float(r[0]) for r in csv.reader(open(p.with_suffix(".csv"), encoding="utf-8", errors="replace")) if r])
            for j in range(2):
                late = on[on >= j * CLIP]
                if len(late) and (late < late[0] + CLIP).sum() >= 4:
                    out.append({"want": "rhythm", "wav": str(p), "id": f"{n}", "at": max(0.0, late[0] - 0.3)})
    for lang in ("en_us", "hi_in"):
        for p in sorted((data / "fleurs" / f"{lang}_{split}").glob("*.wav")):
            out.append({"want": "speech", "wav": str(p), "id": f"{lang}/{p.stem[:8]}", "at": 0.5})
    return out


def tune_check(stem, placed):
    """Measure the finished stem with a plain autocorrelation, not with the engine's own
    pitch tracker. Returns (error in semitones, periodicity 0..1) per note."""
    errs, clear = [], []
    for p in placed:
        s, n = int(p.slot * SLOT), p.length
        if np.isnan(p.midi) or n < 900:
            continue
        t0 = SR / (440 * 2 ** ((p.midi - 69) / 12))
        lo, hi = int(t0 / 1.26), int(t0 * 1.26) + 2
        got = []
        for a in range(s + n // 5, s + n - n // 5 - 400 - hi, 160):
            w = stem[a:a + 400]
            r = np.array([np.dot(w, stem[a + d:a + d + 400]) /
                          (np.linalg.norm(w) * np.linalg.norm(stem[a + d:a + d + 400]) + 1e-9) for d in range(lo, hi)])
            j = int(np.argmax(r))
            if 0 < j < len(r) - 1:
                den = r[j - 1] - 2 * r[j] + r[j + 1]
                d = lo + j + (0.5 * (r[j - 1] - r[j + 1]) / den if abs(den) > 1e-9 else 0)
                got.append((float(midi(SR / d)) - p.midi, r[j]))
        if got:
            errs.append(abs(float(np.median([g[0] for g in got]))))
            clear.append(float(np.median([g[1] for g in got])))
    return errs, clear


def longest_gap(x, below=0.01):
    """Longest stretch of near silence, seconds."""
    quiet = rms_env(x, 400) < below
    e = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0])).reshape(-1, 2)
    return float((e[:, 1] - e[:, 0]).max() / SR) if len(e) else 0.0


def pair(ref, got, tol):
    """Greedy one-to-one onset matching. Returns index pairs."""
    used, out = set(), []
    for i, o in enumerate(ref):
        c = [(abs(g - o), j) for j, g in enumerate(got) if j not in used and abs(g - o) <= tol]
        if c:
            j = min(c)[1]
            used.add(j)
            out.append((i, j))
    return out


def note_scores(ref, got):
    """ref, got: rows of (start, midi, duration)."""
    p = pair(ref[:, 0], got[:, 0], 0.12)
    hit = sum(abs(ref[i, 1] - got[j, 1]) < 1 for i, j in p)
    cover = octv = 0
    for s, m, d in ref:
        mid = s + d / 2
        g = [r for r in got if r[0] - 0.03 <= mid <= r[0] + r[2] + 0.03]
        if g:
            e = min(abs(r[1] - m) for r in g)
            cover += e < 1
            octv += min(abs(e - 12), abs(e - 24)) < 1
    return {"recall": hit / len(ref), "cover": cover / len(ref), "octave": octv / len(ref),
            "precision": hit / max(1, len(got)),
            "onset_ms": float(np.median([abs(ref[i, 0] - got[j, 0]) for i, j in p]) * 1000) if p else None}


def one(job):
    c, line = job
    x = load(c["wav"])
    a = int(c["at"] * SR)
    x = x[a:a + int(CLIP * SR)]
    seed = sum(map(ord, c["id"])) + int(c["at"] * 10)
    y = phone_line(x, seed=seed, **LINES[line])
    row = {"want": c["want"], "id": c["id"], "at": round(c["at"], 2), "line": line}
    t0 = time.perf_counter()
    try:
        r = make(y)
    except Exception as e:  # noqa: BLE001 - a crash is a result here
        return {**row, "kind": "CRASH", "error": f"{type(e).__name__}: {e}"}
    row.update(kind=r["kind"], secs=round(time.perf_counter() - t0, 2))
    if r["mix"] is None:
        return row
    mix, stem, take, placed = r["mix"], r["stem"], r["take"], r["placed"]
    row.update(peak=float(np.abs(mix).max()), finite=bool(np.isfinite(mix).all()), gap=longest_gap(mix),
               over=r["facts"].get("voice_over_band_db"), stem_gap=longest_gap(stem, 0.1 * rms_env(stem, 400).max()),
               stem_on=float(np.mean(rms_env(stem, 400) > 0.1 * rms_env(stem, 400).max())),
               kept=len({p.src for p in placed}) / max(1, len(take.notes)), n=len(take.notes))
    got = np.array([[n.start / SR, n.midi, (n.end - n.start) / SR] for n in take.notes])
    if c["want"] == "sung" and r["kind"] == "sung":
        i, base = c["id"], pathlib.Path(c["voc"]) / "Annotations"
        ref = []
        for ann in ("A1", "A2"):
            t = table(base / "Notes" / f"vocadito_{i}_notes{ann}.csv", 3)
            t = np.c_[t[:, 0] - c["at"], midi(t[:, 1]), t[:, 2]]
            ref.append(t[(t[:, 0] >= 0) & (t[:, 0] + t[:, 2] < CLIP) & (t[:, 2] >= 0.08)])
        row.update(note_scores(ref[0], got))
        row["human"] = note_scores(ref[0], ref[1])["recall"]
        f = table(base / "F0" / f"vocadito_{i}_f0.csv", 2)
        fr = np.interp(np.arange(len(take.f0)) * 0.01 + c["at"], f[:, 0], np.arange(len(f)))
        true = f[np.clip(np.round(fr).astype(int), 0, len(f) - 1), 1]
        # the raw track, so note cutting does not hide pitch mistakes
        both = (true > 0) & (take.f0 > 0)
        e = np.abs(midi(true[both]) - midi(take.f0[both]))
        row.update(rpa=float(np.sum(e < 0.5) / max(1, (true > 0).sum())),
                   f_oct=float(np.mean(np.minimum(abs(e - 12), abs(e - 24)) < 1)) if len(e) else 0.0)
        errs, clear = tune_check(stem, placed)
        row.update(tune=errs, clear=clear)
    if c["want"] == "rhythm" and r["kind"] == "rhythm":
        with open(pathlib.Path(c["wav"]).with_suffix(".csv"), encoding="utf-8", errors="replace") as f:
            on = np.array([float(q[0]) for q in csv.reader(f) if q]) - c["at"]
        on = on[(on >= 0) & (on < CLIP - 0.05)]
        p = pair(on, got[:, 0], 0.07)
        row.update(on_recall=len(p) / len(on), on_precision=len(p) / len(got),
                   onset_ms=float(np.median([abs(on[i] - got[j, 0]) for i, j in p]) * 1000) if p else None)
    return row


def report(rows):
    def col(rs, k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return np.array(v, float) if v else np.array([np.nan])
    for want in ("sung", "rhythm", "speech"):
        for line in [*LINES, "all"]:
            a = [r for r in rows if r["want"] == want and line in (r["line"], "all")]
            if not a:
                continue
            ok = [r for r in a if r["kind"] == ("sung" if want == "sung" else "rhythm")]
            s = f"{want:6} {line:5} n={len(a):3} correct={len(ok) / len(a):4.0%}"
            for k in ("silence", "CRASH"):
                s += f" {k}={sum(r['kind'] == k for r in a)}"
            if want == "sung":
                # e2e: a singer who was not recognised scores zero, so versions compare fairly
                s += f" | e2e recall={sum(r.get('recall', 0) for r in a) / len(a):.0%} cover={sum(r.get('cover', 0) for r in a) / len(a):.0%}"
                s += (f" | recall={col(ok, 'recall').mean():.0%} (human {col(ok, 'human').mean():.0%}) cover={col(ok, 'cover').mean():.0%}"
                      f" prec={col(ok, 'precision').mean():.0%} oct={col(ok, 'octave').mean():.1%}"
                      f" rpa={col(ok, 'rpa').mean():.0%} f_oct={col(ok, 'f_oct').mean():.1%} on={np.nanmedian(col(ok, 'onset_ms')):.0f}ms")
                t = np.array([e for r in ok for e in r.get("tune", [])] or [np.nan])
                q = np.array([e for r in ok for e in r.get("clear", [])] or [np.nan])
                s += f" | tune med={np.median(t):.2f} >0.5st={np.mean(t > .5):.0%} clear={np.median(q):.2f}"
            if want == "rhythm":
                s += f" | e2e on_rec={sum(r.get('on_recall', 0) for r in a) / len(a):.0%}"
                s += (f" | on_rec={col(ok, 'on_recall').mean():.0%} on_prec={col(ok, 'on_precision').mean():.0%}"
                      f" on={np.nanmedian(col(ok, 'onset_ms')):.0f}ms")
            m = [r for r in a if "peak" in r]
            s += (f" | kept={col(m, 'kept').mean():.0%} stem_on={col(m, 'stem_on').mean():.0%}"
                  f" stem_gap max={col(m, 'stem_gap').max():.1f}s mix_gap max={col(m, 'gap').max():.2f}s"
                  f" peak={col(m, 'peak').max():.2f} over={np.nanmin(col(m, 'over')):.1f}..{np.nanmean(col(m, 'over')):.1f}dB"
                  f" secs={np.nanmean(col(a, 'secs')):.1f}/{np.nanmax(col(a, 'secs')):.1f}")
            print(s)
    for r in rows:
        if r["kind"] == "CRASH" or not r.get("finite", True):
            print("BROKEN", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=pathlib.Path, nargs="?")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--only")
    ap.add_argument("--lines", default=",".join(LINES))
    ap.add_argument("--shard", default="0/1", help="do part i of n, to keep commands short")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--report", nargs="+", type=pathlib.Path, help="merge saved rows and print")
    o = ap.parse_args()
    if o.report:
        report([r for p in o.report for r in json.loads(p.read_text())])
        sys.exit()
    jobs = [(c, ln) for c in clips(o.data, o.split) if o.only in (None, c["want"]) for ln in o.lines.split(",")]
    i, n = map(int, o.shard.split("/"))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(one, jobs[i::n], chunksize=2))
    if o.out:
        o.out.write_text(json.dumps(rows))
    print(f"engine {ROOT} split {o.split}: {len(rows)} runs in {time.perf_counter() - t0:.0f}s")
    report(rows)
