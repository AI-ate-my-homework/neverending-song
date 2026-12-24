"""Random callers the engine was not tuned on. Prints error rates, not pass/fail."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from song import make
from song.analyze import analyze
from song.audio import SR, phone_line
from song.fake_singer import sing


def one(seed: int) -> dict:
    r = np.random.default_rng(seed + 1000)
    voice = ["low", "middle", "high"][seed % 3]
    base = {"low": 45, "middle": 57, "high": 69}[voice]
    tune, b = [], 0.0
    while b < 7.5:
        d = float(r.choice([0.5, 1, 1, 1.5, 2]))
        d = min(d, 8 - b)
        tune.append((b, d * 0.9, base + int(r.choice([0, 2, 4, 5, 7, 9]))))
        b += d
    x, on, midi = sing(tune, transpose=r.uniform(-1, 1), off_cents=r.uniform(0, 70),
                       late=r.uniform(0.1, 0.7), jitter_ms=r.uniform(0, 45),
                       speed=r.uniform(0.92, 1.09), seed=seed)
    y = phone_line(x, noise_db=r.uniform(-55, -30), loss=r.uniform(0, 0.04), gate=bool(r.random() < 0.4), seed=seed)
    res = make(y)
    if res["kind"] != "sung":
        return {"voice": voice, "kind": res["kind"]}
    got = np.array([n.start for n in res["take"].notes])
    ok = octave = 0
    for o, m in zip(on, midi):
        j = int(np.argmin(np.abs(got - o)))
        if abs(got[j] - o) < 0.12 * SR:
            e = abs(res["take"].notes[j].midi - m)
            ok += e < 1
            octave += abs(e - 12) < 1
    want = {int(round(t[0] * 2)) for t in tune}
    have = {p.slot for p in res["placed"]}
    again = analyze(res["stem"]).notes
    errs = [min((abs(n.midi - p.midi) for n in again if abs(n.start - p.slot * 2400) < 960), default=np.nan)
            for p in res["placed"]]
    return {"voice": voice, "kind": "sung", "recall": ok / len(on), "octave": octave / len(on),
            "extra": len(got) - len(on), "beat": len(want & have) / len(want),
            "tune_err": float(np.nanmedian(errs)), "secs": res["facts"]["seconds_to_make"],
            "over": res["facts"]["voice_over_band_db"]}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(one, range(n), chunksize=4))
    for v in ("low", "middle", "high"):
        a = [r for r in rows if r["voice"] == v]
        s = [r for r in a if r["kind"] == "sung"]
        f = lambda k: np.array([r[k] for r in s])
        print(f"{v:7} n={len(a)} recognised_as_singing={len(s)} notes_right={f('recall').mean():.0%} "
              f"octave_errors={f('octave').mean():.1%} extra_notes={f('extra').mean():+.1f} "
              f"right_beat={f('beat').mean():.0%} (worst {f('beat').min():.0%}) final_tuning_error={np.median(f('tune_err')):.2f} st "
              f"make={f('secs').max():.1f}s max voice_over_band={f('over').mean():.1f} dB")
