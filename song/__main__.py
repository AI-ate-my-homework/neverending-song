"""python -m song demo            make sample mixes from computer-made singers
python -m song mix a.wav b.wav   put real recordings in the band (wav, flac, ogg, mp3)"""
import json
import pathlib
import sys

from . import band, make
from .audio import load, phone_line, save
from .fake_singer import TUNE, beatbox, sing

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"


def main(argv: list[str]) -> int:
    OUT.mkdir(exist_ok=True)
    if argv[:1] == ["demo"]:
        low = [(b, d, m - 12) for b, d, m in TUNE]
        clips = {
            "caller1_flat_and_late": sing(off_cents=45, transpose=-0.6, late=0.4, jitter_ms=35, seed=1)[0],
            "caller2_low_voice": sing(low, off_cents=30, transpose=1.3, jitter_ms=25, seed=2)[0],
            "caller3_beatbox": beatbox(seed=3)[0],
        }
    elif argv[:1] == ["mix"] and argv[1:]:
        clips = {pathlib.Path(p).stem: load(p) for p in argv[1:]}
    else:
        print(__doc__)
        return 1
    save(str(OUT / "0_what_the_caller_hears_first.wav"), band.groove())
    layers = []
    for name, x in clips.items():
        heard = phone_line(x)
        r = make(heard, layers)
        save(str(OUT / f"{name}_BEFORE.wav"), heard)
        print(name, json.dumps(r["facts"]))
        if r["mix"] is None:
            print("  nothing usable heard: the host would ask again")
            continue
        save(str(OUT / f"{name}_AFTER.wav"), r["mix"])
        layers.append(r["stem"])
    print("files are in", OUT)
    return 0


sys.exit(main(sys.argv[1:]))
