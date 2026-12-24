"""The Neverending Song: put a caller's voice in the band."""
from __future__ import annotations

import time

import numpy as np

from . import band
from .analyze import analyze
from .fix import plan, render


def make(x: np.ndarray, others: list[np.ndarray] | None = None) -> dict:
    """One take in, one mix out. `facts` is what the host is allowed to comment on."""
    t0 = time.perf_counter()
    take = analyze(x)
    if take.kind == "silence":
        return {"kind": "silence", "facts": take.facts, "mix": None, "stem": None}
    placed, f = plan(take)
    stem = render(take.x, take, placed)
    harm = render(take.x, take, placed, up=1) if take.kind == "sung" else np.zeros_like(stem)
    mix, m = band.arrange(stem, harm, placed, others or [])
    facts = {**take.facts, **f, **m, "seconds_to_make": round(time.perf_counter() - t0, 2)}
    return {"kind": take.kind, "facts": facts, "mix": mix, "stem": stem, "placed": placed, "take": take}
