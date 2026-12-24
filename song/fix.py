"""Turn a rough take into something that fits the song: key, tuning and timing."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly

from .analyze import HOP, Take, hz_to_midi, midi_to_hz
from .audio import SR, add, bandpass, denoise, fade, rms_env

BPM = 100
BEAT = int(SR * 60 / BPM)
SLOT = BEAT // 2                    # eighth note
BARS = 2
LOOP = BEAT * 4 * BARS              # one caller's phrase
SLOTS = LOOP // SLOT
SCALE = np.array([0, 2, 4, 7, 9])   # C major pentatonic: safe over every chord we use


@dataclass
class Placed:
    slot: float                     # eighth notes; .5 is a sixteenth
    length: int                     # samples
    midi: float
    src: tuple[int, int]


def nearest_scale(m: float) -> float:
    base = 12 * np.floor(m / 12)
    c = np.concatenate([base - 12 + SCALE, base + SCALE, base + 12 + SCALE])
    return float(c[np.argmin(np.abs(c - m))])


def best_shift(midis: np.ndarray, weights: np.ndarray) -> float:
    """Move the whole melody by the smallest amount that makes it fit the key, so
    the caller's tune keeps its shape instead of being bent note by note."""
    shifts = np.arange(-3, 3.01, 0.1)
    cost = [np.average([abs(nearest_scale(m + s) - (m + s)) for m in midis], weights=weights)
            + 0.06 * abs(s) for s in shifts]
    return float(shifts[int(np.argmin(cost))])


def fit_grid(onsets: np.ndarray) -> tuple[np.ndarray, float, float]:
    """First note lands on the downbeat, which cancels the unknown phone delay.
    Also allows for a caller who sang a bit fast or slow."""
    rel = (onsets - onsets[0]) / SLOT
    best = (1e9, 1.0, 0.0)
    for scale in np.arange(0.8, 1.2501, 0.01):
        for phase in np.arange(-0.3, 0.301, 0.05):
            g = rel * scale + phase
            cost = np.mean(np.abs(g - np.round(g))) + 0.5 * abs(scale - 1) + 0.15 * abs(phase)
            if cost < best[0]:
                best = (cost, float(scale), float(phase))
    _, scale, phase = best
    g = rel * scale + phase
    return np.round(g).astype(int), scale, float(np.median(np.abs(g - np.round(g))) * SLOT / SR * 1000)


def plan(take: Take) -> tuple[list[Placed], dict]:
    notes = take.notes
    on = np.array([n.start for n in notes], float)
    slots, scale, loose = fit_grid(on)
    slots -= slots[0]
    sung = take.kind == "sung"
    shift, off = 0.0, []
    if sung:
        m = np.array([n.midi for n in notes])
        shift = best_shift(m, np.array([n.end - n.start for n in notes], float))
    fine = (on - on[0]) / SLOT * scale
    end = np.array([n.end - on[0] for n in notes]) / SLOT * scale
    pulled = 0
    out: list[Placed] = []
    for k, n in enumerate(notes):
        if k and slots[k] - end[k - 1] > 3:
            # a long pause: bring the next phrase in by whole beats
            pulled += 2 * int((slots[k] - end[k - 1] - 1) // 2)
        slot = int(slots[k]) - pulled
        if out and slot <= out[-1].slot:
            # quick notes: use the sixteenth in between before giving one up
            half = np.round(2 * (fine[k] - pulled)) / 2
            if half <= out[-1].slot and n.end - n.start > 0.08 * SR:
                half = out[-1].slot + 0.5
            nxt = int(slots[k + 1]) - pulled if k + 1 < len(notes) else SLOTS
            if out[-1].slot < half < max(nxt, slot + 1) and half < SLOTS:
                slot = float(half)
        if out and slot <= out[-1].slot:
            # two sounds on one slot: keep the longer one
            if n.end - n.start <= out[-1].src[1] - out[-1].src[0]:
                continue
            slot = out.pop().slot
        if slot >= SLOTS:
            break
        target = nearest_scale(n.midi + shift) if sung else float("nan")
        if sung:
            off.append(abs(target - n.midi - shift))
        out.append(Placed(slot, int((n.end - n.start) * scale), target, (n.start, n.end)))
    # A short phrase comes round again instead of leaving the rest of the loop empty.
    done = out[-1].slot + max(1, out[-1].length / SLOT)
    turn = next((t for t in (4, 8) if done <= t), 0)
    if turn:
        out += [replace(p, slot=p.slot + at) for at in range(turn, SLOTS, turn) for p in out]
    for a, b in zip(out, out[1:] + [None]):
        room = int(((b.slot if b else SLOTS) - a.slot) * SLOT)
        want = max(a.length, min(room, SLOT)) if sung else a.length
        # close small gaps so the line sounds connected
        a.length = int(room * 0.97) if sung and want > 0.6 * room else int(min(want, room))
    facts = {"timing_loose_ms": round(loose), "tempo": "dragging" if scale > 1.06 else
             "rushing" if scale < 0.94 else "steady", "tempo_scale": round(scale, 2)}
    # scale was applied to stretch their time onto ours: >1 means they sang fast
    facts["tempo"] = {"dragging": "rushing", "rushing": "dragging"}.get(facts["tempo"], "steady")
    if sung:
        facts.update(moved_key_semitones=round(shift, 1), off_pitch_cents=round(100 * float(np.mean(off))))
    return out, facts


UP = 4      # retune at 32 kHz: whole 8 kHz samples are too coarse and sound rough


def _marks(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Pitch marks: one peak per vocal period. x is oversampled by UP."""
    p0 = SR * UP / f[0]
    i = int(np.argmax(np.abs(x[:max(2, int(p0))])))
    sign = np.sign(x[i]) or 1.0
    y, out = x * sign, [i]
    while True:
        p = SR * UP / f[min(len(f) - 1, out[-1] // (HOP * UP))]
        lo, hi = int(out[-1] + 0.8 * p), int(out[-1] + 1.2 * p) + 1
        if hi >= len(x):
            return np.array(out)
        out.append(lo + int(np.argmax(y[lo:hi])))


def psola(x: np.ndarray, f0: np.ndarray, target_midi: float, length: int, keep: float = 0.25) -> np.ndarray:
    """Retune and stretch one sung note while keeping the caller's own voice colour.
    `keep` leaves some natural wobble so it does not sound robotic."""
    v = np.flatnonzero(f0 > 0)
    if v.size < 3 or len(x) < 240 or length < 80:
        return fade(x[:length])
    dry, final = x, length
    x, length, rate = resample_poly(x, UP, 1), length * UP, SR * UP
    f = np.interp(np.arange(len(f0)), v, f0[v])
    med = np.median(f)
    f = np.clip(f, med / 1.35, med * 1.35)
    marks = _marks(x, f)
    if len(marks) < 3:
        return fade(dry[:final])
    out = np.zeros(length + 400 * UP)
    norm = np.zeros(length + 400 * UP)
    t = 0.0
    # hold the consonant at natural speed and stretch only the vowel
    head = min(int(0.05 * rate), length // 3, len(x) // 3)
    while t < length:
        src = t if t < head else head + (t - head) * (len(x) - head) / max(1, length - head)
        k = int(np.argmin(np.abs(marks - src)))
        fr = f[min(len(f) - 1, marks[k] // (HOP * UP))]
        p = int(rate / fr)
        a, b = marks[k] - p, marks[k] + p
        if a >= 0 and b <= len(x):
            w = np.hanning(2 * p)
            at = int(t) - p
            add(out, x[a:b] * w, at)
            add(norm, w, at)
        wob = keep * (hz_to_midi(fr) - hz_to_midi(med))
        t += rate / float(midi_to_hz(target_midi + wob))
    return fade(resample_poly((out / np.maximum(norm, 0.5))[:length], 1, UP)[:final], 60)


def clean(x: np.ndarray) -> np.ndarray:
    """Spectral noise reduction plus gentle levelling."""
    y = denoise(bandpass(x, 180, 3600, 2), 1.5)
    env = rms_env(y, 400)
    ref = np.percentile(env, 90) + 1e-9
    return y * np.clip((ref / (env + 0.05 * ref)) ** 0.45, 0.3, 2.0) / ref * 0.16


def render(x: np.ndarray, take: Take, placed: list[Placed], up: float = 0.0) -> np.ndarray:
    """The caller's phrase, on the grid. `up` transposes in scale steps for harmony."""
    y = clean(x)
    buf = np.zeros(LOOP)
    for p in placed:
        s, e = p.src
        if take.kind == "sung":
            m = p.midi
            for _ in range(int(abs(up))):
                m = nearest_scale(m + np.sign(up) * 2.6)
            g = psola(y[s:e], take.f0[s // HOP:e // HOP], m, p.length)
        else:
            g = fade(y[s:e][:p.length])
        add(buf, g, int(p.slot * SLOT))
    return buf
