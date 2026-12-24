"""Hear what the caller did: pitch track, notes, onsets, and plain facts for the host."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d

from .audio import SR, bandpass, conceal, denoise, sanitize

HOP = 80            # 10 ms
WIN = 320           # 40 ms
FMIN, FMAX = 75.0, 750.0
LONGEST = 9 * SR    # a loop holds 4.8 s, so more than this is only wasted time


@dataclass
class Note:
    start: int      # samples
    end: int
    midi: float     # NaN for unpitched hits


@dataclass
class Take:
    kind: str       # "sung", "rhythm" (speech or mouth percussion) or "silence"
    notes: list[Note]
    f0: np.ndarray  # Hz per frame, 0 where unvoiced
    facts: dict = field(default_factory=dict)
    x: np.ndarray | None = None     # the audio that note positions refer to


def hz_to_midi(f):
    return 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0)


def midi_to_hz(m):
    return 440.0 * 2 ** ((np.asarray(m) - 69) / 12)


def _best_path(c: np.ndarray, tmin: int, tmax: int, k: int = 8) -> np.ndarray:
    """Choose one pitch per frame by looking at the whole phrase. A single frame
    cannot tell a note from its octave; many frames together usually can."""
    n = len(c)
    lag = np.arange(tmax)
    # Depth of each dip between samples: a short period rarely falls on a whole sample,
    # its double more often does, and that must not decide the octave.
    a, b, e = c[:, :-2], c[:, 1:-1], c[:, 2:]
    deep = np.maximum(b - (a - e) ** 2 / (8 * np.maximum(a - 2 * b + e, 1e-9)), 0)
    depth = np.pad(np.where((b <= a) & (b < e), deep, b), ((0, 0), (1, 1)))
    mid = c[:, tmin:tmax - 1]
    dip = (mid <= c[:, tmin - 1:tmax - 2]) & (mid < c[:, tmin + 1:tmax])
    # Twice the true period always matches almost as well as the period itself, so
    # longer periods pay a price. It must stay small: on real voices over a phone line
    # the second harmonic is often the strongest, and a big price reads them an octave up.
    mid = depth[:, tmin:tmax - 1]
    cost = np.where(dip, mid + 0.02 * np.log2(lag[tmin:tmax - 1] / tmin), 9.0)
    pick = np.argsort(cost, axis=1)[:, :k]
    cc = np.take_along_axis(cost, pick, 1)
    raw = np.take_along_axis(mid, pick, 1)
    cc = np.where(raw > 0.45, 9.0, cc)
    tau = pick + tmin
    semis = 12 * np.log2(tau)
    # Last state means "no pitch here".
    states = np.concatenate([np.minimum(cc, 9.0), np.full((n, 1), 0.55)], axis=1)
    back = np.zeros((n, k + 1), int)
    acc = states[0].copy()
    for i in range(1, n):
        move = np.full((k + 1, k + 1), 0.3)
        move[:k, :k] = np.minimum(0.05 * np.abs(semis[i - 1][:, None] - semis[i][None, :]), 2.0)
        move[k, k] = 0
        total = acc[:, None] + move
        back[i] = np.argmin(total, axis=0)
        acc = total[back[i], np.arange(k + 1)] + states[i]
    f0 = np.zeros(n)
    s = int(np.argmin(acc))
    for i in range(n - 1, -1, -1):
        if s < k and cc[i, s] < 9:
            t = tau[i, s]
            a, b, e = c[i, t - 1], c[i, t], c[i, t + 1]
            den = a - 2 * b + e
            f0[i] = SR / (t + (0.5 * (a - e) / den if abs(den) > 1e-9 else 0))
        s = back[i, s]
    return f0


def pitch_track(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """YIN. Works from periodicity, so it survives the phone band removing the
    fundamental of low voices. Returns (f0 with 0 = unvoiced, level in dB)."""
    tmax = int(SR / FMIN) + 2
    pad = np.pad(x, (WIN // 2, WIN // 2 + tmax + HOP))
    n = len(x) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(pad, WIN + tmax)[::HOP][:n]
    ref = frames[:, :WIN]
    size = 1024                     # d(tau) = energy + energy shifted - 2 * correlation
    corr = np.fft.irfft(np.fft.rfft(frames, size) * np.conj(np.fft.rfft(ref, size)), size)[:, :tmax]
    csum = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    energy = csum[:, WIN:WIN + tmax] - csum[:, :tmax]
    d = np.maximum(energy[:, :1] + energy - 2 * corr, 0)
    d[:, 0] = 0
    cum = np.cumsum(d, axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * np.arange(1, tmax) / (cum[:, 1:] + 1e-12)
    f0 = _best_path(cmnd, int(SR / FMAX), tmax)
    level = 10 * np.log10(np.mean(ref ** 2, axis=1) + 1e-10)
    return f0, level


def _runs(mask: np.ndarray, bridge: int, shortest: int) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    out: list[list[int]] = []
    for s, e in edges.reshape(-1, 2):
        if out and s - out[-1][1] <= bridge:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= shortest]


def _split(s: int, e: int, midi: np.ndarray, level: np.ndarray) -> list[tuple[int, int]]:
    """Cut one voiced stretch where the pitch steps or the level dips (la-la-la)."""
    cuts = []
    for i in range(s + 5, e - 5):
        step = abs(np.median(midi[i + 2:i + 7]) - np.median(midi[max(s, i - 7):i - 2 + 1]))
        lo, hi = max(s, i - 12), min(e, i + 13)
        dip = min(level[lo:i + 1].max(), level[i:hi].max()) - level[i]
        local = level[i] <= level[max(s, i - 4):i + 5].min() + 1e-9
        score = max(step / 0.7 if step > 0.7 else 0, dip / 3.0 if local and dip > 3.0 else 0)
        if score:
            cuts.append((score, i))
    chosen: list[int] = []
    for _, i in sorted(cuts, reverse=True):
        if all(abs(i - c) >= 9 for c in chosen):
            chosen.append(i)
    pts = [s, *sorted(chosen), e]
    return [(a, b) for a, b in zip(pts, pts[1:]) if b - a >= 7]


def _hits(x: np.ndarray, active: np.ndarray) -> list[Note]:
    """Onsets for speech and mouth percussion, from rises in high-ish energy."""
    y = bandpass(x, 500, 3400, 2)
    n = len(active)
    e = np.array([np.mean(y[i * HOP:i * HOP + 160] ** 2) for i in range(n)])
    lv = 10 * np.log10(e + 1e-8)
    top = np.percentile(lv, 98)
    lv = np.maximum(lv, top - 32)       # changes far below the voice are only noise
    rise = np.maximum(0, lv - np.r_[np.full(3, lv[0]), lv[:-3]])
    rise[lv < top - 24] = 0
    on: list[int] = []
    for i in np.argsort(-rise):
        if rise[i] < 8:
            break
        if all(abs(i - j) >= 12 for j in on):
            on.append(int(i))
    on.sort()
    out = []
    for k, i in enumerate(on):
        stop = on[k + 1] if k + 1 < len(on) else n
        quiet = np.flatnonzero(~active[i:stop])
        end = i + quiet[0] if quiet.size and quiet[0] > 4 else stop
        a = max(0, i - 2)
        out.append(Note(a * HOP, max(a + 6, min(end, i + 40)) * HOP, float("nan")))
    return out


def _tidy(cuts: list[tuple[int, int]], midi: np.ndarray, level: np.ndarray) -> list[tuple[int, int]]:
    """Undo cuts that are vibrato or a slide rather than a new note."""
    segs = [list(c) for c in cuts]

    def mid(s):
        return float(np.median(midi[s[0]:s[1]]))

    i = 0
    while i < len(segs) - 1:
        a, b = segs[i], segs[i + 1]
        if b[0] != a[1]:
            i += 1
            continue
        at = b[0]
        dip = min(level[max(a[0], at - 12):at + 1].max(), level[at:min(b[1], at + 13)].max()) - level[at]
        if abs(mid(a) - mid(b)) < TIDY_ST and dip < TIDY_DB:
            segs[i:i + 2] = [[a[0], b[1]]]
            i = max(0, i - 1)
        else:
            i += 1
    i = 0
    while i < len(segs):
        s = segs[i]
        if s[1] - s[0] < TIDY_MIN:
            near = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)
                    and (segs[j][1] == s[0] or segs[j][0] == s[1])]
            if near:
                j = min(near, key=lambda q: abs(mid(segs[q]) - mid(s)))
                segs[j] = [min(s[0], segs[j][0]), max(s[1], segs[j][1])]
                del segs[i]
                continue
        i += 1
    return [(a, b) for a, b in segs]


TIDY_ST, TIDY_DB, TIDY_MIN = 0.6, 4.0, 10


def prepare(x: np.ndarray) -> np.ndarray:
    """Clean finite audio, starting near the first sound if the recording is very long."""
    x = sanitize(x)
    if len(x) > LONGEST:
        n = len(x) // 800
        lv = 10 * np.log10(np.mean(x[:n * 800].reshape(n, 800) ** 2, axis=1) + 1e-10)
        loud = lv > max(np.percentile(lv, 95) - 15, np.percentile(lv, 10) + 6)
        busy = np.convolve(loud, np.ones(10), "full")[9:] >= 4
        first = int(np.argmax(busy)) if busy.any() else 0
        x = x[max(0, first - 2) * 800:][:LONGEST]
    return conceal(x)


def singing_score(voiced, active, midi, notes, steady) -> float:
    """Above 0 means singing. Singers hold level notes; talkers slide all the time.
    Weights were fitted on the development singers, talkers and beatboxers in bench/,
    leaning towards "sung" because treating a singer as a talker is the worse mistake."""
    if not notes:
        return -9.0
    n = max(1, int(active.sum()))
    solid = minimum_filter1d(voiced.astype(int), 11) > 0        # 110 ms around each frame
    flat = (solid & (maximum_filter1d(midi, 11) - minimum_filter1d(midi, 11) < 0.7)).sum() / n
    d = np.array([(k.end - k.start) / SR for k in notes])
    held = d[(np.array(steady) < 0.8) & (d > 0.15)].sum() * SR / HOP / n
    return float(11 * flat + 5.3 * held + 3.5 * d.mean() - 4.4)


def analyze(x: np.ndarray) -> Take:
    x = prepare(x)
    none = Take("silence", [], np.zeros(len(x) // HOP), {"kind": "silence"}, x)
    if len(x) < SR // 4:
        return none
    quiet = denoise(bandpass(x, 100, 3700, 2), 1.2)
    f0, level = pitch_track(quiet)
    loudness = 10 * np.log10(uniform_filter1d(x * x, WIN)[::HOP][:len(level)] + 1e-10)
    if loudness.max() < -62:
        return none
    floor = np.percentile(level, 10)
    active = level > max(level.max() - 26, min(floor + 8, level.max() - 12))
    if active.sum() < 12:
        return none
    voiced = (f0 > 0) & active
    midi = np.zeros(len(f0))
    if voiced.any():
        idx = np.flatnonzero(voiced)
        midi = median_filter(np.interp(np.arange(len(f0)), idx, hz_to_midi(f0[idx])), 7)
    # A machine (hum, tone, hiss) never changes; a person always does.
    if np.percentile(loudness, 95) - np.percentile(loudness, 10) < 3 and (
            voiced.sum() < 0.3 * len(f0) or np.ptp(np.percentile(midi[voiced], [10, 90])) < 0.12):
        return none
    # So faint that only a clear voice, not background noise, is worth using.
    if loudness.max() < -45 and voiced.sum() < 40:
        return none
    lv = uniform_filter1d(level, 3)

    notes, steady = [], []
    for s, e in _runs(voiced, 3, 7):
        for a, b in _tidy(_split(s, e, midi, lv), midi, lv):
            core = midi[a + (b - a) // 5: b - (b - a) // 6]
            notes.append(Note(a * HOP, b * HOP, float(np.median(core))))
            steady.append(float(np.percentile(core, 85) - np.percentile(core, 15)))

    sung = singing_score(voiced, active, midi, notes, steady) > 0
    if not sung:
        notes = _hits(denoise(bandpass(x, 100, 3700, 2), 2.0, 0.03), active)
        if not notes:
            return none
    facts = {"kind": "sung" if sung else "rhythm", "notes": len(notes),
             "loudness_db": round(float(np.mean(loudness[active])), 1)}
    if sung:
        m = np.array([n.midi for n in notes])
        facts.update(range_semitones=round(float(np.ptp(m)), 1),
                     wobble_semitones=round(float(np.median(steady)), 2))
    return Take(facts["kind"], notes, f0, facts, x)
