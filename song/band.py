"""The backing band, synthesised here so every note is original, and the final mix."""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .analyze import midi_to_hz
from .audio import SR, add, bandpass, fade, rms_env, sanitize
from .fix import BEAT, LOOP, SLOT, Placed

# One chord per half bar: C  Am  F  G. All agree with the C pentatonic scale.
CHORDS = [(48, [60, 64, 67]), (45, [57, 60, 64]), (41, [57, 60, 65]), (43, [55, 59, 62])]


def pluck(midi: float, secs: float, bright: float = 0.5, seed: int = 0) -> np.ndarray:
    """Karplus-Strong string."""
    n, p = int(secs * SR), SR / float(midi_to_hz(midi)) - 0.5
    ip = int(p)
    exc = np.zeros(n)
    noise = np.random.default_rng(seed + int(midi)).uniform(-1, 1, ip)
    exc[:ip] = lfilter([bright], [1, bright - 1], noise)
    frac = p - ip
    a = np.zeros(ip + 3)
    a[0] = 1
    # half-sample average (loop filter) combined with fractional delay
    g = 0.994
    a[ip] -= g * 0.5 * (1 - frac)
    a[ip + 1] -= g * 0.5
    a[ip + 2] -= g * 0.5 * frac
    return fade(lfilter([1.0], a, exc), 16)


def bass(midi: float, secs: float) -> np.ndarray:
    t = np.arange(int(secs * SR)) / SR
    f = float(midi_to_hz(midi))
    # upper partials carry the pitch on a phone speaker
    x = sum(np.sin(2 * np.pi * f * k * t) / k ** 0.8 for k in range(1, 8))
    return fade(x * np.exp(-3.0 * t) * 0.35, 30)


def kick() -> np.ndarray:
    t = np.arange(int(0.16 * SR)) / SR
    f = 70 + 330 * np.exp(-t * 45)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 22)


def snare(seed: int = 1) -> np.ndarray:
    t = np.arange(int(0.14 * SR)) / SR
    n = np.random.default_rng(seed).standard_normal(len(t))
    return bandpass(n, 900, 3400, 2) * np.exp(-t * 30) * 0.8 + np.sin(2 * np.pi * 210 * t) * np.exp(-t * 35) * 0.5


def hat(seed: int = 2) -> np.ndarray:
    t = np.arange(int(0.04 * SR)) / SR
    return bandpass(np.random.default_rng(seed).standard_normal(len(t)), 2400, 3700, 2) * np.exp(-t * 90)


def drums(full: bool) -> np.ndarray:
    buf = np.zeros(LOOP)
    swing = int(SLOT * 0.12)
    for b in range(LOOP // BEAT):
        if b % 2 == 0:
            add(buf, kick() * 0.55, b * BEAT)
        elif full:
            add(buf, snare() * 0.32, b * BEAT)
        if full:
            add(buf, hat() * 0.16, b * BEAT)
            add(buf, hat(3) * 0.11, b * BEAT + SLOT + swing)
    return buf


def harmony() -> np.ndarray:
    buf = np.zeros(LOOP + SR)
    half = BEAT * 2
    for i, (root, tones) in enumerate(CHORDS):
        add(buf, bass(root, 0.55) * 0.42, i * half)
        add(buf, bass(root + (7 if i != 3 else 0), 0.35) * 0.30, i * half + 3 * SLOT)
        for hit in (1, 3):
            for j, m in enumerate(tones):
                add(buf, pluck(m, 0.55, seed=j) * 0.13, i * half + hit * SLOT + j * 60)
    buf[:SR] += buf[LOOP:LOOP + SR]     # tails wrap round, so it loops cleanly
    return buf[:LOOP]


def double(placed: list[Placed]) -> np.ndarray:
    """A quiet instrument under the caller's tune, so weak audio still reads as melody."""
    buf = np.zeros(LOOP)
    for p in placed:
        if not np.isnan(p.midi):
            m = p.midi + (12 if p.midi < 60 else 0)
            add(buf, pluck(m, max(0.3, p.length / SR), 0.8, 9) * 0.16, int(p.slot * SLOT))
    return buf


def room(x: np.ndarray, wet: float = 0.18) -> np.ndarray:
    y = np.zeros(len(x))
    for ms, g in ((29, .7), (37, .6), (53, .5), (71, .4)):
        d = int(ms * SR / 1000)
        a = np.zeros(d + 1)
        a[0], a[d] = 1, -g
        y += np.roll(lfilter([1.0], a, x), d)
    return x + wet * y / 2


def level(x: np.ndarray, target: float) -> np.ndarray:
    if len(x) < 800:
        return np.zeros(len(x))
    env = rms_env(x, 800)
    on = env > 0.1 * env.max()
    return x * target / (np.sqrt(np.mean(x[on] ** 2)) + 1e-9) if on.any() and env.max() > 1e-5 else x


def limit(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    env = np.maximum(rms_env(x, 40) * 1.6, np.abs(x))
    k = np.ones(160) / 160
    g = np.minimum(1, peak / (np.convolve(np.minimum(3, env), k, "same") + 1e-9))
    return np.tanh(x * g / peak) * peak


def groove() -> np.ndarray:
    """What the caller hears before singing: two bars, then a four-beat count."""
    g = np.r_[drums(True) + harmony(), np.zeros(BEAT * 4)]
    for b in range(4):
        add(g, pluck(84 if b == 0 else 79, 0.15, 0.9) * 0.6, LOOP + b * BEAT)
    return limit(g * 1.3)


def arrange(lead: np.ndarray, harm: np.ndarray, placed: list[Placed],
            others: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Solo first, so the caller recognises themselves. Then the band. Then everyone."""
    v = level(lead, 0.17)
    duck = 1 - 0.45 * np.clip(rms_env(v, 800) / 0.12, 0, 1)
    bed = drums(True) + harmony()
    dbl = double(placed)
    crowd = np.zeros(LOOP)
    for o in others[-4:]:
        add(crowd, level(sanitize(o)[:LOOP], 0.055), 0)
    h = level(harm, 0.07) if np.any(harm) else harm
    parts = [
        # nearly alone, over a faint bed so a breath is not dead air on the phone
        room(v) * 1.1 + drums(False) * 0.5 + bed * duck * 0.3,
        room(v) + bed * duck * 1.5 + dbl,
        room(v + h + crowd, 0.25) + bed * duck * 1.6 + dbl,
    ]
    end = np.zeros(BEAT * 2)       # the last chord has died away by then
    for j, m in enumerate((48, 60, 64, 67, 72)):
        add(end, pluck(m, 1.6, 0.6, j) * 0.25, j * 90)
    add(end, kick() * 0.5, 0)
    out = limit(np.concatenate([*parts, end]) * 1.6)
    on = rms_env(v, 800) > 0.05
    under = (bed * duck * 1.5 + dbl)[on]
    ratio = 20 * np.log10(np.sqrt(np.mean(v[on] ** 2)) / (np.sqrt(np.mean(under ** 2)) + 1e-9)) if on.any() else -99
    return out, {"voice_over_band_db": round(float(ratio), 1)}
