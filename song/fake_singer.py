"""Computer-made callers whose exact notes are known, for tests and the first demo."""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .analyze import midi_to_hz
from .audio import SR, add, bandpass, fade
from .fix import BEAT

# (beat, length in beats, midi)
TUNE = [(0, .9, 60), (1, .9, 64), (2, .45, 67), (2.5, .45, 69), (3, .9, 67),
        (4, .9, 64), (5, .45, 62), (5.5, .45, 64), (6, 1.8, 60)]


def _formants(x, freqs):
    for f, bw in freqs:
        r = np.exp(-np.pi * bw / SR)
        a = [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r]
        x = lfilter([sum(a)], a, x)
    return x


def _pulses(ph):
    """One pulse per cycle, split over two samples so it lands between them. Rounding to
    whole samples would alternate long and short cycles, which really is an octave lower."""
    hit = np.flatnonzero(np.diff(np.floor(ph), prepend=0) > 0)
    late = (ph[hit] - np.floor(ph[hit])) / np.maximum(np.gradient(ph)[hit], 1e-9)
    late = np.clip(late, 0, 1)
    out = np.zeros(len(ph))
    np.add.at(out, hit, 1 - late)
    np.add.at(out, np.maximum(hit - 1, 0), late)
    return out


def sing(tune=TUNE, transpose=0.0, off_cents=0.0, late=0.25, jitter_ms=0.0, speed=1.0, seed=0):
    """'La la la', badly. Returns (audio, true onsets in samples, true midi)."""
    rng = np.random.default_rng(seed)
    end = max(b + d for b, d, _ in tune) / speed * BEAT + late * SR + SR // 2
    out, on, ms = np.zeros(int(end)), [], []
    for b, d, m in tune:
        m = m + transpose + rng.normal(0, 1) * off_cents / 100
        at = int(b / speed * BEAT + late * SR + rng.normal(0, 1) * jitter_ms * SR / 1000)
        n = int(d / speed * BEAT)
        t = np.arange(n) / SR
        bend = -0.6 * np.exp(-t * 25) + 0.15 * np.sin(2 * np.pi * 5.3 * t) * np.clip(t * 4 - .6, 0, 1)
        ph = np.cumsum(midi_to_hz(m + bend)) / SR
        pulse = _pulses(ph) + 0.01 * rng.standard_normal(n)
        v = _formants(pulse, ((700, 90), (1200, 110), (2600, 160)))
        l = _formants(pulse, ((360, 70), (1300, 200), (2700, 250)))
        mix = np.clip((t - 0.045) / 0.03, 0, 1)
        v = v / np.abs(v).max() * mix + l / np.abs(l).max() * (1 - mix) * 0.35
        add(out, fade(v * (0.75 + 0.25 * np.exp(-t * 3)), 120), at)
        on.append(at)
        ms.append(m)
    return out / np.abs(out).max() * 0.6, np.array(on), np.array(ms)


def beatbox(late=0.3, jitter_ms=20.0, seed=0):
    rng = np.random.default_rng(seed)
    out, on = np.zeros(LOOPISH := int(8 * BEAT + SR)), []
    for b in range(8):
        at = int(b * BEAT + late * SR + rng.normal(0, 1) * jitter_ms * SR / 1000)
        t = np.arange(int(0.13 * SR)) / SR
        if b % 2 == 0:
            h = np.sin(2 * np.pi * np.cumsum(120 + 500 * np.exp(-t * 60)) / SR) * np.exp(-t * 28)
        else:
            h = bandpass(rng.standard_normal(len(t)), 1200, 3500, 2) * np.exp(-t * 22)
        add(out, h * 0.6, at)
        on.append(at)
    return out[:LOOPISH], np.array(on)
