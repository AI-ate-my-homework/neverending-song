"""Phone-line simulation, file I/O and small DSP helpers. Everything runs at 8 kHz,
the sample rate of a telephone call."""
from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy import signal

SR = 8000


def load(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    return resample(x.mean(axis=1), sr)


def save(path: str, x: np.ndarray) -> None:
    sf.write(path, np.clip(x, -1, 1), SR, subtype="PCM_16")


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    g = np.gcd(sr, SR)
    return signal.resample_poly(x, SR // g, sr // g)


def mulaw_encode(x: np.ndarray) -> np.ndarray:
    """Float [-1, 1] to 8-bit G.711 mu-law bytes, the format Twilio streams."""
    s = np.clip(np.round(x * 32767), -32635, 32635).astype(np.int32)
    sign = np.where(s < 0, 0x80, 0)
    mag = np.abs(s) + 132
    exp = np.floor(np.log2(mag)).astype(np.int32) - 7
    man = (mag >> (exp + 3)) & 0x0F
    return (~(sign | (exp << 4) | man) & 0xFF).astype(np.uint8)


def mulaw_decode(b: np.ndarray) -> np.ndarray:
    u = ~b.astype(np.int32) & 0xFF
    exp, man = (u >> 4) & 7, u & 0x0F
    mag = (((man << 3) + 132) << exp) - 132
    return np.where(u & 0x80, -mag, mag) / 32768.0


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 4) -> np.ndarray:
    return signal.sosfilt(signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)


def phone_line(x: np.ndarray, noise_db: float = -50, loss: float = 0.0,
               gate: bool = False, seed: int = 0) -> np.ndarray:
    """Make a clean recording sound like a call: narrow band, noise, optional
    crude noise suppression (gate), lost 20 ms packets, mu-law."""
    rng = np.random.default_rng(seed)
    y = bandpass(x, 300, 3400)
    y = y / (np.abs(y).max() + 1e-9) * 0.5
    y = y + rng.standard_normal(len(y)) * 10 ** (noise_db / 20)
    if gate:
        env = rms_env(y, 160)
        g = np.where(env > 0.12 * env.max(), 1.0, 0.05)
        y = y * np.convolve(g, np.ones(80) / 80, "same")
    if loss:
        for i in range(0, len(y) - 160, 160):
            if rng.random() < loss:
                y[i:i + 160] = 0
    return mulaw_decode(mulaw_encode(y))


def sanitize(x: np.ndarray) -> np.ndarray:
    """Whatever arrived, as finite mono float audio with no DC and no absurd level."""
    x = np.asarray(x, dtype=float)
    if x.ndim > 1:
        x = x.mean(axis=int(np.argmin(x.shape)))
    x = np.nan_to_num(np.atleast_1d(x), nan=0.0, posinf=0.0, neginf=0.0)
    if not x.size:
        return x
    x = x - np.median(x)
    peak = np.abs(x).max()
    return x / peak if peak > 1.5 else x


def conceal(x: np.ndarray) -> np.ndarray:
    """Fill lost packets (exact silence cut into the middle of sound) by repeating the
    last bit of voice. Otherwise each hole looks like a new note and clicks."""
    if len(x) < 800:
        return x
    edges = np.flatnonzero(np.diff(np.r_[0, (np.abs(x) < 2e-4).astype(int), 0])).reshape(-1, 2)
    y, loud = x.copy(), np.sqrt(np.mean(x * x))
    for s, e in edges:
        n = e - s
        if not 100 <= n <= 700 or s < 400 or np.sqrt(np.mean(y[s - 320:s] ** 2)) < 0.15 * loud:
            continue
        ref = y[s - 160:s]
        like = [np.dot(ref, y[s - 160 - d:s - d]) / (np.linalg.norm(y[s - 160 - d:s - d]) + 1e-9)
                for d in range(12, 160)]
        d = 12 + int(np.argmax(like))
        y[s:e] = np.resize(y[s - d:s], n) * np.linspace(1, 0.5, n)
    return y


def denoise(x: np.ndarray, strength: float, floor: float = 0.08) -> np.ndarray:
    """Subtract the steady background, learnt from the quietest moments."""
    if len(x) < 512:
        return x
    _, _, z = signal.stft(x, SR, nperseg=256, noverlap=192)
    mag = np.abs(z)
    quiet = np.argsort(mag.sum(axis=0))[:max(3, mag.shape[1] // 10)]
    noise = mag[:, quiet].mean(axis=1, keepdims=True)
    _, y = signal.istft(z * np.clip(1 - strength * noise / (mag + 1e-9), floor, 1), SR, nperseg=256, noverlap=192)
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def rms_env(x: np.ndarray, n: int) -> np.ndarray:
    return np.sqrt(np.convolve(x * x, np.ones(n) / n, "same") + 1e-12)


def fade(x: np.ndarray, n: int = 40) -> np.ndarray:
    y = x.copy()
    n = min(n, len(y) // 2)
    if n:
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
        y[:n] *= r
        y[-n:] *= r[::-1]
    return y


def add(buf: np.ndarray, x: np.ndarray, at: int) -> None:
    """Mix x into buf at a sample position, ignoring anything outside buf."""
    s = max(0, -at)
    e = min(len(x), len(buf) - at)
    if e > s:
        buf[at + s:at + e] += x[s:e]
