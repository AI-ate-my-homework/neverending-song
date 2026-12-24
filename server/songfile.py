"""The song so far, built only from bars that callers offered and a person approved."""
from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from song import band
from song.audio import SR


def song_so_far(stems: list[np.ndarray]) -> np.ndarray:
    """Each voice gets its moment while the earlier ones stay on as the choir."""
    bed = band.drums(True) + band.harmony()
    if not stems:
        return band.limit(np.concatenate([bed, bed]) * 1.3)
    parts = []
    for i, s in enumerate(stems):
        choir = sum((band.level(o, 0.05) for o in stems[max(0, i - 3):i]), np.zeros(len(bed)))
        parts.append(band.room(band.level(s, 0.16) + choir) + bed)
    everyone = sum((band.level(o, 0.17 / np.sqrt(min(4, len(stems)))) for o in stems[-4:]), np.zeros(len(bed)))
    parts.append(band.room(everyone, 0.25) + bed)
    return band.limit(np.concatenate(parts) * 1.5)


def wav(x: np.ndarray) -> bytes:
    b = io.BytesIO()
    sf.write(b, np.clip(x, -1, 1), SR, format="WAV", subtype="PCM_16")
    return b.getvalue()
