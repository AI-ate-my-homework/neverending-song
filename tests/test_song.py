import numpy as np
import pytest

from song import band, make
from song.analyze import analyze
from song.audio import SR, mulaw_decode, mulaw_encode, phone_line
from song.fake_singer import TUNE, beatbox, sing
from song.fix import LOOP, SLOT, nearest_scale

LOW = [(b, d, m - 12) for b, d, m in TUNE]
LINES = {"clean": {}, "noisy": {"noise_db": -32}, "lossy": {"loss": 0.02}, "gated": {"gate": True}}


def match(take, on, tol=0.12):
    """Pair each true note with the closest detected one."""
    got = np.array([n.start for n in take.notes])
    pairs = []
    for i, o in enumerate(on):
        j = int(np.argmin(np.abs(got - o)))
        if abs(got[j] - o) < tol * SR:
            pairs.append((i, j))
    return pairs


@pytest.mark.parametrize("line", LINES)
@pytest.mark.parametrize("tune", [TUNE, LOW], ids=["high", "low"])
@pytest.mark.parametrize("seed", range(3))
def test_hears_the_notes(line, tune, seed):
    x, on, midi = sing(tune, off_cents=40, jitter_ms=30, seed=seed)
    take = analyze(phone_line(x, seed=seed, **LINES[line]))
    assert take.kind == "sung"
    pairs = match(take, on)
    good = sum(abs(take.notes[j].midi - midi[i]) < 1 for i, j in pairs)
    assert good >= 0.8 * len(on), f"{good}/{len(on)}"
    assert len(take.notes) <= len(on) + 2
    err = [abs(take.notes[j].start - on[i]) / SR * 1000 for i, j in pairs]
    assert np.median(err) <= 50


@pytest.mark.parametrize("late", [0.1, 0.35, 0.8])
@pytest.mark.parametrize("speed", [0.92, 1.0, 1.1])
def test_puts_notes_on_the_right_beat(late, speed):
    x, _, _ = sing(late=late, speed=speed, jitter_ms=20, off_cents=25, seed=5)
    r = make(phone_line(x))
    want = {int(b * 2) for b, _, _ in TUNE}
    got = {p.slot for p in r["placed"]}
    assert len(want & got) >= 0.8 * len(want), (sorted(want), sorted(got))


@pytest.mark.parametrize("tune", [TUNE, LOW], ids=["high", "low"])
@pytest.mark.parametrize("seed", range(3))
def test_result_is_in_tune(tune, seed):
    """Re-measure the finished voice, not just the plan."""
    x, _, _ = sing(tune, off_cents=45, transpose=-0.5, jitter_ms=25, seed=seed)
    r = make(phone_line(x))
    again = analyze(r["stem"])
    errs = []
    for p in r["placed"]:
        near = [n for n in again.notes if abs(n.start - p.slot * SLOT) < 0.12 * SR]
        if near:
            errs.append(abs(near[0].midi - p.midi))
    assert len(errs) >= 0.7 * len(r["placed"])
    assert np.median(errs) < 0.25


def test_keeps_the_shape_of_the_tune():
    x, _, midi = sing(transpose=1.5, seed=1)
    r = make(phone_line(x))
    got = [p.midi for p in r["placed"]]
    assert len(got) == len(midi)
    assert np.array_equal(np.sign(np.diff(got)), np.sign(np.diff(np.round(midi))))


def test_beatbox_and_silence():
    r = make(phone_line(beatbox()[0]))
    assert r["kind"] == "rhythm"
    assert len({p.slot for p in r["placed"]} & set(range(0, 16, 2))) >= 6
    rng = np.random.default_rng(0)
    assert make(rng.standard_normal(5 * SR) * 0.002)["kind"] == "silence"
    assert make(np.zeros(5 * SR))["kind"] == "silence"


def test_mix_is_safe_and_voice_is_on_top():
    x, _, _ = sing(off_cents=30, seed=4)
    a = make(phone_line(x))
    b = make(phone_line(sing(LOW, seed=6)[0]), [a["stem"]] * 6)
    for r in (a, b):
        assert np.isfinite(r["mix"]).all() and np.abs(r["mix"]).max() < 0.99
        assert r["facts"]["voice_over_band_db"] > 3
        assert r["facts"]["seconds_to_make"] < 4
        assert len(r["stem"]) == LOOP


def test_mulaw_and_groove():
    x = np.sin(np.arange(8000) * 0.3) * 0.5
    assert np.abs(mulaw_decode(mulaw_encode(x)) - x).max() < 0.02
    assert np.abs(band.groove()).max() < 0.99
    assert nearest_scale(61.2) == 62


# ---- things a phone line will throw at us -------------------------------------------

def _t(secs=5.5):
    return np.arange(int(secs * SR)) / SR


def _bursts(seed=0):
    """Dog-bark-like: short, loud, falling, harmonic and noisy."""
    rng, out = np.random.default_rng(seed), np.zeros(int(5.5 * SR))
    for at in (0.4, 0.8, 2.1, 2.5, 4.3):
        t = np.arange(int(0.18 * SR)) / SR
        ph = 2 * np.pi * np.cumsum(650 - 1800 * t) / SR
        y = (np.sign(np.sin(ph)) * 0.5 + rng.standard_normal(len(t)) * 0.4) * np.exp(-t * 14)
        out[int(at * SR):int(at * SR) + len(y)] += y
    return out


def _dtmf():
    out = np.zeros(int(5.5 * SR))
    for i, (a, b) in enumerate([(697, 1209), (770, 1336), (852, 1477), (941, 1336)] * 2):
        t = np.arange(int(0.2 * SR)) / SR
        out[int((0.3 + 0.6 * i) * SR):][:len(t)] = 0.4 * (np.sin(2 * np.pi * a * t) + np.sin(2 * np.pi * b * t))
    return out


def _hum(hz, level=0.3):
    return level * sum(np.sin(2 * np.pi * hz * k * _t()) / k for k in range(1, 9))


def _music():
    chords = [(57, 60, 64), (53, 57, 60), (48, 55, 64), (55, 59, 62)]
    return np.concatenate([sum(np.sign(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * _t(1.375))) for m in c) * 0.15
                           for c in chords])


VOICE = sing(off_cents=30, seed=2)[0]
RNG = np.random.default_rng(7)
STRESS = {
    "empty": np.zeros(0),
    "one_sample": np.ones(1),
    "tenth_of_a_second": VOICE[4000:4800],
    "nan_and_inf": np.where(np.arange(len(VOICE)) % 997 == 0, np.nan, np.where(np.arange(len(VOICE)) % 1009 == 0, np.inf, VOICE)),
    "all_nan": np.full(5 * SR, np.nan),
    "dc_offset": VOICE + 0.7,
    "full_scale_clipping": np.clip(VOICE * 30, -1, 1),
    "int16_scale": VOICE * 32767,
    "stereo": np.stack([VOICE, VOICE]),
    "pure_tone": 0.5 * np.sin(2 * np.pi * 440 * _t()),
    "white_noise": 0.3 * RNG.standard_normal(int(5.5 * SR)),
    "music": _music(),
    "very_quiet_voice": VOICE * 0.01,
    "dog_barks": _bursts(),
    "one_click": np.r_[np.zeros(9000), np.ones(3), np.zeros(30000)],
    "dtmf": _dtmf(),
    "thirty_seconds": np.concatenate([np.zeros(12 * SR), np.tile(VOICE, 4)])[:30 * SR],
    "hum_50": _hum(50),
    "hum_60": _hum(60),
    "voice_over_hum": VOICE * 0.6 + _hum(50, 0.1)[:len(VOICE)],
    "heavy_packet_loss": phone_line(VOICE, loss=0.25),
    "stuck_at_full_scale": np.ones(5 * SR),
}


def longest_quiet(x, below=0.01):
    q = np.sqrt(np.convolve(x * x, np.ones(400) / 400, "same")) < below
    e = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0])).reshape(-1, 2)
    return (e[:, 1] - e[:, 0]).max() / SR if len(e) else 0.0


def assert_playable(r):
    assert r["kind"] in ("sung", "rhythm", "silence")
    if r["kind"] == "silence":
        assert r["mix"] is None and r["stem"] is None
        return
    assert np.isfinite(r["mix"]).all() and np.isfinite(r["stem"]).all()
    assert 0.2 < np.abs(r["mix"]).max() < 0.99
    assert len(r["stem"]) == LOOP and np.abs(r["stem"]).max() > 0.01
    assert longest_quiet(r["mix"]) < 0.8
    assert r["facts"]["voice_over_band_db"] > 2
    assert all(np.isfinite(v) for v in r["facts"].values() if not isinstance(v, str))


@pytest.mark.parametrize("name", STRESS)
@pytest.mark.parametrize("over_phone", [False, True], ids=["direct", "phone"])
def test_strange_input_never_breaks(name, over_phone):
    x = STRESS[name]
    if over_phone:
        if len(x) < 100:
            pytest.skip("shorter than one phone packet")
        x = phone_line(np.nan_to_num(x[0] if x.ndim > 1 else x, posinf=0), seed=3)
    r = make(x)
    assert_playable(r)
    assert r["facts"].get("seconds_to_make", 0) < 4


@pytest.mark.parametrize("name", ["empty", "one_sample", "tenth_of_a_second", "all_nan", "pure_tone",
                                  "white_noise", "hum_50", "hum_60", "stuck_at_full_scale"])
def test_machines_and_nothing_are_not_singers(name):
    assert make(STRESS[name])["kind"] == "silence"


@pytest.mark.parametrize("name", ["nan_and_inf", "dc_offset", "full_scale_clipping", "int16_scale", "stereo",
                                  "very_quiet_voice", "thirty_seconds", "voice_over_hum", "heavy_packet_loss"])
def test_a_singer_with_a_problem_is_still_heard(name):
    r = make(STRESS[name])
    assert r["kind"] == "sung"
    _, on, midi = sing(off_cents=30, seed=2)
    if name != "thirty_seconds":
        pairs = match(r["take"], on)
        good = sum(abs(r["take"].notes[j].midi - midi[i]) < 1 for i, j in pairs)
        assert good >= (0.6 if name == "heavy_packet_loss" else 0.8) * len(on), f"{good}/{len(on)}"


def test_short_phrase_fills_the_loop_and_quick_notes_survive():
    short = [(0, .9, 60), (1, .9, 64), (2, 1.4, 67)]
    r = make(phone_line(sing(short)[0]))
    assert {p.slot for p in r["placed"]} >= {0, 2, 4, 8, 10, 12}
    assert longest_quiet(r["stem"], 0.1 * np.sqrt(np.mean(r["stem"] ** 2))) < 1.0
    quick = [(i * 0.25, .22, m) for i, m in enumerate([60, 64, 67, 64] * 3)]
    r = make(phone_line(sing(quick)[0]))
    assert len({p.src for p in r["placed"]}) >= 0.8 * len(r["take"].notes) >= 7


def test_broken_neighbours_do_not_break_the_mix():
    ok = make(phone_line(VOICE))["stem"]
    others = [ok[:100], np.zeros(LOOP), np.full(LOOP, np.nan), np.r_[ok, ok] * 50, np.zeros(0)]
    assert_playable(make(phone_line(VOICE), others))
