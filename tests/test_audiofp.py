import numpy as np
import pytest

from audiofp import distort, philips, synth, wang

SR = synth.SR


@pytest.fixture(scope="module")
def library():
    return [synth.track(s, 20.0) for s in range(12)]


@pytest.fixture(scope="module")
def indexes(library):
    W, P = wang.Index(), philips.Index()
    for x in library:
        W.add(x)
        P.add(x)
    return W.build(), P.build()


def test_synth_is_deterministic_and_distinct():
    a, b, c = synth.track(3, 5.0), synth.track(3, 5.0), synth.track(4, 5.0)
    assert a.dtype == np.float32 and len(a) == 5 * SR
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)
    assert 0.5 < np.abs(a).max() <= 0.9 + 1e-6


def test_noise_is_added_at_the_requested_snr():
    rng = np.random.default_rng(0)
    x = synth.track(0, 5.0)
    for snr in (20, 0, -5):
        y = distort.white_noise(x, snr, rng)
        measured = 10 * np.log10(np.mean(x.astype(float) ** 2) / np.mean((y - x).astype(float) ** 2))
        assert abs(measured - snr) < 0.05


def test_speed_change_changes_length():
    x = synth.track(0, 5.0)
    assert abs(len(distort.speed(x, 1.05)) - len(x) / 1.05) <= 1
    assert abs(len(distort.speed(x, 0.95)) - len(x) / 0.95) <= 1


def test_phone_removes_low_frequencies():
    x = synth.track(1, 5.0)
    y = distort.phone(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    low = lambda s: np.sum(np.abs(np.fft.rfft(s))[f < 150] ** 2) / np.sum(np.abs(np.fft.rfft(s)) ** 2)  # noqa: E731
    assert low(y) < 0.05 * low(x)


def test_wang_hash_packing_roundtrip():
    f = np.array([10, 40, 70, 30])
    t = np.array([0, 5, 9, 20])
    h, at = wang.hashes(f, t, fan_out=10)
    pairs = {(int(x >> 15), int((x >> 6) & 511), int(x & 63)) for x in h}
    assert (10, 40, 5) in pairs and (40, 70, 4) in pairs and (10, 30, 20) in pairs
    assert len(h) == len(at) == 6


def test_wang_peaks_are_local_maxima():
    S = wang.spectrogram(synth.track(2, 5.0))
    f, t = wang.peaks(S)
    assert len(f) > 50
    for fi, ti in list(zip(f, t))[:50]:
        patch = S[max(fi - 12, 0):fi + 13, max(ti - 6, 0):ti + 7]
        assert S[fi, ti] == patch.max()


def test_bit_errors():
    a = np.array([0, 0xFFFFFFFF, 0b1011], dtype=np.uint32)
    b = np.array([1, 0, 0b0001], dtype=np.uint32)
    assert philips.bit_errors(a, b) == 1 + 32 + 2


def test_subfingerprints_same_audio_same_bits_and_unrelated_half():
    x = synth.track(5, 10.0)
    a = philips.subfingerprints(x)
    assert a.dtype == np.uint32 and abs(len(a) - 10 * philips.FS / philips.HOP) < 40
    b = philips.subfingerprints(synth.track(6, 10.0))
    n = min(len(a), len(b))
    assert philips.bit_errors(a, philips.subfingerprints(x)) == 0
    assert 0.4 < philips.bit_errors(a[:n], b[:n]) / (32 * n) < 0.6


@pytest.mark.parametrize("method", ["wang", "philips"])
def test_clean_clips_found_with_the_right_offset(library, indexes, method):
    rng = np.random.default_rng(1)
    for i, x in enumerate(library):
        start = int(rng.integers(0, 14 * SR))
        q = x[start:start + 5 * SR]
        if method == "wang":
            m = indexes[0].query(q)
            assert m.track == i and m.score > 3 * m.runner_up
        else:
            m = indexes[1].query(q)
            assert m.track == i and m.ber < 0.05
        assert abs(m.offset_s - start / SR) < 0.05


def test_noisy_clips_found(library, indexes):
    rng = np.random.default_rng(2)
    W, P = indexes
    found_w = found_p = 0
    for i in range(len(library)):
        start = int(rng.integers(0, 14 * SR))
        q = distort.room_recording(library[i][start:start + 5 * SR], rng)
        found_w += W.query(q).track == i
        m = P.query(q, flip=8)
        found_p += m.track == i and m.ber < 0.35
    # the full experiment finds ~96% of room recordings with soft search; allow a miss or two
    assert found_w >= len(library) - 2
    assert found_p >= len(library) - 2


def test_soft_search_finds_at_least_as_many_candidates(library, indexes):
    rng = np.random.default_rng(3)
    q = distort.white_noise(library[0][SR:6 * SR], 5, rng)
    assert indexes[1].query(q, flip=6).candidates >= indexes[1].query(q).candidates


def test_unknown_track_scores_low(indexes):
    W, P = indexes
    q = synth.track(999, 10.0)[2 * SR:7 * SR]
    assert W.query(q).score < 34
    assert P.query(q, flip=8).ber > 0.3
