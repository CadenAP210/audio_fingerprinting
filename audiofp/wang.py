"""Constellation fingerprinting (Wang, "An Industrial-Strength Audio Search Algorithm", 2003),
the method behind Shazam.

1. Spectrogram at 8 kHz; keep only local maxima (the "constellation"). Peaks survive noise and
   equalisation because the loudest point in a neighbourhood usually stays the loudest.
2. Pair each peak (the anchor) with up to `fan_out` later peaks in a target zone. A pair's hash
   packs (anchor frequency, target frequency, time difference) into 24 bits. It is far more
   specific than a single peak, and it does not depend on where the clip starts.
3. Matching: look up every query hash. A true match produces many hits that agree on a single
   time offset (database time - query time), so score each (track, offset) by its hit count.
   Random hits spread over all offsets.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from .synth import SR

FS = 8000
N_FFT = 1024
HOP = 256  # 32 ms


def spectrogram(x):
    x8 = signal.resample_poly(x, FS, SR)
    _, _, Z = signal.stft(x8, fs=FS, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann", boundary=None,
                          padded=False)
    return np.log(np.abs(Z) + 1e-6)  # (freq bins, frames)


def peaks(S, freq_size=25, time_size=13, per_second=30):
    """Local maxima of the log spectrogram, thinned to the strongest `per_second` per second."""
    local = (S == ndimage.maximum_filter(S, size=(freq_size, time_size), mode="constant", cval=-np.inf))
    local &= S > np.median(S) + 2.0  # ignore maxima in silence
    local[:4] = False  # below ~30 Hz
    f, t = np.nonzero(local)
    keep = int(per_second * S.shape[1] * HOP / FS) + 1
    if len(f) > keep:
        order = np.argsort(S[f, t])[::-1][:keep]
        f, t = f[order], t[order]
    order = np.lexsort((f, t))
    return f[order], t[order]


def hashes(f, t, fan_out=10, dt_max=63, df_max=100):
    """(hash, anchor time) for every anchor-target pair."""
    out_h, out_t = [], []
    n = len(t)
    for i in range(n):
        j = i + 1
        k = 0
        while j < n and k < fan_out:
            dt = t[j] - t[i]
            if dt > dt_max:
                break
            if dt >= 1 and abs(int(f[j]) - int(f[i])) <= df_max:
                out_h.append((int(f[i]) << 15) | (int(f[j]) << 6) | int(dt))
                out_t.append(t[i])
                k += 1
            j += 1
    return np.array(out_h, dtype=np.uint32), np.array(out_t, dtype=np.int32)


def fingerprint(x, **kw):
    f, t = peaks(spectrogram(x))
    return hashes(f, t, **kw)


@dataclass
class Match:
    track: int
    offset_s: float
    score: int  # hits agreeing on the best offset
    runner_up: int  # best score among other tracks


class Index:
    def __init__(self):
        self._h, self._track, self._t = [], [], []
        self.n_tracks = 0

    def add(self, x):
        h, t = fingerprint(x)
        self._h.append(h)
        self._t.append(t)
        self._track.append(np.full(len(h), self.n_tracks, dtype=np.int32))
        self.n_tracks += 1
        return self.n_tracks - 1

    def build(self):
        h = np.concatenate(self._h)
        order = np.argsort(h, kind="stable")
        self.h = h[order]
        self.track = np.concatenate(self._track)[order]
        self.t = np.concatenate(self._t)[order]
        del self._h, self._t, self._track
        return self

    @property
    def size(self):
        return len(self.h)

    def query(self, x):
        qh, qt = fingerprint(x)
        if len(qh) == 0:
            return Match(-1, 0.0, 0, 0)
        lo = np.searchsorted(self.h, qh, "left")
        hi = np.searchsorted(self.h, qh, "right")
        counts = hi - lo
        if counts.sum() == 0:
            return Match(-1, 0.0, 0, 0)
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
        q_time = np.repeat(qt, counts)
        tracks = self.track[idx].astype(np.int64)
        offsets = self.t[idx].astype(np.int64) - q_time
        key = tracks * 1_000_000 + (offsets + 500_000)
        uniq, n = np.unique(key, return_counts=True)
        # a clip rarely starts on the frame grid, so a true match's hits split between two
        # neighbouring offsets: count each offset together with the next one
        nxt = np.searchsorted(uniq, uniq + 1)
        has = (nxt < len(uniq)) & (uniq[np.minimum(nxt, len(uniq) - 1)] == uniq + 1)
        n = n + np.where(has, n[np.minimum(nxt, len(uniq) - 1)], 0)
        best = np.argmax(n)
        best_track = int(uniq[best] // 1_000_000)
        offset = int(uniq[best] % 1_000_000) - 500_000
        other = uniq // 1_000_000 != best_track
        runner = int(n[other].max()) if other.any() else 0
        return Match(best_track, offset * HOP / FS, int(n[best]), runner)
