"""Bit-pattern fingerprinting (Haitsma & Kalker, "A Highly Robust Audio Fingerprinting System",
2002), the Philips method.

Every 11.6 ms, a 0.37 s frame is split into 33 logarithmically spaced bands between 300 and
2000 Hz. Each of the 32 bits records whether the energy difference between neighbouring bands
grew or shrank since the previous frame:
    F(n, m) = 1 if (E(n,m) - E(n,m+1)) - (E(n-1,m) - E(n-1,m+1)) > 0.
A clip is a block of 32-bit "sub-fingerprints". Two blocks are the same audio when their bit
error rate (BER) is low: around 0 to 0.3 for distorted copies, and 0.5 for unrelated audio.

Search, as in the paper: any exactly matching sub-fingerprint proposes a candidate alignment.
Each candidate is scored by the BER of the whole block, and the best is accepted if its BER
is below a threshold (0.35 in the paper).
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .synth import SR

FS = 5000
FRAME = 2048  # 0.41 s
HOP = 58  # 11.6 ms
N_BANDS = 33
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _band_matrix(n_fft=FRAME):
    edges = np.geomspace(300, 2000, N_BANDS + 1)
    freqs = np.fft.rfftfreq(n_fft, 1 / FS)
    m = np.zeros((N_BANDS, len(freqs)))
    for b in range(N_BANDS):
        m[b, (freqs >= edges[b]) & (freqs < edges[b + 1])] = 1.0
    return m


BANDS = _band_matrix()
WINDOW = np.hanning(FRAME)


def subfingerprints(x, margins=False):
    """32-bit sub-fingerprints; with margins=True also |F| per bit, small = unreliable bit."""
    x5 = signal.resample_poly(x, FS // 1000, SR // 1000)
    if len(x5) < FRAME + HOP:
        z = np.zeros(0, dtype=np.uint32)
        return (z, np.zeros((0, 32))) if margins else z
    frames = np.lib.stride_tricks.sliding_window_view(x5, FRAME)[::HOP]
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    E = power @ BANDS.T  # (frames, 33)
    d = E[:, :-1] - E[:, 1:]  # (frames, 32)
    F = d[1:] - d[:-1]
    weights = (1 << np.arange(31, -1, -1)).astype(np.uint64)
    fp = ((F > 0).astype(np.uint64) @ weights).astype(np.uint32)
    if margins:
        scale = np.abs(F).mean(axis=1, keepdims=True) + 1e-20
        return fp, np.abs(F) / scale
    return fp


def bit_errors(a, b):
    """Number of differing bits between two uint32 arrays."""
    x = np.bitwise_xor(a, b).view(np.uint8)
    return int(POPCOUNT[x].sum())


@dataclass
class Match:
    track: int
    offset_s: float
    ber: float
    candidates: int


class Index:
    def __init__(self, max_bucket=500):
        self.tracks = []
        self.max_bucket = max_bucket  # ignore sub-fingerprints this common (e.g. silence)

    def add(self, x):
        self.tracks.append(subfingerprints(x))
        return len(self.tracks) - 1

    def build(self):
        all_fp = np.concatenate(self.tracks)
        self.track_of = np.concatenate([np.full(len(fp), i, dtype=np.int32) for i, fp in enumerate(self.tracks)])
        self.pos_of = np.concatenate([np.arange(len(fp), dtype=np.int32) for fp in self.tracks])
        order = np.argsort(all_fp, kind="stable")
        self.fp, self.track_of, self.pos_of = all_fp[order], self.track_of[order], self.pos_of[order]
        return self

    @property
    def size(self):
        return len(self.fp)

    def query(self, x, block=256, flip=0):
        """flip = k also looks up every variant of each sub-fingerprint with any of its k least
        reliable bits flipped (2^k lookups each): the paper's soft-decision search."""
        q, margin = subfingerprints(x, margins=True)
        q, margin = q[:block], margin[:block]
        if len(q) == 0:
            return Match(-1, 0.0, 1.0, 0)
        if flip:
            weak = np.argsort(margin, axis=1)[:, :flip]  # bit positions, 0 = most significant
            bitval = (np.uint64(1) << (31 - weak).astype(np.uint64)).astype(np.uint32)  # (n, flip)
            combos = ((np.arange(2 ** flip)[:, None] >> np.arange(flip)) & 1).astype(bool)  # (2^k, k)
            masks = np.bitwise_xor.reduce(np.where(combos[None], bitval[:, None, :], 0).astype(np.uint32), axis=2)
            probes = np.bitwise_xor(q[:, None], masks)  # (n, 2^k)
        else:
            probes = q[:, None]
        rows = np.repeat(np.arange(len(q)), probes.shape[1])
        probes = probes.ravel()
        lo = np.searchsorted(self.fp, probes, "left")
        hi = np.searchsorted(self.fp, probes, "right")
        ok = (hi > lo) & (hi - lo <= self.max_bucket)
        cands = set()
        for i, a, b in zip(rows[ok], lo[ok], hi[ok]):
            for k in range(a, b):
                cands.add((int(self.track_of[k]), int(self.pos_of[k]) - int(i)))
        best = Match(-1, 0.0, 1.0, len(cands))
        for track, start in cands:
            fp = self.tracks[track]
            s, e = max(start, 0), min(start + len(q), len(fp))
            if e - s < len(q) // 2:
                continue
            ber = bit_errors(q[s - start:e - start], fp[s:e]) / (32 * (e - s))
            if ber < best.ber:
                best = Match(track, start * HOP / FS, ber, len(cands))
        return best
