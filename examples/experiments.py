"""Reproduces every number and figure in the README.

    python examples/experiments.py      -> results/results.json and results/*.png  (~10 minutes)

A library of 300 synthetic tracks (30 s each) is indexed by both systems. Queries are 5 s
clips from random positions, damaged in various ways. Clips from 600 tracks that are not in
the library calibrate and then test each system's "no match" threshold.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from audiofp import distort, philips, synth, wang  # noqa: E402

RESULTS = root / "results"
SR = synth.SR
N_TRACKS, TRACK_S, CLIP_S = 300, 30.0, 5.0
TARGET_FPR = 0.01
NEG_SEED = 100_000  # tracks with seeds from here on are never in the library

CONDITIONS = {
    "clean": lambda x, r: x,
    "white noise, 15 dB": lambda x, r: distort.white_noise(x, 15, r),
    "white noise, 5 dB": lambda x, r: distort.white_noise(x, 5, r),
    "white noise, 0 dB": lambda x, r: distort.white_noise(x, 0, r),
    "white noise, -5 dB": lambda x, r: distort.white_noise(x, -5, r),
    "pink noise, 0 dB": lambda x, r: distort.pink_noise(x, 0, r),
    "other music, 0 dB": lambda x, r: distort.mix(x, synth.track(int(r.integers(1 << 30)) + 10 ** 7, CLIP_S), 0),
    "telephone band": lambda x, r: distort.phone(x),
    "reverb, RT60 0.8 s": lambda x, r: distort.reverb(x, 0.8, r),
    "room recording": lambda x, r: distort.room_recording(x, r),
    "speed +1%": lambda x, r: distort.speed(x, 1.01),
    "speed +3%": lambda x, r: distort.speed(x, 1.03),
}

METHODS = ["constellation (Wang)", "bit pattern (Philips)", "bit pattern, soft search"]


def clip(track_audio, rng, seconds=CLIP_S):
    start = int(rng.integers(0, len(track_audio) - int(seconds * SR)))
    return track_audio[start:start + int(seconds * SR)], start / SR


def run_queries(W, P, x, true_track=None, true_offset=None):
    """Score of each method on one query: (claimed track, score where higher = more confident,
    offset correct?)."""
    out = {}
    t = time.perf_counter()
    m = W.query(x)
    out[METHODS[0]] = (m.track, m.score, true_offset is not None and abs(m.offset_s - true_offset) < 0.1,
                       time.perf_counter() - t)
    for name, flip in ((METHODS[1], 0), (METHODS[2], 8)):
        t = time.perf_counter()
        p = P.query(x, flip=flip)
        out[name] = (p.track, 1.0 - p.ber, true_offset is not None and abs(p.offset_s - true_offset) < 0.1,
                     time.perf_counter() - t)
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    library = [synth.track(s, TRACK_S) for s in range(N_TRACKS)]
    W, P = wang.Index(), philips.Index()
    t = time.perf_counter()
    for x in library:
        W.add(x)
    W.build()
    t_w = time.perf_counter() - t
    t = time.perf_counter()
    for x in library:
        P.add(x)
    P.build()
    t_p = time.perf_counter() - t
    audio_s = N_TRACKS * TRACK_S
    results = {"library": dict(tracks=N_TRACKS, seconds_each=TRACK_S, clip_seconds=CLIP_S),
               "index": {METHODS[0]: dict(entries=W.size, per_second=W.size / audio_s, megabytes=W.size * 12 / 1e6,
                                          build_seconds=t_w),
                         "bit pattern (Philips)": dict(entries=P.size, per_second=P.size / audio_s,
                                                       megabytes=P.size * 12 / 1e6, build_seconds=t_p)}}
    print("indexed", results["index"], flush=True)

    # --- negatives: calibrate the "no match" thresholds, then test them on fresh tracks
    names = list(CONDITIONS)
    neg = {m: [] for m in METHODS}
    for k in range(600):
        rng = np.random.default_rng(k)
        x, _ = clip(synth.track(NEG_SEED + k, TRACK_S), rng)
        x = CONDITIONS[names[k % len(names)]](x, rng)
        for m, (_, score, _, _) in run_queries(W, P, x).items():
            neg[m].append(score)
    thresholds = {}
    results["false_matches"] = {}
    for m in METHODS:
        calib, test = np.array(neg[m][:300]), np.array(neg[m][300:])
        thresholds[m] = float(np.quantile(calib, 1 - TARGET_FPR, method="higher")) + 1e-9  # accept: score > t
        results["false_matches"][m] = dict(threshold=thresholds[m], test_rate=float((test > thresholds[m]).mean()),
                                           paper_threshold_rate=float((test > 0.65).mean()) if "bit" in m else None)
    print("thresholds", results["false_matches"], flush=True)
    results["negative_scores"] = {m: neg[m] for m in METHODS}

    # --- positives under each condition
    results["conditions"] = {}
    pos_scores = {m: [] for m in METHODS}
    for c, fn in CONDITIONS.items():
        stats = {m: dict(identified=0, offset_ok=0, paper_threshold=0, top1=0, ms=0.0) for m in METHODS}
        for i in range(N_TRACKS):
            rng = np.random.default_rng(10_000 + i)
            x, off = clip(library[i], rng)
            for m, (tr, score, off_ok, dt) in run_queries(W, P, fn(x, rng), i, off).items():
                hit = tr == i and score > thresholds[m]
                stats[m]["identified"] += hit
                stats[m]["offset_ok"] += hit and off_ok
                stats[m]["paper_threshold"] += tr == i and score > 0.65
                stats[m]["top1"] += tr == i
                stats[m]["ms"] += dt * 1000
                if c == "room recording":
                    pos_scores[m].append(score)
        for m in METHODS:
            s = stats[m]
            results["conditions"].setdefault(c, {})[m] = dict(identified=s["identified"] / N_TRACKS,
                                                             offset_correct=s["offset_ok"] / N_TRACKS,
                                                             paper_threshold=s["paper_threshold"] / N_TRACKS,
                                                             top1=s["top1"] / N_TRACKS,
                                                             ms_per_query=s["ms"] / N_TRACKS)
        print(f"{c:22s}", "  ".join(f"{m.split(' (')[0][:14]}: {results['conditions'][c][m]['identified']:.1%}"
                                    for m in METHODS), flush=True)
    results["room_positive_scores"] = pos_scores

    # --- clip length and speed, on a subset of tracks
    sub = range(0, N_TRACKS, 2)
    results["clip_length"] = {}
    for secs in [1, 2, 3, 5, 10]:
        hits = {m: 0 for m in METHODS}
        for i in sub:
            rng = np.random.default_rng(20_000 + i)
            x, off = clip(library[i], rng, secs)
            for m, (tr, score, _, _) in run_queries(W, P, distort.room_recording(x, rng), i, off).items():
                hits[m] += tr == i and score > thresholds[m]
        results["clip_length"][secs] = {m: hits[m] / len(sub) for m in METHODS}
        print("clip", secs, results["clip_length"][secs], flush=True)
    results["speed"] = {}
    for f in [0.95, 0.97, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.03, 1.05]:
        hits = {m: 0 for m in METHODS}
        for i in sub:
            rng = np.random.default_rng(30_000 + i)
            x, off = clip(library[i], rng, CLIP_S * f)
            for m, (tr, score, _, _) in run_queries(W, P, distort.speed(x, f), i, off).items():
                hits[m] += tr == i and score > thresholds[m]
        results["speed"][f] = {m: hits[m] / len(sub) for m in METHODS}
        print("speed", f, results["speed"][f], flush=True)

    results["total_seconds"] = time.perf_counter() - t0
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1))
    figures(results, library, W, thresholds)


def figures(res, library, W, thresholds):
    colors = {METHODS[0]: "#2e86ab", METHODS[1]: "#f0b8a8", METHODS[2]: "#e07a5f"}

    # 1. the constellation and the offset histogram
    rng = np.random.default_rng(5)
    x, off = clip(library[7], rng)
    q = distort.room_recording(x, rng)
    S = wang.spectrogram(q)
    f, t = wang.peaks(S)
    fig = plt.figure(figsize=(16, 4.6))
    ax = fig.add_axes([0.04, 0.12, 0.42, 0.78])
    ext = [0, S.shape[1] * wang.HOP / wang.FS, 0, wang.FS / 2]
    ax.imshow(S, origin="lower", aspect="auto", extent=ext, cmap="Greys")
    ft = f * wang.FS / wang.N_FFT
    tt = t * wang.HOP / wang.FS
    for i in range(0, len(f), 9):  # a few anchor-target pairs
        j = [k for k in range(i + 1, min(i + 6, len(f))) if 0 < t[k] - t[i] <= 63]
        for k in j[:3]:
            ax.plot([tt[i], tt[k]], [ft[i], ft[k]], color="#e07a5f", lw=0.6, alpha=0.8)
    ax.scatter(tt, ft, s=10, color="#2e86ab", zorder=3)
    ax.set_xlabel("query time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title("5 s room recording: spectrogram, its peaks (blue) and some hashed pairs (orange)", fontsize=10)
    qh, qt = wang.fingerprint(q)
    # the strongest wrong track: best (track, offset) score among all other tracks
    scores = {}
    for tr in range(len(library)):
        if tr == 7:
            continue
        th, tt_db = wang.fingerprint(library[tr]) if tr < 40 else (None, None)
        if th is None:
            break
        db = {}
        for h_, t_ in zip(th, tt_db):
            db.setdefault(int(h_), []).append(t_)
        offs = [td - tq for h_, tq in zip(qh, qt) for td in db.get(int(h_), [])]
        if offs:
            u, c = np.unique(offs, return_counts=True)
            scores[tr] = c.max()
    wrong = max(scores, key=scores.get)
    for k, (track, label) in enumerate([(7, "the right track"), (wrong, "the best-scoring wrong track")]):
        a = fig.add_axes([0.52 + k * 0.245, 0.12, 0.2, 0.78])
        th, tt_db = wang.fingerprint(library[track])
        db = {}
        for h_, t_ in zip(th, tt_db):
            db.setdefault(int(h_), []).append(t_)
        pts = np.array([(tq, td) for h_, tq in zip(qh, qt) for td in db.get(int(h_), [])])
        if len(pts):
            d = pts[:, 1] - pts[:, 0]
            u, c = np.unique(d, return_counts=True)
            best = u[np.argmax(c)]
            on = (d == best) | (d == best + 1) | (d == best - 1)
            p = pts * wang.HOP / wang.FS
            a.scatter(p[~on, 0], p[~on, 1], s=4, color="#bbbbbb", label="other hits")
            a.scatter(p[on, 0], p[on, 1], s=8, color="#e07a5f", label=f"hits at the best offset: {on.sum()}")
            a.legend(fontsize=7, loc="lower right")
        a.set_xlim(0, 5)
        a.set_ylim(0, 30)
        a.set_xlabel("time in query (s)")
        a.set_ylabel("time in library track (s)")
        a.set_title(f"matching hashes: {label}\n({len(pts)} hits in total)", fontsize=10)
        a.grid(alpha=0.3)
    fig.savefig(RESULTS / "constellation.png", dpi=130)

    # 2. robustness by condition
    conds = list(res["conditions"])
    fig, ax = plt.subplots(figsize=(14, 4.8))
    w = 0.27
    for k, m in enumerate(METHODS):
        vals = [100 * res["conditions"][c][m]["identified"] for c in conds]
        ax.bar(np.arange(len(conds)) + (k - 1) * w, vals, w, color=colors[m], label=m)
    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("5 s clips identified (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title(f"Identification rate, {N_TRACKS} clips per condition, thresholds set for ≤1% false matches",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "robustness.png", dpi=130)

    # 3. clip length and speed
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    lens = sorted(res["clip_length"], key=float)
    for m in METHODS:
        a1.plot([float(s) for s in lens], [100 * res["clip_length"][s][m] for s in lens], "o-", color=colors[m], label=m)
        sp = sorted(res["speed"], key=float)
        a2.plot([100 * (float(s) - 1) for s in sp], [100 * res["speed"][s][m] for s in sp], "o-", color=colors[m],
                label=m)
    a1.set_xlabel("clip length (s)")
    a1.set_ylabel("identified (%)")
    a1.set_title("Room recordings: how long a clip is needed?", fontsize=10)
    a2.set_xlabel("playback speed change (%)")
    a2.set_title("Speed changes (tempo and pitch together)", fontsize=10)
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.set_ylim(0, 105)
    a1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "length_speed.png", dpi=130)

    # 4. score distributions
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
    neg = res["negative_scores"]
    pos = res["room_positive_scores"]
    bins = np.arange(0, 120, 2)
    a1.hist(np.clip(neg[METHODS[0]], 0, 118), bins, color="#bbbbbb", label="clips of unknown tracks")
    a1.hist(np.clip(pos[METHODS[0]], 0, 118), bins, color="#2e86ab", alpha=0.8, label="room recordings of known tracks")
    a1.axvline(thresholds[METHODS[0]], color="k", ls="--", lw=0.8)
    a1.set_xlabel("hashes agreeing on one offset (clipped at 118)")
    a1.set_title("Constellation: match score", fontsize=10)
    a1.legend(fontsize=8)
    b = np.linspace(0, 0.6, 61)
    a2.hist(1 - np.array(neg[METHODS[2]]), b, color="#bbbbbb", label="clips of unknown tracks")
    a2.hist(1 - np.array(pos[METHODS[2]]), b, color="#e07a5f", alpha=0.8, label="room recordings of known tracks")
    a2.axvline(1 - thresholds[METHODS[2]], color="k", ls="--", lw=0.8)
    a2.set_xlabel("bit error rate of best candidate (1.0 = no candidate found)")
    a2.set_title("Bit pattern, soft search: bit error rate", fontsize=10)
    a2.set_xlim(0, 0.6)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "scores.png", dpi=130)


def redraw():
    """Redraw the figures from results/results.json without rerunning the queries."""
    res = json.loads((RESULTS / "results.json").read_text())
    library = [synth.track(s, TRACK_S) for s in range(N_TRACKS)]
    W = wang.Index()
    for x in library:
        W.add(x)
    W.build()
    figures(res, library, W, {m: v["threshold"] for m, v in res["false_matches"].items()})


if __name__ == "__main__":
    redraw() if "--figures" in sys.argv else main()
