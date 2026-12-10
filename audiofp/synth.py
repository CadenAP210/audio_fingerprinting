"""Procedural music, so the experiments need no downloads.

Each track is fully determined by its seed: a tempo, a key, a four-chord progression, and four
parts (sustained chords, a bass line, a melody, drums) played by instruments with different
harmonic spectra and envelopes. The result is not great music, but it has what matters for
fingerprinting: harmonic notes that start and stop, percussive broadband hits, a rhythm and
repetition. Repetition matters because a repeated bar can fool a fingerprinting system into
the wrong time offset. Notes are humanised (timing and loudness jitter), so repeated bars are
similar but never sample-identical, as in a played performance.
"""

import numpy as np

SR = 16000
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
PROGRESSIONS = [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 4], [5, 3, 0, 4], [0, 4, 3, 4], [0, 2, 3, 4]]


def midi_hz(m, a4=440.0):
    return a4 * 2 ** ((m - 69) / 12)


def _instrument(rng):
    """A random timbre: harmonic amplitudes, inharmonicity, envelope and vibrato."""
    n = rng.integers(3, 12)
    decay = rng.uniform(0.3, 1.5)
    amps = np.array([rng.uniform(0.3, 1.0) / (k ** decay) for k in range(1, n + 1)])
    if rng.random() < 0.3:  # clarinet-like: odd harmonics only
        amps[1::2] *= 0.1
    return dict(amps=amps, attack=rng.uniform(0.003, 0.08), release=rng.uniform(0.05, 0.4),
                sustain=rng.uniform(0.3, 0.9), vibrato=rng.uniform(0, 0.006), stretch=rng.uniform(0, 0.0008))


def _note(inst, freq, dur, sr=SR):
    n = int(dur * sr)
    t = np.arange(n) / sr
    vib = 1 + inst["vibrato"] * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * freq * np.cumsum(vib) / sr
    y = np.zeros(n)
    for k, a in enumerate(inst["amps"], start=1):
        if freq * k * (1 + inst["stretch"] * k * k) > sr / 2 - 200:
            break
        y += a * np.sin(k * (1 + inst["stretch"] * k * k) * phase)
    env = np.ones(n)
    a = max(1, int(inst["attack"] * sr))
    env[:a] = np.linspace(0, 1, a)
    env[a:] = inst["sustain"] + (1 - inst["sustain"]) * np.exp(-np.arange(n - a) / (0.08 * sr))
    r = min(n, int(inst["release"] * sr))
    env[n - r:] *= np.linspace(1, 0, r)
    return y * env


def _kit(rng):
    """Each track gets its own drum sounds, as real recordings do."""
    return dict(kick_lo=rng.uniform(40, 70), kick_sweep=rng.uniform(60, 200), kick_decay=rng.uniform(8, 20),
                snare_tone=rng.uniform(150, 260), snare_decay=rng.uniform(15, 30))


def _drum(kind, rng, kit, sr=SR):
    if kind == "kick":
        n = int(0.25 * sr)
        t = np.arange(n) / sr
        f = kit["kick_lo"] + kit["kick_sweep"] * np.exp(-t * 30)
        return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * kit["kick_decay"])
    if kind == "snare":
        n = int(0.2 * sr)
        t = np.arange(n) / sr
        return (0.7 * rng.standard_normal(n) + 0.5 * np.sin(2 * np.pi * kit["snare_tone"] * t)) * \
            np.exp(-t * kit["snare_decay"])
    n = int(0.06 * sr)  # hi-hat: high-passed noise
    x = rng.standard_normal(n)
    x = np.diff(np.diff(x, prepend=0), prepend=0)
    return 0.3 * x * np.exp(-np.arange(n) / sr * 60)


def _place(out, sig, start, gain, rng=None):
    """Add sig at sample `start`. With rng, the note is humanised: played up to ~10 ms early or
    late and a little louder or softer, as a person would, so repeats are never sample-identical."""
    if rng is not None:
        start += rng.normal(0, 0.006) * SR
        gain *= rng.uniform(0.8, 1.1)
    s = max(0, int(start))
    if s >= len(out):
        return
    e = min(len(out), s + len(sig))
    out[s:e] += gain * sig[: e - s]


def track(seed, duration=30.0, sr=SR):
    """A deterministic piece of music, normalised to peak 0.9."""
    rng = np.random.default_rng(seed)
    bpm = rng.uniform(80, 160)
    beat = 60.0 / bpm * sr
    root = 45 + rng.integers(0, 12)
    scale = SCALES["major" if rng.random() < 0.6 else "minor"]
    prog = PROGRESSIONS[rng.integers(len(PROGRESSIONS))]
    chord_inst, bass_inst, lead_inst = _instrument(rng), _instrument(rng), _instrument(rng)
    kit = _kit(rng)
    a4 = 440.0 * 2 ** (rng.uniform(-0.2, 0.2) / 12)  # recordings are tuned slightly differently
    n = int(duration * sr)
    out = np.zeros(n)

    def degree(d, octave=0):
        return root + 12 * (octave + d // 7) + scale[d % 7]

    def new_motif():  # two bars of melody
        return [(rng.integers(0, 10), rng.choice([0.5, 0.5, 1.0, 1.0, 1.5, 2.0])) for _ in range(8)]

    motif = new_motif()
    bars = int(n / (4 * beat)) + 1
    drum_pattern = rng.integers(0, 3)
    for bar in range(bars):
        t0 = bar * 4 * beat
        d = prog[bar % 4]
        if bar % 8 == 0 and bar > 0:  # a new section: new melody, sometimes a new groove
            motif = new_motif()
            if rng.random() < 0.5:
                drum_pattern = rng.integers(0, 3)
        level = rng.uniform(0.7, 1.2)  # dynamics vary bar to bar
        # chords: triad, one per bar
        for k in (0, 2, 4):
            _place(out, _note(chord_inst, midi_hz(degree(d + k, 1), a4), 4 * beat / sr), t0, 0.12 * level, rng)
        # bass: root on beats 1 and 3, fifth on others
        for b in range(4):
            note = degree(d, -1) if b % 2 == 0 else degree(d + 4, -1)
            _place(out, _note(bass_inst, midi_hz(note, a4), 0.9 * beat / sr), t0 + b * beat, 0.3, rng)
        # melody: the motif transposed to the chord, sometimes altered
        t = t0
        for step, (deg, length) in enumerate(motif[(bar % 2) * 4:(bar % 2) * 4 + 4]):
            if rng.random() < 0.4:
                deg += rng.integers(-2, 3)
            if rng.random() < 0.1:  # a rest
                t += length * beat
                continue
            _place(out, _note(lead_inst, midi_hz(degree(d + deg, 2), a4), length * beat * 0.9 / sr), t, 0.22 * level, rng)
            t += length * beat
        # drums
        for b in range(8):  # eighth notes
            tb = t0 + b * beat / 2
            if b % 2 == 0 or rng.random() < 0.3:
                _place(out, _drum("hat", rng, kit), tb, 0.25 * rng.uniform(0.5, 1.0), rng)
            if (drum_pattern == 0 and b in (0, 4)) or (drum_pattern == 1 and b in (0, 3, 4)) or \
                    (drum_pattern == 2 and b in (0, 5)):
                _place(out, _drum("kick", rng, kit), tb, 0.6, rng)
            if b in (2, 6) or (bar % 4 == 3 and b == 7 and rng.random() < 0.6):  # with occasional fills
                _place(out, _drum("snare", rng, kit), tb, 0.35 * level, rng)
    return (0.9 * out / np.abs(out).max()).astype(np.float32)
