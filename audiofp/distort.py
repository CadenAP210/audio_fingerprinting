"""What happens to audio between a speaker and a phone: noise, other sounds, a narrow band,
room echo, clipping, and (for DJ edits and bad turntables) playback at a different speed.
All functions take and return float32 audio at synth.SR."""

import numpy as np
from scipy import signal

from .synth import SR


def _at_snr(x, noise, snr_db):
    px = np.mean(x.astype(np.float64) ** 2)
    pn = np.mean(noise.astype(np.float64) ** 2) + 1e-20
    return (x + noise * np.sqrt(px / pn / 10 ** (snr_db / 10))).astype(np.float32)


def white_noise(x, snr_db, rng):
    return _at_snr(x, rng.standard_normal(len(x)), snr_db)


def pink_noise(x, snr_db, rng):
    """1/f noise: most of its power is at low frequencies, like traffic or a crowd."""
    n = len(x)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    return _at_snr(x, np.fft.irfft(spec, n), snr_db)


def mix(x, other, snr_db):
    """Another sound (here: other music) on top, at the given signal-to-interference ratio."""
    return _at_snr(x, other[: len(x)], snr_db)


def phone(x):
    """Telephone band (300-3400 Hz) and mild clipping."""
    sos = signal.butter(4, [300, 3400], btype="band", fs=SR, output="sos")
    y = signal.sosfilt(sos, x)
    y = np.tanh(2.5 * y / (np.abs(y).max() + 1e-9))
    return y.astype(np.float32)


def reverb(x, rt60, rng):
    """Room echo: an impulse response of exponentially decaying noise with reverberation time
    rt60 seconds, after a direct path."""
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.91 * t / rt60)  # -60 dB at rt60
    ir[0] = 4.0 * np.abs(ir).max()  # direct sound
    y = signal.fftconvolve(x, ir)[: len(x)]
    return (y / np.abs(y).max() * 0.9).astype(np.float32)


def speed(x, factor):
    """Play faster (factor > 1) or slower: changes tempo and pitch together, like a turntable."""
    n = int(len(x) / factor)
    return np.interp(np.arange(n) * factor, np.arange(len(x)), x).astype(np.float32)


def room_recording(x, rng):
    """A phone held up in a noisy room: echo, telephone band, then crowd noise at 10 dB."""
    return pink_noise(phone(reverb(x, 0.4, rng)), 10, rng)
