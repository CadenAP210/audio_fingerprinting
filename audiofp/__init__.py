"""audiofp: two audio fingerprinting systems from scratch, compared on the same queries."""

from . import distort, philips, synth, wang

__all__ = ["distort", "philips", "synth", "wang"]
