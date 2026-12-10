# audio_fingerprinting

Two audio fingerprinting systems written from scratch in NumPy and SciPy, and tested against each other on the same damaged recordings:

- **Constellation hashing** (Wang, *An Industrial-Strength Audio Search Algorithm*, 2003). This is the Shazam method. It keeps the spectrogram's local peaks, hashes pairs of peaks as (f1, f2, Δt), and finds the track whose hits agree on one time offset.
- **Bit patterns** (Haitsma & Kalker, *A Highly Robust Audio Fingerprinting System*, 2002). This is the Philips method. Every 11.6 ms it records 32 bits: whether the energy difference between neighbouring frequency bands rose or fell. Two clips match when their bit error rate (BER) is low. It has two search modes:
  - plain lookup, which needs one sub-fingerprint to match exactly;
  - the paper's soft search, which also tries flipping the 8 least reliable bits.

The library is made of synthetic music, so nothing needs to be downloaded. Every number below is produced by `examples/experiments.py`.

![constellation](results/constellation.png)

*A 5 s room recording of track 7. Left: the spectrogram, its peaks, and some of the hashed peak pairs. Middle: each dot is a query hash found in track 7, plotted at its time in the query and its time in the track. The 41 hits on the diagonal agree on one offset; the rest are chance matches of common hashes. Right: the best-scoring wrong track has 76 hits, but at most 8 of them agree on any one offset.*

## Results

**Setup:**
- 300 tracks of 30 s each are indexed by both systems.
- Every query is a 5 s clip from a random position, damaged in one of 12 ways.
- Each method has a "no match" threshold. It is calibrated on 300 clips of tracks that are not in the library, aiming for 1% false matches, then checked on 300 more such clips.
- A query counts as identified only if it returns the right track and its score clears that threshold.

![robustness](results/robustness.png)

| 5 s clip (300 queries each) | constellation | bit pattern | bit pattern, soft search |
|---|---:|---:|---:|
| clean | 100% | 100% | 100% |
| white noise, 15 dB SNR | 100% | 98.7% | 100% |
| white noise, 5 dB | **98.7%** | 42.0% | 92.7% |
| white noise, 0 dB | **75.3%** | 10.0% | 53.3% |
| white noise, −5 dB | **11.3%** | 0.7% | 5.7% |
| pink noise, 0 dB | **85.0%** | 11.3% | 58.0% |
| another song on top, 0 dB | **92.0%** | 24.7% | 59.7% |
| telephone band (300–3400 Hz) + clipping | 100% | 99.0% | 100% |
| reverb, RT60 0.8 s | 60.7% | 61.3% | **97.0%** |
| room recording (reverb 0.4 s + phone band + pink noise at 10 dB) | 70.3% | 43.3% | **96.3%** |
| speed +1% | 17.3% | 48.0% | **65.0%** |
| speed +3% | 0% | 0% | 0% |
| false matches on 300 held-out unknown clips (target 1%) | 1.7% | 0.3% | 2.7% |
| query time | 4–7 ms | 3.5 ms | 16 ms |
| index | 290 hashes/s of audio | 85 sub-fingerprints/s | same index |

### What the numbers say

**The two methods fail in different ways.**
- Constellation hashing is best when the damage is *added* sound: noise, or another song played over the top. A peak that rises above the added noise stays in the same place, and anything the noise adds is just more unmatched peaks.
- Bit patterns are best when the damage *reshapes* the sound: reverb smears energy across time, and that moves peaks, while the sign of a band-energy difference tends to survive.
- The room recording mixes both kinds, and soft-search bit patterns win it, 96% to 70%.

**Constellation hashing nearly always ranks the right track first; the threshold is what stops it.**
- For room recordings, the top-scoring track was the right one in 100% of queries. Under white noise at −5 dB it still was in 95%.
- But clips of unknown tracks scored as high as 48 agreeing hashes (out of 600 tried), which is as many as a weak true match.
- So most "misses" in the table are correct answers that were not confident enough to report. If you know the clip is in the library, the method works much better than the table shows.
- The false-match tail comes from the music itself. All the synthetic tracks share a small set of chord progressions and scales, and are tuned within ±20 cents of A440. So the same (f1, f2, Δt) pairs appear in many tracks, and sometimes enough of them line up by chance (see `results/scores.png`). Real libraries are more varied in some ways (timbre, production) and less in others (covers, remasters, samples). This experiment cannot say which effect wins.

**Soft search is what makes bit patterns work.**
- Plain lookup needs at least one of the ~256 sub-fingerprints in the block to come through with all 32 bits intact. Under noise, that fails long before the BER would rule the match out.
- Flipping the 8 least reliable bits means 256 lookups per sub-fingerprint instead of one. It costs about 4.5× the query time, and lifts room recordings from 43% to 96%.
- It also raises the false-match rate on held-out clips from 0.3% to 2.7%, with the threshold calibrated to 1%. More candidates mean more chances for an unrelated clip to land a low BER.
- The paper's fixed threshold of BER < 0.35 gives 4.3% false matches with soft search on this library.

**Short clips:** soft-search bit patterns need much less audio.

![length and speed](results/length_speed.png)

Room recordings, identified out of 150:

| clip length | constellation | bit pattern | soft search |
|---|---:|---:|---:|
| 1 s | 0% | 7% | 61% |
| 2 s | 3% | 23% | 85% |
| 3 s | 23% | 41% | 93% |
| 5 s | 71% | 43% | 96% |
| 10 s | 99% | 40% | 96% |

- Constellation hashing improves steadily with length, because the number of agreeing hashes grows with the clip.
- The bit-pattern methods level off after 3 s. They score only the first 256 sub-fingerprints (3 s), as the paper does, so longer audio gives them nothing more to use.

**Speed changes break constellation hashing first.**
- Playing 1% fast moves every peak 1% higher in frequency and shrinks every Δt by 1%. At a 7.8 Hz bin width and Δt up to 63 frames, that is enough to change most hashes. Constellation hashing finds 93% at ±0.5% but 17–19% at ±1%.
- Bit patterns tolerate more, because a band is 5.9% wide. Soft search finds 95% at −2% and 77% at −3%.
- Every method reaches 0% at ±5%.
- The bit-pattern results are lopsided: slowing down is tolerated much better than speeding up (soft search finds 95% at −2% but 13% at +2%). The BER at the true alignment shows the same thing: a median of 0.14 at −1% against 0.25 at +1%. It is not an artefact of the resampler, since a polyphase resampler gives the same numbers. I haven't worked out the cause.

![scores](results/scores.png)

## How it works

`audiofp/wang.py`:
1. **Spectrogram:** resample to 8 kHz, then take a 1024-point STFT with a 256-sample hop (32 ms).
2. **Peaks:** keep points that are the maximum of their 25-bin × 13-frame neighbourhood and more than 2 (natural log) above the median. Then thin them to the 30 strongest per second.
3. **Hashes:** pair each peak (the anchor) with up to 10 later peaks within 63 frames and 100 bins. Each pair packs into a 24-bit hash: f1 (9 bits), f2 (9 bits), Δt (6 bits).
4. **Index:** one sorted array of (hash, track, time). Lookup is `searchsorted`, with no hash table.
5. **Query:** every hit votes for (track, database time − query time). Votes at neighbouring offsets are pooled, because a clip seldom starts on the frame grid. The score is the largest pooled vote.

`audiofp/philips.py`:
1. **Frames:** resample to 5 kHz. Frames are 2048 samples (0.41 s) with a hop of 58 samples (11.6 ms), as in the paper.
2. **Bands:** 33 logarithmic bands from 300 to 2000 Hz.
3. **Bits:** bit *m* is 1 when (E[n,m] − E[n,m+1]) − (E[n−1,m] − E[n−1,m+1]) > 0. The magnitude of that difference tells how reliable the bit is.
4. **Candidates:** any exact match of one query sub-fingerprint proposes an alignment. Soft search also looks up every pattern made by flipping some of the 8 weakest bits. Sub-fingerprints that occur more than 500 times in the library, such as silence, are skipped.
5. **Scoring:** each candidate is scored by the BER over the whole 256-sub-fingerprint block, and the lowest BER wins.

`audiofp/synth.py`:
- Each seed gives a track with its own tempo, key, chord progression, tuning, drum kit, and instruments. Instruments differ in harmonic spectrum, envelope, and vibrato.
- Each track has four parts: chords, bass, melody, and drums.
- The melody changes every 8 bars, and dynamics vary from bar to bar.
- Note timing is humanised by about ±6 ms. Without that jitter, repeated bars were sample-identical, and the constellation method often locked onto the right track at the wrong repeat (offset errors of exactly one or more bars).

`audiofp/distort.py`:
- white and pink noise at a set SNR;
- another track mixed on top;
- telephone band-pass with soft clipping;
- exponential-noise reverb with a direct path;
- speed change, which shifts tempo and pitch together, like a turntable.

## Caveats

- **The music is synthetic.** Real recordings have vocals, mixing and mastering, and far more timbral variety. Absolute rates on real music would differ. The comparison between the methods is the useful part, and I'd expect it to hold in direction rather than in magnitude.
- **The library is small.** 300 tracks (2.5 hours of audio) is tiny next to a commercial index of millions of tracks. At scale, false-match rates and lookup cost both grow, and both methods would need the pruning tricks their papers describe.
- **Some uncertainty is large.** False-match rates come from 300 held-out negatives each, so their uncertainty is about ±1 percentage point. The identification rates use 300 queries each (±3 points at worst).

## Running it

```
pip install -e ".[dev,plots]"
pytest                                    # 13 tests, a few seconds
python examples/experiments.py            # all numbers and figures, about 5 minutes
python examples/experiments.py --figures  # redraw figures from results/results.json
```

```python
from audiofp import synth, wang, distort
import numpy as np

W = wang.Index()
for seed in range(50):
    W.add(synth.track(seed))
W.build()
clip = synth.track(17)[16000 * 8 : 16000 * 13]        # 5 s from 8 s into track 17
noisy = distort.white_noise(clip, 5, np.random.default_rng(0))
print(W.query(noisy))   # Match(track=17, offset_s=7.968, score=242, runner_up=3)
```

## References

- A. Wang, "An Industrial-Strength Audio Search Algorithm", ISMIR 2003.
- J. Haitsma and T. Kalker, "A Highly Robust Audio Fingerprinting System", ISMIR 2002.

## License

MIT
