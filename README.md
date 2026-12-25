# Digital Ear (Spectral Ear) v1.7.0

Digital Ear (Spectral Ear) turns any mix into a labeled, measured-only JSON or text report — no mood or genre guesses, and no silent fallbacks if decoding fails. It covers ITU-R BS.1770-4 loudness and true peak, 1/3-octave spectrum gaps and resonances, per-band stereo correlation, DC offset and clipping runs, A-B reference comparison, loop-seam checks, optional PNG charts, and an importable Python API with a compact `--format agent` mode. MIT-licensed by Ultrademic Studios.

A measured-only audio analyzer. It turns a track into a labeled report of what can actually be computed from the samples — not a mood, genre, or listening judgment. Digital Ear and Spectral Ear are two names for the same analyzer.

It works standalone from the command line: no AI, internet, or API keys are needed. Its JSON report can also be fed to an AI so the AI talks about a mix using real measurements.

The analyzer covers:

- **Spectrum** — band energy, centroid, rolloff, 1/3-octave spectrum, gaps (dips) and peaks/resonances
- **Transients** — onsets and an estimated tempo (method named)
- **Stereo** — L/R correlation, side/mid width, balance, and per-band correlation (whole-mix)
- **Level and dynamics** — RMS, sample peak, crest, short-term dynamic range, clipping fraction
- **Loudness** — ITU-R BS.1770-4 integrated, short-term and momentary LUFS, loudness range, and inter-sample true peak
- **Signal integrity** — DC offset, clipped samples and consecutive clip runs, headroom below 0 dBTP

Every value is labeled as one of:

- **measured** — computed directly from the decoded samples
- **estimate** — an algorithm's best guess; the method is always named (for example Krumhansl–Schmuckler for key, or `librosa.beat.beat_track` for tempo)
- **derived** — calculated from other measured values (for example headroom from true peak, or the deltas from `compare.py`)
- **setting** — a window length, threshold, or rule chosen by the tool
- **not produced** — mood and genre are never inferred

If a library is missing, the file cannot be decoded, or the audio is empty, silent, or too short, the tool **fails loudly**: non-zero exit, an error on stderr, and nothing on stdout. It never fills in a guess to look complete.

## Files

- `analyze.py` — the audio analyzer
- `compare.py` — A-B / reference comparison of two tracks or two saved JSON reports
- `plot_ear.py` — optional PNG charts of the measured spectrum and dynamics (needs `matplotlib`)
- `run_ear.py` — thin wrapper with a pre-decode duration guard
- `loop_seam.py` — loop-seam checker (companion tool)
- `requirements.txt` — core Python dependencies (no matplotlib)
- `requirements-plot.txt` — optional dependency for `plot_ear.py` (`matplotlib>=3.7`)
- `tests/` — synthetic checks and invalid-input fixtures

## What's new in v1.7.0

- **Harmonic / percussive split (new top-level `hpss` block, `basis: derived`):** `librosa.decompose.hpss` (median-filter kernel 31, soft masks, power 2, margin 1) on the magnitude STFT (n_fft 2048, hop 1024) of the mono mix, resampled to 22,050 Hz so a 6-minute track stays well inside the 60 s analyzer timeout. It reports `harmonic_share_pct`, `percussive_share_pct` and `residual_share_pct` of the STFT energy. With margin 1 the two masks add up to 1, so |H| + |P| = |S| in every bin; because the masks are soft, the squared energies leave a residual: residual = sum(|S|^2) - sum(|H|^2) - sum(|P|^2) = sum(2|H||P|). The three shares add up to 100%. `hpr_db` = 10*log10(harmonic energy / percussive energy), or null with a note if either is zero. `bands` gives the same split for low (< 250 Hz), mid (250-4000 Hz) and high (4000-11025 Hz). When the native sample rate is below 44.1 kHz, `hpss.note` names the Nyquist limit and any band that is partly or fully above it is noted. Digitally silent files are still rejected (exit 5) before this step. The text report prints a `HARMONIC / PERCUSSIVE` line, and `--format agent` keeps the block. HPSS is a signal split, not source separation.
- **Section cues: `--format srt` and `--format vtt`:** the estimated section spans (0 s to the end) as SubRip or WebVTT cues. Each cue is labelled `Section N [estimate]` plus that section's measured RMS (dBFS, and dB vs the track) and spectral centroid. No verse/chorus names are guessed. Cues are contiguous, at least 1 ms long, and the last cue ends at the reported duration. Spectral Ear sections are structural macro segments, often longer than ideal Whisper chunks; they are useful as chapter or alignment cuts, or as input to downstream slicing.
- **`spectrogram.png` (optional, `plot_ear.py`):** a dark log-frequency spectrogram of the mono mix at the file's native sample rate, with estimated section boundaries. If the native rate is below 44.1 kHz, a dashed line marks the native Nyquist limit and the area above it is shaded. It needs the audio file; with only a JSON report it is skipped with a message on stderr, and `spectrum.png` and `dynamics.png` are still written.
- **`compare.py`:** new `hpss` deltas (harmonic, percussive and residual share in percentage points, and `hpr_db`). If either report is older than 1.7.0, they are null with a note.
- All earlier fields are unchanged apart from the version string.

## What's new in v1.6.2

- **Low sample-rate / Nyquist warning:** when a file's native sample rate is below the 44.1 kHz analysis rate, the file is upsampled and nothing above its Nyquist limit (half the native rate) is real. The report now says so: `spectrum.note` names the native rate, the analysis rate and the Nyquist limit, and lists which bands are partially truncated (for example, on a 16 kHz file `air` only covers 7000-8000 Hz) or completely above Nyquist, and notes that 1/3-octave bands whose lower edge is above Nyquist sit near the -200 dB floor. On stereo files `stereo.band_correlation.note` gets a short matching note (existing mono and dual-mono notes are kept), and the text report prints a `NOTE:` line under the file header. `--format agent` keeps both notes. Files at 44.1 kHz or above are unchanged apart from the version string.

## What's new in v1.6.1

- **Importable Python API:** `analyze_file(path)` imports the dependencies, checks the path and returns the report as a dict (same content as `--format json`). On failure it raises `AnalyzerError`, whose `.code` matches the command-line exit codes (2 bad path, 3 missing dependency, 4 decode failure, 5 empty/silent/too-short audio).
- **Compact agent output:** `python analyze.py TRACK --format agent` prints one compact JSON object with `"agent_compact": true`. Every value and its `basis` label is identical to `--format json`, but verbose `method` strings on measured and derived fields (estimates keep their method) and `limits` strings are dropped. A `note` is kept when a value is null or unavailable, or explains a mono, dual-mono or silent case. `basis_legend` is reduced to its keys. On the 24 s stereo notch test track: 12,268 bytes versus 28,754 bytes for `--format json`.
- **`compact_report(report)`:** the same compaction for Python callers. It does not modify its input.
- `--format text`, `json` and `both` are unchanged, and all v1.6 fields are unchanged.

```python
from analyze import analyze_file, compact_report, AnalyzerError

try:
    report = analyze_file("track.wav")
except AnalyzerError as e:
    print("analysis failed:", e, "code", e.code)
else:
    small = compact_report(report)
```

## What's new in v1.6

- **Per-band stereo correlation (`stereo.band_correlation`):** for each band of the usual layout (sub_bass < 60 Hz, low 60–300 Hz, mid 300–2500 Hz, high_mid 2500–7000 Hz, air > 7000 Hz), L and R are filtered with a zero-phase Butterworth filter (`scipy.signal.butter` SOS + `sosfiltfilt`; low-pass for sub_bass, high-pass for air, band-pass otherwise). Each band reports:
  - `lr_correlation`: Pearson correlation of the filtered L and R, from -1 to +1 (`measured`)
  - `side_energy_share_pct`: side power / (mid + side power) × 100 on the filtered channels (`derived`); 0% = mono in that band, about 50% = uncorrelated, 100% = fully inverted
  - Mono files and dual-mono files (identical L and R) get `{"value": null, "note": ...}`. A band that is silent, or silent in one channel, gets `null` with a note. Never NaN.
  - Use: wide or out-of-phase sub-bass (correlation well below 1, high side share) loses level when summed to mono.
- **Signal integrity (new top-level `integrity` block, `measured` except `headroom_db`):**
  - `dc_offset.per_channel`: mean sample value per channel (full scale = 1.0), plus `max_abs` and `max_abs_dbfs` (`null` with a note if the offset is exactly 0)
  - `clipped_sample_count` and `clipped_sample_pct`: samples with |sample| >= 0.999, the same threshold as `feel.clipped_sample_fraction` (so `clipped_sample_pct` = that fraction × 100)
  - `consecutive_clip_runs`: runs of 3 or more consecutive clipped samples within the same channel, summed over channels; `max_consecutive_clip_samples`: the longest such run. Long flat-topped runs point to hard clipping; isolated full-scale samples do not form runs.
  - `headroom_db`: 0.0 minus `loudness.true_peak_dbtp` (`derived`); negative means the true peak is above 0 dBTP
- **Peak / resonance detection (`spectrum.peaks`, `sections[].peaks`):** the mirror image of the gap detector, with the same neighbour window, judged range (100 Hz–12.5 kHz), floor and edge handling. A 1/3-octave band is flagged when it is >= 6 dB **above** the median of its neighbouring bands; adjacent flagged bands are merged (centre = highest band). Each peak reports `center_hz`, `height_db`, `level_db`, `reference_db`, `low_hz`, `high_hz`, width and `bands_hz`. `basis: estimate`. `spectrum.gaps` and `sections[].gaps` are unchanged.
- **`compare.py` 1.6 (additive):** `stereo.band_correlation_delta` (per band), an `integrity` block of deltas, and `spectrum.peaks` listing the peaks found in each report. Reports from 1.4/1.5 still compare; the new deltas are then `null` with a note.
- **`plot_ear.py` (optional):** dark-styled PNG charts, see below.
- The text report prints lines for per-band stereo, integrity and detected peaks.
- All v1.4 and v1.5 fields are unchanged.

## What's new in v1.5

- **Loudness (new top-level `loudness` block in the JSON):**
  - `integrated_lufs`: ITU-R BS.1770-4 gated integrated loudness (400 ms blocks, 75% overlap, absolute gate -70 LUFS, relative gate -10 LU)
  - `max_short_term_lufs`: loudest 3 s window (100 ms step); `null` with a note if the track is shorter than 3 s
  - `max_momentary_lufs`: loudest 400 ms window (100 ms step)
  - `loudness_range_lu`: EBU Tech 3342 loudness range (LRA)
  - `true_peak_dbtp`: inter-sample true peak from 4x oversampling, with `sample_peak_dbfs` and `true_peak_minus_sample_peak_db` alongside
  - Each field carries `basis`, `unit` and `method`. Values that can't be measured are `null` with a `note`, never NaN or Infinity.
  - The K-weighting filters are computed for the 44.1 kHz analysis rate (the 48 kHz coefficient table is not reused). Checked against `ffmpeg ebur128`: agreement within 0.1 LU on the included test signals.
  - Channel handling: mono and stereo use weight 1.0 per channel (BS.1770 sums L and R, so a stereo file with the same signal in both channels reads about 3 LU higher than the same signal as mono). Files with more than 2 channels use weight 1.0 for every channel; LFE exclusion and surround weights are not applied.
- **`compare.py`:** A-B / reference comparison of two tracks or two saved JSON reports.
- All v1.4 fields are unchanged.

### compare.py

```
compare.py TARGET REFERENCE [--format text|json|both] [--json-out FILE] [--text-out FILE]
```

- **Convention:** every delta = **target minus reference**. `+2.3 dB` means the target is 2.3 dB higher than the reference; `-2.3 dB` means it is 2.3 dB lower.
- Inputs are detected by content: a Spectral Ear JSON report (or a `--format both` output containing one) is read directly; anything else is treated as audio and analyzed with `analyze.py`.
- Deltas (all `derived`, each with the target and reference values):
  - `loudness`: integrated, max short-term and max momentary loudness (LU), loudness range (LU), true peak, sample peak, RMS, crest factor, dynamic range (dB)
  - `spectrum`: band energy share (percentage points), mean spectral centroid (Hz), and `third_octave_delta_db` per matching 1/3-octave centre, with `largest_differences` (top 5 by absolute dB) and a `loudness_matched` version that subtracts each track's integrated loudness (or RMS if loudness is missing) so tonal balance can be compared even when the two tracks differ in level
  - `stereo`: L/R correlation, side energy share (percentage points)
  - `rhythm`: tempo (BPM, only when both tracks have a high- or medium-confidence estimate; otherwise `null` with the reason), onset density
- If a value is missing or `null` in either report (for example a v1.4 report without `loudness`, or a mono file without stereo values), that delta is `null` with a note.
- From v1.6 it also reports `stereo.band_correlation_delta` (per band), an `integrity` block of deltas (DC offset, clipped sample %, consecutive clip runs, headroom), and `spectrum.peaks` listing the peaks found in each report. Reports from v1.4/v1.5 still compare; the new deltas are then `null` with a note.
- The output lists numeric differences only, with no judgements.

### plot_ear.py (optional)

```
plot_ear.py TARGET [--out-dir DIR] [--compare REF]
```

- `TARGET` and `REF` are each an audio file or a saved Spectral Ear JSON report.
- Needs `matplotlib` (`pip install -r requirements-plot.txt`). Without it, `plot_ear.py` exits with code 3 and prints that install command. The core analyzer does not need matplotlib.
- `spectrum.png`: the 1/3-octave level curve with detected gaps (cool highlight) and peaks/resonances (warm highlight) marked. With `--compare REF`, both curves are drawn loudness-matched (shifted by each track's integrated loudness, or RMS if loudness is missing) and a lower panel shows the loudness-matched delta (target minus reference).
- `dynamics.png`: the waveform envelope (min/max per column) with estimated section boundaries when the input is an audio file. For a JSON report there are no samples, so the measured energy curve is drawn instead. Below it, a readout of RMS, sample peak, true peak, integrated LUFS, crest factor and headroom.
- Charts show measured data only, with no mood or "feel" text.

## What it reports (JSON)

Whole track and per section (section boundaries are an estimate):
- **Band energy shares:** sub (`< 60 Hz`), low (`60–300 Hz`), mid (`300–2.5 kHz`), high-mid (`2.5–7 kHz`), air (`> 7 kHz`)
- **Levels & dynamics:** RMS dBFS, sample peak dBFS, crest factor dB
- **Loudness (v1.5, whole track):** integrated LUFS, max short-term LUFS, max momentary LUFS, loudness range LU, true peak dBTP
- **Stereo & timbre:** stereo correlation, side share, spectral centroid Hz, onset density
- **Tempo & key:** estimates with confidence scores (if confidence is low, treat them as unknown)
- **1/3-octave spectrum & gaps (v1.4):** long-term-average level spectrum and detected dips (`spectrum.third_octave`, `spectrum.gaps`, `sections[].third_octave_db`, `sections[].gaps`)
- **v1.6:** per-band stereo correlation (`stereo.band_correlation`), signal integrity (`integrity`), and detected peaks/resonances (`spectrum.peaks`, `sections[].peaks`)

Basis labels in the JSON output:
- `measured` — computed directly from the samples (RMS, sample peak, loudness, true peak, centroid, etc.)
- `estimate` — an algorithm's best guess (tempo, key, section boundaries, gap depth); the method is named alongside the value
- `derived` — calculated from other measured values (for example the deltas from `compare.py`)

## Limits (do not claim past these)

- **Not measured:** per-section LUFS or true peak, per-section tempo or key, vocals, instruments, or transients as a concept.
- Loudness and true peak are whole-track values. Tracks under 3 s have no short-term loudness or loudness range; tracks under 2 s are rejected.
- True peak uses 4x oversampling. On the classic inter-sample-peak test signal (fs/4 sine, samples at ±0.707) it reads about +0.1 dBTP against a theoretical 0.0 dBTP; `ffmpeg`'s own meter reads about +0.6 dBTP on the same signal.
- Tempo and key are estimates; low confidence means "do not state."
- A gap is a 1/3-octave band at least 6 dB below the median of its neighbours. Gap depth is an estimate and understates narrow notches (a 15 dB peaking cut reads about 11 dB).
- A peak/resonance is a 1/3-octave band at least 6 dB above the median of its neighbours. Like narrow notches, narrow resonances are understated (a 15 dB peaking boost with Q=3 reads about 12 dB); a band-wide 15 dB boost reads 15.0 dB. A strong notch can make its neighbours look like peaks.
- Per-band stereo values use filter edges at the band boundaries, so neighbouring bands overlap slightly. Band correlation is whole-track only.
- Clipping and DC offset are measured on the decoded samples at the 44.1 kHz analysis rate; lossy codecs and resampling can shift near-threshold samples. Samples at full scale are not necessarily audible distortion.
- Section boundaries are an estimate.
- `analyze.py` reads WAV, MP3, FLAC, and OGG (plus M4A/AAC and others when `ffmpeg` is installed).

## Install

Python 3.10+ is recommended. A virtual environment is a good idea:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-plot.txt   # optional, only for plot_ear.py
```

For mp3, m4a/aac, and some other compressed formats, install [ffmpeg](https://ffmpeg.org/) and keep it on your `PATH`. WAV, FLAC, and other formats supported by libsndfile work without it.

## Usage

```bash
python analyze.py TRACK --format text
python analyze.py TRACK --json-out out.json --text-out out.txt
python analyze.py TRACK --format json
python analyze.py TRACK --format agent   # compact JSON for AI agents / LLM prompts (v1.6.1)
python analyze.py TRACK --format srt     # section spans as SubRip cues (v1.7.0)
python analyze.py TRACK --format vtt     # section spans as WebVTT cues (v1.7.0)

# duration guard before decoding (e.g. 6 minutes = 360 s)
python run_ear.py TRACK --max-duration-s 360

# A-B comparison: target vs reference (audio files or saved JSON reports)
python compare.py target.wav reference.wav --format both

# optional PNG charts
python plot_ear.py TRACK --out-dir plots   # also writes spectrogram.png (v1.7.0)
python plot_ear.py target.json --compare reference.wav --out-dir plots
```

`--format` may be `text`, `json`, `both` (the default: a text report, then the JSON), `agent` (compact JSON, v1.6.1), or `srt` / `vtt` (section cues, v1.7.0). `analyze.py` also accepts `--input` / `-i` instead of a positional path.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Unexpected internal error |
| `2` | Bad input path or missing argument |
| `3` | Missing Python dependency (`plot_ear.py`: matplotlib missing) |
| `4` | Decode failure (`compare.py` / `plot_ear.py`: also an unreadable or non-Spectral-Ear JSON report) |
| `5` | Empty, silent, or too-short audio (< 2 s) |
| `6` | Too long (`run_ear.py --max-duration-s` only); `compare.py` / `plot_ear.py`: analysis of an audio input failed for another reason |

A synthetic stereo test tone (20 seconds, quiet 220 Hz then louder tones with 120 BPM clicks) can be generated and analyzed like this:

```bash
python tests/make_test_wav.py examples/test_synth.wav
python analyze.py examples/test_synth.wav --format text --json-out examples/test_synth.json
```

### Loop-seam checker

`loop_seam.py` is a companion tool in the same measured-only family. It compares the last and first stretch of a file around the wrap point a looper would use, and reports level, brightness, wrap-jump, and near-silence at the edges. It does not decide whether a loop is musically the right place to repeat.

```bash
python loop_seam.py TRACK --format text --json-out seam.json
python loop_seam.py --dir some/folder --summary-out seams.md
```

## Output format

JSON is tagged with `schema: spectral_ear_measured_v1` and a `basis_legend`. Top-level sections:

| Section | What it holds |
| --- | --- |
| `file` | basename, duration, native and analysis sample rates, channel count, decoder |
| `timeline` | estimated section boundaries (method named), per-section spectrum / transients / stereo / gaps / peaks, and a fixed-window energy curve |
| `spectrum` | mean centroid and 85% rolloff, energy share in sub-bass / low / mid / high-mid / air, `third_octave`, `gaps`, `peaks` |
| `transients` | onset count and density, tempo estimate with confidence notes |
| `stereo` | mono or stereo mode, L/R correlation, side-share width, L−R balance, `band_correlation` |
| `loudness` | integrated, max short-term and max momentary LUFS, loudness range, true peak, sample peak |
| `integrity` | DC offset per channel, clipped sample count and percentage, consecutive clip runs, longest clip run, headroom |
| `feel` | RMS, sample peak, crest, short-term dynamic range, clipped-sample fraction |
| `harmony` | key estimate when one is produced, with correlations and a confidence note |
| `interpretation` | `mood` and `genre` are always `null` |

A text report starts like this (numbers from the synthetic test tone above):

```
SPECTRAL EAR REPORT: test_synth.wav
20.0 s | 2 ch | 44100 Hz | all values [measured] unless tagged [estimate]

TIMELINE (sections)
  boundaries [estimate, ...method named...]
  1.    0.00-   8.00 s | ...
```

Every numeric or null leaf in the JSON sits under a dict that carries a `basis` key. `tests/check_basis.py` walks a report and lists any unlabeled values.

## Tests

Tests generate synthetic tones on the fly. No commercial or unreleased tracks are included.

```bash
python -m unittest tests.test_digital_ear -v
python tests/test_gaps.py      # gap detector; also runs test_v15.py, test_v16.py and test_v17.py
python tests/test_v15.py      # loudness, true peak, compare.py
python tests/test_v16.py      # per-band stereo, integrity, peaks, plot_ear.py
python tests/test_v17.py      # HPSS split, --format srt / --format vtt, compare.py hpss, spectrogram.png
python tests/check_basis.py examples/test_synth.json
```

`tests/test_gaps.py`, `tests/test_v15.py`, `tests/test_v16.py` and `tests/test_v17.py` are standalone scripts, so run them directly as shown rather than through `unittest discover`. `tests/empty.wav` (0 bytes), `tests/fake.mp3`, and `tests/notaudio.txt` are tiny invalid-input fixtures. Everything else is written to `tests/_generated/` at runtime.

## Known limits

- Tempo may read half or double the intended beat. Key is unreliable on sparse or single-pitch material, and is always an estimate.
- Loudness and true peak are whole-track values. Tracks under 3 s have no short-term loudness or loudness range; tracks under 2 s are rejected. Per-section LUFS or true peak is not measured.
- True peak uses 4x oversampling. On the classic inter-sample-peak test signal (fs/4 sine, samples at ±0.707) it reads about +0.1 dBTP against a theoretical 0.0 dBTP.
- A gap is a 1/3-octave band at least 6 dB below the median of its neighbours; a peak/resonance is one at least 6 dB above. Both are estimates and understate narrow notches or resonances (a 15 dB peaking cut or boost with Q=3 reads about 11–12 dB).
- Per-band stereo values use filter edges at the band boundaries, so neighbouring bands overlap slightly.
- Clipping and DC offset are measured on the decoded samples at the 44.1 kHz analysis rate; lossy codecs and resampling can shift near-threshold samples.
- Stereo figures describe the whole mix, not individual sources.
- Section boundaries are an estimate; section labels are by order and loudness only, not by musical function.

## Honest listening with Suno or banger

Digital Ear is a good first pass when you want to listen to a generated take without inflating it. Point the analyzer at the audio, then treat measured values as measured, and estimates as estimates with their method attached. It will not tell you whether a hook is catchy. That call stays with a human listener. The same pass can sit beside a Suno workflow or a songwriting skill such as banger: generate, measure, then decide.

## Credits

An Ultrademic Studios project, created and directed by Miri (@Ultrademic). Analyzer written by Lyra.

## License

MIT — see [LICENSE](LICENSE).
