#!/usr/bin/env python3
"""
Spectral Ear: measured-only audio analyzer (replacement for music_acoustic_analyzer.py).

Every number this tool prints is computed from the decoded audio samples.
There is NO fallback: if a library is missing, the file is missing, or the
audio cannot be decoded, the program exits non-zero with an error on stderr
and prints nothing on stdout.

Basis labels used in the output:
  measured        - computed directly from the samples (e.g. RMS, centroid)
  estimate        - an algorithm's best guess (tempo, key, section boundaries);
                    the method is always named alongside the value
  interpretation  - not produced by this tool (no mood/genre claims)

Changelog:
  v1.7.0  Harmonic/percussive separation (new top-level "hpss"): energy shares of the harmonic, percussive and
        residual parts of a soft-mask HPSS on the mono mix at 22,050 Hz (n_fft 2048, hop 1024), the
        harmonic-to-percussive ratio in dB, and a low/mid/high breakdown. New --format srt and --format vtt
        export the estimated section spans as subtitle cues labelled only with measured values.
        All earlier fields are unchanged.
  v1.6.2  Low-sample-rate warning: when the native sample rate is below the 44.1 kHz analysis rate, a
        note on spectrum (spectrum.note) and on stereo.band_correlation (stereo files) says the audio was
        upsampled and names the Nyquist limit and the bands it truncates or removes. The text report prints
        a NOTE line under the file header. Files at 44.1 kHz or above are unchanged apart from the version.
  v1.6.1  Importable API: analyze_file(path) returns the report dict (raises AnalyzerError, with .code).
        New optional --format agent: compact JSON (agent_compact: true) with the same values and basis
        labels, minus verbose method/limits strings. Existing text/json/both output is unchanged.
  v1.6  Per-band stereo correlation (stereo.band_correlation), signal integrity (new top-level "integrity":
        DC offset per channel, clipped samples at |sample| >= 0.999, runs of >= 3 consecutive clipped samples,
        headroom below 0 dBTP), and 1/3-octave peak/resonance detection (spectrum.peaks, sections[].peaks),
        the mirror image of the gap detector. All v1.4 and v1.5 fields are unchanged.
  v1.5  Loudness block (new top-level "loudness"): ITU-R BS.1770-4 integrated loudness (LUFS),
        max short-term (3 s) and max momentary (400 ms) loudness, EBU Tech 3342 loudness range (LU),
        and inter-sample true peak (dBTP, 4x oversampling). K-weighting coefficients are computed for
        the analysis sample rate. All v1.4 fields are unchanged. Companion tool: compare.py (A-B deltas).
  v1.4  1/3-octave long-term-average spectrum (whole track and per section) and gap detection
        (a band >= 6 dB below the median of its neighbouring bands). New fields only:
        spectrum.third_octave, spectrum.gaps, sections[].third_octave_db, sections[].gaps.
        All v1.3 fields are unchanged.
  v1.3  Per-section sample_peak_dbfs and crest_factor_db added (measured from the
        section's own samples, all channels). Nothing else changed.
  v1.2  Offset rejection, section-boundary gating.

Usage:
  analyze.py TRACK [--json-out FILE] [--text-out FILE] [--format text|json|both|agent|srt|vtt]

Exit codes: 2 bad input path, 3 missing dependency, 4 decode failure,
            5 empty/silent/too-short audio, 1 unexpected internal error.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

TOOL_VERSION = "spectral-ear 1.7.0"
ANALYSIS_SR = 44100          # analysis rate; keeps the >7 kHz "air" band meaningful
HOP = 512
N_FFT = 2048
MIN_DURATION_S = 2.0
BANDS = [  # DETP-v1 band layout (Hz)
    ("sub_bass", 0, 60), ("low", 60, 300), ("mid", 300, 2500),
    ("high_mid", 2500, 7000), ("air", 7000, None),
]
# Onset gating (flaw 1). onset_strength is the mean across mel bands of the
# positive frame-to-frame change in log power (dB). A real attack raises the
# spectrum by many dB; steady tones only ripple by a fraction of a dB, which
# librosa's default (max-normalised, delta=0.07) picker turns into ~20 "onsets"/s.
ONSET_MIN_RISE_DB = 1.0       # peak must exceed the local median by >= 1 dB mean rise
ONSET_MEDIAN_WIN_S = 1.0      # local median window (centred) for the rise test
# Offset rejection (v1.2): a hard note cut-off makes a broadband click that the
# onset envelope sees as a rise. Reject peaks where frame-RMS energy in the next
# ~58 ms (5 frames) is >= 6 dB below the previous ~58 ms: that is an ending, not an attack.
OFFSET_WIN_FRAMES = 5
OFFSET_DROP_DB = 6.0
# Tempo gating (flaw 2)
TEMPO_MIN_ONSETS = 8
TEMPO_MIN_ON_BEAT = 0.4
TEMPO_MIN_BEAT_SUPPORT = 0.5   # fraction of tracked beats (between first and last onset) that have an onset
# Stereo silent-channel rule (flaw 3): a channel is "silent" (or near it) when its
# peak is <= -120 dBFS, its RMS is <= -90 dBFS, or its RMS is >= 80 dB below the
# other channel's RMS.
SILENT_PEAK = 1e-6
SILENT_ABS_RMS_DBFS = -90.0
SILENT_REL_DB = 80.0
# Section-boundary gating (v1.2). Features are z-scored with a FLOORED spread so
# near-constant curves are not blown up into fake changes, and a candidate boundary
# must also show an absolute change in the raw features (2 s each side).
NOV_SCALE_FLOOR = (1.0, 0.05, 2.0)   # rms dB, log centroid (~5%), onset strength units
BOUND_MIN_RMS_STEP_DB = 2.5          # |mean RMS dB after - before|
BOUND_MIN_CENTROID_RATIO = 1.15      # centroid after/before (or before/after) >= 15%
BOUND_MIN_ONSET_RATE_STEP = 1.0      # |onsets/s after - before|
# 1/3-octave spectrum + gap detection (v1.4)
# Band centres are exact base-2 third-octaves: fc = 1000 * 2^(k/3) Hz (k=3 -> 2000.0 Hz), edges fc * 2^(+-1/6).
THIRD_OCT_K = list(range(-15, 13))      # 31.25 Hz ... 16 kHz (upper edge of k=12 is 17.96 kHz < Nyquist 22.05 kHz)
WELCH_NPERSEG = 16384                   # 2.69 Hz resolution at 44.1 kHz; bin power is split fractionally across band edges
GAP_MIN_DEPTH_DB = 6.0                  # X: a band must sit >= this far below its reference to be flagged
GAP_REF_HALF_WINDOW = 5                 # reference = median of up to 5 bands on each side (centre band excluded)
GAP_REF_MIN_NEIGHBOURS = 6              # fewer valid neighbours than this -> band is not judged
GAP_DETECT_MIN_HZ = 100.0               # bands judged only from here ...
GAP_DETECT_MAX_HZ = 12500.0             # ... to here (below: genre-dependent sub roll-off; above: codec/low-pass edges)
GAP_FLOOR_BELOW_PEAK_DB = 40.0          # bands more than 40 dB below the loudest band are not judged (and not used as neighbours): in a spectrum dominated by a few bands every other band would look like a gap
GAP_METHOD = ("per 1/3-octave band (centres 100 Hz-12.5 kHz): reference = median of the up-to-10 neighbouring band levels "
              "(5 each side, the band itself excluded); depth = reference minus the band's own level; a band is flagged when "
              "depth >= %.1f dB; adjacent flagged bands are merged into one gap (centre = deepest band). Bands more than %.0f dB below the loudest band "
              "are not judged." % (GAP_MIN_DEPTH_DB, GAP_FLOOR_BELOW_PEAK_DB))
GAP_LIMITS = ("Limits: levels are long-term averages over the whole track or section, so a gap that exists only briefly is averaged out. "
              "The reference is a median of neighbouring bands, so a gap wider than about 4 bands (1 1/3 octaves) pulls the reference down "
              "and its depth is under-reported. A spectrum with strong tonal peaks (e.g. a bass note) makes the neighbours of that peak "
              "look like gaps. A 1/3-octave band integrates its width, so a notch narrower than a band is shown shallower than its true "
              "depth. Judged range is 100 Hz-12.5 kHz only. The tool cannot say whether a gap is intentional (e.g. a high-pass or "
              "a deliberate cut). Depth is a measured level difference against an ESTIMATED reference curve, hence basis=estimate.")
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


ONSET_METHOD = ("librosa.onset.onset_detect on un-normalised onset-strength (delta 1.0 dB), "
                "keeping peaks >= 1.0 dB above the 1 s local median and dropping peaks followed by a >= 6 dB "
                "energy fall within ~58 ms (note cut-offs)")


class AnalyzerError(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def fail(msg, code):
    print(f"ERROR: {msg}", file=sys.stderr)
    print("No analysis was produced. This tool never outputs estimated or "
          "placeholder numbers in place of a real analysis.", file=sys.stderr)
    sys.exit(code)


def import_deps():
    missing = []
    mods = {}
    for name in ("numpy", "scipy", "soundfile", "librosa"):
        try:
            mods[name] = __import__(name)
        except Exception as e:  # ImportError or broken install
            missing.append(f"{name} ({e.__class__.__name__}: {e})")
    if missing:
        raise AnalyzerError(
            "required libraries missing: " + "; ".join(missing) +
            ". Install with: pip install librosa numpy soundfile scipy", 3)
    return mods


# --------------------------------------------------------------------------- decode
def decode(path, np, sf, librosa):
    """Return (samples[channels, n] float32 at ANALYSIS_SR, native_sr, channels, decoder)."""
    data, native_sr, decoder, sf_err = None, None, None, None
    try:
        data, native_sr = sf.read(path, dtype="float32", always_2d=True)
        decoder = "libsndfile"
    except Exception as e:
        sf_err = e
    if data is None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise AnalyzerError(
                f"could not decode '{path}' with libsndfile ({sf_err}) and ffmpeg "
                "is not installed (needed for m4a/aac and other formats).", 4)
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, "decoded.wav")
            proc = subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", path, "-vn",
                 "-c:a", "pcm_f32le", tmp], capture_output=True, text=True)
            if proc.returncode != 0 or not os.path.exists(tmp):
                detail = (proc.stderr or "").strip().splitlines()
                detail = detail[-1] if detail else f"exit {proc.returncode}"
                raise AnalyzerError(
                    f"could not decode '{path}' as audio. libsndfile: {sf_err}; "
                    f"ffmpeg: {detail}", 4)
            try:
                data, native_sr = sf.read(tmp, dtype="float32", always_2d=True)
            except Exception as e:
                raise AnalyzerError(f"ffmpeg output unreadable: {e}", 4)
        decoder = "ffmpeg"
    if data.size == 0 or data.shape[0] == 0:
        raise AnalyzerError(f"'{path}' decoded to zero samples.", 5)
    y = data.T.astype(np.float32)  # [channels, n]
    channels = y.shape[0]
    if not np.all(np.isfinite(y)):
        raise AnalyzerError("decoded audio contains NaN/Inf samples.", 4)
    if native_sr != ANALYSIS_SR:
        y = librosa.resample(y, orig_sr=native_sr, target_sr=ANALYSIS_SR, axis=-1)
    return y, int(native_sr), channels, decoder


# --------------------------------------------------------------------------- helpers
def m(value, unit=None, method=None, basis="measured", **extra):
    d = {"value": value, "basis": basis}
    if unit:
        d["unit"] = unit
    if method:
        d["method"] = method
    d.update(extra)
    return d


def r(x, n=2):
    return None if x is None else float(round(float(x), n))


def db(x, np, floor=1e-10):
    return 20.0 * np.log10(np.maximum(x, floor))


def estimate_key(chroma_mean, np):
    """Krumhansl-Schmuckler template correlation over 24 keys."""
    maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    mnr = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    if np.std(chroma_mean) == 0:
        return None
    scores = []
    for i in range(12):
        rot = np.roll(chroma_mean, -i)
        scores.append((float(np.corrcoef(rot, maj)[0, 1]), f"{NOTE_NAMES[i]} major"))
        scores.append((float(np.corrcoef(rot, mnr)[0, 1]), f"{NOTE_NAMES[i]} minor"))
    scores.sort(reverse=True)
    return scores


# --------------------------------------------------------------------------- analysis
def third_octave_levels(x, sr, np, sps):
    """Long-term-average power per 1/3-octave band, in dB (10*log10 of band power; same scale as RMS dBFS).
    Welch PSD (Hann, 50% overlap); band power = integral of the PSD between the band edges, with the PSD bins
    at the edges split fractionally (cumulative-sum interpolation). Returns (centers, lo_edges, hi_edges, levels_db)."""
    centers = np.array([1000.0 * 2 ** (k / 3.0) for k in THIRD_OCT_K])
    lo, hi = centers * 2 ** (-1 / 6.0), centers * 2 ** (1 / 6.0)
    n = len(x)
    nper = WELCH_NPERSEG
    while nper > 1024 and nper > n:
        nper //= 2
    f, pxx = sps.welch(x, fs=sr, window="hann", nperseg=nper, noverlap=nper // 2, detrend=False, scaling="density")
    df = float(f[1] - f[0])
    cum = np.concatenate([[0.0], np.cumsum(pxx * df)])          # cum[j] = power below bin j's lower boundary
    bounds = (np.arange(len(f) + 1) - 0.5) * df
    cum_at = lambda e: np.interp(e, bounds, cum)
    power = cum_at(hi) - cum_at(lo)
    levels = 10.0 * np.log10(np.maximum(power, 1e-20))
    return centers, lo, hi, levels


def detect_gaps(centers, lo, hi, levels, np):
    """See GAP_METHOD / GAP_LIMITS. Returns a list of gap dicts (deepest first)."""
    n = len(levels)
    valid = levels > (np.max(levels) - GAP_FLOOR_BELOW_PEAK_DB)
    depth = np.full(n, np.nan)
    ref = np.full(n, np.nan)
    for i in range(n):
        if not (GAP_DETECT_MIN_HZ <= centers[i] <= GAP_DETECT_MAX_HZ) or not valid[i]:
            continue
        idx = [j for j in range(max(0, i - GAP_REF_HALF_WINDOW), min(n, i + GAP_REF_HALF_WINDOW + 1))
               if j != i and valid[j] and centers[j] >= 50.0]
        if len(idx) < GAP_REF_MIN_NEIGHBOURS:
            continue
        ref[i] = float(np.median(levels[idx]))
        depth[i] = ref[i] - float(levels[i])
    flagged = [i for i in range(n) if not np.isnan(depth[i]) and depth[i] >= GAP_MIN_DEPTH_DB]
    gaps, run = [], []
    for i in flagged + [None]:
        if i is not None and (not run or i == run[-1] + 1):
            run.append(i)
            continue
        if run:
            d = max(run, key=lambda j: depth[j])
            gaps.append({
                "center_hz": r(float(centers[d]), 1),
                "depth_db": r(float(depth[d]), 1),
                "level_db": r(float(levels[d]), 1),
                "reference_db": r(float(ref[d]), 1),
                "low_hz": r(float(lo[run[0]]), 0), "high_hz": r(float(hi[run[-1]]), 0),
                "width_bands": len(run), "width_octaves": r(len(run) / 3.0, 2),
                "bands_hz": [r(float(centers[j]), 1) for j in run],
            })
        run = [i] if i is not None else []
    gaps.sort(key=lambda g: -g["depth_db"])
    return gaps


PEAK_MIN_HEIGHT_DB = GAP_MIN_DEPTH_DB   # a band must sit >= this far ABOVE its reference to be flagged
PEAK_METHOD = ("per 1/3-octave band (centres 100 Hz-12.5 kHz): reference = median of the up-to-10 neighbouring band levels "
               "(5 each side, the band itself excluded); height = the band's own level minus the reference; a band is flagged when "
               "height >= %.1f dB; adjacent flagged bands are merged into one peak (centre = highest band). Bands more than %.0f dB below the loudest band "
               "are not judged. Mirror image of the gap detector (spectrum.gaps)." % (PEAK_MIN_HEIGHT_DB, GAP_FLOOR_BELOW_PEAK_DB))
PEAK_LIMITS = ("Limits: levels are long-term averages over the whole track or section, so a resonance that exists only briefly is averaged out. "
               "The reference is a median of neighbouring bands, so a boost wider than about 4 bands (1 1/3 octaves) pulls the reference up "
               "and its height is under-reported. A 1/3-octave band integrates its width, so a resonance narrower than a band is shown lower than its true "
               "height. A spectrum with strong dips (e.g. a notch) makes the neighbours of that dip look like peaks. Judged range is 100 Hz-12.5 kHz only. "
               "The tool cannot say whether a peak is intentional (e.g. a deliberate boost) or a resonance. Height is a measured level difference "
               "against an ESTIMATED reference curve, hence basis=estimate.")


def detect_peaks(centers, lo, hi, levels, np):
    """Mirror of detect_gaps: bands >= PEAK_MIN_HEIGHT_DB above the median of their neighbours.
    Same judged range, floor, neighbour window and edge handling as detect_gaps. Returns peak dicts (highest first)."""
    n = len(levels)
    valid = levels > (np.max(levels) - GAP_FLOOR_BELOW_PEAK_DB)
    height = np.full(n, np.nan)
    ref = np.full(n, np.nan)
    for i in range(n):
        if not (GAP_DETECT_MIN_HZ <= centers[i] <= GAP_DETECT_MAX_HZ) or not valid[i]:
            continue
        idx = [j for j in range(max(0, i - GAP_REF_HALF_WINDOW), min(n, i + GAP_REF_HALF_WINDOW + 1))
               if j != i and valid[j] and centers[j] >= 50.0]
        if len(idx) < GAP_REF_MIN_NEIGHBOURS:
            continue
        ref[i] = float(np.median(levels[idx]))
        height[i] = float(levels[i]) - ref[i]
    flagged = [i for i in range(n) if not np.isnan(height[i]) and height[i] >= PEAK_MIN_HEIGHT_DB]
    peaks, run = [], []
    for i in flagged + [None]:
        if i is not None and (not run or i == run[-1] + 1):
            run.append(i)
            continue
        if run:
            d = max(run, key=lambda j: height[j])
            peaks.append({
                "center_hz": r(float(centers[d]), 1),
                "height_db": r(float(height[d]), 1),
                "level_db": r(float(levels[d]), 1),
                "reference_db": r(float(ref[d]), 1),
                "low_hz": r(float(lo[run[0]]), 0), "high_hz": r(float(hi[run[-1]]), 0),
                "width_bands": len(run), "width_octaves": r(len(run) / 3.0, 2),
                "bands_hz": [r(float(centers[j]), 1) for j in run],
            })
        run = [i] if i is not None else []
    peaks.sort(key=lambda g: -g["height_db"])
    return peaks


# --------------------------------------------------------------------------- v1.6: per-band stereo + integrity
CLIP_THRESHOLD = 0.999          # same threshold as feel.clipped_sample_fraction ("|sample| >= 0.999")
CLIP_RUN_MIN = 3                # a run of >= this many consecutive clipped samples in one channel counts as a clip run
BAND_FILTER_ORDER = 4           # Butterworth order (per direction; zero-phase sosfiltfilt doubles it)
BAND_SILENT_DBFS = -90.0        # a band whose louder channel RMS is at or below this is treated as silent in that band


def _band_sos(lo, hi, sr, sps):
    nyq = sr / 2.0
    if lo <= 0:
        return sps.butter(BAND_FILTER_ORDER, hi, btype="lowpass", fs=sr, output="sos")
    if hi is None or hi >= nyq:
        return sps.butter(BAND_FILTER_ORDER, lo, btype="highpass", fs=sr, output="sos")
    return sps.butter(BAND_FILTER_ORDER, [lo, hi], btype="bandpass", fs=sr, output="sos")


def band_correlation(y, sr, channels, is_stereo, dual_mono, np, sps):
    """Per DETP band: Pearson L/R correlation and side energy share (%) after zero-phase band filtering."""
    method_c = ("Pearson correlation of L and R after zero-phase Butterworth band filtering per band "
                "(order %d, scipy.signal.sosfiltfilt; sub_bass = low-pass 60 Hz, air = high-pass 7 kHz, others band-pass); "
                "1 = identical in both channels, 0 = unrelated, -1 = inverted" % BAND_FILTER_ORDER)
    method_s = ("side power / (mid + side power) x 100 on the same band-filtered L and R; mid = (L+R)/2, side = (L-R)/2; "
                "0% = mono in that band, 50% = uncorrelated equal-level channels, 100% = fully inverted")
    rng = {name: [lo, hi if hi else sr / 2.0] for name, lo, hi in BANDS}
    if not is_stereo:
        why = ("not available: mono file (single channel)" if channels < 2 else
               "not available: L and R are identical (dual mono), so every band would read correlation 1.0" if dual_mono else
               "not available: mono")
        return {"value": None, "basis": "measured", "method": method_c, "note": why,
                "band_ranges_hz": rng}
    L0, R0 = y[0].astype(np.float64), y[1].astype(np.float64)
    bands = {}
    for name, lo, hi in BANDS:
        sos = _band_sos(lo, hi, sr, sps)
        Lb, Rb = sps.sosfiltfilt(sos, L0), sps.sosfiltfilt(sos, R0)
        rl, rr = float(np.sqrt(np.mean(Lb ** 2))), float(np.sqrt(np.mean(Rb ** 2)))
        entry = {"range_hz": rng[name]}
        louder_db = float(db(max(rl, rr), np, 1e-30))
        corr, side, note = None, None, None
        if louder_db <= BAND_SILENT_DBFS:
            note = f"undefined: band is silent (louder channel RMS {louder_db:.1f} dBFS <= {BAND_SILENT_DBFS:.0f} dBFS)"
        else:
            Mid, Side = (Lb + Rb) / 2, (Lb - Rb) / 2
            e_m, e_s = float(np.mean(Mid ** 2)), float(np.mean(Side ** 2))
            side = 100.0 * e_s / (e_m + e_s) if (e_m + e_s) > 0 else None
            if np.std(Lb) == 0 or np.std(Rb) == 0:
                note = "undefined: a channel has zero variance in this band"
            else:
                c = float(np.corrcoef(Lb, Rb)[0, 1])
                if np.isfinite(c):
                    corr = max(-1.0, min(1.0, c))
                else:
                    note = "undefined: correlation not finite"
            # one channel silent inside the band: correlation is not meaningful
            lo_db, hi_db = float(db(min(rl, rr), np, 1e-30)), louder_db
            if lo_db <= BAND_SILENT_DBFS or lo_db <= hi_db - SILENT_REL_DB:
                corr = None
                note = "undefined: one channel is silent in this band"
        entry["lr_correlation"] = m(r(corr, 3), None, method_c)
        entry["side_energy_share_pct"] = m(r(side, 1), "%", method_s, basis="derived")
        if note:
            entry["lr_correlation"]["note"] = note
            if side is None:
                entry["side_energy_share_pct"]["note"] = note
        bands[name] = entry
    return {"basis": "measured", "method": method_c, "bands": bands,
            "note": "Band edges are filter -3 dB points, so neighbouring bands overlap slightly near their edges."
                    + (f" {channels}-channel file; uses channels 1-2 only." if channels > 2 else "")}


def _clip_runs(mask, np):
    """Lengths of runs of consecutive True values."""
    if mask.size == 0 or not mask.any():
        return np.zeros(0, dtype=np.int64)
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return ends - starts


def measure_integrity(y, true_peak_dbtp, np):
    ch, n = y.shape
    names = ["left", "right"] if ch == 2 else (["mono"] if ch == 1 else [f"ch{i+1}" for i in range(ch)])
    dc = [float(np.mean(y[c].astype(np.float64))) for c in range(ch)]
    max_abs = max(abs(v) for v in dc)
    dc_block = {
        "basis": "measured",
        "method": "mean sample value per channel over the whole file (0 = no DC offset; full scale = 1.0)",
        "per_channel": {nm: r(v, 6) for nm, v in zip(names, dc)},
        "max_abs": m(r(max_abs, 6), None, "largest |mean sample value| across channels"),
        "max_abs_dbfs": m(r(20.0 * np.log10(max_abs), 1) if max_abs > 0 else None, "dBFS",
                          "20*log10(max_abs DC offset)"),
    }
    if max_abs == 0:
        dc_block["max_abs_dbfs"]["note"] = "not applicable: DC offset is exactly 0"

    clipped = np.abs(y) >= CLIP_THRESHOLD
    per_ch_count = [int(clipped[c].sum()) for c in range(ch)]
    total = int(sum(per_ch_count))
    runs_per_ch, max_run = [], 0
    for c in range(ch):
        lens = _clip_runs(clipped[c], np)
        runs_per_ch.append(int(np.sum(lens >= CLIP_RUN_MIN)))
        if lens.size:
            max_run = max(max_run, int(lens.max()))
    thr_txt = f"|sample| >= {CLIP_THRESHOLD} (same threshold as feel.clipped_sample_fraction)"
    integ = {
        "basis": "measured",
        "dc_offset": dc_block,
        "clip_threshold": m(CLIP_THRESHOLD, None, "fixed clipping threshold", basis="setting"),
        "clipped_sample_count": m(total, "samples", f"count of samples with {thr_txt}, summed over all channels",
                                  per_channel={nm: v for nm, v in zip(names, per_ch_count)}),
        "clipped_sample_pct": m(r(100.0 * total / (ch * n), 6) if n else None, "%",
                                f"clipped samples / all samples (all channels) x 100; equals feel.clipped_sample_fraction x 100"),
        "consecutive_clip_runs": m(int(sum(runs_per_ch)), "runs",
                                   f"number of runs of >= {CLIP_RUN_MIN} consecutive samples with {thr_txt} within the same channel, summed over channels; "
                                   "flat-topped clipping produces long runs, isolated full-scale peaks do not",
                                   per_channel={nm: v for nm, v in zip(names, runs_per_ch)}, min_run_samples=CLIP_RUN_MIN),
        "max_consecutive_clip_samples": m(max_run, "samples",
                                          f"longest run of consecutive samples with {thr_txt} in any single channel"),
    }
    if true_peak_dbtp is None:
        integ["headroom_db"] = m(None, "dB", "0.0 minus true peak (dBTP)", basis="derived")
        integ["headroom_db"]["note"] = "not available: true peak unavailable"
    else:
        integ["headroom_db"] = m(r(0.0 - true_peak_dbtp, 1), "dB",
                                 "0.0 minus loudness.true_peak_dbtp; negative means the true peak is above 0 dBTP", basis="derived")
    integ["limits"] = ("Clipping is detected on the decoded samples at the 44.1 kHz analysis rate; lossy codecs and resampling can move "
                       "sample values slightly, so near-threshold samples may be counted differently than in the original file. "
                       "Samples at full scale are not necessarily audible distortion.")
    return integ


def analyze(path, mods):
    np, sf, librosa = mods["numpy"], mods["soundfile"], mods["librosa"]
    import scipy.signal as sps

    y, native_sr, channels, decoder = decode(path, np, sf, librosa)
    sr = ANALYSIS_SR
    n = y.shape[1]
    duration = n / sr
    if duration < MIN_DURATION_S:
        raise AnalyzerError(f"audio is {duration:.2f} s long; need at least {MIN_DURATION_S} s.", 5)
    mono = np.mean(y, axis=0)
    peak = float(np.max(np.abs(y)))
    if peak <= 1e-6:
        raise AnalyzerError("audio is digitally silent (peak below -120 dBFS); nothing to measure.", 5)

    # ---- frame features (mono mix)
    S = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    P = S ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    nf = S.shape[1]
    ftimes = librosa.frames_to_time(np.arange(nf), sr=sr, hop_length=HOP)
    rms = librosa.feature.rms(y=mono, frame_length=N_FFT, hop_length=HOP)[0][:nf]
    rms_db = db(rms, np)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)[:nf]
    # un-normalised envelope so delta is an absolute dB-rise threshold, then require
    # each peak to stand ONSET_MIN_RISE_DB above the local median (ignores ripple)
    cand = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP,
                                      backtrack=False, normalize=False, delta=ONSET_MIN_RISE_DB)
    mw = max(1, int(round(ONSET_MEDIAN_WIN_S / 2 * sr / HOP)))
    cand = [f for f in cand
            if onset_env[f] - np.median(onset_env[max(0, f - mw):f + mw + 1]) >= ONSET_MIN_RISE_DB]

    def energy_step_db(f):
        K = OFFSET_WIN_FRAMES
        after = np.sqrt(np.mean(rms[f:f + K] ** 2))
        before = np.sqrt(np.mean(rms[max(0, f - K):f] ** 2)) if f > 0 else 0.0
        return float(db(after, np) - db(before, np))
    onset_frames = np.array([f for f in cand if energy_step_db(f) > -OFFSET_DROP_DB], dtype=int)
    n_offset_rejected = len(cand) - len(onset_frames)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP)
    voiced = rms_db > (rms_db.max() - 60.0)   # ignore near-silent frames for spectral means

    def band_shares(fr_slice):
        Ps = P[:, fr_slice]
        tot = float(Ps.sum()) + 1e-20
        out = {}
        for name, lo, hi in BANDS:
            mask = (freqs >= lo) & ((freqs < hi) if hi else (freqs <= sr / 2))
            out[name] = float(Ps[mask].sum()) / tot
        return out

    def wmean(x, sl):
        v = voiced[sl]
        xs = x[sl]
        return float(np.mean(xs[v])) if v.any() else float(np.mean(xs))

    # ---- stereo helpers
    is_stereo = channels >= 2 and not np.allclose(y[0], y[1], atol=1e-7)
    dual_mono = channels >= 2 and not is_stereo

    def stereo_stats(s0, s1):
        """Return dict of corr/width/balance plus reasons when a value is undefined."""
        L, R = y[0, s0:s1], y[1, s0:s1]
        Mid, Side = (L + R) / 2, (L - R) / 2
        e_m, e_s = float(np.mean(Mid ** 2)), float(np.mean(Side ** 2))
        rl, rr = float(np.sqrt(np.mean(L ** 2))), float(np.sqrt(np.mean(R ** 2)))
        def silent(ch, own, other):
            own_db, other_db = float(db(own, np, 1e-30)), float(db(other, np, 1e-30))
            return (float(np.max(np.abs(ch))) <= SILENT_PEAK or own_db <= SILENT_ABS_RMS_DBFS
                    or own_db <= other_db - SILENT_REL_DB)
        sil_l, sil_r = silent(L, rl, rr), silent(R, rr, rl)
        out = {"silent": None, "corr": None, "corr_reason": None, "bal": None, "bal_reason": None,
               "width": e_s / (e_m + e_s) if (e_m + e_s) > 0 else None}
        if sil_l and sil_r:
            out["silent"] = "both channels silent"
            out["corr_reason"] = out["bal_reason"] = "undefined: both channels silent"
        elif sil_l or sil_r:
            out["silent"] = "left channel silent (right only)" if sil_l else "right channel silent (left only)"
            out["corr_reason"] = "undefined: one channel silent"
            out["bal_reason"] = ("undefined: one channel silent (no finite dB ratio); "
                                 f"{'left' if sil_l else 'right'} channel: peak <= -120 dBFS, RMS <= {SILENT_ABS_RMS_DBFS:.0f} dBFS, "
                                 f"or RMS >= {SILENT_REL_DB:.0f} dB below the other channel")
        else:
            if np.std(L) == 0 or np.std(R) == 0:
                out["corr_reason"] = "undefined: a channel has zero variance (DC only)"
            else:
                out["corr"] = float(np.corrcoef(L, R)[0, 1])
            out["bal"] = float(db(rl, np) - db(rr, np))
        return out

    def stereo_fields(st, corr_m, width_m, bal_m):
        d = {"lr_correlation": m(r(st["corr"], 3), None, corr_m),
             "width_side_share": m(r(st["width"], 3), None, width_m),
             "balance_l_minus_r_db": m(r(st["bal"], 1), "dB", bal_m)}
        if st["corr_reason"]:
            d["lr_correlation"]["note"] = st["corr_reason"]
        if st["bal_reason"]:
            d["balance_l_minus_r_db"]["note"] = st["bal_reason"]
        if st["silent"]:
            d["silent_channel"] = m(st["silent"], None,
                                    f"channel peak <= -120 dBFS, RMS <= {SILENT_ABS_RMS_DBFS:.0f} dBFS, or RMS >= {SILENT_REL_DB:.0f} dB below the other channel")
        return d

    # ---- section boundaries (estimate): checkerboard-style novelty on
    # z-scored [rms_db, log centroid, onset strength], smoothed ~0.5 s
    win = max(1, int(round(0.5 * sr / HOP)))
    feats = np.vstack([rms_db, np.log(np.maximum(centroid, 1.0)), onset_env])
    kern = np.ones(win) / win
    feats = np.vstack([np.convolve(f, kern, mode="same") for f in feats])
    floor = np.array(NOV_SCALE_FLOOR)[:, None]
    feats = (feats - feats.mean(axis=1, keepdims=True)) / np.maximum(feats.std(axis=1, keepdims=True), floor)
    W = max(2, int(round(2.0 * sr / HOP)))  # 2 s on each side
    novelty = np.zeros(nf)
    for t in range(W, nf - W):
        novelty[t] = np.linalg.norm(feats[:, t - W:t].mean(axis=1) - feats[:, t:t + W].mean(axis=1))
    min_gap_s = max(4.0, duration / 24.0)
    distance = max(1, int(round(min_gap_s * sr / HOP)))
    thresh = float(np.mean(novelty) + 1.0 * np.std(novelty))
    peaks, _ = sps.find_peaks(novelty, height=max(thresh, 0.75), distance=distance)
    edge = int(round(min_gap_s / 2 * sr / HOP))
    peaks = [p for p in peaks if edge <= p <= nf - 1 - edge]
    # refine each boundary to the sharpest raw feature change within +/-1 s
    raw = np.vstack([rms_db, np.log(np.maximum(centroid, 1.0)), onset_env])
    raw = (raw - raw.mean(axis=1, keepdims=True)) / np.maximum(raw.std(axis=1, keepdims=True), floor)
    jump = np.r_[0.0, np.linalg.norm(np.diff(raw[:2], axis=1), axis=0)]  # rms + centroid steps
    jump = np.convolve(jump, np.ones(3) / 3, mode="same")
    rad = int(round(1.0 * sr / HOP))
    peaks = sorted({int(max(1, p - rad) + np.argmax(jump[max(1, p - rad):min(nf, p + rad + 1)])) for p in peaks})

    # absolute-change gate on raw (un-normalised) features, 2 s either side
    def abs_change(p):
        a0, b1 = max(0, p - W), min(nf, p + W)
        # energy-mean RMS per side (dB of mean power), not the mean of dB values, so
        # silent gaps between sparse clicks do not dominate
        d_rms = float(db(np.sqrt(np.mean(rms[p:b1] ** 2)), np) - db(np.sqrt(np.mean(rms[a0:p] ** 2)), np))
        c_before = float(np.mean(centroid[a0:p][voiced[a0:p]])) if voiced[a0:p].any() else float(np.mean(centroid[a0:p]))
        c_after = float(np.mean(centroid[p:b1][voiced[p:b1]])) if voiced[p:b1].any() else float(np.mean(centroid[p:b1]))
        c_ratio = max(c_after, 1.0) / max(c_before, 1.0)
        tp = float(ftimes[p]); span = W * HOP / sr
        lo, hi = max(0.0, tp - span), min(duration, tp + span)
        d_on = (np.sum((onset_times >= tp) & (onset_times < hi)) / max(hi - tp, 1e-9) -
                np.sum((onset_times >= lo) & (onset_times < tp)) / max(tp - lo, 1e-9))
        ok = (abs(d_rms) >= BOUND_MIN_RMS_STEP_DB or max(c_ratio, 1 / c_ratio) >= BOUND_MIN_CENTROID_RATIO
              or abs(d_on) >= BOUND_MIN_ONSET_RATE_STEP)
        return ok
    # refinement can pull a boundary toward a file edge: re-apply the edge rule
    peaks = [p for p in peaks if edge <= p <= nf - 1 - edge and abs_change(p)]
    bounds = [0] + list(peaks) + [nf]

    # ---- tempo (estimate)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    tempo_block = {"value": None, "unit": "BPM", "basis": "estimate",
                   "method": "librosa.beat.beat_track on onset-strength envelope (dynamic-programming beat tracker)"}
    if len(beat_times) >= 4 and tempo > 0 and len(onset_times) >= 1:
        ibi = np.diff(beat_times)
        cv = float(np.std(ibi) / np.mean(ibi))
        tol = 0.05
        aligned = float(np.mean([np.min(np.abs(beat_times - t)) <= tol for t in onset_times]))
        span = (beat_times >= onset_times[0] - tol) & (beat_times <= onset_times[-1] + tol)
        bt_in = beat_times[span]
        support = (float(np.mean([np.min(np.abs(onset_times - b)) <= tol for b in bt_in]))
                   if len(bt_in) else 0.0)
        weak = (len(onset_times) < TEMPO_MIN_ONSETS or aligned < TEMPO_MIN_ON_BEAT
                or support < TEMPO_MIN_BEAT_SUPPORT)
        if weak:
            conf = "none"
        elif cv < 0.05 and aligned > 0.7:
            conf = "high"
        elif cv < 0.12 and aligned > 0.4:
            conf = "medium"
        else:
            conf = "low"
        tempo_block.update({
            "value": None if weak else r(tempo, 1),
            "median_inter_beat_bpm": m(r(60.0 / float(np.median(ibi)), 1), "BPM",
                                       "60 / median inter-beat interval of tracked beats", basis="estimate"),
            "beat_interval_cv": m(r(cv, 3), None, "std/mean of inter-beat intervals (lower = steadier)"),
            "onsets_on_beat_fraction": m(r(aligned, 3), None, f"fraction of onsets within {int(tol*1000)} ms of a tracked beat"),
            "beat_support_fraction": m(r(support, 3), None, f"fraction of tracked beats between first and last onset that have an onset within {int(tol*1000)} ms"),
            "confidence": conf,
            "confidence_note": ("no clear tempo: insufficient rhythmic onsets "
                                f"({len(onset_times)} onsets, {aligned*100:.0f}% on beat, {support*100:.0f}% of beats "
                                f"supported by an onset; need >= {TEMPO_MIN_ONSETS} onsets, >= {TEMPO_MIN_ON_BEAT*100:.0f}% "
                                f"on beat and >= {TEMPO_MIN_BEAT_SUPPORT*100:.0f}% beat support). Beat tracker's raw output "
                                f"{r(tempo,1)} BPM is not reported as a tempo.") if weak else (f"{conf}: rule = beat_interval_cv<0.05 and on-beat>0.7 -> high; "
                                "<0.12 and >0.4 -> medium; else low. Half/double-time "
                                f"({r(tempo/2,1)} / {r(tempo*2,1)} BPM) cannot be ruled out by this method."),
            "beats_tracked": m(len(beat_times), None, "count of beats from beat_track"),
        })
    else:
        tempo_block["confidence"] = "none"
        tempo_block["confidence_note"] = (f"no clear tempo: insufficient rhythmic onsets ({len(onset_times)} onsets, "
                                          f"{len(beat_times)} tracked beats; need >= {TEMPO_MIN_ONSETS} onsets)")

    if tempo_block["value"] is None:
        tempo_block["note"] = "no clear tempo: insufficient rhythmic onsets"
    if len(onset_times) >= 2:
        ioi = np.diff(onset_times)
        tempo_block["median_inter_onset_interval_s"] = m(
            r(float(np.median(ioi)), 3), "s", "median gap between consecutive detected onsets",
            events_per_minute=r(60.0 / float(np.median(ioi)), 1),
            ioi_cv=r(float(np.std(ioi) / np.mean(ioi)), 3))

    # ---- key (estimate)
    chroma = librosa.feature.chroma_cqt(y=librosa.resample(mono, orig_sr=sr, target_sr=22050), sr=22050)
    ks = estimate_key(chroma.mean(axis=1), np)
    if ks:
        key_block = {"value": ks[0][1], "basis": "estimate",
                     "method": "Krumhansl-Schmuckler profile correlation on mean CQT chroma (24 keys)",
                     "correlation": r(ks[0][0], 3), "runner_up": ks[1][1], "runner_up_correlation": r(ks[1][0], 3),
                     "confidence_note": ("low: top two keys within 0.05 correlation" if ks[0][0] - ks[1][0] < 0.05
                                         else "margin over runner-up >= 0.05") +
                                        "; single-pitch or atonal material makes this meaningless."}
    else:
        key_block = {"value": None, "basis": "estimate", "method": "Krumhansl-Schmuckler",
                     "confidence_note": "flat chroma; no key reported"}

    # ---- global measurements
    p95, p10 = np.percentile(rms_db[voiced], [95, 10]) if voiced.any() else (0, 0)
    rms_total = float(np.sqrt(np.mean(mono ** 2)))
    centroid_mean_all = wmean(centroid, slice(0, nf))
    onset_rate_all = len(onset_times) / duration
    rms_mean_db_all = float(db(rms_total, np))

    # ---- sections
    sections = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        t0 = float(ftimes[a]) if a < nf else duration
        t1 = duration if b >= nf else float(ftimes[b])
        sl = slice(a, b)
        sec_rms = float(np.sqrt(np.mean(mono[int(t0 * sr):int(t1 * sr)] ** 2)))
        n_on = int(np.sum((onset_times >= t0) & (onset_times < t1)))
        cent = wmean(centroid, sl)
        seg = y[:, int(t0 * sr):int(t1 * sr)]
        sec_peak = float(np.max(np.abs(seg))) if seg.size else 0.0
        sec = {
            "index": i + 1, "basis": "estimate",
            "method": "span between estimated section boundaries (see section_boundaries)",
            "start_s": r(t0), "end_s": r(t1), "duration_s": r(t1 - t0),
            "rms_dbfs": m(r(db(sec_rms, np), 1), "dBFS", "RMS of mono mix over section"),
            "rms_vs_track_db": m(r(db(sec_rms, np) - rms_mean_db_all, 1), "dB", "section RMS minus whole-track RMS"),
            "sample_peak_dbfs": m(r(db(sec_peak, np), 1), "dBFS", "max |sample| over all channels within this section (not true-peak)"),
            "crest_factor_db": m(r(db(sec_peak, np) - db(sec_rms, np), 1) if sec_rms > 0 and sec_peak > 0 else None, "dB", "section sample peak dBFS minus section RMS dBFS"),
            "spectral_centroid_hz": m(r(cent, 0), "Hz", "mean STFT centroid (frames within 60 dB of track max)"),
            "spectral_rolloff85_hz": m(r(wmean(rolloff, sl), 0), "Hz", "mean 85% rolloff"),
            "band_energy_share": m({k: r(v, 4) for k, v in band_shares(sl).items()}, "fraction of power",
                                   "STFT power summed per DETP band"),
            "onset_count": m(n_on, None, ONSET_METHOD),
            "onset_density_per_s": m(r(n_on / max(t1 - t0, 1e-9), 2), "onsets/s"),
        }
        seg_mono = mono[int(t0 * sr):int(t1 * sr)]
        if len(seg_mono) >= 4096:
            c_, l_, h_, lv_ = third_octave_levels(seg_mono, sr, np, sps)
            sec["third_octave_db"] = m([r(float(v_), 1) for v_ in lv_], "dB",
                                       "long-term average band power of this section per 1/3-octave band (centres: spectrum.third_octave.centers_hz); same scale as rms_dbfs")
            sec["gaps"] = {"basis": "estimate", "method": GAP_METHOD, "threshold_db": GAP_MIN_DEPTH_DB,
                           "value": detect_gaps(c_, l_, h_, lv_, np)}
            sec["peaks"] = {"basis": "estimate", "method": PEAK_METHOD, "threshold_db": PEAK_MIN_HEIGHT_DB,
                            "value": detect_peaks(c_, l_, h_, lv_, np)}
        if is_stereo:
            sec["stereo"] = stereo_fields(stereo_stats(int(t0 * sr), int(t1 * sr)),
                                          "Pearson corr of L and R samples", "side power / (mid+side power)",
                                          "L RMS minus R RMS")
        sections.append(sec)
    bound_block = {"value": [r(s["start_s"]) for s in sections[1:]], "unit": "s", "basis": "estimate",
                   "method": ("peaks in a 2 s-vs-2 s novelty curve over RMS dB, log centroid and onset strength, "
                              "each z-scored with its spread floored at 1 dB / 0.05 (~5%) / 2.0 units; a boundary is kept "
                              f"only if, 2 s either side, RMS changes >= {BOUND_MIN_RMS_STEP_DB} dB or centroid by "
                              f">= {round((BOUND_MIN_CENTROID_RATIO-1)*100)}% or onset rate by >= {BOUND_MIN_ONSET_RATE_STEP}/s; "
                              f"(RMS compared as energy means); min section length {r(min_gap_s,1)} s, no boundary within "
                              f"{r(min_gap_s/2,1)} s of either end")}

    # ---- coarse curves (timeline at fixed windows)
    step = max(1.0, round(duration / 40.0))
    curve = []
    t = 0.0
    while t < duration - 1e-6:
        t1 = min(duration, t + step)
        seg = mono[int(t * sr):int(t1 * sr)]
        fa, fb = int(t * sr / HOP), max(int(t * sr / HOP) + 1, int(t1 * sr / HOP))
        n_on = int(np.sum((onset_times >= t) & (onset_times < t1)))
        curve.append({"start_s": r(t), "end_s": r(t1),
                      "rms_dbfs": r(db(np.sqrt(np.mean(seg ** 2)), np), 1),
                      "centroid_hz": r(wmean(centroid, slice(fa, min(fb, nf))), 0),
                      "onsets_per_s": r(n_on / (t1 - t), 2), "basis": "measured"})
        t = t1

    if is_stereo:
        st_all = stereo_stats(0, n)
        stereo_block = {"mode": "stereo"}
        stereo_block.update(stereo_fields(
            st_all, "Pearson corr of L and R samples (1 = mono, 0 = unrelated, <0 = out of phase)",
            "side power / (mid+side power); 0 = mono, 0.5 = one channel only or uncorrelated equal channels",
            "L RMS minus R RMS"))
        if st_all["silent"]:
            stereo_block["note"] = st_all["silent"]
    elif dual_mono:
        stereo_block = {"mode": "mono", "note": f"{channels} channels but L and R are identical (dual mono)"}
    else:
        stereo_block = {"mode": "mono", "note": "single-channel file"}
    if channels > 2:
        stereo_block["note"] = f"{channels}-channel file; stereo metrics use channels 1-2 only"
    stereo_block["band_correlation"] = band_correlation(y, sr, channels, is_stereo, dual_mono, np, sps)
    nyq_note = nyquist_warning(native_sr)
    if nyq_note and is_stereo:
        bc = stereo_block["band_correlation"]
        extra = (f"upsampled from native {native_sr} Hz: no real content above the Nyquist limit "
                 f"({native_sr / 2.0:g} Hz) (upper bands capped/absent)")
        bc["note"] = (bc["note"] + "; " + extra) if bc.get("note") else extra

    crest = db(peak, np) - db(rms_total, np)
    t3_c, t3_l, t3_h, t3_lv = third_octave_levels(mono, sr, np, sps)
    third_oct = {"basis": "measured", "unit": "dB",
                 "method": ("Welch PSD (Hann, %d-sample segments, 50%% overlap) of the mono mix at %d Hz; band power integrated between "
                            "exact 1/3-octave edges (fc*2^-1/6 .. fc*2^1/6); level = 10*log10(power), same scale as rms_dbfs; long-term average over the whole file" % (WELCH_NPERSEG, ANALYSIS_SR)),
                 "centers_hz": [r(float(c), 1) for c in t3_c],
                 "level_db": [r(float(v_), 1) for v_ in t3_lv]}
    gap_block = {"basis": "estimate", "method": GAP_METHOD, "limits": GAP_LIMITS, "threshold_db": GAP_MIN_DEPTH_DB,
                 "judged_range_hz": [GAP_DETECT_MIN_HZ, GAP_DETECT_MAX_HZ],
                 "value": detect_gaps(t3_c, t3_l, t3_h, t3_lv, np)}
    peak_block = {"basis": "estimate", "method": PEAK_METHOD, "limits": PEAK_LIMITS, "threshold_db": PEAK_MIN_HEIGHT_DB,
                  "judged_range_hz": [GAP_DETECT_MIN_HZ, GAP_DETECT_MAX_HZ],
                  "value": detect_peaks(t3_c, t3_l, t3_h, t3_lv, np)}
    loudness_block = measure_loudness(y, sr, np, sps)
    result = {
        "schema": "spectral_ear_measured_v1",
        "tool": TOOL_VERSION,
        "basis_legend": {"measured": "computed from samples",
                         "estimate": "algorithmic guess; method named",
                         "interpretation": "not produced by this tool",
                         "setting": "fixed analysis parameter, not a property of the audio"},
        "file": {"name": os.path.basename(path),
                 "duration_s": m(r(duration, 2), "s"),
                 "native_sample_rate_hz": m(native_sr, "Hz"),
                 "analysis_sample_rate_hz": m(ANALYSIS_SR, "Hz", "fixed resample target for analysis", basis="setting"),
                 "channels": m(channels),
                 "decoder": decoder},
        "timeline": {"section_boundaries": bound_block, "sections": sections,
                     "curve_window_s": m(step, "s", "fixed window length for the curve", basis="setting"), "curve": curve,
                     "curve_basis": "measured (RMS dBFS, mean centroid Hz, onsets/s per fixed window)"},
        "spectrum": {
            "spectral_centroid_mean_hz": m(r(centroid_mean_all, 0), "Hz", "mean STFT centroid, non-silent frames"),
            "spectral_rolloff85_mean_hz": m(r(wmean(rolloff, slice(0, nf)), 0), "Hz"),
            "band_energy_share": m({k: r(v, 4) for k, v in band_shares(slice(0, nf)).items()},
                                   "fraction of power", "bands: sub<60, low 60-300, mid 300-2500, high_mid 2500-7000, air>7000 Hz"),
            "third_octave": third_oct,
            "gaps": gap_block,
            "peaks": peak_block,
            "nyquist_hz": m(min(native_sr, ANALYSIS_SR) / 2, "Hz", "half the lower of native/analysis rate; no content above this can be measured"),
        },
        "transients": {
            "onset_count": m(int(len(onset_times)), None, ONSET_METHOD),
            "offset_transients_rejected": m(int(n_offset_rejected), None,
                                            "onset-envelope peaks dropped because energy fell >= 6 dB right after (note cut-offs)"),
            "onset_density_mean_per_s": m(r(onset_rate_all, 2), "onsets/s"),
            "tempo": tempo_block,
        },
        "stereo": stereo_block,
        "loudness": loudness_block,
        "integrity": measure_integrity(y, loudness_block["true_peak_dbtp"]["value"], np),
        "feel": {
            "rms_dbfs": m(r(rms_mean_db_all, 1), "dBFS", "whole-track RMS, mono mix"),
            "sample_peak_dbfs": m(r(db(peak, np), 1), "dBFS", "max |sample| over all channels (not true-peak)"),
            "crest_factor_db": m(r(crest, 1), "dB", "peak dBFS minus RMS dBFS"),
            "dynamic_range_db": m(r(p95 - p10, 1), "dB", "95th minus 10th percentile of short-term (46 ms) RMS dB, non-silent frames"),
            "clipped_sample_fraction": m(r(float(np.mean(np.abs(y) >= 0.999)), 6), None, "|sample| >= 0.999"),
        },
        "hpss": measure_hpss(mono, native_sr, librosa, np),
        "harmony": {"key": key_block},
        "interpretation": {"mood": None, "genre": None, "basis": "interpretation",
                           "note": "Not measured. This tool does not infer mood or genre; any such claim is the reader's interpretation."},
    }
    if nyq_note:
        result["spectrum"]["note"] = nyq_note
    return result


# --------------------------------------------------------------------------- loudness (v1.5)
# ITU-R BS.1770-4 K-weighting, computed for the analysis sample rate by the bilinear transform
# (parameters as in Brecht De Man's evaluation / pyloudnorm), so the 48 kHz table is NOT reused at 44.1 kHz.
KW_SHELF = (1681.974450955533, 3.999843853973347, 0.7071752369554196)   # f0 Hz, gain dB, Q
KW_HIGHPASS = (38.13547087602444, 0.5003270373238773)                  # f0 Hz, Q
LOUDNESS_OFFSET = -0.691
ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0
LRA_REL_GATE_LU = -20.0
LOUDNESS_STEP_S = 0.1


def k_weighting_coeffs(sr, np):
    f0, gain, q = KW_SHELF
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (gain / 20.0)
    Vb = Vh ** 0.4996667741545416
    d = 1.0 + K / q + K * K
    b1 = np.array([(Vh + Vb * K / q + K * K) / d, 2.0 * (K * K - Vh) / d, (Vh - Vb * K / q + K * K) / d])
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / d, (1.0 - K / q + K * K) / d])
    f0, q = KW_HIGHPASS
    K = np.tan(np.pi * f0 / sr)
    d = 1.0 + K / q + K * K
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2.0 * (K * K - 1.0) / d, (1.0 - K / q + K * K) / d])
    return (b1, a1), (b2, a2)


def k_weight(y, sr, np, sps):
    (b1, a1), (b2, a2) = k_weighting_coeffs(sr, np)
    return sps.lfilter(b2, a2, sps.lfilter(b1, a1, y.astype(np.float64), axis=-1), axis=-1)


def _block_channel_powers(kw, sr, win_s, np):
    """Mean square per channel in windows of win_s, stepped by LOUDNESS_STEP_S. Returns [blocks, channels]."""
    n = kw.shape[1]
    w = int(round(win_s * sr))
    step = int(round(LOUDNESS_STEP_S * sr))
    if n < w:
        return np.zeros((0, kw.shape[0]))
    c = np.concatenate([np.zeros((kw.shape[0], 1)), np.cumsum(kw ** 2, axis=1)], axis=1)
    starts = np.arange(0, n - w + 1, step)
    return ((c[:, starts + w] - c[:, starts]) / w).T


def _block_loudness(z, weights, np):
    s = (z * weights[None, :]).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return LOUDNESS_OFFSET + 10.0 * np.log10(s), s


def _finite(x):
    if x is None:
        return None
    x = float(x)
    return x if x == x and abs(x) != float("inf") else None


def measure_loudness(y, sr, np, sps):
    """y: [channels, n] at sr. Returns the loudness block (dict)."""
    ch = y.shape[0]
    duration = y.shape[1] / sr
    # BS.1770 channel weights: 1.0 for L/R/C (and mono), 1.41 for surround. Channel layout is unknown for
    # files with more than 2 channels, so channels 3+ are weighted 1.0 and a note says so.
    weights = np.ones(ch)
    kw = k_weight(y, sr, np, sps)

    def gated_integrated():
        z = _block_channel_powers(kw, sr, 0.4, np)
        if len(z) == 0:
            return None, "not available: audio shorter than the 400 ms gating block"
        l, s = _block_loudness(z, weights, np)
        keep = (l > ABS_GATE_LUFS) & np.isfinite(l)
        if not keep.any():
            return None, "not available: every 400 ms block is below the -70 LUFS absolute gate (near-silent)"
        rel = LOUDNESS_OFFSET + 10.0 * np.log10(s[keep].mean()) + REL_GATE_LU
        keep2 = keep & (l > rel)
        if not keep2.any():
            return None, "not available: no block passed the relative gate"
        return _finite(LOUDNESS_OFFSET + 10.0 * np.log10(s[keep2].mean())), None

    def max_window(win_s):
        z = _block_channel_powers(kw, sr, win_s, np)
        if len(z) == 0:
            return None, f"not available: audio is {duration:.2f} s, shorter than the {win_s:g} s window"
        l, _ = _block_loudness(z, weights, np)
        l = l[np.isfinite(l)]
        if len(l) == 0:
            return None, "not available: all windows silent"
        return _finite(np.max(l)), None

    def loudness_range():
        z = _block_channel_powers(kw, sr, 3.0, np)
        if len(z) < 2:
            return None, f"not available: audio is {duration:.2f} s; loudness range needs at least two 3 s windows"
        l, s = _block_loudness(z, weights, np)
        keep = (l > ABS_GATE_LUFS) & np.isfinite(l)
        if not keep.any():
            return None, "not available: every 3 s window is below the -70 LUFS absolute gate"
        rel = LOUDNESS_OFFSET + 10.0 * np.log10(s[keep].mean()) + LRA_REL_GATE_LU
        g = l[keep & (l > rel)]
        if len(g) < 2:
            return None, "not available: fewer than two 3 s windows passed the gates"
        return _finite(np.percentile(g, 95) - np.percentile(g, 10)), None

    integ, integ_note = gated_integrated()
    st, st_note = max_window(3.0)
    mo, mo_note = max_window(0.4)
    lr, lr_note = loudness_range()

    # inter-sample true peak: 4x oversampling (windowed-sinc polyphase) per channel
    sample_peak = float(np.max(np.abs(y)))
    tp = sample_peak
    for c in range(ch):
        up = sps.resample_poly(y[c].astype(np.float64), 4, 1)
        tp = max(tp, float(np.max(np.abs(up))))
    tp_db = _finite(20.0 * np.log10(tp)) if tp > 0 else None
    sp_db = _finite(20.0 * np.log10(sample_peak)) if sample_peak > 0 else None

    def fld(val, unit, method, note=None, n=1):
        d = m(None if val is None else r(val, n), unit, method)
        if val is None and note:
            d["note"] = note
        return d

    block = {
        "basis": "measured",
        "standard": "ITU-R BS.1770-4 (K-weighting, gating) and EBU Tech 3342 (loudness range)",
        "channels_used": ch,
        "channel_weights": [1.0] * ch,
        "integrated_lufs": fld(integ, "LUFS",
                               "ITU-R BS.1770-4: K-weighting at the analysis rate, 400 ms blocks with 75% overlap (100 ms step), "
                               "absolute gate -70 LUFS, relative gate -10 LU below the absolute-gated mean; channel powers summed with weight 1.0",
                               integ_note),
        "max_short_term_lufs": fld(st, "LUFS", "maximum of 3 s sliding-window loudness, 100 ms step, ungated (EBU R128 short-term)", st_note),
        "max_momentary_lufs": fld(mo, "LUFS", "maximum of 400 ms sliding-window loudness, 100 ms step, ungated (EBU R128 momentary)", mo_note),
        "loudness_range_lu": fld(lr, "LU",
                                 "EBU Tech 3342: 3 s windows, 100 ms step, absolute gate -70 LUFS, relative gate -20 LU, "
                                 "95th minus 10th percentile of the gated short-term loudness", lr_note),
        "true_peak_dbtp": fld(tp_db, "dBTP",
                              "inter-sample true peak: max |sample| over all channels after 4x oversampling "
                              "(scipy.signal.resample_poly, windowed-sinc polyphase), and never below the sample peak",
                              "not available: silent"),
        "sample_peak_dbfs": fld(sp_db, "dBFS", "max |sample| over all channels (same measurement as feel.sample_peak_dbfs)",
                                "not available: silent"),
    }
    if tp_db is not None and sp_db is not None:
        block["true_peak_minus_sample_peak_db"] = m(r(tp_db - sp_db, 2), "dB",
                                                    "true peak dBTP minus sample peak dBFS (inter-sample overshoot)", basis="derived")
    if ch > 2:
        block["note"] = (f"{ch}-channel file: all channels weighted 1.0; LFE exclusion and the 1.41 surround weight "
                         "of BS.1770 are not applied because the channel layout is unknown")
    return block


# --------------------------------------------------------------------------- text report
def fmt_val(d):
    """Value for the text report; a null value prints its reason instead of 'None'."""
    if d["value"] is None:
        return f"n/a ({d.get('note', 'undefined')})"
    return d["value"]


def text_report(res):
    L = []
    f = res["file"]
    secs = res["timeline"]["sections"]
    tr_rms = res["feel"]["rms_dbfs"]["value"]
    tr_cent = res["spectrum"]["spectral_centroid_mean_hz"]["value"]
    L.append(f"SPECTRAL EAR REPORT: {f['name']}")
    L.append(f"{f['duration_s']['value']} s | {f['channels']['value']} ch | {f['native_sample_rate_hz']['value']} Hz | "
             f"all values [measured] unless tagged [estimate]")
    if res["spectrum"].get("note"):
        L.append("NOTE: " + res["spectrum"]["note"])
    L.append("")
    L.append("TIMELINE (sections)")
    L.append(f"  boundaries [estimate, {res['timeline']['section_boundaries']['method']}]")
    for s in secs:
        cent = s["spectral_centroid_hz"]["value"]
        bright = ("brighter than" if cent > tr_cent * 1.1 else "darker than" if cent < tr_cent * 0.9
                  else "near")
        line = (f"  {s['index']}. {s['start_s']:7.2f}-{s['end_s']:7.2f} s | energy {s['rms_dbfs']['value']} dBFS "
                f"({s['rms_vs_track_db']['value']:+} dB vs track) | brightness centroid {cent:.0f} Hz "
                f"({bright} track avg), rolloff {s['spectral_rolloff85_hz']['value']:.0f} Hz | "
                f"onsets {s['onset_density_per_s']['value']}/s")
        if "stereo" in s:
            line += f" | L/R corr {fmt_val(s['stereo']['lr_correlation'])}, width {fmt_val(s['stereo']['width_side_share'])}"
        L.append(line)
        b = s["band_energy_share"]["value"]
        L.append("       bands: " + ", ".join(f"{k} {v*100:.1f}%" for k, v in b.items()))
        sg = (s.get("gaps") or {}).get("value") or []
        if sg:
            L.append("       gaps [estimate]: " + "; ".join(f"{g['center_hz']:g} Hz -{g['depth_db']} dB ({g['low_hz']:g}-{g['high_hz']:g} Hz)" for g in sg))
        spk = (s.get("peaks") or {}).get("value") or []
        if spk:
            L.append("       peaks [estimate]: " + "; ".join(f"{g['center_hz']:g} Hz +{g['height_db']} dB ({g['low_hz']:g}-{g['high_hz']:g} Hz)" for g in spk))
    L.append("")
    gb = res["spectrum"].get("gaps")
    if gb:
        L.append("1/3-OCTAVE GAPS (whole track) [estimate]")
        L.append("  method: " + gb["method"])
        if gb["value"]:
            for g in gb["value"]:
                L.append(f"  gap: centre {g['center_hz']:g} Hz, depth {g['depth_db']} dB (band {g['level_db']} dB vs reference {g['reference_db']} dB), "
                         f"{g['low_hz']:g}-{g['high_hz']:g} Hz, width {g['width_bands']} band(s) = {g['width_octaves']} oct")
        else:
            L.append(f"  none: no band is >= {gb['threshold_db']} dB below its reference between {gb['judged_range_hz'][0]:g} Hz and {gb['judged_range_hz'][1]:g} Hz")
        L.append("  " + gb["limits"])
        L.append("")
    pb = res["spectrum"].get("peaks")
    if pb:
        L.append("1/3-OCTAVE PEAKS / RESONANCES (whole track) [estimate]")
        L.append("  method: " + pb["method"])
        if pb["value"]:
            for g in pb["value"]:
                L.append(f"  peak: centre {g['center_hz']:g} Hz, height {g['height_db']} dB (band {g['level_db']} dB vs reference {g['reference_db']} dB), "
                         f"{g['low_hz']:g}-{g['high_hz']:g} Hz, width {g['width_bands']} band(s) = {g['width_octaves']} oct")
        else:
            L.append(f"  none: no band is >= {pb['threshold_db']} dB above its reference between {pb['judged_range_hz'][0]:g} Hz and {pb['judged_range_hz'][1]:g} Hz")
        L.append("  " + pb["limits"])
        L.append("")
    L.append(f"ENERGY CURVE ({res['timeline']['curve_window_s']['value']} s windows: start s: RMS dBFS / centroid Hz / onsets per s)")
    row = [f"{c['start_s']:g}: {c['rms_dbfs']}/{c['centroid_hz']:.0f}/{c['onsets_per_s']}" for c in res["timeline"]["curve"]]
    for i in range(0, len(row), 5):
        L.append("  " + " | ".join(row[i:i + 5]))
    L.append("")
    L.append("SUMMARY")
    sp = res["spectrum"]
    b = sp["band_energy_share"]["value"]
    L.append(f"  Spectrum: centroid {sp['spectral_centroid_mean_hz']['value']:.0f} Hz, rolloff85 "
             f"{sp['spectral_rolloff85_mean_hz']['value']:.0f} Hz; low (<300 Hz) {(b['sub_bass']+b['low'])*100:.1f}%, "
             f"mid (300-2500) {b['mid']*100:.1f}%, high (>2500) {(b['high_mid']+b['air'])*100:.1f}% of power "
             f"[sub {b['sub_bass']*100:.1f} / low {b['low']*100:.1f} / mid {b['mid']*100:.1f} / high-mid "
             f"{b['high_mid']*100:.1f} / air {b['air']*100:.1f}]")
    t = res["transients"]
    tp = t["tempo"]
    L.append(f"  Transients: {t['onset_count']['value']} onsets, {t['onset_density_mean_per_s']['value']}/s average")
    if tp["value"] is not None:
        L.append(f"  Tempo [estimate, beat_track]: {tp['value']} BPM, confidence {tp['confidence']} "
                 f"(beat-interval CV {tp['beat_interval_cv']['value']}, {tp['onsets_on_beat_fraction']['value']*100:.0f}% of onsets on beat; "
                 f"half/double time not excluded)")
    else:
        L.append(f"  Tempo [estimate]: none ({tp['confidence_note']})")
    if "median_inter_onset_interval_s" in tp:
        io = tp["median_inter_onset_interval_s"]
        L.append(f"  Onset spacing [measured]: median {io['value']} s between onsets ({io['events_per_minute']} per minute, "
                 f"interval CV {io['ioi_cv']}); this is event spacing, not a beat-tracked tempo")
    st = res["stereo"]
    if st["mode"] == "stereo":
        pre = f"{st['note']}; " if st.get("note") else ""
        bal = st["balance_l_minus_r_db"]
        bal_s = f"{bal['value']} dB" if bal["value"] is not None else f"n/a ({bal.get('note', 'undefined')})"
        L.append(f"  Stereo: {pre}L/R correlation {fmt_val(st['lr_correlation'])}, width (side share) "
                 f"{fmt_val(st['width_side_share'])}, balance L-R {bal_s}")
    else:
        L.append(f"  Stereo: mono ({st['note']})")
    bc = st.get("band_correlation")
    if bc:
        if bc.get("bands"):
            parts = []
            for name, e in bc["bands"].items():
                c_, s_ = e["lr_correlation"]["value"], e["side_energy_share_pct"]["value"]
                parts.append(f"{name} " + ("n/a" if c_ is None else f"{c_:+.3f}") + "/" + ("n/a" if s_ is None else f"{s_}%"))
            L.append("  Stereo per band [measured corr / derived side share]: " + ", ".join(parts))
        else:
            L.append(f"  Stereo per band: n/a ({bc.get('note', 'undefined')})")
    ig = res.get("integrity")
    if ig:
        dcb = ig["dc_offset"]
        dcs = ", ".join(f"{k} {v:+.6f}" for k, v in dcb["per_channel"].items())
        hd = ig["headroom_db"]["value"]
        L.append(f"  Integrity [measured]: DC offset {dcs} (max |DC| {dcb['max_abs']['value']}"
                 + (f" = {dcb['max_abs_dbfs']['value']} dBFS" if dcb['max_abs_dbfs']['value'] is not None else "") + "); "
                 f"clipped samples (|sample| >= {ig['clip_threshold']['value']}) {ig['clipped_sample_count']['value']} "
                 f"({ig['clipped_sample_pct']['value']}%); runs of >= {CLIP_RUN_MIN} consecutive clipped samples "
                 f"{ig['consecutive_clip_runs']['value']}, longest run {ig['max_consecutive_clip_samples']['value']} samples; "
                 f"headroom below 0 dBTP [derived] {'n/a' if hd is None else str(hd) + ' dB'}")
    fe = res["feel"]
    L.append(f"  Feel: RMS {fe['rms_dbfs']['value']} dBFS, sample peak {fe['sample_peak_dbfs']['value']} dBFS, crest "
             f"{fe['crest_factor_db']['value']} dB, dynamic range (P95-P10 short-term RMS) {fe['dynamic_range_db']['value']} dB, "
             f"clipped samples {fe['clipped_sample_fraction']['value']*100:.4f}%")
    ld = res.get("loudness")
    if ld:
        def lv(key, unit):
            d = ld[key]
            return f"{d['value']} {unit}" if d["value"] is not None else f"n/a ({d.get('note', 'undefined')})"
        L.append(f"  Loudness [measured, ITU-R BS.1770-4]: integrated {lv('integrated_lufs', 'LUFS')}, "
                 f"max short-term (3 s) {lv('max_short_term_lufs', 'LUFS')}, max momentary (400 ms) {lv('max_momentary_lufs', 'LUFS')}, "
                 f"loudness range {lv('loudness_range_lu', 'LU')}; true peak {lv('true_peak_dbtp', 'dBTP')} "
                 f"(sample peak {lv('sample_peak_dbfs', 'dBFS')})")
    k = res["harmony"]["key"]
    if k["value"]:
        L.append(f"  Key [estimate, Krumhansl-Schmuckler]: {k['value']} (r={k['correlation']}; runner-up "
                 f"{k['runner_up']} r={k['runner_up_correlation']}; {k['confidence_note']})")
    else:
        L.append(f"  Key [estimate]: none ({k['confidence_note']})")
    hp = res.get("hpss")
    if hp:
        if hp["harmonic_share_pct"]["value"] is None:
            L.append(f"HARMONIC / PERCUSSIVE [derived]: n/a ({hp['harmonic_share_pct'].get('note', 'undefined')})")
        else:
            L.append(f"HARMONIC / PERCUSSIVE [derived, HPSS at {hp['settings']['sample_rate_hz']} Hz]: "
                     f"harmonic {hp['harmonic_share_pct']['value']}% | percussive {hp['percussive_share_pct']['value']}% | "
                     f"residual {hp['residual_share_pct']['value']}% | H/P ratio {fmt_val(hp['hpr_db'])} dB")
    L.append("  Interpretation: none. Mood and genre are not measured by this tool.")
    return "\n".join(L)


def check_input_path(path):
    """Same input checks and exit codes as the command line. Raises AnalyzerError."""
    if not path:
        raise AnalyzerError("no input file given.", 2)
    if not os.path.exists(path):
        raise AnalyzerError(f"input file '{path}' does not exist.", 2)
    if not os.path.isfile(path):
        raise AnalyzerError(f"input '{path}' is not a regular file.", 2)
    if os.path.getsize(path) == 0:
        raise AnalyzerError(f"input file '{path}' is empty (0 bytes).", 5)


def nyquist_warning(native_sr):
    """Warning text for files whose native sample rate is below ANALYSIS_SR (they are upsampled for analysis),
    or None when native_sr >= ANALYSIS_SR. Names the Nyquist limit and which BANDS it truncates or removes."""
    if native_sr >= ANALYSIS_SR:
        return None
    nyq = native_sr / 2.0
    partial, absent = [], []
    for name, lo, hi in BANDS:
        top = hi if hi else ANALYSIS_SR / 2.0
        if nyq <= lo:
            absent.append(name)
        elif nyq < top:
            partial.append(f"{name} only covers {lo:g}-{nyq:g} Hz")
    parts = []
    if partial:
        parts.append("partially above Nyquist: " + ", ".join(partial))
    if absent:
        parts.append("completely above Nyquist (absent): " + ", ".join(absent))
    impact = ("; ".join(parts) + ". ") if parts else ""
    return (f"upsampled from native {native_sr} Hz to {ANALYSIS_SR} Hz: no real audio content exists above the "
            f"Nyquist limit ({nyq:g} Hz). " + impact +
            "Upsampling cannot recreate content above that limit; 1/3-octave bands whose lower edge is above "
            "Nyquist carry no real energy (near the -200 dB floor), and band shares above it are not meaningful.")


# --------------------------------------------------------------------------- harmonic / percussive separation (v1.7.0)
HPSS_SR = 22050
HPSS_N_FFT = 2048
HPSS_HOP = 1024
HPSS_KERNEL = 31
HPSS_BANDS = (("low", 0.0, 250.0), ("mid", 250.0, 4000.0), ("high", 4000.0, None))
HPSS_METHOD = ("librosa.decompose.hpss (median-filter kernel 31 frames in time for the harmonic part and 31 bins in "
               "frequency for the percussive part; soft masks with power 2.0 and margin 1.0) on the magnitude STFT "
               "(Hann, n_fft 2048, hop 1024) of the mono mix resampled to 22050 Hz. With margin 1.0 the two masks sum to 1, "
               "so |H| + |P| = |S| per bin. Energies are sums of squared magnitudes over all bins and frames: "
               "share = sum(|X|^2) / sum(|S|^2). Because the masks are soft, sum(|H|^2) + sum(|P|^2) <= sum(|S|^2); "
               "residual = sum(|S|^2) - sum(|H|^2) - sum(|P|^2) = sum(2*|H|*|P|), the energy where both masks overlap. "
               "The three shares therefore add up to 100%. hpr_db = 10*log10(sum(|H|^2) / sum(|P|^2)). "
               "Bands: low < 250 Hz, mid 250-4000 Hz, high >= 4000 Hz (up to 11025 Hz).")
HPSS_LIMITS = ("HPSS is a signal-processing split, not a source separation: sustained tones and steady noise are counted as "
               "harmonic, sharp attacks and broadband clicks as percussive, and ambiguous content falls into the residual. "
               "Computed at 22050 Hz for speed, so only content up to 11025 Hz is included (content between 11025 Hz and the "
               "analysis Nyquist is left out). Vibrato, pitch slides and very short notes can be counted as percussive. "
               "Tracks shorter than about 1.5 s give the median filters little context.")


def measure_hpss(mono, native_sr, librosa, np):
    """Harmonic/percussive energy split of the mono mix (see HPSS_METHOD). Returns the hpss block."""
    sig = np.asarray(mono, dtype=np.float32)
    if ANALYSIS_SR != HPSS_SR:
        sig = librosa.resample(sig, orig_sr=ANALYSIS_SR, target_sr=HPSS_SR)
    S = np.abs(librosa.stft(sig, n_fft=HPSS_N_FFT, hop_length=HPSS_HOP)).astype(np.float64)
    H, P = librosa.decompose.hpss(S, kernel_size=HPSS_KERNEL)
    H = np.abs(H).astype(np.float64)
    P = np.abs(P).astype(np.float64)
    freqs = librosa.fft_frequencies(sr=HPSS_SR, n_fft=HPSS_N_FFT)
    nyq = min(native_sr, ANALYSIS_SR) / 2.0
    e_s, e_h, e_p = S ** 2, H ** 2, P ** 2

    def shares(mask):
        tot = float(e_s[mask].sum())
        h = float(e_h[mask].sum())
        p = float(e_p[mask].sum())
        if not tot > 0:
            return None
        res = max(tot - h - p, 0.0)
        return (100.0 * h / tot, 100.0 * p / tot, 100.0 * res / tot, tot)

    block = {
        "basis": "derived",
        "method": HPSS_METHOD,
        "limits": HPSS_LIMITS,
        "settings": {"basis": "setting", "sample_rate_hz": HPSS_SR, "n_fft": HPSS_N_FFT, "hop_length": HPSS_HOP,
                     "kernel_size": HPSS_KERNEL, "margin": 1.0, "power": 2.0, "signal": "mono mix"},
    }
    whole = shares(np.ones(S.shape[0], dtype=bool))
    if whole is None:
        why = "undefined: the mono mix has no STFT energy"
        for k, unit in (("harmonic_share_pct", "%"), ("percussive_share_pct", "%"), ("residual_share_pct", "%"), ("hpr_db", "dB")):
            block[k] = m(None, unit, basis="derived", note=why)
        block["bands"] = {"basis": "derived", "value": None, "note": why}
        return block
    h_pct, p_pct, r_pct, tot = whole
    block["harmonic_share_pct"] = m(r(h_pct, 2), "%", "100 * sum(|H|^2) / sum(|S|^2)", basis="derived")
    block["percussive_share_pct"] = m(r(p_pct, 2), "%", "100 * sum(|P|^2) / sum(|S|^2)", basis="derived")
    block["residual_share_pct"] = m(r(r_pct, 2), "%", "100 * (sum(|S|^2) - sum(|H|^2) - sum(|P|^2)) / sum(|S|^2)", basis="derived")
    if p_pct > 0 and h_pct > 0:
        block["hpr_db"] = m(r(10.0 * np.log10(h_pct / p_pct), 2), "dB",
                            "10*log10(sum(|H|^2) / sum(|P|^2)); positive = more harmonic energy", basis="derived")
    else:
        block["hpr_db"] = m(None, "dB", basis="derived",
                            note="undefined: " + ("harmonic" if h_pct <= 0 else "percussive") +
                                 " energy is zero, so the ratio has no finite dB value")
    bands = {}
    for name, lo, hi in HPSS_BANDS:
        mask = (freqs >= lo) & ((freqs < hi) if hi else True)
        b = shares(mask)
        top = hi if hi else float(HPSS_SR / 2)
        entry = {"range_hz": [lo, top]}
        if b is None:
            entry.update({"harmonic_pct": None, "percussive_pct": None, "residual_pct": None, "share_of_total_pct": None,
                          "note": "undefined: no STFT energy in this band"})
        else:
            entry.update({"harmonic_pct": r(b[0], 2), "percussive_pct": r(b[1], 2), "residual_pct": r(b[2], 2),
                          "share_of_total_pct": r(100.0 * b[3] / tot, 2)})
            if nyq <= lo:
                entry["note"] = (f"no real content: band starts at or above the Nyquist limit ({nyq:g} Hz) "
                                 f"of the native {native_sr} Hz file")
            elif nyq < top:
                entry["note"] = (f"partially above Nyquist: only {lo:g}-{nyq:g} Hz of this band can hold real content "
                                 f"(native {native_sr} Hz)")
        bands[name] = entry
    block["bands"] = {"basis": "derived", "unit": "%",
                      "method": ("same split per frequency band; *_pct are shares within the band, "
                                 "share_of_total_pct is the band's share of all STFT energy"),
                      "value": bands}
    if native_sr < ANALYSIS_SR:
        block["note"] = (f"upsampled from native {native_sr} Hz: no real content above the Nyquist limit ({nyq:g} Hz); "
                         "the split only covers frequencies that exist in the file")
    return block


def _cue_time(ms, sep):
    h, rem = divmod(int(ms), 3600000)
    mnt, rem = divmod(rem, 60000)
    sec, msec = divmod(rem, 1000)
    return f"{h:02d}:{mnt:02d}:{sec:02d}{sep}{msec:03d}"


def cue_export(res, kind):
    """Section spans as SRT (kind='srt') or WebVTT (kind='vtt') cues. Labels use only measured section values."""
    secs = res["timeline"]["sections"]
    dur_ms = int(round(float(res["file"]["duration_s"]["value"]) * 1000))
    sep = "," if kind == "srt" else "."
    spans = [[int(round(float(s["start_s"]) * 1000)), int(round(float(s["end_s"]) * 1000)), s] for s in secs]
    # contiguous, monotonic, within [0, duration], each cue at least 1 ms long
    fixed, prev = [], 0
    for i, (a, b, s) in enumerate(spans):
        a = prev
        if i == len(spans) - 1:
            b = dur_ms
        b = min(max(b, a + 1), dur_ms)
        if a >= dur_ms:
            break
        fixed.append((a, b, s))
        prev = b
    if fixed and fixed[-1][1] < dur_ms:
        a, _, s = fixed[-1]
        fixed[-1] = (a, dur_ms, s)
    blocks = []
    for i, (a, b, s) in enumerate(fixed):
        rms = s["rms_dbfs"]["value"]
        rel = s["rms_vs_track_db"]["value"]
        cent = s["spectral_centroid_hz"]["value"]
        label = f"Section {s['index']} [estimate]"
        bits = []
        if rms is not None:
            bits.append(f"RMS {rms:.1f} dBFS" + (f" ({rel:+.1f} dB vs track)" if rel is not None else ""))
        if cent is not None:
            bits.append(f"centroid {cent:.0f} Hz")
        if bits:
            label += " | " + " | ".join(bits)
        timing = f"{_cue_time(a, sep)} --> {_cue_time(b, sep)}"
        blocks.append(f"{i + 1}\n{timing}\n{label}" if kind == "srt" else f"{timing}\n{label}")
    body = "\n\n".join(blocks)
    if kind == "vtt":
        return "WEBVTT\n\n" + body + ("\n" if body else "")
    return body + ("\n" if body else "")


def analyze_file(path):
    """Import dependencies and analyze `path`, returning the report dict.

    Raises AnalyzerError (with a .code attribute: 2 bad path, 3 missing dependency,
    4 decode failure, 5 empty/silent/too-short audio) on failure."""
    check_input_path(path)
    mods = import_deps()
    return analyze(path, mods)


# --------------------------------------------------------------------------- compact agent output (v1.6.1)
_NOTE_KEEP_WORDS = ("mono", "single-channel", "silent", "nyquist", "upsampled", "unavailable", "not available", "undefined", "dual")


def compact_report(report):
    """Return a compact copy of a report for agents: same values and basis labels, without verbose
    'method' and 'limits' strings. 'note' is kept when the value is null/unavailable or the note explains
    a mono, dual-mono or silent case. The input dict is not modified."""
    def walk(node, key=None):
        if isinstance(node, dict):
            out = {}
            null_value = "value" in node and node["value"] is None
            for k, v in node.items():
                if k == "limits" or (k == "method" and node.get("basis") != "estimate"):
                    continue  # estimates keep their method name (it says how the guess was made)
                if k == "note" and isinstance(v, str) and not null_value                         and not any(w in v.lower() for w in _NOTE_KEEP_WORDS)                         and node.get("basis") != "interpretation":
                    continue
                out[k] = walk(v, k)
            return out
        if isinstance(node, list):
            return [walk(v, key) for v in node]
        return node
    c = walk(report)
    if isinstance(c.get("basis_legend"), dict):
        c["basis_legend"] = {k: k for k in c["basis_legend"]}
        c["basis_legend_note"] = "keys only in compact mode; see the full --format json report or README for definitions"
    out = {"agent_compact": True}
    out.update(c)
    return out


def main():
    ap = argparse.ArgumentParser(description="Measured-only audio analyzer (no fabricated output).")
    ap.add_argument("input", nargs="?", help="audio file (wav/mp3/flac/ogg; m4a/aac and others via ffmpeg)")
    ap.add_argument("--input", "-i", dest="input_flag", help="same as positional input (compat with old analyzer)")
    ap.add_argument("--format", choices=["text", "json", "both", "agent", "srt", "vtt"], default="both",
                    help="stdout content (default both: text report, then JSON; agent: compact JSON; "
                         "srt/vtt: section spans as subtitle cues)")
    ap.add_argument("--json-out", help="also write JSON to this file")
    ap.add_argument("--text-out", help="also write text report to this file")
    a = ap.parse_args()
    path = a.input or a.input_flag
    try:
        check_input_path(path)
    except AnalyzerError as e:
        fail(str(e), e.code)
    try:
        mods = import_deps()
        res = analyze(path, mods)
        txt = text_report(res)
        js = json.dumps(res, indent=2)
    except AnalyzerError as e:
        fail(str(e), e.code)
    except Exception as e:
        fail(f"internal error during analysis: {e.__class__.__name__}: {e}", 1)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            fh.write(js + "\n")
    if a.text_out:
        with open(a.text_out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    if a.format in ("text", "both"):
        print(txt)
    if a.format == "both":
        print("\n=== JSON ===")
    if a.format in ("json", "both"):
        print(js)
    if a.format == "agent":
        print(json.dumps(compact_report(res), separators=(",", ":"), allow_nan=False))
    if a.format in ("srt", "vtt"):
        sys.stdout.write(cue_export(res, a.format))


if __name__ == "__main__":
    main()
