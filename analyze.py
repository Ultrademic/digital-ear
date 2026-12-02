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

Usage:
  analyze.py TRACK [--json-out FILE] [--text-out FILE] [--format text|json|both]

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

TOOL_VERSION = "spectral-ear 1.2"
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
        sec = {
            "index": i + 1, "basis": "estimate",
            "method": "span between estimated section boundaries (see section_boundaries)",
            "start_s": r(t0), "end_s": r(t1), "duration_s": r(t1 - t0),
            "rms_dbfs": m(r(db(sec_rms, np), 1), "dBFS", "RMS of mono mix over section"),
            "rms_vs_track_db": m(r(db(sec_rms, np) - rms_mean_db_all, 1), "dB", "section RMS minus whole-track RMS"),
            "spectral_centroid_hz": m(r(cent, 0), "Hz", "mean STFT centroid (frames within 60 dB of track max)"),
            "spectral_rolloff85_hz": m(r(wmean(rolloff, sl), 0), "Hz", "mean 85% rolloff"),
            "band_energy_share": m({k: r(v, 4) for k, v in band_shares(sl).items()}, "fraction of power",
                                   "STFT power summed per DETP band"),
            "onset_count": m(n_on, None, ONSET_METHOD),
            "onset_density_per_s": m(r(n_on / max(t1 - t0, 1e-9), 2), "onsets/s"),
        }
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

    crest = db(peak, np) - db(rms_total, np)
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
        "feel": {
            "rms_dbfs": m(r(rms_mean_db_all, 1), "dBFS", "whole-track RMS, mono mix"),
            "sample_peak_dbfs": m(r(db(peak, np), 1), "dBFS", "max |sample| over all channels (not true-peak)"),
            "crest_factor_db": m(r(crest, 1), "dB", "peak dBFS minus RMS dBFS"),
            "dynamic_range_db": m(r(p95 - p10, 1), "dB", "95th minus 10th percentile of short-term (46 ms) RMS dB, non-silent frames"),
            "clipped_sample_fraction": m(r(float(np.mean(np.abs(y) >= 0.999)), 6), None, "|sample| >= 0.999"),
        },
        "harmony": {"key": key_block},
        "interpretation": {"mood": None, "genre": None, "basis": "interpretation",
                           "note": "Not measured. This tool does not infer mood or genre; any such claim is the reader's interpretation."},
    }
    return result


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
    fe = res["feel"]
    L.append(f"  Feel: RMS {fe['rms_dbfs']['value']} dBFS, sample peak {fe['sample_peak_dbfs']['value']} dBFS, crest "
             f"{fe['crest_factor_db']['value']} dB, dynamic range (P95-P10 short-term RMS) {fe['dynamic_range_db']['value']} dB, "
             f"clipped samples {fe['clipped_sample_fraction']['value']*100:.4f}%")
    k = res["harmony"]["key"]
    if k["value"]:
        L.append(f"  Key [estimate, Krumhansl-Schmuckler]: {k['value']} (r={k['correlation']}; runner-up "
                 f"{k['runner_up']} r={k['runner_up_correlation']}; {k['confidence_note']})")
    else:
        L.append(f"  Key [estimate]: none ({k['confidence_note']})")
    L.append("  Interpretation: none. Mood and genre are not measured by this tool.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Measured-only audio analyzer (no fabricated output).")
    ap.add_argument("input", nargs="?", help="audio file (wav/mp3/flac/ogg; m4a/aac and others via ffmpeg)")
    ap.add_argument("--input", "-i", dest="input_flag", help="same as positional input (compat with old analyzer)")
    ap.add_argument("--format", choices=["text", "json", "both"], default="both",
                    help="stdout content (default both: text report, then JSON)")
    ap.add_argument("--json-out", help="also write JSON to this file")
    ap.add_argument("--text-out", help="also write text report to this file")
    a = ap.parse_args()
    path = a.input or a.input_flag
    if not path:
        fail("no input file given.", 2)
    if not os.path.exists(path):
        fail(f"input file '{path}' does not exist.", 2)
    if not os.path.isfile(path):
        fail(f"input '{path}' is not a regular file.", 2)
    if os.path.getsize(path) == 0:
        fail(f"input file '{path}' is empty (0 bytes).", 5)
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


if __name__ == "__main__":
    main()
