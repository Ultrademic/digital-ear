#!/usr/bin/env python3
"""
Spectral Ear: measured-only loop-seam checker.

Compares the last and first stretch of a decoded file around the wrap
point a looper would use (the final sample followed by the first sample).

Every number is computed from the decoded samples at the file's native
sample rate (no resampling). There is no fallback: if a library is
missing, the file is missing, or the audio cannot be decoded, the
program exits non-zero with an error on stderr and prints nothing
useful as a stand-in measurement.

Basis labels:
  measured        - computed directly from the samples
  setting         - a window length, threshold, or rule chosen by this tool
  interpretation  - a flag or grouping derived from a stated rule, not a
                    listening test and not a mood/genre claim

This tool does not infer mood, genre, or whether a loop is musically
the right place to repeat.

Usage:
  loop_seam.py TRACK [--json-out FILE] [--text-out FILE] [--format text|json|both]
  loop_seam.py --dir DIR [--skip NAME ...] [--json-dir DIR] [--summary-out FILE]

Exit codes: 2 bad input path, 3 missing dependency, 4 decode failure,
            5 empty/silent/too-short audio, 1 unexpected internal error.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analyze import AnalyzerError, db, fail, import_deps, m, r

TOOL_VERSION = "spectral-ear loop-seam 1.0"
N_FFT = 2048
HOP = 512
LEVEL_WINDOW_S = 1.0
SHORT_WINDOW_S = 0.050
SILENCE_DBFS = -60.0
CLICK_PERCENTILE = 99.0
MIN_DURATION_S = 1.0
# Interpretation settings used only in the summary grouping. Not a listening test.
LEVEL_STEP_HIGHLIGHT_DB = 3.0
# A single sample at a zero crossing is below -60 dBFS; that is measured, but
# it is not treated as a looping gap. Grouping only highlights runs at or
# beyond this duration (1 ms ≈ 48 samples at 48 kHz).
NOTABLE_SILENCE_MS = 1.0


def decode_native(path, np, sf):
    """Return (samples[channels, n] float32 at native_sr, native_sr, decoder).

    Same decode path as analyze.py (libsndfile, then ffmpeg), but the
    samples are left at the file's native rate so wrap-jump and
    near-silence durations stay sample-accurate.
    """
    import shutil
    import subprocess
    import tempfile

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
    if not np.all(np.isfinite(y)):
        raise AnalyzerError("decoded audio contains NaN/Inf samples.", 4)
    return y, int(native_sr), decoder


def rms_dbfs(x, np):
    """20 * log10(RMS) of a 1-D or N-D sample array, same floor as analyze.py."""
    return float(db(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), np))


def mean_centroid_hz(mono, sr, np, librosa):
    """Mean spectral centroid (Hz) over STFT frames of a mono slice."""
    S = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP))
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    if cent.size == 0:
        return None
    return float(np.mean(cent))


def near_silence_edges(y, sr, np):
    """Leading/trailing run of samples whose peak across channels is below -60 dBFS."""
    thresh = 10.0 ** (SILENCE_DBFS / 20.0)
    peak = np.max(np.abs(y), axis=0)
    above = np.flatnonzero(peak >= thresh)
    n = y.shape[1]
    if above.size == 0:
        return n, n, True
    leading = int(above[0])
    trailing = int(n - 1 - above[-1])
    return leading, trailing, False


def check_seam(path, mods):
    np, sf, librosa = mods["numpy"], mods["soundfile"], mods["librosa"]
    y, native_sr, decoder = decode_native(path, np, sf)
    sr = native_sr
    channels, n = int(y.shape[0]), int(y.shape[1])
    duration = n / sr
    if duration < MIN_DURATION_S:
        raise AnalyzerError(
            f"audio is {duration:.4f} s long; need at least {MIN_DURATION_S} s "
            f"for a {LEVEL_WINDOW_S} s seam window.", 5)
    peak = float(np.max(np.abs(y)))
    if peak <= 1e-6:
        raise AnalyzerError(
            "audio is digitally silent (peak below -120 dBFS); nothing to measure.", 5)

    n_long = int(round(LEVEL_WINDOW_S * sr))
    n_short = int(round(SHORT_WINDOW_S * sr))
    if n_long > n:
        raise AnalyzerError(
            f"audio is {duration:.4f} s long; need at least {LEVEL_WINDOW_S} s.", 5)
    windows_overlap = (2 * n_long) > n

    mono = np.mean(y, axis=0)
    first_1s = mono[:n_long]
    last_1s = mono[-n_long:]
    first_50 = mono[:n_short]
    last_50 = mono[-n_short:]

    first_1s_rms = rms_dbfs(first_1s, np)
    last_1s_rms = rms_dbfs(last_1s, np)
    diff_1s_db = last_1s_rms - first_1s_rms

    first_cent = mean_centroid_hz(first_1s, sr, np, librosa)
    last_cent = mean_centroid_hz(last_1s, sr, np, librosa)
    diff_cent = (None if first_cent is None or last_cent is None
                 else last_cent - first_cent)

    first_50_rms = rms_dbfs(first_50, np)
    last_50_rms = rms_dbfs(last_50, np)
    diff_50_db = last_50_rms - first_50_rms

    per_ch = []
    any_exceeds = False
    max_jump = 0.0
    max_jump_ch = 0
    for ch in range(channels):
        steps = np.abs(np.diff(y[ch].astype(np.float64)))
        if steps.size == 0:
            raise AnalyzerError("audio has fewer than 2 samples; cannot measure wrap jump.", 5)
        med = float(np.median(steps))
        p99 = float(np.percentile(steps, CLICK_PERCENTILE))
        jump = float(abs(float(y[ch, -1]) - float(y[ch, 0])))
        exceeds = bool(jump > p99)
        any_exceeds = any_exceeds or exceeds
        if jump > max_jump:
            max_jump = jump
            max_jump_ch = ch
        per_ch.append({
            "channel": ch,
            "wrap_jump": m(r(jump, 8), None,
                           "|final sample - first sample| at native rate"),
            "adjacent_step_median": m(r(med, 8), None,
                                      "median of |y[i+1] - y[i]| on this channel, wrap excluded"),
            "adjacent_step_p99": m(r(p99, 8), None,
                                   f"numpy.percentile({CLICK_PERCENTILE:g}) of |y[i+1] - y[i]| "
                                   "on this channel, wrap excluded"),
            "exceeds_p99": m(exceeds, None,
                             "true when wrap_jump > adjacent_step_p99 on this channel",
                             basis="measured"),
        })

    lead_n, trail_n, all_quiet = near_silence_edges(y, sr, np)
    lead_ms = lead_n / sr * 1000.0
    trail_ms = trail_n / sr * 1000.0

    cent_method = (f"mean of librosa.feature.spectral_centroid on |STFT| frames "
                   f"(n_fft={N_FFT}, hop_length={HOP}), mono mix, native rate")
    rms_method_1s = (f"20*log10(RMS) of the mono mix (mean of channels) over "
                     f"{LEVEL_WINDOW_S} s at native rate")
    rms_method_50 = (f"20*log10(RMS) of the mono mix (mean of channels) over "
                     f"{SHORT_WINDOW_S * 1000:g} ms at native rate")

    result = {
        "tool": TOOL_VERSION,
        "file": {
            "name": os.path.basename(path),
            "path": os.path.abspath(path),
            "duration_s": m(r(duration, 4), "s",
                            "decoded sample count / native sample rate"),
            "sample_count": m(n, "samples", "decoded PCM at native rate"),
            "channels": m(channels, None, "decoded channel count"),
            "native_sample_rate_hz": m(sr, "Hz", "sample rate of the decoded file"),
            "decoder": decoder,
        },
        "settings": {
            "level_window_s": m(LEVEL_WINDOW_S, "s", basis="setting"),
            "short_window_s": m(SHORT_WINDOW_S, "s", basis="setting"),
            "silence_threshold_dbfs": m(SILENCE_DBFS, "dBFS",
                                        "per-sample max |x| across channels; "
                                        "a sample is near-silent when 20*log10(|x|) < this",
                                        basis="setting"),
            "click_percentile": m(CLICK_PERCENTILE, None,
                                  "wrap jump is flagged when it exceeds this percentile "
                                  "of that channel's adjacent-sample steps",
                                  basis="setting"),
            "stft_n_fft": m(N_FFT, "samples", basis="setting"),
            "stft_hop_length": m(HOP, "samples", basis="setting"),
            "analysis_sample_rate": m(sr, "Hz",
                                      "native rate; this tool does not resample",
                                      basis="setting"),
            "windows_overlap": m(windows_overlap, None,
                                 "true if the file is shorter than twice the 1.0 s window",
                                 basis="measured"),
        },
        "level_1s": {
            "first_rms_dbfs": m(r(first_1s_rms, 2), "dBFS", rms_method_1s + ", first window"),
            "last_rms_dbfs": m(r(last_1s_rms, 2), "dBFS", rms_method_1s + ", last window"),
            "difference_last_minus_first_db": m(
                r(diff_1s_db, 2), "dB",
                "last 1.0 s RMS dBFS minus first 1.0 s RMS dBFS; "
                "positive means the last 1.0 s is louder"),
        },
        "brightness_1s": {
            "first_centroid_hz": m(r(first_cent, 1), "Hz", cent_method + ", first 1.0 s"),
            "last_centroid_hz": m(r(last_cent, 1), "Hz", cent_method + ", last 1.0 s"),
            "difference_last_minus_first_hz": m(
                r(diff_cent, 1), "Hz",
                "last 1.0 s mean centroid minus first 1.0 s mean centroid; "
                "positive means the last 1.0 s has a higher centroid (brighter by this measure)"),
        },
        "wrap_jump": {
            "per_channel": per_ch,
            "max_wrap_jump": m(r(max_jump, 8), None,
                               f"|final sample - first sample| on channel {max_jump_ch} "
                               "(the channel with the largest jump)"),
            "max_wrap_jump_channel": m(max_jump_ch, None, "0-based channel index"),
            "likely_click": m(
                any_exceeds, None,
                "true if any channel's wrap jump is greater than that channel's "
                f"{CLICK_PERCENTILE:g}th-percentile adjacent-sample step. "
                "This is a stated rule, not a listening test.",
                basis="interpretation"),
        },
        "level_50ms": {
            "first_rms_dbfs": m(r(first_50_rms, 2), "dBFS", rms_method_50 + ", first window"),
            "last_rms_dbfs": m(r(last_50_rms, 2), "dBFS", rms_method_50 + ", last window"),
            "difference_last_minus_first_db": m(
                r(diff_50_db, 2), "dB",
                "last 50 ms RMS dBFS minus first 50 ms RMS dBFS; "
                "positive means the last 50 ms is louder"),
        },
        "near_silence": {
            "threshold_dbfs": m(SILENCE_DBFS, "dBFS",
                                "per-sample max |x| across channels",
                                basis="setting"),
            "leading_samples": m(lead_n, "samples",
                                 "count of samples from the start until a sample with "
                                 f"peak |x| >= {SILENCE_DBFS:g} dBFS, or the whole file"),
            "trailing_samples": m(trail_n, "samples",
                                  "count of samples from the first sample at or above "
                                  f"{SILENCE_DBFS:g} dBFS at the end, to the last sample"),
            "leading_ms": m(r(lead_ms, 3), "ms", "leading_samples / native_sr * 1000"),
            "trailing_ms": m(r(trail_ms, 3), "ms", "trailing_samples / native_sr * 1000"),
            "starts_near_silence": m(bool(lead_n > 0), None,
                                     "true when leading_samples > 0"),
            "ends_near_silence": m(bool(trail_n > 0), None,
                                   "true when trailing_samples > 0"),
            "entire_file_below_threshold": m(all_quiet, None,
                                             f"true when every sample is below {SILENCE_DBFS:g} dBFS"),
            "known_limit": (
                "MP3 encoder padding can add silence at the start and/or end of a file. "
                "That padding is a known limit for gapless looping. Durations here are "
                "measured on the PCM the decoder emitted, which may include that padding."
            ),
        },
        "interpretation": {
            "mood": None,
            "genre": None,
            "likely_click": m(
                any_exceeds, None,
                "same rule as wrap_jump.likely_click: wrap jump > channel p99",
                basis="interpretation"),
            "note": (
                "Not a listening test. Mood and genre are not measured. "
                "A 'likely click' flag only means the wrap jump exceeded the stated "
                f"{CLICK_PERCENTILE:g}th-percentile adjacent-sample step on at least one channel."
            ),
        },
    }
    return result


def fmt_val(d, digits=None):
    if d is None:
        return "n/a"
    if isinstance(d, dict):
        if d.get("value") is None:
            return f"n/a ({d.get('note', 'undefined')})"
        v = d["value"]
        if digits is not None and isinstance(v, float):
            return f"{v:.{digits}f}"
        return v
    return d


def _basis_tag(d):
    b = d.get("basis") if isinstance(d, dict) else None
    if b and b != "measured":
        return f" [{b}]"
    return ""


def text_report(res):
    L = []
    f = res["file"]
    L.append(f"SPECTRAL EAR LOOP-SEAM REPORT: {f['name']}")
    L.append(
        f"{f['duration_s']['value']} s | {f['channels']['value']} ch | "
        f"{f['native_sample_rate_hz']['value']} Hz native | decoder {f['decoder']} | "
        f"{res['tool']}"
    )
    L.append("all values [measured] unless tagged [setting] or [interpretation]")
    L.append("")
    s = res["settings"]
    L.append("SETTINGS")
    L.append(
        f"  windows: {s['level_window_s']['value']} s level/centroid, "
        f"{s['short_window_s']['value'] * 1000:g} ms short RMS "
        f"[setting]; silence threshold {s['silence_threshold_dbfs']['value']} dBFS "
        f"[setting]; click rule: wrap jump > p{s['click_percentile']['value']:g} "
        f"adjacent-sample step on that channel [setting]"
    )
    if s["windows_overlap"]["value"]:
        L.append("  note: 1.0 s first and last windows overlap (file shorter than 2.0 s).")
    L.append("")
    lv = res["level_1s"]
    L.append("LEVEL (1.0 s RMS, mono mix)")
    L.append(
        f"  first {lv['first_rms_dbfs']['value']} dBFS | "
        f"last {lv['last_rms_dbfs']['value']} dBFS | "
        f"last-minus-first {lv['difference_last_minus_first_db']['value']:+} dB"
    )
    br = res["brightness_1s"]
    L.append("BRIGHTNESS (1.0 s mean spectral centroid, mono mix)")
    L.append(
        f"  first {br['first_centroid_hz']['value']} Hz | "
        f"last {br['last_centroid_hz']['value']} Hz | "
        f"last-minus-first {br['difference_last_minus_first_hz']['value']:+} Hz"
    )
    sh = res["level_50ms"]
    L.append("LEVEL (50 ms RMS, mono mix)")
    L.append(
        f"  first {sh['first_rms_dbfs']['value']} dBFS | "
        f"last {sh['last_rms_dbfs']['value']} dBFS | "
        f"last-minus-first {sh['difference_last_minus_first_db']['value']:+} dB"
    )
    L.append("WRAP JUMP (final sample vs first sample, per channel)")
    wj = res["wrap_jump"]
    for ch in wj["per_channel"]:
        L.append(
            f"  ch {ch['channel']}: jump {ch['wrap_jump']['value']} | "
            f"adjacent step median {ch['adjacent_step_median']['value']} / "
            f"p{CLICK_PERCENTILE:g} {ch['adjacent_step_p99']['value']} | "
            f"exceeds p{CLICK_PERCENTILE:g}: {ch['exceeds_p99']['value']}"
        )
    L.append(
        f"  likely click: {wj['likely_click']['value']} "
        f"[interpretation, jump > channel p{CLICK_PERCENTILE:g}]"
    )
    ns = res["near_silence"]
    L.append("NEAR-SILENCE (per-sample peak across channels below -60 dBFS)")
    L.append(
        f"  leading {ns['leading_ms']['value']} ms ({ns['leading_samples']['value']} samples) | "
        f"trailing {ns['trailing_ms']['value']} ms ({ns['trailing_samples']['value']} samples)"
    )
    L.append(f"  starts near silence: {ns['starts_near_silence']['value']} | "
             f"ends near silence: {ns['ends_near_silence']['value']}")
    L.append(f"  known limit: {ns['known_limit']}")
    L.append("")
    L.append("INTERPRETATION")
    L.append("  none for mood or genre. This tool does not infer either.")
    L.append(f"  {res['interpretation']['note']}")
    return "\n".join(L)


def _md_row(name, res):
    lv = res["level_1s"]
    br = res["brightness_1s"]
    sh = res["level_50ms"]
    wj = res["wrap_jump"]
    ns = res["near_silence"]
    f = res["file"]
    click = "yes" if wj["likely_click"]["value"] else "no"
    return (
        f"| {name} "
        f"| {f['duration_s']['value']} "
        f"| {lv['first_rms_dbfs']['value']} / {lv['last_rms_dbfs']['value']} / "
        f"{lv['difference_last_minus_first_db']['value']:+} "
        f"| {br['first_centroid_hz']['value']:.1f} / {br['last_centroid_hz']['value']:.1f} / "
        f"{br['difference_last_minus_first_hz']['value']:+.1f} "
        f"| {sh['first_rms_dbfs']['value']} / {sh['last_rms_dbfs']['value']} / "
        f"{sh['difference_last_minus_first_db']['value']:+} "
        f"| {wj['max_wrap_jump']['value']} "
        f"| {click} "
        f"| {ns['leading_ms']['value']} / {ns['trailing_ms']['value']} |"
    )


def write_summary(results, skipped, out_path, extra_notes=None):
    """Write loop-seams.md from already-computed result dicts.

    results: list of (path, result) for looping tracks
    skipped: list of dicts with name, reason, and optional duration_s
    """
    lines = []
    lines.append("# Elyndor loop-seam measurements")
    lines.append("")
    lines.append(f"Tool: {TOOL_VERSION}. Every value below is [measured] unless tagged [setting] or [interpretation].")
    lines.append("Source files were not modified. Mood and genre are not measured.")
    lines.append("")
    lines.append("## Settings [setting]")
    lines.append("")
    lines.append(f"- Level and brightness windows: first vs last **{LEVEL_WINDOW_S} s** (mono mix).")
    lines.append(f"- Short level window: first vs last **{SHORT_WINDOW_S * 1000:g} ms** (mono mix).")
    lines.append(f"- Near-silence: per-sample peak across channels below **{SILENCE_DBFS:g} dBFS**.")
    lines.append(f"- Likely-click rule [interpretation]: wrap jump **greater than** that channel's **{CLICK_PERCENTILE:g}th-percentile** adjacent-sample step (wrap itself excluded from the typical-step stats).")
    lines.append(f"- Samples are measured at the file's **native sample rate** (this tool does not resample).")
    lines.append(f"- A 50 ms RMS difference of **{LEVEL_STEP_HIGHLIGHT_DB:g} dB** or more is listed as a sudden level step in the grouping below [setting, interpretation]. That cutoff is a stated rule, not a listening test.")
    lines.append(f"- Near-silence shorter than **{NOTABLE_SILENCE_MS:g} ms** is still reported in the tables, but is not grouped as a possible looping gap [setting, interpretation]. A single sample at a zero crossing is below -60 dBFS and would otherwise be counted as leading or trailing silence.")
    lines.append("- Known limit: MP3 encoder padding can add silence at the start and/or end, which breaks gapless looping even when the musical material would wrap cleanly. Leading and trailing near-silence are measured on the PCM the decoder emitted.")
    lines.append("")
    if extra_notes:
        lines.append("## Context (not measured by this tool)")
        lines.append("")
        for note in extra_notes:
            lines.append(f"- {note}")
        lines.append("")

    # Grouping
    click_tracks = []
    level_step_tracks = []
    silence_tracks = []
    clean_tracks = []
    for path, res in results:
        name = res["file"]["name"]
        click = res["wrap_jump"]["likely_click"]["value"]
        d50 = abs(res["level_50ms"]["difference_last_minus_first_db"]["value"])
        lead = res["near_silence"]["leading_ms"]["value"]
        trail = res["near_silence"]["trailing_ms"]["value"]
        has_pad = (lead >= NOTABLE_SILENCE_MS) or (trail >= NOTABLE_SILENCE_MS)
        if click:
            click_tracks.append(name)
        if d50 >= LEVEL_STEP_HIGHLIGHT_DB:
            level_step_tracks.append((name, d50))
        if has_pad:
            silence_tracks.append((name, lead, trail))
        if (not click) and (d50 < LEVEL_STEP_HIGHLIGHT_DB) and (not has_pad):
            clean_tracks.append(name)

    lines.append("## Grouping [interpretation]")
    lines.append("")
    lines.append("This grouping is a stated rule applied to the measurements, not a listening test.")
    lines.append("")
    if clean_tracks:
        lines.append(
            "- **Look clean on these measurements** (no click flag, |50 ms RMS difference| "
            f"< {LEVEL_STEP_HIGHLIGHT_DB:g} dB, and 0 ms leading and trailing near-silence): "
            + ", ".join(f"`{n}`" for n in clean_tracks)
        )
    else:
        lines.append("- **Look clean on these measurements**: none.")
    if click_tracks:
        lines.append(
            "- **Likely click at the wrap** (wrap jump > channel p99): "
            + ", ".join(f"`{n}`" for n in click_tracks)
        )
    else:
        lines.append("- **Likely click at the wrap**: none.")
    if level_step_tracks:
        bits = ", ".join(f"`{n}` (|50 ms RMS diff| {d} dB)" for n, d in level_step_tracks)
        lines.append(f"- **Sudden 50 ms level step** (|diff| >= {LEVEL_STEP_HIGHLIGHT_DB:g} dB): {bits}")
    else:
        lines.append(f"- **Sudden 50 ms level step** (|diff| >= {LEVEL_STEP_HIGHLIGHT_DB:g} dB): none.")
    if silence_tracks:
        bits = ", ".join(
            f"`{n}` (lead {lead} ms, trail {trail} ms)" for n, lead, trail in silence_tracks
        )
        lines.append(
            f"- **Notable near-silence at start and/or end** (leading or trailing >= {NOTABLE_SILENCE_MS:g} ms; possible gap or MP3 padding at the wrap): "
            + bits
        )
    else:
        lines.append(f"- **Notable near-silence at start and/or end** (>= {NOTABLE_SILENCE_MS:g} ms): none.")
    lines.append("")

    lines.append("## Overview table (looping tracks)")
    lines.append("")
    lines.append(
        "| Track | Duration s | 1 s RMS first / last / diff dB | "
        "1 s centroid first / last / diff Hz | 50 ms RMS first / last / diff dB | "
        "Max wrap jump | Likely click [interpretation] | Lead / trail silence ms |"
    )
    lines.append("|---|---:|---|---|---|---:|---|---|")
    for path, res in results:
        lines.append(_md_row(res["file"]["name"], res))
    lines.append("")
    lines.append("Difference columns are last minus first. Positive level means the end is louder; positive centroid means the end has a higher brightness centroid.")
    lines.append("")

    if skipped:
        lines.append("## Skipped (no seam check)")
        lines.append("")
        lines.append("| File | Reason | Duration s (if known) |")
        lines.append("|---|---|---:|")
        for item in skipped:
            dur = item.get("duration_s")
            dur_s = "" if dur is None else str(dur)
            lines.append(f"| `{item['name']}` | {item['reason']} | {dur_s} |")
        lines.append("")

    for path, res in results:
        name = res["file"]["name"]
        f = res["file"]
        lv = res["level_1s"]
        br = res["brightness_1s"]
        sh = res["level_50ms"]
        wj = res["wrap_jump"]
        ns = res["near_silence"]
        lines.append(f"## `{name}`")
        lines.append("")
        lines.append(
            f"{f['duration_s']['value']} s [measured] | {f['channels']['value']} ch | "
            f"{f['native_sample_rate_hz']['value']} Hz native | decoder {f['decoder']} | "
            f"{f['sample_count']['value']} samples"
        )
        lines.append("")
        lines.append("| Measurement | First | Last | Difference (last − first) | Basis |")
        lines.append("|---|---:|---:|---:|---|")
        lines.append(
            f"| RMS, 1.0 s window (dBFS) | {lv['first_rms_dbfs']['value']} | "
            f"{lv['last_rms_dbfs']['value']} | {lv['difference_last_minus_first_db']['value']:+} | measured |"
        )
        lines.append(
            f"| Spectral centroid, 1.0 s (Hz) | {br['first_centroid_hz']['value']} | "
            f"{br['last_centroid_hz']['value']} | {br['difference_last_minus_first_hz']['value']:+} | measured |"
        )
        lines.append(
            f"| RMS, 50 ms window (dBFS) | {sh['first_rms_dbfs']['value']} | "
            f"{sh['last_rms_dbfs']['value']} | {sh['difference_last_minus_first_db']['value']:+} | measured |"
        )
        lines.append("")
        lines.append("| Channel | Wrap jump | Adjacent-step median | Adjacent-step p99 | Exceeds p99 |")
        lines.append("|---:|---:|---:|---:|---|")
        for ch in wj["per_channel"]:
            lines.append(
                f"| {ch['channel']} | {ch['wrap_jump']['value']} | "
                f"{ch['adjacent_step_median']['value']} | {ch['adjacent_step_p99']['value']} | "
                f"{ch['exceeds_p99']['value']} |"
            )
        lines.append("")
        lines.append(
            f"Likely click [interpretation]: **{wj['likely_click']['value']}** "
            f"(rule: any channel wrap jump > that channel's p{CLICK_PERCENTILE:g}). "
            f"Max wrap jump [measured]: {wj['max_wrap_jump']['value']} on channel "
            f"{wj['max_wrap_jump_channel']['value']}."
        )
        lines.append("")
        lines.append(
            f"Near-silence below {ns['threshold_dbfs']['value']} dBFS [measured]: "
            f"leading **{ns['leading_ms']['value']} ms** ({ns['leading_samples']['value']} samples), "
            f"trailing **{ns['trailing_ms']['value']} ms** ({ns['trailing_samples']['value']} samples). "
            f"Starts near silence: {ns['starts_near_silence']['value']}; "
            f"ends near silence: {ns['ends_near_silence']['value']}."
        )
        lines.append("")

    lines.append("## What this does not measure")
    lines.append("")
    lines.append("- Musical fit of the loop (chord, phrase, or downbeat alignment).")
    lines.append("- Mood or genre.")
    lines.append("- True-peak or LUFS loudness; levels are sample RMS in dBFS.")
    lines.append("- Encoder delay separately from other near-silence; only the decoded PCM is measured.")
    lines.append("- Audibility as heard by a listener; flags follow the stated rules only.")
    lines.append("")
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


def main():
    ap = argparse.ArgumentParser(
        description="Measured-only loop-seam checker (no fabricated output).")
    ap.add_argument("input", nargs="?", help="audio file (wav/mp3/flac/ogg; others via ffmpeg)")
    ap.add_argument("--dir", dest="dir_path",
                    help="analyze every file in this directory (non-recursive)")
    ap.add_argument("--skip", action="append", default=[],
                    help="basename to skip in --dir mode (repeatable)")
    ap.add_argument("--format", choices=["text", "json", "both"], default="both",
                    help="stdout content for a single file (default both)")
    ap.add_argument("--json-out", help="write JSON for a single file")
    ap.add_argument("--text-out", help="write text report for a single file")
    ap.add_argument("--json-dir", help="in --dir mode, write <stem>.seam.json for each track here")
    ap.add_argument("--summary-out", help="in --dir mode, write a markdown summary table here")
    a = ap.parse_args()

    if a.dir_path:
        if not os.path.isdir(a.dir_path):
            fail(f"input directory '{a.dir_path}' does not exist or is not a directory.", 2)
        skip = set(a.skip)
        names = sorted(
            n for n in os.listdir(a.dir_path)
            if os.path.isfile(os.path.join(a.dir_path, n))
            and not n.startswith(".")
            and n.lower() != "readme.md"
            and n.lower() != "readme.txt"
        )
        try:
            mods = import_deps()
        except AnalyzerError as e:
            fail(str(e), e.code)
        results = []
        errors = []
        skipped = []
        for name in names:
            path = os.path.join(a.dir_path, name)
            if name in skip:
                skipped.append({"name": name, "reason": "skipped by --skip", "duration_s": None})
                continue
            try:
                res = check_seam(path, mods)
            except AnalyzerError as e:
                errors.append({"name": name, "error": str(e), "code": e.code})
                print(f"ERROR: {name}: {e}", file=sys.stderr)
                continue
            except Exception as e:
                errors.append({"name": name, "error": f"{e.__class__.__name__}: {e}", "code": 1})
                print(f"ERROR: {name}: {e.__class__.__name__}: {e}", file=sys.stderr)
                continue
            results.append((path, res))
            print(text_report(res))
            print("")
            if a.json_dir:
                os.makedirs(a.json_dir, exist_ok=True)
                stem = os.path.splitext(name)[0]
                outp = os.path.join(a.json_dir, stem + ".seam.json")
                with open(outp, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, indent=2) + "\n")
        if a.summary_out:
            write_summary(results, skipped, a.summary_out)
            print(f"Wrote summary: {a.summary_out}")
        if errors and not results:
            sys.exit(errors[0]["code"])
        if errors:
            print(f"{len(errors)} file(s) failed.", file=sys.stderr)
            sys.exit(1)
        return

    path = a.input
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
        res = check_seam(path, mods)
        txt = text_report(res)
        js = json.dumps(res, indent=2)
    except AnalyzerError as e:
        fail(str(e), e.code)
    except Exception as e:
        fail(f"internal error during loop-seam check: {e.__class__.__name__}: {e}", 1)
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
