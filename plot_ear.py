#!/usr/bin/env python3
"""
Spectral Ear plots (optional, v1.6; spectrogram v1.7.0): PNG charts of measured data only.

Usage:
  plot_ear.py TARGET [--out-dir DIR] [--compare REF]

TARGET and REF are each either an audio file or a Spectral Ear JSON report saved by analyze.py
(v1.4 or newer; gaps need 1.4+, loudness needs 1.5+, peaks need 1.6+; missing parts are skipped
and noted on the chart).

Writes into DIR (default: current directory):
  spectrum.png   1/3-octave long-term-average level curve, with detected gaps (cool highlight) and
                 peaks/resonances (warm highlight) marked. With --compare REF, both curves are drawn
                 loudness-matched (each shifted by its own integrated loudness, or RMS if loudness is
                 missing) and a lower panel shows the loudness-matched delta (target - reference).
  dynamics.png   waveform envelope (min/max per pixel column) with estimated section boundaries, only
                 when TARGET is an audio file (a JSON report has no samples, so the envelope is skipped
                 and the measured energy curve is drawn instead), plus a readout of RMS, sample peak,
                 true peak and integrated LUFS.

  spectrogram.png  (v1.7.0) log-frequency spectrogram of the mono mix, computed from the audio samples at the
                 file's native sample rate (STFT, dB relative to the loudest bin, 90 dB range), with estimated
                 section boundaries. When the native sample rate is below 44.1 kHz, a dashed line marks the
                 native Nyquist limit and the area above it is shaded: nothing above that line is real content.
                 Needs the audio file; with a JSON report only, it is skipped with a message on stderr.

Needs matplotlib (not part of the core requirements): pip install -r requirements-plot.txt
Exit codes: 0 ok, 1 unexpected internal error, 2 bad input path or argument, 3 matplotlib missing,
            4 decode failure / unreadable report, 5 empty, silent or too-short audio,
            6 analysis failed otherwise.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_VERSION = "spectral-ear-plot 1.7.0"

BG = "#12141a"
PANEL = "#181b23"
FG = "#e6e8ee"
GRID = "#2c3140"
CURVE = "#9fd3ff"
REF_CURVE = "#c8b6ff"
GAP = "#3fa7d6"
PEAK = "#f2a541"
BOUND = "#e06c9f"
DELTA = "#8fd19e"
MUTED = "#c3c8d4"   # secondary labels/footers: light enough for high contrast on BG/PANEL


class PlotError(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def fail(msg, code):
    print(f"ERROR: {msg}", file=sys.stderr)
    print("No plots were produced.", file=sys.stderr)
    sys.exit(code)


def load(path, label):
    """Return (report, audio_path_or_None)."""
    if not os.path.exists(path):
        raise PlotError(f"{label} '{path}' does not exist.", 2)
    if not os.path.isfile(path):
        raise PlotError(f"{label} '{path}' is not a regular file.", 2)
    if os.path.getsize(path) == 0:
        raise PlotError(f"{label} '{path}' is empty (0 bytes).", 5)
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if path.lower().endswith(".json") or head.lstrip()[:1] == b"{" or b"=== JSON ===" in head:
        with open(path, "r", encoding="utf-8") as fh:
            txt = fh.read()
        if "=== JSON ===" in txt:
            txt = txt.split("=== JSON ===", 1)[1]
        try:
            rep = json.loads(txt)
        except Exception as e:
            raise PlotError(f"{label} '{path}' is not valid JSON ({e}).", 4)
        if not isinstance(rep, dict) or rep.get("schema") != "spectral_ear_measured_v1":
            raise PlotError(f"{label} '{path}' is not a Spectral Ear report (schema spectral_ear_measured_v1 missing).", 4)
        return rep, None
    proc = subprocess.run([sys.executable, os.path.join(HERE, "analyze.py"), path, "--format", "json"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        detail = detail[0] if detail else f"exit {proc.returncode}"
        code = proc.returncode if proc.returncode in (2, 3, 4, 5) else 6
        raise PlotError(f"could not analyze {label} '{path}': {detail}", code)
    return json.loads(proc.stdout), path


def g(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    if isinstance(d, dict) and "value" in d:
        d = d["value"]
    return d if isinstance(d, (int, float)) and not isinstance(d, bool) else None


def name_of(rep, path):
    return (rep.get("file") or {}).get("name") or os.path.basename(path)


def style(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.grid(True, which="both", color=GRID, linewidth=0.6)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def spectrum_data(rep):
    t3 = (rep.get("spectrum") or {}).get("third_octave") or {}
    c, l = t3.get("centers_hz"), t3.get("level_db")
    if not c or not l:
        return None, None
    return list(c), list(l)


def mark_regions(ax, items, key, color, label, fmt):
    first = True
    for it in items or []:
        lo, hi = it.get("low_hz"), it.get("high_hz")
        if lo is None or hi is None:
            continue
        ax.axvspan(lo, hi, color=color, alpha=0.28, lw=0, label=label if first else None, zorder=0)
        first = False
        yv = it.get("level_db")
        if yv is not None:
            ax.annotate(fmt.format(it.get(key)), (it.get("center_hz"), yv), color=color, fontsize=7,
                        ha="center", va="bottom" if key == "height_db" else "top",
                        xytext=(0, 6 if key == "height_db" else -8), textcoords="offset points")


def plot_spectrum(plt, rep, tpath, ref, rpath, out):
    c, l = spectrum_data(rep)
    if c is None:
        raise PlotError("target report has no 1/3-octave spectrum (needs Spectral Ear 1.4 or newer).", 4)
    notes = []
    if ref is None:
        fig, ax = plt.subplots(figsize=(11, 5.6), dpi=120)
        axes = [ax]
    else:
        fig, (ax, axd) = plt.subplots(2, 1, figsize=(11, 7.6), dpi=120, sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.3]})
        axes = [ax, axd]
    fig.patch.set_facecolor(BG)
    for a in axes:
        style(a)

    gaps = ((rep.get("spectrum") or {}).get("gaps") or {}).get("value")
    peaks_blk = (rep.get("spectrum") or {}).get("peaks")
    peaks = (peaks_blk or {}).get("value")
    if ref is None:
        mark_regions(ax, gaps, "depth_db", GAP, "gap (>= 6 dB below neighbours) [estimate]", "-{:.1f} dB")
        mark_regions(ax, peaks, "height_db", PEAK, "peak / resonance (>= 6 dB above neighbours) [estimate]", "+{:.1f} dB")
        if peaks_blk is None:
            notes.append("peaks: not in this report (needs Spectral Ear 1.6)")
        if gaps is None:
            notes.append("gaps: not in this report (needs Spectral Ear 1.4)")
        ax.plot(c, l, color=CURVE, lw=1.8, marker="o", ms=3, label="1/3-octave level [measured]")
        ax.set_title(f"1/3-octave spectrum: {name_of(rep, tpath)}", loc="left", fontsize=11, color=FG)
    else:
        rc, rl = spectrum_data(ref)
        if rc is None:
            raise PlotError("reference report has no 1/3-octave spectrum (needs Spectral Ear 1.4 or newer).", 4)
        lt, lr = g(rep, "loudness", "integrated_lufs"), g(ref, "loudness", "integrated_lufs")
        basis = "integrated loudness"
        if lt is None or lr is None:
            lt, lr, basis = g(rep, "feel", "rms_dbfs"), g(ref, "feel", "rms_dbfs"), "RMS"
        if lt is None or lr is None:
            lt, lr, basis = 0.0, 0.0, "none (levels unavailable)"
        tl = [v - lt for v in l]
        rmap = {round(float(a), 1): b for a, b in zip(rc, rl)}
        xs = [a for a in c if round(float(a), 1) in rmap]
        rl_m = [rmap[round(float(a), 1)] - lr for a in xs]
        tl_m = [v - lt for a, v in zip(c, l) if round(float(a), 1) in rmap]
        ax.plot(c, tl, color=CURVE, lw=1.8, marker="o", ms=3, label=f"target: {name_of(rep, tpath)}")
        ax.plot(xs, rl_m, color=REF_CURVE, lw=1.6, marker="s", ms=3, ls="--", label=f"reference: {name_of(ref, rpath)}")
        ax.set_title(f"1/3-octave spectrum, loudness-matched by {basis}: target vs reference", loc="left", fontsize=11, color=FG)
        d = [a - b for a, b in zip(tl_m, rl_m)]
        axd.axhline(0, color=FG, lw=0.7, alpha=0.6)
        # x axis is shared with the log-scaled spectrum above, so bars sit on the band centres
        axd.bar(xs, d, width=[x * (2 ** (1 / 6) - 2 ** (-1 / 6)) * 0.8 for x in xs],
                color=[DELTA if v >= 0 else GAP for v in d])
        axd.set_ylabel("delta (dB)")
        axd.set_xlabel("1/3-octave centre (Hz)")
        axd.set_title("loudness-matched delta = target - reference [derived]", loc="left", fontsize=9, color=FG)
        notes.append("gap/peak markers are omitted in compare mode")
    ax.set_xscale("log")
    ax.set_ylabel("level (dB, same scale as RMS dBFS)" if ref is None else "level minus overall level (dB)")
    if ref is None:
        ax.set_xlabel("1/3-octave centre (Hz)")
    ticks = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(min(c) / 1.15, max(c) * 1.15)
    leg = ax.legend(loc="lower left", fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=FG)
    leg.get_frame().set_alpha(0.9)
    foot = f"{TOOL_VERSION} | target tool: {rep.get('tool')}" + (f" | reference tool: {ref.get('tool')}" if ref else "")
    if notes:
        foot += " | " + "; ".join(notes)
    fig.text(0.01, 0.01, foot, color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def plot_dynamics(plt, np, rep, tpath, audio, out):
    fig = plt.figure(figsize=(11, 6.2), dpi=120)
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.35])
    ax, axr = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    style(ax)
    axr.set_facecolor(PANEL)
    axr.axis("off")
    dur = g(rep, "file", "duration_s") or 0.0
    secs = ((rep.get("timeline") or {}).get("sections")) or []
    note = None
    if audio:
        import soundfile as sf
        try:
            data, sr = sf.read(audio, dtype="float32", always_2d=True)
        except Exception:
            import tempfile
            import shutil
            ff = shutil.which("ffmpeg")
            if not ff:
                raise PlotError("could not decode audio for the waveform (ffmpeg not installed).", 4)
            with tempfile.TemporaryDirectory() as td:
                tmp = os.path.join(td, "d.wav")
                p = subprocess.run([ff, "-nostdin", "-v", "error", "-y", "-i", audio, "-vn", "-c:a", "pcm_f32le", tmp],
                                   capture_output=True, text=True)
                if p.returncode != 0:
                    raise PlotError("could not decode audio for the waveform.", 4)
                data, sr = sf.read(tmp, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        n = len(mono)
        cols = 1400
        step = max(1, n // cols)
        k = n // step
        blocks = mono[:k * step].reshape(k, step) if k else mono.reshape(1, -1)
        t = (np.arange(len(blocks)) + 0.5) * step / sr
        ax.fill_between(t, blocks.min(axis=1), blocks.max(axis=1), color=CURVE, lw=0, alpha=0.9)
        ax.set_ylabel("sample value (mono mix)")
        ax.set_ylim(-1.05, 1.05)
        title = "Waveform envelope (min/max per column)"
    else:
        curve = ((rep.get("timeline") or {}).get("curve")) or []
        if curve:
            xs = [(c["start_s"] + c["end_s"]) / 2 for c in curve]
            ax.step([c["start_s"] for c in curve] + [curve[-1]["end_s"]],
                    [c["rms_dbfs"] for c in curve] + [curve[-1]["rms_dbfs"]], where="post", color=CURVE, lw=1.6)
        ax.set_ylabel("RMS (dBFS)")
        title = "Energy curve (RMS per window)"
        note = "waveform skipped: input is a JSON report (no audio samples)"
    for i, s in enumerate(secs):
        if i > 0:
            ax.axvline(s["start_s"], color=BOUND, lw=1.0, ls="--", label="section boundary [estimate]" if i == 1 else None)
        ax.text((s["start_s"] + s["end_s"]) / 2, 0.97, f"#{s['index']}", transform=ax.get_xaxis_transform(),
                color=BOUND, ha="center", va="top", fontsize=8)
    if dur:
        ax.set_xlim(0, dur)
    ax.set_xlabel("time (s)")
    ax.set_title(f"{title}: {name_of(rep, tpath)}", loc="left", fontsize=11, color=FG)
    if len(secs) > 1:
        leg = ax.legend(loc="lower left", fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=FG)

    def fv(x, unit, d=1):
        return "n/a" if x is None else f"{x:.{d}f} {unit}"
    rows = [
        ("RMS [measured]", fv(g(rep, "feel", "rms_dbfs"), "dBFS")),
        ("Sample peak [measured]", fv(g(rep, "feel", "sample_peak_dbfs"), "dBFS")),
        ("True peak [measured]", fv(g(rep, "loudness", "true_peak_dbtp"), "dBTP")),
        ("Integrated loudness [measured]", fv(g(rep, "loudness", "integrated_lufs"), "LUFS")),
        ("Crest factor [measured]", fv(g(rep, "feel", "crest_factor_db"), "dB")),
        ("Headroom below 0 dBTP [derived]", fv(g(rep, "integrity", "headroom_db"), "dB")),
    ]
    for i, (lab, val) in enumerate(rows):
        x = 0.02 + (i % 3) * 0.34
        y = 0.80 - (i // 3) * 0.56
        axr.text(x, y, lab, color=MUTED, fontsize=8, transform=axr.transAxes, va="center")
        axr.text(x, y - 0.24, val, color=FG, fontsize=12, transform=axr.transAxes, va="center")
    foot = f"{TOOL_VERSION} | tool: {rep.get('tool')} | sections: {len(secs)} (boundaries are estimates)"
    if note:
        foot += " | " + note
    if g(rep, "loudness", "integrated_lufs") is None:
        foot += " | loudness/true peak not in this report (needs Spectral Ear 1.5)"
    fig.text(0.01, 0.01, foot, color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def decode_native(audio):
    """Return (mono float32 at the file's native sample rate, native_sr)."""
    import soundfile as sf
    try:
        data, sr = sf.read(audio, dtype="float32", always_2d=True)
    except Exception:
        import tempfile
        import shutil
        ff = shutil.which("ffmpeg")
        if not ff:
            raise PlotError("could not decode audio for the spectrogram (ffmpeg not installed).", 4)
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, "d.wav")
            p = subprocess.run([ff, "-nostdin", "-v", "error", "-y", "-i", audio, "-vn", "-c:a", "pcm_f32le", tmp],
                               capture_output=True, text=True)
            if p.returncode != 0:
                raise PlotError("could not decode audio for the spectrogram.", 4)
            data, sr = sf.read(tmp, dtype="float32", always_2d=True)
    return data.mean(axis=1), int(sr)


def plot_spectrogram(plt, np, rep, tpath, audio, out):
    """Log-frequency spectrogram of the mono mix, drawn from the native-rate samples (v1.7.0)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    mono, sr = decode_native(audio)
    n_fft = 4096 if sr >= 32000 else 2048
    hop = max(1, len(mono) // 1600)
    hop = max(hop, n_fft // 8)
    win = np.hanning(n_fft + 1)[:-1]
    nfr = 1 + max(0, (len(mono) - n_fft) // hop) if len(mono) >= n_fft else 1
    cols = []
    for i in range(nfr):
        seg = mono[i * hop:i * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        cols.append(np.abs(np.fft.rfft(seg * win)) ** 2)
    P = np.array(cols).T  # [freq, frame]
    ref = float(P.max()) if P.size else 0.0
    D = 10.0 * np.log10(np.maximum(P, 1e-20) / max(ref, 1e-20))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    dur = len(mono) / sr
    times = (np.arange(P.shape[1]) * hop + n_fft / 2.0) / sr
    nyq = sr / 2.0
    top_limit = 22050.0
    ymax = min(nyq, top_limit) if sr >= 44100 else top_limit
    ymin = 30.0

    cmap = LinearSegmentedColormap.from_list("spectral_ear_dark", [
        "#0b0d12", "#1d2b53", "#2f6f9f", "#5fb3c9", "#f2c14e", "#fff4d6"])
    fig = plt.figure(figsize=(11, 6.2), dpi=120)
    fig.patch.set_facecolor(BG)
    ax = fig.add_subplot(1, 1, 1)
    style(ax)
    ax.grid(False)
    mesh = ax.pcolormesh(times, freqs[1:], D[1:], shading="nearest", cmap=cmap, vmin=-90, vmax=0, rasterized=True)
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    ticks = [t for t in (30, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000) if ymin <= t <= ymax]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_xlim(0, dur)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz, log scale)")
    secs = ((rep.get("timeline") or {}).get("sections")) or []
    for i, s in enumerate(secs):
        if i > 0:
            ax.axvline(s["start_s"], color=BOUND, lw=1.0, ls="--", label="section boundary [estimate]" if i == 1 else None)
    upsampled = sr < 44100
    if nyq < ymax:
        ax.axhline(nyq, color="#ff7b72", lw=1.3, ls="--", label=f"native Nyquist {nyq:g} Hz")
        ax.axhspan(nyq, ymax, color=BG, alpha=0.55, lw=0)
        ax.text(dur * 0.995, nyq * 1.06, f"above native Nyquist ({nyq:g} Hz): no real content (native {sr} Hz)",
                color="#ffb4ae", ha="right", va="bottom", fontsize=8)
    if len(secs) > 1 or nyq < ymax:
        ax.legend(loc="lower left", fontsize=8, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, framealpha=0.85)
    cb = fig.colorbar(mesh, ax=ax, pad=0.012)
    cb.set_label("level (dB relative to the loudest bin)", color=FG, fontsize=8)
    cb.ax.tick_params(colors=FG, labelsize=8)
    cb.outline.set_edgecolor(GRID)
    ax.set_title(f"Log-frequency spectrogram (mono mix, native {sr} Hz): {name_of(rep, tpath)}", loc="left", fontsize=11, color=FG)
    foot = (f"{TOOL_VERSION} | tool: {rep.get('tool')} | STFT Hann n_fft {n_fft}, hop {hop} | "
            f"sections: {len(secs)} (boundaries are estimates)")
    if upsampled:
        foot += f" | native rate below 44.1 kHz: dashed line marks the native Nyquist limit"
    fig.text(0.01, 0.01, foot, color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="PNG charts of a Spectral Ear analysis (measured data only).")
    ap.add_argument("target", help="audio file or Spectral Ear JSON report")
    ap.add_argument("--out-dir", default=".", help="directory for spectrum.png, dynamics.png and spectrogram.png (default: current)")
    ap.add_argument("--compare", metavar="REF", help="reference audio file or JSON report to overlay on spectrum.png")
    a = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        matplotlib.rcParams.update({
            "text.color": FG,
            "axes.labelcolor": FG,
            "axes.titlecolor": FG,
            "axes.edgecolor": GRID,
            "xtick.color": FG,
            "ytick.color": FG,
            "xtick.labelcolor": FG,
            "ytick.labelcolor": FG,
            "legend.labelcolor": FG,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.facecolor": PANEL,
        })
    except ImportError:
        fail("matplotlib is not installed. Plots are optional; install with: pip install -r requirements-plot.txt", 3)
    try:
        rep, audio = load(a.target, "target")
        ref, rpath = (None, None)
        if a.compare:
            ref, rpath = load(a.compare, "reference")
        os.makedirs(a.out_dir, exist_ok=True)
        s_out = os.path.join(a.out_dir, "spectrum.png")
        d_out = os.path.join(a.out_dir, "dynamics.png")
        plot_spectrum(plt, rep, a.target, ref, a.compare, s_out)
        plot_dynamics(plt, np, rep, a.target, audio, d_out)
        g_out = os.path.join(a.out_dir, "spectrogram.png")
        if audio:
            plot_spectrogram(plt, np, rep, a.target, audio, g_out)
    except PlotError as e:
        fail(str(e), e.code)
    except Exception as e:
        fail(f"internal error while plotting: {e.__class__.__name__}: {e}", 1)
    print(f"wrote {s_out}")
    print(f"wrote {d_out}")
    if audio:
        print(f"wrote {g_out}")
    else:
        print("skipped spectrogram.png: the target is a JSON report, which has no audio samples; "
              "pass the audio file to draw the spectrogram", file=sys.stderr)


if __name__ == "__main__":
    main()
