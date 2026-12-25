#!/usr/bin/env python3
"""Spectral Ear v1.7.0 checks: harmonic/percussive split (hpss), --format srt / --format vtt section cues,
compare.py hpss deltas, and plot_ear.py spectrogram.png.
All signals are synthetic and written to a temporary directory (nothing is downloaded).
Run: python3 tests/test_v17.py
"""
import json, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
SR = 44100
tmp = tempfile.mkdtemp(prefix="spectral-ear-v17-")
ok = True


def check(label, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + label + ("  " + str(extra) if extra else ""))
    ok = ok and bool(cond)


def strict(text):
    def bad(c):
        raise ValueError("non-finite constant " + c)
    return json.loads(text, parse_constant=bad)


def cli(path, fmt, script="analyze.py"):
    return subprocess.run([PY, os.path.join(ROOT, script), path, "--format", fmt], capture_output=True, text=True)


def write(name, x, sr=SR):
    p = os.path.join(tmp, name)
    sf.write(p, np.asarray(x, dtype=np.float32), sr, subtype="FLOAT")
    return p


def basis_problems(node, has_basis=False, path="$", bad=None):
    """Same rule as the public check_basis.py: every numeric/null leaf sits under a dict with 'basis'."""
    bad = [] if bad is None else bad
    valid = {"measured", "estimate", "derived", "interpretation", "setting", "not produced"}
    if isinstance(node, dict):
        hb = has_basis
        if "basis" in node:
            if node["basis"] not in valid:
                bad.append(path + ".basis invalid")
            hb = True
            if node["basis"] == "estimate" and "method" not in node and not has_basis:
                bad.append(path + ": estimate without method")
        for k, v in node.items():
            if k != "basis_legend":
                basis_problems(v, hb, path + "." + k, bad)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            basis_problems(v, has_basis, path + "[%d]" % i, bad)
    elif (isinstance(node, (int, float)) and not isinstance(node, bool)) or node is None:
        if not has_basis:
            bad.append(path)
    return bad


rng = np.random.default_rng(170)
DUR = 8.0
n = int(SR * DUR)
t = np.arange(n) / SR
sine = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
bursts = np.zeros(n)
for i in np.arange(0, n, SR // 4):
    L = min(int(0.03 * SR), n - i)
    bursts[i:i + L] += rng.standard_normal(L) * 0.6 * np.exp(-np.arange(L) / (0.008 * SR))
mixed = sine + bursts
noise = rng.standard_normal(n) * 0.2


def stereo(x):
    return np.stack([x, x * 0.9], 1)


try:
    files = {k: write(k + ".wav", stereo(v)) for k, v in (("sine", sine), ("bursts", bursts), ("mixed", mixed), ("noise", noise))}
    reps = {}
    for k, p in files.items():
        out = cli(p, "json")
        check(f"{k}: --format json exits 0", out.returncode == 0, out.stderr[-200:])
        reps[k] = strict(out.stdout)
    check("tool is spectral-ear 1.7.0", reps["sine"].get("tool") == "spectral-ear 1.7.0", reps["sine"].get("tool"))

    def hp(k):
        return reps[k]["hpss"]

    def v(k, f):
        return hp(k)[f]["value"]

    check("hpss block has basis derived and documents its method", hp("sine").get("basis") == "derived" and "hpss" in hp("sine").get("method", "").lower())
    check("pure tones: harmonic share >= 95%", v("sine", "harmonic_share_pct") >= 95.0, v("sine", "harmonic_share_pct"))
    check("pure tones: hpr_db is large and positive", v("sine", "hpr_db") > 15.0, v("sine", "hpr_db"))
    check("noise bursts: percussive share >= 90%", v("bursts", "percussive_share_pct") >= 90.0, v("bursts", "percussive_share_pct"))
    check("noise bursts: hpr_db negative", v("bursts", "hpr_db") < 0, v("bursts", "hpr_db"))
    check("mixed: both harmonic and percussive shares are present", v("mixed", "harmonic_share_pct") > 20 and v("mixed", "percussive_share_pct") > 3,
          (v("mixed", "harmonic_share_pct"), v("mixed", "percussive_share_pct")))
    check("white noise: residual share is substantial (soft-mask overlap)", v("noise", "residual_share_pct") > 20, v("noise", "residual_share_pct"))
    for k in files:
        s = v(k, "harmonic_share_pct") + v(k, "percussive_share_pct") + v(k, "residual_share_pct")
        check(f"{k}: harmonic + percussive + residual shares sum to 100%", abs(s - 100.0) <= 0.05, s)
        hpr = v(k, "hpr_db")
        if v(k, "harmonic_share_pct") > 0 and v(k, "percussive_share_pct") > 0:
            # shares are rounded to 0.01 percentage points, so allow the rounding error
            exp = 10 * np.log10(v(k, "harmonic_share_pct") / v(k, "percussive_share_pct"))
            check(f"{k}: hpr_db equals 10*log10(harmonic/percussive)", abs(hpr - exp) < 0.5, (hpr, round(float(exp), 3)))
        else:
            check(f"{k}: hpr_db is finite when one share rounds to 0.00%", hpr is not None, hpr)
        bands = hp(k)["bands"]["value"]
        bs = sum(bands[b]["share_of_total_pct"] for b in ("low", "mid", "high"))
        check(f"{k}: low/mid/high band shares of total sum to 100%", abs(bs - 100.0) <= 0.05, bs)
        check(f"{k}: json passes basis_problems()", not basis_problems(reps[k]), basis_problems(reps[k])[:5])

    # ---- agent format
    out = cli(files["mixed"], "agent")
    ag = strict(out.stdout) if out.returncode == 0 else {}
    check("mixed: --format agent exits 0", out.returncode == 0 and ag.get("agent_compact") is True, out.stderr[-200:])
    check("mixed: agent output keeps hpss values", all(ag.get("hpss", {}).get(f, {}).get("value") == v("mixed", f)
                                                    for f in ("harmonic_share_pct", "percussive_share_pct", "residual_share_pct", "hpr_db")))
    check("mixed: agent output passes basis_problems()", not basis_problems(ag), basis_problems(ag)[:5])
    full_b, ag_b = len(cli(files["mixed"], "json").stdout.encode()), len(out.stdout.encode())
    print(f"  mixed: --format json {full_b} bytes, --format agent {ag_b} bytes")
    check("mixed: agent output is smaller than json", ag_b < full_b)

    # ---- text report
    out = cli(files["mixed"], "text")
    check("mixed: text report has a HARMONIC / PERCUSSIVE line", out.returncode == 0 and "HARMONIC / PERCUSSIVE [derived" in out.stdout)

    # ---- low native sample rate
    p16 = write("mixed16.wav", stereo(mixed)[::1], SR)
    import scipy.signal as sps
    p16 = write("mixed16.wav", sps.resample_poly(stereo(mixed), 160, 441), 16000)
    out = cli(p16, "json")
    j16 = strict(out.stdout)
    h16 = j16["hpss"]
    check("16 kHz: hpss.note names 16000 and the Nyquist limit", "16000" in h16.get("note", "") and "nyquist" in h16.get("note", "").lower(), h16.get("note"))
    check("16 kHz: hpss high band notes it is partially above Nyquist", "Nyquist" in h16["bands"]["value"]["high"].get("note", ""),
          h16["bands"]["value"]["high"].get("note"))
    check("16 kHz: spectrum.note (v1.6.2) still present", "16000" in j16["spectrum"].get("note", ""))
    out = cli(p16, "agent")
    a16 = strict(out.stdout)
    check("16 kHz: agent output keeps hpss.note", a16["hpss"].get("note") == h16.get("note") and bool(h16.get("note")))
    check("16 kHz: agent output passes basis_problems()", not basis_problems(a16), basis_problems(a16)[:5])
    check("44.1 kHz: hpss has no upsampled note", "note" not in hp("mixed"))

    # ---- mono and short files
    pm = write("mono_mixed.wav", mixed)
    out = cli(pm, "json")
    check("mono file: hpss computed", out.returncode == 0 and strict(out.stdout)["hpss"]["harmonic_share_pct"]["value"] is not None)
    ps = write("short25.wav", stereo(mixed[:int(SR * 2.5)]))
    out = cli(ps, "json")
    check("2.5 s file: hpss computed with finite shares", out.returncode == 0 and strict(out.stdout)["hpss"]["harmonic_share_pct"]["value"] is not None,
          out.stderr[-200:])

    # ---- cue export
    def parse_cues(text, kind):
        lines = text.strip("\n").split("\n")
        if kind == "vtt":
            if not lines or lines[0] != "WEBVTT":
                return None
            lines = lines[1:]
        blocks = [b for b in "\n".join(lines).strip("\n").split("\n\n") if b.strip()]
        sep = "," if kind == "srt" else "\\."
        pat = re.compile(r"^(\d\d):(\d\d):(\d\d)" + sep + r"(\d\d\d) --> (\d\d):(\d\d):(\d\d)" + sep + r"(\d\d\d)$")
        cues = []
        for i, b in enumerate(blocks):
            bl = b.split("\n")
            if kind == "srt":
                if bl[0].strip() != str(i + 1) or len(bl) < 3:
                    return None
                tl, text_lines = bl[1], bl[2:]
            else:
                if len(bl) < 2:
                    return None
                tl, text_lines = bl[0], bl[1:]
            mm = pat.match(tl)
            if not mm:
                return None
            g = [int(x) for x in mm.groups()]
            a = ((g[0] * 60 + g[1]) * 60 + g[2]) * 1000 + g[3]
            e = ((g[4] * 60 + g[5]) * 60 + g[6]) * 1000 + g[7]
            cues.append((a, e, "\n".join(text_lines)))
        return cues

    # a track with a clear level change so there is more than one section
    step = mixed.copy()
    step[n // 2:] *= 4.0
    pstep = write("step.wav", stereo(step))
    for src, label in ((pstep, "two-part track"), (files["sine"], "single-section track"), (pm, "mono track"), (ps, "2.5 s track")):
        js = strict(cli(src, "json").stdout)
        secs = js["timeline"]["sections"]
        dur_ms = int(round(js["file"]["duration_s"]["value"] * 1000))
        for kind in ("srt", "vtt"):
            out = cli(src, kind)
            cues = parse_cues(out.stdout, kind) if out.returncode == 0 else None
            check(f"{label}: --format {kind} exits 0 and parses as valid {kind.upper()}", cues is not None and len(cues) > 0,
                  (out.returncode, out.stdout[:120], out.stderr[-120:]))
            if not cues:
                continue
            check(f"{label}: {kind} has one cue per section ({len(secs)})", len(cues) == len(secs), len(cues))
            check(f"{label}: {kind} starts at 0 and ends at the duration", cues[0][0] == 0 and cues[-1][1] == dur_ms, (cues[0][0], cues[-1][1], dur_ms))
            check(f"{label}: {kind} cues are contiguous, increasing and never longer than the track",
                  all(e > a for a, e, _ in cues) and all(cues[i][1] == cues[i + 1][0] for i in range(len(cues) - 1))
                  and all(e <= dur_ms for _, e, _ in cues), cues)
            check(f"{label}: {kind} labels are 'Section N [estimate]' with measured RMS/centroid, no verse/chorus guesses",
                  all(re.match(r"^Section \d+ \[estimate\] \| RMS -?\d+\.\d dBFS", c[2]) for c in cues)
                  and not re.search(r"verse|chorus|bridge|intro|outro", out.stdout, re.I), cues[0][2])
    check("two-part track: more than one section exported", len(strict(cli(pstep, "json").stdout)["timeline"]["sections"]) >= 2)

    # ---- compare.py hpss deltas
    if os.path.exists(os.path.join(ROOT, "compare.py")):
        c = subprocess.run([PY, os.path.join(ROOT, "compare.py"), files["mixed"], files["sine"], "--format", "json"], capture_output=True, text=True)
        cj = strict(c.stdout) if c.returncode == 0 else {}
        d = cj.get("hpss", {}).get("harmonic_share_pct_delta", {})
        exp = round(v("mixed", "harmonic_share_pct") - v("sine", "harmonic_share_pct"), 2)
        check("compare: hpss harmonic share delta = target - reference", c.returncode == 0 and d.get("value") is not None and abs(d["value"] - exp) < 0.011,
              (d.get("value"), exp, c.stderr[-200:]))
        old = dict(reps["sine"])
        old.pop("hpss")
        oldp = os.path.join(tmp, "old_v16.json")
        with open(oldp, "w") as fh:
            json.dump(old, fh)
        newp = os.path.join(tmp, "mixed.json")
        with open(newp, "w") as fh:
            json.dump(reps["mixed"], fh)
        c = subprocess.run([PY, os.path.join(ROOT, "compare.py"), newp, oldp, "--format", "json"], capture_output=True, text=True)
        cj = strict(c.stdout) if c.returncode == 0 else {}
        hd = cj.get("hpss", {})
        check("compare: older report without hpss gives null hpss deltas with a note, exit 0",
              c.returncode == 0 and hd and all(x.get("value") is None and "older than 1.7.0" in x.get("note", "") for x in hd.values()),
              (c.returncode, c.stderr[-200:]))

    # ---- plot_ear.py spectrogram
    plot = os.path.join(ROOT, "plot_ear.py")
    try:
        import matplotlib  # noqa: F401
        have_mpl = True
    except ImportError:
        have_mpl = False
    if os.path.exists(plot) and have_mpl:
        od = os.path.join(tmp, "plots44")
        p = subprocess.run([PY, plot, files["mixed"], "--out-dir", od], capture_output=True, text=True)
        sp = os.path.join(od, "spectrogram.png")
        check("plot: audio file writes spectrogram.png (PNG signature)",
              p.returncode == 0 and os.path.exists(sp) and open(sp, "rb").read(8) == b"\x89PNG\r\n\x1a\n", p.stderr[-200:])
        check("plot: spectrum.png and dynamics.png still written", os.path.exists(os.path.join(od, "spectrum.png")) and os.path.exists(os.path.join(od, "dynamics.png")))
        od16 = os.path.join(tmp, "plots16")
        p = subprocess.run([PY, plot, p16, "--out-dir", od16], capture_output=True, text=True)
        check("plot: 16 kHz audio writes spectrogram.png", p.returncode == 0 and os.path.exists(os.path.join(od16, "spectrogram.png")), p.stderr[-200:])
        odj = os.path.join(tmp, "plotsjson")
        p = subprocess.run([PY, plot, newp, "--out-dir", odj], capture_output=True, text=True)
        check("plot: JSON-only input skips spectrogram.png with a clear message and exits 0",
              p.returncode == 0 and not os.path.exists(os.path.join(odj, "spectrogram.png")) and "skipped spectrogram.png" in p.stderr
              and os.path.exists(os.path.join(odj, "spectrum.png")), (p.returncode, p.stderr[-200:]))
    else:
        print("SKIP spectrogram checks: matplotlib or plot_ear.py not available")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
