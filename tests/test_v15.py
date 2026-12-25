#!/usr/bin/env python3
"""Spectral Ear v1.5 checks: ITU-R BS.1770-4 loudness, true peak, and compare.py.
All signals are synthetic and written to a temporary directory (nothing is downloaded).
Loudness is cross-checked against `ffmpeg -af ebur128` when ffmpeg is on PATH.
Run: python3 tests/test_v15.py
"""
import json, math, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
SR = 44100
tmp = tempfile.mkdtemp(prefix="spectral-ear-v15-")
FFMPEG = shutil.which("ffmpeg")
ok = True


def check(label, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + label + ("  " + str(extra) if extra else ""))
    ok = ok and bool(cond)


def write(name, x):
    p = os.path.join(tmp, name)
    sf.write(p, x, SR, subtype="FLOAT")
    return p


def analyze(path):
    out = subprocess.run([PY, os.path.join(ROOT, "analyze.py"), path, "--format", "json"], capture_output=True, text=True)
    return out.returncode, out.stdout


def report(path):
    rc, out = analyze(path)
    assert rc == 0, (path, rc)
    return json.loads(out)


def compare(a, b):
    out = subprocess.run([PY, os.path.join(ROOT, "compare.py"), a, b, "--format", "json"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout), out.stdout


def ffmpeg_ebur128(path):
    """Return dict with I, LRA, true peak, max short-term S, max momentary M from ffmpeg ebur128 (0.1 precision)."""
    p = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    err = p.stderr
    summ = err[err.rindex("Summary:"):]
    res = {"I": float(re.search(r"I:\s+(-?[\d.]+)", summ).group(1)),
           "LRA": float(re.search(r"LRA:\s+(-?[\d.]+)", summ).group(1)),
           "TP": float(re.search(r"Peak:\s+(-?[\d.]+)", summ).group(1))}
    ms = re.findall(r"M:\s*(-?[\d.]+)\s+S:\s*(-?[\d.]+)", err[:err.rindex("Summary:")])
    res["maxM"] = max(float(a) for a, b in ms)
    res["maxS"] = max(float(b) for a, b in ms)
    return res


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / np.max(np.abs(x))


def strict_json(text):
    def bad(c):
        raise ValueError("non-finite constant " + c)
    return json.loads(text, parse_constant=bad)


try:
    rng = np.random.default_rng(7)
    t = np.arange(SR * 10) / SR
    sine = 0.1 * np.sin(2 * np.pi * 1000 * t)          # peak -20 dBFS, RMS -23.01 dBFS
    files = {
        "stereo 1 kHz sine (peak -20 dBFS)": write("sine_1k_stereo.wav", np.stack([sine, sine], 1)),
        "mono 1 kHz sine (peak -20 dBFS)": write("sine_1k_mono.wav", sine),
    }
    p1, p2 = pink(SR * 20, rng) * 0.5, pink(SR * 20, rng) * 0.35
    files["stereo pink noise"] = write("pink.wav", np.stack([p1, p2], 1))
    d = np.concatenate([p1[:SR * 10], p1[SR * 10:] * 0.1, p1[:SR * 10] * 0.4])
    files["two-section dynamic track"] = write("dynamic.wav", np.stack([d, d], 1))
    sine48_note = ""

    reps = {k: report(v) for k, v in files.items()}
    for k, j in reps.items():
        check(f"{k}: tool is spectral-ear 1.6", j["tool"] == "spectral-ear 1.7.0", j["tool"])

    st = reps["stereo 1 kHz sine (peak -20 dBFS)"]["loudness"]
    mo = reps["mono 1 kHz sine (peak -20 dBFS)"]["loudness"]
    print(f"  stereo 1 kHz sine: integrated {st['integrated_lufs']['value']} LUFS; mono: {mo['integrated_lufs']['value']} LUFS")
    check("stereo 1 kHz sine at -20 dBFS peak reads about -20.0 LUFS (L^2 + R^2 summed)", abs(st["integrated_lufs"]["value"] + 20.0) <= 0.1)
    check("mono 1 kHz sine at -20 dBFS peak reads about -23.0 LUFS", abs(mo["integrated_lufs"]["value"] + 23.0) <= 0.1)
    check("stereo minus mono integrated loudness is about +3.0 LU", abs((st["integrated_lufs"]["value"] - mo["integrated_lufs"]["value"]) - 3.01) <= 0.05)

    if FFMPEG:
        for k, path in files.items():
            ff = ffmpeg_ebur128(path)
            ld = reps[k]["loudness"]
            ours = {"I": ld["integrated_lufs"]["value"], "LRA": ld["loudness_range_lu"]["value"],
                    "maxS": ld["max_short_term_lufs"]["value"], "maxM": ld["max_momentary_lufs"]["value"]}
            diffs = {m: round(ours[m] - ff[m], 2) for m in ours}
            print(f"  {k}: ours I {ours['I']} / ffmpeg I {ff['I']}; LRA {ours['LRA']} / {ff['LRA']}; "
                  f"max S {ours['maxS']} / {ff['maxS']}; max M {ours['maxM']} / {ff['maxM']}; "
                  f"true peak {ld['true_peak_dbtp']['value']} / ffmpeg {ff['TP']}")
            check(f"{k}: integrated, LRA, max short-term, max momentary within 0.25 LU of ffmpeg ebur128",
                  all(abs(v) <= 0.25 for v in diffs.values()), diffs)
        # 48 kHz input is resampled to 44.1 kHz for analysis; check it still agrees
        p48 = os.path.join(tmp, "pink_48k.wav")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", files["stereo pink noise"], "-ar", "48000", p48], check=True)
        ff = ffmpeg_ebur128(p48)
        ld = report(p48)["loudness"]
        check("48 kHz stereo pink noise: integrated within 0.25 LU of ffmpeg ebur128",
              abs(ld["integrated_lufs"]["value"] - ff["I"]) <= 0.25, (ld["integrated_lufs"]["value"], ff["I"]))
    else:
        print("SKIP ffmpeg not on PATH: ebur128 cross-check skipped")

    # inter-sample peak: fs/4 sine, phase pi/4 -> samples +-0.7071 (-3.01 dBFS), continuous peak 1.0 (0 dBTP)
    n = np.arange(SR * 10)
    isp = np.sin(2 * np.pi * (SR / 4) * n / SR + np.pi / 4)
    j = report(write("intersample.wav", np.stack([isp, isp], 1)))
    sp, tp = j["loudness"]["sample_peak_dbfs"]["value"], j["loudness"]["true_peak_dbtp"]["value"]
    print(f"  inter-sample peak signal: sample peak {sp} dBFS, true peak {tp} dBTP")
    check("inter-sample signal: sample peak about -3.01 dBFS", abs(sp + 3.01) <= 0.05, sp)
    check("inter-sample signal: true peak about 0.0 dBTP (within 0.15 dB)", abs(tp - 0.0) <= 0.15, tp)
    check("true peak is never below sample peak", tp >= sp - 0.01)

    # short audio (2.5 s): short-term and LRA null with a note; strict JSON
    rc, out = analyze(write("short.wav", np.stack([p1[:int(SR * 2.5)]] * 2, 1)))
    js = strict_json(out)
    ld = js["loudness"]
    check("2.5 s track: max short-term and LRA are null with a note",
          rc == 0 and ld["max_short_term_lufs"]["value"] is None and "note" in ld["max_short_term_lufs"]
          and ld["loudness_range_lu"]["value"] is None and "note" in ld["loudness_range_lu"])
    check("2.5 s track: integrated loudness still measured", ld["integrated_lufs"]["value"] is not None)

    # near-silent audio (just above the silence rejection) and direct call on digital silence
    rc, out = analyze(write("near_silent.wav", np.stack([sine * 1e-4] * 2, 1)))
    js = strict_json(out)
    print("  near-silent integrated:", js["loudness"]["integrated_lufs"])
    check("near-silent track: JSON has no NaN/Infinity", rc == 0)
    sys.path.insert(0, ROOT)
    import importlib.util
    spec = importlib.util.spec_from_file_location("analyze_mod", os.path.join(ROOT, "analyze.py"))
    am = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(am)
    import scipy.signal as sps
    for label, sig in (("digital silence", np.zeros((2, SR * 5))), ("tiny signal", np.stack([sine, sine]) * 1e-7)):
        blk = am.measure_loudness(sig, SR, np, sps)
        txt = json.dumps(blk, allow_nan=False)
        vals = [blk[k]["value"] for k in ("integrated_lufs", "max_short_term_lufs", "max_momentary_lufs", "loudness_range_lu")]
        # integrated and LRA are gated (-70 LUFS) so they are null; ungated short-term/momentary maxima may be
        # very low finite numbers for a tiny signal, but never NaN/Infinity
        check(f"{label}: gated loudness null, JSON strictly valid (no NaN/Infinity)",
              blk["integrated_lufs"]["value"] is None and blk["loudness_range_lu"]["value"] is None
              and "NaN" not in txt and "Infinity" not in txt, vals)

    # backward compatibility: every v1.4 top-level key still present
    j = reps["stereo pink noise"]
    check("backward compatible: v1.4 top-level keys present",
          all(k in j for k in ("schema", "tool", "file", "timeline", "spectrum", "transients", "stereo", "feel", "harmony", "interpretation")))
    check("loudness fields carry basis, unit and method",
          all(all(x in j["loudness"][k] for x in ("basis", "unit", "method"))
              for k in ("integrated_lufs", "max_short_term_lufs", "max_momentary_lufs", "loudness_range_lu", "true_peak_dbtp")))

    # compare.py: B = A attenuated by 6 dB
    A = files["stereo pink noise"]
    dd, sr_ = sf.read(A, always_2d=True)
    B = write("pink_minus6.wav", dd * 10 ** (-6 / 20))
    c, raw = compare(B, A)
    strict_json(raw)
    L = c["loudness"]
    got = {k: L[k]["value"] for k in ("integrated_lufs_delta_lu", "rms_dbfs_delta_db", "true_peak_dbtp_delta_db", "sample_peak_dbfs_delta_db")}
    print("  compare -6 dB:", got)
    check("compare: -6 dB copy gives LUFS, RMS, true peak, sample peak deltas of -6.0 (+-0.05)",
          all(v is not None and abs(v + 6.0) <= 0.05 for v in got.values()), got)
    lm = c["spectrum"]["third_octave_delta_db"]["loudness_matched"]["delta_db"]
    rawd = c["spectrum"]["third_octave_delta_db"]["delta_db"]
    check("compare: raw 1/3-octave deltas about -6 dB", max(abs(v + 6.0) for v in rawd) <= 0.15, max(abs(v + 6.0) for v in rawd))
    check("compare: loudness-matched 1/3-octave deltas about 0 dB", max(abs(v) for v in lm) <= 0.15, max(abs(v) for v in lm))
    check("compare: deltas labelled derived", all(L[k]["basis"] == "derived" for k in L))

    # compare from saved JSON reports gives the same result
    ja, jb = os.path.join(tmp, "a.json"), os.path.join(tmp, "b.json")
    subprocess.run([PY, os.path.join(ROOT, "analyze.py"), A, "--format", "json", "--json-out", ja], check=True, capture_output=True)
    subprocess.run([PY, os.path.join(ROOT, "analyze.py"), B, "--format", "json", "--json-out", jb], check=True, capture_output=True)
    c2, _ = compare(jb, ja)
    check("compare: saved JSON reports give the same loudness deltas as audio files", c2["loudness"] == c["loudness"])
    c3, _ = compare(A, B)
    check("compare: swapping target and reference flips the sign", abs(c3["loudness"]["integrated_lufs_delta_lu"]["value"] - 6.0) <= 0.05)

    # compare: notched bed vs flat bed -> largest difference is the 2 kHz band
    nd = os.path.join(tmp, "notch")
    subprocess.run([PY, os.path.join(HERE, "make_notch_test.py"), nd], check=True, stdout=subprocess.DEVNULL)
    c, _ = compare(os.path.join(nd, "notch_2k_15db.wav"), os.path.join(nd, "pink_flat.wav"))
    top = c["spectrum"]["third_octave_delta_db"]["largest_differences"][0]
    topm = c["spectrum"]["third_octave_delta_db"]["loudness_matched"]["largest_differences"][0]
    print("  notch compare largest:", top, topm)
    check("compare: notched vs flat, largest raw difference is the 2000 Hz band", top["center_hz"] == 2000.0 and top["delta_db"] < -6, top)
    check("compare: notched vs flat, largest loudness-matched difference is the 2000 Hz band", topm["center_hz"] == 2000.0, topm)

    # compare error handling
    bad = subprocess.run([PY, os.path.join(ROOT, "compare.py"), os.path.join(tmp, "missing.wav"), A], capture_output=True, text=True)
    check("compare: missing input exits 2 with no stdout", bad.returncode == 2 and bad.stdout == "")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
