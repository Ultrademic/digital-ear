#!/usr/bin/env python3
"""Spectral Ear v1.6 checks: per-band stereo correlation, DC offset / clipping / headroom,
1/3-octave peak (resonance) detection, compare.py v1.6 additions, and plot_ear.py.
All signals are synthetic and written to a temporary directory (nothing is downloaded).
Run: python3 tests/test_v16.py
"""
import json, os, shutil, struct, subprocess, sys, tempfile
import numpy as np
import scipy.signal as sps
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
SR = 44100
tmp = tempfile.mkdtemp(prefix="spectral-ear-v16-")
ok = True


def check(label, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + label + ("  " + str(extra) if extra else ""))
    ok = ok and bool(cond)


def write(name, x):
    p = os.path.join(tmp, name)
    sf.write(p, x, SR, subtype="FLOAT")
    return p


def strict(text):
    def bad(c):
        raise ValueError("non-finite constant " + c)
    return json.loads(text, parse_constant=bad)


def run_json(script, *args):
    out = subprocess.run([PY, os.path.join(ROOT, script), *args, "--format", "json"], capture_output=True, text=True)
    assert out.returncode == 0, (script, args, out.returncode, out.stderr)
    return strict(out.stdout), out.stdout


def report(path):
    return run_json("analyze.py", path)[0]


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / np.sqrt(np.mean(x ** 2))


def bandlimit(x, lo, hi):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    m = np.ones_like(f, dtype=bool)
    if lo:
        m &= f >= lo
    if hi:
        m &= f < hi
    X[~m] = 0
    return np.fft.irfft(X, len(x))


def rbj_peaking(f0, gain_db, q):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR; al = np.sin(w) / (2 * q); c = np.cos(w)
    b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    return np.array(b) / a[0], np.array(a) / a[0]


def png_size(path):
    with open(path, "rb") as fh:
        h = fh.read(24)
    if h[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", h[16:24])


try:
    rng = np.random.default_rng(16)
    n = SR * 20

    # ---------------- per-band stereo correlation
    mono = pink(n, rng) * 0.1
    jm = report(write("mono.wav", mono))
    check("tool is spectral-ear 1.6.2", jm["tool"] == "spectral-ear 1.6.2", jm["tool"])
    bc = jm["stereo"].get("band_correlation")
    check("mono file: stereo.band_correlation is null with a note",
          isinstance(bc, dict) and bc.get("value", "missing") is None and "note" in bc and "bands" not in bc, bc and bc.get("note"))
    dm = report(write("dual_mono.wav", np.stack([mono, mono], 1)))
    bcd = dm["stereo"].get("band_correlation")
    check("dual mono: stereo.band_correlation is null with a note",
          isinstance(bcd, dict) and bcd.get("value", "missing") is None and "note" in bcd, bcd and bcd.get("note"))

    sub = bandlimit(pink(n, rng), 0, 50)
    sub = sub / np.max(np.abs(sub)) * 0.3
    airL = bandlimit(rng.standard_normal(n), 9000, None)
    airL = airL / np.max(np.abs(airL)) * 0.2
    midL, midR = rng.standard_normal(n) * 0.05, rng.standard_normal(n) * 0.05
    midL, midR = bandlimit(midL, 500, 2000), bandlimit(midR, 500, 2000)
    L = sub + airL + midL
    R = sub - airL + midR
    js = report(write("stereo_bands.wav", np.stack([L, R], 1)))
    b = js["stereo"]["band_correlation"]["bands"]
    got = {k: (v["lr_correlation"]["value"], v["side_energy_share_pct"]["value"]) for k, v in b.items()}
    print("  per-band corr / side %:", got)
    check("per-band: same five bands as band_energy_share", list(b) == list(js["spectrum"]["band_energy_share"]["value"]))
    check("correlated sub-bass (<60 Hz): correlation about +1.0", b["sub_bass"]["lr_correlation"]["value"] >= 0.95, got["sub_bass"])
    check("correlated sub-bass: side share near 0%", b["sub_bass"]["side_energy_share_pct"]["value"] <= 5.0, got["sub_bass"])
    check("inverted air (>7 kHz): correlation about -1.0", b["air"]["lr_correlation"]["value"] <= -0.95, got["air"])
    check("inverted air: side share near 100%", b["air"]["side_energy_share_pct"]["value"] >= 95.0, got["air"])
    check("independent mid noise: correlation near 0", abs(b["mid"]["lr_correlation"]["value"]) <= 0.1, got["mid"])
    check("per-band correlation labelled measured, side share derived",
          all(v["lr_correlation"]["basis"] == "measured" and v["side_energy_share_pct"]["basis"] == "derived" for v in b.values()))

    # silent band: nothing above 7 kHz -> air correlation null with note
    lowL = bandlimit(pink(n, rng), 0, 3000) * 0.1
    jsb = report(write("no_air.wav", np.stack([lowL, bandlimit(pink(n, rng), 0, 3000) * 0.1], 1)))
    air = jsb["stereo"]["band_correlation"]["bands"]["air"]["lr_correlation"]
    print("  silent air band:", air["value"], air.get("note"))
    check("silent band: correlation null with a note (no NaN)", air["value"] is None and "note" in air)

    # ---------------- DC offset and clipping
    clean = np.stack([pink(n, rng), pink(n, rng)], 1) * 0.1
    clean = clean - clean.mean(axis=0)  # pink noise carries its own small DC; remove it so the added offset is known
    dc = report(write("dc.wav", clean + 0.05))["integrity"]
    print("  +0.05 DC:", dc["dc_offset"]["per_channel"])
    check("+0.05 DC offset: measured per channel about +0.05",
          all(abs(v - 0.05) <= 0.002 for v in dc["dc_offset"]["per_channel"].values()), dc["dc_offset"]["per_channel"])
    check("+0.05 DC offset: max |DC| about 0.05, dBFS about -26.0",
          abs(dc["dc_offset"]["max_abs"]["value"] - 0.05) <= 0.002 and abs(dc["dc_offset"]["max_abs_dbfs"]["value"] + 26.0) <= 0.4)

    t = np.arange(n) / SR
    drive = np.stack([np.sin(2 * np.pi * 100 * t)] * 2, 1) * 1.5       # driven past full scale
    hard = np.clip(drive, -1.0, 1.0)
    # force a known flat run of exactly 10 samples at +1.0 in the left channel somewhere it is already near the top
    jh = report(write("hardclip.wav", hard))
    ih = jh["integrity"]
    # expected longest run from the written samples themselves
    exp_runs = []
    for c in range(2):
        m = np.abs(hard[:, c]) >= 0.999
        d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
        lens = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
        exp_runs.append(lens)
    exp_count = int(sum(int(np.sum(l >= 3)) for l in exp_runs))
    exp_max = int(max(int(l.max()) for l in exp_runs))
    print(f"  hard clip: runs {ih['consecutive_clip_runs']['value']} (expected {exp_count}), longest {ih['max_consecutive_clip_samples']['value']} (expected {exp_max}), "
          f"clipped {ih['clipped_sample_count']['value']}, headroom {ih['headroom_db']['value']}")
    check("hard-clipped 100 Hz sine: consecutive_clip_runs >= 1", ih["consecutive_clip_runs"]["value"] >= 1)
    check("hard-clipped 100 Hz sine: run counts match the samples", ih["consecutive_clip_runs"]["value"] == exp_count
          and ih["max_consecutive_clip_samples"]["value"] == exp_max)
    check("hard-clipped: clipped fraction consistent with feel.clipped_sample_fraction",
          abs(ih["clipped_sample_pct"]["value"] / 100.0 - jh["feel"]["clipped_sample_fraction"]["value"]) <= 1e-6)
    check("hard-clipped: headroom about 0 dB or less", ih["headroom_db"]["value"] <= 0.05, ih["headroom_db"]["value"])

    known = clean.copy()
    known[5000:5010, 0] = 1.0
    jk = report(write("run10.wav", known))["integrity"]
    print(f"  known run of 10: runs {jk['consecutive_clip_runs']['value']}, longest {jk['max_consecutive_clip_samples']['value']}, count {jk['clipped_sample_count']['value']}")
    check("known run of 10 consecutive clipped samples: consecutive_clip_runs >= 1 and max_consecutive_clip_samples >= 10",
          jk["consecutive_clip_runs"]["value"] >= 1 and jk["max_consecutive_clip_samples"]["value"] >= 10)
    check("known run of 10: clipped_sample_count is 10", jk["clipped_sample_count"]["value"] == 10, jk["clipped_sample_count"]["value"])

    jc = report(write("clean.wav", clean))
    ic = jc["integrity"]
    check("clean low-level signal: 0 clip runs, 0 clipped samples",
          ic["consecutive_clip_runs"]["value"] == 0 and ic["clipped_sample_count"]["value"] == 0 and ic["max_consecutive_clip_samples"]["value"] == 0)
    check("clean low-level signal: near-zero DC offset", ic["dc_offset"]["max_abs"]["value"] < 0.005, ic["dc_offset"]["max_abs"]["value"])
    tp = jc["loudness"]["true_peak_dbtp"]["value"]
    check("headroom = 0 - true peak", abs(ic["headroom_db"]["value"] - (0.0 - tp)) <= 0.051, (ic["headroom_db"]["value"], tp))
    check("integrity basis labels: measured, headroom derived",
          ic["basis"] == "measured" and ic["dc_offset"]["basis"] == "measured" and ic["headroom_db"]["basis"] == "derived")

    # ---------------- peak / resonance detection
    nd = os.path.join(tmp, "notch")
    subprocess.run([PY, os.path.join(HERE, "make_notch_test.py"), nd], check=True, stdout=subprocess.DEVNULL)
    flat = report(os.path.join(nd, "pink_flat.wav"))
    check("flat pink noise control: peaks == [] and gaps == []",
          flat["spectrum"]["peaks"]["value"] == [] and flat["spectrum"]["gaps"]["value"] == [],
          (flat["spectrum"]["peaks"]["value"], flat["spectrum"]["gaps"]["value"]))
    check("flat pink noise control: every section has peaks == []",
          all(s.get("peaks", {}).get("value") == [] for s in flat["timeline"]["sections"]))
    bed, _ = sf.read(os.path.join(nd, "pink_flat.wav"), always_2d=True)
    X = np.fft.rfft(bed, axis=0); f = np.fft.rfftfreq(len(bed), 1 / SR)
    msk = (f >= 2000 * 2 ** (-1 / 6)) & (f < 2000 * 2 ** (1 / 6))
    X[msk, :] *= 10 ** (15 / 20)
    jb = report(write("boost_brick_15db.wav", np.fft.irfft(X, len(bed), axis=0)))
    pb = jb["spectrum"]["peaks"]["value"]
    print("  band-wide +15 dB boost:", json.dumps(pb))
    check("band-wide +15 dB boost at 2000 Hz: 1 peak at 2000 Hz, height 14.5-15.5 dB",
          len(pb) == 1 and pb[0]["center_hz"] == 2000.0 and 14.5 <= pb[0]["height_db"] <= 15.5, pb)
    check("band-wide boost: gaps unchanged-style, none flagged", jb["spectrum"]["gaps"]["value"] == [])
    bb, aa = rbj_peaking(2000.0, 15.0, 3.0)
    jp = report(write("boost_peq_15db.wav", np.stack([sps.lfilter(bb, aa, bed[:, 0]), sps.lfilter(bb, aa, bed[:, 1])], 1)))
    pp = jp["spectrum"]["peaks"]["value"]
    print("  +15 dB peaking EQ (Q=3):", json.dumps(pp))
    check("+15 dB peaking EQ boost (Q=3) at 2000 Hz: 1 peak at 2000 Hz, height 9-16 dB",
          len(pp) == 1 and pp[0]["center_hz"] == 2000.0 and 9.0 <= pp[0]["height_db"] <= 16.0, pp)
    check("peaks labelled estimate with method and limits",
          jp["spectrum"]["peaks"]["basis"] == "estimate" and "method" in jp["spectrum"]["peaks"] and "limits" in jp["spectrum"]["peaks"])
    nn = report(os.path.join(nd, "notch_2k_15db.wav"))
    check("notched track: gap still reported at 2000 Hz (gaps unchanged)",
          len(nn["spectrum"]["gaps"]["value"]) == 1 and nn["spectrum"]["gaps"]["value"][0]["center_hz"] == 2000.0)

    # text report mentions the new lines
    txt = subprocess.run([PY, os.path.join(ROOT, "analyze.py"), os.path.join(tmp, "boost_peq_15db.wav"), "--format", "text"],
                         capture_output=True, text=True).stdout
    check("text report prints peaks, per-band stereo and integrity lines",
          "1/3-OCTAVE PEAKS" in txt and "peak: centre 2000 Hz" in txt and "Stereo per band" in txt and "Integrity [measured]" in txt)

    # ---------------- backward compatibility with v1.5
    check("backward compatible: v1.5 top-level keys present",
          all(k in jp for k in ("schema", "tool", "file", "timeline", "spectrum", "transients", "stereo", "loudness", "feel", "harmony", "interpretation")))
    check("backward compatible: spectrum.gaps and third_octave present", "gaps" in jp["spectrum"] and "third_octave" in jp["spectrum"])

    # ---------------- compare.py
    c, raw = run_json("compare.py", os.path.join(tmp, "boost_brick_15db.wav"), os.path.join(nd, "pink_flat.wav"))
    check("compare: tool is spectral-ear-compare 1.6", c["tool"] == "spectral-ear-compare 1.6", c["tool"])
    check("compare: boosted vs flat lists target peak at 2000 Hz",
          [p["center_hz"] for p in c["spectrum"]["peaks"]["target"]["value"]] == [2000.0], c["spectrum"]["peaks"])
    check("compare: per-band stereo correlation deltas present", bool(c["stereo"]["band_correlation_delta"].get("bands")))
    check("compare: integrity deltas present", c["integrity"]["headroom_db_delta"]["value"] is not None)
    old = subprocess.run([PY, os.path.join(ROOT, "analyze.py")], capture_output=True)  # noqa: just ensure path exists
    # an older report (strip v1.6 keys) still compares, with null notes
    stripped = json.loads(json.dumps(flat))
    stripped["tool"] = "spectral-ear 1.5"
    stripped.pop("integrity"); stripped["spectrum"].pop("peaks"); stripped["stereo"].pop("band_correlation")
    for s in stripped["timeline"]["sections"]:
        s.pop("peaks", None)
    sp = os.path.join(tmp, "old15.json")
    with open(sp, "w") as fh:
        json.dump(stripped, fh)
    c2, _ = run_json("compare.py", sp, sp)
    check("compare: v1.5-style reports still compare; new deltas null with a note",
          c2["loudness"]["integrated_lufs_delta_lu"]["value"] == 0.0
          and c2["integrity"]["headroom_db_delta"]["value"] is None and "note" in c2["integrity"]["headroom_db_delta"]
          and c2["stereo"]["band_correlation_delta"].get("value", "x") is None)

    # ---------------- plot_ear.py
    plot = os.path.join(ROOT, "plot_ear.py")
    if os.path.exists(plot):
        try:
            import matplotlib  # noqa
            have_mpl = True
        except ImportError:
            have_mpl = False
        if not have_mpl:
            p = subprocess.run([PY, plot, os.path.join(nd, "pink_flat.wav"), "--out-dir", os.path.join(tmp, "p0")], capture_output=True, text=True)
            check("plot_ear.py without matplotlib: exit 3 with install hint",
                  p.returncode == 3 and "requirements-plot.txt" in p.stderr, (p.returncode, p.stderr.strip()))
        else:
            od = os.path.join(tmp, "plots")
            p = subprocess.run([PY, plot, os.path.join(tmp, "boost_peq_15db.wav"), "--out-dir", od], capture_output=True, text=True)
            s1, s2 = png_size(os.path.join(od, "spectrum.png")) if os.path.exists(os.path.join(od, "spectrum.png")) else None, \
                png_size(os.path.join(od, "dynamics.png")) if os.path.exists(os.path.join(od, "dynamics.png")) else None
            check("plot_ear.py (audio): spectrum.png and dynamics.png are valid non-empty PNGs",
                  p.returncode == 0 and s1 and s2 and min(s1) > 100 and min(s2) > 100
                  and os.path.getsize(os.path.join(od, "spectrum.png")) > 5000, (p.returncode, s1, s2, p.stderr[-300:]))
            rj = os.path.join(tmp, "rep.json")
            subprocess.run([PY, os.path.join(ROOT, "analyze.py"), os.path.join(nd, "notch_2k_15db.wav"), "--format", "json", "--json-out", rj],
                           check=True, capture_output=True)
            od2 = os.path.join(tmp, "plots_json")
            p = subprocess.run([PY, plot, rj, "--out-dir", od2, "--compare", os.path.join(nd, "pink_flat.wav")], capture_output=True, text=True)
            check("plot_ear.py (JSON report + --compare audio): both PNGs written",
                  p.returncode == 0 and png_size(os.path.join(od2, "spectrum.png")) and png_size(os.path.join(od2, "dynamics.png")),
                  (p.returncode, p.stderr[-300:]))
            p = subprocess.run([PY, plot, os.path.join(tmp, "missing.wav")], capture_output=True, text=True)
            check("plot_ear.py: missing input exits 2 with no stdout", p.returncode == 2 and p.stdout == "")
    else:
        print("SKIP plot_ear.py not present next to analyze.py")

    # ---------------- v1.6.1: analyze_file() API and --format agent
    import importlib.util
    spec161 = importlib.util.spec_from_file_location("analyze_mod_161", os.path.join(ROOT, "analyze.py"))
    am161 = importlib.util.module_from_spec(spec161)
    spec161.loader.exec_module(am161)
    api = am161.analyze_file(os.path.join(nd, "pink_flat.wav"))
    check("analyze_file() returns a report dict with tool spectral-ear 1.6.2",
          isinstance(api, dict) and api.get("tool") == "spectral-ear 1.6.2" and api.get("schema") == "spectral_ear_measured_v1", api.get("tool") if isinstance(api, dict) else api)
    try:
        am161.analyze_file(os.path.join(tmp, "missing.wav"))
        check("analyze_file(missing) raises AnalyzerError with code 2", False, "no exception")
    except am161.AnalyzerError as e:
        check("analyze_file(missing) raises AnalyzerError with code 2", e.code == 2, (e.code, str(e)))
    empty_p = os.path.join(tmp, "empty161.wav")
    open(empty_p, "wb").close()
    try:
        am161.analyze_file(empty_p)
        check("analyze_file(empty file) raises AnalyzerError with code 5", False, "no exception")
    except am161.AnalyzerError as e:
        check("analyze_file(empty file) raises AnalyzerError with code 5", e.code == 5, e.code)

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

    for label, src in (("stereo notch track", os.path.join(nd, "notch_2k_15db.wav")), ("mono track", os.path.join(tmp, "mono.wav"))):
        full = subprocess.run([PY, os.path.join(ROOT, "analyze.py"), src, "--format", "json"], capture_output=True, text=True)
        ag = subprocess.run([PY, os.path.join(ROOT, "analyze.py"), src, "--format", "agent"], capture_output=True, text=True)
        aj = strict(ag.stdout) if ag.returncode == 0 else {}
        fj = strict(full.stdout)
        print(f"  {label}: --format json {len(full.stdout.encode())} bytes, --format agent {len(ag.stdout.encode())} bytes")
        check(f"{label}: --format agent exits 0 and is valid strict JSON", ag.returncode == 0 and isinstance(aj, dict), ag.stderr[-200:])
        check(f"{label}: agent output has agent_compact true", aj.get("agent_compact") is True)
        probs = basis_problems(aj)
        check(f"{label}: agent output keeps every numeric/null leaf labelled with basis", not probs, probs[:5])
        check(f"{label}: agent output keeps mood/genre null (not produced)",
              aj.get("interpretation", {}).get("mood", "x") is None and aj.get("interpretation", {}).get("genre", "x") is None
              and aj.get("interpretation", {}).get("basis") == "interpretation")
        check(f"{label}: agent output keeps loudness, integrity, stereo.band_correlation and spectrum.peaks",
              all(k in aj for k in ("loudness", "integrity")) and "band_correlation" in aj.get("stereo", {}) and "peaks" in aj.get("spectrum", {}))
        check(f"{label}: agent output is substantially smaller than --format json (< 60% of bytes)",
              len(ag.stdout.encode()) < 0.6 * len(full.stdout.encode()), (len(ag.stdout.encode()), len(full.stdout.encode())))
        # values unchanged: every value/basis pair in the full report is identical in the agent report
        diffs = []
        def cmp_vals(a, b, path="$"):
            if isinstance(a, dict):
                for k, v in a.items():
                    if k in ("method", "limits", "basis_legend"):
                        continue
                    if k == "note" and k not in b:
                        continue
                    if not isinstance(b, dict) or k not in b:
                        diffs.append(path + "." + k)
                    else:
                        cmp_vals(v, b[k], path + "." + k)
            elif isinstance(a, list):
                if not isinstance(b, list) or len(a) != len(b):
                    diffs.append(path)
                else:
                    for i, (x, y) in enumerate(zip(a, b)):
                        cmp_vals(x, y, path + "[%d]" % i)
            elif a != b:
                diffs.append(path)
        cmp_vals(fj, aj)
        check(f"{label}: agent output keeps every value and basis label identical to --format json", not diffs, diffs[:5])
    mono_ag = strict(subprocess.run([PY, os.path.join(ROOT, "analyze.py"), os.path.join(tmp, "mono.wav"), "--format", "agent"],
                                    capture_output=True, text=True).stdout)
    bc = mono_ag["stereo"]["band_correlation"]
    check("mono track: agent output keeps the mono note on stereo.band_correlation",
          bc.get("value", "x") is None and "note" in bc, bc)

    # ---------------- v1.6.2: low sample-rate / Nyquist warning note
    rng162 = np.random.default_rng(162)
    p16 = os.path.join(tmp, "sr16k_stereo.wav")
    sf.write(p16, rng162.standard_normal((16000 * 6, 2)) * 0.1, 16000, subtype="FLOAT")
    pm16 = os.path.join(tmp, "sr16k_mono.wav")
    sf.write(pm16, rng162.standard_normal(16000 * 6) * 0.1, 16000, subtype="FLOAT")
    p441 = write("sr441_stereo.wav", rng162.standard_normal((SR * 6, 2)) * 0.1)

    def cli162(path, fmt):
        return subprocess.run([PY, os.path.join(ROOT, "analyze.py"), path, "--format", fmt], capture_output=True, text=True)

    r = cli162(p16, "json")
    j16 = strict(r.stdout) if r.returncode == 0 else {}
    sn = j16.get("spectrum", {}).get("note") or ""
    bn = j16.get("stereo", {}).get("band_correlation", {}).get("note") or ""
    check("v1.6.2: 16 kHz file --format json exits 0", r.returncode == 0, r.stderr[-200:])
    check("v1.6.2: tool is spectral-ear 1.6.2", j16.get("tool") == "spectral-ear 1.6.2", j16.get("tool"))
    check("v1.6.2: 16 kHz spectrum.nyquist_hz is 8000.0", j16.get("spectrum", {}).get("nyquist_hz", {}).get("value") == 8000.0,
          j16.get("spectrum", {}).get("nyquist_hz"))
    check("v1.6.2: 16 kHz spectrum.note names 16000, Nyquist, air and the -200 dB floor",
          "16000" in sn and "nyquist" in sn.lower() and "air" in sn and "-200 dB" in sn, sn)
    check("v1.6.2: 16 kHz spectrum.note says air only covers 7000-8000 Hz", "air only covers 7000-8000 Hz" in sn, sn)
    check("v1.6.2: 16 kHz stereo band_correlation.note names 16000 and Nyquist",
          "16000" in bn and "nyquist" in bn.lower(), bn)
    check("v1.6.2: 16 kHz stereo band_correlation.note keeps the existing band-edge note",
          "Band edges are filter" in bn, bn)

    r = cli162(p16, "agent")
    a16 = strict(r.stdout) if r.returncode == 0 else {}
    check("v1.6.2: 16 kHz --format agent exits 0 and is valid strict JSON", r.returncode == 0 and isinstance(a16, dict), r.stderr[-200:])
    check("v1.6.2: 16 kHz agent output keeps spectrum.note", a16.get("spectrum", {}).get("note") == sn and bool(sn))
    check("v1.6.2: 16 kHz agent output keeps stereo.band_correlation.note",
          a16.get("stereo", {}).get("band_correlation", {}).get("note") == bn and bool(bn))
    probs = basis_problems(a16)
    check("v1.6.2: 16 kHz agent output passes basis_problems()", not probs, probs[:5])
    probs = basis_problems(j16)
    check("v1.6.2: 16 kHz json output passes basis_problems()", not probs, probs[:5])

    r = cli162(p16, "text")
    lines = r.stdout.splitlines()
    note_lines = [i for i, l in enumerate(lines) if l.startswith("NOTE:")]
    check("v1.6.2: 16 kHz text report has one NOTE line under the file header mentioning 16000 and Nyquist",
          r.returncode == 0 and len(note_lines) == 1 and note_lines[0] <= 3
          and "16000" in lines[note_lines[0]] and "Nyquist" in lines[note_lines[0]], lines[:4])

    r = cli162(p441, "json")
    j441 = strict(r.stdout) if r.returncode == 0 else {}
    bn441 = j441.get("stereo", {}).get("band_correlation", {}).get("note") or ""
    check("v1.6.2: 44.1 kHz stereo file has no spectrum.note",
          r.returncode == 0 and "note" not in j441.get("spectrum", {}), j441.get("spectrum", {}).get("note"))
    check("v1.6.2: 44.1 kHz stereo band_correlation.note has no upsampled/Nyquist note",
          "upsampled" not in bn441.lower() and "nyquist" not in bn441.lower(), bn441)
    r = cli162(p441, "text")
    check("v1.6.2: 44.1 kHz text report has no NOTE line", r.returncode == 0 and "\nNOTE:" not in r.stdout)

    r = cli162(pm16, "json")
    jm16 = strict(r.stdout) if r.returncode == 0 else {}
    bm = jm16.get("stereo", {}).get("band_correlation", {}).get("note") or ""
    check("v1.6.2: mono 16 kHz file keeps its mono band_correlation.note",
          r.returncode == 0 and "mono" in bm.lower() and "upsampled" not in bm.lower(), bm)
    check("v1.6.2: mono 16 kHz file still has spectrum.note", "16000" in (jm16.get("spectrum", {}).get("note") or ""))
    r = cli162(pm16, "agent")
    am16 = strict(r.stdout) if r.returncode == 0 else {}
    check("v1.6.2: mono 16 kHz agent output keeps the mono note and spectrum.note",
          r.returncode == 0 and am16.get("stereo", {}).get("band_correlation", {}).get("note") == bm
          and "16000" in (am16.get("spectrum", {}).get("note") or ""), bm)

finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
