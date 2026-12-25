#!/usr/bin/env python3
"""v1.4 gap-detector checks on synthetic signals. Run: .venv/bin/python tests/test_gaps.py"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # analyzer/
PY = sys.executable
tmp = tempfile.mkdtemp()
subprocess.check_call([PY, os.path.join(HERE, "make_notch_test.py"), tmp], stdout=subprocess.DEVNULL)
def run(name):
    out = subprocess.check_output([PY, os.path.join(ROOT, "analyze.py"), os.path.join(tmp, name), "--format", "json"])
    return json.loads(out)
ok = True
def check(label, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + label + ("  " + str(extra) if extra else ""))
    ok = ok and cond

flat = run("pink_flat.wav")
check("tool is 1.7.0", flat["tool"] == "spectral-ear 1.7.0")
check("control (flat pink noise): no gap", flat["spectrum"]["gaps"]["value"] == [], flat["spectrum"]["gaps"]["value"])
lv = flat["spectrum"]["third_octave"]["level_db"]
check("control: pink noise is flat per 1/3 octave (spread of 100 Hz-12.5 kHz bands <= 1.5 dB)",
      max(l for c, l in zip(flat["spectrum"]["third_octave"]["centers_hz"], lv) if 100 <= c <= 12500) -
      min(l for c, l in zip(flat["spectrum"]["third_octave"]["centers_hz"], lv) if 100 <= c <= 12500) <= 1.5)
n = run("notch_2k_15db.wav")
g = n["spectrum"]["gaps"]["value"]
print("DETECTED:", json.dumps(g))
check("notch: one gap reported", len(g) == 1, len(g))
if g:
    check("notch: centre is the 2000 Hz band", g[0]["center_hz"] == 2000.0, g[0]["center_hz"])
    check("notch: measured depth between 9 and 16 dB (nominal filter depth 15 dB)", 9.0 <= g[0]["depth_db"] <= 16.0, g[0]["depth_db"])
b = run("notch_brick_15db.wav")["spectrum"]["gaps"]["value"]
print("DETECTED (band-wide notch):", json.dumps(b))
check("band-wide -15.0 dB notch: reported as 2000 Hz, depth 14.5-15.5 dB", len(b) == 1 and b[0]["center_hz"] == 2000.0 and 14.5 <= b[0]["depth_db"] <= 15.5, b and b[0]["depth_db"])
# v1.3 fields still present
for k in ("band_energy_share", "spectral_centroid_mean_hz", "nyquist_hz"):
    check("backward compatible: spectrum." + k, k in n["spectrum"])
check("backward compatible: sections keep v1.3 fields", all(k in n["timeline"]["sections"][0] for k in ("rms_dbfs", "sample_peak_dbfs", "crest_factor_db", "band_energy_share")))
# CI runs this file only, so also run the v1.5 loudness / true-peak / compare checks here.
if os.path.exists(os.path.join(HERE, "test_v15.py")):
    rc = subprocess.call([PY, os.path.join(HERE, "test_v15.py")])
    check("v1.5 checks (tests/test_v15.py) pass", rc == 0, rc)
# ... and the v1.6 stereo / integrity / peak / plot checks.
if os.path.exists(os.path.join(HERE, "test_v16.py")):
    rc = subprocess.call([PY, os.path.join(HERE, "test_v16.py")])
    check("v1.6 checks (tests/test_v16.py) pass", rc == 0, rc)
# ... and the v1.7.0 HPSS / spectrogram / cue-export checks.
if os.path.exists(os.path.join(HERE, "test_v17.py")):
    rc = subprocess.call([PY, os.path.join(HERE, "test_v17.py")])
    check("v1.7 checks (tests/test_v17.py) pass", rc == 0, rc)
sys.exit(0 if ok else 1)
