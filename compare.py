#!/usr/bin/env python3
"""
Spectral Ear compare: A-B / reference comparison of two tracks (companion to analyze.py).

Usage:
  compare.py TARGET REFERENCE [--format text|json|both] [--json-out FILE] [--text-out FILE]

TARGET and REFERENCE are each either an audio file (analyzed with analyze.py, run as a
subprocess with the same Python) or a JSON report saved earlier by analyze.py
(--format json, or the JSON part of --format both). The kind is detected from the content.

Sign convention: every delta = TARGET minus REFERENCE.
  +2.3 dB  means the target is 2.3 dB higher (louder) than the reference
  -2.3 dB  means the target is 2.3 dB lower (quieter) than the reference

All deltas are labelled "derived": they are differences of measured (or estimated) values.
The output reports numbers only; it makes no better/worse or tonal-character judgements.

v1.6 (additive): stereo.band_correlation_delta (per-band L/R correlation and side share deltas),
integrity deltas (DC offset, clipped sample %, consecutive clip runs, headroom), and the
1/3-octave peaks/resonances found in each report. Reports from Spectral Ear 1.4/1.5 still compare;
the new deltas are then null with a note.

Exit codes: 0 ok, 1 unexpected internal error, 2 bad input path or argument,
            3 missing dependency, 4 decode failure / unreadable report,
            5 empty, silent or too-short audio (from analyze.py), 6 analysis failed otherwise.
"""
import argparse
import json
import math
import os
import subprocess
import sys

TOOL_VERSION = "spectral-ear-compare 1.6"
HERE = os.path.dirname(os.path.abspath(__file__))


class CompareError(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.code = code


def fail(msg, code):
    print(f"ERROR: {msg}", file=sys.stderr)
    print("No comparison was produced.", file=sys.stderr)
    sys.exit(code)


def load_report(path, label):
    if not os.path.exists(path):
        raise CompareError(f"{label} '{path}' does not exist.", 2)
    if not os.path.isfile(path):
        raise CompareError(f"{label} '{path}' is not a regular file.", 2)
    if os.path.getsize(path) == 0:
        raise CompareError(f"{label} '{path}' is empty (0 bytes).", 5)
    with open(path, "rb") as fh:
        head = fh.read(4096)
    is_json = path.lower().endswith(".json") or head.lstrip()[:1] in (b"{",) or b"=== JSON ===" in head
    if is_json:
        with open(path, "r", encoding="utf-8") as fh:
            txt = fh.read()
        if "=== JSON ===" in txt:
            txt = txt.split("=== JSON ===", 1)[1]
        try:
            rep = json.loads(txt)
        except Exception as e:
            raise CompareError(f"{label} '{path}' is not valid JSON ({e}).", 4)
        if not isinstance(rep, dict) or rep.get("schema") != "spectral_ear_measured_v1":
            raise CompareError(f"{label} '{path}' is not a Spectral Ear report (schema spectral_ear_measured_v1 missing).", 4)
        return rep, "json report"
    analyzer = os.path.join(HERE, "analyze.py")
    proc = subprocess.run([sys.executable, analyzer, path, "--format", "json"], capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        detail = detail[0] if detail else f"exit {proc.returncode}"
        code = proc.returncode if proc.returncode in (2, 3, 4, 5) else 6
        raise CompareError(f"could not analyze {label} '{path}': {detail}", code)
    try:
        return json.loads(proc.stdout), "audio (analyzed now)"
    except Exception as e:
        raise CompareError(f"analyzer output for {label} '{path}' was not valid JSON ({e}).", 1)


def val(d):
    """Numeric value of a {value: ...} field, or a plain number; None otherwise."""
    if isinstance(d, dict):
        d = d.get("value")
    if isinstance(d, bool) or not isinstance(d, (int, float)):
        return None
    return float(d) if math.isfinite(d) else None


def delta(t, r, unit, method, n=2, **extra):
    d = {"basis": "derived", "unit": unit, "method": method}
    if t is None or r is None:
        d["value"] = None
        d["note"] = extra.pop("missing", "not available: value missing or null in one or both reports")
    else:
        d["value"] = round(t - r, n)
    d["target"] = None if t is None else round(t, n)
    d["reference"] = None if r is None else round(r, n)
    d.update(extra)
    return d


def get(rep, *keys):
    cur = rep
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def compare(target, reference, t_src, r_src):
    T, R = target, reference
    ld_t, ld_r = T.get("loudness") or {}, R.get("loudness") or {}
    loud_missing = None
    if not ld_t or not ld_r:
        loud_missing = "not available: one or both reports have no 'loudness' block (made with Spectral Ear older than 1.5)"

    def lufs(key):
        return val(ld_t.get(key)), val(ld_r.get(key))

    loud = {}
    for key, name, unit in (("integrated_lufs", "integrated_lufs_delta_lu", "LU"),
                            ("max_short_term_lufs", "max_short_term_lufs_delta_lu", "LU"),
                            ("max_momentary_lufs", "max_momentary_lufs_delta_lu", "LU"),
                            ("loudness_range_lu", "loudness_range_lu_delta_lu", "LU"),
                            ("true_peak_dbtp", "true_peak_dbtp_delta_db", "dB")):
        t, r = lufs(key)
        loud[name] = delta(t, r, unit, f"target {key} minus reference {key}",
                           **({"missing": loud_missing} if loud_missing else {}))
    for key, name in (("rms_dbfs", "rms_dbfs_delta_db"), ("sample_peak_dbfs", "sample_peak_dbfs_delta_db"),
                      ("crest_factor_db", "crest_factor_db_delta_db"), ("dynamic_range_db", "dynamic_range_db_delta_db")):
        loud[name] = delta(val(get(T, "feel", key)), val(get(R, "feel", key)), "dB",
                           f"target feel.{key} minus reference feel.{key}", n=1)

    # spectrum
    bt, br = get(T, "spectrum", "band_energy_share", "value") or {}, get(R, "spectrum", "band_energy_share", "value") or {}
    shares = {}
    for k in bt:
        t, r = val(bt.get(k)), val(br.get(k))
        shares[k] = None if t is None or r is None else round((t - r) * 100.0, 2)
    spec = {
        "band_energy_share_delta_pct": {"value": shares, "basis": "derived", "unit": "percentage points",
                                        "method": "(target share minus reference share) x 100, per band"},
        "spectral_centroid_mean_hz_delta_hz": delta(val(get(T, "spectrum", "spectral_centroid_mean_hz")),
                                                    val(get(R, "spectrum", "spectral_centroid_mean_hz")),
                                                    "Hz", "target mean centroid minus reference mean centroid", n=0),
    }
    ct = get(T, "spectrum", "third_octave", "centers_hz")
    lt = get(T, "spectrum", "third_octave", "level_db")
    cr = get(R, "spectrum", "third_octave", "centers_hz")
    lr = get(R, "spectrum", "third_octave", "level_db")
    if ct and lt and cr and lr:
        ref_map = {round(float(c), 1): v for c, v in zip(cr, lr)}
        centers, raw = [], []
        for c, v in zip(ct, lt):
            c = round(float(c), 1)
            if c in ref_map and val(v) is not None and val(ref_map[c]) is not None:
                centers.append(c)
                raw.append(round(float(v) - float(ref_map[c]), 1))
        # loudness-matched: subtract each track's own overall level
        it, ir = val(ld_t.get("integrated_lufs")), val(ld_r.get("integrated_lufs"))
        if it is not None and ir is not None:
            norm_basis, nt, nr = "integrated_lufs", it, ir
        else:
            norm_basis = "feel.rms_dbfs"
            nt, nr = val(get(T, "feel", "rms_dbfs")), val(get(R, "feel", "rms_dbfs"))
        matched = None
        if nt is not None and nr is not None:
            matched = [round(d - (nt - nr), 1) for d in raw]
        order = sorted(range(len(centers)), key=lambda i: -abs(raw[i]))[:5]
        largest = [{"center_hz": centers[i], "delta_db": raw[i],
                    **({"loudness_matched_delta_db": matched[i]} if matched is not None else {})} for i in order]
        m_order = sorted(range(len(centers)), key=lambda i: -abs(matched[i]))[:5] if matched is not None else []
        spec["third_octave_delta_db"] = {
            "basis": "derived", "unit": "dB",
            "method": "per matching 1/3-octave centre: target level_db minus reference level_db (spectrum.third_octave)",
            "centers_hz": centers,
            "delta_db": raw,
            "largest_differences": largest,
            "largest_differences_note": "top 5 bands by absolute raw delta_db (includes any overall level difference)",
            "loudness_matched": {
                "basis": "derived", "unit": "dB",
                "method": (f"delta_db minus (target {norm_basis} minus reference {norm_basis}); removes the overall level "
                           "difference so the tonal balance can be compared on its own"),
                "normalization": norm_basis,
                "normalization_delta": None if nt is None or nr is None else round(nt - nr, 2),
                "delta_db": matched,
                "largest_differences": [{"center_hz": centers[i], "loudness_matched_delta_db": matched[i],
                                         "delta_db": raw[i]} for i in m_order],
            },
        }
        if matched is None:
            spec["third_octave_delta_db"]["loudness_matched"]["note"] = "not available: no overall level in one or both reports"
    else:
        spec["third_octave_delta_db"] = {"basis": "derived", "value": None,
                                         "note": "not available: one or both reports have no 1/3-octave spectrum (Spectral Ear older than 1.4)"}

    # stereo
    stereo = {
        "correlation_delta": delta(val(get(T, "stereo", "lr_correlation")), val(get(R, "stereo", "lr_correlation")),
                                   None, "target L/R correlation minus reference L/R correlation", n=3,
                                   missing="not available: L/R correlation undefined or not reported (e.g. mono) in one or both reports"),
        "side_energy_share_delta_pct": None,
    }
    st_, sr_ = val(get(T, "stereo", "width_side_share")), val(get(R, "stereo", "width_side_share"))
    stereo["side_energy_share_delta_pct"] = delta(None if st_ is None else st_ * 100.0,
                                                  None if sr_ is None else sr_ * 100.0, "percentage points",
                                                  "(target side share minus reference side share) x 100", n=1,
                                                  missing="not available: side share not reported (e.g. mono) in one or both reports")

    # v1.6: per-band stereo correlation
    bct, bcr = get(T, "stereo", "band_correlation"), get(R, "stereo", "band_correlation")
    bcd = {"basis": "derived", "bands": {}}
    if isinstance(bct, dict) and isinstance(bcr, dict) and bct.get("bands") and bcr.get("bands"):
        for name in bct["bands"]:
            if name not in bcr["bands"]:
                continue
            bcd["bands"][name] = {
                "lr_correlation_delta": delta(val(get(bct, "bands", name, "lr_correlation")), val(get(bcr, "bands", name, "lr_correlation")),
                                              None, "target minus reference per-band L/R correlation", n=3,
                                              missing="not available: per-band correlation undefined in one or both reports"),
                "side_energy_share_delta_pct": delta(val(get(bct, "bands", name, "side_energy_share_pct")),
                                                     val(get(bcr, "bands", name, "side_energy_share_pct")),
                                                     "percentage points", "target minus reference per-band side energy share (%)", n=1,
                                                     missing="not available: per-band side share undefined in one or both reports"),
            }
    else:
        bcd["value"] = None
        bcd["note"] = ("not available: one or both reports have no stereo.band_correlation (Spectral Ear older than 1.6)"
                       if not isinstance(bct, dict) or not isinstance(bcr, dict)
                       else "not available: per-band correlation not reported for one or both files (e.g. mono)")
    stereo["band_correlation_delta"] = bcd

    # v1.6: integrity
    igt, igr = T.get("integrity"), R.get("integrity")
    if isinstance(igt, dict) and isinstance(igr, dict):
        integ = {
            "dc_offset_max_abs_delta": delta(val(get(igt, "dc_offset", "max_abs")), val(get(igr, "dc_offset", "max_abs")),
                                             None, "target minus reference max |DC offset| (full scale = 1.0)", n=6),
            "clipped_sample_pct_delta": delta(val(igt.get("clipped_sample_pct")), val(igr.get("clipped_sample_pct")),
                                              "percentage points", "target minus reference clipped sample percentage"),
            "consecutive_clip_runs_delta": delta(val(igt.get("consecutive_clip_runs")), val(igr.get("consecutive_clip_runs")),
                                                 "runs", "target minus reference count of runs of >= 3 consecutive clipped samples", n=0),
            "max_consecutive_clip_samples_delta": delta(val(igt.get("max_consecutive_clip_samples")), val(igr.get("max_consecutive_clip_samples")),
                                                        "samples", "target minus reference longest consecutive clipped run", n=0),
            "headroom_db_delta": delta(val(igt.get("headroom_db")), val(igr.get("headroom_db")),
                                       "dB", "target minus reference headroom below 0 dBTP", n=1),
        }
    else:
        miss = "not available: one or both reports have no 'integrity' block (Spectral Ear older than 1.6)"
        integ = {k: {"value": None, "basis": "derived", "note": miss} for k in (
            "dc_offset_max_abs_delta", "clipped_sample_pct_delta", "consecutive_clip_runs_delta",
            "max_consecutive_clip_samples_delta", "headroom_db_delta")}

    # v1.6: peaks listed per report (not differenced)
    def peaks_of(rep):
        pk = get(rep, "spectrum", "peaks")
        if not isinstance(pk, dict):
            return {"value": None, "note": "not available: report has no spectrum.peaks (Spectral Ear older than 1.6)"}
        return {"basis": "estimate", "value": [{"center_hz": g.get("center_hz"), "height_db": g.get("height_db")}
                                               for g in (pk.get("value") or [])]}
    spec["peaks"] = {"target": peaks_of(T), "reference": peaks_of(R),
                     "note": "1/3-octave peaks/resonances (>= 6 dB above neighbouring bands) reported by each analyzer run; listed, not differenced"}

    # rhythm
    def tempo(rep):
        tp = get(rep, "transients", "tempo") or {}
        v = val(tp)
        conf = tp.get("confidence")
        if v is None:
            return None, "no tempo estimate"
        if conf not in ("high", "medium"):
            return None, f"tempo confidence {conf}"
        return v, conf
    tt, tc = tempo(T)
    rt, rc = tempo(R)
    if tt is not None and rt is not None:
        tempo_d = delta(tt, rt, "BPM", "target tempo estimate minus reference tempo estimate", n=1)
        tempo_d["target_confidence"], tempo_d["reference_confidence"] = tc, rc
        tempo_d["note"] = "both are estimates; half/double-time readings cannot be ruled out"
    else:
        tempo_d = {"value": None, "basis": "derived", "unit": "BPM",
                   "note": f"not available: target {tc}; reference {rc} (reported only when both estimates have high or medium confidence)"}
    rhythm = {
        "tempo_bpm_delta": tempo_d,
        "onset_density_delta": delta(val(get(T, "transients", "onset_density_mean_per_s")),
                                     val(get(R, "transients", "onset_density_mean_per_s")),
                                     "onsets/s", "target mean onset density minus reference mean onset density"),
    }

    # v1.7.0: harmonic/percussive split (optional; older reports have no hpss block)
    hpt, hpr = T.get("hpss"), R.get("hpss")
    if isinstance(hpt, dict) and isinstance(hpr, dict):
        hpss = {
            "harmonic_share_pct_delta": delta(val(hpt.get("harmonic_share_pct")), val(hpr.get("harmonic_share_pct")),
                                              "percentage points", "target minus reference harmonic energy share (%)", n=2),
            "percussive_share_pct_delta": delta(val(hpt.get("percussive_share_pct")), val(hpr.get("percussive_share_pct")),
                                                "percentage points", "target minus reference percussive energy share (%)", n=2),
            "residual_share_pct_delta": delta(val(hpt.get("residual_share_pct")), val(hpr.get("residual_share_pct")),
                                              "percentage points", "target minus reference residual energy share (%)", n=2),
            "hpr_db_delta": delta(val(hpt.get("hpr_db")), val(hpr.get("hpr_db")),
                                   "dB", "target minus reference harmonic-to-percussive ratio (dB)", n=2,
                                   missing="not available: harmonic-to-percussive ratio undefined or missing in one or both reports"),
        }
    else:
        miss = "not available: one or both reports have no 'hpss' block (Spectral Ear older than 1.7.0)"
        hpss = {k: {"value": None, "basis": "derived", "note": miss} for k in (
            "harmonic_share_pct_delta", "percussive_share_pct_delta", "residual_share_pct_delta", "hpr_db_delta")}

    return {
        "schema": "spectral_ear_compare_v1",
        "tool": TOOL_VERSION,
        "convention": "delta = target - reference; positive means the target's value is higher than the reference's",
        "basis_legend": {"derived": "difference of values from the two Spectral Ear reports",
                         "measured": "computed from samples (in the source reports)",
                         "estimate": "algorithmic guess (in the source reports)"},
        "target": {"name": get(T, "file", "name"), "source": t_src, "analyzer": T.get("tool"),
                   "duration_s": val(get(T, "file", "duration_s"))},
        "reference": {"name": get(R, "file", "name"), "source": r_src, "analyzer": R.get("tool"),
                      "duration_s": val(get(R, "file", "duration_s"))},
        "loudness": loud,
        "spectrum": spec,
        "stereo": stereo,
        "integrity": integ,
        "rhythm": rhythm,
        "hpss": hpss,
        "interpretation": {"basis": "interpretation", "note": "Not produced. This tool reports numeric differences only."},
    }


def _f(d, unit=""):
    if not isinstance(d, dict) or d.get("value") is None:
        why = d.get("note", "undefined") if isinstance(d, dict) else "undefined"
        return f"n/a ({why})"
    v = d["value"]
    sign = "+" if v > 0 else ""
    tr = ""
    if d.get("target") is not None and d.get("reference") is not None:
        tr = f"  (target {d['target']}, reference {d['reference']})"
    return f"{sign}{v}{(' ' + unit) if unit else ''}{tr}"


def text_report(c):
    L = []
    L.append(f"SPECTRAL EAR A-B COMPARISON: target {c['target']['name']} vs reference {c['reference']['name']}")
    L.append("Convention: delta = target - reference (+ means the target is higher). All deltas [derived].")
    L.append("")
    L.append("LOUDNESS AND LEVEL")
    names = [("integrated_lufs_delta_lu", "Integrated loudness", "LU"),
             ("max_short_term_lufs_delta_lu", "Max short-term loudness", "LU"),
             ("max_momentary_lufs_delta_lu", "Max momentary loudness", "LU"),
             ("loudness_range_lu_delta_lu", "Loudness range", "LU"),
             ("true_peak_dbtp_delta_db", "True peak", "dB"),
             ("sample_peak_dbfs_delta_db", "Sample peak", "dB"),
             ("rms_dbfs_delta_db", "RMS", "dB"),
             ("crest_factor_db_delta_db", "Crest factor", "dB"),
             ("dynamic_range_db_delta_db", "Dynamic range (P95-P10)", "dB")]
    for k, lab, u in names:
        L.append(f"  {lab}: {_f(c['loudness'][k], u)}")
    L.append("")
    sp = c["spectrum"]
    L.append("SPECTRUM")
    sh = sp["band_energy_share_delta_pct"]["value"]
    L.append("  Band energy share (percentage points): " + ", ".join(
        f"{k} {'+' if v > 0 else ''}{v}" if v is not None else f"{k} n/a" for k, v in sh.items()))
    L.append(f"  Spectral centroid: {_f(sp['spectral_centroid_mean_hz_delta_hz'], 'Hz')}")
    t3 = sp["third_octave_delta_db"]
    if t3.get("centers_hz"):
        lm = t3["loudness_matched"]
        L.append("  Largest 1/3-octave differences (raw, includes overall level): " + "; ".join(
            f"{d['center_hz']:g} Hz {'+' if d['delta_db'] > 0 else ''}{d['delta_db']} dB" for d in t3["largest_differences"]))
        if lm.get("delta_db") is not None:
            L.append(f"  Largest 1/3-octave differences (loudness-matched, normalized by {lm['normalization']}): " + "; ".join(
                f"{d['center_hz']:g} Hz {'+' if d['loudness_matched_delta_db'] > 0 else ''}{d['loudness_matched_delta_db']} dB"
                for d in lm["largest_differences"]))
        L.append("  1/3-octave table (centre Hz: raw delta dB / loudness-matched delta dB):")
        md = lm.get("delta_db") or [None] * len(t3["centers_hz"])
        row = [f"{chz:g}: {'+' if dd > 0 else ''}{dd}/" + ("n/a" if mm is None else f"{'+' if mm > 0 else ''}{mm}")
               for chz, dd, mm in zip(t3["centers_hz"], t3["delta_db"], md)]
        for i in range(0, len(row), 6):
            L.append("    " + " | ".join(row[i:i + 6]))
    else:
        L.append(f"  1/3-octave: n/a ({t3.get('note', 'undefined')})")
    L.append("")
    L.append("STEREO")
    L.append(f"  L/R correlation: {_f(c['stereo']['correlation_delta'])}")
    L.append(f"  Side energy share: {_f(c['stereo']['side_energy_share_delta_pct'], 'percentage points')}")
    bcd = c["stereo"].get("band_correlation_delta")
    if bcd:
        if bcd.get("bands"):
            L.append("  Per band (L/R correlation delta / side share delta): " + ", ".join(
                f"{k} {_f(v['lr_correlation_delta']).split('  (')[0]} / {_f(v['side_energy_share_delta_pct'], 'pp').split('  (')[0]}"
                for k, v in bcd["bands"].items()))
        else:
            L.append(f"  Per band: n/a ({bcd.get('note', 'undefined')})")
    L.append("")
    ig = c.get("integrity")
    if ig:
        L.append("INTEGRITY")
        L.append(f"  Max |DC offset|: {_f(ig['dc_offset_max_abs_delta'])}")
        L.append(f"  Clipped samples: {_f(ig['clipped_sample_pct_delta'], 'percentage points')}")
        L.append(f"  Consecutive clip runs: {_f(ig['consecutive_clip_runs_delta'], 'runs')}")
        L.append(f"  Longest clip run: {_f(ig['max_consecutive_clip_samples_delta'], 'samples')}")
        L.append(f"  Headroom below 0 dBTP: {_f(ig['headroom_db_delta'], 'dB')}")
        L.append("")
    pk = c["spectrum"].get("peaks")
    if pk:
        def pl(d):
            if d.get("value") is None:
                return f"n/a ({d.get('note', 'undefined')})"
            return "; ".join(f"{g['center_hz']:g} Hz +{g['height_db']} dB" for g in d["value"]) or "none"
        L.append("1/3-OCTAVE PEAKS / RESONANCES [estimate, from each report]")
        L.append(f"  Target: {pl(pk['target'])}")
        L.append(f"  Reference: {pl(pk['reference'])}")
        L.append("")
    L.append("")
    L.append("RHYTHM")
    L.append(f"  Tempo [from estimates]: {_f(c['rhythm']['tempo_bpm_delta'], 'BPM')}")
    L.append(f"  Onset density: {_f(c['rhythm']['onset_density_delta'], 'onsets/s')}")
    L.append("")
    if "hpss" in c:
        h = c["hpss"]
        L.append("HARMONIC / PERCUSSIVE [derived, HPSS]")
        L.append(f"  Harmonic share: {_f(h['harmonic_share_pct_delta'], 'pp')}")
        L.append(f"  Percussive share: {_f(h['percussive_share_pct_delta'], 'pp')}")
        L.append(f"  Residual share: {_f(h['residual_share_pct_delta'], 'pp')}")
        L.append(f"  H/P ratio: {_f(h['hpr_db_delta'], 'dB')}")
        L.append("")
    L.append("Interpretation: none. This comparison reports numeric differences only.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="A-B comparison of two tracks or two Spectral Ear JSON reports (delta = target - reference).")
    ap.add_argument("target", help="target: audio file or Spectral Ear JSON report")
    ap.add_argument("reference", help="reference: audio file or Spectral Ear JSON report")
    ap.add_argument("--format", choices=["text", "json", "both"], default="both")
    ap.add_argument("--json-out", help="also write comparison JSON to this file")
    ap.add_argument("--text-out", help="also write text summary to this file")
    a = ap.parse_args()
    try:
        T, ts = load_report(a.target, "target")
        R, rs = load_report(a.reference, "reference")
        c = compare(T, R, ts, rs)
        txt = text_report(c)
        js = json.dumps(c, indent=2, allow_nan=False)
    except CompareError as e:
        fail(str(e), e.code)
    except Exception as e:
        fail(f"internal error during comparison: {e.__class__.__name__}: {e}", 1)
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
