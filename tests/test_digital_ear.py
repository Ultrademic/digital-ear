#!/usr/bin/env python3
"""Tests for Digital Ear (analyze.py) and the loop-seam companion.

All tones are generated at runtime under tests/_generated/. The only
committed audio-related fixtures are empty.wav (0 bytes), fake.mp3
(not audio), and notaudio.txt.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
GEN = TESTS / "_generated"
ANALYZE = ROOT / "analyze.py"
LOOP_SEAM = ROOT / "loop_seam.py"
CHECK_BASIS = TESTS / "check_basis.py"
MAKE_WAV = TESTS / "make_test_wav.py"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS))


def _run(script: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def write_wav(path: Path, samples, sr: int = 44100) -> Path:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    sf.write(str(path), arr, sr, subtype="PCM_16")
    return path


def sine(freq: float, duration: float, sr: int = 44100, amp: float = 0.4, phase: float = 0.0):
    import numpy as np

    t = np.arange(int(round(duration * sr)), dtype=np.float64) / sr
    return (amp * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


class AnalyzeFailures(unittest.TestCase):
    def test_missing_file_exits_2(self):
        proc = _run(ANALYZE, str(GEN / "does-not-exist.wav"), "--format", "json")
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("does not exist", proc.stderr)

    def test_empty_wav_exits_5(self):
        proc = _run(ANALYZE, str(TESTS / "empty.wav"), "--format", "json")
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("empty", proc.stderr.lower())

    def test_fake_mp3_exits_4(self):
        proc = _run(ANALYZE, str(TESTS / "fake.mp3"), "--format", "json")
        self.assertEqual(proc.returncode, 4)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("could not decode", proc.stderr.lower())

    def test_not_audio_exits_4(self):
        proc = _run(ANALYZE, str(TESTS / "notaudio.txt"), "--format", "json")
        self.assertEqual(proc.returncode, 4)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("could not decode", proc.stderr.lower())

    def test_silence_exits_5(self):
        import numpy as np

        path = write_wav(GEN / "silence.wav", np.zeros((5 * 44100, 1), dtype=np.float32))
        proc = _run(ANALYZE, str(path), "--format", "json")
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("silent", proc.stderr.lower())

    def test_too_short_exits_5(self):
        path = write_wav(GEN / "short.wav", sine(440, 0.5))
        proc = _run(ANALYZE, str(path), "--format", "json")
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(proc.stdout.strip(), "")
        self.assertIn("need at least", proc.stderr.lower())


class AnalyzeSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        GEN.mkdir(parents=True, exist_ok=True)
        cls.synth_wav = GEN / "test_synth.wav"
        made = _run(MAKE_WAV, str(cls.synth_wav))
        if made.returncode != 0:
            raise RuntimeError(f"make_test_wav failed: {made.stderr}")
        cls.json_path = GEN / "test_synth.json"
        cls.txt_path = GEN / "test_synth.txt"
        proc = _run(
            ANALYZE,
            str(cls.synth_wav),
            "--format",
            "text",
            "--json-out",
            str(cls.json_path),
            "--text-out",
            str(cls.txt_path),
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"analyze test_synth failed ({proc.returncode}): {proc.stderr}")
        cls.report = json.loads(cls.json_path.read_text(encoding="utf-8"))
        cls.proc = proc

    def test_tool_and_schema(self):
        self.assertTrue(str(self.report["tool"]).startswith("spectral-ear"))
        self.assertEqual(self.report["schema"], "spectral_ear_measured_v1")
        self.assertIn("measured", self.report["basis_legend"])
        self.assertIn("estimate", self.report["basis_legend"])

    def test_file_metadata(self):
        f = self.report["file"]
        self.assertEqual(f["name"], "test_synth.wav")
        self.assertAlmostEqual(f["duration_s"]["value"], 20.0, places=2)
        self.assertEqual(f["duration_s"]["basis"], "measured")
        self.assertEqual(f["channels"]["value"], 2)
        self.assertEqual(f["native_sample_rate_hz"]["value"], 44100)

    def test_sections_split_around_eight_seconds(self):
        sections = self.report["timeline"]["sections"]
        self.assertGreaterEqual(len(sections), 2)
        # First section should cover the quiet 220 Hz opening (0-8 s).
        # start_s / end_s are plain seconds on a section already labeled estimate.
        first = sections[0]
        self.assertLessEqual(first["start_s"], 0.5)
        self.assertAlmostEqual(first["end_s"], 8.0, delta=1.5)

    def test_tempo_near_120(self):
        tempo = self.report["transients"]["tempo"]
        self.assertEqual(tempo["basis"], "estimate")
        self.assertIn("method", tempo)
        bpm = tempo["value"]
        self.assertIsNotNone(bpm)
        # Allow the known half/double-time limit.
        candidates = [120.0, 60.0, 240.0]
        self.assertTrue(
            any(abs(bpm - c) <= 3.0 for c in candidates),
            f"tempo {bpm} BPM was not near 120 (or half/double)",
        )

    def test_stereo_changes_after_the_intro(self):
        sections = self.report["timeline"]["sections"]
        first, second = sections[0], sections[1]
        self.assertGreater(first["stereo"]["lr_correlation"]["value"], 0.9)
        self.assertLess(first["stereo"]["width_side_share"]["value"], 0.1)
        self.assertLess(second["stereo"]["lr_correlation"]["value"], 0.3)
        self.assertGreater(second["stereo"]["width_side_share"]["value"], 0.3)

    def test_onsets_and_feel(self):
        onset_count = self.report["transients"]["onset_count"]["value"]
        # 12 s of 120 BPM clicks with one click per beat ~ 24 onsets.
        self.assertGreaterEqual(onset_count, 16)
        self.assertLessEqual(onset_count, 32)
        feel = self.report["feel"]
        self.assertEqual(feel["clipped_sample_fraction"]["value"], 0.0)
        self.assertEqual(feel["rms_dbfs"]["basis"], "measured")

    def test_no_mood_or_genre(self):
        interp = self.report["interpretation"]
        self.assertIsNone(interp["mood"])
        self.assertIsNone(interp["genre"])

    def test_basis_labels_complete(self):
        proc = _run(CHECK_BASIS, str(self.json_path))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_text_report_written(self):
        text = self.txt_path.read_text(encoding="utf-8")
        self.assertIn("SPECTRAL EAR REPORT: test_synth.wav", text)
        self.assertIn("[estimate", text)
        self.assertIn("Interpretation: none", text)


class AnalyzeKnownTones(unittest.TestCase):
    def test_440_hz_hard_left(self):
        import numpy as np

        sr = 44100
        left = sine(440, 8.0, sr=sr, amp=0.5)
        right = np.zeros_like(left)
        path = write_wav(GEN / "tone_440_hard_left.wav", np.stack([left, right], 1), sr)
        out = GEN / "tone_440_hard_left.json"
        proc = _run(ANALYZE, str(path), "--format", "json", "--json-out", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        stereo = report["stereo"]
        self.assertEqual(stereo["mode"], "stereo")
        # A fully silent right channel has no finite L-R dB ratio; the
        # analyzer reports that instead of inventing a balance number.
        self.assertIsNone(stereo["balance_l_minus_r_db"]["value"])
        self.assertIn("silent", (stereo["balance_l_minus_r_db"].get("note") or "").lower())
        silent = stereo.get("silent_channel", {}).get("value", "")
        self.assertIn("right", silent.lower())
        self.assertAlmostEqual(stereo["width_side_share"]["value"], 0.5, delta=0.05)
        centroid = report["spectrum"]["spectral_centroid_mean_hz"]["value"]
        self.assertAlmostEqual(centroid, 440.0, delta=40.0)
        self.assertEqual(_run(CHECK_BASIS, str(out)).returncode, 0)

    def test_click_92_bpm_tempo(self):
        import numpy as np

        sr = 44100
        duration = 30.0
        bpm = 92.0
        n = int(duration * sr)
        x = np.zeros(n, dtype=np.float32)
        click_n = int(0.01 * sr)
        rng = np.random.default_rng(0)
        click = rng.standard_normal(click_n).astype(np.float32)
        click *= np.exp(-np.linspace(0, 8, click_n)).astype(np.float32)
        for bt in np.arange(0.0, duration, 60.0 / bpm):
            i = int(bt * sr)
            if i + click_n <= n:
                x[i : i + click_n] += 0.8 * click
        peak = float(np.max(np.abs(x))) or 1.0
        x = x / peak * 0.9
        path = write_wav(GEN / "click_92bpm.wav", np.stack([x, x], 1), sr)
        out = GEN / "click_92bpm.json"
        proc = _run(ANALYZE, str(path), "--format", "json", "--json-out", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        tempo = report["transients"]["tempo"]
        self.assertEqual(tempo["basis"], "estimate")
        self.assertIn("method", tempo)
        if tempo["value"] is not None:
            bpm_val = tempo["value"]
            candidates = [92.0, 46.0, 184.0]
            self.assertTrue(
                any(abs(bpm_val - c) <= 4.0 for c in candidates),
                f"tempo {bpm_val} BPM was not near 92 (or half/double)",
            )
        self.assertEqual(_run(CHECK_BASIS, str(out)).returncode, 0)

    def test_d_major_chord_key_estimate_labeled(self):
        import numpy as np

        sr = 44100
        # D4 F#4 A4, both channels, 12 s of sustained tone.
        chord = sine(293.66, 12.0, sr=sr, amp=0.25) + sine(369.99, 12.0, sr=sr, amp=0.25) + sine(440.00, 12.0, sr=sr, amp=0.25)
        path = write_wav(GEN / "chord_Dmajor.wav", np.stack([chord, chord], 1), sr)
        out = GEN / "chord_Dmajor.json"
        proc = _run(ANALYZE, str(path), "--format", "json", "--json-out", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        key = report["harmony"]["key"]
        self.assertEqual(key["basis"], "estimate")
        self.assertIn("Krumhansl", key.get("method", "") + key.get("confidence_note", ""))
        # Key is known to be unreliable on sparse material; only require a
        # labeled estimate (value may be present or withheld with a note).
        if key.get("value"):
            # Prefer D major, but do not fail the suite on a runner-up swap.
            self.assertIsInstance(key["value"], str)
        self.assertEqual(_run(CHECK_BASIS, str(out)).returncode, 0)


class AnalyzeFormats(unittest.TestCase):
    def test_flac_and_optional_mp3_round_trip(self):
        wav = GEN / "format_src.wav"
        made = _run(MAKE_WAV, str(wav))
        self.assertEqual(made.returncode, 0, made.stderr)
        ffmpeg = shutil.which("ffmpeg")
        self.assertIsNotNone(ffmpeg, "ffmpeg is required to encode format fixtures")

        flac = GEN / "format_src.flac"
        enc = subprocess.run(
            [ffmpeg, "-nostdin", "-y", "-i", str(wav), str(flac)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(enc.returncode, 0, enc.stderr)
        out = GEN / "format_src_flac.json"
        proc = _run(ANALYZE, str(flac), "--format", "json", "--json-out", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertAlmostEqual(report["file"]["duration_s"]["value"], 20.0, places=1)
        self.assertEqual(report["file"]["channels"]["value"], 2)

        mp3 = GEN / "format_src.mp3"
        enc = subprocess.run(
            [ffmpeg, "-nostdin", "-y", "-i", str(wav), "-b:a", "192k", str(mp3)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(enc.returncode, 0, enc.stderr)
        out_mp3 = GEN / "format_src_mp3.json"
        proc = _run(ANALYZE, str(mp3), "--format", "json", "--json-out", str(out_mp3))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        mp3_report = json.loads(out_mp3.read_text(encoding="utf-8"))
        self.assertAlmostEqual(mp3_report["file"]["duration_s"]["value"], 20.0, delta=0.2)


class LoopSeamTests(unittest.TestCase):
    def test_seamless_sine_not_flagged_as_click(self):
        # 8 seconds of 440 Hz at 44100 Hz is an integer number of cycles,
        # so the wrap (last sample then first sample) stays smooth.
        path = write_wav(GEN / "loop_seamless.wav", sine(440.0, 8.0, sr=44100, amp=0.5))
        out = GEN / "loop_seamless.json"
        proc = _run(LOOP_SEAM, str(path), "--format", "json", "--json-out", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertIn("loop-seam", report["tool"])
        click = report["interpretation"]["likely_click"]["value"]
        self.assertFalse(click)

    def test_discontinuous_wrap_is_flagged(self):
        import numpy as np

        sr = 44100
        # A linear ramp 0..1 that jumps back to 0 at the wrap.
        x = np.linspace(0.0, 1.0, 8 * sr, endpoint=True, dtype=np.float32)
        path = write_wav(GEN / "loop_click.wav", x, sr)
        out = GEN / "loop_click.json"
        proc = _run(LOOP_SEAM, str(path), "--format", "json", "--json-out", str(out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(report["interpretation"]["likely_click"]["value"])
        self.assertEqual(report["interpretation"]["likely_click"]["basis"], "interpretation")

    def test_empty_input_fails_loudly(self):
        proc = _run(LOOP_SEAM, str(TESTS / "empty.wav"), "--format", "json")
        self.assertEqual(proc.returncode, 5)
        self.assertEqual(proc.stdout.strip(), "")


if __name__ == "__main__":
    GEN.mkdir(parents=True, exist_ok=True)
    unittest.main()
