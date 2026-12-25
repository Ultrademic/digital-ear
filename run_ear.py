#!/usr/bin/env python3
"""Thin wrapper around analyze.py (Spectral Ear, vendored unmodified).

Adds a duration guard BEFORE the full decode so very long files are rejected cheaply.
Usage: run_ear.py FILE [--max-duration-s N]
Prints the JSON report on stdout. Exit codes are analyze.py's, plus 6 = too long.
"""
import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))


def probe_duration(path):
    try:
        import soundfile as sf
        return float(sf.info(path).duration)
    except Exception:
        pass
    try:
        import librosa
        return float(librosa.get_duration(path=path))
    except Exception:
        return None


def main():
    args = sys.argv[1:]
    if not args:
        print("ERROR: no input file given.", file=sys.stderr)
        sys.exit(2)
    path = args[0]
    max_s = None
    if "--max-duration-s" in args:
        try:
            max_s = float(args[args.index("--max-duration-s") + 1])
        except Exception:
            max_s = None
    if max_s and os.path.isfile(path):
        d = probe_duration(path)
        if d is not None and d > max_s:
            print("ERROR: track is %.0f s, limit is %.0f s." % (d, max_s), file=sys.stderr)
            sys.exit(6)
    sys.argv = [os.path.join(here, "analyze.py"), path, "--format", "json"]
    runpy.run_path(os.path.join(here, "analyze.py"), run_name="__main__")


if __name__ == "__main__":
    main()
