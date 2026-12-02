# Digital Ear (Spectral Ear)

A measured-only audio analyzer. It turns a track into a labeled report of what can actually be computed from the samples — not a mood, genre, or listening judgment.

The analyzer has four layers:

- **Spectrum** — band energy, centroid, rolloff
- **Transients** — onsets and an estimated tempo (method named)
- **Stereo depth** — L/R correlation, side/mid width, balance (whole-mix only)
- **Feel** — RMS, sample peak, crest, short-term dynamic range, clipping fraction (sample peak only, not LUFS)

Every value is labeled as one of:

- **measured** — computed directly from the decoded samples
- **estimate** — an algorithm's best guess; the method is always named (for example Krumhansl–Schmuckler for key, or `librosa.beat.beat_track` for tempo)
- **setting** — a window length, threshold, or rule chosen by the tool
- **not produced** — mood and genre are never inferred

If a library is missing, the file cannot be decoded, or the audio is empty, silent, or too short, the tool **fails loudly**: non-zero exit, an error on stderr, and nothing on stdout. It never fills in a guess to look complete.

## Install

Python 3.10+ is recommended. A virtual environment is a good idea:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For mp3, m4a/aac, and some other compressed formats, install [ffmpeg](https://ffmpeg.org/) and keep it on your `PATH`. WAV, FLAC, and other formats supported by libsndfile work without it.

## Usage

```bash
python analyze.py TRACK --format text
python analyze.py TRACK --json-out out.json --text-out out.txt
python analyze.py TRACK --format json
```

`--format` may be `text`, `json`, or `both` (the default: a text report, then the JSON). Exit codes: `2` bad input path, `3` missing dependency, `4` decode failure, `5` empty, silent, or too-short audio, `1` unexpected internal error.

A synthetic stereo test tone (20 seconds, quiet 220 Hz then louder tones with 120 BPM clicks) can be generated and analyzed like this:

```bash
python tests/make_test_wav.py examples/test_synth.wav
python analyze.py examples/test_synth.wav --format text --json-out examples/test_synth.json
```

### Loop-seam checker

`loop_seam.py` is a companion tool in the same measured-only family. It compares the last and first stretch of a file around the wrap point a looper would use, and reports level, brightness, wrap-jump, and near-silence at the edges. It does not decide whether a loop is musically the right place to repeat.

```bash
python loop_seam.py TRACK --format text --json-out seam.json
python loop_seam.py --dir some/folder --summary-out seams.md
```

## Output format

JSON is tagged with `schema: spectral_ear_measured_v1` and a `basis_legend`. Top-level sections:

| Section | What it holds |
| --- | --- |
| `file` | basename, duration, native and analysis sample rates, channel count, decoder |
| `timeline` | estimated section boundaries (method named), per-section spectrum / transients / stereo, and a fixed-window energy curve |
| `spectrum` | mean centroid and 85% rolloff, energy share in sub-bass / low / mid / high-mid / air |
| `transients` | onset count and density, tempo estimate with confidence notes |
| `stereo` | mono or stereo mode, L/R correlation, side-share width, L−R balance |
| `feel` | RMS, sample peak, crest, short-term dynamic range, clipped-sample fraction |
| `harmony` | key estimate when one is produced, with correlations and a confidence note |
| `interpretation` | `mood` and `genre` are always `null` |

A text report starts like this (numbers from the synthetic test tone above):

```
SPECTRAL EAR REPORT: test_synth.wav
20.0 s | 2 ch | 44100 Hz | all values [measured] unless tagged [estimate]

TIMELINE (sections)
  boundaries [estimate, ...method named...]
  1.    0.00-   8.00 s | ...
```

Every numeric or null leaf in the JSON sits under a dict that carries a `basis` key. `tests/check_basis.py` walks a report and lists any unlabeled values.

## Tests

Tests generate synthetic tones on the fly. No commercial or unreleased tracks are included.

```bash
python -m unittest discover -s tests -v
```

`tests/empty.wav` (0 bytes), `tests/fake.mp3`, and `tests/notaudio.txt` are tiny invalid-input fixtures. Everything else is written to `tests/_generated/` at runtime.

## Known limits

- Tempo may read half or double the intended beat.
- Key is unreliable on sparse or single-pitch material, and is always an estimate.
- Loudness is sample peak and RMS, not LUFS or true-peak.
- Stereo figures describe the whole mix, not individual sources.
- Section labels are by order and loudness only, not by musical function.

## Honest listening with Suno or banger

Digital Ear is a good first pass when you want to listen to a generated take without inflating it. Point the analyzer at the audio, then treat measured values as measured, and estimates as estimates with their method attached. It will not tell you whether a hook is catchy. That call stays with a human listener. The same pass can sit beside a Suno workflow or a songwriting skill such as banger: generate, measure, then decide.

## Credits

An Ultrademic Studios project, created and directed by Miri (@Ultrademic). Analyzer written by Lyra.

## License

MIT — see [LICENSE](LICENSE).
