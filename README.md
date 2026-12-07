# audiodelta

**audiodelta** is a command-line tool and Python library for comparing two audio files: mixes vs. masters, radio edits vs. extended versions, or bounce revisions. It checks loudness, true peaks, stereo phase, spectral balance, and shared musical sections, then outputs a console summary or an interactive HTML report.

---

## Features

- **Loudness & Dynamics:** Integrated loudness (`LUFS`) and loudness range (`LRA`) per ITU-R BS.1770-4 via `pyloudnorm`, sample peak (`dBFS`), 4x oversampled polyphase true peak (`dBTP`) with inter-sample overshoot warnings (2x resampling above 96 kHz), and crest factor.
- **4-Band Spectral Balance:** Compares relative energy across Sub/Bass (`20-250 Hz`), Low-Mid (`250-1000 Hz`), High-Mid (`1-5 kHz`), and Air (`5-20 kHz`) using discrete-channel Welch PSD to avoid mono sum cancellations.
- **Stereo & Mono Compatibility:** Measures global and 100 ms sliding-window phase correlation, out-of-phase window percentage, Mid/Side ratio, and mono fold-down power loss. Falls back to the stronger channel for feature extraction if severe cancellation is detected.
- **Section & Sample Matching:** Finds shared musical passages using CQT chroma and CMVN MFCC features, handles tempo changes (including half-time and double-time edits), merges adjacent fragments, and reports sections cut from Song A or added in Song B.
- **Console & HTML Reports:** Offers concise (`simple`) and engineering-focused (`precise`) wording in the terminal, plus a self-contained HTML report with collapsible sections, light/dark themes, loudness meters, and an interactive arrangement timeline.
- **Parallel Execution:** Processes both tracks and independent DSP stages concurrently across available CPU cores.

---

## Screenshots

![Screenshot 1](screenshots/Screenshot-1.png)

![Screenshot 2](screenshots/Screenshot-2.png)
---

## Setup

### Requirements
- Python 3.8 or higher
- `libsndfile` (required by `soundfile`):
  - **macOS:** `brew install libsndfile`
  - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y libsndfile1`
  - **Windows:** Bundled with the Python wheel

### Virtual Environment & Dependencies

```bash
# Create virtual environment
python3 -m venv venv          # macOS / Linux
py -3 -m venv venv            # Windows

# Activate it
source venv/bin/activate      # macOS / Linux (bash/zsh)
venv\Scripts\activate.bat     # Windows (cmd)
venv\Scripts\Activate.ps1     # Windows (PowerShell)

# Install packages
pip install --upgrade pip setuptools wheel
pip install numpy scipy librosa soundfile pyloudnorm pytest
```

---

## CLI Usage

```bash
python main.py <song_a> <song_b> [options]
```

- `song_a`: Reference track (e.g. Mix v1, Original, Radio Edit)
- `song_b`: Target track (e.g. Master, Extended Mix, Club VIP)

### Options

| Option | Short | Type | Default | Description |
|---|---|---|---|---|
| `--mode` | `-m` | `simple` \| `precise` | `precise` | Wording style for report output. |
| `--min-len` | | `float` | `3.0` | Minimum matched snippet length in seconds. |
| `--threshold` | | `float` | `0.72` | Similarity threshold for alignment (`0.0-1.0`). |
| `--no-tempo-rescale` | | `flag` | `False` | Disable automatic tempo-ratio scaling during matching. |
| `--no-progress` | | `flag` | `False` | Hide progress bars and status lines. |
| `--no-color` | | `flag` | `False` | Disable ANSI colors in console output. |
| `--html` | | `Path` | `None` | Write an interactive HTML report to this path. |
| `--open-html` | | `flag` | `False` | Open the generated HTML report in your browser. |
| `--help` | `-h` | | | Show help message and exit. |

---

## Examples

### Mastering QA (`precise` mode)

```bash
python main.py mixes/track_mix_v1.wav masters/track_master_v1.wav --mode precise
```

```text
[SONG A] track_mix_v1.wav
  Duration:         03:30.00 (210.00 s)
  Channel Format:   Stereo (2 ch)
  Estimated BPM:    126.0
  Estimated Key:    D min
  Loudness (LUFS):  -18.4 LUFS        | LRA: 8.2 LU
  Sample Peak:      -2.10 dBFS        | True Peak: -1.85 dBTP
  Dynamic Punch:    14.20 dB Crest Factor (True Peak / RMS)
  Stereo Field:     Global Corr: +0.94 | M/S Energy Ratio: -15.1 dB
  Phase Stability:  Min Window:  +0.71 | Negative Windows: 0.0%
  4-Band Relative Power:
    * Sub/Bass (20-250 Hz)    : -5.8 dB
    * Low-Mid (250-1000 Hz)   : -4.9 dB
    * High-Mid (1-5 kHz)      : -7.6 dB
    * Air (5-20 kHz)          : -11.2 dB

[SONG B] track_master_v1.wav
  Duration:         03:30.00 (210.00 s)
  Channel Format:   Stereo (2 ch)
  Estimated BPM:    126.0
  Estimated Key:    D min
  Loudness (LUFS):  -9.1 LUFS         | LRA: 4.8 LU
  Sample Peak:      0.00 dBFS         | True Peak: +0.42 dBTP
  Dynamic Punch:    8.90 dB Crest Factor (True Peak / RMS)
  Stereo Field:     Global Corr: +0.89 | M/S Energy Ratio: -12.4 dB
  Phase Stability:  Min Window:  +0.55 | Negative Windows: 0.0%
  4-Band Relative Power:
    * Sub/Bass (20-250 Hz)    : -5.2 dB
    * Low-Mid (250-1000 Hz)   : -5.1 dB
    * High-Mid (1-5 kHz)      : -7.0 dB
    * Air (5-20 kHz)          : -10.1 dB

=================================================================
MIX AND MASTERING AUDIT (Song B vs. Song A)
=================================================================
  Loudness:         Song B is +9.3 LU (Louder)
  Loudness Range:   Song B is -3.4 LU (More compressed)
  Dynamic Punch:    -5.3 dB Crest Factor (More limited/compressed)
  Sample Peak:      Song B is 0.00 dBFS (Delta: +2.10 dBFS)
  True Peak:        Song B is +0.42 dBTP (Delta: +2.27 dBTP)
  [WARNING] Inter-sample true-peak overshoot detected (> 0.0 dBTP). Risk of DAC/lossy clipping.

  Stereo Correlation: +0.89 (Worst Window: +0.55)
  Stereo Width:     Side/Mid energy changed by +2.7 dB (Wider)

  4-Band Spectral Balance Shift (Relative Share):
    * Sub/Bass (20-250 Hz)    : +0.6 dB [Boosted]
    * Low-Mid (250-1000 Hz)   : -0.2 dB [Even]
    * High-Mid (1-5 kHz)      : +0.6 dB [Boosted]
    * Air (5-20 kHz)          : +1.1 dB [Boosted]

=================================================================
SHARED SNIPPETS AND SAMPLES
=================================================================
Song A Location   Song B Location   Duration  Composite  Harmonic  Timbral
---------------------------------------------------------------------------
00:00.00-03:30.00 00:00.00-03:30.00 210.0 s   98.2%      99.1%     95.4%

-----------------------------------------------------------------
STRUCTURAL EDIT AUDIT (Verified Bipartite Allocation)
-----------------------------------------------------------------
  Song A in Song B (shared duration):  210.0 s (100.0%)
  Song B in Song A (shared duration):  210.0 s (100.0%)
```

### Arrangement Comparison (`simple` mode)

```bash
python main.py original.wav radio_edit.wav --mode simple
```

Uses straightforward labels (`Length`, `Punch`, `Frequency Shifts`, `Song A in Song B`, `Cut from Song A`, `New in Song B`) and omits mastering warnings.

### HTML Report Export

```bash
python main.py mix.wav master.wav --html comparison.html --open-html
```

Generates a standalone HTML report with collapsible sections, theme and color controls, loudness scale meters, clickable timeline blocks, and sortable/filterable section matches.

---

## Python API

All core functions and dataclasses can be imported directly from `core`. See [API.md](API.md) for the full reference.

```python
from pathlib import Path
from core import (
    analyze_track,
    find_snippets,
    compute_verified_coverage,
    print_full_report,
    generate_html_report,
)

track_a = analyze_track(Path("reference.wav"))
track_b = analyze_track(Path("target.wav"))

snippets = find_snippets(track_a, track_b, min_duration=3.0, sim_threshold=0.72)
sec_a, sec_b, pct_a, pct_b, cuts_a, additions_b = compute_verified_coverage(
    track_a.duration, track_b.duration, snippets
)

print_full_report(track_a, track_b, snippets, mode="simple")
generate_html_report(track_a, track_b, snippets, output_path=Path("report.html"))
```

---

## Tests

Run the test suite with `pytest`:

```bash
pytest -v
```

Tests in `tests/` cover data models, interval arithmetic, true-peak oversampling, stereo phase edge cases, key/spectral/feature extraction, tempo-scaled snippet matching, coverage allocation, console/HTML reporting, and CLI integration.

---

## Project Structure

```text
audiodelta/
|-- core/
|   |-- __init__.py      # Public package exports
|   |-- constants.py     # Filter coefficients, sample rates, pitch profiles
|   |-- models.py        # TrackAnalysis, StereoAudit, MatchedSnippet
|   |-- utils.py         # Time formatting, interval math, ANSI colors, progress bars
|   |-- peak.py          # Sample peak and BS.1770-4 true-peak engine
|   |-- stereo.py        # Phase correlation, Mid/Side ratio, mono downmix
|   |-- features.py      # Loudness, key, Welch PSD, CQT chroma, CMVN MFCC
|   |-- snippets.py      # Cross-correlation matching and consolidation
|   |-- coverage.py      # Non-overlapping interval allocation
|   |-- report.py        # Console and HTML report generation
|   `-- cli.py           # CLI parser and runner
|-- tests/               # Unit and integration tests
|-- API.md               # Python API reference
|-- main.py              # CLI entry point
`-- README.md            # Project documentation
```

---

## License

MIT License.