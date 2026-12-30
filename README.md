# Tape Cleaner (`clean_tape.py`)

Audio restoration, cassette EQ/azimuth mastering, and loudness normalization CLI tailored for digitized rave mixtapes (`.mp3`).

## Quick Start

Clean a single `.mp3` (outputs `<name>-clean.mp3` in the same folder):

```bash
./clean_tape.py my_rave_tape.mp3
# -> produces my_rave_tape-clean.mp3
```

Clean an entire folder of downloaded tapes in parallel (automatically runs up to 4 workers at once and skips already-cleaned `*-clean.mp3` files):

```bash
./clean_tape.py ~/Downloads/rave-tapes/
# or control worker count explicitly:
./clean_tape.py -j 6 ~/Downloads/rave-tapes/
```

## Common Options

- **More aggressive static removal** (for very hissy multi-generation bootleg dubs):
  ```bash
  ./clean_tape.py --strength heavy my_rave_tape.mp3
  ```
  *(Choices: `light`, `medium` [default], `heavy`)*

- **Audition a fast 25-second preview** on a long mix before running the full pass:
  ```bash
  ./clean_tape.py --preview 15:00 my_rave_tape.mp3
  # -> produces my_rave_tape-preview-clean.mp3
  ```

- **Change target loudness** (default `-14.0` LUFS, pure linear gain + `-1.0 dBFS` peak limiter so quiet breakdowns never pump):
  ```bash
  ./clean_tape.py --target-lufs -12.5 my_rave_tape.mp3
  ```

- **Opt-out switches for automatic mastering stages** (all enabled automatically when needed):
  ```bash
  ./clean_tape.py --no-eq my_rave_tape.mp3          # skip target-window & rolling per-song EQ
  ./clean_tape.py --no-rolling-eq my_rave_tape.mp3  # keep global EQ, skip slow rolling per-song EQ
  ./clean_tape.py --no-stereo-fix my_rave_tape.mp3  # skip azimuth alignment, L/R balance & <90 Hz mono sub
  ./clean_tape.py --no-harmonics my_rave_tape.mp3   # skip gated 6-16.5 kHz harmonic restoration
  ./clean_tape.py --no-polish my_rave_tape.mp3      # skip 3-band dynamics, SSL glue & M/S air shelf
  ./clean_tape.py --no-declip my_rave_tape.mp3      # skip automatic clipped-peak repair
  ```

- **Modify in place** (atomically overwrites the original `.mp3` instead of creating `<name>-clean.mp3`):
  ```bash
  ./clean_tape.py --yolo my_rave_tape.mp3
  ```

- **Manually point to a pure-static spot** (e.g. Side A/B tape flip at `45:12`):
  ```bash
  ./clean_tape.py --noise-at 45:12 my_rave_tape.mp3
  ```

## What It Does Under the Hood

1. **Cassette Head Azimuth Phase Alignment**: Cross-correlates Left and Right channels (`1.5–8 kHz`) across slices of the mix to detect and correct sub-millisecond inter-channel tape-head skew (`±1–16` samples) only when consistent across the tape.
2. **Double-Precision Subsonic Cleanup & Auto-Declipping**: `22 Hz` (`f64`) Butterworth high-pass removes DC offset and warp rumble with `0.00 dB` sub-bass loss at `30+ Hz`; `adeclip` automatically engages whenever clipped source peaks (`>= -0.15 dBFS`) are detected.
3. **Auto 50/60 Hz Ground-Loop De-Hum & Synth-Safe De-Click**: Detects UK/EU (`50 Hz`) or US (`60 Hz`) mains hum for ultra-tight `0.75 Hz` (`f64`) surgical notching (leaving neighboring `56–64 Hz` kick fundamentals intact), and uses an 8th-order autoregressive predictor (`adeclick` `arorder=8`) so multi-harmonic synths and drum attacks are never mistaken for clicks.
4. **Full-Tape Dual-Band Hiss Profiling**: Scans the entire mix in both full-band (`0.25s`) and upper-treble `4.5–15 kHz` (`0.10s`) minimum statistics to measure the true stationary tape-hiss floor and clean broadband static (`afftdn`) without cutting high-pitched synths.
5. **Per-Channel L/R Skew Repair, Adaptive Target-Window EQ & Rolling Per-Song EQ**: Centers Left/Right midrange level and bass/treble head-wear tilt, applies `f64` deadband global EQ to extreme cassette outliers, and runs a fast `22 kHz` 5-band rolling scan (`65s` smoothed glide, bounded `±2.5 dB` via `asendcmd`, ignoring quiet breakdowns) so individual vinyl pressings and Side A/B tonal shifts balance smoothly across the whole mix.
6. **Two-Tier Adaptive Harmonic Restoration, Mastering Polish & `<90 Hz` Mono Sub-Bass**: Regenerates `6–16.5 kHz` upper harmonics from gated `2.5–7.8 kHz` fundamentals (shifting to `4.2–16.5 kHz` on dark ferric tapes), applies gentle 3-band Linkwitz-Riley (`160/2800 Hz` `f64`) dynamics + SSL-style parallel bus glue (`2:1`, `22 ms` attack) for cohesive punch, adds a subtle `+1.5 dB` M/S Side air shelf (`>4.2 kHz`) when stereo treble SNR is healthy, and focuses `<90 Hz` sub-bass to centered mono.
7. **Linear Loudness Normalization**: Measures post-clean/post-EQ EBU R128 loudness (`LUFS`) and applies constant linear gain + lookahead peak limiting (`-14.0 LUFS` default), preserving ID3 tags and embedded flyer artwork.

## Requirements

- Python 3.9+ (uses only the Python standard library—no `pip install` needed)
- `ffmpeg` and `ffprobe` (installed via Homebrew: `brew install ffmpeg`)
