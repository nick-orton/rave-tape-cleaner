# Tape Cleaner (`clean_tape.py`)

Audio restoration and loudness normalization CLI tailored for digitized rave mixtapes (`.mp3`).

## Quick Start

Clean a single `.mp3` (outputs `<name>-clean.mp3` in the same folder):

```bash
./clean_tape.py my_rave_tape.mp3
# -> produces my_rave_tape-clean.mp3
```

Clean an entire folder of downloaded tapes (automatically skips already-cleaned `*-clean.mp3` files):

```bash
./clean_tape.py ~/Downloads/rave-tapes/
```

## Common Options

- **More aggressive static removal** (for very hissy multi-generation bootleg dubs):
  ```bash
  ./clean_tape.py --strength heavy my_rave_tape.mp3
  ```
  *(Choices: `light`, `medium` [default], `heavy`)*

- **Audition a fast 25-second preview** on a 90-minute mix before running the full pass:
  ```bash
  ./clean_tape.py --preview 15:00 --strength heavy my_rave_tape.mp3
  # -> produces my_rave_tape-preview-clean.mp3
  ```

- **Repair distorted/clipped peaks** (if the tape was recorded too hot into a line-in):
  ```bash
  ./clean_tape.py --declip my_rave_tape.mp3
  ```

- **Change target loudness** (default `-14.0` LUFS, pure linear gain + `-1.0 dBFS` peak limiter so quiet breakdowns never pump):
  ```bash
  ./clean_tape.py --target-lufs -12.5 my_rave_tape.mp3
  ```

- **Disable adaptive harmonic restoration** (enabled by default when denoising or oxide wear dulls upper harmonics):
  ```bash
  ./clean_tape.py --no-harmonics my_rave_tape.mp3
  ```

- **Manually point to a pure-static spot** (e.g. Side A/B tape flip at `45:12`):
  ```bash
  ./clean_tape.py --noise-at 45:12 my_rave_tape.mp3
  ```

## What It Does Under the Hood

1. **Subsonic & DC Cleanup**: 28 Hz Butterworth high-pass removes DC offset and turntable/capstan rumble while leaving 30+ Hz 808/909 sub-bass intact.
2. **Auto 50/60 Hz Ground-Loop De-Hum**: Detects UK/EU (50 Hz) or US (60 Hz) mains hum and applies narrow surgical notches only when hum is actually present.
3. **Synth-Safe Crackle & Pop Repair**: 8th-order autoregressive de-clicking (`adeclick` with `arorder=8`) models multi-harmonic rave synths and drum transients so only genuine static pops, vinyl ticks, and oxide dropouts are repaired.
4. **Full-Tape Dual-Band Hiss Profiling**: Scans the entire mix using both full-band (`0.25s`) and upper-treble `4.5–15 kHz` (`0.10s`) minimum statistics to measure the true stationary tape-hiss floor (even on nonstop DJ mixes with zero silent gaps) and extracts a contoured 15-band noise profile (`afftdn`) that removes static without cutting or muffling high-pitched rave synths and hi-hats.
5. **Adaptive Noise-Gated Harmonic Restoration**: Automatically scales a parallel harmonic exciter (`6–16.5 kHz` overtones synthesized from gated `2.5–7.8 kHz` fundamentals) in proportion to how deeply `afftdn` had to denoise and how dull the tape transfer is—staying completely silent during quiet gaps and automatically bypassing itself on clean or already treble-bright (Dolby B) rips.
6. **Linear Loudness Normalization**: Measures post-clean EBU R128 integrated loudness (`LUFS`) and applies constant linear gain + lookahead peak limiting (`-14.0 LUFS` default), preserving ID3 tags and embedded flyer artwork.

## Requirements

- Python 3.9+ (uses only the Python standard library—no `pip install` needed)
- `ffmpeg` and `ffprobe` (installed via Homebrew: `brew install ffmpeg`)
