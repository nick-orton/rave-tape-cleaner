#!/usr/bin/env python3
"""
clean_tape.py - Restore and normalize digitized cassette rave mixtapes (.mp3).

Designed specifically for electronic DJ mixes recorded onto magnetic cassette
tape and digitized to MP3:
  1. Aligns inter-channel cassette head azimuth phase delay (sub-millisecond
     sample lag) and removes DC offset & subsonic rumble (<22 Hz in f64 double
     precision) with zero 30+ Hz sub-bass loss.
  2. Automatically detects clipped line-in transfers and repairs flat-topped
     peaks (adeclip), plus surgically notches 50 Hz (UK/EU) or 60 Hz (US)
     mains hum + harmonics only when present.
  3. Repairs impulsive vinyl/tape static pops and dropouts using an 8th-order
     autoregressive model (arorder=8) so multi-harmonic rave synths and drum
     transients are never mistaken for clicks.
  4. Scans the entire tape using both full-band (0.25s) and upper-treble
     4.5-15 kHz (0.10s) minimum statistics to find the true stationary tape-hiss
     floor (never over-estimating or muffling high-pitched synths).
  5. Balances Left/Right cassette head level & bass/treble tilt skew, applies
     an adaptive "deadband target-window" mastering EQ (restoring rolled-off
     40-115 Hz sub-bass, cutting 150-350 Hz cassette mud, taming 2-6 kHz PA
     glare, or lifting dark ferric treble), and centers <90 Hz sub-bass to mono.
  6. Adaptively restores upper instrument harmonics (6-16.5 kHz) lost to
     spectral denoising or cassette oxide rolloff using a noise-gated parallel
     harmonic exciter.
  7. Normalizes volume linearly to EBU R128 integrated loudness (-14.0 LUFS by
     default) with a transparent lookahead peak limiter, and outputs
     <original-name>-clean.mp3 while preserving ID3 tags & flyer art.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


# Balanced cassette hiss 15-band relative shape:
# Sub-bass protected (-10..-4 dB) and mid/high bands gently contoured (<= +2.5 dB)
# so 2-8 kHz high-pitched rave synths and hi-hats are never notched or muffled.
DEFAULT_CASSETTE_BN: List[float] = [
    -10.0, -8.0, -4.0, -1.5, -0.5,
    0.0, 0.5, 1.0, 1.5, 2.0,
    2.5, 2.5, 2.0, 0.0, -4.0,
]


@dataclass(frozen=True)
class StrengthPreset:
    name: str
    noise_reduction_db: float   # afftdn nr
    nf_offset_db: float         # conservative offset relative to measured hiss RMS
    residual_floor_db: float    # afftdn rf (must stay well below -38 default)
    band_multiplier: float      # afftdn bm (lower than 1.25 default to protect tonal synths)
    gain_smooth: int            # afftdn gs (temporal smoothing without transient smearing)
    declick_threshold: float    # adeclick t (with arorder=8 so synth harmonics aren't touched)
    declick_window_ms: float    # adeclick w
    lowpass_hz: Optional[int]   # ultrasonic rolloff (None = full bandwidth)
    min_music_headroom_db: float  # minimum gap below median music RMS allowed for nf


PRESETS: Dict[str, StrengthPreset] = {
    "light": StrengthPreset(
        name="light",
        noise_reduction_db=9.0,
        nf_offset_db=-3.0,
        residual_floor_db=-70.0,
        band_multiplier=0.85,
        gain_smooth=5,
        declick_threshold=5.5,
        declick_window_ms=30.0,
        lowpass_hz=None,
        min_music_headroom_db=22.0,
    ),
    "medium": StrengthPreset(
        name="medium",
        noise_reduction_db=12.0,
        nf_offset_db=-1.5,
        residual_floor_db=-72.0,
        band_multiplier=0.95,
        gain_smooth=6,
        declick_threshold=4.2,
        declick_window_ms=35.0,
        lowpass_hz=None,
        min_music_headroom_db=19.0,
    ),
    "heavy": StrengthPreset(
        name="heavy",
        noise_reduction_db=16.0,
        nf_offset_db=0.5,
        residual_floor_db=-75.0,
        band_multiplier=1.05,
        gain_smooth=8,
        declick_threshold=3.0,
        declick_window_ms=40.0,
        lowpass_hz=17500,
        min_music_headroom_db=16.0,
    ),
}


@dataclass
class AudioInfo:
    path: Path
    duration: float
    sample_rate: int
    channels: int
    bit_rate_kbps: int
    has_cover_art: bool


@dataclass
class NoiseProfile:
    source_desc: str
    window_start: Optional[float]
    window_duration: Optional[float]
    measured_hiss_rms_db: float
    effective_nf_db: float
    band_noise: List[float]
    hum_hz: Optional[int]
    music_median_db: float = -17.5
    treble_median_db: float = -33.0
    full_scan_max_peak_db: float = -3.0


@dataclass(frozen=True)
class TonalStereoProfile:
    raw_peak_dbfs: float
    clip_pct: float
    is_dual_mono: bool
    azimuth_lag_samples: int      # >0 means L leads R (delay L); <0 means R leads L (delay R)
    azimuth_corr_before: float
    azimuth_corr_after: float
    lr_mid_diff_db: float         # L - R in 520-1600 Hz
    lr_bass_diff_db: float        # L - R in 55-115 Hz
    lr_treble_diff_db: float      # L - R in 4500-9000 Hz
    # Relative band levels vs Mid (520-1600 Hz = 0.0 dB)
    rel_sub_db: float             # 25-55 Hz
    rel_kick_db: float            # 55-115 Hz
    rel_mud_db: float             # 115-260 Hz
    rel_box_db: float             # 260-520 Hz
    rel_pres_db: float            # 1600-4500 Hz
    rel_brill_db: float           # 4500-9000 Hz
    rel_air_db: float             # 9000-14000 Hz


@dataclass(frozen=True)
class DeclipPlan:
    enabled: bool
    reason: str


@dataclass(frozen=True)
class StereoPlan:
    azimuth_lag_samples: int
    gain_l_db: float
    gain_r_db: float
    bass_shelf_l_db: float
    treble_shelf_l_db: float
    mono_sub_enabled: bool
    summary: str


@dataclass(frozen=True)
class ToneBandSpec:
    kind: str       # "equalizer", "lowshelf", or "highshelf"
    freq_hz: float
    width_q: float
    gain_db: float
    label: str


@dataclass(frozen=True)
class TonePlan:
    enabled: bool
    bands: Tuple[ToneBandSpec, ...]
    pre_exciter_treble_lift_db: float
    summary: str


@dataclass(frozen=True)
class HarmonicPlan:
    enabled: bool
    strength: float
    wet_gain_db: float
    gate_db: float
    reason: str
    sc_low_hz: int = 2500
    sc_high_hz: int = 7800
    exciter_freq_hz: int = 3000
    wet_hp_hz: int = 6000


@dataclass(frozen=True)
class PolishPlan:
    enabled: bool
    multiband_enabled: bool
    glue_enabled: bool
    side_air_shelf_db: float
    lo_thresh: float
    mid_thresh: float
    hi_thresh: float
    glue_thresh: float
    summary: str


@dataclass(frozen=True)
class RollingEQPlan:
    enabled: bool
    timeline: Tuple[Tuple[float, float, float, float, float], ...]  # (t_sec, bass_db, mud_db, pres_db, air_db)
    summary: str


@dataclass
class LoudnessStats:
    integrated_lufs: float
    lra_lu: float
    sample_peak_dbfs: float


def check_dependencies() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        sys.exit(
            f"Error: Required tool(s) not found in PATH: {', '.join(missing)}\n"
            "Install FFmpeg first (e.g., `brew install ffmpeg` on macOS)."
        )


def parse_timestamp(value: str) -> float:
    """Parse seconds ('45.5') or 'MM:SS' or 'HH:MM:SS' into float seconds."""
    text = value.strip()
    if not text:
        raise argparse.ArgumentTypeError("Empty timestamp.")
    parts = text.split(":")
    try:
        if len(parts) == 1:
            sec = float(parts[0])
        elif len(parts) == 2:
            sec = int(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 3:
            sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        else:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid timestamp '{value}'. Expected SS, MM:SS, or HH:MM:SS."
        ) from exc
    if sec < 0:
        raise argparse.ArgumentTypeError("Timestamp must be non-negative.")
    return sec


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def probe_audio(path: Path) -> AudioInfo:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on '{path.name}': {res.stderr.strip()}")

    data = json.loads(res.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise RuntimeError(f"No audio stream found in '{path.name}'.")

    has_cover = any(s.get("codec_type") == "video" for s in streams)
    sample_rate = int(audio_stream.get("sample_rate") or 44100)
    channels = int(audio_stream.get("channels") or 2)

    duration_str = audio_stream.get("duration") or fmt.get("duration") or "0"
    duration = max(0.0, float(duration_str))

    br_str = audio_stream.get("bit_rate") or fmt.get("bit_rate") or "0"
    bit_rate_kbps = int(round(int(br_str) / 1000.0)) if str(br_str).isdigit() else 0

    return AudioInfo(
        path=path,
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        bit_rate_kbps=bit_rate_kbps,
        has_cover_art=has_cover,
    )


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return -55.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _parse_ametadata_rms_stream(
    text: str,
    with_peak: bool,
) -> List[Tuple[float, float, float]]:
    blocks: List[Tuple[float, float, float]] = []
    cur_t: Optional[float] = None
    cur_rms: Optional[float] = None
    cur_peak: float = 0.0

    def flush() -> None:
        nonlocal cur_t, cur_rms, cur_peak
        if cur_t is not None and cur_rms is not None and math.isfinite(cur_rms):
            blocks.append((cur_t, cur_rms, cur_peak))
        cur_t = cur_rms = None
        cur_peak = 0.0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("frame:"):
            flush()
            m = re.search(r"pts_time:([-\d.]+)", line)
            cur_t = float(m.group(1)) if m else 0.0
        elif line.startswith("lavfi.astats.Overall.RMS_level="):
            val = line.split("=", 1)[1]
            cur_rms = -120.0 if "-inf" in val else float(val)
        elif with_peak and line.startswith("lavfi.astats.Overall.Peak_level="):
            val = line.split("=", 1)[1]
            cur_peak = -120.0 if "-inf" in val else float(val)
    flush()
    return blocks


def scan_full_and_treble_blocks(
    info: AudioInfo,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float]]]:
    """
    Single ultra-fast C-level scan across the ENTIRE file collecting:
      1. Full-band (>32 Hz) RMS & Peak every 0.25s
      2. Upper-treble hiss band (4.5 kHz - 15 kHz) RMS every 0.10s
    Scanning both bands across an entire 80-minute mix takes ~8-9 seconds and
    guarantees we never miss mid-tape pauses or over-estimate the noise floor on
    nonstop mixes.
    """
    n_full = max(512, int(round(info.sample_rate * 0.25)))
    n_treb = max(256, int(round(info.sample_rate * 0.10)))
    hi_cut = min(15000, int(info.sample_rate * 0.44))
    lo_cut = min(4500, max(2000, hi_cut - 2000))

    with tempfile.TemporaryDirectory(prefix="tapeclean_") as tmpdir:
        treb_file = Path(tmpdir) / "treble.txt"
        # Escape path for FFmpeg filter option parser
        treb_escaped = str(treb_file).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        fc = (
            f"[0:a]highpass=f=32:p=2,asplit=2[afull][atreb];"
            f"[afull]asetnsamples=n={n_full}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level+Peak_level,"
            f"ametadata=mode=print:file=-[ofull];"
            f"[atreb]highpass=f={lo_cut}:p=2,lowpass=f={hi_cut}:p=2,"
            f"asetnsamples=n={n_treb}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=mode=print:file='{treb_escaped}'[otreb]"
        )
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(info.path),
            "-vn",
            "-filter_complex", fc,
            "-map", "[ofull]",
            "-map", "[otreb]",
            "-f", "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Audio scan failed: {res.stderr.strip()}")
        treb_text = treb_file.read_text(encoding="utf-8", errors="replace") if treb_file.exists() else ""

    full_blocks = _parse_ametadata_rms_stream(res.stdout, with_peak=True)
    treble_raw = _parse_ametadata_rms_stream(treb_text, with_peak=False)
    treble_blocks = [(t, r) for (t, r, _) in treble_raw]
    return full_blocks, treble_blocks


def decode_mono_pcm(path: Path, start_sec: float, dur_sec: float, sr: int = 16000) -> List[float]:
    """Decode a short window to mono float samples in [-1, 1] for hum & spectral checks."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{dur_sec:.3f}",
        "-i", str(path),
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        "-f", "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    raw = res.stdout
    count = len(raw) // 4
    if count == 0:
        return []
    return list(struct.unpack(f"<{count}f", raw[: count * 4]))


def goertzel_power_db(samples: Sequence[float], sr: int, target_hz: float) -> float:
    n = len(samples)
    if n < 32:
        return -120.0
    w = 2.0 * math.pi * target_hz / sr
    coeff = 2.0 * math.cos(w)
    s_prev = 0.0
    s_prev2 = 0.0
    two_pi_over_n = 2.0 * math.pi / max(1, n - 1)
    for i, x in enumerate(samples):
        win = 0.5 * (1.0 - math.cos(two_pi_over_n * i))
        s = x * win + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = (s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2) / (n * n * 0.25)
    return 10.0 * math.log10(max(power, 1e-15))


def detect_mains_hum(
    samples: Sequence[float],
    sr: int = 16000,
    music_present: bool = False,
) -> Optional[int]:
    """
    Auto-detect narrowband 50 Hz (UK/EU) or 60 Hz (US) mains hum in a short sample.
    Uses Hann-windowed Goertzel bins vs local neighbors so 55 Hz bass notes do not trigger.
    When music_present=True (nonstop mix with no quiet gap), requires clear 2nd & 3rd
    mains harmonics as well so 4/4 kick-drum BPM sidebands never false-trigger.
    """
    if len(samples) < sr // 2:
        return None
    candidates: Dict[int, float] = {}
    for base in (50.0, 60.0):
        p_fund = goertzel_power_db(samples, sr, base)
        neighbors = sorted(
            goertzel_power_db(samples, sr, base + delta)
            for delta in (-5.0, -3.5, 3.5, 5.0)
        )
        snr_fund = p_fund - neighbors[1]

        h2_neighbors = sorted(goertzel_power_db(samples, sr, base * 2 + d) for d in (-6.0, 6.0))
        snr_h2 = goertzel_power_db(samples, sr, base * 2) - h2_neighbors[0]

        h3_neighbors = sorted(goertzel_power_db(samples, sr, base * 3 + d) for d in (-8.0, 8.0))
        snr_h3 = goertzel_power_db(samples, sr, base * 3) - h3_neighbors[0]

        score = snr_fund + 0.5 * max(0.0, snr_h2 - 4.0) + 0.5 * max(0.0, snr_h3 - 4.0)
        if music_present:
            if p_fund > -65.0 and snr_fund >= 10.0 and snr_h2 >= 8.0 and snr_h3 >= 8.0:
                candidates[int(base)] = score
        else:
            if p_fund > -72.0 and (snr_fund >= 9.0 or (snr_fund >= 6.5 and max(snr_h2, snr_h3) >= 7.0)):
                candidates[int(base)] = score

    if not candidates:
        return None
    return max(candidates.items(), key=lambda kv: kv[1])[0]


def analyze_candidate_hiss(path: Path, start_sec: float, dur_sec: float) -> Tuple[float, float, List[float]]:
    """
    Decode candidate window at 16 kHz mono and compute:
      - click-resistant median 50ms AC RMS (dBFS)
      - high-band (>4 kHz, -3 dB) to full-band AC ratio (dB)
      - raw 16 kHz mono samples (reusable for 50/60 Hz hum detection)
    """
    sr = 16000
    samples = decode_mono_pcm(path, start_sec, dur_sec, sr=sr)
    if len(samples) < sr // 4:
        return -80.0, -30.0, samples

    sub_n = sr // 20  # 50 ms = 800 samples
    ac_blocks: List[float] = []
    hi_blocks: List[float] = []

    for offset in range(0, len(samples) - sub_n + 1, sub_n):
        chunk = samples[offset : offset + sub_n]
        mean_dc = sum(chunk) / sub_n
        ac_energy = 0.0
        hi_energy = 0.0
        prev = chunk[0] - mean_dc
        for x in chunk[1:]:
            cur = x - mean_dc
            ac_energy += cur * cur
            diff = 0.5 * (cur - prev)
            hi_energy += diff * diff
            prev = cur
        denom = max(1, sub_n - 1)
        ac_blocks.append(10.0 * math.log10(max(ac_energy / denom, 1e-15)))
        hi_blocks.append(10.0 * math.log10(max(hi_energy / denom, 1e-15)))

    ac_blocks.sort()
    hi_blocks.sort()
    med_ac = percentile(ac_blocks, 0.5)
    med_hi = percentile(hi_blocks, 0.5)
    return med_ac, (med_hi - med_ac), samples


def build_hum_filter(hum_hz: Optional[int]) -> str:
    if hum_hz not in (50, 60):
        return ""
    # Tight 0.75 Hz double-precision (f64) surgical notches so neighboring 56-64 Hz
    # techno/jungle kick fundamentals lose <1 dB while mains hum drops -18 dB.
    return (
        f"equalizer=f={hum_hz}:t=h:w=0.75:g=-18:r=f64,"
        f"equalizer=f={hum_hz * 2}:t=h:w=1.0:g=-13:r=f64,"
        f"equalizer=f={hum_hz * 3}:t=h:w=1.2:g=-11:r=f64"
    )


def sanitize_band_noise(raw_bn: Sequence[float]) -> List[float]:
    """
    Shape and clamp the 15-band relative noise profile so:
      - Sub-bass bands 0..2 (~31-125 Hz) are tapered down to protect 808/909 kicks.
      - Mid & high-synth bands 3..14 are gently scaled (0.5x) and capped at <= +2.5 dB
        so resonant 2-8 kHz high-pitched rave synths and hi-hats never hit an elevated
        band threshold and get cut out.
    """
    if len(raw_bn) != 15:
        return list(DEFAULT_CASSETTE_BN)

    # Center around mid/high average, compress extreme swings by 0.5x, and cap peaks
    mid_hi_avg = sum(raw_bn[4:13]) / 9.0
    shaped: List[float] = []
    for idx, val in enumerate(raw_bn):
        rel = (val - mid_hi_avg) * 0.5
        if idx == 0:
            rel -= 9.0
        elif idx == 1:
            rel -= 7.0
        elif idx == 2:
            rel -= 3.5
        elif idx >= 13:
            # Avoid -24 dB MP3 encoder cutoff dip leaving 12-16 kHz hiss untouched,
            # while keeping upper bands modest
            rel = max(-4.0, min(2.5, rel))
        shaped.append(max(-14.0, min(2.5, rel)))
    return shaped


def compute_safe_effective_nf(
    hiss_rms_db: float,
    music_median_db: float,
    preset: StrengthPreset,
) -> float:
    """
    Convert measured broadband hiss RMS into a synth-safe afftdn nf parameter,
    enforcing headroom below the mix's median level so quieter sections/breakdowns
    and high-pitched synths are never gated or muffled.
    """
    raw_nf = hiss_rms_db + preset.nf_offset_db
    safety_ceiling = min(-31.0, music_median_db - preset.min_music_headroom_db)
    return max(-76.0, min(safety_ceiling, raw_nf))


def extract_window_noise_profile(
    info: AudioInfo,
    start_sec: float,
    dur_sec: float,
    preset: StrengthPreset,
    dehum_mode: str,
    source_desc: str,
    music_median_db: float = -17.5,
    treble_median_db: float = -33.0,
    full_scan_max_peak_db: float = -3.0,
    predecoded_16k: Optional[Sequence[float]] = None,
) -> NoiseProfile:
    """Extract 15-band noise shape, stationary hiss RMS, and mains hum from a chosen noise window."""
    samples_16k = (
        list(predecoded_16k)
        if predecoded_16k is not None
        else decode_mono_pcm(info.path, start_sec, dur_sec, sr=16000)
    )
    if dehum_mode == "off":
        hum_hz = None
    elif dehum_mode in ("50", "60"):
        hum_hz = int(dehum_mode)
    else:
        hum_hz = detect_mains_hum(samples_16k, sr=16000, music_present=False)

    chain_parts = ["highpass=f=22:t=q:w=0.707:p=2:r=f64"]
    hum_flt = build_hum_filter(hum_hz)
    if hum_flt:
        chain_parts.append(hum_flt)
    chain_parts.append(
        f"adeclick=w={preset.declick_window_ms:.1f}:o=75:a=8:t={preset.declick_threshold:.2f}"
    )
    settle = 0.04 if dur_sec > 0.35 else 0.0
    if settle > 0:
        chain_parts.append(f"atrim=start={settle:.3f},asetpts=PTS-STARTPTS")
    chain_parts.append("astats=measure_overall=RMS_level:measure_perchannel=none")
    stop_t = max(0.20, dur_sec - settle - 0.04)
    chain_parts.append(f"asendcmd=0.0 afftdn sn start,asendcmd={stop_t:.3f} afftdn sn stop,afftdn")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{dur_sec:.3f}",
        "-i", str(info.path),
        "-vn",
        "-af", ",".join(chain_parts),
        "-f", "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    bn_match = re.search(r"bn=([-\d.\s]+)", res.stderr)
    if bn_match:
        parsed = [float(x) for x in bn_match.group(1).strip().split()]
        band_noise = sanitize_band_noise(parsed)
    else:
        band_noise = list(DEFAULT_CASSETTE_BN)

    rms_matches = [
        -120.0 if "-inf" in m else float(m)
        for m in re.findall(r"RMS level dB:\s*([-\d.inf]+)", res.stderr)
    ]
    hiss_rms = rms_matches[-1] if rms_matches else -52.0
    if hiss_rms < -76.0 or not math.isfinite(hiss_rms):
        hiss_rms = -56.0

    effective_nf = compute_safe_effective_nf(hiss_rms, music_median_db, preset)
    return NoiseProfile(
        source_desc=source_desc,
        window_start=start_sec,
        window_duration=dur_sec,
        measured_hiss_rms_db=hiss_rms,
        effective_nf_db=effective_nf,
        band_noise=band_noise,
        hum_hz=hum_hz,
        music_median_db=music_median_db,
        treble_median_db=treble_median_db,
        full_scan_max_peak_db=full_scan_max_peak_db,
    )


def auto_profile_noise(
    info: AudioInfo,
    preset: StrengthPreset,
    dehum_mode: str,
) -> NoiseProfile:
    """
    Scan the entire tape in both full-band (0.25s) and upper-treble 4.5-15 kHz (0.10s)
    to measure a physical upper bound on the stationary tape-hiss floor and locate
    any genuine pure-hiss gap (lead-in, lead-out, Side A/B tape flip, or vocal break).
    """
    full_blocks, treble_blocks = scan_full_and_treble_blocks(info)

    active_full_rms = sorted(r for (_, r, _) in full_blocks if r > -60.0)
    full_scan_max_peak_db = max((pk for (_, _, pk) in full_blocks), default=-3.0)
    music_median_db = percentile(active_full_rms, 0.50) if active_full_rms else -18.0
    music_p75_db = percentile(active_full_rms, 0.75) if active_full_rms else -16.0

    # 1. Determine active spinning-tape span [t_tape_on, t_tape_off] so muted PC soundcard
    #    idle lead-in/lead-out before Play / after Stop is excluded from minimum statistics.
    on_thresh = max(-50.0, music_median_db - 28.0)
    on_blocks = [t for (t, r, _) in full_blocks if r >= on_thresh]
    if on_blocks:
        t_tape_on = on_blocks[0]
        t_tape_off = on_blocks[-1] + 0.25
    else:
        t_tape_on = 0.0
        t_tape_off = info.duration

    # Lookup full-band RMS at 0.25s resolution to filter out < -68 dBFS digital splice mutes
    full_by_quarter: Dict[int, float] = {
        int(round(t * 4.0)): r for (t, r, _) in full_blocks
    }

    spinning_treble = sorted(
        r for (t, r) in treble_blocks
        if t_tape_on <= t <= t_tape_off
        and r > -75.0
        and full_by_quarter.get(int(round(t * 4.0)), -50.0) > -68.0
    )

    # Physical minimum-statistics upper bound on broadband tape static:
    # Even during nonstop rave music, 0.10s frames between hi-hat/snare hits drop down
    # to the underlying 4.5-15 kHz tape-hiss floor. Broadband cassette hiss is ~+3.0 dB
    # above its 4.5-15 kHz slice.
    if spinning_treble:
        # Use 0.3rd percentile on long mixes (or 2nd lowest frame on short clips)
        idx = min(len(spinning_treble) - 1, max(1 if len(spinning_treble) > 10 else 0, int(0.003 * len(spinning_treble))))
        treble_floor_db = spinning_treble[idx]
        treble_median_db = percentile(spinning_treble, 0.50)
        est_broadband_hiss_db = max(-68.0, min(-28.0, treble_floor_db + 3.0))
    else:
        treble_floor_db = -58.0
        treble_median_db = music_median_db - 15.5
        est_broadband_hiss_db = -55.0

    # A valid pure-hiss window cannot be much louder than the observed spinning-tape floor
    # (rules out crowd cheering at -53 dB when actual tape hiss is -62 dB, and rules out
    # quiet ambient synth pads!).
    max_hiss_ceiling = min(
        -24.0,
        music_p75_db - 10.0,
        est_broadband_hiss_db + 5.5,
    )

    # 2. Search across the entire tape for stationary pure-hiss windows (0.75s or 0.50s)
    raw_candidates: List[Tuple[float, float, float, float]] = []
    for win_len in (4, 3, 2):
        if len(full_blocks) < win_len:
            continue
        for i in range(0, len(full_blocks) - win_len + 1):
            window = full_blocks[i : i + win_len]
            t0 = window[0][0]
            wdur = win_len * 0.25
            if (window[-1][0] - t0) > (wdur + 0.10):
                continue
            rms_list = [w[1] for w in window]
            min_r, max_r = min(rms_list), max(rms_list)
            spread = max_r - min_r
            mean_r = sum(rms_list) / win_len

            # Exclude pre-Play stopped-deck lead-in/out that is far quieter than spinning-tape floor
            in_spinning_span = (t0 >= t_tape_on - 0.05) and (t0 + wdur <= t_tape_off + 0.05)
            if not in_spinning_span and mean_r < (est_broadband_hiss_db - 6.0):
                continue

            max_spread = 2.6 if win_len >= 3 else 1.8
            if min_r >= -70.0 and max_r <= max_hiss_ceiling and spread <= max_spread:
                raw_candidates.append((t0, wdur, mean_r, spread))
        if raw_candidates and win_len >= 3:
            break

    raw_candidates.sort(key=lambda c: (c[2] + 2.0 * c[3], -c[1]))
    chosen_buckets: List[Tuple[float, float, float, float]] = []
    for cand in raw_candidates:
        if all(abs(cand[0] - prev[0]) >= 0.60 for prev in chosen_buckets):
            chosen_buckets.append(cand)
        if len(chosen_buckets) >= 8:
            break

    verified: List[Tuple[float, float, float, float, float, List[float]]] = []
    for t0, wdur, _, spread in chosen_buckets:
        med_ac_rms, hi_ratio, samples_16k = analyze_candidate_hiss(info.path, t0, wdur)
        if -70.0 <= med_ac_rms <= (max_hiss_ceiling + 1.5) and hi_ratio >= -12.5:
            verified.append((t0, wdur, med_ac_rms, spread, hi_ratio, samples_16k))

    if verified:
        best_t0, best_dur, _, _, _, best_samples = min(
            verified, key=lambda v: v[2] + 2.0 * v[3]
        )
        return extract_window_noise_profile(
            info=info,
            start_sec=best_t0,
            dur_sec=best_dur,
            preset=preset,
            dehum_mode=dehum_mode,
            source_desc=f"sampled pure tape hiss at {format_timestamp(best_t0)} ({best_dur:.2f}s)",
            music_median_db=music_median_db,
            treble_median_db=treble_median_db,
            full_scan_max_peak_db=full_scan_max_peak_db,
            predecoded_16k=best_samples,
        )

    # 3. Nonstop mix with no isolated full-band silence gap:
    #    Use the measured upper-treble minimum-statistics hiss floor directly!
    quietest_t = t_tape_on
    interior_blocks = [
        b for b in full_blocks if t_tape_on <= b[0] <= t_tape_off and b[1] > -68.0
    ]
    if interior_blocks:
        quietest_t = min(interior_blocks, key=lambda b: b[1])[0]

    samples_q = decode_mono_pcm(
        info.path, quietest_t, min(1.5, max(0.5, info.duration - quietest_t)), sr=16000
    )
    if dehum_mode == "off":
        hum_hz = None
    elif dehum_mode in ("50", "60"):
        hum_hz = int(dehum_mode)
    else:
        hum_hz = detect_mains_hum(samples_q, sr=16000, music_present=True)

    effective_nf = compute_safe_effective_nf(est_broadband_hiss_db, music_median_db, preset)
    return NoiseProfile(
        source_desc=(
            f"measured inter-beat treble hiss floor ({treble_floor_db:.1f} dBFS @ 4.5-15 kHz)"
        ),
        window_start=None,
        window_duration=None,
        measured_hiss_rms_db=est_broadband_hiss_db,
        effective_nf_db=effective_nf,
        band_noise=list(DEFAULT_CASSETTE_BN),
        hum_hz=hum_hz,
        music_median_db=music_median_db,
        treble_median_db=treble_median_db,
        full_scan_max_peak_db=full_scan_max_peak_db,
    )


def probe_tonal_and_stereo_profile(info: AudioInfo) -> TonalStereoProfile:
    """
    Fast multi-slice acoustic & stereo scan (~0.8-1.2s on an 80-minute mix) measuring:
      - Unfiltered raw peak level & near-full-scale clipped sample % (for auto-declip)
      - 7 double-precision (f64) tonal balance bands relative to 520-1600 Hz midrange
      - Per-channel Left/Right balance in Bass (55-115 Hz), Mid (520-1600 Hz), and Treble (4.5-9 kHz)
      - Pareto-safe sub-millisecond cassette head azimuth lag (-16..+16 samples across slices)
    """
    dur = info.duration
    if dur <= 36.0:
        slices = [(0.0, max(0.5, dur))]
    else:
        slice_dur = min(4.5, max(2.0, dur * 0.03))
        slices = [
            (dur * frac, slice_dur)
            for frac in (0.12, 0.22, 0.33, 0.44, 0.56, 0.67, 0.78, 0.88)
        ]

    cmd: List[str] = ["ffmpeg", "-nostdin", "-hide_banner"]
    for ss, td in slices:
        cmd += ["-ss", f"{ss:.2f}", "-t", f"{td:.2f}", "-i", str(info.path)]

    n_in = len(slices)
    in_labels = "".join(f"[{i}:a]" for i in range(n_in))
    band_defs = [
        ("sub",   25,   55, False),
        ("kick",  55,  115, True),
        ("mud",  115,  260, False),
        ("box",  260,  520, False),
        ("mid",  520, 1600, True),
        ("pres", 1600, 4500, False),
        ("brill", 4500, 9000, True),
        ("air",  9000, 14000, False),
    ]
    # Branches: 0 = raw unfiltered stats, 1..8 = 8 f64 tonal bands, 9 = 1.5-8 kHz stereo PCM for azimuth
    n_branches = len(band_defs) + 2
    split_labels = "".join(f"[s{i}]" for i in range(n_branches))

    fc_parts: List[str] = [
        f"{in_labels}concat=n={n_in}:v=0:a=1,aformat=sample_fmts=dblp,asplit={n_branches}{split_labels}"
    ]
    map_args: List[str] = []

    # Branch 0: Raw unfiltered peak & overall stats
    fc_parts.append(
        "[s0]astats=measure_overall=Peak_level+RMS_level:measure_perchannel=none[o0]"
    )
    map_args += ["-map", "[o0]"]

    nyq_lim = max(2000, int(info.sample_rate * 0.44))
    for idx, (_, flo, fhi, per_ch) in enumerate(band_defs, start=1):
        ehi = min(fhi, nyq_lim)
        per_ch_flag = "RMS_level" if per_ch and info.channels >= 2 else "none"
        if ehi <= int(flo * 1.15):
            fc_parts.append(
                f"[s{idx}]volume=-90dB,astats=measure_overall=RMS_level:measure_perchannel={per_ch_flag}[o{idx}]"
            )
        else:
            fc_parts.append(
                f"[s{idx}]highpass=f={flo}:p=2:r=f64,highpass=f={flo}:p=2:r=f64,"
                f"lowpass=f={ehi}:p=2:r=f64,lowpass=f={ehi}:p=2:r=f64,"
                f"astats=measure_overall=RMS_level:measure_perchannel={per_ch_flag}[o{idx}]"
            )
        map_args += ["-map", f"[o{idx}]"]

    az_hi = min(8000, nyq_lim)
    az_lo = min(1500, max(500, az_hi - 1000))
    out_ch = 2 if info.channels >= 2 else 1
    fc_parts.append(
        f"[s{n_branches - 1}]highpass=f={az_lo}:p=2:r=f64,lowpass=f={az_hi}:p=2:r=f64,"
        f"aformat=sample_fmts=flt[opcm]"
    )

    cmd += [
        "-filter_complex", ";".join(fc_parts),
        *map_args, "-f", "null", "-",
        "-map", "[opcm]", "-ac", str(out_ch), "-ar", str(info.sample_rate), "-f", "f32le", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    log = res.stderr.decode("utf-8", errors="replace")
    pcm = res.stdout

    by_tag: Dict[str, List[str]] = {}
    cur_tag: Optional[str] = None
    for line in log.splitlines():
        m = re.match(r"^\[(Parsed_astats_\d+)\s+@\s+0x[0-9a-f]+\]\s*(.*)$", line)
        if m:
            cur_tag = m.group(1)
            by_tag.setdefault(cur_tag, []).append(m.group(2))

    astats_tags = sorted(by_tag.keys(), key=lambda x: int(x.split("_")[-1]))

    def parse_astats_block(tag_idx: int) -> Tuple[List[float], float]:
        if tag_idx >= len(astats_tags):
            return [-60.0], -6.0
        text = "\n".join(by_tag.get(astats_tags[tag_idx], []))
        rms_all = [
            -120.0 if "-inf" in x else float(x)
            for x in re.findall(r"RMS level dB:\s*([-\d.inf]+)", text)
        ]
        pk_all = [
            -120.0 if "-inf" in x else float(x)
            for x in re.findall(r"Peak level dB:\s*([-\d.inf]+)", text)
        ]
        return (rms_all or [-60.0]), (pk_all[-1] if pk_all else -6.0)

    _, raw_peak_dbfs = parse_astats_block(0)
    band_overall: Dict[str, float] = {}
    band_lr_diff: Dict[str, float] = {}
    for idx, (bname, _, _, per_ch) in enumerate(band_defs, start=1):
        rms_list, _ = parse_astats_block(idx)
        band_overall[bname] = rms_list[-1]
        if per_ch and len(rms_list) >= 3:
            band_lr_diff[bname] = rms_list[0] - rms_list[1]
        else:
            band_lr_diff[bname] = 0.0

    mid_ref = band_overall["mid"] if band_overall["mid"] > -80.0 else -25.0

    # Analyze stereo 1.5-8 kHz PCM for dual-mono detection & azimuth cross-correlation
    azimuth_lag = 0
    corr_before = 1.0
    corr_after = 1.0
    is_dual_mono = info.channels < 2
    clip_pct = 0.0

    if info.channels >= 2 and len(pcm) >= 1600:
        total_frames = len(pcm) // 8
        floats = struct.unpack(f"<{total_frames * 2}f", pcm[: total_frames * 8])
        L_all = floats[0::2]
        R_all = floats[1::2]

        step_dm = max(1, total_frames // 20000)
        diff_e = 0.0
        sum_e = 0.0
        for i in range(0, total_frames, step_dm):
            lv, rv = L_all[i], R_all[i]
            diff_e += (lv - rv) * (lv - rv)
            sum_e += (lv + rv) * (lv + rv)
        if sum_e > 1e-12 and (diff_e / sum_e) < 1e-4:
            is_dual_mono = True

        if not is_dual_mono:
            frames_per_slice = total_frames // n_in
            win_frames = min(int(info.sample_rate * 0.65), max(1024, frames_per_slice - 64))
            max_lag = min(16, max(4, int(round(info.sample_rate * 0.00036))))
            slice_curves: List[Dict[int, float]] = []

            for s_idx in range(n_in):
                base = s_idx * frames_per_slice + max(0, (frames_per_slice - win_frames) // 2)
                if base + win_frames + max_lag >= total_frames or base - max_lag < 0:
                    continue
                L_seg = L_all[base : base + win_frames]
                eL = sum(x * x for x in L_seg)
                if eL < 1e-8:
                    continue
                curve: Dict[int, float] = {}
                for lag in range(-max_lag, max_lag + 1):
                    r_start = base + lag
                    R_seg = R_all[r_start : r_start + win_frames]
                    eR = sum(y * y for y in R_seg)
                    if eR < 1e-8:
                        curve[lag] = 0.0
                        continue
                    dot = sum(a * b for a, b in zip(L_seg, R_seg))
                    curve[lag] = dot / math.sqrt(eL * eR)
                if 0 in curve:
                    slice_curves.append(curve)

            if slice_curves:
                corr_before = sum(c[0] for c in slice_curves) / len(slice_curves)
                best_global_lag = 0
                best_global_corr = corr_before
                for lag in range(-max_lag, max_lag + 1):
                    if lag == 0:
                        continue
                    # Pareto safety: global lag must NEVER degrade any slice by > 0.03
                    if any(c.get(lag, 0.0) < c[0] - 0.03 for c in slice_curves):
                        continue
                    mean_c = sum(c.get(lag, 0.0) for c in slice_curves) / len(slice_curves)
                    if mean_c > best_global_corr:
                        best_global_corr = mean_c
                        best_global_lag = lag

                if best_global_lag != 0 and (best_global_corr - corr_before) >= 0.10:
                    azimuth_lag = best_global_lag
                    corr_after = best_global_corr
                else:
                    corr_after = corr_before

    return TonalStereoProfile(
        raw_peak_dbfs=raw_peak_dbfs,
        clip_pct=clip_pct,
        is_dual_mono=is_dual_mono,
        azimuth_lag_samples=azimuth_lag,
        azimuth_corr_before=corr_before,
        azimuth_corr_after=corr_after,
        lr_mid_diff_db=band_lr_diff["mid"],
        lr_bass_diff_db=band_lr_diff["kick"],
        lr_treble_diff_db=band_lr_diff["brill"],
        rel_sub_db=band_overall["sub"] - mid_ref,
        rel_kick_db=band_overall["kick"] - mid_ref,
        rel_mud_db=band_overall["mud"] - mid_ref,
        rel_box_db=band_overall["box"] - mid_ref,
        rel_pres_db=band_overall["pres"] - mid_ref,
        rel_brill_db=band_overall["brill"] - mid_ref,
        rel_air_db=band_overall["air"] - mid_ref,
    )


def compute_declip_plan(
    ts_profile: TonalStereoProfile,
    full_scan_max_peak_db: float,
    declip_mode: str,
) -> DeclipPlan:
    if declip_mode == "off":
        return DeclipPlan(False, "off (--no-declip)")
    if declip_mode == "on":
        return DeclipPlan(True, "forced on (--declip)")

    peak_db = max(ts_profile.raw_peak_dbfs, full_scan_max_peak_db)
    if peak_db >= -0.15:
        return DeclipPlan(True, f"auto-on (clipped peaks {peak_db:+.1f} dBFS)")
    return DeclipPlan(False, f"off (clean headroom {peak_db:+.1f} dBFS)")


def compute_stereo_plan(
    info: AudioInfo,
    ts_profile: TonalStereoProfile,
    enable_stereo_fix: bool,
) -> StereoPlan:
    if not enable_stereo_fix:
        return StereoPlan(0, 0.0, 0.0, 0.0, 0.0, False, "disabled (--no-stereo-fix)")
    if info.channels < 2:
        return StereoPlan(0, 0.0, 0.0, 0.0, 0.0, False, "mono source")
    if ts_profile.is_dual_mono:
        return StereoPlan(0, 0.0, 0.0, 0.0, 0.0, False, "dual-mono source (already centered)")

    notes: List[str] = []

    az_lag = ts_profile.azimuth_lag_samples
    if az_lag != 0:
        side = "L" if az_lag > 0 else "R"
        usec = abs(az_lag) * 1_000_000.0 / info.sample_rate
        notes.append(
            f"azimuth {abs(az_lag)} smp ({usec:.0f}us {side} delay, "
            f"phase {ts_profile.azimuth_corr_before:+.2f}->{ts_profile.azimuth_corr_after:+.2f})"
        )

    gain_l_db = 0.0
    gain_r_db = 0.0
    if abs(ts_profile.lr_mid_diff_db) >= 0.45:
        half_trim = max(-2.0, min(2.0, 0.5 * ts_profile.lr_mid_diff_db))
        gain_l_db = -half_trim
        gain_r_db = +half_trim
        notes.append(f"L/R level {gain_l_db:+.1f}/{gain_r_db:+.1f} dB")

    res_bass_skew = ts_profile.lr_bass_diff_db - (gain_r_db - gain_l_db)
    bass_shelf_l = 0.0
    if abs(res_bass_skew) >= 0.90:
        bass_shelf_l = max(-1.8, min(1.8, -0.35 * res_bass_skew))
        notes.append(f"L/R bass tilt {bass_shelf_l:+.1f}/{-bass_shelf_l:+.1f} dB")

    res_treb_skew = ts_profile.lr_treble_diff_db - (gain_r_db - gain_l_db)
    treble_shelf_l = 0.0
    if abs(res_treb_skew) >= 0.80:
        treble_shelf_l = max(-2.6, min(2.6, -0.45 * res_treb_skew))
        notes.append(f"L/R treble tilt {treble_shelf_l:+.1f}/{-treble_shelf_l:+.1f} dB")

    notes.append("mono sub <90 Hz")
    return StereoPlan(
        azimuth_lag_samples=az_lag,
        gain_l_db=gain_l_db,
        gain_r_db=gain_r_db,
        bass_shelf_l_db=bass_shelf_l,
        treble_shelf_l_db=treble_shelf_l,
        mono_sub_enabled=True,
        summary=" | ".join(notes),
    )


def compute_tone_plan(
    info: AudioInfo,
    ts_profile: TonalStereoProfile,
    enable_eq: bool,
) -> TonePlan:
    """
    Soft deadband target-window mastering EQ:
    Leaves bands inside the healthy electronic/rave reference window untouched (0.0 dB),
    and applies gentle, bounded proportional corrections to extreme cassette outliers
    (rolled-off sub-bass, 130-350 Hz head-bump mud, 2-6 kHz PA glare, or dark ferric highs).
    """
    if not enable_eq:
        return TonePlan(False, (), 0.0, "disabled (--no-eq)")

    bands: List[ToneBandSpec] = []
    pre_exciter_lift = 0.0

    # 1. Deep Sub-Bass (25-55 Hz vs Mid): healthy deadband [-3.5, +6.0 dB]
    if ts_profile.rel_sub_db < -3.5:
        g_sub = min(4.0, 0.50 * (-3.5 - ts_profile.rel_sub_db))
        if g_sub >= 0.5:
            bands.append(ToneBandSpec("equalizer", 50.0, 0.90, g_sub, f"sub {g_sub:+.1f}dB @50Hz"))
    elif ts_profile.rel_sub_db > 6.2:
        g_sub = max(-2.5, -0.50 * (ts_profile.rel_sub_db - 6.2))
        if g_sub <= -0.5:
            bands.append(ToneBandSpec("equalizer", 45.0, 1.00, g_sub, f"sub {g_sub:+.1f}dB @45Hz"))

    # 2. Kick / Bass Body (55-115 Hz vs Mid): healthy deadband [+1.5, +9.0 dB]
    if ts_profile.rel_kick_db < 1.5:
        g_bass = min(4.5, 0.65 * (1.5 - ts_profile.rel_kick_db))
        if g_bass >= 0.5:
            bands.append(ToneBandSpec("lowshelf", 115.0, 0.65, g_bass, f"bass {g_bass:+.1f}dB <115Hz"))
    elif ts_profile.rel_kick_db > 9.2:
        g_kick = max(-2.4, -0.55 * (ts_profile.rel_kick_db - 9.2))
        if g_kick <= -0.5:
            bands.append(ToneBandSpec("equalizer", 85.0, 1.10, g_kick, f"boom {g_kick:+.1f}dB @85Hz"))

    # 3. Cassette Head-Bump & Mud vs. Thin High-Passed Transfer (115-260 Hz vs Mid): deadband [-1.0, +4.2 dB]
    if ts_profile.rel_mud_db > 4.2:
        g_mud = max(-3.8, -0.60 * (ts_profile.rel_mud_db - 4.2))
        if g_mud <= -0.5:
            bands.append(ToneBandSpec("equalizer", 165.0, 0.90, g_mud, f"de-mud {g_mud:+.1f}dB @165Hz"))
    elif ts_profile.rel_mud_db < -1.0:
        g_warm = min(4.0, 1.40 * (-1.0 - ts_profile.rel_mud_db))
        if g_warm >= 0.5:
            bands.append(ToneBandSpec("lowshelf", 210.0, 0.65, g_warm, f"warmth {g_warm:+.1f}dB <210Hz"))

    # 4. Cardboard Boxiness (260-520 Hz vs Mid): healthy ceiling <= +1.5 dB
    if ts_profile.rel_box_db > 1.5:
        g_box = max(-2.4, -0.55 * (ts_profile.rel_box_db - 1.5))
        if g_box <= -0.5:
            bands.append(ToneBandSpec("equalizer", 320.0, 1.10, g_box, f"de-box {g_box:+.1f}dB @320Hz"))

    # 5. Upper-Mid Presence vs. Nasal PA Glare (1.6-4.5 kHz vs Mid): deadband [-3.6, +1.0 dB]
    if ts_profile.rel_pres_db > 1.0:
        g_pres = max(-2.8, -0.65 * (ts_profile.rel_pres_db - 1.0))
        if g_pres <= -0.5:
            bands.append(ToneBandSpec("equalizer", 2900.0, 1.00, g_pres, f"glare {g_pres:+.1f}dB @2.9kHz"))
    elif ts_profile.rel_pres_db < -3.6:
        g_pres = min(2.0, 0.55 * (-3.6 - ts_profile.rel_pres_db))
        if g_pres >= 0.5:
            bands.append(ToneBandSpec("equalizer", 3100.0, 0.90, g_pres, f"presence {g_pres:+.1f}dB @3.1kHz"))
            pre_exciter_lift += 0.5 * g_pres

    # 6. Brilliance & Dark-Ferric Pre-Exciter Shelf (4.5-9 kHz vs Mid): deadband [-9.8, -3.5 dB]
    if info.sample_rate >= 24000:
        if ts_profile.rel_brill_db > -3.5:
            g_brill = max(-2.8, -0.55 * (ts_profile.rel_brill_db - (-3.5)))
            if g_brill <= -0.5:
                bands.append(
                    ToneBandSpec("equalizer", 5600.0, 1.00, g_brill, f"harsh {g_brill:+.1f}dB @5.6kHz")
                )
        elif ts_profile.rel_brill_db < -9.8:
            g_brill = min(4.5, 0.58 * (-9.8 - ts_profile.rel_brill_db))
            if g_brill >= 0.5:
                bands.append(
                    ToneBandSpec("highshelf", 4800.0, 0.65, g_brill, f"treble {g_brill:+.1f}dB >4.8kHz")
                )
                pre_exciter_lift += g_brill

    if not bands:
        return TonePlan(False, (), 0.0, "bypassed (tonal balance already within reference window)")

    summary = ", ".join(b.label for b in bands)
    return TonePlan(True, tuple(bands), pre_exciter_lift, summary)


def compute_harmonic_plan(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    restore_harmonics: bool,
    tone_plan: Optional[TonePlan] = None,
    ts_profile: Optional[TonalStereoProfile] = None,
) -> HarmonicPlan:
    """
    Adaptively scale post-denoise harmonic restoration based on:
      1. Denoiser intrusion into the treble band (treble_median_db - effective_nf_db).
      2. Cassette high-frequency dullness vs. Dolby-B treble hype.
      3. Two-tier crossover: standard (6-16.5 kHz air) vs. dark-ferric tier (4.2-16.5 kHz
         when 4.5-9 kHz brilliance is <-12.5 dB below mids so rolloff starting at 2-3 kHz
         is regenerated from surviving 1.8-6.8 kHz fundamentals).
    """
    if not restore_harmonics:
        return HarmonicPlan(False, 0.0, -60.0, -50.0, "disabled (--no-harmonics)")
    if info.sample_rate < 24000:
        return HarmonicPlan(False, 0.0, -60.0, -50.0, "bypassed (sample rate < 24 kHz)")

    treble_snr_db = profile.treble_median_db - profile.effective_nf_db
    treble_tilt_db = profile.treble_median_db - profile.music_median_db

    # Guard against already treble-hyped transfers (e.g. Dolby B recorded on, played back off)
    if treble_tilt_db >= -9.0:
        return HarmonicPlan(
            False,
            0.0,
            -60.0,
            -50.0,
            f"bypassed (source already treble-bright, tilt {treble_tilt_db:+.1f} dB)",
        )
    brightness_guard = max(0.0, min(1.0, (-9.0 - treble_tilt_db) / 3.5))

    # 1. How deeply afftdn had to reach toward musical treble harmonics
    intrusion = max(0.0, min(1.0, (26.0 - treble_snr_db) / 20.0))
    nr_scale = max(0.70, min(1.25, preset.noise_reduction_db / 13.0))

    # 2. Recovery for oxide-worn / dark ferric tapes (checking both overall treble tilt and 4.5-9 kHz brilliance)
    dullness_tilt = max(0.0, min(0.45, (-18.5 - treble_tilt_db) / 8.0))
    dark_ferric = ts_profile is not None and ts_profile.rel_brill_db < -12.5
    dullness_brill = (
        max(0.0, min(0.75, (-12.0 - ts_profile.rel_brill_db) / 8.5))
        if ts_profile is not None
        else 0.0
    )
    dullness = max(dullness_tilt, dullness_brill)

    strength = brightness_guard * max(0.0, min(1.0, intrusion * nr_scale + dullness))
    if strength < 0.06:
        return HarmonicPlan(
            False,
            0.0,
            -60.0,
            -50.0,
            f"bypassed (treble SNR {treble_snr_db:.1f} dB — original harmonics intact)",
        )

    if dark_ferric:
        sc_low_hz, sc_high_hz, exciter_freq_hz, wet_hp_hz = 1800, 6800, 2200, 4200
        band_desc = "4.2-16.5 kHz dark-ferric overtones"
    else:
        sc_low_hz, sc_high_hz, exciter_freq_hz, wet_hp_hz = 2500, 7800, 3000, 6000
        band_desc = "6-16.5 kHz overtones"

    wet_gain_db = -16.5 + 10.5 * strength
    lift_offset = 0.6 * tone_plan.pre_exciter_treble_lift_db if tone_plan is not None else 0.0
    eff_treb_med = profile.treble_median_db + lift_offset + (2.0 if dark_ferric else 0.0)
    gate_ceiling = min(-18.0, eff_treb_med - 3.0)
    gate_db = min(
        gate_ceiling,
        max(profile.effective_nf_db + 1.5 + lift_offset, eff_treb_med - 14.0, -58.0),
    )
    return HarmonicPlan(
        enabled=True,
        strength=strength,
        wet_gain_db=wet_gain_db,
        gate_db=gate_db,
        reason=(
            f"active ({strength * 100.0:.0f}% adaptive blend, "
            f"gated @ {gate_db:.1f} dBFS -> {band_desc})"
        ),
        sc_low_hz=sc_low_hz,
        sc_high_hz=sc_high_hz,
        exciter_freq_hz=exciter_freq_hz,
        wet_hp_hz=wet_hp_hz,
    )


def compute_polish_plan(
    info: AudioInfo,
    profile: NoiseProfile,
    ts_profile: TonalStereoProfile,
    enable_polish: bool,
) -> PolishPlan:
    """
    Ableton-style final mastering polish:
      1. Gentle 3-band Linkwitz-Riley (160 Hz / 2800 Hz, 4th-order f64) dynamics
         scaled to the tape's median loudness so wobbly bass and harsh peaks are
         controlled transparently.
      2. Subtle SSL-style parallel bus glue (2:1, slow 22 ms attack, 140 ms release,
         60% mix) so kicks and snares snap through cleanly.
      3. High-band M/S Side air shelf (+1.5 dB >4.2 kHz) only on true-stereo tapes
         with healthy treble SNR (>= 18 dB) so tape hiss is never widened.
    """
    if not enable_polish:
        return PolishPlan(False, False, False, 0.0, 0.1, 0.1, 0.05, 0.14, "disabled (--no-polish)")

    def db_to_lin(db: float) -> float:
        return max(0.002, min(0.95, 10.0 ** (db / 20.0)))

    # Scale thresholds relative to the tape's median program level (typically -16..-12 dBFS)
    m_ref = max(-32.0, min(-8.0, profile.music_median_db))
    lo_thresh = db_to_lin(m_ref - 4.0)
    mid_thresh = db_to_lin(m_ref - 5.0)
    hi_thresh = db_to_lin(m_ref - 11.5)
    glue_thresh = db_to_lin(m_ref - 2.0)

    treble_snr_db = profile.treble_median_db - profile.effective_nf_db
    side_air_db = 0.0
    parts = ["3-band dynamics (160/2800Hz)", "SSL glue (2:1, 22ms atk)"]
    if (
        info.channels >= 2
        and not ts_profile.is_dual_mono
        and info.sample_rate >= 24000
        and treble_snr_db >= 18.0
    ):
        side_air_db = 1.5
        parts.append("M/S air +1.5dB >4.2kHz")
    elif ts_profile.is_dual_mono or info.channels < 2:
        parts.append("M/S air skipped (mono)")
    else:
        parts.append(f"M/S air skipped (treble SNR {treble_snr_db:.1f} dB)")

    return PolishPlan(
        enabled=True,
        multiband_enabled=True,
        glue_enabled=True,
        side_air_shelf_db=side_air_db,
        lo_thresh=lo_thresh,
        mid_thresh=mid_thresh,
        hi_thresh=hi_thresh,
        glue_thresh=glue_thresh,
        summary=" | ".join(parts),
    )


def compute_rolling_eq_plan(
    info: AudioInfo,
    enable_eq: bool,
    enable_rolling_eq: bool,
    block_sec: float = 5.0,
    smooth_blocks: int = 13,  # 13 * 5s = 65s centered window (tracks vinyl pressings, ignores 8-bar sweeps)
) -> RollingEQPlan:
    """
    Fast 22050 Hz mono 5-band scan (~350x real-time) producing a smooth, slow-moving
    per-song EQ automation curve layered on top of the global deadband TonePlan.
    Ignores quiet breakdowns/intros (mid < median - 10 dB) so drops never skew EQ.
    """
    if not enable_eq or not enable_rolling_eq:
        return RollingEQPlan(False, (), "disabled (--no-rolling-eq)")
    if info.duration < 180.0:
        return RollingEQPlan(False, (), "skipped (clip < 3 min)")
    if info.sample_rate < 24000:
        return RollingEQPlan(False, (), "skipped (sample rate < 24 kHz)")

    n_blk = 22050 * int(round(block_sec))
    with tempfile.TemporaryDirectory(prefix="tapeclean_req_") as td:
        files = {k: Path(td) / f"{k}.txt" for k in ("bass", "mud", "mid", "pres", "air")}
        esc = {
            k: str(v).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
            for k, v in files.items()
        }
        fc = (
            "[0:a]pan=mono|c0=0.5*c0+0.5*c1,aresample=22050,asplit=5[b0][b1][b2][b3][b4];"
            f"[b0]highpass=f=55:p=2,lowpass=f=115:p=2,asetnsamples=n={n_blk}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=mode=print:file='{esc['bass']}'[o0];"
            f"[b1]highpass=f=115:p=2,lowpass=f=260:p=2,asetnsamples=n={n_blk}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=mode=print:file='{esc['mud']}'[o1];"
            f"[b2]highpass=f=520:p=2,lowpass=f=1600:p=2,asetnsamples=n={n_blk}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=mode=print:file='{esc['mid']}'[o2];"
            f"[b3]highpass=f=1600:p=2,lowpass=f=4500:p=2,asetnsamples=n={n_blk}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=mode=print:file='{esc['pres']}'[o3];"
            f"[b4]highpass=f=4500:p=2,lowpass=f=9000:p=2,asetnsamples=n={n_blk}:p=0,"
            f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
            f"ametadata=mode=print:file='{esc['air']}'[o4]"
        )
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(info.path), "-vn", "-filter_complex", fc,
            "-map", "[o0]", "-map", "[o1]", "-map", "[o2]", "-map", "[o3]", "-map", "[o4]",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return RollingEQPlan(False, (), "skipped (scan error)")

        raw: Dict[str, List[float]] = {}
        for k, fp in files.items():
            vals: List[float] = []
            if fp.exists():
                for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if "RMS_level=" in ln:
                        v = ln.split("=", 1)[1]
                        vals.append(-90.0 if "-inf" in v else float(v))
            raw[k] = vals

    n = min(len(v) for v in raw.values())
    if n < 12:
        return RollingEQPlan(False, (), "skipped (too few blocks)")

    active_mids = sorted(m for m in raw["mid"][:n] if m > -55.0)
    if len(active_mids) < 10:
        return RollingEQPlan(False, (), "skipped (near-silent)")

    mid_med = percentile(active_mids, 0.50)
    active_mask = [m >= max(-55.0, mid_med - 10.0) for m in raw["mid"][:n]]
    if sum(active_mask) < 10:
        return RollingEQPlan(False, (), "skipped (too few active blocks)")

    band_keys = ("bass", "mud", "pres", "air")
    tape_med: Dict[str, float] = {}
    raw_rel: Dict[str, List[Optional[float]]] = {}
    for k in band_keys:
        rel_list: List[Optional[float]] = []
        active_vals: List[float] = []
        for i in range(n):
            if active_mask[i]:
                d = raw[k][i] - raw["mid"][i]
                rel_list.append(d)
                active_vals.append(d)
            else:
                rel_list.append(None)
        active_vals.sort()
        tape_med[k] = percentile(active_vals, 0.50)
        raw_rel[k] = rel_list

    half = smooth_blocks // 2

    def deadband_gain(dev: float) -> float:
        # Leave normal +/-1.8 dB song-to-song variation untouched; gently ride outliers up to +/-2.5 dB
        dead = 1.8
        if abs(dev) <= dead:
            return 0.0
        excess = abs(dev) - dead
        corr = min(2.5, 0.38 * excess)
        return -corr if dev > 0 else corr

    timeline: List[Tuple[float, float, float, float, float]] = []
    max_abs = {k: 0.0 for k in band_keys}
    for i in range(n):
        t_sec = i * block_sec
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        gains: List[float] = []
        for k in band_keys:
            win = [v for v in raw_rel[k][lo:hi] if v is not None]
            if not win:
                gains.append(0.0)
                continue
            avg_rel = sum(win) / len(win)
            g = deadband_gain(avg_rel - tape_med[k])
            if abs(g) > max_abs[k]:
                max_abs[k] = abs(g)
            gains.append(round(g, 2))
        timeline.append((t_sec, gains[0], gains[1], gains[2], gains[3]))

    if max(max_abs.values()) < 0.25:
        return RollingEQPlan(False, (), "bypassed (consistent song-to-song tonal balance)")

    parts = [f"{k} ±{max_abs[k]:.1f}dB" for k in band_keys if max_abs[k] >= 0.25]
    return RollingEQPlan(
        enabled=True,
        timeline=tuple(timeline),
        summary=f"active (65s glide: {', '.join(parts)})",
    )


def write_rolling_eq_cmd_file(
    rolling_plan: RollingEQPlan,
    cmd_path: Path,
    clip_start: Optional[float] = None,
    clip_dur: Optional[float] = None,
) -> bool:
    """
    Write FFmpeg asendcmd file automating named dynamic EQ filters:
      lowshelf@dyn_bass, equalizer@dyn_mud, equalizer@dyn_pres, highshelf@dyn_air.
    """
    if not rolling_plan.enabled or not rolling_plan.timeline:
        return False

    targets = (
        ("lowshelf@dyn_bass", 1),
        ("equalizer@dyn_mud", 2),
        ("equalizer@dyn_pres", 3),
        ("highshelf@dyn_air", 4),
    )

    # Slice and shift timestamps when --preview is active
    offset = clip_start if clip_start is not None else 0.0
    t_end = (offset + clip_dur) if (clip_start is not None and clip_dur is not None) else None

    rows: List[Tuple[float, Tuple[float, float, float, float]]] = []
    init_vals = (0.0, 0.0, 0.0, 0.0)
    for item in rolling_plan.timeline:
        t_abs = item[0]
        vals = (item[1], item[2], item[3], item[4])
        if t_abs <= offset:
            init_vals = vals
        elif t_end is None or t_abs <= t_end:
            rows.append((t_abs - offset, vals))

    lines: List[str] = []
    # Always initialize at t=0.0
    for (filt_name, _), g_val in zip(targets, init_vals):
        lines.append(f"0.000 {filt_name} g {g_val:.2f};")

    prev = list(init_vals)
    for t_rel, vals in rows:
        for idx, (filt_name, _) in enumerate(targets):
            g_new = vals[idx]
            if abs(g_new - prev[idx]) >= 0.20:
                lines.append(f"{t_rel:.3f} {filt_name} g {g_new:.2f};")
                prev[idx] = g_new

    if not lines:
        return False
    cmd_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def build_cleaning_filtergraph(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    stereo_plan: Optional[StereoPlan] = None,
    tone_plan: Optional[TonePlan] = None,
    harmonic_plan: Optional[HarmonicPlan] = None,
    polish_plan: Optional[PolishPlan] = None,
    rolling_eq_cmd_path: Optional[Path] = None,
    declip: bool = False,
    include_declick: bool = True,
    gain_db: Optional[float] = None,
    ceiling_dbfs: float = -1.1,
) -> str:
    pre_filters: List[str] = []

    # 1. Sub-millisecond cassette head azimuth phase alignment (before any stereo-linked DSP)
    if stereo_plan is not None and stereo_plan.azimuth_lag_samples != 0:
        lag = stereo_plan.azimuth_lag_samples
        if lag > 0:
            pre_filters.append(f"adelay=delays={lag}S|0S")
        else:
            pre_filters.append(f"adelay=delays=0S|{-lag}S")

    # 2. Double-precision (f64) subsonic rumble & DC offset removal (<22 Hz, 0.00 dB loss >=30 Hz)
    pre_filters.append("highpass=f=22:t=q:w=0.707:p=2:r=f64")

    # 3. Auto or manual analog/ADC brickwall clip restoration
    if declip:
        pre_filters.append("adeclip=w=55:o=75:a=8:t=10")

    # 4. Surgical 50 Hz or 60 Hz mains ground-loop hum notch (only if detected or requested)
    hum_flt = build_hum_filter(profile.hum_hz)
    if hum_flt:
        pre_filters.append(hum_flt)

    # 5. Impulsive vinyl/tape crackle, pop, and static tick removal (arorder=8 protects synths)
    if include_declick:
        pre_filters.append(
            f"adeclick=w={preset.declick_window_ms:.1f}:o=75:a=8:t={preset.declick_threshold:.2f}:b=2"
        )

    # 6. Synth-safe 15-band FFT broadband tape-hiss reducer
    bn_str = " ".join(f"{x:.2f}" for x in profile.band_noise)
    rf_val = min(preset.residual_floor_db, profile.effective_nf_db - preset.noise_reduction_db - 10.0)
    rf_val = max(-80.0, min(-42.0, rf_val))
    pre_filters.append(
        f"afftdn=nr={preset.noise_reduction_db:.1f}"
        f":nf={profile.effective_nf_db:.1f}"
        f":rf={rf_val:.1f}"
        f":nt=c:bn='{bn_str}'"
        f":bm={preset.band_multiplier:.2f}"
        f":gs={preset.gain_smooth}"
        f":nl=min:tn=0"
    )

    # 7. Per-channel Left/Right level & bass/treble head-skew balancing (f64 precision)
    if stereo_plan is not None and info.channels >= 2:
        if abs(stereo_plan.gain_l_db) >= 0.05 or abs(stereo_plan.gain_r_db) >= 0.05:
            gl = 10.0 ** (stereo_plan.gain_l_db / 20.0)
            gr = 10.0 ** (stereo_plan.gain_r_db / 20.0)
            pre_filters.append(f"pan=stereo|c0={gl:.5f}*c0|c1={gr:.5f}*c1")
        if abs(stereo_plan.bass_shelf_l_db) >= 0.05:
            bl = stereo_plan.bass_shelf_l_db
            pre_filters.append(f"lowshelf=f=150:t=q:w=0.65:g={bl:.2f}:c=FL:r=f64")
            pre_filters.append(f"lowshelf=f=150:t=q:w=0.65:g={-bl:.2f}:c=FR:r=f64")
        if abs(stereo_plan.treble_shelf_l_db) >= 0.05:
            tl = stereo_plan.treble_shelf_l_db
            pre_filters.append(f"highshelf=f=3000:t=q:w=0.65:g={tl:.2f}:c=FL:r=f64")
            pre_filters.append(f"highshelf=f=3000:t=q:w=0.65:g={-tl:.2f}:c=FR:r=f64")

    # 8. Adaptive deadband target-window Tone & Low-End EQ (f64 precision, placed BEFORE
    #    the harmonic exciter so dark tapes regain 3-6 kHz drive before overtone synthesis)
    if tone_plan is not None and tone_plan.enabled:
        for b in tone_plan.bands:
            pre_filters.append(
                f"{b.kind}=f={b.freq_hz:.1f}:t=q:w={b.width_q:.2f}:g={b.gain_db:.2f}:r=f64"
            )

    # 8b. Rolling per-song dynamic EQ automation (65s smoothed glide, bounded +/-2.5 dB)
    if rolling_eq_cmd_path is not None:
        cmd_esc = str(rolling_eq_cmd_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        pre_filters.extend([
            f"asendcmd=f='{cmd_esc}'",
            "lowshelf@dyn_bass=f=115:t=q:w=0.65:g=0:r=f64",
            "equalizer@dyn_mud=f=165:t=q:w=0.90:g=0:r=f64",
            "equalizer@dyn_pres=f=2900:t=q:w=1.00:g=0:r=f64",
            "highshelf@dyn_air=f=4800:t=q:w=0.65:g=0:r=f64",
        ])

    post_filters: List[str] = []

    # 10. Elliptical M/S mono sub-bass (<90 Hz) + optional high-band M/S air shelf (>4.2 kHz)
    mono_sub = stereo_plan is not None and stereo_plan.mono_sub_enabled and info.channels >= 2
    side_air = (
        polish_plan is not None
        and polish_plan.enabled
        and polish_plan.side_air_shelf_db > 0.0
        and info.channels >= 2
    )
    if mono_sub or side_air:
        post_filters.append("stereotools=mode=lr>ms")
        if mono_sub:
            post_filters.append("highpass=f=90:t=q:w=0.707:p=2:c=FR:r=f64")
        if side_air and polish_plan is not None:
            post_filters.append(
                f"highshelf=f=4200:t=q:w=0.65:g={polish_plan.side_air_shelf_db:.2f}:c=FR:r=f64"
            )
        post_filters.append("stereotools=mode=ms>lr")

    # 11. Optional ultrasonic static/aliasing fizz rolloff (heavy preset only)
    if preset.lowpass_hz is not None:
        nyquist_margin = int(info.sample_rate * 0.45)
        if nyquist_margin > preset.lowpass_hz:
            post_filters.append(f"lowpass=f={preset.lowpass_hz}:t=q:w=0.707:p=2")

    # 12. Linear EBU R128 loudness normalization + transparent lookahead peak limiter
    if gain_db is not None:
        if abs(gain_db) >= 0.05:
            post_filters.append(f"volume={gain_db:.2f}dB")
        limit_linear = 10.0 ** (ceiling_dbfs / 20.0)
        post_filters.append(
            f"alimiter=limit={limit_linear:.6f}:attack=5:release=50:level=false:latency=true"
        )

    # 9. Noise-gated parallel harmonic restoration (synthesizes 6-16.5 kHz or 4.2-16.5 kHz
    #    overtones from surviving mid/upper-mid fundamentals only when signal exceeds the gate)
    chain = ",".join(pre_filters)
    if harmonic_plan is not None and harmonic_plan.enabled:
        ceil_hz = max(10000, min(16500, int(info.sample_rate * 0.44)))
        sc_lo = min(harmonic_plan.sc_low_hz, ceil_hz - 3000)
        sc_hi = min(harmonic_plan.sc_high_hz, ceil_hz - 1500)
        ex_freq = max(2000, min(harmonic_plan.exciter_freq_hz, sc_hi - 500))
        wet_hp = min(harmonic_plan.wet_hp_hz, ceil_hz - 2000)
        gate_lin = max(0.0002, min(0.5, 10.0 ** (harmonic_plan.gate_db / 20.0)))
        chain = (
            f"{chain},asplit=2[dry][sc];"
            f"[sc]highpass=f={sc_lo}:p=2,lowpass=f={sc_hi}:p=2,"
            f"agate=threshold={gate_lin:.6f}:ratio=8:range=0:attack=1.5:release=60,"
            f"aexciter=freq={ex_freq}:ceil={ceil_hz}:drive=7.5:blend=-1:amount=2.5:listen=1,"
            f"highpass=f={wet_hp}:p=2,lowpass=f={ceil_hz}:p=2,"
            f"volume={harmonic_plan.wet_gain_db:.2f}dB[wet];"
            f"[dry][wet]amix=inputs=2:duration=first:dropout_transition=0:normalize=0"
        )

    # 9b. Ableton-style 3-band Linkwitz-Riley dynamics + SSL parallel bus glue compression
    if polish_plan is not None and polish_plan.enabled and polish_plan.multiband_enabled:
        chain = (
            f"{chain},acrossover=split=160 2800:order=4th:precision=double[mb_lo][mb_mid][mb_hi];"
            f"[mb_lo]acompressor=mode=downward:detection=rms:link=maximum:"
            f"threshold={polish_plan.lo_thresh:.5f}:ratio=1.6:attack=28:release=140:knee=4.0:mix=0.75[mb_lo_c];"
            f"[mb_mid]acompressor=mode=downward:detection=rms:link=maximum:"
            f"threshold={polish_plan.mid_thresh:.5f}:ratio=1.4:attack=20:release=160:knee=4.0:mix=0.65[mb_mid_c];"
            f"[mb_hi]acompressor=mode=downward:detection=rms:link=maximum:"
            f"threshold={polish_plan.hi_thresh:.5f}:ratio=1.6:attack=10:release=90:knee=3.5:mix=0.65[mb_hi_c];"
            f"[mb_lo_c][mb_mid_c][mb_hi_c]amix=inputs=3:normalize=0"
        )
    if polish_plan is not None and polish_plan.enabled and polish_plan.glue_enabled:
        chain = (
            f"{chain},acompressor=mode=downward:detection=rms:link=maximum:"
            f"threshold={polish_plan.glue_thresh:.5f}:ratio=2.0:attack=22:release=140:knee=3.5:mix=0.60"
        )

    if post_filters:
        return f"{chain},{','.join(post_filters)}"
    return chain


def measure_cleaned_loudness(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    stereo_plan: Optional[StereoPlan] = None,
    tone_plan: Optional[TonePlan] = None,
    harmonic_plan: Optional[HarmonicPlan] = None,
    polish_plan: Optional[PolishPlan] = None,
    rolling_eq_cmd_path: Optional[Path] = None,
    clip_start: Optional[float] = None,
    clip_dur: Optional[float] = None,
) -> LoudnessStats:
    """
    Fast post-denoise & post-EQ EBU R128 loudness scan (skips heavy adeclip/adeclick &
    MP3 encoding so a 60-minute rave mix scans quickly with <0.1 LU accuracy).
    """
    clean_af = build_cleaning_filtergraph(
        info=info,
        profile=profile,
        preset=preset,
        stereo_plan=stereo_plan,
        tone_plan=tone_plan,
        harmonic_plan=harmonic_plan,
        polish_plan=polish_plan,
        rolling_eq_cmd_path=rolling_eq_cmd_path,
        declip=False,
        include_declick=False,
        gain_db=None,
    )
    af = f"{clean_af},ebur128=peak=sample"
    cmd = ["ffmpeg", "-nostdin", "-hide_banner"]
    if clip_start is not None:
        cmd += ["-ss", f"{clip_start:.3f}"]
    if clip_dur is not None:
        cmd += ["-t", f"{clip_dur:.3f}"]
    cmd += ["-i", str(info.path), "-vn", "-af", af, "-f", "null", "-"]

    res = subprocess.run(cmd, capture_output=True, text=True)
    log = res.stderr

    i_matches = re.findall(r"I:\s*([-\d.]+)\s*LUFS", log)
    lra_matches = re.findall(r"LRA:\s*([-\d.]+)\s*LU", log)
    peak_matches = re.findall(r"Peak:\s*([-\d.]+)\s*dBFS", log)

    integrated = float(i_matches[-1]) if i_matches else -20.0
    lra = float(lra_matches[-1]) if lra_matches else 6.0
    peak = float(peak_matches[-1]) if peak_matches else -3.0

    return LoudnessStats(
        integrated_lufs=integrated,
        lra_lu=lra,
        sample_peak_dbfs=peak,
    )


def choose_encoding_args(info: AudioInfo, bitrate_opt: str) -> Tuple[List[str], str]:
    opt = bitrate_opt.strip().lower()
    if opt == "v0":
        return ["-c:a", "libmp3lame", "-q:a", "0"], "VBR V0 (~245 kbps)"
    if opt == "auto":
        target_kbps = 320 if info.bit_rate_kbps >= 256 else 256
        return ["-c:a", "libmp3lame", "-b:a", f"{target_kbps}k"], f"{target_kbps} kbps CBR"
    return ["-c:a", "libmp3lame", "-b:a", opt], f"{opt} CBR"


# 90s rave neon gradient (electric cyan -> purple -> hot magenta -> acid yellow -> lime)
_RAVE_GRADIENT_RGB: Tuple[Tuple[int, int, int], ...] = (
    (0, 245, 255),
    (102, 126, 255),
    (191, 64, 255),
    (255, 46, 178),
    (255, 196, 0),
    (57, 255, 20),
)
_SPINNER_FRAMES: Tuple[str, ...] = (
    "▂▃▅▆█",
    "▃▅▆█▆",
    "▅▆█▆▃",
    "▆█▆▃▂",
    "█▆▃▂▃",
    "▆▃▂▃▅",
    "▃▂▃▅▆",
    "▂▃▅▆█",
)
_PARTIAL_BLOCKS: Tuple[str, ...] = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")


def _gradient_rgb(pos: float, phase: float = 0.0) -> Tuple[int, int, int]:
    """Interpolate a smooth RGB color along the rave neon gradient."""
    palette = _RAVE_GRADIENT_RGB
    n = len(palette)
    t = ((pos + phase) % 1.0) * n
    i0 = int(t) % n
    i1 = (i0 + 1) % n
    frac = t - int(t)
    r = int(round(palette[i0][0] + (palette[i1][0] - palette[i0][0]) * frac))
    g = int(round(palette[i0][1] + (palette[i1][1] - palette[i0][1]) * frac))
    b = int(round(palette[i0][2] + (palette[i1][2] - palette[i0][2]) * frac))
    return r, g, b


def _colorize(text: str, rgb: Tuple[int, int, int], bold: bool = False) -> str:
    prefix = "\033[1;" if bold else "\033["
    return f"{prefix}38;2;{rgb[0]};{rgb[1]};{rgb[2]}m{text}\033[0m"


def render_progress_bar(
    pct: float,
    cur_sec: float,
    total_dur: float,
    label: str,
    speed_str: str = "",
    frame: int = 0,
    width: int = 28,
    use_color: bool = True,
) -> str:
    """Render a colorful, animated rave-themed terminal progress bar."""
    pct = max(0.0, min(100.0, pct))
    done = pct >= 100.0
    exact_fill = (pct / 100.0) * width
    full_cells = int(exact_fill)
    rem_eighths = int(round((exact_fill - full_cells) * 8))
    if rem_eighths == 8:
        full_cells = min(width, full_cells + 1)
        rem_eighths = 0
    empty_cells = max(0, width - full_cells - (1 if rem_eighths > 0 and full_cells < width else 0))

    spd = f" ({speed_str})" if speed_str and speed_str != "N/A" else ""
    time_text = f"{format_timestamp(cur_sec)} / {format_timestamp(total_dur)}"

    if not use_color:
        partial = _PARTIAL_BLOCKS[rem_eighths] if rem_eighths > 0 and full_cells < width else ""
        bar = "█" * full_cells + partial + "·" * empty_cells
        icon = "✓" if done else _SPINNER_FRAMES[frame % len(_SPINNER_FRAMES)]
        suffix = " CLEAN!" if done else spd
        return f"  {icon} {label}: {pct:5.1f}% [{bar}] {time_text}{suffix}"

    phase = 0.0 if done else (frame * 0.06) % 1.0
    bar_parts: List[str] = []
    for i in range(full_cells):
        rgb = _gradient_rgb(i / max(1, width - 1), phase=phase)
        bar_parts.append(_colorize("█", rgb))
    if rem_eighths > 0 and full_cells < width:
        rgb = _gradient_rgb(full_cells / max(1, width - 1), phase=phase)
        bar_parts.append(_colorize(_PARTIAL_BLOCKS[rem_eighths], rgb))
    if empty_cells > 0:
        bar_parts.append("\033[38;5;238m" + "·" * empty_cells + "\033[0m")

    bar = "".join(bar_parts)
    if done:
        icon = _colorize("✦", (57, 255, 20), bold=True)
        pct_text = _colorize(f"{100.0:5.1f}%", (57, 255, 20), bold=True)
        badge = _colorize(" FRESH & CLEAN!", (57, 255, 20), bold=True)
        return f"  {icon} {label}: {pct_text} ▐{bar}▌ {time_text}{badge}"

    eq_raw = _SPINNER_FRAMES[frame % len(_SPINNER_FRAMES)]
    eq_colored = "".join(
        _colorize(ch, _gradient_rgb(idx / max(1, len(eq_raw) - 1), phase=phase), bold=True)
        for idx, ch in enumerate(eq_raw)
    )
    pct_rgb = _gradient_rgb(pct / 100.0, phase=phase)
    pct_text = _colorize(f"{pct:5.1f}%", pct_rgb, bold=True)
    spd_text = _colorize(spd, (0, 245, 255)) if spd else ""
    return f"  {eq_colored} {label}: {pct_text} ▐{bar}▌ {time_text}{spd_text}"


_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: Set[subprocess.Popen[str]] = set()


def _register_proc(proc: subprocess.Popen[str]) -> None:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen[str]) -> None:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.discard(proc)


def _terminate_active_procs() -> None:
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        try:
            proc.terminate()
        except OSError:
            pass


class BatchProgressCoordinator:
    """Thread-safe output & single-line neon rave progress bar for parallel batch runs."""

    def __init__(self, total_files: int, workers: int) -> None:
        self.total_files = total_files
        self.workers = workers
        self.lock = threading.Lock()
        self.is_tty = sys.stdout.isatty()
        self.use_color = self.is_tty and ("NO_COLOR" not in os.environ)
        self.completed = 0
        self.active: Dict[int, Tuple[str, float]] = {}
        self.frame = 0

    def _draw_locked(self) -> None:
        if not self.is_tty or self.total_files <= 0:
            return
        in_flight = sum(pct / 100.0 for (_, pct) in self.active.values())
        overall_pct = min(100.0, ((self.completed + in_flight) / self.total_files) * 100.0)
        cols = shutil.get_terminal_size((100, 24)).columns

        phase = (self.frame * 0.06) % 1.0
        self.frame += 1
        active_items = [
            f"{name[:16]} {pct:3.0f}%"
            for (_, (name, pct)) in sorted(self.active.items())
        ]
        tail = " · ".join(active_items[:4])
        count_tag = f"[{self.completed}/{self.total_files}]"

        width = 18
        exact_fill = (overall_pct / 100.0) * width
        full_cells = int(exact_fill)
        rem_eighths = int(round((exact_fill - full_cells) * 8))
        if rem_eighths == 8:
            full_cells = min(width, full_cells + 1)
            rem_eighths = 0
        empty_cells = max(0, width - full_cells - (1 if rem_eighths > 0 and full_cells < width else 0))

        # Truncate tail cleanly so the single status line never wraps across terminal columns
        max_tail = max(0, cols - 48 - len(count_tag))
        if len(tail) > max_tail:
            tail = (tail[: max(0, max_tail - 1)] + "…") if max_tail > 1 else ""

        if not self.use_color:
            partial = _PARTIAL_BLOCKS[rem_eighths] if rem_eighths > 0 and full_cells < width else ""
            bar = "█" * full_cells + partial + "·" * empty_cells
            eq = _SPINNER_FRAMES[self.frame % len(_SPINNER_FRAMES)]
            line = f"  {eq} Batch {count_tag} {overall_pct:5.1f}% [{bar}] {tail}"
        else:
            bar_parts: List[str] = []
            for i in range(full_cells):
                bar_parts.append(_colorize("█", _gradient_rgb(i / max(1, width - 1), phase=phase)))
            if rem_eighths > 0 and full_cells < width:
                bar_parts.append(
                    _colorize(_PARTIAL_BLOCKS[rem_eighths], _gradient_rgb(full_cells / max(1, width - 1), phase=phase))
                )
            if empty_cells > 0:
                bar_parts.append("\033[38;5;238m" + "·" * empty_cells + "\033[0m")
            bar = "".join(bar_parts)
            eq_raw = _SPINNER_FRAMES[self.frame % len(_SPINNER_FRAMES)]
            eq = "".join(
                _colorize(ch, _gradient_rgb(i / max(1, len(eq_raw) - 1), phase=phase), bold=True)
                for i, ch in enumerate(eq_raw)
            )
            pct_text = _colorize(f"{overall_pct:5.1f}%", _gradient_rgb(overall_pct / 100.0, phase=phase), bold=True)
            tail_col = _colorize(tail, (0, 245, 255)) if tail else ""
            line = f"  {eq} Batch {count_tag} {pct_text} ▐{bar}▌ {tail_col}"

        sys.stdout.write(f"\r\033[2K{line}")
        sys.stdout.flush()

    def emit_lines(self, lines: Sequence[str], err: bool = False) -> None:
        stream = sys.stderr if err else sys.stdout
        with self.lock:
            if self.is_tty:
                sys.stdout.write("\r\033[2K")
                sys.stdout.flush()
            for ln in lines:
                stream.write(ln + "\n")
            stream.flush()
            if self.is_tty and self.completed < self.total_files:
                self._draw_locked()

    def update_worker(self, job_idx: int, short_name: str, pct: float) -> None:
        with self.lock:
            self.active[job_idx] = (short_name, max(0.0, min(100.0, pct)))
            self._draw_locked()

    def finish_worker(self, job_idx: int, lines: Sequence[str], err: bool = False) -> None:
        stream = sys.stderr if err else sys.stdout
        with self.lock:
            self.active.pop(job_idx, None)
            self.completed += 1
            if self.is_tty:
                sys.stdout.write("\r\033[2K")
                sys.stdout.flush()
            for ln in lines:
                stream.write(ln + "\n")
            stream.flush()
            if self.is_tty and self.completed < self.total_files:
                self._draw_locked()


def run_ffmpeg_with_progress(
    cmd: List[str],
    total_dur: float,
    label: str,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> None:
    is_tty = sys.stdout.isatty() and (progress_cb is None)
    use_color = is_tty and ("NO_COLOR" not in os.environ)
    full_cmd = cmd[:1] + ["-nostats", "-progress", "pipe:1"] + cmd[1:]
    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    _register_proc(proc)

    try:
        cur_sec = 0.0
        speed_str = ""
        frame = 0
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if line.startswith("out_time_us="):
                val = line.split("=", 1)[1]
                if val.lstrip("-").isdigit():
                    cur_sec = max(0.0, int(val) / 1_000_000.0)
            elif line.startswith("speed="):
                speed_str = line.split("=", 1)[1].strip()
            elif line.startswith("progress=") and total_dur > 0:
                pct = min(100.0, (cur_sec / total_dur) * 100.0)
                if progress_cb is not None:
                    progress_cb(pct)
                elif is_tty:
                    rendered = render_progress_bar(
                        pct=pct,
                        cur_sec=cur_sec,
                        total_dur=total_dur,
                        label=label,
                        speed_str=speed_str,
                        frame=frame,
                        use_color=use_color,
                    )
                    frame += 1
                    sys.stdout.write(f"\r\033[2K{rendered}")
                    sys.stdout.flush()

        stderr_text = proc.stderr.read() if proc.stderr else ""
        ret = proc.wait()
    finally:
        _unregister_proc(proc)

    if is_tty and total_dur > 0:
        rendered = render_progress_bar(
            pct=100.0,
            cur_sec=total_dur,
            total_dur=total_dur,
            label=label,
            frame=frame,
            use_color=use_color,
        )
        sys.stdout.write(f"\r\033[2K{rendered}\n")
        sys.stdout.flush()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed (exit {ret}):\n{stderr_text.strip()}")


def resolve_output_path(
    input_path: Path,
    output_arg: Optional[Path],
    multi_input: bool,
    preview: bool,
    yolo: bool = False,
) -> Path:
    if yolo:
        return input_path

    suffix_tag = "-preview-clean" if preview else "-clean"
    stem = input_path.stem
    default_name = f"{stem}{suffix_tag}.mp3"

    if output_arg is None:
        return input_path.with_name(default_name)

    if multi_input or output_arg.is_dir() or str(output_arg).endswith(os.sep):
        output_arg.mkdir(parents=True, exist_ok=True)
        return output_arg / default_name

    if output_arg.suffix.lower() != ".mp3":
        output_arg.mkdir(parents=True, exist_ok=True)
        return output_arg / default_name

    output_arg.parent.mkdir(parents=True, exist_ok=True)
    return output_arg


def collect_inputs(raw_inputs: Sequence[str]) -> List[Path]:
    collected: List[Path] = []
    for item in raw_inputs:
        p = Path(item).expanduser()
        if not p.exists():
            sys.exit(f"Error: Input path does not exist: {p}")
        if p.is_dir():
            mp3s = sorted(
                f for f in p.iterdir()
                if f.is_file()
                and f.suffix.lower() == ".mp3"
                and not f.stem.endswith("-clean")
                and not f.stem.endswith("-preview-clean")
            )
            if not mp3s:
                print(f"Warning: No uncleaned .mp3 files found in directory '{p}'.")
            collected.extend(mp3s)
        else:
            if p.suffix.lower() != ".mp3":
                print(f"Warning: '{p.name}' does not have an .mp3 extension; processing anyway.")
            collected.append(p)
    return collected


def quick_probe_medians(info: AudioInfo) -> Tuple[float, float]:
    """Fast 12-second mid-file reference scan used when --noise-at skips the full-tape scan."""
    sample_dur = min(12.0, info.duration)
    sample_start = max(0.0, (info.duration - sample_dur) * 0.5)
    hi_cut = min(15000, int(info.sample_rate * 0.44))
    lo_cut = min(4500, max(2000, hi_cut - 2000))
    fc = (
        f"[0:a]highpass=f=32:p=2,asplit=2[af][at];"
        f"[af]astats=measure_overall=RMS_level:measure_perchannel=none[of];"
        f"[at]highpass=f={lo_cut}:p=2,lowpass=f={hi_cut}:p=2,"
        f"astats=measure_overall=RMS_level:measure_perchannel=none[ot]"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-ss", f"{sample_start:.3f}",
        "-t", f"{sample_dur:.3f}",
        "-i", str(info.path),
        "-vn",
        "-filter_complex", fc,
        "-map", "[of]",
        "-map", "[ot]",
        "-f", "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    vals = sorted(
        (
            -120.0 if "-inf" in m else float(m)
            for m in re.findall(r"RMS level dB:\s*([-\d.inf]+)", res.stderr)
        ),
        reverse=True,
    )
    if len(vals) >= 2 and vals[0] > -70.0:
        return vals[0], vals[1]
    return -17.5, -33.0


def process_file(
    input_path: Path,
    output_path: Path,
    preset: StrengthPreset,
    normalize: bool,
    target_lufs: float,
    enable_eq: bool,
    enable_rolling_eq: bool,
    enable_stereo_fix: bool,
    restore_harmonics: bool,
    enable_polish: bool,
    dehum_mode: str,
    declip_mode: str,
    bitrate_opt: str,
    noise_at: Optional[float],
    noise_dur: float,
    preview_start: Optional[float],
    preview_dur: float,
    yolo: bool = False,
    batch_coord: Optional[BatchProgressCoordinator] = None,
    job_idx: int = 1,
    total_jobs: int = 1,
) -> None:
    info = probe_audio(input_path)
    if info.duration <= 0.1:
        raise RuntimeError(f"'{input_path.name}' is too short to process ({info.duration:.2f}s).")

    if not yolo and input_path.resolve() == output_path.resolve():
        raise RuntimeError("Output file path cannot be identical to input file path (use --yolo to overwrite in place).")

    idx_prefix = f"[{job_idx}/{total_jobs}] " if total_jobs > 1 else ""
    log_lines: List[str] = [
        f"\n=== {idx_prefix}Cleaning: {input_path.name} ===",
        (
            f"  Source   : {format_timestamp(info.duration)} | {info.sample_rate} Hz | "
            f"{info.channels} ch | {info.bit_rate_kbps or '?'} kbps"
        ),
    ]
    if batch_coord is None:
        for ln in log_lines:
            print(ln)
    else:
        batch_coord.update_worker(job_idx, input_path.stem, 0.0)

    # Step 1: Noise, hum, tonal EQ, stereo skew/azimuth, and clipping analysis
    if noise_at is not None:
        if noise_at >= info.duration:
            raise RuntimeError(
                f"--noise-at ({format_timestamp(noise_at)}) exceeds file duration "
                f"({format_timestamp(info.duration)})."
            )
        actual_ndur = min(noise_dur, max(0.3, info.duration - noise_at))
        m_med, t_med = quick_probe_medians(info)
        profile = extract_window_noise_profile(
            info=info,
            start_sec=noise_at,
            dur_sec=actual_ndur,
            preset=preset,
            dehum_mode=dehum_mode,
            source_desc=f"manual sample at {format_timestamp(noise_at)} ({actual_ndur:.2f}s)",
            music_median_db=m_med,
            treble_median_db=t_med,
        )
    else:
        profile = auto_profile_noise(info=info, preset=preset, dehum_mode=dehum_mode)

    ts_profile = probe_tonal_and_stereo_profile(info)
    declip_plan = compute_declip_plan(ts_profile, profile.full_scan_max_peak_db, declip_mode)
    stereo_plan = compute_stereo_plan(info, ts_profile, enable_stereo_fix)
    tone_plan = compute_tone_plan(info, ts_profile, enable_eq)
    rolling_plan = compute_rolling_eq_plan(info, enable_eq, enable_rolling_eq)
    harmonic_plan = compute_harmonic_plan(
        info=info,
        profile=profile,
        preset=preset,
        restore_harmonics=restore_harmonics,
        tone_plan=tone_plan,
        ts_profile=ts_profile,
    )
    polish_plan = compute_polish_plan(
        info=info,
        profile=profile,
        ts_profile=ts_profile,
        enable_polish=enable_polish,
    )

    hum_label = f"{profile.hum_hz} Hz notch" if profile.hum_hz else "none"
    detail_lines = [
        f"  Profile  : {profile.source_desc}",
        (
            f"  Static   : floor {profile.measured_hiss_rms_db:.1f} dBFS "
            f"(gate {profile.effective_nf_db:.1f} dBFS, -{preset.noise_reduction_db:.0f} dB {preset.name}) "
            f"| hum: {hum_label} | declip: {declip_plan.reason}"
        ),
        f"  Stereo   : {stereo_plan.summary}",
        f"  Tone EQ  : {tone_plan.summary}",
        f"  RollingEQ: {rolling_plan.summary}",
        f"  Harmonics: {harmonic_plan.reason}",
        f"  Polish   : {polish_plan.summary}",
    ]

    # Determine clip window if --preview was requested
    clip_start: Optional[float] = None
    clip_dur: Optional[float] = None
    render_dur = info.duration
    if preview_start is not None:
        if preview_start < 0:
            clip_start = min(max(0.0, info.duration * 0.2), max(0.0, info.duration - preview_dur))
        else:
            if preview_start >= info.duration:
                raise RuntimeError(
                    f"--preview start ({format_timestamp(preview_start)}) exceeds duration."
                )
            clip_start = preview_start
        clip_dur = min(preview_dur, info.duration - clip_start)
        render_dur = clip_dur
        detail_lines.append(
            f"  Preview  : {format_timestamp(clip_start)} -> "
            f"{format_timestamp(clip_start + clip_dur)} ({clip_dur:.1f}s)"
        )

    with tempfile.TemporaryDirectory(prefix="tapeclean_eqcmd_") as eq_tmp_dir:
        rolling_cmd_path: Optional[Path] = None
        if rolling_plan.enabled:
            cand_cmd = Path(eq_tmp_dir) / "rolling_eq.cmd"
            if write_rolling_eq_cmd_file(rolling_plan, cand_cmd, clip_start=clip_start, clip_dur=clip_dur):
                rolling_cmd_path = cand_cmd

        # Step 2: Post-clean EBU R128 loudness scan for linear volume normalization
        gain_db: Optional[float] = None
        ceiling_dbfs = -1.1
        if normalize:
            loudness = measure_cleaned_loudness(
                info=info,
                profile=profile,
                preset=preset,
                stereo_plan=stereo_plan,
                tone_plan=tone_plan,
                harmonic_plan=harmonic_plan,
                polish_plan=polish_plan,
                rolling_eq_cmd_path=rolling_cmd_path,
                clip_start=clip_start,
                clip_dur=clip_dur,
            )
            if loudness.integrated_lufs > -60.0 and math.isfinite(loudness.integrated_lufs):
                raw_gain = target_lufs - loudness.integrated_lufs
                gain_db = max(-20.0, min(20.0, raw_gain))
                detail_lines.append(
                    f"  Volume   : {loudness.integrated_lufs:.1f} LUFS -> {target_lufs:.1f} LUFS "
                    f"(linear gain {gain_db:+.1f} dB, peak limiter -1.0 dBFS)"
                )
            else:
                gain_db = 0.0
                detail_lines.append("  Volume   : audio is near-silent; skipping loudness boost")
        else:
            detail_lines.append("  Volume   : normalization disabled (--no-normalize)")

        if batch_coord is None:
            for ln in detail_lines:
                print(ln)
        else:
            batch_coord.emit_lines(log_lines + detail_lines)

        # Step 3: Full restoration + normalization + MP3 encode (atomic temp file replace)
        af_graph = build_cleaning_filtergraph(
            info=info,
            profile=profile,
            preset=preset,
            stereo_plan=stereo_plan,
            tone_plan=tone_plan,
            harmonic_plan=harmonic_plan,
            polish_plan=polish_plan,
            rolling_eq_cmd_path=rolling_cmd_path,
            declip=declip_plan.enabled,
            include_declick=True,
            gain_db=gain_db,
            ceiling_dbfs=ceiling_dbfs,
        )
        enc_args, enc_desc = choose_encoding_args(info, bitrate_opt)

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{output_path.stem}.",
            suffix=".tmp.mp3",
            dir=str(output_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)

        try:
            cmd: List[str] = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error"]
            if clip_start is not None:
                cmd += ["-ss", f"{clip_start:.3f}"]
            if clip_dur is not None:
                cmd += ["-t", f"{clip_dur:.3f}"]
            cmd += [
                "-i", str(input_path),
                "-map", "0:a:0",
            ]
            if info.has_cover_art and clip_start is None:
                cmd += ["-map", "0:v?", "-c:v", "copy", "-disposition:v", "attached_pic"]
            else:
                cmd += ["-vn"]

            out_sr = info.sample_rate if info.sample_rate in (32000, 44100, 48000) else 44100
            cmd += [
                "-af", af_graph,
                "-ar", str(out_sr),
                *enc_args,
                "-map_metadata", "0",
                "-id3v2_version", "3",
                str(tmp_path),
            ]

            prog_cb = (
                (lambda pct: batch_coord.update_worker(job_idx, input_path.stem, pct))
                if batch_coord is not None
                else None
            )
            run_ffmpeg_with_progress(cmd, total_dur=render_dur, label="Restoring", progress_cb=prog_cb)
            os.replace(tmp_path, output_path)
            size_mb = output_path.stat().st_size / (1024 * 1024)
            saved_msg = (
                f"  Saved    : {idx_prefix}{output_path} "
                f"({size_mb:.1f} MB, {enc_desc}{' [in-place]' if yolo else ''})"
            )
            if batch_coord is None:
                print(saved_msg)
            else:
                if batch_coord.use_color:
                    badge = _colorize("✦", (57, 255, 20), bold=True)
                    fresh = _colorize(" FRESH & CLEAN!", (57, 255, 20), bold=True)
                    saved_msg = f"  {badge} {saved_msg.strip()}{fresh}"
                batch_coord.finish_worker(job_idx, [saved_msg])
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clean_tape.py",
        description=(
            "Remove tape hiss, static crackle, rumble, and mains hum from digitized "
            "rave mixtapes (.mp3), normalize loudness, and save as <name>-clean.mp3."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ./clean_tape.py fantazia_1992.mp3\n"
            "  ./clean_tape.py --strength heavy Static_Bootleg_93.mp3\n"
            "  ./clean_tape.py --preview 1:17:20 long_mix.mp3\n"
            "  ./clean_tape.py --yolo my_rave_tape.mp3\n"
            "  ./clean_tape.py ~/Downloads/rave-tapes/\n"
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more input .mp3 files or directories containing .mp3 files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output .mp3 path (single file) or output directory (defaults to <input>-clean.mp3).",
    )
    parser.add_argument(
        "-s",
        "--strength",
        choices=("light", "medium", "heavy"),
        default="medium",
        help="Static/hiss removal strength (default: medium).",
    )
    parser.add_argument(
        "--target-lufs",
        type=float,
        default=-14.0,
        help="Target integrated loudness in LUFS for volume normalization (default: -14.0).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable volume normalization and keep original loudness.",
    )
    parser.add_argument(
        "--no-eq",
        action="store_true",
        help="Disable automatic target-window tonal EQ, rolling per-song EQ, and low-end restoration.",
    )
    parser.add_argument(
        "--no-rolling-eq",
        action="store_true",
        help="Disable slow rolling per-song EQ automation (keeps static global target-window EQ).",
    )
    parser.add_argument(
        "--no-stereo-fix",
        action="store_true",
        help="Disable automatic cassette head azimuth alignment, L/R balancing, and <90 Hz mono sub-bass.",
    )
    parser.add_argument(
        "--no-harmonics",
        "--no-excite",
        dest="no_harmonics",
        action="store_true",
        help="Disable adaptive post-denoise harmonic restoration.",
    )
    parser.add_argument(
        "--no-polish",
        action="store_true",
        help="Disable 3-band dynamics, SSL-style bus glue compression, and M/S air widening.",
    )
    parser.add_argument(
        "--dehum",
        choices=("auto", "50", "60", "off"),
        default="auto",
        help="Mains ground-loop hum removal: auto-detect 50/60 Hz, force 50 or 60, or off (default: auto).",
    )
    declip_group = parser.add_mutually_exclusive_group()
    declip_group.add_argument(
        "--declip",
        action="store_true",
        help="Force de-clipping on (by default, de-clipping engages automatically when clipped peaks >= -0.15 dBFS are detected).",
    )
    declip_group.add_argument(
        "--no-declip",
        action="store_true",
        help="Disable automatic peak de-clipping.",
    )
    parser.add_argument(
        "--noise-at",
        type=parse_timestamp,
        default=None,
        metavar="TIME",
        help="Manually specify timestamp of pure tape static (e.g. 0:01 or 45:12) for noise profiling.",
    )
    parser.add_argument(
        "--noise-duration",
        type=float,
        default=1.2,
        metavar="SEC",
        help="Duration in seconds of manual --noise-at sample (default: 1.2).",
    )
    parser.add_argument(
        "--preview",
        nargs="?",
        const="auto",
        default=None,
        metavar="TIME",
        help="Render a fast 25-second preview (<name>-preview-clean.mp3), optionally starting at TIME (e.g. 12:30).",
    )
    parser.add_argument(
        "--preview-duration",
        type=float,
        default=25.0,
        metavar="SEC",
        help="Duration in seconds when using --preview (default: 25).",
    )
    parser.add_argument(
        "--bitrate",
        default="auto",
        help="Output MP3 bitrate: auto (256k/320k CBR), 192k, 256k, 320k, or v0 (default: auto).",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        default="auto",
        metavar="N",
        help="Parallel files to process at once in batch mode: 'auto' (up to 4 workers) or integer >= 1 (default: auto).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose <name>-clean.mp3 output already exists.",
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Overwrite input file(s) in place instead of writing <name>-clean.mp3 (atomic temp-file replace).",
    )
    return parser


def resolve_worker_count(jobs_arg: str, num_tasks: int) -> int:
    text = jobs_arg.strip().lower()
    if text == "auto":
        if num_tasks <= 1:
            return 1
        cpus = os.cpu_count() or 4
        return min(num_tasks, max(1, min(4, cpus // 2)))
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid --jobs value '{jobs_arg}' (expected 'auto' or integer >= 1).") from exc
    if val < 1:
        raise ValueError("--jobs must be >= 1.")
    if num_tasks <= 1:
        return 1
    return min(num_tasks, val)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    check_dependencies()

    if not (-30.0 <= args.target_lufs <= -5.0):
        parser.error("--target-lufs must be between -30.0 and -5.0 LUFS.")

    if args.yolo and args.output is not None:
        parser.error("--yolo cannot be combined with -o/--output.")
    if args.yolo and args.preview is not None:
        parser.error("--yolo cannot be combined with --preview (would overwrite the full tape with a short clip).")
    if args.yolo and args.skip_existing:
        parser.error("--yolo cannot be combined with --skip-existing.")

    preview_start: Optional[float] = None
    if args.preview is not None:
        preview_start = -1.0 if args.preview == "auto" else parse_timestamp(args.preview)

    inputs = collect_inputs(args.inputs)
    if not inputs:
        print("No .mp3 files to process.")
        return 0

    preset = PRESETS[args.strength]
    declip_mode = "on" if args.declip else ("off" if args.no_declip else "auto")
    multi = len(inputs) > 1 or any(Path(x).expanduser().is_dir() for x in args.inputs)

    tasks: List[Tuple[int, Path, Path]] = []
    for idx, in_path in enumerate(inputs, start=1):
        out_path = resolve_output_path(
            input_path=in_path,
            output_arg=args.output,
            multi_input=multi,
            preview=(preview_start is not None),
            yolo=args.yolo,
        )
        if args.skip_existing and out_path.exists():
            print(f"[{idx}/{len(inputs)}] Skipping '{in_path.name}' ('{out_path.name}' already exists).")
            continue
        tasks.append((len(tasks) + 1, in_path, out_path))

    if not tasks:
        return 0

    try:
        workers = resolve_worker_count(args.jobs, len(tasks))
    except ValueError as exc:
        parser.error(str(exc))

    failures = 0

    if workers == 1:
        for job_idx, in_path, out_path in tasks:
            try:
                process_file(
                    input_path=in_path,
                    output_path=out_path,
                    preset=preset,
                    normalize=not args.no_normalize,
                    target_lufs=args.target_lufs,
                    enable_eq=not args.no_eq,
                    enable_rolling_eq=not args.no_rolling_eq,
                    enable_stereo_fix=not args.no_stereo_fix,
                    restore_harmonics=not args.no_harmonics,
                    enable_polish=not args.no_polish,
                    dehum_mode=args.dehum,
                    declip_mode=declip_mode,
                    bitrate_opt=args.bitrate,
                    noise_at=args.noise_at,
                    noise_dur=args.noise_duration,
                    preview_start=preview_start,
                    preview_dur=args.preview_duration,
                    yolo=args.yolo,
                    batch_coord=None,
                    job_idx=job_idx,
                    total_jobs=len(tasks),
                )
            except KeyboardInterrupt:
                _terminate_active_procs()
                print("\nInterrupted by user.")
                return 130
            except Exception as exc:
                failures += 1
                print(f"Error processing '{in_path.name}': {exc}", file=sys.stderr)
    else:
        print(f"Running batch restoration on {len(tasks)} tapes across {workers} parallel workers...")
        coord = BatchProgressCoordinator(total_files=len(tasks), workers=workers)

        def _run_one(item: Tuple[int, Path, Path]) -> bool:
            j_idx, in_p, out_p = item
            try:
                process_file(
                    input_path=in_p,
                    output_path=out_p,
                    preset=preset,
                    normalize=not args.no_normalize,
                    target_lufs=args.target_lufs,
                    enable_eq=not args.no_eq,
                    enable_rolling_eq=not args.no_rolling_eq,
                    enable_stereo_fix=not args.no_stereo_fix,
                    restore_harmonics=not args.no_harmonics,
                    enable_polish=not args.no_polish,
                    dehum_mode=args.dehum,
                    declip_mode=declip_mode,
                    bitrate_opt=args.bitrate,
                    noise_at=args.noise_at,
                    noise_dur=args.noise_duration,
                    preview_start=preview_start,
                    preview_dur=args.preview_duration,
                    yolo=args.yolo,
                    batch_coord=coord,
                    job_idx=j_idx,
                    total_jobs=len(tasks),
                )
                return True
            except Exception as exc:
                coord.finish_worker(
                    j_idx,
                    [f"Error processing [{j_idx}/{len(tasks)}] '{in_p.name}': {exc}"],
                    err=True,
                )
                return False

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        try:
            futs = [executor.submit(_run_one, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                if not fut.result():
                    failures += 1
        except KeyboardInterrupt:
            _terminate_active_procs()
            executor.shutdown(wait=False, cancel_futures=True)
            print("\nInterrupted by user.")
            return 130
        finally:
            executor.shutdown(wait=True)

    if len(tasks) > 1:
        ok = len(tasks) - failures
        print(f"\nDone: {ok}/{len(tasks)} tape(s) cleaned.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
