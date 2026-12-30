#!/usr/bin/env python3
"""
clean_tape.py - Restore and normalize digitized cassette rave mixtapes (.mp3).

Designed specifically for electronic DJ mixes recorded onto magnetic cassette
tape and digitized to MP3:
  1. Removes DC offset & subsonic turntable/capstan rumble (<28 Hz) while
     preserving deep 30+ Hz 808/909 sub-bass.
  2. Automatically detects and surgically notches 50 Hz (UK/EU) or 60 Hz (US)
     AC mains ground-loop hum + harmonics only when actually present.
  3. Repairs impulsive vinyl/tape static pops and dropouts using an 8th-order
     autoregressive model (arorder=8) so multi-harmonic rave synths and drum
     transients are never mistaken for clicks.
  4. Scans the entire tape using both full-band (0.25s) and upper-treble
     4.5-15 kHz (0.10s) minimum statistics to find the true stationary tape-hiss
     floor (never over-estimating or muffling high-pitched synths, even on
     nonstop mixes with zero silent gaps).
  5. Adaptively restores upper instrument harmonics (6-16.5 kHz) lost to
     spectral denoising or cassette oxide rolloff using a noise-gated parallel
     harmonic exciter—automatically bypassed on clean or already-bright tapes
     and silent during quiet gaps.
  6. Normalizes volume linearly to EBU R128 integrated loudness (-14.0 LUFS by
     default) with a transparent lookahead peak limiter—no dynamic AGC pumping
     during quiet breakdowns.
  7. Outputs <original-name>-clean.mp3 while preserving ID3 tags & flyer art.
"""

from __future__ import annotations

import argparse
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
from typing import Dict, List, Optional, Sequence, Tuple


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


@dataclass(frozen=True)
class HarmonicPlan:
    enabled: bool
    strength: float
    wet_gain_db: float
    gate_db: float
    reason: str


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
    return (
        f"equalizer=f={hum_hz}:t=h:w=1.8:g=-20,"
        f"equalizer=f={hum_hz * 2}:t=h:w=2.2:g=-14,"
        f"equalizer=f={hum_hz * 3}:t=h:w=2.6:g=-12"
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

    chain_parts = ["highpass=f=28:p=2"]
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
    )


def compute_harmonic_plan(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    restore_harmonics: bool,
) -> HarmonicPlan:
    """
    Adaptively scale post-denoise harmonic restoration (6-16.5 kHz) based on:
      1. Denoiser intrusion into the treble band (treble_median_db - effective_nf_db).
      2. Cassette high-frequency dullness vs. Dolby-B treble hype (treble_median_db - music_median_db).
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

    # 2. Gentle recovery for oxide-worn / azimuth-dulled tapes even with moderate hiss
    dullness = max(0.0, min(0.45, (-18.5 - treble_tilt_db) / 8.0))

    strength = brightness_guard * max(0.0, min(1.0, intrusion * nr_scale + dullness))
    if strength < 0.06:
        return HarmonicPlan(
            False,
            0.0,
            -60.0,
            -50.0,
            f"bypassed (treble SNR {treble_snr_db:.1f} dB — original harmonics intact)",
        )

    wet_gain_db = -16.5 + 10.5 * strength
    gate_ceiling = min(-18.0, profile.treble_median_db - 3.0)
    gate_db = min(
        gate_ceiling,
        max(profile.effective_nf_db + 1.5, profile.treble_median_db - 14.0, -58.0),
    )
    return HarmonicPlan(
        enabled=True,
        strength=strength,
        wet_gain_db=wet_gain_db,
        gate_db=gate_db,
        reason=(
            f"active ({strength * 100.0:.0f}% adaptive blend, "
            f"gated @ {gate_db:.1f} dBFS -> 6-16.5 kHz overtones)"
        ),
    )


def build_cleaning_filtergraph(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    harmonic_plan: Optional[HarmonicPlan] = None,
    declip: bool = False,
    include_declick: bool = True,
    gain_db: Optional[float] = None,
    ceiling_dbfs: float = -1.1,
) -> str:
    pre_filters: List[str] = [
        # 1. Subsonic turntable/capstan rumble & DC offset removal (keeps >=30 Hz 808/909 sub-bass intact)
        "highpass=f=28:t=q:w=0.707:p=2",
    ]

    # 2. Optional analog/ADC brickwall clip restoration
    if declip:
        pre_filters.append("adeclip=w=55:o=75:a=8:t=10")

    # 3. Surgical 50 Hz or 60 Hz mains ground-loop hum notch (only if detected or requested)
    hum_flt = build_hum_filter(profile.hum_hz)
    if hum_flt:
        pre_filters.append(hum_flt)

    # 4. Impulsive vinyl/tape crackle, pop, and static tick removal
    #    arorder=8 accurately models multi-harmonic rave synths & drums so only true pops are repaired.
    if include_declick:
        pre_filters.append(
            f"adeclick=w={preset.declick_window_ms:.1f}:o=75:a=8:t={preset.declick_threshold:.2f}:b=2"
        )

    # 5. Synth-safe 15-band FFT broadband tape-hiss reducer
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

    post_filters: List[str] = []

    # 6. Optional ultrasonic static/aliasing fizz rolloff (heavy preset only)
    if preset.lowpass_hz is not None:
        nyquist_margin = int(info.sample_rate * 0.45)
        if nyquist_margin > preset.lowpass_hz:
            post_filters.append(f"lowpass=f={preset.lowpass_hz}:t=q:w=0.707:p=2")

    # 7. Linear EBU R128 loudness normalization + transparent lookahead peak limiter
    if gain_db is not None:
        if abs(gain_db) >= 0.05:
            post_filters.append(f"volume={gain_db:.2f}dB")
        limit_linear = 10.0 ** (ceiling_dbfs / 20.0)
        post_filters.append(
            f"alimiter=limit={limit_linear:.6f}:attack=5:release=50:level=false:latency=true"
        )

    # 5b. Noise-gated parallel harmonic restoration (synthesizes 6-16.5 kHz overtones from
    #     surviving 2.5-7.8 kHz fundamentals only when signal exceeds the noise gate)
    if harmonic_plan is not None and harmonic_plan.enabled:
        ceil_hz = max(10000, min(16500, int(info.sample_rate * 0.44)))
        sc_hi = min(7800, ceil_hz - 1500)
        wet_hp = min(6000, ceil_hz - 2000)
        gate_lin = max(0.0002, min(0.5, 10.0 ** (harmonic_plan.gate_db / 20.0)))
        pre_chain = ",".join(pre_filters)
        exciter_block = (
            f"{pre_chain},asplit=2[dry][sc];"
            f"[sc]highpass=f=2500:p=2,lowpass=f={sc_hi}:p=2,"
            f"agate=threshold={gate_lin:.6f}:ratio=8:range=0:attack=1.5:release=60,"
            f"aexciter=freq=3000:ceil={ceil_hz}:drive=7.5:blend=-1:amount=2.5:listen=1,"
            f"highpass=f={wet_hp}:p=2,lowpass=f={ceil_hz}:p=2,"
            f"volume={harmonic_plan.wet_gain_db:.2f}dB[wet];"
            f"[dry][wet]amix=inputs=2:duration=first:dropout_transition=0:normalize=0"
        )
        if post_filters:
            return f"{exciter_block},{','.join(post_filters)}"
        return exciter_block

    return ",".join(pre_filters + post_filters)


def measure_cleaned_loudness(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    harmonic_plan: Optional[HarmonicPlan] = None,
    clip_start: Optional[float] = None,
    clip_dur: Optional[float] = None,
) -> LoudnessStats:
    """
    Fast post-denoise EBU R128 loudness scan (skips heavy adeclick & MP3 encoding
    so a 60-minute rave mix scans at ~160x real-time with <0.1 LU accuracy).
    """
    clean_af = build_cleaning_filtergraph(
        info=info,
        profile=profile,
        preset=preset,
        harmonic_plan=harmonic_plan,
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


def run_ffmpeg_with_progress(cmd: List[str], total_dur: float, label: str) -> None:
    is_tty = sys.stdout.isatty()
    use_color = is_tty and ("NO_COLOR" not in os.environ)
    full_cmd = cmd[:1] + ["-nostats", "-progress", "pipe:1"] + cmd[1:]
    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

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
        elif line.startswith("progress=") and is_tty and total_dur > 0:
            pct = min(100.0, (cur_sec / total_dur) * 100.0)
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
) -> Path:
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
    restore_harmonics: bool,
    dehum_mode: str,
    declip: bool,
    bitrate_opt: str,
    noise_at: Optional[float],
    noise_dur: float,
    preview_start: Optional[float],
    preview_dur: float,
) -> None:
    info = probe_audio(input_path)
    if info.duration <= 0.1:
        raise RuntimeError(f"'{input_path.name}' is too short to process ({info.duration:.2f}s).")

    if input_path.resolve() == output_path.resolve():
        raise RuntimeError("Output file path cannot be identical to input file path.")

    print(f"\n=== Cleaning: {input_path.name} ===")
    print(
        f"  Source   : {format_timestamp(info.duration)} | {info.sample_rate} Hz | "
        f"{info.channels} ch | {info.bit_rate_kbps or '?'} kbps"
    )

    # Step 1: Noise & hum profiling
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

    harmonic_plan = compute_harmonic_plan(
        info=info,
        profile=profile,
        preset=preset,
        restore_harmonics=restore_harmonics,
    )

    hum_label = f"{profile.hum_hz} Hz notch (+harmonics)" if profile.hum_hz else "none detected"
    print(f"  Profile  : {profile.source_desc}")
    print(
        f"  Static   : floor {profile.measured_hiss_rms_db:.1f} dBFS "
        f"(gate {profile.effective_nf_db:.1f} dBFS, -{preset.noise_reduction_db:.0f} dB {preset.name}) "
        f"| hum: {hum_label}"
    )
    print(f"  Harmonics: {harmonic_plan.reason}")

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
        print(
            f"  Preview  : {format_timestamp(clip_start)} -> "
            f"{format_timestamp(clip_start + clip_dur)} ({clip_dur:.1f}s)"
        )

    # Step 2: Post-clean EBU R128 loudness scan for linear volume normalization
    gain_db: Optional[float] = None
    ceiling_dbfs = -1.1
    if normalize:
        loudness = measure_cleaned_loudness(
            info=info,
            profile=profile,
            preset=preset,
            harmonic_plan=harmonic_plan,
            clip_start=clip_start,
            clip_dur=clip_dur,
        )
        if loudness.integrated_lufs > -60.0 and math.isfinite(loudness.integrated_lufs):
            raw_gain = target_lufs - loudness.integrated_lufs
            gain_db = max(-20.0, min(20.0, raw_gain))
            print(
                f"  Volume   : {loudness.integrated_lufs:.1f} LUFS -> {target_lufs:.1f} LUFS "
                f"(linear gain {gain_db:+.1f} dB, peak limiter -1.0 dBFS)"
            )
        else:
            gain_db = 0.0
            print("  Volume   : audio is near-silent; skipping loudness boost")
    else:
        print("  Volume   : normalization disabled (--no-normalize)")

    # Step 3: Full restoration + normalization + MP3 encode (atomic temp file replace)
    af_graph = build_cleaning_filtergraph(
        info=info,
        profile=profile,
        preset=preset,
        harmonic_plan=harmonic_plan,
        declip=declip,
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

        run_ffmpeg_with_progress(cmd, total_dur=render_dur, label="Restoring")
        os.replace(tmp_path, output_path)
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"  Saved    : {output_path} ({size_mb:.1f} MB, {enc_desc})")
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
        "--no-harmonics",
        "--no-excite",
        dest="no_harmonics",
        action="store_true",
        help="Disable adaptive post-denoise harmonic restoration.",
    )
    parser.add_argument(
        "--dehum",
        choices=("auto", "50", "60", "off"),
        default="auto",
        help="Mains ground-loop hum removal: auto-detect 50/60 Hz, force 50 or 60, or off (default: auto).",
    )
    parser.add_argument(
        "--declip",
        action="store_true",
        help="Also repair distorted/clipped peaks from hot line-in cassette transfers.",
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
        "--skip-existing",
        action="store_true",
        help="Skip files whose <name>-clean.mp3 output already exists.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    check_dependencies()

    if not (-30.0 <= args.target_lufs <= -5.0):
        parser.error("--target-lufs must be between -30.0 and -5.0 LUFS.")

    preview_start: Optional[float] = None
    if args.preview is not None:
        preview_start = -1.0 if args.preview == "auto" else parse_timestamp(args.preview)

    inputs = collect_inputs(args.inputs)
    if not inputs:
        print("No .mp3 files to process.")
        return 0

    preset = PRESETS[args.strength]
    multi = len(inputs) > 1 or any(Path(x).expanduser().is_dir() for x in args.inputs)
    failures = 0

    for idx, in_path in enumerate(inputs, start=1):
        out_path = resolve_output_path(
            input_path=in_path,
            output_arg=args.output,
            multi_input=multi,
            preview=(preview_start is not None),
        )
        if args.skip_existing and out_path.exists():
            print(f"[{idx}/{len(inputs)}] Skipping '{in_path.name}' ('{out_path.name}' already exists).")
            continue
        try:
            process_file(
                input_path=in_path,
                output_path=out_path,
                preset=preset,
                normalize=not args.no_normalize,
                target_lufs=args.target_lufs,
                restore_harmonics=not args.no_harmonics,
                dehum_mode=args.dehum,
                declip=args.declip,
                bitrate_opt=args.bitrate,
                noise_at=args.noise_at,
                noise_dur=args.noise_duration,
                preview_start=preview_start,
                preview_dur=args.preview_duration,
            )
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            return 130
        except Exception as exc:
            failures += 1
            print(f"Error processing '{in_path.name}': {exc}", file=sys.stderr)

    if len(inputs) > 1:
        ok = len(inputs) - failures
        print(f"\nDone: {ok}/{len(inputs)} tape(s) cleaned.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
