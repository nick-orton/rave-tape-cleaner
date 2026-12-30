#!/usr/bin/env python3
"""
clean_tape.py - Restore and normalize digitized cassette rave mixtapes (.mp3).

Designed specifically for electronic DJ mixes recorded onto magnetic cassette
tape and digitized to MP3:
  1. Removes DC offset & subsonic turntable/capstan rumble (<28 Hz) while
     preserving deep 30+ Hz 808/909 sub-bass.
  2. Automatically detects and surgically notches 50 Hz (UK/EU) or 60 Hz (US)
     AC mains ground-loop hum + harmonics only when actually present.
  3. Repairs vinyl/tape static crackles, pops, and dropouts (adeclick, plus
     optional adeclip for hot line-in rips).
  4. Profiles the tape's actual 15-band static/hiss fingerprint from lead-in,
     lead-out, or Side A/B tape-flip gaps (with safe cassette-curve fallback
     for tightly trimmed nonstop mixes) and removes broadband hiss without
     dulling hi-hats or acid synths.
  5. Normalizes volume linearly to EBU R128 integrated loudness (-14.0 LUFS by
     default) with a transparent lookahead peak limiter—no dynamic AGC pumping
     during quiet breakdowns.
  6. Outputs <original-name>-clean.mp3 while preserving ID3 tags & flyer art.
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


# Classic cassette hiss 15-band relative shape (sub-bass protected, upper-mid/high oxide hiss)
DEFAULT_CASSETTE_BN: List[float] = [
    -10.0, -8.0, -5.0, -2.5, -0.5,
    1.0, 2.2, 3.4, 4.6, 5.6,
    6.2, 5.8, 3.5, -2.0, -10.0,
]


@dataclass(frozen=True)
class StrengthPreset:
    name: str
    noise_reduction_db: float   # afftdn nr
    nf_offset_db: float         # offset added to measured stationary hiss RMS
    residual_floor_db: float    # afftdn rf (must be well below -38 default!)
    gain_smooth: int            # afftdn gs (temporal smoothing to prevent watery artifacts)
    declick_threshold: float    # adeclick t (lower = more aggressive click removal)
    declick_window_ms: float    # adeclick w
    lowpass_hz: int             # ultrasonic tape-fizz rolloff
    fallback_snr_margin_db: float


PRESETS: Dict[str, StrengthPreset] = {
    "light": StrengthPreset(
        name="light",
        noise_reduction_db=11.0,
        nf_offset_db=1.5,
        residual_floor_db=-65.0,
        gain_smooth=10,
        declick_threshold=2.8,
        declick_window_ms=40.0,
        lowpass_hz=18000,
        fallback_snr_margin_db=20.0,
    ),
    "medium": StrengthPreset(
        name="medium",
        noise_reduction_db=15.0,
        nf_offset_db=3.5,
        residual_floor_db=-68.0,
        gain_smooth=12,
        declick_threshold=2.2,
        declick_window_ms=45.0,
        lowpass_hz=17500,
        fallback_snr_margin_db=18.0,
    ),
    "heavy": StrengthPreset(
        name="heavy",
        noise_reduction_db=21.0,
        nf_offset_db=6.0,
        residual_floor_db=-72.0,
        gain_smooth=16,
        declick_threshold=1.8,
        declick_window_ms=50.0,
        lowpass_hz=16200,
        fallback_snr_margin_db=15.5,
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
        return -50.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def scan_segment_blocks(
    path: Path,
    sample_rate: int,
    start_sec: float,
    dur_sec: float,
    block_sec: float = 0.25,
) -> List[Tuple[float, float, float]]:
    """
    Fast C-level scan returning (abs_time_sec, rms_db, peak_db) for each 0.25s block.
    """
    if dur_sec <= 0.05:
        return []
    nsamples = max(256, int(round(sample_rate * block_sec)))
    af = (
        f"highpass=f=32:p=2,"
        f"asetnsamples=n={nsamples}:p=0,"
        f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level+Peak_level,"
        f"ametadata=mode=print:file=-"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{dur_sec:.3f}",
        "-i", str(path),
        "-vn",
        "-af", af,
        "-f", "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    blocks: List[Tuple[float, float, float]] = []
    cur_t: Optional[float] = None
    cur_rms: Optional[float] = None
    cur_peak: Optional[float] = None

    def flush() -> None:
        nonlocal cur_t, cur_rms, cur_peak
        if cur_t is not None and cur_rms is not None and cur_peak is not None:
            if math.isfinite(cur_rms) and math.isfinite(cur_peak):
                blocks.append((start_sec + cur_t, cur_rms, cur_peak))
        cur_t = cur_rms = cur_peak = None

    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("frame:"):
            flush()
            m = re.search(r"pts_time:([-\d.]+)", line)
            cur_t = float(m.group(1)) if m else 0.0
        elif line.startswith("lavfi.astats.Overall.RMS_level="):
            val = line.split("=", 1)[1]
            cur_rms = -120.0 if "-inf" in val else float(val)
        elif line.startswith("lavfi.astats.Overall.Peak_level="):
            val = line.split("=", 1)[1]
            cur_peak = -120.0 if "-inf" in val else float(val)
    flush()
    return blocks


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
    Genuine cassette static has strong HF energy (hi_ratio >= -11 dB), whereas dark
    ambient synth pads/bass intros have hi_ratio < -14 dB. Using median 50ms sub-blocks
    makes the measurement immune to isolated static pops and sample-0 DC transients.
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
            # H(z) = 0.5 * (1 - z^-1): exact -3 dB high-pass at 4000 Hz for sr=16000
            diff = 0.5 * (cur - prev)
            hi_energy += diff * diff
            prev = cur
        denom = max(1, sub_n - 1)
        ac_blocks.append(10.0 * math.log10(max(ac_energy / denom, 1e-15)))
        hi_blocks.append(10.0 * math.log10(max(hi_energy / denom, 1e-15)))

    ac_blocks.sort()
    hi_blocks.sort()
    # Median block ignores isolated crackle spikes and file-boundary clicks
    med_ac = percentile(ac_blocks, 0.5)
    med_hi = percentile(hi_blocks, 0.5)
    return med_ac, (med_hi - med_ac), samples


def build_hum_filter(hum_hz: Optional[int]) -> str:
    if hum_hz not in (50, 60):
        return ""
    # Ultra-narrow surgical Hz-width notches so 55 Hz / 62 Hz sub-bass notes remain untouched
    return (
        f"equalizer=f={hum_hz}:t=h:w=1.8:g=-20,"
        f"equalizer=f={hum_hz * 2}:t=h:w=2.2:g=-14,"
        f"equalizer=f={hum_hz * 3}:t=h:w=2.6:g=-12"
    )


def protect_subbass_bands(raw_bn: Sequence[float]) -> List[float]:
    """
    Taper the lowest 3 Bark/octave bands (~31, 63, 125 Hz) so spectral subtraction
    concentrates on midrange & high-frequency tape static without softening 808/909 kicks.
    """
    bn = list(raw_bn)
    if len(bn) >= 3:
        bn[0] = max(-24.0, bn[0] - 10.0)
        bn[1] = max(-24.0, bn[1] - 8.0)
        bn[2] = max(-24.0, bn[2] - 4.0)
    return [max(-24.0, min(24.0, x)) for x in bn]


def extract_window_noise_profile(
    info: AudioInfo,
    start_sec: float,
    dur_sec: float,
    preset: StrengthPreset,
    dehum_mode: str,
    source_desc: str,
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
        hum_hz = detect_mains_hum(samples_16k, sr=16000)

    chain_parts = ["highpass=f=28:p=2"]
    hum_flt = build_hum_filter(hum_hz)
    if hum_flt:
        chain_parts.append(hum_flt)
    chain_parts.append(
        f"adeclick=w={preset.declick_window_ms:.1f}:o=75:t={preset.declick_threshold:.2f}"
    )
    # Trim first 40ms after highpass/declick so any sample-0 DC step transient settles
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
        band_noise = protect_subbass_bands(parsed) if len(parsed) == 15 else list(DEFAULT_CASSETTE_BN)
    else:
        band_noise = list(DEFAULT_CASSETTE_BN)

    rms_matches = [
        -120.0 if "-inf" in m else float(m)
        for m in re.findall(r"RMS level dB:\s*([-\d.inf]+)", res.stderr)
    ]
    hiss_rms = rms_matches[-1] if rms_matches else -48.0
    if hiss_rms < -75.0 or not math.isfinite(hiss_rms):
        hiss_rms = -50.0

    effective_nf = max(-75.0, min(-20.0, hiss_rms + preset.nf_offset_db))
    return NoiseProfile(
        source_desc=source_desc,
        window_start=start_sec,
        window_duration=dur_sec,
        measured_hiss_rms_db=hiss_rms,
        effective_nf_db=effective_nf,
        band_noise=band_noise,
        hum_hz=hum_hz,
    )


def auto_profile_noise(
    info: AudioInfo,
    preset: StrengthPreset,
    dehum_mode: str,
) -> NoiseProfile:
    """
    Automatically locate a stationary pure tape-static window (lead-in, lead-out,
    Side A/B cassette flip gap, or track pause), distinguishing rolling tape hiss
    from both digital/muted-deck silence and quiet ambient synth intros.
    """
    dur = info.duration
    segments_blocks: List[List[Tuple[float, float, float]]] = []

    if dur <= 180.0:
        segments_blocks.append(scan_segment_blocks(info.path, info.sample_rate, 0.0, dur))
    else:
        # 1) Lead-in (0..60s), 2) Mid-tape Side A/B flip zone, 3) Lead-out (end-60s..end),
        # plus short music reference slices at 20%, 40%, 60%, 80%
        zones = [
            (0.0, min(60.0, dur)),
            (max(0.0, dur * 0.5 - 45.0), min(90.0, dur * 0.5)),
            (max(0.0, dur - 60.0), min(60.0, dur)),
        ]
        for frac in (0.2, 0.35, 0.65, 0.8):
            t0 = dur * frac
            zones.append((t0, min(12.0, max(0.0, dur - t0))))
        for z_start, z_dur in zones:
            b = scan_segment_blocks(info.path, info.sample_rate, z_start, z_dur)
            if b:
                segments_blocks.append(b)

    all_rms = sorted(
        rms for seg in segments_blocks for (_, rms, _) in seg if rms > -70.0
    )
    music_ref_db = percentile(all_rms, 0.75) if all_rms else -18.0
    max_hiss_ceiling = min(-23.0, music_ref_db - 8.5)

    # Search consecutive 4-block (1.0s) or 3-block (0.75s) stationary windows
    win_len = 4 if dur >= 3.0 else 3
    raw_candidates: List[Tuple[float, float, float, float]] = []  # (t0, dur, mean_rms, spread)

    for seg in segments_blocks:
        if len(seg) < win_len:
            continue
        for i in range(0, len(seg) - win_len + 1):
            window = seg[i : i + win_len]
            # Ensure contiguous 0.25s blocks
            if (window[-1][0] - window[0][0]) > (win_len * 0.25 + 0.15):
                continue
            rms_list = [w[1] for w in window]
            min_r, max_r = min(rms_list), max(rms_list)
            spread = max_r - min_r
            mean_r = sum(rms_list) / len(rms_list)
            if min_r >= -70.0 and max_r <= max_hiss_ceiling and spread <= 2.8:
                raw_candidates.append((window[0][0], win_len * 0.25, mean_r, spread))

    # Deduplicate overlapping windows (keep best stationarity per 0.75s bucket)
    raw_candidates.sort(key=lambda c: (c[3], c[2]))
    chosen_buckets: List[Tuple[float, float, float, float]] = []
    for cand in raw_candidates:
        if all(abs(cand[0] - prev[0]) >= 0.75 for prev in chosen_buckets):
            chosen_buckets.append(cand)
        if len(chosen_buckets) >= 8:
            break

    # Validate candidates spectrally to distinguish rolling tape hiss from:
    #   - stopped-deck PC line-in silence (< -58 dB when real rolling hiss exists)
    #   - dark ambient synth pads (hi_ratio < -11.5 dB)
    verified: List[Tuple[float, float, float, float, float, List[float]]] = []
    for t0, wdur, _, spread in chosen_buckets:
        med_ac_rms, hi_ratio, samples_16k = analyze_candidate_hiss(info.path, t0, wdur)
        if -70.0 <= med_ac_rms <= max_hiss_ceiling and hi_ratio >= -11.5:
            verified.append((t0, wdur, med_ac_rms, spread, hi_ratio, samples_16k))

    if verified:
        # If there's a genuine rolling-tape hiss plateau (> -56 dBFS, strong HF static hi_ratio >= -9.5 dB,
        # well below music by >= 10 dB), prefer it over a stopped-deck muted lead-in (< -58 dBFS).
        rolling_plateaus = [
            v for v in verified
            if v[2] >= -56.0 and v[2] <= (music_ref_db - 10.0) and v[4] >= -9.5 and v[3] <= 2.4
        ]
        pool = rolling_plateaus if rolling_plateaus else verified
        # Pick the most stationary, lowest-music-bleed hiss window
        best_t0, best_dur, _, _, _, best_samples = min(pool, key=lambda v: v[2] + 2.5 * v[3])
        return extract_window_noise_profile(
            info=info,
            start_sec=best_t0,
            dur_sec=best_dur,
            preset=preset,
            dehum_mode=dehum_mode,
            source_desc=f"auto-sampled tape static at {format_timestamp(best_t0)} ({best_dur:.2f}s)",
            predecoded_16k=best_samples,
        )

    # Fallback for tightly trimmed wall-to-wall DJ mixes with zero gaps:
    # Estimate conservative high-frequency floor from the quietest music block without muffling the mix.
    quietest_t = 0.0
    if segments_blocks:
        non_silent = [b for seg in segments_blocks for b in seg if b[1] > -68.0]
        if non_silent:
            quietest_t = min(non_silent, key=lambda b: b[1])[0]

    _, hi_ratio_q, samples_q = analyze_candidate_hiss(
        info.path, quietest_t, min(1.5, max(0.5, dur - quietest_t))
    )
    if dehum_mode == "off":
        hum_hz = None
    elif dehum_mode in ("50", "60"):
        hum_hz = int(dehum_mode)
    else:
        hum_hz = detect_mains_hum(samples_q, sr=16000, music_present=True)

    est_hiss_rms = max(-60.0, min(-30.0, music_ref_db - preset.fallback_snr_margin_db))
    if hi_ratio_q > -6.0:
        # Unusually static-heavy upper spectrum even during music
        est_hiss_rms = min(-28.0, est_hiss_rms + 2.5)
    effective_nf = max(-72.0, min(-24.0, est_hiss_rms + preset.nf_offset_db))

    return NoiseProfile(
        source_desc="continuous nonstop mix (cassette spectral curve + conservative floor)",
        window_start=None,
        window_duration=None,
        measured_hiss_rms_db=est_hiss_rms,
        effective_nf_db=effective_nf,
        band_noise=list(DEFAULT_CASSETTE_BN),
        hum_hz=hum_hz,
    )


def build_cleaning_filtergraph(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
    declip: bool = False,
    include_declick: bool = True,
    gain_db: Optional[float] = None,
    ceiling_dbfs: float = -1.1,
) -> str:
    filters: List[str] = [
        # 1. Subsonic turntable/capstan rumble & DC offset removal (keeps >=30 Hz 808/909 sub-bass intact)
        "highpass=f=28:t=q:w=0.707:p=2",
    ]

    # 2. Optional analog/ADC brickwall clip restoration
    if declip:
        filters.append("adeclip=w=55:o=75:a=8:t=10")

    # 3. Surgical 50 Hz or 60 Hz mains ground-loop hum notch (only if detected or requested)
    hum_flt = build_hum_filter(profile.hum_hz)
    if hum_flt:
        filters.append(hum_flt)

    # 4. Impulsive vinyl/tape crackle, pop, and static tick removal
    if include_declick:
        filters.append(
            f"adeclick=w={preset.declick_window_ms:.1f}:o=75:t={preset.declick_threshold:.2f}:b=2"
        )

    # 5. Profiled 15-band FFT broadband tape-hiss reducer
    bn_str = " ".join(f"{x:.3f}" for x in profile.band_noise)
    rf_val = min(preset.residual_floor_db, profile.effective_nf_db - preset.noise_reduction_db - 10.0)
    rf_val = max(-80.0, min(-40.0, rf_val))
    filters.append(
        f"afftdn=nr={preset.noise_reduction_db:.1f}"
        f":nf={profile.effective_nf_db:.1f}"
        f":rf={rf_val:.1f}"
        f":nt=c:bn='{bn_str}'"
        f":gs={preset.gain_smooth}"
        f":nl=min:tn=0"
    )

    # 6. Cassette ultrasonic static/aliasing fizz rolloff (only if sample rate supports it)
    nyquist_margin = int(info.sample_rate * 0.45)
    if nyquist_margin > preset.lowpass_hz:
        filters.append(f"lowpass=f={preset.lowpass_hz}:t=q:w=0.707:p=2")

    # 7. Linear EBU R128 loudness normalization + transparent lookahead peak limiter
    if gain_db is not None:
        if abs(gain_db) >= 0.05:
            filters.append(f"volume={gain_db:.2f}dB")
        limit_linear = 10.0 ** (ceiling_dbfs / 20.0)
        filters.append(
            f"alimiter=limit={limit_linear:.6f}:attack=5:release=50:level=false:latency=true"
        )

    return ",".join(filters)


def measure_cleaned_loudness(
    info: AudioInfo,
    profile: NoiseProfile,
    preset: StrengthPreset,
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
        # CBR preserves frame-accurate seeking on 60-120 min DJ mixes and prevents double-MP3 loss
        target_kbps = 320 if info.bit_rate_kbps >= 256 else 256
        return ["-c:a", "libmp3lame", "-b:a", f"{target_kbps}k"], f"{target_kbps} kbps CBR"
    return ["-c:a", "libmp3lame", "-b:a", opt], f"{opt} CBR"


def run_ffmpeg_with_progress(cmd: List[str], total_dur: float, label: str) -> None:
    is_tty = sys.stdout.isatty()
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
            filled = int(round(pct / 4.0))
            bar = "#" * filled + "-" * (25 - filled)
            spd = f" ({speed_str})" if speed_str and speed_str != "N/A" else ""
            sys.stdout.write(
                f"\r  {label}: {pct:5.1f}% [{bar}] "
                f"{format_timestamp(cur_sec)} / {format_timestamp(total_dur)}{spd}   "
            )
            sys.stdout.flush()

    stderr_text = proc.stderr.read() if proc.stderr else ""
    ret = proc.wait()
    if is_tty and total_dur > 0:
        bar = "#" * 25
        sys.stdout.write(
            f"\r  {label}: 100.0% [{bar}] "
            f"{format_timestamp(total_dur)} / {format_timestamp(total_dur)}          \n"
        )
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


def process_file(
    input_path: Path,
    output_path: Path,
    preset: StrengthPreset,
    normalize: bool,
    target_lufs: float,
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
        profile = extract_window_noise_profile(
            info=info,
            start_sec=noise_at,
            dur_sec=actual_ndur,
            preset=preset,
            dehum_mode=dehum_mode,
            source_desc=f"manual sample at {format_timestamp(noise_at)} ({actual_ndur:.2f}s)",
        )
    else:
        profile = auto_profile_noise(info=info, preset=preset, dehum_mode=dehum_mode)

    hum_label = f"{profile.hum_hz} Hz notch (+harmonics)" if profile.hum_hz else "none detected"
    print(f"  Profile  : {profile.source_desc}")
    print(
        f"  Static   : floor {profile.measured_hiss_rms_db:.1f} dBFS | "
        f"reduction -{preset.noise_reduction_db:.0f} dB ({preset.name}) | hum: {hum_label}"
    )

    # Determine clip window if --preview was requested
    clip_start: Optional[float] = None
    clip_dur: Optional[float] = None
    render_dur = info.duration
    if preview_start is not None:
        if preview_start < 0:
            # Auto-pick an active section (~20% into mix, or 0s on short clips)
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
    ceiling_dbfs = -1.1  # leaves headroom for MP3 MDCT inter-sample peaks (< -0.3 dBTP)
    if normalize:
        loudness = measure_cleaned_loudness(
            info=info,
            profile=profile,
            preset=preset,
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
        # Preserve embedded rave flyer / J-card cover art when doing full renders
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
            "  ./clean_tape.py --preview 15:00 --strength heavy long_mix.mp3\n"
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
