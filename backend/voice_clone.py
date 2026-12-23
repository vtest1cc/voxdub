"""Speaker voice profiling and pluggable voice cloning engine for VoxDub.

Supports two engines:
1. Acoustic Voice Matcher (CPU-ready, zero-download, works for ALL languages incl. Khmer):
   Analyzes a reference speaker clip for fundamental pitch (F0), gender presentation,
   spectral centroid (brightness/warmth), and energy envelope, then matches the closest
   neural voice and applies subtle pitch-shift + warmth EQ shaping via ffmpeg.
2. Zero-Shot Neural Cloning (Coqui XTTS-v2 hook):
   Automatically detected if `TTS` is installed locally (recommended on GPU for 17+ languages).
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from languages import VoiceOption, get_language, get_voice, pick_best_voice_for_gender


@dataclass
class VoiceProfile:
    engine: str  # "acoustic" or "xtts"
    reference_clip: str
    estimated_f0_hz: float
    estimated_gender: str  # "male" or "female"
    spectral_centroid_hz: float
    warmth_label: str  # "Deep / Warm", "Balanced", "Bright / Crisp"
    rms_db: float
    matched_voice_id: str
    matched_voice_name: str
    pitch_ratio: float  # Clamped multiplier applied via ffmpeg
    eq_low_gain_db: float
    eq_high_gain_db: float
    summary: str

    def to_dict(self) -> Dict:
        return asdict(self)


def is_xtts_available() -> bool:
    return importlib.util.find_spec("TTS") is not None


def _read_wav_mono(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def _estimate_f0_autocorr(samples: np.ndarray, sr: int) -> float:
    """Estimate median fundamental pitch (F0 Hz) across voiced frames using autocorrelation."""
    frame_len = int(sr * 0.04)  # 40ms
    hop = int(sr * 0.02)  # 20ms
    min_f0, max_f0 = 70.0, 340.0
    min_lag = max(1, int(sr / max_f0))
    max_lag = int(sr / min_f0)

    if len(samples) < frame_len + max_lag:
        return 145.0

    pitches: List[float] = []
    window = np.hanning(frame_len)
    rms_all = float(np.sqrt(np.mean(samples ** 2)) + 1e-8)
    energy_thresh = max(0.01, rms_all * 0.45)

    for start in range(0, len(samples) - frame_len, hop):
        frame = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if rms < energy_thresh:
            continue

        x = (frame - np.mean(frame)) * window
        # Fast FFT autocorrelation
        n_fft = 1 << (2 * frame_len - 1).bit_length()
        spec = np.fft.rfft(x, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_len]
        if ac[0] <= 1e-8:
            continue
        ac = ac / ac[0]

        search = ac[min_lag : min(max_lag, len(ac))]
        if len(search) == 0:
            continue
        peak_idx = int(np.argmax(search))
        peak_val = float(search[peak_idx])
        if peak_val >= 0.35:
            lag = min_lag + peak_idx
            pitches.append(sr / lag)

    if not pitches:
        return 145.0
    return float(np.median(pitches))


def _estimate_spectral_centroid(samples: np.ndarray, sr: int) -> float:
    frame_len = min(len(samples), 2048)
    if frame_len < 256:
        return 1600.0
    window = np.hanning(frame_len)
    centroids: List[float] = []
    hop = frame_len // 2
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    for start in range(0, len(samples) - frame_len + 1, hop):
        frame = samples[start : start + frame_len]
        if float(np.sqrt(np.mean(frame ** 2))) < 0.01:
            continue
        mag = np.abs(np.fft.rfft(frame * window))
        denom = float(np.sum(mag)) + 1e-8
        centroids.append(float(np.sum(freqs * mag) / denom))
    return float(np.median(centroids)) if centroids else 1600.0


def extract_reference_clip(
    source_wav: Path,
    out_wav: Path,
    segments: Optional[List[Dict]] = None,
    max_seconds: float = 10.0,
) -> Path:
    """Extract the cleanest voiced window (up to 10s) from source audio as the speaker reference."""
    start = 0.0
    duration = max_seconds
    if segments:
        # Pick the longest segment near the start for a clean single-speaker sample
        candidates = sorted(
            [s for s in segments if (s["end"] - s["start"]) >= 1.8],
            key=lambda s: min(s["end"] - s["start"], max_seconds),
            reverse=True,
        )
        if candidates:
            best = candidates[0]
            start = max(0.0, float(best["start"]))
            duration = min(max_seconds, max(2.5, float(best["end"] - best["start"])))

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(source_wav),
        "-ac", "1", "-ar", "22050",
        "-af", "highpass=f=80,lowpass=f=7800,dynaudnorm=f=150:g=15",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


def analyze_and_build_profile(
    reference_wav: Path,
    target_lang_code: str,
    preferred_voice_id: Optional[str] = None,
    use_xtts: bool = False,
) -> VoiceProfile:
    """Build a speaker voice profile and match it to the target language."""
    samples, sr = _read_wav_mono(reference_wav)
    f0 = _estimate_f0_autocorr(samples, sr)
    centroid = _estimate_spectral_centroid(samples, sr)
    rms = float(np.sqrt(np.mean(samples ** 2)) + 1e-8)
    rms_db = round(20.0 * math.log10(rms), 1)

    gender = "female" if f0 >= 165.0 else "male"

    if centroid < 1450:
        warmth = "Deep / Warm"
        eq_low, eq_high = 2.5, -1.8
    elif centroid > 2150:
        warmth = "Bright / Crisp"
        eq_low, eq_high = -1.2, 2.2
    else:
        warmth = "Balanced"
        eq_low, eq_high = 0.8, 0.4

    voice: Optional[VoiceOption] = None
    if preferred_voice_id:
        voice = get_voice(preferred_voice_id)
    if voice is None:
        voice = pick_best_voice_for_gender(target_lang_code, gender)

    # Calculate gentle pitch ratio clamped to keep voice natural (±14%)
    raw_ratio = f0 / max(80.0, voice.base_pitch_hz)
    pitch_ratio = float(np.clip(raw_ratio, 0.88, 1.14))

    target_lang = get_language(target_lang_code)
    engine = "xtts" if (use_xtts and is_xtts_available() and target_lang.xtts_supported) else "acoustic"

    if engine == "xtts":
        summary = f"Zero-shot neural clone (XTTS-v2) from {reference_wav.name} · {round(f0)} Hz"
    else:
        shift_pct = round((pitch_ratio - 1.0) * 100)
        shift_str = f"{shift_pct:+d}%" if abs(shift_pct) >= 1 else "matched"
        summary = f"Matched {voice.name} ({gender}) · F0 {round(f0)} Hz ({shift_str} pitch) · {warmth}"

    return VoiceProfile(
        engine=engine,
        reference_clip=str(reference_wav),
        estimated_f0_hz=round(f0, 1),
        estimated_gender=gender,
        spectral_centroid_hz=round(centroid, 1),
        warmth_label=warmth,
        rms_db=rms_db,
        matched_voice_id=voice.id,
        matched_voice_name=voice.name,
        pitch_ratio=round(pitch_ratio, 3),
        eq_low_gain_db=eq_low,
        eq_high_gain_db=eq_high,
        summary=summary,
    )


def build_voice_clone_filter(profile: VoiceProfile, base_sr: int = 24000) -> str:
    """Build an ffmpeg audio filter chain to shape TTS timbre toward the original speaker."""
    parts: List[str] = []
    # Gentle pitch adjustment preserving tempo via asetrate + aresample + atempo
    if abs(profile.pitch_ratio - 1.0) >= 0.02:
        r = profile.pitch_ratio
        inv = 1.0 / r
        parts.append(f"asetrate={int(round(base_sr * r))}")
        parts.append(f"aresample={base_sr}")
        parts.append(f"atempo={inv:.4f}")
    if abs(profile.eq_low_gain_db) >= 0.5:
        parts.append(f"equalizer=f=220:t=q:w=1.2:g={profile.eq_low_gain_db:.1f}")
    if abs(profile.eq_high_gain_db) >= 0.5:
        parts.append(f"equalizer=f=3600:t=q:w=1.4:g={profile.eq_high_gain_db:.1f}")
    return ",".join(parts) if parts else "anull"


def synthesize_with_xtts(text: str, reference_wav: Path, target_lang_code: str, out_wav: Path) -> None:
    """Optional zero-shot neural voice cloning via Coqui XTTS-v2 when installed locally."""
    if not is_xtts_available():
        raise RuntimeError("Coqui XTTS-v2 is not installed. Run: pip install TTS")
    from TTS.api import TTS  # type: ignore

    lang = get_language(target_lang_code)
    if not lang.xtts_supported:
        raise RuntimeError(f"XTTS-v2 does not support {lang.label}; use Acoustic Voice Matcher instead.")

    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    tts.tts_to_file(
        text=text,
        speaker_wav=str(reference_wav),
        language=lang.code.lower().split("-")[0] if lang.code != "zh-CN" else "zh-cn",
        file_path=str(out_wav),
    )
