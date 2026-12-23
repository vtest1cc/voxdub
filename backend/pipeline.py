"""End-to-end open-source video/audio dubbing pipeline for VoxDub.

Pipeline stages:
  1. probe & extract_audio (ffmpeg / ffprobe)
  2. transcribe (faster-whisper, CPU int8, auto-detect or explicit incl. Khmer)
  3. translate (deep-translator / GoogleTranslator free API, incl. Khmer)
  4. profile_voice (acoustic F0/timbre analysis or custom sample + optional XTTS-v2)
  5. synthesize_segments (edge-tts neural voices incl. Khmer km-KH-PisethNeural & SreymomNeural)
  6. assemble_and_mux (time-fit via atempo, background ducking, ffmpeg H.264/AAC mux + SRT)
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from languages import get_language, get_voice
from voice_clone import (
    VoiceProfile,
    analyze_and_build_profile,
    build_voice_clone_filter,
    extract_reference_clip,
    is_xtts_available,
    synthesize_with_xtts,
)

SAMPLE_RATE = 24000
_whisper_models: Dict[str, object] = {}

ProgressCb = Callable[[str, int, str], None]


def _noop_progress(stage: str, pct: int, message: str) -> None:
    pass


def probe_media(path: Path) -> Dict:
    """Return duration, stream presence, resolution, and fps via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    fmt = info.get("format", {})
    video_stream = next((s for s in streams if s.get("codec_type") == "video" and s.get("codec_name") not in {"mjpeg", "png"}), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(fmt.get("duration") or (video_stream or audio_stream or {}).get("duration") or 0.0)
    return {
        "duration": round(duration, 3),
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
        "width": int(video_stream.get("width", 0)) if video_stream else 0,
        "height": int(video_stream.get("height", 0)) if video_stream else 0,
        "video_codec": video_stream.get("codec_name") if video_stream else None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "size_bytes": int(fmt.get("size") or path.stat().st_size),
    }


def extract_audio_wav(source_path: Path, out_wav: Path, sr: int = 16000) -> Path:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


def read_wav_float32(path: Path) -> Tuple[np.ndarray, int]:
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


def write_wav_int16(path: Path, samples: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    clipped = np.clip(samples, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def compute_waveform_peaks(wav_path: Path, num_bars: int = 160) -> List[float]:
    if not wav_path.exists():
        return [0.0] * num_bars
    samples, _ = read_wav_float32(wav_path)
    if len(samples) == 0:
        return [0.0] * num_bars
    chunk_size = max(1, len(samples) // num_bars)
    peaks: List[float] = []
    for i in range(num_bars):
        seg = samples[i * chunk_size : (i + 1) * chunk_size]
        if len(seg) == 0:
            peaks.append(0.0)
        else:
            peaks.append(float(np.max(np.abs(seg))))
    max_p = max(peaks) if peaks else 1.0
    if max_p < 1e-5:
        return [0.0] * num_bars
    return [round(p / max_p, 3) for p in peaks]


def _get_whisper_model(model_size: str = "base"):
    from faster_whisper import WhisperModel

    if model_size not in _whisper_models:
        _whisper_models[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _whisper_models[model_size]


def transcribe_audio(
    wav_path: Path,
    source_lang: str = "auto",
    model_size: str = "base",
) -> Tuple[str, float, List[Dict]]:
    """Transcribe speech using faster-whisper and return (detected_lang, probability, segments)."""
    model = _get_whisper_model(model_size)
    lang_arg = None
    if source_lang and source_lang != "auto":
        lang_arg = get_language(source_lang).whisper_code

    audio_samples, sr = read_wav_float32(wav_path)
    if sr != 16000 and len(audio_samples) > 0:
        # Fallback if a non-16k wav is ever passed
        audio_input = str(wav_path)
    else:
        audio_input = audio_samples

    raw_segments, info = model.transcribe(
        audio_input,
        language=lang_arg,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 380},
    )

    segments: List[Dict] = []
    for idx, seg in enumerate(raw_segments):
        text = (seg.text or "").strip()
        if not text:
            continue
        start = round(float(seg.start), 3)
        end = round(max(start + 0.3, float(seg.end)), 3)
        segments.append({
            "id": idx,
            "start": start,
            "end": end,
            "original_text": text,
            "translated_text": "",
            "voice_id": "",
            "speed_factor": 1.0,
            "dubbed_duration": 0.0,
            "audio_ready": False,
        })

    # Fallback if VAD filtered everything on a quiet/music clip
    if not segments:
        raw_segments, info = model.transcribe(audio_input, language=lang_arg, beam_size=3, vad_filter=False)
        for idx, seg in enumerate(raw_segments):
            text = (seg.text or "").strip()
            if not text:
                continue
            start = round(float(seg.start), 3)
            end = round(max(start + 0.3, float(seg.end)), 3)
            segments.append({
                "id": idx,
                "start": start,
                "end": end,
                "original_text": text,
                "translated_text": "",
                "voice_id": "",
                "speed_factor": 1.0,
                "dubbed_duration": 0.0,
                "audio_ready": False,
            })

    def _gtx_translate(text: str, src_code: str, tgt_code: str) -> str:
    """Multi-endpoint translator via POST/GET + MyMemory fallback (supports Khmer on Render)."""
    import time
    import urllib.parse
    import urllib.request

    def _gtx_translate(text: str, src_code: str, tgt_code: str) -> str:
    """Multi-endpoint translator via POST + MyMemory fallback (supports Khmer on Render)."""
    import time
    import urllib.parse
    import urllib.request

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
    }
    endpoints = (
        ("googleapis.com", "/translate_a/single", "gtx"),
        ("google.com", "/translate_a/t", "dict-chrome-ex"),
    )
    for host, path, client in endpoints:
        for attempt in range(2):
            try:
                q = urllib.parse.urlencode({"client": client, "sl": src_code, "tl": tgt_code, "dt": "t"})
                body = urllib.parse.urlencode({"q": text}).encode("utf-8")
                req = urllib.request.Request(f"https://{host}{path}?{q}", data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, list) and data and isinstance(data[0], list):
                    out = "".join(c[0] for c in data[0] if isinstance(c, list) and c and isinstance(c[0], str)).strip()
                    if out:
                        return out
                if isinstance(data, list) and data and isinstance(data[0], str):
                    return data[0].strip()
            except Exception:
                time.sleep(0.6 * (attempt + 1))

    pair_src = "en" if src_code == "auto" else src_code
    mm_q = urllib.parse.urlencode({"q": text[:480], "langpair": f"{pair_src}|{tgt_code}"})
    mm_req = urllib.request.Request(
        f"https://translated.net?{mm_q}",
        headers={"User-Agent": headers["User-Agent"]},
    )
    with urllib.request.urlopen(mm_req, timeout=15) as resp:
        mm_data = json.loads(resp.read().decode("utf-8"))
    translated = (mm_data.get("responseData", {}).get("translatedText") or "").strip()
    if translated and "MYMEMORY WARNING" not in translated.upper():
        return translated
    return ""

                    out = "".join(c[0] for c in data[0] if isinstance(c, list) and c and isinstance(c[0], str)).strip()
                    if out:
                        return out
                if isinstance(data, list) and data and isinstance(data[0], str):
                    return data[0].strip()
            except Exception:
                time.sleep(0.6 * (attempt + 1))

    # Fallback: MyMemory API (free, supports Khmer 'km')
    pair_src = "en" if src_code == "auto" else src_code
    mm_q = urllib.parse.urlencode({"q": text[:480], "langpair": f"{pair_src}|{tgt_code}"})
    mm_req = urllib.request.Request(f"https://translated.net?{mm_q}", headers={"User-Agent": headers["User-Agent"]})
    with urllib.request.urlopen(mm_req, timeout=15) as resp:
        mm_data = json.loads(resp.read().decode("utf-8"))
    translated = (mm_data.get("responseData", {}).get("translatedText") or "").strip()
    if translated and "MYMEMORY WARNING" not in translated.upper():
        return translated
    return ""

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    parts = [chunk[0] for chunk in (payload[0] or []) if chunk and chunk[0]]
    return "".join(parts).strip()


def translate_segments(
    segments: List[Dict],
    source_lang_code: str,
    target_lang_code: str,
) -> List[Dict]:
    """Translate each segment using free Google GTX endpoint (supports Khmer), with deep-translator fallback."""
    src_cfg = get_language(source_lang_code) if source_lang_code and source_lang_code != "auto" else None
    tgt_cfg = get_language(target_lang_code)
    src_code = src_cfg.translator_code if src_cfg else "auto"
    tgt_code = tgt_cfg.translator_code

    if src_code == tgt_code:
        for seg in segments:
            seg["translated_text"] = seg["original_text"]
        return segments

    if not segments:
        return segments

    # Primary: direct GTX endpoint per segment (fast, reliable, handles Khmer cleanly)
    failed = 0
    for seg in segments:
        text = seg["original_text"].strip()
        if not text:
            seg["translated_text"] = ""
            continue
        translated = ""
        for attempt in range(2):
            try:
                translated = _gtx_translate(text, src_code, tgt_code)
                if translated:
                    break
            except Exception:
                pass
        if not translated:
            # Secondary fallback: deep-translator
            try:
                from deep_translator import GoogleTranslator

                translated = (GoogleTranslator(source=src_code, target=tgt_code).translate(text) or "").strip()
            except Exception:
                translated = ""
        if translated:
            seg["translated_text"] = translated
        else:
            seg["translated_text"] = text
            failed += 1

    if failed == len(segments):
        raise RuntimeError(f"Translation to {tgt_cfg.label} failed for all segments. Check network access and retry.")
    return segments


async def _edge_tts_to_mp3(text: str, voice_id: str, out_mp3: Path, rate_pct: int = 0) -> None:
    import edge_tts

    rate_str = f"{rate_pct:+d}%"
    fallback_candidates = [voice_id]
    v_opt = get_voice(voice_id)
    if v_opt:
        lang = get_language(v_opt.locale.split("-")[0])
        for alt in lang.voices:
            if alt.id not in fallback_candidates:
                fallback_candidates.append(alt.id)

    last_err: Optional[Exception] = None
    for attempt_voice in fallback_candidates[:2]:
        for retry in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=attempt_voice, rate=rate_str)
                await comm.save(str(out_mp3))
                if out_mp3.exists() and out_mp3.stat().st_size > 200:
                    return
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(0.7 * (retry + 1))
    if last_err:
        raise last_err
    raise RuntimeError(f"Edge TTS failed to synthesize audio with voice {voice_id}")


def _atempo_chain(speed: float) -> str:
    """Build ffmpeg atempo filter supporting ratios outside [0.5, 2.0]."""
    speed = max(0.5, min(2.5, speed))
    filters: List[str] = []
    remaining = speed
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining *= 2.0
    filters.append(f"atempo={remaining:.4f}")
    return ",".join(filters)


def synthesize_segment(
    seg: Dict,
    seg_dir: Path,
    target_lang_code: str,
    voice_id: str,
    voice_profile: Optional[VoiceProfile] = None,
    apply_voice_clone: bool = False,
    sync_mode: str = "auto",  # "auto", "natural", "strict"
    rate_pct: int = 0,
) -> Dict:
    """Synthesize a single segment, apply optional voice shaping + smart timing fit."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    text = (seg.get("translated_text") or seg.get("original_text") or "").strip()
    raw_mp3 = seg_dir / f"seg_{seg['id']:04d}_raw.mp3"
    shaped_wav = seg_dir / f"seg_{seg['id']:04d}_shaped.wav"
    final_wav = seg_dir / f"seg_{seg['id']:04d}.wav"

    if not text:
        write_wav_int16(final_wav, np.zeros(int(SAMPLE_RATE * 0.2), dtype=np.float32), SAMPLE_RATE)
        seg["audio_ready"] = True
        seg["dubbed_duration"] = 0.0
        seg["speed_factor"] = 1.0
        return seg

    chosen_voice = seg.get("voice_id") or voice_id
    if not get_voice(chosen_voice):
        chosen_voice = get_language(target_lang_code).voices[0].id
    seg["voice_id"] = chosen_voice

    used_xtts = False
    if apply_voice_clone and voice_profile and voice_profile.engine == "xtts":
        try:
            synthesize_with_xtts(text, Path(voice_profile.reference_clip), target_lang_code, shaped_wav)
            used_xtts = True
        except Exception:
            used_xtts = False

    if not used_xtts:
        asyncio.run(_edge_tts_to_mp3(text, chosen_voice, raw_mp3, rate_pct=rate_pct))
        # Trim leading/trailing silence softly and apply optional acoustic timbre match
        base_filters = ["aresample=" + str(SAMPLE_RATE), "silenceremove=start_periods=1:start_threshold=-46dB:start_silence=0.05"]
        if apply_voice_clone and voice_profile and voice_profile.engine == "acoustic":
            vf = build_voice_clone_filter(voice_profile, base_sr=SAMPLE_RATE)
            if vf != "anull":
                base_filters.append(vf)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_mp3),
            "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-af", ",".join(base_filters),
            "-c:a", "pcm_s16le",
            str(shaped_wav),
        ]
        subprocess.run(cmd, check=True)

    # Measure synthesized duration and calculate time-fit factor
    samples, sr = read_wav_float32(shaped_wav)
    raw_dur = len(samples) / float(sr) if sr else 0.0
    slot_dur = max(0.35, float(seg["end"]) - float(seg["start"]))

    speed = 1.0
    if raw_dur > 0.1:
        ratio = raw_dur / slot_dur
        if sync_mode == "strict":
            speed = float(np.clip(ratio, 0.72, 1.65))
        elif sync_mode == "auto":
            if ratio > 1.06:
                speed = float(np.clip(ratio, 1.0, 1.38))
            elif ratio < 0.72:
                speed = float(np.clip(ratio, 0.85, 1.0))
        # "natural" keeps speed = 1.0

    if abs(speed - 1.0) >= 0.03:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(shaped_wav),
            "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-af", _atempo_chain(speed),
            "-c:a", "pcm_s16le",
            str(final_wav),
        ]
        subprocess.run(cmd, check=True)
    else:
        shutil.copyfile(shaped_wav, final_wav)

    final_samples, final_sr = read_wav_float32(final_wav)
    seg["dubbed_duration"] = round(len(final_samples) / float(final_sr), 3) if final_sr else 0.0
    seg["speed_factor"] = round(speed, 2)
    seg["audio_ready"] = True
    return seg


def assemble_dubbed_audio(
    project_dir: Path,
    source_path: Path,
    media_info: Dict,
    segments: List[Dict],
    bg_volume: float = 0.15,
    preserve_background: bool = True,
) -> Path:
    """Assemble dubbed segments onto the original timeline with optional background ducking."""
    seg_dir = project_dir / "segments"
    dub_only_wav = project_dir / "dubbed_speech.wav"
    final_wav = project_dir / "dubbed_mix.wav"

    # Determine timeline length: max(original duration, last dubbed segment end)
    last_end = float(media_info.get("duration") or 0.0)
    for seg in segments:
        last_end = max(last_end, float(seg["start"]) + float(seg.get("dubbed_duration") or 0.0))
    total_samples = max(SAMPLE_RATE, int(math.ceil(last_end * SAMPLE_RATE)))

    speech_track = np.zeros(total_samples, dtype=np.float32)
    duck_mask = np.ones(total_samples, dtype=np.float32)

    cursor_end_sample = 0
    for seg in sorted(segments, key=lambda s: float(s["start"])):
        seg_wav = seg_dir / f"seg_{seg['id']:04d}.wav"
        if not seg_wav.exists():
            continue
        samples, sr = read_wav_float32(seg_wav)
        if len(samples) == 0:
            continue
        if sr != SAMPLE_RATE:
            tmp_rs = seg_dir / f"seg_{seg['id']:04d}_rs.wav"
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(seg_wav), "-ac", "1", "-ar", str(SAMPLE_RATE),
                str(tmp_rs),
            ], check=True)
            samples, _ = read_wav_float32(tmp_rs)

        # Normalize each segment cleanly so loudness stays consistent
        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        if peak > 1e-4:
            samples = samples * (0.84 / peak)

        # Avoid overlapping previous dubbed segment
        desired_start = int(max(0.0, float(seg["start"])) * SAMPLE_RATE)
        start_sample = max(desired_start, cursor_end_sample + int(0.04 * SAMPLE_RATE))
        end_sample = start_sample + len(samples)
        if end_sample > len(speech_track):
            pad = end_sample - len(speech_track)
            speech_track = np.pad(speech_track, (0, pad))
            duck_mask = np.pad(duck_mask, (0, pad), constant_values=1.0)

        # Apply tiny 12ms fade in/out to avoid clicks
        fade_len = min(int(0.012 * SAMPLE_RATE), len(samples) // 4)
        if fade_len > 1:
            samples = samples.copy()
            samples[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            samples[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

        speech_track[start_sample:end_sample] += samples
        cursor_end_sample = end_sample

        # Duck background audio smoothly wherever dubbed voice plays
        duck_pad = int(0.15 * SAMPLE_RATE)
        d_start = max(0, start_sample - duck_pad)
        d_end = min(len(duck_mask), end_sample + duck_pad)
        duck_mask[d_start:d_end] = np.minimum(duck_mask[d_start:d_end], max(0.0, min(1.0, bg_volume)))

    write_wav_int16(dub_only_wav, speech_track, SAMPLE_RATE)

    if preserve_background and bg_volume > 0.01 and media_info.get("has_audio"):
        bg_wav = project_dir / "source_24k.wav"
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source_path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le", str(bg_wav),
        ], check=True)
        bg_samples, _ = read_wav_float32(bg_wav)
        if len(bg_samples) < len(speech_track):
            bg_samples = np.pad(bg_samples, (0, len(speech_track) - len(bg_samples)))
        else:
            bg_samples = bg_samples[: len(speech_track)]

        # Smooth duck envelope (~80ms box filter)
        k = int(0.08 * SAMPLE_RATE)
        if k > 1:
            kernel = np.ones(k, dtype=np.float32) / k
            smooth_duck = np.convolve(duck_mask, kernel, mode="same")
        else:
            smooth_duck = duck_mask

        # Outside speech regions keep bg slightly gentler (max 0.6) so transitions feel cinematic
        mixed = speech_track + bg_samples * np.minimum(smooth_duck, 0.72)
        # Soft limiter
        max_amp = float(np.max(np.abs(mixed))) if len(mixed) else 1.0
        if max_amp > 0.96:
            mixed = mixed * (0.94 / max_amp)
        write_wav_int16(final_wav, mixed, SAMPLE_RATE)
    else:
        shutil.copyfile(dub_only_wav, final_wav)

    return final_wav


def mux_output(
    project_dir: Path,
    source_path: Path,
    media_info: Dict,
    dubbed_wav: Path,
) -> Path:
    """Mux dubbed audio back onto video (.mp4) or export clean .mp3 for audio sources."""
    if media_info.get("has_video"):
        out_path = project_dir / "dubbed_output.mp4"
        # Try fast stream copy first, fallback to H.264 re-encode if codec isn't mp4-friendly
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source_path),
            "-i", str(dubbed_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            "-movflags", "+faststart",
            "-shortest",
            str(out_path),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            cmd_re = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(source_path),
                "-i", str(dubbed_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                "-movflags", "+faststart",
                "-shortest",
                str(out_path),
            ]
            subprocess.run(cmd_re, check=True)
        return out_path
    else:
        out_path = project_dir / "dubbed_output.mp3"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(dubbed_wav),
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        return out_path


def _format_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: List[Dict], out_path: Path, field: str = "translated_text") -> Path:
    lines: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = (seg.get(field) or seg.get("original_text") or "").strip()
        if not text:
            continue
        lines.append(str(idx))
        lines.append(f"{_format_srt_time(float(seg['start']))} --> {_format_srt_time(float(seg['end']))}")
        lines.append(text)
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_full_pipeline(
    project_dir: Path,
    source_path: Path,
    settings: Dict,
    progress_cb: ProgressCb = _noop_progress,
    custom_ref_path: Optional[Path] = None,
) -> Dict:
    """Execute the full dubbing pipeline and persist project metadata."""
    source_lang = settings.get("source_lang", "auto")
    target_lang = settings.get("target_lang", "km")
    voice_mode = settings.get("voice_mode", "clone")  # "clone" or "preset"
    preferred_voice_id = settings.get("voice_id") or None
    model_size = settings.get("whisper_model", "base")
    sync_mode = settings.get("sync_mode", "auto")
    bg_volume = float(settings.get("bg_volume", 0.14))
    preserve_bg = bool(settings.get("preserve_background", True))
    use_xtts = bool(settings.get("use_xtts", False))

    progress_cb("extracting", 8, "Inspecting media and extracting audio track…")
    media_info = probe_media(source_path)
    if not media_info["has_audio"]:
        raise ValueError("The uploaded file has no audio track to dub.")

    source_wav = project_dir / "source_16k.wav"
    extract_audio_wav(source_path, source_wav, sr=16000)
    orig_peaks = compute_waveform_peaks(source_wav, num_bars=160)

    progress_cb("transcribing", 22, f"Transcribing speech with Whisper ({model_size})…")
    detected_lang, detect_prob, segments = transcribe_audio(source_wav, source_lang=source_lang, model_size=model_size)
    if not segments:
        raise ValueError("No speech was detected in this file. Try a clip with clearer dialogue.")

    progress_cb("translating", 44, f"Translating {len(segments)} segments to {get_language(target_lang).label}…")
    effective_src = source_lang if source_lang != "auto" else detected_lang
    segments = translate_segments(segments, effective_src, target_lang)

    progress_cb("profiling_voice", 56, "Analyzing speaker pitch and timbre for voice matching…")
    ref_wav = project_dir / "speaker_reference.wav"
    if custom_ref_path and custom_ref_path.exists():
        extract_audio_wav(custom_ref_path, ref_wav, sr=22050)
    else:
        extract_reference_clip(source_wav, ref_wav, segments=segments, max_seconds=10.0)

    apply_clone = voice_mode == "clone"
    profile = analyze_and_build_profile(
        reference_wav=ref_wav,
        target_lang_code=target_lang,
        preferred_voice_id=preferred_voice_id if voice_mode == "preset" else None,
        use_xtts=use_xtts and apply_clone,
    )
    active_voice_id = preferred_voice_id if (voice_mode == "preset" and preferred_voice_id) else profile.matched_voice_id

    seg_dir = project_dir / "segments"
    total = len(segments)
    for i, seg in enumerate(segments):
        pct = 60 + int(28 * (i / max(1, total)))
        progress_cb("synthesizing", pct, f"Synthesizing dubbed voice ({i + 1}/{total})…")
        synthesize_segment(
            seg=seg,
            seg_dir=seg_dir,
            target_lang_code=target_lang,
            voice_id=active_voice_id,
            voice_profile=profile,
            apply_voice_clone=apply_clone,
            sync_mode=sync_mode,
        )

    progress_cb("muxing", 92, "Mixing dubbed track, ducking background audio, and exporting…")
    dubbed_wav = assemble_dubbed_audio(
        project_dir=project_dir,
        source_path=source_path,
        media_info=media_info,
        segments=segments,
        bg_volume=bg_volume,
        preserve_background=preserve_bg,
    )
    dub_peaks = compute_waveform_peaks(dubbed_wav, num_bars=160)
    out_path = mux_output(project_dir, source_path, media_info, dubbed_wav)
    write_srt(segments, project_dir / "source.srt", field="original_text")
    write_srt(segments, project_dir / "dubbed.srt", field="translated_text")

    result = {
        "media_info": media_info,
        "detected_lang": detected_lang,
        "detect_prob": detect_prob,
        "segments": segments,
        "voice_profile": profile.to_dict(),
        "active_voice_id": active_voice_id,
        "orig_peaks": orig_peaks,
        "dub_peaks": dub_peaks,
        "output_filename": out_path.name,
        "output_is_video": media_info["has_video"],
        "xtts_available": is_xtts_available(),
    }
    progress_cb("done", 100, "Dubbing complete!")
    return result


def rerender_project_output(project: Dict, project_dir: Path, source_path: Path) -> Dict:
    """Re-assemble mix, mux video/audio, waveforms, and SRT after segment edits."""
    settings = project["settings"]
    dubbed_wav = assemble_dubbed_audio(
        project_dir=project_dir,
        source_path=source_path,
        media_info=project["media_info"],
        segments=project["segments"],
        bg_volume=float(settings.get("bg_volume", 0.14)),
        preserve_background=bool(settings.get("preserve_background", True)),
    )
    dub_peaks = compute_waveform_peaks(dubbed_wav, num_bars=160)
    out_path = mux_output(project_dir, source_path, project["media_info"], dubbed_wav)
    write_srt(project["segments"], project_dir / "source.srt", field="original_text")
    write_srt(project["segments"], project_dir / "dubbed.srt", field="translated_text")
    project["dub_peaks"] = dub_peaks
    project["output_filename"] = out_path.name
    return project


def generate_sample_video(out_path: Path) -> Path:
    """Generate a real short English demo video with spoken dialogue + studio waveform visuals."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / "_sample_tmp"
    tmp_dir.mkdir(exist_ok=True)

    lines = [
        ("Welcome to VoxDub, an open source studio for voice dubbing.", 0.4),
        ("Upload any video, pick your language including Khmer, and press dub.", 4.6),
        ("You can match the original speaker's voice and edit every line.", 9.4),
    ]
    sample_voice = "en-US-GuyNeural"
    total_dur = 14.2
    track = np.zeros(int(total_dur * SAMPLE_RATE), dtype=np.float32)

    for idx, (text, start_s) in enumerate(lines):
        mp3 = tmp_dir / f"line_{idx}.mp3"
        wav = tmp_dir / f"line_{idx}.wav"
        asyncio.run(_edge_tts_to_mp3(text, sample_voice, mp3))
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(mp3), "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le", str(wav),
        ], check=True)
        seg_audio, _ = read_wav_float32(wav)
        pos = int(start_s * SAMPLE_RATE)
        end = pos + len(seg_audio)
        if end > len(track):
            track = np.pad(track, (0, end - len(track)))
        track[pos:end] += seg_audio * 0.9

    # Add subtle warm ambient pad so background ducking is audible
    t = np.arange(len(track), dtype=np.float32) / SAMPLE_RATE
    pad = 0.032 * (np.sin(2 * math.pi * 110.0 * t) + 0.5 * np.sin(2 * math.pi * 164.81 * t))
    fade_env = np.minimum(1.0, np.minimum(t / 0.8, (t[-1] - t) / 1.2))
    mixed = np.clip(track + pad * np.clip(fade_env, 0.0, 1.0), -0.98, 0.98)

    voice_wav = tmp_dir / "sample_audio.wav"
    write_wav_int16(voice_wav, mixed, SAMPLE_RATE)
    dur_s = len(mixed) / SAMPLE_RATE

    # Create a sleek 1280x720 animated waveform studio video with ffmpeg
    filter_complex = (
        f"[1:a]showwaves=s=1280x260:mode=cline:rate=25:colors=#e58f2a|#f5c074:scale=sqrt[sw];"
        f"color=c=#141517:s=1280x720:d={dur_s:.2f}:r=25[bg];"
        f"[bg][sw]overlay=(W-w)/2:(H-h)/2+40[v1];"
        f"[v1]drawbox=x=0:y=0:w=1280:h=6:color=#e58f2a@0.9:t=fill,"
        f"drawtext=text='VOXDUB STUDIO DEMO':fontcolor=#f2ede4:fontsize=42:x=(w-text_w)/2:y=145,"
        f"drawtext=text='English Source Track · Ready for Multi-Language & Khmer Dubbing':fontcolor=#9ea3ad:fontsize=22:x=(w-text_w)/2:y=205,"
        f"drawtext=text='00\\:00 — 00\\:{int(dur_s):02d}  |  24 kHz Neural Speech':fontcolor=#6d727c:fontsize=18:x=(w-text_w)/2:y=565[vout]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=#141517:s=1280x720:d={dur_s:.2f}:r=25",
        "-i", str(voice_wav),
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_path
