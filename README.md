# VoxDub — Open-Source Voice Dubbing Studio

VoxDub is a web app and installable **PWA** for dubbing video and audio files using free, open-source AI tools — including **Khmer (`ភាសាខ្មែរ`)**, English, Spanish, French, Chinese, Japanese, Korean, Thai, Vietnamese, and more.

## Features
- **End-to-End Video & Audio Dubbing:** Upload MP4, MOV, MKV, WebM, MP3, WAV, or M4A (or click **Try Sample Demo**).
- **Speech Recognition:** Local `faster-whisper` (CPU `int8`, `tiny` / `base` / `small`) with automatic language detection.
- **Translation:** Free translation via Google GTX with `deep-translator` fallback, supporting Khmer and 14+ languages.
- **Neural Voices (incl. Khmer):** Powered by `edge-tts` — includes `km-KH-PisethNeural` and `km-KH-SreymomNeural` with live voice preview.
- **Voice Matching / Cloning:**
  - **Acoustic Voice Matcher (default, CPU):** Analyzes the original speaker's fundamental pitch (`F0`), gender presentation, and spectral warmth from an auto-extracted or uploaded reference clip, then matches the closest neural voice with subtle pitch and EQ shaping. Works for **Khmer** and all languages with zero GPU required.
  - **Zero-Shot Neural Cloning Hook (optional GPU):** Automatically unlocks Coqui **XTTS-v2** if you install `pip install TTS`.
- **Smart Timing & Background Ducking:** Auto-fits dubbed segment tempo via `ffmpeg atempo`, keeps original music/ambience ducked behind dubbed speech, and exports `.mp4` / `.mp3` / `.wav` + `.srt` subtitles.
- **Installable iPhone PWA:** Includes `manifest.json`, `sw.js`, iOS Home Screen icons (`apple-touch-icon.png`), safe-area layout, and mobile-optimized controls.

## Quick Start (Local Computer)

```bash
chmod +x start.sh
./start.sh
```

Then open `http://localhost:8000` in your browser.

## Install on Your iPhone (PWA)

Because Whisper and `ffmpeg` run on a server, deploy VoxDub to any HTTPS host first:

### Option A: Render (Blueprint included)
1. Push this folder to a GitHub repository.
2. In Render, choose **New → Blueprint** and select the repo (`render.yaml` is already configured).
   - *Tip:* Free instances have limited RAM (~512 MB), so choose the **Tiny** Whisper model on free tier or upgrade to a 2 GB plan for `base`/`small`.

### Option B: Hugging Face Spaces (Docker, 16 GB RAM free)
1. Create a new **Docker** Space on Hugging Face.
2. Push this folder to the Space repo — the `Dockerfile` already listens on port `7860` and runs as non-root `appuser`.

### Option C: Local Docker
```bash
docker build -t voxdub .
docker run -p 7860:7860 voxdub
```

### Add to iPhone Home Screen
1. Open your deployed `https://...` VoxDub URL in **Safari** on your iPhone.
2. Tap the **Share** button → **Add to Home Screen** → **Add**.
3. VoxDub now opens full-screen from its own Home Screen icon!

### Optional: Enable XTTS-v2 Neural Voice Cloning (GPU recommended)
```bash
.venv/bin/pip install TTS
```
Restart VoxDub and the XTTS-v2 checkbox will appear under **Match Speaker**. Note: XTTS-v2 supports 17 languages (EN, ES, FR, ZH, JA, KO, HI, AR, etc.); Khmer uses the Acoustic Voice Matcher + Edge TTS neural voices.
