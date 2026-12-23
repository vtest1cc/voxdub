"""FastAPI server for VoxDub — Open-Source Voice Dubbing Studio."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure backend directory is importable regardless of cwd
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from languages import get_language, get_voice, serialize_languages
from pipeline import (
    _edge_tts_to_mp3,
    generate_sample_video,
    rerender_project_output,
    run_full_pipeline,
    synthesize_segment,
)
from voice_clone import VoiceProfile, is_xtts_available

ROOT_DIR = BACKEND_DIR.parent
DATA_DIR = ROOT_DIR / "data"
PROJECTS_DIR = DATA_DIR / "projects"
PREVIEW_DIR = DATA_DIR / "previews"
FRONTEND_DIR = ROOT_DIR / "frontend"

PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VoxDub Studio API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job tracker
JOBS: Dict[str, Dict] = {}
JOBS_LOCK = threading.Lock()

PREVIEW_SAMPLES: Dict[str, str] = {
    "km": "សួស្តី! នេះជាសំឡេងសាកល្បងពី VoxDub។",
    "en": "Hello! This is a neural voice preview from VoxDub Studio.",
    "es": "¡Hola! Esta es una vista previa de voz de VoxDub Studio.",
    "fr": "Bonjour ! Voici un aperçu vocal de VoxDub Studio.",
    "zh-CN": "你好！这是来自 VoxDub 工作室的语音预览。",
    "ja": "こんにちは！これはVoxDubスタジオの音声プレビューです。",
    "ko": "안녕하세요! VoxDub 스튜디오의 음성 미리듣기입니다.",
    "th": "สวัสดีครับ นี่คือตัวอย่างเสียงจาก VoxDub Studio",
    "vi": "Xin chào! Đây là bản nghe thử giọng nói từ VoxDub Studio.",
    "de": "Hallo! Dies ist eine Sprachvorschau von VoxDub Studio.",
    "pt": "Olá! Esta é uma prévia de voz do VoxDub Studio.",
    "it": "Ciao! Questa è un'anteprima vocale di VoxDub Studio.",
    "hi": "नमस्ते! यह VoxDub स्टूडियो का वॉइस प्रीव्यू है।",
    "ru": "Привет! Это предварительный просмотр голоса из VoxDub Studio.",
    "ar": "مرحباً! هذه معاينة صوتية من استوديو VoxDub.",
}


def _project_dir(project_id: str) -> Path:
    safe = "".join(c for c in project_id if c.isalnum() or c in "-_")
    return PROJECTS_DIR / safe


def _load_project(project_id: str) -> Dict:
    pdir = _project_dir(project_id)
    meta_path = pdir / "project.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _save_project(project: Dict) -> None:
    pdir = _project_dir(project["id"])
    pdir.mkdir(parents=True, exist_ok=True)
    meta_path = pdir / "project.json"
    meta_path.write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")


def _update_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)
            JOBS[job_id]["updated_at"] = time.time()


def _run_dub_job(
    job_id: str,
    project_id: str,
    title: str,
    source_path: Path,
    settings: Dict,
    custom_ref_path: Optional[Path] = None,
) -> None:
    pdir = _project_dir(project_id)

    def cb(stage: str, pct: int, message: str) -> None:
        _update_job(job_id, status="running", stage=stage, progress=pct, message=message)

    try:
        result = run_full_pipeline(
            project_dir=pdir,
            source_path=source_path,
            settings=settings,
            progress_cb=cb,
            custom_ref_path=custom_ref_path,
        )
        project = {
            "id": project_id,
            "title": title,
            "created_at": time.time(),
            "source_filename": source_path.name,
            "settings": settings,
            **result,
        }
        _save_project(project)
        _update_job(
            job_id,
            status="done",
            stage="done",
            progress=100,
            message="Dubbing complete!",
            project_id=project_id,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            stage="error",
            progress=0,
            message=str(exc),
            error=str(exc),
        )


def _check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


@app.get("/api/config")
def get_config():
    return {
        "app": "VoxDub",
        "version": "1.0.0",
        "languages": serialize_languages(),
        "engines": {
            "ffmpeg": _check_ffmpeg(),
            "whisper": True,
            "whisper_models": [
                {"id": "tiny", "label": "Tiny (Fastest · ~75 MB)"},
                {"id": "base", "label": "Base (Balanced · ~145 MB)"},
                {"id": "small", "label": "Small (Higher accuracy · ~465 MB)"},
            ],
            "edge_tts": True,
            "translator": "GoogleTranslator (free via deep-translator)",
            "acoustic_clone": True,
            "xtts_v2": is_xtts_available(),
        },
    }


@app.get("/api/projects")
def list_projects():
    items: List[Dict] = []
    for meta_path in sorted(PROJECTS_DIR.glob("*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            items.append({
                "id": data["id"],
                "title": data.get("title", "Untitled Dub"),
                "created_at": data.get("created_at", 0),
                "source_lang": data.get("detected_lang", "auto"),
                "target_lang": data.get("settings", {}).get("target_lang", "km"),
                "duration": data.get("media_info", {}).get("duration", 0),
                "output_is_video": data.get("output_is_video", True),
                "segment_count": len(data.get("segments", [])),
                "voice_mode": data.get("settings", {}).get("voice_mode", "clone"),
            })
        except Exception:
            continue
    return {"projects": items}


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    return _load_project(project_id)


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    pdir = _project_dir(project_id)
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    shutil.rmtree(pdir, ignore_errors=True)
    return {"deleted": project_id}


@app.post("/api/dub")
async def create_dub(
    media: UploadFile = File(...),
    reference_voice: Optional[UploadFile] = File(None),
    source_lang: str = Form("auto"),
    target_lang: str = Form("km"),
    voice_mode: str = Form("clone"),
    voice_id: str = Form(""),
    whisper_model: str = Form("base"),
    sync_mode: str = Form("auto"),
    bg_volume: float = Form(0.14),
    preserve_background: bool = Form(True),
    use_xtts: bool = Form(False),
):
    project_id = uuid.uuid4().hex[:10]
    pdir = _project_dir(project_id)
    pdir.mkdir(parents=True, exist_ok=True)

    ext = Path(media.filename or "input.mp4").suffix.lower() or ".mp4"
    allowed = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mp3", ".wav", ".m4a", ".ogg", ".flac"}
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")

    source_path = pdir / f"source{ext}"
    with source_path.open("wb") as out:
        shutil.copyfileobj(media.file, out)

    custom_ref_path: Optional[Path] = None
    if reference_voice and reference_voice.filename:
        ref_ext = Path(reference_voice.filename).suffix.lower() or ".wav"
        custom_ref_path = pdir / f"custom_ref{ref_ext}"
        with custom_ref_path.open("wb") as out:
            shutil.copyfileobj(reference_voice.file, out)

    settings = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "voice_mode": voice_mode,
        "voice_id": voice_id,
        "whisper_model": whisper_model,
        "sync_mode": sync_mode,
        "bg_volume": max(0.0, min(0.8, float(bg_volume))),
        "preserve_background": bool(preserve_background),
        "use_xtts": bool(use_xtts),
    }
    title = Path(media.filename or "Untitled Media").stem
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "project_id": project_id,
            "status": "queued",
            "stage": "queued",
            "progress": 2,
            "message": "Starting dubbing job…",
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }

    thread = threading.Thread(
        target=_run_dub_job,
        args=(job_id, project_id, title, source_path, settings, custom_ref_path),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "project_id": project_id}


class SampleDubRequest(BaseModel):
    target_lang: str = "km"
    voice_mode: str = "clone"
    voice_id: str = ""
    whisper_model: str = "base"
    sync_mode: str = "auto"
    bg_volume: float = 0.14
    preserve_background: bool = True


@app.post("/api/dub/sample")
def create_sample_dub(req: SampleDubRequest):
    sample_master = DATA_DIR / "sample_demo.mp4"
    project_id = uuid.uuid4().hex[:10]
    pdir = _project_dir(project_id)
    pdir.mkdir(parents=True, exist_ok=True)
    source_path = pdir / "source.mp4"

    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "project_id": project_id,
            "status": "running",
            "stage": "extracting",
            "progress": 4,
            "message": "Preparing studio demo video…",
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }

    settings = {
        "source_lang": "en",
        "target_lang": req.target_lang,
        "voice_mode": req.voice_mode,
        "voice_id": req.voice_id,
        "whisper_model": req.whisper_model,
        "sync_mode": req.sync_mode,
        "bg_volume": max(0.0, min(0.8, float(req.bg_volume))),
        "preserve_background": bool(req.preserve_background),
        "use_xtts": False,
    }

    def _run():
        try:
            if not sample_master.exists():
                generate_sample_video(sample_master)
            shutil.copyfile(sample_master, source_path)
            _run_dub_job(job_id, project_id, "VoxDub Studio Demo", source_path, settings, None)
        except Exception as exc:
            _update_job(job_id, status="error", stage="error", progress=0, message=str(exc), error=str(exc))

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id, "project_id": project_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


class SegmentResynthRequest(BaseModel):
    translated_text: str
    voice_id: Optional[str] = None
    start: Optional[float] = None
    end: Optional[float] = None
    rate_pct: int = 0


@app.post("/api/projects/{project_id}/segments/{seg_id}/resynth")
def resynth_segment(project_id: str, seg_id: int, req: SegmentResynthRequest):
    project = _load_project(project_id)
    pdir = _project_dir(project_id)
    seg = next((s for s in project["segments"] if s["id"] == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found")

    seg["translated_text"] = req.translated_text.strip()
    if req.voice_id is not None:
        seg["voice_id"] = req.voice_id
    if req.start is not None:
        seg["start"] = round(max(0.0, req.start), 3)
    if req.end is not None:
        seg["end"] = round(max(seg["start"] + 0.3, req.end), 3)

    vp_data = project.get("voice_profile")
    vp = VoiceProfile(**vp_data) if vp_data else None
    settings = project["settings"]
    synthesize_segment(
        seg=seg,
        seg_dir=pdir / "segments",
        target_lang_code=settings["target_lang"],
        voice_id=seg.get("voice_id") or project.get("active_voice_id") or get_language(settings["target_lang"]).voices[0].id,
        voice_profile=vp,
        apply_voice_clone=(settings.get("voice_mode") == "clone"),
        sync_mode=settings.get("sync_mode", "auto"),
        rate_pct=max(-35, min(35, req.rate_pct)),
    )
    _save_project(project)
    return {"segment": seg}


class RerenderRequest(BaseModel):
    bg_volume: Optional[float] = None
    preserve_background: Optional[bool] = None
    sync_mode: Optional[str] = None


@app.post("/api/projects/{project_id}/rerender")
def rerender_project(project_id: str, req: RerenderRequest):
    project = _load_project(project_id)
    pdir = _project_dir(project_id)
    source_path = pdir / project["source_filename"]
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Source media file missing")

    if req.bg_volume is not None:
        project["settings"]["bg_volume"] = max(0.0, min(0.8, float(req.bg_volume)))
    if req.preserve_background is not None:
        project["settings"]["preserve_background"] = bool(req.preserve_background)
    if req.sync_mode is not None:
        project["settings"]["sync_mode"] = req.sync_mode

    project = rerender_project_output(project, pdir, source_path)
    _save_project(project)
    return project


@app.get("/api/projects/{project_id}/media/{kind}")
def get_project_media(project_id: str, kind: str):
    project = _load_project(project_id)
    pdir = _project_dir(project_id)
    mapping = {
        "original": (pdir / project["source_filename"], None),
        "dubbed": (pdir / project["output_filename"], None),
        "dubbed_audio": (pdir / "dubbed_mix.wav", "audio/wav"),
        "source_srt": (pdir / "source.srt", "text/plain; charset=utf-8"),
        "dubbed_srt": (pdir / "dubbed.srt", "text/plain; charset=utf-8"),
        "reference": (pdir / "speaker_reference.wav", "audio/wav"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=404, detail="Unknown media kind")
    path, media_type = mapping[kind]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not available: {kind}")

    dl_name = None
    if kind in {"source_srt", "dubbed_srt"}:
        lang = project["settings"]["target_lang"] if kind == "dubbed_srt" else project.get("detected_lang", "src")
        dl_name = f"{project['title']}_{lang}.srt"
    return FileResponse(path, media_type=media_type, filename=dl_name)


@app.get("/api/projects/{project_id}/segment/{seg_id}/audio")
def get_segment_audio(project_id: str, seg_id: int):
    pdir = _project_dir(project_id)
    seg_wav = pdir / "segments" / f"seg_{seg_id:04d}.wav"
    if not seg_wav.exists():
        raise HTTPException(status_code=404, detail="Segment audio not found")
    return FileResponse(seg_wav, media_type="audio/wav")


@app.post("/api/voice-preview")
def preview_voice(voice_id: str = Form(...), lang_code: str = Form("en"), text: str = Form("")):
    v = get_voice(voice_id)
    if not v:
        raise HTTPException(status_code=400, detail="Unknown voice id")
    sample_text = text.strip() or PREVIEW_SAMPLES.get(lang_code, PREVIEW_SAMPLES["en"])
    safe_name = "".join(c for c in f"{voice_id}_{lang_code}" if c.isalnum() or c in "-_")
    out_mp3 = PREVIEW_DIR / f"{safe_name}.mp3"
    if not out_mp3.exists() or text.strip():
        asyncio.run(_edge_tts_to_mp3(sample_text, voice_id, out_mp3))
    return FileResponse(out_mp3, media_type="audio/mpeg")


# Serve frontend assets cleanly
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
    icons_dir = FRONTEND_DIR / "icons"
    if icons_dir.exists():
        app.mount("/icons", StaticFiles(directory=str(icons_dir)), name="icons")


@app.get("/manifest.json")
def serve_manifest():
    manifest_path = FRONTEND_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Manifest not found")
    return FileResponse(manifest_path, media_type="application/manifest+json")


@app.get("/sw.js")
def serve_sw():
    sw_path = FRONTEND_DIR / "sw.js"
    if not sw_path.exists():
        raise HTTPException(status_code=404, detail="Service worker not found")
    return FileResponse(
        sw_path,
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Frontend not built yet."})
    return FileResponse(index_path, media_type="text/html")


@app.get("/{filename}")
def serve_root_asset(filename: str):
    if filename.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = (FRONTEND_DIR / filename).resolve()
    if FRONTEND_DIR.resolve() in candidate.parents and candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")
