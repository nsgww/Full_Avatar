from __future__ import annotations

import re
import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from meeting_avatar.jobs import JOB_DIR, manager
from meeting_avatar.pipeline import list_avatars
from meeting_avatar.runtime import ROOT, ensure_env


AVATAR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac"}
WEB_DIST = ROOT / "web" / "dist"

app = FastAPI(title="MeetingAvatar", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_avatar_id(avatar_id: str) -> str:
    avatar_id = (avatar_id or "").strip()
    if not AVATAR_RE.match(avatar_id):
        raise HTTPException(400, "形象编号只能包含字母、数字、下划线和短横线")
    return avatar_id


def _save_upload(upload: UploadFile, dest: Path, allowed: set[str], max_bytes: int) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"不支持的文件类型: {suffix or 'unknown'}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dest.open("wb") as f:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(400, "上传文件过大")
            f.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "上传文件为空")
    return dest


def _public_job(job: dict) -> dict:
    data = dict(job)
    if data.get("status") == "succeeded" and data.get("type") == "speak":
        data["video_url"] = f"/api/jobs/{data['id']}/video"
        data["download_url"] = f"/api/jobs/{data['id']}/download"
    if data.get("type") == "prepare" and data.get("status") == "succeeded":
        data["loop_url"] = f"/api/avatars/{data['avatar_id']}/loop"
    data.pop("portrait", None)
    data.pop("driving", None)
    data.pop("audio", None)
    return data


@app.on_event("startup")
def _startup() -> None:
    ensure_env()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "service": "MeetingAvatar"}


@app.get("/api/demo")
def demo_assets() -> dict:
    minutes = (ROOT / "assets" / "demo" / "minutes.txt").read_text(encoding="utf-8")
    return {
        "avatar_id": "demo",
        "minutes": minutes,
        "portrait_url": "/api/demo/portrait",
        "driving_url": "/api/demo/driving",
    }


@app.get("/api/demo/portrait")
def demo_portrait() -> FileResponse:
    return FileResponse(ROOT / "assets" / "demo" / "portrait.jpg", media_type="image/jpeg")


@app.get("/api/demo/driving")
def demo_driving() -> FileResponse:
    return FileResponse(ROOT / "assets" / "demo" / "driving.mp4", media_type="video/mp4")


@app.get("/api/avatars")
def avatars() -> dict:
    items = []
    for item in list_avatars():
        avatar_id = item["avatar_id"]
        items.append({
            "avatar_id": avatar_id,
            "ready": item["ready"],
            "portrait_url": f"/api/avatars/{avatar_id}/portrait" if item["portrait"] else "",
            "loop_url": f"/api/avatars/{avatar_id}/loop" if item["motion_loop"] else "",
        })
    return {"avatars": items}


@app.get("/api/avatars/{avatar_id}/portrait")
def avatar_portrait(avatar_id: str) -> FileResponse:
    avatar_id = _safe_avatar_id(avatar_id)
    path = ROOT / "assets" / "avatars" / avatar_id / "portrait.jpg"
    if not path.exists():
        raise HTTPException(404, "形象照片不存在")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/avatars/{avatar_id}/loop")
def avatar_loop(avatar_id: str) -> FileResponse:
    avatar_id = _safe_avatar_id(avatar_id)
    path = ROOT / "assets" / "avatars" / avatar_id / "motion_loop.mp4"
    if not path.exists():
        raise HTTPException(404, "形象循环视频不存在")
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/jobs/prepare")
async def create_prepare_job(
    avatar_id: str = Form(...),
    portrait: UploadFile = File(...),
    driving: UploadFile = File(...),
) -> dict:
    avatar_id = _safe_avatar_id(avatar_id)
    upload_dir = JOB_DIR / "_uploads" / avatar_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir)
    portrait_path = _save_upload(
        portrait,
        upload_dir / f"portrait{Path(portrait.filename or 'portrait.jpg').suffix.lower()}",
        IMAGE_SUFFIXES,
        12 * 1024 * 1024,
    )
    driving_path = _save_upload(
        driving,
        upload_dir / f"driving{Path(driving.filename or 'driving.mp4').suffix.lower()}",
        VIDEO_SUFFIXES,
        120 * 1024 * 1024,
    )
    job = manager.submit_prepare(avatar_id, portrait_path, driving_path)
    return _public_job(job)


@app.post("/api/jobs/speak")
async def create_speak_job(
    avatar_id: str = Form(...),
    text: str = Form(""),
    audio: UploadFile | None = File(None),
) -> dict:
    avatar_id = _safe_avatar_id(avatar_id)
    text = (text or "").strip()
    audio_path = ""
    if audio and audio.filename:
        dest = JOB_DIR / "_uploads" / f"{avatar_id}_audio{Path(audio.filename).suffix.lower()}"
        saved = _save_upload(audio, dest, AUDIO_SUFFIXES, 80 * 1024 * 1024)
        audio_path = str(saved)
    if not text and not audio_path:
        raise HTTPException(400, "请提交会议纪要或录音")
    job = manager.submit_speak(avatar_id, text, audio_path)
    return _public_job(job)


@app.get("/api/jobs")
def jobs(limit: int = 20) -> dict:
    return {"jobs": [_public_job(job) for job in manager.list_jobs(limit=limit)]}


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str) -> dict:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return _public_job(job)


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str) -> FileResponse:
    job = manager.get(job_id)
    if not job or job.get("type") != "speak":
        raise HTTPException(404, "成片不存在")
    path = Path(job.get("output") or "")
    if job.get("status") != "succeeded" or not path.exists():
        raise HTTPException(404, "成片尚未生成")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/download")
def job_download(job_id: str) -> FileResponse:
    job = manager.get(job_id)
    if not job or job.get("type") != "speak":
        raise HTTPException(404, "成片不存在")
    path = Path(job.get("output") or "")
    if job.get("status") != "succeeded" or not path.exists():
        raise HTTPException(404, "成片尚未生成")
    filename = f"{job.get('avatar_id', 'avatar')}-{job_id}.mp4"
    return FileResponse(path, media_type="video/mp4", filename=filename)


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="web")
