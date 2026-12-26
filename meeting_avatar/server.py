from __future__ import annotations

import json
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from meeting_avatar.jobs import JOB_DIR, manager
from meeting_avatar.pipeline import list_avatars
from meeting_avatar.runtime import ROOT, ensure_env, load_runtime


AVATAR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
TRANSCRIPTS_KEY = "transcripts_base_url"
TRANSCRIPTS_URL_RE = re.compile(r"^https?://[^\s]+$")
TRANSCRIPT_FILENAME_RE = re.compile(r"^[\w.\-]+$")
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


AB_KEYS = (
    "use_float16",
    "parsing_mode",
    "encode_preset",
    "encode_codec",
    "silence_close_rms",
    "silence_open_rms",
    "loop_temporal_smooth",
    "driving_smooth_observation_variance",
    "loop_fade",
)


@app.get("/api/config")
def runtime_config() -> dict:
    cfg = load_runtime()
    values = {key: cfg[key] for key in AB_KEYS if key in cfg}
    return {"ab": values, "transcripts_base_url": cfg.get(TRANSCRIPTS_KEY, ""), "config": cfg}


@app.put("/api/config/transcripts")
def update_transcripts_base(body: dict) -> dict:
    value = (body.get(TRANSCRIPTS_KEY) or "").strip()
    if value and not TRANSCRIPTS_URL_RE.match(value):
        raise HTTPException(400, "接口地址必须是 http:// 或 https:// 开头，例如 http://192.168.1.10:9000")
    value = value.rstrip("/")
    cfg_path = ROOT / "configs" / "runtime.json"
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as exc:
        raise HTTPException(500, f"读取配置失败: {exc}")
    cfg[TRANSCRIPTS_KEY] = value
    try:
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except Exception as exc:
        raise HTTPException(500, f"写入配置失败: {exc}")
    return {TRANSCRIPTS_KEY: value}


def _transcripts_base() -> str:
    base = (load_runtime().get(TRANSCRIPTS_KEY) or "").strip().rstrip("/")
    if not base:
        raise HTTPException(400, "请先在界面设置转写服务接口地址（例如 http://192.168.1.10:9000）")
    return base


def _proxy_get(url: str, accept: str = "application/json"):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "MeetingAvatar/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read()
            content_type = resp.headers.get("Content-Type", "application/json; charset=utf-8")
            return body, content_type
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400] or exc.reason
        raise HTTPException(exc.code, f"转写服务返回错误: {detail}")
    except urllib.error.URLError as exc:
        raise HTTPException(502, f"无法连接转写服务 {url}: {exc.reason}")
    except Exception as exc:
        raise HTTPException(502, f"请求转写服务失败: {exc}")


@app.get("/api/transcripts")
def transcripts_list(limit: int = 50, offset: int = 0, q: str = ""):
    base = _transcripts_base()
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    query = urllib.parse.urlencode({"limit": limit, "offset": offset, **({"q": q} if q else {})})
    body, _ = _proxy_get(f"{base}/v1/transcripts?{query}")
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        raise HTTPException(502, "转写服务返回了无法解析的列表数据")


@app.get("/api/transcripts/{filename}/summary")
def transcript_summary(filename: str):
    if not TRANSCRIPT_FILENAME_RE.match(filename):
        raise HTTPException(400, "invalid filename")
    base = _transcripts_base()
    body, _ = _proxy_get(f"{base}/v1/transcripts/{urllib.parse.quote(filename)}/summary")
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        raise HTTPException(502, "转写服务返回了无法解析的纪要数据")


@app.get("/api/transcripts/{filename}/text")
def transcript_text(filename: str):
    if not TRANSCRIPT_FILENAME_RE.match(filename):
        raise HTTPException(400, "invalid filename")
    base = _transcripts_base()
    body, content_type = _proxy_get(f"{base}/v1/transcripts/{urllib.parse.quote(filename)}?format=text", accept="text/plain")
    return Response(content=body, media_type="text/plain; charset=utf-8")


@app.put("/api/config/ab")
def update_ab(body: dict) -> dict:
    cfg_path = ROOT / "configs" / "runtime.json"
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as exc:
        raise HTTPException(500, f"读取配置失败: {exc}")
    for key, value in body.items():
        if key not in AB_KEYS:
            raise HTTPException(400, f"不支持的 A/B 参数: {key}")
        if key == "use_float16" and not isinstance(value, bool):
            raise HTTPException(400, "use_float16 必须是布尔值")
        if key == "parsing_mode":
            if value not in {"raw", "jaw", "neck"}:
                raise HTTPException(400, "parsing_mode 只能是 raw / jaw / neck")
        elif key == "encode_preset":
            if value not in {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium"}:
                raise HTTPException(400, "encode_preset 只能是 ultrafast/superfast/veryfast/faster/fast/medium")
        elif key == "encode_codec":
            if value not in {"libx264", "h264_nvmpi", "h264_nvenc"}:
                raise HTTPException(400, "encode_codec 只能是 libx264/h264_nvmpi/h264_nvenc")
        elif key == "silence_close_rms" or key == "silence_open_rms":
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise HTTPException(400, f"{key} 必须是 0~1 的数字")
        elif key == "loop_temporal_smooth":
            if not isinstance(value, (int, float)) or not 0 <= value <= 0.8:
                raise HTTPException(400, "loop_temporal_smooth 必须是 0~0.8 的数字")
        elif key == "driving_smooth_observation_variance":
            if not isinstance(value, (int, float)) or value <= 0:
                raise HTTPException(400, f"{key} 必须是正数")
        elif key == "loop_fade":
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 60:
                raise HTTPException(400, "loop_fade 必须是 0~60 的整数")
        cfg[key] = value
    try:
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except Exception as exc:
        raise HTTPException(500, f"写入配置失败: {exc}")
    return {"ab": {key: cfg[key] for key in AB_KEYS if key in cfg}}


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
