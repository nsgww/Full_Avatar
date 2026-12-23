from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Optional

from meeting_avatar.pipeline import prepare_avatar, speak
from meeting_avatar.runtime import ROOT


JOB_DIR = ROOT / "outputs" / "jobs"


def _now() -> float:
    return time.time()


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._queue: list[str] = []
        self._worker = threading.Thread(target=self._loop, name="meeting-avatar-jobs", daemon=True)
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        self._load_existing()
        self._worker.start()

    def _job_path(self, job_id: str) -> Path:
        return JOB_DIR / job_id / "job.json"

    def _load_existing(self) -> None:
        if not JOB_DIR.exists():
            return
        for path in JOB_DIR.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if job.get("status") in {"queued", "running"}:
                job["status"] = "failed"
                job["stage"] = "interrupted"
                job["message"] = "服务重启后任务已中断，请重新提交"
                job["error"] = job["message"]
                job["updated_at"] = _now()
                self._write(job)
            self._jobs[job["id"]] = job

    def _write(self, job: dict[str, Any]) -> None:
        path = self._job_path(job["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            job = self._jobs[job_id]
            job.update(fields)
            job["updated_at"] = _now()
            self._write(job)
            return dict(job)

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda item: item.get("created_at", 0), reverse=True)
            return [dict(item) for item in jobs[:limit]]

    def _enqueue(self, job: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._jobs[job["id"]] = job
            self._queue.append(job["id"])
            self._write(job)
            return dict(job)

    def submit_prepare(self, avatar_id: str, portrait: Path, driving: Path) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        work = JOB_DIR / job_id
        work.mkdir(parents=True, exist_ok=True)
        job = {
            "id": job_id,
            "type": "prepare",
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "message": "形象准备任务已排队",
            "avatar_id": avatar_id,
            "portrait": str(portrait),
            "driving": str(driving),
            "output": "",
            "error": "",
            "created_at": _now(),
            "updated_at": _now(),
        }
        return self._enqueue(job)

    def submit_speak(self, avatar_id: str, text: str, audio: str = "") -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        work = JOB_DIR / job_id
        work.mkdir(parents=True, exist_ok=True)
        out_mp4 = work / "broadcast.mp4"
        job = {
            "id": job_id,
            "type": "speak",
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "message": "播报任务已排队",
            "avatar_id": avatar_id,
            "text": text,
            "audio": audio,
            "output": str(out_mp4),
            "error": "",
            "created_at": _now(),
            "updated_at": _now(),
        }
        return self._enqueue(job)

    def _loop(self) -> None:
        while True:
            job_id = None
            with self._lock:
                if self._queue:
                    job_id = self._queue.pop(0)
            if not job_id:
                time.sleep(0.2)
                continue
            self._run_job(job_id)

    def _run_job(self, job_id: str) -> None:
        job = self.get(job_id)
        if not job:
            return
        self._update(job_id, status="running", stage="start", progress=2, message="任务开始执行")

        def progress(stage: str, percent: int, message: str) -> None:
            self._update(job_id, stage=stage, progress=percent, message=message)

        try:
            if job["type"] == "prepare":
                prepare_avatar(job["avatar_id"], Path(job["portrait"]), Path(job["driving"]), progress=progress)
                self._update(
                    job_id,
                    status="succeeded",
                    stage="ready",
                    progress=100,
                    message="形象已准备完成",
                    output=str(ROOT / "assets" / "avatars" / job["avatar_id"] / "motion_loop.mp4"),
                )
            elif job["type"] == "speak":
                out_mp4 = Path(job["output"])
                speak(
                    job["avatar_id"],
                    job.get("text", ""),
                    "",
                    job.get("audio", ""),
                    out_mp4,
                    work_dir=JOB_DIR / job_id,
                    progress=progress,
                )
                self._update(
                    job_id,
                    status="succeeded",
                    stage="done",
                    progress=100,
                    message="播报成片已生成",
                    output=str(out_mp4),
                )
            else:
                raise RuntimeError(f"unknown job type {job['type']}")
        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                stage="failed",
                message="任务失败",
                error=str(exc),
            )
            traceback.print_exc()


manager = JobManager()
