from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return ROOT


def load_runtime() -> dict:
    cfg_path = ROOT / "configs" / "runtime.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["root"] = str(ROOT)
    workers = int(cfg.get("cpu_workers") or 0)
    if workers > 0:
        os.environ["MEETING_AVATAR_CPU_WORKERS"] = str(workers)
    tts_workers = int(cfg.get("tts_workers") or 0)
    if tts_workers > 0:
        os.environ["MEETING_AVATAR_TTS_WORKERS"] = str(tts_workers)
    return cfg


def avatar_dir(avatar_id: str) -> Path:
    path = ROOT / "assets" / "avatars" / avatar_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_env() -> None:
    os.environ["MEETING_AVATAR_ROOT"] = str(ROOT)
