from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

from meeting_avatar.accel import ffmpeg_threads_args, runtime_env
from meeting_avatar.media import probe_duration, probe_stream_info
from meeting_avatar.minutes import clean_minutes, split_minutes
from meeting_avatar.retry import retry_call
from meeting_avatar.runtime import ROOT, avatar_dir, load_runtime


ProgressFn = Optional[Callable[[str, int, str], None]]


def report(progress: ProgressFn, stage: str, percent: int, message: str) -> None:
    if progress:
        progress(stage, percent, message)
    print(f"[{percent:3d}%] {stage}: {message}")


def run_cmd(cmd, cwd=None, extra_env=None) -> None:
    env = runtime_env(os.environ.copy())
    env["MEETING_AVATAR_ROOT"] = str(ROOT)
    if extra_env:
        env.update(extra_env)
    print("+", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True, cwd=cwd or str(ROOT), env=env)


def run_cmd_retry(cmd, *, times: int, label: str) -> None:
    retry_call(lambda: run_cmd(cmd), times=times, delay=1.5, label=label)


def trim_driving(src: Path, dst: Path, max_seconds: float, fps: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".trim.tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        *ffmpeg_threads_args(),
        "-i", str(src),
        "-t", str(max_seconds),
        "-an",
        # Always normalize to constant frame rate. VFR inputs played with -vsync 0
        # retain irregular PTS gaps that downstream readers resample into repeated frames.
        "-vf", f"fps={fps}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "15",
        "-pix_fmt", "yuv420p",
        str(tmp),
    ]
    run_cmd(cmd)
    tmp.replace(dst)


def normalize_portrait(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_resolved = src.resolve()
    dst_resolved = dst.resolve()
    suffix = src.suffix.lower()
    if src_resolved == dst_resolved and suffix in {".jpg", ".jpeg"}:
        return
    if suffix in {".jpg", ".jpeg"}:
        shutil.copy2(src, dst)
        return
    tmp = dst.with_name(dst.stem + ".norm.tmp.jpg")
    run_cmd([
        "ffmpeg", "-y", "-v", "error",
        *ffmpeg_threads_args(),
        "-i", str(src),
        "-frames:v", "1",
        str(tmp),
    ])
    tmp.replace(dst)


def build_loop(avatar_id: str, progress: ProgressFn = None) -> Path:
    cfg = load_runtime()
    work = avatar_dir(avatar_id)
    motion_dst = work / "motion_base.mp4"
    loop_dst = work / "motion_loop.mp4"
    loop_work = work / "work_loop"
    if loop_work.exists():
        shutil.rmtree(loop_work)
    loop_work.mkdir(parents=True, exist_ok=True)
    report(progress, "loop", 78, "正在构建无缝动作循环")
    run_cmd_retry(
        [
            cfg["python_motion"],
            str(ROOT / "meeting_avatar" / "engines" / "run_loop.py"),
            "--video", str(motion_dst),
            "--output", str(loop_dst),
            "--work-dir", str(loop_work),
            "--fps", str(cfg["fps"]),
            "--fade", str(cfg.get("loop_fade", 0)),
            "--temporal-smooth", str(cfg.get("loop_temporal_smooth", 0.0)),
            "--encode-preset", str(cfg.get("encode_preset", "fast")),
            "--encode-codec", str(cfg.get("encode_codec", "libx264")),
        ],
        times=int(cfg.get("retries", 3)),
        label="build-loop",
    )
    return loop_dst


def prepare_avatar(
    avatar_id: str,
    portrait: Path,
    driving: Path,
    progress: ProgressFn = None,
) -> Path:
    cfg = load_runtime()
    work = avatar_dir(avatar_id)
    portrait_dst = work / "portrait.jpg"
    driving_dst = work / "driving.mp4"
    motion_dst = work / "motion_base.mp4"

    report(progress, "prepare", 6, "正在整理照片和驱动视频")
    normalize_portrait(portrait, portrait_dst)
    trim_driving(driving, driving_dst, cfg["max_driving_seconds"], cfg["fps"])

    motion_work = work / "work_motion"
    if motion_work.exists():
        shutil.rmtree(motion_work)
    motion_work.mkdir(parents=True, exist_ok=True)

    report(progress, "motion", 18, "正在迁移头部动作并闭合嘴部")
    run_cmd_retry(
        [
            cfg["python_motion"],
            str(ROOT / "meeting_avatar" / "engines" / "run_motion.py"),
            "--portrait", str(portrait_dst),
            "--driving", str(driving_dst),
            "--output", str(motion_dst),
            "--work-dir", str(motion_work),
            "--fps", str(cfg["fps"]),
            "--loop-fade", str(max(12, int(cfg.get("loop_fade", 10)))),
            "--use-half-precision", str(cfg.get("use_half_precision", True)).lower(),
            "--driving-multiplier", str(cfg.get("driving_multiplier", 1.0)),
            "--driving-smooth-observation-variance",
            str(cfg.get("driving_smooth_observation_variance", 3e-7)),
        ],
        times=int(cfg.get("retries", 3)),
        label="prepare-motion",
    )
    loop_dst = build_loop(avatar_id, progress=progress)
    cache_dir = work / "cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    meta = {
        "avatar_id": avatar_id,
        "portrait": str(portrait_dst),
        "driving": str(driving_dst),
        "motion_base": str(motion_dst),
        "motion_loop": str(loop_dst),
        "fps": cfg["fps"],
    }
    (work / "avatar.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    report(progress, "ready", 100, "形象已准备完成")
    print(f"avatar ready: {loop_dst}")
    return loop_dst


def speak(
    avatar_id: str,
    text: str,
    text_file: str,
    audio: str,
    out_mp4: Path,
    work_dir: Optional[Path] = None,
    progress: ProgressFn = None,
) -> Path:
    cfg = load_runtime()
    work = avatar_dir(avatar_id)
    loop_dst = work / "motion_loop.mp4"
    motion_dst = work / "motion_base.mp4"
    if not loop_dst.exists():
        if not motion_dst.exists():
            raise RuntimeError(f"形象 {avatar_id} 尚未准备完成")
        loop_dst = build_loop(avatar_id, progress=progress)

    job = work_dir or (ROOT / "outputs" / avatar_id)
    job.mkdir(parents=True, exist_ok=True)
    wav_path = job / "tts.wav"
    retries = int(cfg.get("retries", 3))

    cleaned = ""
    if not audio:
        raw = text
        if text_file:
            raw = Path(text_file).read_text(encoding="utf-8")
        report(progress, "minutes", 8, "正在清洗并分段会议纪要")
        cleaned = clean_minutes(raw)
        segments = split_minutes(cleaned, max_chars=int(cfg.get("tts_max_chars", 48)))
        (job / "minutes.cleaned.txt").write_text(cleaned + "\n", encoding="utf-8")
        (job / "minutes.segments.json").write_text(
            json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    report(progress, "tts", 18, "正在合成播报语音")
    tts_cmd = [
        cfg["python_tts"],
        str(ROOT / "meeting_avatar" / "engines" / "run_tts.py"),
        "--voice", cfg["tts_voice"],
        "--out-wav", str(wav_path),
        "--max-chars", str(cfg.get("tts_max_chars", 48)),
        "--gap-ms", str(cfg.get("tts_gap_ms", 280)),
        "--retries", str(retries),
        "--segments-json", str(job / "minutes.segments.json"),
    ]
    if audio:
        tts_cmd += ["--audio", audio]
    else:
        tts_cmd += ["--text", cleaned]
    run_cmd_retry(tts_cmd, times=retries, label="tts")

    lip_work = job / "work_lipsync"
    if lip_work.exists():
        shutil.rmtree(lip_work)
    lip_work.mkdir(parents=True, exist_ok=True)

    def _lipsync(batch_size: int) -> None:
        lip_cmd = [
            cfg["python_lipsync"],
            str(ROOT / "meeting_avatar" / "engines" / "run_lipsync.py"),
            "--video", str(loop_dst),
            "--audio", str(wav_path),
            "--output", str(out_mp4),
            "--work-dir", str(lip_work),
            "--cache-dir", str(work / "cache"),
            "--fps", str(cfg["fps"]),
            "--batch-size", str(batch_size),
            "--extra-margin", str(cfg["extra_margin"]),
            "--parsing-mode", cfg["parsing_mode"],
            "--loop-mode", str(cfg.get("loop_mode", "pingpong")),
            "--silence-close-rms", str(cfg.get("silence_close_rms", 0.008)),
            "--silence-open-rms", str(cfg.get("silence_open_rms", 0.018)),
            "--silence-min-frames", str(cfg.get("silence_min_frames", 1)),
            "--silence-fade-frames", str(cfg.get("silence_fade_frames", 1)),
            "--encode-preset", str(cfg.get("encode_preset", "fast")),
            "--encode-codec", str(cfg.get("encode_codec", "libx264")),
        ]
        if cfg.get("use_float16"):
            lip_cmd.append("--use-float16")
        run_cmd(lip_cmd)

    report(progress, "lipsync", 42, "正在按语音校正嘴型")
    batch_size = int(cfg.get("batch_size", 8))
    try:
        retry_call(lambda: _lipsync(batch_size), times=retries, delay=2.0, label="lipsync")
    except Exception as exc:
        fallback = 4 if batch_size > 4 else 1
        print(f"[retry] lipsync fallback to batch_size={fallback} after: {exc}")
        report(progress, "lipsync", 48, f"口型校正改为批次 {fallback} 重试")
        try:
            _lipsync(fallback)
        except Exception as fallback_exc:
            if fallback == 1:
                raise
            print(f"[retry] lipsync fallback to batch_size=1 after: {fallback_exc}")
            report(progress, "lipsync", 50, "口型校正改为单帧批次重试")
            _lipsync(1)

    report(progress, "mux", 94, "正在检查音画对齐")
    info = probe_stream_info(out_mp4)
    video_dur = probe_duration(out_mp4)
    audio_dur = probe_duration(wav_path)
    streams = {s.get("codec_type") for s in info.get("streams", [])}
    if "video" not in streams or "audio" not in streams:
        raise RuntimeError(f"output missing streams: {streams}")
    if abs(video_dur - audio_dur) > 0.12:
        raise RuntimeError(f"av mismatch video={video_dur:.3f}s audio={audio_dur:.3f}s")
    report(progress, "done", 100, f"播报成片已生成，时长 {video_dur:.2f}s")
    print(f"broadcast ready: {out_mp4} duration={video_dur:.3f}s")
    return out_mp4


def list_avatars() -> list[dict]:
    root = ROOT / "assets" / "avatars"
    items = []
    if not root.exists():
        return items
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        meta_path = path / "avatar.json"
        loop_path = path / "motion_loop.mp4"
        portrait_path = path / "portrait.jpg"
        ready = loop_path.exists() and portrait_path.exists()
        meta = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        items.append({
            "avatar_id": path.name,
            "ready": ready,
            "portrait": str(portrait_path) if portrait_path.exists() else "",
            "motion_loop": str(loop_path) if loop_path.exists() else "",
            "fps": meta.get("fps", 25),
        })
    return items
