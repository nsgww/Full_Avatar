from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Sequence, TypeVar


T = TypeVar("T")
R = TypeVar("R")


def cpu_workers(reserve: int = 2) -> int:
    env = os.environ.get("MEETING_AVATAR_CPU_WORKERS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    n = os.cpu_count() or 4
    return max(2, n - reserve)


def tts_workers() -> int:
    env = os.environ.get("MEETING_AVATAR_TTS_WORKERS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return min(4, cpu_workers())


def apply_cpu_runtime(opencv_threads: int = 1) -> int:
    workers = cpu_workers()
    os.environ.setdefault("OMP_NUM_THREADS", str(workers))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(workers))
    os.environ.setdefault("MKL_NUM_THREADS", str(workers))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(workers))
    import cv2

    cv2.setNumThreads(max(1, opencv_threads))
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    return workers


def runtime_env(base: dict | None = None) -> dict:
    env = dict(base or os.environ)
    workers = cpu_workers()
    env["MEETING_AVATAR_CPU_WORKERS"] = str(workers)
    env["MEETING_AVATAR_TTS_WORKERS"] = str(tts_workers())
    env["OMP_NUM_THREADS"] = str(workers)
    env["OPENBLAS_NUM_THREADS"] = str(workers)
    env["MKL_NUM_THREADS"] = str(workers)
    env["NUMEXPR_NUM_THREADS"] = str(workers)
    return env


def map_threads(fn: Callable[[T], R], items: Sequence[T], workers: int | None = None) -> List[R]:
    if not items:
        return []
    n = workers or cpu_workers()
    if n <= 1 or len(items) == 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(n, len(items))) as pool:
        return list(pool.map(fn, items))


def read_video_bgr(video_path: Path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return frames


def write_png_frames(frames, frame_dir: Path) -> List[str]:
    import cv2

    frame_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(frame_dir / f"{i:08d}.png") for i in range(len(frames))]

    def _write(pair):
        path, frame = pair
        if not cv2.imwrite(path, frame):
            raise RuntimeError(f"failed to write {path}")
        return path

    return map_threads(_write, list(zip(paths, frames)))


class FFmpegFrameWriter:
    def __init__(self, out_mp4: Path, width: int, height: int, fps: int, crf: int = 15, preset: str = "fast", codec: str = "libx264"):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.out_mp4 = out_mp4
        encode_args = ["-c:v", codec]
        if codec in ("libx264", "libx265"):
            encode_args += ["-preset", preset, "-crf", str(crf), "-threads", str(cpu_workers())]
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", "pipe:0",
                "-an",
                *encode_args,
                "-pix_fmt", "yuv420p",
                str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame) -> None:
        if self.proc.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        if not frame.flags["C_CONTIGUOUS"]:
            import numpy as np

            frame = np.ascontiguousarray(frame)
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        code = self.proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg encode failed: {self.out_mp4}")

    def __enter__(self) -> "FFmpegFrameWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            self.proc.kill()
            self.proc.wait()
            return
        self.close()


def encode_frames_bgr(frames, out_mp4: Path, fps: int, crf: int = 15, preset: str = "fast", codec: str = "libx264") -> None:
    if not frames:
        raise RuntimeError("no frames to encode")
    h, w = frames[0].shape[:2]
    with FFmpegFrameWriter(out_mp4, w, h, fps, crf=crf, preset=preset, codec=codec) as writer:
        for frame in frames:
            writer.write(frame)


def ffmpeg_threads_args() -> List[str]:
    return ["-threads", str(cpu_workers())]
