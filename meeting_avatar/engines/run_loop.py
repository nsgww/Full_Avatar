#!/usr/bin/env python
"""Build a stable looping motion-base clip."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from meeting_avatar.accel import apply_cpu_runtime, encode_frames_bgr, map_threads, read_video_bgr  # noqa: E402


def face_crop(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    y1, y2 = int(h * 0.12), int(h * 0.62)
    x1, x2 = int(w * 0.28), int(w * 0.72)
    return frame[y1:y2, x1:x2]


def descriptor(frame: np.ndarray) -> np.ndarray:
    face = cv2.resize(face_crop(frame), (64, 64), interpolation=cv2.INTER_AREA)
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
    full = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
    full_gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.concatenate([face_gray.ravel(), full_gray.ravel() * 0.6])


def frame_delta(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(descriptor(a) - descriptor(b))))


def crossfade_blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    alpha = 0.5 - 0.5 * np.cos(np.pi * t)
    blended = (1.0 - alpha) * a.astype(np.float32) + alpha * b.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def smooth_jump_cuts(frames: list, max_insert: int = 4) -> list:
    if len(frames) < 3:
        return frames
    descs = map_threads(descriptor, frames)
    deltas = np.array(
        [float(np.mean(np.abs(descs[i] - descs[i + 1]))) for i in range(len(frames) - 1)],
        dtype=np.float32,
    )
    median = float(np.median(deltas))
    threshold = max(float(np.percentile(deltas, 92)), 3.0 * median, median + 1.0)
    jobs = []
    steps_map = {}
    for i, delta in enumerate(deltas):
        if delta > threshold:
            steps = min(max_insert, max(2, int(round(delta / max(threshold, 1e-3)))))
            steps_map[i] = steps
            for s in range(1, steps + 1):
                jobs.append((i, s / float(steps + 1)))
    blended = map_threads(lambda job: crossfade_blend(frames[job[0]], frames[job[0] + 1], job[1]), jobs) if jobs else []
    blend_iter = iter(blended)
    out = [frames[0]]
    inserted = 0
    for i, delta in enumerate(deltas):
        if i in steps_map:
            for _ in range(steps_map[i]):
                out.append(next(blend_iter))
                inserted += 1
        out.append(frames[i + 1])
    print(f"SMOOTH jumps_threshold={threshold:.3f} inserted={inserted} frames={len(frames)}->{len(out)}")
    return out


def choose_loop_window(frames: list) -> tuple[int, int]:
    n = len(frames)
    min_len = max(25, n // 2)
    start_limit = min(18, max(1, n // 8))
    end_begin = max(min_len, n - max(24, n // 4))
    best = (0, n - 1)
    best_score = 1e18
    descs = map_threads(descriptor, frames)
    consec = np.array(
        [float(np.mean(np.abs(descs[i] - descs[i + 1]))) for i in range(max(0, n - 1))],
        dtype=np.float32,
    )
    median = float(np.median(consec)) if len(consec) else 0.0
    for start in range(start_limit):
        for end in range(max(end_begin, start + min_len), n):
            wrap = float(np.mean(np.abs(descs[end] - descs[start])))
            interior_vals = consec[start:end]
            interior = float(np.mean(interior_vals)) if len(interior_vals) else 0.0
            peak = float(np.max(interior_vals)) if len(interior_vals) else 0.0
            top3 = float(np.mean(np.sort(interior_vals)[-3:])) if len(interior_vals) >= 3 else peak
            edge = 0.0
            if start < len(consec):
                edge += consec[start]
            if end - 1 < len(consec) and end > 0:
                edge += consec[end - 1]
            # Penalize internal cut peaks heavily so the chosen loop stays continuous.
            score = (
                wrap
                + 0.35 * interior
                + 0.20 * edge
                + 1.2 * max(0.0, peak - 2.0 * median)
                + 0.6 * max(0.0, top3 - 2.0 * median)
                - 0.004 * (end - start)
            )
            if score < best_score:
                best_score = score
                best = (start, end)
    return best


def crossfade_loop(frames: list, fade: int) -> list:
    n = len(frames)
    if fade < 2 or n < 4:
        return frames
    fade = min(fade, n // 4)
    out = []
    for i in range(n - fade):
        if i < fade:
            # Cosine ease keeps the seam closer to natural motion speed.
            alpha = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / float(fade + 1))
            blended = (
                (1.0 - alpha) * frames[n - fade + i].astype(np.float32)
                + alpha * frames[i].astype(np.float32)
            )
            out.append(np.clip(blended, 0, 255).astype(np.uint8))
        else:
            out.append(frames[i])
    return out


def temporal_smooth(frames: list, strength: float) -> list:
    if strength <= 0 or len(frames) < 3:
        return frames
    alpha = min(0.8, float(strength))
    n = len(frames)
    out = []
    for i, frame in enumerate(frames):
        prev_frame, next_frame = frames[(i - 1) % n], frames[(i + 1) % n]
        avg = 0.5 * prev_frame.astype(np.float32) + 0.5 * next_frame.astype(np.float32)
        blended = (1.0 - alpha) * frame.astype(np.float32) + alpha * avg
        out.append(np.clip(blended, 0, 255).astype(np.uint8))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--fade", type=int, default=0)
    parser.add_argument("--temporal-smooth", type=float, default=0.0)
    parser.add_argument("--encode-preset", default="fast")
    parser.add_argument("--encode-codec", default="libx264")
    args = parser.parse_args()

    workers = apply_cpu_runtime(opencv_threads=1)
    print(f"LOOP cpu_workers={workers}")
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    frames = read_video_bgr(Path(args.video))
    if len(frames) < 8:
        raise RuntimeError(f"not enough frames in {args.video}")
    # motion_base.mp4 is already built as a closed loop in motion-coefficient space.
    # Keep its exact frames in order so no pixel crossfade can reintroduce a seam.
    start, end = 0, len(frames) - 1
    looped = frames
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    encode_frames_bgr(looped, out, args.fps, crf=15, preset=args.encode_preset, codec=args.encode_codec)
    wrap = frame_delta(looped[-1], looped[0])
    print(
        f"LOOP frames_in={len(frames)} window={start}:{end} "
        f"frames_out={len(looped)} wrap={wrap:.3f} temporal_smooth={args.temporal_smooth} -> {out}"
    )


if __name__ == "__main__":
    main()
