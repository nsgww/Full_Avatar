from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Iterable, List

from meeting_avatar.accel import cpu_workers


def _ffmpeg_threads() -> List[str]:
    return ["-threads", str(cpu_workers())]


def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def _first_float(text: str) -> float:
    for line in text.splitlines():
        line = line.strip()
        try:
            return float(line)
        except ValueError:
            continue
    raise RuntimeError(f"no numeric ffprobe value in: {text!r}")


def probe_fps(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,r_frame_rate",
            "-of", "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    raw = proc.stdout
    start = raw.find("{")
    if start < 0:
        raise RuntimeError(f"ffprobe fps missing for {path}")
    info = json.loads(raw[start:])
    stream = (info.get("streams") or [{}])[0]

    def _parse_rate(text: str) -> float:
        text = (text or "").strip()
        if not text or text == "0/0":
            return 0.0
        if "/" in text:
            num, den = text.split("/", 1)
            den_v = float(den)
            return float(num) / den_v if den_v else 0.0
        return float(text)

    fps = _parse_rate(stream.get("avg_frame_rate", "")) or _parse_rate(stream.get("r_frame_rate", ""))
    if fps <= 0:
        raise RuntimeError(f"invalid fps for {path}")
    return fps


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return _first_float(proc.stdout + "\n" + proc.stderr)


def probe_stream_info(path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    raw = proc.stdout
    start = raw.find("{")
    if start < 0:
        raise RuntimeError(f"ffprobe json missing for {path}")
    return json.loads(raw[start:])


def to_wav16k(src: Path, wav_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error",
        *_ffmpeg_threads(),
        "-i", str(src),
        "-ac", "1", "-ar", "16000",
        str(wav_path),
    ])


def write_silence(wav_path: Path, duration_ms: int, sample_rate: int = 16000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    seconds = max(duration_ms, 0) / 1000.0
    _run([
        "ffmpeg", "-y", "-v", "error",
        *_ffmpeg_threads(),
        "-f", "lavfi",
        "-i", f"anullsrc=r={sample_rate}:cl=mono",
        "-t", f"{seconds:.3f}",
        str(wav_path),
    ])


def concat_wavs(parts: Iterable[Path], out_wav: Path) -> None:
    parts = [Path(p) for p in parts]
    if not parts:
        raise ValueError("no wav parts to concat")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if len(parts) == 1:
        to_wav16k(parts[0], out_wav)
        return
    lst = out_wav.with_suffix(".concat.txt")
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    _run([
        "ffmpeg", "-y", "-v", "error",
        *_ffmpeg_threads(),
        "-f", "concat", "-safe", "0",
        "-i", str(lst),
        "-ac", "1", "-ar", "16000",
        str(out_wav),
    ])
    lst.unlink(missing_ok=True)


def mux_aligned(video_path: Path, audio_path: Path, out_mp4: Path, fps: int, n_frames: int) -> None:
    duration = n_frames / float(fps)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error",
        *_ffmpeg_threads(),
        "-i", str(video_path),
        "-i", str(audio_path),
        "-filter_complex", f"[1:a]apad=whole_dur={duration:.4f},atrim=0:{duration:.4f}[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-t", f"{duration:.4f}",
        str(out_mp4),
    ])
