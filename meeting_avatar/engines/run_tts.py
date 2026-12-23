#!/usr/bin/env python
"""Text-to-speech for meeting minutes. Runs in the TTS conda env."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from meeting_avatar.accel import apply_cpu_runtime, tts_workers  # noqa: E402
from meeting_avatar.media import concat_wavs, to_wav16k, write_silence  # noqa: E402
from meeting_avatar.minutes import split_minutes  # noqa: E402
from meeting_avatar.retry import retry_call  # noqa: E402


async def synthesize(text: str, voice: str, mp3_path: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(mp3_path))


def synth_one(text: str, voice: str, mp3_path: Path, retries: int) -> None:
    def _once():
        if mp3_path.exists():
            mp3_path.unlink()
        asyncio.run(synthesize(text, voice, mp3_path))
        if not mp3_path.exists() or mp3_path.stat().st_size == 0:
            raise RuntimeError("TTS produced empty audio")

    retry_call(_once, times=retries, delay=1.2, label=f"TTS:{text[:16]}")


def synth_segment(i: int, seg: str, voice: str, work: Path, retries: int) -> tuple[int, Path]:
    mp3_path = work / f"{i:03d}.mp3"
    wav_path = work / f"{i:03d}.wav"
    print(f"[tts {i+1}] {seg}")
    synth_one(seg, voice, mp3_path, retries)
    to_wav16k(mp3_path, wav_path)
    return i, wav_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="")
    parser.add_argument("--text-file", default="")
    parser.add_argument("--audio", default="", help="Optional existing wav/mp3; skip TTS if set")
    parser.add_argument("--voice", default="zh-CN-YunyangNeural")
    parser.add_argument("--out-wav", required=True)
    parser.add_argument("--max-chars", type=int, default=48)
    parser.add_argument("--gap-ms", type=int, default=280)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--segments-json", default="")
    args = parser.parse_args()

    apply_cpu_runtime()
    out_wav = Path(args.out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    work = out_wav.parent / "tts_parts"
    work.mkdir(parents=True, exist_ok=True)

    if args.audio:
        to_wav16k(Path(args.audio), out_wav)
        print(f"WAV ready: {out_wav}")
        return

    text = args.text.strip()
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("empty minutes text")

    segments = split_minutes(text, max_chars=args.max_chars)
    if not segments:
        raise SystemExit("no speakable minutes segments")
    if args.segments_json:
        Path(args.segments_json).write_text(
            json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    workers = tts_workers()
    print(f"TTS segments: {len(segments)} workers={workers}")

    wav_map: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(segments))) as pool:
        futures = [
            pool.submit(synth_segment, i, seg, args.voice, work, args.retries)
            for i, seg in enumerate(segments)
        ]
        for fut in as_completed(futures):
            i, wav_path = fut.result()
            wav_map[i] = wav_path

    wav_parts = []
    for i in range(len(segments)):
        wav_parts.append(wav_map[i])
        if i != len(segments) - 1 and args.gap_ms > 0:
            gap = work / f"{i:03d}_gap.wav"
            write_silence(gap, args.gap_ms)
            wav_parts.append(gap)

    concat_wavs(wav_parts, out_wav)
    print(f"WAV ready: {out_wav}")


if __name__ == "__main__":
    main()
