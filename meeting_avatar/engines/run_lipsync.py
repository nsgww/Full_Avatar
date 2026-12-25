#!/usr/bin/env python
"""Audio-driven lip correction on a looping motion-base video."""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import os
import pickle
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import WhisperModel


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from meeting_avatar.accel import (  # noqa: E402
    FFmpegFrameWriter,
    apply_cpu_runtime,
    cpu_workers,
    read_video_bgr,
    write_png_frames,
)
from meeting_avatar.media import mux_aligned, probe_duration  # noqa: E402


def frame_rms(wav_path: Path, fps: int, n_frames: int) -> np.ndarray:
    import librosa

    audio, sr = librosa.load(str(wav_path), sr=16000)
    hop = sr / float(fps)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        start = int(round(i * hop))
        end = int(round((i + 1) * hop))
        seg = audio[start:end]
        rms[i] = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    return rms


def speech_mix_weights(
    rms: np.ndarray,
    close_thr: float,
    open_thr: float,
    min_silence: int,
    fade_frames: int,
    min_speech: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(rms)
    silent = np.zeros(n, dtype=bool)
    speaking = bool(n and rms[0] > open_thr)
    for i, value in enumerate(rms):
        if speaking:
            if value < close_thr:
                speaking = False
        elif value > open_thr:
            speaking = True
        silent[i] = not speaking

    min_silence = max(1, int(min_silence))
    min_speech = max(1, int(min_speech))
    i = 0
    while i < n:
        if silent[i]:
            i += 1
            continue
        j = i
        while j < n and not silent[j]:
            j += 1
        if (j - i) < min_speech:
            silent[i:j] = True
        i = j

    i = 0
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        if (j - i) < min_silence:
            silent[i:j] = False
        i = j

    target = (~silent).astype(np.float32)
    fade_frames = max(1, int(fade_frames))
    step = 1.0 / float(fade_frames)
    weights = np.zeros(n, dtype=np.float32)
    if n:
        weights[0] = target[0]
    for i in range(1, n):
        if weights[i - 1] < target[i]:
            weights[i] = min(float(target[i]), float(weights[i - 1]) + step)
        elif weights[i - 1] > target[i]:
            weights[i] = max(float(target[i]), float(weights[i - 1]) - step)
        else:
            weights[i] = weights[i - 1]
    return weights, silent


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def extract_frames(video_path: Path, frame_dir: Path) -> list[str]:
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y", "-v", "error",
        "-threads", str(cpu_workers()),
        "-i", str(video_path),
        "-start_number", "0",
        str(frame_dir / "%08d.png"),
    ])
    frames = sorted(glob.glob(str(frame_dir / "*.png")))
    if not frames:
        raise RuntimeError(f"no frames extracted from {video_path}")
    return frames


def video_fingerprint(video_path: Path) -> str:
    stat = video_path.stat()
    raw = f"{video_path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def is_valid_bbox(bbox) -> bool:
    if bbox is None:
        return False
    x1, y1, x2, y2 = bbox
    return (x2 - x1) > 4 and (y2 - y1) > 4 and x1 >= 0 and y1 >= 0


def fill_and_smooth_coords(coords, window: int = 5):
    filled = []
    last = None
    for bbox in coords:
        if is_valid_bbox(bbox):
            last = tuple(int(v) for v in bbox)
            filled.append(last)
        else:
            filled.append(last)
    if all(v is None for v in filled):
        raise RuntimeError("no usable face boxes")
    first = next(v for v in filled if v is not None)
    filled = [first if v is None else v for v in filled]

    arr = np.array(filled, dtype=np.float32)
    radius = max(1, window // 2)
    smooth = []
    for i in range(len(arr)):
        sl = arr[max(0, i - radius) : min(len(arr), i + radius + 1)]
        mean = sl.mean(axis=0)
        smooth.append(tuple(int(round(v)) for v in mean))
    return smooth


def preprocess_crop_batch(vae, crops: list, half_mask: bool) -> torch.Tensor:
    window = []
    for img in crops:
        window.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    x = np.asarray(window, dtype=np.float32) / 255.0
    x = np.transpose(x, (0, 3, 1, 2))
    tensor = torch.from_numpy(x)
    if half_mask:
        tensor = tensor * (vae._mask_tensor > 0.5)
    mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.to(vae.vae.device)


def encode_latent_batch(vae, crops: list, batch_size: int) -> list:
    latents = []
    for i in range(0, len(crops), batch_size):
        chunk = crops[i : i + batch_size]
        masked = preprocess_crop_batch(vae, chunk, half_mask=True)
        full = preprocess_crop_batch(vae, chunk, half_mask=False)
        masked_latents = vae.encode_latents(masked)
        ref_latents = vae.encode_latents(full)
        packed = torch.cat([masked_latents, ref_latents], dim=1)
        for j in range(packed.shape[0]):
            latents.append(packed[j : j + 1])
    return latents


def prepare_blend_material(frame_bgr, bbox, fp, parsing_mode: str, get_crop_box):
    body = Image.fromarray(frame_bgr[:, :, ::-1])
    x, y, x1, y1 = bbox
    crop_box, _ = get_crop_box(bbox, 1.5)
    x_s, y_s, _, _ = crop_box
    face_large = body.crop(crop_box)
    ori_shape = face_large.size
    mask_image = fp(face_large, mode=parsing_mode)
    if mask_image is None:
        raise RuntimeError("face parsing failed")
    mask_image = mask_image.resize(face_large.size)
    mask_small = mask_image.crop((x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    mask_image = Image.new("L", ori_shape, 0)
    mask_image.paste(mask_small, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    width, height = mask_image.size
    top_boundary = int(height * 0.5)
    modified_mask_image = Image.new("L", ori_shape, 0)
    modified_mask_image.paste(mask_image.crop((0, top_boundary, width, height)), (0, top_boundary))
    blur_kernel_size = int(0.05 * ori_shape[0] // 2 * 2) + 1
    mask_array = cv2.GaussianBlur(np.array(modified_mask_image), (blur_kernel_size, blur_kernel_size), 0)
    return mask_array, crop_box


def blend_with_material(ori_frame, res_frame, bbox, material, get_image_blending):
    mask_array, crop_box = material
    x1, y1, x2, y2 = bbox
    face = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
    return get_image_blending(ori_frame, face, [x1, y1, x2, y2], mask_array, crop_box)


def load_or_build_coords(video_path: Path, cache_dir: Path, work_dir: Path, fingerprint: str):
    coord_cache = cache_dir / "coords.pkl"
    src_dir = work_dir / "src_frames"
    frame_list = read_video_bgr(video_path)
    coord_list = None
    if coord_cache.exists():
        with coord_cache.open("rb") as f:
            cached = pickle.load(f)
        if cached.get("fingerprint") == fingerprint and len(cached.get("coords", [])) == len(frame_list):
            coord_list = cached["coords"]
            print(f"reuse cached coords: {coord_cache}")
    if coord_list is None:
        frame_paths = write_png_frames(frame_list, src_dir)
        from musetalk.utils.preprocessing import get_landmark_and_bbox

        coord_list, frame_list = get_landmark_and_bbox(frame_paths, 0)
        coord_list = fill_and_smooth_coords(coord_list, window=5)
        with coord_cache.open("wb") as f:
            pickle.dump({"fingerprint": fingerprint, "coords": coord_list}, f)
    else:
        coord_list = fill_and_smooth_coords(coord_list, window=5)
    return coord_list, frame_list


def load_mask_cache(cache_path: Path, fingerprint: str, key: str, n_frames: int):
    if not cache_path.exists():
        return None
    with cache_path.open("rb") as f:
        cached = pickle.load(f)
    if (
        cached.get("fingerprint") == fingerprint
        and cached.get("key") == key
        and len(cached.get("materials", [])) == n_frames
    ):
        print(f"reuse cached blend masks: {cache_path}")
        return cached["materials"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--use-float16", action="store_true")
    parser.add_argument("--extra-margin", type=int, default=10)
    parser.add_argument("--parsing-mode", default="jaw")
    parser.add_argument("--loop-mode", default="pingpong", choices=["forward", "pingpong"])
    parser.add_argument("--silence-close-rms", type=float, default=0.02)
    parser.add_argument("--silence-open-rms", type=float, default=0.04)
    parser.add_argument("--silence-min-frames", type=int, default=3)
    parser.add_argument("--silence-fade-frames", type=int, default=3)
    args = parser.parse_args()

    workers = apply_cpu_runtime(opencv_threads=1)
    t_all = time.time()
    print(f"LIPSYNC cpu_workers={workers} batch_size={args.batch_size}")

    root = Path(os.environ["MEETING_AVATAR_ROOT"])
    vendor = root / "vendor" / "lipsync"
    sys.path.insert(0, str(vendor))

    from musetalk.models.unet import UNet
    from musetalk.models.vae import VAE
    from musetalk.utils.audio_processor import AudioProcessor
    from musetalk.utils.blending import get_crop_box, get_image_blending
    from musetalk.utils.face_parsing import FaceParsing

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    video_path = Path(args.video)
    cache_dir = Path(args.cache_dir) if args.cache_dir else work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = video_fingerprint(video_path)

    t0 = time.time()
    coord_list, frame_list = load_or_build_coords(video_path, cache_dir, work_dir, fingerprint)
    print(f"TIME decode_coords={time.time() - t0:.2f}s frames={len(frame_list)}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weight_root = root / "weights" / "musetalk"
    vae = VAE(model_path=str(weight_root / "sd-vae"))
    unet = UNet(
        unet_config=str(weight_root / "musetalkV15" / "musetalk.json"),
        model_path=str(weight_root / "musetalkV15" / "unet.pth"),
        device=device,
    )
    timesteps = torch.tensor([0], device=device)

    if args.use_float16:
        vae.vae = vae.vae.half()
        unet.model = unet.model.half()
    vae.vae = vae.vae.to(device)
    unet.model = unet.model.to(device)
    weight_dtype = unet.model.dtype

    whisper_dir = str(weight_root / "whisper")
    audio_processor = AudioProcessor(feature_extractor_path=whisper_dir)
    whisper = WhisperModel.from_pretrained(whisper_dir)
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    fp = FaceParsing()

    t0 = time.time()
    whisper_input_features, librosa_length = audio_processor.get_audio_feature(args.audio)
    whisper_chunks = audio_processor.get_whisper_chunk(
        whisper_input_features,
        device,
        weight_dtype,
        whisper,
        librosa_length,
        fps=args.fps,
        audio_padding_length_left=2,
        audio_padding_length_right=2,
    )

    audio_dur = probe_duration(Path(args.audio))
    target_frames = max(1, int(round(audio_dur * args.fps)))
    if whisper_chunks.shape[0] > target_frames:
        whisper_chunks = whisper_chunks[:target_frames]
    elif whisper_chunks.shape[0] < target_frames:
        pad = whisper_chunks[-1:].repeat(target_frames - whisper_chunks.shape[0], 1, 1)
        whisper_chunks = torch.cat([whisper_chunks, pad], dim=0)
    print(f"align frames={target_frames} audio={audio_dur:.3f}s fps={args.fps}")
    print(f"TIME whisper={time.time() - t0:.2f}s")

    kept_coords = []
    kept_frames = []
    crops = []
    for bbox, frame in zip(coord_list, frame_list):
        x1, y1, x2, y2 = bbox
        margin = args.extra_margin
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(frame.shape[1], x2 + margin)
        y2 = min(frame.shape[0], y2 + margin)
        crop_frame = frame[y1:y2, x1:x2]
        if crop_frame.size == 0:
            continue
        crop_frame = cv2.resize(crop_frame, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        crops.append(crop_frame)
        kept_coords.append((x1, y1, x2, y2))
        kept_frames.append(frame)

    if not crops:
        raise RuntimeError("no usable face frames in motion loop video")

    latent_key = f"v3|{args.extra_margin}|{hashlib.md5(repr(kept_coords).encode('utf-8')).hexdigest()}|{int(args.use_float16)}"
    print(f"LIPSYNC_CACHE_VERSION v3 kept_frames={len(kept_frames)}")
    latent_cache = cache_dir / "latents.pt"
    input_latent_list = None
    if latent_cache.exists():
        cached_latents = torch.load(latent_cache, map_location="cpu")
        if (
            cached_latents.get("fingerprint") == fingerprint
            and cached_latents.get("key") == latent_key
            and len(cached_latents.get("latents", [])) == len(crops)
        ):
            input_latent_list = [lat.to(device=device, dtype=weight_dtype) for lat in cached_latents["latents"]]
            print(f"reuse cached latents: {latent_cache}")
    if input_latent_list is None:
        t0 = time.time()
        input_latent_list = encode_latent_batch(vae, crops, batch_size=max(1, args.batch_size))
        if device.type == "cuda":
            torch.cuda.synchronize()
        torch.save(
            {
                "fingerprint": fingerprint,
                "key": latent_key,
                "latents": [lat.detach().cpu() for lat in input_latent_list],
            },
            latent_cache,
        )
        print(f"TIME vae_encode={time.time() - t0:.2f}s frames={len(input_latent_list)}")

    def expand_cycle(items: list) -> list:
        if args.loop_mode != "pingpong" or len(items) < 3:
            return items
        # Forward then reverse without repeating the end frames, so long audio
        # does not snap back to the first pose.
        return items + items[-2:0:-1]

    frame_cycle = expand_cycle(kept_frames)
    coord_cycle = expand_cycle(kept_coords)
    latent_cycle = expand_cycle(input_latent_list)
    print(f"LIPSYNC_CYCLE target_frames={target_frames} frames={len(frame_cycle)} latents={len(latent_cycle)}")
    print(f"cycle mode={args.loop_mode} base={len(kept_frames)} expanded={len(frame_cycle)}")

    coord_sig = hashlib.md5(repr(kept_coords).encode("utf-8")).hexdigest()
    mask_key = f"{args.extra_margin}|{args.parsing_mode}|{coord_sig}"
    mask_cache = cache_dir / "blend_masks.pkl"
    materials = load_mask_cache(mask_cache, fingerprint, mask_key, len(kept_frames))
    if materials is None:
        t0 = time.time()
        materials = []
        for frame, bbox in tqdm(list(zip(kept_frames, kept_coords)), desc="masks"):
            materials.append(prepare_blend_material(frame, bbox, fp, args.parsing_mode, get_crop_box))
        with mask_cache.open("wb") as f:
            pickle.dump({"fingerprint": fingerprint, "key": mask_key, "materials": materials}, f)
        print(f"TIME masks={time.time() - t0:.2f}s frames={len(materials)}")
    material_cycle = expand_cycle(materials)

    res_frame_list = []
    blended_frames = [None] * target_frames
    total = int(np.ceil(float(len(whisper_chunks)) / args.batch_size))
    blend_pool = ThreadPoolExecutor(max_workers=workers)
    blend_futs = []

    def _blend_job(index: int, res_frame: np.ndarray):
        bbox = coord_cycle[index % len(coord_cycle)]
        ori_frame = frame_cycle[index % len(frame_cycle)]
        material = material_cycle[index % len(material_cycle)]
        try:
            return index, blend_with_material(ori_frame, res_frame, bbox, material, get_image_blending)
        except Exception:
            return index, copy.deepcopy(ori_frame)

    t0 = time.time()
    produced = 0
    for batch_start in tqdm(range(0, len(whisper_chunks), args.batch_size), total=total, desc="lipsync"):
        batch_end = min(batch_start + args.batch_size, len(whisper_chunks))
        audio_feature_batch = whisper_chunks[batch_start:batch_end].to(
            device=device, dtype=weight_dtype
        )
        latent_batch = torch.cat(
            [latent_cycle[idx % len(latent_cycle)] for idx in range(batch_start, batch_end)], dim=0
        ).to(device=device, dtype=unet.model.dtype)
        pred_latents = unet.model(
            latent_batch, timesteps, encoder_hidden_states=audio_feature_batch
        ).sample
        if audio_feature_batch.shape[0] != pred_latents.shape[0]:
            raise RuntimeError(
                f"lipsync batch mismatch: audio={audio_feature_batch.shape[0]} "
                f"latent={pred_latents.shape[0]} at {batch_start}:{batch_end}"
            )
        recon = vae.decode_latents(pred_latents)
        for res_frame in recon:
            if produced >= target_frames:
                break
            res_frame_list.append(res_frame)
            # CPU blends the previous GPU batch while the next UNet batch runs.
            blend_futs.append(blend_pool.submit(_blend_job, produced, np.array(res_frame, copy=True)))
            produced += 1
        if produced >= target_frames:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"TIME unet={time.time() - t0:.2f}s frames={produced}")

    while produced < target_frames:
        last = res_frame_list[-1]
        res_frame_list.append(last)
        blend_futs.append(blend_pool.submit(_blend_job, produced, np.array(last, copy=True)))
        produced += 1

    t0 = time.time()
    for fut in blend_futs:
        index, frame = fut.result()
        blended_frames[index] = frame
    blend_pool.shutdown(wait=True)
    print(f"TIME blend_join={time.time() - t0:.2f}s")

    rms = frame_rms(Path(args.audio), args.fps, target_frames)
    speech_w, silent_mask = speech_mix_weights(
        rms,
        close_thr=args.silence_close_rms,
        open_thr=args.silence_open_rms,
        min_silence=args.silence_min_frames,
        fade_frames=args.silence_fade_frames,
    )
    silent_mask &= rms < args.silence_open_rms
    speech_w = np.where(silent_mask, 0.0, np.maximum(speech_w, 0.2)).astype(np.float32)
    speech_w[: min(3, target_frames)] = 0.0
    speech_w[max(0, target_frames - 3) :] = 0.0
    silent_mask[: min(3, target_frames)] = True
    silent_mask[max(0, target_frames - 3) :] = True
    mouth_roi = (slice(22, 84), slice(0, 256))
    open_weights = speech_w.copy()
    for i in range(1, target_frames - 1):
        if open_weights[i] <= 0.001 or silent_mask[i]:
            continue
        prev_w, next_w = open_weights[i - 1], open_weights[i + 1]
        if prev_w <= 0.001 and next_w >= 0.999:
            ref_roi = blended_frames[i + 1][mouth_roi].astype(np.float32)
        elif next_w <= 0.001 and prev_w >= 0.999:
            ref_roi = blended_frames[i - 1][mouth_roi].astype(np.float32)
        elif prev_w >= 0.999 and next_w >= 0.999:
            ref_roi = 0.5 * (
                blended_frames[i - 1][mouth_roi].astype(np.float32)
                + blended_frames[i + 1][mouth_roi].astype(np.float32)
            )
        else:
            continue
        gen_roi = blended_frames[i][mouth_roi].astype(np.float32)
        gen_deviation = np.abs(gen_roi - ref_roi).mean()
        if gen_deviation > 1.0:
            open_weights[i] = 0.0
    closed = 0
    for i, weight in enumerate(open_weights):
        if weight >= 0.999:
            continue
        ori = frame_cycle[i % len(frame_cycle)]
        gen = blended_frames[i]
        if weight <= 0.001:
            blended_frames[i] = ori
        else:
            mix = weight * gen.astype(np.float32) + (1.0 - weight) * ori.astype(np.float32)
            blended_frames[i] = np.clip(mix, 0, 255).astype(np.uint8)
        closed += 1
    print(
        f"SILENCE closed_or_faded={closed} silent={int(silent_mask.sum())} "
        f"frames={target_frames} close_rms={args.silence_close_rms} open_rms={args.silence_open_rms}"
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    silent = work_dir / "silent.mp4"
    t0 = time.time()
    h, w = blended_frames[0].shape[:2]
    with FFmpegFrameWriter(silent, w, h, args.fps, crf=18) as writer:
        for frame in blended_frames:
            writer.write(frame)
    mux_aligned(silent, Path(args.audio), output, args.fps, target_frames)
    print(f"TIME encode_mux={time.time() - t0:.2f}s")
    print(f"TIME total={time.time() - t_all:.2f}s")
    print(f"LIPSYNC {output}")


if __name__ == "__main__":
    main()
