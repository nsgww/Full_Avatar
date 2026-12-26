#!/usr/bin/env python
"""Clone head motion from a driving video onto one portrait."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def partial_fields(target_class, kwargs):
    return target_class(**{k: v for k, v in kwargs.items() if hasattr(target_class, k)})


def _slerp_matrix(r_a, r_b, alpha: float):
    import numpy as np

    orig_shape = np.asarray(r_a).shape
    ra_mat = np.asarray(r_a, dtype=np.float32).reshape(3, 3)
    rb_mat = np.asarray(r_b, dtype=np.float32).reshape(3, 3)
    try:
        from scipy.spatial.transform import Rotation

        ra = Rotation.from_matrix(ra_mat)
        rb = Rotation.from_matrix(rb_mat)
        rot_vec_a = ra.as_rotvec()
        rot_vec_b = rb.as_rotvec()
        diff = rot_vec_b - rot_vec_a
        out = Rotation.from_rotvec(rot_vec_a + alpha * diff).as_matrix()
    except Exception:
        m = (1.0 - alpha) * ra_mat + alpha * rb_mat
        u, _, vt = np.linalg.svd(m)
        proj = u @ vt
        if np.linalg.det(proj) < 0:
            u = u.copy()
            u[:, -1] *= -1.0
            proj = u @ vt
        out = proj
    return out.astype(np.float32).reshape(orig_shape)


def _rotation_angle_deg(r_a, r_b) -> float:
    import numpy as np

    m = np.asarray(r_a, dtype=np.float32).reshape(3, 3).T @ np.asarray(r_b, dtype=np.float32).reshape(3, 3)
    value = float(np.clip((np.trace(m) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(value)))


def build_seamless_template(pipeline, driving_path: str, fps: int, fade: int, smooth_var: float, work_dir: Path):
    import numpy as np

    from src.utils.io import dump
    from src.utils.filter import smooth

    driving_frames = pipeline.cropper.crop_driving_video
    video_frames = []
    import cv2

    cap = cv2.VideoCapture(driving_path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        video_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(video_frames) < 20:
        raise RuntimeError(f"not enough driving frames: {len(video_frames)}")

    ret_d = driving_frames(video_frames)
    crops, lmks = ret_d["frame_crop_lst"], ret_d["lmk_crop_lst"]
    c_eyes, c_lip = pipeline.live_portrait_wrapper.calc_ratio(lmks)
    crops_256 = [cv2.resize(img, (256, 256)) for img in crops]
    i_d = pipeline.live_portrait_wrapper.prepare_videos(crops_256)
    template = pipeline.make_motion_template(i_d, c_eyes, c_lip, output_fps=fps)

    n = len(template["motion"])
    device = pipeline.live_portrait_wrapper.device
    if n >= 8 and smooth_var > 0:
        exp_list = [np.asarray(m["exp"], dtype=np.float32) for m in template["motion"]]
        t_list = [np.asarray(m["t"], dtype=np.float32) for m in template["motion"]]
        exp_s = smooth([np.asarray(e, dtype=np.float32) for e in exp_list], exp_list[0].shape, device, smooth_var)
        t_s = smooth([np.asarray(t, dtype=np.float32) for t in t_list], t_list[0].shape, device, smooth_var)
        r_s = smooth(
            [np.asarray(m["R"], dtype=np.float32) for m in template["motion"]],
            template["motion"][0]["R"].shape,
            device,
            smooth_var,
        )
        for i in range(n):
            exp_shape = template["motion"][i]["exp"].shape
            t_shape = template["motion"][i]["t"].shape
            r_shape = template["motion"][i]["R"].shape
            template["motion"][i]["exp"] = exp_s[i].detach().cpu().numpy().astype(np.float32).reshape(exp_shape)
            template["motion"][i]["t"] = t_s[i].detach().cpu().numpy().astype(np.float32).reshape(t_shape)
            r_mat = r_s[i].detach().cpu().numpy().astype(np.float32)
            u, _, vt = np.linalg.svd(r_mat.reshape(3, 3))
            proj = u @ vt
            if np.linalg.det(proj) < 0:
                u[:, -1] *= -1.0
                proj = u @ vt
            template["motion"][i]["R"] = proj.astype(np.float32).reshape(r_shape)

    fade = max(0, min(int(fade), max(0, n // 6)))
    min_len = max(50, n // 3)
    s_lo = min(n // 6, fade + 4)
    s_hi = max(s_lo + 1, min(n // 3, fade + 40))
    motion = template["motion"]
    r_arr = [np.asarray(m["R"], dtype=np.float32) for m in motion]
    t_arr = [np.asarray(m["t"], dtype=np.float32) for m in motion]
    step_ang = np.array([_rotation_angle_deg(r_arr[i], r_arr[i + 1]) for i in range(n - 1)], dtype=np.float32)
    median_step = float(np.median(step_ang)) if len(step_ang) else 1.0

    best = (max(s_lo, fade + 2), min(n - 1, max(min_len, s_lo + min_len)))
    best_score = 1e18
    for s in range(max(s_lo, fade + 2), s_hi + 1):
        for e in range(max(s + min_len, int(n * 0.45)), n):
            seg_steps = step_ang[max(0, s - fade) : e]
            peak = float(np.max(seg_steps)) if len(seg_steps) else 0.0
            interior = float(np.mean(seg_steps)) if len(seg_steps) else 0.0
            wrap_ang = _rotation_angle_deg(r_arr[e], r_arr[s])
            wrap_t = float(np.linalg.norm(t_arr[e] - t_arr[s])) * 1200.0
            score = (
                wrap_ang
                + wrap_t
                + 0.35 * interior
                + 1.5 * max(0.0, peak - 3.0 * median_step)
                - 0.004 * (e - s)
            )
            if score < best_score:
                best_score = score
                best = (s, e)

    s, e = best
    fade = min(fade, max(0, (e - s + 1) // 4))
    loop_idx = list(range(s, e - fade + 1))
    loop_weights = [(idx, idx, 1.0) for idx in loop_idx]
    bridge_targets = []
    for j in range(fade):
        ia = e - fade + 1 + j
        ib = s - fade + j
        alpha = 0.5 - 0.5 * np.cos(np.pi * (j + 1) / float(fade))
        bridge_targets.append((ia, ib, alpha))
    loop_weights.extend(bridge_targets)

    loop_motion = []
    loop_eyes = []
    loop_lip = []
    r_shape = motion[0]["R"].shape
    exp_shape = motion[0]["exp"].shape
    t_shape = motion[0]["t"].shape
    c_eyes_all = template["c_eyes_lst"]
    c_lip_all = template["c_lip_lst"]
    for ia, ib, alpha in loop_weights:
        ma, mb = motion[ia], motion[ib]
        item = dict(ma)
        r_blend = _slerp_matrix(r_arr[ia], r_arr[ib], alpha) if alpha < 1.0 else r_arr[ib].copy()
        item["R"] = r_blend.reshape(r_shape)
        item["kp"] = np.array(ma["kp"], dtype=np.float32, copy=True).reshape(np.asarray(ma["kp"]).shape)
        item["exp"] = (
            (1.0 - alpha) * np.asarray(ma["exp"], dtype=np.float32) + alpha * np.asarray(mb["exp"], dtype=np.float32)
        ).astype(np.float32).reshape(exp_shape)
        item["t"] = ((1.0 - alpha) * t_arr[ia] + alpha * t_arr[ib]).astype(np.float32).reshape(t_shape)
        loop_motion.append(item)
        ea = np.asarray(c_eyes_all[ia], dtype=np.float32)
        eb = np.asarray(c_eyes_all[ib], dtype=np.float32)
        la = np.asarray(c_lip_all[ia], dtype=np.float32)
        lb = np.asarray(c_lip_all[ib], dtype=np.float32)
        loop_eyes.append((1.0 - alpha) * ea + alpha * eb if alpha < 1.0 else eb.copy())
        loop_lip.append((1.0 - alpha) * la + alpha * lb if alpha < 1.0 else lb.copy())

    out_template = {
        "n_frames": len(loop_motion),
        "output_fps": fps,
        "motion": loop_motion,
        "c_eyes_lst": loop_eyes,
        "c_lip_lst": loop_lip,
    }
    pkl_path = work_dir / "seamless_loop.pkl"
    dump(str(pkl_path), out_template)
    wrap_deg = _rotation_angle_deg(r_arr[loop_idx[-1]], r_arr[s]) if not loop_weights else 0.0
    print(
        f"MOTION_LOOP window={s}:{e} fade={fade} frames={n}->{len(loop_motion)} "
        f"start_frame={s} end_prev_frame={s - 1} wrap_end_angle={_rotation_angle_deg(loop_motion[-1]['R'], loop_motion[0]['R']):.3f}deg -> {pkl_path}"
    )
    return str(pkl_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--portrait", required=True)
    parser.add_argument("--driving", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--driving-multiplier", type=float, default=1.0)
    parser.add_argument("--driving-smooth-observation-variance", type=float, default=3e-7)
    parser.add_argument("--loop-fade", type=int, default=12)
    parser.add_argument("--use-half-precision", default="true")
    args = parser.parse_args()

    root = Path(os.environ["MEETING_AVATAR_ROOT"])
    vendor = root / "vendor" / "portrait"
    sys.path.insert(0, str(vendor))

    from src.config.argument_config import ArgumentConfig
    from src.config.crop_config import CropConfig
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_pipeline import LivePortraitPipeline

    workers = os.environ.get("MEETING_AVATAR_CPU_WORKERS", "")
    if not workers:
        workers = str(max(2, (os.cpu_count() or 4) - 2))
        os.environ["MEETING_AVATAR_CPU_WORKERS"] = workers
    os.environ.setdefault("OMP_NUM_THREADS", workers)
    print(f"MOTION cpu_workers={workers}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    driving_copy = work_dir / "driving.mp4"
    shutil.copy2(args.driving, driving_copy)

    anim = ArgumentConfig(
        source=str(Path(args.portrait).resolve()),
        driving=str(driving_copy.resolve()),
        output_dir=str(work_dir / "anim"),
        flag_crop_driving_video=True,
        flag_normalize_lip=False,
        flag_relative_motion=True,
        flag_pasteback=True,
        flag_stitching=True,
        flag_lip_retargeting=False,
        flag_eye_retargeting=False,
        driving_option="expression-friendly",
        driving_multiplier=args.driving_multiplier,
        driving_smooth_observation_variance=args.driving_smooth_observation_variance,
        animation_region="all",
    )
    inference_cfg = partial_fields(InferenceConfig, anim.__dict__)
    import torch

    use_half = str(args.use_half_precision).lower() in ("1", "true", "yes") and torch.cuda.is_available()
    inference_cfg.flag_keep_source_lip = False
    inference_cfg.flag_normalize_lip = False
    inference_cfg.flag_force_close_lip = True
    inference_cfg.flag_lock_lower_face = True
    inference_cfg.flag_keep_source_scale = True
    inference_cfg.flag_lip_retargeting = False
    inference_cfg.flag_use_half_precision = use_half
    crop_cfg = partial_fields(CropConfig, anim.__dict__)

    pipeline = LivePortraitPipeline(inference_cfg=inference_cfg, crop_cfg=crop_cfg)
    inference_cfg.output_fps = int(round(args.fps))
    template_pkl = build_seamless_template(
        pipeline,
        str(driving_copy.resolve()),
        int(round(args.fps)),
        args.loop_fade,
        args.driving_smooth_observation_variance,
        work_dir,
    )
    anim.driving = template_pkl
    wfp, _ = pipeline.execute(anim)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wfp, output)
    print(f"MOTION_BASE {output}")


if __name__ == "__main__":
    main()
