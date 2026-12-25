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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--portrait", required=True)
    parser.add_argument("--driving", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--driving-multiplier", type=float, default=1.0)
    parser.add_argument("--driving-smooth-observation-variance", type=float, default=3e-7)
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
    inference_cfg.flag_keep_source_lip = False
    inference_cfg.flag_normalize_lip = False
    inference_cfg.flag_force_close_lip = True
    inference_cfg.flag_lock_lower_face = True
    inference_cfg.flag_keep_source_scale = True
    inference_cfg.flag_lip_retargeting = False
    crop_cfg = partial_fields(CropConfig, anim.__dict__)

    pipeline = LivePortraitPipeline(inference_cfg=inference_cfg, crop_cfg=crop_cfg)
    inference_cfg.output_fps = int(round(args.fps))
    wfp, _ = pipeline.execute(anim)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wfp, output)
    print(f"MOTION_BASE {output}")


if __name__ == "__main__":
    main()
