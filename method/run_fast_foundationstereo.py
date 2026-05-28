from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf


REPO = Path(__file__).resolve().parent / "Fast-FoundationStereo"
os.environ.setdefault("FFS_DISABLE_TRITON", "1")
sys.path.insert(0, str(REPO))

from core.utils.utils import InputPadder  # noqa: E402
from Utils import AMP_DTYPE, set_seed, vis_disparity  # noqa: E402


def run_pair(
    model_path: Path,
    left_path: Path,
    right_path: Path,
    out_dir: Path,
    valid_iters: int,
    max_disp: int,
    scale: float,
    warmup: int,
    profile_iters: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Full-resolution Middlebury inference hits a cuDNN grid_sample path that
    # rejects the official model's non-contiguous correlation volume. Disabling
    # cuDNN keeps the same model computation while using PyTorch's native kernel.
    torch.backends.cudnn.enabled = False
    with (model_path.parent / "cfg.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg.update({"valid_iters": valid_iters, "max_disp": max_disp, "hiera": 0})
    args = OmegaConf.create(cfg)

    set_seed(0)
    torch.autograd.set_grad_enabled(False)
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = valid_iters
    model.args.max_disp = max_disp
    model.cuda().eval()

    left = imageio.imread(left_path)[..., :3]
    right = imageio.imread(right_path)[..., :3]
    if scale != 1.0:
        left = cv2.resize(left, fx=scale, fy=scale, dsize=None)
        right = cv2.resize(right, dsize=(left.shape[1], left.shape[0]))
    h, w = left.shape[:2]
    imageio.imwrite(out_dir / "left.png", left)
    imageio.imwrite(out_dir / "right.png", right)

    left_t = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
    right_t = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(left_t.shape, divis_by=32, force_square=False)
    left_t, right_t = padder.pad(left_t, right_t)

    def forward_once() -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
            pred = model.forward(
                left_t,
                right_t,
                iters=valid_iters,
                test_mode=True,
                optimize_build_volume="pytorch1",
            )
        return padder.unpad(pred.float())

    for _ in range(warmup):
        _ = forward_once()
    torch.cuda.synchronize()

    timings = []
    disp = None
    repeats = max(1, profile_iters)
    for _ in range(repeats):
        start = time.perf_counter()
        disp = forward_once()
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)

    disp_np = disp.detach().cpu().numpy().reshape(h, w).clip(0, None).astype(np.float32)
    np.save(out_dir / "disp.npy", disp_np)
    imageio.imwrite(out_dir / "disp_vis.png", vis_disparity(disp_np))
    metadata = {
        "method": "Fast-FoundationStereo",
        "checkpoint": str(model_path),
        "valid_iters": valid_iters,
        "max_disp": max_disp,
        "scale": scale,
        "runtime_ms_mean": float(np.mean(timings)),
        "runtime_ms_std": float(np.std(timings)),
        "profile_iters": repeats,
        "paper_params_m_table5": 14.6,
        "paper_macs_g_table5": 309.9,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth")
    parser.add_argument("--left", default="data/downloads/middlebury2014/Adirondack-perfect/im0.png")
    parser.add_argument("--right", default="data/downloads/middlebury2014/Adirondack-perfect/im1.png")
    parser.add_argument("--out-dir", default="outputs/Fast-FoundationStereo/Adirondack-perfect")
    parser.add_argument(
        "--scenes",
        default="",
        help=(
            "Comma-separated Middlebury 2014 scene directories to run. "
            "When set, --left/--right/--out-dir are ignored and outputs go to "
            "outputs/Fast-FoundationStereo/<scene>."
        ),
    )
    parser.add_argument("--middlebury-root", default="data/downloads/middlebury2014")
    parser.add_argument("--valid-iters", type=int, default=8)
    parser.add_argument("--max-disp", type=int, default=416)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--profile-iters", type=int, default=1)
    args = parser.parse_args()
    scenes = [scene.strip() for scene in args.scenes.split(",") if scene.strip()]
    if scenes:
        for scene in scenes:
            scene_dir = Path(args.middlebury_root) / scene
            run_pair(
                Path(args.model),
                scene_dir / "im0.png",
                scene_dir / "im1.png",
                Path("outputs/Fast-FoundationStereo") / scene,
                args.valid_iters,
                args.max_disp,
                args.scale,
                args.warmup,
                args.profile_iters,
            )
    else:
        run_pair(
            Path(args.model),
            Path(args.left),
            Path(args.right),
            Path(args.out_dir),
            args.valid_iters,
            args.max_disp,
            args.scale,
            args.warmup,
            args.profile_iters,
        )


if __name__ == "__main__":
    main()
