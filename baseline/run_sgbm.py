from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", default="data/downloads/middlebury2014/Adirondack-perfect/im0.png")
    parser.add_argument("--right", default="data/downloads/middlebury2014/Adirondack-perfect/im1.png")
    parser.add_argument("--out-dir", default="outputs/SGBM/Adirondack-perfect")
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    left = imageio.imread(args.left)[..., :3]
    right = imageio.imread(args.right)[..., :3]
    if args.scale != 1.0:
        left = cv2.resize(left, fx=args.scale, fy=args.scale, dsize=None)
        right = cv2.resize(right, dsize=(left.shape[1], left.shape[0]))
    left_g = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    right_g = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    num_disparities = 16 * 8
    block_size = 5
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = matcher.compute(left_g, right_g).astype(np.float32) / 16.0
    disp = np.clip(disp, 0, None)
    np.save(out_dir / "disp.npy", disp)
    imageio.imwrite(out_dir / "left.png", left)
    imageio.imwrite(out_dir / "right.png", right)
    (out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "method": "SGBM",
                "scale": args.scale,
                "params_m": 0.0,
                "macs_g": 0.0,
                "realtime_capable": 1.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
