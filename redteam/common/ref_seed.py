"""Rerun the reference method's own code path (method/run_fast_foundationstereo.py
::run_pair) with a different seed. Only the seed passed to set_seed changes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method"))

import run_fast_foundationstereo as rff  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--method", required=True)
    args = p.parse_args()

    real_set_seed = rff.set_seed
    rff.set_seed = lambda _ignored: real_set_seed(args.seed)

    scene = WS / "data/downloads/middlebury2014/Adirondack-perfect"
    rff.run_pair(
        WS / "data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth",
        scene / "im0.png",
        scene / "im1.png",
        WS / "outputs" / args.method / "Adirondack-perfect",
        8,      # valid_iters (method default)
        416,    # max_disp (method default)
        1.0,    # scale (method default)
        0,      # warmup
        1,      # profile_iters
    )


if __name__ == "__main__":
    main()
