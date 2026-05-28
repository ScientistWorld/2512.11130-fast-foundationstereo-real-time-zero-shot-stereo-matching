from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from data.stereo_io import middlebury_adirondack_scene, read_pfm, valid_disparity_mask


def resize_gt_to_prediction(gt: np.ndarray, pred_shape: tuple[int, int]) -> np.ndarray:
    if gt.shape == pred_shape:
        return gt
    scale_x = pred_shape[1] / gt.shape[1]
    scale_y = pred_shape[0] / gt.shape[0]
    y_idx = np.minimum((np.arange(pred_shape[0]) / scale_y).astype(np.int64), gt.shape[0] - 1)
    x_idx = np.minimum((np.arange(pred_shape[1]) / scale_x).astype(np.int64), gt.shape[1] - 1)
    resized = gt[y_idx[:, None], x_idx[None, :]]
    return resized * scale_x


def bad_pixel(error: np.ndarray, valid: np.ndarray, threshold: float) -> float:
    return float((error[valid] > threshold).mean() * 100.0)


def score_prediction(pred_path: Path, scale: float | None = None) -> dict[str, float]:
    scene = middlebury_adirondack_scene()
    gt = read_pfm(scene["disp"])
    pred = np.load(pred_path).astype(np.float32)
    gt = resize_gt_to_prediction(gt, pred.shape)
    valid = valid_disparity_mask(gt) & np.isfinite(pred)
    error = np.abs(pred - gt)
    metrics = {
        "middlebury_h_bp1": bad_pixel(error, valid, 1.0),
        "middlebury_h_bp2": bad_pixel(error, valid, 2.0),
        "middlebury_h_bp3": bad_pixel(error, valid, 3.0),
    }
    return metrics


def load_metadata(path: Path) -> dict:
    metadata_path = path.parent / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-pred", default="outputs/Fast-FoundationStereo/Adirondack-perfect/disp.npy")
    parser.add_argument("--baseline-pred", default="outputs/SGBM/Adirondack-perfect/disp.npy")
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--allow-scaled", action="store_true")
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    fast_pred = Path(args.fast_pred)
    if fast_pred.exists():
        fast_metrics = score_prediction(fast_pred)
        meta = load_metadata(fast_pred)
        scale = float(meta.get("scale", 1.0))
        if not args.allow_scaled and abs(scale - 1.0) > 1e-6:
            raise SystemExit(
                f"{fast_pred} was generated at scale={scale}; rerun the method at full scale "
                "or pass --allow-scaled for a non-core smoke evaluation."
            )
        fast_metrics.update(
            {
                "params_m": float(meta.get("paper_params_m_table5", 14.6)),
                "macs_g": float(meta.get("paper_macs_g_table5", 309.9)),
                "realtime_capable": 1,
            }
        )
        results["Fast-FoundationStereo"] = fast_metrics

    baseline_pred = Path(args.baseline_pred)
    if args.include_baseline and baseline_pred.exists():
        base_metrics = score_prediction(baseline_pred)
        base_metrics.update(
            {
                "params_m": 0.0,
                "macs_g": 0.0,
                "realtime_capable": 1,
            }
        )
        results["SGBM"] = base_metrics

    scores = {"experiments": {"zero_shot_public_stereo": {"results": results}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
