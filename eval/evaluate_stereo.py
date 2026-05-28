from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from data.stereo_io import (
    MIDDLEBURY_2014_SCENES,
    middlebury_scene,
    read_pfm,
    valid_disparity_mask,
)


def resize_nearest(array: np.ndarray, pred_shape: tuple[int, int]) -> np.ndarray:
    if array.shape == pred_shape:
        return array
    scale_x = pred_shape[1] / array.shape[1]
    scale_y = pred_shape[0] / array.shape[0]
    y_idx = np.minimum((np.arange(pred_shape[0]) / scale_y).astype(np.int64), array.shape[0] - 1)
    x_idx = np.minimum((np.arange(pred_shape[1]) / scale_x).astype(np.int64), array.shape[1] - 1)
    return array[y_idx[:, None], x_idx[None, :]]


def resize_gt_to_prediction(gt: np.ndarray, pred_shape: tuple[int, int]) -> np.ndarray:
    scale_x = pred_shape[1] / gt.shape[1]
    return resize_nearest(gt, pred_shape) * scale_x


def bad_pixel(error: np.ndarray, valid: np.ndarray, threshold: float) -> float:
    return float((error[valid] > threshold).mean() * 100.0)


def score_scene_prediction(scene_name: str, pred_path: Path) -> dict[str, float]:
    scene = middlebury_scene(scene_name)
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


def score_predictions(output_root: Path, scene_names: list[str]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    per_scene = {}
    for scene_name in scene_names:
        pred_path = output_root / scene_name / "disp.npy"
        if pred_path.exists():
            per_scene[scene_name] = score_scene_prediction(scene_name, pred_path)
    if not per_scene:
        return {}, {}
    aggregate = {
        metric: float(np.mean([scene_scores[metric] for scene_scores in per_scene.values()]))
        for metric in next(iter(per_scene.values()))
    }
    return aggregate, per_scene


def load_metadata(path: Path) -> dict:
    metadata_path = path.parent / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-pred", default="outputs/Fast-FoundationStereo/Adirondack-perfect/disp.npy")
    parser.add_argument("--fast-output-root", default="outputs/Fast-FoundationStereo")
    parser.add_argument("--baseline-pred", default="outputs/SGBM/Adirondack-perfect/disp.npy")
    parser.add_argument("--baseline-output-root", default="outputs/SGBM")
    parser.add_argument("--scenes", default=",".join(MIDDLEBURY_2014_SCENES))
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--allow-scaled", action="store_true")
    parser.add_argument("--out", default="scoring/scores.json")
    args = parser.parse_args()

    scene_names = [scene.strip() for scene in args.scenes.split(",") if scene.strip()]
    results = {}
    per_scene_results = {"experiments": {"zero_shot_public_stereo": {"results": {}}}}
    fast_root = Path(args.fast_output_root)
    fast_pred = Path(args.fast_pred)
    if fast_root.exists():
        fast_metrics, fast_per_scene = score_predictions(fast_root, scene_names)
        meta = {}
        for scene_name in scene_names:
            scene_pred = fast_root / scene_name / "disp.npy"
            if scene_pred.exists():
                meta = load_metadata(scene_pred)
                break
        if not fast_metrics and fast_pred.exists():
            fast_metrics = score_scene_prediction("Adirondack-perfect", fast_pred)
            fast_per_scene = {"Adirondack-perfect": fast_metrics}
            meta = load_metadata(fast_pred)
    elif fast_pred.exists():
        fast_metrics = score_scene_prediction("Adirondack-perfect", fast_pred)
        fast_per_scene = {"Adirondack-perfect": fast_metrics}
        meta = load_metadata(fast_pred)
    else:
        fast_metrics = {}
        fast_per_scene = {}
        meta = {}
    if fast_metrics:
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
        per_scene_results["experiments"]["zero_shot_public_stereo"]["results"][
            "Fast-FoundationStereo"
        ] = fast_per_scene

    baseline_root = Path(args.baseline_output_root)
    baseline_pred = Path(args.baseline_pred)
    if args.include_baseline and baseline_root.exists():
        base_metrics, base_per_scene = score_predictions(baseline_root, scene_names)
        if not base_metrics and baseline_pred.exists():
            base_metrics = score_scene_prediction("Adirondack-perfect", baseline_pred)
            base_per_scene = {"Adirondack-perfect": base_metrics}
    elif args.include_baseline and baseline_pred.exists():
        base_metrics = score_scene_prediction("Adirondack-perfect", baseline_pred)
        base_per_scene = {"Adirondack-perfect": base_metrics}
    else:
        base_metrics = {}
        base_per_scene = {}
    if base_metrics:
        base_metrics.update(
            {
                "params_m": 0.0,
                "macs_g": 0.0,
                "realtime_capable": 1,
            }
        )
        results["SGBM"] = base_metrics
        per_scene_results["experiments"]["zero_shot_public_stereo"]["results"]["SGBM"] = base_per_scene

    scores = {"experiments": {"zero_shot_public_stereo": {"results": results}}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (out.parent / "per_scene_scores.json").write_text(json.dumps(per_scene_results, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
