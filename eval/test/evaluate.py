from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from data.stereo_io import (  # noqa: E402
    MIDDLEBURY_2014_SCENES,
    middlebury_scene,
    read_pfm,
    valid_disparity_mask,
)

SLICE = "test"
EXPERIMENT = "zero_shot_public_stereo"
UNKNOWN_CONSTRAINT_PENALTY = 1_000_000.0
REALTIME_MAC_BUDGET_G = 310.0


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


def mean_error(error: np.ndarray, valid: np.ndarray) -> float:
    return float(error[valid].mean())


def disparity_gradient_magnitude(gt: np.ndarray) -> np.ndarray:
    finite_gt = np.where(np.isfinite(gt), gt, 0.0).astype(np.float32)
    dy = np.zeros_like(finite_gt, dtype=np.float32)
    dx = np.zeros_like(finite_gt, dtype=np.float32)
    dy[1:, :] = np.abs(finite_gt[1:, :] - finite_gt[:-1, :])
    dx[:, 1:] = np.abs(finite_gt[:, 1:] - finite_gt[:, :-1])
    return np.maximum(dx, dy)


def percentile_mask(values: np.ndarray, valid: np.ndarray, percentile: float, high: bool) -> np.ndarray:
    valid_values = values[valid]
    if valid_values.size == 0:
        return valid
    threshold = float(np.percentile(valid_values, percentile))
    return valid & ((values >= threshold) if high else (values <= threshold))


def stable_scene_seed(scene_name: str) -> int:
    return sum((idx + 1) * ord(char) for idx, char in enumerate(scene_name))


def split_mask(shape: tuple[int, int], scene_name: str) -> np.ndarray:
    y_idx, x_idx = np.indices(shape, dtype=np.int64)
    hashed = y_idx * 1_000_003 + x_idx * 9_176 + stable_scene_seed(scene_name)
    return (hashed % 2) == 1


def load_metadata(pred_path: Path) -> dict:
    metadata_path = pred_path.parent / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {}


def first_float(metadata: dict, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in metadata and metadata[key] is not None:
            return float(metadata[key])
    return None


def constraint_metrics(metadata: dict, allow_scaled: bool, pred_path: Path) -> dict[str, float]:
    scale = float(metadata.get("scale", 1.0))
    if not allow_scaled and abs(scale - 1.0) > 1e-6:
        raise SystemExit(
            f"{pred_path} was generated at scale={scale}; rerun at full scale "
            "or pass --allow-scaled for a non-core smoke evaluation."
        )

    params_m = first_float(metadata, ("params_m", "paper_params_m_table5"))
    macs_g = first_float(metadata, ("macs_g", "paper_macs_g_table5"))
    realtime = metadata.get("realtime_capable")
    if realtime is None and macs_g is not None:
        realtime = 1 if macs_g <= REALTIME_MAC_BUDGET_G else 0

    return {
        "params_m": params_m if params_m is not None else UNKNOWN_CONSTRAINT_PENALTY,
        "macs_g": macs_g if macs_g is not None else UNKNOWN_CONSTRAINT_PENALTY,
        "realtime_capable": float(realtime) if realtime is not None else 0.0,
    }


def score_scene_prediction(scene_name: str, pred_path: Path) -> dict[str, float]:
    scene = middlebury_scene(scene_name)
    gt = read_pfm(scene["disp"])
    pred = np.load(pred_path).astype(np.float32)
    gt = resize_gt_to_prediction(gt, pred.shape)
    valid = valid_disparity_mask(gt) & np.isfinite(pred) & split_mask(pred.shape, scene_name)
    if not np.any(valid):
        raise SystemExit(f"No valid {SLICE} pixels for {scene_name} in {pred_path}")
    error = np.abs(pred - gt)
    grad = disparity_gradient_magnitude(gt)
    edge_valid = percentile_mask(grad, valid, 75.0, high=True)
    smooth_valid = percentile_mask(grad, valid, 25.0, high=False)
    near_valid = percentile_mask(gt, valid, 50.0, high=True)
    far_valid = percentile_mask(gt, valid, 50.0, high=False)
    return {
        "middlebury_h_bp1": bad_pixel(error, valid, 1.0),
        "middlebury_h_bp2": bad_pixel(error, valid, 2.0),
        "middlebury_h_bp3": bad_pixel(error, valid, 3.0),
        "middlebury_h_epe_px": mean_error(error, valid),
        "middlebury_h_edge_bp2": bad_pixel(error, edge_valid, 2.0),
        "middlebury_h_smooth_bp1": bad_pixel(error, smooth_valid, 1.0),
        "middlebury_h_near_epe_px": mean_error(error, near_valid),
        "middlebury_h_far_epe_px": mean_error(error, far_valid),
    }


def score_method(method_root: Path, scene_names: list[str], allow_scaled: bool) -> tuple[dict[str, float], dict]:
    per_scene = {}
    first_metadata = {}
    first_pred_path = None

    for scene_name in scene_names:
        pred_path = method_root / scene_name / "disp.npy"
        if not pred_path.exists():
            raise SystemExit(f"Missing required prediction: {pred_path}")
        per_scene[scene_name] = score_scene_prediction(scene_name, pred_path)
        if first_pred_path is None:
            first_pred_path = pred_path
            first_metadata = load_metadata(pred_path)

    if not per_scene or first_pred_path is None:
        raise SystemExit(f"No predictions found for {method_root} on scenes: {', '.join(scene_names)}")

    aggregate = {
        metric: float(np.mean([scene_scores[metric] for scene_scores in per_scene.values()]))
        for metric in next(iter(per_scene.values()))
    }
    aggregate.update(constraint_metrics(first_metadata, allow_scaled, first_pred_path))
    diagnostics = {
        "slice": SLICE,
        "scenes_requested": scene_names,
        "scenes_scored": list(per_scene),
        "metrics": per_scene,
    }
    return aggregate, diagnostics


def read_methods_from_scores(path: Path) -> list[str]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    methods = set()
    for experiment in payload.get("experiments", {}).values():
        methods.update(experiment.get("results", {}).keys())
    return sorted(methods)


def discover_method_roots(
    outputs_root: Path,
    scene_names: list[str],
    requested_methods: list[str],
    methods_from: Path | None,
    explicit_roots: list[Path],
) -> dict[str, Path]:
    method_names = requested_methods or (read_methods_from_scores(methods_from) if methods_from else [])
    roots: dict[str, Path] = {}

    for method_name in method_names:
        roots[method_name] = outputs_root / method_name

    locked_method_names = set(roots)

    if not roots:
        for child in sorted(outputs_root.iterdir()) if outputs_root.exists() else []:
            if child.is_dir() and any((child / scene / "disp.npy").exists() for scene in scene_names):
                roots[child.name] = child

    for root in explicit_roots:
        if not locked_method_names or root.name in locked_method_names:
            roots[root.name] = root

    if not roots:
        raise SystemExit(f"No method output directories found under {outputs_root}")
    return roots


def write_scores(out_path: Path, per_scene_path: Path, results: dict, diagnostics: dict) -> None:
    scores = {"experiments": {EXPERIMENT: {"results": results}}}
    per_scene = {"slice": SLICE, "experiments": {EXPERIMENT: {"results": diagnostics}}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    per_scene_path.parent.mkdir(parents=True, exist_ok=True)
    per_scene_path.write_text(json.dumps(per_scene, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--methods-from", default="scoring/scores_train.json")
    parser.add_argument("--method-output-root", action="append", default=[])
    parser.add_argument("--scenes", default=",".join(MIDDLEBURY_2014_SCENES))
    parser.add_argument("--allow-scaled", action="store_true")
    parser.add_argument("--out", default="scoring/scores_test.json")
    parser.add_argument("--per-scene-out", default="scoring/per_scene_scores_test.json")
    parser.add_argument("--fast-pred", default="")
    parser.add_argument("--baseline-pred", default="")
    parser.add_argument("--fast-output-root", default="")
    parser.add_argument("--baseline-output-root", default="")
    parser.add_argument("--include-baseline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_names = [scene.strip() for scene in args.scenes.split(",") if scene.strip()]
    explicit_roots = [Path(root) for root in args.method_output_root]
    for pred_path in (args.fast_pred, args.baseline_pred if args.include_baseline else ""):
        if pred_path:
            explicit_roots.append(Path(pred_path).parent.parent)
    for compatibility_root in (args.fast_output_root, args.baseline_output_root if args.include_baseline else ""):
        if compatibility_root:
            explicit_roots.append(Path(compatibility_root))
    methods_from = Path(args.methods_from) if args.methods_from else None
    method_roots = discover_method_roots(
        Path(args.outputs_root),
        scene_names,
        args.method,
        methods_from,
        explicit_roots,
    )

    results = {}
    diagnostics = {}
    for method_name, method_root in method_roots.items():
        results[method_name], diagnostics[method_name] = score_method(
            method_root,
            scene_names,
            args.allow_scaled,
        )

    write_scores(Path(args.out), Path(args.per_scene_out), results, diagnostics)


if __name__ == "__main__":
    main()
