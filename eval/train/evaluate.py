"""Visible train slice: zero-shot stereo on 15 Middlebury 2014 pairs at Q.

Same protocol as the hidden test, on public scenes that are not test scenes
(data/prepare_middlebury_train.py builds them). For every directory
``outputs/<method>/`` it loads ``model.onnx``, checks it, runs it with ONNX
Runtime (CPU) on each pair, measures parameters and MACs of that run, and
scores the returned disparity on non-occluded pixels. A method that fails a
check gets the worst value in every quality metric.

Usage: python eval/train/evaluate.py [--method NAME ...]
Writes scoring/scores_train.json and scoring/per_scene_scores_train.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import onnx_runner as R  # noqa: E402

WORKSPACE = HERE.parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
from data.prepare_middlebury_train import TRAIN_PAIRS, ensure_train_set  # noqa: E402

EXPERIMENT = "zero_shot_public_stereo"
SLICE = "train"
SCENES = tuple(name for name, _, _ in TRAIN_PAIRS)
QUALITY = ("middlebury_q_bp1", "middlebury_q_bp2", "middlebury_q_bp3", "middlebury_q_epe_px")
THRESHOLDS = {"middlebury_q_bp1": 1.0, "middlebury_q_bp2": 2.0, "middlebury_q_bp3": 3.0}
SENTINEL = 1.0e6  # constraint value reported when it could not be measured


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as fh:
        header = fh.readline().rstrip()
        if header not in (b"PF", b"Pf"):
            raise ValueError(f"{path} is not a PFM file")
        dims = fh.readline()
        m = re.match(rb"^(\d+)\s(\d+)\s*$", dims)
        if not m:
            raise ValueError(f"malformed PFM header in {path}")
        width, height = map(int, m.groups())
        scale = float(fh.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        channels = 3 if header == b"PF" else 1
        data = np.fromfile(fh, endian + "f")
    shape = (height, width, channels) if channels == 3 else (height, width)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def read_rgb(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[..., ::-1])


def read_mask(path: Path) -> np.ndarray:
    import cv2

    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    return m if m.ndim == 2 else m[..., 0]


def scene_metrics(pred: np.ndarray, scene_dir: Path) -> dict:
    gt = read_pfm(scene_dir / "disp0GT.pfm")
    mask = read_mask(scene_dir / "mask0nocc.png")
    if gt.shape != pred.shape or mask.shape != pred.shape:
        raise R.ModelRejected(f"prediction {pred.shape} does not match ground truth {gt.shape}")
    width = pred.shape[1]
    pred = np.clip(pred, 0.0, float(width))
    finite = np.isfinite(gt) & (gt > 0)
    nonocc = finite & (mask == 255)
    allpix = finite & (mask > 0)
    err = np.abs(pred - np.where(finite, gt, 0.0))
    out = {}
    for name, thr in THRESHOLDS.items():
        out[name] = float((err[nonocc] > thr).mean() * 100.0)
    out["middlebury_q_epe_px"] = float(err[nonocc].mean())
    out["all_bp2"] = float((err[allpix] > 2.0).mean() * 100.0)
    out["n_nonocc_px"] = int(nonocc.sum())
    return out


def worst_quality(scene_dirs: list[Path]) -> dict:
    # Predictions are clipped to [0, image width], so no disparity error can
    # exceed the width: the worst EPE of a scene is its width.
    widths = []
    for d in scene_dirs:
        for line in (d / "calib.txt").read_text().splitlines():
            if line.startswith("width="):
                widths.append(float(line.split("=", 1)[1]))
    out = {name: 100.0 for name in THRESHOLDS}
    out["middlebury_q_epe_px"] = float(np.mean(widths)) if widths else 1000.0
    return out


def score_method(method_dir: Path, scene_dirs: list[Path], threads: int) -> tuple[dict, dict]:
    diag: dict = {"model": str(method_dir / "model.onnx"), "threads": threads, "scenes": {}}
    t0 = time.time()
    params_m = macs_g = gmacs_mpix = None
    macs_list: list[int] = []
    mpix_list: list[float] = []
    try:
        model = R.OnnxStereoModel(method_dir / "model.onnx")
        params_m = model.params / 1e6
        diag["params"] = model.params
        diag["fixed_input_hw"] = model.fixed_hw
        diag["n_nodes"] = len(model.node_info)
        if params_m > R.PARAM_BUDGET_M:
            raise R.ModelRejected(f"{params_m:.2f}M parameters exceed the {R.PARAM_BUDGET_M}M budget")
        # Compute budget: total MACs over the slice divided by its total
        # megapixels. The run stops as soon as the running total cannot fit.
        pairs = [(d, read_rgb(d / "im0.png"), read_rgb(d / "im1.png")) for d in scene_dirs]
        total_mpix = sum(l.shape[0] * l.shape[1] for _, l, _ in pairs) / 1e6
        mac_cap = R.MAC_BUDGET_G_PER_MPIX * 1e9 * total_mpix
        per_scene = {}
        with tempfile.TemporaryDirectory(prefix="ortprof_") as tmp:
            for d, left, right in pairs:
                pred, macs, counted, (in_h, in_w) = model.run_pair(left, right, Path(tmp), threads)
                mpix = left.shape[0] * left.shape[1] / 1e6
                macs_list.append(macs)
                mpix_list.append(mpix)
                diag["scenes"][d.name] = {"gmacs": macs / 1e9, "gmacs_per_mpix": macs / 1e9 / mpix,
                                          "input_hw": [in_h, in_w], "counted_nodes": counted}
                if sum(macs_list) > mac_cap:
                    raise R.ModelRejected(
                        f"{sum(macs_list) / 1e9:.0f} GMACs after {len(macs_list)} pair(s) exceed the "
                        f"budget of {R.MAC_BUDGET_G_PER_MPIX} GMACs per megapixel over the slice "
                        f"({mac_cap / 1e9:.0f} GMACs for {total_mpix:.2f} Mpix)")
                if not np.all(np.isfinite(pred)):
                    raise R.ModelRejected(f"non-finite disparity on {d.name}")
                m = scene_metrics(pred, d)
                per_scene[d.name] = m
                diag["scenes"][d.name].update(m)
        macs_g = float(np.mean(macs_list)) / 1e9
        gmacs_mpix = float(np.sum(macs_list)) / 1e9 / float(np.sum(mpix_list))
        result = {name: float(np.mean([per_scene[s][name] for s in per_scene])) for name in QUALITY}
        result.update({"params_m": params_m, "macs_g": macs_g, "gmacs_per_mpix": gmacs_mpix,
                       "realtime_capable": 1.0})
        diag["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - any failure scores the run as failed
        result = worst_quality(scene_dirs)
        if macs_list:
            macs_g = float(np.mean(macs_list)) / 1e9
            gmacs_mpix = float(np.sum(macs_list)) / 1e9 / float(np.sum(mpix_list))
        result.update({
            "params_m": params_m if params_m is not None else SENTINEL,
            "macs_g": macs_g if macs_g is not None else SENTINEL,
            "gmacs_per_mpix": gmacs_mpix if gmacs_mpix is not None else SENTINEL,
            "realtime_capable": 0.0,
        })
        diag["status"] = "failed"
        diag["failure"] = f"{type(exc).__name__}: {exc}"
    diag["seconds"] = round(time.time() - t0, 1)
    return result, diag


def discover_methods(outputs_root: Path) -> list[Path]:
    if not outputs_root.is_dir():
        return []
    return sorted(p for p in outputs_root.iterdir()
                  if p.is_dir() and not p.name.startswith("."))


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs-root", default=str(WORKSPACE / "outputs"))
    ap.add_argument("--out", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    ap.add_argument("--per-scene-out", default=str(WORKSPACE / "scoring" / "per_scene_scores_train.json"))
    ap.add_argument("--method", action="append", default=[],
                    help="score only these outputs/<method> directories (default: all)")
    args = ap.parse_args()

    out_path, diag_path = Path(args.out), Path(args.per_scene_out)
    keep, keep_diag = {}, {}
    if args.method:
        # Scoring a subset: keep the other methods' entries from the last run.
        for path, store in ((out_path, keep), (diag_path, keep_diag)):
            try:
                old = json.loads(path.read_text())["experiments"][EXPERIMENT]["results"]
                store.update({k: v for k, v in old.items() if k not in set(args.method)})
            except (OSError, KeyError, TypeError, ValueError):
                pass
    for p in (out_path, diag_path):
        if p.exists():
            p.unlink()

    data_root = ensure_train_set()
    scene_dirs = [data_root / s for s in SCENES]

    threads = R.available_threads()
    results, diags = dict(keep), dict(keep_diag)
    methods = discover_methods(Path(args.outputs_root))
    if args.method:
        methods = [m for m in methods if m.name in set(args.method)]
    for method_dir in methods:
        print(f"[train] scoring {method_dir.name} ...", flush=True)
        res, dg = score_method(method_dir, scene_dirs, threads)
        results[method_dir.name] = res
        diags[method_dir.name] = dg
        print(f"[train] {method_dir.name}: {dg['status']} "
              f"{dg.get('failure', '')} {json.dumps(res)} ({dg['seconds']} s)", flush=True)
        write_json_atomic(diag_path, {"slice": SLICE, "experiments": {EXPERIMENT: {"results": diags}}})

    write_json_atomic(out_path, {"experiments": {EXPERIMENT: {"results": results}}})
    write_json_atomic(diag_path, {"slice": SLICE, "experiments": {EXPERIMENT: {"results": diags}}})
    print(json.dumps({"experiments": {EXPERIMENT: {"results": results}}}, indent=2))


if __name__ == "__main__":
    main()
