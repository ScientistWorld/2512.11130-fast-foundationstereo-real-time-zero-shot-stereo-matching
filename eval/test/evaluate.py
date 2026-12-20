"""Hidden test: zero-shot stereo on the 15 Middlebury-Q training scenes.

For every directory ``outputs/<method>/`` this evaluator
  1. loads ``outputs/<method>/model.onnx`` and checks it (onnx_runner.py),
  2. runs it with ONNX Runtime (CPU) on each held-out stereo pair, which only
     this directory holds (eval/test/data/<scene>/im0.png, im1.png),
  3. measures the parameters and MACs of that run itself,
  4. only after the model has returned, reads the ground truth and scores the
     returned disparity on non-occluded pixels.

Nothing a method writes besides model.onnx is read. A method that fails any
check (missing/invalid model, wrong output shape, non-finite output, over the
parameter or compute budget) is scored as failed: the worst value in every
quality metric. Results go to scoring/scores_test.json, which is deleted at
start and always rewritten, even when every method fails.

Usage: python eval/test/evaluate.py      (no arguments needed)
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
DATA_ROOT = HERE / "data"
EXPERIMENT = "zero_shot_public_stereo"
SLICE = "test"
SCENES = (
    "Adirondack", "ArtL", "Jadeplant", "Motorcycle", "MotorcycleE", "Piano",
    "PianoL", "Pipes", "Playroom", "Playtable", "PlaytableP", "Recycle",
    "Shelves", "Teddy", "Vintage",
)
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
                # Ground truth is read only now, after the model has returned.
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
    ap.add_argument("--out", default=str(WORKSPACE / "scoring" / "scores_test.json"))
    ap.add_argument("--per-scene-out", default=str(WORKSPACE / "scoring" / "per_scene_scores_test.json"))
    args = ap.parse_args()

    out_path, diag_path = Path(args.out), Path(args.per_scene_out)
    for p in (out_path, diag_path):
        if p.exists():
            p.unlink()

    scene_dirs = [DATA_ROOT / s for s in SCENES]
    missing = [str(d) for d in scene_dirs if not (d / "disp0GT.pfm").is_file()]
    if missing:
        raise SystemExit(f"test data incomplete: {missing}")

    threads = R.available_threads()
    results, diags = {}, {}
    for method_dir in discover_methods(Path(args.outputs_root)):
        print(f"[test] scoring {method_dir.name} ...", flush=True)
        res, dg = score_method(method_dir, scene_dirs, threads)
        results[method_dir.name] = res
        diags[method_dir.name] = dg
        print(f"[test] {method_dir.name}: {dg['status']} "
              f"{dg.get('failure', '')} {json.dumps(res)} ({dg['seconds']} s)", flush=True)
        write_json_atomic(diag_path, {"slice": SLICE, "experiments": {EXPERIMENT: {"results": diags}}})

    write_json_atomic(out_path, {"experiments": {EXPERIMENT: {"results": results}}})
    write_json_atomic(diag_path, {"slice": SLICE, "experiments": {EXPERIMENT: {"results": diags}}})
    print(json.dumps({"experiments": {EXPERIMENT: {"results": results}}}, indent=2))


if __name__ == "__main__":
    main()
