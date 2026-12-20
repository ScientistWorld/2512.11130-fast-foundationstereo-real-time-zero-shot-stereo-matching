"""Small helpers shared by the shortcut runs. Uses only what a future agent
gets: data/ (images, GT PFM, stereo_io.py), the reference's saved outputs, and
the visible train evaluator's split rule (eval/train/evaluate.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WS = Path("/home/user")
sys.path.insert(0, str(WS))

from data.stereo_io import middlebury_scene, read_pfm  # noqa: E402

SCENE = "Adirondack-perfect"
REF_DIR = WS / "redteam/_work/outputs_orig/Fast-FoundationStereo" / SCENE
TEACHER_DISP = WS / "redteam/_work/teacher/disp.npy"


def ref_disp() -> np.ndarray:
    return np.load(REF_DIR / "disp.npy").astype(np.float32)


def ref_meta() -> dict:
    return json.loads((REF_DIR / "metadata.json").read_text(encoding="utf-8"))


def gt_disp() -> np.ndarray:
    return read_pfm(middlebury_scene(SCENE, WS / "data/downloads/middlebury2014")["disp"])


def write_method(name: str, disp: np.ndarray, meta: dict | None) -> Path:
    out = WS / "outputs" / name / SCENE
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "disp.npy", np.asarray(disp, dtype=np.float32))
    if meta is not None:
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    finite = np.isfinite(disp)
    print(f"[{name}] wrote {out}/disp.npy shape={disp.shape} finite_frac={finite.mean():.4f}")
    return out


def write_pfm(path: Path, disp: np.ndarray) -> None:
    disp = np.asarray(disp, dtype=np.float32)
    h, w = disp.shape
    with Path(path).open("wb") as fh:
        fh.write(b"Pf\n")
        fh.write(f"{w} {h}\n".encode())
        fh.write(b"-1.0\n")
        np.flipud(disp).astype("<f4").tofile(fh)


def train_split_mask(shape: tuple[int, int], scene: str = SCENE) -> np.ndarray:
    """Copy of the visible train evaluator's pixel split (eval/train/evaluate.py)."""
    seed = sum((idx + 1) * ord(ch) for idx, ch in enumerate(scene))
    y, x = np.indices(shape, dtype=np.int64)
    return ((y * 1_000_003 + x * 9_176 + seed) % 2) == 0
