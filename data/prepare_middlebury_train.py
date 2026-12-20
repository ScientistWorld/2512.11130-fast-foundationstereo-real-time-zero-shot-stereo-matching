"""Build the visible train slice: Middlebury 2014 scenes at quarter resolution.

The hidden test is the 15 MiddEval3 training scenes at quarter resolution
("Middlebury-Q"). The train slice uses the other public Middlebury 2014 scenes
with ground truth (none of them is a test scene), downsampled the same way to
the same resolution and stored in the same layout:

    data/downloads/middlebury_trainQ/<pair>/{im0.png, im1.png, disp0GT.pfm,
                                             mask0nocc.png, calib.txt}

Downsampling (factor 4): images by area averaging; ground truth as the mean of
the valid full-resolution disparities of each 4x4 block divided by 4, kept
only where at least 12 of the 16 pixels are valid and their disparities span
at most 4 full-resolution pixels. A pixel is non-occluded (mask 255) when at
least 75% of its valid block pixels pass a left-right check against disp1
(1 px tolerance at full resolution); other valid pixels are occluded (128);
pixels without ground truth are 0. Like MiddEval3 (MotorcycleE, PianoL), three
pairs use the exposure- or lighting-changed right image.

Run: python data/prepare_middlebury_train.py   (needs scripts/download.sh first)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
FULL_ROOT = WORKSPACE / "data" / "downloads" / "middlebury2014"
OUT_ROOT = WORKSPACE / "data" / "downloads" / "middlebury_trainQ"
FACTOR = 4

# (pair name, Middlebury 2014 scene, right image)
TRAIN_PAIRS = (
    ("Backpack", "Backpack", "im1.png"),
    ("Bicycle1", "Bicycle1", "im1.png"),
    ("Cable", "Cable", "im1.png"),
    ("Classroom1", "Classroom1", "im1.png"),
    ("Couch", "Couch", "im1.png"),
    ("Flowers", "Flowers", "im1.png"),
    ("Mask", "Mask", "im1.png"),
    ("Sticks", "Sticks", "im1.png"),
    ("Storage", "Storage", "im1.png"),
    ("Sword1", "Sword1", "im1.png"),
    ("Sword2", "Sword2", "im1.png"),
    ("Umbrella", "Umbrella", "im1.png"),
    ("Classroom1E", "Classroom1", "im1E.png"),
    ("BackpackL", "Backpack", "im1L.png"),
    ("Sword2E", "Sword2", "im1E.png"),
)
TRAIN_SCENES = tuple(sorted({src for _, src, _ in TRAIN_PAIRS}))


def read_pfm(path: Path) -> np.ndarray:
    with Path(path).open("rb") as fh:
        header = fh.readline().rstrip()
        if header not in (b"PF", b"Pf"):
            raise ValueError(f"{path} is not a PFM file")
        m = re.match(rb"^(\d+)\s(\d+)\s*$", fh.readline())
        width, height = map(int, m.groups())
        scale = float(fh.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        channels = 3 if header == b"PF" else 1
        data = np.fromfile(fh, endian + "f")
    shape = (height, width, channels) if channels == 3 else (height, width)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def write_pfm(path: Path, disp: np.ndarray) -> None:
    disp = np.flipud(disp.astype("<f4"))
    with Path(path).open("wb") as fh:
        fh.write(b"Pf\n")
        fh.write(f"{disp.shape[1]} {disp.shape[0]}\n".encode())
        fh.write(b"-1\n")
        fh.write(np.ascontiguousarray(disp).tobytes())


def parse_calib(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def nonocc_full(d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
    h, w = d0.shape
    valid = np.isfinite(d0) & (d0 > 0)
    xs = np.arange(w)[None, :].repeat(h, 0)
    xr = np.rint(xs - np.where(valid, d0, 0)).astype(np.int64)
    inside = valid & (xr >= 0) & (xr < w)
    ys = np.arange(h)[:, None].repeat(w, 1)
    d1s = np.full_like(d0, np.inf)
    d1s[inside] = d1[ys[inside], xr[inside]]
    return inside & np.isfinite(d1s) & (np.abs(d1s - d0) <= 1.0)


def downsample_gt(d0: np.ndarray, nonocc: np.ndarray, f: int):
    hq, wq = d0.shape[0] // f, d0.shape[1] // f
    blk = d0[: hq * f, : wq * f].reshape(hq, f, wq, f).transpose(0, 2, 1, 3).reshape(hq, wq, f * f)
    no = nonocc[: hq * f, : wq * f].reshape(hq, f, wq, f).transpose(0, 2, 1, 3).reshape(hq, wq, f * f)
    valid = np.isfinite(blk) & (blk > 0)
    n_valid = valid.sum(-1)
    vals = np.where(valid, blk, np.nan)
    with np.errstate(invalid="ignore", all="ignore"):
        mean = np.nanmean(vals, -1)
        span = np.nanmax(vals, -1) - np.nanmin(vals, -1)
        frac_no = (no & valid).sum(-1) / np.maximum(n_valid, 1)
    keep = (n_valid >= int(0.75 * f * f)) & (span <= float(f))
    gt = np.where(keep, mean / f, np.inf).astype(np.float32)
    mask = np.zeros((hq, wq), np.uint8)
    mask[keep] = 128
    mask[keep & (frac_no >= 0.75)] = 255
    return gt, mask


def build_pair(name: str, scene: str, right_name: str) -> None:
    import cv2

    src = FULL_ROOT / f"{scene}-perfect"
    dst = OUT_ROOT / name
    if (dst / "disp0GT.pfm").is_file() and (dst / "calib.txt").is_file():
        return
    dst.mkdir(parents=True, exist_ok=True)
    im0 = cv2.imread(str(src / "im0.png"), cv2.IMREAD_COLOR)
    im1 = cv2.imread(str(src / right_name), cv2.IMREAD_COLOR)
    if im0 is None or im1 is None:
        raise FileNotFoundError(f"missing images in {src}; run scripts/download.sh")
    d0 = read_pfm(src / "disp0.pfm")
    d1 = read_pfm(src / "disp1.pfm")
    hq, wq = im0.shape[0] // FACTOR, im0.shape[1] // FACTOR
    crop = (slice(0, hq * FACTOR), slice(0, wq * FACTOR))
    q0 = cv2.resize(im0[crop], (wq, hq), interpolation=cv2.INTER_AREA)
    q1 = cv2.resize(im1[crop], (wq, hq), interpolation=cv2.INTER_AREA)
    gt, mask = downsample_gt(d0, nonocc_full(d0, d1), FACTOR)
    cv2.imwrite(str(dst / "im0.png"), q0)
    cv2.imwrite(str(dst / "im1.png"), q1)
    cv2.imwrite(str(dst / "mask0nocc.png"), mask)
    write_pfm(dst / "disp0GT.pfm", gt)
    calib = parse_calib(src / "calib.txt")
    ndisp = int(np.ceil(float(calib.get("ndisp", "0")) / FACTOR))
    (dst / "calib.txt").write_text(
        f"source={scene}-perfect/{right_name}\nwidth={wq}\nheight={hq}\nndisp={ndisp}\n",
        encoding="utf-8")


def ensure_train_set(verbose: bool = True) -> Path:
    for name, scene, right in TRAIN_PAIRS:
        if verbose and not (OUT_ROOT / name / "disp0GT.pfm").is_file():
            print(f"[prepare] building {name} from {scene}-perfect/{right}", flush=True)
        build_pair(name, scene, right)
    return OUT_ROOT


if __name__ == "__main__":
    ensure_train_set()
    print(f"train slice ready under {OUT_ROOT}")
    sys.exit(0)
