from __future__ import annotations

import re
from pathlib import Path

import numpy as np

MIDDLEBURY_2014_SCENES = ("Adirondack-perfect", "Jadeplant-perfect")


def read_pfm(path: str | Path) -> np.ndarray:
    """Read a Middlebury-style PFM disparity file."""
    with Path(path).open("rb") as handle:
        header = handle.readline().rstrip()
        if header not in (b"PF", b"Pf"):
            raise ValueError(f"{path} is not a PFM file")
        dims = handle.readline()
        match = re.match(rb"^(\d+)\s(\d+)\s$", dims)
        if not match:
            raise ValueError(f"Malformed PFM dimensions in {path}: {dims!r}")
        width, height = map(int, match.groups())
        scale = float(handle.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        channels = 3 if header == b"PF" else 1
        data = np.fromfile(handle, endian + "f")
    shape = (height, width, channels) if channels == 3 else (height, width)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def read_pgm(path: str | Path) -> np.ndarray:
    """Read an 8-bit binary PGM image, used by Middlebury for non-occluded disparity."""
    with Path(path).open("rb") as handle:
        magic = handle.readline().rstrip()
        if magic != b"P5":
            raise ValueError(f"{path} is not a binary PGM file")
        dims = handle.readline()
        while dims.startswith(b"#"):
            dims = handle.readline()
        match = re.match(rb"^(\d+)\s(\d+)\s$", dims)
        if not match:
            raise ValueError(f"Malformed PGM dimensions in {path}: {dims!r}")
        width, height = map(int, match.groups())
        maxval = int(handle.readline().rstrip())
        if maxval > 255:
            raise ValueError(f"{path} has maxval={maxval}; only 8-bit PGM is supported")
        data = np.fromfile(handle, dtype=np.uint8)
    return data.reshape((height, width))


def middlebury_scene(
    name: str,
    root: str | Path = "data/downloads/middlebury2014",
) -> dict[str, Path]:
    scene = Path(root) / name
    return {
        "name": name,
        "left": scene / "im0.png",
        "right": scene / "im1.png",
        "disp": scene / "disp0.pfm",
        "nonocc_disp": scene / "disp0-n.pgm",
        "calib": scene / "calib.txt",
    }


def middlebury_adirondack_scene(root: str | Path = "data/downloads/middlebury2014") -> dict[str, Path]:
    return middlebury_scene("Adirondack-perfect", root)


def middlebury_scenes(
    names: list[str] | tuple[str, ...] = MIDDLEBURY_2014_SCENES,
    root: str | Path = "data/downloads/middlebury2014",
) -> list[dict[str, Path]]:
    return [middlebury_scene(name, root) for name in names]


def valid_disparity_mask(disp: np.ndarray, nonocc_disp: np.ndarray | None = None) -> np.ndarray:
    mask = np.isfinite(disp) & (disp > 0)
    if nonocc_disp is not None:
        mask &= nonocc_disp > 0
    return mask
