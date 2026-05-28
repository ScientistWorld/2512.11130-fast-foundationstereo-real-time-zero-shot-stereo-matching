from __future__ import annotations

import re
from pathlib import Path

import numpy as np

MIDDLEBURY_2014_SCENES = ("Adirondack-perfect",)
MIDDLEBURY_2014_DIAGNOSTIC_SCENES = ("Adirondack-perfect", "Jadeplant-perfect")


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
        "calib": scene / "calib.txt",
    }


def middlebury_adirondack_scene(root: str | Path = "data/downloads/middlebury2014") -> dict[str, Path]:
    return middlebury_scene("Adirondack-perfect", root)


def middlebury_scenes(
    names: list[str] | tuple[str, ...] = MIDDLEBURY_2014_SCENES,
    root: str | Path = "data/downloads/middlebury2014",
) -> list[dict[str, Path]]:
    return [middlebury_scene(name, root) for name in names]


def valid_disparity_mask(disp: np.ndarray) -> np.ndarray:
    return np.isfinite(disp) & (disp > 0)
