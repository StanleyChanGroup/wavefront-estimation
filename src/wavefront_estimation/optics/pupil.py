"""Binary pupil masks.

A pupil is described by a small dictionary (the ``system.pupil`` block of a config):

    {"type": "polygon", "sides": 3, "radius": 0.4681, "rotation": 0.0}
    {"type": "circle", "radius": 0.3}
    {"type": "file", "path": "my_pupil.npy"}      # any N x N array; > 0.5 is "open"

Regular polygons are given by their circumradius in normalized units (the grid
spans [-1, 1)); ``rotation`` is in degrees and 0 puts a vertex on the +x axis.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .grid import coordinate_grid


def polygon_pupil(n: int, sides: int, radius: float, rotation: float = 0.0) -> torch.Tensor:
    """Regular polygon with ``sides`` vertices and circumradius ``radius``."""
    if sides < 3:
        raise ValueError("A polygon pupil needs at least 3 sides")
    x, y = coordinate_grid(n, dtype=torch.float64)
    apothem = radius * math.cos(math.pi / sides)
    mask = torch.ones(n, n, dtype=torch.bool)
    for k in range(sides):
        # outward normal of the k-th edge (edges sit halfway between vertices)
        angle = math.radians(rotation) + math.pi / sides + 2 * math.pi * k / sides
        mask &= (x * math.cos(angle) + y * math.sin(angle)) < apothem
    return mask.float()


def circular_pupil(n: int, radius: float) -> torch.Tensor:
    """Disk of radius ``radius``."""
    x, y = coordinate_grid(n, dtype=torch.float64)
    return ((x**2 + y**2) < radius**2).float()


def pupil_from_file(path: str | Path, n: int) -> torch.Tensor:
    """Load an N x N pupil from ``.npy``, ``.pt``/``.pth`` or an image file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix in (".pt", ".pth"):
        arr = torch.load(path, map_location="cpu", weights_only=True)
        arr = arr.numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    else:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Reading pupil images requires matplotlib") from exc
        arr = plt.imread(path)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=-1)
        arr = arr / max(float(arr.max()), 1e-12)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape != (n, n):
        raise ValueError(f"Pupil file {path} has shape {arr.shape}, expected ({n}, {n})")
    return torch.from_numpy((arr > 0.5).astype(np.float32))


def make_pupil(spec: Mapping, n: int) -> torch.Tensor:
    """Build a pupil mask of shape (n, n) from a config dictionary."""
    kind = spec.get("type", "polygon")
    if kind == "polygon":
        pupil = polygon_pupil(n, int(spec["sides"]), float(spec["radius"]), float(spec.get("rotation", 0.0)))
    elif kind == "circle":
        pupil = circular_pupil(n, float(spec["radius"]))
    elif kind == "file":
        pupil = pupil_from_file(spec["path"], n)
    else:
        raise ValueError(f"Unknown pupil type '{kind}' (expected polygon, circle or file)")
    if pupil.sum() == 0:
        raise ValueError("The pupil is empty; check its radius")
    return pupil


def is_centrosymmetric(pupil: torch.Tensor) -> bool:
    """True if the pupil equals some circular shift of its point reflection.

    Such pupils violate condition (iii) of Theorem 3: the conjugate-flip
    ambiguity cannot be resolved from a single PSF.
    """
    p = pupil > 0.5
    flipped = torch.flip(p, dims=(-2, -1))
    n0, n1 = p.shape
    # Only shifts that keep the bounding boxes aligned need to be checked.
    rows, cols = torch.nonzero(p, as_tuple=True)
    frows, fcols = torch.nonzero(flipped, as_tuple=True)
    shift = (int(rows.min() - frows.min()) % n0, int(cols.min() - fcols.min()) % n1)
    return bool(torch.equal(torch.roll(flipped, shifts=shift, dims=(-2, -1)), p))
