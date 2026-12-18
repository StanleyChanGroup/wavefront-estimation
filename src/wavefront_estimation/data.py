"""Datasets of (PSF, wavefront) pairs.

A :class:`WavefrontDataset` stores, for every sample, the xi coefficients ``alpha``
of the (piston-free) wavefront and the clean central PSF crop. Phases and full
PSFs can always be recomputed exactly from ``alpha`` with the optical system,
which keeps the cached files small (about 360 MB for 25k samples).

Simulation (Sec. V-A): Zernike coefficients ~ U(-r, r) (piston/tip/tilt set to 0),
phase = sum_j c_j Z_j restricted to the pupil, PSF = |F(p e^{j phi})|^2 / sum.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import torch

from .config import config_hash
from .system import OpticalSystem

SPLITS = ("train", "val", "test")


@dataclass
class WavefrontDataset:
    alpha: torch.Tensor  # (L, M) xi coefficients of the true wavefront
    psf_crop: torch.Tensor  # (L, c, c) clean PSF, central crop (unit sum over the full grid if simulated)

    def __len__(self) -> int:
        return self.alpha.shape[0]

    def to(self, device) -> "WavefrontDataset":
        return WavefrontDataset(self.alpha.to(device), self.psf_crop.to(device))

    def subset(self, n: int) -> "WavefrontDataset":
        return WavefrontDataset(self.alpha[:n], self.psf_crop[:n])

    def save(self, path: str | Path, meta: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"alpha": self.alpha.cpu(), "psf_crop": self.psf_crop.cpu(), "meta": json.dumps(meta or {})}, path)

    @classmethod
    def load(cls, path: str | Path) -> "WavefrontDataset":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        return cls(blob["alpha"], blob["psf_crop"])


@torch.no_grad()
def simulate_alpha(system: OpticalSystem, num: int, coeff_range: float, zero_modes, seed: int) -> torch.Tensor:
    """Random wavefronts as xi coefficients (B, M), piston removed."""
    gen = torch.Generator().manual_seed(int(seed))
    coeffs = (torch.rand(num, system.num_modes, generator=gen) * 2 - 1) * coeff_range
    coeffs[:, list(zero_modes or [])] = 0.0
    alpha = system.xi_from_zernike(coeffs.to(system.device))
    # xi_0 is the normalized pupil indicator, so alpha_0 is the piston: set it to zero
    # (Sec. III-F assumes a zero-mean phase; piston does not change the PSF).
    alpha[:, 0] = 0.0
    return alpha


@torch.no_grad()
def render_psfs(system: OpticalSystem, alpha: torch.Tensor, crop: bool = True, chunk: int = 1024) -> torch.Tensor:
    """Clean PSFs of xi coefficients ``alpha`` (B, M); cropped to crop_size unless ``crop=False``."""
    out = []
    for start in range(0, alpha.shape[0], chunk):
        psf = system.psf(system.phase_from_xi(alpha[start : start + chunk].to(system.device)))
        out.append(system.crop(psf) if crop else psf)
    return torch.cat(out)


def simulate_dataset(
    system: OpticalSystem, num: int, coeff_range: float = 2.0, zero_modes=(0, 1, 2), seed: int = 0
) -> WavefrontDataset:
    alpha = simulate_alpha(system, num, coeff_range, zero_modes, seed)
    return WavefrontDataset(alpha, render_psfs(system, alpha))


def dataset_from_arrays(system: OpticalSystem, psf, phase) -> WavefrontDataset:
    """Build a dataset from your own measurements.

    Args:
        psf: (L, H, W) PSFs, either full N x N or already cropped to crop_size.
            Intensity scale does not matter for the networks (inputs are normalized).
        phase: (L, N, N) ground-truth phase in radians on the same grid as the pupil.
            It is projected onto the xi basis (least squares over the pupil).
    """
    psf = torch.as_tensor(np.asarray(psf), dtype=torch.float32)
    phase = torch.as_tensor(np.asarray(phase), dtype=torch.float32).to(system.device)
    if psf.shape[-1] == system.grid_size and system.crop_size != system.grid_size:
        psf = system.crop(psf)
    if psf.shape[-2:] != (system.crop_size, system.crop_size):
        raise ValueError(f"PSFs must be {system.grid_size} or {system.crop_size} pixels wide, got {tuple(psf.shape)}")
    alpha = system.xi_from_phase(system.remove_piston(phase))
    return WavefrontDataset(alpha.cpu(), psf.contiguous())


def load_arrays_file(path: str | Path):
    """Load ``psf`` and ``phase`` arrays from a ``.npz`` or ``.pt`` file."""
    path = Path(path)
    if path.suffix == ".npz":
        blob = np.load(path)
    else:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    if "psf" not in blob or "phase" not in blob:
        raise KeyError(f"{path} must contain the arrays 'psf' and 'phase'")
    return blob["psf"], blob["phase"]


def _split_settings(data_cfg: Mapping, split: str):
    seed = int(data_cfg.get("seed", 0)) + SPLITS.index(split)
    return int(data_cfg[f"num_{split}"]), seed


def get_dataset(cfg: Mapping, split: str, system: Optional[OpticalSystem] = None, verbose: bool = True) -> WavefrontDataset:
    """Return the ``split`` dataset described by a full config.

    Uses ``data.<split>_file`` if given; otherwise simulates (seeded, so every run and
    every method sees exactly the same samples) and caches the result in ``data.cache_dir``.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    data_cfg = cfg["data"]
    system = system or OpticalSystem.from_config(cfg)

    external = data_cfg.get(f"{split}_file")
    if external:
        if verbose:
            print(f"[data] loading {split} set from {external}")
        return dataset_from_arrays(system, *load_arrays_file(external))

    num, seed = _split_settings(data_cfg, split)
    key = {
        "system": cfg["system"],
        "coeff_range": data_cfg.get("coeff_range", 2.0),
        "zero_modes": data_cfg.get("zero_modes", [0, 1, 2]),
        "num": num,
        "seed": seed,
        "version": 1,
    }
    cache_dir = data_cfg.get("cache_dir")
    cache = Path(cache_dir) / f"{cfg.get('name', 'data')}_{split}_{config_hash(key)}.pt" if cache_dir else None
    if cache is not None and cache.exists():
        if verbose:
            print(f"[data] loading cached {split} set ({num} samples) from {cache}")
        return WavefrontDataset.load(cache)

    if verbose:
        print(f"[data] simulating {split} set: {num} samples (seed {seed})")
    ds = simulate_dataset(system, num, key["coeff_range"], key["zero_modes"], seed)
    ds = WavefrontDataset(ds.alpha.cpu(), ds.psf_crop.cpu())
    if cache is not None:
        ds.save(cache, meta=key)
        if verbose:
            print(f"[data] cached to {cache}")
    return ds
