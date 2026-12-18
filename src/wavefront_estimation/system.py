"""The optical system: everything derived from the ``system`` block of a config."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

import torch

from .optics import center_crop, compute_psf, make_pupil, orthonormalize_over_pupil, zernike_polynomials


@dataclass
class OpticalSystem:
    """Pupil, phase bases and forward model on an N x N grid.

    Attributes:
        grid_size: N.
        crop_size: side of the central PSF window fed to the networks.
        pupil: (N, N) binary mask.
        zernike: (M, N, N) Zernike polynomials (not masked).
        xi: (M, N, N) basis orthonormal over the pupil (zero outside it).
        zernike_to_xi: (M, M) matrix R with ``alpha = c @ R.T`` (c: Zernike coeffs, alpha: xi coeffs).
        config: the dictionary the system was built from.
    """

    grid_size: int
    crop_size: int
    pupil: torch.Tensor
    zernike: torch.Tensor
    xi: torch.Tensor
    zernike_to_xi: torch.Tensor
    config: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Mapping) -> "OpticalSystem":
        """Build from a ``system`` config block (or a full config containing one)."""
        if "system" in cfg:
            cfg = cfg["system"]
        n = int(cfg["grid_size"])
        crop = int(cfg.get("crop_size", n))
        pupil = make_pupil(cfg["pupil"], n)
        zcfg = cfg.get("zernike", {})
        zernike = zernike_polynomials(
            n, int(zcfg.get("num_modes", 21)), float(zcfg.get("radius", 1.0)), bool(zcfg.get("normalized", False))
        )
        xi, r = orthonormalize_over_pupil(zernike, pupil)
        return cls(n, crop, pupil, zernike, xi, r, dict(cfg))

    # ------------------------------------------------------------------ basics
    def to(self, device) -> "OpticalSystem":
        return replace(
            self,
            pupil=self.pupil.to(device),
            zernike=self.zernike.to(device),
            xi=self.xi.to(device),
            zernike_to_xi=self.zernike_to_xi.to(device),
        )

    @property
    def device(self) -> torch.device:
        return self.pupil.device

    @property
    def mask(self) -> torch.Tensor:
        """Boolean pupil support."""
        return self.pupil > 0.5

    @property
    def num_modes(self) -> int:
        return self.xi.shape[0]

    @property
    def num_pupil_pixels(self) -> int:
        return int(self.mask.sum())

    # -------------------------------------------------------- phase conversions
    def xi_from_zernike(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Zernike coefficients (B, M) -> xi coefficients (B, M)."""
        return coeffs @ self.zernike_to_xi.T

    def phase_from_xi(self, alpha: torch.Tensor) -> torch.Tensor:
        """xi coefficients (B, M) -> phase (B, N, N), zero outside the pupil."""
        return torch.einsum("bm,mxy->bxy", alpha, self.xi)

    def xi_from_phase(self, phase: torch.Tensor) -> torch.Tensor:
        """Least-squares xi coefficients of a phase (B, N, N) over the pupil."""
        return torch.einsum("bxy,mxy->bm", phase, self.xi)

    def pupil_values(self, phase: torch.Tensor) -> torch.Tensor:
        """Phase (B, N, N) -> values on the pupil pixels (B, P)."""
        return phase[..., self.mask]

    def phase_from_pupil_values(self, values: torch.Tensor) -> torch.Tensor:
        """Values on the pupil pixels (B, P) -> phase (B, N, N), zero outside the pupil."""
        phase = values.new_zeros(values.shape[:-1] + (self.grid_size, self.grid_size))
        phase[..., self.mask] = values
        return phase

    def remove_piston(self, phase: torch.Tensor) -> torch.Tensor:
        """Subtract the mean phase over the pupil (piston does not change the PSF)."""
        mean = (phase * self.pupil).sum(dim=(-2, -1), keepdim=True) / self.pupil.sum()
        return (phase - mean) * self.pupil

    # ------------------------------------------------------------ forward model
    def psf(self, phase: torch.Tensor) -> torch.Tensor:
        """Unit-sum PSF (B, N, N) of a phase (B, N, N)."""
        return compute_psf(self.pupil, phase)

    def crop(self, image: torch.Tensor) -> torch.Tensor:
        """Central crop_size x crop_size window."""
        return center_crop(image, self.crop_size)

    def diffraction_limited_psf(self) -> torch.Tensor:
        return compute_psf(self.pupil, torch.zeros_like(self.pupil))
