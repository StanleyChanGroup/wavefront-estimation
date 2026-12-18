"""Unrolled S2P (Sec. IV-A.2, Algorithm 1)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..optics import center_crop, compute_psf
from .base import WavefrontEstimator, make_mlp


class UnrolledS2P(WavefrontEstimator):
    """K stages; stage 1 maps y0 -> alpha_1, stage k maps [y0, y_{k-1}, alpha_{k-1}] -> alpha_k,
    where y_{k-1} is the PSF rendered from alpha_{k-1} by the (differentiable) forward model.
    The intermediate estimates act as driving signals, as in HIO."""

    name = "unrolled_s2p"
    output_type = "xi"

    def __init__(
        self,
        pupil: torch.Tensor,
        xi: torch.Tensor,
        crop_size: int = 60,
        num_stages: int = 3,
        hidden_dim: int = 400,
        num_layers: int = 3,
    ):
        super().__init__(pupil, xi, crop_size)
        self.num_stages, self.hidden_dim, self.num_layers = int(num_stages), int(hidden_dim), int(num_layers)
        d, m = self.crop_size**2, self.num_modes
        stages = [make_mlp(d, self.hidden_dim, self.num_layers, m)]
        stages += [make_mlp(2 * d + m, self.hidden_dim, self.num_layers, m) for _ in range(self.num_stages - 1)]
        self.stages = nn.ModuleList(stages)

    def hparams(self) -> dict:
        return {
            **super().hparams(),
            "num_stages": self.num_stages,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
        }

    def render(self, out: torch.Tensor) -> torch.Tensor:
        """Stage output -> normalized PSF crop, in the same format as the network input."""
        psf = compute_psf(self.pupil, self.phase_from_output(out))
        return F.normalize(center_crop(psf, self.crop_size).reshape(out.shape[0], -1), dim=-1)

    def forward(self, psf: torch.Tensor) -> torch.Tensor:
        y0 = self.preprocess(psf)
        out = self.stages[0](y0)
        for stage in self.stages[1:]:
            out = stage(torch.cat([y0, self.render(out), out], dim=-1))
        return out
