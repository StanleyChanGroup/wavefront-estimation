"""Common interface of the learned wavefront estimators."""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_mlp(in_dim: int, hidden_dim: int, num_layers: int, out_dim: int) -> nn.Sequential:
    """``num_layers`` blocks of [Linear -> ReLU -> LayerNorm], then a linear output layer."""
    layers: List[nn.Module] = []
    dim = in_dim
    for _ in range(num_layers):
        layers += [nn.Linear(dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim)]
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class WavefrontEstimator(nn.Module):
    """PSF -> wavefront network.

    Every estimator carries its own pupil and xi basis as buffers, so a saved
    checkpoint is self-contained. Inputs may be full N x N PSFs or central
    crop_size x crop_size crops, with or without a batch dimension; they are
    cropped and L2-normalized internally, so the absolute intensity scale of
    the measurement does not matter.

    Subclasses set ``output_type`` to ``"xi"`` (predict xi coefficients) or
    ``"phase"`` (predict the phase at every pupil pixel) and implement ``forward``.
    """

    name = "base"
    output_type = "xi"

    def __init__(self, pupil: torch.Tensor, xi: torch.Tensor, crop_size: int):
        super().__init__()
        self.register_buffer("pupil", pupil.detach().clone().float())
        self.register_buffer("xi", xi.detach().clone().float())
        self.crop_size = int(crop_size)
        self.grid_size = int(pupil.shape[-1])
        self.num_modes = int(xi.shape[0])
        self.num_pupil_pixels = int((pupil > 0.5).sum())
        # xi coefficients are predicted in units of alpha / sqrt(P): the RMS phase (rad) each mode
        # contributes over the pupil. This keeps targets O(1) and makes the MSE a phase error.
        self.coeff_scale = math.sqrt(self.num_pupil_pixels)

    # Hyper-parameters needed to rebuild the model (saved in checkpoints).
    def hparams(self) -> dict:
        return {"crop_size": self.crop_size}

    @property
    def mask(self) -> torch.Tensor:
        return self.pupil > 0.5

    # ---------------------------------------------------------------- inputs
    def preprocess(self, psf: torch.Tensor) -> torch.Tensor:
        """(B, H, W) or (H, W) PSF -> (B, crop_size**2) unit-norm vectors."""
        psf = psf.to(self.pupil.device, torch.float32)
        if psf.dim() == 2:
            psf = psf.unsqueeze(0)
        size = psf.shape[-1]
        if size != self.crop_size:
            if size < self.crop_size:
                raise ValueError(f"PSF is {size} px wide but the model needs at least {self.crop_size}")
            top = psf.shape[-2] // 2 - self.crop_size // 2
            left = size // 2 - self.crop_size // 2
            psf = psf[..., top : top + self.crop_size, left : left + self.crop_size]
        return F.normalize(psf.reshape(psf.shape[0], -1), dim=-1)

    def setup(self, train_psf_crops: torch.Tensor) -> None:
        """Hook called once on the clean training PSFs before training (e.g. to fit a PSF basis)."""

    # --------------------------------------------------------------- outputs
    def forward(self, psf: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def target_from_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        """Training target (network output space) for ground-truth xi coefficients."""
        if self.output_type == "xi":
            return alpha / self.coeff_scale
        return alpha @ self.xi[:, self.mask]  # phase on the pupil pixels

    def coefficients_from_output(self, out: torch.Tensor) -> torch.Tensor:
        """Network output -> xi coefficients (B, M)."""
        if self.output_type == "xi":
            return out * self.coeff_scale
        return out @ self.xi[:, self.mask].T  # projection onto the orthonormal basis

    def phase_from_output(self, out: torch.Tensor) -> torch.Tensor:
        """Network output -> (B, N, N) phase map (zero outside the pupil)."""
        if self.output_type == "xi":
            return torch.einsum("bm,mxy->bxy", self.coefficients_from_output(out), self.xi)
        phase = out.new_zeros(out.shape[0], self.grid_size, self.grid_size)
        phase[:, self.mask] = out
        return phase

    @torch.no_grad()
    def predict_phase(self, psf: torch.Tensor) -> torch.Tensor:
        """Estimate the (B, N, N) wavefront phase from PSF measurements."""
        return self.phase_from_output(self(psf))

    @torch.no_grad()
    def predict_coefficients(self, psf: torch.Tensor) -> torch.Tensor:
        """Estimate the xi coefficients (B, M) of the wavefront."""
        return self.coefficients_from_output(self(psf))
