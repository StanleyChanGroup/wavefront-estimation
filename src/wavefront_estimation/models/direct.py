"""Direct PSF inversion (Sec. IV-A.1): S2P, MLP-1 and MLP-2."""

from __future__ import annotations

import torch

from .base import WavefrontEstimator, make_mlp


class S2P(WavefrontEstimator):
    """Space-to-Phase transform: PSF basis coefficients beta -> xi coefficients alpha.

    The PSF is written as y = mu + sum_k beta_k zeta_k (Eq. 14), where the PSF
    basis {zeta_k} is the top-K principal components of the (normalized) training
    PSFs. A small MLP then maps beta to alpha.
    """

    name = "s2p"
    output_type = "xi"

    def __init__(
        self,
        pupil: torch.Tensor,
        xi: torch.Tensor,
        crop_size: int = 60,
        psf_basis_size: int = 100,
        hidden_dim: int = 400,
        num_layers: int = 4,
    ):
        super().__init__(pupil, xi, crop_size)
        self.psf_basis_size = int(psf_basis_size)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        d = self.crop_size**2
        self.register_buffer("psf_mean", torch.zeros(d))
        self.register_buffer("psf_basis", torch.zeros(self.psf_basis_size, d))
        self.register_buffer("beta_scale", torch.ones(self.psf_basis_size))
        self.mlp = make_mlp(self.psf_basis_size, self.hidden_dim, self.num_layers, self.num_modes)

    def hparams(self) -> dict:
        return {
            **super().hparams(),
            "psf_basis_size": self.psf_basis_size,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
        }

    @torch.no_grad()
    def setup(self, train_psf_crops: torch.Tensor) -> None:
        """Fit the PSF basis by PCA of the (normalized) clean training PSFs."""
        x = self.preprocess(train_psf_crops).double()
        mean = x.mean(dim=0)
        x = x - mean
        cov = x.T @ x / x.shape[0]
        eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending
        basis = eigvecs[:, -self.psf_basis_size :].flip(-1).T  # (K, d), largest variance first
        self.psf_mean.copy_(mean.float())
        self.psf_basis.copy_(basis.float())
        # Standardize the coefficients so every input of the MLP has unit variance.
        self.beta_scale.copy_(eigvals[-self.psf_basis_size :].flip(-1).clamp_min(1e-20).sqrt().float())

    def psf_coefficients(self, psf: torch.Tensor) -> torch.Tensor:
        """PSF -> beta (B, K)."""
        return (self.preprocess(psf) - self.psf_mean) @ self.psf_basis.T

    def forward(self, psf: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.psf_coefficients(psf) / self.beta_scale)


class MLP1(WavefrontEstimator):
    """MLP-1: PSF crop y -> xi coefficients alpha."""

    name = "mlp1"
    output_type = "xi"

    def __init__(self, pupil, xi, crop_size: int = 60, hidden_dim: int = 400, num_layers: int = 4):
        super().__init__(pupil, xi, crop_size)
        self.hidden_dim, self.num_layers = int(hidden_dim), int(num_layers)
        self.mlp = make_mlp(self.crop_size**2, self.hidden_dim, self.num_layers, self.num_modes)

    def hparams(self) -> dict:
        return {**super().hparams(), "hidden_dim": self.hidden_dim, "num_layers": self.num_layers}

    def forward(self, psf: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.preprocess(psf))


class MLP2(WavefrontEstimator):
    """MLP-2: PSF crop y -> phase phi at every pupil pixel."""

    name = "mlp2"
    output_type = "phase"

    def __init__(self, pupil, xi, crop_size: int = 60, hidden_dim: int = 400, num_layers: int = 4):
        super().__init__(pupil, xi, crop_size)
        self.hidden_dim, self.num_layers = int(hidden_dim), int(num_layers)
        self.mlp = make_mlp(self.crop_size**2, self.hidden_dim, self.num_layers, self.num_pupil_pixels)

    def hparams(self) -> dict:
        return {**super().hparams(), "hidden_dim": self.hidden_dim, "num_layers": self.num_layers}

    def forward(self, psf: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.preprocess(psf))
