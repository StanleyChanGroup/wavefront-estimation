"""Evaluation metrics of Table I.

* Phase retrieval: normalized correlation between the PSF of the estimate and the true PSF
  (trivial ambiguities such as the conjugate flip do NOT reduce it).
* Wavefront estimation: Strehl ratio after correcting the true wavefront with the
  estimate (Eq. 12); trivial ambiguities other than a constant offset DO reduce it.
"""

import torch

from .optics import compute_psf


def normalized_correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """<a, b> / (||a|| ||b||) over the last two dimensions."""
    num = (a * b).sum(dim=(-2, -1))
    return num / (a.flatten(-2).norm(dim=-1) * b.flatten(-2).norm(dim=-1))


def strehl_ratio(phase_est: torch.Tensor, phase_true: torch.Tensor, pupil: torch.Tensor) -> torch.Tensor:
    """Strehl ratio of the residual wavefront ``phase_true - phase_est`` (Eq. 12)."""
    residual = (phase_true - phase_est) * pupil
    psf_res = compute_psf(pupil, residual)
    psf_ideal = compute_psf(pupil, torch.zeros_like(pupil))
    return psf_res.amax(dim=(-2, -1)) / psf_ideal.amax()


def phase_rmse(phase_est: torch.Tensor, phase_true: torch.Tensor, pupil: torch.Tensor) -> torch.Tensor:
    """RMS phase error over the pupil after removing the (unobservable) piston."""
    mask = pupil > 0.5
    diff = (phase_true - phase_est)[..., mask]
    diff = diff - diff.mean(dim=-1, keepdim=True)
    return diff.square().mean(dim=-1).sqrt()
