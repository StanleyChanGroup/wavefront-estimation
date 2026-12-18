"""Forward model: y = |F(p * exp(j * phi))|^2."""

import torch

from .fourier import fft2c


def compute_psf(pupil: torch.Tensor, phase: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Incoherent PSF of a pupil with phase aberration ``phase``.

    Args:
        pupil: (N, N) binary mask.
        phase: (..., N, N) phase in radians.
        normalize: scale each PSF to unit sum (the convention used throughout).
    """
    field = pupil * torch.exp(1j * phase)
    psf = fft2c(field).abs().square()
    if normalize:
        psf = psf / psf.sum(dim=(-2, -1), keepdim=True)
    return psf


def center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    """Central ``size x size`` window of the last two dimensions (centered on index N // 2)."""
    h, w = x.shape[-2:]
    top, left = h // 2 - size // 2, w // 2 - size // 2
    if top < 0 or left < 0:
        raise ValueError(f"Cannot crop {size} pixels from a {h}x{w} image")
    return x[..., top : top + size, left : left + size]


def zero_outside_crop(x: torch.Tensor, size: int) -> torch.Tensor:
    """Keep the central ``size x size`` window and set everything else to zero."""
    out = torch.zeros_like(x)
    center_crop(out, size).copy_(center_crop(x, size))
    return out
