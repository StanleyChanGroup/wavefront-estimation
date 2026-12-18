"""Centered 2-D Fourier transforms (zero frequency at index N // 2)."""

import torch

_DIMS = (-2, -1)


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered 2-D FFT over the last two dimensions."""
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=_DIMS), dim=_DIMS), dim=_DIMS)


def ifft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered 2-D inverse FFT over the last two dimensions."""
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=_DIMS), dim=_DIMS), dim=_DIMS)
