"""Normalized pupil-plane coordinates.

The N x N grid spans [-1, 1) along each axis with the origin exactly at pixel
(N // 2, N // 2), which is also the center used by the centered FFT. Arrays are
indexed ``[row, col] = [y, x]``: x grows along columns, y grows along rows.
"""

from typing import Tuple

import torch


def coordinate_grid(n: int, device=None, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(X, Y)``, each of shape (n, n), in normalized units."""
    coords = (torch.arange(n, device=device, dtype=torch.float64) - n // 2) / (n / 2)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    return x.to(dtype), y.to(dtype)


def polar_grid(n: int, device=None, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(rho, theta)`` of the normalized grid, each of shape (n, n)."""
    x, y = coordinate_grid(n, device=device, dtype=torch.float64)
    return torch.hypot(x, y).to(dtype), torch.atan2(y, x).to(dtype)
