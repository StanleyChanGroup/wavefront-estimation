"""Zernike polynomials in ANSI/OSA ordering.

Index j = 0, 1, 2, ... maps to (n, m) = (0, 0), (1, -1), (1, 1), (2, -2), (2, 0), ...
Even modes (m >= 0) use cos(m theta), odd modes (m < 0) use sin(|m| theta).

The polynomials are evaluated on the whole grid (they are not truncated at the
unit disk); ``radius`` only sets the spatial scale. They are later restricted to
the pupil and orthonormalized there (see :mod:`wavefront_estimation.optics.basis`).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from .grid import polar_grid


def ansi_to_nm(j: int) -> Tuple[int, int]:
    """Convert an ANSI/OSA single index to the radial/azimuthal orders (n, m)."""
    n = int(math.ceil((-3 + math.sqrt(9 + 8 * j)) / 2))
    m = 2 * j - n * (n + 2)
    return n, m


def zernike_radial(n: int, m: int, rho: torch.Tensor) -> torch.Tensor:
    """Radial polynomial R_n^|m|(rho)."""
    m = abs(m)
    out = torch.zeros_like(rho)
    for s in range((n - m) // 2 + 1):
        c = (-1) ** s * math.factorial(n - s) / (
            math.factorial(s) * math.factorial((n + m) // 2 - s) * math.factorial((n - m) // 2 - s)
        )
        out = out + c * rho ** (n - 2 * s)
    return out


def zernike_polynomials(n_grid: int, num_modes: int, radius: float, normalized: bool = False) -> torch.Tensor:
    """Return the first ``num_modes`` Zernike polynomials, shape (num_modes, n_grid, n_grid)."""
    rho, theta = polar_grid(n_grid, dtype=torch.float64)
    rho = rho / radius
    modes = []
    for j in range(num_modes):
        n, m = ansi_to_nm(j)
        z = zernike_radial(n, m, rho)
        z = z * (torch.cos(m * theta) if m >= 0 else torch.sin(-m * theta))
        if normalized:
            z = z * math.sqrt((2 if m != 0 else 1) * (n + 1))
        modes.append(z)
    return torch.stack(modes).float()
