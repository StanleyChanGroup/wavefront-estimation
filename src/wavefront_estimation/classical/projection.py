"""Alternating-projection baselines: Gerchberg-Saxton [3] and Fienup's HIO [4].

Both are batched over the leading dimension and run on whatever device the PSF is on.
They return the estimated phase (wrapped to (-pi, pi]) inside the pupil.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from ..optics import fft2c, ifft2c


def _uniform(shape, generator: Optional[torch.Generator], device) -> torch.Tensor:
    if generator is None:
        return torch.rand(shape, device=device)
    return torch.rand(shape, generator=generator, device=generator.device).to(device)


@torch.no_grad()
def gerchberg_saxton(
    psf: torch.Tensor,
    pupil: torch.Tensor,
    iterations: int = 500,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Gerchberg-Saxton: alternate between the Fourier-magnitude and pupil-amplitude constraints.

    Args:
        psf: (B, N, N) measured PSF (intensity).
        pupil: (N, N) known pupil amplitude.
    """
    amplitude = psf.clamp_min(0).sqrt()
    pupil = pupil.to(psf)
    field = amplitude * torch.exp(1j * (_uniform(psf.shape, generator, psf.device) - 0.5))
    pupil_field = None
    for _ in range(iterations):
        pupil_field = pupil * torch.exp(1j * torch.angle(ifft2c(field)))
        field = amplitude * torch.exp(1j * torch.angle(fft2c(pupil_field)))
    return torch.angle(pupil_field) * pupil


@torch.no_grad()
def hybrid_input_output(
    psf: torch.Tensor,
    pupil: torch.Tensor,
    iterations: int = 500,
    beta: float = 0.5,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fienup's Hybrid Input-Output with a support constraint (the known pupil).

    Inside the support the Fourier-consistent estimate is kept; outside it the
    estimate is pushed towards zero with feedback ``g - beta * g'``.
    """
    amplitude = psf.clamp_min(0).sqrt()
    pupil = pupil.to(psf)
    support = pupil > 0.5
    g = pupil * torch.exp(1j * (_uniform(psf.shape, generator, psf.device) * 2 * math.pi - math.pi))
    for _ in range(iterations):
        g_prime = ifft2c(amplitude * torch.exp(1j * torch.angle(fft2c(g))))
        g = torch.where(support, g_prime, g - beta * g_prime)
    return torch.angle(g) * pupil
