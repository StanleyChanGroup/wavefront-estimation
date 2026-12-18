"""Measurement noise: y_noisy = max(y + n, 0) with n ~ N(0, sigma^2 I) (Sec. V-A of the paper)."""

from __future__ import annotations

from typing import Optional, Union

import torch


def add_gaussian_noise(
    psf: torch.Tensor,
    sigma: Union[float, torch.Tensor],
    generator: Optional[torch.Generator] = None,
    clip: bool = True,
) -> torch.Tensor:
    """Add i.i.d. Gaussian noise with per-pixel std ``sigma`` and clip negatives.

    ``sigma`` may be a float or a tensor broadcastable to ``psf`` (e.g. shape (B, 1, 1)
    for a per-sample noise level). If a ``generator`` is given, the noise is drawn on
    the generator's device and moved to ``psf.device`` (reproducible across devices).
    """
    if isinstance(sigma, (int, float)) and sigma == 0:
        return psf
    if generator is not None:
        noise = torch.randn(psf.shape, generator=generator, device=generator.device, dtype=psf.dtype).to(psf.device)
    else:
        noise = torch.randn_like(psf)
    noisy = psf + sigma * noise
    return noisy.clamp_min(0) if clip else noisy


def snr_db(clean: torch.Tensor, noisy: torch.Tensor, signal_crop: Optional[int] = None) -> torch.Tensor:
    """Per-sample SNR in dB: mean(clean^2) / mean((noisy - clean)^2).

    If ``signal_crop`` is given, the signal power is measured over the central crop only
    (the paper reports SNR over the 60 x 60 crop and over the full grid).
    """
    from .psf import center_crop

    signal = clean if signal_crop is None else center_crop(clean, signal_crop)
    p_signal = signal.square().mean(dim=(-2, -1))
    p_noise = (noisy - clean).square().mean(dim=(-2, -1))
    return 10 * torch.log10(p_signal / p_noise)
