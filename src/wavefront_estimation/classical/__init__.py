"""Iterative (per-measurement) baselines of Table I."""

from typing import Callable, Dict, Optional

import torch

from .projection import gerchberg_saxton, hybrid_input_output
from .xi_inr import BatchedINR, xi_encoded_inr

DISPLAY_NAMES = {
    "gs": "Gerchberg-Saxton",
    "hio": "HIO",
    "xi_inr": "xi-Encoded INR",
}


def run_classical(
    name: str, psf: torch.Tensor, system, generator: Optional[torch.Generator] = None, **kwargs
) -> torch.Tensor:
    """Run baseline ``name`` ("gs", "hio" or "xi_inr") on full N x N PSFs (B, N, N)."""
    if name == "gs":
        return gerchberg_saxton(psf, system.pupil, generator=generator, **kwargs)
    if name == "hio":
        return hybrid_input_output(psf, system.pupil, generator=generator, **kwargs)
    if name == "xi_inr":
        return xi_encoded_inr(psf, system.pupil, system.xi, generator=generator, **kwargs)
    raise KeyError(f"Unknown classical method '{name}'. Available: {sorted(DISPLAY_NAMES)}")


__all__ = [
    "BatchedINR",
    "DISPLAY_NAMES",
    "gerchberg_saxton",
    "hybrid_input_output",
    "run_classical",
    "xi_encoded_inr",
]
