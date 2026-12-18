"""xi-encoded implicit neural representation (Sec. IV-A.3).

For every pupil pixel n, a small MLP maps the encoding [xi_1[n], ..., xi_M[n]]
to the phase phi[n]. The MLP weights are fitted to one measurement by gradient
descent on || y - |F(p e^{j phi})|^2 ||^2 (Eq. 16 with a non-linear basis).

Each PSF has its own network. To make evaluation on 1000 PSFs practical, B
independent networks are optimized simultaneously with batched matrix products.
Because Adam acts element-wise and the total loss is a sum of per-sample losses,
this is exactly equivalent to optimizing the B networks one at a time.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from ..optics import compute_psf


class BatchedINR(torch.nn.Module):
    """B independent MLPs (M -> hidden -> ... -> 1) evaluated on shared input features."""

    def __init__(self, batch: int, in_dim: int, hidden_dim: int, num_layers: int, generator=None, device=None):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers + [1]
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            bound = 1.0 / math.sqrt(fan_in)  # same as torch.nn.Linear's default initialization
            w = (torch.rand(batch, fan_in, fan_out, generator=generator) * 2 - 1) * bound
            b = (torch.rand(batch, 1, fan_out, generator=generator) * 2 - 1) * bound
            self.weights.append(torch.nn.Parameter(w.to(device)))
            self.biases.append(torch.nn.Parameter(b.to(device)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (P, M) -> (B, P)."""
        h = features.unsqueeze(0).expand(self.weights[0].shape[0], -1, -1)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.weights) - 1:
                h = torch.relu(h)
        return h.squeeze(-1)


def xi_encoded_inr(
    psf: torch.Tensor,
    pupil: torch.Tensor,
    xi: torch.Tensor,
    iterations: int = 300,
    lr: float = 0.08,
    hidden_dim: int = 75,
    num_layers: int = 2,
    batch_size: int = 250,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fit one xi-encoded INR per PSF.

    Args:
        psf: (B, N, N) measured PSFs (unit sum).
        pupil: (N, N) pupil.
        xi: (M, N, N) pupil-orthonormal basis used as the coordinate encoding.

    Returns:
        (B, N, N) estimated phase (zero outside the pupil).
    """
    device = psf.device
    pupil = pupil.to(device)
    mask = pupil > 0.5
    features = xi.to(device)[:, mask].T.contiguous()  # (P, M)
    out = torch.zeros_like(psf)
    for start in range(0, psf.shape[0], batch_size):
        target = psf[start : start + batch_size]
        b = target.shape[0]
        net = BatchedINR(b, features.shape[1], hidden_dim, num_layers, generator=generator, device=device)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(iterations):
            opt.zero_grad(set_to_none=True)
            phase = target.new_zeros(b, *pupil.shape)
            phase[:, mask] = net(features)
            loss_per_sample = (compute_psf(pupil, phase) - target).square().mean(dim=(-2, -1))
            loss_per_sample.sum().backward()
            opt.step()
        with torch.no_grad():
            out[start : start + b, mask] = net(features)
    return out
