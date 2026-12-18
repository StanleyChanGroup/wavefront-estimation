"""Phase basis that is orthonormal over an arbitrary pupil (the paper's xi functions).

Zernike polynomials are only orthogonal over a disk. Following Sec. IV-A of the
paper, we restrict them to the pupil and orthonormalize them (Gram-Schmidt,
implemented as a QR decomposition for numerical stability).

With ``A`` the (pixels x modes) matrix of pupil-restricted Zernikes and
``A = Q R``, a phase with Zernike coefficients ``c`` has xi coefficients
``alpha = R c``, and ``||phi_1 - phi_2||_pupil = ||alpha_1 - alpha_2||_2``.
"""

from typing import Tuple

import torch


def orthonormalize_over_pupil(functions: torch.Tensor, pupil: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Orthonormalize ``functions`` (M, N, N) over the pupil support.

    Returns:
        xi: (M, N, N) functions, zero outside the pupil, with ``sum(xi_i * xi_j) = delta_ij``.
        r:  (M, M) upper-triangular matrix such that ``alpha = c @ r.T``.
    """
    mask = pupil > 0.5
    a = functions[:, mask].T.double()  # (P, M)
    if a.shape[0] < a.shape[1]:
        raise ValueError("The pupil has fewer pixels than basis functions")
    q, r = torch.linalg.qr(a, mode="reduced")
    # Fix signs so that diag(r) > 0, i.e. xi_j has a positive projection on Z_j (Gram-Schmidt convention).
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1
    q = q * signs
    r = r * signs[:, None]
    if torch.diagonal(r).abs().min() < 1e-8 * torch.diagonal(r).abs().max():
        raise ValueError("Basis functions are (nearly) linearly dependent on this pupil")
    xi = torch.zeros(functions.shape, dtype=torch.float64)
    xi[:, mask] = q.T
    return xi.float(), r.float()
