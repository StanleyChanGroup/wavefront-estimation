import math

import pytest
import torch

from wavefront_estimation import OpticalSystem, strehl_ratio
from wavefront_estimation.config import apply_overrides, load_config
from wavefront_estimation.data import simulate_alpha
from wavefront_estimation.optics import (
    ansi_to_nm,
    center_crop,
    circular_pupil,
    compute_psf,
    is_centrosymmetric,
    polygon_pupil,
)

from conftest import small_system_config


def point_reflect(x):
    """n -> -n on the FFT-centered grid (even N)."""
    return torch.roll(torch.flip(x, (-2, -1)), (1, 1), (-2, -1))


def test_ansi_ordering():
    assert [ansi_to_nm(j) for j in range(6)] == [(0, 0), (1, -1), (1, 1), (2, -2), (2, 0), (2, 2)]


def test_polygon_area_matches_analytic():
    n, r = 256, 0.5
    for sides in (3, 5, 6):
        area_px = polygon_pupil(n, sides, r).sum().item()
        analytic = 0.5 * sides * r**2 * math.sin(2 * math.pi / sides) * (n / 2) ** 2
        assert abs(area_px - analytic) / analytic < 0.02


def test_centrosymmetry_detection():
    assert is_centrosymmetric(circular_pupil(64, 0.4))
    assert is_centrosymmetric(polygon_pupil(64, 4, 0.5, rotation=45))
    assert not is_centrosymmetric(polygon_pupil(64, 3, 0.5))
    assert not is_centrosymmetric(polygon_pupil(64, 5, 0.5))


def test_xi_is_orthonormal_over_pupil(system):
    gram = torch.einsum("ixy,jxy->ij", system.xi, system.xi)
    assert torch.allclose(gram, torch.eye(system.num_modes), atol=1e-5)
    assert torch.all(system.xi[:, ~system.mask] == 0)
    # first basis function is the (normalized) pupil, i.e. piston
    vals = system.xi[0][system.mask]
    assert torch.allclose(vals, vals.mean().expand_as(vals))


def test_zernike_to_xi_consistency(system):
    coeffs = torch.randn(3, system.num_modes)
    phase_zern = torch.einsum("bm,mxy->bxy", coeffs, system.zernike) * system.pupil
    phase_xi = system.phase_from_xi(system.xi_from_zernike(coeffs))
    assert torch.allclose(phase_zern, phase_xi, atol=1e-4)
    assert torch.allclose(system.xi_from_phase(phase_xi), system.xi_from_zernike(coeffs), atol=1e-4)


def test_psf_normalized_and_piston_invariant(system):
    alpha = simulate_alpha(system, 2, 1.0, [0, 1, 2], seed=0)
    phase = system.phase_from_xi(alpha)
    psf = system.psf(phase)
    assert torch.allclose(psf.sum(dim=(-2, -1)), torch.ones(2), atol=1e-5)
    assert torch.allclose(psf, system.psf(phase + 0.7 * system.pupil), atol=1e-6)


def test_conjugate_flip_gives_same_psf(system):
    """Property 1: x -> conj(x[-n]) leaves |Fx|^2 unchanged (with the flipped pupil)."""
    phase = system.phase_from_xi(simulate_alpha(system, 2, 1.0, [0, 1, 2], seed=1))
    flipped = compute_psf(point_reflect(system.pupil), -point_reflect(phase))
    assert torch.allclose(system.psf(phase), flipped, atol=1e-6)


def test_strehl_ratio(system):
    phase = system.phase_from_xi(simulate_alpha(system, 3, 1.0, [0, 1, 2], seed=2))
    assert torch.allclose(strehl_ratio(phase, phase, system.pupil), torch.ones(3), atol=1e-5)
    # a constant offset is a harmless trivial ambiguity
    assert torch.allclose(strehl_ratio(phase + 1.3 * system.pupil, phase, system.pupil), torch.ones(3), atol=1e-5)
    assert torch.all(strehl_ratio(torch.zeros_like(phase), phase, system.pupil) < 1)


def test_center_crop_is_centered():
    x = torch.zeros(1, 32, 32)
    x[0, 16, 16] = 1
    c = center_crop(x, 8)
    assert c.shape == (1, 8, 8) and c[0, 4, 4] == 1


def test_config_overrides_and_floats(tmp_path):
    (tmp_path / "base.yaml").write_text("a: {b: 1, c: 1e-3}\nlist: [1, 2]\n")
    (tmp_path / "child.yaml").write_text("_base_: base.yaml\na: {b: 2}\n")
    cfg = load_config(tmp_path / "child.yaml", ["a.d=3.5e-2", "list=[3]", "new.key=null"])
    assert cfg == {"a": {"b": 2, "c": 1e-3, "d": 3.5e-2}, "list": [3], "new": {"key": None}}
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["missing_equals_sign"])


@pytest.mark.parametrize(
    "pupil",
    [{"type": "circle", "radius": 0.4}, {"type": "polygon", "sides": 5, "radius": 0.45, "rotation": 10}],
)
def test_other_pupils_build(pupil):
    s = OpticalSystem.from_config(small_system_config(pupil))
    assert s.num_pupil_pixels > s.num_modes


def test_pupil_from_file(tmp_path):
    import numpy as np

    p = polygon_pupil(32, 4, 0.5).numpy()
    np.save(tmp_path / "pupil.npy", p)
    s = OpticalSystem.from_config(small_system_config({"type": "file", "path": str(tmp_path / "pupil.npy")}))
    assert torch.equal(s.pupil, torch.from_numpy(p))
