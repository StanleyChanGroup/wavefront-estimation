import numpy as np
import pytest
import torch

from wavefront_estimation import (
    MODELS,
    OpticalSystem,
    build_model,
    dataset_from_arrays,
    get_dataset,
    load_checkpoint,
    save_checkpoint,
)
from wavefront_estimation.classical import run_classical
from wavefront_estimation.evaluation import evaluate, format_table
from wavefront_estimation.training import train


@pytest.mark.parametrize("name", sorted(MODELS))
def test_model_shapes_and_checkpoint_roundtrip(name, tiny_config, tmp_path):
    system = OpticalSystem.from_config(tiny_config)
    model = build_model(name, system, **{k: v for k, v in tiny_config["models"][name].items()})
    ds = get_dataset(tiny_config, "train", system, verbose=False)
    model.setup(ds.psf_crop)
    model.eval()

    full = system.psf(system.phase_from_xi(ds.alpha[:4]))
    out_full = model(full)
    out_crop = model(ds.psf_crop[:4])
    assert torch.allclose(out_full, out_crop, atol=1e-5)  # full PSFs are cropped internally
    assert torch.allclose(model(ds.psf_crop[:4] * 7.0), out_crop, atol=1e-5)  # intensity-scale invariant
    assert model.predict_phase(full).shape == (4, system.grid_size, system.grid_size)
    assert model.predict_coefficients(full).shape == (4, system.num_modes)
    assert model.predict_phase(full[0]).shape == (1, system.grid_size, system.grid_size)

    path = save_checkpoint(model, tmp_path / f"{name}.pt", {"note": "test"})
    loaded, meta = load_checkpoint(path)
    assert meta["note"] == "test"
    assert torch.allclose(loaded(full), out_full, atol=1e-6)


def test_target_roundtrip(tiny_config):
    system = OpticalSystem.from_config(tiny_config)
    alpha = torch.randn(3, system.num_modes)
    for name in MODELS:
        model = build_model(name, system, **tiny_config["models"][name])
        target = model.target_from_alpha(alpha)
        assert torch.allclose(model.coefficients_from_output(target), alpha, atol=1e-4)


@pytest.mark.parametrize("method", ["gs", "hio", "xi_inr"])
def test_classical_methods_run(method, tiny_config):
    system = OpticalSystem.from_config(tiny_config)
    ds = get_dataset(tiny_config, "test", system, verbose=False)
    psf = system.psf(system.phase_from_xi(ds.alpha[:3]))
    kwargs = tiny_config["classical"][method]
    phase = run_classical(method, psf, system, generator=torch.Generator().manual_seed(0), **kwargs)
    assert phase.shape == psf.shape
    assert torch.all(phase[:, ~system.mask] == 0)


def test_hio_recovers_triangle_wavefront():
    """Noiseless HIO on a non-centrosymmetric pupil should reach a high Strehl ratio."""
    from conftest import small_system_config
    from wavefront_estimation import strehl_ratio
    from wavefront_estimation.data import simulate_alpha

    system = OpticalSystem.from_config(small_system_config(n=64, crop=32))
    alpha = simulate_alpha(system, 4, 1.0, [0, 1, 2], seed=3)
    phase = system.phase_from_xi(alpha)
    est = run_classical("hio", system.psf(phase), system, generator=torch.Generator().manual_seed(0), iterations=300)
    assert strehl_ratio(est, phase, system.pupil).mean() > 0.9


def test_dataset_from_arrays(tiny_config):
    system = OpticalSystem.from_config(tiny_config)
    ds = get_dataset(tiny_config, "val", system, verbose=False)
    phase = system.phase_from_xi(ds.alpha)
    psf_full = system.psf(phase).numpy()
    rebuilt = dataset_from_arrays(system, psf_full, phase.numpy() + 0.5)  # piston is removed
    assert torch.allclose(rebuilt.alpha, ds.alpha, atol=1e-4)
    assert torch.allclose(rebuilt.psf_crop, ds.psf_crop, atol=1e-6)


def test_train_and_evaluate_end_to_end(tiny_config, tmp_path):
    for name in MODELS:
        path = train(tiny_config, name, "noisy", device="cpu", verbose=False)
        assert path.exists() and path.with_suffix(".csv").exists()
    res = evaluate(tiny_config, conditions=["noisy"], device="cpu", verbose=False)
    methods = res["conditions"]["noisy"]["methods"]
    assert set(methods) == {"gs", "hio", "xi_inr", "s2p", "mlp1", "mlp2", "unrolled_s2p"}
    for r in methods.values():
        assert 0 <= r["strehl"]["mean"] <= 1 + 1e-6
    assert "Tiny" in format_table([res])


def test_external_training_files(tiny_config, tmp_path):
    system = OpticalSystem.from_config(tiny_config)
    ds = get_dataset(tiny_config, "train", system, verbose=False)
    phase = system.phase_from_xi(ds.alpha).numpy()
    np.savez(tmp_path / "mine.npz", psf=ds.psf_crop.numpy(), phase=phase)
    tiny_config["data"]["train_file"] = str(tmp_path / "mine.npz")
    tiny_config["data"]["val_file"] = str(tmp_path / "mine.npz")
    path = train(tiny_config, "mlp1", "noiseless", device="cpu", verbose=False)
    model, meta = load_checkpoint(path)
    assert meta["condition"] == "noiseless"
