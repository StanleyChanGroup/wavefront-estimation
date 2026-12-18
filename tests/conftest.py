import pytest

from wavefront_estimation import OpticalSystem


def small_system_config(pupil=None, n=32, crop=16, modes=10):
    return {
        "grid_size": n,
        "crop_size": crop,
        "pupil": pupil or {"type": "polygon", "sides": 3, "radius": 0.45},
        "zernike": {"num_modes": modes, "radius": 0.45},
    }


def small_config(tmp_path, pupil=None):
    return {
        "name": "tiny",
        "system": small_system_config(pupil),
        "data": {
            "coeff_range": 1.0,
            "zero_modes": [0, 1, 2],
            "num_train": 64,
            "num_val": 16,
            "num_test": 8,
            "seed": 0,
            "cache_dir": str(tmp_path / "data"),
        },
        "noise": {"sigma": 1e-3, "train_sigma_max": 2e-3},
        "models": {
            "s2p": {"psf_basis_size": 8, "hidden_dim": 16, "num_layers": 2},
            "mlp1": {"hidden_dim": 16, "num_layers": 2},
            "mlp2": {"hidden_dim": 16, "num_layers": 2},
            "unrolled_s2p": {"num_stages": 2, "hidden_dim": 16, "num_layers": 1},
        },
        "training": {
            "epochs": 2,
            "batch_size": 16,
            "lr": 1e-3,
            "warmup_fraction": 0.1,
            "log_every": 1,
            "device": "cpu",
            "output_dir": str(tmp_path / "ckpt"),
        },
        "classical": {
            "gs": {"iterations": 5},
            "hio": {"iterations": 5},
            "xi_inr": {"iterations": 3, "hidden_dim": 8, "batch_size": 4},
        },
        "evaluation": {"seed": 0, "output_dir": str(tmp_path / "results")},
    }


@pytest.fixture
def system():
    return OpticalSystem.from_config(small_system_config())


@pytest.fixture
def tiny_config(tmp_path):
    return small_config(tmp_path)
