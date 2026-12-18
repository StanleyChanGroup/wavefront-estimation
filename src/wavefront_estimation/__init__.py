"""Wavefront estimation from a single PSF measurement.

Reference implementation of
    N. Chimitt, A. Almuallem, Q. Guo, S. H. Chan,
    "Wavefront Estimation From a Single Measurement: Uniqueness and Algorithms",
    IEEE Transactions on Computational Imaging, 2025.
"""

from .config import load_config
from .data import WavefrontDataset, dataset_from_arrays, get_dataset, simulate_dataset
from .metrics import normalized_correlation, phase_rmse, strehl_ratio
from .models import MODELS, build_model, load_checkpoint, register_model, save_checkpoint
from .pretrained import load_pretrained
from .system import OpticalSystem

__version__ = "1.0.0"

__all__ = [
    "MODELS",
    "OpticalSystem",
    "WavefrontDataset",
    "build_model",
    "dataset_from_arrays",
    "get_dataset",
    "load_checkpoint",
    "load_config",
    "load_pretrained",
    "normalized_correlation",
    "phase_rmse",
    "register_model",
    "save_checkpoint",
    "simulate_dataset",
    "strehl_ratio",
]
