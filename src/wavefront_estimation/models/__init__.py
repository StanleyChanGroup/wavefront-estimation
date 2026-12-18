"""Learned estimators, a name registry, and self-contained checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Type

import torch

from .base import WavefrontEstimator, make_mlp
from .direct import MLP1, MLP2, S2P
from .unrolled import UnrolledS2P

MODELS: Dict[str, Type[WavefrontEstimator]] = {
    "s2p": S2P,
    "mlp1": MLP1,
    "mlp2": MLP2,
    "unrolled_s2p": UnrolledS2P,
}

DISPLAY_NAMES = {
    "s2p": "S2P (beta -> alpha)",
    "mlp1": "MLP-1 (y -> alpha)",
    "mlp2": "MLP-2 (y -> phi)",
    "unrolled_s2p": "Unrolled S2P",
}

CHECKPOINT_FORMAT = 1


def register_model(name: str):
    """Decorator to make a new :class:`WavefrontEstimator` subclass available by name
    (to the CLI, trainer and checkpoint loader)::

        @register_model("my_net")
        class MyNet(WavefrontEstimator): ...
    """

    def wrap(cls):
        cls.name = name
        MODELS[name] = cls
        return cls

    return wrap


def build_model(name: str, system, **kwargs) -> WavefrontEstimator:
    """Instantiate model ``name`` for an :class:`~wavefront_estimation.system.OpticalSystem`."""
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    kwargs.setdefault("crop_size", system.crop_size)
    return MODELS[name](system.pupil.cpu(), system.xi.cpu(), **kwargs)


def save_checkpoint(model: WavefrontEstimator, path, meta: Optional[dict] = None) -> Path:
    """Save weights, buffers and hyper-parameters (no pickled code, loads with weights_only=True)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model": model.name,
            "hparams": model.hparams(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta or {},
        },
        path,
    )
    return path


def load_checkpoint(path, map_location="cpu") -> Tuple[WavefrontEstimator, dict]:
    """Load a checkpoint written by :func:`save_checkpoint`. Returns ``(model, meta)``."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a wavefront-estimation checkpoint (format {blob.get('format')})")
    state = blob["state_dict"]
    cls = MODELS[blob["model"]]
    model = cls(state["pupil"], state["xi"], **blob["hparams"])
    model.load_state_dict(state)
    model.eval()
    return model.to(map_location), blob.get("meta", {})


__all__ = [
    "DISPLAY_NAMES",
    "MLP1",
    "MLP2",
    "MODELS",
    "S2P",
    "UnrolledS2P",
    "WavefrontEstimator",
    "build_model",
    "load_checkpoint",
    "make_mlp",
    "register_model",
    "save_checkpoint",
]
