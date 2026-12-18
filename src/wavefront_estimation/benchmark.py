"""Speed benchmark (last row of Table I): single-PSF latency, reported as 1 / time (Hz)."""

from __future__ import annotations

import time
from typing import Callable, Dict, Iterable, Mapping, Optional

import torch

from . import classical
from .data import render_psfs, simulate_alpha
from .models import build_model
from .config import model_kwargs
from .system import OpticalSystem


def _time(fn: Callable[[], object], repeats: int, warmup: int, sync: bool) -> float:
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    if sync:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


def _network_fn(model, psf_crop, to_phase: bool):
    return (lambda: model.predict_phase(psf_crop)) if to_phase else (lambda: model(psf_crop))


def benchmark(
    cfg: Mapping,
    methods: Iterable[str] = ("gs", "hio", "xi_inr", "s2p", "mlp1", "mlp2", "unrolled_s2p"),
    device: str = "cpu",
    threads: Optional[int] = None,
    repeats: int = 200,
    classical_repeats: int = 3,
    to_phase: bool = False,
    verbose: bool = True,
) -> Dict[str, dict]:
    """Time each method on one PSF (batch size 1).

    Networks are timed from the cropped PSF to their output (xi coefficients, or
    phase values for MLP-2), including normalization and, for S2P, the projection
    onto the PSF basis. ``to_phase=True`` also includes forming the N x N phase map.
    Timing does not depend on the weights, so untrained networks are used.
    Iterative methods use the iteration counts of the ``classical`` config block.
    """
    if threads:
        torch.set_num_threads(int(threads))
    device = torch.device(device)
    sync = device.type == "cuda"
    system = OpticalSystem.from_config(cfg).to(device)
    alpha = simulate_alpha(system, 1, cfg["data"].get("coeff_range", 2.0), cfg["data"].get("zero_modes", [0, 1, 2]), 0)
    psf_full = render_psfs(system, alpha, crop=False)
    psf_crop = system.crop(psf_full)
    ccfg = cfg.get("classical", {})

    results = {}
    for method in methods:
        if method in classical.DISPLAY_NAMES:
            kwargs = dict(ccfg.get(method, {}) or {})
            kwargs.pop("batch_size", None)
            fn = lambda m=method, kw=kwargs: classical.run_classical(m, psf_full, system, **kw)  # noqa: E731
            sec = _time(fn, classical_repeats, 1, sync)
        else:
            model = build_model(method, system, **model_kwargs(cfg, method)).to(device).eval()
            with torch.inference_mode():
                sec = _time(_network_fn(model, psf_crop, to_phase), repeats, 20, sync)
        results[method] = {"seconds": sec, "hz": 1.0 / sec}
        if verbose:
            name = classical.DISPLAY_NAMES.get(method, method)
            print(f"  {name:16s} {sec * 1e3:10.3f} ms  ->  {1.0 / sec:10.1f} Hz")
    return results
