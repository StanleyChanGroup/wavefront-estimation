"""Table I evaluation: phase retrieval (normalized correlation) and wavefront
estimation (Strehl ratio) on a common simulated test set, noiseless and noisy."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import torch

from . import classical
from .data import get_dataset, render_psfs
from .metrics import normalized_correlation, strehl_ratio
from .models import DISPLAY_NAMES as MODEL_NAMES
from .models import MODELS, WavefrontEstimator, load_checkpoint
from .optics import add_gaussian_noise, snr_db, zero_outside_crop
from .system import OpticalSystem
from .training import CONDITIONS, checkpoint_path, resolve_device

CLASSICAL_METHODS = ("gs", "hio", "xi_inr")
LEARNED_METHODS = ("s2p", "mlp1", "mlp2", "unrolled_s2p")
ALL_METHODS = CLASSICAL_METHODS + LEARNED_METHODS
DISPLAY_NAMES = {**classical.DISPLAY_NAMES, **MODEL_NAMES}


def _summary(x: torch.Tensor) -> Dict[str, float]:
    x = x.double().cpu()
    return {"mean": x.mean().item(), "std": x.std().item()}


def load_learned_model(
    cfg: Mapping, name: str, condition: str, checkpoint_dir=None, pretrained: bool = False, device="cpu"
) -> WavefrontEstimator:
    """Load a trained model from ``checkpoint_dir`` or from the published release."""
    if pretrained:
        from .pretrained import load_pretrained

        return load_pretrained(name, cfg.get("name"), condition, device=device)
    path = checkpoint_path(cfg, name, condition, checkpoint_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {path}. Train it with `wfe train -c <config> -m {name}"
            f"{' --noisy' if condition == 'noisy' else ''}` or pass --pretrained."
        )
    model, _ = load_checkpoint(path, map_location=device)
    return model


@torch.no_grad()
def _learned_estimate(model: WavefrontEstimator, psf: torch.Tensor, batch_size: int = 500) -> torch.Tensor:
    return torch.cat([model.predict_phase(psf[i : i + batch_size]) for i in range(0, psf.shape[0], batch_size)])


def evaluate(
    cfg: Mapping,
    methods: Iterable[str] = ALL_METHODS,
    conditions: Iterable[str] = CONDITIONS,
    checkpoint_dir=None,
    pretrained: bool = False,
    num_test: Optional[int] = None,
    device: Optional[str] = None,
    output_dir=None,
    verbose: bool = True,
) -> dict:
    """Evaluate ``methods`` under each condition. Returns (and saves) a results dictionary."""
    log = print if verbose else (lambda *a, **k: None)
    device = resolve_device(device or cfg.get("training", {}).get("device", "auto"))
    eval_cfg = cfg.get("evaluation", {})
    seed = int(eval_cfg.get("seed", 1234))
    methods = list(methods)
    for m in methods:
        if m not in CLASSICAL_METHODS and m not in MODELS:
            raise KeyError(f"Unknown method '{m}'. Available: {list(ALL_METHODS)}")

    system = OpticalSystem.from_config(cfg).to(device)
    test = get_dataset(cfg, "test", system, verbose=verbose)
    if num_test:
        test = test.subset(int(num_test))
    alpha = test.alpha.to(device)
    phase_true = system.phase_from_xi(alpha)
    psf_clean = render_psfs(system, alpha, crop=False)

    ccfg = cfg.get("classical", {})
    results = {"name": cfg.get("name"), "num_test": len(test), "device": str(device), "conditions": {}}
    for condition in conditions:
        sigma = float(cfg.get("noise", {}).get("sigma", 0.0)) if condition == "noisy" else 0.0
        gen = torch.Generator().manual_seed(seed)
        psf_meas = add_gaussian_noise(psf_clean, sigma, generator=gen)
        cond = {"sigma": sigma, "methods": {}}
        if sigma > 0:
            cond["snr_db_full"] = snr_db(psf_clean, psf_meas).mean().item()
            cond["snr_db_crop"] = snr_db(psf_clean, psf_meas, signal_crop=system.crop_size).mean().item()
            log(
                f"[eval] {cfg.get('name')} | {condition}: sigma={sigma:g}, SNR {cond['snr_db_crop']:.1f} dB "
                f"(signal over {system.crop_size}x{system.crop_size} crop), {cond['snr_db_full']:.1f} dB (full grid)"
            )
        for method in methods:
            t0 = time.perf_counter()
            if method in CLASSICAL_METHODS:
                y = psf_meas
                if sigma > 0 and ccfg.get("zero_outside_crop", True):
                    y = zero_outside_crop(y, system.crop_size)
                kwargs = dict(ccfg.get(method, {}) or {})
                phase_est = classical.run_classical(
                    method, y, system, generator=torch.Generator().manual_seed(seed), **kwargs
                )
            else:
                model = load_learned_model(cfg, method, condition, checkpoint_dir, pretrained, device)
                phase_est = _learned_estimate(model, psf_meas)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            corr = normalized_correlation(system.psf(phase_est), psf_clean)
            strehl = strehl_ratio(phase_est, phase_true, system.pupil)
            cond["methods"][method] = {
                "correlation": _summary(corr),
                "strehl": _summary(strehl),
                "seconds_total": elapsed,
            }
            log(
                f"  {DISPLAY_NAMES.get(method, method):22s} PR corr {corr.mean():.3f} +- {corr.std():.3f} | "
                f"WE Strehl {strehl.mean():.3f} +- {strehl.std():.3f} | {elapsed:.1f}s"
            )
        results["conditions"][condition] = cond

    out_dir = Path(output_dir or eval_cfg.get("output_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg.get('name', 'default')}_eval.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    log(f"[eval] results saved to {out_path}")
    return results


def format_table(all_results: Iterable[dict], metric: str = "strehl") -> str:
    """Markdown table (rows: pupil x condition, columns: methods) of ``metric`` mean +- std."""
    all_results = list(all_results)
    methods = []
    for res in all_results:
        for cond in res["conditions"].values():
            for m in cond["methods"]:
                if m not in methods:
                    methods.append(m)
    header = "| Support | Condition | " + " | ".join(DISPLAY_NAMES.get(m, m) for m in methods) + " |"
    sep = "|---|---|" + "---|" * len(methods)
    rows = [header, sep]
    for res in all_results:
        for cname, cond in res["conditions"].items():
            cells = []
            for m in methods:
                r = cond["methods"].get(m)
                cells.append(f"{r[metric]['mean']:.3f} ± {r[metric]['std']:.3f}" if r else "–")
            rows.append(f"| {str(res['name']).capitalize()} | {cname.capitalize()} | " + " | ".join(cells) + " |")
    return "\n".join(rows)
