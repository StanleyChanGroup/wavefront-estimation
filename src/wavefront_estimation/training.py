"""Supervised training of the learned estimators."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Mapping, Optional

import torch

from .config import model_kwargs, training_config
from .data import WavefrontDataset, get_dataset
from .metrics import strehl_ratio
from .models import WavefrontEstimator, build_model, save_checkpoint
from .optics import add_gaussian_noise
from .system import OpticalSystem

CONDITIONS = ("noiseless", "noisy")


def resolve_device(device: Optional[str] = "auto") -> torch.device:
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def checkpoint_path(cfg: Mapping, model_name: str, condition: str, output_dir=None) -> Path:
    root = Path(output_dir or cfg.get("training", {}).get("output_dir", "checkpoints"))
    return root / cfg.get("name", "default") / f"{model_name}_{condition}.pt"


def _lr_lambda(total_steps: int, warmup_fraction: float):
    warmup = max(1, int(total_steps * warmup_fraction))

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return fn


@torch.no_grad()
def validate(
    model: WavefrontEstimator,
    system: OpticalSystem,
    val: WavefrontDataset,
    sigma: float,
    seed: int = 0,
    batch_size: int = 500,
):
    """Return (mean loss, mean Strehl ratio) on a validation set at noise level ``sigma``."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    losses, strehls = [], []
    for start in range(0, len(val), batch_size):
        alpha = val.alpha[start : start + batch_size]
        y = add_gaussian_noise(val.psf_crop[start : start + batch_size], sigma, generator=gen)
        out = model(y)
        losses.append((out - model.target_from_alpha(alpha)).square().mean(dim=-1))
        strehls.append(strehl_ratio(model.phase_from_output(out), system.phase_from_xi(alpha), system.pupil))
    return torch.cat(losses).mean().item(), torch.cat(strehls).mean().item()


def train(
    cfg: Mapping,
    model_name: str,
    condition: str = "noiseless",
    output_dir=None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Path:
    """Train ``model_name`` under ``condition`` ("noiseless" or "noisy") and save the best checkpoint.

    Returns the checkpoint path. A CSV training log is written next to it.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    tcfg = training_config(cfg, model_name)
    device = resolve_device(device or tcfg.get("device", "auto"))
    torch.manual_seed(int(tcfg.get("seed", 0)))
    log = print if verbose else (lambda *a, **k: None)

    system = OpticalSystem.from_config(cfg).to(device)
    train_set = get_dataset(cfg, "train", system, verbose=verbose).to(device)
    val_set = get_dataset(cfg, "val", system, verbose=verbose).to(device)

    model = build_model(model_name, system, **model_kwargs(cfg, model_name)).to(device)
    model.setup(train_set.psf_crop)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[train] {model_name} | {cfg.get('name')} | {condition} | {n_params / 1e6:.2f}M params | device {device}")

    noise_cfg = cfg.get("noise", {})
    noisy = condition == "noisy"
    train_sigma_max = float(noise_cfg.get("train_sigma_max", 0.0)) if noisy else 0.0
    val_sigma = float(noise_cfg.get("sigma", 0.0)) if noisy else 0.0

    epochs, batch_size = int(tcfg["epochs"]), int(tcfg["batch_size"])
    steps_per_epoch = math.ceil(len(train_set) / batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(epochs * steps_per_epoch, float(tcfg.get("warmup_fraction", 0.0)))
    )
    grad_clip = tcfg.get("grad_clip")
    log_every = int(tcfg.get("log_every", 10))

    path = checkpoint_path(cfg, model_name, condition, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    history_path = path.with_suffix(".csv")
    best = (float("inf"), -1, 0.0)
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_set), device=device)
        running = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * batch_size : (i + 1) * batch_size]
            y = train_set.psf_crop[idx]
            if train_sigma_max > 0:
                sigma = torch.rand(y.shape[0], 1, 1, device=device) * train_sigma_max
                y = add_gaussian_noise(y, sigma)
            target = model.target_from_alpha(train_set.alpha[idx])
            loss = (model(y) - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
            sched.step()
            running += loss.item()

        train_loss = running / steps_per_epoch
        val_loss, val_strehl = validate(model, system, val_set, val_sigma, seed=int(tcfg.get("seed", 0)))
        history.append((epoch, train_loss, val_loss, val_strehl, opt.param_groups[0]["lr"]))
        if val_loss < best[0]:
            best = (val_loss, epoch, val_strehl)
            meta = {
                "model": model_name,
                "condition": condition,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_strehl": val_strehl,
                "config": dict(cfg),
            }
            save_checkpoint(model, path, meta)
        if verbose and (epoch % log_every == 0 or epoch == 1 or epoch == epochs):
            log(
                f"  epoch {epoch:4d}/{epochs} | train {train_loss:.3e} | val {val_loss:.3e} | "
                f"val Strehl {val_strehl:.4f} | best@{best[1]} | {time.time() - t0:.0f}s"
            )

    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_strehl", "lr"])
        writer.writerows(history)
    log(f"[train] best epoch {best[1]} (val loss {best[0]:.3e}, val Strehl {best[2]:.4f}) -> {path}")
    return path
