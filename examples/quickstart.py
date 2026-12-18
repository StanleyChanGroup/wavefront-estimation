"""Estimate a wavefront from a single PSF with a pretrained network and correct it.

    python examples/quickstart.py                                   # published S2P, triangle pupil
    python examples/quickstart.py --model mlp1 --noisy
    python examples/quickstart.py --checkpoint checkpoints/triangle/s2p_noiseless.pt

Saves quickstart.png (requires matplotlib).
"""

import argparse
from pathlib import Path

import torch

from wavefront_estimation import OpticalSystem, load_checkpoint, load_config, load_pretrained, strehl_ratio
from wavefront_estimation.data import simulate_alpha
from wavefront_estimation.optics import add_gaussian_noise, center_crop

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pupil", default="triangle", choices=["triangle", "pentagon", "circle"])
    p.add_argument("--model", default="s2p", choices=["s2p", "mlp1", "mlp2", "unrolled_s2p"])
    p.add_argument("--noisy", action="store_true", help="add measurement noise and use the noise-trained model")
    p.add_argument("--checkpoint", default=None, help="use a local checkpoint instead of the published one")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output", default="quickstart.png")
    args = p.parse_args()

    # 1) The optical system (pupil, Zernike/xi bases) from the same config used for training.
    cfg = load_config(ROOT / "configs" / f"{args.pupil}.yaml")
    system = OpticalSystem.from_config(cfg)

    # 2) A random aberration and its (optionally noisy) PSF: the only measurement we get.
    alpha = simulate_alpha(system, 1, coeff_range=2.0, zero_modes=[0, 1, 2], seed=args.seed)
    phase_true = system.phase_from_xi(alpha)
    psf = system.psf(phase_true)
    if args.noisy:
        psf = add_gaussian_noise(psf, cfg["noise"]["sigma"], generator=torch.Generator().manual_seed(args.seed))

    # 3) Estimate the wavefront. Models accept full N x N PSFs or central crops.
    condition = "noisy" if args.noisy else "noiseless"
    if args.checkpoint:
        model, _ = load_checkpoint(args.checkpoint)
    else:
        model = load_pretrained(args.model, args.pupil, condition)
    phase_est = model.predict_phase(psf)

    # 4) Adaptive-optics correction: apply the conjugate of the estimate.
    strehl_before = strehl_ratio(torch.zeros_like(phase_true), phase_true, system.pupil).item()
    strehl_after = strehl_ratio(phase_est, phase_true, system.pupil).item()
    print(f"Strehl ratio: {strehl_before:.3f} (uncorrected) -> {strehl_after:.3f} (corrected)")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to save a figure.")
        return

    mask = system.mask
    residual = (phase_true - phase_est) * system.pupil
    residual = (residual - residual[:, mask].mean()) * system.pupil
    corrected_psf = system.psf(residual)
    vmax = phase_true[:, mask].abs().max().item()
    crop = lambda x: center_crop(x[0], system.crop_size).numpy()  # noqa: E731

    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    panels = [
        (phase_true[0], "True phase [rad]", "twilight", (-vmax, vmax)),
        (phase_est[0], f"Estimated phase ({args.model})", "twilight", (-vmax, vmax)),
        (residual[0], "Residual phase", "twilight", (-vmax, vmax)),
    ]
    for ax, (img, title, cmap, lim) in zip(axes[0], panels):
        img = center_crop(img.masked_fill(~mask, float("nan")), system.crop_size + 8).numpy()  # zoom on the pupil
        im = ax.imshow(img, cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    psf_panels = [
        (crop(psf), "Measured PSF" + (" (noisy)" if args.noisy else "")),
        (crop(system.psf(phase_est)), "PSF of the estimate"),
        (crop(corrected_psf), f"Corrected PSF (Strehl {strehl_after:.2f})"),
    ]
    for ax, (img, title) in zip(axes[1], psf_panels):
        ax.imshow(img, cmap="magma")
        ax.set_title(title)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
