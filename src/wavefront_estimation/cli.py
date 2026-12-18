"""Command-line interface: ``wfe <command> ...`` (or ``python -m wavefront_estimation``).

Commands:
    generate   simulate and cache the train/val/test sets of a config
    train      train a network (noiseless or with noise augmentation)
    evaluate   Table I metrics for classical and learned methods
    benchmark  single-PSF speed of every method
    predict    estimate the wavefront of your own PSF(s) with a checkpoint
    download   fetch published checkpoints
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from .config import load_config


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", required=True, help="YAML config, e.g. configs/triangle.yaml")
    p.add_argument(
        "--set",
        dest="overrides",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="override config values, e.g. --set training.epochs=50 system.pupil.sides=4",
    )


def _conditions(arg: str):
    return ["noiseless", "noisy"] if arg == "both" else [arg]


def cmd_generate(args) -> None:
    from .data import get_dataset

    cfg = load_config(args.config, args.overrides)
    for split in args.splits:
        ds = get_dataset(cfg, split)
        print(f"  {split}: {len(ds)} samples, PSF crops {tuple(ds.psf_crop.shape[1:])}")


def cmd_train(args) -> None:
    from .training import train

    cfg = load_config(args.config, args.overrides)
    for model in args.models:
        for condition in _conditions(args.condition):
            train(cfg, model, condition, output_dir=args.output_dir, device=args.device)


def cmd_evaluate(args) -> None:
    from .evaluation import evaluate, format_table

    cfg = load_config(args.config, args.overrides)
    res = evaluate(
        cfg,
        methods=args.methods,
        conditions=_conditions(args.condition),
        checkpoint_dir=args.checkpoint_dir,
        pretrained=args.pretrained,
        num_test=args.num_test,
        device=args.device,
        output_dir=args.output_dir,
    )
    print("\nPhase retrieval (normalized correlation)\n" + format_table([res], "correlation"))
    print("\nWavefront estimation (Strehl ratio)\n" + format_table([res], "strehl"))


def cmd_benchmark(args) -> None:
    from .benchmark import benchmark

    cfg = load_config(args.config, args.overrides)
    print(f"Single-PSF latency on {args.device} (threads: {args.threads or torch.get_num_threads()})")
    benchmark(cfg, methods=args.methods, device=args.device, threads=args.threads, to_phase=args.to_phase)


def _load_psf(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix in (".pt", ".pth"):
        return torch.load(path, map_location="cpu", weights_only=True).numpy()
    import matplotlib.pyplot as plt

    img = plt.imread(path).astype(np.float32)
    return img[..., :3].mean(axis=-1) if img.ndim == 3 else img


def cmd_predict(args) -> None:
    from .models import load_checkpoint
    from .pretrained import load_pretrained

    if args.checkpoint:
        model, _ = load_checkpoint(args.checkpoint)
    else:
        model = load_pretrained(args.model, args.pupil, args.condition)
    psf = torch.as_tensor(_load_psf(Path(args.psf)), dtype=torch.float32)
    phase = model.predict_phase(psf).numpy()
    coeffs = model.predict_coefficients(psf).numpy()
    out = Path(args.output)
    np.savez(out, phase=phase, xi_coefficients=coeffs, pupil=model.pupil.numpy())
    print(f"Estimated phase {phase.shape} saved to {out}")


def cmd_download(args) -> None:
    from .pretrained import available_checkpoints, download_checkpoint

    names = args.files or available_checkpoints()
    if not names:
        print("The packaged manifest lists no checkpoints; pass file names explicitly.")
    for name in names:
        print(download_checkpoint(name, tag=args.tag))


def build_parser() -> argparse.ArgumentParser:
    from .evaluation import ALL_METHODS, LEARNED_METHODS

    parser = argparse.ArgumentParser(prog="wfe", description="Wavefront estimation from a single PSF.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="simulate and cache datasets")
    _add_config_args(p)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train network(s)")
    _add_config_args(p)
    p.add_argument("-m", "--models", nargs="+", default=list(LEARNED_METHODS), help="models to train")
    p.add_argument("--condition", choices=["noiseless", "noisy", "both"], default="noiseless")
    p.add_argument("--noisy", dest="condition", action="store_const", const="noisy", help="same as --condition noisy")
    p.add_argument("--output-dir", default=None, help="checkpoint root (default: training.output_dir)")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="Table I metrics")
    _add_config_args(p)
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    p.add_argument("--condition", choices=["noiseless", "noisy", "both"], default="both")
    p.add_argument("--checkpoint-dir", default=None, help="checkpoint root (default: training.output_dir)")
    p.add_argument("--pretrained", action="store_true", help="use the published checkpoints")
    p.add_argument("--num-test", type=int, default=None, help="evaluate on the first N test samples only")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("benchmark", help="single-PSF speed")
    _add_config_args(p)
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--to-phase", action="store_true", help="include forming the N x N phase map")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("predict", help="estimate the wavefront of measured PSF(s)")
    p.add_argument("psf", help=".npy/.pt array (H, W) or (B, H, W), or an image file")
    p.add_argument("--checkpoint", default=None, help="local checkpoint (otherwise a published one)")
    p.add_argument("--model", default="s2p")
    p.add_argument("--pupil", default="triangle")
    p.add_argument("--condition", default="noisy", choices=["noiseless", "noisy"])
    p.add_argument("-o", "--output", default="prediction.npz")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("download", help="download published checkpoints")
    p.add_argument("files", nargs="*", help="e.g. s2p_triangle_noisy.pt (default: all)")
    p.add_argument("--tag", default=None)
    p.set_defaults(func=cmd_download)
    return parser


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # stream progress when redirected to a log file
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
