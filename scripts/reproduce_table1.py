"""Reproduce Table I: evaluate every method on every pupil, noiseless and noisy, plus the speed row.

    python scripts/reproduce_table1.py                  # uses ./checkpoints (train with scripts/train_all.py)
    python scripts/reproduce_table1.py --pretrained     # uses the published checkpoints
    python scripts/reproduce_table1.py --num-test 200 --methods gs hio s2p

Writes results/table1.md (and one JSON file per pupil).
"""

import argparse
import sys
import json
from pathlib import Path

import torch

from wavefront_estimation.benchmark import benchmark
from wavefront_estimation.config import load_config
from wavefront_estimation.evaluation import ALL_METHODS, DISPLAY_NAMES, evaluate, format_table

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pupils", nargs="+", default=["circle", "triangle", "pentagon"])
    p.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    p.add_argument("--config-dir", default=str(ROOT / "configs"))
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--num-test", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--no-speed", action="store_true", help="skip the CPU speed benchmark")
    p.add_argument("--set", dest="overrides", nargs="+", default=[])
    args = p.parse_args()

    results = []
    for pupil in args.pupils:
        cfg = load_config(Path(args.config_dir) / f"{pupil}.yaml", args.overrides)
        results.append(
            evaluate(
                cfg,
                methods=args.methods,
                checkpoint_dir=args.checkpoint_dir,
                pretrained=args.pretrained,
                num_test=args.num_test,
                device=args.device,
                output_dir=args.output_dir,
            )
        )

    lines = [
        "# Table I (reproduced)",
        "",
        f"Mean ± std over {results[0]['num_test']} test PSFs per pupil.",
        "",
        "## Phase retrieval (normalized correlation; trivial ambiguities do not matter)",
        "",
        format_table(results, "correlation"),
        "",
        "## Wavefront estimation (Strehl ratio; trivial ambiguities do matter)",
        "",
        format_table(results, "strehl"),
        "",
    ]

    if not args.no_speed:
        cfg = load_config(Path(args.config_dir) / "triangle.yaml", args.overrides)
        print(f"\n[speed] single 128x128 PSF on CPU ({torch.get_num_threads()} threads)")
        speed = benchmark(cfg, methods=args.methods, device="cpu")
        lines += [
            f"## Speed (1 / time to recover one phase, CPU, {torch.get_num_threads()} threads)",
            "",
            "| " + " | ".join(DISPLAY_NAMES.get(m, m) for m in speed) + " |",
            "|" + "---|" * len(speed),
            "| " + " | ".join(f"{v['hz']:.2f} Hz" if v["hz"] < 100 else f"{v['hz']:.0f} Hz" for v in speed.values()) + " |",
            "",
        ]
        with open(Path(args.output_dir) / "speed.json", "w") as f:
            json.dump(speed, f, indent=2)

    out = Path(args.output_dir) / "table1.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
