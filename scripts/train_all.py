"""Train every network of Table I: {triangle, pentagon, circle} x {S2P, MLP-1, MLP-2, Unrolled S2P}
x {noiseless, noisy}.

    python scripts/train_all.py                         # everything (about 2-3 h on one RTX-class GPU)
    python scripts/train_all.py --pupils triangle --models s2p mlp1 --conditions noisy
    python scripts/train_all.py --set training.epochs=50    # any config override
"""

import argparse
import sys
import time
from pathlib import Path

from wavefront_estimation.config import load_config
from wavefront_estimation.training import checkpoint_path, train

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pupils", nargs="+", default=["triangle", "pentagon", "circle"])
    p.add_argument("--models", nargs="+", default=["s2p", "mlp1", "mlp2", "unrolled_s2p"])
    p.add_argument("--conditions", nargs="+", default=["noiseless", "noisy"], choices=["noiseless", "noisy"])
    p.add_argument("--config-dir", default=str(ROOT / "configs"))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-existing", action="store_true", help="do not retrain checkpoints that already exist")
    p.add_argument("--set", dest="overrides", nargs="+", default=[])
    args = p.parse_args()

    t0 = time.time()
    for pupil in args.pupils:
        cfg = load_config(Path(args.config_dir) / f"{pupil}.yaml", args.overrides)
        for model in args.models:
            for condition in args.conditions:
                if args.skip_existing and checkpoint_path(cfg, model, condition, args.output_dir).exists():
                    print(f"[skip] {pupil}/{model}_{condition}")
                    continue
                train(cfg, model, condition, output_dir=args.output_dir, device=args.device)
                print(f"[elapsed] {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
