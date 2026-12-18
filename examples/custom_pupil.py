"""Design your own pupil, check whether it gives invertible PSFs, and train S2P for it.

    python examples/custom_pupil.py                         # an irregular pupil drawn in code
    python examples/custom_pupil.py --epochs 100

The same can be done without Python by writing a config file, e.g. configs/my_pupil.yaml:

    _base_: defaults.yaml
    name: my_pupil
    system:
      pupil: {type: file, path: my_pupil.npy}      # or {type: polygon, sides: 7, radius: 0.4}

and running `wfe train -c configs/my_pupil.yaml -m s2p` and `wfe evaluate -c configs/my_pupil.yaml`.
"""

import argparse
from pathlib import Path

import numpy as np

from wavefront_estimation import OpticalSystem, load_config
from wavefront_estimation.evaluation import evaluate
from wavefront_estimation.optics import coordinate_grid, is_centrosymmetric
from wavefront_estimation.training import train

ROOT = Path(__file__).resolve().parents[1]


def make_pupil(n: int) -> np.ndarray:
    """A disk with an off-center square notch: not centrosymmetric, about the size of the paper's pupils."""
    x, y = (t.numpy() for t in coordinate_grid(n))
    disk = x**2 + y**2 < 0.33**2
    notch = (np.abs(x - 0.2) < 0.08) & (np.abs(y - 0.12) < 0.08)
    return (disk & ~notch).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--workdir", default="custom_pupil_run")
    args = p.parse_args()
    work = Path(args.workdir)
    work.mkdir(exist_ok=True)

    cfg = load_config(ROOT / "configs" / "defaults.yaml")
    pupil = make_pupil(cfg["system"]["grid_size"])
    np.save(work / "pupil.npy", pupil)

    cfg = load_config(
        ROOT / "configs" / "defaults.yaml",
        [
            "name=notched_disk",
            "system.pupil={type: file, path: %s}" % (work / "pupil.npy").as_posix(),
            f"training.epochs={args.epochs}",
            f"training.output_dir={(work / 'checkpoints').as_posix()}",
            f"data.cache_dir={(work / 'data').as_posix()}",
            f"evaluation.output_dir={(work / 'results').as_posix()}",
        ],
    )
    system = OpticalSystem.from_config(cfg)
    print(f"Pupil: {system.num_pupil_pixels} pixels, centrosymmetric: {is_centrosymmetric(system.pupil)}")
    print("(Theorem 3 needs a pupil that is NOT centrosymmetric to resolve the conjugate-flip ambiguity.)")

    train(cfg, "s2p", "noiseless")
    evaluate(cfg, methods=["hio", "s2p"], conditions=["noiseless"], num_test=200)


if __name__ == "__main__":
    main()
