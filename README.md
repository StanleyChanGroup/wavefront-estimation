# Wavefront Estimation From a Single Measurement: Uniqueness and Algorithms

[![Paper](https://img.shields.io/badge/IEEE%20TCI-2025-blue)](https://doi.org/10.1109/TCI.2025.3629320)
[![arXiv](https://img.shields.io/badge/arXiv-2504.09395-b31b1b)](https://arxiv.org/abs/2504.09395)
[![Project page](https://img.shields.io/badge/project-page-green)](https://stanleychangroup.github.io/wavefront-estimation/)
[![tests](https://github.com/StanleyChanGroup/wavefront-estimation/actions/workflows/tests.yml/badge.svg)](https://github.com/StanleyChanGroup/wavefront-estimation/actions/workflows/tests.yml)

Official PyTorch implementation of

> **Wavefront Estimation From a Single Measurement: Uniqueness and Algorithms**<br>
> Nicholas Chimitt, Ali Almuallem, Qi Guo, Stanley H. Chan<br>
> *IEEE Transactions on Computational Imaging*, vol. 11, pp. 1600–1613, 2025

Recovering a wavefront from a single point spread function (PSF) is phase retrieval with a
stricter notion of uniqueness: an adaptive-optics system must also reject the *trivial*
ambiguities, most importantly the conjugate flip φ(n) → −φ(−n), which produces the same PSF
but a worse correction. The paper shows that this ambiguity is a property of the **pupil
geometry**: with a non-centrosymmetric, aperiodic pupil (e.g. a triangle) the PSF is
*invertible*, while a circular pupil cannot be inverted uniquely. With an invertible PSF, a
lightweight network (**S2P**, Space-to-Phase) recovers a 128 × 128 wavefront at thousands of
frames per second on a CPU.

This repository contains the optical simulator, all algorithms of Table I, training and
evaluation code, and pretrained models. Everything is configured with YAML files: you can
change the pupil, grid, aberration statistics, noise or network sizes and retrain
without editing code.

---

## Contents

- [Installation](#installation)
- [Quick start with pretrained models](#quick-start-with-pretrained-models)
- [Reproducing Table I](#reproducing-table-i)
- [Training your own models](#training-your-own-models)
  - [Configuration](#configuration)
  - [Custom pupils](#custom-pupils)
  - [Training on your own data](#training-on-your-own-data)
  - [Adding a new network](#adding-a-new-network)
- [Methods and conventions](#methods-and-conventions)
- [Differences from the original research code](#differences-from-the-original-research-code)
- [Repository structure](#repository-structure)
- [Citation](#citation)

## Installation

```bash
git clone https://github.com/StanleyChanGroup/wavefront-estimation.git
cd wavefront-estimation
```

**Option A: conda** (creates an environment named `wavefront-estimation` with everything,
including matplotlib and pytest, and installs this package in editable mode):

```bash
conda env create -f environment.yml
conda activate wavefront-estimation
```

**Option B: pip** (into an existing Python ≥ 3.10 environment):

```bash
pip install -r requirements.txt
pip install -e .            # or: pip install -e ".[viz,dev]"
```

The core dependencies are PyTorch (≥ 2.0), NumPy and PyYAML. Matplotlib is only needed for
the examples and pytest only for the tests. For GPU training, install the
[PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA version first.
Everything also runs on CPU.

Tested with Python 3.11, PyTorch 2.8 (CUDA 12.9), NumPy 2.0 and PyYAML 6.0 on Windows 11 with
an NVIDIA RTX 5070. Check the install with `pytest -q` (25 tests, a few seconds on CPU).

## Quick start with pretrained models

```python
import torch
from wavefront_estimation import OpticalSystem, load_config, load_pretrained, strehl_ratio
from wavefront_estimation.data import simulate_alpha

system = OpticalSystem.from_config(load_config("configs/triangle.yaml"))   # pupil, bases, forward model
model = load_pretrained("s2p", pupil="triangle", condition="noiseless")     # downloads once, then cached

alpha = simulate_alpha(system, 1, coeff_range=2.0, zero_modes=[0, 1, 2], seed=0)
phase = system.phase_from_xi(alpha)          # (1, 128, 128) aberration [rad]
psf = system.psf(phase)                      # the single measurement

phase_hat = model.predict_phase(psf)         # full 128x128 PSF or its 60x60 center crop
print(strehl_ratio(phase_hat, phase, system.pupil))   # Strehl ratio after correction
```

Or run `python examples/quickstart.py --noisy` to produce this figure: one noisy PSF goes in, and
the wavefront estimated by S2P corrects it from Strehl 0.37 to 0.92.

![Quick start](assets/quickstart.png)

From the command line, estimate the wavefront of your own measurement (a `.npy`/`.pt` array of
shape `(H, W)` or `(B, H, W)`, or an image, sampled like the simulator):

```bash
wfe predict my_psf.npy --model s2p --pupil triangle --condition noisy -o estimate.npz
```

Published checkpoints (GitHub release `v1.0.0`) follow the pattern
`{model}_{pupil}_{condition}.pt`, where `model` ∈ {`s2p`, `mlp1`, `mlp2`, `unrolled_s2p`},
`pupil` ∈ {`triangle`, `pentagon`, `circle`} and `condition` ∈ {`noiseless`, `noisy`}.
`wfe download` fetches all of them into `~/.cache/wavefront_estimation`.

## Reproducing Table I

```bash
python scripts/train_all.py                       # 24 networks, ~45 min on one RTX 5070
python scripts/reproduce_table1.py                # evaluates all methods -> results/table1.md
# or, without training:
python scripts/reproduce_table1.py --pretrained
```

Each pupil is evaluated on the same 1000 simulated test PSFs (seeded) for every method.
The noisy condition adds Gaussian noise with σ = 2.47·10⁻³ per pixel to unit-sum PSFs and
clips at zero, which gives −1.0 dB SNR over the central 60 × 60 crop and −7.6 dB over the full
grid. The paper reports −1 dB and −7.5 dB.

### Results

Below are the results of `scripts/reproduce_table1.py` with the released checkpoints. Each
cell shows the mean over 1000 test PSFs in **bold**, with the paper's Table I value in
parentheses. `results/table1.md` also gives the standard deviations.

**Wavefront estimation: Strehl ratio** (higher is better; trivial ambiguities count as errors)

| Support | Condition | GS | HIO | ξ-INR | S2P | MLP-1 (y→α) | MLP-2 (y→φ) | Unrolled S2P |
|---|---|---|---|---|---|---|---|---|
| Circle | Noiseless | **0.589** (0.582) | **0.622** (0.605) | **0.591** (0.563) | **0.537** (0.533) | **0.575** (0.536) | **0.566** (0.529) | **0.566** (0.630) |
| Circle | Noisy | **0.141** (0.141) | **0.146** (0.148) | **0.500** (0.489) | **0.551** (0.543) | **0.559** (0.549) | **0.552** (0.551) | **0.557** (0.545) |
| Triangle | Noiseless | **0.872** (0.847) | **1.000** (1.000) | **0.859** (0.847) | **0.955** (0.913) | **0.983** (0.954) | **0.982** (0.958) | **0.983** (0.976) |
| Triangle | Noisy | **0.158** (0.155) | **0.160** (0.157) | **0.686** (0.664) | **0.896** (0.837) | **0.885** (0.828) | **0.884** (0.827) | **0.871** (0.801) |
| Pentagon | Noiseless | **0.662** (0.633) | **0.996** (0.998) | **0.653** (0.645) | **0.974** (0.928) | **0.992** (0.983) | **0.991** (0.983) | **0.990** (0.985) |
| Pentagon | Noisy | **0.138** (0.136) | **0.151** (0.145) | **0.541** (0.508) | **0.867** (0.779) | **0.853** (0.767) | **0.859** (0.770) | **0.825** (0.736) |

**Phase retrieval: normalized correlation of the PSFs** (trivial ambiguities do not count)

| Support | Condition | GS | HIO | ξ-INR | S2P | MLP-1 (y→α) | MLP-2 (y→φ) | Unrolled S2P |
|---|---|---|---|---|---|---|---|---|
| Circle | Noiseless | **0.996** (0.996) | **0.997** (0.996) | **0.992** (0.993) | **0.878** (0.906) | **0.883** (0.913) | **0.870** (0.907) | **0.868** (0.928) |
| Circle | Noisy | **0.919** (0.919) | **0.902** (0.901) | **0.983** (0.986) | **0.866** (0.876) | **0.877** (0.887) | **0.866** (0.899) | **0.869** (0.869) |
| Triangle | Noiseless | **0.993** (0.992) | **1.000** (1.000) | **0.991** (0.989) | **0.990** (0.979) | **0.996** (0.987) | **0.996** (0.989) | **0.997** (0.996) |
| Triangle | Noisy | **0.900** (0.900) | **0.883** (0.881) | **0.978** (0.981) | **0.986** (0.972) | **0.984** (0.971) | **0.984** (0.973) | **0.980** (0.965) |
| Pentagon | Noiseless | **0.992** (0.991) | **1.000** (1.000) | **0.991** (0.993) | **0.993** (0.979) | **0.998** (0.996) | **0.998** (0.996) | **0.998** (0.997) |
| Pentagon | Noisy | **0.916** (0.912) | **0.899** (0.893) | **0.982** (0.983) | **0.970** (0.940) | **0.970** (0.941) | **0.973** (0.944) | **0.959** (0.936) |

**Speed:** 1 / time to recover one 128 × 128 phase, batch size 1, on an 8-core AMD Ryzen 7 9700X
CPU. The paper used a Ryzen 7 5700X3D.

| | GS | HIO | ξ-INR | S2P | MLP-1 (y→α) | MLP-2 (y→φ) | Unrolled S2P |
|---|---|---|---|---|---|---|---|
| This code (Hz) | 4.43 | 6.66 | 2.41 | 7,145 | 6,421 | 5,450 | 626 |
| Paper (Hz) | 3.33 | 2.38 | 0.31 | 5,200 | 3,700 | 3,300 | 440 |

The network timings run from the 60 × 60 PSF crop to the network output and include
normalization and, for S2P, the projection onto the PSF basis. The iterative methods use
500 iterations (GS/HIO) and 300 iterations (ξ-INR).

The findings of the paper hold:
- **Circle vs. non-centrosymmetric pupils.** With the circular pupil, the iterative methods fit
  the PSF almost perfectly (correlation ≈ 0.99) but still recover the wrong wavefront about
  half of the time (Strehl ≈ 0.6). This is the conjugate-flip ambiguity. The networks cannot
  do better than Strehl ≈ 0.55 either, because the training data contains both flipped
  solutions for the same PSF. With the triangle and pentagon, the same networks reach
  Strehl 0.95–0.99.
- **Learned vs. iterative methods.** With noise, the learned inverses stay well above the
  iterative methods (Strehl 0.83–0.90 vs. 0.14–0.69). Without noise, they come within a few
  percent of HIO while running roughly 1000× faster.

The networks here score higher than in the paper, mainly because of the corrected ξ basis
and the improved training recipe (see
[Differences from the original research code](#differences-from-the-original-research-code)).

## Training your own models

Everything goes through one CLI, `wfe` (or `python -m wavefront_estimation`):

```bash
wfe generate  -c configs/triangle.yaml                       # simulate + cache train/val/test sets (optional)
wfe train     -c configs/triangle.yaml -m s2p mlp1           # noiseless training
wfe train     -c configs/triangle.yaml -m s2p --noisy        # with noise augmentation
wfe evaluate  -c configs/triangle.yaml                       # Table I metrics, all methods, both conditions
wfe evaluate  -c configs/triangle.yaml --methods hio s2p --condition noisy --num-test 200
wfe benchmark -c configs/triangle.yaml --device cpu          # single-PSF speed
```

Checkpoints go to `checkpoints/<name>/<model>_<condition>.pt`, with a CSV training log next
to each one. Results go to `results/`, and simulated datasets are cached in `data/`. Every
config value can be overridden from the command line:

```bash
wfe train -c configs/triangle.yaml -m s2p --set training.epochs=100 training.lr=5e-4 models.s2p.hidden_dim=256
```

### Configuration

`configs/defaults.yaml` documents every option. `triangle.yaml`, `pentagon.yaml` and
`circle.yaml` inherit from it through `_base_` and override only the pupil. The main blocks
are:

| Block | What it controls |
|---|---|
| `system` | grid size `N`, network crop size, pupil, number and scale of Zernike modes |
| `data` | coefficient distribution (`U(-coeff_range, coeff_range)`), modes held at zero, split sizes, seed, cache, external files |
| `noise` | test noise level `sigma` and training augmentation range `train_sigma_max` |
| `models.<name>` | network hyper-parameters, plus optional per-model `training` overrides |
| `training` | epochs, batch size, AdamW learning rate and weight decay, warm-up + cosine schedule, device |
| `classical` | iterations and settings of GS, HIO and the ξ-encoded INR |
| `evaluation` | seed for test noise and initializations, output directory |

To make a new experiment, copy a config, change what you need (for example
`system.grid_size: 256`, `system.crop_size: 100`, `zernike.num_modes: 36`, `data.coeff_range: 1.0`),
give it a new `name`, and run the commands above. The simulator, bases, datasets and
networks all adapt automatically.

### Custom pupils

```yaml
system:
  pupil: {type: polygon, sides: 7, radius: 0.4, rotation: 15}   # regular polygon (circumradius, degrees)
  # pupil: {type: circle, radius: 0.3}
  # pupil: {type: file, path: my_pupil.npy}                     # any N x N array/image; > 0.5 = open
```

Radii are in normalized units: the grid spans [−1, 1), so a pupil of radius ~0.47 keeps the
PSF sampled at about twice the Nyquist rate (s ≥ 2, as required by Theorem 3). Use
`wavefront_estimation.optics.is_centrosymmetric(pupil)` to check condition (iii) of
Theorem 3. A centrosymmetric pupil (circle, square, hexagon, …) cannot resolve the
conjugate-flip ambiguity. `examples/custom_pupil.py` walks through the whole process for a
pupil drawn in code.

### Training on your own data

Put measured or externally simulated pairs in a `.npz` (or `.pt`) file holding `psf` (`L × H × W`,
either full `N × N` or already center-cropped to `crop_size`) and `phase` (`L × N × N`, radians,
on the same grid as the pupil). Then point the config at it:

```yaml
data:
  train_file: my_train.npz
  val_file: my_val.npz
noise:
  train_sigma_max: 0.0       # real data already contains noise
```

Phases are projected onto the pupil-orthonormal ξ basis and piston is removed. Network inputs
are L2-normalized, so the PSF intensity scale does not matter. The real-data experiment of the
paper (Sec. V-C) used the first 10 Zernike modes (`system.zernike.num_modes: 10`).

### Adding a new network

Subclass `WavefrontEstimator`, register it, and add its hyper-parameters under `models:` in
your config. It then works with `wfe train/evaluate/benchmark` and checkpointing:

```python
from wavefront_estimation.models import WavefrontEstimator, make_mlp, register_model

@register_model("my_net")
class MyNet(WavefrontEstimator):
    output_type = "xi"                        # predict xi coefficients ("phase" = values on pupil pixels)
    def __init__(self, pupil, xi, crop_size=60, hidden_dim=256):
        super().__init__(pupil, xi, crop_size)
        self.hidden_dim = hidden_dim
        self.net = make_mlp(crop_size**2, hidden_dim, 3, self.num_modes)
    def hparams(self):
        return {**super().hparams(), "hidden_dim": self.hidden_dim}
    def forward(self, psf):
        return self.net(self.preprocess(psf))  # preprocess = crop + L2-normalize
```

Import the module that defines it before you call the CLI functions, e.g. from a small
driver script that calls `wavefront_estimation.cli.main()`.

## Methods and conventions

| Method (Table I) | Code | Type |
|---|---|---|
| Gerchberg–Saxton | `classical/projection.py: gerchberg_saxton` | iterative, 500 iterations |
| Hybrid Input–Output (β = 0.5) | `classical/projection.py: hybrid_input_output` | iterative, 500 iterations |
| ξ-encoded INR | `classical/xi_inr.py: xi_encoded_inr` | per-PSF fitting, 300 Adam steps |
| S2P (β → α) | `models/direct.py: S2P` | PSF PCA basis (K = 100) + MLP |
| MLP-1 (y → α) | `models/direct.py: MLP1` | MLP on the PSF crop |
| MLP-2 (y → φ) | `models/direct.py: MLP2` | MLP on the PSF crop, outputs phase at each pupil pixel |
| Unrolled S2P | `models/unrolled.py: UnrolledS2P` | Algorithm 1, K = 3 stages with a differentiable forward model |

- **Forward model.** y = |F(p · e^{jφ})|², computed with a centered FFT on an `N × N` grid
  and normalized to unit sum.
- **Coordinates.** The grid spans [−1, 1) with the origin at pixel `(N/2, N/2)`, which is also
  the FFT center. Arrays are indexed `[y, x]`.
- **Zernike polynomials.** ANSI/OSA ordering (`j = 0` piston, `1–2` tilt, `3–5` second
  order, …), un-normalized, with radius 0.4681 for every pupil as in the paper. The default
  21 modes cover radial orders up to 5.
- **ξ basis.** The Zernike polynomials restricted to the pupil and orthonormalized there by QR
  (Gram–Schmidt). Phases are represented by their ξ coefficients α, and
  ‖φ̂ − φ‖_pupil = ‖α̂ − α‖₂. The networks predict α/√P (P = number of pupil pixels), the RMS
  phase per mode in radians. Piston (α₀) is set to zero because it does not change the PSF.
- **Data.** Zernike coefficients are drawn from U(−2, 2), with piston, tip and tilt set to
  zero. Splits are 24 500 train, 500 val and 1000 test, with seeds 0, 1 and 2.
- **Network input.** The central 60 × 60 PSF crop, L2-normalized.
- **Metrics.** Phase retrieval: normalized correlation between the PSF of the estimate and
  the true PSF. Wavefront estimation: Strehl ratio of the residual wavefront (Eq. 12).

## Differences from the original research code

This is a clean rewrite of the code used for the paper. Numbers are close to, but not
identical to, those in the paper. The main changes:

1. **Orthonormal ξ basis.** The original Gram–Schmidt loop skipped the previous basis
   function (`range(i - 1)`), so ξ was not orthonormal. It is now a QR decomposition.
2. **Consistent coordinates.** The original pupil mask (`meshgrid(..., indexing="xy")`) was
   transposed relative to the Zernike polynomials (`indexing="ij"`), and the grid was not
   centered on the FFT origin. Both now share one FFT-centered grid.
3. **One noise model.** Training augmentation and testing now use the same per-pixel Gaussian
   noise with clipping. Before, training noise was normalized differently per model and was
   never clipped.
4. **Consistent normalization.** All networks, including the PSFs rendered inside the unrolled
   S2P, use L2-normalized crops. The S2P PSF basis is applied identically in training and
   validation; the original skipped the mean subtraction during validation.
5. **Training recipe.** AdamW with warm-up + cosine decay (lr 10⁻³, 300 epochs; 150 for
   unrolled S2P). The best checkpoint is selected on validation loss. The original used
   constant lr 2·10⁻⁵ for 1000 epochs (100 epochs, lr 2·10⁻⁴ for unrolled S2P).
6. **Self-contained checkpoints.** Each file stores the pupil, the ξ basis and (for S2P) the PSF
   basis, so it loads without the training data. Checkpoints are plain tensors and
   dictionaries, loadable with `torch.load(..., weights_only=True)`.
7. **Batched baselines.** GS, HIO and the ξ-encoded INR process many PSFs in parallel on the
   GPU. For the INR, this is mathematically identical to fitting the networks one at a time.

## Repository structure

```
configs/                    YAML configs (defaults + one per pupil)
src/wavefront_estimation/
  optics/                   grid, pupils, Zernike polynomials, xi basis, PSF, noise
  system.py                 OpticalSystem: everything derived from the `system` config block
  data.py                   seeded simulation, caching, datasets from your own arrays
  models/                   S2P, MLP-1, MLP-2, Unrolled S2P, registry, checkpoint I/O
  classical/                Gerchberg-Saxton, HIO, xi-encoded INR
  training.py               trainer
  evaluation.py             Table I metrics
  benchmark.py              speed benchmark
  pretrained.py             download/load published checkpoints
  cli.py                    `wfe` command
scripts/                    train_all.py, reproduce_table1.py, package_weights.py
examples/                   quickstart.py, custom_pupil.py
tests/                      pytest suite (`pytest -q`, runs in seconds on CPU)
docs/                       project page (GitHub Pages, served from `main` /docs); not part of the package
```

**Maintainers: publishing new weights.** Train with `scripts/train_all.py`, then run
`python scripts/package_weights.py --tag vX.Y.Z`. This copies and renames the checkpoints into
`release/` and writes their sha256 sums into `src/wavefront_estimation/pretrained_manifest.json`.
Commit the manifest, then run `gh release create vX.Y.Z release/*.pt --notes-file release/NOTES.md`
(or create the release on GitHub's Releases page and upload the files from `release/`).

**Maintainers: the project page.** The page source is in `docs/`. GitHub Pages must be set to
*Deploy from a branch → `main` → `/docs`* (Settings → Pages).

## Citation

```bibtex
@article{chimitt2025wavefront,
  title   = {Wavefront Estimation From a Single Measurement: Uniqueness and Algorithms},
  author  = {Chimitt, Nicholas and Almuallem, Ali and Guo, Qi and Chan, Stanley H.},
  journal = {IEEE Transactions on Computational Imaging},
  volume  = {11},
  pages   = {1600--1613},
  year    = {2025},
  doi     = {10.1109/TCI.2025.3629320}
}
```

## License and acknowledgments

Released under the [MIT License](LICENSE). This work was supported in part by IARPA under
Contract No. 2022-21102100004 and by the NSF under grants CCSS-2030570 and IIS-2133032.
