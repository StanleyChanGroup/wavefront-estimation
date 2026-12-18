"""Download and load the published checkpoints (GitHub release assets).

Checkpoints are named ``{model}_{pupil}_{condition}.pt``, e.g. ``s2p_triangle_noiseless.pt``,
and are cached in ``~/.cache/wavefront_estimation/<tag>/`` (override with the
``WAVEFRONT_ESTIMATION_CACHE`` environment variable).
"""

from __future__ import annotations

import hashlib
import json
import os
from importlib import resources
from pathlib import Path
from typing import Optional

import torch

from .models import WavefrontEstimator, load_checkpoint

REPO = "StanleyChanGroup/wavefront-estimation"
DEFAULT_TAG = "v1.0.0"
URL_TEMPLATE = "https://github.com/{repo}/releases/download/{tag}/{filename}"


def _manifest() -> dict:
    try:
        text = resources.files("wavefront_estimation").joinpath("pretrained_manifest.json").read_text()
        return json.loads(text)
    except FileNotFoundError:  # pragma: no cover
        return {"tag": DEFAULT_TAG, "files": {}}


def cache_dir(tag: str) -> Path:
    root = os.environ.get("WAVEFRONT_ESTIMATION_CACHE", Path.home() / ".cache" / "wavefront_estimation")
    return Path(root) / tag


def checkpoint_filename(model: str, pupil: str, condition: str) -> str:
    return f"{model}_{pupil}_{condition}.pt"


def available_checkpoints() -> list:
    """Filenames listed in the packaged manifest of the default release."""
    return sorted(_manifest().get("files", {}))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_checkpoint(filename: str, tag: Optional[str] = None, force: bool = False) -> Path:
    """Download one checkpoint of release ``tag`` (default: the packaged manifest's tag)."""
    manifest = _manifest()
    tag = tag or manifest.get("tag", DEFAULT_TAG)
    dest = cache_dir(tag) / filename
    expected = manifest.get("files", {}).get(filename, {}).get("sha256") if tag == manifest.get("tag") else None
    if dest.exists() and not force and (expected is None or _sha256(dest) == expected):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATE.format(repo=REPO, tag=tag, filename=filename)
    print(f"[pretrained] downloading {url}")
    torch.hub.download_url_to_file(url, str(dest), progress=True)
    if expected is not None and _sha256(dest) != expected:
        dest.unlink()
        raise RuntimeError(f"Checksum mismatch for {filename}; the download may be corrupted")
    return dest


def load_pretrained(
    model: str,
    pupil: str = "triangle",
    condition: str = "noiseless",
    tag: Optional[str] = None,
    device="cpu",
) -> WavefrontEstimator:
    """Load a published model, e.g. ``load_pretrained("s2p", "triangle", "noisy")``.

    Args:
        model: "s2p", "mlp1", "mlp2" or "unrolled_s2p".
        pupil: "triangle", "pentagon" or "circle" (the systems of configs/*.yaml).
        condition: "noiseless" or "noisy" (trained with noise augmentation).
    """
    path = download_checkpoint(checkpoint_filename(model, pupil, condition), tag=tag)
    net, _ = load_checkpoint(path, map_location=device)
    return net
