"""Prepare trained checkpoints for a GitHub release.

Copies ``checkpoints/<pupil>/<model>_<condition>.pt`` to ``release/<model>_<pupil>_<condition>.pt``
(training config and metrics are kept inside each file), and writes the sha256 manifest
that the package uses to verify downloads.

    python scripts/package_weights.py --tag v1.0.0
    gh release create v1.0.0 release/*.pt --title "v1.0.0" --notes-file release/NOTES.md

Commit the updated src/wavefront_estimation/pretrained_manifest.json together with the tag.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "src" / "wavefront_estimation" / "pretrained_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="v1.0.0")
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--release-dir", default=str(ROOT / "release"))
    p.add_argument("--repo", default="StanleyChanGroup/wavefront-estimation")
    args = p.parse_args()

    src, dst = Path(args.checkpoint_dir), Path(args.release_dir)
    dst.mkdir(parents=True, exist_ok=True)
    files, notes = {}, ["| File | Model | Pupil | Condition | Best epoch | Val. Strehl | Size |", "|---|---|---|---|---|---|---|"]
    for ckpt in sorted(src.glob("*/*.pt")):
        pupil = ckpt.parent.name
        model_condition = ckpt.stem  # e.g. s2p_noiseless
        model, condition = model_condition.rsplit("_", 1)
        name = f"{model}_{pupil}_{condition}.pt"
        out = dst / name
        shutil.copy2(ckpt, out)
        meta = torch.load(out, map_location="cpu", weights_only=True).get("meta", {})
        size_mb = out.stat().st_size / 2**20
        files[name] = {"sha256": sha256(out), "size": out.stat().st_size}
        notes.append(
            f"| `{name}` | {model} | {pupil} | {condition} | {meta.get('epoch', '?')} | "
            f"{meta.get('val_strehl', float('nan')):.4f} | {size_mb:.1f} MB |"
        )
        print(f"{name:40s} {size_mb:6.1f} MB")

    MANIFEST.write_text(json.dumps({"repo": args.repo, "tag": args.tag, "files": files}, indent=2) + "\n")
    (dst / "NOTES.md").write_text(
        f"Pretrained checkpoints for wavefront-estimation {args.tag}.\n\n"
        "Load with `wavefront_estimation.load_pretrained(model, pupil, condition)` "
        "or `wfe download`.\n\n" + "\n".join(notes) + "\n",
        encoding="utf-8",
    )
    print(f"\n{len(files)} files in {dst}; manifest written to {MANIFEST}")


if __name__ == "__main__":
    main()
