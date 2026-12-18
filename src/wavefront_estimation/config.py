"""YAML configuration loading with `_base_` inheritance and command-line overrides.

A config file may contain ``_base_: other.yaml`` (path relative to the file); the
base is loaded first and the file's values are deep-merged on top. Overrides are
strings of the form ``"training.epochs=50"`` whose right-hand side is parsed as
YAML, so numbers, booleans, lists and ``null`` work as expected.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml


class _Loader(yaml.SafeLoader):
    """SafeLoader that also parses floats such as ``1e-3`` (PyYAML reads them as strings)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def parse_value(text: str) -> Any:
    """Parse a scalar/list written in YAML syntax."""
    return yaml.load(text, Loader=_Loader)


def deep_merge(base: Mapping, update: Mapping) -> dict:
    """Recursively merge ``update`` into a copy of ``base``."""
    out = copy.deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: Mapping, overrides: Optional[Iterable[str]]) -> dict:
    """Apply ``"a.b.c=value"`` overrides to a config dictionary."""
    cfg = copy.deepcopy(dict(cfg))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.subkey=value")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = parse_value(value)
    return cfg


def load_config(path: str | Path, overrides: Optional[Iterable[str]] = None) -> dict:
    """Load a YAML config, resolving ``_base_`` inheritance, then apply overrides."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=_Loader) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    return apply_overrides(cfg, overrides)


def config_hash(obj: Any, length: int = 10) -> str:
    """Short, stable hash of a JSON-serializable object (used to key dataset caches)."""
    text = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def training_config(cfg: Mapping, model_name: str) -> dict:
    """Global ``training`` block merged with the model's own ``models.<name>.training`` block."""
    model_cfg = cfg.get("models", {}).get(model_name, {}) or {}
    return deep_merge(cfg.get("training", {}), model_cfg.get("training", {}) or {})


def model_kwargs(cfg: Mapping, model_name: str) -> dict:
    """Constructor arguments of a model (its config block without the ``training`` key)."""
    model_cfg = dict(cfg.get("models", {}).get(model_name, {}) or {})
    model_cfg.pop("training", None)
    return model_cfg
