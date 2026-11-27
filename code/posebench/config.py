"""YAML config loading with dotted-key overrides.

Every experiment is described by `configs/base.yaml`, plus an optional experiment YAML that overrides some keys,
plus optional command-line overrides of the form `loss.rot=pm` (dotted path = YAML value). The merged config is
stored with each run, and `config_hash` gives a short fingerprint so that results can be traced to their settings.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

# Project root (Final/). All relative paths in configs (data/, results/) are resolved against it.
FINAL_DIR = Path(__file__).resolve().parents[2]
CODE_DIR = FINAL_DIR / "code"
BASE_CONFIG = CODE_DIR / "configs" / "base.yaml"


def _merge(a: dict, b: dict) -> dict:
    """Recursive dict merge: values in b override a; nested dicts are merged key by key, not replaced."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _set(cfg: dict, dotted: str, value: str) -> None:
    """Set cfg["a"]["b"]["c"] from "a.b.c"; the value is parsed as YAML ("1e-4" -> float, "[1,2]" -> list)."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def load_config(config: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """base.yaml  <-  experiment YAML  <-  command-line overrides (later sources win)."""
    cfg = yaml.safe_load(open(BASE_CONFIG))
    if config:
        cfg = _merge(cfg, yaml.safe_load(open(config)) or {})
    for o in overrides or []:
        k, v = o.split("=", 1)
        _set(cfg, k, v)
    return cfg


def config_hash(cfg: dict) -> str:
    """10-character SHA-1 of the canonical (key-sorted) JSON of the config."""
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def resolve(path: str | Path) -> Path:
    """Absolute paths are kept; relative paths are taken relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else FINAL_DIR / p
