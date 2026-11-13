"""YAML config loading with dotted-key overrides."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

FINAL_DIR = Path(__file__).resolve().parents[2]
CODE_DIR = FINAL_DIR / "code"
BASE_CONFIG = CODE_DIR / "configs" / "base.yaml"


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _set(cfg: dict, dotted: str, value: str) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def load_config(config: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(open(BASE_CONFIG))
    if config:
        cfg = _merge(cfg, yaml.safe_load(open(config)) or {})
    for o in overrides or []:
        k, v = o.split("=", 1)
        _set(cfg, k, v)
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else FINAL_DIR / p
