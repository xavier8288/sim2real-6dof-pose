"""Fine-tuning regularisation regimes (code "RQ2" = paper RQ3, few-shot real-data adaptation).

  full     all parameters trainable
  partial  conv1/bn1/layer1/layer2 of both backbones frozen (generic low-level filters kept)
  frozen   both backbones frozen; only the fusion MLP and heads adapt (linear-probe-like)
  l2sp     all trainable, plus an L2 penalty towards the pre-trained (source) weights (Li et al., 2018)

Frozen modules are also kept in eval mode so their BatchNorm statistics remain those of the source domain.
"""
from __future__ import annotations

import torch
import torch.nn as nn

REGIMES = ("full", "partial", "frozen", "l2sp")
_PARTIAL = ("conv1", "bn1", "layer1", "layer2")


def frozen_modules(model: nn.Module, regime: str) -> list[nn.Module]:
    """Modules that the regime keeps fixed (empty for full and l2sp)."""
    if regime not in REGIMES:
        raise ValueError(regime)
    mods = []
    for stream in (model.rgb, model.depth):
        if regime == "frozen":
            mods.append(stream)
        elif regime == "partial":
            mods += [getattr(stream, n) for n in _PARTIAL]
    return mods


def apply_freezing(model: nn.Module, regime: str) -> list[nn.Module]:
    """Disable gradients of the frozen modules and return them (needed again by set_train_mode)."""
    mods = frozen_modules(model, regime)
    for m in mods:
        for p in m.parameters():
            p.requires_grad_(False)
    return mods


def set_train_mode(model: nn.Module, frozen: list[nn.Module]) -> None:
    """model.train() would also update BatchNorm running statistics of frozen modules; put those back in eval."""
    model.train()
    for m in frozen:
        m.eval()


class L2SP:
    """sum ||w - w0||^2 over backbone parameters."""

    def __init__(self, model: nn.Module):
        self.ref = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith(("rgb.", "depth."))}

    def __call__(self, model: nn.Module) -> torch.Tensor:
        loss = 0.0
        for n, p in model.named_parameters():
            if n in self.ref:
                loss = loss + (p - self.ref[n]).pow(2).sum()
        return loss
