"""ObjectBank: per-object geometry as padded torch tensors, shared by losses and metrics.

Objects have different numbers of model points and symmetry transforms. To evaluate a batch with mixed objects in
one tensor operation, every object is padded to the same N points and S symmetries; a per-sample object index then
gathers the right rows (e.g. `bank.points[obj_idx]`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data.bop_dataset import BopDataset


@dataclass
class ObjectBank:
    obj_ids: list[int]
    diameters: torch.Tensor  # (O,)
    points: torch.Tensor  # (O, N, 3) sampled model points (mm), for losses
    sym: torch.Tensor  # (O, S, 4, 4) symmetry transforms, padded with identity
    # Padding with the identity is harmless: losses and metrics take a *minimum* over symmetries, and the identity
    # is always a valid symmetry, so repeating it never changes the minimum.
    sym_class: list[str]

    @property
    def index(self) -> dict[int, int]:
        return {o: i for i, o in enumerate(self.obj_ids)}

    def to(self, device) -> "ObjectBank":
        return ObjectBank(self.obj_ids, self.diameters.to(device), self.points.to(device), self.sym.to(device),
                          self.sym_class)

    @classmethod
    def build(cls, ds: BopDataset, obj_ids: list[int], n_points: int, continuous_steps: int,
              seed: int = 0) -> "ObjectBank":
        """n_points <= 0 keeps all vertices (padded by repetition so every object has the same N)."""
        rng = np.random.default_rng(seed)
        models = [ds.object_model(o) for o in obj_ids]
        n = max(len(m.points) for m in models) if n_points <= 0 else n_points
        pts, syms = [], []
        for m in models:
            if n_points <= 0:  # keep every vertex once, pad by repeating (max/min-based metrics are unaffected)
                idx = np.concatenate([np.arange(len(m.points)), np.arange(n - len(m.points)) % len(m.points)])
            else:
                idx = rng.choice(len(m.points), n, replace=len(m.points) < n)
            pts.append(m.points[idx])
            # continuous symmetries (e.g. a cylinder) are discretised into `continuous_steps` rotations
            syms.append(m.symmetry_transforms(continuous_steps))
        s_max = max(len(s) for s in syms)
        sym = np.stack([np.concatenate([s, np.repeat(np.eye(4)[None], s_max - len(s), 0)]) for s in syms])
        return cls(obj_ids=list(obj_ids),
                   diameters=torch.tensor([m.diameter for m in models], dtype=torch.float32),
                   points=torch.tensor(np.stack(pts), dtype=torch.float32),
                   sym=torch.tensor(sym, dtype=torch.float32),
                   sym_class=[m.symmetry_class for m in models])
