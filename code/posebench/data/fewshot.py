"""Few-shot real-frame bookkeeping for RQ2.

The few-shot pool is the real `train_primesense` crop cache (isolated objects on a turntable). Each K-shot set is
drawn by `select_fewshot` (nested in K, deterministic in the seed). For hyper-parameter selection we need real frames
that are *not* near-duplicates of any frame a fine-tuning run could see: turntable neighbours differ by only a few
degrees, so a plain index split would leak. `holdout_indices` therefore removes every frame whose symmetry-aware
rotation distance to any selected frame (union over all K <= k_max and all seeds) is below `min_deg`.
"""
from __future__ import annotations

import numpy as np

from .torch_dataset import select_fewshot


def fewshot_union(obj_ids: np.ndarray, k_max: int, seeds: list[int]) -> np.ndarray:
    """Positions (into obj_ids) used by any K <= k_max set for any seed (sets are nested in K)."""
    return np.unique(np.concatenate([select_fewshot(obj_ids, k_max, s) for s in seeds]))


def sym_rotation_distance(Ra: np.ndarray, Rb: np.ndarray, sym_R: np.ndarray) -> np.ndarray:
    """(A, B) matrix of min_s angle(Ra_i, Rb_j S_s) in degrees. sym_R: (S, 3, 3) rotation parts of symmetries."""
    # trace(Ra^T Rb S) for all pairs and symmetries
    # angle(Ra, Rb S) = arccos((trace(Ra^T Rb S) - 1) / 2); the minimum angle is the maximum cosine over S
    RbS = np.einsum("bij,sjk->sbik", Rb, sym_R)                 # (S, B, 3, 3)
    tr = np.einsum("aji,sbji->sab", Ra, RbS)                    # trace(Ra^T (Rb S))
    cos = np.clip((tr - 1.0) / 2.0, -1.0, 1.0).max(axis=0)
    return np.degrees(np.arccos(cos))


def holdout_indices(obj_ids: np.ndarray, R: np.ndarray, sym_by_obj: dict[int, np.ndarray], k_max: int,
                    seeds: list[int], min_deg: float) -> np.ndarray:
    """Positions of frames far (> min_deg, symmetry-aware) from every frame any fine-tuning run may use."""
    used = np.zeros(len(obj_ids), bool)
    used[fewshot_union(obj_ids, k_max, seeds)] = True
    keep = []
    for o in np.unique(obj_ids):  # per object: compare every unused frame with every used frame of that object
        pos = np.flatnonzero(obj_ids == o)
        u, c = pos[used[pos]], pos[~used[pos]]
        if c.size == 0:
            continue
        d = sym_rotation_distance(R[c], R[u], sym_by_obj[int(o)]).min(axis=1) if u.size else np.full(c.size, 180.0)
        keep.append(c[d > min_deg])
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
