"""PyTorch dataset over a crop cache (see cache.py).

Model inputs:
  rgb    (3, S, S) float, ImageNet-normalised; colour/blur/noise augmentation in training.
  depth  (2, S, S) float: [clip((d - d_ref) / Z_SCALE, -3, 3) where valid else 0, validity mask].
         Missing depth is therefore explicit to the network rather than encoded as a fake value.
  d_ref  robust reference depth (mm): median of valid depth in the central third of the (noised) crop.
Targets (R, t in camera frame) are returned raw; allocentric/translation encodings are computed on the GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from ..geometry import Z_SCALE_MM
from .depth_noise import DepthNoiseInjector

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
# Used only if a crop has no valid depth at all (rare): a typical T-LESS working distance.
DEPTH_FALLBACK_MM = 800.0


def reference_depth(d: np.ndarray) -> float:
    """Median valid depth in the central third of the crop (falls back to the whole crop, then a constant).

    It is computed from the network *input* (after any injected noise), so it is available at test time; the
    network then only predicts a small depth offset relative to it.
    """
    s = d.shape[0]
    c = d[s // 3: 2 * s // 3, s // 3: 2 * s // 3]
    v = c[c > 0]
    if v.size == 0:
        v = d[d > 0]
    return float(np.median(v)) if v.size else DEPTH_FALLBACK_MM


def select_fewshot(obj_ids: np.ndarray, k: int, seed: int) -> np.ndarray:
    """K distinct cache indices per object, deterministic in (k, seed). Nested: the K=5 set is a subset of K=10."""
    rng = np.random.default_rng(seed)
    out = []
    for o in np.unique(obj_ids):
        idx = np.flatnonzero(obj_ids == o)
        out.append(rng.permutation(idx)[:k])
    return np.sort(np.concatenate(out)) if out else np.zeros(0, int)


class CropDataset(Dataset):
    """One sample = one object crop. `indices` selects a subset of the cache (e.g. a K-shot set).

    With train=True: random colour/blur/pixel-noise augmentation and fresh randomness each call. With
    train=False: no augmentation, and any depth noise is seeded by (seed, index) so evaluation is repeatable.
    """

    def __init__(self, cache_dir: str | Path, obj_index: dict[int, int], indices: np.ndarray | None = None,
                 train: bool = False, noise: DepthNoiseInjector | None = None, seed: int = 0):
        self.dir = Path(cache_dir)
        self.info = json.load(open(self.dir / "info.json"))
        self.depth_unit = float(self.info["depth_unit_mm"])
        meta = np.load(self.dir / "meta.npz")
        self.meta = {k: meta[k] for k in meta.files}
        keep = np.isin(self.meta["obj_id"], list(obj_index))
        base = np.flatnonzero(keep)
        self.indices = base if indices is None else np.asarray(indices)
        self.obj_index = obj_index
        self.train = train
        self.noise = noise
        self.seed = seed
        self._arrays = None  # opened lazily per worker (memmaps are not shared across processes on Windows)
        self.color = v2.Compose([
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.05)], p=0.8),
            v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        ])

    def __len__(self) -> int:
        return len(self.indices)

    def _open(self):
        if self._arrays is None:
            self._arrays = {k: np.load(self.dir / f"{k}.npy", mmap_mode="r") for k in ("rgb", "depth", "mask")}
        return self._arrays

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        arr = self._open()
        rng = np.random.default_rng() if self.train else np.random.default_rng([self.seed, j])
        # 1) read the crop; 2) optional synthetic depth artefacts (paper RQ2); 3) RGB augmentation;
        # 4) normalise RGB; 5) build the 2-channel depth input relative to the reference depth
        rgb = torch.from_numpy(np.array(arr["rgb"][j])).permute(2, 0, 1)  # copy out of the read-only memmap
        depth = arr["depth"][j].astype(np.float32) * self.depth_unit
        if self.noise is not None and self.noise.enabled:
            depth = self.noise(depth, arr["mask"][j], rng)
        if self.train:
            rgb = self.color(rgb)
        rgb = rgb.float() / 255.0
        if self.train:
            rgb = (rgb + torch.randn_like(rgb) * float(rng.uniform(0, 0.03))).clamp(0, 1)
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD

        d_ref = reference_depth(depth)
        valid = depth > 0
        # depth relative to d_ref in units of 100 mm, clipped to +-3 (background far behind the object saturates);
        # missing pixels are 0 here and flagged 0 in the second (validity) channel
        dn = np.where(valid, np.clip((depth - d_ref) / Z_SCALE_MM, -3, 3), 0.0).astype(np.float32)
        depth_in = torch.from_numpy(np.stack([dn, valid.astype(np.float32)]))

        m = self.meta
        return {
            "rgb": rgb, "depth": depth_in, "d_ref": torch.tensor(d_ref, dtype=torch.float32),
            "obj_idx": torch.tensor(self.obj_index[int(m["obj_id"][j])]),
            "R": torch.from_numpy(m["R"][j]).float(), "t": torch.from_numpy(m["t"][j]).float(),
            "K": torch.from_numpy(m["K"][j]).float(), "box": torch.from_numpy(m["box"][j]).float(),
            "visib": torch.tensor(float(m["visib_fract"][j])), "img_w": torch.tensor(float(m["img_w"][j])),
            "index": torch.tensor(j),
        }
