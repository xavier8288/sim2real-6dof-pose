"""Physically motivated depth-artifact injection for structured-light sensors (RQ3).

Modes (composable): "lowres", "gaussian", "holes", "flying". "combined" = all four, applied in that order.

  lowres    Loss of effective lateral resolution: structured-light depth is computed by block matching over a
            correlation window, so real depth edges are blocky and thin structures disappear. Simulated by
            nearest-neighbour downsampling by a factor f ~ U(f_min, f_max) and nearest-neighbour upsampling.
  gaussian  Axial noise whose std grows quadratically with range, sigma(z) = a + b * (z / 1000)^2 mm, the
            functional form commonly reported for structured-light / triangulation sensors [Citation Needed].
  holes     Missing measurements ("black holes"). The target hole ratio inside the object mask is drawn from an
            empirical distribution measured on *real training* frames (never the test set). Holes are spatially
            coherent blobs: a smooth low-frequency random field plus a bias towards object boundaries, thresholded
            so that the hole ratio inside the mask matches the target. The same threshold is applied to the
            background.
  flying    Flying pixels on depth discontinuities: in a thin band around the visible mask boundary, a fraction
            p ~ U(0, p_max) of pixels is replaced by a convex combination of foreground and background depth.

All operations act on a depth crop in millimetres (0 = missing) and the visible mask crop of the same instance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODES = ("lowres", "gaussian", "holes", "flying")


@dataclass
class DepthNoiseConfig:
    modes: tuple[str, ...] = ()
    p_apply: float = 0.8  # per-sample probability of applying each enabled mode
    gauss_a_mm: float = 0.5
    gauss_b_mm: float = 2.0
    hole_ratio_samples: np.ndarray | None = field(default=None, repr=False)  # empirical target hole ratios
    hole_field_res: int = 6
    hole_edge_bias: float = 0.6
    flying_p_max: float = 0.25
    flying_band_px: int = 2
    lowres_f_min: float = 3.0
    lowres_f_max: float = 6.0

    @classmethod
    def from_dict(cls, d: dict, final_dir: Path) -> "DepthNoiseConfig":
        modes = d.get("modes", [])
        if modes == "combined" or modes == ["combined"]:
            modes = list(MODES)
        cfg = cls(modes=tuple(modes), **{k: v for k, v in d.items() if k not in ("modes", "hole_stats_csv")})
        if "holes" in cfg.modes:
            import pandas as pd
            csv = final_dir / d.get("hole_stats_csv", "results/eda/instance_stats_train_primesense.csv")
            cfg.hole_ratio_samples = pd.read_csv(csv)["hole_ratio"].dropna().to_numpy()
        for m in cfg.modes:
            if m not in MODES:
                raise ValueError(f"unknown depth-noise mode {m!r}")
        return cfg


class DepthNoiseInjector:
    def __init__(self, cfg: DepthNoiseConfig):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return len(self.cfg.modes) > 0

    def __call__(self, depth: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        d = depth.astype(np.float32, copy=True)
        for mode in [m for m in MODES if m in self.cfg.modes]:  # fixed physical order
            if rng.random() > self.cfg.p_apply:
                continue
            d = getattr(self, f"_{mode}")(d, mask.astype(bool), rng)
        return d

    # ------------------------------------------------------------------ modes
    def _lowres(self, d: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = d.shape
        f = rng.uniform(self.cfg.lowres_f_min, self.cfg.lowres_f_max)
        small = cv2.resize(d, (max(2, round(w / f)), max(2, round(h / f))), interpolation=cv2.INTER_NEAREST)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    def _gaussian(self, d: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        valid = d > 0
        sigma = self.cfg.gauss_a_mm + self.cfg.gauss_b_mm * (d / 1000.0) ** 2
        d[valid] += (rng.standard_normal(d.shape).astype(np.float32) * sigma)[valid]
        return d

    def _holes(self, d: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not mask.any():
            return d
        target = float(rng.choice(self.cfg.hole_ratio_samples)) if self.cfg.hole_ratio_samples is not None \
            else float(rng.beta(0.5, 8.0))
        if target <= 0:
            return d
        h, w = d.shape
        r = self.cfg.hole_field_res
        smooth = cv2.resize(rng.random((r, r)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        # distance to the mask boundary, normalised to [0, 1]; small near the boundary
        m8 = mask.astype(np.uint8)
        dist_in = cv2.distanceTransform(m8, cv2.DIST_L2, 3)
        dist_out = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 3)
        dist = np.minimum(np.where(mask, dist_in, dist_out), 0.25 * w) / (0.25 * w)
        score = (1 - self.cfg.hole_edge_bias) * smooth + self.cfg.hole_edge_bias * dist
        thr = np.quantile(score[mask], min(target, 1.0))
        d[score <= thr] = 0.0
        return d

    def _flying(self, d: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        k = 2 * self.cfg.flying_band_px + 1
        kernel = np.ones((k, k), np.uint8)
        m8 = mask.astype(np.uint8)
        band = (cv2.dilate(m8, kernel) > 0) & ~(cv2.erode(m8, kernel) > 0)
        valid = d > 0
        cand = band & valid
        if not cand.any():
            return d
        big = np.where(valid, d, 1e6).astype(np.float32)
        fg = cv2.erode(big, np.ones((5, 5), np.uint8))  # local min depth = nearer surface
        bg = cv2.dilate(np.where(valid, d, 0).astype(np.float32), np.ones((5, 5), np.uint8))  # farther surface
        p = rng.uniform(0.0, self.cfg.flying_p_max)
        pick = cand & (rng.random(d.shape) < p) & (fg < 1e6) & (bg > fg)
        alpha = rng.random(d.shape).astype(np.float32)
        d[pick] = (alpha * fg + (1 - alpha) * bg)[pick]
        return d
