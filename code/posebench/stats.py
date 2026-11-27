"""Statistical utilities for comparing pose-estimation runs evaluated on the same test instances.

Design choices (stated so they can be reported in the paper):
  * Unit of analysis: the per-instance AR score s_i = mean(MSSD-recall, MSPD-recall over thresholds), so the dataset
    AR is exactly mean_i s_i. Seeds of one configuration are averaged per instance before comparing configurations.
  * Instances from the same image share the camera view, lighting and clutter, so they are not independent. Confidence
    intervals use a cluster (image-level) bootstrap and the primary significance test is a Wilcoxon signed-rank test
    on image-level mean differences.
  * Effect size: matched-pairs rank-biserial correlation r_rb in [-1, 1] (Kerby, 2014 [Citation Needed]).
  * Multiplicity: Holm step-down adjustment within a declared family of comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def cluster_ids(keys: np.ndarray) -> np.ndarray:
    """Map arbitrary row keys (e.g. (scene_id, im_id) pairs) to contiguous integer cluster ids."""
    keys = np.asarray(keys)
    if keys.ndim == 2:
        keys = np.array([f"{a}_{b}" for a, b in keys])
    return np.unique(keys, return_inverse=True)[1]


class ClusterBootstrap:
    """Image-level bootstrap of means. Resamples clusters with replacement; the statistic is the instance mean."""

    def __init__(self, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0):
        self.clusters = np.asarray(clusters)
        self.n_clusters = int(self.clusters.max()) + 1
        rng = np.random.default_rng(seed)
        # counts[b, c] = how often cluster c is drawn in replicate b (shared across statistics -> paired CIs)
        draws = rng.integers(0, self.n_clusters, size=(n_boot, self.n_clusters))
        self.counts = np.stack([np.bincount(d, minlength=self.n_clusters) for d in draws]).astype(np.float64)

    def replicates(self, x: np.ndarray) -> np.ndarray:
        """(n_boot,) bootstrap means of x. Computed from per-cluster sums: mean_b = sum_c n_bc S_c / sum_c n_bc N_c."""
        x = np.asarray(x, dtype=np.float64)
        csum = np.bincount(self.clusters, weights=x, minlength=self.n_clusters)
        csize = np.bincount(self.clusters, minlength=self.n_clusters).astype(np.float64)
        return (self.counts @ csum) / (self.counts @ csize)

    def index_replicates(self):
        """Yield instance-index arrays, one per bootstrap replicate (for statistics that are not plain means,
        e.g. AUROC or ECE). Uses the same cluster draws as `replicates`, so paired differences stay paired."""
        order = np.argsort(self.clusters, kind="stable")
        bounds = np.searchsorted(self.clusters[order], np.arange(self.n_clusters + 1))
        for row in self.counts:
            picked = np.flatnonzero(row)
            yield np.concatenate([np.tile(order[bounds[c]:bounds[c + 1]], int(row[c])) for c in picked])

    def ci(self, x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
        """Percentile bootstrap confidence interval of the mean of x."""
        r = self.replicates(x)
        a = (1 - level) / 2
        return float(np.quantile(r, a)), float(np.quantile(r, 1 - a))


@dataclass
class PairedResult:
    """Result of one paired comparison a - b (differences are per instance; the test is per image)."""

    mean_diff: float
    ci_low: float
    ci_high: float
    p_wilcoxon: float
    r_rb: float
    n_clusters: int


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation of paired differences d (zeros dropped)."""
    # r = (sum of ranks of positive differences - sum of ranks of negative ones) / total rank sum;
    # +1 = a better on every image, -1 = b better on every image, 0 = no tendency
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_compare(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, boot: ClusterBootstrap) -> PairedResult:
    """Compare per-instance scores a vs b on identical instances. Test is on image-level mean differences."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    lo, hi = boot.ci(d)
    n_c = int(clusters.max()) + 1
    # average the differences within each image, so the test sees one (independent) value per image
    dc = np.bincount(clusters, weights=d, minlength=n_c) / np.bincount(clusters, minlength=n_c)
    p = float(stats.wilcoxon(dc, zero_method="wilcox").pvalue) if np.any(dc != 0) else 1.0
    return PairedResult(float(d.mean()), lo, hi, p, rank_biserial(dc), n_c)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, dtype=np.float64)
    # sorted p-values p_(1) <= ... <= p_(m) are multiplied by m, m-1, ..., 1; the running max keeps the
    # adjusted values monotone. Controls the family-wise error rate without independence assumptions.
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj
