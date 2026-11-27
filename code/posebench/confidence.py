"""Confidence-as-failure-detector metrics (code "RQ3" = paper RQ2; also used for paper RQ3 recalibration).

A pose is labelled correct if MSSD < tau x object diameter (primary tau = 0.2, sensitivity tau = 0.1). The network's
confidence score (higher = more confident) is evaluated as:
  * ranking quality: AUROC and average precision (AUPRC) for detecting correct poses; selective precision at a
    given coverage (keep the most confident fraction) and its mean over a coverage grid (AUPC);
  * calibration: the raw score is not a probability, so it is mapped to P(correct) by isotonic regression fitted
    on held-out *synthetic* data only, then applied unchanged to the real test set (no real labels used). Expected
    calibration error (ECE, equal-width bins) and Brier score measure the residual miscalibration on real data,
    i.e. the calibration shift caused by the domain gap. In-domain synthetic ECE uses 2-fold image-level
    cross-fitting so it is not evaluated on its own fitting data.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

# coverage = fraction of poses kept after rejecting the least confident ones (0.05, 0.10, ..., 1.00)
COVERAGE_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def correct_label(mssd: np.ndarray, diameter: np.ndarray, tau: float) -> np.ndarray:
    """1 if the pose is correct (MSSD < tau * diameter), else 0."""
    return (np.asarray(mssd) < tau * np.asarray(diameter)).astype(np.int8)


def auroc(conf: np.ndarray, y: np.ndarray) -> float:
    """Probability that a random correct pose has higher confidence than a random wrong one (NaN if one class)."""
    return float(roc_auc_score(y, conf)) if 0 < y.sum() < y.size else float("nan")


def auprc(conf: np.ndarray, y: np.ndarray) -> float:
    """Average precision of retrieving correct poses ranked by confidence."""
    return float(average_precision_score(y, conf)) if y.sum() > 0 else float("nan")


def selective_precision(conf: np.ndarray, y: np.ndarray, grid: np.ndarray = COVERAGE_GRID) -> np.ndarray:
    """Fraction correct among the ceil(c*N) most confident instances, for each coverage c in grid."""
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(y[order]) / np.arange(1, y.size + 1)
    k = np.clip(np.ceil(grid * y.size).astype(int), 1, y.size) - 1
    return cum[k]


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: sum over equal-width bins of (bin share) * |observed rate - mean p|.

    0 = perfectly calibrated; e.g. 0.35 = predicted probabilities are off by 35 points on average.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    tot = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Per-bin mean predicted probability vs observed success rate (points of a reliability diagram)."""
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    return [{"bin": i, "p_mean": float(p[b == i].mean()), "y_mean": float(y[b == i].mean()), "n": int((b == i).sum())}
            for i in range(n_bins) if (b == i).any()]


class IsotonicCalibrator:
    """Monotone map confidence -> P(correct), fitted on one domain and applied to another."""

    def __init__(self):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")

    # Isotonic regression = best-fitting non-decreasing step function; it keeps the confidence ranking
    # (AUROC unchanged) and makes no parametric assumption about the score -> probability curve.
    def fit(self, conf: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.iso.fit(np.asarray(conf, np.float64), np.asarray(y, np.float64))
        return self

    def predict(self, conf: np.ndarray) -> np.ndarray:
        return self.iso.predict(np.asarray(conf, np.float64))


def crossfit_probs(conf: np.ndarray, y: np.ndarray, clusters: np.ndarray, seed: int = 0) -> np.ndarray:
    """2-fold image-level cross-fitted calibrated probabilities (for an honest in-domain ECE)."""
    rng = np.random.default_rng(seed)
    # whole images are assigned to a fold, so instances of one image never sit on both sides
    fold_of_cluster = rng.integers(0, 2, int(clusters.max()) + 1)
    fold = fold_of_cluster[clusters]
    p = np.empty(conf.size)
    for f in (0, 1):
        tr, te = fold != f, fold == f
        p[te] = IsotonicCalibrator().fit(conf[tr], y[tr]).predict(conf[te])
    return p
