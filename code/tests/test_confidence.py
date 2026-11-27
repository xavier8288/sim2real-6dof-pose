"""Unit tests for posebench.confidence: correctness labels, AUROC, ECE, isotonic calibration and bootstrap
index replicates."""
import numpy as np

from posebench.confidence import (IsotonicCalibrator, auroc, correct_label, crossfit_probs, ece,
                                  selective_precision)
from posebench.stats import ClusterBootstrap


def test_correct_label_threshold():
    y = correct_label(np.array([5.0, 20.0, 19.9]), np.array([100.0, 100.0, 100.0]), 0.2)
    assert list(y) == [1, 0, 1]


def test_perfect_and_random_ranking():
    y = np.array([0, 0, 1, 1])
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    sp = selective_precision(np.array([0.1, 0.2, 0.8, 0.9]), y, np.array([0.5, 1.0]))
    assert list(sp) == [1.0, 0.5]


def test_ece_zero_when_calibrated_and_isotonic_monotone():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert ece(p, y) < 0.01
    conf = rng.normal(size=5000)
    yy = (rng.uniform(size=conf.size) < 1 / (1 + np.exp(-2 * conf))).astype(int)
    q = IsotonicCalibrator().fit(conf, yy).predict(np.sort(conf))
    assert np.all(np.diff(q) >= 0) and q.min() >= 0 and q.max() <= 1
    cf = crossfit_probs(conf, yy, np.arange(conf.size) // 4)
    assert ece(cf, yy) < 0.05


def test_index_replicates_match_mean_replicates():
    rng = np.random.default_rng(2)
    cl = np.repeat(np.arange(50), 3)[rng.permutation(150)]
    x = rng.normal(size=150)
    boot = ClusterBootstrap(cl, 20, seed=0)
    via_idx = np.array([x[i].mean() for i in boot.index_replicates()])
    assert np.allclose(via_idx, boot.replicates(x))
