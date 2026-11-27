"""Unit tests for posebench.stats: Holm adjustment, rank-biserial effect size, cluster bootstrap, and that a
paired comparison detects a known shift."""
import numpy as np

from posebench.stats import ClusterBootstrap, cluster_ids, holm, paired_compare, rank_biserial


def test_holm_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    # sorted 0.01,0.03,0.04,0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert np.allclose(holm(p), [0.04, 0.09, 0.09, 0.20])


def test_rank_biserial_extremes():
    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([-1.0, -2.0])) == -1.0


def test_cluster_bootstrap_mean_and_coverage():
    rng = np.random.default_rng(0)
    cl = np.repeat(np.arange(200), 5)
    x = rng.normal(0.5, 0.1, cl.size)
    boot = ClusterBootstrap(cl, 1000, seed=0)
    lo, hi = boot.ci(x)
    assert lo < x.mean() < hi and hi - lo < 0.05
    # constant data -> degenerate interval
    assert boot.ci(np.full(cl.size, 0.3)) == (0.3, 0.3)


def test_cluster_ids_and_paired_detects_shift():
    keys = np.array([[1, 1], [1, 1], [1, 2], [2, 1]])
    assert list(cluster_ids(keys)) == [0, 0, 1, 2]
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(100), 3)
    b = rng.uniform(0, 1, cl.size)
    r = paired_compare(b + 0.1, b, cl, ClusterBootstrap(cl, 500))
    assert abs(r.mean_diff - 0.1) < 1e-9 and r.p_wilcoxon < 1e-6 and r.r_rb == 1.0
