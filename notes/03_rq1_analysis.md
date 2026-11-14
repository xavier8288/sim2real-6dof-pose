# RQ1 Analysis: Rotation-Loss Formulation (2026-11-14)

**Script:** `code/analysis/rq1_analysis.py` (statistics in `code/posebench/stats.py`, tests in `code/tests/test_stats.py`)
**Outputs:** `results/rq1/*.csv`, `results/rq1/analysis_stdout.txt`, `results/figures/fig_rq1_*.png`
**Runs:** 4 losses × 3 seeds, objects 1, 4, 5, 18, 20, 21, 20k iterations, clean synthetic depth. `pm_sym` seed 0 is `baseline_pm_sym_s0`.

## Statistical protocol
- **Unit:** the per-instance AR score, so a run's AR is exactly the mean of these scores. For each loss, the scores are averaged over seeds before losses are compared.
- **Confidence intervals:** 95% image-level cluster bootstrap with 2,000 replicates. Instances from the same image are not independent.
  - Real test: 748 images, 2,209 instances.
  - Held-out synthetic: 1,708 images, 2,100 instances.
- **Test:** Wilcoxon signed-rank on the per-image mean paired differences.
  - Effect size: matched-pairs rank-biserial correlation r.
  - Holm correction within each family: domain × grouping (overall: 6 pairs; by symmetry class: 18 pairs).
- **Seed consistency:** the number of seeds (out of 3) in which A > B is reported for every pair.
- **Caveat:** the p-values capture test-set sampling uncertainty given the trained models. They do *not* capture training-seed variance, which three seeds cannot estimate reliably. An effect is called **robust** only if it is significant after Holm correction *and* holds in 3/3 seeds.

## Results

### Overall (`summary_overall.csv`, `pairwise.csv`, Fig. `fig_rq1_overall.png`)
| Loss | Real AR [95% CI] | Seed SD | Synthetic AR [95% CI] | Real median rotation error | Real median translation error |
|---|---|---|---|---|---|
| quat_mse | 0.169 [0.160, 0.179] | 0.007 | 0.385 [0.371, 0.398] | 66.2° | 9.9 mm |
| geodesic | 0.207 [0.197, 0.218] | 0.002 | 0.513 [0.500, 0.527] | 59.7° | 10.3 mm |
| pm | 0.268 [0.255, 0.281] | 0.018 | 0.568 [0.553, 0.583] | 51.0° | 9.4 mm |
| pm_sym | **0.391 [0.374, 0.410]** | 0.026 | **0.691 [0.676, 0.706]** | 30.8° | 8.3 mm |

- **The ranking pm_sym > pm > geodesic > quat_mse is robust in both domains.** All 12 pairwise comparisons have Holm-adjusted p < 1e-26, every seed agrees, and |r| ≥ 0.34.
- The largest effect is pm_sym vs quat_mse on real data: +0.222 AR [0.210, 0.235], r = 0.97.

### Sim-to-real gap (`gap.csv`)
| Loss | Synthetic − real AR [95% CI] | Relative drop |
|---|---|---|
| quat_mse | 0.216 [0.199, 0.232] | 56% |
| geodesic | 0.306 [0.289, 0.324] | 60% |
| pm | 0.300 [0.280, 0.320] | 53% |
| pm_sym | 0.300 [0.278, 0.322] | **43%** |

- For geodesic, pm and pm_sym the absolute gap is the same (about 0.30; the intervals overlap). The loss improves both domains by roughly the same amount, without closing the gap.
- pm_sym has the smallest *relative* drop. quat_mse's smaller absolute gap comes from its low synthetic score.

### By symmetry class (`summary_by_sym.csv`, Fig. `fig_rq1_by_sym.png`)
| Real AR | quat_mse | geodesic | pm | pm_sym | pm_sym − pm [95% CI] |
|---|---|---|---|---|---|
| continuous (1, 4) | 0.197 | 0.222 | 0.278 | 0.389 | +0.111 [0.099, 0.122] |
| discrete (5, 20) | 0.094 | 0.137 | 0.206 | **0.442** | **+0.236 [0.214, 0.258]** |
| none (18, 21) | 0.148 | 0.239 | 0.305 | 0.333 | +0.028 [0.010, 0.045], 2/3 seeds |

- **The symmetry-aware term helps most on discrete-symmetric objects.** Without it, the network is penalised for predicting a pose equivalent to the ground truth under a 180° flip. The penalty pushes it toward averaged, invalid poses: on synthetic data, discrete-class AR rises from 0.17 (quat_mse) to 0.65 (pm_sym).
- **Asymmetric objects are the control.** For these objects pm_sym is mathematically identical to pm, so any difference must come from the shared backbone and training randomness. The observed difference is small and not seed-consistent: real 2/3 seeds; synthetic 1/3 seeds, with a different sign. It is therefore not robust. This supports reading the symmetric-class gains as a genuine effect of the loss, not of training variance.
  - Also not robust: on synthetic data, geodesic beats pm on asymmetric objects (0.513 vs 0.478, 0/3 seeds for pm).

### By visible fraction (`summary_by_visib.csv`, Fig. `fig_rq1_by_visib.png`)
| Real AR | quat_mse | geodesic | pm | pm_sym |
|---|---|---|---|---|
| visible 0.1–0.3 | 0.045 | 0.035 | 0.031 | 0.046 |
| 0.5–0.7 | 0.106 | 0.104 | 0.140 | 0.199 |
| 0.9–1.0 | 0.221 | 0.283 | 0.361 | 0.531 |

- **The proposal's hypothesis is not supported.** It predicted that quat_mse would degrade most under occlusion. Instead, all losses collapse to the same floor (about 0.03–0.05 AR) below 30% visibility, and the differences between losses grow with visibility.
- The loss choice matters only when enough of the object is visible to resolve its pose. Under heavy occlusion, the limiting factor is the information in the input, not the loss.

### Rotation-error distribution (Fig. `fig_rq1_rot_error_cdf.png`)
- On real data, pm_sym's advantage lies entirely below about 100°: 50% of instances fall within 30°, against 13–25% for the other losses. Above 100°, all curves coincide.
- So the gain comes from moving moderate errors into the accurate regime, not from removing gross failures.
- The share of gross failures (above 90°, about 25% of real instances) does not depend on the loss. This links to RQ3 and the confidence head: these failures need to be *detected* rather than prevented.

## Implications for the paper
1. RQ1 has a clear, robust result: the loss formulation affects accuracy far more than training randomness does. The best and worst losses differ by about 0.22 real AR, about ten times the seed SD.
2. The loss does **not** reduce the sim-to-real gap in absolute AR (about 0.30 for the three geometric losses). The gap needs another remedy, which motivates RQ2 and RQ3.
3. The hypothesis about occlusion is refuted in its original form. The finding as observed is an interaction between loss and visibility, and the paper should report it that way.
4. **Limitations:**
   - Each symmetry class contains only two objects, so the class effects are confounded with object identity.
   - Three seeds.
   - Ground-truth crops: detection is excluded from the study.
