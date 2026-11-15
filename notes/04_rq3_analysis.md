# RQ3 Analysis: Depth-Artifact Injection and Confidence (2026-11-15)

**Script:** `code/analysis/rq3_analysis.py` (`posebench/confidence.py`, `posebench/stats.py`; tests in `tests/test_confidence.py`, 26/26 pass)
**Outputs:** `results/rq3/*.csv`, `results/rq3/analysis_stdout.txt`, `results/figures/fig_rq3_{overall,by_sym,selective,reliability}.png`
**Runs:** six variants × seeds 0, 1, 2, all pm_sym with 20k iterations: clean (= RQ1 pm_sym runs), lowres, gaussian, holes, flying, combined. Batches 02b and 03 completed every run (exit code 0).

## Protocol (agreed 2026-11-14)
- **Accuracy:** same as RQ1.
  - Per-instance AR, averaged over seeds; 95% image-level cluster-bootstrap confidence intervals.
  - Wilcoxon test on the per-image paired differences, Holm correction per family.
  - Comparisons: each variant vs clean, plus combined vs lowres.
- **Confidence:**
  - A pose is **correct** if MSSD < **0.2d** (primary); 0.1d is a sensitivity check.
  - **Ranking quality:** AUROC, AUPRC, and the mean selective precision over coverage (AUPC).
  - **Calibration:** isotonic regression fitted on held-out *synthetic* data only, then applied unchanged to real.
    - Calibration error: ECE (10 equal-width bins) and Brier score.
    - In-domain synthetic ECE uses 2-fold image-level cross-fitting.
  - **Uncertainty:** real-domain metrics have image-level bootstrap confidence intervals (1,000 replicates). Differences vs clean are tested with a paired bootstrap; p-values are two-sided, with Holm correction per metric and threshold. With 1,000 replicates, p < 0.002 is the smallest resolvable value.

## A. Accuracy

| Variant | Real AR [95% CI] | Seed SD | Synthetic AR | Sim − real gap [95% CI] | Relative drop | Real median rotation / translation error |
|---|---|---|---|---|---|---|
| clean | 0.391 [0.374, 0.410] | 0.026 | 0.691 | 0.300 [0.278, 0.322] | 43% | 30.8° / 8.3 mm |
| lowres | 0.562 [0.547, 0.578] | 0.018 | 0.651 | **0.089** [0.068, 0.110] | 14% | 14.4° / 5.8 mm |
| gaussian | 0.424 [0.409, 0.440] | 0.003 | 0.686 | 0.261 [0.241, 0.282] | 38% | 25.8° / 7.5 mm |
| holes | 0.450 [0.434, 0.468] | 0.002 | 0.688 | 0.238 [0.218, 0.260] | 35% | 21.5° / 8.3 mm |
| flying | 0.445 [0.429, 0.462] | 0.007 | 0.687 | 0.242 [0.220, 0.264] | 35% | 24.2° / 7.5 mm |
| combined | **0.563** [0.546, 0.578] | 0.009 | 0.646 | **0.083** [0.063, 0.105] | 13% | 13.7° / 5.9 mm |

1. **Every noise variant improves real AR over clean robustly** (Holm-adjusted p < 1e-4, 3/3 seeds).
   - lowres +0.172 [0.158, 0.184], r = 0.77.
   - combined +0.172 [0.156, 0.186].
   - holes +0.059, flying +0.054, gaussian +0.034.
2. **Combined is no better than lowres alone:** +0.0003 [−0.006, 0.007], p_Holm = 0.46, 1/3 seeds. Holes, flying pixels and Gaussian noise each help when used alone, but add nothing once resolution degradation is present.
   - Interpretation: the dominant sim-to-real depth discrepancy for this sensor is spatial resolution and blockiness. Low-res training also teaches robustness to the other artifacts, since down/up-sampling suppresses fine depth detail, which is exactly where the other artifacts would act.
   - This interpretation is consistent with the data, but no experiment here tests it directly.
3. **The gap is cut by about 70%,** from 0.300 to 0.083–0.089 absolute AR. The cost is a small, significant synthetic loss (−0.040 for lowres, −0.045 for combined, 0/3 seeds better), a classic domain-robustness trade-off. Gaussian, holes and flying leave synthetic AR unchanged (|Δ| ≤ 0.006, n.s. after Holm).
4. **By symmetry class (real):**
   - lowres gains the most on continuous objects (+0.204) and discrete objects (+0.150).
   - It gains the least on asymmetric objects (+0.059).
   - On synthetic data, asymmetric objects lose the most under lowres (0.523 → 0.434). Asymmetric objects depend on fine geometric detail to resolve orientation, and resolution degradation removes it.
5. **By visibility:** the gains are largest at mid visibility (0.5–0.7: 0.199 → 0.420 for lowres, 0.457 for combined) and smallest below 0.3 (0.046 → 0.065–0.079). As in RQ1, heavily occluded instances remain at a floor.

## B. Confidence as a failure detector (real test set, τ = 0.2d)

| Variant | Fraction correct | AUROC [95% CI] | AUPRC | Precision at 25% coverage | ECE (real) [95% CI] | ECE (synthetic, cross-fitted) | Overconfidence (mean predicted − observed) |
|---|---|---|---|---|---|---|---|
| clean | 0.314 | 0.841 [0.829, 0.853] | 0.697 | 0.684 | 0.346 [0.327, 0.365] | 0.022 | +0.346 |
| lowres | 0.523 | **0.878** [0.868, 0.887] | 0.878 | 0.917 | **0.188** [0.175, 0.202] | 0.016 | +0.187 |
| gaussian | 0.356 | 0.821 [0.807, 0.834] | 0.712 | 0.710 | 0.337 | 0.025 | +0.337 |
| holes | 0.357 | 0.838 [0.824, 0.850] | 0.726 | 0.731 | 0.299 | 0.017 | +0.299 |
| flying | 0.364 | 0.820 [0.806, 0.834] | 0.721 | 0.725 | 0.336 | 0.025 | +0.336 |
| combined | 0.527 | 0.869 [0.857, 0.880] | 0.870 | 0.913 | **0.179** [0.165, 0.193] | 0.013 | +0.179 |

6. **Ranking survives the domain shift.** The confidence head ranks real poses well in every variant (AUROC 0.82–0.88, vs 0.94–0.95 on synthetic).
   - Keeping the 20% most confident clean-model poses raises precision from 0.31 to about 0.72 (Fig. `fig_rq3_selective.png`).
   - lowres and combined dominate the precision-coverage curve: precision about 0.92 at 25% coverage, about 0.81 at 50%.
7. **Calibration does not survive the domain shift.**
   - On synthetic data the isotonic-calibrated confidence is near-perfect (cross-fitted ECE 0.013–0.025).
   - On real data, the same map is **systematically overconfident**: the real reliability curve lies below the diagonal in every bin (Fig. `fig_rq3_reliability.png`). For the clean model, ECE is 0.346, and the predicted probability of being correct exceeds the observed rate by 0.35 on average.
   - So the confidence knows *which* poses are better but not *how likely* they are to be correct in the new domain.
8. **lowres and combined roughly halve the calibration shift:** ECE −0.158 and −0.167 vs clean, p_Holm < 0.002. They also improve AUROC (+0.037 and +0.028, p_Holm < 0.002).
   - **Gaussian and flying slightly *worsen* AUROC** (−0.020 and −0.021, p_Holm < 0.002), even though they raise AR. Accuracy and failure detectability are not the same objective. This is a precision-recall trade-off worth reporting.
   - holes reduces ECE (−0.047) without changing AUROC.
9. **Sensitivity at τ = 0.1d:**
   - lowres and combined still reduce ECE (−0.081 and −0.099) and raise AUPRC (+0.18 and +0.22), all with p_Holm < 0.002.
   - The AUROC differences vs clean are no longer significant after Holm correction. With only 8.5% positives for clean, AUROC differences are poorly resolved, which is why 0.2d is the primary threshold.
   - Combined beats lowres on 0.1d AUPRC (+0.044, p_Holm = 0.048) and ECE (−0.018, p_Holm = 0.018). Small evidence that the extra artifacts help the strict, high-precision regime.

## Implications for the paper
1. **The central finding:** matching the *sensor's* depth degradation, mainly resolution, during synthetic training removes about 70% of the sim-to-real gap. The loss formulation (RQ1) changes AR in both domains equally and leaves the gap intact. Together, RQ1 and RQ3 separate a "task-difficulty" factor (the loss) from a "domain-shift" factor (input statistics).
2. **For deployment,** confidence-ranked rejection is usable after domain shift (AUROC ≥ 0.82), but probability thresholds calibrated in simulation are not. Real-domain recalibration with a few labelled real frames is the natural RQ2 extension.
3. **Limitations:**
   - The lowres factor range (3–6) was set by visual comparison, not fitted. The other artifact parameters were calibrated on real-train statistics.
   - One sensor (Primesense) and one dataset.
   - Ground-truth crops.
   - Two objects per symmetry class.
   - Three seeds.
   - The bootstrap p-value resolution is 0.002.
