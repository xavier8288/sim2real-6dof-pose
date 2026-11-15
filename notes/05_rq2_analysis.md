# RQ2 Analysis: Few-Shot Real-Data Fine-Tuning and Recalibration (2026-11-15)

**Script:** `code/analysis/rq2_analysis.py` (`--prep` evaluates the source models on the real few-shot pool)
**Outputs:** `results/rq2/*.csv`, `results/rq2/analysis_stdout.txt`, `results/figures/fig_rq2_{ar_vs_k,calibration}.png`
**Runs:** batches 04a (clean source) and 04b (combined source): 96 runs, all exit code 0, 09:59–16:59, 4.4 min per run.
**Pilots:** `results/rq2/pilot_realonly.csv` and `pilot_mix.csv`; see WORKLOG "Day 5: RQ2 design and pilots".

## Protocol (agreed 2026-11-15)
- **Grid:** source {clean, combined} × K {5, 10, 20, 50} real frames per object × regime {full, partial, frozen, l2sp} × seeds {0, 1, 2}.
  - K = 0 is the source model.
  - Seed s fine-tunes the seed-s source model on the seed-s K-shot set; sets are nested in K.
- **Fine-tuning:** 1,500 iterations, lr 1e-4, batch size 64, warm-up 50 steps, cosine decay.
  - **Every batch is 50% real K-shot frames and 50% synthetic PBR replay.** Pure real fine-tuning memorised the frames and forgot the synthetic domain in the pilot, so it was rejected.
  - Synthetic replay uses the source model's depth noise; real frames are never noised.
  - The iteration budget was chosen on 886 held-out real-train frames, never on the test set.
- **Few-shot pool:** `train_primesense`, isolated objects on a turntable (no clutter or occlusion). The test set is cluttered `test_primesense` scenes.
- **Accuracy statistics:** same as RQ1/RQ3. The Holm-corrected families are:

| Family | What it compares | Domains |
|---|---|---|
| `ft_vs_source` | every fine-tuned cell vs its source | real and synthetic |
| `regime_vs_full` | each regime vs full fine-tuning, same source and K | real |
| `combined_vs_clean` | combined vs clean source, same regime and K | real and synthetic |
| `clean_ft_vs_combined0` | clean source + full fine-tuning at K vs combined source at K = 0 | real |

- "Robust" = p_Holm < 0.05 **and** 3/3 seeds agree.
- **Confidence:** a pose counts as correct if MSSD < 0.2d.
  - *sim_cal:* isotonic regression fitted on held-out synthetic data, applied to real (as in RQ3).
  - *recal_only:* **no fine-tuning**. The K = 0 source is recalibrated with isotonic regression on its own predictions for the same K labelled real frames.
  - ECE gets image-level bootstrap CIs (1,000 replicates) and paired bootstrap p-values, Holm-corrected.

## A. Accuracy (real test AR, mean of 3 seeds)

| Source | Regime | K = 0 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| clean | full | 0.391 | 0.442 | 0.465 | 0.475 | **0.488** |
| clean | l2sp | | 0.443 | 0.464 | 0.477 | 0.488 |
| clean | partial | | 0.433 | 0.449 | 0.462 | 0.477 |
| clean | frozen | | 0.412 | 0.425 | 0.431 | 0.442 |
| combined | full | 0.563 | 0.571 | 0.583 | 0.596 | 0.606 |
| combined | l2sp | | 0.569 | 0.584 | 0.601 | **0.608** |
| combined | partial | | 0.568 | 0.578 | 0.591 | 0.603 |
| combined | frozen | | 0.571 | 0.574 | 0.585 | 0.590 |

The sim − real gap for full fine-tuning goes from 0.300 to 0.186 (clean, K = 50) and from 0.083 to 0.027 (combined, K = 50).

1. **Few-shot fine-tuning robustly improves real AR, increasing monotonically in K.**
   - Clean source: +0.052 at K = 5 to +0.097 at K = 50 (full fine-tuning), every cell robust.
   - Combined source: the gain is about four times smaller, +0.008 at K = 5 (n.s.) to +0.043 at K = 50 (robust from K = 10 for full and l2sp, from K = 20 for every regime).
   - **Interpretation:** real frames and simulated sensor noise address largely the *same* discrepancy. The sensor-level shift is already absorbed by the combined source, leaving less for real data to fix. The effects are still partly additive: combined + l2sp at K = 50 is the best configuration overall (0.608).
2. **Simulated sensor noise is worth more than 50 labelled real frames per object.**
   - Clean + full fine-tuning at K = 50 (300 labelled real crops) is still 0.075 [0.058, 0.090] below the combined source at K = 0.
   - That holds at every K, p_Holm < 1e-4, 3/3 seeds.
   - **Caveat:** the real frames are uncluttered turntable views. With in-domain cluttered frames the exchange rate could differ.
3. **Regimes: the backbone must adapt.**
   - On the clean source, frozen backbones lose 0.030–0.046 vs full fine-tuning, and partial freezing (conv1–layer2) loses 0.009–0.016. Both are robust at every K.
   - The ordering full ≈ l2sp > partial > frozen means the earliest layers matter. This is consistent with RQ3: the shift lives in low-level depth statistics (resolution and blockiness), so the low-level filters must change.
   - On the combined source the regime differences shrink to at most 0.016 (frozen still worst at K ≥ 10), consistent with a smaller remaining low-level shift.
4. **L2-SP: same accuracy, much less drift.**
   - It is indistinguishable from full fine-tuning on the clean source (|Δ| ≤ 0.002, n.s.). On the combined source it is marginally better at K = 20 (+0.005, robust).
   - The penalty was active: backbone ‖w − w₀‖² after K = 50 is 23.6 for l2sp vs 85.7 for full and 83.6 for partial (seed 0).
   - So roughly 70% of the unconstrained weight drift is not needed for the accuracy gain. This is a single-seed diagnostic, reported as such.
5. **Forgetting is small and roughly constant.**
   - Synthetic AR falls by 0.013–0.027 in every cell (robust, 0/3 seeds better), independent of K. The replay half of each batch bounds it.
   - Frozen backbones forget the most on the clean source (−0.026 at K = 20–50): the heads compensate for frozen features by moving away from the synthetic optimum.
6. **By symmetry class (real, full fine-tuning, K = 0 → 50):**
   - **Clean source:** continuous +0.113, discrete +0.059, asymmetric +0.076.
   - **Combined source:** continuous +0.059, asymmetric +0.032, but **discrete objects do not improve** (0.588 → 0.590).
   - The remaining error on discrete-symmetric objects is not a sensor-domain problem that real frames can fix. It is consistent with the symmetry-ambiguity floor seen in RQ1 (about 25% of errors above 90°).

## B. Confidence: spend K labels on fine-tuning or on recalibration? (τ = 0.2d)

| Source | K | Full fine-tuning, synthetic calibration: real ECE | Recalibration only: real ECE [95% CI] | Full fine-tuning: AUROC |
|---|---|---|---|---|
| clean | 0 | 0.346 | n/a | 0.841 |
| clean | 5 | 0.323 | **0.209** [0.192, 0.226] | 0.869 |
| clean | 50 | 0.270 | **0.171** [0.154, 0.189] | 0.872 |
| combined | 0 | 0.179 | n/a | 0.869 |
| combined | 5 | 0.161 | 0.173 | 0.888 |
| combined | 50 | 0.143 | 0.143 | 0.903 |

7. **For calibration, a handful of labels is best spent on recalibration.**
   - On the clean source, recalibrating on just 5 real frames per object cuts real ECE from 0.346 to 0.209 (−0.137, p_Holm < 0.002).
   - Fine-tuning with synthetic calibration only reaches 0.270 even at K = 50. Recalibration beats it at every K (p_Holm < 0.002), and the same holds at τ = 0.1d.
   - On the combined source the two are equivalent for K ≥ 10 (n.s.).
     - At τ = 0.1d, recalibration is again better for K ≥ 10 (+0.011 to +0.044 ECE in its favour, p_Holm ≤ 0.016). Fine-tuning is better only at K = 5 (−0.020).
   - Fine-tuning does improve *ranking*: AUROC rises from 0.841 to 0.87 (clean) and from 0.869 to 0.90 (combined).
   - The two levers are complementary: fine-tuning for accuracy and ranking, recalibration for probabilities.
8. **Recalibration leaves residual overconfidence because of label (prior) shift.**
   - The real-train frames used to fit the recalibration are uncluttered. Their success rate is 0.50–0.56 for the clean source (0.67–0.77 for combined), vs 0.31 (0.53) on the cluttered test set.
   - The isotonic map therefore inherits a too-high P(correct). The remaining overconfidence (about +0.17–0.20 clean, +0.13–0.15 combined) is of the same order as this base-rate difference.
   - **Implication:** recalibration data must match the *deployment* conditions (clutter, occlusion), not just the sensor. A prior-shift correction, such as re-estimating the base rate on unlabelled deployment data, is a natural extension [Citation Needed].
9. **Frozen-backbone fine-tuning *worsens* calibration at small K** on the clean source (ECE 0.346 → 0.402 at K = 5). Head-only adaptation changes the confidence scale without improving the features, so the synthetic-fitted map no longer applies.

## Implications for the paper
1. **RQ2 answer.**
   - Few real frames help, but much less than matching sensor noise in simulation.
   - Their benefit shrinks once the simulation already models the sensor, so the two act largely as substitutes.
   - Among regularisers, keeping the backbone trainable matters most; L2-SP gives the same accuracy with far less weight drift; freezing hurts.
   - Replay of synthetic data (mixed batches) is *necessary*: without it, fine-tuning memorises and forgets (pilot 1).
2. **Narrative across the three RQs:**
   - The loss (RQ1) changes task difficulty in both domains equally.
   - Input-statistics matching (RQ3) and real-data adaptation (RQ2) close the domain gap, in diminishing order of efficiency per unit of cost.
   - Calibration needs labels from the deployment *conditions*, not only the deployment *sensor*.
3. **Limitations:**
   - The few-shot pool lacks clutter, so prior shift drives the recalibration results.
   - One iteration budget and learning rate for all cells; the L2-SP weight was fixed a priori.
   - The weight-drift diagnostic uses one seed.
   - Isotonic regression on K = 5 frames per object (30 points) is a high-variance estimator.
   - Three seeds.
