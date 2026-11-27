## 4. Results

All accuracy values are seed-mean AR on the 2,209 real test instances or the 2,100 held-out synthetic instances, with 95% image-level cluster-bootstrap intervals in brackets. "Robust" means p_Holm < 0.05 and the same sign in all three seeds (Section 2.8). The results follow the argument of the paper: first the size of the gap, then the three levers in the order loss → sensor → labels, then the mechanism and test-time refinement.

### 4.1 The Baseline Gap

The baseline is the network trained with the symmetry-aware loss on clean synthetic data. It reaches 0.691 [0.676, 0.706] AR on held-out synthetic data and 0.391 [0.374, 0.410] on real data. This is an absolute gap of 0.300 [0.278, 0.322], or a 43% relative drop. On real data the median rotation error is 30.8° and the median translation error 8.3 mm. This gap is the quantity that the remaining sections try to locate.

### 4.2 RQ1: Rotation Loss

*Table 3. AR by rotation loss. Gap = synthetic − real. Class columns are real AR.*

| Loss | Real AR | Synthetic AR | Gap | Continuous | Discrete | None |
|---|---|---|---|---|---|---|
| Quaternion MSE | 0.169 [0.160, 0.179] | 0.385 | 0.216 | 0.197 | 0.094 | 0.148 |
| Geodesic | 0.207 [0.197, 0.218] | 0.513 | 0.306 | 0.222 | 0.137 | 0.239 |
| PM | 0.268 [0.255, 0.281] | 0.568 | 0.300 | 0.278 | 0.206 | 0.305 |
| PM-sym | **0.391** [0.374, 0.410] | **0.691** | 0.300 | **0.389** | **0.442** | **0.333** |

**The loss strongly changes accuracy.** The ordering PM-sym > PM > geodesic > quaternion MSE is robust in both domains: all 12 pairwise comparisons have p_Holm < 10⁻²⁶ and all seeds agree. The largest effect is +0.222 [0.210, 0.235] real AR between the best and worst loss (r = 0.97), about ten times the seed standard deviation.

**The symmetry term acts where theory predicts.** Adding symmetry awareness to point matching gains +0.236 [0.214, 0.258] on discrete-symmetric objects and +0.111 on continuous ones. On asymmetric objects the two losses are mathematically identical. There the difference is +0.028 and is not seed-consistent (2/3 seeds), so the symmetric-class gains are not an artefact of training variance.

**The loss does not change the gap.** The three geometric losses all lose about 0.30 AR between domains, with overlapping intervals. Quaternion MSE has a smaller absolute gap only because its synthetic score is low. A better loss therefore lowers task difficulty in both domains by the same amount, as predicted for conditional ambiguity in Section 1.2.

**The occlusion hypothesis is refuted.** The proposal predicted that quaternion regression would degrade most under occlusion. Instead, all losses fall to the same floor (0.03–0.05 AR) below 30% visibility, and the differences between losses grow with visibility (Fig. 3). The loss matters only when the input contains enough of the object to resolve its pose. About a quarter of real instances have rotation errors above 90° under every loss; these gross failures must be detected rather than prevented (Section 4.3).

![Fig. 3](../../results/figures/fig_rq1_by_visib.png)

*Fig. 3. AR by visible fraction for the four rotation losses (left: real; right: synthetic). Differences between losses appear only when most of the object is visible.*

### 4.3 RQ2: Sensor Artefacts

*Table 4. Depth-artefact variants (PM-sym loss). Confidence metrics are on real data with "correct" defined as MSSD < 0.2d.*

| Variant | Real AR | Synthetic AR | Gap | AUROC | ECE |
|---|---|---|---|---|---|
| Clean | 0.391 | 0.691 | 0.300 | 0.841 | 0.346 |
| Low resolution | 0.562 [0.547, 0.578] | 0.651 | 0.089 | **0.878** | 0.188 |
| Gaussian | 0.424 | 0.686 | 0.261 | 0.821 | 0.337 |
| Holes | 0.450 | 0.688 | 0.238 | 0.838 | 0.299 |
| Flying pixels | 0.445 | 0.687 | 0.242 | 0.820 | 0.336 |
| Combined | **0.563** [0.546, 0.578] | 0.646 | **0.083** | 0.869 | **0.179** |

**Accuracy.**
- Every artefact improves real AR robustly over clean training (p_Holm < 10⁻⁴, 3/3 seeds).
- Resolution dominates: low resolution adds +0.172 [0.158, 0.184] (r = 0.77). Holes, flying pixels and Gaussian noise add only +0.034 to +0.059.
- Combining all four modes adds nothing beyond low resolution alone (+0.0003, p_Holm = 0.46).
- The gap falls from 0.300 to 0.083–0.089, a reduction of about 70%. The price is a small, robust synthetic loss of 0.040–0.045 AR, a typical robustness trade-off.

**Confidence.**
- *Ranking survives the shift.* Real AUROC is 0.82–0.88 in every variant. Keeping the most confident 25% of the combined model's poses raises precision from 0.53 to 0.91.
- *Calibration does not survive.* The isotonic map is nearly perfect on synthetic data (cross-fitted ECE 0.013–0.025). On real data the same map is overconfident in every bin, by 0.35 for the clean model (Fig. 4).
- Low resolution and combined training roughly halve ECE (−0.158 and −0.167, p_Holm < 0.002).
- Gaussian and flying-pixel training *lower* AUROC (−0.020 and −0.021, p_Holm < 0.002) even though they raise AR. Higher accuracy does not imply better failure detection.

![Fig. 4](../../results/figures/fig_rq3_reliability.png)

*Fig. 4. Reliability of the synthetic-fitted confidence on synthetic (green) and real (blue) data for each artefact variant. Real curves lie below the diagonal: the confidence ranks well but overestimates the probability of success.*

### 4.4 RQ3: A Few Real Labels

**Fine-tuning helps, but less once the sensor is simulated** (Fig. 5).
- *Clean source:* fine-tuning gains +0.052 at K = 5 and +0.097 at K = 50 (full fine-tuning; every cell robust).
- *Combined-noise source:* the gain is about four times smaller, +0.008 at K = 5 (not significant) to +0.043 at K = 50.
- The best configuration overall is the combined source with L2-SP at K = 50 (0.608). With full fine-tuning at K = 50, the combined model's gap shrinks to 0.027.

**Simulation is worth more than these labels.** The clean source fine-tuned on 50 frames per object (300 labelled crops) remains 0.075 [0.058, 0.090] below the combined source with no real labels. This holds at every K (p_Holm < 10⁻⁴, 3/3 seeds).

**Regimes: the earliest layers must adapt.**
- On the clean source the ordering is full ≈ L2-SP > partial > frozen. Frozen backbones lose 0.030–0.046 and partial freezing loses 0.009–0.016 relative to full fine-tuning, robustly at every K.
- L2-SP matches full fine-tuning (|Δ| ≤ 0.002) with about 72% less backbone weight drift (‖w − w₀‖² = 23.6 vs 85.7, one seed).
- Forgetting is bounded by replay: synthetic AR falls by 0.013–0.027 in every cell, independent of K.

![Fig. 5](../../results/figures/fig_rq2_ar_vs_k.png)

*Fig. 5. AR against the number of labelled real frames per object for each regularisation regime, from the clean (left) and combined-noise (right) source models; top row real, bottom row synthetic. The dashed line marks the combined source with no real labels.*

**For calibration, labels are better spent on recalibration** (Fig. 6). For the clean source, recalibrating on five frames per object reduces real ECE from 0.346 to 0.209 (p_Holm < 0.002). Fine-tuning with the synthetic calibration map reaches only 0.270 even at K = 50. For the combined source the two are equivalent from K = 10. Some overconfidence remains (about 0.17–0.20 for the clean source). It is of the same order as the difference in success rate between the uncluttered recalibration frames (0.50–0.56) and the cluttered test scenes (0.31). This is the prior shift anticipated in Section 1.2.

![Fig. 6](../../results/figures/fig_rq2_calibration.png)

*Fig. 6. Real-test ECE when K labelled frames are used for fine-tuning (with the synthetic-fitted calibration map) or only for recalibrating the source model.*

### 4.5 Mechanism: Where the Shift Lives

Feature-space divergence agrees with the accuracy results (Fig. 7).
- **The shift is in depth.** In all 17 analysed models, synthetic and real depth features are nearly linearly separable (PAD 1.69–1.89 out of a maximum of 2). RGB features are much less separable (1.22–1.31).
- **Depth PAD tracks the gap.** Its Spearman correlation with the gap is ρ = 0.77, against 0.47 for RGB. This is descriptive, since the runs are not independent.
- **What changes depth PAD.** The loss leaves it unchanged. Low-resolution training lowers it the most (1.69).
- **Invariance is not necessary for robustness.** The combined model fine-tuned at K = 50 has nearly no gap (0.026) but a depth PAD of 1.77. A linear classifier still detects the domain, although the task-relevant directions are aligned.

![Fig. 7](../../results/domain_shift/fig_domain_shift_pad.png)

*Fig. 7. Left: proxy A-distance per stream for each model. Right: PAD against the synthetic-to-real AR gap. Depth features (orange) are far more domain-separable than RGB features (blue), and only depth PAD covaries with the gap.*

### 4.6 Test-Time Geometric Refinement

**Iterating ICP helps our network** (Fig. 8). Real AR rises with every iteration. At k = 20 the robust gains are +0.050 (clean), +0.034 (combined) and +0.036 (combined + L2-SP, K = 50). A single iteration gives only about +0.010, and the curves have not saturated at k = 20. The best deployable result in the study is 0.644, from the fine-tuned model with 20 ICP iterations.

**ICP corrects moderate errors only.** For the combined model, the gain is largest for instances with an initial rotation error of 15–30° (+0.111). It is near zero above 30°, which includes the symmetry failures of Section 4.2. It is negative below 5° (−0.026), because noisy real depth pulls accurate poses away.

**ICP widens the gap.** Synthetic gains (+0.07 to +0.08) exceed real gains. For the fine-tuned model the gap grows from 0.023 to 0.067 [0.044, 0.091]. Restricting scene points to the ground-truth visible mask recovers a further +0.03 to +0.04 on real data, yet real gains still stay below synthetic ones. Clutter and sensor noise therefore both limit refinement.

**ICP harms the accurate RGB reference.** GDRNPP loses 0.061 AR at k = 20, since 80% of its instances start below 5°. Keeping its rotation and refining only translation on segmented depth reverses this: it gains a robust +0.018 to +0.022, for a best real AR in the study of 0.811. This variant plays the same role as GDRNPP's own fast depth refinement, which shifts translation along the viewing ray by a median depth offset and leaves rotation unchanged (shanice-l, n.d.). On unsegmented crop depth there is still no net gain (−0.011).

**Fitness improves failure detection.** A rank-average of network confidence and ICP fitness raises AUROC over confidence alone for every model: +0.035 to +0.071 at k = 0 and +0.039 to +0.087 at k = 20 (p_Holm = 0.02, the bootstrap's resolution limit; 3/3 seeds).

![Fig. 8](../../results/figures/fig_icp_ar_vs_k.png)

*Fig. 8. AR against the number of ICP iterations on real (left) and synthetic (right) data. Solid lines use the crop's depth; dashed lines restrict scene points to the ground-truth visible mask.*

### 4.7 Reference Points and Deployment Cost

*Table 5. Reference points and cost. Latency is the median per instance on a laptop RTX 3500 Ada.*

| System | Real AR | Cost per instance |
|---|---|---|
| Ours, combined noise | 0.563 | 2.7 ms (ONNX Runtime CUDA, batch 1); 5.5 ms (ONNX Runtime CPU) |
| Ours, combined + L2-SP K = 50 | 0.608 | same network |
| … + ICP, k = 20 | 0.644 | + 44–51 ms (batched GPU ICP) |
| GDRNPP, PBR only (RGB) | 0.793 | 13.7 ms (batch 32, network only) |
| … + translation-only ICP on ground-truth mask | 0.811 | + ICP; requires segmentation |
| Ours, one model for all 30 objects (seed 0) | 0.258 (vs 0.362 for the six-object model, seed 0) | same architecture |

The ONNX export is exact: real AR is 0.5630 for both ONNX Runtime CPU and PyTorch fp32. GDRNPP, a much larger RGB-only model, is far better at rotation (median 2.7° vs 13.7°) but worse at translation (8.2 vs 5.9 mm). Adding real training data did not improve it (−0.019 AR). Training one network on all 30 objects lowers real AR on the six study objects by 0.104 [0.089, 0.120] while leaving synthetic AR unchanged. Our per-object results are therefore optimistic for a full-catalogue deployment. For our network, ICP costs about 17 times the network's own batch-1 latency.
