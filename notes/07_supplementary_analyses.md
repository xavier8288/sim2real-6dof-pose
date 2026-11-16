# Supplementary Analyses: GDRNPP Reference, 6- vs 30-Object Model, Feature-Space Domain Shift (2026-11-15)

## 1. GDRNPP reference (time-box: succeeded)
**Code:** `code/gdrnpp/` (official repo cloned to `gdrnpp_bop2022/`, git-ignored; `gdrn_infer.py` wrapper; `download_weights.py`; separate venv `.venv` that links the main venv's torch)
**Outputs:** `results/runs/gdrnpp_{tlessPbrSO,tlessSO}/` (per_instance.csv, metrics.json, poses.npz, timing.json)

- **Models:** official pretrained single-object GDRNPP (ConvNeXt-Base backbone, geometry heads and a learned Patch-PnP head) for objects 1, 4, 5, 18, 20, 21.
  - `tlessPbrSO`: trained on PBR only.
  - `tlessSO`: PBR plus real `train_primesense`, mixed at `TRAIN2_RATIO = 0.3`. That's the same remedy for real-data scarcity as our RQ2 mixed batches.
  - Reference: Liu et al., 2025, TPAMI (arXiv 2102.12145 per the repository README; verify before citing).
- **Why a wrapper:**
  - The official pipeline requires Linux, detectron2, mmcv-full and compiled CUDA extensions.
  - The network forward pass needs none of them, so the wrapper imports the official model modules unchanged and stubs only absent training and logging dependencies.
  - It reproduces GDRNPP's test-time ROI preprocessing: GT amodal box clipped to the image, pad scale 1.5, 256 × 256 input, 64 × 64 2D-coordinate maps, BGR/255.
  - Checkpoints load with no missing or unexpected keys.
- **Protocol:** the same 2,209 real test instances as our network; detection-free (GT boxes); RGB only (no depth refinement); errors computed with our metric code.

| Model | Real AR | AR_MSSD | AR_MSPD | Median rotation / translation error |
|---|---|---|---|---|
| GDRNPP, PBR only (RGB) | **0.793** | 0.671 | 0.916 | 2.7° / 8.2 mm |
| GDRNPP, PBR + real (RGB) | 0.774 | 0.644 | 0.904 | 2.8° / 10.0 mm |
| Ours, combined + l2sp K = 50 (RGB-D) | 0.608 | | | |
| Ours, combined (RGB-D) | 0.563 | | | 13.7° / 5.9 mm |

- **Interpretation:**
  - GDRNPP's dense geometric correspondence and its much larger backbone and training budget give far better *rotation* (median 2.7° vs 13.7°).
  - Our depth-anchored translation is *better* in median (5.9 vs 8.2 mm). As an RGB-only method, GDRNPP's weaker component is depth along the optical axis (AR_MSSD 0.67 vs AR_MSPD 0.92). This motivates applying the ICP study to GDRNPP poses.
  - Adding real `train_primesense` data did **not** help GDRNPP (−0.019 AR, lower on every object). This is consistent with our RQ2 finding that uncluttered turntable frames add little once synthetic training already matches the sensor. It is descriptive only: one model per object, and other training details may differ.
- **Latency:** 13.7 ms per instance (batch of 32, free GPU, network only). The 234 ms measured for the PBR-only run was taken while the GPU was shared with two other jobs and is not valid.
- **Limitations:** GT ROIs; no detector; RGB only.

## 2. 6-object vs 30-object model (paired, same instances)
**Script:** `code/analysis/six_vs_thirty.py` · **Outputs:** `results/six_vs_thirty/`

- **Real:** all 2,209 six-object test instances are also in the 30-object test cache.
  - 30-object model 0.258 vs 6-object model 0.362 (seed 0): Δ −0.104 [−0.120, −0.089], p < 1e-4, r_rb = −0.60.
  - Against the 3-seed mean (0.391): Δ −0.133.
  - Worse on **every** object (Holm p ≤ 0.017): object 5 −0.24, object 21 −0.20, object 20 −0.17, object 18 −0.14, object 4 −0.10, object 1 −0.03.
- **Synthetic:** 607 matched held-out instances. 0.785 vs 0.792, Δ −0.007 [−0.023, 0.009], n.s.
- **Interpretation:**
  - Adding 24 objects (with 100k iterations) does **not** cost synthetic accuracy on the study objects, but it substantially worsens their real-domain transfer. The per-object sim-to-real gap grows from 0.43 to 0.53 on these matched instances.
  - So the 6-object results are an **optimistic** per-object estimate for a 30-object deployment.
  - Plausible mechanism (untested): more visually similar classes share a fixed-capacity backbone, so features become more specialised to synthetic appearance.
- **Caveats:**
  - The 30-object model has one seed.
  - The matched synthetic subset is small and not representative (synthetic AR 0.79 vs 0.69 overall), because the two validation caches were sampled independently.

## 3. Feature-space domain shift
**Script:** `code/analysis/domain_shift.py` · **Outputs:** `results/domain_shift/shift.csv`, `fig_domain_shift_{pad,tsne}.png`

- **Method:**
  - Global-pooled backbone features (RGB stream 512-d, depth stream 512-d, before fusion) on held-out synthetic (val_pbr) and real test data, object-balanced (1,472 per domain).
  - **Proxy A-distance (PAD):** from a logistic-regression domain classifier, image-grouped 5-fold CV.
  - **MMD²:** RBF kernel, median heuristic.
  - 17 runs across RQ1–RQ3.
- **Sanity check passed:** frozen-backbone fine-tuning has exactly the source model's PAD and MMD.

| Run (seed 0 unless noted) | PAD RGB | PAD depth | MMD² depth | Sim − real gap |
|---|---|---|---|---|
| clean pm_sym (3 seeds) | 1.26–1.31 | 1.86–1.89 | 0.107–0.123 | 0.28–0.33 |
| RQ1 losses (quat_mse, geodesic, pm) | 1.24–1.26 | 1.81–1.87 | 0.08–0.12 | 0.20–0.31 |
| lowres | 1.22 | **1.69** | 0.108 | 0.107 |
| combined (3 seeds) | 1.23–1.27 | 1.75–1.83 | 0.081–0.094 | 0.07–0.10 |
| clean + full fine-tuning K = 50 | 1.30 | 1.78 | 0.068 | 0.199 |
| combined + full fine-tuning K = 50 | 1.23 | 1.77 | 0.068 | 0.026 |

1. **The depth stream is far more domain-separable than the RGB stream.**
   - In every model, synthetic and real are nearly linearly separable in depth features (PAD 1.69–1.89 of a maximum of 2) but much less so in RGB features (1.22–1.31).
   - This independently confirms RQ3's conclusion that the dominant sim-to-real discrepancy for this sensor is in *depth*.
   - Note that the RGB-only GDRNPP transfers well (Section 1).
2. **Depth-stream shift tracks the accuracy gap.**
   - Spearman ρ(PAD_depth, gap) = 0.77 (17 runs, not independent, so descriptive), vs ρ = 0.47 for RGB.
   - Loss choice (RQ1) leaves depth PAD unchanged.
   - lowres and combined training reduce it, as does real-data fine-tuning (MMD² depth 0.12 → 0.07).
3. **But features stay separable even when the gap is nearly closed.**
   - Combined + fine-tuning has gap 0.026 yet depth PAD 1.77.
   - A linear domain classifier detects *any* difference. Accuracy needs only the task-relevant directions to align. Domain *invariance* is therefore not necessary for domain *robustness*. This argues against reading PAD or MMD as a direct proxy for transfer, and it is a nuance worth stating in the discussion.
4. **t-SNE (`fig_domain_shift_tsne.png`):** clean depth features form disjoint synthetic and real clusters. With combined noise and fine-tuning, the real points move into the synthetic manifold's interior, but the separation remains visible.
