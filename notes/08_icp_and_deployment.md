# ICP Refinement Study and Deployment Cost (2026-11-16)

## Part 1: Iterative ICP refinement (does iterating the point-cloud matching improve pose accuracy?)
**Design:** `06_icp_refinement_plan.md` (hypotheses H1–H4, agreed 2026-11-15)
**Code:**
- `code/posebench/refine/icp.py`: batched trimmed point-to-point ICP; per-instance reference implementation and tests in `tests/test_icp.py`.
- `code/analysis/icp_study.py`.

**Outputs:**
- `results/icp/{summary,tests_vs_k0,gap,by_initial_error,failure_detection,failure_detection_tests}.csv`
- `results/icp/raw/*.csv.gz`, `results/icp/analysis_stdout.txt`
- `results/figures/fig_icp_ar_vs_k.png`

**Groups:**
- clean pm_sym (3 seeds); combined noise (3 seeds); combined + l2sp fine-tuning K = 50 (3 seeds).
- GDRNPP PBR-only and PBR + real (1 model each, real data only).

**Variants:**
- *crop:* scene points from the 128² crop depth within ±1 diameter of the initial depth (deployable).
- *oracle:* scene points restricted to the ground-truth visible mask (upper bound without clutter).

**Iterations:** k ∈ {0, 1, 2, 3, 5, 10, 20}, with the trimming threshold shrinking from 0.2d to 0.05d.

**Sanity check:** k = 0 reproduces every evaluation AR exactly (e.g. clean 3-seed real 0.391, GDRNPP 0.793).

### Results (AR, seed mean; real test 2,209 instances, held-out synthetic 2,100)

| Group | Domain | k = 0 | k = 1 | k = 5 | k = 20 (crop) | k = 20 (oracle) |
|---|---|---|---|---|---|---|
| clean | real | 0.391 | 0.401 | 0.418 | **0.441** | 0.469 |
| combined | real | 0.563 | 0.574 | 0.584 | **0.596** | 0.636 |
| combined + fine-tuning K = 50 | real | 0.608 | 0.619 | 0.628 | **0.644** | 0.685 |
| GDRNPP PBR | real | 0.793 | 0.777 | 0.748 | **0.733** | 0.778 |
| GDRNPP PBR + real | real | 0.774 | 0.759 | 0.735 | **0.721** | 0.764 |
| clean | synthetic | 0.691 | 0.689 | 0.720 | 0.760 | 0.788 |
| combined | synthetic | 0.646 | 0.645 | 0.678 | 0.720 | 0.751 |
| combined + fine-tuning | synthetic | 0.631 | 0.632 | 0.666 | 0.711 | 0.742 |

1. **Answer to the question: yes for our network, and more iterations help more. For GDRNPP, no.**
   - For our three model groups, real AR rises with every iteration count. At k = 20 (crop) the gains are:
     - clean +0.050 [0.045, 0.054]
     - combined +0.034 [0.029, 0.039]
     - combined + fine-tuning +0.036 [0.031, 0.041]
   - Every cell is robust (p_Holm < 1e-4, 3/3 seeds).
   - One step gives only about +0.010, so the gain comes from *iterating*. The curve has not saturated at k = 20.
   - Best deployable result: combined + fine-tuning + 20 ICP iterations reaches **0.644** real AR (previous best 0.608).
   - For GDRNPP, ICP *hurts*: −0.061 (PBR) and −0.053 (PBR + real) at k = 20, worse with every iteration, 1/1 model.
2. **H1, the basin of attraction, is supported** (combined source, real, k = 0 → 20):

   | Initial rotation error | AR change |
   |---|---|
   | 0–5° | −0.026 |
   | 5–15° | +0.046 |
   | 15–30° | **+0.111** |
   | 30–90° | +0.013 |
   | 90° or more | −0.004 |

   - The same pattern holds for clean and fine-tuned.
   - ICP fixes moderate errors. It cannot fix gross errors, including the symmetry-ambiguity failures from RQ1.
   - It slightly *degrades* poses that are already accurate, because the noisy real depth pulls them away. On synthetic data, the 0–5° bin improves (+0.010).
   - This explains GDRNPP: 80% of its instances start below 5°, so ICP mostly perturbs good poses.
3. **H2, translation first, is supported for GDRNPP but not for our network.**
   - GDRNPP: median translation error improves from 8.2 to 5.1 mm, but rotation worsens from 2.7° to 4.7°. AR_MSSD is unchanged (0.671 → 0.665) and AR_MSPD falls.
   - The depth fixes GDRNPP's weak axis but corrupts its strong one. A translation-only refinement would plausibly help GDRNPP. **Not tested.**
   - Our network: rotation improves more than translation (combined 13.7° → 8.7°, 5.9 → 5.1 mm), because its errors lie inside the 5–30° basin.
   - The concavity prediction is refuted: there is no saturation by k = 20.
4. **H3 is supported: ICP *widens* the sim-to-real gap.**

   | Group | Gap at k = 0 | Gap at k = 20 (crop) |
   |---|---|---|
   | clean | 0.300 | 0.319 |
   | combined | 0.083 | 0.124 |
   | combined + fine-tuning | 0.023 | **0.067** (CI [0.044, 0.091], vs [0.001, 0.046] at k = 0) |

   - Synthetic gains (+0.07 to +0.08) exceed real gains (+0.03 to +0.05) because refinement exploits depth quality, and depth is where the domains differ most (Section 3 of `07_supplementary_analyses.md`).
   - Clutter and sensor noise both contribute:
     - Removing clutter (oracle) adds +0.03 to +0.04 on real data.
     - Even with the oracle, the real gain (+0.073 to +0.078) stays below the synthetic oracle gain (+0.097 to +0.111).
   - **A post-hoc geometric step reintroduces part of the depth domain gap that training-time noise had removed.**
5. **H4 is partially supported: ICP fitness complements, but does not replace, learned confidence.**
   - Real, crop, τ = 0.2d. The figures below are ΔAUROC vs network confidence, with a paired image-level bootstrap (1,000 replicates) and Holm correction over 20 tests.
   - Fitness alone (k = 0):
     - Beats confidence for the weak clean model (+0.052 [0.038, 0.066], 3/3 seeds).
     - Ties for combined (+0.001, n.s.).
     - Is *worse* for combined + fine-tuning (−0.033 [−0.046, −0.020], 0/3 seeds). The better the network's own confidence, the less fitness adds on its own.
   - **A rank-average of confidence and fitness beats confidence for every model** (all p_Holm = 0.02, the smallest value the bootstrap resolves; 3/3 seeds):
     - k = 0: clean +0.071, combined +0.054, combined + fine-tuning +0.035.
     - k = 20: +0.087, +0.069, +0.039.
     - Best real AUROC: combined + fine-tuning with the combined score, about 0.935.
     - The two signals are complementary: appearance-based confidence and geometric consistency with the observed depth.
   - GDRNPP: fitness raises AUROC by +0.15 to +0.24 over its mean predicted visible-mask probability. That baseline is a proxy, not a trained confidence, so the comparison is descriptive.
6. **Cost:** about 44–51 ms per instance for 20 iterations (batched 16 on the GPU, 3,000 model points). That is about 10× the network's own latency (Part 2).

### Implications for the paper
- ICP is a useful but **domain-sensitive** refinement. It improves accuracy for poses inside its 5–30° basin, harms already-accurate poses, and *does not close* the sim-to-real gap. It widens the gap, because it relies on the very depth signal that differs most between the domains.
- The most deployable gain is in **failure detection:** combining learned confidence with ICP fitness improves AUROC robustly for every model.
- **Limitations:**
  - Point-to-point only; point-to-plane was not run (deprioritised by agreement).
  - Fixed threshold schedule, with no per-object tuning.
  - Crop-only scene points (no full-frame segmentation).
  - GDRNPP is 1 model per set.
  - Translation-only refinement for GDRNPP was not tested.

## Part 2: ONNX export and latency
**Code:** `code/posebench/export_onnx.py`
**Outputs:** `results/onnx/{parity.json, latency.csv, preprocess.json}` (model.onnx is git-ignored)

**Export:**
- Model: `rq3_combined_s0` (all our runs share the architecture). opset 17, dynamic batch, 88 MB fp32.
- The graph maps network inputs to [R_allo, translation offsets, log-scale]. Translation decoding and allocentric→egocentric conversion stay in post-processing.

**Parity:** full real test set (2,209) through the unchanged `Evaluator`, against true fp32 PyTorch (TF32 disabled).

| Backend | AR | ΔAR | Rotation difference median / p99 / max | Translation difference max |
|---|---|---|---|---|
| PyTorch fp32 | 0.5630 | 0 | — | — |
| ONNX Runtime, CPU fp32 | 0.5630 | 0.0000 | 0.00005° / 0.001° / 0.008° | 0.001 mm |
| PyTorch bf16 autocast (used for all reported results) | 0.5632 | +0.0002 | 0.26° / 4.3° / 62° | 7.4 mm |

The export is exact. bf16 changes no conclusion; a few borderline instances flip between symmetric modes under bf16 (62° max).

**Latency:**
- Median wall-clock per batch, host inputs to host outputs (including copies). Laptop RTX 3500 Ada, idle GPU.
- torch 2.6.0+cu124, onnxruntime-gpu 1.31.1.
- PyTorch "fp32" on the GPU uses cuDNN's default TF32 convolutions.

| Backend | Batch 1 | Batch 16 (per instance) | Batch 64 (per instance) |
|---|---|---|---|
| PyTorch GPU fp32/TF32 | 4.8 ms | 6.5 ms (0.41) | 17.4 ms (0.27) |
| PyTorch GPU bf16 | 8.6 ms | 10.5 ms (0.66) | 12.7 ms (0.20) |
| ONNX Runtime CPU fp32 | **5.3 ms** | 48.9 ms (3.06) | — |
| PyTorch CPU fp32 | 21.5 ms | 99.8 ms (6.24) | — |

Input preparation from a cached crop: 0.67 ms per instance (single thread; crop extraction from the full frame excluded).

- **The network is cheap:** about 5 ms per instance at batch 1, on either the GPU or ONNX Runtime CPU. ONNX Runtime CPU is 4× faster than PyTorch CPU.
  - bf16 is slower at batch 1 (autocast overhead) and pays off only at batch 64.
- **ICP dominates the end-to-end cost:** 20 iterations cost about 45–50 ms per instance batched, about 10× the network. Per the ICP curve, k = 5 gets about half of the k = 20 gain for about a quarter of the cost. That is the natural operating point to state for deployment.
- **Not measured:**
  - ONNX Runtime CUDA and TensorRT. The installed onnxruntime-gpu 1.31 requires CUDA 13, and the venv only has the CUDA 12.4 runtime that comes with torch. The fix needs the author's agreement.
  - GDRNPP's own latency (13.7 ms per instance at batch 32) comes from `07_supplementary_analyses.md`, measured with the same idle-GPU protocol, but it is not batch-matched.
