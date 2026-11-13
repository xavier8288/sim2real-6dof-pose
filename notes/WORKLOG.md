# Work Log

One entry per plan phase, newest first. Detailed notes for each phase are linked from its entry.

---

## Days 3–4: Model, losses, metrics, noise injection, training pipeline (2026-11-12)

**Status:** Done. Code commit `a7d3806`; results and notes committed with this entry (local only, not pushed).
**Details:** [02_pipeline.md](02_pipeline.md) · runs in `results/runs/` · noise figure in `results/figures/fig_noise_examples.png`

### Done
- **Crop cache:** 128×128 object crops stored as memory-mapped files. Depth and masks use nearest-neighbour resampling.
  - Synthetic training: scenes 0–44, 124,124 crops.
  - **Held-out synthetic validation: scenes 45–49, 2,100 crops (new; used to measure the sim-to-real gap).**
  - Real few-shot pool: 1,800 crops. Real test: 2,111 crops.
- **Depth-noise injector**, calibrated on the real *training* frames only: lowres, gaussian, holes, flying.
- **Network:** two-stream ResNet-18 (RGB and depth), allocentric 6D rotation, depth-anchored translation, per-object heads, and a confidence head. Freezing regimes for RQ2: full, partial, frozen, L2-SP.
- **Four rotation losses** for RQ1 (`quat_mse`, `geodesic`, `pm`, `pm_sym`). The translation and confidence terms are identical across variants, and the confidence head is trained on a detached error so it can't affect the pose gradients.
- **GPU metrics:** MSSD, MSPD, ADD, ADD-S and rotation error over all model vertices; BOP-style AR without VSD.
- YAML-config `train.py` / `evaluate.py`. Every run evaluates on both the real test set and the held-out synthetic scenes.
- 18 unit tests, all passing.

### Checks
- All metric and loss checks from the plan pass: the ground-truth pose scores AR = 1; a symmetric pose gets about 0 MSSD but non-zero ADD; a 10 mm offset reads exactly 10.00 mm; `pm_sym` is symmetry-invariant to within 1e-4.
- Noise injector: hole ratio within ±0.02 of target, flying pixels only at edges, Gaussian std within 5% of the model.

### Findings
1. **Pilot run (6k crops per object) overfit:** AR 0.92 on training crops vs 0.57 on held-out synthetic scenes. The cache was rebuilt with about 3.4× more data, which cut that gap to 0.09.
2. **Baseline (`pm_sym`, seed 0):** AR **0.671 on held-out synthetic vs 0.317 on real**, a 0.35 sim-to-real gap. Median rotation error rises from 9.9° to 36.6° and translation error from 2.2 to 11.4 mm.
3. **Symmetry effect:** on synthetic data, AR falls from continuous (0.90) to discrete (0.64) to none (0.48). On real data all three classes collapse to about 0.3.
4. **The confidence head works:** Spearman correlation with pose accuracy is 0.86 on synthetic and 0.73 on real. The RQ3 precision-recall analysis is viable.
5. **Real depth is blocky and low-resolution,** found by comparing images side by side. Added a `lowres` noise mode that the original plan didn't include.

### Issues fixed
- `torch.cdist` lost precision (ADD-S of 0.065 mm at the true pose). Switched to the exact computation.
- The rotation-only loss now ignores the translation part of symmetries.
- Grouping in the recall table dropped `sym_class`; fixed.
- A profiling script fed through stdin hung, because Windows worker processes have to re-import the main script; moved it to a file.
- Log files are now ignored by git.

### Throughput / budget
- 10.6 it/s steady-state, so a 20k-iteration run takes about 32 minutes.
- Estimated remaining compute: RQ1 needs 11 more runs (about 6 h). RQ3 needs 5 noise variants × 3 seeds, about 15 runs (8 h). RQ2 fine-tunes are short.

### Open decisions
- Object subset (1, 4, 18, 20, 21, 27) is in use but still **unconfirmed** by you.
- Push to GitHub: waiting for your go-ahead.

### Next
Days 5–6: GDRNPP time-box, and start the RQ1 runs overnight (4 losses × 3 seeds).

---

## Days 1–2: Data preparation (2026-11-12)

**Status:** Done. Commits `7c2ba65`, `4e31a8a` (local only, not pushed).
**Details:** [01_data_preparation.md](01_data_preparation.md) · plots and tables in `results/eda/`

### Done
- Downloaded BOP T-LESS from the HuggingFace mirror into `data/tless/` (ignored by git):

  | Split | Role | Frames | Object instances |
  |---|---|---|---|
  | `train_pbr` | Synthetic training source | 50,000 | 996,800 |
  | `train_primesense` | Real few-shot pool (RQ2) | 37,584 | 37,584 |
  | `test_primesense` (BOP'19) | Real test set | 1,000 | 6,900 |

- Installed `code/requirements.txt` into the project venv (OpenCV, ONNX Runtime GPU, trimesh, etc.).
- Wrote `code/posebench/data/bop_dataset.py`, a reader for BOP-format scenes, annotations, depth, masks and object models, including symmetry transforms.
- Wrote `code/analysis/eda_tless.py` (structure check, visibility and depth-artifact statistics, ground-truth overlays) and `code/posebench/viz.py` (shared figure style).

### Checks
- The ground-truth poses line up with the objects on all three splits.
- Symmetry transforms are correct: a listed symmetry maps an object onto itself (at most 6 mm error); other rotations give 14–27 mm.

### Findings
1. **Synthetic depth has no sensor noise.** Inside the visible object, depth is missing on 8.1% of pixels on average on the real test set (median 1.0%) and 0% on synthetic. On real data, the wrong depth values cluster at object edges (7.8% at edges vs 1.9% inside). The noise injector should therefore drop out blobs of pixels, not single pixels, and add errors at edges. This motivates RQ3.
2. **Occlusion levels differ between splits.** Mean visible fraction is 0.50 on synthetic, 0.80 on real test and 0.97 on real train. Synthetic instances less than 10% visible will be filtered out of training.
3. **Real training frames are single, unoccluded objects on black.** Few-shot fine-tuning on them closes only the sensor and appearance gap, not the clutter gap. The paper will present this as splitting the sim-to-real gap into two parts.

### Issues fixed
- Installing ONNX upgraded protobuf and broke TensorFlow 2.19 in the shared venv. Pinned `onnx==1.17.0` and `protobuf<6`; both now import.
- The `.gitignore` rule `data/` also excluded `code/posebench/data/`. Changed it to `/data/`.
- The synthetic-set download was cut off once; it was resumed and the archive tested clean.

### Open decisions
- **Object subset (needs your confirmation):** 1, 4 (continuous symmetry); 20, 27 (discrete); 18, 21 (no symmetry). That gives about 1,994 test instances. Object 5 is the fallback for 27, which has only 96 test instances.
- Push the commits to GitHub: waiting for your go-ahead.

### Next
Days 3–4: model, the four losses, pose metrics, depth-noise injector, and timing of one training run.
