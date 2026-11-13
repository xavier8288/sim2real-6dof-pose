# Work Log

One entry per plan phase, newest first. Detailed notes for each phase are linked from its entry.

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
