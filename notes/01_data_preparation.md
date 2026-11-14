# Days 1–2: Data preparation and EDA (2026-11-12)

All numbers were produced by `code/analysis/eda_tless.py` (seed 0, 300 sampled frames per split for the depth statistics). Outputs are in `results/eda/`.

## Data obtained (BOP T-LESS, HuggingFace mirror `bop-benchmark/tless`)
| Split | Role in study | Scenes | Frames | Instances | Image |
|---|---|---|---|---|---|
| `train_pbr` | Sim source (BlenderProc PBR) | 50 | 50,000 | 996,800 | 720×540 JPG |
| `train_primesense` | Real few-shot pool (RQ2) | 30 (1 per object) | 37,584 | 37,584 | 400×400 PNG, isolated object on black |
| `test_primesense` (BOP'19) | Real test | 20 | 1,000 | 6,900 (4,904 BOP'19 targets) | 720×540 PNG |

Models: `models_eval` (symmetries + diameters), `models_cad`, `models_reconst`. Depth: uint16 × 0.1 = mm. PBR and real test use the same intrinsics (fx 1075.7, fy 1073.9).

Structure check passed: every scene has `rgb/ depth/ mask/ mask_visib/` + the three JSONs. GT overlays (`fig_gt_overlay_*.png`) line up on all three splits.

Symmetry check: applying each listed symmetry to a model gives ≤ 6 mm nearest-vertex residual, against 14–27 mm for non-symmetry rotations (the residual floor comes from mesh vertex spacing).

## Key findings (these shape the experimental design)
1. **Synthetic depth is noise-free, real depth is not (RQ3 motivation).** Inside the visible object mask:

   | | Holes (depth = 0) mean / median | Boundary outliers mean | Interior outliers mean |
   |---|---|---|---|
   | Real test | 8.1% / 1.0% | 7.8% | 1.9% |
   | Real train | 4.5% / 2.4% | 11.3% | 0.7% |
   | PBR | **0.0% / 0.0%** | 1.2% | 0.0% |

   The real hole ratio is heavy-tailed (mean ≫ median), so the noise model should sample hole *blobs*, not i.i.d. pixel dropout. Real outliers concentrate on the mask boundary (flying pixels), which the injector should reproduce.
2. **The occlusion distributions differ.** Mean visible fraction: PBR 0.50 (49% of instances < 0.5 visible, including many nearly fully hidden), real test 0.80 (15% < 0.5), real train 0.97 (0%). For training, instances with `visib_fract < 0.1` will be filtered out of PBR.
3. **The real few-shot pool is a different context from the real test set.** `train_primesense` frames are unoccluded single objects on black. Few-shot frames will be drawn from this pool, so the test set stays untouched and the RQ2 fine-tune only transfers *sensor and appearance* realism, not *clutter* realism. This decomposition of the sim-to-real gap is worth stating explicitly in the paper; scene-split fine-tuning on test scenes is an optional extension.
4. **Symmetry class counts (30 objects):** continuous 11, discrete 16, none 3 (ids 18, 21, 22).

## Object subset (confirmed 2026-11-13)
Two objects per symmetry class, chosen for test sample size and a range of occlusion:

| Class | Object | BOP'19 test instances | Test occluded fraction (<0.5 visible) |
|---|---|---|---|
| continuous | 1 | 743 | 0.29 |
| continuous | 4 | 594 | 0.18 |
| discrete (2-fold) | 5 | 190 | 0.12 |
| discrete (2-fold) | 20 | 240 | 0.17 |
| none | 18 | 146 | 0.10 |
| none | 21 | 175 | 0.29 |

Decisions:
- **Object 5 replaced the originally proposed object 27** (4-fold, only 96 test instances), by decision of the author. This gives narrower confidence intervals for the discrete class, at the cost of not covering a 4-fold symmetry. State this in the paper's limitations.
- Object 22 is excluded because it nearly duplicates object 21. T-LESS has only three asymmetric objects (18, 21, 22).
- The test set is imbalanced: continuous-symmetry objects make up most instances. RQ1 will therefore report **AR per symmetry class as the primary result** and pooled AR as secondary.
- Runs made with the earlier subset (including object 27) are archived in `results/runs/_archive_subset_with_obj27/` and are not used in the paper.
