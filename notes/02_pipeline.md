# Days 3–4: Model, losses, metrics, noise injection, training pipeline (2026-11-12)

Code is in `code/posebench/`, with unit tests in `code/tests/` (18 passing). Every number below comes from files in `results/runs/`.

## Data pipeline
- **Crop cache** (`posebench/data/cache.py`): square crop of 1.5 × the visible bbox, resized to 128×128. RGB uses bilinear resampling. Depth and mask use **nearest-neighbour**, so no fake depth values get interpolated across holes or object edges. Stored as memory-mapped `.npy` files (depth as uint16 in 0.1 mm units).
  - Training crops get one-off jitter (shift ±10% of box size, scale ±15%) to simulate detector box noise. Test crops use the ground-truth visible bbox without jitter, which isolates pose estimation from detection.

  | Cache | Source | Size |
  |---|---|---|
  | `train_pbr` | synthetic scenes 0–44, up to 25k instances per object (visib ≥ 0.1) | 124,124 (≈20.7k per object) |
  | `val_pbr` | **held-out synthetic scenes 45–49**, 350 per object | 2,100 |
  | `train_primesense` | real few-shot pool, 300 frames per object | 1,800 |
  | `test_primesense` | all ground-truth instances with visib ≥ 0.1 in BOP'19 target images | 2,111 |

  Test counts per object: 1: 818, 4: 619, 20: 245, 21: 184, 18: 149, 27: 96. This differs slightly from the official BOP'19 `inst_count` (1,994), because we keep every annotated instance with visib ≥ 0.1. The paper should state this.
- **Inputs** (`torch_dataset.py`): ImageNet-normalised RGB, plus a 2-channel depth input `[clip((d − d_ref)/100 mm, ±3), validity]`. `d_ref` is the median of valid depth in the central third of the crop, computed from the *noised* input, so no ground truth leaks in. Missing depth is marked explicitly by the validity channel instead of being encoded as a fake value.
- **RGB augmentation** (training only): colour jitter (p = 0.8), Gaussian blur (p = 0.3), pixel noise.
- **Few-shot sampler**: K frames per object, deterministic per seed and **nested** (the K = 5 set is a subset of the K = 10 set), so RQ2 curves are paired across K.

## Depth-artifact injector (RQ3), `depth_noise.py`
Four modes, applied in a fixed physical order (lowres → gaussian → holes → flying), each with p = 0.8 per sample:

| Mode | Model | Calibration |
|---|---|---|
| lowres | nearest-neighbour downsampling by f ~ U(3, 6), then upsampling (models the block-matching correlation window) | **added after visual comparison**: real Primesense depth has blocky ~6 px outlines and loses thin parts (`results/figures/fig_noise_examples.png`) |
| gaussian | σ(z) = 0.5 + 2.0·(z/1 m)² mm | quadratic range dependence of triangulation sensors [Citation Needed] |
| holes | smooth random field + edge-proximity bias, thresholded so the in-mask hole ratio equals a target | target drawn from the **real-train** empirical hole-ratio distribution (heavy-tailed: mean 4.5%, median 2.4%), never the test set |
| flying | in a ±2 px band at the mask boundary, a fraction p ~ U(0, 0.25) of pixels is set to α·fg + (1−α)·bg | real boundary outlier rate: mean 11.3% (real train) |

## Model, `models/rgbd_net.py`
- Two ImageNet-pretrained ResNet-18 streams: RGB, and depth with a 2-channel conv1 initialised from the mean of the RGB filters. Their global-pooled features are concatenated (1024-d), passed through an MLP (512, dropout 0.1), then into **per-object heads**, each outputting 10 values: 6D rotation, 3 translation offsets, 1 log error scale.
- **Allocentric rotation** (R_ego = R_view(t) · R_allo), because a crop's appearance depends on the allocentric rotation.
- **Translation**: crop-relative image offsets plus depth relative to `d_ref` (units of 100 mm).
- **Freezing regimes** (RQ2): `full`, `partial` (conv1 through layer2 frozen), `frozen` (both backbones frozen), `l2sp`. Frozen modules are kept in eval mode, so their BatchNorm statistics stay at the source-domain values.

## Losses (RQ1), `losses/pose_losses.py`
Only the rotation term varies. It is computed on the allocentric rotation, per sample:
- `quat_mse`: min over sign of ‖q̂ − q‖²
- `geodesic`: the rotation angle between prediction and ground truth
- `pm`: mean L1 point distance, divided by the object diameter
- `pm_sym`: the same, minimised over the object's symmetry rotations (36 steps for continuous symmetries)

Fixed across all variants:
- **Translation**: 10·(|Δx| + |Δy|) + |Δz|.
- **Confidence**: Laplace NLL on the *detached* `pm_sym` error, e·exp(−s) + s with weight 0.1. The confidence head never changes the pose gradients, and confidence means the same thing in every loss variant.

Caveat for the paper: the losses differ in scale (radians, squared quaternion distance, fraction of diameter). The loss weight is kept at 1 for every variant rather than tuned per loss. This is a deliberate *controlled* comparison and should be stated as such.

## Metrics, `metrics/bop_metrics.py`
- GPU-batched MSSD, MSPD, ADD, ADD-S, symmetry-aware rotation error, and translation error over **all model vertices**, with continuous symmetries discretised at 1°.
- AR = mean(AR_MSSD, AR_MSPD), using the BOP'19 thresholds. **VSD is omitted** because it needs a renderer; the paper must state this deviation from the official BOP score.
- `instance_ar()` gives each instance's contribution to AR, for bootstrap confidence intervals and paired tests.

## Verification (all passing)
- 6D, quaternion, allocentric and translation round-trips are exact; geodesic angles are correct.
- The ground-truth pose gives zero error and AR = 1. A pose rotated by a listed symmetry gives MSSD < 1 mm, but plain ADD > 1 mm, as expected.
- A pure 10 mm translation offset gives MSSD = ADD = te = 10.00 mm.
- `pm_sym` is invariant (< 1e-4) to symmetry transforms, while `pm` and `geodesic` are not. All four losses are zero at the ground truth and have finite, non-zero gradients elsewhere.
- Noise injector: in-mask hole ratio is within ±0.02 of the target; flying pixels appear only in the boundary band and lie between the near and far surfaces; Gaussian noise std is within 5% of the model; lowres creates no new depth values.

## Throughput
- The data loader delivers 12.6 batches/s with 8 workers and 16.4 with 14. Forward plus backward alone runs at 14.4 it/s on the GPU.
- Training runs at **10.6 it/s steady-state** (batch 128, bf16), so 20k iterations take about 31 minutes plus about 1 minute of start-up.

## Pilot run (6k synthetic crops per object): overfitting found
`results/runs/pilot_6k_pm_sym_s0`, loss `pm_sym`, 20k iterations, about 71 epochs:

| Eval set | AR | Median rotation error | Median translation error |
|---|---|---|---|
| Synthetic **training** crops (2,100 sampled) | ≈ 0.92 | 2–6° | 1–1.6 mm |
| Held-out synthetic scenes | 0.574 | 14.5° | 2.7 mm |
| Real test | 0.254 | 53.6° | 10.9 mm |

- The gap between training and held-out synthetic AR (0.92 vs 0.57) shows **overfitting**, so the training cache was rebuilt with up to 25k instances per object (about 7× more data, about 16 epochs).
- The sim-to-real gap is already clear: **0.57 → 0.25 AR**. Translation error grows 4×, and rotation error grows from 14.5° to 53.6°.
- Real-test AR increases steadily with visibility, from 0.04 at [0.1, 0.3) to 0.36 at ≥ 0.9.
- Confidence tracks accuracy: Spearman(confidence, −MSSD/d) is 0.86 on synthetic and 0.67 on real, so the RQ3 PR analysis is viable.

## Baseline after the cache rebuild (124k synthetic crops), loss `pm_sym`, seed 0
`results/runs/baseline_pm_sym_s0`, 20k iterations (about 21 epochs), 10.6 it/s, 31 min training.

| Eval set | n | AR | AR_MSSD | AR_MSPD | Median rotation error | Median translation error | Spearman(conf, −MSSD/d) |
|---|---|---|---|---|---|---|---|
| Synthetic training crops (sample) | 2,100 | 0.757 | 0.770 | 0.743 | 8.4° | 2.0 mm | 0.80 |
| Held-out synthetic scenes | 2,100 | **0.671** | 0.682 | 0.660 | 9.9° | 2.2 mm | 0.86 |
| Real test | 2,111 | **0.317** | 0.287 | 0.347 | 36.6° | 11.4 mm | 0.73 |

AR by symmetry class:

| | continuous | discrete | none |
|---|---|---|---|
| Held-out synthetic | 0.897 | 0.639 | 0.477 |
| Real test | 0.324 | 0.284 | 0.319 |

- More data roughly closed the overfitting: the train-minus-held-out gap fell from 0.35 to 0.09 AR. Both held-out synthetic AR (+0.10) and real AR (+0.06) improved.
- **Sim-to-real gap: 0.671 → 0.317 AR (−0.35).** Median translation error grows 5× (2.2 → 11.4 mm) and rotation error 3.7× (9.9° → 36.6°).
- On synthetic data, accuracy follows symmetry class (continuous > discrete > none): **fewer symmetries mean a harder rotation problem.** On real data the three classes collapse to about 0.3. The domain gap dominates the symmetry effect, which motivates looking at RQ1 per class.
- This run is the **RQ1 `pm_sym` seed-0 run** and the starting point for RQ2 fine-tuning.
