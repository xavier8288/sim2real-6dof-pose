## 3. Materials and Data Sources

### 3.1 Dataset

All experiments use T-LESS (Hodaň et al., 2017), obtained in BOP format (Hodaň et al., 2018) from the benchmark's Hugging Face mirror (Hugging Face BOP mirror, n.d.; T-LESS project, n.d.). T-LESS contains 30 texture-less industrial parts, each with a CAD model and BOP symmetry annotations. Three splits serve distinct roles (Table 2):

- **Synthetic source.** The official physically based renders (`train_pbr`), produced with BlenderProc (Denninger et al., 2019). These images share the real test camera's intrinsics. Scenes 0–44 are used for training. Scenes 45–49 are held out for synthetic evaluation and for fitting the confidence calibration map.
- **Real few-shot pool.** `train_primesense`: turntable captures of one isolated object per scene on a black background, taken with the same Primesense structured-light sensor as the test set.
- **Real test set.** The BOP'19 subset of `test_primesense`: cluttered multi-object scenes. It is used only for final evaluation.

*Table 2. Data splits. Instances are object crops with at least 10% visibility for the six study objects.*

| Split | Role | Full split | Used in this study |
|---|---|---|---|
| `train_pbr`, scenes 0–44 | Synthetic training | 50 scenes, 50,000 images | 122,578 instances (at most 25,000 per object) |
| `train_pbr`, scenes 45–49 | Synthetic evaluation and calibration | (included above) | 2,100 instances (350 per object) |
| `train_primesense` | Few-shot pool (RQ3) | 30 scenes, 37,584 images | 1,800 frames (300 per object); K-shot sets and an 886-frame pilot hold-out drawn from these |
| `test_primesense` (BOP'19) | Real evaluation | 20 scenes, 1,000 images | 2,209 instances in 748 images |

### 3.2 Deviation from the Proposal

The proposal planned to use MVTec ITODD (Drost et al., 2017). We replaced it with T-LESS because ITODD's test ground truth is not public (BOP benchmark, n.d.), which rules out per-instance statistics, and its images are grayscale, which would remove the RGB stream. T-LESS provides official PBR renders, a real structured-light sensor and a separate real pool for few-shot labels, while keeping the focus on texture-less industrial parts.

### 3.3 Object Subset

Compute limits the ablation grid to six objects, two per symmetry class: continuous (objects 1 and 4), discrete two-fold (5 and 20) and none (18 and 21). Object 22 was excluded as nearly identical to object 21. Object 5 replaced the four-fold-symmetric object 27, which has only 96 test targets; this narrows the discrete-class intervals but leaves four-fold symmetry uncovered.

The test set is imbalanced: the two continuous-symmetry objects account for 1,437 of the 2,209 test instances (65%). We therefore report AR per symmetry class as the primary result and pooled AR as secondary.

### 3.4 Exploratory Findings That Shaped the Design

An exploratory analysis made before any training showed three differences between the splits.

1. **Synthetic depth is clean; real depth is not.** Inside the visible object mask, rendered depth has no missing pixels. Real test depth has a mean hole ratio of 8.1%, with a median of 1.0%, so the distribution is heavy-tailed. Real outliers concentrate at object boundaries: 7.8% of boundary pixels on real test frames and 11.3% on real training frames, against 1.2% for PBR. This motivated the injector of Section 2.3: it samples spatially coherent holes rather than independent pixel dropout, and places flying pixels at boundaries (Fig. 2).
2. **Occlusion differs between domains.** The mean visible fraction is 0.50 for PBR (49% of instances are less than half visible), 0.80 for the real test set (15%) and 0.97 for real training frames (none). Occlusion is therefore not what makes real data harder, which RQ1 tests directly.
3. **The few-shot pool does not contain clutter.** Real training frames show single, unoccluded objects, so fine-tuning on them can transfer sensor realism but not test-scene clutter. This bounds what RQ3 can recover.

### 3.5 Pre-processing

Each instance is cropped to a square around its visible bounding box enlarged 1.5× and resized to 128 × 128 px; depth uses nearest-neighbour resampling so that no values are invented between surfaces. Instances below 10% visibility are excluded. Ground-truth overlays and a symmetry check verified the data (Appendix B.1).
