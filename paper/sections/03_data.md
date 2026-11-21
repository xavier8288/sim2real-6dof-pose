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

The proposal planned to use MVTec ITODD (Drost et al., 2017). We replaced it with T-LESS for three reasons:
1. ITODD's ground truth for the test images is not public (BOP benchmark, n.d.), so a per-instance statistical analysis would be impossible.
2. ITODD images are grayscale, which would remove the RGB stream from our model.
3. T-LESS provides all three ingredients the research questions require: official PBR renders, a real structured-light sensor with genuine artefacts, and a separate real pool for few-shot labels.

Both datasets target texture-less industrial parts, so the motivation of the study is unchanged.

### 3.3 Object Subset

Compute limits the full ablation grid to six objects. We chose two objects from each symmetry class:
- continuous rotational symmetry: objects 1 and 4;
- discrete two-fold symmetry: objects 5 and 20;
- no symmetry: objects 18 and 21.

T-LESS has only three asymmetric objects; object 22 was excluded because it is nearly identical to object 21. Object 5 replaced the four-fold-symmetric object 27 considered earlier, because object 27 has only 96 test targets. This narrows the discrete-class confidence intervals at the cost of not covering four-fold symmetry.

The test set is imbalanced: the two continuous-symmetry objects account for 1,437 of the 2,209 test instances (65%). We therefore report AR per symmetry class as the primary result and pooled AR as secondary.

### 3.4 Exploratory Findings That Shaped the Design

An exploratory analysis of the three splits, made before any model was trained, showed three differences between them.

1. **Synthetic depth is clean; real depth is not.** Inside the visible object mask, rendered depth has no missing pixels. Real test depth has a mean hole ratio of 8.1%, with a median of 1.0%, so the distribution is heavy-tailed. Real outliers concentrate at object boundaries: 7.8% of boundary pixels on real test frames and 11.3% on real training frames, against 1.2% for PBR. This motivated the injector of Section 2.3: it samples spatially coherent holes rather than independent pixel dropout, and places flying pixels at boundaries (Fig. 2).
2. **Occlusion differs between domains.** The mean visible fraction is 0.50 for PBR (49% of instances are less than half visible), 0.80 for the real test set (15%) and 0.97 for real training frames (none). Occlusion is therefore not the axis on which real data is harder. RQ1 tests this directly.
3. **The few-shot pool does not contain clutter.** Real training frames show single, unoccluded objects. Fine-tuning on them can transfer sensor and appearance realism, but not the clutter of the test scenes. This bounds what RQ3 can recover and is the deployment-condition shift of Section 1.2.

### 3.5 Pre-processing

- Each instance is cropped to a square around its visible bounding box enlarged 1.5× and resized to 128 × 128 px.
- Depth is resampled with nearest-neighbour interpolation, so that no depth values are invented between surfaces.
- Instances with less than 10% visibility are excluded from all splits.
- Ground-truth overlays and a symmetry check verified the data before use. Applying each annotated symmetry to its model leaves a nearest-vertex residual of at most 6 mm, against 14–27 mm for non-symmetric rotations.
