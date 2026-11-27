## Appendix B. Implementation Details and Hyperparameters

All values below are taken from `code/configs/base.yaml` and the module defaults in `code/posebench/`. Experiments override them only where stated in Section 2.

### B.1 Training and Data Pipeline

| Item | Value |
|---|---|
| Crop size | 128 × 128 px, square crop around the visible bounding box enlarged 1.5× |
| Training box jitter (detector-noise simulation) | Centre shifted by U(−0.1, 0.1) × box size per axis; size scaled by U(0.85, 1.15) |
| RGB augmentation | Colour jitter (brightness, contrast, saturation 0.4; hue 0.05; p = 0.8); Gaussian blur (5 px kernel, σ ∈ [0.1, 1.5]; p = 0.3); additive pixel noise with σ ~ U(0, 0.03) |
| Depth normalisation | $\mathrm{clip}((d - d_{\mathrm{ref}})/100\,\mathrm{mm}, \pm 3)$; invalid pixels set to 0 and flagged in the validity channel |
| Optimiser | AdamW, learning rate $3\times10^{-4}$, weight decay $10^{-4}$ |
| Schedule | 20,000 iterations, 500 linear warm-up steps, cosine decay |
| Batch size | 128 |
| Precision | bf16 autocast |
| Loss weights | rotation 1.0; translation $x, y$ 10.0; translation $z$ 1.0; confidence 0.1 |
| Loss point set | 500 model points; continuous symmetries discretised into 36 steps |
| Evaluation symmetry resolution | 360 steps (1°) for MSSD, MSPD and rotation error |
| Run time | About 32 min per training run on a laptop RTX 3500 Ada (12 GB) |
| Data checks | Ground-truth overlays on random frames; applying each annotated symmetry leaves a nearest-vertex residual of at most 6 mm, against 14–27 mm for non-symmetric rotations |

### B.2 Few-Shot Fine-Tuning

| Item | Value |
|---|---|
| Iterations | 1,500 |
| Learning rate | $10^{-4}$ (same warm-up and cosine schedule) |
| Batch size | 64 (50% real K-shot frames, 50% synthetic replay) |
| Partial regime | `conv1`, `bn1`, `layer1`, `layer2` frozen in both backbones |
| L2-SP weight | $10^{-3}$ |
| Pilot hold-out | 886 real training frames, excluding frames within 15° (symmetry-aware) of any K-shot frame |

### B.3 Depth-Artefact Calibration

| Mode | Parameter | Calibration source |
|---|---|---|
| Low resolution | Factor $f \sim U(3, 6)$ | Visual comparison with real depth (blocky outlines of about 6 px, lost thin parts) |
| Gaussian | $\sigma(z) = 0.5 + 2.0\,(z/1\,\mathrm{m})^2$ mm | Functional form from Khoshelham and Elberink (2012) |
| Holes | Target in-mask hole ratio | Empirical distribution on real training frames (mean 4.5%, median 2.4%) |
| Flying pixels | Fraction $U(0, 0.25)$ within ±2 px of the boundary | Real boundary-outlier rate of 11.3% on real training frames |
| All modes | Application probability | 0.8 per mode |

### B.4 ICP Refinement

| Item | Value |
|---|---|
| Scene points | Crop depth back-projected; depth window ±1.0 diameter around the predicted depth; at most 4,000 points |
| Model points | 3,000 surface points |
| Visibility | 64 × 64 z-buffer over the crop; tolerance 0.03 diameter behind the front surface |
| Trimming threshold | 0.2d at iteration 1, decaying geometrically to 0.05d at iteration 5, then constant |
| Minimum correspondences | 30 (otherwise the update is skipped) |
| Rigid fit | Weighted Kabsch/SVD; the translation-only variant uses the trimmed mean residual |
| Fitness | Fraction of visible model points within 0.05d of a scene point |
| Reported iterations | k ∈ {0, 1, 2, 3, 5, 10, 20} |

### B.5 Statistical Procedures

| Item | Value |
|---|---|
| Accuracy confidence intervals | Image-level cluster bootstrap, 2,000 replicates, percentile 95% interval |
| Confidence metrics (AUROC, AUPRC, ECE) | Paired image-level bootstrap, 1,000 replicates; smallest resolvable p ≈ 0.002 |
| Calibration bins | 10 equal-width bins |
| Domain classifier | Logistic regression, image-grouped 5-fold cross-validation, 1,472 object-balanced samples per domain |
| MMD² kernel | RBF, bandwidth by the median heuristic |
