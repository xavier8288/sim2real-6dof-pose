## 2. Research and Methods

### 2.1 Model

We use a deliberately lightweight estimator, so that every configuration can be trained with three seeds within the project budget (Fig. 1).

**Architecture.** Two ImageNet-pretrained ResNet-18 backbones (He et al., 2016; Deng et al., 2009) process the RGB crop and the depth crop separately.
- The depth stream receives two channels:
  - normalised depth, $\mathrm{clip}((d - d_{\mathrm{ref}})/100\,\mathrm{mm}, \pm 3)$;
  - a binary validity mask.

  Its first convolution is initialised with the mean of the pretrained RGB filters. Missing depth is therefore marked explicitly rather than encoded as a fake value. The reference depth $d_{\mathrm{ref}}$ is the median of valid depth in the central third of the crop, computed from the (possibly noised) input itself.
- The two 512-d global-pooled features are concatenated and passed through a two-layer MLP (512 units, dropout 0.1).
- Per-object linear heads output ten values:
  - a 6D rotation representation (Zhou et al., 2019);
  - three translation offsets;
  - one log-scale $s$ of the expected pose error, used as the confidence $c = -s$.

**Rotation.** The rotation is predicted in the *allocentric* frame, i.e. relative to the viewing ray through the crop centre. It is converted to the camera (egocentric) frame by $R_{\mathrm{ego}} = R_{\mathrm{view}}(t)\,R_{\mathrm{allo}}$. This is the frame in which a crop's appearance is invariant to its position in the image.

**Translation.** Translation is decoded from offsets relative to the crop: the 2D centre as a fraction of the box size, and depth as $z = d_{\mathrm{ref}} + 100\,\mathrm{mm}\cdot\Delta z$. It is then back-projected with the camera intrinsics.

**Training and detection.** Each model is trained for 20,000 iterations with AdamW, which takes about 32 minutes on a laptop GPU; all hyperparameters and augmentations are listed in Appendix B. Test crops use the ground-truth visible bounding box enlarged 1.5×, so that pose estimation is isolated from detection. Training crops add box jitter to simulate detector noise.

![Fig. 1](../../results/figures/fig_pipeline.png)

*Fig. 1. Pipeline of the two-stream RGB-D estimator. Coloured tags mark where each research question intervenes: the rotation loss (RQ1), depth-artefact injection into synthetic training depth (RQ2), and fine-tuning or recalibration with K real frames (RQ3). ICP refinement and the failure score are optional test-time stages.*

### 2.2 Rotation Losses (RQ1)

Only the rotation term varies between conditions. Let $\hat R$ and $R$ be the predicted and ground-truth allocentric rotations, $\mathcal{M}$ a set of 500 model points, $d$ the object diameter and $\mathcal{S}$ the object's symmetry set. Continuous symmetries are discretised into 36 steps.

- **Quaternion MSE:** $\mathcal{L}_{q} = \min(\lVert \hat q - q\rVert^2, \lVert \hat q + q\rVert^2)$
- **Geodesic:** $\mathcal{L}_{g} = \arccos\!\big((\mathrm{tr}(\hat R^\top R) - 1)/2\big)$
- **Point matching (PM):** $\mathcal{L}_{pm} = \frac{1}{d\,|\mathcal{M}|}\sum_{x\in\mathcal{M}} \lVert \hat R x - R x\rVert_1$
- **Symmetry-aware PM:** $\mathcal{L}_{pm\text{-}sym} = \min_{S\in\mathcal{S}} \frac{1}{d\,|\mathcal{M}|}\sum_{x\in\mathcal{M}} \lVert \hat R x - R S x\rVert_1$

The remaining terms are fixed across conditions:
- **Translation:** $10(|\Delta x| + |\Delta y|) + |\Delta z|$.
- **Confidence:** a Laplace negative log-likelihood, $e\,e^{-s} + s$ with weight 0.1 (Kendall & Gal, 2017). Here $e$ is the *detached* symmetry-aware point error, so the confidence head never alters pose gradients and has the same meaning under every loss.

The loss weights are not re-tuned per condition. This is a deliberate controlled comparison, at the cost of unequal loss scales (Section 5.3).

### 2.3 Depth-Artefact Injection (RQ2)

Real Primesense depth differs from rendered depth in four ways. We inject each into synthetic training crops, in the physical order below, each applied with probability 0.8 (Table 1; examples in Fig. 2).

*Table 1. Injected depth artefacts.*

| Mode | Model |
|---|---|
| Low resolution | Nearest-neighbour down-sampling by a factor $f\sim U(3,6)$, then up-sampling. This models the correlation window of structured-light matching. |
| Gaussian | Depth noise with $\sigma(z) = 0.5 + 2.0\,(z/1\,\mathrm{m})^2$ mm, the quadratic range dependence of triangulation sensors (Khoshelham & Elberink, 2012) |
| Holes | A smoothed random field with an edge-proximity bias, thresholded to a hole ratio drawn from the real training split |
| Flying pixels | A random fraction ($U(0, 0.25)$) of pixels within ±2 px of the object boundary is set to a mixture of foreground and background depth |
| Combined | All four modes |

Every parameter was calibrated on real *training* frames, never on the test split (Appendix B.3). The low-resolution factor range is the only parameter set by visual inspection.

![Fig. 2](../../results/figures/fig_noise_examples.png)

*Fig. 2. Synthetic depth crops under each injected artefact (columns 3–7) next to a real Primesense crop of the same object (last column). Missing depth is shown in red.*

### 2.4 Few-Shot Real-Data Adaptation (RQ3)

**Data and sources.**
- The real pool is T-LESS `train_primesense`: isolated objects on a turntable, sharing the test sensor but not its clutter (Section 3).
- For each seed and each K ∈ {5, 10, 20, 50} frames per object, K frames are sampled deterministically. The sets are nested, so curves over K are paired.
- Fine-tuning starts from either the clean-trained or the combined-noise model of the same seed.

**Mixed-batch replay.** Fine-tuning runs for 1,500 iterations (Appendix B.2). Each batch contains 50% real K-shot frames and 50% synthetic replay, with the source model's noise applied to the synthetic half only.
- A pilot without replay over-fitted the K frames and lost synthetic accuracy, so pure real fine-tuning was rejected.
- The iteration budget was chosen on 886 held-out real *training* frames, excluding frames within 15° (symmetry-aware) of any K-shot frame. It was never chosen on the test set.

**Regimes.** Four regularisation regimes are compared:
- *full* fine-tuning;
- *partial* (conv1 to layer2 of both backbones frozen);
- *frozen* (both backbones frozen, BatchNorm statistics kept at source values);
- *L2-SP*, a penalty $10^{-3}\lVert w - w_0\rVert^2$ toward the source weights (Li et al., 2018).

**Recalibration-only baseline.** The source model is not fine-tuned. Its confidence is recalibrated by isotonic regression on its own predictions for the same K labelled frames.

### 2.5 Confidence Evaluation

A prediction is *correct* if its symmetry-aware maximum surface distance (MSSD) is below 0.2d; 0.1d is used as a sensitivity check.

- **Ranking quality:** AUROC, AUPRC and selective precision as a function of coverage.
- **Calibration:**
  - The confidence is mapped to a probability by isotonic regression (Zadrozny & Elkan, 2002), fitted on held-out *synthetic* data only.
  - The same map is then applied unchanged to real data, mimicking a model calibrated before deployment.
  - We report the expected calibration error (ECE; Guo et al., 2017) and the reliability curve.

### 2.6 Iterative Geometric Refinement

To test whether iterating point-cloud matching improves the network's poses, we refine them with trimmed point-to-point ICP (Besl & McKay, 1992), implemented in batched form on the GPU.

Each iteration matches the crop's back-projected depth points to the model points visible under the current pose, discards pairs beyond a shrinking threshold, and applies the closed-form rigid fit (Kabsch/SVD; settings in Appendix B.4). We report k ∈ {0, 1, 2, 3, 5, 10, 20} iterations, where k = 0 is the network alone. *Fitness*, the fraction of visible model points within 0.05d of a scene point, serves as a candidate failure signal.

**Variants.**
- An *oracle* variant restricts the scene points to the ground-truth visible mask. It is an upper bound that separates matching error from segmentation error.
- A *translation-only* variant keeps the network's rotation and updates translation by the trimmed mean residual.

### 2.7 Domain-Shift Measurement

For each trained model we extract the pooled RGB and depth features (512-d each, before fusion) on object-balanced samples of held-out synthetic and real test data. Two divergences are computed per stream:
- The **proxy A-distance** (PAD), $2(1 - 2\epsilon)$, where $\epsilon$ is the balanced error of a logistic-regression domain classifier under image-grouped 5-fold cross-validation (Ben-David et al., 2010). PAD = 0 means the domains are indistinguishable; PAD = 2 means they are perfectly separable.
- The **squared maximum mean discrepancy** (MMD²) with an RBF kernel and median-heuristic bandwidth (Gretton et al., 2012).

t-SNE (van der Maaten & Hinton, 2008) is used for visualisation only.

### 2.8 Metrics and Statistical Protocol

**Accuracy metrics.** Accuracy follows the BOP protocol (Hodaň et al., 2020). AR is the mean of AR_MSSD and AR_MSPD, each averaged over the BOP thresholds, with symmetries handled at 1° resolution. The third BOP error, VSD, is omitted because it requires a renderer. We also report median rotation and translation errors.

**Unit of analysis and inference.**
- The unit of analysis is the per-instance AR contribution, whose mean equals the run's AR. Scores are averaged over the three seeds before models are compared.
- Instances from the same image are not independent, so 95% confidence intervals use an image-level cluster bootstrap (Efron, 1979).
- Paired comparisons use the Wilcoxon signed-rank test on per-image mean differences (Wilcoxon, 1945), with the matched-pairs rank-biserial correlation as effect size.
- p-values are corrected within each family of comparisons by Holm's procedure (Holm, 1979).
- Confidence metrics, which are not means of per-instance scores, use a paired image-level bootstrap. Replicate counts are listed in Appendix B.5.

**Robustness criterion.** An effect is called **robust** only if it is significant after Holm correction *and* has the same sign in all three seeds. The bootstrap captures test-set sampling uncertainty given the trained models, while three seeds give only a coarse check of training variance; the seed criterion guards against over-reading the former.

### 2.9 Reference Model and Deployment Measurements

**GDRNPP reference.** As an external reference we evaluate the official pretrained single-object GDRNPP models (Liu et al., 2025; shanice-l, n.d.) on the same test instances, ground-truth regions of interest and metric code. Two training sets are used: PBR only, and PBR plus real `train_primesense`. The released T-LESS models take RGB input only. GDRNPP's optional depth-based translation refinement (shanice-l, n.d.) is not used, so depth enters its poses only through our ICP study (Section 2.6). Because it is RGB-only and much larger than our model, it is a reference point, not a controlled comparison.

**Deployment measurements.**
- Our network is exported to ONNX and executed with ONNX Runtime (ONNX Runtime developers, 2025).
- Export fidelity is verified on the full real test set.
- Latency is reported as the median wall-clock time, host memory to host memory, over 200 runs (GPU) or 50 runs (CPU), measured on an idle GPU.
