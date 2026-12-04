# Where Does the Sim-to-Real Gap Live? A Mechanistic Decomposition of Loss, Sensor Noise and Few-Shot Labels in RGB-D 6DoF Pose Estimation

## 1. Introduction and Research Background

### 1.1 Motivation

Robotic bin picking, assembly and guidance all require the six-degree-of-freedom (6DoF) pose of a known rigid part: its 3D rotation and translation relative to the camera (Gorschlüter et al., 2022; Bogue, 2023). Industrial parts are typically texture-less, often symmetric and mutually occluding, which makes the problem hard for classical and learned methods (Hodaň et al., 2017; Hinterstoisser et al., 2013). Learned estimators need thousands of images annotated with exact 6D poses. Producing such labels on real images requires markers, controlled capture or semi-automatic CAD alignment, and scales poorly (Kleeberger et al., 2019). Physically Based Rendering (PBR) offers an alternative: unlimited, perfectly labelled synthetic images generated from the same CAD models (Denninger et al., 2019; Hodaň et al., 2019). Since 2020 the BOP benchmark has provided official PBR training sets for this purpose (Hodaň et al., 2020).

A model trained in simulation, however, is deployed on a real sensor. On the T-LESS benchmark used here (Hodaň et al., 2017), our RGB-D baseline loses almost half of its accuracy from held-out synthetic to real images: average recall (AR) falls from 0.69 to 0.39. A practitioner can change the training objective, make the simulator more realistic, label a few real images, or refine the output geometrically. These levers are rarely compared under one protocol, so it is unclear which part of the gap each addresses. This paper asks where the sim-to-real gap lives, and which lever acts on which part of it.

### 1.2 Problem Formulation

Let x denote an RGB-D crop around an object and y = (R, t) its pose, with R ∈ SO(3) and t ∈ ℝ³. A pose estimator approximates the conditional distribution p(y | x) from samples of a training distribution p_sim(x, y) and is evaluated on p_real(x, y). The gap can be decomposed using the factorization p(x, y) = p(y | x) p(x).

- **Covariate shift: p_sim(x) ≠ p_real(x).** The sensor produces images that the simulator does not. Rendered depth is noise-free, while structured-light depth contains holes, flying pixels at object boundaries and a coarse effective resolution (Khoshelham & Elberink, 2012; Nguyen et al., 2012). If p(y | x) were shared, moving p_sim(x) towards p_real(x) would close the gap.
- **Conditional ambiguity.** For an object with a symmetry group S, every pose in {R·S_i} produces the same image, so p(R | x) is multimodal. A loss that penalizes distance to one arbitrary representative drives the regressor towards the mean of the modes, which may not be a valid pose. This difficulty is present in both domains.
- **Shift in deployment conditions.** Real test scenes are more cluttered than the isolated real training views, which changes the base rate of correct predictions. A confidence score calibrated so that P(correct | c) holds in simulation will not hold at real setup, even if its ranking of predictions preserves (Ovadia et al., 2019).

These three mechanisms lead to different predictions. A better loss should raise accuracy in both domains equally. Sensor modelling should shrink the gap. Real labels should help to the extent that they cover what the simulator misses.

### 1.3 Research Background

**6DoF pose estimation.** Learned methods fall into three families.
- *Indirect* methods predict 2D–3D correspondences and solve for the pose with PnP/RANSAC (Xiang et al., 2018).
- *Direct* methods regress the pose end-to-end. GDR-Net (Wang et al., 2021) and its successor GDRNPP (Liu et al., 2025) combine the two families by learning the PnP step from intermediate geometric maps. GDRNPP won the BOP Challenge in 2022 and 2023 (Liu et al., 2025).
- *RGB-D* methods fuse appearance with depth geometry, for example DenseFusion (Wang et al., 2019) and FFB6D (He et al., 2021).

Multi-view refinement, as in CosyPose (Labbé et al., 2020), and implicit orientation codebooks (Sundermeyer et al., 2018) are further strands. The latter were trained purely on synthetic data and evaluated on T-LESS.

**Benchmarks and synthetic data.** The BOP benchmark (Hodaň et al., 2018, 2020) standardized datasets, a common data format and symmetry-aware pose-error functions, building on earlier work on pose ambiguity (Hodaň et al., 2016). T-LESS contains 30 texture-less industrial objects captured with a Primesense structured-light sensor and has many symmetric parts (Hodaň et al., 2017). Its PBR training images were produced with BlenderProc (Denninger et al., 2019), following evidence that physically based rendering transfers better than objects pasted onto random backgrounds (Hodaň et al., 2019).

**Rotation representation and symmetry.** Quaternions and Euler angles are discontinuous representations of SO(3) and are hard for networks to regress. A continuous 6D representation avoids this problem (Zhou et al., 2019). For symmetric objects, losses that take the minimum over symmetry-equivalent poses, such as PoseCNN's ShapeMatch loss (Xiang et al., 2018), remove the penalty for predicting an equivalent pose.

**Closing the synthetic-to-real gap.**
- *Domain randomization* perturbs rendering parameters so that reality appears as one more variation (Tobin et al., 2017).
- *Sensor simulation* reproduces the depth-acquisition process instead (Planche et al., 2017).
- *Unsupervised domain adaptation* aligns feature distributions between domains. It is motivated by bounds on target error in terms of a domain divergence (Ben-David et al., 2010) and is implemented, for example, by adversarial training (Ganin et al., 2016).
- *Self-supervision* on unlabelled real RGB-D data has been used for pose estimation specifically (Wang et al., 2020).

When a few real labels are available, fine-tuning faces catastrophic forgetting (Kirkpatrick et al., 2017). The literature also gives two guides for what to adapt and how: how transferable features are at each layer depth (Yosinski et al., 2014), and a regularizer that keeps weights close to their pretrained values, L2-SP (Li et al., 2018).

**Uncertainty and calibration.**
- Predicting input-dependent (aleatoric) uncertainty allows a network to express how reliable each estimate is (Kendall & Gal, 2017).
- Modern networks are often miscalibrated (Guo et al., 2017), and calibration degrades further under dataset shift (Ovadia et al., 2019).
- Post-hoc calibration maps such as isotonic regression (Zadrozny & Elkan, 2002) are fitted on one distribution and inherit its class prior. Correcting them for a new prior is a separate problem (Saerens et al., 2002; Lipton et al., 2018).

**Geometric refinement.** The Iterative Closest Point (ICP) algorithm alternates nearest-neighbor matching with a closed-form rigid fit. It converges monotonically, but only to the nearest local minimum (Besl & McKay, 1992). Point-to-plane (Chen & Medioni, 1992) and other variants (Rusinkiewicz & Levoy, 2001) trade speed against robustness. Learned pipelines often append a depth-based ICP stage to refine their output, as PoseCNN does when depth is available (Xiang et al., 2018).

### 1.4 Research Questions and Contributions

Using a lightweight two-stream RGB-D network, so that a full ablation grid with three seeds is affordable, we ask:

- **RQ1 (task difficulty).** How does the rotation loss, from quaternion regression to symmetry-aware point matching, affect accuracy across symmetry classes and the sim-to-real gap?
- **RQ2 (sensor shift).** Does injecting structured-light depth artifacts into synthetic training data reduce the gap, which artifact matters, and does learned confidence still detect failures?
- **RQ3 (residual shift).** How much do K ≤ 50 labelled real frames per object add through regularized fine-tuning, and are they better spent on recalibrating confidence?

RQ2 and RQ3 are swapped relative to the project proposal to follow the paper's argument (loss → sensor → labels). Our contributions are:

1. **A controlled decomposition of the gap.** Symmetry-aware point matching gains +0.22 real AR over quaternion regression but leaves the gap at about 0.30 AR; simulating the sensor's degradation, mainly its resolution, removes about 70% of it (0.30 → 0.08).
2. **An exchange rate between simulation and labels.** Simulated sensor noise without real labels beats clean training plus 50 labelled real frames per object; for the clean model, five frames per object spent on recalibration reduce calibration error more than fine-tuning on up to 50.
3. **Mechanistic evidence.** Domain divergence concentrates in the depth stream and tracks the gap, yet a nearly gap-free model remains linearly separable by domain.
4. **A deployment analysis.** ICP improves accuracy but widens the gap and harms an accurate RGB baseline (GDRNPP) unless restricted to translation; its fitness improves failure detection; the network runs in 2.7 ms per instance with ONNX Runtime.
