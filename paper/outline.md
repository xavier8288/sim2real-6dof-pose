# Paper Outline (draft for review, 2026-11-15)

Status: outline only. The prose is not drafted yet. All numbers below come from `notes/03`–`07` and `results/`. ICP and latency results are final (`notes/08`). ONNX Runtime GPU latency is pending the author's decision.

## Working title (pick one)
1. *Where Does the Sim-to-Real Gap Live? Decomposing Loss, Sensor and Data Effects in RGB-D 6DoF Pose Estimation*
2. *Simulated Sensor Noise Is Worth More Than Real Labels: A Controlled Study of Sim-to-Real Transfer for Industrial 6DoF Pose Estimation*
3. *Task Difficulty versus Domain Shift: An Ablation Study of Synthetic-to-Real RGB-D Pose Estimation on T-LESS*

## Central thesis (the storyline)
The sim-to-real gap is not one quantity, and it is not fixed by one kind of lever. We separate three effects in the probabilistic framing p_sim(x, y) → p_real(x, y):
1. **Task difficulty: the loss (RQ1).** Changes accuracy in *both* domains by the same amount and leaves the gap (about 0.30 AR) intact.
2. **Covariate shift in depth: sensor modelling (RQ3).** The gap lives mostly in the depth stream; simulating sensor degradation, mainly resolution, removes about 70% of it.
3. **Residual shift: few real labels (RQ2).** Helps, but largely substitutes for sensor modelling rather than adding to it. For confidence, the labels are better spent on recalibration, and the deployment *conditions* (clutter, prior shift) matter more than the sensor.

Two cross-cutting findings make the thesis concrete:
- **Mechanism.** Feature-space shift concentrates in the depth stream and tracks the gap, yet domain *invariance* is not necessary for domain *robustness*.
- **Post-hoc geometry (ICP).** Iterative refinement improves accuracy (+0.03 to +0.05), but it *widens* the gap, because it relies on depth, the most-shifted signal. It harms already-accurate poses (GDRNPP −0.06). Combined with learned confidence, its fitness score robustly improves failure detection.

These give the paper's contribution list and a single reading order: loss → sensor → labels → mechanism → refinement → deployment.

## Section plan and word budget (target ≈ 4,600 words, excluding abstract, references and appendices)

### Abstract (≈ 200, not counted)
Problem, dataset and setup, three headline numbers (the gap 0.30 → 0.08 with sensor noise; K = 50 real frames < simulated noise; recalibration ECE 0.35 → 0.21 with 5 frames), and a one-sentence takeaway.

### 1. Introduction and Research Background (≈ 1,100)
- **1.1 Motivation (≈ 200).** Industrial bin picking and assembly need 6DoF poses of texture-less parts. Real labels are expensive, and synthetic (PBR) data is cheap. Deployment fails at the domain boundary. [Citation Needed: industrial pose estimation motivation; cost of 6D annotation]
- **1.2 Problem formulation (≈ 200).**
  - Pose estimation as learning p(R, t | x).
  - Sim-to-real as covariate shift p_sim(x) ≠ p_real(x) with the same p(y | x).
  - Symmetry makes p(R | x) multimodal, which motivates RQ1.
  - The calibration-under-shift problem as a change in P(correct | confidence).
- **1.3 Background and related work (≈ 550).** One paragraph each:
  1. 6DoF pose estimation families: indirect correspondence, direct regression, RGB-D; GDRN/GDRNPP.
  2. The BOP benchmark and T-LESS; PBR and BlenderProc.
  3. Rotation representations and symmetry-aware losses (6D representation; ADD-S/PM-sym).
  4. Domain randomisation and depth-sensor noise modelling.
  5. Fine-tuning under scarce labels (catastrophic forgetting, L2-SP, replay).
  6. Uncertainty and calibration under dataset shift.
  7. ICP and its basin of convergence.
- **1.4 Research questions and contributions (≈ 150).** RQ1–RQ3 stated as hypotheses, with 4 contribution bullets.

### 2. Research and Methods (≈ 1,000)
- **2.1 Model.** Two-stream ResNet-18 RGB-D. The depth input is [normalised depth, validity]. Allocentric 6D rotation, depth-anchored translation, per-object heads, log-scale confidence head with a Laplace NLL on the detached error. → *Fig. 1: pipeline diagram (new).*
- **2.2 Rotation losses (RQ1).** Equations for quat-MSE, geodesic, PM and PM-sym; fixed translation term; a controlled, unweighted comparison.
- **2.3 Depth-artifact injection (RQ3).** Four physically ordered modes, each calibrated on real-*train* statistics only. → *Table 2: noise model and calibration source*; *Fig. 2: noise examples (existing).*
- **2.4 Few-shot adaptation (RQ2).** Nested K-shot sets; mixed batches (50% replay) and why pure real fine-tuning was rejected (pilot); four regimes; recalibration-only baseline.
- **2.5 Confidence evaluation.** Correct = MSSD < 0.2d (0.1d sensitivity); AUROC, AUPRC and selective precision; isotonic calibration on synthetic data; ECE.
- **2.6 Iterative refinement (ICP study).** Trimmed point-to-point ICP with a shrinking threshold; crop vs oracle scene points; k ∈ {0, …, 20}.
- **2.7 Statistical protocol.** Per-instance AR; image-level cluster bootstrap; Wilcoxon on image means with rank-biserial r; Holm per family; "robust" = significant + 3/3 seeds; what the p-values do and do not capture (seed variance).

### 3. Materials and Data Sources (≈ 450)
- **3.1 T-LESS (BOP format).** Three splits and their roles. → *Table 1: splits, counts, roles.*
- **3.2 Deviation from the proposal: ITODD → T-LESS.** ITODD is grayscale and its test ground truth is withheld; T-LESS offers official PBR, a real structured-light sensor, a real few-shot pool, public test ground truth and symmetry annotations.
- **3.3 Object subset.** Two objects per symmetry class; object 27 → 5 swap.
- **3.4 EDA findings that shaped the design.**
  - Real depth holes and boundary outliers vs noise-free PBR.
  - Visibility distributions differ.
  - The few-shot pool is uncluttered.
- **3.5 Pre-processing.** Ground-truth crops at 1.5× the box, 128²; nearest-neighbour depth; held-out synthetic scenes 45–49.

### 4. Results (≈ 1,400)
Order follows the thesis, not the RQ numbering (see decision D1).
- **4.1 Baseline gap (≈ 100).** Synthetic 0.691 vs real 0.391 (pm_sym, 3 seeds); the gap per symmetry class.
- **4.2 RQ1: loss (≈ 250).**
  - Robust ranking pm_sym > pm > geodesic > quat_mse; discrete-class effect +0.236; asymmetric control.
  - The gap is unchanged at about 0.30.
  - Occlusion hypothesis refuted; interaction with visibility instead.
  - → *Table 3* (AR by loss × symmetry class, both domains), *Fig. 3* (by-symmetry or rotation-error CDF; pick one).
- **4.3 RQ3: sensor noise (≈ 300).**
  - Accuracy: lowres and combined +0.17, gap 0.30 → 0.08; synthetic cost −0.04.
  - Confidence: ranking survives (AUROC 0.82–0.88), calibration does not (ECE 0.35); Gaussian and flying worsen AUROC.
  - → *Table 4* (accuracy and confidence per variant), *Fig. 4* (reliability, plus a selective-precision panel).
- **4.4 RQ2: few real labels (≈ 300).**
  - AR vs K for both sources: gains are about 4× smaller on the combined source.
  - The "exchange rate": clean + 50 real frames per object is still −0.075 below combined at K = 0.
  - Regimes: full ≈ L2-SP > partial > frozen, with L2-SP using 72% less weight drift.
  - Recalibration vs fine-tuning for ECE; prior shift.
  - → *Fig. 5* (AR vs K), *Fig. 6* (ECE vs K: fine-tuning vs recalibration).
- **4.5 Mechanism: where the shift lives (≈ 150).**
  - Depth PAD 1.69–1.89 vs RGB 1.22–1.31; ρ = 0.77 with the gap.
  - Invariance is not necessary for robustness.
  - → *Fig. 7* (PAD vs gap scatter).
- **4.6 Iterative geometric refinement (≈ 200).**
  - The gain grows with iterations (+0.034 to +0.050 at k = 20; best 0.644).
  - The gap widens (combined + fine-tuning 0.023 → 0.067).
  - Basin of convergence 5–30°; GDRNPP is hurt (−0.06).
  - Confidence + fitness ΔAUROC +0.035 to +0.087.
  - → *Fig. 8* (AR vs k).
- **4.7 Reference points and deployment cost (≈ 100).**
  - GDRNPP 0.793 (RGB, much larger model).
  - 30-object model −0.104 on the same instances.
  - Latency: network ≈ 5 ms per instance (GPU or ONNX Runtime CPU, batch 1); ICP ≈ 45–50 ms per instance at k = 20.
  - → *Table 5.*

### 5. Discussion and Conclusion (≈ 650)
- **5.1 Interpretation.**
  - The task / domain / conditions decomposition.
  - Why resolution dominates: a structured-light correlation window, so the shift is in low-level depth statistics. This agrees with the regime ordering and the PAD findings, which are three independent lines of evidence.
  - Accuracy ≠ detectability (Gaussian and flying).
- **5.2 Practical recommendations.**
  1. Model the sensor first.
  2. Spend a few labels on recalibration under deployment conditions.
  3. Use L2-SP and replay if fine-tuning.
  4. Use ICP for good initialisations, plus fitness-based rejection.
- **5.3 Limitations.**
  - Ground-truth crops, so no detector.
  - VSD omitted from AR.
  - One sensor and one dataset; 6 objects (2 per class), and a 30-object model shows the 6-object numbers are optimistic.
  - Three seeds.
  - The lowres factor was set visually.
  - An uncluttered few-shot pool.
  - GDRNPP is not compute-matched.
- **5.4 Future work.**
  - Learned or fitted sensor models; prior-shift correction with unlabelled deployment data.
  - Detector-in-the-loop evaluation; point-to-plane or learned refinement.
- **5.5 Conclusion** (≈ 100).

### References (APA 7)
At least 35 entries, at least 20 scholarly, all verified in phase B.

### Appendix A: Use of AI tools
- How the AI coding assistant was used: code, analysis scripts, drafting help.
- What the author decided: research questions, design choices, consensus checkpoints.
- How claims and citations were verified.

### Appendix B: Hyperparameters and compute
- Training, fine-tuning, noise parameters and ICP settings.
- GPU and run times.
- Code layout.

## Figures and tables (main body; target 8 figures and 5 tables)
| # | Content | Source | Status |
|---|---|---|---|
| Fig. 1 | Pipeline diagram: data → crops → two-stream net → pose and confidence → (ICP) | new | to make |
| Fig. 2 | Synthetic vs real depth and the injected artifacts | `fig_noise_examples.png` | exists |
| Fig. 3 | RQ1 by symmetry class | `fig_rq1_by_sym.png` | exists |
| Fig. 4 | RQ3 reliability and selective precision | `fig_rq3_reliability.png` + `fig_rq3_selective.png` | exists (may merge) |
| Fig. 5 | RQ2 AR vs K | `fig_rq2_ar_vs_k.png` | exists |
| Fig. 6 | RQ2 calibration: fine-tuning vs recalibration | `fig_rq2_calibration.png` | exists |
| Fig. 7 | PAD per stream vs gap | `fig_domain_shift_pad.png` | exists |
| Fig. 8 | ICP AR vs iterations | `fig_icp_ar_vs_k.png` | exists |
| Tab. 1 | Data splits and roles | notes/01 | |
| Tab. 2 | Noise model and calibration | notes/02 | |
| Tab. 3 | RQ1 results | `results/rq1/` | |
| Tab. 4 | RQ3 accuracy and confidence | `results/rq3/` | |
| Tab. 5 | Reference points and latency (GDRNPP, 30-object, ONNX, ICP) | `results/onnx/`, notes/07–08 | data ready |

Moved to an appendix or dropped: t-SNE, RQ1 by visibility, the rotation-error CDF, RQ3 by symmetry class (mentioned in the text only).

## Citation plan (topics that need sources; filled and verified in phase B)
Candidates are listed only as search leads. **None goes into the paper until verified** (DOI, arXiv or venue).
- Dataset and benchmark: T-LESS dataset paper; BOP benchmark papers (2018, 2020 challenge report); BlenderProc.
- Pose methods: PoseCNN; GDR-Net and GDRNPP; a direct-regression or RGB-D method (e.g. DenseFusion, FFB6D); CosyPose or SurfEmb (BOP context).
- Rotation: Zhou et al. (continuity of rotation representations); ADD/ADD-S origin (Hinterstoisser et al.); symmetry-handling work.
- Sim-to-real: domain randomisation (Tobin et al.); the photorealistic-vs-randomised synthetic-data study by Hodaň et al.; depth-noise models for structured-light sensors (e.g. Khoshelham & Elberink; Nguyen et al.).
- Domain-shift theory: Ben-David et al. (A-distance); MMD (Gretton et al.); t-SNE (van der Maaten & Hinton).
- Transfer: L2-SP (Li et al.); catastrophic forgetting or replay; Yosinski et al. on feature transferability.
- Calibration: Guo et al. (on calibration of modern neural networks); Ovadia et al. (uncertainty under dataset shift); Kendall & Gal (aleatoric uncertainty); isotonic regression (Zadrozny & Elkan); label-shift correction (e.g. Saerens et al.; Lipton et al.).
- Refinement: Besl & McKay (ICP); Chen & Medioni (point-to-plane); Rusinkiewicz & Levoy (ICP variants).
- Statistics: Efron (bootstrap); Wilcoxon; Holm.
- Tools: PyTorch; ONNX Runtime; ResNet (He et al.); ImageNet.

That is about 40 candidates, about 30 of them scholarly, which leaves a margin over the 30/15 requirement.

## Open decisions for the author
- **D1. RQ numbering.** The proposal has RQ2 = few-shot and RQ3 = noise, but the story reads loss → noise → few-shot.
  - Recommendation: renumber in the paper (RQ2 = sensor noise, RQ3 = few-shot) and note the change from the proposal in one line.
  - Alternative: keep the numbering and present the results in the order RQ1, RQ3, RQ2.
- **D2. Title.** Pick one of the three above, or none.
- **D3. Placement of the ICP study.** As Results 4.6 (current plan), or as an "extension" subsection in the Discussion. The rubric rewards a clear storyline; ICP supports the "post-hoc fixes don't close the gap" point, so I recommend keeping it in Results.
- **D4. Citation style.** APA 7, as the requirement suggests.
