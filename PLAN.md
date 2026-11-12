# Plan — Final Paper: Sim-to-Real RGB-D 6DoF Pose Estimation (loss, few-shot, depth-noise ablations)

## Context
CSML Fall 2026 final project. Deliverable: an individual ML paper (3,000–5,000 words, ≥30 refs with ≥15 scholarly, consistent style e.g. APA, figures/tables, AI-use appendix) plus code for documentation. **Due 11/30/2026 11:59pm CST — 18 days from today (11/12).** Graded by peers on rubric: Suitability 40 / Creativity & storyline 30 / Coherence of main body 20 / References 10. Model performance is *not* graded — the argument, rigor and clarity are.

Starting point: `Final/yw28662_proposal.md` (RQ1 loss formulation, RQ2 few-shot fine-tuning regularization, RQ3 depth-artifact injection & confidence). Instructor feedback: ablation on an existing architecture is fine; constrained public subset is fine (discuss as limitation); standard metrics suffice.

Agreed deviations (with user):
- **Dataset: ITODD → T-LESS (BOP format).** ITODD is grayscale and its test GT is withheld. T-LESS gives: official BlenderProc PBR renders (sim source — no custom rendering needed), real Primesense structured-light RGB-D (genuine black holes / flying pixels for RQ3), real train frames (few-shot pool for RQ2), public test GT, and many symmetric objects (RQ1). The paper will justify this switch explicitly.
- **Models: both** (a) a lightweight two-stream RGB-D network for the full ablation grid, and (b) pretrained GDRNPP as a SOTA reference.
- **Paper format: Markdown only** (user does final formatting).

Environment: Windows 11, `.venv` (Python 3.11, torch 2.6.0+cu124, torchvision 0.21), RTX 3500 Ada 12 GB, ~240 GB free disk. All work under `Final/`.

## Step 0 — Version control (do first)
- `git init` in `Final/` (branch `main`).
- `.gitignore`: `Reference/`, `Archive/`, `data/`, `results/**/checkpoints/`, `*.pth`, `*.pt`, `*.ckpt`, `*.onnx`, `*.safetensors`, `.venv/`, `__pycache__/`, `code/gdrnpp/<cloned repo>/`, large zips.
- Initial commit: `.gitignore`, `README.md` (project summary + layout), `yw28662_proposal.md`, `Requirement/`.
- `gh repo create sim2real-6dof-pose --private --source=. --remote=origin --push` (account `xavier8288`).
- From then on, commit at each milestone; push only when you ask.

## Project layout (new, under `Final/`)
```
Final/
  code/
    requirements.txt          # opencv-python, onnxruntime-gpu, matplotlib, scipy, scikit-learn, trimesh, pandas, pyyaml, tqdm
    configs/                  # one YAML per experiment (base.yaml + overrides)
    posebench/
      data/bop_dataset.py     # BOP reader: scene_gt, scene_gt_info, scene_camera, models_info (symmetries)
      data/crops.py           # GT-bbox crop + resize of RGB and depth; depth normalised relative to bbox centre
      data/depth_noise.py     # DepthNoiseInjector: Gaussian, black-hole dropout (blob masks), edge flying pixels, quantisation
      data/fewshot.py         # deterministic K-shot sampler (K ∈ {0,5,10,20,50}) over real train frames, seeded
      models/rgbd_net.py      # two-stream ResNet-18 (ImageNet) RGB + depth, fused → 6D rotation (Zhou et al.) + (Δx,Δy,z) translation + log-variance head
      models/freezing.py      # regimes: full FT / freeze backbone / freeze early stages
      losses/pose_losses.py   # MSE-quaternion, geodesic rotation, point-matching (ADD), symmetry-aware PM (min over discrete syms from models_info)
      metrics/bop_metrics.py  # ADD, ADD-S, MSSD, MSPD (numpy, symmetry-aware), recall@thresholds, AR_MSSD/AR_MSPD
      train.py / evaluate.py  # Trainer class, seeded, logs to CSV/JSON
      stats.py                # bootstrap CIs, paired Wilcoxon / permutation tests, Holm correction
      export_onnx.py          # ONNX export + ONNX Runtime latency benchmark (deployment angle)
    analysis/                 # plotting scripts: t-SNE, MMD/domain-classifier A-distance, PR/ROC, reliability diagrams, few-shot curves, depth-artifact stats
    gdrnpp/                   # notes + wrapper scripts for GDRNPP inference/eval (external repo cloned here)
  data/                       # T-LESS (gitignored; not submitted)
  results/                    # CSV/JSON metrics, figures
  paper/
    paper.md                  # main draft
    references.md             # verified bibliography (APA)
    appendix_ai_use.md
```

## Experimental design
**Object subset:** ~6 T-LESS objects mixing continuous-symmetric, discrete-symmetric and asymmetric parts (final choice after inspecting `models_info.json` symmetry fields and test-instance counts). GT bounding boxes are used for crops so the study isolates pose estimation from detection (stated as a limitation).

**Splits:** sim train = `train_pbr`; few-shot pool = `train_primesense` (real); real test = BOP'19 `test_primesense` targets for selected objects; a small held-out real val for model selection only.

**Baseline (Phase 0):** lightweight net trained on PBR only → zero-shot real test. GDRNPP pretrained T-LESS weights → zero-shot real test (reference row).

**RQ1 – Loss formulation:** 4 losses × 3 seeds on PBR (clean depth). Report AR_MSSD/AR_MSPD, ADD(-S), broken down by symmetry class and by visibility fraction (occlusion bins from `scene_gt_info` `visib_fract`). Hypothesis: symmetry-aware PM dominates on symmetric objects; MSE-quaternion degrades most under occlusion due to ambiguity-induced mode averaging.

**RQ2 – Few-shot regularisation:** best RQ1 loss; K ∈ {0,5,10,20,50} real frames × 3 regimes (full FT, frozen backbone, partial freeze, + L2-SP/weight decay variant if time) × 3 seeds. Plot recall vs K with CIs; measure the sim→real gap closure and feature drift (CKA or MMD between sim/real embeddings before/after FT).

**RQ3 – Depth artefact injection & confidence:** train variants {clean, Gaussian, black-hole dropout, flying pixels, combined} × 3 seeds. Confidence = predicted log-variance (heteroscedastic head; optional MC-dropout). Outputs: PR curve where positive = pose correct under MSSD threshold, ranked by confidence; AUROC; reliability diagram / ECE-style calibration; per-variant AR. Also characterise *real* Primesense artefact statistics (hole ratio, edge-pixel error) vs PBR to justify the noise model.

**Domain-shift evidence (cross-cutting):** t-SNE of backbone features (sim vs real), MMD and proxy A-distance via a linear domain classifier; per CLAUDE.md, produce these via scripts, never guessed.

**Statistics:** 3 seeds per config; bootstrap 95% CIs over test instances; paired tests between configs on the same instances with Holm correction; effect sizes reported.

**Compute budget estimate:** ~30–60 min per PBR run at 128×128 crops → RQ1 (12 runs) + RQ3 (15 runs) ≈ 1–1.5 GPU-days; RQ2 fine-tunes are short (~45 runs × ~5 min). Will be confirmed by timing one run on Day 4; scale seeds/objects down if needed.

**GDRNPP track (timeboxed ≤2 days, Days 5–6):** clone official repo into `Final/code/gdrnpp/`, run pretrained T-LESS inference with GT/provided detections, evaluate with our `bop_metrics.py` on the same test subset. GDRNPP's custom ops are Linux-oriented; if native Windows build fails, the user may set up WSL2 themselves (I will not change system-wide config). Optional stretch: few-shot fine-tune of GDRNPP at K=50. **Fallback:** if not running by end of Day 6, report it as a cited literature reference point only and note in limitations.

## Timeline (11/12 → 11/30)
| Days | Dates | Work |
|---|---|---|
| 1–2 | 11/12–11/13 | Download T-LESS (base, models, train_pbr, train_primesense, test_primesense BOP'19); verify BOP structure; data EDA (visibility, symmetry, depth hole stats); install extra deps in `.venv` |
| 3–4 | 11/14–11/15 | Implement data/crops/noise/model/losses/metrics; unit-check metrics on GT poses (should give perfect scores); time one training run |
| 5–6 | 11/16–11/17 | Baseline + GDRNPP timebox; start RQ1 runs (overnight) |
| 7–9 | 11/18–11/20 | RQ1 done; RQ3 runs; begin literature collection & verified bibliography |
| 10–11 | 11/21–11/22 | RQ2 few-shot grid; domain-shift analysis scripts |
| 12–13 | 11/23–11/24 | Stats, all figures/tables; ONNX export + latency |
| 14–16 | 11/25–11/27 | Write paper.md (Intro, Background, Methods, Data, Results, Discussion, Conclusion, AI appendix) |
| 17–18 | 11/28–11/29 | Revision pass vs rubric, word count, reference count/format check; buffer |
| — | 11/30 | Submit |

## Paper structure (paper.md, target ~4,500 words)
1. Introduction & research background — industrial motivation, sim-to-real gap framed probabilistically (covariate shift p_sim(x) ≠ p_real(x), symmetry → multimodal p(R|x)), RQ1–3, contributions.
2. Related work — 6DoF pose (indirect/direct/RGB-D), BOP benchmark, domain randomization & PBR, depth sensor noise modeling, few-shot transfer & regularized fine-tuning, uncertainty/calibration.
3. Research & methods — model, losses (with equations), freezing regimes, noise models, metrics, statistical protocol.
4. Materials & data — T-LESS, subset rationale, ITODD→T-LESS justification, EDA figures.
5. Results — per RQ: tables with CIs and significance, figures.
6. Discussion & conclusion — interpretation, precision–recall trade-offs, limitations (GT crops, object subset, single dataset/sensor, laptop compute), future work.
References (APA) · Appendix A: AI use · Appendix B: hyperparameters.

**Citation policy:** no fabricated references. Each candidate source is verified (DOI/arXiv/venue) via web search before entering `references.md`; anything unverified stays `[Citation Needed]`. Target ≥35 entries (≥20 scholarly) to keep margin above the 30/15 requirement. Reference PDFs in `Final/Reference/` are format examples only.

## Verification
- Data loader: assert BOP files present; visualise projected 3D model bboxes on random real/PBR frames (GT overlay check).
- Metrics: feeding GT poses yields ADD=0, MSSD=0, recall=1; symmetric-object sanity check (rotating by a listed symmetry gives zero symmetry-aware error).
- Losses: symmetric PM loss is invariant under listed symmetry transforms (unit test).
- Training: loss curves logged; overfit-a-tiny-batch smoke test before full runs.
- Repro: every result CSV records config + seed + git-less hash of config; figures regenerated from CSVs by `analysis/` scripts only.
- Paper: word count 3,000–5,000; reference count & scholarly count check; rubric self-review.
