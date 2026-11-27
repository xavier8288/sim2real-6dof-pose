# Work Log

One entry per plan phase, newest first. Detailed notes for each phase are linked from its entry.

---

## Day 12: Code comments and upload folder (2026-11-27)

**Status:** Done. All tests pass (32/32) in `code/` and in `code_upload/`.

### Decisions (author, 2026-11-27)
- Comment the originals in `code/`, then build the upload copy from them.
- Exclude the three design-phase tools from the upload: `compute_cost_model.py`, `profile_throughput.py`, `timed_pipeline.py`.
- Organise `code_upload/` by paper section, with file names in the paper's RQ numbering; `code_upload/` is git-ignored.

### Done
- Comments and docstrings added to 40 Python files and `base.yaml`. A parse-tree comparison with the previous commit confirms no code statement changed.
- Every file that uses an RQ number now states the mapping (code "RQ2" = paper RQ3 few-shot; code "RQ3" = paper RQ2 depth noise).
- `code/scripts/build_code_upload.py` rebuilds `code_upload/` (copies, renames, fixes `parents[k]` paths for the deeper folders, writes the README from `code/scripts/code_upload_README.md`).
- Two path changes exist only in the upload copy: `posebench/config.py` reads `configs/` from its own folder, and `gdrn_infer.py` imports `posebench` from `code_upload/`.
- Check: every upload script imports `posebench` from `code_upload/` and resolves data/results to `Final/`; re-running `six_vs_thirty.py` from the upload reproduced `results/six_vs_thirty/` exactly.

---

## Day 11: Trimming pass (2026-11-26)

**Status:** Main body (Sections 1–5) cut from about 6,260 to 5,290 words (counting headings and captions; excluding tables, equations and parenthetical citations). Without headings and captions it is about 4,870.

### Done (author approved the 810-word plan plus the extra cuts)
- §1.1–1.2 tightened; §1.4 RQs and contributions condensed to one item each, headline numbers kept; §1.3 untouched.
- §2.4–2.5 and §2.7–2.8 turned into compact prose; Fig. 1–2 captions shortened.
- §3.2 and §3.3 condensed; the symmetry check moved from §3.5 to Appendix B.1.
- §4.4 and §4.6 drop numbers already in figures and tables; all figure captions shortened to one sentence; small cuts in §4.1–4.3, §4.5 and §4.7.
- §5.1 and §5.3 condensed; §5.5 shortened to three sentences.
- No reported number was changed.

---

## Day 11: GDRNPP depth-use clarification (2026-11-26)

**Status:** Wording only; no numbers changed.

### Findings (read-only check of `code/gdrnpp/`)
- Our GDRNPP reference is RGB-only: the released T-LESS weights (`tlessPbrSO`, `tlessSO`) have `INPUT.WITH_DEPTH=False` and `DEPTH_BACKBONE.ENABLED=False`.
- GDRNPP has two optional depth routes:
  - post-hoc fast depth refinement (`TEST.USE_DEPTH_REFINE`): translation only, a median depth offset along the viewing ray, analogous to our translation-only ICP;
  - a depth-input variant (`GDRN_Dstream_double_mask.py`): no T-LESS config or weights are released, so it would need full training, which is not feasible before the deadline.

### Done (author approved)
- §2.9: released models are RGB-only; GDRNPP's own depth refinement is not used; depth enters only through our ICP study (§2.6).
- §4.6: translation-only ICP is noted as analogous to GDRNPP's fast depth refinement (cited as shanice-l, n.d.).
- §5.3: a depth-input GDRNPP was not trained (limitation). §5.4: training it with and without low-resolution injection added as future work.

---

## Day 8–10: Phase D drafting, Sections 1–3, Fig. 1, Appendix B (2026-11-20)

**Status:** Abstract, Sections 1–5 and Appendices A–B drafted. Trimming was deferred by the author (2026-11-20).
**Details:** [../paper/sections/](../paper/sections/) · [../paper/references.md](../paper/references.md)

### Decisions (author, 2026-11-20)
- Write each paper section in its own file under `paper/sections/`.
- Resolve the two `[Citation Needed]` markers in §1.1 with industrial bin-picking sources.
- Keep the headline numbers in §1.1 and §1.4.
- Move implementation details from Section 2 to Appendix B.
- Do not trim §1.3.

### Done
- `01_introduction.md`, `02_methods.md`, `03_data.md`, `04_results.md` (Tables 3–5, Figs. 3–8), `05_discussion.md`, `00_abstract.md`, `appendix_a_ai_use.md` (the AI tool is cited as Anthropic, 2026), `appendix_b_hyperparameters.md`.
- Four verified references added (52 entries, 46 scholarly):
  - Gorschlüter et al. (2022) and Bogue (2023) for the industrial motivation;
  - Kleeberger et al. (2019) for the cost of real 6D annotation;
  - Drost et al. (2017) for ITODD in §3.2.
- Fig. 1 pipeline diagram: `code/analysis/fig_pipeline.py` → `results/figures/fig_pipeline.png`. It marks where each RQ intervenes.
- Tables renumbered by order of appearance: Table 1 = depth artefacts (§2.3), Table 2 = data splits (§3.1).

- Correction in §5.1: a pilot result was compared like-for-like. Seed-0 AR is 0.356 on uncluttered real frames vs 0.362 on the test set; the earlier note compared it with the 3-seed mean of 0.391. Conclusion unchanged: clutter does not drive the accuracy gap.
- Unit tests: 32/32 pass.

### Open
- Prose length (excluding tables, headings and captions):
  - §1: about 1,490 words; §2: about 1,430; §3: about 650; §4: about 1,390; §5: about 800.
  - The total is about 5,760, so roughly 800 words must be cut to reach the 5,000-word cap (agreed option (a): one trimming pass over the whole paper).

---

## Day 6: Translation-only ICP, ONNX Runtime GPU, outline decisions, verified bibliography (2026-11-16)

**Status:** Done. Phase D (drafting) is waiting for your go-ahead.
**Details:** [08_icp_and_deployment.md](08_icp_and_deployment.md) · [../paper/references.md](../paper/references.md) · [../paper/outline.md](../paper/outline.md)

### Decisions (author, 2026-11-16)
- Translation-only ICP for GDRNPP first, then the ONNX Runtime fix by switching to a CUDA 12 build.
- Outline:
  - D1: renumber the RQs to loss → sensor noise → few-shot.
  - Title option 1.
  - D3: keep ICP in Results.
  - D4: APA 7.
- Start B, the bibliography.

### Findings
- **Translation-only ICP for GDRNPP:** keeping its rotation removes most of the full-ICP damage (+0.050 vs full ICP), and the median translation error roughly halves (8.2 → 4.7 mm).
  - On crop depth there is still no net AR gain (−0.011 PBR; −0.003 n.s.).
  - With ground-truth-mask segmentation, AR rises robustly by +0.018 to +0.022. The best real AR in the study is 0.811.
  - Lesson: refine only the weak axis, and only on segmented depth.
- **ONNX Runtime CUDA:**
  - onnxruntime-gpu 1.31.1 → 1.22.0 in the project venv (now pinned in `code/requirements.txt`).
  - Parity: AR 0.5628 vs 0.5630.
  - Batch-1 latency 2.7 ms, the fastest backend; ICP at k = 20 is about 17× that.
  - PyTorch GPU batch-1 latency varies about ±50% between runs (laptop clocks).
- **Bibliography:** 48 APA 7 entries in `paper/references.md`, 42 of them scholarly. Each was verified via DOI/publisher, CVF/PMLR/JMLR/NeurIPS or arXiv pages.
  - Long author lists were copied from the arXiv pages.
  - Fields that could not be confirmed were left out and are listed in the verification log.
  - A citation map assigns each source to its paper section.

### Code
- `posebench/refine/icp.py` (`translation_only`); `analysis/icp_study.py` (`--tonly`, `tonly_analysis`).

### Open / next (needs your agreement)
- Phase D: draft `paper.md` section by section, following the outline.
- Optional: check the few unconfirmed bibliography fields against the DOI pages yourself, or accept them as omitted.
- Push to GitHub.

---

## Day 5–6: Supplementary analyses, ICP study, ONNX/latency, paper outline (2026-11-15 → 11-16)

**Status:** Done, except the ONNX Runtime GPU latency (needs a decision on the onnxruntime build) and the outline decisions D1–D4.
**Details:** [07_supplementary_analyses.md](07_supplementary_analyses.md) · [08_icp_and_deployment.md](08_icp_and_deployment.md) · [../paper/outline.md](../paper/outline.md)

### Findings
- **GDRNPP reference** (official single-object weights, our wrapper, GT ROIs, RGB only): real AR 0.793 (PBR) and 0.774 (PBR + real), against our best 0.608. Much better rotation (2.7° vs 13.7°), worse translation (8.2 vs 5.9 mm). Adding real data did not help GDRNPP either.
- **6- vs 30-object model** (same instances): the 30-object model is −0.104 real AR, worse on every object; synthetic is unchanged. The 6-object numbers are optimistic per object.
- **Feature-space shift:**
  - Depth-stream PAD 1.69–1.89 vs RGB 1.22–1.31.
  - ρ(PAD_depth, gap) = 0.77.
  - Combined + fine-tuning closes the gap (0.026) but stays separable (PAD 1.77): invariance is not needed for robustness.
- **ICP** (point-to-point, 20 iterations, 3 seeds):
  - Real AR +0.050 for clean, +0.034 for combined, +0.036 for combined + fine-tuning; best deployable 0.644. Iterating matters, since k = 1 gives only +0.01.
  - Basin 5–30°; already-accurate poses degrade, so GDRNPP gets −0.06.
  - ICP widens the gap (combined + fine-tuning 0.023 → 0.067), because it exploits depth.
  - Confidence + ICP fitness improves failure-detection AUROC for every model (+0.035 to +0.087, robust).
- **ONNX:**
  - The export is exact (AR identical, max rotation difference 0.008°).
  - The network takes about 5 ms per instance at batch 1 (GPU, or ONNX Runtime CPU, which is 4× faster than PyTorch CPU).
  - ICP costs about 10× the network.

### Code
- `gdrnpp/{gdrn_infer.py, download_weights.py}`
- `analysis/{six_vs_thirty.py, domain_shift.py, icp_study.py}`
- `posebench/refine/icp.py`, `posebench/export_onnx.py`
- `tests/test_icp.py`

### Process notes
- The ICP run took 4.7 h, against my estimate of 1–2 h; that estimate was wrong.
- The first queued launch never started because of a broken wait loop.
- The GDRNPP PBR-only latency measured on a shared GPU was discarded.

### Open / next (needs your agreement)
- ONNX Runtime GPU latency: swap to an onnxruntime-gpu build for CUDA 12 (recommended), add the CUDA 13 runtime, or skip.
- Outline decisions D1–D4 (RQ renumbering, title, ICP placement, APA).
- Phase B (verified bibliography) and phase D (drafting): waiting for your go-ahead.
- Optional: translation-only ICP for GDRNPP (about 15 min GPU). Push to GitHub.

---

## Day 5: RQ2 complete (2026-11-15)

**Status:** Done. Batches 04a and 04b ran all 96 runs (exit code 0, 09:59–16:59). Recalibration prep and the full analysis are done.
**Details:** [05_rq2_analysis.md](05_rq2_analysis.md) · `results/rq2/` · `results/figures/fig_rq2_{ar_vs_k,calibration}.png`

### Findings (3 seeds; image-bootstrap CIs; Holm-corrected; robust = significant + 3/3 seeds)
- **Few-shot fine-tuning helps, increasing in K.**
  - Clean source: 0.391 → 0.488 at K = 50 (full).
  - Combined source: 0.563 → 0.606, about four times smaller per K, and n.s. at K = 5.
  - Real frames and simulated sensor noise are largely substitutes; combined + l2sp at K = 50 is best (0.608, gap 0.023).
- **Sensor-noise simulation is worth more than 50 real frames per object:** clean + full fine-tuning at K = 50 is still −0.075 vs the combined source at K = 0 (robust). Caveat: the few-shot frames are uncluttered turntable views.
- **Regimes:** full ≈ l2sp > partial (−0.01 to −0.016) > frozen (−0.03 to −0.046) on the clean source, all robust. The low-level filters must adapt, consistent with RQ3's resolution finding.
  - L2-SP keeps the same accuracy with 3.6× less backbone drift (‖w − w₀‖² 23.6 vs 85.7, seed 0).
- **Forgetting:** synthetic AR −0.013 to −0.027 everywhere, independent of K (bounded by the replay half).
- **Discrete-symmetric objects gain nothing** from real frames on the combined source (0.588 → 0.590). Consistent with RQ1's symmetry-ambiguity floor.
- **Calibration:** recalibrating the un-fine-tuned model on just 5 real frames per object cuts real ECE from 0.346 to 0.209, better than fine-tuning at any K (0.27 at K = 50; p_Holm < 0.002).
  - Fine-tuning improves ranking instead (AUROC 0.84 → 0.87, and 0.87 → 0.90 for combined).
  - Residual overconfidence comes from prior shift: the success rate on the uncluttered calibration frames is 0.50–0.56 vs 0.31 on the cluttered test set.

### Code
- `analysis/rq2_analysis.py`; the fixed figure layout was re-rendered.

### Open / next (needs your agreement)
- GDRNPP time-box (not started).
- Optional: paired 6-object vs 30-object comparison; feature-drift analysis (MMD/CKA) for selected RQ2 cells.
- ONNX export and latency; bibliography; paper drafting.
- Push to GitHub (waiting for your go-ahead).

---

## Day 5: RQ2 design and pilots (2026-11-15)

**Status:** Done; see "RQ2 complete" above. Batches 04a then 04b launched back-to-back at 09:59, with no effective deadline (24 h). The first run took 4.4 min (real AR 0.428 at K = 5, full), so 96 runs are expected to take about 7 h, finishing around 17:00.
**Outputs:** `results/rq2/pilot_realonly.csv`, `results/rq2/pilot_mix.csv`, `results/rq2/pilot_holdout.json`

### Agreed design
- **Grid:** starting model {clean, combined} × K {5, 10, 20, 50} real frames per object × regime {full, partial, frozen, l2sp} × seed {0, 1, 2} = 96 runs.
  - K = 0 is the starting model itself.
  - Seed s fine-tunes the seed-s starting model on the K-shot set drawn with seed s; sets are nested in K.
- **Fixed settings for every cell:** lr 1e-4, batch size 64, warm-up 50 steps, cosine decay.
- **Recalibration-only baseline:** the K = 0 model with isotonic calibration fitted on the same K labelled real frames. It answers whether K labels are better spent on fine-tuning or on recalibration.
- **Few-shot pool:** `train_primesense` turntable crops (isolated objects, no clutter); 300 cached per object.

### Pilot rule
- The iteration budget is chosen on held-out real-train frames, never on test.
- **Held-out set:** frames more than 15° (symmetry-aware) from every frame the pilot trains on (K = 20, seed 0). That leaves 886 frames.
  - Object 1 has 0 held-out frames and object 4 has 22, because continuous symmetry makes most views near-duplicates.
- Code: `posebench/data/fewshot.py`, `scripts/rq2_pilot.py`.

### Pilot 1: real-only fine-tuning (clean s0, K = 20)

| Regime | Iterations | Held-out real AR | Synthetic val AR |
|---|---|---|---|
| none | 0 | 0.356 | 0.686 |
| full | 500 | 0.405 | 0.509 |
| full | 1,500 | 0.355 | 0.438 |
| full | 3,000 | 0.319 | 0.379 |
| frozen | 500 | 0.319 | 0.495 |
| frozen | 1,500 | 0.292 | 0.431 |
| frozen | 3,000 | 0.269 | 0.381 |

- **Memorization:** the training rotation error fell to 0.038 by 300 iterations (vs 0.125 at the end of synthetic training).
- **Forgetting:** synthetic AR collapsed; freezing the backbones did not prevent it.
- **Conclusion:** results would be dominated by the stopping point. Rejected; kept as a negative result for the paper.
- **Side finding:** the starting model scores only 0.356 on *uncluttered* real frames, below its 0.391 on the cluttered test set. Clutter is not what drives the gap.

### Pilot 2: mixed batches (50% real K-shot, 50% synthetic replay); adopted

| Regime | Iterations | Held-out real AR | Synthetic val AR |
|---|---|---|---|
| full | 500 | 0.463 | 0.666 |
| full | 1,500 | 0.462 | 0.671 |
| full | 3,000 | 0.455 | 0.673 |
| frozen | 500 | 0.385 | 0.652 |
| frozen | 1,500 | 0.380 | 0.655 |
| frozen | 3,000 | 0.382 | 0.661 |

- AR plateaus from 500 to 3,000 iterations, so the result is insensitive to the budget. Synthetic AR is retained (−0.015).
- Full fine-tuning gains +0.11 on held-out real data, on every object; frozen gains +0.03.
- **Chosen:** 1,500 iterations (middle of the plateau).
- Code: `data.fewshot_mix`. The synthetic replay part receives the source model's depth noise (combined source: combined); real frames are never noised.
- Batches: `configs/batches/batch04a_rq2_clean.yaml` and `batch04b_rq2_combined.yaml` (48 runs each, generated by `scripts/make_rq2_batches.py`). Estimated 4–4.5 min per run, about 3.5 h per batch.

### Open / next
- After 04b: run `analysis/rq2_analysis.py --prep`. It is written; the source-only smoke test reproduces the RQ3 numbers.
  - `--prep` evaluates the source models on the real-train pool, which the recalibration-only baseline needs.
- **Paper:** add a reference for mixed or replay fine-tuning in sim-to-real (currently [Citation Needed]).

---

## Day 5: RQ3 complete (2026-11-15)

**Status:** Done. 18 RQ3 runs (6 variants × 3 seeds), analysis run after batch 03 as agreed.
**Details:** [04_rq3_analysis.md](04_rq3_analysis.md) · `results/rq3/` · `results/figures/fig_rq3_*.png`

### Findings (pm_sym, 3 seeds; 95% image-bootstrap CIs; Holm-corrected)
- **Depth-artifact training robustly improves real AR for every variant** (3/3 seeds, p_Holm < 1e-4). Clean 0.391 → lowres 0.562, combined 0.563, holes 0.450, flying 0.445, gaussian 0.424.
- **Combined = lowres** (Δ = +0.0003 [−0.006, 0.007], n.s.). Resolution degradation is the dominant real-depth discrepancy; the other artifacts add nothing on top of it.
- **The sim-to-real gap falls by about 70%:** 0.300 → 0.083 (combined). The cost is −0.045 synthetic AR, a robustness trade-off. Contrast with RQ1, where the loss raised both domains equally and left the gap unchanged.
- **Confidence ranking survives the shift:** real AUROC 0.82–0.88, and precision at 25% coverage is 0.68 (clean) and 0.92 (lowres/combined).
- **Calibration does not survive it:** after synthetic-only isotonic calibration, synthetic ECE is about 0.02 but real ECE is 0.35 (clean), uniformly overconfident. lowres and combined halve it to about 0.18 (p_Holm < 0.002).
- **Gaussian and flying raise AR but slightly lower AUROC** (−0.02, significant). Accuracy and failure detectability are different objectives.
- At τ = 0.1d (sensitivity check), the ECE and AUPRC conclusions hold, but the AUROC differences are not significant.

### Code
- `analysis/rq3_analysis.py`, `posebench/confidence.py`, `ClusterBootstrap.index_replicates` in `posebench/stats.py`. 26 tests pass.

### Open / next (needs your agreement)
- RQ2 few-shot fine-tuning grid. RQ3 suggests starting from the **combined** (or lowres) model as well as the clean one, and adding few-shot *recalibration* as an outcome.
- GDRNPP time-box (Days 5–6 in the plan, not started).
- Paired 6-object vs 30-object comparison (optional).
- Push to GitHub (waiting for your go-ahead).

---

## Days 4–5: Subset confirmed, compute baseline, RQ1 batch, 30-object baseline (2026-11-13 → 11-14)

**Status:** In progress. RQ1 training is complete; RQ1 statistical analysis is pending; batch 02a is running.
**Details:** batch logs in `results/batches/<batch>/batch_log.jsonl` · cost model in `results/compute/`

### Done
- **Object subset confirmed (2026-11-13):** objects 1, 4, 5, 18, 20, 21. Object 5 replaced 27, so there are two objects for each symmetry class: continuous (1, 4), discrete 2-fold (5, 20) and none (18, 21). The earlier runs that included object 27 are archived in `results/runs/_archive_subset_with_obj27/`.
- **Timed baseline** (`baseline_pm_sym_s0`, new subset): the full pipeline took 53.4 min.
  - Cache build 16.6 min, training 34.4 min (9.73 it/s, 81% mean GPU utilisation, 54.6 W), evaluation 2.4 min.
  - Real AR 0.362, held-out synthetic AR 0.686.
- **Compute-cost model** (`analysis/compute_cost_model.py`): projects the full experiment grid at 4.0 / 20.7 / 34.2 / 50.7 / 99.4 h for 1 / 6 / 10 / 15 / 30 objects. Decision: keep 6 objects for the grid, plus a one-off 30-object baseline as a scale reference.
- **Batch runner** (`scripts/run_batch.py`): checks each job against a deadline before starting it, can resume, and stops cleanly when a STOP file appears.
- **Batch 01** (2026-11-13 22:03 → 11-14 05:13): 11 RQ1 runs plus the 30-object caches. All jobs exited with code 0.
  - RQ1 runs: 35.8–37.6 min each.
  - 30-object caches: 623,640 training, 10,500 synthetic-validation and 6,666 test crops; 58 GB. The training cache took 27 min against an estimated 60, because frames shared by several objects are decoded once.

### RQ1 results (real and held-out synthetic AR, 3 seeds each; raw means, before significance testing)
| Rotation loss | Real AR (s0 / s1 / s2) | Real mean | Synthetic mean | Sim − real gap |
|---|---|---|---|---|
| quat_mse | 0.171 / 0.175 / 0.162 | 0.169 | 0.385 | 0.215 |
| geodesic | 0.208 / 0.205 / 0.210 | 0.207 | 0.513 | 0.306 |
| pm | 0.261 / 0.288 / 0.255 | 0.268 | 0.568 | 0.300 |
| pm_sym | 0.362 / 0.402 / 0.410 | 0.391 | 0.691 | 0.300 |

- The losses rank the same way (pm_sym > pm > geodesic > quat_mse) on every seed, in both domains. The spread across seeds (about ±0.02) is far smaller than the gaps between losses.
- The absolute sim-to-real gap is about 0.30 AR for most losses. quat_mse's smaller gap comes from its low synthetic score, so it shouldn't be read as better transfer.

### Decisions (2026-11-14)
- RQ3 uses **pm_sym** (best RQ1 loss). The clean variant reuses the RQ1 pm_sym runs.
- Batch 02 is split into two sections of about 3 h each: **02a**, the 30-object baseline; **02b**, the five RQ3 noise variants at seed 0. Seeds 1–2 of RQ3 follow in batch 03.

### Batch progress
| Batch | Jobs | Started | Deadline | Status |
|---|---|---|---|---|
| 01 `batch01_rq1` | 11 RQ1 runs + 3 cache builds | 11-13 22:03 | 11-14 06:03 | Done 05:13, all exit 0 |
| 02a `batch02a_all30` | `all30_pm_sym_s0` (30 objects, 100k iterations, est. 3.1 h) | 11-14 07:36 | 11-14 11:06 | Done 11:03 (206.7 min), exit 0 |
| 02b `batch02b_rq3_s0` | `rq3_{lowres,gaussian,holes,flying,combined}_s0` | 11-14 17:29 | 11-14 20:29 | Done 20:24, all 5 runs finished (33.7–38.9 min each), exit 0 |
| 03 `batch03_rq3_s12` | `rq3_{lowres,gaussian,holes,flying,combined}_s{1,2}` (10 runs) | 11-14 20:43 | 11-15 03:13 | Done 02:26, all 10 runs finished (33.7–35.4 min each), exit 0, none skipped |

### RQ1 statistical analysis (done 2026-11-14)
Full write-up: [03_rq1_analysis.md](03_rq1_analysis.md). Script: `analysis/rq1_analysis.py`, using the new `posebench/stats.py` (4 new tests; 22/22 pass). Four figures, `fig_rq1_*.png`.
- **Method:**
  - Per-instance AR, averaged over seeds.
  - 95% image-level cluster-bootstrap confidence intervals.
  - Wilcoxon signed-rank test on per-image differences, rank-biserial effect size, Holm correction.
  - An effect counts as robust only if it is also consistent across all 3 seeds.
- **Robust ranking:** pm_sym > pm > geodesic > quat_mse in both domains. All Holm-adjusted p < 1e-26, 3/3 seeds. Real AR: pm_sym 0.391 [0.374, 0.410] vs quat_mse 0.169 [0.160, 0.179].
- **Symmetry:** the symmetry-aware term gives its largest gain on discrete-symmetric objects (+0.236 real AR over pm). On asymmetric objects, where pm_sym ≡ pm, the difference is small and not seed-consistent. These objects act as a built-in control.
- **The sim-to-real gap is not reduced by the loss:** about 0.30 absolute for geodesic, pm and pm_sym. Only the relative drop is smaller for pm_sym (43% vs 53–60%).
- **The occlusion hypothesis is refuted:** every loss falls to about 0.04 AR below 30% visibility. The differences between losses grow with visibility.
- **Gross rotation failures don't depend on the loss:** about 25% of real instances have more than 90° error whichever loss is used. This motivates detecting failures with the confidence head (RQ3).

### 30-object baseline (`all30_pm_sym_s0`, batch 02a)
- **Overall AR:** real **0.299** (n = 6,666), held-out synthetic **0.650** (n = 10,500). Gap 0.35 (54% relative drop).
- **Real AR by symmetry class:** continuous 0.363, discrete 0.252, none 0.122.
- **The 6 subset objects do worse in the 30-object model.** Real AR per object vs the 6-object model at seed 0:

  | Object | 30-object model | 6-object model |
  |---|---|---|
  | 1 | 0.277 | 0.306 |
  | 4 | 0.327 | 0.424 |
  | 5 | 0.307 | 0.549 |
  | 18 | 0.138 | 0.282 |
  | 20 | 0.151 | 0.317 |
  | 21 | 0.126 | 0.326 |

  - The training budget per object was the same (about 3.3k iterations per object), so sharing one backbone across 30 objects costs accuracy.
  - The 6-object results should therefore be read as an optimistic per-object upper bound for this architecture.
  - Not yet tested for significance. A paired comparison needs the instance indices matched across the two test caches.
- **Throughput:** 10.5 it/s for the first 20k iterations, then about 7.8 it/s from about 30k onward, with GPU utilisation as low as 10%. The likely cause is the 58 GB memmap cache exceeding RAM, which makes the data loader wait on disk; this has not been verified. The 6-object cache (about 12 GB) is unaffected.

### RQ3 seed-0 results (batch 02b; single seed, so preliminary)
Training with depth-noise augmentation adds no throughput cost: about 11 it/s, 34 min per run. `combined` took 38.9 min.

| Variant (pm_sym, seed 0) | Real AR | Synthetic AR | Real AR (continuous / discrete / none) | Real median rotation / translation error | Confidence Spearman ρ (real) |
|---|---|---|---|---|---|
| clean (`baseline_pm_sym_s0`) | 0.362 | 0.686 | 0.357 / 0.419 / 0.307 | 35.6° / 8.6 mm | 0.70 |
| lowres | 0.542 | 0.649 | 0.572 / 0.569 / 0.377 | 15.6° / 5.9 mm | 0.75 |
| gaussian | 0.423 | 0.687 | 0.420 / 0.485 / 0.357 | 26.1° / 7.2 mm | 0.62 |
| holes | 0.447 | 0.694 | 0.440 / 0.533 / 0.366 | 21.8° / 8.1 mm | 0.69 |
| flying | 0.438 | 0.692 | 0.435 / 0.501 / 0.365 | 25.8° / 7.4 mm | 0.66 |
| combined | **0.563** | 0.650 | 0.593 / 0.584 / 0.406 | 13.8° / 5.8 mm | 0.74 |

- **Depth-artifact augmentation is by far the largest effect so far.**
  - `combined` raises real AR from 0.362 to 0.563 (+0.20), cutting the sim-to-real gap from 0.32 to 0.09.
  - For comparison, the best-vs-worst rotation loss in RQ1 differed by 0.22, and no loss changed the gap.
- **Resolution degradation (`lowres`) does almost all of the work.** It reaches 0.542 alone. Gaussian noise, holes and flying pixels each give +0.06–0.09.
  - This matches the EDA observation that real Primesense depth is blocky.
  - A caveat: the three per-artifact noise levels were calibrated on real-train statistics, while the lowres factor (3–6) was chosen by visual comparison.
- **Augmenting for realistic artifacts trades some synthetic accuracy for real accuracy.** `lowres` and `combined` lose about 0.04 synthetic AR, because the network learns to rely less on fine depth detail. The other three modes leave synthetic AR unchanged.
- The confidence-accuracy correlation on real data stays at about 0.62–0.75 in every variant. Whether augmentation improves *calibration* needs the full precision-recall and reliability analysis (RQ3 analysis script, not written yet).
- These numbers are preliminary: seed 0 only. The paired tests and confidence intervals need seeds 1–2 (batch 03).

### Next
- Batch 03: RQ3 seeds 1–2, 10 runs, about 6 h. Started 2026-11-14 20:43.
- RQ3 analysis script written: `analysis/rq3_analysis.py`, plus `posebench/confidence.py` and 4 new tests. Not run yet; it runs after batch 03, as agreed.
  - Agreed 2026-11-14: correct pose := MSSD < **0.2d** (primary), with 0.1d as a sensitivity check. At 0.1d only 7% of the clean model's real poses count as correct, too few for stable PR and calibration estimates.
  - Agreed: confidence is calibrated by isotonic regression fitted on **held-out synthetic data only**, then applied unchanged to real. There is no leakage, it matches zero-shot deployment, and the remaining real ECE measures the calibration shift.
- Batch 03 has a fixed 03:13 deadline inside the runner. The deadline isn't needed (your instruction), so a watcher relaunches any deadline-skipped jobs with a 24 h limit.
- Heavy CPU/GPU work waits until batch 03 finishes (your instruction).
- Optional: a paired 6-object vs 30-object comparison on matched instances.

---

## Days 3–4: Model, losses, metrics, noise injection, training pipeline (2026-11-12)

**Status:** Done. Code commit `a7d3806`; results and notes committed with this entry (local only, not pushed).
**Details:** [02_pipeline.md](02_pipeline.md) · runs in `results/runs/` · noise figure in `results/figures/fig_noise_examples.png`

### Done
- **Crop cache:** 128×128 object crops stored as memory-mapped files. Depth and masks use nearest-neighbour resampling.
  - Synthetic training: scenes 0–44, 124,124 crops.
  - **Held-out synthetic validation: scenes 45–49, 2,100 crops (new; used to measure the sim-to-real gap).**
  - Real few-shot pool: 1,800 crops. Real test: 2,111 crops.
- **Depth-noise injector**, calibrated on the real *training* frames only: lowres, gaussian, holes, flying.
- **Network:** two-stream ResNet-18 (RGB and depth), allocentric 6D rotation, depth-anchored translation, per-object heads, and a confidence head. Freezing regimes for RQ2: full, partial, frozen, L2-SP.
- **Four rotation losses** for RQ1 (`quat_mse`, `geodesic`, `pm`, `pm_sym`). The translation and confidence terms are identical across variants, and the confidence head is trained on a detached error so it can't affect the pose gradients.
- **GPU metrics:** MSSD, MSPD, ADD, ADD-S and rotation error over all model vertices; BOP-style AR without VSD.
- YAML-config `train.py` / `evaluate.py`. Every run evaluates on both the real test set and the held-out synthetic scenes.
- 18 unit tests, all passing.

### Checks
- All metric and loss checks from the plan pass: the ground-truth pose scores AR = 1; a symmetric pose gets about 0 MSSD but non-zero ADD; a 10 mm offset reads exactly 10.00 mm; `pm_sym` is symmetry-invariant to within 1e-4.
- Noise injector: hole ratio within ±0.02 of target, flying pixels only at edges, Gaussian std within 5% of the model.

### Findings
1. **Pilot run (6k crops per object) overfit:** AR 0.92 on training crops vs 0.57 on held-out synthetic scenes. The cache was rebuilt with about 3.4× more data, which cut that gap to 0.09.
2. **Baseline (`pm_sym`, seed 0):** AR **0.671 on held-out synthetic vs 0.317 on real**, a 0.35 sim-to-real gap. Median rotation error rises from 9.9° to 36.6° and translation error from 2.2 to 11.4 mm.
3. **Symmetry effect:** on synthetic data, AR falls from continuous (0.90) to discrete (0.64) to none (0.48). On real data all three classes collapse to about 0.3.
4. **The confidence head works:** Spearman correlation with pose accuracy is 0.86 on synthetic and 0.73 on real. The RQ3 precision-recall analysis is viable.
5. **Real depth is blocky and low-resolution,** found by comparing images side by side. Added a `lowres` noise mode that the original plan didn't include.

### Issues fixed
- `torch.cdist` lost precision (ADD-S of 0.065 mm at the true pose). Switched to the exact computation.
- The rotation-only loss now ignores the translation part of symmetries.
- Grouping in the recall table dropped `sym_class`; fixed.
- A profiling script fed through stdin hung, because Windows worker processes have to re-import the main script; moved it to a file.
- Log files are now ignored by git.

### Throughput / budget
- 10.6 it/s steady-state, so a 20k-iteration run takes about 32 minutes.
- Estimated remaining compute: RQ1 needs 11 more runs (about 6 h). RQ3 needs 5 noise variants × 3 seeds, about 15 runs (8 h). RQ2 fine-tunes are short.

### Open decisions
- Object subset (1, 4, 18, 20, 21, 27) is in use but still **unconfirmed** by you.
- Push to GitHub: waiting for your go-ahead.

### Next
Days 5–6: GDRNPP time-box, and start the RQ1 runs overnight (4 losses × 3 seeds).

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
