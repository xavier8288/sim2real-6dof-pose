# Code for "Where Does the Sim-to-Real Gap Live? Decomposing Loss, Sensor and Data Effects in RGB-D 6DoF Pose Estimation"

This folder contains only the code behind the results reported in the paper, organised by paper section.
Datasets, trained checkpoints and result files are not included.

## Naming: research-question numbers

The paper orders the research questions as loss → sensor → labels. The experiments were run under an earlier
numbering, which still appears in run names, config keys and result folders:

| Paper | Topic | Name inside code, configs and `results/` |
|---|---|---|
| RQ1 | Rotation loss | `rq1` |
| RQ2 | Depth-artefact injection, confidence | `rq3` (e.g. `rq3_lowres_s0`, `results/rq3/`) |
| RQ3 | Few-shot fine-tuning, recalibration | `rq2` (e.g. `rq2_clean_full_k50_s0`, `results/rq2/`) |

File and folder names in this upload follow the **paper** numbering; comments in each file state the mapping.

## Layout

```
code_upload/
  posebench/            Library: data, model, losses, metrics, training, evaluation, ICP, statistics, ONNX
  configs/              base.yaml (all defaults) and the batch files that define every experiment run
  experiments/          Batch runner, few-shot batch generator, few-shot pilot (iteration budget)
  analysis/
    s3_data/            Section 3.4  exploratory data analysis
    s4_2_rq1_loss/      Section 4.2  rotation-loss ablation
    s4_3_rq2_depth_noise/  Section 4.3  depth-artefact injection and confidence
    s4_4_rq3_fewshot/   Section 4.4  few-shot fine-tuning and recalibration
    s4_5_domain_shift/  Section 4.5  feature-space domain shift
    s4_6_icp/           Section 4.6  ICP refinement
    s4_7_deployment/    Section 4.7  6- vs 30-object model
    figures/            Figs. 1 and 2
  reference_gdrnpp/     Inference wrapper for the pretrained GDRNPP reference model
  tests/                Unit tests (32)
```

## Where each paper result comes from

| Paper item | Script | Output (under `Final/results/`) |
|---|---|---|
| Section 3.4, Appendix B.3 (hole and outlier rates, visibility) | `analysis/s3_data/eda_tless.py` | `eda/summary.json`, `eda/instance_stats_*.csv` |
| Fig. 1 | `analysis/figures/fig_pipeline.py` | `figures/fig_pipeline.png` |
| Fig. 2 | `analysis/figures/fig_noise_examples.py` | `figures/fig_noise_examples.png` |
| Section 4.1, Table 3, Fig. 3 | `analysis/s4_2_rq1_loss/rq1_loss_analysis.py` | `rq1/*.csv`, `figures/fig_rq1_*.png` |
| Table 4, Fig. 4 | `analysis/s4_3_rq2_depth_noise/rq2_depth_noise_analysis.py` | `rq3/*.csv`, `figures/fig_rq3_*.png` |
| Figs. 5–6, Section 4.4 | `analysis/s4_4_rq3_fewshot/rq3_fewshot_analysis.py` | `rq2/*.csv`, `figures/fig_rq2_*.png` |
| Fine-tuning iteration budget (Appendix B.2) | `experiments/rq3_fewshot_pilot.py` | `rq2/pilot_*.csv` |
| Fig. 7, Section 4.5 | `analysis/s4_5_domain_shift/domain_shift.py` | `domain_shift/shift.csv`, `domain_shift/fig_*.png` |
| Fig. 8, Section 4.6 | `analysis/s4_6_icp/icp_study.py` (`--tonly` for translation-only ICP) | `icp/*.csv`, `figures/fig_icp_*.png` |
| Table 5: 30-object row | `analysis/s4_7_deployment/six_vs_thirty.py` | `six_vs_thirty/*.csv` |
| Table 5: ONNX parity and latency | `python -m posebench.export_onnx` | `onnx/parity.json`, `onnx/latency.csv` |
| Table 5 and Section 4.7: GDRNPP | `reference_gdrnpp/gdrn_infer.py` | `runs/gdrnpp_*/` |

## Setup

Python 3.11 in a virtual environment, PyTorch 2.6 with CUDA, then `pip install -r requirements.txt`.
The folder is expected to sit inside the project root next to `data/` and `results/`: every relative path in the
configs is resolved against the parent of this folder.

```
Final/
  code_upload/   (this folder)
  data/tless/    T-LESS in BOP format: models_eval/, models_cad/, train_pbr/, train_primesense/,
                 test_primesense/, test_targets_bop19.json
  data/cache/    crop caches built in step 1
  results/       created by the scripts
```

## Reproduction order

All commands are run from `code_upload/`.

1. **Data.** Build the crop caches, then the exploratory statistics. The hole-ratio samples used by the injector
   are read from `results/eda/instance_stats_train_primesense.csv`, so the EDA must run before any noise training.
   ```
   python -m posebench.data.cache --split train_pbr --objects 1 4 5 18 20 21 --max-per-obj 25000 --jitter --scenes 0-44
   python -m posebench.data.cache --split train_pbr --objects 1 4 5 18 20 21 --max-per-obj 350 --scenes 45-49 --out ../data/cache/val_pbr
   python -m posebench.data.cache --split train_primesense --objects 1 4 5 18 20 21 --max-per-obj 300 --jitter
   python -m posebench.data.cache --split test_primesense --objects 1 4 5 18 20 21 --bop19
   python analysis/s3_data/eda_tless.py
   ```
2. **Training.** Each batch file lists its runs; one run is `python -m posebench.train --set name=... <overrides>`.
   ```
   python experiments/run_batch.py --batch configs/batches/batch01_rq1.yaml --hours 12        # paper RQ1
   python experiments/run_batch.py --batch configs/batches/batch02b_rq3_s0.yaml --hours 6     # paper RQ2, seed 0
   python experiments/run_batch.py --batch configs/batches/batch03_rq3_s12.yaml --hours 10    # paper RQ2, seeds 1-2
   python experiments/rq3_fewshot_pilot.py --mix 0.5                                          # iteration budget
   python experiments/make_rq3_fewshot_batches.py --iters 1500
   python experiments/run_batch.py --batch configs/batches/batch04a_rq2_clean.yaml --hours 12    # paper RQ3
   python experiments/run_batch.py --batch configs/batches/batch04b_rq2_combined.yaml --hours 12 # paper RQ3
   python experiments/run_batch.py --batch configs/batches/batch02a_all30.yaml --hours 4      # 30-object model
   ```
   The pm_sym seed-0 run of the loss study is named `baseline_pm_sym_s0` and was trained first with
   `python -m posebench.train --set name=baseline_pm_sym_s0`.
3. **GDRNPP reference.** Clone the official repository (https://github.com/shanice-l/gdrnpp_bop2022) into
   `reference_gdrnpp/gdrnpp_bop2022/`, run `python download_weights.py` there, then
   `python gdrn_infer.py --set tlessPbrSO` and `--set tlessSO`. This must precede the ICP study.
4. **Analyses.** Run the scripts in the table above. `--prep` flags (few-shot, domain shift, ICP) run the GPU
   inference step first; without it, cached intermediate files are reused.
5. **Tests.** `python -m pytest tests -q` (metric and loss tests need `../data/tless`).

## Not included

- Datasets, crop caches, checkpoints, ONNX files and result files (too large; regenerated by the steps above).
- The cloned GDRNPP repository and its weights (third-party; see step 3).
- Design-phase tools not used for any reported result (compute-budget model, data-loader profiling, timed pipeline).
