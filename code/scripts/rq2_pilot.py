"""RQ2 pilot (paper RQ3): choose the fine-tuning iteration budget WITHOUT touching the real test set.

Fine-tunes the clean pm_sym seed-0 model on K=20 real frames per object (fewshot_seed 0) for each
regime x budget, and scores every run on held-out real-train frames (train_primesense) that are > MIN_DEG
(symmetry-aware) from every frame the pilot runs train on (K=20, fewshot_seed 0). Synthetic val AR is also reported
(forgetting). The 0-iteration row is the un-fine-tuned source model.

Usage (from Final/code):  python scripts/rq2_pilot.py [--mix 0.5]
Outputs: results/rq2/pilot_{realonly,mix}.csv, results/rq2/pilot_holdout.json, runs results/runs/pilot_rq2_<regime>_it<iters>/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from posebench.config import FINAL_DIR, load_config, resolve  # noqa: E402
from posebench.data.bop_dataset import BopDataset  # noqa: E402
from posebench.data.fewshot import holdout_indices  # noqa: E402
from posebench.evaluate import evaluate_run  # noqa: E402
from posebench.train import Trainer  # noqa: E402

SOURCE = "results/runs/baseline_pm_sym_s0/checkpoints/last.pt"
REGIMES = ["full", "frozen"]
BUDGETS = [500, 1500, 3000]
K, K_MAX, SEEDS, MIN_DEG = 20, 20, [0], 15.0  # hold out vs the pilot's own training frames
FT = ["train.lr=1.0e-4", "train.batch_size=64", "train.warmup=50", f"train.init_from={SOURCE}",
      f"data.fewshot_k={K}", "data.fewshot_seed=0", "seed=0"]
# --mix m: batches are a fraction m real K-shot frames, rest synthetic replay. Without it: real-only fine-tuning
# (first pilot, results/rq2/pilot_realonly.csv: overfitting + forgetting -> mixing adopted, 2026-11-15).


def holdout(cfg: dict) -> np.ndarray:
    """Indices (into the real-train cache) of frames > MIN_DEG away from every K-shot training frame."""
    cache = resolve(cfg["data"]["fewshot_cache"])
    meta = np.load(cache / "meta.npz")
    obj = meta["obj_id"]
    keep = np.flatnonzero(np.isin(obj, cfg["objects"]))  # same position mapping as Trainer._build_dataset
    ds = BopDataset(resolve(cfg["data"]["root"]))
    sym = {o: ds.object_model(o).symmetry_transforms(72)[:, :3, :3] for o in cfg["objects"]}
    return keep[holdout_indices(obj[keep], meta["R"][keep], sym, K_MAX, SEEDS, MIN_DEG)]


def score(run_dir: Path, idx: np.ndarray, cfg: dict, model=None) -> dict:
    """AR on the held-out real-train frames (model selection) and on held-out synthetic data (forgetting)."""
    rt = evaluate_run(run_dir, cache=cfg["data"]["fewshot_cache"], tag="rtval", indices=idx, model=model)
    sim = evaluate_run(run_dir, cache=cfg["data"]["sim_val_cache"], tag="sim", model=model)
    return {"AR_rtval": rt["overall"]["AR"], "AR_sim": sim["overall"]["AR"]}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=float, default=None)
    a = ap.parse_args()
    ft = FT + ([f"data.fewshot_mix={a.mix}"] if a.mix else [])
    prefix = "pilot_rq2mix" if a.mix else "pilot_rq2"
    csv_name = "pilot_mix.csv" if a.mix else "pilot_realonly.csv"
    out = FINAL_DIR / "results" / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    cfg0 = load_config(None, ft + ["name=pilot_rq2_source"])
    idx = holdout(cfg0)
    obj = np.load(resolve(cfg0["data"]["fewshot_cache"]) / "meta.npz")["obj_id"][idx]
    json.dump({"n": int(idx.size), "per_obj": {int(o): int((obj == o).sum()) for o in np.unique(obj)},
               "min_deg": MIN_DEG, "k_max": K_MAX, "seeds": SEEDS}, open(out / "pilot_holdout.json", "w"), indent=1)
    print("held-out real-train frames:", idx.size, flush=True)

    # row 0: the un-fine-tuned source model, evaluated through a copy of its run directory
    rows = []
    src_dir = FINAL_DIR / "results" / "runs" / "baseline_pm_sym_s0"
    tmp = FINAL_DIR / "results" / "runs" / "pilot_rq2_source"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "config.yaml").write_text((src_dir / "config.yaml").read_text())
    (tmp / "checkpoints").mkdir(exist_ok=True)
    ck = tmp / "checkpoints" / "last.pt"
    if not ck.exists():
        ck.write_bytes((src_dir / "checkpoints" / "last.pt").read_bytes())
    rows.append({"regime": "none", "iters": 0, "train_s": 0.0, **score(tmp, idx, cfg0)})
    print(rows[-1], flush=True)

    for regime in REGIMES:
        for it in BUDGETS:
            name = f"{prefix}_{regime}_it{it}"
            cfg = load_config(None, ft + [f"name={name}", f"train.regime={regime}", f"train.iters={it}"])
            tr = Trainer(cfg)
            timing = tr.fit()
            rows.append({"regime": regime, "iters": it, "train_s": round(timing["train_seconds"], 1),
                         **score(tr.run_dir, idx, cfg, model=tr.model)})
            print(rows[-1], flush=True)
            del tr
            torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(out / csv_name, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
