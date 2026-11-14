"""Compute-cost model: decompose one measured pipeline run into fixed + per-object costs and project the cost of
the full experiment grid for different object-subset sizes.

Inputs (measured, nothing guessed):
  results/compute/<name>/timing.json      per-stage wall time, GPU-busy seconds, energy (timed_pipeline.py)
  results/runs/<name>/train_log.csv       cumulative training seconds per 100 iterations
  data/cache/*/meta.npz                   crops per object actually built
  results/eda/object_table.csv            per-object instance counts for all 30 objects

Model (stated assumptions):
  cache_s(n)  = sum over objects of crops_obj x (measured seconds per crop)       -- upper bound: a frame shared by
                several selected objects is decoded once, so real cost is sub-linear
  train_s(n)  = startup_s + iters(n) / it_per_s, iters(n) = iters_per_obj x n    -- equal training per object
                (alternative "fixed" policy: iters(n) = 20k for every n)
  eval_s(n)   = (measured seconds per test instance) x test instances(n)
  disk(n)     = bytes per crop x crops(n)
Grid: RQ1 4 losses x S seeds, RQ3 (V-1) extra noise variants x S seeds (the clean variant reuses RQ1), RQ2 K-values
x regimes x S seeds short fine-tunes of `ft_iters_per_obj` x n iterations each; every run is evaluated on the
real test set and the held-out synthetic set.

Usage: python analysis/compute_cost_model.py --name baseline_pm_sym_s0 [--seeds 3] [--sizes 1 6 10 15 30]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402

BYTES_PER_CROP = 128 * 128 * (3 + 2 + 1)  # rgb uint8 x3, depth uint16, mask uint8
TRAIN_CAP = 25000


@dataclass
class Measured:
    objects: list[int]
    cache_train_s_per_crop: float
    cache_other_s_per_obj: float
    startup_s: float
    it_per_s: float
    iters: int
    eval_s_per_instance: float
    train_power_w: float
    eval_power_w: float
    gpu_util_train: float
    train_crops: dict[int, int]
    test_instances: dict[int, int]


def measure(name: str) -> Measured:
    tim = json.load(open(FINAL_DIR / "results" / "compute" / name / "timing.json"))
    st = {s["stage"]: s for s in tim["stages"]}
    log = pd.read_csv(FINAL_DIR / "results" / "runs" / name / "train_log.csv")
    # steady-state rate from the second half of training; startup = extrapolated time at iteration 0
    half = log[log.iter >= log.iter.max() / 2]
    rate = (half.iter.iloc[-1] - half.iter.iloc[0]) / (half.sec.iloc[-1] - half.sec.iloc[0])
    startup = float(log.sec.iloc[-1] - log.iter.iloc[-1] / rate)
    startup += st["train"]["wall_s"] - float(log.sec.iloc[-1])  # process start, model build, checkpoint save
    cache = FINAL_DIR / "data" / "cache"
    tr = pd.Series(np.load(cache / "train_pbr" / "meta.npz")["obj_id"]).value_counts().to_dict()
    te = pd.Series(np.load(cache / "test_primesense" / "meta.npz")["obj_id"]).value_counts().to_dict()
    n_obj = len(tim["objects"])
    other = sum(st[s]["wall_s"] for s in ("cache_test_real", "cache_fewshot_real", "cache_val_sim"))
    eval_wall = st["eval_real_test"]["wall_s"] + st["eval_sim_val"]["wall_s"]
    n_eval = sum(te.values()) + int(json.load(open(cache / "val_pbr" / "info.json"))["n"])
    return Measured(
        objects=tim["objects"],
        cache_train_s_per_crop=st["cache_train_sim"]["wall_s"] / sum(tr.values()),
        cache_other_s_per_obj=other / n_obj,
        startup_s=startup, it_per_s=rate, iters=int(log.iter.iloc[-1]),
        eval_s_per_instance=eval_wall / n_eval,
        train_power_w=st["train"]["energy_wh"] * 3600 / st["train"]["wall_s"],
        eval_power_w=(st["eval_real_test"]["energy_wh"] + st["eval_sim_val"]["energy_wh"]) * 3600 / eval_wall,
        gpu_util_train=st["train"]["mean_util"] / 100.0,
        train_crops={int(k): int(v) for k, v in tr.items()},
        test_instances={int(k): int(v) for k, v in te.items()},
    )


def per_object_counts(m: Measured) -> pd.DataFrame:
    """Train crops and test instances for all 30 objects, calibrated on the measured subset."""
    t = pd.read_csv(FINAL_DIR / "results" / "eda" / "object_table.csv")
    sub = t[t.obj_id.isin(m.objects)]
    # fraction of all PBR instances that survive scene 0-44 + visib>=0.1 (measured on uncapped objects)
    uncapped = [o for o in m.objects if m.train_crops[o] < TRAIN_CAP]
    r_train = (np.mean([m.train_crops[o] / float(sub.set_index("obj_id").n_train_pbr[o]) for o in uncapped])
               if uncapped else 0.75)
    r_test = sum(m.test_instances.values()) / float(sub.n_test_primesense.sum())
    t["train_crops"] = [m.train_crops.get(o, min(TRAIN_CAP, round(n * r_train))) for o, n in
                        zip(t.obj_id, t.n_train_pbr)]
    t["test_instances"] = [m.test_instances.get(o, round(n * r_test)) for o, n in zip(t.obj_id, t.n_test_primesense)]
    t["measured"] = t.obj_id.isin(m.objects)
    return t[["obj_id", "symmetry", "train_crops", "test_instances", "measured"]]


def subset_for_size(counts: pd.DataFrame, current: list[int], n: int) -> list[int]:
    """Current objects first (largest test sets first), then the remaining objects by test-set size."""
    cur = counts[counts.obj_id.isin(current)].sort_values("test_instances", ascending=False).obj_id.tolist()
    rest = counts[~counts.obj_id.isin(current)].sort_values("test_instances", ascending=False).obj_id.tolist()
    return (cur + rest)[:n]


def project(m: Measured, counts: pd.DataFrame, sizes: list[int], seeds: int, rq3_variants: int, rq2_k: int,
            rq2_regimes: int, ft_iters_per_obj: float, policy: str) -> pd.DataFrame:
    rows = []
    iters_per_obj = m.iters / len(m.objects)
    c = counts.set_index("obj_id")
    for n in sizes:
        objs = subset_for_size(counts, m.objects, n)
        crops = int(c.loc[objs, "train_crops"].sum())
        test = int(c.loc[objs, "test_instances"].sum())
        n_eval = test + 350 * n
        iters = iters_per_obj * n if policy == "per_object" else m.iters
        train_s = m.startup_s + iters / m.it_per_s
        ft_s = m.startup_s + ft_iters_per_obj * n / m.it_per_s
        eval_s = m.eval_s_per_instance * n_eval
        n_full = 4 * seeds + (rq3_variants - 1) * seeds
        n_ft = rq2_k * rq2_regimes * seeds
        grid_s = n_full * (train_s + eval_s) + n_ft * (ft_s + eval_s)
        grid_wh = (n_full * train_s + n_ft * ft_s) * m.train_power_w / 3600 + \
            (n_full + n_ft) * eval_s * m.eval_power_w / 3600
        cache_s = m.cache_train_s_per_crop * crops + m.cache_other_s_per_obj * n
        rows.append({
            "n_objects": n, "objects": " ".join(map(str, sorted(objs))), "train_crops": crops,
            "test_instances": test, "iters_per_run": int(iters),
            "one_run_min": round((train_s + eval_s) / 60, 1),
            "grid_runs": f"{n_full} full + {n_ft} fine-tune",
            "grid_hours": round(grid_s / 3600, 1),
            "grid_gpu_busy_hours": round((n_full * train_s + n_ft * ft_s) * m.gpu_util_train / 3600, 1),
            "grid_energy_kwh": round(grid_wh / 1000, 2),
            "cache_build_hours": round(cache_s / 3600, 2),
            "disk_gb": round(crops * BYTES_PER_CROP / 1e9, 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="baseline_pm_sym_s0")
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 6, 10, 15, 30])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--rq3-variants", type=int, default=6, help="clean + lowres + gaussian + holes + flying + combined")
    p.add_argument("--rq2-k", type=int, default=4, help="number of K>0 values, e.g. 5 10 20 50")
    p.add_argument("--rq2-regimes", type=int, default=4)
    p.add_argument("--ft-iters-per-obj", type=float, default=250.0, help="fine-tune iterations per object")
    a = p.parse_args()

    m = measure(a.name)
    counts = per_object_counts(m)
    out = FINAL_DIR / "results" / "compute"
    print("Measured components:")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.__dict__.items()
                      if k not in ("train_crops", "test_instances")}, indent=1))
    tables = {}
    for policy in ("per_object", "fixed"):
        df = project(m, counts, a.sizes, a.seeds, a.rq3_variants, a.rq2_k, a.rq2_regimes, a.ft_iters_per_obj,
                     policy)
        tables[policy] = df
        df.to_csv(out / f"cost_projection_{policy}.csv", index=False)
        print(f"\n=== policy: {policy} ({'iterations scale with #objects' if policy == 'per_object' else 'iterations fixed at ' + str(m.iters)})")
        print(df.drop(columns=["objects"]).to_string(index=False))
    counts.to_csv(out / "object_counts_projected.csv", index=False)


if __name__ == "__main__":
    main()
