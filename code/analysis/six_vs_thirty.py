"""Paired comparison: 6-object model vs 30-object model on the SAME test instances of the 6 study objects.

Paper: Section 4.7 and Table 5 (last row).

The 30-object run (all30_pm_sym_s0: pm_sym, 100k iterations, one seed) is evaluated on the 30-object caches; every
instance of the 6 study objects is also in the 6-object caches (matched by scene_id, im_id, inst_idx, obj_id; crops
are deterministic at test time). Compared against the 6-object pm_sym model of seed 0 (primary, same seed) and the
3-seed mean (secondary). Per-instance AR, image-level bootstrap CIs, image-level Wilcoxon, Holm over objects.

Question answered: are the 6-object results an optimistic estimate of per-object accuracy in a 30-object model
(shared capacity / class confusion), and is the sim-to-real gap the same?

Outputs: results/six_vs_thirty/{summary,per_object}.csv
Usage (from Final/code): python analysis/six_vs_thirty.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402
from posebench.metrics.bop_metrics import instance_ar  # noqa: E402
from posebench.stats import ClusterBootstrap, cluster_ids, holm, paired_compare  # noqa: E402

RUNS = FINAL_DIR / "results" / "runs"
SIX = {0: "baseline_pm_sym_s0", 1: "rq1_pm_sym_s1", 2: "rq1_pm_sym_s2"}
THIRTY = "all30_pm_sym_s0"
CACHES = {"real": ("", "data/cache/test_primesense", "data/cache_all30/test_primesense"),
          "sim": ("_sim", "data/cache/val_pbr", "data/cache_all30/val_pbr")}


def keys(meta) -> list[tuple]:
    """Unique instance key (scene, image, instance index, object) for matching rows across caches."""
    return list(zip(meta["scene_id"].tolist(), meta["im_id"].tolist(), meta["inst_idx"].tolist(),
                    meta["obj_id"].tolist()))


def aligned(domain: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Per-instance AR of the 30-object model and of the 6-object models (3 seeds), on the matched instances."""
    suffix, c6, c30 = CACHES[domain]
    m6, m30 = np.load(FINAL_DIR / c6 / "meta.npz"), np.load(FINAL_DIR / c30 / "meta.npz")
    pos30 = {k: i for i, k in enumerate(keys(m30))}
    k6 = keys(m6)
    hit = np.array([k in pos30 for k in k6])
    j30 = np.array([pos30[k] for k, h in zip(k6, hit) if h])
    i6 = np.flatnonzero(hit)
    d30 = pd.read_csv(RUNS / THIRTY / f"per_instance{suffix}.csv").set_index("index").loc[j30].reset_index()
    six = {s: pd.read_csv(RUNS / r / f"per_instance{suffix}.csv").set_index("index").loc[i6].reset_index()
           for s, r in SIX.items()}
    df = six[0][["obj_id", "sym_class"]].copy()
    df["s30"] = instance_ar(d30)
    for s, d in six.items():
        df[f"s6_s{s}"] = instance_ar(d)
    df["s6_mean"] = df[[f"s6_s{s}" for s in SIX]].mean(1)
    clusters = cluster_ids(np.stack([m6["scene_id"][i6], m6["im_id"][i6]], 1))
    return df, clusters, hit


def main() -> None:
    out = FINAL_DIR / "results" / "six_vs_thirty"
    out.mkdir(parents=True, exist_ok=True)
    summary, per_obj = [], []
    for dom in CACHES:
        df, cl, hit = aligned(dom)
        print(f"{dom}: matched {hit.sum()} / {hit.size} six-object instances")
        boot = ClusterBootstrap(cl, 2000, seed=0)
        for ref in ("s6_s0", "s6_mean"):
            r = paired_compare(df.s30.to_numpy(), df[ref].to_numpy(), cl, boot)
            summary.append({"domain": dom, "six_ref": ref, "n": len(df), "AR_30": df.s30.mean(),
                            "AR_6": df[ref].mean(), "diff_30_minus_6": r.mean_diff, "ci_low": r.ci_low,
                            "ci_high": r.ci_high, "p_wilcoxon": r.p_wilcoxon, "r_rb": r.r_rb})
        fam = []
        for o in sorted(df.obj_id.unique()):
            m = (df.obj_id == o).to_numpy()
            c = cluster_ids(cl[m])
            r = paired_compare(df.s30[m].to_numpy(), df.s6_s0[m].to_numpy(), c, ClusterBootstrap(c, 2000, seed=1))
            fam.append({"domain": dom, "obj_id": o, "sym_class": df.sym_class[m].iloc[0], "n": int(m.sum()),
                        "AR_30": df.s30[m].mean(), "AR_6_s0": df.s6_s0[m].mean(), "AR_6_mean": df.s6_mean[m].mean(),
                        "diff_30_minus_6_s0": r.mean_diff, "ci_low": r.ci_low, "ci_high": r.ci_high,
                        "p_wilcoxon": r.p_wilcoxon})
        for f, ph in zip(fam, holm(np.array([f["p_wilcoxon"] for f in fam]))):
            f["p_holm"] = ph
        per_obj += fam
    summary, per_obj = pd.DataFrame(summary), pd.DataFrame(per_obj)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.5g")
    per_obj.to_csv(out / "per_object.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print(per_obj.round(4).to_string(index=False))
    g = summary[summary.six_ref == "s6_s0"].set_index("domain")
    print(f"\nsim-real gap: 6-object {g.AR_6['sim'] - g.AR_6['real']:.3f}, 30-object {g.AR_30['sim'] - g.AR_30['real']:.3f}"
          " (on the 6 study objects)")


if __name__ == "__main__":
    main()
