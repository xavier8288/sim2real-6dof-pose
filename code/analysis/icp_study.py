"""Additional study: does iterative point-cloud matching (trimmed point-to-point ICP) improve predicted poses?

Paper: Section 4.6 and Fig. 8 (fig_icp_ar_vs_k.png); the translation-only follow-up is run with --tonly.

Agreed design (2026-11-15; notes/06_icp_refinement_plan.md): point-to-point ICP on the 128x128 crop depth, iterations
k in {0, 1, 2, 3, 5, 10, 20}; variants "crop" (test-time feasible: depth window + trimming) and "oracle" (scene
points restricted to the GT visible mask; upper bound). Initial poses from:
  clean        pm_sym source models, seeds 0-2                 (real + held-out synthetic)
  combined     combined-noise source models, seeds 0-2         (real + held-out synthetic)
  combined_ft  combined + l2sp fine-tuning K=50, seeds 0-2     (real + held-out synthetic)
  gdrnpp_pbr / gdrnpp_real  GDRNPP RGB-only, PBR-only / PBR+real (real only; single model set each)
Statistics as RQ1-RQ3: per-instance AR averaged over seeds, image-level bootstrap CIs, Wilcoxon on image-level mean
differences vs k=0 with Holm per (group, variant, domain) family, seed consistency. Failure detection: AUROC of the
ICP fitness vs the network confidence (correct := MSSD < 0.2d).

Usage (from Final/code): python analysis/icp_study.py [--prep]
Outputs: results/icp/raw/*.csv.gz (per instance x variant x k), results/icp/*.csv, results/figures/fig_icp_*.png
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR, resolve  # noqa: E402
from posebench.confidence import auroc, correct_label  # noqa: E402
from posebench.data.bop_dataset import BopDataset  # noqa: E402
from posebench.metrics import pose_errors  # noqa: E402
from posebench.metrics.bop_metrics import instance_ar  # noqa: E402
from posebench.objects import ObjectBank  # noqa: E402
from posebench.refine.icp import BatchedICPRefiner, ICPConfig, backproject  # noqa: E402
from posebench.stats import ClusterBootstrap, cluster_ids, holm, paired_compare  # noqa: E402
from posebench.viz import INK_2, SERIES, apply_style  # noqa: E402

RUNS = FINAL_DIR / "results" / "runs"
OUT = FINAL_DIR / "results" / "icp"
RAW = OUT / "raw"
GROUPS = {
    "clean": ["baseline_pm_sym_s0", "rq1_pm_sym_s1", "rq1_pm_sym_s2"],
    "combined": [f"rq3_combined_s{s}" for s in range(3)],
    "combined_ft": [f"rq2_combined_l2sp_k50_s{s}" for s in range(3)],
    "gdrnpp_pbr": ["gdrnpp_tlessPbrSO"],
    "gdrnpp_real": ["gdrnpp_tlessSO"],
}
GROUP_LABELS = {"clean": "Clean (ours)", "combined": "Combined noise (ours)", "combined_ft": "Combined + FT K50 (ours)",
                "gdrnpp_pbr": "GDRNPP, PBR only (RGB)", "gdrnpp_real": "GDRNPP, PBR+real (RGB)"}
GROUP_COLORS = dict(zip(GROUPS, SERIES[:5]))
DOMAINS = {"real": "data/cache/test_primesense", "sim": "data/cache/val_pbr"}
CFG = ICPConfig()
# initial rotation-error bins (deg) for the "where does ICP help?" breakdown
RE_BINS = [0, 5, 15, 30, 90, 181]


def is_gdrnpp(run: str) -> bool:
    return run.startswith("gdrnpp")


class Prep:
    """Initial poses (network) -> ICP for each variant -> errors at each reported iteration."""

    def __init__(self):
        self.dev = torch.device("cuda")
        self.cfg = yaml.safe_load(open(RUNS / "baseline_pm_sym_s0" / "config.yaml"))
        ds = BopDataset(resolve(self.cfg["data"]["root"]))
        self.objs = self.cfg["objects"]
        self.full = ObjectBank.build(ds, self.objs, 0, self.cfg["eval"]["metric_sym_steps"]).to(self.dev)
        self.sampled = ObjectBank.build(ds, self.objs, self.cfg["eval"]["metric_points"], 1).to(self.dev)
        rng = np.random.default_rng(0)
        self.model_pts = {}
        for o in self.objs:
            p = ds.object_model(o).points
            self.model_pts[o] = p[rng.choice(len(p), min(CFG.max_model, len(p)), replace=False)]
        self.refiner = BatchedICPRefiner(CFG, self.dev)
        self.refiner_t = BatchedICPRefiner(replace(CFG, translation_only=True), self.dev)

    def poses(self, run: str, dom: str) -> dict:
        """Initial camera-frame poses: from GDRNPP's saved poses.npz, or by re-running our network."""
        if is_gdrnpp(run):
            z = np.load(RUNS / run / "poses.npz")
            return {"index": z["index"], "R": z["R"], "t": z["t"]}
        from posebench.evaluate import Evaluator
        from posebench.models import RGBDPoseNet
        cfg = yaml.safe_load(open(RUNS / run / "config.yaml"))
        model = RGBDPoseNet(len(cfg["objects"]), pretrained=False, hidden=cfg["model"]["hidden"],
                            dropout=cfg["model"]["dropout"]).to(self.dev)
        model.load_state_dict(torch.load(RUNS / run / "checkpoints" / "last.pt", map_location=self.dev)["model"])
        ev = Evaluator(cfg, self.dev)
        ev.run(model, DOMAINS[dom])
        return ev.last_poses

    def run(self, run: str, dom: str, tonly: bool = False) -> None:
        """tonly: translation-only ICP (rotation kept from the network); written to *_tonly.csv.gz."""
        dst = RAW / f"{run}_{dom}{'_tonly' if tonly else ''}.csv.gz"
        if dst.is_file():
            return
        cache = resolve(DOMAINS[dom])
        meta = dict(np.load(cache / "meta.npz"))
        depth = np.load(cache / "depth.npy", mmap_mode="r")
        mask = np.load(cache / "mask.npy", mmap_mode="r")
        unit = 0.1  # mm per depth unit in the cache
        p = self.poses(run, dom)
        order = np.argsort(p["index"])
        idx, R0, t0 = p["index"][order], p["R"][order], p["t"][order]
        assert (idx == np.arange(len(meta["obj_id"]))).all(), "poses must cover the cache in order"
        res = {(v, k): {"R": [], "t": [], "fitness": [], "rmse": [], "n_pairs": [], "n_scene": []}
               for v in CFG.variants for k in CFG.report_iters}
        secs = {v: 0.0 for v in CFG.variants}
        dev, B = self.dev, 16
        # process instances in batches of 16: build scene clouds (both variants) and model clouds, pad, refine
        for b0 in range(0, len(idx), B):
            ii = np.arange(b0, min(b0 + B, len(idx)))
            scenes = {v: [] for v in CFG.variants}
            models, diams = [], []
            for i in ii:
                o = int(meta["obj_id"][i])
                diams.append(float(self.full.diameters[self.full.index[o]]))
                models.append(self.model_pts[o])
                d = np.asarray(depth[i], np.float64) * unit
                scene_all, pix = backproject(d, meta["box"][i], meta["K"][i], CFG.out_size)
                rng = np.random.default_rng(int(i))  # per-instance subsampling, identical across variants' logic
                for v in CFG.variants:
                    # "crop": all valid crop depth (test-time feasible); "oracle": only pixels in the GT visible mask
                    sc = scene_all if v == "crop" else scene_all[np.asarray(mask[i]).reshape(-1)[pix] > 0]
                    if len(sc) > CFG.max_scene:
                        sc = sc[rng.choice(len(sc), CFG.max_scene, replace=False)]
                    scenes[v].append(sc)
            T = lambda x: torch.as_tensor(np.stack(x), dtype=torch.float32, device=dev)  # noqa: E731

            def padded(arrs):
                """Stack variable-size point sets into (b, n_max, 3) plus a validity mask."""
                n = max(1, max(len(a) for a in arrs))
                X = np.zeros((len(arrs), n, 3))
                V = np.zeros((len(arrs), n), bool)
                for j, a in enumerate(arrs):
                    X[j, :len(a)], V[j, :len(a)] = a, True
                return T(list(X)), torch.as_tensor(V, device=dev)

            M, Mval = padded(models)
            for v in CFG.variants:
                S, Sval = padded(scenes[v])
                torch.cuda.synchronize()
                t_start = time.perf_counter()
                out = (self.refiner_t if tonly else self.refiner).refine(T(R0[ii]), T(t0[ii]), S, Sval, M, Mval, T(meta["K"][ii]),
                                          T(meta["box"][ii]), torch.as_tensor(diams, dtype=torch.float32, device=dev))
                torch.cuda.synchronize()
                secs[v] += time.perf_counter() - t_start
                for k, r in out.items():
                    for key in res[(v, k)]:
                        res[(v, k)][key].extend(list(r[key]))
            if (b0 // B + 1) % 40 == 0:
                print(f"  {run} {dom}: {ii[-1] + 1}/{len(idx)}", flush=True)
        # score every reported iteration with the same BOP metric code as all other results
        frames = []
        g = lambda k: torch.as_tensor(meta[k]).float().to(self.dev)  # noqa: E731
        oi = torch.as_tensor([self.full.index[int(o)] for o in meta["obj_id"]], device=self.dev)
        for (v, k), r in res.items():
            Re = torch.as_tensor(np.stack(r["R"]), dtype=torch.float32, device=self.dev)
            te = torch.as_tensor(np.stack(r["t"]), dtype=torch.float32, device=self.dev)
            err = pose_errors(Re, te, g("R"), g("t"), g("K"), oi, self.full, self.sampled)
            frames.append(pd.DataFrame({"index": idx, "variant": v, "k": k,
                                        **{e: x.float().cpu().numpy() for e, x in err.items()},
                                        **{c: np.asarray(r[c]) for c in ("fitness", "rmse", "n_pairs", "n_scene")},
                                        "ms_per_instance_20it_batched16": 1000 * secs[v] / len(idx)}))
        RAW.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_csv(dst, index=False, float_format="%.5g")
        print(f"done {run} {dom}: {', '.join(f'{v} {1000 * s / len(idx):.1f} ms/inst' for v, s in secs.items())}",
              flush=True)


class ICPAnalysis:
    """Statistics over the raw ICP results: AR vs k, tests vs k = 0, gap, gains by initial error, failure detection."""

    def __init__(self, n_boot: int = 2000):
        self.n_boot = n_boot
        self.meta = {d: np.load(FINAL_DIR / c / "meta.npz") for d, c in DOMAINS.items()}
        self.clusters = {d: cluster_ids(np.stack([m["scene_id"], m["im_id"]], 1)) for d, m in self.meta.items()}
        self.base = {d: pd.read_csv(RUNS / "baseline_pm_sym_s0" / f"per_instance{'' if d == 'real' else '_sim'}.csv")
                     for d in DOMAINS}
        self.data = {}  # (group, dom) -> DataFrame (run, index, variant, k, errors..., s)
        for g, runs in GROUPS.items():
            for dom in DOMAINS:
                files = [RAW / f"{r}_{dom}.csv.gz" for r in runs]
                if not all(f.is_file() for f in files):
                    continue
                parts = []
                for r, f in zip(runs, files):
                    df = pd.read_csv(f)
                    b = self.base[dom].set_index("index")
                    df["diameter"] = b.diameter.loc[df["index"]].to_numpy()
                    df["img_w"] = b.img_w.loc[df["index"]].to_numpy()
                    df["s"] = instance_ar(df)
                    df["run"] = r
                    parts.append(df)
                self.data[(g, dom)] = pd.concat(parts, ignore_index=True)

    def mat(self, g: str, dom: str, v: str, k: int, col: str = "s") -> np.ndarray:
        """(n_runs, n_instances) matrix of one column for group g, variant v, iteration k."""
        df = self.data[(g, dom)]
        d = df[(df.variant == v) & (df.k == k)]
        return np.stack([d[d.run == r].sort_values("index")[col].to_numpy(np.float64) for r in GROUPS[g]])

    def summary(self) -> pd.DataFrame:
        """AR (seed mean, bootstrap CI) and median errors per group, domain, variant and iteration k."""
        rows = []
        for (g, dom), df in self.data.items():
            boot = ClusterBootstrap(self.clusters[dom], self.n_boot, seed=0)
            for v, k in itertools.product(CFG.variants, CFG.report_iters):
                S = self.mat(g, dom, v, k)
                lo, hi = boot.ci(S.mean(0))
                d = df[(df.variant == v) & (df.k == k)]
                mssd_ar = np.mean([(d.mssd < tau * d.diameter).mean() for tau in np.arange(0.05, 0.51, 0.05)])
                rows.append({"group": g, "domain": dom, "variant": v, "k": k, "n_seeds": S.shape[0],
                             "AR": S.mean(), "AR_ci_low": lo, "AR_ci_high": hi, "AR_MSSD": mssd_ar,
                             "re_median": d.groupby("run").re.median().mean(),
                             "te_median": d.groupby("run").te.median().mean(),
                             "ms_per_instance_20it_batched16": d.ms_per_instance_20it_batched16.mean()})
        return pd.DataFrame(rows)

    def tests(self) -> pd.DataFrame:
        """Every k > 0 vs k = 0 (paired); Holm within each (group, domain, variant) family."""
        rows = []
        for (g, dom) in self.data:
            boot = ClusterBootstrap(self.clusters[dom], self.n_boot, seed=2)
            for v in CFG.variants:
                fam = []
                S0 = self.mat(g, dom, v, 0)
                for k in CFG.report_iters[1:]:
                    Sk = self.mat(g, dom, v, k)
                    r = paired_compare(Sk.mean(0), S0.mean(0), self.clusters[dom], boot)
                    fam.append({"group": g, "domain": dom, "variant": v, "k": k, "dAR_vs_k0": r.mean_diff,
                                "ci_low": r.ci_low, "ci_high": r.ci_high, "p_wilcoxon": r.p_wilcoxon,
                                "r_rb": r.r_rb, "seeds_better": int((Sk.mean(1) > S0.mean(1)).sum()),
                                "n_seeds": S0.shape[0],
                                "frac_improved": float((Sk.mean(0) > S0.mean(0) + 1e-9).mean()),
                                "frac_worsened": float((Sk.mean(0) < S0.mean(0) - 1e-9).mean())})
                for f, ph in zip(fam, holm(np.array([f["p_wilcoxon"] for f in fam]))):
                    f["p_holm"] = ph
                rows += fam
        return pd.DataFrame(rows)

    def gap(self) -> pd.DataFrame:
        rows = []
        boots = {d: ClusterBootstrap(self.clusters[d], self.n_boot, seed=1) for d in DOMAINS}
        for g in GROUPS:
            if (g, "real") not in self.data or (g, "sim") not in self.data:
                continue
            for v, k in itertools.product(CFG.variants, (0, max(CFG.report_iters))):
                reps = {d: boots[d].replicates(self.mat(g, d, v, k).mean(0)) for d in DOMAINS}
                gap = self.mat(g, "sim", v, k).mean() - self.mat(g, "real", v, k).mean()
                gr = reps["sim"] - reps["real"]
                rows.append({"group": g, "variant": v, "k": k, "AR_sim": self.mat(g, "sim", v, k).mean(),
                             "AR_real": self.mat(g, "real", v, k).mean(), "gap": gap,
                             "ci_low": np.quantile(gr, 0.025), "ci_high": np.quantile(gr, 0.975)})
        return pd.DataFrame(rows)

    def by_initial_error(self) -> pd.DataFrame:
        """AR change from k = 0 to k = 20, grouped by the network's initial rotation error (ICP basin of convergence)."""
        rows, kmax = [], max(CFG.report_iters)
        for (g, dom), df in self.data.items():
            for v in CFG.variants:
                a = df[(df.variant == v) & (df.k == 0)].set_index(["run", "index"])
                b = df[(df.variant == v) & (df.k == kmax)].set_index(["run", "index"]).loc[a.index]
                bins = pd.cut(a.re, RE_BINS, right=False)
                for bi, m in a.groupby(bins, observed=True).groups.items():
                    rows.append({"group": g, "domain": dom, "variant": v, "re0_bin": str(bi), "n": len(m),
                                 "AR_k0": a.loc[m].s.mean(), f"AR_k{kmax}": b.loc[m].s.mean(),
                                 "dAR": b.loc[m].s.mean() - a.loc[m].s.mean(),
                                 "median_re_k0": a.loc[m].re.median(), f"median_re_k{kmax}": b.loc[m].re.median(),
                                 "median_te_k0": a.loc[m].te.median(), f"median_te_k{kmax}": b.loc[m].te.median()})
        return pd.DataFrame(rows)

    def failure_detection(self) -> pd.DataFrame:
        """AUROC for detecting correct poses (MSSD < 0.2d) on real data: network confidence vs ICP fitness."""
        rows, kmax = [], max(CFG.report_iters)
        for g in GROUPS:
            if (g, "real") not in self.data:
                continue
            df = self.data[(g, "real")]
            for r in GROUPS[g]:
                conf = pd.read_csv(RUNS / r / "per_instance.csv").sort_values("index").confidence.to_numpy()
                for v, k in itertools.product(CFG.variants, (0, kmax)):
                    d = df[(df.run == r) & (df.variant == v) & (df.k == k)].sort_values("index")
                    y = correct_label(d.mssd.to_numpy(), d.diameter.to_numpy(), 0.2)
                    rows.append({"group": g, "run": r, "variant": v, "k": k, "base_rate": y.mean(),
                                 "AUROC_network_conf": auroc(conf, y), "AUROC_icp_fitness": auroc(d.fitness.to_numpy(), y),
                                 "AUROC_icp_neg_rmse": auroc(-np.nan_to_num(d.rmse.to_numpy(), nan=1e6), y)})
        return pd.DataFrame(rows)

    def failure_detection_tests(self, n_boot: int = 1000) -> pd.DataFrame:
        """H4 test (real, crop, tau = 0.2d): AUROC(score) - AUROC(network confidence), averaged over seeds, with a
        paired image-level bootstrap (same draws for all scores and seeds). Scores: ICP fitness and a rank-average of
        fitness and network confidence. Holm correction over the whole family."""
        from scipy.stats import rankdata
        rows, kmax = [], max(CFG.report_iters)
        for g in GROUPS:
            if (g, "real") not in self.data:
                continue
            df = self.data[(g, "real")]
            for k in (0, kmax):
                per_seed = []
                for r in GROUPS[g]:
                    conf = pd.read_csv(RUNS / r / "per_instance.csv").sort_values("index")
                    d = df[(df.run == r) & (df.variant == "crop") & (df.k == k)].sort_values("index")
                    assert np.array_equal(conf["index"].to_numpy(), d["index"].to_numpy())
                    c, f = conf.confidence.to_numpy(), d.fitness.to_numpy()
                    # rank-average: combines two scores on different scales without fitting any weights
                    combo = (rankdata(c) + rankdata(f)) / (2 * len(c))
                    per_seed.append((correct_label(d.mssd.to_numpy(), d.diameter.to_numpy(), 0.2), c, f, combo))
                idx = df[(df.run == GROUPS[g][0]) & (df.variant == "crop") & (df.k == k)].sort_values("index")["index"]
                boot = ClusterBootstrap(cluster_ids(self.clusters["real"][idx.to_numpy()]), n_boot=n_boot, seed=0)

                def deltas(sel=None):
                    out = np.zeros(2)
                    for y, c, f, combo in per_seed:
                        if sel is not None:
                            y, c, f, combo = y[sel], c[sel], f[sel], combo[sel]
                        a0 = auroc(c, y)
                        out += np.array([auroc(f, y) - a0, auroc(combo, y) - a0])
                    return out / len(per_seed)

                point = deltas()
                reps = np.stack([deltas(ii) for ii in boot.index_replicates()])
                for j, name in enumerate(["icp_fitness", "rank_avg_conf_fitness"]):
                    rr = reps[:, j]
                    # + 1/n_boot keeps the p-value away from 0 (the bootstrap cannot resolve smaller values)
                    p = min(1.0, 2 * min((rr <= 0).mean(), (rr >= 0).mean()) + 1 / n_boot)
                    seeds_better = sum(int(auroc((f if j == 0 else combo), y) > auroc(c, y)) for y, c, f, combo in per_seed)
                    rows.append({"group": g, "k": k, "score": name,
                                 "AUROC_conf": float(np.mean([auroc(c, y) for y, c, _, _ in per_seed])),
                                 "dAUROC_vs_conf": point[j], "ci_low": np.quantile(rr, 0.025),
                                 "ci_high": np.quantile(rr, 0.975), "p_boot": p, "seeds_better": seeds_better,
                                 "n_seeds": len(per_seed)})
        out = pd.DataFrame(rows)
        out["p_holm"] = holm(out.p_boot.to_numpy())
        return out

    def fig_ar_vs_k(self, summ: pd.DataFrame) -> None:
        doms = [d for d in DOMAINS if (summ.domain == d).any()]
        fig, axes = plt.subplots(1, len(doms), figsize=(5.2 * len(doms), 4.0), sharey=True, squeeze=False)
        xs = {k: i for i, k in enumerate(CFG.report_iters)}
        for ax, dom in zip(axes[0], doms):
            for g in GROUPS:
                for v, ls in (("crop", "-"), ("oracle", "--")):
                    d = summ[(summ.group == g) & (summ.domain == dom) & (summ.variant == v)].sort_values("k")
                    if d.empty:
                        continue
                    ax.plot([xs[k] for k in d.k], d.AR, ls, marker="o", ms=4, lw=1.6, color=GROUP_COLORS[g],
                            label=f"{GROUP_LABELS[g]}" if v == "crop" else None)
            ax.set_xticks(range(len(CFG.report_iters)), [str(k) for k in CFG.report_iters])
            ax.set_xlabel("ICP iterations (0 = network only)")
            ax.set_title({"real": "Real test (Primesense)", "sim": "Held-out synthetic (PBR)"}[dom], loc="left")
        axes[0, 0].set_ylabel("Average recall (AR)")
        h, l = axes[0, 0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], color=INK_2, ls="--"))
        l.append("dashed: oracle GT-mask scene points")
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
        fig.suptitle("Iterative point-to-point ICP: AR vs iterations (seed mean; solid = crop depth, dashed = oracle)", x=0.01, ha="left",
                     fontweight="bold")
        fig.savefig(FINAL_DIR / "results" / "figures" / "fig_icp_ar_vs_k.png")
        plt.close(fig)

    def run(self) -> None:
        apply_style()
        OUT.mkdir(parents=True, exist_ok=True)
        summ, tests, gap, bins, fd = self.summary(), self.tests(), self.gap(), self.by_initial_error(), \
            self.failure_detection()
        fdt = self.failure_detection_tests()
        for n, df in [("failure_detection_tests", fdt), ("summary", summ), ("tests_vs_k0", tests), ("gap", gap), ("by_initial_error", bins),
                      ("failure_detection", fd)]:
            df.to_csv(OUT / f"{n}.csv", index=False, float_format="%.5g")
        self.fig_ar_vs_k(summ)
        pd.set_option("display.width", 220)
        print(summ.pivot_table(index=["domain", "group", "variant"], columns="k", values="AR").round(3).to_string())
        print("\nmedian rot / trans error (k=0 -> 20)\n", summ[summ.k.isin([0, 20])].pivot_table(
            index=["domain", "group", "variant"], columns="k", values=["re_median", "te_median"]).round(1).to_string())
        print("\nTests vs k=0\n", tests.round(4).to_string(index=False))
        print("\nGap\n", gap.round(3).to_string(index=False))
        print("\nBy initial rotation error (crop variant)\n", bins[bins.variant == "crop"].round(3).to_string(index=False))
        print("\nFailure detection (real, tau=0.2d), mean over seeds\n",
              fd.groupby(["group", "variant", "k"])[["base_rate", "AUROC_network_conf", "AUROC_icp_fitness",
                                                     "AUROC_icp_neg_rmse"]].mean().round(3).to_string())
        print("\nFailure-detection tests (real, crop, tau=0.2d): dAUROC vs network confidence, paired image bootstrap\n",
              fdt.round(4).to_string(index=False))
        print("\nms per instance (20 iterations)\n", summ.groupby(["group", "variant"]).ms_per_instance_20it_batched16.mean()
              .round(1).to_string())


TONLY_GROUPS = ("gdrnpp_pbr", "gdrnpp_real")


def tonly_analysis(an: "ICPAnalysis") -> pd.DataFrame:
    """Translation-only vs full ICP vs network-only (real, per group). Paired tests on per-instance AR with the same
    image-level bootstrap/Wilcoxon protocol; Holm over the family (2 comparisons x 2 variants x groups)."""
    rows, dom = [], "real"
    boot = ClusterBootstrap(an.clusters[dom], an.n_boot, seed=3)
    b = an.base[dom].set_index("index")
    kmax = max(CFG.report_iters)
    for g in TONLY_GROUPS:
        for r in GROUPS[g]:
            f = RAW / f"{r}_{dom}_tonly.csv.gz"
            if not f.is_file() or (g, dom) not in an.data:
                continue
            t = pd.read_csv(f)
            t["diameter"], t["img_w"] = b.diameter.loc[t["index"]].to_numpy(), b.img_w.loc[t["index"]].to_numpy()
            t["s"] = instance_ar(t)
            full = an.data[(g, dom)]
            full = full[full.run == r]
            for v in CFG.variants:
                get = lambda d, k: d[(d.variant == v) & (d.k == k)].sort_values("index")  # noqa: E731
                s0, sf, st = get(full, 0), get(full, kmax), get(t, kmax)
                for k in CFG.report_iters:
                    d = get(t, k)
                    rows.append({"group": g, "variant": v, "k": k, "method": "translation_only", "AR": d.s.mean(),
                                 "AR_MSSD": None, "re_median": d.re.median(), "te_median": d.te.median()})
                for name, a_, b_ in [("tonly_k20_vs_k0", st, s0), ("tonly_k20_vs_full_k20", st, sf)]:
                    pr = paired_compare(a_.s.to_numpy(), b_.s.to_numpy(), an.clusters[dom], boot)
                    rows.append({"group": g, "variant": v, "k": kmax, "method": name, "AR": pr.mean_diff,
                                 "ci_low": pr.ci_low, "ci_high": pr.ci_high, "p_wilcoxon": pr.p_wilcoxon, "r_rb": pr.r_rb})
    out = pd.DataFrame(rows)
    if "p_wilcoxon" in out:
        m = out.p_wilcoxon.notna()
        out.loc[m, "p_holm"] = holm(out.loc[m, "p_wilcoxon"].to_numpy())
    return out


def main() -> None:
    """--prep: GPU inference + ICP into results/icp/raw; then the statistics. --tonly: translation-only follow-up."""
    p = argparse.ArgumentParser()
    p.add_argument("--prep", action="store_true", help="run network inference + ICP (GPU) for missing raw files")
    p.add_argument("--only", nargs="*", default=None, help="restrict prep to these groups")
    p.add_argument("--tonly", action="store_true", help="translation-only ICP for TONLY_GROUPS (real) + its analysis")
    a = p.parse_args()
    if a.tonly:
        prep = Prep()
        for g in TONLY_GROUPS:
            for r in GROUPS[g]:
                prep.run(r, "real", tonly=True)
        an = ICPAnalysis()
        res = tonly_analysis(an)
        res.to_csv(OUT / "translation_only.csv", index=False, float_format="%.5g")
        pd.set_option("display.width", 220)
        print(res.round(4).to_string(index=False))
        return
    if a.prep:
        prep = Prep()
        for g, runs in GROUPS.items():
            if a.only and g not in a.only:
                continue
            for r in runs:
                if is_gdrnpp(r) and not (RUNS / r / "poses.npz").is_file():
                    print("skip (no poses yet):", r, flush=True)
                    continue
                for dom in (["real"] if is_gdrnpp(r) else list(DOMAINS)):
                    prep.run(r, dom)
    ICPAnalysis().run()


if __name__ == "__main__":
    main()
