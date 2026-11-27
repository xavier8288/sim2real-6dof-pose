"""RQ3 analysis: does depth-artifact injection during synthetic training improve real-domain accuracy, and is the
network's confidence a reliable failure detector after the domain shift?

Naming: this is RQ2 in the paper (Section 4.3, Table 4, Fig. 4 = fig_rq3_reliability.png); code and result folders
keep the original name "rq3".

Variants (all pm_sym, seeds 0-2): clean (= RQ1 pm_sym runs), lowres, gaussian, holes, flying, combined.

A. Accuracy (same protocol as RQ1, see posebench/stats.py): per-instance AR averaged over seeds, 95% image-level
   cluster-bootstrap CIs, image-level Wilcoxon signed-rank tests with Holm correction. Comparisons: each noise variant
   vs clean, and combined vs lowres (does anything beyond resolution degradation help?).
B. Confidence (see posebench/confidence.py): correct := MSSD < tau * diameter, tau = 0.2 (primary) and 0.1
   (sensitivity). AUROC, AUPRC, selective precision vs coverage, and calibration (ECE, Brier) after isotonic
   calibration fitted on held-out synthetic data only. Real-domain metrics get image-level bootstrap CIs; differences
   vs clean get paired bootstrap CIs and two-sided bootstrap p-values with Holm correction per metric.

Outputs: results/rq3/*.csv, results/rq3/analysis_stdout.txt (if redirected), results/figures/fig_rq3_*.png
Usage (from Final/code): python analysis/rq3_analysis.py [--boot 2000] [--conf-boot 1000]
"""
from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402
from posebench.confidence import (COVERAGE_GRID, IsotonicCalibrator, auprc, auroc, correct_label,  # noqa: E402
                                  crossfit_probs, ece, reliability_bins, selective_precision)
from posebench.metrics.bop_metrics import instance_ar  # noqa: E402
from posebench.stats import ClusterBootstrap, cluster_ids, holm, paired_compare  # noqa: E402
from posebench.viz import INK_2, SERIES, SPLIT_COLORS, apply_style  # noqa: E402

VARIANTS = ["clean", "lowres", "gaussian", "holes", "flying", "combined"]
VARIANT_LABELS = {"clean": "Clean", "lowres": "Low-res", "gaussian": "Gaussian", "holes": "Holes",
                  "flying": "Flying pixels", "combined": "Combined"}
VARIANT_COLORS = dict(zip(VARIANTS, SERIES[:6]))  # fixed entity -> colour in every RQ3 figure
COMPARISONS = [(v, "clean") for v in VARIANTS[1:]] + [("combined", "lowres")]
SEEDS = [0, 1, 2]
TAUS = [0.2, 0.1]
PRIMARY_TAU = 0.2
SYM_ORDER = ["continuous", "discrete", "none"]
DOMAINS = {"real": ("", "data/cache/test_primesense"), "sim": ("_sim", "data/cache/val_pbr")}
DOMAIN_LABELS = {"real": "Real test (Primesense)", "sim": "Held-out synthetic (PBR)"}
DOMAIN_COLORS = {"real": SPLIT_COLORS["test_primesense"], "sim": SPLIT_COLORS["train_pbr"]}


def run_name(variant: str, seed: int) -> str:
    """Run directory; the "clean" variant reuses the pm_sym runs of the loss study."""
    if variant == "clean":
        return "baseline_pm_sym_s0" if seed == 0 else f"rq1_pm_sym_s{seed}"
    return f"rq3_{variant}_s{seed}"


def _bin_label(b: str) -> str:
    """"[0.1, 0.3)" -> "0.1–0.3" for axis labels."""
    lo, hi = (float(v) for v in b.strip("[)").split(","))
    return f"{lo:.1f}–{min(hi, 1.0):.1f}"


def _boot_p(diff_reps: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0."""
    # twice the smaller tail mass of the bootstrap distribution on either side of 0. With 1,000 replicates the
    # smallest attainable value is about 0.002, the "p < 0.002" reported in the paper.
    d = diff_reps[np.isfinite(diff_reps)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if d.size else float("nan")


class RunSet:
    """Per-instance results of every (variant, seed) run in one domain, aligned on the same instances."""

    def __init__(self, domain: str, seeds: list[int]):
        suffix, cache = DOMAINS[domain]
        self.domain, self.seeds = domain, seeds
        meta = np.load(FINAL_DIR / cache / "meta.npz")
        self.clusters = cluster_ids(np.stack([meta["scene_id"], meta["im_id"]], 1))
        self.runs: dict[tuple[str, int], pd.DataFrame] = {}
        for v, s in itertools.product(VARIANTS, seeds):
            df = pd.read_csv(FINAL_DIR / "results" / "runs" / run_name(v, s) / f"per_instance{suffix}.csv")
            df["s"] = instance_ar(df)
            self.runs[(v, s)] = df
        self.ref = self.runs[("clean", seeds[0])]
        assert len(self.ref) == len(self.clusters), "per-instance rows do not match the cache metadata"
        for df in self.runs.values():
            assert (df["index"].to_numpy() == self.ref["index"].to_numpy()).all(), "runs are not instance-aligned"
        self.visib_order = sorted(self.ref.visib_bin.unique(), key=lambda b: float(b.strip("[").split(",")[0]))

    def mat(self, v: str, col: str = "s") -> np.ndarray:
        """(n_seeds, n_instances) matrix of one per-instance column for variant v."""
        return np.stack([self.runs[(v, s)][col].to_numpy(np.float64) for s in self.seeds])

    def y(self, v: str, seed: int, tau: float) -> np.ndarray:
        """Correctness labels (MSSD < tau * diameter)."""
        df = self.runs[(v, seed)]
        return correct_label(df.mssd.to_numpy(), df.diameter.to_numpy(), tau)

    def conf(self, v: str, seed: int) -> np.ndarray:
        return self.runs[(v, seed)].confidence.to_numpy(np.float64)

    def mask(self, group: str | None, value) -> np.ndarray:
        return np.ones(len(self.ref), bool) if group is None else (self.ref[group] == value).to_numpy()


def available_seeds() -> list[int]:
    """Seeds for which every variant has both real and synthetic results (allows running mid-experiment)."""
    ok = []
    for s in SEEDS:
        files = [FINAL_DIR / "results" / "runs" / run_name(v, s) / f"per_instance{suf}.csv"
                 for v in VARIANTS for suf, _ in DOMAINS.values()]
        if all(f.is_file() for f in files):
            ok.append(s)
        else:
            warnings.warn(f"seed {s} incomplete; excluded from the RQ3 analysis")
    if not ok:
        raise SystemExit("no seed has all RQ3 variants")
    return ok


class RQ3Analysis:
    """A. accuracy per noise variant (as in RQ1); B. confidence ranking and calibration on real data."""

    def __init__(self, n_boot: int, n_conf_boot: int):
        self.n_boot, self.n_conf_boot = n_boot, n_conf_boot
        self.seeds = available_seeds()
        self.data = {d: RunSet(d, self.seeds) for d in DOMAINS}
        self.out = FINAL_DIR / "results" / "rq3"
        self.fig = FINAL_DIR / "results" / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.fig.mkdir(parents=True, exist_ok=True)

    # ================================================================ A. accuracy
    def summarize(self, group: str | None) -> pd.DataFrame:
        rows = []
        for dom, data in self.data.items():
            values = [None] if group is None else (SYM_ORDER if group == "sym_class" else data.visib_order)
            for val in values:
                m = data.mask(group, val)
                boot = ClusterBootstrap(cluster_ids(data.clusters[m]), self.n_boot, seed=0)
                for v in VARIANTS:
                    S = data.mat(v)[:, m]
                    seed_ar = S.mean(1)
                    lo, hi = boot.ci(S.mean(0))
                    row = {"domain": dom, "variant": v, "n": int(m.sum()), "AR": seed_ar.mean(),
                           "AR_seed_sd": seed_ar.std(ddof=1) if len(seed_ar) > 1 else np.nan,
                           "AR_ci_low": lo, "AR_ci_high": hi,
                           **{f"AR_s{s}": a for s, a in zip(self.seeds, seed_ar)}}
                    if group is None:
                        row["re_median_deg"] = float(np.median(data.mat(v, "re")[:, m], axis=1).mean())
                        row["te_median_mm"] = float(np.median(data.mat(v, "te")[:, m], axis=1).mean())
                    else:
                        row = {group: val, **row}
                    rows.append(row)
        return pd.DataFrame(rows)

    def gap(self) -> pd.DataFrame:
        boots = {d: ClusterBootstrap(self.data[d].clusters, self.n_boot, seed=1) for d in DOMAINS}
        rows = []
        for v in VARIANTS:
            reps = {d: boots[d].replicates(self.data[d].mat(v).mean(0)) for d in DOMAINS}
            sim, real = self.data["sim"].mat(v).mean(), self.data["real"].mat(v).mean()
            g = reps["sim"] - reps["real"]
            rows.append({"variant": v, "AR_sim": sim, "AR_real": real, "gap_sim_minus_real": sim - real,
                         "ci_low": np.quantile(g, 0.025), "ci_high": np.quantile(g, 0.975),
                         "relative_drop": (sim - real) / sim})
        return pd.DataFrame(rows)

    def pairwise(self) -> pd.DataFrame:
        rows = []
        for dom, data in self.data.items():
            for group, values in [(None, [None]), ("sym_class", SYM_ORDER)]:
                fam = []
                for val in values:
                    m = data.mask(group, val)
                    cl = cluster_ids(data.clusters[m])
                    boot = ClusterBootstrap(cl, self.n_boot, seed=2)
                    for a, b in COMPARISONS:
                        Sa, Sb = data.mat(a)[:, m], data.mat(b)[:, m]
                        r = paired_compare(Sa.mean(0), Sb.mean(0), cl, boot)
                        fam.append({"domain": dom, "grouping": group or "overall", "subgroup": val or "all",
                                    "A": a, "B": b, "mean_diff_A_minus_B": r.mean_diff, "ci_low": r.ci_low,
                                    "ci_high": r.ci_high, "p_wilcoxon": r.p_wilcoxon,
                                    "r_rank_biserial": r.r_rb, "n_images": r.n_clusters,
                                    "seeds_A_better": int((Sa.mean(1) > Sb.mean(1)).sum()),
                                    "n_seeds": len(self.seeds)})
                for f, pa in zip(fam, holm(np.array([f["p_wilcoxon"] for f in fam]))):
                    f["p_holm"] = pa
                rows += fam
        return pd.DataFrame(rows)

    # ================================================================ B. confidence
    def _calibrated(self, v: str, seed: int, tau: float) -> dict[str, np.ndarray]:
        """P(correct) per instance: real = isotonic map fitted on all synthetic predictions, applied unchanged;
        sim = 2-fold cross-fitted map, so in-domain ECE is not measured on the map's own fitting data."""
        sim, real = self.data["sim"], self.data["real"]
        cs, ys = sim.conf(v, seed), sim.y(v, seed, tau)
        cal = IsotonicCalibrator().fit(cs, ys)
        return {"real": cal.predict(real.conf(v, seed)), "sim": crossfit_probs(cs, ys, sim.clusters, seed=seed)}

    def confidence(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Per-seed confidence metrics, bootstrap summaries, differences vs clean, selective-precision curves
        and reliability bins (seeds pooled), for both correctness thresholds."""
        per_seed, curves, rel = [], [], []
        probs: dict[tuple, np.ndarray] = {}
        for tau, v, seed in itertools.product(TAUS, VARIANTS, self.seeds):
            p = self._calibrated(v, seed, tau)
            for dom, data in self.data.items():
                c, y = data.conf(v, seed), data.y(v, seed, tau)
                probs[(tau, v, seed, dom)] = p[dom]
                sp = selective_precision(c, y)
                per_seed.append({"tau": tau, "variant": v, "seed": seed, "domain": dom, "base_rate": y.mean(),
                                 "AUROC": auroc(c, y), "AUPRC": auprc(c, y), "AUPC": sp.mean(),
                                 "prec_at_25cov": sp[np.isclose(COVERAGE_GRID, 0.25)][0],
                                 "ECE": ece(p[dom], y), "Brier": float(np.mean((p[dom] - y) ** 2)),
                                 "mean_pred": float(p[dom].mean()),
                                 "overconfidence": float(p[dom].mean() - y.mean())})
                curves += [{"tau": tau, "variant": v, "seed": seed, "domain": dom, "coverage": cv, "precision": pr}
                           for cv, pr in zip(COVERAGE_GRID, sp)]
        for tau, v, dom in itertools.product(TAUS, VARIANTS, DOMAINS):
            pp = np.concatenate([probs[(tau, v, s, dom)] for s in self.seeds])
            yy = np.concatenate([self.data[dom].y(v, s, tau) for s in self.seeds])
            rel += [{"tau": tau, "variant": v, "domain": dom, **b} for b in reliability_bins(pp, yy)]
        per_seed = pd.DataFrame(per_seed)
        summ, diffs = self._confidence_bootstrap(per_seed, probs)
        return per_seed, summ, diffs, pd.DataFrame(curves), pd.DataFrame(rel)

    def _confidence_bootstrap(self, per_seed: pd.DataFrame, probs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Image-level bootstrap on the real test set of seed-averaged AUROC / AUPRC / ECE, and paired differences."""
        real = self.data["real"]
        boot = ClusterBootstrap(real.clusters, self.n_conf_boot, seed=3)
        metrics = {"AUROC": lambda c, y, p: auroc(c, y), "AUPRC": lambda c, y, p: auprc(c, y),
                   "ECE": lambda c, y, p: ece(p, y)}
        reps = {(tau, v, k): [] for tau in TAUS for v in VARIANTS for k in metrics}
        cache = {(tau, v, s): (real.conf(v, s), real.y(v, s, tau), probs[(tau, v, s, "real")])
                 for tau in TAUS for v in VARIANTS for s in self.seeds}
        # one image-level resample per replicate, shared by all variants -> paired differences
        for idx in boot.index_replicates():
            for tau, v in itertools.product(TAUS, VARIANTS):
                for k, f in metrics.items():
                    reps[(tau, v, k)].append(np.nanmean([f(c[idx], y[idx], p[idx]) for c, y, p in
                                                         (cache[(tau, v, s)] for s in self.seeds)]))
        reps = {k: np.array(r) for k, r in reps.items()}
        agg = per_seed.groupby(["tau", "variant", "domain"]).agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg = agg.drop(columns=[c for c in agg.columns if c.startswith("seed_")]).reset_index()
        for k in metrics:
            agg[f"{k}_ci_low"] = np.nan
            agg[f"{k}_ci_high"] = np.nan
        for tau, v, k in reps:
            sel = (agg.tau == tau) & (agg.variant == v) & (agg.domain == "real")
            agg.loc[sel, f"{k}_ci_low"] = np.nanquantile(reps[(tau, v, k)], 0.025)
            agg.loc[sel, f"{k}_ci_high"] = np.nanquantile(reps[(tau, v, k)], 0.975)
        rows = []
        for tau, k in itertools.product(TAUS, metrics):
            fam = []
            for a, b in COMPARISONS:
                d = reps[(tau, a, k)] - reps[(tau, b, k)]
                pa = per_seed[(per_seed.tau == tau) & (per_seed.domain == "real")]
                point = pa[pa.variant == a][k].mean() - pa[pa.variant == b][k].mean()
                fam.append({"tau": tau, "metric": k, "A": a, "B": b, "diff_A_minus_B": point,
                            "ci_low": np.nanquantile(d, 0.025), "ci_high": np.nanquantile(d, 0.975),
                            "p_boot": _boot_p(d)})
            for f, ph in zip(fam, holm(np.array([f["p_boot"] for f in fam]))):
                f["p_holm"] = ph
            rows += fam
        return agg, pd.DataFrame(rows)

    # ================================================================ figures
    def fig_overall(self, summ: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        x = np.arange(len(VARIANTS))
        for k, dom in enumerate(DOMAINS):
            d = summ[summ.domain == dom].set_index("variant").loc[VARIANTS]
            off = (k - 0.5) * 0.24
            ax.errorbar(x + off, d.AR, yerr=[d.AR - d.AR_ci_low, d.AR_ci_high - d.AR], fmt="o", ms=8,
                        color=DOMAIN_COLORS[dom], elinewidth=2, capsize=0, label=DOMAIN_LABELS[dom], zorder=3)
            for s in self.seeds:
                ax.scatter(x + off + 0.07, d[f"AR_s{s}"], s=14, facecolors="none", edgecolors=DOMAIN_COLORS[dom],
                           linewidths=1, zorder=2)
            for xi, val in zip(x + off, d.AR):
                ax.annotate(f"{val:.2f}", (xi, val), xytext=(-12, 0), textcoords="offset points", ha="right",
                            va="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, [VARIANT_LABELS[v] for v in VARIANTS])
        ax.set_xlim(-0.6, len(VARIANTS) - 0.4)
        ax.set_ylabel("Average recall (AR)")
        ax.set_ylim(0, 0.8)
        ax.set_title(f"Depth-artifact training vs AR (mean of {len(self.seeds)} seeds, 95% image-bootstrap CI)",
                     loc="left")
        ax.legend(loc="lower right")
        fig.savefig(self.fig / "fig_rq3_overall.png")
        plt.close(fig)

    def fig_by_sym(self, summ: pd.DataFrame) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        x = np.arange(len(SYM_ORDER))
        for ax, dom in zip(axes, DOMAINS):
            d = summ[summ.domain == dom]
            for k, v in enumerate(VARIANTS):
                dv = d[d.variant == v].set_index("sym_class").loc[SYM_ORDER]
                ax.errorbar(x + (k - 2.5) * 0.12, dv.AR, yerr=[dv.AR - dv.AR_ci_low, dv.AR_ci_high - dv.AR],
                            fmt="o", ms=6, color=VARIANT_COLORS[v], elinewidth=1.5, capsize=0,
                            label=VARIANT_LABELS[v])
            ax.set_xticks(x, SYM_ORDER)
            ax.set_xlabel("Symmetry class")
            ax.set_title(DOMAIN_LABELS[dom], loc="left")
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Average recall (AR)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle("AR by symmetry class and depth-artifact variant (95% image-bootstrap CI)", x=0.01, ha="left",
                     fontweight="bold")
        fig.savefig(self.fig / "fig_rq3_by_sym.png")
        plt.close(fig)

    def fig_selective(self, curves: pd.DataFrame, per_seed: pd.DataFrame) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        c = curves[curves.tau == PRIMARY_TAU].groupby(["domain", "variant", "coverage"]).precision.mean()
        for ax, dom in zip(axes, DOMAINS):
            for v in VARIANTS:
                cv = c.loc[(dom, v)]
                ax.plot(cv.index, cv.values, color=VARIANT_COLORS[v], label=VARIANT_LABELS[v])
                base = per_seed[(per_seed.tau == PRIMARY_TAU) & (per_seed.domain == dom) &
                                (per_seed.variant == v)].base_rate.mean()
                ax.scatter([1.0], [base], s=10, color=VARIANT_COLORS[v], zorder=3)
            ax.set_xlabel("Coverage (fraction of most-confident poses kept)")
            ax.set_title(DOMAIN_LABELS[dom], loc="left")
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel(f"Precision (MSSD < {PRIMARY_TAU}d)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle("Selective prediction: precision vs coverage, ranked by predicted confidence", x=0.01,
                     ha="left", fontweight="bold")
        fig.savefig(self.fig / "fig_rq3_selective.png")
        plt.close(fig)

    def fig_reliability(self, rel: pd.DataFrame, per_seed: pd.DataFrame) -> None:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), sharex=True, sharey=True)
        r = rel[(rel.tau == PRIMARY_TAU)]
        for ax, v in zip(axes.ravel(), VARIANTS):
            ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK_2)
            for dom in DOMAINS:
                d = r[(r.variant == v) & (r.domain == dom)]
                ax.plot(d.p_mean, d.y_mean, "o-", ms=5, lw=1.5, color=DOMAIN_COLORS[dom], label=DOMAIN_LABELS[dom])
            e = per_seed[(per_seed.tau == PRIMARY_TAU) & (per_seed.variant == v)].groupby("domain").ECE.mean()
            ax.text(0.03, 0.93, f"ECE real {e['real']:.3f}\nECE sim {e['sim']:.3f}", fontsize=8, color=INK_2,
                    va="top")
            ax.set_title(VARIANT_LABELS[v], loc="left")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(axis="x", color="#e4e3df", lw=0.8)
        fig.supxlabel("Predicted P(correct), isotonic map fitted on synthetic data", y=0.02)
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed fraction correct")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(f"Reliability after synthetic-only isotonic calibration (correct: MSSD < {PRIMARY_TAU}d, "
                     f"seeds pooled)", x=0.01, ha="left", fontweight="bold")
        fig.savefig(self.fig / "fig_rq3_reliability.png")
        plt.close(fig)

    # ================================================================ main
    def run(self) -> None:
        apply_style()
        print(f"seeds used: {self.seeds}")
        overall, by_sym, by_vis = self.summarize(None), self.summarize("sym_class"), self.summarize("visib_bin")
        gap, pw = self.gap(), self.pairwise()
        per_seed, conf_summ, conf_diff, curves, rel = self.confidence()
        for name, df in [("summary_overall", overall), ("summary_by_sym", by_sym), ("summary_by_visib", by_vis),
                         ("gap", gap), ("pairwise", pw), ("confidence_per_seed", per_seed),
                         ("confidence_summary", conf_summ), ("confidence_vs_clean", conf_diff),
                         ("selective_curves", curves), ("reliability_bins", rel)]:
            df.to_csv(self.out / f"{name}.csv", index=False, float_format="%.5g")
        self.fig_overall(overall)
        self.fig_by_sym(by_sym)
        self.fig_selective(curves, per_seed)
        self.fig_reliability(rel, per_seed)

        pd.set_option("display.width", 220)
        print(overall[["domain", "variant", "AR", "AR_seed_sd", "AR_ci_low", "AR_ci_high", "re_median_deg",
                       "te_median_mm"]].round(3).to_string(index=False))
        print("\nSim - real gap\n", gap.round(3).to_string(index=False))
        print("\nAR by symmetry class\n", by_sym.pivot_table(index=["domain", "sym_class"], columns="variant",
                                                             values="AR")[VARIANTS].round(3).to_string())
        print("\nAR by visibility (real)\n", by_vis[by_vis.domain == "real"].pivot_table(
            index="visib_bin", columns="variant", values="AR")[VARIANTS].round(3).to_string())
        print("\nPairwise AR (overall)\n", pw[pw.grouping == "overall"][
            ["domain", "A", "B", "mean_diff_A_minus_B", "ci_low", "ci_high", "p_holm", "r_rank_biserial",
             "seeds_A_better", "n_seeds"]].round(4).to_string(index=False))
        print("\nPairwise AR (by symmetry, real)\n", pw[(pw.grouping == "sym_class") & (pw.domain == "real")][
            ["subgroup", "A", "B", "mean_diff_A_minus_B", "ci_low", "ci_high", "p_holm", "seeds_A_better"]]
              .round(4).to_string(index=False))
        cols = ["tau", "variant", "domain", "base_rate_mean", "AUROC_mean", "AUROC_std", "AUPRC_mean", "AUPC_mean",
                "ECE_mean", "Brier_mean", "overconfidence_mean", "AUROC_ci_low", "AUROC_ci_high", "ECE_ci_low",
                "ECE_ci_high"]
        print("\nConfidence summary\n", conf_summ[cols].round(3).to_string(index=False))
        print("\nConfidence vs clean (real)\n", conf_diff.round(4).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--conf-boot", type=int, default=1000)
    a = p.parse_args()
    RQ3Analysis(a.boot, a.conf_boot).run()


if __name__ == "__main__":
    main()
