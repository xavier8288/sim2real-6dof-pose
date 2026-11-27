"""RQ1 analysis: does the rotation-loss formulation change sim-to-real pose accuracy, and where?

Paper: Section 4.1 (baseline gap), Section 4.2, Table 3 and Fig. 3 (fig_rq1_by_visib.png).

Inputs (all measured): results/runs/<run>/per_instance[_sim].csv for 4 losses x 3 seeds, and the cache metadata
(scene_id, im_id) used to cluster instances by image.

Outputs (results/rq1/):
  summary_overall.csv     per loss x domain: AR (mean of seeds), seed SD, 95% cluster-bootstrap CI, AR_MSSD, AR_MSPD,
                          ADD(-S) recall at 0.1d, median rotation / translation error
  summary_by_sym.csv      the same AR summary per symmetry class
  summary_by_visib.csv    the same AR summary per visibility bin
  gap.csv                 sim - real AR per loss with a bootstrap CI (independent resampling of the two test sets)
  pairwise.csv            all 6 loss pairs, per domain and per subgroup: mean AR difference, paired cluster-bootstrap
                          CI, image-level Wilcoxon p, Holm-adjusted p (family = domain x grouping), rank-biserial r,
                          number of seeds in which the ordering holds
  figures in results/figures/fig_rq1_*.png

Usage (from Final/code): python analysis/rq1_analysis.py [--boot 2000]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402
from posebench.metrics.bop_metrics import instance_ar  # noqa: E402
from posebench.stats import ClusterBootstrap, cluster_ids, holm, paired_compare  # noqa: E402
from posebench.viz import INK_2, SERIES, SPLIT_COLORS, apply_style  # noqa: E402

LOSSES = ["quat_mse", "geodesic", "pm", "pm_sym"]
LOSS_LABELS = {"quat_mse": "Quaternion MSE", "geodesic": "Geodesic", "pm": "Point matching",
               "pm_sym": "Symmetry-aware PM"}
LOSS_COLORS = dict(zip(LOSSES, SERIES[:4]))  # fixed entity -> colour, same in every RQ1 figure
SEEDS = [0, 1, 2]
SYM_ORDER = ["continuous", "discrete", "none"]
DOMAINS = {"real": ("", "data/cache/test_primesense"), "sim": ("_sim", "data/cache/val_pbr")}
DOMAIN_LABELS = {"real": "Real test (Primesense)", "sim": "Held-out synthetic (PBR)"}
DOMAIN_COLORS = {"real": SPLIT_COLORS["test_primesense"], "sim": SPLIT_COLORS["train_pbr"]}


def _bin_label(b: str) -> str:
    """"[0.1, 0.3)" -> "0.1–0.3" for axis labels."""
    lo, hi = (float(v) for v in b.strip("[)").split(","))
    return f"{lo:.1f}–{min(hi, 1.0):.1f}"


def run_name(loss: str, seed: int) -> str:
    """Run directory of a (loss, seed) cell; the pm_sym seed-0 run doubles as the project baseline."""
    return "baseline_pm_sym_s0" if (loss, seed) == ("pm_sym", 0) else f"rq1_{loss}_s{seed}"


class RQ1Data:
    """Per-instance scores for every (loss, seed) run in one domain, aligned on the same instances."""

    def __init__(self, domain: str):
        suffix, cache = DOMAINS[domain]
        self.domain = domain
        meta = np.load(FINAL_DIR / cache / "meta.npz")
        # cluster = image (scene_id, im_id): the unit that the bootstrap resamples
        self.clusters = cluster_ids(np.stack([meta["scene_id"], meta["im_id"]], 1))
        self.runs: dict[tuple[str, int], pd.DataFrame] = {}
        for loss, seed in itertools.product(LOSSES, SEEDS):
            df = pd.read_csv(FINAL_DIR / "results" / "runs" / run_name(loss, seed) / f"per_instance{suffix}.csv")
            df["s"] = instance_ar(df)  # per-instance AR contribution; its mean is the run's AR
            self.runs[(loss, seed)] = df
        ref = self.runs[(LOSSES[0], 0)]
        assert len(ref) == len(self.clusters), "per-instance rows do not match the cache metadata"
        for df in self.runs.values():
            assert (df["index"].to_numpy() == ref["index"].to_numpy()).all(), "runs are not instance-aligned"
        self.ref = ref
        self.visib_order = sorted(ref.visib_bin.unique(), key=lambda b: float(b.strip("[").split(",")[0]))

    def seed_matrix(self, loss: str, col: str = "s") -> np.ndarray:
        """(n_seeds, n_instances) matrix of a per-instance column."""
        return np.stack([self.runs[(loss, s)][col].to_numpy(np.float64) for s in SEEDS])

    def mask(self, group: str | None, value) -> np.ndarray:
        """Boolean selector of the instances in one subgroup (all instances if group is None)."""
        return np.ones(len(self.ref), bool) if group is None else (self.ref[group] == value).to_numpy()


class RQ1Analysis:
    """Summaries, gap, pairwise tests and figures for the four rotation losses."""

    def __init__(self, n_boot: int):
        self.n_boot = n_boot
        self.data = {d: RQ1Data(d) for d in DOMAINS}
        self.out = FINAL_DIR / "results" / "rq1"
        self.fig = FINAL_DIR / "results" / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.fig.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- summaries
    def _summary_row(self, data: RQ1Data, loss: str, m: np.ndarray, boot: ClusterBootstrap) -> dict:
        # AR = mean over seeds of each seed's AR; the CI bootstraps the seed-averaged per-instance scores
        S = data.seed_matrix(loss)[:, m]
        seed_ar = S.mean(1)
        lo, hi = boot.ci(S.mean(0))
        row = {"domain": data.domain, "loss": loss, "n": int(m.sum()), "AR": seed_ar.mean(), "AR_seed_sd": seed_ar.std(ddof=1),
               "AR_ci_low": lo, "AR_ci_high": hi}
        for s, ar in zip(SEEDS, seed_ar):
            row[f"AR_s{s}"] = ar
        return row

    def summarize(self, group: str | None) -> pd.DataFrame:
        rows = []
        for dom, data in self.data.items():
            values = [None] if group is None else (SYM_ORDER if group == "sym_class" else data.visib_order)
            for v in values:
                m = data.mask(group, v)
                boot = ClusterBootstrap(cluster_ids(data.clusters[m]), self.n_boot, seed=0)
                for loss in LOSSES:
                    row = self._summary_row(data, loss, m, boot)
                    if group is not None:
                        row = {group: v, **row}
                    if group is None:
                        dfs = [data.runs[(loss, s)] for s in SEEDS]
                        row.update(self._extra_metrics(dfs))
                    rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _extra_metrics(dfs: list[pd.DataFrame]) -> dict:
        from posebench.metrics.bop_metrics import recall_table
        tabs = [recall_table(df).iloc[0] for df in dfs]
        return {k: float(np.mean([t[k] for t in tabs])) for k in
                ("AR_MSSD", "AR_MSPD", "ADD(-S)_0.1d", "re_median_deg", "te_median_mm")}

    def gap(self) -> pd.DataFrame:
        """sim - real AR per loss. The two test sets share no images, so each is bootstrapped independently
        and the replicate differences give the CI."""
        rows = []
        boots = {d: ClusterBootstrap(self.data[d].clusters, self.n_boot, seed=1) for d in DOMAINS}
        for loss in LOSSES:
            reps = {d: boots[d].replicates(self.data[d].seed_matrix(loss).mean(0)) for d in DOMAINS}
            g = reps["sim"] - reps["real"]
            point = self.data["sim"].seed_matrix(loss).mean() - self.data["real"].seed_matrix(loss).mean()
            rows.append({"loss": loss, "gap_sim_minus_real": point, "ci_low": np.quantile(g, 0.025),
                         "ci_high": np.quantile(g, 0.975),
                         "relative_drop": point / self.data["sim"].seed_matrix(loss).mean()})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- pairwise tests
    def pairwise(self) -> pd.DataFrame:
        """All 6 loss pairs, overall and per symmetry class; Holm correction within each (domain, grouping)
        family. `seeds_A_better` counts seeds where A beats B, used for the 3/3-seed robustness criterion."""
        rows = []
        groupings = [(None, [None]), ("sym_class", SYM_ORDER)]
        for dom, data in self.data.items():
            for group, values in groupings:
                fam = []
                for v in values:
                    m = data.mask(group, v)
                    cl = cluster_ids(data.clusters[m])
                    boot = ClusterBootstrap(cl, self.n_boot, seed=2)
                    for a, b in itertools.combinations(LOSSES[::-1], 2):  # better-expected loss first
                        Sa, Sb = data.seed_matrix(a)[:, m], data.seed_matrix(b)[:, m]
                        r = paired_compare(Sa.mean(0), Sb.mean(0), cl, boot)
                        fam.append({"domain": dom, "grouping": group or "overall", "subgroup": v or "all",
                                    "A": a, "B": b, "mean_diff_A_minus_B": r.mean_diff, "ci_low": r.ci_low,
                                    "ci_high": r.ci_high, "p_wilcoxon": r.p_wilcoxon, "r_rank_biserial": r.r_rb,
                                    "n_images": r.n_clusters, "n_instances": int(m.sum()),
                                    "seeds_A_better": int((Sa.mean(1) > Sb.mean(1)).sum())})
                p_adj = holm(np.array([f["p_wilcoxon"] for f in fam]))
                for f, pa in zip(fam, p_adj):
                    f["p_holm"] = pa
                rows += fam
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- figures
    def fig_overall(self, summ: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        x = np.arange(len(LOSSES))
        for k, dom in enumerate(DOMAINS):
            d = summ[summ.domain == dom].set_index("loss").loc[LOSSES]
            off = (k - 0.5) * 0.22
            ax.errorbar(x + off, d.AR, yerr=[d.AR - d.AR_ci_low, d.AR_ci_high - d.AR], fmt="o", ms=8,
                        color=DOMAIN_COLORS[dom], ecolor=DOMAIN_COLORS[dom], elinewidth=2, capsize=0,
                        label=DOMAIN_LABELS[dom], zorder=3)
            for s in SEEDS:  # individual seeds as small hollow marks
                ax.scatter(x + off + 0.07, d[f"AR_s{s}"], s=14, facecolors="none", edgecolors=DOMAIN_COLORS[dom],
                           linewidths=1, zorder=2)
            for xi, v in zip(x + off, d.AR):
                ax.annotate(f"{v:.2f}", (xi, v), xytext=(16, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=8, color=INK_2)
        ax.set_xticks(x, [LOSS_LABELS[l] for l in LOSSES])
        ax.set_ylabel("Average recall (AR)")
        ax.set_ylim(0, 0.8)
        ax.set_title("Rotation loss vs AR (mean of 3 seeds, 95% image-bootstrap CI)", loc="left")
        ax.legend(loc="upper left")
        fig.savefig(self.fig / "fig_rq1_overall.png")
        plt.close(fig)

    def _grouped(self, summ: pd.DataFrame, group: str, order: list, fname: str, title: str, xlabel: str) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        x = np.arange(len(order))
        for ax, dom in zip(axes, DOMAINS):
            d = summ[summ.domain == dom]
            for k, loss in enumerate(LOSSES):
                dl = d[d.loss == loss].set_index(group).loc[order]
                off = (k - 1.5) * 0.16
                ax.errorbar(x + off, dl.AR, yerr=[dl.AR - dl.AR_ci_low, dl.AR_ci_high - dl.AR], fmt="o-" if
                            group == "visib_bin" else "o", ms=7, color=LOSS_COLORS[loss], elinewidth=1.6,
                            capsize=0, lw=1.5, label=LOSS_LABELS[loss])
            ax.set_xticks(x, [_bin_label(o) for o in order] if group == "visib_bin" else order)
            ax.set_xlabel(xlabel)
            ax.set_title(DOMAIN_LABELS[dom], loc="left")
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Average recall (AR)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
        fig.savefig(self.fig / fname)
        plt.close(fig)

    def fig_rot_error_cdf(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        grid = np.linspace(0, 180, 361)
        for ax, (dom, data) in zip(axes, self.data.items()):
            for loss in LOSSES:
                re = data.seed_matrix(loss, "re")  # pooled over seeds
                cdf = np.stack([(r[:, None] <= grid).mean(0) for r in re])
                ax.plot(grid, cdf.mean(0), color=LOSS_COLORS[loss], label=LOSS_LABELS[loss])
            ax.set_xlabel("Symmetry-aware rotation error (deg)")
            ax.set_title(DOMAIN_LABELS[dom], loc="left")
            ax.set_xlim(0, 180)
            ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
            ax.grid(axis="x", color="#e4e3df", lw=0.8)
        axes[0].set_ylabel("Fraction of instances")
        axes[0].legend(loc="lower right", fontsize=8)
        fig.suptitle("Cumulative rotation-error distribution (mean of 3 seeds)", x=0.01, ha="left", fontweight="bold")
        fig.savefig(self.fig / "fig_rq1_rot_error_cdf.png")
        plt.close(fig)

    # ---------------------------------------------------------------- main
    def run(self) -> None:
        apply_style()
        overall = self.summarize(None)
        by_sym = self.summarize("sym_class")
        by_vis = self.summarize("visib_bin")
        gap = self.gap()
        pw = self.pairwise()
        for name, df in [("summary_overall", overall), ("summary_by_sym", by_sym), ("summary_by_visib", by_vis),
                         ("gap", gap), ("pairwise", pw)]:
            df.to_csv(self.out / f"{name}.csv", index=False, float_format="%.5g")
        self.fig_overall(overall)
        self._grouped(by_sym, "sym_class", SYM_ORDER, "fig_rq1_by_sym.png",
                      "AR by symmetry class (mean of 3 seeds, 95% image-bootstrap CI)", "Symmetry class")
        self._grouped(by_vis, "visib_bin", self.data["real"].visib_order, "fig_rq1_by_visib.png",
                      "AR by visible fraction (mean of 3 seeds, 95% image-bootstrap CI)", "Visible fraction")
        self.fig_rot_error_cdf()

        pd.set_option("display.width", 200)
        cols = ["domain", "loss", "AR", "AR_seed_sd", "AR_ci_low", "AR_ci_high", "AR_MSSD", "AR_MSPD",
                "ADD(-S)_0.1d", "re_median_deg", "te_median_mm"]
        print(overall[cols].round(3).to_string(index=False))
        print("\nSim - real gap\n", gap.round(3).to_string(index=False))
        print("\nAR by symmetry class\n", by_sym.pivot_table(index=["domain", "sym_class"], columns="loss",
                                                             values="AR")[LOSSES].round(3).to_string())
        print("\nAR by visibility bin (real)\n", by_vis[by_vis.domain == "real"].pivot_table(
            index="visib_bin", columns="loss", values="AR")[LOSSES].round(3).to_string())
        print("\nPairwise (overall)\n", pw[pw.grouping == "overall"].drop(columns=["grouping", "subgroup"])
              .round(4).to_string(index=False))
        print("\nPairwise (by symmetry class, real)\n", pw[(pw.grouping == "sym_class") & (pw.domain == "real")]
              [["subgroup", "A", "B", "mean_diff_A_minus_B", "ci_low", "ci_high", "p_holm", "r_rank_biserial",
                "seeds_A_better"]].round(4).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boot", type=int, default=2000)
    RQ1Analysis(p.parse_args().boot).run()


if __name__ == "__main__":
    main()
