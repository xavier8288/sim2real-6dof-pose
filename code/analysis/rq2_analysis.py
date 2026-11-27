"""RQ2 analysis: few-shot real-data fine-tuning (mixed real/synthetic batches) and few-shot recalibration.

Naming: this is RQ3 in the paper (Section 4.4, Fig. 5 = fig_rq2_ar_vs_k.png, Fig. 6 = fig_rq2_calibration.png);
code and result folders keep the original name "rq2".

Cells: source {clean, combined} x K {0, 5, 10, 20, 50} x regime {full, partial, frozen, l2sp} x seed {0, 1, 2}.
K = 0 is the source model itself (shared by all regimes). Seed s = source model of seed s + K-shot set of seed s.

A. Accuracy (protocol of RQ1/RQ3, posebench/stats.py): per-instance AR averaged over seeds, 95% image-level
   cluster-bootstrap CIs, image-level Wilcoxon signed-rank tests, Holm correction within each declared family:
     ft_vs_source       every fine-tuned cell vs its K=0 source (real: does it help? sim: forgetting)
     regime_vs_full     partial / frozen / l2sp vs full at the same (source, K)                       [real]
     combined_vs_clean  combined vs clean source at the same (regime, K), incl. K=0                   [real, sim]
     clean_ft_vs_combined0  clean + full FT at K vs the combined source at K=0 ("how many real frames is
                        synthetic sensor-noise training worth?")                                       [real]
B. Confidence (posebench/confidence.py), correct := MSSD < tau * diameter, tau = 0.2 (primary), 0.1 (sensitivity):
     sim_cal     isotonic map fitted on the run's held-out synthetic predictions, applied to real (as RQ3);
                 reported for every cell (AUROC, AUPRC, ECE, Brier).
     recal_only  NO fine-tuning: the K=0 source model's isotonic map is fitted on its own predictions for the same
                 K labelled real frames per object (the K-shot set of that seed), then applied to the real test set.
                 Answers: given K labelled real frames, spend them on fine-tuning or on recalibration?
   ECE of the key cells gets image-level bootstrap CIs; differences get paired bootstrap p-values (Holm).

Prerequisite: the source models' predictions on the real few-shot pool (per_instance_rtrain.csv), produced by
`--prep` (GPU, ~1 min per source model).

Outputs: results/rq2/*.csv, results/figures/fig_rq2_*.png
Usage (from Final/code): python analysis/rq2_analysis.py [--prep] [--boot 2000] [--conf-boot 1000]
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
from posebench.confidence import IsotonicCalibrator, auprc, auroc, correct_label, ece  # noqa: E402
from posebench.data.torch_dataset import select_fewshot  # noqa: E402
from posebench.metrics.bop_metrics import instance_ar  # noqa: E402
from posebench.stats import ClusterBootstrap, cluster_ids, holm, paired_compare  # noqa: E402
from posebench.viz import INK_2, SERIES, SPLIT_COLORS, apply_style  # noqa: E402

SOURCES = ["clean", "combined"]
SOURCE_LABELS = {"clean": "Clean source", "combined": "Combined-noise source"}
REGIMES = ["full", "partial", "frozen", "l2sp"]
REGIME_LABELS = {"full": "Full FT", "partial": "Partial freeze", "frozen": "Frozen backbones", "l2sp": "L2-SP"}
REGIME_COLORS = dict(zip(REGIMES, SERIES[:4]))
KS = [5, 10, 20, 50]
K_ALL = [0] + KS
SEEDS = [0, 1, 2]
TAUS = [0.2, 0.1]
PRIMARY_TAU = 0.2
SYM_ORDER = ["continuous", "discrete", "none"]
DOMAINS = {"real": ("", "data/cache/test_primesense"), "sim": ("_sim", "data/cache/val_pbr")}
DOMAIN_LABELS = {"real": "Real test (Primesense)", "sim": "Held-out synthetic (PBR)"}
FEWSHOT_CACHE = "data/cache/train_primesense"
RUNS = FINAL_DIR / "results" / "runs"


def source_run(source: str, seed: int) -> str:
    """Run directory of the K = 0 source model (clean = pm_sym loss study; combined = noise study)."""
    if source == "clean":
        return "baseline_pm_sym_s0" if seed == 0 else f"rq1_pm_sym_s{seed}"
    return f"rq3_combined_s{seed}"


def run_name(source: str, regime: str, k: int, seed: int) -> str:
    """Run directory of one cell and seed; K = 0 maps to the source model."""
    return source_run(source, seed) if k == 0 else f"rq2_{source}_{regime}_k{k}_s{seed}"


Cell = tuple  # (source, regime, k); K=0 cells use regime "full" as the canonical key


def all_cells() -> list[Cell]:
    """2 sources at K = 0, plus 2 sources x 4 K x 4 regimes fine-tuned cells (34 cells)."""
    return [(s, "full", 0) for s in SOURCES] + [(s, r, k) for s in SOURCES for k in KS for r in REGIMES]


def _boot_p(diff_reps: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: difference = 0 (smallest value about 2 / n_replicates)."""
    d = diff_reps[np.isfinite(diff_reps)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if d.size else float("nan")


def prep_rtrain() -> None:
    """Evaluate each source model on the whole real few-shot pool (needed by the recalibration-only baseline)."""
    from posebench.evaluate import evaluate_run
    for src, s in itertools.product(SOURCES, SEEDS):
        d = RUNS / source_run(src, s)
        if not (d / "per_instance_rtrain.csv").is_file():
            print("evaluating", d.name, "on", FEWSHOT_CACHE, flush=True)
            evaluate_run(d, cache=FEWSHOT_CACHE, tag="rtrain")


class RunSet:
    """Per-instance results of every available (cell, seed) in one domain, instance-aligned."""

    def __init__(self, domain: str, cells: list[Cell]):
        suffix, cache = DOMAINS[domain]
        meta = np.load(FINAL_DIR / cache / "meta.npz")
        self.clusters = cluster_ids(np.stack([meta["scene_id"], meta["im_id"]], 1))
        self.runs: dict[tuple, pd.DataFrame] = {}
        for c, s in itertools.product(cells, SEEDS):
            df = pd.read_csv(RUNS / run_name(*c, s) / f"per_instance{suffix}.csv")
            df["s"] = instance_ar(df)
            self.runs[(c, s)] = df
        self.ref = next(iter(self.runs.values()))
        assert len(self.ref) == len(self.clusters)
        for df in self.runs.values():
            assert (df["index"].to_numpy() == self.ref["index"].to_numpy()).all(), "runs are not instance-aligned"

    def mat(self, c: Cell, col: str = "s") -> np.ndarray:
        """(n_seeds, n_instances) matrix of one per-instance column."""
        return np.stack([self.runs[(c, s)][col].to_numpy(np.float64) for s in SEEDS])

    def y(self, c: Cell, seed: int, tau: float) -> np.ndarray:
        df = self.runs[(c, seed)]
        return correct_label(df.mssd.to_numpy(), df.diameter.to_numpy(), tau)

    def conf(self, c: Cell, seed: int) -> np.ndarray:
        return self.runs[(c, seed)].confidence.to_numpy(np.float64)

    def mask(self, group: str | None, value) -> np.ndarray:
        return np.ones(len(self.ref), bool) if group is None else (self.ref[group] == value).to_numpy()


def available_cells() -> list[Cell]:
    """Cells with results for every seed and both domains (lets the analysis run while batches are running)."""
    ok = []
    for c in all_cells():
        files = [RUNS / run_name(*c, s) / f"per_instance{suf}.csv" for s in SEEDS for suf, _ in DOMAINS.values()]
        if all(f.is_file() for f in files):
            ok.append(c)
    missing = len(all_cells()) - len(ok)
    if missing:
        warnings.warn(f"{missing} cells incomplete (not all seeds/domains); excluded")
    if not any(c[2] == 0 for c in ok):
        raise SystemExit("source models missing")
    return ok


class RQ2Analysis:
    """A. accuracy of every fine-tuning cell; B. fine-tuning vs recalibration for confidence."""

    def __init__(self, n_boot: int, n_conf_boot: int):
        self.n_boot, self.n_conf_boot = n_boot, n_conf_boot
        self.cells = available_cells()
        self.data = {d: RunSet(d, self.cells) for d in DOMAINS}
        self.out = FINAL_DIR / "results" / "rq2"
        self.fig = FINAL_DIR / "results" / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.fig.mkdir(parents=True, exist_ok=True)

    def has(self, c: Cell) -> bool:
        return c in self.cells

    @staticmethod
    def k0(source: str) -> Cell:
        return (source, "full", 0)

    # ================================================================ A. accuracy
    def summarize(self, group: str | None) -> pd.DataFrame:
        rows = []
        for dom, data in self.data.items():
            for val in ([None] if group is None else SYM_ORDER):
                m = data.mask(group, val)
                boot = ClusterBootstrap(cluster_ids(data.clusters[m]), self.n_boot, seed=0)
                for c in self.cells:
                    S = data.mat(c)[:, m]
                    seed_ar = S.mean(1)
                    lo, hi = boot.ci(S.mean(0))
                    row = {"domain": dom, "source": c[0], "regime": c[1] if c[2] else "none", "K": c[2],
                           "n": int(m.sum()), "AR": seed_ar.mean(), "AR_seed_sd": seed_ar.std(ddof=1),
                           "AR_ci_low": lo, "AR_ci_high": hi, **{f"AR_s{s}": a for s, a in zip(SEEDS, seed_ar)}}
                    if group is None:
                        row["re_median_deg"] = float(np.median(data.mat(c, "re")[:, m], axis=1).mean())
                        row["te_median_mm"] = float(np.median(data.mat(c, "te")[:, m], axis=1).mean())
                    else:
                        row = {group: val, **row}
                    rows.append(row)
        return pd.DataFrame(rows)

    def gap(self) -> pd.DataFrame:
        boots = {d: ClusterBootstrap(self.data[d].clusters, self.n_boot, seed=1) for d in DOMAINS}
        rows = []
        for c in self.cells:
            reps = {d: boots[d].replicates(self.data[d].mat(c).mean(0)) for d in DOMAINS}
            sim, real = self.data["sim"].mat(c).mean(), self.data["real"].mat(c).mean()
            g = reps["sim"] - reps["real"]
            rows.append({"source": c[0], "regime": c[1] if c[2] else "none", "K": c[2], "AR_sim": sim,
                         "AR_real": real, "gap_sim_minus_real": sim - real, "ci_low": np.quantile(g, 0.025),
                         "ci_high": np.quantile(g, 0.975)})
        return pd.DataFrame(rows)

    def families(self) -> dict[str, tuple[list[str], list[tuple[Cell, Cell]]]]:
        """Declared comparison families: name -> (domains, [(A, B), ...]). Holm is applied per family and domain."""
        f = {
            "ft_vs_source": (["real", "sim"], [((s, r, k), self.k0(s)) for s in SOURCES for k in KS
                                                for r in REGIMES]),
            "regime_vs_full": (["real"], [((s, r, k), (s, "full", k)) for s in SOURCES for k in KS
                                          for r in REGIMES[1:]]),
            "combined_vs_clean": (["real", "sim"], [(("combined", "full", 0), ("clean", "full", 0))] +
                                  [(("combined", r, k), ("clean", r, k)) for k in KS for r in REGIMES]),
            "clean_ft_vs_combined0": (["real"], [(("clean", "full", k), ("combined", "full", 0)) for k in KS]),
        }
        return {n: (doms, [(a, b) for a, b in pairs if self.has(a) and self.has(b)]) for n, (doms, pairs) in f.items()}

    def pairwise(self) -> pd.DataFrame:
        rows = []
        boots = {d: ClusterBootstrap(self.data[d].clusters, self.n_boot, seed=2) for d in DOMAINS}
        for fam_name, (doms, pairs) in self.families().items():
            for dom in doms:
                data, fam = self.data[dom], []
                for a, b in pairs:
                    Sa, Sb = data.mat(a), data.mat(b)
                    r = paired_compare(Sa.mean(0), Sb.mean(0), data.clusters, boots[dom])
                    fam.append({"family": fam_name, "domain": dom,
                                "A": f"{a[0]}/{a[1] if a[2] else 'none'}/K{a[2]}",
                                "B": f"{b[0]}/{b[1] if b[2] else 'none'}/K{b[2]}",
                                "mean_diff_A_minus_B": r.mean_diff, "ci_low": r.ci_low, "ci_high": r.ci_high,
                                "p_wilcoxon": r.p_wilcoxon, "r_rank_biserial": r.r_rb,
                                "seeds_A_better": int((Sa.mean(1) > Sb.mean(1)).sum()), "n_seeds": len(SEEDS)})
                if fam:
                    for row, ph in zip(fam, holm(np.array([x["p_wilcoxon"] for x in fam]))):
                        row["p_holm"] = ph
                rows += fam
        return pd.DataFrame(rows)

    # ================================================================ B. confidence
    def _rtrain(self, source: str, seed: int) -> pd.DataFrame:
        """The source model's predictions on the whole real few-shot pool (written by --prep)."""
        df = pd.read_csv(RUNS / source_run(source, seed) / "per_instance_rtrain.csv")
        meta = np.load(FINAL_DIR / FEWSHOT_CACHE / "meta.npz")
        assert (df["index"].to_numpy() == np.arange(len(meta["obj_id"]))).all(), "rtrain rows not cache-ordered"
        return df

    def _kshot_positions(self, k: int, seed: int) -> np.ndarray:
        # Same selection as Trainer._build_dataset (the few-shot cache holds only the studied objects).
        obj = np.load(FINAL_DIR / FEWSHOT_CACHE / "meta.npz")["obj_id"]
        return select_fewshot(obj, k, seed)

    def confidence(self) -> tuple[pd.DataFrame, dict]:
        """Per (method, source, regime, K, seed, tau): calibration and ranking on the real test set."""
        real, sim = self.data["real"], self.data["sim"]
        rows, probs = [], {}
        have_rtrain = all((RUNS / source_run(s, sd) / "per_instance_rtrain.csv").is_file()
                          for s in SOURCES for sd in SEEDS)
        if not have_rtrain:
            warnings.warn("per_instance_rtrain.csv missing: run with --prep; recal_only baseline skipped")
        for tau, c, seed in itertools.product(TAUS, self.cells, SEEDS):
            c_real, y_real = real.conf(c, seed), real.y(c, seed, tau)
            p = IsotonicCalibrator().fit(sim.conf(c, seed), sim.y(c, seed, tau)).predict(c_real)
            key = ("sim_cal", c[0], c[1] if c[2] else "none", c[2])
            probs[(*key, seed, tau)] = p
            rows.append(self._conf_row(key, seed, tau, c_real, y_real, p))
            # recalibration-only baseline: fit the isotonic map on the source model's own predictions for exactly
            # the K-shot frames that fine-tuning would use, then apply it to the real test predictions
            if c[2] == 0 and have_rtrain:  # recalibration-only baseline for every K, from the K=0 source
                rt = self._rtrain(c[0], seed)
                y_rt = correct_label(rt.mssd.to_numpy(), rt.diameter.to_numpy(), tau)
                for k in KS:
                    pos = self._kshot_positions(k, seed)
                    cal = IsotonicCalibrator().fit(rt.confidence.to_numpy(np.float64)[pos], y_rt[pos])
                    pk = cal.predict(c_real)
                    key = ("recal_only", c[0], "none", k)
                    probs[(*key, seed, tau)] = pk
                    r = self._conf_row(key, seed, tau, c_real, y_real, pk)
                    # success rate in the fitting frames: the map inherits it (source of the residual prior shift)
                    r["fit_base_rate"] = float(y_rt[pos].mean())
                    rows.append(r)
        return pd.DataFrame(rows), probs

    @staticmethod
    def _conf_row(key, seed, tau, c, y, p) -> dict:
        return {"method": key[0], "source": key[1], "regime": key[2], "K": key[3], "seed": seed, "tau": tau,
                "base_rate": y.mean(), "AUROC": auroc(c, y), "AUPRC": auprc(c, y), "ECE": ece(p, y),
                "Brier": float(np.mean((p - y) ** 2)), "mean_pred": float(p.mean()),
                "overconfidence": float(p.mean() - y.mean())}

    def ece_tests(self, probs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Image-bootstrap CIs of seed-averaged real ECE for the key methods, and paired comparisons (Holm)."""
        real = self.data["real"]
        boot = ClusterBootstrap(real.clusters, self.n_conf_boot, seed=3)
        keys = sorted({k[:4] for k in probs if k[0] == "recal_only" or k[2] in ("none", "full")})
        y = {(c, s, tau): real.y(c, s, tau) for c in self.cells for s in SEEDS for tau in TAUS}

        def cell_of(key):
            # recal_only uses the K=0 source's predictions; sim_cal keys here are K=0 or full-FT cells
            return (key[1], "full", 0) if key[0] == "recal_only" else (key[1], "full", key[3])

        reps = {(key, tau): [] for key in keys for tau in TAUS}
        for idx in boot.index_replicates():
            for key, tau in reps:
                c = cell_of(key)
                reps[(key, tau)].append(np.mean([ece(probs[(*key, s, tau)][idx], y[(c, s, tau)][idx])
                                                 for s in SEEDS]))
        reps = {k: np.array(v) for k, v in reps.items()}
        ci = pd.DataFrame([{"method": k[0], "source": k[1], "regime": k[2], "K": k[3], "tau": tau,
                            "ECE_ci_low": np.quantile(r, 0.025), "ECE_ci_high": np.quantile(r, 0.975)}
                           for (k, tau), r in reps.items()])
        rows = []
        for tau in TAUS:
            fam = []
            for src in SOURCES:
                k0 = ("sim_cal", src, "none", 0)
                for k in KS:
                    pairs = [(("recal_only", src, "none", k), k0, "recal_only vs source sim_cal"),
                             (("sim_cal", src, "full", k), ("recal_only", src, "none", k),
                              "full FT (sim_cal) vs recal_only")]
                    for a, b, label in pairs:
                        if (a, tau) in reps and (b, tau) in reps:
                            d = reps[(a, tau)] - reps[(b, tau)]
                            fam.append({"tau": tau, "comparison": label, "source": src, "K": k,
                                        "ECE_diff_A_minus_B": float(np.mean(d)),
                                        "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975),
                                        "p_boot": _boot_p(d)})
            if fam:
                for row, ph in zip(fam, holm(np.array([x["p_boot"] for x in fam]))):
                    row["p_holm"] = ph
            rows += fam
        return ci, pd.DataFrame(rows)

    # ================================================================ figures
    def _xpos(self) -> dict[int, int]:
        return {k: i for i, k in enumerate(K_ALL)}

    def fig_ar_vs_k(self, summ: pd.DataFrame) -> None:
        """Paper Fig. 5: AR vs K per regime; columns = source model, rows = real / synthetic."""
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey="row")
        xp = self._xpos()
        for col, src in enumerate(SOURCES):
            for row, dom in enumerate(DOMAINS):
                ax = axes[row, col]
                d = summ[(summ.domain == dom) & (summ.source == src)]
                d0 = d[d.K == 0].iloc[0]
                for j, r in enumerate(REGIMES):
                    dr = pd.concat([d[d.K == 0], d[d.regime == r]]).sort_values("K")
                    if len(dr) < 2:
                        continue
                    x = np.array([xp[k] for k in dr.K]) + (j - 1.5) * 0.06
                    ax.errorbar(x, dr.AR, yerr=[dr.AR - dr.AR_ci_low, dr.AR_ci_high - dr.AR], fmt="o-", ms=5,
                                lw=1.6, elinewidth=1.2, capsize=0, color=REGIME_COLORS[r], label=REGIME_LABELS[r])
                ax.axhline(d0.AR, ls=":", lw=1, color=INK_2)
                if src == "clean" and dom == "real":
                    ref = summ[(summ.domain == dom) & (summ.source == "combined") & (summ.K == 0)]
                    if len(ref):
                        ax.axhline(ref.AR.iloc[0], ls="--", lw=1.2, color=SERIES[5])
                        ax.annotate("combined source, K=0", (len(K_ALL) - 1.05, ref.AR.iloc[0]),
                                    xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8,
                                    color=SERIES[5])
                ax.set_title(f"{SOURCE_LABELS[src]}: {DOMAIN_LABELS[dom]}", loc="left", fontsize=10)
                ax.set_ylim(*({"real": (0.35, 0.65), "sim": (0.58, 0.72)}[dom]))
                if col == 0:
                    ax.set_ylabel("Average recall (AR)")
        for ax in axes[1]:
            ax.set_xticks(range(len(K_ALL)), [str(k) for k in K_ALL])
            ax.set_xlabel("K real frames per object (0 = source model)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
        fig.suptitle(f"Few-shot fine-tuning (50% real / 50% synthetic batches): AR vs K "
                     f"(mean of {len(SEEDS)} seeds, 95% image-bootstrap CI)", x=0.01, ha="left", fontweight="bold")
        fig.savefig(self.fig / "fig_rq2_ar_vs_k.png")
        plt.close(fig)

    def fig_calibration(self, conf: pd.DataFrame) -> None:
        """Paper Fig. 6: real ECE when the K frames are used for fine-tuning vs only for recalibration."""
        c = conf[conf.tau == PRIMARY_TAU].groupby(["method", "source", "regime", "K"]).ECE.mean().reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        xp = self._xpos()
        for ax, src in zip(axes, SOURCES):
            d = c[c.source == src]
            k0 = d[(d.method == "sim_cal") & (d.K == 0)].ECE.iloc[0]
            for method, regime, color, label in [("sim_cal", "full", REGIME_COLORS["full"],
                                                  "Full FT, synthetic-fitted calibration"),
                                                 ("sim_cal", "frozen", REGIME_COLORS["frozen"],
                                                  "Frozen FT, synthetic-fitted calibration"),
                                                 ("recal_only", "none", SERIES[6],
                                                  "No FT, recalibrated on the K real frames")]:
                dm = d[(d.method == method) & (d.regime == regime)].sort_values("K")
                if dm.empty:
                    continue
                ks = [0] + list(dm.K)
                ax.plot([xp[k] for k in ks], [k0] + list(dm.ECE), "o-", ms=5, lw=1.6, color=color, label=label)
            ax.set_xticks(range(len(K_ALL)), [str(k) for k in K_ALL])
            ax.set_xlabel("K real frames per object")
            ax.set_title(SOURCE_LABELS[src], loc="left")
            ax.set_ylim(0, 0.45)
        axes[0].set_ylabel(f"ECE on real test (MSSD < {PRIMARY_TAU}d)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle("Spending K labelled real frames: fine-tuning vs recalibration (seed mean)", x=0.01,
                     y=1.04, ha="left", fontweight="bold")
        fig.savefig(self.fig / "fig_rq2_calibration.png")
        plt.close(fig)

    # ================================================================ main
    def run(self) -> None:
        apply_style()
        print(f"cells available: {len(self.cells)} / {len(all_cells())}")
        overall, by_sym = self.summarize(None), self.summarize("sym_class")
        gap, pw = self.gap(), self.pairwise()
        conf, probs = self.confidence()
        ece_ci, ece_diff = self.ece_tests(probs)
        conf_summ = conf.groupby(["method", "source", "regime", "K", "tau"]).agg(
            {c: ["mean", "std"] for c in ["base_rate", "AUROC", "AUPRC", "ECE", "Brier", "overconfidence"]})
        conf_summ.columns = [f"{a}_{b}" for a, b in conf_summ.columns]
        conf_summ = conf_summ.reset_index().merge(ece_ci, how="left", on=["method", "source", "regime", "K", "tau"])
        for name, df in [("summary_overall", overall), ("summary_by_sym", by_sym), ("gap", gap), ("pairwise", pw),
                         ("confidence_per_seed", conf), ("confidence_summary", conf_summ),
                         ("ece_tests", ece_diff)]:
            df.to_csv(self.out / f"{name}.csv", index=False, float_format="%.5g")
        self.fig_ar_vs_k(overall)
        self.fig_calibration(conf)

        pd.set_option("display.width", 220)
        for dom in DOMAINS:
            print(f"\nAR ({dom}), rows = source/regime, columns = K\n",
                  overall[overall.domain == dom].pivot_table(index=["source", "regime"], columns="K", values="AR")
                  .round(3).to_string())
        print("\nGap\n", gap.pivot_table(index=["source", "regime"], columns="K",
                                        values="gap_sim_minus_real").round(3).to_string())
        print("\nPairwise\n", pw[["family", "domain", "A", "B", "mean_diff_A_minus_B", "ci_low", "ci_high",
                                  "p_holm", "seeds_A_better"]].round(4).to_string(index=False))
        cs = conf_summ[conf_summ.tau == PRIMARY_TAU]
        print("\nConfidence (tau = 0.2)\n", cs[["method", "source", "regime", "K", "base_rate_mean", "AUROC_mean",
                                               "ECE_mean", "ECE_ci_low", "ECE_ci_high", "overconfidence_mean"]]
              .round(3).to_string(index=False))
        print("\nECE tests\n", ece_diff.round(4).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prep", action="store_true", help="evaluate source models on the few-shot pool first (GPU)")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--conf-boot", type=int, default=1000)
    a = p.parse_args()
    if a.prep:
        prep_rtrain()
    RQ2Analysis(a.boot, a.conf_boot).run()


if __name__ == "__main__":
    main()
