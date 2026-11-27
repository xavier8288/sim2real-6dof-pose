"""Feature-space domain shift: how far apart are synthetic and real inputs in the network's backbone features?

Paper: Section 4.5 and Fig. 7 (fig_domain_shift_pad.png). Study labels below use the code names:
"RQ2" = few-shot (paper RQ3), "RQ3" = depth noise (paper RQ2).

For selected runs, extract the global-pooled backbone features (1024-d = RGB stream 512 + depth stream 512, before
fusion) on the held-out synthetic set (val_pbr) and on the real test set, then measure per stream:
  * proxy A-distance PAD = 2 (1 - 2 err), err = balanced error of a linear (logistic) domain classifier under
    5-fold cross-validation grouped by image (Ben-David et al., 2010);
  * MMD^2 (unbiased, RBF kernel, median-heuristic bandwidth) between the two feature sets
    (Gretton et al., 2012).
Both are computed on an object-balanced subsample (per object min(n_sim, n_real) instances from each domain) so the
classifier cannot exploit different object frequencies. Features are standardised (fit on the pooled subsample).

Sanity check built in: frozen-backbone fine-tuning leaves the backbone unchanged, so its PAD must equal its source's.

Outputs: results/domain_shift/{shift.csv, fig_*.png}; features cached in results/domain_shift/features/ (git-ignored)
Usage (from Final/code): python analysis/domain_shift.py [--prep]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402
from posebench.viz import INK_2, SERIES, SPLIT_COLORS, apply_style  # noqa: E402

RUNS = FINAL_DIR / "results" / "runs"
OUT = FINAL_DIR / "results" / "domain_shift"
FEAT = OUT / "features"
DOMAINS = {"sim": "data/cache/val_pbr", "real": "data/cache/test_primesense"}
STREAMS = {"rgb": slice(0, 512), "depth": slice(512, 1024), "fused": slice(0, 1024)}
# (run, study, label): 17 models covering every lever (loss, noise, fine-tuning)
SELECTION = [
    ("rq1_quat_mse_s0", "RQ1", "quat_mse"), ("rq1_geodesic_s0", "RQ1", "geodesic"), ("rq1_pm_s0", "RQ1", "pm"),
    ("baseline_pm_sym_s0", "RQ1/RQ3", "clean (pm_sym)"), ("rq1_pm_sym_s1", "RQ3", "clean (pm_sym)"),
    ("rq1_pm_sym_s2", "RQ3", "clean (pm_sym)"),
    ("rq3_lowres_s0", "RQ3", "lowres"), ("rq3_gaussian_s0", "RQ3", "gaussian"), ("rq3_holes_s0", "RQ3", "holes"),
    ("rq3_flying_s0", "RQ3", "flying"),
    ("rq3_combined_s0", "RQ3", "combined"), ("rq3_combined_s1", "RQ3", "combined"),
    ("rq3_combined_s2", "RQ3", "combined"),
    ("rq2_clean_full_k5_s0", "RQ2", "clean + full K5"), ("rq2_clean_full_k50_s0", "RQ2", "clean + full K50"),
    ("rq2_clean_frozen_k50_s0", "RQ2", "clean + frozen K50"), ("rq2_combined_full_k50_s0", "RQ2", "combined + full K50"),
]


def prep() -> None:
    """GPU step: run each selected model on both domains and cache its 1024-d features (float16 .npz)."""
    from posebench.evaluate import Evaluator
    from posebench.models import RGBDPoseNet
    FEAT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    for run, _, _ in SELECTION:
        dst = FEAT / f"{run}.npz"
        if dst.is_file():
            continue
        d = RUNS / run
        cfg = yaml.safe_load(open(d / "config.yaml"))
        model = RGBDPoseNet(len(cfg["objects"]), pretrained=False, hidden=cfg["model"]["hidden"],
                            dropout=cfg["model"]["dropout"]).to(dev)
        model.load_state_dict(torch.load(d / "checkpoints" / "last.pt", map_location=dev)["model"])
        ev = Evaluator(cfg, dev)
        arrays = {}
        for dom, cache in DOMAINS.items():
            df, _, f = ev.run(model, cache, save_features=True)
            arrays[f"{dom}_feat"] = f.astype(np.float16)
            arrays[f"{dom}_index"] = df["index"].to_numpy()
            arrays[f"{dom}_obj"] = df["obj_id"].to_numpy()
        np.savez(dst, **arrays)
        print("features:", run, flush=True)


def balanced_subsample(obj_s: np.ndarray, obj_r: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Same number of instances per object in both domains, so the domain cannot be guessed from the object."""
    rng = np.random.default_rng(seed)
    si, ri = [], []
    for o in np.intersect1d(obj_s, obj_r):
        a, b = np.flatnonzero(obj_s == o), np.flatnonzero(obj_r == o)
        n = min(a.size, b.size)
        si.append(rng.choice(a, n, replace=False))
        ri.append(rng.choice(b, n, replace=False))
    return np.concatenate(si), np.concatenate(ri)


def image_groups(dom: str, index: np.ndarray) -> np.ndarray:
    """Image id per instance; cross-validation folds never split one image across train and test."""
    m = np.load(FINAL_DIR / DOMAINS[dom] / "meta.npz")
    return np.array([f"{dom}_{s}_{i}" for s, i in zip(m["scene_id"][index], m["im_id"][index])])


def pad(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Proxy A-distance from the cross-validated balanced error of an L2-regularised logistic domain classifier.
    err = 0.5 -> PAD = 0 (domains indistinguishable); err = 0 -> PAD = 2 (perfectly separable)."""
    pred = np.empty(y.size)
    for tr, te in GroupKFold(5).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict(sc.transform(X[te]))
    err = 0.5 * ((pred[y == 0] != 0).mean() + (pred[y == 1] != 1).mean())
    return float(2 * (1 - 2 * err))


def mmd2(X: np.ndarray, Y: np.ndarray, max_n: int = 1500, seed: int = 0) -> float:
    """Unbiased squared MMD with an RBF kernel; bandwidth = median pairwise squared distance (median heuristic).
    Diagonal terms are excluded from the within-domain averages, which makes the estimate unbiased."""
    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(max_n, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(max_n, len(Y)), replace=False)]
    Z = torch.as_tensor(np.concatenate([X, Y]), dtype=torch.float64)
    D = torch.cdist(Z, Z).pow(2)
    bw = D[D > 0].median()
    K = torch.exp(-D / bw)
    n, m = len(X), len(Y)
    kxx, kyy, kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float((kxx.sum() - kxx.diag().sum()) / (n * (n - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
                 - 2 * kxy.mean())


def measure() -> pd.DataFrame:
    """PAD and MMD^2 per stream (RGB, depth, fused) for every selected run, with its real/sim AR and gap."""
    rows = []
    for run, study, label in SELECTION:
        z = np.load(FEAT / f"{run}.npz")
        si, ri = balanced_subsample(z["sim_obj"], z["real_obj"])
        groups = np.concatenate([image_groups("sim", z["sim_index"][si]), image_groups("real", z["real_index"][ri])])
        y = np.r_[np.zeros(si.size), np.ones(ri.size)]
        m = json.load(open(RUNS / run / "metrics.json"))["overall"]["AR"]
        ms = json.load(open(RUNS / run / "metrics_sim.json"))["overall"]["AR"]
        row = {"run": run, "study": study, "label": label, "n_per_domain": int(si.size), "AR_real": m, "AR_sim": ms,
               "gap": ms - m}
        for s, sl in STREAMS.items():
            Xs = z["sim_feat"][si][:, sl].astype(np.float64)
            Xr = z["real_feat"][ri][:, sl].astype(np.float64)
            sc = StandardScaler().fit(np.concatenate([Xs, Xr]))
            row[f"PAD_{s}"] = pad(np.concatenate([Xs, Xr]), y, groups)
            row[f"MMD2_{s}"] = mmd2(sc.transform(Xs), sc.transform(Xr))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows)


def fig_pad(df: pd.DataFrame) -> None:
    """Paper Fig. 7. Left: PAD per stream (seeds of one label averaged). Right: PAD vs AR gap, one point per run."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    order = df.drop_duplicates("label").label.tolist()
    agg = df.groupby("label", sort=False)[["PAD_rgb", "PAD_depth", "MMD2_rgb", "MMD2_depth", "gap"]].mean().loc[order]
    y = np.arange(len(order))
    ax = axes[0]
    ax.barh(y - 0.18, agg.PAD_rgb, height=0.34, color=SERIES[0], label="RGB stream")
    ax.barh(y + 0.18, agg.PAD_depth, height=0.34, color=SERIES[1], label="Depth stream")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(0, 2)
    ax.set_xlabel("Proxy A-distance (0 = indistinguishable, 2 = separable)")
    ax.set_title("Domain separability per stream", loc="left")
    ax = axes[1]
    for s, c in (("depth", SERIES[1]), ("rgb", SERIES[0])):
        ax.scatter(df[f"PAD_{s}"], df.gap, color=c, s=22)
    for _, r in df.drop_duplicates("label").iterrows():
        ax.annotate(r.label, (r.PAD_depth, r.gap), xytext=(4, 2), textcoords="offset points", fontsize=7,
                    color=INK_2)
    ax.set_xlabel("Proxy A-distance")
    ax.set_ylabel("Sim − real AR gap")
    ax.set_title("Feature shift vs sim − real AR gap (one point per run)", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(OUT / "fig_domain_shift_pad.png")
    plt.close(fig)


def fig_tsne(runs: list[tuple[str, str]]) -> None:
    """t-SNE embedding for visual inspection only (not used for any quantitative claim)."""
    from sklearn.manifold import TSNE
    fig, axes = plt.subplots(len(runs), 2, figsize=(8.4, 4.0 * len(runs)))
    for i, (run, label) in enumerate(runs):
        z = np.load(FEAT / f"{run}.npz")
        si, ri = balanced_subsample(z["sim_obj"], z["real_obj"], seed=1)
        si, ri = si[: 700], ri[: 700]
        for j, s in enumerate(("rgb", "depth")):
            X = np.concatenate([z["sim_feat"][si][:, STREAMS[s]], z["real_feat"][ri][:, STREAMS[s]]]).astype(np.float64)
            E = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(StandardScaler().fit_transform(X))
            ax = axes[i, j]
            ax.scatter(E[: si.size, 0], E[: si.size, 1], s=4, alpha=0.6, color=SPLIT_COLORS["train_pbr"],
                       label="Synthetic (PBR)")
            ax.scatter(E[si.size:, 0], E[si.size:, 1], s=4, alpha=0.6, color=SPLIT_COLORS["test_primesense"],
                       label="Real (Primesense)")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label}: {s.upper() if s == 'rgb' else 'depth'} stream", loc="left", fontsize=10)
    axes[0, 0].legend(loc="best", markerscale=3)
    fig.suptitle("t-SNE of backbone features (object-balanced subsample)", x=0.01, y=1.0, ha="left",
                 fontweight="bold")
    fig.savefig(OUT / "fig_domain_shift_tsne.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prep", action="store_true")
    p.add_argument("--figs-only", action="store_true", help="re-render figures from shift.csv")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.prep:
        prep()
    apply_style()
    if a.figs_only:
        df = pd.read_csv(OUT / "shift.csv")
    else:
        df = measure()
        df.to_csv(OUT / "shift.csv", index=False, float_format="%.5g")
    fig_pad(df)
    fig_tsne([("baseline_pm_sym_s0", "Clean"), ("rq3_combined_s0", "Combined noise"),
              ("rq2_clean_full_k50_s0", "Clean + full FT K50")])
    pd.set_option("display.width", 220)
    print(df.drop(columns=["run"]).round(3).to_string(index=False))
    from scipy.stats import spearmanr
    for s in STREAMS:
        r = spearmanr(df[f"PAD_{s}"], df.gap)
        print(f"Spearman(PAD_{s}, gap) = {r.statistic:.2f} (p = {r.pvalue:.3g}, n = {len(df)} runs, not independent)")


if __name__ == "__main__":
    main()
