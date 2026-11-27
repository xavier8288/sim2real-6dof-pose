"""Figure: synthetic depth crops under each injected artifact mode, next to real Primesense crops (paper Fig. 2).

Rows = examples; columns = RGB | PBR clean depth | +lowres | +gaussian | +holes | +flying | combined | real depth (same object).
Output: results/figures/fig_noise_examples.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402
from posebench.data.depth_noise import DepthNoiseConfig, DepthNoiseInjector  # noqa: E402
from posebench.viz import apply_style  # noqa: E402


def load(cache: Path):
    """(rgb, depth, mask, obj_id, visib_fract) arrays of a crop cache (images memory-mapped)."""
    meta = np.load(cache / "meta.npz")
    return (np.load(cache / "rgb.npy", mmap_mode="r"), np.load(cache / "depth.npy", mmap_mode="r"),
            np.load(cache / "mask.npy", mmap_mode="r"), meta["obj_id"], meta["visib_fract"])


def main(n_rows: int = 4, seed: int = 3) -> None:
    apply_style()
    rng = np.random.default_rng(seed)
    pbr = load(FINAL_DIR / "data" / "cache" / "train_pbr")
    real = load(FINAL_DIR / "data" / "cache" / "test_primesense")
    modes = {"+ low-res": ["lowres"], "+ Gaussian": ["gaussian"], "+ holes": ["holes"], "+ flying pixels": ["flying"],
             "combined": ["lowres", "gaussian", "holes", "flying"]}
    # p_apply = 1 so that every panel shows its artefact (training applies each mode with probability 0.8)
    injectors = {k: DepthNoiseInjector(DepthNoiseConfig.from_dict({"modes": v, "p_apply": 1.0}, FINAL_DIR))
                 for k, v in modes.items()}
    cand = np.flatnonzero(pbr[4] > 0.6)  # mostly visible synthetic crops, so the object shape is recognisable
    picks = rng.choice(cand, n_rows, replace=False)
    cols = ["RGB (synthetic)", "Synthetic depth"] + list(modes) + ["Real depth, same object"]
    fig, axes = plt.subplots(n_rows, len(cols), figsize=(1.9 * len(cols), 1.95 * n_rows), layout="constrained")
    for r, j in enumerate(picks):
        d = pbr[1][j].astype(np.float32) * 0.1  # cache stores depth in 0.1 mm units
        m = pbr[2][j].astype(bool)
        # colour range per row from the object's own depth, so background does not wash out the object
        lo, hi = np.percentile(d[m], 1) - 40, np.percentile(d[m], 99) + 60
        real_idx = rng.choice(np.flatnonzero((real[3] == pbr[3][j]) & (real[4] > 0.6)))
        dr = real[1][real_idx].astype(np.float32) * 0.1
        mr = real[2][real_idx].astype(bool)
        lor, hir = np.percentile(dr[mr & (dr > 0)], 1) - 40, np.percentile(dr[mr & (dr > 0)], 99) + 60
        panels = [pbr[0][j], d] + [injectors[k](d, m, np.random.default_rng([seed, r, i]))
                                   for i, k in enumerate(modes)] + [dr]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(img)
            else:
                rng_lo, rng_hi = (lor, hir) if c == len(cols) - 1 else (lo, hi)
                shown = np.ma.masked_where(img <= 0, img)
                cmap = plt.get_cmap("viridis").copy()
                cmap.set_bad("#e34948")  # missing depth drawn in red
                ax.imshow(shown, cmap=cmap, vmin=rng_lo, vmax=rng_hi)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=8.5, fontweight="bold")
        axes[r, 0].set_ylabel(f"obj {pbr[3][j]}", fontsize=8.5)
    fig.suptitle("Depth-artifact injection on synthetic crops (red = missing depth)", fontweight="bold")
    out = FINAL_DIR / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_noise_examples.png")
    print(out / "fig_noise_examples.png")


if __name__ == "__main__":
    main()
