"""Exploratory data analysis of T-LESS (BOP format) for the sim-to-real study.

Produces, under results/eda/:
  object_table.csv            per-object diameter, symmetry class, test/train counts, visibility stats
  instance_stats_<split>.csv  per-instance visibility and depth-artifact statistics (sampled)
  fig_test_instances.png      BOP'19 test targets per object, colored by symmetry class
  fig_visibility.png          visib_fract distribution per split
  fig_depth_artifacts.png     depth hole ratio and depth-outlier ratio (boundary vs interior) per split
  fig_gt_overlay_<split>.png  projected model points on random frames (annotation sanity check)
  summary.json                headline numbers quoted in the paper

Depth-artifact definitions (computed inside the visible GT mask of each instance):
  hole_ratio      fraction of mask pixels with depth == 0 (sensor dropout / "black holes").
  outlier_ratio   fraction of valid-depth mask pixels whose depth lies outside the physically possible
                  interval [t_z - r - tol, t_z + r + tol], with r = diameter / 2. Measured separately on the
                  boundary band (proxy for flying pixels) and on the interior.

Usage:
  python analysis/eda_tless.py --root ../data/tless --out ../results/eda [--max-frames 300]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.data.bop_dataset import BopDataset, project_points  # noqa: E402
from posebench.viz import (INK_2, SPLIT_COLORS, SPLIT_LABELS, SYM_COLORS, apply_style)  # noqa: E402

# tolerance added to the object radius when deciding that a depth value cannot belong to the object
DEPTH_TOL_MM = 15.0
# width of the mask boundary band (pixels removed by eroding the mask with a 7x7 kernel)
BOUNDARY_PX = 3


class TlessEDA:
    """Runs the full exploratory analysis (paper Section 3.4) over the available T-LESS splits.

    Note: statistics cover all 30 objects (the analysis predates the choice of the six study objects).
    """

    def __init__(self, root: Path, out: Path, max_frames: int, seed: int = 0):
        self.ds = BopDataset(root)
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.max_frames = max_frames
        self.rng = random.Random(seed)
        self.splits = [s for s in ("test_primesense", "train_primesense", "train_pbr") if (root / s).is_dir()]
        self.models = {i: self.ds.object_model(i) for i in self.ds.obj_ids}

    # ---------------------------------------------------------------- structure check
    def verify_structure(self) -> dict:
        """Check the BOP folder layout (rgb/, depth/, mask_visib/ per scene) and count frames and instances."""
        report = {}
        for split in self.splits:
            scenes = list(self.ds.scenes(split))
            n_frames = n_inst = 0
            missing = []
            for sc in scenes:
                for sub in ("rgb", "depth", "mask_visib"):
                    if not (sc.scene_dir / sub).is_dir():
                        missing.append(f"{sc.scene_id}/{sub}")
                n_frames += len(sc.im_ids)
                n_inst += sum(len(v) for v in sc._gt.values())
            report[split] = {"scenes": len(scenes), "frames": n_frames, "instances": n_inst, "missing_dirs": missing}
        return report

    # ---------------------------------------------------------------- per-instance statistics
    def instance_stats(self, split: str) -> pd.DataFrame:
        """Per-instance depth statistics on max_frames randomly sampled frames (seeded) of one split.

        Instances with < 50 visible pixels are skipped. The paper's mean/median hole ratios are the mean/median
        of the per-instance `hole_ratio` column (see run()), so they are averages over instances, not pixels.
        """
        frames = [(sc, im) for sc in self.ds.scenes(split) for im in sc.im_ids]
        self.rng.shuffle(frames)
        frames = frames[: self.max_frames]
        kernel = np.ones((2 * BOUNDARY_PX + 1, 2 * BOUNDARY_PX + 1), np.uint8)
        rows = []
        for sc, im in frames:
            depth = sc.depth_mm(im)
            for ann in sc.annotations(im):
                if ann.px_count_visib < 50:
                    continue
                m = sc.mask(im, ann.inst_idx, visible=True)
                interior = cv2.erode(m.astype(np.uint8), kernel).astype(bool)
                boundary = m & ~interior
                d = depth[m]
                valid = d > 0  # the sensor writes 0 where it has no measurement
                r = self.models[ann.obj_id].diameter / 2.0
                # any surface point of the object lies within one radius of its centre depth t_z
                lo, hi = ann.t[2] - r - DEPTH_TOL_MM, ann.t[2] + r + DEPTH_TOL_MM

                def outlier(region: np.ndarray) -> float:
                    v = depth[region]
                    v = v[v > 0]
                    return float(np.mean((v < lo) | (v > hi))) if v.size else np.nan

                rows.append({
                    "split": split, "scene_id": sc.scene_id, "im_id": im, "obj_id": ann.obj_id,
                    "visib_fract": ann.visib_fract, "px_visib": int(m.sum()), "z_mm": ann.t[2],
                    "hole_ratio": float(1.0 - valid.mean()),
                    "outlier_boundary": outlier(boundary), "outlier_interior": outlier(interior),
                })
        df = pd.DataFrame(rows)
        df.to_csv(self.out / f"instance_stats_{split}.csv", index=False)
        return df

    def all_visibility(self, split: str) -> pd.DataFrame:
        """visib_fract for every annotated instance (cheap: JSON only)."""
        rows = [{"split": split, "obj_id": int(g["obj_id"]), "visib_fract": float(i["visib_fract"])}
                for sc in self.ds.scenes(split) for k in sc.im_ids
                for g, i in zip(sc._gt[k], sc._gt_info[k])]
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- object table
    def object_table(self, vis: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """One row per object: size, symmetry class, BOP'19 test count, per-split counts and visibility.
        Used to choose the object subset (paper Section 3.3)."""
        targets = Counter()
        for t in self.ds.test_targets():
            targets[t["obj_id"]] += t["inst_count"]
        rows = []
        for i, mdl in self.models.items():
            row = {"obj_id": i, "diameter_mm": round(mdl.diameter, 1), "symmetry": mdl.symmetry_class,
                   "n_sym_transforms": len(mdl.symmetry_transforms()), "test_targets_bop19": targets.get(i, 0)}
            for split, df in vis.items():
                sub = df[df.obj_id == i]
                row[f"n_{split}"] = len(sub)
                row[f"visib_mean_{split}"] = round(sub.visib_fract.mean(), 3) if len(sub) else np.nan
                row[f"occluded_frac_{split}"] = round((sub.visib_fract < 0.5).mean(), 3) if len(sub) else np.nan
            rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(self.out / "object_table.csv", index=False)
        return table

    # ---------------------------------------------------------------- figures
    def fig_test_instances(self, table: pd.DataFrame) -> None:
        fig, ax = plt.subplots(figsize=(10, 3.4))
        colors = [SYM_COLORS[s] for s in table.symmetry]
        ax.bar(table.obj_id, table.test_targets_bop19, color=colors, width=0.8)
        ax.set_xticks(table.obj_id)
        ax.set_xlabel("T-LESS object id")
        ax.set_ylabel("BOP'19 test instances")
        ax.set_title("Real test instances per object, by symmetry class")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SYM_COLORS.values()]
        ax.legend(handles, [f"{k} symmetry" for k in SYM_COLORS], loc="upper right", ncol=3)
        fig.savefig(self.out / "fig_test_instances.png")
        plt.close(fig)

    def fig_visibility(self, vis: dict[str, pd.DataFrame]) -> None:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        bins = np.linspace(0, 1, 21)
        for split, df in vis.items():
            ax.hist(df.visib_fract, bins=bins, density=True, histtype="step", linewidth=2,
                    color=SPLIT_COLORS[split], label=f"{SPLIT_LABELS[split]} (n={len(df):,})")
        ax.set_xlabel("Visible fraction of object (visib_fract)")
        ax.set_ylabel("Density")
        ax.set_title("Occlusion distribution: synthetic vs real")
        ax.legend(loc="upper left")
        fig.savefig(self.out / "fig_visibility.png")
        plt.close(fig)

    def fig_depth_artifacts(self, stats: dict[str, pd.DataFrame]) -> None:
        metrics = [("hole_ratio", "Missing depth (holes)"),
                   ("outlier_boundary", "Depth outliers, mask boundary"),
                   ("outlier_interior", "Depth outliers, mask interior")]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
        splits = list(stats.keys())
        for ax, (col, title) in zip(axes, metrics):
            data = [stats[s][col].dropna().values for s in splits]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                            medianprops={"color": INK_2, "linewidth": 1.5})
            for patch, s in zip(bp["boxes"], splits):
                patch.set_facecolor(SPLIT_COLORS[s])
                patch.set_alpha(0.85)
            means = [d.mean() if len(d) else np.nan for d in data]
            for x, mu in enumerate(means, start=1):
                ax.annotate(f"mean {mu:.1%}", (x, 1.0), xycoords=("data", "axes fraction"),
                            ha="center", va="bottom", fontsize=8, color=INK_2)
            ax.set_xticks(range(1, len(splits) + 1), [SPLIT_LABELS[s].replace(" (", "\n(") for s in splits],
                          fontsize=8)
            ax.set_title(title, pad=16)
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=None))
        fig.suptitle("Per-instance depth artifacts inside the visible object mask", y=1.06,
                     fontweight="bold")
        fig.savefig(self.out / "fig_depth_artifacts.png")
        plt.close(fig)

    def fig_gt_overlay(self, split: str, n: int = 6) -> None:
        """Sanity check: model points projected with the GT pose should cover the objects in the image."""
        scenes = list(self.ds.scenes(split))
        fig, axes = plt.subplots(2, n // 2, figsize=(3.2 * n // 2, 5.6), layout="constrained")
        for ax in axes.ravel():
            sc = self.rng.choice(scenes)
            im = self.rng.choice(sc.im_ids)
            rgb = sc.rgb(im)
            K = sc.K(im)
            anns = sc.annotations(im)
            for j, ann in enumerate(anns):
                pts = self.models[ann.obj_id].points
                pts = pts[self.rng.sample(range(len(pts)), min(400, len(pts)))]
                uv = project_points(pts, ann.R, ann.t, K)
                ax.scatter(uv[:, 0], uv[:, 1], s=0.6, color=SYM_COLORS[self.models[ann.obj_id].symmetry_class],
                           alpha=0.8, linewidths=0)
            ax.imshow(rgb)
            ax.set_title(f"scene {sc.scene_id} / im {im} ({len(anns)} obj)", fontsize=8, fontweight="normal")
            ax.axis("off")
        fig.suptitle(f"GT pose sanity check: projected model points, {SPLIT_LABELS[split]}", fontweight="bold")
        fig.savefig(self.out / f"fig_gt_overlay_{split}.png")
        plt.close(fig)

    # ---------------------------------------------------------------- driver
    def run(self) -> None:
        apply_style()
        structure = self.verify_structure()
        print(json.dumps(structure, indent=1))
        vis = {s: self.all_visibility(s) for s in self.splits}
        table = self.object_table(vis)
        stats = {}
        for s in self.splits:
            print(f"depth statistics for {s} ...")
            stats[s] = self.instance_stats(s)
        self.fig_test_instances(table)
        self.fig_visibility(vis)
        self.fig_depth_artifacts(stats)
        for s in self.splits:
            self.fig_gt_overlay(s)

        summary = {"structure": structure, "splits": self.splits,
                   "symmetry_class_counts": table.symmetry.value_counts().to_dict(),
                   "depth_artifacts": {s: {c: {"mean": float(df[c].mean()), "median": float(df[c].median())}
                                           for c in ("hole_ratio", "outlier_boundary", "outlier_interior")}
                                       for s, df in stats.items()},
                   "visibility": {s: {"mean": float(df.visib_fract.mean()),
                                      "frac_below_0.5": float((df.visib_fract < 0.5).mean())}
                                  for s, df in vis.items()}}
        with open(self.out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(table.to_string(index=False))
        print(json.dumps({k: summary[k] for k in ("depth_artifacts", "visibility")}, indent=1))


def main() -> None:
    here = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=here / "data" / "tless")
    p.add_argument("--out", type=Path, default=here / "results" / "eda")
    p.add_argument("--max-frames", type=int, default=300, help="frames sampled per split for depth statistics")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    TlessEDA(a.root, a.out, a.max_frames, a.seed).run()


if __name__ == "__main__":
    main()
