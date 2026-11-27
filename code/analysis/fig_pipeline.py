"""Figure 1: pipeline of the two-stream RGB-D pose estimator and where each experimental lever acts.

Boxes and arrows are drawn with matplotlib; the two input thumbnails are a real T-LESS test crop
taken from the preprocessed cache, so the figure can be regenerated from the repository.
Output: results/figures/fig_pipeline.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR  # noqa: E402
from posebench.viz import INK, INK_2, SERIES, SURFACE, apply_style  # noqa: E402

BOX_FILL = "#f1f0ec"
# one colour per experimental lever, using the PAPER numbering (RQ2 = depth noise, RQ3 = few-shot)
LEVER = {"RQ1": SERIES[0], "RQ2": SERIES[1], "RQ3": SERIES[2], "ICP": SERIES[6]}


class PipelineFigure:
    """Draws the pipeline on a single data-coordinate canvas (x: 0-17.1, y: 0-7)."""

    def __init__(self) -> None:
        apply_style()
        self.fig, self.ax = plt.subplots(figsize=(13.0, 5.6))
        self.ax.set_xlim(0, 17.1)
        self.ax.set_ylim(0, 7)
        self.ax.axis("off")

    # ----- primitives -------------------------------------------------------------------------
    def box(self, x, y, w, h, title, body="", edge=INK_2, dashed=False):
        """Rounded box at (x, y) of size (w, h) with a bold title and optional smaller body text."""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                         fc=BOX_FILL, ec=edge, lw=1.0, ls="--" if dashed else "-"))
        cx, cy = x + w / 2, y + h / 2
        if not body:
            self.ax.text(cx, cy, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
            return
        n_title = title.count("\n") + 1
        n_body = body.count("\n") + 1
        line = 0.27
        top = cy + (n_title * 0.3 + n_body * line + 0.08) / 2
        self.ax.text(cx, top, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK,
                     linespacing=1.1)
        self.ax.text(cx, top - n_title * 0.3 - 0.08, body, ha="center", va="top", fontsize=8, color=INK_2,
                     linespacing=1.3)

    def arrow(self, p, q, color=INK_2, dashed=False, rad=0.0):
        """Arrow from point p to point q; rad > 0 bends it."""
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.1,
                                          ls="--" if dashed else "-",
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))

    def segs(self, pts, color, dashed=True):
        """Polyline through pts (used for the scene-points rail to ICP)."""
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=1.0, ls="--" if dashed else "-")

    def tag(self, x, y, key, text):
        c = LEVER[key]
        self.ax.text(x, y, f" {key} ", ha="left", va="center", fontsize=8, fontweight="bold", color=SURFACE,
                     bbox=dict(boxstyle="round,pad=0.25", fc=c, ec=c))
        self.ax.text(x + 0.7, y, text, ha="left", va="center", fontsize=8, color=c)

    def thumb(self, img, x, y, w, h, cmap=None, title=""):
        self.ax.imshow(img, extent=(x, x + w, y, y + h), cmap=cmap, zorder=3, interpolation="nearest")
        self.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK_2, lw=0.8, zorder=4))
        self.ax.text(x + w / 2, y + h + 0.12, title, ha="center", va="bottom", fontsize=8.5, color=INK)

    # ----- content ----------------------------------------------------------------------------
    @staticmethod
    def example_crop():
        cache = FINAL_DIR / "data" / "cache" / "test_primesense"
        rgb = np.load(cache / "rgb.npy", mmap_mode="r")
        depth = np.load(cache / "depth.npy", mmap_mode="r")
        meta = np.load(cache / "meta.npz")
        idx = int(np.flatnonzero(meta["visib_fract"] > 0.8)[0])
        d = depth[idx].astype(np.float32) * 0.1  # cached in 0.1 mm units
        return np.asarray(rgb[idx]), np.ma.masked_where(d <= 0, d)

    def draw(self) -> plt.Figure:
        rgb, d = self.example_crop()
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#e34948")
        self.thumb(rgb, 0.2, 4.1, 1.5, 1.5, title="RGB crop")
        self.thumb(d, 0.2, 1.6, 1.5, 1.5, cmap=cmap, title="Depth crop")

        # depth pre-processing and backbones
        self.box(2.15, 1.55, 2.65, 1.6, "Depth input", "(d − d_ref) / 100 mm,\nclipped to ±3,\n+ validity mask")
        self.arrow((1.75, 2.35), (2.15, 2.35))
        self.box(5.2, 4.25, 2.2, 1.2, "ResNet-18", "RGB stream")
        self.box(5.2, 1.75, 2.2, 1.2, "ResNet-18", "depth stream")
        self.arrow((1.75, 4.85), (5.2, 4.85))
        self.arrow((4.8, 2.35), (5.2, 2.35))
        # fusion and head
        self.box(7.9, 2.75, 1.9, 1.5, "Fusion MLP", "concat 512 + 512\n→ 512")
        self.arrow((7.4, 4.85), (7.9, 3.85), rad=-0.15)
        self.arrow((7.4, 2.35), (7.9, 3.15), rad=0.15)
        self.box(10.25, 2.75, 1.6, 1.5, "Per-object\nhead", "10 outputs")
        self.arrow((9.8, 3.5), (10.25, 3.5))
        # outputs
        self.box(12.35, 4.35, 2.2, 1.0, "6D rotation", "allocentric → R_ego")
        self.box(12.35, 3.0, 2.2, 1.0, "Translation", "Δu, Δv, Δz → t")
        self.box(12.35, 1.65, 2.2, 1.0, "Log-scale s", "confidence c = −s")
        for yy in (4.85, 3.5, 2.15):
            self.arrow((11.85, 3.5), (12.35, yy))
        # ICP and failure score
        ic = LEVER["ICP"]
        self.box(15.05, 3.3, 1.95, 1.9, "ICP (optional)", "trimmed point-\nto-point, k iters\n→ refined pose",
                 edge=ic, dashed=True)
        self.arrow((14.55, 4.85), (15.05, 4.7), color=ic)
        self.arrow((14.55, 3.5), (15.05, 3.75), color=ic)
        self.box(15.05, 1.4, 1.6, 1.5, "Failure\nscore", "c, fitness,\nor both")
        self.arrow((14.55, 2.15), (15.05, 2.15))
        self.arrow((15.85, 3.3), (15.85, 2.9), color=ic)
        self.ax.text(15.78, 3.1, "fitness", fontsize=7.5, color=ic, ha="right", va="center")
        # scene points: depth crop -> bottom rail -> ICP
        self.segs([(0.95, 1.6), (0.95, 0.85), (16.85, 0.85), (16.85, 3.15)], ic)
        self.arrow((16.85, 3.1), (16.85, 3.32), color=ic)
        self.ax.text(8.9, 0.92, "scene points back-projected from the same depth crop", fontsize=7.5,
                     color=ic, ha="center", va="bottom")

        # experimental levers, each placed at the component it changes
        r1, r2, r3 = LEVER["RQ1"], LEVER["RQ2"], LEVER["RQ3"]
        self.tag(0.2, 6.6, "RQ2", "inject sensor artefacts into synthetic depth (training only)")
        self.segs([(2.5, 6.4), (2.5, 3.55), (3.45, 3.55)], r2)
        self.arrow((3.45, 3.6), (3.45, 3.15), color=r2, dashed=True)
        self.tag(11.6, 6.6, "RQ1", "rotation loss (4 variants)")
        self.arrow((13.45, 6.4), (13.45, 5.37), color=r1, dashed=True)
        self.tag(5.2, 6.05, "RQ3", "fine-tune these weights with K ≤ 50 real frames per object")
        self.segs([(5.2, 5.75), (11.85, 5.75)], r3, dashed=False)
        for xx in (5.2, 11.85):
            self.segs([(xx, 5.75), (xx, 5.6)], r3, dashed=False)
        self.ax.text(13.45, 1.52, "RQ3 alt.: recalibrate c only", fontsize=7.5, color=r3,
                     ha="center", va="top")
        self.ax.text(0.2, 0.3, "Losses: rotation (varies, RQ1) + 10(|Δx| + |Δy|) + |Δz| + 0.1 · Laplace NLL on "
                     "the detached symmetry-aware point error.   Test crops: ground-truth visible box enlarged 1.5×.",
                     fontsize=7.8, color=INK_2, ha="left", va="center")
        return self.fig


def main() -> None:
    out = FINAL_DIR / "results" / "figures" / "fig_pipeline.png"
    fig = PipelineFigure().draw()
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
