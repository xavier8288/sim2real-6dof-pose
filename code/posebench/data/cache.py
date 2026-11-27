"""Build a crop cache for one split: memory-mapped .npy arrays + a metadata .npz.

Layout of <out_dir>/:
  rgb.npy    uint8  (N, S, S, 3)
  depth.npy  uint16 (N, S, S)   depth in 0.1 mm units (0 = missing)
  mask.npy   uint8  (N, S, S)   visible-mask crop (used only by the depth-noise injector, never as model input)
  meta.npz   obj_id, scene_id, im_id, inst_idx, R (N,3,3), t (N,3), K (N,3,3), box (N,3), visib_fract, img_w

Usage:
  python -m posebench.data.cache --split train_pbr --objects 1 4 18 20 21 27 --max-per-obj 6000 --jitter --scenes 0-44
  python -m posebench.data.cache --split train_pbr --objects ... --max-per-obj 350 --scenes 45-49 --out ../data/cache/val_pbr
      (held-out synthetic scenes, used to measure sim-domain accuracy)
  python -m posebench.data.cache --split train_primesense --objects ... --max-per-obj 300 --jitter
  python -m posebench.data.cache --split test_primesense --objects ... --bop19
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .bop_dataset import BopDataset, BopScene
from .crops import crop_box_from_bbox, crop_image

# Depth is stored as uint16 in 0.1 mm steps: max 6.5 m, and 0.1 mm quantisation is far below sensor noise.
DEPTH_UNIT_MM = 0.1


def _collect(ds: BopDataset, split: str, objects: set[int], min_visib: float, bop19: bool,
             scenes: set[int] | None = None) -> list[tuple]:
    """List of (scene_dir, im_id, inst_idx, obj_id) candidates.

    Keeps instances of the requested objects with visible fraction >= min_visib (0.1 in the paper). With bop19,
    only the images listed in the official BOP'19 test targets are used.
    """
    allowed = None
    if bop19:
        allowed = {(t["scene_id"], t["im_id"]) for t in ds.test_targets()}
    items = []
    for sc in ds.scenes(split):
        if scenes is not None and sc.scene_id not in scenes:
            continue
        for im in sc.im_ids:
            if allowed is not None and (sc.scene_id, im) not in allowed:
                continue
            for idx, (g, info) in enumerate(zip(sc._gt[im], sc._gt_info[im])):
                if g["obj_id"] in objects and info["visib_fract"] >= min_visib and info["px_count_visib"] > 0:
                    items.append((str(sc.scene_dir), im, idx, int(g["obj_id"])))
    return items


def _process_frame(args) -> list[dict]:
    """Worker: read one frame once and crop every selected instance in it (RGB, depth, visible mask)."""
    scene_dir, im, insts, out_size, jitter, seed = args
    sc = BopScene(Path(scene_dir))
    # seeding by (seed, scene, image) makes the box jitter reproducible regardless of worker scheduling
    rng = np.random.default_rng([seed, sc.scene_id, im])
    rgb = sc.rgb(im)
    depth = np.round(sc.depth_mm(im) / DEPTH_UNIT_MM).clip(0, 65535).astype(np.uint16)
    anns = sc.annotations(im)
    K = sc.K(im)
    out = []
    for idx in insts:
        a = anns[idx]
        # crop = visible bounding box enlarged 1.5x; with --jitter (training caches only) the box is randomly
        # shifted/scaled to simulate an imperfect detector. Test caches use the exact ground-truth box.
        box = crop_box_from_bbox(a.bbox_visib, 1.5, rng if jitter else None, shift_frac=0.1, scale_jitter=0.15)
        mask = sc.mask(im, idx, visible=True).astype(np.uint8)
        out.append({
            "rgb": crop_image(rgb, box, out_size, cv2.INTER_LINEAR),
            # nearest-neighbour for depth and mask: bilinear would invent depths between surfaces and holes
            "depth": crop_image(depth, box, out_size, cv2.INTER_NEAREST),
            "mask": crop_image(mask, box, out_size, cv2.INTER_NEAREST),
            "obj_id": a.obj_id, "scene_id": sc.scene_id, "im_id": im, "inst_idx": idx,
            "R": a.R, "t": a.t, "K": K, "box": box, "visib_fract": a.visib_fract, "img_w": rgb.shape[1],
        })
    return out


def build_cache(root: Path, split: str, objects: list[int], out_dir: Path, out_size: int = 128,
                max_per_obj: int = 0, min_visib: float = 0.1, jitter: bool = False, bop19: bool = False,
                seed: int = 0, workers: int = 8, scenes: list[int] | None = None) -> int:
    """Build the cache in out_dir and return the number of crops written."""
    ds = BopDataset(root)
    items = _collect(ds, split, set(objects), min_visib, bop19, set(scenes) if scenes else None)
    rng = np.random.default_rng(seed)
    if max_per_obj > 0:  # random per-object subsample (deterministic in seed), kept in file order
        by_obj = defaultdict(list)
        for it in items:
            by_obj[it[3]].append(it)
        items = []
        for o in sorted(by_obj):
            sel = rng.permutation(len(by_obj[o]))[:max_per_obj]
            items += [by_obj[o][i] for i in sorted(sel)]
    # group instances by frame so that each image is decoded only once
    frames = defaultdict(list)
    for scene_dir, im, idx, _ in items:
        frames[(scene_dir, im)].append(idx)
    n = len(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    # memory-mapped .npy files: written incrementally here, and later read lazily by the DataLoader workers
    rgb_mm = np.lib.format.open_memmap(out_dir / "rgb.npy", "w+", np.uint8, (n, out_size, out_size, 3))
    dep_mm = np.lib.format.open_memmap(out_dir / "depth.npy", "w+", np.uint16, (n, out_size, out_size))
    msk_mm = np.lib.format.open_memmap(out_dir / "mask.npy", "w+", np.uint8, (n, out_size, out_size))
    meta = defaultdict(list)
    jobs = [(sd, im, idxs, out_size, jitter, seed) for (sd, im), idxs in sorted(frames.items())]
    i = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for recs in tqdm(ex.map(_process_frame, jobs, chunksize=8), total=len(jobs), desc=f"cache {split}"):
            for r in recs:
                rgb_mm[i], dep_mm[i], msk_mm[i] = r.pop("rgb"), r.pop("depth"), r.pop("mask")
                for k, v in r.items():
                    meta[k].append(v)
                i += 1
    assert i == n, (i, n)
    rgb_mm.flush(), dep_mm.flush(), msk_mm.flush()
    np.savez(out_dir / "meta.npz", **{k: np.asarray(v) for k, v in meta.items()})
    with open(out_dir / "info.json", "w") as f:
        json.dump({"split": split, "objects": objects, "n": n, "out_size": out_size, "max_per_obj": max_per_obj,
                   "min_visib": min_visib, "jitter": jitter, "bop19": bop19, "seed": seed,
                   "depth_unit_mm": DEPTH_UNIT_MM, "scenes": scenes}, f, indent=1)
    return n


def main() -> None:
    final = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=final / "data" / "tless")
    p.add_argument("--split", required=True)
    p.add_argument("--objects", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--max-per-obj", type=int, default=0)
    p.add_argument("--min-visib", type=float, default=0.1)
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--bop19", action="store_true", help="restrict to BOP'19 test target images")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--scenes", default=None, help="scene-id range 'a-b' (inclusive) to restrict to")
    a = p.parse_args()
    scenes = None
    if a.scenes:
        lo, hi = (int(x) for x in a.scenes.split("-"))
        scenes = list(range(lo, hi + 1))
    out = a.out or final / "data" / "cache" / a.split
    n = build_cache(a.root, a.split, a.objects, out, a.size, a.max_per_obj, a.min_visib, a.jitter, a.bop19,
                    a.seed, a.workers, scenes)
    print(f"wrote {n} crops to {out}")


if __name__ == "__main__":
    main()
