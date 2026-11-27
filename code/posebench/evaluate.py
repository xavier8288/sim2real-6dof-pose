"""Evaluate a trained run on a crop cache (default: real BOP'19 test subset).

Writes into the run directory:
  per_instance[_<tag>].csv   one row per test instance: errors, confidence, visibility, object, symmetry class
  metrics[_<tag>].json       AR / AR_MSSD / AR_MSPD / ADD(-S) overall, per symmetry class, per object, per
                             visibility bin
  features[_<tag>].npz       (optional) fused backbone features for domain-shift analysis

Usage:
  python -m posebench.evaluate --run ../results/runs/<name> [--cache data/cache/train_pbr --tag sim --limit 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .config import resolve
from .data.bop_dataset import BopDataset
from .data.torch_dataset import CropDataset
from .geometry import allo_to_ego, decode_translation
from .metrics import pose_errors, recall_table
from .models import RGBDPoseNet
from .objects import ObjectBank

# visible-fraction bins for the occlusion breakdown (paper Fig. 3); 1.01 so that fully visible (1.0) is included
VISIB_BINS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.01]


class Evaluator:
    """Runs a model over a crop cache and computes per-instance pose errors and AR summaries."""

    def __init__(self, cfg: dict, device: torch.device):
        self.cfg = cfg
        self.device = device
        ds = BopDataset(resolve(cfg["data"]["root"]))
        ev = cfg["eval"]
        # metrics use every mesh vertex and a fine symmetry discretisation (1 degree), unlike the losses
        self.full = ObjectBank.build(ds, cfg["objects"], 0, ev["metric_sym_steps"]).to(device)
        self.sampled = ObjectBank.build(ds, cfg["objects"], ev["metric_points"], 1).to(device)

    @torch.no_grad()
    def run(self, model: torch.nn.Module, cache: str | Path, limit: int | None = None,
            save_features: bool = False, indices: np.ndarray | None = None) -> tuple[pd.DataFrame, dict, np.ndarray | None]:
        bank = self.full
        dset = CropDataset(resolve(cache), bank.index, indices=indices, train=False, seed=self.cfg["seed"])
        # optional random subset (seeded) for quick evaluations
        if limit and limit < len(dset):
            rng = np.random.default_rng(self.cfg["seed"])
            dset.indices = np.sort(rng.choice(dset.indices, limit, replace=False))
        loader = DataLoader(dset, batch_size=self.cfg["eval"]["batch_size"], shuffle=False,
                            num_workers=min(4, self.cfg["train"]["workers"]), pin_memory=True)
        model.eval()
        rows, feats = [], []
        self.last_poses = {"index": [], "R": [], "t": []}  # predicted ego poses of the last run (e.g. for ICP)
        for b in loader:
            b = {k: v.to(self.device, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg["train"]["amp"]):
                out = model(b["rgb"], b["depth"], b["obj_idx"], return_features=save_features)
            # decode network outputs to a camera-frame pose: translation first, since the allocentric -> camera
            # rotation conversion depends on the viewing ray through the predicted centre
            t_e = decode_translation(out["trans"], b["K"], b["box"], b["d_ref"])
            R_e = allo_to_ego(out["R_allo"], t_e)
            err = pose_errors(R_e, t_e, b["R"], b["t"], b["K"], b["obj_idx"], self.full, self.sampled)
            self.last_poses["index"].append(b["index"].cpu().numpy())
            self.last_poses["R"].append(R_e.float().cpu().numpy())
            self.last_poses["t"].append(t_e.float().cpu().numpy())
            oi = b["obj_idx"].cpu().numpy()
            rows.append(pd.DataFrame({
                "index": b["index"].cpu().numpy(),
                "obj_id": np.asarray(bank.obj_ids)[oi],
                "sym_class": np.asarray(bank.sym_class)[oi],
                "diameter": bank.diameters[b["obj_idx"]].cpu().numpy(),
                "img_w": b["img_w"].cpu().numpy(), "visib": b["visib"].cpu().numpy(),
                # confidence = minus the predicted log error scale (higher = expects a smaller error)
                "confidence": (-out["log_scale"]).float().cpu().numpy(),
                **{k: v.float().cpu().numpy() for k, v in err.items()},
            }))
            if save_features:
                feats.append(out["features"].float().cpu().numpy())
        df = pd.concat(rows, ignore_index=True)
        self.last_poses = {k: np.concatenate(v) for k, v in self.last_poses.items()}
        df["visib_bin"] = pd.cut(df.visib, VISIB_BINS, right=False).astype(str)
        metrics = {
            "overall": recall_table(df).iloc[0].to_dict(),
            "by_sym_class": recall_table(df, "sym_class").to_dict(orient="records"),
            "by_object": recall_table(df, "obj_id").to_dict(orient="records"),
            "by_visib": recall_table(df, "visib_bin").to_dict(orient="records"),
        }
        return df, metrics, (np.concatenate(feats) if feats else None)


def evaluate_run(run_dir: Path, cache: str | None = None, tag: str = "", limit: int | None = None,
                 save_features: bool | None = None, model: torch.nn.Module | None = None,
                 indices: np.ndarray | None = None) -> dict:
    """Evaluate a run (its saved checkpoint, or an in-memory model) and write per_instance/metrics files.

    tag distinguishes outputs on other caches, e.g. tag="sim" for the held-out synthetic set.
    """
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model is None:
        model = RGBDPoseNet(len(cfg["objects"]), pretrained=False, hidden=cfg["model"]["hidden"],
                            dropout=cfg["model"]["dropout"]).to(device)
        model.load_state_dict(torch.load(run_dir / "checkpoints" / "last.pt", map_location=device)["model"])
    sf = cfg["eval"]["save_features"] if save_features is None else save_features
    df, metrics, feats = Evaluator(cfg, device).run(model, cache or cfg["data"]["test_cache"], limit, sf, indices)
    suffix = f"_{tag}" if tag else ""
    df.to_csv(run_dir / f"per_instance{suffix}.csv", index=False)
    with open(run_dir / f"metrics{suffix}.json", "w") as f:
        json.dump(metrics, f, indent=1, default=float)
    if feats is not None:
        np.savez_compressed(run_dir / f"features{suffix}.npz", features=feats, index=df["index"].to_numpy(),
                            obj_id=df["obj_id"].to_numpy())
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cache", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--features", action="store_true")
    a = p.parse_args()
    m = evaluate_run(a.run, a.cache, a.tag, a.limit, a.features or None)
    print(json.dumps(m["overall"], indent=1, default=float))
    print(pd.DataFrame(m["by_sym_class"]).to_string(index=False))


if __name__ == "__main__":
    main()
