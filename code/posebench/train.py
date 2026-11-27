"""Train (or fine-tune) the RGB-D pose network, then evaluate on the real test subset.

One entry point serves all experiments: the config decides the rotation loss (paper RQ1), the synthetic depth
noise (paper RQ2) and, via data.fewshot_k / train.init_from / train.regime, few-shot fine-tuning (paper RQ3;
called "rq2" in config and run names, which predate the paper's RQ order).

Usage (from Final/code):
  python -m posebench.train --set name=rq1_pm_sym_s0 seed=0 loss.rot=pm_sym
  python -m posebench.train --config configs/rq2.yaml --set data.fewshot_k=10 train.regime=partial ...

Outputs in Final/results/runs/<name>/: config.yaml, train_log.csv, timing.json, metrics.json,
per_instance.csv, checkpoints/last.pt (checkpoints are git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from .config import FINAL_DIR, config_hash, load_config, resolve
from .data.bop_dataset import BopDataset
from .data.depth_noise import DepthNoiseConfig, DepthNoiseInjector
from .data.torch_dataset import CropDataset, select_fewshot
from .evaluate import evaluate_run
from .geometry import ego_to_allo, encode_translation
from .losses import LossConfig, PoseLoss
from .models import L2SP, RGBDPoseNet, apply_freezing, set_train_mode
from .objects import ObjectBank


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and GPU) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    """Give every DataLoader worker its own NumPy/Python seed (otherwise all workers draw the same noise)."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


class Trainer:
    """Builds data, model, optimiser and loss from a config dict, runs training and saves the checkpoint.

    The resolved config is written to the run directory first, so every result can be traced to its settings.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.run_dir = FINAL_DIR / "results" / "runs" / cfg["name"]
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        cfg["config_hash"] = config_hash(cfg)
        with open(self.run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        seed_everything(cfg["seed"])
        tr = cfg["train"]
        ds = BopDataset(resolve(cfg["data"]["root"]))
        self.bank = ObjectBank.build(ds, cfg["objects"], tr["loss_points"], tr["loss_sym_steps"]).to(self.device)
        self.dataset = self._build_dataset()
        self.model = RGBDPoseNet(len(cfg["objects"]), cfg["model"]["pretrained"], cfg["model"]["hidden"],
                                 cfg["model"]["dropout"]).to(self.device)
        # fine-tuning: start from a trained source model instead of ImageNet weights
        if tr["init_from"]:
            state = torch.load(resolve(tr["init_from"]), map_location=self.device)["model"]
            self.model.load_state_dict(state)
        # l2sp trains every parameter (like "full") but adds a penalty towards the source weights in fit()
        self.frozen = apply_freezing(self.model, "full" if tr["regime"] == "l2sp" else tr["regime"])
        self.l2sp = L2SP(self.model) if tr["regime"] == "l2sp" else None
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=tr["lr"], weight_decay=tr["weight_decay"])
        # learning-rate factor = linear warm-up over `warmup` steps x cosine decay to 0 at the last iteration
        warm, total = tr["warmup"], tr["iters"]
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
        self.loss = PoseLoss(LossConfig(**cfg["loss"]), self.bank)

    def _build_dataset(self) -> Dataset:
        """Synthetic training set, or (code RQ2 = paper RQ3) the K-shot real set, optionally mixed with synthetic replay.

        With data.fewshot_mix = m in (0, 1), a training sample is real with probability m and synthetic otherwise
        (sampled by per-sample weights). Synthetic depth noise (data.noise) is applied to the synthetic part only;
        the real frames already carry real sensor artefacts.
        """
        d = self.cfg["data"]
        noise = DepthNoiseInjector(DepthNoiseConfig.from_dict(d["noise"], FINAL_DIR))
        idx = self.bank.index
        self.sample_weights = None
        if not d["fewshot_k"]:
            return CropDataset(resolve(d["train_cache"]), idx, train=True, noise=noise)
        cache = resolve(d["fewshot_cache"])
        obj_ids = np.load(cache / "meta.npz")["obj_id"]
        keep = np.flatnonzero(np.isin(obj_ids, list(idx)))
        # K frames per object, deterministic in fewshot_seed and nested in K (the K=5 set is inside K=10, ...)
        sel = keep[select_fewshot(obj_ids[keep], int(d["fewshot_k"]), d["fewshot_seed"])]
        mix = d.get("fewshot_mix")
        if not mix:
            return CropDataset(cache, idx, indices=sel, train=True, noise=noise)
        real = CropDataset(cache, idx, indices=sel, train=True, noise=None)
        sim = CropDataset(resolve(d["train_cache"]), idx, train=True, noise=noise)
        # per-sample weights: the real part gets total probability `mix`, the synthetic part 1 - mix, so each
        # batch is on average mix real / (1 - mix) synthetic regardless of the two set sizes ("replay")
        self.sample_weights = torch.cat([torch.full((len(real),), float(mix) / len(real), dtype=torch.float64),
                                         torch.full((len(sim),), (1 - float(mix)) / len(sim), dtype=torch.float64)])
        return ConcatDataset([real, sim])

    def targets(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Ground truth in the network's output parametrisation: allocentric rotation + crop-relative offsets."""
        R_allo = ego_to_allo(b["R"], b["t"])
        trans = encode_translation(b["t"], b["K"], b["box"], b["d_ref"])
        return R_allo, trans

    def fit(self) -> dict:
        tr = self.cfg["train"]
        # training length is fixed in iterations: sample exactly iters * batch_size items with replacement
        n = tr["iters"] * tr["batch_size"]
        sampler = (RandomSampler(self.dataset, replacement=True, num_samples=n) if self.sample_weights is None
                   else WeightedRandomSampler(self.sample_weights, num_samples=n, replacement=True))
        loader = DataLoader(self.dataset, batch_size=tr["batch_size"], sampler=sampler, num_workers=tr["workers"],
                            pin_memory=True, drop_last=True, persistent_workers=tr["workers"] > 0,
                            worker_init_fn=_worker_init)
        log_f = open(self.run_dir / "train_log.csv", "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["iter", "loss", "rot", "trans", "conf", "pm_sym_err", "lr", "sec"])
        set_train_mode(self.model, self.frozen)
        t0 = time.time()
        acc, n_acc = None, 0
        for it, b in enumerate(loader, start=1):
            b = {k: v.to(self.device, non_blocking=True) for k, v in b.items()}
            R_allo, trans = self.targets(b)
            # forward pass in bf16 mixed precision; the loss is computed in fp32 (model outputs are cast)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr["amp"]):
                out = self.model(b["rgb"], b["depth"], b["obj_idx"])
            losses = self.loss(out, R_allo, trans, b["obj_idx"])
            loss = losses["loss"]
            if self.l2sp is not None:
                loss = loss + tr["l2sp_weight"] * self.l2sp(self.model)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)  # guards against rare large gradients
            self.opt.step()
            self.sched.step()
            vals = {k: float(v) for k, v in losses.items()}
            acc = vals if acc is None else {k: acc[k] + vals[k] for k in acc}
            n_acc += 1
            # log the mean of each loss term since the last log line
            if it % tr["log_every"] == 0 or it == tr["iters"]:
                m = {k: v / n_acc for k, v in acc.items()}
                el = time.time() - t0
                log.writerow([it, m["loss"], m["rot"], m["trans"], m["conf"], m["pm_sym_err"],
                              self.sched.get_last_lr()[0], round(el, 1)])
                log_f.flush()
                print(f"[{self.cfg['name']}] it {it}/{tr['iters']} loss {m['loss']:.4f} rot {m['rot']:.4f} "
                      f"trans {m['trans']:.4f} pm_sym {m['pm_sym_err']:.4f} | {it / el:.2f} it/s", flush=True)
                acc, n_acc = None, 0
        log_f.close()
        elapsed = time.time() - t0
        torch.save({"model": self.model.state_dict(), "config": self.cfg},
                   self.run_dir / "checkpoints" / "last.pt")
        timing = {"train_seconds": elapsed, "iters": tr["iters"], "it_per_s": tr["iters"] / elapsed,
                  "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                  "n_train_samples": len(self.dataset)}
        with open(self.run_dir / "timing.json", "w") as f:
            json.dump(timing, f, indent=1)
        return timing


def main() -> None:
    """CLI: train, then evaluate on the real test cache and (if configured) the held-out synthetic cache."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--set", nargs="*", default=[], dest="overrides")
    p.add_argument("--no-eval", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    trainer = Trainer(cfg)
    timing = trainer.fit()
    print(json.dumps(timing, indent=1))
    if not a.no_eval:
        m = evaluate_run(trainer.run_dir, model=trainer.model)
        print("real test:", json.dumps(m["overall"], indent=1, default=float))
        if cfg["data"].get("sim_val_cache"):
            ms = evaluate_run(trainer.run_dir, cache=cfg["data"]["sim_val_cache"], tag="sim", model=trainer.model)
            print("sim val:", json.dumps(ms["overall"], indent=1, default=float))


if __name__ == "__main__":
    main()
