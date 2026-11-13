"""Profile data-loader vs GPU throughput to find the training bottleneck.

Usage: python analysis/profile_throughput.py [--workers 8 14] [--noise combined]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posebench.config import FINAL_DIR, load_config, resolve  # noqa: E402
from posebench.data.depth_noise import DepthNoiseConfig, DepthNoiseInjector  # noqa: E402
from posebench.data.torch_dataset import CropDataset  # noqa: E402
from posebench.models import RGBDPoseNet  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, nargs="+", default=[8, 14])
    p.add_argument("--noise", default="none")
    p.add_argument("--batches", type=int, default=60)
    a = p.parse_args()
    cfg = load_config()
    idx = {o: i for i, o in enumerate(cfg["objects"])}
    modes = [] if a.noise == "none" else a.noise
    noise = DepthNoiseInjector(DepthNoiseConfig.from_dict({"modes": modes, "p_apply": 0.8}, FINAL_DIR))
    ds = CropDataset(resolve(cfg["data"]["train_cache"]), idx, train=True, noise=noise)
    bs = cfg["train"]["batch_size"]
    for w in a.workers:
        dl = DataLoader(ds, bs, sampler=RandomSampler(ds, True, bs * a.batches), num_workers=w)
        it = iter(dl)
        next(it)
        t, n = time.time(), 0
        for _ in it:
            n += 1
        print(f"loader workers={w} noise={a.noise}: {n / (time.time() - t):.1f} batches/s", flush=True)
    m = RGBDPoseNet(len(idx)).cuda()
    opt = torch.optim.AdamW(m.parameters())
    x = torch.randn(bs, 3, 128, 128, device="cuda")
    d = torch.randn(bs, 2, 128, 128, device="cuda")
    o = torch.zeros(bs, dtype=torch.long, device="cuda")
    for i in range(60):
        if i == 10:
            torch.cuda.synchronize()
            t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x, d, o)
        loss = out["trans"].sum() + out["R_allo"].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print(f"GPU fwd+bwd only: {50 / (time.time() - t):.1f} it/s")


if __name__ == "__main__":
    main()
