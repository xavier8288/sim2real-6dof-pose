"""ONNX export, ONNX Runtime parity check and latency benchmark (deployment angle).

The exported graph maps network inputs to pose outputs:
  rgb (B,3,128,128) float32, ImageNet-normalised
  depth (B,2,128,128) float32, [normalised depth, validity]
  obj_idx (B,) int64
  -> R_allo (B,3,3), trans (B,3) [offsets decoded by geometry.decode_translation], log_scale (B,)
Translation decoding and allocentric->egocentric conversion stay in post-processing (cheap, needs K and box).

Usage (from code/):
  python -m posebench.export_onnx --run ../results/runs/rq3_combined_s0 --export --parity
  python -m posebench.export_onnx --run ../results/runs/rq3_combined_s0 --bench      # on an otherwise idle GPU
Outputs: results/onnx/{model.onnx (git-ignored), parity.json, latency.csv, preprocess.json}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .config import resolve
from .data.torch_dataset import CropDataset
from .evaluate import Evaluator
from .models import RGBDPoseNet

# outputs go to Final/results/onnx (the .onnx file itself is git-ignored)
OUT_DIR = Path(__file__).resolve().parents[2] / "results" / "onnx"
CROP = 128


def _rot6d_to_matrix_export(x: torch.Tensor) -> torch.Tensor:
    """Same as geometry.rot6d_to_matrix but with an explicit cross product (portable across ONNX opsets)."""
    a1, a2 = x[:, 0:3], x[:, 3:6]
    b1 = F.normalize(a1, dim=1)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1, dim=1)
    b3 = torch.stack([b1[:, 1] * b2[:, 2] - b1[:, 2] * b2[:, 1],
                      b1[:, 2] * b2[:, 0] - b1[:, 0] * b2[:, 2],
                      b1[:, 0] * b2[:, 1] - b1[:, 1] * b2[:, 0]], dim=1)
    return torch.stack([b1, b2, b3], dim=2)


class ExportWrapper(nn.Module):
    """Inference-only view of RGBDPoseNet with export-friendly ops and tuple outputs."""

    def __init__(self, net: RGBDPoseNet):
        super().__init__()
        self.net = net

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, obj_idx: torch.Tensor):
        n = self.net
        # same computation as RGBDPoseNet.forward, but the per-object head is selected with gather
        # (advanced indexing exports less reliably) and outputs are a tuple, as ONNX requires
        h = n.head(n.fuse(n.features(rgb, depth))).view(-1, n.n_objects, 10)
        out = torch.gather(h, 1, obj_idx.view(-1, 1, 1).expand(-1, 1, 10)).squeeze(1)
        return _rot6d_to_matrix_export(out[:, :6]), out[:, 6:9], out[:, 9]


def load_net(run_dir: Path, device: torch.device) -> tuple[RGBDPoseNet, dict]:
    """Rebuild the network from a run's config.yaml and load its last checkpoint (eval mode)."""
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    net = RGBDPoseNet(len(cfg["objects"]), pretrained=False, hidden=cfg["model"]["hidden"],
                      dropout=cfg["model"]["dropout"]).to(device)
    net.load_state_dict(torch.load(run_dir / "checkpoints" / "last.pt", map_location=device)["model"])
    return net.eval(), cfg


def dummy_inputs(b: int, n_obj: int, device: torch.device | str = "cpu", seed: int = 0):
    """Random inputs of the right shapes (for tracing the export and for latency timing)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, 3, CROP, CROP, generator=g).to(device),
            torch.randn(b, 2, CROP, CROP, generator=g).to(device),
            torch.randint(0, n_obj, (b,), generator=g).to(device))


def export(run_dir: Path, out_path: Path, opset: int = 17) -> Path:
    """Trace the wrapper to ONNX with a dynamic batch dimension and validate the graph."""
    net, cfg = load_net(run_dir, torch.device("cpu"))
    wrapper = ExportWrapper(net).eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, dummy_inputs(2, net.n_objects), str(out_path), opset_version=opset,
                      input_names=["rgb", "depth", "obj_idx"], output_names=["R_allo", "trans", "log_scale"],
                      dynamic_axes={k: {0: "batch"} for k in ["rgb", "depth", "obj_idx", "R_allo", "trans", "log_scale"]},
                      dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(out_path)))
    print(f"exported {out_path} ({out_path.stat().st_size / 2**20:.1f} MB)")
    return out_path


def make_session(onnx_path: Path, provider: str):
    """ONNX Runtime session on the requested provider; raises if ORT silently falls back to another one."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "trt_fp16":
        cache = onnx_path.parent / "trt_cache"
        cache.mkdir(exist_ok=True)
        provs = [("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                "trt_engine_cache_path": str(cache)}), "CUDAExecutionProvider"]
    elif provider == "cuda":
        provs = ["CUDAExecutionProvider"]
    else:
        provs = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), so, providers=provs)
    want = {"trt_fp16": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
    if sess.get_providers()[0] != want[provider]:
        raise RuntimeError(f"{provider} requested but session runs on {sess.get_providers()}")
    return sess


class OrtPoseModel:
    """Duck-types RGBDPoseNet for Evaluator.run, backed by an ONNX Runtime session."""

    def __init__(self, sess, device: torch.device):
        self.sess, self.device = sess, device

    def eval(self):
        return self

    def __call__(self, rgb, depth, obj_idx, return_features: bool = False) -> dict:
        R, t, s = self.sess.run(None, {"rgb": rgb.float().cpu().numpy(), "depth": depth.float().cpu().numpy(),
                                       "obj_idx": obj_idx.long().cpu().numpy()})
        return {"R_allo": torch.from_numpy(R).to(self.device), "trans": torch.from_numpy(t).to(self.device),
                "log_scale": torch.from_numpy(s).to(self.device)}


def parity(run_dir: Path, onnx_path: Path, providers: list[str]) -> dict:
    """Full real-test evaluation through the unchanged Evaluator for each backend; AR must agree."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False  # true fp32 reference (cuDNN defaults to TF32 convolutions)
    torch.backends.cuda.matmul.allow_tf32 = False
    net, cfg = load_net(run_dir, device)
    res = {}
    for name in ["torch_fp32", "torch_bf16"] + providers:
        c = json.loads(json.dumps(cfg))
        c["train"]["amp"] = name == "torch_bf16"
        ev = Evaluator(c, device)
        try:
            model = net if name.startswith("torch") else OrtPoseModel(make_session(onnx_path, name), device)
        except RuntimeError as e:
            print(f"skip {name}: {e}")
            continue
        df, metrics, _ = ev.run(model, c["data"]["test_cache"])
        res[name] = {"df": df, "AR": float(metrics["overall"]["AR"]), "R": ev.last_poses["R"], "t": ev.last_poses["t"]}
        print(f"{name:12s} AR={res[name]['AR']:.4f}", flush=True)
    ref = res["torch_fp32"]
    out = {"run": run_dir.name, "n_instances": int(len(ref["df"]))}
    for name, r in res.items():
        Rd = r["R"].astype(np.float64) @ np.swapaxes(ref["R"].astype(np.float64), 1, 2)
        # angle via the skew part (stable near 0): ||vee(Rd - Rd^T)|| / 2 = sin(theta)
        w = np.stack([Rd[:, 2, 1] - Rd[:, 1, 2], Rd[:, 0, 2] - Rd[:, 2, 0], Rd[:, 1, 0] - Rd[:, 0, 1]], 1)
        ang = np.degrees(np.arctan2(np.linalg.norm(w, axis=1) / 2, (np.trace(Rd, axis1=1, axis2=2) - 1) / 2))
        dt = np.linalg.norm(r["t"].astype(np.float64) - ref["t"], axis=1)
        out[name] = {"AR": r["AR"], "dAR_vs_torch_fp32": r["AR"] - ref["AR"],
                     "rot_diff_deg_median": float(np.median(ang)), "rot_diff_deg_p99": float(np.percentile(ang, 99)),
                     "max_rot_diff_deg": float(ang.max()),
                     "trans_diff_mm_median": float(np.median(dt)), "trans_diff_mm_p99": float(np.percentile(dt, 99)),
                     "max_trans_diff_mm": float(dt.max()),
                     "max_abs_conf_diff": float((r["df"].confidence - ref["df"].confidence).abs().max())}
    return out


def _time(fn, n_warm: int, n_iter: int, sync=None) -> np.ndarray:
    """Run fn n_warm times untimed, then n_iter timed runs; returns per-run milliseconds.
    `sync` (e.g. torch.cuda.synchronize) makes sure asynchronous GPU work is included in the timing."""
    for _ in range(n_warm):
        fn()
    if sync:
        sync()
    ts = np.empty(n_iter)
    for i in range(n_iter):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts[i] = time.perf_counter() - t0
    return ts * 1e3


def benchmark(run_dir: Path, onnx_path: Path, backends: list[str], batches: list[int],
              n_warm: int = 30, n_iter: int = 200) -> pd.DataFrame:
    """Wall-clock latency per batch, host numpy/torch-CPU inputs -> outputs on host (includes H2D/D2H copies)."""
    rows = []
    for be in backends:
        try:
            if be.startswith("torch"):
                dev = torch.device("cuda" if be.endswith("cuda") or "cuda" in be else "cpu")
                net, _ = load_net(run_dir, dev)
                amp = "bf16" in be
                if dev.type == "cpu":
                    torch.set_num_threads(torch.get_num_threads())
            else:
                sess = make_session(onnx_path, be.replace("ort_", ""))
        except Exception as e:  # e.g. TensorRT libraries absent
            print(f"skip {be}: {type(e).__name__}: {str(e)[:200]}")
            rows.append({"backend": be, "batch": None, "status": f"unavailable: {type(e).__name__}"})
            continue
        for b in batches:
            if be.endswith("cpu") and b > 16:
                continue
            x = [t.numpy() for t in dummy_inputs(b, 6)]
            if be.startswith("torch"):
                def fn(x=x, net=net, dev=dev, amp=amp):
                    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                        o = net(*(torch.from_numpy(a).to(dev) for a in x))
                    return [v.float().cpu() for v in o.values()]
                sync = torch.cuda.synchronize if dev.type == "cuda" else None
            else:
                feed = {"rgb": x[0], "depth": x[1], "obj_idx": x[2].astype(np.int64)}
                def fn(feed=feed, sess=sess):
                    return sess.run(None, feed)
                sync = None
            iters = n_iter if not be.endswith("cpu") else max(30, n_iter // 4)
            ts = _time(fn, n_warm if not be.endswith("cpu") else 5, iters, sync)
            rows.append({"backend": be, "batch": b, "status": "ok", "n_iter": iters,
                         "ms_median": float(np.median(ts)), "ms_p90": float(np.percentile(ts, 90)),
                         "ms_per_instance": float(np.median(ts)) / b, "throughput_per_s": 1e3 * b / float(np.median(ts))})
            print(f"{be:16s} b={b:3d}  median {rows[-1]['ms_median']:7.2f} ms  "
                  f"({rows[-1]['ms_per_instance']:.2f} ms/inst)", flush=True)
    return pd.DataFrame(rows)


def preprocess_cost(cfg: dict, n: int = 500) -> dict:
    """Single-thread cost of per-instance input preparation from a cached 128x128 crop (normalisation, depth
    reference, validity channel). Crop extraction from the full frame is excluded (done offline in the cache)."""
    from .data.bop_dataset import BopDataset
    from .objects import ObjectBank
    bank = ObjectBank.build(BopDataset(resolve(cfg["data"]["root"])), cfg["objects"], 0, 1)
    ds = CropDataset(resolve(cfg["data"]["test_cache"]), bank.index, train=False, seed=0)
    for i in range(20):
        ds[i]
    t0 = time.perf_counter()
    for i in range(n):
        ds[i % len(ds)]
    return {"ms_per_instance": (time.perf_counter() - t0) * 1e3 / n, "n": n}


def main() -> None:
    """CLI: --export, --parity (accuracy agreement) and --bench (latency), in any combination."""
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--onnx", type=Path, default=OUT_DIR / "model.onnx")
    p.add_argument("--export", action="store_true")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--providers", nargs="*", default=["cpu", "cuda"], help="ORT providers for --parity")
    p.add_argument("--backends", nargs="*",
                   default=["torch_fp32_cuda", "torch_bf16_cuda", "ort_cuda", "ort_trt_fp16", "torch_fp32_cpu", "ort_cpu"])
    p.add_argument("--batches", nargs="*", type=int, default=[1, 16, 64])
    a = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.export:
        export(a.run, a.onnx)
    if a.parity:
        res = parity(a.run, a.onnx, a.providers)
        (OUT_DIR / "parity.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    if a.bench:
        import onnxruntime as ort
        df = benchmark(a.run, a.onnx, a.backends, a.batches)
        df["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        df["torch"], df["onnxruntime"] = torch.__version__, ort.__version__
        df.to_csv(OUT_DIR / "latency.csv", index=False)
        cfg = yaml.safe_load(open(a.run / "config.yaml"))
        pc = preprocess_cost(cfg)
        (OUT_DIR / "preprocess.json").write_text(json.dumps(pc, indent=1))
        print("preprocess", pc)


if __name__ == "__main__":
    main()
