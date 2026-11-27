"""Inference-only wrapper for pretrained GDRNPP single-object T-LESS models (Liu et al., 2025, TPAMI; BOP'22 winner).

Why a wrapper: the official pipeline needs Linux, detectron2, mmcv-full and compiled CUDA extensions. For a reference
row we only need the network forward pass, which uses timm (ConvNeXt), the geometry head and the learned Patch-PnP
head; none of those need compiled ops. The official modules are imported unchanged from the cloned repo; only
training/data-pipeline dependencies (detectron2, used for other backbones and logging) are stubbed.

Protocol (matches our network's evaluation as closely as GDRNPP allows):
  * same instances: every row of our real test cache (data/cache/test_primesense, BOP'19 targets, 6 objects), in
    the same order, so per-instance results are paired with ours;
  * detection-free: the ROI is the GT amodal box clipped to the image (GDRNPP's BBOX_TYPE=AMODAL_CLIP), expanded by
    DZI_PAD_SCALE=1.5 and resized to 256x256 exactly as in GDRNPP's read_data_test; our network uses the GT visible box;
  * RGB only (GDRNPP's depth refinement is not used), pose decoded by the network (TEST.USE_PNP=False, default);
  * errors computed with OUR metric code (posebench.metrics), identical to every other row of the paper.

Usage (GDRNPP venv, from Final/code/gdrnpp):
  .venv/Scripts/python.exe gdrn_infer.py --set tlessPbrSO     # PBR-only models
  .venv/Scripts/python.exe gdrn_infer.py --set tlessSO        # PBR + real (train_primesense) models
Outputs: Final/results/runs/gdrnpp_<set>/per_instance.csv, metrics.json, timing.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

# NumPy 2 compatibility shims for the (2022) repo code; only aliases removed from NumPy are re-added.
for _name, _val in {"float": float, "int": int, "bool": bool, "object": object, "complex": complex,
                    "maximum_sctype": lambda t: np.dtype(t).type}.items():
    if _name not in np.__dict__:
        setattr(np, _name, _val)

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE / "gdrnpp_bop2022"
FINAL = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(FINAL / "code"))


def _import_with_stubs(module: str):
    """Import a repo module, stubbing optional heavy dependencies that are absent (detectron2 etc.).

    Each missing module is replaced by an empty placeholder and the import is retried (up to 80 times). Only
    inference code paths are executed, so the placeholders are never actually used.
    """
    import importlib
    for _ in range(80):
        try:
            return importlib.import_module(module)
        except ModuleNotFoundError as e:
            parts = e.name.split(".")
            for k in range(1, len(parts) + 1):
                n = ".".join(parts[:k])
                if n not in sys.modules:
                    m = types.ModuleType(n)
                    m.__path__ = []
                    sys.modules[n] = m
        except ImportError as e:
            m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", str(e))
            if not m:
                raise
            setattr(sys.modules[m.group(2)], m.group(1), type(m.group(1), (), {}))
    raise RuntimeError(f"could not import {module}")


def _prestub_detectron2() -> None:
    """detectron2 is absent; the repo reads only detectron2.utils.env.TORCH_VERSION at layer-construction time."""
    for n in ("detectron2", "detectron2.utils", "detectron2.utils.env"):
        m = types.ModuleType(n)
        m.__path__ = []
        sys.modules[n] = m
    sys.modules["detectron2.utils.env"].TORCH_VERSION = tuple(int(x) for x in torch.__version__.split(".")[:2])


_prestub_detectron2()
mu = _import_with_stubs("core.gdrn_modeling.models.model_utils")
pfp = _import_with_stubs("core.gdrn_modeling.models.pose_from_pred_centroid_z")
nf = _import_with_stubs("core.gdrn_modeling.models.net_factory")
from mmcv import Config  # noqa: E402

from posebench.config import load_config, resolve  # noqa: E402
from posebench.data.bop_dataset import BopDataset  # noqa: E402
from posebench.evaluate import VISIB_BINS  # noqa: E402
from posebench.metrics import pose_errors, recall_table  # noqa: E402
from posebench.objects import ObjectBank  # noqa: E402

import torch.nn.functional as F  # noqa: E402
import pandas as pd  # noqa: E402

CFG_DIR = REPO / "configs" / "gdrn"
CFG_NAME = "convnext_AugCosyAAEGray_DMask_amodalClipBox_tless"


class GDRNPPSingleObject(torch.nn.Module):
    """backbone -> geo head -> Patch-PnP; test-time forward copied from GDRN_DoubleMask.forward (do_loss=False)."""

    def __init__(self, cfg):
        super().__init__()
        cfg.SOLVER.setdefault("BASE_LR", 0.0)  # only used for optimizer param groups (set by the training script)
        self.cfg = cfg
        bb = dict(cfg.MODEL.POSE_NET.BACKBONE.INIT_CFG)
        bb_type = bb.pop("type")
        bb["model_name"] = bb_type.split("/")[-1]
        bb["pretrained"] = False  # weights come from the checkpoint
        self.backbone = nf.BACKBONES[bb_type](**bb)
        self.geo_head_net, _ = mu.get_geo_head(cfg)
        self.pnp_net, _ = mu.get_pnp_net(cfg)

    @torch.no_grad()
    def forward(self, x, roi_coord_2d, roi_cams, roi_centers, roi_whs, roi_extents, resize_ratios):
        net = self.cfg.MODEL.POSE_NET
        feat = self.backbone(x)
        vis_mask, full_mask, cx, cy, cz, region = self.geo_head_net(feat)
        coor_feat = torch.cat([cx, cy, cz, roi_coord_2d], dim=1)
        region_atten = F.softmax(region[:, 1:], dim=1) if net.PNP_NET.REGION_ATTENTION else None
        rot_, t_ = self.pnp_net(coor_feat, region=region_atten, extents=roi_extents, mask_attention=None)
        rot_m = mu.get_rot_mat(rot_, net.PNP_NET.ROT_TYPE)
        R, t = pfp.pose_from_pred_centroid_z(
            rot_m, pred_centroids=t_[:, :2], pred_z_vals=t_[:, 2:3], roi_cams=roi_cams, roi_centers=roi_centers,
            resize_ratios=resize_ratios, roi_whs=roi_whs, eps=1e-4, is_allo="allo" in net.PNP_NET.ROT_TYPE,
            z_type=net.PNP_NET.Z_TYPE, is_train=False)
        return R, t, torch.sigmoid(vis_mask).mean(dim=(1, 2, 3))


def load_model(model_set: str, obj_id: int, device) -> GDRNPPSingleObject:
    """Build the single-object model from the official config and load its released weights (strict check:
    any missing or unexpected parameter is an error, so the architecture must match exactly)."""
    cfg = Config.fromfile(str(CFG_DIR / model_set / CFG_NAME / f"{obj_id}.py"))
    model = GDRNPPSingleObject(cfg).to(device).eval()
    ck = torch.load(HERE / "weights" / model_set / f"obj{obj_id}" / "model_final_wo_optim.pth", map_location=device,
                    weights_only=False)
    state = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "num_batches_tracked" not in k]
    if missing or unexpected:
        raise RuntimeError(f"state-dict mismatch for obj {obj_id}: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model


def get_affine(center, scale, out):
    """Same mapping as GDRNPP's crop_resize_by_warp_affine (square ROI of side `scale` centred at `center`)."""
    src = np.float32([center, center + [0, -0.5 * scale], center + [-0.5 * scale, -0.5 * scale]])
    dst = np.float32([[0.5 * out, 0.5 * out], [0.5 * out, 0], [0, 0]])
    return cv2.getAffineTransform(src, dst)


class GDRNPPEvaluator:
    """Runs the six single-object GDRNPP models on OUR real test instances and scores them with OUR metrics."""

    INPUT_RES, OUT_RES, PAD = 256, 64, 1.5

    def __init__(self, model_set: str, device):
        self.set, self.device = model_set, device
        self.cfg = load_config(None, [])
        self.ds = BopDataset(resolve(self.cfg["data"]["root"]))
        self.meta = dict(np.load(resolve(self.cfg["data"]["test_cache"]) / "meta.npz"))
        self.objs = self.cfg["objects"]
        models = {o: self.ds.object_model(o) for o in self.objs}
        cad = {o: self._load_cad(o) for o in self.objs}  # GDRNPP uses models_cad (ref/tless.py)
        self.cad = cad
        self.extents_m = {o: (cad[o].max(0) - cad[o].min(0)) / 1000.0 for o in self.objs}
        self.full = ObjectBank.build(self.ds, self.objs, 0, self.cfg["eval"]["metric_sym_steps"]).to(device)
        self.sampled = ObjectBank.build(self.ds, self.objs, self.cfg["eval"]["metric_points"], 1).to(device)
        del models

    def _load_cad(self, o: int) -> np.ndarray:
        from plyfile import PlyData
        v = PlyData.read(str(resolve(self.cfg["data"]["root"]) / "models_cad" / f"obj_{o:06d}.ply"))["vertex"]
        return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)

    def roi(self, i: int, img: np.ndarray) -> dict:
        """GDRNPP test-time inputs for instance i: 256x256 RGB crop around the GT amodal box (CAD model projected
        with the GT pose, clipped to the image, padded 1.5x), its 64x64 normalised 2D coordinate map, and the
        camera / box / object-extent tensors the Patch-PnP head needs."""
        m = self.meta
        o, R, t, K = int(m["obj_id"][i]), m["R"][i], m["t"][i], m["K"][i]
        p = (K @ (self.cad[o] @ R.T + t).T).T
        uv = p[:, :2] / p[:, 2:3]
        H, W = img.shape[:2]
        x1, y1 = np.clip(uv.min(0), 0, [W - 1, H - 1])
        x2, y2 = np.clip(uv.max(0), 0, [W - 1, H - 1])
        center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], np.float32)
        bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
        scale = min(max(bw, bh) * self.PAD, max(H, W)) * 1.0
        crop = cv2.warpAffine(img, get_affine(center, scale, self.INPUT_RES), (self.INPUT_RES,) * 2,
                              flags=cv2.INTER_LINEAR).transpose(2, 0, 1).astype(np.float32) / 255.0
        xs = np.linspace(0, 1, W, endpoint=False, dtype=np.float32)
        ys = np.linspace(0, 1, H, endpoint=False, dtype=np.float32)
        coord = np.stack(np.meshgrid(xs, ys), -1)
        rc = cv2.warpAffine(coord, get_affine(center, scale, self.OUT_RES), (self.OUT_RES,) * 2,
                            flags=cv2.INTER_LINEAR).transpose(2, 0, 1)
        return {"x": crop, "coord": rc, "cam": K.astype(np.float32), "center": center,
                "wh": np.array([bw, bh], np.float32), "ratio": np.float32(self.OUT_RES / scale),
                "extent": self.extents_m[o].astype(np.float32)}

    def image(self, i: int) -> np.ndarray:
        s, im = int(self.meta["scene_id"][i]), int(self.meta["im_id"][i])
        path = resolve(self.cfg["data"]["root"]) / "test_primesense" / f"{s:06d}" / "rgb" / f"{im:06d}.png"
        return cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR, as GDRNPP (INPUT.FORMAT = "BGR")

    def run(self, batch: int = 32) -> pd.DataFrame:
        rows, t_net = [], 0.0
        self.poses = []  # (cache indices, R (B,3,3), t mm (B,3)) for downstream refinement (ICP study)
        obj_ids = self.meta["obj_id"]
        for o in self.objs:
            model = load_model(self.set, o, self.device)
            idx = np.flatnonzero(obj_ids == o)
            for b0 in range(0, idx.size, batch):
                ii = idx[b0:b0 + batch]
                rois = [self.roi(i, self.image(i)) for i in ii]
                T = lambda k: torch.as_tensor(np.stack([r[k] for r in rois])).to(self.device)  # noqa: E731
                torch.cuda.synchronize()
                t0 = time.time()
                R, t, conf = model(T("x"), T("coord"), T("cam"), T("center"), T("wh"), T("extent"), T("ratio"))
                torch.cuda.synchronize()
                t_net += time.time() - t0
                R, t = torch.as_tensor(R, device=self.device), torch.as_tensor(t, device=self.device)
                t_mm = t * 1000.0  # GDRNPP predicts translation in metres; BOP and our metrics use millimetres
                oi = torch.full((len(ii),), self.full.index[o], device=self.device)
                m = self.meta
                g = lambda k: torch.as_tensor(m[k][ii]).float().to(self.device)  # noqa: E731
                err = pose_errors(R.float(), t_mm.float(), g("R"), g("t"), g("K"), oi, self.full, self.sampled)
                self.poses.append((ii, R.float().cpu().numpy(), t_mm.float().cpu().numpy()))
                rows.append(pd.DataFrame({
                    "index": ii, "obj_id": o, "sym_class": self.full.sym_class[self.full.index[o]],
                    "diameter": float(self.full.diameters[self.full.index[o]]), "img_w": m["img_w"][ii],
                    # "confidence" = mean predicted visible-mask probability: a proxy, GDRNPP has no confidence head
                    "visib": m["visib_fract"][ii], "confidence": conf.float().cpu().numpy(),
                    **{k: v.float().cpu().numpy() for k, v in err.items()}}))
            del model
            torch.cuda.empty_cache()
            print(f"[{self.set}] obj {o}: {idx.size} instances", flush=True)
        df = pd.concat(rows).sort_values("index").reset_index(drop=True)
        assert (df["index"].to_numpy() == np.arange(len(obj_ids))).all()
        df["visib_bin"] = pd.cut(df.visib, VISIB_BINS, right=False).astype(str)
        self.net_seconds = t_net
        return df


def main() -> None:
    """CLI: evaluate one model set and write per_instance.csv, metrics.json, poses.npz (for ICP) and timing."""
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["tlessPbrSO", "tlessSO"], required=True)
    p.add_argument("--limit-objs", type=int, nargs="*", default=None, help="debug: subset of objects")
    a = p.parse_args()
    dev = torch.device("cuda")
    ev = GDRNPPEvaluator(a.set, dev)
    if a.limit_objs:
        ev.objs = a.limit_objs
        keep = np.isin(ev.meta["obj_id"], a.limit_objs)
        ev.meta = {k: v[keep] for k, v in ev.meta.items()}
    df = ev.run()
    metrics = {"overall": recall_table(df).iloc[0].to_dict(),
               "by_sym_class": recall_table(df, "sym_class").to_dict(orient="records"),
               "by_object": recall_table(df, "obj_id").to_dict(orient="records"),
               "by_visib": recall_table(df, "visib_bin").to_dict(orient="records")}
    out = FINAL / "results" / "runs" / (f"gdrnpp_{a.set}" + ("_debug" if a.limit_objs else ""))
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_instance.csv", index=False)
    idx = np.concatenate([p[0] for p in ev.poses])
    order = np.argsort(idx)
    np.savez(out / "poses.npz", index=idx[order], R=np.concatenate([p[1] for p in ev.poses])[order],
             t=np.concatenate([p[2] for p in ev.poses])[order])
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1, default=float)
    json.dump({"net_seconds": ev.net_seconds, "n": len(df), "ms_per_instance_batched": 1000 * ev.net_seconds / len(df),
               "gpu": torch.cuda.get_device_name()}, open(out / "timing.json", "w"), indent=1)
    print(json.dumps(metrics["overall"], indent=1, default=float))
    print(pd.DataFrame(metrics["by_object"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
