"""Pose-error functions and BOP-style recall (torch, GPU-batched).

Per-instance errors (est = estimated pose, gt = ground truth; S ranges over the object's symmetry set; x over
model vertices):
  mssd   min_S max_x ||P_est x - P_gt S x||                     (mm)        [BOP 2019+]
  mspd   min_S max_x ||proj(P_est x) - proj(P_gt S x)||         (px)        [BOP 2019+]
  add    mean_x ||P_est x - P_gt x||                            (mm)        [Hinterstoisser et al. 2012]
  adds   mean_x min_y ||P_est x - P_gt y||                      (mm)        [Hinterstoisser et al. 2012]
  re     min_S angle(R_est^T R_gt S_R)                          (deg)
  te     ||t_est - t_gt||                                       (mm)
Recall (BOP 2019 protocol, without VSD which requires rendering):
  AR_MSSD = mean over tau in {0.05..0.5} * diameter of P(mssd < tau)
  AR_MSPD = mean over tau in {5..50} * (img_w / 640) of P(mspd < tau)
  AR      = mean(AR_MSSD, AR_MSPD)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..objects import ObjectBank

# BOP thresholds: MSSD in fractions of the object diameter, MSPD in pixels (for a 640 px wide image)
MSSD_TAUS = np.arange(0.05, 0.501, 0.05)
MSPD_TAUS = np.arange(5, 51, 5)


def _project(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """X (..., N, 3) camera points, K (..., 3, 3) broadcastable -> (..., N, 2)."""
    uvw = X @ K.transpose(-1, -2)
    return uvw[..., :2] / uvw[..., 2:3].clamp_min(1e-6)


@torch.no_grad()
def pose_errors(R_e, t_e, R_g, t_g, K, obj_idx, full: ObjectBank, sampled: ObjectBank,
                chunk_elems: float = 4e7) -> dict[str, torch.Tensor]:
    """All inputs are (B, ...) tensors on the same device as the banks. Returns dict of (B,) tensors."""
    # `full` = all mesh vertices + fine symmetry set (exact evaluation); `sampled` = point subset for ADD(-S).
    # The (batch x symmetries x vertices) tensors are large, so the batch is processed in chunks.
    B = R_e.shape[0]
    S, N = full.sym.shape[1], full.points.shape[1]
    step = max(1, int(chunk_elems // (S * N)))
    out = {k: [] for k in ("mssd", "mspd", "add", "adds", "re", "te")}
    for a in range(0, B, step):
        sl = slice(a, a + step)
        oi = obj_idx[sl]
        Re, te, Rg, tg, Kc = R_e[sl], t_e[sl], R_g[sl], t_g[sl], K[sl]
        # --- MSSD / MSPD over all vertices and the fine symmetry set
        X = full.points[oi]  # (b,N,3)
        Sy = full.sym[oi]  # (b,S,4,4)
        Pe = X @ Re.transpose(1, 2) + te[:, None]  # (b,N,3)
        Xs = X[:, None] @ Sy[:, :, :3, :3].transpose(2, 3) + Sy[:, :, None, :3, 3]  # (b,S,N,3)
        Pg = Xs @ Rg[:, None].transpose(2, 3) + tg[:, None, None]  # (b,S,N,3)
        # max over vertices (worst point), then min over symmetries (best equivalent ground truth)
        out["mssd"].append((Pe[:, None] - Pg).norm(dim=-1).amax(-1).amin(-1))
        ue, ug = _project(Pe, Kc), _project(Pg, Kc[:, None])
        out["mspd"].append((ue[:, None] - ug).norm(dim=-1).amax(-1).amin(-1))
        # --- symmetry-aware rotation error
        RgS = Rg[:, None] @ Sy[:, :, :3, :3]  # (b,S,3,3)
        tr = (Re[:, None].transpose(2, 3) @ RgS).diagonal(dim1=2, dim2=3).sum(-1)
        ang = torch.acos(((tr - 1) / 2).clamp(-1, 1)).amin(1)
        out["re"].append(torch.rad2deg(ang))
        out["te"].append((te - tg).norm(dim=1))
        # --- ADD / ADD-S on sampled points
        Y = sampled.points[oi]
        Ye = Y @ Re.transpose(1, 2) + te[:, None]
        Yg = Y @ Rg.transpose(1, 2) + tg[:, None]
        out["add"].append((Ye - Yg).norm(dim=-1).mean(-1))
        out["adds"].append(torch.cdist(Ye, Yg, compute_mode="donot_use_mm_for_euclid_dist").amin(-1).mean(-1))
    return {k: torch.cat(v) for k, v in out.items()}


def recall_table(df: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    # recall at a threshold = fraction of instances whose error is below it; AR averages over the thresholds
    """df columns: mssd, mspd, add, adds, diameter, img_w, sym_class (+ group). Returns AR summary rows."""

    def summarize(g: pd.DataFrame) -> pd.Series:
        ar_mssd = np.mean([(g.mssd < tau * g.diameter).mean() for tau in MSSD_TAUS])
        ar_mspd = np.mean([(g.mspd < tau * g.img_w / 640.0).mean() for tau in MSPD_TAUS])
        return pd.Series({
            "n": len(g), "AR": 0.5 * (ar_mssd + ar_mspd), "AR_MSSD": ar_mssd, "AR_MSPD": ar_mspd,
            "ADD(-S)_0.1d": float(np.mean(g.addx < 0.1 * g.diameter)),
            "re_median_deg": float(g.re.median()), "te_median_mm": float(g.te.median()),
        })

    df = df.assign(addx=np.where(df.sym_class == "none", df["add"], df["adds"]))  # ADD for asymmetric, else ADD-S
    if group is None:
        return summarize(df).to_frame().T
    return df.groupby(group).apply(summarize, include_groups=False).reset_index()


def instance_ar(df: pd.DataFrame) -> np.ndarray:
    """Per-instance contribution to AR (mean of the 20 threshold indicators). Its mean over instances equals AR;
    used for bootstrap CIs and paired tests."""
    s = np.mean([(df.mssd < tau * df.diameter).to_numpy() for tau in MSSD_TAUS], axis=0)
    p = np.mean([(df.mspd < tau * df.img_w / 640.0).to_numpy() for tau in MSPD_TAUS], axis=0)
    return 0.5 * (s + p)
