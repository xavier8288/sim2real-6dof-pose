"""Pose losses (RQ1). Only the rotation term varies across the ablation; translation and confidence terms are
identical for every variant.

Rotation losses (all on allocentric rotation, per-sample, returned as (B,) tensors):
  quat_mse   min over q sign of ||q_pred - q_gt||^2. The "standard" regression baseline; symmetry-unaware.
  geodesic   angle(R_pred^T R_gt) in radians. Metric on SO(3); symmetry-unaware.
  pm         point matching: mean_x ||R_pred x - R_gt x||_1 / diameter. Shape-aware; symmetry-unaware.
  pm_sym     min_S mean_x ||R_pred x - R_gt (S_R x + S_t)||_1 / diameter over the object's symmetry set.
             Shape- and symmetry-aware: zero loss for any pose equivalent under a listed symmetry.

Translation: weighted L1 on the crop-relative offsets (dx, dy, dz) (see geometry.py).

Confidence: the network predicts s = log b of a Laplace scale for the per-sample symmetry-aware point error
e = pm_sym (detached). NLL = e * exp(-s) + s, minimised at s = log e. The error is detached so the confidence
head never changes the pose gradients; confidence semantics are thus identical across loss variants.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..geometry import geodesic_angle, matrix_to_quaternion
from ..objects import ObjectBank

ROT_LOSSES = ("quat_mse", "geodesic", "pm", "pm_sym")


def point_error_sym(R_pred: torch.Tensor, R_gt: torch.Tensor, points: torch.Tensor, sym: torch.Tensor,
                    diam: torch.Tensor) -> torch.Tensor:
    """min_S mean_x ||R_pred x - R_gt(S_R x + S_t)||_1 / d.  points (B,N,3), sym (B,S,4,4), diam (B,) -> (B,)."""
    # Rotate the model points by the prediction, and by the ground truth composed with every symmetry S;
    # the loss is the L1 point distance to the *closest* symmetric copy, so any equivalent pose costs zero.
    xp = points @ R_pred.transpose(1, 2)  # (B,N,3)
    xs = points[:, None] @ sym[:, :, :3, :3].transpose(2, 3) + sym[:, :, None, :3, 3]  # (B,S,N,3)
    xg = xs @ R_gt[:, None].transpose(2, 3)  # (B,S,N,3)
    err = (xp[:, None] - xg).abs().sum(-1).mean(-1)  # (B,S)
    return err.min(dim=1).values / diam


@dataclass
class LossConfig:
    """Loss selection and weights (defaults = base.yaml; weights are not re-tuned per rotation loss)."""

    rot: str = "pm_sym"
    w_rot: float = 1.0
    w_xy: float = 10.0
    w_z: float = 1.0
    w_conf: float = 0.1


class PoseLoss:
    """Total loss = w_rot * rotation + translation + w_conf * confidence NLL (batch means)."""

    def __init__(self, cfg: LossConfig, bank: ObjectBank):
        if cfg.rot not in ROT_LOSSES:
            raise ValueError(cfg.rot)
        self.cfg = cfg
        self.bank = bank
        # Rotation-only symmetry set: the translational part of a symmetry is absorbed by the translation term.
        self.sym_rot = bank.sym.clone()
        self.sym_rot[..., :3, 3] = 0.0

    def rotation(self, R_pred: torch.Tensor, R_gt: torch.Tensor, obj_idx: torch.Tensor) -> torch.Tensor:
        """Per-sample rotation loss (B,) of the configured kind (paper RQ1 ablation)."""
        kind = self.cfg.rot
        if kind == "quat_mse":
            qp, qg = matrix_to_quaternion(R_pred), matrix_to_quaternion(R_gt)
            # q and -q encode the same rotation, so the smaller of the two distances is used
            return torch.minimum((qp - qg).pow(2).sum(1), (qp + qg).pow(2).sum(1))
        if kind == "geodesic":
            return geodesic_angle(R_pred, R_gt)
        pts, d = self.bank.points[obj_idx], self.bank.diameters[obj_idx]
        if kind == "pm":
            # plain PM = symmetry-aware PM with the identity as the only "symmetry"
            sym = torch.eye(4, device=R_pred.device).expand(len(obj_idx), 1, 4, 4)
        else:
            sym = self.sym_rot[obj_idx]
        return point_error_sym(R_pred, R_gt, pts, sym, d)

    def __call__(self, out: dict, R_allo_gt: torch.Tensor, trans_gt: torch.Tensor, obj_idx: torch.Tensor) -> dict:
        R_pred = out["R_allo"]
        l_rot = self.rotation(R_pred, R_allo_gt, obj_idx)
        dt = (out["trans"] - trans_gt).abs()
        l_trans = self.cfg.w_xy * (dt[:, 0] + dt[:, 1]) + self.cfg.w_z * dt[:, 2]
        # e = current symmetry-aware point error, computed without gradient so that the confidence term cannot
        # push the pose; the network learns s = log(expected e), i.e. confidence c = -s at test time
        with torch.no_grad():
            e = point_error_sym(R_pred, R_allo_gt, self.bank.points[obj_idx], self.sym_rot[obj_idx],
                                self.bank.diameters[obj_idx])
        s = out["log_scale"]
        l_conf = e * torch.exp(-s) + s
        total = self.cfg.w_rot * l_rot.mean() + l_trans.mean() + self.cfg.w_conf * l_conf.mean()
        return {"loss": total, "rot": l_rot.mean().detach(), "trans": l_trans.mean().detach(),
                "conf": l_conf.mean().detach(), "pm_sym_err": e.mean()}
