"""Metric and loss sanity checks from PLAN.md 'Verification'."""
import numpy as np
import pandas as pd
import torch

from conftest import DEVICE, OBJECTS, random_rotations
from posebench.losses import LossConfig, PoseLoss
from posebench.metrics import instance_ar, pose_errors, recall_table

K = torch.tensor([[1075.65, 0, 360.0], [0, 1073.9, 270.0], [0, 0, 1]], device=DEVICE)


def _poses(n):
    R = random_rotations(n, seed=1).float().to(DEVICE)
    t = torch.randn(n, 3, device=DEVICE) * 40 + torch.tensor([0, 0, 750.0], device=DEVICE)
    return R, t


def _df(err, bank, oi):
    d = {k: v.cpu().numpy() for k, v in err.items()}
    d.update(diameter=bank.diameters[oi].cpu().numpy(), img_w=np.full(len(oi), 720.0),
             sym_class=np.asarray(bank.sym_class)[oi.cpu().numpy()])
    return pd.DataFrame(d)


def test_gt_pose_gives_zero_error_and_full_recall(banks):
    full, sampled, _ = banks
    n = 2 * len(OBJECTS)
    oi = torch.arange(n, device=DEVICE) % len(OBJECTS)
    R, t = _poses(n)
    err = pose_errors(R, t, R, t, K.expand(n, 3, 3), oi, full, sampled)
    for k in ("mssd", "mspd", "add", "adds", "te"):
        assert err[k].abs().max() < 1e-2, (k, err[k].max())
    assert err["re"].max() < 0.1  # float32 acos near 1
    df = _df(err, full, oi)
    row = recall_table(df).iloc[0]
    assert row.AR == 1.0 and row["ADD(-S)_0.1d"] == 1.0
    assert np.allclose(instance_ar(df), 1.0)


def test_symmetric_pose_is_not_penalised(banks):
    """Rotating the GT by a listed symmetry gives ~0 MSSD/MSPD/re but nonzero ADD (symmetry-unaware)."""
    full, sampled, _ = banks
    oi_list = [i for i, c in enumerate(full.sym_class) if c != "none"]
    oi = torch.tensor(oi_list, device=DEVICE)
    R, t = _poses(len(oi))
    S = torch.stack([full.sym[i, 7 if full.sym_class[i] == "continuous" else 1] for i in oi_list])  # non-identity
    R_sym = R @ S[:, :3, :3]
    t_sym = t + (R @ S[:, :3, 3:4])[:, :, 0]
    err = pose_errors(R_sym, t_sym, R, t, K.expand(len(oi), 3, 3), oi, full, sampled)
    assert err["mssd"].max() < 1.0, err["mssd"]
    assert err["re"].max() < 0.5, err["re"]
    assert (err["add"] > 1.0).all(), err["add"]  # plain ADD does see the difference


def test_translation_offset_measured_exactly(banks):
    full, sampled, _ = banks
    oi = torch.tensor([full.index[18]], device=DEVICE)
    R, t = _poses(1)
    err = pose_errors(R, t + torch.tensor([[10.0, 0, 0]], device=DEVICE), R, t, K[None], oi, full, sampled)
    assert abs(err["mssd"].item() - 10.0) < 1e-2 and abs(err["te"].item() - 10.0) < 1e-2
    assert abs(err["add"].item() - 10.0) < 1e-2


def test_pm_sym_loss_invariant_to_symmetry(banks):
    _, _, lb = banks
    oi_list = [i for i, c in enumerate(lb.sym_class) if c != "none"]
    oi = torch.tensor(oi_list, device=DEVICE)
    R, _ = _poses(len(oi))
    S = torch.stack([lb.sym[i, 3 if lb.sym_class[i] == "continuous" else 1, :3, :3] for i in oi_list])
    loss_sym = PoseLoss(LossConfig(rot="pm_sym"), lb).rotation(R @ S, R, oi)
    loss_pm = PoseLoss(LossConfig(rot="pm"), lb).rotation(R @ S, R, oi)
    loss_geo = PoseLoss(LossConfig(rot="geodesic"), lb).rotation(R @ S, R, oi)
    assert loss_sym.max() < 1e-4, loss_sym
    assert (loss_pm > 0.05).all() and (loss_geo > 0.3).all()


def test_all_losses_zero_at_gt_and_differentiable(banks):
    _, _, lb = banks
    oi = torch.arange(len(OBJECTS), device=DEVICE)
    R, _ = _poses(len(OBJECTS))
    for kind in ("quat_mse", "geodesic", "pm", "pm_sym"):
        x = torch.cat([R[:, :, 0], R[:, :, 1]], 1).clone().requires_grad_(True)
        from posebench.geometry import rot6d_to_matrix
        l = PoseLoss(LossConfig(rot=kind), lb).rotation(rot6d_to_matrix(x), R, oi)
        assert l.max() < 1e-2, (kind, l)
        x2 = (x.detach() + 0.3 * torch.randn_like(x)).requires_grad_(True)
        PoseLoss(LossConfig(rot=kind), lb).rotation(rot6d_to_matrix(x2), R, oi).mean().backward()
        assert torch.isfinite(x2.grad).all() and x2.grad.abs().sum() > 0, kind
