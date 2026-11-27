"""Differentiable rotation / translation parametrisations (torch, batched).

Conventions:
  * Rotation matrices act on column vectors; x_cam = R @ x_model + t (BOP).
  * 6D rotation representation: the first two columns of R (Zhou et al., CVPR 2019), orthonormalised with
    Gram-Schmidt.
  * Allocentric rotation: R_ego = R_view(t) @ R_allo, where R_view rotates the optical axis onto the ray through
    the object centre. For object-centred crops the appearance depends on R_allo, not on R_ego.
  * Translation (depth-anchored, crop-relative):
        dx = (u - box_cx) / box_size,  dy = (v - box_cy) / box_size,  dz = (t_z - d_ref) / Z_SCALE_MM
    with (u, v) the projection of the object centre, the crop box in original-image pixels, and d_ref a robust
    reference depth measured from the (possibly noisy) input depth crop.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# Depth offsets are predicted in units of 100 mm, so the network output is of order 1.
Z_SCALE_MM = 100.0


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """(B, 6) -> (B, 3, 3). Columns b1, b2 from Gram-Schmidt, b3 = b1 x b2."""
    # The 6D representation is continuous on SO(3), unlike quaternions or Euler angles (Zhou et al., 2019):
    # any 6 numbers map to a valid rotation, and nearby outputs map to nearby rotations.
    a1, a2 = x[:, 0:3], x[:, 3:6]
    b1 = F.normalize(a1, dim=1)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=2)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) -> (B, 6): the first two columns (inverse of rot6d_to_matrix for valid rotations)."""
    return torch.cat([R[:, :, 0], R[:, :, 1]], dim=1)


def axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues. axis (B, 3) unit, angle (B,) -> (B, 3, 3)."""
    # R = I + sin(a) K + (1 - cos(a)) K^2, with K the skew-symmetric cross-product matrix of the axis
    B = axis.shape[0]
    K = torch.zeros(B, 3, 3, dtype=axis.dtype, device=axis.device)
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device).expand(B, 3, 3)
    return eye + s * K + (1.0 - c) * (K @ K)


def view_rotation(t: torch.Tensor) -> torch.Tensor:
    """Rotation mapping the optical axis (0,0,1) onto the ray t/|t|. t: (B, 3) -> (B, 3, 3)."""
    v = F.normalize(t, dim=1)
    z = torch.zeros_like(v)
    z[:, 2] = 1.0
    # rotation axis = z x v, angle = atan2(|z x v|, z . v). When v is parallel to z the axis is undefined,
    # so an arbitrary axis (x) is used instead.
    axis = torch.cross(z, v, dim=1)
    sin = axis.norm(dim=1)
    cos = v[:, 2]
    angle = torch.atan2(sin, cos)
    axis = torch.where(sin[:, None] > 1e-8, axis / sin.clamp_min(1e-8)[:, None], torch.tensor([1.0, 0.0, 0.0],
                                                                                             device=t.device, dtype=t.dtype))
    return axis_angle_to_matrix(axis, angle)


def ego_to_allo(R_ego: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Camera-frame rotation -> rotation relative to the viewing ray (the regression target)."""
    return view_rotation(t).transpose(1, 2) @ R_ego


def allo_to_ego(R_allo: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Predicted ray-relative rotation -> camera-frame rotation, given the (predicted) translation."""
    return view_rotation(t) @ R_allo


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) -> (B, 4) unit quaternion (w, x, y, z), w >= 0. Numerically stable branch selection."""
    # Four algebraically equivalent formulas exist; each is unstable when its leading term is near 0.
    # Compute all four and pick, per sample, the one with the largest leading term (trace or a diagonal entry).
    m = R
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    cands = torch.stack([
        torch.stack([1 + tr, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], 1),
        torch.stack([m[:, 2, 1] - m[:, 1, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], m[:, 0, 1] + m[:, 1, 0],
                     m[:, 0, 2] + m[:, 2, 0]], 1),
        torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                     m[:, 1, 2] + m[:, 2, 1]], 1),
        torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1],
                     1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1),
    ], dim=1)  # (B, 4 candidates, 4)
    diag = torch.stack([tr, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], dim=1)
    idx = diag.argmax(dim=1)
    q = cands[torch.arange(R.shape[0], device=R.device), idx]
    q = F.normalize(q, dim=1)
    return torch.where(q[:, :1] < 0, -q, q)  # q and -q are the same rotation; fix the sign for a unique output


def geodesic_angle(R1: torch.Tensor, R2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Angle (rad) of R1^T R2, (B,)."""
    tr = (R1.transpose(1, 2) @ R2).diagonal(dim1=1, dim2=2).sum(-1)
    # clamp slightly inside [-1, 1]: acos has an infinite gradient at +-1, which would produce NaNs in training
    return torch.acos(((tr - 1.0) / 2.0).clamp(-1.0 + eps, 1.0 - eps))


def encode_translation(t: torch.Tensor, K: torch.Tensor, box: torch.Tensor, d_ref: torch.Tensor) -> torch.Tensor:
    """t (B,3) mm, K (B,3,3), box (B,3) = [cx, cy, size] px, d_ref (B,) mm -> (B,3) [dx, dy, dz]."""
    # project the 3D centre to pixels, then express it relative to the crop box, and depth relative to d_ref
    uvw = (K @ t[:, :, None])[:, :, 0]
    uv = uvw[:, :2] / uvw[:, 2:3]
    dxy = (uv - box[:, :2]) / box[:, 2:3]
    dz = (t[:, 2] - d_ref) / Z_SCALE_MM
    return torch.cat([dxy, dz[:, None]], dim=1)


def decode_translation(d: torch.Tensor, K: torch.Tensor, box: torch.Tensor, d_ref: torch.Tensor) -> torch.Tensor:
    """Inverse of encode_translation: pixel centre + depth -> 3D point by pinhole back-projection."""
    uv = box[:, :2] + d[:, :2] * box[:, 2:3]
    z = d_ref + d[:, 2] * Z_SCALE_MM
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    x = (uv[:, 0] - cx) * z / fx
    y = (uv[:, 1] - cy) * z / fy
    return torch.stack([x, y, z], dim=1)
