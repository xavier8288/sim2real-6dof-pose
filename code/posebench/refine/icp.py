"""Trimmed point-to-point ICP refinement of a predicted 6D pose against the observed depth of the crop.

Used in paper Section 4.6. Two implementations of the same algorithm: ICPRefiner (one instance at a time, simple
reference used by the unit tests) and BatchedICPRefiner (padded batches on the GPU, used for the experiments).

Per instance:
  scene points  S: the crop's valid depth pixels back-projected to camera coordinates (mm), using the crop box and
                K (crop pixel x <-> image u = (x - out/2) * size/out + cx). Restricted to a depth window of one object
                diameter around the initial translation's z. Variant "oracle" additionally restricts S to the GT
                visible mask (upper bound that removes segmentation errors; NOT available at test time).
  model points  M: dense model-surface points (models_eval vertices), of which only the points VISIBLE under the
                current pose are matched (z-buffer on a coarse grid in crop coordinates, recomputed every iteration).
  iteration k:  transform M by the current pose; for every scene point find its nearest visible model point;
                keep pairs closer than tau_k (trimming; tau_k decays geometrically from tau_start*d to tau_end*d);
                closed-form rigid update (Kabsch / Umeyama without scale) that maps the matched model points onto the
                scene points; compose with the current pose.
  fitness:      fraction of visible model points with a scene point within tau_end*d, and RMSE of those distances,
                evaluated at every reported iteration (also at k=0, i.e. for the unrefined pose).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class ICPConfig:
    report_iters: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 20)
    tau_start: float = 0.2      # x diameter
    tau_end: float = 0.05       # x diameter
    tau_decay_iters: int = 5    # tau reaches tau_end after this many iterations
    window: float = 1.0         # depth window half-width around initial z, x diameter
    min_pairs: int = 30         # skip the update if fewer trimmed correspondences
    vis_grid: int = 64          # z-buffer resolution over the crop
    vis_eps: float = 0.03       # visibility tolerance behind the z-buffer front, x diameter
    max_scene: int = 4000
    max_model: int = 3000
    out_size: int = 128
    variants: tuple[str, ...] = field(default=("crop", "oracle"))
    translation_only: bool = False  # keep R fixed; update t by the trimmed mean residual (BatchedICPRefiner only)

    def tau(self, k: int) -> float:
        """Trimming threshold (x diameter) used in iteration k = 1, 2, ...

        Starts loose (0.2d) so that a coarse initial pose still finds correspondences, then tightens
        geometrically to 0.05d so that outliers (clutter, flying pixels) are rejected near convergence.
        """
        if k >= self.tau_decay_iters:
            return self.tau_end
        r = (self.tau_end / self.tau_start) ** (1.0 / (self.tau_decay_iters - 1))
        return self.tau_start * r ** (k - 1)


def kabsch(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """R, t minimising sum ||R a_i + t - b_i||^2 (A, B: (n, 3))."""
    # centre both point sets; the rotation comes from the SVD of the cross-covariance matrix H
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = torch.linalg.svd(H)
    # d = -1 would give a reflection (det = -1); flipping the last singular direction forces a proper rotation
    d = torch.sign(torch.det(Vt.T @ U.T))
    D = torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d]))
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def backproject(depth_mm: np.ndarray, box: np.ndarray, K: np.ndarray, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Crop depth (out, out) -> (M, 3) camera points (mm) and the flat pixel indices they come from."""
    # crop pixel -> original image pixel (inverse of the crop affine), then pinhole back-projection with depth z
    cx, cy, size = box
    s = size / out_size
    ys, xs = np.nonzero(depth_mm > 0)
    z = depth_mm[ys, xs]
    u = (xs - out_size / 2.0) * s + cx
    v = (ys - out_size / 2.0) * s + cy
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return X, ys * out_size + xs


def kabsch_weighted(A: torch.Tensor, B: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched weighted Kabsch. A, B: (b, n, 3); w: (b, n) in {0, 1}. Returns R (b, 3, 3), t (b, 3)."""
    ws = w.sum(1, keepdim=True).clamp_min(1.0)
    ca = (A * w[..., None]).sum(1) / ws
    cb = (B * w[..., None]).sum(1) / ws
    H = ((A - ca[:, None]) * w[..., None]).transpose(1, 2) @ (B - cb[:, None])
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], 1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    return R, cb - (R @ ca[..., None])[..., 0]


class BatchedICPRefiner:
    """Same algorithm as ICPRefiner, vectorised over a batch of instances (padded point sets with validity masks)."""

    def __init__(self, cfg: ICPConfig, device: torch.device):
        self.cfg, self.dev = cfg, device

    def visible(self, P, Mval, K, box, diam):
        """(b, n) mask of model points that face the camera: project them to a coarse grid over the crop, keep the
        nearest depth per cell (z-buffer), and accept points within vis_eps * diameter behind that front."""
        b, n, _ = P.shape
        g = self.cfg.vis_grid
        z = P[..., 2].clamp_min(1e-6)
        u = K[:, 0, 0, None] * P[..., 0] / z + K[:, 0, 2, None]
        v = K[:, 1, 1, None] * P[..., 1] / z + K[:, 1, 2, None]
        gx = ((u - box[:, 0, None]) / box[:, 2, None] * g + g / 2).floor().long()
        gy = ((v - box[:, 1, None]) / box[:, 2, None] * g + g / 2).floor().long()
        inside = Mval & (gx >= 0) & (gx < g) & (gy >= 0) & (gy < g) & (P[..., 2] > 0)
        cell = gy.clamp(0, g - 1) * g + gx.clamp(0, g - 1) + torch.arange(b, device=P.device)[:, None] * g * g
        # one flat z-buffer for the whole batch: each instance owns g*g consecutive cells
        zmin = torch.full((b * g * g,), float("inf"), device=P.device)
        zmin = zmin.scatter_reduce(0, cell[inside], P[..., 2][inside], reduce="amin")
        return inside & (P[..., 2] <= zmin[cell] + self.cfg.vis_eps * diam[:, None])

    @torch.no_grad()
    def refine(self, R0, t0, S, Sval, M, Mval, K, box, diam) -> dict[int, dict]:
        """All tensors batched on device: R0 (b,3,3), t0 (b,3), S (b,ms,3)+Sval, M (b,nm,3)+Mval, K, box (b,3),
        diam (b,). Returns {k: {R, t, fitness, rmse, n_pairs, n_scene}} with (b,) / (b,3,3) numpy arrays."""
        cfg = self.cfg
        R, t = R0.clone(), t0.clone()
        # crude segmentation: keep scene points within one diameter (in depth) of the initial object centre
        Sval = Sval & ((S[..., 2] - t[:, 2, None]).abs() < cfg.window * diam[:, None])
        n_scene = Sval.sum(1)
        out, n_pairs = {}, torch.zeros(len(R), device=R.device)
        big = 1e9  # distance assigned to padded/invisible points so they are never the nearest neighbour
        for k in range(max(cfg.report_iters) + 1):
            P = M @ R.transpose(1, 2) + t[:, None]
            vis = self.visible(P, Mval, K, box, diam)
            D = torch.cdist(S, P)                                   # (b, ms, nm)
            D = D.masked_fill(~vis[:, None, :], big).masked_fill(~Sval[..., None], big)
            # record the pose and its fitness before the update of iteration k (k = 0: the network's own pose)
            if k in cfg.report_iters:
                dm = D.min(1).values                                # per visible model point: nearest scene point
                inl = (dm < cfg.tau_end * diam[:, None]) & vis
                nvis = vis.sum(1).clamp_min(1)
                fit = torch.where(vis.sum(1) > 0, inl.sum(1) / nvis, torch.zeros_like(nvis, dtype=torch.float32))
                rmse = torch.sqrt((dm.pow(2) * inl).sum(1) / inl.sum(1).clamp_min(1))
                rmse = torch.where(inl.sum(1) > 0, rmse, torch.full_like(rmse, float("nan")))
                out[k] = {"R": R.cpu().numpy(), "t": t.cpu().numpy(), "fitness": fit.cpu().numpy(),
                          "rmse": rmse.cpu().numpy(), "n_pairs": n_pairs.cpu().numpy().astype(int),
                          "n_scene": n_scene.cpu().numpy().astype(int)}
            if k == max(cfg.report_iters):
                break
            d, nn = D.min(2)                                        # per scene point: nearest visible model point
            keep = (d < cfg.tau(k + 1) * diam[:, None]) & Sval
            n_pairs = keep.sum(1).float()
            # instances with too few correspondences keep their pose (identity update) for this iteration
            ok = (n_pairs >= cfg.min_pairs) & (vis.sum(1) >= cfg.min_pairs)
            A = torch.gather(P, 1, nn[..., None].expand(-1, -1, 3))
            if cfg.translation_only:
                # translation-only variant: shift by the mean residual of the kept pairs, rotation unchanged
                w = keep.float()[..., None]
                dt = ((S - A) * w).sum(1) / w.sum(1).clamp_min(1.0)
                dR = torch.eye(3, device=R.device).expand(len(R), 3, 3).contiguous()
            else:
                dR, dt = kabsch_weighted(A, S, keep.float())
            eye = torch.eye(3, device=R.device).expand_as(dR)
            dR = torch.where(ok[:, None, None], dR, eye)
            dt = torch.where(ok[:, None], dt, torch.zeros_like(dt))
            # compose the increment with the current pose: x -> dR (R x + t) + dt
            R, t = dR @ R, (dR @ t[..., None])[..., 0] + dt
            n_pairs = torch.where(ok, n_pairs, torch.zeros_like(n_pairs))
        return out


class ICPRefiner:
    """Unbatched reference implementation (one instance, NumPy inputs); see the module docstring."""

    def __init__(self, cfg: ICPConfig, device: torch.device):
        self.cfg, self.dev = cfg, device

    def visible(self, P: torch.Tensor, K: torch.Tensor, box: torch.Tensor, diameter: float) -> torch.Tensor:
        """Boolean mask of camera-frame points P (N, 3) that are front-most in a coarse z-buffer over the crop."""
        g = self.cfg.vis_grid
        u = K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]
        v = K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]
        gx = ((u - box[0]) / box[2] * g + g / 2).floor().long()
        gy = ((v - box[1]) / box[2] * g + g / 2).floor().long()
        inside = (gx >= 0) & (gx < g) & (gy >= 0) & (gy < g) & (P[:, 2] > 0)
        cell = (gy.clamp(0, g - 1) * g + gx.clamp(0, g - 1))
        zmin = torch.full((g * g,), float("inf"), device=P.device)
        zmin = zmin.scatter_reduce(0, cell[inside], P[inside, 2], reduce="amin")
        return inside & (P[:, 2] <= zmin[cell] + self.cfg.vis_eps * diameter)

    def fitness(self, P_vis: torch.Tensor, S: torch.Tensor, diameter: float) -> tuple[float, float]:
        """(fraction of visible model points within tau_end*d of a scene point, RMSE of those inlier distances)."""
        if P_vis.shape[0] == 0 or S.shape[0] == 0:
            return 0.0, float("nan")
        d = torch.cdist(P_vis, S).min(1).values
        inl = d < self.cfg.tau_end * diameter
        return float(inl.float().mean()), float(d[inl].pow(2).mean().sqrt()) if inl.any() else float("nan")

    @torch.no_grad()
    def refine(self, R0: np.ndarray, t0: np.ndarray, scene: np.ndarray, model: np.ndarray, K: np.ndarray,
               box: np.ndarray, diameter: float) -> dict[int, dict]:
        """Returns {k: {R, t, fitness, rmse, n_pairs}} for k in cfg.report_iters."""
        cfg, dev = self.cfg, self.dev
        R = torch.as_tensor(R0, dtype=torch.float32, device=dev)
        t = torch.as_tensor(t0, dtype=torch.float32, device=dev)
        M = torch.as_tensor(model, dtype=torch.float32, device=dev)
        Kt = torch.as_tensor(K, dtype=torch.float32, device=dev)
        bt = torch.as_tensor(box, dtype=torch.float32, device=dev)
        S = torch.as_tensor(scene, dtype=torch.float32, device=dev)
        S = S[(S[:, 2] - t[2]).abs() < cfg.window * diameter]
        out, n_pairs = {}, 0
        for k in range(max(cfg.report_iters) + 1):
            P = M @ R.T + t
            vis = self.visible(P, Kt, bt, diameter)
            if k in cfg.report_iters:
                f, rmse = self.fitness(P[vis], S, diameter)
                out[k] = {"R": R.cpu().numpy(), "t": t.cpu().numpy(), "fitness": f, "rmse": rmse,
                          "n_pairs": n_pairs, "n_scene": int(S.shape[0])}
            if k == max(cfg.report_iters):
                break
            Pv = P[vis]
            if Pv.shape[0] < cfg.min_pairs or S.shape[0] < cfg.min_pairs:
                n_pairs = 0
                continue
            d, nn = torch.cdist(S, Pv).min(1)
            keep = d < cfg.tau(k + 1) * diameter
            n_pairs = int(keep.sum())
            if n_pairs < cfg.min_pairs:
                continue
            dR, dt = kabsch(Pv[nn[keep]], S[keep])
            R, t = dR @ R, dR @ t + dt
        return out
