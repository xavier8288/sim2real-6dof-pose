"""Unit tests for ICP: Kabsch recovers a known transform, refinement converges from a perturbed pose, the
ground truth is a fixed point, and the batched refiner matches the reference implementation."""
import numpy as np
import torch

from posebench.refine.icp import ICPConfig, ICPRefiner, backproject, kabsch


def _rot(axis, deg):
    a = np.radians(deg)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


def test_kabsch_recovers_transform():
    rng = np.random.default_rng(0)
    A = torch.tensor(rng.normal(size=(100, 3)), dtype=torch.float64)
    R = torch.tensor(_rot([1, 2, 3], 40))
    B = A @ R.T + torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    Re, te = kabsch(A, B)
    assert torch.allclose(Re, R, atol=1e-8) and torch.allclose(te, torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), atol=1e-8)


def _box_scene(R, t, K, out=128):
    """Synthetic object (unit-ish box surface, mm) and its rendered visible points as 'scene'."""
    rng = np.random.default_rng(1)
    pts = rng.uniform(-40, 40, size=(20000, 3))
    ax = rng.integers(0, 3, 20000)
    pts[np.arange(20000), ax] = np.sign(rng.uniform(-1, 1, 20000)) * 40  # points on the 6 faces
    P = pts @ R.T + t
    uv = (K @ P.T).T
    uv = uv[:, :2] / uv[:, 2:]
    box = np.array([uv[:, 0].mean(), uv[:, 1].mean(), 1.5 * np.ptp(uv, 0).max()])
    x = ((uv[:, 0] - box[0]) / box[2] * out + out / 2).astype(int)
    y = ((uv[:, 1] - box[1]) / box[2] * out + out / 2).astype(int)
    depth = np.full((out, out), np.inf)
    np.minimum.at(depth, (y, x), P[:, 2])
    depth[np.isinf(depth)] = 0
    return pts, depth, box


def test_icp_converges_from_small_perturbation_and_gt_is_fixed_point():
    K = np.array([[1075.6, 0, 360.0], [0, 1073.9, 270.0], [0, 0, 1]])
    R_gt, t_gt = _rot([0.3, 1, 0.2], 25), np.array([10.0, -20.0, 650.0])
    model, depth, box = _box_scene(R_gt, t_gt, K)
    scene, _ = backproject(depth, box, K, 128)
    ref = ICPRefiner(ICPConfig(report_iters=(0, 20)), torch.device("cpu"))
    diam = 80 * np.sqrt(3)
    out = ref.refine(R_gt, t_gt, scene, model, K, box, diam)
    assert np.linalg.norm(out[20]["t"] - t_gt) < 2.0
    R0, t0 = _rot([1, 0, 0], 6) @ R_gt, t_gt + np.array([5.0, -4.0, 12.0])
    out = ref.refine(R0, t0, scene, model, K, box, diam)
    err0 = np.linalg.norm(t0 - t_gt)
    err20 = np.linalg.norm(out[20]["t"] - t_gt)
    ang20 = np.degrees(np.arccos(np.clip((np.trace(out[20]["R"].T @ R_gt) - 1) / 2, -1, 1)))
    assert err20 < 0.3 * err0 and ang20 < 3.0
    assert out[20]["fitness"] > out[0]["fitness"]


def test_batched_matches_reference_with_padding():
    from posebench.refine.icp import BatchedICPRefiner
    K = np.array([[1075.6, 0, 360.0], [0, 1073.9, 270.0], [0, 0, 1]])
    cfg = ICPConfig(report_iters=(0, 3, 10))
    cases = []
    for j, (ang, dt) in enumerate([(5, [4.0, -3.0, 10.0]), (9, [-6.0, 2.0, -8.0])]):
        R_gt, t_gt = _rot([0.3, 1, 0.2 + j], 25 + 10 * j), np.array([10.0, -20.0, 650.0 + 50 * j])
        model, depth, box = _box_scene(R_gt, t_gt, K)
        scene, _ = backproject(depth, box, K, 128)
        scene = scene[: 1500 + 500 * j]          # different sizes -> padding
        model = model[: 2000 - 300 * j]
        cases.append((_rot([1, 0, 0], ang) @ R_gt, t_gt + np.array(dt), scene, model, box))
    diam = 80 * np.sqrt(3)
    ref = ICPRefiner(cfg, torch.device("cpu"))
    want = [ref.refine(R0, t0, s, m, K, b, diam) for R0, t0, s, m, b in cases]
    ms, nm = max(len(c[2]) for c in cases), max(len(c[3]) for c in cases)
    pad = lambda a, n: np.concatenate([a, np.zeros((n - len(a), 3))])  # noqa: E731
    T = lambda x: torch.tensor(np.stack(x), dtype=torch.float32)  # noqa: E731
    got = BatchedICPRefiner(cfg, torch.device("cpu")).refine(
        T([c[0] for c in cases]), T([c[1] for c in cases]), T([pad(c[2], ms) for c in cases]),
        torch.tensor([[i < len(c[2]) for i in range(ms)] for c in cases]), T([pad(c[3], nm) for c in cases]),
        torch.tensor([[i < len(c[3]) for i in range(nm)] for c in cases]), T([K, K]), T([c[4] for c in cases]),
        torch.tensor([diam, diam], dtype=torch.float32))
    for b in range(2):
        for k in cfg.report_iters:
            assert np.allclose(got[k]["t"][b], want[b][k]["t"], atol=0.05), (b, k)
            assert np.allclose(got[k]["R"][b], want[b][k]["R"], atol=1e-3), (b, k)
            assert abs(got[k]["fitness"][b] - want[b][k]["fitness"]) < 5e-3  # a few points exactly at the inlier threshold
