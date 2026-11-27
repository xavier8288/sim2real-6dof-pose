"""Unit tests for posebench.geometry: rotation parametrisations, allocentric conversion and translation
encoding round trips."""
import torch

from conftest import random_rotations
from posebench.geometry import (allo_to_ego, decode_translation, ego_to_allo, encode_translation,
                                geodesic_angle, matrix_to_quaternion, matrix_to_rot6d, rot6d_to_matrix,
                                view_rotation)


def test_rot6d_roundtrip():
    R = random_rotations(64).double()
    assert torch.allclose(rot6d_to_matrix(matrix_to_rot6d(R)), R, atol=1e-10)


def test_rot6d_output_is_rotation():
    R = rot6d_to_matrix(torch.randn(64, 6, dtype=torch.float64))
    eye = torch.eye(3, dtype=torch.float64).expand(64, 3, 3)
    assert torch.allclose(R.transpose(1, 2) @ R, eye, atol=1e-10)
    assert torch.allclose(torch.linalg.det(R), torch.ones(64, dtype=torch.float64), atol=1e-10)


def test_view_rotation_maps_axis_to_ray():
    t = torch.randn(32, 3, dtype=torch.float64) * 100 + torch.tensor([0, 0, 800.0], dtype=torch.float64)
    Rv = view_rotation(t)
    z = torch.tensor([0, 0, 1.0], dtype=torch.float64)
    assert torch.allclose(Rv @ z, t / t.norm(dim=1, keepdim=True), atol=1e-10)


def test_allo_ego_roundtrip():
    R = random_rotations(32).double()
    t = torch.randn(32, 3, dtype=torch.float64) * 100 + torch.tensor([0, 0, 800.0], dtype=torch.float64)
    assert torch.allclose(allo_to_ego(ego_to_allo(R, t), t), R, atol=1e-10)


def test_quaternion_consistent_with_matrix():
    R = random_rotations(128).double()
    q = matrix_to_quaternion(R)
    w, x, y, z = q.unbind(1)
    R2 = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    assert torch.allclose(R, R2, atol=1e-8)
    assert (q[:, 0] >= 0).all()


def test_geodesic_known_angle():
    from posebench.geometry import axis_angle_to_matrix
    ang = torch.linspace(0.1, 3.0, 10, dtype=torch.float64)
    R = axis_angle_to_matrix(torch.tensor([[0, 1.0, 0]], dtype=torch.float64).expand(10, 3), ang)
    eye = torch.eye(3, dtype=torch.float64).expand(10, 3, 3)
    assert torch.allclose(geodesic_angle(eye, R), ang, atol=1e-5)


def test_translation_roundtrip():
    B = 16
    t = torch.randn(B, 3, dtype=torch.float64) * 50 + torch.tensor([0, 0, 750.0], dtype=torch.float64)
    K = torch.tensor([[1075.6, 0, 360], [0, 1073.9, 270], [0, 0, 1]], dtype=torch.float64).expand(B, 3, 3)
    box = torch.tensor([[350.0, 260.0, 120.0]], dtype=torch.float64).expand(B, 3)
    d_ref = torch.full((B,), 730.0, dtype=torch.float64)
    assert torch.allclose(decode_translation(encode_translation(t, K, box, d_ref), K, box, d_ref), t, atol=1e-8)
