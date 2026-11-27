"""Unit tests for K-shot sampling (nested, balanced) and the symmetry-aware hold-out used for fine-tuning
model selection."""
import numpy as np

from posebench.data.fewshot import holdout_indices, sym_rotation_distance
from posebench.data.torch_dataset import select_fewshot


def _rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def test_select_fewshot_nested_and_balanced():
    obj = np.repeat([1, 4], 100)
    a, b = select_fewshot(obj, 5, 0), select_fewshot(obj, 10, 0)
    assert set(a) <= set(b) and np.bincount(obj[b])[[1, 4]].tolist() == [10, 10]


def test_sym_distance_respects_symmetry():
    eye = np.eye(3)[None]
    flip = _rz(180)[None]
    assert np.isclose(sym_rotation_distance(eye, flip, eye)[0, 0], 180.0)
    assert np.isclose(sym_rotation_distance(eye, flip, np.stack([np.eye(3), _rz(180)]))[0, 0], 0.0, atol=1e-4)


def test_holdout_excludes_used_and_neighbours():
    angles = np.arange(0, 360, 2.0)          # turntable: 180 views 2 degrees apart
    R = np.stack([_rz(a) for a in angles])
    obj = np.ones(len(angles), int)
    ho = holdout_indices(obj, R, {1: np.eye(3)[None]}, k_max=5, seeds=[0], min_deg=7.0)
    used = select_fewshot(obj, 5, 0)
    assert not set(ho) & set(used)
    d = sym_rotation_distance(R[ho], R[used], np.eye(3)[None]).min(1)
    assert d.min() > 7.0 and len(ho) > 0
