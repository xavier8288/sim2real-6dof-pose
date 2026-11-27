"""Shared pytest helpers: puts code/ on sys.path, generates random rotations, and provides session fixtures
that load the local T-LESS copy and build ObjectBanks (metric/loss tests need Final/data/tless)."""
import sys
from pathlib import Path

import pytest
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from posebench.config import FINAL_DIR  # noqa: E402
from posebench.data.bop_dataset import BopDataset  # noqa: E402
from posebench.objects import ObjectBank  # noqa: E402

OBJECTS = [1, 4, 5, 18, 20, 21]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def random_rotations(n: int, seed: int = 0) -> torch.Tensor:
    """Uniform random rotations, float64 (cast with .float() where needed)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).view(n, 3, 3)


@pytest.fixture(scope="session")
def bop():
    return BopDataset(FINAL_DIR / "data" / "tless")


@pytest.fixture(scope="session")
def banks(bop):
    full = ObjectBank.build(bop, OBJECTS, 0, 360).to(DEVICE)
    sampled = ObjectBank.build(bop, OBJECTS, 1000, 1).to(DEVICE)
    loss = ObjectBank.build(bop, OBJECTS, 500, 36).to(DEVICE)
    return full, sampled, loss
