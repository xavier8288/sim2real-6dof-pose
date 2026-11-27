"""Unit tests for the data pipeline: each depth-noise mode (holes hit the target ratio, flying pixels stay on
the boundary, Gaussian std, low-res blocks), robust reference depth and K-shot sampling."""
import numpy as np

from posebench.data.depth_noise import DepthNoiseConfig, DepthNoiseInjector
from posebench.data.torch_dataset import reference_depth, select_fewshot


def _scene(size=128):
    yy, xx = np.mgrid[:size, :size]
    mask = (xx - 64) ** 2 + (yy - 64) ** 2 < 30 ** 2
    depth = np.where(mask, 750.0, 900.0).astype(np.float32)
    return depth, mask


def test_holes_match_target_ratio_inside_mask():
    depth, mask = _scene()
    for target in (0.02, 0.1, 0.3):
        inj = DepthNoiseInjector(DepthNoiseConfig(modes=("holes",), p_apply=1.0,
                                                  hole_ratio_samples=np.array([target])))
        out = inj(depth, mask, np.random.default_rng(0))
        ratio = (out[mask] == 0).mean()
        assert abs(ratio - target) < 0.02, (target, ratio)


def test_flying_pixels_only_on_boundary_and_between_surfaces():
    depth, mask = _scene()
    inj = DepthNoiseInjector(DepthNoiseConfig(modes=("flying",), p_apply=1.0, flying_p_max=1.0))
    out = inj(depth, mask, np.random.default_rng(1))
    changed = out != depth
    import cv2
    k = np.ones((5, 5), np.uint8)
    band = (cv2.dilate(mask.astype(np.uint8), k) > 0) & ~(cv2.erode(mask.astype(np.uint8), k) > 0)
    assert changed.any() and not (changed & ~band).any()
    assert (out[changed] >= 750).all() and (out[changed] <= 900).all()


def test_gaussian_noise_std_matches_model():
    depth = np.full((256, 256), 800.0, np.float32)
    cfg = DepthNoiseConfig(modes=("gaussian",), p_apply=1.0)
    out = DepthNoiseInjector(cfg)(depth, np.ones_like(depth, bool), np.random.default_rng(2))
    expected = cfg.gauss_a_mm + cfg.gauss_b_mm * 0.8 ** 2
    assert abs((out - depth).std() - expected) < 0.05 * expected


def test_reference_depth_robust_to_holes():
    depth, mask = _scene()
    depth[60:70, 60:70] = 0
    assert reference_depth(depth) == 750.0


def test_fewshot_nested_and_balanced():
    obj = np.repeat([1, 4, 18], 100)
    s5, s10 = select_fewshot(obj, 5, 0), select_fewshot(obj, 10, 0)
    assert set(s5) <= set(s10)
    assert all((obj[s10] == o).sum() == 10 for o in (1, 4, 18))


def test_lowres_is_blocky_and_preserves_values():
    depth, mask = _scene()
    depth = depth + np.random.default_rng(0).random(depth.shape).astype(np.float32)  # unique values
    inj = DepthNoiseInjector(DepthNoiseConfig(modes=("lowres",), p_apply=1.0, lowres_f_min=4, lowres_f_max=4))
    out = inj(depth, mask, np.random.default_rng(3))
    assert set(np.unique(out)) <= set(np.unique(depth))  # nearest-neighbour: no interpolated fake depths
    assert len(np.unique(out)) <= (128 // 4) ** 2
