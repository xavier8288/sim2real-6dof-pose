"""Reader for datasets in the BOP format (https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md).

Conventions (BOP):
  * Poses map model coordinates to camera coordinates: x_c = R @ x_m + t, with t in millimetres.
  * Depth PNGs are uint16; depth_mm = raw * depth_scale (depth_scale is stored per frame in scene_camera.json).
  * Ids in file names are zero-padded to 6 digits; ids in JSON keys are plain integers as strings.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import trimesh

# Splits recognised for T-LESS; others are accepted but not validated.
KNOWN_SPLITS = ("train_pbr", "train_primesense", "test_primesense", "train_render_reconst")


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass(frozen=True)
class PoseAnnotation:
    """One annotated object instance in one frame."""

    scene_id: int
    im_id: int
    inst_idx: int  # index within scene_gt[im_id]; also the suffix of mask files
    obj_id: int
    R: np.ndarray  # (3, 3) model -> camera rotation
    t: np.ndarray  # (3,) translation in mm
    bbox_obj: tuple[int, int, int, int]  # x, y, w, h of the full projected silhouette
    bbox_visib: tuple[int, int, int, int]  # x, y, w, h of the visible part
    visib_fract: float
    px_count_visib: int


@dataclass
class ObjectModel:
    """3D model of one object plus the metadata needed by symmetry-aware losses/metrics."""

    obj_id: int
    diameter: float  # mm
    points: np.ndarray  # (N, 3) mesh vertices in mm
    symmetries_discrete: list[np.ndarray] = field(default_factory=list)  # each (4, 4)
    symmetries_continuous: list[dict] = field(default_factory=list)  # {"axis": [..], "offset": [..]}

    @property
    def symmetry_class(self) -> str:
        """"continuous" (e.g. a cylinder), "discrete" (finitely many equivalent poses) or "none"."""
        if self.symmetries_continuous:
            return "continuous"
        if self.symmetries_discrete:
            return "discrete"
        return "none"

    def symmetry_transforms(self, continuous_steps: int = 36) -> np.ndarray:
        """Return the finite set of symmetry transformations as (K, 4, 4), identity first.

        Continuous rotational symmetries are discretised into `continuous_steps` rotations about the
        symmetry axis, and composed with every discrete symmetry (as in the BOP toolkit's MSSD/MSPD).
        """
        # The full symmetry group is {C @ D}: every discretised continuous rotation C combined with every discrete
        # symmetry D. Both lists start with the identity, so the identity is transform 0.
        discrete = [np.eye(4)] + [np.asarray(S, dtype=np.float64) for S in self.symmetries_discrete]
        continuous = [np.eye(4)]
        for sym in self.symmetries_continuous:
            axis = np.asarray(sym["axis"], dtype=np.float64)
            axis = axis / np.linalg.norm(axis)
            offset = np.asarray(sym["offset"], dtype=np.float64)
            for k in range(1, continuous_steps):
                angle = 2.0 * np.pi * k / continuous_steps
                R, _ = cv2.Rodrigues(axis * angle)
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = offset - R @ offset  # rotation about an axis through `offset`
                continuous.append(T)
        transforms = [C @ D for D in discrete for C in continuous]
        return np.stack(transforms, axis=0)


class BopScene:
    """Lazy accessor for one scene directory (e.g. data/tless/test_primesense/000001)."""

    def __init__(self, scene_dir: Path):
        self.scene_dir = Path(scene_dir)
        self.scene_id = int(self.scene_dir.name)
        for name in ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"):
            if not (self.scene_dir / name).is_file():
                raise FileNotFoundError(f"Missing {name} in {self.scene_dir}")

    @cached_property
    def camera(self) -> dict[int, dict]:
        return {int(k): v for k, v in _load_json(self.scene_dir / "scene_camera.json").items()}

    @cached_property
    def _gt(self) -> dict[int, list]:
        return {int(k): v for k, v in _load_json(self.scene_dir / "scene_gt.json").items()}

    @cached_property
    def _gt_info(self) -> dict[int, list]:
        return {int(k): v for k, v in _load_json(self.scene_dir / "scene_gt_info.json").items()}

    @property
    def im_ids(self) -> list[int]:
        return sorted(self.camera.keys())

    def K(self, im_id: int) -> np.ndarray:
        return np.asarray(self.camera[im_id]["cam_K"], dtype=np.float64).reshape(3, 3)

    def annotations(self, im_id: int) -> list[PoseAnnotation]:
        """All instances in one frame. scene_gt.json (pose) and scene_gt_info.json (boxes, visibility) list the
        instances in the same order, so they are zipped by position."""
        anns = []
        for idx, (gt, info) in enumerate(zip(self._gt[im_id], self._gt_info[im_id])):
            anns.append(
                PoseAnnotation(
                    scene_id=self.scene_id,
                    im_id=im_id,
                    inst_idx=idx,
                    obj_id=int(gt["obj_id"]),
                    R=np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3),
                    t=np.asarray(gt["cam_t_m2c"], dtype=np.float64).reshape(3),
                    bbox_obj=tuple(info["bbox_obj"]),
                    bbox_visib=tuple(info["bbox_visib"]),
                    visib_fract=float(info["visib_fract"]),
                    px_count_visib=int(info["px_count_visib"]),
                )
            )
        return anns

    def _find_image(self, sub: str, stem: str) -> Path:
        for ext in (".png", ".jpg", ".tif"):
            p = self.scene_dir / sub / f"{stem}{ext}"
            if p.is_file():
                return p
        raise FileNotFoundError(f"No image {sub}/{stem}.* in {self.scene_dir}")

    def rgb(self, im_id: int) -> np.ndarray:
        """RGB image, uint8 (H, W, 3)."""
        img = cv2.imread(str(self._find_image("rgb", f"{im_id:06d}")), cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def depth_mm(self, im_id: int) -> np.ndarray:
        """Depth in millimetres, float32 (H, W); 0 marks missing measurements."""
        raw = cv2.imread(str(self._find_image("depth", f"{im_id:06d}")), cv2.IMREAD_UNCHANGED)
        scale = float(self.camera[im_id].get("depth_scale", 1.0))
        return raw.astype(np.float32) * scale

    def mask(self, im_id: int, inst_idx: int, visible: bool = True) -> np.ndarray:
        """Boolean instance mask; `visible=True` uses mask_visib (occlusion-aware)."""
        sub = "mask_visib" if visible else "mask"
        m = cv2.imread(str(self._find_image(sub, f"{im_id:06d}_{inst_idx:06d}")), cv2.IMREAD_GRAYSCALE)
        return m > 0


class BopDataset:
    """Entry point for a BOP dataset root (e.g. Final/data/tless)."""

    def __init__(self, root: str | Path, models_subdir: str = "models_eval"):
        self.root = Path(root)
        self.models_dir = self.root / models_subdir
        if not (self.models_dir / "models_info.json").is_file():
            raise FileNotFoundError(f"models_info.json not found in {self.models_dir}")

    def splits(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("models"))

    def scenes(self, split: str) -> Iterator[BopScene]:
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        for d in sorted(split_dir.iterdir()):
            if d.is_dir() and d.name.isdigit():
                yield BopScene(d)

    def scene(self, split: str, scene_id: int) -> BopScene:
        return BopScene(self.root / split / f"{scene_id:06d}")

    @cached_property
    def models_info(self) -> dict[int, dict]:
        return {int(k): v for k, v in _load_json(self.models_dir / "models_info.json").items()}

    @property
    def obj_ids(self) -> list[int]:
        return sorted(self.models_info.keys())

    def object_model(self, obj_id: int) -> ObjectModel:
        """Load the evaluation mesh (models_eval/) and the BOP symmetry annotations from models_info.json."""
        info = self.models_info[obj_id]
        mesh = trimesh.load(self.models_dir / f"obj_{obj_id:06d}.ply", process=False)
        return ObjectModel(
            obj_id=obj_id,
            diameter=float(info["diameter"]),
            points=np.asarray(mesh.vertices, dtype=np.float64),
            symmetries_discrete=[np.asarray(S, dtype=np.float64).reshape(4, 4) for S in info.get("symmetries_discrete", [])],
            symmetries_continuous=list(info.get("symmetries_continuous", [])),
        )

    def test_targets(self, name: str = "test_targets_bop19.json") -> list[dict]:
        """The official BOP'19 list of test images/objects to evaluate (a subset of test_primesense)."""
        return _load_json(self.root / name)


def project_points(points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project (N, 3) model points with pose (R, t) and intrinsics K to (N, 2) pixel coordinates."""
    pc = points @ R.T + t
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3]
