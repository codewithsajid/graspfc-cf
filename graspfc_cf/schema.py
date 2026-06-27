"""Record types for the counterfactual benchmark.

A counterfactual instance is a single grasp pose scored twice on the same scene:
once on the clear cloud and once after a solid obstacle is dropped into the
approach corridor. Only the obstacle changes. The planner relabels the edited
scene, so the two variants carry planner-verified labels that a pose lookup
cannot tell apart.

Three instance kinds make up the release:

  CFPair        one grasp, the clear variant (feasible) and one obstacle-inserted
                variant (infeasible) at the identical pose.
  GradedGroup   one grasp, the obstacle slid through several offsets from blocking
                to harmless, so a model must track where the obstacle is.
  (natural)     the original GraspNet grasp with no obstacle, used only for the
                no-intervention AUROC reference.

Each record references a GraspNet-1B scene by identifier and stores the obstacle
geometry, not the scene points, which stay under the GraspNet-1B license. The
loader materialises the obstacle points and adds them to the downloaded scene
cloud at audit time (see dataset.py). The synthetic smoke sample stores its
clouds inline so the harness runs with nothing downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── grasp ─────────────────────────────────────────────────────────────────────
@dataclass
class Grasp:
    """A 6-DOF parallel-jaw grasp in the robot-base frame.

    pose is the 4x4 homogeneous gripper transform; approach is its +z axis after
    the PyBullet gripper remap, i.e. the direction the hand travels down the
    corridor. width and score come straight from the GraspNet annotation.
    """
    pose: np.ndarray          # (4, 4)
    width: float
    score: float

    @property
    def position(self) -> np.ndarray:
        return self.pose[:3, 3]

    @property
    def approach(self) -> np.ndarray:
        # Gripper remap used by the labelling pipeline: local +z -> approach.
        remap = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)
        return (self.pose[:3, :3] @ remap)[:, 2]


# ── obstacle ──────────────────────────────────────────────────────────────────
@dataclass
class Obstacle:
    """A solid body inserted into the scene.

    kind selects the surface sampler; params holds its dimensions (box ->
    half_extents (3,), sphere -> radius, lshape -> two stacked half_extents).
    family records which intervention split this obstacle belongs to (corridor,
    resting, transit, shape, placement, size, standoff).
    """
    kind: str                                  # "box" | "sphere" | "lshape"
    params: Dict[str, object]
    position: np.ndarray                       # (3,) center in robot-base frame
    family: str = "corridor"
    quat: Optional[np.ndarray] = None          # (4,) xyzw; None = axis aligned

    def points(self, n: int = 512, seed: int = 0) -> np.ndarray:
        """Sample surface points so a point-cloud model sees the obstacle."""
        rng = np.random.RandomState(seed)
        if self.kind == "box":
            pts = _box_surface(np.asarray(self.params["half_extents"], np.float32), n, rng)
        elif self.kind == "sphere":
            pts = _sphere_surface(float(self.params["radius"]), n, rng)
        elif self.kind == "lshape":
            h1 = np.asarray(self.params["half_extents"], np.float32)
            h2 = np.asarray(self.params["half_extents_2"], np.float32)
            o2 = np.asarray(self.params.get("offset_2", (0, 0, 0)), np.float32)
            pts = np.concatenate([_box_surface(h1, n // 2, rng),
                                  _box_surface(h2, n - n // 2, rng) + o2], axis=0)
        else:
            raise ValueError(f"unknown obstacle kind: {self.kind}")
        if self.quat is not None:
            pts = pts @ _quat_to_matrix(self.quat).T
        return (pts + self.position).astype(np.float32)


# ── instances ─────────────────────────────────────────────────────────────────
@dataclass
class SceneRef:
    """GraspNet-1B identifiers locating the underlying scene and grasp."""
    scene_id: int
    camera: str
    ann_id: int
    obj_id: int
    grasp_index: int

    def cloud_key(self) -> str:
        return f"{self.scene_id:04d}_{self.camera}_{self.ann_id:04d}"


@dataclass
class CFPair:
    pair_id: str
    ref: SceneRef
    grasp: Grasp
    obstacle: Obstacle
    clear_label: float = 1.0          # planner: feasible on the clear cloud
    obstacle_label: float = 0.0       # planner: infeasible once the box is in
    failure_mode: str = "blocked_approach"   # binding constraint that flips
    split: str = "novel"
    # Inline clouds, present only in the self-contained smoke sample.
    clear_points: Optional[np.ndarray] = None     # (N, 3)
    clear_seg: Optional[np.ndarray] = None         # (N,)


@dataclass
class GradedOffset:
    offset_cm: float
    obstacle: Obstacle
    label: float
    reason: str


@dataclass
class GradedGroup:
    group_id: str
    ref: SceneRef
    grasp: Grasp
    offsets: List[GradedOffset] = field(default_factory=list)
    split: str = "novel"
    clear_points: Optional[np.ndarray] = None
    clear_seg: Optional[np.ndarray] = None


# ── geometry helpers ──────────────────────────────────────────────────────────
def _box_surface(half: np.ndarray, n: int, rng) -> np.ndarray:
    """Uniform-ish points on the six faces of an axis-aligned box."""
    pts = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32) * half
    face = rng.randint(0, 3, size=n)
    sign = rng.choice([-1.0, 1.0], size=n)
    pts[np.arange(n), face] = sign * half[face]
    return pts


def _sphere_surface(radius: float, n: int, rng) -> np.ndarray:
    v = rng.normal(size=(n, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return v * radius


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)
