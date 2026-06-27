"""The predictor interface plus two reference predictors.

To audit a model, wrap it so that score() returns p(feasible) in [0, 1] for a
grasp and a point cloud. The harness calls score() twice per pair, once on the
clear cloud and once after the obstacle points are added, and never touches a
planner.

Two references ship with the benchmark and bracket the result:

  SceneBlindBaseline    scores from the grasp pose alone and ignores the cloud.
                        This is what a benchmark-saturated predictor does; it
                        lands at chance on every interventional metric.
  ClearanceReadout      a non-learned geometric read: how close does the swept
                        approach pass to the nearest obstacle point. No weights,
                        no training. It separates clear from blocked and shows
                        the signal is present in the input the blind model drops.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np

from .schema import Grasp


@runtime_checkable
class Predictor(Protocol):
    """Anything with this method can be audited."""

    def score(self, grasp: Grasp, points: np.ndarray,
              seg: Optional[np.ndarray] = None) -> float:
        """Return p(feasible) in [0, 1] for this grasp on this cloud."""
        ...


# ── reference: the pose shortcut ──────────────────────────────────────────────
class SceneBlindBaseline:
    """Reads the grasp, not the scene.

    The score is a smooth function of pose height and approach tilt, the cues a
    natural feasibility distribution rewards, and is completely independent of
    the cloud argument. Because the clear and obstacle variants share a pose, it
    returns the identical number for both, so every interventional metric is
    chance by construction. Use it to confirm a metric is wired up correctly: a
    blind model must score 0.5.
    """

    def score(self, grasp: Grasp, points: np.ndarray,
              seg: Optional[np.ndarray] = None) -> float:
        z = float(grasp.position[2])
        tilt = float(abs(grasp.approach[2]))           # 1 = straight down
        logit = 4.0 * (z - 0.05) + 2.0 * (tilt - 0.5)
        return 1.0 / (1.0 + np.exp(-logit))


# ── reference: the clearance readout ──────────────────────────────────────────
class ClearanceReadout:
    """Minimum clearance between the approach segment and the cloud.

    Models the gripper travelling from a pre-grasp standoff down to the grasp
    point along the approach axis, and measures the closest any scene point comes
    to that segment. A point inside the gripper radius means the path is blocked,
    so the score drops. This is the param-free geometric read the paper uses to
    show the collision signal is already in the points; a learned clearance head
    sharpens it but does not create it.
    """

    def __init__(self, standoff: float = 0.10, gripper_radius: float = 0.04):
        self.standoff = standoff
        self.gripper_radius = gripper_radius

    def score(self, grasp: Grasp, points: np.ndarray,
              seg: Optional[np.ndarray] = None) -> float:
        if points is None or len(points) == 0:
            return 0.5
        g = grasp.position.astype(np.float64)
        a = grasp.approach.astype(np.float64)
        a /= np.linalg.norm(a) + 1e-9
        start = g - a * self.standoff                  # pre-grasp standoff
        clearance = _segment_point_min_distance(start, g, points.astype(np.float64))
        # Map clearance to a probability: blocked (<= radius) -> low, open -> high.
        logit = 60.0 * (clearance - self.gripper_radius)
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))))


def _segment_point_min_distance(p0: np.ndarray, p1: np.ndarray,
                                pts: np.ndarray) -> float:
    """Smallest distance from any point in pts to the segment p0->p1."""
    seg = p1 - p0
    L2 = float(seg @ seg) + 1e-12
    t = np.clip((pts - p0) @ seg / L2, 0.0, 1.0)
    proj = p0[None, :] + t[:, None] * seg[None, :]
    return float(np.sqrt(((pts - proj) ** 2).sum(axis=1)).min())
