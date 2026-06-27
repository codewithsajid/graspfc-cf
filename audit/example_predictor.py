"""Template for auditing your own model.

Implement score() to return p(feasible) for a grasp and a point cloud, then point
the audit CLI at this file:

    python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes \
        --predictor audit.example_predictor:load

The harness calls score() twice per pair, once on the clear cloud and once after
the released obstacle points are added, at the same grasp pose. Your model has to
read the cloud to tell them apart; a pose-only model scores chance. Nothing here
touches a planner.
"""

from typing import Optional

import numpy as np

from graspfc_cf import Grasp


class MyPredictor:
    def __init__(self):
        # Load weights, build the network, set eval mode here.
        # e.g. self.net = torch.load(...).eval()
        pass

    def score(self, grasp: Grasp, points: np.ndarray,
              seg: Optional[np.ndarray] = None) -> float:
        # Featurise (grasp, points) the way your model expects and return
        # p(feasible) in [0, 1]. The placeholder below is a clearance heuristic
        # so the template runs out of the box; replace it with your forward pass.
        g = grasp.position
        a = grasp.approach / (np.linalg.norm(grasp.approach) + 1e-9)
        d = points - g
        along = d @ a
        radial = np.linalg.norm(d - np.outer(along, a), axis=1)
        in_corridor = radial[(along < 0) & (along > -0.12)]
        clearance = float(in_corridor.min()) if in_corridor.size else 0.1
        return float(1.0 / (1.0 + np.exp(-60.0 * (clearance - 0.04))))


def load():
    return MyPredictor()
