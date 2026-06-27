"""GraspFC-CF: a planner-verified counterfactual benchmark for grasp feasibility.

The public surface, in the order you use it:

    from graspfc_cf import CFBenchmark, audit, format_report
    from graspfc_cf import SceneBlindBaseline, ClearanceReadout

    bench = CFBenchmark.load("data/sample")          # or --scenes-dir for the full set
    report = audit(SceneBlindBaseline(), bench)      # a pose-only model -> chance
    print(format_report(report, "scene-blind"))

Wrap your own model behind the Predictor protocol (one score() method) and pass
it to audit() to get its CF-pair AUROC, within-grasp AUROC, and pick-clear
accuracy. No planner is involved.
"""

from .audit import audit, format_report
from .dataset import CFBenchmark, GroupSample, PairSample
from .metrics import (cf_pair_auroc, natural_auroc, pick_clear_accuracy,
                      summarize, within_grasp_auroc)
from .predictor import ClearanceReadout, Predictor, SceneBlindBaseline
from .schema import CFPair, GradedGroup, Grasp, Obstacle, SceneRef

__version__ = "0.1.0"

__all__ = [
    "CFBenchmark", "PairSample", "GroupSample",
    "audit", "format_report",
    "Predictor", "SceneBlindBaseline", "ClearanceReadout",
    "cf_pair_auroc", "within_grasp_auroc", "pick_clear_accuracy",
    "natural_auroc", "summarize",
    "Grasp", "Obstacle", "CFPair", "GradedGroup", "SceneRef",
]
