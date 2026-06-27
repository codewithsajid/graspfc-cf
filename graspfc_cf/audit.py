"""Run a predictor over the benchmark and assemble its interventional scores.

This is the whole point of the release: a model's obstacle-awareness is measured
here, with no motion planner in the loop. For each same-pose pair the predictor
scores the clear cloud and the obstacle-inserted cloud; for each graded group it
scores every offset. The three metrics fall out of those numbers.

A scene-blind predictor lands at chance on all three. The report it produces is
the row a submission posts to the leaderboard.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import metrics
from .dataset import CFBenchmark
from .predictor import Predictor


def audit(predictor: Predictor, bench: CFBenchmark, split: Optional[str] = None,
          n_boot: int = 2000, per_family: bool = True,
          progress: bool = False) -> Dict[str, object]:
    """Score predictor on bench and return the report dict."""
    clear_scores: List[float] = []
    obst_scores: List[float] = []
    families: List[str] = []

    pairs = list(bench.iter_pairs(split=split))
    for i, s in enumerate(pairs):
        clear_scores.append(_clip01(predictor.score(s.grasp, s.clear_points, s.clear_seg)))
        obst_scores.append(_clip01(predictor.score(s.grasp, s.inserted_points, s.inserted_seg)))
        families.append(s.family)
        if progress and (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(pairs)} pairs")

    group_scores: List[List[float]] = []
    group_labels: List[List[float]] = []
    for g in bench.iter_groups(split=split):
        scores, labels = [], []
        for obstacle_points, label in g.offsets:
            pts = np.concatenate([g.clear_points, obstacle_points], axis=0)
            scores.append(_clip01(predictor.score(g.grasp, pts, None)))
            labels.append(label)
        group_scores.append(scores)
        group_labels.append(labels)

    report = metrics.summarize(clear_scores, obst_scores,
                               group_scores, group_labels, n_boot=n_boot)
    report["split"] = split or "all"

    if per_family and families:
        fam = np.asarray(families)
        cs = np.asarray(clear_scores)
        os_ = np.asarray(obst_scores)
        report["per_family"] = {
            f: {
                "n_pairs": int((fam == f).sum()),
                "cf_pair_auroc": metrics.cf_pair_auroc(cs[fam == f], os_[fam == f]),
                "pick_clear_accuracy": metrics.pick_clear_accuracy(cs[fam == f], os_[fam == f]),
            }
            for f in sorted(set(families))
        }
    return report


def format_report(report: Dict[str, object], name: str = "predictor") -> str:
    """Pretty single-block summary for the console."""
    lines = [f"== {name} =="]
    cf = report.get("cf_pair_auroc", float("nan"))
    ci = report.get("cf_pair_auroc_ci95", [float("nan"), float("nan")])
    lines.append(f"  CF-pair AUROC        {cf:.3f}  (95% CI {ci[0]:.3f}-{ci[1]:.3f})")
    lines.append(f"  pick-clear accuracy  {report.get('pick_clear_accuracy', float('nan')):.3f}")
    if "within_grasp_auroc" in report:
        lines.append(f"  within-grasp AUROC   {report['within_grasp_auroc']:.3f}")
    lines.append(f"  n_pairs={report.get('n_pairs', 0)}  split={report.get('split')}")
    if "per_family" in report:
        lines.append("  per family:")
        for f, m in report["per_family"].items():
            lines.append(f"    {f:12s}  CF-pair {m['cf_pair_auroc']:.3f}  "
                         f"pick-clear {m['pick_clear_accuracy']:.3f}  (n={m['n_pairs']})")
    return "\n".join(lines)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))
