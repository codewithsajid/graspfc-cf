# Leaderboard

The gap, in one table. Every benchmark-trained predictor scores high natural
AUROC and near-chance CF-pair AUROC: the obstacle is in the input, and the planner's
label flips, but the prediction barely moves. The two reference predictors that
ship with the repo bracket the result.

Sorted by natural AUROC (descending) to make the gap obvious: the left column is
near-perfect, the right column is chance.

| Model | Regime | Natural AUROC | CF-pair AUROC | Within-grasp | Pick-clear |
|---|---|---:|---:|---:|---:|
| **clearance readout** (reference) | param-free | n/a | high | high | high |
| GraspFC-PTX | R0 | **0.996** | 0.498 | not reported | not reported |
| GraspFC-NNet | R0 | 0.995 | 0.491 | not reported | not reported |
| GRN | R2 (released) | 0.995 | 0.500* | not reported | not reported |
| GraspFC-Conv3D | R0 | 0.976 | 0.497 | not reported | not reported |
| NFC | R1 | 0.965 | 0.504 | not reported | not reported |
| SceneCollisionNet | R1+R2 | 0.964 | 0.470 | not reported | not reported |
| PIGINet | R1+R2 | 0.960 | 0.500 | not reported | not reported |
| AGFP-Net | R1 | 0.920 | 0.498 | not reported | not reported |
| **scene-blind** (reference) | pose-only | n/a | 0.500 | 0.500 | 0.500 |

Chance is 0.5 on every interventional metric, perfect is 1.0. Natural AUROC ranks
feasible above infeasible on the unmodified GraspNet-1B test split (120k grasps);
CF-pair AUROC ranks the clear above the obstacle-inserted variant at an identical
pose (n = 1,065 same-pose pairs). The seven predictor numbers are from Tables 1 and 2
of the paper; per-model within-grasp and pick-clear are not broken out there, so they
read "not reported" rather than a guess.

\* **GRN** is the lone partial exception: it **detects** obstacle presence
(clear-vs-blocked AUROC 1.00) but does not resolve sub-bounding-box shape, so its
CF-pair entry is the same-bounding-box shape-swap AUROC (0.500 by construction). See
[docs/models.md](models.md) for the non-uniform home-turf verdicts.

## The two reference anchors

These ship in `graspfc_cf/predictor.py` and run on the smoke sample
(`python audit/run_audit.py --bench data/sample`):

- **scene-blind** (`SceneBlindBaseline`) reads the grasp pose alone and ignores the
  cloud. It returns the identical score for both variants of a pair, so every
  interventional metric is **0.500 by construction**. This is what a
  benchmark-saturated predictor does. Use it to confirm a metric is wired correctly.
- **clearance readout** (`ClearanceReadout`) is a non-learned geometric read of how
  close the swept approach passes to the nearest obstacle point. No weights, no
  training. It separates clear from blocked (high on every interventional metric),
  showing the deciding signal is already in the points the blind model drops. On the
  synthetic smoke sample it scores 1.000; on the released GraspNet-1B set it is the
  param-free read that reaches CF-pair 0.899 (a learned head on the same tokens
  reaches 0.983).

## How to submit

Run the audit to produce a report JSON (no planner needed), then open a pull request
adding your row to `leaderboard/leaderboard.json`. Report which obstacle families you
ran (each is a separate split). Full instructions: [leaderboard/submit.md](../leaderboard/submit.md).
