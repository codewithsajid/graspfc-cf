<h1 align="center">GraspFC-CF</h1>
<p align="center"><b>Grasp-Feasibility Predictors Are Collision-Blind:<br>A Planner-Verified Counterfactual Benchmark</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/benchmark-GraspNet--1B-1b75bb.svg">
  <img src="https://img.shields.io/badge/python-3.9%2B-3776ab.svg">
  <img src="https://img.shields.io/badge/license-MIT-green.svg">
  <img src="https://img.shields.io/badge/audit-no%20planner%20needed-444.svg">
</p>

<p align="center">
  <img src="assets/blind_vs_safe.gif" width="92%">
</p>
<p align="center"><sub>Same scene, same 20 candidate grasps, two screeners. Left: the pose-shortcut pick
drives into the corridor obstacle, a planner-verified collision. Right: a scene-aware
pick reaches a clear grasp. Isaac Sim replay; robot poses are exact PyBullet forward
kinematics.</sub></p>

A grasp is feasible only if the arm can reach the pose **and** the path is clear.
Today's predictors answer almost entirely from the grasp pose. Seven score 0.92 to
0.996 AUROC on a real point-cloud benchmark, yet under a same-pose obstacle
insertion, the collision term that decides 57.8% of infeasibility, every one falls
to chance (counterfactual AUROC 0.47 to 0.504). The obstacle is visible in the input
and flips the planner's label, but flips no prediction.

This repo releases the **counterfactual benchmark**, the **three interventional
metrics**, the **relabeling pipeline**, and an **audit harness that measures
obstacle-awareness with no motion planner in the loop**.

<p align="center">
  <img src="assets/hero_cf_pair.png" width="74%">
</p>
<p align="center"><sub>One grasp on a real GraspNet-1B scene, scored twice. The only change is a box added
to the approach corridor (red). The planner flips feasible to infeasible; the model
returns the identical <i>p</i>(feasible).</sub></p>

## Audit your own model (no planner)

Wrap your model behind one `score()` method and run it on the released pairs:

```python
from graspfc_cf import CFBenchmark, audit, format_report
from graspfc_cf import SceneBlindBaseline, ClearanceReadout

bench = CFBenchmark.load("data/sample")          # or data/cf + --scenes-dir for the full set
print(format_report(audit(SceneBlindBaseline(), bench), "scene-blind"))
print(format_report(audit(ClearanceReadout(), bench), "clearance readout"))
```

```
== scene-blind ==          CF-pair AUROC 0.500   pick-clear 0.500   within-grasp 0.500
== clearance readout ==    CF-pair AUROC 1.000   pick-clear 1.000   within-grasp 1.000
```

A pose lookup scores the clear and obstacle-inserted variants identically, so it is
**chance by construction**; a geometric read of the same points separates them.
Scoring the 1,065-pair set takes under a minute, against roughly 45 minutes of
planner time. Plug in your network with [`audit/example_predictor.py`](audit/example_predictor.py);
the three metrics are defined in [`docs/protocol.md`](docs/protocol.md).

| Metric | Question | Chance |
|---|---|---|
| CF-pair AUROC | Rank the clear variant above its obstacle-inserted twin at the same pose | 0.5 |
| Within-grasp AUROC | Inside one grasp, rank the feasible obstacle offsets above the infeasible ones | 0.5 |
| Pick-clear accuracy | Of two same-pose candidates, is the clear one scored higher | 0.5 |

## The collapse is universal

Every predictor is high on the natural benchmark and at chance on the same-pose
counterfactual, whether trained from scratch, re-implemented, or run from released
weights.

| Model | Input | Params | Regime | Natural | CF-pair |
|---|---|---:|:--:|---:|---:|
| GraspFC-NNet | pose + crop | 1.65M | R0 | 0.995 | 0.491 |
| GraspFC-Conv3D | pose + voxels | 9.7M | R0 | 0.976 | 0.497 |
| GraspFC-PTX | pose + cloud | 9.0M | R0 | 0.996 | 0.498 |
| SceneCollisionNet | voxels | 26M | R1+R2 | 0.964 | 0.470 |
| PIGINet | tokens | 31M | R1+R2 | 0.960 | 0.500 |
| NFC | depth | 22.8k | R1 | 0.965 | 0.504 |
| AGFP-Net | depth views | 33M | R1 | 0.920 | 0.498 |
| GRN | box + pose | 2.3M | R2 | 0.995 | 0.500\* |

<sub>R0 trained from scratch on our labels, R1 published representation re-implemented on our labels, R2 authors' released weights on their own data. \*GRN detects an inserted box but is blind to its sub-bounding-box shape. The collapse is placement-invariant and, for a max-pooled encoder, exact by PointNet's critical-point-set theorem. Full taxonomy and per-model verdicts: <a href="docs/models.md">docs/models.md</a>.</sub>

## On released weights, in each model's own environment

The failure also appears when published models run from their own released weights on
their own benchmarks, so it is not a re-implementation artifact.

<p align="center">
  <img src="assets/grn_panda.gif" width="49%">
  <img src="assets/pr2_kitchen.gif" width="49%">
</p>
<p align="center"><sub>Real predictions in each model's own scene. Left: GRN's panda_3d_4 (scene_00003). GRN
drops pitch, so a pole pitched 40 degrees into the corridor reads as an upright, clear
box and it scores the grasp feasible (<b>p = 0.85</b>); the arm follows it into the
lean. Its documented 72.5% tilt false-clear. Right: PIGINet's exact PR2 kitchen; the
corridor box does not move its score (<b>clear p = 0.87, with box p = 0.90</b>, AUROC
0.47).</sub></p>

More natural data does not help (CF-pair 0.498) and the deployed model is unpatchable
across five recipes, yet training the same architecture from scratch on counterfactual
labels recovers it (0.991), and a clearance-aware tokenization of the same points
reaches 0.983. Clearance must be supervised, not inherited from recognition or
reconstruction.

## What is here

| | |
|---|---|
| **Benchmark** | Same-pose counterfactual pairs, graded obstacle-offset groups, and held-out shape / placement / size / standoff / resting / transit splits over public GraspNet-1B scenes, with planner-verified labels and a [datasheet](docs/datasheet.md). |
| **Metrics** | CF-pair AUROC, within-grasp AUROC, pick-clear accuracy, with bootstrap CIs. |
| **Audit harness** | Score any predictor on the released pairs with no planner. Scene-blind and clearance references bracket the result. |
| **Relabeling pipeline** | The RRT-Connect Franka oracle that made the labels. Regenerate a new obstacle family from one geometry spec; the only step that calls a planner. |

```
graspfc_cf/   audit package: schema, dataset, metrics, predictor, audit
audit/        run_audit.py CLI + example_predictor.py template
relabel/      planner-verified relabeling pipeline (oracle, obstacles, driver)
data/         sample/ smoke set + download.py + schema notes
docs/         datasheet, protocol, models, reproduce, leaderboard
```

## Setup and use

```bash
cd graspfc-cf
pip install -e .                                    # numpy, scipy, scikit-learn (CPU)
python audit/run_audit.py --bench data/sample       # references on the smoke sample

# audit your own model on the full set
python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes \
    --predictor audit.example_predictor:load --split novel

# regenerate labels for a new obstacle family (needs pybullet; the only planner step)
python relabel/relabel.py --family corridor --out data/cf \
    --grasps-dir <valid_grasps> --clouds-dir <pcs_aligned> --rows rows.json
```

## Data

Annotations are light (grasp poses, obstacle specs, planner labels) and reference
GraspNet-1B scenes by identifier; the scenes stay under the GraspNet-1B license and
download separately. `data/sample/` is self-contained synthetic and runs with nothing
downloaded. Schema and steps: [data/README.md](data/README.md).

> **Status.** Code, harness, and pipeline are here. The annotations, trained
> checkpoints, and a public leaderboard are hosted separately; paste links into
> [`data/sources.json`](data/sources.json) and `python data/download.py` (`--models`
> for weights) fetches them. Until then the harness runs on the bundled sample.

## License

Released under the MIT License (see [LICENSE](LICENSE)); the benchmark derives from
GraspNet-1Billion, whose scenes remain under its license.
