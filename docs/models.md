# The predictor zoo

Eight predictors, four architectures' worth of representations, three evidence
regimes. Every one scores high natural AUROC and chance CF-pair AUROC: the gap is
the finding. This document gives the table, the regimes, the representation-to-failure
taxonomy, and where each model lives.

## The models

| Model | Input | Params | Regime | Natural | CF-pair |
|---|---|---:|---|---:|---:|
| GraspFC-NNet | pose+crop | 1.65M | R0 | 0.995 | 0.491 |
| GraspFC-Conv3D | pose+voxels | 9.7M | R0 | 0.976 | 0.497 |
| GraspFC-PTX | pose+cloud (PTv3) | 9.0M | R0 | **0.996** | 0.498 |
| SceneCollisionNet | voxels | 26M | R1+R2 | 0.964 | 0.470 |
| PIGINet | tokens | 31M | R1+R2 | 0.960 | 0.500 |
| NFC | depth | 22.8k | R1 | 0.965 | 0.504 |
| AGFP-Net | depth views | 33M | R1 | 0.920 | 0.498 |
| GRN | box+pose | 2.3M | R2 (released only) | 0.995 | 0.500* |

Natural AUROC ranks feasible above infeasible on the unmodified GraspNet-1B test
split (120k grasps, 91,365 infeasible); CF-pair AUROC ranks the clear above the
obstacle-inserted variant at an identical pose (n = 1,065 same-pose pairs). Chance
0.5. *GRN, run on its own panda_3d_4 benchmark, **detects** obstacle presence but
does not resolve sub-bounding-box shape; its entry is the same-bounding-box
shape-swap AUROC (see below). Numbers are from Tables 1 and 2 of the paper.

These methods originally report different, non-AUROC metrics on their own data
(SceneCollisionNet accuracy 93.2%, AP 0.990; PIGINet validation accuracy 0.89 with an
80% planning-time reduction; NFC accuracy 93.6%; AGFP-Net planner success 90 to 100%;
GRN F1 0.939/0.940/0.995). Re-scored here under one natural AUROC, every
benchmark-trained predictor is high (0.92 to 0.996) yet exactly chance CF-pair.

## The three evidence regimes

We keep three regimes distinct throughout so every breadth claim is exact about what
was actually run.

- **R0, Ours.** Models we built and trained from scratch on the GraspNet planner
  labels. These are the three GraspFC classifiers (`GraspFC-NNet`, `GraspFC-Conv3D`,
  `GraspFC-PTX`), the feasibility predictors of the audited benchmark.
- **R1, Re-implementation.** A published *representation* re-implemented and trained
  on our labels under one protocol (shared oracle, splits, and loss). This tests the
  representation, not the authors' deployed system, and is stated as a caveat. We
  port each faithfully: PIGINet is reconstructed from the released checkpoint and
  configuration and strict-loads its released head (66/66 tensors, zero mismatches);
  SceneCollisionNet is ported line-for-line from the released NVlabs source; NFC and
  AGFP-Net follow their published descriptions (no public code or weights).
- **R2, Released weights / home-turf.** The authors' *released checkpoint* run on the
  authors' *own* data or benchmark, which removes the re-implementation caveat.
  Available only where weights and data are public.

SceneCollisionNet and PIGINet are **R1 + R2**: re-implemented for the shared table,
and also run from released weights on their own data. GRN is **R2 only** (released
weights, its own panda_3d_4 benchmark; its IK+FCL labeler is not released).

### Released-weights results (home-turf)

Run from the authors' released weights on the authors' own data, with no
re-implementation caveat (Table 4 of the paper). Each model first reproduces its own
published headline, then collapses under one causal edit.

| Model (released) | Authors' headline, reproduced | Native | Interv. | Reads |
|---|---|---:|---:|---|
| GRN | F1 0.939/0.940/0.995, obstruction MAE 0.028 | 0.995 | 0.500 | bounding box only |
| SceneCollisionNet | trajectory acc 93.2%, AP 0.990 | 0.969 | 0.821 | 12.5 cm voxel |
| PIGINet (kitchen) | val plan-feasibility acc 0.89 (TPR 0.90, TNR 0.88), 80% plan-time cut | 0.86 | 0.470 | object tokens |

"Native" is our own AUROC on their data; "Interv." is the counterfactual score (GRN
and SceneCollisionNet: same-bounding-box shape swap; PIGINet: insert-a-box on its
kitchen). Both are AUROC, chance 0.5.

### The home-turf verdicts are NOT uniform

This is important and easy to misread: the three released-weights systems fail in
**three different ways**, not all to chance.

- **PIGINet (exact released architecture, its PR2 kitchen):** does not track the
  corridor at all. Replaying the authors' saved 35-body scene and strict-loading
  the released head, it calls a planner-blocked pick feasible 90% of the time
  (ground truth 0%) over 450 counterfactual pairs; clear-vs-blocked AUROC 0.47.
  Because it predicts feasibility for whole action sequences, the protocol extends
  unchanged to multi-step plans.
- **SceneCollisionNet (released checkpoint, its ACRONYM scenes):** degraded and
  miscalibrated, not flat non-responsive. It detects presence (removing the obstacle
  drops the collision score 0.67 to 0.12), but its contact boundary is mush: the held
  object scores 0.66 overlapping, 0.59 just-touching, 0.46 at a 6 cm clear gap, where
  an ideal checker steps sharply from 1 to 0 (contact-boundary precision only 21%).
  The same-bounding-box shape swap moves it only to AUROC 0.821 at 12.5 cm voxels.
- **GRN (released checkpoint, its panda_3d_4 benchmark):** **detects presence.**
  It responds to an inserted box (feasibility 1.00 to 0.00, clear-vs-blocked AUROC
  1.00) and tracks bounding-box clearance monotonically. What it does not resolve is
  **sub-bounding-box shape**: a box and its inscribed same-bounding-box ellipsoid
  score identically, so the shape-swap AUROC is exactly 0.500 *by construction* (its
  input is a box). Shape is decisive for 14% of configurations; two further geometry
  holes (out-of-plane tilt 72.5% false-clear, concavity 100% false-block) are
  detailed in the paper supplement.

The common thread is that each stops resolving geometry below its own
representation's resolution — not a uniform fall to chance for the same reason.

## Representation-to-failure taxonomy

For each model, the coarsest collision geometry its representation can resolve, and
the mechanism behind the collapse. Geometry below that resolution is invisible.

| Model | Resolves at | Natural | CF-pair | Why it stops there |
|---|---|---:|---:|---|
| GraspFC-NNet | crop pool | 0.995 | 0.491 | global pool over the grasp-local crop |
| GraspFC-Conv3D | voxel grid | 0.976 | 0.497 | sub-voxel geometry averaged out |
| GraspFC-PTX | point pool | 0.996 | 0.498 | max-pooled feature moves, but not in a readable direction |
| SceneCollisionNet | 12.5 cm voxel | 0.964 | 0.470 | contact boundary below the cell size |
| PIGINet | object token | 0.960 | 0.500 | obstacle is one pose-keyed token |
| NFC | 2-channel depth | 0.965 | 0.504 | rides the shortcut despite its neighbor channel |
| AGFP-Net | 5-view depth | 0.920 | 0.498 | visible in all views, score doesn't track it |
| GRN (released) | box + yaw | 0.995 | 0.500* | detects the box, not the shape inside it |

For a max-pooled point encoder, PointNet's critical-point-set theorem is sometimes
read as guaranteeing this by construction. It does not: the theorem only holds when
no inserted point raises any pooled channel, which is a condition on the learned
per-point map, not on the geometry. We measured it directly on GraspFC-NNet's
max-pooled branch: the obstacle raises 31.5 of 256 channels and moves the pooled
feature *more* than mean pooling would (0.174 vs. 0.099). The feature moves; what it
lacks is a consistent direction toward "infeasible" (mean cosine alignment to the
readable direction +0.043). The other backbones (voxel, token, transformer,
depth-view) have no single global pool, and the same pattern — response without
the right sign — appears in all of them.

### It is not explained by pretraining

Response to the obstacle doesn't depend on how the encoder was pretrained (Table 3
of the paper, frozen-encoder response to a feasibility-flipping obstacle):

| Encoder | Supervision | Delta-feature | Probe R-squared |
|---|---|---:|---:|
| PointNet++ | recognition | -0.014 | 0.03 |
| PointNeXt-S | recognition | +0.001 | 0.05 |
| PTv3 | feasibility | +0.002 | 0.01 |
| Clearance tokens (ours) | clearance | **+1.48** | **0.71** |

Recognition-pretrained encoders, a self-supervised-pretrained backbone (Sonata), and
an encoder trained from scratch on the task all score low alike (selectivity -0.014
to +0.002; linear-probe R-squared <= 0.05). A clearance-aware tokenization of the
*same* points moves strongly and is readable (+1.48, R-squared 0.71), and a
clearance-supervised readout reaches CF-pair 0.983 — the deciding evidence is in the
input, but nothing in recognition or reconstruction training extracts it. The two
reference predictors that ship in this repo, `SceneBlindBaseline` (pose-only,
chance) and `ClearanceReadout` (param-free geometric read, high), bracket exactly
this contrast.

## Where each model lives

- **GraspFC-NNet / Conv3D / PTX** (R0): a separate feasibility benchmark, the audited
  natural-accuracy benchmark this counterfactual set extends. GraspFC-PTX uses a Point
  Transformer V3 backbone from [Pointcept](https://github.com/Pointcept/Pointcept).
- **SceneCollisionNet** (R1+R2): NVlabs released source and checkpoint
  (`b1_q2048_s32768_o1024`); meshes from ShapeNet / ACRONYM. The test scenes are not
  released, so the R2 scenes are recreations within the training bounds.
- **PIGINet** (R1+R2): `pigi_tools` pipeline is public, the network is reconstructed
  from the released checkpoints and wandb configuration (strict-loads 66/66 tensors);
  the authors' saved PR2 kitchen `scene.lisdf` is released and replayed 1:1.
- **NFC** (R1): no public code or weights; re-implemented from the published
  description.
- **AGFP-Net** (R1): no public code or weights; re-implemented from the published
  description.
- **GRN** (R2): released weights on HuggingFace, run on its own panda_3d_4 benchmark
  (also on HF). The IK+FCL labeler is not released, so the counterfactuals run our own
  scripts over the authors' data.

We redistribute only our counterfactual scripts over third-party data; their base
data and weights stay with the original authors under their licenses.

## See also

- [docs/protocol.md](protocol.md) for the metrics these numbers are computed with.
- [docs/leaderboard.md](leaderboard.md) for the same table sorted to make the gap
  obvious, plus the two reference predictors.
- The provenance record (`provenance.md` in the paper repository) is the source of
  truth for which model is which regime.
