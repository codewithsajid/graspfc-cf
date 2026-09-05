# Datasheet for GraspFC-CF

A "Datasheets for Datasets" (Gebru et al., 2021) record for the planner-verified
counterfactual benchmark released with *Auditing Grasp Feasibility Predictors with
Planner-Verified Counterfactuals*. It extends a separate audited natural-accuracy
feasibility benchmark with a same-pose obstacle contrast, the one piece of evidence
the natural distribution does not contain.

All labels are produced in simulation by a motion planner. The intended use is to
**audit obstacle-awareness** of feasibility predictors, **not** to certify
deployment safety on a real robot.

## Motivation

**For what purpose was the dataset created?**
Learned grasp-feasibility predictors report near-perfect accuracy (0.92 to 0.996
AUROC) on point-cloud benchmarks, yet collision decides 64.3% of infeasible
grasps (49.0% blocked transit, 15.3% blocked approach; reachability is the other
35.7%). A naturally sampled benchmark cannot tell a collision-aware model apart from
one that never has to use the collision term, because its feasibility labels are
geometrically separated: the label flips at a contact boundary that natural sampling
almost never straddles, so the fixed-pose obstacle contrast is essentially absent.
This benchmark was created to supply that missing contrast: a same-pose,
planner-relabeled obstacle insertion on which a pose-only model scores chance by
construction.

**Who created the dataset and on whose behalf?**
The authors of the paper, as an evaluation-and-datasets contribution. It is disjoint
from the audited benchmark it extends: that work contributes the feasibility
predictors and their natural-accuracy labels; this work contributes the
counterfactual protocol, the three interventional metrics, and the audit of
whether those predictors actually use collision-relevant geometry.

**Who funded the creation of the dataset?**
See the paper acknowledgements.

## Composition

**What do the instances represent?**
Each instance is a single 6-DOF parallel-jaw grasp on a real RGB-D tabletop scene,
scored under a controlled scene edit. There are three instance kinds:

- **Same-pose CF pair** (`CFPair`): one grasp held at a fixed pose, with a clear
  variant (feasible) and one obstacle-inserted variant (infeasible) at the
  identical pose. Only the obstacle changes.
- **Graded-offset group** (`GradedGroup`): one grasp with a box slid through six
  offsets from blocking to harmless, so a model must track *where* the obstacle is.
- **Natural** (reference): the original GraspNet-1B grasp with no obstacle, used
  only for the no-intervention natural AUROC.

**What does each instance store?**
The scene and grasp identifiers (a GraspNet-1B `scene_id`, camera, annotation id,
object id, grasp index), the grasp pose (4x4 transform, width, GraspNet score),
the obstacle geometry and pose (kind, dimensions, center, orientation, intervention
family), the planner label for each variant, and the binding failure mode that
flips it (e.g. `blocked_approach`, `blocked_transit`). The instance stores the
**obstacle geometry, not the scene points**: the underlying RGB-D clouds stay under
the GraspNet-1B license and are materialised from a downloaded GraspNet-1B scene at
audit time. The self-contained smoke sample (`data/sample/`) is the exception: it
bundles synthetic clouds inline so the harness runs with nothing downloaded.

**How many instances are there?**
The head-to-head audit set is 1,065 same-pose pairs. The release also includes the
graded-offset groups and the held-out generalization and robustness splits used in
the paper: held-out shape (sphere), non-convex (L-shape), placement (axial), distal
and adjacent placements, obstacle size (1.5/3/5 cm), standoff (5/10/15 cm), and the
resting-pillar and transit-path obstacle types. Each obstacle family is a separate
split.

**Does the dataset contain all possible instances or a sample?**
It is a constructed counterfactual set, not an exhaustive enumeration. Each pair is
built from a base-feasible GraspNet-1B grasp by inserting one solid obstacle into
the approach corridor (or transit path) and re-running the planner.

**What data does each instance consist of?**
Structured records (JSON for the labels and obstacle specs; an `npz` for any inline
clouds), defined by `graspfc_cf/schema.py`. The clear scene cloud comes from
GraspNet-1B; the obstacle surface points are sampled from the stored geometry at
load time.

**Is there a label or target associated with each instance?**
Yes: a binary planner label (feasible / infeasible) per variant, plus the binding
failure mode. The clear variant is feasible (1.0), the obstacle-inserted variant is
infeasible (0.0), both verified by a fresh planner call on the edited scene.

**Is any information missing from individual instances?**
The underlying GraspNet-1B RGB-D points are not redistributed (license); they are
referenced by identifier and resolved from the user's GraspNet-1B download.

**Are relationships between instances made explicit?**
Yes. A CF pair links a clear and an obstacle-inserted variant of one grasp; a graded
group links six offsets of one grasp. Off-corridor null instances (negative controls)
are matched to the causal insertions they control for.

**Are there recommended data splits?**
Evaluation uses the official GraspNet-1B Seen / Similar / Novel object splits; the
counterfactual tests are reported on Novel objects. Each obstacle family (shape,
placement, size, standoff, resting, transit) is also a separate split, so a
submission can report which interventions a model survives.

**Are there errors, sources of noise, or redundancies?**
The labels are effectively deterministic. Re-running the planner with 8 seeds on
held-out grasps gives 0/480 flips (label noise <= 0.6% at 95% confidence, rule of
three), so the 0.99-level natural scores are not noise-limited.

**Is the dataset self-contained or does it link to external resources?**
It links to GraspNet-1B for the scene clouds. The released annotations, obstacle
geometry, and labels are self-contained. The smoke sample is fully self-contained.

**Does the dataset contain confidential or offensive data?**
No. The scenes are public tabletop objects from GraspNet-1B; there are no people,
no personally identifiable information, and no offensive content.

## Collection Process

**How was the data acquired?**
The base scenes and grasp annotations are from GraspNet-1B (real RGB-D captures of
cluttered tabletops). The counterfactual labels are computed: for each base-feasible
grasp we hold the pose fixed, insert a solid obstacle into the approach corridor (or
transit path), and re-run the motion planner on the edited scene for the true new
label.

**What was the oracle?**
An RRT-Connect motion planner for a 7-DOF Franka Panda in PyBullet. A grasp is
feasible only when the arm has inverse kinematics (IK) at the grasp and at a 10 cm
pre-grasp standoff, the planner finds a collision-free linear approach, and it finds
a collision-free path from the home configuration. Each counterfactual label is a
fresh planner call on the edited scene.

**Over what timeframe / at what cost was each label collected?**
Mean 2.51 s per label, median 2.37 s (n = 40 timed labels). Scoring a model on the
released 1,065-pair set takes under a minute on one GPU; re-running the planner to
produce those labels takes about 45 minutes. The whole point of the release is that
auditing a new model needs no planner.

**Was the obstacle insertion verified to be causal and visible?**
Yes, by two checks. (1) The edit causes a real, local flip: 99.2% of causal boxes
induce an approach collision, while a matched box placed 30 cm off-corridor leaves
the grasp feasible 97.5% of the time. (2) The obstacle survives downsampling: 100%
of items retain at least one obstacle point (about 13 on average) after
farthest-point sampling to the 2048-point model input. So a flat prediction reflects
whether a model's training required it to use this evidence, not whether the
evidence reached the model at all.

**Who was involved and how were they compensated?**
Label production is automated (the planner). No crowd workers were involved.

## Preprocessing / Cleaning / Labeling

**Was any preprocessing/cleaning/labeling done?**
Yes. Base-feasible GraspNet-1B grasps are selected, an obstacle is inserted, and the
edited scene is relabeled by the planner. Each infeasible grasp is attributed to the
first binding constraint in pipeline order (IK, then pre-grasp IK, then approach,
then path from home), which is how the 64.3% collision share is computed (a lower
bound on the share for which collision is binding at all).

**Was the raw data saved?**
The obstacle geometry, pose, planner configuration, and binding failure mode are all
stored, so labels can be re-derived. The GraspNet-1B clouds are referenced, not
copied.

**Is the labeling software available?**
Yes. The relabeling pipeline (`relabel/`) is released. It is the only step that
calls a motion planner, and it regenerates labels for a new obstacle family from a
single geometry specification.

## Uses

**What is the dataset intended to be used for?**
Auditing whether a grasp-feasibility (or collision / plan-feasibility) predictor
reads the scene geometry that decides collisions, by scoring it on the three
interventional metrics (CF-pair AUROC, within-grasp AUROC, pick-clear accuracy). A
scene-blind model scores chance on all three by construction.

**What (else) could it be used for?**
Studying shortcut learning and causal confusion in a 3D physical task; developing
and validating clearance-aware representations; benchmarking the same protocol on
other settings (the paper applies it to SceneCollisionNet's ACRONYM scenes,
PIGINet's PR2 kitchen, and GRN's panda_3d_4).

**Is there anything that should NOT be done with the dataset?**
Do not treat a high CF-pair AUROC as a deployment safety certificate. All labels are
in simulation, with the planner as oracle; the paper makes no real-robot safety
claim. Obstacles are geometrically inserted solid bodies whose validity is
established by the planner relabel, not by physical settling.

**Are there tasks for which the dataset is unsuitable?**
It is not a grasp-synthesis benchmark and not a substitute for on-robot collision
testing. The oracle is one planner for one arm; cross-arm and cross-gripper
generalization are out of scope.

## Distribution

**How will the dataset be distributed?**
As the released relabeled annotations, the obstacle geometry, the planner
configuration, and the relabeling pipeline, alongside this code repository and a
public leaderboard of interventional scores. The underlying GraspNet-1B RGB-D scenes
are obtained by the user from GraspNet-1B directly.

**Under what license?**
The released code and annotations are MIT (see `LICENSE`). The underlying RGB-D
scenes remain under the GraspNet-1B license for research use; users must also follow
its terms. The three prior-work recreations redistribute only what each third party's
license allows: we release our counterfactual *scripts* over their data and, where
weights and data are public, point to them rather than re-host.

**Are there IP-based or other restrictions?**
GraspNet-1B's license governs the base scenes. The benchmark labels and pipeline are
ours.

## Maintenance

**Who will maintain the dataset?**
The authors, via this repository.

**How can it be extended / contributed to?**
Regenerating labels for a new obstacle family is a single call to the relabeling
pipeline from a geometry specification (the only planner-calling step). New model
results are submitted to the public leaderboard by running the audit (no planner
needed) and opening a pull request; see `leaderboard/submit.md`.

**Will the dataset be versioned?**
Yes; the released annotations, pipeline, and leaderboard are hosted and versioned.

## See also

- [docs/protocol.md](protocol.md) defines the counterfactual protocol and the three
  metrics exactly as the code computes them.
- [docs/models.md](models.md) is the predictor zoo and the three evidence regimes.
- [docs/reproduce.md](reproduce.md) is the audit and relabel how-to.
