# The counterfactual protocol and metrics

This document defines the planner-verified counterfactual protocol and the three
interventional metrics, exactly as `graspfc_cf/metrics.py` computes them. The
contract is simple: a model that scores the grasp pose and ignores the scene is at
chance on every metric **by construction**, so the metrics cannot be satisfied by a
pose lookup.

## The protocol

A perturbation test is valid only if it updates the label and stays a physically
valid scene. The protocol has four steps:

1. **Hold the grasp pose fixed.** Take a base-feasible GraspNet-1B grasp and keep
   its 6-DOF pose unchanged.
2. **Insert a solid obstacle** into the approach corridor (or the arm's transit
   path). Only the obstacle changes; the pose and the rest of the scene do not.
3. **Re-run the planner for the true new label.** RRT-Connect, 7-DOF Franka Panda,
   PyBullet. The clear variant is feasible, the obstacle-inserted variant is the
   planner's fresh call on the edited scene. This is an audited ground truth, not a
   heuristic perturbation.
4. **Add the obstacle's points to the model input** and verify the edit is real and
   visible (below). The model sees the same obstacle the planner labeled against.

A graded variant slides the box through six offsets, from blocking to harmless, so a
model must track *where* the obstacle is, not just whether one is present.

### Why the edit is valid (verified, not assumed)

| Property | Check | Result |
|---|---|---|
| Causal flip | a causal box induces an approach collision | 99.2% of boxes |
| Specificity | a matched box placed 30 cm off-corridor leaves it feasible | 97.5% feasible |
| Off-axis specificity | a box slid laterally off the finger axis leaves it feasible | 97% feasible |
| Visible to the model | items that retain >= 1 obstacle point after FPS to 2048 | 100% (about 13 pts avg) |

Because the flip is caused by the true obstructor and the obstacle survives the
model's own downsampling, a flat prediction reflects what the model's training
required it to use, not evidence that never reached it.

## The three metrics

All three are defined in `graspfc_cf/metrics.py`. Each has chance 0.5 and perfect
1.0. A scene-blind model returns the identical score for the clear and obstacle
variants (they share a pose), so it cannot order them and lands at chance.

### CF-pair AUROC (`cf_pair_auroc`)

Pooled clear-vs-obstacle AUROC over all same-pose pairs, clear as the positive
class. It ranks every clear variant against its obstacle-inserted twin across the
whole set:

```python
y = [1]*len(clear) + [0]*len(obstacle)      # clear positive, obstacle negative
s = clear_scores + obstacle_scores
cf_pair_auroc = roc_auc_score(y, s)
```

**Chance 0.5.** The clear and obstacle variants share a grasp pose, so a pose lookup
returns the same number for both; pooled AUROC with tied scores across each pair is
0.5. This is the headline number: every benchmark-trained predictor collapses from
0.92 to 0.996 natural AUROC to CF-pair 0.47 to 0.504. The released head-to-head set
is n = 1,065 pairs.

### Within-grasp AUROC (`within_grasp_auroc`)

Mean per-group AUROC over the graded-offset groups. Inside each group (one grasp,
the obstacle slid through several offsets), it ranks the feasible offsets above the
infeasible ones, then averages over groups:

```python
aurocs = []
for scores, labels in zip(group_scores, group_labels):
    if labels.min() == labels.max():
        continue                            # a single-label group has no ranking to score
    aurocs.append(roc_auc_score(labels, scores))
within_grasp_auroc = mean(aurocs)
```

**Chance 0.5.** A pose-only model returns one score for the whole group (the pose is
fixed across offsets), so it cannot rank the feasible offsets above the infeasible
ones; per-group AUROC is 0.5. Groups with only one label present are skipped because
they have no ranking to score.

### Pick-clear accuracy (`pick_clear_accuracy`)

Fraction of pairs whose clear variant outranks its obstacle twin. Strictly
within-pair (it never compares across pairs), ties count 0.5:

```python
wins = (clear_scores > obstacle_scores).astype(float)
wins[clear_scores == obstacle_scores] = 0.5
pick_clear_accuracy = wins.mean()
```

**Chance 0.5.** Given two same-pose candidates of which one is blocked, this asks how
often the clear one is ranked first. A scene-blind model scores both equally (a tie),
so every pair contributes 0.5 and the accuracy is 0.5.

### Natural AUROC (`natural_auroc`, reference only)

AUROC on the original split with no obstacle inserted, i.e. ranking feasible above
infeasible grasps on the unmodified GraspNet-1B test split (120k grasps, 91,365
infeasible). It is the headline accuracy the benchmark already reports; it is **not**
an interventional metric and is reported only for contrast (the gap between natural
and CF-pair is the finding).

### Confidence intervals (`bootstrap_ci`)

For CF-pair AUROC and pick-clear accuracy, the 95% interval is obtained by resampling
the pairing unit (pairs); within-grasp resamples groups. The saturated CF scores are
at chance *by construction*, not by underpowered estimation: the label is effectively
deterministic (0/480 cross-seed flips) and each CF-pair AUROC uses the full 1,065-pair
set.

## Negative controls (what is excluded, and why)

A perturbation is diagnostic **only when the oracle relabels it**. The protocol
counts only insert-and-relabel interventions and explicitly excludes the following.

- **Off-corridor null box.** A matched box placed 30 cm off the approach corridor
  leaves the grasp feasible 97.5% of the time (off-axis lateral slide: 97%). Flips
  are caused by the true obstructor, not by any edit. The null box is the specificity
  control, not a counted intervention.
- **Naive cloud perturbations are not counted.** 50% point dropout and 5 to 10 mm
  jitter move every model's AUROC by 0.000. They do not change the planner label, so
  they measure only a model's *insensitivity* to the cloud, not whether it is
  *wrong*. The protocol therefore never counts them.
- **Frame audit.** Re-placing the box on the corridor in the model's own input frame
  and re-scoring leaves the deployed SOTA at chance (clear-vs-box AUROC 0.498 to
  0.501), so the flat score is not a misplacement artifact.

The distinction is the protocol's contribution over a plain blind baseline: a blind
baseline shows a model *can* ignore the input; the planner-verified counterfactual
additionally shows the model is *wrong* when the input is the only change, with the
label re-derived causally by a physics-grounded oracle.

## See also

- [docs/datasheet.md](datasheet.md) for what each instance stores.
- [docs/reproduce.md](reproduce.md) to run the audit and regenerate labels.
- `graspfc_cf/metrics.py`, `graspfc_cf/audit.py` for the exact implementations.
