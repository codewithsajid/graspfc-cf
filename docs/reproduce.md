# Reproduce

Three things you can do with this release: (a) run the audit on the released set or
the self-contained smoke sample, (b) wrap your own model and audit it, (c) regenerate
labels for a new obstacle family with the relabeling pipeline (the only step that
calls a planner). Auditing a model never calls a planner.

## Install

```bash
pip install -r requirements.txt        # numpy, scipy, scikit-learn (CPU); pybullet only for relabeling
pip install -e .                       # the graspfc_cf package
```

The core audit harness (`graspfc_cf` + `audit/`) is pure CPU and runs the smoke
sample with no GPU and nothing downloaded.

## (a) Run the audit

### Smoke sample (self-contained, no download)

```bash
python audit/run_audit.py --bench data/sample
```

This loads the bundled synthetic sample (18 pairs, 6 graded groups, family
`corridor`) and runs the two reference predictors so the numbers have an anchor:

```
== scene-blind (reference) ==
  CF-pair AUROC        0.500  (95% CI 0.500-0.500)
  pick-clear accuracy  0.500
  within-grasp AUROC   0.500

== clearance readout (reference) ==
  CF-pair AUROC        1.000  (95% CI 1.000-1.000)
  pick-clear accuracy  1.000
  within-grasp AUROC   1.000
```

The smoke labels come from a geometry rule, not the planner; the sample exists only
to prove the wiring (scene-blind lands at chance, the clearance read separates the
variants). The released set has the same on-disk shape (`pairs.json`, `groups.json`,
`clouds.npz`) but planner-verified labels and GraspNet-1B scenes.

### Released set (GraspNet-1B scenes)

The released annotations store the obstacle geometry, not the scene points, so point
`--scenes-dir` at your GraspNet-1B download. The clouds are materialised and the
obstacle points added at audit time.

```bash
python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes \
    --predictor audit.example_predictor:load --split novel --out runs/mymodel.json
```

Useful flags: `--split {seen,similar,novel}` restricts to one object split,
`--n-boot` sets the bootstrap resamples for the 95% CIs, `--out` writes the report
JSON that a leaderboard submission posts. With no `--predictor`, the harness runs the
two built-in references.

## (b) Wrap your own model

Implement one method, `score(grasp, points, seg=None) -> p(feasible)` in `[0, 1]`,
and the harness does the rest. The template is `audit/example_predictor.py`:

```python
from typing import Optional
import numpy as np
from graspfc_cf import Grasp

class MyPredictor:
    def __init__(self):
        # load weights, build the net, set eval mode
        ...

    def score(self, grasp: Grasp, points: np.ndarray,
              seg: Optional[np.ndarray] = None) -> float:
        # featurise (grasp, points) as your model expects, return p(feasible)
        ...

def load():
    return MyPredictor()
```

Point the CLI at the factory:

```bash
python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes \
    --predictor audit.example_predictor:load
```

The harness calls `score()` twice per pair, once on the clear cloud and once after
the released obstacle points are added, at the **same** grasp pose. Your model has to
read the cloud to tell the two apart: a pose-only model scores chance. The template
ships with a working clearance heuristic so it runs out of the box; replace it with
your forward pass. For programmatic use, `audit(predictor, bench)` returns a report
dict with `cf_pair_auroc` (and `cf_pair_auroc_ci95`), `pick_clear_accuracy`,
`within_grasp_auroc`, `n_pairs`, and a `per_family` breakdown.

## (c) Regenerate labels for a new obstacle family

This is the **only** step that calls a motion planner. The relabeling pipeline takes
a single geometry specification, inserts the obstacle, re-runs RRT-Connect (7-DOF
Franka Panda, PyBullet) on the edited scene, and writes the planner-verified labels
in the same on-disk shape the audit reads.

```bash
pip install pybullet>=3.2                          # the relabel-only dependency
python relabel/relabel.py --scenes-dir data/graspnet_scenes \
    --family my_obstacle --spec relabel/specs/my_obstacle.json --out data/cf
```

The planner check matches the labels: a grasp is feasible only when the arm has IK at
the grasp and at a 10 cm pre-grasp standoff, and the planner finds a collision-free
linear approach and a collision-free path from home. Each label is a fresh planner
call (mean 2.51 s, median 2.37 s). Relabeling is what makes a perturbation diagnostic:
the protocol counts an obstacle only when the oracle re-labels it (see
[docs/protocol.md](protocol.md)). Once labels exist, auditing any number of models on
them needs no planner.

## Cost

Scoring a model on the released 1,065-pair head-to-head set takes under a minute on
one GPU. Producing those labels takes about 45 minutes of planner time. The release
exists precisely so others can audit obstacle-awareness without re-running a planner.

## See also

- [docs/protocol.md](protocol.md): the protocol and the exact metric definitions.
- [docs/models.md](models.md): the predictor zoo and evidence regimes.
- [leaderboard/submit.md](../leaderboard/submit.md): how to post a result.
