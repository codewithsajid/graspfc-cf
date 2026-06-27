# relabel: the planner-calling pipeline

This is the only part of GraspFC-CF that runs a motion planner. Everything else
in the repo (the dataset loader, the metrics, the audit harness) reads the labels
this pipeline writes and never touches a planner. That split is the point of the
benchmark: scoring a new model is planner-free, and the expensive planner step is
isolated here so it runs once when the labels are made and once more only if you
add a new obstacle family.

## What it does

For each base-feasible grasp on a GraspNet-1B scene, the pipeline:

1. loads the scene cloud as a single mesh collision body (carving an `EPS = 0.05`
   ball around each candidate grasp so a top-down grasp does not self-collide with
   the target it is grasping),
2. re-verifies the grasp is feasible on the clear scene (the oracle's IK has random
   restarts, so a grasp can occasionally miss; those are dropped, not emitted),
3. inserts each requested obstacle family, re-runs the RRT-Connect oracle for the
   true new label, and
4. writes `pairs.json` / `groups.json` records that `graspfc_cf.dataset` loads
   directly.

The oracle is a 7-DOF Franka Panda in PyBullet. A grasp is feasible when it has IK
at the grasp pose and at a 10 cm pre-grasp standoff, a collision-free linear descent
from the standoff to the grasp, and a collision-free BiRRT-Connect path from the home
configuration to the standoff. The first binding stage is recorded as the failure
mode (unreachable, blocked approach, blocked transit).

## Obstacle families

| Family      | Record      | Geometry                                              |
|-------------|-------------|-------------------------------------------------------|
| `corridor`  | CFPair      | solid box on the descent corridor (the causal edit)   |
| `shape`     | CFPair      | held-out sphere and non-convex L on the corridor      |
| `size`      | CFPair      | corridor box swept over 1.5 / 3 / 5 cm                 |
| `standoff`  | CFPair      | corridor box relabeled at 5 / 10 / 15 cm standoffs     |
| `resting`   | CFPair      | gravity-plausible pillar standing on the table         |
| `transit`   | CFPair      | box in the arm's transit path, not the final approach  |
| `placement` | GradedGroup | one box slid laterally from blocking to harmless       |

The matched off-corridor null box (30 cm to the side, lifted off the table) is the
control that should leave the grasp feasible; it is built by the same module.

## Running it

Install the planner extra and point the pipeline at the GraspNet-1B grasp and cloud
directories:

```
pip install -e ".[relabel]"

python relabel/relabel.py --family corridor --out data/cf \
    --grasps-dir <valid_grasps> --clouds-dir <pcs_aligned> --rows rows.json

python relabel/relabel.py --family all --out data/cf \
    --grasps-dir <valid_grasps> --clouds-dir <pcs_aligned> --rows rows.json --workers 16
```

`--rows` is a JSON list of base-feasible grasp identifiers (`split`, `scene_id`,
`camera`, `ann_id`, `obj_id`, `grasp_index`). All planner settings live in
`configs/planner.yaml`; the defaults are the values the released labels were made
under. The run parallelizes over grasps, one PyBullet client per worker.

### Regenerating labels for a new obstacle family

Adding a new obstacle family is the only thing that calls the planner again, and it
is driven from a single geometry specification, no other code change:

```
python relabel/relabel.py --spec my_obstacle.json --out data/cf \
    --grasps-dir <valid_grasps> --clouds-dir <pcs_aligned> --rows rows.json
```

where `my_obstacle.json` is one dict (see `obstacles.from_spec`):

```json
{"kind": "box", "params": {"half_extents": [0.04, 0.04, 0.04]},
 "family": "tall_box", "place": "corridor", "along": 0.05}
```

The spec names a placement rule (`corridor`, `null`, or `table`) and the geometry;
the pipeline resolves the obstacle against each grasp and relabels it.

## Determinism check

Each label is a single fresh planner call on the edited scene. To confirm the labels
are effectively deterministic, re-run the oracle with `n_seeds = 8` (see
`configs/planner.yaml`) on a held-out set of grasps: in the release this gives 0 of
480 flips, so label noise is at most 0.6% at 95% confidence (rule of three), and the
0.99-level natural scores reported in the paper are not noise-limited.

## Files

- `oracle.py`     BiRRT-Connect planner and the PyBullet `FeasibilityScene`.
- `obstacles.py`  the obstacle family spec builders (placement math, sizes, standoffs).
- `relabel.py`    the driver: insert, relabel, emit schema records.
- `configs/planner.yaml`  planner settings (standoff, step sizes, sweeps, seeds).

## License

The relabeled annotations, obstacle geometry, and this pipeline are released for
research use. The underlying RGB-D scenes are not redistributed here: they remain
under the GraspNet-1B license, and you download them separately to materialize the
clouds the labels reference.
