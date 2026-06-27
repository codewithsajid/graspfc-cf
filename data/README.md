# Data

The benchmark comes in two layers, plus a synthetic sample that needs neither.

| Layer | What it is | Size | License | Needed for |
|---|---|---|---|---|
| **Smoke sample** (`data/sample/`) | Tiny synthetic counterfactual set, geometry-labeled, clouds inline | ~140 KB, committed | MIT | Running the harness end to end with nothing downloaded |
| **CF annotations** (`data/cf/`) | The released planner-verified records: grasp poses, obstacle geometry and pose, planner labels, binding failure modes | small (JSON) | MIT | Auditing a model |
| **GraspNet-1B scenes** (`data/graspnet_scenes/`) | The aligned RGB-D scene point clouds the annotations reference | large | GraspNet-1B (research use) | Materializing the clouds for the full audit |

The annotations are deliberately light: they reference each scene by identifier and
store only the obstacle, the grasp, and the label. The loader adds the obstacle
points to the downloaded scene cloud at audit time, so the scenes themselves stay
under the GraspNet-1B license and are never redistributed here.

## Quick start (no download)

```bash
python audit/run_audit.py --bench data/sample
```

The sample is synthetic and labeled by a geometry rule, not the planner. It exists
to prove the wiring: a scene-blind predictor scores chance, a clearance read
separates the variants. It is not the benchmark and its numbers are not paper
numbers. Regenerate it with `python data/make_sample.py`.

## Full set

```bash
python data/download.py                       # fetch the CF annotations into data/cf/
python data/download.py --models all          # fetch trained checkpoints into checkpoints/
# download GraspNet-1B aligned scenes into data/graspnet_scenes/ (see graspnet.net)
python audit/run_audit.py --bench data/cf --scenes-dir data/graspnet_scenes --split novel
```

Hosting links live in one file, `data/sources.json`. Each entry takes a Google
Drive share link, a raw Drive file id, or any direct https url (Zenodo, Hugging
Face), plus an optional md5. Google Drive needs `pip install gdown`.

> **Status.** Until a link is set in `data/sources.json`, `download.py` points at
> the smoke sample and prints where the real set will land. The loader and harness
> are unchanged the moment the files are dropped into `data/cf/`.

## On-disk schema

A benchmark directory holds:

- **`pairs.json`** : a list of same-pose counterfactual pairs. Each record:
  ```json
  {
    "pair_id": "novel_0123",
    "ref": {"scene_id": 142, "camera": "realsense", "ann_id": 7, "obj_id": 12, "grasp_index": 5},
    "grasp": {"pose": [[...4x4...]], "width": 0.08, "score": 0.91},
    "obstacle": {"kind": "box", "params": {"half_extents": [0.03, 0.03, 0.03]},
                 "position": [x, y, z], "family": "corridor"},
    "clear_label": 1.0, "obstacle_label": 0.0,
    "failure_mode": "blocked_approach", "split": "novel"
  }
  ```
- **`groups.json`** : graded-offset groups. One grasp, an obstacle slid through
  several offsets from blocking to harmless, each with its own planner label.
- **`clouds.npz`** *(sample only)* : clear scene points keyed by `cloud_key`
  (`<scene_id>_<camera>_<ann_id>`), as `<key>__points` and `<key>__seg`. The full
  set omits this and resolves clouds from `--scenes-dir` instead.

`obstacle.kind` is `box`, `sphere`, or `lshape`; `obstacle.family` is one of
`corridor`, `resting`, `transit`, `shape`, `placement`, `size`, `standoff`, which
is also the audit split key. See `graspfc_cf/schema.py` for the full record types.
