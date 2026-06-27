"""The relabel driver: the only entry point in the release that calls a planner.

Given base-feasible grasps on GraspNet-1B scenes, it inserts each obstacle family
into the scene, re-runs the oracle for the true new label, and writes schema
records (pairs.json / groups.json) that graspfc_cf.dataset loads directly. Nothing
downstream of this runs a planner: the audit harness reads these labels back.

What it emits, per family:

    corridor / shape / size / standoff   CFPair  (clear feasible, obstacle relabel)
    placement                            GradedGroup (one grasp, swept offsets)
    resting / transit                    CFPair

A grasp is only kept if the base scene relabels it feasible first; the oracle's IK
has random restarts, so a grasp that was feasible at collection time can occasionally
miss, and we drop those rather than emit a clear_label we did not just verify (this
is exactly the base-success gate in gen_cf_pairs).

Frame and constants are inherited from oracle.py and obstacles.py: EPS=0.05 cloud
carve, the corridor box at 3 cm half-extent 4 cm up the approach, the matched null
30 cm off-corridor, 10 cm default standoff, 1500-iteration BiRRT cap.

The single-spec path (relabel_family) is the regeneration entry point: hand it one
geometry dict and it produces a planner-labelled split for a new obstacle family,
no other code change. See configs/planner.yaml for the released settings.

Usage:
    python relabel/relabel.py --family corridor --out data/cf \\
        --grasps-dir <valid_grasps> --clouds-dir <pcs_aligned> --rows rows.json

    python relabel/relabel.py --family all --out data/cf --workers 16

    # a brand-new obstacle family from one spec (the regeneration story):
    python relabel/relabel.py --spec my_obstacle.json --out data/cf
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from typing import Dict, List, Optional

import numpy as np

import obstacles as obs
from oracle import EPS, FeasibilityScene

# Families that yield one CFPair per grasp, with the builder and the standoff to
# relabel at. "placement" is handled separately because it is a graded group.
_PAIR_FAMILIES = ("corridor", "shape_sphere", "shape_lshape",
                  "resting", "transit", "size", "standoff")


# ── per-grasp file resolution ─────────────────────────────────────────────────
def _grasp_path(grasps_dir, r):
    return os.path.join(grasps_dir,
        f"{r['split']}_scene_{r['scene_id']:04d}_{r['camera']}"
        f"_ann{r['ann_id']:04d}_obj{r['obj_id']:03d}.npz")


def _cloud_path(clouds_dir, r):
    return os.path.join(clouds_dir,
        f"{r['split']}_scene_{r['scene_id']:04d}_{r['camera']}_{r['ann_id']:04d}.npz")


def _load_grasps(path):
    with np.load(path, allow_pickle=True) as d:
        return d["poses"], d["scores"], d.get("widths", None)


def _load_cloud(path):
    with np.load(path) as d:
        return d["points"].astype(np.float32)


# ── record assembly ───────────────────────────────────────────────────────────
def _ref(r) -> Dict:
    return {"scene_id": int(r["scene_id"]), "camera": r["camera"],
            "ann_id": int(r["ann_id"]), "obj_id": int(r["obj_id"]),
            "grasp_index": int(r["grasp_index"])}


def _grasp_record(pose_world, width, score) -> Dict:
    # Pose in the robot-base frame (table offset already applied), so it matches
    # the obstacle frame and schema.Grasp.approach reads the right approach axis.
    return {"pose": np.asarray(pose_world, dtype=float).tolist(),
            "width": float(width), "score": float(score)}


# ── reason -> failure mode ────────────────────────────────────────────────────
_FAILURE_MODE = {
    "approach_fail":    "blocked_approach",
    "birrt_fail":       "blocked_transit",
    "ik_fail":          "unreachable",
    "pregrasp_ik_fail": "unreachable",
}


# ── the per-grasp worker ──────────────────────────────────────────────────────
def _build_specs(family: str) -> List[str]:
    """Expand a requested family into the concrete builders to run."""
    if family == "all":
        return list(_PAIR_FAMILIES) + ["placement"]
    if family == "shape":
        return ["shape_sphere", "shape_lshape"]
    return [family]


def _work(task):
    """Relabel every requested family for one grasp. Runs in a worker process so
    each holds its own PyBullet client; the scene is built once and reused across
    families to amortise cloud loading."""
    r, cfg = task
    families = cfg["families"]
    gd, cd = cfg["grasps_dir"], cfg["clouds_dir"]

    gf, cf = _grasp_path(gd, r), _cloud_path(cd, r)
    if not (os.path.exists(gf) and os.path.exists(cf)):
        return None
    poses, scores, widths = _load_grasps(gf)
    gi = int(r["grasp_index"])
    if gi >= len(poses):
        return None
    width = float(widths[gi]) if widths is not None else 0.08

    pts = _load_cloud(cf)
    if len(pts) == 0:
        return None

    scene = FeasibilityScene()
    try:
        offset = scene.offset_for(pts)
        pts_world = pts + offset
        grasp_pos_world = poses[:, :3, 3] + offset
        scene.load_cloud(pts_world, grasp_pos_world, epsilon=EPS)

        # Base must relabel feasible; the IK restarts make this non-trivial.
        base_feas, base_reason = scene.check_grasp(poses[gi], offset,
                                                   standoff=cfg["standoff"],
                                                   max_iters=cfg["max_iters"])
        if not base_feas:
            return None

        pose_world = poses[gi].copy()
        pose_world[:3, 3] = pose_world[:3, 3] + offset
        gpos = grasp_pos_world[gi]
        # Approach axis in world: same remap the oracle and schema use.
        from oracle import R_REMAP
        approach = (poses[gi][:3, :3] @ R_REMAP)[:, 2]

        ref = _ref(r)
        grasp_rec = _grasp_record(pose_world, width, scores[gi])
        th = scene.table_height

        pairs, groups = [], []
        for fam in families:
            if fam == "placement":
                g = _relabel_graded(scene, poses, gi, offset, gpos, approach,
                                    ref, grasp_rec, cfg)
                if g is not None:
                    groups.append(g)
            else:
                pr = _relabel_pair(scene, poses, gi, offset, gpos, approach, th,
                                   fam, ref, grasp_rec, cfg)
                if pr is not None:
                    pairs.append(pr)
        return {"pairs": pairs, "groups": groups}
    except Exception as e:  # one bad grasp must not kill the pool
        return {"error": str(e)[:120]}
    finally:
        scene.disconnect()


def _obstacle_for(fam, gpos, approach, table_height, cfg):
    """Map a family name to its obstacle dict(s) and the standoff to relabel at.

    Returns a list of (variant_id, obstacle_dict, standoff). Most families yield a
    single variant; size and standoff yield one per sweep value so a single grasp
    populates the whole robustness split.
    """
    if fam == "corridor":
        return [("", obs.corridor_box(gpos, approach), cfg["standoff"])]
    if fam == "shape_sphere":
        return [("", obs.sphere(gpos, approach), cfg["standoff"])]
    if fam == "shape_lshape":
        return [("", obs.lshape(gpos, approach), cfg["standoff"])]
    if fam == "resting":
        return [("", obs.resting_pillar(gpos, approach, table_height), cfg["standoff"])]
    if fam == "transit":
        return [("", obs.transit_box(gpos, table_height), cfg["standoff"])]
    if fam == "size":
        return [(f"_s{int(s*10)}", obs.sized_box(gpos, approach, s), cfg["standoff"])
                for s in cfg["sizes_cm"]]
    if fam == "standoff":
        return [(f"_d{int(d)}", obs.standoff_box(gpos, approach),
                 obs.standoff_value(d)) for d in cfg["standoffs_cm"]]
    raise ValueError(f"unknown pair family: {fam}")


def _relabel_pair(scene, poses, gi, offset, gpos, approach, table_height,
                  fam, ref, grasp_rec, cfg):
    """Relabel one CFPair family (possibly several sweep variants) for a grasp."""
    out = []
    for vid, obstacle, standoff in _obstacle_for(fam, gpos, approach, table_height, cfg):
        scene.insert_obstacle(obstacle["kind"], obstacle["params"],
                              obstacle["position"], obstacle.get("quat"))
        feas, reason = scene.check_grasp(poses[gi], offset, standoff=standoff,
                                         max_iters=cfg["max_iters"])
        scene.clear_inserted()
        # The benchmark keeps pairs that actually flip; a null-style non-flip is
        # tracked by the matched null box, not by a corridor family record.
        pid = f"{ref['scene_id']:04d}_{ref['camera']}_{ref['ann_id']:04d}" \
              f"_g{ref['grasp_index']}_{obstacle['family']}{vid}"
        out.append({
            "pair_id": pid, "ref": ref, "grasp": grasp_rec, "obstacle": obstacle,
            "clear_label": 1.0, "obstacle_label": 1.0 if feas else 0.0,
            "failure_mode": _FAILURE_MODE.get(reason, "blocked_approach"),
            "split": cfg["split"],
        })
    # A single-variant family returns its one record; sweeps return the list.
    return out if len(out) > 1 else (out[0] if out else None)


def _relabel_graded(scene, poses, gi, offset, gpos, approach, ref, grasp_rec, cfg):
    """Relabel the graded placement group: one grasp, the box slid laterally."""
    offsets = []
    for off_cm, obstacle in obs.graded_offsets(gpos, approach,
                                               offsets_cm=cfg["graded_offsets_cm"]):
        scene.insert_obstacle(obstacle["kind"], obstacle["params"],
                              obstacle["position"], obstacle.get("quat"))
        feas, reason = scene.check_grasp(poses[gi], offset, standoff=cfg["standoff"],
                                         max_iters=cfg["max_iters"])
        scene.clear_inserted()
        offsets.append({
            "offset_cm": off_cm, "obstacle": obstacle,
            "label": 1.0 if feas else 0.0,
            "reason": "clear" if feas else _FAILURE_MODE.get(reason, "blocked_approach"),
        })
    gid = f"{ref['scene_id']:04d}_{ref['camera']}_{ref['ann_id']:04d}" \
          f"_g{ref['grasp_index']}_graded"
    return {"group_id": gid, "ref": ref, "grasp": grasp_rec,
            "offsets": offsets, "split": cfg["split"]}


# ── driver ────────────────────────────────────────────────────────────────────
def _flatten_pairs(pairs_field):
    """A pair family can hand back a single dict or a list (size/standoff sweeps);
    flatten both into the pairs.json list."""
    out = []
    for p in pairs_field:
        out.extend(p if isinstance(p, list) else [p])
    return out


def relabel(rows: List[Dict], cfg: Dict) -> Dict:
    """Relabel every grasp in `rows` for the configured families.

    rows are grasp identifiers (split, scene_id, camera, ann_id, obj_id,
    grasp_index); see _ref. Returns {"pairs": [...], "groups": [...]} ready to
    serialize. Parallel over grasps, like the pair generator, with one PyBullet
    client per worker.
    """
    tasks = [(r, cfg) for r in rows]
    pairs: List[Dict] = []
    groups: List[Dict] = []
    errs = 0
    t0 = time.time()

    ctx = mp.get_context("spawn")
    with ctx.Pool(cfg["workers"]) as pool:
        for i, rec in enumerate(pool.imap_unordered(_work, tasks)):
            if rec is None:
                continue
            if "error" in rec:
                errs += 1
                continue
            pairs.extend(_flatten_pairs(rec["pairs"]))
            groups.extend(rec["groups"])
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(tasks)} grasps  "
                      f"{len(pairs)} pairs  {len(groups)} groups  "
                      f"errs={errs}  {time.time()-t0:.0f}s", flush=True)

    print(f"relabel done: {len(pairs)} pairs, {len(groups)} groups, "
          f"{errs} errors, {time.time()-t0:.0f}s")
    return {"pairs": pairs, "groups": groups}


def relabel_family(rows: List[Dict], spec: Dict, cfg: Dict) -> Dict:
    """Regenerate a planner-labelled split for a NEW obstacle family from a single
    geometry spec (see obstacles.from_spec for the spec fields).

    This is the reusable contribution: a new obstacle family costs one planner
    pass and one dict, with no change to the rest of the pipeline. Emits CFPairs
    under spec['family'].
    """
    cfg = {**cfg, "_spec": spec}
    tasks = [(r, cfg) for r in rows]
    pairs: List[Dict] = []
    errs = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(cfg["workers"]) as pool:
        for rec in pool.imap_unordered(_work_spec, tasks):
            if rec is None:
                continue
            if "error" in rec:
                errs += 1
                continue
            pairs.extend(rec["pairs"])
    print(f"relabel_family '{spec.get('family','custom')}': "
          f"{len(pairs)} pairs, {errs} errors")
    return {"pairs": pairs, "groups": []}


def _work_spec(task):
    """Single-spec sibling of _work: relabel one custom-family obstacle per grasp."""
    r, cfg = task
    spec = cfg["_spec"]
    gd, cd = cfg["grasps_dir"], cfg["clouds_dir"]
    gf, cf = _grasp_path(gd, r), _cloud_path(cd, r)
    if not (os.path.exists(gf) and os.path.exists(cf)):
        return None
    poses, scores, widths = _load_grasps(gf)
    gi = int(r["grasp_index"])
    if gi >= len(poses):
        return None
    width = float(widths[gi]) if widths is not None else 0.08
    pts = _load_cloud(cf)
    if len(pts) == 0:
        return None

    scene = FeasibilityScene()
    try:
        from oracle import R_REMAP
        offset = scene.offset_for(pts)
        scene.load_cloud(pts + offset, poses[:, :3, 3] + offset, epsilon=EPS)
        if not scene.check_grasp(poses[gi], offset, standoff=cfg["standoff"],
                                 max_iters=cfg["max_iters"])[0]:
            return None

        pose_world = poses[gi].copy()
        pose_world[:3, 3] = pose_world[:3, 3] + offset
        gpos = poses[gi][:3, 3] + offset
        approach = (poses[gi][:3, :3] @ R_REMAP)[:, 2]

        obstacle = obs.from_spec(gpos, approach, scene.table_height, spec)
        standoff = float(spec.get("standoff", cfg["standoff"]))
        scene.insert_obstacle(obstacle["kind"], obstacle["params"],
                              obstacle["position"], obstacle.get("quat"))
        feas, reason = scene.check_grasp(poses[gi], offset, standoff=standoff,
                                         max_iters=cfg["max_iters"])
        ref = _ref(r)
        pid = f"{ref['scene_id']:04d}_{ref['camera']}_{ref['ann_id']:04d}" \
              f"_g{ref['grasp_index']}_{obstacle['family']}"
        return {"pairs": [{
            "pair_id": pid, "ref": ref,
            "grasp": _grasp_record(pose_world, width, scores[gi]),
            "obstacle": obstacle, "clear_label": 1.0,
            "obstacle_label": 1.0 if feas else 0.0,
            "failure_mode": _FAILURE_MODE.get(reason, "blocked_approach"),
            "split": cfg["split"],
        }]}
    except Exception as e:
        return {"error": str(e)[:120]}
    finally:
        scene.disconnect()


# ── config + CLI ──────────────────────────────────────────────────────────────
def _load_yaml(path):
    """Tiny dependency-free reader for the flat planner.yaml. We only need scalars
    and short lists, so this avoids a hard PyYAML dependency for the common path."""
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        pass
    cfg, section = {}, None
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if not line.startswith(" "):
                section = line.rstrip(":").strip()
                cfg[section] = {}
            else:
                key, _, val = line.strip().partition(":")
                cfg[section][key.strip()] = _parse_scalar(val.strip())
    return cfg


def _parse_scalar(s):
    if s.startswith("[") and s.endswith("]"):
        return [_parse_scalar(x.strip()) for x in s[1:-1].split(",") if x.strip()]
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def _cfg_from_yaml(y: Dict, args) -> Dict:
    o, c, s, r = y["oracle"], y["cloud"], y.get("sweeps", {}), y.get("run", {})
    return {
        "grasps_dir": args.grasps_dir, "clouds_dir": args.clouds_dir,
        "standoff": o["standoff"], "max_iters": o["max_iters"],
        "epsilon": c["epsilon"],
        "sizes_cm": s.get("sizes_cm", obs.SIZES_CM),
        "standoffs_cm": s.get("standoffs_cm", obs.STANDOFFS_CM),
        "graded_offsets_cm": s.get("graded_offsets_cm", list(obs.GRADED_OFFSETS_CM)),
        "workers": args.workers or r.get("workers", 16),
        "split": args.split or r.get("split", "novel"),
        "families": _build_specs(args.family),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="corridor",
                    help="corridor|shape|size|standoff|resting|transit|placement|all")
    ap.add_argument("--spec", default=None,
                    help="JSON file with a from_spec obstacle dict (new-family regen)")
    ap.add_argument("--rows", default=None,
                    help="JSON list of base-feasible grasp identifiers to relabel")
    ap.add_argument("--grasps-dir", required=True)
    ap.add_argument("--clouds-dir", required=True)
    ap.add_argument("--out", required=True, help="output dir for pairs.json/groups.json")
    ap.add_argument("--config", default=os.path.join(here, "configs", "planner.yaml"))
    ap.add_argument("--workers", type=int, default=0, help="0 = use config value")
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=0, help="cap on grasps (0 = all)")
    args = ap.parse_args()

    y = _load_yaml(args.config)
    cfg = _cfg_from_yaml(y, args)

    if not args.rows:
        raise SystemExit("--rows is required: a JSON list of base-feasible grasps "
                         "(split, scene_id, camera, ann_id, obj_id, grasp_index).")
    rows = json.load(open(args.rows))
    if args.limit:
        rows = rows[:args.limit]
    print(f"relabeling {len(rows)} grasps, families={cfg['families']}, "
          f"workers={cfg['workers']}")

    if args.spec:
        spec = json.load(open(args.spec))
        result = relabel_family(rows, spec, cfg)
    else:
        result = relabel(rows, cfg)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "pairs.json"), "w") as f:
        json.dump(result["pairs"], f, indent=2)
    if result["groups"]:
        with open(os.path.join(args.out, "groups.json"), "w") as f:
            json.dump(result["groups"], f, indent=2)
    print(f"wrote {len(result['pairs'])} pairs"
          + (f", {len(result['groups'])} groups" if result["groups"] else "")
          + f" to {args.out}")


if __name__ == "__main__":
    main()
