"""Generate the self-contained smoke sample under data/sample/.

This is NOT the benchmark. It is a tiny synthetic stand-in whose labels come from
a geometry rule, not the motion planner, so the audit harness can run end to end
with nothing downloaded. It exists to prove the wiring: a scene-blind predictor
lands at chance on it, a clearance read separates the variants. The real set has
the same on-disk shape (pairs.json, groups.json, clouds.npz) but planner-verified
labels and GraspNet-1B scenes; see data/README.md.

Run:  python data/make_sample.py
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sample")

# Top-down gripper rotation whose approach axis is straight down (see schema.Grasp).
REMAP = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)
CORRIDOR_RADIUS = 0.05          # an obstacle nearer than this to the approach axis blocks
STANDOFF = 0.10
N_SCENES = 6


def make_scene(rng, target_xy):
    """A flat tabletop: a target blob plus a few clutter blobs, segmented."""
    pts, seg = [], []
    table = rng.uniform([-0.1, -0.25, 0.0], [0.35, 0.25, 0.0], size=(1200, 3))
    table += target_xy_pad(target_xy)
    pts.append(table); seg.append(np.zeros(len(table), np.int32))
    # target object
    tgt = rng.normal(0, 0.02, size=(400, 3)) + np.array([*target_xy, 0.03])
    tgt[:, 2] = np.abs(tgt[:, 2])
    pts.append(tgt); seg.append(np.ones(len(tgt), np.int32))
    # clutter
    for k in range(3):
        c = np.array([target_xy[0] + rng.uniform(-0.12, 0.12),
                      target_xy[1] + rng.uniform(-0.15, 0.15), 0.025])
        blob = rng.normal(0, 0.018, size=(250, 3)) + c
        blob[:, 2] = np.abs(blob[:, 2])
        pts.append(blob); seg.append(np.full(len(blob), 2 + k, np.int32))
    return np.concatenate(pts).astype(np.float32), np.concatenate(seg)


def target_xy_pad(xy):
    return np.array([xy[0], xy[1], 0.0], np.float32)


def grasp_at(target_xy, tilt=0.0):
    """A top-down grasp 6 cm above the target, optionally tilted in x."""
    g = np.array([target_xy[0], target_xy[1], 0.09], np.float32)
    R = REMAP.copy()
    if tilt:
        c, s = np.cos(tilt), np.sin(tilt)
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
        R = Ry @ R
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R
    pose[:3, 3] = g
    return pose


def approach_of(pose):
    return (pose[:3, :3] @ REMAP)[:, 2]


def box_obstacle(grasp_pos, approach, along=0.05, lateral=0.0, family="corridor"):
    """Place a 5 cm box up the corridor, displaced laterally by `lateral` metres."""
    a = approach / (np.linalg.norm(approach) + 1e-9)
    side = np.cross(a, [0, 1, 0]); side /= np.linalg.norm(side) + 1e-9
    center = grasp_pos - a * along + side * lateral
    return {"kind": "box", "params": {"half_extents": [0.025, 0.025, 0.025]},
            "position": center.tolist(), "family": family}, center, side


def lateral_clearance(grasp_pos, approach, center):
    """Distance from the box center to the approach axis (proxy for blocking)."""
    a = approach / (np.linalg.norm(approach) + 1e-9)
    v = center - grasp_pos
    return float(np.linalg.norm(v - (v @ a) * a))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(7)
    clouds, pairs, groups = {}, [], []

    targets = [(0.46, -0.12), (0.50, 0.0), (0.54, 0.10),
               (0.44, 0.08), (0.52, -0.08), (0.48, 0.14)]
    for si, txy in enumerate(targets):
        pts, seg = make_scene(rng, txy)
        key = f"{si:04d}_realsense_{si:04d}"
        clouds[f"{key}__points"] = pts
        clouds[f"{key}__seg"] = seg
        ref = {"scene_id": si, "camera": "realsense", "ann_id": si,
               "obj_id": 0, "grasp_index": 0}

        # Same-pose CF pairs: a few grasps per scene, each blocked by a corridor box.
        for gi, tilt in enumerate((0.0, 0.25, -0.2)):
            pose = grasp_at(txy, tilt)
            gpos = pose[:3, 3]; a = approach_of(pose)
            obs, center, _ = box_obstacle(gpos, a, along=0.05, lateral=0.0)
            pairs.append({
                "pair_id": f"s{si}_g{gi}",
                "ref": {**ref, "grasp_index": gi},
                "grasp": {"pose": pose.tolist(), "width": 0.08, "score": 0.9},
                "obstacle": obs,
                "clear_label": 1.0, "obstacle_label": 0.0,
                "failure_mode": "blocked_approach", "split": "novel",
            })

        # One graded group per scene: slide the box from blocking to harmless.
        pose = grasp_at(txy, 0.0)
        gpos = pose[:3, 3]; a = approach_of(pose)
        offs = []
        for off_cm in (0.0, 3.0, 6.0, 9.0, 12.0, 15.0):
            obs, center, _ = box_obstacle(gpos, a, along=0.05, lateral=off_cm / 100.0)
            blocked = lateral_clearance(gpos, a, center) < CORRIDOR_RADIUS
            offs.append({"offset_cm": off_cm, "obstacle": obs,
                         "label": 0.0 if blocked else 1.0,
                         "reason": "blocked_approach" if blocked else "clear"})
        groups.append({
            "group_id": f"s{si}_graded", "ref": ref,
            "grasp": {"pose": pose.tolist(), "width": 0.08, "score": 0.9},
            "offsets": offs, "split": "novel",
        })

    np.savez_compressed(os.path.join(OUT, "clouds.npz"), **clouds)
    with open(os.path.join(OUT, "pairs.json"), "w") as f:
        json.dump(pairs, f, indent=2)
    with open(os.path.join(OUT, "groups.json"), "w") as f:
        json.dump(groups, f, indent=2)
    print(f"wrote {len(pairs)} pairs, {len(groups)} graded groups, "
          f"{len(targets)} scenes to {OUT}")


if __name__ == "__main__":
    main()
