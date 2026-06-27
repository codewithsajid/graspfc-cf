"""Obstacle family spec builders.

Each builder returns a schema.Obstacle-compatible dict (kind, params, position,
family, optional quat) placed relative to one grasp. The relabel driver hands the
dict to both the planner (for the true label) and the released record (so the
audit re-materialises the identical geometry), which is why placement lives here
in one place rather than being split between the two.

All geometry is in the robot-base frame and depends on two grasp quantities:

    gpos      the grasp position (gripper origin)
    approach  the unit approach axis, the gripper's +z after the remap, i.e. the
              direction the hand descends down the corridor

The "causal" families sit on the descent corridor and are meant to flip the
label to infeasible; the matched "null" box sits 30 cm off-corridor and should
leave the grasp feasible. That contrast is the whole point of the benchmark, so
the corridor and far placements mirror gen_cf_pairs exactly (a 3 cm half-extent
box 4 cm up the approach for causal, +0.30 m in y at table height for null).

Sizes (1.5/3/5 cm) and standoffs (5/10/15 cm) are the parameterized robustness
sweeps; the graded family slides one box laterally from blocking to harmless so a
model must localize the obstacle, not just detect presence.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# Default obstacle scale, carried over from the pair generator (a 3 cm half-extent
# box, i.e. a 6 cm cube). The size sweep overrides this per call.
DEFAULT_HALF = 0.03

# Causal box sits this far back up the approach from the grasp, so it lands
# squarely in the descent corridor a model would have to read.
CAUSAL_ALONG = 0.04

# Matched null box: same size, pushed 30 cm sideways and lifted clear of the
# table, far enough off-corridor that the planner keeps the grasp feasible.
NULL_LATERAL = 0.30
NULL_LIFT = 0.08

# Lateral offsets for the graded group, blocking (0 cm) to harmless (6 cm), in cm.
# At a 3 cm half-extent the box clears the finger axis past roughly 5 to 6 cm.
GRADED_OFFSETS_CM = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

# Held-out / parameterized sweep values.
SIZES_CM = (1.5, 3.0, 5.0)
STANDOFFS_CM = (5.0, 10.0, 15.0)


# ── frame helpers ─────────────────────────────────────────────────────────────
def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _corridor_basis(approach: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (approach_hat, side_hat): the approach axis and a stable lateral
    axis perpendicular to it. The side axis is what the graded family slides
    along, so it must be deterministic; we build it from world-y, falling back to
    world-x for the degenerate case of a sideways approach."""
    a = _unit(approach)
    ref = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    side = _unit(np.cross(a, ref))
    return a, side


def _box(position, half, family) -> Dict:
    h = float(half)
    return {"kind": "box", "params": {"half_extents": [h, h, h]},
            "position": list(np.asarray(position, dtype=float)), "family": family}


# ── causal corridor families ──────────────────────────────────────────────────
def corridor_box(gpos, approach, half=DEFAULT_HALF, along=CAUSAL_ALONG) -> Dict:
    """The headline causal edit: a solid box on the descent corridor, expected to
    flip the grasp to infeasible (gen_cf_pairs places it gpos - approach*along)."""
    a = _unit(approach)
    return _box(np.asarray(gpos) - a * along, half, "corridor")


def null_box(gpos, table_height, half=DEFAULT_HALF) -> Dict:
    """The matched control: same box pushed off-corridor in y and lifted off the
    table, expected to leave the grasp feasible. Placed by absolute table height
    like the generator's null, not relative to the approach."""
    g = np.asarray(gpos, dtype=float)
    center = [g[0], g[1] + NULL_LATERAL, table_height + NULL_LIFT]
    return _box(center, half, "null")


def resting_pillar(gpos, approach, table_height, half_xy=0.02) -> Dict:
    """Gravity-plausible obstacle: a slim pillar standing on the table directly
    under the corridor, tall enough to rise into the descent. Not a floating box,
    so it answers the ecological-validity concern in the supplement. Its half
    height is set so the top sits ~3 cm above the grasp."""
    a = _unit(approach)
    # Foot of the corridor on the table, under the grasp.
    foot_xy = np.asarray(gpos, dtype=float)[:2] - a[:2] * 0.02
    top_z = float(np.asarray(gpos)[2]) + 0.03
    half_z = max((top_z - table_height) / 2.0, half_xy)
    center = [float(foot_xy[0]), float(foot_xy[1]), table_height + half_z]
    return {"kind": "box", "params": {"half_extents": [half_xy, half_xy, half_z]},
            "position": center, "family": "resting"}


def transit_box(gpos, table_height, half=0.04) -> Dict:
    """Obstacle in the arm's transit path rather than the final approach: a box
    set back toward the base and raised to torso height, so it blocks the path
    from home (the dominant blocked-transit failure mode) instead of the descent."""
    g = np.asarray(gpos, dtype=float)
    # Halfway between the base (x=0) and the grasp, lifted off the table.
    center = [g[0] * 0.5, g[1], table_height + 0.20]
    return _box(center, half, "transit")


# ── held-out shape families ───────────────────────────────────────────────────
def sphere(gpos, approach, radius=DEFAULT_HALF, along=CAUSAL_ALONG) -> Dict:
    """Held-out shape: a sphere on the corridor in place of the box. Same center,
    so it probes whether a model generalizes across obstacle shape."""
    a = _unit(approach)
    center = np.asarray(gpos) - a * along
    return {"kind": "sphere", "params": {"radius": float(radius)},
            "position": list(np.asarray(center, dtype=float)), "family": "shape"}


def lshape(gpos, approach, half=DEFAULT_HALF, along=CAUSAL_ALONG) -> Dict:
    """Held-out non-convex shape: two boxes forming an L on the corridor. The
    second arm is offset laterally in the obstacle frame (schema samples it the
    same way), so its bounding box overstates its true occupancy, the case a
    box-only representation gets wrong."""
    a = _unit(approach)
    center = np.asarray(gpos) - a * along
    h = float(half)
    return {"kind": "lshape",
            "params": {"half_extents": [h, h, h],
                       "half_extents_2": [h, h, h],
                       "offset_2": [2 * h, 0.0, 0.0]},
            "position": list(np.asarray(center, dtype=float)), "family": "shape"}


# ── parameterized sweeps ──────────────────────────────────────────────────────
def sized_box(gpos, approach, size_cm, along=CAUSAL_ALONG) -> Dict:
    """Corridor box at a swept size (half-extent = size_cm/100 m). family='size'
    so the audit can report which sizes a model survives."""
    obs = corridor_box(gpos, approach, half=size_cm / 100.0, along=along)
    obs["family"] = "size"
    return obs


def standoff_value(standoff_cm: float) -> float:
    """The planner standoff (m) for a standoff-family record. The obstacle itself
    is the default corridor box; only the oracle's pre-grasp distance changes,
    so the sweep lives in the planner call, not the geometry."""
    return standoff_cm / 100.0


def standoff_box(gpos, approach, along=CAUSAL_ALONG) -> Dict:
    obs = corridor_box(gpos, approach, along=along)
    obs["family"] = "standoff"
    return obs


# ── graded offsets ────────────────────────────────────────────────────────────
def graded_offsets(gpos, approach, half=DEFAULT_HALF, along=CAUSAL_ALONG,
                   offsets_cm=GRADED_OFFSETS_CM) -> List[Tuple[float, Dict]]:
    """Slide one box laterally off the finger axis, blocking to harmless. Returns
    (offset_cm, obstacle_dict) pairs; the driver relabels each with the planner so
    a model is forced to track where the obstacle is, not whether one exists."""
    a, side = _corridor_basis(approach)
    base = np.asarray(gpos, dtype=float) - a * along
    out = []
    for off_cm in offsets_cm:
        center = base + side * (off_cm / 100.0)
        obs = _box(center, half, "placement")
        out.append((float(off_cm), obs))
    return out


# ── new-family entry point ────────────────────────────────────────────────────
def from_spec(gpos, approach, table_height, spec: Dict) -> Dict:
    """Build an obstacle for an arbitrary new family from a single geometry spec.

    This is the paper's selling point: regenerating labels for a new obstacle
    family is the only step that calls the planner, and it is driven from one
    dict. spec carries:

        kind     "box" | "sphere" | "lshape"
        params   geometry (half_extents / radius / lshape fields)
        family   the split name this obstacle belongs to
        place    "corridor" (default) | "null" | "table" placement rule
        along    corridor setback in m (corridor placement only)
        lateral  lateral offset in m (corridor placement only)

    Placement, not geometry, is what couples an obstacle to the grasp, so the
    spec names a rule and we resolve the center here against this grasp.
    """
    kind = spec["kind"]
    params = dict(spec["params"])
    family = spec.get("family", "custom")
    place = spec.get("place", "corridor")
    along = float(spec.get("along", CAUSAL_ALONG))
    lateral = float(spec.get("lateral", 0.0))

    a, side = _corridor_basis(approach)
    g = np.asarray(gpos, dtype=float)
    if place == "corridor":
        center = g - a * along + side * lateral
    elif place == "null":
        center = np.array([g[0], g[1] + NULL_LATERAL, table_height + NULL_LIFT])
    elif place == "table":
        center = np.array([g[0], g[1], table_height + float(params.get("half_extents", [0, 0, 0.05])[2])])
    else:
        raise ValueError(f"unknown placement rule: {place}")

    obs = {"kind": kind, "params": params,
           "position": list(np.asarray(center, dtype=float)), "family": family}
    if spec.get("quat") is not None:
        obs["quat"] = list(np.asarray(spec["quat"], dtype=float))
    return obs
