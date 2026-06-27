"""Load the released benchmark and hand the audit ready-to-score variants.

A benchmark directory holds three things:

  pairs.json    serialized CFPair records (ids, grasp pose, obstacle spec, labels)
  groups.json   serialized GradedGroup records (optional)
  clouds.npz    clear scene points keyed by cloud_key, present for the smoke
                sample; for the full release this is absent and the clouds come
                from a GraspNet-1B scene directory instead

The loader resolves each record's clear cloud, materialises the obstacle points,
and yields a PairSample / GroupSample whose arrays go straight to a predictor.
Nothing here calls a planner; the labels were baked in when the set was built.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .schema import (CFPair, GradedGroup, GradedOffset, Grasp, Obstacle,
                     SceneRef)


# ── scene providers ───────────────────────────────────────────────────────────
class SceneProvider:
    """Resolves a cloud_key to (points, seg). Subclassed per data source."""

    def cloud(self, key: str) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class InlineProvider(SceneProvider):
    """Clouds bundled with the sample in a single npz (key -> points/seg)."""

    def __init__(self, npz_path: str):
        self._z = np.load(npz_path)

    def cloud(self, key: str) -> Tuple[np.ndarray, np.ndarray]:
        pts = self._z[f"{key}__points"].astype(np.float32)
        seg = self._z[f"{key}__seg"].astype(np.int32)
        return pts, seg


class GraspNetProvider(SceneProvider):
    """Clouds materialised from downloaded GraspNet-1B aligned scene npz files."""

    def __init__(self, scenes_dir: str):
        self.scenes_dir = scenes_dir

    def cloud(self, key: str) -> Tuple[np.ndarray, np.ndarray]:
        path = os.path.join(self.scenes_dir, f"scene_{key}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"scene cloud {path} not found. Download the GraspNet-1B scenes "
                f"and point --scenes-dir at them (see data/README.md).")
        with np.load(path) as f:
            return f["points"].astype(np.float32), f["seg_ids"].astype(np.int32)


# ── audit-ready samples ───────────────────────────────────────────────────────
@dataclass
class PairSample:
    pair_id: str
    grasp: Grasp
    clear_points: np.ndarray
    clear_seg: np.ndarray
    obstacle_points: np.ndarray          # points added on top of the clear cloud
    family: str
    split: str

    @property
    def inserted_points(self) -> np.ndarray:
        return np.concatenate([self.clear_points, self.obstacle_points], axis=0)

    @property
    def inserted_seg(self) -> np.ndarray:
        obs = np.full(len(self.obstacle_points), -1, dtype=self.clear_seg.dtype)
        return np.concatenate([self.clear_seg, obs], axis=0)


@dataclass
class GroupSample:
    group_id: str
    grasp: Grasp
    clear_points: np.ndarray
    clear_seg: np.ndarray
    offsets: List[Tuple[np.ndarray, float]]   # (obstacle_points, label) per offset
    split: str


# ── benchmark ─────────────────────────────────────────────────────────────────
class CFBenchmark:
    def __init__(self, pairs: List[CFPair], groups: List[GradedGroup],
                 provider: SceneProvider):
        self.pairs = pairs
        self.groups = groups
        self.provider = provider

    @classmethod
    def load(cls, bench_dir: str, scenes_dir: Optional[str] = None) -> "CFBenchmark":
        pairs = [_pair_from_dict(d) for d in _read_json(os.path.join(bench_dir, "pairs.json"))]
        groups_path = os.path.join(bench_dir, "groups.json")
        groups = ([_group_from_dict(d) for d in _read_json(groups_path)]
                  if os.path.exists(groups_path) else [])
        clouds_npz = os.path.join(bench_dir, "clouds.npz")
        if scenes_dir:
            provider: SceneProvider = GraspNetProvider(scenes_dir)
        elif os.path.exists(clouds_npz):
            provider = InlineProvider(clouds_npz)
        else:
            raise FileNotFoundError(
                f"no clouds.npz in {bench_dir} and no --scenes-dir given.")
        return cls(pairs, groups, provider)

    def iter_pairs(self, split: Optional[str] = None,
                   family: Optional[str] = None) -> Iterator[PairSample]:
        for p in self.pairs:
            if split and p.split != split:
                continue
            if family and p.obstacle.family != family:
                continue
            if p.clear_points is not None:
                pts, seg = p.clear_points, p.clear_seg
            else:
                pts, seg = self.provider.cloud(p.ref.cloud_key())
            yield PairSample(p.pair_id, p.grasp, pts, seg,
                             p.obstacle.points(), p.obstacle.family, p.split)

    def iter_groups(self, split: Optional[str] = None) -> Iterator[GroupSample]:
        for g in self.groups:
            if split and g.split != split:
                continue
            if g.clear_points is not None:
                pts, seg = g.clear_points, g.clear_seg
            else:
                pts, seg = self.provider.cloud(g.ref.cloud_key())
            offs = [(o.obstacle.points(), o.label) for o in g.offsets]
            yield GroupSample(g.group_id, g.grasp, pts, seg, offs, g.split)

    @property
    def families(self) -> List[str]:
        return sorted({p.obstacle.family for p in self.pairs})


# ── (de)serialization ─────────────────────────────────────────────────────────
def _read_json(path: str):
    with open(path) as f:
        return json.load(f)


def _grasp_from_dict(d: Dict) -> Grasp:
    return Grasp(np.asarray(d["pose"], np.float32), float(d["width"]), float(d["score"]))


def _obstacle_from_dict(d: Dict) -> Obstacle:
    return Obstacle(d["kind"], d["params"], np.asarray(d["position"], np.float32),
                    d.get("family", "corridor"),
                    np.asarray(d["quat"], np.float32) if d.get("quat") else None)


def _ref_from_dict(d: Dict) -> SceneRef:
    return SceneRef(int(d["scene_id"]), d["camera"], int(d["ann_id"]),
                    int(d["obj_id"]), int(d["grasp_index"]))


def _pair_from_dict(d: Dict) -> CFPair:
    return CFPair(
        pair_id=d["pair_id"],
        ref=_ref_from_dict(d["ref"]),
        grasp=_grasp_from_dict(d["grasp"]),
        obstacle=_obstacle_from_dict(d["obstacle"]),
        clear_label=float(d.get("clear_label", 1.0)),
        obstacle_label=float(d.get("obstacle_label", 0.0)),
        failure_mode=d.get("failure_mode", "blocked_approach"),
        split=d.get("split", "novel"),
    )


def _group_from_dict(d: Dict) -> GradedGroup:
    offs = [GradedOffset(float(o["offset_cm"]), _obstacle_from_dict(o["obstacle"]),
                         float(o["label"]), o.get("reason", ""))
            for o in d["offsets"]]
    return GradedGroup(d["group_id"], _ref_from_dict(d["ref"]),
                       _grasp_from_dict(d["grasp"]), offs, d.get("split", "novel"))
