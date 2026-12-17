"""The episode log: everything a rubric may read. Written by the sim runner, read by rubrics and reports.

Rubrics run on logs only (never on a live sim), so a log from any simulator that fills this schema can be scored.

Files in a run directory:
  log.npz        arrays below (np.savez_compressed)
  log_meta.json  names, rates, frame markers
  constants.json the scene constants (hoigenbench.sim.scene builds them; see CONTRACT.md section 4)

Arrays (T = frames at control_hz, L = links, O = objects, N = particles, K = contact records):
  t               (T,)      float64  seconds
  qpos            (T, J)    float32  the body's hinge angles (rad), in meta.joint_names order
  root_pos        (T, 3)    float32  pelvis (free joint) position
  root_quat       (T, 4)    float32  pelvis orientation, wxyz
  link_pos        (T, L, 3) float32  world position of every body link frame, in meta.link_names order
  link_quat       (T, L, 4) float32  wxyz
  obj_pos         (T, O, 3) float32  object frames (meta.object_names), z up in each object's frame
  obj_quat        (T, O, 4) float32
  particles       (T, N, 3) float32  particle centres (may be absent if the task has none)
  contact_frame   (K,)      int32    frame index
  contact_a       (K,)      int16    entity index (meta.entity_names), contact_a < contact_b
  contact_b       (K,)      int16
  contact_force   (K,)      float32  summed normal force (N), averaged over the physics steps of the frame
  contact_point   (K, 3)    float32  force-weighted mean world contact point
  contact_normal  (K, 3)    float32  force-weighted mean unit normal, pointing from a to b
  contact_depth   (K,)      float32  deepest penetration (m, >= 0) among the pair's contacts during the frame
  stiffness       (T, G)    float32  stiffness channel per group (meta.stiffness_groups), body v2
  grip            (T, F)    float32  grip effort per finger channel (meta.grip_channels), body v2
  extra/<key>     (T, ...)  any      object-specific ground truth (e.g. extra/cap_thread_engaged)

log_meta.json holds: control_hz, joint_names, joint_ranges (J, 2), link_names, link_parents (L,) (parent link index,
-1 for the root), object_names, entity_names, particle_entity, policy_end_frame, n_frames, wall_time_s,
realtime_factor, subject, error, stiffness_groups, grip_channels (body v2).

Entities = links + objects + aggregates. Every particle maps to one aggregate entity (e.g. "water"); "floor" is an
entity. Particle-particle contacts are not logged. A thread engagement (a constraint, not a geometric contact) is
logged as a contact between its two objects with force = the constraint force magnitude (>= 1 N while engaged).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

CONTACT_THRESHOLD_N = 0.5


@dataclass
class Log:
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any]
    constants: dict[str, Any] = field(default_factory=dict)

    # ---- io -------------------------------------------------------------------------------------------------
    def save(self, run_dir: str | Path) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_dir / "log.npz", **self.arrays)
        (run_dir / "log_meta.json").write_text(json.dumps(self.meta, indent=1))
        (run_dir / "constants.json").write_text(json.dumps(self.constants, indent=1))

    @classmethod
    def load(cls, run_dir: str | Path) -> "Log":
        run_dir = Path(run_dir)
        with np.load(run_dir / "log.npz") as z:
            arrays = {k: z[k] for k in z.files}
        meta = json.loads((run_dir / "log_meta.json").read_text())
        cp = run_dir / "constants.json"
        constants = json.loads(cp.read_text()) if cp.exists() else {}
        return cls(arrays, meta, constants)

    # ---- basics ---------------------------------------------------------------------------------------------
    def __getitem__(self, k: str) -> np.ndarray:
        return self.arrays[k]

    @property
    def t(self) -> np.ndarray:
        return self.arrays["t"]

    @property
    def T(self) -> int:
        return len(self.arrays["t"])

    @property
    def hz(self) -> float:
        return float(self.meta["control_hz"])

    @cached_property
    def entity_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.meta["entity_names"])}

    @cached_property
    def link_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.meta["link_names"])}

    @cached_property
    def object_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.meta["object_names"])}

    def link_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        i = self.link_index[name]
        return self.arrays["link_pos"][:, i], self.arrays["link_quat"][:, i]

    def obj_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        i = self.object_index[name]
        return self.arrays["obj_pos"][:, i], self.arrays["obj_quat"][:, i]

    # ---- contacts -------------------------------------------------------------------------------------------
    def _ids(self, names: str | list[str]) -> np.ndarray:
        names = [names] if isinstance(names, str) else names
        return np.array([self.entity_index[n] for n in names if n in self.entity_index], dtype=np.int64)

    def contact_records(self, a: str | list[str], b: str | list[str] | None = None) -> np.ndarray:
        """Indices into the contact_* arrays of records between any entity in `a` and any in `b` (or anything)."""
        ca, cb = self.arrays["contact_a"].astype(np.int64), self.arrays["contact_b"].astype(np.int64)
        A = self._ids(a)
        if b is None:
            m = np.isin(ca, A) | np.isin(cb, A)
        else:
            B = self._ids(b)
            m = (np.isin(ca, A) & np.isin(cb, B)) | (np.isin(ca, B) & np.isin(cb, A))
        return np.nonzero(m)[0]

    def force(self, a: str | list[str], b: str | list[str] | None = None) -> np.ndarray:
        """(T,) summed normal force between the entity sets `a` and `b` (or `a` and anything) per frame."""
        idx = self.contact_records(a, b)
        out = np.zeros(self.T, dtype=np.float64)
        np.add.at(out, self.arrays["contact_frame"][idx], self.arrays["contact_force"][idx])
        return out

    def touching(self, a: str | list[str], b: str | list[str] | None = None,
                 threshold: float = CONTACT_THRESHOLD_N) -> np.ndarray:
        """(T,) bool: c(a, b) = 1 iff the force between them exceeds the threshold (0.5 N by default)."""
        return self.force(a, b) > threshold

    def contact_point(self, a: str, b: str) -> np.ndarray:
        """(T, 3) contact point between two single entities (NaN on frames without a record)."""
        out = np.full((self.T, 3), np.nan)
        idx = self.contact_records(a, b)
        out[self.arrays["contact_frame"][idx]] = self.arrays["contact_point"][idx]
        return out
