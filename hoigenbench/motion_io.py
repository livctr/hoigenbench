"""Compact motion files: one ``motions/<task>.npz`` per reference run (format: docs/MOTIONS.md).

A motion file is a plain NumPy ``.npz`` (no pickled objects; ``np.load(path)`` reads it) derived from a run's raw log
(``hoigenbench.log``; the raw logs are on Hugging Face) by ``tools/export_motions.py``: the log's frames are decimated
to a fixed rate (30 fps by default), and the body, link and object poses, the object joint values, the two force
channels, a per-pair contact-force summary and small object-state channels are kept.

    from hoigenbench.motion_io import load_motion

    m = load_motion("motions/drink_water.npz")
    m.fps, m.T, m.duration_s                   # 30.0, frames, seconds
    pos, quat = m.link("RightHand")            # (T, 3), (T, 4) world frame, metres, wxyz
    m.qpos[:, m.joint_index["R_elbow_flex"]]   # (T,) rad
    m.contact_force_between("RightHandIndex4", "bottle")   # (T,) N
    m.meta["score"]["total"], m.meta["events"]

Conventions (docs/CONTRACT.md section 3): metres, radians, seconds, Newtons; quaternions w, x, y, z; world z up, the
subject faces +y. The body model itself (SMPL-X) is not part of a motion file.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "hoigenbench-motion"
VERSION = 1

# array name -> what it holds (T frames, J joints, L links, O objects, Q object joints, P contact pairs, E entities)
FIELDS = {
    "t": "(T,) float64 s: simulation time of each kept log frame",
    "src_frame": "(T,) int32: index of the frame in the raw log (log.npz)",
    "root_pos": "(T, 3) float32 m: pelvis free-joint position",
    "root_quat": "(T, 4) float32: pelvis free-joint orientation, wxyz",
    "qpos": "(T, J) float32 rad: the body's hinge angles, in joint_names order",
    "joint_names": "(J,) str", "joint_ranges": "(J, 2) float32 rad",
    "link_pos": "(T, L, 3) float32 m: world position of every body link frame",
    "link_quat": "(T, L, 4) float32: world orientation of every body link frame, wxyz",
    "link_names": "(L,) str", "link_parents": "(L,) int16: parent link index, -1 for the root",
    "obj_pos": "(T, O, 3) float32 m: object frames (up axis = local +z)",
    "obj_quat": "(T, O, 4) float32: wxyz", "object_names": "(O,) str",
    "obj_joint_q": "(T, Q) float32 rad or m: articulated object joint values (the log's extra/<name>_q)",
    "obj_joint_names": "(Q,) str: <name> of extra/<name>_q",
    "grip": "(T, 10) float32: grip effort per finger channel", "grip_channels": "(10,) str",
    "stiffness": "(T, 6) float32: stiffness per limb group", "stiffness_groups": "(6,) str",
    "contact_pairs": "(P, 2) int16: entity index pairs (into entity_names) with at least one body link",
    "contact_force": "(T, P) float32 N: summed normal force of each pair at each kept frame",
    "entity_names": "(E,) str: the body links, then furniture, objects, particle aggregates and the floor",
    "extra/<key>": "(T, ...) float32: small object-state channels of the log (thread angle, water level, ...)",
    "verts/<key>": "(T, K, 3) float32 m: a subset of a cloth / cable / film's vertices",
    "verts_idx/<key>": "(K,) int32: which vertices of the log's extra/<key> (T, V, 3) array verts/<key> keeps",
}


@dataclass
class Motion:
    """One compact motion. Arrays are C-contiguous; ``meta`` holds the task, score, events and provenance."""

    meta: dict[str, Any]
    t: np.ndarray
    src_frame: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray
    qpos: np.ndarray
    joint_names: list[str]
    joint_ranges: np.ndarray
    link_pos: np.ndarray
    link_quat: np.ndarray
    link_names: list[str]
    link_parents: np.ndarray
    obj_pos: np.ndarray
    obj_quat: np.ndarray
    object_names: list[str]
    obj_joint_q: np.ndarray
    obj_joint_names: list[str]
    grip: np.ndarray
    grip_channels: list[str]
    stiffness: np.ndarray
    stiffness_groups: list[str]
    contact_pairs: np.ndarray
    contact_force: np.ndarray
    entity_names: list[str]
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    verts: dict[str, np.ndarray] = field(default_factory=dict)
    verts_idx: dict[str, np.ndarray] = field(default_factory=dict)

    # ---- basics ---------------------------------------------------------------------------------------------
    @property
    def task(self) -> str:
        return self.meta["task"]

    @property
    def fps(self) -> float:
        return float(self.meta["fps"])

    @property
    def T(self) -> int:
        return len(self.t)

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.T else 0.0

    @cached_property
    def joint_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.joint_names)}

    @cached_property
    def link_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.link_names)}

    @cached_property
    def object_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.object_names)}

    @cached_property
    def entity_index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.entity_names)}

    def link(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(T, 3) position and (T, 4) wxyz orientation of a body link (e.g. "RightHand", "Head")."""
        i = self.link_index[name]
        return self.link_pos[:, i], self.link_quat[:, i]

    def obj(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(T, 3) position and (T, 4) wxyz orientation of an object frame (e.g. "bottle")."""
        i = self.object_index[name]
        return self.obj_pos[:, i], self.obj_quat[:, i]

    def obj_joint(self, name: str) -> np.ndarray:
        """(T,) value of an articulated object joint (e.g. "drawer" for the log's extra/drawer_q)."""
        return self.obj_joint_q[:, self.obj_joint_names.index(name)]

    def frame_at(self, t: float) -> int:
        """Index of the kept frame nearest to time t (s)."""
        return int(np.argmin(np.abs(self.t - t)))

    # ---- contacts -------------------------------------------------------------------------------------------
    def contact_force_between(self, a: str | list[str], b: str | list[str] | None = None) -> np.ndarray:
        """(T,) summed normal force (N) between any entity in ``a`` and any in ``b`` (or anything, if b is None).

        Only pairs with at least one body link whose force exceeded 0.5 N at some kept frame are stored, so
        object-object and object-furniture forces are not available here (they are in the raw log)."""
        A = {self.entity_index[n] for n in ([a] if isinstance(a, str) else a) if n in self.entity_index}
        P = self.contact_pairs.astype(np.int64)
        if b is None:
            m = np.isin(P[:, 0], list(A)) | np.isin(P[:, 1], list(A))
        else:
            B = {self.entity_index[n] for n in ([b] if isinstance(b, str) else b) if n in self.entity_index}
            m = (np.isin(P[:, 0], list(A)) & np.isin(P[:, 1], list(B))) | \
                (np.isin(P[:, 0], list(B)) & np.isin(P[:, 1], list(A)))
        return self.contact_force[:, m].sum(axis=1, dtype=np.float64)

    def touching(self, a: str | list[str], b: str | list[str] | None = None, threshold: float = 0.5) -> np.ndarray:
        """(T,) bool: the force between ``a`` and ``b`` exceeds ``threshold`` N (the rubrics' 0.5 N contact rule)."""
        return self.contact_force_between(a, b) > threshold


def _names(a: np.ndarray) -> list[str]:
    return [str(x) for x in a.tolist()]


def load_motion(path: str | Path) -> Motion:
    """Load ``motions/<task>.npz`` into a :class:`Motion` (no pickle needed; arrays are returned C-contiguous)."""
    with np.load(Path(path), allow_pickle=False) as z:
        A = {k: z[k] for k in z.files}
    meta = json.loads(str(A.pop("meta")))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file (format={meta.get('format')!r})")
    if int(meta.get("version", 0)) > VERSION:
        raise ValueError(f"{path}: format version {meta['version']} is newer than this loader ({VERSION})")
    c = {k: np.ascontiguousarray(v) if v.ndim >= 2 else v for k, v in A.items()}
    pre = lambda p: {k[len(p):]: v for k, v in c.items() if k.startswith(p)}   # noqa: E731
    return Motion(
        meta=meta, t=c["t"], src_frame=c["src_frame"], root_pos=c["root_pos"], root_quat=c["root_quat"],
        qpos=c["qpos"], joint_names=_names(c["joint_names"]), joint_ranges=c["joint_ranges"],
        link_pos=c["link_pos"], link_quat=c["link_quat"], link_names=_names(c["link_names"]),
        link_parents=c["link_parents"], obj_pos=c["obj_pos"], obj_quat=c["obj_quat"],
        object_names=_names(c["object_names"]), obj_joint_q=c["obj_joint_q"],
        obj_joint_names=_names(c["obj_joint_names"]), grip=c["grip"], grip_channels=_names(c["grip_channels"]),
        stiffness=c["stiffness"], stiffness_groups=_names(c["stiffness_groups"]), contact_pairs=c["contact_pairs"],
        contact_force=c["contact_force"], entity_names=_names(c["entity_names"]), extra=pre("extra/"),
        verts=pre("verts/"), verts_idx=pre("verts_idx/"))


def save_motion(path: str | Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> int:
    """Write a motion file: ``arrays`` (name -> array) plus ``meta`` (stored as the JSON string array "meta").

    Arrays with two or more axes are written time-major (Fortran order: each channel's frames are contiguous on
    disk), which roughly halves the deflated size; ``np.load`` returns them with the same shape and values. Returns the
    file size in bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "version": VERSION, **meta}
    items = {"meta": np.array(json.dumps(meta, separators=(",", ":"))), **arrays}
    tmp = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for k, a in items.items():
            a = np.asarray(a)
            if a.dtype == object:
                raise TypeError(f"{k}: object arrays are not allowed")
            if a.ndim >= 2:
                a = np.asfortranarray(a)
            buf = io.BytesIO()
            np.lib.format.write_array(buf, a, allow_pickle=False)
            info = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))    # fixed time: reproducible bytes
            zf.writestr(info, buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    tmp.replace(path)
    return path.stat().st_size
