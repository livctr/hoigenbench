"""Synthetic logs for cloth rubrics, built without a simulator (test-only).

The cloth tasks are pending_physics (MuJoCo 4.0.1 flex cloth is not in the repo yet), so taskkit.fakes cannot start
from a real rest log. This builds hoigenbench.log.Log objects from scratch:
- the body: SOMA-X link names (CONTRACT section 3) at a fixed seated or standing pose; a hand moves rigidly
  (palm + finger offsets) along min-jerk keyframes; the body's resting contacts (seat, floor) are always written;
- cloth: `extra/<name>_verts` (T, V, 3) from per-frame vertex arrays the test scripts (flat, folded, draped, ...);
  cloth-support contacts are derived from the vertices (a vertex within 4 mm of a support plane);
- rigid objects and fixtures: object frames (obj_pos / obj_quat) and `extra/<name>_q` joint tracks;
- hand-object contacts: pinch() / gather() write thumb + finger records at a moving point, with opposed normals.

    fl = ClothLog(duration_s=30, posture="seated", constants=C)
    V0 = grid_flat(...)                              # (V, 3)
    fl.cloth_keys("towel", [(0, V0), (5, V1), ...])  # piecewise-linear vertex interpolation between key shapes
    fl.hand_keys("R", [(0, None), (2, p_grip), ...]) # None = the rest pose
    fl.pinch("R", "towel", 2.0, 5.0, vertex=k)       # thumb + index on vertex k (its logged track) from 2 to 5 s
    log = fl.build()
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from hoigenbench.log import Log

I4 = np.array([1.0, 0.0, 0.0, 0.0])

SOMA_LINKS = [
    ("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Chest"),
    ("Neck2", "Neck1"), ("Head", "Neck2"),
    ("RightShoulder", "Chest"), ("RightArm", "RightShoulder"), ("RightForeArm", "RightArm"), ("RightHand", "RightForeArm"),
    ("RightHandThumb1", "RightHand"), ("RightHandThumb2", "RightHandThumb1"), ("RightHandThumb3", "RightHandThumb2"),
    ("RightHandIndex2", "RightHand"), ("RightHandIndex3", "RightHandIndex2"), ("RightHandIndex4", "RightHandIndex3"),
    ("RightHandMiddle2", "RightHand"), ("RightHandMiddle3", "RightHandMiddle2"), ("RightHandMiddle4", "RightHandMiddle3"),
    ("RightHandRing2", "RightHand"), ("RightHandRing3", "RightHandRing2"), ("RightHandRing4", "RightHandRing3"),
    ("RightHandPinky2", "RightHand"), ("RightHandPinky3", "RightHandPinky2"), ("RightHandPinky4", "RightHandPinky3"),
    ("LeftShoulder", "Chest"), ("LeftArm", "LeftShoulder"), ("LeftForeArm", "LeftArm"), ("LeftHand", "LeftForeArm"),
    ("LeftHandThumb1", "LeftHand"), ("LeftHandThumb2", "LeftHandThumb1"), ("LeftHandThumb3", "LeftHandThumb2"),
    ("LeftHandIndex2", "LeftHand"), ("LeftHandIndex3", "LeftHandIndex2"), ("LeftHandIndex4", "LeftHandIndex3"),
    ("LeftHandMiddle2", "LeftHand"), ("LeftHandMiddle3", "LeftHandMiddle2"), ("LeftHandMiddle4", "LeftHandMiddle3"),
    ("LeftHandRing2", "LeftHand"), ("LeftHandRing3", "LeftHandRing2"), ("LeftHandRing4", "LeftHandRing3"),
    ("LeftHandPinky2", "LeftHand"), ("LeftHandPinky3", "LeftHandPinky2"), ("LeftHandPinky4", "LeftHandPinky3"),
    ("RightLeg", "Hips"), ("RightShin", "RightLeg"), ("RightFoot", "RightShin"), ("RightToeBase", "RightFoot"),
    ("LeftLeg", "Hips"), ("LeftShin", "LeftLeg"), ("LeftFoot", "LeftShin"), ("LeftToeBase", "LeftFoot"),
]
LINKS = [n for n, _ in SOMA_LINKS]
PARENTS = [-1 if p is None else LINKS.index(p) for _, p in SOMA_LINKS]

# finger offsets from the palm frame, right hand, palm facing down (-z), fingers along +y (descriptive, cm-level)
_R_OFF = {"Thumb1": (-0.02, 0.02, -0.01), "Thumb2": (-0.04, 0.04, -0.02), "Thumb3": (-0.05, 0.06, -0.03),
          "Index2": (-0.025, 0.09, 0.0), "Index3": (-0.025, 0.12, 0.0), "Index4": (-0.025, 0.145, -0.005),
          "Middle2": (0.0, 0.09, 0.0), "Middle3": (0.0, 0.13, 0.0), "Middle4": (0.0, 0.155, -0.005),
          "Ring2": (0.018, 0.085, 0.0), "Ring3": (0.018, 0.12, 0.0), "Ring4": (0.018, 0.145, -0.005),
          "Pinky2": (0.033, 0.07, 0.0), "Pinky3": (0.033, 0.10, 0.0), "Pinky4": (0.033, 0.115, -0.005)}


def _rest_pose(posture: str) -> dict[str, np.ndarray]:
    """Fixed link positions (m, world frame of CONTRACT section 3) for a seated (drink_water chair) or standing body."""
    if posture == "seated":
        hip = np.array([0.0, -0.32, 0.50])
        hand_z, hand_y = 0.60, -0.15
        knee_y, foot_z = 0.10, 0.05
    else:
        hip = np.array([0.0, -0.35, 0.95])
        hand_z, hand_y = 0.80, -0.33
        knee_y, foot_z = -0.33, 0.05
    P = {"Hips": hip}
    P["Spine1"] = hip + [0, -0.02, 0.10]
    P["Spine2"] = hip + [0, -0.03, 0.22]
    P["Chest"] = hip + [0, -0.04, 0.35]
    P["Neck1"] = hip + [0, -0.05, 0.52]
    P["Neck2"] = hip + [0, -0.04, 0.58]
    P["Head"] = hip + [0, -0.03, 0.66]
    for s, sx in (("Right", 1.0), ("Left", -1.0)):
        sh = hip + [0.158 * sx, -0.06, 0.507]
        P[f"{s}Shoulder"] = hip + [0.06 * sx, -0.05, 0.47]
        P[f"{s}Arm"] = sh
        P[f"{s}ForeArm"] = np.array([0.18 * sx, hand_y - 0.20, (sh[2] + hand_z) / 2])
        P[f"{s}Hand"] = np.array([0.16 * sx, hand_y, hand_z])
        P[f"{s}Leg"] = hip + [0.09 * sx, 0.0, -0.05]
        P[f"{s}Shin"] = np.array([0.10 * sx, knee_y, hip[2] - 0.05 if posture == "seated" else 0.50])
        P[f"{s}Foot"] = np.array([0.10 * sx, knee_y + 0.02, foot_z + 0.05])
        P[f"{s}ToeBase"] = np.array([0.10 * sx, knee_y + 0.15, foot_z])
        for k, off in _R_OFF.items():
            P[f"{s}Hand{k}"] = P[f"{s}Hand"] + np.array([off[0] * sx, off[1], off[2]])
    return P


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def keys_track(t: np.ndarray, keys: list, rest, shape) -> np.ndarray:
    """Min-jerk interpolation between keyframes [(t_k, value or None = rest)]; before the first / after the last key the
    value holds."""
    vals = [np.asarray(rest if v is None else v, np.float64) for _, v in keys]
    ts = [float(tk) for tk, _ in keys]
    out = np.empty((len(t),) + tuple(shape))
    out[:] = vals[0]
    for (t0, v0), (t1, v1) in zip(zip(ts, vals), zip(ts[1:], vals[1:])):
        m = (t >= t0) & (t <= t1)
        s = minjerk((t[m] - t0) / max(t1 - t0, 1e-9))
        out[m] = v0 + (v1 - v0) * s.reshape((-1,) + (1,) * len(shape))
    out[t > ts[-1]] = vals[-1]
    return out


# =====================================================================================================================
# cloth geometry
# =====================================================================================================================
def grid_flat(nx: int, ny: int, lx: float, ly: float, centre, z: float, yaw_deg: float = 0.0) -> np.ndarray:
    """(nx * ny, 3) a flat grid lying at height z, vertex k = ix * ny + iy (MuJoCo flexcomp order), x across lx."""
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    x = (ix.ravel() / (nx - 1) - 0.5) * lx
    y = (iy.ravel() / (ny - 1) - 0.5) * ly
    a = math.radians(yaw_deg)
    xr, yr = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    c = np.asarray(centre, np.float64)
    return np.stack([xr + c[0], yr + c[1], np.full_like(x, z)], -1)


def fold(V: np.ndarray, p, d, angle: float = math.pi, moving_side: float = 1.0, lift: float = 0.004) -> np.ndarray:
    """Rotate the vertices on one side of the crease line (through p along the horizontal direction d) about that
    line by `angle` (pi = folded flat on top). moving_side = +1 moves the side where (v - p) . (z x d) > 0. The axis
    sits lift / 2 above the highest vertex near the crease so the folded part lands one layer higher."""
    V = np.array(V, np.float64)
    p = np.asarray(p, np.float64).copy()
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    nrm = np.cross([0.0, 0.0, 1.0], d)
    rel = V - p
    side = (rel @ nrm) * moving_side > 0
    near = np.abs(rel @ nrm) < 0.03
    zc = V[near, 2].max() if near.any() else V[:, 2].max()
    p[2] = zc + lift / 2
    rel = V - p
    # Rodrigues about d, sign so that the moving side rises first
    k = d * (-moving_side)
    c, s = math.cos(angle), math.sin(angle)
    r = rel[side]
    rot = r * c + np.cross(k, r) * s + np.outer(r @ k, k) * (1 - c)
    V[side] = p + rot
    return V


def lerp_shapes(t: np.ndarray, keys: list) -> np.ndarray:
    """(T, V, 3) piecewise min-jerk interpolation between key vertex arrays [(t_k, V_k)] (shape morphs, not physics)."""
    ts = [float(a) for a, _ in keys]
    Vs = [np.asarray(v, np.float64) for _, v in keys]
    out = np.empty((len(t),) + Vs[0].shape)
    out[:] = Vs[0]
    for (t0, V0), (t1, V1) in zip(zip(ts, Vs), zip(ts[1:], Vs[1:])):
        m = (t >= t0) & (t <= t1)
        s = minjerk((t[m] - t0) / max(t1 - t0, 1e-9))
        out[m] = V0[None] + (V1 - V0)[None] * s[:, None, None]
    out[t > ts[-1]] = Vs[-1]
    return out


# =====================================================================================================================
# the log builder
# =====================================================================================================================
class ClothLog:
    def __init__(self, duration_s: float, constants: dict, posture: str = "seated", hz: float = 60.0,
                 objects: Sequence[str] = (), entities: Sequence[str] = (), supports: dict | None = None):
        """constants: the scene constants (table, objects incl. cloth entries); objects: logged object frames;
        entities: extra non-link entities (cloth entities, fixtures, furniture); supports: {entity: z of its top}
        planes for automatic cloth-support contacts."""
        self.hz = float(hz)
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / self.hz
        self.C = constants
        self.posture = posture
        self.rest = _rest_pose(posture)
        self.objects = list(objects)
        ents = list(LINKS) + list(self.objects)
        for e in entities:
            if e not in ents:
                ents.append(e)
        for e in ("floor",) + (("chair",) if posture == "seated" else ()):
            if e not in ents:
                ents.append(e)
        self.entities = ents
        self.supports = dict(supports or {})
        self.link_pos = np.repeat(np.stack([self.rest[n] for n in LINKS])[None], self.T, 0)
        self.link_quat = np.tile(I4, (self.T, len(LINKS), 1))
        self.obj_pos = np.zeros((self.T, len(self.objects), 3))
        self.obj_quat = np.tile(I4, (self.T, len(self.objects), 1))
        self.extra: dict[str, np.ndarray] = {}
        self.cloth: dict[str, np.ndarray] = {}
        self.recs: list[tuple] = []          # (frames, a, b, force, points, normals)
        self.no_support: dict[str, np.ndarray] = {}

    # ---- frames ------------------------------------------------------------------------------------------------
    def fr(self, t0: float, t1: float | None = None) -> np.ndarray:
        a = int(round(t0 * self.hz))
        b = self.T - 1 if t1 is None else min(int(round(t1 * self.hz)), self.T - 1)
        return np.arange(max(a, 0), b + 1)

    # ---- body --------------------------------------------------------------------------------------------------
    def hand_keys(self, side: str, keys: list) -> None:
        """Palm position keyframes [(t, pos or None = rest)]; the fingers follow rigidly, the forearm by 60 %."""
        s = "Right" if side == "R" else "Left"
        sx = 1.0 if side == "R" else -1.0
        rest = self.rest[f"{s}Hand"]
        P = keys_track(self.t, keys, rest, (3,))
        i = LINKS.index(f"{s}Hand")
        self.link_pos[:, i] = P
        for k, off in _R_OFF.items():
            j = LINKS.index(f"{s}Hand{k}")
            self.link_pos[:, j] = P + np.array([off[0] * sx, off[1], off[2]])
        fa = LINKS.index(f"{s}ForeArm")
        self.link_pos[:, fa] = self.rest[f"{s}ForeArm"] + 0.6 * (P - rest)

    def hand_pos(self, side: str) -> np.ndarray:
        return self.link_pos[:, LINKS.index("RightHand" if side == "R" else "LeftHand")]

    def set_root(self, P: np.ndarray) -> None:
        """Move the whole body by a (T, 3) offset track (e.g. a walk-away fake)."""
        self.link_pos += P[:, None, :]

    # ---- objects -----------------------------------------------------------------------------------------------
    def obj_keys(self, name: str, keys: list, quat_keys: list | None = None) -> None:
        i = self.objects.index(name)
        self.obj_pos[:, i] = keys_track(self.t, keys, keys[0][1], (3,))
        if quat_keys:
            q = keys_track(self.t, quat_keys, quat_keys[0][1], (4,))
            self.obj_quat[:, i] = q / np.linalg.norm(q, axis=-1, keepdims=True)

    def set_extra(self, key: str, values) -> None:
        v = np.asarray(values, np.float64)
        if v.ndim == 0:
            v = np.full(self.T, float(v))
        self.extra[key] = v

    def extra_keys(self, key: str, keys: list) -> None:
        self.extra[key] = keys_track(self.t, keys, keys[0][1], ())

    # ---- cloth -------------------------------------------------------------------------------------------------
    def cloth_keys(self, name: str, keys: list) -> None:
        self.cloth[name] = lerp_shapes(self.t, keys)

    def cloth_set(self, name: str, V: np.ndarray) -> None:
        self.cloth[name] = np.asarray(V, np.float64)

    def vertex(self, name: str, k) -> np.ndarray:
        """(T, 3) track of vertex k (or the mean of indices k) of cloth `name`."""
        V = self.cloth[name]
        return V[:, np.atleast_1d(k)].mean(1)

    # ---- contacts ----------------------------------------------------------------------------------------------
    def contact(self, a: str, b: str, frames, points, normals, force=2.0) -> None:
        frames = np.asarray(frames, np.int64)
        if len(frames) == 0:
            return
        P = np.broadcast_to(np.asarray(points, np.float64), (len(frames), 3)) if np.ndim(points) == 1 else \
            np.asarray(points, np.float64)
        N = np.broadcast_to(np.asarray(normals, np.float64), (len(frames), 3))
        Fv = np.broadcast_to(np.asarray(force, np.float64), (len(frames),))
        self.recs.append((frames, a, b, Fv.copy(), P.copy(), N.copy()))

    def pinch(self, side: str, ent: str, t0: float, t1: float, vertex=None, cloth: str | None = None, point=None,
              force: float = 2.0, finger: str = "Index", move_hand: bool = True) -> None:
        """Thumb tip below and finger tip above a point of the cloth (a vertex track, or a fixed / (T, 3) point),
        normals opposed (thumb pushes +z into the cloth, the finger -z). move_hand: the palm follows the point."""
        fr = self.fr(t0, t1)
        if vertex is not None:
            P = self.vertex(cloth or ent, vertex)[fr]
        else:
            P = np.broadcast_to(np.asarray(point, np.float64), (self.T, 3))[fr] if np.ndim(point) == 1 else \
                np.asarray(point, np.float64)[fr]
        s = "Right" if side == "R" else "Left"
        if move_hand:
            sx = 1.0 if side == "R" else -1.0
            hp = self.hand_pos(side).copy()
            off_f = np.array([_R_OFF[f"{finger}4"][0] * sx, _R_OFF[f"{finger}4"][1], _R_OFF[f"{finger}4"][2]])
            hp[fr] = P - off_f - [0, 0, 0.005]
            # keep it continuous: blend 0.3 s before
            self._hand_override(side, fr, hp[fr])
        self.contact(f"{s}HandThumb3", ent, fr, P - [0, 0, 0.003], [0, 0, 1.0], force)
        self.contact(f"{s}Hand{finger}4", ent, fr, P + [0, 0, 0.003], [0, 0, -1.0], force)

    def gather(self, side: str, ent: str, t0: float, t1: float, vertex=None, cloth: str | None = None, point=None,
               force: float = 2.0, move_hand: bool = True) -> None:
        """A handful: thumb + index + middle + ring around a point of the cloth."""
        fr = self.fr(t0, t1)
        if vertex is not None:
            P = self.vertex(cloth or ent, vertex)[fr]
        else:
            P = np.broadcast_to(np.asarray(point, np.float64), (self.T, 3))[fr] if np.ndim(point) == 1 else \
                np.asarray(point, np.float64)[fr]
        s = "Right" if side == "R" else "Left"
        if move_hand:
            self._hand_override(side, fr, P - [0, 0.12, -0.01])
        self.contact(f"{s}HandThumb3", ent, fr, P - [0, 0, 0.004], [0, 0, 1.0], force)
        for f in ("Index4", "Middle4", "Ring4"):
            self.contact(f"{s}Hand{f}", ent, fr, P + [0, 0, 0.004], [0, 0, -1.0], force)

    def press(self, link: str, ent: str, t0: float, t1: float, point, normal=(0, 0, -1.0), force: float = 3.0) -> None:
        self.contact(link, ent, self.fr(t0, t1), point, normal, force)

    def _hand_override(self, side: str, fr: np.ndarray, P: np.ndarray) -> None:
        s = "Right" if side == "R" else "Left"
        sx = 1.0 if side == "R" else -1.0
        i = LINKS.index(f"{s}Hand")
        delta = P - self.link_pos[fr, i]
        self.link_pos[fr, i] = P
        for k in _R_OFF:
            j = LINKS.index(f"{s}Hand{k}")
            self.link_pos[fr, j] += delta
        fa = LINKS.index(f"{s}ForeArm")
        self.link_pos[fr, fa] += 0.6 * delta

    def suppress_support(self, name: str, frames) -> None:
        m = self.no_support.setdefault(name, np.zeros(self.T, bool))
        m[np.asarray(frames, np.int64)] = True

    def _support_records(self) -> None:
        for name, V in self.cloth.items():
            ent = self.C["objects"][name].get("entity", name)
            mass = float(self.C["objects"][name].get("mass", 0.1))
            nv = V.shape[1]
            for sup, z in self.supports.items():
                touch = np.abs(V[:, :, 2] - z) < 0.004 + 0.002
                n = touch.sum(1)
                fr = np.nonzero(n > 0)[0]
                if name in self.no_support:
                    fr = fr[~self.no_support[name][fr]]
                if len(fr) == 0:
                    continue
                P = np.stack([V[f][touch[f]].mean(0) for f in fr])
                F = mass * 9.81 * n[fr] / nv
                # normal from the support into the cloth: up
                self.contact(sup, ent, fr, P, [0, 0, 1.0], np.maximum(F, 0.02))

    def _body_rest(self) -> None:
        allf = np.arange(self.T)
        if self.posture == "seated":
            self.contact("Hips", "chair", allf, self.rest["Hips"] - [0, 0, 0.08], [0, 0, -1.0], 300.0)
            for s in ("Right", "Left"):
                self.contact(f"{s}Leg", "chair", allf, self.rest[f"{s}Leg"] - [0, 0, 0.05], [0, 0, -1.0], 100.0)
        for s in ("Right", "Left"):
            self.contact(f"{s}Foot", "floor", allf, self.rest[f"{s}Foot"] - [0, 0, 0.05], [0, 0, -1.0],
                         100.0 if self.posture == "seated" else 360.0)

    # ---- build -------------------------------------------------------------------------------------------------
    def build(self) -> Log:
        self._support_records()
        self._body_rest()
        ei = {n: i for i, n in enumerate(self.entities)}
        fr_, a_, b_, f_, p_, n_ = [], [], [], [], [], []
        for frames, a, b, Fv, P, N in self.recs:
            ia, ib = ei[a], ei[b]
            if ia > ib:
                ia, ib, N = ib, ia, -N
            fr_.append(frames)
            a_.append(np.full(len(frames), ia))
            b_.append(np.full(len(frames), ib))
            f_.append(Fv)
            p_.append(P)
            n_.append(N)
        cat = (lambda xs, dt, shape: np.concatenate(xs).astype(dt) if xs else np.zeros(shape, dt))
        arrays = {
            "t": self.t.copy(),
            "qpos": np.zeros((self.T, 1), np.float32),
            "root_pos": self.link_pos[:, 0].astype(np.float32),
            "root_quat": np.tile(I4, (self.T, 1)).astype(np.float32),
            "link_pos": self.link_pos.astype(np.float32),
            "link_quat": self.link_quat.astype(np.float32),
            "obj_pos": self.obj_pos.astype(np.float32),
            "obj_quat": self.obj_quat.astype(np.float32),
            "contact_frame": cat(fr_, np.int32, (0,)),
            "contact_a": cat(a_, np.int16, (0,)),
            "contact_b": cat(b_, np.int16, (0,)),
            "contact_force": cat(f_, np.float32, (0,)),
            "contact_point": cat(p_, np.float32, (0, 3)),
            "contact_normal": cat(n_, np.float32, (0, 3)),
        }
        arrays["contact_depth"] = np.full(len(arrays["contact_frame"]), 0.0005, np.float32)
        for name, V in self.cloth.items():
            arrays[f"extra/{name}_verts"] = V.astype(np.float32)
        for k, v in self.extra.items():
            arrays[f"extra/{k}"] = np.asarray(v)
        meta = {"control_hz": self.hz, "joint_names": ["dummy"], "joint_ranges": [[-1.0, 1.0]],
                "link_names": list(LINKS), "link_parents": list(PARENTS), "object_names": list(self.objects),
                "entity_names": list(self.entities), "n_frames": self.T, "policy_end_frame": self.T - 1,
                "subject": {"set": "smplx", "id": "neutral"}, "error": None}
        return Log(arrays, meta, dict(self.C))
