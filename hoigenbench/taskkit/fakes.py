"""Fake-log generator for rubric tests: synthetic episode logs built WITHOUT the simulator, starting
from the task's real rest frame, so entity names, link names, constants and resting contacts are the real ones.

    from hoigenbench.taskkit import fakes as F
    rest = F.rest_log("my_task")                      # tasks/my_task/source/rest_log (written by hgb taskcheck)
    log = F.null_log(rest, duration_s=20)             # do nothing: the rest frame held, resting contacts kept

    fl = F.FakeLog(rest, duration_s=12)               # a scripted success:
    fl.reach("R", "glass", 1.0, 2.0)                  #   the right palm to its grip pose on the glass (auto layout)
    fl.grasp("R", "glass", 2.0, 6.0)                  #   held (contacts + the hand rigidly attached) from 2.0 to 6.0 s
    fl.move("glass", [(2.4, None), (3.4, [0.0, 0.25, 0.86]), (5.2, [0.05, 0.30, 0.74])])   # lift, carry, set down
    fl.home("R", 6.2, 7.6)                            #   back to the rest pose
    log = fl.build()

Model (descriptive, enough for rubrics, not physics):
* The body stays in its rest pose except the hands: a hand moves rigidly (palm + fingers, the rest shape), the forearm
  and upper arm translate by 60 % / 20 % of the wrist's displacement. Resting body contacts (seat, floor, hands on the
  thighs) are kept on frames where both their links are within 1 cm of rest.
* Objects follow min-jerk keyframe tracks. An object rests on a support (its contacts with the support at rest,
  carried in the object's frame) whenever it is not moving; `move(..., support_after=...)` says where it lands.
* A grasp attaches the hand to the object (the offset at the closing time) and writes contact records for the
  layout's links: points on the object's box (constants aabb / radius+height / length+width+height), normals from the
  link into the object, a force per contact.
* Mechanisms: press() writes the button depth pulse and the press counters (constants button S2 / release), actuate()
  a fixture's extra/<name>_q (and moves its handle frame by fixtures.handle_pose_at), set_extra() anything else.
* Exploit transforms: slide() (pushed along its support by a palm, no grasp), knock_over(), flick(), and the
  author's own keyword switches (the other hand, carried past the goal, held without the action, ...).
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA

REPO = Path(__file__).resolve().parents[2]
I4 = np.array([1.0, 0.0, 0.0, 0.0])
G = 9.81


# =====================================================================================================================
# rest logs
# =====================================================================================================================
def rest_log_dir(slug: str) -> Path:
    return REPO / "tasks" / slug / "source" / "rest_log"


def rest_log(slug_or_dir: str | Path) -> Log:
    """The task's rest log (a real null-policy run reduced to its first and last frame: hgb taskcheck --write-rest)."""
    p = Path(slug_or_dir)
    d = p if p.is_dir() else rest_log_dir(str(slug_or_dir))
    if not (d / "log.npz").exists():
        raise FileNotFoundError(f"no rest log at {d}: run `hgb taskcheck {slug_or_dir} --write-rest` (pool author) "
                                "to write it from a real null run")
    return Log.load(d)


def reduce_log(log: Log, frames: Sequence[int] = (0, -1)) -> Log:
    """A copy of `log` with only `frames` (contacts of those frames, renumbered)."""
    T = log.T
    fr = [f % T for f in frames]
    A = log.arrays
    out = {}
    for k, v in A.items():
        if k.startswith("contact_"):
            continue
        v = np.asarray(v)
        out[k] = v[fr] if v.ndim >= 1 and len(v) == T else v
    cf = np.asarray(A.get("contact_frame", np.zeros(0, np.int32)))
    keep = np.isin(cf, fr)
    remap = {f: i for i, f in enumerate(fr)}
    for k, v in A.items():
        if k.startswith("contact_"):
            out[k] = np.asarray(v)[keep]
    if "contact_frame" in out:
        out["contact_frame"] = np.array([remap[int(f)] for f in out["contact_frame"]], dtype=np.int32)
    meta = dict(log.meta)
    meta["n_frames"] = len(fr)
    meta["policy_end_frame"] = len(fr) - 1
    meta["reduced_from"] = {"frames": fr, "n_frames": T}
    return Log(out, meta, copy.deepcopy(log.constants))


# =====================================================================================================================
# geometry helpers
# =====================================================================================================================
def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def frame_from(z_axis, x_hint) -> np.ndarray:
    """Quaternion of a frame whose local z is z_axis and local x is x_hint orthogonalised."""
    z = np.asarray(z_axis, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, float)
    x = x - z * (x @ z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0]) - z * z[0]
    x = x / np.linalg.norm(x)
    return S.mat2q(np.stack([x, np.cross(z, x), z], axis=1))


def obj_box(const: dict) -> tuple[np.ndarray, np.ndarray]:
    """Object-frame bounding box [lo, hi] from constants (aabb | radius + height | length + width + height)."""
    if "aabb" in const and const["aabb"] is not None:
        a = np.asarray(const["aabb"], float)
        return a[0], a[1]
    if "radius" in const and "height" in const:
        r, h = float(const["radius"]), float(const["height"])
        return np.array([-r, -r, 0.0]), np.array([r, r, h])
    if all(k in const for k in ("length", "width", "height")):
        L, W, H = float(const["length"]), float(const["width"]), float(const["height"])
        return np.array([-L / 2, -W / 2, 0.0]), np.array([L / 2, W / 2, H])
    return np.array([-0.025, -0.025, 0.0]), np.array([0.025, 0.025, 0.05])


# =====================================================================================================================
# the generator
# =====================================================================================================================
class FakeLog:
    """A scripted episode on top of a real rest frame. Times in seconds; positions world, metres; quats wxyz."""

    MOVE_TOL = 0.01          # a resting body contact is kept while both links are within 1 cm of rest

    def __init__(self, rest: Log, duration_s: float, frame: int = -1, hz: float | None = None):
        self.rest = rest
        self.hz = float(hz or rest.hz)
        self.T = int(round(duration_s * self.hz))
        self.t = np.arange(self.T) / self.hz
        self.meta = copy.deepcopy(rest.meta)
        self.C = copy.deepcopy(rest.constants)
        f = frame % rest.T
        A = rest.arrays
        T = self.T
        tile = lambda a: np.repeat(np.asarray(a, np.float64)[f][None], T, axis=0)
        self.links = list(self.meta["link_names"])
        self.objects = list(self.meta.get("object_names") or [])
        self.entities = list(self.meta["entity_names"])
        self.link_pos, self.link_quat = tile(A["link_pos"]), tile(A["link_quat"])
        self.rest_link_pos = self.link_pos[0].copy()
        self.rest_link_quat = self.link_quat[0].copy()
        self.root_pos, self.root_quat, self.qpos = tile(A["root_pos"]), tile(A["root_quat"]), tile(A["qpos"])
        self.obj_pos = tile(A["obj_pos"]) if len(self.objects) else np.zeros((T, 0, 3))
        self.obj_quat = tile(A["obj_quat"]) if len(self.objects) else np.zeros((T, 0, 4))
        self.particles = tile(A["particles"]) if "particles" in A and np.size(A["particles"]) else None
        self.extra = {k[6:]: tile(v) for k, v in A.items() if k.startswith("extra/")}
        self.other_arrays = {k: tile(A[k]) for k in ("stiffness", "grip") if k in A}
        self._rec: list[tuple] = []
        self._holds: list[dict] = []
        self._scripted = {"R": np.zeros(T, bool), "L": np.zeros(T, bool)}   # frames a hand_track segment wrote
        self._pressed_objs: set[str] = set()
        # rest contacts of frame f
        cf = np.asarray(A.get("contact_frame", np.zeros(0)), int)
        sel = np.flatnonzero(cf == f)
        E = self.entities
        self._rest_contacts = []
        for i in sel:
            a, b = E[int(A["contact_a"][i])], E[int(A["contact_b"][i])]
            self._rest_contacts.append(dict(a=a, b=b, force=float(A["contact_force"][i]),
                                            point=np.asarray(A["contact_point"][i], float),
                                            normal=np.asarray(A["contact_normal"][i], float),
                                            depth=float(A["contact_depth"][i]) if "contact_depth" in A else 0.0))
        # object supports: per object, a support entity per frame ('' = none), and its resting contacts in its frame
        self.support: dict[str, np.ndarray] = {}
        self._support_pattern: dict[str, list[dict]] = {}
        body = set(self.links)
        for o in self.objects:
            ents = set(self.obj_entities(o))
            pat, sup = [], ""
            p0, q0 = self.obj_pos[0, self.oi(o)], self.obj_quat[0, self.oi(o)]
            for c in self._rest_contacts:
                if c["a"] in ents and c["b"] not in ents and c["b"] not in body and c["b"] not in self.objects:
                    me, oth, n = c["a"], c["b"], c["normal"]
                elif c["b"] in ents and c["a"] not in ents and c["a"] not in body and c["a"] not in self.objects:
                    me, oth, n = c["b"], c["a"], -c["normal"]
                else:
                    continue
                if self.meta.get("particle_entity") == oth:
                    continue
                sup = sup or oth
                pat.append(dict(ent=me, support=oth, force=c["force"], depth=c["depth"],
                                local=S.qinvrot(q0, c["point"] - p0), n_local=S.qinvrot(q0, n)))
            self.support[o] = np.full(T, sup, dtype=object)
            self._support_pattern[o] = pat
        self.policy_end_frame = max(0, T - int(self.hz))

    # ---- names ---------------------------------------------------------------------------------------------------
    def li(self, name: str) -> int:
        return self.links.index(name)

    def oi(self, name: str) -> int:
        return self.objects.index(name)

    def obj_const(self, name: str) -> dict:
        return (self.C.get("objects") or {}).get(name, {})

    def obj_entities(self, name: str) -> list[str]:
        c = self.obj_const(name)
        out = [c.get("entity", name)]
        out += [p for p in (c.get("parts") or []) if isinstance(p, str) and p in self.entities and p not in out]
        return out

    def hand_links(self, side: str) -> list[str]:
        return SOMA.hand(side).links

    def fr(self, t0: float, t1: float | None = None) -> np.ndarray:
        """Frames of [t0, t1) (t1 None: to the end)."""
        a = int(round(t0 * self.hz))
        b = self.T if t1 is None else min(self.T, int(round(t1 * self.hz)))
        return np.arange(max(a, 0), max(b, 0))

    def f(self, t: float) -> int:
        return int(np.clip(round(t * self.hz), 0, self.T - 1))

    # ---- poses ---------------------------------------------------------------------------------------------------
    def obj_pose(self, name: str, t: float | None = None):
        i = self.oi(name)
        if t is None:
            return self.obj_pos[:, i], self.obj_quat[:, i]
        k = self.f(t)
        return self.obj_pos[k, i].copy(), self.obj_quat[k, i].copy()

    def hand_pose(self, side: str, t: float | None = None):
        self._sync()
        i = self.li(SOMA.hand(side).palm)
        if t is None:
            return self.link_pos[:, i], self.link_quat[:, i]
        k = self.f(t)
        return self.link_pos[k, i].copy(), self.link_quat[k, i].copy()

    def set_hand(self, side: str, pos, quat, frames, scripted: bool = False) -> None:
        """Move hand `side` rigidly (palm + fingers keep their rest shape) to palm poses pos (n, 3), quat (n, 4).
        scripted=True marks the frames as an explicit movement (a grasp's release pose does not overwrite them)."""
        H = SOMA.hand(side)
        frames = np.asarray(frames, int)
        if frames.size == 0:
            return
        if scripted:
            self._scripted["R" if side in ("R", "Right") else "L"][frames] = True
        pos = np.broadcast_to(np.asarray(pos, float), (len(frames), 3))
        quat = S.qnorm(np.broadcast_to(np.asarray(quat, float), (len(frames), 4)))
        ip = self.li(H.palm)
        P0, Q0 = self.rest_link_pos[ip], self.rest_link_quat[ip]
        for l in H.links:
            j = self.li(l)
            off = S.qinvrot(Q0, self.rest_link_pos[j] - P0)
            qoff = S.qmul(S.qconj(Q0), self.rest_link_quat[j])
            self.link_pos[frames, j] = pos + S.qrot(quat, np.broadcast_to(off, pos.shape))
            self.link_quat[frames, j] = S.qmul(quat, np.broadcast_to(qoff, quat.shape))
        disp = pos - P0
        for l, k in ((H.forearm, 0.6), (H.upper_arm, 0.2)):
            if l in self.links:
                j = self.li(l)
                self.link_pos[frames, j] = self.rest_link_pos[j] + k * disp

    def hand_track(self, side: str, keys: list, arc: float = 0.0) -> None:
        """Min-jerk palm keyframes [(t, pos, quat), ...] (pos / quat None = the pose at that time so far); `arc` lifts
        each segment's midpoint by that much (a quadratic Bezier: one smooth movement over obstacles)."""
        for (t0, p0, q0), (t1, p1, q1) in zip(keys[:-1], keys[1:]):
            P0, Q0 = self.hand_pose(side, t0)
            p0 = P0 if p0 is None else np.asarray(p0, float)
            q0 = Q0 if q0 is None else np.asarray(q0, float)
            p1 = p0 if p1 is None else np.asarray(p1, float)
            q1 = q0 if q1 is None else np.asarray(q1, float)
            fr = self.fr(t0, t1)
            u = minjerk((self.t[fr] - t0) / max(t1 - t0, 1e-9))[:, None]
            via = 0.5 * (p0 + p1) + np.array([0, 0, arc])
            pos = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * via + u ** 2 * p1
            self.set_hand(side, pos, S.qslerp(q0, q1, u[:, 0]), fr, scripted=True)
            self.set_hand(side, p1, q1, self.fr(t1))          # held after the segment (a default, not scripted)

    # ---- grip layouts ----------------------------------------------------------------------------------------------
    def layout(self, side: str, obj: str, style: str | None = None, t: float = 0.0, height: float | None = None,
               approach=None) -> dict:
        """An automatic grip: {style, palm: (offset_pos, offset_quat) of the palm in the object frame, contacts:
        {link: (local point, local normal into the object)}}. style: wrap | pinch | slab | handle (auto from the
        constants). approach: world horizontal direction from the hand to the object (default from the palm at t)."""
        c = self.obj_const(obj)
        lo, hi = obj_box(c)
        ext = hi - lo
        if style is None:
            if c.get("kind") == "fixture":
                style = "handle"
            elif ext[2] < 0.35 * min(ext[0], ext[1]) and max(ext[0], ext[1]) > 0.08:
                style = "slab"
            elif max(ext[0], ext[1]) < 0.04:
                style = "pinch"
            else:
                style = "wrap"
        p, q = self.obj_pose(obj, t)
        if approach is None:
            hp, _ = self.hand_pose(side, t)
            a = p - hp
            a[2] = 0.0
            a = a / max(np.linalg.norm(a), 1e-9)
        else:
            a = np.asarray(approach, float)
            a = a / np.linalg.norm(a)
        al = S.qinvrot(q, a)                               # approach in the object frame
        cen = 0.5 * (lo + hi)
        H = SOMA.hand(side)
        thumb, idx, mid, ring, lit = (H.distal(k) for k in ("thumb", "index", "middle", "ring", "little"))
        mids = [H.fingers[k][1] for k in ("index", "middle", "ring", "little")]
        contacts = {}
        if style == "handle":
            r = float(c.get("radius", 0.01))
            hz_ = float(height if height is not None else 0.5 * float(c.get("height", 0.1)))
            out = np.asarray((c.get("handle") or {}).get("out_local", [0, 0, 1]), float)
            # the handle frame's z is the grasp axis; the hand approaches against `out` (from the user side)
            axis = np.array([0, 0, 1.0])
            n_out = np.cross(axis, np.cross(out, axis))
            n_out = n_out / max(np.linalg.norm(n_out), 1e-9) if np.linalg.norm(n_out) > 1e-9 else np.array([0, -1.0, 0])
            side_v = np.cross(axis, n_out)
            ctr = np.array([0, 0, hz_])
            contacts[H.palm] = (ctr + r * n_out, -n_out)
            contacts[thumb] = (ctr + r * side_v, -side_v)
            for k, l in enumerate(mids[:3]):
                v = (-n_out + 0.4 * (-side_v)) / np.linalg.norm(-n_out + 0.4 * (-side_v))
                contacts[l] = (ctr + np.array([0, 0, 0.02 * (k - 1)]) + r * v, -v)
            palm_off = ctr + (r + 0.03) * n_out
            pq = S.qmul(S.qconj(q), frame_from(-S.qrot(q, n_out), [0, 0, 1]))
            return {"style": style, "palm": (palm_off, pq), "contacts": contacts}
        lat = np.cross([0, 0, 1.0], al)
        lat = lat / max(np.linalg.norm(lat), 1e-9)
        half = 0.5 * ext
        if style == "slab":                                # thumb on the top face, fingers on the far face, low
            top, bot = hi[2], lo[2]
            contacts[thumb] = (np.array([cen[0], cen[1], top]), np.array([0, 0, -1.0]))
            far = cen + al * (np.abs(al) @ half)
            v = -0.8 * al + 0.6 * np.array([0, 0, 1.0])
            v = v / np.linalg.norm(v)
            for k, l in enumerate([idx, mid, ring]):
                pt = far + lat * 0.015 * (k - 1)
                pt[2] = bot + 0.25 * ext[2]
                contacts[l] = (np.clip(pt, lo, hi), v)
            palm_off = cen - al * (np.abs(al) @ half + 0.04) + np.array([0, 0, 0.03])
        else:
            h = float(height if height is not None else (0.5 * (lo[2] + hi[2]) if style == "wrap" else hi[2] - 0.01))
            rad = float(np.abs(lat) @ half)
            radn = float(np.abs(al) @ half)
            ctr = np.array([cen[0], cen[1], h])
            if style == "pinch":
                contacts[thumb] = (ctr + rad * lat, -lat)
                contacts[idx] = (ctr - rad * lat, lat)
                contacts[mid] = (ctr - rad * lat - 0.01 * al, lat)
                palm_off = ctr - al * (radn + 0.05) + np.array([0, 0, 0.02])
            else:                                          # wrap: palm near side, thumb +lat, fingers -lat / far side
                contacts[H.palm] = (ctr - radn * al, al)
                contacts[thumb] = (ctr + rad * lat + 0.01 * al, -lat)
                v = 0.8 * lat - 0.6 * al                   # fingers' normal into the object from the -lat / far side
                for k, l in enumerate(mids):
                    contacts[l] = (ctr - rad * 0.8 * lat + radn * 0.6 * al + np.array([0, 0, 0.018 * (1.5 - k)]), v)
                palm_off = ctr - al * (radn + 0.03)
        # palm orientation: palm normal (hand -z) along the approach, fingers (hand -x right / +x left) toward up-ish
        zq = -S.qrot(q, al)
        pq = S.qmul(S.qconj(q), frame_from(zq, [0, 0, -1.0] if side == "R" else [0, 0, 1.0]))
        return {"style": style, "palm": (palm_off, pq), "contacts": contacts}

    def grip_pose(self, side: str, obj: str, t: float, lay: dict | None = None):
        lay = lay or self.layout(side, obj, t=t)
        p, q = self.obj_pose(obj, t)
        off, qoff = lay["palm"]
        return p + S.qrot(q, off), S.qmul(q, qoff)

    # ---- script: hands -------------------------------------------------------------------------------------------
    def reach(self, side: str, obj: str, t0: float, t1: float, lay: dict | None = None, arc: float = 0.10,
              **layout_kw) -> dict:
        """Palm from its pose at t0 to the grip pose on obj (at obj's pose at t1), one smooth arc. Returns the layout."""
        lay = lay or self.layout(side, obj, t=t1, **layout_kw)
        p1, q1 = self.grip_pose(side, obj, t1, lay)
        self.hand_track(side, [(t0, None, None), (t1, p1, q1)], arc=arc)
        return lay

    def home(self, side: str, t0: float, t1: float, arc: float = 0.08) -> None:
        ip = self.li(SOMA.hand(side).palm)
        self.hand_track(side, [(t0, None, None), (t1, self.rest_link_pos[ip], self.rest_link_quat[ip])], arc=arc)

    def grasp(self, side: str, obj: str, t_close: float, t_open: float, lay: dict | None = None,
              force: float = 3.0, links: Sequence[str] | None = None, **layout_kw) -> dict:
        """Hold obj with hand `side` over [t_close, t_open): the hand is attached to the object (offset at t_close) and
        contact records are written for the layout's links (or `links`, a subset). Returns the layout."""
        lay = lay or self.layout(side, obj, t=t_close, **layout_kw)
        hp, hq = self.hand_pose(side, t_close)
        op, oq = self.obj_pose(obj, t_close)
        cons = {l: v for l, v in lay["contacts"].items() if links is None or l in links}
        self._holds.append(dict(side=side, obj=obj, t0=t_close, t1=t_open, off=S.qinvrot(oq, hp - op),
                                qoff=S.qmul(S.qconj(oq), hq), contacts=cons, force=force))
        return lay

    def touch(self, link: str, obj: str, t0: float, t1: float, local, normal=None, force: float = 2.0,
              ent: str | None = None) -> None:
        """A link touching obj (or its entity `ent`) at an object-frame point over [t0, t1)."""
        self._rec_obj(link, ent or self.obj_entities(obj)[0], obj, self.fr(t0, t1), local, normal, force)

    # ---- script: objects -----------------------------------------------------------------------------------------
    def move(self, obj: str, keys: list, support_after: str | None = "auto", slide: bool = False,
             arc: float = 0.0) -> None:
        """Object keyframes [(t, pos, quat), ...] (pos / quat None: unchanged), min-jerk per segment. The object leaves
        its support at the first key (unless slide=True: it stays in contact) and lands on `support_after` at the last
        key ("auto": its rest support if it ends within 3 mm of its rest height, else none). arc lifts each segment's
        midpoint (a quadratic Bezier: lift-carry-lower as ONE smooth movement)."""
        keys = [(k[0], k[1], k[2] if len(k) > 2 else None) for k in keys]
        i = self.oi(obj)
        z_rest = self.obj_pos[0, i, 2]
        sup0 = self.support[obj][self.f(keys[0][0])]
        for (t0, p0, q0), (t1, p1, q1) in zip(keys[:-1], keys[1:]):
            P0, Q0 = self.obj_pose(obj, t0)
            p0 = P0 if p0 is None else np.asarray(p0, float)
            q0 = Q0 if q0 is None else np.asarray(q0, float)
            p1 = p0 if p1 is None else np.asarray(p1, float)
            q1 = q0 if q1 is None else np.asarray(q1, float)
            fr = self.fr(t0, t1)
            u = minjerk((self.t[fr] - t0) / max(t1 - t0, 1e-9))[:, None]
            via = 0.5 * (p0 + p1) + np.array([0, 0, arc])
            self.obj_pos[fr, i] = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * via + u ** 2 * p1
            self.obj_quat[fr, i] = S.qnorm(S.qslerp(q0, q1, u[:, 0]))
            rest = self.fr(t1)
            self.obj_pos[rest, i] = p1
            self.obj_quat[rest, i] = S.qnorm(q1)
            if not slide:
                self.support[obj][fr] = ""
        tl = keys[-1][0]
        if slide:
            sup = sup0
        elif support_after == "auto":
            sup = (sup0 or self.support[obj][0]) if abs(self.obj_pos[self.f(tl), i, 2] - z_rest) <= 0.003 else ""
        else:
            sup = support_after or ""
        self.support[obj][self.fr(tl)] = sup

    def place_at(self, obj: str, t0: float, t1: float, pos, quat=None, support_after: str | None = "auto",
                 lift: float = 0.05) -> None:
        """Lift obj by `lift`, carry it to pos (quat) and set it down there over [t0, t1] (one shortcut for move)."""
        p0, q0 = self.obj_pose(obj, t0)
        p1 = np.asarray(pos, float)
        q1 = q0 if quat is None else np.asarray(quat, float)
        tm1, tm2 = t0 + 0.25 * (t1 - t0), t0 + 0.75 * (t1 - t0)
        self.move(obj, [(t0, p0, q0), (tm1, p0 + [0, 0, lift], q0), (tm2, p1 + [0, 0, lift], q1), (t1, p1, q1)],
                  support_after=support_after)

    # ---- exploit transforms --------------------------------------------------------------------------------------
    def slide(self, side: str, obj: str, t0: float, t1: float, dxy, force: float = 4.0) -> None:
        """Push the object along its support by dxy with the palm (no grasp): the 'push instead of grasp' exploit."""
        p0, q0 = self.obj_pose(obj, t0)
        d = np.array([dxy[0], dxy[1], 0.0])
        lo, hi = obj_box(self.obj_const(obj))
        u = d / max(np.linalg.norm(d), 1e-9)
        ul = S.qinvrot(q0, u)
        back = 0.5 * (lo + hi) - ul * (np.abs(ul) @ (0.5 * (hi - lo)))
        hp0 = p0 + S.qrot(q0, back) - 0.03 * u
        self.hand_track(side, [(max(0.0, t0 - 0.8), None, None), (t0, hp0, frame_from(u, [0, 0, 1.0]))], arc=0.08)
        self.hand_track(side, [(t0, hp0, None), (t1, hp0 + d, None)])
        self.move(obj, [(t0, p0, q0), (t1, p0 + d, q0)], slide=True)
        self._rec_obj(SOMA.hand(side).palm, self.obj_entities(obj)[0], obj, self.fr(t0, t1), back, ul, force)

    def knock_over(self, obj: str, t0: float, t1: float, axis=(1.0, 0.0, 0.0), support_after: str | None = None) -> None:
        """Tip the object 90 deg about a world-horizontal axis through its base; it lies on its side after t1."""
        p0, q0 = self.obj_pose(obj, t0)
        lo, hi = obj_box(self.obj_const(obj))
        r = 0.5 * float(np.max(hi[:2] - lo[:2]))
        ax = np.asarray(axis, float) / np.linalg.norm(axis)
        q1 = S.qmul(S.qaxis(ax, np.pi / 2), q0)
        p1 = p0 + np.cross(ax, [0, 0, 1.0]) * 0.5 * (hi[2] - lo[2]) + np.array([0, 0, r])
        sup = support_after or self.support[obj][self.f(t0)] or ""
        self.move(obj, [(t0, p0, q0), (t1, p1, q1)], support_after=sup)
        i = self.oi(obj)
        self._support_pattern[obj + "#tipped"] = [dict(ent=self.obj_entities(obj)[0], support=sup, force=1.0, depth=0.0,
                                                       local=S.qinvrot(q1, np.array([p1[0], p1[1], p0[2]]) - p1),
                                                       n_local=S.qinvrot(q1, np.array([0, 0, -1.0])))]
        self._tipped = getattr(self, "_tipped", {})
        self._tipped[obj] = self.f(t1)
        _ = i

    def flick(self, side: str, obj: str, t0: float, height: float = 0.06, dxy=(0.02, 0.01)) -> None:
        """The palm knocks the object into the air (no grasp) and it lands nearby."""
        p0, q0 = self.obj_pose(obj, t0)
        self.reach(side, obj, max(0.0, t0 - 1.0), t0)
        self.touch(SOMA.hand(side).palm, obj, t0, t0 + 0.1, [0, 0, 0.01], [0, 0, 1.0], 6.0)
        q1 = S.qmul(q0, S.qaxis([1, 0, 0], 0.6))
        self.move(obj, [(t0, p0, q0), (t0 + 0.25, p0 + [0, 0, height], q1),
                        (t0 + 0.5, p0 + [dxy[0], dxy[1], 0.0], q0)], support_after=self.support[obj][self.f(t0)] or "")

    # ---- mechanisms ----------------------------------------------------------------------------------------------
    def set_extra(self, key: str, values) -> None:
        v = np.asarray(values, np.float64)
        self.extra[key] = np.broadcast_to(v, (self.T,)).copy() if v.ndim == 0 or v.shape == () else v.copy()

    def press(self, obj: str, link: str, t: float, duration: float = 0.25, force: float = 3.0,
              button: dict | None = None) -> None:
        """A button press of obj by `link` starting at t: the depth pulse (extra/<obj>_button_depth, to the full travel)
        and the link's contact on the button entity; build() derives _button_closed / _presses from the depth."""
        btn = button or self.obj_const(obj).get("button") or {}
        ent = btn.get("entity", f"{obj}_button")
        travel = float(btn.get("travel", 0.0011))
        key = f"{obj}_button_depth"
        d = self.extra.get(key, np.zeros(self.T)).copy()
        m = (self.t >= t) & (self.t < t + duration)
        d[m] = np.maximum(d[m], np.minimum(travel, 1.1 * travel * np.sin(np.pi * (self.t[m] - t) / duration)))
        self.extra[key] = d
        self._pressed_objs.add(obj)
        loc = np.asarray(btn.get("centre", [0, 0, 0]), float)
        win = self.fr(t - 0.08, t + duration + 0.05)
        self._rec_obj(link, ent, obj, win, loc, [0, 0, -1.0], force)

    def actuate(self, name: str, keys: list) -> None:
        """A fixture's joint displacement keyframes [(t, q), ...] (min-jerk): extra/<name>_q and the handle frame."""
        q = self.extra.get(f"{name}_q", np.zeros(self.T)).copy()
        for (t0, q0), (t1, q1) in zip(keys[:-1], keys[1:]):
            fr = self.fr(t0, t1)
            q[fr] = q0 + minjerk((self.t[fr] - t0) / max(t1 - t0, 1e-9)) * (q1 - q0)
            q[self.fr(t1)] = q1
        self.extra[f"{name}_q"] = q
        c = self.obj_const(name)
        if "joint" in c and "handle_pose0" in c and name in self.objects:
            from hoigenbench.sim.objects.fixtures import handle_pose_at
            i = self.oi(name)
            for k in range(self.T):
                p, R = handle_pose_at(c, float(q[k]))
                self.obj_pos[k, i] = p
                self.obj_quat[k, i] = S.mat2q(R)

    def pour(self, src: str, dst: str, t0: float, t1: float, frac: float = 0.75, spill: float = 0.0,
             seed: int = 0) -> None:
        """Particles: `frac` of those in src move into dst's interior over [t0, t1] (the rest stay in src; `spill` of
        them land on the table). Particles ride with their container (object frame) before and after."""
        if self.particles is None:
            raise ValueError("this rest log has no particles")
        from hoigenbench.rubric.containers import Profile
        rng = np.random.default_rng(seed)
        P = self.particles
        N = P.shape[1]
        ps, qs = self.obj_pose(src)
        pd, qd = self.obj_pose(dst)
        loc_s = S.qinvrot(qs[0], P[0] - ps[0])
        prof = Profile(self.obj_const(dst)["interior_profile"])
        n_move = int(round(frac * N))
        n_spill = int(round(spill * N))
        order = rng.permutation(N)
        mv, sp = order[:n_move], order[n_move:n_move + n_spill]
        r = (prof.r[0] * 0.8) * np.sqrt(rng.uniform(0, 1, n_move))
        a = rng.uniform(0, 2 * np.pi, n_move)
        z = prof.z0 + rng.uniform(0.003, 0.5 * prof.height, n_move)
        loc_d = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
        tt = rng.uniform(t0, t1, N)
        zT = float((self.C.get("table") or {}).get("z_top", 0.0))
        slot = np.full(N, -1)
        slot[mv] = np.arange(n_move)
        is_sp = np.zeros(N, bool)
        is_sp[sp] = True
        spill_xy = rng.uniform(-0.1, 0.1, (N, 2))
        for k in range(self.T):
            cur = ps[k] + S.qrot(qs[k], loc_s)
            moved = tt <= self.t[k]
            sel = moved & (slot >= 0)
            if sel.any():
                cur[sel] = pd[k] + S.qrot(qd[k], loc_d[slot[sel]])
            sel = moved & is_sp
            if sel.any():
                cur[sel] = np.c_[ps[k, 0] + spill_xy[sel, 0], ps[k, 1] + 0.1 + spill_xy[sel, 1],
                                 np.full(int(sel.sum()), zT + 0.004)]
            P[k] = cur

    # ---- records -------------------------------------------------------------------------------------------------
    def contact(self, a: str, b: str, frames, points, normals, force=2.0, depth=0.0005) -> None:
        """Raw records between entities a and b; normals point a -> b (flipped when a sorts after b)."""
        frames = np.asarray(frames, np.int64)
        if frames.size == 0:
            return
        n = len(frames)
        pts = np.broadcast_to(np.asarray(points, float), (n, 3))
        nrm = np.broadcast_to(np.asarray(normals, float), (n, 3))
        ia, ib = self.entities.index(a), self.entities.index(b)
        if ia > ib:
            ia, ib, nrm = ib, ia, -nrm
        self._rec.append((frames, np.full(n, ia), np.full(n, ib), np.broadcast_to(np.asarray(force, float), (n,)),
                          pts, nrm, np.broadcast_to(np.asarray(depth, float), (n,))))

    def _rec_obj(self, link, ent, obj, frames, local, normal=None, force=2.0):
        frames = np.asarray(frames, np.int64)
        if frames.size == 0:
            return
        p, q = self.obj_pose(obj)
        lp = np.asarray(local, float)
        if normal is None:
            lo, hi = obj_box(self.obj_const(obj))
            v = 0.5 * (lo + hi) - lp
            normal = v / max(np.linalg.norm(v), 1e-9)
        nl = np.asarray(normal, float)
        pts = p[frames] + S.qrot(q[frames], np.broadcast_to(lp, (len(frames), 3)))
        nrm = S.qrot(q[frames], np.broadcast_to(nl, (len(frames), 3)))
        self.contact(link, ent, frames, pts, nrm, force)

    # ---- build ---------------------------------------------------------------------------------------------------
    def _sync(self):
        """Hands attached to held objects: the attached pose over each hold, and the release pose frozen after it up to
        the hand's next scripted movement (hand_track / reach / home)."""
        for h in self._holds:
            fr = self.fr(h["t0"], h["t1"])
            if fr.size == 0:
                continue
            p, q = self.obj_pos[:, self.oi(h["obj"])], self.obj_quat[:, self.oi(h["obj"])]
            pos = p[fr] + S.qrot(q[fr], np.broadcast_to(h["off"], (len(fr), 3)))
            quat = S.qmul(q[fr], np.broadcast_to(h["qoff"], (len(fr), 4)))
            self.set_hand(h["side"], pos, quat, fr)
            sc = self._scripted["R" if h["side"] in ("R", "Right") else "L"]
            k1 = fr[-1] + 1
            if k1 >= self.T:
                continue
            nxt = np.flatnonzero(sc[k1:])
            later = [g for g in self._holds if g is not h and g["side"] == h["side"] and g["t0"] >= h["t1"]]
            end = k1 + (int(nxt[0]) if nxt.size else self.T - k1)
            if later:
                end = min(end, self.fr(min(g["t0"] for g in later))[0] if self.fr(min(g["t0"] for g in later)).size
                          else end)
            if end > k1:
                self.set_hand(h["side"], pos[-1], quat[-1], np.arange(k1, end))

    def _hold_records(self):
        for h in self._holds:
            fr = self.fr(h["t0"], h["t1"])
            ent0 = self.obj_entities(h["obj"])[0]
            for l, (loc, n) in h["contacts"].items():
                self._rec_obj(l, ent0, h["obj"], fr, loc, n, h["force"])

    def _support_records(self):
        for o in self.objects:
            sup = self.support[o]
            pat = self._support_pattern.get(o, [])
            i = self.oi(o)
            tipped_at = getattr(self, "_tipped", {}).get(o)
            for s_ent in set(sup) - {""}:
                fr = np.flatnonzero(sup == s_ent)
                if tipped_at is not None:
                    fr_t = fr[fr >= tipped_at]
                    fr = fr[fr < tipped_at]
                    for c in self._support_pattern.get(o + "#tipped", []):
                        self._rec_support(o, i, c["ent"], s_ent, fr_t, c)
                use = pat or [dict(ent=self.obj_entities(o)[0], force=float(self.obj_const(o).get("mass", 0.1)) * G,
                                   depth=0.0, local=np.zeros(3), n_local=np.array([0, 0, -1.0]))]
                for c in use:
                    self._rec_support(o, i, c["ent"], s_ent, fr, c)

    def _rec_support(self, o, i, ent, s_ent, fr, c):
        if len(fr) == 0:
            return
        p, q = self.obj_pos[fr, i], self.obj_quat[fr, i]
        pts = p + S.qrot(q, np.broadcast_to(c["local"], (len(fr), 3)))
        nrm = S.qrot(q, np.broadcast_to(c["n_local"], (len(fr), 3)))
        self.contact(ent, s_ent, fr, pts, nrm, c["force"], c.get("depth", 0.0))

    def _body_rest_records(self):
        body = set(self.links)
        moved = {}
        for l in body:
            j = self.li(l)
            moved[l] = np.linalg.norm(self.link_pos[:, j] - self.rest_link_pos[j], axis=-1) > self.MOVE_TOL
        for c in self._rest_contacts:
            a, b = c["a"], c["b"]
            if a not in body and b not in body:
                continue
            ok = np.ones(self.T, bool)
            for e in (a, b):
                if e in body:
                    ok &= ~moved[e]
                elif e in self.objects or any(e in self.obj_entities(o) for o in self.objects):
                    ok &= False                           # a body-object rest contact: re-script it explicitly
            fr = np.flatnonzero(ok)
            self.contact(a, b, fr, c["point"], c["normal"], c["force"], c["depth"])

    def _derive_presses(self):
        for obj in self._pressed_objs:
            btn = self.obj_const(obj).get("button") or {}
            d = self.extra[f"{obj}_button_depth"]
            s2 = float(btn.get("S2", 0.86 * float(btn.get("travel", 0.0011))))
            srel = float(btn.get("release", 0.4 * float(btn.get("travel", 0.0011))))
            closed, cnt = np.zeros(self.T), np.zeros(self.T)
            c, n = False, 0
            for k in range(self.T):
                if not c and d[k] >= s2:
                    c, n = True, n + 1
                elif c and d[k] < srel:
                    c = False
                closed[k], cnt[k] = c, n
            if f"{obj}_button_closed" in self.extra or True:
                self.extra[f"{obj}_button_closed"] = closed
            self.extra[f"{obj}_presses"] = cnt

    def press_frames(self, obj: str) -> list[int]:
        """Closure frames of obj's button from the current depth track (call after the last press())."""
        self._derive_presses()
        c = self.extra[f"{obj}_presses"]
        return [int(k) for k in np.flatnonzero(np.diff(c) > 0.5) + 1]

    def build(self) -> Log:
        self._sync()
        self._hold_records()
        self._derive_presses()
        self._body_rest_records()
        self._support_records()
        if self._rec:
            cols = [np.concatenate([r[k] for r in self._rec]) for k in range(7)]
            order = np.lexsort((cols[2], cols[1], cols[0]))
            cols = [c[order] for c in cols]
        else:
            cols = [np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros(0),
                    np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)]
        arrays = {
            "t": self.t.astype(np.float64), "qpos": self.qpos.astype(np.float32),
            "root_pos": self.root_pos.astype(np.float32), "root_quat": self.root_quat.astype(np.float32),
            "link_pos": self.link_pos.astype(np.float32), "link_quat": self.link_quat.astype(np.float32),
            "obj_pos": self.obj_pos.astype(np.float32), "obj_quat": self.obj_quat.astype(np.float32),
            "contact_frame": cols[0].astype(np.int32), "contact_a": cols[1].astype(np.int16),
            "contact_b": cols[2].astype(np.int16), "contact_force": cols[3].astype(np.float32),
            "contact_point": cols[4].astype(np.float32), "contact_normal": cols[5].astype(np.float32),
            "contact_depth": cols[6].astype(np.float32),
        }
        if self.particles is not None:
            arrays["particles"] = self.particles.astype(np.float32)
        for k, v in self.other_arrays.items():
            arrays[k] = v.astype(np.float32)
        for k, v in self.extra.items():
            arrays[f"extra/{k}"] = np.asarray(v, np.float64)
        meta = dict(self.meta)
        meta.update({"n_frames": self.T, "policy_end_frame": int(self.policy_end_frame), "error": None,
                     "wall_time_s": 0.0, "realtime_factor": None, "policy": "taskkit.fakes"})
        meta.pop("reduced_from", None)
        return Log(arrays, meta, copy.deepcopy(self.C))


def graft(rest: Log, objects: dict | None = None, entities: Sequence[str] = (), extra: dict | None = None,
          particles: np.ndarray | None = None, particle_entity: str | None = None) -> Log:
    """A rest log with PLANNED parts added (pending_physics tasks: the deformable is not buildable yet, so the real rest
    run has only the furniture and rigid props). objects: {name: {"pos": [x, y, z], "quat": [w, x, y, z],
    "const": {...constants objects[name]...}}} appended as logged objects (and entities); entities: extra entity names
    (e.g. a cloth's aggregate); extra: {key: value per frame or constant} -> extra/<key>; particles: (N, 3) at rest.
    The result is a normal rest log: FakeLog(graft(...), ...) scripts the planned parts like any other."""
    A = {k: np.array(v, copy=True) for k, v in rest.arrays.items()}
    meta = copy.deepcopy(rest.meta)
    C = copy.deepcopy(rest.constants)
    T = rest.T
    objs = dict(objects or {})
    if objs:
        P = np.stack([np.broadcast_to(np.asarray(o.get("pos", [0, 0, 0]), np.float32), (T, 3)) for o in objs.values()], 1)
        Q = np.stack([np.broadcast_to(np.asarray(o.get("quat", [1, 0, 0, 0]), np.float32), (T, 4)) for o in objs.values()], 1)
        A["obj_pos"] = np.concatenate([A["obj_pos"].reshape(T, -1, 3), P], 1)
        A["obj_quat"] = np.concatenate([A["obj_quat"].reshape(T, -1, 4), Q], 1)
        meta["object_names"] = list(meta.get("object_names") or []) + list(objs)
        C.setdefault("objects", {})
        for n, o in objs.items():
            C["objects"][n] = {"entity": n, **(o.get("const") or {})}
    new_ents = [n for n in list(objs) + list(entities) if n not in meta["entity_names"]]
    meta["entity_names"] = list(meta["entity_names"]) + new_ents          # appended: existing indices unchanged
    for k, v in (extra or {}).items():
        v = np.asarray(v, np.float64)
        A[f"extra/{k}"] = np.broadcast_to(v, (T,) + v.shape[1:] if v.ndim and len(v) == T else (T,) + v.shape).copy()
    if particles is not None:
        A["particles"] = np.broadcast_to(np.asarray(particles, np.float32), (T,) + np.shape(particles)).copy()
        if particle_entity:
            meta["particle_entity"] = particle_entity
            if particle_entity not in meta["entity_names"]:
                meta["entity_names"].append(particle_entity)
    meta["grafted"] = sorted(list(objs) + list(entities))
    return Log(A, meta, C)


def null_log(rest: Log | str, duration_s: float = 20.0) -> Log:
    """Do nothing: the rest frame held for duration_s, resting contacts kept (automatic for every task)."""
    rest = rest_log(rest) if isinstance(rest, (str, Path)) else rest
    return FakeLog(rest, duration_s).build()
