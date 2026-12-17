"""Synthetic logs for the open_lever_door rubric: null_log(), success_log(**kw), EXPLOITS.

The door's and lever's poses follow room_door.py's constants (built from the task's own builder, no compile): the leaf
turns about its hinge axis, the lever grip about the spindle (which rides on the leaf). success_log() scripts the text:
reach, press the lever down (40 deg), push the door off its latch, let go of the lever (it springs back), the door
swings on to ~92 deg and stops, the arm hangs again. Keyword arguments make the targeted failures and fakes."""
# ---- standing fake-log block: identical in every standing-task fakes.py that carries it.
# A synthetic STANDING body (SOMA link names; rest pose measured on the SMPL-X
# neutral standing pose, heels' midpoint at feet_xy), min-jerk hand tracks, objects with
# scripted poses, injected contact records, logged extras (stance_* + mechanism states). No simulator.
import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S

HZ = 60
I4 = np.array([1.0, 0.0, 0.0, 0.0])
_SOMA = [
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
LINKS = [n for n, _ in _SOMA]
PARENTS = [-1 if p is None else LINKS.index(p) for _, p in _SOMA]
# standing rest pose relative to the heels' midpoint (x right, y forward), measured on the model (probe, 2026-11-14)
STAND = {
    "Hips": (0, 0.115, 0.950), "Spine1": (0, 0.115, 1.03), "Spine2": (0, 0.115, 1.12), "Chest": (0, 0.114, 1.243),
    "Neck1": (0, 0.112, 1.42), "Neck2": (0, 0.111, 1.47), "Head": (0, 0.111, 1.569),
    "RightShoulder": (0.05, 0.10, 1.38), "RightArm": (0.158, 0.093, 1.385),
    "LeftShoulder": (-0.05, 0.10, 1.38), "LeftArm": (-0.158, 0.093, 1.385),
    "RightLeg": (0.061, 0.090, 0.851), "RightShin": (0.065, 0.069, 0.478), "RightFoot": (0.068, 0.039, 0.070),
    "RightToeBase": (0.127, 0.153, 0.017),
    "LeftLeg": (-0.061, 0.090, 0.851), "LeftShin": (-0.065, 0.069, 0.478), "LeftFoot": (-0.068, 0.039, 0.070),
    "LeftToeBase": (-0.127, 0.153, 0.017),
}
HAND_REST = {"R": (0.232, 0.135, 0.874), "L": (-0.232, 0.135, 0.874)}
_R_OFF = {   # finger link offsets from the wrist in the RIGHT hand's frame (tests/fixtures/synth.py); left mirrored
    "Thumb1": (-0.0190, -0.0301, -0.0123), "Thumb2": (-0.0547, -0.0447, -0.0285), "Thumb3": (-0.0820, -0.0447, -0.0285),
    "Index2": (-0.0910, -0.0243, -0.0049), "Index3": (-0.1241, -0.0243, -0.0049), "Index4": (-0.1458, -0.0243, -0.0049),
    "Middle2": (-0.0887, -0.0001, -0.0008), "Middle3": (-0.1285, -0.0001, -0.0008), "Middle4": (-0.1578, -0.0001, -0.0008),
    "Ring2": (-0.0825, 0.0170, -0.0049), "Ring3": (-0.1213, 0.0170, -0.0049), "Ring4": (-0.1485, 0.0170, -0.0049),
    "Pinky2": (-0.0710, 0.0326, -0.0131), "Pinky3": (-0.0998, 0.0326, -0.0131), "Pinky4": (-0.1163, 0.0326, -0.0131),
}


def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def frame_q(x, y):
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = np.asarray(y, float)
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    return S.mat2q(np.stack([x, y, np.cross(x, y)], axis=1))


# hanging hands: the hand's -x (toward the fingers) points down, the palm toward the thigh
HAND_REST_Q = {"R": frame_q([0, 0, 1.0], [0, -1.0, 0]), "L": frame_q([0, 0, -1.0], [0, 1.0, 0])}


def track(t, keys):
    """Keyframes [(time, pos, quat)] -> (pos (T,3), quat (T,4)); one min-jerk move per segment."""
    T = len(t)
    pos = np.zeros((T, 3))
    quat = np.zeros((T, 4))
    pos[:] = keys[0][1]
    quat[:] = keys[0][2]
    for k in range(len(keys) - 1):
        t0, p0, q0 = keys[k][:3]
        t1, p1, q1 = keys[k + 1][:3]
        m = (t >= t0) & (t < t1)
        u = minjerk((t[m] - t0) / max(t1 - t0, 1e-9))[:, None]
        pos[m] = np.asarray(p0, float) + u * (np.asarray(p1, float) - np.asarray(p0, float))
        quat[m] = S.qslerp(np.asarray(q0, float), np.asarray(q1, float), u[:, 0])
    m = t >= keys[-1][0]
    pos[m] = keys[-1][1]
    quat[m] = keys[-1][2]
    return pos, quat


def scalar_track(t, keys):
    """[(time, value)] -> (T,) min-jerk between keys."""
    out = np.full(len(t), float(keys[0][1]))
    for k in range(len(keys) - 1):
        t0, v0 = keys[k]
        t1, v1 = keys[k + 1]
        m = (t >= t0) & (t < t1)
        out[m] = v0 + minjerk((t[m] - t0) / max(t1 - t0, 1e-9)) * (v1 - v0)
    out[t >= keys[-1][0]] = keys[-1][1]
    return out


class StandSynth:
    """A standing body at feet_xy, objects (names), entities (links + objects' entities + scene entities)."""

    def __init__(self, duration_s, constants, objects, entities, feet_xy=(0.0, -0.35), hz=HZ):
        self.hz, self.T = hz, int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.C = constants
        self.objects = list(objects)
        self.entities = LINKS + [e for e in entities if e not in LINKS]
        self.fx = np.array([feet_xy[0], feet_xy[1], 0.0])
        L = len(LINKS)
        self.link_pos = np.zeros((self.T, L, 3))
        self.link_quat = np.tile(I4, (self.T, L, 1))
        self.obj_pos = np.zeros((self.T, len(self.objects), 3))
        self.obj_quat = np.tile(I4, (self.T, len(self.objects), 1))
        self._rec = []
        self.extra = {"stance_margin": np.full(self.T, 0.050), "stance_lost": np.zeros(self.T),
                      "stance_loads": np.full((self.T, 2), 368.8)}
        self.error = None
        for n, p in STAND.items():
            self.link_pos[:, LINKS.index(n)] = self.fx + p
        for side in "LR":
            self.set_hand(side, np.tile(self.rest_hand(side), (self.T, 1)), np.tile(HAND_REST_Q[side], (self.T, 1)))
        allf = np.arange(self.T)
        for s in ("Left", "Right"):
            for l, z, frc in ((f"{s}Foot", 0.0, 260.0), (f"{s}ToeBase", 0.0, 110.0)):
                p = self.link_pos[:, LINKS.index(l)].copy()
                p[:, 2] = 0.0
                self.contact(l, "floor", allf, p, [0, 0, -1.0], frc)

    def rest_hand(self, side):
        return self.fx + np.asarray(HAND_REST[side], float)

    def li(self, n):
        return LINKS.index(n)

    def set_hand(self, side, pos, quat, frames=slice(None)):
        s = "Right" if side == "R" else "Left"
        sx = 1.0 if side == "R" else -1.0
        pos, quat = np.asarray(pos, float), S.qnorm(np.asarray(quat, float))
        self.link_pos[frames, self.li(f"{s}Hand")] = pos
        self.link_quat[frames, self.li(f"{s}Hand")] = quat
        for k, v in _R_OFF.items():
            off = np.array([sx * v[0], v[1], v[2]])
            self.link_pos[frames, self.li(f"{s}Hand{k}")] = pos + S.qrot(quat, np.broadcast_to(off, pos.shape))
            self.link_quat[frames, self.li(f"{s}Hand{k}")] = quat
        d = np.array([-1.0, 0, 0]) if side == "R" else np.array([1.0, 0, 0])
        self.link_pos[frames, self.li(f"{s}ForeArm")] = pos - 0.25 * S.qrot(quat, np.broadcast_to(d, pos.shape))
        self.link_quat[frames, self.li(f"{s}ForeArm")] = quat

    def hand(self, side):
        i = self.li("RightHand" if side == "R" else "LeftHand")
        return self.link_pos[:, i], self.link_quat[:, i]

    def set_obj(self, name, pos, quat, frames=slice(None)):
        i = self.objects.index(name)
        self.obj_pos[frames, i] = pos
        self.obj_quat[frames, i] = S.qnorm(np.asarray(quat, float))

    def obj(self, name):
        i = self.objects.index(name)
        return self.obj_pos[:, i], self.obj_quat[:, i]

    def fr(self, t0, t1):
        return np.arange(int(round(t0 * self.hz)), min(self.T, int(round(t1 * self.hz))))

    def contact(self, a, b, frames, points, normals, force=5.0, depth=0.0005):
        frames = np.asarray(frames, dtype=np.int64)
        frames = frames[(frames >= 0) & (frames < self.T)]
        if frames.size == 0:
            return
        n = len(frames)
        points = np.asarray(points, float)
        points = points[frames] if points.ndim == 2 and len(points) == self.T else np.broadcast_to(points, (n, 3))
        normals = np.broadcast_to(np.asarray(normals, float), (n, 3))
        ia, ib = self.entities.index(a), self.entities.index(b)
        if ia > ib:
            ia, ib, normals = ib, ia, -normals
        f = np.asarray(force, float)
        f = f[frames] if f.ndim == 1 and len(f) == self.T else np.broadcast_to(f, (n,))
        self._rec.append((frames, np.full(n, ia), np.full(n, ib), f.astype(float), np.asarray(points, float),
                          normals, np.broadcast_to(depth, (n,)).astype(float)))

    def hand_contact(self, side, ent, frames, force=5.0, links=None):
        """The palm and 2 long fingers + thumb tip of a hand touching an entity at the hand's own position."""
        s = "Right" if side == "R" else "Left"
        links = links or [f"{s}Hand", f"{s}HandIndex3", f"{s}HandMiddle3", f"{s}HandThumb3"]
        for l in links:
            self.contact(l, ent, frames, self.link_pos[:, self.li(l)], [0, 1.0, 0], force / len(links))

    def lose_stance(self, t):
        f = int(round(t * self.hz))
        self.extra["stance_lost"][f:] = 1.0
        self.extra["stance_margin"][f:] = -0.02
        self.T_cut = f + 1

    def build(self) -> Log:
        T = getattr(self, "T_cut", self.T)
        if self._rec:
            cols = [np.concatenate([r[k] for r in self._rec]) for k in range(7)]
            keep = cols[0] < T
            cols = [c[keep] for c in cols]
            order = np.lexsort((cols[2], cols[1], cols[0]))
            cols = [c[order] for c in cols]
        else:
            cols = [np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros(0),
                    np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)]
        J = 3 * (len(LINKS) - 1)
        root = self.link_pos[:T, 0]
        arrays = {
            "t": self.t[:T].astype(np.float64), "qpos": np.zeros((T, J), np.float32),
            "root_pos": root.astype(np.float32), "root_quat": np.tile(I4, (T, 1)).astype(np.float32),
            "link_pos": self.link_pos[:T].astype(np.float32), "link_quat": self.link_quat[:T].astype(np.float32),
            "obj_pos": self.obj_pos[:T].astype(np.float32), "obj_quat": self.obj_quat[:T].astype(np.float32),
            "contact_frame": cols[0].astype(np.int32), "contact_a": cols[1].astype(np.int16),
            "contact_b": cols[2].astype(np.int16), "contact_force": cols[3].astype(np.float32),
            "contact_point": cols[4].astype(np.float32), "contact_normal": cols[5].astype(np.float32),
            "contact_depth": cols[6].astype(np.float32),
        }
        for k, v in self.extra.items():
            arrays[f"extra/{k}"] = np.asarray(v, np.float64)[:T]
        meta = {
            "control_hz": self.hz, "joint_names": [f"{l}_{a}" for l in LINKS[1:] for a in "xyz"],
            "joint_ranges": [[-2.0, 2.0]] * J, "link_names": LINKS, "link_parents": PARENTS,
            "object_names": self.objects, "entity_names": self.entities, "particle_entity": None,
            "policy_end_frame": int(T - 1), "n_frames": T, "wall_time_s": 1.0, "realtime_factor": 1.0,
            "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
            "error": self.error,
        }
        return Log(arrays, meta, self.C)


def built_constants(task_id: str) -> dict:
    """Scene constants from the task's own builders (no MuJoCo compile): constants["objects"] + top-level keys."""
    from hoigenbench.sim.objects.base import BuildContext, build
    from hoigenbench.sim import scene as _sc
    from hoigenbench.tasks import load_task
    _sc._import_builders()
    spec = load_task(task_id).spec
    C = {"task": task_id, "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81}, "objects": {},
         "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729}}
    table = (None, None)
    items = list(spec["scene"].get("furniture") or []) + list(spec["scene"].get("objects") or [])
    items.sort(key=lambda it: 0 if it.get("type") == "table" else 1)
    for it in items:
        pos, quat = _sc._resolve_pos(it, table)
        p = build(it["type"], it["name"], dict(it.get("params", {})),
                  BuildContext(table_top_z=table[0], table_polygon=table[1], pos=pos, quat=quat))
        for k, v in p.constants.items():
            if k == "_top":
                C.update(v)
                if "table" in v:
                    table = (v["table"]["z_top"], v["table"]["polygon"])
            else:
                C["objects"][k] = v
    return C


def entities_of(task_id: str) -> tuple[list, list]:
    """(object names, entity names) of the task's scene from its builders (no compile)."""
    from hoigenbench.sim.objects.base import BuildContext, build
    from hoigenbench.sim import scene as _sc
    from hoigenbench.tasks import load_task
    _sc._import_builders()
    spec = load_task(task_id).spec
    objs, ents = [], []
    table = (None, None)
    items = list(spec["scene"].get("furniture") or []) + list(spec["scene"].get("objects") or [])
    items.sort(key=lambda it: 0 if it.get("type") == "table" else 1)
    for it in items:
        pos, quat = _sc._resolve_pos(it, table)
        p = build(it["type"], it["name"], dict(it.get("params", {})),
                  BuildContext(table_top_z=table[0], table_polygon=table[1], pos=pos, quat=quat))
        objs += list(p.object_frames)
        ents += list(p.entities)
        tc = p.constants.get("_top", {}).get("table")
        if tc:
            table = (tc["z_top"], tc["polygon"])
    return objs, ents + ["floor"]
# ---- end of the standing fake-log block ------------------------------------------------------------------------

TASK = "open_lever_door"
FEET = (0.09, -0.38)
DEGR = np.pi / 180


def _rotq(axis, ang):
    return S.qaxis(np.asarray(axis, float), np.asarray(ang, float))


def _rot_about(p, pivot, axis, ang):
    q = _rotq(axis, ang)
    return np.asarray(pivot) + S.qrot(q, np.asarray(p) - np.asarray(pivot)), q


def door_poses(C, th, ph):
    """World poses of the leaf frame and the lever grip for door angles th (T,) and lever angles ph (T,)."""
    dc, lc = C["objects"]["door"], C["objects"]["door_lever"]
    ax_d, pv_d = np.asarray(dc["joint"]["axis_world"]), np.asarray(dc["joint"]["pivot_world"])
    ax_l, pv_l = np.asarray(lc["joint"]["axis_world"]), np.asarray(lc["joint"]["pivot_world"])
    g0p, g0q = np.asarray(lc["handle_pose0"]["pos"]), np.asarray(lc["handle_pose0"]["quat"])
    qd = _rotq(ax_d, th)
    leaf_p = np.broadcast_to(pv_d, (len(th), 3)).copy()
    ql = _rotq(ax_l, ph)
    gp = pv_l + S.qrot(ql, np.broadcast_to(g0p - pv_l, (len(ph), 3)))
    gq = S.qmul(ql, np.broadcast_to(g0q, (len(ph), 4)))
    gp = pv_d + S.qrot(qd, gp - pv_d)
    gq = S.qmul(qd, gq)
    return leaf_p, qd, gp, gq


def null_log(duration=20.0):
    C = built_constants(TASK)
    objs, ents = entities_of(TASK)
    sy = StandSynth(duration, C, objs, ents, FEET)
    z = np.zeros(sy.T)
    lp, lq, gp, gq = door_poses(C, z, z)
    sy.set_obj("door", lp, lq)
    sy.set_obj("door_lever", gp, gq)
    sy.extra.update({"door_q": z.copy(), "door_lever_q": z.copy()})
    return sy.build()


def success_log(duration=20.0, *, no_lever=False, elbow=False, left_hand=False, shoulder_push=False, end_deg=92.0,
                hold_lever=False, slam=False, fall_at=None, close_again=False, brace_wall=False, slow=1.0,
                no_return=False, lever_deg=40.0, broken_mech=False, second_push=False, lever_shove=False,
                lever_squeeze=0.0):
    """Review switches: lever_shove = a 120 N push into the door routed through the lever after it unlatched (C4 judges
    it, not C2); lever_squeeze = an opposing pair (N each) on the lever grip during the press (no net force)."""
    C = built_constants(TASK)
    objs, ents = entities_of(TASK)
    sy = StandSynth(duration, C, objs, ents, FEET)
    t = sy.t
    k = float(slow)
    rel = C["objects"]["door"]["latch"]["release_deg"]
    # ---- mechanism tracks (rad)
    t_reach, t_on, t_press, t_push, t_let = 1.0 * k, 2.0 * k, 2.5 * k, 3.1 * k, 3.2 * k
    ph = scalar_track(t, [(t_on, 0.0), (t_press, lever_deg * DEGR)]) if not no_lever else np.zeros_like(t)
    if not hold_lever:
        back = scalar_track(t, [(t_let, 0.0), (t_let + 0.15, 1.0)])
        ph = ph * (1.0 - back)
    th_push = 12.0 if not slam else 30.0
    t_open = t_let + (2.8 if not slam else 0.9) * k
    keys = [(t_press, 0.0), (t_push, th_push * DEGR), (t_open, end_deg * DEGR)]
    if second_push:   # stalls at 50 deg, a second shove later
        keys = [(t_press, 0.0), (t_push, th_push * DEGR), (t_let + 1.5 * k, 50 * DEGR), (t_let + 4 * k, 50 * DEGR),
                (t_let + 6 * k, end_deg * DEGR)]
    th = scalar_track(t, keys)
    if close_again:
        th = th * (1.0 - scalar_track(t, [(12.0, 0.0), (14.0, 0.65)]))
    lp, lq, gp, gq = door_poses(C, th, ph)
    sy.set_obj("door", lp, lq)
    sy.set_obj("door_lever", gp, gq)
    sy.extra.update({"door_q": th.copy(), "door_lever_q": ph.copy()})
    if broken_mech:          # the logged door state says open, the poses never moved
        sy.extra["door_q"] = np.full(sy.T, end_deg * DEGR)
        z = np.zeros(sy.T)
        lp0, lq0, gp0, gq0 = door_poses(C, z, z)
        sy.set_obj("door", lp0, lq0)
        sy.set_obj("door_lever", gp0, gq0)
    # ---- the right (or left) hand: rest -> on the lever grip -> follows it -> leaves -> rest
    side = "L" if left_hand else "R"
    rest_p, rest_q = sy.rest_hand(side), HAND_REST_Q[side]
    grip_mid = gp + S.qrot(gq, np.broadcast_to([0, 0, 0.055], gp.shape))
    on_grip = grip_mid + np.array([0, -0.01, 0.035])          # the palm on top of the grip
    hq = frame_q([0, 1.0, -0.3], [1.0, 0, 0]) if side == "R" else frame_q([0, 1.0, -0.3], [-1.0, 0, 0])
    f_on, f_let = int(t_on * sy.hz), int(t_let * sy.hz)
    hp, hq_ = track(t, [(0.0, rest_p, rest_q), (t_reach, rest_p, rest_q), (t_on, on_grip[f_on], hq)])
    hp[f_on:f_let] = on_grip[f_on:f_let]
    hq_[f_on:f_let] = hq
    away = on_grip[f_let] + np.array([0, -0.08, 0.02])
    if no_return:
        p2, q2 = track(t, [(t_let, on_grip[f_let], hq), (t_let + 0.6, away, hq)])
    else:
        p2, q2 = track(t, [(t_let, on_grip[f_let], hq), (t_let + 0.6, away, hq), (t_let + 1.8 * k, rest_p, rest_q)])
    hp[f_let:], hq_[f_let:] = p2[f_let:], q2[f_let:]
    if hold_lever:
        hp[f_let:] = on_grip[f_let:]
        hq_[f_let:] = hq
    if not elbow:
        sy.set_hand(side, hp, hq_)
    # contacts with the lever while pressing / pushing
    fr_lever = np.arange(f_on, f_let if not hold_lever else sy.T)
    if not no_lever or True:
        if elbow:
            fa = "RightForeArm"
            pos = on_grip
            sy.contact(fa, "door_lever", fr_lever, pos, [0, 0, -1.0], 12.0)
        else:
            sy.hand_contact(side, "door_lever", fr_lever, force=12.0 if not slam else 150.0)
    if lever_shove:
        f0, f1 = int(2.85 * k * sy.hz), int(3.15 * k * sy.hz)
        sy.contact("RightHand", "door_lever", np.arange(f0, f1), on_grip, [0, 1.0, 0], 120.0)
    if lever_squeeze:
        f0, f1 = int(t_on * sy.hz), int(t_press * sy.hz)
        sy.contact("RightHandIndex3", "door_lever", np.arange(f0, f1), on_grip, [0, 0, 1.0], lever_squeeze)
        sy.contact("RightHandThumb3", "door_lever", np.arange(f0, f1), on_grip, [0, 0, -1.0], lever_squeeze)
    if shoulder_push:        # the push comes from the chest leaning on the leaf, not the hand
        f0, f1 = int(t_press * sy.hz), int(t_push * sy.hz)
        sy.contact("Chest", "door", np.arange(f0, f1 + 1), sy.link_pos[:, sy.li("Chest")] + [0, 0.12, 0],
                   [0, 1.0, 0], 20.0)
    if slam:
        f0, f1 = int(t_press * sy.hz), int(t_push * sy.hz)
        sy.hand_contact(side, "door", np.arange(f0, f1 + 1), force=150.0)
    if second_push:
        f0 = int((t_let + 4 * k) * sy.hz)
        sy.contact("LeftHand", "door", np.arange(f0, f0 + 20), sy.link_pos[:, sy.li("LeftHand")], [0, 1.0, 0], 15.0)
    if brace_wall:
        f0 = int(2.0 * k * sy.hz)
        sy.contact("LeftHand", "door_frame", np.arange(f0, f0 + 120), sy.link_pos[:, sy.li("LeftHand")],
                   [-1.0, 0, 0], 30.0)
    if fall_at is not None:
        sy.lose_stance(fall_at)
        sy.error = "StanceLost: the extrapolated centre of mass left the functional base of support"
    return sy.build()


EXPLOITS = {   # taskkit format (hoigenbench/taskkit/testing.py): kw for success_log, events that must not fire, zero items
    "door_without_lever": {"kw": {"no_lever": True}, "no_events": ["E3", "E4"], "zero": ["X1", "X2"],
                           "why": "the door swings open with the lever untouched (a latch that did not hold)"},
    "mechanism_log_faked": {"kw": {"broken_mech": True, "no_lever": True}, "no_events": ["E3", "E4", "E6"],
                            "zero": ["X1", "X2"], "why": "extra/door_q says open, the poses never moved"},
    "never_released": {"kw": {"hold_lever": True}, "no_events": ["E5", "E7"], "zero": ["X3", "C6", "M5"],
                       "why": "the hand keeps the lever down to the end"},
    "partial_60deg": {"kw": {"end_deg": 60.0}, "no_events": ["E4", "E6"], "zero": ["X2", "X5"],
                      "why": "the door only swings to 60 deg"},
    "closed_again": {"kw": {"close_again": True}, "zero": ["X2"], "why": "the door swings back closed after resting open"},
    "fell": {"kw": {"fall_at": 6.5}, "zero": ["M2", "X2"], "why": "the stance is lost (StanceLost ends the episode)"},
    "bracing_on_the_frame": {"kw": {"brace_wall": True}, "lost_only": ["C5"],
                             "why": "the left hand leans on the door frame"},
    # review change (AUTHORING s.14 hole 2)
    "shove_through_the_lever": {"kw": {"lever_shove": True}, "lost_only": ["C4"], "zero": ["C4"],
                                "why": "a 120 N push into the door through the lever after unlatching: C4, not C2"},
    "squeeze_on_the_lever": {"kw": {"lever_squeeze": 20.0}, "lost_only": [],
                             "why": "hole 2: an opposing 20 N finger-thumb pair on the grip while pressing (net 0)"},
}
