"""Synthetic drink_water logs for rubric tests, built directly as hoigenbench.log.Log objects (no simulator).

    log = null_log()                      # hands rest on the thighs, nothing is touched
    log = drink_water_log()               # a scripted ideal attempt that performs the whole task as written
    log = drink_water_log(n_unscrew=2)    # targeted failures: see the keyword arguments

Kinematics: SOMA-X link names (CONTRACT §3) in a seated pose; the hands follow min-jerk keyframe tracks and are
rigidly attached to whatever they hold. Contacts are injected as records with plausible world points (on the object
surfaces) and normals (a -> b). Particles are packed in the bottle, fly from the mouth to the cup during the pour, and
settle inside the cup interior (or on the table when spilled). Constants follow CONTRACT §4 with plausible numbers.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile

HZ = 60
I4 = np.array([1.0, 0.0, 0.0, 0.0])
DEG = np.pi / 180

# (link, parent) from clinicians/v2/c000 body.xml
SOMA_LINKS = [
    ("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Chest"),
    ("Neck2", "Neck1"), ("Head", "Neck2"),
    ("RightShoulder", "Chest"), ("RightArm", "RightShoulder"), ("RightForeArm", "RightArm"),
    ("RightHand", "RightForeArm"),
    ("RightHandThumb1", "RightHand"), ("RightHandThumb2", "RightHandThumb1"), ("RightHandThumb3", "RightHandThumb2"),
    ("RightHandIndex2", "RightHand"), ("RightHandIndex3", "RightHandIndex2"), ("RightHandIndex4", "RightHandIndex3"),
    ("RightHandMiddle2", "RightHand"), ("RightHandMiddle3", "RightHandMiddle2"),
    ("RightHandMiddle4", "RightHandMiddle3"),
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
OBJECTS = ["bottle", "cap", "cup"]
ENTITIES = LINKS + OBJECTS + ["table", "chair", "floor", "water"]

# finger link offsets from the wrist in the RIGHT hand's frame (cumulative body.xml offsets); left = mirrored x
_R_OFF = {
    "Thumb1": (-0.0190, -0.0301, -0.0123), "Thumb2": (-0.0547, -0.0447, -0.0285), "Thumb3": (-0.0820, -0.0447, -0.0285),
    "Index2": (-0.0910, -0.0243, -0.0049), "Index3": (-0.1241, -0.0243, -0.0049), "Index4": (-0.1458, -0.0243, -0.0049),
    "Middle2": (-0.0887, -0.0001, -0.0008), "Middle3": (-0.1285, -0.0001, -0.0008),
    "Middle4": (-0.1578, -0.0001, -0.0008),
    "Ring2": (-0.0825, 0.0170, -0.0049), "Ring3": (-0.1213, 0.0170, -0.0049), "Ring4": (-0.1485, 0.0170, -0.0049),
    "Pinky2": (-0.0710, 0.0326, -0.0131), "Pinky3": (-0.0998, 0.0326, -0.0131), "Pinky4": (-0.1163, 0.0326, -0.0131),
}


def finger_offsets(side: str) -> dict[str, np.ndarray]:
    s = "Right" if side == "R" else "Left"
    sx = 1.0 if side == "R" else -1.0
    return {f"{s}Hand{k}": np.array([sx * v[0], v[1], v[2]]) for k, v in _R_OFF.items()}


def forearm_dir(side: str) -> np.ndarray:
    """Elbow -> wrist direction in the hand frame (SOMA T-pose: right arm along -x, left along +x)."""
    return np.array([-1.0, 0, 0]) if side == "R" else np.array([1.0, 0, 0])


# ---- constants ---------------------------------------------------------------------------------------------------
def default_constants() -> dict:
    return {
        "task": "drink_water",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": 0.74, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.46,
                  "seat_polygon": [[-0.23, -0.645], [0.23, -0.645], [0.23, -0.195], [-0.23, -0.195]]},
        "subject": {"set": "clinicians", "version": "v2", "id": "c000", "mass_kg": 62.2, "stature_m": 1.66},
        "objects": {
            "bottle": {"entity": "bottle", "up_axis": [0, 0, 1], "radius": 0.034, "height": 0.21,
                       "shoulder_z": 0.17, "mouth_z": 0.205, "mouth_radius": 0.010,
                       "interior_profile": [[0.003, 0.032], [0.160, 0.032], [0.175, 0.011], [0.205, 0.010]]},
            "cap": {"entity": "cap", "parent": "bottle", "R_cap": 0.015, "height": 0.018, "h_seat": 0.188,
                    "h_free": 0.1915, "phi_eng": 6.807, "pitch": 0.0032},
            "cup": {"entity": "cup", "up_axis": [0, 0, 1], "outer_radius": 0.041, "rim_z": 0.098,
                    "inner_height": 0.095, "interior_profile": [[0.003, 0.032], [0.098, 0.038]],
                    "V_cup": 0.000366},
        },
        "particles": {"entity": "water", "N": 600, "radius": 0.0035, "v_p": 6.5e-7, "start_container": "bottle"},
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }


# ---- small helpers -----------------------------------------------------------------------------------------------
def minjerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def frame_q(x, y) -> np.ndarray:
    """Quaternion of the rotation whose local x / y axes map to world x / y (orthonormalised)."""
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = np.asarray(y, float)
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    return S.mat2q(np.stack([x, y, np.cross(x, y)], axis=1))


def qy(angle) -> np.ndarray:
    return S.qaxis([0.0, 1.0, 0.0], angle)


def qz(angle) -> np.ndarray:
    return S.qaxis([0.0, 0.0, 1.0], angle)


def track(t: np.ndarray, keys: list) -> tuple[np.ndarray, np.ndarray]:
    """Keyframes [(time, pos, quat[, via])] -> (pos (T,3), quat (T,4)). Each segment is one min-jerk move; a `via`
    on key k bends segment k -> k+1 into a quadratic Bezier (a single smooth reach around an obstacle)."""
    T = len(t)
    pos = np.zeros((T, 3))
    quat = np.zeros((T, 4))
    pos[:] = keys[0][1]
    quat[:] = keys[0][2]
    for k in range(len(keys) - 1):
        t0, p0, q0 = keys[k][:3]
        t1, p1, q1 = keys[k + 1][:3]
        via = keys[k][3] if len(keys[k]) > 3 else None
        m = (t >= t0) & (t < t1)
        u = minjerk((t[m] - t0) / (t1 - t0))[:, None]
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        if via is None:
            pos[m] = p0 + u * (p1 - p0)
        else:
            via = np.asarray(via, float)
            pos[m] = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * via + u ** 2 * p1
        quat[m] = S.qslerp(q0, q1, u[:, 0])
    m = t >= keys[-1][0]
    pos[m] = keys[-1][1]
    quat[m] = keys[-1][2]
    return pos, quat


def attach(p_obj, q_obj, p_ref, q_ref):
    """Offset (in the object frame) of a pose rigidly attached to an object: returns (off_p, off_q)."""
    return S.qinvrot(q_obj, p_ref - p_obj), S.qmul(S.qconj(q_obj), q_ref)


def follow(p_obj, q_obj, off_p, off_q):
    return p_obj + S.qrot(q_obj, np.broadcast_to(off_p, p_obj.shape)), S.qmul(q_obj, np.broadcast_to(off_q,
                                                                                                      q_obj.shape))


def cyl_pt(r, az_deg, z) -> np.ndarray:
    a = az_deg * DEG
    return np.array([r * np.cos(a), r * np.sin(a), z])


# ---- the log builder -----------------------------------------------------------------------------------------------
class Synth:
    def __init__(self, duration_s: float, constants: dict | None = None, hz: int = HZ, seed: int = 0):
        self.hz = hz
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.C = constants or default_constants()
        self.rng = np.random.default_rng(seed)
        self.N = int(self.C["particles"]["N"])
        L = len(LINKS)
        self.link_pos = np.zeros((self.T, L, 3))
        self.link_quat = np.tile(I4, (self.T, L, 1))
        self.obj_pos = np.zeros((self.T, len(OBJECTS), 3))
        self.obj_quat = np.tile(I4, (self.T, len(OBJECTS), 1))
        self.particles = np.zeros((self.T, self.N, 3))
        self.root_pos = np.zeros((self.T, 3))
        self.root_quat = np.tile(I4, (self.T, 1))
        self._rec: list[tuple] = []
        self.policy_end_frame = self.T - hz
        self._rest_body()

    # ---- body ----
    REST = {
        "Hips": (0, -0.40, 0.56), "Spine1": (0, -0.40, 0.62), "Spine2": (0, -0.40, 0.68), "Chest": (0, -0.40, 0.75),
        "Neck1": (0, -0.40, 1.00), "Neck2": (0, -0.41, 1.06), "Head": (0, -0.42, 1.12),
        "RightShoulder": (0.02, -0.40, 0.97), "RightArm": (0.17, -0.40, 0.97),
        "LeftShoulder": (-0.02, -0.40, 0.97), "LeftArm": (-0.17, -0.40, 0.97),
        "RightLeg": (0.10, -0.40, 0.52), "RightShin": (0.10, 0.0, 0.52), "RightFoot": (0.10, 0.0, 0.10),
        "RightToeBase": (0.10, 0.12, 0.03),
        "LeftLeg": (-0.10, -0.40, 0.52), "LeftShin": (-0.10, 0.0, 0.52), "LeftFoot": (-0.10, 0.0, 0.10),
        "LeftToeBase": (-0.10, 0.12, 0.03),
    }
    HAND_REST = {"L": np.array([-0.15, -0.18, 0.60]), "R": np.array([0.15, -0.18, 0.60])}
    HAND_REST_Q = {"L": frame_q([0, 1, 0], [1, 0, 0]), "R": frame_q([0, -1, 0], [-1, 0, 0])}

    def li(self, name: str) -> int:
        return LINKS.index(name)

    def _rest_body(self):
        for n, p in self.REST.items():
            self.link_pos[:, self.li(n)] = p
        self.root_pos[:] = self.REST["Hips"]
        for side in "LR":
            self.set_hand(side, np.tile(self.HAND_REST[side], (self.T, 1)), np.tile(self.HAND_REST_Q[side],
                                                                                   (self.T, 1)))

    def set_hand(self, side: str, pos: np.ndarray, quat: np.ndarray, frames=slice(None)):
        s = "Right" if side == "R" else "Left"
        pos, quat = np.asarray(pos, float), S.qnorm(quat)
        self.link_pos[frames, self.li(f"{s}Hand")] = pos
        self.link_quat[frames, self.li(f"{s}Hand")] = quat
        for n, off in finger_offsets(side).items():
            self.link_pos[frames, self.li(n)] = pos + S.qrot(quat, np.broadcast_to(off, pos.shape))
            self.link_quat[frames, self.li(n)] = quat
        d = forearm_dir(side)
        self.link_pos[frames, self.li(f"{s}ForeArm")] = pos - 0.25 * S.qrot(quat, np.broadcast_to(d, pos.shape))
        self.link_quat[frames, self.li(f"{s}ForeArm")] = quat

    def hand_pose(self, side):
        i = self.li("RightHand" if side == "R" else "LeftHand")
        return self.link_pos[:, i].copy(), self.link_quat[:, i].copy()

    # ---- objects ----
    def oi(self, name: str) -> int:
        return OBJECTS.index(name)

    def set_obj(self, name, pos, quat, frames=slice(None)):
        self.obj_pos[frames, self.oi(name)] = pos
        self.obj_quat[frames, self.oi(name)] = S.qnorm(quat)

    def obj(self, name):
        return self.obj_pos[:, self.oi(name)], self.obj_quat[:, self.oi(name)]

    # ---- contacts ----
    def fr(self, t0: float, t1: float) -> np.ndarray:
        """Frames of [t0, t1)."""
        return np.arange(int(round(t0 * self.hz)), min(self.T, int(round(t1 * self.hz))))

    def contact(self, a: str, b: str, frames, points, normals, force=5.0, depth=0.0005):
        """Add records between entities a and b; normals point a -> b (flipped if a sorts after b)."""
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        n = len(frames)
        points = np.broadcast_to(np.asarray(points, float), (n, 3))
        normals = np.broadcast_to(np.asarray(normals, float), (n, 3))
        ia, ib = ENTITIES.index(a), ENTITIES.index(b)
        if ia > ib:
            ia, ib, normals = ib, ia, -normals
        self._rec.append((frames, np.full(n, ia), np.full(n, ib), np.broadcast_to(force, (n,)).astype(float),
                          points, normals, np.broadcast_to(depth, (n,)).astype(float)))

    def obj_contact(self, link: str, obj: str, frames, local_pt, force=3.0, top=False):
        """A link touching an object at a point fixed in the object's frame; normal from the link into the object."""
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        p, q = self.obj(obj)
        lp = np.asarray(local_pt, float)
        n_loc = np.array([0, 0, -1.0]) if top else -np.array([lp[0], lp[1], 0.0]) / max(np.hypot(lp[0], lp[1]), 1e-9)
        pts = p[frames] + S.qrot(q[frames], np.broadcast_to(lp, (len(frames), 3)))
        nrm = S.qrot(q[frames], np.broadcast_to(n_loc, (len(frames), 3)))
        self.contact(link, obj, frames, pts, nrm, force)

    def on_table(self, ent: str, frames, xy_pos: np.ndarray, force=2.0):
        """Resting contact of an entity on the table top (normal from the entity down into the table)."""
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        pts = np.array(xy_pos)[frames].copy()
        pts[:, 2] = self.C["table"]["z_top"]
        self.contact(ent, "table", frames, pts, [0, 0, -1.0], force)

    # ---- output ----
    def build(self) -> Log:
        if self._rec:
            cols = [np.concatenate([r[k] for r in self._rec]) for k in range(7)]
            order = np.lexsort((cols[2], cols[1], cols[0]))
            cols = [c[order] for c in cols]
        else:
            cols = [np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros(0),
                    np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)]
        J = 3 * (len(LINKS) - 1)
        arrays = {
            "t": self.t.astype(np.float64),
            "qpos": np.zeros((self.T, J), np.float32),
            "root_pos": self.root_pos.astype(np.float32),
            "root_quat": self.root_quat.astype(np.float32),
            "link_pos": self.link_pos.astype(np.float32),
            "link_quat": self.link_quat.astype(np.float32),
            "obj_pos": self.obj_pos.astype(np.float32),
            "obj_quat": self.obj_quat.astype(np.float32),
            "particles": self.particles.astype(np.float32),
            "contact_frame": cols[0].astype(np.int32),
            "contact_a": cols[1].astype(np.int16),
            "contact_b": cols[2].astype(np.int16),
            "contact_force": cols[3].astype(np.float32),
            "contact_point": cols[4].astype(np.float32),
            "contact_normal": cols[5].astype(np.float32),
            "contact_depth": cols[6].astype(np.float32),
        }
        meta = {
            "control_hz": self.hz,
            "joint_names": [f"{l}_{a}" for l in LINKS[1:] for a in "xyz"],
            "joint_ranges": [[-2.0, 2.0]] * J,
            "link_names": LINKS, "link_parents": PARENTS,
            "object_names": OBJECTS, "entity_names": ENTITIES, "particle_entity": "water",
            "policy_end_frame": int(self.policy_end_frame), "n_frames": self.T, "wall_time_s": 1.0,
            "realtime_factor": 1.0, "subject": dict(self.C["subject"]), "error": None,
        }
        return Log(arrays, meta, self.C)


# ---- scene pieces shared by the null and the ideal logs ---------------------------------------------------------
B0_XY = (-0.17, 0.20)
CUP_XY = (0.13, 0.22)
CAP_TABLE_XY = (-0.02, 0.36)


def _static_scene(sy: Synth):
    C = sy.C
    zT = C["table"]["z_top"]
    sy.set_obj("bottle", [B0_XY[0], B0_XY[1], zT], I4)
    sy.set_obj("cup", [CUP_XY[0], CUP_XY[1], zT], I4)
    cap = C["objects"]["cap"]
    sy.set_obj("cap", [B0_XY[0], B0_XY[1], zT + cap["h_seat"]], I4)
    rng = np.random.default_rng(1)
    prof = Profile(C["objects"]["bottle"]["interior_profile"])
    rp = C["particles"]["radius"]
    n = sy.N
    r = (prof.r[0] - rp) * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    fill_h = n * C["particles"]["v_p"] / (np.pi * prof.r[0] ** 2)
    z = rng.uniform(prof.z0 + rp, prof.z0 + min(fill_h, 0.15), n)
    sy.p_bottle = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
    pb, qb = sy.obj("bottle")
    sy.particles[:] = S.to_world(np.broadcast_to(sy.p_bottle, (sy.T, n, 3)), pb, qb)


def _body_contacts(sy: Synth, rest_mask: dict[str, np.ndarray] | None = None):
    allf = np.arange(sy.T)
    zs = sy.C["chair"]["z_seat"]
    hips = sy.root_pos
    sy.contact("Hips", "chair", allf, np.c_[hips[:, :2], np.full(sy.T, zs)], [0, 0, -1.0], 280.0, 0.002)
    for s in ("Left", "Right"):
        th = sy.link_pos[:, sy.li(f"{s}Leg")]
        sy.contact(f"{s}Leg", "chair", allf, np.c_[th[:, :2] + [0, 0.15], np.full(sy.T, zs)], [0, 0, -1.0], 120.0,
                   0.002)
        ft = sy.link_pos[:, sy.li(f"{s}Foot")]
        sy.contact(f"{s}Foot", "floor", allf, np.c_[ft[:, :2], np.zeros(sy.T)], [0, 0, -1.0], 90.0, 0.001)
    for side, s in (("L", "Left"), ("R", "Right")):
        m = np.ones(sy.T, bool) if rest_mask is None else rest_mask[side]
        f = np.flatnonzero(m)
        hp = sy.link_pos[f, sy.li(f"{s}Hand")]
        sy.contact(f"{s}Hand", f"{s}Leg", f, hp - [0, 0, 0.02], [0, 0, -1.0], 4.0, 0.001)


def null_log(duration_s: float = 10.0) -> Log:
    """Hands rest on the thighs the whole time; objects untouched (do-nothing policy)."""
    sy = Synth(duration_s)
    _static_scene(sy)
    allf = np.arange(sy.T)
    _body_contacts(sy)
    zT = sy.C["table"]["z_top"]
    sy.on_table("bottle", allf, sy.obj("bottle")[0], 6.0)
    sy.on_table("cup", allf, sy.obj("cup")[0], 1.5)
    cap = sy.C["objects"]["cap"]
    sy.contact("bottle", "cap", allf, [B0_XY[0], B0_XY[1], zT + cap["h_seat"]], [0, 0, 1.0], 2.0, 0.0)
    return sy.build()


# ---- the scripted attempt -----------------------------------------------------------------------------------------
def drink_water_log(*, n_unscrew: int = 3, n_screw: int = 3, pop_cap: bool = False, push_cap_on: bool = False,
                    fill: float = 0.75,
                    spill_frac: float = 0.0, left_touch_cup: bool = False, return_home: bool = True,
                    duration_s: float = 24.0, extra_contacts: int = 0, seed: int = 0,
                    screw_hand_still: bool = False) -> Log:
    """A scripted attempt at drink_water. Default = the ideal performance; keywords inject targeted failures:
    n_unscrew / n_screw strokes (total rotation fixed at phi_eng), pop_cap (cap pulled off without turning),
    push_cap_on (cap pushed down onto the seat without turning),
    fill (target fill fraction by height; 1.0 = to the rim), spill_frac (fraction of N left on the table),
    left_touch_cup (L fingertip touches the cup for 1 s during the pour), return_home=False (hands stay put).
    screw_hand_still=True: the cap still turns through the re-screw but the R hand does not rotate (finger gaiting)."""
    sy = Synth(duration_s, seed=seed)
    C, t, hz = sy.C, sy.t, sy.hz
    _static_scene(sy)
    zT = C["table"]["z_top"]
    capc = C["objects"]["cap"]
    h_seat, h_free, phi_eng, pitch = capc["h_seat"], capc["h_free"], capc["phi_eng"], capc["pitch"]
    R_cap, cap_h = capc["R_cap"], capc["height"]
    v_p = C["particles"]["v_p"]
    cup_prof = Profile(C["objects"]["cup"]["interior_profile"])
    H_cup = C["objects"]["cup"]["inner_height"]

    # ---------------- bottle (moved by the L hand) ----------------
    B0 = np.array([B0_XY[0], B0_XY[1], zT])
    B1 = B0 + [0, 0, 0.08]
    BP = np.array([-0.08, 0.22, 0.95])
    pb, qb = track(t, [(0, B0, I4), (2.7, B0, I4), (3.4, B1, I4), (9.3, B1, I4), (10.8, BP, qy(95 * DEG)),
                       (14.0, BP, qy(110 * DEG)), (15.0, B0 + [0, 0, 0.05], I4), (16.0, B0, I4)])
    sy.set_obj("bottle", pb, qb)
    pb, qb = sy.obj("bottle")
    sy.particles[:] = S.to_world(np.broadcast_to(sy.p_bottle, (sy.T, sy.N, 3)), pb, qb)   # water moves with it

    # ---------------- cap: unscrew ----------------
    T_PINCH, STROKE, REL = 4.0, 0.6, 0.3
    n_un = max(n_unscrew, 1)
    d_un = phi_eng / n_un
    starts_un = [T_PINCH + k * (STROKE + REL) for k in range(n_un)]
    t_dis = starts_un[-1] + STROKE                 # cap leaves the threads
    phi = np.zeros(sy.T)
    if not pop_cap:
        for k, ts in enumerate(starts_un):
            m = t >= ts
            phi[m] += d_un * minjerk((t[m] - ts) / STROKE)
    f_dis = int(round(t_dis * hz))
    h = h_seat + pitch * phi / (2 * np.pi)
    pc = pb + S.qrot(qb, np.c_[np.zeros(sy.T), np.zeros(sy.T), h])
    qc = S.qmul(qb, S.qaxis(np.broadcast_to([0, 0, 1.0], (sy.T, 3)), phi))
    p_dis, q_dis = pc[f_dis].copy(), qc[f_dis].copy()
    # carry to the table (lift first), set down at T_CAP_DOWN, fingers release at T_CAP_REL
    T_CAP_DOWN, T_CAP_REL = 7.6, 7.9
    CT = np.array([CAP_TABLE_XY[0], CAP_TABLE_XY[1], zT])
    via = np.r_[(p_dis[:2] + CT[:2]) / 2, p_dis[2] + 0.08]          # lift off the neck first
    pcar, qcar = track(t, [(t_dis, p_dis, q_dis, via), (T_CAP_DOWN, CT, q_dis)])
    m = t >= t_dis
    pc[m], qc[m] = pcar[m], qcar[m]

    # ---------------- cap: re-screw ----------------
    T_REPINCH, T_LIFT2, T_ENG = 16.8, 17.0, 17.9
    n_sc = max(n_screw, 1)
    d_sc = phi_eng / n_sc
    starts_sc = [T_ENG + k * (STROKE + REL) for k in range(n_sc)]
    t_sc_end = starts_sc[-1] + STROKE
    f_eng = int(round(T_ENG * hz))
    # carry from the table to the neck at h_free, keeping the cap's world orientation
    neck = pb[f_eng] + S.qrot(qb[f_eng], [0, 0, h_free])
    pcar2, qcar2 = track(t, [(T_LIFT2, CT, q_dis, (CT + neck) / 2 + [0, 0, 0.12]), (T_ENG, neck, q_dis)])
    m = (t >= T_LIFT2) & (t < T_ENG)
    pc[m], qc[m] = pcar2[m], qcar2[m]
    # threaded: relative yaw decreases by phi_eng, h from h_free down to the seat
    phi_r = S.twist_angle(S.qmul(S.qconj(qb[f_eng]), q_dis), [0, 0, 1.0])
    theta = np.zeros(sy.T)
    for ts in starts_sc:
        mm = t >= ts
        theta[mm] += d_sc * minjerk((t[mm] - ts) / STROKE)
    m = t >= T_ENG
    h2 = np.maximum(h_free - pitch * theta / (2 * np.pi), h_seat)
    pc[m] = pb[m] + S.qrot(qb[m], np.c_[np.zeros(m.sum()), np.zeros(m.sum()), h2[m]])
    yaw = phi_r if push_cap_on else phi_r - theta[m]
    qc[m] = S.qmul(qb[m], S.qaxis(np.broadcast_to([0, 0, 1.0], (m.sum(), 3)), yaw))
    sy.set_obj("cap", pc, qc)
    pc, qc = sy.obj("cap")

    # ---------------- L hand: reach, hold the bottle, release, return ----------------
    T_LGRASP, T_LREL = 2.5, 20.5
    f_lg = int(round(T_LGRASP * hz))
    qLg = frame_q([0, 1, 0], [0, 0, -1])                   # forearm forward, knuckle line vertical
    pLg = pb[f_lg] + np.array([-0.075, -0.075, 0.08])
    offL = attach(pb[f_lg], qb[f_lg], pLg, qLg)
    restL, restqL = sy.HAND_REST["L"], sy.HAND_REST_Q["L"]
    pL, qL = track(t, [(0, restL, restqL), (1.0, restL, restqL, [-0.30, -0.02, 0.86]), (2.4, pLg, qLg)])
    hold = (t >= 2.4) & (t < T_LREL + 0.1)
    fp, fq = follow(pb, qb, *offL)
    pL[hold], qL[hold] = fp[hold], fq[hold]
    f_lr = int(round((T_LREL + 0.1) * hz))
    if return_home:
        rp, rq = track(t, [(T_LREL + 0.1, fp[f_lr - 1], fq[f_lr - 1], [-0.30, -0.02, 0.86]),
                           (22.3, restL, restqL)])
    else:
        rp, rq = np.tile(fp[f_lr - 1], (sy.T, 1)), np.tile(fq[f_lr - 1], (sy.T, 1))
    m = t >= T_LREL + 0.1
    pL[m], qL[m] = rp[m], rq[m]
    sy.set_hand("L", pL, qL)

    # ---------------- R hand ----------------
    restR, restqR = sy.HAND_REST["R"], sy.HAND_REST_Q["R"]
    dR = forearm_dir("R")
    qRcap = frame_q([0, -0.7, 0.7], [1, 0, 0])             # forearm pointing forward-down onto the cap
    f_p = int(round(T_PINCH * hz))
    pRp = pc[f_p] + np.array([0.02, -0.11, 0.12])
    pR, qR = track(t, [(0, restR, restqR), (2.0, restR, restqR, [0.32, -0.04, 0.98]), (3.8, pRp, qRcap)])
    # unscrew strokes: forearm twist psi drives the cap, returns during each release
    psi = np.zeros(sy.T)
    if not pop_cap:
        for k, ts in enumerate(starts_un):
            m = t >= ts
            psi[m] += d_un * minjerk((t[m] - ts) / STROKE)
            if k < n_un - 1:
                m = t >= ts + STROKE
                psi[m] -= d_un * minjerk((t[m] - ts - STROKE) / REL)
    m = (t >= T_PINCH) & (t < t_dis)
    pR[m] = pRp
    qR[m] = S.qmul(np.broadcast_to(qRcap, (m.sum(), 4)), S.qaxis(np.broadcast_to(dR, (m.sum(), 3)), psi[m]))
    # carry with the cap, release on the table
    f_d = f_dis
    q_hold = S.qmul(qRcap, S.qaxis(dR, psi[f_d]))
    offRc = attach(pc[f_d], qc[f_d], pRp, q_hold)
    fp, fq = follow(pc, qc, *offRc)
    m = (t >= t_dis) & (t < 8.0)
    pR[m], qR[m] = fp[m], fq[m]
    p_after_cap, q_after_cap = fp[int(round(8.0 * hz)) - 1], fq[int(round(8.0 * hz)) - 1]
    # reach to the cup and hold it
    T_CUPGRASP, T_CUPREL = 9.1, 15.0
    pcup, qcup = sy.obj("cup")
    qRg = frame_q([0, -1, 0], [0, 0, -1])                  # local -x (forearm) -> +y world, knuckle line vertical
    pRg = pcup[0] + np.array([0.0, -0.09, 0.06])
    rp, rq = track(t, [(8.0, p_after_cap, q_after_cap), (9.0, pRg, qRg)])
    m = (t >= 8.0) & (t < T_CUPREL + 0.1)
    pR[m], qR[m] = rp[m], rq[m]
    # reach to the cap on the table, pinch, carry to the neck, screw
    pRp2 = CT + np.array([0.02, -0.11, 0.12])
    rp, rq = track(t, [(T_CUPREL + 0.1, pRg, qRg, (pRg + pRp2) / 2 + [0, -0.03, 0.08]), (16.7, pRp2, qRcap)])
    m = (t >= T_CUPREL + 0.1) & (t < T_LIFT2)
    pR[m], qR[m] = rp[m], rq[m]
    f_l2 = int(round(T_LIFT2 * hz))
    offRc2 = attach(pc[f_l2], qc[f_l2], pRp2, qRcap)
    fp, fq = follow(pc, qc, *offRc2)
    m = (t >= T_LIFT2) & (t < T_ENG)
    pR[m], qR[m] = fp[m], fq[m]
    f_e = f_eng
    p_eng, q_eng = fp[f_e - 1], fq[f_e - 1]
    psi2 = np.zeros(sy.T)
    for k, ts in enumerate(starts_sc if not (push_cap_on or screw_hand_still) else []):
        mm = t >= ts
        psi2[mm] -= d_sc * minjerk((t[mm] - ts) / STROKE)
        if k < n_sc - 1:
            mm = t >= ts + STROKE
            psi2[mm] += d_sc * minjerk((t[mm] - ts - STROKE) / REL)
    m = t >= T_ENG
    pR[m] = p_eng
    qR[m] = S.qmul(np.broadcast_to(q_eng, (m.sum(), 4)), S.qaxis(np.broadcast_to(dR, (m.sum(), 3)), psi2[m]))
    f_se = int(round((t_sc_end + 0.1) * hz))
    if return_home:
        rp, rq = track(t, [(t_sc_end + 0.1, pR[f_se - 1], qR[f_se - 1], [0.32, -0.04, 0.98]), (22.0, restR, restqR)])
        m = t >= t_sc_end + 0.1
        pR[m], qR[m] = rp[m], rq[m]
    else:
        m = t >= t_sc_end + 0.1
        pR[m], qR[m] = pR[f_se - 1], qR[f_se - 1]
    sy.set_hand("R", pR, qR)

    # ---------------- particles: pour ----------------
    T_POUR0, T_POUR1, FLIGHT = 11.0, 13.8, 0.3
    n_cup = int(round(cup_prof.volume_to(fill * H_cup) / v_p))
    n_spill = int(round(spill_frac * sy.N))
    n_out = min(sy.N, n_cup + n_spill)
    order = np.argsort(-sy.p_bottle[:, 2])                 # the top particles leave first
    leave = order[:n_out]
    t_leave = np.linspace(T_POUR0, T_POUR1, n_out)
    rng = np.random.default_rng(2)
    rp_ = C["particles"]["radius"]
    hf = cup_prof.height_for_volume(n_cup * v_p)
    zc = rng.uniform(cup_prof.z0 + rp_, cup_prof.z0 + max(hf, 2 * rp_), n_cup)
    rc = (cup_prof.radius(zc) - rp_) * np.sqrt(rng.uniform(0, 1, n_cup))
    ac = rng.uniform(0, 2 * np.pi, n_cup)
    tgt_local = np.stack([rc * np.cos(ac), rc * np.sin(ac), zc], -1)
    tgt_world = np.zeros((n_out, 3))
    tgt_world[:n_cup] = pcup[0] + tgt_local
    sp = np.stack([CUP_XY[0] + 0.07 + rng.uniform(0, 0.05, n_spill), CUP_XY[1] + rng.uniform(-0.05, 0.05, n_spill),
                   np.full(n_spill, zT + rp_)], -1)
    tgt_world[n_cup:] = sp
    exit_local = np.array([0, 0, C["objects"]["bottle"]["mouth_z"] + 0.01])
    for j, i in enumerate(leave):
        f0 = int(round(t_leave[j] * hz))
        f1 = min(sy.T, f0 + int(round(FLIGHT * hz)))
        start = pb[f0] + S.qrot(qb[f0], exit_local)
        u = np.linspace(0, 1, f1 - f0, endpoint=False)[:, None]
        sag = 0.03 * 4 * u * (1 - u)
        path = start + u * (tgt_world[j] - start)
        path[:, 2] += sag[:, 0]
        sy.particles[f0:f1, i] = path
        sy.particles[f1:, i] = tgt_world[j]

    # ---------------- contacts ----------------
    allf = np.arange(sy.T)
    restmask = {"L": np.linalg.norm(pL - restL, axis=1) < 0.005, "R": np.linalg.norm(pR - restR, axis=1) < 0.005}
    _body_contacts(sy, restmask)
    # objects on the table
    sy.on_table("cup", allf, pcup, 1.5)
    bot_on = np.flatnonzero(pb[:, 2] <= zT + 5e-4)
    sy.on_table("bottle", bot_on, pb, 4.0)
    cap_on = sy.fr(T_CAP_DOWN, T_LIFT2)
    sy.on_table("cap", cap_on, pc, 0.03)                   # a 3 g cap: far below 0.5 N
    # threads: engaged before t_dis and from T_ENG on (constraint contact, >= 1 N)
    thread = np.concatenate([sy.fr(0, t_dis), sy.fr(T_ENG, duration_s + 1)])
    sy.contact("bottle", "cap", thread, pc[thread], S.qrot(qb[thread], [0, 0, 1.0]), 2.0, 0.0)
    # L hand cylindrical grasp on the bottle body (below the shoulder; azimuths wrap the bottle)
    rb = C["objects"]["bottle"]["radius"]
    gl = sy.fr(T_LGRASP, T_LREL)
    for link, az, z in [("LeftHand", 225, 0.09), ("LeftHandThumb2", 150, 0.115), ("LeftHandThumb3", 125, 0.12),
                        ("LeftHandIndex2", 275, 0.12), ("LeftHandIndex4", 0, 0.12), ("LeftHandMiddle4", 345, 0.10),
                        ("LeftHandRing4", 330, 0.08), ("LeftHandPinky4", 315, 0.06)]:
        sy.obj_contact(link, "bottle", gl, cyl_pt(rb, az, z), 4.0)
    # R tripod grips on the cap: 3 fingertips 120 deg apart on the side wall
    def grip(frames, base=200.0):
        if len(frames) == 0:
            return
        yaw = float(S.twist_angle(qc[frames[0]], [0, 0, 1.0])) / DEG
        for link, da in [("RightHandThumb3", 0), ("RightHandIndex4", 120), ("RightHandMiddle4", 240)]:
            sy.obj_contact(link, "cap", frames, cyl_pt(R_cap, base + da - yaw, 0.6 * cap_h), 2.5)
    if pop_cap:
        grip(sy.fr(T_PINCH, T_CAP_REL))
    else:
        for k, ts in enumerate(starts_un):
            grip(sy.fr(ts, ts + STROKE if k < n_un - 1 else T_CAP_REL))
    for k, ts in enumerate(starts_sc):
        grip(sy.fr(T_REPINCH if k == 0 else ts, ts + STROKE))
    # R cylindrical grasp on the cup
    rcup = C["objects"]["cup"]["outer_radius"]
    gc = sy.fr(T_CUPGRASP, T_CUPREL)
    for link, az, z in [("RightHand", 270, 0.05), ("RightHandThumb3", 180, 0.07), ("RightHandIndex2", 320, 0.07),
                        ("RightHandIndex4", 30, 0.07), ("RightHandMiddle4", 15, 0.055), ("RightHandRing4", 0, 0.04),
                        ("RightHandPinky4", 345, 0.03)]:
        sy.obj_contact(link, "cup", gc, cyl_pt(rcup, az, z), 3.0)
    if left_touch_cup:
        sy.obj_contact("LeftHandPinky4", "cup", sy.fr(11.5, 12.5), cyl_pt(rcup, 200, 0.08), 1.5)
    # water resting in its containers (object-object, not scored; realism + volume)
    sy.contact("bottle", "water", sy.fr(0, T_POUR1), pb[sy.fr(0, T_POUR1)], [0, 0, 1.0], 3.0, 0.0)
    sy.contact("cup", "water", sy.fr(T_POUR0 + FLIGHT, duration_s + 1), pcup[sy.fr(T_POUR0 + FLIGHT, duration_s + 1)],
               [0, 0, 1.0], 2.0, 0.0)
    if extra_contacts:
        _noise_contacts(sy, extra_contacts, seed)
    sy.policy_end_frame = max(0, sy.T - hz)
    return sy.build()


def _noise_contacts(sy: Synth, n: int, seed: int):
    """Many harmless records (sub-threshold forces, object-object pairs, adjacent-link touches) to mimic a real log's
    ~100k contact records for performance tests."""
    rng = np.random.default_rng(seed + 7)
    pairs = [("water", "table"), ("bottle", "water"), ("cup", "water"), ("chair", "floor"), ("table", "floor"),
             ("LeftHandIndex2", "LeftHandIndex3"), ("RightHandIndex2", "RightHandIndex3"),
             ("LeftHand", "LeftHandThumb1"), ("RightHand", "RightHandThumb1"), ("Hips", "Spine1"),
             ("LeftHandMiddle4", "table"), ("RightHandRing4", "cup"), ("RightArm", "Chest"), ("LeftArm", "Chest")]
    per = n // len(pairs) + 1
    for a, b in pairs:
        f = np.sort(rng.choice(sy.T, size=min(per, sy.T), replace=False))
        pts = rng.normal(0, 0.1, (len(f), 3)) + [0, 0.2, 0.8]
        sy.contact(a, b, f, pts, [0, 0, 1.0], rng.uniform(0.05, 0.4, len(f)), rng.uniform(0, 0.001, len(f)))
