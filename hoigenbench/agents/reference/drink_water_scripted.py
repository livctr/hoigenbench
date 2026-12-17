"""Scripted reference controller for drink_water (body v2), written against the public policy API only.

A validation tool: can body v2 (fitted hand, opposable thumb, tendon fingers, pads, stiffness/grip channels) do the
scenario's key steps? Everything comes from `info` / `obs`; a private copy of the scene (info["scene_xml_path"]) is
used for kinematics/IK only (never stepped).

Script (generator, one action per act() call):
  1. left hand: retract + rise above the table (fingers up), pre-grasp beside the bottle (palm facing it, thumb up,
     knuckle line ~15 deg off the bottle axis), approach until the palm touches, close thumb shape -> fingers (arm
     presses the palm 1.5 cm in) -> thumb, at grip effort 0.15; lift 4.5 cm; hold 5.5 s;
  2. set the bottle down (still grasped), slide it to the midline (the right hand cannot reach the cap at the
     bottle's start position);
  3. right hand: tripod pinch from above (posture from tests/test_hand_grasp.py) and twist strokes about the cap axis
     inside the IK-feasible azimuth window, stiffening R_arm; carry the cap to the table once it is free.
Status (2026-11-06, see the validation report): phase 1 works only at low grip effort and the grasp creeps
~1 deg/s; phase 2 does not turn the cap (pinch placement and a 25-45 deg twist window).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = math.radians


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def quat_wxyz_to_R(q) -> np.ndarray:
    return Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


# ---- kinematics on a private copy of the scene ----------------------------------------------------------------------
class Kin:
    def __init__(self, info: dict):
        self.m = mujoco.MjModel.from_xml_path(info["scene_xml_path"])
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.names = list(info["actuator_names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.lo, self.hi = np.asarray(info["actuator_ranges"], float).T
        self.qadr = np.full(len(self.names), -1)
        self.dadr = np.full(len(self.names), -1)
        self.jlo = np.full(len(self.names), -np.inf)
        self.jhi = np.full(len(self.names), np.inf)
        for i, n in enumerate(self.names):
            a = m.actuator(n)
            if a.trntype[0] == mujoco.mjtTrn.mjTRN_JOINT:
                j = a.trnid[0]
                self.qadr[i] = m.jnt_qposadr[j]
                self.dadr[i] = m.jnt_dofadr[j]
                if m.jnt_limited[j]:
                    self.jlo[i], self.jhi[i] = m.jnt_range[j]
        self.d.qpos[:] = m.key("init").qpos
        self.fk()

    def fk(self):
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def sync(self, mj_qpos):
        self.d.qpos[:] = mj_qpos
        self.fk()

    def set_joints(self, q: dict):
        for n, v in q.items():
            i = self.idx[n]
            if self.qadr[i] >= 0:
                self.d.qpos[self.qadr[i]] = v
        self.fk()

    def get(self, names):
        return np.array([self.d.qpos[self.qadr[self.idx[n]]] for n in names])

    def body(self, name):
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def point(self, body, local):
        p, R = self.body(body)
        return p + R @ np.asarray(local)

    def ik(self, tasks, joints, q_nom=None, w_nom=1e-2, iters=200, tol=1e-4, damping=1e-4, step=0.15):
        """tasks: list of (body, local_point, target_world, weight) position tasks and
        ("rot", body, R_target, weight) orientation tasks. Solves for `joints` (actuator names). Returns the
        residual norm of the weighted position errors."""
        m, d = self.m, self.d
        ids = np.array([self.idx[j] for j in joints])
        qa, da = self.qadr[ids], self.dadr[ids]
        lo = np.maximum(self.jlo[ids], self.lo[ids])
        hi = np.minimum(self.jhi[ids], self.hi[ids])
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        q_nom = None if q_nom is None else np.asarray(q_nom, float)
        err = np.inf
        for it in range(iters):
            rows, es = [], []
            for t in tasks:
                if t[0] == "rot":
                    _, body, Rt, w = t
                    b = m.body(body).id
                    R = d.xmat[b].reshape(3, 3)
                    e = Rot.from_matrix(Rt @ R.T).as_rotvec()
                    mujoco.mj_jacBody(m, d, None, jacr, b)
                    rows.append(w * jacr[:, da])
                    es.append(w * e)
                else:
                    body, loc, tgt, w = t
                    b = m.body(body).id
                    p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(loc)
                    e = np.asarray(tgt) - p
                    mujoco.mj_jac(m, d, jacp, None, p, b)
                    rows.append(w * jacp[:, da])
                    es.append(w * e)
            J = np.vstack(rows)
            e = np.concatenate(es)
            err = float(np.linalg.norm(e))
            if err < tol:
                break
            q = d.qpos[qa].copy()
            n = len(joints)
            H = J.T @ J + damping * np.eye(n)
            g = J.T @ e
            if q_nom is not None:
                H += w_nom * np.eye(n)
                g += w_nom * (q_nom - q)
            dq = np.linalg.solve(H, g)
            dq = np.clip(dq, -step, step)
            d.qpos[qa] = np.clip(q + dq, lo, hi)
            self.fk()
        return err


# ---- hand postures (generic names: the same sign convention on both sides) -----------------------------------------
FINGERS = ("index", "middle", "ring", "little")
THUMB = ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")


def thumb(*deg):
    return {f"thumb_{k}": D(v) for k, v in zip(THUMB, deg)}


def fingers(mcp_deg, curl, abd_deg=None):
    out = {}
    for f in FINGERS:
        out[f"{f}_mcp_flex"] = D(mcp_deg)
        out[f"{f}_curl"] = curl
        if abd_deg is not None:
            out[f"{f}_mcp_abd"] = D(abd_deg)
    return out


# cylindrical grasp (after tests/test_hand_grasp.py POWER)
CYL_OPEN = {**thumb(-30, -10, 0, 0, 0), **fingers(0, 0.0, 0)}
CYL_SHAPE = {**thumb(-30, 22, 24, -10, 0)}
CYL_MID = {**fingers(40, 1.0)}
CYL_FCLOSE = {**fingers(90, 2.9)}
CYL_CLOSE = {**thumb(-5, 35, 30, 20, 40)}
# grasp geometry in the LEFT hand frame (fingers +x, palm -z, thumb -y): cylinder axis point and direction
L_CYL_C = np.array([0.072, 0.0, -0.059])
L_CYL_AX = np.array([0.259, -0.966, 0.0]) / np.linalg.norm([0.259, -0.966, 0.0])   # maps to world up (thumb up)

# tripod pinch on the 15.2 mm cap (after tests/test_hand_grasp.py TRIPOD): RIGHT hand frame (fingers -x, palm -z,
# thumb -y), hand pointing down at the cap, cap centre (mid-skirt) at R_CAP_IN_HAND
DIP_FREE = 1 + 0.4 * 2 / 3
TRIPOD = {**thumb(24.3, 17.0, 50.1, -0.4, -19.9),
          "index_mcp_flex": D(55.7), "index_mcp_abd": D(-14.6), "index_curl": D(10.2) * DIP_FREE,
          "middle_mcp_flex": D(58.2), "middle_mcp_abd": D(1.0), "middle_curl": D(14.7) * DIP_FREE,
          "ring_mcp_flex": D(70), "little_mcp_flex": D(75), "ring_curl": 2.0, "little_curl": 2.0}
TRIPOD_OPEN = {**TRIPOD, "thumb_cmc_flex": TRIPOD["thumb_cmc_flex"] - D(20), "thumb_cmc_opp": TRIPOD["thumb_cmc_opp"] - D(10),
               "index_mcp_flex": TRIPOD["index_mcp_flex"] - D(20), "middle_mcp_flex": TRIPOD["middle_mcp_flex"] - D(20)}
SQUEEZE_KEYS = ("thumb_cmc_flex", "thumb_mcp_flex", "thumb_ip_flex", "index_mcp_flex", "middle_mcp_flex", "index_curl",
                "middle_curl")
R_CAP_IN_HAND = np.array([-0.102, -0.024, -0.077])

ARM = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
       "wrist_flex", "wrist_dev")
# Arm postures (rad) that Policy.solve plans from while an arm is still at its initial targets: the initial pose's arms
# before 2026-11-09. solve() seeds and regularises its IK from the commanded pose, so plans made from the rest pose
# depended on its arm angles; the 2026-11-09 rest pose (flatter resting fingers, the hands ~10 mm lower, the elbows
# ~3 deg straighter) moved every later solution ~1 deg (left reach: the bottle went over in 4 of 4 runs).
REST_NOM_ON = True
ARM_REST_NOM = {
    "L": {"L_clav_elev": 0.0, "L_clav_prot": 0.0, "L_shoulder_flex": 0.042796, "L_shoulder_abd": 0.287084,
          "L_shoulder_rot": 0.647115, "L_elbow_flex": 1.219444, "L_forearm_pron": 0.549742, "L_wrist_flex": -0.655537,
          "L_wrist_dev": 0.061665},
    "R": {"R_clav_elev": 0.0, "R_clav_prot": 0.0, "R_shoulder_flex": 0.032754, "R_shoulder_abd": 0.286932,
          "R_shoulder_rot": 0.632072, "R_elbow_flex": 1.245666, "R_forearm_pron": 0.562584, "R_wrist_flex": -0.629903,
          "R_wrist_dev": 0.084718},
}
STIFF =("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs")
GRIPS = ("R_thumb", "R_index", "R_middle", "R_ring", "R_little", "L_thumb", "L_index", "L_middle", "L_ring", "L_little")


def frame_from(a_h, n_h, a_w, n_w):
    """Rotation (world <- hand) mapping hand directions a_h -> a_w and n_h -> n_w (orthogonalised)."""
    def basis(a, n):
        a = a / np.linalg.norm(a)
        n = n - a * (a @ n)
        n /= np.linalg.norm(n)
        return np.c_[a, n, np.cross(a, n)]
    return basis(np.asarray(a_w, float), np.asarray(n_w, float)) @ basis(np.asarray(a_h, float), np.asarray(n_h, float)).T


C000 = {"set": "clinicians", "version": "v2", "id": "c000"}


def subject_of(info: dict) -> dict:
    """{"set", "version", "id"} of the scene's subject (info["constants"]["subject"]; c000 if absent)."""
    s = (info.get("constants") or {}).get("subject") or C000
    return {k: s.get(k) for k in ("set", "version", "id")}


def is_c000(info: dict) -> bool:
    """The controller's body-specific constants (rest postures, calibrated offsets) were measured on SOMA-X c000: other
    subjects (drink_water v2: SMPL-X neutral, 2026-11-13) plan from their own model instead."""
    return subject_of(info) == C000


SPINE1_MARGIN = math.radians(4.0)


def spine_lean(pol, s1: float, s2: float) -> dict:
    """Trunk lean targets {Spine1_flex: s1, Spine2_flex: s2} (rad) kept SPINE1_MARGIN inside Spine1's flexion range,
    the rest moved to Spine2 (same total trunk flexion). Spine1 starts at the seated pose's pelvic-tilt compensation:
    c000 ~5 deg, SMPL-X neutral 26 deg (2026-11-13), whose reach lean (+14 deg) would otherwise run into Spine1's
    40 deg limit and its end-range torque. A no-op for c000."""
    hi = float(pol.kin.jhi[pol.idx["Spine1_flex"]]) - SPINE1_MARGIN
    if s1 <= hi:
        return {"Spine1_flex": float(s1), "Spine2_flex": float(s2)}
    h2 = float(pol.kin.jhi[pol.idx["Spine2_flex"]]) - SPINE1_MARGIN
    return {"Spine1_flex": hi, "Spine2_flex": float(min(h2, s2 + (s1 - hi)))}


# ---- policy ---------------------------------------------------------------------------------------------------------
class Policy:
    def __init__(self, info: dict):
        self.info = info
        self.kin = Kin(info)
        self.c000 = is_c000(info)
        self.names = list(info["actuator_names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.lo, self.hi = np.asarray(info["actuator_ranges"], float).T
        self.tgt = np.asarray(info["init_targets"], float).copy()
        self.stiff = np.ones(6)
        self.grip = np.ones(10)
        self.links = list(info["link_names"])
        self.objs = list(info["object_names"])
        self.C = info["constants"]
        self.hz = float(info["control_hz"])
        self.phase = "start"
        self.log = []
        self.obs = None
        self.grasp_z = 0.055
        self.grip_close = 0.15
        self.press = 0.015
        self.hold_s = 6.0
        self.lift_hold_s = 5.5
        self.bottle_goal = np.array([-0.06, 0.10])
        self.cap_goal = np.array([0.08, 0.30])
        self.do_right = True
        self.pinch_beta = D(30)
        self.n_strokes = 4
        self.squeeze_margin = 0.12
        self.pinch_grip = 1.0
        self.twist_stiff = 1.5
        self.twist_s = 1.6
        self.grip_hold = 0.2
        self.script = self.run()

    # -- helpers
    def action(self):
        return {"targets": self.tgt.copy(), "stiffness": self.stiff.copy(), "grip": self.grip.copy()}

    def vec(self, goal: dict, side: str | None = None):
        v = self.tgt.copy()
        for k, x in goal.items():
            n = f"{side}_{k}" if side else k
            i = self.idx[n]
            v[i] = np.clip(x, self.lo[i], self.hi[i])
        return v

    def move(self, goal, T, side=None, until=None, stiff=None, grip=None):
        """Min-jerk from the current targets to goal (dict, optionally side-prefixed, or full vector) over T s."""
        start = self.tgt.copy()
        g = self.vec(goal, side) if isinstance(goal, dict) else np.asarray(goal, float)
        s0, g0 = self.stiff.copy(), self.grip.copy()
        s1 = s0 if stiff is None else self.chan(stiff, STIFF, s0)
        g1 = g0 if grip is None else self.chan(grip, GRIPS, g0)
        n = max(1, int(round(T * self.hz)))
        for k in range(1, n + 1):
            s = minjerk(k / n)
            self.tgt = start + s * (g - start)
            self.stiff = s0 + s * (s1 - s0)
            self.grip = g0 + s * (g1 - g0)
            yield self.action()
            if until is not None and until():
                return True
        return False

    def hold(self, T, until=None):
        n = max(1, int(round(T * self.hz)))
        for _ in range(n):
            yield self.action()
            if until is not None and until():
                return True
        return False

    @staticmethod
    def chan(d, names, base):
        v = base.copy()
        for k, x in d.items():
            v[names.index(k)] = x
        return v

    def lp(self, name):
        return self.obs["link_pos"][self.links.index(name)]

    def op(self, name):
        return self.obs["obj_pos"][self.objs.index(name)], quat_wxyz_to_R(self.obs["obj_quat"][self.objs.index(name)])

    def force(self, a, b):
        f = 0.0
        for c in self.obs["contacts"]:
            if (c["a"] == a and c["b"] == b) or (c["a"] == b and c["b"] == a):
                f += c["force"]
        return f

    def hand_forces(self, side, obj):
        S = "Left" if side == "L" else "Right"
        out = {}
        for c in self.obs["contacts"]:
            for x, y in ((c["a"], c["b"]), (c["b"], c["a"])):
                if y == obj and x.startswith(S + "Hand"):
                    out[x] = out.get(x, 0.0) + c["force"]
        return out

    def solve(self, side, tasks, extra_joints=(), q_nom_w=1e-3):
        """IK for side's arm (+ extra joints) from the commanded pose; returns {joint: value}."""
        k = self.kin
        k.sync(self.obs["mj_qpos"])
        joints = [f"{side}_{j}" for j in ARM] + list(extra_joints)
        cmd = {n: self.tgt[self.idx[n]] for n in self.names if k.qadr[self.idx[n]] >= 0}
        rest = ARM_REST_NOM.get(side) if (REST_NOM_ON and getattr(self, "c000", True)) else None   # c000's rest arm
        if rest and all(abs(float(self.tgt[self.idx[n]]) - float(self.info["init_targets"][self.idx[n]])) < 1e-9
                        for n in rest):
            cmd.update(rest)            # the arm at its initial targets: plan from the fixed rest posture (ARM_REST_NOM)
        k.set_joints(cmd)
        q_nom = k.get(joints)
        err = k.ik(tasks, joints, q_nom=q_nom, w_nom=q_nom_w, iters=300)
        self.log.append((self.obs["t"], "ik", side, round(err, 4)))
        return dict(zip(joints, k.get(joints))), err

    def act(self, obs: dict):
        self.obs = obs
        try:
            return next(self.script)
        except StopIteration:
            return None

    # -- the script
    def run(self):
        yield from self.left_grasp()
        yield from self.left_carry()
        if self.do_right:
            yield from self.right_unscrew()
        self.phase = "hold"
        yield from self.hold(self.hold_s)

    def left_carry(self):
        """Hold the bottle up for lift_hold_s, set it down again (still grasped) and slide it on the table towards the
        midline, where the right hand can reach the cap. While it carries the bottle's weight the grasp creeps
        ~1 deg/s (see the report), so the bottle rests on the table for the unscrewing."""
        z_T = self.C["table"]["z_top"]
        self.phase = "L_hold_up"
        yield from self.hold(self.lift_hold_s)
        self.phase = "L_lower"
        bp, _ = self.op("bottle")
        p = self.lp("LeftHand").copy()
        Rh = quat_wxyz_to_R(self.obs["link_quat"][self.links.index("LeftHand")])
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), p + [0, 0, z_T - bp[2] - 0.006], 1.0),
                                  ("rot", "LeftHand", Rh, 0.3)])
        yield from self.move(sol, 1.5, until=lambda: self.force("bottle", "table") > 1.5)
        yield from self.hold(0.3)
        self.phase = "L_slide"
        bp, _ = self.op("bottle")
        p = self.lp("LeftHand").copy()
        d = np.r_[self.bottle_goal - bp[:2], -0.004]
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), p + d, 1.0), ("rot", "LeftHand", Rh, 0.3)])
        yield from self.move(sol, 3.0)
        yield from self.hold(0.5)

    # -- right hand: tripod pinch and twist strokes
    def cap_frame(self):
        cp, cR = self.op("cap")
        return cp + cR @ np.array([0, 0, 0.009]), cR

    def pinch_target(self, az, beta, lift=0.0):
        c, cR = self.cap_frame()
        Rh = cR @ Rot.from_rotvec([0, 0, az]).as_matrix() @ Rot.from_rotvec([0, beta, 0]).as_matrix()
        return c - Rh @ R_CAP_IN_HAND + cR[:, 2] * lift, Rh

    def pinch_ik(self, az, beta, lift=0.0, warm=None):
        k = self.kin
        joints = [f"R_{j}" for j in ARM]
        if warm is not None:
            k.d.qpos[:] = warm
            k.fk()
        p, Rh = self.pinch_target(az, beta, lift)
        err = k.ik([("RightHand", (0, 0, 0), p, 1.0), ("rot", "RightHand", Rh, 0.3)], joints, q_nom=k.get(joints),
                   w_nom=1e-4, iters=300)
        return err, dict(zip(joints, k.get(joints))), k.d.qpos.copy()

    def twist_window(self, betas, tol=0.006):
        """Widest contiguous window of feasible hand azimuths about the cap axis (5 deg steps) over the pinch tilts
        `betas`: (beta, most-CW azimuth, most-CCW azimuth) or None."""
        k = self.kin
        k.sync(self.obs["mj_qpos"])
        cmd = {n: self.tgt[self.idx[n]] for n in self.names if k.qadr[self.idx[n]] >= 0}
        k.set_joints(cmd)
        q0 = k.d.qpos.copy()
        best = None
        for beta in betas:
            seed = None
            for a in range(-180, 180, 10):
                err, _, q = self.pinch_ik(D(a), beta, warm=q0)
                if err < tol:
                    seed = (a, q)
                    break
            if seed is None:
                continue
            ends = []
            for sgn in (+1, -1):
                a, q = seed
                while abs(a - seed[0]) < 300:
                    err, _, q2 = self.pinch_ik(D(a + 5 * sgn), beta, warm=q)
                    if err > tol:
                        break
                    a, q = a + 5 * sgn, q2
                ends.append(a)
            if best is None or ends[0] - ends[1] > best[2] - best[1]:
                best = (beta, ends[1], ends[0])
        self.log.append((self.obs["t"], "twist_window", best))
        return None if best is None else (best[0], D(best[1]), D(best[2]))

    def rvec(self, d):
        return {f"R_{k}": v for k, v in d.items()}

    def right_unscrew(self):
        z_T = self.C["table"]["z_top"]
        beta = self.pinch_beta
        # 1. rise: retract and up, fingers up
        self.phase = "R_rise"
        sol, _ = self.solve("R", [("RightHand", (0, 0, 0), np.array([0.21, -0.20, z_T + 0.12]), 1.0),
                                  ("rot", "RightHand", frame_from([-1, 0, 0], [0, 0, -1], [-0.1, 0.35, 0.93], [-1, 0, 0]),
                                   0.2)])
        yield from self.move({**sol, **self.rvec(fingers(30, 1.2))}, 1.4)
        win = self.twist_window([D(b) for b in (0, 30)])
        if win is None:
            self.phase = "R_unreachable"
            return
        beta, a_cw, a_ccw = win
        a_cw += D(3)
        a_ccw -= D(3)
        squeeze = dict(TRIPOD)
        for kk in SQUEEZE_KEYS:
            squeeze[kk] += self.squeeze_margin
        for stroke in range(self.n_strokes):
            if self.obs["extra"].get("cap_thread_engaged", 1.0) < 0.5:
                break
            # 2. above the cap at the CW end, hand open; lower; pinch; squeeze
            self.phase = f"R_pre{stroke}"
            k = self.kin
            k.sync(self.obs["mj_qpos"])
            k.set_joints({n: self.tgt[self.idx[n]] for n in self.names if k.qadr[self.idx[n]] >= 0})
            _, sol_hi, qw = self.pinch_ik(a_cw, beta, lift=0.03)
            _, sol_lo, _ = self.pinch_ik(a_cw, beta, lift=0.0, warm=qw)
            T = 1.5 if stroke == 0 else 0.8
            yield from self.move({**sol_hi, **self.rvec(TRIPOD_OPEN)}, T, grip={"R_thumb": 1, "R_index": 1, "R_middle": 1})
            yield from self.move(sol_lo, 0.6)
            self.phase = f"R_pinch{stroke}"
            yield from self.move(self.rvec(TRIPOD), 0.5)
            yield from self.move(self.rvec(squeeze), 0.4, stiff={"R_arm": self.twist_stiff},
                                 grip={"R_thumb": self.pinch_grip, "R_index": self.pinch_grip, "R_middle": self.pinch_grip})
            yield from self.hold(0.2)
            # 3. twist CCW (unscrew) about the cap axis, mostly forearm rotation
            self.phase = f"R_twist{stroke}"
            k.sync(self.obs["mj_qpos"])
            k.set_joints({n: self.tgt[self.idx[n]] for n in self.names if k.qadr[self.idx[n]] >= 0})
            qw = k.d.qpos.copy()
            n_wp = 8
            wps = []
            c0, cR0 = self.cap_frame()
            for i in range(1, n_wp + 1):
                a = a_cw + (a_ccw - a_cw) * i / n_wp
                _, sol, qw = self.pinch_ik(a, beta, lift=0.0, warm=qw)
                wps.append(sol)
            for sol in wps:
                yield from self.move(sol, self.twist_s / n_wp)
                if self.obs["extra"].get("cap_thread_engaged", 1.0) < 0.5:
                    break
            yield from self.hold(0.15)
            if self.obs["extra"].get("cap_thread_engaged", 1.0) < 0.5:
                self.phase = "R_cap_free"
                yield from self.carry_cap(squeeze)
                return
            # 4. release: open the fingers, lift off, relax the arm
            self.phase = f"R_release{stroke}"
            yield from self.move(self.rvec(TRIPOD_OPEN), 0.35, stiff={"R_arm": 1.0}, grip={"R_thumb": 1, "R_index": 1, "R_middle": 1})
        self.phase = "R_done"

    def carry_cap(self, squeeze):
        z_T = self.C["table"]["z_top"]
        self.phase = "R_cap_lift"
        p = self.lp("RightHand").copy()
        Rh = quat_wxyz_to_R(self.obs["link_quat"][self.links.index("RightHand")])
        sol, _ = self.solve("R", [("RightHand", (0, 0, 0), p + [0, 0, 0.04], 1.0), ("rot", "RightHand", Rh, 0.3)])
        yield from self.move(sol, 1.0, stiff={"R_arm": 1.0})
        self.phase = "R_cap_carry"
        cp, _ = self.op("cap")
        goal = np.r_[self.cap_goal, z_T + 0.04]
        sol, _ = self.solve("R", [("RightHand", (0, 0, 0), p + [0, 0, 0.04] + (goal - cp), 1.0),
                                  ("rot", "RightHand", Rh, 0.3)])
        yield from self.move(sol, 1.5)
        self.phase = "R_cap_lower"
        cp, _ = self.op("cap")
        p = self.lp("RightHand").copy()
        sol, _ = self.solve("R", [("RightHand", (0, 0, 0), p + [0, 0, z_T - cp[2] - 0.003], 1.0),
                                  ("rot", "RightHand", Rh, 0.3)])
        yield from self.move(sol, 1.2, until=lambda: self.force("cap", "table") > 0.02)
        self.phase = "R_cap_release"
        yield from self.move(self.rvec(TRIPOD_OPEN), 0.4, grip={"R_thumb": 1, "R_index": 1, "R_middle": 1})
        p = self.lp("RightHand").copy()
        sol, _ = self.solve("R", [("RightHand", (0, 0, 0), p + [0, 0, 0.06], 1.0), ("rot", "RightHand", Rh, 0.3)])
        yield from self.move(sol, 1.0)

    def left_grasp(self):
        C = self.C
        z_T = C["table"]["z_top"]
        lean = {"Spine1_flex": self.tgt[self.idx["Spine1_flex"]] + 0.15, "Spine2_flex": 0.08}
        # 1. retract and rise: wrist up and back, fingers up, palm medial; lean forward a little
        self.phase = "L_rise"
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), np.array([-0.21, -0.20, z_T + 0.10]), 1.0),
                                  ("rot", "LeftHand", frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0]),
                                   0.2)])
        yield from self.move({**sol, **lean, **{f"L_{k}": v for k, v in fingers(30, 1.2).items()}}, 1.4)
        # 2. pre-grasp: grasp orientation, offset from the bottle along -palm normal, above
        bp, bR = self.op("bottle")
        az = D(25)
        n_w = np.array([math.cos(az), math.sin(az), 0.0])
        Rg = frame_from(L_CYL_AX, [0, 0, -1], [0, 0, 1], n_w)
        c_w = bp + np.array([0, 0, self.grasp_z])
        self.grasp_c, self.grasp_R, self.grasp_n = c_w, Rg, n_w

        def wrist_at(off):
            return c_w + off - Rg @ L_CYL_C
        self.phase = "L_pre"
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), wrist_at(-0.07 * n_w + [0, 0, 0.06]), 1.0),
                                  ("rot", "LeftHand", Rg, 0.3)])
        yield from self.move({**sol, **{f"L_{k}": v for k, v in CYL_OPEN.items()}}, 1.4)
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), wrist_at(-0.07 * n_w), 1.0), ("rot", "LeftHand", Rg, 0.3)])
        yield from self.move(sol, 0.8)
        # 3. approach until the palm touches
        self.phase = "L_approach"
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), wrist_at(0.012 * n_w), 1.0), ("rot", "LeftHand", Rg, 0.3)])
        palm = lambda: self.hand_forces("L", "bottle").get("LeftHand", 0) > 0.5
        yield from self.move(sol, 1.2, until=palm)
        yield from self.hold(0.2)
        # 4. close: thumb shape, fingers (the arm presses the palm in), thumb
        self.phase = "L_close"
        p_now = self.lp("LeftHand").copy()
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), p_now + self.press * n_w, 1.0), ("rot", "LeftHand", Rg, 0.3)])
        yield from self.move(CYL_SHAPE, 0.4, side="L", grip={k: self.grip_close for k in GRIPS[5:]})
        yield from self.move({**sol, **{f"L_{k}": v for k, v in CYL_MID.items()}}, 0.5)
        yield from self.move(CYL_FCLOSE, 0.6, side="L")
        yield from self.move(CYL_CLOSE, 0.6, side="L")
        yield from self.move({}, 0.4, grip={k: self.grip_hold for k in GRIPS[5:]})
        yield from self.hold(0.3)
        # 5. lift
        self.phase = "L_lift"
        p, R = self.kin.body("LeftHand")
        self.kin.sync(self.obs["mj_qpos"])
        p = self.lp("LeftHand").copy()
        Rh = quat_wxyz_to_R(self.obs["link_quat"][self.links.index("LeftHand")])
        sol, _ = self.solve("L", [("LeftHand", (0, 0, 0), p + [0, 0, 0.045], 1.0), ("rot", "LeftHand", Rh, 0.3)])
        yield from self.move(sol, 1.5)
