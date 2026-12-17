"""Synthetic tv_remote logs for rubric tests, built directly as hoigenbench.log.Log objects (no simulator).

    log = tv_null_log()                     # hands rest on the thighs, nothing moves, the TV stays off
    log = tv_remote_log()                   # a scripted ideal attempt: reach, grasp, lift, aim, one thumb press (the TV
                                            # comes on), set down, release, hand home
    log = tv_remote_log(presser="table")    # targeted failures and fakes: see the keyword arguments

Kinematics as tests/fixtures/synth.py (SOMA-X link names, min-jerk keyframe tracks, the hand rigidly attached to the
remote while it holds it). The scene numbers follow tasks/tv_remote/task.yaml and the builders (remote 170 x 47 x 22 mm
lying at [0.12, 0.17] with yaw 180 deg, power button 25 mm behind the front, TV receiver at (0, 2.0975, 0.7226)).
The logged mechanism state (extra/remote_button_depth, _closed, remote_presses, tv_on, tv_toggles) follows the
builders' rules: a press = a closure past the contact point; the TV toggles at a press when the remote's front axis
is within 30 deg of the receiver line and the IR window is not below the table top. `force_tv_on=True` makes the TV
come on at the first press whatever the geometry (a broken or tampered mechanism: the rubric must not trust it).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S

from .synth import HZ, I4, LINKS, PARENTS, Synth, frame_q, minjerk, track

DEG = np.pi / 180
OBJECTS = ["remote", "tv"]
ENTITIES = LINKS + ["remote", "remote_button", "tv", "table", "chair", "floor"]
L_, W_, H_ = 0.170, 0.047, 0.022
BTN = np.array([0.060, 0.0, 0.0235])          # button top centre at rest (remote frame)
IR_O = np.array([0.085, 0.0, 0.011])
TRAVEL, S2, S_REL = 0.0011, 0.000946, 0.00044
Z_T = 0.74
FOOT = 0.0005
R0_XY = (0.12, 0.17)
TV_POS = np.array([0.0, 2.10, 0.0])
RX_LOCAL = np.array([0.0, -0.0025, 0.7225525])
RX = TV_POS + RX_LOCAL


def tv_constants() -> dict:
    return {
        "task": "tv_remote",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40,
                  "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
        "objects": {
            "remote": {"entity": "remote", "kind": "remote", "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
                       "length": L_, "width": W_, "height": H_, "edge_radius": 0.007, "mass": 0.09,
                       "foot_proud": FOOT,
                       "button": {"entity": "remote_button", "centre": BTN.tolist(), "radius": 0.005,
                                  "proud": 0.0015, "travel": TRAVEL, "S1": 0.000605, "S2": S2, "release": S_REL,
                                  "F0": 0.3, "F1": 1.8, "F2": 0.9, "F3": 2.5, "k1": 2479.3,
                                  "joint": "remote_button_slide"},
                       "ir": {"origin": IR_O.tolist(), "axis": [1.0, 0.0, 0.0], "site": "remote_ir_emitter"},
                       "parts": ["remote_button"]},
            "tv": {"entity": "tv", "kind": "tv", "diagonal_m": 1.397,
                   "screen": {"centre": [0, 0, 1.07], "width": 1.218, "height": 0.685, "normal": [0, -1, 0]},
                   "receiver": {"point": RX_LOCAL.tolist(), "normal": [0.0, -1.0, 0.0], "point_world": RX.tolist(),
                                "normal_world": [0.0, -1.0, 0.0], "site": "tv_ir_receiver"},
                   "cone_deg": 30.0, "rx_cone_deg": 30.0, "range_m": 7.0, "line_of_sight": True, "remote": "remote",
                   "start_on": False},
        },
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }


def qz(a):
    return S.qaxis([0.0, 0.0, 1.0], a)


def aim_quat(p, off_yaw=0.0):
    """Remote quaternion at position p whose front axis points at the TV receiver (turned off_yaw about z)."""
    v = RX - (np.asarray(p) + IR_O[2] * np.array([0, 0, 1.0]))
    yaw = math.atan2(v[1], v[0]) + off_yaw
    pitch = math.atan2(-v[2], math.hypot(v[0], v[1]))
    return S.qmul(qz(yaw), S.qaxis([0.0, 1.0, 0.0], pitch))


class TVSynth(Synth):
    """Synth with the tv_remote objects and entities, no particles, and the logged mechanism state (extra/*)."""

    def __init__(self, duration_s: float, hz: int = HZ):
        self.hz = hz
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.C = tv_constants()
        L = len(LINKS)
        self.link_pos = np.zeros((self.T, L, 3))
        self.link_quat = np.tile(I4, (self.T, L, 1))
        self.obj_pos = np.zeros((self.T, len(OBJECTS), 3))
        self.obj_quat = np.tile(I4, (self.T, len(OBJECTS), 1))
        self.root_pos = np.zeros((self.T, 3))
        self.root_quat = np.tile(I4, (self.T, 1))
        self._rec = []
        self.policy_end_frame = self.T - hz
        self.extra = {k: np.zeros(self.T) for k in ("remote_button_depth", "remote_button_closed", "remote_presses",
                                                     "tv_on", "tv_toggles")}
        self._rest_body()

    def oi(self, name):
        return OBJECTS.index(name)

    def contact(self, a, b, frames, points, normals, force=5.0, depth=0.0005):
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

    def rpt(self, frames, local):
        """World points of a remote-frame point at frames."""
        p, q = self.obj("remote")
        return p[frames] + S.qrot(q[frames], np.broadcast_to(np.asarray(local, float), (len(frames), 3)))

    def rcontact(self, link, ent, frames, local, force=2.0):
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        p, q = self.obj("remote")
        c = np.array([0.0, 0.0, H_ / 2])
        nl = c - np.asarray(local, float)
        nl /= max(np.linalg.norm(nl), 1e-9)
        self.contact(link, ent, frames, self.rpt(frames, local), S.qrot(q[frames], np.broadcast_to(nl, (len(frames), 3))),
                     force)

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
            "t": self.t.astype(np.float64), "qpos": np.zeros((self.T, J), np.float32),
            "root_pos": self.root_pos.astype(np.float32), "root_quat": self.root_quat.astype(np.float32),
            "link_pos": self.link_pos.astype(np.float32), "link_quat": self.link_quat.astype(np.float32),
            "obj_pos": self.obj_pos.astype(np.float32), "obj_quat": self.obj_quat.astype(np.float32),
            "contact_frame": cols[0].astype(np.int32), "contact_a": cols[1].astype(np.int16),
            "contact_b": cols[2].astype(np.int16), "contact_force": cols[3].astype(np.float32),
            "contact_point": cols[4].astype(np.float32), "contact_normal": cols[5].astype(np.float32),
            "contact_depth": cols[6].astype(np.float32),
        }
        for k, v in self.extra.items():
            arrays[f"extra/{k}"] = v.astype(np.float64)
        meta = {
            "control_hz": self.hz, "joint_names": [f"{l}_{a}" for l in LINKS[1:] for a in "xyz"],
            "joint_ranges": [[-2.0, 2.0]] * J, "link_names": LINKS, "link_parents": PARENTS,
            "object_names": OBJECTS, "entity_names": ENTITIES, "particle_entity": None,
            "policy_end_frame": int(self.policy_end_frame), "n_frames": self.T, "wall_time_s": 1.0,
            "realtime_factor": 1.0, "subject": dict(self.C["subject"]), "error": None,
        }
        return Log(arrays, meta, self.C)


def _body_contacts(sy: TVSynth, rest: dict):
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
        f = np.flatnonzero(rest[side])
        hp = sy.link_pos[f, sy.li(f"{s}Hand")]
        sy.contact(f"{s}Hand", f"{s}Leg", f, hp - [0, 0, 0.02], [0, 0, -1.0], 4.0, 0.001)


def _remote_on_table(sy: TVSynth, frames, face_down=False):
    frames = np.asarray(frames, dtype=np.int64)
    if frames.size == 0:
        return
    if face_down:
        return
    for sx in (1, -1):
        for sy_ in (1, -1):
            loc = [sx * (L_ / 2 - 0.012), sy_ * (W_ / 2 - 0.009), -FOOT]
            sy.contact("remote", "table", frames, sy.rpt(frames, loc), [0, 0, -1.0], 0.22)


def tv_null_log(duration_s: float = 10.0) -> Log:
    """Hands rest on the thighs, the remote lies on the table, the TV stays off."""
    sy = TVSynth(duration_s)
    sy.set_obj("remote", [R0_XY[0], R0_XY[1], Z_T + FOOT], qz(np.pi))
    sy.set_obj("tv", TV_POS, I4)
    allf = np.arange(sy.T)
    _body_contacts(sy, {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    _remote_on_table(sy, allf)
    return sy.build()


# grip: hand origin and contact points in the remote frame (right hand)
GRIP_HAND = np.array([-0.035, -0.050, 0.030])
GRIP_Q = frame_q([0, 1, 0], [1, 0, 0])            # hand relative to the remote (descriptive)
THUMB_TOP = np.array([0.040, 0.000, H_])
FINGERS = {"RightHandIndex3": [-0.005, 0.0235, 0.006], "RightHandMiddle3": [-0.025, 0.0235, 0.004],
           "RightHandRing3": [-0.045, 0.018, 0.0], "RightHand": [-0.045, -0.0235, 0.011]}


def tv_remote_log(*, presser: str = "thumb", n_presses: int = 1, aim_off_deg: float = 0.0, force_tv_on: bool = False,
                  press_force: float = 3.0, knock: bool = False, never_lifted: bool = False, flick: bool = False,
                  return_home: bool = True, slow: float = 1.0, left_moves: float = 0.0, set_xy=(0.13, 0.18),
                  duration_s: float = 12.0) -> Log:
    """A scripted attempt at tv_remote. Default = the ideal performance. Keywords:
    presser: "thumb" (R thumb tip), "index" (R index tip), "left_thumb" (the other hand presses while the right holds
      it aimed), "table" (the remote is flipped and pushed face down onto the table: the table presses the button);
    n_presses: presses at 0.35 s intervals (mashing: each valid one toggles the TV);
    aim_off_deg: the aim pose turned this far (yaw) off the receiver line;
    force_tv_on: the TV comes on at the first press whatever the geometry (a broken mechanism, for the fakes);
    press_force: peak thumb force on the button (N); knock: the hand slides the remote across the table instead of
      grasping it, then presses it where it lies; never_lifted: a proper grasp, but the remote is turned on the table to
      point at the TV and pressed there; flick: the palm knocks the remote into the air (no grasp) and it lands;
    return_home=False: the hand stays where it released the remote; slow: time scale of the whole action;
    left_moves: the left wrist rises this far (m) during the press; set_xy: where the remote is set down."""
    k = float(slow)
    dur = max(duration_s, 12.0 * k + 2.0) if k > 1 else duration_s
    sy = TVSynth(dur)
    t, hz = sy.t, sy.hz
    sy.set_obj("tv", TV_POS, I4)
    q0 = qz(np.pi)
    P0 = np.array([R0_XY[0], R0_XY[1], Z_T + FOOT])
    P_AIM = np.array([0.15, 0.05, 0.92])
    Q_AIM = aim_quat(P_AIM, aim_off_deg * DEG)
    P_SET = np.array([set_xy[0], set_xy[1], Z_T + FOOT])
    T_REACH, T_GRIP, T_LIFT, T_AIMED = 1.0 * k, 2.2 * k, 2.6 * k, 3.6 * k
    T_PRESS = 4.2 * k
    T_LOWER = T_PRESS + 0.35 * max(n_presses, 1) + 0.3 * k
    T_SET, T_REL, T_HOME = T_LOWER + 1.1 * k, T_LOWER + 1.4 * k, T_LOWER + 2.9 * k

    # ---------------- remote trajectory ----------------
    if never_lifted or knock:
        yaw_aim = math.atan2(RX[1] - P0[1], RX[0] - P0[0]) + aim_off_deg * DEG
        P_END = P0 + ([0.0, 0.0, 0.0] if never_lifted else [-0.10, 0.02, 0.0])
        keys = [(0, P0, q0), (T_LIFT, P0, q0), (T_AIMED, P_END, qz(yaw_aim) if never_lifted else q0)]
        pr, qr = track(t, keys)
    elif flick:
        keys = [(0, P0, q0), (T_GRIP, P0, q0), (T_GRIP + 0.25, P0 + [0.0, 0.0, 0.06], S.qmul(q0, S.qaxis([1, 0, 0], 0.6))),
                (T_GRIP + 0.5, P0 + [0.02, 0.01, 0.0], q0)]
        pr, qr = track(t, keys)
    else:
        keys = [(0, P0, q0), (T_LIFT, P0, q0), (T_AIMED, P_AIM, Q_AIM), (T_LOWER, P_AIM, Q_AIM),
                (T_SET, P_SET, q0)]
        pr, qr = track(t, keys)
        if presser == "table":                         # flipped face down and pushed onto the table for the press
            qd = S.qmul(qz(np.pi / 2), S.qaxis([1, 0, 0], np.pi))
            pd = np.array([0.15, 0.15, Z_T + H_ + 0.0015 - TRAVEL])
            keys = [(0, P0, q0), (T_LIFT, P0, q0), (T_AIMED, P_AIM, Q_AIM), (T_PRESS - 0.4, P_AIM, Q_AIM),
                    (T_PRESS, pd, qd), (T_PRESS + 0.5, pd, qd), (T_LOWER, P_AIM, Q_AIM), (T_SET, P_SET, q0)]
            pr, qr = track(t, keys)
    sy.set_obj("remote", pr, qr)
    pr, qr = sy.obj("remote")

    # ---------------- right hand ----------------
    hr0, hq0 = sy.HAND_REST["R"], sy.HAND_REST_Q["R"]
    f_grip, f_rel = sy.fr(T_GRIP, T_GRIP + 0.01)[0], sy.fr(T_REL, T_REL + 0.01)[0]
    hold = sy.fr(T_GRIP, T_REL)
    gp = pr + S.qrot(qr, np.broadcast_to(GRIP_HAND, pr.shape))
    gq = S.qmul(qr, np.broadcast_to(GRIP_Q, qr.shape))
    hp, hq = np.tile(hr0, (sy.T, 1)), np.tile(hq0, (sy.T, 1))
    a0 = sy.fr(T_REACH, T_GRIP)
    u = minjerk((t[a0] - T_REACH) / (T_GRIP - T_REACH))[:, None]
    via = 0.5 * (hr0 + gp[f_grip]) + [0, 0, 0.12]
    hp[a0] = (1 - u) ** 2 * hr0 + 2 * (1 - u) * u * via + u ** 2 * gp[f_grip]
    hq[a0] = S.qslerp(hq0, gq[f_grip], u[:, 0])
    if flick:
        hold = sy.fr(T_GRIP, T_GRIP + 0.1)
        hp[sy.fr(T_GRIP, sy.t[-1] + 1)] = gp[f_grip]
        hq[sy.fr(T_GRIP, sy.t[-1] + 1)] = gq[f_grip]
        f_rel = hold[-1] + 1
    else:
        hp[hold], hq[hold] = gp[hold], gq[hold]
    after = sy.fr(t[f_rel], t[-1] + 1)
    if return_home and not flick:
        b0 = sy.fr(T_REL, T_HOME)
        u = minjerk((t[b0] - T_REL) / (T_HOME - T_REL))[:, None]
        via = 0.5 * (gp[f_rel] + hr0) + [0, 0, 0.10]
        hp[b0] = (1 - u) ** 2 * gp[f_rel] + 2 * (1 - u) * u * via + u ** 2 * hr0
        hq[b0] = S.qslerp(gq[f_rel], hq0, u[:, 0])
        hp[t >= T_HOME], hq[t >= T_HOME] = hr0, hq0
    else:
        hp[after], hq[after] = hp[f_rel - 1], hq[f_rel - 1]
    sy.set_hand("R", hp, hq)

    # ---------------- left hand ----------------
    lp, lq = np.tile(sy.HAND_REST["L"], (sy.T, 1)), np.tile(sy.HAND_REST_Q["L"], (sy.T, 1))
    btn_w = sy.rpt(np.arange(sy.T), BTN)
    if presser == "left_thumb":
        side = btn_w + [-0.09, -0.02, 0.03]
        keys = [(0, lp[0], lq[0]), (T_PRESS - 0.8, lp[0], lq[0]), (T_PRESS - 0.05, side[sy.fr(T_PRESS, T_PRESS + .01)[0]], lq[0]),
                (T_PRESS + 0.5, side[sy.fr(T_PRESS, T_PRESS + .01)[0]], lq[0]), (T_LOWER + 0.6, lp[0], lq[0])]
        lp, lq = track(t, keys)
    if left_moves > 0:
        m = (t >= T_PRESS - 0.6) & (t < T_PRESS + 0.8)
        lp[m, 2] += left_moves * np.sin(np.pi * (t[m] - (T_PRESS - 0.6)) / 1.4)
    sy.set_hand("L", lp, lq)

    # ---------------- contacts ----------------
    rest_r = np.zeros(sy.T, bool)
    rest_r[: sy.fr(0, T_REACH)[-1] + 1] = True
    if return_home and not flick:
        rest_r[t >= T_HOME] = True
    rest_l = np.ones(sy.T, bool)
    if presser == "left_thumb" or left_moves > 0:
        rest_l[(t >= T_PRESS - 0.8) & (t < T_LOWER + 0.6)] = False
    _body_contacts(sy, {"L": rest_l, "R": rest_r})

    # remote on the table / in the hand
    if never_lifted or knock:
        on = np.arange(sy.T)
    elif flick:
        on = np.flatnonzero((t < T_GRIP + 0.05) | (t >= T_GRIP + 0.5))
    else:
        on = np.flatnonzero((t < T_LIFT + 0.05) | (t >= T_SET))
    _remote_on_table(sy, on)

    # press schedule
    starts = [T_PRESS + 0.35 * j for j in range(max(n_presses, 0))]
    if knock:
        starts = [T_AIMED + 0.3]
    depth = np.zeros(sy.T)
    for ts in starts:
        m = (t >= ts) & (t < ts + 0.25)
        depth[m] = np.maximum(depth[m], TRAVEL * np.sin(np.pi * (t[m] - ts) / 0.25) * 1.1)
    depth = np.minimum(depth, TRAVEL)
    if flick:
        depth[:] = 0.0
    sy.extra["remote_button_depth"] = depth
    closed, npress, presses_f = np.zeros(sy.T), np.zeros(sy.T), []
    c = False
    for f in range(sy.T):
        if not c and depth[f] >= S2:
            c = True
            presses_f.append(f)
        elif c and depth[f] < S_REL:
            c = False
        closed[f] = c
        npress[f] = len(presses_f)
    sy.extra["remote_button_closed"], sy.extra["remote_presses"] = closed, npress

    # who presses: contacts on the button around each press
    press_frames = np.flatnonzero(depth > 1e-6)
    if knock:
        grip_links = {"RightHand": [-0.02, -0.0235, 0.011], "RightHandIndex3": [0.02, -0.0235, 0.011]}
        push = sy.fr(T_GRIP, T_AIMED)
        for l, loc in grip_links.items():
            sy.rcontact(l, "remote", push, loc, 3.0)
        frames_btn = np.flatnonzero((t >= T_AIMED + 0.2) & (t < T_AIMED + 0.6))
        sy.contact("RightHandThumb3", "remote_button", frames_btn, sy.rpt(frames_btn, BTN), [0, 0, -1.0], press_force)
    elif flick:
        sy.rcontact("RightHand", "remote", hold, [0.0, -0.0235, 0.004], 6.0)
    else:
        thumb_free = presser == "thumb"              # the thumb leaves the top face only to press the button itself
        sy.rcontact("RightHandThumb3", "remote", hold[(t[hold] < T_PRESS - 0.1) | (t[hold] > T_LOWER - 0.15) |
                                                       (not thumb_free)], THUMB_TOP, 2.0)
        for l, loc in FINGERS.items():
            sy.rcontact(l, "remote", hold, loc, 2.0)
        win = np.flatnonzero((t >= T_PRESS - 0.1) & (t < T_LOWER - 0.15))
        if presser in ("thumb", "index", "left_thumb"):
            link = {"thumb": "RightHandThumb3", "index": "RightHandIndex4", "left_thumb": "LeftHandThumb3"}[presser]
            Fp = np.where(depth[win] > 1e-6, 1.0 + (press_force - 1.0) * depth[win] / TRAVEL, 0.8)
            pts = sy.rpt(win, BTN) - np.c_[np.zeros((len(win), 2)), depth[win]]
            sy.contact(link, "remote_button", win, pts, [0, 0, -1.0], Fp)
        elif presser == "table":
            pf = press_frames[(t[press_frames] >= T_PRESS - 0.1)]
            sy.contact("remote_button", "table", pf, sy.rpt(pf, BTN), [0, 0, -1.0], 3.0)

    # the TV: toggles at each press whose geometry the mechanism accepts (or the first press when forced)
    on, toggles = 0.0, 0
    tv_on, tv_tg = np.zeros(sy.T), np.zeros(sy.T)
    e = pr + S.qrot(qr, np.broadcast_to(IR_O, pr.shape))
    ax = S.qrot(qr, np.broadcast_to([1.0, 0, 0], pr.shape))
    pset = set(presses_f)
    for f in range(sy.T):
        if f in pset:
            v = RX - e[f]
            ang = math.acos(float(np.clip(ax[f] @ v / np.linalg.norm(v), -1, 1)))
            ok = ang <= 30 * DEG and e[f, 2] > Z_T + 0.005 and presser != "table"
            if ok or (force_tv_on and toggles == 0):
                on = 1.0 - on
                toggles += 1
        tv_on[f], tv_tg[f] = on, toggles
    sy.extra["tv_on"], sy.extra["tv_toggles"] = tv_on, tv_tg
    return sy.build()
