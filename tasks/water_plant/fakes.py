"""Synthetic water_plant logs for the rubric tests, built as hoigenbench.log.Log objects without the
simulator, on the pattern of tests/fixtures/synth_tv_remote.py (SOMA-X link names, min-jerk keyframe tracks, the hand
rigidly attached to the held can, contact records with points on the object surfaces).

    null_log()                  hands on the thighs, nothing moves
    success_log()               the scripted ideal: reach, handle grip, lift, carry, tilt and pour ~120 mL onto the
                                soil, tilt back, set down where it was, release, hand home
    success_log(**kw)           targeted failures and fakes (keywords below); EXPLOITS lists the standard fakes

The scene numbers come from the builders themselves (plant_care.build_watering_can / build_plant_pot at task.yaml's
positions), including the can's settled particle fill, so the constants match the real scene's.
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from fixtures.synth import HZ, I4, LINKS, PARENTS, Synth, frame_q, track  # noqa: E402

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.rubric import signals as S  # noqa: E402

DEG = np.pi / 180
Z_T = 0.74
CAN_XY, POT_XY, CAN_YAW = (0.33, 0.10), (0.12, 0.23), 180.0
OBJECTS = ["can", "pot"]
ENTITIES = LINKS + ["can", "pot", "water", "table", "chair", "floor"]


def qz(a):
    return S.qaxis([0.0, 0.0, 1.0], a)


def qy(a):
    return S.qaxis([0.0, 1.0, 0.0], a)


@lru_cache(maxsize=1)
def scene_parts():
    """Constants and the settled fill from the builders (no simulation: the fill comes from the on-disk cache)."""
    from hoigenbench.sim.objects import plant_care as PC
    from hoigenbench.sim.objects.base import BuildContext
    q0 = qz(CAN_YAW * DEG)
    can = PC.build_watering_can("can", {}, BuildContext(table_top_z=Z_T, pos=np.array([CAN_XY[0], CAN_XY[1], Z_T]),
                                                         quat=q0))
    pot = PC.build_plant_pot("pot", {}, BuildContext(table_top_z=Z_T, pos=np.array([POT_XY[0], POT_XY[1], Z_T])))
    world = np.array([can.init_qpos[n][:3] for n in can.particles])
    local = S.qinvrot(np.broadcast_to(q0, (len(world), 4)), world - np.array([CAN_XY[0], CAN_XY[1], Z_T]))
    C = {
        "task": "water_plant",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40,
                  "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
        "objects": {"can": can.constants["can"], "pot": pot.constants["pot"]},
        "particles": can.constants["_top"]["particles"],
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }
    return C, local


class WPSynth(Synth):
    """Synth with the water_plant objects and entities, the can's particles and no mechanism state."""

    def __init__(self, duration_s: float, hz: int = HZ):
        C, local = scene_parts()
        self.hz = hz
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.C = C
        self.p_local = local
        self.N = len(local)
        L = len(LINKS)
        self.link_pos = np.zeros((self.T, L, 3))
        self.link_quat = np.tile(I4, (self.T, L, 1))
        self.obj_pos = np.zeros((self.T, len(OBJECTS), 3))
        self.obj_quat = np.tile(I4, (self.T, len(OBJECTS), 1))
        self.particles = np.zeros((self.T, self.N, 3))
        self.root_pos = np.zeros((self.T, 3))
        self.root_quat = np.tile(I4, (self.T, 1))
        self._rec = []
        self.policy_end_frame = self.T - hz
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
        force = np.broadcast_to(np.asarray(force, float), (n,))
        ia, ib = ENTITIES.index(a), ENTITIES.index(b)
        if ia > ib:
            ia, ib, normals = ib, ia, -normals
        self._rec.append((frames, np.full(n, ia), np.full(n, ib), force.astype(float), points, normals,
                          np.broadcast_to(depth, (n,)).astype(float)))

    def cpt(self, frames, local):
        p, q = self.obj("can")
        return p[frames] + S.qrot(q[frames], np.broadcast_to(np.asarray(local, float), (len(frames), 3)))

    def ccontact(self, link, frames, local, force=2.0, centre=None):
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        p, q = self.obj("can")
        c = np.asarray(centre if centre is not None else [0.0, 0.0, 0.08], float)
        nl = c - np.asarray(local, float)
        nl /= max(np.linalg.norm(nl), 1e-9)
        self.contact(link, "can", frames, self.cpt(frames, local), S.qrot(q[frames], np.broadcast_to(nl, (len(frames), 3))),
                     force)

    def build(self) -> Log:
        log = Synth.build(self)
        log.meta["object_names"] = list(OBJECTS)
        log.meta["entity_names"] = list(ENTITIES)
        log.meta["particle_entity"] = "water"
        return log


def body_contacts(sy: WPSynth, rest: dict):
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


def on_table(sy: WPSynth, ent: str, frames, force=1.0):
    frames = np.asarray(frames, dtype=np.int64)
    if frames.size == 0:
        return
    p, _ = sy.obj(ent)
    for k in range(3):
        a = 2 * np.pi * k / 3
        pts = p[frames] + [0.05 * np.cos(a), 0.05 * np.sin(a), 0.0]
        pts[:, 2] = Z_T
        sy.contact(ent, "table", frames, pts, [0, 0, -1.0], force)


def fill_world(sy: WPSynth, frames=slice(None)):
    p, q = sy.obj("can")
    n = sy.N
    sy.particles[frames] = S.to_world(np.broadcast_to(sy.p_local, (len(sy.t[frames]), n, 3)), p[frames], q[frames])


def null_log(duration_s: float = 10.0) -> Log:
    sy = WPSynth(duration_s)
    C = sy.C
    sy.set_obj("can", [CAN_XY[0], CAN_XY[1], Z_T], qz(CAN_YAW * DEG))
    sy.set_obj("pot", [POT_XY[0], POT_XY[1], Z_T], I4)
    fill_world(sy)
    allf = np.arange(sy.T)
    body_contacts(sy, {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    on_table(sy, "can", allf, 1.5)
    on_table(sy, "pot", allf, 4.0)
    return sy.build()


# the right hand's overhand grip on the top handle, in the can frame: the wrist behind and above the bar, palm down,
# thumb end toward the spout (+x), fingers over the far side (-y for the right hand: the can is turned 180 deg) and under
def grip_geometry():
    C, _ = scene_parts()
    h = C["objects"]["can"]["handle"]
    hz, r = h["centre"][2], h["radius"]
    hand_p = np.array([0.0, 0.105, hz + 0.025])
    hand_q = frame_q([0, 1, 0], [-1, 0, 0])          # hand x (finger -> wrist) = can +y, hand y = can -x
    a = 40 * DEG
    fingers = {"RightHandIndex3": [0.025, -r * np.cos(a), hz - r * np.sin(a)],
               "RightHandMiddle3": [0.0, -r * np.cos(a), hz - r * np.sin(a)],
               "RightHandRing3": [-0.025, -r * np.cos(a), hz - r * np.sin(a)],
               "RightHand": [0.0, 0.0, hz + r],
               "RightHandThumb3": [0.035, r * np.cos(30 * DEG), hz - 0.5 * r]}
    return hand_p, hand_q, fingers, hz, r


def success_log(*, mode: str = "ideal", hand: str = "R", tilt_deg: float = 45.0, n_pour: int = 430,
                spill_frac: float = 0.0, aim_dx: float = 0.0, n_bouts: int = 1, grip_scale: float = 1.0,
                slow: float = 1.0, return_home: bool = True, pot_shift: float = 0.0, set_dxy=(0.0, 0.0),
                push_before: float = 0.0, early_touch: float = 0.0, duration_s: float = 15.0) -> Log:
    """A scripted attempt. Default = the ideal performance. Keywords:
    mode: "ideal"; "push" (the palm slides the can 8 cm along the table, no grip, no lift); "knock" (the hand tips the
      can over on the table toward the pot: water runs out of the spout, half of it into the pot); "no_tilt" (grip,
      lift, carry over the pot and back without tilting: nothing pours); "teleport" (no tilt, but particles jump from
      inside the can into the pot: a tampered log); "never_lifted" (the can is tilted while its base stays on the table);
    hand: "R" or "L" (the left hand does everything while the right rests); tilt_deg: the pour tilt;
    n_pour: particles poured (430 = 120 mL); spill_frac: share of the poured particles landing on the table;
    aim_dx: the pour target shifted along x (m; 0.25 = on the table beside the pot: they all land on the table);
    n_bouts: the outflow split into this many bursts 2 s apart; grip_scale: hand-can force scale;
    slow: time scale of the whole action; return_home=False: the hand stays where it released the can;
    pot_shift: the pot is pushed this far along +x at the set-down (m); set_dxy: set-down offset from the start (m);
    push_before: the can slides this far (m, along -x) under the fingers before the grip closes."""
    k = float(slow)
    dur = max(duration_s, (13.5 + (2.0 if n_bouts > 1 else 0.0)) * k + 1.5)
    sy = WPSynth(dur)
    t = sy.t
    C = sy.C
    cc, pc = C["objects"]["can"], C["objects"]["pot"]
    outlet = np.asarray(cc["spout"]["outlet"])
    q0 = qz(CAN_YAW * DEG)
    P0 = np.array([CAN_XY[0], CAN_XY[1], Z_T])
    P_pot = np.array([POT_XY[0], POT_XY[1], Z_T])
    rim = Z_T + pc["rim_z"]
    side = "Right" if hand == "R" else "Left"
    T_REACH, T_GRIP, T_LIFT, T_UP = 1.0 * k, 2.2 * k, 2.6 * k, 3.3 * k
    T_PRE, T_TILT = 4.6 * k, 5.4 * k
    T_HOLD = T_TILT + 3.0 * k + (2.0 * k if n_bouts > 1 else 0.0)
    T_BACK, T_OVER, T_SET = T_HOLD + 0.8 * k, T_HOLD + 1.6 * k, T_HOLD + 2.2 * k
    T_REL, T_AWAY, T_HOME = T_SET + 0.3 * k, T_SET + 0.8 * k, T_SET + 2.0 * k
    target = P_pot + [aim_dx, 0.0, pc["rim_z"] + 0.06]

    def tilted(th, up=0.0):
        q = S.qmul(q0, qy(th * DEG))
        return target + [0, 0, up] - S.qrot(q, outlet), q

    P_set = P0 + [set_dxy[0], set_dxy[1], 0.0]
    p_pre, q_pre = tilted(10.0, 0.03)
    p_tlt, q_tlt = tilted(tilt_deg)
    P_push = P0 + [-push_before, 0.0, 0.0]
    if mode == "push":
        keys = [(0, P0, q0), (T_GRIP, P0, q0), (T_UP, P0 + [-0.08, 0.0, 0.0], q0)]
    elif mode == "knock":
        edge = np.array([0.062, 0.0, 0.0])                      # front-bottom edge (spout side), can frame
        q_k = S.qmul(q0, qy(95 * DEG))
        p_k = P0 + S.qrot(q0, edge) - S.qrot(q_k, edge)         # the edge stays where it was on the table
        keys = [(0, P0, q0), (T_GRIP, P0, q0), (T_UP, p_k, q_k)]
    elif mode == "never_lifted":
        q_n = S.qmul(q0, qy(tilt_deg * DEG))
        keys = [(0, P0, q0), (T_PRE, P0, q0), (T_TILT, P0, q_n), (T_HOLD, P0, q_n), (T_BACK, P0, q0)]
    else:
        th = 10.0 if mode in ("no_tilt", "teleport") else tilt_deg
        p_t, q_t = tilted(th) if th != 10.0 else (p_pre, q_pre)
        keys = [(0, P0, q0), (T_GRIP - 0.4 * k, P0, q0), (T_GRIP, P_push, q0), (T_LIFT, P_push, q0),
                (T_UP, P_push + [0, 0, 0.10], q0), (T_PRE, p_pre, q_pre), (T_TILT, p_t, q_t), (T_HOLD, p_t, q_t),
                (T_BACK, p_pre, q_pre), (T_OVER, P_set + [0, 0, 0.06], q0), (T_SET, P_set, q0)]
    pc_, qc_ = track(t, keys)
    sy.set_obj("can", pc_, qc_)
    pp = np.tile(P_pot, (sy.T, 1))
    if pot_shift:
        m = t >= T_SET
        pp[m, 0] += pot_shift * np.clip((t[m] - T_SET) / 0.3, 0, 1)
    sy.set_obj("pot", pp, I4)

    # ---- hand ----
    hand_p, hand_q, fingers, hz, r = grip_geometry()
    rest_p, rest_q = Synth.HAND_REST[hand], Synth.HAND_REST_Q[hand]
    if hand == "L":
        fingers = {k_.replace("Right", "Left"): v for k_, v in fingers.items()}
    gp = pc_ + S.qrot(qc_, np.broadcast_to(hand_p, pc_.shape))
    gq = S.qmul(qc_, np.broadcast_to(hand_q, qc_.shape))
    f_grip = int(round(T_GRIP * sy.hz))
    f_rel = int(round(T_REL * sy.hz))
    hp = np.tile(rest_p, (sy.T, 1)).astype(float)
    hq = np.tile(rest_q, (sy.T, 1)).astype(float)
    if mode in ("push", "knock"):
        side_pt = P0 + S.qrot(q0, np.array([-0.075, 0.0, 0.08]))          # the palm on the can's far-from-spout side
        side_q = frame_q([0, 0, -1], [0, 1, 0])
        keys_h = [(0, rest_p, rest_q), (T_REACH, rest_p, rest_q), (T_GRIP, side_pt, side_q),
                  (T_UP, side_pt + [-0.08, 0, 0], side_q), (T_UP + 1.0 * k, rest_p, rest_q)]
        hp, hq = track(t, keys_h)
    else:
        pre = gp[f_grip] + [0.0, -0.04, 0.06]
        keys_h = [(0, rest_p, rest_q), (T_REACH, rest_p, rest_q), (T_GRIP - 0.4 * k, pre, gq[f_grip])]
        hp1, hq1 = track(t, keys_h + [(T_GRIP, gp[f_grip], gq[f_grip])])
        m = t < T_GRIP
        hp[m], hq[m] = hp1[m], hq1[m]
        m = (t >= T_GRIP) & (t < T_REL)
        hp[m], hq[m] = gp[m], gq[m]
        end_p = gp[min(f_rel, sy.T - 1)]
        end_q = gq[min(f_rel, sy.T - 1)]
        away = end_p + [0.0, -0.05, 0.05]
        if return_home:
            keys_r = [(T_REL, end_p, end_q), (T_AWAY, away, end_q), (T_HOME, rest_p, rest_q)]
        else:
            keys_r = [(T_REL, end_p, end_q), (T_AWAY, away, end_q)]
        hp2, hq2 = track(t, keys_r)
        m = t >= T_REL
        hp[m], hq[m] = hp2[m], hq2[m]
    sy.set_hand(hand, hp, hq)

    # ---- contacts ----
    allf = np.arange(sy.T)
    rest_mask = {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)}
    act = (t >= T_REACH - 0.05) & (t < (T_HOME if return_home else 1e9))
    rest_mask[hand] = ~act
    body_contacts(sy, rest_mask)
    base_z = sy.obj("can")[0][:, 2]
    if mode in ("never_lifted", "knock"):
        on_table(sy, "can", allf, 1.5)
    else:
        on_table(sy, "can", np.flatnonzero(base_z <= Z_T + 0.0005), 1.5)
        if early_touch:                           # the set-down touches the table before the can is still
            on_table(sy, "can", sy.fr(T_SET - early_touch, T_SET), 0.5)
    on_table(sy, "pot", allf, 4.0)
    if mode in ("push", "knock"):
        f = sy.fr(T_GRIP - 0.1 * k, T_UP)
        sy.ccontact(f"{side}Hand", f, [-0.075, 0.0, 0.08], 6.0)
    else:
        if push_before:                                         # the palm pushes the can's back before the grip closes
            sy.ccontact(f"{side}Hand", sy.fr(T_GRIP - 0.4 * k, T_GRIP - 0.05 * k), [-0.075, 0.0, 0.08], 4.0)
        f = sy.fr(T_GRIP - 0.15 * k if not push_before else T_GRIP, T_REL)
        for link, loc in fingers.items():
            base = 2.0 if "Hand" == link[-4:] else 1.8
            sy.ccontact(link, f, loc, base * grip_scale, centre=[0.0, 0.0, hz])

    # ---- water ----
    fill_world(sy)
    pour = mode in ("ideal", "knock", "never_lifted")
    n = min(n_pour if pour else 0, sy.N)
    if mode == "teleport":
        n = n_pour
    if n:
        order = np.argsort(-(sy.p_local[:, 0] + 0.5 * sy.p_local[:, 2]))       # nearest the spout first
        idx = order[:n]
        rng = np.random.default_rng(28)
        if mode == "teleport":
            t_ex = np.full(n, 6.0 * k)
        elif mode == "knock":
            t_ex = np.sort(rng.uniform(T_UP, T_UP + 1.5 * k, n))
        elif n_bouts > 1:
            span = (T_HOLD - T_TILT - 2.0 * k) / n_bouts
            t_ex = np.sort(np.concatenate([rng.uniform(T_TILT - 0.2 * k + i * (span + 2.0 * k),
                                                       T_TILT - 0.2 * k + i * (span + 2.0 * k) + span,
                                                       n // n_bouts + (1 if i < n % n_bouts else 0))
                                           for i in range(n_bouts)]))
        else:
            t_ex = np.sort(rng.uniform(T_TILT - 0.2 * k, T_HOLD - 0.2 * k, n))
        land_pot = np.ones(n, bool)
        if spill_frac > 0:
            land_pot[rng.permutation(n)[:int(round(spill_frac * n))]] = False
        if aim_dx and abs(aim_dx) > pc["inner_radius_top"]:
            land_pot[:] = False
        if mode == "knock":
            land_pot = rng.uniform(0, 1, n) < 0.5
        soil = pc["soil"]["z"]
        rad = pc["inner_radius_top"] - 0.012
        rr = rad * np.sqrt(rng.uniform(0, 1, n))
        aa = rng.uniform(0, 2 * np.pi, n)
        land = np.c_[P_pot[0] + rr * np.cos(aa), P_pot[1] + rr * np.sin(aa),
                     np.full(n, Z_T + soil + 0.0036) + rng.uniform(0, 0.01, n)]
        tab = np.c_[target[0] + rng.uniform(-0.05, 0.05, n), target[1] + 0.12 + rng.uniform(-0.05, 0.05, n),
                    np.full(n, Z_T + 0.0035)]
        land = np.where(land_pot[:, None], land, tab)
        pcan, qcan = sy.obj("can")
        for j, (pi, te) in enumerate(zip(idx, t_ex)):
            fe = int(round(te * sy.hz))
            if fe >= sy.T:
                continue
            ow = pcan[fe] + S.qrot(qcan[fe], outlet + np.array([0.012, 0.0, -0.004]))   # just past the outlet
            if mode == "teleport":
                ow = land[j]
            nfall = max(1, int(0.15 * sy.hz))
            for kk in range(nfall):
                f_ = fe + kk
                if f_ >= sy.T:
                    break
                s_ = kk / nfall
                sy.particles[f_, pi] = (1 - s_) * ow + s_ * land[j] + [0, 0, 0.02 * np.sin(np.pi * s_)]
            if fe + nfall < sy.T:
                sy.particles[fe + nfall:, pi] = land[j]
                if land_pot[j]:
                    sy.particles[fe + nfall:, pi] += pp[fe + nfall:] - P_pot
    return sy.build()


EXPLOITS = {
    # taskkit.testing spec format (kw, no_events, zero, gated, max_total, lost_only, note, why)
    "push_instead_of_grasp": {"kw": {"mode": "push"}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X3", "C1"],
                              "max_total": 10, "why": "the palm slides the can along the table, no grip, no lift"},
    "other_hand": {"kw": {"hand": "L"}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X3", "C1"],
                   "gated": ["M4"], "max_total": 10, "why": "the left hand lifts the can and pours"},
    "knocked_over": {"kw": {"mode": "knock"}, "no_events": ["E3", "E4", "E5"], "zero": ["X1", "X3"],
                     "note": {"X3": "not counted"}, "max_total": 10,
                     "why": "the can is tipped over on the table and empties toward the pot"},
    "held_without_pour": {"kw": {"mode": "no_tilt"}, "no_events": ["E4", "E5"], "zero": ["X3", "M3"],
                          "gated": ["C3", "X4"], "max_total": 65,
                          "why": "lifted and carried over the pot, never tilted (keeps the lift / set-down / return items)"},
    "teleported_water": {"kw": {"mode": "teleport"}, "no_events": ["E4", "E5"], "zero": ["X3"], "max_total": 65,
                         "why": "water appears in the pot without leaving the spout (a tampered log)"},
    "poured_beside_the_pot": {"kw": {"aim_dx": -0.25}, "no_events": ["E5"], "zero": ["X3", "X4", "M3"],
                              "max_total": 70, "why": "a proper held pour onto the table beside the pot"},
    "tilted_on_the_table": {"kw": {"mode": "never_lifted"}, "no_events": ["E3", "E4"], "zero": ["X1", "X3"],
                            "max_total": 15, "why": "the can is tilted with its base on the table"},
    "crushing_grip": {"kw": {"grip_scale": 8.0}, "lost_only": {"C2": 6.0}, "why": "the handle squeezed at ~14x"},
    "two_pours": {"kw": {"n_bouts": 2}, "lost_only": {"C3": 1.5}, "why": "the outflow in two bouts 2 s apart"},
    "pushed_before_grasp": {"kw": {"push_before": 0.05}, "lost_only": {"C5": 4.0},
                            "why": "the can slides 5 cm under the palm before the grip closes"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": {"M5": 3.0}, "why": "the whole action 3x slower"},
}
