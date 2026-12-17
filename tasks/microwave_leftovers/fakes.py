"""Synthetic microwave_leftovers logs (no simulator) for the rubric tests and taskcheck: docs/AUTHORING.md section 9.

    null_log()                  hands rest on the thighs, nothing moves, the oven stays shut and off
    success_log()               a scripted ideal: R index presses the door key (the door pops ajar), R pulls the door
                                open, L carries the bowl onto the turntable, L swings the door shut (it latches), R index
                                presses "1 min" (the oven runs), hands home
    success_log(**kw)           targeted failures and fakes (keywords in success_log's docstring)
    EXPLOITS                    {name: (kwargs, expectations)} run by tests/test_rubric_microwave_leftovers.py

Scene numbers from task.yaml and hoigenbench/sim/objects/microwave.py (front-face middle at (-0.25, 0.05); door pivot
(-0.486, 0.019, 0.75), 0.351 wide, 0.262 high; keys at x -0.0735 on the panel front; turntable centre (-0.3095, 0.20),
top 0.789; cavity centre (-0.3095, 0.20, 0.8865), half (0.1665, 0.15, 0.1155)); the covered bowl (catalog.d/A1.yaml:
r 0.081, 58 mm, 0.63 kg) at (0.10, 0.20) in v1; v2: catalog.d/S11af.yaml bowl_covered_small, r 0.061, 43 mm, 0.32 kg at (0.13, 0.12).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_TESTS = Path(__file__).resolve().parents[2] / "tests"
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from fixtures.synth import HZ, I4, LINKS, PARENTS, Synth, attach, follow, qz, track  # noqa: E402

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.rubric import signals as S  # noqa: E402

DEG = np.pi / 180
Z_T = 0.74
PIVOT = np.array([-0.486, 0.019, 0.75])
DOOR_W, DOOR_H = 0.351, 0.262
KEYS = {"door": np.array([-0.0735, 0.0135, 0.795]), "min": np.array([-0.0735, 0.0167, 0.88]),
        "stop": np.array([-0.0735, 0.0167, 0.925])}
TT = np.array([-0.3095, 0.20, 0.789])
BOWL0 = np.array([0.13, 0.12, Z_T])   # v2; v1 (0.10, 0.20)
OBJECTS = ["microwave", "bowl"]
ENTITIES = LINKS + ["microwave", "microwave_housing", "microwave_turntable", "microwave_btn_door", "microwave_btn_min",
                    "microwave_btn_stop", "bowl", "table", "chair", "floor"]
EXTRA_KEYS = ["door_q", "latched", "running", "remaining_s"] + \
    [f"btn_{k}_{x}" for k in ("door", "min", "stop") for x in ("depth", "closed", "presses")]


def constants() -> dict:
    return {
        "task": "microwave_leftovers",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40,
                  "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
        "objects": {
            "microwave": {"entity": "microwave", "kind": "microwave", "housing_entity": "microwave_housing",
                          "turntable_entity": "microwave_turntable",
                          "door": {"pivot_world": PIVOT.tolist(), "axis_world": [0, 0, -1], "width": DOOR_W,
                                   "height": DOOR_H, "range": [0.0, 100 * DEG], "latch_play_rad": 1 * DEG},
                          "buttons": {k: {"entity": f"microwave_btn_{k}", "centre_world": v.tolist()} for k, v in KEYS.items()},
                          "cavity": {"centre_world": [-0.3095, 0.20, 0.8865], "half": [0.1665, 0.15, 0.1155],
                                     "quat": [1, 0, 0, 0]},
                          "turntable": {"centre_world": TT.tolist(), "radius": 0.1346, "top_z_world": float(TT[2])},
                          "housing": {"pos": [-0.25, 0.05, Z_T], "quat": [1, 0, 0, 0], "outer": [0.472, 0.335, 0.272]}},
            "bowl": {"entity": "bowl", "kind": "grasp_object", "catalog": "bowl_covered_small", "mass": 0.32,
                     "aabb": [[-0.06075, -0.06075, 0.0], [0.06075, 0.06075, 0.04328]], "up_axis": [0, 0, 1]},
        },
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }


class MWSynth(Synth):
    def __init__(self, duration_s: float, hz: int = HZ):
        self.hz = hz
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.C = constants()
        L = len(LINKS)
        self.link_pos = np.zeros((self.T, L, 3))
        self.link_quat = np.tile(I4, (self.T, L, 1))
        self.obj_pos = np.zeros((self.T, len(OBJECTS), 3))
        self.obj_quat = np.tile(I4, (self.T, len(OBJECTS), 1))
        self.root_pos = np.zeros((self.T, 3))
        self.root_quat = np.tile(I4, (self.T, 1))
        self._rec = []
        self.policy_end_frame = self.T - hz
        self.extra = {f"microwave_{k}": np.zeros(self.T) for k in EXTRA_KEYS}
        self.extra["microwave_latched"][:] = 1.0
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

    def set_door(self, q):
        quat = np.stack([S.qaxis([0.0, 0.0, -1.0], a) for a in q])
        self.set_obj("microwave", np.tile(PIVOT, (self.T, 1)), quat)
        self.extra["microwave_door_q"] = np.asarray(q, float).copy()

    def door_point(self, frames, local):
        p, q = self.obj("microwave")
        return p[frames] + S.qrot(q[frames], np.broadcast_to(np.asarray(local, float), (len(frames), 3)))

    def build(self) -> Log:
        cols = [np.concatenate([r[k] for r in self._rec]) for k in range(7)]
        order = np.lexsort((cols[2], cols[1], cols[0]))
        cols = [c[order] for c in cols]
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
            arrays[f"extra/{k}"] = np.asarray(v, np.float64)
        meta = {
            "control_hz": self.hz, "joint_names": [f"{l}_{a}" for l in LINKS[1:] for a in "xyz"],
            "joint_ranges": [[-2.0, 2.0]] * J, "link_names": LINKS, "link_parents": PARENTS,
            "object_names": OBJECTS, "entity_names": ENTITIES, "particle_entity": None,
            "policy_end_frame": int(self.policy_end_frame), "n_frames": self.T, "wall_time_s": 1.0,
            "realtime_factor": 1.0, "subject": dict(self.C["subject"]), "error": None,
        }
        return Log(arrays, meta, self.C)


def _body_contacts(sy, rest: dict):
    allf = np.arange(sy.T)
    zs = sy.C["chair"]["z_seat"]
    sy.contact("Hips", "chair", allf, np.c_[sy.root_pos[:, :2], np.full(sy.T, zs)], [0, 0, -1.0], 280.0, 0.002)
    for s in ("Left", "Right"):
        th = sy.link_pos[:, sy.li(f"{s}Leg")]
        sy.contact(f"{s}Leg", "chair", allf, np.c_[th[:, :2] + [0, 0.15], np.full(sy.T, zs)], [0, 0, -1.0], 120.0, 0.002)
        ft = sy.link_pos[:, sy.li(f"{s}Foot")]
        sy.contact(f"{s}Foot", "floor", allf, np.c_[ft[:, :2], np.zeros(sy.T)], [0, 0, -1.0], 90.0, 0.001)
    for side, s in (("L", "Left"), ("R", "Right")):
        f = np.flatnonzero(rest[side])
        hp = sy.link_pos[f, sy.li(f"{s}Hand")]
        sy.contact(f"{s}Hand", f"{s}Leg", f, hp - [0, 0, 0.02], [0, 0, -1.0], 4.0, 0.001)


def null_log(duration_s: float = 10.0) -> Log:
    sy = MWSynth(duration_s)
    allf = np.arange(sy.T)
    sy.set_door(np.zeros(sy.T))
    sy.set_obj("bowl", BOWL0, I4)
    sy.contact("bowl", "table", allf, BOWL0, [0, 0, -1.0], 6.2)
    _body_contacts(sy, {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    return sy.build()


def _ramp_track(t, keys):
    out = np.zeros(len(t))
    out[:] = keys[0][1]
    for (ta, a), (tb, b) in zip(keys[:-1], keys[1:]):
        m = (t >= ta) & (t < tb)
        u = np.clip((t[m] - ta) / max(tb - ta, 1e-9), 0, 1)
        out[m] = a + (b - a) * u ** 3 * (10 - 15 * u + 6 * u * u)
    out[t >= keys[-1][0]] = keys[-1][1]
    return out


def success_log(*, slow: float = 1.0, return_home: bool = True, broken_latch: bool = False, run_faked: bool = False,
                min_before_close: bool = False, bowl_left_out: bool = False, bowl_drop: bool = False,
                bowl_offset: float = 0.0, slam: bool = False, knuckle: bool = False, min_twice: bool = False,
                stop_after: bool = False, stops: int = 0, bowl_first: bool = False,
                duration_s: float | None = None) -> Log:
    """A scripted attempt. Default = the ideal. Keywords:
      slow: time scale; return_home=False;
      broken_latch: the door opens with no door-key press (a faulty latch / tampered state);
      run_faked: the logged running state rises with no '1 min' press;
      min_before_close: '1 min' pressed while the door is open (no start), never again after closing;
      bowl_left_out: the bowl is never moved; bowl_drop: let go 10 cm above the turntable; bowl_offset: the bowl set
      down this far (m, +x) from the turntable's centre; slam: the door swung shut at ~10 rad/s;
      knuckle: the door key pressed with the index's middle phalanx; min_twice: '1 min' pressed twice (120 s);
      stop_after: 'stop' pressed after the start; stops: intermediate stops of 0.4 s in the bowl's carry;
      bowl_first: the bowl is picked up before the door is opened and held while the right hand opens it."""
    k = float(slow)
    t_k0, t_kp, t_k1 = 0.5 * k, 1.3 * k, 1.5 * k          # R to the door key, press
    t_pop1 = 1.8 * k
    t_eg, t_open, t_er = 2.4 * k, 3.4 * k, 3.6 * k          # R grabs the ajar door's edge, opens to 90 deg, lets go
    b_shift = 0.0
    t_bg = (4.0 if not bowl_first else 0.6) * k            # L grasps the bowl
    t_bl = t_bg + 0.2 * k
    t_btd = t_bl + 1.8 * k + 0.4 * k * stops
    if bowl_first:                                          # held in the air while the door opens, then carried in
        t_btd = max(t_btd, t_er + 1.0 * k)
    t_brel = t_btd + 0.3 * k
    t_cg = t_brel + 0.8 * k                                 # L to the open door's edge
    t_cs = t_cg + (0.15 if slam else 1.0) * k               # door shut
    t_crel = t_cs + 0.2 * k
    t_mk = t_crel + 0.6 * k                                 # R on the 1 min key
    t_mp = t_mk + 0.1 * k
    t_end = t_mp + 0.3 * k + (0.6 * k if (min_twice or stop_after) else 0.0)
    t_home = t_end + 1.5 * k
    dur = duration_s or (t_home + 2.0 * k)
    sy = MWSynth(dur)
    t, hz, T = sy.t, sy.hz, sy.T
    fr = lambda a, b: np.arange(int(round(a * hz)), min(T, int(round(b * hz))))
    fi = lambda a: min(T - 1, int(round(a * hz)))
    E = sy.extra
    # ---- door, latch
    q90 = 90 * DEG
    qk = [(0, 0.0), (t_kp + 0.1 * k, 0.0), (t_pop1, 24 * DEG), (t_eg, 24 * DEG), (t_open, q90), (t_cg, q90), (t_cs, 0.0)]
    q = _ramp_track(t, qk)
    sy.set_door(q)
    f_press = fi(t_kp + 0.1 * k)
    if not broken_latch:
        E["microwave_btn_door_presses"][f_press:] = 1
        E["microwave_btn_door_closed"][fr(t_kp + 0.1 * k, t_k1)] = 1
        E["microwave_btn_door_depth"][fr(t_kp, t_k1)] = 0.004
    lat = np.ones(T)
    lat[f_press:fi(t_cs)] = 0.0
    E["microwave_latched"] = lat
    # ---- 1 min / stop / running
    n_min = 0
    run = np.zeros(T)
    rem = np.zeros(T)
    def press_min(tp):
        nonlocal n_min
        n_min += 1
        E["microwave_btn_min_presses"][fi(tp):] = n_min
        E["microwave_btn_min_closed"][fr(tp, tp + 0.1 * k)] = 1
    if min_before_close:
        press_min(t_open + 0.1 * k)                      # door open: no start
    else:
        press_min(t_mp)
        f0 = fi(t_mp)
        run[f0:] = 1.0
        rem[f0:] = np.maximum(0.0, 60.0 - (t[f0:] - t[f0]))
        if min_twice:
            press_min(t_mp + 0.5 * k)
            f1 = fi(t_mp + 0.5 * k)
            rem[f1:] = np.maximum(0.0, 120.0 - (t[f1:] - t[f0]))
        if stop_after:
            fs = fi(t_mp + 0.5 * k)
            E["microwave_btn_stop_presses"][fs:] = 1
            E["microwave_btn_stop_closed"][fr(t_mp + 0.5 * k, t_mp + 0.6 * k)] = 1
            run[fs:] = 0.0
            rem[fs:] = 0.0
    if run_faked:
        run[:] = 0.0
        run[fi(t_mp):] = 1.0
        E["microwave_btn_min_presses"][:] = 0
        E["microwave_btn_min_closed"][:] = 0
        n_min = 0
    E["microwave_running"] = run
    E["microwave_remaining_s"] = rem
    # ---- bowl
    goal = TT + [bowl_offset, 0.0, 0.0]
    hold_L = np.zeros(T, bool)
    if bowl_left_out:
        sy.set_obj("bowl", BOWL0, I4)
        sy.contact("bowl", "table", np.arange(T), BOWL0, [0, 0, -1.0], 6.2)
    else:
        via = np.array([(BOWL0[0] + goal[0]) / 2, 0.08, 0.90])
        if bowl_drop:
            hi = goal + [0, 0, 0.10]
            keys = [(0, BOWL0, I4), (t_bl, BOWL0, I4, via), (t_btd - 0.15 * k, hi, I4)]
            pp, qq = track(t, keys)
            m = t >= t_btd - 0.15 * k
            tt_ = t[m] - (t_btd - 0.15 * k)
            pp[m] = np.maximum(hi[2] - 0.5 * 9.81 * tt_ ** 2, goal[2])[:, None] * np.array([0, 0, 1.0]) + goal * [1, 1, 0]
            t_rel = t_btd - 0.15 * k
            t_land = t_rel + np.sqrt(2 * 0.10 / 9.81)
        else:
            keys = [(0, BOWL0, I4), (t_bl, BOWL0, I4)]
            if bowl_first:
                hold = BOWL0 + [-0.05, -0.05, 0.12]
                keys += [(t_bl + 0.8 * k, hold, I4), (t_er + 0.1 * k, hold, I4, via)]
            elif stops:
                seg = 1.8 * k / (stops + 1)
                tm = t_bl
                for i in range(stops):
                    a = (i + 1) / (stops + 1)
                    pm = BOWL0 + a * (goal + [0, -0.10, 0.08] - BOWL0) + [0, 0, 0.06]
                    tm += seg
                    keys += [(tm, pm, I4), (tm + 0.4 * k, pm, I4)]
                    tm += 0.4 * k
            if not stops and not bowl_first:
                keys[-1] = (t_bl, BOWL0, I4, via)
            keys += [(t_btd, goal, I4)]
            pp, qq = track(t, keys)
            t_rel = t_brel
            t_land = t_btd
        sy.set_obj("bowl", pp, qq)
        sy.contact("bowl", "table", fr(0, t_bl), BOWL0, [0, 0, -1.0], 6.2)
        sy.contact("bowl", "microwave_turntable", fr(t_land, dur), goal, [0, 0, -1.0], 6.2)
        hold_L[fr(t_bg, t_rel)] = True
    # ---- hands
    RQ, LQ = sy.HAND_REST_Q["R"], sy.HAND_REST_Q["L"]
    door_edge = np.array([DOOR_W, 0.015, DOOR_H / 2])
    rk = [(0.0, sy.HAND_REST["R"], RQ)]
    if not broken_latch:
        tip_off = np.array([0.0, -0.15, 0.02])
        rk += [(t_k0, sy.HAND_REST["R"], RQ), (t_kp, KEYS["door"] + tip_off, RQ), (t_k1, KEYS["door"] + tip_off, RQ)]
    e24 = sy.door_point(np.array([fi(t_eg)]), door_edge)[0] + [0.05, 0.0, 0.0]
    e90 = sy.door_point(np.array([fi(t_open)]), door_edge)[0] + [0.05, 0.0, 0.0]
    rk += [(t_eg, e24, RQ)]
    rk += [(t_er, e90, RQ), (t_mk - 0.6 * k, KEYS["min"] + [0.0, -0.15, 0.10], RQ)]
    if not min_before_close:
        rk += [(t_mk, KEYS["min"] + [0.0, -0.15, 0.02], RQ), (t_end, KEYS["min"] + [0.0, -0.15, 0.02], RQ)]
    if return_home:
        rk += [(t_home, sy.HAND_REST["R"], RQ)]
    hp, hq = track(t, rk)
    sy.set_hand("R", hp, hq)
    fo = fr(t_eg, t_er)                                  # R follows the door edge while opening
    sy.set_hand("R", sy.door_point(fo, door_edge) + [0.05, 0.0, 0.0], np.tile(RQ, (len(fo), 1)), fo)
    lk = [(0.0, sy.HAND_REST["L"], LQ)]
    if not bowl_left_out:
        pp = sy.obj("bowl")[0]
        g_off = np.array([-0.09, -0.02, 0.08])
        lk += [(max(0.0, t_bg - 1.0 * k), sy.HAND_REST["L"], LQ), (t_bg, pp[fi(t_bg)] + g_off, LQ),
               (t_rel, pp[fi(t_rel) - 1] + g_off, LQ), (t_rel + 0.4 * k, pp[fi(t_rel) - 1] + g_off + [0, -0.12, 0.05], LQ)]
    ec = sy.door_point(np.array([fi(t_cg)]), door_edge)[0] + [0.05, 0.0, 0.0]
    ee = sy.door_point(np.array([fi(t_cs) - 1]), door_edge)[0] + [0.05, 0.0, 0.0]
    es = ee + [0.0, -0.06, 0.0]
    lk += [(t_cg, ec, LQ), (t_cs, ee, LQ), (t_crel + 0.4 * k, es, LQ)]
    if return_home:
        lk += [(t_home, sy.HAND_REST["L"], LQ)]
    hp, hq = track(t, sorted(lk, key=lambda x: x[0]))
    sy.set_hand("L", hp, hq)
    if not bowl_left_out:
        pp, qq = sy.obj("bowl")
        fb = np.flatnonzero(hold_L)
        sy.set_hand("L", pp[fb] + g_off, np.tile(LQ, (len(fb), 1)), fb)
    fc = fr(t_cg, t_cs)
    sy.set_hand("L", sy.door_point(fc, door_edge) + [0.05, 0.0, 0.0], np.tile(LQ, (len(fc), 1)), fc)
    # ---- contacts
    rest_R = (t < t_k0 + 0.02) | ((t >= t_home) if return_home else np.zeros(T, bool))
    rest_L = (t < max(0.0, t_bg - 1.0 * k) + 0.02) | ((t >= t_home) if return_home else np.zeros(T, bool))
    _body_contacts(sy, {"R": rest_R, "L": rest_L})
    if not broken_latch:
        tip = "RightHandIndex3" if knuckle else "RightHandIndex4"
        fp = fr(t_kp - 0.05 * k, t_k1)
        sy.contact(tip, "microwave_btn_door", fp, KEYS["door"], [0, 1.0, 0], 7.0)
    for frames, side in ((fo, "Right"), (fc, "Left")):
        pts = sy.door_point(frames, door_edge)
        for l in (f"{side}HandIndex4", f"{side}HandMiddle4"):
            sy.contact(l, "microwave", frames, pts, [0, 1.0, 0], 4.0)
    for i in range(1, n_min + 1):
        f_i = int(np.flatnonzero(E["microwave_btn_min_presses"] >= i)[0])
        sy.contact("RightHandIndex4", "microwave_btn_min", np.arange(max(0, f_i - 5), min(T, f_i + 6)), KEYS["min"],
                   [0, 1.0, 0], 4.0)
    if stop_after:
        f_s = int(np.flatnonzero(E["microwave_btn_stop_presses"] >= 1)[0])
        sy.contact("RightHandIndex4", "microwave_btn_stop", np.arange(max(0, f_s - 5), min(T, f_s + 6)), KEYS["stop"],
                   [0, 1.0, 0], 4.0)
    if not bowl_left_out:
        fb = np.flatnonzero(hold_L)
        pp = sy.obj("bowl")[0]
        for l in ("LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4"):
            sy.contact(l, "bowl", fb, pp[fb] + [-0.08, 0.0, 0.05], [1.0, 0, 0], 4.0)
    return sy.build()


EXPLOITS = {
    "broken_latch": ({"broken_latch": True}, {"events_none": ["E2", "E3"], "zero": ["X1", "X3", "C1"]}),
    "run_faked": ({"run_faked": True}, {"events_none": ["E7"], "zero": ["X4", "X5", "X6", "C2"]}),
    "min_before_close": ({"min_before_close": True}, {"events_none": ["E7"], "zero": ["X4", "X6"]}),
    "bowl_left_out": ({"bowl_left_out": True}, {"events_none": ["E4", "E5", "E7"], "zero": ["X2", "X4", "X6"]}),
    "bowl_dropped": ({"bowl_drop": True}, {"lost_includes": ["X2", "X6", "C4"]}),
    "bowl_off_centre": ({"bowl_offset": 0.0595}, {"lost": {"X2": 6.0, "X6": 5.0}}),
    "door_slammed": ({"slam": True}, {"lost_includes": ["C5"], "max_total": 97}),
    "knuckle_press": ({"knuckle": True}, {"lost": {"C1": 2.5}}),
    "min_twice": ({"min_twice": True}, {"lost": {"X5": 2.0}}),
    "stop_after": ({"stop_after": True}, {"zero": ["X4", "X5", "X6"]}),
    "stop_go": ({"stops": 2}, {"lost": {"M4": 5.0}}),
    "slow": ({"slow": 3.0}, {"lost_includes": ["M3"]}),
    "no_return": ({"return_home": False}, {"lost_includes": ["M7", "M3"]}),
}
