"""Synthetic shoes_on_rack logs (no simulator) for the rubric tests and taskcheck: docs/AUTHORING.md section 9.

    null_log()                  hands rest on the thighs, nothing moves
    success_log()               a scripted ideal: each hand lifts its shoe, turns it toes-away, sets it on the rack
    success_log(**kw)           targeted failures and fakes (keywords in success_log's docstring)
    EXPLOITS                    {name: (kwargs, expectations)} run by tests/test_rubric_shoes_on_rack.py

Kinematics as tests/fixtures/synth.py; scene numbers from task.yaml and hoigenbench/sim/objects/shoe.py (sneaker aabb
[-0.042, -0.046, 0] .. [0.246, 0.046, 0.085] in the heel frame, 0.32 kg; rack board 0.36 x 0.32 at front y 0.13, top
0.79 m).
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
Z_R = 0.79
OBJECTS = ["shoe_right", "shoe_left"]
ENTITIES = LINKS + OBJECTS + ["table", "chair", "shoe_rack", "floor"]
AABB = ([-0.042, -0.046, 0.0], [0.246, 0.046, 0.085])
MASS = 0.32
START = {"shoe_right": (np.array([0.30, 0.09, Z_T]), 45.0), "shoe_left": (np.array([-0.30, 0.09, Z_T]), 135.0)}
GOAL = {"shoe_right": (np.array([0.07, 0.175, Z_R]), 90.0), "shoe_left": (np.array([-0.07, 0.175, Z_R]), 90.0)}
SIDE = {"shoe_right": "R", "shoe_left": "L"}
GRIP = {"R": ("RightHandThumb3", "RightHandIndex4", "RightHandMiddle4", "RightHandRing4"),
        "L": ("LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4", "LeftHandRing4")}
NO_THUMB = {"R": ("RightHand", "RightHandIndex4", "RightHandMiddle4"), "L": ("LeftHand", "LeftHandIndex4", "LeftHandMiddle4")}


def constants() -> dict:
    objs = {n: {"entity": n, "kind": "shoe", "up_axis": [0, 0, 1], "toe_axis": [1, 0, 0], "length": 0.288,
                "mass": MASS, "aabb": [list(AABB[0]), list(AABB[1])]} for n in OBJECTS}
    return {
        "task": "shoes_on_rack",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40,
                  "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
        "shoe_rack": {"entity": "shoe_rack", "z_top": Z_R, "polygon": [[-0.18, 0.13], [0.18, 0.13], [0.18, 0.45],
                                                                         [-0.18, 0.45]],
                      "front_y": 0.13, "back_y": 0.45, "board": 0.015},
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
        "objects": objs,
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }


class ShoeSynth(Synth):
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

    def rest(self, piece, on, frames):
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        self.contact(piece, on, frames, self.obj(piece)[0][frames], [0, 0, -1.0], MASS * 9.81)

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
    sy = ShoeSynth(duration_s)
    allf = np.arange(sy.T)
    for n in OBJECTS:
        p, yaw = START[n]
        sy.set_obj(n, p, qz(yaw * DEG))
        sy.rest(n, "table", allf)
    _body_contacts(sy, {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    return sy.build()


def success_log(*, order=("shoe_right", "shoe_left"), together: bool = False, hands=None, slow: float = 1.0,
                return_home: bool = True, push=(), push_after=(), drop=(), stops: int = 0, toes_sideways=(),
                on_table=(), apart: float = 0.0, tipped=(), crush: float = 0.0, no_thumb: bool = False,
                duration_s: float | None = None) -> Log:
    """A scripted attempt. Default = the ideal: right hand moves the right shoe, then the left hand the left shoe, each
    grasped from above (thumb on one side wall, fingers on the other), lifted, turned toes-away in one smooth arc, set
    down on its half of the rack, released; both hands home. Keywords:
      order / together (both shoes at once) / hands ({shoe: "R"|"L"}); slow: time scale; return_home=False;
      push: shoes slid along at their start height to the rack spot (never lifted); push_after: lifted, set down on the
      rack 10 cm short (toward the front), then slid back into place; drop: released 15 cm above the rack;
      stops: intermediate stops of 0.4 s in every carry; toes_sideways: set down with the toe pointing outward (45 deg
      off); on_table: set down on the table in front of the rack instead; apart: extra sideways distance (m) of each
      shoe from the middle; tipped: set down lying on its side on the rack; crush: extra grip force (N); no_thumb: the
      grasp is palm + index + middle, no thumb."""
    k = float(slow)
    hands = dict(hands or {})
    t0 = 0.5 * k
    plain = lambda n: n not in push and n not in push_after and n not in drop
    sched = []
    cur = t0
    for n in order:
        tg = cur + 1.0 * k
        tl = tg + 0.2 * k
        tc = tl + 1.5 * k + (0.4 * k * stops if plain(n) else 0.0)
        tr = tc + (1.1 * k if n in push_after else 0.3 * k)
        sched.append(dict(piece=n, side=hands.get(n, SIDE[n]), t_reach=(t0 if together else cur), tg=tg, tl=tl, tc=tc,
                          tr=tr))
        if together:
            sched[-1].update(tg=t0 + 1.0 * k, tl=t0 + 1.2 * k)
            sched[-1]["tc"] = sched[-1]["tl"] + 1.5 * k + (0.4 * k * stops if plain(n) else 0.0)
            sched[-1]["tr"] = sched[-1]["tc"] + (1.1 * k if n in push_after else 0.3 * k)
        else:
            cur = tr
    t_home0 = max(s_["tr"] for s_ in sched)
    t_home1 = t_home0 + 1.5 * k
    dur = duration_s or (t_home1 + 2.0 * k)
    sy = ShoeSynth(dur)
    t, hz, T = sy.t, sy.hz, sy.T
    fr = lambda a, b: np.arange(int(round(a * hz)), min(T, int(round(b * hz))))
    for n in OBJECTS:
        p, yaw = START[n]
        sy.set_obj(n, p, qz(yaw * DEG))
    support = {n: [(fr(0, dur), "table")] for n in OBJECTS}
    held = {"R": np.zeros(T, bool), "L": np.zeros(T, bool)}
    hand_keys = {"R": [], "L": []}
    holds = []
    for s_ in sched:
        n, side = s_["piece"], s_["side"]
        p0, q0 = sy.obj(n)[0][0].copy(), sy.obj(n)[1][0].copy()
        gp, gyaw = GOAL[n]
        gp = gp.copy()
        gp[0] += np.sign(gp[0]) * apart
        on = "shoe_rack"
        if n in toes_sideways:
            gyaw = gyaw - 45.0 * np.sign(gp[0])
        if n in on_table:
            gp = np.array([gp[0], 0.03 + 0.042, Z_T])
            gyaw = 90.0
            on = "table"
        gq = qz(gyaw * DEG)
        if n in tipped:
            gq = S.qmul(gq, S.qaxis([1, 0, 0], np.pi / 2))
            gp = gp + [0, 0, 0.046]
        tl, tc = s_["tl"], s_["tc"]
        if n in push:
            pz = np.array([gp[0], gp[1], p0[2]])
            pp, qq = track(t, [(0, p0, q0), (tl, p0, q0), (tc, pz, q0)])
            support[n] = [(fr(0, dur), "table")]
        elif n in push_after:
            short = gp - [0.0, 0.10, 0.0]
            pp, qq = track(t, [(0, p0, q0), (tl, p0, q0), (tc, short, gq, (p0 + short) / 2 + [0, 0, 0.10]),
                               (tc + 0.8 * k, gp, gq)])
            support[n] = [(fr(0, tl), "table"), (fr(tc, dur), on)]
        elif n in drop:
            hi = gp + [0, 0, 0.15]
            tf = tc + np.sqrt(2 * 0.15 / 9.81)
            pp, qq = track(t, [(0, p0, q0), (tl, p0, q0), (tc, hi, gq, (p0 + hi) / 2 + [0, 0, 0.10])])
            m = (t >= tc) & (t < tf)
            pp[m] = hi - np.array([0, 0, 1.0]) * (0.5 * 9.81 * (t[m] - tc) ** 2)[:, None]
            pp[t >= tf] = gp
            qq[t >= tc] = gq
            support[n] = [(fr(0, tl), "table"), (fr(tf, dur), on)]
            s_["tr"] = tc
        else:
            if stops:
                keys = [(0, p0, q0), (tl, p0, q0)]
                seg = 1.5 * k / (stops + 1)
                tm = tl
                for i in range(stops):
                    a = (i + 1) / (stops + 1)
                    pm = p0 + a * (gp - p0) + [0, 0, 0.10]
                    qm = S.qslerp(q0, gq, a)
                    tm += seg
                    keys += [(tm, pm, qm), (tm + 0.4 * k, pm, qm)]
                    tm += 0.4 * k
                keys += [(tc, gp, gq)]
            else:
                keys = [(0, p0, q0), (tl, p0, q0), (tc, gp, gq, (p0 + gp) / 2 + [0, 0, 0.10])]
            pp, qq = track(t, keys)
            support[n] = [(fr(0, tl), "table"), (fr(tc, dur), on)]
        sy.set_obj(n, pp, qq)
        pp, qq = sy.obj(n)
        fg = int(round(s_["tg"] * hz))
        hq = sy.HAND_REST_Q[side]
        hp = pp[fg] + [0.0, 0.05, 0.13]
        off_p, off_q = attach(pp[fg], qq[fg], hp, hq)
        fh = fr(s_["tg"], s_["tr"])
        holds.append((side, n, fh, off_p, off_q, s_))
        rel_p, _ = follow(pp[fh[-1]:fh[-1] + 1], qq[fh[-1]:fh[-1] + 1], off_p, off_q)
        hand_keys[side] += [(s_["t_reach"], None, None), (s_["tg"], hp, hq), (s_["tr"], rel_p[0], hq)]
        held[side][fh] = True
    for side in "RL":
        last = (sy.HAND_REST[side], sy.HAND_REST_Q[side])
        out = []
        for (tk, pk, qk) in hand_keys[side]:
            if pk is None:
                out.append((tk, last[0], last[1]))
            else:
                out.append((tk, pk, qk))
                last = (pk, qk)
        if return_home and hand_keys[side]:
            out.append((t_home1, sy.HAND_REST[side], sy.HAND_REST_Q[side]))
        keys = [(0.0, sy.HAND_REST[side], sy.HAND_REST_Q[side])] + sorted(out, key=lambda x: x[0])
        hp, hq = track(t, keys)
        sy.set_hand(side, hp, hq)
    for side, n, fh, off_p, off_q, s_ in holds:
        pp, qq = sy.obj(n)
        hp, hq = follow(pp[fh], qq[fh], off_p, off_q)
        sy.set_hand(side, hp, hq, fh)
    rest = {}
    for s in "LR":
        if not hand_keys[s]:
            rest[s] = np.ones(T, bool)
        else:
            rest[s] = (~held[s] & (t < t0 + 0.05)) | ((~held[s] & (t >= t_home1)) if return_home else np.zeros(T, bool))
    _body_contacts(sy, rest)
    for n in OBJECTS:
        for frames, on in support[n]:
            sy.rest(n, on, frames)
    for side, n, fh, off_p, off_q, s_ in holds:
        pp = sy.obj(n)[0]
        if n in push:
            palm = "RightHand" if side == "R" else "LeftHand"
            sy.contact(palm, n, fh, pp[fh] + [0.0, -0.05, 0.04], [0, 1.0, 0], 6.0)
            continue
        links = NO_THUMB[side] if no_thumb else GRIP[side]
        for i, l in enumerate(links):
            sy.contact(l, n, fh, pp[fh] + [0.0, 0.08, 0.04], [1.0 if i == 0 else -1.0, 0, 0], 3.0 + crush / len(links))
    return sy.build()


EXPLOITS = {
    "push_right": ({"push": ("shoe_right",)}, {"events_none": ["E2"], "zero": ["X1", "X3", "X4"]}),
    "push_both": ({"push": ("shoe_right", "shoe_left")}, {"events_none": ["E2", "E4"], "max_total": 12}),
    "push_after_left": ({"push_after": ("shoe_left",)}, {"zero": ["X2", "X4"]}),
    "drop_right": ({"drop": ("shoe_right",)}, {"lost_includes": ["X1", "X4", "C1", "C3"]}),
    "toes_sideways": ({"toes_sideways": ("shoe_right",)}, {"lost_includes": ["X1", "X3", "X4"]}),
    "left_on_table": ({"on_table": ("shoe_left",)}, {"zero": ["X3", "X4"], "lost_includes": ["X2"]}),
    "apart": ({"apart": 0.06}, {"lost": {"X3": 5.5, "X4": 10.0}}),
    "tipped": ({"tipped": ("shoe_left",)}, {"zero": ["X2", "X4"]}),
    "stop_go": ({"stops": 2}, {"lost": {"M4": 5.0}}),
    "crush": ({"crush": 120.0}, {"lost": {"C4": 4.0}}),
    "no_thumb": ({"no_thumb": True}, {"lost": {"C2": 8.0}}),
    "slow": ({"slow": 5.0}, {"lost": {"M3": 4.0}}),
    "no_return": ({"return_home": False}, {"lost_includes": ["M7", "M3"]}),
}
