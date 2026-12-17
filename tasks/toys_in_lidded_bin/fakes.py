"""Synthetic toys_in_lidded_bin logs (no simulator) for the rubric tests and taskcheck: docs/AUTHORING.md section 9.

    null_log()                  hands rest on the thighs, nothing moves, the lid stays closed
    success_log()               a scripted ideal: R opens the lid by its lip, L puts the plush toy and the left block in,
                                R the right block, R closes the lid gently, hands home
    success_log(**kw)           targeted failures and fakes (keywords in success_log's docstring)
    EXPLOITS                    {name: (kwargs, expectations)} run by tests/test_rubric_toys_in_lidded_bin.py

Scene numbers from task.yaml and hoigenbench/sim/objects/lidded_box.py (box front-face middle at (0.15, 0.06) on the
0.74 m table; 0.40 x 0.25 x 0.20 m; wall 6 mm; lid hinge at (0.15, 0.31, 0.94), axis -x; tab 7.5 mm in front of the
lid's front edge) and the catalog (plush 160 x 120 x 100 mm, 0.10 kg; blocks 26 mm, 10.8 g).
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
BOX_P = np.array([0.15, 0.06, Z_T])
W_, D_, H_, T_ = 0.40, 0.25, 0.20, 0.006
RIM = Z_T + H_
PIVOT = BOX_P + [0.0, D_, H_]
TAB_LOCAL = np.array([0.0, -D_ - 0.0075, 0.005])
EDGE_LOCAL = np.array([0.0, -D_ + 0.01, 0.010])        # where a hand pushes the open lid shut
OBJECTS = ["toy_box", "plush", "block_a", "block_b"]
ENTITIES = LINKS + OBJECTS + ["toy_box_box", "table", "chair", "floor"]
AABB = {"plush": ([-0.08, -0.06, 0.0], [0.08, 0.06, 0.10]), "block_a": ([-0.013] * 2 + [0.0], [0.013] * 2 + [0.026]),
        "block_b": ([-0.013] * 2 + [0.0], [0.013] * 2 + [0.026])}
CATALOG = {"plush": "toy_plush_rigid", "block_a": "toy_block", "block_b": "toy_block"}
MASS = {"plush": 0.10, "block_a": 0.0108, "block_b": 0.0108}
START = {"plush": (np.array([-0.25, 0.18, Z_T]), 30.0), "block_a": (np.array([-0.12, 0.16, Z_T]), 10.0),
         "block_b": (np.array([0.42, 0.20, Z_T]), 25.0)}
FLOOR_Z = Z_T + T_
GOAL = {"plush": (np.array([0.06, 0.185, FLOOR_Z]), 0.0), "block_a": (np.array([0.20, 0.14, FLOOR_Z]), 0.0),
        "block_b": (np.array([0.26, 0.22, FLOOR_Z]), 0.0)}
SIDE = {"plush": "L", "block_a": "L", "block_b": "R"}
GRIP = {"R": ("RightHandThumb3", "RightHandIndex4", "RightHandMiddle4"),
        "L": ("LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4")}
NO_THUMB = {"R": ("RightHand", "RightHandIndex4", "RightHandMiddle4"), "L": ("LeftHand", "LeftHandIndex4", "LeftHandMiddle4")}


def constants() -> dict:
    objs = {n: {"entity": n, "kind": "grasp_object", "catalog": CATALOG[n], "mass": MASS[n],
                "aabb": [list(AABB[n][0]), list(AABB[n][1])], "up_axis": [0, 0, 1]} for n in AABB}
    objs["toy_box"] = {
        "entity": "toy_box", "box_entity": "toy_box_box", "kind": "lidded_box", "parts": ["toy_box", "toy_box_box"],
        "joint": {"name": "toy_box_hinge", "type": "hinge", "units": "rad", "range": [0.0, 95 * DEG], "q_closed": 0.0,
                  "axis_world": [-1, 0, 0], "pivot_world": PIVOT.tolist()},
        "box": {"pos": BOX_P.tolist(), "quat": [1, 0, 0, 0], "outer": [W_, D_, H_], "wall": T_},
        "interior": {"centre_world": [0.15, 0.06 + D_ / 2, Z_T + (T_ + H_) / 2],
                     "half": [W_ / 2 - T_, D_ / 2 - T_, (H_ - T_) / 2], "quat": [1, 0, 0, 0]},
        "lid": {"size": [W_, D_, 0.01], "mass": 0.275, "tab": {"centre_local": TAB_LOCAL.tolist(),
                                                              "half": [0.04, 0.0075, 0.005]}},
        "rim_z_world": RIM}
    return {
        "task": "toys_in_lidded_bin",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40,
                  "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
        "objects": objs,
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }


class ToySynth(Synth):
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
        self.extra = {"toy_box_q": np.zeros(self.T)}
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
        self.contact(piece, on, frames, self.obj(piece)[0][frames], [0, 0, -1.0], MASS[piece] * 9.81)

    def set_lid(self, q):
        self.extra["toy_box_q"] = np.asarray(q, float).copy()
        quat = np.stack([S.qaxis([-1.0, 0.0, 0.0], a) for a in q])
        self.set_obj("toy_box", np.tile(PIVOT, (self.T, 1)), quat)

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
            arrays[f"extra/{k}"] = v.astype(np.float64)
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
    sy = ToySynth(duration_s)
    allf = np.arange(sy.T)
    sy.set_lid(np.zeros(sy.T))
    for n, (p, yaw) in START.items():
        sy.set_obj(n, p, qz(yaw * DEG))
        sy.rest(n, "table", allf)
    _body_contacts(sy, {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    return sy.build()


def success_log(*, order=("plush", "block_a", "block_b"), hands=None, slow: float = 1.0, return_home: bool = True,
                lid_open_deg: float = 90.0, lid_no_hand: bool = False, lid_at_back: bool = False, leave_open: bool = False,
                slam: bool = False, tamper_q: bool = False, drop=(), throw=(), leave=(), push=(), stops: int = 0,
                no_thumb: bool = False, duration_s: float | None = None) -> Log:
    """A scripted attempt. Default = the ideal. Keywords:
      order / hands ({toy: "R"|"L"}); slow: time scale; return_home=False;
      lid_open_deg: how far the lid is opened; lid_no_hand: the lid opens with no hand on it (a mechanism fault / a
      knock: no hand contact); lid_at_back: the hand lifts the lid near its hinge, not by its front lip;
      leave_open: the lid is never closed; slam: the lid is shoved shut at ~6 rad/s and let go just before it lands;
      tamper_q: the logged hinge angle reads closed at the end while the lid's pose stays open (leave_open implied);
      drop: toys let go 15 cm above the rim (fall in); throw: toys let go 30 cm away from the box, flying in;
      leave: toys never picked up; push: toys slid along the table toward the box (never lifted);
      stops: intermediate stops of 0.4 s in every toy carry; no_thumb: toy grasps without the thumb."""
    k = float(slow)
    hands = dict(hands or {})
    seq = [n for n in order if n not in leave]
    t0 = 0.5 * k
    # lid opening: reach 1.0 s, open 1.2 s, release 0.2 s
    t_lr, t_lg, t_lo, t_lrel = t0, t0 + 1.0 * k, t0 + 2.2 * k, t0 + 2.4 * k
    cur = t_lrel
    plain = lambda n: n not in push and n not in drop and n not in throw
    sched = []
    for n in seq:
        tg = cur + 1.0 * k
        tl = tg + 0.2 * k
        tc = tl + 1.5 * k + (0.4 * k * stops if plain(n) else 0.0)
        tr = tc + 0.3 * k
        sched.append(dict(piece=n, side=hands.get(n, SIDE[n]), t_reach=cur, tg=tg, tl=tl, tc=tc, tr=tr))
        cur = tr
    closes = not (leave_open or tamper_q)
    t_cr, t_cg, t_cc, t_crel = cur, cur + 1.0 * k, cur + 2.1 * k, cur + 2.4 * k
    t_end_act = t_crel if closes else cur
    t_home1 = t_end_act + 1.5 * k
    dur = duration_s or (t_home1 + 2.0 * k)
    sy = ToySynth(dur)
    t, hz, T = sy.t, sy.hz, sy.T
    fr = lambda a, b: np.arange(int(round(a * hz)), min(T, int(round(b * hz))))
    # ---- the lid angle
    qo = lid_open_deg * DEG
    keys = [(0, 0.0), (t_lg, 0.0), (t_lo, qo)]
    if closes:
        if slam:                                 # held still, then shoved shut (linear, ~6 rad/s; CHOICE 5 fake fix)
            t_s0 = t_cg + 0.3 * k
            keys += [(t_cg, qo), (t_s0, qo)]
        else:
            keys += [(t_cg, qo), (t_cc, 0.0)]
    qtr = np.zeros(T)
    for (ta, qa), (tb, qb) in zip(keys[:-1], keys[1:]):
        m = (t >= ta) & (t < tb)
        u = np.clip((t[m] - ta) / max(tb - ta, 1e-9), 0, 1)
        qtr[m] = qa + (qb - qa) * u ** 3 * (10 - 15 * u + 6 * u * u)
    qtr[t >= keys[-1][0]] = keys[-1][1]
    if closes and slam:                          # shoved from open to shut in 0.25 s, let go at 10 % of the angle
        t_s0 = t_cg + 0.3 * k
        m = t >= t_s0
        qtr[m] = np.maximum(0.0, qo * (1.0 - (t[m] - t_s0) / 0.25))
    sy.set_lid(qtr)
    if tamper_q:
        sy.extra["toy_box_q"][t >= t_home1] = 0.0
    # ---- toys
    for n, (p, yaw) in START.items():
        sy.set_obj(n, p, qz(yaw * DEG))
    support = {n: [(fr(0, dur), "table")] for n in START}
    held = {"R": np.zeros(T, bool), "L": np.zeros(T, bool)}
    hand_keys = {"R": [], "L": []}
    holds = []
    for s_ in sched:
        n, side = s_["piece"], s_["side"]
        p0, q0 = sy.obj(n)[0][0].copy(), sy.obj(n)[1][0].copy()
        gp, gyaw = GOAL[n]
        gp = gp.copy()
        gq = qz(gyaw * DEG)
        tl, tc = s_["tl"], s_["tc"]
        over = np.array([gp[0], gp[1], RIM + 0.10])
        if n in push:
            pz = np.array([0.0, gp[1], p0[2]]) if p0[0] < 0 else np.array([0.36, gp[1], p0[2]])
            pp, qq = track(t, [(0, p0, q0), (tl, p0, q0), (tc, pz, q0)])
            support[n] = [(fr(0, dur), "table")]
        elif n in drop or n in throw:
            hi = gp + [0, 0, 0.21 + 0.15] if n in drop else gp + [0.0, -0.30, 0.30]
            pp, qq = track(t, [(0, p0, q0), (tl, p0, q0), (tc - 0.4 * k, hi, gq, (p0 + hi) / 2 + [0, 0, 0.12])])
            m = t >= tc - 0.4 * k
            u = np.clip((t[m] - (tc - 0.4 * k)) / (0.35 * k), 0, 1)[:, None]
            pp[m] = hi + u * (gp - hi)
            qq[m] = gq
            support[n] = [(fr(0, tl), "table"), (fr(tc - 0.05 * k, dur), "toy_box_box")]
            s_["tr"] = tc - 0.4 * k
        else:
            if stops:
                keys2 = [(0, p0, q0), (tl, p0, q0)]
                seg = 1.5 * k / (stops + 1)
                tm = tl
                for i in range(stops):
                    a = (i + 1) / (stops + 1)
                    pm = p0 + a * (over - p0) + [0, 0, 0.05]
                    qm = S.qslerp(q0, gq, a)
                    tm += seg
                    keys2 += [(tm, pm, qm), (tm + 0.4 * k, pm, qm, np.array([gp[0], gp[1], RIM + 0.20]))]
                    tm += 0.4 * k
                keys2 += [(tc, gp, gq)]
                pp, qq = track(t, keys2)
            else:                                # one smooth arc up and over the rim, down into the box
                keys2 = [(0, p0, q0), (tl, p0, q0, np.array([gp[0], gp[1], RIM + 0.36])), (tc, gp, gq)]
            pp, qq = track(t, keys2)
            support[n] = [(fr(0, tl), "table"), (fr(tc, dur), "toy_box_box")]
        sy.set_obj(n, pp, qq)
        pp, qq = sy.obj(n)
        fg = int(round(s_["tg"] * hz))
        hq = sy.HAND_REST_Q[side]
        hp = pp[fg] + [0.0, -0.04, 0.09]
        off_p, off_q = attach(pp[fg], qq[fg], hp, hq)
        fh = fr(s_["tg"], s_["tr"])
        holds.append((side, n, fh, off_p, off_q, s_))
        rel_p, _ = follow(pp[fh[-1]:fh[-1] + 1], qq[fh[-1]:fh[-1] + 1], off_p, off_q)
        hand_keys[side] += [(s_["t_reach"], None, None), (s_["tg"], hp, hq), (s_["tr"], rel_p[0], hq)]
        held[side][fh] = True
    # ---- the right hand on the lid (opening; closing)
    lp, lq = sy.obj("toy_box")
    lid_holds = []
    if not lid_no_hand:
        loc = np.array([0.0, -0.03, 0.01]) if lid_at_back else TAB_LOCAL
        fo = fr(t_lg, t_lrel)
        lid_holds.append(("R", fo, loc))
        hp_o = lp[fo[0]] + S.qrot(lq[fo[0]], loc) + [0.0, -0.05, 0.03]
        hand_keys["R"] += [(t_lr, None, None), (t_lg, hp_o, sy.HAND_REST_Q["R"])]
        hp_r = lp[fo[-1]] + S.qrot(lq[fo[-1]], loc) + [0.0, -0.05, 0.03]
        hand_keys["R"] += [(t_lrel, hp_r, sy.HAND_REST_Q["R"])]
    if closes:
        t_cend = t_cg + 0.3 * k + 0.9 * 0.25 if slam else t_crel
        fc = fr(t_cg, t_cend)
        lid_holds.append(("R", fc, EDGE_LOCAL))
        hp_c = lp[fc[0]] + S.qrot(lq[fc[0]], EDGE_LOCAL) + [0.0, -0.05, 0.03]
        hp_ce = lp[fc[-1]] + S.qrot(lq[fc[-1]], EDGE_LOCAL) + [0.0, -0.05, 0.03]
        hand_keys["R"] += [(t_cr, None, None), (t_cg, hp_c, sy.HAND_REST_Q["R"]), (t_cend, hp_ce, sy.HAND_REST_Q["R"])]
    for side in "RL":
        last = (sy.HAND_REST[side], sy.HAND_REST_Q[side])
        out = []
        for (tk, pk, qk) in sorted(hand_keys[side], key=lambda x: x[0]):
            if pk is None:
                out.append((tk, last[0], last[1]))
            else:
                out.append((tk, pk, qk))
                last = (pk, qk)
        if return_home and hand_keys[side]:
            out.append((t_home1, sy.HAND_REST[side], sy.HAND_REST_Q[side]))
        keys3 = [(0.0, sy.HAND_REST[side], sy.HAND_REST_Q[side])] + out
        hp, hq = track(t, keys3)
        sy.set_hand(side, hp, hq)
    for side, n, fh, off_p, off_q, s_ in holds:
        pp, qq = sy.obj(n)
        hp, hq = follow(pp[fh], qq[fh], off_p, off_q)
        sy.set_hand(side, hp, hq, fh)
    for side, fh, loc in lid_holds:
        hp = lp[fh] + S.qrot(lq[fh], np.broadcast_to(loc, (len(fh), 3))) + [0.0, -0.05, 0.03]
        sy.set_hand(side, hp, np.tile(sy.HAND_REST_Q[side], (len(fh), 1)), fh)
        held[side][fh] = True
    rest = {}
    for s in "LR":
        if not hand_keys[s]:
            rest[s] = np.ones(T, bool)
        else:
            rest[s] = (~held[s] & (t < t0 + 0.05)) | ((~held[s] & (t >= t_home1)) if return_home else np.zeros(T, bool))
    _body_contacts(sy, rest)
    for n in START:
        for frames, on in support[n]:
            sy.rest(n, on, frames)
    for side, n, fh, off_p, off_q, s_ in holds:
        pp = sy.obj(n)[0]
        if n in push:
            palm = "RightHand" if side == "R" else "LeftHand"
            sy.contact(palm, n, fh, pp[fh] + [0.0, -0.02, 0.01], [0, 1.0, 0], 3.0)
            continue
        links = NO_THUMB[side] if no_thumb else GRIP[side]
        for i, l in enumerate(links):
            sy.contact(l, n, fh, pp[fh] + [0.0, 0.0, 0.02], [1.0 if i == 0 else -1.0, 0, 0], 2.0)
    for side, fh, loc in lid_holds:
        pts = lp[fh] + S.qrot(lq[fh], np.broadcast_to(loc, (len(fh), 3)))
        for l in GRIP[side][1:3]:
            sy.contact(l, "toy_box", fh, pts, [0, 0, -1.0], 3.0)
    return sy.build()


EXPLOITS = {
    "lid_opens_without_hand": ({"lid_no_hand": True}, {"events_none": ["E2"], "zero": ["X1", "X5", "X6", "C3"]}),
    "lid_left_open": ({"leave_open": True}, {"events_none": ["E9"], "zero": ["X5", "X6", "C4", "M3"]}),
    "q_tampered": ({"tamper_q": True}, {"events_none": ["E9"], "zero": ["X5", "X6"]}),
    "lid_slammed": ({"slam": True}, {"lost": {"C4": 2.63}}),        # shoved shut at ~6.3 rad/s (C4 0 at 8)
    "lid_by_hinge_side": ({"lid_at_back": True}, {"lost": {"C3": 4.0}}),
    "lid_barely_open": ({"lid_open_deg": 40.0}, {"events_none": ["E2"], "zero": ["X1", "X5", "X6"]}),
    "drop_plush": ({"drop": ("plush",)}, {"lost": {"C5": 1.03}}),          # CHOICE 4: let go over the opening = in
    "throw_block": ({"throw": ("block_b",)}, {"lost": {"X4": 4.0, "C5": 0.5}}),   # CHOICE 4: thrown from outside
    "leave_block": ({"leave": ("block_a",)}, {"events_none": ["E5", "E6"], "zero": ["X3", "X6"]}),
    "push_blocks": ({"push": ("block_a", "block_b")}, {"events_none": ["E5", "E7"], "zero": ["X3", "X4", "X6"]}),
    "stop_go": ({"stops": 2}, {"lost": {"M4": 5.0}}),
    "no_thumb": ({"no_thumb": True}, {"lost": {"C2": 6.0}}),
    "slow": ({"slow": 4.0}, {"lost": {"M3": 4.0}}),
    "no_return": ({"return_home": False}, {"lost_includes": ["M7", "M3"]}),
}
