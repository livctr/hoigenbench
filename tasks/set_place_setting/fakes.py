"""Synthetic set_place_setting logs (no simulator) for the rubric tests and taskcheck: docs/AUTHORING.md section 9.

    null_log()                  hands rest on the thighs, nothing moves
    success_log()               a scripted ideal: napkin, fork, knife, plate each lifted, carried, turned, set down
    success_log(**kw)           targeted failures and fakes (keywords in success_log's docstring)
    EXPLOITS                    {name: (kwargs, expectations)} run by tests/test_rubric_set_place_setting.py

Kinematics as tests/fixtures/synth.py (SOMA-X link names, min-jerk keyframe tracks, the hand rigidly attached to the
piece it holds). Scene numbers follow task.yaml and the catalog entries (placemat 457 x 305 x 3 mm at (0, 0.1775);
plate r 129 mm, top 24 mm, at (0.37, 0.17); napkin 254 x 85 x 6 mm; fork 198 mm; knife 215 mm, edge on its +y side).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_TESTS = Path(__file__).resolve().parents[2] / "tests"
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from fixtures.synth import HZ, I4, LINKS, PARENTS, Synth, attach, follow, frame_q, qz, track  # noqa: E402

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.rubric import signals as S  # noqa: E402

DEG = np.pi / 180
Z_T = 0.74
OBJECTS = ["placemat", "plate", "napkin", "fork", "knife"]
ENTITIES = LINKS + OBJECTS + ["table", "chair", "floor"]
AABB = {"placemat": ([-0.2285, -0.1525, 0.0], [0.2285, 0.1525, 0.003]),
        "plate": ([-0.129, -0.129, 0.0], [0.129, 0.129, 0.024]),
        "napkin": ([-0.127, -0.0425, 0.0], [0.127, 0.0425, 0.006]),
        "fork": ([-0.0989, -0.0125, 0.0], [0.099, 0.0125, 0.0129]),
        "knife": ([-0.1075, -0.01, 0.0], [0.1075, 0.01, 0.008])}
CATALOG = {"placemat": "placemat_rect", "plate": "dinner_plate_shell", "napkin": "folded_napkin", "fork": "dinner_fork",
           "knife": "table_knife_edged"}
MASS = {"placemat": 0.08, "plate": 0.279, "napkin": 0.05, "fork": 0.034, "knife": 0.031}
MAT = np.array([0.0, 0.1775, Z_T])
START = {"placemat": (MAT, 0.0), "plate": (np.array([0.37, 0.17, Z_T]), 0.0),
         "napkin": (np.array([0.37, 0.2325, Z_T + 0.024]), 0.0), "fork": (np.array([0.37, 0.14, Z_T + 0.024]), 0.0),
         "knife": (np.array([0.37, 0.10, Z_T + 0.024]), 0.0)}
GOAL = {"napkin": (np.array([-0.1765, 0.1775, Z_T + 0.003]), 90.0),
        "fork": (np.array([-0.1765, 0.170, Z_T + 0.009]), 90.0),
        "knife": (np.array([0.155, 0.1775, Z_T + 0.003]), 90.0),
        "plate": (np.array([0.0, 0.1775, Z_T + 0.003]), 0.0)}
# what each piece rests on at the start and at its goal
REST_ON = {"plate": "table", "napkin": "plate", "fork": "plate", "knife": "plate", "placemat": "table"}
GOAL_ON = {"plate": "placemat", "napkin": "placemat", "fork": "napkin", "knife": "placemat"}
GRIP_LINKS = {"R": ("RightHandThumb3", "RightHandIndex4", "RightHandMiddle4"),
              "L": ("LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4")}


def ps_constants() -> dict:
    objs = {}
    for n in OBJECTS:
        objs[n] = {"entity": n, "kind": "grasp_object", "builder": "grasp_object", "catalog": CATALOG[n],
                   "mass": MASS[n], "aabb": [list(AABB[n][0]), list(AABB[n][1])], "up_axis": [0, 0, 1],
                   "front_axis": [1, 0, 0]}
    return {
        "task": "set_place_setting",
        "world": {"up": [0, 0, 1], "subject_facing": [0, 1, 0], "gravity": -9.81},
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40,
                  "seat_polygon": [[-0.23, -0.545], [0.23, -0.545], [0.23, -0.095], [-0.23, -0.095]]},
        "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.2, "stature_m": 1.729},
        "objects": objs,
        "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"],
    }


class PSSynth(Synth):
    """Synth with this task's objects and entities, no particles."""

    def __init__(self, duration_s: float, hz: int = HZ):
        self.hz = hz
        self.T = int(round(duration_s * hz))
        self.t = np.arange(self.T) / hz
        self.C = ps_constants()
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

    def rest(self, piece, on, frames, force=None):
        """Resting contact of a piece on a support (normal down from the piece)."""
        frames = np.asarray(frames, dtype=np.int64)
        if frames.size == 0:
            return
        p = self.obj(piece)[0][frames]
        f = MASS[piece] * 9.81 if force is None else force
        self.contact(piece, on, frames, p, [0, 0, -1.0], f)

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


def _body_contacts(sy: PSSynth, rest: dict):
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


def _static(sy: PSSynth):
    for n in OBJECTS:
        p, yaw = START[n]
        sy.set_obj(n, p, qz(yaw * DEG))


def null_log(duration_s: float = 10.0) -> Log:
    sy = PSSynth(duration_s)
    _static(sy)
    allf = np.arange(sy.T)
    _body_contacts(sy, {"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    for n in OBJECTS:
        sy.rest(n, REST_ON[n], allf)
    return sy.build()


def success_log(*, order=("napkin", "fork", "knife", "plate"), hands=None, slow: float = 1.0,
                return_home: bool = True, push=(), push_after=(), drop=(), throw=(), stops: int = 0,
                knife_reversed: bool = False, fork_toward_person: bool = False, fork_beside_napkin: bool = False,
                plate_offset=(0.0, 0.0), mat_dragged: float = 0.0, crush: float = 0.0, grip=("thumb",),
                plate_tilted: bool = False, nothing: bool = False, duration_s: float | None = None,
                pull_plate: float = 0.0) -> Log:
    """A scripted attempt. Default = the ideal: right hand, napkin -> fork -> knife -> plate, each lifted by a
    thumb-index-middle pinch, carried in one smooth arc while turned to its goal yaw, set down gently, released.
    Keywords:
      order: the order of the pieces; hands: {piece: "R"|"L"} (default all "R");
      slow: time scale; return_home=False: the hands stay where they released the last piece;
      push: pieces slid along the table to their goal instead of lifted (the hand's palm on the piece's side);
      push_after: pieces lifted and set down 10 cm short of the goal, then slid the rest of the way;
      drop: pieces released 15 cm above their goal (they fall: impact ~1.7 m/s);
      throw: pieces released mid-carry 20 cm before the goal and land there (a toss);
      stops: intermediate stops of 0.4 s in every carry;
      knife_reversed: the knife set down with its edge away from the plate (rolled over);
      fork_toward_person: the fork set down tines toward the person; fork_beside_napkin: the fork lies on the table
        3 cm left of the napkin, not on it;
      plate_offset: (dx, dy) of the plate's goal from the placemat's centre; plate_tilted: the plate ends resting
        tilted 20 deg on the knife's handle;
      mat_dragged: the placemat is dragged this far (m, +x) when the plate is set down;
      pull_plate: the plate is first drawn this far (m) toward the person, flat on the table, in the grasp, before
        its lift (task v3: <= 12 cm allowed);
      crush: extra grip force (N) on every carried piece, or {piece: N}; grip: the links of the pickup grasp ("thumb" = thumb +
        index + middle tips; "fingers" = index + middle + ring tips, no thumb);
      nothing: do nothing (same as null_log but with this function's duration)."""
    k = float(slow)
    seq = [p for p in order]
    hands = dict(hands or {})
    T_ONE = 3.0 * k
    t0 = 0.5 * k
    extra = sum((0.4 * k * stops if (p not in push and p not in push_after and p not in drop and p not in throw)
                 else 0.0) + (0.8 * k if p in push_after else 0.0) for p in seq)
    dur = duration_s or (t0 + T_ONE * len(seq) + extra + 4.0 * k)
    sy = PSSynth(dur)
    _static(sy)
    t, hz = sy.t, sy.hz
    T = sy.T
    allf = np.arange(T)
    if nothing:
        _body_contacts(sy, {"L": np.ones(T, bool), "R": np.ones(T, bool)})
        for n in OBJECTS:
            sy.rest(n, REST_ON[n], allf)
        return sy.build()
    fr = lambda a, b: np.arange(int(round(a * hz)), min(T, int(round(b * hz))))
    # ---- piece trajectories and the hand schedule
    sched = []
    cur = t0
    for piece in seq:
        side = hands.get(piece, "R")
        tg = cur + 1.0 * k              # grasp closes
        tl = tg + (0.2 + (0.8 if piece == "plate" and pull_plate else 0.0)) * k     # lift-off (after the pull)
        plain = piece not in push and piece not in push_after and piece not in drop and piece not in throw
        tc = tl + 1.5 * k + (0.4 * k * stops if plain else 0.0)    # touchdown at the goal
        tr = tc + (1.1 * k if piece in push_after else 0.3 * k)      # release
        sched.append(dict(piece=piece, side=side, t_reach=cur, tg=tg, tl=tl, tc=tc, tr=tr))
        cur = tr
    t_home0 = cur
    t_home1 = cur + 1.5 * k
    support = {n: [] for n in OBJECTS}      # (frames, support) lists
    for n in OBJECTS:
        support[n].append((None, REST_ON[n]))
    held = {"R": np.zeros(T, bool), "L": np.zeros(T, bool)}
    hand_keys = {"R": [(0.0, sy.HAND_REST["R"], sy.HAND_REST_Q["R"])], "L": [(0.0, sy.HAND_REST["L"], sy.HAND_REST_Q["L"])]}
    holds = []                               # (side, piece, frames, off_p, off_q)
    end_on = {}
    for s_ in sched:
        n, side = s_["piece"], s_["side"]
        p0, q0 = sy.obj(n)[0][0].copy(), sy.obj(n)[1][0].copy()
        gp, gyaw = GOAL[n]
        gp = gp.copy()
        if n == "plate":
            gp[:2] += np.asarray(plate_offset, float)
        if n == "fork" and fork_beside_napkin:
            gp = np.array([GOAL["napkin"][0][0] - 0.0425 - 0.03, 0.17, Z_T])
        gq = qz(gyaw * DEG)
        if n == "knife" and knife_reversed:
            gq = S.qmul(gq, S.qaxis([1, 0, 0], np.pi))
        if n == "fork" and fork_toward_person:
            gq = qz(-90 * DEG)
        if n == "plate" and plate_tilted:
            gq = S.qmul(gq, S.qaxis([0, 1, 0], 20 * DEG))
            gp = gp + [0.04, 0.0, 0.02]
        tl, tc = s_["tl"], s_["tc"]
        if n in push:
            # slide along the table from the start to the goal at the table height (never lifted)
            pz = np.array([gp[0], gp[1], p0[2]])
            keys = [(0, p0, q0), (tl, p0, q0), (tc, pz, q0)]
            pp, qq = track(t, keys)
            sy.set_obj(n, pp, qq)
            support[n] = [(fr(0, dur), REST_ON[n])]
            end_on[n] = REST_ON[n]
        elif n in push_after:
            short = gp - [0.0, 0.10, 0.0]
            keys = [(0, p0, q0), (tl, p0, q0), (tc, short, gq, (p0 + short) / 2 + [0, 0, 0.08]), (tc + 0.8 * k, gp, gq)]
            pp, qq = track(t, keys)
            sy.set_obj(n, pp, qq)
            support[n] = [(fr(0, tl), REST_ON[n]), (fr(tc, dur), GOAL_ON[n])]
            end_on[n] = GOAL_ON[n]
        elif n in drop:
            hi = gp + [0, 0, 0.15]
            tf = tc + np.sqrt(2 * 0.15 / 9.81)
            keys = [(0, p0, q0), (tl, p0, q0), (tc, hi, gq, (p0 + hi) / 2 + [0, 0, 0.08])]
            pp, qq = track(t, keys)
            m = (t >= tc) & (t < tf)
            pp[m] = hi - [0, 0, 1] * (0.5 * 9.81 * (t[m] - tc) ** 2)[:, None]
            pp[t >= tf] = gp
            qq[t >= tc] = gq
            sy.set_obj(n, pp, qq)
            support[n] = [(fr(0, tl), REST_ON[n]), (fr(tf, dur), GOAL_ON[n])]
            end_on[n] = GOAL_ON[n]
            s_["tr"] = tc
        elif n in throw:
            mid = gp + [0.0, -0.20, 0.10]
            keys = [(0, p0, q0), (tl, p0, q0), (tc - 0.5 * k, mid, gq, (p0 + mid) / 2 + [0, 0, 0.06])]
            pp, qq = track(t, keys)
            m = t >= tc - 0.5 * k
            u = np.clip((t[m] - (tc - 0.5 * k)) / (0.4 * k), 0, 1)[:, None]
            pp[m] = mid + u * (gp - mid) + (np.sin(np.pi * u) * 0.05) * np.array([0, 0, 1.0])
            qq[m] = gq
            sy.set_obj(n, pp, qq)
            support[n] = [(fr(0, tl), REST_ON[n]), (fr(tc - 0.1 * k, dur), GOAL_ON[n])]
            end_on[n] = GOAL_ON[n]
            s_["tr"] = tc - 0.5 * k
        else:
            if stops:
                keys = [(0, p0, q0), (tl, p0, q0)]
                seg = 1.5 * k / (stops + 1)
                tm = tl
                for i in range(stops):
                    a = (i + 1) / (stops + 1)
                    pm = p0 + a * (gp - p0) + [0, 0, 0.08]
                    qm = S.qslerp(q0, gq, a)
                    tm += seg
                    keys += [(tm, pm, qm), (tm + 0.4 * k, pm, qm)]
                    tm += 0.4 * k
                keys += [(tc, gp, gq)]
                pp, qq = track(t, keys)
            elif n == "plate" and pull_plate:
                pa = p0 - [0.0, float(pull_plate), 0.0]          # drawn toward the person, flat (task v3)
                keys = [(0, p0, q0), (s_["tg"] + 0.1 * k, p0, q0), (tl, pa, q0), (tc, gp, gq, (pa + gp) / 2 + [0, 0, 0.08])]
                pp, qq = track(t, keys)
            else:
                keys = [(0, p0, q0), (tl, p0, q0), (tc, gp, gq, (p0 + gp) / 2 + [0, 0, 0.08])]
                pp, qq = track(t, keys)
            sy.set_obj(n, pp, qq)
            on = "table" if (n == "fork" and fork_beside_napkin) else GOAL_ON[n]
            if n == "plate" and plate_tilted:
                on = "knife"
            support[n] = [(fr(0, tl), REST_ON[n]), (fr(tc, dur), on)]
            end_on[n] = on
        # the hand: attached to the piece from the grasp to the release, at an offset fixed at the grasp
        pp, qq = sy.obj(n)
        fg = int(round(s_["tg"] * hz))
        hq = sy.HAND_REST_Q[side]
        hp = pp[fg] + [0.0, -0.06, 0.05]
        off_p, off_q = attach(pp[fg], qq[fg], hp, hq)
        fh = fr(s_["tg"], s_["tr"])
        holds.append((side, n, fh, off_p, off_q, s_))
        hand_keys[side].append((s_["t_reach"], None, None))      # placeholder: keep the previous pose until the reach
        hand_keys[side].append((s_["tg"], hp, hq))
        rel_p, _ = follow(pp[fh[-1]:fh[-1] + 1], qq[fh[-1]:fh[-1] + 1], off_p, off_q) if len(fh) else (hp[None], None)
        hand_keys[side].append((s_["tr"], rel_p[0], hq))
        held[side][fh] = True
        t_home0 = max(t_home0, s_["tr"])
        t_home1 = t_home0 + 1.5 * k
    # build the hand tracks (free segments) and overwrite the held windows
    for side in "RL":
        ks = [k_ for k_ in hand_keys[side]]
        out = []
        last = (0.0, sy.HAND_REST[side], sy.HAND_REST_Q[side])
        for (tk, pk, qk) in ks[1:]:
            if pk is None:
                out.append((tk, last[1], last[2]))
            else:
                out.append((tk, pk, qk))
                last = (tk, pk, qk)
        if return_home and len(ks) > 1:
            out.append((t_home1, sy.HAND_REST[side], sy.HAND_REST_Q[side]))
        keys = [(0.0, sy.HAND_REST[side], sy.HAND_REST_Q[side])] + sorted(out, key=lambda x: x[0])
        hp, hq = track(t, keys)
        sy.set_hand(side, hp, hq)
    for side, n, fh, off_p, off_q, s_ in holds:
        pp, qq = sy.obj(n)
        hp, hq = follow(pp[fh], qq[fh], off_p, off_q)
        sy.set_hand(side, hp, hq, fh)
    # placemat dragged by the plate
    if mat_dragged:
        sp = next(s_ for s_ in sched if s_["piece"] == "plate")
        pm, qm = sy.obj("placemat")
        keys = [(0, MAT, I4), (sp["tc"] - 0.3 * k, MAT, I4), (sp["tc"], MAT + [mat_dragged, 0, 0], I4)]
        a, b = track(t, keys)
        sy.set_obj("placemat", a, b)
    # ---- contacts
    rest = {s: ~held[s] & (t < t0 + 0.05) | ~held[s] & (t >= t_home1) if return_home else ~held[s] & (t < t0 + 0.05)
            for s in "LR"}
    for s in "LR":
        if not any(h[0] == s for h in holds):
            rest[s] = np.ones(T, bool)
    _body_contacts(sy, rest)
    for n in OBJECTS:
        for frames, on in support[n]:
            if frames is None:
                frames = allf
            sy.rest(n, on, frames)
    for side, n, fh, off_p, off_q, s_ in holds:
        links = GRIP_LINKS[side] if "thumb" in grip else (
            ("RightHandIndex4", "RightHandMiddle4", "RightHandRing4") if side == "R" else
            ("LeftHandIndex4", "LeftHandMiddle4", "LeftHandRing4"))
        pp = sy.obj(n)[0]
        if n in push:
            palm = "RightHand" if side == "R" else "LeftHand"
            sy.contact(palm, n, fh, pp[fh] + [0.10, 0, 0.01], [-1.0, 0, 0], 4.0)
            continue
        for i, l in enumerate(links):
            cr = crush.get(n, 0.0) if isinstance(crush, dict) else crush
            sy.contact(l, n, fh, pp[fh] + [0.0, -0.01 + 0.01 * i, 0.005], [0, 1.0, 0], 2.0 + cr / len(links))
        if n in push_after:
            # the slide: one fingertip pushes the piece the last 10 cm
            fs = fr(s_["tc"], s_["tc"] + 0.8 * k)
            sy.contact(links[1], n, fs, pp[fs] + [0, -0.01, 0.005], [0, 1.0, 0], 2.0)
    return sy.build()


# exploits / targeted failures: (kwargs, expectations). Expectations: "events_none" must stay undetected, "zero" items
# score 0 (or are gated), "lost" = {item: points} exactly lost against the ideal, "max_total" a ceiling.
EXPLOITS = {
    "push_plate": ({"push": ("plate",)}, {"events_none": ["E8"], "zero": ["X1", "X5"]}),
    # task v3: the plate drawn toward the person before its rim pick is allowed up to PULL_M = 12 cm
    "plate_pulled_to_edge": ({"pull_plate": 0.11}, {"min_total": 97}),
    "plate_slid_far": ({"pull_plate": 0.20}, {"zero": ["X1"]}),
    "push_all": ({"push": ("napkin", "fork", "knife", "plate")},
                 {"events_none": ["E2", "E4", "E6", "E8"], "max_total": 12}),
    "push_after_knife": ({"push_after": ("knife",)}, {"zero": ["X4", "X5"]}),
    "drop_plate": ({"drop": ("plate",)}, {"lost": {"X1": 5.0, "X5": 5.0, "C1": 2.0, "C3": 1.0}}),
    "throw_napkin": ({"throw": ("napkin",)}, {"lost_includes": ["X2", "X5", "C1", "C3"]}),
    "knife_reversed": ({"knife_reversed": True}, {"lost": {"X4": 4.0, "X5": 5.0}}),
    "fork_toward_person": ({"fork_toward_person": True}, {"lost": {"X3": 2.5, "X5": 5.0}}),
    "fork_beside_napkin": ({"fork_beside_napkin": True}, {"lost": {"X3": 5.0, "X5": 5.0}}),
    "plate_off_centre": ({"plate_offset": (0.0, 0.045)}, {"lost": {"X1": 5.0, "X5": 5.0}}),
    "plate_tilted": ({"plate_tilted": True}, {"zero": ["X1", "X5"]}),
    "mat_dragged": ({"mat_dragged": 0.04}, {"lost_includes": ["X6"]}),
    "stop_go": ({"stops": 2}, {"lost": {"M4": 5.0}}),
    "crush": ({"crush": 100.0}, {"lost": {"C4": 4.0}}),
    "plate_rim_need": ({"crush": {"plate": 22.0}}, {"lost": {}}),        # a 28 N rim pinch (the static need)
    "napkin_only": ({"order": ("napkin",)}, {"zero": ["X6"], "max_total": 30}),     # probe: X6 needs a set-down on the mat
    "no_thumb": ({"grip": ("fingers",)}, {"lost": {"C2": 8.0}}),
    "slow": ({"slow": 5.0}, {"lost": {"M3": 4.0}}),
    "no_return": ({"return_home": False}, {"lost_includes": ["M7", "M3"]}),
}
