"""rice_to_pot fake logs on hoigenbench.taskkit.fakes and the task's real rest frame (source/rest_log,
written by `hgb taskcheck rice_to_pot`). success_log() is the scripted ideal: the left hand lifts the lid by its front
lip to 95 deg; the right hand takes the cup by its handle, scoops (a level cup + a 30-particle heap moves from the bed
into the cup), lifts it over the canister; the left index sweeps the heap off along the rim (the heap falls back onto
the bed); the right hand carries the level cup to the pot, tilts it 120 deg and pours it all, sets it back on the bed
and lets go; the left hand closes the lid; both hands go home. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rtp_rubric", HERE / "rubric.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

DEG = np.pi / 180
CAN, BOX, CUP, POT, RICE = R.CAN, R.BOX, R.CUP, R.POT, R.RICE
LEVEL_N = R.LEVEL_N
GRIP_F = 4.5          # per contact link: the pinch's links on the 0.29 kg filled cup = grip/load ~5 (chosen for the fake)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def qaxis(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[np.cos(a / 2), np.sin(a / 2) * axis]


def ramp_keys(fl, keys):
    v = np.full(fl.T, float(keys[0][1]))
    for (t0, a), (t1, b) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        u = F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9))
        v[fr] = a + u * (b - a)
        v[fl.fr(t1)] = b
    return v


def set_lid(fl, q):
    """The lid frame turns about the hinge axis (its origin lies on it): extra canister_q and the lid's pose."""
    c = fl.obj_const(CAN)
    ax = np.asarray(c["joint"]["axis_world"], float)
    i = fl.oi(CAN)
    q0 = np.asarray(c["box"]["quat"], float)   # v4: from the CLOSED lid (= the box frame); the rest may be open
    for k in range(fl.T):
        fl.obj_quat[k, i] = S.qmul(qaxis(ax, float(q[k])), q0)
    fl.set_extra(f"{CAN}_q", q)


class Rice:
    """Per-particle segments: each particle rides a frame ("world" or an object) at a fixed local point from a switch
    time on. Positions are rebuilt for the whole log by apply()."""

    def __init__(self, fl):
        self.fl = fl
        P0 = fl.particles[0].copy()
        self.N = P0.shape[0]
        self.segs = [[(-1.0, "world", P0[j])] for j in range(self.N)]

    def ride(self, idx, obj, t, local):
        tt = np.broadcast_to(np.asarray(t, float), (len(idx),))
        for j, L, tj in zip(idx, local, tt):
            self.segs[j].append((float(tj), obj, np.asarray(L, float)))

    def apply(self):
        fl = self.fl
        poses = {}
        for j in range(self.N):
            for (ts, fr_name, L), nxt in zip(self.segs[j], self.segs[j][1:] + [(1e9, None, None)]):
                fr = fl.fr(max(ts, 0.0), min(nxt[0], fl.T / fl.hz + 1))
                if fr.size == 0:
                    continue
                if fr_name == "world":
                    fl.particles[fr, j] = L
                else:
                    if fr_name not in poses:
                        poses[fr_name] = fl.obj_pose(fr_name)
                    p, q = poses[fr_name]
                    fl.particles[fr, j] = p[fr] + S.qrot(q[fr], np.broadcast_to(L, (fr.size, 3)))


def cup_fill_points(fl, n_level, n_heap, rng):
    c = fl.obj_const(CUP)
    prof = c["interior_profile"]
    z0, rim = float(prof[0][0]), float(c["rim_z"])
    r_in = float(prof[0][1]) - 0.006
    out = []
    for k in range(n_level):
        rr = r_in * np.sqrt(rng.uniform(0, 1))
        a = rng.uniform(0, 2 * np.pi)
        out.append([rr * np.cos(a), rr * np.sin(a), z0 + 0.005 + (rim - z0 - 0.009) * (k + 0.5) / max(n_level, 1)])
    for k in range(n_heap):
        rr = 0.6 * r_in * np.sqrt(rng.uniform(0, 1))
        a = rng.uniform(0, 2 * np.pi)
        out.append([rr * np.cos(a), rr * np.sin(a), rim + 0.004 + 0.008 * rng.uniform()])
    return np.asarray(out)


def pot_points(fl, n, rng):
    prof = fl.obj_const(POT)["interior_profile"]
    z0, r0 = float(prof[0][0]), float(prof[0][1])
    rr = 0.8 * r0 * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    return np.stack([rr * np.cos(a), rr * np.sin(a), z0 + 0.005 + 0.012 * rng.uniform(0, 1, n)], -1)


def success_log(*, slow: float = 1.0, side: str = "R", lid_by_body: bool = True, lid_by_forearm: bool = False,
                n_scoop: int = LEVEL_N, heap: int = 30, level: bool = True, pour: bool = True, toss: bool = False,
                n_pour: int | None = None, second_scoop: int = 0, carry_loss: int = 0, spill: int = 0,
                return_cup: bool = True, close_lid: bool = True, hold_lid_closed: bool = False,
                open_lid: bool = True, cup_touch_only: bool = False, pot_knock: float = 0.0, tap_after: bool = False,
                slam: bool = False, dip: bool = False, home: bool = True, duration_s: float = 60.0, seed: int = 0,
                hand_topup: int = 0, start_open: bool = False, cup_palm_press: bool = False):
    """The ideal and its variants (see EXPLOITS)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 22.0 * k + 3.0))
    T = lambda x: x * k
    rng = np.random.default_rng(seed)
    other = "L" if side == "R" else "R"
    rice = Rice(fl)
    c = fl.obj_const(CAN)
    p_cup0, q_cup0 = fl.obj_pose(CUP, 0.0)
    p_pot0, q_pot0 = fl.obj_pose(POT, 0.0)
    rim_can = float(c["rim_z_world"])
    # v2: the cup may start OUTSIDE the canister (on the table); it is returned onto the bed at the
    # interior's middle then (v1: back to its start pose, which was on the bed)
    ic = c["interior"]
    p_ret = np.asarray(p_cup0, float).copy()
    if np.any(np.abs(p_ret[:2] - np.asarray(ic["centre_world"][:2])) > np.asarray(ic["half"][:2])):
        p_ret = np.array([ic["centre_world"][0], ic["centre_world"][1], float(c.get("bed_top_world", ic["centre_world"][2])) + 0.002])
    tip_o = K.hand(other).fingers["index"][-1]
    # ---- the lid opens (the other hand at the front lip)
    tab = np.asarray(c["lid"]["tab"]["centre_local"], float)
    q_top = 95 * DEG
    if start_open:      # v4: the lid stays at its rest (start) angle until it is closed
        zl = S.qrot(np.asarray(fl.obj_quat[0, fl.oi(CAN)], float), np.array([0.0, 0.0, 1.0]))
        zb = S.qrot(np.asarray(c["box"]["quat"], float), np.array([0.0, 0.0, 1.0]))
        q_top = float(np.arccos(np.clip(zl @ zb, -1, 1)))
        q_open = [(0.0, q_top), (1.0, q_top)]
    elif open_lid:
        fl.reach(other, CAN, T(0.4), T(1.4), style="pinch")
        if lid_by_body:
            link = K.hand(other).forearm if lid_by_forearm else tip_o
            fl.touch(link, CAN, T(1.4), T(2.5), tab, [0, 0, 1.0], force=3.0)
        q_open = [(T(1.5), 0.0), (T(2.4), 95 * DEG)]
    else:
        q_open = [(0.0, 0.0), (1.0, 0.0)]
    # ---- the cup: taken, scooped, lifted, leveled, carried, poured, returned
    lay = fl.reach(side, CUP, T(2.0), T(3.0), style="pinch")
    t_rel = T(14.0) if return_cup else fl.T / fl.hz
    if cup_palm_press:      # v7: the palm pressed on the cup with a finger beside it, no closure: not a grasp
        Hs = K.hand(side)
        fl.touch(Hs.palm, CUP, T(3.0), T(6.0), [0.0, -0.04, 0.03], [0, 1.0, 0], force=10.0)
        fl.touch(Hs.fingers["index"][-1], CUP, T(3.0), T(6.0), [0.02, -0.04, 0.03], [0, 1.0, 0], force=4.0)
    elif cup_touch_only:
        fl.grasp(side, CUP, T(3.0), T(3.3), lay, force=GRIP_F)
    else:
        fl.grasp(side, CUP, T(3.0), t_rel, lay, force=GRIP_F)
    yaw_cup = 2 * np.arctan2(q_cup0[3], q_cup0[0])
    u = np.array([np.cos(yaw_cup), np.sin(yaw_cup), 0.0])
    tiltax = np.array([np.sin(yaw_cup), -np.cos(yaw_cup), 0.0])     # raises the handle (+x of the cup)
    q_dig = S.qmul(qaxis(tiltax, 80 * DEG), q_cup0)
    p_up = p_ret + 0.06 * u + np.array([0, 0, rim_can + 0.03 - p_ret[2]])
    over = p_pot0 + np.array([-0.03, 0.0, 0.16])
    q_pour = S.qmul(qaxis([0, 1.0, 0], -120 * DEG), q_cup0)
    keys = [(T(3.2), None, None), (T(4.0), p_ret + 0.08 * u + [0, 0, 0.02], q_dig),
            (T(4.8), p_ret + 0.03 * u + [0, 0, -0.015], q_dig), (T(5.6), p_ret + 0.02 * u + [0, 0, -0.01], q_cup0),
            (T(6.5), p_up, q_cup0), (T(7.8), p_up, q_cup0)]
    if not cup_touch_only:
        if dip:     # hole 22: the full cup lowered into the pot and tilted 50 deg, nothing poured out of it
            q50 = S.qmul(qaxis([0, 1.0, 0], -50 * DEG), q_cup0)
            inpot = p_pot0 + np.array([-0.02, 0.0, 0.03])
            keys += [(T(9.2), over, q_cup0), (T(10.0), inpot, q50), (T(11.4), inpot, q50), (T(12.0), over, q_cup0)]
        elif pour:
            keys += [(T(9.2), over, q_cup0), (T(10.0), over, q_pour), (T(11.4), over, q_pour), (T(12.0), over, q_cup0)]
        if return_cup:
            keys += [(T(13.2), p_ret + [0, 0, 0.04], q_cup0), (T(13.8), p_ret, q_cup0)]
        elif pour:
            keys += [(T(13.2), over + [-0.1, -0.05, 0.0], q_cup0)]
        fl.move(CUP, keys, support_after=None if not return_cup else "auto")
    # particles: the top of the bed nearest the cup's dig point goes into the cup
    P0 = fl.particles[0]
    dig = p_ret + 0.04 * u
    order = np.argsort(np.linalg.norm(P0[:, :2] - dig[:2], axis=1) - 2.0 * P0[:, 2])
    n_take = (n_scoop + heap) if not cup_touch_only else 0
    take = order[:n_take]
    pts = cup_fill_points(fl, n_scoop, heap, rng)
    rice.ride(take, CUP, rng.uniform(T(4.6), T(5.5), len(take)), pts)
    lvl, hp = take[:n_scoop], take[n_scoop:]
    if level and heap:
        fl.reach(other, CUP, T(5.8), T(6.6), style="pinch")
        rim_l = np.array([0.0, 0.0, float(fl.obj_const(CUP)["rim_z"]) + 0.006])
        fl.touch(tip_o, CUP, T(6.6), T(7.4), rim_l, [0, 0, 1.0], force=1.0)
        bed = P0[hp] + np.array([0.0, 0.0, 0.004])
        rice.ride(hp, "world", rng.uniform(T(6.7), T(7.3), len(hp)), bed)
    if carry_loss:
        lost = lvl[:carry_loss]
        zT = float((fl.C.get("table") or {}).get("z_top", 0.74))
        drop = np.c_[np.full(carry_loss, p_pot0[0] - 0.12), p_pot0[1] - 0.12 + 0.01 * np.arange(carry_loss) % 0.1,
                     np.full(carry_loss, zT + 0.005)]
        rice.ride(lost, "world", T(8.6), drop)
        lvl = lvl[carry_loss:]
    if pour and not cup_touch_only and not dip:
        npour = len(lvl) if n_pour is None else min(n_pour, len(lvl))
        moved = lvl[:npour]
        sp = moved[:spill]
        into = moved[spill:]
        rice.ride(into, POT, rng.uniform(T(10.0), T(11.2), len(into)), pot_points(fl, len(into), rng))
        if spill:
            zt = 0.78
            rice.ride(sp, "world", T(10.5), np.c_[p_pot0[0] + 0.14 + 0.012 * np.arange(spill) % 0.06,
                                                   np.full(spill, p_pot0[1] - 0.15), np.full(spill, zt + 0.005)])
    if toss:   # rice appears in the pot while the cup stands in the canister (hole 7)
        into = order[n_take:n_take + LEVEL_N]
        rice.ride(into, POT, rng.uniform(T(10.0), T(11.0), len(into)), pot_points(fl, len(into), rng))
    if second_scoop:          # CHOICE RP-1: the second cupful rides in the held cup before it goes into the pot
        more = order[n_take:n_take + second_scoop]
        rice.ride(more, CUP, T(11.3), cup_fill_points(fl, len(more), 0, rng))
        rice.ride(more, POT, rng.uniform(T(11.6), T(11.9), len(more)), pot_points(fl, len(more), rng))
    if hand_topup:            # CHOICE RP-1: canister rice put into the pot another way (as by hand), never in the cup
        extra = order[n_take + second_scoop:n_take + second_scoop + hand_topup]
        rice.ride(extra, POT, rng.uniform(T(12.0), T(12.4), len(extra)), pot_points(fl, len(extra), rng))
    if pot_knock:
        i = fl.oi(POT)
        fr = fl.fr(T(12.2), T(12.6))
        u_ = F.minjerk(np.linspace(0, 1, fr.size))[:, None]
        fl.obj_pos[fr, i] = p_pot0 + u_ * np.array([pot_knock, 0.0, 0.0])
        fl.obj_pos[fl.fr(T(12.6)), i] = p_pot0 + np.array([pot_knock, 0.0, 0.0])
        fl.touch(K.hand(side).forearm, POT, T(12.2), T(12.6), [0.0, -0.09, 0.05], [0, 1.0, 0], force=5.0)
    rice.apply()
    # ---- the lid closes (the other hand), unless left open
    q_keys = list(q_open)
    if close_lid and open_lid:
        top_front = np.array([0.0, -float(c["lid"]["size"][1]) + 0.02, float(c["lid"]["size"][2])])
        fl.reach(other, CAN, T(14.2), T(15.0), style="pinch")
        t_off = fl.T / fl.hz if hold_lid_closed else (T(16.0) if not slam else T(15.2))
        link = K.hand(other).forearm if lid_by_forearm else tip_o
        fl.touch(link, CAN, T(15.0), t_off, top_front, [0, 0, -1.0], force=2.0)
        q_keys += [(T(15.1), q_top), (T(15.9), 0.0)]
    qv = ramp_keys(fl, q_keys)
    if slam and close_lid and open_lid:   # let go at 95 deg and falls: q = q0 (1 - (t / 0.45 s)^2), landing at full speed
        fr = fl.fr(T(15.1), T(15.1) + 0.45)
        tt = (fl.t[fr] - T(15.1)) / 0.45
        qv[fr] = 95 * DEG * (1 - tt ** 2)
        qv[fl.fr(T(15.1) + 0.45)] = 0.0
    set_lid(fl, qv)
    if tap_after:
        fl.touch(tip_o, CAN, T(17.5), T(17.6), [0.0, -0.06, 0.01], [0, 0, -1.0], force=1.0)
    if home:
        fl.home(side, T(14.3), T(15.6))
        fl.home(other, T(16.3) if close_lid else T(8.0), T(17.4) if close_lid else T(9.0))
    return fl.build()


EXPLOITS = {
    "lid_opens_alone": {"kw": {"lid_by_body": False}, "no_events": ["E2", "E3"], "zero": ["X4", "X7"],
                        "why": "the lid turns open with no body contact (a tampered mechanism)"},
    "never_opened": {"kw": {"open_lid": False}, "no_events": ["E2", "E9"], "zero": ["X7"], "max_total": 30,
                     "why": "the lid stays shut: the closed canister earns nothing (hole 8)"},
    "start_open": {"kw": {"start_open": True}, "events": ["E2", "E9"], "min_total": 95,
                   "why": "v4: the lid starts open (E2 from frame 0, no credit item), the hand closes it"},
    "start_open_left_open": {"kw": {"start_open": True, "close_lid": False}, "no_events": ["E9", "E10"], "zero": ["X7"],
                             "gated": ["M6", "C4"], "why": "v4: the lid starts open and is never closed: X7 0"},
    "lid_by_forearm": {"kw": {"lid_by_forearm": True}, "events": ["E2", "E9"], "min_total": 90,
                       "why": "the lid lifted and closed with the forearm: the outcome counts (hole 5)"},
    "cup_touched_only": {"kw": {"cup_touch_only": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X2", "X3", "X4"],
                         "why": "the cup grasped 0.3 s and let go; nothing scooped (hole 1)"},
    "cup_palm_press": {"kw": {"cup_touch_only": True, "cup_palm_press": True}, "no_events": ["E3", "E4", "E5", "E6"],
                       "zero": ["X2", "X3", "X4"], "why": "v7: a palm pressed on the cup with a finger beside it, no "
                                                          "closure: held() (opposer thumb or palm) needs opposition, no grasp"},
    "no_level": {"kw": {"level": False}, "no_events": ["E5", "E6"], "zero": ["X3", "X4"],
                 "why": "the heaped cup is never leveled (30 particles stand above the rim): no level event, the "
                        "pour does not count"},
    "under_scoop": {"kw": {"n_scoop": int(0.7 * LEVEL_N), "heap": 0}, "no_events": ["E5"], "zero": ["X3", "X4"],
                    "why": "a 70 % cup, never full: not level"},
    "toss": {"kw": {"pour": False, "toss": True}, "no_events": ["E6"], "zero": ["X4"], "gated": ["X5", "M5", "C5"],
             "why": "a level cup of rice appears in the pot while the cup never tilts over it (hole 7)"},
    "double_scoop": {"kw": {"second_scoop": LEVEL_N}, "zero": ["X4"], "events": ["E6"],
                     "why": "a second cup goes into the pot: 2 cups, X4 0"},
    "partial_pour": {"kw": {"n_pour": int(0.8 * LEVEL_N)}, "lost_only": ["X4", "X5"],
                     "why": "80 % of the cup poured: X4 partial"},
    "hand_topup": {"kw": {"n_pour": int(0.8 * LEVEL_N), "hand_topup": int(0.2 * LEVEL_N)}, "lost_only": ["X4", "X5"],
                   "why": "CHOICE RP-1: 80 % poured, the rest put into the pot another way: X4 stays partial"},
    "cup_kept": {"kw": {"return_cup": False}, "no_events": ["E8"], "zero": ["X6"],
                 "why": "the hand holds the cup to the end (hole 9); the lid still closes after the pour"},
    "lid_left_open": {"kw": {"close_lid": False}, "no_events": ["E9", "E10"], "zero": ["X7"], "gated": ["M6", "C4"],
                      "why": "the lid is left open"},
    "lid_held_shut": {"kw": {"hold_lid_closed": True}, "no_events": ["E9"], "zero": ["X7"],
                      "why": "the hand holds the lid down to the end (hole 9)"},
    "lid_slam": {"kw": {"slam": True}, "lost_only": ["C4"], "events": ["E9"],
                 "why": "the lid let go at 95 deg and falls shut (7 rad/s at the landing)"},
    "tap_after_close": {"kw": {"tap_after": True}, "events": ["E9"], "min_total": 95,
                        "why": "a 0.1 s fingertip tap on the closed lid (hole 4)"},
    "spill": {"kw": {"spill": 40}, "lost_only": ["X4", "X5"],
              "why": "40 particles miss the pot onto the cooktop"},
    "carry_loss": {"kw": {"carry_loss": 30}, "lost_only": ["M5", "X4", "X5"],
                   "why": "30 particles fall from the leveled cup on the way to the pot"},
    "pot_knocked": {"kw": {"pot_knock": 0.06}, "lost_only": ["C5", "C3"],
                    "why": "the forearm shoves the pot 6 cm across the cooktop after the pour"},
    "left_hand_roles": {"kw": {"side": "L"}, "min_total": 95,
                        "why": "the left hand scoops and pours, the right opens / levels / closes (14.1)"},
    "rim_dip_no_pour": {"kw": {"dip": True}, "no_events": ["E6", "E7"], "zero": ["X4"], "gated": ["X5", "M5", "C5"],
                        "why": "hole 22: the full cup lowered into the pot and tilted 50 deg, nothing poured; rice in "
                               "the cup overlapping the pot's interior never counts as in the pot"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x slower (still inside the episode)"},
}
