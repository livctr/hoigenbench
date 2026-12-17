"""dog_food_bowl fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log()
is the scripted ideal: the left hand lifts the lid by its tab to 80 deg and goes home; the right hand grasps the scoop's
handle, plunges the scoop front-down into the pile, rolls it level with a scoopful, lifts it out over the rim, carries it
over the bowl, tips it so the kibble runs into the bowl, carries it back and lays it on the pile, lets go and goes home;
the left hand brings the lid down closed and goes home. Kibble: the scooped pieces ride in the scoop (a grid in its
interior) from the roll to the pour, then land in the bowl (a grid on its floor) 0.15 s after leaving the scoop.
Keyword switches make the exploits."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("dfb_rubric", HERE / "rubric.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
G = 9.81
DEG = np.pi / 180


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qaxis(ax, ang):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]


def handle_layout(fl, side, on="handle"):
    """A power grasp of the scoop's handle from above: palm on its top, the four fingers wrapped under it, the thumb
    along its side (on='rim': the same hand shape on the scoop's side wall instead, for the manner exploit)."""
    sc = fl.obj_const("scoop")
    H = F.SOMA.hand(side)
    a, b, r = np.asarray(sc["handle"]["a"]), np.asarray(sc["handle"]["b"]), float(sc["handle"]["r"])
    c = a + 0.6 * (b - a)
    ax = (b - a) / np.linalg.norm(b - a)
    if on == "rim" and "interior_profile" in sc:     # the cup scoop: its rim on the +y side (away from the handle)
        lo, hi = np.asarray(sc["interior"]["lo"]), np.asarray(sc["interior"]["hi"])
        c = np.array([0.0, hi[1] + 0.0015, hi[2] - 0.004])
        ax = np.array([1.0, 0.0, 0.0])
    elif on == "rim":                                 # the side wall's top edge (scoop frame +x side)
        lo, hi = np.asarray(sc["interior"]["lo"]), np.asarray(sc["interior"]["hi"])
        c = np.array([hi[0] + 0.0015, 0.0, hi[2] - 0.004])
        ax = np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0]) - ax * ax[2]
    up /= np.linalg.norm(up)
    lat = np.cross(ax, up)
    contacts = {H.palm: (c + up * r, -up)}
    for k, f in enumerate(("index", "middle", "ring", "little")):
        contacts[H.fingers[f][1]] = (c + ax * 0.018 * (k - 1.5) - up * r * 0.7 - lat * r * 0.7, up * 0.7 + lat * 0.7)
    contacts[H.distal("thumb")] = (c + lat * r, -lat)
    pq = F.frame_from(-up, ax)
    return {"style": "handle", "palm": (c + up * (r + 0.02), S.qnorm(pq)), "contacts": contacts}


class Lid:
    """The lid's hinge angle drives extra/bin_q and the lid's logged pose (it turns about its hinge axis)."""

    def __init__(self, fl):
        self.fl = fl
        c = fl.obj_const("bin")
        self.axis = np.asarray(c["joint"]["axis_world"], float)
        self.i = fl.oi("bin")
        self.q0 = fl.obj_quat[0, self.i].copy()
        self.q = np.zeros(fl.T)
        self.tab = np.asarray(c["lid"]["tab"]["centre_local"], float)
        self.top = np.array([0.0, -float(c["lid"]["size"][1]) + 0.02, float(c["lid"]["size"][2])])

    def actuate(self, keys):
        fl = self.fl
        for (t0, q0), (t1, q1) in zip(keys[:-1], keys[1:]):
            fr = fl.fr(t0, t1)
            self.q[fr] = q0 + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * (q1 - q0)
            self.q[fl.fr(t1)] = q1
        fl.extra["bin_q"] = self.q.copy()
        for k in range(fl.T):
            fl.obj_quat[k, self.i] = S.qnorm(S.qmul(qaxis(self.axis, self.q[k]), self.q0))

    def world(self, local, t):
        p, q = self.fl.obj_pose("bin", t)
        return p + S.qrot(q, np.asarray(local, float))


def success_log(*, scoop_side: str = "R", lid_side: str = "L", load: float = 1.0, pour: str = "bowl",
                grasp: bool = True, lid_body: bool = True, open_lid: bool = True, close_lid: bool = True,
                lid_hold: bool = False, back: str = "bin", release: bool = True, spill: float = 0.0,
                handover: bool = False, grip_on: str = "handle", crush: float = 1.0,
                bowl_shift: float = 0.0, park: bool = False, unheld_pour: bool = False, tap_after: bool = False,
                lid_squeeze: bool = False, by_hand: bool = False, lid_only: bool = False, slow: float = 1.0,
                return_home: bool = True, duration_s: float = 24.0, hand_extra: int = 0):
    k = float(slow)
    T = lambda v: v * k
    fl = F.FakeLog(rest(), max(duration_s, 22.0 * k + 3.0))
    lid = Lid(fl)
    sc = fl.obj_const("scoop")
    bc = fl.obj_const("bin")
    wc = fl.obj_const("bowl")
    level = int(R.LEVEL_N)
    r = float(bc["particles"]["radius"])
    m_p = float(bc["particles"]["mass_each"])
    Hl = F.SOMA.hand(lid_side)
    # ---- the lid: open (tab lifted by the lid hand)
    t_open0, t_open1 = T(1.4), T(2.4)
    if open_lid:
        tab0 = lid.world(lid.tab, 0.0)
        fl.hand_track(lid_side, [(T(0.4), None, None), (T(1.3), tab0 + [0, -0.02, -0.01], None)], arc=0.05)
        lid.actuate([(t_open0, 0.0), (t_open1, 80 * DEG)])
        if lid_body:
            fl.touch(Hl.distal("index"), "bin", T(1.3), t_open1 + 0.1, lid.tab + [0, 0, -0.005], [0, 0, 1.0],
                     force=3.0, ent="bin")
            fl.touch(Hl.distal("thumb"), "bin", T(1.3), t_open1 + 0.1, lid.tab + [0, -0.007, 0.0], [0, 1.0, 0],
                     force=2.0, ent="bin")
            if lid_squeeze:                               # an opposing 15 N pair on the lid (no net force; hole 2)
                fl.touch(Hl.fingers["middle"][1], "bin", T(1.3), t_open1, lid.tab + [0, 0, 0.005], [0, 0, -1.0],
                         force=15.0, ent="bin")
                fl.touch(Hl.fingers["ring"][1], "bin", T(1.3), t_open1, lid.tab + [0, 0, -0.005], [0, 0, 1.0],
                         force=15.0, ent="bin")
        fl.home(lid_side, t_open1 + 0.3, t_open1 + 1.4)
    if lid_only:
        lid.actuate([(t_open0, 0.0), (t_open1, 80 * DEG), (T(5.0), 80 * DEG), (T(6.0), 0.0)])
        fl.touch(Hl.palm, "bin", T(4.8), T(6.1), lid.top, [0, 0, -1.0], force=3.0, ent="bin")
        fl.hand_track(lid_side, [(T(3.8), None, None), (T(4.8), lid.world(lid.top, T(4.8)) + [0, -0.02, 0], None)])
        fl.home(lid_side, T(6.3), T(7.5))
        return fl.build()
    # ---- the scoop hand: reach, grasp
    s = scoop_side
    o = "L" if s == "R" else "R"
    lay = handle_layout(fl, s, on=grip_on)
    p0, q0 = fl.obj_pose("scoop", 0)
    Y = q0
    pitch = lambda deg: S.qnorm(S.qmul(Y, qaxis([1, 0, 0], deg * DEG)))
    t_g = T(3.4)
    fl.reach(s, "scoop", T(2.3), t_g, lay=lay)
    if not grasp:                                       # the palm drags the scoop out over the rim, never closes
        fl.touch(F.SOMA.hand(s).palm, "scoop", t_g, T(8.0), lay["contacts"][F.SOMA.hand(s).palm][0], [0, 0, -1.0],
                 force=3.0)
    t_rel = T(13.0)
    m_avg = float(sc["mass"]) + 0.5 * level * m_p
    frc = crush * 1.2 * m_avg * G                     # per contact (6 contacts): grip / load ~5 loaded, ~11 empty
    if grasp:
        fl.grasp(s, "scoop", t_g, t_rel if release else fl.t[-1] + 1, lay, force=frc)
    pile_c = np.asarray(bc["interior"]["centre_world"], float)
    rim = float(bc["rim_z_world"])
    top = float(bc["pile_top_world"])
    dig = np.array([pile_c[0] + 0.03, pile_c[1], top + 0.035])
    a = 45 * DEG
    plunge = dig + 0.07 * np.array([-np.cos(a), 0.0, -np.sin(a)])
    bw, _ = fl.obj_pose("bowl", 0)
    over = np.array([bw[0] + 0.03, bw[1], bw[2] + 0.16])
    pour_p = over - [0, 0, 0.02]
    keys = [(T(3.6), p0, q0), (T(4.0), p0 + [0, 0, 0.04], q0), (T(4.8), dig, pitch(-45)), (T(5.6), plunge, pitch(-45)),
            (T(6.6), plunge + [-0.02, 0, 0.02], pitch(15)), (T(7.4), [pile_c[0], pile_c[1], rim + 0.06], pitch(15))]
    if pour == "table":                                 # tipped out onto the table in front of the bowl
        over = np.array([bw[0], bw[1] - 0.17, bw[2] + 0.14])
        pour_p = over
    keys += [(T(8.6), over, pitch(12))]
    t_park = None
    if park:                                            # set down loaded on the table for 2 s, then picked up again
        t_park = T(8.6)
        spot = np.array([bw[0] - 0.02, bw[1] - 0.17, 0.746 + 0.0])
        keys += [(T(9.2), spot, q0), (T(11.2), spot, q0), (T(11.8), over, pitch(12))]
    toff = (T(11.8) - T(8.6)) if park else 0.0
    t_pour0, t_pour1 = T(9.4) + toff, T(10.2) + toff
    keys += [(t_pour0, pour_p, pitch(-100)), (t_pour1, pour_p, pitch(-100)), (T(10.8) + toff, over, pitch(0))]
    if back == "bin":
        rest_p = p0
        keys += [(T(12.0) + toff, [p0[0], p0[1], rim + 0.05], q0), (T(12.8) + toff, rest_p, q0)]
    elif back == "table":
        rest_p = np.array([bw[0] - 0.05, bw[1] - 0.16, 0.746])
        keys += [(T(12.0) + toff, rest_p + [0, 0, 0.05], q0), (T(12.8) + toff, rest_p, q0)]
    elif back == "toss":                                # let go 10 cm over the rim, falls onto the pile
        keys += [(T(12.0) + toff, [p0[0], p0[1], rim + 0.10], q0)]
    t_rel = T(13.0) + toff
    if grasp:
        fl._holds[-1]["t1"] = (T(12.05) + toff if back == "toss" else t_rel) if release else fl.t[-1] + 1
    if handover:                                        # the other hand takes the scoop mid-carry (hole 13)
        fl._holds[-1]["t1"] = T(8.0)
        lay_o = handle_layout(fl, o)
        fl.reach(o, "scoop", T(7.0), T(7.9), lay=lay_o)
        fl.grasp(o, "scoop", T(7.9), t_rel, lay_o, force=frc)
        fl.home(s, T(8.2), T(9.4))
    fl.move("scoop", keys, support_after={"bin": "kibble", "table": "table", "toss": ""}.get(back, ""))
    if back == "toss":
        fl.move("scoop", [(T(12.05) + toff, None, None), (T(12.4) + toff, p0, q0)], support_after="kibble")
    if park:
        sup = fl.support["scoop"]
        sup[fl.fr(T(9.2), T(11.2))] = "table"
    if unheld_pour and grasp:                           # let go with the scoop tipped on the bowl's rim; kibble slides out
        fl._holds[-1]["t1"] = t_pour0 - 0.1             # 2 s later, with no hand on it
        fl.support["scoop"][fl.fr(t_pour0, fl.t[-1] + 1)] = "bowl"
    # ---- kibble: the scooped pieces ride in the scoop from the roll, out at the pour, into the bowl
    P = fl.particles
    n_load = int(round(load * level))
    P0 = P[0].copy()
    d2 = np.sum((P0 - (plunge + [-0.03, 0, -0.02])) ** 2, axis=1)
    chosen = np.argsort(d2)[:n_load]
    lo, hi = np.asarray(sc["interior"]["lo"]), np.asarray(sc["interior"]["hi"])
    grid = [(x, y, z) for z in np.arange(lo[2] + r + 0.001, hi[2] + r, 2.05 * r)
            for y in np.arange(lo[1] + r + 0.001, hi[1] - r, 2.05 * r)
            for x in np.arange(lo[0] + r + 0.001, hi[0] - r + 1e-9, 2.05 * r)]
    if "interior_profile" in sc:                       # the round cup scoop: keep the grid inside its wall
        rin = float(sc["interior_profile"][0][1]) - r - 0.001
        grid = [g for g in grid if g[0] ** 2 + g[1] ** 2 <= rin ** 2]
    grid = np.asarray(grid)
    pk, qk = fl.obj_pose("scoop")
    prof_r = float(wc["inner_radius_bottom"]) - r - 0.003
    z0 = float(wc["interior_profile"][0][0]) + r + 0.001
    bowl_grid = [(x, y, z0 + 2.05 * r * j) for j in range(6) for x in np.arange(-prof_r, prof_r + 1e-9, 2.05 * r)
                 for y in np.arange(-prof_r, prof_r + 1e-9, 2.05 * r) if x * x + y * y <= prof_r ** 2]
    pb, qb = fl.obj_pose("bowl")
    n_sp = int(round(spill * n_load))
    t_ride = T(5.6)
    for j, i in enumerate(chosen):
        loc = grid[j % len(grid)] + [0, 0, 2.05 * r * (j // len(grid))]
        t_out = t_pour0 + 0.3 + 0.5 * j / max(1, n_load) + (2.0 if unheld_pour else 0.0)
        if by_hand:                                     # carried over by the hand, never in the scoop (hole 7)
            fr = fl.fr(T(5.0), T(9.0))
            P[fr, i] = fl.hand_pose(o, T(5.0))[0] + [0, 0, -0.03]
            P[fl.fr(T(9.0)), i] = pb[fl.f(T(9.0))] + S.qrot(qb[fl.f(T(9.0))], bowl_grid[j])
            continue
        fr = fl.fr(t_ride, t_out)
        P[fr, i] = pk[fr] + S.qrot(qk[fr], np.broadcast_to(loc, (len(fr), 3)))
        if pour == "table" or j < n_sp:
            land = np.array([bw[0] - 0.05 + 0.017 * (j % 6), bw[1] - 0.22 + 0.017 * (j // 6 % 6), 0.74 + r])
            P[fl.fr(t_out + 0.15), i] = land
            P[fl.fr(t_out, t_out + 0.15), i] = 0.5 * (P[fl.f(t_out) - 1, i] + land)
        else:
            ff = fl.fr(t_out + 0.15)
            P[ff, i] = pb[ff] + S.qrot(qb[ff], np.broadcast_to(bowl_grid[j], (len(ff), 3)))
            P[fl.fr(t_out, t_out + 0.15), i] = P[fl.f(t_out) - 1, i]
    if hand_extra:            # bin pieces put into the bowl another way (not from the scoop) after the pour
        extra = [i for i in range(len(P0)) if i not in set(int(c) for c in chosen)][:int(hand_extra)]
        prof = wc["interior_profile"]
        r0 = float(prof[0][1]) - 0.012
        for j, i in enumerate(extra):
            a_ = 2 * np.pi * j / len(extra)
            ff = fl.fr(T(10.0))
            P[ff, i] = pb[ff] + S.qrot(qb[ff], np.broadcast_to(
                [0.6 * r0 * np.cos(a_), 0.6 * r0 * np.sin(a_), float(prof[0][0]) + 0.03], (len(ff), 3)))
    # ---- the lid: closed by the lid hand
    t_c0 = T(13.6) + toff
    if close_lid:
        topw = lid.world(lid.top, t_c0)
        fl.hand_track(lid_side, [(t_c0 - 1.0, None, None), (t_c0, topw + [0, -0.03, 0.0], None)], arc=0.05)
        lid.actuate([(t_open0, 0.0), (t_open1, 80 * DEG), (t_c0 + 0.2, 80 * DEG), (t_c0 + 1.2, 0.0)])
        if lid_body:
            fl.touch(Hl.palm, "bin", t_c0, t_c0 + (fl.t[-1] if lid_hold else 1.3), lid.top, [0, 0, -1.0], force=3.0,
                     ent="bin")
        if not lid_hold:
            fl.home(lid_side, t_c0 + 1.5, t_c0 + 2.7)
    if tap_after:
        Hs = F.SOMA.hand(s)
        fl.touch(Hs.distal("index"), "scoop", t_rel + 1.5, t_rel + 1.6, lay["contacts"][Hs.palm][0], [0, 0, -1.0])
    if bowl_shift:
        fl.move("bowl", [(t_pour1 + 0.5, None, None), (t_pour1 + 1.0, bw + [bowl_shift, 0, 0], None)], slide=True)
    if return_home:
        fl.home(s, t_rel + 0.2, t_rel + 1.4)
    return fl.build()


EXPLOITS = {
    "mirrored_hands": {"kw": {"scoop_side": "L", "lid_side": "R"}, "why": "the left hand scoops, the right works the lid "
                       "(either hand, AUTHORING 14.1)", "events": ["E2", "E3", "E4", "E5", "E6", "E7", "E8"],
                       "min_total": 95},
    "handover": {"kw": {"handover": True}, "why": "the right hand takes the scoop out, the left carries it on and pours "
                 "(hole 13)", "events": ["E4", "E5", "E6", "E7"], "min_total": 95},
    "parked_loaded": {"kw": {"park": True, "duration_s": 28.0}, "why": "the loaded scoop set down on the table for 2 s "
                      "on the way, then picked up again (hole 19)", "events": ["E4", "E5", "E6", "E7"], "min_total": 95},
    "dragged_no_grasp": {"kw": {"grasp": False}, "why": "the palm drags the scoop, the hand never closes on it (hole 5: "
                         "the ADL names the tool)", "no_events": ["E3", "E4", "E5"], "zero": ["C1", "X2", "X3", "X4"]},
    "kibble_by_hand": {"kw": {"by_hand": True}, "why": "the kibble carried into the bowl by the hand, the scoop never "
                       "used (hole 7)", "no_events": ["E4", "E5"], "zero": ["X3", "X4"]},
    "lid_ghost": {"kw": {"lid_body": False}, "why": "the lid rises and falls with no body contact (tampered log)",
                  "no_events": ["E2", "E7"], "zero": ["X6", "C4"]},   # v2: X1 removed
    "lid_left_open": {"kw": {"close_lid": False}, "why": "the lid is never closed", "no_events": ["E7", "E8"],
                      "zero": ["X6", "M6"]},
    "lid_held_at_end": {"kw": {"lid_hold": True}, "why": "the hand still rests on the closed lid at the end (hole 9)",
                        "zero": ["X6"]},
    "lid_squeezed": {"kw": {"lid_squeeze": True}, "why": "an opposing 15 N finger pair on the lid's tab (no net force: "
                     "hole 2)", "min_total": 95},
    "scoop_on_table": {"kw": {"back": "table"}, "why": "the scoop left on the table, not put back in the bin",
                       "no_events": ["E6"], "zero": ["X5"]},
    "scoop_tossed": {"kw": {"back": "toss"}, "why": "let go 10 cm over the rim, falls into the bin (hole 7)",
                     "no_events": ["E6"], "zero": ["X5"]},
    "scoop_held_at_end": {"kw": {"release": False}, "why": "the hand never lets go of the scoop (hole 9)",
                          "no_events": ["E6"], "zero": ["X5"]},
    "tap_after_release": {"kw": {"tap_after": True}, "why": "a fingertip tap on the scoop after it is let go (hole 4)",
                          "events": ["E6"], "min_total": 95},
    "poured_on_table": {"kw": {"pour": "table"}, "why": "the scoopful tipped out on the table in front of the bowl",
                        "no_events": ["E5"], "zero": ["X3", "X4", "C6"]},
    "unheld_pour": {"kw": {"unheld_pour": True}, "why": "the scoop left tipped on the bowl's rim; the kibble slides out "
                    "2 s later with no hand on it (hole 7)", "no_events": ["E5"], "zero": ["X3"]},
    "half_scoop": {"kw": {"load": 0.45}, "why": "a 45 % scoopful (partial amount)", "events": ["E4", "E5"],
                   "lost_includes": ["X3"], "min_total": 80},
    "heaped_scoop": {"kw": {"load": 1.3}, "why": "a heaped scoop (130 %): still 'one scoop'", "min_total": 95},
    "spilled": {"kw": {"spill": 0.3}, "why": "30 % of the scoopful lands on the table", "zero": ["X4"]},
    "hand_kibble_dilutes_spill": {"kw": {"spill": 0.3, "hand_extra": 40}, "zero": ["X4"],
                                  "why": "a 30 % spill, then 40 bin pieces put into the bowl another way"},
    "grip_on_scoop_body": {"kw": {"grip_on": "rim"}, "why": "the scoop held by its side wall, not the handle (manner)",
                           "lost_only": ["C1"]},
    "crushing_grip": {"kw": {"crush": 8.0}, "why": "the handle squeezed at ~16x the load", "lost_only": ["C5"]},
    "bowl_dragged": {"kw": {"bowl_shift": 0.08}, "why": "the bowl pushed 8 cm off the mat's middle", "zero": ["C6"]},
    "lid_only": {"kw": {"lid_only": True}, "why": "the lid opened and closed, hands home, nothing else (hole 8: only the "
                 "lid's own items, order and home pay; ~2 of the 5 steps)", "no_events": ["E3", "E4", "E5", "E6"],
                 "zero": ["X2", "X3", "X4", "X5", "X7", "C2", "C6"], "max_total": 35},
    "slow": {"kw": {"slow": 3.0, "duration_s": 70.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the scoop hand stays where it let go (the lid hand returns)", "lost_includes": ["M6"],
                  "no_events": ["E8"]},
}
