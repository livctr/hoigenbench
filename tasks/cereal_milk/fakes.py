"""cereal_milk fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log of the v2 scene:
the bowl, the box with its flap (extra/cereal_box_q) and the bag's top (part `liner`, extra/liner_q),
the jug and its cap (object "jug_cap"), the particles: 360 cereal in the box, 650 milk in the jug;
constants["planned_particles"] gives the index ranges and the volume each stands for). Nothing is grafted since v2
(before it the liner film, the cap and the particles were planned parts). EXPLOITS lists the fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
DEG = np.pi / 180
LINER_OPEN = 120 * DEG                    # the fakes fold the bag's top open to 120 deg (range 0-125; was 150 of 0-180)


def _base():
    return F.rest_log(HERE / "source" / "rest_log")


def _pose(rl, name):
    i = rl.meta["object_names"].index(name)
    return np.asarray(rl.arrays["obj_pos"][0][i], float), np.asarray(rl.arrays["obj_quat"][0][i], float)


def cap_seat_pos(rl):
    """The cap's seated place = its rest position (the rubric's cap_seat is relative to frame 0)."""
    return _pose(rl, "jug_cap")[0]


def rest():
    return _base()


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def _mj(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def success_log(*, flap_by_hand: bool = True, unroll: bool = True, liner_by_hand: bool = True, close_bag: bool = True,
                pour_n: int = 200, box_tilt_deg: float = 100.0,
                cereal_magic: bool = False, close_box: bool = True, cap_off: bool = True, milk_n: int = 430,
                recap: bool = True, spill_n: int = 0, jerk_pour: bool = False, jug_by_body: bool = False,
                drop_jug: bool = False, slow: float = 1.0, return_home: bool = True, duration_s: float = 24.0,
                dip_mouth: bool = False, lid_touch_N: float = 1.0, recap_mode: str = "screw", tamper_thread: bool = False):
    """The scripted ideal and its variants (see EXPLOITS)."""
    k = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 20.0 * k + 2.0))
    T, t = fl.T, fl.t
    R, L = SOMA.hand("R"), SOMA.hand("L")
    ts = {n: v * k for n, v in dict(f0=0.6, f1=1.6, f2=2.2, u0=2.4, u1=3.4, b0=3.4, b1=4.2, mv=4.8, tl=5.8, pe=6.8,
                                    ut=7.8, bk=8.4, r0=8.6, r1=9.6, fc=10.2, j0=8.0, j1=9.0, c0=10.4, c1=11.0, c2=12.0,
                                    c3=12.6, jl=13.6, jt=14.2, je=15.2, jb=16.0, cb0=16.0, cb1=17.0, rel=17.2,
                                    hR0=17.4, hR1=18.8, hL0=17.4, hL1=18.8).items()}
    pbx, qbx = fl.obj_pose("cereal_box", 0)
    pb, qb = fl.obj_pose("bowl", 0)
    pj, qj = fl.obj_pose("jug", 0)
    # ---- flap --------------------------------------------------------------------------------------------------------
    q = np.where(t >= ts["f1"], 120 * DEG * _mj(t, ts["f1"], ts["f2"]), 0.0)        # v6: inside the 0-125 stop (was 150)
    if close_box:
        q = np.where(t >= ts["r1"], 120 * DEG * (1 - _mj(t, ts["r1"], ts["fc"])), q)
    fl.set_extra("cereal_box_q", q)
    top = pbx + [0.0, -0.045, 0.30]
    fl.hand_track("R", [(ts["f0"], None, None), (ts["f1"], top, None)], arc=0.08)
    if flap_by_hand:
        fl.touch(R.distal("index"), "cereal_box", ts["f1"], ts["f2"], [0, -0.07, 0.30], [0, 0, 1.0], lid_touch_N,
                 ent="cereal_box_part")
        if close_box:
            fl.touch(R.distal("index"), "cereal_box", ts["r1"], ts["fc"], [0, -0.02, 0.33], [0, 0, -1.0], lid_touch_N,
                     ent="cereal_box_part")
    # ---- box pose: lifted over the bowl and tilted (about y, its opening toward the bowl) ---------------------------
    over = pb + [0.10, 0.02, 0.25]
    q_tilt = S.qmul(S.qaxis([0, 1.0, 0], -box_tilt_deg * DEG), qbx)
    lay = fl.reach("R", "cereal_box", ts["u1"], ts["b1"], style="wrap")
    fl.grasp("R", "cereal_box", ts["b1"], ts["bk"], lay, force=4.0)
    keys = [(ts["b1"], pbx, qbx), (ts["mv"], over, qbx), (ts["tl"], over, q_tilt)]
    if jerk_pour:
        keys = [(ts["b1"], pbx, qbx), (ts["mv"], over, qbx), (ts["mv"] + 0.25, over, q_tilt)]
    keys += [(ts["pe"], over, q_tilt), (ts["ut"], over, qbx), (ts["bk"], pbx, qbx)]
    fl.move("cereal_box", keys, support_after="table")
    pbt, qbt = fl.obj_pose("cereal_box")
    # ---- the bag's top (extra/liner_q; hinged at the back wall): closed -> open -> closed -----
    of = np.zeros(T)
    shut = close_box and close_bag
    if unroll:
        of = np.where(t >= ts["u0"], _mj(t, ts["u0"], ts["u1"]), of)
        if shut:
            of = np.where(t >= ts["r0"], 1 - _mj(t, ts["r0"], ts["r1"]), of)
        if liner_by_hand:
            fl.touch(R.distal("thumb"), "cereal_box", ts["u0"], ts["u1"], [0, 0.0, 0.30], [0, 0, -1.0], lid_touch_N, ent="liner")
            if shut:
                fl.touch(R.distal("thumb"), "cereal_box", ts["r0"], ts["r1"], [0, 0.0, 0.30], [0, 0, -1.0], lid_touch_N,
                         ent="liner")
    fl.set_extra("liner_q", LINER_OPEN * of)
    # ---- particles -------------------------------------------------------------------------------------------------
    P = fl.particles.copy()
    n_c = int(fl.C["planned_particles"]["milk"][0])               # the first milk particle (after the cereal)
    rng = np.random.default_rng(7)
    (z0, r0), (z1, r1) = (0.006, 0.046), (0.053, 0.0795)

    def bowl_pts(n, zlo, zhi):
        z = rng.uniform(zlo, zhi, n)
        rr = (r0 + (np.clip(z, z0, z1) - z0) * (r1 - r0) / (z1 - z0) - 0.006) * np.sqrt(rng.uniform(0, 1, n))
        a = rng.uniform(0, 2 * np.pi, n)
        return pb + S.qrot(np.broadcast_to(qb, (n, 4)), np.c_[rr * np.cos(a), rr * np.sin(a), z])

    if pour_n and (unroll or cereal_magic):
        dest = bowl_pts(pour_n, 0.008, 0.050)
        t_arr = np.linspace(ts["tl"], ts["pe"], pour_n) if not cereal_magic else np.full(pour_n, ts["tl"])
        for i in range(pour_n):
            P[t >= t_arr[i], i] = dest[i]
    if spill_n:
        sp = pb + np.c_[rng.uniform(0.12, 0.2, spill_n), rng.uniform(-0.05, 0.05, spill_n), np.full(spill_n, 0.004)]
        for i in range(spill_n):
            P[t >= ts["pe"], pour_n + i] = sp[i]
    # ---- jug: the left hand by its handle (local +x), the cap by the right ------------------------------------------
    handle_local = np.array([0.055, 0.0, 0.18]) if not jug_by_body else np.array([-0.04, 0.0, 0.10])
    fl.hand_track("L", [(ts["j0"], None, None), (ts["j1"], pj + S.qrot(qj, handle_local + [0.03, 0, 0]), None)], arc=0.06)
    fl.grasp("L", "jug", ts["j1"], ts["rel"], {"style": "handle", "palm": (handle_local + [0.03, 0, 0], np.array([1.0, 0, 0, 0])),
                                               "contacts": {L.palm: (handle_local + [0.011, 0, 0], np.array([-1.0, 0, 0])),
                                                            L.distal("thumb"): (handle_local + [0, 0.011, 0], np.array([0, -1.0, 0])),
                                                            L.fingers["index"][1]: (handle_local - [0.011, 0, 0], np.array([1.0, 0, 0])),
                                                            L.fingers["middle"][1]: (handle_local - [0.011, 0, 0.02], np.array([1.0, 0, 0]))}},
             force=6.0)
    over_j = pb + [-0.12, 0.0, 0.22]
    q_jt = S.qmul(S.qaxis([0, 1.0, 0], 70 * DEG), qj)
    fl.move("jug", [(ts["c3"], pj, qj), (ts["jl"], over_j, qj), (ts["jt"], over_j, q_jt), (ts["je"], over_j, q_jt),
                    (ts["je"] + 0.4, over_j, qj), (ts["jb"], pj + ([0, 0, 0.04] if drop_jug else [0, 0, 0]), qj)],
            support_after=None if drop_jug else "table")
    if drop_jug:
        fl.move("jug", [(ts["jb"], pj + [0, 0, 0.04], qj), (ts["jb"] + 0.1, pj, qj)], support_after="table")
        f_d = fl.fr(ts["jb"] + 0.1, ts["jb"] + 0.15)
        fl.contact("jug", "table", f_d, np.broadcast_to(pj, (len(f_d), 3)), [0, 0, -1.0], 150.0)
    if milk_n and cap_off:
        dest = bowl_pts(milk_n, 0.010, 0.045)
        t_arr = np.linspace(ts["jt"], ts["je"], milk_n)
        for i in range(milk_n):
            P[t >= t_arr[i], n_c + i] = dest[i]
    fl.particles = P
    seat = cap_seat_pos(rl)
    cap_table = pj + [0.12, -0.14, 0.0]
    cap_table[2] = float(fl.C["table"]["z_top"])
    if cap_off:
        fl.hand_track("R", [(ts["fc"], None, None), (ts["c1"], seat + [0, -0.01, 0.05], None)], arc=0.05)
        keys = [(ts["c1"], seat, qj), (ts["c2"], seat + [0, 0, 0.004], S.qmul(S.qaxis([0, 0, 1.0], -2.0 * np.pi), qj)),
                (ts["c3"], cap_table, qj)]
        # v10: the thread's logged state (bottle.py: engaged, unscrew angle phi; free = phi_eng, not engaged)
        cc = fl.C["objects"]["jug_cap"]
        phi_eng, rise = float(cc["phi_eng"]), float(cc["h_free"]) - float(cc["h_seat"])
        ang = np.where(t >= ts["c1"], phi_eng * _mj(t, ts["c1"], ts["c2"]), 0.0)
        eng = t < ts["c2"]
        start = seat + S.qrot(qj, [0.0, 0.0, rise])              # resting on the thread start, not screwed
        cbm = 0.5 * (ts["cb0"] + ts["cb1"])
        if recap and recap_mode == "screw":
            keys += [(ts["cb0"], cap_table, qj), (cbm, start, qj),
                     (ts["cb1"], seat, S.qmul(S.qaxis([0, 0, 1.0], phi_eng), qj))]
            ang = np.where(t >= cbm, phi_eng * (1 - _mj(t, cbm, ts["cb1"])) + 0.02, ang)
            eng = eng | (t >= cbm)
        elif recap:                                                 # placed on the neck, never turned
            keys += [(ts["cb0"], cap_table, qj), (ts["cb1"], start, qj)]
        if tamper_thread:                                           # the log claims a seated thread, the cap is elsewhere
            ang = np.where(t >= ts["cb1"], 0.0, ang)
            eng = eng | (t >= ts["cb1"])
        fl.set_extra("jug_cap_thread_angle", ang)
        fl.set_extra("jug_cap_thread_engaged", eng.astype(float))
        fl.move("jug_cap", keys, support_after=None)
        for a_, b_ in ((ts["c1"], ts["c3"]),) + (((ts["cb0"], ts["cb1"] + 0.1),) if recap else ()):
            for nm, lp in (("thumb", [0.019, 0, 0.008]), ("index", [-0.019, 0, 0.008])):
                fl.touch(R.distal(nm), "jug_cap", a_, b_, lp, None, 2.0, ent="jug_cap")
        pc, _ = fl.obj_pose("jug_cap")
        for a_, b_ in ((ts["c1"], ts["c3"]),) + (((ts["cb0"], ts["cb1"]),) if recap else ()):
            f_ = fl.fr(a_, b_)
            fl.set_hand("R", pc[f_] + [0, -0.01, 0.05], fl.hand_pose("R")[1][f_], f_, scripted=True)
        f_h = fl.fr(ts["c3"], ts["cb0"] if recap else ts["hR0"])
        fl.set_hand("R", np.broadcast_to(cap_table + [0, -0.01, 0.05], (len(f_h), 3)), fl.hand_pose("R")[1][f_h[0] - 1],
                    f_h, scripted=True)
    if return_home:
        fl.home("R", ts["hR0"], ts["hR1"])
        fl.home("L", ts["hL0"], ts["hL1"])
    log = fl.build()
    if dip_mouth:
        _dip_mouth(log)
    return log


def _dip_mouth(log, n_max: int = 200) -> None:
    """AUTHORING 14 hole 22: on the box's pour frames (tilt > 60 deg) the box is held with its lowest corner
    5 mm over the bowl's rim, the mouth over the bowl, and up to n_max cereal particles that never leave the box lie
    where the box's interior and the bowl's region (frustum + 3 cm heap: the rubric's in-bowl test) overlap."""
    A = log.arrays
    names = list(log.meta["object_names"])
    C = log.constants["objects"]
    ib, iw = names.index("cereal_box"), names.index("bowl")
    P = A["particles"].reshape(A["particles"].shape[0], -1, 3)
    lo, hi = log.constants["planned_particles"]["cereal"]
    (z0, r0), (z1, r1), heap = (0.006, 0.046), (0.053, 0.0795), 0.03
    up = S.qrot(A["obj_quat"][:, ib], np.broadcast_to([0, 0, 1.0], (len(P), 3)))
    il = np.asarray(C["cereal_box"]["interior_local"], float)
    g = np.stack(np.meshgrid(*[np.linspace(il[0, k] + 0.004, il[1, k] - 0.004, n) for k, n in ((0, 20), (1, 8), (2, 60))],
                             indexing="ij"), -1).reshape(-1, 3)
    op_l = np.asarray(C["cereal_box"]["opening_local"], float)
    still = np.flatnonzero(np.linalg.norm(P[-1, lo:hi] - P[0, lo:hi], axis=-1) < 0.03) + lo
    cn = np.array(np.meshgrid(*zip(*il))).T.reshape(-1, 3) - op_l
    for f in np.flatnonzero(up[:, 2] < np.cos(np.radians(60.0))):
        q, pw = A["obj_quat"][f, ib], A["obj_pos"][f, iw]
        low = S.qrot(np.broadcast_to(q, (8, 4)), cn)[:, 2].min()
        o = np.array([pw[0], pw[1], pw[2] + z1 + 0.005 - low])
        A["obj_pos"][f, ib] = o - S.qrot(q, op_l)
        W = o + S.qrot(np.broadcast_to(q, (len(g), 4)), g - op_l)
        L = W - pw
        rmax = r0 + (np.clip(L[:, 2], z0, z1) - z0) * (r1 - r0) / (z1 - z0)
        ok = (L[:, 2] >= z0 - 0.002) & (L[:, 2] <= z1 + heap) & (np.hypot(L[:, 0], L[:, 1]) <= rmax)
        pts = W[ok][np.argsort(W[ok][:, 2])][:min(n_max, len(still))]
        P[f, still[:len(pts)]] = pts
    A["particles"] = P.reshape(A["particles"].shape)


EXPLOITS = {
    "flap_opens_by_itself": {"kw": {"flap_by_hand": False}, "why": "the logged flap opens with no hand on it",
                             "no_events": ["E2"], "zero": ["X1"]},
    "lids_lifted_lightly": {"kw": {"lid_touch_N": 0.03}, "why": "v3: the flap and the bag top turned by a finger at "
                            "0.03 N (about what their 0.002 N m creases resist): opened by a hand",
                            "events": ["E2", "E3", "E4", "E5"], "min_total": 95.0},
    "lids_grazed": {"kw": {"lid_touch_N": 0.005}, "why": "v3: hand records of 0.005 N on the lids (a quarter of what "
                    "turns them) while they open: not a hand opening them", "no_events": ["E2"], "zero": ["X1"]},
    "bag_left_rolled": {"kw": {"unroll": False, "cereal_magic": False}, "why": "the bag's top is never opened (nothing "
                        "pours)", "no_events": ["E3", "E4"], "zero": ["X2", "X3"]},
    "bag_opens_by_itself": {"kw": {"liner_by_hand": False}, "why": "v2: the logged bag top opens and shuts with no "
                            "hand on it", "no_events": ["E3", "E4"], "zero": ["X2", "X3"]},
    "bag_left_open": {"kw": {"close_bag": False}, "why": "v2: the flap tucked shut over a bag top left open (150 deg)",
                      "no_events": ["E5"], "zero": ["X4"]},
    "cereal_appears": {"kw": {"unroll": False, "cereal_magic": True}, "why": "cereal appears in the bowl without the bag "
                       "opened or the box poured", "no_events": ["E3", "E4"], "zero": ["X3"]},
    "too_little_cereal": {"kw": {"pour_n": 40}, "why": "a 10 % pour", "no_events": ["E4"], "zero": ["X3"]},
    "mouth_over_rim_10pct": {"kw": {"pour_n": 40, "dip_mouth": True}, "no_events": ["E4"], "zero": ["X3"],
                             "why": "AUTHORING 14 hole 22: a 10 % pour with the box's mouth held just over the rim, the cereal "
                                    "still in the box inside the bowl's region (51.89 before the fix: 88.00)"},
    "box_left_open": {"kw": {"close_box": False}, "why": "bag and flap left open", "no_events": ["E5"], "zero": ["X4"]},
    "cap_never_off": {"kw": {"cap_off": False}, "why": "the cap stays on: no milk", "no_events": ["E6", "E7", "E8"],
                      "zero": ["X5", "X6"]},
    "jug_left_open": {"kw": {"recap": False}, "why": "the cap is left on the table", "no_events": ["E8"], "zero": ["X6"]},
    "cap_placed_not_screwed": {"kw": {"recap_mode": "place"}, "no_events": ["E8"], "zero": ["X6"],
                               "why": "v10: the cap set back on the neck (resting on the thread start, 3.47 mm up) "
                                      "but never turned: not engaged; passed E8 / X6 before v10"},
    "cap_thread_tampered": {"kw": {"recap": False, "tamper_thread": True}, "no_events": ["E8"], "zero": ["X6"],
                            "why": "v10: the logged thread says seated (engaged, 0 deg) while the cap is on the table"},
    # targeted manner failures: exactly their own item is lost
    "spilled": {"kw": {"spill_n": 40}, "why": "40 cereal pieces on the table", "lost_only": ["X7"]},
    "jerky_pour": {"kw": {"jerk_pour": True}, "why": "the box flipped over in 0.25 s", "lost_only": ["M6"]},
    "jug_by_its_body": {"kw": {"jug_by_body": True}, "why": "the jug held by its body, not the handle",
                        "lost_only": {"C2": 6.0}},
    "jug_dropped": {"kw": {"drop_jug": True}, "why": "the jug dropped onto the table (150 N)", "lost_only": {"C6": 4.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 64.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they were", "no_events": ["E9"],
                  "zero": ["M7"]},
}
