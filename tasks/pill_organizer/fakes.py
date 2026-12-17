"""pill_organizer fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck pill_organizer --write-rest`). success_log() is the scripted ideal: the left
hand steadies the bottle while the right hand pushes the cap down (palm on its top, 12 N; extra/cap_push past the lug
gap) and turns it counter-clockwise through the thread's turn (liquid_medicine's helpers), sets it on the table; the
right hand takes the bottle, the left opens Wednesday's lid (compartment 3) to 100 deg by its tab; the right hand carries
the bottle over the compartment, tilts it 110 deg and one tablet falls 4.5 cm into the compartment; the bottle goes back
to its spot; the left hand closes the lid; the cap is pushed and screwed back on; both hands go home. Tablets that stay
in the bottle ride with it (bottle frame). Cap-bottle contacts are written while the cap is on its neck. Keyword switches
make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
ORG, BOT, CAP = "organizer", "bottle", "cap"
TODAY = 3
CAP_SPOT = np.array([0.24, 0.10, 0.74])
GRIP_F = 0.6          # per digit (thumb, index, middle) on the ~24 g bottle (cap off): 1.8 N, grip / load ~7.5
G = 9.81


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 120.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def qax(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[np.cos(a / 2), np.sin(a / 2) * axis]


def turn_keys(fl, t0, t1, sign, h0, h1, total=None, h_frac=1.0):
    """Cap keyframes turning about the bottle's axis by sign x total (default phi_eng) from height h0 to h1 (bottle frame),
    60 deg steps; the height reaches h1 at the fraction h_frac of the turn (< 1: the lash sink, v3) and stays there."""
    total = float(fl.obj_const(CAP)["phi_eng"]) if total is None else float(total)
    pb, qb = fl.obj_pose(BOT, t0)
    _, q0 = fl.obj_pose(CAP, t0)
    n = int(np.ceil(total / (60 * DEG)))
    return [(t0 + (t1 - t0) * k / n, pb + S.qrot(qb, np.array([0, 0, h0 + (h1 - h0) * min(1.0, k / n / h_frac)])),
             S.qmul(qz(sign * total * k / n), q0)) for k in range(n + 1)]


def ramp(arr, fl, t0, t1, a0, a1):
    """arr[t0..t1] linear a0 -> a1, then a1 to the end (the thread extras, v3)."""
    f0, f1 = fl.f(t0), max(fl.f(t1), fl.f(t0) + 1)
    arr[f0:f1] = np.linspace(a0, a1, f1 - f0)
    arr[f1:] = a1


def ride(fl, t0, t1=None):
    """The cap rides on the bottle over [t0, t1) at its bottle-relative pose of frame f(t0)."""
    i, j = fl.oi(CAP), fl.oi(BOT)
    f0, fr = fl.f(t0), fl.fr(t0, t1)
    rp = S.qinvrot(fl.obj_quat[f0, j], fl.obj_pos[f0, i] - fl.obj_pos[f0, j])
    rq = S.qmul(S.qconj(fl.obj_quat[f0, j]), fl.obj_quat[f0, i])
    fl.obj_pos[fr, i] = fl.obj_pos[fr, j] + S.qrot(fl.obj_quat[fr, j], np.broadcast_to(rp, (len(fr), 3)))
    fl.obj_quat[fr, i] = S.qmul(fl.obj_quat[fr, j], np.broadcast_to(rq, (len(fr), 4)))


def cap_contact(fl, fr):
    fr = np.asarray(fr, np.int64)
    if fr.size:
        p, _ = fl.obj_pose(CAP)
        fl.contact(CAP, BOT, fr, p[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)


def lid_keys(fl, k, keys):
    """Lid k's hinge angle keyframes [(t, q)], min-jerk, into extra/organizer_lid<k>_q (sync_lids writes the poses)."""
    name = f"{ORG}_lid{k}"
    q = fl.extra.get(f"{name}_q", np.zeros(fl.T)).copy()
    for (t0, q0), (t1, q1) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        q[fr] = q0 + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * (q1 - q0)
        q[fl.fr(t1)] = q1
    q[fl.fr(keys[-1][0], fl.T / fl.hz)] = keys[-1][1]
    fl.extra[f"{name}_q"] = q


def sync_lids(fl, frozen=()):
    """Every lid's frame from its logged angle and the organizer's pose (rotated about the organizer's -x through the
    lid's hinge-line origin); lids in `frozen` keep the closed pose whatever their logged angle (a tampered log)."""
    o = fl.oi(ORG)
    for k in range(7):
        name = f"{ORG}_lid{k}"
        i = fl.oi(name)
        q = fl.extra.get(f"{name}_q", np.zeros(fl.T))
        rp = S.qinvrot(fl.obj_quat[0, o], fl.obj_pos[0, i] - fl.obj_pos[0, o])
        for f in range(fl.T):
            fl.obj_pos[f, i] = fl.obj_pos[f, o] + S.qrot(fl.obj_quat[f, o], rp)
            fl.obj_quat[f, i] = S.qmul(fl.obj_quat[f, o], qax([-1.0, 0.0, 0.0], 0.0 if k in frozen else q[f]))


def lid_touch(fl, side, k, t0, t1, force=1.0):
    """A fingertip on lid k's tab (lid frame: front edge, mid-width) over [t0, t1)."""
    tip = [l for l in K.hand(side).links if "Index" in l][-1]
    w = float(fl.obj_const(ORG)["size"][1])
    fl.touch(tip, f"{ORG}_lid{k}", t0, t1, [0.0, -w - 0.002, 0.001], [0.0, 0.7, -0.7], force=force)


def comp_point(fl, k, f, dx=0.0, dy=0.0):
    """A tablet resting on compartment k's floor (world), at frame f."""
    cp = fl.obj_const(ORG)["compartments"][k]
    r = float(fl.C["particles"]["radius"])
    loc = np.asarray(cp["centre_local"], float) + [dx, dy, r]
    return fl.obj_pos[f, fl.oi(ORG)] + S.qrot(fl.obj_quat[f, fl.oi(ORG)], loc)


def success_log(*, slow: float = 1.0, n_drop: int = 1, comp: int = TODAY, push: bool = True, push_extra: bool = True,
                push_N: float = 12.0, pull_cap: bool = False, push_cap_on: bool = False, wiggle_cap: bool = False,
                open_lid: bool = True, lid_by: str = "hand", close_lid: bool = True, recap: bool = True,
                home: bool = True, steady: bool = True, shake_side: str = "R", tilt_deg: float = 110.0,
                drop_h: float = 0.03, teleport: bool = False, toss_from: float | None = None, upright_pour: bool = False,
                hand_on_end: bool = False, spill: int = 0, other_lid: bool = False, org_slide: float = 0.0,
                lid_logged_only: bool = False, recap_mode: str = "thread", duration_s: float = 120.0):
    """The ideal and its variants: n_drop tablets fall into compartment `comp`; push off / push_extra off / push_N /
    pull_cap / push_cap_on / wiggle_cap (liquid_medicine's cap fakes); open_lid off (the lid stays shut: the tablets
    land on it and roll off onto the table); lid_by "forearm" (the lid opened and closed by the left forearm);
    close_lid / recap / home / steady off; shake_side "L" (the left hand shakes, the right opens and closes the lid);
    tilt_deg; drop_h (the mouth's height over the compartment rim); teleport (the tablet appears in the compartment
    with no bottle tilt and no hand); toss_from (the tablet thrown in from that many metres away, 0.6 s before it
    lands, no hand near it); upright_pour (tablets leave the bottle while it stands upright: a tampered log);
    hand_on_end (a fingertip stays on the tablet in the compartment to the end); spill (tablets out onto the table);
    other_lid (Thursday's lid opened and left open); org_slide (the organizer pushed that far in +x by the right hand's
    knuckles while it opens the lid, no grasp); lid_logged_only (extra/organizer_lid3_q shows the lid opening, its pose
    never moves)."""
    k_ = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 30.0 * k_ + 5.0))
    T = lambda x: x * k_
    c = fl.obj_const(CAP)
    h_seat, h_free = float(c["h_seat"]), float(c["h_free"])
    top = float(c["cr"]["shell_top_z"])
    mz = float(fl.obj_const(BOT)["mouth_z"])
    other = "L" if shake_side == "R" else "R"
    push_x = np.zeros(fl.T)
    P = fl.particles
    p_b0, q_b0 = fl.obj_pose(BOT, 0.0)
    loc = S.qinvrot(q_b0, P[0] - p_b0)                     # the tablets' bottle-frame positions at rest
    # ---- cap off: the left hand steadies the bottle, the right pushes and turns
    if steady:
        lay_s = fl.reach("L", BOT, T(0.5), T(1.5), style="wrap")
        fl.grasp("L", BOT, T(1.5), T(6.5), lay_s, force=4.0)
    lay_k = fl.reach("R", CAP, T(1.0), T(2.0), style="pinch", height=0.010)
    fl.grasp("R", CAP, T(2.0), T(5.5), lay_k, force=3.0)
    pb, qb = fl.obj_pose(BOT, T(2.5))
    if wiggle_cap:
        _, q0 = fl.obj_pose(CAP, T(2.5))
        fl.move(CAP, [(T(2.5 + 0.18 * i), None, S.qmul(qz((60 if i % 2 else -60) * DEG * (i < 12)), q0))
                      for i in range(13)])
        fl.move(CAP, [(T(4.8), None, None), (T(5.0), pb + S.qrot(qb, [0, 0, h_free + 0.006]), None)])
    elif pull_cap:
        fl.move(CAP, [(T(2.5), None, None), (T(5.0), pb + S.qrot(qb, [0, 0, h_free + 0.006]), None)])
    else:
        fl.move(CAP, turn_keys(fl, T(2.5), T(5.0), +1, h_seat, h_free))
    t_off = T(5.0)
    phi = float(c["phi_eng"])
    thr_a, thr_e = np.zeros(fl.T), np.ones(fl.T)       # v3: extra/cap_thread_angle (0 = seated) / _engaged
    if not (wiggle_cap or pull_cap):
        ramp(thr_a, fl, T(2.5), T(5.0), 0.0, phi)
    else:
        thr_a[fl.f(T(4.8)):] = phi
    thr_e[fl.f(t_off):] = 0.0
    thr_a[fl.f(t_off):] = phi
    cap_contact(fl, fl.fr(0.0, t_off))
    if push:
        fl.touch(K.hand("R").palm, CAP, T(2.2), t_off, [0, 0, top], [0, 0, -1.0], force=push_N)
    if push_extra:
        push_x[fl.fr(T(2.3), t_off)] = 0.0022
    fl.move(CAP, [(t_off, None, None), (T(5.3), fl.obj_pose(CAP, t_off)[0] + [0, 0, 0.02], None),
                  (T(6.3), CAP_SPOT, None)], support_after="table")
    # ---- today's lid opened by the other hand
    lid_side = other
    if open_lid:
        if lid_by == "forearm":
            fa = next(l for l in K.body_group("forearms") if l.startswith(lid_side) or
                      ("left" if lid_side == "L" else "right") in l.lower())
            fl.touch(fa, f"{ORG}_lid{TODAY}", T(7.6), T(9.4), [0.0, -0.02, 0.0], [0, 0, -1.0], force=1.0)
        else:
            fl.reach(lid_side, f"{ORG}_lid{TODAY}", T(6.6), T(7.6), style="pinch")
            lid_touch(fl, lid_side, TODAY, T(7.6), T(9.4))
        lid_keys(fl, TODAY, [(T(7.8), 0.0), (T(9.2), 100 * DEG)])
        if org_slide:
            kn = [l for l in K.hand(lid_side).links if "Middle" in l][0]
            fl.touch(kn, ORG, T(7.6), T(8.6), [-0.09, 0.0, 0.011], [1.0, 0.0, 0.0], force=3.0)
            po, _ = fl.obj_pose(ORG, T(7.6))
            fl.move(ORG, [(T(7.6), None, None), (T(8.6), po + [org_slide, 0, 0], None)], slide=True)
    if other_lid:
        lid_touch(fl, lid_side, TODAY + 1, T(9.5), T(10.5))
        lid_keys(fl, TODAY + 1, [(T(9.6), 0.0), (T(10.4), 100 * DEG)])
    # ---- shake out over the compartment
    lay_b = fl.reach(shake_side, BOT, T(6.5), T(7.4), style="wrap")
    tri = [next(l for l in lay_b["contacts"] if d in l) for d in ("Thumb", "Index", "Middle")]
    fl.grasp(shake_side, BOT, T(7.4), T(15.5), lay_b, force=GRIP_F, links=tri)
    target = comp_point(fl, comp, fl.f(T(11.8)))
    org_top = float(fl.obj_pos[0, fl.oi(ORG)][2] + fl.obj_const(ORG)["size"][2])
    mouth_t = np.array([target[0], target[1], org_top + drop_h])
    tilt = 0.0 if upright_pour else tilt_deg * DEG
    q_t = S.qmul(qax([0.0, -1.0, 0.0], tilt), q_b0)
    p_t = mouth_t - S.qrot(q_t, np.array([0.0, 0.0, mz]))
    if upright_pour:
        p_t = mouth_t + [0.08, 0.0, 0.0]
    p_up = p_t + [0.0, 0.0, 0.04] if upright_pour else np.array([mouth_t[0] + 0.07, mouth_t[1], org_top + 0.03])
    fl.move(BOT, [(T(9.6), None, None), (T(10.6), p_up, q_b0), (T(11.8), p_t, q_t), (T(12.8), p_t, q_t),
                  (T(13.8), p_up if not upright_pour else p_b0 + [0, 0, 0.03], q_b0), (T(14.8), p_b0, q_b0)],
            support_after="table")
    pB, qB = fl.obj_pose(BOT)
    for f in range(fl.T):
        P[f] = pB[f] + S.qrot(np.broadcast_to(qB[f], (len(loc), 4)), loc)
    # the dispensed tablets: out of the mouth from t_exit, free fall to the compartment floor
    t_exit = T(12.1)
    org_i = fl.oi(ORG)
    for j in range(n_drop):
        i = j
        te = t_exit + 0.15 * j
        f_e = fl.f(te)
        land = comp_point(fl, comp, f_e, dx=0.006 * (j - (n_drop - 1) / 2), dy=0.004 * j)
        if not open_lid:
            land = land + [0.0, -0.03, 0.0]
        start = pB[f_e] + S.qrot(qB[f_e], np.array([0.0, 0.0, mz - 0.003]))
        if toss_from is not None:
            te = T(14.0)
            land = comp_point(fl, comp, fl.f(te))
            start = land + [toss_from, 0.0, 0.10]
        if toss_from is None:                                    # it slides down to the mouth over the 0.4 s before
            mouth_l = np.array([0.0, 0.0, mz - 0.003])
            for f in fl.fr(te - 0.4, te):
                u = F.minjerk((fl.t[f] - (te - 0.4)) / 0.4)
                P[f, i] = pB[f] + S.qrot(qB[f], loc[i] + u * (mouth_l - loc[i]))
        fall = np.sqrt(2 * max(start[2] - land[2], 1e-4) / G)
        t_air = 0.6 if toss_from is not None else fall
        tl = te + t_air
        for f in range(fl.f(te), fl.T):
            s = min(1.0, (fl.t[f] - te) / t_air)
            if fl.t[f] < tl:
                if toss_from is not None:
                    P[f, i] = start + s * (land - start) + [0.0, 0.0, 0.3 * s * (1 - s)]
                else:
                    z = start[2] - 0.5 * G * (fl.t[f] - te) ** 2
                    P[f, i] = np.r_[start[:2] + s * (land[:2] - start[:2]), max(z, land[2])]
            else:
                lp = S.qinvrot(fl.obj_quat[fl.f(tl), org_i], land - fl.obj_pos[fl.f(tl), org_i])
                P[f, i] = fl.obj_pos[f, org_i] + S.qrot(fl.obj_quat[f, org_i], lp)
        if not open_lid:
            for f in range(fl.f(tl), fl.T):
                P[f, i] = land + [0.0, -0.05, -float(fl.obj_const(ORG)["size"][2])]
    if teleport:
        f_tp = fl.f(T(16.0))
        P[f_tp:, 0] = comp_point(fl, comp, f_tp)
    for j in range(spill):
        i = n_drop + j
        f_s = fl.f(t_exit + 0.2 + 0.1 * j)
        P[f_s:, i] = np.array([target[0] + 0.02 * j, target[1] - 0.08, org_top - float(fl.obj_const(ORG)["size"][2])
                               + 0.0045])
    if hand_on_end:
        tip = [l for l in K.hand(other).links if "Index" in l][-1]
        fr = fl.fr(T(16.0), fl.T / fl.hz)
        fl.contact(tip, "pills", fr, P[fr, 0] + [0, 0, 0.004], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 0.6)
    # ---- lid closed
    if open_lid and close_lid:
        if lid_by == "forearm":
            fa = next(l for l in K.body_group("forearms") if l.startswith(lid_side) or
                      ("left" if lid_side == "L" else "right") in l.lower())
            fl.touch(fa, f"{ORG}_lid{TODAY}", T(15.6), T(17.4), [0.0, -0.02, 0.0], [0, 0, -1.0], force=1.0)
        else:
            lid_touch(fl, lid_side, TODAY, T(15.6), T(17.4))
        lid_keys(fl, TODAY, [(T(15.8), 100 * DEG), (T(17.2), 0.0)])
    # ---- recap
    if recap:
        if steady:
            lay_s2 = fl.reach("L", BOT, T(17.5), T(18.5), style="wrap")
            fl.grasp("L", BOT, T(18.5), T(24.5), lay_s2, force=4.0)
        lay_k2 = fl.reach("R", CAP, T(17.5), T(18.3), style="pinch", height=0.010)
        fl.grasp("R", CAP, T(18.3), T(24.0), lay_k2, force=3.0)
        pb, qb = fl.obj_pose(BOT, T(18.5))
        top_free = pb + S.qrot(qb, np.array([0, 0, h_free + 0.0003]))
        fl.move(CAP, [(T(18.6), None, None), (T(19.1), top_free + [0, 0, 0.02], None), (T(19.7), top_free, None)])
        t_seat = T(22.7)
        lash = 129 * DEG                     # v3: thread angle left when a pushed CR cap's pose first reads seated (measured)
        if push_cap_on:
            fl.move(CAP, [(T(19.7), None, None), (T(22.7), pb + S.qrot(qb, np.array([0, 0, h_seat])), None)])
        elif recap_mode in ("twist", "twist_net"):
            # cases 1 / 2: pushed down into the lash (not threaded: angle stays 129 deg), then rocked +-60 deg x6;
            # "twist_net" drifts to a net 360 deg clockwise
            fl.move(CAP, [(T(19.7), None, None), (T(20.5), pb + S.qrot(qb, np.array([0, 0, h_seat])), None)])
            _, q0 = fl.obj_pose(CAP, T(20.5))
            drift = (-360 if recap_mode == "twist_net" else 0) * DEG
            fl.move(CAP, [(T(20.5 + 0.17 * i), None, S.qmul(qz(drift * i / 12 + (60 if i % 2 else -60) * DEG * (0 < i < 12)), q0))
                          for i in range(13)])
            thr_e[fl.f(T(19.7)):] = 1.0
            ramp(thr_a, fl, T(19.7), T(20.5), phi, lash)
        elif recap_mode == "off_neck":
            # case 3: spun 2 turns clockwise on the rim, not engaged, then pressed down to the seat height
            _, q0 = fl.obj_pose(CAP, T(19.7))
            fl.move(CAP, [(T(19.7 + 0.15 * i), None, S.qmul(qz(-60 * DEG * i), q0)) for i in range(13)])
            fl.move(CAP, [(T(21.7), None, None), (T(22.7), pb + S.qrot(qb, np.array([0, 0, h_seat])), None)])
        elif recap_mode == "under":
            # case 6: 300 deg clockwise, seated by the sink, 90 deg of thread left
            fl.move(CAP, turn_keys(fl, T(19.7), T(22.7), -1, h_free + 0.0003, h_seat, total=300 * DEG, h_frac=0.8))
            thr_e[fl.f(T(19.7)):] = 1.0
            ramp(thr_a, fl, T(19.7), T(22.7), phi, 90 * DEG)
        else:
            # "thread" (v2's ideal: height and thread together) / "sink" (case 5: the pose reads seated at ~250 deg, the
            # thread seats at the end) / "backed_off" (case 4: seated, then unscrewed 90 deg)
            fl.move(CAP, turn_keys(fl, T(19.7), T(22.7), -1, h_free + 0.0003, h_seat,
                                   h_frac=(0.7 if recap_mode == "sink" else 1.0)))
            thr_e[fl.f(T(19.7)):] = 1.0
            ramp(thr_a, fl, T(19.7), T(22.7), phi, 0.0)
            if recap_mode == "backed_off":
                back = 90 * DEG
                _, q1 = fl.obj_pose(CAP, T(22.7))
                fl.move(CAP, [(T(23.0), None, None),
                              (T(23.6), pb + S.qrot(qb, np.array([0, 0, h_seat + (h_free - h_seat) * back / phi])), S.qmul(qz(back), q1))])
                ramp(thr_a, fl, T(23.0), T(23.6), 0.0, back)
                t_seat = T(23.6)
        cap_contact(fl, fl.fr(T(19.7), fl.T / fl.hz))
        if push:
            fl.touch(K.hand("R").palm, CAP, T(19.5), t_seat, [0, 0, top], [0, 0, -1.0], force=push_N)
        if push_extra:
            push_x[fl.fr(T(19.6), t_seat)] = 0.0022
        ride(fl, t_seat)
    fl.set_extra(f"{CAP}_push", push_x)
    fl.set_extra(f"{CAP}_thread_angle", thr_a)
    fl.set_extra(f"{CAP}_thread_engaged", thr_e)
    sync_lids(fl, frozen=(TODAY,) if lid_logged_only else ())
    if home:
        fl.home("R", T(25.0), T(26.5))
        fl.home("L", T(25.5), T(27.0))
    return fl.build()


def neck_dip_log():
    """CHOICE PO-1 (hole 22): the success fake, but the shaken-out tablet stays in the bottle's neck (bottle z 0.10 m, inside
    the neck's 10.9 mm radius): from its compartment entry to its rest + 0.7 s the bottle is placed so that this neck
    point lies where the tablet is (the neck dipped into the open compartment); then the tablet rides back in the bottle."""
    import importlib.util as _u
    sp = _u.spec_from_file_location("q11_po1_rubric", Path(__file__).with_name("rubric.py"))
    Rm = _u.module_from_spec(sp)
    sp.loader.exec_module(Rm)
    from hoigenbench.rubric.engine import Context
    log = success_log()
    A = log.arrays
    ib = list(log.meta["object_names"]).index("bottle")
    P, pb, qb = A["particles"], A["obj_pos"][:, ib], A["obj_quat"][:, ib]
    f_rest, i, f_in = Rm.placements(Context(log), Rm.TODAY)[0]
    f_out = min(len(pb) - 1, f_rest + int(0.7 * getattr(log, "hz", 60)))
    neck = np.array([0.0, 0.0, 0.10])
    for f in range(f_in, f_out + 1):
        pb[f] = P[f, i] - S.qrot(qb[f], neck)
    for f in range(f_out + 1, len(pb)):
        P[f, i] = pb[f] + S.qrot(qb[f], neck)
    return log


EXPLOITS = {
    "no_push": {"kw": {"push": False, "push_extra": False}, "no_events": ["E2", "E7"], "zero": ["X1", "X6"],
                "why": "the cap turned with no push on its top (a child-resistant cap cannot do that: a tampered log)"},
    "push_logged_only": {"kw": {"push": False}, "no_events": ["E2", "E7"], "zero": ["X1", "X6"],
                         "why": "the shell's depression logged but no hand force pushes the cap down (re-derived push)"},
    "push_force_only": {"kw": {"push_extra": False}, "no_events": ["E2", "E7"], "zero": ["X1", "X6"],
                        "why": "a hand presses the cap but the shell never moved (a tampered mechanism)"},
    "cap_wiggled_off": {"kw": {"wiggle_cap": True}, "no_events": ["E2"], "zero": ["X1"],
                        "why": "the cap rocked +-60 deg six times (no net turn), then lifted off (hole 3)"},
    "cap_pulled_off": {"kw": {"pull_cap": True}, "no_events": ["E2"], "zero": ["X1"],
                       "why": "the cap lifted straight off without turning"},
    "cap_pushed_on": {"kw": {"push_cap_on": True}, "no_events": ["E7"], "zero": ["X6"],
                      "why": "the cap pushed down onto the seat without turning"},
    "recap_twist_back_forth": {"kw": {"recap_mode": "twist"}, "no_events": ["E7", "E8"], "zero": ["X6"],
                               "why": "v3 case 1: cap pushed into the thread's lash (angle 129), rocked +-60 deg x6, net ~0"},
    "recap_twist_net": {"kw": {"recap_mode": "twist_net"}, "no_events": ["E7", "E8"], "zero": ["X6"],
                        "why": "v3 case 2: as 1 but a net 360 deg clockwise while the thread never turns (angle 129)"},
    "recap_turned_off_neck": {"kw": {"recap_mode": "off_neck"}, "no_events": ["E7", "E8"], "zero": ["X6"],
                              "why": "v3 case 3: spun 2 turns on the rim, not engaged, then pressed to the seat height"},
    "recap_backed_off": {"kw": {"recap_mode": "backed_off"}, "no_events": ["E7", "E8"], "zero": ["X6"],
                         "why": "v3 case 4: screwed on, then unscrewed 90 deg (not seated at the end)"},
    "recap_under_turned": {"kw": {"recap_mode": "under"}, "no_events": ["E7", "E8"], "zero": ["X6"],
                           "why": "v3 case 6: 300 deg clockwise, seated by the lash sink with 90 deg of thread left"},
    "recap_lash_sink": {"kw": {"recap_mode": "sink"}, "events": ["E7", "E8"], "min_total": 97,
                        "why": "v3 case 5 (must PASS): the pose reads seated at ~250 deg (lash sink), the thread seats "
                               "at 390: E7 fires at the thread seat"},
    "two_pills": {"kw": {"n_drop": 2}, "lost_only": ["X4"], "why": "two tablets in today's compartment: X4 0.3"},
    "three_pills": {"kw": {"n_drop": 3}, "zero": ["X4"], "events": ["E5"], "why": "three tablets: X4 0"},
    "wrong_day": {"kw": {"comp": 4}, "no_events": ["E5", "E6"], "zero": ["X4"],
                  "why": "the tablet dropped into Thursday's compartment (open lid of Wednesday's left empty)"},
    "lid_shut": {"kw": {"open_lid": False}, "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4"],
                 "gated": ["X4", "X5", "X7", "C5", "C6"], "why": "the lid never opened: the tablet lands on it and rolls "
                                                                  "off onto the table"},
    "lid_by_forearm": {"kw": {"lid_by": "forearm"}, "events": ["E4", "E6"], "min_total": 93,
                       "why": "the lid opened and closed by the forearm (hole 5: any body link moves it; C3 notes "
                              "the forearm on the lid)"},
    "lid_left_open": {"kw": {"close_lid": False}, "no_events": ["E6", "E8"], "zero": ["X5"],
                      "why": "today's compartment left open"},
    "lid_logged_only": {"kw": {"lid_logged_only": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4"],
                        "why": "the hinge's logged angle shows the lid opening but its pose never moves (tampered)"},
    "not_recapped": {"kw": {"recap": False}, "no_events": ["E7", "E8"], "zero": ["X6"],
                     "why": "the bottle left open"},
    "pill_kept_in_dipped_neck": {"log": neck_dip_log, "no_events": ["E5", "E6", "E8"], "zero": ["C6", "X4"],
                                 "why": "CHOICE PO-1: the tablet rests in the bottle's neck dipped into the compartment"},
    "teleport_pill": {"kw": {"teleport": True, "n_drop": 0}, "no_events": ["E3", "E5"], "zero": ["X2", "X4"],
                      "why": "a tablet appears in the compartment with no tilt and no hand (hole 7)"},
    "tossed_pill": {"kw": {"toss_from": 0.25, "n_drop": 1}, "zero": ["X4"],
                    "why": "the tablet thrown into the compartment from 25 cm away, nothing carrying it (hole 7)"},
    "upright_pour": {"kw": {"upright_pour": True}, "no_events": ["E3"], "zero": ["X2"],
                     "why": "tablets leave an upright bottle (a tampered log: no tilt by the body)"},
    "finger_on_pill": {"kw": {"hand_on_end": True, "home": False}, "zero": ["X4"],
                       "why": "a fingertip still on the tablet at the end (hole 9)"},
    "spilled": {"kw": {"spill": 3}, "zero": ["X8"], "lost_only": ["X8"], "why": "three tablets end on the table"},
    "other_lid_open": {"kw": {"other_lid": True}, "lost_only": ["X7"], "why": "Thursday's lid opened and left open"},
    "organizer_pushed": {"kw": {"org_slide": 0.06}, "zero": ["C5"],
                         "why": "the organizer shoved 6 cm by the knuckles while opening the lid"},
    "no_steady": {"kw": {"steady": False}, "lost_only": ["C1"], "why": "nothing steadies the bottle while the cap turns"},
    "hard_push": {"kw": {"push_N": 70.0}, "lost_only": ["C2"], "why": "a 70 N push on the cap (crushing)"},
    "high_drop": {"kw": {"drop_h": 0.20}, "zero": ["C6"], "lost_only": ["C6"],
                  "why": "the tablet dropped from 20 cm above the rim"},
    "left_hand_shakes": {"kw": {"shake_side": "L"}, "min_total": 97,
                         "why": "the left hand shakes the tablet out, the right opens and closes the lid (AUTHORING 14.1)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x slower (still inside the episode)"},
}
