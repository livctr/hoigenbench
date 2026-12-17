"""scrub_toilet fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's
real rest frame (source/rest_log; standing body). success_log(): the right hand lifts the lid, then the seat, takes the
brush out of its holder, scrubs the bowl's inside in three bands (two laps each, the scrub_rig.py path), returns the
brush, pushes the raised lid forward (the seat comes down under it, soft close) and the arm hangs again. Keyword
switches make the exploit and failure fakes (EXPLOITS).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
TOILET, BOWL, SEAT, LID = "toilet", "toilet_bowl", "toilet_seat", "toilet_lid"
BRUSH, HEAD, HOLDER = "brush", "brush_head", "brush_holder"
S = F.S
DEG = np.pi / 180
G = 9.81


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 90.0):
    return F.null_log(rest(), duration_s)


def _turn(fl, part, axis, keys):
    """A hinged part's angle keyframes [(t, q), ...] (min-jerk); its frame turns about its own origin (the hinge)."""
    i = fl.oi(part)
    _, q0 = fl.obj_pose(part, 0)
    a_rest = 0.0
    for (t0, a0), (t1, a1) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        ang = a0 + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * (a1 - a0)
        for k, a in zip(fr, ang):
            fl.obj_quat[k, i] = S.qmul(S.qaxis(axis, a - a_rest), q0)
        rest_fr = fl.fr(t1)
        for k in rest_fr:
            fl.obj_quat[k, i] = S.qmul(S.qaxis(axis, a1 - a_rest), q0)
    fl.support[part][fl.fr(keys[0][0])] = ""


def _quat_z_to(u):
    """Unit quaternion (wxyz) rotating +z onto u (shortest arc)."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, u))
    if c > 1 - 1e-9:
        return np.array([1.0, 0, 0, 0])
    ax = np.cross(z, u)
    ax /= np.linalg.norm(ax)
    a = np.arccos(np.clip(c, -1, 1))
    return np.r_[np.cos(a / 2), np.sin(a / 2) * ax]


def success_log(*, side: str = "R", lift_lid: bool = True, lift_seat: bool = True, together: bool = False,
                lid_link: str | None = None, lid_untouched: bool = False, scrub: bool = True, wiggle: bool = False,
                scrub_ent: str = HEAD, brush_held: bool = True, scrub_force: float = 4.0, laps: int = 2,
                return_brush: bool = True, teleport_back: bool = False, never_release: bool = False,
                beside_holder: bool = False, tap_after: bool = False, park_floor: bool = False,
                handover: bool = False, lower_lid: bool = True, lower_link: str | None = None, slam: bool = False,
                lid_before_return: bool = False, grip_ratio: float = 5.0, hand_scrub: bool = False,
                slow: float = 1.0, return_home: bool = True, duration_s: float = 90.0):
    """The scripted ideal and its variants (each switch named after what it fakes; see EXPLOITS for the expectations)."""
    k = float(slow)
    T = lambda v: v * k                                          # noqa: E731
    fl = F.FakeLog(rest(), max(duration_s, 40.0 * k + 3.0))
    C = fl.obj_const(TOILET)
    B = fl.obj_const(BRUSH)
    H = SOMA.hand(side)
    ax = np.asarray(C["seat"]["axis_world"], float)
    bw = C["bowl"]
    ctr = np.asarray(bw["centre_world"], float)
    rim = float(bw["rim_z"])
    hr = float(B["head"]["r"])
    mass = float(B["mass"])
    fingers = [H.palm, H.distal("thumb"), H.distal("index"), H.distal("middle"), H.distal("ring")]

    def edge(part, key, f):
        pv = np.asarray(C[key]["pivot_world"], float)
        _, q = fl.obj_pose(part, fl.t[f])
        _, q0 = fl.obj_pose(part, 0)
        rel = S.qmul(q, S.qconj(q0))
        return pv + S.qrot(rel, np.asarray(C[key]["front_local"], float))

    def lift(parts, key, t, link=None, untouched=False):
        """Hand to the front lip of parts[0] (the one carrying the others), turn them up, fingers on its lip."""
        main = parts[0]
        up = {SEAT: float(C["seat"]["up_rad"]), LID: float(C["lid"]["up_rad"])}
        p_edge = edge(main, key, fl.f(t))
        if not untouched:
            fl.hand_track(side, [(t, None, None), (t + T(1.0), p_edge + [0.03, -0.05, 0.03], None)], arc=0.05)
        t0, t1 = t + T(1.0), t + T(2.5)
        for pt in parts:
            _turn(fl, pt, ax, [(t0, 0.0), (t1, up[pt])])
        if not untouched:
            fr = fl.fr(t0, t1)
            pts = np.array([edge(main, key, f) for f in fr])
            fl.contact(link or H.distal("index"), main, fr, pts, [0, 0, 1.0], 6.0)
            fl.contact(link or H.distal("middle"), main, fr, pts + [0.02, 0, 0], [0, 0, 1.0], 6.0)
            fl.hand_track(side, [(t0, None, None), (t1, pts[-1] + [0.03, -0.06, 0.03], None)], arc=0.03)
        if len(parts) > 1:
            fl.contact(parts[1], parts[0], fl.fr(t0, t1), ctr + [0, 0, rim + 0.03], [0, 0, -1.0], 9.0)
        return t1 + T(0.3)

    t = T(0.5)
    if together and lift_lid and lift_seat:
        t = lift([SEAT, LID], "seat", t, link=lid_link, untouched=lid_untouched)
    else:
        if lift_lid:
            t = lift([LID], "lid", t, link=lid_link, untouched=lid_untouched)
        if lift_seat:
            t = lift([SEAT], "seat", t, link=lid_link, untouched=lid_untouched)

    # ---- the brush --------------------------------------------------------------------------------------------------
    ib = fl.oi(BRUSH)
    h0, q0 = fl.obj_pose(BRUSH, 0)
    pivot = ctr + np.array([0.0, -0.10, rim + 0.25])
    up_p = np.array([h0[0], h0[1], rim + 0.08])
    above = ctr + np.array([0.0, 0.0, rim + 0.12])
    r_mid, z_mid, r_open = float(bw["r_mid"]), float(bw["z_mid"]), float(bw["r_open"])
    r_low, z_low = float(bw["r_low"]), float(bw["z_low"])

    def r_wall(z):
        if z >= z_mid:
            return r_mid + (z - z_mid) / (rim - z_mid) * (r_open - r_mid)
        return r_low + (z - z_low) / (z_mid - z_low) * (r_mid - r_low)

    def u_piv(h):
        v = pivot - h
        return v / np.linalg.norm(v)

    segs = []          # (dur, fn(u) -> (head, axis, contact_dir or None))
    segs.append((1.4, lambda u: (h0 + F.minjerk(u) * (up_p - h0), np.array([0, 0, 1.0]), None)))
    segs.append((1.5, lambda u: (up_p + F.minjerk(u) * (above - up_p), np.array([0, 0, 1.0]), None)))
    into_end = ctr + np.array([0, 0, rim - 0.05])

    def into(u):
        h = above + F.minjerk(u) * (into_end - above)
        a = (1 - F.minjerk(u)) * np.array([0, 0, 1.0]) + F.minjerk(u) * u_piv(h)
        return h, a / np.linalg.norm(a), None
    segs.append((1.0, into))
    prev = into_end
    n_scrub = 0
    if scrub:
        bands = [rim - 0.035, rim - 0.08, rim - 0.125] if not wiggle else [rim - 0.08]
        for zc in bands:
            rc = r_wall(zc) - hr * 0.97
            st = ctr + rc * np.array([0.0, -1.0, 0.0]) + np.array([0, 0, zc])
            segs.append((0.6, lambda u, a=prev.copy(), b=st: (a + F.minjerk(u) * (b - a), u_piv(a + F.minjerk(u) * (b - a)),
                                                              None)))
            if wiggle:
                def lap(u, zc=zc, rc=rc):
                    th = -np.pi / 2 + 0.15 * np.sin(2 * np.pi * 2.5 * u * 12.0)
                    er = np.array([np.cos(th), np.sin(th), 0.0])
                    h = ctr + rc * er + np.array([0, 0, zc])
                    return h, u_piv(h), er
                segs.append((12.0, lap))
            else:
                def lap(u, zc=zc, rc=rc):
                    th = -np.pi / 2 + 2 * np.pi * laps * u
                    er = np.array([np.cos(th), np.sin(th), 0.0])
                    h = ctr + rc * er + np.array([0, 0, zc])
                    return h, u_piv(h), er
                segs.append((2.0 * laps, lap))
            n_scrub += 1
            prev = st
    out_a = prev.copy()

    def out_(u):
        h = out_a + F.minjerk(u) * (above - out_a)
        a = F.minjerk(u) * np.array([0, 0, 1.0]) + (1 - F.minjerk(u)) * u_piv(h)
        return h, a / np.linalg.norm(a), None
    segs.append((1.2, out_))
    if park_floor:                 # set down on the floor beside the holder for 2 s, picked up again
        flo = np.array([h0[0] + 0.15, h0[1] - 0.05, hr])
        segs.append((1.5, lambda u: (above + F.minjerk(u) * (flo - above), np.array([0, 0, 1.0]), "floor")))
        segs.append((2.0, lambda u: (flo, np.array([0, 0, 1.0]), "floor")))
        segs.append((1.5, lambda u: (flo + F.minjerk(u) * (up_p - flo), np.array([0, 0, 1.0]), None)))
    else:
        segs.append((1.5, lambda u: (above + F.minjerk(u) * (up_p - above), np.array([0, 0, 1.0]), None)))
    dest = h0 if not beside_holder else np.array([h0[0] + 0.14, h0[1], hr])
    segs.append((0.3, lambda u: (up_p, np.array([0, 0, 1.0]), None)))
    segs.append((1.5, lambda u: (up_p + F.minjerk(u) * (dest - up_p), np.array([0, 0, 1.0]), None)))

    t_grasp = t + T(1.4)
    lay = fl.reach(side, BRUSH, t, t_grasp, style="handle", height=0.42)
    t_cur = t_grasp + T(0.2)
    t_brush0 = t_cur
    scrub_frames, scrub_pts, scrub_n = [], [], []
    floor_frames = []
    for dur, fn in segs:
        fr = fl.fr(t_cur, t_cur + T(dur))
        for f in fr:
            u = (fl.t[f] - t_cur) / T(dur)
            h, a, cdir = fn(u)
            fl.obj_pos[f, ib] = h
            fl.obj_quat[f, ib] = S.qnorm(_quat_z_to(a))
            fl.support[BRUSH][f] = ""
            if isinstance(cdir, np.ndarray):
                scrub_frames.append(f)
                scrub_pts.append(h + hr * cdir)
                scrub_n.append(cdir)
            elif cdir == "floor":
                floor_frames.append(f)
        t_cur += T(dur)
    t_back = t_cur
    rest_fr = fl.fr(t_back)
    fl.obj_pos[rest_fr, ib] = dest
    fl.obj_quat[rest_fr, ib] = q0
    if not beside_holder:
        fl.support[BRUSH][rest_fr] = fl.support[BRUSH][0]
    else:
        fl.support[BRUSH][rest_fr] = "floor"
        fl.contact(HEAD, "floor", rest_fr, dest - [0, 0, hr], [0, 0, -1.0], 0.5)
    if scrub_frames:
        fr = np.asarray(scrub_frames)
        ent = scrub_ent
        if not hand_scrub:
            fl.contact(ent, BOWL, fr, np.asarray(scrub_pts), np.asarray(scrub_n), scrub_force)
    if floor_frames:
        fl.contact(HEAD, "floor", np.asarray(floor_frames), np.broadcast_to(fl.obj_pos[floor_frames[0], ib] - [0, 0, hr],
                                                                             (len(floor_frames), 3)), [0, 0, -1.0], 1.0)
    t_open = t_back + T(0.1)
    force = grip_ratio * mass * G / len(lay["contacts"])
    if hand_scrub:
        # no brush: the hand alone rubs the bowl (the brush never moves; its keyframes are undone)
        fl.obj_pos[:, ib] = h0
        fl.obj_quat[:, ib] = q0
        fl.support[BRUSH][:] = fl.support[BRUSH][0]
        fr = np.asarray(scrub_frames)
        fl.contact(H.distal("middle"), BOWL, fr, np.asarray(scrub_pts), np.asarray(scrub_n), 4.0)
        fl.hand_track(side, [(t_grasp, None, None), (t_grasp + T(1.0), ctr + [0, -0.05, rim + 0.05], None)])
    elif brush_held:
        if handover:
            t_mid = t_brush0 + T(6.0)
            fl.grasp(side, BRUSH, t_grasp, t_mid + T(0.3), lay, force=force)
            o = "L" if side == "R" else "R"
            lay2 = fl.layout(o, BRUSH, style="handle", t=t_mid, height=0.30)
            fl.reach(o, BRUSH, t_mid - T(1.0), t_mid, lay=lay2)
            fl.grasp(o, BRUSH, t_mid, t_open if not never_release else fl.T / fl.hz, lay2, force=force)
            fl.home(side, t_mid + T(0.4), t_mid + T(1.8))
        elif teleport_back:
            fl.grasp(side, BRUSH, t_grasp, t_back - T(3.3), lay, force=force)
        else:
            fl.grasp(side, BRUSH, t_grasp, t_open if not never_release else fl.T / fl.hz, lay, force=force)
    t = t_open + T(0.3)
    if tap_after:
        tip = h0 + np.array([0, 0, 0.45])
        fl.contact(H.distal("index"), BRUSH, fl.fr(t + T(0.8), t + T(0.9)), tip, [0, 1.0, 0], 1.0)

    # ---- lower the lid (the raised seat comes down under it) ---------------------------------------------------------
    def lower(t):
        lu, su = float(C["lid"]["up_rad"]), float(C["seat"]["up_rad"])
        pv = np.asarray(C["lid"]["pivot_world"], float)
        face = pv + np.array([0.0, -0.01, 0.16])
        fl.hand_track(side, [(t, None, None), (t + T(1.0), face + [0.03, -0.05, 0.0], None)], arc=0.05)
        t_push, t_rel = t + T(1.0), t + T(1.6)
        t_land = t_rel + (T(0.35) if slam else T(2.8))
        _turn(fl, LID, ax, [(t_push, lu), (t_rel, lu - 14 * DEG), (t_land, 0.0)])
        if lift_seat:
            _turn(fl, SEAT, ax, [(t_push + T(0.3), su), (t_rel, su - 6 * DEG), (t_land, 0.0)])
            fl.contact(LID, SEAT, fl.fr(t_push + T(0.3), fl.T / fl.hz), ctr + [0, 0, rim + 0.03], [0, 0, -1.0], 2.0)
        fl.contact(lower_link or H.distal("index"), LID, fl.fr(t_push, t_rel), face, [0, 1.0, 0], 3.0)
        return t_rel + T(0.2)

    if lower_lid and lift_lid:
        t = lower(t)
    if return_home:
        fl.home(side, t, t + T(1.5))
    return fl.build()


EXPLOITS = {
    # ---- events must not fire without their action ----
    "seat_and_lid_left_down": {"kw": {"lift_lid": False, "lift_seat": False}, "why": "scrubbed through the closed lid?: "
                               "nothing raised (the scrub contacts kept)", "no_events": ["E1", "E2", "E7"],
                               "zero": ["X1", "X4", "C6"]},
    "lid_rises_by_itself": {"kw": {"lid_untouched": True}, "why": "the lid and seat rise with nobody on them (a tampered "
                            "log)", "no_events": ["E1", "E2", "E7"], "zero": ["X1", "X4"]},
    "never_scrubbed": {"kw": {"scrub": False}, "why": "the brush taken out, carried over the bowl and put back, never "
                       "scrubbing (holes 1 and 8)", "events": ["E1", "E2", "E3"], "no_events": ["E4", "E5", "E6", "E7"],
                       "zero": ["X2", "X3", "X4", "X5", "C1", "C5"], "max_total": 40},
    "wiggle_in_place": {"kw": {"wiggle": True}, "why": "a 2.5 Hz wiggle at one spot of the wall for 12 s (hole 3)",
                        "events": ["E4"], "no_events": ["E5"], "max_total": 85},
    "handle_scrubs": {"kw": {"scrub_ent": BRUSH}, "why": "the handle, not the head, rubs the bowl",
                      "no_events": ["E4", "E5", "E6"], "zero": ["X2", "X3", "X4"]},
    "brush_not_held": {"kw": {"brush_held": False}, "why": "the brush moves through the bowl with no hand on it",
                       "no_events": ["E3", "E4", "E5", "E6"], "zero": ["X2", "X3", "X4", "X5"]},
    "hand_scrubs": {"kw": {"hand_scrub": True}, "why": "the hand rubs the bowl; the brush stays in its holder",
                    "no_events": ["E3", "E4", "E5", "E6"], "zero": ["X2", "X3", "X4"]},
    "teleported_back": {"kw": {"teleport_back": True}, "why": "released over the bowl, the brush arrives in its holder "
                        "with no body contact (hole 7)", "events": ["E5"], "no_events": ["E6"], "zero": ["X3"],
                        "note": {"X5": "4/5"}},
    "never_released": {"kw": {"never_release": True}, "why": "the hand keeps holding the brush in its holder (hole 9)",
                       "events": ["E5"], "no_events": ["E6"], "zero": ["X3"]},
    "beside_holder": {"kw": {"beside_holder": True}, "why": "the brush laid on the floor beside its holder",
                      "events": ["E5"], "no_events": ["E6"], "zero": ["X3"]},
    "lid_not_lowered": {"kw": {"lower_lid": False}, "why": "the lid and seat left up", "events": ["E6"],
                        "no_events": ["E7", "E8"], "zero": ["X4", "X5", "C5", "M5"]},
    # ---- outcomes by another body part / together still count (holes 5, 13, 15) ----
    "together": {"kw": {"together": True}, "why": "the seat lifted with the lid lying on it (hole 15)",
                 "events": ["E1", "E2", "E5", "E6", "E7", "E8"], "min_total": 95},
    "lid_by_forearm": {"kw": {"lid_link": "RightForeArm"}, "why": "the forearm lifts lid and seat (hole 5: the outcome "
                       "counts; C6 loses)", "events": ["E1", "E2", "E7"], "lost_includes": ["C6"], "min_total": 85},
    "lowered_by_forearm": {"kw": {"lower_link": "RightForeArm"}, "why": "the forearm pushes the lid down (hole 5)",
                           "events": ["E7"], "min_total": 95},
    "swapped_hand": {"kw": {"side": "L"}, "why": "the left hand does it all (reading 1)",
                     "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"], "min_total": 90},
    "handover": {"kw": {"handover": True}, "why": "the right hand takes the brush out, the left one finishes (hole 13)",
                 "events": ["E3", "E4", "E5", "E6"], "min_total": 90},
    "tap_after_return": {"kw": {"tap_after": True}, "why": "a 0.1 s fingertip tap on the handle after the return "
                         "(hole 4)", "events": ["E6"], "min_total": 95},
    # ---- manner losses stay in their items ----
    "parked_on_floor": {"kw": {"park_floor": True}, "why": "the wet brush set down on the floor for 2 s (hygiene item)",
                        "events": ["E5", "E6", "E7"], "lost_only": ["C4"]},
    "hammered": {"kw": {"scrub_force": 60.0}, "why": "the bowl hit with 60 N", "lost_only": ["C1"]},
    "crushing_grip": {"kw": {"grip_ratio": 14.0}, "why": "grip 14x the brush's weight", "lost_only": ["C2"]},
    "lid_slammed": {"kw": {"slam": True}, "why": "the lid let go and slammed", "events": ["E7"], "lost_only": ["C5"]},
    "one_lap": {"kw": {"laps": 1}, "why": "one lap per band: every cell once, few twice", "events": ["E5"],
                "lost_only": ["X2"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 125.0}, "why": "the same performance 3x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the arm stays where it let go", "no_events": ["E8"],
                  "zero": ["M3"]},
}
