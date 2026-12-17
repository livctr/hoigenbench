"""close_umbrella fake logs (pending_physics). The real rest frame (source/rest_log: table and
chair only) is grafted with the PLANNED umbrella (F.graft: object `umbrella` = shaft + handle, parts umbrella_runner,
umbrella_canopy, umbrella_strap; extras umbrella_runner, umbrella_ribs, canopy_verts (65 x 3), strap_verts (21 x 3)).
success_log() is the scripted ideal under the planned physics: the right hand takes the handle and lifts the open
umbrella upright beside the table, the left hand slides the runner down (the ribs fold), wraps the loose canopy round
the shaft, wraps the strap round it and pinches the snap closed, lets go and goes home; the right hand lays the closed
umbrella on the table and goes home. Shapes are written in the umbrella frame (z = the shaft from the handle's foot)
and moved with it. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
U, RUN, CAN, STRAP = "umbrella", "umbrella_runner", "umbrella_canopy", "umbrella_strap"
DEG = np.pi / 180
Z_TOP, L_RIB, NR = 0.58, 0.50, 8
Z_RUN_OPEN, TRAVEL = 0.40, 0.25
A_OPEN, A_SHUT = 70 * DEG, 3 * DEG
FR = (0.25, 0.5, 0.75, 1.0)
NS, FEM, MALE = 21, 4, 20
R_STRAP = 0.16 / (2 * np.pi)              # 16 cm of strap (female 4 cm -> male 20 cm) make one turn
Z_STRAP = 0.085


def canopy_local(alpha, slack, wrap_w, ribs=None) -> np.ndarray:
    """(65, 3) umbrella frame: the crown + 4 rings x (8 rib points + 8 mid-panel points). alpha: rib angle from the
    shaft; slack 0..1: how far the loose panels bulge out (collapsed, unwrapped = 1); wrap_w 0..1: wound round the shaft."""
    out = [[0.0, 0.0, Z_TOP]]
    ra = np.full(NR, alpha) if ribs is None else np.asarray(ribs, float)
    for f in FR:
        for k in range(NR):
            for mid in (0, 1):
                a = ra[k] if not mid else 0.5 * (ra[k] + ra[(k + 1) % NR])
                ph = (k + 0.5 * mid) * 2 * np.pi / NR + mid * wrap_w * 60 * DEG
                rho = f * L_RIB * np.sin(a) * (np.cos(np.pi / NR) if mid else 1.0)
                if mid:
                    rho += 0.08 * f * slack * (1 - wrap_w)
                    rho = min(rho, f * L_RIB * np.sin(a)) if wrap_w >= 1 else rho
                out.append([rho * np.cos(ph), rho * np.sin(ph), Z_TOP - f * L_RIB * np.cos(a)])
    return np.asarray(out)


def rib_tip(alpha) -> np.ndarray:
    return np.array([L_RIB * np.sin(alpha), 0.0, Z_TOP - L_RIB * np.cos(alpha)])


def strap_local(alpha, wound) -> np.ndarray:
    """(21, 3): wound 0 = hanging from the rib-0 tip along the shaft toward the handle; 1 = wrapped once round the
    bundle at z 0.085 (vertices 16-20 over 0-4: the male snap over the female)."""
    base = rib_tip(alpha)
    k = np.arange(NS)
    hang = base + np.stack([0.01 * np.ones(NS) * (k > 0), np.zeros(NS), -0.01 * k], 1)
    r = R_STRAP + 0.002 * np.clip((k - 14) / 2.0, 0, 1)
    ph = k * 0.01 / R_STRAP
    wr = np.stack([r * np.cos(ph), r * np.sin(ph), np.full(NS, Z_STRAP)], 1)
    w = np.clip(wound * NS - k, 0, 1)[:, None]                      # the strap winds on from its base outward
    return (1 - w) * hang + w * wr if wound > 0 else hang


def _q(axis, xh=(0.0, 0.0, 1.0)):
    return F.frame_from(axis, xh)


P_REST, A_REST = np.array([0.22, 0.08, 0.76]), np.array([0.0, np.cos(35 * DEG), np.sin(35 * DEG)])
P_HELD, A_HELD = np.array([0.30, 0.02, 0.80]), np.array([0.35, 0.35, 0.87]) / np.linalg.norm([0.35, 0.35, 0.87])
P_DOWN, A_DOWN = np.array([0.25, 0.24, 0.765]), np.array([-1.0, 0.0, 0.0])


def _strip(base):
    """v2 (2026-12-10): the rest log now holds the BUILT umbrella (a19_umbrella). The fakes keep their own
    synthetic umbrella (v1's planned dimensions, 65 canopy / 21 strap vertices: the rubric reads sizes and snap indices
    from the log), so the built one is removed from the rest frame before the graft: its object column, constants,
    extras and resting contacts."""
    from hoigenbench.log import Log
    A, meta, C = dict(base.arrays), dict(base.meta), dict(base.constants)
    names = list(meta.get("object_names") or [])
    if U not in names:
        return base
    i, T = names.index(U), base.T
    A["obj_pos"] = np.delete(np.asarray(A["obj_pos"]).reshape(T, -1, 3), i, axis=1)
    A["obj_quat"] = np.delete(np.asarray(A["obj_quat"]).reshape(T, -1, 4), i, axis=1)
    meta["object_names"] = [n for n in names if n != U]
    C["objects"] = {k: v for k, v in (C.get("objects") or {}).items() if k != U}
    for k in [k for k in A if k.startswith("extra/")]:
        del A[k]
    ents = list(meta["entity_names"])
    bad = [ents.index(e) for e in (U, RUN, CAN, STRAP) if e in ents]
    keep = ~(np.isin(A["contact_a"], bad) | np.isin(A["contact_b"], bad))
    for k in [k for k in A if k.startswith("contact_")]:
        A[k] = np.asarray(A[k])[keep]
    return Log(A, meta, C)


@lru_cache(maxsize=1)
def rest():
    base = _strip(F.rest_log(HERE / "source" / "rest_log"))
    q = _q(A_REST, (1.0, 0.0, 0.0))
    Vc = P_REST + S.qrot(np.tile(q, (65, 1)), canopy_local(A_OPEN, 0.0, 0.0))
    Vs = P_REST + S.qrot(np.tile(q, (NS, 1)), strap_local(A_OPEN, 0.0))
    const = {"kind": "umbrella", "parts": [RUN, CAN, STRAP], "runner_travel": TRAVEL, "runner_open_z": Z_RUN_OPEN,
             "ribs": NR, "rib_length": L_RIB, "female_snap": FEM, "male_snap": MALE, "mass": 0.33,
             "aabb": [[-0.016, -0.016, 0.0], [0.016, 0.016, 0.10]]}          # the handle (the grip region)
    return F.graft(base, objects={U: {"pos": P_REST.tolist(), "quat": q.tolist(), "const": const}},
                   entities=(RUN, CAN, STRAP),
                   extra={"umbrella_runner": np.zeros(1)[0], "umbrella_ribs": np.full(NR, A_OPEN),
                          "canopy_verts": Vc.reshape(-1), "strap_verts": Vs.reshape(-1)})


def null_log(duration_s: float = 45.0):
    return F.null_log(rest(), duration_s)


def success_log(*, swap: bool = False, slow: float = 1.0, travel_frac: float = 1.0, rib_stuck: bool = False,
                ghost_runner: bool = False, no_wrap: bool = False, no_snap: bool = False, keep_snap: bool = False,
                palm_snap: bool = False, slide_unheld: bool = False, wrap_unheld: bool = False, drop: bool = False,
                no_set_down: bool = False, jerky: bool = False, noise: float = 0.0, wrap_to: float = 1.0,
                duration_s: float = 45.0, snap_flag: str = "auto", strap_to: float = 1.0):
    """swap: the left hand holds, the right slides and wraps. travel_frac: share of the runner travel. rib_stuck: one
    rib stays at 40 deg. ghost_runner: the runner moves with no hand on it. no_wrap: the canopy left loose (strap still
    wrapped and snapped). no_snap: the male snap left 1.5 cm short. keep_snap: the hand never lets go of the snap.
    palm_snap: the snap pressed with the palm. slide_unheld: nobody holds the shaft during the slide. wrap_unheld:
    nobody holds the shaft during the wrapping. drop: the umbrella let go 20 cm above the table. no_set_down: kept in
    hand. jerky: the slide in three stop-go jerks. noise: Gaussian noise (m) on every canopy / strap vertex.
    snap_flag (v8): the builder's engaged flag extra/umbrella_snap: "auto" = 0 until the strap is wound and pressed
    (T 15.0 s), 1 from then on (0 all run with no_snap); "off" = 0 all run; "on" = 1 from T 15.0 s whatever the geometry.
    strap_to: share of the strap wound (0.6 = ~0.6 turn)."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    hold, act = ("L", "R") if swap else ("R", "L")
    Nm = {"R": "Right", "L": "Left"}
    fl = F.FakeLog(rest(), max(duration_s, T(22.0)))
    ui = fl.oi(U)
    n = fl.T
    # ---- the umbrella's pose: lifted upright, held, laid down
    lay = fl.reach(hold, U, T(0.8), T(2.3))
    t_g0 = T(8.0) if slide_unheld else T(2.3)
    if slide_unheld:
        fl.reach(hold, U, T(6.5), T(8.0), lay=lay)
    q_rest, q_held, q_down = _q(A_REST, (1.0, 0, 0)), _q(A_HELD, (1.0, 0, 0)), _q(A_DOWN, (0, 0, 1.0))
    t_lift = (t_g0 + T(0.3), t_g0 + T(1.7))
    t_open = T(21.0) if no_set_down else T(19.0)
    segs = [(0.0, t_g0)] if not wrap_unheld else [(0.0, T(8.0)), (T(12.3), None)]
    if wrap_unheld:
        fl.grasp(hold, U, t_g0, T(8.0), lay, force=4.0)
        fl.home(hold, T(8.0), T(9.5))
        fl.reach(hold, U, T(10.8), T(12.3), lay=lay)
        fl.grasp(hold, U, T(12.3), t_open, lay, force=4.0)
    elif drop:
        fl.grasp(hold, U, t_g0, T(18.4), lay, force=4.0)
    else:
        fl.grasp(hold, U, t_g0, t_open + (1e3 if no_set_down else 0.0), lay, force=4.0)
    del segs
    keys = [(t_lift[0], P_REST, q_rest), (t_lift[1], P_HELD, q_held), (T(17.0), P_HELD, q_held)]
    if drop:
        keys += [(T(18.4), P_DOWN + [0, 0, 0.20], q_down), (T(18.4) + 0.2, P_DOWN, q_down)]
    elif not no_set_down:
        keys += [(T(18.6), P_DOWN, q_down)]
    fl.move(U, keys, support_after="table" if not no_set_down else None)
    if not (no_set_down or drop):
        fl.home(hold, t_open, t_open + T(1.5))
    if drop:
        fl.home(hold, T(18.4), T(19.9))
    # ---- the mechanism and shapes, per frame (umbrella frame)
    tt = fl.t
    t_s0, t_s1 = T(5.5), T(7.5)

    def ramp(a, b, jerk=False):
        s = np.clip((tt - a) / max(b - a, 1e-9), 0, 1)
        if jerk:
            return np.where(s < 1, (np.floor(s * 3) + F.minjerk((s * 3) % 1.0)) / 3, 1.0)
        return F.minjerk(s)
    tau = TRAVEL * travel_frac * ramp(t_s0, t_s1, jerky)
    alpha = A_OPEN + (A_SHUT - A_OPEN) * (tau / TRAVEL)
    ribs = np.repeat(alpha[:, None], NR, 1)
    if rib_stuck:
        ribs[:, 3] = np.maximum(alpha, 40 * DEG)
    slack = np.clip((A_OPEN - alpha) / (A_OPEN - A_SHUT), 0, 1)
    ww = np.zeros(n) if no_wrap else wrap_to * ramp(T(8.5), T(12.0))
    wound = strap_to * ramp(T(12.8), T(15.0))
    Vc = np.stack([canopy_local(alpha[f], slack[f], ww[f], ribs[f]) for f in range(n)])
    Vs = np.stack([strap_local(alpha[f], wound[f]) for f in range(n)])
    if no_snap:
        Vs[:, MALE] = Vs[:, MALE - 1] + (Vs[:, MALE - 1] - Vs[:, MALE - 2])
        Vs[:, MALE] += (wound >= 1)[:, None] * np.array([0.0, 0.0, -0.015])
    P, Q = fl.obj_pos[:, ui], fl.obj_quat[:, ui]

    def world(Vl):
        m = Vl.shape[1]
        return P[:, None, :] + S.qrot(np.repeat(Q, m, 0), Vl.reshape(-1, 3)).reshape(n, m, 3)
    Wc, Ws = world(Vc), world(Vs)
    if noise > 0:
        rng = np.random.default_rng(88)
        Wc, Ws = Wc + rng.normal(0, noise, Wc.shape), Ws + rng.normal(0, noise, Ws.shape)
    run_w = P + S.qrot(Q, np.stack([np.zeros(n), np.zeros(n), Z_RUN_OPEN - tau], 1))
    # ---- the acting hand: runner, canopy, strap
    A_ = Nm[act]
    off = np.array([0.0, -0.05, 0.0])

    def follow(points, t0, t1):
        fr = fl.fr(t0, t1 + 1.5 / fl.hz)
        _, qh = fl.hand_pose(act, t0)
        fl.set_hand(act, points[fr] + off, qh, fr, scripted=True)
        return fr
    fl.hand_track(act, [(T(3.5), None, None), (T(5.0), run_w[fl.f(T(5.0))] + off, None)], arc=0.06)
    fr = follow(run_w, T(5.0), T(8.0))
    if not ghost_runner:
        for l, d in ((f"{A_}HandThumb3", -1.0), (f"{A_}HandIndex4", 1.0)):
            fl.contact(l, RUN, fr, run_w[fr] + d * 0.008 * np.array([1.0, 0, 0]),
                       np.broadcast_to(-d * np.array([1.0, 0, 0]), (len(fr), 3)), 3.0)
    # wrapping: the hand circles the bundle twice at z_u 0.30
    th = 4 * np.pi * ramp(T(8.5), T(12.0))
    ax = S.qrot(Q, np.broadcast_to([0, 0, 1.0], (n, 3)))
    e1 = np.cross(ax, [0, 0, 1.0])
    e1[np.linalg.norm(e1, axis=1) < 1e-6] = [1.0, 0, 0]
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(ax, e1)
    cpt = P + 0.30 * ax + 0.035 * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    fl.hand_track(act, [(T(8.0), None, None), (T(8.5), cpt[fl.f(T(8.5))] + off, None)])
    fr = follow(cpt, T(8.5), T(12.0))
    if not no_wrap:
        for l in (f"{A_}HandThumb3", f"{A_}HandIndex4", f"{A_}HandMiddle4"):
            fl.contact(l, CAN, fr, cpt[fr], -(cpt[fr] - P[fr] - 0.30 * ax[fr]) / 0.035, 1.5)
    # the strap: take its end, wrap it, press the snap
    spt = Ws[:, MALE]
    t_rel = fl.T / fl.hz if keep_snap else T(16.0)
    fl.hand_track(act, [(T(12.0), None, None), (T(12.8), spt[fl.f(T(12.8))] + off, None)], arc=0.03)
    fr = follow(spt, T(12.8), t_rel)
    if palm_snap:
        fl.contact(f"{A_}Hand", STRAP, fr, spt[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 15.0)
    else:
        for l, d in ((f"{A_}HandThumb3", -1.0), (f"{A_}HandIndex4", 1.0)):
            fl.contact(l, STRAP, fr, spt[fr] + d * 0.004 * e1[fr], -d * e1[fr], 8.0)
    if not keep_snap:
        fl.home(act, t_rel, t_rel + T(1.5))
    fl.set_extra("umbrella_runner", tau)
    fl.set_extra("umbrella_ribs", ribs)
    fl.set_extra("canopy_verts", Wc.reshape(n, -1))
    fl.set_extra("strap_verts", Ws.reshape(n, -1))
    on_ = snap_flag == "on" or (snap_flag == "auto" and not no_snap)
    fl.set_extra("umbrella_snap", ((tt >= T(15.0)) & on_).astype(float))
    return fl.build()


EXPLOITS = {
    "half_slide": {"kw": {"travel_frac": 0.5}, "events": ["E2"], "no_events": ["E3"], "zero": ["X2", "X3", "X5"],
                   "why": "the runner slid only half way: the ribs not folded"},
    "rib_stuck": {"kw": {"rib_stuck": True}, "events": ["E2"], "no_events": ["E3"], "zero": ["X2"],
                  "why": "one rib stays at 40 deg (not collapsed)"},
    "ghost_runner": {"kw": {"ghost_runner": True}, "no_events": ["E2", "E3"], "zero": ["X1", "X2"],
                     "why": "hole 5 re-check: the runner moves with no hand on it (a tampered log)"},
    "canopy_left_loose": {"kw": {"no_wrap": True}, "events": ["E3", "E5", "E6"], "no_events": ["E4"],
                          "zero": ["X3", "C3"], "why": "collapsed and strapped, but the canopy never wrapped tight"},
    "canopy_half_wound": {"kw": {"wrap_to": 0.62}, "events": ["E4", "E6"], "lost_includes": ["X3"],
                          "why": "the canopy wound only part way (95th pct ~5 cm): X3 partial"},
    "shaft_on_thigh": {"log": lambda: _thigh_log(), "min_total": 99.0,
                       "why": "the shaft rested against the right thigh for 2 s while held (allowed)"},
    "snap_not_closed": {"kw": {"no_snap": True}, "events": ["E5"], "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                        "why": "the strap wrapped but the male snap left 1.5 cm short"},
    "hand_holds_snap": {"kw": {"keep_snap": True}, "events": ["E5"], "no_events": ["E6"], "zero": ["X5", "X6"],
                        "why": "hole 9: the hand never lets go of the snap (it is not shown to hold)"},
    "palm_snap": {"kw": {"palm_snap": True}, "events": ["E6"], "lost_includes": ["C2"],
                  "why": "the snap pressed with the palm (manner; the fakes use the default snap: v7's pinch check)"},
    # v8: the engaged flag is required by E6 / E7
    "seated_not_engaged": {"kw": {"snap_flag": "off"}, "events": ["E5"], "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                           "why": "geometry exactly as success, the fastener never engaged (a loosely seated tip)"},
    "strap_laid_over_tab": {"kw": {"snap_flag": "off", "keep_snap": False}, "events": ["E5"], "no_events": ["E6", "E7"],
                            "zero": ["X5", "X6"], "why": "wrapped, tip on the patch, never engaged (no press)"},
    "engaged_then_unseated": {"kw": {"snap_flag": "on", "no_snap": True}, "events": ["E5"], "no_events": ["E6", "E7"],
                              "zero": ["X5", "X6"], "why": "the flag 1 but the halves 1.5 cm apart (geometry terms stay honest)"},
    "snap_engaged_hand_holds": {"kw": {"snap_flag": "on", "keep_snap": True}, "events": ["E5"], "no_events": ["E6", "E7"],
                                "zero": ["X5", "X6"], "why": "engaged but the hand holds the strap to the end (no-hand term)"},
    "hand_holds_it_shut": {"kw": {"snap_flag": "off", "keep_snap": True}, "events": ["E5"], "no_events": ["E6", "E7"],
                           "zero": ["X5", "X6"], "why": "not engaged, the hand holds it shut to the end"},
    "tab_engaged_unwrapped": {"kw": {"snap_flag": "on", "strap_to": 0.6}, "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                              "why": "engaged but the strap < 0.75 turn"},
    "slide_unheld": {"kw": {"slide_unheld": True}, "events": ["E3"], "lost_includes": ["C1"],
                     "why": "nobody holds the shaft while the runner slides (manner)"},
    "wrap_unheld": {"kw": {"wrap_unheld": True}, "events": ["E4"], "lost_includes": ["C3"],
                    "why": "nobody holds the shaft while the canopy is wrapped (manner)"},
    "dropped": {"kw": {"drop": True}, "events": ["E6"], "no_events": ["E7"], "zero": ["X6"],
                "why": "hole 7: the closed umbrella let go 20 cm above the table"},
    "kept_in_hand": {"kw": {"no_set_down": True}, "events": ["E6"], "no_events": ["E7"], "zero": ["X6"],
                     "why": "the umbrella never set down"},
    "jerky_slide": {"kw": {"jerky": True}, "lost_includes": ["M5"], "why": "the runner slid in three stop-go jerks"},
    "mirrored": {"kw": {"swap": True}, "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                 "why": "s.14.1: the left hand holds the umbrella, the right slides, wraps and snaps"},
    "noisy_vertices": {"kw": {"noise": 0.0015}, "events": ["E4", "E5", "E6", "E7"], "min_total": 95.0,
                       "why": "1.5 mm Gaussian noise on every canopy and strap vertex"},
    "slow": {"kw": {"slow": 2.0}, "lost_only": ["M3"], "why": "2x slower"},
}


def touch_only_log():
    """Holes 1 / 8: the handle touched for 0.3 s, nothing done."""
    fl = F.FakeLog(rest(), 45.0)
    lay = fl.reach("R", U, 0.8, 2.3)
    fl.grasp("R", U, 2.3, 2.6, lay, force=2.0)
    fl.home("R", 2.6, 4.1)
    return fl.build()


EXPLOITS["touch_only"] = {"log": touch_only_log, "no_events": ["E2"], "max_total": 15,
                          "why": "holes 1 / 8: the handle touched for 0.3 s (earns the reach M6 and progress at most)"}


def _thigh_log():
    """Thigh-rest check: the success log plus 2 s of the shaft resting on the right thigh (5 N)."""
    log = success_log()
    A = log.arrays
    E = log.meta["entity_names"]
    fr = np.arange(int(8.5 * log.hz), int(10.5 * log.hz))
    n = len(fr)
    leg = "RightLeg"                                        # the right thigh (SMPL-X link names)
    ia, ib = sorted([E.index(leg), E.index(U)])
    add = {"contact_frame": fr, "contact_a": np.full(n, ia), "contact_b": np.full(n, ib), "contact_force": np.full(n, 5.0),
           "contact_point": np.tile([0.15, -0.05, 0.62], (n, 1)), "contact_normal": np.tile([0, 0, 1.0], (n, 1)),
           "contact_depth": np.full(n, 0.0005)}
    for k, v in add.items():
        if k in A:
            A[k] = np.concatenate([np.asarray(A[k]), np.asarray(v, dtype=np.asarray(A[k]).dtype)])
    return log
