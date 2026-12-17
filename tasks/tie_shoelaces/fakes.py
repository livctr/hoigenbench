"""tie_shoelaces fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck tie_shoelaces --write-rest` from the buildable scene: table, chair, the rigid sneaker) is grafted with
the PLANNED lace (F.graft: 101 vertices as extra/laces_verts, entity `laces`; geometry from task.yaml's
pending_objects). success_log() is the scripted ideal under the planned physics: both hands take the free ends, lift
and cross them, tuck one under and pull a snug half knot, the left hand forms a loop, the right end is wrapped round
the loop's neck and pulled through as the second loop, both loops are pulled tight, the hands let go, then the right
hand lifts the shoe 12 cm for 2 s (the bow holds), sets it down and goes home. Lace shapes are keyframes in the shoe
frame (helices, ellipses), resampled at the lace's 1 cm spacing and blended in time. Keyword switches make the
exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
SHOE, LACES = "shoe", "laces"
N, SP = 101, 0.01
NT = 38                                   # vertices per free end (0..38 from the eyelet); vertex 38 / 62 at the eyelets
IL, IR = NT, N - 1 - NT
EL, ER = np.array([0.06, 0.02, 0.080]), np.array([0.06, -0.02, 0.080])     # top eyelets (task.yaml pairs_local[0])
PAIRS = [(EL, ER), (np.array([0.085, 0.02, 0.08]), np.array([0.085, -0.02, 0.08])),
         (np.array([0.11, 0.02, 0.08]), np.array([0.11, -0.02, 0.08]))]
C0 = np.array([0.06, 0.0, 0.080])         # the throat centre between the top eyelets
EX = np.array([1.0, 0.0, 0.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def resample(path, n_seg=NT, sp=SP, tip_dir=(0.0, 0.0, -1.0)) -> np.ndarray:
    """(n_seg+1, 3): points at arc lengths 0, sp, ... along the polyline `path`; past its end along tip_dir."""
    P = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.arange(n_seg + 1) * sp
    out = np.empty((n_seg + 1, 3))
    td = _unit(tip_dir)
    for k, d in enumerate(s):
        if d >= cum[-1]:
            out[k] = P[-1] + (d - cum[-1]) * td
        else:
            i = int(np.searchsorted(cum, d, side="right") - 1)
            out[k] = P[i] + (P[i + 1] - P[i]) * ((d - cum[i]) / max(seg[i], 1e-12))
    return out


def lacing_run() -> np.ndarray:
    """(N - 2 NT, 3) interior vertices of the criss-cross through the 3 pairs (left top -> right top), shoe frame."""
    (l1, r1), (l2, r2), (l3, r3) = PAIRS
    dn, up = np.array([0, 0, -0.006]), np.array([0, 0, 0.004])
    P = np.array([l1, l1 + dn, r2 + dn, r2 + up, l3 + up, l3 + dn, r3 + dn, r3 + up, l2 + up, l2 + dn, r1 + dn, r1])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0, cum[-1], IR - IL + 1)
    return np.stack([np.interp(s, cum, P[:, k]) for k in range(3)], 1)[1:-1]


def helix(side: float, z_top=0.016, lift=0.0, twist=True) -> np.ndarray:
    """The half-knot part of one end: from its eyelet, spiralling in to r 4 mm and one full turn round the vertical
    axis through the throat centre (both ends turn the same way: they wrap round each other), rising z_top."""
    u = np.linspace(0, 1, 30)
    r = np.interp(u, [0, 0.25, 1], [0.02, 0.004, 0.004])
    sm = np.clip((u - 0.15) / 0.7, 0, 1)
    ph = side * np.pi / 2 + (2 * np.pi * (3 * sm ** 2 - 2 * sm ** 3) if twist else 0.0)
    z = C0[2] + lift * np.clip(u / 0.25, 0, 1) + z_top * u
    return np.stack([C0[0] + r * np.cos(ph), C0[1] + r * np.sin(ph), z], 1)


def ellipse(side: float, centre, a=0.031, b=0.012, delta=0.25, n=40) -> np.ndarray:
    """A bow loop: an ellipse in the plane of x and y' (y tilted 30 deg up, toward `side`), from one leg at its neck
    round to the other leg (legs 2 b sin(delta) ~ 7 mm apart)."""
    yp = np.array([0.0, side * np.cos(np.pi / 6), np.sin(np.pi / 6)])
    ps = np.linspace(-np.pi + delta, np.pi - delta, n)
    return np.asarray(centre) + a * np.cos(ps)[:, None] * yp + b * np.sin(ps)[:, None] * EX * side


def wrap(o, axis, rho=0.011, adv=0.006, th0=-np.pi / 2, n=24) -> np.ndarray:
    a = _unit(axis)
    u1 = EX
    u2 = np.cross(a, u1)
    th = np.linspace(th0, th0 + 2 * np.pi, n)
    s = np.linspace(0, adv, n)
    return np.asarray(o) + s[:, None] * a + rho * (np.cos(th)[:, None] * u1 + np.sin(th)[:, None] * u2)


def droop(T_: np.ndarray, k=0.4) -> np.ndarray:
    out = T_.copy()
    out[:, 2] -= k * np.maximum(0.0, np.abs(out[:, 1]) - 0.015)
    return out


def tails(key: str, mirror: bool = False, loose: bool = False) -> tuple[np.ndarray, np.ndarray, int | None, int | None]:
    """One keyframe: (L end (39, 3) from its eyelet, R end, held index on L, held index on R), shoe frame."""
    s = {"L": 1.0, "R": -1.0}
    out, held = {}, {}
    core_up = np.array([0.06, 0.0, 0.098])
    for sd in ("L", "R"):
        g = s[sd]
        E = EL if g > 0 else ER
        if key == "rest":
            P = resample([E, E + [0, 0.015 * g, -0.01], [0.06, 0.055 * g, 0.03], [0.06, 0.07 * g, 0.002],
                          [0.0, 0.10 * g, 0.002], [-0.08, 0.13 * g, 0.002]], tip_dir=(-1.0, 0.3 * g, 0.0))
            h = 22
        elif key == "lifted":
            P = resample([E, E + [0, 0, 0.01], [0.05, 0.06 * g, 0.24]], tip_dir=(0.0, 0.3 * g, -1.0))
            h = 15
        elif key == "crossed":       # L high to the right, R lower to the left
            hi = 0.17 if g > 0 else 0.13
            P = resample([E, [0.062, 0.0, 0.11 if g > 0 else 0.098], [0.05, -0.07 * g, hi]], tip_dir=(0.0, -0.3 * g, -1))
            h = 15
        elif key in ("half", "half_loose", "flat"):
            if key == "flat":        # no knot: each end straight out from its eyelet
                H = np.array([E, E + [0, 0.004 * g, 0.016]])
            else:
                H = helix(g, lift=0.08 if key == "half_loose" else 0.0)
            P = resample(list(H) + [[0.05, 0.13 * g, 0.13]], tip_dir=(0.0, 0.3 * g, -1.0))
            h = 15
        else:
            P, h = None, None
        out[sd], held[sd] = P, h
    if key in ("loop", "bow", "tight", "drooped", "noknot_loops", "nowrap"):
        knot = key != "noknot_loops"
        H = {sd: (helix(s[sd], lift=0.08 if loose else 0.0) if knot else np.array([EL if sd == "L" else ER, (EL if sd == "L" else ER) +
                                                      [0, 0.004 * s[sd], 0.016]])) for sd in ("L", "R")}
        c1 = np.array([0.06, 0.045, 0.106])
        lp1 = ellipse(1.0, c1)
        L = list(H["L"]) + list(lp1)
        out["L"] = resample(L, tip_dir=(-0.5, 0.5, -0.7))
        held["L"] = int(np.argmin(np.linalg.norm(out["L"] - lp1[0], axis=1)))
        if key == "loop":
            out["R"] = resample(list(H["R"]) + [[0.05, -0.13, 0.13]], tip_dir=(0.0, -0.3, -1.0))
            held["R"] = 15
        else:
            c2 = np.array([0.06, -0.045, 0.106])
            lp2 = ellipse(-1.0, c2)
            o1 = 0.5 * (lp1[0] + lp1[-1])
            yp = np.array([0.0, np.cos(np.pi / 6), np.sin(np.pi / 6)])
            if key == "nowrap" or not knot:
                R = list(H["R"]) + list(lp2)
            else:
                R = list(H["R"]) + list(wrap(o1 + 0.002 * yp, yp)) + [core_up] + list(lp2)
            out["R"] = resample(R, tip_dir=(-0.5, -0.5, -0.7))
            # the R hand on loop 2's far end (its tip), the L hand at loop 1's neck (bow) / tip (tight)
            dR = np.linalg.norm(out["R"] - lp2[len(lp2) // 2], axis=1)
            held["R"] = int(np.argmin(dR))
            if key in ("tight", "drooped", "nowrap", "noknot_loops"):
                dL = np.linalg.norm(out["L"] - lp1[len(lp1) // 2], axis=1)
                held["L"] = int(np.argmin(dL))
        if key == "drooped":
            out = {k: droop(v) for k, v in out.items()}
    if key == "hanging":             # untied: both ends hang from their eyelets (the shoe lifted)
        for sd in ("L", "R"):
            g = s[sd]
            E = EL if g > 0 else ER
            out[sd] = resample([E, E + [0, 0.02 * g, 0.0], E + [0, 0.05 * g, -0.03]], tip_dir=(0.0, 0.15 * g, -1.0))
            held[sd] = None
    L, R, hL, hR = out["L"], out["R"], held["L"], held["R"]
    if mirror:                       # mirror y: the left end takes the right end's shape and vice versa
        m = np.array([1.0, -1.0, 1.0])
        L, R, hL, hR = R * m, L * m, hR, hL
    return L, R, hL, hR


def assemble(L, R) -> np.ndarray:
    """(N, 3) shoe-frame lace: vertex 0 = the left tip ... the left eyelet (38) ... lacing ... (62) ... right tip."""
    return np.concatenate([L[::-1], lacing_run(), R], 0)


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    i = base.meta["object_names"].index(SHOE)
    p = np.asarray(base.arrays["obj_pos"], float).reshape(base.T, -1, 3)[-1, i]
    q = np.asarray(base.arrays["obj_quat"], float).reshape(base.T, -1, 4)[-1, i]
    L, R, _, _ = tails("rest")
    V = p + S.qrot(np.tile(q, (N, 1)), assemble(L, R))
    const = {"kind": "cord", "entity": LACES, "n": N, "spacing": SP, "i_left": IL, "i_right": IR,
             "diameter": 0.004, "eyelet_top_local": [EL.tolist(), ER.tolist()],
             "eyelet_pairs_local": [[a.tolist(), b.tolist()] for a, b in PAIRS],
             "aabb": [[-0.005, -0.005, -0.005], [0.005, 0.005, 0.005]]}
    return F.graft(base, objects={LACES: {"pos": V[IL].tolist(), "const": const}}, extra={"laces_verts": V})


def null_log(duration_s: float = 45.0):
    return F.null_log(rest(), duration_s)


def _seq(variant: dict) -> list[tuple[float, str]]:
    """The keyframe schedule [(t, key)] in unscaled seconds."""
    half = "half_loose" if variant.get("loose") else ("flat" if variant.get("laid") else "half")
    seq = [(2.5, "rest"), (4.0, "lifted"), (5.5, "crossed"), (7.5, half)]
    if variant.get("half_only"):
        return seq
    if variant.get("laid"):
        return seq + [(9.5, "flat"), (12.0, "noknot_loops"), (13.0, "noknot_loops")]
    seq += [(9.5, "loop")]
    if variant.get("nowrap"):
        return seq + [(12.0, "nowrap"), (13.0, "nowrap")]
    return seq + [(12.0, "bow"), (13.0, "tight")]


def success_log(*, swap: bool = False, slow: float = 1.0, loose: bool = False, laid: bool = False,
                nowrap: bool = False, half_only: bool = False, slips: bool = False, no_lift: bool = False,
                keep_holding: bool = False, pinch_in_lift: bool = False, lift_dz: float = 0.12,
                drop_shoe: bool = False, one_hand: bool = False, palm: bool = False, drag: float = 0.0,
                noise: float = 0.0, duration_s: float = 45.0):
    """swap: mirrored (the right hand makes the first loop, the left wraps; the left hand lifts). loose: the half knot
    8 cm above the eyelets. laid: loops laid out with no half knot and no wrap. nowrap: half knot + two loops, never
    wrapped. half_only: stop after the half knot. slips: the bow falls apart when the shoe is lifted (planned physics
    with too little cord friction, or a loose bow). no_lift. keep_holding: a hand keeps the bow through the lift.
    pinch_in_lift: the hands let go, then a hand pinches the bow during the lift. lift_dz: lift height. drop_shoe:
    let go 8 cm above the table. one_hand: only one hand touches the laces. palm: laces pressed with palms (no pinch).
    drag: the unheld shoe dragged this far (m) while tying. noise: vertex noise (m, Gaussian, every frame)."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    v = dict(loose=loose, laid=laid, nowrap=nowrap, half_only=half_only)
    seq = [(T(t), key) for t, key in _seq(v)]
    hand_of = {"L": "R" if swap else "L", "R": "L" if swap else "R"}      # which hand holds which end (by side)
    fl = F.FakeLog(rest(), max(duration_s, T(25.0)))
    Nm = {"R": "Right", "L": "Left"}
    shoe_i = fl.oi(SHOE)
    # ---- shoe drag (the unheld shoe pulled along by lace tension while tying)
    if drag > 0:
        p0, q0 = fl.obj_pose(SHOE, 0.0)
        fl.move(SHOE, [(T(5.5), p0, q0), (T(7.5), p0 + [drag, 0, 0], q0)], slide=True)
    # ---- the lace shapes per frame (shoe frame), blended between keyframes
    keys = [(t, tails(key, mirror=swap, loose=loose)) for t, key in seq]
    t_rel = T(13.0) if not keep_holding else None
    t_end_tie = seq[-1][0]
    Vloc = np.repeat(assemble(*keys[0][1][:2])[None], fl.T, 0)
    handpt = {s_: np.full((fl.T, 3), np.nan) for s_ in ("L", "R")}
    for (ta, ka), (tb, kb) in zip(keys[:-1], keys[1:]):
        Va, Vb = assemble(*ka[:2]), assemble(*kb[:2])
        fr = fl.fr(ta, tb)
        u = F.minjerk((fl.t[fr] - ta) / max(tb - ta, 1e-9))[:, None, None]
        Vloc[fr] = (1 - u) * Va + u * Vb
        for j, sd in enumerate(("L", "R")):
            ia, ib = ka[2 + j], kb[2 + j]
            Pa = Va[IL - ia] if sd == "L" else Va[IR + ia]
            Pb = Vb[IL - ib] if sd == "L" else Vb[IR + ib]
            handpt[sd][fr] = (1 - u[:, 0]) * Pa + u[:, 0] * Pb
    last = assemble(*keys[-1][1][:2])
    fr_after = fl.fr(t_end_tie, 1e6)
    Vloc[fr_after] = last
    if not half_only and not laid and not nowrap:
        # released: the loops droop over 0.6 s
        Vd = assemble(*tails("drooped", mirror=swap, loose=loose)[:2])
        fr = fl.fr(T(13.0), T(13.6))
        u = F.minjerk((fl.t[fr] - T(13.0)) / T(0.6))[:, None, None]
        Vloc[fr] = (1 - u) * last + u * Vd
        Vloc[fl.fr(T(13.6), 1e6)] = Vd
    for j, sd in enumerate(("L", "R")):
        kb = keys[-1][1]
        idx = kb[2 + j]
        handpt[sd][fr_after] = last[IL - idx] if sd == "L" else last[IR + idx]
    # ---- the lift (by the hand that held the right end; mirrored under swap)
    lifter = hand_of["R"]
    t_lift0, t_up, t_hold, t_down, t_open = T(16.0), T(17.5), T(19.5), T(20.7), T(21.0)
    do_lift = not (no_lift or half_only or laid or nowrap)
    if do_lift:
        if slips:
            Vh = assemble(*tails("hanging", mirror=swap)[:2])
            fr = fl.fr(T(17.0), T(17.5))
            u = F.minjerk((fl.t[fr] - T(17.0)) / T(0.5))[:, None, None]
            V0 = Vloc[fl.f(T(17.0))].copy()
            Vloc[fr] = (1 - u) * V0 + u * Vh
            Vloc[fl.fr(T(17.5), 1e6)] = Vh
    # ---- hands: reach to the first hold points, pinch and follow, release and go home
    t_take = T(2.5)
    p_shoe, q_shoe = fl.obj_pose(SHOE, 0.0)

    def world(P, frames):
        return fl.obj_pos[frames, shoe_i] + S.qrot(fl.obj_quat[frames, shoe_i], P)
    t_off = {sd: (T(13.0) if t_rel is not None else T(21.5)) for sd in ("L", "R")}
    if half_only:
        t_off = {"L": T(8.0), "R": T(8.0)}
    for sd in ("L", "R"):
        side = hand_of[sd]
        if one_hand and side == "L":
            continue
        off = np.array([0.0, -0.04, 0.05])                    # palm behind and above the pinch point (world)
        fr_w = fl.fr(t_take, t_off[sd] + 1.5 / fl.hz)        # through the release frame (home starts there)
        P = world(handpt[sd][fr_w], fr_w)
        fl.hand_track(side, [(T(0.8), None, None), (t_take, P[0] + off, None)], arc=0.06)
        _, qh = fl.hand_pose(side, t_take)
        fl.set_hand(side, P + off, qh, fr_w, scripted=True)
        if palm:
            fl.contact(f"{Nm[side]}Hand", LACES, fr_w, P, np.broadcast_to([0, 0, -1.0], (len(fr_w), 3)), 1.5)
        else:
            for l, d in ((f"{Nm[side]}HandThumb3", -1.0), (f"{Nm[side]}HandIndex4", 1.0)):
                fl.contact(l, LACES, fr_w, P + d * 0.003 * EX, np.broadcast_to(-d * EX, (len(fr_w), 3)), 1.5)
        if t_rel is not None or side != lifter:
            fl.home(side, t_off[sd], t_off[sd] + T(1.5))
    if one_hand:
        fl.home("L", T(0.5), T(1.0))
    if do_lift:
        if t_rel is None and lifter in (hand_of["L"], hand_of["R"]):
            # keep_holding: the end-holding hand of the right end stays on the bow; the other hand lifts
            lifter = hand_of["L"]
            fl.home(lifter, T(13.0), T(14.5))
        lay = fl.reach(lifter, SHOE, T(14.5), t_lift0)
        p0, q0 = fl.obj_pose(SHOE, t_lift0)
        up = p0 + [0, 0, lift_dz]
        if drop_shoe:
            fl.grasp(lifter, SHOE, t_lift0, t_hold + T(0.2), lay, force=4.0)
            fl.move(SHOE, [(T(16.3), p0, q0), (t_up, up, q0), (t_hold + T(0.2), up, q0),
                           (t_hold + T(0.2) + 0.16, p0, q0)], support_after=None)     # free fall from 12 cm ~0.16 s
            fl.home(lifter, t_hold + T(0.2), t_hold + T(1.7))
        else:
            fl.grasp(lifter, SHOE, t_lift0, t_open, lay, force=4.0)
            fl.move(SHOE, [(T(16.3), p0, q0), (t_up, up, q0), (t_hold, up, q0), (t_down, p0, q0)])
            fl.home(lifter, t_open, t_open + T(1.5))
        if pinch_in_lift:
            other = hand_of["L"] if lifter == hand_of["R"] else hand_of["R"]
            fr_p = fl.fr(T(17.0), T(19.0))
            P = world(np.broadcast_to(np.array([0.06, 0.0, 0.10]), (len(fr_p), 3)), fr_p)
            fl.hand_track(other, [(T(15.0), None, None), (T(17.0), P[0] + [0, -0.04, 0.05], None)], arc=0.04)
            _, qh = fl.hand_pose(other, T(17.0))
            fl.set_hand(other, P + [0, -0.04, 0.05], qh, fr_p, scripted=True)
            for l, d in ((f"{Nm[other]}HandThumb3", -1.0), (f"{Nm[other]}HandIndex4", 1.0)):
                fl.contact(l, LACES, fr_p, P + d * 0.003 * EX, np.broadcast_to(-d * EX, (len(fr_p), 3)), 1.5)
            fl.home(other, T(19.0), T(20.5))
    # ---- world lace vertices (they move with the shoe)
    allf = np.arange(fl.T)
    W = fl.obj_pos[:, shoe_i][:, None, :] + S.qrot(np.repeat(fl.obj_quat[:, shoe_i], N, 0),
                                                    Vloc.reshape(-1, 3)).reshape(fl.T, N, 3)
    if noise > 0:
        W = W + np.random.default_rng(42).normal(0.0, noise, W.shape)
    del allf
    fl.set_extra("laces_verts", W.reshape(fl.T, -1))
    return fl.build()


EXPLOITS = {
    "bow_slips_when_lifted": {"kw": {"slips": True}, "events": ["E5"], "no_events": ["E6", "E7"],
                              "zero": ["X5", "X6", "M5"],
                              "why": "the bow falls apart when the shoe is lifted (a loose bow, or cord friction too "
                                     "low in the planned model): the success criterion is not met"},
    "laid_bow_no_knot": {"kw": {"laid": True}, "no_events": ["E2", "E3", "E4"], "max_total": 20,
                         "why": "two loops laid out over the throat with no half knot and no wrap (the shape of a bow, "
                                "not a knot)"},
    "loops_not_wrapped": {"kw": {"nowrap": True}, "events": ["E2", "E3"], "no_events": ["E4"],
                          "zero": ["X3", "X4", "X5", "X6"],
                          "why": "half knot and two loops, but the second lace never wraps round the first loop"},
    "half_knot_only": {"kw": {"half_only": True}, "events": ["E2"], "no_events": ["E3", "E4"],
                       "zero": ["X2", "X3", "X5"], "why": "only the half knot is tied"},
    "loose_half_knot": {"kw": {"loose": True}, "no_events": ["E2"], "zero": ["X1", "X3", "X5"],
                        "why": "the half knot tied 8 cm up the laces, not snug on the shoe"},
    "never_lifted": {"kw": {"no_lift": True}, "events": ["E4", "E5"], "no_events": ["E6", "E7"],
                     "zero": ["X5", "X6"], "why": "the bow is tied but the shoe is never lifted (holding not shown)"},
    "hand_keeps_bow": {"kw": {"keep_holding": True}, "events": ["E4"], "no_events": ["E6", "E7"],
                       "zero": ["X5", "X6"],
                       "why": "hole 9: a hand keeps holding the bow through the lift (it lets go only afterwards)"},
    "bow_pinched_in_lift": {"kw": {"pinch_in_lift": True}, "events": ["E5"], "no_events": ["E6"],
                            "zero": ["X5", "X6"], "why": "the hands let go, then a hand holds the bow while the shoe "
                                                         "is lifted"},
    "small_lift": {"kw": {"lift_dz": 0.04}, "no_events": ["E6"], "zero": ["X5"],
                   "why": "the shoe raised only 4 cm"},
    "shoe_dropped": {"kw": {"drop_shoe": True}, "events": ["E6"], "no_events": ["E7"], "zero": ["X6"],
                     "why": "hole 7: the shoe let go 12 cm up and dropped onto the table"},
    "one_hand": {"kw": {"one_hand": True}, "lost_includes": ["C1"],
                 "why": "only one hand works the laces (the ADL is bimanual; manner)"},
    "palm_handling": {"kw": {"palm": True}, "lost_includes": ["C2"],
                      "why": "the laces pressed with the palms, never pinched (manner)"},
    "shoe_dragged": {"kw": {"drag": 0.06}, "events": ["E4", "E6"], "lost_includes": ["C3"],
                     "why": "the unheld shoe pulled 6 cm across the table by the laces"},
    "mirrored": {"kw": {"swap": True}, "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                 "why": "s.14.1: the right hand makes the first loop, the left wraps; the left hand lifts"},
    "noisy_vertices": {"kw": {"noise": 0.0015}, "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                       "why": "hole 3: 1.5 mm Gaussian noise on every vertex every frame (the measures are geometric)"},
    "slow": {"kw": {"slow": 2.2}, "lost_only": ["M3"], "why": "2.2x slower"},
}


def touch_only_log():
    """Holes 1 / 8: a hand touches a lace for 0.3 s and goes home."""
    fl = F.FakeLog(rest(), 45.0)
    V = np.asarray(fl.extra["laces_verts"][0], float).reshape(N, 3)
    P = V[IR + 22]
    fl.hand_track("R", [(0.8, None, None), (2.5, P + [0, -0.04, 0.05], None), (2.8, P + [0, -0.04, 0.05], None)],
                  arc=0.06)
    for l, d in (("RightHandThumb3", -1.0), ("RightHandIndex4", 1.0)):
        fr = fl.fr(2.5, 2.8)
        fl.contact(l, LACES, fr, np.broadcast_to(P + d * 0.003 * EX, (len(fr), 3)),
                   np.broadcast_to(-d * EX, (len(fr), 3)), 1.5)
    fl.home("R", 2.8, 4.3)
    return fl.build()


EXPLOITS["touch_only"] = {"log": touch_only_log, "no_events": ["E2"], "max_total": 15,
                          "why": "holes 1 / 8: a lace touched for 0.3 s, nothing tied (earns the reach M6 and part of "
                                 "M1 / M4 progress at most)"}
