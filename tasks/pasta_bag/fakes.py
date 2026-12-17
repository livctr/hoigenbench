"""pasta_bag fake logs on the BUILT bag (task v3; rewired 2026-11-22 for the task v2 rubric, source/rubric.md s.7c).

The rest frame is the real one (source/rest_log, written by `hgb taskcheck pasta_bag --write-rest` from the built scene:
table, chair, the hollow pot, f8_scissors, the b9_pasta_bag film bag with its sealed top on the fracture law, 227 pasta
spheres from task v3; 300 in v2). Nothing is grafted. success_log() scripts the logged signals a real run produces:
  * extra/bag_verts (the 243 film vertices, then 2 x 22 marker points on the sealed top cell) move with the bag as a
    rigid body (tube frame: x across W, y across D, z up from the bottom centre, fitted to the rest frame; the rest sag
    blends out during the lift);
  * extra/bag_cut_if<k> (intact ligament fraction of ring vertex k, FractureHook), bag_cut_sep, bag_cut_intact: a ring
    vertex's 4 ligaments fail as the blades shut on it (1 -> 0.5 -> 0); after the last one the top cell drops away;
  * the logged object `bag` is the frame VERTEX (constants frame_vertex, no rotation), as the builder logs it.
The ideal: the left hand picks the bag up by its top (a pinch 1 cm under the cut line) and holds it upright; the right
hand takes the scissors and cuts across the top ring column by column (blades spanning both walls, one stroke per
column); lays the scissors down closed; the left hand tips the bag over the pot until about half the pasta is in, sets
it down; both hands go home. Switches make the exploit fakes."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
SCI, PART, POT, BAG, PASTA = "scissors", "scissors_part", "pot", "bag", "pasta"
DEG = np.pi / 180


@lru_cache(maxsize=1)
def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def _kabsch(A, B):
    """R, t with B ~ A @ R.T + t (least squares)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def bag_local(c):
    """b9_pasta_bag points in the tube frame: the flex vertices (constants rest_points) then the top cell's markers
    (top_marks_local, in the top frame = the tube frame at the cut line). Returns (points, number of film vertices)."""
    pts = np.asarray(c["rest_points"], float)
    top = np.asarray(c["top_marks_local"], float) + np.array([0.0, 0.0, float(c["cut_line_z"])])
    return np.vstack([pts, top]), len(pts)


def _frame_track(t, keys):
    """Frame keyframes [(t, p, q)] -> per-frame (T, 3), (T, 4) with min-jerk segments."""
    T = len(t)
    P, Q = np.zeros((T, 3)), np.zeros((T, 4))
    P[:], Q[:] = keys[0][1], keys[0][2]
    for (t0, p0, q0), (t1, p1, q1) in zip(keys[:-1], keys[1:]):
        m = (t >= t0) & (t < t1)
        u = F.minjerk((t[m] - t0) / max(t1 - t0, 1e-9))
        P[m] = (1 - u)[:, None] * p0 + u[:, None] * p1
        Q[m] = S.qnorm(S.qslerp(q0, q1, u))
        P[t >= t1], Q[t >= t1] = p1, q1
    return P, Q


def _rot(Q, X):
    """Rotate local points X (n, 3) by per-frame quats Q (T, 4) -> (T, n, 3)."""
    T, n = len(Q), len(X)
    return S.qrot(np.repeat(Q, n, axis=0), np.tile(X, (T, 1))).reshape(T, n, 3)


def success_log(*, swap: bool = False, film_holds: bool = False, n_strokes: int | None = None, tear: bool = False,
                slip: bool = False, cut_beside: bool = False, cut_low: bool = False, open_scissors: bool = False,
                keep_scissors: bool = False, no_pour: bool = False, pour_frac: float = 0.5, spill: float = 0.0,
                no_hold: bool = False, slow: float = 1.0, no_return: bool = False, palm_cut: bool = False,
                dunk: bool = False, duration_s: float = 60.0):
    """swap: the right hand holds and pours, the left cuts. film_holds: the blades shut on the ring but the film never
    parts (the blade force stays under the strength). n_strokes: strokes made (one column each, default all 9).
    tear: the ring vertices freed with no stroke at all. slip: the cut line slips out of the open jaws, the blades shut
    empty, the ring vertices freed anyway. cut_beside: the strokes 5 cm beyond the top (the film stays whole).
    cut_low: the strokes 10 cm below the cut line (through the pasta), the ring vertices freed anyway.
    open_scissors: laid down open (30 deg). keep_scissors: never laid down. no_pour: never poured. pour_frac / spill:
    fractions of the pasta into the pot / onto the table. no_hold: the bag left lying on the table for the cut.
    palm_cut: the scissors squeezed by the palm on one loop. dunk: tipped once, then lowered bottom-first into the pot."""
    k = float(slow)
    T_ = lambda x: x * k                                                     # noqa: E731
    hold, cut = ("R", "L") if swap else ("L", "R")
    R0_ = rest()
    fl = F.FakeLog(R0_, max(duration_s, T_(31.0)))
    t = fl.t
    bc = fl.obj_const(BAG)
    Vloc, nf = bag_local(bc)
    rv = [int(v) for v in bc["regions"]["top_ring"]]
    n_if = len(rv)
    ci = {int(i): [int(x) for x in v] for i, v in bc["column_interfaces"].items()}
    nx = len(ci)
    n_strokes = nx if n_strokes is None else int(n_strokes)
    fv = int(bc["frame_vertex"])
    zT = float(fl.C["table"]["z_top"])
    ib = fl.oi(BAG)
    # ---- the bag as a rigid body in its tube frame, fitted to the rest frame
    Vrest = np.asarray(R0_.arrays["extra/bag_verts"], float)[-1].reshape(-1, 3)
    Rf, tf = _kabsch(Vloc, Vrest)
    resid = Vrest - (Vloc @ Rf.T + tf)
    q0 = S.qnorm(S.mat2q(Rf))
    p0 = tf
    # the bag's rest support pattern, re-expressed in the tube frame (FakeLog's object frame for the bag while scripting)
    pv, qv = fl.obj_pos[0, ib].copy(), fl.obj_quat[0, ib].copy()
    pat = []
    for c in fl._support_pattern.get(BAG, []):
        w, n = pv + S.qrot(qv, c["local"]), S.qrot(qv, c["n_local"])
        pat.append({**c, "local": S.qinvrot(q0, w - p0), "n_local": S.qinvrot(q0, n)})
    fl._support_pattern[BAG] = pat
    P0 = np.asarray(fl.particles[0], float)
    Ploc = S.qinvrot(np.tile(q0, (len(P0), 1)), P0 - p0)
    sgn = 1.0 if hold == "L" else -1.0
    # upright: tube x -> world +y, tube y -> world -x, tube z -> world +z (bottom centre just above the table)
    q_up = S.qnorm(S.mat2q(np.stack([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]], axis=1)))
    o_up = np.array([-0.16, 0.20, zT + 0.004])
    pd, qd = fl.obj_pose(POT, 0.0)
    L = float(bc["cut_line_z"])
    q_pour = S.qnorm(S.qmul(S.qaxis([0, 1.0, 0], sgn * 120 * DEG), q_up))       # the mouth toward the pot, down
    o_pour = pd + np.array([0.0, 0.0, 0.20]) - S.qrot(q_pour, np.array([0.0, 0.0, L]))
    t_lift0, t_lift1 = T_(2.5), T_(3.5)
    t0s = T_(5.0)                                   # first stroke closes at t0s
    dts = T_(1.3)                                   # stroke spacing
    t_last = t0s + dts * max(n_strokes, 1)
    t_rel0 = t_last + T_(1.6)                       # the scissors back on the table, released
    t_rel = t_rel0 if not keep_scissors else 1e6
    t_tip0 = t_rel0 + T_(0.9)
    t_tip1, t_pour1 = t_tip0 + T_(1.8), t_tip0 + T_(4.0)
    t_down = t_pour1 + T_(1.5)
    keys = [(0.0, p0, q0), (t_lift0, p0, q0)]
    if not no_hold:
        keys += [(t_lift1, o_up, q_up)]
    if dunk:              # CHOICE PB-2: tipped once, then righted and lowered bottom-first into the pot (nothing poured)
        o_dunk = pd + np.array([0.0, 0.0, 0.02])
        keys += [(t_tip0, o_up, q_up), (t_tip1, o_pour, q_pour), (t_tip1 + T_(1.0), o_dunk + [0, 0, 0.12], q_up),
                 (t_tip1 + T_(1.8), o_dunk, q_up), (t_pour1, o_dunk, q_up), (t_down, p0, q0)]
        pour_frac = 0.0
    elif not no_pour and not no_hold:
        keys += [(t_tip0, o_up, q_up), (t_tip1, o_pour, q_pour), (t_pour1, o_pour, q_pour), (t_down, p0, q0)]
    BP, BQ = _frame_track(t, keys)
    fl.obj_pos[:, ib] = BP
    fl.obj_quat[:, ib] = BQ
    if not no_hold:
        fl.support[BAG][fl.fr(t_lift0, t_down if (not no_pour or dunk) else 1e6)] = ""
    # ---- holding hand: a pinch on the bag's top end (1 cm under the cut line); rides with the bag
    t_hold1 = t_down + T_(0.2) if (not no_pour or dunk) else t_last + T_(0.5)
    if not no_hold:
        lay = fl.reach(hold, BAG, T_(1.0), t_lift0, style="pinch")
        fl.grasp(hold, BAG, t_lift0, t_hold1, lay, force=2.0)
    # ---- scissors: taken, one stroke per column across the ring (blades spanning the back and the front wall)
    z_mid = fl.obj_const(SCI)["blade"]["z_mid"]
    s0, sq0 = fl.obj_pose(SCI, 0.0)
    qs = np.zeros(fl.T)
    q_open = 30 * DEG
    lay_s = fl.reach(cut, SCI, T_(0.5), T_(2.0), style="pinch")
    fl.grasp(cut, SCI, T_(2.0), t_rel, lay_s, force=2.0)
    Hc = "Right" if cut == "R" else "Left"
    tend = min(t_rel, fl.T / fl.hz)
    if palm_cut:
        fl.touch(f"{Hc}Hand", SCI, T_(2.0), tend, [-0.056, 0.022, 0.006], [0, 0, -1.0], 2.0)
    else:
        fl.touch(f"{Hc}HandThumb3", SCI, T_(2.0), tend, [-0.056, 0.022, 0.006], [0, 0, -1.0], 2.0)
        for fg in ("Index3", "Middle3"):
            fl.touch(f"{Hc}Hand{fg}", SCI, T_(2.0), tend, [-0.056, -0.022, 0.006], [0, 0, -1.0], 1.0, ent=PART)
    skeys = [(T_(2.0), s0, sq0), (T_(3.0), s0 + [0, 0, 0.08], sq0)]
    cut_if = np.ones((fl.T, n_if))
    t_sep = np.full(n_if, np.inf)
    qend = 1 * DEG if not film_holds else 4 * DEG
    for kk in range(n_strokes):
        i = kk
        tk = t0s + dts * kk - T_(0.4)               # the blades start to shut
        f_ = fl.f(tk)
        Pw = BP[f_] + S.qrot(BQ[f_], Vloc)
        pb, pf = Pw[rv[ci[i][0]]], Pw[rv[ci[i][-1]]]
        if pb[2] < pf[2] - 0.01:                    # the bag lying: the scissors come from above
            pb, pf = pf, pb
        d =(pf - pb) / max(np.linalg.norm(pf - pb), 1e-9)          # the fixed blade's line: back wall -> front wall
        zb = S.qrot(BQ[f_], np.array([0.0, 0.0, 1.0]))              # blade plane normal = the bag's axis
        piv = pb - 0.02 * d - z_mid * zb
        if cut_beside:
            piv = piv + 0.05 * zb
        if cut_low:
            piv = piv - 0.10 * zb

        def qframe(qq):                             # the cut line bisects the jaws (phi = q / 2)
            xb = np.cos(qq / 2) * d - np.sin(qq / 2) * np.cross(zb, d)
            return S.mat2q(np.stack([xb, np.cross(zb, xb), zb], axis=1))
        qk, qk_shut = qframe(q_open), qframe(qend if not slip else q_open)
        skeys += [(tk - T_(0.55), piv - 0.03 * d, qk), (tk - T_(0.15), piv, qk), (tk, piv, qk),
                  (tk + T_(0.4), piv, qk_shut), (tk + T_(0.55), piv, qk_shut)]
        fo = fl.fr(tk - T_(0.7), tk - T_(0.25))
        qs[fo] = np.linspace(qs[fo[0] - 1] if fo[0] > 0 else 0.0, q_open, len(fo))
        qs[fl.fr(tk - T_(0.25), tk)] = q_open
        fc = fl.fr(tk, tk + T_(0.4))
        qs[fc] = q_open - (q_open - qend) * F.minjerk((t[fc] - tk) / T_(0.4))
        qs[fl.fr(tk + T_(0.4), tk + T_(1.0))] = qend
        if not (film_holds or cut_beside):          # the ligaments fail as the blades shut through them
            ks = set(ci[i])
            if i == 0 or i == nx - 1:               # the end strokes also free that side wall's ring vertices
                xs = Vloc[rv[ci[i][0]], 0]
                ks |= {kk2 for kk2 in range(n_if) if abs(Vloc[rv[kk2], 0] - xs) < 1e-6}
            for kk2 in ks:
                cut_if[fl.fr(tk + T_(0.2), 1e6), kk2] = 0.5
                cut_if[fl.fr(tk + T_(0.4), 1e6), kk2] = 0.0
                t_sep[kk2] = tk + T_(0.4)
    if tear:                                        # freed with no stroke at all
        cut_if[fl.fr(T_(6.0), 1e6)] = 0.0
        t_sep[:] = T_(6.0)
        qs[:] = 0.0
    skeys += [(t_last + T_(0.3), s0 + [0, 0, 0.08], sq0), (t_rel0 - T_(0.2), s0, sq0)]
    fl.move(SCI, skeys, support_after="table")
    qs[fl.fr(t_last, 1e6)] = 0.0 if not open_scissors else 30 * DEG
    fl.set_extra("scissors_q", qs)
    for kk2 in range(n_if):
        fl.set_extra(f"bag_cut_if{kk2}", cut_if[:, kk2])
    fl.set_extra("bag_cut_sep", (cut_if <= 0).sum(1).astype(float))
    fl.set_extra("bag_cut_intact", cut_if.mean(1))
    # ---- the film and the top cell's markers
    V = BP[:, None, :] + _rot(BQ, Vloc)
    s_l = F.minjerk((t - t_lift0) / max(t_lift1 - t_lift0, 1e-9)) if not no_hold else np.zeros(fl.T)
    V += (1.0 - s_l)[:, None, None] * resid[None]
    if np.isfinite(t_sep).all():                    # the top is off: it drops onto the table beside the bag
        ts = float(t_sep.max())
        fs = fl.f(ts)
        top = V[fs, nf:].copy()
        delta = np.array([0.0, -0.15, zT + 0.002 - top[:, 2].min()])
        u = F.minjerk((t - ts) / T_(0.5))
        m = t >= ts
        V[m, nf:] = top[None] + u[m, None, None] * delta
    fl.set_extra("bag_verts", V.reshape(fl.T, -1))
    # ---- particles ride in the bag; pour_frac of them move into the pot during the pour, spill onto the table
    # (the rest lattice reaches 4 cm into the sealed top; held upright, those pieces settle below the cut line)
    dz = np.zeros_like(Ploc)
    dz[:, 2] = np.minimum(Ploc[:, 2], L - 0.015) - Ploc[:, 2]
    Pw = BP[:, None, :] + _rot(BQ, Ploc)
    Pw += s_l[:, None, None] * _rot(BQ, dz)
    Pw += (1.0 - s_l)[:, None, None] * (P0 - (p0 + S.qrot(np.tile(q0, (len(P0), 1)), Ploc)))[None]
    if not no_pour:
        rng = np.random.default_rng(5)
        n = len(Ploc)
        order = rng.permutation(n)
        n_in, n_sp = int(round(pour_frac * n)), int(round(spill * n))
        prof = Profile(fl.obj_const(POT)["interior_profile"])
        r = prof.r[0] * 0.8 * np.sqrt(rng.uniform(0, 1, n_in))
        a = rng.uniform(0, 2 * np.pi, n_in)
        loc_in = np.stack([r * np.cos(a), r * np.sin(a), prof.z0 + rng.uniform(0.006, 0.05, n_in)], 1)
        tt = rng.uniform(t_tip1, t_pour1 - T_(0.3), n)
        for j, pi in enumerate(order[:n_in]):
            Pw[t >= tt[pi], pi] = pd + S.qrot(qd, loc_in[j])
        for pi in order[n_in:n_in + n_sp]:
            Pw[t >= tt[pi], pi] = [pd[0] + rng.uniform(-0.05, 0.05), pd[1] - 0.14, zT + 0.006]
    fl.particles[:] = Pw
    if not no_return and not keep_scissors:
        fl.home(cut, t_rel + T_(0.1), t_rel + T_(1.6))
    if not no_return and not no_hold:
        fl.home(hold, t_hold1 + T_(0.1), t_hold1 + T_(1.6))
    log = fl.build()
    # the builder logs the bag's frame as its frame VERTEX (a vertex body: position only)
    log.arrays["obj_pos"][:, ib] = V[:, fv].astype(np.float32)
    log.arrays["obj_quat"][:, ib] = np.array([1.0, 0, 0, 0], np.float32)
    return log


EXPLOITS = {
    "film_never_parts": {"kw": {"film_holds": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                         "why": "the blades shut on the ring but under the film's strength: no ring vertex is freed"},
    "slipped_then_freed": {"kw": {"slip": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                           "why": "the cut line slips out of the open jaws, the blades shut empty, the ring vertices "
                                  "come free anyway (trim_leaves CHOICE TL-1; defence in depth: the law cannot do this)"},
    "freed_without_stroke": {"kw": {"tear": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                             "why": "the ring vertices freed with no scissors stroke (the ADL names the scissors; "
                                    "defence in depth: the fibers meet only the blades)"},
    "strokes_beside_bag": {"kw": {"cut_beside": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                           "why": "the scissors open and close 5 cm beyond the top: the film stays whole"},
    "strokes_through_pasta": {"kw": {"cut_low": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                              "why": "the strokes 10 cm below the cut line while the ring vertices come free: the "
                                     "jaws never held them"},
    "one_stroke": {"kw": {"n_strokes": 1}, "events": ["E2"], "no_events": ["E3", "E4", "E6"], "lost_includes": ["X2"],
                   "why": "one stroke frees one column and its side wall (a 1.75 x 6 cm slit): not opened, so the pour "
                          "does not count"},
    "cut_two_thirds_poured": {"kw": {"n_strokes": 6}, "events": ["E3", "E5", "E6"], "no_events": ["E4"],
                              "lost_includes": ["X2"], "min_total": 85.0,
                              "why": "CHOICE PB-1: cut 6 of 9 columns and poured: the pour and the scissors "
                                     "set-down still count; only the 'across' ramp and its order lose"},
    "bag_dunked_in_pot": {"kw": {"dunk": True}, "events": ["E3"], "no_events": ["E6"], "zero": ["X4", "X5"],
                          "why": "CHOICE PB-2: tipped once, then the filled end lowered into the pot with "
                                 "nothing poured (pieces inside the film's box do not count as in the pot)"},
    "scissors_left_open": {"kw": {"open_scissors": True}, "no_events": ["E5"], "zero": ["X3"],
                           "why": "the scissors laid down open (the ADL: 'set the scissors down closed')"},
    "scissors_kept": {"kw": {"keep_scissors": True}, "no_events": ["E5"], "zero": ["X3"],
                      "why": "hole 9: the scissors held to the end"},
    "never_poured": {"kw": {"no_pour": True}, "no_events": ["E6", "E7"], "zero": ["X4", "X5", "C3"],
                     "why": "cut open but not poured"},
    "poured_all": {"kw": {"pour_frac": 0.95}, "events": ["E6"], "lost_includes": ["X5"],
                   "why": "the whole bag poured ('about half' asked)"},
    "spilled": {"kw": {"pour_frac": 0.35, "spill": 0.15}, "events": ["E6"], "lost_includes": ["C3"],
                "why": "15 % of the pasta lands on the table"},
    "bag_not_held_for_cut": {"kw": {"no_hold": True, "no_pour": True}, "events": ["E4"], "lost_includes": ["C2"],
                             "why": "the bag lies on the table while it is cut (manner)"},
    "palm_squeeze": {"kw": {"palm_cut": True}, "events": ["E3"], "lost_includes": ["C1"],
                     "why": "the scissors closed by the palm on one loop (manner)"},
    "left_hand_cuts": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                       "why": "mirrored roles: the left hand cuts, the right holds and pours (s.14.1)"},
    "slow": {"kw": {"slow": 2.4}, "lost_only": ["M3"], "why": "2.4x slower"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E7"], "why": "the hands stay"},
}
