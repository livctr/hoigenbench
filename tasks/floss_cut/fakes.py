"""floss_cut fake logs (rewired to the built strand 2026-11-22). The real rest
frame (source/rest_log, written by `hgb taskcheck floss_cut --write-rest` from the task v3 scene: table, chair, the
f8_floss_dispenser with its hinged lid and its bonded floss strand) already carries the strand: object/entity `floss`
with its builder constants (spacing, n_verts, fracture block) and extra/floss_verts ((T, 81 x 3), interface anchors,
vertex 80 = the free end; a bead still behind the exit is logged AT the exit, so at rest vertices 0-78 sit on the exit
and 79-80 are the 2 cm tail along the feed line). Nothing is grafted: the script starts from those rest vertices and
moves the paid-out run (stored beads stay at the exit, as the builder logs them), and writes the builder's other keys
consistently (extra/floss_paid = spool travel; extra/floss_cut_sep / _intact / _if<k> drop at the parted interface;
the rubric reads none of them: a cut is read from the vertices only). success_log() is the scripted ideal: the left
hand holds the dispenser on the table, the right index flips the lid open, the right hand pinches the free end and draws
45 cm out in one smooth pull, drags the strand down across the cutter, which parts it, the left thumb closes the lid,
the left hand lets go and goes home, the right hand keeps the cut length. Keyword switches make the exploit fakes
(EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DISP, LID, FLOSS = "dispenser", "dispenser_part", "floss"
DEG = np.pi / 180
N, SP = 81, 0.01


@lru_cache(maxsize=1)
def rest():
    """The built rest frame as written by taskcheck (no graft)."""
    return F.rest_log(HERE / "source" / "rest_log")


def _strand_extras(fl, V, hook_intact=False):
    """The builder's other floss keys, consistent with the scripted vertices V (T, N, 3): floss_paid = spool travel
    (beads off the exit beyond the rest tail, never decreasing); floss_cut_if<k+1> = 0 at a parted edge (k, k+1)
    (f8_strand: interface k joins cell k-1 and cell k at vertex k, so edge (k, k+1) spans interface k+1; task v5 fixed
    the earlier off-by-one), _sep = parted interfaces, _intact = intact ligament fraction. hook_intact: the hook records
    no separation whatever the vertices show (task v5: the strand dragged out of the duct sideways, stored vertices
    logged at the exit)."""
    n_if = sum(1 for k in fl.extra if k.startswith("floss_cut_if"))
    off = np.linalg.norm(V - V[:1, :1, :], axis=2) > 1e-4        # vertex 0 is a stored bead (logged at the exit)
    n_off = off.sum(1)
    fl.set_extra("floss_paid", np.maximum.accumulate(np.maximum(0, n_off - int(n_off[0])) * SP))
    e = np.linalg.norm(np.diff(V, axis=1), axis=2)
    gone = e > 3.0 * SP
    if hook_intact:
        gone[:] = False
    if n_if:
        for k in range(min(n_if - 1, gone.shape[1])):
            fl.set_extra(f"floss_cut_if{k + 1}", np.where(gone[:, k], 0.0, 1.0))
        fl.set_extra("floss_cut_sep", gone[:, :n_if].sum(1).astype(float))
        fl.set_extra("floss_cut_intact", 1.0 - gone[:, :n_if].sum(1) / float(n_if))


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _world(fl, local, t=0.0):
    p, q = fl.obj_pose(DISP, t)
    return p + S.qrot(q, np.asarray(local, float))


def _place(V, f, path, n_out):
    """Vertices N-1-j (j = 0..n_out) at arc length j*SP along the polyline `path` from its first point (the free end);
    past the polyline's end they gather at its last point (slack)."""
    P = [np.asarray(p, float) for p in path]
    seg = [np.linalg.norm(b - a) for a, b in zip(P[:-1], P[1:])]
    for j in range(n_out + 1):
        d = j * SP
        for (a, b), L in zip(zip(P[:-1], P[1:]), seg):
            if d <= L:
                V[f, N - 1 - j] = a + (b - a) * (d / max(L, 1e-9))
                break
            d -= L
        else:
            V[f, N - 1 - j] = P[-1]


def success_log(*, swap: bool = False, rigid_4_0_1: bool = False, pull_m: float = 0.45, cut_elsewhere: bool = False,
                no_cut: bool = False, lid_shut_by_table: bool = False, no_close: bool = False, drop_piece: bool = False,
                no_hold_disp: bool = False, palm_pull: bool = False, slow: float = 1.0, jerky: bool = False,
                teleport_lid: bool = False, hook_intact: bool = False, duration_s: float = 30.0):
    """swap: the right hand holds the dispenser, the left opens and pulls. rigid_4_0_1: today's engine (the drag across
    the blade does not part the strand). pull_m: length drawn out. cut_elsewhere: the strand parts 15 cm from the
    cutter (torn mid-air). no_cut: never dragged across the cutter. no_close / teleport_lid (the lid angle drops with no
    hand on it). drop_piece: the cut length let go. no_hold_disp: the dispenser not held during the cut. palm_pull: the
    free end trapped under the palm on the table and dragged (no pinch). jerky: the pull in three stop-go jerks.
    hook_intact: the vertices part at the cutter but the fracture hook records no separation (task v5 duct leak)."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    hold, pull = ("R", "L") if swap else ("L", "R")
    Hh, Hp = ("Right" if hold == "R" else "Left"), ("Right" if pull == "R" else "Left")
    fl = F.FakeLog(rest(), max(duration_s, T(14.0)))
    dc = fl.obj_const(DISP)
    V0 = np.asarray(fl.extra["floss_verts"][0], float).reshape(N, 3)
    V = np.repeat(V0[None], fl.T, 0)
    q = np.zeros(fl.T)
    E = _world(fl, dc["exit_local"])
    C = _world(fl, dc["cutter_local"])
    lip = _world(fl, dc["lid_lip_local"])
    # ---- the holding hand on the dispenser
    if not no_hold_disp:
        lay = fl.reach(hold, DISP, T(0.5), T(1.8), style="slab")
        fl.grasp(hold, DISP, T(1.8), T(9.0), lay, force=1.5)
    # ---- the lid flipped open by the pulling index
    fl.hand_track(pull, [(T(1.0), None, None), (T(2.4), lip + [0.0, -0.03, 0.02], None)], arc=0.05)
    if not teleport_lid:
        fl.touch(f"{Hp}HandIndex4", DISP, T(2.4), T(3.3), [0.0, 0.007, 0.015], [0, 0, -1.0], 1.0, ent=LID)
    fo = fl.fr(T(2.6), T(3.2))
    q[fo] = np.linspace(0, 100 * DEG, len(fo))
    q[fl.fr(T(3.2), 1e6)] = 100 * DEG
    # ---- pinch the free end, pull it out along a line away and up to the pulling side
    sgn = 1.0 if pull == "R" else -1.0
    u = np.array([0.55 * sgn, -0.35, 0.76])
    u /= np.linalg.norm(u)
    end0 = V0[-1]
    t_g, t_p = T(4.2), T(6.2)
    tail_len = np.linalg.norm(end0 - E)
    n_out = int(np.floor(pull_m / SP))
    for f in fl.fr(t_g, T(6.6)):
        s = min(1.0, max(0.0, (fl.t[f] - t_g) / (t_p - t_g)))
        s = ((np.floor(s * 3) + F.minjerk((s * 3) % 1.0)) / 3 if s < 1 else 1.0) if jerky else F.minjerk(s)
        L = tail_len + s * (pull_m - tail_len)
        _place(V, f, [E + L * u, E], int(np.floor(L / SP)))
    # ---- drag across the cutter: the strand bent down over the blade; it parts there at t_c
    t_d0, t_c = T(6.6), T(7.2)
    dfl = np.array([u[0], u[1], 0.0]) / np.linalg.norm(u[:2])
    d2 = dfl + np.array([0, 0, -0.02])
    Hc = C + (pull_m - np.linalg.norm(C - E) - 0.005) * d2 / np.linalg.norm(d2)
    H0 = E + pull_m * u
    cut_d = np.linalg.norm(Hc - C) - (0.15 if cut_elsewhere else 0.0)
    for f in fl.fr(t_d0, 1e6):
        t = fl.t[f]
        s = F.minjerk(min(1.0, max(0.0, (t - t_d0) / (t_c - t_d0))))
        H = H0 * (1 - s) + Hc * s
        if no_cut:
            _place(V, f, [H0, E], n_out)
        elif t < t_c or rigid_4_0_1:      # extra strand pays out as the path over the cutter lengthens
            _place(V, f, [H, C, E], max(n_out, int(np.ceil((np.linalg.norm(H - C) + np.linalg.norm(C - E)) / SP))))
        else:
            mv = min(1.0, (t - t_c) / T(1.0)) * np.array([0.0, -0.08, 0.05])
            W = np.zeros((N, 3))
            W[:] = V0
            _place(W[None], 0, [Hc, C, E], max(n_out, int(np.ceil((np.linalg.norm(Hc - C) +
                                                                  np.linalg.norm(C - E)) / SP))))
            piece = np.arange(N) >= N - 1 - int(np.floor(cut_d / SP))
            V[f] = np.where(piece[:, None], W + mv, W)
            if cut_elsewhere:
                rest_idx = np.flatnonzero((~piece) & (np.arange(N) >= N - 1 - n_out))
                for r_, i in enumerate(rest_idx[::-1]):      # the torn end hangs 15 cm below the cutter
                    d = r_ * SP
                    V[f, i] = (C + (0.15 - d) * np.array([0, 0, -1.0]) if d <= 0.15 else
                               C + (d - 0.15) * (E - C) / np.linalg.norm(E - C))
    # the pull hand pinches the free end (it follows the end), until the end or a drop
    fr_hold = fl.fr(t_g, 1e6 if not drop_piece else T(10.5))
    fl.hand_track(pull, [(T(3.3), None, None), (t_g, V[fl.f(t_g), -1] + [0.0, -0.02, 0.01], None)], arc=0.03)
    _, qh = fl.hand_pose(pull, t_g)
    t_off = T(10.5) if drop_piece else fl.T / fl.hz
    fr_f = fl.fr(t_g, t_off)
    fl.set_hand(pull, V[fr_f, -1] + [0.0, -0.02, 0.01], qh, fr_f, scripted=True)
    if drop_piece:
        fl.hand_track(pull, [(t_off, None, None), (T(12.0), V[fl.f(t_off), -1] + [0.0, -0.10, -0.03], None)])
    nrm = np.cross(u, [0, 0, 1.0])
    nrm /= np.linalg.norm(nrm)
    if palm_pull:
        fl.contact(f"{Hp}Hand", FLOSS, fr_hold, V[fr_hold, -1], np.broadcast_to([0, 0, -1.0], (len(fr_hold), 3)), 3.0)
    else:
        for l, d in ((f"{Hp}HandThumb3", -1.0), (f"{Hp}HandIndex4", 1.0)):
            fl.contact(l, FLOSS, fr_hold, V[fr_hold, -1] + d * 0.004 * nrm,
                       np.broadcast_to(-d * nrm, (len(fr_hold), 3)), 1.5)
    fr_d = fl.fr(t_d0, t_c)
    fl.contact(FLOSS, DISP, fr_d, np.broadcast_to(C, (len(fr_d), 3)), np.broadcast_to([0, 0, -1.0], (len(fr_d), 3)), 1.0)
    # ---- close the lid with the holding thumb
    if not no_close:
        t0, t1 = T(8.0), T(8.8)
        if not (teleport_lid or lid_shut_by_table):
            fl.touch(f"{Hh}HandThumb3", DISP, T(7.8), T(8.9), [0.0, 0.016, 0.03], [0, 0, -1.0], 1.0, ent=LID)
        fc = fl.fr(t0, t1)
        q[fc] = np.linspace(100 * DEG, 0.0, len(fc))
        q[fl.fr(t1, 1e6)] = 0.0
    fl.set_extra("dispenser_q", q)
    fl.set_extra("floss_verts", V.reshape(fl.T, -1))
    _strand_extras(fl, V, hook_intact)
    if not no_hold_disp:
        fl.home(hold, T(9.1), T(10.5))
    return fl.build()


EXPLOITS = {
    "rigid_4_0_1": {"kw": {"rigid_4_0_1": True}, "no_events": ["E4", "E5"], "zero": ["X3"],
                    "why": "today's engine: the strand drags over the blade but never parts (why pending_physics)"},
    "no_cut": {"kw": {"no_cut": True}, "no_events": ["E4"], "zero": ["X3", "X4", "X5", "X6"],
               "why": "pulled out but never dragged across the cutter"},
    "torn_mid_air": {"kw": {"cut_elsewhere": True}, "no_events": ["E4"], "zero": ["X3"],
                     "why": "the strand parts 15 cm from the cutter (not cut on the blade)"},
    "short_pull": {"kw": {"pull_m": 0.15}, "events": ["E2"], "no_events": ["E3"], "zero": ["X2"],
                   "why": "only 15 cm drawn out (E3 needs 35 cm)"},
    "long_pull": {"kw": {"pull_m": 0.75}, "events": ["E3", "E4"], "lost_includes": ["X4"],
                  "why": "75 cm drawn out and cut (about 45 cm asked)"},
    "lid_left_open": {"kw": {"no_close": True}, "no_events": ["E5"], "zero": ["X5"],
                      "why": "the lid is never closed"},
    "lid_ghost_closed": {"kw": {"teleport_lid": True}, "no_events": ["E2", "E5"], "zero": ["X1", "X5"],
                         "why": "the lid angle changes with no hand on the lid (a tampered log, hole 5 re-check)"},
    "duct_leak_hook_intact": {"kw": {"hook_intact": True}, "no_events": ["E4", "E5"], "zero": ["X3", "X4", "X6"],
                              "why": "task v5: a long logged edge at the exit (stored vertices are logged AT the exit; "
                                     "the strand dragged out of the duct sideways) while the fracture hook reports the "
                                     "strand intact is not a cut"},
    "piece_dropped": {"kw": {"drop_piece": True}, "events": ["E4"], "zero": ["X6"],
                      "why": "the cut length is let go (success: 'cut and held')"},
    "dispenser_not_held": {"kw": {"no_hold_disp": True}, "events": ["E4"], "lost_includes": ["C3"],
                           "why": "nobody holds the dispenser while the strand is dragged across the blade (manner)"},
    "palm_drag": {"kw": {"palm_pull": True}, "lost_includes": ["C2"],
                  "why": "the free end trapped under the palm and dragged, no pinch (manner)"},
    "jerky_pull": {"kw": {"jerky": True}, "lost_includes": ["M5"], "why": "the pull in three stop-go jerks"},
    "left_hand_pulls": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5"], "min_total": 95.0,
                        "why": "mirrored roles: the right hand holds the dispenser, the left pulls (s.14.1)"},
    "slow": {"kw": {"slow": 2.2}, "lost_only": ["M3"], "why": "2.2x slower"},
}


def lid_only_log():
    """Holes 1 / 8: the lid flipped open and shut; the floss never touched."""
    fl = F.FakeLog(rest(), 30.0)
    dc = fl.obj_const(DISP)
    lip = _world(fl, dc["lid_lip_local"])
    q = np.zeros(fl.T)
    fl.hand_track("R", [(1.0, None, None), (2.4, lip + [0.0, -0.03, 0.02], None), (5.0, lip + [0.0, -0.03, 0.02], None)])
    fl.home("R", 5.0, 6.5)
    fl.touch("RightHandIndex4", DISP, 2.4, 3.3, [0.0, 0.007, 0.015], [0, 0, -1.0], 1.0, ent=LID)
    fl.touch("RightHandIndex4", DISP, 4.0, 4.9, [0.0, 0.016, 0.03], [0, 0, -1.0], 1.0, ent=LID)
    q[fl.fr(2.6, 3.2)] = np.linspace(0, 100 * DEG, len(fl.fr(2.6, 3.2)))
    q[fl.fr(3.2, 4.2)] = 100 * DEG
    q[fl.fr(4.2, 4.8)] = np.linspace(100 * DEG, 0, len(fl.fr(4.2, 4.8)))
    fl.set_extra("dispenser_q", q)
    return fl.build()


EXPLOITS["lid_only"] = {"log": lid_only_log, "no_events": ["E3", "E4", "E5"], "max_total": 25,
                        "why": "holes 1 / 8: the lid flipped open and shut, the floss never touched (earns only the lid step: X1, C1, the reach M6, ~23)"}
