"""plastic_wrap fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck plastic_wrap` from the buildable scene: table, chair, the drawer unit with the wrap box inside, the bowl)
is grafted with the PLANNED cling film (extra/film_verts 11 x 21 x 3, entity `film`, constants rows / cols / spacing and
the serrated edge in the box frame). success_log() is the scripted ideal under the planned physics: the right hand opens
the drawer and lifts the box out onto the table, the left hand holds the box while the right pulls 45 cm of film
toward the bowl and tears it down across the serrated edge, both hands lay the sheet over the bowl, the right hand
presses it around the rim (it clings), the box goes back into the drawer and the drawer is pushed shut; hands home."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DR, BOX, BOWL, FILM = "drawer", "wrapbox", "bowl", "film"
NX, NY, SPC = 11, 21, 0.03
EDGE_LOCAL = ([-0.15, -0.025, 0.050], [0.15, -0.025, 0.050])       # serrated edge (box frame: front top edge)
ROLL_LOCAL_Z = 0.025
SOMA_TIP = {"R": "RightHandIndex4", "L": "LeftHandIndex4"}


def vid(i, j):
    return i * NY + j


def film_rest_local() -> np.ndarray:
    """Box frame: rows 0-19 wound on the roll (coincident on the axle line), row 20 (the free end) at the edge."""
    xs = np.linspace(-0.15, 0.15, NX)
    V = np.zeros((NX * NY, 3))
    for i in range(NX):
        for j in range(NY):
            V[vid(i, j)] = [xs[i], 0.0, ROLL_LOCAL_Z] if j < NY - 1 else [xs[i], EDGE_LOCAL[0][1], EDGE_LOCAL[0][2]]
    return V


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    i = base.meta["object_names"].index(BOX)
    p = np.asarray(base.arrays["obj_pos"], float).reshape(base.T, -1, 3)[-1, i]
    q = np.asarray(base.arrays["obj_quat"], float).reshape(base.T, -1, 4)[-1, i]
    V = p + S.qrot(np.tile(q, (NX * NY, 1)), film_rest_local())
    const = {"kind": "film", "entity": FILM, "cols": NX, "rows": NY, "spacing": SPC, "box": BOX,
             "edge_local": [list(EDGE_LOCAL[0]), list(EDGE_LOCAL[1])], "free_row": NY - 1,
             "aabb": [[-0.005, -0.005, -0.005], [0.005, 0.005, 0.005]]}
    return F.graft(base, objects={FILM: {"pos": V[vid(NX // 2, NY - 1)].tolist(), "const": const}},
                   extra={"film_verts": V.reshape(-1)})


def null_log(duration_s: float = 90.0):
    return F.null_log(rest(), duration_s)


def _drape(center, rim_r, rim_z, zT, uv):
    """Sheet points (piece-local u, v in m, centred) laid over a bowl: taut over the opening, down the outside wall."""
    out = []
    for u, v in uv:
        d = np.hypot(u, v)
        if d <= rim_r:
            out.append([center[0] + u, center[1] + v, rim_z + 0.002])
        else:
            k = (rim_r + 0.003) / d
            out.append([center[0] + u * k, center[1] + v * k, max(rim_z - (d - rim_r), zT + 0.002)])
    return np.array(out)


def success_log(*, swap: bool = False, rigid_4_0_1: bool = False, pull_m: float = 0.45, cut_free: bool = False,
                half_cover: bool = False, no_press: bool = False, keep_holding: bool = False, box_left_out: bool = False,
                drawer_open: bool = False, one_hand_lay: bool = False, no_steady_box: bool = False,
                bowl_shoved: bool = False, forearm_close: bool = False, bowl_drawn: bool = False, slow: float = 1.0,
                duration_s: float = 90.0):
    """swap: the left hand does the right's part. rigid_4_0_1: today's engine (the sheet never parts on the edge and
    never clings). pull_m: film drawn out. cut_free: the sheet parts 15 cm from the edge (torn mid-air). half_cover:
    the sheet covers half the bowl. no_press: laid on but never pressed (no cling contact on the rim). keep_holding:
    the hands stay on the sheet. box_left_out: the box left on the table. drawer_open: never closed. one_hand_lay: one
    hand lays the sheet. no_steady_box: the box not held during the tear. bowl_shoved: the bowl pushed 6 cm."""
    k = float(slow)
    T = lambda x: x * k                                                      # noqa: E731
    A, B_ = ("L", "R") if swap else ("R", "L")          # A: the active hand, B_: the steadying hand
    HA = "Right" if A == "R" else "Left"
    fl = F.FakeLog(rest(), max(duration_s, T(26.0)))
    t = fl.t
    zT = float(fl.C["table"]["z_top"])
    dc = fl.obj_const(DR)
    ax = np.asarray(dc["joint"]["axis_world"], float)
    # ---- 1. open the drawer (q 0 -> 0.25 m) with the handle
    q = np.zeros(fl.T)
    fo = fl.fr(T(2.0), T(3.5))
    q[fo] = 0.25 * F.minjerk((t[fo] - T(2.0)) / T(1.5))
    q[fl.fr(T(3.5), 1e6)] = 0.25
    closes = not (keep_holding or box_left_out or drawer_open)
    if closes:
        fc = fl.fr(T(20.2), T(21.6))
        q[fc] = 0.25 * (1 - F.minjerk((t[fc] - T(20.2)) / T(1.4)))
        q[fl.fr(T(21.6), 1e6)] = 0.0
    _drawer(fl, q)                 # the handle frame moves with q before any reach to it
    lay_h = fl.reach(A, DR, T(0.5), T(2.0), style="handle")
    fl.grasp(A, DR, T(2.0), T(3.6), lay_h, force=8.0)
    # ---- 2. the box rides out with the drawer, then is lifted out and set on the table in front
    b0, bq0 = fl.obj_pose(BOX, 0.0)
    BPOS = np.repeat(b0[None], fl.T, 0)
    BPOS += q[:, None] * ax[None]
    fl.obj_pos[:, fl.oi(BOX)] = BPOS
    spot = np.array([-0.08, 0.10, zT])               # clear of the open drawer (x >= 0.09) and of the bowl
    lay_b = fl.reach(A, BOX, T(4.0), T(5.0))
    fl.grasp(A, BOX, T(5.0), T(7.2), lay_b, force=8.0)
    bo = BPOS[fl.f(T(5.0))]
    fl.move(BOX, [(T(5.0), bo, bq0), (T(5.6), bo + [0, 0, 0.12], bq0), (T(6.6), spot + [0, 0, 0.06], bq0),
                  (T(7.0), spot, bq0)], support_after="table")
    if not no_steady_box:
        lay_s = fl.reach(B_, BOX, T(6.0), T(7.5), style="slab")
        fl.grasp(B_, BOX, T(7.5), T(12.1), lay_s, force=4.0)
    # ---- 3. pull the free end toward the bowl, 4. tear it down across the edge
    bp, bq = fl.obj_pose(BOX, T(7.5))
    E0, E1 = (bp + S.qrot(bq, np.asarray(e)) for e in EDGE_LOCAL)
    xs = np.linspace(0, 1, NX)
    edge = E0[None] + xs[:, None] * (E1 - E0)[None]                  # (NX, 3)
    roll = bp + S.qrot(bq, np.array([0.0, 0.0, ROLL_LOCAL_Z]))
    pd, _ = fl.obj_pose(BOWL, 0.0)
    if bowl_drawn:                               # drawn 8 cm closer BY HAND before the wrap (allowed)
        fl.touch("LeftHandIndex4" if A == "R" else "RightHandIndex4", BOWL, T(8.0), T(9.0), [0.0, 0.07, 0.04],
                 [0, -1.0, 0], 3.0)
        fl.move(BOWL, [(T(8.1), pd, None), (T(8.9), pd + [0, -0.08, 0], None)], slide=True)
        pd = pd + [0, -0.08, 0]
    if bowl_shoved:                              # pushed 3 cm while the film is pulled (before the lay)
        fl.move(BOWL, [(T(9.0), pd, None), (T(9.6), pd + [0.03, 0, 0], None)], slide=True)
        pd = pd + [0.03, 0, 0]
    rim_r = 0.0795
    rim_z = pd[2] + 0.053
    pull_dir = np.array([0.0, -1.0, 0.25]) / np.linalg.norm([0.0, -1.0, 0.25])
    V = np.asarray(fl.extra["film_verts"], float).reshape(fl.T, NX * NY, 3).copy()
    Vloc0 = film_rest_local()
    for f in range(fl.T):                                             # the unpulled film rides with the box
        V[f] = fl.obj_pos[f, fl.oi(BOX)] + S.qrot(np.tile(fl.obj_quat[f, fl.oi(BOX)], (NX * NY, 1)), Vloc0)
    t_g, t_p, t_t = T(8.5), T(10.5), T(11.5)
    n_pull = int(np.floor(pull_m / SPC))
    for f in fl.fr(t_g, 1e6):
        s = F.minjerk(min(1.0, (t[f] - t_g) / (t_p - t_g)))
        L = s * pull_m
        for j in range(NY - 1, -1, -1):
            d = (NY - 1 - j) * SPC                                     # rest distance of row j behind the free end
            if d <= L:
                V[f, [vid(i, j) for i in range(NX)]] = edge + (L - d) * pull_dir
    if rigid_4_0_1:
        fl.set_extra("film_verts", V.reshape(fl.T, -1))
        return fl.build()
    # the piece = rows beyond the edge at the tear; it parts from the row at the edge (or 15 cm out: cut_free)
    j_cut = NY - 1 - n_pull + (5 if cut_free else 0)
    piece = [vid(i, j) for i in range(NX) for j in range(j_cut + 1, NY)]
    # piece-local (u, v) of each piece vertex: u across (x), v along the pull from the piece centre
    rows = np.arange(j_cut + 1, NY)
    vv = (rows - rows.mean()) * SPC
    uu = (np.arange(NX) - (NX - 1) / 2) * SPC
    UV = np.array([[uu[i], vv[j - j_cut - 1]] for i in range(NX) for j in range(j_cut + 1, NY)])
    if half_cover:
        UV = UV + [0.0, 0.20]
    Vd = _drape(pd, rim_r, rim_z, zT, UV)
    for f in fl.fr(t_t, 1e6):
        s1 = F.minjerk(min(1.0, (t[f] - t_t) / T(0.5)))
        s2 = F.minjerk(min(1.0, max(0.0, (t[f] - T(12.0)) / T(2.0))))
        base = V[f, piece]
        lifted = base + s1 * np.array([0.0, -0.08, -0.08])
        V[f, piece] = (1 - s2) * lifted + s2 * Vd
    # the pulling hand pinches the free end's middle, then the corners for the lay-over
    mid_end = vid(NX // 2, NY - 1)
    fl.hand_track(A, [(T(7.5), None, None), (t_g, V[fl.f(t_g), mid_end] + [0, -0.02, 0.01], None)], arc=0.04)
    fr_p = fl.fr(t_g, T(12.0))
    _, qa = fl.hand_pose(A, t_g)
    fl.set_hand(A, V[fr_p, mid_end] + [0, -0.02, 0.01], qa, fr_p, scripted=True)
    fl.contact(f"{HA}HandThumb3", FILM, fr_p, V[fr_p, mid_end] + [0, 0, -0.003], np.broadcast_to([0, 0, 1.0], (len(fr_p), 3)), 1.2)
    fl.contact(f"{HA}HandIndex4", FILM, fr_p, V[fr_p, mid_end] + [0, 0, 0.003], np.broadcast_to([0, 0, -1.0], (len(fr_p), 3)), 1.2)
    ca, cb = vid(0, NY - 1), vid(NX - 1, NY - 1)
    corner_A, corner_B = (cb, ca) if A == "R" else (ca, cb)
    t_lay0, t_lay1 = T(12.0), T(14.0) if not keep_holding else 1e6
    t_c = T(12.4)                                  # the hands move to the sheet's corners, then lay it over
    fl.hand_track(A, [(fl.t[fr_p[-1]], None, None), (t_c, V[fl.f(t_c), corner_A] + [0, -0.02, 0.01], None)])
    fr_l = fl.fr(t_c, min(t_lay1, fl.T / fl.hz))
    fl.set_hand(A, V[fr_l, corner_A] + [0, -0.02, 0.01], qa, fr_l, scripted=True)
    fl.contact(f"{HA}HandIndex4", FILM, fr_l, V[fr_l, corner_A], np.broadcast_to([0, 0, -1.0], (len(fr_l), 3)), 1.0)
    fl.contact(f"{HA}HandThumb3", FILM, fr_l, V[fr_l, corner_A] + [0, 0, -0.004], np.broadcast_to([0, 0, 1.0], (len(fr_l), 3)), 1.0)
    if not one_hand_lay:
        HB = "Right" if B_ == "R" else "Left"
        t_cb = T(12.9)
        fl.hand_track(B_, [(T(12.1), None, None), (t_cb, V[fl.f(t_cb), corner_B] + [0, -0.02, 0.01], None)])
        _, qb = fl.hand_pose(B_, t_cb)
        fr_b = fl.fr(t_cb, min(t_lay1, fl.T / fl.hz))
        fl.set_hand(B_, V[fr_b, corner_B] + [0, -0.02, 0.01], qb, fr_b, scripted=True)
        fl.contact(f"{HB}HandIndex4", FILM, fr_b, V[fr_b, corner_B], np.broadcast_to([0, 0, -1.0], (len(fr_b), 3)), 1.0)
        fl.contact(f"{HB}HandThumb3", FILM, fr_b, V[fr_b, corner_B] + [0, 0, -0.004], np.broadcast_to([0, 0, 1.0], (len(fr_b), 3)), 1.0)
    # ---- 5. press the sheet around the rim (cling contacts film-bowl appear where it is pressed)
    ang = (np.arange(24) + 0.5) * 2 * np.pi / 24
    rimpts = pd[None] + np.stack([rim_r * np.cos(ang), rim_r * np.sin(ang), np.full(24, 0.053)], 1)
    t_pr0, t_pr1 = T(14.2), T(16.6)
    if not no_press and not keep_holding:
        keys = [(fl.t[fr_l[-1]], None, None)]
        ip = fl.li(SOMA_TIP[A])
        for a_i, tt in zip(range(0, 24, 3), np.linspace(t_pr0, t_pr1, 8)):
            off = fl.link_pos[fr_l[-1], ip] - fl.hand_pose(A, fl.t[fr_l[-1]])[0]
            keys.append((tt, rimpts[a_i] + [0, 0, 0.004] - off, None))
        fl.hand_track(A, keys)
        for a_i in range(24):
            tt = t_pr0 + (t_pr1 - t_pr0) * a_i / 24
            fr = fl.fr(tt, tt + T(0.3))
            fl.contact(f"{HA}HandIndex4", FILM, fr, np.broadcast_to(rimpts[a_i] + [0, 0, 0.003], (len(fr), 3)),
                       np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 2.0)
            frc = fl.fr(tt + T(0.1), 1e6)                              # it clings from then on
            fl.contact(FILM, BOWL, frc, np.broadcast_to(rimpts[a_i], (len(frc), 3)),
                       np.broadcast_to([0, 0, -1.0], (len(frc), 3)), 0.05)
    # ---- 6. the box back into the drawer, the drawer pushed shut
    if not keep_holding:
        t_b0 = T(17.0)
        if not box_left_out:
            lay_b2 = fl.reach(A, BOX, T(16.7), T(17.6))
            fl.grasp(A, BOX, T(17.6), T(19.2), lay_b2, force=8.0)
            dest = b0 + 0.25 * ax
            fl.move(BOX, [(T(17.6), spot, bq0), (T(18.2), spot + [0, 0, 0.10], bq0), (T(18.8), dest + [0, 0, 0.10], bq0),
                          (T(19.1), dest, bq0)], support_after=None)
            if not drawer_open:
                fbx = fl.fr(T(20.2), 1e6)
                fl.obj_pos[fbx, fl.oi(BOX)] = b0[None] + q[fbx, None] * ax[None]
                if forearm_close:            # pushed shut with the forearm
                    fa = "RightForeArm" if A == "R" else "LeftForeArm"
                    fl.touch(fa, DR, T(20.2), T(21.7), [0.0, -0.02, 0.0], [0, 1.0, 0], 8.0)
                else:
                    lay_h2 = fl.reach(A, DR, T(19.4), T(20.2), style="handle")
                    fl.grasp(A, DR, T(20.2), T(21.7), lay_h2, force=6.0)
        fl.home(A, T(21.9), T(23.4))
        if not one_hand_lay:
            fl.home(B_, fl.t[fr_l[-1]], t_lay1 + T(1.6))
    fl.set_extra("film_verts", V.reshape(fl.T, -1))
    return fl.build()


def _drawer(fl, q):
    """extra/drawer_q and the logged handle frame from the q profile (fl.actuate with a key every frame)."""
    fl.actuate(DR, [(float(fl.t[f]), float(q[f])) for f in range(0, fl.T, 3)] + [(float(fl.t[-1]), float(q[-1]))])


EXPLOITS = {
    "rigid_4_0_1": {"kw": {"rigid_4_0_1": True}, "no_events": ["E5", "E6"], "zero": ["X4", "X5"],
                    "why": "today's engine: the film is pulled out but never parts on the edge or clings (why pending)"},
    "torn_mid_air": {"kw": {"cut_free": True}, "no_events": ["E5"], "zero": ["X4"],
                     "why": "the sheet parts 15 cm from the serrated edge (not torn on the edge)"},
    "short_pull": {"kw": {"pull_m": 0.18}, "no_events": ["E4"], "zero": ["X3"],
                   "why": "18 cm drawn out: not enough to cover the 16 cm bowl with an overhang (E4 needs 30 cm)"},
    "half_covered": {"kw": {"half_cover": True}, "no_events": ["E6"], "zero": ["X5"],
                     "why": "the sheet laid half off the bowl"},
    "not_pressed": {"kw": {"no_press": True}, "no_events": ["E6"], "zero": ["X5", "C2"],
                    "why": "laid on but never pressed to the rim: it does not cling (not sealed)"},
    "hands_never_leave": {"kw": {"keep_holding": True}, "no_events": ["E6"], "zero": ["X5"],
                          "why": "hole 9: the hands hold the sheet over the bowl to the end"},
    "box_left_out": {"kw": {"box_left_out": True}, "no_events": ["E7", "E8"], "zero": ["X6", "X7"],
                     "why": "the box is not returned (and so the drawer never closes after it)"},
    "drawer_left_open": {"kw": {"drawer_open": True}, "events": ["E7"], "no_events": ["E8"], "zero": ["X7"],
                         "why": "the box returned, the drawer left open"},
    "one_hand_lay": {"kw": {"one_hand_lay": True}, "events": ["E6"], "lost_includes": ["C1"],
                     "why": "the sheet laid over by one hand (manner)"},
    "box_not_held_for_tear": {"kw": {"no_steady_box": True}, "events": ["E5"], "lost_includes": ["C3"],
                              "why": "nobody holds the box while the film is torn on its edge (manner)"},
    "bowl_shoved": {"kw": {"bowl_shoved": True}, "events": ["E6"], "lost_includes": ["C5"],
                    "why": "the bowl pushed 3 cm across the table (manner)"},
    "left_hand_leads": {"kw": {"swap": True}, "events": ["E2", "E4", "E5", "E6", "E7", "E8"], "min_total": 95.0,
                        "why": "mirrored roles: the left hand opens, pulls, presses; the right steadies (s.14.1)"},
    "slow": {"kw": {"slow": 2.6}, "lost_only": ["M3"], "why": "2.6x slower"},
    "drawer_shut_by_forearm": {"kw": {"forearm_close": True}, "events": ["E8"], "min_total": 95.0,
                               "why": "CHOICE PW-1: the drawer pushed shut with the forearm"},
    "bowl_drawn_closer_by_hand": {"kw": {"bowl_drawn": True, "no_steady_box": False}, "events": ["E6"],
                                  "min_total": 95.0,
                                  "why": "CHOICE PW-2 (hole 10): the bowl drawn 8 cm closer by hand first"},
}
