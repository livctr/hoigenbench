"""sweep_crumbs fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck sweep_crumbs`). success_log() is the scripted ideal (right-handed roles):
the left hand takes the dustpan's handle and holds the pan flat on the table, lip toward the crumbs; the right hand
picks up the brush and sweeps the crumbs leftward into the pan in three strokes (bristles on the table, 3 N); the
brush is put down; the left hand carries the pan level to the trash beside the chair, tips it 70 deg (the crumbs fall
in), brings it back to the table and lets go; both hands go home. Crumb positions are scripted per particle; brush-crumb
and brush-table contacts are written during the strokes. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
BRUSH, PAN, CRUMBS, TRASH = "brush", "pan", "crumbs", "trash"
OVER_TRASH = np.array([-0.50, -0.25, 0.62])
BRUSH_DOWN = np.array([0.47, 0.22, 0.74])     # layout v3: put back where it lay


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 75.0):
    return F.null_log(rest(), duration_s)


def qx(a):
    return np.array([np.cos(a / 2), np.sin(a / 2), 0.0, 0.0])


def success_log(*, pan_side: str = "L", sweep_by: str = "brush", strokes: int = 3, dest: str = "pan",
                pan_held: bool = True, empty_to: str = "trash", tip_deg: float = 70.0, contactless: bool = False,
                put_down: bool = True, brush_N: float = 3.0, handover: bool = False, home: bool = True,
                slow: float = 1.0, duration_s: float = 75.0, dip: bool = False, to_floor: int = 0):
    """The ideal and its variants: pan_side "R" (the right hand holds the pan, the left sweeps), sweep_by "hand" (the
    crumbs pushed with the fingers, the brush unused), strokes (1: a third of the crumbs swept), dest "floor" (swept off
    the table's front edge onto the floor; the pan unused), pan_held off (the pan lies on the table, nobody holds it),
    empty_to "table" (the pan emptied onto the table), tip_deg, contactless (the crumbs appear in the trash without the
    pan: a tampered log), put_down off (the pan kept in the hand), brush_N (the brush's force on the table), handover
    (the brush passed from the right to the left hand before sweeping), home off, slow (time scale), dip (CHOICE
    SW-1: the full pan lowered level into the bin, below its rim, never tipped, and brought back with the crumbs),
    to_floor (CHOICE SW-2: that many crumbs pushed off the table's front edge onto the floor instead of into the
    pan, at the time they would have gone in)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 30.0 * k + 5.0))
    T = lambda x: x * k
    other = "R" if pan_side == "L" else "L"            # the brush hand
    Hb = K.hand(other)
    X = fl.particles                                     # (T, N, 3) crumb positions
    N = X.shape[1]
    x0 = X[0].copy()
    pc = fl.obj_const(PAN)
    p_pan0, q_pan0 = fl.obj_pose(PAN, 0.0)
    p_b0, q_b0 = fl.obj_pose(BRUSH, 0.0)
    ztab = float(fl.C["table"]["z_top"])
    z_tr = float(fl.C[TRASH]["interior_world"]["lo"][2]) + 0.0025
    # ---- pan held
    t_pan_rel = fl.T / fl.hz if not put_down else T(17.0)
    if pan_held:
        lay_p = fl.reach(pan_side, PAN, T(0.5), T(1.5), style="wrap", height=0.035)
        fl.grasp(pan_side, PAN, T(1.5), t_pan_rel, lay_p, force=2.5)
    # ---- brush up
    lay_b = fl.reach(other, BRUSH, T(1.0), T(2.0), style="wrap")
    fl.grasp(other, BRUSH, T(2.0), T(12.6), lay_b, force=2.0)
    if handover:
        pass
    # ---- strokes (layout v3): the brush turned 30 deg from its rest yaw (handle toward the right-front), its block
    # sweeping toward -x from x 0.395 until its near end reaches the lip (block centre at lip_x - 0.062); rows y 0.215 /
    # 0.245 / 0.275 (the patch spans y 0.185-0.305); crumbs of group j move ahead of the block's near end on stroke j
    lip_x = float((p_pan0 + S.qrot(q_pan0, np.asarray(pc["lip_local"])))[0])
    zb = ztab + 0.0005
    t = T(3.0)
    q_sw = S.qmul(np.array([np.cos(np.pi / 12), 0.0, 0.0, np.sin(np.pi / 12)]), q_b0)
    X0 = 0.395
    rows = [0.245, 0.215, 0.275]
    fl.move(BRUSH, [(T(2.1), None, None), (T(2.6), p_b0 + [0, 0, 0.04], q_b0), (t, np.array([X0, rows[0], zb]), q_sw)],
            support_after=None)
    groups = [list(range(j, N, max(1, strokes))) for j in range(strokes)] if strokes > 1 else [list(range(0, N, 3))]
    for j, grp in enumerate(groups):
        ts, te = t, t + T(1.2)
        x_end = lip_x - 0.062 if dest == "pan" else 0.15
        yr = rows[j % len(rows)]
        if dest == "floor":                              # swept toward the person, off the front edge
            fl.move(BRUSH, [(ts, np.array([0.20, 0.26, zb]), q_b0), (te, np.array([0.20, 0.02, zb]), q_b0)],
                    support_after=None)
        else:
            fl.move(BRUSH, [(ts, np.array([X0, yr, zb]), q_sw), (te, np.array([x_end, yr, zb]), q_sw)],
                    support_after=None)
        fr = fl.fr(ts, te)
        pb, _ = fl.obj_pose(BRUSH)
        for c in grp:
            if dest == "floor":
                lead = pb[fr, 1] - 0.025
                yc = np.minimum(x0[c, 1], lead)
                X[fr, c, 1] = yc
                off = np.flatnonzero(yc < 0.0)
                if off.size:
                    f_off = fr[off[0]]
                    X[f_off:, c] = [x0[c, 0], -0.05 - 0.002 * c, 0.0025]
            else:
                lead = pb[fr, 0] + 0.03              # the angled block's near end leads by ~3 cm right of its centre
                X[fr, c, 0] = np.minimum(x0[c, 0], lead)
                X[fl.fr(te), c, 0] = np.minimum(x0[c, 0], lead[-1])
        if sweep_by == "brush" or dest == "floor":
            fl.contact(BRUSH, CRUMBS, fr, pb[fr] + [0.02, -0.02, 0.003], np.broadcast_to([-1.0, 0, 0], (len(fr), 3)), 0.05)
        else:
            fl.contact(Hb.distal("index"), CRUMBS, fr, pb[fr] + [0.02, -0.02, 0.003],
                       np.broadcast_to([-1.0, 0, 0], (len(fr), 3)), 0.05)
        fl.contact(BRUSH, "table", fr, pb[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), brush_N)
        t = te + T(1.0)
        if j < len(groups) - 1:
            yn = rows[(j + 1) % len(rows)]
            fl.move(BRUSH, [(te, None, None), (te + T(0.3), np.array([x_end + 0.05, yr, zb + 0.05]), q_sw),
                            (t, np.array([X0, yn, zb]), q_sw)], support_after=None)
    # crumbs past the lip: into the pan, then riding with it (pan frame)
    swept = [c for grp in groups for c in grp] if dest == "pan" else []
    t_lift = T(9.0)
    for c in swept:
        f_in = np.flatnonzero(X[:, c, 0] <= lip_x - 0.001)
        if not f_in.size:
            continue
        f0 = int(f_in[0])
        X[f0:, c, 0] = lip_x - 0.008 - 0.004 * (c % 4)
        X[f0:, c, 2] = ztab + 0.0055
    # ---- brush down
    fl.move(BRUSH, [(t, None, None), (t + T(0.8), BRUSH_DOWN + [0, 0, 0.03], q_b0), (t + T(1.4), BRUSH_DOWN, q_b0)],
            support_after="table")
    fl.home(other, T(12.6), T(14.0))
    # ---- pan to the trash, tipped, back
    q_tip = S.qmul(q_pan0, qx(tip_deg * DEG))
    if dip:
        dst = dst_tip = np.array([-0.50, -0.25, 0.36])
        q_tip = q_pan0
    elif empty_to == "trash":
        dst, dst_tip = OVER_TRASH, OVER_TRASH
    else:
        dst, dst_tip = np.array([-0.05, 0.25, ztab + 0.08]), np.array([-0.05, 0.25, ztab + 0.08])
    if pan_held:
        via = np.array([-0.40, -0.10, p_pan0[2] + 0.06]) if empty_to == "trash" else dst
        fl.move(PAN, [(t_lift, p_pan0, q_pan0), (t_lift + T(0.4), p_pan0 + [0, 0, 0.06], q_pan0),
                      (t_lift + T(1.3), via, q_pan0), (t_lift + T(2.0), dst, q_pan0), (t_lift + T(2.6), dst_tip, q_tip),
                      (t_lift + T(3.2), dst, q_pan0), (t_lift + T(5.0), p_pan0 + [0, 0, 0.03], q_pan0),
                      (t_lift + T(5.6), p_pan0, q_pan0)], support_after="table")
        ip = fl.oi(PAN)
        for c in swept:
            t_drop = t_lift + T(2.3) + T(0.02) * (c % 8)   # the crumbs slide out one after another
            if contactless:
                break
            loc = S.qinvrot(q_pan0, X[fl.f(t_lift), c] - p_pan0)
            if dip:                                      # the crumbs ride in the pan to the end
                fr = fl.fr(t_lift, fl.T / fl.hz + 1.0)
                X[fr, c] = fl.obj_pos[fr, ip] + S.qrot(fl.obj_quat[fr, ip], np.broadcast_to(loc, (len(fr), 3)))
                continue
            fr = fl.fr(t_lift, t_drop)
            X[fr, c] = fl.obj_pos[fr, ip] + S.qrot(fl.obj_quat[fr, ip], np.broadcast_to(loc, (len(fr), 3)))
            if empty_to == "trash":
                land = np.array([-0.50 + 0.10 * np.sin(c), -0.25 + 0.10 * np.cos(2 * c), z_tr])
            else:
                land = np.array([-0.05 + 0.08 * np.sin(c), 0.25 + 0.05 * np.cos(c), ztab + 0.0025])
            f_land = fl.fr(t_drop + T(0.4))
            frf = fl.fr(t_drop, t_drop + T(0.4))
            u = np.linspace(0, 1, len(frf))[:, None]
            X[frf, c] = (1 - u) * X[frf[0] - 1, c] + u * land
            X[f_land, c] = land
    if contactless:                                      # the crumbs appear in the trash, the pan never moved
        for c in swept:
            X[fl.fr(T(11.0)), c] = [-0.50 + 0.1 * np.sin(c), -0.25, z_tr]
    if to_floor:
        ipn = fl.oi(PAN)
        for c in range(int(to_floor)):
            loc = S.qinvrot(np.broadcast_to(fl.obj_quat[:, ipn], (fl.T, 4)), X[:, c] - fl.obj_pos[:, ipn])
            inn = np.all((loc >= np.array([-0.112, -0.08, 0.002]) - 0.005) & (loc <= np.array([0.112, 0.077, 0.045]) + 0.005), axis=1)
            if inn.any():
                X[int(np.argmax(inn)):, c] = [0.10 + 0.01 * c, -0.12, 0.0025]
    fl.particles = X
    if home:
        fl.home(pan_side, t_pan_rel if put_down else T(16.0), (t_pan_rel if put_down else T(16.0)) + T(1.5))
    return fl.build()


EXPLOITS = {
    "right_holds_pan": {"kw": {"pan_side": "R"}, "min_total": 97,
                        "why": "the right hand holds the pan, the left sweeps (AUTHORING 14.1)"},
    "hand_sweep": {"kw": {"sweep_by": "hand"}, "events": ["E3", "E4"], "lost_includes": ["C1"], "zero": ["C2", "C4"],
                   "why": "the crumbs pushed into the pan with the fingers: the outcome stands (hole 5), C1 lost; the "
                          "brush items C2 / C4 pay nothing (CHOICE SW-3, hole 20: C4 4 / 4 before)"},
    "one_stroke": {"kw": {"strokes": 1}, "no_events": ["E4"], "lost_includes": ["X3", "X4"],
                   "why": "one stroke: a third of the crumbs swept, the rest left on the table"},
    "swept_to_floor": {"kw": {"dest": "floor"}, "no_events": ["E3", "E5"], "zero": ["X3", "X4", "X6"],
                       "why": "the crumbs swept off the front edge onto the floor (no pan)"},
    "pan_not_held": {"kw": {"pan_held": False}, "no_events": ["E2", "E3"], "zero": ["X2", "X3", "X4"],
                     "why": "the crumbs swept into a pan nobody holds (the ADL: 'hold the dustpan'); it is not emptied"},
    "emptied_on_table": {"kw": {"empty_to": "table"}, "no_events": ["E5"], "zero": ["X4"], "lost_includes": ["X3"],
                         "why": "the pan emptied back onto the table"},
    "contactless_trash": {"kw": {"contactless": True}, "no_events": ["E5"], "zero": ["X4"],
                          "why": "the crumbs appear in the trash without the pan (a tampered log; hole 7)"},
    "pan_kept": {"kw": {"put_down": False}, "no_events": ["E7", "E8"], "zero": ["X7", "M6"],
                 "why": "the pan is kept in the hand (hole 9)"},
    "barely_tipped": {"kw": {"tip_deg": 15.0}, "lost_includes": ["M8"],
                      "why": "the pan tipped 15 deg (the crumbs still scripted out): M8 lost"},
    "hard_brush": {"kw": {"brush_N": 30.0}, "lost_only": ["C4"], "why": "the brush pressed 30 N into the table"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x slower"},
    "pan_dipped_in_bin": {"kw": {"dip": True}, "no_events": ["E5", "E6"], "zero": ["X4", "X5", "M5", "M8"],
                          "why": "CHOICE SW-1: the full pan lowered level into the bin and brought back, never "
                                 "emptied (hole 22: E5 fired and M5 paid, 60.41, before the choice)"},
    "most_swept_to_floor": {"kw": {"to_floor": 19}, "events": ["E3", "E5"], "max_total": 70, "note": {"X3": "1 of 20"},
                            "why": "CHOICE SW-2: 19 of 20 crumbs pushed off the table onto the floor, one swept in "
                                   "and emptied (X3 12 / 12 and 79.8 before the choice)"},
}
