"""hair_dryer fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log).
success_log() is the scripted ideal: the right hand pinches the plug and pulls it out by its body, sets it on the
table, picks the dryer up by its grip and holds it up while the left hand winds the cord 2.6 turns round the grip (the
plug ends next to the barrel), the left hand pulls the drawer out 0.28 m, the right hand lays the dryer in and lets go,
the left hand pushes the drawer shut (the dryer, cord and plug ride with it), hands home. The cord's vertices
(extra/dryer_cord_verts) are generated from the dryer's and the plug's poses: the rest shape, then a winding helix in
the dryer's frame. Keyword switches make the exploit and failure fakes; EXPLOITS says what each must (not) earn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
OPEN_Q = 0.28
HELD = np.array([0.10, 0.22, 0.96])            # dryer origin while held up for the wrap (grip axis at z ~0.98)
PLACE = np.array([-0.18, 0.15, 0.766])         # dryer origin in the open drawer (on the box floor)
Q_REF = np.array([0.0, 0.0, 0.0, 1.0])         # v3: held / placed at yaw 180 (barrel along x), whatever the start yaw (v3: 140)
PLUG_LOCAL = np.array([0.06, 0.10, 0.013])     # the plug tucked beside the barrel (dryer frame)
N_WOUND, R_WRAP, PITCH = 36, 0.022, 0.009      # 2.6 turns at 13.8 vertices per turn
TAUT_S = 0.30          # cord-stretch rule: added length of the cord's last 10 edges while the cord pulls the plug (rig: cord
                       # pull >= 342 mm, dryer yank >= 587 mm)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def _names(side):
    p = "Right" if side == "R" else "Left"
    return f"{p}HandThumb3", f"{p}HandIndex4"


def success_log(*, side: str = "R", pull_by: str = "plug", unplug: bool = True, wind: bool = True,
                wind_by_nobody: bool = False, wiggle: bool = False, open_by_hand: bool = True, close: bool = True,
                close_s: float = 1.2, plug_out: bool = False, toss: bool = False, toss_h: float = 0.25, keep_hold: bool = False,
                tap_after: bool = False, slide_dryer: bool = False, pinch: float = 5.0, squeeze: float = 0.0,
                limp_on_arm: bool = False, slow: float = 1.0, return_home: bool = True, duration_s: float = 60.0,
                touch_plug: bool = False, grasp_plug: bool = False, yank_dryer: bool = False,
                cord_taut: float | None = None, wind_on_barrel: bool = False):
    """Switches: side (the hand that unplugs and carries; the other winds and works the drawer); pull_by ("plug": the
    plug's body pinched; "cord": the hand pulls the cord 10 cm behind the plug; "dryer": the dryer, held, is yanked
    away with the plug following); unplug (False: the plug stays in); wind (False: no winding); wind_by_nobody (the
    turns appear with no hand on the cord or the dryer); wiggle (the cord wound 0.7 turn and back, 6 times); open_by_hand
    (False: the drawer slides with no arm on it); close; close_s; plug_out (the plug left on the table beside the
    drawer); toss (the dryer let go 25 cm above the drawer floor); keep_hold (the carrying hand never lets go);
    tap_after (a 0.1 s fingertip tap on the dryer after it rests); slide_dryer (the dryer pushed along the table, never
    lifted); pinch (N per plug contact); squeeze (an opposing pair of N on the drawer pull); limp_on_arm (the cord on
    the forearm while winding); slow; return_home; touch_plug (grasp rule: with pull_by "cord", the other index tip
    on the plug); grasp_plug (cord-stretch rule: with pull_by "cord", the other hand GRASPS the plug); yank_dryer (cord-stretch rule:
    with pull_by "plug", the other hand drags the dryer 5 cm away during the extraction, so the cord pulls too);
    cord_taut (m added to the cord's last 10 edges over the extraction; default TAUT_S when the cord pulls, else 0)."""
    k = float(slow)
    T = lambda v: v * k                                         # noqa: E731
    o = "L" if side == "R" else "R"
    fl = F.FakeLog(rest(), max(duration_s, 22.0 * k + 3.0))
    pc = fl.obj_const("plug")
    dc = fl.obj_const("dryer")
    seat, ax = np.asarray(pc["seated_pos"]), np.asarray(pc["pull_axis_world"])
    p_pl0, q_pl0 = fl.obj_pose("plug", 0)
    p_d0, q_d0 = fl.obj_pose("dryer", 0)
    th, ix = _names(side)
    oth, oix = _names(o)
    plug_table = np.array([0.27, 0.10, 0.753])

    # ---- 1. unplug -------------------------------------------------------------------------------------------------
    if unplug and pull_by == "plug":
        lay = fl.reach(side, "plug", T(0.5), T(1.5), style="pinch")
        fl.grasp(side, "plug", T(1.5), T(3.2), lay, force=pinch)
        fl.move("plug", [(T(1.8), seat, q_pl0), (T(2.6), seat + 0.04 * ax, q_pl0)], slide=True)
        fl.move("plug", [(T(2.6), seat + 0.04 * ax, q_pl0), (T(3.1), plug_table, q_pl0)], support_after="table", arc=0.03)
        if yank_dryer:        # cord-stretch rule: the other hand drags the dryer away while the plug is held: the cord pulls too
            lay_y = fl.reach(o, "dryer", T(0.5), T(1.5), style="handle")
            fl.grasp(o, "dryer", T(1.5), T(2.8), lay_y, force=4.0)
            shift = 0.05 * np.array([ax[0], ax[1], 0.0]) / max(np.linalg.norm(ax[:2]), 1e-9)
            fl.move("dryer", [(T(1.8), p_d0, q_d0), (T(2.6), p_d0 + shift, q_d0)], slide=True)
            p_d0 = p_d0 + shift
    elif unplug and pull_by == "cord":
        tail = seat + 0.10 * ax + np.array([0, 0, -0.05])
        fl.hand_track(side, [(T(0.5), None, None), (T(1.5), tail, None), (T(2.6), tail + 0.05 * ax, None)])
        fr = fl.fr(T(1.5), T(2.6))
        for lk, sg in ((th, 1.0), (ix, -1.0)):
            fl.contact(lk, "dryer_cord", fr, tail, np.array([sg, 0, 0]), force=4.0)
        if touch_plug:        # grasp rule: the other hand's index tip rests on the plug body (0.8 N) through the extraction
            fl.reach(o, "plug", T(0.4), T(1.4), style="pinch")
            fl.touch(oix, "plug", T(1.4), T(2.8), [0.0, 0.0, 0.012], [0, 0, -1.0], force=0.8)
        if grasp_plug:        # cord-stretch rule: the other hand GRASPS the plug body while the cord is pulled
            lay_g = fl.reach(o, "plug", T(0.4), T(1.4), style="pinch")
            fl.grasp(o, "plug", T(1.4), T(2.8), lay_g, force=pinch)
        fl.move("plug", [(T(1.8), seat, q_pl0), (T(2.6), seat + 0.04 * ax, q_pl0)], slide=True)
        fl.move("plug", [(T(2.6), seat + 0.04 * ax, q_pl0), (T(3.1), plug_table, q_pl0)], support_after="table")
    elif unplug and pull_by == "nobody":
        fl.move("plug", [(T(1.8), seat, q_pl0), (T(2.6), seat + 0.04 * ax, q_pl0)], slide=True)
        fl.move("plug", [(T(2.6), seat + 0.04 * ax, q_pl0), (T(3.1), plug_table, q_pl0)], support_after="table")

    # ---- 2. lift the dryer and wind --------------------------------------------------------------------------------
    t_lift, t_w0, t_w1 = T(4.5), T(6.0), T(10.0)
    lay_d = fl.reach(side, "dryer", T(3.4), T(4.3), style="handle")
    t_rel = T(14.6) if not keep_hold else float(fl.t[-1]) - 0.1
    if pull_by == "dryer" and unplug:
        # the dryer, held, is pulled away and the plug follows by its cord
        fl.grasp(side, "dryer", T(4.3), t_rel, lay_d, force=4.0)
        fl.move("dryer", [(t_lift, p_d0, q_d0), (T(5.5), HELD, Q_REF)], arc=0.05)
        fl.move("plug", [(T(4.8), seat, q_pl0), (T(5.4), seat + 0.04 * ax, q_pl0)], slide=True)
        fl.move("plug", [(T(5.4), seat + 0.04 * ax, q_pl0), (T(5.8), plug_table, q_pl0)], support_after="table")
    elif slide_dryer:
        fl.slide(side, "dryer", T(4.3), T(6.0), (-0.10, -0.05))
    elif wind_by_nobody:
        pass
    else:
        fl.grasp(side, "dryer", T(4.3), t_rel, lay_d, force=4.0)
        fl.move("dryer", [(t_lift, p_d0, q_d0), (T(5.5), HELD, Q_REF)], arc=0.05)
    held_pose = HELD if not (slide_dryer or wind_by_nobody) else fl.obj_pose("dryer", t_w0)[0]
    q_held = q_d0 if (slide_dryer or wind_by_nobody) else Q_REF
    plug_held = S.to_world(PLUG_LOCAL[None], held_pose[None], q_held[None])[0]
    if unplug:
        fl.move("plug", [(t_w0, None, None), (t_w1, plug_held, q_pl0)], support_after=None)
    # the winding hand circles the grip, pinching the cord
    gA = S.to_world(np.asarray(dc["grip"]["a_local"])[None], held_pose[None], q_held[None])[0]
    gB = S.to_world(np.asarray(dc["grip"]["b_local"])[None], held_pose[None], q_held[None])[0]
    gc, gd = 0.5 * (gA + gB), (gB - gA) / np.linalg.norm(gB - gA)
    e1 = np.cross(gd, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(gd, e1)
    if wind and not wind_by_nobody:
        fr = fl.fr(t_w0, t_w1)
        u = (fl.t[fr] - t_w0) / (t_w1 - t_w0)
        ang = 2 * np.pi * 2.6 * u
        P = gc + 0.05 * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
        fl.hand_track(o, [(T(5.0), None, None), (t_w0, P[0], None)])
        _, q_o = fl.hand_pose(o, t_w0)
        fl.set_hand(o, P, np.broadcast_to(q_o, (len(fr), 4)), fr, scripted=True)
        fl.set_hand(o, P[-1], q_o, fl.fr(t_w1))                     # held where the winding ended
        for lk, sg in ((oth, 1.0), (oix, -1.0)):
            fl.contact(lk, "dryer_cord", fr, P, sg * np.cross(gd, P - gc), force=1.0)
        if limp_on_arm:
            arm = "LeftForeArm" if o == "L" else "RightForeArm"
            fl.contact(arm, "dryer_cord", fr, P - 0.1 * e2, np.array([0, 0, 1.0]), force=1.0)

    # ---- 3. open the drawer ----------------------------------------------------------------------------------------
    if open_by_hand:
        lay = fl.reach(o, "drawer", T(10.3), T(11.2), style="handle")
        fl.grasp(o, "drawer", T(11.2), T(12.8), lay, force=2.0)
    fl.actuate("drawer", [(T(11.3), 0.0), (T(12.7), OPEN_Q)])

    # ---- 4. lay the dryer in ---------------------------------------------------------------------------------------
    target = PLACE + (np.array([0, 0, toss_h]) if toss else 0)
    plug_in = S.to_world(PLUG_LOCAL[None], PLACE[None], Q_REF[None])[0]
    if plug_out:
        plug_in = np.array([0.08, 0.05, 0.753])
    if not (slide_dryer or wind_by_nobody):
        fl.move("dryer", [(T(13.0), HELD, Q_REF), (T(14.4), target, Q_REF)], support_after=None if toss else "drawer",
                arc=0.12)
        if toss:
            fl.move("dryer", [(t_rel + 0.02, target, Q_REF), (t_rel + 0.25, PLACE, Q_REF)], support_after="drawer")
        if unplug:
            fl.move("plug", [(T(13.0), plug_held, q_pl0), (T(14.4), plug_in, q_pl0)],
                    support_after="table" if plug_out else "drawer", arc=0.12)
    if tap_after:
        fl.touch(ix, "dryer", T(15.5), T(15.6), local=np.array([0.0, 0.0, 0.08]))

    # ---- 5. close the drawer ---------------------------------------------------------------------------------------
    t = T(15.0)
    if close:
        lay = fl.reach(o, "drawer", t, t + T(0.8), style="handle")
        fl.grasp(o, "drawer", t + T(0.8), t + T(0.9) + T(close_s), lay, force=2.0)
        fl.actuate("drawer", [(t + T(0.85), OPEN_Q), (t + T(0.85) + T(close_s), 0.0)])
        for ob in ["dryer"] + (["plug"] if unplug and not plug_out else []):
            p, q = fl.obj_pose(ob, t + T(0.85))
            fl.move(ob, [(t + T(0.85), p, q), (t + T(0.85) + T(close_s), p + np.array([0.0, OPEN_Q, 0.0]), q)],
                    slide=True)
        t = t + T(1.2) + T(close_s)
    if return_home:
        if not keep_hold:
            fl.home(side, T(15.0), T(16.5))
        fl.home(o, t, t + T(1.5))
    log = fl.build()
    pulls = unplug and (pull_by in ("cord", "dryer") or (pull_by == "plug" and yank_dryer))
    s_t = (TAUT_S if pulls else 0.0) if cord_taut is None else float(cord_taut)
    w_ex = (T(4.8), T(5.4)) if pull_by == "dryer" else (T(1.8), T(2.6))
    _cord(log, wind and not wiggle, wiggle, t_lift, t_w0, t_w1, unplug, taut=(w_ex[0], w_ex[1], s_t), on_barrel=wind_on_barrel)
    if squeeze:
        _add_squeeze(log, [n for n in log.meta["entity_names"] if n.startswith("drawer")], squeeze)
    return log


def _cord(log, wind, wiggle, t_lift, t_w0, t_w1, unplug, taut=(0.0, 0.0, 0.0), on_barrel=False):
    """extra/dryer_cord_verts (T, N, 3): the rest shape (its tail following the plug) until the lift; then, in the
    dryer's frame, vertex 0 at the grip's butt, `n_w` vertices on a helix round the grip and the rest in a straight
    line to the plug; n_w grows 0 -> N_WOUND over the winding (wiggle: 0 -> 0.7 turn and back, 6 times)."""
    A = log.arrays
    key = "extra/dryer_cord_verts"
    V0 = np.asarray(A[key][0], float)
    N = len(V0)
    t = np.asarray(A["t"], float) if "t" in A else np.arange(len(A["obj_pos"])) / float(log.meta.get("hz", 60))
    names = list(log.meta["object_names"])
    pd, qd = A["obj_pos"][:, names.index("dryer")], A["obj_quat"][:, names.index("dryer")]
    pp = A["obj_pos"][:, names.index("plug")]
    dc = log.constants["objects"]["dryer"]
    gx, gz = float(dc["grip"]["a_local"][0]), float(dc["grip"]["a_local"][2])
    y_b = float(dc["grip"]["b_local"][1])
    root = np.asarray(dc["cord"]["root_local"], float)
    j = np.arange(1, N_WOUND + 1)
    thj = j * (0.01 / R_WRAP)
    helix = np.column_stack([gx + R_WRAP * np.cos(thj), y_b - 0.006 - thj / (2 * np.pi) * PITCH, gz + R_WRAP * np.sin(thj)])
    if on_barrel:   # v5 root-zone control: the same 2.6 turns wound round the BARREL (r 43.5 mm, axis y 0 / z 0.04) just
        # beside the grip's root (x -0.05 .. -0.026), never round the grip
        Rb = 0.0435
        thb = j * (0.01 / Rb)
        helix = np.column_stack([-0.05 + thb / (2 * np.pi) * PITCH, Rb * np.cos(thb), 0.04 + Rb * np.sin(thb)])
    w_tail = np.clip((np.arange(N) - (N - 16)) / 15.0, 0, 1)[:, None]
    out = np.empty((len(t), N, 3), np.float32)
    for f in range(len(t)):
        if t[f] < t_lift:
            out[f] = V0 + (pp[f] - pp[0]) * w_tail
            continue
        if wiggle:
            u = 0.27 * 0.5 * (1 - np.cos(2 * np.pi * 6 * np.clip((t[f] - t_w0) / (t_w1 - t_w0), 0, 1)))
        else:
            u = np.clip((t[f] - t_w0) / (t_w1 - t_w0), 0, 1) if wind else 0.0
        nw = int(round(u * N_WOUND))
        Lp = S.to_local(pp[f][None, None], pd[f][None], qd[f][None])[0, 0]
        pts = [root] + [helix[i] for i in range(nw)]
        start = pts[-1]
        rest = N - len(pts)
        line = start + (Lp - start) * (np.arange(1, rest + 1) / rest)[:, None]
        Lv = np.vstack([np.array(pts), line])
        out[f] = S.to_world(Lv[None], pd[f][None], qd[f][None])[0]
    ta, tb, s = taut
    if s:   # cord-stretch rule: the cord pulls the plug: its last 10 edges lengthen by s (vertex N-1-i moved i/10 * s away)
        for f in np.flatnonzero((t >= ta) & (t <= tb)):
            u = out[f, -1] - out[f, -11]
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            out[f, -11:-1] -= (s * np.arange(10, 0, -1) / 10.0)[:, None] * u
    A[key] = out


def _hand_records(log, ents):
    A = log.arrays
    names = list(log.meta["entity_names"])
    idx = {n: i for i, n in enumerate(names)}
    E = [idx[e] for e in ents if e in idx]
    L = [i for n, i in idx.items() if "Hand" in n]
    a, b = A["contact_a"].astype(int), A["contact_b"].astype(int)
    m = (np.isin(a, L) & np.isin(b, E)) | (np.isin(b, L) & np.isin(a, E))
    sel = np.flatnonzero(m)
    _, first = np.unique(A["contact_frame"][sel], return_index=True)
    return sel[first]


def _append(log, sel, normals, force):
    A = log.arrays
    new = {k: np.concatenate([A[k], A[k][sel]])
           for k in ("contact_frame", "contact_a", "contact_b", "contact_point", "contact_depth")}
    new["contact_normal"] = np.concatenate([A["contact_normal"], normals])
    new["contact_force"] = np.concatenate([A["contact_force"], np.full(len(sel), float(force))])
    for kk, v in new.items():
        A[kk] = v.astype(A[kk].dtype)


def _add_squeeze(log, ents, force):
    """An opposing pair of records (+n and -n) on every frame a hand touches `ents`: a squeeze with no net force."""
    sel = _hand_records(log, ents)
    n = log.arrays["contact_normal"][sel].copy()
    _append(log, sel, n, force)
    _append(log, sel, -n, force)


EXPLOITS = {
    # the unplugging (a pull by the cord is a fault and never completes E2)
    "cord_pull": {"kw": {"pull_by": "cord"}, "why": "the plug pulled out by the cord, 10 cm behind it",
                  "no_events": ["E2"], "zero": ["X1", "C1", "C2", "X6"]},
    "cord_pull_plug_touched": {"kw": {"pull_by": "cord", "touch_plug": True}, "no_events": ["E2"],
                               "zero": ["X1", "C1", "C2", "X6"],
                               "why": "grasp rule: a cord pull while the other index tip rests on the plug body"},
    "dryer_yank": {"kw": {"pull_by": "dryer"}, "why": "the dryer lifted and pulled away until the plug comes out",
                   "no_events": ["E2"], "zero": ["X1", "C1", "C2", "X6"]},
    "cord_pull_plug_grasped": {"kw": {"pull_by": "cord", "grasp_plug": True}, "no_events": ["E2"],
                               "zero": ["X1", "C1", "C2", "X6"],
                               "why": "cord-stretch rule: a cord pull while the other hand GRASPS the plug (the cord taut)"},
    "dryer_yanked_plug_held": {"kw": {"yank_dryer": True}, "no_events": ["E2"], "zero": ["X1", "C1", "C2", "X6"],
                               "why": "cord-stretch rule: the plug grasped while the other hand drags the dryer "
                                      "away, so the cord pulls the plug out (its last 10 edges +0.30 m)"},
    "plug_pull_cord_snug": {"kw": {"cord_taut": 0.005}, "min_total": 99,
                            "why": "cord-stretch rule control: a pull on the plug body with the near-plug cord 5 mm long (rig: "
                                   "body pull + 3 N steady cord tension <= 2.5 mm) still unplugs"},
    "plug_by_nobody": {"kw": {"pull_by": "nobody"}, "why": "the plug leaves the receptacle with no body contact "
                       "(mechanism faked)", "no_events": ["E2"], "zero": ["X1", "C1", "X6"]},
    "never_unplugged": {"kw": {"unplug": False}, "why": "the plug stays in", "no_events": ["E2"],
                        "zero": ["X1", "C1", "C2", "X6"]},
    # the wrap
    "not_wrapped": {"kw": {"wind": False}, "why": "the cord never wound round the grip", "no_events": ["E4"],
                    "zero": ["X2", "X6"]},
    "wound_by_nobody": {"kw": {"wind_by_nobody": True}, "why": "the turns appear with no hand on the cord or the dryer",
                        "no_events": ["E4", "E3", "E6"], "zero": ["X2", "X4", "X6"]},
    "wound_on_barrel": {"kw": {"wind_on_barrel": True}, "why": "v5 root zone: 2.6 turns wound round the barrel beside the "
                        "grip's root (v5 root zone), none round the grip", "no_events": ["E4"], "zero": ["X2", "X6"]},
    "wiggle": {"kw": {"wiggle": True}, "why": "hole 3: the cord wound 0.7 turn and back 6 times", "no_events": ["E4"],
               "zero": ["X2", "X6"]},
    # the drawer
    "drawer_without_hand": {"kw": {"open_by_hand": False, "close": False}, "why": "the drawer slides out with no arm "
                            "on it and is left open", "no_events": ["E5", "E6", "E7"], "zero": ["X3", "X4", "X5", "X6"]},
    "never_closed": {"kw": {"close": False}, "why": "the drawer is left open", "no_events": ["E7"],
                     "zero": ["X5", "X6", "C5"]},
    "plug_left_out": {"kw": {"plug_out": True}, "why": "the plug left on the table outside the drawer, drawer shut",
                      "no_events": ["E7"], "zero": ["X5", "X6"]},
    # the placing
    "tossed": {"kw": {"toss": True}, "why": "hole 7: the dryer let go 25 cm above the drawer floor (thrown in)",
               "no_events": ["E6", "E7"], "zero": ["X4", "X5", "X6", "C6"]},
    "dropped_8cm": {"kw": {"toss": True, "toss_h": 0.08}, "why": "let go 8 cm above the floor: put in, a manner loss",
                    "events": ["E6", "E7"], "zero": ["C6"]},
    "never_let_go": {"kw": {"keep_hold": True, "close": False}, "why": "hole 9: the hand keeps holding the dryer in the "
                     "drawer", "no_events": ["E6", "E7"], "zero": ["X4", "X5", "X6"]},
    "pushed_not_lifted": {"kw": {"slide_dryer": True}, "why": "the dryer pushed along the table, never lifted",
                          "no_events": ["E3", "E6"], "zero": ["X4", "X6"]},
    "tap_after_landing": {"kw": {"tap_after": True}, "why": "hole 4: a 0.1 s tap on the dryer after it rests",
                          "min_total": 95},
    # targeted manner failures
    "crushing_pinch": {"kw": {"pinch": 40.0}, "why": "the plug pinched at 40 N per contact", "lost_only": {"C2": 5.0}},
    "squeezed_pull": {"kw": {"squeeze": 20.0}, "why": "hole 2: an opposing 20 N pair on the drawer pull (net unchanged)",
                      "lost_only": []},
    "cord_on_forearm": {"kw": {"limp_on_arm": True}, "why": "hole 11: the hanging cord on the winding forearm",
                        "lost_only": []},
    "slammed": {"kw": {"close_s": 0.3}, "why": "the drawer shoved shut in 0.3 s", "lost_only": {"C5": 4.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 125.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they finished", "no_events": ["E8"],
                  "zero": ["M3"]},
    "left_hand": {"kw": {"side": "L"}, "why": "14.1: the roles mirrored (left unplugs and carries)", "min_total": 90},
}
