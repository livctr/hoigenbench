"""Brush stage: right-hand side wrap (_lib/cylwrap) on the brush handle standing in its holder, after a standing bend
(_lib/standbend), arm-only IK (a broom take, adapted). Knobs: BR_*."""
from __future__ import annotations

import math
import os

import numpy as np

from _lib import cylwrap as CW
from _lib import pour as PL
from hoigenbench.skills.kin import Pose

E = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
_B: dict = {}
RH = 0.011


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def asolve(ctx, side, G, hq, seed=None, restarts=None, trunk=False, grasp=("brush",)):
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, side, grasp=grasp, cross_body=True, mounted="geom", containers="exact")
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets)
    if seed:
        k.set_commanded(seed)
    sol = k.solve(side, G, keep_out=ko, hand_q=hq, iters=200, restarts=(seed is None) if restarts is None else restarts, err="final", trunk=trunk)
    k.sync(ctx.obs["mj_qpos"])
    q = {n: v for n, v in sol.targets.items() if (n.startswith(side + "_") or (trunk and not n.startswith("L_"))) and n not in hq}
    _B["last"] = (round(sol.pos_err_true_m * 1e3, 1), round(math.degrees(sol.rot_err_true_rad), 1))
    return sol.pos_err_true_m * 1e3 + math.degrees(sol.rot_err_true_rad), 1e3 * sol.penetration_m, q


FIST = lambda: E("BR_FIST", 1) > 0  # noqa: E731   (default on after official 41.57 vs 22.11; BR_FIST=0 = old wrap)


def wrap(ctx, gam, ts):
    if FIST():                                           # tool-fist hold (fist.py), same interface
        import fist as FI
        return FI.get(ctx)
    key = ("w", gam, ts)
    if key not in _B:
        _B[key] = CW.CylWrap(ctx, "R", RH, 0.30, gamma=(gam,), thumb_side=ts, palm_az=0.0)
    return _B[key]


def probe(ctx):
    p, R = PL.obj_frame(ctx, "brush")
    print("BRUSH p", np.round(p, 3).tolist(), "axis", np.round(R[:, 2], 3).tolist(), flush=True)
    for gam in (30.0, 60.0, 80.0):
        for ts in (1.0, -1.0):
            w = wrap(ctx, gam, ts)
            for H in (0.46,):
                for az in range(0, 360, 30):
                  for tr in (False, True):
                    W = w.wrist_pose(p + R[:, 2] * H, R @ rz(math.radians(az)))
                    e, pen, q = asolve(ctx, "R", W, w.q(1.0), trunk=tr)
                    print("PE", _B["last"], tr, end=" ")
                    print("PB", round(e + 5 * pen), "e", round(e, 1), "pen", round(pen, 1), "gam", gam, "ts", ts, "H", H, "az", az,
                          "wrist", np.round(W.p, 2).tolist(), flush=True)


def plan_take(ctx):
    """Best (H, az) of a gamma-60 thumb-down wrap with the trunk in the IK; Q = [standoff open, 3 cm open, seat q(0)], UP = lift."""
    if "Q" in _B:
        return _B
    p, R = PL.obj_frame(ctx, "brush")
    gam, ts = E("BR_GAM", 60), E("BR_TS", -1)
    w = wrap(ctx, gam, ts)
    best = None
    Hs = [E("BR_H", 0.46)] if "BR_H" in os.environ else [0.44, 0.46, 0.48]
    azs = [E("BR_AZ", 90)] if "BR_AZ" in os.environ else [60, 90, 120]
    for H in Hs:
        for az in azs:
            Ro = R @ rz(math.radians(az))
            Q, Er, q = [], [], None
            for back in (0.0, 0.03, w.standoff, w.standoff + E("BR_VB", 0.08)):
                W = w.wrist_pose(p + R[:, 2] * H, Ro, back=back)
                if back > w.standoff:
                    W = type(W)(W.p + np.array([0.0, 0.0, E("BR_VZ", 0.06)]), W.R)
                e, pen, q = asolve(ctx, "R", W, w.q(-1.0) if back > 0 else w.q(0.0), seed=q, trunk=True)
                Q.insert(0, {**q, **(w.q(-1.0) if back > 0 else w.q(0.0))}); Er.insert(0, (round(e, 1), round(pen, 1)))
            sc = max(e_ + 5 * pn for e_, pn in Er)
            print("TAKE cand", H, az, Er, flush=True)
            if best is None or sc < best[0]:
                best = (sc, H, az, Q, Ro)
    sc, H, az, Q, Ro = best
    W0 = w.wrist_pose(p + R[:, 2] * H, Ro)
    UP, q = [], Q[-1]
    for dz in (0.06, E("BR_UP", 0.18)):
        e, pen, q = asolve(ctx, "R", type(W0)(W0.p + np.array([0, 0, dz]), W0.R), w.q(1.0), seed=q, trunk=True)
        UP.append(q); print("TAKE up", dz, round(e, 1), round(pen, 1), flush=True)
    print("TAKE pick", H, az, round(sc, 1), "trunk deg", {n: round(math.degrees(v)) for n, v in Q[-1].items() if not n.startswith("R_")}, flush=True)
    _B.update(w=w, Q=Q, UP=UP, H=H, az=az)
    ctx.mark(skill="plan_take", H=H, az=az, score=round(sc, 1))
    return _B


def take_steps():
    from _lib import finehand as FH
    S = []
    w = lambda c: plan_take(c)["w"]  # noqa: E731
    S.append(("br_reach", FH.JointPath("R", lambda c: plan_take(c)["Q"][:-1], E("BR_TR", 2.2), name="br_reach"), "M"))
    S.append(("br_seat", FH.JointPath("R", lambda c: plan_take(c)["Q"][-1:], 0.7, name="br_seat"), "M"))
    S.append(("br_grasp", CW.CylGrasp("R", "brush", w, targets=dict(thumb=E("BR_FT", 8), index=4, middle=4, ring=4, little=2)), "M"))
    S.append(("br_hold", CW.CylHold("R", "brush"), "Rh", {"after": "br_grasp", "until": lambda c: c.blackboard.get("br_release", False)}))

    def up_knots(c):
        g = c.blackboard["cylwrap"]["brush"]["q"]
        return [{**q, **g} for q in plan_take(c)["UP"]]
    S.append(("br_up", FH.JointPath("R", up_knots, E("BR_TU", 1.8), name="br_up", claims=("R_arm",)), "M", {"after": "br_grasp"}))
    return S


def ornt_of(R, w=2.0, body="RightHand"):
    return [{"body": body, "local": [1.0, 0, 0], "world": list(R[:, 0]), "w": w},
            {"body": body, "local": [0, 0, 1.0], "world": list(R[:, 2]), "w": w}]


def wb_take_knots(ctx):
    """Wrist knots for the whole-body approach: a via (back + up), the standoff (open hand), as (xyz, orient) for PoseReach."""
    p, R = PL.obj_frame(ctx, "brush")
    w = wrap(ctx, E("BR_GAM", 60), E("BR_TS", -1))
    H, az = E("BR_H", 0.44), E("BR_AZ", 120)
    if FIST():                                           # take yaw of the fist by arm + trunk IK error (plan time)
        row = []
        k_ = ctx.kin; k_.sync(ctx.obs["mj_qpos"]); k_._fk()
        sh_ = np.array(k_.d.xpos[k_.m.body("RightArm").id]) if hasattr(k_, "d") else None
        print("FTAKE_GEO (az, wrist xyz, dist to R shoulder)", [(a, np.round(w.wrist_pose(p + R[:, 2] * H, R @ rz(math.radians(a))).p, 3).tolist(),
              None if sh_ is None else round(float(np.linalg.norm(w.wrist_pose(p + R[:, 2] * H, R @ rz(math.radians(a))).p - sh_)), 3)) for a in range(0, 360, 30)], "shoulder", None if sh_ is None else np.round(sh_, 3).tolist(), flush=True)
        for a in range(0, 360, 30):
            Wt = w.wrist_pose(p + R[:, 2] * H, R @ rz(math.radians(a)))
            e, pen, _ = asolve(ctx, "R", Wt, w.q(-1.0), trunk=True)
            row.append((round(e + 5 * pen, 1), a, round(float(Wt.p[2]), 2), round(math.degrees(math.asin(max(-1, min(1, float(Wt.R[2, 0]))))))))
        print("FTAKE (score, az, wrist z, forearm elev)", row, flush=True)
        if "BR_AZ" not in os.environ:
            # the scan's scores move by +-15 with the arm's start posture (60 / 180 swapped rank after the two-hand
            # lid stage: 61-70 vs 43-49; before: 56 vs 64) and the 180 take ends 19 cm short on another arm branch. The
            # scan is now a log only; the take yaw is set by geometry: the wrist beyond the handle as seen from the right
            # shoulder, BR_AZB deg toward the body midline (the validated take: 60 in the official brush frame).
            hp = p + R[:, 2] * H
            b0 = math.atan2(float(hp[1] - sh_[1]), float(hp[0] - sh_[0])) + math.radians(E("BR_AZB", 46))
            def _dev(a_):
                o = w.wrist_pose(hp, R @ rz(math.radians(a_))).p - hp
                return abs((math.atan2(float(o[1]), float(o[0])) - b0 + math.pi) % (2 * math.pi) - math.pi)
            az = min(range(0, 360, 30), key=_dev)
            print("FTAKE az", az, flush=True)
    Ro = R @ rz(math.radians(az))
    Wv = w.wrist_pose(p + R[:, 2] * H, Ro, back=w.standoff + E("BR_VB", 0.06))
    Ws = w.wrist_pose(p + R[:, 2] * H, Ro, back=w.standoff)
    _B.update(w=w, H=H, az=az, Ro=Ro)
    vz = np.array([0, 0, E("BR_VZ", 0.10)])   # 0.05 let the middle fingertip hit the handle top at 16 N on the way in; 0.10: 0 N
    return [(Wv.p + vz, ornt_of(Wv.R)), (Ws.p, ornt_of(Ws.R))]


def seat_knots(ctx):
    """Arm-only DELTAS from the corrected posture (the commanded targets carry the measured sag): IK of the standoff, 3 cm
    back (open) and the seat (q(0)); knots = commanded + (IK(knot) - IK(standoff)). Also the lift deltas (UP)."""
    from hoigenbench.skills.reach import commanded
    p, R = PL.obj_frame(ctx, "brush")
    w = _B["w"]
    Ro = R @ rz(math.radians(_B["az"]))
    W = lambda back: w.wrist_pose(p + R[:, 2] * _B["H"], Ro, back=back)  # noqa: E731
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); Wm = k.wrist("R")
    e0, _, q0 = asolve(ctx, "R", Pose(np.array(Wm.p), np.array(Wm.R)), w.q(-1.0), trunk=False)   # the MEASURED wrist: cmd - q0 = sag
    if FIST() and E("BR_FPOS", 1) > 0:                   # keep the MEASURED wrist orientation (the planned one is 9-20 deg out of reach, arm-only IK error 23-51); put the handle point H over the palm point
        Rm = np.array(Wm.R)
        ax = Rm.T @ R[:, 2]
        gm = math.degrees(math.atan2(float(ax[0]), float(ax[1])))
        if E("BR_FREG", 1) > 0:                          # re-plan the fist at the MEASURED crossing angle of the handle (planned 50, arrived 59; three fingers closed beside the handle)
            import fist as FI
            os.environ["BR_FG"] = str(round(float(np.clip(gm, E("BR_FGLO", 45), E("BR_FGHI", 60))), 1))
            FI._F.pop("f", None)
            w = _B["w"] = FI.get(ctx)
        print("SEATF measured gamma", round(gm, 1), "out of palm plane deg", round(math.degrees(math.asin(float(ax[2]))), 1), flush=True)
        a_l = w.X[1] + w.X[0] @ np.array([0.0, 0.0, _B["H"]])
        ph = p + R[:, 2] * _B["H"]
        W = lambda back: Pose(ph - Rm @ a_l - back * (Rm @ w.along) + np.array([0.0, 0.0, E("BR_FSAG", 0.0)]), Rm)  # noqa: E731
        ax = Rm.T @ R[:, 2]
        print("SEATF handle axis in the wrist frame", np.round(ax, 3).tolist(), "planned", np.round(w.X[0][:, 2], 3).tolist(), flush=True)
    print("SEATW standoff", np.round(W(w.standoff).p, 3).tolist(), "seat", np.round(W(0.0).p, 3).tolist(), "meas", np.round(Wm.p, 3).tolist(),
          "rot err deg", round(math.degrees(math.acos(max(-1, min(1, (np.trace(Wm.R.T @ W(w.standoff).R) - 1) / 2)))), 1), flush=True)
    c0 = commanded(ctx, list(q0))
    Q, q = [], q0
    for back in (0.03, 0.0):
        e, pen, q = asolve(ctx, "R", W(back), w.q(-1.0) if back > 0 else w.q(0.0), seed=q, trunk=False)
        Q.append({**{n: c0[n] + q[n] - q0[n] for n in q0}, **(w.q(-1.0) if back > 0 else w.q(0.0))})
        print("SEAT", back, round(e, 1), round(pen, 1), "ik0", round(e0, 1), flush=True)
    W0 = W(0.0)
    UP = []
    for dz in (0.06, E("BR_UP", 0.18)):
        e, pen, q = asolve(ctx, "R", type(W0)(W0.p + np.array([0, 0, dz]), W0.R), w.q(1.0), seed=q, trunk=False)
        UP.append({n: c0[n] + q[n] - q0[n] for n in q0}); print("UP", dz, round(e, 1), round(pen, 1), flush=True)
    _B.update(Q=Q, UP=UP)
    return Q


def seat2_knots(ctx):
    """Closed-loop seat. Move the wrist (measured orientation kept) by the measured offset of the handle point H from
    its planned place in the wrist frame (8 / 17 mm off after the open-loop seat)."""
    from hoigenbench.skills.reach import commanded
    p, R = PL.obj_frame(ctx, "brush")
    w = _B["w"]
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); Wm = k.wrist("R")
    Rm, pm = np.array(Wm.R), np.array(Wm.p)
    a_l = w.X[1] + w.X[0] @ np.array([0.0, 0.0, _B["H"]])
    a_m = Rm.T @ (p + R[:, 2] * _B["H"] - pm)
    d = Rm @ (a_m - a_l)
    n = float(np.linalg.norm(d))
    d = d * min(1.0, E("BR_FS2MAX", 0.03) / max(n, 1e-9)) * E("BR_FS2G", 1.0)
    e0, _, q0 = asolve(ctx, "R", Pose(pm, Rm), w.q(-1.0), trunk=False)
    e, pen, q = asolve(ctx, "R", Pose(pm + d, Rm), w.q(-1.0), seed=q0, trunk=False)
    c0 = commanded(ctx, list(q0))
    print("SEAT2 handle point in wrist frame", np.round(a_m, 3).tolist(), "planned", np.round(a_l, 3).tolist(), "move mm", np.round(1e3 * d, 1).tolist(), "ik", round(e, 1), flush=True)
    _B["UP"] = []
    qq = q
    for dz in (0.06, E("BR_UP", 0.18)):
        e, pen, qq = asolve(ctx, "R", Pose(pm + d + np.array([0, 0, dz]), Rm), w.q(1.0), seed=qq, trunk=False)
        _B["UP"].append({n_: c0[n_] + qq[n_] - q0[n_] for n_ in q0})
    return [{**{n_: c0[n_] + q[n_] - q0[n_] for n_ in q0}, **w.q(-1.0)}]


def wb_take_steps():
    from arcreach import PoseReach
    from _lib import finehand as FH
    S = []
    w0 = lambda: _B["w"]  # noqa: E731
    sg = ["brush_handle", "brush_disk", "brush_holder_base"]
    import scrub as SC
    S.append(("br_reach", SC.PrepReach("R", wb_take_knots, point=("RightHand", [0.0, 0.0, 0.0]), T_app=E("BR_TR", 3.0),
                                   hand_fn=lambda c: _B["w"].q(-1.0), scene_geoms=[g for g in sg if g], log=True, com_bias=0.0,
                                   stiff={"R_arm": 1.0}), "M"))
    S.append(("br_open", FH.JointPath("R", lambda c: [_B["w"].q(-1.0)], 0.5, name="br_open", claims=("R_hand",)), "Rh0", {"after": "br_reach"}))
    if FIST():
        import fist as FI
        eff = {f"R_{f}": 1.0 for f in ("thumb", "index", "middle", "ring", "little")}
        S.append(("br_seat", FH.JointPath("R", seat_knots, E("BR_TS2", 1.2), name="br_seat", hold_s=0.1, timeout_s=E("BR_TS2", 1.2) + 0.6,
                                          until=lambda c: FH.link_force(c, "R", "brush", palm=True) > E("BR_FPALM", 1.0)), "M", {"after": "br_open"}))
        for i_ in range(int(E("BR_FS2N", 2))):
            S.append((f"br_seat2{i_}", FH.JointPath("R", seat2_knots, E("BR_TS3", 0.6), name=f"br_seat2{i_}", hold_s=0.15), "M"))
        hc = FH.HandTo("R", {}, T=E("BR_FTCL", 0.7), efforts=eff, name="br_close")
        hc.q1 = lambda c: _B["w"].q(1.0)
        S.append(("br_close", hc, "M"))
        S.append(("br_grasp", FI.squeeze(), "M"))
        S.append(("br_hold", FI.Hold(), "Rh", {"after": "br_grasp"}))
        if E("SC_DBG", 0) > 0:
            S.append(("dbg_t", SC.Dbg(E("SC_DBG", 0.5), name="dbg_t"), "dbg", {"after": "br_grasp"}))
        S.append(("br_up", FH.JointPath("R", lambda c: [{**q, **c.blackboard["cylwrap"]["brush"]["q"]} for q in _B["UP"]], E("BR_TU", 1.8),
                                        name="br_up", claims=("R_arm",)), "M", {"after": "br_grasp"}))
        return S
    S.append(("br_seat", FH.JointPath("R", seat_knots, E("BR_TS2", 1.0), name="br_seat"), "M", {"after": "br_open"}))
    S.append(("br_grasp", CW.CylGrasp("R", "brush", lambda c: _B["w"], targets=dict(thumb=E("BR_FT", 8), index=4, middle=4, ring=4, little=2)), "M"))
    S.append(("br_hold", CW.CylHold("R", "brush"), "Rh", {"after": "br_grasp", "until": lambda c: c.blackboard.get("br_release", False)}))

    def up_knots(c):
        g = c.blackboard["cylwrap"]["brush"]["q"]
        return [{**q, **g} for q in _B["UP"]]
    S.append(("br_up", FH.JointPath("R", up_knots, E("BR_TU", 1.8), name="br_up", claims=("R_arm",)), "M", {"after": "br_grasp"}))
    return S


def fist_probe(ctx):
    """Dev (BR_FPROBE=1; plan time only): _lib/toolfist on the brush handle with the thumb toward the HEAD (handle
    running down out of the radial side, forearm above the hand): which digits meet the handle per gamma, and the arm +
    trunk IK error of the USE pose (brush vertical, head on four bowl-wall points) over the yaw about the handle."""
    from _lib import toolfist as TF
    import scrub as SC
    p, R = PL.obj_frame(ctx, "brush")
    c, cw, cn = SC.bowl(ctx)
    H = E("BR_H", 0.44)
    pts = {j: 0.5 * (cw[12 * 1 + j] + cw[12 * 2 + j]) + 0.04 * cn[12 * 1 + j] for j in (0, 3, 6, 9)}
    gams = [float(v) for v in os.environ.get("BR_FGAMS", "30,45,60").split(",")]
    pcs = [float(v) for v in os.environ.get("BR_FPCS", "0.080,0.068").split(",")]
    for gam in gams:
        for pc in [(v, E("BR_FPCU", 0.010)) for v in pcs]:
            tf = TF.ToolFist(ctx, "R", "brush", "brush_handle", tip=(0, 0, -1), palm=(1, 0, 0), extra=("brush_disk",), gamma=gam, pc=pc, station=0.0)
            tf.station = float(tf.hc[2] - H)
            X = tf.X()
            qf, rep = tf.close(X)
            try:
                rth = tf.thumb_to(qf, X, phi=E("BR_PHI", 150), s_rng=(-0.02, 0.06))
            except Exception as ex:                                  # noqa: BLE001
                rth = repr(ex)
            print("FIST gam", gam, "pc", pc, "handle half", round(tf.half, 3), "station", round(tf.station, 3), "rep", str(rep)[:500], "thumb", str(rth)[:200], flush=True)
            for j, hp in pts.items():
                row = []
                for az in range(0, 360, 15):
                    Rt = rz(math.radians(az))
                    G = TF.ToolFist.wrist_for(X, hp, Rt)
                    e, pen, q = asolve(ctx, "R", G, qf, trunk=True)
                    row.append((az, round(e), round(math.degrees(math.asin(max(-1, min(1, float(G.R[2, 0])))))), round(G.p[2], 2)))
                b = min(row, key=lambda r: r[1])
                print("  USE cell", j, "head", np.round(hp, 3).tolist(), "best (az, err, forearm elev deg, wrist z)", b, "ok az", [r[0] for r in row if r[1] <= 8], flush=True)
