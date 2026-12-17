"""split_pill (task v4: cutter [0.03, 0.15], tablet [0.12, 0.14]; the v3 chain, stages C and E rebuilt),
stageplan chain, right hand only.
A open the lid (thumb-index side pinch on the lid's front sides, the wrist translated along the pinch points' arc about
  the MEASURED hinge; the lid pivots between the tips; parked at ~80 deg where the hinge friction holds it),
B pick the tablet (flatpick side tip pinch with TipShape1, 35 deg lean, two closed-loop tip corrections),
C carry over the V-slot keeping the tablet FLAT (the carry attitude turned about world z only, so the score lies along
  the blade), closed-loop to the slot centre (biased toward the V apex), lower until it rests, open the tips, rise,
D close the lid (the same side pinch, arc down to ~15 deg, let go: it drops onto the tablet),
E press the lid's front with the palm heel (palmpress.PalmPress, thumb in the palm plane, force-limited) until the halves
  fold (felt snap),
F home. Every pose from scene constants, the measured lid angle / tablet pose, and IK. Knobs: env SPQ_* (dev only).
2026-12-04 (95.36): D's pinch pose turned by skew_fix (the closed pinch line measured at
the A arc's start, rotated onto the hinge axis: the tips stay mid-thickness on the lid while it turns between them) and its
IK seeded from the A arc's bent-elbow knot (an earlier version ran the D arc with the elbow at 4-8 deg for 4.5 s); the press hand
rolled 10 deg thumb-side up (pronation 74 -> <= 70.6) with the reserve elbow >= 33 deg (lean 12, elbow >= 38 in the press).
Tried and left off: A reach as SP.Move (armplan; the B / C chain then took a straighter branch, C elbow 18 deg for 3.9 s),
a clavicle-forward IK pull in C (SPQ_CW: shrug 13 deg, or the set-down 1.9 mm off and no split), E_up / F_back
as SP.Move (the hand stopped short of home)."""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # tip1.py, gate_pick.py live beside the plan
from _lib import flatpick as FK  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from _lib import stageplan as SP  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import seatlean as SL  # noqa: E402
from _lib import press_turn as PT  # noqa: E402
from tip1 import TipShape1  # noqa: E402
FK.TipShape = TipShape1
_dims0 = FK.dims


def _dims(ctx, obj):
    """The tablet's pinch line along world y (thumb near, index far), whatever its yaw: with the tablet turned -20 deg
    (score parallel to the blade) the tips land on the solid rim ~20 deg off the score's notch ends (tips at the
    notch ends turned it 22 deg in the pinch)."""
    out = list(_dims0(ctx, obj))
    if obj == "pill":
        out[1], out[2] = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    return tuple(out)


FK.dims = _dims
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))
UP = np.array([0.0, 0.0, 1.0])
D2R = math.radians
SIDE = "R"
LID = "cutter_lid"
# pinned knobs (dev values; env overrides for dev only)
LID_A = E("SPQ_LA", 0.0645)        # m: pinch point along the lid from the hinge (7.5 mm short of the front end)
LID_OPEN = E("SPQ_LOPEN", 100.0)   # deg: lid let go here, past vertical: it falls back onto its 110 deg stop (at 79 deg it
#   leaned over the slot and the thumb base hit it, 10 N, during the set-down)
LID_DOWN = E("SPQ_LDOWN", 15.0)    # deg: let the lid go here on the way down
LID_PRE_N = E("SPQ_LPRE", 0.12)    # N per tip: lid pinch touch
LID_LEAN = E("SPQ_LLEAN", 35.0)
PILL_LEAN = E("SPQ_LEAN", 35.0)
PRESS_FSET, PRESS_FMAX = E("SPQ_FSET", 34.0), E("SPQ_FMAX", 39.0)
PRESS_TILT = E("SPQ_PT", 35.0)    # deg: fingers up; at 35 the thenar pad meets the lid first (at 20 the
#   finger / thumb tips do and landed mid-lid, lever 0.87)
PRESS_HEAD = (0.0, 1.0, 0.0)
PRESS_ELMIN = E("SPQ_PELMIN", 33.0)  # deg: least elbow flexion at the reserve pose (8: lean 8 kept, the elbow reached 25 deg in
#   the press for 1.1 s with roll 10; 33 picks lean 12, elbow >= 38)
PRESS_ROLL = E("SPQ_PROLL", 10.0)   # deg about the finger axis (+: thumb side up, palm turned toward the midline): roll 0 held
#   the forearm at 70-74 deg pronation for 8 s; 10: <= 70.6; 18: another heel patch, elbow straight
PRESS_LEANS = tuple(float(v) for v in os.environ.get("SPQ_PLEANS", "8,12,16").split(","))   # deg (lean 5: the arm pushed
#   forward along itself and the cutter tipped over its far edge 22 deg)
PRESS_RES = E("SPQ_PRES", 0.04)     # m: the heel must also solve this far under the press point (no table keep-out):
#   room for the commanded heel to run past the lid (the arm gives ~0.5 N/mm of position error; upright the
#   commanded elbow locked straight and the press stalled at 11 N)
PRESS_BACK = E("SPQ_PBK", 0.25)    # drive direction: down + this x the cutter's -x (toward the hinge): the arm's push
#   had a forward share and tipped the cutter over its front edge 11-27 deg before the split
PRESS_XL = E("SPQ_PXL", 0.020)     # m: press point along the lid (cutter frame x; the lid front end is at 0.0375; the heel
#   lands ~7 mm in front of it)
PLACE_Z = E("SPQ_PZ", 0.0005)      # m: tablet bottom over the base top at the release
PLACE_BIAS = E("SPQ_PB", -0.0003)  # m: target offset toward the V apex (cutter frame +x; > 0 lands on the V walls)


def C(ctx):
    return ctx.info["constants"]["objects"]


def cut(ctx):
    o = ctx.scene.obj("cutter")
    return C(ctx)["cutter"], np.asarray(o.pos, float), np.asarray(o.R, float)


def lid_q(ctx):
    return float(ctx.obs["extra"]["cutter_lid_q"])


def lid_point(ctx, a, y, c, q):
    """World point of the lid at local (a along from the hinge, y, c above the hinge line), lid angle q (rad)."""
    Cc, P, R = cut(ctx)
    h = np.asarray(Cc["lid"]["hinge_local"], float)
    loc = h + np.array([a * math.cos(q) - c * math.sin(q), y, a * math.sin(q) + c * math.cos(q)])
    return P + R @ loc


def lid_pinch_c(ctx, q):
    lt = float(C(ctx)["cutter"]["size"][2]) - float(C(ctx)["cutter"]["lid"]["hinge_local"][2])
    return lid_point(ctx, LID_A, 0.0, 0.5 * lt, q)


def ko(ctx):
    return FH.keep_outs(ctx, SIDE, finger_table_m=0.0)


def wrist_cmd(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist(SIDE)
    k.sync(ctx.obs["mj_qpos"])
    return Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())


def hold_q(ctx):
    return commanded(ctx, FH.hand_names(ctx.info, SIDE))


def knots_to(ctx, poses, hq, seed=None, **kw):
    ch = FH.chain(ctx, SIDE, poses, [hq] * len(poses), ko(ctx), seed=seed, **kw)
    print("KNOTS", [round(1e3 * float(c[1].pos_err_m), 1) for c in ch], flush=True)
    return [c[0] for c in ch]


# ---------------- A / D: the lid side pinch ----------------
def lid_shape(ctx):
    w = float(C(ctx)["cutter"]["size"][1])
    return TipShape1.of(ctx, SIDE, w, LID_LEAN)


def lid_pose0(ctx):
    """The pinch wrist pose at lid angle 0: tip-sphere centres at the lid's mid height on its side faces, thumb on the
    near (-y) face; pitch scanned for the lowest IK error (plan-time, from constants)."""
    bb = ctx.blackboard
    if "spq_lid0" not in bb:
        sh = lid_shape(ctx)
        _, _, R = cut(ctx)
        c = lid_pinch_c(ctx, 0.0)
        r = 0.5 * (sh.r["thumb"] + sh.r["index"])
        best = None
        for pt in (0.0, 12.0, -12.0, 24.0):
            pose = sh.wrist(c[:2], float(c[2]) - r, R[:, 1], 0.0, pt)
            sol = FH.solve(ctx, SIDE, pose, sh.q(sh.w + sh.open_m), ko(ctx), restarts=True)
            s = PS.score(ctx, SIDE, sol)
            print(f"LIDPOSE pitch {pt}: err {s['err_mm']:.1f} margin {s['margin_deg']}", flush=True)
            if best is None or s["err_mm"] < best[1] - 0.3:
                best = (pose, s["err_mm"], pt)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        bb["spq_lid0"] = best[0]
    return bb["spq_lid0"]


def lid_pose_at(ctx, q):
    P0 = lid_pose0(ctx)
    return Pose(P0.p + (lid_pinch_c(ctx, q) - lid_pinch_c(ctx, 0.0)), P0.R)


def tips(ctx, sh):
    """Measured thumb / index tip-sphere centres (world)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    pts = {}
    for dg in ("thumb", "index"):
        g, bid, r, hl = sh._g[dg]
        p = np.asarray(k.d.geom_xpos[g], float); zz = np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2]
        ax = zz if float((p - np.asarray(k.d.xpos[bid], float)) @ zz) > 0 else -zz
        pts[dg] = p + hl * ax
    return pts


def lid_correct(ctx):
    """Closed-loop knot before closing on the lid: the measured tip midpoint onto the lid pinch centre (along the lid
    and in height; across it the tips straddle the lid, so only the midpoint's offset counts)."""
    pts = tips(ctx, lid_shape(ctx))
    mid = 0.5 * (pts["thumb"] + pts["index"])
    err = np.clip(lid_pinch_c(ctx, lid_q(ctx)) - mid, -0.012, 0.012)
    W = wrist_cmd(ctx)
    print(f"LIDCORR t {ctx.t:.2f} err_mm {np.round(1e3 * err, 1).tolist()}", flush=True)
    return knots_to(ctx, [Pose(W.p + err, W.R)], commanded(ctx, FH.hand_names(ctx.info, SIDE)))


def lid_touch(ctx):
    F = SQ.pad_forces(ctx, SIDE, LID, ("thumb", "index"))
    return F["thumb"] >= LID_PRE_N and F["index"] >= LID_PRE_N


LID_PRE_D = E("SPQ_LPRED", 0.4)    # N per tip for the closing pinch (0.12 N: 0.1-0.4 N during the arc, the tips slipped
#   off the lid at 92 deg on the bent-elbow branch)


def lid_touch_d(ctx):
    F = SQ.pad_forces(ctx, SIDE, LID, ("thumb", "index"))
    return F["thumb"] >= LID_PRE_D and F["index"] >= LID_PRE_D


def lid_open_q(ctx):
    sh = lid_shape(ctx)
    return sh.q(sh.w + sh.open_m)


def lid_close_q(ctx):
    sh = lid_shape(ctx)
    return sh.q(sh.w - sh.over_m)


def A_reach_goals(ctx):
    """SP.Move goals of the opening reach (armplan: a blended, collision-checked path out from under the table)."""
    P = lid_pose_at(ctx, 0.0)
    gs = [Pose(P.p + E("SPQ_PREZ", 0.06) * UP, P.R), P]
    if os.environ.get("SPQ_AMOVE") == "2":
        ye = min(float(p[1]) for p in ctx.info["constants"]["table"]["polygon"])
        gs.insert(0, Pose(np.array([P.p[0] + E("SPQ_VIAX", 0.06), ye + E("SPQ_VIAY", -0.12), P.p[2] + E("SPQ_VIAZ", 0.12)]), P.R))
    return gs


def A_reach_knots(ctx):
    P = lid_pose_at(ctx, 0.0)
    ye = min(float(p[1]) for p in ctx.info["constants"]["table"]["polygon"])
    via = Pose(np.array([P.p[0] + E("SPQ_VIAX", 0.06), ye + E("SPQ_VIAY", -0.12), P.p[2] + E("SPQ_VIAZ", 0.12)]), P.R)
    pre = Pose(P.p + E("SPQ_PREZ", 0.06) * UP, P.R)
    return knots_to(ctx, [via, pre, P], lid_open_q(ctx))


def record_skew(ctx):
    """The closed lid pinch's measured thumb -> index line (world) at the A arc's start (lid 0 deg). The lid pose's
    wrist orientation leaves it 7 deg off the hinge axis (at 99 deg the tips sat on the lid's top / bottom
    edges, thumb z 6-8 mm, index -0.6..0.4 mm of a 6 mm lid, and slipped off as the lid turned between them)."""
    pts = tips(ctx, lid_shape(ctx))
    ctx.blackboard["spq_skew_u"] = FH.unit(pts["index"] - pts["thumb"])
    _, _, R = cut(ctx)
    print(f"SKEW t {ctx.t:.2f} u {np.round(ctx.blackboard['spq_skew_u'], 3).tolist()} hinge {np.round(R[:, 1], 3).tolist()} "
          f"off {math.degrees(math.acos(min(1.0, float(ctx.blackboard['spq_skew_u'] @ R[:, 1])))):.1f} deg", flush=True)


def skew_fix(ctx):
    """Rotation that turns the recorded pinch line onto the hinge axis (identity if not recorded or SPQ_NOSKEW)."""
    u = ctx.blackboard.get("spq_skew_u")
    if u is None or os.environ.get("SPQ_NOSKEW"):
        return np.eye(3)
    _, _, R = cut(ctx)
    h = R[:, 1] * (1.0 if float(u @ R[:, 1]) >= 0 else -1.0)
    ax = np.cross(u, h)
    s = float(np.linalg.norm(ax))
    if s < 1e-6:
        return np.eye(3)
    return FH.rot_about(ax / s, math.atan2(s, float(u @ h)))


def arc_knots(q0_deg, q1_deg, n=6, store=None, skew=False):
    def f(ctx):
        if skew:
            record_skew(ctx)
        W = wrist_cmd(ctx)
        q0 = lid_q(ctx) if q0_deg is None else D2R(q0_deg)
        base = lid_pinch_c(ctx, q0)
        poses = [Pose(W.p + (lid_pinch_c(ctx, D2R(q)) - base), W.R) for q in np.linspace(math.degrees(q0), q1_deg, n + 1)[1:]]
        ks = knots_to(ctx, poses, hold_q(ctx))
        if store:
            ctx.blackboard[store] = dict(ks[-1])
        return ks
    return f


def rel_knots(dv, n=2):
    def f(ctx):
        W = wrist_cmd(ctx)
        d = np.asarray(dv(ctx) if callable(dv) else dv, float)
        return knots_to(ctx, [Pose(W.p + d * (i + 1) / n, W.R) for i in range(n)], hold_q(ctx))
    return f


def back_knots(ctx):
    """Over the table's near edge toward the body before home (home from over the table caught the fingertips under the
    table's edge, 46 N, and the wrist stopped 63 mm short)."""
    W = wrist_cmd(ctx)
    ye = min(float(p[1]) for p in ctx.info["constants"]["table"]["polygon"])
    return knots_to(ctx, [Pose(np.array([W.p[0], ye - 0.20, max(float(W.p[2]), float(ctx.info["constants"]["table"]["z_top"]) + 0.06)]), W.R)],
                    hold_q(ctx))


def D_reach_knots(ctx):
    """The pinch pose at the measured lid angle, its orientation turned by skew_fix about the pinch centre (the tips then
    straddle the lid along the hinge axis and stay mid-thickness while the lid turns between them). IK seeded from the A
    arc's last knot: the bent-elbow branch (from the post-C command the chain ran the D arc with the elbow at 4-8 deg and
    the clavicle retracted 10-15 deg; seeded, the tips slipped off because of the skew)."""
    q = lid_q(ctx)
    P = lid_pose_at(ctx, q)
    Rf = skew_fix(ctx)
    c = lid_pinch_c(ctx, q)
    P = Pose(c + Rf @ (P.p - c), Rf @ P.R)
    W = wrist_cmd(ctx)
    pre = Pose(P.p + 0.05 * UP + np.array([0.02, 0.0, 0.0]), P.R)
    return knots_to(ctx, [Pose(0.5 * (W.p + pre.p) + 0.02 * UP, P.R), pre, P], lid_open_q(ctx),
                    seed=None if os.environ.get("SPQ_NODSEED") else ctx.blackboard.get("spq_qA_open"))


# ---------------- B / C: the tablet ----------------
def slot_target(ctx):
    Cc, P, R = cut(ctx)
    s = Cc["slot"]
    return P + R @ np.asarray(s["centre_local"], float), R


ROT_MIN, ROT_MAX = E("SPQ_RMIN", -25.0), E("SPQ_RMAX", -10.0)   # deg: the pinch line's turn from world y at the slot
#   (plan-time IK of the held-tablet pose at the slot: -10 0.3 mm, -20 0.1 mm, 0 4.2 mm, -30 3.5 mm)


def pinch_rot(ctx):
    pts = tips(ctx, ctx.blackboard["flatpick_R_pill"]["shape"])
    u = pts["index"] - pts["thumb"]
    return math.degrees(math.atan2(-u[0], u[1]))          # CCW from world y


def score_to_blade(ctx):
    o = ctx.scene.obj("pill")
    sa = np.asarray(o.R, float)[:, 1]
    _, Rc = slot_target(ctx)
    ba = Rc[:, 1]
    yaw = math.atan2(sa[0] * ba[1] - sa[1] * ba[0], sa[0] * ba[0] + sa[1] * ba[1])
    if abs(yaw) > math.pi / 2:
        yaw -= math.copysign(math.pi, yaw)
    return math.degrees(yaw)


def slot_goal(ctx, dz):
    tgt, Rc = slot_target(ctx)
    return tgt + Rc @ np.array([PLACE_BIAS, 0.0, 0.0]) + np.array([0.0, 0.0, dz]), Rc


def place_pose(ctx, dz):
    """Wrist goal that brings the held tablet (its MEASURED pose in the wrist frame) to dz over the slot centre with the
    carry attitude turned about world z only (the tablet stays as flat as it is carried; the earlier re-planned side-pinch
    attitude tilted it 40 deg and it fell 3.6 mm and slid 2.4 mm on release). The turn lines the score up with the
    blade; turns within +-10 deg of that are tried for IK."""
    bb = ctx.blackboard
    o = ctx.scene.obj("pill")
    p = np.asarray(o.pos, float)
    goal, Rc = slot_goal(ctx, dz)
    W = wrist_cmd(ctx)
    p_w = W.R.T @ (p - W.p)
    yaw0 = score_to_blade(ctx)
    pts = tips(ctx, bb["flatpick_R_pill"]["shape"])
    ax = FH.unit(pts["index"] - pts["thumb"])
    best = None
    for tl in (0.0, 6.0, -6.0, 12.0, -12.0):
        for dy in (0.0, -4.0, 4.0, -8.0, 8.0):
            Rw = FH.rot_about(UP, D2R(yaw0 + dy)) @ FH.rot_about(ax, D2R(tl)) @ W.R
            P = Pose(goal - Rw @ p_w, Rw)
            sol = FH.solve(ctx, SIDE, P, hold_q(ctx), ko(ctx), restarts=True)
            err = 1e3 * float(sol.pos_err_m)
            cost = err + 0.3 * abs(dy) + 0.15 * abs(tl)
            if best is None or cost < best[0]:
                best = (cost, P, dy, err, tl)
            if err < 1.0 and dy == 0.0:
                break
        if best[3] < 1.0:
            break
    ctx.kin.sync(ctx.obs["mj_qpos"])
    tilt = math.degrees(math.acos(min(1.0, float(np.asarray(o.R, float)[2, 2]))))
    print(f"PLACEPOSE t {ctx.t:.2f} dz {1e3 * dz:.1f} yaw {yaw0:.1f}+{best[2]} turn {best[4]} ik {best[3]:.1f} mm tablet tilt {tilt:.1f} "
          f"pill_err_mm {np.round(1e3 * (Rc.T @ (p - goal)), 1).tolist()}", flush=True)
    bb["spq_place_R"] = best[1].R
    return best[1]


def c_kw():
    """IK pull of the clavicle forward during the set-down (dev knob SPQ_CPROT deg, SPQ_CW weight; off by default)."""
    if not os.environ.get("SPQ_CW"):
        return {}
    q, w = {f"{SIDE}_clav_prot": D2R(E("SPQ_CPROT", 10.0))}, {f"{SIDE}_clav_prot": E("SPQ_CW", 1.0)}
    if os.environ.get("SPQ_CEW"):
        q[f"{SIDE}_clav_elev"], w[f"{SIDE}_clav_elev"] = D2R(E("SPQ_CELEV", 4.0)), E("SPQ_CEW", 1.0)
    return dict(q_cont=q, w_cont=w)


def place_knots(dz, turn=True):
    """turn: plan the attitude (place_pose) and go via 3 cm over it; else keep the attitude and fix the measured
    tablet-to-slot error (closed loop)."""
    def f(ctx):
        if turn:
            P = place_pose(ctx, dz)
            return knots_to(ctx, [Pose(P.p + 0.03 * UP, P.R), P], hold_q(ctx), **c_kw())
        o = ctx.scene.obj("pill")
        p = np.asarray(o.pos, float)
        goal, Rc = slot_goal(ctx, dz)
        W = wrist_cmd(ctx)
        err = goal - p
        print(f"PLACE t {ctx.t:.2f} dz {1e3 * dz:.1f} err_mm(cutter) {np.round(1e3 * (Rc.T @ -err), 1).tolist()} score-blade {score_to_blade(ctx):.1f}", flush=True)
        return knots_to(ctx, [Pose(W.p + err, W.R)], hold_q(ctx), **c_kw())
    return f


def pill_open_q(ctx):
    sh = ctx.blackboard["flatpick_R_pill"]["shape"]
    return sh.q(sh.w + 0.012)


def in_slot(ctx):
    o = ctx.scene.obj("pill")
    tgt, Rc = slot_target(ctx)
    d = Rc.T @ (np.asarray(o.pos, float) - tgt)
    sa = np.asarray(o.R, float)[:, 1]
    ang = math.degrees(math.acos(min(1.0, abs(float(sa @ Rc[:, 1])))))
    ok = abs(d[0]) <= 0.003 and abs(d[1]) <= 0.004 and ang <= 20
    return ok, f"slot d_mm {np.round(1e3 * d, 1).tolist()} score {ang:.1f} deg"


# ---------------- E: the press ----------------
def press_point(ctx):
    Cc, P, R = cut(ctx)
    pl = np.asarray(Cc["lid"]["press_local_closed"], float).copy()
    pl[0] = PRESS_XL
    return P + R @ pl


def press_hand_q():
    hq = PM.flat_q(SIDE)
    hq[f"{SIDE}_thumb_cmc_abd"] = -0.15          # the thumb in the palm plane (flat_q's thumb hangs 23-36 mm low)
    return hq


def press_plan(ctx):
    """The palm-heel press pose with the smallest seated lean (PRESS_LEANS) for which the heel reaches the lid's front
    `gap` over it AND PRESS_RES under it with the elbow bent; IK seeded from the start posture (seeded from the post-D
    command the IK took a straight-elbow branch)."""
    bb = ctx.blackboard
    if "spq_pplan" not in bb:
        pp, hq = press_point(ctx), press_hand_q()
        ko_nt = FH.keep_outs(ctx, SIDE, cross_body=False, table=False)
        best = None
        for deg in PRESS_LEANS:
            tg = SL.lean_targets(ctx, deg) if deg > 0 else None
            for sd in (bb.get("spq_q0"), None):
                b = PM.plan_contact(ctx, SIDE, pp, hand_q=hq, heading=PRESS_HEAD, yaws=(0, 15, -15), tilts=(PRESS_TILT,), rolls=(PRESS_ROLL,), gap=0.03,
                                    assume=tg, seed=sd)
                bd = PM.plan(ctx, SIDE, pp - PRESS_RES * UP, hand_q=hq, heading=PRESS_HEAD, yaws=(b["yaw"],), tilt=PRESS_TILT,
                             gap=0.0, assume=tg, seed=b["q"], ko=ko_nt)
                el, eld = (math.degrees(x["q"].get(f"{SIDE}_elbow_flex", 0.0)) for x in (b, bd))
                ok = b["err"] < 0.003 and bd["err"] < 0.003 and eld >= PRESS_ELMIN
                print(f"PRESSPLAN roll {PRESS_ROLL} lean {deg} seed {'q0' if sd else 'cmd'} err_mm {1e3 * b['err']:.1f} yaw {b['yaw']} elbow {el:.0f} heel {np.round(1e3 * b['heel'], 0).tolist()} "
                      f"| reserve {1e3 * PRESS_RES:.0f} mm err {1e3 * bd['err']:.1f} elbow {eld:.0f} ok {ok}", flush=True)
                key = (not ok, deg, b["err"] + bd["err"])
                if best is None or key < best[0]:
                    best = (key, b, deg)
                if ok:
                    break
            if best[0][0] is False:
                break
        bb["spq_pplan"], bb["spq_plean"] = best[1], best[2]
    return bb["spq_pplan"]


class PalmPressBB(PM.PalmPress):
    """PalmPress whose driven point is the planned contact patch (plan_contact's "heel", read at the step start)."""

    def start(self, ctx):
        h = (ctx.blackboard.get("spq_pplan") or {}).get("heel")
        if h is not None:
            self.heel = np.asarray(h, float)
        _, _, R = cut(ctx)
        self.nrm = FH.unit(UP + PRESS_BACK * R[:, 0])
        super().start(ctx)


def press_lean_deg(ctx):
    press_plan(ctx)
    return ctx.blackboard["spq_plean"]


def split_felt(ctx):
    """The halves have folded (a person feels the snap and the lid give): score joint opened > 5 deg for 0.1 s."""
    bb = ctx.blackboard
    if float(ctx.obs["extra"].get("pill_score_x", 0.0)) < D2R(5.0):
        bb["spq_split_t0"] = None
        return False
    if bb.get("spq_split_t0") is None:
        bb["spq_split_t0"] = ctx.t
    return ctx.t - bb["spq_split_t0"] >= 0.1


class Mon(Skill):
    name = "mon"

    def __init__(self, T=40.0):
        self.T, self.last, self.claims, self.timeout_s = T, -1.0, (), T + 5

    def start(self, ctx):
        self.t0 = ctx.t
        ctx.blackboard["spq_q0"] = commanded(ctx, FH.arm_names(ctx.info, SIDE))   # IK seed for the press

    def step(self, ctx):
        if os.environ.get("SPQ_LIDMON") and "spq_lid0" in ctx.blackboard and ctx.t - getattr(self, "lastl", -1) >= 0.1:
            self.lastl = ctx.t
            Cc, P, R = cut(ctx)
            q = lid_q(ctx)
            h = P + R @ np.asarray(Cc["lid"]["hinge_local"], float)
            Rl = R @ FH.rot_about(np.array([0, -1.0, 0]), q)
            pts = tips(ctx, lid_shape(ctx))
            loc = {d: np.round(1e3 * (Rl.T @ (v - h)), 1).tolist() for d, v in pts.items()}
            print(f"LIDMON t {ctx.t:.2f} q {math.degrees(q):.1f} tips_lid {loc} F {SQ.pad_forces(ctx, SIDE, LID, ('thumb', 'index'))}", flush=True)
        if os.environ.get("SPQ_PDBG") and ctx.blackboard.get("stage", {}).get("stage") == "E" and ctx.t - getattr(self, "lastp", -1) >= 0.2:
            self.lastp = ctx.t
            Wc = wrist_cmd(ctx)
            ctx.kin.sync(ctx.obs["mj_qpos"]); ctx.kin._fk(); Wm = ctx.kin.wrist(SIDE)
            from hoigenbench.skills.reach import commanded as _cm
            qn = [f"{SIDE}_{j}" for j in ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "wrist_flex", "wrist_dev")]
            qc = _cm(ctx, [n for n in qn if n in ctx.cmd.targets])
            qm = {n: float(ctx.obs["mj_qpos"][ctx.kin.qadr[n]]) if hasattr(ctx.kin, "qadr") else None for n in qc}
            print(f"PDBG t {ctx.t:.2f} Wcmd {np.round(1e3 * Wc.p, 0).tolist()} Wmeas {np.round(1e3 * np.asarray(Wm.p), 0).tolist()} "
                  f"qcmd {dict((k[2:], round(math.degrees(v))) for k, v in qc.items())} lidF {FH.link_force(ctx, SIDE, LID):.2f}", flush=True)
        if ctx.t - self.last >= 0.5:
            self.last = ctx.t
            o = ctx.scene.obj("pill")
            ex = ctx.obs["extra"]
            print(f"MON t {ctx.t:.2f} lid {math.degrees(lid_q(ctx)):.1f} pill {np.round(1e3 * np.asarray(o.pos), 1).tolist()} "
                  f"score {math.degrees(float(ex.get('pill_score_x', 0))):.1f} lidF {FH.link_force(ctx, SIDE, LID):.2f} "
                  f"pillF {FH.link_force(ctx, SIDE, 'pill'):.2f} stage {ctx.blackboard.get('stage')}", flush=True)
        return Status.RUNNING if ctx.t - self.t0 < self.T else Status.DONE


def tb(fn):
    def w(ctx):
        try:
            return fn(ctx)
        except Exception:
            import traceback; traceback.print_exc(); raise
    return w


def J(name, knots, T, **kw):
    knots = tb(knots)
    return SP.Raw(Step(name, FH.JointPath(SIDE, knots, T=T, name=name, **kw), lane=SIDE, after=SP.AUTO))


def H(name, q_fn, T, **kw):
    q_fn = tb(q_fn)
    return SP.Raw(Step(name, FK.LazyHandTo(SIDE, q_fn, T=T, name=name, **kw), lane=SIDE, after=SP.AUTO))


def stages(info, ctx):
    eff = {f"{SIDE}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    lid_deg = lambda c: math.degrees(lid_q(c))
    # B: the pick (flatpick + two tip corrections), carry to over the slot
    c = ctx.info["constants"]["objects"]["pill"]
    r, Hh = 0.5 * float(c["diameter"]), float(c["height"])
    c.setdefault("aabb", [[-r, -r, 0.0], [r, r, Hh]])
    import gate_pick as GP
    os.environ.setdefault("SP_CLR", "0.0015")  # read by gate_pick.tip_correct
    pk, key = FK.side_pinch_steps(SIDE, "pill", target_N=1.5, lift=0.03, hold_s=0.2, carry=(0.0, 0.0, 0.02), clear=E("SP_CLR", 0.0015),
                                  lean_deg=PILL_LEAN, pre_N=0.3, via_back=-0.12, T_reach=2.0, end_hold_s=0.1)
    corr = [Step(f"B_corr{i}", FH.JointPath(SIDE, GP.tip_correct, T=0.5, name=f"B_corr{i}"), lane=SIDE, after=SP.AUTO) for i in range(2)]
    pk = [pk[0], *corr, *pk[1:]]
    for s in pk:
        s.after = SP.AUTO
    return [
        SP.Stage("A", [SP.Move("A_reach", SIDE, goals=tb(A_reach_goals), hand_q=lid_open_q, T=E("SPQ_ART", 2.2) if os.environ.get("SPQ_ART") else None)
                       if os.environ.get("SPQ_AMOVE") else J("A_reach", A_reach_knots, E("SPQ_ART", 2.2)), J("A_corr0", lid_correct, 0.4), J("A_corr1", lid_correct, 0.4),
                       H("A_close", lid_close_q, 0.8, efforts=eff, until=lid_touch),
                       J("A_arc", arc_knots(0.0, LID_OPEN + 4.0, n=10, store="spq_qA_open", skew=True), E("SPQ_AT", 4.0)),
                       H("A_open", lid_open_q, 0.4),
                       J("A_up", rel_knots(np.array([0.04, -0.02, 0.04])), 0.6)],
                 exit=lambda c: (lid_deg(c) >= 62.0, f"lid {lid_deg(c):.1f} deg"), events=("E1", "E2")),
        SP.Stage("B", [SP.Raw(s) for s in pk],
                 exit=lambda c: (float(c.scene.obj("pill").pos[2]) > float(c.info["constants"]["table"]["z_top"]) + 0.015,
                                 f"pill z {float(c.scene.obj('pill').pos[2]):.3f}"), events=("E3", "E4")),
        SP.Stage("C", [J("C_align", place_knots(0.008), 1.8), J("C_corr", place_knots(0.006, turn=False), 0.4),
                       J("C_lower", place_knots(PLACE_Z, turn=False), 0.5),
                       H("C_open", pill_open_q, 0.5),
                       J("C_up", rel_knots(np.array([0.02, 0.0, 0.05])), 0.6)],
                 exit=in_slot, events=("E5",)),
        # (tried: one lean from C_up through the press: the reaching hand knocked the lid back onto its 110 deg stop
        # and the closing pinch lost it; seeding D from the A arc's bent-elbow knot: the pinch slipped at 92 deg)
        SP.Stage("D", [J("D_reach", D_reach_knots, 1.4), J("D_corr0", lid_correct, 0.4), J("D_corr1", lid_correct, 0.4),
                       H("D_close", lid_close_q, 0.8, efforts=eff, until=lid_touch),
                       J("D_arc", arc_knots(None, LID_DOWN, n=6), E("SPQ_DAT", 1.6)),
                       H("D_open", lid_open_q, 0.3),
                       J("D_up", rel_knots(np.array([0.03, 0.0, 0.04])), 0.5)],
                 exit=lambda c: (lid_deg(c) <= 15.0, f"lid {lid_deg(c):.1f} deg"), events=("E6",)),
        SP.Stage("E", [SP.Raw(Step("E_lean", SL.SeatedLean(press_lean_deg, T=1.0, until=lambda c: bool(c.blackboard.get("spq_pressed")),
                                                             back=True, T_back=1.2), lane="T", after="D_up")),
                       # the reach starts once the lean is mostly done (concurrent, T 1.0: the hand dropped through the
                       # via at 1.2 m/s and hit the lid, the tablet split by impact)
                       SP.Raw(Step("E_wait", PT.Wait(E("SPQ_EW", 0.8)), lane=SIDE, after=SP.AUTO)),
                       SP.Raw(Step("E_preach", JP.JointPathReach(SIDE, PM.reach_target(press_plan), T=E("SPQ_ERT", 1.5),
                                                                   vias=((0.0, -0.02, 0.10),), pre=(0.0, -0.02, 0.04)),
                                   lane=SIDE, after=SP.AUTO)),
                       SP.Raw(Step("E_press", PalmPressBB(SIDE, press_point, (LID,), split_felt, hand_q=press_hand_q(), F_touch=0.8, F_set=PRESS_FSET,
                                                           F_max=PRESS_FMAX, v_free=0.035, v_press=0.02, seek_max=0.10,
                                                           axis_max=0.012, hold_s=0.3, retract=0.04, retract_T=0.6,
                                                           timeout_s=8.0, fk="commanded"), lane=SIDE, after=SP.AUTO)),
                       SP.Raw(Step("E_flag", SP.Flag("spq_pressed"), lane=SIDE, after=SP.AUTO)),
                       # lift clear and come back over the table edge before home (home straight from the press pose swept
                       # the fingers along the table into the cutter and flipped it)
                       J("E_up", rel_knots(np.array([0.0, -0.06, 0.08])), 0.8)],
                 exit=lambda c: (float(c.obs["extra"].get("pill_score_broken", 0)) > 0.5, "split"), events=("E7",)),
        SP.Stage("F", [J("F_back", back_knots, 1.0), SP.Home("F_home", SIDE, T=1.4)], events=("E8",)),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        st = stages(info, ctx)
        pl = SP.plan(st)
        pl.steps.insert(0, Step("mon", Mon(T=40.0), lane="mon"))
        return pl
