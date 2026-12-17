"""Reference plan for door_locks (ADL-024, standing; 2026-11-24), body v4; v3 scene chain stage in chain_tu.py.

    python reference/run_ref.py door_locks reference/door_locks/plan.py runs/door_locks

Approach (right hand only; the left hangs). Reads only info / obs / ctx.kin (no simulator state, no glue).
A. Deadbolt: a thumb-index TIP pinch across the tab (thumb tip on the left face H_OFF above the turn's axis, index tip
   on the right face H_OFF below it: the squeeze itself is the locking couple, F x 2 H_OFF), the wrist turned rigidly
   about the turn's axis with the tab (EP.CartPath turn: forearm supination) until the turn reads TURN_DONE.
B. Chain: DL_CHAIN=4 (default, task v3): chain_tu.py (thumb-up collar pinch, joint-space carry, servo insert / slide,
   release, joint path home). Older variants: DL_CHAIN=1: the same tip pinch across the hanging knob's collar (pinch axis along x, about which the hand
   may pitch freely), a carry that pitches the hand up 90 deg about x so the head faces the door, the head pushed in
   at the window (closed on the measured knob), slid to the closed end, let go.
C. Home: FH.JointHome.
DL_* env knobs are dev-only. Constants are commented where defined.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

ENV = os.environ.get
S = "R"
X, Y, Z = np.eye(3)
R_TH, R_IX = 0.0055, 0.004      # m: thumb / index fingertip capsule radii (as in phone_charger)

# ---- A: deadbolt -----------------------------------------------------------------------------------------------------
H_OFF = float(ENV("DL_H", "0.009"))      # m: each tip's height off the turn's axis (couple arm 2 H_OFF)
A_PITCH = float(ENV("DL_AP", "0"))       # deg: the distal phalanges' pitch (+ up) from the door normal at the tab
A_YAW = float(ENV("DL_AY", "0"))         # deg: their yaw about z (+ = pointing left)
A_TIP_Y = float(ENV("DL_ATY", "0.001"))  # m: the tip centres in front of the tab's mid-projection plane (toward the body)
A_PRE = 0.05                             # m: the pre pose, back along the door normal
A_OPEN = 0.045                           # m: fingertip distance while approaching (tab 12 mm + radii 9.5 + 2 x 12)
A_F = float(ENV("DL_AF", "13"))          # N: PinchHold goal per side (need 0.22 N m / 2 H_OFF = 12.2 N at 9 mm)
TURN_DEG = float(ENV("DL_TD", "93"))     # deg: commanded wrist turn (the soft stop is at 90)
TURN_DONE = math.radians(87.0)           # the turn step ends here (rubric E2: >= 80 deg)
T_REACH_A, T_TURN = 1.3, float(ENV("DL_TT", "1.4"))

# ---- B: chain --------------------------------------------------------------------------------------------------------
COLLAR_Z = 0.009                 # m: the collar's centre on the knob's axis from the head's centre (grip_local_z 6-12 mm)
B_PITCH0 = float(ENV("DL_BP", "-20"))    # deg: distal pitch at the pick (+ up, about x)
B_TURN = float(ENV("DL_BT", "90"))       # deg: the carry's pitch-up about x (hanging knob -> head toward the door)
B_OPEN = 0.040                           # m: fingertip distance while approaching the 9 mm collar
B_PRE = 0.04
D_PRE, D_IN = 0.022, 0.0045              # m: head centre in front of the door face before / after the push in


def tip_geo(ctx, q):
    """Thumb / index fingertip geometry (wrist frame) at hand posture q: tips' midpoint, unit thumb tip -> index tip,
    mean distal direction, tip distance m (phone_charger's helper)."""
    k, SN = ctx.kin, FH.SIDE_NAME[S]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    W = k.wrist(S)
    tips = k.fingertips(S)
    tt, ti = np.asarray(tips[0], float), np.asarray(tips[1], float)
    d = FH.unit(tt - k.body_pose(f"{SN}HandThumb3").p) + FH.unit(ti - k.body_pose(f"{SN}HandIndex4").p)
    k.sync(ctx.obs["mj_qpos"])
    L = lambda v: W.R.T @ (v - W.p)   # noqa: E731
    return L(0.5 * (tt + ti)), W.R.T @ FH.unit(ti - tt), W.R.T @ FH.unit(d), float(np.linalg.norm(ti - tt))


class Grip:
    """PinchShape(tip=True) addressed by the fingertip distance (EP.PinchHold's grip interface: q(w), fingers)."""
    fingers = 1

    def __init__(self, ctx):
        self.ctx, self.shape, self._c = ctx, PP.PinchShape.of(ctx, S, tip=True), {}

    def w_of(self, dist):
        key = round(dist, 4)
        if key not in self._c:
            lo, hi = 0.006, 0.09
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if tip_geo(self.ctx, self.shape.q(mid, 1))[3] < dist:
                    lo = mid
                else:
                    hi = mid
            self._c[key] = 0.5 * (lo + hi)
        return self._c[key]

    def q(self, w):
        return self.shape.q(w, 1)

    def qd(self, dist):
        return self.q(self.w_of(dist))

    def wrist(self, c, u, d, dist):
        """Wrist pose: tips' midpoint at c, thumb tip -> index tip along u, distal direction toward d."""
        cl, ul, dl, _ = tip_geo(self.ctx, self.qd(dist))
        R = FH.frame(ul, u, dl, d)
        return Pose(np.asarray(c, float) - R @ cl, R)


def door(ctx):
    return ctx.info["constants"]["objects"]["door"]


def turn_geo(ctx):
    """(pivot on the turn's axis at the tab's mid-projection, axis) from the scene constants (a23_door_locks)."""
    p = door(ctx)["params"]
    o = np.asarray(ctx.scene.obj("door").pos, float)
    th = p["tab_half"]
    piv = o + np.array([p["width"] / 2 - p["backset"], -(p["rose_depth"] + 0.004 + th[1]), p["turn_height"]])
    return piv, Y.copy(), th


def turn_q(ctx):
    return float(ctx.obs["extra"]["door_turn_q"])


def knob_pose(ctx):
    o = ctx.scene.obj("chain_knob")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def track(ctx):
    t = door(ctx)["track"]
    return (np.asarray(t["origin_world"], float), np.asarray(t["s_axis_world"], float),
            np.asarray(t["depth_axis_world"], float), t)


def keep(ctx):
    """Body + other arm, and the door / wall plane (y = 0): upper arm / forearm 2 cm, the hand body 5 mm (fingers free)."""
    c, h = np.array([0.0, 0.5, 1.2]), np.array([1.5, 0.5, 1.3])
    return FH.keep_outs(ctx, S, table=False, boxes=[(c, h, ("upper", "forearm"), 0.02, "door_arm"),
                                                    (c, h, ("hand",), 0.005, "door_hand")])


def efforts(e):
    return {f"{S}_{f}": e for f in ("thumb", "index", "middle", "ring", "little")}


def flag(key):
    return lambda ctx: bool(ctx.blackboard.get(key))


class SetFlag(Skill):
    name = "flag"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def row(tag, sol):
    s = sol.summary()
    return (f"{tag}: err {s['pos_err_final_mm']:.1f} mm / {s['rot_err_final_deg']:.1f} deg, margin "
            f"{s['min_margin_deg']} deg, keepout {s['keepout_violation_mm']} mm, pen {s['penetration_mm']} mm")


def ik_chain(ctx, poses, ko, seed=None, first_restarts=True):
    """[(name, Pose, hand_q)] -> {name: q}, rows; warm-started along the list (one posture branch)."""
    out, rows, q = {}, [], seed
    for i, (nm, P, hq) in enumerate(poses):
        sol = FH.solve(ctx, S, P, hq, ko, seed=q, iters=200 if q is None else 100,
                       restarts=bool(first_restarts and q is None))
        q = FH.arm_q(sol, S, hq)
        out[nm] = q
        rows.append(row(nm, sol))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return out, rows


# ---- A ---------------------------------------------------------------------------------------------------------------
def plan_turn(ctx, g, ko, h=None):
    h = H_OFF if h is None else h
    piv, ax, th = turn_geo(ctx)
    tt = piv + np.array([-(th[0] + R_TH), -A_TIP_Y, +h])       # thumb tip centre: left face, above the axis
    ti = piv + np.array([+(th[0] + R_IX), -A_TIP_Y, -h])       # index tip centre: right face, below it
    dist = float(np.linalg.norm(ti - tt))
    u = FH.unit(ti - tt)
    d = FH.rot_about(Z, math.radians(A_YAW)) @ FH.rot_about(X, math.radians(A_PITCH)) @ Y
    Pg = g.wrist(0.5 * (tt + ti), u, d, dist)
    qo, qt = g.qd(A_OPEN), g.qd(dist)
    Po = g.wrist(0.5 * (tt + ti), u, d, A_OPEN)                 # the open hand centred on the same tip line

    def turned(P, deg):
        Rt = FH.rot_about(ax, math.radians(deg))
        return Pose(piv + Rt @ (np.asarray(P.p, float) - piv), Rt @ np.asarray(P.R, float))
    poses = [("a_pre", Pose(Po.p - Y * A_PRE, Po.R), qo), ("a_grasp", Po, qo)]
    poses += [(f"a_t{a}", turned(Pg, a), qt) for a in (30, 60, 90)]
    res, rows = ik_chain(ctx, poses, ko)
    return {"res": res, "rows": rows, "Pg": Pg, "dist": dist, "piv": piv, "ax": ax, "qo": qo, "turned": turned}


def steps_turn(ctx, g, ko):
    A = plan_turn(ctx, g, ko)
    for r in A["rows"]:
        ctx.mark(skill="plan", row=r)
    res, piv, ax = A["res"], A["piv"], A["ax"]
    w_open, w_min = g.w_of(A_OPEN), g.w_of(max(0.008, A["dist"] - 0.008))

    def arc(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        w = np.asarray(k.wrist(S).p, float)
        return [piv + FH.rot_about(ax, math.radians(a)) @ (w - piv) for a in np.linspace(0, TURN_DEG, 7)[1:]]

    def back(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        return [np.asarray(k.wrist(S).p, float) - Y * A_PRE]
    return [
        Step("a_reach", FH.JointPath(S, [res["a_pre"], res["a_grasp"]], T_REACH_A, name="a_reach"), lane=S),
        Step("a_pinch", EP.PinchHold(S, g, "door_turn", "a", w_open=w_open, w_min=w_min, F_goal=A_F, v_close=0.05,
                                     T_open=0.3), lane="RH", after="a_reach"),
        Step("a_turn", EP.CartPath(S, arc, T_TURN, turn=(ax, math.radians(TURN_DEG), piv), hold_s=0.3,
                                   until=lambda c: turn_q(c) >= TURN_DONE, name="a_turn"), lane=S, after="a_reach",
             when=lambda c: turn_q(c) > math.radians(3.0) or bool(c.blackboard.get("a_held"))),
        Step("a_open", SetFlag("a_open"), lane=S, after="a_turn"),
        Step("a_back", EP.CartPath(S, back, 0.5, name="a_back"), lane=S, after="a_open", when=flag("a_released")),
    ], "a_back"


# ---- A (key pinch): the core's K4 lateral pinch planner on a plan-local constants view of the tab ---------------------
K_SIG = 1                                 # the index's side on the tab's +x face, the thumb pad on its -x face (pronated)
K_ALPHAS = tuple(float(v) for v in ENV("DL_KA", "0").split(","))    # deg: forearm tilt below the door normal
K_BETAS = tuple(float(v) for v in ENV("DL_KB", "-10").split(","))  # deg: hand roll about the forearm direction
K_LEVER = float(ENV("DL_KL", "0.010"))    # m: the index contact's least distance from the turn's axis along the tab
K_GAP = float(ENV("DL_KG", "0.003"))      # m: the approach keeps the index's side this far off its face (+x)
K_EFF = float(ENV("DL_KE", "1.0"))        # thumb / index effort (0..1) while pinching
K_SQ_EFF = float(ENV("DL_KSE", "0.002"))  # m: the pad depth the solved squeeze posture really reaches (K4 stops it ~1.5 mm in)
K_SQ_MAX = float(ENV("DL_KSM", "8"))    # the squeeze may extrapolate this many times past the solved squeeze posture
K_STEM = float(ENV("DL_KST", "0.004"))    # m: of the 4 mm stem gap between plate and tab counted as part of the fin
K_TD = float(ENV("DL_KTD", "0.007"))     # m: the thumb pad centre at least this far inside the tab's front edge
K_TW = float(ENV("DL_KTW", "2"))         # its residual weight (x 1e3 / m)
K_GAM = float(ENV("DL_KGAM", "0"))     # deg: the forearm direction tilted toward +x at the start (elbow out)
K_ARC = tuple(int(v) for v in ENV("DL_KARC", "15,30,45,60,75,90").split(","))   # deg: the turn's IK knots (75 / 90 are
#   9 / 34 mm out of reach (wrist deviation + clavicle limits), but without the 90 knot the hand stops at 57 deg (d3)
K_FIN = float(ENV("DL_KFIN", "0.022"))    # m: the finishing push: the wrist raised this far, index tip under the tab's left arm
K_TY = float(ENV("DL_KTY", "0.020"))        # m: the thumb pad this far along the tab (+ = up) from the index contact
K_OPEN, K_SQ = 0.014, float(ENV("DL_KSQ", "0.012"))   # m: thumb pad off the face while approaching / squeeze depth limit


class KeyGrip:
    """The thumb of the key pinch addressed by its pad's distance w off the tab's face (EP.PinchHold's interface):
    w = K_OPEN the preshape, 0 the pad on the face, -K_SQ the deepest squeeze target. The index does not move."""
    fingers = 1

    def __init__(self, q_pre, q_cl, q_sq, lo, hi):
        self.q_pre, self.q_cl, self.q_sq, self.lo, self.hi = q_pre, q_cl, q_sq, lo, hi

    def q(self, w):
        """w < 0 extrapolates along q_cl -> q_sq (K4's squeezed posture is solved only ~1.5 mm inside the face)."""
        a, b, u = (self.q_cl, self.q_pre, w / K_OPEN) if w >= 0 else (self.q_cl, self.q_sq, -w / K_SQ_EFF)
        u = float(np.clip(u, 0.0, K_SQ_MAX))
        return {k: float(np.clip((1 - u) * a[k] + u * b.get(k, a[k]), self.lo[k], self.hi[k])) for k in a}


class KeyHold(EP.PinchHold):
    """EP.PinchHold with the digits' efforts commanded every tick (an uncommanded hand falls back to 0.1)."""

    def step(self, ctx):
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{S}_{f}", K_EFF if f in ("thumb", "index") else 0.3)
        return super().step(ctx)


def plan_key(ctx, ko):
    """K4 (hoigenbench/grasp/families/handle.py KnobLateralPlanner) on the tab: knob frame z = out of the door (-y),
    y = the tab's long direction (+z world), x = +x world; the plate is the 'skirt', the tab the 'fin'."""
    from hoigenbench.grasp.families import handle as H
    d = door(ctx)
    t, p = d["turn"], d["params"]
    th = np.asarray(t["tab_half"], float)
    piv_h = np.asarray(t["pivot_world"], float)
    p0 = np.array([piv_h[0], 0.0, piv_h[2]])                     # on the door's face
    RK = np.c_[X, Z, -Y]
    hs = float(-(piv_h[1] + t["tab_centre_local"][1]) - th[1]) - K_STEM   # the 'fin's base in front of the door face
    view = {"handle": {"fin": {"length": 2 * th[2], "width": 2 * th[0], "height": 2 * th[1] + K_STEM},
                       "radius": p["rose_radius"]}}
    T = H._tune({"kl_sigs": (K_SIG,), "kl_alphas": K_ALPHAS, "kl_betas": K_BETAS, "kl_lever_min_m": K_LEVER})
    kf = H.knob_frame
    H.knob_frame = lambda c, n: (p0.copy(), RK.copy(), float(p["rose_radius"]), hs, view)

    class TabKey(H.KnobLateralPlanner):
        """+ one residual: the thumb pad's centre at least K_TD inside the tab's front edge (a3: K4 alone left it 1 mm
        inside the edge and the squeezed thumb rolled off the front at 8 N)."""

        def residuals(self, x, R0, sig, thumb_open=0.0, x_fixed=None):
            e = super().residuals(x, R0, sig, thumb_open, x_fixed)
            xf = x if x_fixed is None else np.r_[x_fixed[:6], x, x_fixed[11:]]
            ct = self.geom(xf, R0)[2][0]
            e = np.r_[e, K_TW * 1e3 * max(0.0, ct[2] - (self.hs + self.fh - K_TD))]
            if K_TY:        # K4's "thumb opposite the index" term 0.5e3 (ct_y - yI) re-aimed K_TY along the tab (couple)
                v = 0.5e3 * (ct[1] - getattr(self, "_yI", 0.0))
                i = int(np.argmin(np.abs(e[:-1] - v)))
                if abs(e[i] - v) < 1e-9:
                    e[i] = v - 0.5e3 * K_TY
            return e

        def init(self, sig, alpha_deg, beta_deg=0.0):
            """+ the forearm direction tilted K_GAM toward +x (the elbow out to the right at the start; the turn then
            brings it down beside the trunk; a4: with the forearm on the door normal the upper arm ran into the chest)."""
            R0, p_ = super().init(sig, alpha_deg, beta_deg)
            Rg = FH.rot_about(np.array([0.0, 1.0, 0.0]), math.radians(K_GAM))
            return Rg @ R0, Rg @ p_
    try:
        pl = TabKey(ctx, S, "door_turn", T)
    finally:
        H.knob_frame = kf
    piv = np.array([piv_h[0], -(hs + K_STEM + th[1]), piv_h[2]])
    hm = ctx.hands[S]
    keepq = lambda qq: {k: float(v) for k, v in qq.items() if k in hm.lo}   # noqa: E731

    def turned(P, deg, dx=0.0, back=0.0):
        Rt = FH.rot_about(Y, math.radians(deg))
        return Pose(piv + Rt @ (np.asarray(P.p, float) - piv) + X * dx - Y * back, Rt @ np.asarray(P.R, float))
    best = None
    for a in K_ALPHAS:
        for b in K_BETAS:
            s = pl.solve(K_SIG, a, b)
            P = pl.world_pose(s)
            q_cl = keepq(pl.q_of(s["x"][6:]))
            Pk, r, tp, R, q, AK, BK = pl.geom(s["x"], s["R0"])
            sI, pI, kI = pl.index_contact(Pk, r, K_SIG)
            poses = [("a_pre", turned(P, 0, K_GAP, A_PRE), q_cl), ("a_grasp", turned(P, 0, K_GAP), q_cl)]
            poses += [(f"a_t{g}", turned(P, g), q_cl) for g in K_ARC]
            poses += [("a_back", turned(P, 75, 0.0, 0.04), q_cl)]
            sols, rows, qs, worst = {}, [], None, 0.0
            for i, (nm, Pq, hq) in enumerate(poses):
                sol = FH.solve(ctx, S, Pq, hq, ko, seed=qs, iters=200 if qs is None else 100, restarts=qs is None)
                qs = FH.arm_q(sol, S, hq)
                sols[nm] = qs
                sm = sol.summary()
                worst = max(worst, sm["pos_err_final_mm"] + sm["rot_err_final_deg"])
                rows.append(row(nm, sol) + (f" | tight {sorted((round(v, 1), k) for k, v in sol.margins.items())[:3]}"
                                            if ENV("DL_KPROBE") else ""))
            ctx.kin.sync(ctx.obs["mj_qpos"])
            head = (f"key alpha {a:.0f} beta {b:.0f}: fit {s['fit']:.2f} mm, index contact K mm "
                    f"{np.round(np.asarray(pI) * 1e3, 1).tolist()} on {pl.names[kI]}, thumb pad K mm "
                    f"{np.round(np.asarray(tp[0]) * 1e3, 1).tolist()}, worst IK {worst:.1f}")
            print("KEY", head, flush=True)
            if ENV("DL_KPROBE"):
                d_sk, d_pn, d_fin = pl.clear(Pk, r)
                near = sorted(((float(min(d_sk[k].min(), d_pn[k].min())), float(d_fin[k].min()), pl.names[k])
                               for k in range(len(pl.names))))[:8]
                print("KEY    nearest plate/door mm, tab mm:", [(round(a_ * 1e3, 1), round(b_ * 1e3, 1), n) for a_, b_, n in near])
                print("KEY    hand q deg:", {k: round(math.degrees(v), 0) for k, v in q_cl.items() if "thumb" in k or "index" in k})
                for rw in rows:
                    print("KEY   ", rw, flush=True)
            key = worst + 3.0 * s["fit"]
            if best is None or key < best[0]:
                best = (key, s, P, sols, [head] + rows, q_cl)
    _, s, P, res, rows, q_cl = best
    q_pre, q_sq = keepq(pl.thumb_solve(s, K_OPEN)), keepq(pl.thumb_solve(s, -K_SQ))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    for nm in list(res):
        res[nm] = (dict(res[nm], **q_pre) if nm in ("a_pre", "a_grasp", "a_back")
                   else {k: v for k, v in res[nm].items() if k not in hm.lo})
    return {"res": res, "rows": rows, "piv": piv, "ax": Y.copy(), "grip": KeyGrip(q_pre, q_cl, q_sq, hm.lo, hm.hi), "P": P}


def steps_key(ctx, ko):
    A = plan_key(ctx, ko)
    for r in A["rows"]:
        ctx.mark(skill="plan", row=r)
    res, piv, ax, g = A["res"], A["piv"], A["ax"], A["grip"]

    def wrist(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        return np.asarray(k.wrist(S).p, float)

    def arc(c):
        w = wrist(c)
        return [piv + FH.rot_about(ax, math.radians(a)) @ (w - piv) for a in np.linspace(0, TURN_DEG, 7)[1:]]
    return [
        Step("a_reach", FH.JointPath(S, [res["a_pre"], res["a_grasp"]], T_REACH_A, name="a_reach"), lane=S),
        Step("a_seat", EP.CartPath(S, lambda c: [wrist(c) - X * (K_GAP + 0.004)], 0.4, name="a_seat",
                                   until=lambda c: EP.side_forces(c, S, "door_turn")[1] > 0.5), lane=S, after="a_reach"),
        Step("a_pinch", KeyHold(S, g, "door_turn", "a", w_open=K_OPEN, w_min=-K_SQ_EFF * K_SQ_MAX, F_goal=A_F, v_close=0.05,
                                     T_open=0.6), lane="RH", after="a_seat"),
        Step("a_turn", FH.JointPath(S, [res[f"a_t{g}"] for g in K_ARC], T_TURN, claims=(f"{S}_arm",), hold_s=0.3,
                                    until=lambda c: turn_q(c) >= TURN_DONE, name="a_turn"), lane=S, after="a_seat",
             when=lambda c: turn_q(c) > math.radians(3.0) or bool(c.blackboard.get("a_held"))),
        Step("a_fin", EP.CartPath(S, lambda c: [wrist(c) + Z * K_FIN], 1.0, name="a_fin", hold_s=0.2,
                                  until=lambda c: turn_q(c) >= TURN_DONE), lane=S, after="a_turn"),
        Step("a_open", SetFlag("a_open"), lane=S, after="a_fin"),
        Step("a_back", FH.JointPath(S, [res["a_back"], res["a_pre"]], 0.9, name="a_back"), lane=S, after="a_open",
             when=flag("a_released")),
    ], "a_back"


# ---- B (plan-time table only so far) ---------------------------------------------------------------------------------
def plan_chain(ctx, g, ko, seed=None):
    pk, Rk = knob_pose(ctx)
    o, s_ax, d_ax, t = track(ctx)
    col = pk + Rk @ np.array([0.0, 0.0, COLLAR_Z])
    dist = 2 * door(ctx)["params"]["collar_r"] + R_TH + R_IX
    c = col + X * 0.5 * (R_IX - R_TH)
    d0 = FH.rot_about(X, math.radians(B_PITCH0)) @ Y
    Pg = g.wrist(c, X, d0, dist)
    Po = g.wrist(c, X, d0, B_OPEN)
    qo, qc = g.qd(B_OPEN), g.qd(dist - 0.003)
    Rt = FH.rot_about(X, math.radians(B_TURN))
    win = o + s_ax * float(np.mean(t["window_s"]))

    def held(head, turn=Rt):                      # wrist pose with the knob's head centre at `head`, knob turned
        return Pose(head + turn @ (np.asarray(Pg.p, float) - pk), turn @ np.asarray(Pg.R, float))
    half = FH.rot_about(X, math.radians(0.5 * B_TURN))
    mid = 0.5 * (pk + win) + d_ax * 0.06
    poses = [("b_pre", Pose(Po.p - d0 * B_PRE, Po.R), qo), ("b_grasp", Po, qo), ("b_mid", held(mid, half), qc),
             ("b_win_pre", held(win + d_ax * D_PRE), qc), ("b_win_in", held(win + d_ax * D_IN), qc),
             ("b_end", held(o + s_ax * 0.0065 + d_ax * D_IN), qc)]
    res, rows = ik_chain(ctx, poses, ko, seed=seed)
    return {"res": res, "rows": rows}


def probe(ctx, g, ko):
    piv, ax, th = turn_geo(ctx)
    cl, ul, dl, dist = tip_geo(ctx, g.qd(0.0215))
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(S)
    print("PROBE wrist0", np.round(W.p, 3).tolist(), "shoulder", np.round(k.body_pose("RightArm").p, 3).tolist(),
          "cl", np.round(cl, 3).tolist(), "ul", np.round(ul, 2).tolist(), "dl", np.round(dl, 2).tolist(), flush=True)
    pk, Rk = knob_pose(ctx)
    col = pk + Rk @ np.array([0.0, 0.0, COLLAR_Z])
    o, s_ax, d_ax, t = track(ctx)
    win = o + s_ax * float(np.mean(t["window_s"])) + d_ax * 0.013
    for tag, c, kos in (("tab", piv, ko), ("tab_noko", piv, keep0(ctx)), ("collar", col, ko), ("window", win, ko)):
        for rho in range(0, 360, 45):            # u turned about the door normal from +x (toward -z at 90)
            for pitch in (-45, 0, 45):
                for yaw in (-30, 0, 30):
                    u = FH.rot_about(Y, math.radians(rho)) @ X
                    d = FH.rot_about(Z, math.radians(yaw)) @ FH.rot_about(X, math.radians(pitch)) @ Y
                    d = FH.unit(d - (d @ u) * u)
                    P = g.wrist(c, u, d, 0.0215)
                    sol = FH.solve(ctx, S, P, g.qd(0.0215), kos, iters=200, restarts=True)
                    sm = sol.summary()
                    if sm["pos_err_final_mm"] < 15:
                        print(f"PROBE {tag} rho {rho} pitch {pitch} yaw {yaw}: {row('', sol)} wrist "
                              f"{np.round(P.p, 3).tolist()}", flush=True)
    k.sync(ctx.obs["mj_qpos"])


B_PSI, B_TH, B_PHI = (float(ENV(k, v)) for k, v in (("DL_BPSI", "-10"), ("DL_BTH", "40"), ("DL_BPHI", "-60")))
B_EFF = float(ENV("DL_BEFF", "0")) or None   # thumb / index effort in the chain pinch (None = inherit: 0.1 after the idle spell)
B_F = float(ENV("DL_BF", "2.0"))         # N per side on the collar (C5 full: summed <= 10 N)
B_BEHIND = 0.002                         # m: the open index tip stays this far behind its closed place (wall 10.5 mm away)


def plan_chain2(ctx, g, ko):
    """Collar pick from above (plan-time probe: pinch line B_PSI off +y about z, thumb toward the person, index between the
    knob and the wall, fingers down, tilted B_TH about the pinch line), then the held knob turned Ry(B_PHI) Rx(90)
    (head toward the door; the knob is a body of revolution, so B_PHI is free) to the window, in, and along the slot."""
    pk, Rk = knob_pose(ctx)
    o, s_ax, d_ax, t = track(ctx)
    col = pk + Rk @ np.array([0.0, 0.0, COLLAR_Z])
    dist = 2 * door(ctx)["params"]["collar_r"] + R_TH + R_IX
    u = FH.rot_about(Z, math.radians(B_PSI)) @ Y
    d = FH.rot_about(u, math.radians(B_TH)) @ (-Z)
    Pg = g.wrist(col, u, d, dist)
    co = col - u * (0.5 * (B_OPEN - dist) - B_BEHIND)           # open: the thumb's side takes the opening
    Po = g.wrist(co, u, d, B_OPEN)
    qo, qc = g.qd(B_OPEN), g.qd(dist + 0.002)
    turn = FH.rot_about(Y, math.radians(B_PHI)) @ FH.rot_about(X, math.radians(90))
    half = FH.rot_about(Y, math.radians(0.5 * B_PHI)) @ FH.rot_about(X, math.radians(45))
    win = o + s_ax * float(np.mean(t["window_s"]))

    def held(head, R=turn):
        return Pose(head + R @ (np.asarray(Pg.p, float) - pk), R @ np.asarray(Pg.R, float))
    mid = 0.5 * (pk + win) + d_ax * 0.05
    end = o + s_ax * (t["head_r"] - 0.002) + d_ax * D_IN        # 2 mm past seated: pressed to the end wall
    poses = [("b_pre", Pose(Po.p - d * B_PRE, Po.R), qo), ("b_open", Po, qo), ("b_grasp", Pg, qc),
             ("b_mid", held(mid, half), None), ("b_win_pre", held(win + d_ax * D_PRE), None),
             ("b_win_in", held(win + d_ax * D_IN), None), ("b_end", held(end), None),
             ("b_back", Pose(held(end).p + d_ax * 0.04, held(end).R), qo)]
    res, rows, q = {}, [], None
    for nm, P, hq in poses:
        sol = FH.solve(ctx, S, P, hq or qc, ko, seed=q, iters=200 if q is None else 100, restarts=q is None)
        q = FH.arm_q(sol, S, hq or qc)
        res[nm] = q if hq else {k: v for k, v in q.items() if k not in ctx.hands[S].lo}
        rows.append(row(nm, sol))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return {"res": res, "rows": rows, "dist": dist}


def steps_chain(ctx, g, ko, after):
    B = plan_chain2(ctx, g, ko)
    for r in B["rows"]:
        ctx.mark(skill="plan", row="B " + r)
        print("CHAIN", r, flush=True)
    res = B["res"]
    arm = (f"{S}_arm",)
    seated = lambda c: float(c.obs["extra"]["door_knob_s"]) <= 0.0068 and float(c.obs["extra"]["door_knob_d"]) < 0.0065   # noqa: E731
    return [
        Step("b_reach", FH.JointPath(S, [res["b_pre"], res["b_open"], res["b_grasp"]], 1.8, name="b_reach"), lane=S, after=after),
        Step("b_pinch", EP.PinchHold(S, g, "chain_knob", "b", w_open=g.w_of(B["dist"] + 0.002), w_min=g.w_of(B["dist"] - 0.006),
                                     F_goal=B_F, v_close=0.02, T_open=0.4), lane="RH", after="b_reach"),
        Step("b_carry", FH.JointPath(S, [res["b_mid"], res["b_win_pre"]], 1.8, claims=arm, name="b_carry"), lane=S,
             after="b_reach", when=flag("b_held")),
        Step("b_in", FH.JointPath(S, [res["b_win_in"]], 0.6, claims=arm, name="b_in"), lane=S, after="b_carry"),
        Step("b_slide", FH.JointPath(S, [res["b_end"]], 1.0, claims=arm, hold_s=0.3, until=seated, name="b_slide"), lane=S,
             after="b_in"),
        Step("b_open", SetFlag("b_open"), lane=S, after="b_slide"),
        Step("b_back", FH.JointPath(S, [res["b_back"]], 0.7, name="b_back"), lane=S, after="b_open", when=flag("b_released")),
    ], "b_back"


# ---- B3: collar pick ACROSS x (no finger between the knob and the wall) ----------------------------------------
# The B2 pick (pinch line along y) cannot work: the hooked index needs ~25 mm behind the collar and the wall is 10.5 mm
# away (planned Index3 / Index4 origins at y +9 mm = inside the wall; e1: Index2 on the wall 5 N, no knob contact).
B3_PITCH, B3_YAW, B3_PHI = (float(ENV(k, v)) for k, v in (("DL_B3P", "-60"), ("DL_B3Y", "30"), ("DL_B3PHI", "-105")))
B3_CZ = float(ENV("DL_B3CZ", "0.009"))   # m: the pinch point on the knob's axis from the head's centre (collar 6-12 mm)
B3_END_OK = float(ENV("DL_B3END", "5"))  # mm: the slide to the closed end is run only if its IK error is below this


def B3_KW(ctx):
    """The chain poses use the standing trunk box (s1 / s2 scans: window + slot end reachable only with it)."""
    if ENV("DL_B3TRUNK", "1") != "1":
        return {}
    from hoigenbench.skills import standing
    return dict(trunk=True, trunk_bounds=standing.trunk_box(ctx))


def plan_chain3(ctx, g, ko):
    """Pinch line u = Rz(yaw) X (thumb on the -x side), distal direction pitched B3_PITCH about u from the wall normal
    (wrist above the collar, so that after the turn Ry(phi) Rx(90) it is in FRONT of the door), then window / in / end."""
    pk, Rk = knob_pose(ctx)
    o, s_ax, d_ax, t = track(ctx)
    col = pk + Rk @ np.array([0.0, 0.0, B3_CZ])
    dist = 2 * door(ctx)["params"]["collar_r"] + R_TH + R_IX
    Rz = FH.rot_about(Z, math.radians(B3_YAW))
    u = Rz @ X
    d = FH.rot_about(u, math.radians(B3_PITCH)) @ (Rz @ Y)
    Pg, Po = g.wrist(col, u, d, dist), g.wrist(col, u, d, B_OPEN)
    qo, qc = g.qd(B_OPEN), g.qd(dist + 0.002)
    turn = FH.rot_about(Y, math.radians(B3_PHI)) @ FH.rot_about(X, math.radians(90))
    half = FH.rot_about(Y, math.radians(0.5 * B3_PHI)) @ FH.rot_about(X, math.radians(45))
    win = o + s_ax * float(np.mean(t["window_s"]))

    def held(head, R=turn):
        return Pose(head + R @ (np.asarray(Pg.p, float) - pk), R @ np.asarray(Pg.R, float))
    mid = 0.5 * (pk + win) + d_ax * 0.05
    end = o + s_ax * (t["head_r"] - 0.002) + d_ax * D_IN
    poses = [("b_pre", Pose(Po.p - d * B_PRE, Po.R), qo, True), ("b_open", Po, qo, False), ("b_grasp", Pg, qc, False),
             ("b_mid", held(mid, half), None, True), ("b_win_pre", held(win + d_ax * D_PRE), None, True),
             ("b_win_in", held(win + d_ax * D_IN), None, False), ("b_end", held(end), None, False)]
    res, rows, errs, q = {}, [], {}, None
    poses = [poses[2], poses[1], poses[0]] + poses[2:]       # the grasp first (restarts), open / pre seeded from it
    poses[0] = poses[0][:3] + (True,)
    for i, (nm, P, hq, rs) in enumerate(poses):
        if i == 3:
            q = res["b_grasp"]
            continue
        sol = FH.solve(ctx, S, P, hq or qc, ko, seed=q, iters=200, restarts=rs and i != 2, **B3_KW(ctx))
        q = FH.arm_q(sol, S, hq or qc)
        res[nm] = q if hq else {k: v for k, v in q.items() if k not in ctx.hands[S].lo}
        errs[nm] = float(sol.summary()["pos_err_final_mm"])
        rows.append(row(nm, sol) + f" | tight {sorted((round(v, 1), k) for k, v in sol.margins.items())[:2]}")
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return {"res": res, "rows": rows, "dist": dist, "errs": errs, "d_ax": d_ax}


class Watch(Skill):
    """Dev log (DL_DBG=1): measured thumb / index tips against the knob's collar, and the pad forces."""
    name = "watch"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += 0.1
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            tips = k.fingertips(S)
            pk, Rk = knob_pose(ctx)
            col = pk + Rk @ np.array([0.0, 0.0, B3_CZ])
            th, fi, _ = EP.side_forces(ctx, S, "chain_knob")
            e = ctx.obs["extra"]
            print(f"WATCH {ctx.t:.2f} col {np.round(col * 1e3, 1).tolist()} ax {np.round(Rk[:, 2], 2).tolist()} th-col "
                  f"{np.round((tips[0] - col) * 1e3, 1).tolist()} ix-col {np.round((tips[1] - col) * 1e3, 1).tolist()} F {th:.2f} {fi:.2f} "
                  f"w {ctx.blackboard.get('b_w', 0) * 1e3:.1f} sdz {e['door_knob_s'] * 1e3:.1f} {e['door_knob_d'] * 1e3:.1f} {e['door_knob_z'] * 1e3:.1f}", flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


B3_VIA = float(ENV("DL_B3VIA", "0.07"))  # m: the via pose in front of the open pose (along -y)
B3_CL = float(ENV("DL_B3CL", "0.008"))   # m: tip clearance (aperture over the collar pinch) at the end of the approach
B3_MF = float(ENV("DL_B3MF", "-99"))     # -99 = no mid knot in the reach
B3_MY = float(ENV("DL_B3MY", "0.03"))    # m: the mid knot pulled back from the door (along -y)
B3_WM = float(ENV("DL_B3WM", "0.014"))   # m: the pinch may close this far under the collar's nominal tip distance
B3_DZ = float(ENV("DL_B3DZ", "0"))       # m: dev offset of the pinch point along the knob's axis


def b3_grasp(ctx, g, extra):
    """Wrist pose + hand posture for the collar pinch at aperture dist + extra, on the knob where it is NOW."""
    pk, Rk = knob_pose(ctx)
    col = pk + Rk @ np.array([0.0, 0.0, B3_CZ + B3_DZ])
    dist = 2 * door(ctx)["params"]["collar_r"] + R_TH + R_IX + extra
    Rz = FH.rot_about(Z, math.radians(B3_YAW))
    u = Rz @ X
    d = FH.rot_about(u, math.radians(B3_PITCH)) @ (Rz @ Y)
    return g.wrist(col, u, d, dist), g.qd(dist), dist


def steps_chain3(ctx, g, ko, after):
    B = plan_chain3(ctx, g, ko)
    for r in B["rows"]:
        ctx.mark(skill="plan", row="B3 " + r)
        print("CHAIN3", r, flush=True)
    res, arm = B["res"], (f"{S}_arm", "trunk")
    seated = lambda c: float(c.obs["extra"]["door_knob_s"]) <= 0.0068 and float(c.obs["extra"]["door_knob_d"]) < 0.0065   # noqa: E731
    slide = B["errs"]["b_end"] < B3_END_OK and ENV("DL_B3SLIDE", "1") == "1"
    stage = int(ENV("DL_B3STAGE", "3"))          # 1 = pick + lift to b_mid, 2 = to the window, 3 = in (+ slide)
    ko_ = ko

    def via(c):
        P, _, _ = b3_grasp(c, g, B_OPEN - B["dist"])
        sol = FH.solve(c, S, Pose(P.p - Y * B3_VIA, P.R), g.qd(B_OPEN), ko_, seed=res["b_open"], iters=200, **B3_KW(c))
        print("CHAIN3 via", row("", sol), flush=True)
        qv = FH.arm_q(sol, S, g.qd(B_OPEN))
        if B3_MF <= -90:
            return [qv]
        from scipy.spatial.transform import Rotation as Rot      # mid knot: an IK pose half way (keep-outs: the upper
        k = c.kin                                                  # arm clear of the chest; a1 without it: 200 N)
        k.sync(c.obs["mj_qpos"])
        W0 = k.wrist(S)
        Rm = W0.R @ Rot.from_rotvec(0.5 * Rot.from_matrix(W0.R.T @ P.R).as_rotvec()).as_matrix()
        pm = 0.5 * (np.asarray(W0.p, float) + P.p - Y * B3_VIA) - Y * B3_MY
        sm = FH.solve(c, S, Pose(pm, Rm), g.qd(B_OPEN), ko_, seed=qv, iters=200, **B3_KW(c))
        print("CHAIN3 mid", row("", sm), flush=True)
        qm = FH.arm_q(sm, S, g.qd(B_OPEN))
        return [qm, qv] if B3_MF > -90 else [qv]

    def close_in(c):                             # replanned on the MEASURED knob; tips B3_CL clear of the collar
        P, hq, _ = b3_grasp(c, g, B3_CL)
        sol = FH.solve(c, S, P, hq, ko_, seed=res["b_grasp"], iters=200, **B3_KW(c))
        print("CHAIN3 close_in", row("", sol), "knob", np.round(knob_pose(c)[0], 4).tolist(), flush=True)
        return [FH.arm_q(sol, S, hq)]

    def trim(c):                                 # wrist moved by the MEASURED tips' midpoint error to the collar (a1: 8 mm)
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        tips = k.fingertips(S)
        pk, Rk = knob_pose(c)
        e = 0.5 * (tips[0] + tips[1]) - (pk + Rk @ np.array([0.0, 0.0, B3_CZ + B3_DZ]))
        off = c.blackboard.get("b_off", np.zeros(3)) - e
        c.blackboard["b_off"] = off
        P, hq, _ = b3_grasp(c, g, B3_CL)
        sol = FH.solve(c, S, Pose(P.p + off, P.R), hq, ko_, iters=200, **B3_KW(c))
        print("CHAIN3 trim e mm", np.round(e * 1e3, 1).tolist(), row("", sol), flush=True)
        return [FH.arm_q(sol, S, hq)]

    def col_now(c):
        pk, Rk = knob_pose(c)
        return pk + Rk @ np.array([0.0, 0.0, B3_CZ + B3_DZ])

    def tips_mid(c):                             # MEASURED thumb / index tips' midpoint (a1: 8 mm off the plan: sag)
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        tips = k.fingertips(S)
        return 0.5 * (tips[0] + tips[1])
    hand3 = (f"{S}_arm", f"{S}_hand", "trunk")
    st = [
        Step("b_via", FH.JointPath(S, via, float(ENV("DL_B3TV", "1.4")), name="b_via", claims=hand3), lane=S, after=after),
        Step("b_reach", FH.JointPath(S, close_in, float(ENV("DL_B3TR", "0.9")), name="b_reach", hold_s=0.15, claims=hand3), lane=S, after="b_via"),
        Step("b_trim", EP.CartPath(S, lambda c: [col_now(c)], 0.5, point=tips_mid, ki=4.0, corr_max=0.02, hold_s=0.25,
                                   settle_tol=0.0015, name="b_trim"), lane=S, after="b_reach"),
        Step("b_pinch", EP.PinchHold(S, g, "chain_knob", "b", w_open=g.w_of(B["dist"] + B3_CL), w_min=g.w_of(B["dist"] - B3_WM),
                                     effort=B_EFF, e_rest=0.3 if B_EFF else None,
                                     F_goal=B_F, v_close=0.02, T_open=0.4), lane="RH", after="b_trim"),
        Step("b_carry", FH.JointPath(S, [res["b_mid"]] + ([res["b_win_pre"]] if stage >= 2 else []), 1.8, claims=arm,
                                     name="b_carry"), lane=S, after="b_trim", when=flag("b_held")),
    ]
    if ENV("DL_DBG"):
        st.append(Step("watch", Watch(float(ENV("DL_DBG"))), lane="dbg", after=after))
    last = "b_carry"
    if stage >= 3:
        st.append(Step("b_in", FH.JointPath(S, [res["b_win_in"]], 0.6, claims=arm, hold_s=0.2, name="b_in"), lane=S, after=last))
        last = "b_in"
        if slide:
            st.append(Step("b_slide", FH.JointPath(S, [res["b_end"]], 1.0, claims=arm, hold_s=0.3, until=seated, name="b_slide"),
                           lane=S, after=last))
            last = "b_slide"

    def back(c):                                 # straight back from the door, from wherever the wrist is
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        return [np.asarray(k.wrist(S).p, float) + B["d_ax"] * 0.04]
    st += [Step("b_open", SetFlag("b_open"), lane=S, after=last),
           Step("b_back", EP.CartPath(S, back, 0.7, name="b_back"), lane=S, after="b_open", when=flag("b_released"))]
    return st, "b_back"


def probe2(ctx, g, ko):
    """Plan-time scan of the collar pick with the pinch line in the horizontal plane (psi from +y about z), the distal
    direction down, tilted theta about the pinch line; and the window pose = Ry(phi) Rx(90) of the held knob."""
    pk, Rk = knob_pose(ctx)
    o, s_ax, d_ax, t = track(ctx)
    col = pk + Rk @ np.array([0.0, 0.0, COLLAR_Z])
    dist = 2 * door(ctx)["params"]["collar_r"] + R_TH + R_IX
    win = o + s_ax * float(np.mean(t["window_s"]))
    print("PROBE2 knob", np.round(pk, 4).tolist(), "axis", np.round(Rk[:, 2], 2).tolist(), "win", np.round(win, 4).tolist(), flush=True)
    for psi in (float(v) for v in ENV("DL_PSI", "-40,-20,0,20,40").split(",")):
        for theta in (float(v) for v in ENV("DL_TH", "-30,0,30").split(",")):
            u = FH.rot_about(Z, math.radians(psi)) @ Y
            d = FH.rot_about(u, math.radians(theta)) @ (-Z)
            Pg = g.wrist(col, u, d, dist)
            sol = FH.solve(ctx, S, Pg, g.qd(dist), ko, iters=200, restarts=True)
            sm = sol.summary()
            print(f"PROBE2 pick psi {psi:.0f} theta {theta:.0f}: {row('', sol)} wrist {np.round(Pg.p, 3).tolist()}", flush=True)
            if sm["pos_err_final_mm"] > 4:
                continue
            seed = FH.arm_q(sol, S, g.qd(dist))
            for phi in (float(v) for v in ENV("DL_PHI", "-60,-30,0,30,60").split(",")):
                turn = FH.rot_about(Y, math.radians(phi)) @ FH.rot_about(X, math.radians(90))
                Pw = Pose(win + d_ax * D_IN + turn @ (np.asarray(Pg.p, float) - pk), turn @ np.asarray(Pg.R, float))
                sw = FH.solve(ctx, S, Pw, g.qd(dist), ko, seed=seed, iters=200, restarts=True)
                print(f"PROBE2    win phi {phi:.0f}: {row('', sw)} wrist {np.round(Pw.p, 3).tolist()}", flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def keep0(ctx):
    return FH.keep_outs(ctx, S, table=False)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        g, ko = Grip(ctx), keep(ctx)
        if ENV("DL_PROBE"):
            probe(ctx, g, ko)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if ENV("DL_PROBE2"):
            probe2(ctx, g, ko)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if ENV("DL_PROBE_FILE"):                  # dev: run a plan-time probe script with this module's globals
            exec(compile(open(ENV("DL_PROBE_FILE")).read(), ENV("DL_PROBE_FILE"), "exec"), dict(globals(), ctx=ctx, g=g, ko=ko))
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if ENV("DL_KPROBE"):
            plan_key(ctx, ko)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        grip = ENV("DL_GRIP", "kp")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        if grip == "kp":                          # key-pinch tab stage (turn_kp.py, _lib.keypinch; 88.4 deg in the pinch)
            import turn_kp as TK
            steps, last = TK.steps(ctx, TK.keep(ctx))
        else:
            steps, last = steps_key(ctx, ko) if grip == "key" else steps_turn(ctx, g, ko)
        chain = ENV("DL_CHAIN", "4")
        if chain == "4":                          # v3: thumb-up collar pinch, joint-space carry, servo insert / slide, own home
            import types
            import chain_tu as CT
            dln = types.SimpleNamespace(knob_pose=knob_pose, track=track, door=door, keep=keep, tip_geo=tip_geo, Grip=Grip,
                                        SetFlag=SetFlag, R_TH=R_TH, R_IX=R_IX)
            sb, last = CT.steps(ctx, dln, last)
            return Plan(*(steps + sb + [Step("rest", Rest(1.2), lane="watch", after=last)]))
        if chain != "0":
            sb, last = (steps_chain3 if chain == "3" else steps_chain)(ctx, g, ko, last)
            steps += sb
        steps += [Step("home", FH.JointHome(S, T=1.6, trunk=True), lane=S, after=last), Step("rest", Rest(1.2), lane="watch", after="home")]
        return Plan(*steps)


FH.dump_log_hook(Policy)
