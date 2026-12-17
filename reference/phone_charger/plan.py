"""Reference plan for phone_charger (ADL-021, seated), 2026-11-21, body v4. Official score 94.92.

Approach: the left hand's fingertips rest on the phone's screen to steady it (from the reach to the release); the right
hand takes the plug's overmold in a thumb-index TIP pinch (thumb tip on the near narrow side face, index tip on the far
one, distal phalanges pointing down, the fingertip line laid along the plug's width), lifts it, carries it to a pre pose
on the port's axis (IK from the MEASURED hand-plug transform after the close), turns and servoes the measured plug tip
onto the axis 4 mm out of the mouth (E4), pushes it straight in along the axis until seated, lets go, backs off and both
hands go home through the out knots (over the table's front edge, then down and in under it).

A scripted policy on the public skill library plus plan-local helpers (_lib/finehand JointPath / HandTo, _lib/edgepinch
EdgeGrip / CartPath, _lib/pickplace PinchShape(tip=True)). Reads only `info` / `obs` / the policy's private kinematic copy
(ctx.kin): no simulator state, no glue. Poses: the plug's and phone's live frames (obs) and the port constants; every arm
posture from IK (kin.solve); only the hand shapes are constants (PinchShape per aperture, a fingertip-press shape for the
left hand).

    python reference/run_ref.py phone_charger reference/phone_charger/plan.py <out>

Chosen constants (earlier values are commented at their definitions; S37_* / S52_* env knobs are dev-only, defaults = the plan):
- VERT 2, TIP_DIST 22 mm: the hand is placed by its FINGERTIP line (thumb + index tip sites at the touch aperture, the
  plug's 12.4 mm width + the 4 / 5.5 mm tip radii) along the plug's width. The earlier pad-line placement (VERT 1) left the tip
  contacts ~10 mm apart along the plug's axis: the squeeze turned the plug ~31 deg in the hand and the port pose was out of
  reach (carry IK 72-108 mm). With the tip line: plug turn <= 6 deg, roll ~1 deg, carry IK 0.1 mm.
- TIPSHAPE 1: PinchShape(tip=True) (thumb CMC abduction <= 55 deg). With the default shape the thumb's CMC abduction
  stalled 9.7 deg short of its command and the thumb tip landed 13 mm off the plan; with the tip
  shape the lag is 2.2 deg. It is also the natural thumb-index tip pinch.
- THETA 20 deg (tilt about the tip line), TIP_Z 0 (tip-midpoint goal at the table top: the capsules rest on the table,
  the contacts land 1.5-2.5 mm above the plug's mid-plane), GRIP_BACK -1 mm (the tips landed ~5 mm behind the goal: with
  +4 mm the index sat on the overmold's back edge).
- R_hold: the pinch is re-commanded (targets + efforts) every tick through align / push; with no skill on the hand after
  the carry the efforts fell to 0.1 and the fingers opened (dev runs dropped the plug at the align's start).
- PUSH_KI 3, PUSH_CM 20 mm: the push's integral correction cap (6 mm pushed ~8 N and jammed at 4.0 of the 6 mm seat
  depth; 20 mm seats, peak force within C4's 20 N full credit).
- HOME via a back-off knot (IK at release time) + the out knots: EP.CartPath's back step swung the wrist 40 cm up at
  2.3 m/s, and a straight joint path home caught both hands on the table's front edge (52-62 mm off home).
Known weak items (official): M4 3/5 (Chest-LeftArm self-penetration 13 mm during the left hand's home path; LDLJ -11),
M6 0.49/3 (the reach out from under the table is several segments), C3 5.43/6 (tucked ring / middle on the table edge).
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

PROBE = os.environ.get("S37_PROBE")
ENV = os.environ.get

# ---- geometry (chosen) ----
GRIP_BACK = float(ENV("S37_GB", "-0.001"))   # m: pinch centre behind the overmold's centre (the task's rig: grip_back 4 mm)
THETA = float(ENV("S37_TH", "20"))   # deg: the fingers' approach tilted from straight down toward the plug's tip (a
                         # probe: -45..0 solve at the lift / port; the table keeps the fingertips ~1 cm higher at the pick)
DZ = float(ENV("S37_DZ", "0.001"))    # m: the pad-centre goal over the plug's axis: the pad discs (9 spheres, ring r 4.9 mm)
                         # are tilted, their lower rim reaches ~11-14 mm below the pad centres (a probe), so the
                         # lower rim takes the overmold's 6.5 mm side faces while the fingertips clear the table
W_OPEN = 0.045           # m: pad-centre aperture while approaching (overmold 12.4 mm + 2 x ~6 mm pad + ~14 mm margin)
W_TOUCH = float(ENV("S37_WT", "0.025"))         # m: aperture at first touch (12.4 + 2 x ~6 mm): the wrist goal is solved for it (pads centred)
W_CLOSE = float(ENV("S37_WC", "0.014"))   # m: commanded aperture when closed (the grip effort caps the squeeze)
SKEW = float(ENV("S37_SK", "0"))   # deg: the pinch axis turned about the vertical from the plug's width axis
VERT = int(ENV("S37_VERT", "2"))   # 1: the hand turned so the thumb's and index's distal phalanges point straight down
                         # (THETA then tilts them about the pinch axis): the fingertips can then reach the table and the
                         # pads sit ~4 mm over it (with the approach straight down the pads stayed >= 1 cm up)
TIP_DIST = float(ENV("S37_TD", "0.022"))  # m: fingertip distance at first touch (overmold 12.4 mm + the index's 4 mm
                         # and the thumb's 5.5 mm tip radii): the tip line is laid along the plug's width there, centred
TIP_Z = float(ENV("S37_TZ", "0.0"))   # m: the fingertips' midpoint over the table top at the grasp
TIPSHAPE = int(ENV("S52_TIP", "1"))   # 1: PinchShape(tip=True) (see grip())
TIP_OPEN = float(ENV("S52_TO", "0"))   # m: VERT 2's fingertip distance while approaching (plug 12.4 mm + tips)
SETTLE = int(ENV("S52_SET", "0"))   # close the reach on the measured fingertip midpoint (the hand ended
                         # 5-9 mm off the planned grasp, the index past the overmold's back end)
SETTLE_Z = float(ENV("S52_SETZ", "0.0055"))   # m: the settle goal's floor over the table (the capsules rest there)
T_SETTLE = 0.7
RX = float(ENV("S52_RX", "0"))   # deg: VERT 2's tip line tilted about the plug's axis (+: the index end lower; the
                         # thumb's distal capsule r 5.5 mm, the index's 4 mm: both rest on the table at ~3.6 deg)
MEAS = int(ENV("S37_MEAS", "1"))   # 1: the carry's port knot from the measured hand-plug transform after the close
NF = int(ENV("S37_NF", "1"))   # long fingers opposing the thumb: the index alone (with index + middle the two pads lie
                         # ~23 mm apart along the 22 mm overmold: the middle took the cord, the index alone opposed the
                         # thumb 11 mm off its line and the plug yawed out of the pinch)
TRUNK = bool(int(ENV("S52_TRUNK", "1")))   # the carry's IK may lean the trunk (a probe: with the plug turned
                         # 30 deg in the pinch the port pre pose is 47-103 mm off arm-only, 8-25 mm with the trunk)
E_GRIP = float(ENV("S37_EG", "0.45"))     # grip channel effort while holding (0..1)
FT = 0.0                 # m: fingers' IK clearance from the table top (0: the fingertips may rest on it)
VIA_UP, PRE_BACK = 0.05, 0.03   # m: reach via over the plug / pre pose back along the approach
OUT_BACK, OUT_UP = (-0.10, 0.01), (-0.07, 0.07)   # m: wrist knots out of the start under the table: (dy, dz) from
                         # the start, then (y from the table's front edge, z over its top) (seated_hands_under_table: the fingers start ~7 cm under the top's
                         # front edge; a joint path straight to the plug stayed caught under it)
LIFT = 0.03              # m: lift of the plug (E3 needs >= 1 cm)
PRE_OUT, PRE_UP = 0.035, 0.02    # m: end of the carry: tip on the port axis this far out of the mouth and up
MID_OUT, MID_UP = 0.012, 0.004   # m: blended waypoint of the align path
OUT = float(ENV("S37_OUT", "0.004"))   # m: aligned hold: tip on the axis this far out of the mouth (E4: -10..+1 mm)
OVER = float(ENV("S37_OVER", "0.006"))  # m: the push aims this far past the seat (the task's rig: over 6 mm)
PUSH_KI = float(ENV("S52_PKI", "3.0"))   # push integral gain / correction cap (ki 2, cap 6 mm pushed
PUSH_CM = float(ENV("S52_PCM", "0.02"))   # 8.2 N and jammed at 4.0 of the 6 mm seat depth)
SEAT_FRAC = 0.95         # the push ends once the measured tip is this fraction of the full depth in
T_REACH, T_CLOSE, T_CARRY, T_ALIGN, T_PUSH = 2.0, 0.45, 1.5, 0.9, 0.8
T_OPEN, T_BACK, T_HOME = 0.4, 0.6, 1.6
HOME_VIA = int(ENV("S52_HV", "1"))   # home back through the out knots (over the table edge, then down and in
                         # under it): a straight joint path caught both hands on the top's front edge (52-62 mm off)
# left hand: fingertips resting on the screen (feasibility "fingers on its face"; the task's rig: a fingertip press 35 mm from
# the phone's centre away from the port)
L_SPOT = (0.0, 0.035)    # m: phone-local (x, y) of the left fingertips (+y = away from the port)
L_PRESS = 0.002          # m: fingertip goal below the screen (a light press)
L_TILT = 35.0            # deg: fingers pointing down onto the screen
L_SHAPE = {"L_index_mcp_flex": 0.45, "L_index_curl": 0.45, "L_middle_mcp_flex": 0.45, "L_middle_curl": 0.45,
           "L_ring_mcp_flex": 0.5, "L_ring_curl": 0.55, "L_little_mcp_flex": 0.55, "L_little_curl": 0.65,
           "L_thumb_cmc_flex": 0.3, "L_thumb_cmc_abd": 0.6, "L_thumb_cmc_opp": 0.3, "L_thumb_mcp_flex": 0.2,
           "L_thumb_ip_flex": 0.15}
T_LREACH, T_LHOME = 1.8, 1.6


def plug_pose(ctx):
    o = ctx.scene.obj("plug")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def port(ctx):
    """(mouth world, axis into the phone, width axis) from the phone's live frame + its port constants."""
    c = ctx.info["constants"]["objects"]["phone"]["port"]
    o = ctx.scene.obj("phone")
    R = np.asarray(o.R, float)
    p = np.asarray(o.pos, float)
    return (p + R @ np.asarray(c["centre_local"], float), R @ np.asarray(c["axis_local"], float),
            R @ np.asarray(c["width_axis_local"], float))


def plug_const(ctx):
    return ctx.info["constants"]["objects"]["plug"]


def grip_local(ctx):
    pc = plug_const(ctx)
    sh, om = pc["shell"], pc["overmold"]
    return np.array([0.0, 0.0, -(sh[2] + om[2] / 2) - GRIP_BACK])


def plug_target_R(ctx, R_now, ax, wd):
    """Plug orientation at the port: z along the port axis, x along +-the port width (the sign nearest the plug's
    current width axis: USB-C is reversible), y = z x x."""
    x = wd if float(R_now[:, 0] @ wd) >= 0 else -wd
    x = x - (x @ ax) * ax
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(ax, x), ax], 1)


def pinch_frame(ctx, R_plug, sign, theta_deg):
    """World (u thumb->fingers, a approach) for the plug at orientation R_plug: u = sign x the plug's width axis; a in
    the plane normal to u, theta from straight down toward the plug's back (+theta: fingers point back to the cord)."""
    u = sign * R_plug[:, 0]
    down = np.array([0.0, 0.0, -1.0])
    back = -R_plug[:, 2]
    th = math.radians(theta_deg)
    a = math.cos(th) * down + math.sin(th) * back
    a = a - (a @ u) * u
    return u, a / np.linalg.norm(a)


def efforts(side, e):
    return {f"{side}_{f}": e for f in ("thumb", "index", "middle", "ring", "little")}


class TrackProbe(Skill):
    """Diag: mark the R arm / hand tracking error (commanded - measured, deg) and the fingertips' FK offset."""
    name = "track"

    def __init__(self):
        self.claims, self.timeout_s = (), 1.0

    def start(self, ctx):
        k = ctx.kin
        qm = np.asarray(ctx.obs["mj_qpos"], float)
        err = {}
        for n, i in k.index.items():
            v = ctx.cmd.targets[i]
            if n.startswith("R_") and i is not None and k.qadr[i] >= 0:
                e = math.degrees(float(v) - float(qm[k.qadr[i]]))
                if abs(e) > 1.5:
                    err[n[2:]] = round(e, 1)
        k.sync(qm)
        tm = k.fingertips("R").copy()
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        tc = k.fingertips("R").copy()
        k.sync(qm)
        ctx.mark(skill="track", err_deg=err, tip_cmd_minus_meas_mm=np.round(1e3 * (tc[:2] - tm[:2]), 1).tolist())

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


def diag(ctx, q, c):
    """Lowest right-hand geoms (z over the table top, mm) and the pad centres vs the goal pinch centre c."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    m, d = k.m, k.d
    top = float(ctx.info["constants"]["table"]["z_top"])
    rows = []
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not b.startswith("RightHand") or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        x, R, sz, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            low = x[2] - abs(R[2, 2]) * sz[1] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            low = x[2] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            low = x[2] - float(np.abs(R[2, :]) @ sz)
        else:
            low = x[2] - m.geom_rbound[g]
        rows.append((1000 * (low - top), b, int(t)))
    rows.sort()
    if ENV("S37_DIAG") == "2":
        for g in range(m.ngeom):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if b in ("RightHandIndex4", "RightHandIndex4_pad", "RightHandThumb3", "RightHandThumb3_pad"):
                bp = k.body_pose(b)
                print("  GEOM", b, int(m.geom_type[g]), np.round(m.geom_size[g] * 1000, 1), "pos in body",
                      np.round(1000 * bp.R.T @ (d.geom_xpos[g] - bp.p), 1), "con", m.geom_contype[g], m.geom_conaffinity[g])
        pi = k.body_pose("RightHandIndex4_pad")
        bi = k.body_pose("RightHandIndex4")
        print("  PADPOS in Index4", np.round(1000 * bi.R.T @ (pi.p - bi.p), 1))
    print("  DIAG low:", " ".join(f"{b}:{z:.1f}" for z, b, t in rows[:6]))
    S = "RightHand"
    for pb in ("Thumb3_pad", "Index4_pad", "Middle4_pad"):
        pp = k.body_pose(S + pb).p
        print("  DIAG pad", pb, "rel c (mm)", np.round(1000 * (pp - c), 1), "z over top", round(1000 * (pp[2] - top), 1))
    k.sync(ctx.obs["mj_qpos"])


def probe(ctx):
    """Offline IK table (S37_PROBE=1): fingertip-placed pinch (VERT) per thumb side x tilt x skew -> IK err at grasp /
    lift / port pre / out / seat (pos mm / rot deg / keep-out mm)."""
    eg = EP.EdgeGrip(ctx, "R", fingers=NF, flat=False)
    ko = FH.keep_outs(ctx, "R", finger_table_m=FT)
    p0, R0 = plug_pose(ctx)
    mouth, ax, wd = port(ctx)
    wc = w_for_tip_dist(ctx, eg, "R", TIP_DIST) if TIP_DIST > 0 else W_TOUCH
    qt = eg.q(wc)
    cl, ul, dl, dist = tip_geo(ctx, "R", qt)
    cp, up_, _ = eg.shape.frame(wc)
    print("WC", round(wc, 4))
    print("TIPGEO dist", round(dist * 1e3, 1), "skew tip-line vs pad-line deg",
          round(math.degrees(math.acos(abs(float(ul @ up_)))), 1))
    Rt = plug_target_R(ctx, R0, ax, wd)
    full = float(ctx.info["constants"]["objects"]["phone"]["port"]["plug_depth_full"])
    tz = float(ctx.info["constants"]["table"]["z_top"])
    for sign in (-1.0, 1.0):
        for th in [float(x) for x in ENV("S37_PTH", "-40,-20,0,20,40").split(",")]:
            for sk in [float(x) for x in ENV("S37_PSK", "0").split(",")]:
                u0 = sign * R0[:, 0]
                u = FH.rot_about([0, 0, 1.0], math.radians(sk)) @ u0
                d_w = FH.rot_about(u, math.radians(th)) @ np.array([0.0, 0.0, -1.0])
                Rg = FH.frame(ul, u, dl, d_w)
                ct = p0 + R0 @ grip_local(ctx)
                ct[2] = tz + TIP_Z
                Pg = Pose(ct - Rg @ cl, Rg)
                out, seed = [], None
                for nm, tip, R in (("grasp", p0, R0), ("lift", p0 + [0, 0, 0.03], R0),
                                   ("pre", mouth - ax * 0.035 + [0, 0, 0.02], Rt), ("out", mouth - ax * 0.004, Rt),
                                   ("seat", mouth + ax * full, Rt)):
                    P = hand_xform(tip, R, p0, R0, Pg)
                    sol = FH.solve(ctx, "R", P, qt, ko, seed=seed, iters=150, restarts=(seed is None))
                    seed = FH.arm_q(sol, "R", qt)
                    sm = sol.summary()
                    out.append(f"{nm}:{sm['pos_err_final_mm']:.0f}/{sm['rot_err_final_deg']:.0f}/"
                               f"{sm['keepout_violation_mm']:.0f}")
                print("PROBE sign", sign, "th", th, "skew", sk, " ".join(out), flush=True)


def low_geoms(ctx, side, q, n=6):
    """Lowest hand geoms (mm over the table top) at full posture q on the private copy."""
    import mujoco
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    m, d = k.m, k.d
    top = float(ctx.info["constants"]["table"]["z_top"])
    pre = FH.SIDE_NAME[side] + "Hand"
    rows = []
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if not b.startswith(pre) or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        x, R, sz, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            low = x[2] - abs(R[2, 2]) * sz[1] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            low = x[2] - sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            low = x[2] - float(np.abs(R[2, :]) @ sz)
        else:
            low = x[2] - m.geom_rbound[g]
        rows.append((1000 * (low - top), b.replace(pre, "")))
    rows.sort()
    best = {}
    for z, b in rows:
        best.setdefault(b, z)
    k.sync(ctx.obs["mj_qpos"])
    return " ".join(f"{b}:{z:.1f}" for b, z in list(best.items())[:n])


def tuck(q, side):
    """S52_TUCK='m,c': the non-pinching long fingers' (mcp_flex, curl) override."""
    t = ENV("S52_TUCK")
    if not t:
        return q
    mf, cu = (float(x) for x in t.split(","))
    q = dict(q)
    for f in ("middle", "ring", "little")[NF - 1:]:
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"] = mf, cu
    return q


def probe2(ctx):
    """S52_PROBE=1: the tip-line pinch (VERT 2) grasp IK per tilt x tip height: errors, lowest geoms, tightest joints."""
    eg = EP.EdgeGrip(ctx, "R", fingers=NF, flat=False)
    p0, R0 = plug_pose(ctx)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    sign = 1.0 if R0[1, 0] >= 0 else -1.0
    for ft in [float(x) for x in ENV("S52_FT", "0").split(",")]:
        ko = FH.keep_outs(ctx, "R", finger_table_m=ft)
        for td in [float(x) for x in ENV("S52_TD", "0.026").split(",")]:
            wc = w_for_tip_dist(ctx, eg, "R", td)
            qt = tuck(eg.q(wc), "R")
            cl, ul, dl, dist = tip_geo(ctx, "R", qt)
            print(f"PROBE2 ft {ft} td {td} wc {wc:.4f} ul.dl {float(ul @ dl):.2f}", flush=True)
            for th in [float(x) for x in ENV("S52_TH", "0,20,40").split(",")]:
                for tzz in [float(x) for x in ENV("S52_TZ", "0.002").split(",")]:
                    u = sign * R0[:, 0]
                    d_w = FH.rot_about(u, math.radians(th)) @ np.array([0.0, 0.0, -1.0])
                    Rg = FH.frame(ul, u, dl, d_w)
                    ct = p0 + R0 @ grip_local(ctx)
                    ct[2] = tz + tzz
                    Pg = Pose(ct - Rg @ cl, Rg)
                    sol = FH.solve(ctx, "R", Pg, qt, ko, iters=200, restarts=True)
                    sm = sol.summary()
                    q = FH.arm_q(sol, "R", qt)
                    k = ctx.kin
                    k.sync(ctx.obs["mj_qpos"])
                    k.set_commanded(q)
                    k._fk()
                    W = k.wrist("R")
                    tips = k.fingertips("R")
                    ev = 1000 * (np.asarray(W.p) - Pg.p)
                    tipz = [round(1000 * (float(tips[i][2]) - tz), 1) for i in (0, 1)]
                    mg = sorted(sol.margins.items(), key=lambda kv: kv[1])[:3]
                    print(f"  th {th:5.1f} tz {tzz:.3f} err {sm['pos_err_final_mm']:.1f}/{sm['rot_err_final_deg']:.1f}/"
                          f"{sm['keepout_violation_mm']:.1f} evec {np.round(ev, 1).tolist()} tipz {tipz} | "
                          f"{low_geoms(ctx, 'R', q)} | {[(a, round(b, 1)) for a, b in mg]}", flush=True)


def probe3(ctx):
    """S52_PROBE=3: tip-line pinch: grasp / lift / port pre / out / seat IK per sign x tilt x tip height x trunk."""
    eg = EP.EdgeGrip(ctx, "R", fingers=NF, flat=False)
    p0, R0 = plug_pose(ctx)
    mouth, ax, wd = port(ctx)
    Rt = plug_target_R(ctx, R0, ax, wd)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    full = float(ctx.info["constants"]["objects"]["phone"]["port"]["plug_depth_full"])
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    td = float(ENV("S52_TD", "0.022"))
    wc = w_for_tip_dist(ctx, eg, "R", td)
    qt = tuck(eg.q(wc), "R")
    cl, ul, dl, dist = tip_geo(ctx, "R", qt)
    s0 = 1.0 if R0[1, 0] >= 0 else -1.0
    for sign in [s0 * float(x) for x in ENV("S52_SIGN", "1").split(",")]:
        for trunk in [bool(int(x)) for x in ENV("S52_TRUNK", "0").split(",")]:
            for th in [float(x) for x in ENV("S52_TH", "10,20,30,40").split(",")]:
                for rx in [float(x) for x in ENV("S52_RX", "0").split(",")]:
                    for tzz in [float(x) for x in ENV("S52_TZ", "0.007").split(",")]:
                        u = sign * R0[:, 0]
                        u = FH.rot_about(R0[:, 2], math.radians(rx)) @ u       # tilt the tip line about the plug axis
                        d_w = FH.rot_about(u, math.radians(th)) @ np.array([0.0, 0.0, -1.0])
                        Rg = FH.frame(ul, u, dl, d_w)
                        ct = p0 + R0 @ grip_local(ctx)
                        ct[2] = tz + tzz
                        Pg = Pose(ct - Rg @ cl, Rg)
                        if ENV("S52_V1"):        # the earlier VERT=1 grasp (pad line along u, DZ over the axis)
                            cl1, ul1, _ = eg.shape.frame(W_TOUCH)
                            _, _, dl1, _ = tip_geo(ctx, "R", eg.q(W_TOUCH))
                            Rg = FH.frame(ul1, u, dl1, d_w)
                            ct = p0 + R0 @ grip_local(ctx) + np.array([0, 0, DZ])
                            Pg = Pose(ct - Rg @ cl1, Rg)
                        dy = math.radians(float(ENV("S52_DY", "0")))   # the plug's yaw in the closed pinch
                        Rz = FH.rot_about([0, 0, 1.0], dy)
                        p1, R1 = ct + Rz @ (p0 - ct), Rz @ R0
                        Rt1 = plug_target_R(ctx, R1, ax, wd)
                        out, seed = [], None
                        for nm, tip, R in (("grasp", p1, R1), ("lift", p1 + [0, 0, 0.03], R1),
                                           ("pre", mouth - ax * 0.035 + [0, 0, 0.02], Rt1), ("out", mouth - ax * 0.004, Rt1),
                                           ("seat", mouth + ax * full, Rt1)):
                            P = hand_xform(tip, R, p1, R1, Pg)
                            sol = FH.solve(ctx, "R", P, qt, ko, seed=seed, iters=150, restarts=(seed is None),
                                           trunk=trunk)
                            seed = FH.arm_q(sol, "R", qt)
                            sm = sol.summary()
                            mg = min(sol.margins.items(), key=lambda kv: kv[1]) if sol.margins else ("", 0)
                            out.append(f"{nm}:{sm['pos_err_final_mm']:.0f}/{sm['rot_err_final_deg']:.0f}"
                                       + (f"({mg[0][2:]})" if nm in ("grasp", "seat") else ""))
                        print(f"PROBE3 sign {sign:+.0f} trunk {int(trunk)} th {th:5.1f} rx {rx:4.0f} tz {tzz:.3f} "
                              + " ".join(out), flush=True)


def hand_xform(tip_t, R_t, p0, R0, P):
    """Wrist pose P (grasping a plug at tip p0 / R0) carried rigidly with the plug to tip_t / R_t."""
    Rr = R_t @ R0.T
    return Pose(tip_t + Rr @ (np.asarray(P.p, float) - p0), Rr @ np.asarray(P.R, float))


def seated_now(ctx, frac=SEAT_FRAC):
    mouth, ax, _ = port(ctx)
    p, R = plug_pose(ctx)
    full = float(ctx.info["constants"]["objects"]["phone"]["port"]["plug_depth_full"])
    rel = p - mouth
    dep = float(rel @ ax)
    lat = float(np.linalg.norm(rel - dep * ax))
    return dep >= frac * full and lat <= 0.0009


def init_q(ctx, side):
    """The start posture's arm + hand targets (home goal)."""
    init = ctx.info["init_targets"]
    names = FH.arm_names(ctx.info, side) + FH.hand_names(ctx.info, side)
    return {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}


def tip_mid(ctx):
    """Measured thumb / index fingertip midpoint (FK of obs on the private copy)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    t = k.fingertips("R")
    return 0.5 * (np.asarray(t[0], float) + np.asarray(t[1], float))


def tip_point(ctx):
    return plug_pose(ctx)[0]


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


def out_knots(ctx, side, ko, seed):
    """Two IK knots that take the hand back out from under the table's front edge, then up over it, in the start's
    wrist attitude (palm down, fingers forward); solved backward from the reach's next knot (one branch)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(side)
    w0, R0 = np.asarray(W.p, float), np.asarray(W.R, float)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    edge = float(min(y for x, y in ctx.info["constants"]["table"]["polygon"]))
    goals = [np.array([w0[0], w0[1] + OUT_BACK[0], w0[2] + OUT_BACK[1]]),
             np.array([w0[0], edge + OUT_UP[0], tz + OUT_UP[1]])]
    out, q = [], None                 # forward from the start posture (solved backward from the via: 71 mm off)
    for g in goals:
        s_ = FH.solve(ctx, side, Pose(g, R0), None, ko, seed=q, iters=80, restarts=False, w_rot=0.2)
        q = EP.arm_only(ctx, side, FH.arm_q(s_, side))
        out.append((q, s_.summary()))
    return out


def tip_geo(ctx, side, q):
    """Thumb / index fingertip geometry (wrist frame) at hand posture q: (tips' midpoint, unit thumb tip -> index tip,
    mean distal direction (IP / DIP joint -> fingertip), tip distance m). The pinch is placed by the fingertips: with the
    distal phalanges pointing down they reach the table and take the plug's 6.5 mm side faces low."""
    k, S = ctx.kin, FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    W = k.wrist(side)
    tips = k.fingertips(side)
    tt, ti = np.asarray(tips[0], float), np.asarray(tips[1], float)
    d = FH.unit(tt - k.body_pose(f"{S}HandThumb3").p) + FH.unit(ti - k.body_pose(f"{S}HandIndex4").p)
    k.sync(ctx.obs["mj_qpos"])
    L = lambda v: W.R.T @ (v - W.p)   # noqa: E731
    return L(0.5 * (tt + ti)), W.R.T @ FH.unit(ti - tt), W.R.T @ FH.unit(d), float(np.linalg.norm(ti - tt))


def w_for_tip_dist(ctx, eg, side, target):
    """The pinch aperture (PinchShape w) at which the thumb and index fingertips are `target` m apart (bisection)."""
    lo, hi = 0.012, 0.06
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if tip_geo(ctx, side, eg.q(mid))[3] < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rotvec_of(R):
    """(unit axis, angle rad) of a rotation matrix."""
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if ang < 1e-6:
        return np.array([0.0, 0.0, 1.0]), 0.0
    ax_ = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return ax_ / np.linalg.norm(ax_), ang


class TurnCartPath(EP.CartPath):
    """EP.CartPath whose wrist turn (axis, angle, pivot) is computed when it starts (from the measured plug)."""

    def __init__(self, *args, turn_fn=None, **kw):
        super().__init__(*args, **kw)
        self.turn_fn = turn_fn

    def start(self, ctx):
        self.turn = self.turn_fn(ctx)
        ctx.mark(skill=self.name, event="turn", axis=np.round(self.turn[0], 3).tolist(),
                 deg=round(math.degrees(self.turn[1]), 1))
        super().start(ctx)


def grip(ctx):
    eg = EP.EdgeGrip(ctx, "R", fingers=NF, flat=False)
    if TIPSHAPE:     # the tip pinch (thumb CMC abduction <= 55 deg: the actuator stalls ~10 deg short of more,
        eg.shape = PP.PinchShape.of(ctx, "R", tip=True)   # thumb tip 13 mm off the plan with the default shape)
    return eg


def plan_right(ctx):
    eg = grip(ctx)
    qo, qt, qc = eg.q(W_OPEN), eg.q(W_TOUCH), eg.q(W_CLOSE)
    ko = FH.keep_outs(ctx, "R", finger_table_m=FT)
    p0, R0 = plug_pose(ctx)
    mouth, ax, wd = port(ctx)
    sign = 1.0 if R0[1, 0] >= 0 else -1.0          # thumb on the near side (u = thumb -> fingers along +y)
    u, a = pinch_frame(ctx, R0, sign, THETA)
    up = np.array([0.0, 0.0, 1.0])
    c = p0 + R0 @ grip_local(ctx) + DZ * up
    Pg = eg.wrist(c, u, a, W_TOUCH)
    if SKEW:
        u = FH.rot_about([0.0, 0.0, 1.0], math.radians(SKEW)) @ u
    if VERT == 1:                      # pad line along u, the distal phalanges straight down (grasped, lifted)
        wc = W_TOUCH
        qt = eg.q(wc)
        cl, ul, _ = eg.shape.frame(wc)
        _, _, dl, dist = tip_geo(ctx, "R", qt)
        d_w = FH.rot_about(u, math.radians(THETA)) @ np.array([0.0, 0.0, -1.0])
        Rg = FH.frame(ul, u, dl, d_w)
        Pg = Pose(c - Rg @ cl, Rg)
        a = FH.unit(Rg @ (cl - (cl @ ul) * ul))
    elif VERT == 2:                    # fingertip line along u at the touch aperture
        wc = w_for_tip_dist(ctx, eg, "R", TIP_DIST) if TIP_DIST > 0 else W_TOUCH
        qt = eg.q(wc)
        cl, ul, dl, dist = tip_geo(ctx, "R", qt)
        u = FH.rot_about(R0[:, 2], math.radians(RX)) @ u      # the tip line tilted about the plug's axis
        if TIP_OPEN > 0:               # approach only this wide (the PinchShape opened to W_OPEN reaches its long
            qo = eg.q(w_for_tip_dist(ctx, eg, "R", TIP_OPEN))   # fingers down past the tips: grasp IK 12 mm)
        d_w = FH.rot_about(u, math.radians(THETA)) @ np.array([0.0, 0.0, -1.0])
        Rg = FH.frame(ul, u, dl, d_w)
        tz = float(ctx.info["constants"]["table"]["z_top"])
        ct = p0 + R0 @ grip_local(ctx)
        ct[2] = tz + TIP_Z
        Pg = Pose(ct - Rg @ cl, Rg)
        a = FH.unit(Rg @ (cl - (cl @ ul) * ul))
    if VERT:
        ctx.mark(skill="tipgeo", tip_dist_mm=round(1e3 * dist, 1), w_touch=round(wc, 4))

    Rt = plug_target_R(ctx, R0, ax, wd)
    poses = {"grasp": Pg,
             "pre": Pose(Pg.p - a * PRE_BACK, Pg.R),
             "via": Pose(Pg.p - a * PRE_BACK + up * VIA_UP, Pg.R),
             "lift": Pose(Pg.p + up * LIFT, Pg.R),
             "port_pre": hand_xform(mouth - ax * PRE_OUT + up * PRE_UP, Rt, p0, R0, Pg)}
    sol = FH.solve(ctx, "R", Pg, qo, ko, iters=200, restarts=True)
    qg = FH.arm_q(sol, "R", qo)
    res = {"grasp": (qg, sol.summary())}
    for nm, hq in (("pre", qo), ("via", qo)):
        s_ = FH.solve(ctx, "R", poses[nm], hq, ko, seed=res["grasp" if nm == "pre" else "pre"][0], iters=80,
                      restarts=False)
        res[nm] = (FH.arm_q(s_, "R", hq), s_.summary())
    (res["out1"], res["out2"]) = out_knots(ctx, "R", ko, res["via"][0])
    seed = dict(qg, **qc)
    for nm in ("lift", "port_pre"):
        s_ = FH.solve(ctx, "R", poses[nm], qc, ko, seed=seed, iters=80, restarts=False)
        seed = FH.arm_q(s_, "R", qc)
        res[nm] = (seed, s_.summary())
    ctx.mark(skill="plan", side="R", sign=sign, ik={n: (round(s_["pos_err_final_mm"], 1),
                                                        round(s_["rot_err_final_deg"], 1),
                                                        round(s_["keepout_violation_mm"], 1)) for n, (q, s_) in res.items()})
    if ENV("S52_DIAG"):                # tips in the plug frame (mm: x width, y thickness, z axis) at the grasp
        k = ctx.kin
        for nm_, hq in (("open", qo), ("touch", qt), ("close", qc)):
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(dict(res["grasp"][0], **hq))
            k._fk()
            tips = k.fingertips("R")
            ctx.mark(skill="diag_tips", shape=nm_, thumb=np.round(1e3 * R0.T @ (tips[0] - p0), 1).tolist(),
                     index=np.round(1e3 * R0.T @ (tips[1] - p0), 1).tolist(),
                     links={n_: np.round(k.body_pose("RightHand" + n_).p, 4).tolist() for n_ in ("", "Thumb3", "Index4")},
                     low=low_geoms(ctx, "R", dict(res["grasp"][0], **hq)))
        k.sync(ctx.obs["mj_qpos"])
    if ENV("S37_DIAG"):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(res["grasp"][0])
        k._fk()
        ctx.mark(skill="diag", grasp_links={n: np.round(k.body_pose(n).p, 4).tolist() for n in
                                            ("RightHand", "RightHandThumb3", "RightHandIndex4", "RightHandMiddle4")},
                 Pg=np.round(Pg.p, 4).tolist())
        k.sync(ctx.obs["mj_qpos"])
    full = float(ctx.info["constants"]["objects"]["phone"]["port"]["plug_depth_full"])

    def align_wps(ctx):
        m_, ax_, _ = port(ctx)
        return [m_ - ax_ * MID_OUT + up * MID_UP, m_ - ax_ * OUT]

    def push_wps(ctx):
        m_, ax_, _ = port(ctx)
        return [m_ + ax_ * (full + OVER)]

    def back_wps(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        w = np.asarray(k.wrist("R").p, float)
        _, ax_, _ = port(ctx)
        return [w - ax_ * 0.025 + up * 0.04]

    def home_knots(ctx):
        """Back off the phone (wrist 2.5 cm out along the port axis, 4 cm up: IK from the measured wrist), then
        over the table edge and in under it through the out knots, to the start posture (the EP.CartPath back
        step swung the wrist 40 cm up at 2.3 m/s)."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist("R")
        _, ax_, _ = port(ctx)
        P = Pose(np.asarray(W.p, float) - ax_ * 0.025 + up * 0.04, np.asarray(W.R, float))
        s_ = FH.solve(ctx, "R", P, qo, ko, iters=80, restarts=False)
        ctx.mark(skill="home_ik", err=round(s_.summary()["pos_err_final_mm"], 1))
        return [FH.arm_q(s_, "R", qo), res["out2"][0], res["out1"][0], init_q(ctx, "R")]

    E = efforts("R", E_GRIP)
    z_rest = float(p0[2])
    k = ctx.kin                        # the open hand's fingertip midpoint at the planned grasp (world)
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(dict(res["grasp"][0], **qo))
    k._fk()
    tips_ = k.fingertips("R")
    mid_goal = 0.5 * (np.asarray(tips_[0], float) + np.asarray(tips_[1], float))
    k.sync(ctx.obs["mj_qpos"])
    mid_goal[2] = max(mid_goal[2], float(ctx.info["constants"]["table"]["z_top"]) + SETTLE_Z)

    def settle_wps(ctx):               # descend from the pre pose along the fingers, closed on the measured tips
        return [mid_goal - a * PRE_BACK * 0.4, mid_goal]

    def carry_knots(ctx):
        """[lift, port pre] from the MEASURED hand-plug transform after the close (the pinch turns the plug ~20-30 deg
        about the vertical as it closes): the port pre pose puts the plug, as held, on the port axis."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        Wm = k.wrist("R")
        pm, Rm = plug_pose(ctx)
        p_rel, R_rel = Wm.R.T @ (pm - Wm.p), Wm.R.T @ Rm
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        Wc = k.wrist("R")
        k.sync(ctx.obs["mj_qpos"])
        m_, ax_, wd_ = port(ctx)
        Rt_ = plug_target_R(ctx, Rm, ax_, wd_)
        Rw = Rt_ @ R_rel.T
        Pp = Pose(m_ - ax_ * PRE_OUT + up * PRE_UP - Rw @ p_rel, Rw)
        Pl = Pose(np.asarray(Wc.p, float) + up * LIFT, np.asarray(Wc.R, float))
        out, seed = [], None
        for nm, P in (("lift", Pl), ("port_pre", Pp)):
            s_ = FH.solve(ctx, "R", P, qc, ko, seed=seed, iters=100, restarts=False, trunk=TRUNK)
            seed = FH.arm_q(s_, "R", qc)
            out.append(seed)
            sm = s_.summary()
            ctx.mark(skill="carry_ik", knot=nm, err=(round(sm["pos_err_final_mm"], 1), round(sm["rot_err_final_deg"], 1)))
        return out

    def align_turn(ctx):
        pm, Rm = plug_pose(ctx)
        m_, ax_, wd_ = port(ctx)
        axis, ang = rotvec_of(plug_target_R(ctx, Rm, ax_, wd_) @ Rm.T)
        return axis, ang, pm.copy()

    def dropped(ctx):          # the plug is not in the hand at the end of the carry: no align / push into the phone
        return (ctx.blackboard.get("steps", {}).get("R_carry") == "done"
                and float(plug_pose(ctx)[0][2]) < z_rest + 0.008)

    return [
        Step("R_reach", FH.JointPath("R", [res[n][0] for n in ("out1", "out2", "via", "pre")
                                           + (() if SETTLE else ("grasp",))], T_REACH, name="reach"), lane="R"),
        Step("R_settle", EP.CartPath("R", settle_wps, T_SETTLE, point=tip_mid, ki=6.0, corr_max=0.015, hold_s=0.15,
                                     settle_tol=0.0015, name="settle"), lane="R", after="R_reach",
             skip_if=lambda c: not SETTLE),
        Step("R_track", TrackProbe(), lane="R", after="R_settle"),
        Step("R_close", FH.HandTo("R", qc, T_CLOSE, efforts=E, name="close"), lane="R", after="R_track"),
        Step("R_carry", FH.JointPath("R", carry_knots if MEAS else [res["lift"][0], res["port_pre"][0]], T_CARRY, efforts=E,
                                     name="carry"),
             lane="R", after="R_close"),
        Step("R_check", Rest(0.05), lane="R", after="R_carry"),
        # keep the pinch commanded (targets + efforts every tick) through align / push: with no skill on the hand
        # after the carry the efforts fell to 0.1 and the fingers opened 0.25 s later (the plug dropped in dev runs)
        Step("R_hold", FH.HandTo("R", qc, 0.05, efforts=E, hold_until=flag("r_hold_end"), timeout_s=20.0,
                                 name="hold"), lane="RH", after="R_carry"),
        Step("R_align", TurnCartPath("R", align_wps, T_ALIGN, point=tip_point, ki=5.0, corr_max=0.03, hold_s=0.25,
                                     settle_tol=0.0008, name="align", turn_fn=align_turn), lane="R", after="R_check", skip_if=dropped),
        Step("R_push", EP.CartPath("R", push_wps, T_PUSH, point=tip_point, ki=PUSH_KI, corr_max=PUSH_CM,
                                   until=seated_now, hold_s=0.3, name="push"), lane="R", after="R_align",
             skip_if=lambda c: c.blackboard.get("steps", {}).get("R_align") == "skipped"),
        Step("R_seatwait", Rest(0.25), lane="R", after="R_push"),
        Step("R_hold_end", SetFlag("r_hold_end"), lane="R", after="R_seatwait"),
        Step("R_open", FH.HandTo("R", qo, T_OPEN, efforts=efforts("R", 0.1), name="open"), lane="R",
             after="R_hold_end"),
        Step("R_released", SetFlag("r_released"), lane="R", after="R_open"),
        Step("R_home", FH.JointPath("R", home_knots, T_BACK + T_HOME + 0.6, name="home"), lane="R",
             after="R_released"),
    ]


def plan_left(ctx):
    k = ctx.kin
    hg = FH.HandGeo(ctx, "L", L_SHAPE)
    f_loc = hg.fingers_dir()
    across = FH.unit(hg.little_knuckle - hg.knuckle)
    n_loc = FH.unit(np.cross(across, f_loc))       # palmar normal (left hand)
    tip_loc = 0.5 * (hg.tip["index"] + hg.tip["middle"])
    o = ctx.scene.obj("phone")
    Rp, pp = np.asarray(o.R, float), np.asarray(o.pos, float)
    top = float(ctx.info["constants"]["objects"]["phone"]["height"])
    spot = pp + Rp @ np.array([L_SPOT[0], L_SPOT[1], top])
    k.sync(ctx.obs["mj_qpos"])
    sh = np.asarray(k.body_pose("LeftArm").p, float)
    hd = spot - sh
    hd[2] = 0.0
    hd = FH.unit(hd)
    tl = math.radians(L_TILT)
    f_w = math.cos(tl) * hd + math.sin(tl) * np.array([0.0, 0.0, -1.0])
    R = FH.frame(f_loc, f_w, n_loc, np.array([0.0, 0.0, -1.0]))
    goal = spot - np.array([0.0, 0.0, L_PRESS])
    Pp = Pose(goal - R @ tip_loc, R)
    Ppre = Pose(Pp.p + np.array([0.0, 0.0, 0.03]) - hd * 0.02, R)
    ko = FH.keep_outs(ctx, "L")
    s1 = FH.solve(ctx, "L", Pp, L_SHAPE, ko, iters=200, restarts=True)
    q1 = FH.arm_q(s1, "L", L_SHAPE)
    s0 = FH.solve(ctx, "L", Ppre, L_SHAPE, ko, seed=q1, iters=80, restarts=False)
    q0 = FH.arm_q(s0, "L", L_SHAPE)
    (o1, _), (o2, _) = out_knots(ctx, "L", ko, q0)
    ctx.mark(skill="plan", side="L", ik={n: (round(s_.summary()["pos_err_final_mm"], 1),
                                             round(s_.summary()["rot_err_final_deg"], 1)) for n, s_ in
                                         (("pre", s0), ("press", s1))})
    return [
        Step("L_reach", FH.JointPath("L", [o1, o2, q0, q1], T_LREACH, name="lreach"), lane="L"),
        Step("L_home", FH.JointPath("L", [o2, o1, init_q(ctx, "L")], T_LHOME + 0.6, name="lhome") if HOME_VIA
             else FH.JointHome("L", T_LHOME), lane="L", after="R_released"),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        if ENV("S52_PROBE"):
            (probe3 if ENV("S52_PROBE") == "3" else probe2)(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if PROBE:
            probe(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        steps = plan_left(ctx) + plan_right(ctx)
        steps.append(Step("rest", Rest(1.5), lane="watch", after="R_home"))
        return Plan(*steps)


FH.dump_log_hook(Policy)
