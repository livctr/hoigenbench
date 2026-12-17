"""Reference plan for laptop_charger (ADL-098, seated; 2026-11-22), body v4.

Approach: the RIGHT index opens the lid (LidFollow, three phases, closed on the MEASURED lid angle and the measured
index tip cap, in the laptop frame frozen when the lid step starts):
  A corner lift: the 8 mm index tip cap cannot get under the 3 mm overhang (the gap under the lid is 7 mm), so it presses
    the lid's bottom front corner from in front / below and lifts it by friction to 10 deg (press along the contact
    normal + a 2.5 deg lead over the measured angle + a bounded integral; the goal is anchored on the measured lid, so a
    slipped cap comes back onto the corner);
  B tuck: the lid rests on its hinge friction (0.55 N m > its 0.47 N m gravity moment); the cap dips, slides under the
    lip and comes up to the bottom face with no force (sliding under a loaded lid dragged the base back);
  C push: the cap under the face ~2-4 cm inside the lip pushes the lid along its arc to 114 deg (minimum jerk, lead
    6 deg over the measured angle, integral), then the hand backs off along the face normal and goes home.
The LEFT hand (phone_charger's recipe, mirrored): a thumb-index TIP pinch of the plug's overmold, lift, carry to a
pre pose on the port's axis (IK from the MEASURED hand-plug transform after the close), turn and servo the measured plug
tip onto the axis 4 mm out of the mouth, push straight in until seated, let go, back off and home through the out knots
(with the start hand shape). The left hand starts when the right reach ends; its arm stiffness is first set back to
1.0 (SetStiff: the executor rests an unclaimed lap arm at 0.5 and nothing restores it).

Reads only `info` / `obs` / the policy's private kinematic copy (ctx.kin): the laptop's and plug's live frames, the
lid angle (obs extra laptop_lid_q), the port / lid constants; every arm posture from IK (kin.solve) or damped Jacobian
steps on ctx.kin; only hand shapes are constants. No simulator state, no glue.

    python reference/run_ref.py laptop_charger reference/laptop_charger/plan.py runs/laptop_charger

Chosen constants: see their definitions (the S58_* / S63_* env knobs are dev-only; defaults = the official run).

STATE (2026-11-22): full plan on the official start: 86.89, E1-E8, audit OK, base slide 1.6 mm, lid 102 deg.
Known weak: E9 (left thumb jammed on the thigh at home, fixed later by the start hand shape on the out knots), C4 (right
thumb on the table's front edge during the tuck), M6 / M4 LDLJ -11 (reach + settle).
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
PROBE = ENV("S58_PROBE")
STAGE = ENV("S58_STAGE", "full")      # dev: "lid" (right hand only), "plug" (left hand only), "full"

# ---- plug (left hand; phone_charger's constants, see that plan's docstring) ----
PS = "L"
GRIP_BACK = float(ENV("S58_GB", "-0.001"))
THETA = float(ENV("S58_TH", "-20"))   # the mirror of phone_charger's +20 (plan-time probe: -20 grasp IK 1.1 mm, +20 10.6 mm)
W_OPEN, W_CLOSE = 0.045, float(ENV("S58_WC", "0.014"))
TIP_DIST = float(ENV("S58_TD", "0.022"))
TIP_Z = float(ENV("S58_TZ", "0.005"))   # tip sites 5 mm over the table (capsules ~4 mm: tz 0 -> 6 mm IK)
NF = 1
TRUNK = bool(int(ENV("S58_TRUNK", "1")))
E_GRIP = float(ENV("S58_EG", "0.45"))
FT = 0.0
VIA_UP, PRE_BACK = 0.05, 0.03
OUT_BACK, OUT_UP = (-0.10, 0.01), (-0.07, 0.07)
LIFT = 0.03
PRE_OUT, PRE_UP = 0.035, 0.02
MID_OUT, MID_UP = 0.012, 0.004
OUT = 0.004
OVER = float(ENV("S58_OVER", "0.006"))
PUSH_KI, PUSH_CM = float(ENV("S58_PKI", "3.0")), float(ENV("S58_PCM", "0.02"))
SEAT_FRAC = 0.95
T_REACH, T_CLOSE, T_CARRY, T_ALIGN, T_PUSH = 2.0, 0.45, 1.5, 0.9, 0.8
T_OPEN, T_BACK, T_HOME = 0.4, 0.6, 1.6

# ---- lid (right hand) ----
LS = "R"
# lifting hand: the index hooked (its distal phalanx points down-forward when the hand is level, so its tip reaches the
# lid's 6.5 mm-high lip over the table without the thick middle phalanx (r 8.3 mm) touching it), the other fingers curled
# out of the way, the thumb tucked beside the index
FIST = [float(x) for x in ENV("S58_FIST", "1.3,2.2").split(",")]   # the other long fingers curled into the palm (lid9:
                                                                     # the half-curled middle's tip hit the table)


TH = [float(x) for x in ENV("S58_THUMB", "0.1,0.5,0.3,0.3,0.3").split(",")]   # thumb laid along the index's side
                                                                     # (lid11: the abducted thumb pried on the table, 25 N)


def _lid_shape(mcp, curl):
    return {"R_index_mcp_flex": mcp, "R_index_curl": curl, "R_middle_mcp_flex": FIST[0], "R_middle_curl": FIST[1],
            "R_ring_mcp_flex": FIST[0], "R_ring_curl": FIST[1], "R_little_mcp_flex": FIST[0], "R_little_curl": FIST[1],
            "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": TH[0], "R_thumb_cmc_abd": TH[1], "R_thumb_cmc_opp": TH[2],
            "R_thumb_mcp_flex": TH[3], "R_thumb_ip_flex": TH[4]}


_IC = [float(x) for x in ENV("S58_IDX", "0.25,0.7,0.2,0.45,0.15,0.2").split(",")]
LID_SHAPES = {"hook": _lid_shape(_IC[0], _IC[1]), "mid": _lid_shape(_IC[2], _IC[3]), "flat": _lid_shape(_IC[4], _IC[5])}
LID_Q = LID_SHAPES["flat"]
# knots: (lid angle deg, contact distance from the hinge along the lid (0 = the lip), distal-phalanx pitch deg (+ =
# pointing down), tip-site offset from the face m (0.004 = the phalanx's side on the face, 0 = its end), press m, shape)
_Q = [float(x) for x in ENV("S58_QS", "0,3,15,40,70,95,114").split(",")]
_A = [float(x) for x in ENV("S58_ALPHA", "55,50,45,25,-10,5,20").split(",")]
_R = [float(x) for x in ENV("S58_RAD", "0,0.208,0.208,0.195,0.185,0.18,0.18").split(",")]
_O = [float(x) for x in ENV("S58_OFF", "0.004,0.004,0.004,0.004,0.0,0.0,0.0").split(",")]
_PR = [float(x) for x in ENV("S58_PRESS", "0.001,0.003,0.004,0.005,0.006,0.006,0.006").split(",")]
_SH = ENV("S58_SHAPES", "hook,hook,hook,mid,flat,flat,flat").split(",")
LID_KNOTS = [(qd, _R[i], _A[i], _O[i], _PR[i], _SH[i]) for i, qd in enumerate(_Q)]
YAW = float(ENV("S58_YAW", "0"))      # deg: the fingers turned toward the left from straight forward (the right arm
                                       # reaches from the right of the laptop's centre line)
ROLL = [float(x) for x in ENV("S58_ROLL", "50,50,45,25,0,0,0").split(",")]   # deg per knot: the hand's ulnar side
                                       # raised (the curled middle's tip hit the table at the lip with a level hand, lid2)
LIP_IN = 0.001                         # m: the tip's goal behind the lip edge (under the lid) once it has risen
T_LREACH, T_LID, T_LBACK, T_LHOME = 1.6, float(ENV("S58_TLID", "2.6")), 0.5, 1.6
PRE_OFF = np.array([0.0, -0.03, 0.02])   # m: the reach ends 2.5 cm in front of the lip at the tip's goal height; the
                                         # settle servoes the tip down there, then forward under the lip (lid6: arriving
                                         # high, the tip pressed the lip's front face and friction held it there)
CAP_FRONT = float(ENV("S58_CAPF", "0.0045"))   # m: the tip cap's centre this far in front of the lid's bottom corner
CAP_LIFT = float(ENV("S58_CAPL", "0.0"))    # m: ... its bottom this far over the table (the corner is 6.5 mm up: a
                                               # 4 mm cap touches it from below-front, contact normal ~25-39 deg up)
LIFT_DIR = np.array([0.0, float(ENV("S58_LDY", "0.006")), float(ENV("S58_LDZ", "0.014"))])   # m: the first lift
                                               # move, up and toward the lid (within the friction cone of the corner
                                               # contact: straight up slides off it toward the person)
SET_KI, SET_CM = float(ENV("S58_SKI", "6.0")), float(ENV("S58_SCM", "0.02"))
LEAD = float(ENV("S58_LEAD", "6"))     # deg: the cap's goal runs this far ahead of the measured lid angle (the push)
CORNER_FRONT, CORNER_BELOW = float(ENV("S58_CF", "0.0")), float(ENV("S58_CB", "0.0025"))   # m: the cap's goal at the corner: in front of it / below its bottom face
                                       # (cap r 4 mm: ~1 mm into the corner, the contact normal ~40 deg up)
CORR_Y = float(ENV("S58_CY", "0.002"))
CY_ALL = int(ENV("S58_CYALL", "1"))   # the y clip in every phase (lid16: under the lid the y integral shoved the
                                       # laptop back 12 cm)
CY_Q = float(ENV("S63_CYQ", "40"))   # deg: the y clip ends here (lid1: at 98 deg the clipped push stalled)
UNDER_MEAS = int(ENV("S58_UM", "1"))   # the corner -> under-face switch follows the measured lid angle (lid14: on q_cmd
                                       # the goal went under a lid still at 6 deg and the push slid the base 34 mm)
Q_UNDER = tuple(float(x) for x in ENV("S58_QU", "2.5,8.0").split(","))                   # deg: the goal moves from the corner to under the face over this lid range
UNDER_IN = 0.006                       # m: under the face this far inside the lip (r = lip - UNDER_IN) up to 40 deg
T_SETTLE, T_LIFT = 0.9, float(ENV("S58_TLIFT", "0.8"))
N_LIFT = int(ENV("S58_NLIFT", "3"))    # knots 1..N_LIFT by the closed-loop lift (CartPath on the measured tip)
LIFT_KI, LIFT_CM = float(ENV("S58_LKI", "4.0")), float(ENV("S58_LCM", "0.03"))
LID_EFF = float(ENV("S58_LEFF", "0.8"))   # hand effort while lifting / pushing (the hook holds its shape)
LEAN_FROM = float(ENV("S58_LEANQ", "60"))   # deg: knots from this lid angle on may lean the trunk (feasibility: class B,
                                       # the 110-deg lid's face is ~0.69 m from the right shoulder, the arm reaches ~0.6)
TRUNK_KW = {"trunk_limit_deg": {"flex": float(ENV("S58_FLEX", "12")), "rot": 15.0, "lat": 5.0}}
QB = float(ENV("S63_QB", "10"))        # deg: the corner lift ends (measured) and the tuck starts here
T_A = float(ENV("S63_TA", "0.8"))      # s: corner lift plan 0 -> QB + 2 deg
LEAD_A = float(ENV("S63_LEADA", "2.5"))  # deg: corner-phase lead over the measured angle
FA, BA = float(ENV("S63_FA", "0.0026")), float(ENV("S63_BA", "0.003"))   # m: the 4 mm cap just touching the corner:
                                       # its centre 2.6 mm in front of / 3 mm below it (49 deg contact normal)
PA = float(ENV("S63_PA", "0.005"))     # m: phase A press along that normal (friction lifts the corner: stick needs the
                                       # push within 45 deg of the normal, mu 1)
CMA = float(ENV("S63_CMA", "0.012"))   # m: phase A integral bound
T_B = float(ENV("S63_TB", "0.4"))      # s: the tuck under the lifted lid
DIP = float(ENV("S63_DIP", "0.008"))   # m: Bezier control offset away from the face (the path dips ~0.75 DIP)
GAP_B = float(ENV("S63_GAPB", "0.0"))  # m: the tuck ends this far off the face (0 = touching, no press)
T_C = float(ENV("S63_TC", "1.6"))      # s: push plan from the tuck's angle to q_end
FREEZE = int(ENV("S63_FREEZE", "1"))   # freeze the laptop frame at LidFollow's start (see lid_frame)
BACK_OFF = 0.05                        # m: back-off along the lid face's normal after the push


def efforts(side, e):
    return {f"{side}_{f}": e for f in ("thumb", "index", "middle", "ring", "little")}


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class TrackProbe(Skill):
    """Diag: mark the arm / hand tracking error (commanded - measured, deg) of one side and the index tip's FK
    offset (commanded minus measured, mm)."""
    name = "track"

    def __init__(self, side):
        self.side, self.claims, self.timeout_s = side, (), 1.0

    def start(self, ctx):
        k = ctx.kin
        qm = np.asarray(ctx.obs["mj_qpos"], float)
        err = {}
        for n, i in k.index.items():
            v = ctx.cmd.targets[i]
            if n.startswith(self.side + "_") and i is not None and k.qadr[i] >= 0:
                e = math.degrees(float(v) - float(qm[k.qadr[i]]))
                if abs(e) > 1.5:
                    err[n[2:]] = round(e, 1)
        k.sync(qm)
        tm = k.fingertips(self.side).copy()
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        tc = k.fingertips(self.side).copy()
        k.sync(qm)
        ctx.mark(skill="track", side=self.side, err_deg=err, tip_cmd_minus_meas_mm=np.round(1e3 * (tc[:2] - tm[:2]), 1).tolist())

    def step(self, ctx):
        return Status.DONE


class SetFlag(Skill):
    name = "flag"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class SetStiff(Skill):
    """The arm's stiffness channel back to 1.0 before its first move. An unclaimed arm whose hand rests below the
    table top is set to 0.5 by the executor (_rest_idle_arms) and nothing restores it: with the left reach waiting for
    R_reach (STAGE=full, f1) the left arm carried the plug at 0.5 and sagged 16-20 mm (the carry ended on the table and
    L_align was skipped as 'dropped')."""
    name = "set_stiff"

    def __init__(self, side, s=1.0):
        self.side, self.s = side, s
        self.claims = ()

    def start(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", self.s)

    def step(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", self.s)
        return Status.DONE


def flag(key):
    return lambda ctx: bool(ctx.blackboard.get(key))


def init_q(ctx, side):
    init = ctx.info["init_targets"]
    names = FH.arm_names(ctx.info, side) + FH.hand_names(ctx.info, side)
    return {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}


def out_knots(ctx, side, ko):
    """Two IK knots out from under the table's front edge, then up over it, in the start's wrist attitude."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(side)
    w0, R0 = np.asarray(W.p, float), np.asarray(W.R, float)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    edge = float(min(y for x, y in ctx.info["constants"]["table"]["polygon"]))
    goals = [np.array([w0[0], w0[1] + OUT_BACK[0], w0[2] + OUT_BACK[1]]),
             np.array([w0[0], edge + OUT_UP[0], tz + OUT_UP[1]])]
    out, q = [], None
    for g in goals:
        s_ = FH.solve(ctx, side, Pose(g, R0), None, ko, seed=q, iters=80, restarts=False, w_rot=0.2)
        q = EP.arm_only(ctx, side, FH.arm_q(s_, side))
        out.append((q, s_.summary()))
    return out


def low_geoms(ctx, side, q, n=6):
    """Lowest hand geoms (mm over the table top) at posture q on the private copy (probe)."""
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


def ik_str(sm):
    return f"{sm['pos_err_final_mm']:.1f}/{sm['rot_err_final_deg']:.1f}/{sm['keepout_violation_mm']:.1f}"


# ======================================================================================================================
# lid
# ======================================================================================================================
def index_tip(ctx):
    """Measured right index tip site (FK of obs on the private copy)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    return np.asarray(k.fingertips(LS)[1], float).copy()


def index_cap(ctx):
    """Measured centre of the right index tip's end cap (the distal capsule's end sphere, 4 mm behind the tip site)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    t = np.asarray(k.fingertips(LS)[1], float)
    d = FH.unit(t - np.asarray(k.body_pose("RightHandIndex4").p, float))
    return t - 0.004 * d


def lid_frame(ctx, live=False):
    """(hinge world, axis world, u0, n0): the lid's bottom face at q = 0: u0 hinge -> front edge, n0 its outward normal
    (down); u(q) / n(q) = these turned about the axis by q. Once LidFollow starts, the laptop frame measured then
    is FROZEN (ctx.blackboard "lid_frame0"): with the live frame a base that slid back dragged the goals back with it
    and the push ran away (base shoved 9 cm)."""
    fz = ctx.blackboard.get("lid_frame0")
    if fz is not None and not live and FREEZE:
        return fz
    c = ctx.info["constants"]["objects"]["laptop"]["lid"]
    o = ctx.scene.obj("laptop")
    Rb, pb = np.asarray(o.R, float), np.asarray(o.pos, float)
    return (pb + Rb @ np.asarray(c["hinge_local"], float), FH.unit(Rb @ np.asarray(c["axis_local"], float)),
            Rb @ np.array([0.0, -1.0, 0.0]), Rb @ np.array([0.0, 0.0, -1.0]), c)


def lid_q(ctx):
    return float(ctx.obs["extra"].get("laptop_lid_q", 0.0))


def lid_hand_frame(alpha_deg, yaw_deg, roll_deg=0.0):
    """World distal-phalanx direction (forward, pitched down by alpha) and the hand's across axis (radial -> ulnar,
    its ulnar end raised by roll: the index lowest, the curled fingers above it), both turned left about the vertical
    by yaw."""
    a, rl = math.radians(alpha_deg), math.radians(roll_deg)
    Rz = FH.rot_about([0.0, 0.0, 1.0], math.radians(yaw_deg))
    return Rz @ np.array([0.0, math.cos(a), -math.sin(a)]), Rz @ np.array([math.cos(rl), 0.0, math.sin(rl)])


def lid_tip_goal(ctx, q_deg, r, off, press):
    """The index tip site's goal at lid angle q: on the lid's inner face r from the hinge (0 = 3 mm inside the lip), the
    site `off` from the face (the phalanx's radius when its side touches), pressed `press` into it. At q = 0: the tip's
    end cap touches the lid's bottom corner from in front of and below it (the cap's centre 3 mm in front of the corner,
    2.5 mm below it: the 4 mm cap just clears the table top)."""
    hinge, ax, u0, n0, c = lid_frame(ctx)
    q = math.radians(q_deg)
    Rq = FH.rot_about(ax, q)
    u, n = Rq @ u0, Rq @ n0
    lip = float(c["length"]) + float(c["overhang"])
    if q_deg <= 0:
        return None
    if not r:
        r = lip - 0.003
    return hinge + u * r + n * (off - press)


def lid_corner_cap(ctx, dy=0.0, dz=0.0):
    """The index tip cap's centre in front of the lid's bottom front corner: CAP_FRONT in front of it (toward the
    person), its bottom CAP_LIFT over the table top; plus (dy toward the lid, dz up)."""
    hinge, ax, u0, n0, c = lid_frame(ctx)
    lip = float(c["length"]) + float(c["overhang"])
    tz = float(ctx.info["constants"]["table"]["z_top"])
    p = hinge + u0 * (lip + CAP_FRONT - dy)
    p[2] = tz + 0.004 + CAP_LIFT + dz
    return p


class LidFollow(Skill):
    """The right index opens the lid in three phases, closed on the MEASURED lid angle and the measured tip cap,
    in the laptop frame frozen at the start (lid_frame):
      A corner: the cap presses the lid's bottom front corner from in front / below (it cannot get under the 3 mm
        overhang: the cap is 8 mm across, the gap under the lid 7 mm) and lifts it by friction up to QB (measured);
        q_cmd = min(minimum-jerk plan to QB + 2 over T_A, measured + LEAD_A);
      B tuck (T_B): the lid rests on its hinge friction (0.55 N m > its 0.47 N m gravity moment); the cap dips DIP away
        from the bottom face, slides under it and comes up to it (a cubic Bezier, minimum-jerk in time), while the hand
        turns from the corner attitude / shape to the push knots' and the integral correction fades out (no force
        is carried into the tuck: sliding under a loaded lid dragged the base back);
      C push: q_cmd = min(minimum-jerk plan to q_end over T_C, measured + LEAD (ramped in over 0.3 s)); the cap's goal
        under the face at the knots' r, pressed in; integral correction again (its y part clipped below CY_Q).
    The commanded wrist follows the goal by damped Jacobian steps at the commanded posture (as
    _lib/edgepinch.CartPath). DONE once the measured angle is within tol of q_end (or the plan ran out + hold)."""
    name = "lid_follow"

    def __init__(self, side, q_end, fns, *, ki=4.0, corr_max=0.012, tol=1.0, hold_s=0.3, efforts=None, dq_max=0.03,
                 w_rot=0.5):
        self.side, self.q_end, self.fns = side, math.radians(q_end), fns
        self.ki, self.corr_max, self.tol = ki, corr_max, math.radians(tol)
        self.hold_s, self.efforts, self.dq_max, self.w_rot = hold_s, dict(efforts or {}), dq_max, w_rot
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = T_A + T_B + T_C + 4.0

    def _fk_cmd(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(self.qc)
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()

    def start(self, ctx):
        from hoigenbench.skills.kin import ARM
        from hoigenbench.skills.reach import ArmDriver, commanded
        ArmDriver.of(ctx, self.side).claim(self)
        ctx.blackboard["lid_frame0"] = lid_frame(ctx, live=True)
        self.names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.qc = commanded(ctx, self.names)
        self.q0 = max(0.0, lid_q(ctx))
        self.phase, self.t_ph = "A", 0.0
        self.q_cmd, self.corr, self.done_t = self.q0, np.zeros(3), None
        p, R = self._fk_cmd(ctx)
        self.o_loc = R.T @ (p - index_cap(ctx))  # commanded wrist from the measured cap, wrist frame (the cap pivots)
        self.t_expected_end = ctx.t + T_A + T_B + T_C + self.hold_s
        ctx.mark(skill=self.name, event="start", q0=round(math.degrees(self.q0), 1))

    def _enter(self, ctx, ph, qm, Rg, hq):
        f = self.fns
        self.phase, self.t_ph = ph, 0.0
        if ph == "B":
            self.qB = qm
            qd = math.degrees(qm)
            self.P0 = index_cap(ctx)
            self.P3 = f["under"](ctx, qd, gap=GAP_B)
            self.nB = f["normal"](ctx, qd)
            self.corr0, self.RA, self.hA = self.corr.copy(), Rg, dict(hq)
        else:
            self.qC0 = self.q_cmd = max(qm, self.qB)
        ctx.mark(skill=self.name, event=ph, q_m=round(math.degrees(qm), 1), corr_mm=np.round(1e3 * self.corr, 1).tolist())

    def step(self, ctx):
        from hoigenbench.skills import motion as M
        from hoigenbench.skills.kin import rotvec
        from hoigenbench.skills.reach import ArmDriver, write
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        f = self.fns
        self.t_ph += ctx.dt
        qm = lid_q(ctx)
        meas = index_cap(ctx)
        integ, cy = True, CORR_Y
        if self.phase == "A":
            qa = math.radians(QB + 2.0)
            q_plan = self.q0 + (qa - self.q0) * M.minjerk(min(1.0, self.t_ph / T_A))
            self.q_cmd = min(q_plan, max(qm, 0.0) + math.radians(LEAD_A))   # anchored on the MEASURED lid: a
            qd = math.degrees(self.q_cmd)                     # slipped cap comes back onto the corner (f2a)
            c = f["corner"](ctx, qd)
            Rg, hq = f["att_A"], f["shape_A"]
            integ = "A"                                       # the push = press + lead + a BOUNDED integral (the
                                                              # arm is ~0.35 N/mm at the tip: f3b 11 mm err -> 3.9 N)
        elif self.phase == "B":
            s = M.minjerk(min(1.0, self.t_ph / T_B))
            P0, P3, n, D = self.P0, self.P3, self.nB, DIP
            P1, P2 = P0 + n * D, P3 + n * D
            c = ((1 - s) ** 3) * P0 + 3 * s * (1 - s) ** 2 * P1 + 3 * s * s * (1 - s) * P2 + s ** 3 * P3
            self.corr = self.corr0 * (1.0 - M.minjerk(min(1.0, self.t_ph / (0.6 * T_B))))
            integ = False
            qd = math.degrees(self.qB)
            RC, hC = f["att_C"](qd), f["shape_C"](qd)
            axis, ang = rotvec_of(RC @ self.RA.T)
            Rg = FH.rot_about(axis, s * ang) @ self.RA
            hq = {n_: (1 - s) * self.hA[n_] + s * hC[n_] for n_ in hC}
        else:
            tau = min(1.0, self.t_ph / T_C)
            q_plan = self.qC0 + (self.q_end - self.qC0) * M.minjerk(tau)
            lead = math.radians(LEAD) * min(1.0, self.t_ph / 0.3)
            self.q_cmd = max(self.q_cmd, min(q_plan, qm + lead))
            qd = math.degrees(self.q_cmd)
            c = f["under"](ctx, qd)
            Rg, hq = f["att_C"](qd), f["shape_C"](qd)
            cy = CORR_Y if qd < CY_Q else None
        err = c - meas
        if integ:
            self.corr = self.corr + self.ki * ctx.dt * err
            nc, cm = float(np.linalg.norm(self.corr)), (CMA if integ == "A" else self.corr_max)
            if nc > cm:
                self.corr *= cm / nc
            if cy is not None:
                self.corr[1] = float(np.clip(self.corr[1], -cy, cy))
        gp = c + Rg @ self.o_loc + self.corr
        for _ in range(2):
            p, R = self._fk_cmd(ctx)
            dq = ctx.kin.jacobian_step(self.side, gp - p, rotvec(Rg @ R.T), joints=self.names, w_rot=self.w_rot)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -self.dq_max, self.dq_max))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        write(ctx, self.qc)
        write(ctx, hq)
        for ch, e in self.efforts.items():
            ctx.cmd.effort(ch, e)
        if int(ctx.t * 60) % 10 == 0:
            ctx.mark(skill=self.name, ph=self.phase, q_m=round(math.degrees(qm), 1), q_cmd=round(qd, 1),
                     err_mm=np.round(1e3 * err, 1).tolist(), corr_mm=np.round(1e3 * self.corr, 1).tolist())
        if self.phase == "A" and (qm >= math.radians(QB) or self.t_ph > T_A + 1.5):
            self._enter(ctx, "B", qm, Rg, hq)
        elif self.phase == "B" and self.t_ph >= T_B:
            self._enter(ctx, "C", qm, Rg, hq)
        elif self.phase == "C" and (qm >= self.q_end - self.tol or self.t_ph >= T_C):
            if self.done_t is None:
                self.done_t = ctx.t
            if ctx.t - self.done_t >= self.hold_s:
                ctx.mark(skill=self.name, event="done", q_m=round(math.degrees(qm), 1))
                return Status.DONE
        return Status.RUNNING


def plan_lid(ctx):
    side = LS
    k = ctx.kin
    geo = {}
    for nm_, hq in LID_SHAPES.items():         # per shape: (index tip site, distal direction, across axis) wrist-local
        hg = FH.HandGeo(ctx, side, hq)
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(hq)
        k._fk()
        W = k.wrist(side)
        d_loc = W.R.T @ FH.unit(k.fingertips(side)[1] - k.body_pose("RightHandIndex4").p)
        k.sync(ctx.obs["mj_qpos"])
        geo[nm_] = (hg.tip["index"], d_loc, FH.unit(hg.little_knuckle - hg.knuckle), hg)

    def goal_pose(i):
        qd, r, alpha, off, press, sh = LID_KNOTS[i]
        tip_loc, d_loc, across, _ = geo[sh]
        d_w, a_w = lid_hand_frame(alpha, YAW, ROLL[i])
        R = FH.frame(d_loc, d_w, across, a_w)
        g = lid_tip_goal(ctx, qd, r, off, press)
        if g is None:                   # the cap's centre at the corner point: the site 4 mm further along the phalanx
            g = lid_corner_cap(ctx) + d_w * 0.004
        return Pose(g - R @ tip_loc, R), g
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    knots, res, seed = [], {}, None
    hinge, ax, u0, n0, c = lid_frame(ctx)
    for i, (qd, r, alpha, off, press, sh) in enumerate(LID_KNOTS):
        P, _ = goal_pose(i)
        tr = qd >= LEAN_FROM
        hq = LID_SHAPES[sh]
        sol = FH.solve(ctx, side, P, hq, ko, seed=seed, iters=200 if seed is None else 100,
                       restarts=(seed is None), trunk=tr, **(TRUNK_KW if tr else {}))
        seed = FH.arm_q(sol, side, hq)
        knots.append(seed)
        res[f"k{i}_{qd:.0f}"] = sol.summary()
        if PROBE and i == 0:
            print("k0 margins", [(a_, round(b_, 1)) for a_, b_ in sorted(sol.margins.items(), key=lambda kv: kv[1])[:5]],
                  "note", sol.summary().get("note"))
    P0, g0 = goal_pose(0)               # pre pose: in front of the first knot (toward the person), at its height
    hq0 = LID_SHAPES[LID_KNOTS[0][5]]
    s_ = FH.solve(ctx, side, Pose(P0.p + PRE_OFF, P0.R), hq0, ko, seed=knots[0], iters=100, restarts=False)
    q_pre = FH.arm_q(s_, side, hq0)
    res["pre"] = s_.summary()
    (o1, s1), (o2, s2) = out_knots(ctx, side, ko)
    res["out1"], res["out2"] = s1, s2
    ctx.mark(skill="plan", side=side, ik={k_: ik_str(v) for k_, v in res.items()})
    if PROBE:
        print("LID IK", {k_: ik_str(v) for k_, v in res.items()}, flush=True)
        k = ctx.kin
        print("distal vs hand axis deg", {n_: round(math.degrees(math.acos(float(g_[1] @ g_[3].fingers_dir()))), 1)
                                          for n_, g_ in geo.items()})
        for i in range(len(LID_KNOTS)):
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(knots[i])
            k._fk()
            print(f"  knot {LID_KNOTS[i][:3]}: tip {np.round(k.fingertips(side)[1], 4)} goal {np.round(goal_pose(i)[1], 4)}"
                  f" | " + " ".join(f"{n}:{math.degrees(v):.0f}" for n, v in knots[i].items()
                                    if any(s in n for s in ("Spine", "shoulder_flex", "elbow", "wrist_flex", "pron"))))
            if i < 2:
                print("     low:", low_geoms(ctx, side, knots[i]))
        k.sync(ctx.obs["mj_qpos"])

    def back_knots(ctx):
        """Back off the lid along its face normal from the measured wrist (IK now), then the out knots and home."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(side)
        hinge_, ax_, u0_, n0_, _ = lid_frame(ctx)
        n = FH.rot_about(ax_, lid_q(ctx)) @ n0_
        P = Pose(np.asarray(W.p, float) + n * BACK_OFF, np.asarray(W.R, float))
        hq = LID_SHAPES[LID_KNOTS[-1][5]]
        s_ = FH.solve(ctx, side, P, hq, ko, iters=80, restarts=False)
        ctx.mark(skill="lid_back_ik", err=ik_str(s_.summary()))
        return [FH.arm_q(s_, side, hq), o2, o1, init_q(ctx, side)]

    goals = [goal_pose(i) for i in range(len(LID_KNOTS))]
    NL = N_LIFT

    def lift_turn(ctx):                # the wrist turns from its commanded attitude to the last lift knot's, about the
        k = ctx.kin                    # measured tip (the tracked point)
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        Rc = np.asarray(k.wrist(side).R, float)
        k.sync(ctx.obs["mj_qpos"])
        axis, ang = rotvec_of(goals[NL][0].R @ Rc.T)
        return axis, ang, index_tip(ctx).copy()

    He = efforts(side, LID_EFF)
    cap_lo = lid_corner_cap(ctx)                     # the cap in front of the corner, its bottom just over the table
    cap_hi = cap_lo + np.array([0.0, 0.0, 0.006])    # ... 6 mm above: the settle descends onto cap_lo

    Qk = [kn[0] for kn in LID_KNOTS]
    Rk = [g[0].R for g in goals]
    lip = float(c["length"]) + float(c["overhang"])
    Rr = [kn[1] or (lip - UNDER_IN) for kn in LID_KNOTS]
    Pr = [kn[4] for kn in LID_KNOTS]

    def seg(qd):
        i = int(np.clip(np.searchsorted(Qk, qd, side="right") - 1, 0, len(Qk) - 2))
        return i, float(np.clip((qd - Qk[i]) / (Qk[i + 1] - Qk[i]), 0.0, 1.0))

    def q_att(qd):                     # the hand keeps the lip pose's attitude / shape while the cap works the corner
        q1 = Q_UNDER[1] + (LEAD if UNDER_MEAS else 0.0)   # (lid13: turning it early pried the thumb on the table)
        return 0.0 if qd <= q1 else (qd - q1) * Qk[-1] / (Qk[-1] - q1)

    def attitude(qd):
        i, f = seg(q_att(qd))
        axis, ang = rotvec_of(Rk[i + 1] @ Rk[i].T)
        return FH.rot_about(axis, f * ang) @ Rk[i]

    names_h = list(LID_SHAPES["hook"])

    def shape(qd):
        i, f = seg(q_att(qd))
        a, b = LID_SHAPES[LID_KNOTS[i][5]], LID_SHAPES[LID_KNOTS[i + 1][5]]
        return {n_: (1 - f) * a[n_] + f * b[n_] for n_ in names_h}

    def _uq(ctx, qd):
        hinge_, ax_, u0_, n0_, _ = lid_frame(ctx)
        Rq = FH.rot_about(ax_, math.radians(qd))
        return hinge_, Rq @ u0_, Rq @ n0_

    def corner_goal(ctx, qd):
        """Phase A: the cap's centre CORNER_FRONT in front of / CORNER_BELOW below the bottom front corner, in the
        lid's frame (sticking: the cap rides the corner)."""
        hinge_, u, n = _uq(ctx, qd)
        cn = FH.unit(np.array([FA, BA]))                # corner -> cap centre (front, below) when just touching
        return hinge_ + u * (lip + FA - PA * cn[0]) + n * (BA - PA * cn[1])

    def under_goal(ctx, qd, gap=None):
        """Phases B / C: the cap's centre under the bottom face at the knots' r, pressed in by the knots' press (or
        `gap` off the face)."""
        hinge_, u, n = _uq(ctx, qd)
        i, f = seg(qd)
        r = (1 - f) * Rr[i] + f * Rr[i + 1]
        pr = (1 - f) * Pr[i] + f * Pr[i + 1]
        return hinge_ + u * r + n * (0.004 + (gap if gap is not None else -pr))

    def att_C(qd):
        i, f = seg(max(qd, Qk[1]))
        axis, ang = rotvec_of(Rk[i + 1] @ Rk[i].T)
        return FH.rot_about(axis, f * ang) @ Rk[i]

    def shape_C(qd):
        i, f = seg(max(qd, Qk[1]))
        a, b = LID_SHAPES[LID_KNOTS[i][5]], LID_SHAPES[LID_KNOTS[i + 1][5]]
        return {n_: (1 - f) * a[n_] + f * b[n_] for n_ in names_h}

    fns = {"corner": corner_goal, "under": under_goal, "normal": lambda ctx, qd: _uq(ctx, qd)[2],
           "att_A": Rk[0], "shape_A": LID_SHAPES[LID_KNOTS[0][5]], "att_C": att_C, "shape_C": shape_C}

    return [
        Step("R_reach", FH.JointPath(side, [o1, o2, q_pre], T_LREACH, name="lreach"), lane="R"),
        Step("R_track", TrackProbe(side), lane="R", after="R_reach"),
        Step("R_hhold", FH.HandTo(side, LID_SHAPES[LID_KNOTS[0][5]], 0.05, efforts=He, hold_until=flag("r_settled"),
                                  timeout_s=15.0, name="hhold"), lane="RH", after="R_reach"),
        # closed loop on the MEASURED index tip (lid5: the open-loop tip landed 4.5 mm high, on the lip's front face):
        # onto the lid's bottom corner, then up under the lip along the first knots (the integral builds the push)
        Step("R_settle", EP.CartPath(side, [cap_hi, cap_lo], T_SETTLE, point=index_cap, ki=SET_KI, corr_max=SET_CM,
                                     hold_s=0.2, settle_tol=0.001, name="settle"), lane="R", after="R_track"),
        Step("R_settled", SetFlag("r_settled"), lane="R", after="R_settle"),
        Step("R_lid", LidFollow(side, LID_KNOTS[-1][0], fns, ki=LIFT_KI, corr_max=LIFT_CM, efforts=He), lane="R",
             after="R_settled"),
        Step("R_lid_done", SetFlag("lid_done"), lane="R", after="R_lid"),
        Step("R_home", FH.JointPath(side, back_knots, T_LBACK + T_LHOME + 0.6, name="rhome"), lane="R",
             after="R_lid_done"),
    ]


# ======================================================================================================================
# plug (left hand), phone_charger's plan_right with side PS
# ======================================================================================================================
def plug_pose(ctx):
    o = ctx.scene.obj("plug")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def port(ctx):
    """(mouth world, axis into the laptop, width axis) from the laptop's live frame + its port constants."""
    c = ctx.info["constants"]["objects"]["laptop"]["port"]
    o = ctx.scene.obj("laptop")
    R = np.asarray(o.R, float)
    p = np.asarray(o.pos, float)
    return (p + R @ np.asarray(c["centre_local"], float), R @ np.asarray(c["axis_local"], float),
            R @ np.asarray(c["width_axis_local"], float))


def full_depth(ctx):
    return float(ctx.info["constants"]["objects"]["laptop"]["port"]["plug_depth_full"])


def grip_local(ctx):
    pc = ctx.info["constants"]["objects"]["plug"]
    sh, om = pc["shell"], pc["overmold"]
    return np.array([0.0, 0.0, -(sh[2] + om[2] / 2) - GRIP_BACK])


def plug_target_R(ctx, R_now, ax, wd):
    x = wd if float(R_now[:, 0] @ wd) >= 0 else -wd
    x = x - (x @ ax) * ax
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(ax, x), ax], 1)


def hand_xform(tip_t, R_t, p0, R0, P):
    Rr = R_t @ R0.T
    return Pose(tip_t + Rr @ (np.asarray(P.p, float) - p0), Rr @ np.asarray(P.R, float))


def seated_now(ctx, frac=SEAT_FRAC):
    mouth, ax, _ = port(ctx)
    p, R = plug_pose(ctx)
    rel = p - mouth
    dep = float(rel @ ax)
    lat = float(np.linalg.norm(rel - dep * ax))
    return dep >= frac * full_depth(ctx) and lat <= 0.0009


def tip_point(ctx):
    return plug_pose(ctx)[0]


def tip_geo(ctx, side, q):
    """Thumb / index fingertip geometry (wrist frame) at hand posture q: (midpoint, unit thumb tip -> index tip, mean
    distal direction, tip distance m)."""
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
    lo, hi = 0.012, 0.06
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if tip_geo(ctx, side, eg.q(mid))[3] < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rotvec_of(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if ang < 1e-6:
        return np.array([0.0, 0.0, 1.0]), 0.0
    ax_ = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return ax_ / np.linalg.norm(ax_), ang


class TurnCartPath(EP.CartPath):
    def __init__(self, *args, turn_fn=None, **kw):
        super().__init__(*args, **kw)
        self.turn_fn = turn_fn

    def start(self, ctx):
        self.turn = self.turn_fn(ctx)
        ctx.mark(skill=self.name, event="turn", axis=np.round(self.turn[0], 3).tolist(),
                 deg=round(math.degrees(self.turn[1]), 1))
        super().start(ctx)


def grip(ctx, side):
    eg = EP.EdgeGrip(ctx, side, fingers=NF, flat=False)
    eg.shape = PP.PinchShape.of(ctx, side, tip=True)
    return eg


def plan_plug(ctx, after=None):
    side = PS
    eg = grip(ctx, side)
    qo, qc = eg.q(W_OPEN), eg.q(W_CLOSE)
    ko = FH.keep_outs(ctx, side, finger_table_m=FT)
    p0, R0 = plug_pose(ctx)
    mouth, ax, wd = port(ctx)
    sign = float(ENV("S58_SIGN", "1")) * (1.0 if R0[1, 0] >= 0 else -1.0)   # thumb on the near side
    up = np.array([0.0, 0.0, 1.0])
    wc = w_for_tip_dist(ctx, eg, side, TIP_DIST)
    qt = eg.q(wc)
    cl, ul, dl, dist = tip_geo(ctx, side, qt)
    u = sign * R0[:, 0]
    d_w = FH.rot_about(u, math.radians(THETA)) @ np.array([0.0, 0.0, -1.0])
    Rg = FH.frame(ul, u, dl, d_w)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    ct = p0 + R0 @ grip_local(ctx)
    ct[2] = tz + TIP_Z
    Pg = Pose(ct - Rg @ cl, Rg)
    a = FH.unit(Rg @ (cl - (cl @ ul) * ul))
    ctx.mark(skill="tipgeo", tip_dist_mm=round(1e3 * dist, 1), w_touch=round(wc, 4))
    Rt = plug_target_R(ctx, R0, ax, wd)
    poses = {"grasp": Pg, "pre": Pose(Pg.p - a * PRE_BACK, Pg.R), "via": Pose(Pg.p - a * PRE_BACK + up * VIA_UP, Pg.R),
             "lift": Pose(Pg.p + up * LIFT, Pg.R),
             "port_pre": hand_xform(mouth - ax * PRE_OUT + up * PRE_UP, Rt, p0, R0, Pg),
             "out": hand_xform(mouth - ax * OUT, Rt, p0, R0, Pg),
             "seat": hand_xform(mouth + ax * full_depth(ctx), Rt, p0, R0, Pg)}
    sol = FH.solve(ctx, side, Pg, qo, ko, iters=200, restarts=True)
    qg = FH.arm_q(sol, side, qo)
    res = {"grasp": (qg, sol.summary())}
    for nm, hq in (("pre", qo), ("via", qo)):
        s_ = FH.solve(ctx, side, poses[nm], hq, ko, seed=res["grasp" if nm == "pre" else "pre"][0], iters=80,
                      restarts=False)
        res[nm] = (FH.arm_q(s_, side, hq), s_.summary())
    (res["out1"], res["out2"]) = out_knots(ctx, side, ko)
    seed = dict(qg, **qc)
    for nm in ("lift", "port_pre", "out", "seat"):
        s_ = FH.solve(ctx, side, poses[nm], qc, ko, seed=seed, iters=80, restarts=False, trunk=TRUNK)
        seed = FH.arm_q(s_, side, qc)
        res[nm] = (seed, s_.summary())
    ctx.mark(skill="plan", side=side, sign=sign, ik={n: ik_str(s_) for n, (q, s_) in res.items()})
    if PROBE:
        print("PLUG IK sign", sign, "tipdist", round(dist * 1e3, 1), {n: ik_str(s_) for n, (q, s_) in res.items()},
              flush=True)
        print("  plug R0", np.round(R0, 2).tolist(), "p0", np.round(p0, 4), "mouth", np.round(mouth, 4), "ax",
              np.round(ax, 2), "wd", np.round(wd, 2))
    full = full_depth(ctx)

    def align_wps(ctx):
        m_, ax_, _ = port(ctx)
        return [m_ - ax_ * MID_OUT + up * MID_UP, m_ - ax_ * OUT]

    def push_wps(ctx):
        m_, ax_, _ = port(ctx)
        return [m_ + ax_ * (full + OVER)]

    def home_knots(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(side)
        _, ax_, _ = port(ctx)
        P = Pose(np.asarray(W.p, float) - ax_ * 0.025 + up * 0.04, np.asarray(W.R, float))
        s_ = FH.solve(ctx, side, P, qo, ko, iters=80, restarts=False)
        ctx.mark(skill="home_ik", err=round(s_.summary()["pos_err_final_mm"], 1))
        q0 = init_q(ctx, side)                 # the out knots with the START hand shape (f4a: the open pinch's
        h0 = {n_: q0[n_] for n_ in FH.hand_names(ctx.info, side)}   # thumb landed on the thigh, 78 N, 69 mm off home)
        return [FH.arm_q(s_, side, qo), {**res["out2"][0], **h0}, {**res["out1"][0], **h0}, q0]

    E = efforts(side, E_GRIP)
    z_rest = float(p0[2])

    def carry_knots(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        Wm = k.wrist(side)
        pm, Rm = plug_pose(ctx)
        p_rel, R_rel = Wm.R.T @ (pm - Wm.p), Wm.R.T @ Rm
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        Wc = k.wrist(side)
        k.sync(ctx.obs["mj_qpos"])
        m_, ax_, wd_ = port(ctx)
        Rt_ = plug_target_R(ctx, Rm, ax_, wd_)
        Rw = Rt_ @ R_rel.T
        Pp = Pose(m_ - ax_ * PRE_OUT + up * PRE_UP - Rw @ p_rel, Rw)
        Pl = Pose(np.asarray(Wc.p, float) + up * LIFT, np.asarray(Wc.R, float))
        out, seed = [], None
        for nm, P in (("lift", Pl), ("port_pre", Pp)):
            s_ = FH.solve(ctx, side, P, qc, ko, seed=seed, iters=100, restarts=False, trunk=TRUNK)
            seed = FH.arm_q(s_, side, qc)
            out.append(seed)
            sm = s_.summary()
            ctx.mark(skill="carry_ik", knot=nm, err=(round(sm["pos_err_final_mm"], 1), round(sm["rot_err_final_deg"], 1)))
        return out

    def align_turn(ctx):
        pm, Rm = plug_pose(ctx)
        m_, ax_, wd_ = port(ctx)
        axis, ang = rotvec_of(plug_target_R(ctx, Rm, ax_, wd_) @ Rm.T)
        return axis, ang, pm.copy()

    def dropped(ctx):
        return (ctx.blackboard.get("steps", {}).get("L_carry") == "done"
                and float(plug_pose(ctx)[0][2]) < z_rest + 0.008)

    return [
        Step("L_stiff", SetStiff(side), lane="L", after=after),
        Step("L_reach", FH.JointPath(side, [res[n][0] for n in ("out1", "out2", "via", "pre", "grasp")], T_REACH,
                                     name="reach"), lane="L", after="L_stiff"),
        Step("L_close", FH.HandTo(side, qc, T_CLOSE, efforts=E, name="close"), lane="L", after="L_reach"),
        Step("L_carry", FH.JointPath(side, carry_knots, T_CARRY, efforts=E, name="carry"), lane="L", after="L_close"),
        Step("L_check", Rest(0.05), lane="L", after="L_carry"),
        Step("L_hold", FH.HandTo(side, qc, 0.05, efforts=E, hold_until=flag("l_hold_end"), timeout_s=20.0,
                                 name="hold"), lane="LH", after="L_carry"),
        Step("L_align", TurnCartPath(side, align_wps, T_ALIGN, point=tip_point, ki=5.0, corr_max=0.03, hold_s=0.25,
                                     settle_tol=0.0008, name="align", turn_fn=align_turn), lane="L", after="L_check",
             skip_if=dropped),
        Step("L_push", EP.CartPath(side, push_wps, T_PUSH, point=tip_point, ki=PUSH_KI, corr_max=PUSH_CM,
                                   until=seated_now, hold_s=0.3, name="push"), lane="L", after="L_align",
             skip_if=lambda c: c.blackboard.get("steps", {}).get("L_align") == "skipped"),
        Step("L_seatwait", Rest(0.25), lane="L", after="L_push"),
        Step("L_hold_end", SetFlag("l_hold_end"), lane="L", after="L_seatwait"),
        Step("L_open", FH.HandTo(side, qo, T_OPEN, efforts=efforts(side, 0.1), name="open"), lane="L",
             after="L_hold_end"),
        Step("L_released", SetFlag("l_released"), lane="L", after="L_open"),
        Step("L_home", FH.JointPath(side, home_knots, T_BACK + T_HOME + 0.6, name="home"), lane="L",
             after="L_released"),
    ]


def probe_plug(ctx):
    """S58_PROBE=2: plug pinch grasp / lift / port pre / out / seat IK per sign x tilt x trunk (mm / deg / keep-out)."""
    side = PS
    eg = grip(ctx, side)
    p0, R0 = plug_pose(ctx)
    mouth, ax, wd = port(ctx)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    wc = w_for_tip_dist(ctx, eg, side, TIP_DIST)
    qt = eg.q(wc)
    cl, ul, dl, dist = tip_geo(ctx, side, qt)
    Rt = plug_target_R(ctx, R0, ax, wd)
    for sign in [float(x) for x in ENV("S58_PSG", "1,-1").split(",")]:
        for trunk in [bool(int(x)) for x in ENV("S58_PTR", "0,1").split(",")]:
            for th in [float(x) for x in ENV("S58_PTH", "-40,-20,0,20,40").split(",")]:
                u = sign * R0[:, 0]
                d_w = FH.rot_about(u, math.radians(th)) @ np.array([0.0, 0.0, -1.0])
                Rg = FH.frame(ul, u, dl, d_w)
                ct = p0 + R0 @ grip_local(ctx)
                ct[2] = tz + TIP_Z
                Pg = Pose(ct - Rg @ cl, Rg)
                out, seed = [], None
                if ENV("S58_PGRASP"):
                    for tzz in [float(x) for x in ENV("S58_PTZ", "0,0.003,0.006").split(",")]:
                        ct[2] = tz + tzz
                        P = Pose(ct - Rg @ cl, Rg)
                        sol = FH.solve(ctx, side, P, qt, ko, iters=200, restarts=True, trunk=trunk)
                        q = FH.arm_q(sol, side, qt)
                        k = ctx.kin
                        k.sync(ctx.obs["mj_qpos"])
                        k.set_commanded(q)
                        k._fk()
                        ev = np.round(1000 * (np.asarray(k.wrist(side).p) - P.p), 1).tolist()
                        tipz = [round(1000 * (float(t_[2]) - tz), 1) for t_ in k.fingertips(side)]
                        mg = sorted(sol.margins.items(), key=lambda kv: kv[1])[:4]
                        print(f"  th {th} tz {tzz} {ik_str(sol.summary())} evec {ev} tipz {tipz} "
                              f"{[(a_, round(b_, 1)) for a_, b_ in mg]}", flush=True)
                    continue
                for nm, tip, R in (("grasp", p0, R0), ("lift", p0 + [0, 0, 0.03], R0),
                                   ("pre", mouth - ax * 0.035 + [0, 0, 0.02], Rt), ("out", mouth - ax * 0.004, Rt),
                                   ("seat", mouth + ax * full_depth(ctx), Rt)):
                    P = hand_xform(tip, R, p0, R0, Pg)
                    sol = FH.solve(ctx, side, P, qt, ko, seed=seed, iters=150, restarts=(seed is None), trunk=trunk)
                    seed = FH.arm_q(sol, side, qt)
                    out.append(nm + ":" + ik_str(sol.summary()))
                print(f"PROBE2 sign {sign:+.0f} trunk {int(trunk)} th {th:5.1f} " + " ".join(out), flush=True)


def both_home(ctx):
    st = ctx.blackboard.get("steps", {})
    return all(st.get(s) in ("done", "skipped", "failed", None) for s in ("R_home", "L_home"))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        steps = []
        if PROBE == "2":
            probe_plug(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if STAGE in ("full", "lid"):
            steps += plan_lid(ctx)
        if STAGE in ("full", "plug"):
            steps += plan_plug(ctx, after=ENV("S58_LAFTER", "R_reach") if STAGE == "full" else None)
        if PROBE:
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        last = "L_home" if STAGE != "lid" else "R_home"
        steps.append(Step("rest", Rest(1.5), lane="watch", after=last, when=both_home if STAGE == "full" else None))
        return Plan(*steps)


FH.dump_log_hook(Policy)
