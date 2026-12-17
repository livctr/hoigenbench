"""load_plate_dishwasher v8 plan (stage template, _lib/stageplan.py): lag-capped push (PushGate) + end rest. v8: the top drawer starts
pulled out (constants q_start 0.36); the stance and the plate 8 cm left of v7. Stages:
B pick: thumb-on-top 2-finger pad pinch at the plate's front-right rim, close, lift + back off.
C place: carry (the plate turned on edge, food side to -x) to above a front-bank slot, down, open, up.
D push: the flat palm on the drawer's bar (palm normal +y, no hook), pushed with the drawer to shut, out.  E: home.
Knobs: _lib/knobs.knob (HGB_KNOBS / env)."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hoigenbench.agents.adl.policy import PlanPolicy
from hoigenbench.skills.kin import Pose
from _lib import stageplan as SP, drawer_door as dd, posture as PO, pickplace as PP, armplan as AP
from _lib.knobs import knob
from hoigenbench.skills.executor import Step

TASK = "load_plate_dishwasher"
R_ = "R"
DRW, DQ = "dw_lower_slide", "dw_lower"
W = 0.004                                  # plate flange (2.5 mm) + margin: pinch aperture
AZ, TIL, YAW = knob("AZ", -60.0), knob("TIL", 20.0), knob("YAW", 0.0)    # plan-time check: 0.9 mm, no flags
R_IN = knob("R_IN", 0.115)
SLOT_X, SLOT_YL = knob("SLOT_X", 0.2875), knob("SLOT_YL", 0.145)       # world x, rack-local y of the plate centre
RACK0 = np.array([0.40, 0.05, 0.652])     # rack origin at q 0 (constants rack_origin_world_q0)
PSI = knob("PSI", -45.0)                   # in-plane spin of the plate at the place (grasp to the top)
LIFT_PRE = knob("LIFT_PRE", 0.32)          # plate centre above its seat: the lower edge clears the drawer walls (top 0.95 m) by ~2.5 cm
PK = {"trunk": "search"}
PKF = {"trunk": "fixed"}
# the approach over the drawer front = fixed knots only (no arc / RRT: two runs took different routes), wide
# hand / finger clearance (sim tracking lag: r5's pinky touched the front panel at a planned 4 mm), no stop at the via knot.
PKV = {"trunk": "search" if knob("VIA_SEARCH", 1) else "fixed", "rrt": False, "arc": False, "via_blend_m": knob("VIA_BLEND", 0.04),
       "margin": {"hand": knob("VIA_MARG", 0.010), "fing": knob("VIA_MARG", 0.010)}}
PKA = {"trunk": "search", "trunk_limit": {"flex": float(knob("TFLEX", 30.0)), "reason": "standing lean to push the drawer shut to the end of its travel"}}
# plan report: the push's hand path looped 186 mm off the line (turn 361 deg): the straight line is blocked by the upper
# arm's 10 mm keep-out from the leaned chest (goals 2-3 slack 0.0) and armplan routed an arc / RRT detour (the hand swung up-right)
if not knob("PUSH_RRT", 0):
    PKA.update(rrt=False, arc=False)
if knob("PUSH_UPM", 0.004) != 0.010:
    PKA["margin"] = {"up": knob("PUSH_UPM", 0.004)}

# D_out looped up-right 19 cm (RRT around the same upper-arm / chest keep-out): straight, 4 mm upper-arm margin
PKO = {"trunk": "fixed"}
if not knob("OUT_RRT", 0):
    PKO.update(rrt=False, arc=False)
if knob("OUT_UPM", 0.004) != 0.010:
    PKO["margin"] = {"up": knob("OUT_UPM", 0.004)}

_C = {}


def q_drawer(ctx):
    """The drawer slide (m): the scene joint in obs mj_qpos (the gate's predicted world sets it), else obs extra."""
    try:
        import mujoco
        m = ctx.kin.m
        adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, DRW)])
        return float(np.asarray(ctx.obs["mj_qpos"])[adr])
    except Exception:
        return dd.joint_q(ctx, DQ)


def rot(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def compose(A, B):
    return Pose(np.asarray(A.p) + np.asarray(A.R) @ np.asarray(B.p), np.asarray(A.R) @ np.asarray(B.R))


def inverse(A):
    Rt = np.asarray(A.R).T
    return Pose(-Rt @ np.asarray(A.p), Rt)


def wrist(ctx):
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); W_ = k.wrist(R_)
    return Pose(np.asarray(W_.p, float).copy(), np.asarray(W_.R, float).copy())


def plate_pose(ctx):
    o = ctx.scene.obj("plate")
    return Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy())


def bar0(ctx):
    return np.asarray(ctx.info["constants"]["objects"][DQ]["handle_pose0"]["pos"], float)


# ---------------- B: plate pick ----------------
def shape(ctx):
    return PP.PinchShape.of(ctx, R_, tip=False, in_range="natural")


def hand_open(ctx):
    return shape(ctx).q(W + 0.035, fingers=2)


def hand_pinch(ctx):
    return shape(ctx).q(W, fingers=2)


def hand_grip(ctx):
    return shape(ctx).q(max(0.0, W - knob("SQ", 0.012)), fingers=2)


def pinch_wrist(ctx):
    """Wrist pose of the rim pinch on the plate as it lies now (plate frame: z up, flat)."""
    P = plate_pose(ctx)
    th = math.radians(AZ)
    rad_l = np.array([math.cos(th), math.sin(th), 0.0]); tan_l = np.array([-math.sin(th), math.cos(th), 0.0])
    R = np.asarray(P.R)
    c = np.asarray(P.p) + R @ (R_IN * rad_l + np.array([0, 0, 0.0205]))
    g = PP._wrist_pose(shape(ctx), W, c, -R[:, 2], -(R @ rad_l))
    g = PO.spin(g, c, R @ tan_l, [TIL])[TIL]
    g = PO.spin(g, c, R[:, 2], [YAW])[YAW]
    return g, c


def pick_pre(ctx):
    g, c = pinch_wrist(ctx)
    _C["W_pick"] = g
    a = np.asarray(c) - np.asarray(g.p); a[2] = 0.0; a /= max(np.linalg.norm(a), 1e-9)
    return [Pose(np.asarray(g.p) - 0.05 * a + np.array([0, 0, 0.015]), g.R)]


def pick_in(ctx):
    return [_C["W_pick"]]


def pick_lift(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([0.0, -0.07, 0.06]), W_.R)]


def b_exit(ctx):
    z = float(plate_pose(ctx).p[2]); z0 = float(ctx.info["constants"].get("table", {}).get("z_top", 0.91))
    return (z > z0 + 0.03, f"plate z {z:.3f}")


# ---------------- C: place ----------------
def slot_plate_pose(ctx, lift, psi=None):
    q = q_drawer(ctx)
    ctr = np.array([SLOT_X, RACK0[1] + SLOT_YL - q, RACK0[2] + 0.006 + 0.130 + lift])
    R = rot([1, 0, 0], PSI if psi is None else psi) @ rot([0, 1, 0], -90.0)     # flat (z up) -> food side to -x
    return Pose(ctr - R @ np.array([0, 0, 0.012]), R)


def rel_meas(ctx):
    rel = compose(inverse(plate_pose(ctx)), wrist(ctx))
    _C["rel"] = rel
    return rel


PSIS = [float(v) for v in str(knob("PSIS", "0")).split(",")]   # carry pre-pose spin, pinned (gate g6 at LIFT_PRE 0.32: 0 = 0.0 mm, -30 = 8 mm wrist flex 73)
PSI_SEAT = knob("PSI_SEAT", -30.0)          # seat spin (a round plate turns in its plane on the way down; psi 0 at the seat 95-128 mm)


def carry_goals(ctx):
    rel = rel_meas(ctx)
    if "psi" not in _C:
        if len(PSIS) == 1:
            _C["psi"] = PSIS[0]
        else:
            cands = {ps: compose(slot_plate_pose(ctx, LIFT_PRE, ps), rel) for ps in PSIS}
            r = PO.natural_solve(ctx, R_, cands, hand_q=hand_grip(ctx), backend="armplan", held="plate",
                                 allow=("dw_lower_rack",), trunk="search", idle=None)
            print(f"S11cr PSI choice {r.key} err {r.err_mm:.1f} rot {r.rot_deg:.1f} flags {r.flags}", flush=True)
            for row in sorted(r.rows, key=lambda x: x['score'])[:6]:
                print("     ", {k: row.get(k) for k in ("key", "cost", "err_mm", "rot_deg", "flags")}, flush=True)
            _C["psi"] = r.key
    return [compose(slot_plate_pose(ctx, LIFT_PRE, _C["psi"]), rel)]


def rot_dist(A, B):
    return math.degrees(math.acos(np.clip((np.trace(np.asarray(A).T @ np.asarray(B)) - 1) / 2, -1, 1)))


def down_goals(ctx):
    """The plate-in-hand transform re-measured now (the rim pinch lets the plate pivot in its plane while it is turned
    on edge: d5 43 deg); the seat spin = the one nearest the plate's present in-plane angle (a round plate), so the
    descent is a translation onto the slot with the face normal squared to the tine gap."""
    rel = rel_meas(ctx)
    if knob("SEAT_MATCH", 1):
        P = plate_pose(ctx)
        psi0 = min(range(-180, 180, 2), key=lambda a: rot_dist(slot_plate_pose(ctx, 0.0, float(a)).R, P.R))
        cands = {float(a): compose(slot_plate_pose(ctx, knob("SEAT_DZ", -0.004), float(a)), rel)
                 for a in sorted({psi0 + d for d in (-45, -30, -15, 0, 15, 30, 45)} | {PSI_SEAT})}
        r = PO.natural_solve(ctx, R_, cands, hand_q=hand_grip(ctx), backend="armplan", held="plate",
                             allow=("dw_lower_rack",), trunk="search", idle=None)
        _C["psi_seat"] = float(r.key)
        print(f"S11cr seat psi {r.key} (plate now at {psi0}) err {r.err_mm:.1f} rot {r.rot_deg:.1f} flags {r.flags}", flush=True)
    else:
        _C["psi_seat"] = PSI_SEAT
    return [compose(slot_plate_pose(ctx, knob("SEAT_DZ", -0.004), _C["psi_seat"]), rel)]


def up_goals(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([0.0, -0.02, knob("UP_DZ", 0.24)]), W_.R)]   # fingers well above the front panel (r4: D_via dragged it out)


def c_exit(ctx):
    P = plate_pose(ctx)
    tilt = math.degrees(math.acos(np.clip(np.asarray(P.R)[2, 2], -1, 1)))
    return (tilt >= 60.0 and P.p[2] < 0.90, f"plate tilt {tilt:.0f} z {P.p[2]:.3f}")


# ---------------- D: push (flat palm on the bar) ----------------
FLAT = {**{f"R_{f}_mcp_flex": knob("FL_MCP", 0.10) for f in ("index", "middle", "ring", "little")},
        **{f"R_{f}_curl": knob("FL_CURL", 0.15) for f in ("index", "middle", "ring", "little")},
        "R_thumb_cmc_flex": knob("FL_TF", 0.2), "R_thumb_cmc_abd": knob("FL_TA", 0.0), "R_thumb_cmc_opp": knob("FL_TO", 0.0),
        "R_thumb_mcp_flex": 0.1, "R_thumb_ip_flex": 0.1}      # thumb along the index (r4: the spread thumb hit the bar first)
XP = knob("XP", 0.23)                       # world x of the palm centre on the bar
PALM_SKIN = knob("PALM_SKIN", 0.024)       # palm surface in front of the wrist-knuckle line (palmar)
PRESS = knob("PRESS", 0.008)               # push goals this far into the bar
FROT = knob("FROT", 0.0)                   # finger direction turned about +y from the shoulder->contact line (deg)


def palm_frame(ctx, hand_q):
    """(palm point, finger dir, palmar normal) in the wrist frame: the palm centre = midway between the middle
    metacarpal's base (kin body Middle1, 37 mm from the wrist) and its knuckle (Middle2, 109 mm), PALM_SKIN out along the
    palmar normal (the thenar / hypothenar pads sit 18-27 mm palmar of the wrist axis)."""
    pad, f_loc, n_loc = dd.pad_frame(ctx, R_, hand_q)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hand_q); k.mj.mj_kinematics(k.m, k.d)
    W_ = k.wrist(R_)
    if knob("PALM_C", 0):     # the true palm centre (needs pronation 65-85 deg on this bar: gate g16)
        c = 0.5 * (np.asarray(k.body_pose("RightHandMiddle1").p) + np.asarray(k.body_pose("RightHandMiddle2").p))
        loc = np.asarray(W_.R).T @ (c - np.asarray(W_.p)) + PALM_SKIN * np.asarray(n_loc)
    else:                     # default (r4 / d8 push): 0.55 of the way to the metacarpal BASE (Middle1 = 37 mm), 20 mm palmar:
        # the heel of the hand; in sim the hand then rests on the bar and the front panel's top with the fingers (d9)
        kn = k.body_pose("RightHandMiddle1").p
        loc = np.asarray(W_.R).T @ (0.55 * (np.asarray(kn) - np.asarray(W_.p))) + 0.020 * np.asarray(n_loc)
    k.sync(ctx.obs["mj_qpos"])
    return loc, f_loc, n_loc


Z_PUSH = knob("Z_PUSH", 0.0)              # 0: the palm on the bar's front; > 0: the palm on the drawer front's face at this z


def bar_front(ctx, q):
    b = bar0(ctx)
    if Z_PUSH > 0:                          # the front face: 36 mm behind the bar's axis (door_bar_offset)
        return np.array([XP, b[1] - q + 0.036, Z_PUSH])
    return np.array([XP, b[1] - q - 0.009, b[2]])


def shoulder(ctx):
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"])
    return np.asarray(k.body_pose("RightArm").p, float)


PB = knob("PB", 45.0)     # push direction tilted this far down from +y (the heel presses forward-down)
PHI = knob("PHI", 270.0)  # fingers rolled about the push direction from "down": 270 = pointing right (+x), thumb up
TOP = knob("TOP", 1)      # 1: the heel on the front panel's top-front corner (z 1.012); 0: on the bar's top-back quadrant
# plan-time probe (heel, TOP, XP 0.23): PB 30-45 / PHI 270 no joint flags at q 0.345 / 0.2 / 0.08 / 0 (wrist dev -8..+11, ext <= 53)


def push_dir():
    b = math.radians(PB)
    return np.array([0.0, math.cos(b), -math.sin(b)])


def palm_pose(ctx, q, standoff):
    """The heel of the hand on the bar, the palm facing forward-down (PB), the fingers to the right (PHI): the arm out
    to the side, thumb up, palm forward (pushprobe: no flags at q 0.08 / 0, wrist dev -13..+2 at 270)."""
    if "pf" not in _C:
        _C["pf"] = palm_frame(ctx, FLAT)
    d = push_dir()
    b = bar0(ctx)
    c = np.array([XP, b[1] - q, b[2]]) - 0.009 * d
    if TOP:
        c = np.array([XP, b[1] - q + 0.036, 1.012])      # the front face (door_bar_offset behind the bar) at the panel's top
    ref = np.cross(d, [1.0, 0.0, 0.0]); ref /= np.linalg.norm(ref)
    fw = rot(d, PHI) @ ref
    g = dd.pad_pose(_C["pf"], c, d, fw, standoff)
    if knob("DBG_PALM", 0):
        print(f"S11cw palm q {q:.3f} standoff {standoff:+.3f} contact {np.round(c, 3)} wrist goal {np.round(g.p, 3)}", flush=True)
    return g


# D_push allows the drawer (bar + rack) and ignores the plate: armplan plans the whole push on the world at the step's
# start, where the drawer front and the plate riding in it stand in the way of the later goals (the gate's sweep sets the
# drawer per goal but cannot move the plate, a free body). The hand stays in front of the 5 cm front panel.


# ... and the forearm keeps out of the drawer's present front panel even where the bar is allowed (d7: 66 mm, elbow straight):
# the moving drawer is ignored in the sim plan. The gate (GATE_SWEEP_CLEAR=1) keeps the per-goal clearance check against the
# drawer set to each goal's travel (its sweep).
PUSH_IGN = ("plate",) if knob("GATE_SWEEP_CLEAR", 0) else ("plate", "dw_lower_rack")


def push_via(ctx):
    """FIXED knots (no arc / RRT choice), from scene constants + the drawer's measured q: over the front panel
    (the heel VIA_DZ above its top-front corner, VIA_BACK in front), then down to the pre-touch knot right above the corner
    (PRE_DZ). Offsets are vertical, not back along the push line: back toward the body is out of the shoulder's rotation
    range at q 0.345 (g3-g7: rot -87, 33 mm short)."""
    q = q_drawer(ctx)
    c = palm_pose(ctx, q, 0.0)
    g_over = Pose(np.asarray(c.p) + np.array([0.0, -knob("VIA_BACK", 0.02), knob("VIA_DZ", 0.10)]), c.R)
    g_pre = Pose(np.asarray(c.p) + np.array([0.0, -knob("PRE_BACK", 0.012), knob("PRE_DZ", 0.04)]), c.R)
    return [g_over, g_pre]


def nat_contact(ctx):
    """The natural posture (armplan goals_only, ADL posture, trunk fixed) for the heel on the panel at the drawer's
    present q: the IK attractor (q_nom) of the approach, so it does not drift to the shoulder-rotation stop that the
    regulariser toward the release posture (pron 57, wrist flex 32, dev 26) pulls it to (g3-g6: rot -84..-87)."""
    q = q_drawer(ctx)
    r = PO.natural_solve(ctx, R_, {"c": palm_pose(ctx, q, -0.002)}, hand_q=FLAT, backend="armplan",
                         allow=("dw_lower_bar", "dw_lower_rack"), ignore=("plate",), trunk="fixed", idle=None)
    qn = {n: float(v) for n, v in (r.q or {}).items()}
    print("S11cw nat_contact q %.3f err %.1f flags %s | %s" % (q, r.err_mm, r.flags, " ".join(
        f"{n[2:]}:{math.degrees(qn[n]):.0f}" for n in sorted(qn) if n.startswith("R_") and not ("_index" in n or "_middle" in n
        or "_ring" in n or "_little" in n or "_thumb" in n))), flush=True)
    return qn


W_POST_V = {"shoulder_rot": knob("WP_ROT", 3.0), "forearm_pron": knob("WP_PRON", 2.0), "wrist_flex": 1.6, "wrist_dev": 2.4}


def via_plan(ctx):
    kw = dict(posture="adl", hand_q=FLAT, **PKV)
    kw["T"] = None
    if knob("VIA_NOM", 1):
        kw.update(q_nom=nat_contact(ctx), w_post=W_POST_V)
    goals = push_via(ctx)
    res = AP.plan_path(ctx, R_, goals, **kw)
    SP.log_plan(ctx, "D_via", res)
    return res


def in_plan(ctx):
    kw = dict(posture="adl", hand_q=FLAT, allow=("dw_lower_bar", "dw_lower_rack"), trunk="fixed")
    if knob("VIA_NOM", 1):
        kw.update(q_nom=nat_contact(ctx), w_post=W_POST_V)
    goals = push_in(ctx)
    ctx.blackboard.setdefault("stageplan_goal", {})["D_in"] = goals[-1]
    res = AP.plan_path(ctx, R_, goals, **kw)
    SP.log_plan(ctx, "D_in", res)
    return res


def push_pre(ctx):
    return [palm_pose(ctx, q_drawer(ctx), knob("PRE_OFF", 0.05))]


def push_in(ctx):
    return [palm_pose(ctx, q_drawer(ctx), -0.002)]


def push_goals(ctx):
    q0 = q_drawer(ctx)
    return [palm_pose(ctx, float(q), -PRESS) for q in np.linspace(q0, knob("Q_SHUT", -0.004), int(knob("N_PUSH", 4)) + 1)[1:]]


def push_plan(ctx):
    """The template plan of D_push (same kwargs), with the armplan report printed under DBG_PLAN."""
    mv = _C["mv_push"]
    kw = mv.kw(ctx)
    goals = push_goals(ctx)
    ctx.blackboard.setdefault("stageplan_goal", {})["D_push"] = goals[-1]
    res = AP.plan_path(ctx, R_, goals, **kw)
    SP.log_plan(ctx, "D_push", res)
    if knob("DBG_PLAN", 0):
        print(AP.table(res.report, "D_push "), flush=True)
    return res


def push_sweep(ctx):
    q0 = float(ctx.info["constants"]["objects"][DQ].get("q_start", 0.36))
    return [{DRW: float(q)} for q in np.linspace(q0, 0.0, 5)[1:]]


def push_out(ctx):
    """The heel lifts off the panel's top back along the push line and up (no finger gap to leave with TOP)."""
    W_ = wrist(ctx)
    # o1: the home from right above the bar's finger gap hooked the bar and pulled the drawer out (q 0.039, stance lost):
    # back out in front of the bar first, then up
    return [Pose(W_.p + np.array([0.0, -0.04, knob("OUT_DZ", 0.04)]), W_.R),
            Pose(W_.p + np.array([0.0, -knob("OUT_DY", 0.13), knob("OUT_DZ", 0.04)]), W_.R)]


LAG = knob("LAG", 0.02)                    # the push command never more than this ahead of the measured drawer (dd.LeafPush LAG_M)
LAG_BAND = knob("LAG_BAND", 0.01)          # ... the progress slows linearly over this band before LAG and holds at LAG


class PushGate:
    """The armplan push path's progress (FH.JointPath gate) is held so that the commanded wrist's travel toward the
    dishwasher (+y) since the step began never runs more than LAG ahead of the drawer's measured travel in (dd.LeafPush's
    lag cap on a planned path that keeps its trunk lean and natural posture). o2: the command ran on while the heel had not
    reached the panel (pinky on the bar), the compliant arm stored the error and flung the drawer (0.6 m/s, contact lost)."""

    def __init__(self):
        self.y0 = None
        self.smin, self.n_hold = 1.0, 0

    def __call__(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
        y = float(k.wrist(R_).p[1])
        k.sync(ctx.obs["mj_qpos"])
        q = q_drawer(ctx)
        if self.y0 is None:
            self.y0, self.q0, self.t0 = y, q, ctx.t
        ahead = (y - self.y0) - (self.q0 - q)
        s = float(np.clip((LAG - ahead) / max(LAG_BAND, 1e-6), 0.0, 1.0))
        if T_ACC > 0:          # with the linear (cruise) profile: the progress rate ramps up over T_ACC (no velocity step)
            s *= float(np.clip((ctx.t - self.t0) / T_ACC, 0.05, 1.0))
        if knob("DBG_GATE", 0) and int(round(ctx.t * 60)) % 3 == 0:
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
            pc = np.asarray(k.wrist(R_).p, float); k.sync(ctx.obs["mj_qpos"]); k._fk(); pm = np.asarray(k.wrist(R_).p, float)
            print(f"GATE t {ctx.t:.2f} q {q:.4f} ahead {1e3 * ahead:+.1f} s {s:.2f} cmd {np.round(pc, 3)} meas {np.round(pm, 3)} "
                  f"err_mm {1e3 * np.linalg.norm(pc - pm):.0f}", flush=True)
        if s < 0.5 and self.smin >= 0.5:
            self.n_hold += 1
            ctx.mark(skill="push_gate", event="hold", q=round(q, 4), ahead_mm=round(1e3 * ahead, 1))
        self.smin = s
        return s


PUSH_GATE = PushGate() if knob("GATE", 1) else None
# a CRUISE push (JointPath profile linear: constant command speed after the T_ACC ramp, no planned slow-down): the hand
# keeps pushing until the drawer reaches its stop (d9 minjerk: the command slowed faster than the free drawer (0.58 m/s^2 drag),
# contact lost for the last 4 cm, shut at 0.24 m/s); at the stop the lag cap ends the hand's travel
PUSH_PROFILE = "linear" if knob("CRUISE", 1) else "minjerk"
T_ACC = knob("T_ACC", 0.4) if PUSH_PROFILE == "linear" else 0.0


def d_exit(ctx):
    q = q_drawer(ctx)
    return (q <= 0.003, f"drawer q {q:.3f}")


EFF = {f"R_{d}": 0.8 for d in ("thumb", "index", "middle", "ring", "little")}


def b_entry(ctx):
    q = q_drawer(ctx)
    return (q >= 0.33, f"drawer out q {q:.3f}")


def _push_move(mv):
    _C["mv_push"] = mv
    return mv


def stages(info, ctx):
    return [
        SP.Stage("B_pick", [
            SP.Move("B_pre", R_, goals=pick_pre, hand_q=hand_open, plan_kw=PK),
            SP.Move("B_in", R_, goals=pick_in, hand_q=hand_open, allow=("plate",), plan_kw=PK, settle=True),
            SP.Hand("B_close", R_, hand_grip, 0.5, kw={"efforts": EFF}),
            SP.Move("B_lift", R_, goals=pick_lift, hand_q=hand_grip, held="plate", plan_kw=PK, step_kw={"efforts": EFF},
                    reach_tol=(10, 10)),
        ], entry=b_entry, exit=b_exit, events=("E1",), choices={"az": AZ, "tilt": TIL, "yaw": YAW}),
        SP.Stage("C_place", [
            SP.Move("C_carry", R_, goals=carry_goals, hand_q=hand_grip, held="plate", plan_kw=PK,
                    T=knob("T_CARRY", 2.0), step_kw={"efforts": EFF}),
            SP.Move("C_down", R_, goals=down_goals, hand_q=hand_grip, held="plate", allow=("dw_lower_rack",), plan_kw=PK,
                    T=knob("T_DOWN", 2.2), step_kw={"efforts": EFF}),
            SP.Hand("C_open", R_, hand_open, 0.4),
            SP.Move("C_up", R_, goals=up_goals, hand_q=hand_open, allow=("plate", "dw_lower_rack"), plan_kw=PK, reach_tol=(15, 20)),
        ], exit=c_exit, events=("E2",), choices={"slot_x": SLOT_X}),
        SP.Stage("D_push", [
            # trunk held as the place left it (d6: D_in's trunk search straightened 17 -> 1 deg in 0.7 s: stance lost backward)
            SP.Move("D_via", R_, plan=via_plan, hand_q=FLAT, plan_kw=PKV, T=knob("T_VIA", 1.8), reach_tol=(10, 8)),
            SP.Move("D_in", R_, plan=in_plan, goals=push_in, hand_q=FLAT, allow=("dw_lower_bar", "dw_lower_rack"),
                    plan_kw=PKF, settle=True, T=knob("T_DIN", 0.9), reach_tol=(5, 6)),   # the push presses 8 mm in
            _push_move(SP.Move("D_push", R_, plan=push_plan, goals=push_goals, hand_q=FLAT, allow=("dw_lower_bar", "dw_lower_rack"), plan_kw=PKA,
                    T=knob("T_PUSH", 2.2), sweep=None if knob("NO_SWEEP", 0) else push_sweep, ignore=PUSH_IGN,
                    step_kw=dict({"gate": PUSH_GATE} if PUSH_GATE is not None else {}, profile=PUSH_PROFILE))),
            SP.Move("D_out", R_, goals=push_out, hand_q=FLAT, allow=("dw_lower_bar", "dw_lower_rack"), ignore=("plate",), plan_kw=PKO,
                    T=knob("T_OUT", 1.0), reach_tol=(20, 15)),
        ], exit=d_exit, events=("E3", "E4"), choices={"xp": XP, "pb": PB, "phi": PHI}),
        SP.Stage("E_home", [SP.Home("E_home", R_, T=knob("T_HOME", 3.6), kw={"trunk": True}),
                            # the idle L arm was left bent (elbow 68, the armplan idle pose from the place on): L hand 187 mm
                            # from its start at the end (d13); it hangs again together with the right arm
                            SP.Home("E_homeL", "L", T=knob("T_HOME", 3.6), lane="L", after="D_out"),
                            # a run ended 1 s after the home with the body still swaying (wrist 1.5-2.7 cm/s): E5 needs 0.5 s still
                            SP.Raw(Step("E_rest", SP.Rest(knob("T_REST", 2.5)), lane=R_, after="E_home"))], events=("E5",)),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
