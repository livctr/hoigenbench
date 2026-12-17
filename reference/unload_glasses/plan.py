"""unload_glasses v6 plan (from the v5 plan; task v6: rim-down storage, door 40, drawer 0.33) (stage template, _lib/stageplan.py). Per glass (glass2 first, then glass1):
P pick: tilted C-approach wrap (G1) on the inverted glass on its peg, close, lift over the tub's left wall.
S set-down: carry to the counter, the glass still inverted, down, open, out.
R retake + place: a THUMB-UP untilted wrap (G2, computed on a virtual upright copy of the inverted glass) on the counter,
  lift, carry, onto the cabinet shelf RIM DOWN (no turn), open, back out. Then F (door) before D (push).
D push: the drawer shut with the heel of the hand (load_plate_dishwasher's D_push: PushGate + cruise).
F door: the palm on the cabinet door's outer face, swept shut.  E: home + rest.
Knobs: _lib/knobs.knob (HGB_KNOBS / env)."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hoigenbench.agents.adl.policy import PlanPolicy
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.executor import Step
from _lib import stageplan as SP, drawer_door as dd, posture as PO, armplan as AP
from _lib.knobs import knob

TASK = "unload_glasses"
R_ = "R"
DRW, DQ = "dw_upper_slide", "dw_upper"
CAB_J = "cab_hinge"
ORDER = ("glass1", "glass2")      # v7: right glass first (the forearm would cross it to reach glass2)
# v7 (countertop unit): ONE thumb-up wrap per glass from the rack to the shelf (plan-time scan: pick 1.0 / 2.2 mm, shelf 0.1 / 2.7 mm)
G2P = {"glass1": (knob("G2H_1", 0.10), knob("G2T_1", 30.0), knob("G2A_1", 330.0)),
       "glass2": (knob("G2H_2", 0.10), knob("G2T_2", 30.0), knob("G2A_2", 330.0))}
# G1 pick grasp (plan-time scan: tilt 60, h 0.04, az 330 = 3.5-4.3 mm)
G1 = {"glass2": (knob("G1T_2", 60.0), knob("G1H_2", 0.04), knob("G1A_2", 330.0)),
      "glass1": (knob("G1T_1", 60.0), knob("G1H_1", 0.04), knob("G1A_1", 330.0))}
SPOT = (knob("SPOT_X", -0.04), knob("SPOT_Y", 0.07))           # counter set-down spot (glass axis)
SPIN = knob("SPIN", 180.0)                                     # glass spin about vertical at the set-down (scan2: 180)
G2H, G2T = knob("G2H", 0.09), knob("G2T", -999.0)              # retake wrap: palm height from the RIM (virtual upright base), tilt
G2A = knob("G2A", 210.0)                                       # retake az (scan)
SHELF = {"glass1": (knob("SH1_X", 0.31), knob("SH1_Y", 0.10)), "glass2": (knob("SH2_X", 0.16), knob("SH2_Y", 0.10))}
SHELF_Z = 1.191
LIFT = knob("LIFT", 0.31)                                      # glass mouth over the tub's left wall (top 1.105)
EFF = {f"R_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
PK = {"trunk": "search"}
PKF = {"trunk": "fixed"}
_C = {}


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


def gpose(ctx, g):
    o = ctx.scene.obj(g)
    return Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy())


def jq(ctx, name):
    import mujoco
    m = ctx.kin.m
    return float(np.asarray(ctx.obs["mj_qpos"])[int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)])])


def q_drawer(ctx):
    try:
        return jq(ctx, DRW)
    except Exception:
        return dd.joint_q(ctx, DQ)


# ---------------- grasp shapes ----------------
def w1(ctx, g):
    t = G1[g][0]
    return ctx.hands[R_].shape("wrap", radius=0.031, obj=ctx.scene.obj(g), thumb="body", tilt_deg=t)


def vup(ctx, g):
    """A virtual UPRIGHT copy occupying the inverted glass's volume (base at the rim): its wrap is thumb-up (the wrap
    of the inverted glass itself is generated thumb-down, at the joint stops in a plan-time scan)."""
    import copy
    o = ctx.scene.obj(g); v = copy.copy(o)
    P = gpose(ctx, g)
    up = np.asarray(P.R)[:, 2]
    v.pos = np.asarray(P.p) + (float(o.height) * up if up[2] < 0 else 0.0 * up)
    yaw = math.degrees(math.atan2(np.asarray(P.R)[1, 0], np.asarray(P.R)[0, 0]))
    t = math.radians(yaw) / 2.0
    v.quat = np.array([math.cos(t), 0.0, 0.0, math.sin(t)])
    return v


def w2(ctx, g):
    t = G2P[g][1]
    kw = {} if t < -900 else {"tilt_deg": t}
    return ctx.hands[R_].shape("wrap", radius=0.031, obj=vup(ctx, g), thumb="body", **kw)


def q_open(w):
    return dict(w.at(-0.3))


def q_grip(w):
    return dict(w.at(knob("GRIP_A", 2.0)))


def approach(w, W_):
    try:
        a = np.asarray(w.approach_dir(np.asarray(W_.R)), float)
    except Exception:
        a = np.asarray(W_.R) @ np.array([0.0, 0.0, -1.0])
    return a / max(np.linalg.norm(a), 1e-9)


# ---------------- P: pick from the rack ----------------
def p_goals_pre(g):
    def fn(ctx):
        w = w1(ctx, g); _, h, az = G1[g]
        W_ = w.wrist_for(ctx.scene.obj(g), region=(h, az))
        _C[("W1", g)] = W_
        a = approach(w, W_)
        # a back-off along the approach put the forearm through the tub's left wall (-41 mm, stance lost 4.85 s):
        # come down from straight above the grasp (the forearm stays steep over the 0.30 m tub walls)
        back = np.asarray(W_.p) - knob("P_BACK", 0.02) * a
        return [Pose(back + np.array([0, 0, knob("P_UP", 0.16)]), W_.R), Pose(back + np.array([0, 0, 0.04]), W_.R)]
    return fn


def p_goals_in(g):
    return lambda ctx: [_C[("W1", g)]]


def p_goals_lift(g):
    def fn(ctx):
        W_ = wrist(ctx)
        return [Pose(W_.p + np.array([0.0, 0.0, 0.10]), W_.R), Pose(W_.p + np.array([-0.02, -0.02, LIFT]), W_.R)]
    return fn


def p_exit(g):
    def fn(ctx):
        z = float(gpose(ctx, g).p[2])
        return (z > 0.951 + 0.25, f"{g} base z {z:.3f}")
    return fn


def rel_meas(ctx, g):
    rel = compose(inverse(gpose(ctx, g)), wrist(ctx))
    _C[("rel", g)] = rel
    return rel


# ---------------- S: set-down on the counter (inverted) ----------------
def counter_pose(ctx, g, dz):
    o = ctx.scene.obj(g)
    Rinv = rot([0, 1, 0], 180.0)
    R = rot([0, 0, 1], SPIN) @ Rinv
    return Pose(np.array([SPOT[0], SPOT[1], 0.91 + float(o.height) + dz]), R)


def s_goals_carry(g):
    def fn(ctx):
        rel = rel_meas(ctx, g)
        return [compose(counter_pose(ctx, g, knob("S_ABOVE", 0.05)), rel)]
    return fn


def s_goals_down(g):
    def fn(ctx):
        rel = rel_meas(ctx, g)
        return [compose(counter_pose(ctx, g, -knob("S_PRESS", 0.003)), rel)]
    return fn


def s_goals_out(g):
    def fn(ctx):
        W_ = wrist(ctx); w = w1(ctx, g)
        a = approach(w, W_)
        return [Pose(W_.p - knob("S_OUT", 0.06) * a + np.array([0, 0, 0.03]), W_.R)]
    return fn


def s_exit(g):
    def fn(ctx):
        p = gpose(ctx, g).p
        ok = abs(p[2] - (0.91 + 0.14)) < 0.02 and p[1] > 0.03
        return (ok, f"{g} on the counter? base {np.round(p, 3)}")
    return fn


# ---------------- R: retake, turn upright, shelf place ----------------
def r_goals_pre(g):
    def fn(ctx):
        w = w2(ctx, g)
        W_ = w.wrist_for(vup(ctx, g), region=(G2P[g][0], G2P[g][2]))
        _C[("W2", g)] = W_
        a = approach(w, W_)
        back = np.asarray(W_.p) - knob("R_BACK", 0.05) * a
        return [Pose(back + np.array([0, 0, knob("R_PREUP", 0.06)]), W_.R), Pose(back + np.array([0, 0, 0.01]), W_.R)]
    return fn


def r_goals_in(g):
    return lambda ctx: [_C[("W2", g)]]


def r_goals_lift(g):
    def fn(ctx):
        W_ = wrist(ctx)
        return [Pose(W_.p + np.array([0.0, -0.02, knob("R_LIFT", 0.08)]), W_.R)]
    return fn


def shelf_pose(ctx, g, dz, spin=0.0):
    """v6: the glass stands RIM DOWN on the shelf (its pos = the base centre, on top)."""
    x, y = SHELF[g]
    o = ctx.scene.obj(g)
    return Pose(np.array([x, y, SHELF_Z + float(o.height) + dz]), rot([0, 0, 1], spin) @ rot([0, 1, 0], 180.0))


def shelf_spin(ctx, g, rel):
    """The glass's spin about its (now vertical) axis at the shelf: the most natural of a 30 deg grid (pinned once)."""
    key = ("spin", g)
    if key in _C:
        return _C[key]
    pin = knob(f"SH_SPIN_{g[-1]}", -999.0)
    if pin > -900:
        _C[key] = pin
        return pin
    cands = {float(s): compose(shelf_pose(ctx, g, 0.0, float(s)), rel) for s in range(0, 360, 30)}
    r = PO.natural_solve(ctx, R_, cands, hand_q=q_grip(w2(ctx, g)), backend="armplan", ignore=ORDER, trunk="search", idle=None)
    print(f"S11dk shelf spin {g}: {r.key} err {r.err_mm:.1f} rot {r.rot_deg:.1f} flags {r.flags}", flush=True)
    _C[key] = float(r.key)
    return _C[key]


def r_goals_carry(g):
    def fn(ctx):
        rel = rel_meas(ctx, g)
        sp = shelf_spin(ctx, g, rel)
        front = shelf_pose(ctx, g, knob("R_ABOVE", 0.04), sp)
        pre = Pose(np.asarray(front.p) + np.array([0.0, -knob("R_FRONT", 0.16), 0.0]), front.R)
        return [compose(pre, rel), compose(front, rel)]
    return fn


def r_goals_down(g):
    def fn(ctx):
        # re-measuring the grip after the carry planned 130 mm off (through the cabinet): keep the carry's grip
        rel = _C[("rel", g)] if (("rel", g) in _C and knob("DOWN_REL_CARRY", 1)) else rel_meas(ctx, g)
        return [compose(shelf_pose(ctx, g, -knob("R_PRESS", 0.003), _C[("spin", g)]), rel)]
    return fn


def r_goals_out(g):
    def fn(ctx):
        W_ = wrist(ctx); w = w2(ctx, g)
        a = approach(w, W_)
        p1 = np.asarray(W_.p) - knob("R_OUT", 0.09) * a + np.array([0, 0, 0.01])
        p2 = p1 + np.array([0.0, -0.16, 0.02])
        return [Pose(p1, W_.R), Pose(p2, W_.R)]
    return fn


def r_exit(g):
    def fn(ctx):
        P = gpose(ctx, g)
        tilt = math.degrees(math.acos(np.clip(np.asarray(P.R)[2, 2], -1, 1)))
        return (tilt > 165 and abs(P.p[2] - SHELF_Z - 0.140) < 0.02, f"{g} tilt {tilt:.0f} base {np.round(P.p, 3)}")
    return fn


def glass_stages(g):
    s = g[-1]
    return [
        SP.Stage(f"R{s}", [
            SP.Move(f"R{s}_pre", R_, goals=r_goals_pre(g), hand_q=lambda ctx, g=g: q_open(w2(ctx, g)), plan_kw=PK),
            SP.Move(f"R{s}_in", R_, goals=r_goals_in(g), hand_q=lambda ctx, g=g: q_open(w2(ctx, g)), allow=(g,), plan_kw=PKF, settle=True),
            SP.Hand(f"R{s}_close", R_, lambda ctx, g=g: q_grip(w2(ctx, g)), 0.6, kw={"efforts": EFF}),
            SP.Move(f"R{s}_lift", R_, goals=r_goals_lift(g), hand_q=lambda ctx, g=g: q_grip(w2(ctx, g)), held=g, plan_kw=PKF,
                    step_kw={"efforts": EFF}, reach_tol=(15, 10), T=knob("T_RLIFT", 0.8)),
            SP.Move(f"R{s}_carry", R_, goals=r_goals_carry(g), hand_q=lambda ctx, g=g: q_grip(w2(ctx, g)), held=g, plan_kw=PK,
                    step_kw={"efforts": EFF}, T=knob("T_RCARRY", 2.6)),
            SP.Move(f"R{s}_down", R_, goals=r_goals_down(g), hand_q=lambda ctx, g=g: q_grip(w2(ctx, g)), held=g,
                    allow=("cab_mount_bottom",), plan_kw=PKF, step_kw={"efforts": EFF}, T=knob("T_RDOWN", 1.0)),
            SP.Hand(f"R{s}_open", R_, lambda ctx, g=g: dict(w2(ctx, g).at(knob("OPEN_REL", -0.8))), 0.5),
            SP.Move(f"R{s}_out", R_, goals=r_goals_out(g), hand_q=lambda ctx, g=g: dict(w2(ctx, g).at(knob("OPEN_REL", -0.8))), allow=(g,), plan_kw=PKF,
                    reach_tol=(20, 15), T=knob("T_ROUT", 1.2)),
        ], exit=r_exit(g), events=("E1", "E2", "E4") if s == "1" else ("E5",), choices={"g2": G2P[g], "shelf": SHELF[g]}),
    ]


# ---------------- D: drawer push (load_plate_dishwasher D_push, re-based to dw_upper) ----------------
FLAT = {**{f"R_{f}_mcp_flex": knob("FL_MCP", 0.10) for f in ("index", "middle", "ring", "little")},
        **{f"R_{f}_curl": knob("FL_CURL", 0.15) for f in ("index", "middle", "ring", "little")},
        "R_thumb_cmc_flex": knob("FL_TF", 0.2), "R_thumb_cmc_abd": knob("FL_TA", 0.0), "R_thumb_cmc_opp": knob("FL_TO", 0.0),
        "R_thumb_mcp_flex": 0.1, "R_thumb_ip_flex": 0.1}
XP = knob("XP", 0.23)
PB = knob("PB", 45.0)
PHI = knob("PHI", 270.0)
PANEL_TOP = 1.165                       # dw_upper_dfront top (z 0.975 + 0.19)
PANEL_FRONT0 = -0.452 + 0.45            # the front panel's front face at q 0 is y -0.502 + 0.45; its top-front corner
PRESS = knob("PRESS", 0.008)


def bar0(ctx):
    return np.asarray(ctx.info["constants"]["objects"][DQ]["handle_pose0"]["pos"], float)


def palm_frame(ctx, hand_q):
    pad, f_loc, n_loc = dd.pad_frame(ctx, R_, hand_q)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hand_q); k.mj.mj_kinematics(k.m, k.d)
    W_ = k.wrist(R_)
    kn = k.body_pose("RightHandMiddle1").p
    loc = np.asarray(W_.R).T @ (0.55 * (np.asarray(kn) - np.asarray(W_.p))) + 0.020 * np.asarray(n_loc)
    k.sync(ctx.obs["mj_qpos"])
    return loc, f_loc, n_loc


def push_dir():
    b = math.radians(PB)
    return np.array([0.0, math.cos(b), -math.sin(b)])


def palm_pose(ctx, q, standoff):
    if "pf" not in _C:
        _C["pf"] = palm_frame(ctx, FLAT)
    d = push_dir()
    b = bar0(ctx)
    c = np.array([XP, b[1] - q + 0.036, PANEL_TOP])     # the panel's top-front corner (door_bar_offset behind the bar)
    ref = np.cross(d, [1.0, 0.0, 0.0]); ref /= np.linalg.norm(ref)
    fw = rot(d, PHI) @ ref
    return dd.pad_pose(_C["pf"], c, d, fw, standoff)


PKV = {"trunk": "search", "rrt": False, "arc": False, "via_blend_m": knob("VIA_BLEND", 0.04),
       "margin": {"hand": 0.010, "fing": 0.010}}
PKA = {"trunk": "search", "trunk_limit": {"flex": float(knob("TFLEX", 30.0)), "reason": "standing lean to push the drawer shut"},
       "rrt": False, "arc": False, "margin": {"up": 0.004}}
# K_push idle (L) arm: 0 = auto re-plan (swung the forearm into Spine2 in a dev run, 106 N at 23.77 s), 1 = held ("check")
PKAK = dict(PKA, idle=("check" if int(knob("KIDLE", 1)) == 1 else "auto"))
# F_* / E_back idle (L) arm: 1 = held ("check", rides with the trunk); 0 = default (swung back ~45 deg ext, 32.5 s-end)
PKC = dict(PK, idle="check") if int(knob("LIDLE", 1)) == 1 else PK
PKO = {"trunk": "fixed", "rrt": False, "arc": False, "margin": {"up": 0.004}}


def push_via(ctx):
    q = q_drawer(ctx)
    c = palm_pose(ctx, q, 0.0)
    return [Pose(np.asarray(c.p) + np.array([0.0, -0.02, knob("VIA_DZ", 0.10)]), c.R),
            Pose(np.asarray(c.p) + np.array([0.0, -0.012, knob("PRE_DZ", 0.04)]), c.R)]


def push_in(ctx):
    return [palm_pose(ctx, q_drawer(ctx), -0.002)]


def push_goals(ctx):
    q0 = q_drawer(ctx)
    return [palm_pose(ctx, float(q), -PRESS) for q in np.linspace(q0, knob("Q_SHUT", -0.004), int(knob("N_PUSH", 4)) + 1)[1:]]


def push_sweep(ctx):
    q0 = q_drawer(ctx)
    return [{DRW: float(q)} for q in np.linspace(q0, 0.0, 5)[1:]]


def push_out(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([0.0, -0.04, 0.04]), W_.R), Pose(W_.p + np.array([0.0, -0.13, 0.04]), W_.R)]


LAG, LAG_BAND = knob("LAG", 0.02), knob("LAG_BAND", 0.01)
T_ACC = knob("T_ACC", 0.4)


class PushGate:
    """The push path's progress is held so the commanded wrist's travel toward the dishwasher never runs more than
    LAG ahead of the drawer's measured travel in (dd.LeafPush's lag cap)."""

    def __init__(self):
        self.y0 = None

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
        s *= float(np.clip((ctx.t - self.t0) / T_ACC, 0.05, 1.0))
        return s


def d_exit(ctx):
    q = q_drawer(ctx)
    return (q <= 0.003, f"drawer q {q:.3f}")


# ---------------- F: cabinet door close (palm on the outer face) ----------------
FLATD = dict(FLAT)
DR = knob("DR", 0.25)                  # contact radius from the hinge along the leaf
DZ = knob("DZ", 0.25)                  # contact height above the pivot (pivot z 1.177)
DROLL = knob("DROLL", 60.0)            # fingers rolled about the push direction from "up"
T_DOOR = 0.019


def cab_q(ctx):
    return jq(ctx, CAB_J)


def door_contact(ctx, q, standoff):
    C = ctx.info["constants"]["objects"]["cab"]
    piv = np.asarray(C["joint"]["pivot_world"], float)
    n = np.array([math.sin(q), -math.cos(q), 0.0])           # outer normal (hinge right)
    d = -n
    c = piv + DR * np.array([-math.cos(q), -math.sin(q), 0.0]) + T_DOOR * n + np.array([0, 0, DZ])
    if "pfd" not in _C:
        _C["pfd"] = palm_frame(ctx, FLATD)
    fw = rot(d, DROLL) @ np.array([0, 0, 1.0])
    return dd.pad_pose(_C["pfd"], c, d, fw, standoff)


def door_pre(ctx):
    q = cab_q(ctx)
    c = door_contact(ctx, q, knob("DOOR_PRE", 0.05))
    return [c]


def door_via(ctx):
    """After R2 the hand is on the open door's INNER side (the outer face looks right-front): go round the free edge
    (back toward the body, then right) before the pre pose, or F_pre pushes the door further open (44 -> 90 deg)."""
    c = door_pre(ctx)[0]
    y, z = knob("FV_Y", -0.56), knob("FV_Z", 1.30)
    return [Pose(np.array([knob("FV_X1", 0.10), y, z]), c.R), Pose(np.array([knob("FV_X2", 0.32), y, z]), c.R)]


def door_in(ctx):
    return [door_contact(ctx, cab_q(ctx), knob("DIN", 0.015))]     # DIN > 0 stops short (fingers flicked the door in a dev run)


def door_goals(ctx):
    q0 = cab_q(ctx)
    return [door_contact(ctx, float(q), -knob("DPRESS", 0.003)) for q in np.linspace(q0, math.radians(knob("DQ_SHUT", 1.0)), 6)[1:]]


def door_sweep(ctx):
    q0 = cab_q(ctx)
    return [{CAB_J: float(max(q, 0.0))} for q in np.linspace(q0, 0.0, 6)[1:]]


def door_out(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([-0.03, -0.08, 0.0]), W_.R)]


def f_shut(ctx):
    """Guard: end F_push as soon as the cabinet door reads shut (the sweep kept pushing a shut door -> step_back)."""
    return math.degrees(cab_q(ctx)) <= knob("FGUARD_DEG", 2.0)


def f_exit(ctx):
    q = math.degrees(cab_q(ctx))
    return (q <= 2.0, f"cab door {q:.1f} deg")


# ---------------- v7: K = rack push (palm on the rack's front bar, +y), L = door lift (palm under the dropped door) --------
DJ = "dw_door_hinge"
XK = knob("XK", -0.03)                  # push point x on the rack bar (the rack is centred at x -0.18)
KA = knob("KA", 60.0)                   # fingers from -x (left) toward up, deg
KPRESS = knob("KPRESS", 0.02)


def k_pose(ctx, q, standoff):
    if "pfk" not in _C:
        _C["pfk"] = palm_frame(ctx, FLAT)
    b = bar0(ctx)
    c = np.array([XK, b[1] - q - 0.008, b[2]])
    tl = math.radians(knob("KTILT", 60.0))     # palm normal tilted down (press the bar's near-top edge)
    d = np.array([0.0, math.cos(tl), -math.sin(tl)])
    c = c + np.array([0.0, 0.0, knob("KDZ", 0.0)])
    a = math.radians(KA)
    fw = np.array([-math.cos(a), 0.0, math.sin(a)])
    fw = fw - d * float(fw @ d); fw = fw / np.linalg.norm(fw)
    return dd.pad_pose(_C["pfk"], c, d, fw, standoff)


def k_pre(ctx):
    c = k_pose(ctx, q_drawer(ctx), 0.0)
    return [Pose(np.asarray(c.p) + np.array([0.0, -0.06, 0.05]), c.R), Pose(np.asarray(c.p) + np.array([0.0, -0.02, 0.0]), c.R)]


def k_in(ctx):
    return [k_pose(ctx, q_drawer(ctx), -0.002)]


def k_goals(ctx):
    q0 = q_drawer(ctx)
    return [k_pose(ctx, float(q), -KPRESS) for q in np.linspace(q0, knob("KQ_SHUT", -0.04), int(knob("N_K", 5)) + 1)[1:]]


def k_sweep(ctx):
    q0 = q_drawer(ctx)
    return [{DRW: float(max(q, 0.0))} for q in np.linspace(q0, 0.0, 6)[1:]]


def k_out(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([0.0, -0.08, 0.02]), W_.R)]


def k_exit(ctx):
    q = q_drawer(ctx)
    return (q <= knob("K_EXIT_Q", 0.06), f"rack q {q:.3f}")


ZL = knob("ZL", 0.26)                   # palm along the door from the hinge (the bar is at 0.32, behind it)
XL = knob("XL", -0.10)                  # palm x (world) on the door
LA = knob("LA", 0.0)                    # fingers: 0 = toward the hinge (forward at 90 deg), + rolls toward -x
LPRESS = knob("LPRESS", 0.008)


def door_q(ctx):
    return jq(ctx, DJ)


def l_pose(ctx, q, standoff):
    if "pfl" not in _C:
        _C["pfl"] = palm_frame(ctx, FLAT)
    P = np.asarray(ctx.info["constants"]["objects"]["dw_door"]["joint"]["pivot_world"], float)
    c = np.array([XL, P[1] - ZL * math.sin(q), P[2] + ZL * math.cos(q)])
    d = np.array([0.0, math.cos(q), math.sin(q)])
    f0 = np.array([0.0, math.sin(q), -math.cos(q)])
    fw = rot(d, LA) @ f0
    return dd.pad_pose(_C["pfl"], c, d, fw, standoff)


def l_pre(ctx):
    q = door_q(ctx)
    c = l_pose(ctx, q, 0.0)
    return [Pose(np.asarray(c.p) + np.array([0.0, -0.05, -0.08]), c.R), Pose(np.asarray(c.p) + np.array([0.0, 0.0, -0.03]), c.R)]


def l_in(ctx):
    return [l_pose(ctx, door_q(ctx), -0.002)]


def l_goals(ctx):
    q0 = door_q(ctx)
    return [l_pose(ctx, float(q), -LPRESS) for q in np.linspace(q0, math.radians(knob("LQ_SHUT", -1.0)), int(knob("N_L", 7)) + 1)[1:]]


def l_sweep(ctx):
    q0 = door_q(ctx)
    return [{DJ: float(max(q, 0.0))} for q in np.linspace(q0, 0.0, 8)[1:]]


def l_out(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([0.0, -0.10, 0.0]), W_.R)]


def l_exit(ctx):
    q = math.degrees(door_q(ctx))
    return (q <= 2.0, f"dw door {q:.1f} deg")



# ---------------- W: dishwasher door lift-shut with the handle bar seated in the thumb-index web (neutral forearm) ----------
WEBQ = {**{f"R_{f}_mcp_flex": knob("WB_MCP", 0.15) for f in ("index", "middle", "ring", "little")},
        **{f"R_{f}_curl": knob("WB_CURL", 0.25) for f in ("index", "middle", "ring", "little")},
        "R_thumb_cmc_flex": knob("WB_TF", 0.1), "R_thumb_cmc_abd": knob("WB_TA", 0.6), "R_thumb_cmc_opp": knob("WB_TO", 0.0),
        "R_thumb_mcp_flex": 0.05, "R_thumb_ip_flex": 0.05}
XW = knob("XW", 0.0)                  # bar point x (bar spans x -0.38..0.02)


def web_frame(ctx):
    """Web point (between the index MCP and the thumb's 2nd segment) + finger dir + palmar normal, wrist frame."""
    pad, f_loc, n_loc = dd.pad_frame(ctx, R_, WEBQ)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(WEBQ); k.mj.mj_kinematics(k.m, k.d)
    W_ = k.wrist(R_)
    w = 0.5 * (np.asarray(k.body_pose("RightHandIndex1").p) + np.asarray(k.body_pose("RightHandThumb2").p))
    loc = np.asarray(W_.R).T @ (w - np.asarray(W_.p))
    rad = np.cross(f_loc, n_loc); rad = rad / np.linalg.norm(rad)
    loc = loc + knob("WEB_R", 0.008) * rad - knob("WEB_F", 0.0) * np.asarray(f_loc)
    k.sync(ctx.obs["mj_qpos"])
    return loc, f_loc, n_loc


def bar_at(q):
    P = np.array([XW, 0.06, 0.955])
    return P + knob("BAR_S", 0.32) * np.array([0.0, -math.sin(q), math.cos(q)]) + 0.036 * np.array([0.0, -math.cos(q), -math.sin(q)])


def w_pose(ctx, q, standoff, a_deg):
    if "pfw" not in _C:
        _C["pfw"] = web_frame(ctx)
    a = math.radians(a_deg)
    f_w = np.array([0.0, math.cos(a), -math.sin(a)])
    d = np.array([0.0, math.sin(a), math.cos(a)])          # the web's opening (radial side) for palm -x
    r = math.radians(knob("WROLL", 10.0))                   # palm rolled from -x toward down (pronation)
    n_w = math.cos(r) * np.array([-1.0, 0.0, 0.0]) - math.sin(r) * d
    c = bar_at(q) - 0.009 * d
    if knob("WTAN", 1) and standoff < 0:                    # v7: press = lead along the door's arc, not into the hinge
        c = c - standoff * np.array([0.0, math.cos(q), math.sin(q)]); standoff = 0.0
    return dd.pad_pose(_C["pfw"], c, d, f_w, standoff, n_w=n_w)


def w_a(q):
    """forearm / finger tilt down from horizontal: WA0 at the open door (90) -> WA1 at QW_END."""
    q0, q1 = math.radians(90.0), math.radians(knob("QW_END", 10.0))
    u = min(max((q0 - q) / max(q0 - q1, 1e-6), 0.0), 1.0)
    return knob("WA0", 40.0) + u * (knob("WA1", 65.0) - knob("WA0", 40.0))


def w_pre(ctx):
    q = door_q(ctx)
    a = w_a(q)
    p = w_pose(ctx, q, 0.0, a)
    vx = knob("WV_X", 0.16)                                 # round the leaf's right edge (no gap between its free edge and the belly)
    return [Pose(np.array([vx, knob("WV_Y", -0.28), 1.06]), p.R), Pose(np.array([vx, knob("WV_Y", -0.28), knob("WV_Z", 0.86)]), p.R),
            Pose(np.asarray(p.p) + np.array([0.0, -0.01, -0.03]), p.R)]


def w_in(ctx):
    q = door_q(ctx)
    return [w_pose(ctx, q, -0.002, w_a(q))]


def w_goals(ctx):
    q0 = door_q(ctx)
    return [w_pose(ctx, float(q), -knob("WPRESS", 0.012), w_a(float(q)))
            for q in np.linspace(q0, math.radians(knob("QW_END", 10.0)), int(knob("N_W", 6)) + 1)[1:]]


def w_sweep(ctx):
    q0 = door_q(ctx)
    return [{DJ: float(q)} for q in np.linspace(q0, math.radians(knob("QW_END", 10.0)), 7)[1:]]


def w_out(ctx):
    W_ = wrist(ctx)
    return [Pose(W_.p + np.array([0.0, -0.08, -0.04]), W_.R)]


def w_exit(ctx):
    q = math.degrees(door_q(ctx))
    return (q <= knob("QW_END", 10.0) + 5.0, f"dw door {q:.1f} deg")


def stages(info, ctx):
    st = []
    for g in ORDER:
        st += glass_stages(g)
    st += [
        SP.Stage("K_rack", [
            SP.Move("K_pre", R_, goals=k_pre, hand_q=FLAT, plan_kw=PK, T=knob("T_KPRE", 1.6), reach_tol=(12, 10)),
            SP.Move("K_in", R_, goals=k_in, hand_q=FLAT, allow=("dw_upper_bar", "dw_upper_rack"), plan_kw=PKF, settle=True,
                    T=0.7, reach_tol=(6, 6)),
            SP.Move("K_push", R_, goals=k_goals, hand_q=FLAT, allow=("dw_upper_bar", "dw_upper_rack"), plan_kw=PKAK,
                    T=knob("T_KPUSH", 2.2), sweep=k_sweep, ignore=ORDER, step_kw=dict(profile="linear")),
            SP.Move("K_out", R_, goals=k_out, hand_q=FLAT, allow=("dw_upper_bar", "dw_upper_rack"), plan_kw=PKO, T=0.8, reach_tol=(20, 15)),
        ], exit=k_exit, events=("E6",), choices={"xk": XK, "ka": KA}),
        SP.Stage("L_door", [
            SP.Move("L_pre", R_, goals=l_pre, hand_q=FLAT, plan_kw=PK, T=knob("T_LPRE", 1.4), reach_tol=(12, 10)),
            SP.Move("L_in", R_, goals=l_in, hand_q=FLAT, allow=("dw_door", "dw_door_handle"), plan_kw=PKF, settle=True,
                    T=0.7, reach_tol=(6, 6)),
            SP.Move("L_lift", R_, goals=l_goals, hand_q=FLAT, allow=("dw_door", "dw_door_handle", "dw"), plan_kw=PKA,
                    T=knob("T_LLIFT", 2.6), sweep=l_sweep, ignore=ORDER),
            SP.Move("L_out", R_, goals=l_out, hand_q=FLAT, allow=("dw_door", "dw_door_handle"), plan_kw=PKO, T=0.8, reach_tol=(20, 15)),
        ], exit=l_exit, choices={"zl": ZL, "xl": XL, "la": LA}),
        SP.Stage("W_door", [
            SP.Move("W_pre", R_, goals=w_pre, hand_q=WEBQ, plan_kw=PK, T=knob("T_WPRE", 1.6), reach_tol=(15, 12)),
            SP.Move("W_in", R_, goals=w_in, hand_q=WEBQ, allow=("dw_door", "dw_door_handle"), plan_kw=PKF, settle=True,
                    T=0.6, reach_tol=(8, 8)),
            SP.Move("W_lift", R_, goals=w_goals, hand_q=WEBQ, allow=("dw_door", "dw_door_handle", "dw", "dw_upper_rack", "dw_upper_bar"),
                    plan_kw=(PKF if knob("WFIX", 0) else PKA), T=knob("T_WLIFT", 2.6), sweep=w_sweep, ignore=ORDER),
            SP.Move("W_out", R_, goals=w_out, hand_q=WEBQ, allow=("dw_door", "dw_door_handle"), plan_kw=PKO, T=0.7, reach_tol=(20, 15)),
        ], exit=w_exit, choices={"xw": XW}),
        SP.Stage("F_door", [
            SP.Move("F_via", R_, goals=door_via, hand_q=FLATD, plan_kw=PKC, T=knob("T_FVIA", 1.6), reach_tol=(30, 30)),
            SP.Move("F_pre", R_, goals=door_pre, hand_q=FLATD, plan_kw=PKC, T=knob("T_FPRE", 1.6), reach_tol=(15, 10)),
            SP.Move("F_in", R_, goals=door_in, hand_q=FLATD, allow=("cab_door", "cab"), plan_kw=PKF, T=0.6, reach_tol=(8, 8)),
            SP.Move("F_push", R_, goals=door_goals, hand_q=FLATD, allow=("cab_door", "cab", "cab_mount"), plan_kw=PKC,
                    T=knob("T_FPUSH", 3.0), sweep=door_sweep, ignore=ORDER,
                    step_opts=dict(until=f_shut) if knob("FGUARD", 1) else {}),   # guarded push, stop once shut
            SP.Move("F_out", R_, goals=door_out, hand_q=FLATD, allow=("cab_door", "cab"), plan_kw=PKF, T=0.8, reach_tol=(20, 15)),
        ], exit=f_exit, events=("E3", "E7"), choices={"dr": DR, "dz": DZ, "droll": DROLL}),
        SP.Stage("E_home", [SP.Move("E_back", R_, goals=lambda ctx: [Pose(np.array([knob("BK_X", 0.08), knob("BK_Y", -0.30), knob("BK_Z", 1.28)]), wrist(ctx).R),
                                                                    Pose(np.array([knob("BK_X2", 0.20), knob("BK_Y2", -0.45), knob("BK_Z2", 1.10)]), wrist(ctx).R)],
                                    plan_kw=PKC, T=knob("T_BACK", 4.0), reach_tol=(25, 30)),
                            SP.Home("E_home", R_, T=knob("T_HOME", 3.6), kw={"trunk": bool(knob("HOME_TRUNK", 1))}),
                            SP.Home("E_homeL", "L", T=knob("T_HOME", 3.6), lane="L", after=os.environ.get("S11HB_LAFTER", "R2_out")),
                            *([SP.Home("E_homeL2", "L", T=knob("T_HOMEL2", 3.0), lane="L", after="E_back")] if int(knob("LHOME2", 1)) else []),
                            SP.Raw(Step("E_rest", SP.Rest(knob("T_REST", 2.5)), lane=R_, after="E_home"))], events=("E8",)),
    ]
    # a failed stage must not end the chain (the P2 exit aborted the plan at 5 s in a dev run): every item skips on failure,
    # so each later stage (drawer push, door) still runs and scores
    if knob("SKIP_FAIL", 0):     # skip on: the unreachable S2 carry ran and lost the stance (9.93 < 12.35 with skip off)
        from hoigenbench.skills.executor import Skip
        for s_ in st:
            for it in s_.items:
                if hasattr(it, "step_opts"):
                    it.step_opts = dict(it.step_opts, on_fail=Skip())
    # default = the stages that pass the plan-time gate (K_rack / L_door / F_door are 50-240 mm out at the v7 stance)
    only = os.environ.get("S11HB_STAGES", "R1,R2,K_rack,W_door,F_door,E_home")
    if only:
        keep = set(only.split(","))
        st = [s for s in st if s.name in keep]
    return st


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
