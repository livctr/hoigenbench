"""utensils_in_drawer reference plan (2026-11-26). 2026-11-29: official 82.16 (all four laid, X7 full). Earlier: X7 needs all
four utensils). Earlier defaults: open, fork_b pinched (hold N_min 9 N per side, conforming pads 0.8 N), carried, laid in the
fork slot (entry knot 3 cm toward the person so the head never crosses over the carcass lip; release gate LAY_OZ /
LAY_FN), drawer pushed shut, both hands home via JointHome (left) / JointHome knots (right): E1 E2 E7 E8 E11 E12.
Blockers: the laying hand spans the 8 cm fork slot (thumb on the divider top x -0.101, middle
finger on the wall top x -0.179), so the release origin is ~32-35 mm over the floor vs C5's 30 mm; fork_a's pick fails
(pads 9.9 / 9.0 / 0 N, conform 34 deg, place knot 67 mm); spoons have no grasp (spoon_b pick knot 88 mm); one fork
cycle takes ~9 s.
(official 47.52): H_LAY 0.047 = the goal alone is pitched further head-down (the grasp frame
keeps H_PINCH), so the head touches with the origin 28-29 mm up (C5 passes, 1-2 mm of margin); wall_check, "straight",
"pcx" are opt-in dev tools.
UD_STAGE = open | c1..c4 (open + that many utensils + right home) | all (default; + push shut, homes).
Design (item 3 below is the earlier text, superseded where they differ): face pinch only (ut_grasp / turned), the draw
out of the cup with the utensil tilted (UtPP._draw_pose: the wrist stays level, a straight 12 cm lift is out of reach),
an entry knot over the well (_entry_pose), and a lay with the hand hanging into the well rolled RHO so the forearm
clears the drawer's side wall (lay_frames: head touches down with the origin <= 3 cm over its rest = rubric C5 / X).

Approach (seated, official start; poses from info constants + plan-time IK on ctx.kin; contact only, no simulator
state, hooks, welds, teleports or assist):
  1. L reach (JointPathReach): the hooked left hand, palm down, over the bar pull: distal pads PRE_DZ above the bar's
     axis and PRE_GAP behind its back (between the bar and the drawer front, 23 mm clear).
  2. DrawerHookOpen: the pads come down behind the bar (T_IN), then pull: the commanded slide position follows a
     minimum-jerk profile to Q_OPEN over T_OPEN, at most LEAD ahead of the measured one, pads PULL_D into the bar; then
     the hand unloads the bar (OUT_GAP), lifts out (OUT_DZ) and goes home.
  3. R, per utensil (order spoon_b, fork_b, fork_a, spoon_a): UtPP = _lib/pickplace PinchPickPlace with the
     trunk_hold: a thumb-index tip pinch on the standing handle whose hand-in-utensil frame is the LAYING hand's (one
     top-down hand pose into the well: pinch axis along x, thumb +x, approach leaned LEAN toward the person), the
     utensil laid head first pitched TILT head-down (the pinch stays ~5 cm over the tray floor: with the tray in the
     IK the hand cannot go deeper), released when the tray carries it.
  4. L pushes the drawer shut with the same hook (finger backs on the front panel), homes. NOT yet run in sim.

Chosen constants (why):
  * Q_OPEN 0.25 m: the exposed tray is then 24 cm long (a 19.8 cm utensil goes in from above, nothing has to pass under
    the carcass top); the left overhand hook solves arm-only to 0.25 m (4 mm) and is 19 mm short at 0.28 m.
  * HOOK: MCP 1.0 rad, curl 0.7 (distal phalanges vertical with the palm 22 deg above level): of the three shapes tried
    the only one that solves 0-4 mm from shut to 0.25 m. Thumb along the index.
  * XO -0.03 m: the hook's centre left of the bar's centre (toward the left shoulder; +0.03 is 28-48 mm short).
  * T_OPEN 2.0 s: 0.125 m/s mean (Jain et al. 2010: 0.14 +- 0.07 m/s).
Env knobs (UD_*) are for dev runs only."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.motion import _exp  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, hand_forces, write  # noqa: E402
PP_support = PP.support_force_ext

ENV = os.environ.get
TUNE = json.loads(ENV("UD_TUNE", "{}"))
STAGE = ENV("UD_STAGE", "all")


def T_(k, v):
    return type(v)(TUNE.get(k, v))


# per-utensil defaults (dev: the FLAT hold for spoon_b, thumb on top, index + middle under,
# laid head-first in the spoon compartment). A UD_TUNE entry for the same key and utensil wins;
# Official 55.01 with these; UD_TUNE {"udef": 0} switches the layer off. Keys are the per-utensil
# {name: v} keys read below; the layer also sets via2 (2nd+ utensil reach vias) and the right home (_lib JointHome).
UDEF = {"spoon_b": {"ut": ["spoon", 125, 0.003, 0], "flat": [40, 0], "hl": 0.048, "lh": 0.21, "ez": 0.2,
                    "kwu": {"T_carry": 3.5}, "lt": 3, "lsu": 4.0, "loz": 0.022, "lfn": 12.0,
                    "th": {"place": {"Spine1_flex": 0.52, "Spine1_lat": -0.05, "Spine1_rot": 0.05, "Spine2_flex": 0.1,
                                     "Spine2_lat": -0.05, "Spine2_rot": 0.195, "Chest_flex": 0.03, "Chest_lat": -0.05,
                                     "Chest_rot": 0.377}}},
        # (official 63.47; then spoon_a heading 125 (in-hand roll 22 vs 46 deg) + T_carry 4.0, dev 70.95): fork_a THIRD (lifted 0.21 so its head clears spoon_a's standing handle;
        # its own wrist vias from the tray, the shared via2 put the upper arm on the chest at 150 N; a firmer measured-force
        # hold: deep 30 mm, effort 1), then spoon_a with fork_a gone (heading 90, flat hold as spoon_b, laid on spoon_b)
        "fork_a": {"ldx": 0.0165, "hl": 0.043, "lh": 0.21, "ez": 0.2, "mk": [0.5, 0.5, 0.12],
                   "viau": [[0.02, 0.0, 1.08], [0.2, 0.02, 1.04]],
                   "kwu": {"T_carry": 3.8, "grip_load": 24.0, "hold": {"pads": 0.8, "N_min": 12.0, "deep": 0.03, "effort": 1.0}}},
        # spoon_a laid 18 mm toward the compartment centre ("ldx" -0.018): at 0 its bowl brushed the spoon / teaspoon
        # divider face 47 mm up (at 45.62 s), the first tray touch, so C5 measured the release there (3.1 cm > 3.0)
        "spoon_a": {"ldx": -0.018, "ut": ["spoon", 125.0, 0.003, 0], "flat": [40, 0], "hl": 0.048, "lh": 0.21, "ez": 0.2, "dt": 15.0,
                    "mk": [0.5, 0.5, 0.12], "viau": [[0.02, 0.0, 1.08], [0.18, 0.02, 1.04]],
                    "kwu": {"T_carry": 4.0, "timeout_s": 18.0, "grip_load": 24.0,
                            "hold": {"pads": 0.8, "N_min": 12.0, "deep": 0.03, "effort": 1.0}},
                    "lt": 3, "lsu": 4.0, "loz": 0.022, "lfn": 12.0,
                    "th": {"place": {"Spine1_flex": 0.52, "Spine1_lat": -0.05, "Spine1_rot": 0.05, "Spine2_flex": 0.1,
                                     "Spine2_lat": -0.05, "Spine2_rot": 0.195, "Chest_flex": 0.03, "Chest_lat": -0.05,
                                     "Chest_rot": 0.377}, "T_up": 2.2}}}   # T_up 2.2 s (default 1.08 s here: trunk 80 deg/s on the way upright)
if TUNE.get("udef", 1):
    for _n, _kv in UDEF.items():
        for _k, _v in _kv.items():
            TUNE.setdefault(_k, {}).setdefault(_n, _v)
    TUNE.setdefault("via2", [[-0.05, 0.02, 1.04], [0.24, -0.08, 1.0]])   # used for the 2nd+ utensil only
    TUNE.setdefault("rhome", "jh")
    TUNE.setdefault("rh_ret", "up")    # "up" (the forearm retreat after spoon_a ran the thumb into the drawer wall, 104 N)


DRAWER = "drawer"
Q_OPEN = T_("q_open", 0.25)
HOOK_MCP, HOOK_CURL = T_("mcp", 1.0), T_("curl", 0.7)
HOOK_L = {f"L_{f}_{j}": v for f in ("index", "middle", "ring", "little")
          for j, v in (("mcp_flex", HOOK_MCP), ("curl", HOOK_CURL))}
HOOK_L.update({f"L_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 1.3), ("curl", 1.4))})
# a TWO-finger hook: ring / little curled out of the way (the shorter ring finger's tip landed on top of the bar and
# held the hand 2 cm high; the index / middle pads never got behind the bar)
HOOK_L.update({"L_index_mcp_abd": 0.0, "L_thumb_cmc_flex": 0.0, "L_thumb_cmc_abd": -0.3, "L_thumb_cmc_opp": 0.0,
               "L_thumb_mcp_flex": 0.1, "L_thumb_ip_flex": 0.1})
HOOK_FINGERS = ("Index", "Middle")
XO = T_("xo", -0.03)                 # m along the bar from its centre (world x)
PRE_DZ = T_("pre_dz", 0.035)         # m: pads above the bar's axis at the end of the reach (tips clear of the bar)
PRE_GAP = T_("pre_gap", 0.004)       # m: pads behind the bar's back while coming down (finger ~14 mm in a 23 mm gap)
HOOK_DZ = T_("hook_dz", -0.004)      # m: pad centre under the bar's axis while pulling
PULL_D = T_("pull_d", 0.006)         # m: pads commanded this far into the bar while pulling
LEAD = T_("lead", 0.03)              # m: the commanded slide position runs at most this far ahead of the measured one
T_REACH, T_IN, T_OPEN, T_OUT = T_("t_reach", 1.6), T_("t_in", 0.5), T_("t_open", 2.0), T_("t_out", 0.7)
OUT_GAP, OUT_DZ = T_("out_gap", 0.006), T_("out_dz", 0.05)
HOME_VIAS_L = ((0.0, -0.10, 0.02), (-0.03, -0.12, 0.0), (0.0, -0.14, -0.04))   # m: back toward the person first
HOME_PRE_L = (0.0, 0.0, 0.05)
PUSH_GAP = T_("push_gap", 0.016)     # m: pads behind the bar's back while pushing (finger backs 6 mm into the front panel)
T_SHUT = T_("t_shut", 1.8)           # s: 0.14 m/s mean (Jain et al. 2010), peak 0.26 m/s (C4 full <= 0.65)
# ---- utensils ----
LEAN = T_("lean", 15.0)              # deg: the laying hand's approach leaned from straight down, wrist toward the person
PXU = T_("px", -0.069)               # m: pinch point on the handle (utensil frame x): 4.4 cm from its end, 4 cm over the rim
LAY_Y0 = T_("lay_y0", 0.036)          # m: the laid handle's end from the slot's near end (head end 4 cm from the far end)
# name: (slot, the picking hand's pinch-axis heading deg from world x about z, pinch width m, spare). Headings: the
# arm's easy reach has the pinch axis at ~45 deg (forks: their faces are across it = a face pinch at once; plan IK 0 mm
# with the trunk upright); a spoon's faces are 90 deg to that (an edge pinch: it toggled and fell), so the hand
# comes from 80 deg and the closing pads turn the spoon ~55 deg flat between them.
UT = {"spoon_b": ("spoon", 80.0, 0.003, 0.0), "fork_b": ("fork", 45.0, 0.003, 0.0),
      "fork_a": ("fork", 45.0, 0.003, 0.0), "spoon_a": ("spoon", 80.0, 0.003, 0.0)}
UT.update({k: tuple(v) for k, v in TUNE.get("ut", {}).items()})
RHO = T_("rho", -15.0)               # deg: the laying hand's roll about the slot's axis (wrist over the pinch)
H_PINCH = T_("h_pinch", 0.030)       # m: the pinch over the tray floor when the head touches down
H_LAY = T_("h_lay", 0.047)            # m (0 = H_PINCH): the same for the GOAL only (the grasp keeps H_PINCH's frame): the
#                                      utensil is laid pitched further head-down, the hand turned with it about the pinch axis
LAY_DX = T_("lay_dx", 0.0)           # m
ORDER = ENV("UD_ORDER", "fork_b,spoon_b,fork_a,spoon_a").split(",")   # fork_b; + spoon_b (flat hold, UDEF layer)
PPK = dict(tip=bool(TUNE.get("tip", 0)), flip=False, grip_load=T_("gl", 16.0), pre=T_("pre", 0.06), open_margin=T_("om", 0.05),
           apex=T_("apex", 0.13), hover=T_("hover", 0.03), T_reach=T_("tr", 1.4), T_carry=T_("tc", 3.0),
           mid_frac=T_("mid", 0.1), retreat=T_("ret", 0.07), sync=True, servo=False, v_down=T_("v_down", 0.06),
           seek=None if TUNE.get("seek") == 0 else {"trunk": True, "tol": 0.004, "stop": 0.03, **TUNE.get("seek", {})},
           hold={"pads": T_("pads", 0.8), "N_min": T_("n_min", 9.0)},
           keep_out_kw={"containers": "exact", "mounted": "geom", "cross_body": True, "trunk": {"chair": True},
                        "exclude": ("tray",)})
# the carry's spline segments (start, length; shares of T_carry): draw to its inner knot, to its apex, to the entry
# knot over the well, to the hover
CARRY_SEG = TUNE.get("seg", [(0.0, 0.18), (0.12, 0.18), (0.26, 0.46), (0.62, 0.38)])
ENTRY_PITCH = T_("epitch", 20.0)     # deg: the utensil at the entry knot is turned this far head-up from its lay attitude
ENTRY_DZ = T_("edz", 0.15)           # m: the pinch at the entry knot above its lay height (handle end 1.5 cm over the wall)
ENTRY_DY = T_("edy", -0.03)            # m
LIFT_H = T_("lift_h", 0.155)         # m: the head's rise in the draw (cup 11.2 cm deep inside + 1.3 cm)
DRAW_TILT = T_("dtilt", 32.0)        # deg: the utensil's tilt at the top of the draw (wrist then ~level with the grasp)
DRAW_MID = T_("dmid", 0.35)          # share of the tilt at half of the lift (rim / divider room: <= ~12 deg there)
DRAW_IN = T_("din", 0.008)           # m: the head's shift away from the hand in the draw (spoon bowl: 8 mm to the cross)
LAY_OZ = T_("lay_oz", 0.03)           # m: release gate: the origin this far over the tray floor (0 = first touch)
LAY_SERVO = T_("lay_servo", 0)       # 1: at the hover, re-aim the hover / down knots on the MEASURED utensil pose
LAY_CAP = T_("lay_cap", 20.0)        # deg: at most this much of the measured in-hand turn is corrected
LAY_FN = T_("lay_fn", 6.0)           # N: ... or a hand link pressing the tray / drawer this hard
STRAIGHT = TUNE.get("straight")       # (opt-in): [mcp_hi, curl_hi, mcp_x0, curl_x0] = a pad pinch with straighter fingers
#                                      (MCP flexed, little curl): ~12 mm more reach below the wrist and a hand ~62 mm wide
#                                      (default ~98 mm) in the 30 mm above the pads, so it fits between the slot's dividers
PCX = TUNE.get("pcx")                # m (opt-in): the PINCH centre's x from the slot's centre line at the lay (None: the origin's)
X_, Y_, Z_ = np.eye(3)


def straight_shape(ctx, side="R"):
    """Install the straighter-finger PinchShape as the side's pinch shape (blackboard key PinchShape.of reads)."""
    key = f"pp_pinchshape_{side}"
    if STRAIGHT and not ctx.blackboard.get("ud_straight"):
        X0, HI = PP._X0.copy(), PP._HI.copy()
        PP._HI[5], PP._HI[6], PP._X0[5], PP._X0[6] = STRAIGHT
        try:
            ctx.blackboard[key] = PP.PinchShape(ctx, side)
        finally:
            PP._X0[:], PP._HI[:] = X0, HI
        ctx.blackboard["ud_straight"] = True


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def drawer_q(ctx):
    return float(ctx.obs["extra"].get(f"{DRAWER}_q", 0.0))


class Bar:
    """The bar pull from the constants: centre when shut, along-bar axis, outward normal, slide axis, radius."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][DRAWER]
        h, P0 = c["handle"], c["handle_pose0"]
        R0 = quat_R(P0["quat"])
        self.c0 = np.asarray(P0["pos"], float) + R0 @ np.asarray(h["centre_local"], float)
        self.al = unit(R0 @ np.asarray(h["axis_local"], float))           # along the bar (world +x here)
        self.n = unit(R0 @ np.asarray(h["out_local"], float))            # out of the front, toward the person
        self.axis = unit(c["joint"]["axis_world"])                       # the slide's opening direction
        self.r = float(h["radius"])

    def at(self, q):
        return self.c0 + q * self.axis


def hook_frame(ctx, hand_q, side="L", fingers=HOOK_FINGERS):
    """Wrist-local distal-pad point, pad normal and finger-stack axis (index -> little) of the hand in hand_q."""
    k, pre = ctx.kin, ("RightHand" if side == "R" else "LeftHand")
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    ix, pk = k.body_pose(f"{pre}Index1").p, k.body_pose(f"{pre}Pinky1").p
    f = unit(k.body_pose(f"{pre}Middle1").p - W.p)
    a = unit(pk - ix)
    a = unit(a - f * (a @ f))
    seg = [(k.body_pose(f"{pre}{g}4").p, np.asarray(k.site(f"{pre}{g}End"), float)) for g in fingers]
    d = unit(np.mean([unit(b - a_) for a_, b in seg], 0))
    d = unit(d - a * (a @ d))
    pn = unit(np.cross(d, a)) * (1.0 if side == "R" else -1.0)
    p = np.mean([0.5 * (a_ + b) for a_, b in seg], 0) + 0.0065 * pn
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (p - W.p), W.R.T @ pn, W.R.T @ a


def frame_pose(loc, c, pairs) -> Pose:
    (l1, w1), (l2, w2) = pairs
    A = np.stack([l1, l2, np.cross(l1, l2)], 1)
    B = np.stack([w1, w2, np.cross(w1, w2)], 1)
    U, _, Vt = np.linalg.svd(B @ np.linalg.inv(A))
    R = U @ Vt
    return Pose(np.asarray(c, float) - R @ loc, R)


def hook_pose(ctx, q, dz=0.0, gap=0.0):
    """Wrist pose of the left overhand hook with the slide at q: distal pads `gap` m behind the bar's back (negative =
    pressed in), `dz` m above the bar's axis; pads facing the person, index -> little along the bar toward -x."""
    bar, (loc, pn_l, a_l) = ctx.blackboard["ud_bar"], ctx.blackboard["ud_hookf"]
    c = bar.at(q) + XO * bar.al + dz * np.array([0.0, 0.0, 1.0]) - (bar.r + gap) * bar.n
    return frame_pose(loc, c, [(pn_l, bar.n), (a_l, -bar.al)])


def ik_target(goal_fn, hand_q, side="L", parts=(DRAWER,)):
    """JointPathReach target: plan-time IK (restarts, exact keep-outs, the grasped parts excluded) of goal_fn(ctx)."""
    def f(ctx):
        k = ctx.kin
        G = goal_fn(ctx)
        ko = k.default_keep_outs(ctx.scene, side, grasp=parts, cross_body=True, mounted="geom", containers="exact")
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        sol = k.solve(side, G, keep_out=ko, hand_q=hand_q, iters=200, restarts=True, err="final")
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ik_target", side=side, pos_mm=round(1e3 * sol.pos_err_true_m, 1),
                 rot_deg=round(math.degrees(sol.rot_err_true_rad), 1), pen_mm=round(1e3 * sol.penetration_m, 1))
        return {n: v for n, v in sol.targets.items() if n.startswith(side + "_")}, G, hand_q
    return f


def home_target_of(side):
    def f(ctx):
        init = ctx.info["init_targets"]
        names = [n for n in ctx.info["actuator_names"] if n.startswith(side + "_")
                 and not any(j in n for j in ("hip", "knee", "ankle", "toe"))]
        q = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(q)
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        P = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
        k.sync(ctx.obs["mj_qpos"])
        hand = {n: v for n, v in q.items() if any(g in n for g in ("thumb", "index", "middle", "ring", "little"))}
        return {n: v for n, v in q.items() if n not in hand}, P, hand
    return f


def hand_force(ctx, parts, pre):
    """Net force of one hand ON the parts (world, N)."""
    f = np.zeros(3)
    for c in ctx.obs["contacts"]:
        if c["a"].startswith(pre) and c["b"] in parts:
            f += c["force"] * np.asarray(c["normal"], float)
        elif c["b"].startswith(pre) and c["a"] in parts:
            f -= c["force"] * np.asarray(c["normal"], float)
    return f


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class DrawerHookOpen(Skill):
    """Bring the hooked fingers down behind the bar, pull the drawer out riding the measured slide, unload, lift out."""
    name = "drawer_hook_open"

    def __init__(self, side="L", timeout_s=8.0, q_goal=None, T=None, name=None):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s
        self.qg, self.T = (Q_OPEN if q_goal is None else float(q_goal)), (T_OPEN if T is None else float(T))
        self.name = name or self.name
        self.t_expected_end = None

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        self._ctx = ctx
        self.q0 = drawer_q(ctx)
        self.qc = self.q0
        self.push = self.qg < self.q0           # push shut: the finger backs press the front panel
        self.dz, self.gap, self.peak = PRE_DZ, PRE_GAP, 0.0
        W = drv.commanded_wrist(ctx)
        self.e0 = np.asarray(W[0], float) - np.asarray(hook_pose(ctx, self.q0, self.dz, self.gap).p, float)
        self.t0, self.t1, self.t2 = ctx.t, None, None
        self.phase = "in"
        drv.track = _FnTrack(self.wrist_goal)
        self.t_expected_end = ctx.t + T_IN + self.T + T_OUT + 0.5
        ctx.mark(skill=self.name, event="start", e0_mm=np.round(self.e0 * 1e3, 1).tolist(), q0=round(self.q0, 3))

    def wrist_goal(self, t):
        G = hook_pose(self._ctx, self.qc, self.dz, self.gap)
        fade = 1.0 - M.minjerk((t - self.t0) / T_IN)
        return np.asarray(G.p, float) + fade * self.e0, np.asarray(G.R, float)

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, HOOK_L)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        q, t = drawer_q(ctx), ctx.t
        bar = ctx.blackboard["ud_bar"]
        F = hand_force(ctx, (DRAWER, f"{DRAWER}_drawer"), "LeftHand" if self.side == "L" else "RightHand")
        Fp = float(F @ bar.axis)
        self.peak = max(self.peak, Fp)
        if self.phase == "in":
            u = M.minjerk((t - self.t0) / T_IN)
            self.dz = PRE_DZ + (HOOK_DZ - PRE_DZ) * u
            if u >= 1.0:
                self.phase, self.t1 = "pull", t
                ctx.mark(skill=self.name, event="hooked", F=np.round(F, 1).tolist(), q=round(q, 3))
        elif self.phase == "pull":
            s = t - self.t1
            self.gap = PRE_GAP + ((PUSH_GAP if self.push else -PULL_D) - PRE_GAP) * M.minjerk(s / 0.3)
            prof = self.q0 + (self.qg - self.q0) * M.minjerk(s / self.T)
            self.qc = max(prof, q - LEAD) if self.push else min(prof, q + LEAD)
            if s >= self.T and (abs(q - self.qg) <= (0.004 if self.push else 0.01) or s > self.T + 0.8):
                self.phase, self.t2, self.gap2 = "out", t, self.gap
                self.qc = max(q, 0.0) if self.push else max(q, self.qc - PULL_D)
                ctx.mark(skill=self.name, event="opened", q=round(q, 3), peak=round(self.peak, 1), s=round(s, 2))
        elif self.phase == "out":
            u = (t - self.t2) / T_OUT
            self.gap = self.gap2 + ((PRE_GAP if self.push else OUT_GAP) - self.gap2) * M.minjerk(u / 0.35)
            self.dz = HOOK_DZ + (OUT_DZ - HOOK_DZ) * M.minjerk((u - 0.2) / 0.8)
            if u >= 1.0:
                ctx.mark(skill=self.name, event="done", q=round(q, 3))
                drv.update(ctx)
                return Status.DONE
        if int(round(t / ctx.dt)) % 15 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(q, 3), qc=round(self.qc, 3),
                     F=np.round(F, 1).tolist(), ik_mm=round(1e3 * drv.ik.pos_err_m, 1) if drv.ik is not None else None)
        drv.update(ctx)
        return Status.RUNNING


def lay_frames(name, ctx=None, h=None):
    """The lay: the hand hangs into the well, rolled RHO about the slot's axis (the wrist over the pinch, so the
    forearm clears the drawer's side wall, top z 0.92: with the wrist 7 cm to the right the forearm lay on the wall and
    the pinch stopped 6.8 cm over the floor) and leaned LEAN toward the person; the utensil is pinched on its
    FACES (pinch axis = face normal; the edge pinch across the 13 mm width toggled flat and let go), so it
    lies rolled on its long edge, head first, pitched head-down until its head is on the floor with the pinch H_PINCH
    up. Returns (R_lay utensil attitude, u_w pinch axis, a_w approach, origin height over the floor, tilt deg)."""
    h = H_PINCH if h is None else h
    s = 1.0 if ctx is None else face_sign(ctx, name)
    rho, lean = math.radians(float(TUNE.get("rh", {}).get(name, RHO))), math.radians(float(TUNE.get("ln", {}).get(name, LEAN)))   # "rh" / "ln": per-utensil RHO / LEAN
    parts = None if ctx is None else ctx.info["constants"]["objects"][name]["catalog_parts"]

    def frames(tau):
        h = np.array([0.0, math.cos(tau), -math.sin(tau)])
        u0 = _exp(rho * Y_) @ (-X_)
        a0 = _exp(rho * Y_) @ _exp(lean * X_) @ (-Z_)
        fl = TUNE.get("flat", {}).get(name)
        if fl:   # (opt-in) [r deg, phi deg]: the FLAT hold: thumb on the handle's top face, index + middle under it, the
            # fingers reaching under from the left (wrist above, left of the handle; = RHO -90 at r 0); r = the pinch axis from the vertical
            # (0 = utensil flat), phi = the hand's heading about the pinch axis (0 = fingers square across the handle)
            r_, ph_ = math.radians(float(fl[0])), math.radians(float(fl[1]))
            u0 = np.array([-math.sin(r_), 0.0, -math.cos(r_)])
            a0 = _exp(ph_ * u0) @ np.array([math.cos(r_), 0.0, -math.sin(r_)])
        n = unit(u0 - (u0 @ h) * h)
        a = unit(a0 - (a0 @ n) * n)
        zu = s * n
        R = np.stack([h, np.cross(zu, h), zu], 1)
        low = 0.0
        if parts:
            low = min(float((R @ (np.asarray(q["pos"], float) + _qR(q.get("quat")) @ (np.array(sg) * np.asarray(q["size"], float))))[2])
                      for q in parts for sg in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1), (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)))
        return R, n, a, -low
    lo, hi = 0.0, math.radians(30.0)
    for _ in range(24 if parts else 0):                  # the tilt that puts the pinch H_PINCH over the floor
        tau = 0.5 * (lo + hi)
        R, n, a, z0 = frames(tau)
        if z0 + float((R @ pinch_local(name))[2]) > h - 0.003:
            hi = tau
        else:
            lo = tau
    tau = 0.5 * (lo + hi) if parts else math.radians(6.0)
    R, n, a, z0 = frames(tau)
    return R, n, a, z0, math.degrees(tau)


def _qR(q):
    return np.eye(3) if q is None else quat_R(np.asarray(q, float))


def pinch_local(name=None):
    """Pinch centre in the utensil frame: PXU along the handle, on its mid-plane (catalog: handle pitched 5.4 deg).
    Opt-in: "pxu" {name: m} = a per-utensil PXU."""
    px = float(TUNE.get("pxu", {}).get(name, PXU)) if name else PXU
    return np.array([px, 0.0, 0.0065 + (-px - 0.0465) * 0.094])


def turned(ctx, name):
    """The utensil as the closing pinch will hold it: turned about its handle (through the pinch centre) until its
    faces are across the pinch axis. The hand comes straight from the person (pinch axis = world x turned PICK_YAW about
    z, thumb left); each handle stands with its faces 45 deg to that, and the two pads turn it flat between them (a
    person does not align the hand to a spoon either). Returns (R0 turned, p0 turned, pinch centre, sign, R0, p0)."""
    key = f"ud_turned_{name}"
    if key not in ctx.blackboard:
        o = ctx.scene.obj(name)
        R0, p0 = np.asarray(o.R, float).copy(), np.asarray(o.pos, float).copy()
        ux = _exp(math.radians(UT[name][1]) * Z_) @ X_
        x = R0[:, 0]
        sgn = 1.0 if float(R0[:, 2] @ ux) >= 0.0 else -1.0
        z = unit(sgn * ux - (sgn * ux @ x) * x)
        R1 = np.stack([x, np.cross(z, x), z], 1)
        c = p0 + R0 @ pinch_local(name)
        ctx.blackboard[key] = (R1, c + R1 @ R0.T @ (p0 - c), c, sgn, R0, p0)
    return ctx.blackboard[key]


def face_sign(ctx, name):
    return turned(ctx, name)[3]


def ut_grasp(name):
    """Tip pinch on the standing handle; the hand-in-utensil frame is the laying hand's (lay_frames) for the utensil as
    turned() between the pads."""
    def g(ctx):
        R1, _, c, _, _, _ = turned(ctx, name)
        Rl, u_w, a_w, _, _ = lay_frames(name, ctx)
        u, a = R1 @ Rl.T @ u_w, R1 @ Rl.T @ a_w
        cu, ca = TUNE.get("cu", {}).get(name, 0.0), TUNE.get("ca", {}).get(name, 0.0)   # (opt-in): the hand's pinch centre
        c = c + float(cu) * u + float(ca) * a            # shifted along the pinch axis (thumb -> fingers) / the approach, m
        return {"c": c, "u": u, "a": a, "w": UT[name][2], "fingers": int(TUNE.get("nf", 2))}
    return g


def ut_goal(name):
    slot = UT[name][0]

    def g(ctx):
        c = ctx.info["constants"]["objects"]["tray"]
        pt = np.asarray(ctx.scene.obj("tray").pos, float)
        sl = c["slots"][slot]
        R1, p1, _, _, R0, p0 = turned(ctx, name)
        Rg = lay_frames(name, ctx)[0]
        Rl, _, _, z0, tau = lay_frames(name, ctx, float(TUNE.get("hl", {}).get(name, H_LAY)) or None)   # "hl": per-utensil H_LAY
        p = np.array([pt[0] + 0.5 * (sl["x_lo"] + sl["x_hi"]) + float(TUNE.get("ldx", {}).get(name, LAY_DX)), pt[1] + sl["y_lo"] + LAY_Y0 + 0.099,
                      pt[2] + float(c["floor"]) + z0 + 0.003])
        if PCX is not None:
            p[0] += pt[0] + 0.5 * (sl["x_lo"] + sl["x_hi"]) + float(PCX) - float((p + Rl @ pinch_local(name))[0])
        lt = float(TUNE.get("lt", {}).get(name, 0.0))    # (opt-in) deg: the goal attitude turned head-UP about the pinch
        if lt:                                           # point by the in-hand head-down turn MEASURED in the carry (the
            cp = p + Rl @ pinch_local(name)                  # flat hold: 8-14 deg), so the utensil touches down at the planned tilt
            Rt = _exp(math.radians(lt) * X_)
            p, Rl = cp + Rt @ (p - cp), Rt @ Rl
        ctx.mark(skill="ud_goal", obj=name, p=np.round(p, 4).tolist(), tray=np.round(pt, 4).tolist(), tilt_deg=round(tau, 1),
                 origin_mm=round(z0 * 1e3, 1), pinch_mm=round((z0 + float((Rl @ pinch_local(name))[2])) * 1e3, 1))
        # PinchPickPlace moves the utensil rigidly from its pose NOW: the goal is given for the un-turned utensil
        dR = Rl @ R1.T
        ctx.blackboard[f"ud_dlay_{name}"] = Rl @ Rg.T
        return Pose(p + dR @ (p0 - p1), dR @ R0)
    return PP.frozen(f"ud_goal_{name}", g)


if TUNE.get("dry"):                   # dev: an empty-hand descent test (the lay's guarded descent never sees a support)
    PP.support_force_ext = lambda ctx, obj: 0.0


def wall_check(ctx, obj, q, side="R"):
    """Plan-time clearance of every hand / forearm geom of the lay's down knot against the tray and the drawer
    (mj_geomDistance on the kinematic model; the held utensil is not modelled). Marks the links nearer than 6 mm."""
    k = ctx.kin
    m, d, mj = k.m, k.d, k.mj
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    k.set_commanded(q)
    mj.mj_kinematics(m, d)
    pre = "RightHand" if side == "R" else "LeftHand"
    fa = "RightForeArm" if side == "R" else "LeftForeArm"
    bn = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    hg = [g for g in range(m.ngeom) if bn[m.geom_bodyid[g]].startswith((pre, fa)) and m.geom_contype[g] | m.geom_conaffinity[g]]
    sg = [g for g in range(m.ngeom) if bn[m.geom_bodyid[g]].startswith(("tray", DRAWER)) and m.geom_contype[g] | m.geom_conaffinity[g]]
    rows = {}
    ft = np.zeros(6)
    for g in hg:
        for g2 in sg:
            dist = mj.mj_geomDistance(m, d, g, g2, 0.03, ft)
            if dist < 0.006:
                key = bn[m.geom_bodyid[g]].replace(pre, "")
                if key not in rows or dist < rows[key][0]:
                    rows[key] = (round(1e3 * dist, 1), bn[m.geom_bodyid[g2]], np.round(ft[3:6], 3).tolist())
    k.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="ud_walls", obj=obj, n=len(hg), ns=len(sg), near=rows)
    return rows


class UtPP(PP.PinchPickPlace):
    """PinchPickPlace with the trunk_hold (one trunk posture at the pick knots, one at the lay knots); the carry's
    apex knot keeps the grasp attitude (a straight lift out of the cup, the turn while crossing to the drawer); the
    plan-time IK runs with restarts and no centring weight (the lay and the far picks are at the edge of the reach:
    with w_center 3e-3 the knots were 10-55 mm off, without 0-9 mm)."""

    def _u(self, key, default):
        """Opt-in: per-utensil carry knobs, UD_TUNE {"lh" LIFT_H, "dt" DRAW_TILT, "ez" ENTRY_DZ, "ep" ENTRY_PITCH: {name: v}}."""
        return float(TUNE.get(key, {}).get(self.obj, default))

    def _draw_pose(self, ctx, Wg, f_lift, f_tilt):
        """The wrist when the pinched utensil is drawn out of the cup: its head f_lift * LIFT_H up and f_lift * DRAW_IN
        toward the far side from the hand, the utensil tilted f_tilt * DRAW_TILT about the horizontal axis across the
        hand (handle top toward the wrist, the head away): the wrist stays low while the head clears the rim."""
        o = ctx.scene.obj(self.obj)
        R0, p0 = np.asarray(o.R, float), np.asarray(o.pos, float)
        head = p0 + R0 @ np.array([0.099, 0.0, 0.0])
        d = np.asarray(self.grasp(ctx)["c"], float) - np.asarray(Wg.p, float)
        d[2] = 0.0
        d = unit(d)
        Rt = _exp(math.radians(f_tilt * self._u("dt", DRAW_TILT)) * np.cross(d, Z_))
        ht = head + f_lift * (self._u("lh", LIFT_H) * Z_ + DRAW_IN * d)
        return Pose(ht + Rt @ (np.asarray(Wg.p, float) - head), Rt @ np.asarray(Wg.R, float))

    def _hold_plan(self, ctx, poses, hand_qs):
        Wg = poses[1]
        poses[2] = self._draw_pose(ctx, Wg, 1.0, 1.0)
        if TUNE.get("apex_trunk", 0) and not self._th.get("pick"):
            # opt: the PICK trunk solved at the APEX knot (not needed with the tilted draw; kept for dev runs)
            kin = ctx.kin
            _, tr, idle = self._hold_names(ctx)
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            sol, q = self._ik(ctx, poses[2], hand_qs[2], True)
            kin.sync(ctx.obs["mj_qpos"])
            self._th["pick"] = {n: float(q[n]) for n in tr + idle if n in q}
            ctx.mark(skill="ud_apex", obj=self.obj, ok=int(sol.ok), err_mm=round(float(sol.pos_err_m) * 1e3, 1))
        out, bad, err, hold = super()._hold_plan(ctx, poses, hand_qs)
        # the draw's inner knot (half of the lift, DRAW_MID of the tilt: under the rim the head has little room),
        # arm-only about the pick trunk
        names = self._hold_names(ctx)[0]
        Pa = self._draw_pose(ctx, Wg, 0.5, DRAW_MID)
        sol, qa = self._arm_solve(ctx, Pa, hand_qs[2], names, base=dict(out[1]))
        # the entry knot over the well: the lay pose turned head-up about the pinch axis and raised (the utensil
        # crosses the drawer's side wall, top z 0.92, above it; the wrist stays low), arm-only about the lay trunk
        Pe = self._entry_pose(ctx, poses[4])
        sole, qe = self._arm_solve(ctx, Pe, hand_qs[2], names, base=dict(out[4]))
        self._kn = {"a": qa, "e": qe}
        mk = TUNE.get("mk", {}).get(self.obj)                # (opt-in): a mid carry knot between apex and entry
        if mk:                                               # [f_pos, f_rot, dz]: the wrist f_pos of the way apex ->
            from scipy.spatial.transform import Rotation as _Rot, Slerp as _Slerp   # entry, raised dz, its attitude
            Pa2 = poses[2]                                   # f_rot of the way (the held utensil turned toward level
            rr = _Slerp([0.0, 1.0], _Rot.from_matrix(np.stack([np.asarray(Pa2.R, float), np.asarray(Pe.R, float)])))   # before it
            Pm = Pose((1 - mk[0]) * np.asarray(Pa2.p, float) + mk[0] * np.asarray(Pe.p, float) + float(mk[2]) * Z_,   # crosses
                      rr([float(mk[1])]).as_matrix()[0])                                                            # the wall)
            bm = {n: (1 - mk[0]) * float(dict(out[2])[n]) + mk[0] * float(dict(out[4])[n]) for n in dict(out[2])}
            solm, qm = self._arm_solve(ctx, Pm, hand_qs[2], names, base=bm)
            self._kn["m"] = qm
            ctx.mark(skill="ud_mid", obj=self.obj, mk=list(mk), err_mm=round(float(solm.pos_err_m) * 1e3, 1),
                     wrist=np.round(Pm.p, 3).tolist())
        mjb = TUNE.get("mj", {}).get(self.obj)               # (opt-in): the mid knot as the joint blend f of the
        if mjb:                                              # way apex -> entry, its wrist raised dz (arm-only IK
            kin = ctx.kin                                    # seeded at the blend: same branch, the utensil turning
            q2, qe2 = dict(out[2]), dict(qe)                 # as the blend turns it)
            qb = {n: (1 - mjb[0]) * float(q2[n]) + mjb[0] * float(qe2[n]) for n in names}
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded({**qb, **hand_qs[2]})
            kin.mj.mj_kinematics(kin.m, kin.d)
            Wb = kin.wrist(self.side)
            Rb = np.asarray(Wb.R, float)
            if len(mjb) > 3:                                 # [f, dz, dx, f_rot]: the attitude of the blend at f_rot
                kin.set_commanded({n: (1 - mjb[3]) * float(q2[n]) + mjb[3] * float(qe2[n]) for n in names})
                kin.mj.mj_kinematics(kin.m, kin.d)
                Rb = np.asarray(kin.wrist(self.side).R, float)
            kin.sync(ctx.obs["mj_qpos"])
            pm = np.asarray(Wb.p, float)
            if len(mjb) > 4 and mjb[4]:                      # [.., beta]: the held utensil's head turned up beta deg
                R1 = turned(ctx, self.obj)[0]                # (about the wrist; axis = utensil axis x vertical)
                xs = Rb @ (np.asarray(Wg.R, float).T @ R1[:, 0])
                Rk = _exp(math.radians(float(mjb[4])) * unit(np.cross(xs, Z_)))
                Rb = Rk @ Rb
            Pm = Pose(pm + float(mjb[1]) * Z_ + float(mjb[2] if len(mjb) > 2 else 0.0) * X_, Rb)
            solm, qm = self._arm_solve(ctx, Pm, hand_qs[2], names, base=qb, restart=bool(TUNE.get("mrs", 0)))
            self._kn["m"] = qm
            ctx.mark(skill="ud_mid", obj=self.obj, mj=list(mjb), err_mm=round(float(solm.pos_err_m) * 1e3, 1),
                     wrist=np.round(Pm.p, 3).tolist())
        mq = TUNE.get("mq", {}).get(self.obj)                # (opt-in): the mid knot in joint space: the proximal
        if mq:                                               # joints (trunk, clavicle, shoulder, elbow) f_pos of the way
            kin = ctx.kin                                    # apex -> entry, the distal ones (forearm, wrist) f_rot of
            q2, qe2 = dict(out[2]), dict(qe)                 # the way (the utensil turned level early); then the wrist
            dist = ("forearm_pron", "wrist_flex", "wrist_dev")   # raised dz (arm-only IK seeded there). [f_pos, f_rot, dz]
            qb = {n: (1 - (mq[1] if n.endswith(dist) else mq[0])) * float(q2[n]) + (mq[1] if n.endswith(dist) else mq[0]) * float(qe2[n])
                  for n in names}
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded({**qb, **hand_qs[2]})
            kin.mj.mj_kinematics(kin.m, kin.d)
            Wb = kin.wrist(self.side)
            kin.sync(ctx.obs["mj_qpos"])
            Pm = Pose(np.asarray(Wb.p, float) + float(mq[2]) * Z_, np.asarray(Wb.R, float))
            solm, qm = self._arm_solve(ctx, Pm, hand_qs[2], names, base=qb)
            self._kn["m"] = qm if float(mq[2]) else qb
            ctx.mark(skill="ud_mid", obj=self.obj, mq=list(mq), err_mm=round(float(solm.pos_err_m) * 1e3, 1),
                     wrist=np.round(Pm.p, 3).tolist())
        mav = TUNE.get("ma", {}).get(self.obj)               # (opt-in): the mid knot = the APEX attitude, wrist
        if mav:                                              # shifted [dx, dy, dz] (the utensil kept steep, little
            q2, qe2 = dict(out[2]), dict(qe)                 # gravity torque in the pinch, carried over the wall);
            ft = float(mav[3]) if len(mav) > 3 else 0.5      # seeded at the joint blend ft apex -> entry
            qb = {n: (1 - ft) * float(q2[n]) + ft * float(qe2[n]) for n in names}
            Pm = Pose(np.asarray(poses[2].p, float) + np.asarray(mav[:3], float), np.asarray(poses[2].R, float))
            solm, qm = self._arm_solve(ctx, Pm, hand_qs[2], names, base=qb, restart=bool(TUNE.get("mrs", 0)))
            self._kn["m"] = qm
            ctx.mark(skill="ud_mid", obj=self.obj, ma=list(mav), err_mm=round(float(solm.pos_err_m) * 1e3, 1),
                     wrist=np.round(Pm.p, 3).tolist())
        mlv = TUNE.get("ml", {}).get(self.obj)               # (opt-in): the mid knot = the ENTRY attitude with the
        if mlv:                                              # wrist shifted [dx, dy, dz] (the utensil turned level while
            q2, qe2 = dict(out[2]), dict(qe)                 # still over the cup, then carried level over the wall);
            ft = float(mlv[3]) if len(mlv) > 3 else 0.5      # seeded at the entry knot, trunk blended ft apex -> entry
            _, tr, _ = self._hold_names(ctx)
            qb = {n: ((1 - ft) * float(q2[n]) + ft * float(qe2[n])) if n in tr else float(qe2[n]) for n in names}
            Rm = np.asarray(Pe.R, float)
            if len(mlv) > 4:                                 # [.., roll about world y (the level utensil's axis), yaw] deg
                Rm = _exp(math.radians(float(mlv[5]) if len(mlv) > 5 else 0.0) * Z_) @ _exp(math.radians(float(mlv[4])) * Y_) @ Rm
            Pm = Pose(np.asarray(Pe.p, float) + np.asarray(mlv[:3], float), Rm)
            solm, qm = self._arm_solve(ctx, Pm, hand_qs[2], names, base=qb, restart=bool(TUNE.get("mrs", 0)))
            self._kn["m"] = qm
            ctx.mark(skill="ud_mid", obj=self.obj, ml=list(mlv), err_mm=round(float(solm.pos_err_m) * 1e3, 1),
                     wrist=np.round(Pm.p, 3).tolist())
        wall_check(ctx, self.obj, {**out[4], **hand_qs[4]})
        self._entry = Pe
        ctx.mark(skill="ud_draw", obj=self.obj, mid_mm=round(float(sol.pos_err_m) * 1e3, 1), apex_mm=self._errs[2][1],
                 entry_mm=round(float(sole.pos_err_m) * 1e3, 1),
                 wrist=[np.round(P.p, 3).tolist() for P in (Wg, Pa, poses[2], Pe, poses[3])])
        return out, bad, err, hold

    def _entry_pose(self, ctx, Wd):
        o = ctx.scene.obj(self.obj)
        R0, p0 = np.asarray(o.R, float), np.asarray(o.pos, float)
        G = self.goal(ctx)
        c = np.asarray(G.p, float) + np.asarray(G.R, float) @ R0.T @ (np.asarray(self.grasp(ctx)["c"], float) - p0)
        Rt = _exp(math.radians(self._u("ep", ENTRY_PITCH)) * X_)
        return Pose(c + self._u("ez", ENTRY_DZ) * Z_ + ENTRY_DY * Y_ + Rt @ (np.asarray(Wd.p, float) - c), Rt @ np.asarray(Wd.R, float))

    def carry_spline(self):
        """grasp -> draw (inner knot, apex) -> entry over the well -> hover: one overlapped min-jerk spline, no stop."""
        Tc = self.Tc
        if "m" in self._kn:                                  # with the mid knot ("segm": 5 segments)
            seg = TUNE.get("segm", [(0.0, 0.18), (0.12, 0.18), (0.26, 0.24), (0.42, 0.24), (0.60, 0.40)])
            return self._spline([self.qs[1], self._kn["a"], self.qs[2], self._kn["m"], self._kn["e"], self.qs[3]],
                                [(f0 * Tc, f * Tc) for f0, f in seg])
        return self._spline([self.qs[1], self._kn["a"], self.qs[2], self._kn["e"], self.qs[3]],
                            [(f0 * Tc, f * Tc) for f0, f in CARRY_SEG])

    def _patched(self, ctx, restarts, fn):
        kin = ctx.kin
        orig = kin.solve

        def solve(side, pose, **kw):
            kw.pop("w_center", None)
            if restarts:
                kw["restarts"] = True
            return orig(side, pose, **kw)
        kin.solve = solve
        try:
            return fn()
        finally:
            del kin.solve

    def start(self, ctx):
        straight_shape(ctx, self.side)
        return self._patched(ctx, bool(TUNE.get("restarts", 0)), lambda: PP.PinchPickPlace.start(self, ctx))

    def _lay_gate(self, ctx):
        """The lay's release gate: open at the first of (the tray carries the utensil = PinchPickPlace's touch;
        a hand link presses the tray / drawer with LAY_FN: the thumb lands on the divider top before the head reaches
        the floor when the in-hand drift is small, and pressing on turns the utensil up in the pinch;
        the measured origin LAY_OZ over the tray floor). C5 measures the origin at the end of the grasp (<= 3 cm over
        its rest, ~8 mm over the floor for a fork lying flat)."""
        o = ctx.scene.obj(self.obj)
        c = ctx.info["constants"]["objects"]["tray"]
        oz = float(o.pos[2]) - float(ctx.scene.obj("tray").pos[2]) - float(c["floor"])
        fh = sum(hand_forces(ctx, "R", "tray").values()) + sum(hand_forces(ctx, "R", DRAWER).values())
        Fs = PP_support(ctx, self.obj)
        ok = (Fs > self._u("lsu", T_("lay_sup", 0.5)) * self.mass * 9.81 or fh > self._u("lfn", LAY_FN)   # per-utensil
              or oz <= self._u("loz", LAY_OZ))   # "lsu" / "lfn" / "loz" (else the global keys) / "lay_sup" (opt-in): with the flat
        #                                    hold the head touches first and the hand lowers on (the spoon levels about its head)
        if ok:
            ctx.mark(skill=self.name, event="lay_gate", oz_mm=round(oz * 1e3, 1), hand_N=round(fh, 2), support_N=round(Fs, 2),
                     f=round(self.zd / max(self.hover, 1e-3), 2))
        return 1e3 if ok else 0.0

    def _lay_servo(self, ctx):
        """The pinch drifts in the carry (10-12 deg head-down, ~10 mm): at the hover, move the planned hover and
        down wrist poses by the rigid motion that takes the MEASURED utensil to its goal pose (hover up), so it touches
        down in the planned attitude (C5 measures the origin at the first touch); then PinchPickPlace's servo blend."""
        o = ctx.scene.obj(self.obj)
        Rm, pm = np.asarray(o.R, float), np.asarray(o.pos, float)
        Rg = np.asarray(self.G.R, float)
        dR = Rg @ Rm.T
        ang = math.degrees(math.acos(float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
        if ang > LAY_CAP:
            from scipy.spatial.transform import Rotation as _Rot
            dR = _Rot.from_rotvec(_Rot.from_matrix(dR).as_rotvec() * LAY_CAP / ang).as_matrix()
        pg = np.asarray(self.G.p, float) + np.array([0.0, 0.0, self.hover])
        Wh, Wd = self.poses[3], self.poses[4]
        Wh2 = Pose(dR @ (np.asarray(Wh.p, float) - pm) + pg, dR @ np.asarray(Wh.R, float))
        Wd2 = Pose(np.asarray(Wh2.p) + dR @ (np.asarray(Wd.p, float) - np.asarray(Wh.p, float)), dR @ np.asarray(Wd.R, float))
        c2, bad, err = self._chain(ctx, [Wh2, Wd2], [self.q_grip, self.q_grip])
        self.q_hov2, self.q_down = c2[0], c2[1]
        ctx.mark(skill=self.name, event="lay_servo", turn_deg=round(ang, 1), e_mm=np.round((pg - pm) * 1e3, 1).tolist(),
                 ik=self._errs)
        self.phase, self.t0 = "servo", ctx.t

    def step(self, ctx):
        ph = self.phase
        if ph == "down" and LAY_OZ > 0:
            PP.support_force_ext = lambda c, obj: self._lay_gate(c)
        try:
            st = PP.PinchPickPlace.step(self, ctx)
        finally:
            if ph == "down" and LAY_OZ > 0:
                PP.support_force_ext = PP_support
        if ph == "carry" and self.phase == "down" and LAY_SERVO:
            self._lay_servo(ctx)
        if ph == "close" and self.phase == "carry":
            # the lift (to the apex knot) nearly done before the crossing starts: the head has to clear the cup's rim
            # (with PinchPickPlace's 0.24 T overlap the spoon was 10 cm up when it crossed the rim, and was lost)
            self._spl_carry = self.carry_spline()
        return st

    def _arm_solve(self, ctx, *a, **k):
        if "solve" in vars(ctx.kin):                 # inside start(): already patched
            return PP.PinchPickPlace._arm_solve(self, ctx, *a, **k)
        return self._patched(ctx, False, lambda: PP.PinchPickPlace._arm_solve(self, ctx, *a, **k))


def r_home_via(ctx):
    """Home path's via for the right hand: up and back over the drawer front, right of the drawer, attitude kept."""
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    kin.mj.mj_kinematics(kin.m, kin.d)
    W = kin.wrist("R")
    p = np.array([max(float(W.p[0]), 0.16), -0.10, max(float(W.p[2]), float(ctx.scene.table_z) + T_("hv_z", 0.28))])
    sol = kin.solve("R", Pose(p, W.R), trunk=False, iters=200, restarts=False)
    kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="ud_home", via=np.round(p, 3).tolist(), err_mm=round(float(sol.pos_err_m) * 1e3, 1))
    return FH.arm_q(sol, "R")


def l_home():
    """Left home after the hook: _lib JointHome (the JointPathReach home put the left forearm on the trunk at
    424 N) unless UD_TUNE lhome = "jp"."""
    if TUNE.get("lhome", "jh") == "jp":
        return JP.JointPathReach("L", home_target_of("L"), T=1.6, vias=HOME_VIAS_L, pre=HOME_PRE_L, hand_window=(0.1, 0.6))
    return JH.JointHome("L", T=T_("t_lhome", 1.6), scene=(DRAWER,))


def plan_all(ctx):
    ctx.blackboard["ud_bar"] = Bar(ctx)
    ctx.blackboard["ud_hookf"] = hook_frame(ctx, HOOK_L)
    q0 = drawer_q(ctx)
    pre = ik_target(lambda c: hook_pose(c, q0, PRE_DZ, PRE_GAP), HOOK_L)
    steps = [
        Step("L_reach", JP.JointPathReach("L", pre, T=T_REACH, pre=(0.0, -0.02, 0.04), hand_window=(0.2, 0.8)),
             lane="L"),
        Step("L_open", DrawerHookOpen("L"), lane="L", after="L_reach"),
        Step("L_home1", l_home(), lane="L", after="L_open")]
    n = {"open": 0, "all": len(ORDER)}.get(STAGE, int(STAGE[1:]) if STAGE[0] == "c" else 0)
    prev = "L_open"
    skip = int(ENV("UD_RESUME", "0"))                        # DEV ONLY: resumed from a snapshot taken after the
    if skip:                                                 # first `skip` utensils were laid (drawer open, L home)
        steps, prev = [], None
    for i, name in enumerate(ORDER[:n]):
        if i < skip:
            continue
        th = {"at": TUNE.get("at", "both"), "upright": i == n - 1, "fix": TUNE.get("fix", False),
              "lead": T_("lead_trunk", 1.2) if i == 0 else 0.0}
        th.update(TUNE.get("th", {}).get(name, {}))          # (opt-in): per-utensil trunk_hold extras
        kw = {**PPK, **TUNE.get("kwu", {}).get(name, {})}    # "kwu": per-utensil PinchPickPlace overrides
        vu = TUNE.get("viau", {}).get(name)                  # (opt-in): per-utensil wrist vias ([] = none)
        if vu is not None:
            if vu:
                kw["via"] = lambda c, v=vu: np.asarray(v, float)
        elif i > 0 and TUNE.get("via2"):                       # (opt-in): wrist via points for the reaches that start
            kw["via"] = lambda c, v=TUNE["via2"]: np.asarray(v, float)   # at the drawer (the straight path sweeps the cup)
        steps.append(Step(f"pp_{name}", UtPP("R", name, ut_grasp(name), ut_goal(name), trunk_hold=th, **kw), lane="R",
                          after=prev))
        prev = f"pp_{name}"
    if n:
        rh = (JH.JointHome("R", T=T_("t_rhome", 1.8), trunk=True, retreat=TUNE.get("rh_ret", "up"),
                           scene=tuple(TUNE.get("rh_scene", (DRAWER, "drawer_drawer", "tray"))))
              if TUNE.get("rhome") == "jh" else   # (opt-in): _lib JointHome (the FH via home hit the drawer, 134 N)
              FH.JointHome("R", T=T_("t_rhome", 1.8), knots=r_home_via, trunk=True))
        steps.append(Step("R_home", rh, lane="R",
                          after=prev))
    if STAGE == "all":
        pre2 = ik_target(lambda c: hook_pose(c, drawer_q(c), PRE_DZ, PRE_GAP), HOOK_L)
        steps += [
            Step("L_reach2", JP.JointPathReach("L", pre2, T=T_REACH, pre=(0.0, -0.02, 0.04), hand_window=(0.2, 0.8)),
                 lane="L", after=prev),
            Step("L_shut", DrawerHookOpen("L", q_goal=0.0, T=T_SHUT, name="drawer_hook_shut"), lane="L", after="L_reach2"),
            Step("L_home2", l_home(), lane="L", after="L_shut")]
    return steps


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}   # body v4
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        return Plan(*plan_all(ctx))


FH.dump_log_hook(Policy)
