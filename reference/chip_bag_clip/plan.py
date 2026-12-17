"""chip_bag_clip reference plan: the R fold exits sideways (+x, no +y drag) so the roll stays down after
both hands let go; opt-in (default off, untested) slide-clamp / R pin / R flatten stages.
+ L palm PIN (plan_contact reach + PalmPress at F_set, held until F_fold is done) so the R fold cannot drag the bag.
FOLD pinch x from obs (xp_live: the rim centre + xpo).
Task v7: the CLIP stage on the LEFT hand (clip on the left; light long-lever spring), knob cside.
+ CLIP stage (R lever pinch: thumb on the upper lever, index + middle under the overhanging lower lever, squeeze
until the jaw is open, hold, release; E4 / C2 / X3).
v6: the pinch is a ClothPinch STRADDLE (per-pad force, the first pad to touch
waits for the other), the fold moves are arm-only and start when both pads hold; geometry for the 9 cm overhang.
v5: on the stage template (_lib/stageplan.py).
Stages:
  SQ   : the v5 plan's R rocking press (E2), verbatim (press_v6.press_steps, stage "sq"): Raw steps.
  FOLD : R pinches the HANGING flap from below (thumb in front, index behind; the rim enters the open pinch), pulls it
         out from under the table top, lifts it up and over and lays the open top on the bag (index on top), opens and
         slides the thumb out past the rim (E3).
  HOME : both arms home.
Knobs: env FD (JSON) for dev; defaults pinned in D. Reads only info / obs / ctx.kin (no simulator state, no welds)."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from _lib import armplan as AP  # noqa: E402
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import stageplan as SP  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

import press_v6 as PV  # noqa: E402
from _lib import clothpinch as CP  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import palmpress as PPr  # noqa: E402
from hoigenbench.skills.executor import Step as _Step  # noqa: E402

TASK = "chip_bag_clip"
# lz 0.0065 / cw_open 0.032: the middle tip caught the upper lever end in the slide and pushed the clip 3.3 cm (2.4 N); then wider + higher
D = {"stages": "SQ,FOLD,CLIP,HOME", "cside": "L", "c_after": "F_fold", "lx": -0.032, "lz": 0.016, "cw_open": 0.060,   # thumb-first lever pinch (pitch 0 / 50 mm: middle caught the lever end, clip pushed 2.9 cm)
     "cw_min": 0.0, "cv": 0.02, "cq_goal": 0.30,
     "chold": 0.4, "cpre": 0.04, "croll": -30.0, "cvia": [0.0, -0.06, 0.07], "cT": 1.6, "ceff": 1.0, "cT_open": 0.4, "cback": [0.0, -0.06, 0.0],
     "cksq": 1.0, "cflip": 1.0, "cpitch": 8.0, "xp": 0.025, "xpo": 0.025, "zc": 0.668, "th": 30.0, "psi": 0.0, "tu": 20.0, "w_open": 0.045,
     "w_close": 0.005, "ksq": 1.5, "egrip": 0.45, "pre": 0.045, "via": [0.0, -0.10, 0.02], "use_via": 1,
     "out": 0.03, "up": [-0.07, 0.75], "top": [-0.02, 0.81], "over": [0.035, 0.79], "lay": [0.058, 0.767], "rot": 1,
     "th_end": -60.0, "roll_end": 0.0, "T_fold": 3.4, "T_out": 0.8, "T_close": 0.5, "T_open": 0.4, "hold_lay": 0.9,
     "exit": [0.03, 0.0, 0.004], "exit_up": [0.05, 0.0, 0.06], "T_exit": 0.8, "ttrunk": "fixed",
     "F_hold": 1.5, "F_held": 0.4, "F_max": 8.0, "share_th": 0.3, "cp_eff": 1.0, "cp_verbose": 0.25,
     "clamp": 0, "cyaw": 0.0, "cpitch_ins": 4.0, "ins_gap": 0.02, "cy": 0.03, "cz": 0.7435, "ins_d": 0.06, "c_lift": 0.04,
     "cT_carry": 2.2, "cT_ins": 1.0, "cout": 0.04, "cT_out": 0.8, "exit_c": [0.05, 0.0, 0.004], "exit_up_c": [0.07, 0.0, 0.08],
     "pin": 1, "pin_dx": -0.04, "pin_y": 0.14, "pin_gap": 0.02, "pin_F": 4.0, "pin_Fmax": 8.0, "pin_T": 1.8, "pin_via": [0.0, -0.16, 0.10],
     "pin_wait": 1,
     "slide": 0, "push_d": [0.16, 0.0, -0.001], "push_T": 2.2, "rel_hold": 0.3, "cback2": [0.0, -0.06, -0.01], "cT_back2": 0.8,
     "rpin": 1, "rpin_dx": 0.03, "rpin_y": 0.15, "rpin_F": 4.0, "rpin_via": [0.0, 0.0, 0.08], "rpin_T": 1.2,
     "flat": 0, "flat_dx": -0.01, "flat_y": 0.04, "flat_F": 8.0}
FD = {**D, **json.loads(os.environ.get("FD", "{}"))}
X_HAT, Y_HAT, Z_HAT = np.eye(3)
ALLOW = ()   # the flex bag has no armplan body (a name here raises in the gate)
BOX: dict = {}


def bag_V(ctx):
    return np.asarray(ctx.obs["extra"]["chip_bag_verts"], float).reshape(-1, 3)


def xp_live(ctx):
    """Pinch x from obs: the rim's centre (middle column, col 4) + xpo (the press shifts the bag ~5 cm left, so a fixed
    xp 0.025 pinched column 1, off the rubric's middle columns 2..6); xpo None -> the fixed FD xp."""
    if FD.get("xpo") is None:
        return float(FD["xp"])
    V = bag_V(ctx)
    rim = V[:9 * 23].reshape(9, 23, 3)[:, 22]
    if "xp_live" not in BOX:
        BOX["xp_live"] = float(np.median(rim[2:7, 0])) + float(FD["xpo"])
    return BOX["xp_live"]


def flap(ctx):
    """Live flap geometry: rim (back panel row 22) mean y / z near x = xp, the table-edge row's z."""
    V = bag_V(ctx)
    back = V[:9 * 23].reshape(9, 23, 3)
    rim = back[:, 22]
    i = int(np.argmin(np.abs(rim[:, 0] - xp_live(ctx))))
    return rim, rim[i]


def grip(ctx, side="R"):
    return EP.EdgeGrip(ctx, side, fingers=2, flat=False)


def q_squeeze(ctx, side="R"):
    g = grip(ctx, side)
    w = float(FD["w_close"])
    q5, q15 = g.q(w), g.q(w + 0.01)
    return {k: q5[k] + float(FD["ksq"]) * (q5[k] - q15[k]) for k in q5}


def efforts(side, e):
    return {f"{side}_{f}": e for f in ("thumb", "index", "middle", "ring", "little")}


def heading(th, side="R"):
    """Finger heading: th 90 = up (into the flap from its bottom edge), 0 = toward the bag's middle along x."""
    sx = -1.0 if side == "R" else 1.0
    return math.cos(math.radians(th)) * sx * X_HAT + math.sin(math.radians(th)) * Z_HAT


def pinch_pose(ctx, c, u, a, w, side="R"):
    return grip(ctx, side).wrist(np.asarray(c, float), u, a, w)


def u0():
    t = math.radians(float(FD["tu"]))
    return np.array([0.0, math.cos(t), -math.sin(t)])   # thumb (front) -> index (behind), tilted index-down by tu


def c_grasp(ctx):
    _, r = flap(ctx)
    return np.array([xp_live(ctx), float(r[1]), float(FD["zc"])])


def plan_reach(ctx):
    """Open pinch under the flap: via in front of the table edge, then the pre pose (pads straddling the flap plane,
    below the rim)."""
    c = c_grasp(ctx)
    BOX["c"] = c
    a = heading(float(FD["th"]))
    w = float(FD["w_open"])
    BOX["P_pre"] = pinch_pose(ctx, c - float(FD["pre"]) * a, u0(), a, w)
    BOX["P_grasp"] = pinch_pose(ctx, c, u0(), a, w)
    P_via = pinch_pose(ctx, c - float(FD["pre"]) * a + np.asarray(FD["via"], float), u0(), a, w)
    rim, r = flap(ctx)
    print(f"FOLD rim y {rim[:, 1].mean():.3f} z {rim[:, 2].mean():.3f} at xp {np.round(r, 3).tolist()} c {np.round(c, 3).tolist()}", flush=True)
    goals = [P_via, BOX["P_pre"]] if FD.get("use_via") else [BOX["P_pre"]]   # no via (gate: the via goal is unreachable)
    return _plan(ctx, "F_reach", goals, [grip(ctx).q(w)] * len(goals))


def plan_slide(ctx):
    w = float(FD["w_open"])
    g = AP.settle_goal(ctx, "R", BOX["P_grasp"], cap_m=0.03)
    return _plan(ctx, "F_slide", [g], [grip(ctx).q(w)], T=0.7)


def fold_poses(ctx):
    """Pinch centre path out -> up -> over -> lay; attitude slerped from the grasp's (u +y, fingers th) to the end
    (u +z: index on top, thumb under; fingers th_end, rolled roll_end about the heading)."""
    c = BOX["c"]
    w = float(FD["w_close"])
    R0 = BOX["P_grasp"].R
    a1 = heading(float(FD["th_end"]))
    P1 = pinch_pose(ctx, c, u0(), a1, w)              # same pinch axis; the hand turns about it (fingers end pointing down-left)
    R1 = P1.R if float(FD["rot"]) else R0          # rot 0: keep the grasp attitude (the film drapes over the fingers)
    cl = R0.T @ (c - BOX["P_grasp"].p)                    # the pinch centre in the wrist frame
    pts = [c + np.array([0.0, -float(FD["out"]), 0.0])]
    for k in ("up", "top", "over", "lay"):
        yz = FD[k]
        pts.append(np.array([c[0], float(yz[0]), float(yz[1])]))
    ss = [0.0, 0.25, 0.55, 0.85, 1.0]
    sl = Slerp([0.0, 1.0], Rotation.from_matrix([R0, R1]))
    out = []
    for p, s in zip(pts, ss):
        R = sl([s]).as_matrix()[0]
        out.append(Pose(p - R @ cl, R))
    BOX["cl"] = cl
    BOX["lay"] = out[-1]
    return out


def plan_out(ctx):
    P = fold_poses(ctx)
    BOX["fold"] = P
    return _plan(ctx, "F_out", [P[0]], [q_squeeze(ctx)], T=float(FD["T_out"]))


def plan_fold(ctx):
    P = BOX["fold"]
    return _plan(ctx, "F_fold", P[1:], [q_squeeze(ctx)] * (len(P) - 1), T=float(FD["T_fold"]))


def plan_exit(ctx):
    L = BOX["lay"]
    from _lib.thintool import cur_wrist
    if CLAMP():
        L = cur_wrist(ctx, "R")
    g1 = Pose(L.p + np.asarray(FD["exit_c" if CLAMP() else "exit"], float), L.R)
    g2 = Pose(L.p + np.asarray(FD["exit_up_c" if CLAMP() else "exit_up"], float), L.R)
    w = float(FD["w_open"])
    return _plan(ctx, "F_exit", [g1, g2], [grip(ctx).q(w)] * 2, T=float(FD["T_exit"]))


def _armonly(fn):
    """Strip the hand entries of an armplan Result's knots (the ClothPinch owns R_hand while it holds)."""
    def g(ctx):
        res = fn(ctx)
        res.knots = [EP.arm_only(ctx, "R", q, False) for q in res.knots]
        return res
    return g


def CLAMP():
    return bool(float(FD["clamp"]))


def PIN():
    return bool(float(FD["pin"]))


def PIN_WAIT():
    return PIN() and bool(float(FD["pin_wait"]))


def SLIDE():
    return bool(float(FD["slide"]))


def RPIN():
    return SLIDE() and bool(float(FD["rpin"]))


def FLAT():
    return SLIDE() and bool(float(FD["flat"]))


def CS():
    return str(FD["cside"])


def _plan(ctx, name, goals, hq, allow=ALLOW, side="R", **kw):
    res = AP.plan_path(ctx, side, goals, hand_q=hq, allow=allow, posture="adl", trunk=FD["ttrunk"], **kw)
    g = res.report.get("goals", [])
    print(f"PLAN {name} t {ctx.t:.2f} ok {res.ok} T {res.T} err_mm {[x.get('err_mm') for x in g]} "
          f"clear {res.report.get('min_clearance_mm')}", flush=True)
    print(AP.table(res.report, f"{name} "), flush=True)
    ctx.mark(skill="plan", stage=name, ok=bool(res.ok), T=res.T, err_mm=[x.get("err_mm") for x in g])
    BOX[name] = res
    return res



# ---- CLIP: lever pinch + squeeze open ----
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.reach import grip_effort, write  # noqa: E402


def clip_frame(ctx):
    o = ctx.scene.obj("clip")
    return np.asarray(o.R, float), np.asarray(o.pos, float)


def lever_c(ctx):
    """Pinch centre on the levers (clip frame x = lx, z = lz: between the plate's bottom and the upper lever's top)."""
    Rc, pc = clip_frame(ctx)
    return pc + Rc @ np.array([float(FD["lx"]), 0.0, float(FD["lz"])])


def lever_pose(ctx):
    Rc, _ = clip_frame(ctx)
    c = lever_c(ctx)
    th = math.radians(float(FD.get("cpitch", 0.0)))      # tilt the pinch axis about the clip's y (+: thumb pushes toward the jaws)
    u = -(math.cos(th) * Rc[:, 2] + math.sin(th) * Rc[:, 0])   # thumb on top -> index below
    if float(FD.get("cflip", 0.0)):
        u = -u                                               # cflip: thumb UNDER the lower lever, index + middle on the upper lever
    a = Rc[:, 0] - float(np.dot(Rc[:, 0], u)) * u           # fingers toward the clip's +x (into it from the levers)
    return grip(ctx, CS()).wrist(c, u, a, float(FD["cw_open"]), roll_deg=float(FD["croll"])), a


def plan_creach(ctx):
    P, a = lever_pose(ctx)
    BOX["P_lev"] = P
    pre = Pose(P.p - float(FD["cpre"]) * a, P.R)
    via = Pose(pre.p + np.asarray(FD["cvia"], float), P.R)
    q = grip(ctx, CS()).q(float(FD["cw_open"]))
    print(f"CLIP c {np.round(lever_c(ctx), 4).tolist()} wrist {np.round(P.p, 3).tolist()}", flush=True)
    return _plan(ctx, "C_reach", [via, pre], [q, q], T=float(FD["cT"]), side=CS())


def plan_cslide(ctx):
    g = AP.settle_goal(ctx, CS(), BOX["P_lev"], cap_m=0.03)
    return _plan(ctx, "C_slide", [g], [grip(ctx, CS()).q(float(FD["cw_open"]))], T=0.6, allow=("clip", "clip_part"), side=CS())


def plan_cback(ctx):
    W = BOX["P_lev"]
    g = Pose(W.p + np.asarray(FD["cback"], float), W.R)
    return _plan(ctx, "C_back", [g], [grip(ctx, CS()).q(float(FD["cw_open"]) + 0.01)], T=0.6, allow=("clip", "clip_part"), side=CS())


def q_w(ctx, w, side="R"):
    """Pinch posture at aperture w; below 5 mm extrapolated along the closing direction (q(5mm) - q(15mm)) x cksq."""
    g = grip(ctx, side)
    if w >= 0.005:
        return g.q(w)
    q5, q15 = g.q(0.005), g.q(0.015)
    s = float(FD["cksq"]) * (0.005 - w) / 0.010
    return {k: q5[k] + s * (q5[k] - q15[k]) for k in q5}


class LeverSqueeze(Skill):
    """Close the lever pinch at v until the clip's jaw angle (obs extra clip_q) reaches q_goal, hold hold_s, open to w_open
    over T_open. Aperture floor w_min (extrapolated below 5 mm). Marks touch / open_reached / release."""
    name = "lever_squeeze"

    def __init__(self, side, w_open, w_min, v, q_goal, hold_s, T_open, effort, timeout_s=6.0, hold_flag=None):
        self.hold_flag = hold_flag                              # hold open until blackboard[hold_flag] (the clamp carry)
        if hold_flag:
            hold_s = 25.0
        self.side, self.w_open, self.w_min, self.v, self.q_goal = side, w_open, w_min, v, q_goal
        self.hold_s, self.T_open, self.effort, self.t_max = hold_s, T_open, effort, timeout_s
        self.timeout_s = timeout_s + hold_s + T_open + 2.0     # executor limit above the internal one (h1: the executor failed the step first)
        self.claims = (f"{side}_hand",)

    def start(self, ctx):
        self.w, self.phase, self.t0, self.t_hold, self.t_rel = self.w_open, "close", ctx.t, None, None
        self.t_expected_end = ctx.t + 2.0

    def step(self, ctx):
        grip_effort(ctx, self.side, self.effort, ("thumb", "index", "middle"), 0.3)
        q = float(ctx.obs.get("extra", {}).get("clip_q", 0.0))
        if self.phase == "close":
            self.w = max(self.w_min, self.w - self.v * ctx.dt)
            if q >= self.q_goal:
                self.phase, self.t_hold = "hold", ctx.t
                ctx.blackboard["c_opened"] = True
                ctx.mark(skill=self.name, event="open_reached", q=round(q, 3), w=round(self.w, 4))
            elif ctx.t - self.t0 > self.t_max:
                self.phase, self.t_hold = "hold", ctx.t - self.hold_s
                ctx.mark(skill=self.name, event="timeout", q=round(q, 3), w=round(self.w, 4))
        elif self.phase == "hold":
            if q < self.q_goal:
                self.w = max(self.w_min, self.w - 0.3 * self.v * ctx.dt)
            if (ctx.blackboard.get(self.hold_flag) if self.hold_flag else ctx.t - self.t_hold >= self.hold_s):
                self.phase, self.t_rel, self.w_rel0 = "open", ctx.t, self.w
                ctx.mark(skill=self.name, event="release", q=round(q, 3), w=round(self.w, 4))
        if self.phase == "open":
            s = min(1.0, (ctx.t - self.t_rel) / self.T_open)
            self.w = self.w_rel0 + (3 * s * s - 2 * s ** 3) * (self.w_open - self.w_rel0)
            write(ctx, q_w(ctx, self.w, self.side))
            return Status.DONE if s >= 1.0 else Status.RUNNING
        write(ctx, q_w(ctx, self.w, self.side))
        if int(ctx.t * 60) % 6 == 0:
            from _lib import clothgrip as CGm
            hf = CGm.hand_forces(ctx, self.side, ("clip", "clip_part"))
            print(f"LSQ t {ctx.t:.2f} {self.phase} w {self.w*1000:.1f}mm q {q:.3f} th {hf['thumb']:.1f} ix {hf['index']:.1f} mi {hf['middle']:.1f} palm {hf['palm']:.1f}", flush=True)
        return Status.RUNNING


# ---- CLAMP: carry the held-open clip, slide it in from the left under the held-up flap, release ----
def _armonly_s(fn, side):
    def g(ctx):
        res = fn(ctx)
        res.knots = [EP.arm_only(ctx, side, q, False) for q in res.knots]
        return res
    return g


def clip_target(ctx):
    """Clip pose for the clamp: jaws along yaw cyaw (0 = world +x), tips ins_gap short of the R pinch centre (xp_live),
    centre line y cy, plate bottom z cz, tips pitched down cpitch_ins deg."""
    yaw, pit = math.radians(float(FD["cyaw"])), math.radians(float(FD["cpitch_ins"]))
    ex = np.array([math.cos(yaw) * math.cos(pit), math.sin(yaw) * math.cos(pit), -math.sin(pit)])
    ey = np.cross(Z_HAT, ex); ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    Rt = np.stack([ex, ey, ez], axis=1)
    tip = np.array([xp_live(ctx) - float(FD["ins_gap"]), float(FD["cy"]), float(FD["cz"])])
    pt = tip - 0.065 * ex
    return Rt, pt


def _carry(ctx, Rt, pt):
    """Wrist pose that puts the held clip at (Rt, pt), keeping the hand-in-clip pose measured now."""
    from _lib.thintool import cur_wrist
    W = cur_wrist(ctx, "L" if CS() == "L" else "R")
    Rc, pc = clip_frame(ctx)
    Rl = Rc.T @ W.R
    pl = Rc.T @ (W.p - pc)
    return Pose(pt + Rt @ pl, Rt @ Rl)


def plan_clift(ctx):
    Rc, pc = clip_frame(ctx)
    Rt, pt = clip_target(ctx)
    ins = float(FD["ins_d"]) * Rt[:, 0]
    BOX["clip_t"] = (Rt, pt)
    g1 = _carry(ctx, Rc, pc + np.array([0.0, -0.01, float(FD["c_lift"])]))
    g2 = _carry(ctx, Rt, pt - ins + np.array([0.0, 0.0, float(FD["c_lift"])]))
    g3 = _carry(ctx, Rt, pt - ins)
    print(f"CLAMP clip now {np.round(pc, 3).tolist()} target {np.round(pt, 3).tolist()} xp {xp_live(ctx):.3f}", flush=True)
    q = q_w(ctx, 0.0, CS())
    return _plan(ctx, "C_lift", [g1, g2, g3], [q] * 3, T=float(FD["cT_carry"]), side=CS(), held=("clip", "clip_part"),
                 allow=("clip", "clip_part"), via_blend_m=0.02)


def plan_cins(ctx):
    Rt, pt = BOX["clip_t"]
    g = _carry(ctx, Rt, pt)
    q = q_w(ctx, 0.0, CS())
    return _plan(ctx, "C_ins", [g], [q], T=float(FD["cT_ins"]), side=CS(), held=("clip", "clip_part"), allow=("clip", "clip_part"))


def plan_cout(ctx):
    from _lib.thintool import cur_wrist
    W = cur_wrist(ctx, CS())
    Rt, _ = BOX["clip_t"]
    g1 = Pose(W.p - float(FD["cout"]) * Rt[:, 0] + np.array([0.0, 0.0, 0.01]), W.R)
    g2 = Pose(W.p - float(FD["cout"]) * Rt[:, 0] + np.array([0.0, 0.0, 0.06]), W.R)
    return _plan(ctx, "C_out", [g1, g2], [grip(ctx, CS()).q(float(FD["cw_open"]))] * 2, T=float(FD["cT_out"]), side=CS(),
                 allow=("clip", "clip_part"))



# ---- SLIDE (v9 thin lip): slide the held-open clip along the table edge (+x) onto the laid roll, release, back off ----
def plan_cpush(ctx):
    from _lib.thintool import cur_wrist
    W = cur_wrist(ctx, CS())
    g = Pose(W.p + np.asarray(FD["push_d"], float), W.R)
    print(f"PUSH wrist {np.round(W.p, 3).tolist()} -> {np.round(g.p, 3).tolist()}", flush=True)
    return _plan(ctx, "C_push", [g], [q_w(ctx, 0.0, CS())], T=float(FD["push_T"]), side=CS(), held=("clip", "clip_part"),
                 allow=("clip", "clip_part"))


def plan_cback2(ctx):
    from _lib.thintool import cur_wrist
    W = cur_wrist(ctx, CS())
    g = Pose(W.p + np.asarray(FD["cback2"], float), W.R)
    return _plan(ctx, "C_back", [g], [grip(ctx, CS()).q(float(FD["cw_open"]) + 0.01)], T=float(FD["cT_back2"]), side=CS(),
                 allow=("clip", "clip_part"))

# ---- checks (measured) ----
# ---- PIN: the L palm holds the bag body down beyond the flap's lay zone while R folds ----
def pin_point(ctx):
    back = bag_V(ctx)[:9 * 23].reshape(9, 23, 3)
    if "pin_pt" not in BOX:
        BOX["pin_pt"] = np.array([float(np.median(back[:, 0, 0])) + float(FD["pin_dx"]), float(FD["pin_y"]), 0.7405])
    return BOX["pin_pt"]


def plan_pin(ctx):
    hq = PPr.flat_q("L")
    pt = pin_point(ctx)
    c = PPr.plan_contact(ctx, "L", pt, hand_q=hq, heading=(0.0, 1.0, 0.0), yaws=(0.0, 15.0, 30.0, -15.0), tilts=(5.0, 12.0),
                         gap=float(FD["pin_gap"]), ko=FH.keep_outs(ctx, "L", table=False))
    BOX["pin_c"] = c
    P = c["P"]
    print(f"PIN pt {np.round(pt, 3).tolist()} wrist {np.round(P.p, 3).tolist()} yaw {c['yaw']} tilt {c['tilt']} err_mm {c['err'] * 1e3:.1f}", flush=True)
    via = Pose(P.p + np.asarray(FD["pin_via"], float), P.R)
    return _plan(ctx, "P_pin", [via, P], [hq, hq], T=float(FD["pin_T"]), side="L")


class PinPress(PPr.PalmPress):
    """PalmPress whose touch sets blackboard pin_on (F_out waits for it)."""
    def step(self, ctx):
        st = super().step(ctx)
        if self.touch is not None:
            ctx.blackboard["pin_on"] = True
        return st


def rpin_point(ctx):
    back = bag_V(ctx)[:9 * 23].reshape(9, 23, 3)
    if "rpin_pt" not in BOX:
        BOX["rpin_pt"] = np.array([float(np.median(back[:, 0, 0])) + float(FD["rpin_dx"]), float(FD["rpin_y"]), 0.7405])
    return BOX["rpin_pt"]


def flat_point(ctx):
    back = bag_V(ctx)[:9 * 23].reshape(9, 23, 3)
    if "flat_pt" not in BOX:
        BOX["flat_pt"] = np.array([float(np.median(back[:, 0, 0])) + float(FD["flat_dx"]), float(FD["flat_y"]), 0.7405])
    return BOX["flat_pt"]


def plan_rflat(ctx):
    hq = PPr.flat_q("R")
    pt = flat_point(ctx)
    c = PPr.plan_contact(ctx, "R", pt, hand_q=hq, heading=(0.0, 1.0, 0.0), yaws=(0.0, -15.0, -30.0, 15.0), tilts=(5.0, 12.0),
                         gap=float(FD["pin_gap"]), ko=FH.keep_outs(ctx, "R", table=False))
    P = c["P"]
    print(f"RFLAT pt {np.round(pt, 3).tolist()} wrist {np.round(P.p, 3).tolist()} err_mm {c['err'] * 1e3:.1f}", flush=True)
    via = Pose(P.p + np.asarray(FD["rpin_via"], float), P.R)
    return _plan(ctx, "R_flat", [via, P], [hq, hq], T=float(FD["rpin_T"]), side="R")


def plan_rpin(ctx):
    hq = PPr.flat_q("R")
    pt = rpin_point(ctx)
    c = PPr.plan_contact(ctx, "R", pt, hand_q=hq, heading=(0.0, 1.0, 0.0), yaws=(0.0, -15.0, -30.0, 15.0), tilts=(5.0, 12.0),
                         gap=float(FD["pin_gap"]), ko=FH.keep_outs(ctx, "R", table=False))
    P = c["P"]
    print(f"RPIN pt {np.round(pt, 3).tolist()} wrist {np.round(P.p, 3).tolist()} yaw {c['yaw']} tilt {c['tilt']} err_mm {c['err'] * 1e3:.1f}", flush=True)
    via = Pose(P.p + np.asarray(FD["rpin_via"], float), P.R)
    return _plan(ctx, "R_pin", [via, P], [hq, hq], T=float(FD["rpin_T"]), side="R")


class FlagPress(PPr.PalmPress):
    """PalmPress that sets blackboard[flag] once touching."""
    def __init__(self, *a, flag="rpin_on", **kw):
        super().__init__(*a, **kw)
        self.flag = flag

    def step(self, ctx):
        st = super().step(ctx)
        if self.touch is not None:
            ctx.blackboard[self.flag] = True
        return st


def entry_fold(ctx):
    rim, _ = flap(ctx)
    return (float(rim[:, 2].mean()) < 0.70, f"rim z mean {rim[:, 2].mean():.3f} (hanging: < 0.70)")


def exit_fold(ctx):
    """The rubric's rim test, approximately: the rim (median of the back + front rim rows) no more than 8 mm below the bottom
    seam's height (the bag's plane), and the flap no longer hanging (rim median z above the table's underside + 2 cm)."""
    V = bag_V(ctx)
    back = V[:9 * 23].reshape(9, 23, 3)
    rim_z = float(np.median(back[:, 22, 2]))
    seam_z = float(back[:, 0, 2].mean())
    return (rim_z > seam_z - 0.008, f"rim median z {rim_z:.3f} vs seam z {seam_z:.3f} (on the bag: > seam - 8 mm)")


def stages(info=None, ctx=None):
    want = str(FD["stages"]).split(",")
    out = []
    if "SQ" in want:
        PV.SP["stage"], PV.SP["home"] = "sq", 0
        st = PV.press_steps(info, ctx)
        out.append(SP.Stage("SQ", [SP.Raw(s) for s in st], events=("E1", "E2"), physics=True,
                            note="v5a rocking press (verbatim)"))
    gR = efforts("R", float(FD["egrip"]))
    first_after = "r_lift" if "SQ" in want else SP.FIRST
    fold = SP.Stage("FOLD", [
        SP.Move("F_reach", "R", plan=plan_reach, allow=ALLOW, after=first_after, step_kw=dict(hold_s=0.05),
                reach_tol=(30.0, 5.0)),   # goal 0 is a via (seeds the IK past the table edge); F_slide is the precise approach
        SP.Move("F_slide", "R", plan=plan_slide, allow=ALLOW, T=0.7, step_kw=dict(hold_s=0.05)),
        SP.Raw(_Step("cp", CP.ClothPinch("R", "chip_bag", "cp", lambda c: -heading(float(FD["th"])),
                                         grip(ctx).q(float(FD["w_open"])) if ctx is not None else {}, mode="straddle",
                                         F_hold=float(FD["F_hold"]), F_held=float(FD["F_held"]), F_max=float(FD["F_max"]),
                                         share_th=float(FD["share_th"]), effort=float(FD["cp_eff"]), T_open=float(FD["T_open"]),
                                         timeout_s=40.0, verbose=float(FD["cp_verbose"])), lane="R_hand", after="F_slide")),
        SP.Move("F_out", "R", plan=_armonly(plan_out), allow=ALLOW, T=float(FD["T_out"]), after="F_slide",
                step_kw=dict(hold_s=0.0, claims=("R_arm",)),
                step_opts=dict(when=lambda c: bool(c.blackboard.get("cp_held")) and (not PIN_WAIT() or bool(c.blackboard.get("pin_on"))))),
        SP.Move("F_fold", "R", plan=_armonly(plan_fold), allow=ALLOW, T=float(FD["T_fold"]), reach_tol=(8.0, 5.0),   # mid-arc vias; the lay end is precise
                step_kw=dict(hold_s=float(FD["hold_lay"]), claims=("R_arm",))),
    ] + ([] if CLAMP() else [
        SP.Raw(_Step("cp_open", SP.Flag("cp_open"), lane="flag", after="F_fold")),
        SP.Move("F_exit", "R", plan=plan_exit, allow=ALLOW, T=float(FD["T_exit"]), reach_tol=(20.0, 10.0), after="cp")]), entry=entry_fold, exit=exit_fold, exit_on="F_fold",
        choices={k: FD[k] for k in ("xp", "xpo", "zc", "th", "tu", "th_end", "w_open", "share_th")}, events=("E3",), physics=True,
        note="R pinches the hanging flap from below and folds it over onto the bag")
    if "FOLD" in want and PIN():
        out.append(SP.Stage("PIN", [
            SP.Move("P_pin", "L", plan=plan_pin, allow=ALLOW, after=first_after, step_kw=dict(hold_s=0.05), reach_tol=(15.0, 8.0)),
            SP.Raw(_Step("P_press", PinPress("L", lambda c: pin_point(c), ("chip_bag", "table"), lambda c: bool(c.blackboard.get("pin_rel")),
                                             hand_q=PPr.flat_q("L"), F_touch=1.0, F_set=float(FD["pin_F"]), F_max=float(FD["pin_Fmax"]),
                                             v_free=0.03, v_press=0.01, seek_max=0.06, hold_s=0.05, retract=0.03, retract_T=0.5,
                                             timeout_s=25.0), lane="L", after="P_pin")),
            SP.Raw(_Step("pin_rel", SP.Flag("pin_rel"), lane="flagp", after="F_fold"))],
            physics=True, note="L palm pins the bag body beyond the flap's lay zone; released after F_fold"))
    if "FOLD" in want:
        out.append(fold)
    clip = SP.Stage("CLIP", [
        SP.Move("C_reach", CS(), plan=plan_creach, allow=ALLOW, after=str(FD["c_after"]) if "FOLD" in want else first_after, step_kw=dict(hold_s=0.0),
                reach_tol=(45.0, 10.0)),   # goal 0 is a via in front of the table edge; C_slide is the precise approach
        SP.Move("C_slide", CS(), plan=plan_cslide, allow=("clip", "clip_part"), T=0.6, step_kw=dict(hold_s=0.05)),
        SP.Raw(_Step("C_sq", LeverSqueeze(CS(), float(FD["cw_open"]), float(FD["cw_min"]), float(FD["cv"]), float(FD["cq_goal"]),
                                          float(FD["chold"]), float(FD["cT_open"]), float(FD["ceff"]),
                                          hold_flag="c_rel" if (CLAMP() or SLIDE()) else None), lane=f"{CS()}_hand", after="C_slide")),
    ] + ([
        SP.Move("C_push", CS(), plan=_armonly_s(plan_cpush, CS()), allow=("clip", "clip_part"), T=float(FD["push_T"]), after="C_slide",
                reach_tol=(25.0, 10.0), step_kw=dict(hold_s=float(FD["rel_hold"]), claims=(f"{CS()}_arm",)),
                step_opts=dict(when=lambda c: bool(c.blackboard.get("c_opened")) and (not RPIN() or bool(c.blackboard.get("rpin_on"))))),
        SP.Raw(_Step("c_rel", SP.Flag("c_rel"), lane="flag2", after="C_push")),
    ] + ([
        SP.Move("R_flat", "R", plan=plan_rflat, allow=ALLOW, after="F_exit", step_kw=dict(hold_s=0.05), reach_tol=(15.0, 8.0)),
        SP.Raw(_Step("R_fpress", PPr.PalmPress("R", lambda c: flat_point(c), ("chip_bag", "table"), lambda c: bool(c.blackboard.get("c_opened")),
                                               hand_q=PPr.flat_q("R"), F_touch=1.0, F_set=float(FD["flat_F"]), F_max=12.0,
                                               v_free=0.03, v_press=0.01, seek_max=0.06, hold_s=0.05, retract=0.03, retract_T=0.5,
                                               timeout_s=30.0), lane="R", after="R_flat")),
    ] if FLAT() else []) + ([
        SP.Move("R_pin", "R", plan=plan_rpin, allow=ALLOW, after="R_fpress" if FLAT() else "F_exit", step_kw=dict(hold_s=0.05), reach_tol=(15.0, 8.0)),
        SP.Raw(_Step("R_press", FlagPress("R", lambda c: rpin_point(c), ("chip_bag", "table"), lambda c: bool(c.blackboard.get("r_rel")),
                                          hand_q=PPr.flat_q("R"), F_touch=1.0, F_set=float(FD["rpin_F"]), F_max=8.0,
                                          v_free=0.03, v_press=0.01, seek_max=0.06, hold_s=0.05, retract=0.03, retract_T=0.5,
                                          timeout_s=30.0), lane="R", after="R_pin")),
        SP.Raw(_Step("r_rel", SP.Flag("r_rel"), lane="flag3", after="C_back")),
    ] if RPIN() else []) + [
        SP.Move("C_back", CS(), plan=plan_cback2, allow=("clip", "clip_part"), T=float(FD["cT_back2"]), after="C_sq", step_kw=dict(hold_s=0.0)),
    ] if SLIDE() else [SP.Move("C_back", CS(), plan=plan_cback, allow=("clip", "clip_part"), T=0.6, after="C_sq", step_kw=dict(hold_s=0.0))]
         if not CLAMP() else [
        SP.Move("C_lift", CS(), plan=_armonly_s(plan_clift, CS()), allow=("clip", "clip_part"), T=float(FD["cT_carry"]), after="C_slide",
                reach_tol=(25.0, 10.0), step_kw=dict(hold_s=0.0, claims=(f"{CS()}_arm",)),
                step_opts=dict(when=lambda c: bool(c.blackboard.get("c_opened")))),
        SP.Move("C_ins", CS(), plan=_armonly_s(plan_cins, CS()), allow=("clip", "clip_part"), T=float(FD["cT_ins"]), after="C_lift",
                step_kw=dict(hold_s=0.1, claims=(f"{CS()}_arm",))),
        SP.Raw(_Step("c_rel", SP.Flag("c_rel"), lane="flag2", after="C_ins")),
        SP.Move("C_back", CS(), plan=plan_cout, allow=("clip", "clip_part"), T=float(FD["cT_out"]), after="C_sq", step_kw=dict(hold_s=0.0)),
        SP.Raw(_Step("cp_open", SP.Flag("cp_open"), lane="flag", after="C_back")),
        SP.Move("F_exit", "R", plan=plan_exit, allow=ALLOW, T=float(FD["T_exit"]), reach_tol=(20.0, 10.0), after="cp"),
    ]), choices={k: FD[k] for k in ("cside", "lx", "lz", "cw_open", "croll", "cpitch", "cflip", "cq_goal")}, events=("E4",), physics=True,
        note="R lever pinch (thumb on the upper lever, index + middle under the overhanging lower lever), squeeze the jaw open")
    if "CLIP" in want:
        out.append(clip)
    if "HOME" in want:
        r_after = "C_back" if ("CLIP" in want and CS() == "R") else ("F_exit" if "FOLD" in want else None)
        if "CLIP" in want and RPIN():
            r_after = "R_press"
        hs = [SP.Raw(_Step("R_home", JH.JointHome("R", T=2.2, trunk=False, retreat="up", scene=("chip_bag", "clip")), lane="R", after=r_after))]
        if "CLIP" in want and CS() == "L":
            hs.append(SP.Raw(_Step("L_home", JH.JointHome("L", T=2.2, trunk=False, retreat="up", scene=("chip_bag", "clip")), lane="L", after="C_back")))
        else:
            hs.append(SP.Home("L_home", "L", T=1.8, after=SP.FIRST))
        out.append(SP.Stage("HOME", hs))   # a plain joint home cut through the table (crash)
    return out


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))


FH.dump_log_hook(Policy)
