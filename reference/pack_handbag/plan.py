"""DEFAULT (2026-11-24) = what the official run does now (80.32, E1-E9): R unzips (L flat on the
end wall) and lifts the lid; L pinches the key fob 4 mm behind its mid-plane (PH_KDY), draws it off the peg (keys_draw,
its own path), carries it over the opening clear of the upright lid and lets go there (last hand contact ~0.1 s after
keys_open, ring over the opening ~8 cm above the rim: the folded little finger rests on the rim, the hand cannot go
lower); L rakes the phone to the table edge, pinches it and puts it in; R puts the wallet in; R's hooked fingertips bring
the lid from 120 deg past the vertical (to 70 deg, measured), lift off, come down behind it and follow it shut (the lid
does not fall by itself: hinge frictionloss); the bag still rocks ~7 deg (0 s above 15 deg) when the little finger
meets the lid's front edge; R's index pushes the slider shut with L on the lid; both hands home.
KNOWN WEAK: the zip only closes from the lid-touch pose at the default radius (PH_LC2RB 0.03); with the touch nearer the
front edge (0.015 / 0) the lid shut is clean (4 deg) but the index lands on the lid and the zip fails (dev runs).
PH_OLD=1 = the earlier chain; the older notes below are history.

11-24: DEFAULT = stage Z, order keys (L) -> phone (L) -> wallet (R, held lean) -> lid shut -> zip (full official 56.23,
E1-E6). The wallet hand hooks the lid shut on its way out, so E7 / E8 do not fire.

pack_handbag reference plan (2026-11-24). IN DEVELOPMENT (stage env PH_STAGE).

Roles: R = the zipper's pull tab (unzip right -> left, zip left -> right), the lid (lift by its tab, shut), the wallet;
       L = steadies the bag (finger pads on the lid's left-back part, the wrist to the bag's left: the R hand ends the
           unzip in front of the bag's left half), the keys (fob pinched across its width, lifted off the peg, drawn
           toward the person, let go over the opening), the phone.
Stages (PH_STAGE): "ik" = the plan-time table (marks only, no motion); "A0" = unzip + steady; "A" = + lid lift;
"K" = + keys (L); later stages NOT WRITTEN.
STATE (2026-11-24): stage A = 21.2 from the official start, E1 + E2: R pinches the
pull with a TIP pinch (PinchShape tip=True) and slides it 220 -> 28 mm while L lies flat on the bag's LEFT end wall (the
pull pushes the bag into that palm: bag moves 2 mm); R then lifts the lid by an ARC (lid_arc_steps: index tip under the
tab, palm rolled 60 deg up, the tips follow the lid's underside round the hinge without the hand turning) to 87 deg,
where it stays. The roles above are superseded where they differ (the steady is on the end wall, not on the lid).
2026-11-24: keys rewritten (key_knots: tip shape, thumb on the fob's right edge, held 16 deg seated lean,
restarted peg solve, hand turned thumb-up over the bag). Stage K = 21.46 / 21.2, E1 + E2 only: the reach is now
clean (no chest load, bag unmoved, gated L home fine) but the pinch closes IN FRONT of the fob (thumb 0 N): pads on the
fob put the thumb's distal link into the board 17.5 mm behind it. NOT RUN: wallet, phone, lid shut, zip back.
Toolkit = pack_lunch_bag's: one blended FH.JointPath through plan-time IK knots per movement, a force-closed pinch
(PinchClose), drawer_door.LeafPush on the lid (Leaf constants derived from the bag's builder constants, plan-local).
Every pose comes from the scene constants and IK on ctx.kin; nothing is read from the simulator beyond obs and ctx.scene.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("PH_LIBROOT") or str(Path(__file__).resolve().parents[1]))
from _lib import drawer_door as dd  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import squeeze as SQ, slidepick as SP, edgepinch as EP, flatpick as FK  # noqa: E402
from _lib import seatlean as SL, retrace as RT  # noqa: E402
from _lib.softhome import SoftHome  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home, write, commanded, grip_effort  # noqa: E402

# (2026-11-24): the fixed chain is the default (PH_OLD=1 = the earlier chain, 79.85, hand taps on the trunk, keys thrown):
#   soft homes (softhome.SoftHome) for R_home1 / L_home1 / the phone hand's home; the keys pinch waits for R_home1 and
#   carries the keys in; the rake may lead the far face by 20 mm (8 mm stalled: the hooked fingers give way ~13 mm);
#   the phone's carry starts forward-and-up (the straight rise ran L_shoulder_abd into its limit and the Jacobian
#   flailed the shoulder at 300 deg/s: the phone was thrown).
if os.environ.get("PH_OLD", "0") != "1":
    for _k, _v in {"PH_RH1": "soft", "PH_LH1": "soft", "PH_PHH": "soft", "PH_KWAIT": "1", "PH_KT": "3.6", "PH_KOY": "0.015",
                   # keys held to the let-go (deeper pinch, draw off the peg as its own path, carry clear of the lid);
                   # lid brought past the vertical by the fingertips, then followed down and only touched when shut
                   "PH_KSPLIT": "1", "PH_KOZ": "0.13", "PH_KIN": "0.045", "PH_KBACK": "-0.07,0.035,0.115",
                   "PH_LC2ROT": "0.5", "PH_LC2FALL": "70", "PH_LC2P": "-0.02",
                   "PH_KOX": "-0.07", "PH_KDY": "0.004", "PH_RLEAD": "0.02", "PH_RLOST": "0.035", "PH_WP1": "(0.3,0.12,0.06)"}.items():
        os.environ.setdefault(_k, _v)
STAGE = os.environ.get("PH_STAGE", "Z")
E = lambda k, d: float(os.environ.get(k, d))      # dev overrides (defaults are the chosen values)

F_PULL = E("PH_FPULL", 4.0)          # N: pinch force on the pull tab (the slider runs at 2 N: feasibility.md)
PULL_W = 0.012                       # m: the pull tab's width along x (builder: half 0.006)
TILT_PULL = tuple(float(v) for v in os.environ.get("PH_TILTS", "45,40").split(","))  #      # deg: the pinching fingers tilted down from horizontal
Q_OPEN_END = E("PH_QO", 0.025)   # was 0.010;                  # m: slider target near its open end (E1 needs <= 44 mm)
Q_CLOSED_END = 0.216                 # m: slider target near its closed end (E8 needs >= 205 mm; the stop is at 220)
T_SLIDE = E("PH_TSLIDE", 2.2)        # s: one 21 cm pull (a person: ~1-2 s)
LID_OPEN = math.radians(E("PH_LID", 85.0))    # the lid stays open by itself from ~70 deg (hinge frictionloss 0.01 N m vs
                                              # 0.05 kg x 0.058 m x cos q); 85 deg leaves its edge within reach for the shut
LID_ROT = E("PH_LIDROT", 1.0)        # the lifting hand turns with the lid (at 0.5 the tips lost the tab at 33 deg)
STEADY_LOC = (E("PH_SX", -0.105), E("PH_SY", 0.055))   # bag-local x, y of the steadying finger pads on the lid's top
STEADY_HEAD = E("PH_SH", 30.0)       # deg: the steadying fingers' heading from the bag's +y toward +x (wrist to the left)
STEADY = os.environ.get("PH_STEADY", "wall")   # "wall" | "lid" (pads on the lid's top)
ZS = os.environ.get("PH_ZSIDE", "R")            # the zipper hand (the other steadies, lifts and shuts the lid)
OS = "R" if ZS == "L" else "L"
STEADY_PUSH = 0.005                  # m: the pads commanded this far into the lid (a light press through the servos)
KEY_DZ = -0.042                      # m: pinch height on the fob below the ring's centre (fob spans -13 .. -58 mm)
KEY_W = 0.034                        # m: width there (fob 30 mm, the two keys' edges +-17.5 mm)
KEY_TILTS = (25.0, 10.0, 40.0)       # deg: the pinching fingers point forward (+y) and this far down
KEY_SQ = E("PH_KSQ", 0.0)            # m: the pinch commanded this far inside the aperture at which it touched
KEY_LIFT = E("PH_KLIFT", 0.012)                     # m: the ring rises this far (clears the lip from ~7 mm; its bottom meets the peg at 17.6)
KEY_DRAW = 0.065                     # m: then toward the person (the peg is 35 mm long)
KEY_OVER = (E("PH_KOX", -0.05), E("PH_KOY", 0.0), E("PH_KOZ", 0.115))   # bag-local x, y and height of the ring centre over the rim at the let-go (the
                                     # keys' lowest point is 72 mm below it: 23 mm over the rim; reading 4 allows 50)
KEY_EFF = E("PH_KEFF", 0.0)          # thumb / index grip effort from the keys' close to the let-go (0 = inherit, 0.1 after Home)
F_KEYS = 1.2                         # N: pinch force on the 25 g keys (0.25 N weight; a light precision pinch)

LIFT_Q = {"index_mcp_flex": 0.15, "index_curl": 0.2, "middle_mcp_flex": 0.15, "middle_curl": 0.2,
          "ring_mcp_flex": 0.9, "ring_curl": 1.2, "little_mcp_flex": 0.9, "little_curl": 1.2, "index_mcp_abd": 0.0,
          "thumb_cmc_flex": 0.1, "thumb_cmc_abd": 0.6, "thumb_cmc_opp": 0.4, "thumb_mcp_flex": 0.15,
          "thumb_ip_flex": 0.15}   # toys_in_lidded_bin's lid lift: index + middle straight, tips under the tab
FLAT_Q = {"index_mcp_flex": 0.1, "index_curl": 0.15, "middle_mcp_flex": 0.1, "middle_curl": 0.15,
          "ring_mcp_flex": 0.1, "ring_curl": 0.15, "little_mcp_flex": 0.1, "little_curl": 0.15, "index_mcp_abd": 0.0,
          "thumb_cmc_flex": 0.1, "thumb_cmc_abd": 0.2, "thumb_cmc_opp": 0.1, "thumb_mcp_flex": 0.1,
          "thumb_ip_flex": 0.1}    # a relaxed flat hand (steadying fingers; at abd 0.5 only the thumb touched the lid)


def hq(side, q):
    return {f"{side}_{k}": float(v) for k, v in q.items()}


def st(c, name):
    return c.blackboard.get("steps", {}).get(name)


def over(c, name):
    return st(c, name) in ("done", "failed", "skipped")


# ---- the bag's geometry from its constants -------------------------------------------------------------------------
def G(ctx):
    b = ctx.info["constants"]["objects"]["bag"]
    W, D, H = (float(v) for v in b["inner"])
    t = float(b["wall"])
    g = dict(W=W, D=D, H=H, t=t, zt=t + H, ox=W + 2 * t, oy=D + 2 * t, tab_x=float(b["tab_x_local"]),
             travel=float(b["joints"]["slider"]["travel"]))
    g["x_open"] = g["tab_x"] - g["travel"]
    return g


def bagF(ctx):
    o = ctx.scene.obj("bag")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def bw(ctx, loc):
    p, R = bagF(ctx)
    return p + R @ np.asarray(loc, float)


def leaf_consts(ctx):
    """drawer_door Leaf constants for the lid and the slider, from the bag's pose and builder geometry."""
    g, (p, R) = G(ctx), bagF(ctx)
    objs = ctx.info["constants"]["objects"]
    objs["bag_lid"] = {"joint": {"type": "hinge", "axis_world": (R @ [-1.0, 0, 0]).tolist(),
                                 "pivot_world": (p + R @ [0.0, g["oy"] / 2, g["zt"]]).tolist(),
                                 "range": [0.0, math.radians(120.0)]}}
    objs["bag_slider"] = {"joint": {"type": "slide", "axis_world": (R @ [1.0, 0, 0]).tolist(),
                                    "range": [0.0, g["travel"]]}}


def pull_c(ctx, q):
    """World centre of the pull tab with the slider at q (m, 0 open)."""
    g = G(ctx)
    return bw(ctx, [g["x_open"] + q, -g["oy"] / 2 - 0.010, g["zt"] - 0.030])


def ko(ctx, side, extra=()):
    return FH.keep_outs(ctx, side, boxes=extra)


def bag_box_arm(ctx):
    """The closed bag as a box for the upper arm and forearm only (the hand works on it)."""
    g, (p, R) = G(ctx), bagF(ctx)
    return [(p + R @ [0, 0, (g["zt"] + g["t"]) / 2], [g["ox"] / 2, g["oy"] / 2, (g["zt"] + g["t"]) / 2],
             ("upper", "forearm"), 0.01, "bag_arm")]


def lap_via(ctx, side, P):
    """A knot behind the table's near edge for a hand that starts on the lap (as the library's Reach does)."""
    from hoigenbench.skills.motion import _exp, _rotvec
    from hoigenbench.skills.reach import Reach
    W0 = ctx.kin.wrist(side)
    tz = float(ctx.scene.table_z)
    if W0.p[2] >= tz + 0.03:
        return None
    edge = float(Reach._edge_y(ctx))
    pv = np.array([W0.p[0] + 0.35 * (P.p[0] - W0.p[0]), min(W0.p[1], edge - 0.12), max(tz + 0.11, P.p[2] - 0.01)])
    return Pose(pv, _exp(0.5 * _rotvec(P.R @ W0.R.T)) @ W0.R)


REC = {"R": RT.Retrace("R"), "L": RT.Retrace("L"), "L2": RT.Retrace("L")}    # the ways in, for the homes
REST = {}                            # the arms' rest command at the plan's build (a fixed IK seed: warm starts from the
#   lid-shut pose sent the zip reach to a branch 4-16 cm short in dev runs)


def ik_knots(side, poses_fn, hands, extra_ko=None, via=True, tag="", trunk=False, restart=False, nokeep=False, rest=False):
    """knots_fn for FH.JointPath: warm-started IK of wrist poses (with hand postures) from the current command."""
    def f(ctx):
        poses = list(poses_fn(ctx))
        hs = hands(ctx) if callable(hands) else hands
        hs = list(hs) if isinstance(hs, (list, tuple)) else [hs] * len(poses)
        if via:
            v = lap_via(ctx, side, poses[0])
            if v is not None:
                poses, hs = [v] + poses, [hs[0]] + hs
        k = () if nokeep else ko(ctx, side, extra_ko(ctx) if extra_ko else ())
        seed = None
        if restart:      # a pose far (in joint space) from the current one: the last pose by a restarted solve, then
            sN = FH.solve(ctx, side, poses[-1], hs[-1], k, iters=300, trunk=trunk, restarts=True)   # the chain BACKWARD
            rev = FH.chain(ctx, side, poses[::-1], hs[::-1], k, seed=FH.arm_q(sN, side, hs[-1]), iters=150, trunk=trunk)
            out = rev[::-1]
        elif rest:       # from the rest posture's seed: the first pose by a restarted solve, then forward
            s0 = FH.solve(ctx, side, poses[0], hs[0], k, seed=dict(REST[side]), iters=300, trunk=trunk, restarts=True)
            out = [(FH.arm_q(s0, side, hs[0]), s0)] + FH.chain(ctx, side, poses[1:], hs[1:], k, seed=FH.arm_q(s0, side, hs[0]), iters=150, trunk=trunk)
        else:
            out = FH.chain(ctx, side, poses, hs, k, iters=150, trunk=trunk)
        ctx.mark(skill="ik", tag=tag, side=side, err_mm=[round(float(s.pos_err_m) * 1e3, 1) for _, s in out],
                 ok=[int(s.ok) for _, s in out])
        return [q for q, _ in out]
    return f


TUCK = (E("PH_TMCP", -0.25), E("PH_TCURL", 0.05))   # rad: middle / ring / little held straight and a little raised during the
#   tip pinches (they pass over the slider and the lid). Tucked (PinchShape's own posture) or folded into the palm
#   (1.45 / 1.7) the ring finger's middle phalanx sat on the slider's top (44 mm over the tab, 10-12 N) and
#   pushed the slider 35-40 mm before the pinch closed; straight: no contact at the reach's end


TIP = os.environ.get("PH_TIP", "1") == "1"     # PinchShape tip=True: the thumb pad opposes the INDEX pad alone. (Offline
#   probe): the default shape centres the pinch between the thumb and the index-middle MEAN, so
#   with the middle finger held straight the index pad sat at the tab's centre line 9 mm in front of it (an earlier miss);
#   tip: pads at x -6 / +6 mm of the tab, both ends of the track IK <= 0.9 mm for either hand at tilt 40-45


def pshape(ctx, side):
    return PP.PinchShape.of(ctx, side, tip=True) if TIP else PP.PinchShape.of(ctx, side)


def pinch_q(ctx, side, ap):
    """Thumb - index pinch posture at aperture ap, the other three fingers folded into the palm."""
    q = dict(pshape(ctx, side).q(ap, 1))
    if os.environ.get("PH_NOTUCK", "0") != "1":
        for f in ("middle", "ring", "little"):
            q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"] = TUCK
    return q


# ---- skills --------------------------------------------------------------------------------------------------------
class PinchClose(Skill):
    """Close a PinchShape aperture (hand lane only) from w_open at v until the hand presses the part(s) with f_set N
    (thumb AND a finger touching), then hold it; the reached aperture goes to blackboard[key]."""
    name = "pinch_close"

    def __init__(self, side, parts, w, key, f_set=4.0, v=0.05, fingers=1, w_min=None, timeout_s=3.0, qfn=None,
                 effort=None):
        self.effort = effort
        self.qfn = qfn or pinch_q
        self.side, self.parts, self.w, self.key, self.f_set, self.v, self.nf = side, tuple(parts), w, key, f_set, v, fingers
        self.w_min = w_min
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.shape = PP.PinchShape.of(ctx, self.side)
        self.ap = float(self.w)
        self.t0, self.t_ok = ctx.t, None

    def step(self, ctx):
        grip_effort(ctx, self.side, self.effort, ("thumb", "index"))
        th = FH.link_force(ctx, self.side, self.parts, finger="thumb")
        F = FH.link_force(ctx, self.side, self.parts)
        if F < self.f_set or th < 0.2 or F - th < 0.2:
            self.ap = max(self.ap - self.v * ctx.dt, self.w_min if self.w_min is not None else 0.004)
            self.t_ok = None
        elif self.t_ok is None:
            self.t_ok = ctx.t
        write(ctx, self.qfn(ctx, self.side, self.ap))
        ctx.blackboard[self.key] = self.ap
        if self.t_ok is not None and ctx.t - self.t_ok > 0.15:
            ctx.mark(skill=self.name, event="closed", ap_mm=round(self.ap * 1e3, 1), F=round(F, 2), thumb=round(th, 2))
            return Status.DONE
        if ctx.t - self.t0 > self.timeout_s - 0.1:
            ctx.mark(skill=self.name, event="timeout", ap_mm=round(self.ap * 1e3, 1), F=round(F, 2), thumb=round(th, 2))
            return Status.DONE
        return Status.RUNNING


class PinchOpen(Skill):
    """Open the pinch from blackboard[key] to w_open in T s (minimum jerk; hand lane only)."""
    name = "pinch_open"

    def __init__(self, side, key, w_open, T=0.4, fingers=1, qfn=None):
        self.qfn = qfn or pinch_q
        self.side, self.key, self.w1, self.T, self.nf = side, key, w_open, T, fingers
        self.claims = (f"{side}_hand",)
        self.timeout_s = T + 2.0

    def start(self, ctx):
        self.shape = PP.PinchShape.of(ctx, self.side)
        self.w0 = float(ctx.blackboard.get(self.key, self.w1))
        self.t0 = ctx.t

    def step(self, ctx):
        u = min(1.0, (ctx.t - self.t0) / self.T)
        u = u * u * u * (10 - 15 * u + 6 * u * u)
        write(ctx, self.qfn(ctx, self.side, self.w0 + u * (self.w1 - self.w0)))
        return Status.DONE if ctx.t - self.t0 >= self.T + 0.1 else Status.RUNNING


def pull_frames(ctx, side, q, w):
    """Pinch candidates on the pull tab at slider q: (wrist pose, tilt, sign) for the pinch axis along +-x."""
    shape = pshape(ctx, side)
    p, R = bagF(ctx)
    c = pull_c(ctx, q) + R @ np.array([0.0, E("PH_PCY", -0.005), E("PH_PCZ", -0.006)])   # pads 5 mm in front of the tab's mid-plane: the thumb's distal link is then
    #   0.4 mm into the front wall at tilt 45 (plan-time probe; at -3 mm 2.4 mm; at -1 mm the thumb pressed the wall with 14 N)
    out = []
    for tl in TILT_PULL:
        a = R @ np.array([0.0, math.cos(math.radians(tl)), -math.sin(math.radians(tl))])
        for sg in (1.0, -1.0):
            out.append((PP._wrist_pose(shape, w, c, sg * R[:, 0], a), tl, sg))
    return out


def choose_pull(ctx, side, w):
    """The pinch candidate (tilt, sign) whose closed-end and open-end poses both solve best."""
    g = G(ctx)
    best = None
    k = ko(ctx, side, bag_box_arm(ctx))
    for (P0, tl, sg), (P1, _, _) in zip(pull_frames(ctx, side, g["travel"], w), pull_frames(ctx, side, Q_OPEN_END, w)):
        out = FH.chain(ctx, side, [P0, P1], [pinch_q(ctx, side, w + 0.03)] * 2, k, iters=120)
        e = max(float(s.pos_err_m) for _, s in out)
        if best is None or e < best[0]:
            best = (e, tl, sg)
    ctx.blackboard[f"pull_{side}"] = best[1:]
    ctx.mark(skill="choose_pull", err_mm=round(best[0] * 1e3, 1), tilt=best[1], sign=best[2])
    return best[1:]


def pull_pose(ctx, side, q, w):
    tl, sg = ctx.blackboard.get(f"pull_{side}") or choose_pull(ctx, side, w)
    for P, t2, s2 in pull_frames(ctx, side, q, w):
        if t2 == tl and s2 == sg:
            return P


def steady_poses(ctx, side, head=None, loc=None):
    """Finger pads (index-middle-ring) on the lid's top at STEADY_LOC, fingers heading STEADY_HEAD from +y toward the
    midline, palm down: [pre (4 cm above), contact (STEADY_PUSH into the lid)]."""
    g, (p, R) = G(ctx), bagF(ctx)
    pf = dd.pad_frame(ctx, side, hq(side, FLAT_Q), fingers=("Index", "Middle", "Ring"))
    x, y = loc or STEADY_LOC
    sgn = 1.0 if side == "L" else -1.0
    c = bw(ctx, [sgn * abs(x) * (-1.0), y, g["zt"] + g["t"]])
    h = math.radians(STEADY_HEAD if head is None else head)
    f = R @ np.array([sgn * math.sin(h), math.cos(h), 0.0])
    d = -R[:, 2]
    P1, P2 = dd.pad_pose(pf, c, d, f, 0.04), dd.pad_pose(pf, c, d, f, -STEADY_PUSH)
    # straight from the lap the middle fingertip met the lid's front edge (20 N) and tipped the bag over backward
    # (it tips at ~1.4 N at its top): the hand first comes over the lid from the front and above, then settles down
    return [Pose(P1.p - 0.08 * f + np.array([0.0, 0.0, 0.05]), P1.R), P1, P2]


def steady_poses2(ctx, side):
    """steady_poses for a LEANING trunk (the lap via behind the table edge is then at the chest: IK 130 mm out and
    the hand swept into the key hook): the hand first rises OUTSIDE the thigh to table height, then goes on as before."""
    from hoigenbench.skills.motion import _exp, _rotvec
    from hoigenbench.skills.reach import Reach
    Ps = steady_poses(ctx, side)
    if os.environ.get("PH_ZSVIA", "out") == "none":
        return Ps
    W0 = ctx.kin.wrist(side)
    sgn = -1.0 if side == "L" else 1.0
    pv = np.array([sgn * E("PH_ZSVX", 0.34), float(Reach._edge_y(ctx)) + E("PH_ZSVY", -0.17), float(ctx.scene.table_z) + E("PH_ZSVZ", 0.13)])
    return [Pose(pv, _exp(E("PH_ZSVR", 1.0) * _rotvec(Ps[0].R @ W0.R.T)) @ W0.R)] + Ps


WALL_LOC = (E("PH_WY", 0.005), E("PH_WZ", -0.055))   # bag-local y and height below the rim of the pads on the end wall
WALL_PUSH = E("PH_WPUSH", 0.0)     # m: the pads commanded this far into the wall (a light press)


def wall_poses(ctx, side):
    """The steadying hand flat on the bag's END wall on its own side (palm toward the bag, fingers forward, thumb up):
    [beside the wall and nearer the person, beside the pads' spot (3 cm off), contact]. Finger pads on the lid's
    top put this hand's palm over the other hand's pinching fingers at the track's end on its side (wrists 84-108 mm
    apart; earlier slide knots ended 25-45 mm short there), and a wrist-to-the-side heading needs a 16 deg lean."""
    g, (p, R) = G(ctx), bagF(ctx)
    pf = dd.pad_frame(ctx, side, hq(side, FLAT_Q), fingers=("Index", "Middle", "Ring"))
    sgn = 1.0 if side == "R" else -1.0
    c = bw(ctx, [sgn * g["ox"] / 2, WALL_LOC[0], g["zt"] + WALL_LOC[1]])
    d = -sgn * R[:, 0]
    f = unit3(R[:, 1] + E("PH_WUP", 0.25) * R[:, 2])
    P1, P2 = dd.pad_pose(pf, c, d, f, 0.03), dd.pad_pose(pf, c, d, f, -WALL_PUSH)
    return [Pose(P1.p - 0.07 * R[:, 1] - 0.02 * d, P1.R), P1, P2]


def unit3(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def zip_steps(side, other, q_from, q_to, tag, after, after_other, steady=True, keep=False, steady_until=None, steady_mode=None,
              rec=None, rec_other=None, lean_via=False):
    """Pinch the pull at q_from, slide it to q_to (one blended path), open, back off (keep=True: stay pinched, the
    caller lets go later with zip_release); the other hand flat on its end wall (C1) from before the pinch closes
    until the slide is over."""
    shape_q = lambda c, ap: pinch_q(c, side, ap)
    w_open = PULL_W + 0.035
    key = f"{tag}_ap"
    n = 7

    def reach_poses(c):
        P = pull_pose(c, side, q_from, PULL_W)
        p, R = bagF(c)
        return [Pose(P.p - 0.05 * R[:, 1] + np.array([0, 0, 0.02]), P.R), P]

    def slide_poses(c):
        return [pull_pose(c, side, q_from + (q_to - q_from) * i / (n - 1), PULL_W) for i in range(1, n)]

    def back_poses(c):
        P = pull_pose(c, side, q_to, PULL_W)
        p, R = bagF(c)
        return [Pose(P.p - 0.06 * R[:, 1] + np.array([0, 0, 0.03]), P.R)]

    g_close = lambda c: c.blackboard.get(key, PULL_W)
    steps = [
        Step(f"{tag}_reach", FH.JointPath(side, ik_knots(side, reach_poses, lambda c: [shape_q(c, w_open)] * 2,
                                                         bag_box_arm, tag=tag + "_reach", rest=(tag == "zip")), T=(E("PH_ZTR", 1.8) if tag == "zip" else 1.8), name=tag + "_reach",
                                         gate=rec.gate if rec else None),
             lane=side, after=after, overlap_s=0.2 if after else 0.0),
        Step(f"{tag}_close", PinchClose(side, ("bag_slider",), w_open, key, f_set=F_PULL), lane=side + "_hand",
             after=f"{tag}_reach", when=(lambda c, t=tag: over(c, f"{t}_steady_on")) if steady else None),
        Step(f"{tag}_slide", FH.JointPath(side, ik_knots(side, slide_poses, lambda c: shape_q(c, g_close(c)),
                                                         bag_box_arm, via=False, tag=tag + "_slide"), T=T_SLIDE,
                                          name=tag + "_slide", hold_s=0.5 if tag == "zip" else 0.15), lane=side, after=f"{tag}_close"),
    ]
    if not keep:
        steps.append(Step(f"{tag}_back", FH.JointPath(side, ik_knots(side, back_poses, lambda c: [shape_q(c, w_open)],
                                                                     bag_box_arm, via=False, tag=tag + "_back"), T=0.7,
                                                      name=tag + "_back"), lane=side, after=f"{tag}_slide"))
    if tag == "zip" and os.environ.get("PH_ZSV", "0") == "1":
        steps = zip_servo_steps(steps, side, q_from, q_to, tag, key)
    if steady:
        steps += [
            Step(f"{tag}_steady_on", FH.JointPath(other, ik_knots(other, lambda c: (wall_poses if (steady_mode or STEADY) == 'wall' else steady_poses2 if lean_via else steady_poses)(c, other),
                                                                  hq(other, FLAT_Q), tag=tag + "_steady", via=not lean_via), T=(E("PH_ZTS", 1.7) if tag == "zip" else 2.2),
                                                  name=tag + "_steady_on", gate=rec_other.gate if rec_other else None), lane=other, after=after_other,
                 overlap_s=0.2 if after_other else 0.0),
            Step(f"{tag}_steady", FH.JointPath(other, lambda c: [commanded(c, list(FH.arm_names(c.info, other)))], T=0.2,
                                               hold_s=30.0, timeout_s=40.0, name=tag + "_steady",
                                               until=lambda c, t=tag: over(c, steady_until or f"{t}_slide")),
                 lane=other, after=f"{tag}_steady_on"),
        ]
    return steps


def zip_servo_steps(steps, side, q_from, q_to, tag, key):
    """The closing pull under feedback. The open-loop reach left the pinch 11 mm in front of the tab (thumb on the
    wall, index on the slider's top; no grip): the pinch centre is now put on the MEASURED pull (TipServo, warm-started
    arm-only IK), and the slide runs through the same servo with the measured shortfall carried along."""
    from _lib.tipservo import TipServo
    w_open = PULL_W + 0.035

    class ZipServo(TipServo):
        def __init__(self, *a_, load=False, **k_):
            super().__init__(*a_, **k_)
            self.load = load

        def _go(self, ctx, pose, T):
            sol = FH.solve(ctx, self.side, pose, self.hq, self.ko, restarts=False)
            q = {n: float(v) for n, v in FH.arm_q(sol, self.side, self.hq).items() if n.split("_")[0] not in ("Spine1", "Spine2", "Chest")}
            self.mv = (ctx.t, float(T), PP.commanded(ctx, list(q)), q)
            return sol.pos_err_m

        def _next(self, ctx):
            if self.load and self.i == 0:
                self.bias = np.asarray(ctx.blackboard.get("zip_bias", np.zeros(3)), float)
            super()._next(ctx)

        def step(self, ctx):
            st_ = super().step(ctx)
            ctx.blackboard["zip_bias"] = np.array(self.bias)
            return st_

    def cq(c, q):
        return pull_c(c, q) + bagF(c)[1] @ np.array([0.0, E("PH_PCY", -0.005), E("PH_PCZ", -0.006)])

    def pt_loc(c):
        P = pull_pose(c, side, q_from, PULL_W)
        return np.asarray(P.R, float).T @ (cq(c, q_from) - np.asarray(P.p, float))

    Rw = lambda c: np.asarray(pull_pose(c, side, q_from, PULL_W).R, float)
    q_now = lambda c: float(dd.joint_q(c, "bag_slider"))
    n = 6
    # the fixes are made 25 mm in FRONT of the tab, in free space (on the tab the thumb sticks on the wall and the fixes
    # wind up: bias 46 mm for a 17 mm error); the slide leads the MEASURED slider by ZLEAD until it is home
    wp_on = lambda c: [{"p": cq(c, q_now(c)) - E("PH_ZOFF", 0.025) * bagF(c)[1][:, 1], "R": Rw(c), "T": 0.4, "servo": 2, "Tf": 0.3},
                       {"p": cq(c, q_now(c)), "R": Rw(c), "T": 0.4}]
    lead = lambda c: cq(c, min(q_to + E("PH_ZOVER", 0.004), q_now(c) + E("PH_ZLEAD", 0.035)))
    wp_sl = lambda c: [{"p": lead, "R": Rw(c), "T": E("PH_ZT", 0.3)} for _ in range(14)]
    home = lambda c: q_now(c) >= q_to - 0.003
    out = []
    for s_ in steps:
        if s_.name == f"{tag}_close":
            out.append(Step(f"{tag}_on", ZipServo(side, wp_on, pt_loc, lambda c: pinch_q(c, side, w_open), ko=(), name=f"{tag}_on"), lane=side, after=f"{tag}_reach",
                            when=lambda c, t=tag: over(c, f"{t}_steady_on")))
            out.append(Step(f"{tag}_close", PinchClose(side, ("bag_slider",), w_open, key, f_set=F_PULL), lane=side + "_hand", after=f"{tag}_on"))
        elif s_.name == f"{tag}_slide":
            out.append(Step(f"{tag}_slide", ZipServo(side, wp_sl, pt_loc, lambda c: pinch_q(c, side, c.blackboard.get(key, PULL_W)), ko=(), name=f"{tag}_slide", load=True, until=home),
                            lane=side, after=f"{tag}_close"))
        else:
            out.append(s_)
    return out


def zip_release(side, q_at, tag, after, gate=None):
    """Let go of the pull (held since zip_steps(keep=True)) and back off."""
    key = f"{tag}_ap"
    w_open = PULL_W + 0.035

    def back_poses(c):
        P = pull_pose(c, side, q_at, PULL_W)
        p, R = bagF(c)
        return [Pose(P.p - 0.06 * R[:, 1] + np.array([0, 0, 0.03]), P.R)]

    return [Step(f"{tag}_open", PinchOpen(side, key, w_open, T=0.35), lane=side + "_hand", after=after, when=gate),
            Step(f"{tag}_back", FH.JointPath(side, ik_knots(side, back_poses, lambda c: [pinch_q(c, side, w_open)],
                                                            bag_box_arm, via=False, tag=tag + "_back"), T=0.7,
                                             name=tag + "_back"), lane=side, after=f"{tag}_open")]


def lid_lift_goal(c, side, q):
    """Index + middle tips under the lid's tab: the best-solving of a few finger tilts / palm directions."""
    g, (p, R) = G(c), bagF(c)
    pf = dd.pad_frame(c, side, q, point="tips")
    cc = bw(c, [g["tab_x"], -g["oy"] / 2 - E("PH_TABY", 0.008), g["zt"] - 0.001])
    best = None
    k = ko(c, side, bag_box_arm(c))
    for tl in (20.0, 35.0, 10.0):
        a = math.radians(tl)
        f = math.cos(a) * R[:, 2] + math.sin(a) * R[:, 1]
        for nv in (-math.sin(a) * R[:, 2] + math.cos(a) * R[:, 1], R[:, 0], -R[:, 0]):
            P = dd.pad_pose(pf, cc, R[:, 2], f, 0.015, n_w=nv)
            (qq, s), = FH.chain(c, side, [P], [q], k, iters=120)
            if best is None or s.pos_err_m < best[0]:
                best = (float(s.pos_err_m), P, tl)
    c.mark(skill="lid_goal", err_mm=round(best[0] * 1e3, 1), tilt=best[2])
    return best


def lid_lift_steps(side, after):
    """Index + middle tips under the lid's tab, then LeafPush up along the lid's normal, riding the hinge."""
    q = hq(side, LIFT_Q)

    def goal(c):
        R = bagF(c)[1]
        Pp = lid_lift_goal(c, side, q)[1]
        return [Pose(Pp.p - 0.04 * R[:, 2] - 0.04 * R[:, 1], Pp.R), Pp]

    lid_n = lambda c: dd.Leaf(c, "bag_lid").dir(bagF(c)[1][:, 2], 0.0, dd.joint_q(c, "bag_lid"))
    return [
        Step("lid_reach", FH.JointPath(side, ik_knots(side, goal, q, bag_box_arm, tag="lid_reach"), T=1.3,
                                       name="lid_reach", hold_s=0.2), lane=side, after=after, overlap_s=0.15),
        Step("lid_open", dd.LeafPush(side, "bag_lid", LID_OPEN, lid_n, q, T=E("PH_LIDT", 1.8), parts=("bag_lid",),
                                     rot_frac=LID_ROT, f_set=2.0, retract_dir=(0, -0.8, -0.6),
                                     keep_out_grasp=("bag",)),
             lane=side, after="lid_reach", overlap_s=0.1),
    ]


# ---- the lid by an arc -----------------------------------------------------------------------------------------
ARC_H = 0.007                        # m: half the fingertip's thickness (the tip-end point rides this far under the lid)
ARC_IN = E("PH_ARCIN", 0.003)        # m: the tip commanded this far INTO the lid (the lid needs ~0.6 N at its edge)
ARC_ROLLS = tuple(float(v) for v in os.environ.get("PH_ARCROLL", "60,30").split(","))   # deg: palm up -> thumb up
ARC_Q = (0.0, 12.0, 25.0, 40.0, 55.0, 70.0, 85.0) + tuple(float(v) for v in os.environ.get("PH_ARCX", "").split(",") if v)   # push the lid on toward its 120 deg stop
ARC_HAND = dict(LIFT_Q, middle_mcp_flex=0.3, middle_curl=0.4)   # the index leads (its tip is the reference); the longer
#   middle finger a little bent, so that its tip stays off the front wall under the tab (plan-time probe: straight, 5-6 mm into it)


def lid_arc_poses(c, side, roll, q_deg=ARC_Q, x_off=0.0):
    """Wrist poses that carry the index + middle tips along the lid's underside as it opens: the tips start under the
    lid's tab (10 mm of fingertip under it), follow the circle about the hinge and move ~25 mm in from the edge once
    the lid is clear of the front wall; the fingers point forward (20 -> 5 deg up) the whole way, the palm up (rolled
    `roll` deg toward thumb-up), so the contact goes from the pads (lifting) to the tip ends (pushing the lid back).
    The hand does not turn with the lid: earlier plans lost the tab at 33-50 deg with a hand riding the hinge."""
    g, (p, R) = G(c), bagF(c)
    q = hq(side, ARC_HAND)
    pf = dd.pad_frame(c, side, q, fingers=("Index",), point="tips")
    hinge = bw(c, [g["tab_x"] + x_off, g["oy"] / 2, g["zt"]])
    sgn = -1.0 if side == "R" else 1.0
    out = []
    for qd in q_deg:
        a = math.radians(qd)
        u = min(1.0, max(0.0, (qd - 12.0) / 30.0))
        r = g["oy"] + 0.002 - 0.025 * u
        el = math.radians(20.0 - 15.0 * min(1.0, qd / 70.0))
        e_r = -math.cos(a) * R[:, 1] + math.sin(a) * R[:, 2]
        n_o = math.sin(a) * R[:, 1] + math.cos(a) * R[:, 2]
        f = math.cos(el) * R[:, 1] + math.sin(el) * R[:, 2]
        up = -math.sin(el) * R[:, 1] + math.cos(el) * R[:, 2]
        nw = math.cos(math.radians(roll)) * up + math.sin(math.radians(roll)) * sgn * R[:, 0]
        tip = hinge + r * e_r - (ARC_H * (1.0 - float(f @ n_o)) - ARC_IN) * n_o
        out.append(dd.pad_pose(pf, tip, nw, f, 0.0, n_w=nw))
    return out


def choose_arc(c, side):
    if f"arc_{side}" in c.blackboard:
        return c.blackboard[f"arc_{side}"]
    best = None
    k = ko(c, side)
    q = hq(side, ARC_HAND)
    for roll in ARC_ROLLS:
        Ps = lid_arc_poses(c, side, roll)
        s0 = FH.solve(c, side, Ps[0], q, k, iters=300, restarts=True)
        out = FH.chain(c, side, Ps, [q] * len(Ps), k, seed=FH.arm_q(s0, side, q), iters=150)
        e = max(float(s.pos_err_m) for _, s in out)
        if best is None or e < best[0] - 0.002:
            best = (e, roll)
    c.blackboard[f"arc_{side}"] = best[1]
    c.mark(skill="choose_arc", err_mm=round(best[0] * 1e3, 1), roll=best[1])
    return best[1]


def lid_arc_steps(side, after, gate=None):
    q = hq(side, ARC_HAND)

    def reach(c):
        R = bagF(c)[1]
        P0 = lid_arc_poses(c, side, choose_arc(c, side))[0]
        return [Pose(P0.p - 0.05 * R[:, 1] - 0.03 * R[:, 2], P0.R), Pose(P0.p - 0.012 * R[:, 2], P0.R)]

    arc = lambda c: lid_arc_poses(c, side, choose_arc(c, side))

    def back(c):
        R = bagF(c)[1]
        P1 = arc(c)[-1]
        return [Pose(P1.p - 0.07 * R[:, 1] + 0.02 * R[:, 2], P1.R)]

    return [
        Step("lid_reach", FH.JointPath(side, ik_knots(side, reach, q, tag="lid_reach", restart=True), T=E("PH_LIDTR", 1.4),
                                       name="lid_reach", hold_s=0.1), lane=side, after=after, overlap_s=0.15, when=gate),
        Step("lid_open", FH.JointPath(side, ik_knots(side, arc, q, via=False, tag="lid_open"), T=E("PH_LIDT", 1.8),
                                      name="lid_open", hold_s=0.25), lane=side, after="lid_reach"),
        Step("lid_back", FH.JointPath(side, ik_knots(side, back, q, via=False, tag="lid_back"), T=0.6,
                                      name="lid_back"), lane=side, after="lid_open"),
    ]


# ---- lid shut: fingers hooked over the standing lid's top edge, drawn toward the body and down the lid's arc ----
LIDC_Q = tuple(float(v) for v in os.environ.get("PH_LCQX", "").split(",") if v) + (85.0, 72.0, 55.0, 38.0, 20.0, 6.0, 0.0)
LIDC_X = E("PH_LCX", 0.06)           # m, bag-local x of the finger pads on the lid
LIDC_IN = E("PH_LCIN", 0.006)        # m: pads commanded this far into the lid's outer face


HOOK_Q = dict(FLAT_Q, **{f"{f_}_{j}": v for f_ in ("index", "middle", "ring", "little")
                         for j, v in (("mcp_flex", E("PH_HKM", 0.6)), ("curl", E("PH_HKC", 0.7)))})


def lid_close_poses(c, side, q_deg=LIDC_Q):
    """The hand level-ish (palm down, pitched LCEL down, yawed LCH toward the midline: arm-only IK <= 1 mm), its
    fingers CURLED: the index + middle tip ends go down behind the standing lid's top edge and then follow the lid's
    edge circle toward the body and down, ending pressed on the shut lid."""
    g, (p, R) = G(c), bagF(c)
    q = hq(side, HOOK_Q)
    pf = dd.pad_frame(c, side, q, fingers=("Index", "Middle"), point="tips")
    hinge = bw(c, [LIDC_X, g["oy"] / 2, g["zt"]])
    el = -math.radians(E("PH_LCEL", 20.0))
    f = math.cos(el) * R[:, 1] + math.sin(el) * R[:, 2]
    nn = math.sin(el) * R[:, 1] - math.cos(el) * R[:, 2]                # palmar normal: down and toward the body
    Rh = FH.rot_about(R[:, 2], math.radians(E("PH_LCH", 30.0)) * (1.0 if side == "R" else -1.0))
    f, nn = Rh @ f, Rh @ nn
    out = []
    for qd in q_deg:
        a = math.radians(qd)
        e_r = -math.cos(a) * R[:, 1] + math.sin(a) * R[:, 2]
        n_o = math.sin(a) * R[:, 1] + math.cos(a) * R[:, 2]
        pt = hinge + (g["oy"] - E("PH_LCR", 0.030)) * e_r + (g["t"] + 0.008 - LIDC_IN) * n_o     # the lid is t thick above the hinge plane
        out.append(dd.pad_pose(pf, pt, nn, f, 0.0, n_w=nn))
    return out


def lid_close_knots(c, side):
    """All knots of the lid's shutting, solved ONCE from the rest seed: the arc 85 -> 0 deg forward from a restarted
    solve of its first pose, the approach backward from it. -> (reach knots, shut knots, back knot)."""
    if "lidc_knots" in c.blackboard:
        return c.blackboard["lidc_knots"]
    q = hq(side, HOOK_Q)
    R = bagF(c)[1]
    Ps = lid_close_poses(c, side)
    lt = SL.lean_targets(c, E("PH_LCLEAN", 16.0), base=REST["T"])     # ONE held lean for the whole stroke (free trunk IK gave a
    #   different lean per knot, 8 -> 16 -> 8 deg: the tips rode up over the lid's edge in 3 of 7 runs)
    s0 = FH.solve(c, side, Ps[0], q, (), seed=dict(REST[side], **lt), iters=300, restarts=True, trunk=False)
    q0 = dict(FH.arm_q(s0, side, q), **lt)
    arc = [(q0, s0)] + FH.chain(c, side, Ps[1:], [q] * (len(Ps) - 1), (), seed=q0, iters=150, trunk=False)
    P0, P1 = Ps[0], Ps[-1]
    app = [Pose(P0.p + 0.025 * R[:, 1], P0.R), Pose(P0.p + 0.025 * R[:, 1] + 0.045 * R[:, 2], P0.R), Pose(P0.p - 0.03 * R[:, 1] + 0.08 * R[:, 2], P0.R)]
    rch = FH.chain(c, side, app, [q] * len(app), (), seed=q0, iters=150, trunk=False)[::-1]
    # over the table's edge first, by the hand's own recorded way in to the pull (lap_via's half-turned pose is 88 mm
    # short with the curled hand and sent the upper arm into the chest at 200 N in a dev run)
    pre = [dict(s_, **q) for s_ in REC[side].samples[1:-1:2]]
    bk = FH.chain(c, side, [Pose(P1.p - 0.03 * R[:, 1] + 0.04 * R[:, 2], P1.R)], [q], (), seed=arc[-1][0], iters=150, trunk=False)
    c.mark(skill="ik", tag="lidc", side=side, err_mm=[round(float(s_.pos_err_m) * 1e3, 1) for _, s_ in rch + arc + bk])
    full = lambda k_: dict(REST["T"], **k_)
    rch, arc = [(dict(k_, **lt), s_) for k_, s_ in rch], [(dict(k_, **lt), s_) for k_, s_ in arc]
    c.mark(skill="ik", tag="lidc_trunk", deg={n_: [round(math.degrees(full(k_)[n_]), 1) for k_, _ in rch + arc] for n_ in REST["T"] if n_.endswith("flex")})
    c.mark(skill="ik", tag="lidc_dbg", keys=sorted(q0)[:40], sh=[round(k_.get(f"{side}_shoulder_flex", -9), 2) for k_, _ in rch + arc],
           rest=round(REST[side].get(f"{side}_shoulder_flex", -9), 2))
    c.blackboard["lidc_knots"] = ([full(k) for k in pre] + [full(k) for k, _ in rch], [full(k) for k, _ in arc], [dict(k, **REST["T"]) for k, _ in bk])
    return c.blackboard["lidc_knots"]


def lid_close_steps(side, after, gate=None):
    kn = lambda i: (lambda c: lid_close_knots(c, side)[i])
    cl = (f"{side}_arm", f"{side}_hand", "trunk")
    return [
        Step("lidc_reach", FH.JointPath(side, kn(0), T=E("PH_LCTR", 2.0), name="lidc_reach", hold_s=0.1, claims=cl), lane=side, after=after,
             overlap_s=0.15, when=gate),
        Step("lidc_shut", FH.JointPath(side, kn(1), T=E("PH_LCT", 1.3), name="lidc_shut", hold_s=0.4, claims=cl), lane=side, after="lidc_reach"),
        Step("lidc_back", FH.JointPath(side, kn(2), T=0.7, name="lidc_back", claims=cl), lane=side, after="lidc_shut"),
    ]


LC2 = os.environ.get("PH_LC2", "1") == "1"
LC2_Q = tuple(float(v) for v in os.environ.get("PH_LC2Q", "105,85,60,35,12,0").split(","))


class KinDef(EP.set_key):
    """Set / clear one ctx.kin.solve_defaults entry for a stretch of the plan."""
    def __init__(self, key, name, val):
        super().__init__(key)
        self.dname, self.val = name, val

    def start(self, ctx):
        if self.val is None:
            ctx.kin.solve_defaults.pop(self.dname, None)
        else:
            ctx.kin.solve_defaults[self.dname] = self.val
        ctx.blackboard[self.key] = True


def lid_close_steps2(side, after, push=False):
    """The lid shut from its 120 deg stop, straight from the wallet's let-go (the wallet's seated lean still held):
    TipServo (arm only) takes the curled index + middle tip ends over the lid's top edge, down behind it (fed back on the
    MEASURED tip point) and round the lid's edge circle to shut. The hinge is read from the measured bag pose."""
    from _lib.tipservo import TipServo
    q = lambda c: hq(side, HOOK_Q)

    def pt(c, deg, dy=0.0, dz=0.0, lcr=None):
        g, R = G(c), bagF(c)[1]
        a = math.radians(deg)
        hinge = bw(c, [LIDC_X, g["oy"] / 2, g["zt"]])
        e_r = -math.cos(a) * R[:, 1] + math.sin(a) * R[:, 2]
        n_o = math.sin(a) * R[:, 1] + math.cos(a) * R[:, 2]
        return hinge + (g["oy"] - (E("PH_LCR", 0.030) if lcr is None else lcr)) * e_r + (g["t"] + 0.008 - LIDC_IN) * n_o + dy * R[:, 1] + dz * R[:, 2]

    def P0(c):
        if "lc2_P0" not in c.blackboard:
            c.blackboard["lc2_P0"] = (lid_close_poses(c, side, (90.0,))[0], pt(c, 90.0))
        return c.blackboard["lc2_P0"]

    def pt_loc(c):
        P, p90 = P0(c)
        return np.asarray(P.R, float).T @ (p90 - np.asarray(P.p, float))

    def wps(c):
        Rw = np.asarray(P0(c)[0].R, float)
        a0 = math.degrees(float(dd.joint_q(c, "bag_lid")))
        out = [{"p": pt(c, a0, E("PH_LC2AY", 0.022), E("PH_LC2AZ", 0.06)), "R": Rw, "T": E("PH_LC2TR", 1.3), "servo": 1},
               {"p": pt(c, a0, 0.015, 0.0), "R": Rw, "T": 0.5, "servo": 1}]
        kap, Rb = E("PH_LC2ROT", 0.0), bagF(c)[1]     # the hand turns WITH the lid about the hinge axis (kap = share of the lid's turn below 90 deg)
        Rd = lambda d_: FH.rot_about(Rb[:, 0], math.radians(kap * max(0.0, 90.0 - d_))) @ Rw
        out += [{"p": pt(c, d_), "R": Rd(d_), "T": E("PH_LC2T", 0.3)} for d_ in LC2_Q if d_ < a0 - 5.0]
        if FALL > 0:
            return out
        out += [{"p": pt(c, 0.0, 0.0, -E("PH_LC2P", 0.004)), "R": Rd(0.0), "T": 0.4}]
        return out

    # a push on the top edge of a lid that is still steep goes down the lid into the hinge and shoves the bag's top
    # backward (8 N at 70 deg = 2.6 N at the hinge, 19 cm up: the bag tipped 17-26 deg). So the fingers only bring the lid
    # past the vertical (FALL deg, measured), lift off, let it fall shut under its own weight, and then come down on the
    # shut lid (a vertical touch inside the footprint).
    FALL = E("PH_LC2FALL", 0.0)
    LEFF = E("PH_LC2EFF", 0.0) or None     # finger effort while the hand is on the lid (None = inherited)
    lid_deg = lambda c: math.degrees(float(dd.joint_q(c, "bag_lid")))

    def wps_b(c):
        Rw, Rb = np.asarray(P0(c)[0].R, float), bagF(c)[1]
        kap = E("PH_LC2ROT", 0.0)
        Rd = lambda d_: FH.rot_about(Rb[:, 0], math.radians(kap * max(0.0, 90.0 - d_))) @ Rw
        a0 = min(90.0, lid_deg(c))
        return [{"p": pt(c, a0, E("PH_LC2UY", 0.0), E("PH_LC2UZ", 0.06)), "R": Rd(a0), "T": E("PH_LC2TU", 0.5)},
                {"p": pt(c, 0.0, 0.0, E("PH_LC2HZ", 0.04), lcr=E("PH_LC2RB", 0.030)), "R": Rd(0.0), "T": E("PH_LC2TD", 1.0)},
                {"p": pt(c, 0.0, 0.0, -E("PH_LC2P", 0.004), lcr=E("PH_LC2RB", 0.030)), "R": Rd(0.0), "T": 0.5}] + (
                    [{"p": pt(c, 0.0, 0.0, E("PH_LC2END", 0.0)), "R": Rd(0.0), "T": 0.5}] if E("PH_LC2END", 0.0) > 0 else [])   # off the lid, to where the zip reach starts from

    class Lean2(SL.SeatedLean):          # a further lean on top of the wallet's held one (which sits back from both at the flag)
        def __init__(self, *a_, **k_):
            super().__init__(*a_, **k_)
            self.claims = ()
    return [
        Step("lidc_jc", KinDef("lidc_jc", "joint_cost", ({"shoulder_abd": E("PH_LC2JC", 20.0)} if E("PH_LC2JC", 20.0) > 0 else None)), lane="Rk3", after="wa_wait"),
        Step("lidc_jc_off", KinDef("lidc_jc_off", "joint_cost", None), lane="Rk3", after="lidc_shut"),
        Step("lidc_lean", Lean2(E("PH_LC2LEAN", 19.0), T=0.9, back=False), lane="T2", after="wa_wait"),
    ] + ([Step("lidc_push", TipServo(side, wps, pt_loc, q, ko=(), name="lidc_push", until=lambda c: lid_deg(c) < FALL, effort=LEFF), lane=side, after=after, overlap_s=0.1),
          Step("lidc_shut", TipServo(side, wps_b, pt_loc, q, ko=(), name="lidc_shut", effort=LEFF), lane=side, after="lidc_push")] if FALL > 0 else [
        Step("lidc_shut", TipServo(side, wps, pt_loc, q, ko=((lambda c: FH.keep_outs(c, side, table=False, other_arm=False, cross_body=False)) if os.environ.get("PH_LC2KO", "0") == "1" else ()), name="lidc_shut", effort=LEFF), lane=side, after=after, overlap_s=0.1)]) + (
        [] if push else [
        Step("lidc_flag", EP.set_key("wa_released"), lane="Rf", after="lidc_shut"),
        Step("lidc_back", FH.JointPath(side, lambda c: [commanded(c, [f"{side}_elbow_flex"])], T=E("PH_LC2TB", 1.5), name="lidc_back"), lane=side, after="lidc_shut"),
    ])


Q_ZIP_END = E("PH_QZ", 0.2195)       # m: the closing pull's target (stop at 0.220; E8 / X8 need >= 0.205; the hand lags ~10 mm)

ZPUSH = os.environ.get("PH_ZPUSH", "1") == "1"
ZPLEAN = os.environ.get("PH_ZPLEAN", "1") == "1"     # the zip push with the lid-shut lean still held (else: sit back first)
POINT_Q = dict({f"{f_}_{j}": v for f_ in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3))},
               index_mcp_flex=E("PH_ZPIM", 0.25), index_curl=E("PH_ZPIC", 0.2), index_mcp_abd=0.0, thumb_cmc_flex=0.5,
               thumb_cmc_abd=0.2, thumb_cmc_opp=0.9, thumb_mcp_flex=0.5, thumb_ip_flex=0.5)


def zip_push_steps(side, q_to, after, lean_flag=True, hold_lean=True):
    """The closing zip WITHOUT a pinch: the index (other fingers folded) comes down in front of the bag's front
    face on the open-end side of the slider and pushes it along the zip line to the closed end; the fingertip target
    leads the MEASURED slider (TipServo; reading the slider is sensing). Needs ~2 N (the slider's frictionloss)."""
    from _lib.tipservo import TipServo as _TS

    class TipServo(_TS):                # the measured model offset (45 mm in x with the lean held) is carried from step to step
        def _next(self, ctx):
            if self.i == 0 and self.name != "zip_up":
                self.bias = np.asarray(ctx.blackboard.get("zp_bias", np.zeros(3)), float)
            super()._next(ctx)

        def step(self, ctx):
            st_ = super().step(ctx)
            if self.name != "zip_slide":
                ctx.blackboard["zp_bias"] = np.array(self.bias)
            return st_
    q = lambda c: hq(side, POINT_Q)
    q_now = lambda c: float(dd.joint_q(c, "bag_slider"))
    GAP = E("PH_ZPG", 0.016)            # m: fingertip centre this far on the open-end side of the slider's centre when touching

    def P0(c):
        if "zp_P0" not in c.blackboard:
            R = bagF(c)[1]
            pf = dd.pad_frame(c, side, q(c), fingers=("Index",), point="tips")
            el = -math.radians(E("PH_ZPEL", 45.0))
            f = math.cos(el) * R[:, 1] + math.sin(el) * R[:, 2]
            nn = math.sin(el) * R[:, 1] - math.cos(el) * R[:, 2]
            Rh = FH.rot_about(R[:, 2], math.radians(E("PH_ZPH", 65.0)) * (1.0 if side == "R" else -1.0))
            pt = tip(c, q_now(c), 0.0)
            c.blackboard["zp_P0"] = (dd.pad_pose(pf, pt, Rh @ nn, Rh @ f, 0.0, n_w=Rh @ nn), pt)
        return c.blackboard["zp_P0"]

    def tip(c, qs, dx, dz=0.0):
        g = G(c)
        return bw(c, [g["x_open"] + qs - GAP + dx, -g["oy"] / 2 - E("PH_ZPY", 0.008), g["zt"] - E("PH_ZPZ", 0.014) + dz])

    def pt_loc(c):
        P, pt = P0(c)
        return np.asarray(P.R, float).T @ (pt - np.asarray(P.p, float))

    Rw = lambda c: np.asarray(P0(c)[0].R, float)

    def wp_up(c):                       # off the shut lid and over to the slider's open-end side (the bag may still be tipped by the lid press)
        P0(c)
        R0 = np.array(Rw(c))
        c.blackboard.pop("zp_P0")       # the working frame is taken again once the bag has settled
        return [{"p": tip(c, q_now(c), -0.012, 0.07), "R": R0, "T": E("PH_ZPTR", 1.6), "servo": 1}]

    upright = lambda c: float(bagF(c)[1][2, 2]) > 0.9986 and (hold_lean or over(c, "wa_lean"))
    wp_on = lambda c: [{"p": (lambda c_: tip(c_, q_now(c_), -0.012, 0.06)), "R": Rw(c), "T": 0.5, "servo": 1},
                       {"p": (lambda c_: tip(c_, q_now(c_), -0.012)), "R": Rw(c), "T": 0.7, "servo": 1}]
    lead = lambda c: tip(c, min(q_to + E("PH_ZOVER", 0.004), q_now(c) + E("PH_ZLEAD", 0.05)), 0.0)
    wp_sl = lambda c: [{"p": lead, "R": Rw(c), "T": E("PH_ZT", 0.3)} for _ in range(int(E("PH_ZPN", 16)))]
    home = lambda c: q_now(c) >= q_to - 0.003
    wp_bk = lambda c: [{"p": tip(c, q_now(c), -0.02, 0.0), "R": Rw(c), "T": 0.3},
                       {"p": tip(c, q_now(c), -0.02, 0.06) - 0.03 * bagF(c)[1][:, 1], "R": Rw(c), "T": 0.6}]
    steps = [Step("zip_up", TipServo(side, wp_up, pt_loc, q, ko=(), name="zip_up"), lane=side, after=after, when=lambda c: over(c, "rhythm_off") and over(c, "lidc_jc_off")),
             Step("zip_on", TipServo(side, wp_on, pt_loc, q, ko=(), name="zip_on"), lane=side, after="zip_up", when=upright),
             Step("zip_slide", TipServo(side, wp_sl, pt_loc, q, ko=(), name="zip_slide", until=home), lane=side, after="zip_on",
                  when=lambda c: over(c, "zip_steady_on")),
             Step("zip_back", TipServo(side, wp_bk, pt_loc, q, ko=(), name="zip_back"), lane=side, after="zip_slide")]
    if lean_flag:
        steps.append(Step("lidc_flag", EP.set_key("wa_released"), lane="Rf", after="zip_back" if hold_lean else after))
    return steps


def close_steps(after_r, after_l, gate=None):
    """Lid shut (ZS), zip back (ZS pulls, OS steadies), both hands home. (A seated lean here was tried and dropped: with
    +14 deg every zip knot was 36-46 mm short in a dev run; the lid hand reaches arm-only once it is yawed 30 deg.)"""
    PU = ZPUSH and LC2
    steps = lid_close_steps2(ZS, "wa_out", push=PU) if LC2 else lid_close_steps(ZS, after_r, gate)
    steps.append(Step("cl_L", EP.set_key("cl_L"), lane=OS, after=after_l, when=lambda c: over(c, ("lidc_shut" if ZPLEAN else "wa_lean") if PU else "lidc_back" if LC2 else "lidc_shut")))
    if LC2 and os.environ.get("PH_NORH", "1") == "1":     # the phone's shoulder-rhythm IK default left on made every zip knot 40-55 mm short
        steps.append(Step("rhythm_off", Rhythm("ph_rhythm_off", False), lane="Rk2", after="lidc_shut"))
    zs = zip_steps(ZS, OS, Q_OPEN_END, Q_ZIP_END, "zip", "lidc_back", "cl_L", steady_mode="lid", keep=True, steady_until="zip_back", rec_other=REC["L2"], lean_via=PU and ZPLEAN)
    if PU:
        steps += [s_ for s_ in zs if "steady" in s_.name] + zip_push_steps(ZS, Q_ZIP_END, "lidc_shut", hold_lean=ZPLEAN)
    else:
        steps += zs
        steps += zip_release(ZS, Q_ZIP_END, "zip", "zip_slide")
    # open the pinch BEFORE backing off (the back-off with the
    #   pinch still closing dragged the slider 31 mm back and yawed the bag)   # the end-wall
    #   hold is on the wrong side for the closing pull (the bag yawed 17 deg and was thrown off the table)
    # homes by retrace (the plain Homes went THROUGH the bag: L palm 70 N on the lid, bag tipped over). ZS ends
    # at the pull's closed end = where its unzip reach (recorded) ended; OS goes back the way it came onto the lid.
    steps += [Step(f"{ZS}_home2", FH.JointPath(ZS, REC[ZS].knots(hand_q=hq(ZS, FLAT_Q), skip_last=0), T=E("PH_HT", 2.6), name=f"{ZS}_home2"),
                   lane=ZS, after="zip_back"),
              Step(f"{OS}_home2", FH.JointPath(OS, REC["L2"].knots(hand_q=hq(OS, FLAT_Q)), T=E("PH_HT", 2.6), name=f"{OS}_home2"),
                   lane=OS, after="zip_steady")]
    return steps


# ---- keys (rewritten) ------------------------------------------------------------------------------------------
# findings (offline probes): PinchShape's thumb -> index axis lies 25 deg off the hand's LONG
# axis (wrist frame u = (0.90, 0.10, 0.42): a claw from the palm side, the index pad distal of the thumb pad), so a pinch
# across the fob's width (x) puts the hand's long axis along x. Of the two ways round, thumb on the fob's right edge
# (index reaching round its left edge, forearm pointing forward, wrist extended ~58 deg) solves with a 16 deg seated
# lean (0.1 mm; arm only 54 mm short); the other way round is the elbow-high, thumb-down branch (rejected). An earlier try
# used the default shape with one finger (its frame is skewed by the tucked middle finger) and a free trunk solve.
KEY_DY = E("PH_KDY", -0.002)         # m: pads this far in front of the fob's mid-plane (the board is 17 mm behind it)
KEY_IP = E("PH_KIP", 0.9)            # rad: thumb IP in the key pinch (the pad window ends at 45 deg)
KEY_TILT = E("PH_KTILT", 0.0)        # deg: the palm faces forward and this far down
KEY_LEAN = E("PH_KLEAN", 16.0)       # deg: seated forward lean held from the reach to the draw-off (seatlean split)
KEY_YAW = E("PH_KYAW", -90.0)        # deg about z: the hand (with the keys) turned by this over the bag, so that the
#   fingers point forward and the thumb is up (the keys' attitude over the bag is free)


KEY_IN = E("PH_KIN", 0.11)           # m: the ring is lowered this far into the opening before the let-go (when dropped
#   from 27 mm over the rim the keys fell 20 cm and went THROUGH the 8 mm floor: found under the bag)


def key_pose(ctx, side, ring_c, yaw=0.0):
    shape = pshape(ctx, side)
    tl = math.radians(KEY_TILT)
    Rz = FH.rot_about([0.0, 0.0, 1.0], math.radians(yaw))
    c = np.asarray(ring_c, float) + Rz @ np.array([0.0, KEY_DY, KEY_DZ])
    return PP._wrist_pose(shape, KEY_W, c, Rz @ np.array([-1.0, 0.0, 0.0]), Rz @ np.array([0.0, math.cos(tl), -math.sin(tl)]))


def key_path(ctx):
    """Ring-centre waypoints: on the peg, lifted, drawn off (2), over the bag's left wall, over the opening."""
    g = G(ctx)
    p0 = ctx.blackboard.setdefault("keys_p0", np.asarray(ctx.scene.obj("keys").pos, float).copy())
    over = bw(ctx, [KEY_OVER[0], KEY_OVER[1], g["zt"] + KEY_OVER[2]])
    up = np.array([0.0, 0.0, KEY_LIFT])
    back = np.array([0.0, -1.0, 0.0])
    p3 = p0 + up + KEY_DRAW * back
    wall = np.array([bw(ctx, [-g["ox"] / 2 - 0.02, 0, 0])[0], 0.5 * (p3[1] + over[1]), over[2]])
    return [p0, p0 + up, p0 + up + 0.025 * back + [0, 0, 0.002], p3 + [0, 0, 0.004], wall, over]


def key_hand(ctx, side, ap):
    q = dict(pshape(ctx, side).q(ap, 1))         # the other three fingers folded (straight they would meet the board)
    q[f"{side}_thumb_ip_flex"] = KEY_IP          # the shape's thumb (IP 0.5) reaches 17 mm past its pad into the board
    return q                                     #   (offline kq.py: Thumb3 - board -2.5 mm at 0.5, +8.2 at 1.0; KEY_DY -3 mm)


def key_knots(ctx, side="L"):
    """All key knots, solved once: arm-only IK about a held seated lean (KEY_LEAN at the peg, 0 over the bag); the peg
    pose by a restarted solve, the others chained from it. -> {name: (q incl. trunk, hand-free), ...}, errs."""
    if "key_knots" in ctx.blackboard:
        return ctx.blackboard["key_knots"]
    from _lib import seatlean as SL
    path = key_path(ctx)
    k = ko(ctx, side)
    hand = key_hand(ctx, side, KEY_W + 0.03)
    lt1, lt0 = SL.lean_targets(ctx, KEY_LEAN), SL.lean_targets(ctx, 0.0)
    mix = lambda u: {n: lt0[n] + u * (lt1[n] - lt0[n]) for n in lt1}
    P0 = key_pose(ctx, side, path[0])
    back = np.array([0.0, -1.0, 0.0])
    Pov = key_pose(ctx, side, path[5], KEY_YAW)
    Pbk = Pov                           # the withdraw pose may stay where the earlier chain had it (the phone stage starts from its home)
    if os.environ.get("PH_KBACK", ""):
        _o = [float(v) for v in os.environ["PH_KBACK"].split(",")]
        Pbk = key_pose(ctx, side, bw(ctx, [_o[0], _o[1], G(ctx)["zt"] + _o[2]]), KEY_YAW)
    rows = [("pre", Pose(P0.p + 0.06 * back + [0, 0, 0.01], P0.R), 1.0), ("peg", P0, 1.0),
            ("lift", key_pose(ctx, side, path[1]), 1.0), ("draw1", key_pose(ctx, side, path[2]), 1.0),
            ("draw2", key_pose(ctx, side, path[3]), 0.8), ("wall", key_pose(ctx, side, path[4], 0.6 * KEY_YAW), 0.3),
            ("over", Pov, 0.0), ("back", Pose(Pbk.p + [-0.02, -0.09, 0.04], Pbk.R), 0.0),
            ("in", Pose(Pov.p - [0, 0, KEY_IN], Pov.R), 0.0)]
    s0 = FH.solve(ctx, side, P0, hand, k, seed=mix(1.0), iters=300, trunk=False, restarts=True)
    seed = FH.arm_q(s0, side, hand)
    out, errs = {}, {}
    order = [1, 0, 2, 3, 4, 5, 6, 7, 8]
    for i in order:
        nm, Pq, u = rows[i]
        if i == 2:
            seed = out["peg"]
        if i == 8:
            seed = out["over"]
        sol = FH.solve(ctx, side, Pq, hand, k, seed=dict(seed, **mix(u)), iters=200, trunk=False, restarts=False)
        q = FH.arm_q(sol, side, hand)
        q.update(mix(u))
        out[nm], errs[nm] = q, round(float(sol.pos_err_m) * 1e3, 1)
        seed = q
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="key_knots", err_mm=errs)
    print("KEYKNOTS", errs, flush=True)
    ctx.blackboard["key_knots"] = out
    return out


KSPLIT = os.environ.get("PH_KSPLIT", "0") == "1"


def key_steps(side, after, gate=None, trunk=True):
    w_open = KEY_W + 0.03
    key = "keys_ap"
    hand = lambda c, q, ap: dict(q, **key_hand(c, side, ap))
    g_close = lambda c: c.blackboard.get(key, KEY_W) - KEY_SQ      # squeezed past the touch aperture (a dev run slipped at lift)
    kn = lambda names, ap: (lambda c: [hand(c, key_knots(c, side)[n], ap(c)) for n in names])
    BB = "keys_sq_q"                                               # the finger posture the Squeeze ended at
    kn_sq = lambda names, ap: (lambda c: [dict(q, **c.blackboard.get(BB, {})) for q in kn(names, ap)(c)])
    _dd = E("PH_KSQD", 10.0)
    sq = SQ.Squeeze(side, "keys", ("thumb", "index"), name="keys_sq", target_N=E("PH_KSQN", 10.0), past_max=E("PH_KSQP", 0.6),
                    drift_deg=(_dd if _dd > 0 else None), drift_mm=(E("PH_KSQM", 5.0) if _dd > 0 else None),
                    on_done=lambda k, c: c.blackboard.__setitem__(BB, {j: k.q[j] for d in k.reg.dirs.values() for j in d}))
    cl = (f"{side}_arm", f"{side}_hand", "trunk")
    return [
        Step("keys_reach", FH.JointPath(side, kn(("pre", "peg"), lambda c: w_open), T=E("PH_KTR", 2.0), name="keys_reach",
                                        claims=cl), lane=side, after=after, overlap_s=0.2 if after else 0.0, when=gate),
        Step("keys_close", PinchClose(side, ("keys",), w_open, key, f_set=F_KEYS, v=0.03, qfn=key_hand, effort=KEY_EFF or None),
             lane=side + "_hand", after="keys_reach", when=((lambda c: over(c, "R_home1")) if os.environ.get("PH_KWAIT", "0") == "1" else None)),
        Step("keys_sq", sq, lane=side + "_hand", after="keys_close"),
    ] + ([   # the draw off the peg is its own path (blended with the carry, the corner it cut depended on the carry's knots)
        Step("keys_draw", FH.JointPath(side, kn_sq(("lift", "draw1", "draw2"), g_close), T=E("PH_KT1", 2.2), name="keys_draw",
                                       hold_s=E("PH_KTH", 0.3), claims=cl), lane=side, after="keys_sq")] if KSPLIT else []) + [
        Step("keys_carry", FH.JointPath(side, kn_sq(("wall", "over", "in") if KSPLIT else ("lift", "draw1", "draw2", "wall", "over", "in"), g_close),
                                        T=E("PH_KT", 3.8), name="keys_carry", hold_s=0.2, claims=cl,
                                        efforts={f"{side}_{f}": KEY_EFF for f in ("thumb", "index")} if KEY_EFF else None), lane=side,
             after="keys_draw" if KSPLIT else "keys_sq"),
        Step("keys_open", PinchOpen(side, key, w_open, T=0.4, qfn=key_hand), lane=side + "_hand", after="keys_carry"),
        Step("keys_back", FH.JointPath(side, kn(("over", "back"), lambda c: w_open), T=1.1, name="keys_back", claims=cl),
             lane=side, after="keys_open"),
    ]


# ---- wallet / phone: top pinch across y, carried over the opening PITCHED, let go just above the rim ---------
# The opening is 100 mm front to back: neither the wallet (94 mm) nor the phone (72 mm) fits between the walls with a
# pad on each long edge, so each is turned about the bag's x (far edge down for a negative pitch: the fingers lead, as
# when posting a wallet into a bag) and let go with its lowest point `dz` above the rim (rubric: <= 5 cm; text 4).
ITEM_HOVER = 0.012                   # m: PinchPickPlace's guarded descent runs from hover to hover BELOW its goal when
#   nothing carries the object (f > 2): the goal is put ITEM_HOVER above the let-go pose, so the descent ends there
ITEM = {"wallet": dict(side="R", x=E("PH_WX", 0.05), y=E("PH_WYL", 0.0), pitch=E("PH_WPITCH", 60.0),
                       dz=E("PH_WDZ", 0.02), depth=E("PH_WDEP", 0.008), load=E("PH_WLOAD", 5.0)),
        "phone": dict(side="L", x=E("PH_PX", -0.05), y=E("PH_PYL", 0.0), pitch=E("PH_PPITCH", 60.0),
                      dz=E("PH_PDZ", 0.02), depth=E("PH_PDEP", 0.004), load=E("PH_PLOAD", 5.0))}
ITEM_LEAN = os.environ.get("PH_ILEAN", "")       # "" = arm only; "th" = trunk_hold free; a number = trunk_hold lean deg


def item_goal(name):
    def goal(c):
        it, g, (p, R) = ITEM[name], G(c), bagF(c)
        R0 = np.asarray(c.scene.obj(name).R, float)
        lo, hi = (np.asarray(v, float) for v in c.info["constants"]["objects"][name]["aabb"])
        Rg = FH.rot_about(R[:, 0], math.radians(it["pitch"])) @ R0
        ext_z = float(np.abs(Rg[2]) @ (0.5 * (hi - lo)))
        cen = bw(c, [it["x"], it["y"], g["zt"]])
        cen[2] += it["dz"] + ext_z + ITEM_HOVER
        return Pose(cen - Rg @ (0.5 * (lo + hi)), Rg)
    return PP.frozen(f"{name}_goal", goal)


def item_steps(name, after, gate=None, home_T=1.5):
    """PinchPickPlace of one item + the hand's gated way home. -> steps, last step name."""
    it = ITEM[name]
    side = it["side"]
    th = None
    if ITEM_LEAN == "th":
        th = {"at": "both"}
    elif ITEM_LEAN:
        th = {"at": "both", "lean_deg": float(ITEM_LEAN)}
    sk = PP.PinchPickPlace(side, name, grasp=lambda c: PP.top_pinches(c, name, depth=it["depth"], across=("y",),
                                                                      tilts=(0.0, 20.0)),
                           goal=item_goal(name), hover=ITEM_HOVER, grip_load=it["load"], sync=True, trunk_hold=th,
                           keep_out_kw=dict({"containers": "exact"}, **({"table": False} if os.environ.get("PH_ITABLE") == "0" else {})), apex=E("PH_IAPEX", 0.10), mid_frac=E("PH_IMID", 0.5),
                           timeout_s=16.0)
    return [Step(f"{name}_pp", sk, lane=side, after=after, overlap_s=0.15 if after else 0.0, when=gate),
            Step(f"{side}_home_{name}", Home(side, T=home_T, trunk=th is not None, gate=f"{name}_pp", withdraw="up",
                                             v_max=0.7, a_max=4.0, nom_blend=True,
                                             **({"trunk_ramp": True} if th is not None else {})),
                 lane=side, after=f"{name}_pp", overlap_s=0.1)], f"{side}_home_{name}"


# ---- phone: slidepick, closed-loop carry on the measured centre, tilted let-go ---------------------------------
TILT, ZC, T_OVER = E("PF_TILT", 40.0), E("PF_ZC", 0.04), E("PF_TOVER", 2.6)
UP = np.array([0.0, 0.0, 1.0])


class Rhythm(EP.set_key):
    def __init__(self, key, on=True):
        super().__init__(key)
        self.on = on

    def start(self, ctx):
        ctx.kin.solve_defaults["rhythm"] = self.on
        ctx.blackboard[self.key] = True


def drop_steps(side, obj, pre, after, open_step, dx, zoff, trunk=True, home_gate=None, w_rot=0.5, dy=0.0, lid_push=0.0, lid_nudge=None, T_over=None, wp1=None):
    """A held flat item (pre = step-name prefix) carried over the opening on its MEASURED centre (closed loop), tilted
    far-edge-down about its own centre, let go (open_step = a Skill on the hand lane), hand out and home."""
    c0 = lambda ctx: np.asarray(ctx.scene.obj(obj).pos, float) + np.asarray(ctx.scene.obj(obj).R, float) @ np.array([0, 0, zoff])
    sx = -1.0 if side == "L" else 1.0
    n = lambda k: f"{pre}_{k}"

    def tgt(ctx):
        bag = ctx.scene.obj("bag")
        rim = float(bag.pos[2]) + 0.178
        return np.array([float(bag.pos[0]) + dx, float(bag.pos[1]) + dy + E("PF_DY", 0.0), rim + ZC]), rim

    def wp_up(ctx):
        p, (t, rim) = c0(ctx), tgt(ctx)
        w1 = np.array([p[0], p[1], rim + 0.10])
        if wp1 is not None:                              # forward-and-up first leg (the straight rise ran the shoulder abduction into its limit: the Jacobian flailed)
            w1 = np.array([p[0] + wp1[0] * (t[0] - p[0]), p[1] + wp1[1], rim + wp1[2]])
        return [w1, np.array([0.5 * (p[0] + t[0]), t[1] - 0.10, rim + 0.11])] + ([t + UP * (0.07 + lid_nudge[1]) + np.array([0.0, lid_nudge[0], 0.0])] if lid_nudge else []) + [t + UP * 0.07]   # lid_nudge: the fingers' far side pushes the standing lid a little past upright first

    def wp_in(ctx):
        t, _ = tgt(ctx)
        ctx.mark(skill=n("drop"), c=np.round(c0(ctx), 3).tolist(), tgt=np.round(t, 3).tolist(),
                 up=np.round(np.asarray(ctx.scene.obj(obj).R)[:, 2], 2).tolist())
        return [t]
    turn = (np.array([1.0, 0, 0]), -math.radians(TILT), c0)
    return [Step(n("over"), EP.CartPath(side, wp_up, T=T_over or T_OVER, point=c0, trunk=trunk, hold_s=0.2, name=n("over"), w_rot=w_rot), lane=side, after=after),
            Step(n("in"), EP.CartPath(side, wp_in, T=1.2, point=c0, trunk=trunk, turn=turn, hold_s=0.3, name=n("in"), w_rot=w_rot), lane=side, after=n("over"),
                 when=home_gate),
            Step(n("open"), open_step, lane=side + "k", after=n("in")),
            Step(n("wait"), FH.JointPath(side, lambda c: [commanded(c, [f"{side}_elbow_flex"])], T=0.8, name=n("wait")), lane=side, after=n("open")),
            *([Step(n("lidp"), EP.CartPath(side, lambda c: [np.asarray(c.kin.wrist(side).p, float) + np.array([0.0, lid_push, E("PH_PLIDZ", -0.02)])], T=E("PH_PLIDT", 0.8), trunk=trunk,
                                           name=n("lidp")), lane=side, after=n("wait"))] if lid_push else []),   # the open hand pushes the standing lid back to its stop on its way out
            Step(n("out"), EP.CartPath(side, lambda c: ([np.asarray(c.kin.wrist(side).p, float) + np.array([0.0, 0.0, 0.07])] if os.environ.get("PH_WUP", "0") == "1" else []) + [np.asarray(c.kin.wrist(side).p, float) + np.array([sx * 0.03, -0.10, 0.08 + (0.04 if os.environ.get("PH_WUP", "0") == "1" else 0.0)])], T=0.9, trunk=trunk,
                                       name=n("out")), lane=side, after=n("lidp") if lid_push else n("wait")),
            Step(n("home"), (SoftHome if os.environ.get("PH_PHH", "home") == "soft" else Home)(side, T=1.8, trunk=trunk, gate=n("out"), withdraw="up", v_max=0.7, a_max=4.0, nom_blend=True,
                                 ko_exclude=("bag",), **({"trunk_ramp": True} if trunk else {})), lane=side, after=n("out"), overlap_s=0.1)]


def phone_steps(after):
    _pr = SP.plan_rake                               # the rake tilt is pinned (the scan's 20 deg lost the phone; 40 deg works)
    if os.environ.get("PH_RTILT", "40"):
        SP.plan_rake = lambda *a_, **k_: _pr(*a_, **dict(k_, tilts=(float(os.environ.get("PH_RTILT", "40")),), gap=E("PH_RGAP", 0.006)))
    steps, key = SP.slide_pick_steps("L", "phone", F_goal=10, after=after, hold_s=0.3, lift=E("PF_LIFT", 0.13), rake_kw=dict(gap=E("PH_RKGAP", 0.008), lead=E("PH_RLEAD", 0.008), lost=E("PH_RLOST", 0.012), v=E("PH_RV", 0.08), down_tol=E("PH_RDT", 0.008)), over=(E("PH_OVER", 0.0) or None), pinch_kw=eval(os.environ.get("PH_PKW", "{}")))
    steps = [s for s in steps if not s.name.endswith("_carry")]
    return steps + drop_steps("L", "phone", "ph", "L_lift", EP.set_key(key + "_fp_open"), E("PF_DX", -0.02), 0.004, lid_push=E("PH_PLID", 0.0), wp1=(eval(os.environ.get("PH_WP1", "None")))) , key


def _no_home(fn):       # (LC2): the wallet hand goes straight on to the lid: no trip home in between
    return (lambda *a_, **k_: [s_ for s_ in fn(*a_, **k_) if s_.name != "wa_home"]) if LC2 else fn


def wallet_steps(after, trunk=False):
    """Side tip pinch across the wallet's 94 mm (flatpick: no slide), lift, then drop_steps."""
    steps, key = FK.side_pinch_steps("R", "wallet", after=after, lift=E("PF_WLIFT", 0.10), hold_s=0.3, trunk=trunk, target_N=E("PF_WN", 12.0), lean_deg=E("PF_WLEAN", 5.0), clear=E("PF_WCLEAR", 0.005))
    steps = [s for s in steps if not s.name.endswith("_carry")]

    def q_open(c):
        sh = c.blackboard[key]["shape"]
        return sh.q(sh.w + sh.open_m)
    # wa_in stalled 7-10 cm high with NO contact: at the 8 deg rest lean the arm is straight (elbow 4 deg, limit -3)
    # over the opening. A held seated lean (own trunk lane) bends the elbow; the CartPaths run arm-only on top of it.
    fl = lambda c: bool(c.blackboard.get("wa_released"))
    lean = [Step("wa_lean", SL.SeatedLean(E("PF_WLEAND", 14.0), T=1.6, until=fl, back=True, T_back=1.4), lane="T", after=key + "_lift"),
            Step("wa_flag", EP.set_key("wa_flag_" if LC2 else "wa_released"), lane="Rf", after="wa_out")]
    return steps + lean + _no_home(drop_steps)("R", "wallet", "wa", key + "_lift", FK.LazyHandTo("R", q_open, T=0.4, name="wa_open"), E("PF_WDX", 0.06), 0.0099,
                              trunk=os.environ.get("PF_WTR", "0") == "1", w_rot=E("PF_WROT", 0.5), dy=E("PF_WDY", -0.025), lid_nudge=((E("PH_NDY", 0.045), E("PH_NDZ", -0.03)) if E("PH_NDY", 0.045) else None), T_over=E("PH_WTOVER", 3.2)), key


# ---- the plan-time table ---------------------------------------------------------------------------------------------
def ik_table(ctx):
    """Plan-time check of every stage from the official start: IK error (mm), ok, min arm joint margin (deg)."""
    from hoigenbench.skills.executor import Plan as _P
    g, (p, R) = G(ctx), bagF(ctx)
    rows = []

    def row(tag, side, P, hand, boxes=(), trunk=False):
        s = FH.solve(ctx, side, P, hand, ko(ctx, side, boxes), iters=300, trunk=trunk)
        mg = getattr(s, "margins", None) or {}
        am = [v for k_, v in mg.items() if k_.startswith(side + "_") and k_.split("_")[1] in ("shoulder", "elbow", "wrist", "forearm")]
        lean = {k_: round(math.degrees(v), 1) for k_, v in s.targets.items() if "spine" in k_.lower() or "trunk" in k_.lower()
                or "chest" in k_.lower()} if trunk else {}
        rows.append((tag, side, int(trunk), round(float(s.pos_err_m) * 1e3, 1), int(s.ok),
                     round(min(am), 1) if am else None, lean))

    shR, shL = PP.PinchShape.of(ctx, "R"), PP.PinchShape.of(ctx, "L")
    for sd, sh in (("R", shR), ("L", shL)):
        for q_, nm in ((g["travel"], "closed"), (Q_OPEN_END, "open")):
            for P, tl, sg in pull_frames(ctx, sd, q_, PULL_W):
                row(f"pull_{nm}_t{tl:.0f}_s{sg:+.0f}", sd, P, sh.q(PULL_W + 0.03, 1), bag_box_arm(ctx))
    for hd in (0.0, 30.0, 60.0, 90.0):
        for tr in (False, True):
            row(f"steady_h{hd:.0f}", "L", steady_poses(ctx, "L", head=hd)[-1], hq("L", FLAT_Q), trunk=tr)
    for sd in ("R", "L"):
        e, P, tl = lid_lift_goal(ctx, sd, hq(sd, LIFT_Q))
        row(f"lid_tab_t{tl:.0f}", sd, P, hq(sd, LIFT_Q), bag_box_arm(ctx))
    # wallet (R) / phone (L): a pinch from above across the y width, on the table and held over the opening
    rim = bw(ctx, [0, 0, g["zt"]])[2]
    for nm, sd, sh, xo in (("wallet", "R", shR, 0.06), ("phone", "L", shL, -0.05)):
        o = ctx.scene.obj(nm)
        p0, R0 = np.asarray(o.pos, float), np.asarray(o.R, float)
        for ax in ("y", "x"):
            for tl in (0.0, 20.0, -20.0):
                gr = PP.top_pinch(ctx, nm, across=ax, depth=0.008 if nm == "wallet" else 0.004, tilt_deg=tl)
                if gr["w"] > 0.12:
                    continue
                for sg in (1.0, -1.0):
                    Wg = PP._wrist_pose(sh, gr["w"], gr["c"], sg * gr["u"], gr["a"])
                    hand = sh.q(gr["w"] + 0.02, gr["fingers"])
                    row(f"{nm}_pick_{ax}_t{tl:.0f}_s{sg:+.0f}_w{gr['w'] * 1e3:.0f}", sd, Wg, hand)
                    for pitch in ((0.0, 40.0, -40.0) if nm == "wallet" else (0.0,)):
                        dR = FH.rot_about(R0[:, 0], math.radians(pitch))
                        pg = np.array([p[0] + xo, p[1], rim + 0.06])
                        Wo = Pose(pg + dR @ (Wg.p - p0), dR @ Wg.R)
                        for tr in (False, True):
                            row(f"{nm}_over_{ax}_t{tl:.0f}_s{sg:+.0f}_p{pitch:.0f}", sd, Wo, hand, trunk=tr)
    # lid shut (R): flat finger pads behind the open lid's top edge (lid at LID_OPEN and at its 120 deg stop)
    pf = dd.pad_frame(ctx, "R", hq("R", FLAT_Q), fingers=("Index", "Middle", "Ring"))
    for deg in (math.degrees(LID_OPEN), 120.0):
        a = math.radians(deg)
        hinge = bw(ctx, [0.0, g["oy"] / 2, g["zt"]])
        e_r = math.cos(a) * (-R[:, 1]) + math.sin(a) * R[:, 2]           # hinge -> the lid's front edge
        n_out = -math.sin(a) * (-R[:, 1]) + math.cos(a) * R[:, 2]        # the lid's outer (top) face normal
        c = hinge + (g["oy"] - 0.03) * e_r + g["t"] * n_out + 0.04 * R[:, 0]
        for tr in (False, True):
            row(f"lid_shut_{deg:.0f}", "R", dd.pad_pose(pf, c, -n_out, -e_r, 0.0), hq("R", FLAT_Q), trunk=tr)
    for r_ in rows:
        print("IKROW", *r_, flush=True)
    ctx.mark(skill="iktab", rows=rows)
    return _P(Step("w", FH.JointPath("R", lambda c: [commanded(c, ["R_elbow_flex"])], T=0.2), lane="R"))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        leaf_consts(ctx)
        for sd in ("R", "L"):
            REST[sd] = commanded(ctx, list(FH.arm_names(ctx.info, sd)))
        REST["T"] = commanded(ctx, [n_ for n_ in ctx.cmd.index if n_.split("_")[0] in ("Spine1", "Spine2", "Chest")])
        if STAGE == "ik":
            return ik_table(ctx)
        if STAGE == "ikc":                          # probe: the lid-shut hand poses, plan time
            global LIDC_X
            for sd in ("R",):
                for x in (0.06, 0.03):
                    LIDC_X = x
                    for hh in (0.0, 30.0, 50.0):
                        os.environ["PH_LCH"] = str(hh)
                        for elc in (25.0, 0.0):
                            os.environ["PH_LCEL"] = str(elc)
                            Ps = lid_close_poses(ctx, sd, (85.0, 55.0, 20.0, 0.0))
                            for tr in (False, True):
                                es = [round(float(FH.solve(ctx, sd, P, hq(sd, FLAT_Q), (), iters=300, trunk=tr, restarts=True).pos_err_m) * 1e3, 1) for P in Ps]
                                print("IKC", sd, "x", x, "h", hh, "el", elc, "tr", int(tr), es, flush=True)
            from hoigenbench.skills.executor import Plan as _P
            return _P()
        g = G(ctx)
        if STAGE == "A0":
            steps = zip_steps(ZS, OS, g["travel"], Q_OPEN_END, "unzip", None, None)
            steps += [Step(f"{ZS}_home1", Home(ZS, T=1.5), lane=ZS, after="unzip_back", overlap_s=0.1),
                      Step(f"{OS}_home1", Home(OS, T=1.5), lane=OS, after="unzip_steady", overlap_s=0.1)]
            return Plan(*steps)
        steps = zip_steps(ZS, OS, g["travel"], Q_OPEN_END, "unzip", None, None, steady_until="lid_open", rec=REC[ZS])
        steps += lid_arc_steps(ZS, "unzip_back")
        if os.environ.get("PH_RH1", "home") == "rt":  # retrace (the gated Home tapped the thumb on the thigh: 84 N)
            steps.append(Step("R_home1", FH.JointPath("R", REC["R"].knots(hand_q=hq("R", FLAT_Q), skip_last=0), T=E("PH_HT1", 2.4), name="R_home1"),
                              lane="R", after="lid_back"))
        elif os.environ.get("PH_RH1", "home") == "park":   # wait over the table's right side while the trunk leans for the keys
            def park(c):                                   #   (the plain Home dropped the hand along the leaning trunk: 77-84 N on hips / thigh)
                W0 = c.kin.wrist("R")
                return [Pose(np.array([E("PH_PKX", 0.30), E("PH_PKY", 0.10), float(c.scene.table_z) + E("PH_PKZ", 0.16)]), np.asarray(W0.R, float))]
            steps += [Step("R_park", FH.JointPath("R", ik_knots("R", park, hq("R", FLAT_Q), via=False, tag="R_park"), T=E("PH_PKT", 1.4), name="R_park"),
                           lane="R", after="lid_back"),
                      Step("R_home1", Home("R", T=E("PH_RH1T", 1.5), nom_blend=True), lane="R", after="R_park", when=lambda c: over(c, "keys_carry"))]
        else:
            _H1 = Home if os.environ.get("PH_RH1", "home") != "soft" else (lambda *a_, **k_: SoftHome(
                *a_, join=E("PH_SLJ", 0.0), land_T=E("PH_SLT", 1.6), bump={"shoulder_abd": E("PH_SLB", 0.0)}, **k_))
            steps.append(Step("R_home1", _H1("R", T=E("PH_RH1T", 1.5), gate="lid_back", withdraw=(None if os.environ.get("PH_RH1W", "up") == "none" else "up"), v_max=0.7, a_max=4.0,
                                              nom_blend=True), lane="R", after="lid_back", overlap_s=0.2))
        if STAGE == "A":
            steps.append(Step("L_home1", Home("L", T=1.5), lane="L", after="unzip_steady", overlap_s=0.1))
            return Plan(*steps)
        if STAGE in ("W", "P", "WP"):               # dev stages: the items without the keys
            steps = steps[:-1]                      # no R_home1: the wallet's reach starts from the lid
            steps.append(Step("L_home1", Home("L", T=1.5), lane="L", after="unzip_steady", overlap_s=0.1))
            if "W" in STAGE:
                steps += item_steps("wallet", "lid_back")[0]
            else:
                steps.append(Step("R_home1", Home("R", T=1.5, gate="lid_back", withdraw="up", v_max=0.7, a_max=4.0,
                                                  nom_blend=True), lane="R", after="lid_back", overlap_s=0.2))
            if "P" in STAGE:
                steps += item_steps("phone", "L_home1")[0]
            return Plan(*steps)
        if STAGE == "LZ":                           # dev: lid shut + zip back right after the opening
            steps.append(Step("L_home1", Home("L", T=1.5), lane="L", after="unzip_steady", overlap_s=0.1))
            return Plan(*(steps + close_steps("R_home1", "L_home1")))
        steps += key_steps("L", "unzip_steady")
        _HL = Home if os.environ.get("PH_LH1", "home") != "soft" else (lambda *a_, **k_: SoftHome(
            *a_, join=E("PH_SLJL", 0.0), land_T=E("PH_SLTL", 1.6), bump={"shoulder_abd": E("PH_SLBL", 0.0)}, **k_))
        steps.append(Step("L_home1", _HL("L", T=1.6, trunk=True, gate="keys_back", withdraw="up", v_max=0.7, a_max=4.0,
                                          trunk_ramp=True, nom_blend=True, ko_exclude=("bag",), upper_margin=E("PH_LH1UM", 0.01)), lane="L",
                          after="keys_back", overlap_s=0.2))
        if STAGE == "K":
            return Plan(*steps)
        if STAGE == "W2":                           # dev: the wallet alone after the lid
            steps += wallet_steps("keys_carry")[0]
            return Plan(*steps)
        ps, key = phone_steps("ph_rhythm")
        if STAGE == "Z":                            # keys -> wallet (R, held lean) -> phone (L) -> lid shut -> zip -> homes
            if os.environ.get("PH_ORD", "pw") == "pw":     # phone first (the default's timing), then the wallet, then the closing
                steps += [Step("ph_rhythm", Rhythm("ph_rhythm_on"), lane="Lk", after="L_home1"),
                          Step("mon", SP.Monitor("L", "phone", key, T=E("PF_MONT", 88)), lane="mon")] + ps
                steps += wallet_steps("ph_home")[0]
                steps += close_steps("wa_home", "ph_home", gate=lambda c: over(c, "wa_home"))
                return Plan(*steps)
            steps += wallet_steps("keys_carry")[0]
            steps += [Step("ph_rhythm", Rhythm("ph_rhythm_on"), lane="Lk", after="L_home1", when=lambda c: over(c, os.environ.get("PH_PHG", "wa_home"))),
                      Step("mon", SP.Monitor("L", "phone", key, T=E("PF_MONT", 88)), lane="mon")] + ps
            steps += close_steps("wa_home", "ph_home", gate=lambda c: over(c, "ph_out"))
            return Plan(*steps)
        steps += [Step("ph_rhythm", Rhythm("ph_rhythm_on"), lane="Lk", after="L_home1"),
                  Step("mon", SP.Monitor("L", "phone", key, T=E("PF_MONT", 58)), lane="mon")] + ps
        return Plan(*steps)


FH.dump_log_hook(Policy)
