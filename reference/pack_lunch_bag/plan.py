"""pack_lunch_bag reference plan (2026-11-21). IN DEVELOPMENT (stage env PLB_STAGE).

Approach (roles: R = slider, lid, container; L = steadies the bag, juice box, apple):
  A  unzip: R thumb + index tip pinch ACROSS the pull tab's 12 mm width (x; the 8 mm gap behind the tab is too thin
     for a finger), fingers toward the bag tilted down; the pinch closes on a force loop to F_PULL, then the wrist runs
     the track (plan-time IK knots along the slider's x, one blended path); L palm flat on the lid's left half
     (C1) the whole time. Then R opens and lifts the lid by its tab (index + middle tips under it, drawer_door.LeafPush
     riding the hinge) to LID_OPEN (the lid stays open only between ~76 and ~104 deg: feasibility.md section 4).
  B  container / C juice + apple / D lid shut + zip: NOT WRITTEN.
Status (2026-11-24): PLB_STAGE=A0 / A (default "A"). Stage A (official start): 18.15, E1, C1 5/5, C2 4/4.
  - Unzip: the L finger pads steady the lid at lid-local STEADY_PAD (heading 50 deg: clear of the slider's open end);
    the slide's IK then needs other_arm=False (with the keep-out its last knots were 4.5 / 22.7 / 37.1 mm short).
  - Lid: ONE blended JointPath (lid_path): the R index tip under the tab (hand on edge, thumb up, index forward-up
    LID_EL), up the tab's arc to LID_TAB, then LID_IN in under the plate while the lid swings to LID_OPEN (84 deg; it
    stays open at 76-104). The lid reaches 84.8 deg and stays; bag upright. E2 is NOT detected: the 50 g lid loads the
    finger with 0.2-0.4 N, under the kit's 0.5 N touch level.
PLB_STAGE=ik = dev IK tables (no motion).
Every pose comes from the scene constants (the bag's pose, its builder geometry in constants) and IK on ctx.kin; hand
shapes are constants; nothing is read from the simulator beyond obs (extra/bag_*_q, contacts) and ctx.scene.
The lid / slider are given drawer_door Leaf constants derived from the bag's constants (hinge on the back top edge,
axis -x of the bag; slide along +x of the bag) - plan-local, nothing else changes.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import drawer_door as dd  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home, write, commanded  # noqa: E402

STAGE = os.environ.get("PLB_STAGE", "F")      # P = unzip, lid (120 deg), container, R home, juice, apple, L home;
#   B = up to the container; F = P + lid close + zip (not tuned)
E = lambda k, d: float(os.environ.get(k, d))      # dev overrides (defaults are the chosen values)

F_PULL = E("PLB_FPULL", 4.0)        # N: pinch force on the pull tab (zipper pulls ~1-3 N to slide: feasibility.md)
PULL_W = 0.012                       # m: the pull tab's width along x (builder: half 0.006)
TILT_PULL = (40.0, 30.0, 50.0)       # deg: the pinching fingers tilted down from horizontal (tips under the tab's top)
Q_OPEN_END = 0.010                   # m: slider target near its open end (E1 needs <= 36 mm)
T_SLIDE = E("PLB_TSLIDE", 1.8)       # s: one 17 cm pull (a person: ~1-2 s)
LID_OPEN = math.radians(E("PLB_LID", 92.0))   # 92 = pushed past the 76-104 deg stay-open window: the lid falls back to its
#   120 deg stop and stays there through bumps (at 78-90 a 30 N bump shut it); 86 = rests at 88 deg
LID_ROT = E("PLB_LIDROT", 0.5)       # the lifting hand turns by this fraction of the lid's angle
STEADY_LOC = (-0.06, 0.13)           # bag-local y, z of the left palm on the left wall's outer face (the lid's top at
                                     # y 0.30 is out of seated reach without a lean: IK 61-74 mm short; on the wall y >= -0.04 or z <= 0.05
                                     # or fingers tilted up: 15-90 mm short)
PALM = {"R": np.array([-0.07, 0.0, -0.015]), "L": np.array([0.07, 0.0, -0.015])}   # palm centre, hand link (standing.py)

LIFT_Q = {"index_mcp_flex": 0.15, "index_curl": 0.2, "middle_mcp_flex": 0.15, "middle_curl": 0.2,
          "ring_mcp_flex": 0.9, "ring_curl": 1.2, "little_mcp_flex": 0.9, "little_curl": 1.2, "index_mcp_abd": 0.0,
          "thumb_cmc_flex": 0.1, "thumb_cmc_abd": 0.6, "thumb_cmc_opp": 0.4, "thumb_mcp_flex": 0.15,
          "thumb_ip_flex": 0.15}   # toys_in_lidded_bin's lid lift: index + middle straight, tips under the lip
FLAT_Q = {"index_mcp_flex": 0.1, "index_curl": 0.15, "middle_mcp_flex": 0.1, "middle_curl": 0.15,
          "ring_mcp_flex": 0.1, "ring_curl": 0.15, "little_mcp_flex": 0.1, "little_curl": 0.15, "index_mcp_abd": 0.0,
          "thumb_cmc_flex": 0.2, "thumb_cmc_abd": 0.5, "thumb_cmc_opp": 0.2, "thumb_mcp_flex": 0.1,
          "thumb_ip_flex": 0.1}    # a relaxed flat hand (steadying palm)


LIDF_Q = {"index_mcp_flex": 0.1, "index_curl": 0.15, "middle_mcp_flex": 0.7, "middle_curl": 0.9,
          "ring_mcp_flex": 0.9, "ring_curl": 1.2, "little_mcp_flex": 0.9, "little_curl": 1.2, "index_mcp_abd": 0.0,
          "thumb_cmc_flex": 0.15, "thumb_cmc_abd": 0.3, "thumb_cmc_opp": 0.2, "thumb_mcp_flex": 0.2,
          "thumb_ip_flex": 0.2}    # the lid flip: index straight, the other fingers curled, thumb beside the palm
LID_EL = E("PLB_LIDEL", 20.0)        # deg: the lifting index points forward and up by this (hand on edge, thumb up)
LID_IN = E("PLB_LIDIN", 0.060)       # m: past the tab's lift the fingertip runs this far in under the lid's plate
LID_TAB = math.radians(E("PLB_LIDTAB", 25.0))   # the tip stays under the 12 mm tab up to here (lost at 33 deg)
LID_END = E("PLB_LIDEND", 0.035)      # m: ... and at LID_OPEN it is this far in from the lid's edge
LID_ROLL = E("PLB_LIDROLL", 90.0)    # deg: see lid_path
T_LID = E("PLB_TLID", 1.1)           # s: the lid's swing up (toys_in_lidded_bin: 2.0 s for 64 deg)
STEADY_PAD = (E("PLB_SX", -0.10), E("PLB_SY", -0.01), E("PLB_SH", 50.0))   # bag-local x, y of the steadying finger pads on
#   the lid and the fingers' heading (deg from the bag's +y toward +x): the hand lies over the bag's left wall, clear of
#   the slider's open end (x -0.0875 on the front edge, its tooth 6 mm over the lid's top)


def hq(side, q):
    return {f"{side}_{k}": float(v) for k, v in q.items()}


def st(c, name):
    return c.blackboard.get("steps", {}).get(name)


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


def ko(ctx, side, extra=(), other_arm=True):
    return FH.keep_outs(ctx, side, boxes=extra, other_arm=other_arm)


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


def ik_knots(side, poses_fn, hands, extra_ko=None, via=True, tag="", other_arm=True):
    """knots_fn for FH.JointPath: warm-started IK of wrist poses (with hand postures) from the current command."""
    def f(ctx):
        poses = list(poses_fn(ctx))
        hs = hands(ctx) if callable(hands) else hands
        hs = list(hs) if isinstance(hs, (list, tuple)) else [hs] * len(poses)
        if via:
            v = lap_via(ctx, side, poses[0])
            if v is not None:
                poses, hs = [v] + poses, [hs[0]] + hs
        k = ko(ctx, side, extra_ko(ctx) if extra_ko else (), other_arm=other_arm)
        out = FH.chain(ctx, side, poses, hs, k, iters=150)
        ctx.mark(skill="ik", tag=tag, side=side, err_mm=[round(float(s.pos_err_m) * 1e3, 1) for _, s in out],
                 ok=[int(s.ok) for _, s in out])
        return [q for q, _ in out]
    return f


def palm_pose(side, c, f_w, n_w=(0.0, 0.0, -1.0), push=0.0):
    """Wrist pose with the palm centre at c (+ push along n_w), the palm facing n_w, fingers along f_w."""
    n_w = np.asarray(n_w, float) / np.linalg.norm(n_w)
    f_w = np.asarray(f_w, float)
    f_w = f_w - (f_w @ n_w) * n_w
    f_w = f_w / np.linalg.norm(f_w)
    z = -n_w
    x = f_w if side == "L" else -f_w           # hand link: fingers +x (left) / -x (right), palm normal -z
    R = np.stack([x, np.cross(z, x), z], 1)
    return Pose(np.asarray(c, float) + push * n_w - R @ PALM[side], R)


# ---- skills --------------------------------------------------------------------------------------------------------
class PinchClose(Skill):
    """Close a PinchShape aperture (hand lane only) from w_open at v until the hand presses the part(s) with f_set N
    (thumb AND a finger touching), then hold it; the reached aperture goes to blackboard[key]."""
    name = "pinch_close"

    def __init__(self, side, parts, w, key, f_set=4.0, v=0.05, fingers=1, w_min=None, timeout_s=3.0, each=None):
        self.side, self.parts, self.w, self.key, self.f_set, self.v, self.nf = side, tuple(parts), w, key, f_set, v, fingers
        self.each = each     # N on the thumb AND on the index, each (a real pinch; the summed force counted a knuckle on the slider)
        self.w_min = w_min
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.shape = PP.PinchShape.of(ctx, self.side)
        self.ap = float(commanded_ap(ctx, self))
        self.t0, self.t_ok = ctx.t, None

    def step(self, ctx):
        th = FH.link_force(ctx, self.side, self.parts, finger="thumb")
        F = FH.link_force(ctx, self.side, self.parts)
        ix = FH.link_force(ctx, self.side, self.parts, finger="index")
        if (th < self.each or ix < self.each) if self.each else (F < self.f_set or th < 0.2 or F - th < 0.2):
            self.ap = max(self.ap - self.v * ctx.dt, self.w_min if self.w_min is not None else 0.004)
            self.t_ok = None
        elif self.t_ok is None:
            self.t_ok = ctx.t
        write(ctx, self.shape.q(self.ap, self.nf))
        ctx.blackboard[self.key] = self.ap
        if self.t_ok is not None and ctx.t - self.t_ok > 0.15:
            ctx.mark(skill=self.name, event="closed", ap_mm=round(self.ap * 1e3, 1), F=round(F, 2), thumb=round(th, 2), index=round(ix, 2))
            return Status.DONE
        if ctx.t - self.t0 > self.timeout_s - 0.1:
            ctx.mark(skill=self.name, event="timeout", ap_mm=round(self.ap * 1e3, 1), F=round(F, 2), thumb=round(th, 2), index=round(ix, 2))
            return Status.DONE
        return Status.RUNNING


def commanded_ap(ctx, sk):
    return ctx.blackboard.get(sk.key + "_open", sk.w)


def pull_frames(ctx, side, q, w):
    """Pinch candidates on the pull tab at slider q: (wrist pose, tilt, sign) for the pinch axis along +-x."""
    shape = PP.PinchShape.of(ctx, side)
    p, R = bagF(ctx)
    c = pull_c(ctx, q) + R @ np.array([0.0, -E("PLB_PINY", 0.004), -0.004])   # 1 -> 4 mm off the tab's middle toward the
    #   person: the thumb tip met the front wall on the reach (14.9 N) and pushed the bag 8 mm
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
    shape = PP.PinchShape.of(ctx, side)
    for (P0, tl, sg), (P1, _, _) in zip(pull_frames(ctx, side, g["travel"], w), pull_frames(ctx, side, Q_OPEN_END, w)):
        out = FH.chain(ctx, side, [P0, P1], [shape.q(w + 0.03, 1)] * 2, k, iters=120)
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


def zip_steps(side, other, q_from, q_to, tag, after, after_other):
    """Pinch the pull at q_from, slide it to q_to (one blended path), open, back off; the other palm on the lid."""
    shape_q = lambda c, ap: PP.PinchShape.of(c, side).q(ap, 1)
    w_open = PULL_W + (E("PLB_ZWO", 0.035) if tag == "zip" else 0.035)
    key = f"{tag}_ap"
    n = 7

    q_from_ = q_from
    q0 = lambda c: q_from_ if q_from_ is not None else c.blackboard.setdefault(tag + "_q0", slider_now(c))

    def reach_poses(c):
        q_from = q0(c)
        P = pull_pose(c, side, q_from, PULL_W)
        p, R = bagF(c)
        pre = [Pose(P.p - 0.05 * R[:, 1] + np.array([0, 0, 0.02]), P.R), P]
        if tag == "zip":     # from the shut lid's top (the lap via sent the hand back behind the table's edge and into
            pre = [Pose(P.p - 0.08 * R[:, 1] + np.array([0, 0, 0.08]), P.R)] + pre      # the bag: tipped 39 deg): over the front edge
        return pre

    def slide_poses(c):
        q_from = q0(c)
        return [pull_pose(c, side, q_from + (q_to - q_from) * i / (n - 1), PULL_W) for i in range(1, n)]

    def back_poses(c):
        P = pull_pose(c, side, q_to, PULL_W)
        p, R = bagF(c)
        return [Pose(P.p - 0.06 * R[:, 1] + np.array([0, 0, 0.03]), P.R)]

    g_close = lambda c: c.blackboard.get(key, PULL_W)
    if tag == "zip":
        return zip_servo(side, tag, after, shape_q, w_open, key, g_close, back_poses) + zip_steady_steps(side, other, tag, after_other)
    steps = [
        Step(f"{tag}_reach", FH.JointPath(side, ik_knots(side, reach_poses, lambda c: [shape_q(c, w_open)] * (3 if tag == "zip" else 2),
                                                         bag_box_arm, tag=tag + "_reach", via=tag != "zip"), T=1.9, name=tag + "_reach"),
             lane=side, after=after, overlap_s=0.2 if after else 0.0),
        Step(f"{tag}_close", PinchClose(side, ("bag_slider",), w_open, key, f_set=F_PULL), lane=side + "_hand",
             after=f"{tag}_reach"),
        Step(f"{tag}_slide", FH.JointPath(side, ik_knots(side, slide_poses, lambda c: shape_q(c, g_close(c)),
                                                         bag_box_arm, via=False, tag=tag + "_slide", other_arm=False), T=T_SLIDE,
                                          name=tag + "_slide", hold_s=0.15), lane=side, after=f"{tag}_close"),
        Step(f"{tag}_back", FH.JointPath(side, ik_knots(side, back_poses, lambda c: [shape_q(c, w_open)],
                                                        bag_box_arm, via=False, tag=tag + "_back", other_arm=False), T=0.7,
                                         name=tag + "_back"), lane=side, after=f"{tag}_slide"),
    ]
    return steps + zip_steady_steps(side, other, tag, after_other)


def wrist_bias(c, side):
    """Commanded minus measured wrist position (m): the open-loop tracking error to add to the next IK targets."""
    k = c.kin
    k.sync(c.obs["mj_qpos"])
    k.mj.mj_kinematics(k.m, k.d)
    Wm = np.asarray(k.wrist(side).p, float).copy()
    k.set_commanded(c.cmd.targets)
    k._fk()
    Wc = np.asarray(k.wrist(side).p, float).copy()
    k.sync(c.obs["mj_qpos"])
    return Wc - Wm


def pad_mid(c, side, hand_q):
    """Midpoint of the thumb and index PAD bodies in the wrist frame with the hand in hand_q (model FK on the
    commanded arm): where a pinch really closes (PinchShape's modelled centre was ~10 mm off for this tilted pinch)."""
    import mujoco
    k = c.kin
    k.set_commanded(c.cmd.targets)
    k.set_commanded(dict(hand_q))
    k._fk()
    W = k.wrist(side)
    S = "Right" if side == "R" else "Left"
    xs = [np.array(k.d.xpos[mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, f"{S}Hand{f_}_pad")]) for f_ in ("Thumb3", "Index4")]
    out = np.asarray(W.R, float).T @ (0.5 * (xs[0] + xs[1]) - np.asarray(W.p, float)), float(np.linalg.norm(xs[0] - xs[1]))
    out += (np.asarray(W.R, float).T @ (xs[0] - np.asarray(W.p, float)), np.asarray(W.R, float).T @ (xs[1] - np.asarray(W.p, float)))
    k.sync(c.obs["mj_qpos"])
    return out


def zip_servo(side, tag, after, shape_q, w_open, key, g_close, back_poses):
    """The zip back. The open-loop reach from the shut lid's top arrived ~17 mm left of the pull: the thumb
    pushed the slider 14 mm toward its open end, the pinch closed on the thumb alone, and the stroke (planned from the
    slider's old place) ended 24 mm short. Now: _lib/tipservo puts the pinch centre on the MEASURED pull; the stroke starts at
    the measured slider, carries the measured wrist error, aims 12 mm past the closed end and stops when the slider is home."""
    from _lib.tipservo import TipServo

    class LiveServo(TipServo):          # a callable target is re-read once the move is over (before each fix / arrival check)
        def _meas(self, ctx):           # the MEASURED thumb pad (the model's pad at the commanded shape was 13 mm off in sim)
            if E("PLB_ZPAD", 0) < 2:
                return super()._meas(ctx)
            import mujoco
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            return np.array(k.d.xpos[mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, ("Right" if self.side == "R" else "Left") + "HandThumb3_pad")])

        def step(self, ctx):
            w = self.wps[self.i]
            if callable(w["p"]) and ctx.t - self.mv[0] >= self.mv[1]:
                self.tgt = np.asarray(w["p"](ctx), float)
            return super().step(ctx)
    travel = lambda c: G(c)["travel"]
    cen = lambda c, q: pull_c(c, q) + bagF(c)[1] @ np.array([0.0, -E("PLB_PINY", 0.004), -0.004])

    def info(c):
        if "zs" not in c.blackboard:
            q0 = slider_now(c)
            P = pull_pose(c, side, q0, PULL_W)
            pt = np.asarray(P.R, float).T @ (cen(c, q0) - np.asarray(P.p, float))
            if E("PLB_ZPAD", 0) > 0:      # the servoed point = the measured-model pad midpoint of the CLOSED pinch
                pm, gap = pad_mid(c, side, shape_q(c, E("PLB_ZPADW", PULL_W)))[:2]
                if E("PLB_ZPAD", 0) > 1:  # the pinch opens by the INDEX alone (the thumb pad stays within ~5 mm): servo the open
                    _, _, th, ix = pad_mid(c, side, shape_q(c, w_open))      # hand's THUMB pad to a spot beside the tab; the index closes onto it
                    pm = th
                    c.blackboard["zs_sg"] = float(np.sign((np.asarray(P.R, float) @ (th - ix)) @ bagF(c)[1][:, 0]))
                c.mark(skill="zip_reach", event="pad_mid", shape_pt_mm=np.round(pt * 1e3, 1).tolist(), pad_pt_mm=np.round(pm * 1e3, 1).tolist(), gap_mm=round(gap * 1e3, 1),
                       open_gap_mm=round(pad_mid(c, side, shape_q(c, w_open))[1] * 1e3, 1), sg=c.blackboard.get("zs_sg"))
                pt = pm
            c.blackboard["zs"] = (np.asarray(P.R, float), pt)
        return c.blackboard["zs"]

    def wps(c):
        Rw, R = info(c)[0], bagF(c)[1]
        q0 = slider_now(c)       # fixed at the start (a target that follows the slider chased it 14 mm with the thumb)
        dx = E("PLB_ZDX", 0.008)  # the open hand arrives this far toward the thumb's side: the open thumb pad sits on the tab otherwise
        tgt = lambda dy, dz: cen(c, q0) + dx * R[:, 0] + dy * R[:, 1] + np.array([0.0, 0.0, dz])
        if E("PLB_ZPAD", 0) > 1:          # the thumb pad's centre: tab half width + pad radius + PLB_ZTM clear of the tab, on its side
            dx = c.blackboard["zs_sg"] * (PULL_W / 2 + 0.0055 + E("PLB_ZTM", 0.006))
        if E("PLB_ZPAD", 0) > 0:          # pads on the tab itself: its mid-plane in y, PLB_ZPZ below its centre
            # the targets are read from the bag's MEASURED pose when each waypoint starts and again at every servo fix
            # (the steadying hand landed on the lid during this reach and moved the bag 11 mm / 3 deg: the pinch,
            # planned on the old pose, closed on air 14 mm in front of the tab); the slider's q stays the one read at the start
            tb = lambda c2, dy=0.0, dz=0.0: (pull_c(c2, q0) + bagF(c2)[1] @ np.array([dx, E("PLB_ZPY", 0.0) + dy, -E("PLB_ZPZ", 0.002)])
                                             + np.array([0.0, 0.0, dz]))
            return [{"p": lambda c2: tb(c2, -0.08, 0.08), "R": Rw, "T": E("PLB_ZT0", 0.9)},
                    {"p": lambda c2: tb(c2, -0.05, 0.02), "R": Rw, "T": 0.6, "servo": 1},
                    {"p": tb, "R": Rw, "T": 0.5, "servo": int(E("PLB_ZNFIX", 3))}]
        return [{"p": tgt(-0.08, 0.08), "R": Rw, "T": E("PLB_ZT0", 0.9)},
                {"p": tgt(-0.05, 0.02), "R": Rw, "T": 0.6, "servo": 1},
                # on the exact pinch centre the index closed IN FRONT of the 4 mm tab (the open-loop unzip reach ends
                # 5-8 mm deeper and higher, which is why it holds): aim the servoed centre that much deeper / higher
                {"p": tgt(E("PLB_ZDY", 0.006), E("PLB_ZDZ", 0.006)), "R": Rw, "T": 0.5, "servo": 2}]

    def slide_knots(c):
        q0, b = slider_now(c), wrist_bias(c, side)
        q1 = travel(c) + E("PLB_ZOVER", 0.02)
        n = 7
        Ps = [pull_pose(c, side, q0 + (q1 - q0) * i / (n - 1), PULL_W) for i in range(1, n)]
        Ps = [Pose(np.asarray(P_.p, float) + b, P_.R) for P_ in Ps]
        out = FH.chain(c, side, Ps, [shape_q(c, g_close(c))] * len(Ps), ko(c, side, bag_box_arm(c), other_arm=False), iters=150)
        c.mark(skill="ik", tag="zip_slide", side=side, q0_mm=round(q0 * 1e3, 1), bias_mm=np.round(b * 1e3, 1).tolist(),
               err_mm=[round(float(s_.pos_err_m) * 1e3, 1) for _, s_ in out])
        return [q_ for q_, _ in out]
    home = lambda c: slider_now(c) >= travel(c) - E("PLB_ZEND", 0.003)
    N_RE = int(E("PLB_ZRE", 2))

    def back(c):
        if "hk_jc_old" in c.blackboard:      # the lid close's IK joint cost ends here
            old = c.blackboard.pop("hk_jc_old")
            if old is None:
                c.kin.solve_defaults.pop("joint_cost", None)
            else:
                c.kin.solve_defaults["joint_cost"] = old
        P_ = pull_pose(c, side, slider_now(c), PULL_W)
        return [Pose(np.asarray(P_.p, float) - 0.06 * bagF(c)[1][:, 1] + np.array([0, 0, 0.03]), P_.R)]
    pre = []
    if ZORD and os.environ.get("PLB_STEADY", "1") == "1":
        pre, after = [Step(f"{tag}_still", StillWait(f"{tag}_landed"), lane="wait", after=after)], f"{tag}_still"
    return pre + [
        Step(f"{tag}_reach", LiveServo(side, wps, lambda c: info(c)[1], lambda c: shape_q(c, w_open),
                                      ko=lambda c: ko(c, side, bag_box_arm(c), other_arm=False), name=tag + "_reach"),
             lane=side, after=after, overlap_s=0.1),
        Step(f"{tag}_close", PinchClose(side, ("bag_slider",), w_open, key, f_set=F_PULL, each=E("PLB_ZEACH", 1.5) or None), lane=side + "_hand", after=f"{tag}_reach"),
        Step(f"{tag}_slide", FH.JointPath(side, slide_knots, T=T_SLIDE, name=tag + "_slide", hold_s=0.15, until=home), lane=side,
             after=f"{tag}_close"),
    ] + [   # follow-up strokes re-planned from the MEASURED slider and bag (the bag turns 3-7 deg under the stroke and the
        # first one, planned on the old pose, ended 2-22 mm short in 4 of 6 dev runs); each ends at once when the slider is home
        Step(f"{tag}_slide{i}", FH.JointPath(side, slide_knots, T=E("PLB_ZRT", 0.8), name=f"{tag}_slide{i}", hold_s=0.1, until=home),
             lane=side, after=f"{tag}_slide{i - 1}" if i > 2 else f"{tag}_slide") for i in range(2, 2 + N_RE)
    ] + [
        Step(f"{tag}_back", FH.JointPath(side, ik_knots(side, back, lambda c: [shape_q(c, w_open)], bag_box_arm, via=False,
                                                        tag=tag + "_back", other_arm=False), T=0.7, name=tag + "_back"),
             lane=side, after=f"{tag}_slide{1 + N_RE}" if N_RE else f"{tag}_slide"),
    ]


def zip_steady_steps(side, other, tag, after_other):
    steps = []
    # the other hand: finger pads on the lid's left part, pressing down, until the slide is over (C1; with no
    # steadying hand the bag slid 15 mm). Over the corner and down (a straight reach from the lap hit the lid's edge)
    two = tag == "zip" and ZORD
    # the zip's steadying hand lands pads first: thumb in the palm's plane (FLAT_Q's abducted thumb struck the lid at 22 N)
    flat_q = hq(other, dict(FLAT_Q, thumb_cmc_abd=E("PLB_STA", 0.0), thumb_cmc_flex=E("PLB_STF", 0.0)) if two else FLAT_Q)

    def steady(c, pad=None):
        g, R = G(c), bagF(c)[1]
        qf = flat_q
        pf = dd.pad_frame(c, other, qf, fingers=("Index", "Middle", "Ring"))
        sx, sy, sh = pad or STEADY_PAD
        if os.environ.get("PLB_SPROBE") and pad is None and not c.blackboard.get("sprobe"):      # dev: reach table of the touch pose
            c.blackboard["sprobe"] = 1
            for x_ in (-0.10, -0.07, -0.04):
                for y_ in (-0.04, -0.01, 0.03):
                    for h_ in (20.0, 50.0, 80.0):
                        sol = FH.solve(c, other, steady(c, (x_, y_, h_))[-1], qf, ko(c, other, ()), iters=200)
                        c.mark(skill="sprobe", pad=[x_, y_, h_], err_mm=round(float(sol.pos_err_m) * 1e3, 1), ok=int(sol.ok))
        hd = math.radians(sh) * (1.0 if other == "L" else -1.0)
        f = R @ np.array([math.sin(hd), math.cos(hd), 0.0])
        cc = bw(c, [sx if other == "L" else -sx, sy, g["zt"] + 0.008])
        P = dd.pad_pose(pf, cc, -R[:, 2], f, -E("PLB_PUSH", 0.004))
        pre = [Pose(P.p + 0.06 * R[:, 2] - 0.03 * f, P.R), P]
        if tag == "zip":     # the slider now sits at its open (left) end, in the way in from the lap (middle finger on the
            sg = 1.0 if other == "L" else -1.0      # slider 12 N, bag knocked over): come in over the bag's outer side, higher
            if ZORD:     # that via was 65-94 mm out of reach and the path cut the corner: the middle finger dragged on the
                # table (10 N) and struck the lid's front edge sideways (31 N; bag 9 mm / 2.4 deg). Now: high over the front edge,
                # back along the fingers, then straight down on the lid
                pre = [Pose(P.p + E("PLB_SVZ", 0.07) * R[:, 2] - E("PLB_SVF", 0.08) * f, P.R),
                       Pose(P.p + E("PLB_SVZ2", 0.05) * R[:, 2], P.R), P]
                # the hands rest UNDER the table: the library's lap via lifted the wrist in place and the fingers scraped the
                # table's near edge (Middle3 17 N, Index4 15 N): pull the hand back first, rise behind the edge, then forward
                from hoigenbench.skills.motion import _exp, _rotvec
                W0, tz = c.kin.wrist(other), float(c.scene.table_z)
                if W0.p[2] < tz + 0.03:
                    back = E("PLB_SVB", 0.05)
                    pre = [Pose(np.asarray(W0.p, float) + np.array([0.0, -back, 0.0]), W0.R),
                           Pose(np.array([W0.p[0] + 0.3 * (P.p[0] - W0.p[0]), W0.p[1] - back, tz + E("PLB_SVH", 0.10)]),
                                _exp(0.5 * _rotvec(P.R @ np.asarray(W0.R).T)) @ W0.R)] + pre
            else:
                pre = [Pose(P.p + E("PLB_SVZ", 0.10) * R[:, 2] - sg * E("PLB_SVX", 0.13) * R[:, 0] - 0.02 * R[:, 1], P.R)] + pre
        return pre

    def away(c):        # up and off to the bag's outer side: clear of the lid's swing
        P, R = steady(c)[-1], bagF(c)[1]
        return [Pose(P.p + 0.05 * R[:, 2] - (0.10 if other == "L" else -0.10) * R[:, 0] - 0.03 * R[:, 1], P.R)]
    if os.environ.get("PLB_STEADY", "1") != "1":
        return steps
    def touch(c):       # the path's progress slows to a stop as the hand's force on the bag reaches F_STEADY (a touch, not a press)
        F = bag_force(c, other)
        if F > 0.5 and c.blackboard.get(tag + "_landed") is None:
            c.blackboard[tag + "_landed"] = c.t
            c.mark(skill=tag + "_steady", event="landed", F=round(F, 2))
        return 1.0 - F / F_STEADY
    if two:             # approach to the hover knot, then a slow gated descent
        steps.append(Step(f"{tag}_steady_in", FH.JointPath(other, ik_knots(other, lambda c: steady(c)[:-1], flat_q, tag=tag + "_steady_in", via=False),
                                                           T=E("PLB_STT", 1.9), name=tag + "_steady_in"),
                          lane=other, after=after_other, overlap_s=0.2 if after_other else 0.0))
        after_other = f"{tag}_steady_in"
    steps.append(Step(f"{tag}_steady", FH.JointPath(other, ik_knots(other, (lambda c: steady(c)[-1:]) if two else steady, flat_q,
                                                                    tag=tag + "_steady", via=not two),
                                                    T=E("PLB_STD", 0.9) if two else 1.4, hold_s=30.0, name=tag + "_steady", timeout_s=40.0,
                                                    gate=touch if two else None,
                                                    until=lambda c, t=tag: st(c, f"{t}_slide{1 + int(E('PLB_ZRE', 2))}" if (two and E("PLB_ZRE", 2) > 0) else f"{t}_slide") == "done"),
                      lane=other, after=after_other, overlap_s=0.2 if after_other else 0.0))
    steps.append(Step(f"{tag}_unsteady", FH.JointPath(other, ik_knots(other, away, flat_q,
                                                                      via=False, tag=tag + "_unsteady"),
                                                      T=0.6, name=tag + "_unsteady"), lane=other, after=f"{tag}_steady"))
    return steps


def lid_pt(c, th, r, h, x):
    """World point r from the lid's hinge along its underside (toward the free edge), h under it, lid at th rad."""
    g, (p, R) = G(c), bagF(c)
    return p + R @ np.array([x, g["oy"] / 2 - r * math.cos(th), g["zt"] + r * math.sin(th)]) \
        - h * (R @ np.array([0.0, math.sin(th), math.cos(th)]))


def lid_path(c, side):
    """Wrist poses of the lid flip: the index tip under the tab (hand on its ulnar edge, thumb up, the index pointing
    forward-up by LID_EL), up the tab's arc to LID_TAB, then the tip runs LID_IN in under the plate while the lid
    swings on to LID_OPEN. The hand keeps its orientation; the lid lies on the finger by its weight up to ~76 deg.
    Returns (thetas, poses): the first pose is the pre-contact one."""
    g, (p, R) = G(c), bagF(c)
    q = hq(side, LIDF_Q)
    pf = dd.pad_frame(c, side, q, fingers=("Index",), point="tips")
    el = math.radians(LID_EL)
    f = math.cos(el) * R[:, 1] + math.sin(el) * R[:, 2]
    up = -math.sin(el) * R[:, 1] + math.cos(el) * R[:, 2]
    rl = math.radians(LID_ROLL)       # the palm rolled up (0 = palm up, 90 = on edge, thumb up): the ulnar edge of
    n = math.cos(rl) * up + math.sin(rl) * (-R[:, 0] if side == "R" else R[:, 0])   # the hand clears the front wall
    r_tab, r_in = g["oy"] + 0.004, g["oy"] - LID_IN
    ths = [0.0, 0.5 * LID_TAB, LID_TAB]
    rs = [r_tab, r_tab, r_tab]
    for u in (0.25, 0.5, 0.75, 1.0):
        ths.append(LID_TAB + u * (LID_OPEN - LID_TAB))
        rs.append(r_tab + min(1.0, 2.0 * u) * (r_in - r_tab))
    rs[-1] = max(rs[-1], g["oy"] - LID_END)      # the last push from nearer the edge again (deep in, the last knot
    #   is 13-24 mm out of the arm's reach)
    # the tip's end this far under the face: its 4 mm cap then lies 1 mm "in" the lid (firm contact at every angle)
    hs = [0.004 * (1.0 - math.sin(min(el + th, math.pi / 2))) - 0.001 for th in ths]
    poses = [dd.pad_pose(pf, lid_pt(c, th, r, h, g["tab_x"]), R[:, 2], f, 0.0, n_w=n) for th, r, h in zip(ths, rs, hs)]
    pre = Pose(poses[0].p - 0.012 * R[:, 1] - 0.03 * R[:, 2], poses[0].R)      # comes up under the tab from below
    return ths, [pre] + poses


LID_LEAN = E("PLB_LIDLEAN", 8.0)     # deg: seated lean ramped in over the lid's swing (the last lid knot was 20.5 mm
#   out of reach upright: the lid stopped at 78 deg, 2 deg inside its stay-open window, and fell shut at the first nudge)


def lean_knots(side, poses_fn, hand, fracs, tag):
    """knots_fn: arm-only IK of the wrist poses about a forward lean of fracs[i] * LID_LEAN deg held in each knot."""
    def f(c):
        from _lib import seatlean as SL
        b0 = c.blackboard.setdefault("lid_lean_base", SL.lean_targets(c, 0.0))
        poses, k, seed, out, errs = list(poses_fn(c)), ko(c, side, bag_box_arm(c)), None, [], []
        for P, fr in zip(poses, fracs):
            lt = SL.lean_targets(c, fr * LID_LEAN, base=b0)
            sol = FH.solve(c, side, P, hand, k, seed=dict(seed or {}, **lt), iters=150, restarts=False)
            q = FH.arm_q(sol, side, hand)
            q.update(lt)
            out.append(q)
            errs.append(round(float(sol.pos_err_m) * 1e3, 1))
            seed = q
        c.kin.sync(c.obs["mj_qpos"])
        c.mark(skill="ik", tag=tag, side=side, err_mm=errs, lean=LID_LEAN)
        return out
    return f


def lid_lift_steps(side, after):
    """The lid flip: one blended path, see lid_path. Then the hand backs off toward the person."""
    q = hq(side, LIDF_Q)

    def back(c):
        P = lid_path(c, side)[1][-1]
        R = bagF(c)[1]
        return [Pose(P.p - 0.07 * R[:, 1] - 0.01 * R[:, 2], P.R)]

    cl = (f"{side}_arm", f"{side}_hand", "trunk")
    return [
        Step("lid_reach", FH.JointPath(side, ik_knots(side, lambda c: lid_path(c, side)[1][:2], q, bag_box_arm,
                                                      tag="lid_reach"), T=E("PLB_TLR", 2.0), name="lid_reach", hold_s=0.1),
             lane=side, after=after, overlap_s=0.15),
        Step("lid_open", FH.JointPath(side, lean_knots(side, lambda c: lid_path(c, side)[1][2:], q,
                                                       (0.0, 0.1, 0.3, 0.6, 0.85, 1.0), "lid_open"), T=T_LID, name="lid_open",
                                      hold_s=0.2, claims=cl), lane=side, after="lid_reach"),
        Step("lid_back", FH.JointPath(side, lean_knots(side, back, q, (1.0,), "lid_back"), T=0.7,
                                      name="lid_back", claims=cl), lane=side, after="lid_open"),
    ] if LID_LEAN > 0 else [
        Step("lid_reach", FH.JointPath(side, ik_knots(side, lambda c: lid_path(c, side)[1][:2], q, bag_box_arm,
                                                      tag="lid_reach"), T=E("PLB_TLR", 2.0), name="lid_reach", hold_s=0.1),
             lane=side, after=after, overlap_s=0.15),
        Step("lid_open", FH.JointPath(side, ik_knots(side, lambda c: lid_path(c, side)[1][2:], q, bag_box_arm, via=False,
                                                     tag="lid_open"), T=T_LID, name="lid_open", hold_s=0.2),
             lane=side, after="lid_reach"),
        Step("lid_back", FH.JointPath(side, ik_knots(side, back, q, bag_box_arm, via=False, tag="lid_back"), T=0.7,
                                      name="lid_back"), lane=side, after="lid_open"),
    ]


# ---- the items: library PinchPickPlace with a held trunk lean, gated homes -------------------
PP_LEAN = E("PLB_LEAN", 27.0)        # deg: seated forward lean held for the pick and the set-down
CONT_DEPTH = E("PLB_CDEPTH", 0.012)  # m: the container's pinch this far under its top (pads on its long faces)
CONT_DZ = E("PLB_CDZ", 0.022)        # m: the container is let go with its base this far over the bag's floor (v4:
#   at 20-28 mm the forearm clears the front wall's top; at 8 mm it is 7-9 mm inside it)
CONT_GDY = E("PLB_CGDY", 0.0)        # m: the pinch centre this far off the container's centre, toward the fingers
CONT_Y = E("PLB_CY", 0.0)            # m: the container's place in the bag (bag-local y; v4: 0.164 inner - 0.09 = 37 mm of room per side,
#   which the 147-154 mm long gripping hand uses up)
ITEMS = {"container": ("R", (0.0, CONT_Y)), "juice": ("L", (0.045, 0.0)), "apple": ("L", (-0.045, 0.0))}


def item_goal(name, dz):
    """The item's frame when it is let go: at ITEMS' bag-local xy, its base dz over the bag's floor (container) or over
    the container's top (juice, apple), its attitude as it stands on the table."""
    def g(c):
        gg, o = G(c), c.info["constants"]["objects"]
        lo = float(o[name]["aabb"][0][2])
        base = gg["t"] + dz + (0.0 if name == "container" else float(o["container"]["dims"]["height"]))
        x, y = ITEMS[name][1]
        if name == "apple" and E("PLB_ANEXT", 0) > 0:
            # the apple is set down AGAINST the juice box's side (PLB_AGAP m between them; < 0 = pressed on). Alone
            # on the container the oblate apple rocks without end after any let-go (no rolling resistance: 37-63
            # deg/s for > 4 s) and is never "still"; a second contact damps it. PLB_ABIAS: the descent's measured drift
            # (0: the 12-14 mm seen in dev runs were the keep-outs' push on the down knot, not a drift)
            pb, Rb = bagF(c)
            jl = Rb.T @ (np.asarray(c.scene.obj("juice").pos, float) - pb)
            hx = 0.5 * float(o["juice"]["aabb"][1][0] - o["juice"]["aabb"][0][0])
            ra = 0.5 * float(o["apple"]["aabb"][1][0] - o["apple"]["aabb"][0][0])
            if abs(jl[0]) < gg["W"] / 2 and abs(jl[1]) < gg["D"] / 2 and jl[2] > gg["t"]:
                x, y = float(jl[0]) - hx - ra - E("PLB_AGAP", -0.002) - E("PLB_ABIAS", 0.0), float(jl[1])
                c.mark(skill="apple_goal", x_mm=round(x * 1e3, 1), y_mm=round(y * 1e3, 1), juice_mm=np.round(jl * 1e3, 1).tolist())
        return Pose(bw(c, [x, y, base - lo]), np.asarray(c.scene.obj(name).R, float).copy())
    return g


class WideShape:
    """A PinchShape whose thumb abduction COMMAND is biased outward (commanded at its 61 deg stop the thumb CMC
    sat 3.2 deg short, ~6 mm of tip, which is more than the box's clearance). The pinch frame is the unbiased shape's."""

    def __init__(self, sh, side, bias_deg, ip_open_deg=None, w_grip=0.09):
        self._sh, self._n, self._b = sh, f"{side}_thumb_cmc_abd", math.radians(bias_deg)
        # ip_open_deg (with the shape's fixed 28.6 deg of thumb IP flexion the distal phalanx points 15 deg INWARD and
        # its tip lands on the box's top edge): the thumb IP at this angle while the hand is open (>= w_grip + 15 mm),
        # blended back to the shape's own by w_grip + 2 mm (the pad pinch)
        self._ip, self._ipn, self._wg = ip_open_deg, f"{side}_thumb_ip_flex", w_grip

    def __getattr__(self, k):
        return getattr(self._sh, k)

    def q(self, w, fingers=4):
        d = dict(self._sh.q(w, fingers))
        d[self._n] = d[self._n] + self._b
        if self._ip is not None:
            u = min(1.0, max(0.0, (w - self._wg - 0.002) / 0.013))
            d[self._ipn] = (1.0 - u) * d[self._ipn] + u * math.radians(self._ip)
        return d


class GuardedPP(PP.PinchPickPlace):
    """PinchPickPlace that does not carry on with an item it did not lift (the empty hand went on into the bag
    and tipped it): 35 % into the carry the item must be >= 8 mm over its start height with the hand on it; else the arm
    stays where it is, the hand opens, and the step ends (blackboard[<item>_lifted] = False; the gated Home takes over)."""

    def start(self, ctx):
        # the plan's IK seed (the arm's COMMANDED posture; the juice box's place solve depends on it: see L_home1)
        ctx.mark(skill="guard_pp", event="seed", obj=self.obj, q={n: round(float(v), 4) for sd in "LR" for n, v in commanded(ctx, list(FH.arm_names(ctx.info, sd))).items()})
        pt = getattr(self, "place_trunk", None)
        if pt is not None and self._th is not None:
            # the set-down's trunk posture GIVEN (the stage's lean + a small side lean / turn toward the bag, deg),
            # not solved: the free trunk solve of this goal sits next to a 90 mm local minimum and flipped into it with
            # 0.4 deg of difference in the body's measured rest (dev runs)
            from _lib import seatlean as SL
            tr = [n for n in ctx.cmd.index if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
            home = ctx.blackboard.get("pp_trunk_home") or commanded(ctx, tr)
            lt = SL.lean_targets(ctx, PP_LEAN, base={n: home[n] for n in tr if n in home})
            self._th["place"] = {n: float(lt.get(n, home[n])) + math.radians(pt.get(n, 0.0)) for n in tr}
            ctx.mark(skill="guard_pp", event="place_trunk", obj=self.obj, deg={n: round(math.degrees(v), 1) for n, v in self._th["place"].items()})
        super().start(ctx)
        self._z0, self._ab, self._chk = float(ctx.scene.obj(self.obj).pos[2]), None, False

    def _ik(self, ctx, pose, hand_q, restart):
        # a FIXED arm seed for the trunk-hold solves of an arm that the other arm's step had parked (the juice box):
        # the solve started from the arm's commanded posture = wherever the container step's idle-arm parking had left it
        # (a 0.4 deg difference in the measured rest flipped that parking and with it this plan: place 90 mm off)
        sd = getattr(self, "seed_q", None)
        if sd:
            ctx.kin.set_commanded(sd(ctx) if callable(sd) else sd)
        return super()._ik(ctx, pose, hand_q, restart)

    def step(self, ctx):
        if self._ab is not None:
            u = min(1.0, (ctx.t - self._ab[0]) / 0.4)
            write(ctx, self._ab[1])
            write(ctx, PP.blend_q(self._ab[2], self.q_open, u))
            return self._done(ctx) if u >= 1.0 else Status.RUNNING
        T_open = getattr(self, "T_open", 0.0)
        if self.phase == "open" and T_open > 0:
            # a SLOW let-go (the library's is 0.3 s). The oblate apple, held 3-6 deg tilted, rocked on the container
            # at +-3 deg (50 deg/s, undamped: no rolling resistance) after the 0.3 s let-go and was never "still";
            # opening over T_open lets it settle level against the pads' friction first
            from hoigenbench.skills import motion as _M
            f = self.f_end
            self.y_rel = [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names]
            self._arm(ctx, self.y_rel)
            u = _M.minjerk((ctx.t - self.t0) / T_open)
            write(ctx, PP.blend_q(self.h_rel, self.q_open, u))
            if u >= 1.0:
                ctx.mark(skill=self.name, event="released", T_open=T_open)
                self.phase, self.t0 = "retreat", ctx.t
            return Status.RUNNING
        if self.phase == "retreat" and not getattr(self, "_ret", False) and E("PLB_RETEL", 1) > 0:
            # the library's retreat knot (arm-only IK, 7 cm up) keeps the elbow straight (4 deg)
            # and drops the shoulder girdle (clav_elev 35 -> 13 deg) with the trunk leaned: upper arm on the chest 91-99 N.
            # Here: girdle held, the wrist brought to the same point by elbow + shoulder flexion alone (FK grid)
            self._ret = True
            k, s_ = ctx.kin, self.side
            q4, tgt = dict(self.qs[4]), np.asarray(self.poses[5].p, float)
            best = None
            for de in np.arange(0.0, 0.91, 0.1):
                for df in np.arange(-0.3, 0.51, 0.05):
                    q = dict(q4, **{f"{s_}_elbow_flex": q4[f"{s_}_elbow_flex"] + de, f"{s_}_shoulder_flex": q4[f"{s_}_shoulder_flex"] + df})
                    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(q); k._fk()
                    e = float(np.linalg.norm(np.asarray(k.wrist(s_).p, float) - tgt))
                    if best is None or e < best[0]:
                        best = (e, q, de, df)
            k.sync(ctx.obs["mj_qpos"])
            self.qs[5] = {**self.qs[5], **{n: best[1][n] for n in self.names if n in best[1]}}
            ctx.mark(skill="guard_pp", event="elbow_retreat", obj=self.obj, err_mm=round(best[0] * 1e3, 1), d_elbow=round(best[2], 2), d_flex=round(best[3], 2))
        out = super().step(ctx)
        if self.phase == "carry" and not self._chk and ctx.t - self.t0 >= 0.35 * self.Tc:
            self._chk = True
            dz, F = float(ctx.scene.obj(self.obj).pos[2]) - self._z0, float(self._F(ctx))
            ok = dz >= 0.008 and F >= 0.3
            ctx.blackboard[f"{self.obj}_lifted"] = ok
            ctx.mark(skill="guard_pp", obj=self.obj, lifted=int(ok), dz_mm=round(dz * 1e3, 1), F=round(F, 2))
            if not ok:
                self._ab = (ctx.t, commanded(ctx, list(self.names)), commanded(ctx, list(self.q_open)))
        return out


def _item_ko(name):
    """Keep-outs of an item's pick-and-place. Container: the bag excluded (its 37 mm of room per side is less than the
    keep-out margins). Juice / apple (with the bag excluded the CONTAINER in the bag was still a solid
    capsule: the set-down knots on its top were 20-41 mm off at plan time): PLB_KO "walls" = the bag, the container and
    the other small item as their own geoms (kin.default_keep_outs containers=), "ex" = all three excluded."""
    if name == "container":
        return {"exclude": ("bag",)}
    if name == "apple" and E("PLB_ANEXT", 0) > 0:     # set down against the juice box: its keep-out margin held the
        return {"containers": ("bag", "container"), "exclude": ("juice",)}    # down knot 7-15 mm away
    others = tuple(n for n in ("bag", "container", "juice", "apple") if n != name)
    return {"containers": others} if os.environ.get("PLB_KO", "walls") == "walls" else {"exclude": others}


def item_step(name, after, lead=0.0):
    side = ITEMS[name][0]
    th = {"lean_deg": PP_LEAN, "at": "both", "lead": lead}
    if name == "container":
        def grasp(c):
            g = PP.top_pinch(c, name, across="y", depth=CONT_DEPTH, tilt_deg=E("PLB_CTILT", 0.0))
            g["c"] = g["c"] + CONT_GDY * g["u"]
            return [g]
        cs = os.environ.get("PLB_CSHAPE", "range")
        # (v4, 0.09 m): the pinch must open to the hand's full span to get over the box. Plan time, shape
        # "range" at 111 mm: at depth 12 mm it clears the box by 0.2 / 0.8 mm (thumb / finger side; in dev runs thumb and index
        # tip landed ON the top edges, hand 28 mm high); at depth 6 mm, centred 4 mm toward the fingers, by 4.2 / 1.3 mm.
        # The legacy shape's 113 mm is not real: it commands thumb CMC abduction 78 deg, the joint stops at 61.
        kw = {"shape": (lambda c: PP.PinchShape.of(c, side)) if cs == "legacy" else
              (lambda c: WideShape(PP.PinchShape.of(c, side, in_range=cs), side, E("PLB_CABD", 5.0),
                                         None if E("PLB_CIP", 0.0) > 90 else E("PLB_CIP", 0.0))),
              "open_margin": E("PLB_COPEN", 0.021),
              # with hover 0.02 / apex 0.05 the held container was carried INTO the bag's right wall (bag
              # pushed 190 mm, lid knocked shut). Now: straight up at the pick (mid_obj) to over the rim, across at that
              # height, hover with the base PLB_CHOV over the release height (rim 0.178 - 0.03 + 25 mm), straight down
              "hover": E("PLB_CHOV", 0.173), "apex": E("PLB_CAPEX", 0.02), "v_down": E("PLB_CVD", 0.10),
              "mid_obj": lambda c: np.asarray(c.scene.obj(name).pos, float)[:2].copy()}
    else:
        # at depth 0.02 only the thumb touched the juice box (the chosen candidate is tilted 20 deg: one pad
        # rides ~15 mm higher, at the top edge); the apple's pads belong on its equator (33 mm down), not above it
        dep = E("PLB_JDEP", 0.04) if name == "juice" else E("PLB_ADEP", 0.040)
        # the -20 deg tilted candidate's reach knocked the juice box over (middle finger on its top, 2.5 N);
        # the untilted pinch across y picked it: tilt 0 only
        acr = {"x": ("x",), "y": ("y",), "xy": ("y", "x")}[os.environ.get("PLB_JACR" if name == "juice" else "PLB_AACR", "y" if name == "juice" else "xy")]
        def grasp(c):
            gs = PP.top_pinches(c, name, depth=dep, across=acr, tilts=(0.0,) if E("PLB_ITILT", 0) == 0 else (0.0, 20.0, -20.0))
            if name == "apple" and E("PLB_AFING", 2) > 0:     # a round item: thumb against index + middle (with the
                for g in gs:                                  # box default of 4 only the index tip met it, 8 mm off the
                    g["fingers"] = int(E("PLB_AFING", 2))     # thumb's line: the apple was let go spinning at 63 deg/s)
            return gs
        # the container's carry recipe: straight up at the pick, across over the rim, hover with the base 25 mm
        # over the rim (rim 0.178 - release height 0.078), straight down, set down held, then let go
        kw = {"hover": E("PLB_IHOV", 0.125), "apex": E("PLB_IAPEX", 0.02), "v_down": E("PLB_IVD", 0.10),
              "mid_obj": lambda c: np.asarray(c.scene.obj(name).pos, float)[:2].copy(),
              "pre": E("PLB_IPRE", 0.12), "open_margin": E("PLB_IOPEN", 0.06)}
        # the juice box's and the apple's pinch shape with the thumb kept 10 % of its CMC range off the ends
        # ("natural"; the legacy shape held the left thumb's CMC abduction ON its 60.8 deg end for 20.9 s; now 0 s)
        if os.environ.get("PLB_ISHAPE", "natural") != "legacy":
            kw["shape"] = lambda c: PP.PinchShape.of(c, side, in_range=os.environ.get("PLB_ISHAPE", "natural"))
        if name == "apple":       # at the default 5 x weight (thumb 5.2 N, index tip 2.5 N) the apple slipped at the lift
            kw["grip_load"] = E("PLB_AGRIP", 7.0)
        if E("PLB_IVIA", 1) > 0:
            # the reach's knots (wrist): up behind the table edge, low (the default lap via at the pre pose's
            # height next to the chest was 10 mm out of reach in every run), then ABOVE AND IN FRONT of the item (the
            # fingers came in from the front at the box's height and knocked it over), then straight down
            def via(c):
                from hoigenbench.skills.reach import Reach
                W0, o = np.asarray(c.kin.wrist(side).p, float), np.asarray(c.scene.obj(name).pos, float)
                top = float(c.info["constants"]["objects"][name]["aabb"][1][2])
                # 0.09 -> 0.13 m in front: at 0.09 the middle fingertip brushed the juice box's top on the way up
                # (1.7 N in the baked chain; 4.6 N with 6 mm of difference in the hand's height: box knocked over)
                hi = np.array([o[0], o[1] - E("PLB_IVY", 0.13), o[2] + top + E("PLB_IVZ", 0.26)])
                if W0[2] >= float(c.scene.table_z) + 0.03:
                    return [hi]
                return [np.array([W0[0] + 0.35 * (o[0] - W0[0]), min(W0[1], float(Reach._edge_y(c)) - 0.10),
                                  float(c.scene.table_z) + 0.14]), hi]
            kw["via"] = via
    if E("PLB_IEFF", 1.0) > 0:     # grip effort is sticky at 0.1 after the idle spell (fingers 1 N)
        kw["effort"] = E("PLB_IEFF", 1.0)
    if E("PLB_ISEEK", 1) > 0:      # close the reach end on the measured pose (the hand closed 21-41 mm high;
        kw["seek"] = {"trunk": True, "settle_max": 0.6, "n": 2}       # the container's too, 27 mm high)
    if E("PLB_ITR", 2.0) > 0:
        kw["T_reach"] = E("PLB_ITR", 2.0)
    sk = GuardedPP(side, name, grasp, item_goal(name, CONT_DZ if name == "container" else 0.01),
                           trunk_hold=th, sync=True, timeout_s=20.0,
                   keep_out_kw=_item_ko(name), **kw)
    sk.T_open = E("PLB_AOPEN", 1.5) if name == "apple" else E("PLB_JOPEN", 0.0)
    if name == "juice" and E("PLB_JPLACE", 1) > 0:
        sk.place_trunk = {"Spine1_lat": 1.5, "Spine2_lat": 1.5, "Chest_lat": 1.5, "Chest_rot": E("PLB_JROT", 6.0),
                          **{f"{b_}_flex": E("PLB_JFLEX", -2.0) for b_ in ("Spine1", "Spine2", "Chest")}}
    if name == "juice" and os.environ.get("PLB_PSEED", "park") != "0":
        sk.seed_q = lambda c: {n: v + LSEED_ALL[os.environ.get("PLB_PSEED", "park")].get(n[2:], 0.0) for n, v in REST[side].items()}
    return Step(f"{name}_pp", sk, lane=side, after=after)


class Wait(Skill):
    """Hold for T s (no command): lets the previous home's trunk return settle before the next reach is planned."""
    name = "wait"

    def __init__(self, T):
        self.T, self.claims = T, ()

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class StillWait(Skill):
    """Wait until blackboard[flag] is set (the steadying hand has landed) and the bag has been still (speed below
    v m/s and w deg/s) for hold s; then the zip reach is planned from the bag's measured pose."""
    name = "still_wait"

    def __init__(self, flag, obj="bag", v=0.003, w=1.5, hold=0.3, timeout_s=5.0):
        self.flag, self.obj, self.v, self.w, self.hold, self.timeout_s, self.claims = flag, obj, v, w, hold, timeout_s, ()

    def start(self, ctx):
        self.t0, self.t_ok, self.prev = ctx.t, None, None

    def step(self, ctx):
        o = ctx.scene.obj(self.obj)
        p, R = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
        v = w = 1e9
        if self.prev is not None:
            v = float(np.linalg.norm(p - self.prev[0])) / ctx.dt
            w = math.degrees(math.acos(float(np.clip((np.trace(R @ self.prev[1].T) - 1.0) / 2.0, -1.0, 1.0)))) / ctx.dt
        self.prev = (p, R)
        if ctx.blackboard.get(self.flag) is not None and v < self.v and w < self.w:
            self.t_ok = ctx.t if self.t_ok is None else self.t_ok
        else:
            self.t_ok = None
        if (self.t_ok is not None and ctx.t - self.t_ok >= self.hold) or ctx.t - self.t0 > self.timeout_s - 0.1:
            ctx.mark(skill=self.name, event="still" if self.t_ok is not None else "timeout", waited=round(ctx.t - self.t0, 2),
                     bag_mm=np.round(p * 1e3, 1).tolist(), yaw=round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2))
            return Status.DONE
        return Status.RUNNING


def bag_force(ctx, side):
    """Summed force (N) of a hand's links on the bag's bodies this tick."""
    S = ("Right" if side == "R" else "Left") + "Hand"
    return sum(float(c["force"]) for c in ctx.obs["contacts"]
               if (c["a"].startswith(S) and c["b"].startswith("bag")) or (c["b"].startswith(S) and c["a"].startswith("bag")))


ZORD = E("PLB_ZORD", 1) > 0           # zip back = steadying hand lands first (force-limited), bag still, THEN the reach
F_STEADY = E("PLB_FSTEADY", 3.0)     # N: the steadying touch (the 4 mm position press read 17 N and moved the bag 11 mm / 3 deg)


def gated_home(side, name, after):
    return Step(name, Home(side, T=1.5, trunk=True, gate=after, withdraw="up", v_max=0.7, a_max=4.0, trunk_ramp=True,
                           nom_blend=True, ko_exclude=("bag",)), lane=side, after=after, overlap_s=0.2)


def joint_home(side, name, after, back=True, **kw):
    """The way home after a set-down in the bag: (1) `<name>_back`: the hand comes back over the bag's front wall
    (one arm-only IK knot from the measured wrist, trunk held; without it the joint blend ran the hand through the
    front wall and tipped the bag; JointHome's own retreat solved this displacement 25-49 mm off), then (2)
    _lib/jointhome's planned joint-space home in place of the gated library Home (87 N landing)."""
    from _lib import jointhome as JH

    def back_pose(c):
        c.kin.sync(c.obs["mj_qpos"])
        W, R = c.kin.wrist(side), bagF(c)[1]
        return [Pose(np.asarray(W.p, float) + R @ np.array([0.0, -E("PLB_HRY", 0.17), E("PLB_HRZ", 0.05)]), W.R)]

    hand = lambda c: [commanded(c, [n for n in c.cmd.index if n.startswith(side + "_") and
                                    any(f in n for f in ("thumb", "index", "middle", "ring", "little"))])]
    big = tuple({k: v for k, v in (("shoulder_abd", a_), ("shoulder_flex", f_), ("elbow_flex", e_)) if v}
                for e_ in (0.3, 0.6, 0.9) for f_ in (0.0, 0.3) for a_ in (0.0, 0.3))
    kw = {"T": 1.6, "trunk": True, "retreat": "up", "retreat_m": 0.05, "scene": ("bag", "bag_slider", "bag_lid"), **({} if back else {"bumps": big}), **kw}
    if not back:
        return [Step(name, JH.JointHome(side, gate=after, **kw), lane=side, after=after, overlap_s=0.2)]
    return [Step(name + "_back", FH.JointPath(side, ik_knots(side, back_pose, hand, via=False, tag=name + "_back",
                                                             other_arm=False), T=E("PLB_HRT", 0.9), name=name + "_back"),
                 lane=side, after=after),
            Step(name, JH.JointHome(side, gate=name + "_back", **kw), lane=side, after=name + "_back", overlap_s=0.2)]


# the idle left arm after the container step. PinchPickPlace parks the idle arm clear of the leaning trunk (an IK
# solve from the MEASURED posture) and nothing brought it back: the juice box's plan then seeded its IK from wherever
# that solve had left the arm, and a 10 deg difference in shoulder rotation (library Home vs JointHome before it, same
# commanded rest) made its place solve fail (90.6 mm: the box set down outside the bag). `L_rest1` returns
# the arm to its rest targets (+ PLB_LSEED offsets) on a joint blend, so the juice plan always starts from one posture.
LSEED_ALL = {"0": {}, "rest": {}, "park": {"clav_elev": 0.0775, "clav_prot": -0.0814, "shoulder_flex": 0.1428, "shoulder_abd": 0.056,
                           "shoulder_rot": -0.12, "elbow_flex": 0.126, "forearm_pron": -0.006, "wrist_flex": -0.057,
                           "wrist_dev": 0.017}}
LSEED = LSEED_ALL[os.environ.get("PLB_LSEED", "park")]


LH1_KW = {k: v for k, v in (("v_max", E("PLB_LH1V", 0.0)), ("a_max", E("PLB_LH1A", 0.0))) if v > 0}


def rest_step(side, name, after, T=0.9):
    return Step(name, FH.JointPath(side, lambda c: [{n: v + LSEED.get(n[2:], 0.0) for n, v in REST[side].items()}], T=T, name=name,
                                   claims=(f"{side}_arm",)), lane=side, after=after)


# ---- lid close: a light pinch on the open lid's SIDE edge (thumb on the inner face, index + middle behind), the
# forearm pointing across the bag; the lid is swung shut by turning the hand about the hinge (mostly pronation), let go
# at LC_REL (the thumb needs room over the side wall's rim) while the hand moves on and out: the lid falls the last
# ~20 deg (~0.1 s: inside E6's 0.3 s touch window). A seated lean is held in the knots (the edge is at y 0.36, z 1.02).
LC_R = E("PLB_LCR", 0.10)            # m from the hinge along the lid: where the pinch sits on the side edge
LC_DEPTH = E("PLB_LCD", 0.016)       # m: the pads' centre in from the side edge
LC_REL = math.radians(E("PLB_LCREL", 22.0))
LC_LEAN = E("PLB_LCLEAN", 15.0)      # deg: seated lean held for the lid close
LC_W = 0.008                         # m: the lid plate's thickness (builder)
LC_F = E("PLB_LCF", 2.0)             # N: pinch force on the lid
T_LC = E("PLB_TLC", 1.6)             # s: the swing down


def lid_now(c):
    """The lid's angle (rad). obs has no "extra/bag_lid_q" (stage D's lc_reach failed at start with a KeyError and
    the plan ended): fall back to the lid body's attitude in the bag's frame, then to the commanded LID_OPEN."""
    try:
        return float(np.asarray(c.obs["extra/bag_lid_q"]).ravel()[0])
    except KeyError:
        pass
    try:        # ctx.scene has no "bag_lid" either (the angle fell back to LID_OPEN = 92 with the lid at 120 and the
        import mujoco       # pinch closed on air): read the hinge's coordinate from obs["mj_qpos"]
        m = c.kin.m
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bag_lid_hinge")
        if j >= 0:
            return float(np.asarray(c.obs["mj_qpos"], float)[m.jnt_qposadr[j]])
    except Exception as ex:
        c.mark(skill="lid_now", src="qpos_failed", why=repr(ex)[:80])
    try:
        Rl = bagF(c)[1].T @ np.asarray(c.scene.obj("bag_lid").R, float)
        th = float(math.atan2(-Rl[1, 2], Rl[2, 2]))       # the lid turns about the bag's -x: its z goes to (0, -sin, cos)... sign checked in the mark
        c.mark(skill="lid_now", src="scene", deg=round(math.degrees(th), 1))
        return abs(th)
    except Exception as ex:
        c.mark(skill="lid_now", src="default", why=repr(ex)[:80])
        return LID_OPEN


def lc_pose(c, side, th, out=0.0):
    """Wrist pose of the side-edge pinch with the lid at th: pads LC_DEPTH in from the edge (+ out m outward)."""
    g, R = G(c), bagF(c)[1]
    sx = 1.0 if side == "R" else -1.0
    cpt = lid_pt(c, th, LC_R, -LC_W / 2, sx * (g["ox"] / 2 - 0.002 - LC_DEPTH + out))
    u = R @ np.array([0.0, math.sin(th), math.cos(th)])          # the lid's outer normal: thumb inside, fingers behind
    return PP._wrist_pose(PP.PinchShape.of(c, side), LC_W, cpt, u, -sx * R[:, 0])


def lc_knots(side, rows, tag, lean=None):
    """knots_fn: rows(ctx) -> [(theta, out, aperture)], arm-only IK about the held seated lean (in the knots)."""
    def f(c):
        from _lib import seatlean as SL
        lt = SL.lean_targets(c, LC_LEAN if lean is None else lean)
        shape = PP.PinchShape.of(c, side)
        rs = list(rows(c))
        k = ko(c, side, bag_box_arm(c), other_arm=False)
        key = "lc_seed"
        if key not in c.blackboard:
            hq0 = shape.q(rs[0][2], 2)
            s0 = FH.solve(c, side, lc_pose(c, side, rs[0][0], rs[0][1]), hq0, k, seed=lt, iters=300, restarts=True)
            c.blackboard[key] = FH.arm_q(s0, side, hq0)
        seed, out, errs = dict(c.blackboard[key], **lt), [], []
        for th, o, ap in rs:
            hq_ = shape.q(ap, 2)
            sol = FH.solve(c, side, lc_pose(c, side, th, o), hq_, k, seed=seed, iters=200, restarts=False)
            q = FH.arm_q(sol, side, hq_)
            q.update(lt)
            out.append(q)
            errs.append(round(float(sol.pos_err_m) * 1e3, 1))
            seed = q
        c.blackboard[key] = out[-1]
        c.kin.sync(c.obs["mj_qpos"])
        c.mark(skill="ik", tag=tag, side=side, err_mm=errs)
        return out
    return f


def lid_close_steps(side, after):
    w_open = LC_W + 0.04
    key = "lc_ap"
    cl = (f"{side}_arm", f"{side}_hand", "trunk")
    th0 = lambda c: c.blackboard.setdefault("lc_th0", lid_now(c))
    g_close = lambda c: c.blackboard.get(key, LC_W)
    n = 6
    swing = lambda c: [(th0(c) + (LC_REL - th0(c)) * i / n, 0.0, g_close(c)) for i in range(1, n + 1)]
    out = lambda c: [(LC_REL - math.radians(6.0), 0.02, w_open), (LC_REL - math.radians(8.0), 0.08, w_open)]
    return [
        Step("lc_reach", FH.JointPath(side, lc_knots(side, lambda c: [(th0(c), 0.07, w_open), (th0(c), 0.0, w_open)],
                                                     "lc_reach"), T=1.8, name="lc_reach", claims=cl),
             lane=side, after=after, overlap_s=0.15),
        Step("lc_close", PinchClose(side, ("bag_lid",), w_open, key, f_set=LC_F, fingers=2), lane=side + "_hand",
             after="lc_reach"),
        Step("lc_swing", FH.JointPath(side, lc_knots(side, swing, "lc_swing"), T=T_LC, name="lc_swing", claims=cl,
                                      hold_s=0.0), lane=side, after="lc_close"),
        Step("lc_out", FH.JointPath(side, lc_knots(side, out, "lc_out"), T=0.45, name="lc_out", claims=cl),
             lane=side, after="lc_swing"),
    ]


def ik_table(ctx):
    """Dev: IK errors of candidate poses (marks), no motion."""
    from hoigenbench.skills.executor import Plan as _P
    g = G(ctx)
    res = []
    R = bagF(ctx)[1]
    for yl in (-0.075, -0.06, -0.04, -0.02):
        for zl in (0.05, 0.09, 0.13):
            for fu in (0.0, 0.4):
                n, f = R[:, 0], R @ [0.0, 1.0, fu]
                P = palm_pose("L", bw(ctx, [-g["ox"] / 2, yl, zl]), f, n)
                s_ = FH.solve(ctx, "L", P, hq("L", FLAT_Q), FH.keep_outs(ctx, "L"), iters=300)
                res.append((yl, zl, fu, round(float(s_.pos_err_m) * 1e3, 1)))
    ctx.mark(skill="iktab", palm=res)
    return _P(Step("w", FH.JointPath("R", lambda c: [commanded(c, ["R_elbow_flex"])], T=0.2), lane="R"))
    shape = PP.PinchShape.of(ctx, "R")
    p, R = bagF(ctx)
    res = []
    for q_ in (g["travel"], Q_OPEN_END):
        c = pull_c(ctx, q_)
        for tl in (0, 20, 40, 60, 80, 90):
            a = R @ np.array([0.0, math.cos(math.radians(tl)), -math.sin(math.radians(tl))])
            for sg in (1.0, -1.0):
                P = PP._wrist_pose(shape, PULL_W, c, sg * R[:, 0], a)
                for kk in ("arm", "none"):
                    k = ko(ctx, "R", bag_box_arm(ctx) if kk == "arm" else ())
                    (q, s), = FH.chain(ctx, "R", [P], [shape.q(PULL_W + 0.03, 1)], k, iters=200)
                    res.append((round(q_ * 1e3), tl, sg, kk, round(float(s.pos_err_m) * 1e3, 1)))
    ctx.mark(skill="iktab", pull=res)
    return _P(Step("w", FH.JointPath("R", lambda c: [commanded(c, ["R_elbow_flex"])], T=0.2), lane="R"))


# ---- lid close by hooked fingers (pack_handbag's lid_close_poses / lid_close_knots): from the 120 deg stop the side
# edge is out of reach, so the curled index + middle tips go over the lid's free edge, down behind it, and follow
# its edge circle toward the body and down to shut; ONE cached seated lean, every knot solved once (arm only) and checked.
REST = {}
HK_Q = dict(FLAT_Q, **{f"{f_}_{j}": v for f_ in ("index", "middle", "ring", "little")
                       for j, v in (("mcp_flex", E("PLB_HKM", 0.4)), ("curl", E("PLB_HKC", 0.6)))})
HK_DEG = (105.0, 90.0, 72.0, 55.0, 38.0, 20.0, 6.0, 0.0)
HK_X = E("PLB_HKX", 0.09)            # m, bag-local x of the finger tips on the lid
HK_R = E("PLB_HKR", 0.030)           # m: the tips this far in from the lid's free edge
HK_IN = E("PLB_HKIN", 0.006)         # m: tips commanded this far into the lid's outer face
HK_LEAN = E("PLB_HKLEAN", 31.0)      # deg: seated lean held for the stroke (plan time: at 30 every knot <= 4.4 mm; 25: 27 mm)
HK_LEAN2 = E("PLB_HKLEAN2", 8.0)     # deg: the lean left after the lid is shut (the zip reach starts from it)
HK_EL = E("PLB_HKEL", -20.0)         # deg: the hand pitched down (negative: up; the 120 deg knot needs it)
HK_YAW = E("PLB_HKYAW", 30.0)        # deg: the hand yawed toward the midline


def set_rest(ctx):
    for sd in ("R", "L"):
        REST[sd] = commanded(ctx, list(FH.arm_names(ctx.info, sd)))
    REST["T"] = commanded(ctx, [n_ for n_ in ctx.cmd.index if n_.split("_")[0] in ("Spine1", "Spine2", "Chest")])


def slider_now(c):
    import mujoco
    m = c.kin.m
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bag_slider_slide")
    return float(np.asarray(c.obs["mj_qpos"], float)[m.jnt_qposadr[j]])


HK2_Q = dict(FLAT_Q, **{f"{f_}_{j}": v for f_ in ("index", "middle", "ring", "little")
                        for j, v in (("mcp_flex", E("PLB_HK2M", 0.6)), ("curl", E("PLB_HK2C", 0.7)))})   # the real hook (tips point back)
HK2_Q.update(thumb_cmc_flex=E("PLB_HK2TF", 0.0), thumb_cmc_abd=E("PLB_HK2TA", 0.0), thumb_cmc_opp=E("PLB_HK2TO", 0.0),
             thumb_mcp_flex=0.1, thumb_ip_flex=0.1)     # FLAT_Q's thumb hung under the palm and caught the lid from 38 deg on
HK2_EL = E("PLB_HK2EL", 20.0)
HK2_R = E("PLB_HK2R", 0.045)
HK_MID = E("PLB_HKMID", 92.0)        # deg: where the first (far-reach) hand shape leaves the lid (it stays open at 76-104 deg)


def hook_pt(c, deg, dy=0.0, dz=0.0, side="R", r=None):
    g, R = G(c), bagF(c)[1]
    a = math.radians(deg)
    hinge = bw(c, [HK_X if side == "R" else -HK_X, g["oy"] / 2, g["zt"]])
    e_r = -math.cos(a) * R[:, 1] + math.sin(a) * R[:, 2]
    n_o = math.sin(a) * R[:, 1] + math.cos(a) * R[:, 2]
    return hinge + (g["oy"] - (HK_R if r is None else r)) * e_r + (LC_W + 0.008 - HK_IN) * n_o + dy * R[:, 1] + dz * R[:, 2]


def hook_poses(c, side, pts, q=None, el=None):
    R = bagF(c)[1]
    pf = dd.pad_frame(c, side, hq(side, HK_Q if q is None else q), fingers=("Index", "Middle"), point="tips")
    el = -math.radians(HK_EL if el is None else el)
    f = math.cos(el) * R[:, 1] + math.sin(el) * R[:, 2]
    nn = math.sin(el) * R[:, 1] - math.cos(el) * R[:, 2]
    Rh = FH.rot_about(R[:, 2], math.radians(HK_YAW) * (1.0 if side == "R" else -1.0))
    f, nn = Rh @ f, Rh @ nn
    return [dd.pad_pose(pf, pt, nn, f, 0.0, n_w=nn) for pt in pts]


HK_MODE = os.environ.get("PLB_HKMODE", "hook")   # "side": flat fingers behind the lid from the bag's side, forearm
#   across, the hand turns with the lid (pronation); "hook": pack_handbag's hook over the free edge (120 deg knot out of reach:
#   6.7-47 mm short at a 30 deg lean)
SD_R = E("PLB_SDR", 0.10)            # m from the hinge: where the pads sit on the lid's outer face
SD_D = E("PLB_SDD", 0.04)            # m: the pads' centre in from the lid's side edge
SD_IN = E("PLB_SDIN", 0.003)         # m: pads commanded into the face


def side_poses(c, side, rows):
    """rows [(deg, off along the outer normal, off outward along x)] -> wrist poses: index + middle pads on the lid's OUTER
    face SD_R from the hinge, fingers pointing across the bag (-x for R), the palm facing the lid."""
    g, R = G(c), bagF(c)[1]
    sx = 1.0 if side == "R" else -1.0
    pf = dd.pad_frame(c, side, hq(side, FLAT_Q), fingers=("Index", "Middle"))
    out = []
    for deg, off, dx in rows:
        th = math.radians(deg)
        n_o = R @ np.array([0.0, math.sin(th), math.cos(th)])
        pt = lid_pt(c, th, SD_R, -(LC_W - SD_IN + off), sx * (g["ox"] / 2 - SD_D + dx))
        out.append(dd.pad_pose(pf, pt, -n_o, -sx * R[:, 0], 0.0))
    return out


def side_knots(c, side, lean=None):
    """-> (reach knots, shut knots, back knots, errs mm), solved once on one held lean (arm only)."""
    if "hk_knots" in c.blackboard:
        return c.blackboard["hk_knots"]
    from _lib import seatlean as SL
    q, R = hq(side, FLAT_Q), bagF(c)[1]
    a0 = math.degrees(lid_now(c))
    degs = [a0] + [d_ for d_ in HK_DEG if d_ < a0 - 5.0]
    lean = HK_LEAN if lean is None else lean
    lt = SL.lean_targets(c, lean, base=REST["T"])
    k = FH.keep_outs(c, side, other_arm=False) if os.environ.get("PLB_HKKO", "1") == "1" else ()

    def chain(poses, seed):
        out_ = []
        for P_ in poses:
            s_ = FH.solve(c, side, P_, q, k, seed=dict(seed, **lt), iters=150, restarts=False, trunk=False)
            seed = dict(FH.arm_q(s_, side, q), **lt)
            out_.append((seed, s_))
        return out_
    Ps = side_poses(c, side, [(d_, 0.0, 0.0) for d_ in degs[:-1]] + [(0.0, -E("PLB_HKP", 0.003), 0.0)])
    s0 = FH.solve(c, side, Ps[0], q, k, seed=dict(REST[side], **lt), iters=300, restarts=True, trunk=False)
    q0 = dict(FH.arm_q(s0, side, q), **lt)
    arc = [(q0, s0)] + chain(Ps[1:], q0)
    app = side_poses(c, side, [(a0, 0.03, 0.02), (a0, 0.04, 0.12)])
    P2 = app[-1]
    app.append(Pose(P2.p - 0.14 * R[:, 1] - 0.03 * R[:, 2] + 0.03 * R[:, 0] * (1.0 if side == "R" else -1.0), P2.R))
    rch = chain(app, q0)[::-1]
    P1 = Ps[-1]
    bk = chain([Pose(P1.p + 0.04 * R[:, 2], P1.R)], arc[-1][0])
    errs = [round(float(s_.pos_err_m) * 1e3, 1) for _, s_ in rch + arc + bk]
    c.kin.sync(c.obs["mj_qpos"])
    jd = lambda j_: [round(math.degrees(k_.get(f"{side}_{j_}", 0.0))) for k_, _ in rch + arc]
    c.mark(skill="ik", tag="hook", side=side, lid_deg=round(a0, 1), lean=lean, err_mm=errs, abd=jd("shoulder_abd"),
           pron=jd("forearm_pron"), wf=jd("wrist_flex"), wd=jd("wrist_dev"))
    full = lambda k_: dict(dict(k_, **q), **lt)
    c.blackboard["hk_knots"] = ([full(k_) for k_, _ in rch], [full(k_) for k_, _ in arc[1:]], [full(k_) for k_, _ in bk], errs)
    return c.blackboard["hk_knots"]


HK2_DEG = (88.0, 72.0, 55.0, 38.0, 20.0, 6.0, 0.0)
HK2_SWEEP = tuple(float(v) for v in os.environ.get("PLB_HK2DEG", "30").split(","))


def hook_knots(c, side, lean=None):
    if HK_MODE == "side":
        return side_knots(c, side, lean)
    return hook_knots_edge(c, side, lean)


def hook_knots_edge(c, side, lean=None):
    """-> (reach knots, shut knots, back knots, errs mm); solved once from the rest seed on one held lean."""
    if "hk_knots" in c.blackboard:
        return c.blackboard["hk_knots"]
    from _lib import seatlean as SL
    q, R = hq(side, HK_Q), bagF(c)[1]
    a0 = math.degrees(lid_now(c))
    degs = [a0] + [d_ for d_ in HK_DEG if d_ < a0 - 5.0]
    Ps = hook_poses(c, side, [hook_pt(c, d_, side=side) for d_ in degs[:-1]] + [hook_pt(c, 0.0, dz=-E("PLB_HKP", 0.003), side=side)])
    lt = SL.lean_targets(c, HK_LEAN if lean is None else lean, base=REST["T"])
    k = FH.keep_outs(c, side, other_arm=False) if os.environ.get("PLB_HKKO", "1") == "1" else ()
    s0 = FH.solve(c, side, Ps[0], q, k, seed=dict(REST[side], **lt), iters=300, restarts=True, trunk=False)
    q0 = dict(FH.arm_q(s0, side, q), **lt)
    def chain(poses, seed):          # FH.chain drops the trunk from the seed after its first solve: carry the lean
        out_ = []
        for P_ in poses:
            s_ = FH.solve(c, side, P_, q, k, seed=dict(seed, **lt), iters=150, restarts=False, trunk=False)
            seed = dict(FH.arm_q(s_, side, q), **lt)
            out_.append((seed, s_))
        return out_
    arc = [(q0, s0)] + chain(Ps[1:], q0)
    P0, P1 = Ps[0], Ps[-1]
    a_ = math.radians(a0)       # the way in: from the front and above, then down ALONG the lid behind its free edge
    e_r, n_o = -math.cos(a_) * R[:, 1] + math.sin(a_) * R[:, 2], math.sin(a_) * R[:, 1] + math.cos(a_) * R[:, 2]
    up = P0.p + (HK_R + E("PLB_HKAU", 0.02)) * e_r + 0.008 * n_o
    app = [Pose(up, P0.R), Pose(up - 0.10 * R[:, 1] + 0.03 * R[:, 2], P0.R)]
    rch = chain(app, q0)[::-1]
    lt_full, vf = dict(lt), E("PLB_HKVF", 0.5)     # half of the lean is taken by the via (0: the whole 31 deg in the reach's last ~1 s, 60 deg/s summed over 0.25 s; 0.5: 29 deg/s)
    c.kin.sync(c.obs["mj_qpos"])
    c.kin.set_commanded(c.cmd.targets)
    v = lap_via(c, side, app[-1])      # over the table's edge first, on a part of the lean
    via = []
    if v is not None:
        from hoigenbench.skills.motion import _exp, _rotvec
        W0 = c.kin.wrist(side)
        v = Pose(v.p + np.array([0.0, E("PLB_HKVY", 0.0), E("PLB_HKVZ", -0.05)]), _exp(E("PLB_HKVR", 0.5) * _rotvec(app[-1].R @ W0.R.T)) @ W0.R)
        lt = {n_: REST["T"][n_] + vf * (lt_full[n_] - REST["T"][n_]) for n_ in lt_full}
        via = chain([v], dict(REST[side]))
        ab = f"{side}_shoulder_abd"      # elbow out over the lap (the solved via tucks it across the chest: abd -23 deg, 76 N)
        via[0][0][ab] = via[0][0].get(ab, 0.0) + E("PLB_HKVAB", 0.45)
    lt = SL.lean_targets(c, HK_LEAN2, base=REST["T"])     # the way out: up off the shut lid while the trunk comes back
    bk = chain([Pose(P1.p - 0.03 * R[:, 1] + 0.05 * R[:, 2], P1.R)], arc[-1][0])
    lt = lt_full
    errs = [round(float(s_.pos_err_m) * 1e3, 1) for _, s_ in via + rch + arc + bk]
    q_keep, q = q, hq(side, HK2_Q)       # plan-time check of the second hand shape's stroke (HK_MID -> 0)
    P2 = hook_poses(c, side, [hook_pt(c, d_, side=side, r=HK2_R) for d_ in (HK_MID,) + HK2_DEG], HK2_Q, HK2_EL)
    errs2 = [round(float(s_.pos_err_m) * 1e3, 1) for _, s_ in chain(P2, arc[1][0])]
    q = q_keep
    c.mark(skill="ik", tag="hook2", side=side, err_mm=errs2)
    c.kin.sync(c.obs["mj_qpos"])
    c.mark(skill="ik", tag="hook", side=side, lid_deg=round(a0, 1), lean=HK_LEAN if lean is None else lean, err_mm=errs,
           abd=[round(math.degrees(k_.get(f"{side}_shoulder_abd", 0.0))) for k_, _ in rch + arc])
    full = lambda k_: dict(k_, **q)       # each knot carries the trunk it was solved on
    c.blackboard["hk_knots"] = ([full(k_) for k_, _ in via + rch], [full(k_) for k_, _ in arc], [full(k_) for k_, _ in bk], errs)
    return c.blackboard["hk_knots"]


def hook_servo_steps(side, after):
    """The open-loop knots left the hand ~30 mm short at the lid's edge (trunk 2 deg short of the lean + arm sag): the
    edge ended in the crook of the fingers, which hooked the shut lid's front and tipped the bag 15 deg. So: reach by the solved
    knots (via + the far approach), then _lib/tipservo on the MEASURED tip point, arm only on the held lean."""
    from _lib.tipservo import TipServo
    cl = (f"{side}_arm", f"{side}_hand", "trunk")
    q = hq(side, HK_Q)

    def info(c):
        if "hk_servo" not in c.blackboard:
            kn = hook_knots(c, side)
            a0 = math.degrees(lid_now(c))
            pt0 = hook_pt(c, a0, side=side)
            P0 = hook_poses(c, side, [pt0])[0]
            lt = {n_: kn[1][0][n_] for n_ in REST["T"] if n_ in kn[1][0]}
            c.blackboard["hk_servo"] = (a0, np.asarray(P0.R, float), np.asarray(P0.R, float).T @ (pt0 - np.asarray(P0.p, float)), lt)
        return c.blackboard["hk_servo"]

    def wps(c):
        a0, Rw, _, _ = info(c)
        R = bagF(c)[1]
        jc = E("PLB_HKJC", 0.0)        # (at 20 the servo IK ends 44-92 mm out and the lid stays open: OFF); the servo's IK let the shoulder adduct 20 -> -6 deg at arm's length (chest 94 N, 0.67 s):
        if jc > 0:                      # make abduction changes costly while the hand works on the lid (pack_handbag's lidc_jc)
            c.blackboard["hk_jc_old"] = c.kin.solve_defaults.get("joint_cost")
            c.kin.solve_defaults["joint_cost"] = {"shoulder_abd": jc}
        a_ = math.radians(a0)
        e_r, n_o = -math.cos(a_) * R[:, 1] + math.sin(a_) * R[:, 2], math.sin(a_) * R[:, 1] + math.cos(a_) * R[:, 2]
        pt0 = hook_pt(c, a0, side=side)
        out = [{"p": pt0 + (HK_R + E("PLB_HKAU", 0.02)) * e_r + 0.008 * n_o, "R": Rw, "T": E("PLB_HKT0", 0.8), "servo": 2},
               {"p": pt0, "R": Rw, "T": 0.5, "servo": 1}]
        if os.environ.get("PLB_HKPATH", "two") == "two":
            # the far-reach shape (hand pitched up, tips pointing down and FORWARD) only works while the lid leans
            # back: below ~90 deg the lid's edge runs up the finger into the palm (bag tipped 14 deg). So this shape only
            # brings the lid into its stay-open window (HK_MID); lc_swing2 re-hooks with the real hook and shuts it.
            pm = hook_pt(c, HK_MID, side=side)
            return out + [{"p": pm, "R": Rw, "T": E("PLB_HKT1", 0.6)},
                          # straight up and a little toward the body: below ~100 deg the finger crosses the lid's plane at
                          # its edge, so any move away from the body pushes the lid back open (96 -> 107 deg)
                          {"p": pm - E("PLB_HKOY", 0.012) * R[:, 1] + E("PLB_HKUP", 0.08) * R[:, 2], "R": Rw, "T": 0.5}]
        if os.environ.get("PLB_HKPATH", "two") == "pull":
            # following the edge circle with the curled tips wedged the lid's edge between the phalanges (39 N) and
            # tipped the bag 30 deg. Instead: ONE level pull toward the body at the hooking height; the tips slide up the
            # lid's outer face and leave its edge at ~50-60 deg, the lid falls shut, the hand comes down on it.
            end = hook_pt(c, 0.0, side=side)
            y = lambda v_: pt0 + (float((end - pt0) @ R[:, 1]) * v_) * R[:, 1]
            out += [{"p": y(E("PLB_HKY1", 0.45)), "R": Rw, "T": E("PLB_HKT1", 0.6)},
                    {"p": y(E("PLB_HKY2", 0.92)), "R": Rw, "T": E("PLB_HKT2", 0.6)},
                    {"p": hook_pt(c, 0.0, dz=-E("PLB_HKP", 0.003), side=side), "R": Rw, "T": E("PLB_HKT3", 0.6), "servo": 1}]
            return out
        out += [{"p": hook_pt(c, d_, side=side), "R": Rw, "T": E("PLB_HKT", 0.3)} for d_ in HK_DEG[:-1] if d_ < a0 - 5.0]
        out += [{"p": hook_pt(c, 0.0, dz=-E("PLB_HKP", 0.003), side=side), "R": Rw, "T": 0.4}]
        return out
    q2 = hq(side, HK2_Q)

    def info2(c):
        if "hk_servo2" not in c.blackboard:
            pt0 = hook_pt(c, 90.0, side=side, r=HK2_R)
            P0 = hook_poses(c, side, [pt0], HK2_Q, HK2_EL)[0]
            c.blackboard["hk_servo2"] = (np.asarray(P0.R, float), np.asarray(P0.R, float).T @ (pt0 - np.asarray(P0.p, float)))
        return c.blackboard["hk_servo2"]

    def wps2(c):
        Rw, R = info2(c)[0], bagF(c)[1]
        a0 = math.degrees(lid_now(c))
        a_ = math.radians(a0)
        e_r, n_o = -math.cos(a_) * R[:, 1] + math.sin(a_) * R[:, 2], math.sin(a_) * R[:, 1] + math.cos(a_) * R[:, 2]
        pt0 = hook_pt(c, a0, side=side, r=HK2_R)
        c.mark(skill="lc_swing2", event="lid", deg=round(a0, 1))
        out = [{"p": pt0 + (HK2_R + 0.07) * e_r + 0.02 * n_o, "R": Rw, "T": E("PLB_HK2T0", 0.7)},     # re-shape well above the edge
               {"p": pt0 + (HK2_R + 0.02) * e_r + 0.012 * n_o, "R": Rw, "T": 0.4, "servo": 1},
               {"p": pt0, "R": Rw, "T": 0.45, "servo": 1}]
        # with a stop at every 16 deg the lid outran the hand from 74 deg (no touch for 0.7 s before it shut: E6 would
        # not count). One sweep to 30 deg (the chord runs <= 17 mm inside the tips' circle), then down onto the shut lid.
        out += [{"p": hook_pt(c, d_, side=side, r=HK2_R), "R": Rw, "T": E("PLB_HK2T", 0.6)} for d_ in HK2_SWEEP if d_ < a0 - 5.0]
        out += [{"p": hook_pt(c, 0.0, dz=-E("PLB_HKP", 0.003), side=side, r=HK2_R), "R": Rw, "T": E("PLB_HK2T3", 0.3), "servo": 1}]
        ab, ef = E("PLB_HK2AB", 0.5), E("PLB_HK2EF", 0.6)     # (0.3, 0.3): 62 N; (0.5, 0.6): 40 N
        if ab or ef:
            # the sweep's IK (seeded at the posture before it) brought the hand back by ADDUCTING the shoulder
            # (abd 21 -> -13 deg, girdle 22 -> -5 deg in 0.4 s): upper arm on the chest, 88 N tap at 59.4 s. Seed the
            # sweep and the last knot with the elbow out and bent instead (tipservo wp key "seed")
            sd = commanded(c, list(FH.arm_names(c.info, side)))
            sd[f"{side}_shoulder_abd"] += ab
            sd[f"{side}_elbow_flex"] += ef
            for w_ in out[3:]:
                w_["seed"] = dict(sd)
        return out
    two = [Step("lc_swing2", TipServo(side, wps2, lambda c: info2(c)[1], q2, ko=(), name="lc_swing2", trunk=lambda c: info(c)[3]),
                lane=side, after="lc_swing")] if os.environ.get("PLB_HKPATH", "two") == "two" else []
    last = "lc_swing2" if two else "lc_swing"
    return [
        Step("lc_reach", FH.JointPath(side, lambda c: hook_knots(c, side)[0][:-1], T=E("PLB_HKTR", 2.4), name="lc_reach", hold_s=0.1,
                                      claims=cl), lane=side, after=after, overlap_s=0.15),
        Step("lc_swing", TipServo(side, wps, lambda c: info(c)[2], q, ko=(), name="lc_swing", trunk=lambda c: info(c)[3]),
             lane=side, after="lc_reach"), *two,
        Step("lc_out", FH.JointPath(side, lambda c: hook_knots(c, side)[2], T=E("PLB_HKTO", 2.2), name="lc_out", claims=cl),
             lane=side, after=last),
    ]


def hook_steps(side, after):
    if os.environ.get("PLB_HKSERVO", "1") == "1":
        return hook_servo_steps(side, after)
    kn = lambda i: (lambda c: hook_knots(c, side)[i])
    cl = (f"{side}_arm", f"{side}_hand", "trunk")
    return [
        Step("lc_reach", FH.JointPath(side, kn(0), T=E("PLB_HKTR", 2.4), name="lc_reach", hold_s=0.1, claims=cl), lane=side,
             after=after, overlap_s=0.15),
        Step("lc_swing", FH.JointPath(side, kn(1), T=E("PLB_HKT", 1.6), name="lc_swing", hold_s=0.4, claims=cl), lane=side,
             after="lc_reach"),
        Step("lc_out", FH.JointPath(side, kn(2), T=E("PLB_HKTO", 2.2), name="lc_out", claims=cl), lane=side, after="lc_swing"),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        leaf_consts(ctx)
        set_rest(ctx)
        if STAGE == "ik":
            return ik_table(ctx)
        if STAGE == "Z":      # DEV ONLY (resumed from a snapshot at the end of lc_out): the zip back alone
            ctx.blackboard["pull_R"] = (40.0, -1.0)      # as chosen at t = 0 in the full run
            return Plan(*zip_steps("R", "L", None, G(ctx)["travel"], "zip", None, None))
        if STAGE == "A0":
            return Plan(*zip_steps("R", "L", G(ctx)["travel"], Q_OPEN_END, "unzip", None, None),
                        Step("R_home1", Home("R", T=1.5), lane="R", after="unzip_back", overlap_s=0.1))
        steps = zip_steps("R", "L", G(ctx)["travel"], Q_OPEN_END, "unzip", None, None)
        steps += lid_lift_steps("R", "unzip_back")
        last_R = "lid_back"
        if STAGE == "B":      # the container only (the 15 mm fit in the bag is the main risk)
            steps += [Step("L_home1", Home("L", T=1.5), lane="L", after="unzip_unsteady", overlap_s=0.2),
                      item_step("container", last_R), gated_home("R", "R_home1", "container_pp")]
            return Plan(*steps)
        if STAGE == "J":      # container, R home, then the juice box
            steps += [Step("L_home1", Home("L", T=1.5), lane="L", after="unzip_unsteady", overlap_s=0.2),
                      item_step("container", last_R), *joint_home("R", "R_home1", "container_pp", back=False),
                      Step("settle1", Wait(E("PLB_SETTLE", 0.5)), lane="wait", after="R_home1"),
                      item_step("juice", "settle1"), *joint_home("L", "L_home2", "juice_pp", back=False)]
            return Plan(*steps)
        if STAGE == "C":      # the juice box and the apple into the bag (no container yet)
            steps += [Step("R_home1", Home("R", T=1.5), lane="R", after=last_R, overlap_s=0.2),
                      item_step("juice", "lid_back"), item_step("apple", "juice_pp"),
                      gated_home("L", "L_home1", "apple_pp")]
            return Plan(*steps)
        if STAGE in ("D", "F", "P"):   # D: lid close + zip back (no items); F: the whole task
            last_L = "unzip_unsteady"
            if STAGE in ("F", "P"):
                steps += [*(joint_home("L", "L_home1", last_L, back=False, trunk=False)
                            if os.environ.get("PLB_LH1", "joint") == "joint" else
                            [Step("L_home1", Home("L", T=1.5, **LH1_KW), lane="L", after=last_L, overlap_s=0.2)]),
                          item_step("container", last_R), *joint_home("R", "R_home1", "container_pp", back=False),
                          Step("settle1", Wait(E("PLB_SETTLE", 0.5)), lane="wait", after="R_home1"),
                          *([rest_step("L", "L_rest1", "container_pp")] if E("PLB_LREST", 1) > 0 else []),
                          item_step("juice", "settle1"), item_step("apple", "juice_pp"),
                          *joint_home("L", "L_home2", "apple_pp", back=False)]
                last_R, last_L = "R_home1", "L_home2"
                if STAGE == "P" or os.environ.get("PLB_FCUT"):
                    # the juice / apple steps park the idle right arm clear of the leaning trunk and leave it there
                    # (R wrist 73 mm from its start at the end): bring it home too
                    if E("PLB_RH2", 1) > 0:
                        steps += joint_home("R", "R_home2", "L_home2", back=False)
                    return Plan(*steps)
            else:
                steps += [Step("L_home1", Home("L", T=1.5), lane="L", after=last_L, overlap_s=0.2),
                          *joint_home("R", "R_home1", last_R, back=False)]      # D starts the lid close from home, as F does
                last_R, last_L = "R_home1", "L_home1"
            if STAGE == "F":
                steps += joint_home("R", "R_home2", "L_home2", back=False)
                last_R = "R_home2"
            steps += (hook_steps if os.environ.get("PLB_LC", "hook") == "hook" else lid_close_steps)("R", last_R)
            if os.environ.get("PLB_DCUT") == "lc":
                return Plan(*steps)
            steps += zip_steps("R", "L", None, G(ctx)["travel"], "zip", "lc_out", "lc_out")
            if os.environ.get("PLB_HOME3", "joint") == "joint":      # planned joint-space homes
                steps += joint_home("R", "R_home3", "zip_back", back=False) + joint_home("L", "L_home3", "zip_unsteady", back=False, trunk=False)
            else:
                steps += [Step("R_home3", Home("R", T=1.5, trunk=True, withdraw="up", v_max=0.7, a_max=4.0, trunk_ramp=True,
                                               nom_blend=True), lane="R", after="zip_back", overlap_s=0.2),
                          Step("L_home3", Home("L", T=1.5, v_max=0.7, a_max=4.0), lane="L", after="zip_unsteady",
                               overlap_s=0.2)]
            return Plan(*steps)
        if STAGE == "A":
            steps += [Step("R_home1", Home("R", T=1.5), lane="R", after=last_R, overlap_s=0.2),
                      Step("L_home1", Home("L", T=1.5), lane="L", after="unzip_unsteady", overlap_s=0.2)]
            return Plan(*steps)
        return Plan(*steps)


FH.dump_log_hook(Policy)
