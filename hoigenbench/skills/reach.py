"""Reach: transport one hand to a wrist pose (or a moving goal) with a coarticulated hand preshape; Home.

    Reach(side="L", goal=lambda ctx: hs.wrist_for(ctx.scene.obj("bottle"), region=(0.05, None)),
          shape=hs, size=0.068, T=None, trunk=True, standoff=0.05, obj="bottle", via=None)
    goal may return candidates ([Pose] / [(az, Pose)]): the one the IK reaches whose approach continues the transport
    most directly is kept. via: a world point (or ctx -> point) the transport passes near (an arc over an object).

Behaviour (human reach-to-grasp, Jeannerod 1984; the reference's motion.plan_reach_to_grasp is the model):
* One wrist path from the commanded pose to the goal made of overlapping minimum-jerk submovements (motion.PoseTrack,
  summed displacements, so the via-points blend into one curved movement with no stop): over and in (when the hand
  starts below / behind the table edge it first rises to `clear_z` over the table top), then a straight final approach
  of `standoff` m along `shape.approach_dir_local` (the C-approach of the wrap); timed T = reach_duration(distance).
* The hand opens to its maximum grip aperture (0.75 x size + 35 mm, bisected on HandModel.aperture_m when available)
  at 65 % of the movement and settles to the preshape (shape.at(0)) by 90 %; it does NOT close here.
* Closed loop without stop-go: the goal is re-evaluated each tick and a moved goal shifts the remaining path
  (PoseTrack.shift_goal over the remaining time); once the planned wrist is slow and nothing touches the hand, the
  measured wrist error is integrated into the command (the reference's homing term; never a re-plan with a stop).
* IK every tick through Kin.solve with keep-outs (table under the forearm and hand, the objects not being grasped);
  `trunk=True` lets the spine lean (the cup at 0.62-0.64 m from the shoulder needs it).
* Stiffness: the arm at 1.0 while moving, ramped to `stiff_arrive` over the last 10 cm (default 1.0: under body v3
  the gravity compensation follows the stiffness channel, so a 0.6 arrival dropped the extended arm 20-30 mm onto
  the object; the soft first touch comes from the slow final approach instead).
DONE when the wrist is within `arrive_m` / `arrive_deg` of the goal, or the palm is blocked by contact (> 3 N);
FAILED when the IK cannot reach (> 3 cm residual) at the end of the movement, or on timeout.

Home(side): back to the side's rest pose (the wrist pose of info["init_targets"]), up and behind the table edge first
(long fingers catch the edge otherwise), the hand relaxing on the way, then a joint-space settle onto the rest targets.

ArmDriver (shared by every arm skill of a side, ctx.blackboard["arm_<side>"]): one wrist track or, once an object is
held, one OBJECT track mapped to the wrist through the grasp transform captured at the hand-over (continuous: the
commanded wrist at that instant anchors it); the measured error (wrist or object) is integrated into the command;
IK and the target writes happen once per tick per side. Skills hand over by appending segments, so phases blend.

Arm-tracking opt-ins (every default leaves runs bit-identical; rig hoigenbench/validation/arm_tracking.py):
* Reach(feasible="check" | "project"): plan-time reachability of the goal with the reach's keep-outs (event
  "feasibility"); "project" replaces an unreachable goal by the closest pose the arm reaches (<= feasible_max, no
  keep-out penetration). The dominant tracking error of the bench's short objects was an unreachable planned goal.
* Reach(track={...}) -> ArmDriver attributes (TRACK_KEYS): ik_cont (per-tick IK continuity, no one-tick posture-branch
  flips), homing_aw (anti-windup of the wrist / object integral against what the IK cannot reach); track_scope says how
  long they stay on the driver ("persist", "reach", "grasp" = until the arm captures the object, or {option: scope}).
  Skills that press into a surface by winding the integral up (Place's descent, the slab pinch) lose that press under
  homing_aw: scope it, and validate per family.
* Reach(target_keepout={...}): the target object's body as a keep-out except its declared grasp region (TARGET_KEEPOUT).
* Plan-wide defaults: Reach.FEASIBLE, Reach.TRACK (both off); a default flip is one line there.
"""
from __future__ import annotations

import math
import os
from typing import Callable

import numpy as np

from . import motion as M
from .context import SIDE_LINK, Skill, SkillContext, Status
from .kin import Pose

G = 9.81


# ---- small geometry helpers ----------------------------------------------------------------------------------------
def rv(R) -> np.ndarray:
    """Rotation matrix -> rotation vector."""
    R = np.asarray(R, float)
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-6:
        from scipy.spatial.transform import Rotation
        return Rotation.from_matrix(R).as_rotvec()
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (th / (2.0 * math.sin(th)))


def ex(w) -> np.ndarray:
    """Rotation vector -> rotation matrix (Rodrigues)."""
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def level(R) -> np.ndarray:
    """R with its z axis turned (minimally) onto world z: the same heading, upright."""
    R = np.asarray(R, float)
    z = R[:, 2]
    w = np.cross(z, [0.0, 0.0, 1.0])
    n = float(np.linalg.norm(w))
    if n < 1e-12:
        return R.copy() if z[2] > 0 else ex([math.pi, 0, 0]) @ R
    return ex(w / n * math.atan2(n, float(z[2]))) @ R


def angle_deg(Ra, Rb) -> float:
    return math.degrees(float(np.linalg.norm(rv(np.asarray(Ra) @ np.asarray(Rb).T))))


def link_pose(ctx: SkillContext, name: str) -> tuple[np.ndarray, np.ndarray]:
    i = ctx.info["link_names"].index(name)
    return np.asarray(ctx.obs["link_pos"][i], float).copy(), quat_mat(ctx.obs["link_quat"][i])


def obj_pose(ctx: SkillContext, name: str) -> tuple[np.ndarray, np.ndarray]:
    o = ctx.scene.obj(name)
    return np.asarray(o.pos, float).copy(), quat_mat(o.quat)


def hand_link(side: str) -> str:
    return f"{SIDE_LINK[side]}Hand"


def hand_forces(ctx: SkillContext, side: str, obj: str | None = None) -> dict[str, float]:
    """Hand link -> normal force (N) on `obj` (any non-body entity when obj is None)."""
    pre = hand_link(side)
    body = set(ctx.info["link_names"])
    out: dict[str, float] = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and ((b == obj) if obj is not None else (b not in body)):
                out[a] = out.get(a, 0.0) + float(c["force"])
    return out


def support_force(ctx: SkillContext, obj: str) -> float:
    """Normal force between `obj` and anything that is not part of the body (table, chair, floor, other objects)."""
    body = set(ctx.info["link_names"])
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a == obj and b not in body and b != obj:
                tot += float(c["force"])
    return tot


FINGERS = ("thumb", "index", "middle", "ring", "little")
LINK_FINGER = {"Thumb": "thumb", "Index": "index", "Middle": "middle", "Ring": "ring", "Pinky": "little"}


def finger_of_link(side: str, link: str) -> str | None:
    """'RightHandIndex3' -> 'index'; 'RightHand' -> 'palm'."""
    pre = hand_link(side)
    if link == pre:
        return "palm"
    rest = link[len(pre):]
    for k, v in LINK_FINGER.items():
        if rest.startswith(k):
            return v
    return None


def finger_of_actuator(name: str) -> str | None:
    parts = name.split("_")
    return parts[1] if len(parts) > 2 and parts[1] in FINGERS else None


def hand_actuators(ctx: SkillContext, side: str) -> list[str]:
    return [n for n in ctx.info["actuator_names"] if n.startswith(side + "_") and finger_of_actuator(n)]


def group_members(info: dict, group: str) -> list[str]:
    """Actuator names of a stiffness group (info["stiffness_groups"]["members"]: a dict, or a list in `names` order)."""
    sg = info.get("stiffness_groups") or {}
    mem = sg.get("members") or {}
    if isinstance(mem, (list, tuple)):
        mem = dict(zip(sg.get("names", ()), mem))
    return list(mem.get(group, ()))


def commanded(ctx: SkillContext, names) -> dict[str, float]:
    idx = ctx.cmd.index
    return {n: float(ctx.cmd.targets[idx[n]]) for n in names if n in idx}


def grip_effort(ctx: SkillContext, side: str, e: float | None = 1.0, digits=None, rest: float | None = None) -> None:
    """Command the grip effort (flexion torque cap, 0..1) of `digits` (default all five) of one hand; the other digits
    get `rest` when given. Call it EVERY tick of a grasp step: efforts are not reset between steps, and a hand that
    was unclaimed for RELAX_GRACE_S (executor._relax_idle_hands) or went through Home is left at 0.1, so a grasp that
    never writes its efforts closes and holds at a tenth of the fingers' strength (2.9 N per pad instead of
    3.9 / 5.8 N; 2026-11-24). e None: nothing written (inherit)."""
    if e is None and rest is None:
        return
    digits = FINGERS if digits is None else tuple(digits)
    for f in FINGERS:
        v = e if f in digits else rest
        if v is not None:
            ctx.cmd.effort(f"{side}_{f}", float(v))


def write(ctx: SkillContext, q: dict[str, float]) -> None:
    """Write targets (clipped to the actuator ranges) for the names the command knows."""
    idx = ctx.cmd.index
    rng = ctx.info.get("actuator_ranges")
    for k, v in q.items():
        i = idx.get(k)
        if i is None:
            continue
        if rng is not None:
            lo, hi = rng[i]
            v = min(max(float(v), float(lo)), float(hi))
        ctx.cmd.targets[i] = float(v)


def blend(a: dict, b: dict, s: float) -> dict:
    return {k: a.get(k, b[k]) + s * (b[k] - a.get(k, b[k])) for k in b}


def grasp_links(ctx: SkillContext, side: str, obj: str, min_N: float = 0.5) -> dict[str, float]:
    """Hand segment ('palm', 'thumb', 'index', ...) -> total normal force on obj, counting links >= min_N."""
    out: dict[str, float] = {}
    for link, F in hand_forces(ctx, side, obj).items():
        if F < min_N:
            continue
        seg = finger_of_link(side, link)
        if seg:
            out[seg] = out.get(seg, 0.0) + F
    return out


def wrap_holds(ctx: SkillContext, side: str, obj: str, fingers, min_long: int, min_N: float = 0.5) -> bool:
    """Palm + thumb + >= min_long of `fingers` press the object (each link >= min_N)."""
    g = grasp_links(ctx, side, obj, min_N)
    return "palm" in g and "thumb" in g and sum(f in g for f in fingers) >= min_long


def shape_fingers(shape) -> tuple[str, ...]:
    """Long fingers taking part in a shape's grasp (its grip channels minus the thumb)."""
    ch = tuple(getattr(shape, "channels", ()) or ())
    f = tuple(c.split("_", 1)[1] for c in ch if not c.endswith("_thumb"))
    return f or ("index", "middle", "ring", "little")


def _goal_p(reach, ctx):
    """The reach's goal position if it can be evaluated now (for the cross-body guard), else None."""
    for attr in ("_goal_pose", "goal_pose", "_p_goal"):
        g = getattr(reach, attr, None)
        if g is not None:
            return getattr(g, "p", g)
    try:
        g = reach.goal(ctx)
        return getattr(g, "p", None)
    except Exception:
        return None


# "always" (the default): kin's body_upper keep-out (upper arm vs Spine2 / Chest / Neck) on every solve; "cross":
# the first version, only for goals across the shoulder line. Evidence for "always": the left upper arm no
# longer enters the chest at the start of the left reach (17.9 mm at 0.22 s before; the left hand's speed spike of
# 1.15 m/s gone, peak 0.90-0.95 m/s)
UPPER_GUARD = os.environ.get("HGB_ADL_UPPER_GUARD", "always")


def mounted(ctx: SkillContext, name: str | None) -> bool:
    """True when the object is mounted: no free joint between its body and the world in the scene model
    the policy loads (ctx.kin.m; a fixture, a wall part, a part of one). Unknown objects / no model: False. The body is
    the object's constants `entity` (else its name). Cached on the kin model."""
    kin = getattr(ctx, "kin", None)
    m = getattr(kin, "m", None)
    if m is None or not name:
        return False
    cache = kin.__dict__.setdefault("_mounted_cache", {})
    if name in cache:
        return cache[name]
    ent = (((ctx.info.get("constants") or {}).get("objects") or {}).get(name) or {}).get("entity") or name
    try:
        b = int(m.body(ent).id)
    except (KeyError, TypeError):
        cache[name] = False
        return False
    out = b > 0
    while b > 0 and out:
        for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])):
            if int(m.jnt_type[j]) == 0:                  # mjJNT_FREE
                out = False
        b = int(m.body_parentid[b])
    cache[name] = out
    return out


def riders_of_held(ctx: SkillContext, side: str, objs) -> tuple[str, ...]:
    """Objects mounted on top of an object this side holds (a cap on its bottle, a lid on its jar): they move with
    it, so a keep-out built from their pose at a skill's start is a phantom the hand runs into as it lifts the held
    object (before: the left hand stopped 16 mm short of the lift goal at the cap's old capsule, the
    bottle rose 40 of 60 mm). Held = this side's grasp shape is on the blackboard (WrapGrasp / TripodPinch leave
    it). A rider's base sits in the top half of the holder, within its radius."""
    sc = ctx.scene
    if sc is None:
        return ()
    out = []
    for h in objs or ():
        shp = ctx.blackboard.get(f"grasp_shape_{h}")
        if shp is None or getattr(shp, "side", side) != side:
            continue
        try:
            o = sc.obj(h)
        except Exception:
            continue
        ax = np.asarray(o.axis, float)
        for n in sc.names:
            if n == h or n in objs:
                continue
            r = sc.obj(n)
            d = np.asarray(r.base, float) - np.asarray(o.base, float)
            hh = float(d @ ax)
            if 0.5 * o.height < hh <= o.height + 0.02 and float(np.linalg.norm(d - hh * ax)) < float(o.radius):
                out.append(n)
    return tuple(out)


def keep_outs(ctx: SkillContext, side: str, exclude=(), forearm_clear: float | None = None,
              other_arm_clear: float | None = None, goal_p=None):
    """kin.default_keep_outs with the grasped / target objects excluded (when the layer supports it). forearm_clear
    (m): the table clearance asked of the forearm instead of the layer's default (10 mm); hand and fingers keep
    theirs. A far reach (the cup at 0.64 m from the shoulder) is only reachable with ~6 mm (a reach scan)."""
    kin = ctx.kin
    if kin is None or not hasattr(kin, "default_keep_outs"):
        return None
    exclude = tuple(exclude) + riders_of_held(ctx, side, exclude)
    cross = UPPER_GUARD == "always"
    if goal_p is not None and not cross:
        try:                                            # a goal on the far side of the shoulder: upper arm vs chest guard
            sh = kin.shoulder(side)
            cross = (goal_p[0] < sh[0] - 0.02) if side == "R" else (goal_p[0] > sh[0] + 0.02)
        except Exception:
            cross = False
    try:
        ko = kin.default_keep_outs(ctx.scene, side, exclude=tuple(exclude), cross_body=cross)
    except TypeError:
        try:
            ko = kin.default_keep_outs(ctx.scene, side, exclude=tuple(exclude))
        except TypeError:
            ko = kin.default_keep_outs(ctx.scene, side)
    except NotImplementedError:
        return None
    if (forearm_clear is None and other_arm_clear is None) or not ko:
        return ko
    import dataclasses
    out = []
    for k in ko:
        if other_arm_clear is not None and getattr(k, "name", "") == "other_arm" and dataclasses.is_dataclass(k):
            out.append(dataclasses.replace(k, margin=float(other_arm_clear)))
        elif forearm_clear is None:
            out.append(k)
        elif getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
            groups = tuple(k.links) or ("forearm", "hand", "fingers")
            rest = tuple(g for g in groups if g != "forearm")
            if "forearm" in groups:
                out.append(dataclasses.replace(k, links=("forearm",), margin=float(forearm_clear), name="table"))
            if rest:
                out.append(dataclasses.replace(k, links=rest, name="table_hand"))
        else:
            out.append(k)
    return out


def body_keep_outs(ctx: SkillContext, side: str, upper_margin: float = 0.005, other_arm: bool = True,
                   table: bool = True):
    """Keep-outs for an arm that carries or tilts a held object near the body (a pour, a set-down): the table, the
    trunk and thighs for the forearm / hand ("body"), the upper arm against Spine2 / Chest / Neck ("body_upper", with
    `upper_margin` m: the loaded arm sags into the chest; 0 lets the IK touch it) and the other arm; no object capsules
    (the held object is not part of the arm, the target is where the pour goes). Round 3: the pour's solves had none and
    drove the left upper arm into the chest at 152-209 N / 17 mm (M7 self-penetration), which moved the trunk and the
    right hand that held the cup."""
    import dataclasses
    kin = ctx.kin
    if kin is None or not hasattr(kin, "default_keep_outs"):
        return None
    ko = kin.default_keep_outs(ctx.scene, side, objects=False, other_arm=other_arm, table=table, cross_body=True)
    out = []
    for k in ko:
        if getattr(k, "name", "") == "body_upper" and dataclasses.is_dataclass(k):
            k = dataclasses.replace(k, margin=float(upper_margin))
        out.append(k)
    return out


def trim_under(ctx: SkillContext, ko, target: str | None):
    """Keep-outs with the capsule of any object the target sits on (a cap on its bottle, a lid on its jar) shortened
    to end 1 cm under the target's base: a hand coming down onto the target must not be held off by the capsule of
    the object under it, which reaches to that object's top (the scene model's capsules run base -> top), while the
    rest of that object stays protected."""
    if not ko or target is None:
        return ko
    import dataclasses
    t = ctx.scene.obj(target)
    tb = np.asarray(t.base, float)
    out = []
    for k in ko:
        if getattr(k, "kind", "") == "capsule" and getattr(k, "name", "") not in ("", target) and dataclasses.is_dataclass(k):
            a, b, r = k.params
            a, b = np.asarray(a, float), np.asarray(b, float)
            ax = b - a
            L = float(np.linalg.norm(ax))
            if L > 1e-6:
                u = ax / L
                h = float((tb - a) @ u)
                radial = float(np.linalg.norm((tb - a) - h * u))
                if 0.0 < h < L + 0.02 and radial < r + 0.01:
                    # the part under the target gets the object's radius AT that height (a bottle's neck is 13.7 mm
                    # where its body capsule is 34 mm) and a finger margin of 3 mm: the pads pass millimetres from the
                    # shoulder when uncapping (one run stopped 68 mm short rather than intrude 4 mm)
                    r_top = r
                    try:
                        o = ctx.scene.obj(k.name)
                        r_top = float(min(r, max(o.radius_at(max(0.0, h - 0.02)), o.radius_at(max(0.0, h - 0.01)))))
                    except Exception:
                        pass
                    lo = max(0.0, h - 0.06)                       # the shoulder cone over the last 6 cm, thinner
                    out.append(dataclasses.replace(k, params=(a, a + lo * u, r)))
                    k = dataclasses.replace(k, params=(a + lo * u, a + max(0.0, h - 0.01) * u, r_top), margin=0.003,
                                            name=f"{k.name}_under")
        out.append(k)
    return out


def nearest_object(ctx: SkillContext, p, within: float = 0.15) -> str | None:
    best, dmin = None, within
    for n in ctx.scene.names:
        o = ctx.scene.obj(n)
        c = o.pos + o.axis * 0.5 * o.height
        d = float(np.linalg.norm(np.asarray(p) - c))
        if d < dmin:
            best, dmin = n, d
    return best


# ---- the shared per-side arm driver --------------------------------------------------------------------------------
class ArmDriver:
    """See the module docstring. One per side in ctx.blackboard["arm_<side>"] (ArmDriver.of)."""
    ki_wrist = 2.0              # 1/s, integral gain of the measured wrist error (homing: sag, IK residual); gated on a
                                # small IK residual and a 2 mm dead band (kp_feedforward_review.md: an ungated integral
                                # fed by IK jumps reversed the command every few ticks)
    int_gate_m = 0.010          # m, the integral runs only while the per-tick IK residual is below this
    int_dead_m = 0.002          # m, dead band of the wrist-error integral
    a_max = float(os.environ.get("HGB_ADL_AMAX", 60.0))   # rad/s^2, bound on the joint target acceleration (review: a 30 deg min-jerk reach in
                                # 0.4 s peaks at 19 rad/s^2, the fastest elbow flexions 100-150; the old 3 rad/s rate
                                # clip turned every IK jump into a velocity step = an acceleration impulse of 300+)
    v_max = 4.0                 # rad/s, absolute joint target speed cap (people's reaching joints rarely exceed 3)
    ki_obj = 2.5                # 1/s, integral gain of the measured object pose error while held
    off_max = 0.05              # m, clip of the position integral (object mode)
    off_max_wrist = 0.10        # m, clip of the wrist homing integral (a raised, extended reach misses by up to 9.5 cm)
    offR_max = 0.35             # rad, clip of the orientation integral
    lead_s = 0.08               # s, lead of the planned object acceleration sent to the grip regulator
    w_rot = 0.5
    margin_deg = 4.0
    iters = 8                   # per tick, warm-started (3-4 ms mean at 5-8 iterations)
    max_rate = 3.0              # rad/s, joint target rate limit
    unstall = os.environ.get("HGB_ADL_UNSTALL", "0") == "1"   # escape a stalled per-tick IK with one restart solve
    stall_m, stall_ticks = 0.03, 9                            # (OFF until a full water rehearsal says so)
    filter = os.environ.get("HGB_ADL_ARMFILTER", "accel")   # "accel" (bounded acceleration, bang-bang) | "pd2"
    jump_guard = False          # opt-in: cap the commanded wrist speed (see _guard_jump); a skill may set it
    jump_gain, jump_margin = 1.5, 0.25
    wn = 30.0                   # rad/s, "pd2": natural frequency of the follower (critically damped)
    j_max = 3000.0              # rad/s^3, "pd2": jerk bound (a 60 rad/s^2 swing in 20 ms)
    # opt-in tracking options (0 / False = off, the earlier behaviour); a skill may set them
    # (Reach(ik_cont=..., homing_aw=...)); they persist on the driver for the skills that follow on this arm
    ik_cont = 0.0               # per rad^2: continuity weight of the per-tick IK toward its prediction of this tick's
                                # posture, q1 + cont_beta (q1 - q2) from the last two solutions (kin.solve q_cont / w_cont):
                                # a conflicted goal cannot flip the IK to another posture branch in one tick (arm_tracking:
                                # the glass reach flipped forearm pronation +6 <-> -16 deg in one tick, the joint-space ramp
                                # swung the hand 4-7 cm)
    cont_beta = 0.0             # 0: pull toward the last solution (damps null-space drift); 1: constant-velocity prediction
                                # (no lag, but posture momentum in the trunk / arm null space: the trunk term grew 2-3x)
    cont_step_max = 0.06        # rad per tick: the extrapolated step of the prediction is clipped to this (3.6 rad/s)
    cont_trunk_gain = 1.0       # the trunk joints' continuity weight = ik_cont x this (with cont_trunk): a trunk joint
                                # moves the hand ~2-6x further per radian than a wrist joint, so an equal joint-space weight
                                # makes the trunk the cheap joint (drawer: trunk term p95 7-9 -> 27-30 mm at gain 1)
    cont_trunk = False          # continuity on the trunk joints too (off: the per-tick trunk cost already pulls toward the
                                # previous tick's trunk; arm-only continuity made the arm "stiffer" than the trunk and the
                                # IK leaned the trunk 12-26 deg instead of 9: the hand then sat ~1 cm low on the table)
    homing_aw = False           # anti-windup of the wrist / object integral: it is bled by the part of the last command
                                # the IK could not reach (back-calculation, gain aw_gain = the integral's own gain by
                                # default, so a command the arm cannot reach does not wind the integral up)
    aw_gain = None              # 1/s (None = ki_wrist in wrist mode, ki_obj in object mode)
    # opt-in command slew limit (None = off, the earlier behaviour); a skill may set it
    # (Carry(cmd_slew=...)). The commanded wrist (FK of this tick's joint targets) may move at most cmd_slew m/s faster
    # than the IK goal moved this tick (and at most cmd_slew_deg deg/s faster in orientation): a per-tick IK that sat
    # in a local minimum and then let go no longer steps the arm in one tick. Measured on the grasp bench (pen, sweep
    # pinch, library Carry): the pinch left the arm command 13.7 mm inside the table (the
    # fingertips pressed onto it); in the lift the per-tick solve stalled against the table keep-out (residual 0 -> 11.8
    # mm over 0.23 s while the goal rose) and then converged in one tick: the joint targets moved the commanded wrist
    # +13.8 mm in 1/60 s (0.83 m/s against a planned 0.16 m/s). The bounded-acceleration joint filter allows that,
    # because several joints at a_max each add up at the hand. Only the joint step's excess over the goal's own step is
    # limited (every joint step of the tick is scaled by one factor, so the posture path is kept)
    cmd_slew = None             # m/s (None = off)
    cmd_slew_deg = None         # deg/s (None = position only)
    # opt-in trunk compensation (0 = off, the earlier behaviour); Reach(track={"trunk_ff": 1.0}).
    # The per-tick IK assumes the trunk joints sit at their TARGETS; the trunk's servo lags them by 1-2 deg while it
    # moves (grasp bench, glass, seeds 101-110: 7 mm median / 17 mm p95 at the hand in the straight-in approach, the
    # largest term of the hand-vs-plan error). With trunk_ff the arm joints' targets get a small offset each tick (one
    # damped Jacobian step, kin.jacobian_step) that puts the wrist of [arm at its targets, trunk as MEASURED (+
    # trunk_ff_lead s of its measured rate)] where the wrist of [everything at its targets] is. It is a feed-forward
    # from the measured trunk (obs only), not a feedback through the arm's own servo, and it is not accumulated: the
    # target filter's state (self.targets) stays the uncorrected stream. Position and orientation; the offset is
    # scaled down when the hand displacement to cancel exceeds trunk_ff_max
    trunk_ff = 0.0              # gain (1 = cancel the whole measured trunk error at the wrist)
    trunk_ff_lead = 0.0         # s, the trunk is taken at measured + lead x measured rate (the arm servo's own lag)
    trunk_ff_max = 0.04         # m, largest wrist displacement compensated
    trunk_ff_ramp = 0.2         # s, the offsets are blended in / out over this when trunk_ff is switched on / off
    trunk_ff_gate_m = 0.010     # m, IK residual at which the offsets are fully off (ff_gate; None = no gate)
    trunk_ff_object = True      # False: no offsets while the driver carries an object (object mode); pre-grasp only
    trunk_ff_below_mps = None   # m/s: offsets only while the planned track is slower than this (None = any speed)
    # opt-in trunk rate limit INSIDE the per-tick solve (None = off); Reach(track={"trunk_rate":
    # 0.35}). With the trunk claimed the per-tick IK uses it as a fast joint (grasp bench reach: Spine1 flexion target
    # 3 -> 21 deg in 0.4 s; Chest-vs-Hips 130-170 deg/s measured, the motion bar is 40). With trunk_rate each trunk joint
    # of the solve is boxed to its last target +- trunk_rate x dt (the speed itself may change by at most trunk_acc per
    # second), so the IK finds the arm posture that goes with a trunk moving at a human rate (keep-outs included),
    # instead of the arm chasing a trunk that was filtered afterwards
    trunk_rate = None           # rad/s per trunk joint (None = off)
    trunk_acc = 2.0             # rad/s^2

    def __init__(self, side: str):
        self.side = side
        self.mode: str | None = None          # "wrist" | "object"
        self.track = None                     # motion.PoseTrack of the wrist or of the held object
        self.obj: str | None = None
        self.cap = None                       # (p_obj0, R_obj0, p_w0, R_w0) at the object capture
        self.off_p = np.zeros(3)
        self.off_R = np.zeros(3)
        self.seek = 0.0                       # m along seek_dir (contact seeking)
        self.seek_dir = np.zeros(3)
        self.press = np.zeros(3)              # extra world offset (e.g. a released approach press)
        self.trunk = False
        self.keep_out = None
        self.forearm_clear = None             # table clearance of the forearm asked by the last Reach (keep_outs)
        self.q_nom = None
        self.trunk_bounds = None              # {trunk joint: (lo, hi)} absolute rad for the per-tick solve (Reach: lean
                                              # forward, not back)
        self.homing = False                   # wrist mode: integrate the measured error this tick
        self.homing_mask = None               # per-axis weights of that integral (e.g. vertical only while touching)
        self.integrate = True                 # object mode: integrate the measured object error
        self.int_dead = (0.0, 0.0)            # object mode dead band (m, rad) of the integral
        self.int_mask_p = None                # object mode: per-axis weights of the position integral
        self.int_rot = True                   # object mode: integrate the orientation error
        self.wrist_cmd = None
        self.t_last = None
        self.ik = None
        self.targets: dict[str, float] = {}
        self.owner = None

    def claim(self, skill) -> None:
        """`skill` now drives this arm; the previous owner sees superseded() and ends (an overlapped hand-over)."""
        self.owner = skill

    def superseded(self, skill) -> bool:
        o = getattr(self, "owner", None)
        return o is not None and o is not skill and o is not getattr(skill, "parent", None)

    @staticmethod
    def of(ctx: SkillContext, side: str) -> "ArmDriver":
        key = f"arm_{side}"
        d = ctx.blackboard.get(key)
        if d is None:
            d = ctx.blackboard[key] = ArmDriver(side)
        return d

    # -- hand-overs (all continuous in the commanded wrist pose) --------------------------------------------------
    def commanded_wrist(self, ctx: SkillContext) -> tuple[np.ndarray, np.ndarray]:
        if self.wrist_cmd is not None:
            return self.wrist_cmd[0].copy(), self.wrist_cmd[1].copy()
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        w = kin.wrist(self.side)
        return np.asarray(w.p, float).copy(), np.asarray(w.R, float).copy()

    def _reset_offsets(self) -> None:
        self.off_p[:] = 0.0
        self.off_R[:] = 0.0
        self.seek = 0.0
        self.press[:] = 0.0

    def to_wrist(self, ctx: SkillContext, rebase: bool = False):
        """Wrist-space control from the current commanded wrist pose. Keeps an existing wrist track unless `rebase`
        (a new skill that plans its own path); the offsets are folded into the new start pose."""
        if self.mode == "wrist" and self.track is not None and not rebase:
            return self.track
        p, R = self.commanded_wrist(ctx)
        self.track = M.PoseTrack(p, R)
        self._reset_offsets()
        self.mode, self.obj, self.cap = "wrist", None, None
        return self.track

    def capture(self, ctx: SkillContext, obj: str):
        """Object-frame control of `obj` from now on (keeps an existing capture of the same object)."""
        if self.mode == "object" and self.obj == obj and self.track is not None:
            return self.track
        if "grasp" in (getattr(self, "_track_restore", None) or {}):
            self.restore_track("grasp")
        p_w, R_w = self.commanded_wrist(ctx)
        p_o, R_o = obj_pose(ctx, obj)
        self.track = M.PoseTrack(p_o, R_o)
        self.cap = (p_o, R_o, p_w, R_w)
        self._reset_offsets()
        self.mode, self.obj, self.integrate = "object", obj, True
        self.int_dead = (0.0, 0.0)
        self.int_mask_p, self.int_rot = None, True
        return self.track

    def _unstall(self, ctx: SkillContext, sol, goal, kw):
        """A per-tick warm-started solve (8 iterations) can sit in a local minimum against a keep-out: a run's
        first right reach stalled 145-224 mm short for 2 s with the upper arm 22 mm inside the chest keep-out (and in
        the chest: M7 21 mm), while the retry from a raised pose arrived at once. After `stall_ticks` ticks with the
        residual above `stall_m`, one plan-time solve with restarts; if it is clearly better, it becomes the nominal
        posture for 0.6 s (the per-tick solves are pulled into its branch; the target filter smooths the change)."""
        t = ctx.t
        if sol.pos_err_m <= self.stall_m:
            self._stall_n = 0
            return sol
        self._stall_n = getattr(self, "_stall_n", 0) + 1
        if self._stall_n < self.stall_ticks or t - getattr(self, "_t_unstall", -9.0) < 0.6:
            return sol
        self._stall_n, self._t_unstall = 0, t
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        try:
            sol2 = kin.solve(self.side, goal, trunk=self.trunk, keep_out=self.keep_out, q_nom=None, w_rot=self.w_rot,
                             margin_deg=self.margin_deg, iters=150, restarts=True, **kw)
        except Exception:
            return sol
        better = sol2.pos_err_m < 0.5 * sol.pos_err_m
        ctx.mark(event="ik_unstall", side=self.side, err_mm=round(1e3 * sol.pos_err_m, 1),
                 new_err_mm=round(1e3 * sol2.pos_err_m, 1), used=bool(better))
        if not better:
            return sol
        self._unstall_q = {k: float(v) for k, v in sol2.targets.items()}
        self._unstall_until = t + 0.6
        return sol2

    def soften_keep_out(self, ctx: SkillContext, T: float) -> None:
        """Keep-outs the arm already violates at its commanded pose (the seated start: the forearm rests on the thigh,
        5.8 mm inside the 10 mm "body" margin) are relaxed to the current clearance and ramped back to their margin
        over T s (min-jerk), so the per-tick IK does not snap the arm out in one tick (before: an 8-iteration solve at
        the CURRENT wrist moved the clavicle 16 deg and the wrist 12 deg on the first tick: a 0.5 m/s jolt of both
        hands and the trunk at t = 0.03 s, which the rubric read as the right reach's onset)."""
        self.ko_ramp = None
        ko = self.keep_out
        if not ko or ctx.kin is None:
            return
        import dataclasses
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        try:
            cl = kin.clearances(self.side, ko)
        except Exception:
            return
        ramps, out = [], list(ko)
        for i, k in enumerate(ko):
            m1 = getattr(k, "margin", None)
            c = cl.get(k.name or f"{k.kind}{i}") or {}
            if m1 is None or not c or not dataclasses.is_dataclass(k):
                continue
            cmin = min(c.values())
            if cmin < float(m1):
                m0 = cmin - 0.002
                out[i] = dataclasses.replace(k, margin=m0)
                ramps.append((i, m0, float(m1)))
        if ramps:
            self.keep_out = out
            self.ko_ramp = (ctx.t, max(float(T), 1e-3), ramps)
            ctx.mark(event="keep_out_softened", side=self.side,
                     ramps={out[i].name: [round(1e3 * a, 1), round(1e3 * b, 1)] for i, a, b in ramps})

    def _ramp_keep_out(self, t: float) -> None:
        r = getattr(self, "ko_ramp", None)
        if not r or not self.keep_out:
            return
        import dataclasses
        t0, T, ramps = r
        u = M.minjerk((t - t0) / T)
        ko = list(self.keep_out)
        for i, m0, m1 in ramps:
            if i < len(ko):
                ko[i] = dataclasses.replace(ko[i], margin=m0 + u * (m1 - m0))
        self.keep_out = ko
        if u >= 1.0:
            self.ko_ramp = None

    # -- per tick --------------------------------------------------------------------------------------------------
    def desired_wrist(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if self.mode == "wrist":
            return self.track.at(t)
        pc, Rc = self.track.at(t)
        p_o0, R_o0, p_w0, R_w0 = self.cap
        dR = Rc @ R_o0.T
        return pc + dR @ (p_w0 - p_o0), dR @ R_w0

    def planned_obj_acc(self, t: float) -> np.ndarray:
        h = 1.0 / 60.0
        tl = t + self.lead_s
        p0, p1, p2 = self.track.at(tl - h)[0], self.track.at(tl)[0], self.track.at(tl + h)[0]
        return (p2 - 2.0 * p1 + p0) / (h * h)

    def update(self, ctx: SkillContext) -> None:
        t = ctx.t
        if self.t_last is not None and abs(self.t_last - t) < 1e-9:
            write(ctx, self.targets)
            if getattr(self, "_ff_dq", None):
                write(ctx, {k: self.targets[k] + v for k, v in self._ff_dq.items() if k in self.targets})
            return
        dt = ctx.dt
        goal_prev = self.wrist_cmd                  # last tick's IK goal (or the command another module synced)
        p_d, R_d = self.desired_wrist(t)
        if self.mode == "wrist":
            p_int = p_d + self.seek * self.seek_dir + self.press      # where the wrist should be (without the integral)
            if self.homing and (self.ik is None or self.ik.pos_err_m < self.int_gate_m):
                pm, _ = link_pose(ctx, hand_link(self.side))
                e = (p_int - pm) * (self.homing_mask if self.homing_mask is not None else 1.0)
                n = float(np.linalg.norm(e))
                if n > self.int_dead_m:
                    e = e * (n - self.int_dead_m) / n
                    self.off_p = np.clip(self.off_p + self.ki_wrist * dt * e, -self.off_max_wrist, self.off_max_wrist)
                if self.homing_aw and getattr(self, "_aw_r", None) is not None:
                    kb = self.ki_wrist if self.aw_gain is None else float(self.aw_gain)
                    self.off_p = np.clip(self.off_p - kb * dt * self._aw_r, -self.off_max_wrist, self.off_max_wrist)
            p_cmd = p_int + self.off_p
            R_cmd = R_d
        else:
            pc_d, Rc_d = self.track.at(t)
            if self.integrate and (self.ik is None or self.ik.pos_err_m < 0.006):
                pc, Rc = obj_pose(ctx, self.obj)
                e_p = pc_d - pc
                e_R = rv(Rc_d @ Rc.T)
                dp, dr = self.int_dead
                if dp > 0:
                    n = float(np.linalg.norm(e_p))
                    e_p = e_p * max(0.0, n - dp) / n if n > 1e-12 else e_p * 0
                if dr > 0:
                    n = float(np.linalg.norm(e_R))
                    e_R = e_R * max(0.0, n - dr) / n if n > 1e-12 else e_R * 0
                if self.int_mask_p is not None:
                    e_p = e_p * self.int_mask_p
                if not self.int_rot:
                    e_R = e_R * 0.0
                self.off_p = np.clip(self.off_p + self.ki_obj * dt * e_p, -self.off_max, self.off_max)
                if self.homing_aw and getattr(self, "_aw_r", None) is not None:
                    kb = self.ki_obj if self.aw_gain is None else float(self.aw_gain)
                    self.off_p = np.clip(self.off_p - kb * dt * self._aw_r, -self.off_max, self.off_max)
                w = self.off_R + self.ki_obj * dt * e_R
                n = float(np.linalg.norm(w))
                self.off_R = w if n <= self.offR_max else w * (self.offR_max / n)
            p_cmd = p_d + self.off_p + self.press
            R_cmd = ex(self.off_R) @ R_d
            ctx.blackboard[f"a_planned_{self.obj}"] = self.planned_obj_acc(t)
        self._ramp_keep_out(t)
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        if getattr(self, "_ff_dq", None) and self.targets:
            kin.set_commanded(self.targets)          # the solve warm-starts from the stream without the ff offsets
        if self.filter == "pd2" and getattr(self, "_qs_prev", None) and getattr(self, "vel", None):
            # warm-start from last tick's IK SOLUTION, not from the (lagging) filtered command: otherwise the 8-iteration
            # solve starts from the lag and its output lags too (compounding)
            kin.set_commanded(self._qs_prev)
        # per tick, warm-started from last tick's solution; with the trunk claimed it is always a variable (its cost
        # keeps the lean minimal), so the joints taking part do not switch from one tick to the next
        kw = {"trunk_mode": "always"} if self.trunk else {}
        if self.trunk and self.trunk_bounds:
            kw["trunk_bounds"] = self.trunk_bounds
        if self.trunk and self.trunk_rate:
            kw["trunk_bounds"] = self._trunk_rate_bounds(ctx, dt, kw.get("trunk_bounds"))
        q_nom = self.q_nom
        if getattr(self, "_unstall_until", -1.0) > t and getattr(self, "_unstall_q", None):
            q_nom = self._unstall_q
        kw_c = {}
        if self.ik_cont > 0.0:
            qp = self._cont_prediction(t)
            if qp:
                w = float(self.ik_cont)
                if self.cont_trunk and float(self.cont_trunk_gain) != 1.0:
                    from .kin import TRUNK
                    w = {k: w * (float(self.cont_trunk_gain) if k in TRUNK else 1.0) for k in qp}
                kw_c = {"q_cont": qp, "w_cont": w}
        sol = kin.solve(self.side, Pose(p_cmd, R_cmd), trunk=self.trunk, keep_out=self.keep_out, q_nom=q_nom,
                        w_rot=self.w_rot, margin_deg=self.margin_deg, iters=self.iters, **kw, **kw_c)
        if self.unstall:
            sol = self._unstall(ctx, sol, Pose(p_cmd, R_cmd), kw)
        if self.ik_cont > 0.0:
            self._cont_q2, self._cont_q1, self._cont_t = getattr(self, "_cont_q1", None), dict(sol.targets), t
        if self.homing_aw:
            try:
                kin.d.qpos[:] = sol.qpos
                kin._fk()
                self._aw_r = np.asarray(p_cmd, float) - np.asarray(kin.wrist(self.side).p, float)
            except Exception:                                   # noqa: BLE001
                self._aw_r = None
        # rate limit on the joint targets (max_rate rad/s): a warm-started 8-iteration solve can jump when a keep-out
        # row switches on (a 4 cm sideways hand jump in 60 ms, 2026-11-13 seed 1); people's reaching joints rarely
        # exceed ~3 rad/s, so the clip only ever removes such jumps
        # bounded-acceleration tracking of the IK output (replaces the hard 3 rad/s rate clip): the joint target moves
        # toward the solve at a speed that may change by at most a_max per second and never exceeds v_max, so an IK
        # jump becomes a smooth ramp instead of a velocity step; overshoot is at most v^2 / (2 a_max) = 8 mrad at 1 rad/s
        tg = {}
        vel = getattr(self, "vel", None) or {}
        if self.filter == "pd2":
            # a critically damped second-order follower of the IK output with velocity feed-forward and
            # bounded acceleration AND jerk. The bounded-acceleration law above asked for the whole remaining error in
            # one tick (v_des = e / dt), so it sat on +-a_max and flipped sign tick to tick (bang-bang, unbounded
            # jerk, as instrumented); this one asks a = wn^2 e + 2 wn (v* - v), so a smooth IK
            # stream is followed with ~a* / wn^2 of lag (20 rad/s^2 -> 1.3 deg at wn 30) and an IK jump becomes a
            # jerk-bounded S-curve. v* is the IK output's own (smoothed) rate.
            if not vel:                                   # (re)start: sync_driver / a new driver reset the rates
                self._qs_prev, self._vs, self._acc = {}, {}, {}
            wn, jm = self.wn, self.j_max
            for k, v in sol.targets.items():
                i = ctx.cmd.index.get(k)
                prev = self.targets.get(k, float(ctx.cmd.targets[i]) if i is not None else v)
                v_prev = vel.get(k, 0.0)
                qs0 = self._qs_prev.get(k)
                vs_raw = 0.0 if qs0 is None else float(np.clip((v - qs0) / dt, -self.v_max, self.v_max))
                vs = 0.5 * self._vs.get(k, vs_raw) + 0.5 * vs_raw
                a_prev = self._acc.get(k, 0.0)
                a_des = wn * wn * (v - prev) + 2.0 * wn * (vs - v_prev)
                a_new = float(np.clip(a_des, -self.a_max, self.a_max))
                a_new = float(np.clip(a_new, a_prev - jm * dt, a_prev + jm * dt))
                v_new = float(np.clip(v_prev + a_new * dt, -self.v_max, self.v_max))
                tg[k] = prev + v_new * dt
                vel[k] = v_new
                self._qs_prev[k], self._vs[k], self._acc[k] = float(v), vs, a_new
        else:
            for k, v in sol.targets.items():
                i = ctx.cmd.index.get(k)
                prev = self.targets.get(k, float(ctx.cmd.targets[i]) if i is not None else v)
                v_prev = vel.get(k, 0.0)
                v_des = (v - prev) / dt
                v_new = float(np.clip(v_des, v_prev - self.a_max * dt, v_prev + self.a_max * dt))
                v_new = float(np.clip(v_new, -self.v_max, self.v_max))
                tg[k] = prev + v_new * dt
                vel[k] = v_new
        if self.jump_guard and tg:
            tg, vel = self._guard_jump(ctx, tg, vel, dt, t)
        if self.cmd_slew is not None and tg:
            tg, vel = self._slew_limit(ctx, tg, vel, dt, p_cmd, R_cmd, goal_prev)
        self.vel = vel
        self.targets = tg
        write(ctx, self.targets)
        if self.trunk_ff or getattr(self, "_ff_dq", None):
            # blended in over trunk_ff_ramp s when switched on, and out again when switched off (no one-tick step)
            r0 = getattr(self, "_ff_r", 0.0)
            if self.trunk_ff:
                # the blend factor follows ff_gate() (IK residual, object mode) at the ramp's rate, never in one tick
                dr = dt / max(float(self.trunk_ff_ramp), dt)
                self._ff_r = r0 + min(dr, max(-dr, self.ff_gate() - r0))
                dq = self._trunk_ff(ctx, tg)
                self._ff_dq = {k: self._ff_r * v for k, v in dq.items()}
            else:
                self._ff_r = max(0.0, r0 - dt / max(float(self.trunk_ff_ramp), dt))
                c = self._ff_r / r0 if r0 > 1e-9 else 0.0
                self._ff_dq = {k: c * v for k, v in self._ff_dq.items()} if c > 0.0 else {}
            if self._ff_dq:
                write(ctx, {k: tg[k] + v for k, v in self._ff_dq.items() if k in tg})
        self.wrist_cmd = (np.asarray(p_cmd, float).copy(), np.asarray(R_cmd, float).copy())
        self.ik = sol
        self.t_last = t

    def _trunk_rate_bounds(self, ctx: SkillContext, dt: float, box: dict | None) -> dict:
        """Opt-in (`trunk_rate`): see the class attribute. This tick's box for each trunk joint of
        the per-tick solve: its last target +- what a joint speed of at most trunk_rate, changing by at most trunk_acc
        per second, allows (inside `box`, the reach's own trunk box, where that leaves room)."""
        from .kin import TRUNK
        vm, am = float(self.trunk_rate), float(self.trunk_acc)
        vel = getattr(self, "vel", None) or {}
        out = dict(box or {})
        for n in TRUNK:
            i = ctx.cmd.index.get(n)
            if i is None:
                continue
            q0 = self.targets.get(n, float(ctx.cmd.targets[i]))
            v0 = float(np.clip(vel.get(n, 0.0), -vm, vm))
            lo = q0 + max(-vm, v0 - am * dt) * dt
            hi = q0 + min(vm, v0 + am * dt) * dt
            b = out.get(n)
            if b is not None:
                lo2, hi2 = max(lo, float(b[0])), min(hi, float(b[1]))
                if lo2 <= hi2:
                    lo, hi = lo2, hi2
            out[n] = (lo, hi)
        return out

    def _trunk_ff(self, ctx: SkillContext, tg: dict) -> dict:
        """Opt-in (`trunk_ff`): see the class attribute. Returns {arm actuator: offset (rad)}."""
        return trunk_ff_offsets(ctx, self.side, tg, gain=float(self.trunk_ff), lead=float(self.trunk_ff_lead),
                                max_m=float(self.trunk_ff_max), w_rot=self.w_rot)

    def ff_gate(self) -> float:
        """1 while the per-tick IK reaches its goal, falling to 0 as its residual goes from trunk_ff_gate_m / 2 to
        trunk_ff_gate_m (None = always 1): at the joint walls (the bench's 30 deg turn: residual 20-40 mm) a Jacobian
        correction on top of an IK that cannot reach only adds motion."""
        if self.mode == "object" and not self.trunk_ff_object:
            return 0.0
        f = 1.0
        vb = self.trunk_ff_below_mps
        if vb is not None and self.track is not None and self.t_last is not None and hasattr(self.track, "speed"):
            # full below half the bound, off above it: not in the fast transport (the arm would chase the trunk's lag)
            f = float(min(1.0, max(0.0, 2.0 * (float(vb) - float(self.track.speed(self.t_last))) / float(vb))))
        g = self.trunk_ff_gate_m
        if g is None or self.ik is None:
            return f
        return f * float(min(1.0, max(0.0, 2.0 * (float(g) - float(self.ik.pos_err_m)) / float(g))))

    def restore_track(self, scope: str) -> None:
        """Undo the options a Reach(track=...) set with this scope ("reach" / "grasp"): the driver's values from before."""
        groups = getattr(self, "_track_restore", None) or {}
        r = groups.pop(scope, None)
        self._track_restore = groups or None
        if not r:
            return
        for k, v in r.items():
            if v is None:
                try:
                    delattr(self, k)                  # fall back to the class default
                except AttributeError:
                    pass
            else:
                setattr(self, k, v)
        self._cont_q1 = self._cont_q2 = None
        self._aw_r = None

    def _cont_prediction(self, t: float) -> dict | None:
        """ik_cont: this tick's predicted IK posture, q1 + clip(q1 - q2) from the last two solutions (q1 alone after a
        gap; None after a pause > 0.1 s or with no history)."""
        q1 = getattr(self, "_cont_q1", None)
        if not q1 or t - getattr(self, "_cont_t", -9.0) > 0.1:
            return None
        q2 = getattr(self, "_cont_q2", None) or {}
        c = self.cont_step_max
        b = float(self.cont_beta)
        from .kin import TRUNK
        return {k: v + (b * float(np.clip(v - q2[k], -c, c)) if k in q2 else 0.0) for k, v in q1.items()
                if self.cont_trunk or k not in TRUNK}

    @staticmethod
    def _slew_factor(step: np.ndarray, goal_step: np.ndarray, cap: float) -> float:
        """The largest a in [0, 1] with |a step - goal_step| <= cap; when none exists, the a in [0, 1] that comes
        closest (the commanded wrist then moves no further than the goal's own step along it)."""
        if float(np.linalg.norm(step - goal_step)) <= cap:
            return 1.0
        s2 = float(step @ step)
        if s2 < 1e-18:
            return 1.0
        sd = float(step @ goal_step)
        a0 = min(1.0, max(0.0, sd / s2))
        if float(np.linalg.norm(a0 * step - goal_step)) > cap:
            return a0
        disc = sd * sd - s2 * (float(goal_step @ goal_step) - cap * cap)
        return min(1.0, max(a0, (sd + math.sqrt(max(disc, 0.0))) / s2))

    def _slew_limit(self, ctx: SkillContext, tg: dict, vel: dict, dt: float, p_cmd, R_cmd, goal_prev):
        """Opt-in (`cmd_slew`): see the class attribute. The step of the commanded wrist (FK of the
        previous -> this tick's joint targets) minus the IK goal's step this tick is kept within cmd_slew x dt (m) and
        cmd_slew_deg x dt (orientation); every joint step of this tick is scaled by the same factor."""
        kin = ctx.kin
        try:
            base = np.asarray(ctx.cmd.targets, float).copy()
            for k, v in self.targets.items():
                i = ctx.cmd.index.get(k)
                if i is not None:
                    base[i] = v
            kin.set_commanded(base)
            w0 = kin.wrist(self.side)
            p0, R0 = np.asarray(w0.p, float).copy(), np.asarray(w0.R, float).copy()
            for k, v in tg.items():
                i = ctx.cmd.index.get(k)
                if i is not None:
                    base[i] = v
            kin.set_commanded(base)
            w1 = kin.wrist(self.side)
            p1, R1 = np.asarray(w1.p, float).copy(), np.asarray(w1.R, float).copy()
        except Exception:                                       # noqa: BLE001
            return tg, vel
        if goal_prev is None:
            dg_p, dg_r = np.zeros(3), np.zeros(3)
        else:
            dg_p = np.asarray(p_cmd, float) - np.asarray(goal_prev[0], float)
            dg_r = rv(np.asarray(R_cmd, float) @ np.asarray(goal_prev[1], float).T)
        a = self._slew_factor(p1 - p0, dg_p, float(self.cmd_slew) * dt)
        if self.cmd_slew_deg is not None:
            a = min(a, self._slew_factor(rv(R1 @ R0.T), dg_r, math.radians(float(self.cmd_slew_deg)) * dt))
        if a >= 1.0:
            return tg, vel
        out, vout = {}, {}
        for k, q in tg.items():
            q0 = self.targets.get(k)
            if q0 is None:
                i = ctx.cmd.index.get(k)
                q0 = float(ctx.cmd.targets[i]) if i is not None else q
            out[k] = q0 + a * (q - q0)
            vout[k] = vel.get(k, 0.0) * a
        self.slew_events = getattr(self, "slew_events", 0) + 1
        if self.slew_events <= 20 or self.slew_events % 50 == 0:
            ctx.mark(event="cmd_slew", side=self.side, step_mm=round(1e3 * float(np.linalg.norm(p1 - p0)), 2),
                     goal_step_mm=round(1e3 * float(np.linalg.norm(dg_p)), 2), scale=round(a, 3),
                     owner=type(self.owner).__name__ if self.owner is not None else None)
        return out, vout

    def _guard_jump(self, ctx: SkillContext, tg: dict, vel: dict, dt: float, t: float):
        """Opt-in (`jump_guard`): the hand the joint targets put in space may not move faster than the planned
        wrist track plus a margin. A per-tick IK that sat on a keep-out (the left upper arm on the chest guard,
        34 mm residual) and then let go stepped the targets so that the commanded wrist jumped 6-9 cm in 50 ms during
        the final approach; the thumb hit the bottle at 12 N and toppled it. When the commanded wrist would move faster
        than v_cap = jump_gain x |planned speed| + jump_margin (m/s), every joint step of this tick is scaled down by the
        same factor (the posture change is spread over the next ticks, the path is kept)."""
        kin = ctx.kin
        try:
            base = np.asarray(ctx.cmd.targets, float).copy()
            for k, v in tg.items():
                i = ctx.cmd.index.get(k)
                if i is not None:
                    base[i] = v
            kin.set_commanded(base)
            pw = np.asarray(kin.wrist(self.side).p, float)
        except Exception:
            return tg, vel
        prev = getattr(self, "_guard_pw", None)
        self._guard_pw = pw
        if prev is None or self.track is None:
            return tg, vel
        v_plan = float(self.track.speed(t)) if hasattr(self.track, "speed") else 0.0
        v_cap = self.jump_gain * v_plan + self.jump_margin
        v = float(np.linalg.norm(pw - prev)) / max(dt, 1e-6)
        if v <= v_cap:
            return tg, vel
        a = v_cap / v
        out, vout = {}, {}
        for k, q in tg.items():
            q0 = self.targets.get(k, q)
            out[k] = q0 + a * (q - q0)
            vout[k] = vel.get(k, 0.0) * a
        self._guard_pw = prev + a * (pw - prev)
        self.jump_events = getattr(self, "jump_events", 0) + 1
        if self.jump_events <= 20 or self.jump_events % 50 == 0:
            ctx.mark(event="jump_guard", side=self.side, v=round(v, 2), v_cap=round(v_cap, 2), scale=round(a, 3),
                     owner=type(self.owner).__name__ if self.owner is not None else None)
        return out, vout


FF_JOINTS = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")


def trunk_ff_offsets(ctx: SkillContext, side: str, tg: dict | None = None, *, gain: float = 1.0, lead: float = 0.0,
                     max_m: float = 0.04, w_rot: float = 0.5) -> dict:
    """Arm-joint target offsets (rad) that cancel, at the wrist, the trunk joints' measured
    deviation from their targets. The commanded posture is ctx.cmd.targets with `tg` ({actuator: value}) written over
    it; the wrist of [arm at its targets, trunk as MEASURED (+ lead s of its measured rate)] is moved onto the wrist of
    [everything at its targets] by one damped Jacobian step over the shoulder, elbow, forearm and wrist joints
    (position and orientation; scaled down when the displacement exceeds max_m). Observation and private model only.
    For any skill, joint-space ones included: add the offsets to the arm targets it writes, every tick, and do NOT
    feed them back into the skill's own state (PlanExecutor.TRUNK_COMP does that for a whole plan). {} on failure."""
    from .kin import TRUNK
    kin = ctx.kin
    try:
        qm = np.asarray(ctx.obs["mj_qpos"], float)
        qv = np.asarray(ctx.obs["mj_qvel"], float)
        kin.sync(qm)
        base = np.asarray(ctx.cmd.targets, float).copy()
        for k, v in (tg or {}).items():
            i = ctx.cmd.index.get(k)
            if i is not None:
                base[i] = v
        kin.set_commanded(base)
        w0 = kin.wrist(side)
        p0, R0 = np.asarray(w0.p, float).copy(), np.asarray(w0.R, float).copy()
        for n in TRUNK:
            i = kin.index.get(n)
            if i is None or kin.qadr[i] < 0:
                continue
            kin.d.qpos[kin.qadr[i]] = qm[kin.qadr[i]] + lead * qv[kin.dadr[i]]
        kin._fk()
        w1 = kin.wrist(side)
        dp = p0 - np.asarray(w1.p, float)
        dr = rv(R0 @ np.asarray(w1.R, float).T)
        g = float(gain)
        n = float(np.linalg.norm(dp))
        if n > float(max_m):
            g *= float(max_m) / n
        names = [k for k in (f"{side}_{j}" for j in FF_JOINTS) if k in ctx.cmd.index and (tg is None or k in tg)]
        if not names:
            return {}
        return kin.jacobian_step(side, g * dp, g * dr, joints=names, w_rot=w_rot)
    except Exception:                                       # noqa: BLE001
        return {}


def approach_dir(shape, R) -> np.ndarray:
    d_loc = getattr(shape, "approach_dir_local", None) if shape is not None else None
    d = np.asarray(R) @ (np.asarray(d_loc, float) if d_loc is not None else np.array([0.0, 0.0, -1.0]))
    return d / max(float(np.linalg.norm(d)), 1e-9)


def mga_a(ctx: SkillContext, side: str, shape, size: float | None) -> float:
    """The shape's aperture parameter a in [-1, 0] whose thumb-index aperture is 0.75 x size + 35 mm (Jeannerod's
    maximum grip aperture); -0.5 when the hand layer cannot measure apertures."""
    if shape is None or size is None:
        return -0.5
    hm = ctx.hands.get(side) if ctx.hands else None
    target = 0.75 * float(size) + 0.035
    try:
        lo, hi = -1.0, 0.0
        a_lo, a_hi = hm.aperture_m(shape.at(lo)), hm.aperture_m(shape.at(hi))
        if a_lo is None or a_hi is None:
            return -0.5
        if a_hi >= target:
            return 0.0
        if a_lo <= target:
            return -1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if hm.aperture_m(shape.at(mid)) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    except (NotImplementedError, AttributeError, TypeError):
        return -0.5


# Reach(target_keepout={...}) keys. Margins CHOSEN (the power family's GuardedReach used 10 / 4 mm; no data source).
#   shapes          None = one capsule along the object's axis from its base to its top with radius `radius` (None = the
#                   scene profile's widest radius, which INCLUDES a handle: give the body radius or `exclude` the handle);
#                   or a list in the OBJECT frame (ObjectView pos / R: base centre, local z up), each
#                   {"kind": "capsule", "a": xyz, "b": xyz, "r": m} | {"kind": "sphere", "c": xyz, "r": m} |
#                   {"kind": "box", "c": xyz, "h": half sizes, "quat": wxyz (optional, object frame)}
#   exclude         grasp regions exempt from the keep-out, object frame: [{"c": xyz, "r": m}, ...] (kin.KeepOut.exclude:
#                   a hand point whose nearest keep-out point lies inside is not held off)
#   links / margin  link groups and clearance (m) during the transport (t < the straight final approach)
#   approach_links / approach_margin   the same from the final approach on (links None = links; margin "off" = no
#                   target keep-out in the approach)
#   weight          residual weight in the IK (kin.KeepOut.weight)
# The keep-out follows the object's live pose every tick, starts relaxed to the hand's current clearance when the hand
# begins inside its margin (ramped to the margin over the first 45 % of the reach, as soften_keep_out), and is removed
# when the reach ends (the grasp that follows needs the contact).
# ArmDriver attributes a Reach(track={...}) may set (the opt-ins and the existing per-tick tracking knobs)
TRACK_KEYS = ("ik_cont", "cont_beta", "cont_step_max", "cont_trunk", "cont_trunk_gain", "homing_aw", "aw_gain", "ki_wrist", "int_gate_m", "jump_guard", "jump_gain",
              "jump_margin", "iters", "trunk_ff", "trunk_ff_lead", "trunk_ff_max", "trunk_ff_ramp", "trunk_ff_gate_m", "trunk_ff_object", "trunk_ff_below_mps", "int_dead_m", "trunk_rate", "trunk_acc")
# HGB_ARM_TRACK='{"trunk_ff": 1.0, ...}' (JSON, keys in TRACK_KEYS) sets ArmDriver class defaults for a
# whole run without editing a plan (A/B and check runs only; unset = nothing changes)
if os.environ.get("HGB_ARM_TRACK"):
    import json as _json
    for _k, _v in _json.loads(os.environ["HGB_ARM_TRACK"]).items():
        if _k not in TRACK_KEYS:
            raise ValueError(f"HGB_ARM_TRACK: unknown key {_k!r}; known {TRACK_KEYS}")
        setattr(ArmDriver, _k, _v)
TARGET_KEEPOUT = {"shapes": None, "radius": None, "exclude": (), "links": ("hand", "fingers"), "margin": 0.008,
                  "approach_links": None, "approach_margin": 0.004, "weight": 3.0}


def target_keepouts(ctx: SkillContext, obj: str, spec: dict, phase: str = "transport", margin: float | None = None):
    """The target object's keep-outs (kin.KeepOut, names "target_body[_i]") from its live pose; see TARGET_KEEPOUT."""
    from .kin import KeepOut
    o = ctx.scene.obj(obj)
    p0, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    shapes = spec.get("shapes") or [{"kind": "capsule", "a": (0.0, 0.0, 0.0), "b": (0.0, 0.0, float(o.height)),
                                      "r": float(spec.get("radius") or o.radius)}]
    links = tuple(spec.get("links") or ("hand", "fingers"))
    if phase == "approach" and spec.get("approach_links"):
        links = tuple(spec["approach_links"])
    if margin is None:
        margin = spec["approach_margin"] if phase == "approach" else spec["margin"]
    excl = tuple((p0 + R @ np.asarray(e["c"], float), float(e["r"])) for e in (spec.get("exclude") or ()))
    W = lambda v: p0 + R @ np.asarray(v, float)
    out = []
    for i, sh in enumerate(shapes):
        k = sh["kind"]
        if k == "capsule":
            params = (W(sh["a"]), W(sh["b"]), float(sh["r"]))
        elif k == "sphere":
            params = (W(sh["c"]), float(sh["r"]))
        elif k == "box":
            params = (W(sh["c"]), np.asarray(sh["h"], float), R @ quat_mat(sh.get("quat", (1.0, 0.0, 0.0, 0.0))))
        else:
            raise ValueError(f"target_keepout: unknown shape kind {k!r}")
        out.append(KeepOut(k, params, links, float(margin), "target_body" if len(shapes) == 1 else f"target_body_{i}",
                           float(spec.get("weight", 3.0)), excl))
    return out


def _strip_target_ko(ko):
    return [k for k in (ko or []) if not str(getattr(k, "name", "")).startswith("target_body")]


class Reach(Skill):
    name = "reach"

    def __init__(self, side: str, goal: Callable[[SkillContext], object], shape=None, *, size: float | None = None,
                 T: float | None = None, trunk: bool = False, standoff: float = 0.05, lift: float = 0.04,
                 stiff_arrive: float = 1.0, arrive_m: float = 0.012, arrive_deg: float = 8.0, timeout_s: float = 6.0,
                 obj: str | None = None, clear_z: float = 0.10, grip: float | None = None, approach_up: float = 0.0,
                 lead: float = 0.04, forearm_clear: float | None = None, approach_frac: float = 0.42,
                 homing_below_mps: float = 0.3, thumb_open_deg: float = 0.0, blend: float = 0.08,
                 tilt_fail_deg: float = 45.0, via=None, other_arm_clear: float | None = None,
                 retime: str | None = "default", depart: bool = True, depart_clear: float = 0.03,
                 depart_away: float = 0.04, tip_guard_N: float | None = None, upper_margin: float | None = None,
                 jump_guard: bool = False, retry_branch: bool = False, approach_v_max: float | None = None,
                 target_keepout: dict | None = None, ik_cont: float | None = None, homing_aw: bool | None = None,
                 feasible: str | None = "default", feasible_tol: float = 0.008, feasible_max: float = 0.04,
                 track: dict | None = None, track_scope: str = "default", tilt_ref: str = "auto",
                 choose_restarts: bool = False):
        self.side, self.goal, self.shape = side, goal, shape
        # tilt_ref "auto" = a MOUNTED target (reach.mounted: no free joint to the world; a wall outlet
        # whose +z is the wall normal read tilt 90 and failed at t = 0) is judged by its tilt change since the
        # reach started; free objects as before ("vertical" = the old rule for every target).
        # choose_restarts (opt-in): goal candidates are judged with a plan-time solve with restarts (kin.solve
        # restarts=True, 150 iterations) instead of kin.reachable's single solve (arm-only press poses judged
        # 123-222 mm short that the restarts reach to 0.1 mm)
        self.tilt_ref, self.choose_restarts = tilt_ref, bool(choose_restarts)
        # opt-ins (None = leave the arm driver as it is): ik_cont / homing_aw set ArmDriver.ik_cont /
        # .homing_aw at the start (they persist for the skills that follow on this arm). feasible: None | "check" |
        # "project": at the start the goal is solved once with the reach's keep-outs (150 iterations, restarts, the
        # per-tick solve's margins); "check" marks the residual and what binds ("feasibility"); "project" also replaces
        # an unreachable goal (residual > feasible_tol m) by the closest pose the IK reaches, so the whole path is one the
        # arm can follow (arm_tracking: the glass goal is 22-29 mm out of reach for the whole straight-in approach; the
        # per-tick IK then sits on its keep-outs and flips posture branches)
        self.ik_cont, self.homing_aw = ik_cont, homing_aw
        # track (opt-in): {ArmDriver attribute: value} set at the start, keys in TRACK_KEYS (e.g. {"ik_cont":
        # 0.003, "homing_aw": True}); they persist on the arm's driver for the skills that follow
        bad = sorted(set(track or {}) - set(TRACK_KEYS))
        if bad:
            raise ValueError(f"Reach(track=...): unknown keys {bad}; known {TRACK_KEYS}")
        self.track_opts = {**dict(self.TRACK or {}), **dict(track or {})}
        # track_scope: "persist" (the options stay on the arm's driver for every later skill), "reach" (restored when
        # this reach ends), "grasp" (restored when the arm captures the held object, ArmDriver.capture: lift / carry /
        # place run as before). With "persist", Place's descent never closed its last 2-13 mm (soda 13/20 vs 18/20,
        # homing_aw bleeding the object integral the descent relies on); tv_remote's slab pinch failed the same way
        # (or a dict {option: scope}, unnamed options "persist": e.g. {"homing_aw": "grasp"} keeps the IK continuity
        # through the hold / shake / turn but gives Place its integral back)
        self.track_scope = self.TRACK_SCOPE if track_scope == "default" else track_scope
        for sc in (self.track_scope.values() if isinstance(self.track_scope, dict) else (self.track_scope,)):
            if sc not in ("persist", "reach", "grasp"):
                raise ValueError(f"Reach(track_scope=...): persist | reach | grasp (or a dict of them), not {sc!r}")
        self.feasible = self.FEASIBLE if feasible == "default" else feasible
        self.feasible_tol, self.feasible_max = float(feasible_tol), float(feasible_max)
        self._proj_dp = None
        # target_keepout (opt-in; None = unchanged): the TARGET object (excluded from the keep-outs, the
        # hand must reach it) is added back as a keep-out for the hand / fingers while this reach drives, except for its
        # declared grasp region, so the open hand cannot sweep into the object's body on the way in (the mug handle
        # reach hit the mug body at ~0.8 m/s and moved it 27-558 mm). See TARGET_KEEPOUT for the keys.
        self.target_keepout = ({**TARGET_KEEPOUT, **dict(target_keepout)} if target_keepout else None)
        # approach_v_max (opt-in, m/s; None = unchanged): the straight final approach (standoff + lead, along
        # the approach direction) is stretched so its min-jerk peak speed is at most this (T_app >= 1.875 L / v). The
        # traces of the drink_water left-wrap topples (held-out h101 / h102): a thumb / finger tip hit the bottle while
        # the wrist was still 1-8 cm short of its grasp pose at 0.6-0.8 m/s (the transport's deceleration blended
        # into the approach); people slow the last part of a reach to grasp (Jeannerod 1984; Marteniuk et al. 1987:
        # longer deceleration for a precision demand). Use with blend 0 to keep the transport out of the approach.
        self.approach_v_max = approach_v_max
        self.size, self.T, self.trunk, self.standoff, self.lift = size, T, trunk, standoff, lift
        self.stiff_arrive, self.arrive_m, self.arrive_deg, self.timeout_s = stiff_arrive, arrive_m, arrive_deg, timeout_s
        self.obj, self.clear_z, self.grip, self.approach_up = obj, clear_z, grip, approach_up
        self.lead, self.forearm_clear, self.approach_frac = lead, forearm_clear, approach_frac
        self.homing_below_mps = homing_below_mps
        self.thumb_open_deg = thumb_open_deg
        self.blend, self.tilt_fail_deg, self.via = blend, tilt_fail_deg, via
        self.other_arm_clear = other_arm_clear      # m, the other arm's keep-out margin (default 15 mm); ~5 mm when
        #                                             the hands work together on one object (uncapping a held bottle)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.t_expected_end = None
        self.choice = None
        # one speed bell for the whole reach (motion.PoseTrack.retime: the submovements' path, re-timed as one
        # movement); None keeps the first timing (one bell per submovement: 4-10 speed peaks, LDLJ -11..-22)
        self.retime = self.RETIME if retime == "default" else retime
        # depart: rise first when the fingertips start within depart_clear (m) above an object's top and
        # within its radius + depart_clear horizontally (see start); objects this hand holds are not obstacles
        self.depart, self.depart_clear, self.depart_away_m = bool(depart), float(depart_clear), float(depart_away)
        self.tip_guard_N = tip_guard_N
        self.upper_margin = upper_margin            # m, the body_upper keep-out's margin for this reach (None: kin's 0)
        self.jump_guard = bool(jump_guard)          # opt-in: ArmDriver._guard_jump while this reach drives
        # opt-in: when the previous attempt of this reach failed on the IK (stuck short of the goal, e.g. the upper
        # arm on the chest guard: 6 retries 44-51 mm short), the retry first solves the goal at plan time
        # with restarts and pulls the per-tick solves toward that posture (ArmDriver.q_nom) for this attempt
        self.retry_branch = bool(retry_branch)
        self._last_fail = None
        self.depart_dz, self.depart_near, self.depart_away = 0.0, None, np.zeros(3)

    RETIME = os.environ.get("HGB_ADL_RETIME") or None      # e.g. "bell:0.42" (peak speed at 42 % of the reach)
    # plan-wide defaults of the opt-ins (a default flip is one line here; both OFF = the earlier behaviour)
    FEASIBLE = None                                        # Reach(feasible="default") -> this (None | "check" | "project")
    TRACK: dict = {}                                       # merged under Reach(track=...)
    TRACK_SCOPE = "persist"                                # Reach(track_scope="default") -> this

    def _goal(self, ctx: SkillContext) -> Pose:
        """goal(ctx) may return one Pose or candidates ([Pose] or [(az, Pose)]); with candidates the first call picks
        one with kin.choose (reachable with the keep-outs, least lean, largest margins) and later calls keep it."""
        g = self.goal(ctx)
        if isinstance(g, (list, tuple)) and g and not hasattr(g, "p"):
            poses = [c[1] if isinstance(c, tuple) else c for c in g]
            if self.choice is None:
                kin = ctx.kin
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                p_start = np.asarray(kin.wrist(self.side).p, float)
                kw = {"trunk": self.trunk, "keep_out": self._ko}
                if self.shape is not None:
                    kw["hand_q"] = self.shape.at(1.0)
                # among the candidates the IK reaches (keep-outs on), the one whose straight-in approach continues the
                # transport most directly: the corner between the transport (start -> approach start) and the approach
                # direction is what swings the open hand sideways into the object (seeds 1-2, 2026-11-13: az -42 vs
                # -22 with kin.choose's lean/margin ranking alone); the trunk lean breaks near-ties
                best, sol = None, None
                for i, P in enumerate(poses):
                    try:
                        if self.choose_restarts:                     # opt-in
                            so = kin.reachable(self.side, P, iters=150, restarts=True, **kw)
                        else:
                            so = kin.reachable(self.side, P, **kw)
                    except (AttributeError, NotImplementedError, TypeError):
                        so = None
                    d_i = approach_dir(self.shape, P.R)
                    far = P.p - (self.standoff + self.lead) * d_i
                    v = far - p_start
                    v = v / max(float(np.linalg.norm(v)), 1e-9)
                    corner = math.degrees(math.acos(float(np.clip(v @ d_i, -1.0, 1.0))))
                    lean = sum(abs(x) for x in (getattr(so, "lean_deg", None) or {}).values())
                    bad = 0 if (so is None or so.ok) else 1
                    key = (bad, corner + 0.5 * lean)
                    if best is None or key < best[0]:
                        best, sol = (key, i), so
                i = best[1]
                self.choice = int(i)
                az = g[i][0] if isinstance(g[i], tuple) else None
                ctx.mark(skill=self.name, side=self.side, event="choose", i=self.choice, az=az, n=len(poses),
                         ok=getattr(sol, "ok", None), lean=getattr(sol, "lean_deg", None),
                         err_mm=round(sol.pos_err_m * 1e3, 1) if sol is not None else None)
            g = poses[self.choice]
        return Pose(np.asarray(g.p, float).copy(), np.asarray(g.R, float).copy())

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk = self.trunk
        if self.jump_guard:
            drv.jump_guard, drv._guard_pw = True, None
        new = dict(self.track_opts)
        if self.ik_cont is not None:
            new["ik_cont"] = float(self.ik_cont)
        if self.homing_aw is not None:
            new["homing_aw"] = bool(self.homing_aw)
        scope_of = ((lambda k: self.track_scope.get(k, "persist")) if isinstance(self.track_scope, dict)
                    else (lambda k: self.track_scope))
        rest = getattr(drv, "_track_restore", None) or {}
        for k in new:
            sc = scope_of(k)
            if sc != "persist" and not any(k in g for g in rest.values()):
                rest.setdefault(sc, {})[k] = getattr(drv, k, None)
        drv._track_restore = rest or None
        for k, v in new.items():
            setattr(drv, k, v)
        self.choice = None
        self._proj_dp = None
        self._far_up = 0.0
        obj = self.obj
        self._ko = trim_under(ctx, keep_outs(ctx, s, exclude=(obj,) if obj else (), forearm_clear=self.forearm_clear, goal_p=_goal_p(self, ctx),
                                             other_arm_clear=self.other_arm_clear), obj)
        self.G = self._goal(ctx)
        if obj is None:
            obj = nearest_object(ctx, self.G.p)
            self._ko = trim_under(ctx, keep_outs(ctx, s, exclude=(obj,) if obj else (), forearm_clear=self.forearm_clear, goal_p=_goal_p(self, ctx),
                                                 other_arm_clear=self.other_arm_clear), obj)
        self.target_obj = obj
        self.obj_xy = np.asarray(ctx.scene.obj(obj).pos[:2], float).copy() if obj else None
        # a target the other hand holds (a cap on the bottle the left hand presents tilted 45-50 deg toward the right
        # forearm) is judged by its tilt CHANGE since the reach started, not by its tilt from vertical: tilt_fail_deg
        # 45 read the left hand's 50-deg presentation as a toppled cap and failed every retry
        self.held_by_other = bool(obj) and self._held_by_other(ctx, s, obj)
        self.tilt0 = float(ctx.scene.obj(obj).tilt_deg) if (obj and self.held_by_other) else 0.0
        if obj and not self.held_by_other and self.tilt_ref == "auto" and mounted(ctx, obj):
            self.tilt0 = float(ctx.scene.obj(obj).tilt_deg)                 # a mounted target cannot topple
            ctx.mark(skill=self.name, side=s, event="tilt_ref", obj=obj, mounted=True, tilt0=round(self.tilt0, 1))
        self._ko = self._other_hand_rule(ctx, s, obj, self._ko)
        if self.upper_margin is not None and self._ko:
            import dataclasses
            self._ko = [dataclasses.replace(k, margin=float(self.upper_margin))
                        if getattr(k, "name", "") == "body_upper" and dataclasses.is_dataclass(k) else k for k in self._ko]
        drv.keep_out = self._ko
        drv.ko_ramp = None
        drv.forearm_clear = self.forearm_clear
        drv.q_nom = None
        drv.trunk_bounds = self._trunk_box(ctx) if (self.trunk and self.TRUNK_BOX_DEG) else None
        if self.feasible:
            self._feasibility(ctx, drv)
        d = approach_dir(self.shape, self.G.R)
        # The final approach is ONE straight segment along the approach direction (the C of the wrap: the object
        # passes between the thumb and the fingertips) from `standoff + lead` back, `approach_up` higher; the
        # transport before it ends there with the hand already turned, so the open hand never sweeps sideways into
        # the object. The transport and the approach overlap by `blend` x T (a long deceleration into the approach,
        # not a stop; a straight-in approach longer than ~10 cm or a deeper blend let the hand meet the cup early in
        # physics: 2026-11-13 runs r15 / r16)
        far = self.G.p - (self.standoff + self.lead) * d + np.array([0.0, 0.0, self.approach_up + self._far_up])
        p0, R0 = tr.p_end.copy(), tr.R_end.copy()
        # depart: a hand that starts with its fingers just above / beside an object (it has just let go of a lid next
        # to the cup it reaches for next) first moves straight up and away from that object, keeping its orientation,
        # so its fingers clear the object's top before the transport turns the hand (the fingers 5 mm over the cup
        # rim toppled it 0.5 s in; a 9 mm rise was not enough, the turn swung the curled index into the rim; crossing
        # high over the approach start jammed the upper
        # arm into the chest at 196 N, so the transport now goes straight on from the departed pose)
        self.depart_dz, self.depart_away = self._depart(ctx, s, p0) if self.depart else (0.0, np.zeros(3))
        p_dep = p0 + np.array([0.0, 0.0, self.depart_dz]) + self.depart_away
        dist = float(np.linalg.norm(far - p_dep)) + float(np.linalg.norm(p_dep - p0)) + self.standoff + self.lead
        if self.via is not None:
            v_ = np.asarray(self.via(ctx) if callable(self.via) else self.via, float)
            dist = float(np.linalg.norm(v_ - p0) + np.linalg.norm(far - v_)) + self.standoff + self.lead
        T = float(self.T) if self.T else M.reach_duration(dist)
        t0 = ctx.t
        tz = ctx.scene.table_z
        z_over = max(far[2] + self.lift, tz + self.clear_z)
        edge_y = self._edge_y(ctx)
        t_app = t0 + (1.0 - self.approach_frac) * T
        if self.depart_dz > 0.0:
            # up and away over the first 25 % of the reach; the transport (absolute targets, overlapping submovements:
            # one blended path) starts at 18 %, its turn of the hand slow at first (min-jerk)
            tr.add(t0, 0.25 * T, p=p_dep, R=R0, label="reach_depart")
            ctx.mark(skill=self.name, side=s, event="depart", dz_mm=round(1e3 * self.depart_dz, 1), near=self.depart_near,
                     away_mm=[round(1e3 * float(x), 1) for x in self.depart_away[:2]])
            t0_path = t0 + 0.18 * T
        else:
            t0_path = t0
        if self.via is not None:
            # a plan-given via point (e.g. an arc over another object): the wrist passes near it, blended like the
            # other submovements (the transport to the approach start begins at 30 % of T)
            via = np.asarray(self.via(ctx) if callable(self.via) else self.via, float)
            tr.add(t0, 0.45 * T, p=via, R=ex(0.5 * rv(self.G.R @ R0.T)) @ R0, label="reach_via")
            t_o = t0 + 0.30 * T
        elif p0[2] < z_over - 0.03 and self.depart_dz == 0.0:
            # over and in: rise before crossing the table edge, then to the approach start. A hand starting below the
            # table top (in the lap) first rises with its fingertips kept behind the edge (the wrist goes back by as
            # much as the tips lead it) and keeps its orientation until the table top is cleared
            via_y = min(p0[1] + 0.25 * (far[1] - p0[1]), edge_y - 0.04)
            R_via = ex(0.5 * rv(self.G.R @ R0.T)) @ R0
            t_o = t0 + 0.22 * T
            if p0[2] < tz:
                lead_y = self._tips_lead(ctx, s, p0)
                via_y = min(p0[1], edge_y - 0.03 - lead_y)
                R_via, t_o = R0, t0 + 0.30 * T
            via = np.array([p0[0] + 0.3 * (far[0] - p0[0]), via_y, z_over])
            tr.add(t0, 0.45 * T, p=via, R=R_via, label="reach_via")
        else:
            t_o = t0_path
        tr.add(t_o, t_app + self.blend * T - t_o, p=far, R=self.G.R, label="reach_over")
        T_app = t0 + T - t_app
        if self.approach_v_max:
            L_app = float(np.linalg.norm(self.G.p - far))
            T_app = max(T_app, 1.875 * L_app / float(self.approach_v_max))
        self.t_end = tr.add(t_app, T_app, p=self.G.p, R=self.G.R, label="reach_approach")
        self.t_expected_end = self.t_end
        self.t0, self.T_run, self.t_app = t0, T, t_app
        drv.soften_keep_out(ctx, 0.45 * T)
        if self.target_keepout and obj:
            self._target_ko_start(ctx, drv, 0.45 * T)
        if self.retry_branch and self._last_fail is not None:
            self._branch_nominal(ctx, drv)
        self._last_fail = None
        # hand: current -> maximum aperture at 65 % -> grasp preshape by the end of the transport
        self.hand_names = hand_actuators(ctx, s)
        self.q_start = commanded(ctx, self.hand_names)
        if self.shape is not None:
            self.q_mga = self.shape.at(mga_a(ctx, s, self.shape, self.size))
            self.q_pre = self.shape.at(0.0)
            # the thumb swung `thumb_open_deg` out of the preshape (less CMC flexion: radial abduction) while the hand
            # comes in, so the open C passes the object with room (the short cup's preshape thumb grazes the rim
            # along a straight approach: 0 mm clearance; -20 deg gives 7-10 mm, kinematic scan); WrapGrasp brings it
            # back during the first half of the closure, after the palm has seated
            k = f"{s}_thumb_cmc_flex"
            if self.thumb_open_deg and k in self.q_pre:
                for q in (self.q_mga, self.q_pre):
                    q[k] = q[k] - math.radians(self.thumb_open_deg)
        else:
            self.q_mga = self.q_pre = None
        self.t_mga, self.t_pre = t0 + 0.65 * T, t_app + 0.7 * (self.t_end - t_app)
        if self.retime:
            # the hand's schedule (MGA, preshape) and the approach gate were planned on the submovements' clock: map
            # them through the inverse of the warp so they happen at the same place on the path
            # "<profile>" re-times the whole reach; "transport:<profile>" only the rise + transport (the straight final
            # approach keeps its own slow min-jerk: a faster entry into the approach knocked the bottle)
            prof, t_rt = self.retime, self.t_end
            if prof.startswith("transport:"):
                prof, t_rt = prof.split(":", 1)[1], t_app + self.blend * T
            tr.retime(t0, t_rt, profile=prof)
            w = next((sg.warp for sg in tr.segments if sg.warp is not None), None)
            if w is not None:
                inv = lambda x: float(np.interp(x, w.tau, w.t))
                self.t_mga, self.t_pre, self.t_app = inv(self.t_mga), inv(self.t_pre), inv(self.t_app)
        ctx.mark(skill=self.name, side=s, event="plan", T=round(T, 3), dist=round(dist, 3), obj=obj,
                 goal=[round(float(x), 4) for x in self.G.p])

    # a seated reach leans the trunk forward and turns it a little; it does not lean back (before: the left reach's
    # rise out of the lap leaned Spine1 back 4 deg in 0.4 s, the chest hit the chair (58 N) and the jolt moved the idle
    # right hand > 5 cm/s, which the rubric took as the right reach's onset at 0.13 s)
    # OFF (None) by default: in a test it changed the left approach and the bottle was knocked over; the lean-back is
    # gone anyway once the start keep-out is softened (ArmDriver.soften_keep_out)
    TRUNK_BOX_DEG = None            # e.g. {"flex": (-1.0, 25.0), "rot": (-15.0, 15.0), "lat": (-5.0, 5.0)}

    def _trunk_box(self, ctx: SkillContext) -> dict:
        from .kin import TRUNK
        out = {}
        for nm in TRUNK:
            i = ctx.cmd.index.get(nm)
            if i is None:
                continue
            q0 = float(ctx.cmd.targets[i])
            lo, hi = self.TRUNK_BOX_DEG[nm.split("_")[-1]]
            out[nm] = (q0 + math.radians(lo), q0 + math.radians(hi))
        return out

    def _tilt_off(self, ctx: SkillContext) -> float:
        """Degrees the target's axis is off its reference: vertical, or for a target the other hand holds the axis
        it had when the reach started."""
        return abs(float(ctx.scene.obj(self.target_obj).tilt_deg) - getattr(self, "tilt0", 0.0))

    @staticmethod
    def _held_by_other(ctx: SkillContext, side: str, obj: str) -> bool:
        """The other hand holds the target or the object it sits on (its grasp shape is on the blackboard, or it
        touches it now)."""
        other = "L" if side == "R" else "R"
        tb = np.asarray(ctx.scene.obj(obj).base, float)
        for n in ctx.scene.names:
            o = ctx.scene.obj(n)
            if n != obj and float(np.linalg.norm(np.asarray(o.top, float) - tb)) >= 0.03:
                continue
            shp = ctx.blackboard.get(f"grasp_shape_{n}")
            if (shp is not None and getattr(shp, "side", None) == other) or hand_forces(ctx, other, n):
                return True
        return False

    @staticmethod
    def _other_hand_rule(ctx: SkillContext, side: str, obj: str | None, ko):
        """When the other hand holds the target or the object it sits on (uncapping a held bottle), the hands may
        touch: the other arm's keep-out margin drops to 0 (contact allowed, no penetration; selfcol v3 handles the
        contact physically), as people's fingers do."""
        if not ko or obj is None:
            return ko
        import dataclasses
        other = "L" if side == "R" else "R"
        tb = np.asarray(ctx.scene.obj(obj).base, float)
        held = set()
        for n in ctx.scene.names:
            o = ctx.scene.obj(n)
            if n == obj or float(np.linalg.norm(np.asarray(o.top, float) - tb)) < 0.03:
                if hand_forces(ctx, other, n):
                    held.add(n)
        if not held:
            return ko
        return [dataclasses.replace(k, margin=0.0) if getattr(k, "name", "") == "other_arm" and dataclasses.is_dataclass(k)
                else k for k in ko]

    @staticmethod
    def _ik_diag(drv) -> dict:
        """What binds: the last IK solution's residuals, clearances per keep-out / link group (mm), joints within
        1 deg of their margin walls, the solver's note."""
        ik = drv.ik
        if ik is None:
            return {}
        cl = {k: {g: round(v * 1e3, 1) for g, v in vv.items()} for k, vv in (getattr(ik, "clearances", None) or {}).items()}
        walls = {j: m for j, m in (ik.margins or {}).items() if m < 1.0}
        return {"ik_err_mm": round(ik.pos_err_m * 1e3, 1), "rot_err_deg": round(math.degrees(ik.rot_err_rad), 1),
                "clearances_mm": cl, "joints_at_walls": walls, "note": getattr(ik, "note", ""),
                "homing_integral_mm": [round(float(x) * 1e3, 1) for x in drv.off_p],
                "homing_saturated": bool(np.max(np.abs(drv.off_p)) >= drv.off_max_wrist - 1e-4)}

    def _feasibility(self, ctx: SkillContext, drv) -> None:
        """feasible="check" | "project" (see __init__). Plan-time solves with this reach's keep-outs (+ the target keep-out
        of the final approach when target_keepout is on), the per-tick solve's margins / rotation weight, the hand in its
        preshape: (a) the approach start (restarts), then the goal warm-started from it (the order the hand meets them),
        (b) the goal with restarts from the current posture; the better solution without keep-out penetration (> 2 mm)
        counts. Marks event "feasibility". "project" replaces the goal by the reached pose when the residual exceeds
        feasible_tol and the move is at most feasible_max (m) with no penetration (else marks "project_rejected")."""
        kin = ctx.kin
        try:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            q0 = kin.d.qpos.copy()
            ko = list(self._ko or [])
            if self.target_keepout and self.target_obj and self.target_keepout.get("approach_margin") != "off":
                ko += target_keepouts(ctx, self.target_obj, self.target_keepout, "approach")
            kw = {"trunk_mode": "always"} if self.trunk else {}
            if self.trunk and drv.trunk_bounds:
                kw["trunk_bounds"] = drv.trunk_bounds
            if self.shape is not None:
                kw["hand_q"] = self.shape.at(0.0)
            kw.update(keep_out=ko or None, w_rot=drv.w_rot, margin_deg=drv.margin_deg, continuation=False)
            d = approach_dir(self.shape, self.G.R)
            far = Pose(self.G.p - (self.standoff + self.lead) * d + np.array([0.0, 0.0, self.approach_up]), self.G.R)
            cands = []
            s_far = kin.solve(self.side, far, trunk=self.trunk, iters=150, restarts=True, **kw)
            s_a = kin.solve(self.side, self.G, trunk=self.trunk, iters=150, restarts=False, **kw)
            cands.append(("via_far", s_a, kin.wrist(self.side)))
            kin.d.qpos[:] = q0
            kin._fk()
            s_b = kin.solve(self.side, self.G, trunk=self.trunk, iters=150, restarts=True, **kw)
            cands.append(("restarts", s_b, kin.wrist(self.side)))
            kin.d.qpos[:] = q0
            kin._fk()
        except Exception as e:                              # noqa: BLE001
            ctx.mark(skill=self.name, side=self.side, event="feasibility", error=repr(e)[:160])
            return
        key = lambda c: (c[1].penetration_m > 0.002, c[1].pos_err_m + 0.01 * c[1].rot_err_rad)
        how, sol, w = min(cands, key=key)
        p_r, R_r = np.asarray(w.p, float).copy(), np.asarray(w.R, float).copy()
        off = p_r - self.G.p
        binds = {k: round(1e3 * min(v.values()), 1) for k, v in (sol.clearances or {}).items() if v and min(v.values()) < 0.015}
        walls = {j: m for j, m in (sol.margins or {}).items() if m < drv.margin_deg + 0.5}
        bad = sol.pos_err_m > self.feasible_tol
        ctx.mark(skill=self.name, side=self.side, event="feasibility", err_mm=round(1e3 * sol.pos_err_m, 1),
                 rot_deg=round(math.degrees(sol.rot_err_rad), 1), offset_mm=[round(1e3 * float(x), 1) for x in off],
                 far_err_mm=round(1e3 * s_far.pos_err_m, 1), how=how, pen_mm=round(1e3 * sol.penetration_m, 1),
                 binds_mm=binds, walls_deg=walls, note=getattr(sol, "note", ""), reachable=not bad, mode=self.feasible,
                 # the error at the returned posture (err_mm is Kin.solve's legacy value, measured before its
                 # last step; with solve_defaults err="final" both are the final one)
                 err_final_mm=round(1e3 * sol.pos_err_true_m, 1), far_err_final_mm=round(1e3 * s_far.pos_err_true_m, 1),
                 reachable_final=not (sol.pos_err_true_m > self.feasible_tol))
        if bad and self.feasible == "project":
            if sol.penetration_m > 0.002 or float(np.linalg.norm(off)) > self.feasible_max:
                ctx.mark(skill=self.name, side=self.side, event="project_rejected", err_mm=round(1e3 * sol.pos_err_m, 1),
                         pen_mm=round(1e3 * sol.penetration_m, 1))
                return
            self._proj_dp = off
            self.G = Pose(p_r, R_r, dict(getattr(self.G, "meta", None) or {}, projected_mm=round(1e3 * sol.pos_err_m, 1)))
            ctx.mark(skill=self.name, side=self.side, event="goal_projected", offset_mm=[round(1e3 * float(x), 1) for x in off])
        if self.feasible == "project":
            self._lift_far(ctx, drv, kw, q0)

    def _lift_far(self, ctx: SkillContext, drv, kw: dict, q0) -> None:
        """feasible="project": the straight final approach starts `standoff + lead` back along the approach direction, which
        for a C-approach rising toward the object is its LOWEST point (arm_tracking: on the glass the projected goal was
        reachable but the approach start still 10-12 mm out of reach, the wrist 17 mm over the table top; the palm hit the
        table at 20-900 N). When the approach start is out of reach (> feasible_tol), it is raised by the vertical part of
        the reachable pose's offset (at most feasible_max), so the hand comes down onto the goal instead."""
        kin = ctx.kin
        d = approach_dir(self.shape, self.G.R)
        far = Pose(self.G.p - (self.standoff + self.lead) * d + np.array([0.0, 0.0, self.approach_up]), self.G.R)
        try:
            kin.d.qpos[:] = q0
            kin._fk()
            sf = kin.solve(self.side, far, trunk=self.trunk, iters=150, restarts=True, **kw)
            w = kin.wrist(self.side)
            dz = float(np.asarray(w.p, float)[2] - far.p[2])
            kin.d.qpos[:] = q0
            kin._fk()
        except Exception as e:                              # noqa: BLE001
            ctx.mark(skill=self.name, side=self.side, event="approach_lift", error=repr(e)[:160])
            return
        if sf.pos_err_m > self.feasible_tol and sf.penetration_m <= 0.002 and dz > 0.0:
            self._far_up = float(min(dz, self.feasible_max))
            ctx.mark(skill=self.name, side=self.side, event="approach_lift", far_err_mm=round(1e3 * sf.pos_err_m, 1),
                     lift_mm=round(1e3 * self._far_up, 1))

    def _target_ko_start(self, ctx: SkillContext, drv, T_ramp: float) -> None:
        """target_keepout: the hand's clearance to the target keep-out now; a hand already inside the margin starts
        with it relaxed to that clearance (- 2 mm) and ramped to the margin over T_ramp."""
        spec = self.target_keepout
        self._tko_phase = None
        self._tko_ramp = None
        m1 = float(spec["margin"])
        try:
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            cl = kin.clearances(self.side, target_keepouts(ctx, self.target_obj, spec, "transport", m1))
            cmin = min((v for g in cl.values() for v in g.values()), default=1.0)
        except Exception:                                   # noqa: BLE001
            cmin = 1.0
        if cmin < m1:
            self._tko_ramp = (ctx.t, max(float(T_ramp), 1e-3), cmin - 0.002)
        ctx.mark(skill=self.name, side=self.side, event="target_keepout", obj=self.target_obj,
                 clear_mm=round(1e3 * cmin, 1), margin_mm=round(1e3 * m1, 1),
                 approach_margin=spec["approach_margin"], n_exclude=len(spec.get("exclude") or ()))
        self._target_ko_set(ctx, drv, ctx.t)

    def _target_ko_set(self, ctx: SkillContext, drv, t: float) -> None:
        spec = self.target_keepout
        phase = "approach" if t >= getattr(self, "t_app", np.inf) else "transport"
        if phase != getattr(self, "_tko_phase", None):
            if getattr(self, "_tko_phase", None) is not None:
                ctx.mark(skill=self.name, side=self.side, event="target_keepout_phase", phase=phase)
            self._tko_phase = phase
        m = spec["approach_margin"] if phase == "approach" else spec["margin"]
        if m is None:
            m = spec["margin"]
        kos = []
        if m != "off":
            m = float(m)
            r = getattr(self, "_tko_ramp", None)
            if r is not None:
                t0, Tr, m0 = r
                u = M.minjerk((t - t0) / Tr)
                m = min(m, m0 + u * (float(spec["margin"]) - m0))
                if u >= 1.0:
                    self._tko_ramp = None
            kos = target_keepouts(ctx, self.target_obj, spec, phase, m)
        drv.keep_out = _strip_target_ko(drv.keep_out) + kos

    def _branch_nominal(self, ctx: SkillContext, drv) -> None:
        """retry_branch: a plan-time solve of the goal with restarts (from the arm seeds); if it reaches the goal clearly
        better than the stuck per-tick posture, its arm joints become the nominal posture of this attempt."""
        kin = ctx.kin
        try:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kw = {"hand_q": self.shape.at(1.0)} if self.shape is not None else {}
            sol = kin.solve(self.side, self.G, trunk=self.trunk, keep_out=self._ko, iters=150, restarts=True, **kw)
        except Exception as e:                       # noqa: BLE001
            ctx.mark(skill=self.name, side=self.side, event="retry_branch", error=repr(e)[:120])
            return
        from .kin import TRUNK
        drv.q_nom = {k: float(v) for k, v in sol.targets.items() if k not in TRUNK and k.startswith(self.side + "_")}
        ctx.mark(skill=self.name, side=self.side, event="retry_branch", err_mm=round(1e3 * sol.pos_err_m, 1), ok=bool(sol.ok),
                 note=getattr(sol, "note", ""))

    def _depart(self, ctx: SkillContext, side: str, p_wrist) -> tuple[float, np.ndarray]:
        """(dz, away): how far (m) the wrist first rises so every hand point is depart_clear above the top of each object
        it starts beside, and a horizontal step (depart_away m) straight away from the nearest such object's axis.
        "Beside" = a hand point (the fingertips at the commanded pose and every hand link as measured) horizontally
        within the object's radius + depart_clear of its axis and lower than its top + depart_clear. Only free objects
        standing on the table count (base within 3 cm of the table top, tilt < 20 deg, touched by no hand now): a held
        bottle and the cap on it move with the holding hand. (0, 0) when nothing is that close (the common case: a reach
        from the lap)."""
        none = (0.0, np.zeros(3))
        try:
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            tips = np.asarray(kin.fingertips(side), float)
        except (AttributeError, NotImplementedError, KeyError, TypeError):
            return none
        # every hand link (measured) as well as the tips: the curled index's middle phalanx was the low point over
        # the rim, the tip itself 8 cm from the cup's axis
        pre = hand_link(side)
        links = [i for i, n in enumerate(ctx.info["link_names"]) if n.startswith(pre)]
        if links:
            tips = np.vstack([tips, np.asarray(ctx.obs["link_pos"], float)[links]])
        tz = float(ctx.scene.table_z)
        if float(tips[:, 2].min()) < tz:                  # a hand starting under the table: the over-and-in rise
            return none
        c = self.depart_clear
        dz, near, dmin, away = 0.0, None, 9.0, np.zeros(3)
        for n in ctx.scene.names:
            o = ctx.scene.obj(n)
            if (hand_forces(ctx, "L", n) or hand_forces(ctx, "R", n)
                    or abs(float(o.base[2]) - tz) > 0.03 or float(o.tilt_deg) > 20.0):
                continue
            top = float(np.asarray(o.top, float)[2])
            b = np.asarray(o.base, float)
            r = float(o.radius) + c
            for tp in tips:
                dh = float(np.linalg.norm(tp[:2] - b[:2]))
                if dh < r and tp[2] < top + c:
                    dz = max(dz, top + c - float(tp[2]))
                    if dh - float(o.radius) < dmin:
                        dmin, near = dh - float(o.radius), n
                        u = np.r_[tp[:2] - b[:2], 0.0]
                        away = u / max(float(np.linalg.norm(u)), 1e-9)
        self.depart_near = near
        if near is None:
            return none
        return min(dz, 0.12), self.depart_away_m * away

    @staticmethod
    def _tips_lead(ctx: SkillContext, side: str, p_wrist) -> float:
        """How far (m, along +y, toward the table) the fingertips are ahead of the wrist at the commanded pose."""
        try:
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            tips = np.asarray(kin.fingertips(side), float)
            return max(0.0, float(tips[:, 1].max() - p_wrist[1]))
        except (AttributeError, NotImplementedError, KeyError):
            return 0.12

    @staticmethod
    def _edge_y(ctx: SkillContext) -> float:
        poly = (ctx.scene.constants.get("table") or {}).get("polygon")
        return float(min(p[1] for p in poly)) if poly else 0.0

    def _hand(self, ctx: SkillContext, t: float) -> None:
        if self.q_pre is None:
            return
        if t < self.t_mga:
            q = blend(self.q_start, self.q_mga, M.minjerk((t - self.t0) / max(self.t_mga - self.t0, 1e-3)))
        else:
            q = blend(self.q_mga, self.q_pre, M.minjerk((t - self.t_mga) / max(self.t_pre - self.t_mga, 1e-3)))
        write(ctx, q)

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            ctx.mark(skill=self.name, side=s, event="handed_over", peak_cmd_mps=round(getattr(self, "peak_cmd", 0.0), 3))
            return Status.DONE                   # the next skill took the arm over (overlapped hand-over)
        # a moving goal shifts the rest of the path (blended, no stop)
        if t < self.t_app:
            Gn = self._goal(ctx)
            dp = np.asarray(Gn.p, float) + (self._proj_dp if self._proj_dp is not None else 0.0) - self.G.p
            if self.target_obj is not None:
                # follow where the object stands (its base, horizontally), not a wobble of its axis
                o = ctx.scene.obj(self.target_obj)
                dp = np.r_[np.asarray(o.pos[:2], float) - self.obj_xy, 0.0]
                if self._tilt_off(ctx) > 10.0:
                    dp[:] = 0.0
            if float(np.linalg.norm(dp)) > 0.003:
                drv.track.shift_goal(dp, t, max(0.25, self.t_end - t))
                self.G = Pose(self.G.p + dp, self.G.R)
                if self.target_obj is not None:
                    self.obj_xy = self.obj_xy + dp[:2]
        if self.target_obj is not None and self._tilt_off(ctx) > self.tilt_fail_deg:
            ctx.mark(skill=self.name, side=s, event="object_toppled", obj=self.target_obj,
                     tilt=round(ctx.scene.obj(self.target_obj).tilt_deg, 1), held_by_other=self.held_by_other)
            return Status.FAILED                 # the plan decides (no reach to a fallen object)
        v_cmd = drv.track.speed(t)
        self.peak_cmd = max(getattr(self, "peak_cmd", 0.0), v_cmd)
        F = hand_forces(ctx, s)
        touching = sum(F.values()) > 0.3
        # the measured wrist error (mostly the arm's sag at full reach: 15-30 mm) is integrated whenever the hand
        # touches nothing and is not in the fast part of the movement, so the hand arrives where it was sent
        drv.homing = (v_cmd < self.homing_below_mps) and not touching
        if self.target_keepout and self.target_obj is not None:
            self._target_ko_set(ctx, drv, t)
        drv.update(ctx)
        self._hand(ctx, t)
        pm, Rm = link_pose(ctx, hand_link(s))
        dist = float(np.linalg.norm(pm - self.G.p))
        u = min(1.0, max(0.0, (dist - 0.02) / 0.08))
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arrive + u * (1.0 - self.stiff_arrive))
        if self.grip is not None:
            for f in FINGERS:
                ctx.cmd.effort(f"{s}_{f}", self.grip)
        if t >= self.t_end - 0.25 and dist <= self.arrive_m and angle_deg(Rm, self.G.R) <= self.arrive_deg:
            ctx.mark(skill=self.name, side=s, event="arrived", err_mm=round(dist * 1e3, 1),
                     peak_cmd_mps=round(self.peak_cmd, 3))
            return Status.DONE
        Fo = hand_forces(ctx, s, self.target_obj) if self.target_obj else {k: v for k, v in F.items()}
        palm = Fo.get(hand_link(s), 0.0) if self.target_obj else 0.0
        if palm > 3.0 and t > self.t0 + 0.5 * self.T_run:
            ctx.mark(skill=self.name, side=s, event="blocked", palm_N=round(palm, 2), err_mm=round(dist * 1e3, 1),
                     peak_cmd_mps=round(self.peak_cmd, 3))
            return Status.DONE
        # tip guard (opt-in): in the final approach, a thumb / finger pushing the target before the palm arrives
        # hands over to the grasp at once instead of driving on (a free bottle toppled under Thumb3 8.7 N / Index4 2.7 N
        # during the last 5 cm of the approach in 4 of 6 harness seeds; a perturbed start)
        if self.tip_guard_N and self.target_obj and not self.held_by_other and t >= self.t_app:
            tips = sum(v for k, v in Fo.items() if k != hand_link(s))
            if tips > self.tip_guard_N:
                ctx.mark(skill=self.name, side=s, event="tip_guard", tips_N=round(tips, 2), palm_N=round(palm, 2),
                         err_mm=round(dist * 1e3, 1), tilt=round(self._tilt_off(ctx), 1))
                return Status.DONE
        if t > self.t_end + 0.3 and drv.ik is not None and drv.ik.pos_err_m > 0.03:
            ctx.mark(skill=self.name, side=s, event="ik_infeasible", **self._ik_diag(drv))
            self._last_fail = "ik"
            return Status.FAILED
        if t > self.t_end + 1.5:
            ctx.mark(skill=self.name, side=s, event="not_arrived", err_mm=round(dist * 1e3, 1), **self._ik_diag(drv))
            self._last_fail = "not_arrived"
            return Status.FAILED
        return Status.RUNNING


def _reach_stop(self, ctx: SkillContext) -> None:
    if getattr(self, "jump_guard", False):
        drv = ctx.blackboard.get(f"arm_{self.side}")
        if drv is not None:
            drv.jump_guard = False
    if getattr(self, "target_keepout", None):
        drv = ctx.blackboard.get(f"arm_{self.side}")
        if drv is not None and drv.keep_out:
            drv.keep_out = _strip_target_ko(drv.keep_out)
    drv = ctx.blackboard.get(f"arm_{self.side}")
    if drv is not None and "reach" in (getattr(drv, "_track_restore", None) or {}):
        drv.restore_track("reach")


Reach.stop = _reach_stop


class _SlowTrack:
    """A wrist track played k times slower from t_start on (Home v_max / a_max); every other attribute is the
    wrapped track's."""

    def __init__(self, tr, t_start: float, k: float):
        self._tr, self._ts, self._k = tr, float(t_start), float(k)

    def at(self, t):
        return self._tr.at(self._ts + (t - self._ts) / self._k if t > self._ts else t)

    def _w(self, t):
        return self._ts + (t - self._ts) / self._k if t > self._ts else t

    def vel(self, t):
        return self._tr.vel(self._w(t)) / (self._k if t > self._ts else 1.0)

    def speed(self, t, dt: float = 1 / 60):
        return float(self._tr.speed(self._w(t), dt)) / (self._k if t > self._ts else 1.0)

    def __getattr__(self, name):
        if name == "_tr":
            raise AttributeError(name)
        return getattr(self._tr, name)


class Home(Skill):
    name = "home"

    def __init__(self, side: str, T: float | None = None, timeout_s: float = 6.0, *, trunk: bool = False,
                 clear_z: float = 0.06, settle_T: float = 0.4, grip: float = 0.1, lift: float = 0.06,
                 upper_margin: float | None = 0.01, min_T: float = 1.8, side_frac: float = 0.7,
                 lift_out: str | bool = "auto", lift_out_margin: float = 0.03, via_check: bool = True,
                 via_err_m: float = 0.03, fresh_start: bool = False, nom_blend: bool = False,
                 gate=None, gate_timeout_s: float = 3.0, gate_free_N: float | None = 0.5, gate_hold_s: float = 0.1,
                 withdraw=None, withdraw_m: float = 0.08, clear=None, clear_margin: float = 0.03,
                 withdraw_max: float = 0.20, v_max: float | None = None, a_max: float | None = None,
                 trunk_ramp: bool = False, ko_exclude=(), withdraw_blend: float = 0.6):
        self.side, self.T, self.timeout_s, self.lift = side, T, timeout_s, lift
        # opt-in (every default = the earlier path, bit-identical): the exit after a release.
        # gate: the Home does NOT take the arm at its step's start (an overlap start, Step(after=..., overlap_s=...),
        #   began 0.25 s before toys_in_lidded_bin's place ended: thumb on the box 11.4 kN, wrist 3.7 m/s). The
        #   previous skill keeps the arm until the gate holds for gate_hold_s:
        #     True / "release": the side's arm + hand command is still (previous skill done or holding) and the hand's
        #                       contact force on non-body entities is < gate_free_N;
        #     "<step name>":    that step is done / failed / skipped, and the hand is contact-free as above;
        #     callable(ctx):    the predicate alone.
        #   After gate_timeout_s the Home goes anyway (event gate, timed_out=True). Standing homes too.
        # withdraw: the first leg, before the usual path, the wrist attitude kept:
        #     "up" / "forearm" (back along the forearm axis, elbow-ward: out of a cabinet the way the hand went in),
        #     a 3-vector (world displacement), an (n, 3) list of world wrist waypoints (an entry path, reversed by the
        #     caller), or a callable(ctx) returning one of these. A direction ("up", "forearm", 3-vector) is
        #     withdraw_m long (a 3-vector: its own length) and, with clear=(object names), extended in 1 cm steps until
        #     the wrist and the fingertips are clear_margin outside those objects' bounding boxes (at most
        #     withdraw_max). Each leg blends into the next at withdraw_blend (0.6) of its time: at 0.85 the wrist
        #     slowed to 0.06 m/s between the legs (toys e8), a stop-go. Replaces lift_out.
        # v_max / a_max: the whole wrist path (withdraw + home) is slowed by one factor so that its commanded peak
        #   speed / acceleration stay at or under these (m/s, m/s2).
        self.gate, self.gate_timeout_s, self.gate_hold_s = gate, float(gate_timeout_s), float(gate_hold_s)
        self.gate_free_N = gate_free_N
        self.withdraw, self.withdraw_m, self.withdraw_max = withdraw, float(withdraw_m), float(withdraw_max)
        self.clear = (clear,) if isinstance(clear, str) else tuple(clear or ())
        self.clear_margin, self.v_max, self.a_max = float(clear_margin), v_max, a_max
        # trunk_ramp (with trunk=True): the trunk returns along a minimum-jerk ramp in step with the arm and the arm's
        #   IK runs on that trunk, instead of the trunk being a per-tick IK variable (as StandingHomeMixin's
        #   trunk_ramp; a seated Home from a leaning trunk re-solved arm + trunk in its first ticks).
        # ko_exclude: object names left out of the Home's keep-outs (a hand that starts INSIDE a mounted box is
        #   otherwise pushed out sideways by the box's keep-out).
        self.trunk_ramp, self.ko_exclude = bool(trunk_ramp), tuple(ko_exclude or ())
        self.withdraw_blend = float(withdraw_blend)
        self._tr_names = []
        self._gated = False
        if gate is not None:
            self.timeout_s = float(timeout_s) + self.gate_timeout_s
        # opt-in: start the path from the FK of the arm's commanded joints with the body as measured, not
        # from the driver's last wrist goal. After the arm was left idle while the trunk moved (drink_water: R_release,
        # then trunk_home 1.5 s, then R_home) that goal was 13 cm stale, and Home's first ticks drove the hand to it:
        # 0.91 m/s within 0.1 s. Default off (bit-identical).
        # opt-in: fresh_start="full" also drops the driver's last JOINT targets, rates and IK solution, so the
        # first tick's bounded-acceleration follower starts from the commanded joints. After a skill that wrote the
        # arm itself (reference/_lib/pickplace.py: joint-space knots, no pinch.sync_driver) they were the
        # posture of the driver's last use: toys R_home's first tick sent the arm back toward the lid-opening posture
        # (hand 13 cm sideways in 0.1 s, 2.4 m/s, RightArm-Chest 705 N). A gate implies "full".
        self.fresh_full = fresh_start == "full" or gate is not None
        self.fresh_start = bool(fresh_start) or gate is not None
        # opt-in: the per-tick IK's pull toward the rest posture (q_nom, from t_nom on) ramps in from the
        # commanded posture along a min-jerk blend to the path's end instead of switching on in one tick. drink_water's
        # R_home: the step switch at t_nom drove the IK against the chest keep-out (residual 14 -> 60 mm in 0.5 s), then
        # it snapped free (hand 1.79 m/s at 100.6 s). Default off (bit-identical).
        self.nom_blend = bool(nom_blend)
        self._q_nom0 = None
        # a hand that starts inside a FREE open container (kin.open_container_geoms; a tote, a bin, a box,
        # a pot on the table) first rises straight up until its drooping fingertips clear the rim by lift_out_margin;
        # the move back starts only near the end of that lift. "auto" (default) = only in that case; False = never.
        # Home's old path from inside a 12 cm tote hooked it with the index (48 N) and threw it off the table.
        self.lift_out, self.lift_out_margin = lift_out, float(lift_out_margin)
        # the measured cause: the via "up and behind the table edge" sits at max(start + lift, ...); from a
        # hand already high (wrist z 1.18 after a failed can attempt) it was 1.24 m high and 18 cm behind the edge,
        # 181 mm out of the arm's reach: the hand lagged 15 cm forward, came down in front of the edge and the
        # drooping fingers hooked the tote's rim (48 N). via_check (default; acts only when the via's plan-time IK
        # misses by more than via_err_m): lower the via in 2 cm steps to the highest reachable height that still keeps
        # the drooping fingertips over the table and over the objects near the path.
        self.via_check, self.via_err_m = bool(via_check), float(via_err_m)
        self.min_T, self.side_frac = min_T, side_frac
        # the upper arm kept upper_margin m off Spine2 / Chest / Neck on the way home (before: Home from the re-screw
        # posture drove the right upper arm 27.7 mm into the chest at 102 s; margin 0 lets the IK touch it
        # and the moving arm then sinks in)
        self.upper_margin = upper_margin
        self.trunk, self.clear_z, self.settle_T, self.grip = trunk, clear_z, settle_T, grip
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        if self.gate is None:
            return self._start_move(ctx)
        # gated; the arm stays with its owner, the movement is planned when the gate opens (step)
        self._gated, self._gate_t0, self._gate_since, self._gate_q = True, ctx.t, None, None
        self.t_expected_end = None

    def _gate_tick(self, ctx: SkillContext) -> bool:
        """True once the gate has held for gate_hold_s, or gate_timeout_s is over (event 'gate')."""
        s, t, g = self.side, ctx.t, self.gate
        f = None
        try:
            if callable(g):
                ok = bool(g(ctx))
            else:
                if isinstance(g, str) and g not in ("release", "auto"):
                    ok = ctx.blackboard.get("steps", {}).get(g) in ("done", "failed", "skipped")
                else:
                    q = commanded(ctx, [n for n in group_members(ctx.info, f"{s}_arm") if n in ctx.cmd.index]
                                  + list(hand_actuators(ctx, s)))
                    q0, self._gate_q = self._gate_q, q
                    ok = q0 is not None and max(abs(q[n] - q0[n]) for n in q) <= 0.02 * float(ctx.dt)   # rad/s
                if self.gate_free_N is not None:
                    f = float(sum(hand_forces(ctx, s).values()))
                    ok = ok and f < float(self.gate_free_N)
        except Exception as e:                           # a broken gate must not hold the hand for ever
            ctx.mark(skill=self.name, side=s, event="gate_error", note=repr(e))
            ok = True
        self._gate_since = (self._gate_since if self._gate_since is not None else t) if ok else None
        held = self._gate_since is not None and t - self._gate_since >= self.gate_hold_s - 1e-9
        late = t - self._gate_t0 >= self.gate_timeout_s
        if held or late:
            ctx.mark(skill=self.name, side=s, event="gate", waited_s=round(t - self._gate_t0, 3), timed_out=not held,
                     hand_N=None if f is None else round(f, 2))
            return True
        return False

    def _withdraw_pts(self, ctx: SkillContext, side: str, p0) -> list:
        """The world wrist waypoints of the withdraw leg(s) (see __init__). Private model + scene model only."""
        w = self.withdraw(ctx) if callable(self.withdraw) else self.withdraw
        if w is None or w is False:
            return []
        p0 = np.asarray(p0, float)
        if isinstance(w, str):
            if w == "up":
                u, d0 = np.array([0.0, 0.0, 1.0]), self.withdraw_m
            elif w == "forearm":
                kin = ctx.kin
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                u = np.asarray(kin.body_pose(f"{SIDE_LINK[side]}ForeArm").p, float) - np.asarray(kin.wrist(side).p, float)
                kin.sync(ctx.obs["mj_qpos"])
                u, d0 = u / max(float(np.linalg.norm(u)), 1e-9), self.withdraw_m
            else:
                raise ValueError(f"Home withdraw: {w!r} ('up', 'forearm', a 3-vector, waypoints or a callable)")
        else:
            a = np.asarray(w, float)
            if a.ndim == 2 and a.shape[1] == 3:
                return [r.copy() for r in a]
            if a.shape != (3,) or float(np.linalg.norm(a)) < 1e-6:
                raise ValueError(f"Home withdraw: {w!r} ('up', 'forearm', a 3-vector, waypoints or a callable)")
            d0 = float(np.linalg.norm(a))
            u = a / d0
        return [p0 + self._clear_dist(ctx, side, p0, u, d0) * u]

    def _clear_dist(self, ctx: SkillContext, side: str, p0, u, d0: float) -> float:
        """The shortest distance >= d0 (1 cm steps, <= max(d0, withdraw_max)) along u that puts the wrist and
        the fingertips clear_margin outside the world bounding box of every `clear` object's collision geoms."""
        if not self.clear:
            return d0
        try:
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            pts = np.vstack([np.asarray(p0, float)[None], np.asarray(kin.fingertips(side), float)])
            kin.sync(ctx.obs["mj_qpos"])
            m, d = kin.m, kin.d
            boxes = []
            for n in self.clear:
                cs = []
                for g in kin.open_container_geoms(n, ctx.scene, force=True):
                    Rg = d.geom_xmat[g].reshape(3, 3)
                    c, h = d.geom_xpos[g] + Rg @ m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                    for sg in ((-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)):
                        cs.append(c + Rg @ (h * np.asarray(sg, float)))
                if cs:
                    cs = np.asarray(cs)
                    boxes.append((cs.min(0) - self.clear_margin, cs.max(0) + self.clear_margin))
            d_max = max(d0, self.withdraw_max)
            for dd in np.arange(d0, d_max + 1e-9, 0.01):
                q = pts + dd * np.asarray(u, float)
                if not any(np.any(np.all((q >= lo) & (q <= hi), axis=1)) for lo, hi in boxes):
                    return float(dd)
            return float(d_max)
        except (AttributeError, NotImplementedError, KeyError, TypeError, ValueError):
            return d0

    def _cap_speed(self, ctx: SkillContext, drv, tr, t_start: float) -> None:
        """Slow the planned wrist path by one factor so that its peak speed <= v_max and peak acceleration
        <= a_max (sampled at 240 Hz); event 'speed_cap'."""
        h = 1.0 / 240.0
        ts = np.arange(t_start, self.t_end + 2 * h, h)
        P = np.array([tr.at(float(x))[0] for x in ts])
        V = np.diff(P, axis=0) / h
        vp = float(np.linalg.norm(V, axis=1).max()) if len(V) else 0.0
        ap = float(np.linalg.norm(np.diff(V, axis=0) / h, axis=1).max()) if len(V) > 1 else 0.0
        k = max(1.0, vp / float(self.v_max) if self.v_max else 1.0, math.sqrt(ap / float(self.a_max)) if self.a_max else 1.0)
        ctx.mark(skill=self.name, side=self.side, event="speed_cap", v_peak=round(vp, 3), a_peak=round(ap, 2),
                 slow=round(k, 3))
        if k <= 1.0 + 1e-6:
            return
        drv.track = _SlowTrack(tr, t_start, k)
        self.t0, self.t_nom, self.t_end = (t_start + k * (x - t_start) for x in (self.t0, self.t_nom, self.t_end))
        self.t_expected_end = self.t_end + self.settle_T

    def _start_move(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        if self.fresh_start:
            drv.wrist_cmd = None                  # commanded_wrist: FK of the commanded joints (measured body)
        if self.fresh_full:
            drv.targets, drv.vel, drv.ik, drv.t_last = {}, {}, None, None
            drv._qs_prev, drv._vs, drv._acc = {}, {}, {}
        tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk = self.trunk
        names = list(ctx.info["actuator_names"])
        init = np.asarray(ctx.info["init_targets"], float)
        self.rest_names = [n for n in group_members(ctx.info, f"{s}_arm") + (group_members(ctx.info, "trunk") if self.trunk
                                                                               else []) if n in ctx.cmd.index]
        self.q_rest = {n: float(init[names.index(n)]) for n in self.rest_names}
        drv.q_nom = None                          # the rest posture pulls only once the hand is clear (step)
        ko = keep_outs(ctx, s, exclude=self.ko_exclude) if self.ko_exclude else keep_outs(ctx, s)
        if self.upper_margin is not None and ko:
            import dataclasses
            ko = [dataclasses.replace(k, margin=float(self.upper_margin))
                  if getattr(k, "name", "") == "body_upper" and dataclasses.is_dataclass(k) else k for k in ko]
        drv.keep_out = ko
        # the rest wrist pose: FK of the initial targets with the body as measured
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        tgt = ctx.cmd.targets.copy()
        for n, v in self.q_rest.items():
            tgt[ctx.cmd.index[n]] = v
        kin.set_commanded(tgt)
        w = kin.wrist(s)
        p_rest, R_rest = np.asarray(w.p, float), np.asarray(w.R, float)
        p0, R0 = tr.p_end.copy(), tr.R_end.copy()
        dist = float(np.linalg.norm(p_rest - p0))
        T = float(self.T) if self.T else max(M.reach_duration(dist), self.min_T)
        t0 = ctx.t
        tz = ctx.scene.table_z
        edge_y = Reach._edge_y(ctx)
        wd = self._withdraw_pts(ctx, s, p0) if self.withdraw is not None else []
        for q in wd:                                          # withdraw first, blended into what follows
            T_w = max(0.5, M.reach_duration(float(np.linalg.norm(q - p0))) - 0.2)
            tr.add(t0, T_w, p=q, label="home_withdraw")
            t0, p0 = t0 + self.withdraw_blend * T_w, np.asarray(q, float).copy()
        if wd:
            ctx.mark(skill=self.name, side=s, event="withdraw", pts=[np.round(q, 3).tolist() for q in wd],
                     t_move=round(t0 - ctx.t, 2))
        dz_out, cname = self._lift_out_dz(ctx, s, p0) if (self.lift_out and not wd) else (0.0, None)
        if dz_out > 0.0:
            T_l = max(0.6, M.reach_duration(dz_out))
            tr.add(t0, T_l, p=p0 + np.array([0.0, 0.0, dz_out]), label="home_lift_out")
            ctx.mark(skill=self.name, side=s, event="lift_out", container=cname, dz_mm=round(1e3 * dz_out, 1),
                     T=round(T_l, 2))
            if drv.keep_out:                                  # the container's own walls, not its solid capsule
                import dataclasses
                gids = ctx.kin.open_container_geoms(cname, ctx.scene)
                drv.keep_out = [dataclasses.replace(k, kind="geom", params=gids)
                                if getattr(k, "name", "") == cname and getattr(k, "kind", "") == "capsule" else k
                                for k in drv.keep_out]
            t0 = t0 + 0.85 * T_l                              # min-jerk: 97 % of the lift done when the move back starts
            p0 = p0 + np.array([0.0, 0.0, dz_out])
        if p0[1] > edge_y - 0.06 and p_rest[2] < tz:
            # up first (a hand that worked low over the table has its forearm a few mm above it: moving back at that
            # height put the forearm on the table with up to 140 N), then back behind the table edge at a height that
            # clears it, then down to rest (fingers clear the edge). Round 3: the clearance counts the fingertips below
            # the wrist (the relaxing fingers hang 10-15 cm under it: from the re-screw posture they caught the table
            # edge on the way back, ring MCP 5 deg past its limit, then snapped free at 2.3 m/s and the forearm hit
            # Spine1 21 mm), and the hand moves out toward its rest side before it goes down
            z_clear = max(p0[2] + self.lift, tz + self.clear_z + 0.04, tz + self._tips_below(ctx, s, p0) + 0.04)
            tr.add(t0, 0.3 * T, p=np.array([p0[0], p0[1], z_clear]), label="home_up")
            # the fingertips (relaxing, they point forward of the wrist by >= 12 cm) are behind the table edge before the
            # hand goes down: from a via only 8 cm behind the edge the descent swept the drooping fingers over the edge
            # (Index4 on the table, 2.3-2.7 m/s)
            lead = max(0.12, Reach._tips_lead(ctx, s, p0))
            via = np.array([p0[0] + self.side_frac * (p_rest[0] - p0[0]), min(edge_y - 0.08, edge_y - 0.03 - lead), z_clear])
            R_via = ex(0.5 * rv(R_rest @ R0.T)) @ R0
            if self.via_check:
                z_new = self._via_z(ctx, s, p0, via, R_via, tz)
                if z_new is not None:
                    via[2] = z_new
                    tr.segments[-1].dp[2] += z_new - z_clear     # the up leg ends at the new height (never below p0)
                    tr._p_end[2] += z_new - z_clear
                    if tr._p_end[2] < p0[2]:
                        tr.segments[-1].dp[2] += p0[2] - tr._p_end[2]
                        tr._p_end[2] = p0[2]
                    z_clear = z_new
            tr.add(t0 + 0.15 * T, 0.45 * T, p=via, R=R_via, label="home_back")
            self.t_end = tr.add(t0 + 0.45 * T, 0.55 * T, p=p_rest, R=R_rest, label="home_down")
            self.t_nom = t0 + 0.45 * T
            ctx.mark(skill=self.name, side=s, event="path", p0=np.round(p0, 3).tolist(), z_clear=round(float(z_clear), 3),
                     via=np.round(via, 3).tolist(), p_rest=np.round(p_rest, 3).tolist(), edge_y=round(edge_y, 3),
                     lead=round(float(lead), 3), T=round(T, 2))
        else:
            self.t_end = tr.add(t0, T, p=p_rest, R=R_rest, label="home")
            self.t_nom = t0
        self.t_expected_end = self.t_end + self.settle_T
        self.t0 = t0
        if self.v_max is not None or self.a_max is not None:
            self._cap_speed(ctx, drv, tr, ctx.t)
        self._tr_names = []
        if self.trunk_ramp and self.trunk:                    # the trunk on a ramp, the arm's IK on that trunk
            drv.trunk = False
            self._tr_names = [n for n in group_members(ctx.info, "trunk") if n in ctx.cmd.index]
            self._tr_q0 = commanded(ctx, self._tr_names)
            self._tr_t0 = ctx.t
        self.hand_names = hand_actuators(ctx, s)
        self.q_h0 = commanded(ctx, self.hand_names)
        hm = ctx.hands.get(s) if ctx.hands else None
        try:
            rel = hm.relaxed() if hm is not None else None
        except NotImplementedError:
            rel = None
        self.q_h1 = {n: float(rel[n]) if rel and n in rel else float(init[names.index(n)]) for n in self.hand_names}
        self.q_settle0 = None
        self._q_nom0 = None

    def _via_z(self, ctx: SkillContext, side: str, p0, via, R_via, tz: float):
        """None when the via's plan-time IK (arm, trunk if claimed, Home's keep-outs, from the measured posture) is within
        via_err_m; else the highest via height (2 cm steps down to the floor) that is, or the best one. Floor: the
        drooping fingertips (Home._tips_below) 4 cm over the table and 2 cm over the tops of objects within 15 cm of the
        path's ground track. Private model + scene model only. Event 'via_lowered'."""
        try:
            kin = ctx.kin
            drv = ArmDriver.of(ctx, side)
            ko = drv.keep_out

            def err(z):
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                sol = kin.reachable(side, Pose(np.array([via[0], via[1], z]), R_via), trunk=self.trunk, keep_out=ko)
                return float(sol.pos_err_m) + 2.0 * float(getattr(sol, "keepout_violation_m", 0.0))

            e0 = err(float(via[2]))
            if e0 <= self.via_err_m:
                kin.sync(ctx.obs["mj_qpos"])
                return None
            droop = self._tips_below(ctx, side, p0)
            floor = max(tz + self.clear_z + 0.04, tz + droop + 0.04)
            a, b = np.asarray(p0[:2], float), np.asarray(via[:2], float)
            for n in ctx.scene.names:
                o = ctx.scene.obj(n)
                c = np.asarray(o.base, float)[:2]
                u = float(np.clip((c - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0))
                if float(np.linalg.norm(c - (a + u * (b - a)))) < 0.15 + float(o.radius):
                    floor = max(floor, float(max(o.base[2], o.top[2])) + droop + 0.02)
            zs = list(np.arange(float(via[2]) - 0.02, floor, -0.02)) + [floor]
            best = (e0, float(via[2]))
            for z in zs:
                if z >= float(via[2]):
                    continue
                e = err(float(z))
                if e < best[0]:
                    best = (e, float(z))
                if e <= self.via_err_m:
                    break
            kin.sync(ctx.obs["mj_qpos"])
            ctx.mark(skill=self.name, side=side, event="via_lowered", z_from=round(float(via[2]), 3),
                     z_to=round(best[1], 3), err_mm_from=round(1e3 * e0, 1), err_mm_to=round(1e3 * best[0], 1),
                     floor=round(floor, 3))
            return best[1] if best[1] < float(via[2]) else None
        except (AttributeError, NotImplementedError, KeyError, TypeError, ValueError):
            return None

    def _lift_out_dz(self, ctx: SkillContext, side: str, p_wrist) -> tuple:
        """(dz m, container name): the straight-up lift that takes the drooping fingertips (Home._tips_below under the
        wrist) lift_out_margin over the rim of a FREE hollow object whose footprint (+ 2 cm) holds the wrist or a
        fingertip and whose rim is above the lowest of them; (0, None) otherwise. Private model + scene model only."""
        try:
            kin = ctx.kin
            if kin is None or not hasattr(kin, "open_container_geoms") or not hasattr(kin, "_mounted_geoms"):
                return 0.0, None
            names = [n for n in ctx.scene.names if kin.open_container_geoms(n, ctx.scene)
                     and not kin._mounted_geoms(n, ctx.scene)]
            if not names:
                return 0.0, None
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            pts = np.vstack([np.asarray(p_wrist, float)[None], np.asarray(kin.fingertips(side), float)])
            low = float(p_wrist[2]) - self._tips_below(ctx, side, p_wrist)
            kin.sync(ctx.obs["mj_qpos"])
            best = (0.0, None)
            m, d = kin.m, kin.d
            for n in names:
                cs = []
                for g in kin.open_container_geoms(n, ctx.scene):
                    Rg = d.geom_xmat[g].reshape(3, 3)
                    c, h = d.geom_xpos[g] + Rg @ m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                    for sg in ((-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1)):
                        cs.append(c + Rg @ (h * np.asarray(sg, float)))
                cs = np.asarray(cs)
                lo, hi = cs.min(0) - 0.02, cs.max(0) + 0.02
                inside = np.any(np.all((pts[:, :2] >= lo[:2]) & (pts[:, :2] <= hi[:2]), axis=1))
                rim = float(cs[:, 2].max())
                if inside and min(low, float(pts[:, 2].min())) < rim + self.lift_out_margin:
                    dz = (rim + self.lift_out_margin - min(low, float(pts[:, 2].min()))) / 0.97
                    if dz > best[0]:
                        best = (dz, n)
            return best
        except (AttributeError, NotImplementedError, KeyError, TypeError, ValueError):
            return 0.0, None

    @staticmethod
    def _tips_below(ctx: SkillContext, side: str, p_wrist) -> float:
        """How far (m) the lowest fingertip hangs below the wrist at the commanded pose, at least 0.10 (the hand relaxes
        on the way home and its fingers droop)."""
        try:
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            tips = np.asarray(kin.fingertips(side), float)
            return max(0.10, float(p_wrist[2] - tips[:, 2].min()))
        except (AttributeError, NotImplementedError, KeyError, TypeError):
            return 0.12

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        if self._gated:                           # the previous skill still has the arm
            if not self._gate_tick(ctx):
                return Status.RUNNING
            self._gated = False
            self._start_move(ctx)
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        u_h = M.minjerk((t - self.t0) / max(self.t_end - self.t0, 1e-3))
        write(ctx, blend(self.q_h0, self.q_h1, u_h))
        for f in FINGERS:
            ctx.cmd.effort(f"{s}_{f}", self.grip)
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        if t < self.t_end:
            drv.homing = False
            if self._tr_names:
                u_t = M.minjerk((t - self._tr_t0) / max(self.t_end - self._tr_t0, 1e-3))
                write(ctx, {n: self._tr_q0[n] + u_t * (self.q_rest[n] - self._tr_q0[n]) for n in self._tr_names})
            if self.nom_blend and t >= self.t_nom:
                if self._q_nom0 is None:
                    self._q_nom0 = commanded(ctx, self.rest_names)
                drv.q_nom = blend(self._q_nom0, self.q_rest,
                                  M.minjerk((t - self.t_nom) / max(self.t_end - self.t_nom, 1e-3)))
            else:
                drv.q_nom = dict(self.q_rest) if t >= self.t_nom else None
            drv.update(ctx)
            return Status.RUNNING
        # joint-space settle onto the rest targets (the IK solution ends near them; this removes the remainder)
        if self.q_settle0 is None:
            self.q_settle0 = commanded(ctx, self.rest_names)
            self.t_settle = t
        u = M.minjerk((t - self.t_settle) / self.settle_T)
        write(ctx, blend(self.q_settle0, self.q_rest, u))
        if u >= 1.0:
            drv.mode = None                      # the next arm skill re-reads the commanded wrist
            drv.wrist_cmd = None
            drv.track = None
            return Status.DONE
        return Status.RUNNING


class TrunkTo(Skill):
    """Round 4: bring chosen trunk joints back to the values they had at t = 0 (info["init_targets"]) along a min-jerk
    ramp of T s, then DONE; the arms are not touched (an arm holding an object in ArmDriver object mode keeps the
    object where it is: its per-tick IK compensates). Used after the left reach to a farther bottle had rotated the chest
    5 deg further toward the left (Chest_rot -6.2 vs -2.7 deg, Spine2_rot -2.8 vs -1.9) and it stayed rotated,
    so the right upper arm had to cross the chest to reach the presented cap (IK 44-51 mm short on the chest guard).
    joints: substrings matched against the trunk actuator names (default the rotations and side bends)."""
    name = "trunk_to"

    def __init__(self, joints=("_rot", "_lat"), T: float = 1.2, stiff: float | None = None, timeout_s: float = 4.0,
                 max_dev_deg: float | None = None, to_dev_deg: float | None = None):
        self.joints, self.T, self.stiff, self.timeout_s = tuple(joints), float(T), stiff, timeout_s
        # max_dev_deg: act only when the summed deviation of the selected joints from their start values exceeds this
        # (otherwise DONE at once without writing anything); to_dev_deg: bring the summed deviation back to this much
        # (same sign, the joints scaled together) instead of to zero
        self.max_dev_deg, self.to_dev_deg = max_dev_deg, to_dev_deg
        self.claims = ("trunk",)
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        from .kin import TRUNK
        names = list(ctx.info["actuator_names"])
        init = np.asarray(ctx.info["init_targets"], float)
        self.names = [n for n in TRUNK if n in ctx.cmd.index and any(j in n for j in self.joints)]
        self.q0 = commanded(ctx, self.names)
        qi = {n: float(init[names.index(n)]) for n in self.names}
        dev = math.degrees(sum(self.q0[n] - qi[n] for n in self.names))
        self.idle = self.max_dev_deg is not None and abs(dev) <= float(self.max_dev_deg)
        k = 0.0
        if self.to_dev_deg is not None and abs(dev) > 1e-6:
            k = max(0.0, min(1.0, float(self.to_dev_deg) / abs(dev)))
        self.q1 = {n: qi[n] + k * (self.q0[n] - qi[n]) for n in self.names}
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + (0.0 if self.idle else self.T)
        ctx.mark(skill=self.name, event="idle" if self.idle else "start", dev_deg=round(dev, 2),
                 delta_deg={n: round(math.degrees(self.q1[n] - self.q0[n]), 2) for n in self.names})

    def step(self, ctx: SkillContext) -> Status:
        if self.idle:
            return Status.DONE
        u = M.minjerk((ctx.t - self.t0) / max(self.T, 1e-3))
        write(ctx, blend(self.q0, self.q1, u))
        if self.stiff is not None:
            ctx.cmd.stiff("trunk", self.stiff)
        return Status.DONE if u >= 1.0 else Status.RUNNING


class ArmTo(Skill):
    """Move one arm, holding an object, in JOINT space to an IK solution (solved once at the start
    with restarts and range centring) that puts the held object at goal(ctx), then DONE. Idle (DONE at once, nothing
    written) when a warm-started local solve from the commanded posture already reaches the goal within skip_below_mm:
    the following object-frame carry can then get there itself. Why: after the unscrew the right wrist can end at its
    flexion limit (a perturbed start: wrist_flex -61 vs -8 deg on the official start) and the lid place's per-tick warm
    IK then cannot leave that branch (residual 125-250 mm, the lid released off its spot or on the floor); the
    precision family's per-tick restarts (ik_rescue) found 60-130 mm. The hand keeps its last command (the grip of the
    carry before), the trunk is not moved. goal(ctx) -> Pose of the OBJECT; its turn about its own axis is kept (the
    swing from the object's current axis to the goal's axis, as PinchCarry(free_yaw))."""
    name = "arm_to"

    def __init__(self, side: str, obj: str, goal: Callable[[SkillContext], object], *, T: float = 1.2,
                 skip_below_mm: float = 15.0, ik_kw: dict | None = None, timeout_s: float = 4.0):
        self.side, self.obj, self.goal, self.T = side, obj, goal, float(T)
        self.skip_below_mm, self.ik_kw, self.timeout_s = float(skip_below_mm), dict(ik_kw or {}), timeout_s
        self.claims = (f"{side}_arm",)
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        from . import _b2util as U
        s = self.side
        p_rel, R_rel = U.grasp_transform_cmd(ctx, s, self.obj)
        p_o, R_o = U.object_pose(ctx, self.obj)
        g = self.goal(ctx)
        R_g = np.asarray(g.R, float)
        z_c, z_g = R_o[:, 2], R_g[:, 2]
        w = np.cross(z_c, z_g)
        ang = math.atan2(float(np.linalg.norm(w)), float(z_c @ z_g))
        R_g = (U.rot_about(w, ang) @ R_o) if np.linalg.norm(w) > 1e-9 else R_o.copy()
        p_h, R_h = U.wrist_from_object(np.asarray(g.p, float), R_g, p_rel, R_rel)
        hand = set(hand_actuators(ctx, s))
        kin = ctx.kin
        kin.set_commanded(ctx.cmd.targets)
        loc = kin.reachable(s, Pose(p_h, R_h), iters=40, restarts=False, **self.ik_kw)
        self.idle, self.q0, self.q1 = True, {}, {}
        full = None
        if loc.pos_err_m * 1e3 > self.skip_below_mm:
            kw = {"w_center": 3e-3, **self.ik_kw}
            kin.set_commanded(ctx.cmd.targets)
            full = kin.reachable(s, Pose(p_h, R_h), iters=200, restarts=True, **kw)
            if full.pos_err_m < loc.pos_err_m:
                names = [k for k in (full.targets or {}) if k.startswith(s + "_") and k not in hand and k in ctx.cmd.index]
                self.q0 = commanded(ctx, names)
                self.q1 = {k: float(full.targets[k]) for k in names}
                self.idle = not names
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + (0.0 if self.idle else self.T)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="idle" if self.idle else "start",
                 local_mm=round(loc.pos_err_m * 1e3, 1), full_mm=(round(full.pos_err_m * 1e3, 1) if full is not None else None),
                 delta_deg={k: round(math.degrees(self.q1[k] - self.q0[k]), 1) for k in self.q1} if not self.idle else None)

    def step(self, ctx: SkillContext) -> Status:
        if self.idle:
            return Status.DONE
        u = M.minjerk((ctx.t - self.t0) / max(self.T, 1e-3))
        write(ctx, blend(self.q0, self.q1, u))
        return Status.DONE if u >= 1.0 else Status.RUNNING
