"""Pour helpers for reference plans: grasp a container -> carry -> tilt-pour about its outlet -> tilt back -> return (2026-11-21).

Everything reads only info / obs / ctx.kin (the plan rule): object poses from obs, geometry from info["constants"],
particles from obs (ctx.scene), the arm through the library's ArmDriver object mode (reach.py), no simulator state.

    from _lib import pour as PL
    hs = PL.bar_hook_shape(ctx, "R", radius=0.011)                 # a medium-wrap hand on a horizontal handle bar
    view = PL.bar_view(ctx, "can", handle_consts)                  # the bar as an object view for hs.wrist_for
    Step("R_grasp", PL.HookGrasp("R", "can", hs), ...)            # WrapGrasp that accepts a hook (>= 2 long fingers)
    Step("R_pour", PL.TiltPour("R", "can", pivot_local=outlet, tilt_axis=k, tilt_deg=45, done=pred), ...)

Contents
* frames: quat_R, obj_frame, rot_about, tilt_from_up
* bar_hook_shape: hoigenbench.grasping's medium wrap (Feix 3, "validated") fingers on a bar of radius r (pass
  thumb_open=THUMB_SPREAD and thumb_closed=THUMB_SIDE; the old THUMB_OPEN / THUMB_TOP press the thumb into the palm), with a thumb
  that closes over the index (a fist's thumb, inside the hand v3 power window) instead of grasping's thumb (IP 80 deg,
  MCP 42 deg: outside the power window, an unnatural thumb). The approach is along the palm normal.
* bar_view: a live object view of a handle bar (axis, base) for HandShape.wrist_for (grasping's cylinder convention).
* HookGrasp: skills.grasp.WrapGrasp, DONE also when >= `min_long` long fingers press the object (>= 0.5 N each) for
  0.2 s with >= 70 % of the closure done (palm optional, no thumb needed): the hook of a top handle has the thumb on
  the fingers, not on the bar (WrapGrasp's own rule needs a thumb contact).
* TiltPour: one blended object-frame motion: tilt about a point fixed in the container (the outlet) from the tilt the
  previous Carry left to `tilt_deg`, the pivot lowered `lower_m`; hold while `done(ctx)` is False (the tilt creeps up
  `creep_deg_s` while the measured outflow is below `flow_min` particles/s, at most to `tilt_max_deg`); then tilt back
  to upright about the same pivot, the pivot raised `raise_m`; DONE when the tilt-back ended and nothing has left the
  container for `quiet_s`. The tilt is split into overlapping sub-segments (PoseTrack sums them) so the pivot stays on
  its arc within ~2 mm (one straight segment would let a 0.2 m lever's pivot sag ~1.7 cm mid-tilt).
* Particle counts: in_container (interior profile), in_duct (a straight spout duct from the constants), poured.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.grasp import WrapGrasp
from hoigenbench.skills.reach import ArmDriver, grasp_links, keep_outs
from hoigenbench.skills.transport import Carry, wrist_for_object

LONG = ("index", "middle", "ring", "little")


# ---- frames ----------------------------------------------------------------------------------------------------------
def quat_R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def obj_frame(ctx: SkillContext, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(position, rotation) of an object's frame from obs."""
    i = ctx.info["object_names"].index(name)
    return np.asarray(ctx.obs["obj_pos"][i], float).copy(), quat_R(ctx.obs["obj_quat"][i])


def rot_about(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def level_yaw(R) -> np.ndarray:
    """R with its z axis brought to world up by the smallest rotation (the heading kept)."""
    R = np.asarray(R, float)
    a = R[:, 2]
    k = np.cross(a, [0.0, 0.0, 1.0])
    s, c = float(np.linalg.norm(k)), float(a[2])
    if s < 1e-9:
        return R.copy()
    return rot_about(k / s, math.atan2(s, c)) @ R


def tilt_from_up(R) -> float:
    """Angle (rad) of the frame's z axis from world up."""
    return math.acos(float(np.clip(np.asarray(R, float)[2, 2], -1.0, 1.0)))


# ---- particles -------------------------------------------------------------------------------------------------------
def particles(ctx: SkillContext):
    P = ctx.obs.get("particles")
    return None if P is None else np.asarray(P, float)


def in_duct_mask(ctx: SkillContext, obj: str, P=None, margin: float = 0.003) -> np.ndarray:
    """Particles inside a straight spout duct (constants spout {origin, axis, normal, bore_w, bore_h, length})."""
    P = particles(ctx) if P is None else P
    if P is None or len(P) == 0:
        return np.zeros(0, bool)
    sp = ctx.info["constants"]["objects"][obj].get("spout")
    if not sp:
        return np.zeros(len(P), bool)
    p, R = obj_frame(ctx, obj)
    loc = (P - p) @ R
    o, u, v = (np.asarray(sp[k], float) for k in ("origin", "axis", "normal"))
    w = np.cross(u, v)
    rel = loc - o
    s, h, l = rel @ u, rel @ v, rel @ w
    return ((s >= -margin) & (s <= float(sp["length"]) + margin) & (h >= -margin) & (h <= float(sp["bore_h"]) + margin)
            & (np.abs(l) <= 0.5 * float(sp["bore_w"]) + margin))


def in_container_mask(ctx: SkillContext, obj: str, P=None, margin: float = 0.003) -> np.ndarray:
    P = particles(ctx) if P is None else P
    if P is None or len(P) == 0:
        return np.zeros(0, bool)
    return ctx.scene.inside_mask(obj, points=P, margin=margin)


def held_water(ctx: SkillContext, obj: str) -> int:
    """Particles still in the source (its interior + its spout duct)."""
    P = particles(ctx)
    if P is None or len(P) == 0:
        return 0
    return int((in_container_mask(ctx, obj, P) | in_duct_mask(ctx, obj, P)).sum())


def landed_or_falling(ctx: SkillContext, src: str, dst: str, reach_m: float = 0.12) -> tuple[int, int]:
    """(particles in the target's interior, particles out of the source and over the target, above its rim, within
    reach_m of its axis horizontally: still falling toward it)."""
    P = particles(ctx)
    if P is None or len(P) == 0:
        return 0, 0
    inside = ctx.scene.inside_mask(dst, points=P)
    srcm = in_container_mask(ctx, src, P) | in_duct_mask(ctx, src, P)
    o = ctx.scene.obj(dst)
    loc = o.to_local(P)
    prof = ctx.scene._interior(dst)
    top = float(prof[-1, 0])
    fall = (~inside) & (~srcm) & (loc[:, 2] > top - 0.01) & (np.hypot(loc[:, 0], loc[:, 1]) <= reach_m)
    return int(inside.sum()), int(fall.sum())


# ---- a handle bar grasped from above ----------------------------------------------------------------------------------
# A fist's thumb resting over the index's middle phalanx (deg; CMC flex / abd / opp, MCP, IP). Plan-time search on the
# private model: with the medium-wrap fingers round a 22 mm bar, the thumb end lies 32 mm
# from the bar axis on the far side, over the curled index, MCP 33 / IP 40 inside the hand v3 power window
# (-9..35 / -5..45). The thumb does not touch the bar (the rubric's handle grip counts the long fingers only).
THUMB_FIST = (51.0, 24.0, 49.0, 30.0, 35.0)
# The thumb along the top of the bar toward one end (the steering thumb on a watering can's top handle: it pushes the
# bar's spout end down while the fingers hold it up near the middle, the couple that tilts the can). Plan-time search
# (same probe, same hand pose): the thumb pad 18 mm from the bar axis, 46 mm along the bar from the palm contact, on its
# top; MCP 25 / IP 35 inside the power window, CMC abd 8 deg inside its range. With the fist thumb the can
# turned 12-18 deg in the hand about the pour axis (the ring / little fingers, 1-2 N, carried the tilt torque, ~0.45 N m).
THUMB_TOP = (15.0, -23.0, -7.0, 25.0, 35.0)
THUMB_TOP_SQ = (15.0, -23.0, -7.0, 31.0, 42.0)    # squeezed (a = 2): the pad pressed onto the bar
THUMB_OPEN = (10.0, -20.0, 10.0, 5.0, 5.0)     # the open preshape's thumb: in the palm plane beside the index (cmc_abd
                                               # is palmar abduction on this rig: at +35 deg the thumb hung 50 mm below
                                               # the palm and landed on the bar first: 58 N, the palm never seated)
# 2026-11-21: the thumbs above with cmc_abd < 0 (THUMB_TOP / THUMB_TOP_SQ / THUMB_OPEN) put the thumb's proximal
# phalanx (Thumb2, a 9.7 mm capsule) 15-17 mm into the index metacarpal (sim body RightHandIndex1, logged as the palm
# entity "RightHand"): a 35-80 N hand self-contact through water_plant's whole hold. On this rig a thumb in
# or behind the palm plane always meets the index metacarpal; with the palm on a bar a clear thumb has cmc_abd >= ~25
# (palmar abduction) and so sits on the bar's near side, not on its top (plan-time search:
# Thumb2/3 vs palm + Index1 geoms, mj_geomDistance; the bar, its posts and the descent along
# the palm normal). Use these instead:
THUMB_SPREAD = (-3.0, 31.0, 70.0, 10.0, 30.0)  # the open hand's thumb spread wide (CMC extended, palmar abduction 31):
                                               # 6.0 mm clear of the palm and index metacarpal, 2.4 mm clear of a
                                               # 22 mm top-handle bar and its posts over the whole 4 cm descent
THUMB_SIDE = (10.0, 30.0, 60.0, 30.0, 40.0)    # the thumb on the bar's near side toward the radial end, opposing the
                                               # fingers (an earlier plan's pan-handle power thumb): palm / index metacarpal 5.9 mm
                                               # clear; MCP 30 / IP 40 inside the hand v3 power window
THUMB_SIDE_SQ = (10.0, 30.0, 60.0, 35.0, 45.0)  # squeezed (a = 2): MCP / IP at the power window's upper edge
THUMB_FROM = 0.4                               # the thumb closes over the last 60 % of the closure (after the fingers)
THUMB_KEYS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def bar_hook_shape(ctx: SkillContext, side: str, radius: float, h: float = 0.011, squeeze: float = 0.2,
                   thumb_closed=THUMB_FIST, thumb_open=THUMB_OPEN, thumb_squeezed=None):
    """A HandShape for a horizontal bar of `radius` grasped with the palm on it: grasping's medium wrap (Feix 3) for the
    long fingers (shape(3, close=c) table, squeeze `squeeze` rad at a = 2), the thumb from `thumb_open` (a <= 0) to
    `thumb_closed` (a >= 1, deg). wrist_for(view, region=(h_along_bar, az)) through grasping.approach(3, ...); the
    approach runs along the palm normal (hand -z)."""
    base = ctx.hands[side].shape("pinch", float(radius), gtype=3, h=float(h), squeeze=float(squeeze))
    S = side
    tk = [f"{S}_{k}" for k in THUMB_KEYS]
    th_c = dict(zip(tk, (math.radians(x) for x in thumb_closed)))
    th_o = dict(zip(tk, (math.radians(x) for x in thumb_open)))
    th_s = dict(zip(tk, (math.radians(x) for x in (thumb_squeezed or thumb_closed))))

    def thumbed(q: dict, w: float) -> dict:
        q = dict(q)
        for k in tk:
            if k in q:
                q[k] = (1 - w) * th_o[k] + w * th_c[k]
        return q
    opts = dict(base.options)
    opts["_table"] = [(c, thumbed(q, float(np.clip((c - THUMB_FROM) / (1.0 - THUMB_FROM), 0.0, 1.0))))
                      for c, q in base.options["_table"]]
    names = tuple(f"{S}_{f}" for f in ("thumb",) + LONG)
    hs = dataclasses.replace(base, kind="hook", options=opts, channels=names, idle=(),
                             approach_dir_local=np.array([0.0, 0.0, -1.0]),
                             q_open=thumbed(base.q_open, 0.0), q_pre=thumbed(base.q_pre, 0.0),
                             q_closed=thumbed(base.q_closed, 1.0),
                             q_squeezed={**thumbed(base.q_squeezed, 1.0), **{k: v for k, v in th_s.items() if k in base.q_squeezed}},
                             efforts={f"{S}_{f}": (0.08 if f != "thumb" else 0.05) for f in ("thumb",) + LONG})
    hs.shoulder = getattr(base, "shoulder", None)
    return hs


def bar_view(ctx: SkillContext, obj: str, handle: dict | None = None, flip: bool = False) -> SimpleNamespace:
    """The handle bar of `obj` now, as grasping's cylinder: axis (world; the constants' handle axis, or its reverse
    with flip), base = the bar's end such that h runs along the axis from it (h = length / 2 is the bar's middle)."""
    h = handle or ctx.info["constants"]["objects"][obj]["handle"]
    p, R = obj_frame(ctx, obj)
    a = R @ np.asarray(h["axis"], float)
    a = -a if flip else a
    c = p + R @ np.asarray(h["centre"], float)
    L = float(h["length"])
    return SimpleNamespace(axis=a / np.linalg.norm(a), base=c - 0.5 * L * a / np.linalg.norm(a), name=obj, height=L,
                           radius=float(h["radius"]))


class HookGrasp(WrapGrasp):
    """WrapGrasp that is also DONE on a hook: >= min_long long fingers press the object (>= 0.5 N per link) for 0.2 s
    with the closure >= 70 % done (palm optional, no thumb needed)."""
    name = "hook_grasp"

    def __init__(self, side: str, obj: str, shape, *, min_long_hook: int = 3, **kw):
        kw.setdefault("palm_min_N", 0.5)
        kw.setdefault("close_T", 0.6)
        super().__init__(side, obj, shape, **kw)
        self.min_long_hook = int(min_long_hook)
        self.hook_since = None

    def step(self, ctx: SkillContext) -> Status:
        st = super().step(ctx)
        if st != Status.RUNNING or self.phase != "close" or self.t_close is None:
            return st
        u = (ctx.t - self.t_close) / self.close_T - self.u_hold
        g = grasp_links(ctx, self.side, self.obj, min_N=0.5)
        ok = sum(f in g for f in LONG) >= self.min_long_hook
        if ok and u >= 0.7:
            self.hook_since = ctx.t if self.hook_since is None else self.hook_since
        else:
            self.hook_since = None
        if self.hook_since is not None and ctx.t - self.hook_since >= 0.2:
            self._capture(ctx, palm="palm" in g)
            return Status.DONE
        return Status.RUNNING


# ---- arm branch: pull the per-tick IK toward a plan-time posture ------------------------------------------------------
def plan_nom(ctx: SkillContext, side: str, p_obj, R_obj, trunk: bool, hand_q: dict | None = None) -> dict | None:
    """Arm joints (side-prefixed, no trunk) of a plan-time IK solve with restarts that puts the HELD object (the
    driver's capture) at (p_obj, R_obj), or None. For ArmDriver.q_nom: the per-tick warm-started solve otherwise keeps
    the branch it inherited from the grasp (water_plant v4: shoulder flex 21 / abd 66 at the pre-pour pose, then a
    jump to flex 139 mid-tilt; the restarts' solve: flex 59-77 / abd 46-69, rot +26..45)."""
    from hoigenbench.skills.kin import TRUNK
    drv = ArmDriver.of(ctx, side)
    if drv.cap is None:
        return None
    pw, Rw = wrist_for_object(drv, p_obj, R_obj)
    kin = ctx.kin
    try:
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        from hoigenbench.skills.kin import Pose
        sol = kin.solve(side, Pose(pw, Rw), trunk=trunk, keep_out=drv.keep_out, iters=150, restarts=True,
                        **({"hand_q": hand_q} if hand_q else {}))
    except Exception as e:                                   # noqa: BLE001
        ctx.mark(event="plan_nom", side=side, error=repr(e)[:120])
        return None
    finally:
        kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(event="plan_nom", side=side, ok=bool(sol.ok), err_mm=round(1e3 * float(sol.pos_err_m), 1),
             lean=getattr(sol, "lean_deg", None))
    return {k: float(v) for k, v in sol.targets.items() if k not in TRUNK and k.startswith(side + "_")}


def calm_integral(drv) -> None:
    """Object mode: integrate only the vertical position error and no rotation error. A container hanging from a top
    handle swings about the bar (the grip's friction torque about a 22 mm bar is ~0.2 N m); the full integral read the
    swing at the base (0.2 m below the bar) as a position / tilt error and moved the wrist after it, which drove the
    swing further (water_plant v7: +-45 deg about the bar). The vertical part still takes up the arm's sag under load."""
    drv.int_mask_p = np.array([0.0, 0.0, 1.0])
    drv.int_rot = False


class NomCarry(Carry):
    """transport.Carry whose per-tick IK is pulled toward the plan-time posture of its goal (plan_nom); calm=True
    restricts the object integral to the vertical (calm_integral)."""

    def __init__(self, *a, hand_q: dict | None = None, calm: bool = False, **kw):
        super().__init__(*a, **kw)
        self.hand_q, self.calm = hand_q, calm

    def start(self, ctx: SkillContext) -> None:
        super().start(ctx)
        drv = ArmDriver.of(ctx, self.side)
        drv.q_nom = plan_nom(ctx, self.side, self.Gp, self.GR, self.trunk, self.hand_q)
        if self.calm:
            calm_integral(drv)


# ---- tilt-pour about a point of the container -------------------------------------------------------------------------
class TiltPour(Skill):
    """See the module docstring. pivot_local: the point (container frame) that stays put (the outlet); tilt_axis:
    callable ctx -> world horizontal unit axis (+ tilt by the right-hand rule pours); done: callable ctx -> bool (the
    pour has delivered enough); quiet_s: no outflow this long after the tilt-back -> DONE."""
    name = "tilt_pour"

    def __init__(self, side: str, obj: str, pivot_local, tilt_axis, tilt_deg: float, done, *, rate_deg_s: float = 30.0,
                 back_rate_deg_s: float = 45.0, lower_m: float = 0.0, raise_m: float = 0.02, tilt_max_deg: float = 60.0,
                 creep_deg_s: float = 4.0, flow_min: float = 40.0, flow_window_s: float = 0.4, hold_max_s: float = 12.0,
                 quiet_s: float = 0.5, n_sub: int = 4, trunk: bool = False, stiff_arm: float = 1.1,
                 timeout_s: float = 30.0, back_upright_deg: float = 0.0, nom: bool = True, hand_q: dict | None = None,
                 servo_gain: float = 0.5, servo_dt: float = 0.2, servo_max: float = 0.06, servo_step: float = 0.012,
                 tilt_tol_deg: float = 1.5, flow_creep_deg: float = 1.0):
        self.side, self.obj, self.pivot_local = side, obj, np.asarray(pivot_local, float)
        self.tilt_axis, self.tilt_deg, self.done = tilt_axis, float(tilt_deg), done
        self.rate, self.back_rate, self.lower_m, self.raise_m = float(rate_deg_s), float(back_rate_deg_s), lower_m, raise_m
        self.tilt_max, self.creep, self.flow_min, self.flow_window = tilt_max_deg, creep_deg_s, flow_min, flow_window_s
        self.hold_max_s, self.quiet_s, self.n_sub, self.trunk, self.stiff_arm = hold_max_s, quiet_s, n_sub, trunk, stiff_arm
        self.timeout_s, self.back_upright = timeout_s, float(back_upright_deg)
        self.nom, self.hand_q = nom, hand_q
        # outlet servo (the container hangs in the hand a few deg off the commanded pose, e.g. 10-13 deg less tilted
        # and 3-4 cm higher at the outlet in water_plant v8): every servo_dt the measured pivot's error to its planned
        # spot is fed back into the track (servo_gain of it, at most servo_step per update, servo_max in total);
        # measured-tilt servo: during the hold the commanded tilt rises until the MEASURED tilt in the pour plane
        # reaches tilt_deg (within tilt_tol_deg), then by flow_creep_deg steps while the outflow is under flow_min
        self.servo_gain, self.servo_dt, self.servo_max, self.servo_step = servo_gain, servo_dt, servo_max, servo_step
        self.tilt_tol, self.flow_creep = tilt_tol_deg, flow_creep_deg
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    # the tilt (deg) of a container frame in the pour plane: its up axis turned toward u = k x z
    def _tilt_now(self, R) -> float:
        a = np.asarray(R, float)[:, 2]
        u = np.cross(self.k, [0.0, 0.0, 1.0])
        return math.degrees(math.atan2(float(a @ u), float(a[2])))

    def _tilt_meas(self, ctx: SkillContext) -> float:
        return self._tilt_now(obj_frame(ctx, self.obj)[1])

    def _pivot_meas(self, ctx: SkillContext) -> np.ndarray:
        p, R = obj_frame(ctx, self.obj)
        return p + R @ self.pivot_local

    def _servo(self, ctx: SkillContext, drv) -> None:
        if ctx.t - self.t_servo < self.servo_dt:
            return
        self.t_servo = ctx.t
        e = self.piv_goal - self._pivot_meas(ctx)
        dp = self.servo_gain * e
        n = float(np.linalg.norm(dp))
        if n > self.servo_step:
            dp *= self.servo_step / n
        tot = self.servo_sum + dp
        nt = float(np.linalg.norm(tot))
        if nt > self.servo_max:
            dp = dp - tot * (1.0 - self.servo_max / nt)
        if float(np.linalg.norm(dp)) > 5e-4:
            drv.track.shift_goal(dp, ctx.t, 0.3)
            self.servo_sum = self.servo_sum + dp

    def _arc(self, tr, t0: float, T: float, dth_deg: float, dz_pivot: float, label: str) -> float:
        """Rotate the track's END pose by dth about k through the pivot, the pivot moved dz: n_sub overlapping
        sub-segments re-timed as one movement. Returns the end time."""
        p_e, R_e = tr.p_end, tr.R_end
        piv = p_e + R_e @ self.pivot_local
        n = max(1, int(self.n_sub))
        ts = t0
        Tsub = T / n
        for i in range(1, n + 1):
            f = i / n
            Rk = rot_about(self.k, math.radians(dth_deg) * f)
            R_i = Rk @ R_e
            piv_i = piv + np.array([0.0, 0.0, dz_pivot * f])
            p_i = piv_i - R_i @ self.pivot_local
            tr.add(t0 + (i - 1) * Tsub, Tsub, p=p_i, R=R_i, label=label)
        t1 = t0 + T
        tr.retime(t0, t1)
        return t1

    def start(self, ctx: SkillContext) -> None:
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        tr = drv.capture(ctx, self.obj)
        drv.trunk = self.trunk
        drv.keep_out = keep_outs(ctx, self.side, exclude=(self.obj,), forearm_clear=drv.forearm_clear)
        drv.q_nom = None
        self.k = np.asarray(self.tilt_axis(ctx), float)
        self.k = self.k / np.linalg.norm(self.k)
        th0 = self._tilt_now(tr.R_end)
        dth = max(0.0, self.tilt_deg - th0)
        T = max(0.4, dth / self.rate)
        t0 = max(ctx.t, tr.t_end - 0.25) if tr.t_end > ctx.t else ctx.t
        self.t_in = self._arc(tr, t0, T, dth, -float(self.lower_m), "tilt_in")
        self.piv_goal = tr.p_end + tr.R_end @ self.pivot_local
        self.t_servo, self.servo_sum, self.t_arc_end = ctx.t, np.zeros(3), self.t_in
        if self.nom:
            drv.q_nom = plan_nom(ctx, self.side, tr.p_end, tr.R_end, self.trunk, self.hand_q)
        self.tilt_cmd = th0 + dth
        self.phase = "in"
        self.t0 = ctx.t
        self.hist = []                    # (t, held count)
        self.t_hold = None
        self.t_back = None
        self.t_back_end = None
        self.t_creep = ctx.t
        self.n0 = held_water(ctx, self.obj)
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="tilt_in", th0=round(th0, 1),
                 tilt=round(self.tilt_cmd, 1), T=round(T, 2), held=self.n0)

    def _flow(self, ctx: SkillContext, n: int) -> float:
        self.hist.append((ctx.t, n))
        while self.hist and ctx.t - self.hist[0][0] > self.flow_window:
            self.hist.pop(0)
        if len(self.hist) < 2 or self.hist[-1][0] - self.hist[0][0] < 0.5 * self.flow_window:
            return 0.0
        return (self.hist[0][1] - self.hist[-1][1]) / (self.hist[-1][0] - self.hist[0][0])

    def _begin_back(self, ctx: SkillContext, why: str) -> None:
        drv = ArmDriver.of(ctx, self.side)
        tr = drv.track
        th = self._tilt_now(tr.R_end)
        dth = -(th - self.back_upright)
        T = max(0.5, abs(dth) / self.back_rate)
        t0 = max(ctx.t, tr.t_end - 0.15) if tr.t_end > ctx.t else ctx.t
        self.t_back_end = self._arc(tr, t0, T, dth, float(self.raise_m), "tilt_back")
        # the servo's correction made up for the tilt torque turning the container in the hand; that torque goes as the
        # container comes upright, so the correction is unwound over the tilt-back (v9: kept, it left the can 41 mm low
        # once upright and the can caught the pot's rim on the way back)
        if float(np.linalg.norm(self.servo_sum)) > 1e-4:
            tr.shift_goal(-self.servo_sum, t0, T)
        servo_was = self.servo_sum.copy()
        self.servo_sum = np.zeros(3)
        self.t_back = ctx.t
        self.phase = "back"
        self.t_expected_end = self.t_back_end + self.quiet_s
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="tilt_back", why=why, tilt=round(th, 1),
                 tilt_meas=round(self._tilt_meas(ctx), 1), T=round(T, 2), held=held_water(ctx, self.obj),
                 servo_mm=[round(1e3 * float(x), 1) for x in servo_was])

    def step(self, ctx: SkillContext) -> Status:
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        n = held_water(ctx, self.obj)
        flow = self._flow(ctx, n)
        if self.phase == "in" and ctx.t >= self.t_in - 0.1:
            self.phase, self.t_hold = "hold", ctx.t
        if self.phase in ("in", "hold"):
            if ctx.t >= self.t0 + 0.5 * (self.t_in - self.t0):
                self._servo(ctx, drv)
            if self.done(ctx):
                self._begin_back(ctx, "done")
            elif self.phase == "hold":
                th_m = self._tilt_meas(ctx)
                if ctx.t - self.t_hold > self.hold_max_s:
                    self._begin_back(ctx, "hold_timeout")
                elif self.tilt_cmd < self.tilt_max and ctx.t - self.t_creep >= 0.25 and ctx.t >= self.t_arc_end:
                    d = 0.0
                    if th_m < self.tilt_deg - self.tilt_tol:
                        d = min(self.creep * 0.5, self.tilt_deg - th_m)
                    elif flow < self.flow_min:
                        d = self.flow_creep
                    d = min(d, self.tilt_max - self.tilt_cmd)
                    if d > 0.05:
                        self.t_arc_end = self._arc(drv.track, ctx.t, 0.35, d, 0.0, "creep")
                        self.tilt_cmd += d
                        self.t_creep = ctx.t
                        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="creep", d=round(d, 2),
                                 tilt_cmd=round(self.tilt_cmd, 1), tilt_meas=round(th_m, 1), flow=round(flow, 1))
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
        if self.phase == "back" and ctx.t >= self.t_back_end:
            quiet = len(self.hist) >= 2 and self.hist[0][1] == self.hist[-1][1] and \
                ctx.t - self.hist[0][0] >= min(self.quiet_s, self.flow_window) - 1e-6
            if quiet and ctx.t - self.t_back_end >= 0.1:
                ctx.blackboard[f"poured_{self.obj}"] = True
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="poured", held=n, out=self.n0 - n)
                return Status.DONE
        if ctx.t - self.t0 > self.timeout_s:
            return Status.FAILED
        return Status.RUNNING
