"""Moving a held object: lift, carry to a pose, place on a surface, stabilise (hold still against another hand).

    Lift(side, obj, dz=0.08, T=0.8)                       straight up from the grasp pose (levelled), the grip led by
                                                          the planned load
    Carry(side, obj, goal=lambda ctx: Pose(...), T=None)  move the OBJECT frame (not the wrist) to a goal pose along
                                                          a minimum-jerk path, orientation slerped; keep-outs on
    Present(side, obj, goal)                              Carry to a working pose in front of the body and hold it
                                                          closed-loop on the measured object pose (for the other hand
                                                          to work on: unscrew, pour into, insert); never DONE unless
                                                          `hold_T` is given
    Place(side, obj, spot_xy, surface_z=None, T=1.0)      carry over the spot, then lower until the object touches its
                                                          support (contact-gated, arm stiffness 0.5-0.7, no knock),
                                                          upright; DONE when support contact + stationary for 0.2 s
    HoldOnSupport(side, obj)                              the holding hand keeps a set-down object still on its support
                                                          while the other hand works on it
    Stabilise(side, obj, shape, hold_N=4.0)               a hand keeping an object on the table from moving while the
                                                          other hand works on it: a light wrap (contact-gated closure
                                                          when not yet grasped), grip regulated to `hold_N`, arm
                                                          compliant, the object's pose held with a dead band

All of these but Stabilise run WITH a grasp.Hold on the same side (the executor runs Hold in the "<side>_hand" lane).
The object pose is controlled, not the wrist (reach.ArmDriver object mode): the commanded wrist at the capture anchors
the hand-object transform, object goals map to wrist goals through it, and the measured object pose error is
integrated into the command (the reference's lesson: a presented bottle sat 5-12 deg off its axis with the wrist on
target). The planned object acceleration (the object track's second difference, led by 80 ms) goes to
blackboard["a_planned_<obj>"] every tick for Hold's regulator, so the grip rises with the load, as people's does.
Segments overlap (Place's descent starts before its carry ends), so lift -> carry -> place is one movement.
Carry / Present(free_yaw=True) choose the goal's turn about an axisymmetric object's axis for the
arm's comfort (best_yaw); Present re-anchors and brings the object back after a knock (recover, on by default for
Present); Lift(lean_deg) tilts the rising object toward the palm side (tested, not used); Carry passes its wrist goal
to reach.keep_outs (chest guard for cross-body goals).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import motion as M
from .context import STIFF, Skill, SkillContext, Status
from .grasp import WrapGrasp, _measured_hand, thumb_check
from .reach import (ArmDriver, FINGERS, G, angle_deg, blend, commanded, ex, finger_of_actuator, grasp_links,
                    hand_actuators, keep_outs, level, obj_pose, rv, shape_fingers, support_force, wrap_holds, write)

_UNSET = object()           # Carry(cmd_slew=...): the driver had no instance value before (restore = class default)


def support_force_ext(ctx: SkillContext, obj: str) -> float:
    """reach.support_force without the granular content of the object (a bottle's water presses on its walls with
    ~1 N: counted as support, Place would see a touch-down in mid air) and without the object's own parts (its cap)."""
    body = set(ctx.info["link_names"])
    skip = {obj}
    pe = ctx.info.get("particle_entity") or (ctx.info.get("constants", {}).get("particles") or {}).get("entity")
    if pe:
        skip.add(pe)
    for k, c in ((ctx.info.get("constants") or {}).get("objects") or {}).items():
        if c.get("parent") == obj:
            skip.add(c.get("entity", k))
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a == obj and b not in body and b not in skip:
                tot += float(c["force"])
    return tot


def relax_table_keep_out(drv, hand_margin: float, forearm_margin: float | None) -> None:
    """Replace the driver's table keep-out by one for the forearm (forearm_margin; None = unchanged) and one for the hand
    and fingers (hand_margin): for skills that put a held object down on the table or keep it there (Place,
    HoldOnSupport). With the default 5 / 3 / 10 mm the IK held a set-down bottle 1-3 mm above the table."""
    import dataclasses
    if not drv.keep_out:
        return
    ko = []
    for k in drv.keep_out:
        if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
            ko.append(dataclasses.replace(k, links=("forearm",), margin=(k.margin if forearm_margin is None else float(forearm_margin))))
            ko.append(dataclasses.replace(k, links=("hand", "fingers"), margin=float(hand_margin), name="table_hand"))
        else:
            ko.append(k)
    drv.keep_out = ko


def per_group_margins(keep_out: list | None) -> list:
    """(Used only by Carry's soften_keep_out opt-in) Each keep-out with margin None (= kin.GROUP_MARGIN
    per link group: the table's forearm 10 / hand 5 / fingers 3 mm) split into one keep-out per link group with that
    margin as an explicit value, named "<name>:<group>"; other keep-outs unchanged. ArmDriver.soften_keep_out relaxes
    only explicit margins, so without the split it never touched the table keep-out: the option never fired, and on the
    bench (pen, sweep pinch) the arm command, 13 mm under the hand with the fingertips on the
    table, still jumped 15 mm in one tick at the lift's start. Same clearance per probe as before the split (kin uses
    GROUP_MARGIN of the probe's group for margin None); body-name links keep margin None."""
    import dataclasses
    from .kin import DEFAULT_GROUPS, GROUP_MARGIN
    out = []
    for i, k in enumerate(keep_out or []):
        if not dataclasses.is_dataclass(k) or getattr(k, "margin", 0.0) is not None:
            out.append(k)
            continue
        links = tuple(k.links) or tuple(DEFAULT_GROUPS)
        grp = [g for g in links if g in GROUP_MARGIN]
        rest = tuple(g for g in links if g not in GROUP_MARGIN)
        base = k.name or f"{k.kind}{i}"
        out += [dataclasses.replace(k, links=(g,), margin=float(GROUP_MARGIN[g]), name=f"{base}:{g}") for g in grp]
        if rest:
            out.append(dataclasses.replace(k, links=rest))
    return out


def _arm_setup(ctx: SkillContext, side: str, obj: str, trunk: bool, skill=None, goal_p=None):
    drv = ArmDriver.of(ctx, side)
    if skill is not None:
        drv.claim(skill)
    tr = drv.capture(ctx, obj)
    drv.trunk = trunk
    try:            # goal_p: the wrist goal, so a goal across the body midline gets the upper-arm chest guard
        drv.keep_out = keep_outs(ctx, side, exclude=(obj,), forearm_clear=drv.forearm_clear, goal_p=goal_p)
    except TypeError:
        drv.keep_out = keep_outs(ctx, side, exclude=(obj,), forearm_clear=drv.forearm_clear)
    drv.q_nom = None
    return drv, tr


def wrist_for_object(drv: ArmDriver, p_g, R_g) -> tuple[np.ndarray, np.ndarray]:
    """The wrist pose that puts the held object at (p_g, R_g) through the driver's capture anchor."""
    p_o0, R_o0, p_w0, R_w0 = drv.cap
    dR = np.asarray(R_g, float) @ R_o0.T
    return np.asarray(p_g, float) + dR @ (p_w0 - p_o0), dR @ R_w0


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def best_yaw(ctx: SkillContext, side: str, drv: ArmDriver, p_g, R_g, *, trunk: bool = False, step_deg: float = 20.0,
             w_turn: float = 0.15, w_center: float = 3e-4, w_palm_up: float = 1.0,
             log_name: str = "carry") -> tuple[np.ndarray, dict]:
    """The goal rotation R_g turned about the object's own axis (R_g Rz(psi)) for the most comfortable arm: a held
    axisymmetric object (bottle, cup, can, jar) may be presented at any turn about its axis, and the turn decides the
    forearm rotation and wrist angles the arm needs (before: the bottle carried to the plan's present pose at its
    grasp turn put the left wrist at 65 deg extension / 25 deg ulnar deviation, 3-5 deg from the stops, while the
    right turn reaches it near neutral). Candidates every step_deg are solved at plan time (kin.reachable with the
    driver's keep-outs, range centering on); the cost is the forearm / wrist distance from mid-range (unit at the stop,
    squared), a penalty for any arm joint closer than 10 deg to its stop, the trunk lean (per 10 deg), and w_turn per
    radian of turn away from the object's present orientation (people do not spin a held bottle without need), minus
    w_palm_up x the upward component of the direction from the palm to the object's axis (a tilted bottle held with
    the palm on its low side rests in the palm: its weight seats it). Unreachable candidates (not ok, keep-out
    intrusions) lose to any reachable one. Returns (R, report)."""
    kin = ctx.kin
    info = ctx.info
    J = list(info["joint_names"])
    rng = np.asarray(info["joint_ranges"], float)
    _, R_now = obj_pose(ctx, drv.obj)
    best, rows = None, []
    for psi in np.arange(-180.0, 180.0, step_deg):
        Rc = np.asarray(R_g, float) @ rot_z(float(psi))
        pw, Rw = wrist_for_object(drv, p_g, Rc)
        try:
            from .kin import Pose
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            sol = kin.reachable(side, Pose(pw, Rw), trunk=trunk, keep_out=drv.keep_out, w_center=w_center,
                                margin_deg=4.0, iters=100)
        except Exception as e:                       # noqa: BLE001
            rows.append({"psi": float(psi), "error": repr(e)})
            continue
        c_center = 0.0
        c_marg = 0.0
        for k, v in sol.targets.items():
            if k not in J:
                continue
            lo, hi = rng[J.index(k)]
            if any(k.endswith(j) for j in ("forearm_pron", "wrist_flex", "wrist_dev")):
                c_center += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
            if any(k.endswith(j) for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
                                           "wrist_flex", "wrist_dev")):
                m = math.degrees(min(v - lo, hi - v))
                c_marg += max(0.0, 10.0 - m) / 10.0
        lean = sum(abs(x) for x in sol.lean_deg.values()) / 10.0
        turn = math.radians(angle_deg(R_now, Rc))
        ax = Rc[:, 2]
        v = -Rw[:, 2]                                    # palm normal (palm -> object), perpendicular to the axis
        v = v - ax * float(v @ ax)
        up = float(v[2] / max(float(np.linalg.norm(v)), 1e-9))
        reach_bad = (0 if sol.ok else 1, round(sol.keepout_violation_m * 1e3, 0),
                     0.0 if sol.ok else sol.pos_err_m * 1e3 + math.degrees(sol.rot_err_rad))
        cost = c_center + c_marg + lean + w_turn * turn - w_palm_up * up
        rows.append({"psi": float(psi), "ok": bool(sol.ok), "viol_mm": round(sol.keepout_violation_m * 1e3, 1),
                     "err_mm": round(sol.pos_err_m * 1e3, 1), "cost": round(cost, 3), "palm_up": round(up, 2),
                     "wrist": [round(math.degrees(sol.targets.get(f"{side}_{j}", 0.0)), 1)
                               for j in ("forearm_pron", "wrist_flex", "wrist_dev")]})
        key = reach_bad + (cost,)
        if best is None or key < best[0]:
            best = (key, Rc, rows[-1])
    if best is None:
        return np.asarray(R_g, float), {"rows": rows}
    ctx.mark(skill=log_name, side=side, obj=drv.obj, event="yaw", chosen=best[2],
             candidates=[r for r in rows if r.get("ok")][:18])
    return best[1], {"chosen": best[2], "rows": rows}


class Lift(Skill):
    name = "lift"

    def __init__(self, side: str, obj: str, dz: float = 0.08, T: float = 0.8, timeout_s: float = 4.0, *,
                 trunk: bool = False, stiff_arm: float = 1.1, toward_body: float = 0.0, lifted_frac: float = 0.7,
                 lean_deg: float = 0.0):
        self.side, self.obj, self.dz, self.T, self.timeout_s = side, obj, dz, T, timeout_s
        self.trunk, self.stiff_arm, self.toward_body, self.lifted_frac = trunk, stiff_arm, toward_body, lifted_frac
        # lean_deg: the object rises tilted with its top away from the palm (the palm on its low side), so its weight
        # seats it in the palm, as a bottle lifted from the side leans into the hand (0 = levelled, the old behaviour)
        self.lean_deg = lean_deg
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self)
        p0, R0 = tr.p_end.copy(), tr.R_end.copy()
        self.z0 = float(ctx.scene.obj(self.obj).pos[2])
        self.goal_p = p0 + np.array([0.0, -self.toward_body, self.dz])
        R_g = level(R0)
        if self.lean_deg:
            from .reach import hand_link, link_pose
            v = -link_pose(ctx, hand_link(self.side))[1][:, 2]   # the palm normal (palm -> object), horizontal
            v[2] = 0.0
            nv = float(np.linalg.norm(v))
            if nv > 1e-6:
                k = np.cross([0.0, 0.0, 1.0], v / nv)
                R_g = ex(k * math.radians(self.lean_deg)) @ R_g
        self.t_end = tr.add(ctx.t, self.T, p=self.goal_p, R=R_g, label="lift")
        self.t_expected_end = self.t_end

    def step(self, ctx: SkillContext) -> Status:
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
        z = float(ctx.scene.obj(self.obj).pos[2])
        if ctx.t >= self.t_end and z - self.z0 >= self.lifted_frac * self.dz:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="lifted", dz_mm=round((z - self.z0) * 1e3, 1))
            return Status.DONE
        if ctx.t > self.t_end + 1.0:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="not_lifted", dz_mm=round((z - self.z0) * 1e3, 1))
            return Status.FAILED
        return Status.RUNNING


class Carry(Skill):
    name = "carry"

    def __init__(self, side: str, obj: str, goal: Callable[[SkillContext], object], T: float | None = None,
                 trunk: bool = False, hold_T: float | None = 0.0, timeout_s: float = 8.0, *, stiff_arm: float = 1.1,
                 tol_m: float = 0.015, tol_deg: float = 6.0, v_max: float = 0.4, free_yaw: bool = False,
                 yaw_kw: dict | None = None, recover: bool | None = None, recover_m: float = 0.02,
                 recover_deg: float = 8.0, recover_s: float = 0.6, recover_max: int = 3,
                 obj_integrate: bool | str | None = None, slip_v: float = 0.02, slip_w_deg: float = 20.0,
                 slip_hold_s: float = 0.3, clearance_m: float | None = None,
                 soften_keep_out: float | bool | None = None, cmd_slew: float | None = None,
                 cmd_slew_deg: float | None = None):
        self.side, self.obj, self.goal, self.T, self.trunk, self.hold_T, self.timeout_s = side, obj, goal, T, trunk, hold_T, timeout_s
        # clearance_m (opt-in, None = unchanged): the goal is the object's BASE frame; with clearance_m
        # the goal is raised (never lowered) so the object's lowest point (its radius profile at the goal orientation)
        # stays clearance_m above the table top. Fable presented a bottle 'base 3 cm over the table, tilted 40 deg': the
        # tilted base rim rested on the table and the table carried part of the bottle
        self.clearance_m = None if clearance_m is None else float(clearance_m)
        # soften_keep_out (opt-in, None = unchanged): keep-outs the arm already violates at its
        # COMMANDED pose when the carry starts are relaxed to the current clearance and ramped back to their margin
        # (ArmDriver.soften_keep_out, as Reach does at its start) over this many s (True: the carry's duration). Agent N2
        # measured the bench Carry's table keep-out snapping a sagging arm command (the hand sat 15-18 mm above its
        # command) up 15-17 mm in one tick, which threw a lightly pinched object out of the hand
        self.soften_keep_out = soften_keep_out
        # cmd_slew / cmd_slew_deg (opt-in, None = unchanged): ArmDriver's command slew limit for this
        # carry (m/s, deg/s beyond the IK goal's own motion; restored when the step stops): the arm command no longer
        # steps when the per-tick IK lets go of a keep-out it was stuck on (N2 / N3: +14-15 mm in one tick at the
        # lift's start)
        self.cmd_slew = None if cmd_slew is None else float(cmd_slew)
        self.cmd_slew_deg = None if cmd_slew_deg is None else float(cmd_slew_deg)
        self._slew_prev = None
        # obj_integrate (opt-in): False = during this carry the arm plays the captured hand-object
        # transform without integrating the measured object pose error (restored when the step stops). Measured on the
        # grasp bench (soup can, kept log): when the can lagged in the hand at the shake's braking, the integral pushed
        # the wrist on in the error direction (1.3 cm further, 1.5 cm up in 0.1 s) and pulled the hand out from under
        # the can - positive feedback on slip. None = unchanged (the integral on, as before)
        # obj_integrate="slip": the integral stays on, but is frozen while the object moves in the hand (faster than
        # slip_v m/s or slip_w_deg deg/s relative to the hand link) and for slip_hold_s after (the arm keeps its load
        # compensation, but does not chase a slipping object)
        self.obj_integrate = obj_integrate
        self.slip_v, self.slip_w_deg, self.slip_hold_s = slip_v, slip_w_deg, slip_hold_s
        self._integrate_prev = None
        self._rel_prev = None
        self._slip_until = -1e9
        self.stiff_arm, self.tol_m, self.tol_deg, self.v_max = stiff_arm, tol_m, tol_deg, v_max
        # free_yaw: the goal's turn about the object's own axis is chosen for the arm's comfort (best_yaw); only for
        # axisymmetric objects, where that turn does not matter to the task
        self.free_yaw, self.yaw_kw = free_yaw, dict(yaw_kw or {})
        # recover (Present's default): once the presented object has been off its pose by recover_m / recover_deg for
        # recover_s (a knock turned it in the hand, so the capture's hand-object transform is stale and the integral
        # saturates), re-anchor on the commanded wrist and the measured object and bring it back to the goal (axis
        # only: the turn about an axisymmetric object's axis is kept), at most recover_max times
        self.recover = (hold_T is None) if recover is None else recover
        self.recover_m, self.recover_deg, self.recover_s, self.recover_max = recover_m, recover_deg, recover_s, recover_max
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def _slip_gate(self, ctx: SkillContext, drv) -> None:
        """Freeze the object integral while the object moves relative to the hand link (obj_integrate="slip")."""
        from .reach import hand_link, link_pose
        p_h, R_h = link_pose(ctx, hand_link(self.side))
        p_o, R_o = obj_pose(ctx, self.obj)
        rel_p, rel_R = R_h.T @ (np.asarray(p_o) - np.asarray(p_h)), R_h.T @ np.asarray(R_o)
        if self._rel_prev is not None and ctx.dt > 0:
            v = float(np.linalg.norm(rel_p - self._rel_prev[0])) / ctx.dt
            w = angle_deg(self._rel_prev[1], rel_R) / ctx.dt
            if v > self.slip_v or w > self.slip_w_deg:
                if ctx.t > self._slip_until:
                    ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="slip_freeze",
                             v_mm_s=round(1e3 * v, 1), w_deg_s=round(w, 1))
                self._slip_until = ctx.t + self.slip_hold_s
        self._rel_prev = (rel_p, rel_R)
        drv.integrate = ctx.t > self._slip_until

    def stop(self, ctx: SkillContext) -> None:
        if self.obj_integrate is not None and self._integrate_prev is not None:
            drv = ctx.blackboard.get(f"arm_{self.side}")
            if drv is not None:
                drv.integrate = self._integrate_prev
            self._integrate_prev = None
        if self._slew_prev is not None:
            drv = ctx.blackboard.get(f"arm_{self.side}")
            if drv is not None:
                for k, v in zip(("cmd_slew", "cmd_slew_deg"), self._slew_prev):
                    if v is _UNSET:
                        drv.__dict__.pop(k, None)           # back to the class default
                    else:
                        setattr(drv, k, v)
            self._slew_prev = None

    def _recover(self, ctx: SkillContext, drv: ArmDriver) -> None:
        p, R = obj_pose(ctx, self.obj)
        drv.mode = None                                  # force a fresh capture: the hand-object transform as it is now
        tr = drv.capture(ctx, self.obj)
        a, b = R[:, 2], self.GR[:, 2]
        k = np.cross(a, b)
        s_, c_ = float(np.linalg.norm(k)), float(a @ b)
        R_goal = (ex(k / s_ * math.atan2(s_, c_)) @ R) if s_ > 1e-9 else R.copy()
        dist = float(np.linalg.norm(self.Gp - p)) + 0.1 * math.radians(angle_deg(R, R_goal))
        T = max(0.6, M.reach_duration(dist))
        self.t_end = tr.add(ctx.t, T, p=self.Gp, R=R_goal, label="recover")
        self.n_recover += 1
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="recover", k=self.n_recover,
                 err_mm=round(float(np.linalg.norm(p - self.Gp)) * 1e3, 1), err_deg=round(angle_deg(R, self.GR), 1),
                 T=round(T, 2))
        self.GR = R_goal
        self._t_off = None

    def start(self, ctx: SkillContext) -> None:
        self.n_recover, self._t_off = 0, None
        g = self.goal(ctx)
        drv = ArmDriver.of(ctx, self.side)
        gp = None
        if drv.cap is not None and drv.obj == self.obj:
            gp = wrist_for_object(drv, g.p, g.R)[0]
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self, goal_p=gp)
        if self.obj_integrate is not None:
            self._integrate_prev = drv.integrate
            drv.integrate = True if self.obj_integrate == "slip" else bool(self.obj_integrate)
            self._rel_prev, self._slip_until = None, -1e9
        self.Gp, self.GR = np.asarray(g.p, float).copy(), np.asarray(g.R, float).copy()
        self.yaw_turn = None
        if self.free_yaw:
            R_new, rep = best_yaw(ctx, self.side, drv, self.Gp, self.GR, trunk=self.trunk, log_name=self.name,
                                  **self.yaw_kw)
            self.yaw_turn = R_new.T @ self.GR            # goal frame -> chosen frame (kept when the goal moves)
            self.GR = R_new
        if self.clearance_m is not None:
            z0 = float(self.Gp[2])
            self.Gp = self._clear(ctx, self.Gp, self.GR)
            if self.Gp[2] > z0 + 1e-6:
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="goal_raised",
                         dz_mm=round(1e3 * (float(self.Gp[2]) - z0), 1), clearance_mm=round(1e3 * self.clearance_m, 1))
        p0, R0 = tr.p_end, tr.R_end
        dist = float(np.linalg.norm(self.Gp - p0)) + 0.1 * float(np.linalg.norm(rv(self.GR @ R0.T)))
        T = float(self.T) if self.T else M.reach_duration(dist)
        # a held object is carried at people's pace: the minimum-jerk peak speed (1.875 x the mean) stays under
        # v_max (0.4 m/s; people carry a bottle at ~0.3-0.5 m/s), whatever T the plan asked for
        T = max(T, 1.875 * float(np.linalg.norm(self.Gp - p0)) / max(self.v_max, 1e-3))
        self.t_end = tr.add(ctx.t, T, p=self.Gp, R=self.GR, label=self.name)
        self.t_expected_end = self.t_end + (self.hold_T or 0.0)
        self.t_arrived = None
        if self.soften_keep_out is not None and self.soften_keep_out is not False:
            T_soft = float(T) if self.soften_keep_out is True else float(self.soften_keep_out)
            drv.keep_out = per_group_margins(drv.keep_out)      # else the table keep-out is never softened
            drv.soften_keep_out(ctx, max(T_soft, 0.05))
        if self.cmd_slew is not None or self.cmd_slew_deg is not None:
            if self._slew_prev is None:
                self._slew_prev = tuple(drv.__dict__.get(k, _UNSET) for k in ("cmd_slew", "cmd_slew_deg"))
            drv.cmd_slew = self.cmd_slew if self.cmd_slew is not None else 10.0      # 10 m/s: position effectively free
            drv.cmd_slew_deg = self.cmd_slew_deg

    def _clear(self, ctx: SkillContext, p, R) -> np.ndarray:
        """p raised so the object's outline (radius profile [[z, r]] in its base frame, at orientation R) keeps
        clearance_m above the table top."""
        o = ctx.scene.obj(self.obj)
        a = np.asarray(R, float)[:, 2]
        s_ = math.sqrt(max(0.0, 1.0 - float(a[2]) ** 2))
        prof = np.asarray(getattr(o, "profile", None) if getattr(o, "profile", None) is not None else
                          [[0.0, float(o.radius)], [float(o.height), float(o.radius)]], float)
        low = float(np.min(prof[:, 0] * float(a[2]) - prof[:, 1] * s_))     # lowest outline point rel. to the base
        z_min = float(ctx.scene.table_z) + float(self.clearance_m) - low
        q = np.asarray(p, float).copy()
        q[2] = max(float(q[2]), z_min)
        return q

    def step(self, ctx: SkillContext) -> Status:
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        g = self.goal(ctx)
        g_p = np.asarray(g.p, float) if self.clearance_m is None else self._clear(ctx, g.p, self.GR)
        dp = g_p - self.Gp
        if float(np.linalg.norm(dp)) > 0.003:
            drv.track.shift_goal(dp, ctx.t, max(0.3, self.t_end - ctx.t))
            self.Gp = self.Gp + dp
        if self.obj_integrate == "slip":
            self._slip_gate(ctx, drv)
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
        if ctx.t < self.t_end:
            return Status.RUNNING
        p, R = obj_pose(ctx, self.obj)
        ok = float(np.linalg.norm(p - self.Gp)) <= self.tol_m and angle_deg(R, self.GR) <= self.tol_deg
        if self.hold_T is None:
            # Present: hold the pose closed-loop; tell the plan while the object is there, and why not when it is not
            err = p - self.Gp
            if ok and not ctx.blackboard.get(f"presented_{self.obj}"):
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="arrived",
                         err_mm=round(float(np.linalg.norm(err)) * 1e3, 1), err_deg=round(angle_deg(R, self.GR), 2))
            if not ok and ctx.t > self.t_end + 1.0 and ctx.t - getattr(self, "_t_short", -1e9) > 1.0:
                from .reach import Reach
                self._t_short = ctx.t
                sat = float(np.max(np.abs(drv.off_p))) >= drv.off_max - 1e-4
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="short",
                         err_xyz_mm=[round(float(x) * 1e3, 1) for x in err], err_deg=round(angle_deg(R, self.GR), 2),
                         integral_mm=[round(float(x) * 1e3, 1) for x in drv.off_p], integral_saturated=sat,
                         **Reach._ik_diag(drv))
            ctx.blackboard[f"presented_{self.obj}"] = bool(ok)
            if self.recover:
                big = float(np.linalg.norm(err)) > self.recover_m or angle_deg(R, self.GR) > self.recover_deg
                if not big:
                    self._t_off = None
                else:
                    self._t_off = ctx.t if self._t_off is None else self._t_off
                    if ctx.t - self._t_off >= self.recover_s and self.n_recover < self.recover_max:
                        self._recover(ctx, drv)
            return Status.RUNNING
        if ok and self.t_arrived is None:
            self.t_arrived = ctx.t
        if self.t_arrived is not None and ctx.t - self.t_arrived >= self.hold_T:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="arrived",
                     err_mm=round(float(np.linalg.norm(p - self.Gp)) * 1e3, 1), err_deg=round(angle_deg(R, self.GR), 2))
            return Status.DONE
        if ctx.t > self.t_end + 2.0 and self.t_arrived is None:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="not_arrived",
                     err_mm=round(float(np.linalg.norm(p - self.Gp)) * 1e3, 1), err_deg=round(angle_deg(R, self.GR), 2))
            return Status.FAILED
        return Status.RUNNING


class Present(Carry):
    """Carry, then keep the object's pose on the goal closed-loop until released by the plan (never DONE by itself
    unless `hold_T` is given). Logs 'arrived' and sets blackboard["presented_<obj>"] while the object is within
    tol_m / tol_deg of the goal (False otherwise and after stop)."""
    name = "present"

    def stop(self, ctx: SkillContext) -> None:
        ctx.blackboard[f"presented_{self.obj}"] = False
        if self._slew_prev is not None:                     # cmd_slew (opt-in): restore the driver's option
            ob, self.obj_integrate = self.obj_integrate, None
            try:
                Carry.stop(self, ctx)
            finally:
                self.obj_integrate = ob

    def __init__(self, side: str, obj: str, goal: Callable[[SkillContext], object], T: float | None = None,
                 trunk: bool = False, hold_T: float | None = None, timeout_s: float | None = None, **kw):
        super().__init__(side, obj, goal, T=T, trunk=trunk, hold_T=hold_T, timeout_s=timeout_s, **kw)


class Place(Skill):
    name = "place"

    def __init__(self, side: str, obj: str, spot_xy, surface_z: float | None = None, T: float = 1.0,
                 upright: bool = True, stiff_arm: float = 0.9, timeout_s: float = 6.0, *, trunk: bool = False,
                 clear: float = 0.015, down_T: float = 0.7, down_mm: float = 3.0, overlap: float = 0.3,
                 support_N: float = 0.3, still_mps: float = 0.02, upright_tol_deg: float = 3.0,
                 settle_wait: float = 1.5, release_tilt_deg: float = 10.0, seek_down_mm_s: float = 10.0,
                 seek_down_max_mm: float = 30.0, free_yaw: bool = False, yaw_kw: dict | None = None,
                 table_hand_margin: float | None = -0.001, table_forearm_margin: float | None = 0.002,
                 near_mm: float = 3.0, obj_integrate: str | None = None, slip_v: float = 0.02,
                 slip_w_deg: float = 20.0, slip_hold_s: float = 0.3):
        self.side, self.obj, self.spot_xy, self.surface_z, self.T = side, obj, spot_xy, surface_z, T
        self.upright, self.stiff_arm, self.timeout_s = upright, stiff_arm, timeout_s
        self.trunk, self.clear, self.down_T, self.down_mm, self.overlap = trunk, clear, down_T, down_mm, overlap
        self.support_N, self.still_mps, self.upright_tol_deg = support_N, still_mps, upright_tol_deg
        self.settle_wait, self.release_tilt_deg = settle_wait, release_tilt_deg
        # no touch by the end of the descent (the support's top or the object's bottom not where the scene says, or the
        # arm short by a few mm): keep lowering slowly until the support carries it, at most seek_down_max_mm (a
        # probe: a boot hovered 2.3 mm over a rack until the timeout)
        self.seek_down_mm_s, self.seek_down_max_mm = seek_down_mm_s, seek_down_max_mm
        # free_yaw: an upright axisymmetric object may stand at any turn about its axis; the turn is
        # chosen for the arm (best_yaw at the hover pose). After a pour the bottle's heading left the set-down 33-66 mm
        # out of reach (upper arm against the chest keep-out, r3s_v3b) where a 30-deg turn reaches it with 18 deg margins
        self.free_yaw, self.yaw_kw = free_yaw, dict(yaw_kw or {})
        # table_hand_margin: the table keep-out's clearance for the hand and fingers while placing (None = the kinematics
        # layer's 5 / 3 mm). An object held low (a bottle wrapped 5 cm up) reaches the table with the little finger a few
        # mm above it: with the default margins the IK stopped 3-5 mm short and the object hovered (ik 42 mm, Place timed
        # out: bottle_wrap_lift seed 0); the hand may touch the table top (C8 allows it)
        self.table_hand_margin, self.table_forearm_margin, self.near_mm = table_hand_margin, table_forearm_margin, near_mm
        # obj_integrate="slip" (opt-in): as Carry's - the object integral is frozen while the object
        # moves in the hand (the bench's place dropped cans that had held through the shake). None = unchanged
        self.obj_integrate, self.slip_v, self.slip_w_deg, self.slip_hold_s = obj_integrate, slip_v, slip_w_deg, slip_hold_s
        self._rel_prev, self._slip_until, self._integrate_prev = None, -1e9, None
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self)
        if self.obj_integrate == "slip":
            self._integrate_prev, self._rel_prev, self._slip_until = drv.integrate, None, -1e9
        if self.table_hand_margin is not None:
            # (the forearm's 10 mm bound next: with the hand freed the forearm stopped the IK 3-5 mm short; the forearm
            # may rest on the table top too, C8)
            relax_table_keep_out(drv, self.table_hand_margin, self.table_forearm_margin)
        xy = self.spot_xy(ctx) if callable(self.spot_xy) else self.spot_xy
        xy = np.asarray(xy, float)[:2]
        z_s = float(self.surface_z) if self.surface_z is not None else float(ctx.scene.support_z(xy))
        R0 = tr.R_end
        Rg = level(R0) if self.upright else R0.copy()
        self.hover = np.array([xy[0], xy[1], z_s + self.clear])
        if self.free_yaw and self.upright:
            Rg, _ = best_yaw(ctx, self.side, drv, self.hover, Rg, trunk=self.trunk, log_name=self.name,
                             **{"w_palm_up": 0.0, **self.yaw_kw})
        self.down = np.array([xy[0], xy[1], z_s - 1e-3 * self.down_mm])
        dist = float(np.linalg.norm(self.hover - tr.p_end))
        T = max(float(self.T), 0.4) if dist > 0.01 else 0.3
        t1 = tr.add(ctx.t, T, p=self.hover, R=Rg, label="place_over")
        self.t_down = t1 - min(self.overlap, 0.5 * T)
        self.t_end = tr.add(self.t_down, self.down_T, p=self.down, label="place_down")
        self.t_expected_end = self.t_end
        self.t_touch = None
        self.still_since = None
        self.s0 = None
        self.extra_down = 0.0

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        Fs = support_force_ext(ctx, self.obj)
        if (self.t_touch is None and t > self.t_end + 0.2 and Fs < self.support_N and self.seek_down_mm_s
                and self.extra_down < self.seek_down_max_mm * 1e-3):
            d = min(self.seek_down_mm_s * 1e-3 * ctx.dt, self.seek_down_max_mm * 1e-3 - self.extra_down)
            drv.track.add_delta(t, ctx.dt, dp=np.array([0.0, 0.0, -d]), label="seek_down")
            self.extra_down += d
        if (self.t_touch is not None and t > self.t_touch + 0.15 and Fs < self.support_N and self.seek_down_mm_s
                and self.extra_down < self.seek_down_max_mm * 1e-3):
            # touched, then the support went light (the arm's gravity compensation changes with the stiffness ramp and
            # lifted a set-down bottle 1-2 mm: Place timed out on 2 of 5 free-cup seeds): lower slowly
            # until the support carries it again
            d = min(self.seek_down_mm_s * 1e-3 * ctx.dt, self.seek_down_max_mm * 1e-3 - self.extra_down)
            drv.track.add_delta(t, ctx.dt, dp=np.array([0.0, 0.0, -d]), label="reload")
            self.extra_down += d
        o = ctx.scene.obj(self.obj)
        if Fs >= self.support_N and self.t_touch is None and t >= self.t_down:
            self.t_touch = t
            # the support now carries the object: stop chasing its position, but keep turning it upright (a person
            # rocks a bottle that touched down tilted onto its base before letting go)
            drv.int_mask_p = np.zeros(3)
            drv.int_rot = self.upright
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch", F=round(Fs, 2))
        if self.obj_integrate == "slip":
            Carry._slip_gate(self, ctx, drv)
        drv.update(ctx)
        if t >= self.t_down:
            if self.s0 is None:
                self.s0 = float(ctx.cmd.stiffness[STIFF.index(f"{s}_arm")])
            u = M.minjerk((t - self.t_down) / max(0.5 * self.down_T, 1e-3))
            ctx.cmd.stiff(f"{s}_arm", self.s0 + u * (self.stiff_arm - self.s0))
        still = float(np.linalg.norm(o.vel[:3])) < self.still_mps
        # upright within the tolerance, or (after trying for settle_wait s) tilted less than release_tilt_deg: an
        # object standing on its base edge that little rights itself once let go (its COM stays over the base)
        upright_ok = (not self.upright) or o.tilt_deg < self.upright_tol_deg or (
            self.t_touch is not None and t - self.t_touch > self.settle_wait and o.tilt_deg < self.release_tilt_deg)
        if self.t_touch is not None and Fs >= self.support_N and still and upright_ok:
            self.still_since = t if self.still_since is None else self.still_since
        else:
            self.still_since = None
        if self.still_since is not None and t - self.still_since >= 0.2:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="placed", tilt_deg=round(o.tilt_deg, 2),
                     xy_err_mm=round(float(np.linalg.norm(o.pos[:2] - self.down[:2])) * 1e3, 1))
            return Status.DONE
        # touched, then held a hair above the support that the arm cannot close (the forearm already rests on the table:
        # bottle_wrap_lift seed 0, 0.8-2.8 mm): after settle_wait, still and upright within near_mm counts as placed
        # (a release drops it that far); reported as "placed_near"
        gap = float(o.base[2]) - float(self.down[2] + 1e-3 * self.down_mm)
        if (self.t_touch is not None and t - self.t_touch > self.settle_wait and still and upright_ok
                and gap <= 1e-3 * self.near_mm):
            self.near_since = t if getattr(self, "near_since", None) is None else self.near_since
            if t - self.near_since >= 0.3:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="placed_near", gap_mm=round(gap * 1e3, 1),
                         tilt_deg=round(o.tilt_deg, 2))
                return Status.DONE
        else:
            self.near_since = None
        return Status.RUNNING


class HoldOnSupport(Skill):
    """The holding hand keeps an object it has just set down still on its support while the other hand works on it
    (a bottle held on the table while the cap is screwed on, a jar while its lid is opened). Runs WITH grasp.Hold in
    the hand lane (the grasp stays as it is). The object's pose at the start is the reference; the arm (ArmDriver
    object mode, captured from the commanded wrist) integrates the measured horizontal displacement and the turn
    beyond small dead bands (dead_mm / dead_deg), never the vertical (the support carries the object: a vertical
    integral would press it into the table or lift it off), at arm stiffness `stiff_arm` (braced against the other
    hand's torque, API 4.5: 1.3-1.5; None = keep the stiffness the set-down left). A small downward bias `press_m` of the
    commanded object pose keeps the base loaded: under body v3 the stiffness channel also scales the gravity
    compensation, and raising it from Place's 0.9 to 1.3 lifted the set-down bottle 1-2 mm off the table (no support
    contact for 10 s, so the rubric's E11 / X8 never fired), and a loaded base adds table
    friction against a turning torque. Never DONE (the plan's `until`)."""
    name = "hold_on_support"

    def __init__(self, side: str, obj: str, *, stiff_arm: float | None = None, dead_mm: float = 1.5, dead_deg: float = 1.0,
                 press_m: float = 0.004, ramp_T: float = 0.4, trunk: bool = False, timeout_s: float | None = None,
                 palm_band=None, palm_rate_mm_s: float = 6.0, palm_max_mm: float = 10.0,
                 load_band=(0.3, 6.0), load_rate_mm_s: float = 5.0, load_max_mm: float = 15.0):
        self.side, self.obj, self.stiff_arm, self.dead_mm, self.dead_deg = side, obj, stiff_arm, dead_mm, dead_deg
        # load loop: the support force (support_force_ext) kept inside load_band N by moving the commanded object pose
        # down / up at load_rate_mm_s (at most load_max_mm): after a knock (the other hand going home) the held bottle
        # stayed 2 mm over the table for the rest of the episode (an official run lost X10 "bottle on the
        # table"); None = off
        self.load_band, self.load_rate, self.load_max = load_band, load_rate_mm_s, load_max_mm
        self.press_m, self.ramp_T, self.trunk, self.timeout_s = press_m, ramp_T, trunk, timeout_s
        # palm seat on the support: with the object standing on the table an arm press along the palm normal (toward
        # the axis) does seat the palm (in the air hand and object just move together). The set-down left the
        # palm off a free-cup run's bottle for the whole hold (palm 0 N, rubric cyl 0 %: seed 12): while
        # the palm reads under palm_band[0] N the wrist anchor moves toward the axis at palm_rate_mm_s (at most
        # palm_max_mm), back off above palm_band[1]. None = off (the default: in the full chain r3f_k3_nom the loop's
        # 10 mm push wedged the placed bottle up off the table and broke the rubric's stationary E11; on free-cup seeds it
        # had seated the palm)
        self.palm_band, self.palm_rate, self.palm_max = palm_band, palm_rate_mm_s, palm_max_mm
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self)
        # the table keep-out as Place leaves it (a fresh default one pulled the hand 5-10 mm off the table and lifted the
        # just-placed bottle: no table contact on 70-91 % of the hold in full runs r3f_k5)
        relax_table_keep_out(drv, -0.001, 0.002)
        drv.int_mask_p = np.array([1.0, 1.0, 0.0])
        drv.int_rot = True
        drv.int_dead = (1e-3 * self.dead_mm, math.radians(self.dead_deg))
        if self.press_m:
            tr.add(ctx.t, self.ramp_T, p=tr.p_end - np.array([0.0, 0.0, float(self.press_m)]), label="press")
        self.s0 = float(ctx.cmd.stiffness[STIFF.index(f"{self.side}_arm")])
        self.t0 = ctx.t
        p, R = obj_pose(ctx, self.obj)
        self.p0, self.R0 = p.copy(), R.copy()
        self.n = 0
        from .reach import hand_link, link_pose
        R_h = link_pose(ctx, hand_link(self.side))[1]
        nrm = -R_h[:, 2]                                      # palm normal (palm -> object), horizontal part
        nrm[2] = 0.0
        self.palm_dir = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
        self.palm_d, self.palm_applied, self.palm_f = 0.0, 0.0, grasp_links(ctx, self.side, self.obj, 0.0).get("palm", 0.0)
        self.load_d, self.light_since = 0.0, None
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="hold", p=[round(float(x), 4) for x in p])

    def step(self, ctx: SkillContext) -> Status:
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        if self.palm_band is not None and drv.cap is not None:
            F = grasp_links(ctx, self.side, self.obj, 0.0).get("palm", 0.0)
            self.palm_f += min(1.0, ctx.dt / 0.08) * (F - self.palm_f)
            if self.palm_f < self.palm_band[0]:
                self.palm_d += self.palm_rate * 1e-3 * ctx.dt
            elif self.palm_f > self.palm_band[1]:
                self.palm_d -= self.palm_rate * 1e-3 * ctx.dt
            self.palm_d = float(np.clip(self.palm_d, 0.0, self.palm_max * 1e-3))
            delta = self.palm_d - self.palm_applied
            if abs(delta) > 1e-7:
                # the wrist anchor in the capture (world at capture time): moving it along the palm normal moves the
                # commanded wrist toward the object for the same object pose
                drv.cap[2][:] = drv.cap[2] + delta * self.palm_dir
                self.palm_applied = self.palm_d
        if self.load_band is not None and ctx.t > self.t0 + self.ramp_T:
            Fs = support_force_ext(ctx, self.obj)
            dz = 0.0
            if Fs < self.load_band[0]:
                self.light_since = ctx.t if self.light_since is None else self.light_since
                if ctx.t - self.light_since > 0.2 and self.load_d < self.load_max * 1e-3:
                    dz = -min(self.load_rate * 1e-3 * ctx.dt, self.load_max * 1e-3 - self.load_d)
            else:
                self.light_since = None
                if Fs > self.load_band[1] and self.load_d > 0.0:
                    dz = min(self.load_rate * 1e-3 * ctx.dt, self.load_d)
            if dz:
                drv.track.add_delta(ctx.t, ctx.dt, dp=np.array([0.0, 0.0, dz]), label="load")
                self.load_d -= dz
        drv.update(ctx)
        u = M.minjerk((ctx.t - self.t0) / max(self.ramp_T, 1e-3))
        if self.stiff_arm is not None:
            ctx.cmd.stiff(f"{self.side}_arm", self.s0 + u * (self.stiff_arm - self.s0))
        self.n += 1
        if self.n % 30 == 1:
            p, R = obj_pose(ctx, self.obj)
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="state",
                     dxy_mm=round(float(np.linalg.norm((p - self.p0)[:2])) * 1e3, 1), turn_deg=round(angle_deg(R, self.R0), 2),
                     support_N=round(support_force_ext(ctx, self.obj), 2), palm_N=round(self.palm_f, 2),
                     palm_mm=round(self.palm_d * 1e3, 1))
        return Status.RUNNING


class Stabilise(Skill):
    """A hand keeps an object resting on its support still while the other hand acts on it (holding a cup while
    pouring into it, a jar while unscrewing its lid, a box while opening it). Never DONE by itself (the plan's
    `until`). blackboard["stabilised_<obj>"] is True while the grasp holds and the object has been still for
    `settle_s`.

    mode "wrap" (2026-11-13; the default): if the hand is not already round the object it first closes on it
    contact-gated (an internal WrapGrasp at low effort); then the grip channels track `hold_N` of total normal force
    (the grip regulator with a load equal to hold_N, ratio 1: the object's weight is on the support, the hand only has
    to resist what the other hand does; alpha_min 0: the fingers never retreat short of their contact posture, so the
    grasp stays on), the arm at `stiff_arm` (0.9: under body v3 the gravity compensation follows the stiffness channel
    and a 0.5 arm sank onto the table with 30-70 N), and the object's horizontal position held through the arm's
    integral beyond a dead band (`dead_mm`): no vertical or orientation correction (the object is on its support).

    mode "steady" (2026-11-14): a light steadying wrap that does not move the object. Measured on the
    "wrap" mode: the reach's preshape thumb struck the free cup (11 N, 12 deg), the
    little finger never reached the cup (0-1 N: the rubric's cyl then misses its third long finger), the closure's
    squeeze (12-15 N, 3-4x the goal) held the cup tilted 2.7 deg on its edge. Here, after a Reach that stops
    `standoff` short of the contact pose:
      1. seek: the arm moves in along the shape's approach direction (`seek_mm_s`, at most `seek_max`) until the palm
         touches (`palm_touch_N`); the hand keeps its open preshape;
      2. wrap: each digit closes on its own from the preshape toward the shape's contact posture and beyond it (the
         squeeze direction, up to `a_max` squeeze units) and STOPS where it first touches (`F_touch` on its strongest
         link): the long fingers first, the thumb once `thumb_after` fingers touch (or after `thumb_wait_s`), so the
         fingers pull the object onto the palm before the thumb closes the ring; a passenger index stays at its
         preshape (the 80 mm cup: the index lies along the rim, out of the pour); the hand is compliant
         (`stiff_hand`: finger force per mm of target past contact ~0.5x that at 1.0, so a millimetre of error is a
         fraction of a newton, not 2-3 N); the palm is pressed on along its normal while it reads < `palm_touch_N`
         (at most `press_max`);
      3. hold: per digit, the closure depth is trimmed so the digit's strongest link presses `F_digit` (the rubric
         counts a phalanx at > 0.5 N; people steady a cup with a light grip: 1.25-2x the slip limit, Westling &
         Johansson 1984), the palm is kept on with a small arm press (palm band `palm_band` N), the object's
         horizontal position is held through the arm's integral beyond `dead_mm`, and its tilt is brought back to
         upright by turning the hand about the object's base (`upright`: an integral on the object's axis error
         beyond `up_dead_deg`, at most `up_max_deg`; the wrist rotation is about the base so the object pivots on its
         support rather than being lifted). The arm keeps `stiff_arm`.
    The stabilised flag needs palm + thumb + >= `flag_min_long` long fingers (each with a link >= 0.6 N), the contact
    azimuths' largest gap <= 200 deg and the knuckle line within 45 deg of the object's axis (the rubric's cyl), the
    object within `flag_tilt_deg` of upright and still. stop() puts the hand targets at the measured posture and the
    hand stiffness back to 1.0 before the next skill (a Release) opens the hand."""
    name = "stabilise"

    def __init__(self, side: str, obj: str, shape, hold_N: float = 4.0, stiff_arm: float = 0.9, *,
                 grip: float | None = None, grip_thumb: float | None = None, close_T: float = 1.0, squeeze: float = 0.6,
                 palm_min_N: float = 1.0, dead_mm: float = 3.0, dead_deg: float = 1.5, settle_s: float = 0.3,
                 min_long: int | None = None, alpha_min: float = 0.0, log_every: int = 6, timeout_s: float | None = None,
                 efforts: dict | None = None, mode: str = "wrap",
                 F_touch: float = 0.7, F_digit: float = 1.0, F_thumb: float | None = None, stiff_hand: float = 0.6,
                 seek_mm_s: float = 15.0, seek_max: float = 0.03, palm_touch_N: float = 0.5, press_max: float = 0.012,
                 press_mm_s: float = 5.0, rate_fast: float = 1.5, rate_slow: float = 1.2, a_max: float = 5.0,
                 thumb_after: int = 2, thumb_wait_s: float = 0.6, e_close: float = 0.12, e_thumb_close: float = 0.15,
                 e_hold: float = 0.12, k_force: float = 0.25, palm_band: tuple = (0.9, 3.0), upright: bool = True,
                 k_up: float = 1.5, up_dead_deg: float = 2.0, up_max_deg: float = 4.0, flag_min_long: int = 3,
                 flag_tilt_deg: float = 3.0, tilt_fail_deg: float = 30.0, trunk: bool = False,
                 seek_dir: str = "palm", lift_dead_mm: float = 0.6, k_lift: float = 3.0, press_down_max: float = 0.015,
                 passenger: dict | None = None, k_palm_thumb: float = 1.0, F_thumb_max: float = 3.0,
                 pull_in: dict | None = None, pull_T: float = 1.5, steady_dead_mm: float = 6.0,
                 support_frac: float = 0.6, press_tilt_deg: float = 1.5, release_flag: str | None = None,
                 release_after_s: float | None = None, let_go_T: float = 0.6, rate_thumb: float = 0.8,
                 let_go_thumb_deg: float = 45.0, lift_relax_mm: float = 2.5, regrip: bool = False,
                 regrip_after_s: float = 0.6, regrip_max: int = 3, hold_keepouts: str = "body",
                 let_go_rise: float = 0.05, seek_keepouts: str | None = None):
        self.side, self.obj, self.shape, self.hold_N, self.stiff_arm = side, obj, shape, hold_N, stiff_arm
        self.grip, self.grip_thumb, self.close_T, self.squeeze, self.palm_min_N = grip, grip_thumb, close_T, squeeze, palm_min_N
        self.dead_mm, self.dead_deg, self.settle_s, self.min_long = dead_mm, dead_deg, settle_s, min_long
        self.alpha_min, self.log_every, self.timeout_s = alpha_min, log_every, timeout_s
        self.efforts = efforts
        if mode not in ("wrap", "steady"):
            raise ValueError(f"Stabilise mode {mode!r}: 'wrap' or 'steady'")
        self.mode = mode
        self.F_touch, self.F_digit, self.F_thumb, self.stiff_hand = F_touch, F_digit, F_thumb, stiff_hand
        self.seek_mm_s, self.seek_max, self.palm_touch_N, self.press_max, self.press_mm_s = (
            seek_mm_s, seek_max, palm_touch_N, press_max, press_mm_s)
        self.rate_fast, self.rate_slow, self.a_max = rate_fast, rate_slow, a_max
        self.thumb_after, self.thumb_wait_s = thumb_after, thumb_wait_s
        self.e_close, self.e_thumb_close, self.e_hold, self.k_force = e_close, e_thumb_close, e_hold, k_force
        self.palm_band, self.upright, self.k_up = tuple(palm_band), upright, k_up
        self.up_dead_deg, self.up_max_deg = up_dead_deg, up_max_deg
        self.flag_min_long, self.flag_tilt_deg, self.tilt_fail_deg, self.trunk = flag_min_long, flag_tilt_deg, tilt_fail_deg, trunk
        self.seek_dir, self.lift_dead_mm, self.k_lift, self.press_down_max = seek_dir, lift_dead_mm, k_lift, press_down_max
        # passenger: {joint suffix: rad} added to the preshape of the long fingers that do not wrap (e.g. the index of
        # the short-cup wrap, {"mcp_flex": -0.4}: lifted off the rim so it does not hold the palm off the cup)
        self.passenger = dict(passenger or {})
        # the thumb (round the far side, ~145 deg from the palm) is what pushes the object onto the palm: while the palm
        # reads under palm_band[0] its force goal rises by k_palm_thumb x the shortfall (at most F_thumb_max)
        self.k_palm_thumb, self.F_thumb_max = k_palm_thumb, F_thumb_max
        # pull_in (Hold's option, here on by default): once held, the wrap fingers' MCPs open a little and their
        # PIP / DIP (curl) close further, so their force sits on the distal phalanges past the object's equator (which
        # pull it onto the palm) rather than on the proximal phalanges next to the palm (which push it off)
        self.pull_in = {"mcp": -0.15, "curl": 0.5} if pull_in is None else dict(pull_in)
        self.pull_T = pull_T
        # the horizontal position integral's dead band in the steady hold (X5 allows 2 cm of drift; a tight band made
        # the arm fight the palm press and the fingers' pull)
        self.steady_dead_mm = steady_dead_mm
        # the support must carry at least support_frac of the object's resting weight (measured at the start): below
        # it the hand is carrying the object (the fingers' friction lifting it) and goes down, as for a lift
        self.support_frac = support_frac
        # the arm's palm press tips the object away from the palm when it keeps growing (measured: the press ran to
        # 8 mm, the cup tilted 1.6 -> 3 deg and the palm contact flickered): it grows only while the object stands
        # within press_tilt_deg of upright and backs off beyond press_tilt_deg + 0.5
        self.press_tilt_deg = press_tilt_deg
        # let go (steady mode): when blackboard[release_flag] turns true (e.g. "poured"), or the stabilised flag has
        # been on for release_after_s, the hand opens back to the posture the reach arrived with (the thumb swung out
        # by the reach's thumb_open, the fingers at the preshape; the steady grip sits 1-2 cm deeper than the plan, so
        # the preshape thumb alone still pressed the cup into the palm for > 1 s under grasp.Release) at the effort
        # floor over let_go_T while the arm holds still; DONE once no digit touches (a palm leaning < 1.5 N allowed)
        # for 0.15 s, so a following Release only backs the free hand off. The plan's `until` must then not end the
        # step first (use release_flag instead)
        self.release_flag, self.release_after_s, self.let_go_T = release_flag, release_after_s, let_go_T
        # the thumb closes slower than the fingers (it starts swung out by the reach's thumb_open, up to 45 deg: at the
        # fingers' rate it struck the cup at 9 N)
        self.rate_thumb = rate_thumb
        self.let_go_thumb_deg = let_go_thumb_deg
        # while the object's base is more than lift_relax_mm up (the fingers' friction carrying it while the hand cannot
        # go lower: palm heel on the table), the digits' force goal drops to F_touch and the pull-in fades
        self.lift_relax_mm = lift_relax_mm
        # regrip: in the hold, when the rubric's cyl has been broken for regrip_after_s (the palm off, or fewer than
        # flag_min_long fingers: e.g. after the trunk was pushed by the other arm), the hand re-grasps locally: the
        # digits open part way, the arm (back in wrist mode, from where it is) seeks the palm on again and each digit
        # closes to touch, as at the start; at most regrip_max times
        self.regrip, self.regrip_after_s, self.regrip_max = regrip, regrip_after_s, regrip_max
        # "body": the holding arm keeps only the table / own-body keep-outs (default); "reach": keeps the reach's
        # (object capsules, other arm): only to reproduce the 2026-11-14 disturbance for tests
        self.hold_keepouts = hold_keepouts
        # once free, the let-go lifts the open hand straight up let_go_rise m (the swung-out thumb and the opened
        # fingers still lie round the cup's far side below the rim: a sideways withdrawal straight after the let-go
        # dragged the thumb through the cup, 9.8 N, cup toppled, harness seed 13)
        self.let_go_rise = let_go_rise
        # seek_keepouts (opt-in, steady mode): "body" = from the start of the seek the arm keeps only
        # the table / own-body keep-outs (as the hold does), not the reach's object capsules. drink_water shifted start
        # t5 (cup -0.9 cm): the cap lying on the table 8 mm inside its keep-out margin pushed the per-tick IK off the
        # contact pose (residual 24 -> 50 mm), the hand swung 7 cm out and back, and the thumb struck the cup (30 deg).
        # None = the reach's keep-outs stay until the hold (as before)
        self.seek_keepouts = seek_keepouts
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    # ---- shared ----------------------------------------------------------------------------------------------------
    def start(self, ctx: SkillContext) -> None:
        self.fingers = shape_fingers(self.shape)
        self.n_long = self.min_long if self.min_long is not None else 2
        self.sub = None
        self.reg = None
        self.phase = None
        ctx.blackboard[f"stabilised_{self.obj}"] = False
        if self.mode == "steady":
            self._steady_start(ctx)
            return
        if wrap_holds(ctx, self.side, self.obj, self.fingers, self.n_long):
            self._begin_hold(ctx)
        else:
            self.sub = WrapGrasp(self.side, self.obj, self.shape, grip=self.grip, grip_thumb=self.grip_thumb,
                                 grip_thumb_hold=None, close_T=self.close_T, squeeze=self.squeeze,
                                 palm_min_N=self.palm_min_N, min_long=self.n_long, stiff_arm=max(self.stiff_arm, 0.7),
                                 efforts=self.efforts)
            self.sub.parent = self
            self.sub.start(ctx)
            ArmDriver.of(ctx, self.side).claim(self)
            self.t_expected_end = self.sub.t_expected_end

    def step(self, ctx: SkillContext) -> Status:
        if self.mode == "steady":
            return self._steady_step(ctx)
        s, t = self.side, ctx.t
        if self.sub is not None:
            st = self.sub.step(ctx)
            if st == Status.FAILED:
                return Status.FAILED
            if st == Status.DONE:
                self.sub = None
                self._begin_hold(ctx)
            return Status.RUNNING
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        cmd = self.reg.update(ctx.obs, ctx.cmd.grip, a_planned=None, t=t)
        ctx.cmd.grip[:] = cmd.grip
        a = float(cmd.alpha)
        q = dict(self.q_cl)
        for n in self.reg_names:
            q[n] = self.q_contact[n] + a * (self.q_cl[n] - self.q_contact[n])
        write(ctx, q)
        o = ctx.scene.obj(self.obj)
        held = wrap_holds(ctx, s, self.obj, self.fingers, self.n_long)
        cyl3 = wrap_holds(ctx, s, self.obj, ("index", "middle", "ring", "little"), 3)   # the rubric's cyl finger count
        still = float(np.linalg.norm(o.vel[:3])) < 0.01 and float(np.linalg.norm(o.vel[3:])) < 0.1
        if held and still:
            self.ok_since = t if self.ok_since is None else self.ok_since
        elif not held:
            self.ok_since = None
        flag = self.ok_since is not None and t - self.ok_since >= self.settle_s
        ctx.blackboard[f"stabilised_{self.obj}"] = bool(flag)
        self.n += 1
        if self.n % self.log_every == 1:
            d = cmd.diag
            ok, viol = thumb_check(ctx, self.shape, s)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(d.get("F", 0.0), 2),
                     F_goal=round(d.get("F_goal", 0.0), 2), alpha=round(a, 3), beta=round(d.get("beta", 0.0), 4),
                     held=held, cyl3=cyl3, stabilised=bool(flag), tilt=round(o.tilt_deg, 2), thumb_ok=ok, thumb_viol=viol,
                     segs={k: round(v, 2) for k, v in grasp_links(ctx, s, self.obj, 0.2).items()})
        return Status.RUNNING

    def stop(self, ctx: SkillContext) -> None:
        ctx.blackboard[f"stabilised_{self.obj}"] = False
        if self.mode == "steady" and getattr(self, "hand_names", None):
            # the next skill (a Release) opens the hand from its commanded targets: put them at the measured posture
            # (no squeeze left) before the hand stiffness steps back to 1.0, so the step adds no force on the object
            qm = _measured_hand(ctx, self.side)
            if qm:
                write(ctx, {k: v for k, v in qm.items() if k in self.hand_names})
            ctx.cmd.stiff(f"{self.side}_hand", 1.0)

    # ---- mode "wrap" -----------------------------------------------------------------------------------------------
    def _begin_hold(self, ctx: SkillContext) -> None:
        from .grip import GripRegulator, GripSpec
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        drv.capture(ctx, self.obj)
        drv.keep_out = keep_outs(ctx, s, exclude=(self.obj,), forearm_clear=drv.forearm_clear)
        # the reference is where the object stands now; only its horizontal displacement beyond a dead band is
        # integrated into the arm (a pushed cup is brought back slowly): no vertical and no orientation correction,
        # which with the object on its support lifted the cup 8-12 mm and dragged it 25 mm (2026-11-13 harness)
        drv.int_mask_p = np.array([1.0, 1.0, 0.0])
        drv.int_rot = False
        drv.int_dead = (1e-3 * self.dead_mm, math.radians(self.dead_deg))
        chans = tuple(getattr(self.shape, "channels", ()) or ())
        # GripRegulator's goal is ratio x L / mu_eff with L = m |g + a|: a load of hold_N and ratio 1 make the goal the
        # stabilising force itself (the object's acceleration should stay ~0; if it is pushed, the goal rises)
        self.reg = GripRegulator(ctx.info, GripSpec(obj=self.obj, side=s, channels=chans, mass_kg=self.hold_N / G,
                                                    ratio=1.0, alpha_min=self.alpha_min))
        self.hand_names = hand_actuators(ctx, s)
        self.q_cl = commanded(ctx, self.hand_names)
        self.q_contact = _measured_hand(ctx, s) or dict(self.q_cl)
        fing = {c.split("_", 1)[1] for c in chans} or set(FINGERS)
        self.reg_names = [n for n in self.hand_names if finger_of_actuator(n) in fing and n in self.q_contact]
        self.t_hold = ctx.t
        self.ok_since = None
        self.n = 0
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="hold")

    # ---- mode "steady" ---------------------------------------------------------------------------------------------
    def _steady_start(self, ctx: SkillContext) -> None:
        from .reach import approach_dir, hand_link, link_pose
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)                                   # continue the reach's track (no stop at the hand-over)
        drv.trunk = bool(self.trunk)
        if self.seek_keepouts == "body":
            drv.keep_out = self._hold_keep_outs(ctx, drv)
            drv.ko_ramp = None
        R_h = link_pose(ctx, hand_link(s))[1]
        n = -R_h[:, 2]                                           # palm normal (palm -> object)
        self.n_palm = n / max(float(np.linalg.norm(n)), 1e-9)
        self.dir_seek = self.n_palm.copy() if self.seek_dir == "palm" else approach_dir(self.shape, tr.R_end)
        # the arm offsets this skill adds to the wrist command (wrist mode: drv.press), composed every tick
        self.p0 = drv.press.copy()
        self.seek_d = 0.0
        self.press_d = 0.0
        self.pz = 0.0
        self.hand_names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.hand_names)
        sh = self.shape
        self.q_pre = sh.at(0.0)
        q_cl, q_sq = sh.at(1.0), sh.at(2.0)
        wrap_f = tuple((getattr(sh, "options", None) or {}).get("fingers", ()) or ()) or self.fingers
        self.digits = tuple(f for f in ("middle", "ring", "little", "index") if f in wrap_f) + ("thumb",)
        self.names_of = {d: [n for n in self.hand_names if finger_of_actuator(n) == d and n in self.q_pre]
                         for d in FINGERS}
        self.d1 = {n: q_cl[n] - self.q_pre[n] for n in self.q_pre}
        self.d2 = {n: q_sq[n] - q_cl[n] for n in self.q_pre}
        self.q_cl0 = q_cl
        # whatever thumb offset the reach left (an opened thumb for the approach) fades out over the thumb's closure
        self.thumb_off = {k: self.q_from[k] - self.q_pre[k] for k in self.names_of["thumb"] if k in self.q_from}
        self.a = {d: 0.0 for d in FINGERS}
        self.a_touch: dict[str, float] = {}
        self.missed: set[str] = set()
        self.t0 = ctx.t
        self.t_wrap = None
        self.t_thumb = None
        self.phase = "seek"
        self.touched_any = False
        self.n = 0
        self.ok_since = None
        self.off_R = np.zeros(3)
        self.reg = None
        self.t_expected_end = None
        o = ctx.scene.obj(self.obj)
        self.z_base0 = float(o.base[2])                           # the object's base where it stands (on its support)
        self.F_sup0 = support_force_ext(ctx, self.obj)                # its resting weight on the support (N)
        self._efforts(ctx, closing=True)
        ctx.cmd.stiff(f"{s}_hand", self.stiff_hand)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="steady_start", digits=list(self.digits),
                 seek_dir=[round(float(x), 3) for x in self.dir_seek])
        # already round the object (a resumed run, or a plan that wrapped before): no new closure; each digit's depth
        # is read off the measured hand (the closest point of its closure path) and the hold starts at once
        wrap_f = tuple(d for d in self.digits if d != "thumb")
        if wrap_holds(ctx, s, self.obj, wrap_f, min(self.flag_min_long, len(wrap_f))):
            qm = _measured_hand(ctx, s) or dict(self.q_from)
            grid = np.arange(0.0, self.a_max + 1e-9, 0.05)
            for d in self.digits:
                names = [n for n in self.names_of[d] if n in qm]
                if not names:
                    continue
                err = [sum((self._digit_q(d, float(x))[n] - qm[n]) ** 2 for n in names) for x in grid]
                self.a[d] = self.a_touch[d] = float(grid[int(np.argmin(err))])
            self.thumb_off = {}
            self.q_from = dict(qm)
            self.touched_any = True
            self.t0 = ctx.t - 1.0                        # no opening blend
            drv.update(ctx)
            self._begin_steady_hold(ctx)

    def _efforts(self, ctx: SkillContext, closing: bool) -> None:
        from .context import GRIPS
        s = self.side
        for c in GRIPS:
            if not c.startswith(s + "_"):
                continue
            d = c.split("_", 1)[1]
            if d not in self.digits:
                e = 0.05
            elif d == "thumb":
                e = self.e_thumb_close if closing else self.e_hold
            else:
                e = self.e_close if closing else self.e_hold
            if self.efforts and c in self.efforts:
                e = self.efforts[c]
            ctx.cmd.effort(c, e)

    def _digit_q(self, d: str, a: float) -> dict:
        out = {}
        for n in self.names_of[d]:
            if a <= 1.0:
                v = self.q_pre[n] + a * self.d1[n]
            else:
                v = self.q_cl0[n] + (a - 1.0) * self.d2[n]
            out[n] = v
        return out

    def _hand_targets(self, ctx: SkillContext) -> None:
        q = dict(self.q_pre)                                    # passengers / idle digits: the preshape
        if self.passenger:
            for n in q:
                f = finger_of_actuator(n)
                if f and f != "thumb" and f not in self.digits:
                    for suf, off in self.passenger.items():
                        if n.endswith("_" + suf):
                            q[n] = q[n] + float(off)
        for d in self.digits:
            q.update(self._digit_q(d, self.a[d]))
        if self.pull_in and self.phase == "hold":
            w = M.minjerk((ctx.t - self.t_hold) / max(self.pull_T, 1e-3)) * (1.0 - getattr(self, "relax_w", 0.0))
            for n in list(q):
                f = finger_of_actuator(n)
                if f and f != "thumb" and f in self.digits:
                    for key, off in self.pull_in.items():
                        if n.endswith(f"_{key}_flex" if key in ("mcp", "cmc") else f"_{key}"):
                            q[n] = q[n] + w * float(off)
        if self.thumb_off:
            w = 1.0 - M.minjerk(min(1.0, self.a["thumb"]))
            for k, off in self.thumb_off.items():
                q[k] = q[k] + w * off
        q = self.shape._clip(q) if hasattr(self.shape, "_clip") else q
        u = M.minjerk((ctx.t - self.t0) / 0.25)          # from whatever the reach left (it may not have preshaped yet)
        if u < 1.0:
            qf = getattr(self, "q_from_regrip", None) or self.q_from
            q = {k: qf.get(k, v) + u * (v - qf.get(k, v)) for k, v in q.items()}
        write(ctx, q)

    def _digit_forces(self, ctx: SkillContext) -> tuple[dict, dict]:
        """(segment -> total normal force, segment -> strongest link force) on the object."""
        from .reach import finger_of_link, hand_forces
        tot: dict[str, float] = {}
        mx: dict[str, float] = {}
        for link, F in hand_forces(ctx, self.side, self.obj).items():
            seg = finger_of_link(self.side, link)
            if seg:
                tot[seg] = tot.get(seg, 0.0) + F
                mx[seg] = max(mx.get(seg, 0.0), F)
        return tot, mx

    def _flag_ok(self, ctx: SkillContext, mx: dict, o) -> bool:
        from . import events as E
        from .reach import link_pose
        if mx.get("palm", 0.0) < 0.6 or mx.get("thumb", 0.0) < 0.6:
            return False
        if sum(mx.get(f, 0.0) >= 0.6 for f in ("index", "middle", "ring", "little")) < self.flag_min_long:
            return False
        S = "Left" if self.side == "L" else "Right"
        if E.max_gap_deg(E._azimuths(ctx, f"{S}Hand", self.obj)) > 200.0:
            return False
        try:
            kn = link_pose(ctx, f"{S}HandPinky2")[0] - link_pose(ctx, f"{S}HandIndex2")[0]
            c = abs(float(kn @ o.axis)) / max(float(np.linalg.norm(kn)), 1e-9)
            if math.degrees(math.acos(min(1.0, c))) > 45.0:
                return False
        except (ValueError, KeyError):
            pass
        return float(o.tilt_deg) <= self.flag_tilt_deg

    def _lift_loop(self, ctx: SkillContext, o) -> float:
        """The object's base kept on its support: while it is lifted more than lift_dead_mm (the fingers' friction
        drags a light cup up as they curl), the hand goes down (k_lift /s); on the support the offset relaxes back at
        2 mm/s. Returns the lift (m)."""
        lift = float(o.base[2]) - self.z_base0
        dz = 1e-3 * self.lift_dead_mm
        light = self.touched_any and self.F_sup0 > 0.1 and support_force_ext(ctx, self.obj) < self.support_frac * self.F_sup0
        if lift > dz:
            self.pz = max(-self.press_down_max, self.pz - self.k_lift * (lift - dz) * ctx.dt)
        elif light:
            self.pz = max(-self.press_down_max, self.pz - 0.003 * ctx.dt)
        elif lift < 0.5 * dz:
            self.pz = min(0.0, self.pz + 0.002 * ctx.dt)
        return lift

    def _steady_step(self, ctx: SkillContext) -> Status:
        s, t, dt = self.side, ctx.t, ctx.dt
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        if float(o.tilt_deg) > self.tilt_fail_deg:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="object_toppled", tilt=round(float(o.tilt_deg), 1),
                     phase=self.phase)
            return Status.FAILED
        tot, mx = self._digit_forces(ctx)
        palm = mx.get("palm", 0.0)
        if tot:
            self.touched_any = True
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        ctx.cmd.stiff(f"{s}_hand", self.stiff_hand)
        if self.phase == "hold" and self._let_go_due(ctx):
            self._begin_let_go(ctx)
        elif self.phase == "hold" and self.regrip and self._regrip_due(ctx, mx):
            self._begin_regrip(ctx)
        if self.phase == "let_go":
            return self._let_go_tick(ctx, drv, mx)
        lift = self._lift_loop(ctx, o)
        if self.phase in ("seek", "wrap"):
            track_done = t >= drv.track.t_end - 0.05
            drv.homing = not self.touched_any                     # the measured wrist error until the first touch
            drv.homing_mask = None
            if self.phase == "seek":
                if palm >= self.palm_touch_N:
                    self._to_wrap(ctx, "palm")
                elif track_done and self.seek_d >= self.seek_max - 1e-6:
                    self._to_wrap(ctx, "seek_max")
                elif track_done:
                    self.seek_d = min(self.seek_max, self.seek_d + self.seek_mm_s * 1e-3 * dt)
            if self.phase == "wrap":
                if palm < self.palm_touch_N:                       # palm still light: press it on along its normal
                    self.press_d = min(self.press_max, self.press_d + self.press_mm_s * 1e-3 * dt)
                for d in self.digits:
                    if d in self.a_touch or d in self.missed:
                        continue
                    if d == "thumb":
                        n_f = sum(1 for f in self.a_touch if f != "thumb")
                        if self.t_thumb is None and (n_f >= self.thumb_after or t - self.t_wrap >= self.thumb_wait_s):
                            self.t_thumb = t
                        if self.t_thumb is None:
                            continue
                    if mx.get(d, 0.0) >= self.F_touch:
                        self.a_touch[d] = self.a[d]
                        ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch", digit=d, a=round(self.a[d], 3),
                                 F=round(mx[d], 2))
                        continue
                    rate = self.rate_fast if self.a[d] < 0.7 else self.rate_slow
                    if d == "thumb":
                        rate = min(rate, self.rate_thumb)
                    self.a[d] = min(self.a_max, self.a[d] + rate * dt)
                    if self.a[d] >= self.a_max:
                        self.missed.add(d)
                        ctx.mark(skill=self.name, side=s, obj=self.obj, event="missed", digit=d)
            drv.press = self.p0 + self.seek_d * self.dir_seek + self.press_d * self.n_palm + np.array([0.0, 0.0, self.pz])
            if self.phase == "wrap" and all(d in self.a_touch or d in self.missed for d in self.digits):
                drv.update(ctx)
                self._hand_targets(ctx)
                self._begin_steady_hold(ctx)
            else:
                drv.update(ctx)
                self._hand_targets(ctx)
        else:
            self._steady_hold_tick(ctx, drv, tot, mx, o)
        flag_now = self.phase == "hold" and self._flag_ok(ctx, mx, o)
        still = float(np.linalg.norm(o.vel[:3])) < 0.01 and float(np.linalg.norm(o.vel[3:])) < 0.1
        if flag_now and still:
            self.ok_since = t if self.ok_since is None else self.ok_since
        elif not flag_now:
            self.ok_since = None
        flag = self.ok_since is not None and t - self.ok_since >= self.settle_s
        ctx.blackboard[f"stabilised_{self.obj}"] = bool(flag)
        self.n += 1
        if self.n % self.log_every == 1:
            ok, viol = thumb_check(ctx, self.shape, s)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="steady", phase=self.phase, stabilised=bool(flag),
                     tilt=round(float(o.tilt_deg), 2), lift_mm=round(1e3 * lift, 1),
                     a={d: round(self.a[d], 2) for d in self.digits},
                     segs={k: round(v, 2) for k, v in mx.items()}, total=round(sum(tot.values()), 2),
                     seek_mm=round(1e3 * self.seek_d, 1), press_mm=round(1e3 * self.press_d, 1),
                     pz_mm=round(1e3 * self.pz, 1), off_R_deg=round(math.degrees(float(np.linalg.norm(self.off_R))), 2),
                     thumb_ok=ok, thumb_viol=viol)
        return Status.RUNNING

    def _regrip_due(self, ctx: SkillContext, mx: dict) -> bool:
        broken = mx.get("palm", 0.0) < 0.5 or mx.get("thumb", 0.0) < 0.5 or \
            sum(mx.get(f, 0.0) >= 0.5 for f in ("index", "middle", "ring", "little")) < self.flag_min_long
        if not broken or ctx.t - self.t_hold < 1.0:
            self.broken_since = None
            return False
        self.broken_since = getattr(self, "broken_since", None) or ctx.t
        return ctx.t - self.broken_since >= self.regrip_after_s and getattr(self, "n_regrip", 0) < self.regrip_max

    def _begin_regrip(self, ctx: SkillContext) -> None:
        from .reach import hand_link, link_pose
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.to_wrist(ctx, rebase=True)                    # wrist mode from the commanded wrist (offsets folded in)
        drv.trunk = bool(self.trunk)
        R_h = link_pose(ctx, hand_link(s))[1]
        n = -R_h[:, 2]
        self.n_palm = n / max(float(np.linalg.norm(n)), 1e-9)
        self.dir_seek = self.n_palm.copy()
        self.p0 = drv.press.copy()
        self.seek_d = self.press_d = self.pz = 0.0
        self.z_base0 = min(self.z_base0, float(ctx.scene.obj(self.obj).base[2]))
        for d in self.digits:                             # open part way (the thumb to its preshape)
            self.a[d] = 0.0 if d == "thumb" else max(0.3, self.a_touch.get(d, self.a[d]) - 0.6)
        self.a_touch, self.missed = {}, set()
        self.t0 = ctx.t                                   # the hand blends from where it is (0.25 s)
        self.q_from_regrip = commanded(ctx, self.hand_names)
        self.off_R = np.zeros(3)
        self.phase, self.t_wrap, self.t_thumb = "seek", None, None
        self.broken_since = None
        self.n_regrip = getattr(self, "n_regrip", 0) + 1
        self._efforts(ctx, closing=True)
        ctx.blackboard[f"stabilised_{self.obj}"] = False
        self.ok_since = None
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="regrip", n=self.n_regrip)

    def _let_go_due(self, ctx: SkillContext) -> bool:
        if self.release_flag and ctx.blackboard.get(self.release_flag):
            return True
        if self.release_after_s is not None:
            if ctx.blackboard.get(f"stabilised_{self.obj}"):
                self.flag_t0 = getattr(self, "flag_t0", None) or ctx.t
            return getattr(self, "flag_t0", None) is not None and ctx.t - self.flag_t0 >= self.release_after_s
        return False

    def _begin_let_go(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.integrate = False                            # the arm holds still while the hand opens
        self.phase = "let_go"
        self.t_let = ctx.t
        self.q_let0 = commanded(ctx, self.hand_names)
        self.free_since = None
        self.press_let0 = drv.press.copy()
        self.back_d = 0.0
        self.rise_d = 0.0
        self.t_free_rise = None
        ctx.blackboard[f"stabilised_{self.obj}"] = False
        for c in (f"{s}_thumb", f"{s}_index", f"{s}_middle", f"{s}_ring", f"{s}_little"):
            ctx.cmd.effort(c, 0.05)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="let_go")

    def _let_go_tick(self, ctx: SkillContext, drv, mx: dict) -> Status:
        t = ctx.t
        w = M.minjerk((t - self.t_let) / max(self.let_go_T, 1e-3))
        # the thumb as the reach arrived (swung out by thumb_open), the wrap fingers half way from the preshape to the
        # open hand (the grip sits deeper than the plan: at the preshape the little finger still touched), a passenger
        # finger kept lifted off the rim (back at its preshape the index came down onto the rim with 0.9 N)
        q_open = self.shape.at(-0.5)
        q1 = dict(self.q_from)
        for n in q1:
            f = finger_of_actuator(n)
            if f == "thumb":
                # swung out at least let_go_thumb_deg of CMC flexion from the preshape (the reach's thumb_open may be
                # smaller: with 30 deg the thumb still pressed the cup 2 s after the let-go began), MCP / IP extended
                if n.endswith("_thumb_cmc_flex"):
                    q1[n] = min(q1[n], self.q_pre[n] - math.radians(self.let_go_thumb_deg))
                elif n.endswith(("_thumb_mcp_flex", "_thumb_ip_flex")):
                    q1[n] = min(q1[n], self.q_pre[n] - 0.2)
                continue
            if not f:
                continue
            if f in self.digits and n in q_open:
                q1[n] = q_open[n]
            elif f not in self.digits:
                for suf, off in self.passenger.items():
                    if n.endswith("_" + suf):
                        q1[n] = self.q_pre.get(n, q1[n]) + float(off)
        write(ctx, {k: self.q_let0.get(k, v) + w * (v - self.q_let0.get(k, v)) for k, v in q1.items()})
        touching = any(k != "palm" and v >= 0.05 for k, v in mx.items()) or mx.get("palm", 0.0) >= 1.5
        if w >= 1.0 and touching:
            # opened but still touching (the proximal phalanges of the little / ring next to the palm, which the
            # opening cannot lift off a cup the palm rests on): back the hand off along the palm normal, slowly
            self.back_d = min(0.03, self.back_d + 0.03 * ctx.dt)
        if w >= 1.0 and not touching and self.free_since is not None and t - self.free_since >= 0.1:
            self.rise_d = min(self.let_go_rise, self.rise_d + 0.10 * ctx.dt)
        drv.press = self.press_let0 - self.back_d * self.n_palm + np.array([0.0, 0.0, self.rise_d])
        drv.update(ctx)
        if touching:
            self.free_since = None
        elif self.free_since is None:
            self.free_since = t
        if w >= 1.0 and self.free_since is not None and t - self.free_since >= 0.15 and \
                self.rise_d >= self.let_go_rise - 1e-6:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="let_go_done", dt=round(t - self.t_let, 3),
                     back_mm=round(1e3 * self.back_d, 1))
            return Status.DONE
        if t - self.t_let > self.let_go_T + 2.5:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="let_go_timeout",
                     segs={k: round(v, 2) for k, v in mx.items()})
            return Status.DONE
        return Status.RUNNING

    def _to_wrap(self, ctx: SkillContext, why: str) -> None:
        self.phase, self.t_wrap = "wrap", ctx.t
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="wrap", why=why, seek_mm=round(1e3 * self.seek_d, 1))

    def _begin_steady_hold(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.homing, drv.homing_mask = False, None
        drv.capture(ctx, self.obj)          # object mode, anchored at the commanded wrist (offsets folded in, reset)
        # the holding arm keeps only the table and own-body keep-outs: with the reach's object capsules (the bottle) and
        # the other-arm keep-out still on, the other hand bringing the bottle over the cup drove the per-tick IK to
        # move this hand away (IK residual 5 -> 26 mm in 0.25 s, palm and fingers off the cup, cup tipped 16 deg:
        # at 36.45 s); the other hand avoids this one, contacts are physics
        if self.hold_keepouts == "body":
            drv.keep_out = self._hold_keep_outs(ctx, drv)
        drv.int_mask_p = np.array([1.0, 1.0, 0.0])
        drv.int_rot = False
        drv.int_dead = (1e-3 * self.steady_dead_mm, math.radians(self.dead_deg))
        self.off_R = np.zeros(3)
        self.press_d = 0.0
        self.pz_hold0 = self.pz             # folded into the anchor: the hold's z offset is relative to it
        self.phase = "hold"
        self.t_hold = ctx.t
        self._efforts(ctx, closing=False)
        ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="hold", a_touch={k: round(v, 3) for k, v in self.a_touch.items()},
                 missed=sorted(self.missed), seek_mm=round(1e3 * self.seek_d, 1))

    def _hold_keep_outs(self, ctx: SkillContext, drv):
        try:
            ko = keep_outs(ctx, self.side, exclude=tuple(ctx.scene.names), forearm_clear=drv.forearm_clear)
        except Exception:                                    # noqa: BLE001
            return drv.keep_out
        if not ko:
            return ko
        keep = ("table", "table_hand", "body", "body_upper")
        return [k for k in ko if getattr(k, "name", "") in keep]

    def _steady_hold_tick(self, ctx: SkillContext, drv, tot: dict, mx: dict, o) -> None:
        dt = ctx.dt
        # per digit: trim the closure depth so the strongest link presses F_digit (missed digits keep seeking)
        palm = mx.get("palm", 0.0)
        light = self.F_sup0 > 0.1 and support_force_ext(ctx, self.obj) < self.support_frac * self.F_sup0
        self.light_since = (getattr(self, "light_since", None) or ctx.t) if light else None
        lifted = float(o.base[2]) - self.z_base0 > 1e-3 * self.lift_relax_mm or \
            (self.light_since is not None and ctx.t - self.light_since >= 0.3)
        self.relax_w = min(1.0, getattr(self, "relax_w", 0.0) + 2.0 * dt) if lifted else \
            max(0.0, getattr(self, "relax_w", 0.0) - 0.5 * dt)
        for d in self.digits:
            Fg = self.F_thumb if (d == "thumb" and self.F_thumb is not None) else self.F_digit
            Fg = Fg - self.relax_w * max(0.0, Fg - self.F_touch)
            if d == "thumb" and self.k_palm_thumb:
                Fg = min(max(Fg, self.F_thumb_max), Fg + self.k_palm_thumb * max(0.0, self.palm_band[0] - palm))
            F = mx.get(d, 0.0)
            if d in self.missed:
                if F >= self.F_touch:
                    self.missed.discard(d)
                    self.a_touch[d] = self.a[d]
                else:
                    self.a[d] = min(self.a_max + 1.0, self.a[d] + self.rate_slow * 0.5 * dt)
                    continue
            if F < 0.5 * self.F_touch:
                # lost (or an early, false touch: the little finger's base brushed the cup at a = 0.03 and the
                # proportional trim needed 5 s to close it): seek again at half the closing rate
                da = 0.5 * self.rate_slow * dt
            elif F > 1.6 * Fg:
                # a squeeze well over the goal (the pull-in, a push) is shed fast: at the slow trim a 4.6 N finger took
                # 3 s to come down and the cup rode up in the hand meanwhile
                da = -0.8 * (F - Fg) * dt
            else:
                da = self.k_force * (Fg - F) * dt
            lo = self.a_touch.get(d, 0.0) - 1.0
            self.a[d] = float(np.clip(self.a[d] + da, lo, self.a_max + 1.0))
        # palm kept on: a small press along the palm normal while it is light, backed off while it presses hard
        lo_b, hi_b = self.palm_band
        # the lean that matters is the one AWAY from the palm (the press tips the object that way); a lean toward the
        # palm, or sideways, does not stop the press
        n_h = self.n_palm - np.array([0.0, 0.0, float(self.n_palm[2])])
        n_h = n_h / max(float(np.linalg.norm(n_h)), 1e-9)
        tilt = math.degrees(math.asin(float(np.clip(np.asarray(o.axis, float) @ n_h, -1.0, 1.0))))
        if palm < lo_b and tilt < self.press_tilt_deg:
            self.press_d = min(self.press_max, self.press_d + self.press_mm_s * 1e-3 * dt)
        elif palm > hi_b or tilt > self.press_tilt_deg + 0.5:
            self.press_d = max(-0.004, self.press_d - self.press_mm_s * 1e-3 * dt)
        press = self.press_d * self.n_palm + np.array([0.0, 0.0, self.pz - self.pz_hold0])
        # upright: turn the hand about the object's base so its axis goes back to vertical (tilt only, no yaw)
        if self.upright:
            Ro = obj_pose(ctx, self.obj)[1]
            e = rv(level(Ro) @ Ro.T)
            n = float(np.linalg.norm(e))
            dz = math.radians(self.up_dead_deg)
            if n > dz:
                w = self.off_R + self.k_up * dt * e * (n - dz) / n
                nw = float(np.linalg.norm(w))
                mxr = math.radians(self.up_max_deg)
                self.off_R = w if nw <= mxr else w * (mxr / nw)
            else:                                              # upright enough: the correction leaks away (0.5 deg/s)
                nw = float(np.linalg.norm(self.off_R))
                if nw > 1e-9:
                    self.off_R = self.off_R * max(0.0, nw - math.radians(0.5) * dt) / nw
            p_d, _ = drv.desired_wrist(ctx.t)
            b = np.asarray(o.base, float)
            press = press + (ex(self.off_R) - np.eye(3)) @ (p_d + drv.off_p - b)
            drv.off_R = self.off_R.copy()
        drv.press = press
        drv.update(ctx)
        self._hand_targets(ctx)


# ---- recipes for steadying a standing object (opt-in: nothing above changes) --------------------------------------
# What failed in the model under test's hands: a plain Reach to
# wrap.candidates(cup, h=0.04) followed by Stabilise's default mode ("wrap") toppled the cup in both drink_water
# sessions. The configuration the drink_water chain uses (the cup phase in
# agents/adl/plans/bottle_pour.py) is: a three-finger wrap with the index lifted off the rim, the
# reach arm-only with the thumb swung out 45 deg, 2 cm higher on the approach and 8 cm of lead, stopping at the contact
# pose, then Stabilise(mode="steady"). One change for a reach that starts from the lap: the trunk may lean
# (trunk=True; the chain's arm-only reach started from the lid spot; from the lap at a cup 2 cm further the arm-only
# goal was 27 mm out of reach, "project" moved it 18 mm up and the palm never touched the cup). A step of the other
# hand with guard_trunk=True still makes this reach arm-only. The reach tracking set "R2s"
# (reach.Reach(track=...)) is
# added to the reach: the steady grip presses with the arm's wrist integral, so its anti-windup is scoped to the reach
# and grasp only (track_scope {"homing_aw": "grasp"}), never persisting into the hold.
R2S_REACH_KW = {"feasible": "project",
                "track": {"homing_aw": True, "ik_cont": 0.003, "cont_trunk": True, "cont_trunk_gain": 10},
                "track_scope": {"homing_aw": "grasp"}}
STEADY_REACH_KW = {"forearm_clear": 0.006, "approach_up": 0.02, "thumb_open_deg": 45.0, "lead": 0.08, "trunk": True}
STEADY_KW = {"mode": "steady", "passenger": {"mcp_flex": -0.5}}
# the Reach before a WrapGrasp of a standing bottle-like object (the drink_water chain's left reach: thumb swung out
# 20 deg, approach 15 mm higher; plus R2s). Measured on MuJoCo 4.0.1, harness seeds 101-110, the drink_water bottle
# from the lap: Reach(goal=wrap.candidates(bottle, h=0.06), ..., **WRAP_REACH_KW) + WrapGrasp + Lift 20/20; the plain
# Reach (no extra arguments) knocked the bottle over 20/20 at the hand-over to WrapGrasp (results/skills_lf/README.md)
WRAP_REACH_KW = dict({"thumb_open_deg": 20.0, "approach_up": 0.015}, **R2S_REACH_KW)
STEADY_AZ = {"R": (-40.0, -20.0, -60.0, 0.0), "L": (-140.0, -160.0, -120.0, 180.0)}


def steady_shape(ctx: SkillContext, side: str, obj: str, h: float = 0.06):
    """The steadying wrap of a standing cup-like object: middle, ring and little fingers round it, the index left out
    (a passenger lifted off the rim), the thumb round the body; palm height h (m) above the object's base."""
    o = ctx.scene.obj(obj)
    return ctx.hands[side].shape("wrap", radius=o.radius_at(h), obj=o, thumb="body", fingers=("middle", "ring", "little"),
                                 h=h)


def steady_reach(side: str, obj: str, shape, h: float = 0.06, az=None, standoff: float = 0.0, *, tracking: bool = True,
                 **overrides):
    """The Reach that precedes Stabilise.recipe(): straight to the contact pose of `shape` at palm height h, from the
    azimuths in `az` (deg about the object's axis from world +x; default STEADY_AZ[side], -40 first for the right hand:
    the arm reaches it without the trunk), keeping the one the arm reaches best (kin.choose); STEADY_REACH_KW, plus
    R2S_REACH_KW when `tracking`. `overrides` replace any of those Reach arguments."""
    from .reach import Reach
    azs = STEADY_AZ[side] if az is None else ((az,) if isinstance(az, (int, float)) else tuple(az))

    def goal(c, _azs=azs):
        o = c.scene.obj(obj)
        return [(float(a), shape.wrist_for(o, region=(h, float(a)), standoff=standoff)) for a in _azs]

    kw = dict(STEADY_REACH_KW, **(R2S_REACH_KW if tracking else {}))
    kw.update(overrides)
    size = kw.pop("size", None)
    if size is None:
        size = 2.0 * float(shape.radius)
    return Reach(side, goal=goal, shape=shape, size=size, obj=obj, **kw)


def _stabilise_recipe(cls, side: str, obj: str, shape, name: str = "steady", **overrides):
    """Stabilise with a named recipe's arguments; `overrides` replace any of them. Recipes: "steady" (STEADY_KW: the
    steady grip with the index as a passenger). Pair it with steady_shape() and steady_reach()."""
    recipes = {"steady": STEADY_KW}
    if name not in recipes:
        raise ValueError(f"Stabilise recipe {name!r}: one of {sorted(recipes)}")
    kw = {k: (dict(v) if isinstance(v, dict) else v) for k, v in recipes[name].items()}
    kw.update(overrides)
    return cls(side, obj, shape, **kw)


Stabilise.recipe = classmethod(_stabilise_recipe)
