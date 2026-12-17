"""Standing adaptations of the skill library: reach, grasp and home at a counter for the standing
body (body option ``stance: standing``, hoigenbench.sim.stance). Opt-in: nothing in the seated library changes; a
standing plan calls ``adapt_plan`` (or builds the classes directly). Uses only what a policy sees (info, obs, its
private kinematic model): no simulator state.

    from hoigenbench.skills import standing
    plan = standing.adapt_plan(plan, ctx)                 # every Reach / Home of the plan gets the standing behaviour
    standing.is_standing(ctx)                             # obs["extra"] carries the stance_* channels

What a standing arm needs that a seated plan does not (measured: results/standing/README.md, and the stance demo,
results/body_v3/smplx/standing/README.md section 5):

1. **Oblique wrap goals** (``tilt``). The library's wrap goals keep the hand's long axis level (a seated reach). At a
   0.86-0.92 m counter the standing forearm slopes down, and the level-hand goals are 100-190 mm out of the arm's reach
   (kinematic map, results/standing/reach_map.json). People grasp an object on a counter with the hand tilted
   fingers-down. The goal is turned about the horizontal axis through the grasp centre (the object's axis at the palm
   height), across the approach; ``tilt="auto"`` picks the smallest tilt in TILTS that the private model reaches with
   the keep-outs (the trunk inside its box when the reach uses it), else the one with the least error.
2. **A via point above the counter edge** (``via="auto"``) when the hand starts below the counter top: the hanging hand
   is 10-17 cm behind and below the edge; rising straight to the transport struck the edge (8.4 kN in the stance demo;
   pressing on it toppled the body backward).
3. **A bounded trunk** (``TRUNK_BOX_DEG``, per spinal joint): the seated plans' unbounded trunk lean bent the standing
   body ~60 deg and it fell (stance demo); here each of Spine1 / Spine2 / Chest flexes at most TRUNK_FLEX_DEG.
4. **Balance coupling** (``lean="auto"``; OFF by default since the balance study, LEAN_MAX_M): the reach's own forward shift of the body's centre of mass (arm and trunk
   at the goal posture, from the private model) is handed to the balance controller as a lean command (the ankle
   targets: dorsiflexion beyond the start target moves the controller's reference forward by h x angle; stance.py),
   ramped with the reach. Without it the controller holds the COM at its quiet reference and so moves the whole body
   back as the arm goes forward (the shoulder retreats, the reach falls short and the homing integral chases it).
   People let the centre of pressure move forward when they reach (Functional Reach: ~0.05 x height, Moriyama 2022).
   Bounded by LEAN_MAX_M: a lean command >= 60 mm overshoots into a 'step_forward' (results/standing/forces.json).
5. **Home behind the edge** (StandingHome): up, back at least HOME_BACK_M behind the counter edge, then down, even when
   the rest wrist is only a little below the top (a 0.86 m counter: the seated Home would go straight down and sweep
   the fingers across the edge); the lean command returns to its start value.

Everything here is a mixin over the library's own classes (any Reach / Home subclass keeps its behaviour), applied by
``adapt_plan`` or ``standing_class``.
"""
from __future__ import annotations

import math

import numpy as np

from . import motion as M
from .context import SIDE_LINK, Skill, SkillContext, Status
from .kin import Pose

TILTS = (0.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0)   # deg fingers-down, tried in this order (tilt="auto")
TILT_MODE = "centre"           # "centre" (the stance demo: about the horizontal axis through the grasp centre) or "palm"
TRUNK_FLEX_DEG = 5.0           # chosen: flexion box PER SPINAL JOINT (Spine1, Spine2, Chest: <= 15 deg in all) of a
                               # standing reach. Reach.TRUNK_BOX_DEG is per joint: 15 deg each let the per-tick IK bend
                               # the spine ~42 deg on the way over the counter edge and the stance was lost
                               # (step_forward, seed 2); unbounded bent the body ~60 deg (stance demo)
TRUNK_BOX_DEG = {"flex": (-1.0, TRUNK_FLEX_DEG), "rot": (-3.0, 3.0), "lat": (-1.5, 1.5)}
LEAN_MAX_M = 0.017             # chosen: the largest lean command a reach hands the balance controller. Measured
                               # (results/standing/balance.json): leans of 27-34 mm ramped with 0.6-1.2 s reaches lost
                               # the stance in 12 of 12 trunk reaches (the lean response is underdamped; forces.json: a
                               # 60 mm lean alone steps forward); 3-11 mm leans held but gained nothing (margins 2-7 mm
                               # lower). The held-out bench runs used the earlier 35 mm cap; their largest lean was 16.7 mm.
LEAN_DEFAULT = 0               # lean coupling OFF by default (no measured benefit; "auto" turns it on)
LEAN_MIN_M = 0.005             # below this no lean command is sent
VIA_BACK_M = 0.08              # the edge via: this far behind the counter edge ...
VIA_UP_M = 0.25                # ... and this far above its top (the demo's via (0.22, -0.08, 1.15) at a 0.90 m counter)
HOME_BACK_M = 0.20             # Home's retreat behind the edge (demo: from 0.08 m the fingertips came down on the counter)
HOME_NEAR_TOP_M = 0.10         # a rest wrist less than this below (or above) the top still takes the up-back-down path
ANKLES = ("R_ankle_plantar", "L_ankle_plantar")


def is_standing(ctx: SkillContext) -> bool:
    """The body stands (the standing body's obs extras are present)."""
    ex = ((ctx.obs or {}).get("extra") or {})
    return "stance_margin" in ex or "stance_lost" in ex


def edge_y(ctx: SkillContext) -> float:
    poly = (ctx.scene.constants.get("table") or {}).get("polygon")
    return float(min(p[1] for p in poly)) if poly else 0.0


def tilt_pose(P: Pose, c0, tilt_deg: float) -> Pose:
    """P turned by tilt_deg fingers-down about the horizontal axis through c0 across the approach (the axis is
    perpendicular to the horizontal line from c0 to the wrist). tilt 0 returns P unchanged."""
    if not tilt_deg:
        return Pose(np.asarray(P.p, float).copy(), np.asarray(P.R, float).copy(), dict(getattr(P, "meta", {}) or {}))
    from .reach import ex
    c0 = np.asarray(c0, float)
    dv = np.asarray(P.p, float) - c0
    dv[2] = 0.0
    n = float(np.linalg.norm(dv))
    if n < 1e-6:
        return P
    t_ = np.cross([0.0, 0.0, 1.0], dv / n)
    Rt = ex(math.radians(-float(tilt_deg)) * t_)
    meta = dict(getattr(P, "meta", {}) or {}, tilt_deg=float(tilt_deg))
    return Pose(c0 + Rt @ (np.asarray(P.p, float) - c0), Rt @ np.asarray(P.R, float), meta)


def tilt_pose_palm(P: Pose, c0, radius: float, tilt_deg: float, side: str = "R") -> Pose:
    """P turned by tilt_deg about the PALM NORMAL through the palm's contact point on a round object (axis point c0,
    radius): the hand's long axis tilts fingers-down while the palm stays where it was on the surface, an oblique wrap
    round the body (what a standing person's sloping forearm does). The palm normal is taken as the horizontal line from
    c0 to the palm centre (~6 cm distal of the wrist); the turn's sign is the one that lowers the fingers."""
    if not tilt_deg:
        return Pose(np.asarray(P.p, float).copy(), np.asarray(P.R, float).copy(), dict(getattr(P, "meta", {}) or {}))
    from .reach import ex
    R = np.asarray(P.R, float)
    p = np.asarray(P.p, float)
    f = R @ (np.array([-1.0, 0.0, 0.0]) if side == "R" else np.array([1.0, 0.0, 0.0]))
    n = (p + 0.06 * f) - np.asarray(c0, float)
    n[2] = 0.0
    nn = float(np.linalg.norm(n))
    if nn < 1e-6:
        return P
    n = n / nn
    pivot = np.asarray(c0, float) + float(radius) * n
    best = None
    for sg in (1.0, -1.0):
        Rt = ex(sg * math.radians(float(tilt_deg)) * n)
        fz = float((Rt @ f)[2])
        if best is None or fz < best[0]:
            best = (fz, Rt)
    Rt = best[1]
    meta = dict(getattr(P, "meta", {}) or {}, tilt_deg=float(tilt_deg), tilt_mode="palm")
    return Pose(pivot + Rt @ (p - pivot), Rt @ R, meta)


def grasp_centre(ctx: SkillContext, P: Pose, obj: str | None, shape=None) -> np.ndarray:
    """The point the tilt turns about: the target object's axis at the goal's palm height (Pose.meta h when the goal
    came from HandShape.wrist_for, else the wrist's height), or 8 cm along the approach from the wrist."""
    if obj:
        try:
            o = ctx.scene.obj(obj)
            ax = np.asarray(getattr(o, "axis", (0.0, 0.0, 1.0)), float)
            base = np.asarray(o.base, float)
            h = (getattr(P, "meta", None) or {}).get("h")
            if h is None:
                h = float(np.asarray(P.p, float)[2] - base[2])
            return base + ax * float(h)
        except (KeyError, AttributeError, TypeError):
            pass
    d = np.asarray(P.R, float) @ np.array([-1.0, 0.0, 0.0])
    if shape is not None and hasattr(shape, "approach_dir"):
        d = shape.approach_dir(P.R)
    return np.asarray(P.p, float) + 0.08 * d


def com_height(ctx: SkillContext) -> float:
    """The body's centre-of-mass height above the ankle joints (m), from the private model at the measured pose."""
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    m, d = kin.m, kin.d
    import mujoco
    mujoco.mj_comPos(m, d)
    hips = m.body("Hips").id
    a = 0.5 * (d.xanchor[m.joint(ANKLES[0]).id] + d.xanchor[m.joint(ANKLES[1]).id])
    return float(d.subtree_com[hips][2] - a[2])


def com_ap(kin) -> float:
    """The body's centre of mass along +y (forward: the standing subject faces +y), private model as it is now."""
    import mujoco
    mujoco.mj_comPos(kin.m, kin.d)
    return float(kin.d.subtree_com[kin.m.body("Hips").id][1])


# =====================================================================================================================
# Reach
# =====================================================================================================================
class StandingReachMixin:
    """Mixed in before a skills.reach.Reach (sub)class: oblique goals, edge via, trunk box, lean command."""
    TRUNK_BOX_DEG = TRUNK_BOX_DEG

    def standing_init(self, tilt="auto", tilts=TILTS, via="auto", lean=LEAN_DEFAULT, lean_max_m: float = LEAN_MAX_M,
                      trunk_flex_deg: float | None = None, trunk: bool | None = None, tilt_mode: str = TILT_MODE,
                      trunk_box: dict | None = None):
        """trunk: None keeps the reach's own choice; False = arm only (the claim on the trunk dropped). tilt_mode:
        "palm" (about the palm normal through the palm contact: the palm stays on the object) or "centre" (about the
        horizontal axis through the grasp centre across the approach: the stance demo). trunk_box (opt-in):
        {"flex" | "lat" | "rot": (lo, hi) deg per spinal joint, from the joint's start target} replacing those entries
        of TRUNK_BOX_DEG (after trunk_flex_deg), e.g. a side bend allowed toward the reaching hand only."""
        self.st_tilt_req, self.st_tilts, self.st_via, self.st_lean = tilt, tuple(tilts), via, lean
        self.st_tilt_mode = str(tilt_mode)
        if trunk is not None:
            self.trunk = bool(trunk)
            cl = tuple(c for c in self.claims if c != "trunk")
            self.claims = cl + (("trunk",) if self.trunk else ())
        self.st_lean_max = float(lean_max_m)
        if trunk_flex_deg is not None:
            self.TRUNK_BOX_DEG = dict(TRUNK_BOX_DEG, flex=(-1.0, float(trunk_flex_deg)))
        if trunk_box:
            bad = set(trunk_box) - {"flex", "lat", "rot"}
            if bad:
                raise ValueError(f"trunk_box: unknown keys {sorted(bad)} (flex / lat / rot)")
            self.TRUNK_BOX_DEG = dict(self.TRUNK_BOX_DEG, **{k: (float(v[0]), float(v[1])) for k, v in trunk_box.items()})
        self.st_tilt = 0.0 if tilt in (None, "auto") else float(tilt)
        self.st_lean_m = 0.0
        self.claims = tuple(c for c in self.claims if c != "legs")
        if lean not in (None, 0, 0.0, False):
            self.claims = self.claims + ("legs",)
        return self

    # goals: the base goal (one Pose or candidates) turned by the chosen tilt
    def _tilt_one(self, ctx, P, t):
        c0 = grasp_centre(ctx, P, self.obj, self.shape)
        if getattr(self, "st_tilt_mode", TILT_MODE) == "palm":
            r = 0.03
            if self.obj:
                try:
                    o = ctx.scene.obj(self.obj)
                    r = float(o.radius_at(float(c0[2] - np.asarray(o.base, float)[2])))
                except Exception:                         # noqa: BLE001
                    r = float(getattr(ctx.scene.obj(self.obj), "radius", 0.03) or 0.03)
            return tilt_pose_palm(P, c0, r, t, self.side)
        return tilt_pose(P, c0, t)

    def _tilted(self, ctx, g):
        if not self.st_tilt:
            return g
        if isinstance(g, (list, tuple)) and g and not hasattr(g, "p"):
            out = []
            for c in g:
                P = c[1] if isinstance(c, tuple) else c
                Pt = self._tilt_one(ctx, P, self.st_tilt)
                out.append((c[0], Pt) if isinstance(c, tuple) else Pt)
            return out
        return self._tilt_one(ctx, g, self.st_tilt)

    def _goal(self, ctx):
        base = self.goal
        try:
            self.goal = lambda c: self._tilted(c, base(c))
            return super()._goal(ctx)
        finally:
            self.goal = base

    def _choose_tilt(self, ctx) -> None:
        """tilt='auto': the smallest tilt whose goal the private model reaches (keep-outs, trunk box)."""
        from .reach import keep_outs, trim_under
        kin = ctx.kin
        obj = self.obj
        ko = trim_under(ctx, keep_outs(ctx, self.side, exclude=(obj,) if obj else (), forearm_clear=self.forearm_clear),
                        obj)
        g = self.goal(ctx)
        P = (g[0][1] if isinstance(g[0], tuple) else g[0]) if isinstance(g, (list, tuple)) and not hasattr(g, "p") else g
        kw = {"trunk": bool(self.trunk), "keep_out": ko}
        if self.shape is not None:
            kw["hand_q"] = self.shape.at(1.0)
        if self.trunk:
            kw["trunk_bounds"] = self._trunk_box(ctx)
            kw["trunk_mode"] = "always"
        rows, best = [], None
        for t in self.st_tilts:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            try:
                s = kin.reachable(self.side, self._tilt_one(ctx, P, t), iters=120, **kw)
            except Exception as e:                       # noqa: BLE001
                rows.append((t, None, repr(e)[:80]))
                continue
            err = s.pos_err_m * 1e3 + math.degrees(s.rot_err_rad)
            rows.append((t, round(err, 1), bool(s.ok)))
            if s.ok:
                best = (t, err)
                break
            if best is None or err < best[1]:
                best = (t, err)
        self.st_tilt = float(best[0]) if best else 0.0
        ctx.mark(skill=self.name, side=self.side, event="standing_tilt", tilt=self.st_tilt, tried=rows)

    def _plan_lean(self, ctx) -> None:
        """The lean command: the forward COM shift of the goal posture (arm + trunk solved on the private model)."""
        self.st_lean_m = 0.0
        if self.st_lean in (None, 0, 0.0, False):
            return
        kin = ctx.kin
        try:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            c0 = com_ap(kin)
            kw = {"trunk": bool(self.trunk)}
            if self.trunk:
                kw["trunk_bounds"] = self._trunk_box(ctx)
            if self.shape is not None:
                kw["hand_q"] = self.shape.at(1.0)
            kin.solve(self.side, self.G, keep_out=self._ko, iters=120, **kw)
            dc = com_ap(kin) - c0
            h = com_height(ctx)
        finally:
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
        lean = float(self.st_lean) if isinstance(self.st_lean, (int, float)) and not isinstance(self.st_lean, bool) \
            else float(np.clip(dc, 0.0, self.st_lean_max))
        self.st_lean_m = lean if abs(lean) >= LEAN_MIN_M else 0.0
        idx = ctx.cmd.index
        self.st_ank = [n for n in ANKLES if n in idx]
        self.st_ank0 = {n: float(ctx.cmd.targets[idx[n]]) for n in self.st_ank}
        self.st_dq = -self.st_lean_m / max(h, 0.5)        # dorsiflexion = negative ankle_plantar target
        ctx.mark(skill=self.name, side=self.side, event="standing_lean", com_shift_mm=round(1e3 * dc, 1),
                 lean_mm=round(1e3 * self.st_lean_m, 1), h=round(h, 3))

    def start(self, ctx) -> None:
        if self.st_tilt_req == "auto":
            self._choose_tilt(ctx)
        if self.st_via == "auto" and self.via is None:
            self.via = self._edge_via(ctx)
        elif self.st_via not in ("auto", None):
            self.via = self.st_via
        super().start(ctx)
        self.st_t0, self.st_T = float(ctx.t), float(getattr(self, "T_run", 1.0) or 1.0)
        try:
            self._plan_lean(ctx)
        except Exception as e:                           # noqa: BLE001  (no lean rather than no reach)
            self.st_lean_m = 0.0
            ctx.mark(skill=self.name, side=self.side, event="standing_lean", error=repr(e)[:120])

    def _edge_via(self, ctx):
        """A point above the counter edge, between the hand and the goal sideways, when the hand starts below the top
        (else None: no via)."""
        from .reach import hand_link, link_pose
        pm, _ = link_pose(ctx, hand_link(self.side))
        tz = float(ctx.scene.table_z)
        if pm[2] > tz + 0.03:
            return None
        g = self.goal(ctx)
        P = (g[0][1] if isinstance(g[0], tuple) else g[0]) if isinstance(g, (list, tuple)) and not hasattr(g, "p") else g
        gp = np.asarray(P.p, float)
        v = np.array([0.5 * (pm[0] + gp[0]), edge_y(ctx) - VIA_BACK_M, tz + VIA_UP_M])
        ctx.mark(skill=self.name, side=self.side, event="standing_via", via=[round(float(x), 3) for x in v])
        return v

    def step(self, ctx) -> Status:
        if self.st_lean_m:
            u = M.minjerk((ctx.t - self.st_t0) / max(self.st_T, 0.5))
            for n in self.st_ank:
                ctx.cmd.set(n, self.st_ank0[n] + u * self.st_dq)
        return super().step(ctx)


def _arm_driver(ctx, side: str):
    from .reach import ArmDriver
    return ArmDriver.of(ctx, side)


class _PacedTrack:
    """A wrist track seen through a lagging clock: at(t) is the wrapped track at t - lag (the lag grows while
    StandingHome's margin pace holds the movement); every other attribute is the wrapped track's."""

    def __init__(self, tr):
        self._tr, self.lag = tr, 0.0

    def at(self, t):
        return self._tr.at(t - self.lag)

    def __getattr__(self, k):
        if k == "_tr":
            raise AttributeError(k)
        return getattr(self._tr, k)


PACE_SOFT_M = 0.025            # chosen (= hinge.MARGIN_SOFT_M): the margin pace slows a Home below this margin ...
PACE_HARD_M = 0.012            # ... and holds it below this (= hinge.MARGIN_HARD_M)
PACE_MAX_LAG_S = 3.0           # chosen: the pace may delay a Home by at most this much in all (then it runs on)
# recipes (opt-in; measured on toilet_flush's raised lid, left hand, handle family 2.7 edge grip, act to 88 deg then
# release; official + h1-h8 + s1-s8 = 17 starts): the lid lowered and released with no failed step
# on 16/17 [0.73, 0.99], stance lost 1/17 (s7, in the reach), peak hand-lid force 6.4-7.2 N; the same plan without
# them: stance lost 10/17, hand-lid peaks 52-134 N (the homing hand struck the falling lid).
HOME_PACED_KW = {"trunk_ramp": True, "pace": "margin"}          # adapt_skill / adapt_plan home_kw
TRUNK_BOX_LEFT_REACH = {"flex": (-1.0, 12.0), "lat": (-6.0, 1.5), "rot": (-12.0, 3.0)}   # reach_kw trunk_box for a
                               # standing reach to a target ~0.45 m LEFT of the body (side bend and turn toward the left
                               # only; lat (-10, 1.5) lost the stance on 6/6 starts). A target on the right: untested.


HOME_OPTS = ("gate", "gate_timeout_s", "gate_free_N", "gate_hold_s", "withdraw", "withdraw_m", "clear", "clear_margin",
             "withdraw_max", "withdraw_blend", "v_max", "a_max", "ko_exclude", "nom_blend", "fresh_start", "T", "min_T",
             "upper_margin")


class StandingHomeMixin:
    """Mixed in before a skills.reach.Home (sub)class: up, back >= HOME_BACK_M behind the counter edge, down; the
    lean command back to its start value.

    Opt-ins (default off = the earlier path), from the toilet-lid episodes (toilet_flush, left hand):
    - trunk_ramp=True: a Home that claims the trunk returns it along a minimum-jerk ramp in step with the arm,
      instead of as a per-tick IK variable. The IK, free of its reach-time bounds, moved Spine1's side bend from -10
      to -3 deg within ~0.1 s at the Home's first ticks: the right foot unloaded (217 -> 49 N) and the stance was lost
      in 3 of the 4 runs that reached the Home (official, h3, h4, h7).
    - pace="margin": the movement (wrist track, trunk ramp, lean ramp, hand blend) advances at the rate
      clip((margin - pace_hard) / (pace_soft - pace_hard), 0, 1) of the stance monitor's margin (hinge.stance_margin;
      1 for a seated body), so it waits while the balance controller recovers; at most pace_max_lag s in all."""

    def standing_init(self, back: float = HOME_BACK_M, lean_back: bool = True, trunk_ramp: bool = False,
                      pace: str | None = None, pace_soft: float = PACE_SOFT_M, pace_hard: float = PACE_HARD_M,
                      pace_max_lag: float = PACE_MAX_LAG_S, **home_opts):
        # home_opts = reach.Home's exit opt-ins (HOME_OPTS), for homes built elsewhere (the bench protocol, a
        # family's release): adapt_plan(plan, ctx, home_kw={"gate": True, "withdraw": "up", "v_max": 0.7}).
        for k, v in home_opts.items():
            if k not in HOME_OPTS:
                raise TypeError(f"StandingHome: unknown option {k!r} (standing_init's own or one of {HOME_OPTS})")
            setattr(self, k, tuple((v,) if isinstance(v, str) else (v or ())) if k in ("clear", "ko_exclude") else v)
        if home_opts.get("gate") is not None:
            if not getattr(self, "_st_gate_T", False):
                self.timeout_s = float(self.timeout_s) + float(self.gate_timeout_s)
            self._st_gate_T = True
            self.fresh_start = self.fresh_full = True
        elif home_opts.get("fresh_start") is not None:
            self.fresh_full, self.fresh_start = home_opts["fresh_start"] == "full", bool(home_opts["fresh_start"])
        self.st_back = float(back)
        self.st_lean_back = bool(lean_back)
        if lean_back and "legs" not in self.claims:
            self.claims = tuple(self.claims) + ("legs",)
        if pace not in (None, "margin"):
            raise ValueError(f"StandingHome pace: {pace!r} (None or 'margin')")
        self.st_trunk_ramp, self.st_pace = bool(trunk_ramp), pace
        self.st_pace_soft, self.st_pace_hard, self.st_pace_max_lag = float(pace_soft), float(pace_hard), float(pace_max_lag)
        return self

    def _st_opt_ins_start(self, ctx, drv) -> None:
        """Set up trunk_ramp / pace after the movement is planned (start)."""
        self.st_tr_names, self.st_lag, self.st_ptrack, self.st_n_paced, self.st_min_scale = [], 0.0, None, 0, 1.0
        if (getattr(self, "st_trunk_ramp", False) or getattr(self, "trunk_ramp", False)) and self.trunk:
            from .kin import TRUNK
            idx = ctx.cmd.index
            names = list(ctx.info["actuator_names"])
            init = np.asarray(ctx.info["init_targets"], float)
            drv.trunk = False                              # the arm's IK runs on the trunk the ramp commands
            self.st_tr_names = [n for n in TRUNK if n in idx]
            self.st_tr0 = {n: float(ctx.cmd.targets[idx[n]]) for n in self.st_tr_names}
            self.st_tr1 = {n: float(self.q_rest.get(n, init[names.index(n)])) for n in self.st_tr_names}
        if getattr(self, "st_pace", None) and drv.track is not None:
            self.st_ptrack = drv.track = _PacedTrack(drv.track)
            self.timeout_s = float(self.timeout_s) + self.st_pace_max_lag
        if self.st_tr_names or self.st_ptrack is not None:
            ctx.mark(skill=self.name, side=self.side, event="standing_home_opt_ins", trunk_ramp=bool(self.st_tr_names),
                     pace=self.st_pace, trunk_delta_deg={n: round(math.degrees(self.st_tr1[n] - self.st_tr0[n]), 2)
                                                         for n in self.st_tr_names})

    def _st_pace_tick(self, ctx) -> None:
        """pace="margin": delay the movement by (1 - scale) dt this tick (every time the Home reads moves)."""
        if self.st_ptrack is None or ctx.t >= self.t_end:
            return
        from .hinge import stance_margin
        m = stance_margin(ctx)
        if m is None:
            return
        sc = float(np.clip((m - self.st_pace_hard) / max(self.st_pace_soft - self.st_pace_hard, 1e-6), 0.0, 1.0))
        self.st_min_scale = min(self.st_min_scale, sc)
        d = min((1.0 - sc) * float(ctx.dt), max(0.0, self.st_pace_max_lag - self.st_lag))
        if d <= 0.0:
            return
        self.st_n_paced += 1
        self.st_lag += d
        self.st_ptrack.lag = self.st_lag
        self.t0 += d
        self.st_ts += d
        self.t_end += d
        self.t_nom += d
        if self.t_expected_end is not None:
            self.t_expected_end += d

    def _start_move(self, ctx) -> None:
        # was start(). Home.start now runs (gate=None: straight here, as before; a gate: Home.start leaves the
        # arm with its owner and step() plans the movement when the gate opens). Home's opt-ins fresh_start, ko_exclude,
        # withdraw, v_max / a_max and trunk_ramp act here as in Home._start_move (all off = the earlier path).
        from .reach import (ArmDriver, Reach, commanded, ex, group_members, hand_actuators, keep_outs, rv)
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        if getattr(self, "fresh_start", False):
            drv.wrist_cmd = None
        if getattr(self, "fresh_full", False):
            drv.targets, drv.vel, drv.ik, drv.t_last = {}, {}, None, None
            drv._qs_prev, drv._vs, drv._acc = {}, {}, {}
        tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk = self.trunk
        names = list(ctx.info["actuator_names"])
        init = np.asarray(ctx.info["init_targets"], float)
        self.rest_names = [n for n in group_members(ctx.info, f"{s}_arm") + (group_members(ctx.info, "trunk") if self.trunk
                                                                               else []) if n in ctx.cmd.index]
        self.q_rest = {n: float(init[names.index(n)]) for n in self.rest_names}
        drv.q_nom = None
        ko_ex = tuple(getattr(self, "ko_exclude", ()) or ())
        ko = keep_outs(ctx, s, exclude=ko_ex) if ko_ex else keep_outs(ctx, s)
        if self.upper_margin is not None and ko:
            import dataclasses
            ko = [dataclasses.replace(k, margin=float(self.upper_margin))
                  if getattr(k, "name", "") == "body_upper" and dataclasses.is_dataclass(k) else k for k in ko]
        drv.keep_out = ko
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
        tz = float(ctx.scene.table_z)
        ey = edge_y(ctx)
        wd = self._withdraw_pts(ctx, s, p0) if getattr(self, "withdraw", None) is not None else []
        for q in wd:                                       # (as Home) withdraw first, blended into the rest
            T_w = max(0.5, M.reach_duration(float(np.linalg.norm(q - p0))) - 0.2)
            tr.add(t0, T_w, p=q, label="home_withdraw")
            t0, p0 = t0 + self.withdraw_blend * T_w, np.asarray(q, float).copy()
        if wd:
            ctx.mark(skill=self.name, side=s, event="withdraw", pts=[np.round(q, 3).tolist() for q in wd],
                     t_move=round(t0 - ctx.t, 2))
        if p0[1] > ey - 0.06 and p_rest[2] < tz + HOME_NEAR_TOP_M:
            z_clear = max(p0[2] + self.lift, tz + self.clear_z + 0.04, tz + self._tips_below(ctx, s, p0) + 0.04)
            tr.add(t0, 0.3 * T, p=np.array([p0[0], p0[1], z_clear]), label="home_up")
            lead = max(0.12, Reach._tips_lead(ctx, s, p0))
            via = np.array([p0[0] + self.side_frac * (p_rest[0] - p0[0]),
                            min(ey - self.st_back, ey - 0.03 - lead), z_clear])
            tr.add(t0 + 0.15 * T, 0.45 * T, p=via, R=ex(0.5 * rv(R_rest @ R0.T)) @ R0, label="home_back")
            self.t_end = tr.add(t0 + 0.45 * T, 0.55 * T, p=p_rest, R=R_rest, label="home_down")
            self.t_nom = t0 + 0.45 * T
        else:
            self.t_end = tr.add(t0, T, p=p_rest, R=R_rest, label="home")
            self.t_nom = t0
        self.t_expected_end = self.t_end + self.settle_T
        self.t0 = t0
        self.st_ts = ctx.t                                 # the trunk / lean ramps start here (= t0 without a withdraw)
        if getattr(self, "v_max", None) is not None or getattr(self, "a_max", None) is not None:
            self._cap_speed(ctx, drv, tr, ctx.t)
        self._tr_names, self._q_nom0 = [], None            # Home.step's own trunk ramp stays off (st_tr_names below)
        self.hand_names = hand_actuators(ctx, s)
        self.q_h0 = commanded(ctx, self.hand_names)
        hm = ctx.hands.get(s) if ctx.hands else None
        try:
            rel = hm.relaxed() if hm is not None else None
        except NotImplementedError:
            rel = None
        self.q_h1 = {n: float(rel[n]) if rel and n in rel else float(init[names.index(n)]) for n in self.hand_names}
        self.q_settle0 = None
        # the lean command back to the start targets, over the movement
        idx = ctx.cmd.index
        self.st_ank = [n for n in ANKLES if n in idx] if self.st_lean_back else []
        self.st_ank_from = {n: float(ctx.cmd.targets[idx[n]]) for n in self.st_ank}
        self.st_ank_to = {n: float(init[names.index(n)]) for n in self.st_ank}
        self._st_opt_ins_start(ctx, drv)

    def step(self, ctx) -> Status:
        if getattr(self, "_gated", False):                 # Home's gate (the previous skill still has the arm)
            if not self._gate_tick(ctx):
                return Status.RUNNING
            self._gated = False
            self._start_move(ctx)
        drv = _arm_driver(ctx, self.side)
        if self.st_ptrack is not None and drv.superseded(self) and drv.track is self.st_ptrack:
            drv.track = self.st_ptrack._tr                 # another skill took the arm: no lagging clock for it
        self._st_pace_tick(ctx)
        if self.st_tr_names and not drv.superseded(self):
            u = M.minjerk((ctx.t - self.st_ts) / max(self.t_end - self.st_ts, 1e-3))
            for n in self.st_tr_names:
                ctx.cmd.set(n, self.st_tr0[n] + u * (self.st_tr1[n] - self.st_tr0[n]))
        if self.st_ank:
            u = M.minjerk((ctx.t - self.st_ts) / max(self.t_end - self.st_ts, 0.5))
            for n in self.st_ank:
                ctx.cmd.set(n, self.st_ank_from[n] + u * (self.st_ank_to[n] - self.st_ank_from[n]))
        st = super().step(ctx)
        if st != Status.RUNNING and (self.st_n_paced or self.st_tr_names):
            ctx.mark(skill=self.name, side=self.side, event="standing_home_paced", lag_s=round(self.st_lag, 3),
                     ticks=self.st_n_paced, min_scale=round(self.st_min_scale, 3))
        return st


# =====================================================================================================================
# plan adapter
# =====================================================================================================================
_CLASSES: dict = {}


def standing_class(base):
    """The standing version of a Reach / Home (sub)class `base` (cached); its `_st_base` is `base`."""
    from .reach import Home, Reach
    base = getattr(base, "_st_base", base)
    if base not in _CLASSES:
        mix = StandingReachMixin if issubclass(base, Reach) else StandingHomeMixin if issubclass(base, Home) else None
        if mix is None:
            raise TypeError(f"{base.__name__}: not a Reach or Home")
        _CLASSES[base] = type(f"Standing{base.__name__}", (mix, base), {"_st_base": base})
    return _CLASSES[base]


def adapt_skill(skill, reach_kw: dict | None = None, home_kw: dict | None = None):
    """Give one Reach / Home instance the standing behaviour (in place; returns it). Other skills unchanged. An
    instance that is already standing is re-initialised only when options are given (the last call's options win)."""
    from .reach import Home, Reach
    if isinstance(skill, Reach):
        kw = dict(reach_kw or {})
        guard = kw.pop("guard", None)
        base = getattr(type(skill), "_st_base", type(skill))
        if guard and base is Reach:
            # power's GuardedReach (grasp/families/power.py): the target as a keep-out for the opened digits during
            # the transport (guard_m) and for the fingers in the straight-in (guard_approach_m)
            from hoigenbench.grasp.families.power import guarded_reach_class
            base = guarded_reach_class()
            g = guard if isinstance(guard, dict) else {}
            skill.guard_m = float(g.get("guard_m", 0.010))
            skill.guard_approach_m = g.get("guard_approach_m", 0.004)
        if isinstance(skill, StandingReachMixin) and not kw and not guard:
            return skill
        skill.__class__ = standing_class(base)
        return skill.standing_init(**kw)
    if isinstance(skill, Home):
        if isinstance(skill, StandingHomeMixin) and not home_kw:
            return skill
        skill.__class__ = standing_class(type(skill))
        return skill.standing_init(**(home_kw or {}))
    return skill


def adapt_plan(plan, ctx: SkillContext | None = None, reach_kw: dict | None = None, home_kw: dict | None = None):
    """Every Reach and Home step of `plan` gets the standing behaviour (in place; returns the plan). A plan for a
    seated body is returned untouched when ctx says the body is seated."""
    if ctx is not None and ctx.obs is not None and not is_standing(ctx):
        return plan
    for st in plan.steps:
        adapt_skill(st.skill, reach_kw, home_kw)
    return plan


def adapt(gs, ctx: SkillContext | None = None, reach_kw: dict | None = None):
    """The family's GraspSteps (grasp.api.GraspSteps) with the standing behaviour on its Reach steps (in place; returns
    gs). The bench's protocol adds its Home afterwards: a standing plan should also pass its final Plan through
    adapt_plan (which covers the family's steps too and is idempotent)."""
    if ctx is not None and ctx.obs is not None and not is_standing(ctx):
        return gs
    for st in list(getattr(gs, "steps", []) or []) + list(getattr(gs, "regrasp", None) or []):
        adapt_skill(st.skill, reach_kw, None)
    return gs



# =====================================================================================================================
# balance v2 helpers: lean commands, the anticipatory lean before a known hand load, and the
# squat / hip-hinge low reach. They need body option `balance: v2` (the 0.15 m COM-drop rule of v1 calls any squat a
# fall); `is_balance_v2(ctx)` tells. Evidence: results/standing/README.md section 8 and results/standing/b2/.
# =====================================================================================================================
K_ML_LEAN = 0.65               # = hoigenbench.sim.stance.K_ML_LEAN (the controller's sideways-lean rule; kept in step)


def is_balance_v2(ctx: SkillContext) -> bool:
    return int(((ctx.obs or {}).get("extra") or {}).get("stance_balance", 1)) >= 2


def lean_targets(ctx: SkillContext, ap_m: float = 0.0, ml_m: float = 0.0, base: dict | None = None) -> dict:
    """Actuator targets for a lean of ap_m forward and ml_m to the right (m, COM shift) from the start targets (or
    `base`): ankle_plantar -ap/h (balance v1 and v2: dorsiflexion beyond the start target is the fore-aft lean);
    balance v2 only: hip_abd -/+delta and ankle_inv +delta, delta = -ml / (K_ML_LEAN L_hip) (the sideways lean). h = the
    COM's height above the ankles, L_hip = the hips' (private model at the measured pose)."""
    names = list(ctx.info["actuator_names"])
    init = np.asarray(ctx.info["init_targets"], float)
    b = dict(base) if base else {}
    get = lambda n: float(b.get(n, init[names.index(n)]))
    h = com_height(ctx)
    out = {n: get(n) - float(ap_m) / max(h, 0.5) for n in ANKLES}
    if ml_m:
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        m, d = kin.m, kin.d
        a = 0.5 * (d.xanchor[m.joint(ANKLES[0]).id] + d.xanchor[m.joint(ANKLES[1]).id])
        hz = 0.5 * (d.xanchor[m.joint("R_hip_abd").id][2] + d.xanchor[m.joint("L_hip_abd").id][2])
        dl = -float(ml_m) / (K_ML_LEAN * max(float(hz - a[2]), 0.5))
        out.update({"R_hip_abd": get("R_hip_abd") + dl, "L_hip_abd": get("L_hip_abd") - dl,
                    "R_ankle_inv": get("R_ankle_inv") + dl, "L_ankle_inv": get("L_ankle_inv") + dl})
    return out


class Lean(Skill):
    """Lean the standing body: the COM ap_m forward / ml_m right of the quiet stance (balance v2's lean commands),
    minimum jerk over T; DONE after T + settle. A pre-positioning before a known hand load (the anticipatory postural
    adjustment: a lean against the coming force, finishing ~0.3 s before it; Santos, Kanekar & Aruin 2010, J Electromyogr
    Kinesiol 20:398: COP onset 306 +- 77 ms before a predictable perturbation) or a reach aid."""
    claims = ("legs",)

    def __init__(self, ap_m: float = 0.0, ml_m: float = 0.0, T: float = 0.8, settle: float = 0.3, name: str = "lean"):
        self.ap, self.ml, self.T, self.settle, self.name = float(ap_m), float(ml_m), float(T), float(settle), name

    def start(self, ctx):
        names = list(ctx.info["actuator_names"])
        self.t0 = float(ctx.t)
        tgt = lean_targets(ctx, self.ap, self.ml)
        self.q1 = tgt
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in tgt}
        self.t_expected_end = self.t0 + self.T
        ctx.mark(skill=self.name, event="lean", ap_mm=round(1e3 * self.ap, 1), ml_mm=round(1e3 * self.ml, 1))

    def step(self, ctx) -> Status:
        u = M.minjerk((ctx.t - self.t0) / max(self.T, 1e-3))
        for n in self.q1:
            ctx.cmd.set(n, self.q0[n] + u * (self.q1[n] - self.q0[n]))
        return Status.DONE if ctx.t - self.t0 >= self.T + self.settle else Status.RUNNING


# ---- a held load: the body's counter-lean (opt-in) ---------------------------------------------------------------------
LOAD_LEAN_MAX_M = 0.04         # chosen: the largest counter-lean LoadLean commands (COM shift, per axis)
LOAD_LEAN_BAND_M = (0.03, 0.01)   # chosen (load rig): the load's shift of the required COP that LoadLean
                               # leaves alone: 30 mm forward (the quiet COM is 49 mm ahead of the ankles, 53 mm from the
                               # functional base's rear edge and 97 mm from its front edge: a forward load moves the COP
                               # toward the middle, a full counter-lean cost 6-7 mm of margin in the side carry), 10 mm sideways
LOAD_LEAN_TAU_S = 0.15         # chosen: low-pass of the commanded counter-lean (no steps in the leg targets)


def stance_frame(ctx: SkillContext):
    """(anchor, fwd, rgt): the ankle joints' midpoint (world) and the stance's forward / right unit vectors (horizontal),
    private model at the measured pose. The same frame as obs["extra"]["stance_*"] (A/P, M/L from the ankle midpoint)."""
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    m, d = kin.m, kin.d
    aR, aL = d.xanchor[m.joint(ANKLES[0]).id], d.xanchor[m.joint(ANKLES[1]).id]
    rgt = np.array([aR[0] - aL[0], aR[1] - aL[1], 0.0])
    rgt /= max(float(np.linalg.norm(rgt)), 1e-9)
    return 0.5 * (aR + aL), np.cross([0.0, 0.0, 1.0], rgt), rgt


def load_shift(ctx: SkillContext, mass_kg: float, point=None, side: str = "R") -> np.ndarray:
    """Static shift (A/P, M/L; m) of the required centre of pressure when a mass hangs at `point` (world; default: the
    side's palm centre at the measured pose): m (p - c) / (M + m), c the body's centre of mass, M its mass (private
    model). What the stance monitor sees of a held load (balance v2: the required COP counts hand loads)."""
    import mujoco
    anchor, fwd, rgt = stance_frame(ctx)
    kin = ctx.kin
    m, d = kin.m, kin.d
    mujoco.mj_comPos(m, d)
    hips = m.body("Hips").id
    c, M = d.subtree_com[hips], float(m.body_subtreemass[hips])
    if point is None:
        b = m.body(SIDE_LINK[side] + "Hand").id
        point = d.xpos[b] + d.xmat[b].reshape(3, 3) @ PALM_LOCAL[side]
    r = (np.asarray(point, float) - c) * float(mass_kg) / (M + float(mass_kg))
    return np.array([float(r @ fwd), float(r @ rgt)])


def load_margin(ctx: SkillContext, mass_kg: float, point=None, side: str = "R", lean=(0.0, 0.0)) -> float:
    """Predicted static stance margin (m inside the functional base of support; < 0: a step) with a mass held at
    `point` and the body's COM moved by `lean` (A/P, M/L) from where it is now: a plan-time check of a carry via or a
    set-down pose (keep the load close: every 0.1 m of hand distance costs mass / body mass x 0.1 m)."""
    ex = (ctx.obs or {}).get("extra") or {}
    com = np.asarray(ex.get("stance_com", (COM_QUIET_AP_M, 0.0)), float)
    lo_ap, hi_ap, lo_ml, hi_ml = (float(v) for v in ex.get("stance_fbos", (-0.004, 0.146, -0.0995, 0.0995)))
    p = com + np.asarray(lean, float) + load_shift(ctx, mass_kg, point, side)
    return float(min(p[0] - lo_ap, hi_ap - p[0], p[1] - lo_ml, hi_ml - p[1]))


def trunk_box(ctx: SkillContext, box_deg: dict | None = None, install: bool = False) -> dict:
    """ABSOLUTE trunk bounds {joint: (lo, hi)} (rad) = the trunk's START targets + box_deg (default TRUNK_BOX_DEG, per
    spinal joint: flex -1..5, rot +-3, lat +-1.5 deg), for kin.solve(trunk_bounds=...). install=True also sets
    ctx.kin.solve_defaults["trunk_bounds"], so EVERY solve of the plan (knots, vias, per-tick, seeks) stays inside it.
    kin's trunk_limit_deg is relative to each solve's start and creeps over chained knots: milk_to_fridge's pick (limit
    lat 3 / rot 15) ended ~30 deg bent sideways, chest turned 26 deg, COM 70 mm off the midline and the stance lost
    with no load in the hand."""
    from .kin import TRUNK
    box = box_deg or TRUNK_BOX_DEG
    init = np.asarray(ctx.info["init_targets"], float)
    names = list(ctx.info["actuator_names"])
    out = {}
    for nm in TRUNK:
        if nm in names and nm.split("_")[-1] in box:
            lo, hi = box[nm.split("_")[-1]]
            q0 = float(init[names.index(nm)])
            out[nm] = (q0 + math.radians(lo), q0 + math.radians(hi))
    if install:
        ctx.kin.solve_defaults["trunk_bounds"] = dict(out)
    return out


COM_QUIET_AP_M = 0.048         # = hoigenbench.sim.stance.COM_AHEAD_M (the quiet stance's COM ahead of the ankles)


class LoadLean(Skill):
    """Load-aware balance of the standing body (opt-in; balance v2): while a hand takes, lifts, carries and sets down a
    KNOWN mass, the body leans against it, so that the required centre of pressure (body + load) stays where the quiet
    stance had it. A person holding a load in front shifts the pelvis back by about mass / body mass x the load's
    distance and keeps the load close; the shift starts before the load is taken (an anticipatory postural adjustment:
    Bouisset & Zattara 1987, J Biomech 20:735; Aruin & Latash 1995, Exp Brain Res 103:323) and follows the hand.

        Step("lean", standing.LoadLean(mass_kg=1.99, side="R", on="carton_closed", off="carton_released"), lane="legs")

    Each tick: lean = -gain x a(t) x (load_shift(mass at the palm, measured pose) beyond band_m: (0, 0) = the full
    counter-lean), low-passed (LOAD_LEAN_TAU_S), bounded
    by max_m per axis, sent through lean_targets (ankle_plantar: fore-aft; hip_abd + ankle_inv: sideways). a(t) rises
    0 -> 1 (minimum jerk, T) from the tick the blackboard key `on` is truthy (None: from the start) and falls back
    over T once `off` is truthy; DONE when it is back at 0 (never, without `off`: give the step a successor or let the
    plan end). `pre`: the share of the lean already taken at the start, before `on` (the anticipation; 0..1).
    `sense=True`: where the body feels a load (obs stance_ext_shift, every external force on the body), that measured
    shift replaces the model's (an unknown mass; it also answers a hand pushing on furniture). Uses obs + the private
    model only; moves nothing but the legs' own targets."""
    claims = ("legs",)

    def __init__(self, mass_kg: float, side: str = "R", on: str | None = None, off: str | None = None, T: float = 0.6,
                 gain: float = 1.0, pre: float = 0.0, max_m: float = LOAD_LEAN_MAX_M, sense: bool = False,
                 point=None, band_m=LOAD_LEAN_BAND_M, name: str = "load_lean"):
        self.band = np.asarray(band_m, float)
        self.mass, self.side, self.on, self.off, self.T = float(mass_kg), side, on, off, float(T)
        self.gain, self.pre, self.max_m, self.sense, self.point, self.name = float(gain), float(pre), float(max_m), sense, point, name

    def start(self, ctx):
        self.t_on = float(ctx.t) if self.on is None else None
        self.t_off = None
        self.t_prev = float(ctx.t)
        self.lean = np.zeros(2)
        self.peak = np.zeros(2)
        ctx.mark(skill=self.name, event="load_lean_start", mass_kg=self.mass, side=self.side)

    def _a(self, ctx) -> float:
        bb = ctx.blackboard
        if self.t_on is None and bb.get(self.on):
            self.t_on = float(ctx.t)
        if self.t_off is None and self.off is not None and bb.get(self.off):
            self.t_off = float(ctx.t)
        a = self.pre if self.t_on is None else self.pre + (1.0 - self.pre) * M.minjerk((ctx.t - self.t_on) / max(self.T, 1e-3))
        if self.t_off is not None:
            a *= 1.0 - M.minjerk((ctx.t - self.t_off) / max(self.T, 1e-3))
        return float(a)

    def step(self, ctx) -> Status:
        a = self._a(ctx)
        pt = self.point(ctx) if callable(self.point) else self.point
        sh = load_shift(ctx, self.mass, pt, self.side)
        if self.sense:
            ext = np.asarray(((ctx.obs or {}).get("extra") or {}).get("stance_ext_shift", (0.0, 0.0)), float)
            if np.isfinite(ext).all() and float(np.abs(ext).max()) > 1e-4:
                sh = ext
        # the shift left alone: forward up to band[0] (the COP moves toward the middle of the base, as in a reach),
        # sideways up to +-band[1]; the rest (and any backward shift: the rear edge is the near one) is leaned against
        free = np.array([min(max(sh[0], 0.0), self.band[0]), min(max(sh[1], -self.band[1]), self.band[1])])
        want = np.clip(-self.gain * a * (sh - free), -self.max_m, self.max_m)
        dt = max(float(ctx.t) - self.t_prev, 0.0)
        self.t_prev = float(ctx.t)
        self.lean += (1.0 - math.exp(-dt / LOAD_LEAN_TAU_S)) * (want - self.lean)
        if float(np.abs(self.lean).max()) > float(np.abs(self.peak).max()):
            self.peak = self.lean.copy()
        for n, v in lean_targets(ctx, float(self.lean[0]), float(self.lean[1])).items():
            ctx.cmd.set(n, v)
        if self.t_off is not None and ctx.t - self.t_off >= self.T + 3.0 * LOAD_LEAN_TAU_S:
            ctx.mark(skill=self.name, event="load_lean_end", peak_ap_mm=round(1e3 * float(self.peak[0]), 1),
                     peak_ml_mm=round(1e3 * float(self.peak[1]), 1))
            return Status.DONE
        return Status.RUNNING


# ---- squat / hip hinge: a whole-body posture with the feet planted and the COM over them ------------------------------
LOW_JOINTS_SYM = ("hip_flex", "knee_flex", "ankle_plantar")       # both legs alike (a symmetric squat / hinge)
LOW_SPINE = ("Spine1_flex", "Spine2_flex", "Chest_flex")
LOW_JOINTS_EXTRA = ("hip_abd", "hip_rot", "ankle_inv")            # the knees' axes are oblique (toe-out): these keep the
EXTRA_FREE_DEG = 12.0                                             # feet planted as the knees bend (chosen range)
LOW_ARM = ("shoulder_flex", "shoulder_abd", "elbow_flex")
HAM_KNEE, SLR_DEG = 3.9 / 5.1, 80.0   # = joint_limits.HAM_KNEE_COEF, SLR_ALL ([SIL] coefficient; [KEN] 80 deg)
RISE_LEAN_MM = 25.0            # chosen (balance_rigs low, z 0.35: rise margin -4.2 mm lost / 15 mm: +6.3 / 25 mm: +16.2):
                               # Rise's forward lean (COM, mm) over the second half of the rise, released over its settle
ANKLE_FREE_DEG = 1.5           # chosen: the planner lets the ankles move this much from their measured angle
W_PITCH = 0.10                 # chosen: the planner's preference for less pelvis pitch (more knee: a squat-hinge mix)
W_SPINE = 0.2                  # chosen: ... for less spinal flexion (the hips and knees do the lowering)
W_KNEE = 0.3                   # chosen: ... for the strategy's knee / hip ratio
KNEE_RATIO = {"hinge": 0.3, "mixed": 0.7, "squat": 1.1}   # chosen: knee flexion per unit of hip flexion; people lifting
                               # from the floor use stoop (hinge), squat or a semi-squat between them (freestyle)
PALM_LOCAL = {"R": np.array([-0.07, 0.0, -0.015]), "L": np.array([0.07, 0.0, -0.015])}   # palm centre in the hand link
LOW_LIMIT_MARGIN_DEG = 3.0     # chosen: planned joints stay this far inside their ranges (ankle dorsiflexion included:
                               # the model's -13.3 deg = Soucie 2011's 12.7-13.8 deg goniometric norm, limits v3)


class LowPosturePlanner:
    """Whole-body posture on the policy's private model (feet planted where they are, legs symmetric): the root's
    forward / vertical position and pitch, hip / knee / ankle flexion, the three spinal flexions and the reaching arm's
    shoulder flexion / abduction and elbow, such that both feet keep their measured pose, the centre of mass stays at
    `com_ap` ahead of the ankles (the balance controller's reference: obs extra stance_ref under v2), and the palm centre
    reaches `target` (world). One scipy least_squares (bounded); a few ms per solve."""

    def __init__(self, ctx: SkillContext, side: str = "R", mode: str | None = "mixed", clear: dict | None = None):
        import mujoco
        self.ctx, self.side = ctx, side
        # opt-in (clear, None = off): penetration of the reaching arm / hand into the body (the upper arm into the
        # chest: up to 38 mm in scrub_toilet's lid-lip plan, 120-400 N in the sim) or into scene objects (the fingers
        # into the lid / seat, 2-8 mm; the strike preceded every lid-lip stance loss) is penalised in the residual:
        # {"w": weight per m, "margin": m kept clear, "self": bool, "scene": bool}
        # opt-in keys: "self": "all" = the reaching arm / hand against EVERY other body geom (head, legs, the other
        # arm too), pairs already in contact at the start posture ignored (the resting arm on the thigh); "arm_dofs":
        # extra joints of the reaching arm freed for the plan, e.g. ("clav_elev", "clav_prot", "shoulder_rot",
        # "forearm_pron"); "spine_dofs": extra trunk joints, e.g. ("Spine1_rot", "Spine2_rot", "Chest_rot"); both are
        # appended at the end of x (the default layout is unchanged), bounded by their ranges (less the limit margin)
        # and "clav_elev_max_deg" (chosen; None = the range)
        self.clear = dict(clear) if clear else None
        self.knee_ratio = KNEE_RATIO.get(mode) if isinstance(mode, str) else mode
        kin = ctx.kin
        self.m = kin.m
        self.d = mujoco.MjData(kin.m)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        self.d.qpos[:] = self.q0
        mujoco.mj_kinematics(self.m, self.d)
        m = self.m
        self.free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and
                     m.body_rootid[m.jnt_bodyid[j]] == m.body("Hips").id][0]
        self.ra = int(m.jnt_qposadr[self.free])
        self.hips = m.body("Hips").id
        p = side
        self.names_sym = [(f"R_{j}", f"L_{j}") for j in LOW_JOINTS_SYM]
        self.names_sp = list(LOW_SPINE)
        self.names_arm = [f"{p}_{j}" for j in LOW_ARM]
        self.names_x = [(f"R_{j}", f"L_{j}") for j in LOW_JOINTS_EXTRA]   # free so the planted feet stay planted
        cl = self.clear or {}
        self.names_more = [f"{p}_{j}" for j in (cl.get("arm_dofs") or ())] + list(cl.get("spine_dofs") or ())   # opt-in
        self.i_more = 12 + len(self.names_x)
        self.qa = {n: int(m.jnt_qposadr[m.joint(n).id]) for pair in self.names_sym + self.names_x for n in pair}
        self.qa.update({n: int(m.jnt_qposadr[m.joint(n).id]) for n in self.names_sp + self.names_arm + self.names_more})
        mg = math.radians(LOW_LIMIT_MARGIN_DEG)
        self.rng = {n: (float(m.jnt_range[m.joint(n).id][0]) + mg, float(m.jnt_range[m.joint(n).id][1]) - mg)
                    for n in self.qa}
        self.feet = {}
        for s in ("Right", "Left"):
            b = m.body(f"{s}Foot").id
            self.feet[s] = (b, self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy())
        self.hand = m.body(f"{SIDE_LINK[side]}Hand").id
        ja = (m.joint(ANKLES[0]).id, m.joint(ANKLES[1]).id)
        self.ja = ja
        self.anchor = 0.5 * (self.d.xanchor[ja[0]] + self.d.xanchor[ja[1]])
        self.root_p0 = self.q0[self.ra:self.ra + 3].copy()
        self.root_q0 = self.q0[self.ra + 3:self.ra + 7].copy()
        if self.clear is not None:
            pre = SIDE_LINK[side]
            arm_b = {b for b in range(m.nbody) if m.body(b).name.startswith((pre + "Arm", pre + "ForeArm", pre + "Hand"))}
            root = int(m.body_rootid[self.hips])
            self._arm_g = np.array([int(m.geom_bodyid[g]) in arm_b for g in range(m.ngeom)])
            self._body_g = np.array([int(m.body_rootid[m.geom_bodyid[g]]) == root for g in range(m.ngeom)])
            self._trunk_g = np.array([m.body(int(m.geom_bodyid[g])).name.startswith(("Spine", "Chest"))
                                      for g in range(m.ngeom)])
            self._margin_save = m.geom_margin.copy()
            self._self_all = self.clear.get("self") == "all"
            self._base_pairs = set()
            if self._self_all:                                # pairs touching at the start are not penetrations
                m.geom_margin[:] = np.maximum(self._margin_save, 0.5 * float(self.clear.get("margin", 0.005)))
                try:
                    mujoco.mj_collision(m, self.d)
                finally:
                    m.geom_margin[:] = self._margin_save
                self._base_pairs = {(int(self.d.contact[i].geom1), int(self.d.contact[i].geom2)) for i in range(self.d.ncon)}

    # x = [dy, dz, pitch, hip, knee, ankle, s1, s2, chest, sh_flex, sh_abd, elbow]
    def x0(self) -> np.ndarray:
        q = self.q0
        return np.r_[0.0, 0.0, 0.0, [q[self.qa[a]] for a, _ in self.names_sym],
                     [q[self.qa[n]] for n in self.names_sp], [q[self.qa[n]] for n in self.names_arm],
                     [q[self.qa[a]] for a, _ in self.names_x], [q[self.qa[n]] for n in self.names_more]]

    def bounds(self):
        lo = [-0.4, -0.7, -0.3] + [self.rng[a][0] for a, _ in self.names_sym] + [self.rng[n][0] for n in self.names_sp] \
            + [self.rng[n][0] for n in self.names_arm]
        hi = [0.4, 0.05, 1.5] + [self.rng[a][1] for a, _ in self.names_sym] + [self.rng[n][1] for n in self.names_sp] \
            + [self.rng[n][1] for n in self.names_arm]
        # the ankles stay near their measured angle: balance owns them (their targets are the lean command), so a plan
        # that needs the legs to tilt would wait on the balance loop; with the shanks kept, knee flexion takes the hips
        # back and the COM stays over the feet without the ankles moving
        a0 = float(self.q0[self.qa["R_ankle_plantar"]])
        lo[5], hi[5] = a0 - math.radians(ANKLE_FREE_DEG), a0 + math.radians(ANKLE_FREE_DEG)
        for a, _ in self.names_x:
            q = float(self.q0[self.qa[a]])
            w = math.radians(EXTRA_FREE_DEG)
            lo.append(max(self.rng[a][0], q - w))
            hi.append(min(self.rng[a][1], q + w))
        for n in self.names_more:                                     # opt-in extra joints
            lo.append(self.rng[n][0])
            h = self.rng[n][1]
            if n.endswith("clav_elev") and (self.clear or {}).get("clav_elev_max_deg") is not None:
                h = max(lo[-1] + 1e-3, min(h, math.radians(float(self.clear["clav_elev_max_deg"]))))
            hi.append(h)
        # no hip extension beyond the start (a lowering never extends the hips)
        lo[3] = max(lo[3], float(self.q0[self.qa["R_hip_flex"]]) - math.radians(1.0))
        return np.array(lo), np.array(hi)

    def apply(self, x) -> None:
        import mujoco
        from scipy.spatial.transform import Rotation
        d, q = self.d, self.q0.copy()
        q[self.ra:self.ra + 3] = self.root_p0 + np.array([0.0, x[0], x[1]])
        r0 = Rotation.from_quat(np.r_[self.root_q0[1:], self.root_q0[0]])
        r = Rotation.from_rotvec([-x[2], 0.0, 0.0]) * r0          # forward pitch about the lateral (x) axis
        qq = r.as_quat()
        q[self.ra + 3:self.ra + 7] = [qq[3], qq[0], qq[1], qq[2]]
        for k, (a, b) in enumerate(self.names_sym):
            q[self.qa[a]] = q[self.qa[b]] = x[3 + k]
        for k, n in enumerate(self.names_sp):
            q[self.qa[n]] = x[6 + k]
        for k, n in enumerate(self.names_arm):
            q[self.qa[n]] = x[9 + k]
        for k, (a, b) in enumerate(self.names_x):
            q[self.qa[a]] = q[self.qa[b]] = x[12 + k]
        for k, n in enumerate(self.names_more):
            q[self.qa[n]] = x[self.i_more + k]
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def palm(self) -> np.ndarray:
        return self.d.xpos[self.hand] + self.d.xmat[self.hand].reshape(3, 3) @ PALM_LOCAL[self.side]

    def com_ap(self) -> float:
        return float(self.d.subtree_com[self.hips][1] - self.anchor[1])

    def residual(self, x, target, com_ap, w_hand=30.0, w_reg=0.05, x_nom=None):
        from scipy.spatial.transform import Rotation
        self.apply(x)
        r = []
        for s, (b, p0, R0) in self.feet.items():
            r += list(300.0 * (self.d.xpos[b] - p0))                 # the feet are planted: (near) hard
            r += list(20.0 * Rotation.from_matrix(self.d.xmat[b].reshape(3, 3) @ R0.T).as_rotvec())
        r.append(100.0 * (self.com_ap() - com_ap))
        if target is not None:
            r += list(w_hand * (self.palm() - np.asarray(target, float)))
        xn = self.x0() if x_nom is None else x_nom
        r += list(w_reg * (np.asarray(x[6:]) - xn[6:]))           # spine and arm: the least change (a natural posture)
        # hamstrings (limits v3's coupling, Kendall: straight-leg raise 80 deg): hip - 0.765 knee <= SLR - margin
        r.append(50.0 * max(0.0, x[3] - HAM_KNEE * x[4] - math.radians(SLR_DEG - LOW_LIMIT_MARGIN_DEG - 2.0)))
        r.append(W_PITCH * x[2])                                  # the least pelvis pitch: a mix of hinge and squat
        r += list(W_SPINE * (np.asarray(x[6:9]) - xn[6:9]))        # the least spinal flexion
        if self.knee_ratio is not None:                           # the strategy: knee flexion ~ ratio x hip flexion
            r.append(W_KNEE * (x[4] - self.knee_ratio * max(x[3], 0.0)))
        if self.clear is not None:                                # opt-in: two fixed entries (self, scene)
            ps, pc = self.penetration()
            w = float(self.clear.get("w", 300.0))
            r += [w * ps if self.clear.get("self", True) else 0.0, w * pc if self.clear.get("scene", True) else 0.0]
        return np.array(r)

    def penetration(self) -> tuple[float, float]:
        """clear: the summed depth (m) by which the reaching arm / hand comes within clear["margin"] of the
        trunk (self: spine / chest links) and of everything that is not the body (scene), in the posture last applied (mj_collision on the
        planner's own MjData; the geoms' margins raised to the clearance for the call only)."""
        import mujoco
        m, d = self.m, self.d
        mg = float(self.clear.get("margin", 0.005))
        m.geom_margin[:] = np.maximum(self._margin_save, 0.5 * mg)
        try:
            mujoco.mj_collision(m, d)
        finally:
            m.geom_margin[:] = self._margin_save
        ps = pc = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            a1, a2 = self._arm_g[g1], self._arm_g[g2]
            if a1 == a2:
                continue
            pen = max(0.0, mg - float(c.dist))
            other = g2 if a1 else g1
            if self._self_all:                            # every other body geom, start contacts ignored
                if self._body_g[other]:
                    if (g1, g2) not in self._base_pairs and (g2, g1) not in self._base_pairs:
                        ps += pen
                else:
                    pc += pen
                continue
            if self._trunk_g[other]:                      # self = the trunk only (an arm hangs against the thigh)
                ps += pen
            elif not self._body_g[other]:
                pc += pen
        return ps, pc

    def solve(self, target, com_ap: float, x_init=None, w_hand=30.0):
        from scipy.optimize import least_squares
        lo, hi = self.bounds()
        x0 = np.clip(self.x0() if x_init is None else np.asarray(x_init, float), lo + 1e-6, hi - 1e-6)
        sol = least_squares(self.residual, x0, bounds=(lo, hi), args=(target, com_ap, w_hand), xtol=1e-10,
                            ftol=1e-10, max_nfev=400)
        self.apply(sol.x)
        feet_err = max(float(np.linalg.norm(self.d.xpos[b] - p0)) for b, p0, _ in self.feet.values())
        return {"x": sol.x, "palm": self.palm(), "com_ap": self.com_ap(), "feet_err_m": feet_err,
                "hand_err_m": float(np.linalg.norm(self.palm() - np.asarray(target, float))) if target is not None
                else None, "targets": self.targets(sol.x), "lowest_hand_z": self.lowest_hand_z()}

    def lowest_hand_z(self) -> float:
        m = self.m
        ids = [b for b in range(m.nbody) if m.body(b).name.startswith(SIDE_LINK[self.side] + "Hand")]
        return float(min(self.d.xpos[b][2] for b in ids))

    def targets(self, x) -> dict:
        out = {}
        for k, (a, b) in enumerate(self.names_sym):
            if a.endswith("ankle_plantar"):
                continue                       # the ankles belong to the balance controller (their targets = the lean)
            out[a] = out[b] = float(x[3 + k])
        for k, n in enumerate(self.names_sp):
            out[n] = float(x[6 + k])
        for k, n in enumerate(self.names_arm):
            out[n] = float(x[9 + k])
        for k, (a, b) in enumerate(self.names_x):
            out[a] = out[b] = float(x[12 + k])
        for k, n in enumerate(self.names_more):
            out[n] = float(x[self.i_more + k])
        return out


class LowReach(Skill):
    """Squat / hip hinge so that the palm centre of `side` comes to `target` (world xyz) with the feet planted and the
    centre of mass kept over them (balance v2). Plans waypoints on the private model (LowPosturePlanner: the hand target
    moved from where the palm is to the target in `n_way` steps, each posture with the COM at the controller's
    reference), then moves hips, knees, spine and arm through them in one minimum-jerk sweep (no stop between waypoints);
    the ankle targets stay (balance owns the ankles; their targets are the lean command). DONE `settle` s after the
    sweep; the path is left on the blackboard (low_reach_path) for Rise. T: the sweep's duration (default from the
    palm's travel: 1.6 s + 1.5 s/m, chosen; a person's self-paced squat descent takes ~1.5-2.5 s, not sourced)."""

    def __init__(self, side: str = "R", target=None, T: float | None = None, n_way: int = 10, settle: float = 0.6,
                 com_ap: float | None = None, other_arm: bool = True, correct: bool = True,
                 name: str = "low_reach", corr_iters: int = 1, corr_clip: float = 0.15, corr_period: float = 0.5,
                 corr_mode: str = "joint", corr_gain: float = 1.0, corr_shift_max: float = 0.15,
                 plan_clear: dict | None = None):
        self.side, self.target, self.T, self.n_way, self.settle = side, target, T, int(n_way), float(settle)
        self.plan_clear = plan_clear              # opt-in: LowPosturePlanner's clear (None = the plain planner)
        self.com_ap_req, self.other_arm, self.name = com_ap, bool(other_arm), name
        self.correct, self._corr, self._stored = bool(correct), None, False
        # opt-in (corr_iters > 1): the measured-posture correction repeated corr_iters times, corr_period s apart,
        # each added to the last (an integral on the sag the servos leave; one capped step stopped 5-12 cm short on
        # scrub_toilet's low targets, tasks/scrub_toilet/source/feasibility.md s.1); corr_clip caps each step (rad).
        # Defaults: one step.
        self.corr_iters, self.corr_clip, self.corr_period = max(int(corr_iters), 1), float(corr_clip), float(corr_period)
        # corr_mode "palm" (with corr_iters > 1): each step moves the planner's target by corr_gain x the MEASURED palm
        # error (at most corr_shift_max m in all) and re-solves warm-started from the sweep's final posture (the joint
        # mode's re-plan from the measured pose wanders in the redundant posture: scrub_far's knees / elbow flipped sign)
        self.corr_mode, self.corr_gain, self.corr_shift_max = str(corr_mode), float(corr_gain), float(corr_shift_max)
        self.claims = ("legs", "trunk", f"{side}_arm") + ((f"{'L' if side == 'R' else 'R'}_arm",) if other_arm else ())

    def start(self, ctx):
        ex = (ctx.obs or {}).get("extra") or {}
        pl = LowPosturePlanner(ctx, self.side, getattr(self, "mode", "mixed"), clear=getattr(self, "plan_clear", None))
        ref = ex.get("stance_ref")
        com_ap = float(self.com_ap_req) if self.com_ap_req is not None else \
            (float(ref[0]) if ref is not None else pl.com_ap())
        p0 = pl.palm().copy()
        tgt = np.asarray(self.target, float)
        x = pl.x0()
        self.path, self.info_rows = [], []
        for k in range(1, self.n_way + 1):
            s = k / self.n_way
            r = pl.solve(p0 + s * (tgt - p0), com_ap, x_init=x)
            x = r["x"]
            self._x_final = x
            self.path.append(r["targets"])
            self.info_rows.append({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items()
                                   if k_ in ("com_ap", "feet_err_m", "hand_err_m", "lowest_hand_z")})
        names = set(self.path[0])
        if self.other_arm:                       # the free arm comes forward with the reaching one (counterweight)
            o = "L" if self.side == "R" else "R"
            for q in self.path:
                q[f"{o}_shoulder_flex"] = q[f"{self.side}_shoulder_flex"]
                q[f"{o}_elbow_flex"] = q[f"{self.side}_elbow_flex"]
            names |= {f"{o}_shoulder_flex", f"{o}_elbow_flex"}
        self.q_start = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in names}
        self.path = [self.q_start] + self.path
        dist = float(np.linalg.norm(tgt - p0))
        self.T_run = float(self.T) if self.T else 1.6 + 1.5 * dist
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T_run
        self.final = self.info_rows[-1]
        ctx.blackboard["low_reach_path"] = self.path
        ctx.blackboard["low_reach_T"] = self.T_run
        self._s = None
        ctx.mark(skill=self.name, event="low_reach_plan", com_ap=round(com_ap, 4), target=tgt.round(3).tolist(),
                 palm0=p0.round(3).tolist(), rows=self.info_rows, T=round(self.T_run, 2))

    def _q(self, u: float) -> dict:
        """The posture at progress u in [0, 1] along the path, by joint-space arc length (a uniform pace through
        unevenly spaced waypoints: the first lowering step moves the hips far more than the last)."""
        if getattr(self, "_s", None) is None or len(self._s) != len(self.path):
            keys = list(self.path[0])
            P = np.array([[q[k] for k in keys] for q in self.path])
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            self._s = np.r_[0.0, np.cumsum(seg)] / max(float(seg.sum()), 1e-9)
        n = len(self.path) - 1
        f = float(np.clip(u, 0.0, 1.0))
        i = int(np.clip(np.searchsorted(self._s, f, side="right") - 1, 0, n - 1))
        a = (f - self._s[i]) / max(self._s[i + 1] - self._s[i], 1e-9)
        a = float(np.clip(a, 0.0, 1.0))
        return {k: (1 - a) * self.path[i][k] + a * self.path[i + 1][k] for k in self.path[0]}

    def step(self, ctx) -> Status:
        if self.corr_iters > 1:
            return self._step_iter(ctx)
        u = M.minjerk((ctx.t - self.t0) / self.T_run)
        q = self._q(u)
        if self.target is not None and self.correct and ctx.t - self.t0 >= self.T_run:
            if self._corr is None:
                self._corr = self._correction(ctx, q)
            w = M.minjerk((ctx.t - self.t0 - self.T_run) / max(self.settle, 0.3))
            q = {k: v + w * self._corr.get(k, 0.0) for k, v in q.items()}
            if ctx.t - self.t0 >= self.T_run + self.settle and not self._stored:
                ctx.blackboard["low_reach_path"] = self.path[:-1] + [q]       # Rise starts from the corrected posture
                self._stored = True
        for k, v in q.items():
            ctx.cmd.set(k, v)
        return Status.DONE if ctx.t - self.t0 >= self.T_run + self.settle else Status.RUNNING

    def _step_iter(self, ctx) -> Status:
        """corr_iters > 1: the sweep, then corr_iters corrections from the measured posture, corr_period s apart;
        each new step blends in over the period (minimum jerk), added to the sum of the earlier ones. DONE settle s
        after the last."""
        u = M.minjerk((ctx.t - self.t0) / self.T_run)
        q = self._q(u)
        te = ctx.t - self.t0 - self.T_run
        t_done = (self.corr_iters - 1) * self.corr_period + max(self.settle, 0.3)
        if self.target is not None and self.correct and te >= 0:
            k = min(int(te // self.corr_period), self.corr_iters - 1)
            if self._corr is None:
                self._corr, self._corr_k, self._corr_sum = [], -1, {}
            while self._corr_k < k:                       # a new step: measured from the posture reached so far
                self._corr_k += 1
                prev = {n: self._corr_sum.get(n, 0.0) for n in q}
                qc = {n: q[n] + prev[n] for n in q}
                d = self._correction_palm(ctx, qc) if self.corr_mode == "palm" else self._correction(ctx, qc)
                self._corr.append(d)
                self._corr_sum = {n: prev.get(n, 0.0) + d.get(n, 0.0) for n in set(prev) | set(d)}
            last = self._corr[-1]
            w = M.minjerk((te - self._corr_k * self.corr_period) / (self.corr_period if self._corr_k < self.corr_iters - 1
                                                                    else max(self.settle, 0.3)))
            q = {n: v + self._corr_sum.get(n, 0.0) - (1.0 - w) * last.get(n, 0.0) for n, v in q.items()}
            if te >= t_done and not self._stored:
                ctx.blackboard["low_reach_path"] = self.path[:-1] + [q]       # Rise starts from the corrected posture
                self._stored = True
        for k_, v in q.items():
            ctx.cmd.set(k_, v)
        return Status.DONE if te >= t_done else Status.RUNNING

    def _correction_palm(self, ctx, q_cmd: dict) -> dict:
        """corr_mode "palm": the planner's target moved by corr_gain x (target - measured palm), re-solved from
        the sweep's final posture; returns the change from the current command (each joint capped at corr_clip)."""
        try:
            pl = LowPosturePlanner(ctx, self.side, getattr(self, "mode", "mixed"), clear=getattr(self, "plan_clear", None))
            ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
            com_ap = float(self.com_ap_req) if self.com_ap_req is not None else \
                (float(ref[0]) if ref is not None else pl.com_ap())
            tgt = np.asarray(self.target, float)
            e = tgt - pl.palm()
            prev = getattr(self, "_tgt_k", None)
            tk = (tgt if prev is None else prev) + self.corr_gain * e
            sh = tk - tgt
            n_sh = float(np.linalg.norm(sh))
            if n_sh > self.corr_shift_max:
                tk = tgt + sh * (self.corr_shift_max / n_sh)
            self._tgt_k = tk
            xi = np.array(self._x_final, float)
            xi[:3] = 0.0                                      # root deltas are relative to the measured root
            r = pl.solve(tk, com_ap, x_init=xi)
            dq = {n: float(np.clip(r["targets"][n] - q_cmd[n], -self.corr_clip, self.corr_clip))
                  for n in r["targets"] if n in q_cmd}
            ctx.mark(skill=self.name, event="low_reach_correct", palm_err_mm=round(1e3 * float(np.linalg.norm(e)), 1),
                     shift_mm=round(1e3 * float(np.linalg.norm(tk - tgt)), 1),
                     dq_deg={k: round(math.degrees(v), 1) for k, v in dq.items() if abs(v) > 0.01})
            return dq
        except Exception as ex_:                                # noqa: BLE001 (no correction rather than no reach)
            ctx.mark(skill=self.name, event="low_reach_correct", error=repr(ex_)[:120])
            return {}

    def _correction(self, ctx, q_cmd: dict) -> dict:
        """One correction from the MEASURED posture (the servos sag under the body's weight: the palm stopped ~4 cm
        short in the first runs): re-plan from the measured pose and add the planned change to the commanded targets."""
        try:
            pl = LowPosturePlanner(ctx, self.side, getattr(self, "mode", "hinge"), clear=getattr(self, "plan_clear", None))
            ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
            com_ap = float(self.com_ap_req) if self.com_ap_req is not None else \
                (float(ref[0]) if ref is not None else pl.com_ap())
            r = pl.solve(np.asarray(self.target, float), com_ap)
            meas = {n: float(pl.q0[pl.qa[n]]) for n in r["targets"]}
            clip = float(getattr(self, "corr_clip", 0.15))
            dq = {n: float(np.clip(r["targets"][n] - meas[n], -clip, clip)) for n in r["targets"] if n in q_cmd}
            ctx.mark(skill=self.name, event="low_reach_correct", palm_err_mm=round(1e3 * float(np.linalg.norm(
                pl.palm() - np.asarray(self.target, float))), 1) if getattr(self, "corr_iters", 1) > 1 else None,
                     dq_deg={k: round(math.degrees(v), 1) for k, v in dq.items() if abs(v) > 0.01})
            return dq
        except Exception as e:                                  # noqa: BLE001 (no correction rather than no reach)
            ctx.mark(skill=self.name, event="low_reach_correct", error=repr(e)[:120])
            return {}


class Rise(LowReach):
    """Back up along the last LowReach's path (blackboard low_reach_path), reversed, in one minimum-jerk sweep."""

    def __init__(self, side: str = "R", T: float | None = None, settle: float = 0.6, other_arm: bool = True,
                 lean_mm: float = RISE_LEAN_MM, name: str = "rise"):
        super().__init__(side, None, T, 1, settle, None, other_arm, False, name)
        self.lean_mm = float(lean_mm)
        if self.lean_mm:
            self.claims = tuple(self.claims)          # "legs" is already claimed (the ankle targets = the lean)

    def step(self, ctx) -> Status:
        st = super().step(ctx)
        if self.lean_mm:
            # a forward lean over the second half of the rise, back to none over the settle (the trunk's extension at
            # the end of the rise swings the COM back: measured 'step_back' at -4 mm margins without it)
            u = (ctx.t - self.t0) / self.T_run
            w = M.minjerk((u - 0.4) / 0.5) * (1.0 - M.minjerk((ctx.t - self.t0 - self.T_run) / max(self.settle, 0.3)))
            for n in ANKLES:
                ctx.cmd.set(n, self.ank0[n] - w * 1e-3 * self.lean_mm / max(self.h, 0.5))
        return st

    def start(self, ctx):
        self._start_rise(ctx)
        self.ank0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ANKLES}
        self.h = com_height(ctx) if self.lean_mm else 0.9

    def _start_rise(self, ctx):
        path = ctx.blackboard.get("low_reach_path")
        if not path:
            raise RuntimeError("Rise needs a LowReach before it")
        cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in path[0]}
        self.path = [cur] + list(reversed(path[:-1]))
        self._s = None
        self.T_run = float(self.T) if self.T else float(ctx.blackboard.get("low_reach_T", 2.5)) + 0.3
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T_run
