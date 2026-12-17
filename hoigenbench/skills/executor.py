"""Plan executor: steps in lanes, contact-event transitions, failure recovery, compiled into Policy.act at 60 Hz.

    plan = Plan(
        Step("L_reach", Reach("L", goal=...), lane="L"),
        Step("L_grasp", WrapGrasp("L", "bottle", hs_bottle), lane="L", after="L_reach", overlap_s=0.15),
        Step("L_hold",  Hold("L", "bottle", hs_bottle, mass_kg=0.36), lane="L_hand", after="L_grasp", until=Flag("done")),
        Step("R_reach", Reach("R", goal=...), lane="R", after=None, when=events.lifted("bottle")),
        ...,
        Step("R_unscrew", TwistStrokes(...), lane="R", after="R_pinch", on_fail=Retry("R_reach_cap", max=2)),
    )
    ex = PlanExecutor(info, plan)                  # builds SkillContext (scene, kin, hands), the Command buffers
    action = ex.tick(obs)                          # every control tick; None when the plan is finished

Semantics
* Lanes run concurrently (one per arm: "L", "R", plus "L_hand" / "R_hand" for holds that overlap transports, and
  "trunk"). Within a lane steps run in order; `after` names the step whose DONE starts this one; `overlap_s` starts
  it that long before the previous one's expected end (coarticulation: the hand-over is cross-faded by
  motion.Blender over the overlap); `when` is an extra predicate that must hold (sync between lanes, e.g. "the
  bottle is presented" before the cap pinch).
* A step ends on its skill's DONE, or on `until(ctx)` (a predicate), or FAILED (skill, or `timeout_s`).
* Recovery: `on_fail` is Retry(step_name, max), Skip(), or Abort(); a retry re-activates the named earlier step and
  the steps after it in that lane. Each failure is logged with the skill's note.
* Every tick: ctx.obs <- obs; scene.update; active skills step in lane order; the executor merges their writes into
  one Command (claims checked), applies the Blender, and returns the action dict. Idle actuators keep their last
  command; idle hands relax (HandModel.relaxed at low effort); idle arms keep their pose at stiffness 1.0.
* Bimanual trunk rule: a step with `guard_trunk` (the hand holding the bottle for the other hand's
  unscrew, or holding an open container) forbids trunk motion to the other lanes while it is active: a step that
  claims the trunk is started without it (its `trunk` attribute set False, the claim dropped, logged "trunk_guard"),
  and one already moving the trunk when the guard starts is switched to arm-only the same way. Evidence: a trunk
  motion of the stroke skill dropped the held bottle 6 cm and broke the pinch; the right hand's
  trunk-assisted cup reach swung Spine1 13 -> -4.5 -> +37 deg in 1.3 s and spilled 2.7 % before any pour.
  "Unless shown safe": a skill that co-solves the holding arm (Kin.solve keep_other) may be exempted by the plan
  (guard predicate False) once a harness shows the held object does not move.
* Logging: ctx.log collects (t, step, status, notes); the policy adapter writes it to the run folder for offline
  analysis next to the rubric's events.
The executor never touches the simulator; it only sees obs.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .context import GRIPS, STIFF, Command, Predicate, Skill, SkillContext, Status


@dataclass
class Retry:
    step: str
    max: int = 1
    then: object = None                        # what happens once `max` retries are used up. None (the
                                               # default, as before) ends the plan; Skip() marks the step skipped and
                                               # the chain goes on (its successors start as after a done step)


@dataclass
class Skip:
    pass


@dataclass
class Abort:
    pass


@dataclass
class Step:
    name: str
    skill: Skill
    lane: str
    after: str | None = None
    when: Predicate | None = None
    until: Predicate | None = None
    overlap_s: float = 0.0
    on_fail: object = field(default_factory=Abort)
    timeout_s: float | None = None             # overrides the skill's
    guard_trunk: object = False                # bool or Predicate: while this step is active (and the predicate holds),
                                               # steps in OTHER lanes may not move the trunk (bimanual rule, below)
    skip_if: Predicate | None = None           # a PENDING step whose skip_if holds is marked "skipped" without
                                               # running (its successors then start as after a done step)
    expect: Predicate | None = None            # the step's OUTCOME, read from obs when the step would end
                                               # DONE (skill DONE or `until`). If it does not hold the step FAILS with
                                               # note "expect" and `on_fail` runs (Retry re-plans from the observed
                                               # state when the goals are callables). None (default): no check, as before


@dataclass
class Plan:
    steps: list[Step]

    def __init__(self, *steps: Step):
        self.steps = list(steps)
        names = [s.name for s in steps]
        assert len(set(names)) == len(names), "duplicate step names"

    def by_name(self, name: str) -> Step:
        return next(s for s in self.steps if s.name == name)

    def lanes(self) -> list[str]:
        return list(dict.fromkeys(s.lane for s in self.steps))


IDLE_ARM_STIFF = float(os.environ.get("HGB_ADL_IDLE_STIFF", 0.5))   # (env: dev comparisons only)
                                              # an arm no step claims, its hand resting in the lap (below the table top),
                                              # rests at this stiffness (None: keep 1.0). Round 2: at 1.0 the idle right
                                              # arm kept its joint angles while the left reach leaned the trunk, so the
                                              # right hand slid 4-13 cm/s on the thigh and the rubric took that as the
                                              # right reach's onset (M6 / M7 windows from 1.1 s instead of 5.4 s)
IDLE_HOLD = os.environ.get("HGB_ADL_IDLE_HOLD", "0") == "1"   # the idle lap wrist held still in world while the trunk
                                              # moves (OFF: it delayed the left grasp's E3 2.7 -> 5.3 s, one run)
CLAIM_WAIT_S = 0.5                            # a ready step waits this long for a clashing step to finish before failing
RELAX_GRACE_S = 0.25                          # an unclaimed hand keeps its last command this long before relaxing


@dataclass
class StepState:
    status: str = "pending"                    # pending | active | done | failed | skipped
    t_start: float | None = None
    t_end: float | None = None
    retries: int = 0
    t_wait: float | None = None                # since when it has been waiting for claimed actuators


class PlanExecutor:
    def __init__(self, info: dict, plan: Plan, *, build_layers: bool = True, ctx: SkillContext | None = None):
        self.info, self.plan = info, plan
        self.ctx = ctx or SkillContext(info=info, dt=1.0 / float(info.get("control_hz", 60)))
        if build_layers and ctx is None:
            self._build_layers()
        nu = len(info["actuator_names"])
        self.ctx.cmd = Command(targets=np.asarray(info["init_targets"], float).copy(), stiffness=np.ones(len(STIFF)),
                               grip=np.ones(len(GRIPS)), index={n: i for i, n in enumerate(info["actuator_names"])})
        assert self.ctx.cmd.targets.shape == (nu,)
        self.state = {s.name: StepState() for s in plan.steps}
        self.finished = False
        from .motion import Blender
        self.ctx.blender = Blender()
        self._relaxed: dict[str, dict] = {}
        self._hand_free_since: dict[str, float] = {}

    def _build_layers(self) -> None:
        from .scene import SceneModel
        from .kin import Kin
        from .hand import HandModel
        self.ctx.scene = SceneModel(self.info)
        self.ctx.kin = Kin(self.info)
        self.ctx.hands = {s: HandModel(self.info, s) for s in ("L", "R")}

    # -- scheduling --------------------------------------------------------------------------------------------
    def _ready(self, step: Step) -> bool:
        st = self.state[step.name]
        if st.status != "pending":
            return False
        if step.after is not None:
            prev = self.state[step.after]
            if prev.status == "active" and step.overlap_s > 0 and self._expected_end(step.after) is not None:
                if self.ctx.t < self._expected_end(step.after) - step.overlap_s:
                    return False
            elif prev.status not in ("done", "skipped"):
                return False
        if any(self.state[s.name].status == "active" and s.lane == step.lane and s.name != step.after
               for s in self.plan.steps):
            return False
        return step.when is None or bool(step.when(self.ctx))

    def _expected_end(self, name: str) -> float | None:
        sk = self.plan.by_name(name).skill
        return getattr(sk, "t_expected_end", None)

    def _claims_free(self, step: Step) -> str | None:
        """The name of an active step (not the one this step overlaps) that claims one of this step's groups."""
        for s in self.plan.steps:
            if s.name == step.name or self.state[s.name].status != "active" or s.name == step.after:
                continue
            if set(s.skill.claims) & set(step.skill.claims):
                return s.name
        return None

    def _guarding(self, lane: str) -> str | None:
        """The name of an active step of the OTHER side (lanes "L" / "L_hand" are one side) whose trunk guard holds
        now: the holding side's own skills (its pour) may still lean."""
        side = lane.split("_")[0]
        for s in self.plan.steps:
            if s.lane.split("_")[0] == side or self.state[s.name].status != "active" or not s.guard_trunk:
                continue
            g = s.guard_trunk
            try:
                on = bool(g(self.ctx)) if callable(g) else bool(g)
            except Exception:
                on = True
            if on:
                return s.name
        return None

    def _strip_trunk(self, step: Step, by: str) -> None:
        sk = step.skill
        if "trunk" not in sk.claims and not getattr(sk, "trunk", False):
            return
        sk.claims = tuple(c for c in sk.claims if c != "trunk")
        if hasattr(sk, "trunk"):
            sk.trunk = False
        try:                                       # an arm driver this skill already set up
            from .reach import ArmDriver
            for side in ("L", "R"):
                drv = self.ctx.blackboard.get(f"arm_{side}")
                if drv is not None and drv.owner is sk:
                    drv.trunk = False
        except Exception:
            pass
        self.ctx.mark(step=step.name, event="trunk_guard", by=by)

    def _apply_trunk_guard(self) -> None:
        for s in self.plan.steps:
            if self.state[s.name].status == "active" and ("trunk" in s.skill.claims or getattr(s.skill, "trunk", False) is True):
                g = self._guarding(s.lane)
                if g is not None:
                    self._strip_trunk(s, g)

    def _activate(self, step: Step) -> None:
        st = self.state[step.name]
        g = self._guarding(step.lane)
        if g is not None:
            self._strip_trunk(step, g)
        clash = self._claims_free(step)
        if clash is not None:
            if st.t_wait is None:
                st.t_wait = self.ctx.t
            if self.ctx.t - st.t_wait < CLAIM_WAIT_S:
                return                                 # the holder may finish within the grace period
            st.status, st.t_start = "active", self.ctx.t
            self._fail(step, f"claims {sorted(set(step.skill.claims) & set(self.plan.by_name(clash).skill.claims))} held by {clash} for {CLAIM_WAIT_S} s")
            return
        st.status, st.t_start = "active", self.ctx.t
        if step.after is not None and step.overlap_s > 0:
            self.ctx.blender.fade(self._claimed_actuators(step.skill), self.ctx.t, step.overlap_s)
        try:
            step.skill.start(self.ctx)
        except Exception as e:
            self._fail(step, f"start exception: {e!r}")
            return
        self.ctx.mark(step=step.name, event="start", expected_end=getattr(step.skill, "t_expected_end", None))

    def _claimed_actuators(self, skill: Skill) -> list[str]:
        sg = self.info.get("stiffness_groups", {}) or {}
        members = sg.get("members", {})
        if isinstance(members, list):                  # env.py publishes a list in `names` order
            members = dict(zip(sg.get("names", []), members))
        out = []
        for g in skill.claims:
            out += list(members.get(g, []))
        return out

    def _finish(self, step: Step, status: str, note: str = "") -> None:
        st = self.state[step.name]
        st.status, st.t_end = status, self.ctx.t
        step.skill.stop(self.ctx)
        self.ctx.mark(step=step.name, event=status, note=note)

    def _fail(self, step: Step, note: str) -> None:
        self._finish(step, "failed", note)
        r = step.on_fail
        if isinstance(r, Skip):
            self.state[step.name].status = "skipped"
        elif isinstance(r, Retry):
            st = self.state[step.name]
            if st.retries < r.max:
                st.retries += 1
                lane_steps = [s for s in self.plan.steps if s.lane == step.lane]
                i0 = lane_steps.index(self.plan.by_name(r.step))
                for s in lane_steps[i0:]:
                    if s.name == step.name or self.state[s.name].status in ("done", "failed"):
                        self.state[s.name] = StepState(retries=self.state[s.name].retries)
            elif isinstance(r.then, Skip):       # retries used up, the plan goes on without this step
                self.state[step.name].status = "skipped"
                self.ctx.mark(step=step.name, event="skipped", note="retries used up")
            else:
                self.finished = True
        else:
            self.finished = True

    def _expect_ok(self, step: Step) -> bool:
        """Step.expect: True when there is none or it holds on the current obs (an exception counts as held:
        a broken check must not fail a step that worked)."""
        if step.expect is None:
            return True
        try:
            return bool(step.expect(self.ctx))
        except Exception as e:
            self.ctx.mark(step=step.name, event="expect_error", note=repr(e))
            return True

    # -- the tick ----------------------------------------------------------------------------------------------
    # opt-in (0 = off, nothing changes): HGB_TRUNK_COMP=1 (or a plan setting
    # PlanExecutor.TRUNK_COMP = 1.0 before the run). Each tick, after the skills wrote their targets, the arm joints of
    # every arm a step claims get reach.trunk_ff_offsets (gain TRUNK_COMP): the wrist stays where the commanded posture
    # puts it although the trunk joints sag off their targets (0.1-0.4 deg each = 6 mm at the hand, 11-13 mm under
    # load, the arm-tracking census). It covers joint-space skills (JointPath, JointHome, pickplace knots) as well as the
    # ArmDriver (an arm whose driver runs its own trunk_ff this tick is left alone). The offsets are taken out of
    # ctx.cmd.targets again before the skills step, so no skill reads them back; blended in / out over TRUNK_COMP_RAMP s
    TRUNK_COMP = float(os.environ.get("HGB_TRUNK_COMP", "0") or 0.0)
    TRUNK_COMP_RAMP = 0.2

    def _trunk_comp_pre(self) -> None:
        for side, dq in (self.__dict__.get("_tc_dq") or {}).items():
            for k, v in dq.items():
                i = self.ctx.cmd.index.get(k)
                if i is not None:
                    self.ctx.cmd.targets[i] -= v

    def _trunk_comp_post(self) -> None:
        from .reach import ArmDriver, trunk_ff_offsets
        ctx = self.ctx
        store = self.__dict__.setdefault("_tc_dq", {})
        ramp = self.__dict__.setdefault("_tc_r", {})
        if ctx.obs is None or ctx.kin is None:
            store.clear()
            return
        active = {g for s in self.plan.steps if self.state[s.name].status == "active" for g in s.skill.claims}
        rng = ctx.info.get("actuator_ranges")
        for side in ("L", "R"):
            drv = ctx.blackboard.get(f"arm_{side}")
            own = (drv is not None and drv.trunk_ff and drv.t_last is not None and abs(drv.t_last - ctx.t) < 1e-9)
            on = f"{side}_arm" in active and not own
            r0 = ramp.get(side, 0.0)
            step = ctx.dt / max(float(self.TRUNK_COMP_RAMP), ctx.dt)
            goal = 0.0
            if on:
                goal = 1.0
                if drv is not None and drv.t_last is not None and abs(drv.t_last - ctx.t) < 1e-9:
                    goal = drv.ff_gate()             # the arm's driver ran this tick: off where its IK cannot reach
            r = r0 + min(step, max(-step, goal - r0))
            ramp[side] = r
            if r <= 0.0:
                store.pop(side, None)
                continue
            if on:
                dq = trunk_ff_offsets(ctx, side, None, gain=float(self.TRUNK_COMP))
                dq = {k: r * v for k, v in dq.items()}
            else:
                dq = {k: (r / r0) * v for k, v in (store.get(side) or {}).items()} if r0 > 1e-9 else {}
            out = {}
            for k, v in dq.items():
                i = ctx.cmd.index.get(k)
                if i is None:
                    continue
                q = float(ctx.cmd.targets[i])
                q1 = q + v
                if rng is not None:
                    q1 = min(max(q1, float(rng[i][0])), float(rng[i][1]))
                ctx.cmd.targets[i] = q1
                out[k] = q1 - q
            store[side] = out

    def tick(self, obs: dict):
        if self.finished:
            return None
        ctx = self.ctx
        ctx.obs, ctx.t = obs, float(obs["t"])
        if self.TRUNK_COMP or self.__dict__.get("_tc_dq"):
            self._trunk_comp_pre()
        if ctx.scene is not None:
            ctx.scene.update(obs)
        for step in self.plan.steps:               # `until` first: a hold that is over frees its claims this tick
            if self.state[step.name].status == "active" and step.until is not None and step.until(ctx):
                if self._expect_ok(step):
                    self._finish(step, "done", "until")
                else:
                    self._fail(step, "expect")
        stepped: set[str] = set()
        for step in self.plan.steps:               # skip_if on pending steps
            if step.skip_if is not None and self.state[step.name].status == "pending":
                try:
                    skip = bool(step.skip_if(ctx))
                except Exception:
                    skip = False
                if skip:
                    st = self.state[step.name]
                    st.status, st.t_start, st.t_end = "skipped", ctx.t, ctx.t
                    ctx.mark(step=step.name, event="skipped", note="skip_if")
        for _pass in range(3):                     # a successor of a step that finishes this tick starts AND steps
            newly = []                             # this tick (a one-tick gap relaxed the hand and dropped the cap)
            for step in self.plan.steps:
                if self._ready(step):
                    self._activate(step)
                    newly.append(step.name)
            progressed = False
            for step in self.plan.steps:
                st = self.state[step.name]
                if st.status != "active" or step.name in stepped:
                    continue
                stepped.add(step.name)
                progressed = True
                try:
                    status = step.skill.step(ctx)
                except Exception as e:                   # a skill bug must not end the episode silently
                    self._fail(step, f"exception: {e!r}")
                    continue
                tmo = step.timeout_s if step.timeout_s is not None else step.skill.timeout_s
                if status == Status.DONE or (step.until is not None and step.until(ctx)):
                    if self._expect_ok(step):
                        self._finish(step, "done")
                    else:
                        self._fail(step, "expect")
                elif status == Status.FAILED:
                    self._fail(step, "skill failed")
                elif tmo is not None and ctx.t - st.t_start > tmo:
                    self._fail(step, f"timeout {tmo} s")
            if not progressed and not newly:
                break
            self._apply_trunk_guard()
        self._relax_idle_hands()
        self._rest_idle_arms()
        if self.TRUNK_COMP or self.__dict__.get("_tc_dq"):
            self._trunk_comp_post()
        self._thumb_stats()
        self._arm_trace()
        ctx.blackboard["steps"] = {k: v.status for k, v in self.state.items()}
        if all(self.state[s.name].status in ("done", "skipped") for s in self.plan.steps):
            self.finished = True
            return None
        if self.finished:
            return None
        return ctx.cmd.as_action()

    def _arm_trace(self) -> None:
        """4 x per second per arm driver: its mode / owner, the IK residual, the integral offsets and the measured vs
        commanded wrist (mm), in ctx.blackboard["arm_trace"] (plan_log.json): the evidence for "the hand did not follow"
        (a sagging lift, a stalled reach) without re-running."""
        ctx = self.ctx
        if ctx.obs is None or int(ctx.obs.get("frame", 0)) % 15:
            return
        tr = ctx.blackboard.setdefault("arm_trace", [])
        for side in ("L", "R"):
            drv = ctx.blackboard.get(f"arm_{side}")
            if drv is None or getattr(drv, "wrist_cmd", None) is None:
                continue
            try:
                names = ctx.info["link_names"]
                pm = np.asarray(ctx.obs["link_pos"][names.index(("Left" if side == "L" else "Right") + "Hand")], float)
                ik = getattr(drv, "ik", None)
                rec = {"t": round(ctx.t, 3), "side": side, "mode": drv.mode, "owner": type(drv.owner).__name__ if drv.owner is not None else None,
                       "ik_mm": round(1e3 * float(getattr(ik, "pos_err_m", float("nan"))), 1) if ik is not None else None,
                       "off_mm": [round(1e3 * float(x), 1) for x in drv.off_p],
                       "err_mm": [round(1e3 * float(x), 1) for x in (np.asarray(drv.wrist_cmd[0]) - pm)]}
                if ik is not None and float(getattr(ik, "pos_err_m", 0.0)) > 0.005:      # what binds
                    rec["walls"] = {j: round(float(m), 2) for j, m in (getattr(ik, "margins", None) or {}).items() if m < 1.0}
                    cl = getattr(ik, "clearances", None) or {}
                    rec["clear_mm"] = {k: round(1e3 * min(vv.values()), 1) for k, vv in cl.items() if vv and min(vv.values()) < 0.01}
                tr.append(rec)
            except Exception as e:                       # diagnostics never break a run
                tr.append({"t": round(ctx.t, 3), "side": side, "error": repr(e)[:120]})

    def _thumb_stats(self) -> None:
        """Thumb comfort on MEASURED angles (not the clipped targets), 10 x per second while a hand is in use:
        counts of ticks inside / outside the grasp family's envelope per side, with the worst joints, in
        ctx.blackboard["thumb_stats"] (written to plan_log.json by the policy adapter)."""
        ctx = self.ctx
        if ctx.obs is None or int(ctx.obs.get("frame", 0)) % 6 or not ctx.hands:
            return
        active = {g for s in self.plan.steps if self.state[s.name].status == "active" for g in s.skill.claims}
        stats = ctx.blackboard.setdefault("thumb_stats", {})
        for side in ("L", "R"):
            if f"{side}_hand" not in active:
                continue
            shape = next((v for k, v in ctx.blackboard.items() if k.startswith("grasp_shape_") and getattr(v, "side", None) == side), None)
            try:
                q = ctx.hands[side].measured(ctx.obs)
                if shape is not None and hasattr(shape, "thumb_ok"):
                    ok, viol = shape.thumb_ok(q)
                else:
                    from hoigenbench import grasping as G
                    ok, viol = G.thumb_comfort({k.split("_", 1)[1]: v for k, v in q.items() if k.startswith(side + "_")})
            except Exception as e:
                stats["error"] = repr(e)[:200]
                return
            st = stats.setdefault(side, {"ticks": 0, "outside": 0, "at_stop": 0, "worst": {}})
            st["ticks"] += 1
            if not ok:
                st["outside"] += 1
                for v in (viol or []):
                    key = str(v[0] if isinstance(v, (tuple, list)) else v)
                    st["worst"][key] = st["worst"].get(key, 0) + 1
            # a joint ON its stop (within 1 deg) is a different fact from "inside the 6-deg margin": people do open
            # the thumb close to maximal palmar abduction round a 68 mm cylinder; the gate report gives both
            try:
                hm = ctx.hands[side]
                lo, hi = getattr(hm, "lo", None) or getattr(shape, "lo", {}), getattr(hm, "hi", None) or getattr(shape, "hi", {})
                for k, val in q.items():
                    if "thumb" in k and k in lo and k in hi and min(val - lo[k], hi[k] - val) < math.radians(1.0):
                        st["at_stop"] += 1
                        break
            except Exception:
                pass

    def _rest_idle_arms(self) -> None:
        """An arm no step claims, its hand resting in the lap: it rests (stiffness ramped to IDLE_ARM_STIFF) and, while
        a step moves the trunk, keeps its WRIST where it is (a hold-still ArmDriver track, arm joints only): people's
        resting hand stays on the thigh when they lean to reach with the other hand. Without it the idle right hand slid
        4-13 cm/s with the lean and the rubric took that as the right reach's onset."""
        if IDLE_ARM_STIFF is None or self.ctx.obs is None or self.ctx.scene is None:
            return
        active = {g for s in self.plan.steps if self.state[s.name].status == "active" for g in s.skill.claims}
        names = self.ctx.info.get("link_names") or []
        tokens = self.__dict__.setdefault("_idle_tokens", {})
        for side in ("L", "R"):
            if f"{side}_arm" in active:
                tokens.pop(side, None)
                continue
            try:
                z = float(self.ctx.obs["link_pos"][names.index(("Left" if side == "L" else "Right") + "Hand")][2])
                if IDLE_HOLD and z < float(self.ctx.scene.table_z) and "trunk" in active and self.ctx.kin is not None:
                    from .reach import ArmDriver
                    drv = ArmDriver.of(self.ctx, side)
                    tok = tokens.get(side)
                    if tok is None or drv.owner is not tok:
                        tok = tokens[side] = object()
                        drv.claim(tok)
                        drv.to_wrist(self.ctx, rebase=True)          # a track with no segments: hold this pose
                        drv.keep_out, drv.trunk, drv.q_nom, drv.homing = None, False, None, False
                    drv.update(self.ctx)
                if z < float(self.ctx.scene.table_z):
                    # a step to IDLE_ARM_STIFF (a 1 s ramp instead changed the whole-body dynamics enough that the left
                    # wrap knocked the bottle over: the left grasp is a knife edge)
                    self.ctx.cmd.stiff(f"{side}_arm", IDLE_ARM_STIFF)
            except Exception:
                pass

    def _relax_idle_hands(self) -> None:
        """A hand no active step claims rests: relaxed targets, low effort (people do not hold a hand open or
        clenched while it is idle). Needs HandModel.relaxed; silently skipped until it exists."""
        active = {g for s in self.plan.steps if self.state[s.name].status == "active" for g in s.skill.claims}
        for side in ("L", "R"):
            if f"{side}_hand" in active or side not in self.ctx.hands:
                self._hand_free_since.pop(side, None)
                continue
            # relax only after the hand has been unclaimed for RELAX_GRACE_S: a hand-over gap must not open the grip
            t_free = self._hand_free_since.setdefault(side, self.ctx.t)
            if self.ctx.t - t_free < RELAX_GRACE_S:
                continue
            try:
                q = self._relaxed.get(side) or self.ctx.hands[side].relaxed()
            except NotImplementedError:
                continue
            self._relaxed[side] = q
            self.ctx.cmd.set_many(q)
            for ch in GRIPS:
                if ch.startswith(side + "_"):
                    self.ctx.cmd.effort(ch, 0.1)

    def summary(self) -> dict:
        return {k: vars(v) for k, v in self.state.items()}

    # -- dev resume from a snapshot ------------------------------------------------------------------------------
    def resume_at(self, start_at, done=(), restart=None, label: str = "") -> dict:
        """DEV ONLY (snapshot resume; never in an official run): continue the plan at step `start_at` (a name or a list
        of names) as if every step before it had run. Steps BEFORE the first named step in plan order are marked done
        (plus the names in `done`); the named steps and every step after them stay pending. Holds that must keep going
        (steps in a "<side>_hand" lane before the start, e.g. the left hold of the bottle, or the names in `restart`)
        stay pending, so they re-start on the first tick on the hand's current grasp; for each of those the grasp facts
        a grasp skill would have left (grasp_shape_ / grasp_T_ / q_contact_<obj>) are rebuilt from what the hand
        measures now. Returns {done, restarted, pending}; logged as event "resume" with `label`."""
        names = [s.name for s in self.plan.steps]
        starts = [start_at] if isinstance(start_at, str) else list(start_at)
        for n in list(starts) + list(done) + list(restart or ()):
            assert n in names, f"resume_at: no step {n!r} (steps: {names})"
        i0 = min(names.index(n) for n in starts)
        restart = set(restart) if restart is not None else {s.name for s in self.plan.steps[:i0] if s.lane.endswith("_hand")}
        restart -= set(done)
        out = {"done": [], "restarted": [], "pending": []}
        for i, s in enumerate(self.plan.steps):
            if s.name in restart:
                self.state[s.name] = StepState()
                out["restarted"].append(s.name)
                self._grasp_facts(s.skill)
            elif i < i0 or s.name in done:
                self.state[s.name] = StepState(status="done", t_start=self.ctx.t, t_end=self.ctx.t)
                out["done"].append(s.name)
            else:
                out["pending"].append(s.name)
        self.ctx.blackboard["resumed"] = {"start_at": starts, **out}
        self.ctx.mark(event="resume", label=label or "DEV resume from a snapshot (not an official run)", start_at=starts,
                      **out)
        return out

    def _grasp_facts(self, skill) -> None:
        """The blackboard facts a grasp leaves, rebuilt from the measured hand (resume_at)."""
        side, obj, shape = getattr(skill, "side", None), getattr(skill, "obj", None), getattr(skill, "shape", None)
        if side is None or obj is None or shape is None or self.ctx.obs is None:
            return
        from .grasp import _measured_hand
        from .reach import hand_link, link_pose, obj_pose
        p_h, R_h = link_pose(self.ctx, hand_link(side))
        p_o, R_o = obj_pose(self.ctx, obj)
        bb = self.ctx.blackboard
        bb[f"grasp_T_{obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
        bb[f"q_contact_{obj}"] = _measured_hand(self.ctx, side)
        bb[f"grasp_shape_{obj}"] = shape
