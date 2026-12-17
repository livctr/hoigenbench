"""Left-hand hold harness: reach -> wrap -> lift -> present -> hold, on the official runner.

The drink_water scene exactly as task.yaml has it (SMPL-X neutral, body preset v3, wrist clearance on, bottle neck v2
+ smooth walls, assist off), the bottle moved +-1 cm per seed (b1_harness.seed_xy; seeds 0-2 tuned on, 10-14 held
out), run through hoigenbench.sim.runner.run_policy, so the log is the official one and the rubric's own predicates
score it: cyl(L, bottle) per frame (tasks/drink_water/rubric.py cyl_L), E3 / E4, X2's drift in the palm frame. The
plan is the left half of hoigenbench/agents/adl/plans/bottle_pour.py (the same skills, goals from the scene, the
plan's present pose unless the cfg moves it), with every skill parameter open to `--cfg`. The compiled model is audited
with the classified audit (hoigenbench.skills.audit) on every run.

    .venv/bin/python -m hoigenbench.validation.adl_left_harness run --seed 0 [--water] [--tag T] [--cfg JSON] [--video]
    .venv/bin/python -m hoigenbench.validation.adl_left_harness matrix --seeds 0,1,2,10,11,12 --jobs 3 --tag T
    .venv/bin/python -m hoigenbench.validation.adl_left_harness summary [--tag T]

Modes (cfg["mode"]):
* "hold"   the left hand alone: reach, wrap, lift, present, hold still for cfg["hold_s"] s.
* "torque" the same, then a DISTURBANCE RIG standing in for the right hand's unscrew strokes: an external torque about
           the bottle's axis (cfg["torque"]["tau"], default 0.14 N m, the most the cap transmits) plus a lateral push
           at the cap (1.5 N), in strokes (0.7 s loaded, 0.5 s off). It is applied to the bottle (xfrc) by this harness,
           never by the policy: it makes the hold harder, it is not part of any demo, and runs in this mode are
           labelled `rig` in metrics.json.
* "twist"  the real right hand: the plan's own R_reach_lid / R_pinch_lid / R_unscrew steps (bottle_pour.build_plan) on
           the bottle the left hand presents (optionally the left CounterTwist).
Results: results/adl/left/<tag>/<seed>/ (metrics.json, plan_log.json, log.npz / log_meta.json / constants.json; the
compiled scene.xml is deleted: it embeds the subject's body geometry).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "adl" / "left"
TASK_ID = "drink_water"
SRC, LID = "bottle", "cap"
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
ARM = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
       "wrist_flex", "wrist_dev")
TRUNK = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot", "Chest_flex",
         "Chest_lat", "Chest_rot")
TRUNK_LINKS = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
L_ARM_LINKS = ("LeftShoulder", "LeftArm", "LeftForeArm")

# defaults = the plan's left half as first written (bottle_pour.py: SRC_GRASP_H / AZ, WrapGrasp grip 0.5, Lift dz 6
# cm, Present at the plan's present_pose with BRACE_STIFF 1.3)
DEFAULT = {
    "mode": "hold", "h": 0.055, "az": -140.0, "shape": {}, "reach": {}, "grasp": {"grip": 0.5}, "hold": {},
    "lift": {"dz": 0.06}, "present": {"stiff_arm": 1.3}, "present_pose": {}, "hold_s": 6.0, "lift_overlap": 0.0,
    "present_overlap": 0.0,
    "torque": {"tau": 0.14, "F": 1.5, "n": 5, "T_load": 0.7, "T_rest": 0.5, "after_s": 2.0, "ramp_s": 0.15},
    "counter": None, "twist_steps": ("R_reach_lid", "R_pinch_lid", "R_unscrew"),
    # mode "pour": the plan's own left steps (bottle_pour.build_plan, its TUNE / pose preset: tilted50) to the
    # presentation, held present_s after it arrives (the post-E7 state: cap off, on the table at cap_xy = where r2_gate_j
    # left it), then Pour (cfg["pour"]), Place at the plan's work spot (cfg["place"]), hold on the table hold_after_s
    "present_s": 3.0, "cap_xy": [0.1992, 0.1418], "cup_hand": "none", "pour": {}, "place": {}, "hold_after_s": 4.0,
    "bottle_dxy": 0.01, "cup_dxy": 0.0,
    "rescrew": "none", "rescrew_torque": {"tau": -0.12, "F": 1.0, "n": 4, "T_load": 1.0, "T_rest": 0.6, "after_s": 0.5,
                                          "ramp_s": 0.15},
}
# the plan's pour arguments (bottle_pour.py L_pour) as the pour mode's baseline
PLAN_POUR = {"tilt_max_deg": 115.0, "mouth_offset": (0.01, 0.03), "rate_deg_s": 15.0, "ik_kw": {"w_center": 3e-4}}


def merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def seed_xy(seed: int, base=(-0.17, 0.20), d: float = 0.01) -> tuple[float, float]:
    """b1_harness's perturbation (same rng), so seeds mean the same object positions in both harnesses."""
    rng = np.random.default_rng(1000 + int(seed))
    dx, dy = rng.uniform(-d, d, 2)
    return float(base[0] + dx), float(base[1] + dy)


def overrides_for(task, seed: int, water: bool, duration: float, cap_off: bool = False, bottle_d: float = 0.01,
                  cup_d: float = 0.0) -> dict:
    from hoigenbench.sim.env import no_water_overrides
    objs = copy.deepcopy(task.spec["scene"]["objects"])
    for o in objs:
        if o["name"] == "cup" and cup_d > 0:       # pour mode: the cup +-cup_d per seed (its own rng stream)
            rng = np.random.default_rng(3000 + int(seed))
            dx, dy = rng.uniform(-cup_d, cup_d, 2)
            o["on_table"] = [float(o["on_table"][0] + dx), float(o["on_table"][1] + dy)]
        if o["name"] == SRC:
            o["on_table"] = list(seed_xy(seed, tuple(o["on_table"]), d=bottle_d)) if bottle_d > 0 else list(o["on_table"])
            if cap_off:                  # RIG initial condition (pour mode): the cap starts off the threads
                o["params"] = {**(o.get("params") or {}), "engaged": False}
    ov = {"scene": {"objects": objs}, "assist": False, "episode": {"duration_s": float(duration), "settle_s": 0.5}}
    return ov if water else no_water_overrides(task, ov)


# ---- the plan ---------------------------------------------------------------------------------------------------------
def present_pose(ctx, pp: dict):
    """The plan's present pose (bottle_pour.scene_poses), moved / tilted by cfg["present_pose"]: dx (m, right of the chest
    midline; plan 0.10), y (m past the table edge; plan max(0.08, chest_y + 0.42)), dz (m, base over the table; plan
    0.06), tilt (deg; plan 5), toward ('R': along the shoulder line toward the right shoulder, or a world vector), roll
    (deg about the tilted axis: a pure turn of the bottle, which changes nothing for a symmetric bottle)."""
    from hoigenbench.agents.adl.plans import bottle_pour as BP
    from hoigenbench.skills.kin import Pose
    base = BP.scene_poses(ctx)["present_pose"]
    if not pp:
        return base
    sc = ctx.scene
    shL, shR = BP._link(ctx, "LeftArm"), BP._link(ctx, "RightArm")
    chest = 0.5 * (shL + shR)
    p = np.array(base.p, float)
    if "dx" in pp:
        p[0] = chest[0] + float(pp["dx"])
    if "y" in pp:
        p[1] = float(pp["y"])
    if "dz" in pp:
        p[2] = sc.table_z + float(pp["dz"])
    tow = pp.get("toward", "R")
    tv = (shR - shL) if tow == "R" else np.asarray(tow, float)
    R = BP._up_frame(float(pp.get("tilt", BP.PRESENT_TILT_DEG)), toward=tv)
    return Pose(p, R)


def build_left_plan(info: dict, ctx, cfg: dict):
    from hoigenbench.skills import events as E
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.grasp import Hold, WrapGrasp
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Lift, Present
    sc = ctx.scene
    src = sc.obj(SRC)
    hL = ctx.hands["L"]
    h, az = float(cfg["h"]), float(cfg["az"])
    wrap = hL.shape("wrap", radius=src.radius_at(h), obj=src, thumb="body", **cfg["shape"])
    goal_pose = present_pose(ctx, cfg["present_pose"])
    ctx.blackboard["present_pose"] = goal_pose
    ctx.blackboard["left_cfg"] = cfg
    ctx.mark(skill="harness", event="plan", present_p=[round(float(x), 4) for x in goal_pose.p],
             present_axis=[round(float(x), 4) for x in goal_pose.R[:, 2]], cfg=cfg)
    t_present = {}

    def present_until(c):
        st = c.blackboard.get("steps", {}).get("L_present")
        if st == "active" and "t" not in t_present:
            t_present["t"] = c.t
        if cfg["mode"] == "twist":
            return (E.thread_free()(c) and c.t - t_present.get("t", c.t) > 0.5) or (
                "t" in t_present and c.t - t_present["t"] >= float(cfg["hold_s"]))
        return "t" in t_present and c.t - t_present["t"] >= float(cfg["hold_s"])

    reach_kw = dict(size=2 * src.radius_at(h), trunk=True, obj=SRC, thumb_open_deg=20.0)
    reach_kw.update(cfg["reach"])
    steps = [
        Step("L_reach", Reach("L", goal=lambda c: wrap.wrist_for(c.scene.obj(SRC), region=(h, az)), shape=wrap, **reach_kw),
             lane="L"),
        Step("L_grasp", WrapGrasp("L", SRC, wrap, **cfg["grasp"]), lane="L", after="L_reach", overlap_s=0.15),
        Step("L_hold", Hold("L", SRC, wrap, mass_kg=src.mass, **cfg["hold"]), lane="L_hand", after="L_grasp",
             until=lambda c: c.blackboard.get("steps", {}).get("L_present") in ("done", "failed")),
        Step("L_lift", Lift("L", SRC, **cfg["lift"]), lane="L", after="L_grasp", overlap_s=float(cfg["lift_overlap"])),
        Step("L_present", Present("L", SRC, goal=lambda c: c.blackboard["present_pose"], hold_T=None, **cfg["present"]),
             lane="L", after="L_lift", overlap_s=float(cfg["present_overlap"]), until=present_until),
    ]
    if cfg["mode"] == "twist":
        from hoigenbench.agents.adl.plans import bottle_pour as BP
        full = BP.build_plan(info, ctx)
        ctx.blackboard["present_pose"] = goal_pose               # build_plan wrote the plan's own; keep the harness's
        keep = set(cfg["twist_steps"])
        for s in full.steps:
            if s.name in keep:
                if s.name == "R_reach_lid" and cfg.get("r_reach_tilt_fail_deg") is not None:
                    # the right Reach treats a cap tilted > 45 deg as toppled; on a bottle presented tilted by the other
                    # hand that is the pose, not a topple (harness override until the plan relaxes it)
                    s.skill.tilt_fail_deg = float(cfg["r_reach_tilt_fail_deg"])
                steps.append(s)
        if isinstance(cfg.get("counter"), dict):
            # the left counter-twist rides on L_present (its own lane, no claims): turns added to the held bottle's
            # track while the right hand's stroke is loaded
            from hoigenbench.skills.twist import CounterTwist
            lid_axis = lambda c: (c.scene.obj(LID).base, c.scene.obj(LID).axis)
            steps.append(Step("L_counter", CounterTwist("L", SRC, lid_axis, lid=LID, ride=True, **cfg["counter"]),
                              lane="L_counter",
                              when=lambda c: c.blackboard.get("steps", {}).get("R_unscrew") == "active",
                              until=lambda c: c.blackboard.get("steps", {}).get("L_present") in ("done", "failed")
                              or E.thread_free()(c)))
    return Plan(*steps), wrap


def build_pour_plan(info: dict, ctx, cfg: dict):
    """Mode "pour": the plan's own left-hand steps to the tilted presentation (bottle_pour.build_plan with its TUNE),
    held present_s s after the bottle arrives, then Pour -> Place at the plan's work spot -> hold on the table, with
    the cup free (cup_hand "none") or steadied by the plan's right-hand steps (cup_hand "plan": R_reach_dst,
    R_steady)."""
    from hoigenbench.agents.adl.plans import bottle_pour as BP
    from hoigenbench.skills import events as E
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.pour import Pour
    from hoigenbench.skills.transport import Place
    full = BP.build_plan(info, ctx)
    by = {s_.name: s_ for s_ in full.steps}
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    marks = {}

    def present_until(c):
        if "arr" not in marks and c.blackboard.get(f"presented_{SRC}"):
            marks["arr"] = c.t
        t0 = marks.get("arr")
        if t0 is None and st(c, "L_present") == "active":
            marks.setdefault("pres0", c.t)
            if c.t - marks["pres0"] > 6.0:          # never "arrived": go on after 6 s (logged by the analysis)
                marks["arr"] = c.t
        return marks.get("arr") is not None and c.t - marks["arr"] >= float(cfg["present_s"])
    steps = []
    for n in ("L_reach", "L_grasp", "L_hold", "L_lift", "L_present"):
        s_ = by[n]
        if n == "L_present":
            s_.until = present_until
        if n == "L_hold":
            s_.until = lambda c: False
        steps.append(s_)
    cup_ready = lambda c: True
    if cfg["cup_hand"] == "plan":
        for n in ("R_reach_dst", "R_steady"):
            s_ = by[n]
            if n == "R_reach_dst":
                s_.after = None
                s_.when = lambda c: marks.get("arr") is not None
            steps.append(s_)
        cup_ready = E.any_of(E.held_for(E.grasp_cyl("R", "cup"), 0.2),
                             E.held_for(lambda c: bool(c.blackboard.get("stabilised_cup")), 0.3))
    pkw = {**PLAN_POUR, **(cfg.get("pour") or {})}
    if "mouth_offset" in pkw:
        pkw["mouth_offset"] = tuple(pkw["mouth_offset"])
    steps.append(Step("L_pour", Pour("L", SRC, "cup", fill=BP.FILL, **pkw), lane="L", after="L_present", when=cup_ready))
    plkw = dict(cfg.get("place") or {})
    spot = plkw.pop("spot_xy", None) or ctx.blackboard["work_spot_xy"]
    steps.append(Step("L_place", Place("L", SRC, spot_xy=tuple(spot), **plkw), lane="L", after="L_pour"))
    if cfg.get("hold_table") is not None:          # the set-down bottle held still on the table (re-screw stand-in)
        from hoigenbench.skills.transport import HoldOnSupport
        steps.append(Step("L_hold_table", HoldOnSupport("L", SRC, **(cfg["hold_table"] or {})), lane="L", after="L_place"))
    if cfg.get("hold_brace") is not None:          # Hold's anticipatory squeeze (brace_alpha), on while the rig's
        h = by["L_hold"].skill                      # torque strokes run (the rig writes blackboard stroke_phase)
        h.brace_alpha = float(cfg["hold_brace"])
    ctx.mark(skill="harness", event="plan", mode="pour", cfg=cfg, work_spot=list(spot),
             present_p=[round(float(x), 4) for x in ctx.blackboard["present_pose"].p],
             present_axis=[round(float(x), 4) for x in ctx.blackboard["present_pose"].R[:, 2]])
    return Plan(*steps), None


def pour_spec_plan(ctx, params, builder):
    """Spec pour_body (hoigenbench/harness/specs/pour_body.yaml): this harness's pour mode (the plan's own left steps
    to the tilted presentation, held present_s, the plan's right-hand cup reach + Stabilise when cup_hand is "plan",
    then Pour / Place / optional HoldOnSupport) with the spec's params as the cfg; `plan_dev` = bottle_pour dev keys
    (e.g. {"dst_steady_kw": {...}}) applied the way `--set plan.<key>=` does in a dev run."""
    pkw = dict(params.get("pour_kw") or {})
    for k in ("rate_deg_s", "flow_rate", "pour_above", "tilt_max_deg", "lead_s", "back_T"):
        if params.get(k) is not None:
            pkw[k] = params[k]
    if params.get("mouth_inward") is not None:
        mo = list(pkw.get("mouth_offset") or [0.02, 0.025])
        pkw["mouth_offset"] = [float(params["mouth_inward"]), mo[1]]
    cfg = merge(DEFAULT, {"mode": "pour", "cup_hand": params.get("cup_hand", "plan"),
                          "present_s": float(params.get("present_s", 3.0)), "pour": pkw,
                          "place": params.get("place_kw") or {}, "hold_table": params.get("hold_table"),
                          "hold_brace": params.get("hold_brace")})
    dev = dict(ctx.info.get("dev_args") or {})
    for k, v in (params.get("plan_dev") or {}).items():
        dev[f"plan.{k}"] = v
    ctx.info["dev_args"] = dev
    plan, _ = build_pour_plan(ctx.info, ctx, cfg)
    return plan


def hold_rescrew_air_plan(ctx, params, builder):
    """Spec hold_rescrew_air: the rescrew_air plan (adl_b2_harness.rescrew_air_plan: the plan's left half holding the
    bottle at the tilted presentation, the right hand re-pinching the cap from the table, seating and screwing it) with
    the Hold options from the spec's params: brace_alpha (the anticipatory squeeze while the other hand pinches
    / turns), alpha_min."""
    from hoigenbench.validation.adl_b2_harness import rescrew_air_plan
    plan = rescrew_air_plan(ctx, params, builder)
    h = plan.by_name("L_hold").skill
    if params.get("brace_alpha") is not None:
        h.brace_alpha = float(params["brace_alpha"])
    for k in ("brace_in_T", "brace_out_T"):
        if params.get(k) is not None:
            setattr(h, k, float(params[k]))
    if params.get("alpha_min") is not None:
        h.alpha_min = float(params["alpha_min"])
    ctx.mark(skill="harness", event="hold_opts", brace_alpha=h.brace_alpha, alpha_min=h.alpha_min)
    return plan


def make_policy_class():
    from hoigenbench.agents.adl.policy import PlanPolicy

    class LeftHoldPolicy(PlanPolicy):
        def build(self, info, ctx):
            cfg = merge(DEFAULT, (info.get("dev_args") or {}).get("left_cfg") or {})
            if cfg["mode"] == "pour":
                plan, _ = build_pour_plan(info, ctx, cfg)
                return plan
            plan, _ = build_left_plan(info, ctx, cfg)
            return plan
    return LeftHoldPolicy


# ---- the disturbance rig (mode "torque"; harness only, never the policy) -------------------------------------------
class TorqueRig:
    """Wraps env.step: while active, an external wrench on the bottle body = tau about the bottle's axis (the drag the
    cap's thread passes on while the right hand turns it: + about the axis, the unscrewing sense) plus a horizontal push
    F at the cap point, along the right shoulder -> cap direction (a pinch shoving the cap away). Strokes: ramp
    `ramp_s`, loaded `T_load`, off `T_rest`, `n` of them, starting `after_s` after the present step started."""

    def __init__(self, env, policy, cfg: dict, start_step: str = "L_present", start_on: str = "start"):
        import mujoco
        self.env, self.policy, self.cfg = env, policy, cfg
        self.start_step, self.start_on = start_step, start_on
        m = env.model
        self.bid = env.scene.object_body[env.scene.object_names.index(SRC)]
        self.cap_h = float(env.scene.constants["objects"]["cap"]["h_seat"]) + 0.008
        self.t0 = None
        self.log: list = []
        self._step = env.step
        self.mujoco = mujoco
        env.step = self.step

    def wrench_at(self, t: float) -> float:
        c = self.cfg
        if self.t0 is None or t < self.t0:
            return 0.0
        per = c["T_load"] + c["T_rest"]
        k, u = divmod(t - self.t0, per)
        if k >= c["n"]:
            return 0.0
        if u < c["T_load"]:
            r = c["ramp_s"]
            return min(1.0, u / r, (c["T_load"] - u) / r)
        return 0.0

    def step(self, action):
        env, d = self.env, self.env.data
        ex = getattr(self.policy, "ex", None)
        if self.t0 is None and ex is not None:
            st = ex.state.get(self.start_step)
            t_ref = None if st is None else (st.t_start if self.start_on == "start" else
                                             (st.t_end if st.status == "done" else None))
            if t_ref is not None:
                self.t0 = float(t_ref) + float(self.cfg["after_s"])
        t = float(d.time)
        w = self.wrench_at(t)
        if ex is not None and self.cfg.get("flag", True):
            # stand-in for the right hand's twist skill, which writes this flag while a stroke is loaded
            ex.ctx.blackboard["stroke_phase"] = "loaded" if (self.t0 is not None and self.wrench_at(t + 0.1) > 0) else "approach"
        d.xfrc_applied[self.bid, :] = 0.0
        if w > 0:
            R = d.xmat[self.bid].reshape(3, 3)
            axis = R[:, 2]
            p_cap = d.xpos[self.bid] + axis * self.cap_h
            shR = d.xpos[self.mujoco.mj_name2id(env.model, self.mujoco.mjtObj.mjOBJ_BODY, "RightArm")]
            u = p_cap - shR
            u[2] = 0.0
            u /= max(np.linalg.norm(u), 1e-9)
            F = w * float(self.cfg["F"]) * u
            com = d.xipos[self.bid]
            tau = w * float(self.cfg["tau"]) * axis + np.cross(p_cap - com, F)
            d.xfrc_applied[self.bid, :3] = F
            d.xfrc_applied[self.bid, 3:] = tau
        self.log.append((round(t, 4), round(w, 3)))
        obs = self._step(action)
        d.xfrc_applied[self.bid, :] = 0.0
        return obs


# ---- analysis -----------------------------------------------------------------------------------------------------------
def load_rubric_module():
    p = REPO / "tasks" / TASK_ID / "rubric.py"
    spec = importlib.util.spec_from_file_location("hgb_left_harness_rubric", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ldlj(t, p):
    if len(t) < 10:
        return None
    dt = float(np.median(np.diff(t)))
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    vp = float(np.max(np.linalg.norm(v, axis=1)))
    T = float(t[-1] - t[0])
    if vp < 1e-6 or T <= 0:
        return None
    return round(float(-math.log(T ** 3 / vp ** 2 * float(np.sum(np.linalg.norm(j, axis=1) ** 2) * dt))), 2)


def _peaks(t, p, min_v=0.03, prom=0.02) -> int:
    from hoigenbench.agents.adl.harness.b1_harness import n_peaks, speed_profile
    return int(n_peaks(speed_profile(t, p), min_v, prom))


def analyse(run_dir: Path, plan_log: dict, cfg: dict) -> dict:
    from hoigenbench.log import Log
    from hoigenbench.rubric import signals as S
    from hoigenbench.rubric.engine import Context
    log = Log.load(run_dir)
    R = load_rubric_module()
    ctx = Context(log, R.build_rubric())
    t = log.t
    T = log.T
    hz = log.hz
    fr = lambda tt: None if tt is None else int(min(T - 1, max(0, round(float(tt) * hz))))
    steps = plan_log.get("steps", {})
    evs = plan_log.get("log", [])
    first = lambda pred: next((r["t"] for r in evs if pred(r)), None)
    t_grasp = (steps.get("L_grasp") or {}).get("t_end")
    t_lift0 = (steps.get("L_lift") or {}).get("t_start")
    t_lifted = first(lambda r: r.get("skill") == "lift" and r.get("event") == "lifted")
    if t_lifted is None and (steps.get("L_lift") or {}).get("status") == "done":
        t_lifted = (steps.get("L_lift") or {}).get("t_end")        # a blended hand-over ends Lift without "lifted"
    t_pres0 = (steps.get("L_present") or {}).get("t_start")
    t_arr = first(lambda r: r.get("skill") == "present" and r.get("event") == "arrived")
    end_f = int(log.meta.get("policy_end_frame") or T - 1)
    out: dict = {"steps": {k: v.get("status") for k, v in steps.items()},
                 "t": {"grasp": t_grasp, "lift_start": t_lift0, "lifted": t_lifted, "present_start": t_pres0,
                       "present_arrived": t_arr, "policy_end": round(float(t[end_f]), 3)}}
    cyl = R.cyl_L(ctx)
    holds = cyl.holds

    def frac(a, b=None):
        a = fr(a)
        b = end_f if b is None else fr(b)
        if a is None or b is None or b <= a:
            return None
        return round(float(holds[a:b + 1].mean()), 3)

    def failing(a, b=None):
        a = fr(a)
        b = end_f if b is None else fr(b)
        if a is None or b is None or b <= a:
            return {}
        return {k: round(v, 3) for k, v in cyl.failing(slice(a, b + 1)).items() if v > 0}
    e3, e4 = ctx.event("E3"), ctx.event("E4")
    out["rubric"] = {"E3_s": None if e3 is None else round(float(t[e3]), 3),
                     "E4_s": None if e4 is None else round(float(t[e4]), 3)}
    for k in ("C1", "X1", "X2"):
        try:
            r = ctx.item(k)
            out["rubric"][k] = {"score": round(float(r.score), 3), "note": r.note}
        except Exception as e:                       # noqa: BLE001
            out["rubric"][k] = {"error": repr(e)}
    out["cyl"] = {"grasp_to_end": frac(t_grasp), "lifted_to_end": frac(t_lifted),
                  "arrived_to_end": frac(t_arr), "E4_to_end": frac(None if e4 is None else t[e4]),
                  "failing_grasp_to_end": failing(t_grasp), "n_fingers_med": None}
    if t_grasp is not None:
        a = fr(t_grasp)
        out["cyl"]["n_fingers_med"] = float(np.median(cyl.n_fingers[a:end_f + 1]))
    # per-segment forces on the bottle (hold window: grasp -> end)
    names = log.meta["entity_names"]
    seg = {"palm": ["LeftHand"], "thumb": [f"LeftHandThumb{i}" for i in (1, 2, 3)]}
    for f, k in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
        seg[f] = [f"LeftHand{k}{i}" for i in (2, 3, 4)]
    if t_grasp is not None:
        a = fr(t_grasp)
        out["forces_hold"] = {}
        for s, ls in seg.items():
            F = log.force([l for l in ls if l in names], SRC)[a:end_f + 1]
            out["forces_hold"][s] = {"med": round(float(np.median(F)), 2), "max": round(float(F.max()), 2),
                                     "on_frac": round(float((F > 0.5).mean()), 3)}
        Ftot = log.force([l for ls in seg.values() for l in ls if l in names], SRC)[a:end_f + 1]
        out["forces_hold"]["total_med"] = round(float(np.median(Ftot)), 2)
        mass = float(log.constants["objects"][SRC]["mass"]) + float(log.constants["objects"][SRC].get("fill_as_mass") or 0.0)
        if not log.constants["objects"][SRC].get("fill_as_mass"):
            mass += float(log.constants["particles"]["N"]) * float(log.constants["particles"]["mass_each"])
        out["forces_hold"]["GF_LF_med"] = round(float(np.median(Ftot)) / (mass * 9.81), 2)
    # bottle height, table contact, tilt
    pb, qb = log.obj_pose(SRC)
    zT = float(log.constants["table"]["z_top"])
    tab = R.oc(ctx, SRC, "table")
    axis = S.qrot(qb, np.broadcast_to(np.array([0.0, 0, 1]), pb.shape))
    tilt = np.degrees(np.arccos(np.clip(axis[:, 2], -1, 1)))
    out["bottle"] = {"base_over_table_max_mm": round(float((pb[:, 2] - zT).max()) * 1e3, 1)}
    t_lo = t[e4] if e4 is not None else t_lifted          # from lift-off (E4), else the lift's end
    if t_lo is not None:
        a = fr(t_lo)
        out["bottle"].update({"base_over_table_min_after_lift_mm": round(float((pb[a:end_f + 1, 2] - zT).min()) * 1e3, 1),
                              "table_contact_frac_after_lift": round(float(tab[a:end_f + 1].mean()), 4)})
    # present: error vs the goal, tilt while presented
    plan_mark = next((r for r in evs if r.get("skill") == "harness" and r.get("event") == "plan"), None)
    if plan_mark is not None and t_arr is not None:
        g = np.asarray(plan_mark["present_p"], float)
        ga = np.asarray(plan_mark["present_axis"], float)
        a = fr(t_arr)
        e = pb[a:end_f + 1] - g
        ang = np.degrees(np.arccos(np.clip(axis[a:end_f + 1] @ ga, -1, 1)))
        out["present"] = {"err_mm_med": round(float(np.median(np.linalg.norm(e, axis=1))) * 1e3, 1),
                          "err_mm_max": round(float(np.max(np.linalg.norm(e, axis=1))) * 1e3, 1),
                          "axis_err_deg_med": round(float(np.median(ang)), 2), "tilt_deg_med": round(float(np.median(tilt[a:end_f + 1])), 2),
                          "cap_xyz": [round(float(x), 4) for x in (pb[a] + axis[a] * 0.192)]}
    elif plan_mark is not None and t_pres0 is not None:
        g = np.asarray(plan_mark["present_p"], float)
        out["present"] = {"err_mm_end": round(float(np.linalg.norm(pb[end_f] - g)) * 1e3, 1), "arrived": False}
    # the presented bottle in the world from arrival (+0.3 s) to the end: how far the hold lets it move / turn (the
    # disturbance rig or the right hand's strokes act in this window)
    if t_arr is not None:
        a = fr(t_arr + 0.3)
        if a < end_f:
            q0 = np.broadcast_to(qb[a], qb[a:end_f + 1].shape)
            dq = S.qmul(S.qconj(q0), qb[a:end_f + 1])
            yaw = np.degrees(S.twist_angle(dq, np.array([0.0, 0, 1])))
            dpw = np.linalg.norm(pb[a:end_f + 1] - pb[a], axis=1)
            out["hold_world"] = {"from_s": round(float(t[a]), 2), "yaw_dev_max_deg": round(float(np.abs(yaw).max()), 2),
                                 "yaw_end_deg": round(float(yaw[-1]), 2), "pos_dev_max_mm": round(float(dpw.max()) * 1e3, 1),
                                 "tilt_range_deg": round(float(tilt[a:end_f + 1].max() - tilt[a:end_f + 1].min()), 2)}
    # in-hand drift (the X2 measure: bottle in the L-palm frame), from lift-off (rubric E4, else the lifted event)
    t_ref = t[e4] if e4 is not None else t_lifted
    if t_ref is not None:
        a = fr(t_ref)
        pp, qp = log.link_pose("LeftHand")
        rp, rq = S.relative_pose(pp[a:end_f + 1], qp[a:end_f + 1], pb[a:end_f + 1], qb[a:end_f + 1])
        dp, dq = S.pose_drift(rp, rq, 0)
        q0inv = S.qconj(np.broadcast_to(rq[0], rq.shape))
        tw = S.twist_angle(S.qmul(q0inv, rq), np.array([0.0, 0, 1]))       # turn about the bottle's own axis
        out["drift"] = {"from_s": round(float(t_ref), 3), "pos_mm": round(dp * 1e3, 1), "rot_deg": round(math.degrees(dq), 1),
                        "axial_turn_deg_max": round(float(np.degrees(np.abs(tw)).max()), 1),
                        "axial_turn_deg_end": round(float(np.degrees(tw[-1])), 1)}
    # thumb margins and arm / wrist posture over the hold (grasp -> end)
    J = log.meta["joint_names"]
    rng = np.degrees(np.asarray(log.meta["joint_ranges"], float))
    q = np.degrees(np.asarray(log["qpos"], float))
    if t_grasp is not None:
        a = fr(t_grasp)
        th = {}
        for j in THUMB:
            i = J.index("L_" + j)
            m = np.minimum(q[a:end_f + 1, i] - rng[i, 0], rng[i, 1] - q[a:end_f + 1, i])
            th[j] = {"mean": round(float(q[a:end_f + 1, i].mean()), 1), "min_margin": round(float(m.min()), 1)}
        out["thumb"] = th
        arm = {}
        for j in ARM:
            i = J.index("L_" + j)
            arm[j] = {"med": round(float(np.median(q[a:end_f + 1, i])), 1),
                      "min_margin": round(float(np.min(np.minimum(q[a:end_f + 1, i] - rng[i, 0], rng[i, 1] - q[a:end_f + 1, i]))), 1)}
        out["arm"] = arm
        tr = {}
        for j in TRUNK:
            i = J.index(j)
            tr[j] = round(float(np.abs(q[a:end_f + 1, i] - q[a, i]).max()), 1)
        out["trunk_move_in_hold_deg"] = tr
    # self contact of the left arm with the trunk; other body links on the bottle
    trunk = [l for l in TRUNK_LINKS if l in names]
    out["self_contact"] = {"L_arm_trunk_max_N": round(float(log.force(list(L_ARM_LINKS), trunk).max()), 1),
                           "L_hand_trunk_max_N": round(float(log.force([l for l in names if l.startswith("LeftHand")], trunk).max()), 1),
                           "L_forearm_table_max_N": round(float(log.force("LeftForeArm", "table").max()), 1),
                           "L_hand_table_max_N": round(float(log.force([l for l in names if l.startswith("LeftHand")], "table").max()), 1)}
    others = [l for l in names if l in log.meta["link_names"] and not l.startswith("LeftHand")]
    Fo = log.force(others, [SRC, LID])
    out["other_body_on_bottle_max_N"] = round(float(Fo[:end_f + 1].max()), 2)
    # smoothness of the palm path: reach (0 -> grasp close), transport (lift start -> arrived)
    pp, _ = log.link_pose("LeftHand")
    t_close = first(lambda r: r.get("skill") == "wrap_grasp" and r.get("event") == "close")
    mo = {}
    for name, a_, b_ in (("reach", 0.0, t_close), ("transport", t_lift0, t_arr)):
        a, b = fr(a_), fr(b_)
        if a is not None and b is not None and b > a + 10:
            mo[name] = {"T": round(float(t[b] - t[a]), 2), "ldlj": _ldlj(t[a:b + 1], pp[a:b + 1]),
                        "peaks": _peaks(t[a:b + 1], pp[a:b + 1]),
                        "peak_mps": round(float(np.max(np.linalg.norm(np.gradient(pp[a:b + 1], t[a:b + 1], axis=0), axis=1))), 3)}
    out["motion"] = mo
    # cap thread (twist mode)
    ex = log.arrays.get("extra/cap_thread_angle")
    if ex is not None:
        out["cap"] = {"thread_angle_max_deg": round(float(np.degrees(np.abs(ex[:end_f + 1])).max()), 1),
                      "engaged_end": float(log.arrays.get("extra/cap_thread_engaged", np.ones(1))[end_f])}
    # the right hand's strokes (twist mode) and the left counter-turns, from the plan log
    strokes = [r for r in evs if r.get("skill") == "twist_strokes" and r.get("event") == "stroke"]
    if strokes:
        out["strokes"] = {"n": len(strokes), "cap_deg": [round(float(r.get("object_deg", 0.0)), 1) for r in strokes],
                          "wrist_deg": [round(float(r.get("wrist_meas_deg", 0.0)), 1) for r in strokes],
                          "counter_deg": [r.get("counter_deg") for r in
                                          [x for x in evs if x.get("skill") == "twist_strokes" and x.get("event") == "turn"]]}
    ct = [r for r in evs if r.get("skill") == "counter_twist" and r.get("event") == "counter_turn"]
    if ct:
        out["counter_turns"] = [{"k": r["k"], "t": r["t"], "bottle_turn_deg": round(float(r.get("yaw_peak", 0.0)) - float(r.get("yaw0", 0.0)), 1)}
                                for r in ct]
    rec = [r for r in evs if r.get("event") == "recover"]
    if rec:
        out["present_recoveries"] = [{"t": r["t"], "err_mm": r.get("err_mm"), "err_deg": r.get("err_deg")} for r in rec]
    # water (if any): particles out of the bottle at the end
    P = log.arrays.get("particles")
    if P is not None and P.ndim == 3 and P.shape[1] > 0:
        ib = R.in_bottle(ctx)
        out["water"] = {"N": int(P.shape[1]), "out_end": int((~ib[end_f] & ib[0]).sum()),
                        "out_max": int((~ib[:end_f + 1] & ib[0]).sum(axis=1).max())}
        # the free surface against the mouth: the highest particle top (centre + radius) of the water still in the
        # bottle vs the lowest point of the mouth's rim (both world z); margin > 0 = the water could not pour out if the
        # cap came off now. Per frame from lift-off; min over the transport + hold and median over the last second.
        oc_ = log.constants["objects"][SRC]
        r_p = float(log.constants["particles"]["radius"])
        mouth_c = pb + axis * float(oc_["mouth_z"])
        sin_t = np.sqrt(np.clip(1.0 - axis[:, 2] ** 2, 0.0, 1.0))
        rim_low = mouth_c[:, 2] - float(oc_["mouth_radius"]) * axis[:, 2] * 0.0 - float(oc_["mouth_radius"]) * sin_t
        zp = np.where(ib, P[..., 2], -np.inf)
        top1 = np.max(zp, axis=1) + r_p                   # the single highest particle (one particle = 0.1 %)
        k9 = max(1, int(round(0.01 * P.shape[1])))        # the free surface: the 1 % highest particles' floor
        top = np.sort(zp, axis=1)[:, -k9] + r_p
        a = fr(t_lo) if t_lo is not None else 0
        marg = (rim_low - top)[a:end_f + 1]
        marg1 = (rim_low - top1)[a:end_f + 1]
        last = marg[-int(hz):] if len(marg) > hz else marg
        out["water"].update({"surface_margin_min_mm": round(float(marg.min()) * 1e3, 1),
                             "top_particle_margin_min_mm": round(float(marg1.min()) * 1e3, 1),
                             "surface_margin_static_mm": round(float(np.median(last)) * 1e3, 1),
                             "tilt_static_deg": round(float(np.median(tilt[end_f - len(last) + 1:end_f + 1])), 1)})
    return out


def analyse_pour(run_dir: Path, plan_log: dict, cfg: dict) -> dict:
    """Pour mode: the rubric's own pour items on the official log (E9 / E10 / E11, M5, X2, X6, X7, X8, C1 to the end)
    plus where the spilled particles came from (the pour phase in which each left the bottle, from the plan log's pour
    marks) and where they lie; the arm's posture (margins, trunk) over the pour; the mouth's tracking error during the
    stream; contacts of the bottle with the table and the cup."""
    from hoigenbench.log import Log
    from hoigenbench.rubric import signals as S
    from hoigenbench.rubric.engine import Context
    log = Log.load(run_dir)
    R = load_rubric_module()
    ctx = Context(log, R.build_rubric())
    t = np.asarray(log.t)
    hz = log.hz
    T = log.T
    f0 = int(log.meta.get("start_frame") or 0)                 # a resumed log starts at the snapshot's frame
    end_f = min(T - 1, max(0, int(log.meta.get("policy_end_frame") or (f0 + T - 1)) - f0))
    fr = lambda tt: None if tt is None else int(min(T - 1, max(0, round((float(tt) - float(t[0])) * hz))))
    steps = plan_log.get("steps", {})
    evs = plan_log.get("log", [])
    pm = {r["event"]: r for r in evs if r.get("skill") == "pour" and r.get("event") in ("start", "flow", "stop", "done")}
    out: dict = {"steps": {k: v.get("status") for k, v in steps.items()},
                 "pour_marks_s": {k: round(float(v["t"]), 2) for k, v in pm.items()}}
    ev = {}
    for k in ("E3", "E4", "E6", "E7", "E8", "E9", "E10", "E11"):
        try:
            f = ctx.event(k)
        except Exception:                              # noqa: BLE001
            f = None
        ev[k] = None if f is None else round(float(t[f]), 2)
    out["events_s"] = ev
    for k in ("M5", "C1", "X2", "X5", "X6", "X7", "X8", "C5", "C8"):
        try:
            r = ctx.item(k)
            out.setdefault("items", {})[k] = {"score": round(float(r.score), 3), "note": r.note}
        except Exception as e:                       # noqa: BLE001
            out.setdefault("items", {})[k] = {"error": repr(e)[:200]}
    try:
        out["M5_mouth_over_rim_mm"] = round(1e3 * float(ctx.item("M5").values.get("mouth_above_rim_m")), 1)
    except Exception:                                # noqa: BLE001
        out["M5_mouth_over_rim_mm"] = None
    fv = R.fill_value(ctx)
    out["fill"] = round(float(fv["f"]), 3)
    out["fill_at"] = fv["at"]
    sp = R.spill(ctx)
    out["spill_n"], out["spill_frac"] = sp.get("n_out"), round(float(sp.get("s", 1.0)), 4)
    try:
        x2 = ctx.item("X2").values
        out["X2"] = {"drift_mm": round(1e3 * float(x2["drift_m"]), 1), "drift_deg": round(float(x2["drift_deg"]), 1),
                     "table_frac": round(float(x2["table_frac"]), 4)}
    except Exception:                                # noqa: BLE001
        out["X2"] = None
    # spill split: phase at exit (first frame outside the bottle interior) and resting place at the end
    P = log.arrays.get("particles")
    if P is not None and P.ndim == 3 and P.shape[1]:
        ib = R.in_bottle(ctx)
        ic = R.in_cup_at(ctx, T - 1)
        outm = ~(ib[T - 1] | ic)
        left = ~ib & ib[0]
        first = np.where(left.any(axis=0), left.argmax(axis=0), -1)
        # phase of a particle's exit: before the pour, carry + tilt (start -> first flow), stream (flow -> stop),
        # tilt-back (stop -> done), set-down (done -> place end), after
        t_place = (steps.get("L_place") or {}).get("t_end")
        marks_t = [("before_pour", None if "start" not in pm else float(pm["start"]["t"])),
                   ("carry_tilt", None if "flow" not in pm else float(pm["flow"]["t"])),
                   ("stream", None if "stop" not in pm else float(pm["stop"]["t"])),
                   ("tilt_back", None if "done" not in pm else float(pm["done"]["t"])),
                   ("set_down", None if t_place is None else float(t_place))]

        def phase_of(tt):
            if tt is None:
                return "never_left"
            for nm, t_end in marks_t:
                if t_end is None or tt < t_end:
                    return nm
            return "after_set_down"
        names = log.meta["entity_names"]
        pc, qc = log.obj_pose("cup")
        zT = float(log.constants["table"]["z_top"])
        u = np.asarray((pm.get("start") or {}).get("u") or [1.0, 0, 0], float)
        hand_p = np.stack([log.link_pose(l)[0][T - 1] for l in names if l.startswith("LeftHand") and l in log.meta["link_names"]])
        by_phase, by_zone, rows_ = {}, {}, []
        for i in np.flatnonzero(outm):
            tt = None if first[i] < 0 else float(t[first[i]])
            ph = phase_of(tt)
            p_ = P[T - 1, i]
            rel = p_ - pc[T - 1]
            rh = float(np.hypot(rel[0], rel[1]))
            dh = float(np.min(np.linalg.norm(hand_p - p_, axis=1)))
            zone = ("hand" if dh < 0.03 else "cup_outside" if rh < 0.045 and p_[2] > zT + 0.006 else
                    "table" if abs(p_[2] - zT) < 0.012 else "floor" if p_[2] < zT - 0.05 else "other")
            if zone in ("table", "cup_outside", "floor"):
                zone += "_near" if float(rel[:2] @ u[:2]) < 0 else "_far"
            by_phase[ph] = by_phase.get(ph, 0) + 1
            by_zone[zone] = by_zone.get(zone, 0) + 1
            rows_.append({"t_exit": None if tt is None else round(tt, 2), "phase": ph, "zone": zone})
        out["spill_by_phase"], out["spill_by_zone"] = by_phase, by_zone
        # M5 measured our way too (a resumed log may miss E6, which gates the rubric's E9): the mouth over the rim at
        # the first frame with >= 0.5 % of N out of the bottle after the pour started
        if "start" in pm:
            fa_ = fr(pm["start"]["t"])
            n_left = (~ib & ib[fa_]).sum(axis=1)
            k = np.flatnonzero((np.arange(T) >= fa_) & (n_left >= int(np.ceil(0.005 * P.shape[1]))))
            if len(k):
                pb_, qb_ = log.obj_pose(SRC)
                axb = S.qrot(qb_, np.broadcast_to(np.array([0.0, 0, 1]), pb_.shape))
                mo = pb_[k[0]] + axb[k[0]] * float(log.constants["objects"][SRC]["mouth_z"])
                pc_, _ = log.obj_pose("cup")
                out["M5_own_mm"] = round(1e3 * float(mo[2] - pc_[k[0], 2] - float(log.constants["objects"]["cup"]["rim_z"])), 1)
                out["E9_own_s"] = round(float(t[k[0]]), 2)
        out["spill_particles"] = rows_[:40]
        out["out_of_bottle_before_pour"] = int(left[fr(pm["start"]["t"])].sum()) if "start" in pm else None
    # posture over the pour (start -> done): left arm margins, trunk
    sp_ = steps.get("L_pour") or {}
    a, b = fr(sp_.get("t_start")), fr(sp_.get("t_end") or t[end_f])
    if a is not None and b is not None and b > a:
        J = log.meta["joint_names"]
        rng = np.degrees(np.asarray(log.meta["joint_ranges"], float))
        q = np.degrees(np.asarray(log["qpos"], float))[a:b + 1]
        arm = {}
        for j in ARM:
            i = J.index("L_" + j)
            mg = np.minimum(q[:, i] - rng[i, 0], rng[i, 1] - q[:, i])
            arm[j] = {"min": round(float(q[:, i].min()), 1), "max": round(float(q[:, i].max()), 1),
                      "min_margin": round(float(mg.min()), 1)}
        out["pour_arm"] = arm
        out["pour_trunk_max_abs_deg"] = {j: round(float(np.abs(q[:, J.index(j)]).max()), 1) for j in TRUNK if j in J}
        out["pour_duration_s"] = round(float(t[b] - t[a]), 2)
        pb, qb = log.obj_pose(SRC)
        ax = S.qrot(qb, np.broadcast_to(np.array([0.0, 0, 1]), pb.shape))
        tilt = np.degrees(np.arccos(np.clip(ax[:, 2], -1, 1)))
        out["peak_tilt_deg"] = round(float(tilt[a:b + 1].max()), 1)
        mz = float(log.constants["objects"][SRC]["mouth_z"])
        mouth = pb + ax * mz
        g = (pm.get("start") or {}).get("mouth_goal")
        fa, fb = fr((pm.get("flow") or {}).get("t")), fr((pm.get("stop") or {}).get("t"))
        if g is not None and fa is not None and fb is not None and fb > fa:
            e = np.linalg.norm(mouth[fa:fb + 1] - np.asarray(g), axis=1)
            out["stream_mouth_err_mm"] = {"med": round(float(np.median(e)) * 1e3, 1), "max": round(float(e.max()) * 1e3, 1)}
        rim = pc[:, 2] + float(log.constants["objects"]["cup"]["rim_z"])
        out["mouth_over_rim_min_mm_in_stream"] = (round(float((mouth[fa:fb + 1, 2] - rim[fa:fb + 1]).min()) * 1e3, 1)
                                                  if fa is not None and fb is not None and fb > fa else None)
        tab = R.oc(ctx, SRC, "table")
        out["bottle_table_frames_in_pour"] = int(tab[a:b + 1].sum())
        try:
            bc = log.force(SRC, "cup")[a:b + 1]
            out["bottle_cup_max_N"] = round(float(bc.max()), 2)
        except Exception:                            # noqa: BLE001
            pass
        out["cup_moved_mm"] = round(float(np.linalg.norm(pc[end_f, :2] - pc[0, :2])) * 1e3, 1)
        Lh = [l for l in log.meta["entity_names"] if l.startswith("LeftHand")]
        out["L_hand_cup_max_N"] = round(float(log.force(Lh, "cup").max()), 2)
        names_ = log.meta["entity_names"]
        trunk_l = [l for l in TRUNK_LINKS if l in names_]
        out["pour_L_arm_trunk_max_N"] = round(float(log.force([l for l in L_ARM_LINKS if l in names_], trunk_l)[a:b + 1].max()), 1)
    # set-down and after: tilt, cyl through the place and the hold on the table
    pl = steps.get("L_place") or {}
    if pl.get("t_end") is not None:
        f = fr(pl["t_end"])
        pb, qb = log.obj_pose(SRC)
        ax = S.qrot(qb, np.broadcast_to(np.array([0.0, 0, 1]), pb.shape))
        cyl = R.cyl_L(ctx).holds
        out["place"] = {"t_end": pl["t_end"], "status": pl.get("status"),
                        "tilt_deg": round(float(np.degrees(np.arccos(np.clip(ax[f, 2], -1, 1)))), 1),
                        "xy": [round(float(x), 3) for x in pb[f, :2]],
                        "cyl_after_place": round(float(cyl[f:end_f + 1].mean()), 3) if end_f > f else None}
        if end_f > f + 5:                             # on the table afterwards (the re-screw window): drift, turn, tilt
            q0 = np.broadcast_to(qb[f], qb[f:end_f + 1].shape)
            yaw = np.degrees(S.twist_angle(S.qmul(S.qconj(q0), qb[f:end_f + 1]), np.array([0.0, 0, 1])))
            tl = np.degrees(np.arccos(np.clip(ax[f:end_f + 1, 2], -1, 1)))
            Lh = [l for l in log.meta["entity_names"] if l.startswith("LeftHand")]
            out["on_table"] = {"s": round(float(t[end_f] - t[f]), 2),
                               "xy_drift_max_mm": round(float(np.max(np.linalg.norm(pb[f:end_f + 1, :2] - pb[f, :2], axis=1))) * 1e3, 1),
                               "turn_max_deg": round(float(np.abs(yaw).max()), 2), "tilt_max_deg": round(float(tl.max()), 2),
                               "table_contact_frac": round(float(R.oc(ctx, SRC, "table")[f:end_f + 1].mean()), 3),
                               "hand_N_med": round(float(np.median(log.force(Lh, SRC)[f:end_f + 1])), 2),
                               "cyl_frac": round(float(cyl[f:end_f + 1].mean()), 3)}
    return out


def success_pour(res: dict) -> tuple[bool, dict]:
    """The rubric's full-credit bands for this agent's items (the author's summary, not a validation): fill 65-85 %
    (X6), spill <= 0.5 % (X7), M5, X2 both parts, X8, C1 over the run >= 95 %, no error, audit ok."""
    pr = res.get("pour") or {}
    it = pr.get("items") or {}
    sc_ = lambda k: (it.get(k) or {}).get("score")
    crit = {"no_error": res.get("error") is None, "audit_ok": bool((res.get("audit") or {}).get("ok")),
            "fill_65_85": pr.get("fill") is not None and 0.65 <= pr["fill"] <= 0.85,
            "spill_le_0.5pct": pr.get("spill_frac") is not None and pr["spill_frac"] <= 0.005,
            "M5": sc_("M5") == 1.0, "X2": sc_("X2") == 1.0, "X8": sc_("X8") == 1.0,
            "cyl_ge_95pct": (((res.get("metrics") or {}).get("cyl") or {}).get("E4_to_end") or 0) >= 0.95}
    return all(crit.values()), crit


def success(res: dict, cfg: dict) -> tuple[bool, dict]:
    m = res.get("metrics") or {}
    cyl = (m.get("cyl") or {}).get("grasp_to_end")
    b = m.get("bottle") or {}
    d = m.get("drift") or {}
    crit = {"no_error": res.get("error") is None, "audit_ok": bool((res.get("audit") or {}).get("ok")),
            "E3": (m.get("rubric") or {}).get("E3_s") is not None, "E4": (m.get("rubric") or {}).get("E4_s") is not None,
            "cyl_ge_95pct": cyl is not None and cyl >= 0.95,
            "lift_ge_30mm": (b.get("base_over_table_min_after_lift_mm") or 0) >= 30.0,
            "no_table_after_lift": (b.get("table_contact_frac_after_lift") if b.get("table_contact_frac_after_lift") is not None else 1) == 0,
            "drift_le_15mm_15deg": (d.get("pos_mm", 1e9) <= 15.0 and d.get("rot_deg", 1e9) <= 15.0),
            "presented": (m.get("present") or {}).get("err_mm_med") is not None}
    return all(crit.values()), crit


# ---- presentation scan (offline kinematics on the policy's private model) ---------------------------------------------
def _scan_ctx():
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.skills.executor import Plan, PlanExecutor
    from hoigenbench.tasks import load_task
    task = load_task(TASK_ID)
    env = Env(task, overrides=no_water_overrides(task))
    obs = env.reset()
    ex = PlanExecutor(env.info, Plan())
    ex.ctx.obs = obs
    ex.ctx.scene.update(obs)
    ex.ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    return env, ex.ctx


def left_comfort(ctx, wrap, base, axis, h=0.055, step=20, keep=None, w_center=3e-4, w_palm_up=1.0):
    """Best left-arm solution for holding the bottle at (base, axis) with the plan's wrap at height h, over the turn
    about the bottle axis (the palm azimuth in the canonical frame). Cost as transport.best_yaw (wrist / forearm
    centering, joint margins, palm-up). Returns (best row, rows)."""
    from hoigenbench.skills.twist import frame_view
    from hoigenbench.skills.kin import Pose
    kin = ctx.kin
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    view = frame_view(base, axis, 0.034, height=0.2)
    best, rows = None, []
    for az in range(-180, 180, step):
        g = wrap.wrist_for(view, region=(h, az))
        kin.set_commanded(ctx.cmd.targets)
        sol = kin.reachable("L", Pose(g.p, g.R), trunk=False, keep_out=keep, w_center=w_center, margin_deg=4.0,
                            iters=100)
        cc, cm = 0.0, 0.0
        mins = 1e9
        for k, v in sol.targets.items():
            if k not in J:
                continue
            lo, hi = rng[J.index(k)]
            if any(k.endswith(j) for j in ("forearm_pron", "wrist_flex", "wrist_dev")):
                cc += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
            if not k.endswith(("clav_elev", "clav_prot")):
                m = math.degrees(min(v - lo, hi - v))
                mins = min(mins, m)
                cm += max(0.0, 10.0 - m) / 10.0
        n = -g.R[:, 2]
        n = n - axis * float(n @ axis)
        up = float(n[2] / max(np.linalg.norm(n), 1e-9))
        cost = cc + cm - w_palm_up * up
        row = {"az": az, "ok": bool(sol.ok), "err_mm": round(sol.pos_err_m * 1e3, 1), "viol_mm": round(sol.keepout_violation_m * 1e3, 1),
               "cost": round(cost, 3), "palm_up": round(up, 2), "min_margin": round(mins, 1),
               "wrist": [round(math.degrees(sol.targets.get(f"L_{j}", 0.0)), 1) for j in ("forearm_pron", "wrist_flex", "wrist_dev")],
               "targets": {k: v for k, v in sol.targets.items() if k.startswith("L_")}}
        rows.append(row)
        key = (0 if sol.ok else 1, row["viol_mm"], 0.0 if sol.ok else row["err_mm"], cost)
        if best is None or key < best[0]:
            best = (key, row)
    return best[1], rows


def present_scan(xs, ys, zs, tilts, dirs, out: Path, window: bool = True, trunk_window: bool = False,
                 planner: str = "forearm") -> list[dict]:
    """Left-arm comfort (best turn) and the right arm's stroke window (twist.plan_window, the tripod on the cap of the
    presented bottle, the left arm at its solved posture) over presentations: base (chest_x + x, y, table + z), axis
    tilted `tilt` deg toward the world direction at azimuth `dir` deg (0 = +x right, -45 = right and toward the body)."""
    from hoigenbench.agents.adl.plans import bottle_pour as BP
    from hoigenbench.skills.reach import keep_outs
    env, ctx = _scan_ctx()
    sc = ctx.scene
    src, lid = sc.obj(SRC), sc.obj(LID)
    hL, hR = ctx.hands["L"], ctx.hands["R"]
    wrap = hL.shape("wrap", radius=src.radius_at(0.055), obj=src, thumb="body")
    tripod = hR.shape("tripod", radius=lid.radius_at(0.008), h=BP.TRIPOD_H)
    shL, shR = BP._link(ctx, "LeftArm"), BP._link(ctx, "RightArm")
    chest = 0.5 * (shL + shR)
    h_seat = float(sc.constants["objects"]["cap"]["h_seat"])
    koL = keep_outs(ctx, "L", exclude=(SRC, LID))
    koR = keep_outs(ctx, "R", exclude=(SRC, LID))
    t_cmd0 = ctx.cmd.targets.copy()
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for x in xs:
        for y in ys:
            for z in zs:
                for tilt in tilts:
                    for d in (dirs if tilt > 0 else dirs[:1]):
                        base = np.array([chest[0] + x, y, sc.table_z + z])
                        tv = np.array([math.cos(math.radians(d)), math.sin(math.radians(d)), 0.0])
                        R = BP._up_frame(float(tilt), toward=tv)
                        axis = R[:, 2]
                        t0 = time.perf_counter()
                        ctx.cmd.targets[:] = t_cmd0
                        bestL, _ = left_comfort(ctx, wrap, base, axis, keep=koL)
                        row = {"x": x, "y": y, "z": z, "tilt": tilt, "dir": d, "base": [round(float(v), 3) for v in base],
                               "cap": [round(float(v), 3) for v in base + axis * (h_seat + 0.008)],
                               "L": {k: v for k, v in bestL.items() if k != "targets"}}
                        if window and bestL["ok"]:
                            for k, v in bestL["targets"].items():          # the left arm at its holding posture
                                i = ctx.cmd.index.get(k)
                                if i is not None:
                                    ctx.cmd.targets[i] = v
                            from hoigenbench.skills.twist import plan_window, stroke_window
                            c = base + axis * h_seat
                            if planner in ("scan", "both"):
                                w = plan_window(ctx, "R", tripod, c, axis, BP.TRIPOD_H, trunk=False, keep_out=koR)
                                row["R_window"] = None if w is None else {"lo": w["lo"], "hi": w["hi"], "span": w["span"]}
                            if planner in ("forearm", "both"):
                                # the earlier planner (the forearm path from the best-aligned posture)
                                w = stroke_window(ctx, "R", tripod, c, axis, BP.TRIPOD_H, trunk=False, keep_out=koR)
                                row["R_window_forearm"] = None if w is None else {
                                    k: w[k] for k in ("lo", "hi", "span", "az_mid", "align_deg", "wrist_mid_deg", "edge_lo", "edge_hi")}
                            if trunk_window:
                                w2 = plan_window(ctx, "R", tripod, c, axis, BP.TRIPOD_H, trunk=True, keep_out=koR)
                                row["R_window_trunk"] = None if w2 is None else {"lo": w2["lo"], "hi": w2["hi"], "span": w2["span"]}
                        row["s"] = round(time.perf_counter() - t0, 1)
                        rows.append(row)
                        print(json.dumps(row), flush=True)
    (out / "scan.json").write_text(json.dumps(rows, indent=0))
    return rows


def pour_scan(out: Path, pazs=(0, 20, 40, 60, 80), psis=None, thetas=(55, 80, 95, 110), above: float = 0.03,
              inward: float = 0.006, trunk: bool = True, h: float = 0.055, az: float = -140.0,
              w_center: float = 3e-4, cup_xy=None, seed_log: str | None = "results/adl/gate/r2_gate_j",
              seed_t: float = 28.0, center_joints=None) -> list[dict]:
    """Left-arm posture over a pour into the cup, offline on the policy's private model. For each
    pour azimuth paz (deg, world: the horizontal direction the mouth tips toward; the bottle body is on the -u side of
    the cup) and bottle heading psi (deg, the bottle's turn about its own axis before it is tipped, i.e. where the palm
    is relative to u), the bottle is tipped by theta toward u with its mouth `inward` m past the cup's rim centre along
    u and `above` m over the rim (higher where the tipped body would come within 1 cm of the table), held with the
    plan's wrap (palm az -140 at 55 mm). IK from the previous theta's solution (continuation, trunk allowed, keep-outs
    with the bottle excluded, range centering). Per (paz, psi): margins of every left-arm joint and the trunk lean at
    each theta; the cost is the worst theta's (wrist / forearm distance from mid-range squared + joints within 10 deg of
    a stop + lean / 10 deg)."""
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import keep_outs
    from hoigenbench.skills.twist import frame_view
    env, ctx = _scan_ctx()
    sc = ctx.scene
    src, dst = sc.obj(SRC), sc.obj("cup")
    hL = ctx.hands["L"]
    wrap = hL.shape("wrap", radius=src.radius_at(h), obj=src, thumb="body")
    view = frame_view(np.zeros(3), np.array([0.0, 0, 1]), 0.034, height=0.2)
    g = wrap.wrist_for(view, region=(h, az))
    p_rel, R_rel = np.asarray(g.p, float), np.asarray(g.R, float)          # hand in the upright bottle's frame
    cst = sc.constants["objects"]
    mouth_z = float(cst[SRC]["mouth_z"])
    r_body = float(cst[SRC]["radius"])
    rim_h = float(cst["cup"]["rim_z"])
    cxy = np.asarray(cup_xy if cup_xy is not None else dst.base[:2], float)
    rim_c = np.array([cxy[0], cxy[1], sc.table_z + rim_h])
    ko = keep_outs(ctx, "L", exclude=(SRC,))
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    if seed_log:                       # start every solve from the real posture after cap-off (gate j at 28 s)
        from hoigenbench.log import Log
        lg = Log.load(REPO / seed_log)
        q_seed = np.asarray(lg["qpos"])[int(seed_t * lg.hz)]
        for k, j in enumerate(lg.meta["joint_names"]):
            i = ctx.cmd.index.get(j)
            if i is not None and (j.startswith("L_") or j.startswith(("Spine", "Chest"))):
                ctx.cmd.targets[i] = float(q_seed[k])
    t0_cmd = ctx.cmd.targets.copy()
    psis = list(range(-180, 180, 20)) if psis is None else list(psis)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for paz in pazs:
        u = np.array([math.cos(math.radians(paz)), math.sin(math.radians(paz)), 0.0])
        w = np.cross([0.0, 0, 1], u)
        for psi in psis:
            ctx.cmd.targets[:] = t0_cmd
            per = []
            for th in thetas:
                R_b = U.rot_about(w, math.radians(th)) @ U.rot_about(np.array([0.0, 0, 1]), math.radians(psi))
                ax = R_b[:, 2]
                # the lowest point of the base disc 1 cm over the table
                zf = sc.table_z + 0.01 + mouth_z * float(ax[2]) + r_body * math.sqrt(max(0.0, 1 - float(ax[2]) ** 2))
                m = rim_c + u * inward + np.array([0, 0, above])
                m[2] = max(m[2], zf)
                base = m - R_b @ np.array([0, 0, mouth_z])
                pw, Rw = base + R_b @ p_rel, R_b @ R_rel
                ctx.kin.set_commanded(ctx.cmd.targets)
                kw_c = {} if center_joints is None else {"center_joints": tuple(center_joints)}
                sol = ctx.kin.reachable("L", Pose(pw, Rw), trunk=trunk, keep_out=ko, w_center=w_center, margin_deg=4.0,
                                        iters=120, **kw_c)
                marg = {}
                cc = cm = 0.0
                for k, v in sol.targets.items():
                    if k not in J or not k.startswith("L_"):
                        continue
                    lo, hi = rng[J.index(k)]
                    mm = math.degrees(min(v - lo, hi - v))
                    marg[k[2:]] = round(mm, 1)
                    if k.endswith(("forearm_pron", "wrist_flex", "wrist_dev")):
                        cc += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
                    if not k.endswith(("clav_elev", "clav_prot")):
                        cm += max(0.0, 10.0 - mm) / 10.0
                lean = sum(abs(x) for x in sol.lean_deg.values())
                bad = (0 if sol.ok else 1) * (10.0 + sol.pos_err_m * 1e3 / 10.0) + sol.keepout_violation_m * 1e3 / 5.0
                per.append({"theta": th, "ok": bool(sol.ok), "err_mm": round(sol.pos_err_m * 1e3, 1),
                            "viol_mm": round(sol.keepout_violation_m * 1e3, 1), "mouth_z_over_rim": round(float(m[2] - rim_c[2]), 3),
                            "cost": round(cc + cm + lean / 10.0 + bad, 3), "lean": {k: round(v, 1) for k, v in sol.lean_deg.items() if abs(v) > 0.5},
                            "wrist": [round(math.degrees(sol.targets.get(f"L_{j}", 0.0)), 1) for j in ("forearm_pron", "wrist_flex", "wrist_dev")],
                            "min_margin": min(marg.values()) if marg else None,
                            "min_joint": min(marg, key=marg.get) if marg else None,
                            "arm_deg": {k[2:]: round(math.degrees(v), 1) for k, v in sol.targets.items()
                                        if k.startswith("L_") and not any(f in k for f in ("thumb", "index", "middle", "ring", "pinky"))},
                            "margins": marg})
                for k, v in sol.targets.items():                 # continuation: the next theta starts here
                    i = ctx.cmd.index.get(k)
                    if i is not None:
                        ctx.cmd.targets[i] = v
            row = {"paz": paz, "psi": psi, "cost": round(max(r_["cost"] for r_ in per), 3),
                   "all_ok": all(r_["ok"] for r_ in per), "per": per}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("paz", "psi", "cost", "all_ok")} | {"wr": [r_["wrist"] for r_ in per], "mm": [r_["min_margin"] for r_ in per], "mj": [r_["min_joint"] for r_ in per]}), flush=True)
    rows.sort(key=lambda r_: (not r_["all_ok"], r_["cost"]))
    (out / "pour_scan.json").write_text(json.dumps(rows, indent=0))
    return rows


# ---- one run --------------------------------------------------------------------------------------------------------------
def run_one(seed: int = 0, tag: str = "dev", cfg: dict | None = None, water: bool = False, video: bool = False,
            keyframes: list[float] | None = None, max_t: float = 40.0, out: Path | None = None) -> dict:
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.runner import run_policy
    from hoigenbench.skills.audit import audit_run
    from hoigenbench.tasks import load_task
    cfg_in = dict(cfg or {})
    cfg = merge(DEFAULT, cfg_in)
    out = Path(out) if out is not None else RESULTS / tag / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    task = load_task(TASK_ID)
    ov = overrides_for(task, seed, water, max_t, cap_off=cfg["mode"] == "pour", bottle_d=float(cfg["bottle_dxy"]),
                       cup_d=float(cfg["cup_dxy"]))
    env = Env(task, overrides=ov, workdir=out)
    if cfg["mode"] == "pour":                        # RIG: the cap already off, on the table where r2_gate_j put it
        from hoigenbench.harness.build import _install_rig
        _install_rig(env, {LID: {"xy": list(cfg["cap_xy"]), "z": 0.0005, "yaw": 0.0}}, 24)
    env.reset()
    try:            # the classified audit of this run's compiled model, at the initial state (as devrun / run_gate do;
        aud = audit_run(env.model, env, env.info)    # the envelope checks read the object poses)
    except Exception as e:                           # noqa: BLE001
        aud = {"ok": False, "error": repr(e)}
    Pol = make_policy_class()
    env.info["dev_args"] = {"log_dir": str(out), "left_cfg": cfg_in}
    pol = Pol(env.info)
    rig = TorqueRig(env, pol, cfg["torque"]) if cfg["mode"] == "torque" else None
    if cfg["mode"] == "pour" and cfg.get("rescrew") == "torque":
        rig = TorqueRig(env, pol, cfg["rescrew_torque"], start_step="L_place", start_on="done")
    err = None
    try:
        log = run_policy(task, pol, out, env=env, max_seconds=max_t, video=video,
                         video_cams=["cam_hands", "cam_side"] if video else None, keyframes=keyframes,
                         keyframe_cams=["cam_hands", "cam_side", "hand_left"] if keyframes else None,
                         dev_args={"log_dir": str(out), "left_cfg": cfg_in})
        err = log.meta.get("error")
    except Exception as e:                           # noqa: BLE001
        err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    plan_log = json.loads((out / "plan_log.json").read_text()) if (out / "plan_log.json").exists() else {}
    res = {"seed": seed, "tag": tag, "water": water, "mode": cfg["mode"],
           "rig": (cfg["mode"] == "torque") or (cfg["mode"] == "pour" and
                                                 ("cap starts off the threads, on the table at cap_xy" +
                                                  ("; torque on the set-down bottle" if cfg.get("rescrew") == "torque" else ""))),
           "cfg": cfg_in, "error": err, "bottle_xy": list(seed_xy(seed)),
           "audit": {"ok": aud.get("ok"), "counts": aud.get("counts"), "n_violations": len(aud.get("violations", [])),
                     "violations": [str(v)[:300] for v in aud.get("violations", [])][:5]},
           "wall_s": round(time.perf_counter() - wall0, 1)}
    try:
        res["metrics"] = analyse(out, plan_log, cfg)
        if cfg["mode"] == "pour":
            res["pour"] = analyse_pour(out, plan_log, cfg)
    except Exception as e:                           # noqa: BLE001
        res["analysis_error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    if rig is not None:
        w = np.array([x[1] for x in rig.log])
        rc = rig.cfg
        res["rig_torque"] = {"tau": rc["tau"], "F": rc["F"], "loaded_s": round(float((w > 0).sum()) / 60.0, 2),
                             "t0": rig.t0}
    res["success"], res["criteria"] = success_pour(res) if cfg["mode"] == "pour" else success(res, cfg)
    try:
        (out / "scene.xml").unlink()
    except OSError:
        pass
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_js))
    m = res.get("metrics") or {}
    if cfg["mode"] == "pour":
        pr = res.get("pour") or {}
        print(f"[pour] {tag} s{seed}: success {res['success']} failed {[k for k, v in (res.get('criteria') or {}).items() if not v]} "
              f"fill {pr.get('fill')} spill {pr.get('spill_n')} ({pr.get('spill_by_phase')}) M5 {pr.get('M5_mouth_over_rim_mm')} "
              f"E9/E10/E11 {pr.get('events_s')} drift {pr.get('X2')} err {err and str(err)[:200]} wall {res['wall_s']}s", flush=True)
    print(f"[left] {tag} s{seed}: success {res['success']} cyl {(m.get('cyl') or {}).get('grasp_to_end')} "
          f"E3 {(m.get('rubric') or {}).get('E3_s')} E4 {(m.get('rubric') or {}).get('E4_s')} steps {m.get('steps')} "
          f"err {err and str(err)[:200]} wall {res['wall_s']}s", flush=True)
    return res


def run_resume(snapshot: str | None, tag: str, sets: dict, seconds: float = 30.0, keyframes: list | None = None,
               video: bool = False, cup_seed: int | None = None, cup_d: float = 0.01) -> dict:
    """The REAL plan (agents/adl/drink_water_policy.py, bottle_pour.build_plan) resumed from a snapshot of the
    official scene (e.g. a post-E8 state: cup wrapped by the right hand, the open bottle presented), with the
    plan's dev keys in `sets` (plan.start_at, plan.resume_restart, plan.pour_kw, plan.place_kw, ...), through the
    official runner; results/adl/pour/runs/<tag>/ with the pour analysis (analyse_pour). The log starts at the snapshot
    (events before it are not in it: E3 / E4 / E8 are taken from the snapshot's own run when known)."""
    from hoigenbench.sim.runner import load_policy, run_policy
    from hoigenbench.skills.audit import audit_run
    from hoigenbench.sim.env import Env
    from hoigenbench.tasks import load_task
    out = RESULTS.parent / "pour" / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    task = load_task(TASK_ID)
    pol = load_policy(str(REPO / "hoigenbench" / "agents" / "adl" / "drink_water_policy.py"))
    dev = {"log_dir": str(out), **sets}
    err = None
    ov = None
    if snapshot is None and cup_seed is not None and int(cup_seed) >= 0:   # full dev run from t = 0, cup +-cup_d (seed < 0: nominal scene)
        ov = overrides_for(task, int(cup_seed), True, seconds, bottle_d=0.0, cup_d=cup_d)
        ov.pop("episode", None)
    try:
        log = run_policy(task, pol, out, start=snapshot, max_seconds=seconds, dev_args=dev, keyframes=keyframes, overrides=ov,
                         keyframe_cams=["cam_hands", "cam_side"] if keyframes else None, video=video,
                         video_cams=["cam_hands", "cam_side"] if video else None)
        err = log.meta.get("error")
    except Exception as e:                           # noqa: BLE001
        err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    try:
        env = Env(task)
        env.reset()
        aud = audit_run(env.model, env, env.info)
    except Exception as e:                           # noqa: BLE001
        aud = {"ok": False, "error": repr(e)}
    plan_log = json.loads((out / "plan_log.json").read_text()) if (out / "plan_log.json").exists() else {}
    res = {"tag": tag, "snapshot": snapshot, "cup_seed": cup_seed, "overrides": ov, "sets": sets, "error": err,
           "audit": {"ok": aud.get("ok")},
           "note": "resumed log: events before the snapshot (E3, E4, E8) are not in it, so C1 / X2 / X5 / C5 here are "
                   "computed on the resumed window only; X2 drift is reported from the pour's own measure",
           "wall_s": round(time.perf_counter() - wall0, 1)}
    try:
        res["pour"] = analyse_pour(out, plan_log, {})
    except Exception as e:                           # noqa: BLE001
        res["analysis_error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    try:
        (out / "scene.xml").unlink()
    except OSError:
        pass
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_js))
    pr = res.get("pour") or {}
    print(f"[resume] {tag}: fill {pr.get('fill')} spill {pr.get('spill_n')} {pr.get('spill_by_phase')} {pr.get('spill_by_zone')} "
          f"M5 {pr.get('M5_mouth_over_rim_mm')} / own {pr.get('M5_own_mm')} events {pr.get('events_s')} X2 {pr.get('X2')} place {pr.get('place')} "
          f"err {err and str(err)[:300]} wall {res['wall_s']} s", flush=True)
    return res


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return str(o)


def _job(args):
    seed, tag, cfg, water, video, max_t = args
    try:
        return run_one(seed, tag, cfg, water=water, video=video, max_t=max_t)
    except Exception as e:                           # noqa: BLE001
        return {"seed": seed, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()}


def summary(tag: str | None = None) -> str:
    lines = []
    for tdir in sorted(p for p in RESULTS.iterdir() if p.is_dir()) if RESULTS.exists() else []:
        if tag and tdir.name != tag:
            continue
        rows = [json.loads((sd / "metrics.json").read_text()) for sd in sorted(tdir.iterdir(), key=lambda p: (len(p.name), p.name))
                if (sd / "metrics.json").exists()]
        if not rows:
            continue
        lines.append(f"\n### {tdir.name} ({rows[0].get('mode')}, water {rows[0].get('water')})\n")
        lines.append("| seed | success | failed | cyl grasp->end | E3 / E4 s | palm N med / on | thumb / idx / mid / ring / lit N med | "
                     "GF/LF | lift min mm | table frac | drift mm / deg / axial | present err mm / tilt | wrist flex / dev | "
                     "self-contact N | reach LDLJ / peaks |")
        lines.append("|" + "---|" * 15)
        for r in rows:
            m = r.get("metrics") or {}
            f = m.get("forces_hold") or {}
            g = lambda k, q="med": (f.get(k) or {}).get(q)
            bt, d, pr, arm = m.get("bottle") or {}, m.get("drift") or {}, m.get("present") or {}, m.get("arm") or {}
            rb, mo = m.get("rubric") or {}, (m.get("motion") or {}).get("reach") or {}
            failed = [k for k, v in (r.get("criteria") or {}).items() if not v]
            lines.append(f"| {r['seed']} | {r.get('success')} | {', '.join(failed) or '-'} | {(m.get('cyl') or {}).get('grasp_to_end')} | "
                         f"{rb.get('E3_s')} / {rb.get('E4_s')} | {g('palm')} / {g('palm', 'on_frac')} | "
                         f"{g('thumb')} / {g('index')} / {g('middle')} / {g('ring')} / {g('little')} | {f.get('GF_LF_med')} | "
                         f"{bt.get('base_over_table_min_after_lift_mm')} | {bt.get('table_contact_frac_after_lift')} | "
                         f"{d.get('pos_mm')} / {d.get('rot_deg')} / {d.get('axial_turn_deg_max')} | {pr.get('err_mm_med')} / {pr.get('tilt_deg_med')} | "
                         f"{(arm.get('wrist_flex') or {}).get('med')} / {(arm.get('wrist_dev') or {}).get('med')} | "
                         f"{(m.get('self_contact') or {}).get('L_arm_trunk_max_N')} | {mo.get('ldlj')} / {mo.get('peaks')} |")
    txt = "\n".join(lines)
    if RESULTS.exists() and not tag:
        (RESULTS / "summary.md").write_text(txt + "\n")
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "matrix", "summary", "scan", "reanalyse", "pourscan", "resume", "reanalyse_pour", "full", "specpour"))
    ap.add_argument("--from", dest="snap", default=None, help="resume: snapshot of the official scene")
    ap.add_argument("--set", action="append", default=[], help="resume: plan dev key=json (e.g. plan.start_at=L_pour)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--water", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--keyframes", default="")
    ap.add_argument("--max-t", type=float, default=40.0)
    ap.add_argument("--grid", default="{}", help="scan: JSON {xs, ys, zs, tilts, dirs, window, trunk_window}")
    a = ap.parse_args(argv)
    cfg = json.loads(a.cfg)
    if a.cmd == "scan":
        g = {"xs": [-0.06, -0.03, 0.0, 0.03], "ys": [0.0, 0.06, 0.12], "zs": [0.04, 0.08], "tilts": [0, 15, 30, 45, 60],
             "dirs": [-45, 0], "window": True, "trunk_window": False, "planner": "forearm", **json.loads(a.grid)}
        present_scan(g["xs"], g["ys"], g["zs"], g["tilts"], g["dirs"], RESULTS / "present_scan" / a.tag,
                     window=g["window"], trunk_window=g["trunk_window"], planner=g["planner"])
        return 0
    if a.cmd == "specpour":                         # the pour analysis on a harness spec run (results/harness/<spec>/<tag>)
        spec_name = a.snap or "pour_body"
        base = REPO / "results" / "harness" / spec_name / a.tag
        rows = []
        for d in sorted(base.glob("seed*"), key=lambda q: int(q.name[4:])):
            if not (d / "log.npz").exists():
                continue
            pl = json.loads((d / "plan_log.json").read_text())
            pr = analyse_pour(d, pl, {})
            m = json.loads((d / "metrics.json").read_text())
            (d / "pour_metrics.json").write_text(json.dumps(pr, indent=1, default=_js))
            rows.append({"seed": int(d.name[4:]), "split": m.get("split"), "harness_success": m.get("success"),
                         "failed": [k for k, v in (m.get("criteria") or {}).items() if not v], **{k: pr.get(k) for k in (
                             "fill", "spill_n", "spill_by_phase", "spill_by_zone", "M5_mouth_over_rim_mm", "M5_own_mm",
                             "pour_duration_s", "peak_tilt_deg", "stream_mouth_err_mm", "cup_moved_mm", "X2", "place")},
                         "pour_arm_min_margin": {j: (pr.get("pour_arm") or {}).get(j, {}).get("min_margin")
                                                 for j in ("forearm_pron", "wrist_flex", "wrist_dev", "shoulder_rot", "elbow_flex")},
                         "trunk_max": pr.get("pour_trunk_max_abs_deg", {}).get("Spine1_flex"),
                         "items": {k: (v or {}).get("score") for k, v in (pr.get("items") or {}).items()}})
            print(json.dumps(rows[-1], default=_js))
        (base / "pour_summary.json").write_text(json.dumps(rows, indent=1, default=_js))
        return 0
    if a.cmd == "reanalyse_pour":                    # recompute metrics.json["pour"] of resumed runs (results/adl/pour/runs/<tag>)
        for tg in a.tag.split(","):
            d = RESULTS.parent / "pour" / "runs" / tg
            f = d / "metrics.json"
            res = json.loads(f.read_text()) if f.exists() else {"tag": tg}
            res["pour"] = analyse_pour(d, json.loads((d / "plan_log.json").read_text()), {})
            res.pop("analysis_error", None)
            f.write_text(json.dumps(res, indent=1, default=_js))
            pr = res["pour"]
            print(f"[reanalyse] {tg}: fill {pr.get('fill')} spill {pr.get('spill_n')} {pr.get('spill_by_phase')} "
                  f"{pr.get('spill_by_zone')} M5 {pr.get('M5_mouth_over_rim_mm')} / own {pr.get('M5_own_mm')} events {pr.get('events_s')} place {pr.get('place')}")
        return 0
    if a.cmd in ("resume", "full"):
        sets = {}
        for kv in a.set:
            k, _, v = kv.partition("=")
            try:
                sets[k] = json.loads(v)
            except Exception:                        # noqa: BLE001
                sets[k] = v
        kf = [float(x) for x in a.keyframes.split(",") if x.strip()] or None
        if a.cmd == "full":                          # the whole plan from t = 0 (dev, not an official gate), cup +-1 cm
            run_resume(None, a.tag, sets, seconds=a.max_t, keyframes=kf, video=a.video, cup_seed=a.seed)
        else:
            run_resume(a.snap, a.tag, sets, seconds=a.max_t, keyframes=kf, video=a.video)
        return 0
    if a.cmd == "pourscan":
        g = json.loads(a.grid)
        pour_scan(RESULTS.parent / "pour" / "scan" / a.tag, **g)
        return 0
    if a.cmd == "reanalyse":                         # recompute metrics.json of a tag's runs with the current analysis
        for sd in sorted((RESULTS / a.tag).iterdir()):
            f = sd / "metrics.json"
            if not f.exists() or not (sd / "log.npz").exists():
                continue
            res = json.loads(f.read_text())
            cfg_r = merge(DEFAULT, res.get("cfg") or {})
            res["metrics"] = analyse(sd, json.loads((sd / "plan_log.json").read_text()), cfg_r)
            res["success"], res["criteria"] = success(res, cfg_r)
            f.write_text(json.dumps(res, indent=1, default=_js))
            print(sd.name, res["success"], [k for k, v in res["criteria"].items() if not v])
        print(summary(a.tag))
        return 0
    if a.cmd == "run":
        kf = [float(x) for x in a.keyframes.split(",") if x.strip()] or None
        r = run_one(a.seed, a.tag, cfg, water=a.water, video=a.video, keyframes=kf, max_t=a.max_t)
        print(json.dumps({k: r.get(k) for k in ("success", "criteria", "error", "metrics", "rig_torque", "analysis_error")},
                         indent=1, default=_js))
        return 0
    if a.cmd == "matrix":
        seeds = [int(s) for s in a.seeds.split(",")]
        jobs = [(s, a.tag, cfg, a.water, a.video, a.max_t) for s in seeds]
        if a.jobs > 1:
            from multiprocessing import get_context
            with get_context("spawn").Pool(min(a.jobs, 3)) as pool:
                res = pool.map(_job, jobs)
        else:
            res = [_job(j) for j in jobs]
        for r in res:
            print(r.get("seed"), r.get("success"), r.get("error") and str(r.get("error"))[:300])
        print(summary(a.tag))
        return 0
    print(summary(None if a.tag in ("all", "") else a.tag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
