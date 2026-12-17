"""Small-object pinch harness (B2b): a free 3 g cap on the table -> reach -> tripod pinch -> lift 5 cm -> carry 15 cm
-> place upright -> release, on the drink_water body and objects, through the REAL skill layers.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.adl_b2b_harness pinch --seeds 0,1,2 \
        --tag base [--cfg '{"h": 0.008, "grip": "regulator"}'] [--jobs 2]
    ... summary --tag base

What is REAL: the seated SMPL-X neutral body (task.yaml's `body: {preset: v3}`, assist off), its right arm and hand
under the PD servos, every contact, the task's own objects as task.yaml builds them (bottle neck_version 2 +
smooth_walls, cup smooth_walls); the skills (Reach / Release, TripodPinch / PinchHold / PinchCarry,
Lift / Carry / Place where the config asks) run under the ADL PlanExecutor on what a policy sees, on
the library's layers (SceneModel / Kin / HandModel, via b1_standin.install). What is a RIG (labelled in every
metrics.json): the cap is placed on the table at reset (an initial condition: in drink_water it starts on the bottle);
the bottle stays on its spot without water (fill_as_mass). Nothing touches the cap but the hand and the table; the
classified audit (skills.audit.audit_run) of the compiled model is written next to every result.

Seeds: the cap spot (0.17, 0.12) +-1 cm and its yaw (adl_b2_harness.seed_offsets, same draws as the B2 harness); 0-2 are
used while tuning, 10-14 are held out. Results: results/adl/pinch/<tag>/seed<k>/{metrics,trace}.json + summary.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "adl" / "pinch"
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")

DEFAULT = {
    "h": 0.008,                  # pad height on the 16 mm skirt (m)
    "az": -90.0,                 # thumb azimuth about the cap axis (deg; -90 = toward the person; null = the plan's
                                 # way: the shape's default az for the reach, the pinch keeps the reach's)
    "preload": [0.004, 0.004],   # tripod shape preload (thumb, fingers)
    "shape": {},                 # extra HandModel.shape options (axis_tilt_deg, ...)
    "pre_standoff": 0.07,        # the reach ends this far up the approach axis; the pinch descends (B2: 3.5 cm flicked)
    "pinch": {"grip": 0.3, "squeeze": 0.3},      # TripodPinch kwargs
    "chain": "pinchcarry",       # "pinchcarry": PinchCarry lift / carry / place; "b1": PinchHold + B1 Lift/Carry/Place
    "grip": "regulator",         # PinchCarry / PinchHold grip_mode
    "carry_kw": {},              # extra PinchCarry kwargs (all three phases)
    "hold_kw": {},               # PinchHold kwargs (chain b1)
    "lift": 0.05, "lift_T": 0.8, "carry": [-0.14, -0.05], "carry_T": None, "place_T": 1.0,
    "release": "pinch",          # "pinch": pinch.PinchRelease; "b1": grasp.Release; "h": adl_b2_harness.HRelease
    "body": {},                  # body overrides (e.g. {"grip_floor": "0.02"})
    "cap_spot": [0.17, 0.12],
    "seconds": 16.0,
    "stills": False,             # primitive-only PNG stills (hand camera) at step starts / ends and pinch events
}


def seed_offsets(seed: int) -> dict:
    rng = np.random.default_rng(1000 + seed)
    return {"dxy": rng.uniform(-0.01, 0.01, 2), "yaw": rng.uniform(-math.pi, math.pi)}


def build_env(seed: int, out: Path, cfg: dict):
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    objs = copy.deepcopy(task.spec["scene"]["objects"])
    for o in objs:
        if o["type"] == "threaded_bottle":
            o["params"] = {**o.get("params", {}), "engaged": False}       # the cap is off (RIG initial condition)
    ov = {"scene": {"objects": objs}, "assist": False,
          "episode": {"duration_s": float(cfg["seconds"]) + 5.0, "settle_s": 0.5, "seed": int(seed)}}
    if cfg.get("body"):
        ov["body"] = {**task.spec.get("body", {}), **cfg["body"]}
    ov = no_water_overrides(task, ov)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="body.limits")
        sc = build_scene(task, ov)
    env = Env(task, scene=sc, workdir=out / "ws")
    return task, ov, env


def place_cap(env, seed: int, cfg: dict) -> tuple[dict, list]:
    """RIG initial condition: the free cap upright on the table at the seed's spot; settle 0.4 s at the initial
    targets."""
    import mujoco
    from hoigenbench.sim.objects._geom import quat_z
    m, d = env.model, env.data
    so = seed_offsets(seed)
    jc = m.joint("cap_free")
    qa, va = m.jnt_qposadr[jc.id], m.jnt_dofadr[jc.id]
    z_t = float(env.info["constants"]["table"]["z_top"])
    spot = np.array([cfg["cap_spot"][0] + so["dxy"][0], cfg["cap_spot"][1] + so["dxy"][1], z_t + 0.0005])
    d.qpos[qa:qa + 3] = spot
    d.qpos[qa + 3:qa + 7] = quat_z(so["yaw"])
    d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)
    a0 = {"targets": np.asarray(env.info["init_targets"]).copy()}
    obs = None
    for _ in range(24):
        obs = env.step(a0)
    return obs, spot.tolist()


# =====================================================================================================================
# the plan
# =====================================================================================================================
def build_plan(ctx, cfg: dict, spot: list):
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.grasp import Release
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Carry, Lift, Place
    from hoigenbench.validation.adl_b2_harness import HRelease, HWait
    O = "cap"
    cap = ctx.scene.obj(O)
    h, az = float(cfg["h"]), (None if cfg["az"] is None else float(cfg["az"]))
    shape = ctx.hands["R"].shape("tripod", radius=cap.radius_at(h), h=h, preload=tuple(cfg["preload"]), **cfg["shape"])
    z_t = float(ctx.scene.table_z)
    place_xy = np.array(spot[:2]) + np.array(cfg["carry"])

    from hoigenbench.skills.reach import level, quat_mat

    def Rlev(c):                                 # upright, keeping the cap's current yaw (it is axisymmetric)
        return level(quat_mat(c.scene.obj(O).quat))

    def lifted_goal(c):
        o = c.scene.obj(O)
        return Pose(np.array([o.pos[0], o.pos[1], z_t + cfg["lift"]]), Rlev(c))

    def carry_goal(c):
        return Pose(np.array([place_xy[0], place_xy[1], z_t + cfg["lift"]]), Rlev(c))

    def place_goal(c):
        return Pose(np.array([place_xy[0], place_xy[1], z_t - 0.002]), Rlev(c))

    if cfg["pre_standoff"]:
        goal_pre = lambda c: shape.wrist_for(c.scene.obj(O), region=(h, az), standoff=cfg["pre_standoff"])
    else:                                       # the plan's way: the reach goes to the contact pose itself
        goal_pre = lambda c: shape.wrist_for(c.scene.obj(O), region=(h, az))
    steps = [
        Step("reach", Reach("R", goal=goal_pre, shape=shape, size=2 * cap.radius_at(h), obj=O, standoff=0.05,
                            stiff_arrive=1.0), lane="R"),
        Step("pinch", TripodPinch("R", O, shape, **({} if az is None else {"az": az}), **cfg["pinch"]), lane="R",
             after="reach"),
    ]
    st = lambda c, name: c.blackboard.get("steps", {}).get(name)
    if cfg["chain"] == "pinchcarry":
        kw = dict(shape=shape, grip_mode=cfg["grip"], **cfg["carry_kw"])
        steps += [
            Step("lift", PinchCarry("R", O, lifted_goal, T=cfg["lift_T"], **kw), lane="R", after="pinch"),
            Step("carry", PinchCarry("R", O, carry_goal, T=cfg["carry_T"], **kw), lane="R", after="lift"),
            Step("place", PinchCarry("R", O, place_goal, T=cfg["place_T"], lower_to_contact=True, **kw), lane="R",
                 after="carry"),
        ]
    else:
        steps += [
            Step("hold", PinchHold("R", O, shape, grip_mode=cfg["grip"], **cfg["hold_kw"]), lane="R_hand", after="pinch",
                 until=lambda c: st(c, "place") == "done"),
            Step("lift", Lift("R", O, dz=cfg["lift"], T=cfg["lift_T"]), lane="R", after="pinch"),
            Step("carry", Carry("R", O, goal=carry_goal, T=cfg["carry_T"], hold_T=0.0), lane="R", after="lift",
                 overlap_s=0.2),
            Step("place", Place("R", O, spot_xy=place_xy, T=cfg["place_T"]), lane="R", after="carry", overlap_s=0.2),
        ]
    rel = {"b1": lambda: Release("R", O, shape), "h": lambda: HRelease("R", O, shape),
           "pinch": lambda: PinchRelease("R", O, shape, **cfg.get("release_kw", {}))}[cfg["release"]]()
    steps += [Step("release", rel, lane="R", after="place",
                   when=(lambda c: st(c, "hold") in ("done", "failed", "skipped")) if cfg["chain"] != "pinchcarry" else None),
              Step("settle", HWait(0.8), lane="R", after="release")]
    return Plan(*steps), shape, place_xy


# =====================================================================================================================
# one run
# =====================================================================================================================
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return repr(x)


def tilt_deg(q) -> float:
    from hoigenbench.skills._b2util import quat_to_mat
    return float(math.degrees(math.acos(float(np.clip(quat_to_mat(q)[2, 2], -1, 1)))))


def run_pinch(seed: int, out: Path, cfg: dict, log=print) -> dict:
    from hoigenbench.agents.adl.harness.b1_standin import install
    from hoigenbench.agents.adl.measure import __name__ as _m  # noqa: F401  (import check only)
    from hoigenbench.sim.env import SimulationError
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills.context import SkillContext
    from hoigenbench.skills.executor import Plan, PlanExecutor, StepState
    cfg = {**DEFAULT, **(cfg or {})}
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    task, ov, env = build_env(seed, out, cfg)
    try:
        from hoigenbench.skills.audit import audit_run
        aud = audit_run(env.model, env)
    except Exception as e:                                  # pragma: no cover
        aud = {"ok": None, "error": repr(e)}
    env.reset()
    obs, spot = place_cap(env, seed, cfg)
    info = env.info
    scene, kin, hands, layers = install(info, obs)
    ctx = SkillContext(info=info, scene=scene, kin=kin, hands=hands, dt=1.0 / float(info["control_hz"]))
    ex = PlanExecutor(info, Plan(), ctx=ctx)
    ctx.obs, ctx.t = obs, float(obs["t"])
    plan, shape, place_xy = build_plan(ctx, cfg, spot)
    ex.plan = plan
    ex.state = {s.name: StepState() for s in plan.steps}
    ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
    ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
    L, Oi, J = info["link_names"], info["object_names"], info["joint_names"]
    hi, ci = L.index("RightHand"), Oi.index("cap")
    th_i = [J.index("R_" + j) for j in THUMB]
    th_rng = np.degrees(np.asarray(info["joint_ranges"], float)[th_i])
    z_t = float(scene.table_z)
    trace = []
    err = None
    stills = None
    if cfg.get("stills"):
        from hoigenbench.validation.adl_b2_harness import Stills
        stills = Stills(env, out, cams=("hand_right",))
    n_marks = 0
    n = int(cfg["seconds"] * info["control_hz"])
    t_pol = 0.0
    for k in range(n):
        t1 = time.perf_counter()
        ctx.kin.sync(obs["mj_qpos"])
        a = ex.tick(obs)
        t_pol += time.perf_counter() - t1
        if a is None:
            break
        try:
            obs = env.step(a)
        except SimulationError as e:
            err = repr(e)
            break
        tips = U.tip_forces(ctx, "R", "cap")
        ok, inf = U.tripod_state(ctx, "R", "cap", 0.0152)
        q_meas = hands["R"].measured(obs)
        th_ok, viol = shape.thumb_ok(q_meas)
        others = {l: round(f, 2) for l, f in ((c["a"] if c["b"] == "cap" else c["b"], float(c["force"])) for c in obs["contacts"]
                                               if "cap" in (c["a"], c["b"])) if l.startswith("RightHand") and f > 0.05}
        gd = ctx.blackboard.get("grip_diag_cap") or {}
        trace.append({
            "t": round(float(obs["t"]), 4), "hand_p": obs["link_pos"][hi].tolist(), "hand_q": obs["link_quat"][hi].tolist(),
            "cap_p": obs["obj_pos"][ci].tolist(), "cap_q": obs["obj_quat"][ci].tolist(),
            "tips": [round(tips.get(f, 0.0), 3) for f in ("thumb", "index", "middle")], "tripod": bool(ok),
            "gap": inf["gap_deg"], "rho_mm": inf.get("rho_mm"), "links": others,
            "cap_table_N": round(ctx.scene.contact_force("cap", "table"), 3),
            "hand_table_N": round(sum(float(c["force"]) for c in obs["contacts"] if "table" in (c["a"], c["b"]) and
                                      (c["a"] + c["b"]).count("RightHand")), 3),
            "thumb_ok": bool(th_ok), "thumb_deg": np.degrees(np.asarray(obs["qpos"], float)[th_i]).round(1).tolist(),
            "grip": np.asarray(obs["grip"][:3]).round(3).tolist(),
            "active": [s for s, st in ex.state.items() if st.status == "active"],
            "gd": {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in gd.items() if k_ in ("F_goal", "alpha", "e", "af", "ef", "mode")},
        })
        if stills is not None:
            for mk in ctx.log[n_marks:]:
                if mk.get("event") in ("start", "done", "failed", "contact", "lost", "placed", "arrived", "disturbed"):
                    stills.shoot(f"{obs['t']:05.2f}_{mk.get('step') or mk.get('skill')}_{mk.get('event')}")
            if k % 15 == 0 and any(s_ in trace[-1]["active"] for s_ in ("pinch",)):
                stills.shoot(f"{obs['t']:05.2f}_pinch_tick")
        n_marks = len(ctx.log)
        if k % 120 == 0:
            log(f"[s{seed}] t={obs['t']:.1f} active={trace[-1]['active']} tips={trace[-1]['tips']} "
                f"cap_z={obs['obj_pos'][ci][2] - z_t:.3f} tilt={tilt_deg(obs['obj_quat'][ci]):.1f}")
    # ---- metrics ----------------------------------------------------------------------------------------------------
    summ = ex.summary()
    steps = {k_: v["status"] for k_, v in summ.items()}
    res = {"seed": seed, "cfg": cfg, "layers": layers, "rig": "cap placed on the table at reset (initial condition); "
           "bottle without water (fill_as_mass); everything else real", "cap_spot": spot, "place_xy": place_xy.tolist(),
           "body": info.get("body"), "audit": {"ok": aud.get("ok"), "n_violations": len(aud.get("violations", []) or []),
                                               "violations": (aud.get("violations", []) or [])[:10]},
           "steps": steps, "error": err}
    t = np.array([r["t"] for r in trace])
    tips = np.array([r["tips"] for r in trace]) if trace else np.zeros((0, 3))
    cap_p = np.array([r["cap_p"] for r in trace])
    tilt = np.array([tilt_deg(r["cap_q"]) for r in trace])

    def win(name):
        s = summ.get(name, {})
        if s.get("t_start") is None or not len(t):
            return None
        a = int(np.searchsorted(t, s["t_start"]))
        b = int(np.searchsorted(t, s["t_end"])) if s.get("t_end") is not None else len(t) - 1
        return slice(a, max(a + 1, b))

    from hoigenbench.agents.adl.harness.b1_harness import phase_motion
    hp = np.array([r["hand_p"] for r in trace]) if trace else np.zeros((0, 3))
    for name in ("reach", "pinch", "hold", "lift", "carry", "place", "release"):
        w = win(name)
        if w is None:
            continue
        rr = trace[w]
        res[name] = {"t0": float(t[w][0]), "T": float(t[w][-1] - t[w][0]),
                     "tip_N_mean": tips[w].mean(0).round(2).tolist(), "tip_N_min": tips[w].min(0).round(2).tolist(),
                     "tip_N_max": tips[w].max(0).round(2).tolist(),
                     "tripod_frac": round(float(np.mean([r["tripod"] for r in rr])), 3),
                     "thumb_ok_frac": round(float(np.mean([r["thumb_ok"] for r in rr])), 3),
                     "cap_tilt_max_deg": round(float(tilt[w].max()), 1),
                     "motion": phase_motion(t, hp, float(t[w][0]), float(t[w][-1]))}
    # cap held in the hand: slip of the cap in the hand frame, from the pinch's end to the place
    wl, wp = win("lift"), win("place")
    if wl is not None:
        a = wl.start
        b = (wp.stop if wp is not None else len(t) - 1)
        rel = []
        for r in trace[a:b]:
            Rh = U.quat_to_mat(r["hand_q"])
            rel.append(Rh.T @ (np.array(r["cap_p"]) - np.array(r["hand_p"])))
        rel = np.array(rel)
        res["in_hand"] = {"slip_mm_max": round(float(np.max(np.linalg.norm(rel - rel[0], axis=1)) * 1e3), 1) if len(rel) else None,
                          "tilt_max_deg": round(float(tilt[a:b].max()), 1) if b > a else None,
                          "lifted_max_mm": round(float((cap_p[:, 2].max() - z_t) * 1e3), 1)}
    if trace:
        th = np.array([r["thumb_deg"] for r in trace])
        held = (tips >= 0.3).sum(1) >= 2
        if held.any():
            marg = np.minimum(th[held] - th_rng[:, 0], th_rng[:, 1] - th[held])
            res["thumb"] = {"ok_frac_held": round(float(np.mean([r["thumb_ok"] for r, hh in zip(trace, held) if hh])), 3),
                            "min_margin_deg": {j: round(float(marg[:, i].min()), 1) for i, j in enumerate(THUMB)},
                            "mean_deg": {j: round(float(th[held][:, i].mean()), 1) for i, j in enumerate(THUMB)}}
        end = trace[-1]
        final_xy = np.array(end["cap_p"][:2])
        res["final"] = {"cap_z_above_table_mm": round(float(end["cap_p"][2] - z_t) * 1e3, 1),
                        "cap_tilt_deg": round(tilt[-1], 1), "place_err_mm": round(float(np.linalg.norm(final_xy - place_xy) * 1e3), 1),
                        "hand_on_cap": bool(end["links"]), "lifted_max_mm": round(float((cap_p[:, 2].max() - z_t) * 1e3), 1)}
        res["success"] = bool(steps.get("release") == "done" and res["final"]["cap_tilt_deg"] < 10.0
                              and res["final"]["place_err_mm"] < 30.0 and not res["final"]["hand_on_cap"]
                              and res["final"]["lifted_max_mm"] >= 0.7e3 * cfg["lift"]
                              and abs(res["final"]["cap_z_above_table_mm"]) < 3.0)
    else:
        res["success"] = False
    # where it failed
    res["fail"] = next(({"step": k_, "note": v.get("note"), "t": v.get("t_end")} for k_, v in summ.items() if v["status"] == "failed"), None)
    res["marks"] = [m for m in ctx.log if m.get("event") not in ("start",)][-60:]
    res["timing"] = {"wall_s": round(time.perf_counter() - wall0, 1), "policy_s": round(t_pol, 1),
                     "sim_s": round(float(t[-1] - t[0]), 2) if len(t) else 0.0}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "trace.json").write_text(json.dumps(trace[::2], default=_jsonable))
    log(f"[s{seed}] success={res['success']} steps={steps} final={res.get('final')} fail={res['fail']}")
    return res



# =====================================================================================================================
# pour with the body: left wrap + Hold on the water bottle, right Stabilise on the cup, Pour closed-loop on the fill
# =====================================================================================================================
POUR_OUT = REPO / "results" / "adl" / "pour"
POUR_DEFAULT = {
    "fill": 0.75, "rate": 15.0, "tilt_max": 115.0, "mouth": [0.01, 0.03], "hold_rate": 4.0, "ik_kw": {"w_center": 3e-4},
    "pour_kw": {},              # extra Pour kwargs (ki, lower_mouth, stream_shift, ...)
    "src_h": 0.055, "src_az": -140.0, "dst_az": 0.0, "lift": 0.06,
    "hold_kw": {},              # B1 Hold kwargs
    "seconds": 45.0, "body": {}, "stills": False,
    "cup_hand": "stabilise",    # "stabilise": the right hand steadies the cup (Reach + Stabilise); "none": free cup
}
L_ARM = ("L_shoulder_flex", "L_shoulder_abd", "L_shoulder_rot", "L_elbow_flex", "L_forearm_pron", "L_wrist_flex", "L_wrist_dev")
TRUNKJ = ("Spine1_flex", "Spine1_rot", "Spine2_flex", "Chest_flex", "Chest_rot")


def run_pour(seed: int, out: Path, cfg: dict, log=print) -> dict:
    """Body pour (b): REAL left-hand wrap on the task's bottle with its 900 water particles (Reach / WrapGrasp /
    Hold / Lift), the right hand steadying the cup (Reach / Stabilise), and Pour. RIG (labelled): the cap
    starts off the bottle, on the table out of the way (in drink_water the earlier steps unscrew it)."""
    import mujoco
    from hoigenbench.agents.adl.harness.b1_harness import phase_motion
    from hoigenbench.agents.adl.harness.b1_standin import install
    from hoigenbench.sim.env import Env, SimulationError
    from hoigenbench.sim.objects._geom import quat_z
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.skills import _b2util as U
    from hoigenbench.skills import events as E
    from hoigenbench.skills.context import SkillContext
    from hoigenbench.skills.executor import Plan, PlanExecutor, Step, StepState
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.pour import Pour
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Lift, Place, Stabilise
    from hoigenbench.tasks import load_task
    cfg = {**POUR_DEFAULT, **(cfg or {})}
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    task = load_task("drink_water")
    objs = copy.deepcopy(task.spec["scene"]["objects"])
    rng = np.random.default_rng(2000 + seed)
    for o in objs:
        if o["type"] == "threaded_bottle":
            o["params"] = {**o.get("params", {}), "engaged": False}
        o["on_table"] = [float(o["on_table"][0] + rng.uniform(-0.01, 0.01)), float(o["on_table"][1] + rng.uniform(-0.01, 0.01))]
    ov = {"scene": {"objects": objs}, "assist": False,
          "episode": {"duration_s": float(cfg["seconds"]) + 5.0, "settle_s": 0.5, "seed": int(seed)}}
    if cfg.get("body"):
        ov["body"] = {**task.spec.get("body", {}), **cfg["body"]}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="body.limits")
        sc = build_scene(task, ov)
    env = Env(task, scene=sc, workdir=out / "ws")
    try:
        from hoigenbench.skills.audit import audit_run
        aud = audit_run(env.model, env)
    except Exception as e:                                  # pragma: no cover
        aud = {"ok": None, "error": repr(e)}
    obs = env.reset()
    m, d = env.model, env.data
    jc = m.joint("cap_free")
    qa, va = m.jnt_qposadr[jc.id], m.jnt_dofadr[jc.id]
    z_t = float(env.info["constants"]["table"]["z_top"])
    d.qpos[qa:qa + 3] = [0.32, 0.40, z_t + 0.0005]           # RIG: the cap is already off, parked out of the way
    d.qpos[qa + 3:qa + 7] = quat_z(0.0)
    d.qvel[va:va + 6] = 0.0
    mujoco.mj_forward(m, d)
    a0 = {"targets": np.asarray(env.info["init_targets"]).copy()}
    for _ in range(24):
        obs = env.step(a0)
    info = env.info
    scene, kin, hands, layers = install(info, obs)
    ctx = SkillContext(info=info, scene=scene, kin=kin, hands=hands, dt=1.0 / float(info["control_hz"]))
    ex = PlanExecutor(info, Plan(), ctx=ctx)
    ctx.obs, ctx.t = obs, float(obs["t"])
    SRC, DST = "bottle", "cup"
    src, dst = scene.obj(SRC), scene.obj(DST)
    hL, hR = hands["L"], hands["R"]
    wrap_src = hL.shape("wrap", radius=src.radius_at(0.05), obj=src, thumb="body")
    wrap_dst = hR.shape("wrap", radius=dst.radius_at(0.06), obj=dst, thumb="body", fingers=("middle", "ring", "little"))
    spot = src.pos[:2].copy()
    st = lambda c, n: c.blackboard.get("steps", {}).get(n)
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import level, quat_mat
    from hoigenbench.skills.transport import Present
    held_pose = {}

    def hold_here(c):                        # keep the lifted bottle where it is (world frame) while the other hand works
        if "p" not in held_pose:
            o = c.scene.obj(SRC)
            held_pose["p"] = Pose(np.asarray(o.pos, float).copy(), level(quat_mat(o.quat)))
        return held_pose["p"]

    cup_ready = E.any_of(E.held_for(E.grasp_cyl("R", DST), 0.2), E.held_for(lambda c: bool(c.blackboard.get(f"stabilised_{DST}")), 0.3))
    if cfg["cup_hand"] == "none":
        cup_ready = lambda c: True
    plan_steps = [
        Step("L_reach", Reach("L", goal=lambda c: wrap_src.wrist_for(c.scene.obj(SRC), region=(cfg["src_h"], cfg["src_az"])),
                              shape=wrap_src, size=2 * src.radius_at(0.05), trunk=True, obj=SRC, thumb_open_deg=20.0), lane="L"),
        Step("L_grasp", WrapGrasp("L", SRC, wrap_src, grip=0.5), lane="L", after="L_reach", overlap_s=0.15),
        Step("L_hold", Hold("L", SRC, wrap_src, mass_kg=src.mass, **cfg["hold_kw"]), lane="L_hand", after="L_grasp",
             until=lambda c: st(c, "L_place") == "done"),
        Step("L_lift", Lift("L", SRC, dz=cfg["lift"]), lane="L", after="L_grasp"),
        # the lifted bottle is held in place (world frame, closed loop) while the right hand leans in for the cup: an
        # idle arm keeps its joint targets, so the trunk lean of the other reach swung the bottle (188 mm/s in hand)
        Step("L_present", Present("L", SRC, goal=hold_here, hold_T=None), lane="L", after="L_lift", until=cup_ready),
        Step("L_pour", Pour("L", SRC, DST, fill=cfg["fill"], tilt_max_deg=cfg["tilt_max"], mouth_offset=tuple(cfg["mouth"]),
                            rate_deg_s=cfg["rate"], rate_hold_deg_s=cfg["hold_rate"], ik_kw=cfg["ik_kw"], timeout_s=40.0,
                            **cfg["pour_kw"]), lane="L", after="L_present"),
        Step("L_place", Place("L", SRC, spot_xy=spot), lane="L", after="L_pour"),
        Step("L_release", Release("L", SRC, wrap_src), lane="L", after="L_place", when=lambda c: st(c, "L_hold") in ("done", "failed")),
    ]
    if cfg["cup_hand"] != "none":
        plan_steps += [
            Step("R_reach", Reach("R", goal=lambda c: wrap_dst.wrist_for(c.scene.obj(DST), region=(None, cfg["dst_az"])), shape=wrap_dst,
                                  size=2 * dst.radius_at(0.04), trunk=True, obj=DST), lane="R", after=None,
                 when=lambda c: st(c, "L_present") == "active"),
            Step("R_steady", Stabilise("R", DST, wrap_dst), lane="R", after="R_reach", until=lambda c: c.blackboard.get("poured", False)),
        ]
    plan = Plan(*plan_steps)
    ex.plan = plan
    ex.state = {s_.name: StepState() for s_ in plan.steps}
    ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
    ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
    J, L_, Oi = info["joint_names"], info["link_names"], info["object_names"]
    arm_i = [J.index(j) for j in L_ARM]
    rng_deg = np.degrees(np.asarray(info["joint_ranges"], float))
    tr_i = [J.index(j) for j in TRUNKJ if j in J]
    hiL = L_.index("LeftHand")
    bi, ci = Oi.index(SRC), Oi.index(DST)
    N = int((info["constants"].get("particles") or {}).get("N", 900))
    rows = []
    err = None
    t_pol = 0.0
    n = int(cfg["seconds"] * info["control_hz"])
    for k in range(n):
        t1 = time.perf_counter()
        ctx.kin.sync(obs["mj_qpos"])
        a = ex.tick(obs)
        t_pol += time.perf_counter() - t1
        if a is None:
            break
        try:
            obs = env.step(a)
        except SimulationError as e:
            err = repr(e)
            break
        if k % 3 == 0:
            n_b, n_c = scene.particles_inside(SRC), scene.particles_inside(DST)
            ps = ctx.blackboard.get("pour_state") or {}
            q = np.asarray(obs["qpos"], float)
            Rb = U.quat_to_mat(obs["obj_quat"][bi])
            Rh = U.quat_to_mat(obs["link_quat"][hiL])
            gd = ctx.blackboard.get("grip_diag_bottle") or {}
            rows.append({"t": round(float(obs["t"]), 3), "active": [s_ for s_, v in ex.state.items() if v.status == "active"],
                         "fill": round(scene.fill_fraction(DST), 4), "n_bottle": n_b, "n_cup": n_c, "n_out": N - n_b - n_c,
                         "bottle_p": obs["obj_pos"][bi].tolist(), "bottle_tilt": round(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))), 1),
                         "cup_p": obs["obj_pos"][ci].tolist(), "arm_deg": np.degrees(q[arm_i]).round(1).tolist(),
                         "trunk_deg": np.degrees(q[tr_i]).round(1).tolist(), "hand_p": obs["link_pos"][hiL].tolist(),
                         "bottle_in_hand": (Rh.T @ (np.asarray(obs["obj_pos"][bi]) - np.asarray(obs["link_pos"][hiL]))).round(4).tolist(),
                         "axis_in_hand": (Rh.T @ Rb[:, 2]).round(4).tolist(),
                         "pour": {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in ps.items()},
                         "grip": {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in gd.items() if k_ in ("F", "F_goal", "alpha", "GF_over_LF")}})
        if k % 300 == 0:
            r = rows[-1] if rows else {}
            log(f"[pour s{seed}] t={obs['t']:.1f} active={r.get('active')} fill={r.get('fill')} out={r.get('n_out')} tilt={r.get('bottle_tilt')}")
    summ = ex.summary()
    steps = {k_: v["status"] for k_, v in summ.items()}
    n_b, n_c = scene.particles_inside(SRC), scene.particles_inside(DST)
    res = {"seed": seed, "cfg": cfg, "layers": layers, "rig": "the cap starts off the bottle, parked on the table "
           "(initial condition); everything else real: body v3, left wrap with the water bottle, right hand on the cup",
           "steps": steps, "error": err, "audit": {"ok": aud.get("ok"), "n_violations": len(aud.get("violations", []) or [])},
           "fill_final": round(scene.fill_fraction(DST), 4), "n_cup": n_c, "n_bottle": n_b, "n_out": N - n_b - n_c, "N": N,
           "spill_frac": round((N - n_b - n_c) / N, 4)}
    pour_ev = [mk for mk in ctx.log if mk.get("skill") == "pour"]
    res["pour_events"] = pour_ev
    s_p = summ.get("L_pour", {})
    if s_p.get("t_start") is not None:
        t0, t1_ = s_p["t_start"], s_p.get("t_end") or rows[-1]["t"]
        res["pour_duration_s"] = round(t1_ - t0, 2)
        W = [r for r in rows if t0 <= r["t"] <= t1_]
        if W:
            A = np.array([r["arm_deg"] for r in W])
            lo, hi = rng_deg[arm_i, 0], rng_deg[arm_i, 1]
            marg = np.minimum(A - lo, hi - A)
            res["posture_pour"] = {"max_deg": dict(zip(L_ARM, A.max(0).round(1).tolist())), "min_deg": dict(zip(L_ARM, A.min(0).round(1).tolist())),
                                   "min_margin_deg": dict(zip(L_ARM, marg.min(0).round(1).tolist())),
                                   "trunk_max_abs_deg": dict(zip([j for j in TRUNKJ if j in J], np.abs(np.array([r["trunk_deg"] for r in W])).max(0).round(1).tolist())),
                                   "peak_bottle_tilt_deg": max(r["bottle_tilt"] for r in W),
                                   # the bottle turning in the hand during the pour (axis in the hand frame vs at the pour start)
                                   "in_hand_turn_max_deg": round(max(float(np.degrees(np.arccos(np.clip(np.dot(r["axis_in_hand"], W[0]["axis_in_hand"]), -1, 1)))) for r in W), 1),
                                   "in_hand_slip_mm": round(float(np.linalg.norm(np.array(W[-1]["bottle_in_hand"]) - np.array(W[0]["bottle_in_hand"])) * 1e3), 1)}
            cp = np.array([r["cup_p"] for r in W])
            res["cup_drift_mm"] = round(float(np.linalg.norm(cp[-1, :2] - cp[0, :2]) * 1e3), 1)
            res["pour_motion"] = phase_motion(np.array([r["t"] for r in W]), np.array([r["hand_p"] for r in W]), t0, t1_)
    res["marks"] = [mk for mk in ctx.log if mk.get("event") not in ("start",)][-80:]
    res["timing"] = {"wall_s": round(time.perf_counter() - wall0, 1), "policy_s": round(t_pol, 1)}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "series.json").write_text(json.dumps(rows, default=_jsonable))
    log(f"[pour s{seed}] steps={steps} fill={res['fill_final']} spill={res['spill_frac']:.3%} dur={res.get('pour_duration_s')}")
    return res

def summarize(root: Path) -> dict:
    rows = []
    for d in sorted(root.glob("seed*")):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        rows.append({"seed": m["seed"], "success": m["success"], "fail": m.get("fail"), "final": m.get("final"),
                     "in_hand": m.get("in_hand"), "thumb_ok_frac_held": (m.get("thumb") or {}).get("ok_frac_held"),
                     **{f"{p}_tips_mean": (m.get(p) or {}).get("tip_N_mean") for p in ("lift", "carry", "place")},
                     **{f"{p}_tilt_max": (m.get(p) or {}).get("cap_tilt_max_deg") for p in ("lift", "carry", "place")}})
    tuned = [r for r in rows if r["seed"] < 10]
    held = [r for r in rows if r["seed"] >= 10]
    s = {"tuned": f"{sum(r['success'] for r in tuned)} / {len(tuned)}", "held_out": f"{sum(r['success'] for r in held)} / {len(held)}",
         "rows": rows}
    (root / "summary.json").write_text(json.dumps(s, indent=1, default=_jsonable))
    return s


def _one(args):
    seed, out, cfg = args
    try:
        return run_pinch(seed, Path(out), cfg, log=lambda *a: None)
    except Exception as e:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "error.txt").write_text(traceback.format_exc())
        return {"seed": seed, "success": False, "error": repr(e)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pinch", "pour", "summary"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tag", default="b2b_base")
    ap.add_argument("--cfg", default="{}", help="JSON overrides of DEFAULT")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    root = OUT / a.tag
    if a.what == "summary":
        print(json.dumps(summarize(root), indent=1, default=_jsonable))
        return 0
    cfg = json.loads(a.cfg)
    seeds = [int(s) for s in a.seeds.split(",") if s != ""]
    if a.what == "pour":
        rootp = POUR_OUT / a.tag
        rootp.mkdir(parents=True, exist_ok=True)
        (rootp / "cfg.json").write_text(json.dumps({**POUR_DEFAULT, **cfg}, indent=1))
        for sd in seeds:
            r = run_pour(sd, rootp / f"seed{sd}", cfg)
            print(f"seed {sd}: steps={r['steps']} fill={r['fill_final']} spill={r['spill_frac']} dur={r.get('pour_duration_s')} "
                  f"posture={r.get('posture_pour')}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    (root / "cfg.json").write_text(json.dumps({**DEFAULT, **cfg}, indent=1))
    jobs = [(s, str(root / f"seed{s}"), cfg) for s in seeds]
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.jobs, 2)) as pool:
            res = pool.map(_one, jobs)
    else:
        res = [run_pinch(s, Path(o), c) for s, o, c in jobs]
    for r in res:
        print(f"seed {r['seed']}: success={r['success']} fail={r.get('fail')} final={r.get('final')} in_hand={r.get('in_hand')}")
    s = summarize(root)
    print("tuned", s["tuned"], "held-out", s["held_out"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
