"""B1 skill harness (Reach / WrapGrasp / Hold / Lift / Carry / Place / Release / Home / Stabilise) in physics.

One object on the drink_water table in front of the seated SMPL-X neutral body (task.yaml's body: preset v3), assist
off, the task's own object (the cup: 80 mm, at the task's (0.13, 0.22), +-1 cm per seed), a plan of B1 skills run
by the ADL PlanExecutor on what a policy sees (info / obs / the private scene copy). Nothing helps the hand: the
compiled model is audited (cup_of_water.audit) and the audit is written next to the metrics.

    .venv/bin/python -m hoigenbench.agents.adl.harness.b1_harness run cup --seed 0 [--video] [--out DIR]
    .venv/bin/python -m hoigenbench.agents.adl.harness.b1_harness matrix cup --seeds 0,1,2,10,11,12 --jobs 2
    .venv/bin/python -m hoigenbench.agents.adl.harness.b1_harness summary cup

Scenarios:
* "cup":       Reach (trunk lean) -> WrapGrasp (3-finger C wrap, index out) -> Hold (grip regulator) with Lift 10 cm ->
               Carry (6 cm left, 6 cm toward the body, 3 cm up) -> Place 3 cm right / 3 cm nearer, upright ->
               Release -> Home. Results: results/adl/grasp/cup/<tag>/<seed>/.
* "stabilise": Reach -> Stabilise on the cup for 4 s while the other hand rests (the hold-while-the-other-acts skill's
               own harness: held, still, force at hold_N); then Release -> Home. Results: results/adl/transport/stabilise/.
Layers: the library's where they are implemented, b1_standin's elsewhere (reported in metrics["layers"]).
Seeds: 0-2 tuned on, 10-12 held out (the cup position perturbation and nothing else differs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
RESULTS = REPO / "results" / "adl"
SCEN_DIR = {"cup": RESULTS / "grasp" / "cup", "stabilise": RESULTS / "transport" / "stabilise",
            "bottle": RESULTS / "grasp" / "bottle", "reach_free": RESULTS / "reach" / "free"}
# scenario -> (objects kept from task.yaml, the object of interest, the hand, bottle fill_count override)
SCEN = {"cup": (("cup",), "cup", "R", None), "stabilise": (("cup",), "cup", "R", None),
        "bottle": (("bottle", "cup"), "bottle", "L", 0), "reach_free": (("bottle", "cup"), "bottle", "L", 0)}
SIDE_NAME = {"L": "Left", "R": "Right"}
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
TRUNK = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot", "Chest_flex",
         "Chest_lat", "Chest_rot")
SIDE_CAM = dict(azimuth=-135.0, elevation=-18.0, distance=1.1, lookat=(0.05, 0.0, 0.85))


def seed_xy(seed: int, base=(0.13, 0.22), d: float = 0.01) -> tuple[float, float]:
    rng = np.random.default_rng(1000 + int(seed))
    dx, dy = rng.uniform(-d, d, 2)
    return float(base[0] + dx), float(base[1] + dy)


OBJ_V2 = {"threaded_bottle": {"neck_version": 2, "smooth_walls": True}, "cup": {"smooth_walls": True}}


def build_env(scenario: str, seed: int, out: Path, body_over: dict | None = None, duration: float = 30.0,
              fill: int | None = None, smooth: bool = False):
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    keep, main, _, fill0 = SCEN[scenario]
    fill = fill0 if fill is None else fill
    objs = [dict(o) for o in task.spec["scene"]["objects"] if o["name"] in keep]
    for o in objs:
        if o["name"] == main:
            o["on_table"] = list(seed_xy(seed, tuple(o["on_table"])))
            if scenario == "reach_free":            # the object out of the way: the reach goes to where it stood
                o["on_table"] = [-0.50, 0.60]
        if o["type"] == "threaded_bottle" and fill is not None:
            o["params"] = {**o.get("params", {}), "fill_count": int(fill)}
        if smooth and o["type"] in OBJ_V2:          # the object-physics option (off by default): smooth outer
            o["params"] = {**o.get("params", {}), **OBJ_V2[o["type"]]}   # colliders (+ the bottle's neck v2)
    ov = {"scene": {"objects": objs}, "assist": False, "episode": {"duration_s": float(duration), "settle_s": 0.5}}
    if body_over:
        ov["body"] = {**task.spec.get("body", {}), **body_over}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="body.limits")
        sc = build_scene(task, ov)
    env = Env(task, scene=sc, workdir=out)
    return task, ov, sc, env


# ---- plans ----------------------------------------------------------------------------------------------------------
def _once(fn):
    memo = {}

    def g(ctx):
        if "v" not in memo:
            memo["v"] = fn(ctx)
        return memo["v"]
    return g


def cup_shape(ctx, cfg: dict, O: str = "cup"):
    """The 3-finger C wrap of the 80 mm cup (index out): the library's HandShape with the short-cup defaults (palm 60 mm,
    knuckle tilt 15 deg: the wrist ~32 mm over the table; the de-risk's palm 45 / tilt 20 put it at 22 mm, where the
    forearm cannot clear the table at 0.64 m)."""
    cup = ctx.scene.obj(O)
    h = cfg.get("h", 0.06)
    opts = dict(obj=cup, fingers=("middle", "ring", "little"))
    opts.update(cfg.get("shape", {}))
    return ctx.hands["R"].shape("wrap", radius=cup.radius_at(h), **opts), h


def _cup_goal(wrap, O, cfg):
    if cfg.get("az") is not None:
        return lambda c: wrap.wrist_for(c.scene.obj(O), region=(None, cfg["az"]))
    return lambda c: wrap.candidates(c.scene.obj(O))          # Reach picks one with kin.choose


def plan_cup(ctx, ex_ref: dict, cfg: dict):
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import Home, Reach, level, quat_mat
    from hoigenbench.skills.transport import Carry, Lift, Place
    O = "cup"
    cup = ctx.scene.obj(O)
    wrap, h = cup_shape(ctx, cfg, O)
    spot = cup.pos[:2] + np.array(cfg.get("place_dxy", (0.03, -0.03)))

    def carry_goal(c):
        o = c.scene.obj(O)
        return Pose(o.pos + np.array(cfg.get("carry_d", (-0.06, -0.06, 0.03))), level(quat_mat(o.quat)))

    st = lambda name: ex_ref["ex"].state[name].status
    reach_kw = dict(size=2 * cup.radius_at(h), trunk=True, obj=O, standoff=cfg.get("standoff", 0.05),
                    forearm_clear=cfg.get("forearm_clear", 0.006), approach_up=0.02, thumb_open_deg=20.0)
    reach_kw.update(cfg.get("reach", {}))
    return Plan(
        Step("reach", Reach("R", goal=_cup_goal(wrap, O, cfg), shape=wrap, **reach_kw), lane="R"),
        Step("grasp", WrapGrasp("R", O, wrap, **cfg.get("grasp", {})), lane="R", after="reach", overlap_s=cfg.get("ov_grasp", 0.2)),
        Step("hold", Hold("R", O, wrap, mass_kg=cup.mass, **cfg.get("hold", {})), lane="R_hand", after="grasp",
             until=lambda c: st("place") == "done"),
        Step("lift", Lift("R", O, dz=cfg.get("lift_dz", 0.10), T=cfg.get("lift_T", 0.9), trunk=True), lane="R", after="grasp"),
        Step("carry", Carry("R", O, goal=_once(carry_goal), T=cfg.get("carry_T", 1.1), trunk=True, hold_T=0.0), lane="R",
             after="lift", overlap_s=cfg.get("ov_carry", 0.3)),
        Step("place", Place("R", O, spot_xy=spot, T=cfg.get("place_T", 1.0), trunk=True, **cfg.get("place", {})), lane="R",
             after="carry", overlap_s=cfg.get("ov_place", 0.3)),
        Step("release", Release("R", O, wrap, **cfg.get("release", {})), lane="R", after="place",
             when=lambda c: st("hold") in ("done", "failed", "skipped")),
        Step("home", Home("R", trunk=True), lane="R", after="release", overlap_s=0.2),
    ), {"spot": spot.tolist(), "wrap": wrap}


def plan_stabilise(ctx, ex_ref: dict, cfg: dict):
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.grasp import Release
    from hoigenbench.skills.reach import Home, Reach
    from hoigenbench.skills.transport import Stabilise
    O = "cup"
    cup = ctx.scene.obj(O)
    wrap, h = cup_shape(ctx, cfg, O)
    hold_s = cfg.get("hold_s", 4.0)
    st = ex_ref.setdefault("t_stab", {})

    def until(c):
        if c.blackboard.get(f"stabilised_{O}") and "t" not in st:
            st["t"] = c.t
        return "t" in st and c.t - st["t"] >= hold_s
    return Plan(
        Step("reach", Reach("R", goal=_cup_goal(wrap, O, cfg), shape=wrap, size=2 * cup.radius_at(h), trunk=True, obj=O,
                            **{"forearm_clear": cfg.get("forearm_clear", 0.006), "approach_up": 0.02,
                               "thumb_open_deg": 20.0, **cfg.get("reach", {})}), lane="R"),
        Step("stabilise", Stabilise("R", O, wrap, **cfg.get("stabilise", {})), lane="R", after="reach", overlap_s=0.2,
             until=until),
        Step("release", Release("R", O, wrap), lane="R", after="stabilise"),
        Step("home", Home("R", trunk=True), lane="R", after="release", overlap_s=0.2),
    ), {"wrap": wrap}


def plan_bottle(ctx, ex_ref: dict, cfg: dict):
    """The left-hand wrap of the threaded bottle (the drink_water plan's first step): Reach -> WrapGrasp -> Hold with
    Lift 6 cm -> Place back on its spot -> Release -> Home. The shape and region are the plan's (wrap at 5 cm)."""
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.reach import Home, Reach
    from hoigenbench.skills.transport import Lift, Place
    O, S = "bottle", "L"
    b = ctx.scene.obj(O)
    h = cfg.get("h", 0.05)
    wrap = ctx.hands[S].shape("wrap", radius=b.radius_at(h), obj=b, thumb="body", **cfg.get("shape", {}))
    if cfg.get("az") is not None:
        goal = lambda c: wrap.wrist_for(c.scene.obj(O), region=(h, cfg["az"]))
    elif cfg.get("plan_region", False):
        goal = lambda c: wrap.wrist_for(c.scene.obj(O), region=(h, None))        # exactly the plan's call
    else:
        goal = lambda c: wrap.candidates(c.scene.obj(O), h=h)
    spot = b.pos[:2].copy()
    st = lambda name: ex_ref["ex"].state[name].status
    reach_kw = dict(size=2 * b.radius_at(h), trunk=True, obj=O, forearm_clear=cfg.get("forearm_clear", 0.006),
                    approach_up=0.02, thumb_open_deg=20.0)
    reach_kw.update(cfg.get("reach", {}))
    return Plan(
        Step("reach", Reach(S, goal=goal, shape=wrap, **reach_kw), lane=S),
        Step("grasp", WrapGrasp(S, O, wrap, **cfg.get("grasp", {})), lane=S, after="reach", overlap_s=0.2),
        Step("hold", Hold(S, O, wrap, mass_kg=b.mass, **cfg.get("hold", {})), lane=f"{S}_hand", after="grasp",
             until=lambda c: st("place") == "done"),
        Step("lift", Lift(S, O, dz=cfg.get("lift_dz", 0.06), T=cfg.get("lift_T", 0.8), trunk=True), lane=S, after="grasp"),
        Step("place", Place(S, O, spot_xy=spot, T=cfg.get("place_T", 0.8), trunk=True, **cfg.get("place", {})), lane=S,
             after="lift", overlap_s=0.25),
        Step("release", Release(S, O, wrap, **cfg.get("release", {})), lane=S, after="place",
             when=lambda c: st("hold") in ("done", "failed", "skipped")),
        Step("home", Home(S, trunk=True), lane=S, after="release", overlap_s=0.2),
    ), {"spot": spot.tolist(), "wrap": wrap}


def plan_reach_free(ctx, ex_ref: dict, cfg: dict):
    """The bottle plan's left Reach to the wrap pose the bottle at its task spot would need, with the bottle moved out of
    the way (free space), then Home: isolates the arm's tracking (sag, lag) from contact."""
    import copy
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.reach import Home, Reach
    b = copy.copy(ctx.scene.obj("bottle"))
    b.pos = np.array([-0.17, 0.20, float(ctx.scene.table_z)])
    h = 0.05
    wrap = ctx.hands["L"].shape("wrap", radius=b.radius_at(h), obj=b, thumb="body")
    G = wrap.wrist_for(b, region=(h, cfg.get("az", -134.0)))
    reach_kw = dict(size=2 * b.radius_at(h), trunk=True, forearm_clear=0.006, approach_up=0.02, thumb_open_deg=20.0,
                    obj="bottle")
    reach_kw.update(cfg.get("reach", {}))
    return Plan(
        Step("reach", Reach("L", goal=lambda c: G, shape=wrap, **reach_kw), lane="L"),
        Step("home", Home("L", trunk=True), lane="L", after="reach", when=lambda c: c.t > 3.0),
    ), {"wrap": wrap}


PLANS = {"cup": plan_cup, "stabilise": plan_stabilise, "bottle": plan_bottle, "reach_free": plan_reach_free}


# ---- metrics helpers ------------------------------------------------------------------------------------------------
def speed_profile(t, p, k: int = 5):
    v = np.gradient(p, t, axis=0)
    s = np.linalg.norm(v, axis=1)
    if k > 1 and len(s) > k:
        s = np.convolve(s, np.ones(k) / k, mode="same")
    return s


def n_peaks(s, min_v: float = 0.03, prom: float = 0.02) -> int:
    """Local maxima of a speed profile above min_v whose drop to the next minimum on both sides exceeds prom."""
    n = 0
    for i in range(1, len(s) - 1):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] >= min_v:
            left = s[:i][::-1]
            right = s[i + 1:]
            lmin = min(left[:np.argmax(left > s[i])] if np.any(left > s[i]) else left, default=0.0)
            rmin = min(right[:np.argmax(right > s[i])] if np.any(right > s[i]) else right, default=0.0)
            if s[i] - max(lmin, rmin) >= prom:
                n += 1
    return n


def ldlj(t, p) -> float | None:
    """Log dimensionless jerk of a position path (Balasubramanian et al. 2012 / 2015): -ln(T^3 / v_peak^2 int |j|^2)."""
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
    return float(-math.log(T ** 3 / vp ** 2 * float(np.sum(np.linalg.norm(j, axis=1) ** 2) * dt)))


def stops(t, s, thr: float = 0.01, min_s: float = 0.15) -> list[tuple[float, float]]:
    out, t0 = [], None
    for ti, si in zip(t, s):
        if si < thr:
            t0 = ti if t0 is None else t0
        else:
            if t0 is not None and ti - t0 >= min_s:
                out.append((round(t0, 2), round(ti - t0, 2)))
            t0 = None
    return out


def phase_motion(t, p, a, b) -> dict:
    if a is None or b is None or b <= a:
        return {}
    m = (t >= a) & (t <= b)
    if m.sum() < 10:
        return {}
    s = speed_profile(t[m], p[m])
    return {"t0": round(a, 2), "T": round(b - a, 2), "peak_mps": round(float(s.max()), 3), "n_peaks": n_peaks(s),
            "ldlj": (round(ldlj(t[m], p[m]), 2) if ldlj(t[m], p[m]) is not None else None),
            "stops": stops(t[m], s), "path_m": round(float(np.sum(np.linalg.norm(np.diff(p[m], axis=0), axis=1))), 3),
            "straight_m": round(float(np.linalg.norm(p[m][-1] - p[m][0])), 3)}


# ---- harness-only fixes of library bugs (removed once fixed upstream) ----------------------------------------------
def patch_executor(info: dict) -> list[str]:
    """PlanExecutor._claimed_actuators reads stiffness_groups["members"] as a dict; env.py publishes a list of lists
    in `names` order (AttributeError on any step with overlap_s > 0). Patched here only while that is the case."""
    from hoigenbench.skills import executor as E
    sg = info.get("stiffness_groups", {})
    if not isinstance(sg.get("members"), list):
        return []
    try:
        E.PlanExecutor._claimed_actuators(type("X", (), {"info": info})(), type("S", (), {"claims": ("R_arm",)})())
        return []
    except AttributeError:
        pass

    def _claimed(self, skill):
        g = self.info.get("stiffness_groups", {})
        mem = g.get("members", {})
        if isinstance(mem, list):
            mem = dict(zip(g.get("names", []), mem))
        out = []
        for name in skill.claims:
            out += list(mem.get(name, []))
        return out
    E.PlanExecutor._claimed_actuators = _claimed
    return ["executor._claimed_actuators (members list)"]


# ---- one run --------------------------------------------------------------------------------------------------------
def run_one(scenario: str = "cup", seed: int = 0, out: Path | None = None, video: bool = False, cfg: dict | None = None,
            tag: str = "v3", body_over: dict | None = None, max_t: float = 30.0, log=print) -> dict:
    from hoigenbench.agents.adl.harness.b1_standin import install
    from hoigenbench.skills.context import SkillContext
    from hoigenbench.skills.executor import Plan, PlanExecutor
    from hoigenbench.skills.reach import quat_mat
    from hoigenbench.sim.env import SimulationError
    from hoigenbench.validation.cup_of_water import audit
    cfg = dict(cfg or {})
    out = Path(out) if out is not None else SCEN_DIR[scenario] / tag / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    task, ov, sc, env = build_env(scenario, seed, out, body_over=body_over, duration=max_t,
                                  smooth=bool(cfg.pop("smooth", False)))
    m, d = env.model, env.data
    _, MAIN, SIDE, _ = SCEN[scenario]
    HL, FA = f"{SIDE_NAME[SIDE]}Hand", f"{SIDE_NAME[SIDE]}ForeArm"
    try:                                         # the classified audit (object-internal mechanisms vs glue)
        from hoigenbench.skills.audit import audit_run
        aud = audit_run(m, env)
        aud.setdefault("violations", [])
    except Exception:
        aud = audit(m, env, cup=MAIN)
    obs = env.reset()
    info = env.info
    scene, kin, hands, layers = install(info, obs)
    patches = patch_executor(info)
    ctx = SkillContext(info=info, scene=scene, kin=kin, hands=hands, dt=1.0 / float(info["control_hz"]))
    ex_ref: dict = {}
    ex = PlanExecutor(info, Plan(), ctx=ctx)
    ex_ref["ex"] = ex
    ctx.obs, ctx.t = obs, float(obs["t"])
    plan, pinfo = PLANS[scenario](ctx, ex_ref, cfg)
    ex.plan = plan
    from hoigenbench.skills.executor import StepState
    ex.state = {s.name: StepState() for s in plan.steps}
    ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
    ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
    L, O, J = info["link_names"], info["object_names"], info["joint_names"]
    hi, ci = L.index(HL), O.index(MAIN)
    th_i = [J.index(f"{SIDE}_" + j) for j in THUMB]
    th_rng = np.degrees(np.asarray(info["joint_ranges"], float)[th_i])
    tr_i = [J.index(j) for j in TRUNK]
    body_links = set(L)
    other_log: list = []
    from hoigenbench.skills.reach import hand_actuators
    hand_an = hand_actuators(ctx, SIDE)
    hand_ai = [info["actuator_names"].index(n) for n in hand_an]
    ren = writer = side_cam = None
    if video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from hoigenbench.report.render import Renderer, annotate
        import imageio.v2 as imageio
        ren = Renderer(m, 640, 480)
        side_cam = ren.free_camera(**SIDE_CAM)
        c0 = np.asarray(obs["obj_pos"][info["object_names"].index(MAIN)], float)
        close_cam = ren.free_camera(azimuth=-150.0, elevation=-22.0, distance=0.42, lookat=tuple(c0 + [0.0, 0.0, 0.05]))
        top_cam = ren.free_camera(azimuth=-90.0, elevation=-75.0, distance=0.45, lookat=tuple(c0 + [0.0, 0.0, 0.04]))
        writer = imageio.get_writer(out / "video.mp4", fps=30.0, codec="libx264", quality=7, macro_block_size=8)
    rows = {k: [] for k in ("t", "hand_p", "hand_R", "cup_p", "cup_R", "thumb", "trunk", "segF", "fa_table", "hand_table",
                            "cup_table", "steps", "hand_cmd", "hand_q", "grip", "wcmd_p", "wcmd_R", "ik_err", "stiff")}
    seg_names = ("palm", "thumb", "index", "middle", "ring", "little")
    from hoigenbench.skills.reach import finger_of_link

    def record():
        rows["t"].append(float(obs["t"]))
        rows["hand_p"].append(np.asarray(obs["link_pos"][hi], float).copy())
        rows["hand_R"].append(quat_mat(obs["link_quat"][hi]))
        rows["cup_p"].append(np.asarray(obs["obj_pos"][ci], float).copy())
        rows["cup_R"].append(quat_mat(obs["obj_quat"][ci]))
        rows["thumb"].append(np.degrees(np.asarray(obs["qpos"], float)[th_i]))
        rows["trunk"].append(np.degrees(np.asarray(obs["qpos"], float)[tr_i]))
        F = np.zeros(len(seg_names))
        fa = ht = ct = 0.0
        for c in obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                f = float(c["force"])
                if b == MAIN and a.startswith(HL):
                    sg = finger_of_link(SIDE, a)
                    if sg in seg_names:
                        F[seg_names.index(sg)] += f
                if b == "table" and a == FA:
                    fa += f
                if b == "table" and a.startswith(HL):
                    ht += f
                if a == MAIN and b == "table":
                    ct += f
                # any body link touching the object (or a part of it, e.g. the cap) other than the active hand
                if (b == MAIN or b == "cap") and a in body_links and not a.startswith(HL) and f > 0.2:
                    other_log.append((round(float(obs["t"]), 3), a, b, round(f, 2)))
        rows["segF"].append(F)
        rows["fa_table"].append(fa)
        rows["hand_table"].append(ht)
        rows["cup_table"].append(ct)
        rows["steps"].append({k: v.status for k, v in ex.state.items()})
        rows["hand_cmd"].append(np.asarray(obs["targets"], float)[hand_ai])
        rows["hand_q"].append(np.array([meas.get(n, np.nan) for n in hand_an]) if (meas := hands[SIDE].measured(obs)) else
                              np.full(len(hand_an), np.nan))
        rows["grip"].append(np.asarray(obs["grip"], float)[:5])
        rows["stiff"].append(np.asarray(obs["stiffness"], float).copy())
        drv = ctx.blackboard.get(f"arm_{SIDE}")
        wc = drv.wrist_cmd if drv is not None and drv.wrist_cmd is not None else (np.full(3, np.nan), np.full((3, 3), np.nan))
        rows["wcmd_p"].append(np.asarray(wc[0], float).copy())
        rows["wcmd_R"].append(np.asarray(wc[1], float).copy())
        ik = drv.ik if drv is not None else None
        rows["ik_err"].append([ik.pos_err_m, ik.rot_err_rad, getattr(ik, "keepout_violation_m", 0.0)] if ik is not None
                              else [np.nan] * 3)

    record()
    err = None
    done_at = None
    k = 0
    t_ik = 0.0
    try:
        while True:
            t1 = time.perf_counter()
            a = ex.tick(obs)
            t_ik += time.perf_counter() - t1
            if a is None:
                if done_at is None:
                    done_at = float(obs["t"])
                    hold_a = {"targets": env.targets.copy(), "stiffness": env.stiffness.copy(), "grip": env.grip.copy()}
                if obs["t"] >= done_at + 0.5:
                    break
                a = hold_a
            obs = env.step(a)
            k += 1
            record()
            if writer is not None and k % 2 == 0:
                act = [n for n, s in ex.state.items() if s.status == "active"]
                img = np.concatenate([annotate(ren.render(d, close_cam), f"t {obs['t']:5.2f}  {' '.join(act)}"),
                                      annotate(ren.render(d, top_cam), "top"),
                                      annotate(ren.render(d, side_cam), f"{scenario} seed {seed}", corner="tr")], axis=1)
                writer.append_data(img)
            if obs["t"] > max_t:
                err = f"plan did not finish by t = {max_t} s"
                break
    except SimulationError as e:
        err = f"SimulationError: {e}"
    except Exception as e:
        err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    if writer is not None:
        writer.close()
    wall = time.perf_counter() - wall0
    T = np.asarray(rows["t"])
    hp = np.asarray(rows["hand_p"])
    cp = np.asarray(rows["cup_p"])
    cR = np.asarray(rows["cup_R"])
    hR = np.asarray(rows["hand_R"])
    segF = np.asarray(rows["segF"])
    tilt = np.degrees(np.arccos(np.clip(cR[:, 2, 2], -1, 1)))
    log_ = ctx.log
    ev = {}
    for r in log_:
        if "step" in r and r.get("event") in ("start", "done", "failed"):
            ev.setdefault(f"{r['step']}.{r['event']}", r["t"])
        if "skill" in r and r.get("event") not in ("grip",):
            ev.setdefault(f"{r['skill']}.{r['event']}", r["t"])
    summ = ex.summary()
    fails = {k_: v for k_, v in summ.items() if v["status"] == "failed"}
    fail_notes = [r for r in log_ if r.get("event") == "failed"]
    z0 = float(cp[0, 2])
    res: dict = {"scenario": scenario, "seed": seed, "tag": tag, "cup_xy": [round(float(x), 4) for x in cp[0, :2]], "layers": layers,
                 "harness_patches": patches, "cfg": cfg, "objects_override": ov["scene"]["objects"],
                 "error": err, "steps": {k_: v["status"] for k_, v in summ.items()}, "fail_notes": fail_notes,
                 "events": {k_: round(v, 3) for k_, v in ev.items()}, "body": info["body"],
                 "audit": {"ok": aud.get("ok"), "n_violations": len(aud.get("violations", [])),
                           "violations": aud.get("violations", [])[:20]},
                 "timing": {"sim_s": round(float(T[-1] - T[0]), 2), "wall_s": round(wall, 1),
                            "policy_s": round(t_ik, 1)}}
    # grasp / grip
    grip_rows = [r for r in log_ if r.get("event") == "grip"]
    res["grip"] = _grip_stats(grip_rows, ev)
    # thumb comfort over the holding phase
    t_hold0 = ev.get("hold.start", ev.get("stabilise.hold"))
    t_hold1 = ev.get("hold.done", ev.get("release.start"))
    th = np.asarray(rows["thumb"])
    if t_hold0 is not None:
        mk = (T >= t_hold0) & (T <= (t_hold1 if t_hold1 is not None else T[-1]))
        marg = np.minimum(th[mk] - th_rng[:, 0], th_rng[:, 1] - th[mk])
        res["thumb"] = {"min_margin_deg": {j: round(float(marg[:, i].min()), 1) for i, j in enumerate(THUMB)},
                        "mean_deg": {j: round(float(th[mk][:, i].mean()), 1) for i, j in enumerate(THUMB)},
                        "frac_near_limit_6deg": round(float((marg.min(axis=1) < 6.0).mean()), 3),
                        "frac_near_by_joint": {j: round(float((marg[:, i] < 6.0).mean()), 3) for i, j in enumerate(THUMB)}}
    # contacts with the table
    res["table"] = {"forearm_max_N": round(float(np.max(rows["fa_table"])), 2),
                    "forearm_frac": round(float(np.mean(np.asarray(rows["fa_table"]) > 0.05)), 3),
                    "hand_max_N": round(float(np.max(rows["hand_table"])), 2),
                    "hand_frac": round(float(np.mean(np.asarray(rows["hand_table"]) > 0.05)), 3)}
    trunk = np.asarray(rows["trunk"])
    res["trunk_max_abs_deg"] = {j: round(float(np.abs(trunk[:, i] - trunk[0, i]).max()), 1) for i, j in enumerate(TRUNK)}
    # motion
    ph = {}
    t_r0, t_close = ev.get("reach.start"), ev.get("wrap_grasp.close", ev.get("stabilise.hold"))
    ph["reach"] = phase_motion(T, hp, t_r0, t_close)
    ph["transport"] = phase_motion(T, cp, ev.get("lift.start"), ev.get("place.touch", ev.get("place.done")))
    ph["withdraw"] = phase_motion(T, hp, ev.get("release.start"), ev.get("home.done", T[-1]))
    res["motion"] = ph
    if t_close is not None:
        closing = (T >= t_close) & (T <= ev.get("lift.start", t_close + 1.5))
        res["closure"] = {"T_s": round(float(ev.get("grasp.done", ev.get("stabilise.hold", t_close)) - t_close), 2),
                          "cup_tilt_max_deg": round(float(tilt[closing].max()) if closing.any() else 0.0, 2),
                          "cup_slide_mm": round(float(np.linalg.norm(cp[closing][:, :2] - cp[0, :2], axis=1).max()) * 1e3, 1)
                          if closing.any() else 0.0}
    # held-object slip in the hand frame (lift -> place touch)
    a_, b_ = ev.get("lift.start"), ev.get("place.touch")
    if a_ is not None and b_ is not None:
        mk = (T >= a_) & (T <= b_)
        rel = np.einsum("tji,tj->ti", hR[mk], cp[mk] - hp[mk])
        res["slip_in_hand_mm"] = round(float(np.linalg.norm(rel - rel[0], axis=1).max()) * 1e3, 1)
    res["cup"] = {"lift_max_mm": round(float((cp[:, 2] - z0).max()) * 1e3, 1), "tilt_max_deg": round(float(tilt.max()), 2),
                  "end_tilt_deg": round(float(tilt[-1]), 2), "end_xy": [round(float(x), 4) for x in cp[-1, :2]],
                  "end_on_table": bool(rows["cup_table"][-1] > 0.05),
                  "end_hand_contact_N": round(float(segF[-1].sum()), 2)}
    if "spot" in pinfo:
        res["cup"]["place_err_mm"] = round(float(np.linalg.norm(cp[-1, :2] - np.asarray(pinfo["spot"]))) * 1e3, 1)
    res["other_body_contacts"] = other_log[:60]
    res["success"], res["criteria"] = _success(scenario, res)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_js))
    try:                     # the compiled scene embeds the subject's body geometry: not kept in results (regenerable)
        (out / "scene.xml").unlink()
    except OSError:
        pass
    (out / "plan_log.json").write_text(json.dumps(log_, default=_js))
    np.savez_compressed(out / "trace.npz", t=T, hand_p=hp, cup_p=cp, cup_tilt=tilt, segF=segF, thumb=th, trunk=trunk,
                        fa_table=np.asarray(rows["fa_table"]), hand_table=np.asarray(rows["hand_table"]),
                        hand_cmd=np.asarray(rows["hand_cmd"]), hand_q=np.asarray(rows["hand_q"]), hand_names=np.array(hand_an),
                        grip=np.asarray(rows["grip"]), hand_R=hR, cup_R=cR, wcmd_p=np.asarray(rows["wcmd_p"]),
                        wcmd_R=np.asarray(rows["wcmd_R"]), ik_err=np.asarray(rows["ik_err"]),
                        stiffness=np.asarray(rows["stiff"]))
    log(f"[b1] {scenario} s{seed} {tag}: success {res['success']} steps {res['steps']} err {err and err[:200]} "
        f"wall {wall:.0f}s")
    return res


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return str(o)


def _grip_stats(rows: list[dict], ev: dict) -> dict:
    if not rows:
        return {}
    def ph(a, b):
        sel = [r for r in rows if (a is None or r["t"] >= a) and (b is None or r["t"] <= b) and r.get("L", 0) > 0]
        if not sel:
            return None
        F = np.array([r["F"] for r in sel])
        Lr = np.array([r.get("L", 0.0) for r in sel])
        mu = np.array([r.get("mu", 1.0) for r in sel])
        al = np.array([r.get("alpha", 1.0) for r in sel])
        out = {"n": len(sel), "F_N_med": round(float(np.median(F)), 2), "F_N_max": round(float(F.max()), 2),
               "alpha_end": round(float(al[-1]), 3)}
        if Lr.max() > 0:
            out["GF_LF_med"] = round(float(np.median(F / np.maximum(Lr, 1e-6))), 2)
            out["grip_over_slip_med"] = round(float(np.median(F * mu / np.maximum(Lr, 1e-6))), 2)
            out["grip_over_slip_min"] = round(float(np.min(F * mu / np.maximum(Lr, 1e-6))), 2)
        thumb = [r.get("thumb_ok") for r in sel if r.get("thumb_ok") is not None]
        if thumb:
            out["thumb_ok_frac"] = round(float(np.mean(thumb)), 3)
        out["reflexes"] = sel[-1].get("reflexes")
        return out
    return {"lift": ph(ev.get("lift.start"), ev.get("lift.done")),
            "carry": ph(ev.get("carry.start"), ev.get("carry.done")),
            "place": ph(ev.get("place.start"), ev.get("place.touch")),
            "all": ph(None, ev.get("place.touch")),
            "stabilise": ph(ev.get("stabilise.hold"), ev.get("stabilise.done")) if "stabilise.hold" in ev else None}


def _success(scenario: str, r: dict) -> tuple[bool, dict]:
    c = r["cup"]
    st = r["steps"]
    if scenario == "reach_free":
        crit = {"no_error": r["error"] is None, "all_steps_done": all(v == "done" for v in st.values()),
                "no_table_contact": r["table"]["forearm_max_N"] < 1.0 and r["table"]["hand_max_N"] < 1.0}
    elif scenario in ("cup", "bottle"):
        crit = {"no_error": r["error"] is None, "all_steps_done": all(v == "done" for v in st.values()),
                "lifted": c["lift_max_mm"] >= (70.0 if scenario == "cup" else 45.0), "upright_end": c["end_tilt_deg"] < 5.0,
                "on_table_end": c["end_on_table"], "placed_within_25mm": c.get("place_err_mm", 1e9) <= 25.0,
                "released": c["end_hand_contact_N"] < 0.05, "audit_ok": bool(r["audit"].get("ok"))}
    else:
        g = (r.get("grip") or {}).get("stabilise") or {}
        crit = {"no_error": r["error"] is None, "all_steps_done": all(v == "done" for v in st.values()),
                "cup_upright_end": c["end_tilt_deg"] < 5.0, "cup_moved_lt_10mm":
                float(np.linalg.norm(np.asarray(c["end_xy"]) - np.asarray(r["cup_xy"]))) < 0.010,
                "released": c["end_hand_contact_N"] < 0.05, "stabilised_flag": "stabilise.hold" in r["events"]}
    return all(crit.values()), crit


# ---- CLI ------------------------------------------------------------------------------------------------------------
def _run_job(args):
    scenario, seed, tag, video, cfg, body_over = args
    try:
        return run_one(scenario, seed, tag=tag, video=video, cfg=cfg, body_over=body_over)
    except Exception as e:
        return {"scenario": scenario, "seed": seed, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()}


def summary(scenario: str, tag: str | None = None) -> str:
    root = SCEN_DIR[scenario]
    lines = []
    for tdir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        if tag and tdir.name != tag:
            continue
        rows = []
        for sd in sorted(tdir.iterdir(), key=lambda p: (len(p.name), p.name)):
            f = sd / "metrics.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
        if not rows:
            continue
        lines.append(f"\n### {scenario} / {tdir.name}\n")
        lines.append("| seed | success | failed criteria | lift mm | end tilt | place err mm | grip N (lift/carry) | GF/LF carry | "
                     "grip/slip carry | thumb near-limit | forearm-table N | reach peaks / LDLJ | transport peaks / LDLJ | stops |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            g = r.get("grip") or {}
            gl, gc = g.get("lift") or {}, g.get("carry") or {}
            mo = r.get("motion") or {}
            rc, tp = mo.get("reach") or {}, mo.get("transport") or {}
            stp = sum(len((mo.get(k) or {}).get("stops", [])) for k in ("reach", "transport", "withdraw"))
            failed = [k for k, v in (r.get("criteria") or {}).items() if not v]
            c = r.get("cup", {})
            lines.append(f"| {r['seed']} | {r.get('success')} | {', '.join(failed) or '-'} | {c.get('lift_max_mm')} | "
                         f"{c.get('end_tilt_deg')} | {c.get('place_err_mm')} | {gl.get('F_N_med')} / {gc.get('F_N_med')} | "
                         f"{gc.get('GF_LF_med')} | {gc.get('grip_over_slip_med')} | "
                         f"{(r.get('thumb') or {}).get('frac_near_limit_6deg')} | {(r.get('table') or {}).get('forearm_max_N')} | "
                         f"{rc.get('n_peaks')} / {rc.get('ldlj')} | {tp.get('n_peaks')} / {tp.get('ldlj')} | {stp} |")
    txt = "\n".join(lines)
    if root.exists():
        (root / "summary.md").write_text(txt + "\n")
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "matrix", "summary"))
    ap.add_argument("scenario", choices=tuple(PLANS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tag", default="v3", help="result folder tag; 'summary' takes 'all' for every tag")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cfg", default="{}", help="JSON plan / skill overrides")
    ap.add_argument("--body", default=None, help="JSON body options merged over task.yaml's body (new physics options)")
    a = ap.parse_args(argv)
    cfg = json.loads(a.cfg)
    body_over = json.loads(a.body) if a.body else None
    if a.cmd == "run":
        r = run_one(a.scenario, a.seed, out=a.out, video=a.video, cfg=cfg, tag=a.tag, body_over=body_over)
        print(json.dumps({k: r.get(k) for k in ("success", "criteria", "steps", "error", "events", "grip", "thumb",
                                                 "motion", "closure", "cup", "table", "slip_in_hand_mm", "timing")},
                         indent=1, default=_js))
        return 0
    if a.cmd == "matrix":
        seeds = [int(s) for s in a.seeds.split(",")]
        jobs = [(a.scenario, s, a.tag, a.video, cfg, body_over) for s in seeds]
        if a.jobs > 1:
            from multiprocessing import get_context
            with get_context("spawn").Pool(a.jobs) as pool:
                res = pool.map(_run_job, jobs)
        else:
            res = [_run_job(j) for j in jobs]
        for r in res:
            print(r.get("seed"), r.get("success"), r.get("error") and str(r.get("error"))[:300])
        print(summary(a.scenario, a.tag))
        return 0
    print(summary(a.scenario, None if a.tag == "all" else a.tag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
