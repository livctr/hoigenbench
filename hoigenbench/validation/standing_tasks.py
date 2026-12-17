"""Standing tasks: what the standing body (body option ``stance: standing``) can do at counters and doors, and the
grasp bench's standing option.

    python -m hoigenbench.validation.standing_tasks reach   [--heights 0.86,0.90,0.914] [--out DIR]
    python -m hoigenbench.validation.standing_tasks balance [--loads 0,0.5,1.0]
    python -m hoigenbench.validation.standing_tasks forces
    python -m hoigenbench.validation.standing_tasks pulses
    python -m hoigenbench.validation.standing_tasks low
    python -m hoigenbench.validation.standing_tasks bench --objects water_bottle_500ml --family power --sides R \
        --seeds 101-120 --run sb_heldout [--counter-h 0.90]

Scenarios (SMPL-X neutral, preset v3 + stance: standing, sway off; every run through hoigenbench.sim.env.Env, so the
body is the one a policy drives; results under results/standing/):
  reach    KINEMATIC reach map on the policy's private model (skills.kin) at the settled standing pose: wrap goals of a
           66 mm cylinder on counters 0.86 / 0.90 / 0.914 m, and lever-handle goals on a door plane at 0.90-1.10 m, over
           distances from the counter edge / door; strategies arm only and arm + bounded spine (skills.standing
           TRUNK_BOX_DEG); oblique tilts 0-45 deg; the static forward COM shift of each solved posture against the
           forward functional margin (the stance monitor's base of support).
  balance  DYNAMIC: the right arm driven to reach-map points (min-jerk, two speeds) and held 3 s, with a point load of
           0 / 0.5 / 1.0 kg at the hand (a rig: the load's weight AND inertia, m (g - a_hand), applied to the hand body as
           an external force; labelled a rig, not a grasp), with and without the skills.standing lean coupling:
           stance kept, functional margin, COP excursion.
  forces   DYNAMIC: a sustained horizontal force on the hand at ~0.9 m (push / pull / sideways, 20-60 N; a rig) with
           and without an anticipatory lean command: what doors and gaskets can ask of the stance.
  low      DYNAMIC: hip / spine / knee bends with the arms down: the lowest hand point in front of the toes.
  bench    the grasp bench at a counter (standing option; `bench_task` / `run_trial` of hoigenbench.grasp.bench with
           the standing scene and skills.standing.adapt_plan): held-out seeds with Wilson 95 % intervals.

Labels: calibrated / validated / derived / descriptive / chosen.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "standing"
G = 9.81

# ---- counter, door and stance (sources) -------------------------------------------------------------------------------
# Counter heights: EN 1116:2004/2018 (coordinating sizes for kitchen furniture) worktop heights 850 / 900 / 950 mm (CATAS
# summary of the standard, read 2026-11-14; the standard's text not read); US stock base cabinets + top: 36 in = 914 mm
# (NKBA Kitchen Planning Guidelines as quoted by secondary sources; the NKBA text not read); ADA 2010 804.3 accessible
# work surface 34 in = 865 mm max. The study uses 0.86, 0.90, 0.914 m.
COUNTER_HEIGHTS = (0.86, 0.90, 0.914)
COUNTER_H = 0.90                 # the bench's standing counter (EN 1116's middle height)
COUNTER_DEPTH = 0.60             # chosen: a base cabinet + top is ~0.60-0.64 m deep (common practice; not sourced)
# Door hardware: ADA 2010 404.2.7 -> 309.4: operable parts 34-48 in (865-1220 mm) above the floor (Access Board guide,
# read 2026-11-14). Study heights 0.90 / 1.00 / 1.10 m.
DOOR_HEIGHTS = (0.90, 1.00, 1.10)
# Where the person stands: heels' midpoint 0.30 m behind the counter edge, i.e. toe tips ~7.5 cm behind it (chosen: a
# base cabinet's toe kick is ~75 mm deep and the top overhangs the doors by ~25 mm, so toes at the plinth are ~10 cm
# behind the edge; the first standing demo used the same feet).
FEET_XY = (0.0, -0.30)
# The object's nominal spot on the counter for the bench (right hand; left = mirror): 0.15 m in from the edge, in front
# of the shoulder (chosen: inside the arm-only reach of the oblique wrap, reach map; the seated bench's spot is 0.22 m
# in from a 0.74 m table's edge with the shoulder 0.38 m behind it).
SPOT = {"R": (0.13, 0.15), "L": (-0.13, 0.15)}


def counter_item(h: float = COUNTER_H, depth: float = COUNTER_DEPTH) -> dict:
    """A counter top as the scene's table (front edge at y = 0, open underneath like the table builder)."""
    return {"name": "table", "type": "table", "params": {"width": 1.2, "depth": float(depth), "height": float(h),
                                                         "top_thickness": 0.04}}


def standing_spec(furniture=(), objects=(), duration: float = 20.0, feet_xy=FEET_XY, sway: bool = False) -> dict:
    from hoigenbench.validation import standing as ST
    spec = ST.task_spec(sway=sway, furniture=list(furniture), objects=list(objects), duration=duration, feet_xy=feet_xy)
    spec["assist"] = False
    return spec


def make_env(counter_h: float | None = COUNTER_H, objects=(), duration: float = 20.0, feet_xy=FEET_XY, stance_end=False,
             workdir=None):
    """A standing env (reset) with a counter of height counter_h (None: a low 0.5 m table out of the way, so the
    policy's scene model has its table)."""
    from hoigenbench.sim.env import Env
    from hoigenbench.validation import standing as ST
    fur = [counter_item(counter_h)] if counter_h else [counter_item(0.5, 0.4)]
    env = Env(ST._Task(standing_spec(fur, objects, duration, feet_xy)), **({"workdir": workdir} if workdir else {}))
    env.stance_end = stance_end
    obs = env.reset()
    return env, obs


def context(env, obs):
    """A SkillContext for the env's info / obs (the executor's layers: scene, kin, hands)."""
    from hoigenbench.skills.executor import Plan, PlanExecutor
    ex = PlanExecutor(env.info, Plan())
    ctx = ex.ctx
    ctx.obs = obs
    ctx.t = float(obs["t"])
    ctx.scene.update(obs)
    ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
    ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
    ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
    return ctx


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def minjerk(a: float) -> float:
    a = float(np.clip(a, 0.0, 1.0))
    return a * a * a * (10 - 15 * a + 6 * a * a)


# =====================================================================================================================
# the grasp bench's standing option
# =====================================================================================================================
def standing_bench_spec(spec: dict, side: str, pl: dict, counter_h: float = COUNTER_H, feet_xy=FEET_XY,
                        spot: dict | None = None) -> dict:
    """The seated bench spec (bench.bench_task) turned into the standing bench, in place: a counter instead of the
    table and chair, the standing body (stance: standing, initial pose standing at feet_xy), the object moved from the
    seated spot to the standing spot with the SAME seed perturbation (pl: api.placement's record, updated in place)."""
    from hoigenbench.grasp import api
    spot = spot or SPOT
    seated = api.SPOT[side]
    obj = spec["scene"]["objects"][0]
    x, y = (float(v) for v in obj["on_table"])
    # the entry's own spot (support.spot) is a seated-table spot too: the standing spot keeps only the seed's offset
    dx, dy = float(pl.get("dx", 0.0)), float(pl.get("dy", 0.0))
    nx, ny = float(spot[side][0]) + dx, float(spot[side][1]) + dy
    obj["on_table"] = [nx, ny]
    pl["xy"] = [nx, ny]
    pl["seated_xy"] = [x, y]
    pl["posture"] = "standing"
    spec["scene"]["furniture"] = [counter_item(counter_h)]
    spec["body"] = {**dict(spec.get("body") or {}), "preset": "v3", "stance": "standing"}
    spec["initial_pose"] = "standing"
    spec["initial_pose_args"] = {"feet_xy": [float(feet_xy[0]), float(feet_xy[1])]}
    spec["tags"] = ["standing", "grasp-bench"]
    spec["title"] = spec.get("title", "") + " (standing, counter %.3f m)" % counter_h
    spec.setdefault("bench", {}).update({"posture": "standing", "counter_h": float(counter_h), "feet_xy": list(feet_xy),
                                         "spot": [float(spot[side][0]), float(spot[side][1])], "seated_spot": list(seated)})
    return spec


def _install_standing_bench(counter_h: float, adapter: dict | None):
    """Until the bench has its own standing option: patch THIS process's bench (bench_task -> standing scene;
    BenchPolicy.build -> skills.standing.adapt_plan). Nothing on disk changes; the trial record says so."""
    from hoigenbench.grasp import bench
    if getattr(bench, "_sb_standing", None) is not None:
        bench._sb_standing.update(counter_h=counter_h, adapter=adapter or {})
        return bench
    orig_task, orig_cls = bench.bench_task, bench._policy_class
    state = {"counter_h": counter_h, "adapter": adapter or {}}

    def bench_task(entry, side, seed, **kw):
        task, pl, used = orig_task(entry, side, seed, **kw)
        standing_bench_spec(task.spec, side, pl, state["counter_h"])
        return task, pl, used

    def policy_class():
        Base = orig_cls()

        class StandingBenchPolicy(Base):
            def build(self, info, ctx):
                from hoigenbench.skills import standing
                plan = super().build(info, ctx)
                ad = state["adapter"]
                if ad.get("off"):
                    return plan
                return standing.adapt_plan(plan, ctx, reach_kw=ad.get("reach"), home_kw=ad.get("home"))
        return StandingBenchPolicy

    bench.bench_task, bench._policy_class = bench_task, policy_class
    bench._sb_standing = state
    return bench


def run_bench_trial(obj, family: str, side: str, seed: int, out: Path, counter_h: float = COUNTER_H,
                    adapter: dict | None = None, **kw) -> dict:
    bench = _install_standing_bench(counter_h, adapter)
    rec = bench.run_trial(obj, family, side, seed, out, **kw)
    rec["posture"] = {"stance": "standing", "counter_h": counter_h, "feet_xy": list(FEET_XY), "spot": list(SPOT[side]),
                      "adapter": adapter or {}, "via": "validation/standing_tasks.py (in-process patch of bench)"}
    (Path(out) / "trial.json").write_text(json.dumps(rec, indent=1, default=bench._js))
    return rec


def _bench_job(args):
    obj, family, side, seed, out, counter_h, adapter, kw = args
    import traceback
    try:
        rec = run_bench_trial(obj, family, side, seed, Path(out), counter_h, adapter, log=lambda *a: None, **kw)
        from hoigenbench.grasp import bench
        return json.loads(json.dumps(rec, default=bench._js))
    except Exception as e:                                  # noqa: BLE001
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "error.txt").write_text(traceback.format_exc())
        return {"object": obj, "family": family, "side": side, "seed": seed, "success": False,
                "run": {"error": f"{type(e).__name__}: {e}"}, "out": str(out)}


def bench_runs(objects, family: str, sides, seeds, run: str, counter_h: float = COUNTER_H, adapter: dict | None = None,
               skip_done: bool = True, **kw) -> list[dict]:
    """Serial (one slot): every (object, side, seed); results/standing/bench/<run>/<object>/<family>/<side>/seed<k>/."""
    from hoigenbench.grasp import bench
    recs = []
    for o in objects:
        for s in sides:
            for sd in seeds:
                out = OUT / "bench" / run / o / family / s / f"seed{sd}"
                if skip_done and (out / "trial.json").exists():
                    recs.append(json.loads((out / "trial.json").read_text()))
                    continue
                r = _bench_job((o, family, s, sd, str(out), counter_h, adapter, kw))
                print(bench.line(r) if "metrics" in r else f"[standing bench] {o} {s} s{sd}: {r.get('run')}", flush=True)
                recs.append(r)
    return recs


def bench_summary(run: str) -> dict:
    """Per object x side: n, success, held, grasped, stage counts of the fails, Wilson 95 % intervals, grip/load,
    stance losses; split tuned (1-8) / held out (101-120)."""
    from hoigenbench.grasp import api
    root = OUT / "bench" / run
    cells: dict = {}
    for f in sorted(root.glob("*/*/*/seed*/trial.json")):
        r = json.loads(f.read_text())
        key = (r["object"], r["family"], r["side"], api.split_of(int(r["seed"])))
        c = cells.setdefault(key, {"n": 0, "success": 0, "held": 0, "grasped": 0, "stance_lost": 0, "fails": {},
                                   "grip_load": [], "seeds_ok": [], "errors": []})
        c["n"] += 1
        c["success"] += int(bool(r.get("success")))
        c["held"] += int(bool(r.get("held")))
        st = ((r.get("metrics") or {}).get("stages") or {})
        c["grasped"] += int(bool(st.get("grasped")))
        err = str((r.get("run") or {}).get("error") or "")
        if "stance lost" in err:
            c["stance_lost"] += 1
        if err:
            c["errors"].append(err[:100])
        if r.get("success"):
            c["seeds_ok"].append(int(r["seed"]))
        else:
            k = str(r.get("stage_reached"))
            c["fails"][k] = c["fails"].get(k, 0) + 1
        gl = ((r.get("metrics") or {}).get("grip_load") or {}).get("median")
        if gl is not None:
            c["grip_load"].append(float(gl))
    out = {}
    for (o, fam, s, split), c in cells.items():
        lo, hi = wilson(c["success"], c["n"])
        c["wilson95"] = [round(lo, 3), round(hi, 3)]
        c["grip_load_median"] = float(np.median(c["grip_load"])) if c["grip_load"] else None
        out[f"{o}|{fam}|{s}|{split}"] = c
    return out


# =====================================================================================================================
# kinematic reach check / reach map (the policy's private model at the settled standing pose; no physics stepping)
# =====================================================================================================================


def _lever_R(side: str) -> np.ndarray:
    """Hand link rotation for an overhand grip of a horizontal handle in front: palm down, fingers forward (+y),
    thumb toward the midline. Hand frame: palm normal -z, thumb -y, fingers -x (right) / +x (left)."""
    if side == "R":
        return np.column_stack([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return np.column_stack([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class ReachChecker:
    """Kinematic reach checks on the standing body (skills.kin on the settled standing pose, legs fixed, root = the
    measured pelvis). One env build (~8 s); then each check is a few IK solves.

        rc = ReachChecker(counter_h=0.90)                         # None: no counter (a 0.5 m table out of the way)
        rc.check({"kind": "wrap", "p": [0.13, 0.15, 0.90], "radius": 0.033, "h": 0.05})   # object base on the counter
        rc.check({"kind": "lever", "p": [0.20, 0.35, 1.00]})                             # handle grip centre
        rc.check({"kind": "point", "p": [0.0, 0.3, 0.6]})                                # wrist position only
    Returns per strategy (arm, trunk = arm + spine inside skills.standing.TRUNK_BOX_DEG): the smallest tilt (deg,
    fingers down) that is reached (IK ok: <= 5 mm, <= 5 deg, no keep-out penetration), its errors, the trunk lean, and
    the static forward shift of the body's centre of mass at that posture with the forward functional margin left
    (stance monitor: FBOS front - (quiet COM + shift))."""

    def __init__(self, counter_h: float | None = COUNTER_H, feet_xy=FEET_XY, side: str = "R"):
        self.env, self.obs = make_env(counter_h, feet_xy=feet_xy, duration=5.0)
        self.ctx = context(self.env, self.obs)
        self.side = side
        self.counter_h = counter_h
        b = self.env.balance
        self.fwd_lim = float(b.box[1])               # functional base front, m ahead of the ankle midpoint
        self.anchor = b.anchor.copy()
        kin = self.ctx.kin
        kin.sync(self.obs["mj_qpos"])
        kin.set_commanded(self.ctx.cmd.targets)
        from hoigenbench.skills.standing import com_ap
        self.com0 = com_ap(kin)
        self.com0_ahead = float(self.env.data.subtree_com[b.hips][1] - b.anchor[1])
        L = self.env.info["link_names"]
        self.shoulder = np.asarray(self.obs["link_pos"][L.index("RightArm" if side == "R" else "LeftArm")], float)
        self._shapes = {}

    def _wrap_goal(self, p, radius, h):
        from types import SimpleNamespace
        key = round(float(radius), 4)
        if key not in self._shapes:
            hm = self.ctx.hands[self.side]
            sh = hm.shape("wrap", radius=radius, thumb="body", h=h, height=max(0.12, h + 0.05),
                          profile=[[0.0, radius], [max(0.12, h + 0.05), radius]])
            sh.shoulder = self.shoulder.copy()
            sh.shoulder_az_offset = 45.0 if self.side == "R" else -45.0
            self._shapes[key] = sh
        sh = self._shapes[key]
        vo = SimpleNamespace(axis=np.array([0.0, 0.0, 1.0]), base=np.asarray(p, float), name="v")
        return sh.wrist_for(vo, region=(h, None)), np.asarray(p, float) + np.array([0.0, 0.0, h]), sh

    def check(self, tgt: dict, tilts=(0.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0), strategies=("arm", "trunk"),
              keep_targets: bool = False) -> dict:
        from hoigenbench.skills import standing as SS
        from hoigenbench.skills.kin import Pose
        from hoigenbench.skills.reach import keep_outs
        ctx, kin = self.ctx, self.ctx.kin
        kind = tgt.get("kind", "wrap")
        p = np.asarray(tgt["p"], float)
        hand_q, w_rot = None, 0.5
        if kind == "wrap":
            P0, c0, sh = self._wrap_goal(p, float(tgt.get("radius", 0.033)), float(tgt.get("h", 0.05)))
            hand_q = sh.at(1.0)
        elif kind == "lever":
            R = _lever_R(self.side)
            c0 = p.copy()
            P0 = Pose(p - 0.075 * np.array([0.0, 1.0, 0.0]) + np.array([0.0, 0.0, 0.03]), R)   # wrist behind/above grip
        else:
            P0, c0, w_rot, tilts = Pose(p, np.eye(3)), p.copy(), 0.0, (0.0,)
        ko = keep_outs(ctx, self.side)
        out = {"target": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in tgt.items()}}
        for strat in strategies:
            trunk = strat == "trunk"
            # 2026-11-16: judge the error at the returned posture (Kin.solve err="final"; the legacy error is
            # measured before the solver's last step and under-reports an unsettled solve)
            kw = {"trunk": trunk, "keep_out": ko, "w_rot": w_rot, "err": "final"}
            if hand_q is not None:
                kw["hand_q"] = hand_q
            if trunk:
                kw["trunk_mode"] = "always"
                kw["trunk_bounds"] = {n: (float(ctx.cmd.targets[ctx.cmd.index[n]]) + math.radians(SS.TRUNK_BOX_DEG[
                    n.split("_")[-1]][0]), float(ctx.cmd.targets[ctx.cmd.index[n]]) + math.radians(SS.TRUNK_BOX_DEG[
                        n.split("_")[-1]][1])) for n in __import__("hoigenbench.skills.kin", fromlist=["TRUNK"]).TRUNK
                    if n in ctx.cmd.index}
            best, rows = None, []
            for t in tilts:
                P = SS.tilt_pose(P0, c0, t) if t else P0
                kin.sync(self.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                s = kin.solve(self.side, P, iters=150, restarts=True, **kw)
                dcom = SS.com_ap(kin) - self.com0
                err_mm, rot = 1e3 * s.pos_err_m, math.degrees(s.rot_err_rad)
                ok = bool(s.ok) if w_rot > 0 else bool(s.pos_err_m <= 0.005 and s.keepout_violation_m <= 1e-4)
                row = {"tilt": t, "ok": ok, "err_mm": round(err_mm, 1), "rot_deg": round(rot, 1),
                       "_targets": dict(s.targets),
                       "lean_deg": {k: round(v, 1) for k, v in (s.lean_deg or {}).items() if abs(v) >= 0.5},
                       "com_shift_mm": round(1e3 * dcom, 1),
                       "fwd_margin_mm": round(1e3 * (self.fwd_lim - self.com0_ahead - dcom), 1)}
                rows.append(row)
                if ok:
                    best = row
                    break
                if best is None or err_mm + rot < best["err_mm"] + best["rot_deg"]:
                    best = row
            kin.sync(self.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            targets = best.pop("_targets", None) if best else None
            for r_ in rows:
                r_.pop("_targets", None)
            out[strat] = {"reached": bool(best and best["ok"]), "best": best, "tried": rows}
            if keep_targets:
                out[strat]["targets"] = targets
        return out


# =====================================================================================================================
# dynamic balance: reach, hold, return with a point load at the hand (a rig)
# =====================================================================================================================
def balance_trial(targets: dict, T: float = 1.2, hold: float = 3.0, m_load: float = 0.0, lean_m: float = 0.0,
                  counter_h: float = COUNTER_H, load_from: str = "arrive") -> dict:
    """Joint-space minimum-jerk reach from rest to `targets` (actuator -> rad: an IK posture from ReachChecker) over T,
    hold `hold` s, return over T, settle 1 s. A point load m_load (kg) rides on the right hand from arrival (load_from
    'arrive': picked up at the target and brought back) or from the start ('start'): force m (g - a_hand) on the hand
    body (rig). lean_m: the lean command (ankle targets) ramped with the reach and back with the return."""
    env, obs = make_env(counter_h, duration=2 * T + hold + 4.0)
    info = env.info
    names = list(info["actuator_names"])
    u0 = np.asarray(obs["targets"], float).copy()
    u1 = u0.copy()
    for k, v in targets.items():
        if k in names:
            u1[names.index(k)] = float(v)
    ia = [names.index(n) for n in ("R_ankle_plantar", "L_ankle_plantar")]
    h = float(env.balance.h)
    dq = -float(lean_m) / h
    hand = env.model.body("RightHand").id
    dt = 1.0 / env.control_hz
    p_prev = v_prev = None
    rows = {"t": [], "margin": [], "cop": [], "com": [], "lost": [], "hand": [], "F": [], "hand_env_N": []}
    L = set(info["link_names"])
    t_end = 2 * T + hold + 1.0
    lost = 0
    for k in range(int(round(t_end / dt))):
        t = (k + 1) * dt
        s_ = minjerk(t / T) if t <= T + hold else 1.0 - minjerk((t - T - hold) / T)
        u = u0 + s_ * (u1 - u0)
        u[ia] = u0[ia] + s_ * dq
        p = env.data.xipos[hand].copy()
        v = (p - p_prev) / dt if p_prev is not None else np.zeros(3)
        a = (v - v_prev) / dt if v_prev is not None else np.zeros(3)
        p_prev, v_prev = p, v
        on = m_load > 0 and ((load_from == "start") or (t >= T)) and t <= 2 * T + hold
        F = m_load * (np.array([0.0, 0.0, -G]) - np.clip(a, -30, 30)) if on else np.zeros(3)
        env.data.xfrc_applied[:] = 0.0
        env.data.xfrc_applied[hand, :3] = F
        obs = env.step(u)
        e = obs["extra"]
        rows["t"].append(t); rows["margin"].append(e["stance_margin"]); rows["cop"].append(e["stance_cop"])
        rows["com"].append(e["stance_com"]); rows["lost"].append(e["stance_lost"]); rows["hand"].append(p)
        rows["F"].append(F)
        rows["hand_env_N"].append(sum(float(c["force"]) for c in obs["contacts"] for a, b in ((c["a"], c["b"]), (c["b"], c["a"]))
                                      if a.startswith("RightHand") and b not in L))
        if e["stance_lost"]:
            lost = int(e["stance_lost"])
            break
    R = {k: np.asarray(v, float) for k, v in rows.items()}
    heel, toe = __import__("hoigenbench.validation.standing", fromlist=["foot_length"]).foot_length(env)
    return {"T": T, "m_load": m_load, "lean_mm": round(1e3 * lean_m, 1), "lost": lost,
            "lost_kind": env.balance.lost_info.get("kind"), "t_lost": round(float(R["t"][-1]), 2) if lost else None,
            "margin_min_mm": round(1e3 * float(np.nanmin(R["margin"])), 1),
            "cop_ap_range_mm": [round(1e3 * float(np.nanmin(R["cop"][:, 0])), 1), round(1e3 * float(np.nanmax(R["cop"][:, 0])), 1)],
            "com_ap_range_mm": [round(1e3 * float(R["com"][:, 0].min()), 1), round(1e3 * float(R["com"][:, 0].max()), 1)],
            "cop_hold_mm": round(1e3 * float(np.nanmean(R["cop"][(R["t"] > T + 1.5) & (R["t"] < T + hold), 0])), 1)
            if not lost else None,
            "hand_ap_from_ankles_mm": round(1e3 * float((R["hand"][int(min(len(R["t"]) - 1, (T + 0.5) / dt))][1]
                                                         - env.balance.anchor[1])), 1),
            "foot_mm": [round(1e3 * heel, 1), round(1e3 * toe, 1)], "fbos_mm": (1e3 * np.asarray(env.balance.box)).round(1).tolist(),
            "load_peak_N": round(float(np.max(np.linalg.norm(R["F"], axis=1))), 1),
            "hand_env_contact_max_N": round(float(np.max(R["hand_env_N"])), 1), "counter_h": counter_h}


def balance_study(ys=(0.05, 0.15, 0.25, 0.35, 0.45), x: float = 0.13, loads=(0.0, 0.5, 1.0), Ts=(1.2, 0.6),
                  counter_h: float = COUNTER_H, exec_counter: bool = False, out: Path | None = None) -> dict:
    """Reach-hold-return with loads at increasing distance, slow and fast, without / with the lean coupling. The
    postures are solved WITH the counter (keep-outs); the trials run WITHOUT it by default (exec_counter False): a
    joint-space interpolation from the hanging arm sweeps the hand through the counter's edge, and pressing on the
    counter pushes the body back (first run: step_back from 0.15 m in, the hand on the counter), which is a path
    problem, not the balance question asked here."""
    rc = ReachChecker(counter_h)
    res = {"counter_h": counter_h, "exec_counter": exec_counter, "x": x, "rows": []}
    M = float(rc.env.balance.mass)
    for y in ys:
        r = rc.check({"kind": "wrap", "p": [x, y, counter_h], "radius": 0.033, "h": 0.05}, keep_targets=True)
        strat = "arm" if r["arm"]["reached"] else "trunk"
        tg = r[strat].get("targets")
        b = r[strat]["best"]
        if not tg:
            continue
        for m_ in loads:
            for T in Ts:
                for coupled in (False, True):
                    dcom = 1e-3 * float(b["com_shift_mm"])
                    hand_ahead = 0.5 * (y + 0.26)                       # rough: the load's moment arm share
                    lean = float(np.clip(dcom + m_ * hand_ahead / M, 0.0, 0.035)) if coupled else 0.0
                    row = balance_trial(tg, T=T, m_load=m_, lean_m=lean, counter_h=counter_h if exec_counter else None)
                    row.update({"y_in_from_edge": y, "strategy": strat, "tilt": b["tilt"], "ik_err_mm": b["err_mm"],
                                "com_shift_static_mm": b["com_shift_mm"], "coupled": coupled})
                    print(json.dumps(row), flush=True)
                    res["rows"].append(row)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / ("balance.json" if not exec_counter else "balance_with_counter.json")).write_text(
            json.dumps(res, indent=1, default=float))
    return res


# =====================================================================================================================
# sustained hand forces (doors, gaskets) and low reach (bends) -- rigs on the standing body
# =====================================================================================================================
def force_trial(direction: str, newton: float, lean_m: float = 0.0, arm: str = "hang", t_lean: float = 0.5,
                T_lean: float = 1.5, t_force: float = 3.0, ramp: float = 1.0, hold: float = 5.0) -> dict:
    """A horizontal force on the right hand link (a rig: xfrc_applied), ramped in over `ramp` s from t_force and held:
    'push' = the hand pushes forward (the world pushes the hand back, -y), 'pull' (+y on the hand), 'right' (+x on
    the hand), 'left' (-x). arm 'hang' (hand at ~0.87 m) or 'door' (the arm solved to a grip at (0.17, 0.15, 1.0)).
    lean_m: the anticipatory lean command (ankle targets: + forward), ramped over T_lean from t_lean (before the
    force)."""
    env, obs = make_env(None, duration=t_force + ramp + hold + 1.0)
    info = env.info
    names = list(info["actuator_names"])
    u0 = np.asarray(obs["targets"], float).copy()
    u1 = u0.copy()
    if arm == "door":
        from hoigenbench.skills.kin import Pose
        ctx = context(env, obs)
        kin = ctx.kin
        kin.sync(obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        sol = kin.solve("R", Pose(np.array([0.17, 0.15, 1.0]), np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])),
                        trunk=False, w_rot=0.05, iters=200, restarts=True)
        for k, v in sol.targets.items():
            u1[names.index(k)] = v
    ia = [names.index(n) for n in ("R_ankle_plantar", "L_ankle_plantar")]
    dq = -float(lean_m) / float(env.balance.h)
    hand = env.model.body("RightHand").id
    vec = {"push": (0, -1, 0), "pull": (0, 1, 0), "right": (1, 0, 0), "left": (-1, 0, 0)}[direction]
    dt = 1.0 / env.control_hz
    rows = {"t": [], "cop": [], "com": [], "margin": [], "hand": []}
    lost = 0
    for k in range(int(round((t_force + ramp + hold) / dt))):
        t = (k + 1) * dt
        u = u0 + minjerk(t / 1.5) * (u1 - u0)
        u[ia] = u0[ia] + minjerk((t - t_lean) / T_lean) * dq
        env.data.xfrc_applied[:] = 0.0
        env.data.xfrc_applied[hand, :3] = newton * minjerk((t - t_force) / ramp) * np.asarray(vec, float)
        obs = env.step(u)
        e = obs["extra"]
        rows["t"].append(t); rows["cop"].append(e["stance_cop"]); rows["com"].append(e["stance_com"])
        rows["margin"].append(e["stance_margin"]); rows["hand"].append(env.data.xpos[hand].copy())
        if e["stance_lost"]:
            lost = int(e["stance_lost"])
            break
    R = {k: np.asarray(v, float) for k, v in rows.items()}
    held = R["t"] > t_force + ramp + hold - 1.5
    i0 = int(min(len(R["t"]) - 1, round(t_force / dt) - 1))
    return {"dir": direction, "N": newton, "arm": arm, "lean_mm": round(1e3 * lean_m, 1), "lost": lost,
            "lost_kind": env.balance.lost_info.get("kind"), "t_lost_after_onset": round(float(R["t"][-1] - t_force), 2)
            if lost else None, "hand_z": round(float(R["hand"][i0][2]), 3),
            "margin_min_mm": round(1e3 * float(np.nanmin(R["margin"])), 1),
            "com_end_mm": (1e3 * R["com"][held].mean(0)).round(1).tolist() if held.any() and not lost else None,
            "cop_end_mm": (1e3 * np.nanmean(R["cop"][held], 0)).round(1).tolist() if held.any() and not lost else None,
            "hand_deflection_mm": (1e3 * (R["hand"][-1] - R["hand"][i0])).round(1).tolist(),
            "fbos_mm": (1e3 * np.asarray(env.balance.box)).round(1).tolist()}


FORCE_CASES = (("push", 20, 0.0, "hang"), ("push", 30, 0.0, "hang"), ("push", 40, 0.0, "hang"), ("push", 40, 0.045, "hang"),
               ("push", 60, 0.045, "hang"), ("pull", 20, 0.0, "hang"), ("pull", 30, 0.0, "hang"),
               ("pull", 30, -0.020, "hang"), ("pull", 40, -0.020, "hang"), ("right", 30, 0.0, "hang"),
               ("left", 30, 0.0, "hang"), ("right", 60, 0.0, "hang"), ("push", 20, 0.0, "door"), ("push", 40, 0.045, "door"),
               ("pull", 20, 0.0, "door"), ("right", 30, 0.0, "door"), ("left", 30, 0.0, "door"),
               ("lean_only", 0, 0.045, "hang"), ("lean_only", 0, 0.060, "hang"), ("lean_only", 0, -0.040, "hang"))


def force_study(cases=FORCE_CASES, out: Path | None = None) -> dict:
    rows = []
    for d, n, lean, arm in cases:
        r = force_trial("push" if d == "lean_only" else d, float(n), lean, arm)
        r["case"] = d
        print(json.dumps(r), flush=True)
        rows.append(r)
    res = {"rows": rows, "note": "rig: horizontal force on the right hand link (xfrc_applied), ramped 1 s, held 5 s; "
                                 "lean = the policy's lean command (ankle targets), ramped 1.5 s from 0.5 s"}
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "forces.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def bend_trial(hip_deg: float, spine_deg: float = 0.0, knee_deg: float = 0.0, arm_flex_deg: float = 0.0,
               T: float = 2.5, hold: float = 3.0) -> dict:
    """Bend (minimum-jerk joint targets over T, held): both hips flexed hip_deg, the spine spine_deg in all, both knees
    knee_deg, both shoulders flexed arm_flex_deg. The lowest hand point (finger / hand body origins), where it is
    relative to the toe tips, the COM drop and whether the stance holds."""
    from hoigenbench.validation import standing as ST
    env, obs = make_env(None, duration=T + hold + 1.0)
    names = list(env.info["actuator_names"])
    lo, hi = env.info["actuator_ranges"][:, 0], env.info["actuator_ranges"][:, 1]
    grp = {"hip": ["R_hip_flex", "L_hip_flex"], "knee": ["R_knee_flex", "L_knee_flex"],
           "spine": ["Spine1_flex", "Spine2_flex", "Chest_flex"], "arm": ["R_shoulder_flex", "L_shoulder_flex"]}
    amt = {"hip": hip_deg, "knee": knee_deg, "spine": spine_deg / 3.0, "arm": arm_flex_deg}
    u0 = np.asarray(obs["targets"], float).copy()
    u1 = u0.copy()
    for g, js in grp.items():
        for j in js:
            u1[names.index(j)] += math.radians(amt[g])
    u1 = np.clip(u1, lo, hi)
    m, d = env.model, env.data
    L = env.info["link_names"]
    hand_ids = [m.body(n).id for n in L if n.startswith(("RightHand", "LeftHand"))]
    heel, toe = ST.foot_length(env)
    toe_y = float(env.balance.anchor[1] + toe)
    z0 = float(d.subtree_com[env.balance.hips][2])
    dt = 1.0 / env.control_hz
    low, low_y, drop, marg, lost = 9.0, 0.0, 0.0, 9.0, 0
    for k in range(int(round((0.5 + T + hold) / dt))):
        t = (k + 1) * dt
        obs = env.step(u0 + minjerk((t - 0.5) / T) * (u1 - u0))
        zs = [(float(d.xpos[i][2]), float(d.xpos[i][1])) for i in hand_ids]
        z, y = min(zs)
        if z < low:
            low, low_y = z, y
        drop = max(drop, z0 - float(d.subtree_com[env.balance.hips][2]))
        marg = min(marg, float(obs["extra"]["stance_margin"]))
        if obs["extra"]["stance_lost"]:
            lost = int(obs["extra"]["stance_lost"])
            break
    q = lambda n: round(math.degrees(float(d.qpos[m.jnt_qposadr[m.joint(n).id]])), 1)
    return {"hip_cmd": hip_deg, "spine_cmd": spine_deg, "knee_cmd": knee_deg, "arm_flex": arm_flex_deg,
            "lowest_hand_point_m": round(low, 3), "ahead_of_toes_m": round(low_y - toe_y, 3),
            "com_drop_mm": round(1e3 * drop, 1), "margin_min_mm": round(1e3 * marg, 1), "lost": lost,
            "lost_kind": env.balance.lost_info.get("kind"), "hip_meas": q("R_hip_flex"), "knee_meas": q("R_knee_flex"),
            "ankle_meas": q("R_ankle_plantar")}


def pulse_trial(direction: str, newton: float, hold_s: float, lean_m: float = 0.0) -> dict:
    """A brief hand-force pulse (a door gasket's breakaway peak; rig): the arm at a grip at (0.17, 0.15, 1.0) m, the
    force ramped up over 0.15 s from t = 3 s, held hold_s, ramped down over 0.15 s, then 3 s free; lean_m: a lean
    command (ankle targets) ramped over 1.5 s from 0.5 s."""
    from hoigenbench.skills.kin import Pose
    env, obs = make_env(None, duration=9.0)
    names = list(env.info["actuator_names"])
    u0 = np.asarray(obs["targets"], float).copy()
    u1 = u0.copy()
    ctx = context(env, obs)
    kin = ctx.kin
    kin.sync(obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    sol = kin.solve("R", Pose(np.array([0.17, 0.15, 1.0]), np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])),
                    trunk=False, w_rot=0.05, iters=200, restarts=True)
    for k, v in sol.targets.items():
        u1[names.index(k)] = v
    ia = [names.index(n) for n in ("R_ankle_plantar", "L_ankle_plantar")]
    dq = -float(lean_m) / float(env.balance.h)
    hand = env.model.body("RightHand").id
    vec = np.array({"push": (0, -1, 0), "pull": (0, 1, 0), "right": (1, 0, 0), "left": (-1, 0, 0)}[direction], float)
    dt, t0, lost, marg = 1.0 / env.control_hz, 3.0, 0, 9.0
    for k in range(int(round((t0 + 0.3 + hold_s + 3.0) / dt))):
        t = (k + 1) * dt
        u = u0 + minjerk(t / 1.5) * (u1 - u0)
        u[ia] = u0[ia] + minjerk((t - 0.5) / 1.5) * dq
        a = minjerk((t - t0) / 0.15) - minjerk((t - t0 - 0.15 - hold_s) / 0.15)
        env.data.xfrc_applied[:] = 0.0
        env.data.xfrc_applied[hand, :3] = newton * a * vec
        obs = env.step(u)
        marg = min(marg, float(obs["extra"]["stance_margin"]))
        if obs["extra"]["stance_lost"]:
            lost = int(obs["extra"]["stance_lost"])
            break
    return {"dir": direction, "N": newton, "hold_s": hold_s, "lean_mm": 1e3 * lean_m, "arm": "door", "lost": lost,
            "kind": env.balance.lost_info.get("kind"), "margin_min_mm": round(1e3 * marg, 1)}


PULSE_CASES = (("pull", 48, 0.2, 0.0), ("pull", 48, 0.2, -0.02), ("pull", 48, 0.5, -0.02), ("pull", 40, 0.5, -0.02),
               ("pull", 30, 1.0, -0.02), ("right", 25, 3.0, 0.0), ("left", 25, 3.0, 0.0), ("left", 20, 3.0, 0.0),
               ("right", 30, 0.5, 0.0), ("left", 30, 0.5, 0.0))


def pulse_study(cases=PULSE_CASES, out: Path | None = None) -> dict:
    rows = []
    for c in cases:
        r = pulse_trial(*c)
        print(json.dumps(r), flush=True)
        rows.append(r)
    res = {"rows": rows, "note": "rig: force on the right hand link (arm at a 1.0 m grip), ramp 0.15 s up, hold, 0.15 s down"}
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "force_pulses.json").write_text(json.dumps(res, indent=1, default=float))
    return res


BEND_CASES = ((0, 0, 0, 0), (30, 0, 0, 0), (60, 30, 0, 0), (30, 10, 20, 40), (60, 30, 20, 40), (60, 30, 20, 70),
              (60, 30, 30, 80), (70, 30, 40, 90), (80, 30, 50, 100), (45, 20, 40, 60))


def bend_study(cases=BEND_CASES, out: Path | None = None) -> dict:
    rows = []
    for c in cases:
        r = bend_trial(*c)
        print(json.dumps(r), flush=True)
        rows.append(r)
    res = {"rows": rows, "note": "open-loop joint targets (no balance coupling beyond the body's own controller); lowest "
                                 "hand point = the lowest hand / finger body origin (skin ~1 cm lower); toes = toe tips"}
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "bends.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def reach_check(targets: list[dict], counter_h: float | None = COUNTER_H, feet_xy=FEET_XY, side: str = "R") -> list:
    """Kinematic reach check of several targets (ReachChecker.check each); for task authors' feasibility notes."""
    rc = ReachChecker(counter_h, feet_xy, side)
    return [rc.check(t) for t in targets]


def reach_map(heights=COUNTER_HEIGHTS, ys=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
              xs=(0.0, 0.13, 0.25), door_heights=DOOR_HEIGHTS, door_ds=(0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
              door_xs=(0.10, 0.20), out: Path | None = None) -> dict:
    """The counter map (wrap goals of a 66 mm cylinder, palm 5 cm above the top, at x across and y in from the edge)
    for each counter height, and the door map (lever grips at height z, d m in front of the ankle midpoint)."""
    res = {"counter": {}, "door": {}, "feet_xy": list(FEET_XY)}
    for hgt in heights:
        rc = ReachChecker(hgt)
        res["body"] = {"shoulder": rc.shoulder.round(3).tolist(), "ankle_mid": rc.anchor.round(3).tolist(),
                       "com_ahead_of_ankles_mm": round(1e3 * rc.com0_ahead, 1), "fbos_front_mm": round(1e3 * rc.fwd_lim, 1)}
        rows = []
        for y in ys:
            for x in xs:
                r = rc.check({"kind": "wrap", "p": [x, y, hgt], "radius": 0.033, "h": 0.05})
                r["x"], r["y_in_from_edge"] = x, y
                rows.append(r)
                print(f"counter {hgt:.3f} x {x:.2f} y {y:.2f}: arm {r['arm']['reached']} tilt {r['arm']['best']['tilt']} "
                      f"err {r['arm']['best']['err_mm']} | trunk {r['trunk']['reached']} tilt {r['trunk']['best']['tilt']} "
                      f"err {r['trunk']['best']['err_mm']} com +{r['trunk']['best']['com_shift_mm']} mm", flush=True)
        res["counter"][f"{hgt:.3f}"] = rows
    rc = ReachChecker(None)
    for hgt in door_heights:
        rows = []
        for d in door_ds:
            for x in door_xs:
                y = float(rc.anchor[1]) + d
                r = rc.check({"kind": "lever", "p": [x, y, hgt]}, tilts=(0.0, 15.0, 30.0, 45.0))
                r["x"], r["d_from_ankles"] = x, d
                rows.append(r)
                print(f"door {hgt:.2f} x {x:.2f} d {d:.2f}: arm {r['arm']['reached']} tilt {r['arm']['best']['tilt']} "
                      f"err {r['arm']['best']['err_mm']} | trunk {r['trunk']['reached']} tilt {r['trunk']['best']['tilt']} "
                      f"com +{r['trunk']['best']['com_shift_mm']} mm", flush=True)
        res["door"][f"{hgt:.2f}"] = rows
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "reach_map.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# =====================================================================================================================
# CLI
# =====================================================================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--objects", default="water_bottle_500ml")
    ap.add_argument("--family", default="power")
    ap.add_argument("--sides", default="R")
    ap.add_argument("--seeds", default="1-2")
    ap.add_argument("--run", default="sb_dev")
    ap.add_argument("--counter-h", type=float, default=COUNTER_H)
    ap.add_argument("--adapter", default="{}", help="JSON: {reach: {...}, home: {...}, off: bool}")
    ap.add_argument("--tune", default="{}", help="JSON: the family's TUNE overrides (bench run_trial tune=)")
    ap.add_argument("--keyframes", action="store_true")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args(argv)
    if a.scenario == "bench":
        from hoigenbench.grasp.bench import parse_seeds
        bench_runs(a.objects.split(","), a.family, a.sides.split(","), parse_seeds(a.seeds), a.run, a.counter_h,
                   json.loads(a.adapter), keyframes=a.keyframes, replay=a.replay, tune=json.loads(a.tune) or None)
        s = bench_summary(a.run)
        (OUT / "bench" / a.run).mkdir(parents=True, exist_ok=True)
        (OUT / "bench" / a.run / "summary.json").write_text(json.dumps(s, indent=1))
        for k, c in s.items():
            print(k, f"{c['success']}/{c['n']}", c["wilson95"], "held", c["held"], "grasped", c["grasped"], "fails",
                  c["fails"], "stance_lost", c["stance_lost"], "grip/load", c["grip_load_median"])
        return 0
    if a.scenario == "reach":
        reach_map(out=OUT)
        return 0
    if a.scenario == "balance":
        balance_study(out=OUT)
        return 0
    if a.scenario == "forces":
        force_study(out=OUT)
        return 0
    if a.scenario == "pulses":
        pulse_study(out=OUT)
        return 0
    if a.scenario == "low":
        bend_study(out=OUT)
        return 0
    if a.scenario == "summary":
        s = bench_summary(a.run)
        for k, c in s.items():
            print(k, f"{c['success']}/{c['n']}", c["wilson95"], "held", c["held"], "grasped", c["grasped"], "fails",
                  c["fails"], "stance_lost", c["stance_lost"], "grip/load", c["grip_load_median"])
        return 0
    raise SystemExit(f"unknown scenario {a.scenario}")


if __name__ == "__main__":
    raise SystemExit(main())
