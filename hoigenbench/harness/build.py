"""The test scene for one seed: the task's scene with the spec's objects, overrides and per-seed placements.

Placements (spec `scene.placement`, one entry per object, drawn in the order written):
    via on_table (default): the object's `on_table` (or `base`) plus dx, dy ~ U(-dxy, dxy) (and yaw ~ U(-pi, pi) when
                 `yaw: true`, as the scene's yaw_deg); part of the scene build, so it is the object's initial state.
    via free_joint: after reset, the object's free joint (`<obj>_free`, e.g. a bottle's cap) is written to (base +
                 offset, table top + z), yaw about z, zero velocity, then the body is stepped `settle_frames` ticks at
                 the initial targets. This is a RIG initial condition (an object put where the task does not start it,
                 e.g. a cap already off the bottle); every result records it under `rig`.
The random draws are numpy default_rng(rng_base + seed) (rng_base 1000), in this order per object: dx, dy, then yaw.
This matches the earlier ADL harnesses (b1_harness.seed_xy, adl_b2b_harness.seed_offsets), so a seed means the same
object position in all of them.

Nothing here changes an object's physical parameters except what the spec's `scene.objects` says (and that is the
spec author's declared scene, reported with the results); assist is always off.
"""
from __future__ import annotations

import copy
import math
import warnings
from pathlib import Path

import numpy as np


def placements_for(spec, task, seed: int) -> dict:
    sc = spec.scene or {}
    rng = np.random.default_rng(int(sc.get("rng_base", 1000)) + int(seed))
    objs = {o["name"]: o for o in task.spec["scene"]["objects"]}
    out = {}
    for name, p in (sc.get("placement") or {}).items():
        p = dict(p or {})
        via = p.get("via", "on_table")
        if via not in ("on_table", "free_joint"):
            raise ValueError(f"placement {name}: via on_table | free_joint")
        base = p.get("base")
        if base is None:
            if name not in objs or "on_table" not in objs[name]:
                raise ValueError(f"placement {name}: no `base` and the task has no on_table for it")
            base = objs[name]["on_table"]
        d = float(p.get("dxy", 0.0))
        dxy = rng.uniform(-d, d, 2) if d > 0 else np.zeros(2)
        yaw = float(rng.uniform(-math.pi, math.pi)) if p.get("yaw") else None
        out[name] = {"via": via, "xy": [float(base[0] + dxy[0]), float(base[1] + dxy[1])], "dxy": dxy.tolist(),
                     "yaw": yaw, "z": float(p.get("z", 0.0005 if via == "free_joint" else 0.0))}
    return out


def scene_overrides(spec, task, seed: int) -> tuple[dict, dict]:
    """(overrides for build_scene / Env, placements) for one seed."""
    from hoigenbench.sim.env import no_water_overrides
    sc = spec.scene or {}
    keep = sc.get("keep")
    objs = [copy.deepcopy(o) for o in task.spec["scene"]["objects"] if keep is None or o["name"] in keep]
    if keep is not None:
        missing = set(keep) - {o["name"] for o in objs}
        if missing:
            raise ValueError(f"scene.keep: no such objects {sorted(missing)}")
    per = sc.get("objects") or {}
    for o in objs:
        ov = per.get(o["name"]) or {}
        for k, v in ov.items():
            if k == "params":
                o["params"] = {**(o.get("params") or {}), **v}
            else:
                o[k] = copy.deepcopy(v)
    pl = placements_for(spec, task, seed)
    for o in objs:
        p = pl.get(o["name"])
        if p is not None and p["via"] == "on_table":
            o["on_table"] = list(p["xy"])
            if p["yaw"] is not None:
                o["yaw_deg"] = math.degrees(p["yaw"])
    ep = {"duration_s": 30.0, "settle_s": 0.5, **(spec.episode or {})}
    if ep.get("seed") == "seed":               # the scene builders' rng (e.g. particle jitter) follows the run's seed
        ep["seed"] = int(seed)
    ov = {"scene": {"objects": objs}, "assist": False, "episode": ep}
    if spec.body:
        ov["body"] = {**(task.spec.get("body") or {}), **spec.body}
    if not spec.water:
        ov = no_water_overrides(task, ov)
    ov["assist"] = False                       # never on in a skill test (no-glue rule)
    return ov, pl


def make_env(spec, seed: int, workdir: Path):
    """(task, env, overrides, placements). Free-joint placements are applied by a wrapped env.reset(), so the official
    runner (hoigenbench.sim.runner.run_policy) starts from them."""
    from hoigenbench.sim.env import Env
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task(spec.task)
    ov, pl = scene_overrides(spec, task, seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="body.limits")
        scene = build_scene(task, ov)
    env = Env(task, scene=scene, workdir=Path(workdir))
    rigs = {k: v for k, v in pl.items() if v["via"] == "free_joint"}
    if rigs:
        _install_rig(env, rigs, int((spec.scene or {}).get("settle_frames", 24)))
    return task, env, ov, pl


def _install_rig(env, rigs: dict, settle_frames: int) -> None:
    import mujoco
    from hoigenbench.sim.objects._geom import quat_z
    orig = env.reset

    def reset(*a, **kw):
        obs = orig(*a, **kw)
        m, d = env.model, env.data
        z_t = float(env.info["constants"]["table"]["z_top"])
        for name, p in rigs.items():
            j = m.joint(f"{name}_free")
            qa, va = m.jnt_qposadr[j.id], m.jnt_dofadr[j.id]
            d.qpos[qa:qa + 3] = [p["xy"][0], p["xy"][1], z_t + p["z"]]
            d.qpos[qa + 3:qa + 7] = quat_z(p["yaw"] or 0.0)
            d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(m, d)
        a0 = {"targets": np.asarray(env.info["init_targets"]).copy()}
        for _ in range(settle_frames):
            obs = env.step(a0)
        return obs
    env.reset = reset
