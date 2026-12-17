"""Development scaffolds for the assisted reference controller (hoigenbench.sim.assist). Validation tools, never shown
to a model under test.

Scaffolds stand in for the parts of the task another developer owns, so phases can be built in parallel:
- HoldBottle(p, q): an invisible holder lifts the bottle from its rest pose to (p, q) (world, bottle base frame) and
  holds it there, like the left hand presenting the bottle for unscrewing (uses the assist's bottle holder; a hand
  that grasps the bottle takes it over).
- CapOff(spot): the cap starts off the bottle, upright on the table at spot = (x, y) (the bottle open), for pouring /
  re-screwing.

    from hoigenbench.agents.reference.assisted.devtools import run, HoldBottle, CapOff
    res = run("path/to/policy.py", "results/assist_dev/me/try1", seconds=20, no_water=True,
              scaffolds=[HoldBottle([-0.06, 0.15, 0.82], quat)], save_at=[8.0])
    print(res["events"], res["total"])

`run` returns {"total", "events" (id -> t), "items" (id -> points), "log", "score"}; it writes the run dir like
simulate.py (log, score.json, videos if video=True). A snapshot (save_at) of a run with scaffolds restores only into
a run with the same scaffolds (pass the same list with start=...).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hoigenbench.sim.objects._geom import quat_to_mat
from hoigenbench.sim.objects.base import Hook


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    c = float(q0 @ q1)
    if c < 0:
        q1, c = -q1, -c
    if c > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = math.acos(c)
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


class HoldBottle(Hook):
    """Lift the bottle to (p, q) between t0 and t0 + T and hold it there (a stand-in for the left hand)."""

    def __init__(self, p, q=(1, 0, 0, 0), t0: float = 0.3, T: float = 1.5, release_at: float | None = None):
        self.p, self.q = np.asarray(p, float), np.asarray(q, float) / np.linalg.norm(q)
        self.t0, self.T, self.release_at = t0, T, release_at

    def bind(self, m, d):
        self.mid = m.body("assist_bottle").mocapid[0]
        self.eq = m.equality("assist_bottle_weld").id
        self.b = m.body("bottle").id

    def reset(self, m, d):
        self.state = {"started": False, "done": False, "p0": None, "q0": None}

    def before_step(self, m, d):
        st = self.state
        if st["done"]:
            return
        if not st["started"] and d.time >= self.t0:
            d.mocap_pos[self.mid], d.mocap_quat[self.mid] = d.xpos[self.b], d.xquat[self.b]
            m.eq_data[self.eq, 3:6] = 0.0
            m.eq_data[self.eq, 6:10] = [1, 0, 0, 0]
            d.eq_active[self.eq] = 1
            st.update(started=True, p0=d.xpos[self.b].tolist(), q0=d.xquat[self.b].tolist())
        if st["started"]:
            if self.release_at is not None and d.time >= self.release_at:
                d.eq_active[self.eq] = 0
                st["done"] = True
                return
            s = smoothstep((d.time - self.t0) / self.T)
            d.mocap_pos[self.mid] = np.asarray(st["p0"]) + (self.p - np.asarray(st["p0"])) * s
            d.mocap_quat[self.mid] = _slerp(st["q0"], self.q, s)

    def get_state(self, m, d):
        return dict(self.state)

    def set_state(self, m, d, state):
        self.state = dict(state)


class CapOff(Hook):
    """At reset: the thread disengaged and the cap upright on the table at `spot` (x, y)."""

    def __init__(self, spot=(-0.01, 0.40)):
        self.spot = spot

    def bind(self, m, d):
        self.m = m

    def reset(self, m, d):
        import mujoco
        from hoigenbench.sim.objects.bottle import ThreadHook
        th = next(h for h in self.hooks if isinstance(h, ThreadHook))
        th._set_engaged(m, d, False)
        d.qpos[th.qh], d.qpos[th.qs] = th.phi_eng, th.k * th.phi_eng
        j = m.joint("cap_free").id
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        z = self.z_top + 0.0005 + self.cap_bottom
        d.qpos[a:a + 7] = [self.spot[0], self.spot[1], z, 1, 0, 0, 0]
        d.qvel[v:v + 6] = 0.0
        mujoco.mj_forward(m, d)


def _cap_bottom(m, d) -> float:
    """Distance from the cap's frame origin down to its lowest collider (cap upright)."""
    import mujoco
    b = m.body("cap").id
    lo = 0.0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and (m.geom(g).name or "").startswith("cap_core_"):
            lo = min(lo, float(m.geom_pos[g][2] - m.geom_size[g][2]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                     else lo)
    return -lo


def make_env(overrides: dict | None = None, assist: bool | dict = True, no_water: bool = False, scaffolds=(),
             workdir=None):
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = dict(overrides or {})
    if assist:
        ov["assist"] = assist
    if no_water:
        ov = no_water_overrides(task, ov)
    env = Env(task, overrides=ov, workdir=workdir)
    for s in scaffolds:
        s.hooks = env.hooks
        if isinstance(s, CapOff):
            s.z_top = env.scene.constants["table"]["z_top"]
            s.cap_bottom = _cap_bottom(env.model, env.data)
        s.bind(env.model, env.data)
        env.hooks.append(s)
    return task, env


def run(policy, out, seconds: float = 20.0, *, no_water: bool = False, assist: bool | dict = True, scaffolds=(),
        overrides=None, video: bool = False, video_cams=None, keyframes=None, keyframe_cams=None,
        save_at=None, start=None, score: bool = True) -> dict:
    """Run `policy` (path, class, factory or 'null') in assist mode with the scaffolds; score with the real rubric."""
    from hoigenbench.rubric.engine import evaluate_run
    from hoigenbench.sim.runner import load_policy, run_policy
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    task, env = make_env(overrides, assist, no_water, scaffolds, workdir=out)
    pol = load_policy(policy) if isinstance(policy, (str, Path)) else policy
    log = run_policy(task, pol, out, env=env, max_seconds=seconds, video=video, video_cams=video_cams,
                     keyframes=keyframes, keyframe_cams=keyframe_cams, save_at=save_at, start=start)
    res = {"log": log, "error": log.meta.get("error")}
    if score:
        sc = evaluate_run(out, "drink_water")
        res.update(score=sc, total=sc["total"], events={e["id"]: e["t"] for e in sc["events"]},
                   items={r["id"]: round(r["points"], 2) for r in sc["items"] if r["points"]})
    return res
