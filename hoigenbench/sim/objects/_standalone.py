"""A minimal standalone scene for testing the object builders without the scene composer: a floor, a table
box (top at z = 0.74), the builders' ObjectParts fragments, optional mocap "grippers" welded to objects, and a step
loop that calls the hooks the way hoigenbench.sim.env does (before_step, mj_step, after_step).

The physics options mirror sim-core's scene (implicitfast, elliptic cones, impratio 10, dt 2 ms) with the CG solver,
which a scene with hundreds of particles needs (see particles.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import BuildContext, ObjectParts, build
from . import bottle as _bottle, cup as _cup  # noqa: F401  (register the builders)
from ._geom import inside_profile, quat_conj, quat_mul, quat_to_mat

TABLE_Z = 0.74
OPTION = 'timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300"'  # as drink_water


@dataclass
class Gripper:
    """A mocap body welded (toggleable) to `target`, holding it at its current relative pose."""
    name: str
    target: str
    active: bool = True
    solref: str = "0.01 1"
    solimp: str = "0.99 0.999 0.001"


@dataclass
class Standalone:
    parts: list[ObjectParts]
    grippers: list[Gripper] = field(default_factory=list)
    option: str = OPTION

    def __post_init__(self):
        import mujoco
        self.mj = mujoco
        self.xml = self.compose()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        for p in self.parts:
            for jn, vals in p.init_qpos.items():
                a = m.jnt_qposadr[m.joint(jn).id]
                d.qpos[a:a + len(vals)] = vals
        mujoco.mj_forward(m, d)
        self.hooks = [h for p in self.parts for h in p.hooks]
        for h in self.hooks:
            h.bind(m, d)
        for h in self.hooks:
            h.reset(m, d)
        self.constants = {}
        for p in self.parts:
            for k, v in p.constants.items():
                if k == "_top":
                    self.constants.update(v)
                else:
                    self.constants.setdefault("objects", {})[k] = v
        self.grip_ids = {}
        for g in self.grippers:
            self.grip_ids[g.name] = (m.body(g.name).mocapid[0], m.equality(f"{g.name}_weld").id)
            self.attach(g.name, g.active)

    def compose(self) -> str:
        grip_bodies = "".join(f'<body name="{g.name}" mocap="true" pos="0 0 -1"><geom type="sphere" size="0.005" '
                              f'contype="0" conaffinity="0" rgba="1 0.5 0 0.5" group="3"/></body>'
                              for g in self.grippers)
        grip_eq = "".join(f'<weld name="{g.name}_weld" body1="{g.name}" body2="{g.target}" relpose="0 0 0 1 0 0 0" '
                          f'solref="{g.solref}" solimp="{g.solimp}" active="false"/>' for g in self.grippers)
        P = self.parts
        return f"""<mujoco model="objects_standalone">
  <compiler angle="radian" autolimits="true"/>
  <option {self.option}/>
  <size memory="600M"/>
  <visual><global offwidth="1280" offheight="960"/><map znear="0.01"/></visual>
  <asset>{"".join(p.assets for p in P)}</asset>
  <worldbody>
    <light pos="0.5 -0.8 2.5" dir="-0.2 0.4 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" condim="3" friction="1 0.005 0.0001" rgba="0.8 0.8 0.78 1"/>
    <body name="table" pos="0 0.4 {TABLE_Z - 0.015}">
      <geom name="table_top" type="box" size="0.6 0.4 0.015" condim="4" friction="1 0.01 0.001" rgba="0.6 0.45 0.3 1"/>
    </body>
    <camera name="cam_obj" pos="0 -0.35 1.05" xyaxes="1 0 0 0 0.6 0.8" fovy="45"/>
    {grip_bodies}
    {"".join(p.worldbody for p in P)}
  </worldbody>{"<deformable>" + "".join(getattr(p, "deformable", "") or "" for p in P) + "</deformable>" if any(getattr(p, "deformable", "") for p in P) else ""}
  <contact>{"".join(p.contact for p in P)}</contact>
  <equality>{"".join(p.equality for p in P)}{grip_eq}</equality>
</mujoco>"""

    # -- grippers
    def attach(self, name: str, on: bool = True) -> None:
        """Weld gripper `name` to its target at the target's current pose (mocap moved onto it)."""
        m, d = self.model, self.data
        mid, eq = self.grip_ids[name]
        tgt = m.eq_obj2id[eq]
        if on:
            d.mocap_pos[mid] = d.xpos[tgt]
            d.mocap_quat[mid] = d.xquat[tgt]
            m.eq_data[eq, 3:6] = 0.0
            m.eq_data[eq, 6:10] = [1, 0, 0, 0]
        d.eq_active[eq] = 1 if on else 0

    def set_gripper(self, name: str, pos, quat=None) -> None:
        mid, _ = self.grip_ids[name]
        self.data.mocap_pos[mid] = pos
        if quat is not None:
            self.data.mocap_quat[mid] = quat

    def gripper_pose(self, name: str):
        mid, _ = self.grip_ids[name]
        return self.data.mocap_pos[mid].copy(), self.data.mocap_quat[mid].copy()

    # -- stepping
    def step(self, n: int = 1, xfrc: dict | None = None) -> None:
        m, d, mj = self.model, self.data, self.mj
        for _ in range(n):
            if xfrc:
                for body, w in xfrc.items():
                    d.xfrc_applied[m.body(body).id] = w
            for h in self.hooks:
                h.before_step(m, d)
            mj.mj_step(m, d)
            for h in self.hooks:
                h.after_step(m, d)
        if xfrc:
            for body in xfrc:
                d.xfrc_applied[m.body(body).id] = 0.0

    # -- queries
    def body_pose(self, name: str):
        b = self.model.body(name).id
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def to_local(self, name: str, pts: np.ndarray) -> np.ndarray:
        p, q = self.body_pose(name)
        return (pts - p) @ quat_to_mat(q)

    def particle_pos(self, names: list[str]) -> np.ndarray:
        ids = [self.model.body(n).id for n in names]
        return self.data.xpos[ids].copy()

    def count_inside(self, container: str, pts: np.ndarray) -> int:
        prof = self.constants["objects"][container]["interior_profile"]
        return int(inside_profile(self.to_local(container, pts), prof).sum())

    def contact_force(self, body_a: str, body_b: str) -> float:
        """Summed normal force between bodies (or body-name prefixes) a and b this step."""
        m, d = self.model, self.data
        tot = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0:
                continue
            ba = m.body(m.geom_bodyid[c.geom[0]]).name
            bb = m.body(m.geom_bodyid[c.geom[1]]).name
            if (ba.startswith(body_a) and bb.startswith(body_b)) or (ba.startswith(body_b) and bb.startswith(body_a)):
                self.mj.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return tot


def build_parts(specs: list[tuple[str, str, dict, list[float], list[float] | None]]) -> list[ObjectParts]:
    """[(type, name, params, base position xyz, quat or None), ...] -> ObjectParts."""
    out = []
    for typ, name, params, pos, quat in specs:
        ctx = BuildContext(table_top_z=TABLE_Z, pos=np.asarray(pos, float),
                           quat=None if quat is None else np.asarray(quat, float), rng=np.random.default_rng(0))
        out.append(build(typ, name, params, ctx))
    return out


def rel_pose(sim: Standalone, a: str, b: str):
    """Pose of body b in body a's frame: (p, q)."""
    pa, qa = sim.body_pose(a)
    pb, qb = sim.body_pose(b)
    return quat_to_mat(qa).T @ (pb - pa), quat_mul(quat_conj(qa), qb)


# ---- scripted drivers (stand-ins for a hand) used by the tests ----------------------------------------------------

class CapTurner:
    """Turns the cap about the bottle axis with a speed-controlled torque (xfrc_applied), like a wrist rotating at
    `speed` rad/s with at most `tau_max` N m through the fingertips. The gain is scheduled on the effective inertia
    (cap + thread follower while engaged, the bare cap when free), so the loop stays stable at dt = 2 ms. Tracks the
    cap's unwrapped yaw relative to the bottle (pose-based, as the rubric computes phi)."""

    def __init__(self, sim: Standalone, bottle: str = "bottle", cap: str = "cap", speed: float = 3.0,
                 tau_max: float = 0.3):
        import math
        self.sim, self.bottle, self.cap, self.speed, self.tau_max = sim, bottle, cap, speed, tau_max
        self.hook = next(h for h in sim.hooks if getattr(h, "cap", None) == cap)
        self.math = math
        self.yaw = 0.0
        self._last = self._raw_yaw()

    def _raw_yaw(self) -> float:
        from ._geom import twist_angle_z
        return twist_angle_z(rel_pose(self.sim, self.bottle, self.cap)[1])

    def update(self) -> float:
        from ._geom import wrap_pi
        y = self._raw_yaw()
        self.yaw += wrap_pi(y - self._last)
        self._last = y
        return self.yaw

    def omega(self) -> float:
        m, d, mj = self.sim.model, self.sim.data, self.sim.mj
        w, wb = np.zeros(6), np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, m.body(self.cap).id, w, 0)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, m.body(self.bottle).id, wb, 0)
        axis = d.xmat[m.body(self.bottle).id].reshape(3, 3)[:, 2]
        return float((w[:3] - wb[:3]) @ axis)

    def step(self, sign: int, on_step=None) -> float:
        m, d = self.sim.model, self.sim.data
        axis = d.xmat[m.body(self.bottle).id].reshape(3, 3)[:, 2]
        engaged = bool(self.hook.engaged)
        I_eff = 1.0e-5 + (3.3e-4 if engaged else 0.0)
        k = 0.15 * I_eff / m.opt.timestep
        ff = self.hook.tau_run if engaged else 0.0
        tau = float(np.clip(k * (sign * self.speed - self.omega()) + sign * ff, -self.tau_max, self.tau_max))
        # the fingers act on whichever body carries the cap's colliders: `<cap>_engaged` (on the thread follower)
        # while engaged, the free cap otherwise
        body = f"{self.cap}_engaged" if engaged else self.cap
        self.sim.step(1, xfrc={body: np.r_[0.0, 0.0, 0.0, tau * axis]})
        self.update()
        if on_step is not None:
            on_step()
        return tau

    def stroke(self, sign: int, deg: float, timeout: float = 2.0, stop_on_release: bool = True, on_step=None):
        """Turn by `deg` (sign +1 = CCW, loosening). Returns (turned_deg, seconds)."""
        d = self.sim.data
        y0, t0, was = self.yaw, d.time, bool(self.hook.engaged)
        while abs(self.yaw - y0) < self.math.radians(deg) and d.time - t0 < timeout:
            if stop_on_release and was and not self.hook.engaged:
                break
            self.step(sign, on_step)
        return self.math.degrees(self.yaw - y0), d.time - t0

    def release(self, seconds: float, on_step=None) -> tuple[float, float]:
        """No contact for `seconds`: returns (most negative, most positive) yaw change in degrees."""
        y0 = self.yaw
        lo = hi = 0.0
        for _ in range(int(round(seconds / self.sim.model.opt.timestep))):
            self.sim.step(1)
            self.update()
            if on_step is not None:
                on_step()
            dy = self.math.degrees(self.yaw - y0)
            lo, hi = min(lo, dy), max(hi, dy)
        return lo, hi


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def scripted_pour(sim: Standalone, gripper: str, target_fill: float = 0.75, lead_particles: int = 40,
                  mouth_above_rim: float = 0.04, tilt_max: float = 130.0, rate: float = 15.0, back_s: float = 1.0,
                  bottle: str = "bottle", cup: str = "cup", sample_every: int = 15) -> dict:
    """A careful pour by a mocap-held bottle: lift, bring the mouth over the cup while tilting to 70 deg, keep tilting
    at `rate` deg/s (up to tilt_max) until the particles in the cup plus those in flight reach the target fill volume
    minus `lead_particles`, tilt back to 40 deg in `back_s`, go upright and set the bottle down where it was.
    Returns a summary and the fill-vs-time history (t, phase, tilt_deg, n_bottle, n_cup, n_outside, fill)."""
    import math
    from ._geom import fill_height, profile_volume

    m, d = sim.model, sim.data
    C = sim.constants
    botc, cupc = C["objects"][bottle], C["objects"][cup]
    pc = C["particles"]
    v_p, N = pc["v_p"], pc["N"]
    names = next(p.particles for p in sim.parts if p.particles)
    prof, H = cupc["interior_profile"], cupc["inner_height"]
    n_target = profile_volume(prof, prof[0][0] + target_fill * H) / v_p
    p0, _ = sim.body_pose(bottle)
    pcup, _ = sim.body_pose(cup)
    away = pcup - p0
    away[2] = 0.0
    ux = away / np.linalg.norm(away)                       # horizontal direction bottle -> cup
    axis = np.cross([0.0, 0.0, 1.0], ux)                   # tilt axis: tips the mouth toward the cup
    mouth_b = np.array([0.0, 0.0, botc["mouth_z"]])
    T = pcup + np.array([0.0, 0.0, cupc["rim_z"] + mouth_above_rim]) - 0.010 * ux
    T_up = p0 + 0.05 * ux + np.array([0.0, 0.0, 0.10 + botc["mouth_z"]])

    def pose(theta_deg: float, s_move: float = 1.0):
        th = math.radians(theta_deg)
        q = np.r_[math.cos(th / 2), math.sin(th / 2) * axis]
        Tm = T_up + (T - T_up) * smoothstep(theta_deg / 80.0)
        base = Tm - quat_to_mat(q) @ mouth_b
        return (1 - s_move) * p0 + s_move * base, q

    hist: list[tuple] = []

    def counts():
        P = sim.particle_pos(names)
        nb = sim.count_inside(bottle, P)
        nc = sim.count_inside(cup, P)
        return nb, nc, N - nb - nc

    def rec(phase, theta):
        nb, nc, no = counts()
        f = fill_height(nc * v_p, prof) / H
        hist.append((round(float(d.time), 3), phase, round(float(theta), 1), nb, nc, no, round(float(f), 4)))
        return nb, nc, no, f

    def go(theta, s=1.0):
        p, q = pose(theta, s)
        sim.set_gripper(gripper, p, q)
        sim.step(1)

    dt = m.opt.timestep
    for k in range(int(0.8 / dt)):                         # lift and approach, upright
        go(0.0, smoothstep(k / (0.7 / dt)))
        if k % sample_every == 0:
            rec("lift", 0.0)
    for k in range(int(1.2 / dt)):                         # tilt to 70 deg, mouth over the cup
        theta = 70.0 * smoothstep(k / (1.1 / dt))
        go(theta)
        if k % sample_every == 0:
            rec("approach", theta)
    theta, t_start, t_stop = 70.0, None, None
    while d.time < 60.0:
        theta = min(tilt_max, theta + rate * dt)
        go(theta)
        if int(round(d.time / dt)) % sample_every == 0:
            nb, nc, no, f = rec("pour", theta)
            if t_start is None and nc + no >= 0.005 * N:
                t_start = float(d.time)
            if nc + no >= n_target - lead_particles or (theta >= tilt_max and nb < 5):
                t_stop = float(d.time)
                break
    th0 = theta
    for k in range(int(back_s / dt)):                       # tilt back to 40 deg: the flow stops
        theta = th0 + (40.0 - th0) * smoothstep(k / (0.85 * back_s / dt))
        go(theta)
        if k % sample_every == 0:
            rec("back", theta)
    t_back = float(d.time)
    for k in range(int(0.8 / dt)):                          # upright
        theta = 40.0 * (1 - smoothstep(k / (0.7 / dt)))
        go(theta)
        if k % sample_every == 0:
            rec("upright", theta)
    for k in range(int(0.8 / dt)):                          # set down where it was
        go(0.0, 1 - smoothstep(k / (0.7 / dt)))
        if k % sample_every == 0:
            rec("down", 0.0)
    for k in range(int(1.0 / dt)):                          # settle 1 s
        sim.step(1)
        if k % sample_every == 0:
            rec("settle", 0.0)
    nb, nc, no, f = rec("final", 0.0)
    return {"n_target": float(n_target), "t_pour_start": t_start, "t_pour_stop": t_stop, "t_back": t_back,
            "theta_stop": float(th0), "n_bottle": nb, "n_cup": nc, "n_spilled": no, "spill_frac": no / N,
            "fill": float(f), "history": hist}
