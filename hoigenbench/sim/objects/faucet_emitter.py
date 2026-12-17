"""`faucet_emitter`: a single-lever faucet whose running water is a stream of particles.

MECHANISM (2026-11-14): a faucet particle emitter, a declared plumbing
mechanism: valve-driven, sourced flow rate, the policy never moves particles. It stands for the household water supply behind the wall, which a simulated scene
does not contain: the water a faucet delivers comes from the plumbing, not from anything in the room.

    - name: faucet
      type: faucet_emitter
      on_table: [0.0, 0.44]          # the mount (a backsplash slab) on the counter / sink deck, front face toward -y
      params: {N: 400}               # particles available (the most water the task can ever need, plus margin)

What it is
----------
* VALVE: the fixtures' single-lever faucet (fixtures.build_lever, variant "faucet", with the `faucet_v2: true` fix): a lever
  lifted 0-25 deg about a horizontal axis, held where it is left by 0.30 N m of cartridge friction (Sedal EN-35 /
  Genebre D35 cartridges, fixtures.py). The logged handle is `<name>` (a fixture: constants kind "fixture",
  extra/<name>_q = the lift angle in rad), exactly as a stand-alone `lever`, so the handle-family planner and the
  fixture rubric helpers (K.opened / K.joint_q) work unchanged.
* SPOUT (static, `<name>_spout`): a column right of the lever, a horizontal arm toward the user and a nozzle whose
  BORE (a ring of thin walls, `outlet_radius`) is where the water appears. Geometry estimates below.
* RESERVOIR (static, `<name>_reservoir`, out of reach): a sealed box on the floor `reservoir_offset` behind the mount
  holding the N particles PARKED one per grid cell (one resting contact each, never piled). Its walls meet only the
  water (contype 0 / conaffinity 2): no body part or object can touch them. Its contacts are not logged (not an
  entity).
* WATER (`<fill_name>`, default "water"): N particles of particles.py's water model (frictionless condim-1 spheres,
  each weighing the water it stands for: m = 1000 kg/m3 x v_p), radius `particle_radius` (default 6 mm: one particle
  ~1.4 mL, so a 1 L fill is ~700 particles instead of ~3600 at drink_water's 3.5 mm; X 20:05: no physics objection,
  coarser spill / level resolution).

The hook (FaucetEmitterHook, an object mechanism of this module, audit rule "object mechanism hook")
-------------------------------------------------------------------------------------------------------
Every physics step, before mj_step, from the lever's OWN joint angle q only:
    Q(q) = Q_full * clip((q - q_dead) / (q_full - q_dead), 0, 1)          (m^3/s)
The requested volume Q dt is added to an accumulator; each time it holds v_p, the next PARKED particle is moved to
the top of the nozzle bore (qpos: a point jittered inside the bore on a fixed sequence, so no random state; qvel:
v0 along the nozzle axis, no spin). A release waits while an already released particle is within 2 r + 0.5 mm of
the release point (the bore is busy); the accumulator is capped at `backlog_max` particles so a blocked bore does
not burst later. When all N particles are out the reservoir is dry: the hook keeps integrating the requested volume
(extra/<name>_supplied_ml) but releases nothing (extra/<name>_dry = 1).
It never reads or writes anything else: no body state, no other object, no forces on anything. A released particle
then moves only by gravity and contacts (it can hit the hand, a kettle, the basin), like drink_water's water.
Hook state (accumulator, next particle, flow, counters) is in get_state / set_state, so a snapshot resumes bit for bit
(X 20:05; bottle.py's thread-hook pattern). The release reads only qpos (MuJoCo's integration state).

Logged (extra/): <name>_q (the lever, from the fixture hook), <name>_flow_mlps (Q in mL/s), <name>_supplied_ml (the
integral of Q), <name>_released (particles released so far), <name>_dry (1 once the reservoir is empty),
<name>_waits (release attempts that waited for a busy bore). The rubric must re-check: water is where the particles
are (log["particles"]), and "the faucet was turned on" is the lever angle with a hand on the lever.

Numbers ([V] number seen at the source, [V-cit] in a secondary source, [U] unverified, [E] estimate, [C] chosen)
------------------------------------------------------------------------------------------------------------
* flow_full_mlps 114 mL/s = 1.8 gpm at full open: the California Title 20 (2016) maximum for kitchen faucets (1.8 gpm
  at 60 psi) [U], below the US federal 2.2 gpm at 60 psi (10 CFR 430.32(o), EPAct 1992) [U]; WaterSense lavatory
  faucets <= 1.5 gpm (95 mL/s) at 60 psi [U] (use flow_full_mlps: 95 for a bathroom basin). Real delivered flow at
  household pressure is usually below the rated maximum [U]; a task may lower it, citing its reason.
* the curve: linear in the lever's lift between a dead band and the full lift [C: model]. Ceramic-disc cartridges open
  their ports progressively as the lever lifts (Sedal / Genebre datasheets give the 23-25 deg opening angle, not the
  curve). q_dead 2 deg [C: the discs' seal overlap, a first-order guess]; q_full = the lever's range (25 deg).
* v0 = max(Q / bore area, spawn_speed_min); spawn_speed_min 1.0 m/s [C: numerical, keeps consecutive 12 mm
  particles from overlapping at the bore at full flow (76 particles/s); a stream falling 0.15 m arrives at ~2.0 m/s
  with it vs ~1.7 m/s from rest, so the arrival is gravity-dominated either way].
* outlet_radius 11 mm (bore 22 mm) [E: aerator outlets ~18-24 mm across, M22 / M24 aerator threads]; spout column
  radius 16 mm, column top 0.27 m above the deck, reach 0.20 m [E: kitchen faucets' spout reach 8-10 in and
  clearance under the outlet 6-10 in, retail listings, U]; lever axis 0.13 m above the deck [E].
* v_p 1.4e-6 m^3 at r = 6 mm [calibrated: particles.calibrate_v_p_in in a 70 mm-radius cylinder, 1.34e-6 (250
  particles) / 1.49e-6 (500); bulk 1.32e-6 (calibrate_v_p, R 90 mm)].
  At r = 3.5 mm the cup-calibrated 2.8e-7 (bottle.V_P_CALIBRATED). A task with its own container should re-calibrate.
* backlog_max 3 particles [C].
* temp_c 15 C (a cold supply; recorded, not used by the physics) [E].

Scene physics: particle tasks need `physics: {iterations: 300}` (AUTHORING 13; X 20:05: re-measure the solver's
iteration count at your particle number). The CG solver (the default in hoigenbench scenes) is required.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import particles as P
from ._geom import f, fv, ring_of_boxes
from .base import BuildContext, Hook, ObjectParts, register
from .fixtures import METAL_RGBA, MOUNT_CONTACT, build_lever, quat_to_mat

V_P_BY_RADIUS = {0.0035: 2.8e-7, 0.006: 1.4e-6}       # m^3 per particle (see the docstring: calibrated)

EMITTER = {
    "lever": {},                   # extra params for fixtures.build_lever (variant faucet + faucet_v2 are forced)
    "axis_z": 0.13,                # m, lever hinge above the mount origin (the deck) [E]
    # spout, in the mount frame (origin on the deck under the middle of the mount's front face, y away from the user)
    "spout_x": 0.08, "spout_y": -0.05,              # column axis [E]
    "column_radius": 0.016, "column_top": 0.27,     # [E]
    "arm_radius": 0.012, "spout_reach": 0.20,       # arm toward the user (-y) [E]
    "outlet_radius": 0.011, "nozzle_length": 0.03, "nozzle_wall": 0.003,   # bore [E]
    # flow
    "flow_full_mlps": 114.0,       # mL/s at full open (1.8 gpm, kitchen) [U]
    "q_dead_deg": 2.0,             # [C]
    "q_full_deg": None,            # None: the lever's range (25 deg)
    "spawn_speed_min": 1.0,        # m/s [C]
    "backlog_max": 3,              # particles [C]
    "temp_c": 15.0,                # [E]
    # water
    "fill_name": "water", "N": 300, "particle_radius": 0.006, "v_p": None,
    # reservoir (world offset from the mount origin, in the mount frame; z is absolute: the floor)
    "reservoir_offset": [0.0, 1.5], "reservoir_z": 0.0, "reservoir_gap": 0.004,
    "rgba_spout": [0.78, 0.79, 0.80, 1.0], "rgba_reservoir": [0.55, 0.55, 0.58, 1.0],
}
RES_CONTACT = 'contype="0" conaffinity="2" condim="1" group="0"'     # meets only the water (particles contype 2)


def flow_m3s(q: float, q_dead: float, q_full: float, Q_full: float) -> float:
    """The faucet's flow (m^3/s) at lever lift q (rad): linear between the dead band and the full lift."""
    if q <= q_dead:
        return 0.0
    return Q_full * min(1.0, (q - q_dead) / max(q_full - q_dead, 1e-9))


class FaucetEmitterHook(Hook):
    """Releases parked water particles at the nozzle at the rate the lever's own angle sets (declared plumbing
    mechanism). Reads the lever joint and the particles' qpos; writes only the released particle's qpos / qvel."""

    def __init__(self, name: str, valve_joint: str, pnames: list[str], e: dict):
        self.name, self.valve_joint, self.pnames = name, valve_joint, list(pnames)
        self.N = len(self.pnames)
        self.r, self.v_p = float(e["particle_radius"]), float(e["v_p"])
        self.q_dead, self.q_full, self.Q_full = float(e["q_dead"]), float(e["q_full"]), float(e["Q_full"])
        self.top = np.asarray(e["release_top"], float)       # world: centre of the bore's top
        self.axis = np.asarray(e["axis"], float)             # world: unit, along the stream (down)
        self.e1 = np.asarray(e["e1"], float)
        self.e2 = np.asarray(e["e2"], float)
        self.rho = max(0.0, float(e["outlet_radius"]) - self.r - 0.0005)
        self.area = math.pi * float(e["outlet_radius"]) ** 2
        self.v_min, self.backlog = float(e["spawn_speed_min"]), int(e["backlog_max"])
        self.clear2 = (2 * self.r + 0.0005) ** 2
        self._zero()

    def _zero(self):
        self.acc, self.next, self.flow, self.V_req, self.n_wait = 0.0, 0, 0.0, 0.0, 0

    def bind(self, model, data) -> None:
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qv = int(model.jnt_qposadr[jid(self.valve_joint)])
        ids = [jid(n) for n in self.pnames]
        if min(ids, default=0) < 0:
            raise ValueError(f"faucet_emitter {self.name}: particle joints missing")
        self.qa = np.array([int(model.jnt_qposadr[i]) for i in ids], np.int64)
        self.da = np.array([int(model.jnt_dofadr[i]) for i in ids], np.int64)
        self.qxyz = self.qa[:, None] + np.arange(3)[None, :]

    def reset(self, model, data) -> None:
        self._zero()

    def _release_point(self, data) -> np.ndarray | None:
        out = self.qxyz[: self.next]
        pts = data.qpos[out] if self.next else np.zeros((0, 3))
        base = self.top + self.axis * (self.r + 0.001)
        for j in range(6):                                   # fixed jitter sequence (golden-angle spiral), no RNG
            k = self.next * 6 + j
            a = 2.3999632297 * k
            s = self.rho * math.sqrt(((k * 0.6180339887) % 1.0))
            c = base + s * (math.cos(a) * self.e1 + math.sin(a) * self.e2)
            if not len(pts) or float(np.min(np.sum((pts - c) ** 2, axis=1))) >= self.clear2:
                return c
        return None

    def before_step(self, model, data) -> None:
        q = float(data.qpos[self.qv])
        Q = flow_m3s(q, self.q_dead, self.q_full, self.Q_full)
        self.flow = Q
        dV = Q * float(model.opt.timestep)
        self.V_req += dV
        if self.next >= self.N:
            return
        self.acc = min(self.acc + dV, self.backlog * self.v_p)
        v0 = max(Q / self.area, self.v_min)
        while self.acc >= self.v_p and self.next < self.N:
            c = self._release_point(data)
            if c is None:
                self.n_wait += 1
                break
            qa, da = int(self.qa[self.next]), int(self.da[self.next])
            data.qpos[qa:qa + 3] = c
            data.qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
            data.qvel[da:da + 3] = v0 * self.axis
            data.qvel[da + 3:da + 6] = 0.0
            self.next += 1
            self.acc -= self.v_p

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_flow_mlps": self.flow * 1e6, f"{self.name}_supplied_ml": self.V_req * 1e6,
                f"{self.name}_released": float(self.next), f"{self.name}_dry": float(self.next >= self.N),
                f"{self.name}_waits": float(self.n_wait)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"acc": self.acc, "next": self.next, "flow": self.flow, "V_req": self.V_req, "n_wait": self.n_wait}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.acc, self.next = float(state["acc"]), int(state["next"])
        self.flow, self.V_req, self.n_wait = float(state["flow"]), float(state["V_req"]), int(state["n_wait"])


def _reservoir(name: str, origin: np.ndarray, N: int, r: float, gap: float, rgba) -> tuple[str, np.ndarray, dict]:
    """A sealed box on the floor with one grid cell per particle; returns (xml, particle world positions, info)."""
    n = max(1, math.ceil(math.sqrt(N)))
    s = 2 * r + gap
    W = n * s
    t, tf = 0.005, 0.02
    zf = tf                                    # floor plate top (body frame)
    h = 2 * r + 0.003                          # clear height inside (1.5 mm over a particle's top) [C]
    cx = cy = W / 2
    att = f'{RES_CONTACT} rgba="{fv(rgba)}"'
    g = [f'<geom name="{name}_res_floor" type="box" pos="{fv((cx, cy, tf / 2))}" size="{fv((W / 2 + t, W / 2 + t, tf / 2))}" {att}/>',
         f'<geom name="{name}_res_lid" type="box" pos="{fv((cx, cy, zf + h + t / 2))}" size="{fv((W / 2 + t, W / 2 + t, t / 2))}" {att}/>']
    zc = zf + h / 2
    for k, (px, py, hx, hy) in enumerate([(cx, -t / 2, W / 2 + t, t / 2), (cx, W + t / 2, W / 2 + t, t / 2),
                                          (-t / 2, cy, t / 2, W / 2), (W + t / 2, cy, t / 2, W / 2)]):
        g.append(f'<geom name="{name}_res_wall{k}" type="box" pos="{fv((px, py, zc))}" size="{fv((hx, hy, h / 2))}" {att}/>')
    ij = np.array([(i % n, i // n) for i in range(N)], float)
    local = np.c_[(ij + 0.5) * s, np.full(N, zf + r)]
    xml = f'<body name="{name}_reservoir" pos="{fv(origin)}">\n  ' + "\n  ".join(g) + "\n</body>"
    lo = origin + np.array([-t, -t, 0.0])
    hi = origin + np.array([W + t, W + t, zf + h + t])
    return xml, origin + local, {"box_world": [lo.round(6).tolist(), hi.round(6).tolist()], "cells": n * n,
                                 "cell": round(s, 6)}


@register("faucet_emitter")
def build_faucet_emitter(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    e = {**EMITTER, **(params or {})}
    lever_params = {**(e.get("lever") or {}), "variant": "faucet", "faucet_v2": True, "axis_z": float(e["axis_z"])}
    lev = build_lever(name, lever_params, ctx)
    const = lev.constants[name]
    p0 = np.asarray(const["mount"]["pos"], float)
    R0 = quat_to_mat(const["mount"]["quat"])
    q0 = np.asarray(const["mount"]["quat"], float)
    # ---- spout (static body in the mount frame)
    sx, sy = float(e["spout_x"]), float(e["spout_y"])
    rc, zt, ra, L = float(e["column_radius"]), float(e["column_top"]), float(e["arm_radius"]), float(e["spout_reach"])
    rb, Ln, wn = float(e["outlet_radius"]), float(e["nozzle_length"]), float(e["nozzle_wall"])
    rgba = fv(e["rgba_spout"])
    att = f'{MOUNT_CONTACT} rgba="{rgba}"'
    sg = [f'<geom name="{name}_spout_column" type="capsule" fromto="{fv((sx, sy, 0.0))} {fv((sx, sy, zt))}" size="{f(rc)}" {att}/>',
          f'<geom name="{name}_spout_arm" type="capsule" fromto="{fv((sx, sy, zt))} {fv((sx, sy - L, zt))}" size="{f(ra)}" {att}/>']
    z_top = zt - ra                                       # bore top = the arm's underside
    noz_local = np.array([sx, sy - L, z_top])
    ring = ring_of_boxes(f"{name}_spout_bore", (rb, -Ln), (rb, 0.0), wn, 12, att)
    cap = (f'<geom name="{name}_spout_cap" type="cylinder" pos="0 0 {f(wn / 2)}" size="{f(rb + wn)} {f(wn / 2)}" {att}/>')
    spout_xml = (f'<body name="{name}_spout" pos="{fv(p0)}" quat="{fv(q0)}">\n  ' + "\n  ".join(sg) +
                 f'\n  <body name="{name}_spout_nozzle" pos="{fv(noz_local)}">\n    ' + "\n    ".join(ring) +
                 f"\n    {cap}\n  </body>\n</body>")
    top_w = p0 + R0 @ noz_local
    axis_w = R0 @ np.array([0.0, 0.0, -1.0])
    e1_w, e2_w = R0 @ np.array([1.0, 0.0, 0.0]), R0 @ np.array([0.0, 1.0, 0.0])
    outlet_w = top_w + axis_w * Ln
    # ---- water
    r = float(e["particle_radius"])
    v_p = float(e["v_p"]) if e.get("v_p") else V_P_BY_RADIUS.get(round(r, 6))
    if v_p is None:
        raise ValueError(f"faucet_emitter {name}: no calibrated v_p for radius {r}; pass params.v_p")
    N = int(e["N"])
    off = np.asarray(e["reservoir_offset"], float)
    origin = p0 + R0 @ np.array([off[0], off[1], 0.0])
    origin[2] = float(e["reservoir_z"])
    res_xml, ppos, res_info = _reservoir(name, origin, N, r, float(e["reservoir_gap"]), e["rgba_reservoir"])
    fill = str(e["fill_name"])
    pp = dict(P.PARTICLE_DEFAULTS)
    pp["radius"] = r
    pnames = P.particle_names(fill, N)
    m_p = P.PARTICLE_DEFAULTS["density_water"] * v_p
    water_xml = P.particle_bodies_xml(pnames, ppos, m_p, pp)
    init = {nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(pnames, ppos)}
    # ---- hook + constants
    rng = const["joint"]["range"]
    q_full = math.radians(float(e["q_full_deg"])) if e.get("q_full_deg") else float(rng[1])
    em = {"particle_radius": r, "v_p": v_p, "q_dead": math.radians(float(e["q_dead_deg"])), "q_full": q_full,
          "Q_full": float(e["flow_full_mlps"]) * 1e-6, "release_top": top_w, "axis": axis_w, "e1": e1_w, "e2": e2_w,
          "outlet_radius": rb, "spawn_speed_min": float(e["spawn_speed_min"]), "backlog_max": int(e["backlog_max"])}
    hook = FaucetEmitterHook(name, const["joint"]["name"], pnames, em)
    const["parts"] = list(const["parts"]) + [f"{name}_spout", f"{name}_reservoir"]
    const["emitter"] = {
        "type": "faucet_emitter", "approved": "declared plumbing mechanism (2026-11-14)",
        "valve_joint": const["joint"]["name"], "flow_curve": "linear between q_dead and q_full",
        "flow_full_m3s": em["Q_full"], "q_dead": em["q_dead"], "q_full": q_full,
        "outlet": outlet_w.round(6).tolist(), "bore_top": top_w.round(6).tolist(), "axis": axis_w.round(6).tolist(),
        "outlet_radius": rb, "nozzle_length": Ln, "spawn_speed_min": em["spawn_speed_min"],
        "backlog_max": em["backlog_max"], "temp_c": float(e["temp_c"]),
        "spout": {"entity": f"{name}_spout",
                  "column": [(p0 + R0 @ np.array([sx, sy, 0.0])).round(6).tolist(), (p0 + R0 @ np.array([sx, sy, zt])).round(6).tolist(), rc],
                  "arm": [(p0 + R0 @ np.array([sx, sy, zt])).round(6).tolist(), (p0 + R0 @ np.array([sx, sy - L, zt])).round(6).tolist(), ra]},
        "reservoir": {"entity": None, "body": f"{name}_reservoir", **res_info},
        "extra_keys": [f"{name}_{k}" for k in ("q", "flow_mlps", "supplied_ml", "released", "dry", "waits")],
        "refs": ["ca_title20_2016 (1.8 gpm kitchen) [U]", "10 CFR 430.32(o) (2.2 gpm) [U]",
                 "WaterSense lavatory 1.5 gpm [U]", "sedal_en35 / genebre_d35 (fixtures.py) [V]",
                 "v_p from an offline calibration rig"],
    }
    const["particles"] = {"entity": fill, "N": N, "radius": r, "v_p": v_p, "source": "faucet_emitter"}
    const["_top"] = {"particles": {"entity": fill, "N": N, "radius": r, "v_p": v_p, "mass_each": round(m_p, 9),
                                   "start_container": f"{name}_reservoir", "in_scene": False,
                                   "source": f"faucet_emitter {name} (parked out of reach until released)",
                                   "total_volume": round(N * v_p, 12)}}
    ents = dict(lev.entities)
    ents[f"{name}_spout"] = [f"{name}_spout", f"{name}_spout_nozzle"]
    ents[fill] = pnames
    return ObjectParts(name=name, assets=lev.assets, worldbody=lev.worldbody + "\n" + spout_xml + "\n" + res_xml + "\n" + water_xml,
                       entities=ents, object_frames=dict(lev.object_frames), particles=pnames,
                       unlogged_self_contacts=pnames, constants={name: {k: v for k, v in const.items() if k != "_top"},
                                                                 "_top": const["_top"]},
                       hooks=list(lev.hooks) + [hook], init_qpos=init)
