"""`a23_mixing_faucet`: a two-handle (hot / cold) faucet whose water is a stream of particles from BOTH valves
(ADL-004 "Fill a wash basin with warm water").

MECHANISM (2026-11-15): a
variant of the faucet emitter (faucet_emitter.py, 2026-11-14). "Flow from each valve follows
the emitter's sourced law from that valve's joint angle (valves moved only by contact); the stream is the sum; 'warm'
is a computed label from the valve shares and sourced supply temperatures (plumbing state, like the bath level),
visible to the policy through the valve angles; particles exert nothing beyond their own contacts."

    - name: faucet
      type: a23_mixing_faucet
      on_table: [0.0, 0.36]          # the mount (a deck plate) on the sink deck behind the basin, front toward -y
      params: {N: 1600}

What it is
----------
* TWO VALVES (`<name>_hot` left, `<name>_cold` right, logged objects): lever handles on vertical spindles of a 4 in
  centerset deck plate, quarter-turn ceramic cartridges: 0 = closed (the lever points toward the person), 90 deg =
  full open, each opening OUTWARD (hot: free end to the left; cold: to the right; mirror-symmetric, so "turn both open
  together" is a symmetric two-handed motion). Held where left by cartridge friction; end stops. Moved only by contact.
* SPOUT (static): faucet_emitter's spout geometry (column, arm toward the person, nozzle bore) between the handles.
* RESERVOIR + WATER: faucet_emitter's sealed out-of-reach reservoir and particle water, reused unchanged (`_reservoir`,
  particles.py), the same release rule (FaucetEmitterHook's bore / jitter / backlog logic, subclassed).

The hook (MixingEmitterHook, an object mechanism of this module)
------------------------------------------------------------------
Every physics step, from the two valves' OWN joint angles only:
    Q_hot = flow_m3s(q_hot, q_dead, q_full, Q_valve),  Q_cold = flow_m3s(q_cold, ...),  Q = Q_hot + Q_cold
(faucet_emitter.flow_m3s, the linear law). The summed volume feeds the parent's release accumulator. The
mixed temperature of the current stream is the flow-weighted mean of the supply temperatures,
    T_mix = (Q_hot T_hot + Q_cold T_cold) / Q            (a computed label; nothing in the physics uses it)
and each released particle keeps the T_mix of its release (particles leave in index order, so the rubric can rebuild
every particle's label from extra/<name>_released and extra/<name>_mix_c). It never reads or writes anything else.

Logged (extra/): <name>_q_hot, <name>_q_cold (rad, + = open), <name>_flow_mlps, <name>_hot_ml, <name>_cold_ml
(volumes supplied by each valve), <name>_supplied_ml, <name>_mix_c (T_mix of the current flow; NaN when closed),
<name>_released, <name>_released_warm_c (the volume-weighted mean label of all released water), <name>_dry,
<name>_waits.

Numbers ([V] read, [V-cit] secondary, [U] unverified, [E] estimate, [C] chosen)
-------------------------------------------------------------------------------
* flow: both valves full open = 95 mL/s (1.5 gpm, WaterSense lavatory faucets at 60 psi [U], faucet_emitter's
  docstring); each valve 47.5 mL/s at full open [E: an even split, so both full = the 1.5 gpm aerator rating]. The
  law is faucet_emitter's (linear between the dead band and full lift) [C: model]; q_dead 5 deg, q_full 90 deg
  [C: quarter-turn cartridges open over most of their turn].
* supply temperatures: hot 49 C (120 F, the water-heater setting the US DOE / CPSC recommend [U]); cold 15 C
  (faucet_emitter's cold supply [E]).
* handles: 4 in = 102 mm centerset spacing [U]; lever 65 mm long, 7 mm radius, 45 mm above the deck on a 22 mm base
  [E]; cartridge friction 0.30 N m (the single-lever cartridges of fixtures.py, Sedal EN-35 / Genebre D35 [V], used
  as an estimate for quarter-turn discs [E]); quarter turn 90 deg [U]
* spout: faucet_emitter's defaults at a lavatory size: column top 0.15 m, reach 0.12 m [E].
* particles: radius 6 mm, v_p 1.4e-6 m^3 (faucet_emitter's calibration [calibrated]; re-calibrate in the task's basin).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import particles as P
from ._geom import f, fv, ring_of_boxes
from .base import BuildContext, ObjectParts, register
from .faucet_emitter import RES_CONTACT, V_P_BY_RADIUS, FaucetEmitterHook, _reservoir, flow_m3s  # noqa: F401
from .fixtures import METAL_RGBA, MOUNT_CONTACT, PROP_CONTACT, quat_to_mat

MIXER = {
    "spacing": 0.102, "plate_half": [0.09, 0.03, 0.006],          # m [U] 4 in centerset; deck plate [E]
    "base_r": 0.011, "base_h": 0.035, "lever_len": 0.065, "lever_r": 0.007, "lever_z": 0.045,   # [E]
    "valve_frictionloss": 0.30, "valve_damping": 0.01, "valve_armature": 2e-4, "valve_mass": 0.08,   # [V]/[E]
    "range_deg": 90.0, "q_dead_deg": 5.0, "q_full_deg": 90.0,      # [U] / [C] / [C]
    "flow_valve_mlps": 47.5,                                       # [E] both full = 95 mL/s (1.5 gpm) [U]
    "t_hot_c": 49.0, "t_cold_c": 15.0,                             # [U] / [E]
    "column_radius": 0.014, "column_top": 0.15, "arm_radius": 0.011, "spout_reach": 0.12,     # [E]
    "outlet_radius": 0.011, "nozzle_length": 0.025, "nozzle_wall": 0.003,                      # [E] (faucet_emitter)
    "spawn_speed_min": 1.0, "backlog_max": 3,                      # [C] (faucet_emitter)
    "fill_name": "water", "N": 400, "particle_radius": 0.006, "v_p": None,
    "reservoir_offset": [0.0, 1.5], "reservoir_z": 0.0, "reservoir_gap": 0.004,
    "rgba_reservoir": [0.55, 0.55, 0.58, 1.0],
}


class MixingEmitterHook(FaucetEmitterHook):
    """FaucetEmitterHook with the flow from two valves (hot + cold, each by the emitter's law) and a computed mix label.
    Reads the two valve joints and the particles' qpos; writes only the released particle's qpos / qvel."""

    def __init__(self, name: str, hot_joint: str, cold_joint: str, pnames: list[str], e: dict):
        super().__init__(name, hot_joint, pnames, e)
        self.cold_joint = cold_joint
        self.Q_valve = float(e["Q_valve"])
        self.t_hot, self.t_cold = float(e["t_hot"]), float(e["t_cold"])
        self._zero_mix()

    def _zero_mix(self):
        self.V_hot = self.V_cold = 0.0
        self.q_h = self.q_c = 0.0
        self.Q_h = self.Q_c = 0.0
        self.labels: list[float] = []

    def bind(self, model, data) -> None:
        super().bind(model, data)
        import mujoco
        self.qc = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.cold_joint)])

    def reset(self, model, data) -> None:
        super().reset(model, data)
        self._zero_mix()

    def mix_c(self) -> float:
        Q = self.Q_h + self.Q_c
        return (self.Q_h * self.t_hot + self.Q_c * self.t_cold) / Q if Q > 0 else float("nan")

    def before_step(self, model, data) -> None:
        self.q_h, self.q_c = float(data.qpos[self.qv]), float(data.qpos[self.qc])
        self.Q_h = flow_m3s(self.q_h, self.q_dead, self.q_full, self.Q_valve)
        self.Q_c = flow_m3s(self.q_c, self.q_dead, self.q_full, self.Q_valve)
        Q = self.Q_h + self.Q_c
        dt = float(model.opt.timestep)
        self.V_hot += self.Q_h * dt
        self.V_cold += self.Q_c * dt
        self.flow = Q
        self.V_req += Q * dt
        if self.next >= self.N:
            return
        self.acc = min(self.acc + Q * dt, self.backlog * self.v_p)
        v0 = max(Q / self.area, self.v_min)
        t = self.mix_c()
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
            self.labels.append(t)

    def extra(self, model, data) -> dict[str, Any]:
        out = super().extra(model, data)
        out.update({f"{self.name}_q_hot": self.q_h, f"{self.name}_q_cold": self.q_c,
                    f"{self.name}_hot_ml": self.V_hot * 1e6, f"{self.name}_cold_ml": self.V_cold * 1e6,
                    f"{self.name}_mix_c": self.mix_c(),
                    f"{self.name}_released_warm_c": float(np.mean(self.labels)) if self.labels else float("nan")})
        return out

    def get_state(self, model, data) -> dict[str, Any]:
        s = super().get_state(model, data)
        s.update({"V_hot": self.V_hot, "V_cold": self.V_cold, "labels": list(self.labels)})
        return s

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        super().set_state(model, data, state)
        self.V_hot, self.V_cold = float(state["V_hot"]), float(state["V_cold"])
        self.labels = [float(x) for x in state["labels"]]


def _mount(ctx: BuildContext) -> tuple[np.ndarray, np.ndarray]:
    p = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float).copy()
    q = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p, q / np.linalg.norm(q)


@register("a23_mixing_faucet")
def build_mixing_faucet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    e = {**MIXER, **(params or {})}
    p0, q0 = _mount(ctx)
    R0 = quat_to_mat(q0)
    att = f'{MOUNT_CONTACT} rgba="{METAL_RGBA}"'
    ph = e["plate_half"]
    s2 = float(e["spacing"]) / 2
    br, bh, ll, lr, lz = e["base_r"], e["base_h"], e["lever_len"], e["lever_r"], e["lever_z"]
    stat = [f'<geom name="{name}_plate" type="box" pos="{fv((0, 0, ph[2]))}" size="{fv(ph)}" {att}/>']
    for sx in (-s2, s2):
        stat.append(f'<geom name="{name}_base{"L" if sx < 0 else "R"}" type="cylinder" pos="{fv((sx, 0, 2 * ph[2] + bh / 2))}" '
                    f'size="{f(br)} {f(bh / 2)}" {att}/>')
    # spout (faucet_emitter's geometry, centred between the handles)
    rc, zt, ra, L = e["column_radius"], e["column_top"], e["arm_radius"], e["spout_reach"]
    rb, Ln, wn = e["outlet_radius"], e["nozzle_length"], e["nozzle_wall"]
    sy = 0.0
    sg = [f'<geom name="{name}_spout_column" type="capsule" fromto="{fv((0, sy, 2 * ph[2]))} {fv((0, sy, zt))}" size="{f(rc)}" {att}/>',
          f'<geom name="{name}_spout_arm" type="capsule" fromto="{fv((0, sy, zt))} {fv((0, sy - L, zt))}" size="{f(ra)}" {att}/>']
    z_top = zt - ra
    noz_local = np.array([0.0, sy - L, z_top])
    ring = ring_of_boxes(f"{name}_spout_bore", (rb, -Ln), (rb, 0.0), wn, 12, att)
    cap = f'<geom name="{name}_spout_cap" type="cylinder" pos="0 0 {f(wn / 2)}" size="{f(rb + wn)} {f(wn / 2)}" {att}/>'
    spout = (f'<body name="{name}_spout" pos="0 0 0">' + "".join(sg) + f'<body name="{name}_spout_nozzle" pos="{fv(noz_local)}">'
             + "".join(ring) + cap + "</body></body>")
    # valves: hinge about +z; hot (left) opens with the free end to the left (-z rotation), cold with + rotation
    rng = math.radians(e["range_deg"])
    valves, vconst = [], {}
    for tag, sx, sgn in (("hot", -s2, -1.0), ("cold", s2, 1.0)):
        jn = f"{name}_{tag}_valve"
        zl = 2 * ph[2] + bh
        body = (f'<body name="{name}_{tag}" pos="{fv((sx, 0, zl))}">'
                f'<joint name="{jn}" type="hinge" axis="0 0 {f(sgn)}" range="0 {f(rng)}" limited="true" '
                f'frictionloss="{f(e["valve_frictionloss"])}" damping="{f(e["valve_damping"])}" '
                f'armature="{f(e["valve_armature"])}" solreflimit="0.005 1" solimplimit="0.95 0.99 0.001"/>'
                f'<geom name="{name}_{tag}_hub" type="cylinder" pos="0 0 {f((lz - bh) / 2 + 0.0005)}" size="{f(br)} {f((lz - bh) / 2 - 0.0005)}" '
                f'{PROP_CONTACT} rgba="{METAL_RGBA}" mass="{f(0.4 * e["valve_mass"])}"/>'
                f'<geom name="{name}_{tag}_lever" type="capsule" fromto="0 0 {f(lz - bh)} 0 {f(-ll)} {f(lz - bh)}" '
                f'size="{f(lr)}" {PROP_CONTACT} rgba="{"0.85 0.25 0.2 1" if tag == "hot" else "0.2 0.35 0.85 1"}" '
                f'mass="{f(0.6 * e["valve_mass"])}"/></body>')
        valves.append(body)
        vconst[tag] = {"object": f"{name}_{tag}", "joint": jn, "units": "rad", "range": [0.0, rng], "q_closed": 0.0,
                       "axis_world": [float(x) for x in R0 @ np.array([0, 0, sgn])],
                       "pivot_world": [float(x) for x in p0 + R0 @ np.array([sx, 0, zl])],
                       "lever_tip_world_closed": [float(x) for x in p0 + R0 @ np.array([sx, -ll, zl + lz - bh])],
                       "direction": f"+ = open: the lever's free end turns {'left' if tag == 'hot' else 'right'} (outward)",
                       "frictionloss_Nm": e["valve_frictionloss"], "supply_c": e["t_hot_c" if tag == "hot" else "t_cold_c"]}
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">' + "".join(stat) + spout + "".join(valves) + "</body>")
    # reservoir + water (faucet_emitter's, unchanged)
    r = float(e["particle_radius"])
    v_p = float(e["v_p"]) if e.get("v_p") else V_P_BY_RADIUS.get(round(r, 6))
    if v_p is None:
        raise ValueError(f"a23_mixing_faucet {name}: no calibrated v_p for radius {r}; pass params.v_p")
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
    top_w = p0 + R0 @ noz_local
    axis_w = R0 @ np.array([0.0, 0.0, -1.0])
    em = {"particle_radius": r, "v_p": v_p, "q_dead": math.radians(e["q_dead_deg"]), "q_full": math.radians(e["q_full_deg"]),
          "Q_full": 0.0, "Q_valve": float(e["flow_valve_mlps"]) * 1e-6, "release_top": top_w, "axis": axis_w,
          "e1": R0 @ np.array([1.0, 0, 0]), "e2": R0 @ np.array([0, 1.0, 0]), "outlet_radius": rb,
          "spawn_speed_min": float(e["spawn_speed_min"]), "backlog_max": int(e["backlog_max"]),
          "t_hot": float(e["t_hot_c"]), "t_cold": float(e["t_cold_c"])}
    hook = MixingEmitterHook(name, vconst["hot"]["joint"], vconst["cold"]["joint"], pnames, em)
    const = {
        "kind": "mixing_faucet", "entity": name,
        "mount": {"pos": [float(x) for x in p0], "quat": [float(x) for x in q0]},
        "valves": vconst,
        "emitter": {"type": "a23_mixing_faucet (two-valve variant of faucet_emitter)",
                    "approved": "two-valve mixing faucet (2026-11-15)",
                    "flow_law": "per valve faucet_emitter.flow_m3s (linear between q_dead and q_full); stream = sum",
                    "flow_valve_full_m3s": em["Q_valve"], "q_dead": em["q_dead"], "q_full": em["q_full"],
                    "t_hot_c": em["t_hot"], "t_cold_c": em["t_cold"],
                    "mix_label": "T_mix = (Q_hot T_hot + Q_cold T_cold) / (Q_hot + Q_cold) at each particle's release",
                    "outlet": (top_w + axis_w * Ln).round(6).tolist(), "bore_top": top_w.round(6).tolist(),
                    "axis": axis_w.round(6).tolist(), "outlet_radius": rb,
                    "reservoir": {"entity": None, "body": f"{name}_reservoir", **res_info},
                    "extra_keys": [f"{name}_{k}" for k in ("q_hot", "q_cold", "flow_mlps", "hot_ml", "cold_ml",
                                                          "supplied_ml", "mix_c", "released", "released_warm_c",
                                                          "dry", "waits")]},
        "particles": {"entity": fill, "N": N, "radius": r, "v_p": v_p, "source": "a23_mixing_faucet"},
        "parts": [name, f"{name}_reservoir"],
        "refs": ["watersense_lavatory_1.5gpm [U]", "doe_cpsc_120F [U]", "sedal_en35 / genebre_d35 (fixtures.py) [V]",
                 "v_p from an offline calibration rig"],
    }
    top = {"particles": {"entity": fill, "N": N, "radius": r, "v_p": v_p, "mass_each": round(m_p, 9),
                         "start_container": f"{name}_reservoir", "in_scene": False,
                         "source": f"a23_mixing_faucet {name} (parked out of reach until released)",
                         "total_volume": round(N * v_p, 12)}}
    ents = {name: [name], f"{name}_spout": [f"{name}_spout", f"{name}_spout_nozzle"], f"{name}_hot": [f"{name}_hot"],
            f"{name}_cold": [f"{name}_cold"], fill: pnames}
    hot_c = {"kind": "faucet_handle", "entity": f"{name}_hot", "mass": e["valve_mass"], "radius": lr, "height": ll,
             "parts": [f"{name}_hot"], "up_axis": [0, 0, 1]}
    cold_c = dict(hot_c, entity=f"{name}_cold", parts=[f"{name}_cold"])
    return ObjectParts(name=name, worldbody=xml + "\n" + res_xml + "\n" + water_xml, entities=ents,
                       object_frames={name: name, f"{name}_hot": f"{name}_hot", f"{name}_cold": f"{name}_cold"},
                       particles=pnames, unlogged_self_contacts=pnames,
                       constants={name: const, f"{name}_hot": hot_c, f"{name}_cold": cold_c, "_top": top},
                       hooks=[hook], init_qpos=init)


# ---- the plastic wash basin ------------------------------------------------------------------------------------------
# A round, slightly flared, open plastic basin that stands in the sink bowl under the spout. It CALLS cup.build_cup
# unchanged at wash-basin size (the a15_pet_bowl wrapper pattern): a ring of 3 mm wall boxes for the water, a smooth
# mesh hull for hands, a floor plate, six small feet. Nothing is jointed or hooked; it is a free body that moves only by
# contact and gravity. Numbers: round plastic wash basins are ~20-35 cm across and 8-12 cm deep [U: retail listings];
# this one is at the small end so that 2/3 full is a feasible particle count (task text.md adaptation 3) [C];
# 0.30 kg (thin polypropylene, estimate from 2 mm walls of this area) [E]; material "pp" (support friction 0.25 on the
# sink, contact_model.SUPPORT_MU).
WASH_BASIN: dict[str, Any] = {
    "inner_radius_bottom": 0.085, "inner_radius_top": 0.105, "inner_height": 0.100, "wall": 0.003, "floor": 0.005,
    "n_sides": 28, "mass": 0.30, "rgba": (0.86, 0.92, 0.96, 0.45), "smooth_walls": True,
}


@register("a23_wash_basin")
def build_wash_basin(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    import dataclasses

    from .cup import build_cup, cup_dims
    p = {**WASH_BASIN, **(params or {})}
    cp = {k: p[k] for k in ("inner_radius_bottom", "inner_radius_top", "inner_height", "wall", "floor", "n_sides",
                            "mass", "rgba", "smooth_walls")}
    pos = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float).copy()
    parts = build_cup(name, cp, dataclasses.replace(ctx, pos=pos))
    d = cup_dims(cp)
    c = parts.constants[name]
    c.update({"kind": "wash_basin", "builder": "a23_wash_basin", "material": "pp", "V_brim": c["V_cup"], "inner_radius_top": d["rt"],
              "inner_radius_bottom": d["rb"], "floor_z": d["z0"],
              "refs": ["round plastic wash basins 20-35 cm across, 8-12 cm deep (retail listings) [U]",
                       "size at the small end for a feasible particle count [C]", "mass 0.30 kg [E]"]})
    return parts
