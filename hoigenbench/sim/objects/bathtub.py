"""`bathtub`: an alcove bathtub with a lift-and-turn drain stopper and a single-handle tub faucet
(ADL-041 "Plug the tub and fill it with warm water"; the task is pending_physics: the bulk water is not modelled).

    - name: tub
      type: bathtub
      pos: [0.0, 0.0, 0.0]           # floor point under the middle of the tub's front (apron) face
      params: {}

What moves, and only by contact forces and gravity (K-style fixtures, _a6kit.py):
* the STOPPER (`<name>_stopper`): a cap on a stem in the drain at the tub's left end: a slide along z (0 = seated and
  sealed, `stopper_lift` = open, held up by the stem's friction) and a turn about z on the same stem (the lift-and-turn
  knob). NOT YET MODELLED: the bayonet that holds it up only in the "open" turn position and releases it when turned
  (planned: a pin on the stem resting on a ledge, a slot at 90 deg); today friction alone holds it where it is put.
* the FAUCET lever (`<name>_faucet`): a single-handle tub / shower valve on the end wall above the spout: a hinge about
  the wall's normal, 0 = off, turning it through `faucet_range_deg` goes cold -> warm -> hot (a pressure-balance valve);
  cartridge friction holds it where it is left.
* static: the tub shell (bottom, apron, back, ends, rim), the end and back walls, the spout.

The water (2026-11-14; a declared plumbing mechanism): a COMPUTED
level, not particles (15 cm in this tub is ~150 L, ~5 x 10^5 particles). BathWaterHook integrates, every physics step,
the volume from the faucet lever's own joint angle (flow = full above on_deg; temperature mixed from the angle) and the
drain stopper's own slide (outflow drain_lpm while the stopper is off its seat); level = volume / floor area,
temperature = the volume-weighted mean of the inflow. It applies NO force to anything and reads no body or object state
other than the two joints of this object (the fixtures.py / tv.py hook pattern: a mechanism internal to its object).
Logged and observable: extra/<name>_water_level_m, _water_temp_c (NaN while empty), _flow_lpm, _water_volume_l.
Still planned (the task's `pending`): the stopper's bayonet catch (held up only at the open turn), the water's
buoyancy / forces on a hand in the water (none: nothing in this task enters the water).

Frames (mount): origin on the floor under the middle of the apron's front face; x to the subject's right (along the
tub), y into the tub (toward the back wall), z up.
Logged objects (K fixture constants): `<name>_stopper` (the knob: z up), `<name>_faucet` (the lever: z along it).
extra/<name>_stopper_q (m, + = up / open), extra/<name>_stopper_turn_q (rad), extra/<name>_faucet_q (rad).
Entities: `<name>` (shell, walls, spout), `<name>_stopper`, `<name>_faucet`.
Constants: tub interior box (world), floor area, drain point, spout point, the planned flow / temperature model.

Numbers [E] estimate unless marked: alcove tub 60 x 30 in (1.52 x 0.76 m outside), rim 0.43 m high, interior 1.40 x 0.62 m
at the rim, 0.38 m deep (US alcove tubs: 14-16 in water depth to the overflow) [E: class]; stopper cap 45 mm, lift
12 mm, stem friction 2 N, turn friction 0.05 N m [E]; faucet lever 0.80 m above the floor on the left end wall, 110 mm,
range 240 deg, cartridge friction 0.3 N m (cf. fixtures' faucet cartridges 0.20-0.40 N m, Sedal / Genebre datasheets
[V via fixtures.py]); flow 18 L/min at full (US tub spouts 4-7 gpm = 15-26 L/min [U]); temperature 15 C (cold) to 49 C
(hot, the common water-heater limit 120 F [U]), linear in the lever angle beyond 30 deg [E: model]; drain 30 L/min with
the stopper open [E: a 1.5 in tub drain; not sourced].
"""
from __future__ import annotations

import math

import numpy as np

from ._a6kit import (MOUNT_CONTACT, PROP_CONTACT, STEEL, WHITE, box, capsule, cyl, fixture_part, joint_xml,
                     mount_pose, _frame, _mat_quat, f, fv)
from typing import Any

from .base import BuildContext, Hook, ObjectParts, register

TUB = {"stopper_open": True, "length": 1.52, "width": 0.76, "rim": 0.43, "wall": 0.04, "bottom": 0.05,
       "stopper_r": 0.0225, "stopper_lift": 0.012, "stopper_frictionloss": 2.0, "turn_frictionloss": 0.05,
       "faucet_z": 0.80, "faucet_len": 0.11, "faucet_range_deg": 240.0, "faucet_frictionloss": 0.3,
       "spout_z": 0.55, "flow_lpm_full": 18.0, "temp_cold_c": 15.0, "temp_hot_c": 49.0, "temp_on_deg": 30.0,
       "drain_lpm": 30.0, "seat_tol_m": 0.001,
       # opt-in (defaults keep the old scene bit for bit): faucet_y None = the end wall's centre (W/2);
       # drain "stopper" = the lift-and-turn stopper, "overflow_lever" = a trip-lever waste-and-overflow (the lever on
       # the overflow plate drives the drain plunger through the object's own linkage: a joint equality, contact only)
       "faucet_y": None, "drain": "stopper", "overflow_below_rim": 0.06, "overflow_plate_r": 0.044, "trip_len": 0.045,
       "trip_travel_deg": 40.0, "trip_rest_deg": -20.0, "trip_frictionloss": 0.03, "plunger_mass": 0.15}


class BathWaterHook(Hook):
    """The computed bath water (declared plumbing mechanism): volume, level and mean temperature integrated from the
    faucet lever's joint angle and the stopper's slide. No forces; internal to the bathtub object."""

    def __init__(self, name: str, faucet_joint: str, stopper_joint: str, d: dict, q_max: float, area: float):
        self.name, self.jf, self.js = name, faucet_joint, stopper_joint
        self.on = math.radians(float(d["temp_on_deg"]))
        self.q_max, self.area = float(q_max), float(area)
        self.full, self.drain = float(d["flow_lpm_full"]), float(d["drain_lpm"])
        self.tc, self.th, self.seat = float(d["temp_cold_c"]), float(d["temp_hot_c"]), float(d["seat_tol_m"])
        self.V, self.H, self.flow, self.t = 0.0, float("nan"), 0.0, None

    def bind(self, model, data) -> None:
        import mujoco
        self.qf = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.jf)])
        self.qs = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.js)])

    def reset(self, model, data) -> None:
        self.V, self.H, self.flow, self.t = 0.0, float("nan"), 0.0, float(data.time)

    def after_step(self, model, data) -> None:
        t = float(data.time)
        dt = max(0.0, t - (self.t if self.t is not None else t))
        self.t = t
        q = float(data.qpos[self.qf])
        self.flow = self.full if q >= self.on else 0.0
        t_in = self.tc + (self.th - self.tc) * min(1.0, max(0.0, (q - self.on) / max(self.q_max - self.on, 1e-9)))
        dv = self.flow * dt / 60.0                                    # L
        if dv > 0:
            self.H = t_in if not self.V > 0 or not math.isfinite(self.H) else (self.H * self.V + t_in * dv) / (self.V + dv)
        out = 0.0 if float(data.qpos[self.qs]) <= self.seat else min(self.V + dv, self.drain * dt / 60.0)
        self.V = max(0.0, self.V + dv - out)
        if self.V <= 0:
            self.H = float("nan")

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_water_level_m": self.V / 1000.0 / self.area, f"{self.name}_water_temp_c": self.H,
                f"{self.name}_flow_lpm": self.flow, f"{self.name}_water_volume_l": self.V}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"V": self.V, "H": self.H, "flow": self.flow, "t": self.t}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.V, self.H = float(state.get("V", 0.0)), float(state.get("H", float("nan")))
        self.flow, self.t = float(state.get("flow", 0.0)), state.get("t")


@register("bathtub")
def build_bathtub(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**TUB, **(params or {})}
    p0, q0 = mount_pose(ctx)
    L, W, H, t, bt = d["length"], d["width"], d["rim"], d["wall"], d["bottom"]
    shell = [box(f"{name}_bottom", (0, W / 2, bt / 2), (L / 2, W / 2, bt / 2), rgba=WHITE),
             box(f"{name}_apron", (0, t / 2, H / 2), (L / 2, t / 2, H / 2), rgba=WHITE),
             box(f"{name}_back", (0, W - t / 2, H / 2), (L / 2, t / 2, H / 2), rgba=WHITE),
             box(f"{name}_end_l", (-L / 2 + t / 2, W / 2, H / 2), (t / 2, W / 2 - t, H / 2), rgba=WHITE),
             box(f"{name}_end_r", (L / 2 - t / 2, W / 2, H / 2), (t / 2, W / 2 - t, H / 2), rgba=WHITE),
             box(f"{name}_wall_back", (0, W + 0.05, 1.2), (L / 2 + 0.1, 0.05, 1.2), rgba=WHITE),
             box(f"{name}_wall_l", (-L / 2 - 0.05, W / 2, 1.2), (0.05, W / 2, 1.2), rgba=WHITE),
             box(f"{name}_wall_r", (L / 2 + 0.05, W / 2, 1.2), (0.05, W / 2, 1.2), rgba=WHITE)]
    # the drain recess: a ring of 4 boxes around the stopper in the bottom (the stopper seats on the bottom's top face)
    xd, yd = -L / 2 + t + 0.12, W / 2
    sr = d["stopper_r"]
    # spout (static) on the left end wall
    sp = np.array([-L / 2 + t, W / 2, d["spout_z"]])
    shell.append(cyl(f"{name}_spout", sp, sp + [0.16, 0, 0], 0.018, MOUNT_CONTACT, STEEL))
    # ---- stopper: slide z (+ = up), turn z, on a stem; seated cap rests on the bottom's top face
    js, jt = f"{name}_stopper_slide", f"{name}_stopper_turn"
    stop_geoms = [f'<geom name="{name}_stopper_cap" type="cylinder" size="{f(sr)} 0.004" pos="0 0 0.004" '
                  f'rgba="{STEEL}" {PROP_CONTACT} mass="0.03"/>',
                  f'<geom name="{name}_stopper_knob" type="cylinder" size="0.009 0.009" pos="0 0 0.017" rgba="{STEEL}" '
                  f'{PROP_CONTACT} mass="0.01"/>']
    stopper = (f'<body name="{name}_stopper_stem" pos="{fv([xd, yd, bt])}">'
               + joint_xml(js, "slide", (0, 0, 1.0), (0.0, d["stopper_lift"]), d["stopper_frictionloss"], 0.5)
               + f'<geom name="{name}_stopper_stem_g" type="cylinder" size="0.004 0.01" pos="0 0 -0.01" '
                 f'contype="0" conaffinity="0" group="1" mass="0.005"/>'
               + f'<body name="{name}_stopper" pos="0 0 0">'
               + joint_xml(jt, "hinge", (0, 0, 1.0), (-math.pi, math.pi), d["turn_frictionloss"], 0.002, armature=1e-4)
               + "".join(stop_geoms) + "</body></body>")
    # ---- faucet lever on the left end wall's inner face (x = -L/2 + t), axis along +x (out of the wall)
    jf = f"{name}_faucet_hinge"
    fz, fl = d["faucet_z"], d["faucet_len"]
    fpiv = np.array([-L / 2 + t, W / 2 if d["faucet_y"] is None else float(d["faucet_y"]), fz])
    shell.append(cyl(f"{name}_faucet_plate", fpiv, fpiv + [0.006, 0, 0], 0.06, MOUNT_CONTACT, STEEL))
    levR = _frame(x_axis=[1.0, 0, 0], z_axis=[0, 0, -1.0])            # the lever hangs down at off; z along it
    faucet = (f'<body name="{name}_faucet_hub" pos="{fv(fpiv + [0.02, 0, 0])}">'
              + joint_xml(jf, "hinge", (1.0, 0, 0), (0.0, math.radians(d["faucet_range_deg"])), d["faucet_frictionloss"],
                          0.01, armature=2e-4)
              + f'<geom name="{name}_faucet_hubg" type="cylinder" fromto="0 0 0 0.03 0 0" size="0.02" rgba="{STEEL}" '
                f'{PROP_CONTACT} mass="0.05"/>'
              + f'<body name="{name}_faucet" pos="0.03 0 0" quat="{fv(_mat_quat(levR))}">'
                f'<geom name="{name}_faucet_lever" type="capsule" fromto="0 0 0 0 0 {f(fl)}" size="0.008" rgba="{STEEL}" '
                f'{PROP_CONTACT} mass="0.05"/></body></body>')
    eq, trip_c, h_trip = "", None, None
    if d["drain"] == "overflow_lever":
        stopper, eq, trip_c, h_trip, xd = _overflow_lever(name, d, shell, L, W, H, t, bt, js)
    elif d["drain"] != "stopper":
        raise ValueError(f"bathtub drain: {d['drain']!r} (stopper | overflow_lever)")
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n' + "\n".join(shell) + "\n" + stopper + "\n" + faucet
           + "\n</body>")
    c_stop, h_stop = fixture_part(
        f"{name}_stopper", "drain_stopper", p0, q0, handle_body=f"{name}_stopper",
        handle_pose_mount=(np.array([xd, yd, bt]) if trip_c is None else np.array(trip_c["plunger_mount"]), np.eye(3)),
        handle={"type": "knob", "radius": 0.009, "length": 0.026, "projection": 0.026, "axis_local": [0, 0, 1],
                "clearance": 0.01},
        joint={"name": js, "type": "slide", "units": "m", "range": [0.0, d["stopper_lift"]], "q_closed": 0.0,
               "frictionloss": d["stopper_frictionloss"], "damping": 0.5, "stiffness": 0.0,
               "direction": "+ = up (open)", "axis_mount": (0, 0, 1.0)},
        moving_entity=f"{name}_stopper", moving_mass=0.045, mount_entity=name,
        mount_box_local=((0, W / 2, H / 2), (L / 2, W / 2, H / 2)), model={}, refs=["estimate"], handle_mass=0.04)
    from ._a6kit import FixtureHook
    h_turn = FixtureHook(f"{name}_stopper_turn", jt, {}, 0.0, 0.0)
    if trip_c is None:
        c_stop.update({"turn_joint": jt, "bayonet": "planned (not modelled): held up only at the open turn position",
                       "seat_tol_m": 0.001})
    else:
        c_stop.update({"seat_tol_m": 0.001, "trip_lever": _trip_world(trip_c, p0, q0)})
    c_fau, h_fau = fixture_part(
        f"{name}_faucet", "faucet_lever", p0, q0, handle_body=f"{name}_faucet",
        handle_pose_mount=(fpiv + [0.05, 0, 0], levR),
        handle={"type": "lever", "radius": 0.008, "length": fl, "projection": 0.05, "axis_local": [0, 0, 1],
                "clearance": 0.03},
        joint={"name": jf, "type": "hinge", "units": "rad", "range": [0.0, math.radians(d["faucet_range_deg"])],
               "q_closed": 0.0, "frictionloss": d["faucet_frictionloss"], "damping": 0.01, "stiffness": 0.0,
               "direction": "+ = on: cold -> warm -> hot", "axis_mount": (1.0, 0, 0), "pivot_mount": fpiv},
        moving_entity=f"{name}_faucet", moving_mass=0.1, mount_entity=name,
        mount_box_local=((0, W / 2, H / 2), (L / 2, W / 2, H / 2)), model={}, refs=["sedal_en35", "genebre_d35", "estimate"],
        handle_mass=0.05)
    area = (L - 2 * t) * (W - 2 * t)
    c_fau.update({"flow_model": {"planned": False, "on_deg": d["temp_on_deg"], "flow_lpm_full": d["flow_lpm_full"],
                                 "temp_cold_c": d["temp_cold_c"], "temp_hot_c": d["temp_hot_c"],
                                 "law": "flow = full above on_deg (a pressure-balance valve opens fully, the angle sets the "
                                        "mix); temp = cold + (hot - cold) (q - on) / (range - on)"}})
    top = {"bathtub": {"entity": name, "interior_world": {
        "lo": [float(p0[0] - L / 2 + t), float(p0[1] + t), float(p0[2] + bt)],
        "hi": [float(p0[0] + L / 2 - t), float(p0[1] + W - t), float(p0[2] + H)]},
        "floor_area_m2": float(area), "rim_z": float(p0[2] + H), "bottom_z": float(p0[2] + bt),
        "drain_world": [float(p0[0] + xd), float(p0[1] + yd), float(p0[2] + bt)],
        "spout_world": [float(x) for x in p0 + sp + [0.16, 0, 0]],
        "water": {"planned": False, "model": "computed level (BathWaterHook; declared plumbing mechanism)",
                  "drain_lpm": float(d["drain_lpm"]), "seat_tol_m": float(d["seat_tol_m"]),
                  "extras": [f"{name}_water_level_m", f"{name}_water_temp_c", f"{name}_flow_lpm",
                             f"{name}_water_volume_l"]}}}
    if trip_c is not None:
        top["bathtub"]["drain_world"] = [float(v) for v in p0 + np.array([-L / 2 + t + 0.12, W / 2, bt])]
        top["bathtub"]["drain_control"] = "overflow_lever"
    ents = {name: [name], f"{name}_stopper": [f"{name}_stopper", f"{name}_stopper_stem"]
            + ([f"{name}_trip"] if trip_c is not None else []),
            f"{name}_faucet": [f"{name}_faucet", f"{name}_faucet_hub"]}
    init = {js: [float(d["stopper_lift"])]} if d["stopper_open"] else {}
    hooks = [h_stop, h_turn, h_fau]
    if trip_c is not None:
        hooks = [h_stop, h_trip, h_fau]
        if not d["stopper_open"]:
            init = {trip_c["joint"]: [math.radians(float(d["trip_travel_deg"]))]}
    return ObjectParts(name=name, worldbody=xml, entities=ents, equality=eq,
                       object_frames={f"{name}_stopper": f"{name}_stopper", f"{name}_faucet": f"{name}_faucet"},
                       constants={f"{name}_stopper": c_stop, f"{name}_faucet": c_fau, "_top": top},
                       hooks=hooks + [BathWaterHook(name, jf, js, d, math.radians(d["faucet_range_deg"]), area)],
                       init_qpos=init)


def _overflow_lever(name, d, shell, L, W, H, t, bt, js):
    """Opt-in drain: overflow_lever: a trip-lever waste-and-overflow at the drain end. The overflow plate
    (static, on the left end wall's inner face, centred over the drain) carries the trip lever: a hinge about the
    horizontal axis in the wall's plane (y), the lever pointing into the tub `trip_rest_deg` below horizontal when the
    drain is open; flipped up through `trip_travel_deg` it closes the drain. The lever drives the plunger (in the
    overflow tube behind the end wall, non-colliding: hidden in the plumbing) through the object's own linkage rod, a
    joint equality slide = lift (1 - q / travel) (cf. a23_door_locks' bolt_k coupling); the plunger seated (slide 0) is
    the sealed drain that BathWaterHook reads. Nothing but contact moves the lever; cartridge-free: the lever stays where
    it is put by its hinge friction (a spherical hub 12 mm out, 3 mm off the plate: no lever-plate contact anywhere in the travel) (the plunger's weight through the linkage, 0.15 kg x lift / travel, is far below it).
    Numbers: overflow centre 0.06 m below the rim [V-derived: Kohler K-7160-TF spec, 14 in bath = 11-1/2 in, 16 in bath
    = 14 in drain-to-overflow: the overflow sits 2-2.5 in below the bath height]; plate 3.5 in (89 mm) round [E: trip-
    lever face plates 3-3.5 in, class]; lever 45 mm, travel 40 deg (-20 -> +20 deg), up = closed [E / U: trip-lever
    trims, not sourced]; plunger lift 12 mm = the old stopper's (stopper_lift) [E]."""
    xo, yo, zo = -L / 2 + t, W / 2, H - float(d["overflow_below_rim"])
    po = np.array([xo, yo, zo])
    shell.append(cyl(f"{name}_overflow_plate", po, po + [0.008, 0, 0], float(d["overflow_plate_r"]), MOUNT_CONTACT, STEEL))
    lift, trav = float(d["stopper_lift"]), math.radians(float(d["trip_travel_deg"]))
    rest = math.radians(float(d["trip_rest_deg"]))
    jt = f"{name}_trip_hinge"
    pm = np.array([-L / 2 + t / 2, W / 2, bt - 0.03])            # plunger: inside the end wall / overflow tube (hidden)
    tip = np.array([math.cos(rest), 0.0, math.sin(rest)]) * float(d["trip_len"])
    xml = (f'<body name="{name}_stopper_stem" pos="{fv(pm)}">'
           + joint_xml(js, "slide", (0, 0, 1.0), (0.0, lift), 0.2, 0.5)
           + f'<body name="{name}_stopper" pos="0 0 0"><geom name="{name}_plunger" type="cylinder" size="0.015 0.03" '
             f'pos="0 0 0.03" contype="0" conaffinity="0" group="3" rgba="{STEEL}" mass="{f(d["plunger_mass"])}"/>'
             f'</body></body>\n'
           + f'<body name="{name}_trip" pos="{fv(po + [0.011, 0, 0])}">'
           + joint_xml(jt, "hinge", (0, -1.0, 0), (0.0, trav), float(d["trip_frictionloss"]), 0.002, armature=1e-4)
           + f'<geom name="{name}_trip_hub" type="sphere" pos="0.012 0 0" size="0.008" rgba="{STEEL}" '
             f'{PROP_CONTACT} mass="0.01"/>'
           + f'<geom name="{name}_trip_lever" type="capsule" fromto="0.012 0 0 {fv(tip + [0.012, 0, 0])}" size="0.005" rgba="{STEEL}" '
             f'{PROP_CONTACT} mass="0.01"/></body>')
    eq = (f'<joint name="{name}_trip_linkage" joint1="{js}" joint2="{jt}" polycoef="{f(lift)} {f(-lift / trav)} 0 0 0" '
          f'solref="0.005 1" solimp="0.95 0.99 0.001"/>')
    from ._a6kit import FixtureHook
    c = {"joint": jt, "pivot_mount": (po + [0.011, 0, 0]).tolist(), "lever_start_m": 0.012, "axis_mount": [0.0, -1.0, 0.0],
         "len": float(d["trip_len"]), "rest_dir_mount": (tip / np.linalg.norm(tip)).tolist(), "travel_rad": trav,
         "closed": "q = travel (lever up)", "plunger_mount": (pm + [0, 0, 0.0]).tolist(),
         "linkage": "slide = lift (1 - q / travel) (joint equality)", "overflow_world_note": "mount frame = world at the "
         "task's pose", "refs": ["kohler_k7160tf (overflow height)", "estimate (lever, travel)"]}
    return xml, eq, c, FixtureHook(f"{name}_trip", jt, {}, 0.0, 0.0), -L / 2 + t + 0.12


def _trip_world(c, p0, q0):
    R = np.eye(3)
    try:
        import mujoco
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(q0, float))
        R = R.reshape(3, 3)
    except Exception:
        pass
    out = dict(c)
    out["pivot_world"] = (np.asarray(p0, float) + R @ np.asarray(c["pivot_mount"])).tolist()
    out["axis_world"] = (R @ np.asarray(c["axis_mount"])).tolist()
    out["rest_dir_world"] = (R @ np.asarray(c["rest_dir_mount"])).tolist()
    return out
