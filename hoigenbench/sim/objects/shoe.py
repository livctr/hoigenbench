"""`shoe` and `shoe_rack`: rigid primitives for the ADL probe (tasks/adl_probe_071, "Put shoes on the shoe rack").

shoe: one adult low sneaker (about EU 43 / US men's 9.5: 0.288 m long, 0.092 m across the ball, 0.084 m across the
quarter, 0.085 m high at the instep, 0.32 kg) as rigid primitives in one free body. Frame = the heel's centre line on
the ground plane, z up, +x toward the toe:
  * upper: a horizontal capsule along +x (radius 42 mm, axis 43 mm above the ground, from x = 0 to x = 0.13 m): the
    quarter and instep, rounded across like a shoe's upper; its rear cap is the rounded heel counter (heel back at
    x = -0.042 m);
  * sole: a 12 mm box under the upper (x in [-0.02, 0.20] m, 80 mm wide): the flat tread;
  * forefoot: a box x in [0.13, 0.20] m, 92 mm wide, 55 mm high (vamp), and the toe: a vertical cylinder r 46 mm at
    x = 0.20 m, 50 mm high, on two 2 mm spherical feet (toe tip at x = 0.246 m).
  No collar opening (the shoe is closed on top), no flexible upper, no laces: a rigid stand-in. Centre of mass 42 % of
  the length from the heel (x = 0.08 m, z = 0.035 m). Friction as the cup (condim 4, mu 1). Bitmask contype 16 /
  conaffinity 17: meets the body, the table and furniture (contype 1) and the other shoe. Every collider is a visible
  geom (no hidden colliders).
  Constants: kind "shoe", up_axis, toe_axis (object frame), length, x_heel_back, x_toe_tip, width_ball, width_upper,
  instep_height, upper {origin, axis, radius, length} (the capsule's axis in the object frame), com, mass, aabb
  [lo, hi] (object frame), colliders [{type, pos | fromto, size}].

  Ankle boot (params shaft_height > 0, e.g. tasks/adl_probe_071b): the same foot plus a vertical shaft cylinder (radius
  `shaft_radius` 0.048 m, centred `shaft_x` 0.02 m ahead of the heel centre) from the foot up to `shaft_height` above the
  ground (0.16 m: an ankle boot / high-top); mass 0.55 kg, centre of mass x 0.07, z 0.05 (heavier sole and shaft).
  Constants add shaft {centre (object frame, at the ground), radius, z0, z1}.

  Collar opening (param collar: true; opt-in; default off = the closed shoe above, unchanged):
  the upper capsule is replaced by the parts of a real low sneaker's rear: a padded HEEL COUNTER wall at the back
  (`collar_wall` 12 mm thick, 48 mm wide flat face, top `heel_top` 80 mm above the ground), two 45-deg corner walls, two
  quarter (side) walls (9 mm, top `quarter_top` 62 mm), a footbed (insole top `footbed_z` 22 mm) and a closed throat /
  tongue block from `collar_x1` 85 mm to the forefoot (top = the closed shoe's instep, 85 mm). The opening is 115 mm
  long x 66 mm wide and 58 mm deep at the heel: a hand's fingers go in and pinch the heel counter against the thumb
  outside (how a shoe is carried), or hook under the collar. Outline (aabb), mass and centre of mass as the closed
  shoe; the sole runs back under the heel counter (x from -42 mm). Typical men's EU 43 low sneakers: topline back
  height 60-65 mm over the insole, collar foam 8-15 mm, opening 110-130 x 55-70 mm (design values in the usual range;
  no product citation, as the rest of this file). Constants add collar {x0, x1, half_width, floor_z, depth} and
  heel_counter {x_out, x_in, thickness, half_width, z_top, z_bottom} (object frame); "upper" stays (the outline).

shoe_rack: a one-tier shoe rack (a 15 mm board on two 15 mm side panels), static, standing on the table. params:
  width (0.36), depth (0.32), height (0.05, top of the board above the table), board (0.015). `on_table` = the
  centre of its front edge. Top-level constants["shoe_rack"]: z_top, polygon (board outline, CCW), front_y, back_y,
  geoms.

Only new files: nothing here changes an existing builder. The scene composer imports a fixed list of builder
modules (hoigenbench.sim.scene._import_builders); a probe imports this module before building its scene.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

SHOE_DEFAULTS: dict[str, Any] = {
    "upper_radius": 0.042, "upper_x1": 0.13,
    "sole_x0": -0.02, "sole_half_width": 0.040, "sole_height": 0.012,
    "fore_x1": 0.20, "fore_half_width": 0.046, "fore_height": 0.055,
    "toe_radius": 0.046, "toe_height": 0.050,
    "mass": 0.32, "com_x": 0.080, "com_z": 0.035,
    "foot_r": 0.002,
    "shaft_height": 0.0, "shaft_radius": 0.048, "shaft_x": 0.02, "shaft_z0": 0.04,
    "rgba": (0.22, 0.36, 0.62, 1.0),
    "collar": 0.0, "collar_wall": 0.012, "quarter_wall": 0.009, "heel_top": 0.080, "quarter_top": 0.062,
    "footbed_z": 0.022, "collar_x1": 0.085, "heel_flat_half": 0.024, "heel_corner_x": -0.020,
}
BOOT_DEFAULTS: dict[str, Any] = {"shaft_height": 0.16, "mass": 0.55, "com_x": 0.07, "com_z": 0.05,
                                 "rgba": (0.40, 0.26, 0.16, 1.0)}
PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
SHOE_BITS = 'contype="16" conaffinity="17"'


def shoe_dims(params: dict | None) -> dict:
    params = dict(params or {})
    boot = float(params.get("shaft_height", 0.0) or 0.0) > 0.0 or params.get("boot")
    params.pop("boot", None)
    p = {**SHOE_DEFAULTS, **(BOOT_DEFAULTS if boot else {}), **params}
    d = {k: float(v) for k, v in p.items() if k != "rgba"}
    d["rgba"] = tuple(p["rgba"])
    d["upper_z"] = d["upper_radius"] + 0.001
    d["x_heel_back"] = -d["upper_radius"]
    d["x_toe_tip"] = d["fore_x1"] + d["toe_radius"]
    d["length"] = d["x_toe_tip"] - d["x_heel_back"]
    d["instep_height"] = d["upper_z"] + d["upper_radius"]
    return d


def shoe_colliders(d: dict) -> list[dict]:
    """The colliders in the object frame: {name, type, pos | fromto, size} (MuJoCo sizes)."""
    fr = d["foot_r"]
    tz = d["toe_height"] - 2 * fr
    zu = d["upper_z"]
    if d.get("collar"):
        return _collar_colliders(d)
    out = [
        {"name": "upper", "type": "capsule", "fromto": (0.0, 0.0, zu, d["upper_x1"], 0.0, zu), "size": (d["upper_radius"],)},
        {"name": "sole", "type": "box", "pos": ((d["sole_x0"] + d["fore_x1"]) / 2, 0.0, d["sole_height"] / 2),
         "size": ((d["fore_x1"] - d["sole_x0"]) / 2, d["sole_half_width"], d["sole_height"] / 2)},
        {"name": "fore", "type": "box", "pos": ((d["upper_x1"] + d["fore_x1"]) / 2, 0.0, d["fore_height"] / 2),
         "size": ((d["fore_x1"] - d["upper_x1"]) / 2, d["fore_half_width"], d["fore_height"] / 2)},
        {"name": "toe", "type": "cylinder", "pos": (d["fore_x1"], 0.0, 2 * fr + tz / 2), "size": (d["toe_radius"], tz / 2)},
    ]
    if d["shaft_height"] > 0.0:
        z0, z1 = d["shaft_z0"], d["shaft_height"]
        out.append({"name": "shaft", "type": "cylinder", "pos": (d["shaft_x"], 0.0, (z0 + z1) / 2),
                    "size": (d["shaft_radius"], (z1 - z0) / 2)})
    rt = d["toe_radius"] - 0.006
    for i, a in enumerate((30.0, -30.0)):
        out.append({"name": f"toe_foot{i}", "type": "sphere", "size": (fr,),
                    "pos": (d["fore_x1"] + rt * math.cos(math.radians(a)), rt * math.sin(math.radians(a)), fr)})
    return out


def _box(name, x0, x1, y0, y1, z0, z1) -> dict:
    return {"name": name, "type": "box", "pos": ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
            "size": ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)}


def _collar_colliders(d: dict) -> list[dict]:
    """The collar-opening sneaker (module docstring): boxes only, plus the closed shoe's forefoot and toe."""
    fr = d["foot_r"]
    tz = d["toe_height"] - 2 * fr
    r, hs = d["upper_radius"], d["sole_height"]
    xb, tw, tq = d["x_heel_back"], d["collar_wall"], d["quarter_wall"]
    yf, xc, x1 = d["heel_flat_half"], d["heel_corner_x"], d["collar_x1"]
    zt = d["instep_height"]
    out = [
        _box("sole", xb, d["fore_x1"], -d["sole_half_width"], d["sole_half_width"], 0.0, hs),
        _box("footbed", xb + tw, x1, -(r - tq), r - tq, hs, d["footbed_z"]),
        _box("heel_counter", xb, xb + tw, -yf, yf, hs, d["heel_top"]),
        _box("quarter0", xc, x1, r - tq, r, hs, d["quarter_top"]),
        _box("quarter1", xc, x1, -r, -(r - tq), hs, d["quarter_top"]),
        _box("throat", x1, d["upper_x1"], -r, r, hs, zt),
        {"name": "fore", "type": "box", "pos": ((d["upper_x1"] + d["fore_x1"]) / 2, 0.0, d["fore_height"] / 2),
         "size": ((d["fore_x1"] - d["upper_x1"]) / 2, d["fore_half_width"], d["fore_height"] / 2)},
        {"name": "toe", "type": "cylinder", "pos": (d["fore_x1"], 0.0, 2 * fr + tz / 2), "size": (d["toe_radius"], tz / 2)},
    ]
    # the rounded heel: two corner walls from the flat back face to the quarters (outer faces on the outline)
    zc0, zc1 = hs, 0.5 * (d["heel_top"] + d["quarter_top"])
    for i, sy in enumerate((1.0, -1.0)):
        a, b = np.array([xb, sy * yf]), np.array([xc, sy * r])
        t = (b - a) / np.linalg.norm(b - a)
        n_in = np.array([t[1], -t[0]]) * sy                    # toward the shoe's inside
        c = 0.5 * (a + b) + n_in * tq / 2
        yaw = math.atan2(t[1], t[0])
        out.append({"name": f"heel_corner{i}", "type": "box", "pos": (float(c[0]), float(c[1]), (zc0 + zc1) / 2),
                    "size": (float(np.linalg.norm(b - a)) / 2, tq / 2, (zc1 - zc0) / 2),
                    "quat": (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))})
    rt = d["toe_radius"] - 0.006
    for i, ang in enumerate((30.0, -30.0)):
        out.append({"name": f"toe_foot{i}", "type": "sphere", "size": (fr,),
                    "pos": (d["fore_x1"] + rt * math.cos(math.radians(ang)), rt * math.sin(math.radians(ang)), fr)})
    return out


def shoe_aabb(d: dict) -> tuple[list[float], list[float]]:
    lo = [d["x_heel_back"], -max(d["fore_half_width"], d["toe_radius"], d["upper_radius"]), 0.0]
    hi = [d["x_toe_tip"], max(d["fore_half_width"], d["toe_radius"], d["upper_radius"]), max(d["instep_height"], d["shaft_height"])]
    if d["shaft_height"] > 0.0:
        lo[1], hi[1] = min(lo[1], -d["shaft_radius"]), max(hi[1], d["shaft_radius"])
        lo[0] = min(lo[0], d["shaft_x"] - d["shaft_radius"])
    return lo, hi


@register("shoe")
def build_shoe(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = shoe_dims(params)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    common = f'{PROP_CONTACT} {SHOE_BITS} group="0" rgba="{fv(d["rgba"])}"'
    geoms = []
    for c in shoe_colliders(d):
        where = f'fromto="{fv(c["fromto"])}"' if "fromto" in c else f'pos="{fv(c["pos"])}"'
        if "quat" in c:
            where += f' quat="{fv(c["quat"])}"'
        geoms.append(f'<geom name="{name}_{c["name"]}" type="{c["type"]}" size="{fv(c["size"])}" {where} mass="0" {common}/>')
    m = d["mass"]
    L, W, H = d["length"], 2 * d["fore_half_width"], d["instep_height"]
    I = (m * (W ** 2 + H ** 2) / 12, m * (L ** 2 + H ** 2) / 12, m * (L ** 2 + W ** 2) / 12)   # a solid box (descriptive)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="{fv((d["com_x"], 0.0, d["com_z"]))}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n</body>")
    lo, hi = shoe_aabb(d)
    const = {"entity": name, "kind": "boot" if d["shaft_height"] > 0 else "shoe", "up_axis": [0, 0, 1], "toe_axis": [1, 0, 0],
             "length": round(d["length"], 6), "x_heel_back": d["x_heel_back"], "x_toe_tip": d["x_toe_tip"],
             "width_ball": 2 * d["fore_half_width"], "width_upper": 2 * d["upper_radius"],
             "instep_height": round(d["instep_height"], 6),
             "upper": {"origin": [0.0, 0.0, d["upper_z"]], "axis": [1.0, 0.0, 0.0], "radius": d["upper_radius"],
                       "length": d["upper_x1"]},
             "com": [d["com_x"], 0.0, d["com_z"]], "mass": m, "aabb": [lo, hi],
             "colliders": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items() if k != "name"}
                           for c in shoe_colliders(d) if c["type"] != "sphere"]}
    if d.get("collar"):
        xb, tw, r, tq = d["x_heel_back"], d["collar_wall"], d["upper_radius"], d["quarter_wall"]
        const["collar"] = {"x0": xb + tw, "x1": d["collar_x1"], "half_width": r - tq, "floor_z": d["footbed_z"],
                           "depth": d["heel_top"] - d["footbed_z"], "quarter_top": d["quarter_top"]}
        const["heel_counter"] = {"x_out": xb, "x_in": xb + tw, "thickness": tw, "half_width": d["heel_flat_half"],
                                 "z_top": d["heel_top"], "z_bottom": d["sole_height"]}
    if d["shaft_height"] > 0.0:
        const["shaft"] = {"centre": [d["shaft_x"], 0.0, 0.0], "radius": d["shaft_radius"], "z0": d["shaft_z0"],
                          "z1": d["shaft_height"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})


RACK_DEFAULTS: dict[str, Any] = {"width": 0.36, "depth": 0.32, "height": 0.05, "board": 0.015,
                                 "rgba": (0.55, 0.55, 0.52, 1.0)}
FURNITURE_CONTACT = 'condim="3" friction="1.0 0.005 0.0001"'


@register("shoe_rack")
def build_shoe_rack(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**RACK_DEFAULTS, **(params or {})}
    w, dep, h, t = float(p["width"]), float(p["depth"]), float(p["height"]), float(p["board"])
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)     # centre of the front edge, on the table
    rgba = fv(p["rgba"])
    g = [f'<geom name="{name}_board" type="box" pos="{fv((0.0, dep / 2, h - t / 2))}" size="{fv((w / 2, dep / 2, t / 2))}" '
         f'rgba="{rgba}" {FURNITURE_CONTACT}/>']
    for k, sx in enumerate((-1, 1)):
        g.append(f'<geom name="{name}_side{k}" type="box" pos="{fv((sx * (w / 2 - t / 2), dep / 2, (h - t) / 2))}" '
                 f'size="{fv((t / 2, dep / 2, (h - t) / 2))}" rgba="{rgba}" {FURNITURE_CONTACT}/>')
    xml = f'<body name="{name}" pos="{fv(pos)}">' + "".join(g) + "</body>"
    x0, y0 = float(pos[0]), float(pos[1])
    poly = [[x0 - w / 2, y0], [x0 + w / 2, y0], [x0 + w / 2, y0 + dep], [x0 - w / 2, y0 + dep]]
    const = {"entity": name, "z_top": float(pos[2]) + h, "polygon": poly, "front_y": y0, "back_y": y0 + dep,
             "board": t, "geoms": [f"{name}_board", f"{name}_side0", f"{name}_side1"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={"_top": {name: const}})
