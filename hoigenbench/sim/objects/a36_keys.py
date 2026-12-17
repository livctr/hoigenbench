"""`a36_key_stand` and `a36_key_ring` (for ADL-025 "Pack wallet, keys, and phone into a bag",
tasks/pack_handbag): a desktop key holder with one peg, and a ring of keys that hangs on it. Ordinary contact physics
only: the stand is static (furniture-like), the key ring is one free rigid body that hangs on the peg by contact and
gravity. No joint, equality or hook.

    - {name: hook, type: a36_key_stand, pos: [x, y, 0.74], yaw_deg: 0}            # base on the table top; peg toward -y
    - {name: keys, type: a36_key_ring, pos: [x, y_peg_mid, z_peg - 0.0148]}        # ring hanging on the peg

a36_key_stand (static; `pos` = the base's bottom centre on the table): a base plate 0.10 x 0.07 x 0.01 m, a back board
  0.10 m wide, 0.012 m thick, 0.22 m tall at the base's back edge, and one peg: a horizontal capsule r 3 mm, 35 mm long
  from the board toward -y (the person), its axis `peg_z` = 0.17 m over the base, with an upturned lip (a vertical
  capsule r 2.5 mm, 6 mm tall) at its tip so a hanging ring does not slide off by itself. Desktop key holders are sold
  at ~15-25 cm tall with 1-6 pegs (listings) [U]; sizes here [E]. Constants: kind "key_stand", peg {base_world,
  tip_world, axis_world, r, z}; entity `<name>`.
a36_key_ring (free, one rigid body; origin = the ring's centre; the ring lies in the body's x-z plane, its hole along y):
  a split ring of 12 capsule segments, ring radius 13 mm to the wire's centre, wire r 1.2 mm (a 28 mm split ring [E]);
  two house keys (the catalog house_key's bow + blade, 57 x 23 x 2.2 mm, 6 g each) hanging below it, fanned +-8 deg;
  a plastic fob 30 x 45 x 8 mm, 10 g [E], hanging between them. Total 25 g (the catalog: a ring of 3-5 keys ~20-40 g).
  SIMPLIFICATION (stated in the task text): a real key ring is a chain of rigid parts on a split ring that swing on it;
  here ring, keys and fob are ONE rigid body. The hole is real: the ring must be lifted up and off the peg (over the
  lip) to come free. Constants: kind "key_ring", ring {r, wire_r}, mass, aabb (local); entity `<name>`.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._geom import f, fv
from .base import BuildContext, ObjectParts, register

CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
STAND: dict[str, Any] = {"base": (0.10, 0.07, 0.01), "board": (0.10, 0.012, 0.22), "peg_z": 0.17, "peg_r": 0.003,
                         "peg_len": 0.035, "lip_r": 0.0025, "lip_h": 0.006, "rgba": (0.55, 0.40, 0.28, 1.0),
                         "peg_rgba": (0.7, 0.7, 0.72, 1.0)}
RING: dict[str, Any] = {"r": 0.013, "wire_r": 0.0012, "n_seg": 12, "ring_mass": 0.003, "key_mass": 0.006,
                        "fob_mass": 0.010, "key_len": 0.057, "key_w": 0.023, "key_t": 0.0022, "fob": (0.030, 0.008, 0.045),
                        "rgba": (0.75, 0.72, 0.60, 1.0), "fob_rgba": (0.20, 0.45, 0.80, 1.0)}


def _yawq(deg: float) -> np.ndarray:
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


@register("a36_key_stand")
def build_key_stand(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**STAND, **(params or {})}
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else _yawq(float(p.get("yaw_deg", 0.0)))
    bx, by, bz = p["base"]
    wx, wy, wz = p["board"]
    zp, r, L = float(p["peg_z"]), float(p["peg_r"]), float(p["peg_len"])
    yb = by / 2 - wy                                  # the board's front face (local y)
    rg, pr = p["rgba"], p["peg_rgba"]
    geoms = [
        f'<geom name="{name}_base" type="box" size="{fv((bx / 2, by / 2, bz / 2))}" pos="{fv((0, 0, bz / 2))}" {CONTACT} rgba="{fv(rg)}"/>',
        f'<geom name="{name}_board" type="box" size="{fv((wx / 2, wy / 2, wz / 2))}" pos="{fv((0, by / 2 - wy / 2, wz / 2))}" {CONTACT} rgba="{fv(rg)}"/>',
        f'<geom name="{name}_peg" type="capsule" size="{f(r)}" fromto="{fv((0, yb, zp))} {fv((0, yb - L, zp))}" {CONTACT} rgba="{fv(pr)}"/>',
        f'<geom name="{name}_lip" type="capsule" size="{f(float(p["lip_r"]))}" fromto="{fv((0, yb - L, zp))} '
        f'{fv((0, yb - L, zp + float(p["lip_h"])))}" {CONTACT} rgba="{fv(pr)}"/>',
    ]
    xml = f'<body name="{name}" pos="{fv(o)}" quat="{fv(q)}">\n  ' + "\n  ".join(geoms) + "\n</body>"
    base_w = o + _rot(q, (0, yb, zp))
    tip_w = o + _rot(q, (0, yb - L, zp))
    const = {"entity": name, "kind": "key_stand", "origin": o.tolist(), "quat": q.tolist(),
             "peg": {"base_world": base_w.tolist(), "tip_world": tip_w.tolist(),
                     "axis_world": (_rot(q, (0, -1.0, 0))).tolist(), "r": r, "z": float(base_w[2]),
                     "lip_h": float(p["lip_h"])},
             "refs": ["desktop key holders ~15-25 cm tall, 1-6 pegs (listings) [U]"], "parts": []}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={name: const})


@register("a36_key_ring")
def build_key_ring(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**RING, **(params or {})}
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else _yawq(float(p.get("yaw_deg", 0.0)))
    R, wr, n = float(p["r"]), float(p["wire_r"]), int(p["n_seg"])
    rg, fg = p["rgba"], p["fob_rgba"]
    geoms = []
    for i in range(n):
        a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
        p0 = (R * np.cos(a0), 0.0, R * np.sin(a0))
        p1 = (R * np.cos(a1), 0.0, R * np.sin(a1))
        geoms.append(f'<geom name="{name}_ring{i}" type="capsule" size="{f(wr)}" fromto="{fv(p0)} {fv(p1)}" '
                     f'mass="{f(float(p["ring_mass"]) / n)}" {CONTACT} rgba="{fv(rg)}"/>')
    kl, kw, kt = float(p["key_len"]), float(p["key_w"]), float(p["key_t"])
    for j, (ang, dy) in enumerate(((-8.0, -0.004), (8.0, 0.004))):
        a = np.radians(ang)
        ctr = np.array([np.sin(a) * (R + kl / 2), dy, -np.cos(a) * (R + kl / 2)])
        qk = (np.cos(-a / 2), 0.0, np.sin(-a / 2), 0.0)             # about y: tilt the key's long axis by ang
        geoms.append(f'<geom name="{name}_key{j}" type="box" size="{fv((kw / 2, kt / 2, kl / 2))}" pos="{fv(ctr)}" '
                     f'quat="{fv(qk)}" mass="{f(float(p["key_mass"]))}" {CONTACT} rgba="{fv(rg)}"/>')
    fx, fy, fz = p["fob"]
    geoms.append(f'<geom name="{name}_fob" type="box" size="{fv((fx / 2, fy / 2, fz / 2))}" '
                 f'pos="{fv((0.0, 0.0, -(R + fz / 2)))}" mass="{f(float(p["fob_mass"]))}" {CONTACT} rgba="{fv(fg)}"/>')
    xml = (f'<body name="{name}" pos="{fv(o)}" quat="{fv(q)}">\n  <freejoint name="{name}_free"/>\n  '
           + "\n  ".join(geoms) + "\n</body>")
    m = float(p["ring_mass"]) + 2 * float(p["key_mass"]) + float(p["fob_mass"])
    lo = [-(R + wr + 0.012), -0.006, -(R + kl + 0.002)]
    hi = [R + wr + 0.012, 0.006, R + wr]
    const = {"entity": name, "kind": "key_ring", "ring": {"r": R, "wire_r": wr}, "mass": m, "aabb": [lo, hi],
             "simplification": "ring, keys and fob are one rigid body (a real ring is a chain of parts)",
             "refs": ["catalog house_key: bow + blade 57 x 23 x 2.2 mm, 6 g", "a ring of 3-5 keys ~20-40 g (catalog notes)"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})
