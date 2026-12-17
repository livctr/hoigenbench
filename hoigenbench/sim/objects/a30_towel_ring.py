"""`a30_towel_ring`: a wall-mounted towel ring that hangs from a pin at its top and can swing out from the wall
(2026-11-15; ADL-038 "Hang a hand towel on the towel ring", task tasks/hang_hand_towel).

Geometry (task.yaml `pos` = the ring's CENTRE in world coordinates; the ring hangs in the plane x = pos.x, parallel to
a wall whose face is the plane x = `wall_x`, facing -x like a2_wall's `wall_panel`):
  * ring: a torus of `outer_d` 152 mm with an 8 mm rod (`rod_d`), modelled as `n_seg` 24 capsules on the rod's centre
    circle (radius (outer_d - rod_d) / 2 = 72 mm). Inner radius 68 mm. Moen Y2086-class 6 in ring (source:
    Moen spec sheet, 6 in ring, 2-3/8 in projection, V); the rod diameter is an estimate.
  * pin: a hinge at the ring's top (local (0, 0, 72 mm)) about the world y axis (along the wall), so the ring's bottom
    swings toward or away from the wall; range +-`swing_deg` (30 deg, a chosen fixture value). The wall stops a
    swing toward it after ~16 deg (the rod's wall side is `wall_x - pos.x - rod_d / 2` = 41 mm from the face).
  * post: a static 12 mm rod from the wall face to the pin plus a 50 mm escutcheon disc on the wall (visual and
    contact; excluded from contact with the ring, which it holds at the pin).
  `seg_type: cylinder` (opt-in, 2026-11-24): the segments are CYLINDERS, which a flex collides with by its
  triangles (a capsule meets a flex only at its vertices and a towel falls through the rod). Default capsule.
  Mass: a solid brass rod (8500 kg/m^3, estimate) on the 72 mm circle: 0.19 kg (derived from the estimated rod).
  Pin damping 0.005 N m s and friction loss 0.002 N m (chosen: a loose pin; the ring settles in < 1 s after a swing and
  hangs plumb).
  Contact like a rigid prop (a2_wall PROP: condim 4, friction 1, contype 16 / conaffinity 17): cloth_graded has
  priority 1, so cloth on the ring uses the cloth's 0.3 (chosen there); skin on the ring uses the skin's values.

Logged: object frame `<name>` = the ring body (origin the ring centre, local x = the ring's axis, normal to the wall,
pointing into it); extra `<name>_q` = the swing angle (rad, + = the bottom swings away from the wall).
Constants: kind "towel_ring", entity, centre, pivot, inner_r, outer_d, rod_d, axis_local [1, 0, 0], wall_x,
wall_entity, swing_range, mass, refs. Entities: `<name>` (the ring), `<name>_post` (the static post).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
        'conaffinity="17" group="0"')
DEFAULTS: dict[str, Any] = {
    "outer_d": 0.152, "rod_d": 0.008, "n_seg": 24, "seg_type": "capsule", "wall_x": 0.60, "swing_deg": 30.0, "rho": 8500.0,
    "damping": 0.005, "frictionloss": 0.002, "armature": 1e-4, "post_d": 0.012, "escutcheon_d": 0.050,
    "escutcheon_t": 0.008, "wall_entity": "wall", "rgba": (0.78, 0.78, 0.80, 1.0),
}


class RingHook(Hook):
    def __init__(self, name: str):
        self.name = name

    def bind(self, model, data) -> None:
        import mujoco
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_pin")
        self.qa = int(model.jnt_qposadr[j]) if j >= 0 else None        # swing_deg 0: a rigid ring, no pin joint

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_q": float(data.qpos[self.qa]) if self.qa is not None else 0.0}


@register("a30_towel_ring")
def build_towel_ring(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    c = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    rr = float(p["rod_d"]) / 2
    Rc = float(p["outer_d"]) / 2 - rr                     # rod centre circle
    n = int(p["n_seg"])
    seg_len = 2 * Rc * math.sin(math.pi / n)
    rod_vol = 2 * math.pi * Rc * math.pi * rr * rr
    m_seg = float(p["rho"]) * rod_vol / n
    geoms = []
    for k in range(n):                                     # capsules on the circle in the local y-z plane
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p0 = (0.0, Rc * math.sin(a0), -Rc * math.cos(a0))
        p1 = (0.0, Rc * math.sin(a1), -Rc * math.cos(a1))
        if p["seg_type"] == "cylinder":                    # extend each segment so the 24-gon's outer corners close
            e = rr * math.tan(math.pi / n) / seg_len
            p0, p1 = (tuple(np.array(p0) + e * (np.array(p0) - np.array(p1))),
                      tuple(np.array(p1) + e * (np.array(p1) - np.array(p0))))
        geoms.append(f'<geom name="{name}_g{k}" type="{p["seg_type"]}" fromto="{fv(p0)} {fv(p1)}" size="{f(rr)}" '
                     f'mass="{m_seg:.6g}" {PROP} rgba="{fv(p["rgba"])}"/>')
    sw = float(p["swing_deg"])        # degrees; the scene compiles angles in RADIANS (CA8 2026-11-21: was written raw)
    pivot = c + np.array([0.0, 0.0, Rc])
    wx = float(p["wall_x"])
    joint = (f'  <joint name="{name}_pin" type="hinge" pos="0 0 {f(Rc)}" axis="0 1 0" range="{-math.radians(sw):.6g} {math.radians(sw):.6g}" '
             f'damping="{p["damping"]:g}" frictionloss="{p["frictionloss"]:g}" armature="{p["armature"]:g}"/>\n'
             if sw > 0 else "")
    ring = f'<body name="{name}" pos="{fv(c)}">\n' + joint + "  " + "\n  ".join(geoms) + "\n</body>"
    # post: from the wall face to just past the pin, at the pin's height; escutcheon on the wall
    pr, er, et = float(p["post_d"]) / 2, float(p["escutcheon_d"]) / 2, float(p["escutcheon_t"])
    post = (f'<body name="{name}_post" pos="{fv(pivot)}">\n'
            f'  <geom name="{name}_post_rod" type="capsule" fromto="0 0 {f(rr + pr)} {f(wx - c[0])} 0 {f(rr + pr)}" '
            f'size="{f(pr)}" {PROP} rgba="{fv(p["rgba"])}"/>\n'
            f'  <geom name="{name}_post_disc" type="cylinder" pos="{f(wx - c[0] - et / 2)} 0 {f(rr + pr)}" '
            f'zaxis="1 0 0" size="{f(er)} {f(et / 2)}" {PROP} rgba="{fv(p["rgba"])}"/>\n</body>')
    contact = f'<exclude body1="{name}" body2="{name}_post"/>'
    const = {name: {
        "entity": name, "kind": "towel_ring", "builder": "a30_towel_ring", "centre": [float(x) for x in c],
        "pivot": [float(x) for x in pivot], "inner_r": Rc - rr, "outer_d": float(p["outer_d"]),
        "rod_d": float(p["rod_d"]), "rod_centre_r": Rc, "axis_local": [1.0, 0.0, 0.0], "wall_x": wx,
        "wall_entity": p["wall_entity"], "swing_range_rad": [-math.radians(sw), math.radians(sw)],
        "swing_sign": "+ = the bottom swings away from the wall (toward -x)", "mass": m_seg * n,
        "joint": f"{name}_pin", "post_entity": f"{name}_post",
        "refs": {"outer_d": "Moen Y2086-class 6 in towel ring (V)",
                 "rod_d": "estimate", "swing_deg": "chosen", "rho": "brass, estimate",
                 "damping": "chosen", "frictionloss": "chosen"}}}
    return ObjectParts(name=name, worldbody=ring + "\n" + post, contact=contact,
                       entities={name: [name], f"{name}_post": [f"{name}_post"]}, object_frames={name: name},
                       constants=const, hooks=[RingHook(name)])
