"""Rigid props: `a4_static` (a fixed fixture made of primitive parts) and `a4_hinged` (a fixed
or free base with one hinged part: a lid, a flap, a lever, a clip jaw), for the rigid parts of several tasks (caddy,
hooks, rails, racks, couch, trash can, litter box, toaster, bag clip).

`a4_static`
    - {name: caddy, type: a4_static, pos: [x, y, z], yaw_deg: 0,
       params: {kind: sink_caddy, parts: [{name: floor, type: box, size: [hx, hy, hz], pos: [x, y, z]}, ...],
                regions: {interior: {box: [[x0, y0, z0], [x1, y1, z1]]}, ...}, rgba: [...]}}
  One static body (no joint) fixed to the world at `pos` (the item's own origin, world frame; `on_table` puts the
  origin on the table top) turned by yaw. Every part is a visible, colliding geom (box / cylinder / capsule / sphere;
  MuJoCo half-sizes; pos and quat in the item frame), with the furniture contact parameters (condim 3, friction 1.0,
  contype 1 / conaffinity 1, as the table): no hidden colliders. `regions` are named boxes in the item frame, written
  to the constants in world coordinates (axis-aligned bounds of the turned box) for the rubric. Logged entity
  `<name>`. Every dimension is the task's (task.yaml comments and source/feasibility.md give the sources).

`a4_hinged`
    params: {kind, base: {free: false, mass, parts: [...]}, hinge: {axis: [0, 1, 0], pos: [...], range_deg: [lo, hi],
             stiffness (N m / rad), springref_deg, damping (N m s), frictionloss (N m), armature},
             part: {mass, parts: [...]}, regions: {...}}
  A base (static, or a free body with `base.free: true` and its mass) and one child body on a hinge (the lid / flap /
  jaw) with a linear spring (spring reference springref_deg), damping and dry friction: an object-internal joint, the
  object's own mechanism (no hook, no glue). Props' contact parameters on free / moving parts (condim 4, friction
  1 0.01 0.001, solref 0.004 1, solimp 0.95 0.99 0.001, contype 16 / conaffinity 17). Logged entities `<name>` (base)
  and `<name>_part`; extra/<name>_q (hinge angle, rad, 0 = the closed pose as built); constants: kind, joint, range,
  closed_q 0, stiffness, regions (world, at the closed pose), parts [<name>_part].
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"'
PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
        'contype="16" conaffinity="17"')


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _yawq(yaw_deg: float) -> np.ndarray:
    a = np.radians(float(yaw_deg)) / 2
    return np.array([np.cos(a), 0, 0, np.sin(a)])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


def _geoms(prefix: str, parts: list[dict], contact: str, default_rgba, mass_total: float | None = None) -> str:
    out = []
    vols = []
    for p in parts:
        s = [float(x) for x in p["size"]]
        t = p.get("type", "box")
        if t == "box":
            vols.append(8 * s[0] * s[1] * s[2])
        elif t == "cylinder":
            vols.append(2 * np.pi * s[0] ** 2 * s[1])
        elif t == "capsule":
            vols.append(2 * np.pi * s[0] ** 2 * s[1] + 4 / 3 * np.pi * s[0] ** 3)
        elif t == "sphere":
            vols.append(4 / 3 * np.pi * s[0] ** 3)
        else:
            raise ValueError(f"a4 props: unsupported geom type {t!r}")
    for k, p in enumerate(parts):
        t = p.get("type", "box")
        nm = f'{prefix}_{p.get("name", k)}'
        q = f' quat="{_f(*p["quat"])}"' if "quat" in p else ""
        m = f' mass="{mass_total * vols[k] / max(sum(vols), 1e-12):.6g}"' if mass_total is not None else ""
        out.append(f'<geom name="{nm}" type="{t}" size="{_f(*p["size"])}" pos="{_f(*p.get("pos", [0, 0, 0]))}"{q}{m} '
                   f'{p.get("contact", contact)} rgba="{_f(*p.get("rgba", default_rgba))}"/>')   # opt-in: per-part contact attributes (default: the builder's)
    return "\n  ".join(out)


def _regions_world(regions: dict, origin, q) -> dict:
    out = {}
    for key, r in (regions or {}).items():
        lo, hi = (np.asarray(v, float) for v in r["box"])
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        w = np.array([np.asarray(origin) + _rot(q, c) for c in corners])
        out[key] = {"box_world": [w.min(0).tolist(), w.max(0).tolist()], "box_local": [lo.tolist(), hi.tolist()],
                    **{k: v for k, v in r.items() if k != "box"}}
    return out


def _origin(ctx: BuildContext) -> np.ndarray:
    return np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)


def _quat(ctx: BuildContext, params: dict) -> np.ndarray:
    if ctx.quat is not None:
        return np.asarray(ctx.quat, float)
    return _yawq(params.get("yaw_deg", 0.0))


@register("a4_static")
def build_a4_static(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    o, q = _origin(ctx), _quat(ctx, params)
    rgba = params.get("rgba", [0.75, 0.75, 0.78, 1.0])
    xml = (f'<body name="{name}" pos="{_f(*o)}" quat="{_f(*q)}">\n  '
           + _geoms(name, params["parts"], FURN.replace('contype="1"', 'contype="1025"') if params.get("adhesive_substrate")
                    else FURN, rgba) + "\n</body>")
    # opt-in (fridge_note): params.adhesive_substrate true adds contype bit 1024 so an object's declared
    # adhesive patch (a19_note.py: contype 0 / conaffinity 1024) meets this item and nothing else does; default unchanged
    const = {"entity": name, "kind": params.get("kind", "static"), "origin": o.tolist(), "quat": q.tolist(),
             "regions": _regions_world(params.get("regions", {}), o, q),
             "parts_local": params["parts"], "parts": []}
    if "constants" in params:
        const.update(params["constants"])
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={name: const})


class HingeHook(Hook):
    def __init__(self, name: str, joint: str):
        self.name, self.joint = name, joint

    def bind(self, model, data) -> None:
        import mujoco
        self.adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_q": float(data.qpos[self.adr])}


@register("a4_hinged")
def build_a4_hinged(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    o, q = _origin(ctx), _quat(ctx, params)
    base, part, h = params["base"], params["part"], params["hinge"]
    free = bool(base.get("free", False))
    bcontact = PROP if free else FURN
    rng = [np.radians(float(v)) for v in h.get("range_deg", [0.0, 90.0])]
    jn = f"{name}_hinge"
    joint = (f'<joint name="{jn}" type="hinge" axis="{_f(*h.get("axis", [0, 1, 0]))}" range="{_f(*rng)}" '
             f'limited="true" stiffness="{float(h.get("stiffness", 0.0)):.6g}" '
             f'springref="{np.radians(float(h.get("springref_deg", 0.0))):.6g}" damping="{float(h.get("damping", 0.0)):.6g}" '
             f'frictionloss="{float(h.get("frictionloss", 0.0)):.6g}" armature="{float(h.get("armature", 0.0)):.6g}"'
             # opt-in: a stiff joint stop, e.g. chip_bag_clip's jaw stop at the folded film's thickness
             + "".join(f' {k}="{_f(*h[k])}"' for k in ("solreflimit", "solimplimit") if k in h) + '/>')
    pgeoms = _geoms(f"{name}_part", part["parts"], PROP, part.get("rgba", [0.6, 0.6, 0.65, 1.0]),
                    float(part["mass"]))
    bgeoms = _geoms(name, base["parts"], bcontact, base.get("rgba", [0.7, 0.7, 0.72, 1.0]),
                    float(base["mass"]) if free else None)
    child = (f'<body name="{name}_part" pos="{_f(*h.get("pos", [0, 0, 0]))}">\n    {joint}\n    {pgeoms}\n  </body>')
    fj = f'<freejoint name="{name}_free"/>\n  ' if free else ""
    xml = f'<body name="{name}" pos="{_f(*o)}" quat="{_f(*q)}">\n  {fj}{bgeoms}\n  {child}\n</body>'
    const = {"entity": name, "kind": params.get("kind", "hinged"), "origin": o.tolist(), "quat": q.tolist(),
             "free": free, "joint": jn, "range": rng, "closed_q": 0.0,
             "stiffness": float(h.get("stiffness", 0.0)), "springref": np.radians(float(h.get("springref_deg", 0.0))),
             "hinge_pos_local": list(h.get("pos", [0, 0, 0])), "hinge_axis_local": list(h.get("axis", [0, 1, 0])),
             "regions": _regions_world(params.get("regions", {}), o, q), "parts": [f"{name}_part"],
             "mass": float(base.get("mass", 0.0)) + float(part["mass"]) if free else float(part["mass"])}
    if "constants" in params:
        const.update(params["constants"])
    out = ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_part": [f"{name}_part"]},
                      constants={name: const}, hooks=[HingeHook(name, jn)])
    if free:
        out.object_frames = {name: name}
    return out
