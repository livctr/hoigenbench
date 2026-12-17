"""`m9_dish_wand`: a sponge dish wand (a foam sponge head on a rigid handle). 2026-11-26
(wash_mug v7). New file; scene.py discovers it; no existing builder changes.

Why: the coarse 3D-flex sponge (a4_sponge, 8-node trilinear) cannot dent under a fingertip, so the healthy body cannot
hold it as a tool (edges 57-124 mm for 114, coverage 0-8 %). A wand gives the hand a rigid handle.

One free body `<name>` (handle + neck) with a jointless child body `<name>_head` (the foam head, its own entity, so a
rubric can tell head contacts from handle contacts; pattern of a24_brush_set). Object frame `<name>`: origin at the
centre of the head's free end face (the tip), z along the wand from the tip to the handle's end. Standing head down,
z is up and `pos` is the tip on its support.

Numbers (V = seen at the source in a retailer listing summary; E = estimate):
  overall length 0.28 m: 11 in (28 cm) glassware / dish sponge wands (Dawn Ultra 11" Puff glassware wand with sponge
      head, Walmart listing 769634532; Scotch-Brite Heavy Duty Dishwand 11.25 in, Target A-16823908) [V, listings].
  handle 0.195 m long: Scotch-Brite dishwand handle length 6.5 in (650-4) to 8.5 in (Scrub Dots heavy duty),
      doitbest listings 616001 / 639622 [V]; radius 10 mm [E: wand handles ~18-25 mm across].
  head: a foam cylinder 45 mm across [V: "sponge cup brush" 18 cm x 4.5 cm, Walmart listing 824817095 family] and
      70 mm long [E: cup / glass sponge heads ~6-9 cm]; it passes the mug's 70 mm mouth with 12 mm to spare.
  mass 0.047 kg: handle 0.032 + neck 0.003 + damp foam head 0.012 [E].
  contact: handle = the props' values (friction 1, condim 4, solimp 0.95 0.99 0.001); head = friction 1.0 (a4_sponge's
      value) with a softer solref 0.01 1 (foam; a24's brush head value). The head is a rigid cylinder with soft contact,
      not a flex: it does not conform (stated in tasks/wash_mug/text.md).
Water: params.water_contact true adds conaffinity bit 2 (particle water meets the wand), as a4_sponge / grasp_object.

Logging: extra/<name>_verts (V x 3, world): material points on the HEAD's surface, n_az x n_st on the side wall (ring
spacing <= 18 mm, as the a4_sponge grid's 18-19 mm) + the two end-face centres. Constants: kind "dish_wand", head
{entity, r, length, centre_local, axis_local}, handle {r, z0, z1}, grasp {frame, centre_local, axis_local, span},
n_verts, verts_local.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._geom import f, fv
from .base import BuildContext, Hook, ObjectParts, register

DEFAULTS: dict[str, Any] = {
    "head_r": 0.0225, "head_len": 0.070, "neck_r": 0.007, "neck_len": 0.015, "handle_r": 0.010, "handle_len": 0.195,
    "m_head": 0.012, "m_neck": 0.003, "m_handle": 0.032, "head_solref": "0.01 1", "head_friction": 1.0,
    "n_az": 8, "n_st": 5, "water_contact": False,
}
PROP = ('condim="4" friction="1 0.01 0.001" solimp="0.95 0.99 0.001" solmix="10" contype="16" conaffinity="17" '
        'group="0"')
HANDLE_RGBA = "0.93 0.93 0.95 1"
FOAM_RGBA = "0.95 0.85 0.25 1"


def verts_local(d: dict) -> np.ndarray:
    """Head surface points in the object frame (tip at the origin, z toward the handle)."""
    r, L = float(d["head_r"]), float(d["head_len"])
    az = np.linspace(0, 2 * np.pi, int(d["n_az"]), endpoint=False)
    zs = np.linspace(0.0, L, int(d["n_st"]))
    P = [[r * math.cos(a), r * math.sin(a), z] for z in zs for a in az]
    P += [[0.0, 0.0, 0.0], [0.0, 0.0, L]]
    return np.array(P)


class WandHook(Hook):
    def __init__(self, name: str, loc: np.ndarray):
        self.name, self.loc = name, np.asarray(loc, float)

    def bind(self, model, data) -> None:
        import mujoco
        self.bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.name)

    def extra(self, model, data) -> dict[str, Any]:
        R = np.asarray(data.xmat[self.bid], float).reshape(3, 3)
        V = np.asarray(data.xpos[self.bid], float) + self.loc @ R.T
        return {f"{self.name}_verts": V.astype(np.float32)}


@register("m9_dish_wand")
def build_m9_dish_wand(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEFAULTS, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    prop = PROP.replace('conaffinity="17"', 'conaffinity="19"') if d.get("water_contact") else PROP
    hr, hl, nl, gr, gl = d["head_r"], d["head_len"], d["neck_len"], d["handle_r"], d["handle_len"]
    z0 = hl + nl                      # handle start (capsule axis start + its radius below)
    z1 = z0 + gl
    head_prop = prop.replace('friction="1 0.01 0.001"', f'friction="{f(d["head_friction"])} 0.01 0.001"') \
        .replace('solimp=', f'solref="{d["head_solref"]}" solimp=')
    hn = f"{name}_head"
    xml = (
        f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}"><freejoint name="{name}_free"/>'
        f'<geom name="{name}_neck" type="cylinder" fromto="0 0 {f(hl)} 0 0 {f(z0)}" size="{f(d["neck_r"])}" '
        f'rgba="{HANDLE_RGBA}" {prop} mass="{f(d["m_neck"])}"/>'
        f'<geom name="{name}_handle" type="capsule" fromto="0 0 {f(z0 + gr)} 0 0 {f(z1 - gr)}" size="{f(gr)}" '
        f'rgba="{HANDLE_RGBA}" {prop} mass="{f(d["m_handle"])}"/>'
        f'<body name="{hn}" pos="0 0 0">'
        f'<geom name="{hn}_foam" type="cylinder" fromto="0 0 0 0 0 {f(hl)}" size="{f(hr)}" rgba="{FOAM_RGBA}" '
        f'{head_prop} mass="{f(d["m_head"])}"/></body>'
        "</body>")
    loc = verts_local(d)
    mass = d["m_head"] + d["m_neck"] + d["m_handle"]
    const = {
        "kind": "dish_wand", "entity": name, "parts": [hn], "mass": mass, "radius": gr, "height": z1,
        "aabb": [[-hr, -hr, 0.0], [hr, hr, z1]], "up_axis": [0, 0, 1],
        "head": {"entity": hn, "r": hr, "length": hl, "centre_local": [0.0, 0.0, hl / 2], "axis_local": [0, 0, 1],
                 "tip_local": [0.0, 0.0, 0.0]},
        "handle": {"r": gr, "z0": z0, "z1": z1},
        "grasp": {"frame": name, "centre_local": [0.0, 0.0, (z0 + z1) / 2], "axis_local": [0, 0, 1],
                  "span": [z0 + gr, z1 - gr], "r": gr,
                  "note": "power grip on the handle; the working end (head) is toward -z of the object frame"},
        "n_verts": int(len(loc)), "verts_local": loc.tolist(), "extra_key": f"{name}_verts",
        "water": "not modelled (no absorption); the head's damp mass is carried throughout",
        "refs": ["11 in sponge wands: Dawn Ultra 11in Puff glassware wand (Walmart 769634532), Scotch-Brite Heavy Duty "
                 "Dishwand 11.25 in (Target A-16823908) [retailer listings, summary seen]",
                 "handle 6.5-8.5 in: Scotch-Brite dishwand listings (doitbest 616001 / 639622)",
                 "head 4.5 cm across: sponge cup brush listing 18 cm x 4.5 cm; head length and masses: estimates"],
    }
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], hn: [hn]}, object_frames={name: name},
                       constants={name: const}, hooks=[WandHook(name, loc)])
