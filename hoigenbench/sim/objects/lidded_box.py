"""`lidded_box`: an open-topped box standing on the table with a lid hinged along its top back edge.

Used by tasks/toys_in_lidded_bin (ADL-073, a lidded toy / storage box) and meant for the other lidded bins
(ADL-055 countertop scrap bin, ADL-051 rice canister). New file; scene.py discovers it (builder
discovery). No existing builder changes.

    - name: toy_box
      type: lidded_box
      on_table: [0.15, 0.06]        # the middle of the box's FRONT face, on the table top
      yaw_deg: 0
      params: {width: 0.40, depth: 0.25, height: 0.20}

Frame (as K's fixtures): origin on the table top under the middle of the box's front face (the face toward the
subject), x to the subject's right, y into the box (away from the subject), z up.

Parts:
  * BOX (static, furniture-like: MOUNT contact bits, collides with the body, the table's props and the lid's contents):
    a floor and four walls of thickness `wall`, open at the top. No joint: it stands still (a 1-2 kg box with toys on a
    table does not slide under the light forces of this task; an assumption, as for the shoe rack).
  * LID (one moving body on a hinge along the box's top back edge, axis -x so that +q lifts the front edge): a slab
    width x depth x `lid_thickness` lying on the walls at q = 0, with a front tab (`tab_width` x `tab_depth`)
    overhanging the front wall for the fingers. The lid's mass is its area x the effective wall thickness x the
    density of polypropylene. Contacts lid-box are removed by MuJoCo's parent-child filter (closed = the joint's lower
    limit at 0, like the fixtures' doors).
  * HINGE: range [0, `max_open_deg`] with stiff end stops; `frictionloss` makes the lid stay where it is left (a lid
    support: toy-chest safety rules require a lid that holds its position over its arc instead of falling shut; ASTM
    F834, U), sized to 1.3x the lid's largest gravity moment (derived); small damping (estimate).
  Nothing acts on the body; the hook (LidHook) only reports the hinge angle (obs extra `<name>_q`, rad).
  The lid support needs the scene's noslip pass (task.yaml physics noslip_iterations >= 10, as every contact-v3 task
  has): without it MuJoCo's soft dry-friction constraint creeps (a lid left at 5 deg fell shut within 2 s); with it the
  lid holds at 5-94 deg for 2 s with 0.0 deg drift (lid rig).

Entities (contact log): `<name>` = the lid, `<name>_box` = the box. Object frame `<name>` = the lid body (origin on
the hinge axis at the box's mid-width; at q = 0 the lid's x / y / z = the box frame's). Constants (constants["objects"]
[name]): kind "lidded_box", entity, box_entity, parts [lid, box] (audit groups), joint {name, type hinge, units rad,
range, q_closed 0, axis_world, pivot_world, frictionloss, damping}, box {pos, quat, outer [w, d, h], wall},
interior {centre_world, half (box frame), quat} (the open volume above the floor, below the rim), lid {size, mass,
tab {centre_local, half}}, open_ref_deg, refs.

Numbers (labels: [V] read on the source, [D] derived, [E] estimate, [C] chosen):
  width 0.40, depth 0.25, height 0.20 m: the seated draft for ADL-073 [C]; a
    lidded storage box of this class (15-30 L) spans ~0.35-0.60 m [E]
  wall 0.006 m (moulded box walls with ribs, as a collider) [E]; lid_thickness 0.010 m (a lid with its rim) [E]
  lid mass = 0.40 x 0.25 m x 3 mm effective wall x 905 kg/m3 (polypropylene 900-910 kg/m3, e.g. LyondellBasell /
    Braskem PP homopolymer datasheets [A]) = 0.27 kg [D]
  tab 0.08 x 0.015 m (a moulded finger lip) [E]
  max_open_deg 95 (the lid opens just past upright to its stop) [C]
  frictionloss = 1.3 x m g (depth / 2) = 1.3 x 0.27 x 9.81 x 0.125 = 0.43 N m [D, from the lid-holds-position rule]
  damping 0.02 N m s/rad [E]
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, quat_to_mat

BOX_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
STOP_SOLREF = "0.005 1"        # stiff end stops (as fixtures.py)
STOP_SOLIMP = "0.95 0.99 0.001"
BOX_RGBA = "0.55 0.72 0.85 1"
LID_RGBA = "0.35 0.55 0.80 1"
RHO_PP = 905.0                 # kg/m3 [A]
G = 9.81

DEFAULTS: dict[str, Any] = {
    "width": 0.40, "depth": 0.25, "height": 0.20, "wall": 0.006,
    "lid_thickness": 0.010, "lid_wall_eff": 0.003, "lid_mass": None,
    "tab_width": 0.08, "tab_depth": 0.015,
    "max_open_deg": 95.0, "hold_factor": 1.3, "frictionloss": None, "damping": 0.02,
}
REFS = ["S's seated draft ADL-073 (box size, chosen)", "PP density 900-910 kg/m3 (datasheets, abstract-level)",
        "ASTM F834 toy chest lid support (unverified)"]


class LidHook(Hook):
    """Reports the lid's hinge angle (obs extra `<name>_q`, rad). Applies no force."""

    def __init__(self, name: str, joint: str):
        self.name, self.joint = name, joint

    def bind(self, model, data) -> None:
        import mujoco
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
        self.qadr = int(model.jnt_qposadr[jid])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_q": float(data.qpos[self.qadr])}


def _box(name, c, h, attrs, rgba, mass=None) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {attrs}{m}/>'


@register("lidded_box")
def build_lidded_box(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEFAULTS, **(params or {})}
    W, D, H, t = float(d["width"]), float(d["depth"]), float(d["height"]), float(d["wall"])
    tl = float(d["lid_thickness"])
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    R0 = quat_to_mat(q0)
    box = [
        _box(f"{name}_box_floor", (0, D / 2, t / 2), (W / 2, D / 2, t / 2), BOX_CONTACT, BOX_RGBA),
        _box(f"{name}_box_front", (0, t / 2, H / 2), (W / 2, t / 2, H / 2), BOX_CONTACT, BOX_RGBA),
        _box(f"{name}_box_back", (0, D - t / 2, H / 2), (W / 2, t / 2, H / 2), BOX_CONTACT, BOX_RGBA),
        _box(f"{name}_box_left", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2 - t, H / 2), BOX_CONTACT, BOX_RGBA),
        _box(f"{name}_box_right", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2 - t, H / 2), BOX_CONTACT, BOX_RGBA),
    ]
    m_lid = float(d["lid_mass"]) if d["lid_mass"] is not None else W * D * float(d["lid_wall_eff"]) * RHO_PP
    tw, tdp = float(d["tab_width"]), float(d["tab_depth"])
    m_tab = m_lid * (tw * tdp) / (W * D)
    fl = float(d["frictionloss"]) if d["frictionloss"] is not None else \
        float(d["hold_factor"]) * (m_lid + m_tab) * G * (D / 2)
    pivot = np.array([0.0, D, H])                          # box frame: the top back edge, mid-width
    axis = np.array([-1.0, 0.0, 0.0])                      # +q lifts the front edge
    jname = f"{name}_hinge"
    rng = (0.0, math.radians(float(d["max_open_deg"])))
    jx = (f'<joint name="{jname}" type="hinge" axis="{fv(axis)}" range="{fv(rng)}" limited="true" '
          f'frictionloss="{f(fl)}" damping="{f(d["damping"])}" solreflimit="{STOP_SOLREF}" solimplimit="{STOP_SOLIMP}"/>')
    lid_geoms = [
        _box(f"{name}_lid_slab", (0, -D / 2, tl / 2), (W / 2, D / 2, tl / 2), PROP_CONTACT, LID_RGBA, mass=m_lid),
        _box(f"{name}_lid_tab", (0, -D - tdp / 2, tl / 2), (tw / 2, tdp / 2, tl / 2), PROP_CONTACT, LID_RGBA,
             mass=m_tab),
    ]
    lid_xml = f'<body name="{name}" pos="{fv(pivot)}">{jx}' + "".join(lid_geoms) + "</body>"
    xml = (f'<body name="{name}_box" pos="{fv(p0)}" quat="{fv(q0)}">\n  ' + "\n  ".join(box) + "\n  " + lid_xml +
           "\n</body>")
    ic_local = np.array([0.0, D / 2, (t + H) / 2])
    ih = [W / 2 - t, D / 2 - t, (H - t) / 2]
    const = {
        "entity": name, "box_entity": f"{name}_box", "kind": "lidded_box", "parts": [name, f"{name}_box"],
        "up_axis": [0, 0, 1],
        "joint": {"name": jname, "type": "hinge", "units": "rad", "range": [float(rng[0]), float(rng[1])],
                  "q_closed": 0.0, "axis_world": [float(x) for x in R0 @ axis],
                  "pivot_world": [float(x) for x in p0 + R0 @ pivot], "frictionloss": float(fl),
                  "damping": float(d["damping"]), "direction": "+q lifts the lid's front edge"},
        "box": {"pos": [float(x) for x in p0], "quat": [float(x) for x in q0], "outer": [W, D, H], "wall": t},
        "interior": {"centre_world": [float(x) for x in p0 + R0 @ ic_local], "half": [float(x) for x in ih],
                     "quat": [float(x) for x in q0]},
        "lid": {"size": [W, D, tl], "mass": float(m_lid + m_tab),
                "tab": {"centre_local": [0.0, -D - tdp / 2, tl / 2], "half": [tw / 2, tdp / 2, tl / 2]}},
        "rim_z_world": float(p0[2] + H),
        "params": {k: v for k, v in d.items()}, "refs": REFS,
    }
    return ObjectParts(name=name, worldbody=xml, entities={f"{name}_box": [f"{name}_box"], name: [name]},
                       object_frames={name: name}, constants={name: const}, hooks=[LidHook(name, jname)])
