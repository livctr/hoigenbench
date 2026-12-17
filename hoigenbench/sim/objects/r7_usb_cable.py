"""`usb_c_cable`: a charging cable's USB-C plug with its cord, for tasks/phone_charger (ADL-021) and
tasks/laptop_charger (ADL-098). Replaces their scene.pending_objects plan (a2b_devices.PLUG / plug_const), so the
logged plug's frame and constants are the ones the rubrics and fakes already read.

* `<name>` (the logged object, e.g. `plug`): a free body. Frame = the metal shell's tip centre, local z = the
  insertion direction (out of the tip), local x = the shell's 8.25 mm width, local y = its 2.40 mm thickness. Overmold
  12.4 x 6.5 x 22 mm behind an 8.25 x 2.40 x 6.65 mm shell (a2b_devices.PLUG: USB Type-C spec shell / mated depth
  [U], overmold estimate [E]); 6 g (estimate [E]). The shell's contact is metal (mu 0.3, priority 2 [E]) so it slides
  in a receptacle like metal on metal; the overmold is the props' default (mu 1, a rubbery TPE grip).
* `<cable_name>` (default `cable`): the cord, a 1D flexcomp (inextensible-edge limp string:
  the cord model that runs under the body's implicitfast + CG + noslip solver on MuJoCo 4.0.1;
  as a29_hair_dryer's cord). Vertex 0 is pinned at `far_end` (world; the table's back edge: the cable's continuation
  over the edge down to the wall outlet is not modelled, the pin stands in for it); its last vertex is joined to the
  plug's back face by an OBJECT-INTERNAL equality connect `<name>_cordplug` (the cord is molded into the overmold: one
  product, as the hair dryer's cord). Radius 1.75 mm (3.5 mm cable, PLUG),
  ~20 g/m (USB-C cables ~15-25 g/m [E]), friction 0.6 (TPE jacket on wood [E]), 20 mm segments (a limp cord on a
  table: no wrap needs finer). Self-collision off. Nothing ties the plug or the cord to the device, the table or the
  body. MODEL LIMIT (A26 cord_probe): light vertices let a pulled cord stretch; nothing here pulls it hard.
  The flex and its entity share the name, so contacts with it log as entity `<cable_name>` (contacts.py).
* Rest shape: the cord leaves the plug's back along -z (local), lies on the table and runs to `far_end` as one smooth
  curve whose arc length is the cord's (a29_hair_dryer.cord_path: a sideways bulge solved by bisection, sign
  `cord_side`), so the plug can be lifted and carried to the port with slack.

Pose: scene item `pos` = the shell tip's world position (lying flat: z = table + half the overmold's 6.5 mm),
`yaw_deg` = the tip direction about world z (0 = +x). Lying flat means local z -> horizontal along yaw, local x
horizontal, local y up (tasks/phone_charger/fakes.py plug_rest_pose).

Params: length (cord modelled, m), diameter, far_end [x, y] or [x, y, z] (z default: on the table), seg, mass,
friction, cord_side (+1 / -1), cable_name. Logging: extra/<cable_name>_verts (a4_flex.VertsHook).
Opt-in (defaults bit-identical): shell_mu (the shell's metal friction, default 0.3); anchor "brick" (default
"pin" = vertex 0 pinned to the world, which the audit rejects as an object coupled to the world with no declared
mounting): vertex 0 pinned in a free charger brick `<cable_name>_brick` (brick_size 42 x 42 x 29 mm, brick_mass 60 g:
a 20 W USB-C adapter, estimates [E]) lying behind far_end, which is then where the cord leaves the brick's front face;
the brick body joins the `<cable_name>` entity and the constants' parts (the audit groups it and the cord with the plug).
"""
from __future__ import annotations

import numpy as np

from .a29_hair_dryer import cord_path, resample
from .a2b_devices import PLUG, plug_const
from .a4_flex import VertsHook
from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, quat_mul, quat_to_mat

OVER_CON = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
            'conaffinity="17"')
SHELL_CON = ('condim="4" friction="{mu} 0.005 0.0001" priority="2" solref="0.004 1" solimp="{si}" contype="16" '
             'conaffinity="17"')
CORD_EDGE = 'equality="true" solref="0.004 1" solimp="0.99 0.999 0.001"'
CORD_CON = 'condim="3" solref="0.004 1" solimp="0.99 0.999 0.001" priority="1" contype="16" conaffinity="1"'

DEFAULTS = {"length": 0.75, "diameter": 0.0035, "far_end": [0.35, 0.78], "seg": 0.02, "mass_per_m": 0.020,
            "friction": 0.6, "cord_side": 1.0, "cable_name": "cable", "shell_solimp": "0.95 0.99 0.001",
            "shell_mu": 0.3, "anchor": "pin", "brick_size": [0.042, 0.042, 0.029], "brick_mass": 0.060}


def _yawq(deg: float) -> np.ndarray:
    a = np.radians(float(deg)) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def flat_quat(yaw_deg: float) -> np.ndarray:
    """local z -> world +x, local x -> world +y, local y -> world +z, then yaw about world z (fakes.plug_rest_pose)."""
    q0 = np.array([0.5, 0.5, 0.5, 0.5])                        # columns x->+y, y->+z, z->+x
    return quat_mul(_yawq(yaw_deg), q0)


@register("usb_c_cable")
def build_usb_c_cable(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    om, sh = PLUG["overmold"], PLUG["shell"]
    zt = float(ctx.table_top_z if ctx.table_top_z is not None else 0.74)
    tip = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat) if ctx.quat is not None else np.array([1.0, 0, 0, 0])
    yaw = float(p.get("yaw_deg", np.degrees(2 * np.arctan2(q[3], q[0]))))
    qp = flat_quat(yaw)
    Rp = quat_to_mat(qp)
    R = float(p["diameter"]) / 2
    back = -(sh[2] + om[2])                                     # overmold back face (local z)
    anchor_l = np.array([0.0, 0.0, back - R - 0.0005])
    Pend = tip + Rp @ anchor_l
    fe = list(p["far_end"])
    A = np.array([fe[0], fe[1], fe[2] if len(fe) > 2 else zt + R + 0.0005])
    z_lay = zt + R + 0.0005
    u = np.array([0.0, -1.0, 0.0])                              # the cord leaves the far end toward the room
    n_out = Rp @ np.array([0.0, 0.0, -1.0])                     # the plug's back direction
    L = float(p["length"])
    n = int(round(L / float(p["seg"]))) + 1
    pts = resample(cord_path(A, u, Pend, n_out, z_lay, L, float(p["cord_side"])), n)
    cab = str(p["cable_name"])
    el = " ".join(f"{i} {i + 1}" for i in range(n - 1))
    mass = float(p["mass_per_m"]) * L
    brick = str(p["anchor"]) == "brick"
    if brick:                                                   # vertex 0 pinned in a charger brick (below)
        bs = np.asarray(p["brick_size"], float)
        bc = np.array([A[0], A[1] + bs[1] / 2 + R + 0.0005, zt + bs[2] / 2])
        pts_par = pts - bc                                      # flexcomp points are in the parent (brick) frame
    else:
        pts_par = pts
    flex = (f'<flexcomp name="{cab}" type="direct" dim="1" point="{" ".join(f"{v:.6f}" for v in pts_par.ravel())}" '
            f'element="{el}" radius="{f(R)}" mass="{f(mass)}" rgba="0.92 0.92 0.92 1"><edge {CORD_EDGE}/>'
            f'<contact {CORD_CON} friction="{f(p["friction"])} 0.005 0.0001" selfcollide="none"/><pin id="0"/>'
            f'</flexcomp>')
    m_sh, m_om = 0.001, PLUG["mass"] - 0.001
    body = (f'<body name="{name}" pos="{fv(tip)}" quat="{fv(qp)}"><freejoint name="{name}_free"/>'
            f'<geom name="{name}_shell" type="box" pos="0 0 {f(-sh[2] / 2)}" size="{fv((sh[0] / 2, sh[1] / 2, sh[2] / 2))}" '
            f'mass="{f(m_sh)}" {SHELL_CON.format(si=p["shell_solimp"], mu=f(p["shell_mu"]))} rgba="0.75 0.75 0.78 1"/>'
            f'<geom name="{name}_overmold" type="box" pos="0 0 {f(-sh[2] - om[2] / 2)}" '
            f'size="{fv((om[0] / 2, om[1] / 2, om[2] / 2))}" mass="{f(m_om)}" {OVER_CON} rgba="0.95 0.95 0.95 1"/>'
            f'</body>')
    if brick:
        body += (f'<body name="{cab}_brick" pos="{fv(bc)}"><freejoint name="{cab}_brick_free"/>'
                 f'<geom name="{cab}_brick_g" type="box" size="{fv(bs / 2)}" mass="{f(p["brick_mass"])}" {OVER_CON} '
                 f'rgba="0.97 0.97 0.97 1"/>{flex}</body>')
    else:
        body += flex
    last = f"{cab}_{n - 1}"
    equality = f'<connect name="{name}_cordplug" body1="{name}" body2="{last}" anchor="{fv(anchor_l)}" solref="0.004 1"/>'
    contact = f'<exclude body1="{name}" body2="{last}"/>'
    c = plug_const()
    c.update({"entity": name, "pending": None, "built_by": "usb_c_cable (r7_usb_cable.py)",
              "parts": [name, cab] if brick else [name],
              "cable": {"flex": cab, "entity": cab, "nodes": n, "length_modelled": L, "diameter": 2 * R,
                        "mass": mass, "far_end": A.tolist(), "plug_vertex": n - 1, "extra_key": f"{cab}_verts",
                        "anchor_local": anchor_l.tolist(),
                        "coupling": f"equality connect {name}_cordplug (molded-in cord, object-internal); vertex 0 "
                                    "pinned at far_end (the cable's run over the table's back edge, not modelled)"
                                    if not brick else "equality connect {}_cordplug (molded-in cord, object-internal); "
                                    "vertex 0 pinned in the charger brick {}_brick (a free body on the table; the "
                                    "brick's own run to the wall outlet is not modelled)".format(name, cab),
                        **({"brick": {"body": f"{cab}_brick", "size": bs.tolist(), "mass": float(p["brick_mass"]),
                                      "centre": bc.tolist()}} if brick else {})},
              "shell_mu": float(p["shell_mu"])})
    return ObjectParts(name=name, worldbody=body, equality=equality, contact=contact,
                       entities={name: [name], cab: [f"{cab}_brick"] if brick else []}, object_frames={name: name}, constants={name: c},
                       hooks=[VertsHook(cab)])
