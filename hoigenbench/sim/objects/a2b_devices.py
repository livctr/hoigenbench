"""`phone_port` and `laptop_hinged`: a smartphone with a USB-C receptacle cavity and a laptop with a friction lid hinge
and a USB-C port (ADL-021 "Plug a phone into its charger", tasks/phone_charger; ADL-098 "Open a
laptop and plug in its charger", tasks/laptop_charger). Both are rigid and build on MuJoCo 3.14; the charging cable
and its plug are PENDING (planned 1D flexcomp cord, MuJoCo >= 4.0.1); the
plan for the plug is `PLUG` below (the fakes graft it), so the port's constants and the plug's agree.

phone_port (free body; task.yaml `on_table` puts its bottom face on the table; frame = bottom-face centre, z up,
  local y along the length with the PORT at the -y end)
  * iPhone 15: 147.6 x 71.6 x 7.80 mm, 171 g (Apple Tech Specs, support.apple.com 111831; catalog `phone`) [V];
  * USB-C receptacle at the bottom edge's centre, mid-thickness. The USB Type-C spec's receptacle opening is
    8.34 x 2.56 mm and the plug's tongue / shell 8.25 x 2.40 mm (USB Type-C Cable and Connector Specification
    Rel. 2.x, receptacle / plug interface drawings) [U: secondary sources]; a 0.05-0.1 mm fit is below what finger
    contacts in this engine resolve (tasks/adl_triage.csv ADL-021 flag), so the cavity is LOOSER: 9.45 x 3.6 mm
    (0.6 mm clearance per side, chosen) and 7.0 mm deep (the plug's 6.65 mm insertion depth + 0.35 mm) with a
    1 mm x 45 deg lead-in chamfer at the mouth (chosen; real receptacles have a small entry chamfer);
  * a slab built from boxes around the cavity; contact like the other props (condim 4, stiff solref).
  Constants: kind "phone_port", entity, mass, aabb, port {centre_local (mouth centre), axis_local (into the phone),
  width, height, depth, chamfer, plug_depth_full}.

laptop_hinged (base free on the table + lid on a hinge about the base's back edge; frame = base bottom-face centre,
  z up, local -y = the front edge toward the user)
  * MacBook Air 13 in (M2): 304.1 x 215 x 11.3 mm closed, 1.24 kg (Apple Tech Specs) [V]; base 6.5 mm + lid 4.8 mm
    thick and lid 0.45 kg of the total (estimate) [E];
  * hinge: range 0-135 deg (estimate: 13 in clamshells stop at ~130-135 deg) [E]; friction 0.55 N m (estimate: it
    must hold the lid against its own gravity moment, 0.45 kg x 9.81 x 0.107 m = 0.47 N m at 90 deg, and stay below the
    base's tipping moment for a one-hand opening, (1.24 - 0.45) x 9.81 x 0.1075 = 0.83 N m) [E]; damping 0.02 N m s
    [E]. The lid overhangs the base's front edge by 3 mm so a fingertip can lift it from below (estimate: real
    clamshells have a notch or an overhang there);
  * USB-C port in the middle of the base's LEFT side, mid-thickness of the base (MacBook ports sit ~25 mm from the back:
    the middle is a simplification): the same cavity as the phone's (9.45 x 3.6 x 7.0 mm with a 1 mm lead-in)
    [chosen, as phone_port].
  Logged: extra/<name>_lid_q (rad, 0 = closed). Object frames: <name> (base), <name>_lid (lid).
  Constants: kind "laptop", entity, lid {entity, joint, range, frictionloss, length, width, thickness, mass,
  front_edge_local (closed)}, port {...}, aabb.

PLUG (pending, the planned cord's end; the fakes graft it as object `plug`): a USB-C cable plug, overmold 12.4 x 6.5 x
  22 mm (estimate; typical overmolds 12-13 x 6-7 mm) with the 8.25 x 2.40 mm metal shell 6.65 mm long in front
  (USB Type-C spec, mated depth) [U]; 6 g (estimate) [E]; plug frame = the shell's tip centre, local z = the
  insertion direction (out of the shell's tip), x along the shell's 8.25 mm width. The cable: 1.0 m, 3.5 mm diameter
  (estimate) [E], its far end at the wall (outlet off the table) - a 1D flexcomp limp string under the body's solver
  (X: 3.5 ms/step for a 61-node 60 cm cord next to the body).
  Retention once seated (planned): USB-C's extraction force 8-20 N, insertion 5-20 N (USB Type-C spec, mechanical
  tests) [U: secondary sources]; the planned port hook is a detent at full depth.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
        'conaffinity="17" group="0"')

PHONE = {"length": 0.1476, "width": 0.0716, "height": 0.0078, "mass": 0.171,
         "port_w": 0.00945, "port_h": 0.0036, "port_depth": 0.0070, "chamfer": 0.001,
         "rgba": (0.12, 0.12, 0.14, 1.0), "rgba_screen": (0.05, 0.07, 0.10, 1.0)}
LAPTOP = {"width": 0.3041, "depth": 0.215, "base_h": 0.0065, "lid_h": 0.0048, "mass": 1.24, "lid_mass": 0.45,
          "range_deg": 135.0, "frictionloss": 0.55, "damping": 0.02, "lip": 0.003,
          "port_w": 0.00945, "port_h": 0.0036, "port_depth": 0.0070, "chamfer": 0.001, "port_from_back": 0.025,
          "rgba": (0.72, 0.73, 0.75, 1.0)}
PLUG = {"overmold": [0.0124, 0.0065, 0.022], "shell": [0.00825, 0.0024, 0.00665], "mass": 0.006,
        "cable_length": 1.0, "cable_diameter": 0.0035, "extract_N": [8.0, 20.0], "insert_N": [5.0, 20.0],
        "pending": "1D flexcomp cord, MuJoCo >= 4.0.1"}


def _box(name, c, h, mass=None, rgba=None, extra=PROP, quat=None):
    m = f' mass="{f(mass)}"' if mass is not None else ""
    r = f' rgba="{fv(rgba)}"' if rgba is not None else ""
    q = f' quat="{fv(quat)}"' if quat is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}"{q}{m}{r} {extra}/>'


def _qx(a):
    return np.array([math.cos(a / 2), math.sin(a / 2), 0.0, 0.0])


def _qy(a):
    return np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])


def _qz(a):
    return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def slab_with_port(name, W, L, H, z0, pw, ph, depth, chamfer, rgba, mass, side="-y", lead_cut=False):
    """Boxes making a W (x) x L (y) x H slab whose bottom is at z0, with a pw x ph cavity `depth` deep into the middle
    of its `side` face (-y: the cavity runs along +y; -x: along +x), mid-thickness, and a 45 deg lead-in of `chamfer`
    at the mouth (four thin plates). Mass split by volume. Returns (geoms, port centre_local, port axis_local).
    lead_cut (opt-in; default off = the original boxes, bit-identical): the default lead-in has two
    faults (found on a plug rig): (1) each plate is 2 s long and 2 t thick at 45 deg, centred s/2 in, so
    it sticks (s + t)/sqrt2 - s/2 = 0.43 mm OUT of the mouth face and a plug's overmold lands on it 0.43 mm before the
    shell is home (seat 6.22 of 6.65 mm); (2) the two width-side plates are mirrored (their quats are swapped), so they
    narrow the mouth to +-4.3 mm and slope the wrong way: a shell 0.8 mm off sideways stops on them. lead_cut builds a
    real chamfer: the face strips are cut back by `chamfer` over the first `chamfer` of depth (front boxes), and each
    plate's inner face runs from (depth 0, edge + chamfer) to (depth chamfer, edge) with every side sloping inward,
    the plates widened by `chamfer` to close the corners; nothing sticks out of the mouth plane."""
    zc = z0 + H / 2
    if side == "-y":
        # main body behind the cavity, then the strip around it: left / right of the cavity, above / below it
        parts = [((0, depth / 2, zc), (W / 2, L / 2 - depth / 2, H / 2)),
                 ((-(W / 4 + pw / 4), -L / 2 + depth / 2, zc), ((W / 2 - pw / 2) / 2, depth / 2, H / 2)),
                 (((W / 4 + pw / 4), -L / 2 + depth / 2, zc), ((W / 2 - pw / 2) / 2, depth / 2, H / 2)),
                 ((0, -L / 2 + depth / 2, zc + ph / 2 + (H / 2 - ph / 2) / 2), (pw / 2, depth / 2, (H / 2 - ph / 2) / 2)),
                 ((0, -L / 2 + depth / 2, zc - ph / 2 - (H / 2 - ph / 2) / 2), (pw / 2, depth / 2, (H / 2 - ph / 2) / 2))]
        mouth, axis = np.array([0, -L / 2, zc]), np.array([0, 1.0, 0])
    elif side == "-x":
        parts = [((depth / 2, 0, zc), (W / 2 - depth / 2, L / 2, H / 2))]
        y0 = 0.0
        parts += [((-W / 2 + depth / 2, -(L / 4 + pw / 4), zc), (depth / 2, (L / 2 - pw / 2) / 2, H / 2)),
                  ((-W / 2 + depth / 2, (L / 4 + pw / 4), zc), (depth / 2, (L / 2 - pw / 2) / 2, H / 2)),
                  ((-W / 2 + depth / 2, y0, zc + ph / 2 + (H / 2 - ph / 2) / 2), (depth / 2, pw / 2, (H / 2 - ph / 2) / 2)),
                  ((-W / 2 + depth / 2, y0, zc - ph / 2 - (H / 2 - ph / 2) / 2), (depth / 2, pw / 2, (H / 2 - ph / 2) / 2))]
        mouth, axis = np.array([-W / 2, 0, zc]), np.array([1.0, 0, 0])
    else:
        raise ValueError(side)
    vols = [8 * h[0] * h[1] * h[2] for _, h in parts]
    V = sum(vols)
    g = [_box(f"{name}_{k}", c, h, mass * v / V, rgba) for k, ((c, h), v) in enumerate(zip(parts, vols))]
    # lead-in: four thin plates at 45 deg just inside the mouth, massless (visual + guiding contact)
    t = 0.0004
    s = chamfer / math.sqrt(2)
    if lead_cut:
        return _lead_cut(name, g, parts, W, L, H, zc, pw, ph, depth, chamfer, rgba, mass, side, mouth, axis, t, s)
    if side == "-y":
        c0 = mouth + axis * (s / 2)
        g += [_box(f"{name}_lead_t", c0 + [0, 0, ph / 2 + s / 2], (pw / 2, s, t), 0.0, rgba, quat=_qx(-math.pi / 4)),
              _box(f"{name}_lead_b", c0 - [0, 0, ph / 2 + s / 2], (pw / 2, s, t), 0.0, rgba, quat=_qx(math.pi / 4)),
              _box(f"{name}_lead_l", c0 - [pw / 2 + s / 2, 0, 0], (t, s, ph / 2), 0.0, rgba, quat=_qz(math.pi / 4)),
              _box(f"{name}_lead_r", c0 + [pw / 2 + s / 2, 0, 0], (t, s, ph / 2), 0.0, rgba, quat=_qz(-math.pi / 4))]
    else:
        c0 = mouth + axis * (s / 2)
        g += [_box(f"{name}_lead_t", c0 + [0, 0, ph / 2 + s / 2], (s, pw / 2, t), 0.0, rgba, quat=_qy(math.pi / 4)),
              _box(f"{name}_lead_b", c0 - [0, 0, ph / 2 + s / 2], (s, pw / 2, t), 0.0, rgba, quat=_qy(-math.pi / 4)),
              _box(f"{name}_lead_l", c0 - [0, pw / 2 + s / 2, 0], (s, t, ph / 2), 0.0, rgba, quat=_qz(-math.pi / 4)),
              _box(f"{name}_lead_r", c0 + [0, pw / 2 + s / 2, 0], (s, t, ph / 2), 0.0, rgba, quat=_qz(math.pi / 4))]
    return g, mouth, axis


def _lead_cut(name, g, parts, W, L, H, zc, pw, ph, depth, c, rgba, mass, side, mouth, axis, t, s):
    """slab_with_port(lead_cut=True): the strips split at depth c (rear boxes as before from c; front boxes cut back by c
    at the cavity's edge), then the four chamfer plates (see slab_with_port)."""
    E = W / 2 if side == "-y" else L / 2                    # lateral half extent of the face

    def xyz(a, l, v):                                       # (axial from the mouth, lateral, vertical) -> body frame
        return (l, -L / 2 + a, zc + v) if side == "-y" else (-W / 2 + a, l, zc + v)

    def hxyz(ha, hl, hv):
        return (hl, ha, hv) if side == "-y" else (ha, hl, hv)

    def box(a0, a1, l0, l1, v0, v1):
        return (xyz((a0 + a1) / 2, (l0 + l1) / 2, (v0 + v1) / 2), hxyz((a1 - a0) / 2, (l1 - l0) / 2, (v1 - v0) / 2))

    hp, hh = pw / 2, ph / 2
    pts = [parts[0],
           box(c, depth, -E, -hp, -H / 2, H / 2), box(c, depth, hp, E, -H / 2, H / 2),
           box(c, depth, -hp, hp, hh, H / 2), box(c, depth, -hp, hp, -H / 2, -hh),
           box(0, c, -E, -hp - c, -H / 2, H / 2), box(0, c, hp + c, E, -H / 2, H / 2),
           box(0, c, -hp - c, hp + c, hh + c, H / 2), box(0, c, -hp - c, hp + c, -H / 2, -hh - c)]
    vols = [8 * h[0] * h[1] * h[2] for _, h in pts]
    V = sum(vols)
    g = [_box(f"{name}_{k}", ctr, h, mass * v / V, rgba) for k, ((ctr, h), v) in enumerate(zip(pts, vols))]
    # plate centre = the inner face's midpoint (depth c/2, edge + c/2) moved t behind it (away from the cavity)
    off = c / 2 + t / math.sqrt(2)
    a_c = off
    if side == "-y":                                        # slope dirs (deeper -> toward the axis) checked on the plug rig
        g += [_box(f"{name}_lead_t", xyz(a_c, 0, hh + off), (hp + c, s, t), 0.0, rgba, quat=_qx(-math.pi / 4)),
              _box(f"{name}_lead_b", xyz(a_c, 0, -hh - off), (hp + c, s, t), 0.0, rgba, quat=_qx(math.pi / 4)),
              _box(f"{name}_lead_l", xyz(a_c, -hp - off, 0), (t, s, hh + c), 0.0, rgba, quat=_qz(-math.pi / 4)),
              _box(f"{name}_lead_r", xyz(a_c, hp + off, 0), (t, s, hh + c), 0.0, rgba, quat=_qz(math.pi / 4))]
    else:
        g += [_box(f"{name}_lead_t", xyz(a_c, 0, hh + off), (s, hp + c, t), 0.0, rgba, quat=_qy(math.pi / 4)),
              _box(f"{name}_lead_b", xyz(a_c, 0, -hh - off), (s, hp + c, t), 0.0, rgba, quat=_qy(-math.pi / 4)),
              _box(f"{name}_lead_l", xyz(a_c, -hp - off, 0), (s, t, hh + c), 0.0, rgba, quat=_qz(math.pi / 4)),
              _box(f"{name}_lead_r", xyz(a_c, hp + off, 0), (s, t, hh + c), 0.0, rgba, quat=_qz(-math.pi / 4))]
    return g, mouth, axis


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if getattr(ctx, "quat", None) is None else np.asarray(ctx.quat, float)
    return pos, quat


# ---- opt-in port retention: params `retention: {...}` (default off = bit-identical scenes) -----------------------------
# Two spring leaves in the receptacle's side walls (USB-C retention acts on the plug's sides: the latches on the plug
# shell's sides and the receptacle's side notches, USB Type-C spec [U]): each an object-internal slide joint (the
# device's own part, like a29_hair_dryer's outlet leaves) whose preloaded spring presses a thin metal leaf on the
# shell's side; its face slopes outward toward the mouth (theta) so the shell's tip spreads the leaves on the way in.
# The ramp ends 4.5 mm in (before the seat), so a seated shell's flat sides ride on the leaves' inner corners: a
# lateral squeeze with no outward push (a ramp under the seated corners walked the plug out on the rig).
# The plug is then held by CONTACT FRICTION alone (two leaves, metal on metal mu 0.3 [E]); no hook, no weld, no
# detent law. Expected forces: insertion ~2 P tan(theta + atan mu) at the ramp, then 2 mu P; withdrawal 2 mu P.
# Targets: USB Type-C spec insertion 5-20 N, extraction 8-20 N [U] (PLUG below); preload P chosen so the rig's
# withdrawal lands in that band (charger rig). MODEL LIMIT (rig sweep):
# under the props' soft contact (solimp 0.95-0.99) a 6 g plug sinks into a 13-14 N leaf instead of spreading it, and
# stiff leaf contacts (0.98-0.999) launch the plug out of the port at dt 2 ms; so the preload is 6 N and the measured
# withdrawal ~3-4 N, below the spec's 8 N but far above any pull the limp cord puts on a seated plug.
RETENTION = {"preload": 6.0, "k": 2000.0, "theta_deg": 13.0, "protrude": 0.0009, "half_len": 0.0021,
             "half_t": 0.0003, "half_h": 0.0009, "depth_at": 0.35, "mu": 0.3, "armature": 0.02, "damping": 5.0,
             "solimp": "0.95 0.99 0.001"}


def port_leaf(name, mouth, axis, up, pw, ph, depth, ret):
    """The two retention leaves (child bodies of the device): returns (xml, constants)."""
    r = {**RETENTION, **(ret if isinstance(ret, dict) else {})}
    a, u = np.asarray(axis, float), np.asarray(up, float)
    w = np.cross(a, u)
    th = math.radians(r["theta_deg"])
    ah, tt, hh = r["half_len"], r["half_t"], r["half_h"]
    c_w = pw / 2 - r["protrude"] + ah * math.sin(th) + tt * math.cos(th)
    hs = np.abs(a) * ah + np.abs(w) * tt + np.abs(u) * hh
    k = float(r["k"])
    con = (f'condim="3" friction="{f(r["mu"])} 0.005 0.0001" priority="3" solref="0.004 1" solimp="{r["solimp"]}" '
           f'contype="16" conaffinity="17"')
    xml = ""
    for sd, sg in (("p", 1.0), ("n", -1.0)):
        c = np.asarray(mouth, float) + a * (r["depth_at"] * depth) + w * (sg * c_w)
        ang = sg * th                                             # +w leaf: +theta about u moves its deep end to -w
        q = np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * u])
        xml += (f'<body name="{name}_leaf{sd}" pos="{fv(c)}">'
                f'<joint name="{name}_leaf{sd}_slide" type="slide" axis="{fv(-sg * w)}" range="-0.002 0" '
                f'limited="true" stiffness="{f(k)}" springref="{f(r["preload"] / k)}" damping="{f(r["damping"])}" '
                f'armature="{f(r["armature"])}" solreflimit="0.004 1" solimplimit="0.99 0.999 0.0001"/>'
                f'<geom name="{name}_leaf{sd}_g" type="box" size="{fv(hs)}" quat="{fv(q)}" mass="0.0005" {con} '
                f'rgba="0.8 0.75 0.6 1"/></body>')
    return xml, {"joints": [f"{name}_leafp_slide", f"{name}_leafn_slide"], "preload_N": r["preload"],
                 "k_N_per_m": k, "theta_deg": r["theta_deg"], "mu": r["mu"], "protrude_m": r["protrude"],
                 "model": "two preloaded spring leaves (side walls) on object-internal slide joints; retention by "
                          "contact friction",
                 "targets": "USB Type-C insertion 5-20 N, extraction 8-20 N [U]"}


@register("phone_port")
def build_phone_port(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**PHONE, **(params or {})}
    pos, quat = _pose(ctx)
    W, L, H = d["width"], d["length"], d["height"]
    g, mouth, axis = slab_with_port(name, W, L, H, 0.0, d["port_w"], d["port_h"], d["port_depth"], d["chamfer"],
                                    d["rgba"], d["mass"], lead_cut=bool(d.get("lead_cut", False)))
    g.append(f'<geom name="{name}_screen" type="box" pos="0 {f(d["port_depth"] / 2)} {f(H + 0.0002)}" '
             f'size="{f(W / 2 - 0.002)} {f(L / 2 - 0.004 - d["port_depth"] / 2)} 0.0002" contype="0" conaffinity="0" '
             f'group="1" mass="0" rgba="{fv(d["rgba_screen"])}"/>')
    leaf, leaf_c = ("", None)
    if d.get("retention"):
        leaf, leaf_c = port_leaf(name, mouth, axis, (0.0, 0.0, 1.0), d["port_w"], d["port_h"], d["port_depth"],
                                 d["retention"])
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n  '
           + "\n  ".join(g) + leaf + "\n</body>")
    const = {name: {"entity": name, "kind": "phone_port", "mass": d["mass"],
                    "aabb": [[-W / 2, -L / 2, 0.0], [W / 2, L / 2, H]], "length": L, "width": W, "height": H,
                    "up_axis": [0, 0, 1],
                    "port": {"centre_local": mouth.round(6).tolist(), "axis_local": axis.tolist(),
                             "width": d["port_w"], "height": d["port_h"], "depth": d["port_depth"],
                             "chamfer": d["chamfer"], "width_axis_local": [1.0, 0.0, 0.0],
                             "plug_depth_full": PLUG["shell"][2]},
                    **({"retention": leaf_c} if leaf_c else {}),
                    "refs": ["Apple iPhone 15 Tech Specs (support.apple.com 111831) [V]",
                             "USB Type-C Cable and Connector Specification (receptacle 8.34 x 2.56 mm, plug 8.25 x 2.40 x "
                             "6.65 mm) [U]"]}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name}, constants=const)


class LidHook(Hook):
    """Logs the lid angle (no forces: the hinge's own frictionloss / damping / limits are the mechanism)."""

    def __init__(self, name):
        self.name = name

    def bind(self, model, data) -> None:
        import mujoco
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_lid_hinge")
        self.qa = int(model.jnt_qposadr[j])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_lid_q": float(data.qpos[self.qa])}


@register("laptop_hinged")
def build_laptop(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**LAPTOP, **(params or {})}
    pos, quat = _pose(ctx)
    W, D, hb, hl = d["width"], d["depth"], d["base_h"], d["lid_h"]
    mb = d["mass"] - d["lid_mass"]
    g, mouth, axis = slab_with_port(f"{name}_base", W, D, hb, 0.0, d["port_w"], d["port_h"], d["port_depth"],
                                    d["chamfer"], d["rgba"], mb, side="-x", lead_cut=bool(d.get("lead_cut", False)))
    ov = d["lip"]
    # lid: hinge on the base's back top edge (y = +D/2, z = hb), axis along -x so that +q lifts the front edge; the
    # lid overhangs the base's front edge by `lip` (3 mm) so a fingertip can lift it from below
    lid_c = (0, -(D + ov) / 2, hl / 2 + 0.0005)
    lid = (f'<body name="{name}_lid" pos="0 {f(D / 2)} {f(hb)}">\n'
           f'    <joint name="{name}_lid_hinge" type="hinge" axis="-1 0 0" range="0 {f(math.radians(d["range_deg"]))}" '
           f'limited="true" frictionloss="{f(d["frictionloss"])}" damping="{f(d["damping"])}" armature="0.002" '
           f'solreflimit="0.005 1"/>\n'
           f'    {_box(f"{name}_lid_slab", lid_c, (W / 2, (D + ov) / 2, hl / 2), d["lid_mass"], d["rgba"])}\n'
           f'  </body>')
    leaf, leaf_c = ("", None)
    if d.get("retention"):
        leaf, leaf_c = port_leaf(f"{name}_base", mouth, axis, (0.0, 0.0, 1.0), d["port_w"], d["port_h"],
                                 d["port_depth"], d["retention"])
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n  '
           + "\n  ".join(g) + leaf + "\n  " + lid + "\n</body>")
    const = {name: {"entity": name, "kind": "laptop", "mass": d["mass"], "parts": [f"{name}_lid"],
                    "aabb": [[-W / 2, -D / 2, 0.0], [W / 2, D / 2, hb + hl + 0.0005]],
                    "lid": {"entity": f"{name}_lid", "joint": f"{name}_lid_hinge", "units": "rad",
                            "range": [0.0, math.radians(d["range_deg"])], "q_closed": 0.0,
                            "frictionloss": d["frictionloss"], "damping": d["damping"], "length": D, "width": W,
                            "thickness": hl, "mass": d["lid_mass"],
                            "hinge_local": [0.0, D / 2, hb], "axis_local": [-1.0, 0.0, 0.0],
                            "front_edge_local": [0.0, -D / 2 - ov, hb + hl], "overhang": ov},
                    "port": {"centre_local": mouth.round(6).tolist(), "axis_local": axis.tolist(),
                             "width": d["port_w"], "height": d["port_h"], "depth": d["port_depth"],
                             "chamfer": d["chamfer"], "width_axis_local": [0.0, 1.0, 0.0],
                             "plug_depth_full": PLUG["shell"][2]},
                    **({"retention": leaf_c} if leaf_c else {}),
                    "refs": ["Apple MacBook Air 13 in (M2) Tech Specs: 304.1 x 215 x 11.3 mm, 1.24 kg [V]",
                             "hinge friction / lid split: estimates (docstring)"]}}
    ents = {name: [name], f"{name}_lid": [f"{name}_lid"]}
    return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames={name: name, f"{name}_lid": f"{name}_lid"},
                       constants=const, hooks=[LidHook(name)])


def plug_const() -> dict:
    """Constants of the PLANNED plug (the fakes graft it as object `plug`)."""
    om, sh = PLUG["overmold"], PLUG["shell"]
    return {"entity": "plug", "kind": "usb_c_plug", "mass": PLUG["mass"], "pending": PLUG["pending"],
            "aabb": [[-om[0] / 2, -om[1] / 2, -(sh[2] + om[2])], [om[0] / 2, om[1] / 2, 0.0]],
            "shell": sh, "overmold": om, "tip_local": [0.0, 0.0, 0.0], "axis_local": [0.0, 0.0, 1.0],
            "width_axis_local": [1.0, 0.0, 0.0], "cable": {"length": PLUG["cable_length"],
                                                           "diameter": PLUG["cable_diameter"]},
            "extract_N": PLUG["extract_N"], "insert_N": PLUG["insert_N"]}
