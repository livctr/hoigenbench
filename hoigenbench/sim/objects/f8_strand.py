"""Cuttable strands on the shared stress-driven fracture law (2026-11-21).

`_f7_fracture.FractureHook` (the ONE cutting mechanism) applied to a thin strand (a leaf stalk, later floss).

**Strand lattice.** A strand is a chain of rigid bead cells (spheres of the strand's radius at `pitch`) in ONE
kinematic tree with its support. Each interface between two beads has four ligaments on a ring (radius LIG_RING x
r), so the bond resists bending as well as pull and shear, and each ligament has its fiber: a capsule along the
strand, one pitch long and centred on the interface, out to the strand's radius. The strand has two contact surfaces:
the BEADS meet the body, the table and furniture only; the FIBERS meet declared blades only (the hook's rule). So a
blade that closes anywhere on the strand bears on the fibers of the nearest interface, from any side; a fiber fails
only when that blade's contact pressure along its cutting direction, F / (w_e x delta), exceeds the strand's sourced
strength (the hook's criterion, unchanged). When the four fibers of an interface have failed the strand has parted
THERE: the cut snaps to the nearest lattice plane (at most pitch / 2 from the blade), and the blade, not the author,
picks which one. A blade then passes between the two pieces (it never meets beads). Other props do not meet beads
(a known limit: a stalk can pass through the pot or the scissors' handles); leaf blades are ordinary prop geoms.
(v1 had necks between beads for the blade to enter: a blade that landed on a bead stalled.)

Builders:
  * `f8_leafy_plant`: plant_care's `plant_pot` plus leaves on cuttable stalks (trim_leaves). Logged objects
    `leaf_<k>` (frame at the node on the stem, x along the stalk: the last bead and the leaf blade).
  * `f8_scissors`: a4_props' `a4_hinged` whose blade geoms also meet fibers; `strand_blades(name, ...)` gives the two
    Blade declarations.

Constants (chosen unless marked): see the names below; the stalk's strength is the builder's `sigma` param.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ._f7_fracture import K_REF, OMEGA_MAX, ZETA, Blade, FractureHook, Interface, bond_stiffness
from .a4_props import build_a4_hinged
from .base import BuildContext, ObjectParts, register
from .plant_care import build_plant_pot

FIBER_BIT = 32          # as f7_cuttable: blade geoms (contype) and fibers (conaffinity) only
LIG_RING = 0.62         # chosen: ligament ring radius / strand radius (4 ligaments at +-y, +-z)
FIBER_R_FRAC = 0.38     # chosen: fiber radius / strand radius (ring + fiber radius = the strand's radius)
EDGE_WIDTH = 2.0e-4     # m, chosen: bearing width of a household scissor edge (blunter than a knife's 1e-4, f7_cuttable)
CELL = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" conaffinity="17"'
# beads: the strand's contact surface for the body, the table and furniture (their contype bit 1) ONLY; blades and
# other props do not meet beads (a blade meets the strand's fibers instead)
BEAD = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="0" conaffinity="1"'
FIBER_MU = 0.6          # chosen: blade-on-stalk friction (keeps the strand from squirting out of closing jaws)
SIGMA_STALK = 7.0e6     # Pa: dry wheat straw, double-shear strength 6.81-7.12 MPa: the stand-in for a dead leaf stalk
KAPPA_STALK = 2.0e10    # N/m^3, chosen (numerical bond stiffness; not in the criterion): a dead leaf sags < 5 deg


def _fv(v) -> str:
    return " ".join(f"{float(x):.7g}" for x in np.ravel(v))


def _quat_x_to(az: float, el: float) -> np.ndarray:
    """wxyz of the frame whose x axis points along azimuth az (about world z, 0 = +x) raised by el; y stays level."""
    qz = np.array([math.cos(az / 2), 0, 0, math.sin(az / 2)])
    qy = np.array([math.cos(-el / 2), 0, math.sin(-el / 2), 0])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = qy
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def strand_chain(prefix: str, tip: str, parent: str, pos, quat, *, length: float, radius: float, n_cells: int,
                 density: float, sigma: float, kappa: float, tip_geoms: str = "", rgba=(0.45, 0.35, 0.15, 1.0),
                 fiber_solref: float = 0.01, lig_ring: float = LIG_RING, fiber_r_frac: float = FIBER_R_FRAC,
                 bead_aff: int = 1):
    """A strand of `n_cells` beads along +x of the frame (pos, quat) in body `parent`. Bodies: <prefix>_root (fixed
    to the parent, same frame), <prefix>_c0 .. c<n-2>, and `tip` (the last bead + tip_geoms); every body frame is the
    strand frame (origin at the root end). Interface k is at s = k * pitch (k = 0: at the root).
    `fiber_solref`: the fiber contacts' time constant (s; >= 2 x the task's sim_dt): a light tool (scissors, ~36 g)
    sinks F / (m_eff / solref^2) into a fiber before the cutting force builds, so the task's numerics must keep that
    under the fiber's radius (0.01 at dt 2 ms lets small scissors pass THROUGH the fibers without cutting).
    Opt-ins (floss; defaults = trim_leaves' strand): `lig_ring` (ring radius / r: a LIMP strand takes a small
    ring, so the bending stiffness Kr = K (lig_ring r)^2 and its numerical armature Kr / OMEGA_MAX^2 stay small while
    the pull stiffness K stays high), `fiber_r_frac` (fiber radius / r), `bead_aff` (the beads' conaffinity: 1 | 64
    lets a dispenser's hidden feed duct, contype 64, guide them).
    Returns (xml, interfaces, bodies, info)."""
    pitch = length / n_cells
    r = radius
    neck = pitch - 2 * r
    rr, fr = lig_ring * r, fiber_r_frac * r
    m_cell = density * math.pi * r * r * pitch
    area = np.full(4, math.pi * r * r / 4)
    ring = np.array([(0, rr, 0), (0, -rr, 0), (0, 0, rr), (0, 0, -rr)], float)
    col = _fv(rgba)
    names = [f"{prefix}_c{i}" for i in range(n_cells - 1)] + [tip]
    ifs: list[Interface] = []
    body_xml = []
    for k in range(n_cells):
        s = k * pitch
        anchor = np.array([s, 0.0, 0.0])
        pts = ring + anchor
        K, Kr = bond_stiffness(area, pts, anchor, kappa)
        a_s, a_b = K / OMEGA_MAX ** 2, Kr / OMEGA_MAX ** 2
        d_s, d_b = 2 * ZETA * math.sqrt(K * a_s), 2 * ZETA * math.sqrt(Kr * a_b)
        jn = [f"{names[k]}_s{ax}" for ax in "xyz"]
        jb = f"{names[k]}_b"
        joints = "".join(f'<joint name="{j}" type="slide" axis="{axv}" pos="{_fv(anchor)}" stiffness="{K_REF}" '
                         f'armature="{a_s:.6g}" damping="{d_s:.6g}"/>' for j, axv in zip(jn, ("1 0 0", "0 1 0", "0 0 1")))
        joints += (f'<joint name="{jb}" type="ball" pos="{_fv(anchor)}" stiffness="{K_REF}" armature="{a_b:.6g}" '
                   f'damping="{d_b:.6g}"/>')
        fib = [f"{names[k]}_f{i}" for i in range(4)]
        # the fibers of interface k sit on its PARENT body (the root for k = 0, else bead k - 1)
        fibers = "".join(
            f'<geom name="{g}" type="capsule" size="{fr:.6g} {pitch / 2 - fr - 0.0001:.6g}" pos="{_fv(p)}" '
            f'quat="0.70710678 0 0.70710678 0" mass="0" contype="0" conaffinity="{FIBER_BIT}" condim="3" priority="2" '
            f'friction="{FIBER_MU} 0.005 0.0001" solref="{fiber_solref:.6g} 1" solimp="0.95 0.99 0.001" group="0" rgba="{col}"/>' for g, p in zip(fib, pts))
        bead_cls = BEAD if bead_aff == 1 else BEAD.replace('conaffinity="1"', f'conaffinity="{int(bead_aff)}"')
        bead = (f'<geom name="{names[k]}_bead" type="sphere" size="{r:.6g}" pos="{_fv([s + pitch / 2, 0, 0])}" '
                f'mass="{m_cell:.6g}" {bead_cls} group="0" rgba="{col}"/>')
        body_xml.append((joints, bead, fibers))
        ifs.append(Interface(key=names[k], parent=f"{prefix}_root" if k == 0 else names[k - 1], child=names[k],
                             slides=jn, ball=jb, anchor=anchor.tolist(), normal_axis=0, pts=pts, area=area,
                             sigma=np.full(4, float(sigma)), fibers=fib))
    inner = ""
    for k in range(n_cells - 1, -1, -1):
        joints, bead, _ = body_xml[k]
        nxt_fib = body_xml[k + 1][2] if k + 1 < n_cells else ""
        extra = tip_geoms if k == n_cells - 1 else ""
        inner = f'<body name="{names[k]}">{joints}{bead}{nxt_fib}{extra}{inner}</body>'
    xml = f'<body name="{prefix}_root" pos="{_fv(pos)}" quat="{_fv(quat)}">{body_xml[0][2]}{inner}</body>'
    info = {"pitch": pitch, "neck": neck, "cell_mass": m_cell, "interface_s": [k * pitch for k in range(n_cells)],
            "K_N_m": float(kappa * area.sum()), "n_cells": n_cells}
    return xml, ifs, [f"{prefix}_root"] + names, info


def strand_blades(name: str, c: dict, edge_width: float = EDGE_WIDTH) -> list[Blade]:
    """The two blades of an f8_scissors `name` (constants c['blade']: r_min, r_max, edge_y)."""
    b = c["blade"]
    e = float(b.get("edge_y", 0.0))
    return [Blade(body=name, geoms=[f"{name}_blade"], p0=[b["r_min"], e, 0.001], p1=[b["r_max"], e, 0.001],
                  cut_dir=[0, 1, 0], edge_width=edge_width),
            Blade(body=f"{name}_part", geoms=[f"{name}_part_blade"], p0=[b["r_min"], -e, 0.003],
                  p1=[b["r_max"], -e, 0.003], cut_dir=[0, -1, 0], edge_width=edge_width)]


@register("f8_scissors")
def build_f8_scissors(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """a4_hinged (same params) whose two `blade` geoms also carry the fiber bit (they meet cuttables' fibers)."""
    out = build_a4_hinged(name, params, ctx)
    for g in (f"{name}_blade", f"{name}_part_blade"):
        mt = re.search(rf'<geom name="{re.escape(g)}"[^>]*/>', out.worldbody)
        if mt is None:
            raise ValueError(f"f8_scissors: no geom {g} (base and part need a part named 'blade')")
        out.worldbody = out.worldbody.replace(mt.group(0), mt.group(0).replace('contype="16"', f'contype="{16 | FIBER_BIT}"'))
    out.constants[name]["builder"] = "f8_scissors"
    return out


@register("f8_leafy_plant")
def build_f8_leafy_plant(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """plant_pot (params `pot`) + leaves on cuttable stalks. params: n_leaves, dead (indices), node_z0, node_dz,
    azimuth0_deg, azimuth_step_deg, petiole {length, radius, elevation_deg {healthy, dead}}, blade {length, width,
    thickness, droop_deg {healthy, dead}}, mass_kg {healthy, dead}, n_cells, sigma, kappa, density, fiber_solref, blades (a list of
    {scissors: <object name>, blade: {r_min, r_max, edge_y}, edge_width})."""
    p = params
    out = build_plant_pot(name, dict(p.get("pot") or {}), ctx)
    stem = out.constants[name]["stem"]
    pet, bl = p["petiole"], p["blade"]
    L, r = float(pet["length"]), float(pet["radius"])
    n_cells = int(p.get("n_cells", 7))
    sigma, kappa = float(p.get("sigma", SIGMA_STALK)), float(p.get("kappa", KAPPA_STALK))
    dens = float(p.get("density", 900.0))
    dead = set(int(i) for i in p.get("dead", []))
    hx, hy, hz = float(bl["length"]) / 2, float(bl["width"]) / 2, float(bl.get("thickness", 0.0012)) / 2
    xml, ifs, leaves, ents, roots = "", [], {}, {}, []
    for k in range(int(p["n_leaves"])):
        is_dead = k in dead
        key = "dead" if is_dead else "healthy"
        az = math.radians(float(p["azimuth0_deg"]) + k * float(p["azimuth_step_deg"]))
        el = math.radians(float(pet["elevation_deg"][key]))
        droop = math.radians(float(bl["droop_deg"][key]))
        node = np.array([stem["radius"] * math.cos(az), stem["radius"] * math.sin(az), float(p["node_z0"]) + k * float(p["node_dz"])])
        quat = _quat_x_to(az, el)
        lf = f"leaf_{k}"
        m_leaf = float(p["mass_kg"][key])
        rgba = (0.50, 0.38, 0.14, 1.0) if is_dead else (0.18, 0.50, 0.20, 1.0)
        tip = (f'<geom name="{lf}_blade" type="box" size="{_fv([hx, hy, hz])}" '
               f'pos="{_fv([L + hx * math.cos(droop), 0, -hx * math.sin(droop)])}" '
               f'quat="{_fv([math.cos(droop / 2), 0, math.sin(droop / 2), 0])}" mass="{m_leaf:.6g}" {CELL} group="0" '
               f'rgba="{_fv(rgba)}"/>')
        x, i_, bodies, info = strand_chain(lf, lf, name, node, quat, length=L, radius=r, n_cells=n_cells, density=dens,
                                           sigma=sigma, kappa=kappa, tip_geoms=tip, rgba=rgba,
                                           fiber_solref=float(p.get("fiber_solref", 0.01)))
        xml += x
        ifs += i_
        ents[lf] = bodies[1:]
        roots.append(bodies[0])
        leaves[lf] = {"entity": lf, "kind": "leaf", "dead": is_dead, "petiole_len": L, "petiole_r": r,
                      "node_local": node.tolist(), "dir_local": [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
                      "mass": m_leaf + info["cell_mass"] * n_cells, "parts": bodies[1:], "plant": name,
                      "interface_s": info["interface_s"], "blade_half": [hx, hy, hz]}
    i = out.worldbody.rindex("</body>")
    out.worldbody = out.worldbody[:i] + xml + out.worldbody[i:]
    blades: list[Blade] = []
    for b in p.get("blades") or []:
        blades += strand_blades(str(b["scissors"]), {"blade": b["blade"]}, float(b.get("edge_width", EDGE_WIDTH)))
    delta = 2 * LIG_RING * r                         # ligament pitch: the ring's diameter
    hook = FractureHook(name, ifs, blades, kappa=kappa, delta=delta)
    out.hooks = list(out.hooks) + [hook]
    out.entities[name] = list(out.entities[name]) + roots       # the fixed root frames (they carry the first fibers)
    out.entities.update(ents)
    out.object_frames.update({lf: lf for lf in leaves})
    out.constants.update(leaves)
    c: dict[str, Any] = out.constants[name]
    c["builder"] = "f8_leafy_plant"
    c["leaves"] = sorted(leaves)
    c["fracture"] = {
        "model": "bonded strand lattice, blade-pressure criterion (hoigenbench/sim/objects/_f7_fracture.py, f8_strand.py)",
        "n_cells": n_cells, "pitch": L / n_cells, "neck": L / n_cells - 2 * r, "cell_bodies": roots + [b for v in ents.values() for b in v],
        "interfaces": [i_.key for i_ in ifs], "n_ligaments": [4] * len(ifs), "lig_pitch": delta,
        "sigma_stalk_Pa": sigma, "kappa_N_m3": kappa,
        "blades": [{"body": b.body, "geoms": list(b.geoms), "edge_width": b.edge_width} for b in blades],
        "log_keys": [f"{name}_cut_intact", f"{name}_cut_sep", f"{name}_cut_p", f"{name}_cut_F"]
                    + [f"{name}_cut_if{k}" for k in range(len(ifs))],
        "labels": {"sigma_stalk": "sourced: dry wheat straw double-shear strength 6.81-7.12 MPa (stand-in for a dead leaf "
                                  "stalk)", "edge_width": "chosen",
                   "kappa": "chosen (numerical; not in the criterion)", "pitch": "chosen"}}
    return out
