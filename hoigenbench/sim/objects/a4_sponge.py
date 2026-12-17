"""`a4_sponge`: a soft kitchen sponge, a MuJoCo 3D flex (tasks/wring_sponge, later wash_mug).

A real deformable, not a rigid stand-in: a `flexcomp type="grid" dim="3"` box of `count` = 7 x 5 x 3 collision
vertices with `dof="trilinear"` (the vertices are interpolated from 8 corner nodes, each a body on 3 slide joints) and
`<edge equality="strain">`, the shape-keeping constraint that runs under body v3's solver (implicitfast + CG + noslip).
Verified on MuJoCo 3.14 (2026-11-14: rests on a table box, no fall-through, 1.7 ms/step
standalone) and on 4.0.1 ("trilinear + strain" stable, "full + edge equality"
collapses, "quadratic" too soft at the same solref). Continuum elasticity (<elasticity young poisson>) is rejected
under implicitfast on both versions, so the stiffness is the strain equality's `solref` time constant, CALIBRATED with
a load-deflection rig (tasks/wring_sponge/source/feasibility.md), not a Young's
modulus. The trilinear field deforms the block as a whole (compression, shear, a bend along its length); it cannot dent
locally under one fingertip. That limit is written in the task's text and feasibility notes.

Numbers (V = number seen at the source, U = unverified):
  size 114 x 72 x 14 mm: the YCB sponge, object 26 (Calli et al. 2015, IEEE RAM 22(3), Table 1; V).
  mass 0.060 kg: the YCB sponge's 6.2 g dry (V) plus ~54 g of water, about half of the ~100 g its 115 cm3 at ~90 %
      porosity can hold (estimate: "soggy", not saturated; cellulose sponges hold ~20-27x their weight, U).
  stiffness: target force at 50 % compression over the full 114 x 72 mm face = 60 N (estimate: the middle of the
      20-100 N range derived from a wet cellulose sponge's ~20-30 kPa modulus, Rey & Vandamme 2013 J Appl Mech
      80:020908 model eq. 40 with phi 0.982, G_S 0.85 MPa; V for the model inputs, the absolute force is an estimate).
      solref timeconst `strain_tc` is set from the rig to meet it (calibrated against that estimate, not against a
      measured sponge).
  contact: friction 1.0 (props' value; under contact v3 the skin's priority 1 decides skin-sponge friction), condim 4,
      solref 0.004 1 / solimp 0.95 0.99 0.001 (props' values: light flex vertices need stiff contact impedance),
      radius 1 mm, no margin / gap (audit rule for flexes), contype 16 / conaffinity 17 (the
      props' bitmasks: meets the body, the furniture and other props), selfcollide none.

Water: NOT modelled (no absorption in MuJoCo). The sponge carries its soggy mass throughout; "wrung out" is scored from
the compression the hand applies over the sink (tasks/wring_sponge/source/rubric.md), stated as a proxy.

Frame and logging. Vertex k = (ix * ny + iy) * nz + iz (z fastest), ix along the length (x), iy along the width (y),
iz through the thickness (z), from the minimum corner (MuJoCo's grid order, checked on 3.14). The node bodies only
translate (slide joints), so no body carries the sponge's orientation: the logged object frame `<name>` is the corner
node `<name>_0_0_0` (position only; its quaternion stays identity) and the rubric reads the shape from the vertices.
Per logged frame the hook writes extra/<name>_verts (V x 3, world, m). Entity `<name>`: the flex is named like the
entity, which is how a flex contact maps to its entity (M's patch to sim/contacts.py; until it is landed on 3.14 flex
contacts were mislogged; landed 2026-11-14). Constants (lengths in the object frame = the corner node, so the rest
box is [0, Lx] x [0, Ly] x [0, Lz] when unrotated): kind "sponge", size, mass, count, n_verts, corners
(8 vertex indices, index = 4 ix + 2 iy + iz over {0, n-1}), faces {"+x": [...], ...} (vertex indices on each face),
rest_volume, strain_tc, calibration.

params: size [Lx, Ly, Lz], mass, count [nx, ny, nz], strain_tc (s), friction, rgba, yaw_deg via the scene's yaw.
`on_table` / `pos` puts the sponge's bottom face on the given point (its centre).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

DEFAULTS = {
    "size": [0.114, 0.072, 0.014],      # V: YCB sponge (Calli 2015 Table 1)
    "mass": 0.060,                      # estimate: 6.2 g dry (V) + ~54 g water
    "count": [7, 5, 3],                 # chosen: ~19 x 18 x 7 mm vertex spacing (collision resolution)
    "strain_tc": 0.0105,                # calibrated on a load-deflection rig (see the task's feasibility)
    "friction": 1.0,                    # chosen (props' value)
    "radius": 0.001,                    # chosen: flex collision radius
    "rgba": [0.95, 0.80, 0.25, 1.0],
}
CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"'
BITS = 'contype="16" conaffinity="17"'


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def sponge_params(params: dict | None) -> dict:
    p = dict(DEFAULTS)
    p.update(params or {})
    p["size"] = [float(x) for x in p["size"]]
    p["count"] = [int(x) for x in p["count"]]
    return p


def vertex_index(ix: int, iy: int, iz: int, count) -> int:
    nx, ny, nz = count
    return (ix * ny + iy) * nz + iz


def grid_local(p: dict) -> np.ndarray:
    """Rest vertex positions in the sponge frame (origin at the bottom-face centre), in MuJoCo's grid order."""
    (Lx, Ly, Lz), (nx, ny, nz) = p["size"], p["count"]
    xs = np.linspace(-Lx / 2, Lx / 2, nx)
    ys = np.linspace(-Ly / 2, Ly / 2, ny)
    zs = np.linspace(0.0, Lz, nz)
    return np.array([[x, y, z] for x in xs for y in ys for z in zs])


def corners(count) -> list[int]:
    nx, ny, nz = count
    return [vertex_index(ix, iy, iz, count) for ix in (0, nx - 1) for iy in (0, ny - 1) for iz in (0, nz - 1)]


def faces(count) -> dict[str, list[int]]:
    nx, ny, nz = count
    rng = lambda n: range(n)
    sel = {"-x": lambda i, j, k: i == 0, "+x": lambda i, j, k: i == nx - 1, "-y": lambda i, j, k: j == 0,
           "+y": lambda i, j, k: j == ny - 1, "-z": lambda i, j, k: k == 0, "+z": lambda i, j, k: k == nz - 1}
    return {key: [vertex_index(i, j, k, count) for i in rng(nx) for j in rng(ny) for k in rng(nz) if fn(i, j, k)]
            for key, fn in sel.items()}


def hex_volume(c: np.ndarray) -> np.ndarray:
    """Volume of the hexahedron through the 8 corner vertices c[..., 8, 3] (order 4 ix + 2 iy + iz), split into 6
    tetrahedra around the 0-7 diagonal (exact for a parallelepiped, a good estimate for the trilinear field)."""
    c = np.asarray(c, np.float64)
    p0, p7 = c[..., 0, :], c[..., 7, :]
    # the six tetrahedra (0, 7, a, b) around the 0-7 diagonal, oriented consistently
    ring = [1, 3, 2, 6, 4, 5]
    vol = 0.0
    for a, b in zip(ring, ring[1:] + ring[:1]):
        va, vb = c[..., a, :] - p0, c[..., b, :] - p0
        vol = vol + np.einsum("...i,...i->...", np.cross(va, vb), p7 - p0) / 6.0
    return np.abs(vol)


class SpongeHook(Hook):
    def __init__(self, name: str):
        self.name = name
        self.fid = -1

    def bind(self, model, data) -> None:
        import mujoco
        self.fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, self.name)
        self.va = int(model.flex_vertadr[self.fid])
        self.vn = int(model.flex_vertnum[self.fid])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_verts": np.array(data.flexvert_xpos[self.va:self.va + self.vn], dtype=np.float32)}


@register("a4_sponge")
def build_a4_sponge(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = sponge_params(params)
    (Lx, Ly, Lz), (nx, ny, nz) = p["size"], p["count"]
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    r = float(p["radius"])
    # opt-in (wash_mug): params.water_contact true adds conaffinity bit 2 so particle water (particles.py,
    # contype 2) meets the sponge (wetting under a faucet stream); default unchanged
    bits = BITS.replace('conaffinity="17"', 'conaffinity="19"') if p.get("water_contact") else BITS
    centre = pos + np.array([0.0, 0.0, Lz / 2 + r])      # flexcomp grids are centred on pos; bottom face on the support
    spacing = (Lx / (nx - 1), Ly / (ny - 1), Lz / (nz - 1))
    xml = (f'<flexcomp name="{name}" type="grid" dim="3" count="{nx} {ny} {nz}" spacing="{_f(*spacing)}" '
           f'pos="{_f(*centre)}" quat="{_f(*quat)}" mass="{float(p["mass"]):.6g}" dof="trilinear" radius="{r:.6g}" '
           f'rgba="{_f(*p["rgba"])}">\n'
           f'  <edge equality="strain" solref="{float(p["strain_tc"]):.6g} 1"/>\n'
           f'  <contact {CONTACT} {bits} friction="{float(p["friction"]):.6g} 0.01 0.001" selfcollide="none"/>\n'
           f'</flexcomp>')
    nodes = [f"{name}_{i}_{j}_{k}" for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    loc = grid_local(p)
    const = {
        "entity": name, "kind": "sponge", "flex": name, "size": [Lx, Ly, Lz], "mass": float(p["mass"]),
        "count": [nx, ny, nz], "n_verts": int(nx * ny * nz), "vertex_order": "k = (ix * ny + iy) * nz + iz",
        "corners": corners(p["count"]), "faces": faces(p["count"]), "rest_volume": float(Lx * Ly * Lz),
        "rest_local": (loc + np.array([Lx / 2, Ly / 2, 0.0])).tolist(), "strain_tc": float(p["strain_tc"]), "radius": r,
        "aabb": [[0.0, 0.0, 0.0], [Lx, Ly, Lz]], "up_axis": [0, 0, 1],
        "frame_note": "object frame = corner node <name>_0_0_0, translation only (no orientation): read the vertices",
        "water": "not modelled (no absorption): the soggy mass is carried throughout",
        "parts": [],
    }
    return ObjectParts(name=name, worldbody=xml, entities={name: nodes}, object_frames={name: nodes[0]},
                       constants={name: const}, hooks=[SpongeHook(name)])
