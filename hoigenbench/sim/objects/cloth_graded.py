"""`cloth_graded`: a rectangular cloth whose triangles are fine only where a hand grips it (MuJoCo 2D flex, raw
`<flex>`; needs MuJoCo >= 4.0). 2026-11-14.

Why: two skin pads can raise and hold a fold of limp cloth at a
0.75 cm grid but slide over it at 1.5 cm, and a uniformly fine towel next to the body overflowed a 600 MB arena and blew
up at hand contact. This builder refines only near the grasped corner(s) / hem / points and keeps the rest coarse.

**Mesh.** A 2:1-balanced quadtree over the rectangle: root cells of ~`coarse` m, split while larger than a size field
that is `fine` within `radius` of the refine region and grows linearly over `grade` m to `coarse` (levels =
ceil(log2(coarse / fine)), so coarse 0.03 / fine 0.0075 gives 3 / 1.5 / 0.75 cm cells). Leaves with no finer neighbour
are two triangles (diagonals alternating), transition leaves a fan from their centre. Deterministic (no random numbers).

**Physics (default: the body's standard solver, implicitfast + noslip).** Each vertex is a body with 3 slide joints,
its own mass = areal density x its lumped area (1/3 of the incident triangles) and an inertia box of side sqrt(lumped
area) = the local grid spacing (MuJoCo's inertia-box fluid model then gives each vertex the drag area it owns: the
cloth's total drag area equals its area). Edges: `<equality><flex>` (inextensible, no bending: the only 2D cloth that
runs with noslip). Contact and edge impedance, contact bits, priority: the `towel` builder's (towel.py, the
MuJoCo 4.0.1 flip): solref 0.004 1, solimp 0.99 0.999 0.001, contype 16 / conaffinity
1, priority 1, condim 3, friction 0.3 against furniture (unverified, chosen).
`variant="elastic"` adds bending (`<elasticity elastic2d="bend">`, edges stay inextensible): MuJoCo refuses flex
elasticity under implicit / implicitfast and discrete refuses noslip with it, so it compiles only in the candidate
deformable mode (integrator discrete, impratio 1000, noslip 0; not validated).

**Air (required).** Limp cloth swings like an undamped pendulum without it. The scene's `<option>` must declare
standard air at 20 C, density 1.204 kg/m^3 and viscosity 1.81e-5 Pa s (2026-11-14; task.yaml
`physics: {density: 1.204, viscosity: 1.81e-5}`); the builder cannot set options, so its hook refuses to run (bind)
in a model without exactly these values (`require_air: false` to waive, e.g. a rig that measures the swing).

**Initial states.** `flat` (default: lying on the table top, or at `pos` z; a part past the table edge drapes down on
the first steps); `hang_over` (folded over a horizontal bar: `bar: {pos: [x, y, z] world, radius, axis: x | y}`, the
fold line at `fold` (fraction of the length across the bar), the two halves hanging down); `vertices` (explicit
(V, 3) world positions, e.g. a settled crumpled state computed offline with the same mesh params). Edge rest lengths
always come from the FLAT sheet (the bodies are compiled flat; the start state is set through init_qpos), so a draped
start is not a shrunk cloth.

**Log convention** (hoigenbench/taskkit/cloth.py): the hook logs
`extra/<name>_verts` (V, 3) float32 every logged frame; constants objects.<name> = {kind cloth, entity, flex, topology
"mesh", faces, rest_size, spacing (coarse), fine_spacing, mass, thickness, vertex_mass, landmarks (corners c00 c10 c01
c11 in material coordinates: c00 = (-Lx/2, -Ly/2), c10 = (+Lx/2, -Ly/2), ...; `refined` = the vertices inside the
fine zone; hems `hem_y0` `hem_y1` `hem_x0` `hem_x1`)}. Logged object frames: `<name>` = the vertex body nearest the
first refine target (the grasped corner), `<name>_c00` ... the corners.

Params (sizes in m; every default labelled):
  size [Lx, Ly]            0.30 x 0.30 (towel.py's; chosen)
  areal_density            0.45 kg/m^2 (cotton terry, Krasteva & Kandzhikova 2015, JTATM 9(3), range 318-626 g/m^2,
                           V) ; or `mass` (kg, total) overrides it
  coarse / fine            0.03 / 0.0075 (fine: the pinch rig, 0.75 cm buckles under two pads, 1.5 cm does not;
                           coarse: 2-3 cm budgets; chosen)
  refine                   [{"corner": "c10"}] (the near-right corner, the right hand's; chosen) ; items: {"corner":
                           c00|c10|c01|c11}, {"hem": y0|y1|x0|x1}, {"point": [u, v]} (cloth frame, m from the centre);
                           [] = uniform coarse
  radius / grade           0.08 / 0.05 (fine zone 8 cm around the target: X's pads press 5 cm in from the corner, 4 cm
                           apart; grading over 5 cm; chosen)
  radius_cloth             0.002 (flex radius = half thickness; terry 3.6-6.8 mm, Krasteva 2015, V: 4 mm)
  friction                 0.3 (cloth on furniture; chosen, unverified); selfcollide "none" | "auto"
  variant                  "edge" (default) | "elastic" (bending B N m, default 1.4e-5: terry cantilever bending
                           7-21 uN m, Krasteva 2015 via A3, V; poisson 0.3 chosen)
  yaw_deg                  rotation about z of the cloth frame (or ctx.quat)
  initial                  "flat" | "hang_over" | "vertices"
  shear                    "rigid" (default: every triangle edge inextensible, so the sheet cannot shear in its plane) |
                           "woven" (opt-in, 2026-11-23): warp / weft edges (axis-aligned in the cloth frame) stay
                           inextensible, bias edges (diagonals) become soft ties of stiffness 2 G N/m each (one full
                           diagonal of a square cell gives the continuum shear energy G gamma^2 / 2 per area), so layers
                           of a folded stack can shear past each other like a woven fabric. Built from dim-1 flexes on
                           the same vertex bodies (`<name>_warp`, `<name>_bias<k>`; no contact, invisible) with flex
                           equalities; the triangle flex keeps contact only. The tie is a constant-impedance soft
                           equality: static stiffness = 1 / (tc^2 (1 - d) A), A = (1/m_a + 1/m_b) / 2, tc = edge_solref[0]
                           (needs tc >= 2 x timestep, else MuJoCo's refsafe clamp stiffens it)
  shear_stiffness          G = 10.2 N/m (terry, FAST-type bias extension to 1 N/cm: 8.77-11.53 N/m over 9 fabrics of
                           318-626 g/m^2, mean 10.2; Krasteva & Kandzhikova 2015, JTATM 9(3), Table 7, V)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

MIN_MUJOCO = (4, 0)
AIR = {"density": 1.204, "viscosity": 1.81e-5}       # standard air at 20 C (2026-11-14)

DEFAULTS: dict[str, Any] = {
    "size": (0.30, 0.30), "areal_density": 0.45, "mass": None, "coarse": 0.03, "fine": 0.0075,
    "refine": ({"corner": "c10"},), "radius": 0.08, "grade": 0.05, "radius_cloth": 0.002,
    "friction": 0.3, "selfcollide": "none", "priority": 1, "rgba": (0.85, 0.88, 0.95, 1.0),
    "contact_solref": (0.004, 1.0), "contact_solimp": (0.99, 0.999, 0.001),
    "edge_solref": (0.004, 1.0), "edge_solimp": (0.99, 0.999, 0.001),
    "variant": "edge", "bending": 1.4e-5, "poisson": 0.3, "elastic_damping": 0.0,
    "yaw_deg": 0.0, "initial": "flat", "z": None, "bar": None, "fold": 0.5, "vertices": None,
    "require_air": True, "log_verts": True,
    "shear": "rigid", "shear_stiffness": 10.2,
}


def mujoco_ok() -> bool:
    import mujoco
    return tuple(int(x) for x in mujoco.__version__.split(".")[:2]) >= MIN_MUJOCO


def _f(*v) -> str:
    return " ".join(f"{float(x):.7g}" for x in v)


# =====================================================================================================================
# graded mesh (pure numpy)
# =====================================================================================================================
def _region_distance(pts: np.ndarray, Lx: float, Ly: float, refine) -> np.ndarray:
    """Distance (m) from points (N, 2) in the cloth frame (centre at 0) to the refine region (inf if none)."""
    d = np.full(len(pts), np.inf)
    hx, hy = Lx / 2, Ly / 2
    corners = {"c00": (-hx, -hy), "c10": (hx, -hy), "c01": (-hx, hy), "c11": (hx, hy)}
    for it in refine or ():
        if "corner" in it:
            c = np.asarray(corners[it["corner"]], float)
            d = np.minimum(d, np.linalg.norm(pts - c, axis=1))
        elif "hem" in it:
            h = it["hem"]
            if h == "y0":
                dd = np.abs(pts[:, 1] + hy)
            elif h == "y1":
                dd = np.abs(pts[:, 1] - hy)
            elif h == "x0":
                dd = np.abs(pts[:, 0] + hx)
            elif h == "x1":
                dd = np.abs(pts[:, 0] - hx)
            else:
                raise ValueError(f"hem must be y0 | y1 | x0 | x1, not {h!r}")
            d = np.minimum(d, dd)
        elif "point" in it:
            d = np.minimum(d, np.linalg.norm(pts - np.asarray(it["point"], float)[:2], axis=1))
        else:
            raise ValueError(f"refine items are {{corner|hem|point: ...}}, not {it!r}")
    return d


SPLIT_TOL = 1.25        # a cell is split when larger than 1.25 x the size field (chosen: no split for a cell within 25 %)


def graded_mesh(Lx: float, Ly: float, coarse: float, fine: float, refine=(), radius: float = 0.08,
                grade: float = 0.05) -> dict:
    """Quadtree-graded triangulation of the Lx x Ly rectangle centred at 0. Returns {"P": (N, 2), "F": (M, 3) CCW,
    "area": (N,) lumped vertex areas, "h": (N,) local spacing sqrt(area * k), "levels", "dx", "dy", "fine_zone": (N,)
    bool (within `radius` of the region)}."""
    nx0, ny0 = max(1, int(round(Lx / coarse))), max(1, int(round(Ly / coarse)))
    hc = max(Lx / nx0, Ly / ny0)                         # the actual root cell size (~coarse)
    L = 0 if not refine else max(0, int(round(math.log2(max(hc / fine, 1.0)))))
    S = 2 ** L                                           # finest lattice cells per root cell (per axis)
    NX, NY = nx0 * S, ny0 * S
    dx, dy = Lx / NX, Ly / NY                            # finest lattice spacing
    hf = hc / S                                          # the actual finest cell size (~fine)

    def target(d):                                       # size field: hf inside `radius`, linear to hc over `grade`
        return np.minimum(hc, hf + np.maximum(d - radius, 0.0) * (hc - hf) / max(grade, 1e-9))

    # leaves: dict level -> set of (i, j) at that level's grid (nx0 * 2^l x ny0 * 2^l)
    leaves = {0: {(i, j) for i in range(nx0) for j in range(ny0)}}
    for lv in range(1, L + 1):
        leaves[lv] = set()

    def cell_geom(lv, i, j):
        k = 2 ** (L - lv)
        x0, y0 = i * k * dx - Lx / 2, j * k * dy - Ly / 2
        return x0, y0, k * dx, k * dy

    # refine by the size field (conservative: distance from the cell's nearest possible point)
    for lv in range(L):
        cur = sorted(leaves[lv])
        if not cur:
            continue
        geo = np.array([cell_geom(lv, i, j) for i, j in cur])
        ctr = geo[:, :2] + geo[:, 2:] / 2
        half_diag = 0.5 * np.hypot(geo[:, 2], geo[:, 3])
        dist = np.maximum(_region_distance(ctr, Lx, Ly, refine) - half_diag, 0.0)
        size = np.maximum(geo[:, 2], geo[:, 3])
        split = size > target(dist) * SPLIT_TOL
        for (i, j), s in zip(cur, split):
            if s:
                leaves[lv].discard((i, j))
                leaves[lv + 1].update({(2 * i, 2 * j), (2 * i + 1, 2 * j), (2 * i, 2 * j + 1), (2 * i + 1, 2 * j + 1)})

    # 2:1 balance on the finest lattice
    def level_map():
        lm = np.zeros((NX, NY), np.int8)
        for lv, cells in leaves.items():
            k = 2 ** (L - lv)
            for i, j in cells:
                lm[i * k:(i + 1) * k, j * k:(j + 1) * k] = lv
        return lm

    changed = True
    while changed:
        changed = False
        lm = level_map()
        for lv in range(L - 1):                          # a leaf at lv needs no neighbour finer than lv + 1
            k = 2 ** (L - lv)
            for i, j in sorted(leaves[lv]):
                a0, a1, b0, b1 = i * k, (i + 1) * k, j * k, (j + 1) * k
                nb = []
                if a0 > 0:
                    nb.append(lm[a0 - 1, b0:b1])
                if a1 < NX:
                    nb.append(lm[a1, b0:b1])
                if b0 > 0:
                    nb.append(lm[a0:a1, b0 - 1])
                if b1 < NY:
                    nb.append(lm[a0:a1, b1])
                if nb and max(int(x.max()) for x in nb) > lv + 1:
                    leaves[lv].discard((i, j))
                    leaves[lv + 1].update({(2 * i, 2 * j), (2 * i + 1, 2 * j), (2 * i, 2 * j + 1), (2 * i + 1, 2 * j + 1)})
                    changed = True
        if changed:
            continue

    # vertices: leaf corners on the finest lattice (integer coords)
    vid: dict[tuple[int, int], int] = {}
    pts: list[tuple[int, int]] = []

    def vert(a, b):
        key = (a, b)
        if key not in vid:
            vid[key] = len(pts)
            pts.append(key)
        return vid[key]

    corner_sets = []
    for lv in sorted(leaves):
        k = 2 ** (L - lv)
        for i, j in sorted(leaves[lv]):
            a0, b0 = i * k, j * k
            corner_sets.append((lv, i, j, a0, b0, k))
            for a, b in ((a0, b0), (a0 + k, b0), (a0 + k, b0 + k), (a0, b0 + k)):
                vert(a, b)
    lattice_pts = set(vid)
    tris: list[tuple[int, int, int]] = []
    for lv, i, j, a0, b0, k in corner_sets:
        h = k // 2
        ring = [(a0, b0)]
        mids = 0
        for (pa, pb), (qa, qb) in (((a0, b0), (a0 + k, b0)), ((a0 + k, b0), (a0 + k, b0 + k)),
                                   ((a0 + k, b0 + k), (a0, b0 + k)), ((a0, b0 + k), (a0, b0))):
            if k > 1:
                m_ = ((pa + qa) // 2, (pb + qb) // 2)
                if m_ in lattice_pts:
                    ring.append(m_)
                    mids += 1
            ring.append((qa, qb))
        ring = ring[:-1]                                 # the last corner repeats the first
        if mids == 0:
            v = [vid[p] for p in ring]                   # CCW: (a0,b0) (a1,b0) (a1,b1) (a0,b1)
            if (i + j) % 2 == 0:
                tris += [(v[0], v[1], v[2]), (v[0], v[2], v[3])]
            else:
                tris += [(v[0], v[1], v[3]), (v[1], v[2], v[3])]
        else:
            c = vert(a0 + h, b0 + h)
            v = [vid[p] for p in ring]
            for t in range(len(v)):
                tris.append((c, v[t], v[(t + 1) % len(v)]))
    P = np.array([(a * dx - Lx / 2, b * dy - Ly / 2) for a, b in pts], float)
    F = np.array(tris, np.int64)
    # lumped areas
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    ta = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    if (ta <= 0).any():
        raise RuntimeError("graded_mesh: a triangle is not CCW / degenerate (bug)")
    area = np.zeros(len(P))
    for c in range(3):
        np.add.at(area, F[:, c], ta / 3.0)
    fine_zone = _region_distance(P, Lx, Ly, refine) <= radius if refine else np.zeros(len(P), bool)
    return {"P": P, "F": F, "area": area, "tri_area": ta, "levels": L, "dx": dx, "dy": dy, "nx0": nx0, "ny0": ny0,
            "fine_zone": fine_zone}


# =====================================================================================================================
# initial shapes (cloth frame (u, v) -> world)
# =====================================================================================================================
def _rotz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat_to_mat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _hang_over(P: np.ndarray, Ly: float, bar: dict, fold: float, rc: float) -> np.ndarray:
    """Vertices (N, 3) of the sheet folded over a horizontal bar. The cloth's u axis runs along the bar; v (across)
    is wrapped: the fold line v_f = -Ly/2 + fold * Ly lies on the bar's top; the halves hang down on each side."""
    c = np.asarray(bar["pos"], float)
    R = float(bar.get("radius", 0.01)) + rc + 0.0005
    axis = bar.get("axis", "x")
    s = P[:, 1] - (-Ly / 2 + fold * Ly)                  # arc length from the fold line (signed)
    q = math.pi * R / 2
    yy = np.where(np.abs(s) <= q, R * np.sin(s / R), np.sign(s) * R)
    zz = np.where(np.abs(s) <= q, R * np.cos(s / R), -(np.abs(s) - q))
    if axis == "x":
        return np.stack([c[0] + P[:, 0], c[1] + yy, c[2] + zz], axis=1)
    if axis == "y":
        return np.stack([c[0] + yy, c[1] + P[:, 0], c[2] + zz], axis=1)
    raise ValueError("bar axis must be x or y")


# =====================================================================================================================
# hook: vertex log + the air check
# =====================================================================================================================
class ClothHook(Hook):
    """Logs extra/<name>_verts (the cloth log convention) and refuses a model without the declared air."""

    def __init__(self, name: str, require_air: bool, log_verts: bool):
        self.name, self.require_air, self.log_verts = name, require_air, log_verts
        self.adr = self.n = None

    def bind(self, model, data) -> None:
        import mujoco
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, self.name)
        if fid < 0:
            raise KeyError(f"cloth_graded: flex {self.name!r} not in the model")
        self.adr, self.n = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
        if self.require_air and not (abs(float(model.opt.density) - AIR["density"]) <= 1e-9 and
                                     abs(float(model.opt.viscosity) - AIR["viscosity"]) <= 1e-12):
            raise ValueError(f"cloth_graded {self.name!r}: the scene must declare standard air (task.yaml physics: "
                             f"{{density: {AIR['density']}, viscosity: {AIR['viscosity']}}}); this model has density "
                             f"{float(model.opt.density):g}, viscosity {float(model.opt.viscosity):g}")

    def extra(self, model, data) -> dict:
        if not self.log_verts or self.adr is None:
            return {}
        return {f"{self.name}_verts": np.asarray(data.flexvert_xpos[self.adr:self.adr + self.n], np.float32).copy()}


# =====================================================================================================================
# builder
# =====================================================================================================================
def _woven(name: str, p: dict, P: np.ndarray, F: np.ndarray, vmass: np.ndarray, flex: str):
    """shear="woven" (opt-in): returns (deformable, equality, info). Warp / weft edges -> one dim-1 flex with the
    default hard edge equality; bias edges -> dim-1 flexes grouped by their impedance d, each a soft equality whose
    static stiffness is 2 G. The triangle flex is unchanged (contact only: it gets no edge equality)."""
    G = float(p["shear_stiffness"])
    if G <= 0:
        raise ValueError("cloth_graded shear_stiffness must be > 0")
    K = 2.0 * G
    tc0, zeta = float(p["edge_solref"][0]), float(p["edge_solref"][1])
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    dP = np.abs(P[E[:, 0]] - P[E[:, 1]])
    straight = (dP[:, 0] < 1e-9) | (dP[:, 1] < 1e-9)
    warp, bias = E[straight], E[~straight]
    off = 'contype="0" conaffinity="0" selfcollide="none"'

    def line_flex(fname, edges):
        used = np.unique(edges)
        loc = {int(v): i for i, v in enumerate(used)}
        return (f'<flex name="{fname}" dim="1" radius="0.0001" rgba="0 0 0 0" group="4" '
                f'body="{" ".join(f"{name}_{int(v)}" for v in used)}" '
                f'element="{" ".join(f"{loc[int(a)]} {loc[int(b)]}" for a, b in edges)}"><contact {off}/></flex>')

    parts = [flex, line_flex(f"{name}_warp", warp)]
    eqs = [f'<flex name="{name}_edges" flex="{name}_warp" solref="{_f(*p["edge_solref"])}" '
           f'solimp="{_f(*p["edge_solimp"])}"/>']
    A = 0.5 * (1.0 / vmass[bias[:, 0]] + 1.0 / vmass[bias[:, 1]])  # = MuJoCo's flexedge_invweight0 (checked, 4.0.1)
    x = K * A * (tc0 * zeta) ** 2                                   # d = 1 - 1 / x at tc0
    tc = np.where(x < 1.25, np.sqrt(1.25 / (K * A)) / zeta, tc0)    # heavy vertices: a slower tie keeps d = 0.2
    dimp = 1.0 - 1.0 / np.maximum(x, 1.25)
    key = np.round(dimp, 2) * 1000 + np.round(tc / tc0, 1)
    groups = []
    for k, kv in enumerate(np.unique(key)):
        sel = key == kv
        d_k, tc_k = float(dimp[sel].mean()), float(tc[sel].mean())
        parts.append(line_flex(f"{name}_bias{k}", bias[sel]))
        eqs.append(f'<flex name="{name}_bias{k}_ties" flex="{name}_bias{k}" solref="{_f(tc_k, zeta)}" '
                   f'solimp="{_f(d_k, d_k, 0.001, 0.5, 2)}"/>')
        groups.append({"n": int(sel.sum()), "d": round(d_k, 5), "timeconst": round(tc_k, 6)})
    info = {"mode": "woven", "G_N_per_m": G, "tie_stiffness_N_per_m": K, "n_warp_weft": int(len(warp)),
            "n_bias": int(len(bias)), "groups": groups,
            "source": "Krasteva & Kandzhikova 2015, JTATM 9(3), Table 7 (terry 8.77-11.53 N/m, mean 10.2)"}
    return "".join(parts), "".join(eqs), info


@register("cloth_graded")
def build_cloth_graded(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    if not mujoco_ok():
        import mujoco
        raise RuntimeError(f"cloth_graded needs MuJoCo >= {MIN_MUJOCO[0]}.{MIN_MUJOCO[1]} (this is {mujoco.__version__}): "
                           "before 3.16 flex-geom contacts were capped at 50 per pair and a cloth falls through the "
                           "table")
    p = {**DEFAULTS, **(params or {})}
    size = p["size"]
    Lx, Ly = (float(size), float(size)) if np.isscalar(size) else (float(size[0]), float(size[1]))
    rc = float(p["radius_cloth"])
    refine = [dict(r) for r in (p["refine"] or [])]
    M = graded_mesh(Lx, Ly, float(p["coarse"]), float(p["fine"]), refine, float(p["radius"]), float(p["grade"]))
    P, F, area = M["P"], M["F"], M["area"]
    N = len(P)
    total_area = float(M["tri_area"].sum())
    sigma = float(p["mass"]) / total_area if p.get("mass") else float(p["areal_density"])
    vmass = sigma * area
    side = np.sqrt(area)                                 # local spacing = the inertia box side (fluid drag area)
    # frame
    yaw = math.radians(float(p["yaw_deg"]))
    Rw = _quat_to_mat(ctx.quat) @ _rotz(yaw) if ctx.quat is not None else _rotz(yaw)
    c = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    if p["z"] is not None:
        c[2] = float(p["z"])
    elif ctx.table_top_z is not None and p["initial"] == "flat":
        c[2] = float(ctx.table_top_z) + rc + 0.0005      # resting on the top (0.5 mm gap: the first step settles it)
    flat = c + np.c_[P, np.zeros(N)] @ Rw.T              # compiled positions: the flat sheet (edge rest lengths)
    if p["initial"] == "flat":
        start = flat
    elif p["initial"] == "hang_over":
        if not p.get("bar"):
            raise ValueError("cloth_graded initial hang_over needs bar: {pos: [x, y, z], radius, axis}")
        start = _hang_over(P, Ly, p["bar"], float(p["fold"]), rc)
    elif p["initial"] == "vertices":
        start = np.asarray(p["vertices"], float).reshape(N, 3)
    else:
        raise ValueError(f"initial must be flat | hang_over | vertices, not {p['initial']!r}")
    # bodies (3 slide joints each, explicit inertia: a box of side `side` with the vertex's mass)
    bodies = []
    for k in range(N):
        m_, s_ = float(vmass[k]), float(side[k])
        I = m_ * s_ * s_ / 6.0
        bodies.append(f'<body name="{name}_{k}" pos="{_f(*flat[k])}"><inertial pos="0 0 0" mass="{m_:.7g}" '
                      f'diaginertia="{I:.7g} {I:.7g} {I:.7g}"/>'
                      f'<joint name="{name}_{k}_x" type="slide" axis="1 0 0"/>'
                      f'<joint name="{name}_{k}_y" type="slide" axis="0 1 0"/>'
                      f'<joint name="{name}_{k}_z" type="slide" axis="0 0 1"/></body>')
    elastic = ""
    if p["variant"] == "elastic":
        t = 2 * rc                                       # shell thickness = the cloth thickness
        nu = float(p["poisson"])
        E = 12 * (1 - nu * nu) * float(p["bending"]) / t ** 3      # D = E t^3 / (12 (1 - nu^2)) = B
        elastic = (f'<elasticity young="{E:.7g}" poisson="{nu:g}" thickness="{t:.7g}" elastic2d="bend" '
                   f'damping="{float(p["elastic_damping"]):g}"/>')
    elif p["variant"] != "edge":
        raise ValueError(f"variant must be edge | elastic, not {p['variant']!r}")
    flex = (f'<flex name="{name}" dim="2" radius="{rc:.7g}" rgba="{_f(*p["rgba"])}" '
            f'body="{" ".join(f"{name}_{k}" for k in range(N))}" '
            f'element="{" ".join(str(int(x)) for x in F.reshape(-1))}">'
            f'<contact condim="3" friction="{_f(p["friction"], 0.005, 0.0001)}" priority="{int(p["priority"])}" '
            f'solref="{_f(*p["contact_solref"])}" solimp="{_f(*p["contact_solimp"])}" contype="16" conaffinity="1" '
            f'selfcollide="{p["selfcollide"]}"/>{elastic}</flex>')
    # the raw <flex> goes into <deformable>, which scene.py emits from ObjectParts.deformable (a new field: requested
    # from the scene owner with results/deformable_r5/cloth_graded/scene_deformable_field.diff; splitting <worldbody> instead breaks
    # contact_model's XML parse of each part's worldbody)
    if "deformable" not in getattr(ObjectParts, "__dataclass_fields__", {}):
        raise RuntimeError("cloth_graded needs the ObjectParts.deformable field and scene.py's <deformable> section "
                           "(patch results/deformable_r5/cloth_graded/scene_deformable_field.diff, not applied yet)")
    worldbody = "".join(bodies)
    equality = (f'<flex name="{name}_edges" flex="{name}" solref="{_f(*p["edge_solref"])}" '
                f'solimp="{_f(*p["edge_solimp"])}"/>')
    shear_info = None
    if p["shear"] == "woven":
        flex, equality, shear_info = _woven(name, p, P, F, vmass, flex)
    elif p["shear"] != "rigid":
        raise ValueError(f"shear must be rigid | woven, not {p['shear']!r}")
    init_qpos = {}
    if p["initial"] != "flat":
        dq = start - flat
        for k in range(N):
            for a, ax in enumerate("xyz"):
                init_qpos[f"{name}_{k}_{ax}"] = [float(dq[k, a])]
    # landmarks (material coordinates)
    hx, hy = Lx / 2, Ly / 2
    near = lambda u, v: int(np.argmin(np.hypot(P[:, 0] - u, P[:, 1] - v)))
    corners = {"c00": near(-hx, -hy), "c10": near(hx, -hy), "c01": near(-hx, hy), "c11": near(hx, hy)}
    tol = 1e-9
    hems = {"hem_y0": np.where(np.abs(P[:, 1] + hy) < tol)[0], "hem_y1": np.where(np.abs(P[:, 1] - hy) < tol)[0],
            "hem_x0": np.where(np.abs(P[:, 0] + hx) < tol)[0], "hem_x1": np.where(np.abs(P[:, 0] - hx) < tol)[0]}
    landmarks = {**corners, **{k: [int(i) for i in v] for k, v in hems.items()},
                 "refined": [int(i) for i in np.where(M["fine_zone"])[0]]}
    first = corners.get(refine[0]["corner"], corners["c10"]) if refine and "corner" in refine[0] else corners["c10"]
    frames = {name: f"{name}_{first}", **{f"{name}_{k}": f"{name}_{v}" for k, v in corners.items()}}
    constants = {name: {
        "entity": name, "kind": "cloth", "flex": name, "builder": "cloth_graded", "topology": "mesh",
        "faces": F.tolist(), "n_vert": N, "rest_size": [Lx, Ly], "spacing": float(p["coarse"]),
        "fine_spacing": float(p["fine"]) if refine else float(p["coarse"]), "levels": int(M["levels"]),
        "refine": refine, "refine_radius": float(p["radius"]), "refine_grade": float(p["grade"]),
        "mass": float(vmass.sum()), "areal_density": sigma, "thickness": 2 * rc, "radius": rc,
        "vertex_mass": [round(float(x), 9) for x in vmass], "friction": float(p["friction"]),
        "variant": p["variant"], "bending": float(p["bending"]) if p["variant"] == "elastic" else 0.0,
        "selfcollide": p["selfcollide"], "initial": p["initial"], "landmarks": landmarks,
        "air_required": dict(AIR) if p["require_air"] else None, "corners": frames,
        "requires": {"mujoco": ">=4.0.1", "solver": "deformable mode (discrete, impratio 1000, noslip 0)"
                     if p["variant"] == "elastic" else "body standard (implicitfast + noslip) or deformable mode"}}}
    if shear_info is not None:
        constants[name]["shear"] = shear_info
    return ObjectParts(name=name, worldbody=worldbody, equality=equality, deformable=flex,  # type: ignore[call-arg]
                       entities={name: [f"{name}_{k}" for k in range(N)]}, object_frames=frames, constants=constants,
                       init_qpos=init_qpos, hooks=[ClothHook(name, bool(p["require_air"]), bool(p["log_verts"]))])
