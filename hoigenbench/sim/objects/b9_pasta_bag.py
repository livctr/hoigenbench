"""Cuttable pasta bag on the shared stress-driven fracture law (ADL-009 pasta_bag; 2026-11-22).

`_f7_fracture.FractureHook` (unmodified; audit rule 3f) applied to a film bag.

**Model.** The bag BODY is the film of the pasta_bag pour rig (the opened-bag stand-in): an a4_bag
`open_box` tube (W x D x L, nx x ny, MuJoCo 4.0.1 inextensible 2D flex, no bending, a4_flex's edge / contact numbers),
written as a raw `<flex>` with one body per vertex (as cloth_graded) so that the tube's TOP RING can hang on the bag's
sealed top. The TOP (the film above the cut line up to the heat seal: the strip a person cuts off) is ONE rigid cell,
`<name>_top`, on a free joint: four thin walls continuing the tube + the closing seal fin. Every vertex of the tube's top
ring is a CHILD CELL of the top (its body hangs on `<name>_top` by its own 3 slides + ball: the fracture interface), so
the ring = the cut line. Each ring vertex carries `n_lig` ligaments along the ring (half an edge on each side; area =
film thickness x spacing) and each ligament has its FIBER: a vertical capsule on the top cell bridging the cut line,
meeting ONLY the declared scissor blades (bit 32). A ligament fails iff the blade's contact force along its cutting
direction F > sigma x w_e x delta (the law's criterion), with delta = the film thickness (the edge length one ply
presents to the closing edge, as f9_envelope's caliper) and sigma the film's SOURCED tensile strength, so the force
threshold is T x w_e with T = sigma x t the film's strength per width. When all ligaments of a ring vertex have
failed it is free of the top; when every ring vertex is free the top is off and the tube is the open bag. The scissors,
not the author, pick where along the ring the film parts, in any order, in any number of strokes; nothing is pre-cut,
nothing is timed, no weld.

Collision bits (chosen): the film (flex) contype 64 / conaffinity 11 (meets the body and the table (1), the pasta (2),
the pot's walls (8); not the scissors); the top's walls contype 4 / conaffinity 67 (meet the body, the table, the
pasta and the film, not the scissors); fibers contype 0 / conaffinity 32 (only the blades of an f8_scissors). So the
scissors' blades meet the bag ONLY at the fibers (a known limit: the scissors pass through the film elsewhere).

Pasta (opt-in `pasta: {count, radius, mass_each, friction}`): rigid spheres on a lattice inside the tube (the pour
rig's), logged as particles `pasta_pNNN` (entity `pasta`). `lattice: hex` (opt-in, 2026-11-24)
starts them on staggered rows (needed for 18 mm pieces: the square grid would stand taller than the tube).

Sources / estimates (labelled; also in constants.<name>.fracture.labels):
  * sigma = 48 MPa: tensile strength at break, MD, of a cast polypropylene film (Transcendia CPPHS-F data sheet,
    ASTM D882: 7,000 psi MD / 5,500 psi TD); CPP is a common single-ply dry-pasta bag film; MD (the higher) is the
    conservative choice. Film thickness 50 um (chosen: a 1 lb pasta pillow pack's film, estimate). Per-ligament cut
    force T x w_e = 48 MPa x 50 um x 0.2 mm = 0.48 N.
  * Edge width w_e = 0.2 mm (f8_strand's household scissor edge, chosen).
  * kappa (bond stiffness per area) 2.5e8 N/m^3 chosen (numerical; not in the criterion): a ring vertex bond ~220 N/m
    (sag under the bag's whole weight hung from the top ~1 mm; under its own weight << 1 um). 2.5e9 made the CG solver
    diverge after the second ring vertex came free (rigs B9 s1 / s2); 2.5e8 ran clean in c1.
  * lip_inertia 1e-4 kg m^2 (chosen, numerical): a ring vertex body's rotational inertia (its rotation carries no
    geometry; the bonded ring adds it to the top's rotational inertia). With the vertex's own ~1e-10 a freed ball joint
    spun up to ~30 rad/s (sep_test.py); at 1e-6 the CG solver diverged when the 21st ring vertex came free (rigs chain1 /
    chain2, t 23.585 s); at 1e-4 the whole cut (88 / 88 ligaments) runs on CG with 300 pasta (rig c4); still open: c4
    diverged 8 s AFTER the cut (t 31.37 s, a freed ring cell's dof, while the bag was carried).
    -> B10 (2026-11-22): lip_inertia 1e-6 + top_inertia 1e-3 + the constraint-weight refresh (BagVertsHook) is the
    default now. The post-cut divergences had two causes: (1) stale constraint weights after the law's armature drop
    (BagVertsHook docstring), (2) the freed ring cells still hang on the 3 g top (whose own rotational inertia from its
    geoms is ~6e-6 kg m^2) while their composite inertia (22 x lip_inertia + their masses at up to 0.3 m) was up to
    400x larger: implicitfast integrates the velocity-product (gyroscopic) coupling explicitly, so the light top spun
    up (B10 s4 / s5: top_free + ring-cell dofs blow up mid-tip / on the return). top_inertia (numerical, labelled): the
    top cell's rotational inertia 1e-3 kg m^2 (its 3 g mass unchanged) keeps that ratio < 0.4; while bonded it adds to
    the held bag's rotational inertia (~2e-3 kg m^2 for the 0.45 kg bag about its centre; during the cut the bag is held
    still); after the cut the top is discarded. Rigs: pour from the cut bag (300 pasta, CG, 0 warnings).
  * Film mass 20 g and vertex radius 3 mm: numerical choices for the 454 g load (real film ~6 g).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import a4_flex as AF
from . import particles as PT
from ._f7_fracture import K_REF, OMEGA_MAX, ZETA, FractureHook, Interface, bond_stiffness
from ._geom import f, fv
from .base import BuildContext, Hook, ObjectParts, register
from .f8_strand import EDGE_WIDTH, strand_blades

FIBER_BIT = 32
SIGMA_CPP = 48.0e6          # Pa, sourced (see docstring)
T_FILM = 5.0e-5             # m, chosen (film thickness = the ligament pitch delta)
KAPPA = 2.5e8               # N/m^3, chosen (numerical; a ring vertex bond ~220 N/m: 2.5e9 made CG diverge after separations, B9 s1-s2 vs c1)
FILM_BITS = 'contype="64" conaffinity="11"'
TOP_BITS = 'contype="4" conaffinity="67"'   # body, table (1), pasta (2), film (64); not the blades

B9 = {"W": 0.14, "D": 0.06, "L": 0.22, "count": [9, 11], "film_mass": 0.02, "radius": 0.003, "friction": 0.4,
      "selfcollide": "auto", "top_h": 0.045, "fin_h": 0.013, "top_mass": 0.003, "top_gap": 0.005, "top_t": 0.002,
      "n_lig": 4, "fiber_r": 0.0015, "fiber_h": 0.008, "fiber_solref": 0.002, "fiber_mu": 0.6, "sigma": SIGMA_CPP,
      "t_film": T_FILM, "kappa": KAPPA, "edge_solref": [0.004, 1], "contact_solref": [0.004, 1],
      "lip_inertia": 1e-6, "top_inertia": 1e-3, "rgba": [0.95, 0.9, 0.6, 0.6], "top_rgba": [0.85, 0.3, 0.2, 0.9], "lying": False}


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def tube_layout(p: dict):
    """open_box tube points (bag frame: x across W, y across D, z up from the bottom centre), triangles, ring size m,
    the top ring's vertex indices and their ring order."""
    bp = AF.bag_params({"style": "open_box", "size": [p["W"], p["L"]], "depth": p["D"], "count": p["count"]})
    pts, tris, reg = AF.bag_points(bp)
    rim = list(reg["rim"])
    return pts, tris, len(rim), rim, reg


def grid_maps(p: dict, m: int):
    """Envelope-style column maps for the rubric: back[i][j] / front[i][j] = index into extra/<name>_verts for column i
    (0..nx-1 across W) and row j (0..ny-1 the tube's rings, then the top's two marker rows)."""
    nx, ny = p["count"]
    n_d = max(3, int(round(nx * p["D"] / p["W"])))
    back_c = list(range(nx))                                  # ring positions on the -D/2 wall, x from -W/2 to +W/2
    front_c = [(nx - 1) + (n_d - 1) + (nx - 1 - i) for i in range(nx)]
    front_c = [c % m for c in front_c]
    N = ny * m + 1
    back = [[j * m + back_c[i] for j in range(ny)] + [N + back_c[i], N + m + back_c[i]] for i in range(nx)]
    front = [[j * m + front_c[i] for j in range(ny)] + [N + front_c[i], N + m + front_c[i]] for i in range(nx)]
    return back, front


class BagVertsHook(Hook):
    """Logs extra/<name>_verts: the flex vertices (world) then two rings of material points fixed on the top cell
    (at 1/2 and 1 of the top's wall height above the cut line), so the rubric's grid spans the whole bag.

    Constraint-weight refresh (2026-11-22; numerical, writes no force, no state): MuJoCo scales every soft
    constraint's regulariser by the model's body / dof / flexedge invweight0, computed ONCE at compile from the BONDED
    ring cells (the law's bond armature K / OMEGA_MAX^2 ~ 13x a vertex's mass on each ring slide). When the law frees a
    ring vertex it drops that armature to ARM_FREE, so the freed vertices' invweight0 is 14-37x stale: contacts and flex-edge constraints on the freed rim become far
    stiffer than their solref says and the task's CG solver diverges (rig runs: at the first pad load on the cut
    rim, or 0.7 s into the tip). So whenever the number of separated ring vertices changes, this hook
    re-runs mujoco.mj_setConst on a SCRATCH MjData (the live state is untouched): only body_invweight0, dof_invweight0,
    dof_M0 and flexedge_invweight0 change (setconst_diff.py), i.e. the constants MuJoCo would have computed had the
    bag been compiled in its current bond state."""

    def __init__(self, name: str, top_pts: np.ndarray, fracture: Hook | None = None):
        self.name, self.top_pts = name, np.asarray(top_pts, float)
        self.fracture = fracture
        self._nsep = 0

    def bind(self, model, data) -> None:
        import mujoco
        self._mj = mujoco
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, self.name)
        self.va, self.vn = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
        self.tb = model.body(f"{self.name}_top").id
        self.vb = np.array([model.flex_vertbodyid[self.va + k] for k in range(self.vn)], int)
        self._scratch = mujoco.MjData(model)
        self._nsep = 0

    def _sync(self, model) -> None:
        n = int(sum(getattr(self.fracture, "sep", ()) or ()))
        if n != self._nsep:
            self._mj.mj_setConst(model, self._scratch)
            self._nsep = n

    def reset(self, model, data) -> None:          # the law's reset restores the bond armature: refresh before step 1
        self._nsep = -1

    def before_step(self, model, data) -> None:    # runs after the law's before_step (hook order), same step
        if self.fracture is not None:
            self._sync(model)

    def get_state(self, model, data) -> dict[str, Any]:
        return {"nsep": self._nsep}

    def set_state(self, model, data, state: dict[str, Any]) -> None:   # the law restores its armature: refresh
        self._nsep = -1

    def extra(self, model, data) -> dict[str, Any]:
        V = np.array(data.flexvert_xpos[self.va:self.va + self.vn])
        R = data.xmat[self.tb].reshape(3, 3)
        T = data.xpos[self.tb] + self.top_pts @ R.T
        return {f"{self.name}_verts": np.vstack([V, T]).astype(np.float32)}


@register("b9_pasta_bag")
def build_b9_pasta_bag(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """params: B9 keys; blades: [{scissors: <f8_scissors object>, blade: {r_min, r_max, edge_y}, edge_width}];
    pasta: {count, radius, mass_each, friction} (opt-in); lying: true lays the bag on its wide (-y) face."""
    params = dict(params or {})
    pasta = params.pop("pasta", None)
    blades_decl = params.pop("blades", None) or []
    p = {**B9, **{k: v for k, v in params.items() if k in B9}}
    p["count"] = [int(v) for v in p["count"]]
    W, D, L = float(p["W"]), float(p["D"]), float(p["L"])
    pts, tris, m, rim, reg = tube_layout(p)
    N = len(pts)
    rim_set = set(rim)
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else AF._yawq(float(params.get("yaw_deg", 0.0)))
    rad = float(p["radius"])
    if p["lying"]:          # on the wide -D/2 face: bag z -> world -y (before yaw), bag y -> world z
        q = _qmul(q, np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]))
        o = o + np.array([0.0, 0.0, D / 2 + rad])
    else:
        o = o + np.array([0.0, 0.0, rad + 0.0005])
    R = _quat_mat(q)
    mv = float(p["film_mass"]) / N
    I = mv * 0.004 ** 2 / 6.0
    inert = f'<inertial pos="0 0 0" mass="{mv:.7g}" diaginertia="{I:.4g} {I:.4g} {I:.4g}"/>'
    Il = float(p["lip_inertia"])        # chosen (numerical): a ring vertex's rotational inertia (its rotation carries no
    lip_inert = f'<inertial pos="0 0 0" mass="{mv:.7g}" diaginertia="{Il:.4g} {Il:.4g} {Il:.4g}"/>'   # geometry; keeps a freed ball from spinning up)
    bodies = []
    for k in range(N):
        if k in rim_set:
            continue
        pw = o + R @ pts[k]
        bodies.append(f'<body name="{name}_{k}" pos="{fv(pw)}">{inert}'
                      f'<joint name="{name}_{k}_x" type="slide" axis="1 0 0"/>'
                      f'<joint name="{name}_{k}_y" type="slide" axis="0 1 0"/>'
                      f'<joint name="{name}_{k}_z" type="slide" axis="0 0 1"/></body>')
    # ---- the top cell (frame = bag frame shifted to the cut line, z up) -------------------------------------------
    top = f"{name}_top"
    top_pos = o + R @ np.array([0.0, 0.0, L])
    th, fh, tt, gap = float(p["top_h"]), float(p["fin_h"]), float(p["top_t"]), float(p["top_gap"])
    tm = float(p["top_mass"])
    ts = f'{TOP_BITS} condim="3" friction="{f(p["friction"])} 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"'
    zc = gap + th / 2
    hz = th / 2
    walls = [("wb", [0, -D / 2, zc], [W / 2, tt / 2, hz]), ("wf", [0, D / 2, zc], [W / 2, tt / 2, hz]),
             ("wl", [-W / 2, 0, zc], [tt / 2, D / 2, hz]), ("wr", [W / 2, 0, zc], [tt / 2, D / 2, hz]),
             ("lid", [0, 0, gap + th], [W / 2, D / 2, tt / 2]), ("fin", [0, 0, gap + th + fh / 2], [W / 2, tt / 2, fh / 2])]
    wm = tm / len(walls)
    top_geoms = "".join(f'<geom name="{top}_{g}" type="box" pos="{fv(c)}" size="{fv(s)}" mass="{wm:.6g}" {ts} '
                        f'rgba="{fv(p["top_rgba"])}"/>' for g, c, s in walls)
    # ---- interfaces: one per top-ring vertex ------------------------------------------------------------------------
    nl = int(p["n_lig"])
    sigma, kappa, tf = float(p["sigma"]), float(p["kappa"]), float(p["t_film"])
    rf, fhh, fsr = float(p["fiber_r"]), float(p["fiber_h"]), float(p["fiber_solref"])
    ring_local = np.array([pts[k] - np.array([0.0, 0.0, L]) for k in rim])        # top frame
    ifs, fibers_xml, lips, n_ligs, spacing = [], [], [], [], []
    for c, k in enumerate(rim):
        P0 = ring_local[c]
        h1 = (ring_local[(c - 1) % m] - P0) / 2
        h2 = (ring_local[(c + 1) % m] - P0) / 2
        lp = np.array([P0 + h1 * ((i + 0.5) / (nl // 2)) for i in range(nl // 2)][::-1] +
                      [P0 + h2 * ((i + 0.5) / (nl // 2)) for i in range(nl // 2)])
        sp = (np.linalg.norm(h1) + np.linalg.norm(h2)) / nl
        spacing.append(sp)
        area = np.full(nl, tf * sp)
        anchor = P0
        K, Kr = bond_stiffness(area, lp, anchor, kappa)
        a_s, a_b = K / OMEGA_MAX ** 2, max(Kr, 1e-9) / OMEGA_MAX ** 2
        d_s, d_b = 2 * ZETA * math.sqrt(K * a_s), 2 * ZETA * math.sqrt(max(Kr, 1e-9) * a_b)
        cn = f"{name}_{k}"
        jn = [f"{cn}_s{ax}" for ax in "xyz"]
        jb = f"{cn}_b"
        joints = "".join(f'<joint name="{j}" type="slide" axis="{ax}" stiffness="{K_REF}" armature="{a_s:.6g}" '
                         f'damping="{d_s:.6g}"/>' for j, ax in zip(jn, ("1 0 0", "0 1 0", "0 0 1")))
        joints += (f'<joint name="{jb}" type="ball" stiffness="{K_REF}" armature="{a_b:.6g}" damping="{d_b:.6g}"/>')
        lips.append(f'<body name="{cn}" pos="{fv(P0)}">{lip_inert}{joints}</body>')
        fibs = [f"{cn}_f{i}" for i in range(nl)]
        for g, qq in zip(fibs, lp):
            fibers_xml.append(
                f'<geom name="{g}" type="capsule" fromto="{fv([qq[0], qq[1], -fhh])} {fv([qq[0], qq[1], fhh])}" '
                f'size="{f(rf)}" mass="0" contype="0" conaffinity="{FIBER_BIT}" condim="3" priority="2" '
                f'friction="{f(p["fiber_mu"])} 0.005 0.0001" solref="{fsr:.6g} 1" solimp="0.95 0.99 0.001" group="0" '
                f'rgba="0.9 0.2 0.2 0.5"/>')
        ifs.append(Interface(key=cn, parent=top, child=cn, slides=jn, ball=jb, anchor=anchor.tolist(), normal_axis=2,
                             pts=lp, area=area, sigma=np.full(nl, sigma), fibers=fibs))
        n_ligs.append(nl)
    It = float(p["top_inertia"])       # B10 opt-in (numerical): the top's rotational inertia (0 = from its geoms)
    top_inert = (f'<inertial pos="0 0 {f(zc)}" mass="{f(tm)}" diaginertia="{It:.4g} {It:.4g} {It:.4g}"/>' if It > 0 else "")
    top_xml = (f'<body name="{top}" pos="{fv(top_pos)}" quat="{fv(q)}">{top_inert}<freejoint name="{top}_free"/>'
               + top_geoms + "".join(fibers_xml) + "".join(lips) + "</body>")
    blades = []
    for b in blades_decl:
        blades += strand_blades(str(b["scissors"]), {"blade": b["blade"]}, float(b.get("edge_width", EDGE_WIDTH)))
    hook = FractureHook(name, ifs, blades, kappa=kappa, delta=tf)
    # ---- the flex --------------------------------------------------------------------------------------------------
    sr = p["contact_solref"]
    flex = (f'<flex name="{name}" dim="2" radius="{f(rad)}" rgba="{fv(p["rgba"])}" '
            f'body="{" ".join(f"{name}_{k}" for k in range(N))}" '
            f'element="{" ".join(str(int(v)) for v in np.asarray(tris).ravel())}">'
            f'<contact condim="3" friction="{f(p["friction"])} 0.005 0.0001" priority="1" solref="{fv(sr)}" '
            f'solimp="0.99 0.999 0.001" {FILM_BITS} selfcollide="{p["selfcollide"]}"/></flex>')
    equality = (f'<flex name="{name}_edges" flex="{name}" solref="{fv(p["edge_solref"])}" '
                f'solimp="0.99 0.999 0.001"/>')
    # ---- logging / constants --------------------------------------------------------------------------------------
    top_marks = np.vstack([ring_local + np.array([0, 0, gap + th / 2]), ring_local + np.array([0, 0, gap + th + fh])])
    back, front = grid_maps(p, m)
    nx, ny = p["count"]
    col_ifs = {i: sorted({rim.index(back[i][ny - 1]), rim.index(front[i][ny - 1])}) for i in range(nx)}
    names = [f"{name}_{k}" for k in range(N)] + [top]
    nx_, ny_ = p["count"]
    frame_v = (ny_ // 2) * m + nx_ // 2       # the frame: the -D/2 wall's middle vertex, mid-length (lying: under the
    ctr = frame_v                             # pasta on the table, the stillest vertex; the bottom fan's centre drifted 4.8 mm)
    c: dict[str, Any] = {
        "entity": name, "kind": "bag", "builder": "b9_pasta_bag", "flex": name, "style": "open_box_sealed_top",
        "size": [W, L + gap + th + fh], "tube": {"W": W, "D": D, "L": L}, "count": [nx, ny + 2],
        "mass": float(p["film_mass"]) + tm, "regions": {**reg, "top_ring": rim},
        "grid": {"back": back, "front": front}, "dy": L / (ny - 1),
        "aabb": [[-W / 2, -D / 2, 0.0], [W / 2, D / 2, L]], "frame_vertex": int(frame_v), "rest_points": pts.tolist(),
        "top_body": top, "top_marks_local": top_marks.tolist(), "cut_line_z": L,
        "column_interfaces": col_ifs,
        "vertex_order": "extra/<name>_verts = the N flex vertices (open_box order: ring r, position c -> r * m + c; "
                        "the bottom centre last), then 2 x m points on the top cell",
        "parts": [top],
        "fracture": {
            "model": "the tube's top ring hangs on the sealed top cell by bonded ligaments, blade-pressure criterion "
                     "(hoigenbench/sim/objects/_f7_fracture.py, b9_pasta_bag.py)",
            "cell_bodies": [top] + [f"{name}_{k}" for k in rim], "interfaces": [i_.key for i_ in ifs],
            "n_ligaments": n_ligs, "lig_pitch": tf, "lig_spacing": [float(s) for s in spacing],
            "sigma_film_Pa": sigma, "kappa_N_m3": kappa, "cut_force_per_ligament_N": sigma * EDGE_WIDTH * tf,
            "blades": [{"body": b.body, "geoms": list(b.geoms), "edge_width": b.edge_width} for b in blades],
            "log_keys": [f"{name}_cut_intact", f"{name}_cut_sep", f"{name}_cut_p", f"{name}_cut_F"]
                        + [f"{name}_cut_if{k}" for k in range(len(ifs))],
            "labels": {"sigma_film": "sourced: tensile strength at break, MD, of cast polypropylene film, 7,000 psi = "
                                     "48 MPa (Transcendia CPPHS-F data sheet, ASTM D882; TD 5,500 psi); film "
                                     "thickness 50 um chosen (the ligament pitch: per-ligament force T x w_e)",
                       "lig_pitch": "chosen: the film thickness (the edge length one ply presents to the edge)",
                       "kappa": "chosen (numerical; not in the criterion)", "edge_width": "chosen (f8_strand)"}},
        "refs": ["1 lb dry pasta pillow pack ~20 x 28 cm (estimate); tube = the pour stand-in 0.14 x 0.06 x 0.22 m",
                 "cut: stress-driven fracture (rule 3f) along the tube's top ring (b9_pasta_bag.py)"]}
    entities = {name: names}
    consts = {name: c}
    hooks: list[Hook] = [hook, BagVertsHook(name, top_marks, hook)]   # law first, then the refresh
    xml = "".join(bodies) + top_xml
    parts_particles: list[str] = []
    if pasta:
        pp = {**PT.PARTICLE_DEFAULTS, "radius": float(pasta.get("radius", 0.006)),
              "friction": float(pasta.get("friction", 0.4)), "condim": 3, "rgba": (0.95, 0.85, 0.5, 1)}
        n = int(pasta.get("count", 300))
        pr = pp["radius"]
        sp = 2 * pr + 0.0012
        xs = np.arange(-W / 2 + pr + rad + 0.003, W / 2 - pr - rad - 0.003 + 1e-9, sp)
        ys = np.arange(-D / 2 + pr + rad + 0.003, D / 2 - pr - rad - 0.003 + 1e-9, sp)
        lat, z = [], 2 * rad + pr + 0.004
        if str(pasta.get("lattice", "grid")) == "hex":   # opt-in: staggered rows, for pieces of which
            # the square grid does not fit the tube (18 mm pieces: 3 rows across the 6 cm depth, 7 / 6 along the width)
            sp = 2 * pr + 0.0006
            dh = sp * math.sqrt(3.0) / 2
            nxa = int((W - 2 * (pr + rad + 0.001)) / sp + 1e-9) + 1
            nyr = int((D - 2 * (pr + rad + 0.001)) / dh + 1e-9) + 1
            xa = (np.arange(nxa) - (nxa - 1) / 2) * sp
            xb = xa[:-1] + sp / 2
            yr = (np.arange(nyr) - (nyr - 1) / 2) * dh
            k = 0
            while len(lat) < n:
                for j, yy in enumerate(yr):
                    for xx in (xa if (j + k) % 2 == 0 else xb):
                        if len(lat) < n:
                            lat.append([xx, yy, z])
                k += 1
                z += dh
        while len(lat) < n:
            for xx in xs:
                for yy in ys:
                    if len(lat) < n:
                        lat.append([xx, yy, z])
            z += sp
        lat_w = o + np.asarray(lat) @ R.T
        pn = str(pasta.get("name", "pasta"))
        pnames = PT.particle_names(pn, n)
        xml += PT.particle_bodies_xml(pnames, lat_w, float(pasta.get("mass_each", 0.0015)), pp)
        entities[pn] = pnames
        parts_particles = pnames
        consts[pn] = {"entity": pn, "kind": "particles", "count": n, "radius": pr,
                      "mass_each": float(pasta.get("mass_each", 0.0015)), "parts": []}
    return ObjectParts(name=name, worldbody=xml, equality=equality, deformable=flex, entities=entities,
                       object_frames={name: f"{name}_{ctr}"}, constants=consts, hooks=hooks,
                       particles=parts_particles, unlogged_self_contacts=parts_particles)
