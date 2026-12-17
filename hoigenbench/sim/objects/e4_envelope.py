"""Slittable No. 10 envelope with a tri-folded letter inside (ADL-022 open_envelope; 2026-11-21).

Why this model (tasks/open_envelope/source/feasibility.md): the paper is modelled as rigid plates; the
slit is a breakaway SEAM CHAIN on the envelope's OWN top fold, under the breakaway rule (tear / peel / snap:
joints between parts of one object that resist up to a sourced force and then give way, driven only by contact, the
parts staying connected) and the reuse of the shared M1 law (2026-11-14, its five
conditions). Nothing separates: each seam segment stays hinged to the envelope.

Envelope (entity `envelope`; frame = the centre of the bottom face lying flat, flap side up, +x along the long edge,
+y = the top (fold) edge, z up; the pocket is 0 < z < height, as the rubric reads it):
  * the root body: the front plate (address side, on the desk, full size), the back plate (flap side, up to the seam
    zone), the two side walls and the bottom wall (the glued side / bottom flaps);
  * the seam zone = the top D mm of the envelope (D covers the rubric's 15 mm band): N segments along x, each a body
    hinged to the root on the back plate's top edge line (axis +x), carrying the shared M1 breakaway law (peak at the
    sourced tear force, residual 0). A segment = a margin block (above the letter's zone) + the crease wall (full
    height at the fold) + a leading bead (a capsule along y on the top surface), so a blade pushed along the edge lifts it (contact-driven). Broken
    segments swing up freely and are pushed up by the letter on its way out (the law is free on the given-way side);
  * the corner bin at -x has no segment (the flap's unsealed corner where the opener's tip goes in).
Letter (entity `letter`; frame = the middle panel's bottom face centre; constants dims.size = [width, length, t]):
  three rigid panels (US letter thirds) on two crease hinges with a weak springback toward flat (MJCF passive spring:
  ordinary object physics, 2026-11-14); folded letter-style: the bottom third over the middle, the top third
  on top, the P0-P1 fold toward the envelope's top edge. Logged extra/letter_verts (12, 3): the 3 x 4 grid the rubric
  reads (index 3 v + u; u = 0 / 0.5 / 1 across the width, v = 0 / 1/3 / 2/3 / 1 along the length) on the mid-planes.

Sources and estimates (each labelled):
  * No. 10 envelope 104.8 x 241.3 mm (USPS / ANSI, U); US letter 215.9 x 279.4 mm, 75 g/m2 -> 4.5 g (ANSI/ASME Y14.1,
    catalog.d/A31.yaml); envelope 5 g (estimate, as catalog.d/A31.yaml).
  * Tear force at the slit front F_SLIT = 0.68 N: tear index of uncoated woodfree paper ~7.5 mN m2/g (typical 6-9,
    TAPPI T414 / ISO 1974 Elmendorf method, typical-value estimate, search recorded in feasibility.md) x 90 g/m2
    envelope stock. The per-segment peak torque TAU_PEAK is CALIBRATED by the envelope rig
    so the blade's along-edge force at a segment's break is F_SLIT (a5_juice's TAU_PEAK_CAL precedent).
  * Plate thickness 0.7 mm, letter panels 0.6 mm, pocket gap 4.6 mm (real paper ~0.1 mm: chosen for contact robustness;
    the gap admits the 2 mm opener blade above the letter, as a real envelope does).
  * Springback of a crease: a folded letter relaxes to ~25 deg open on the desk (chosen; k from the panel's weight).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _a5_breakaway as BA
from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

BITS = 'contype="16" conaffinity="17"'
PAPER = 'condim="4" friction="0.4 0.004 0.0001" solref="0.004 1" solimp="0.98 0.995 0.001"'   # paper-paper ~0.4 (est.)
SEAM = 'condim="4" friction="0.3 0.003 0.0001" solref="0.002 1" solimp="0.99 0.999 0.001"'    # stiffer: the blade must lift, not sink in

ENVELOPE: dict[str, Any] = {
    "L": 0.2413, "W": 0.1048,              # No. 10 (USPS / ANSI)
    "t": 0.0007, "height": 0.006,          # plate thickness, total height (chosen, see above)
    "D": 0.016,                            # seam zone depth from the top edge (covers the rubric's 15 mm band)
    "w_c": 0.004,                          # crease wall depth (chosen)
    "corner": 0.012,                       # the unsealed corner at -x (chosen: one 1 cm bin and a bit)
    "n_seg": 11,
    "ramp": 0.0035,                        # x of the leading bead's axis from the segment start (= its radius, chosen)
    "mass": 0.005, "seg_mass": 0.00012,    # 5 g (estimate); 0.12 g per seam segment (2 x 90 g/m2 x 21 x 16 mm, rounded up)
    "F_slit": 0.68,                        # N, tear index 7.5 mN m2/g x 90 g/m2 (estimate, see the docstring)
    "tau_peak": 0.0045,                    # N m per segment: CALIBRATED by envelope_rig.py --calibrate (see feasibility.md)
    "x_peak": 0.03, "soften": 0.10,        # rad: elastic travel to the peak, damage travel to residual 0 (chosen)
    "x_max": 2.9,                          # rad: a broken segment swings up to 166 deg (lands on the back plate)
    "rgba": [0.93, 0.91, 0.86, 1.0], "seam_rgba": [0.88, 0.85, 0.78, 1.0],
}
LETTER: dict[str, Any] = {
    "Wx": 0.2159, "Ly": 0.2794, "tl": 0.0006, "mass": 0.0045,   # ANSI letter, 75 g/m2
    "clear": 0.0005,                       # clearance to the bottom wall when inserted
    "phi_rest": 25.0,                      # deg: springback opening of a free fold (chosen)
    "rgba": [0.98, 0.98, 0.97, 1.0],
}


def seam_laws(name: str, p: dict) -> list[BA.YieldLaw]:
    return [BA.breakaway_law(f"{name}_s{k}_hinge", f"s{k}", float(p["tau_peak"]), x_peak=float(p["x_peak"]),
                             soften=float(p["soften"]), residual=0.0,
                             refs=[f"F_slit {p['F_slit']} N: tear index ~7.5 mN m2/g x 90 g/m2 (TAPPI T414 / ISO 1974 "
                                   "typical, estimate); tau_peak calibrated on an offline rig"])
            for k in range(1, int(p["n_seg"]) + 1)]


class LetterHook(Hook):
    """Logs extra/<letter>_verts (12, 3): the rubric's landmark grid, from the three panel bodies' poses."""

    def __init__(self, letter: str, pts: list[tuple[str, list[float]]]):
        self.letter, self.pts = letter, pts

    def bind(self, model, data) -> None:
        import mujoco
        self.bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b, _ in self.pts]
        self.loc = np.asarray([p for _, p in self.pts], float)

    def extra(self, model, data) -> dict[str, Any]:
        out = np.empty((len(self.pts), 3), np.float32)
        for i, b in enumerate(self.bid):
            out[i] = data.xpos[b] + data.xmat[b].reshape(3, 3) @ self.loc[i]
        return {f"{self.letter}_verts": out}


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


def _box(name, c, h, mass, style, quat=None):
    q = f' quat="{fv(quat)}"' if quat is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}"{q} size="{fv(h)}" mass="{f(mass)}" {style}/>'


def letter_xml(lname: str, lp: dict, pos: np.ndarray, quat: np.ndarray, folded: bool = True):
    """The letter as a free body (the middle panel P1) with P0 / P2 on crease hinges. Returns (xml, verts, consts)."""
    W, tl, m = float(lp["Wx"]), float(lp["tl"]), float(lp["mass"]) / 3
    a = float(lp["Ly"]) / 6                                           # half a third
    st = f'{PAPER} {BITS} rgba="{fv(lp["rgba"])}"'
    L3 = 2 * a
    phi = math.radians(float(lp["phi_rest"]))
    k_s = m * 9.81 * a * math.cos(phi) / (math.pi - phi)              # springback equilibrium at phi_rest open
    qf = math.pi if folded else 0.0
    damp = 2e-5
    # P0 hinge at (y = +a, z = 1.5 tl); unfolded geom y in [0, 2a], z in [-1.5 tl, -0.5 tl] relative
    p0 = (f'<body name="{lname}_p0" pos="0 {f(a)} {f(1.5 * tl)}">'
          f'<joint name="{lname}_foldA" type="hinge" axis="1 0 0" range="-0.05 {f(math.pi)}" stiffness="{f(k_s)}" '
          f'springref="0" damping="{f(damp)}" solreflimit="0.004 1"/>'
          + _box(f"{lname}_p0_g", [0, a, -tl], [W / 2, a, tl / 2], m, st) + '</body>')
    # P2 hinge at (y = -a, z = tl), axis -x; unfolded geom y in [-2a, 0], z in [-tl, 0] relative
    p2 = (f'<body name="{lname}_p2" pos="0 {f(-a)} {f(tl)}">'
          f'<joint name="{lname}_foldB" type="hinge" axis="-1 0 0" range="-0.05 {f(math.pi)}" stiffness="{f(k_s)}" '
          f'springref="0" damping="{f(damp)}" solreflimit="0.004 1"/>'
          + _box(f"{lname}_p2_g", [0, -a, -tl / 2], [W / 2, a, tl / 2], m, st) + '</body>')
    xml = (f'<body name="{lname}" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{lname}_free"/>'
           + _box(f"{lname}_p1_g", [0, 0, tl / 2], [W / 2, a, tl / 2], m, st) + p0 + p2 + '</body>')
    verts = []
    for v in range(4):
        for u in (0.0, 0.5, 1.0):
            x = (u - 0.5) * W
            if v == 0:
                verts.append((f"{lname}_p0", [x, 2 * a, -tl]))
            elif v == 1:
                verts.append((lname, [x, a, tl / 2]))
            elif v == 2:
                verts.append((lname, [x, -a, tl / 2]))
            else:
                verts.append((f"{lname}_p2", [x, -2 * a, -tl / 2]))
    init = {f"{lname}_foldA": [qf], f"{lname}_foldB": [qf]}
    c = {"entity": lname, "kind": "letter_trifold", "mass": float(lp["mass"]), "up_axis": [0, 0, 1],
         "dims": {"size": [W, float(lp["Ly"]), tl], "width": W, "length": float(lp["Ly"]), "panel": L3},
         "parts": [f"{lname}_p0", f"{lname}_p2"], "folds": {"A": f"{lname}_foldA", "B": f"{lname}_foldB"},
         "fold_spring_Nm_per_rad": k_s, "phi_rest_deg": float(lp["phi_rest"]), "panel_thickness": tl,
         "verts_key": f"{lname}_verts",
         "refs": ["ANSI/ASME Y14.1 letter 215.9 x 279.4 mm; 75 g/m2 -> 4.5 g",
                  "rigid panels 0.6 mm and the crease springback (25 deg free) are chosen (e4_envelope.py)"]}
    return xml, verts, c, init


@register("slit_envelope")
def build_slit_envelope(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    params = dict(params or {})
    lname = str(params.pop("letter", "letter"))
    folded = bool(params.pop("folded", True))
    with_letter = bool(params.pop("with_letter", True))
    p = {**ENVELOPE, **{k: v for k, v in params.items() if k in ENVELOPE}}
    lp = {**LETTER, **(params.get("letter_params") or {})}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    Lx, Wy, t, H, D, wc = (float(p[k]) for k in ("L", "W", "t", "height", "D", "w_c"))
    hx, hy = Lx / 2, Wy / 2
    tl = float(lp["tl"])
    z_s = t + 3 * tl + 0.0003                                          # margin underside: above the folded letter
    n = int(p["n_seg"])
    seg_m = float(p["seg_mass"])
    root_m = float(p["mass"]) - n * seg_m
    st = f'{PAPER} {BITS} rgba="{fv(p["rgba"])}"'
    ss = f'{SEAM} {BITS} rgba="{fv(p["seam_rgba"])}"'
    yb = hy - D                                                        # back plate's top edge = the seam hinge line
    # ---- root: front plate, back plate, side walls, bottom wall (masses split by area, roughly)
    g = [_box(f"{name}_front", [0, 0, t / 2], [hx, hy, t / 2], 0.45 * root_m, st),
         _box(f"{name}_back", [0, (-hy + yb) / 2, H - t / 2], [hx, (yb + hy) / 2, t / 2], 0.40 * root_m, st),
         _box(f"{name}_wall_l", [-hx + t / 2, (-hy + yb) / 2, H / 2], [t / 2, (yb + hy) / 2, (H - 2 * t) / 2],
              0.05 * root_m, st),
         _box(f"{name}_wall_r", [hx - t / 2, (-hy + yb) / 2, H / 2], [t / 2, (yb + hy) / 2, (H - 2 * t) / 2],
              0.05 * root_m, st),
         _box(f"{name}_wall_b", [0, -hy + t / 2, H / 2], [hx - t, t / 2, (H - 2 * t) / 2], 0.05 * root_m, st)]
    laws = seam_laws(name, p)
    x_a = -hx + float(p["corner"])
    ls = (hx - x_a) / n
    c_r = float(p["ramp"])
    dm = D - wc                                                        # margin depth
    segs, excl = [], []
    hm = H - z_s                                                       # margin height
    hc = H - t                                                         # crease wall height
    I_seg = seg_m * D ** 2 / 3
    for k in range(1, n + 1):
        x0 = x_a + (k - 1) * ls
        law = laws[k - 1]
        j = BA.joint_xml(law, "hinge", [1.0, 0.0, 0.0], float(p["x_max"]),
                         armature=BA.armature_for(law.k_e, I_seg), damping=2e-6)
        # in the segment frame (origin on the hinge line at x0): x along, y outward from the hinge, z down is negative
        mm = seg_m * 0.6
        gm = [_box(f"{name}_s{k}_m", [c_r + (ls - c_r) / 2, dm / 2, -hm / 2], [(ls - c_r) / 2, dm / 2, hm / 2], mm, ss),
              _box(f"{name}_s{k}_c", [c_r + (ls - c_r) / 2, dm + wc / 2, -hc / 2], [(ls - c_r) / 2, wc / 2, hc / 2],
                   seg_m * 0.3, ss)]
        # the leading bead: a capsule along y on the hinge line's height (the envelope's top surface), radius = the
        # margin's height, so a blade anywhere between the faces meets it below its axis and lifts the segment
        gm.append(f'<geom name="{name}_s{k}_bead" type="capsule" fromto="{f(c_r)} 0 0 {f(c_r)} {f(D)} 0" '
                  f'size="{f(hm)}" mass="{f(seg_m * 0.1)}" {ss}/>')
        segs.append(f'<body name="{name}_s{k}" pos="{fv([x0, yb, H])}">{j}' + "".join(gm) + '</body>')
        if k > 1:
            excl.append(f'<exclude body1="{name}_s{k - 1}" body2="{name}_s{k}"/>')
    env_xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{name}_free"/>'
               + "".join(g) + "".join(segs) + '</body>')
    hook = BA.BreakawayHook(name, laws)
    seg_names = [f"{name}_s{k}" for k in range(1, n + 1)]
    c = {"entity": name, "kind": "slit_envelope", "mass": float(p["mass"]), "up_axis": [0, 0, 1],
         "dims": {"size": [Lx, Wy, H], "length": Lx, "width": Wy, "height": H},
         "parts": seg_names, "seam": {"depth": D, "crease_depth": wc, "hinge_y": yb, "x_start": x_a, "seg_len": ls,
                                      "n": n, "z_margin": z_s, "corner_open": [-hx, x_a],
                                      "laws": [lw.as_constants() for lw in laws], "F_slit_N": float(p["F_slit"])},
         "plate_thickness": t,
         "refs": ["No. 10 envelope 104.8 x 241.3 mm (USPS / ANSI, U); 5 g (estimate)",
                  "seam chain: shared M1 law (_a5_breakaway.py), reused (2026-11-14); F_slit 0.68 N from a "
                  "typical tear index 7.5 mN m2/g x 90 g/m2 (estimate, TAPPI T414 / ISO 1974 method)"]}
    entities = {name: [name] + seg_names}
    frames = {name: name}
    consts = {name: c}
    hooks: list[Hook] = [hook]
    xml = env_xml
    init: dict[str, list[float]] = {}
    if with_letter:
        a = float(lp["Ly"]) / 6
        lpos_local = np.array([0.0, -hy + t + float(lp["clear"]) + a, t])
        lpos = pos + _rot(quat, lpos_local)
        lxml, verts, lc, init = letter_xml(lname, lp, lpos, quat, folded=folded)
        if folded:
            # the panels start folded: place the child bodies' initial angle via init_qpos (the composer applies it)
            pass
        xml += "\n" + lxml
        entities[lname] = [lname, f"{lname}_p0", f"{lname}_p2"]
        frames[lname] = lname
        consts[lname] = lc
        hooks.append(LetterHook(lname, verts))
        c["letter"] = lname
    return ObjectParts(name=name, worldbody=xml, contact="".join(excl), entities=entities, object_frames=frames,
                       constants=consts, hooks=hooks, init_qpos=init)
