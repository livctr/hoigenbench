"""Slittable No. 10 envelope on the shared stress-driven fracture law (ADL-022 open_envelope;
2026-11-22). Replaces the breakaway seam chain (e4_envelope.py, which jammed) by `_f7_fracture.FractureHook`
(audit rule 3f), unchanged.

**Model.** Rigid paper plates as e4_envelope (same frame, dims, letter: `letter_xml` / `LetterHook` reused). The root
body = the front plate (address side, on the desk), the back plate up to the seam line y_b = W/2 - D, the side walls
and the bottom wall. The top D mm of the flap side is split into N strip cells along x; strip k = a thin plate (the
back panel's top strip, z in [H - t, H]) + the crease wall (the top fold, y in [W/2 - w_c, W/2], full height). Each
strip is a CHILD CELL of the root on its own 3 slides + ball (the fracture interface), bonded at the FOLD: n_l
ligaments along x at the crease (area = caliper x pitch). Each ligament's fiber is a vertical capsule fixed to the
root at the crease, meeting ONLY the declared blade (the letter opener's blade, builder `f9_opener`). A ligament fails
iff the blade's contact force along its cutting direction F > sigma x w_e x delta (the law's criterion), with delta =
the paper caliper (the edge length the fold's single ply presents to the edge) and sigma = T / caliper, T the paper's
SOURCED tensile strength per width, so the force threshold T x w_e does not depend on the caliper estimate.
After its fold ligaments fail, a strip stays joined to the back panel along y_b by two permanent object-internal
connects (the uncut paper of the back panel's crease: a hinge line, never released) and rests on the front plate by
an explicit contact pair (its parent; MuJoCo filters parent-child contacts); so a slit strip can be lifted by the
letter on its way out, as the slit top of a real envelope opens. Nothing is pre-cut, nothing is timed.

Defaults (slit rig): ONE strip over the whole sealed edge (paper is
continuous along the fold: a partly slit edge stays bonded and cannot be opened; 11 strips each had to be lifted
separately and the letter's edge cannot push a strip open: friction lock), D = 26 mm (the finger must reach the
letter's top behind the back panel's edge), 55 ligaments (4.2 mm). Numerics: at the task default (dt 2 ms, solref
0.004) the 1-5 g paper parts are mushy under a fingertip (the pad sinks through the letter): the letter phases need
dt 0.5 ms with `solref` 0.001 (opt-in param; per-task numerics, 2026-11-21) and solver Newton (with CG
the strip's connects blow up after separation).

Collision bits: paper parts the opener's blade may push on (root plates, letter) carry conaffinity bit 64; the strips
do not (the blade passes the fold only by cutting it, as a strand's beads in f8_strand); the blade carries contype
32 (fibers) | 64 and conaffinity 1 (body, table).

Sources / estimates (labelled):
  * T = 7.2 kN/m: MD tensile strength of an 80 g/m2 kraft paper (Mondi Advantage Kraft White Print TDS, ISO 1924-3;
    a strong sack kraft, so a conservative (high) stand-in for envelope wove; CD 4.4 kN/m). Caliper 0.105 mm (chosen,
    cancels in the threshold). Edge width of a letter opener w_e = 0.2 mm (chosen, as f8_strand's scissors).
  * Per-ligament cut force T x w_e = 1.44 N.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ._f7_fracture import K_REF, OMEGA_MAX, ZETA, Blade, FractureHook, Interface, _exp_quat, _quat_mul, bond_stiffness
from ._geom import f, fv
from .base import BuildContext, Hook, ObjectParts, register
from .e4_envelope import ENVELOPE, LETTER, PAPER, LetterHook, _box, _rot, letter_xml
from .grasp_object import build_grasp_object

FIBER_BIT = 32
BLADE_BIT = 64                          # paper parts the opener's blade may push on (conaffinity)
ROOT_BITS = f'contype="16" conaffinity="{17 | BLADE_BIT}"'
STRIP_BITS = 'contype="16" conaffinity="17"'
T_TENSILE = 7200.0                      # N/m, sourced (see docstring)
CALIPER = 1.05e-4                       # m, chosen (cancels)
EDGE_WIDTH = 2.0e-4                     # m, chosen
KAPPA = 2.0e11                          # N/m^3, chosen (numerical; not in the criterion)

F9 = {**ENVELOPE, "D": 0.026, "n_seg": 1, "n_lig": 55, "fiber_r": 0.0016, "fiber_solref": 0.004, "sigma": T_TENSILE / CALIPER,
      "kappa": KAPPA, "caliper": CALIPER, "corner_side": -1, "strip_gap": 0.0001, "connect": 1, "pairs": 1, "backpair": 1, "connect_solref": 0.004, "solref": 0.004, "plate_gap": 0.0006,
      "strip_spring_deg": 0.0, "strip_spring_zero_deg": 90.0, "strip_spring_zeta": 0.3}


class StripCreaseHook(Hook):
    """Opt-in (param strip_spring_deg > 0; 2026-12-03): a crease springback on each CUT strip's hinge
    line (the parent's x axis), as a separate object mechanism next to the unchanged FractureHook (it runs after it in
    the hook list and never touches the law's state). Once the law reports an interface separated (and so holds that
    strip's joints at zero force), the strip's ball joint reference is set so that it feels the opening torque
    k (th0 - th) - c w, th = the strip's rotation about x (0 = flat, + = free end up), w its rate. k is set from the
    strip's own weight so that it rests at strip_spring_deg open on the desk (as e4's letter creases, phi_rest 25 deg);
    th0 = strip_spring_zero_deg (default 90: a strip pushed past 90 deg stays open, as in v2). Before separation it does
    nothing (the slit is unchanged). Logs extra/<o>_strip<k>_deg."""

    def __init__(self, obj: str, frac: FractureHook, spring: dict):
        self.obj, self.frac, self.spring = obj, frac, dict(spring)
        self.th: list[float] = []

    def bind(self, model, data) -> None:
        self.th = [0.0] * len(self.frac.ifs)

    def reset(self, model, data) -> None:
        self.before_step(model, data)

    def before_step(self, model, data) -> None:
        k, th0, c = (float(self.spring[x]) for x in ("k", "th0", "c"))
        qs = model.qpos_spring
        for i, d in enumerate(getattr(self.frac, "I", [])):
            bq = d["bq"]
            q = np.array(data.qpos[bq:bq + 4])
            s = 1.0 if q[0] >= 0 else -1.0
            th = 2.0 * math.atan2(s * q[1], s * q[0])
            self.th[i] = th
            if not self.frac.sep[i]:
                continue
            tau = k * (th0 - th) - c * float(data.qvel[d["bd"]])
            qs[bq:bq + 4] = _quat_mul(q, _exp_quat(np.array([tau / d["kb"], 0.0, 0.0])))

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.obj}_strip{i}_deg": math.degrees(t) for i, t in enumerate(self.th)}


@register("f9_opener")
def build_f9_opener(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """grasp_object (catalog letter_opener) whose blade geom meets the envelope's fibers (32) and plates (64) and the
    body / table (conaffinity 1), but not the uncut strips. constants[name]['blade'] = the Blade declaration data."""
    out = build_grasp_object(name, params, ctx)
    g = f"{name}_blade"
    mt = re.search(rf'<geom name="{re.escape(g)}"[^>]*/>', out.worldbody)
    if mt is None:
        raise ValueError(f"f9_opener: no geom {g}")
    s = mt.group(0)
    s2 = re.sub(r'contype="\d+"', f'contype="{FIBER_BIT | BLADE_BIT}"', s)
    s2 = re.sub(r'conaffinity="\d+"', 'conaffinity="1"', s2)
    out.worldbody = out.worldbody.replace(s, s2)
    # the catalog blade: box half [0.065, 0.009, 0.001] at x 0.05: tip face at x 0.115, cutting toward +x (tip first)
    out.constants[name]["blade"] = {"geoms": [g], "p0": [0.115, -0.009, 0.001], "p1": [0.115, 0.009, 0.001],
                                    "cut_dir": [1.0, 0.0, 0.0], "edge_width": EDGE_WIDTH,
                                    "note": "the tip (point first along the fold); edge width chosen (f9_envelope)"}
    out.constants[name]["builder"] = "f9_opener"
    return out


def opener_blade(obj: str, b: dict | None = None) -> Blade:
    b = b or {}
    return Blade(body=obj, geoms=[f"{obj}_blade"], p0=b.get("p0", [0.115, -0.009, 0.001]),
                 p1=b.get("p1", [0.115, 0.009, 0.001]), cut_dir=b.get("cut_dir", [1.0, 0.0, 0.0]),
                 edge_width=float(b.get("edge_width", EDGE_WIDTH)))


@register("f9_slit_envelope")
def build_f9_slit_envelope(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """params: e4 ENVELOPE keys + n_lig, sigma, kappa, fiber_r, fiber_solref; blades: [{object: <opener>}];
    letter / folded / with_letter / letter_params as e4."""
    params = dict(params or {})
    lname = str(params.pop("letter", "letter"))
    folded = bool(params.pop("folded", True))
    with_letter = bool(params.pop("with_letter", True))
    p = {**F9, **{k: v for k, v in params.items() if k in F9}}
    lp = {**LETTER, **(params.get("letter_params") or {})}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    Lx, Wy, t, H, D, wc = (float(p[k]) for k in ("L", "W", "t", "height", "D", "w_c"))
    hx, hy = Lx / 2, Wy / 2
    n, nl = int(p["n_seg"]), int(p["n_lig"])
    seg_m = float(p["seg_mass"])
    root_m = float(p["mass"]) - n * seg_m
    rs = f'{PAPER} {ROOT_BITS} rgba="{fv(p["rgba"])}"'
    ss = f'{PAPER} {STRIP_BITS} rgba="{fv(p["seam_rgba"])}"'
    yb = hy - D
    root = [_box(f"{name}_front", [0, 0, t / 2], [hx, hy, t / 2], 0.45 * root_m, rs),
            _box(f"{name}_back", [0, (-hy + yb) / 2, H - t / 2], [hx, (yb + hy) / 2, t / 2], 0.40 * root_m, rs),
            _box(f"{name}_wall_l", [-hx + t / 2, (-hy + yb) / 2, H / 2], [t / 2, (yb + hy) / 2, (H - 2 * t) / 2],
                 0.05 * root_m, rs),
            _box(f"{name}_wall_r", [hx - t / 2, (-hy + yb) / 2, H / 2], [t / 2, (yb + hy) / 2, (H - 2 * t) / 2],
                 0.05 * root_m, rs),
            _box(f"{name}_wall_b", [0, -hy + t / 2, H / 2], [hx - t, t / 2, (H - 2 * t) / 2], 0.05 * root_m, rs)]
    side = int(p["corner_side"])                     # -1: the unsealed corner (blade entry) at -x
    corner = float(p["corner"])
    xs0, xs1 = (-hx + corner, hx) if side < 0 else (-hx, hx - corner)
    ls = (xs1 - xs0) / n
    pitch = ls / nl
    yc = hy - wc / 2                                 # the fold (crease) line
    zc = H / 2
    rf = float(p["fiber_r"])
    gap = float(p["strip_gap"])
    sigma, kappa, cal = float(p["sigma"]), float(p["kappa"]), float(p["caliper"])
    area = np.full(nl, cal * pitch)
    fsr = float(p["fiber_solref"])
    fiber_xml, strips, ifs, pairs, eq = [], [], [], [], []
    for k in range(n):
        x0 = xs0 + k * ls
        xm = x0 + ls / 2
        cname = f"{name}_s{k + 1}"
        anchor = np.array([xm, yc, zc])
        pts = np.array([[x0 + (i + 0.5) * pitch, yc, zc] for i in range(nl)])
        K, Kr = bond_stiffness(area, pts, anchor, kappa)
        a_s, a_b = K / OMEGA_MAX ** 2, Kr / OMEGA_MAX ** 2
        d_s, d_b = 2 * ZETA * math.sqrt(K * a_s), 2 * ZETA * math.sqrt(Kr * a_b)
        jn = [f"{cname}_s{ax}" for ax in "xyz"]
        jb = f"{cname}_b"
        joints = "".join(f'<joint name="{j}" type="slide" axis="{axv}" pos="{fv(anchor)}" stiffness="{K_REF}" '
                         f'armature="{a_s:.6g}" damping="{d_s:.6g}"/>' for j, axv in zip(jn, ("1 0 0", "0 1 0", "0 0 1")))
        joints += (f'<joint name="{jb}" type="ball" pos="{fv(anchor)}" stiffness="{K_REF}" armature="{a_b:.6g}" '
                   f'damping="{d_b:.6g}"/>')
        fibs = [f"{cname}_f{i}" for i in range(nl)]
        for g, q in zip(fibs, pts):
            fiber_xml.append(
                f'<geom name="{g}" type="capsule" fromto="{fv([q[0], yc, t + rf])} {fv([q[0], yc, H + rf])}" '
                f'size="{f(rf)}" mass="0" contype="0" conaffinity="{FIBER_BIT}" condim="3" priority="2" '
                f'friction="0.3 0.005 0.0001" solref="{fsr:.6g} 1" solimp="0.95 0.99 0.001" group="0" '
                f'rgba="{fv(p["seam_rgba"])}"/>')        # visible (group 0) like f7 / f8 fibers: audit hidden_collider
        pg = float(p["plate_gap"])                    # the strip plate starts pg past the hinge line (its corner
        gp = _box(f"{cname}_p", [xm, (yb + pg + hy - wc) / 2, H - t / 2], [ls / 2, (hy - wc - yb - pg) / 2, t / 2],
                  seg_m * 0.5, ss)                    # must not dig into the back plate's edge as it swings up)
        gcw = _box(f"{cname}_c", [xm, yc, (t + gap + H) / 2], [ls / 2, wc / 2, (H - t - gap) / 2], seg_m * 0.5, ss)
        strips.append(f'<body name="{cname}">{joints}{gp}{gcw}</body>')
        ifs.append(Interface(key=cname, parent=name, child=cname, slides=jn, ball=jb, anchor=anchor.tolist(),
                             normal_axis=1, pts=pts, area=area, sigma=np.full(nl, sigma), fibers=fibs))
        pairs.append(f'<pair geom1="{cname}_c" geom2="{name}_front" condim="3" friction="0.4 0.4 0.004 0.0001 0.0001" '
                     f'solref="0.004 1" solimp="0.95 0.99 0.001"/>')
        for gs in (("p", "c") if int(p["backpair"]) else ()):   # opt-in: a strip folded back lands on the back plate
            pairs.append(f'<pair geom1="{cname}_{gs}" geom2="{name}_back" condim="3" friction="0.4 0.4 0.004 0.0001 '
                         f'0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"/>')
        for xe in ((x0 + 0.1 * ls, x0 + 0.9 * ls) if int(p["connect"]) else ()):     # the back panel's uncut crease: a hinge line at y_b
            eq.append(f'<connect body1="{cname}" body2="{name}" anchor="{fv([xe, yb, H - t / 2])}" '
                      f'solref="{float(p["connect_solref"]):.6g} 1" solimp="0.95 0.99 0.001"/>')
    blades = [opener_blade(str(b["object"]), b) for b in (params.get("blades") or [])]
    spring = None
    if float(p["strip_spring_deg"]) > 0:              # opt-in: crease springback of a cut strip
        pg = float(p["plate_gap"])
        hzc = H - t / 2                               # the hinge line (the connects' anchors) at (y_b, hzc)
        parts = [(0.5 * seg_m, (yb + pg + hy - wc) / 2 - yb, 0.0, (hy - wc - yb - pg) / 2, t / 2),
                 (0.5 * seg_m, yc - yb, (t + gap + H) / 2 - hzc, wc / 2, (H - t - gap) / 2)]
        phi, th0 = math.radians(float(p["strip_spring_deg"])), math.radians(float(p["strip_spring_zero_deg"]))
        tau_g = 9.81 * sum(m_ * (dy * math.cos(phi) - dz * math.sin(phi)) for m_, dy, dz, _, _ in parts)
        k_sp = tau_g / (th0 - phi)
        I_sp = sum(m_ * (dy * dy + dz * dz + (a_ * a_ + b_ * b_) / 3) for m_, dy, dz, a_, b_ in parts)
        spring = {"k": k_sp, "th0": th0, "c": 2 * float(p["strip_spring_zeta"]) * math.sqrt(k_sp * I_sp),
                  "rest_deg": float(p["strip_spring_deg"]), "zero_deg": float(p["strip_spring_zero_deg"]), "I": I_sp}
    hook = FractureHook(name, ifs, blades, kappa=kappa, delta=cal)
    env_xml =(f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{name}_free"/>'
               + "".join(root) + "".join(fiber_xml) + "".join(strips) + '</body>')
    seg_names = [f"{name}_s{k + 1}" for k in range(n)]
    excl = "".join(f'<exclude body1="{seg_names[k - 1]}" body2="{seg_names[k]}"/>' for k in range(1, n))
    c: dict[str, Any] = {
        "entity": name, "kind": "slit_envelope", "builder": "f9_slit_envelope", "mass": float(p["mass"]),
        "up_axis": [0, 0, 1], "dims": {"size": [Lx, Wy, H], "length": Lx, "width": Wy, "height": H},
        "parts": seg_names, "plate_thickness": t,
        "seam": {"depth": D, "crease_depth": wc, "hinge_y": yb, "fold_y": yc, "x_range": [xs0, xs1], "seg_len": ls,
                 "n": n, "corner_side": side},
        "fracture": {
            "model": "bonded strip lattice at the top fold, blade-pressure criterion (hoigenbench/sim/objects/"
                     "_f7_fracture.py, f9_envelope.py)",
            "cell_bodies": [name] + seg_names, "interfaces": [i_.key for i_ in ifs], "n_ligaments": [nl] * n,
            "lig_pitch": cal, "lig_spacing_x": pitch, "sigma_paper_Pa": sigma, "kappa_N_m3": kappa,
            "cut_force_per_ligament_N": sigma * EDGE_WIDTH * cal,
            "blades": [{"body": b.body, "geoms": list(b.geoms), "edge_width": b.edge_width} for b in blades],
            "log_keys": [f"{name}_cut_intact", f"{name}_cut_sep", f"{name}_cut_p", f"{name}_cut_F"]
                        + [f"{name}_cut_if{k}" for k in range(n)],
            "labels": {"sigma_paper": "sourced: T / caliper with T = 7.2 kN/m, MD tensile strength of 80 g/m2 kraft "
                                      "paper (Mondi Advantage Kraft White Print TDS, ISO 1924-3; a high stand-in for "
                                      "envelope wove); caliper 0.105 mm chosen, cancels in the force threshold T x w_e",
                       "lig_pitch": "chosen: the paper caliper (the edge length one ply presents)",
                       "kappa": "chosen (numerical; not in the criterion)", "edge_width": "chosen"}},
        "refs": ["No. 10 envelope 104.8 x 241.3 mm (USPS / ANSI, U); 5 g (estimate)",
                 "slit: stress-driven fracture (rule 3f) at the top fold; strips stay hinged to the back panel by "
                 "permanent object-internal connects (f9_envelope.py)"]}
    if spring is not None:
        c["strip_spring"] = {**spring, "label": "chosen: crease springback of the cut strip after "
                             "separation, rest angle as e4's letter creases (phi_rest 25 deg), k from the strip's own weight; "
                             "passive spring through the ball joint's reference; logged extra/<o>_strip0_deg"}
    entities = {name: [name] + seg_names}
    frames = {name: name}
    consts = {name: c}
    hooks: list[Hook] = [hook] + ([StripCreaseHook(name, hook, spring)] if spring is not None else [])
    xml = env_xml
    init: dict[str, list[float]] = {}
    if with_letter:
        a = float(lp["Ly"]) / 6
        dxl = float(lp.get("dx", 0.0))   # opt-in: the letter's offset along x inside the envelope
        lpos = pos + _rot(quat, np.array([dxl, -hy + t + float(lp["clear"]) + a, t]))
        lxml, verts, lc, init = letter_xml(lname, lp, lpos, quat, folded=folded)
        lxml = lxml.replace('contype="16" conaffinity="17"', ROOT_BITS)     # the blade rides on the letter
        xml += "\n" + lxml
        entities[lname] = [lname, f"{lname}_p0", f"{lname}_p2"]
        frames[lname] = lname
        consts[lname] = lc
        hooks.append(LetterHook(lname, verts))
        c["letter"] = lname
    contact, equality = excl + ("".join(pairs) if int(p["pairs"]) else ""), "".join(eq)
    sr = float(p["solref"])
    if sr != 0.004:   # opt-in (per-task numerics, small sim_dt): every paper / fiber / pair / connect time constant
        xml, contact, equality = (x.replace('solref="0.004 1"', f'solref="{sr:.6g} 1"') for x in (xml, contact, equality))
        c["contact_solref"] = sr
    return ObjectParts(name=name, worldbody=xml, contact=contact, equality=equality,
                       entities=entities, object_frames=frames, constants=consts, hooks=hooks, init_qpos=init)
