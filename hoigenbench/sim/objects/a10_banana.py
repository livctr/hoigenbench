"""Peelable banana for ADL-002 "Peel a banana" (tasks/peel_banana; 2026-11-14).

Mechanism kinds M2 + M3 of the breakaway / peel design (2026-11-14: peel laws on an object's own joints, driven only
by contact, the parts staying connected). Two
free bodies from one scene item:

* `<name>` = the PEEL: the base cup (blossom end) is the logged body; three flaps (a, b, c) are each a chain of two
  rigid strips (lower `<name>_<k>L`, upper `<name>_<k>U`), the lower hinged to the cup's rim, the upper to the lower's
  top, every hinge on the shared peel law (hoigenbench/sim/objects/_a5_breakaway.py `peel_law`). Flap a carries the
  stem and the end cap; flaps b and c carry a short tab at their split top end (the edge a person pinches).
* `<name>_flesh` = the FLESH: a free capsule sitting in the closed peel (M3: held only by geometry and friction; no
  attachment, so the pulp-to-peel adhesion at the base is zero, a stated gap).

Shape and mass (a straight stand-in: the curvature is dropped; a hexagonal cross-section, as bananas are ridged):
* Flesh 118 g: USDA FoodData Central SR Legacy 09040, banana raw, "1 medium (7 to 7-7/8 in long) = 118 g" (edible
  portion). Peel 66 g: the same entry's refuse, 36 % (skin) -> whole 184 g, peel 0.36 x 184 = 66 g (derived).
* Flesh: a six-sided prism (apothem 15.5 mm, tapered ends), 160 mm long: 118 g at ~0.98 g/cm3 (estimate) -> ~120 cm3
  (derived; a round capsule rolled inside the six-sided peel at rest).
* Peel 3 mm thick (estimate, ripe Cavendish 2-4 mm), 1 mm clearance to the flesh (chosen, contact numerics); overall
  ~197 mm with the stem (USDA medium 178-200 mm along the curve).
* Friction: peel outside 0.5 (estimate), flesh 0.4 (estimate; moist pulp). Mabuchi et al. 2012 (Tribology Online
  7(3):147-151) measured 0.066 for the peel's INNER face on linoleum (not the faces modelled here).

Laws (hinge torques; estimates, search recorded in tasks/peel_banana/source/feasibility.md section 3: no published
banana strip-peel or stem-snap force was found; CIRAD's peel puncture hardness 20-80 N is an upper bound on the
peel's strength, not its adhesion):
* steady peel P = 25 N/m of strip width (estimate: ~1 N to pull a 38 mm strip down) -> per segment
  peel_torque(P, w, l) = 2 P w l / pi (derived, energy-equivalent through 90 deg);
* the stem snap F_snap = 5 N at the stem (estimate): flap a's two hinges start with an onset torque F_snap x the
  lever from that hinge to the stem's middle, so pulling the stem with ~5 N splits the peel whichever hinge goes first;
* flaps b and c: onset 3 x steady (chosen: holds the flesh's weight on a closed flap held sideways with margin 2,
  source/feasibility.md section 3), then steady;
* elastic travel before the onset 0.02 rad, onset softening over 0.15 rad, steady over the hinge's peel travel, then
  free (each segment is "peeled" once its damage passed the travel). Armature armature_for(k_e) (numerical, chosen).
  Logged: extra/<name>_<k><L|U>_{x, xp, broken, tau}.

Frame: the banana lies along local +x (stem at +x), the hexagon's flat bottom face on z = 0, the axis at z = 19.5 mm,
x = 0 near the middle. Bitmasks contype 16 / conaffinity 17 (as the other props).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _a5_breakaway as BA
from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

BITS = 'contype="16" conaffinity="17"'
PEEL = 'condim="4" friction="0.5 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"'
FLESH = 'condim="4" friction="0.4 0.004 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"'

BANANA: dict[str, Any] = {
    "flesh_r": 0.0155, "flesh_len": 0.160, "flesh_mass": 0.118, "peel_mass": 0.066, "t": 0.003, "gap": 0.001,
    "x_b": -0.095, "cup_floor": 0.008, "cup_len": 0.025, "seg_len": 0.072, "cap_t": 0.003, "stem_len": 0.022,
    "stem_r": 0.0045, "tab_len": 0.008, "tab_w": 0.008,
    "P_peel": 25.0, "F_snap": 5.0, "onset_mult_bc": 3.0, "x_peak": 0.02, "onset_soften": 0.15,
    "travel_L": 1.75, "travel_U": 1.75, "range_L": 2.9, "range_U": 3.05,
    "a_post_split_mult": None,   # v6 opt-in: after flap a split at one hinge, its other hinge peels with onset
                                 # mult x steady (as b / c) instead of keeping the stem-snap onset; None = the old law
    "band_k": 0.0,               # v6 opt-in: a yielded hinge closing below its set is resisted by the peeled band's
                                 # bending stiffness EI / seg_len (N m / rad; 0 = closes freely, the old law)
    "rgba": (0.93, 0.82, 0.25, 1.0), "flesh_rgba": (0.97, 0.94, 0.78, 1.0), "stem_rgba": (0.45, 0.38, 0.2, 1.0)}
FLAPS = {"a": 60.0, "b": 180.0, "c": -60.0}          # flap centre-line angles (deg) in the (y, z) plane
FACES = {"a": (30.0, 90.0), "b": (150.0, 210.0), "c": (-90.0, -30.0)}


def geometry(p: dict) -> dict:
    t, gap, r = float(p["t"]), float(p["gap"]), float(p["flesh_r"])
    a_in = r + gap
    a_out = a_in + t
    a_mid = a_in + t / 2
    r_v = a_out / math.cos(math.radians(30))
    x_b = float(p["x_b"])
    x_c = x_b + float(p["cup_len"])
    x_m = x_c + float(p["seg_len"])
    x_t = x_m + float(p["seg_len"])
    return {"a_in": a_in, "a_out": a_out, "a_mid": a_mid, "side": 2 * a_mid * math.tan(math.radians(30)), "r_v": r_v,
            "z_ax": a_out, "x_b": x_b, "x_f": x_b + float(p["cup_floor"]), "x_c": x_c, "x_m": x_m, "x_t": x_t,
            "x_stem": x_t + float(p["cap_t"]) + float(p["stem_len"]) / 2}


def _er(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([0.0, math.cos(a), math.sin(a)])


def _qx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([math.cos(a / 2), math.sin(a / 2), 0.0, 0.0])


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = float(q[0]), np.asarray(q[1:], float)
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def laws(name: str, p: dict, G: dict) -> dict[str, BA.YieldLaw]:
    """The six hinge laws (key '<k>L' / '<k>U')."""
    w = 2 * G["side"]                                            # strip width: two faces
    l = float(p["seg_len"])
    tau_s = BA.peel_torque(float(p["P_peel"]), w, l)
    refs = ["steady peel 25 N/m: estimate (no published banana strip-peel force; search in feasibility.md s.3)",
            "stem snap 5 N: estimate (same search)", "peel_torque: energy-equivalent 2 P w l / pi (derived)"]
    out = {}
    stem_x = G["x_stem"]
    for k in FLAPS:
        for seg, xh in (("L", G["x_c"]), ("U", G["x_m"])):
            if k == "a":
                lever = math.hypot(stem_x - xh, G["r_v"])        # hinge -> the stem's middle
                onset = float(p["F_snap"]) * lever
            else:
                onset = float(p["onset_mult_bc"]) * tau_s
            travel = float(p["travel_" + seg])
            law = BA.peel_law(f"{name}_{k}{seg}", f"{k}{seg}", onset, tau_s, x_peak=float(p["x_peak"]),
                              onset=float(p["onset_soften"]), travel=travel, refs=refs)
            out[f"{k}{seg}"] = law
    return out


def _faces_xml(prefix: str, k: str, x0: float, x1: float, hinge: np.ndarray, G: dict, mass: float, style: str) -> str:
    """Two face boxes of flap k between x0 and x1, positions relative to the hinge point (body origin)."""
    out = []
    hx = (x1 - x0) / 2
    for j, ang in enumerate(FACES[k]):
        c = np.array([(x0 + x1) / 2, 0.0, 0.0]) + G["a_mid"] * _er(ang) - hinge
        out.append(f'<geom name="{prefix}_f{j}" type="box" pos="{fv(c)}" quat="{fv(_qx(ang))}" '
                   f'size="{f(hx)} {f((G["a_out"] - G["a_in"]) / 2)} {f(G["side"] / 2)}" '
                   f'mass="{f(mass / 2)}" {style}/>')
    return "\n      ".join(out)


class SplitGatedHook(BA.BreakawayHook):
    """v6: flap a's two hinges start with the stem-snap onset; once one of them has yielded past split_xp
    (the stem split the peel), the OTHER one switches to `post[seg]` (a b / c-like peel onset). Damage carries over."""

    def __init__(self, obj, laws, post, split_xp, band_k=0.0, set_xp=0.05):
        super().__init__(obj, laws)
        self.post, self.split_xp, self.band_k, self.set_xp = post, float(split_xp), float(band_k), float(set_xp)
        self.ia = {law.key: i for i, law in enumerate(self.laws) if law.key in ("aL", "aU")}

    def _apply(self, model, data) -> None:
        iL, iU = self.ia["aL"], self.ia["aU"]
        split = max(self.xp[iL], self.xp[iU]) >= self.split_xp
        for i, law in enumerate(self.laws):
            if split and law.key in self.post:
                other = iU if law.key == "aL" else iL
                if self.xp[other] >= self.split_xp:     # the hinge that did not split first (or both): post law
                    law = self.post[law.key]
            x = self._x(data, i)
            tau, self.xp[i] = BA.step_law(x, self.xp[i], law)
            if self.band_k > 0 and self.xp[i] >= self.set_xp and x < self.xp[i]:
                tau = -self.band_k * (self.xp[i] - x)    # the peeled band springs back toward its set (opening torque)
            self.tau[i] = tau
            q = float(data.qpos[self.qadr[i]])
            model.qpos_spring[self.qadr[i]] = q - law.sign * tau / self.k[i]


@register("peelable_banana")
def build_peelable_banana(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**BANANA, **(params or {})}
    G = geometry(p)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    L = laws(name, p, G)
    z_ax = G["z_ax"]
    ax = np.array([0.0, 0.0, z_ax])                                # the banana's axis offset in the body frame
    m_seg = (float(p["peel_mass"]) - 0.010 - 0.002) / 6            # 6 strips; cup 10 g; cap + stem 2 g (estimates)
    st = f'{PEEL} {BITS} rgba="{fv(p["rgba"])}"'
    # ---- the cup (root of the peel): a floor disc and six wall boxes, x_b .. x_c
    cup = [f'<geom name="{name}_floor" type="cylinder" pos="{f(G["x_b"] + p["cup_floor"] / 2)} 0 {f(z_ax)}" '
           f'quat="0.7071068 0 0.7071068 0" size="{f(G["a_out"])} {f(p["cup_floor"] / 2)}" mass="0.004" {st}/>']
    hx = (G["x_c"] - G["x_f"]) / 2
    for j, ang in enumerate(sorted(a for v in FACES.values() for a in v)):
        c = np.array([G["x_f"] + hx, 0.0, 0.0]) + G["a_mid"] * _er(ang) + ax
        cup.append(f'<geom name="{name}_w{j}" type="box" pos="{fv(c)}" quat="{fv(_qx(ang))}" '
                   f'size="{f(hx)} {f(p["t"] / 2)} {f(G["side"] / 2)}" mass="0.001" {st}/>')
    flaps = []
    excl = []
    for k, cdeg in FLAPS.items():
        er = _er(cdeg)
        axis = np.cross([1.0, 0.0, 0.0], er)                       # +q opens the flap outward
        hL = np.array([G["x_c"], 0.0, 0.0]) + G["r_v"] * er + ax  # lower hinge in the cup frame
        hU_rel = np.array([G["x_m"] - G["x_c"], 0.0, 0.0])        # upper hinge relative to the lower body
        lawL, lawU = L[f"{k}L"], L[f"{k}U"]
        IL = m_seg * float(p["seg_len"]) ** 2 / 3
        jL = BA.joint_xml(lawL, "hinge", axis, float(p["range_L"]), armature=BA.armature_for(lawL.k_e, IL),
                          damping=1e-4)
        jU = BA.joint_xml(lawU, "hinge", axis, float(p["range_U"]), armature=BA.armature_for(lawU.k_e, IL),
                          damping=1e-4)
        hU_abs = hL + hU_rel
        # face centres are computed around the axis line, then shifted by -(hinge - axis)
        facesL = _faces_xml(f"{name}_{k}L", k, G["x_c"], G["x_m"], hL - ax, G, m_seg, st)
        facesU = _faces_xml(f"{name}_{k}U", k, G["x_m"], G["x_t"], hU_abs - ax, G, m_seg, st)
        extra = ""
        if k == "a":   # the end cap (closes the top over the flesh) and the stem, on flap a's upper strip
            cap_c = np.array([G["x_t"] + p["cap_t"] / 2, 0.0, 0.0]) + ax - hU_abs
            stem_c = np.array([G["x_stem"], 0.0, 0.0]) + ax - hU_abs
            extra = (f'\n      <geom name="{name}_cap" type="cylinder" pos="{fv(cap_c)}" quat="0.7071068 0 0.7071068 0" '
                     f'size="{f(G["a_in"] - 0.0005)} {f(p["cap_t"] / 2)}" mass="0.001" {st}/>'
                     f'\n      <geom name="{name}_stem" type="capsule" pos="{fv(stem_c)}" quat="0.7071068 0 0.7071068 0" '
                     f'size="{f(p["stem_r"])} {f(p["stem_len"] / 2 - p["stem_r"])}" mass="0.001" {PEEL} {BITS} '
                     f'rgba="{fv(p["stem_rgba"])}"/>')
        else:          # the tab at the split top end (what a person pinches)
            tab_c = np.array([G["x_t"] + p["tab_len"] / 2, 0.0, 0.0]) + G["a_mid"] * er + ax - hU_abs
            extra = (f'\n      <geom name="{name}_{k}_tab" type="box" pos="{fv(tab_c)}" quat="{fv(_qx(cdeg))}" '
                     f'size="{f(p["tab_len"] / 2)} {f(p["t"] / 2)} {f(p["tab_w"] / 2)}" mass="0.0005" {st}/>')
        flaps.append(
            f'  <body name="{name}_{k}L" pos="{fv(hL)}">\n'
            f'    {jL}\n      {facesL}\n'
            f'    <body name="{name}_{k}U" pos="{fv(hU_rel)}">\n'
            f'      {jU}\n      {facesU}{extra}\n'
            f'    </body>\n'
            f'  </body>')
        excl.append(f'<exclude body1="{name}" body2="{name}_{k}U"/>')
    ks = list(FLAPS)
    for i in range(3):
        for j in range(i + 1, 3):
            for a in ("L", "U"):
                for b in ("L", "U"):
                    excl.append(f'<exclude body1="{name}_{ks[i]}{a}" body2="{name}_{ks[j]}{b}"/>')
    peel_xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
                f'  <freejoint name="{name}_free"/>\n  ' + "\n  ".join(cup) + "\n" + "\n".join(flaps) + "\n</body>")
    # ---- the flesh: a free capsule inside, its centre on the axis
    r, Lf = float(p["flesh_r"]), float(p["flesh_len"])
    xf0 = G["x_f"] + 0.0005
    xc = xf0 + Lf / 2
    # it starts resting on the bottom face (the banana lies on face -90 deg): no settling drop
    fpos = pos + _qrot(quat, np.array([xc, 0.0, z_ax - float(p["gap"]) + 1e-4]))
    fname = f"{name}_flesh"
    # a six-sided prism with tapered ends (a ridged banana; a round capsule rolled inside the six-sided peel at rest),
    # apothem = flesh_r, faces parallel to the peel's faces
    rv = r / math.cos(math.radians(30))
    rings = [(-Lf / 2, 0.55), (-Lf / 2 + 0.015, 1.0), (Lf / 2 - 0.015, 1.0), (Lf / 2, 0.55)]
    verts = [(x, s_ * rv * math.cos(math.radians(a)), s_ * rv * math.sin(math.radians(a)))
             for x, s_ in rings for a in (-60, 0, 60, 120, 180, 240)]
    assets = f'<mesh name="{fname}_mesh" vertex="{fv(np.asarray(verts).ravel())}"/>'
    flesh_xml = (f'<body name="{fname}" pos="{fv(fpos)}" quat="{fv(quat)}">\n'
                 f'  <freejoint name="{fname}_free"/>\n'
                 f'  <geom name="{fname}_g" type="mesh" mesh="{fname}_mesh" '
                 f'mass="{f(p["flesh_mass"])}" {FLESH} {BITS} rgba="{fv(p["flesh_rgba"])}"/>\n'
                 f'</body>')
    flap_c = {k: {"lower": f"{name}_{k}L", "upper": f"{name}_{k}U", "centre_deg": FLAPS[k],
                  "laws": {s: L[f"{k}{s}"].as_constants() for s in ("L", "U")},
                  "grip": ("stem" if k == "a" else "tab")} for k in FLAPS}
    c = {"entity": name, "kind": "banana_peel", "mass": float(p["peel_mass"]), "axis_local": [1.0, 0.0, 0.0],
         "up_axis": [0, 0, 1], "parts": [f"{name}_{k}{sg}" for k in FLAPS for sg in ("L", "U")],
         "flaps": flap_c, "flesh": fname, "axis_z_local": z_ax, "x_cup_top": G["x_c"], "x_mid": G["x_m"],
         "x_top": G["x_t"], "x_bottom": G["x_b"], "x_floor": G["x_f"], "stem_local": [G["x_stem"], 0.0, z_ax],
         "outer_apothem": G["a_out"], "seg_len": float(p["seg_len"]), "peel_N_per_m": float(p["P_peel"]),
         "F_snap_N": float(p["F_snap"]), "a_post_split_mult": p.get("a_post_split_mult"), "range_U": float(p["range_U"]),
         "refs": ["USDA FDC SR Legacy 09040 banana raw: 1 medium (7-7 7/8 in) = 118 g edible; refuse 36 % skin",
                  "peel 3 mm, frictions, peel / snap forces: estimates (feasibility.md s.3)"]}
    cf = {"entity": fname, "kind": "banana_flesh", "mass": float(p["flesh_mass"]), "radius": r, "shape": "hexagonal prism", "length": Lf,
          "axis_local": [1.0, 0.0, 0.0], "up_axis": [0, 0, 1], "peel": name, "parts": [],
          "refs": ["USDA FDC SR Legacy 09040: 118 g edible portion of a medium banana"]}
    entities = {name: [name], fname: [fname]}
    for k in FLAPS:
        for sg in ("L", "U"):
            entities[f"{name}_{k}{sg}"] = [f"{name}_{k}{sg}"]
    laws6 = [L[f"{k}{s}"] for k in FLAPS for s in ("L", "U")]
    if p.get("a_post_split_mult") is None:
        hook = BA.BreakawayHook(name, laws6)
    else:   # v6: flap a's snap onset holds only until the stem split; then the strip peels like b / c
        tau_s = BA.peel_torque(float(p["P_peel"]), 2 * G["side"], float(p["seg_len"]))
        post = {seg: BA.peel_law(f"{name}_a{seg}", f"a{seg}", float(p["a_post_split_mult"]) * tau_s, tau_s,
                                 x_peak=float(p["x_peak"]), onset=float(p["onset_soften"]),
                                 travel=float(p["travel_" + seg])) for seg in ("L", "U")}
        hook = SplitGatedHook(name, laws6, post, split_xp=float(p["onset_soften"]), band_k=float(p["band_k"]))
    return ObjectParts(name=name, assets=assets, worldbody=peel_xml + "\n" + flesh_xml, contact="".join(excl), entities=entities,
                       object_frames={name: name, fname: fname}, constants={name: c, fname: cf}, hooks=[hook])
