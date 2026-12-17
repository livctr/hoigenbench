"""Soft fingertip and palm pads (CONTRACT.md section 10.4).

A pad is a light child body of its anchor (a distal phalanx, or the palm) on a sprung slide joint along the anchor's
palmar normal: the slide's spring is the pulp's compliance, its damping the tissue's viscosity, and its lower range
limit the bone (a stop). The pad's collision shape is a cross of 5 overlapping spheres whose outer surfaces lie on the
skin at rest, so a pad pressed on a surface makes a contact *patch* of up to 5 points (3 along a cylinder's side
wall) instead of the 1-2 points of a rigid capsule; a patch resists twisting (the friction of the off-centre points)
and rocking (the points' normal forces). Spheres, not a flat box: MuJoCo's sphere colliders give one contact per
touching sphere against every geom type (box, capsule, cylinder, mesh), where a box pad gets 4 contacts on a plane but
only 1 on a mesh and 2 on a capsule.

A rigid pad touches with one edge sphere as soon as the finger meets a surface a few degrees off, so the pad also
rocks on a sprung "roll" hinge about its long axis, pivoting at the face centre (the pulp conforms across its width).
``tilt_axes="both"`` adds a "pitch" hinge about the width axis (conforms along the length too: 4-5 points on a box, 3-4
on a cylinder at any 10-15 deg misalignment, and the converging fingertips of a cap pinch keep 3 points each); it is
off by default because once a pad is loaded it raises the CG solver's iterations 3-6x (scene cost +11..22 % against +6..8
% for roll-only; see tests/test_pads_body.py). ``tilt_deg=0`` gives slide-only pads.

Defaults (tests/test_pads_*.py, numbers in results/pads/pads.json):
  * tip: k = 1600 N/m (1.9 / 2.5 / 3.1 mm at 3 / 4 / 5 N), stop 4.5 mm (reached at ~7 N; 4.8 mm at 20 N), damping
    14 N s/m on 0.03 kg of armature (zeta ~1: a 0.2 -> 4 N step settles in 16 ms on a 5 g object, 40 ms on 50 g, no
    ringing), mass 2 g with gravcomp, spheres r = min(length, width) / 4 (3 mm on a 14 x 12 mm pad, patch extent
    8 mm: ~1 cm^2), roll +-20 deg at 0.02 N m/rad.
  * thenar / hypothenar: k = 2500 N/m (4 mm at 10 N), stop 6 mm, mass 4 g, armature 0.05 kg, roll 0.08 N m/rad.
  * skin friction 1.2 (dry skin on plastic/glass ~0.5-1.5), condim 4, torsional 0.0015 m per sphere (a ~2 mm
    sub-patch; the patch's own torsional resistance comes from its off-centre points); solref/solimp as the props
    (0.004 / 0.95-0.99) with solmix 1, so the props' contact parameters govern (MuJoCo combines friction by max: a
    prop's torsional coefficient, 0.01 for the bottle, overrides the pad's).
  Body option ``contact: v3`` (hoigenbench.sim.contact_model.PAD_PARAMS_V3): 7 points
  in a long cross (5 along the length, 2 across: 7 on a flat surface, 5 / 3 on a cylinder along / across), skin
  friction 1.0, condim 4, and per-point torsion from the footprint
  (torsion_model="uniform": mu_t = (2/3) mu a / sqrt(n), a = sqrt(length * width) / 2, so that the patch as a whole
  resists twist like a uniform-pressure disc of the measured fingertip contact radius), priority 1 (the skin's
  parameters govern skin-object contacts) and therefore the cap core's contact impedance (solimp 0.98 0.998 0.002;
  solref 0.004 as above); compliance, stops and masses as above.
  Literature: the fingertip pulp is compliant below ~1 N and stiffens rapidly above it (Serina, Mote & Rempel 1997,
  J Biomech 30:1035; Serina et al. 1998, J Biomech 31:639); ~1.6 mm at 2 N and a gross contact area of ~0.9-1.2 cm^2
  at 2 N (Dzidek et al. 2017, J R Soc Interface 14:20160935); viscoelastic with relaxation over 0.1-3 s (Pawluk &
  Howe 1999, J Biomech Eng 121:605). A linear spring fits ~2-3 mm at 3-5 N; the stop stands in for the stiffening.
  Rocking: a Winkler patch of radius a ~5 mm with k ~2000 N/m has k_rot ~ k a^2 / 4 ~ 0.01-0.02 N m/rad.

Stability at dt = 2 ms (implicitfast, CG): the joint springs are explicit, so each pad dof carries armature giving an
effective inertia >= ~4 k dt^2 (omega dt <= 0.5); the armature loads only the pad's motion relative to the finger. The
damping/inertia ratio must stay moderate: MuJoCo's constraint solver does not see implicit damping, and heavy damping on
a light dof limit-cycles against contacts. (The same holds for any rig or hand joint: keep h kv / I << 1.)

Usage (the hand builder makes the anchors, the body builder inserts the XML):

    parts = build_pads(hand.pad_anchors)                 # or build_pads(anchors, {"tilt_axes": "both"}), ...
    # inside <body name=anchor> (after its joints):  parts.children_xml[anchor]
    # inside <default>: parts.default_xml;  inside <contact>: parts.contact_xml
    # contact entities: parts.entity_map (pad body -> the anchor's entity); pad joints: parts.joint_names

Pads are tissue: their joints are passive (no actuators), they are not skeleton joints (not in `joint_names`, the
log's qpos or `link_names`), and their contacts count as the anchor's entity. The anchor's rigid colliders must lie at
least `stop` (+ ~0.5 mm) behind the pad face across the pad's footprint (the pad *replaces* the palmar pulp);
otherwise a compressed pad lets the rigid collider touch first and the contact is stiff again.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PadAnchor:
    body: str                 # MuJoCo body the pad attaches to (e.g. "RightHandIndex4", "RightHand")
    entity: str               # the contact entity the pad's contacts count as (the phalanx, or "{Side}Hand" for the palm)
    pos: tuple                # pad centre in the body frame (m), on the skin surface
    normal: tuple             # unit palmar normal in the body frame (pointing out of the skin)
    axis: tuple               # unit long axis of the pad in the body frame (along the phalanx)
    length: float
    width: float
    kind: str                 # "tip" | "thenar" | "hypothenar"
    neighbors: tuple = ()     # optional (not in the contract): bodies next to `body` whose contacts with the pad are
                              # excluded (the adjacent phalanges, the thumb metacarpal under the thenar pad, ...)


@dataclass
class PadParts:
    children_xml: dict[str, str]          # anchor body -> XML to insert inside that body (after its joints)
    default_xml: str                      # <default class="hgb_pad">...</default>: a child of <default>
    contact_xml: str                      # <exclude .../> children of <contact>
    entity_map: dict[str, str]            # pad body -> entity
    params: dict                          # the parameters used, per kind
    pads: list[dict] = field(default_factory=list)   # per pad: name, anchor, entity, kind, joints, geoms
    custom_xml: str = ""                  # <custom> children: the dynamic pads' runtime data ("" without any: v2)

    @property
    def pad_bodies(self) -> list[str]:
        return [p["name"] for p in self.pads]

    @property
    def joint_names(self) -> list[str]:
        """Every pad joint (slides, and the tilt hinges if any): passive tissue, not skeleton joints."""
        return [j for p in self.pads for j in p["joints"]]


# ---- parameters ------------------------------------------------------------------------------------------------
# Units: N/m, N s/m, kg, m; hinges N m/rad, N m s/rad, kg m^2.
DEFAULTS: dict = {
    "common": {
        "friction": (1.2, 0.0015, 0.0001),   # skin on plastic/glass ~1.2; torsion per sphere (a ~2 mm sub-patch: the
                                             # patch's own torsional resistance comes from its off-centre points)
        "condim": 4,
        "solref": (0.004, 1.0),              # stiff contact: the compliance is the slide's spring, not the contact
        "solimp": (0.95, 0.99, 0.001),       # as the props; with solmix 1 the props' own solref/solimp govern
        "solmix": 1.0,                       # (a harder pad impedance, 0.99-0.999 winning the mix, cut friction creep
                                             # in light rigs but made pads tunnel through the 3 g cap's 1 mm skirt)
        "margin": 0.0,
        "rgba": (0.86, 0.62, 0.55, 1.0),
        "group": 0,
        "ext": 0.001,                        # outward slide travel beyond the rest position (keeps the rest off the limit)
        "limit_solref": (0.004, 1.0),        # the bone stop and the tilt limits: hard
        "limit_solimp": (0.95, 0.99, 0.001),
        "n_spheres": 5,                      # 5: a cross (centre, +-length, +-width); 3: a row along the length;
                                             # 7: a long cross (contact v3); 9: cross + corners (see sphere_layout)
        "layout": None,                      # "hex": n = 7 as centre + hexagon
        # Per-point torsion / rolling from the pad's footprint (contact v3, hoigenbench.sim.contact_model): None keeps
        # `friction` as given (v2); "uniform" | "hertz" | "paraboloid" sets each sphere's mu_t = c mu a / sqrt(n) and
        # "rocking" its mu_r = a / (4 sqrt(n)), a = patch_radius or sqrt(length * width) / 2 (an explicit friction
        # attribute on each sphere geom, overriding the class's).
        "torsion_model": None,
        "rolling_model": None,
        "patch_radius": None,
        "priority": None,                    # contact v3: 1 (the skin's parameters govern skin-object contacts)
        # Tilt hinges (when tilt_deg > 0), pivoting at the face centre: "roll" rocks about the pad's long axis (the pad
        # lies flat across its width), "both" also pitches about its width axis (lies flat along its length too). The
        # pitch hinge is parallel to the finger's own flexion axes and, once a pad is loaded, raises the CG solver's
        # iterations 3-6x (scene cost +11..22 %, vs +6..8 % for "roll" or no tilt): opt in with tilt_axes="both".
        "tilt_axes": "roll",
        "tilt_pivot": 0.0,                   # pivot height along the normal (0 = the face; off-face couples tilt to shear)
        "max_arm": None,                     # cap (m) on the outer spheres' lever along the pad's length (sphere_layout);
                                             # None (v2): the footprint's. Contact v3 sets it for the tips
                                             # (hoigenbench.sim.contact_model.PAD_PARAMS_V3)
        "ring_radius": None,                 # layout="ring": radius (m) of the ring in the XML (dynamic pads move it)
        # Progressive pulp (contact v3 tips, contact_model.TIP_PULP_V3): the slide's lower limit gets a margin (active
        # from stop - margin) and its own solref / solimp; the range's top is then margin + ext (the margin acts on both
        # limits). None: the slide's limit is the hard bone stop (limit_solref / limit_solimp), its top ext (v2).
        "slide_margin": None,
        "slide_solref": None,
        "slide_solimp": None,
        # Dynamic pad (contact v3 tips): per physics step, from the pad's load (its slide compression through the
        # slide's static law), the sliding friction mu(F), the sub-patch torsion and the ring radius follow
        # hoigenbench.sim.contact_model (PadRuntime below; parameters in the model's <custom>, hgb_pad_*).
        "dynamic": False,
    },
    # Stability at dt = 2 ms (implicitfast): the joint springs are explicit, so every pad dof needs an effective
    # inertia >= ~4 k dt^2 (omega dt <= 0.5); hence the armatures (they load only the pad's relative motion, not the
    # finger). Damping ~critical; damping/inertia much above that limit-cycles against contacts (the implicit damping is
    # not seen by the constraint solver).
    "tip": {
        "stiffness": 1600.0, "damping": 14.0, "armature": 0.03, "mass": 0.002, "stop": 0.0045,
        "sphere_radius": None,               # None: min(length, width) / 4
        "tilt_deg": 20.0, "tilt_stiffness": 0.02, "tilt_damping": 4.5e-4, "tilt_armature": 4e-6,
    },
    "palm": {
        "stiffness": 2500.0, "damping": 22.0, "armature": 0.05, "mass": 0.004, "stop": 0.006,
        "sphere_radius": None,
        "tilt_deg": 20.0, "tilt_stiffness": 0.08, "tilt_damping": 2e-3, "tilt_armature": 1.6e-5,
    },
}
KIND_GROUP = {"tip": "tip", "thenar": "palm", "hypothenar": "palm"}


def resolve_params(params: dict | None = None) -> dict:
    """Per-kind parameter dicts {"tip": {...}, "palm": {...}}. `params` may override "common", "tip", "palm" (dicts)
    or give top-level keys that apply to every kind."""
    params = dict(params or {})
    top = {k: v for k, v in params.items() if k not in ("common", "tip", "palm")}
    common = {**DEFAULTS["common"], **params.get("common", {}), **top}
    out = {}
    for g in ("tip", "palm"):
        out[g] = {**common, **DEFAULTS[g], **top, **params.get(g, {})}
    return out


# ---- helpers ---------------------------------------------------------------------------------------------------
def _f(x) -> str:
    return f"{float(x):.6g}"


def _fv(v) -> str:
    return " ".join(_f(x) for x in np.atleast_1d(v))


def pad_name(anchor: PadAnchor) -> str:
    if anchor.kind == "tip":
        return f"{anchor.body}_pad"
    if anchor.kind in ("thenar", "hypothenar"):
        return f"{anchor.body}_pad_{anchor.kind}"
    raise ValueError(f"unknown pad kind {anchor.kind!r}")


def pad_frame(anchor: PadAnchor) -> np.ndarray:
    """Rotation (3, 3) whose columns are the pad's x (long axis), y (width), z (normal) in the anchor body frame."""
    n = np.asarray(anchor.normal, float)
    n = n / np.linalg.norm(n)
    a = np.asarray(anchor.axis, float)
    a = a - (a @ n) * n
    if np.linalg.norm(a) < 1e-6:
        raise ValueError(f"pad on {anchor.body}: axis parallel to the normal")
    a = a / np.linalg.norm(a)
    return np.column_stack([a, np.cross(n, a), n])


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def sphere_layout(length: float, width: float, r: float, n: int = 5, layout: str | None = None,
                  max_arm: float | None = None, ring_radius: float | None = None) -> list[tuple[float, float]]:
    """In-plane centres (x along the length, y across) of the pad's spheres, the outer ones tangent to the pad's
    outline. n = 3: a row along the length; 5: a cross (centre, +-length, +-width); 7: a long cross (5 along the length,
    +-width), so that a pad lying across or along a cylinder keeps 3 or 5 points on the contact line; 9: the cross plus
    4 corners on the footprint ellipse. layout="hex" with n = 7: centre + a hexagon on the ellipse (a 2D patch on flat
    surfaces, but only its centre lies on a cylinder lying across the pad). max_arm: the outer centres' distance from
    the pad centre along the length is at most this (m; None = no cap; contact v3's tips: see "max_arm" below).
    layout="ring": a centre and n - 1 points on a circle of radius ring_radius (the first along the length): every point
    but the centre has the same lever arm about the pad centre (contact v3's dynamic tips, contact_model "RING_K")."""
    if layout == "ring":
        if n < 4 or ring_radius is None:
            raise ValueError("a ring layout needs n >= 4 and ring_radius")
        return [(0.0, 0.0)] + [(ring_radius * math.cos(2 * math.pi * k / (n - 1)),
                                ring_radius * math.sin(2 * math.pi * k / (n - 1))) for k in range(n - 1)]
    aL = max(0.0, length / 2 - r)
    if max_arm is not None:
        aL = min(aL, float(max_arm))
    aW = max(0.0, width / 2 - r)
    if layout == "hex" and n == 7:
        return [(0.0, 0.0)] + [(aL * math.cos(math.radians(60 * k)), aW * math.sin(math.radians(60 * k)))
                               for k in range(6)]
    if n == 3:
        return [(0.0, 0.0), (aL, 0.0), (-aL, 0.0)]
    if n == 5:
        return [(0.0, 0.0), (aL, 0.0), (-aL, 0.0), (0.0, aW), (0.0, -aW)]
    if n == 7:
        return [(0.0, 0.0), (aL, 0.0), (-aL, 0.0), (aL / 2, 0.0), (-aL / 2, 0.0), (0.0, aW), (0.0, -aW)]
    if n == 9:
        c = math.sqrt(0.5)
        return ([(0.0, 0.0), (aL, 0.0), (-aL, 0.0), (0.0, aW), (0.0, -aW)]
                + [(sx * c * aL, sy * c * aW) for sx in (1, -1) for sy in (1, -1)])
    raise ValueError("n_spheres must be 3, 5, 7 or 9")


def point_friction(p: dict, length: float, width: float, n: int) -> tuple[float, float, float] | None:
    """Per-sphere friction (mu, mu_t, mu_r) of a pad from its footprint when p["torsion_model"] is set, else None
    (the class's `friction` applies)."""
    if not p.get("torsion_model") and not p.get("rolling_model"):
        return None
    from hoigenbench.sim.contact_model import TORSION_FACTOR, rolling_coefficient
    mu, mt, mr = (float(x) for x in p["friction"])
    a = float(p.get("patch_radius") or math.sqrt(length * width) / 2)
    ac = a / math.sqrt(max(n, 1))
    if p.get("torsion_model"):
        mt = TORSION_FACTOR[p["torsion_model"]] * mu * ac
    if p.get("rolling_model") == "rocking":
        mr = rolling_coefficient(ac)
    return mu, mt, mr


def dynamic_friction(p: dict, n: int) -> tuple[float, float, float]:
    """XML friction of a dynamic pad's spheres: the runtime's values at contact_model.F_REF (mu(F), the sub-patch
    torsion (2/3) mu a(F) / sqrt(n)); PadRuntime rewrites them every step."""
    from hoigenbench.sim import contact_model as cm
    mu = cm.mu_load(cm.F_REF)
    return mu, cm.TORSION_FACTOR["uniform"] * mu * cm.patch_radius_load(cm.F_REF) / math.sqrt(max(n, 1)), 0.0


def soma_neighbors(body: str, bodies) -> tuple[str, ...]:
    """Bodies adjacent to `body` by SOMA naming (the parent and child phalanges; for the palm, the first bone of every
    digit), restricted to those in `bodies`. A convenience for the hand builder; explicit neighbours are better."""
    bodies = set(bodies)
    m = re.fullmatch(r"(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)(\d)", body)
    out = []
    if m:
        s, f, k = m.group(1), m.group(2), int(m.group(3))
        out = [f"{s}Hand{f}{k - 1}", f"{s}Hand{f}{k + 1}"]
        if (f == "Thumb" and k == 1) or (f != "Thumb" and k <= 2):
            out.append(f"{s}Hand")
    m = re.fullmatch(r"(Left|Right)Hand", body)
    if m:
        s = m.group(1)
        out = [f"{s}HandThumb1", f"{s}HandThumb2"] + [f"{s}Hand{f}{k}" for f in ("Index", "Middle", "Ring", "Pinky")
                                                       for k in (1, 2)]
    return tuple(b for b in out if b in bodies and b != body)


# ---- builder ---------------------------------------------------------------------------------------------------
def build_pads(anchors: list[PadAnchor], params: dict | None = None) -> PadParts:
    P = resolve_params(params)
    children: dict[str, str] = {}
    entity_map: dict[str, str] = {}
    excludes: list[tuple[str, str]] = []
    pads = []
    by_anchor: dict[str, list[str]] = {}
    for an in anchors:
        if an.kind not in KIND_GROUP:
            raise ValueError(f"pad on {an.body}: unknown kind {an.kind!r} (tip | thenar | hypothenar)")
        g = KIND_GROUP[an.kind]
        p = P[g]
        name = pad_name(an)
        if name in entity_map:
            raise ValueError(f"duplicate pad {name}")
        R = pad_frame(an)
        q = _mat_to_quat(R)
        r = float(p["sphere_radius"] or min(an.length, an.width) / 4)
        centres = sphere_layout(an.length, an.width, r, int(p["n_spheres"]), p.get("layout"), p.get("max_arm"),
                                p.get("ring_radius"))
        m = float(p["mass"])
        # inertia of a thin slab length x width x 2r
        L, W, T = an.length, an.width, 2 * r
        I = (m * (W * W + T * T) / 12, m * (L * L + T * T) / 12, m * (L * L + W * W) / 12)
        stop, ext = float(p["stop"]), float(p["ext"])
        joints = [f"{name}_slide"]
        if p.get("slide_margin"):            # progressive pulp: the lower limit active from stop - margin
            mg = float(p["slide_margin"])
            jx = [f'<joint name="{name}_slide" type="slide" axis="0 0 1" limited="true" '
                  f'range="{_f(-stop)} {_f(mg + ext)}" margin="{_f(mg)}" '
                  f'stiffness="{_f(p["stiffness"])}" springref="0" damping="{_f(p["damping"])}" '
                  f'armature="{_f(p["armature"])}" solreflimit="{_fv(p["slide_solref"])}" '
                  f'solimplimit="{_fv(p["slide_solimp"])}"/>']
        else:
            jx = [f'<joint name="{name}_slide" type="slide" axis="0 0 1" limited="true" range="{_f(-stop)} {_f(ext)}" '
                  f'stiffness="{_f(p["stiffness"])}" springref="0" damping="{_f(p["damping"])}" '
                  f'armature="{_f(p["armature"])}" solreflimit="{_fv(p["limit_solref"])}" '
                  f'solimplimit="{_fv(p["limit_solimp"])}"/>']
        tilt = float(p["tilt_deg"])
        if tilt > 0:
            axes = {"both": (("roll", "1 0 0"), ("pitch", "0 1 0")), "pitch": (("pitch", "0 1 0"),),
                    "roll": (("roll", "1 0 0"),)}[p["tilt_axes"]]
            for jn, ax in axes:
                joints.append(f"{name}_{jn}")
                jx.append(f'<joint name="{name}_{jn}" type="hinge" axis="{ax}" pos="0 0 {_f(p["tilt_pivot"])}" '
                          f'limited="true" range="{_f(-math.radians(tilt))} {_f(math.radians(tilt))}" '
                          f'stiffness="{_f(p["tilt_stiffness"])}" springref="0" damping="{_f(p["tilt_damping"])}" '
                          f'armature="{_f(p["tilt_armature"])}" solreflimit="{_fv(p["limit_solref"])}" '
                          f'solimplimit="{_fv(p["limit_solimp"])}"/>')
        geoms = []
        gx = []
        pf = dynamic_friction(p, len(centres)) if p.get("dynamic") else point_friction(p, an.length, an.width,
                                                                                       len(centres))
        fr_attr = f' friction="{_fv(pf)}"' if pf is not None else ""
        for i, (x, y) in enumerate(centres):
            gn = f"{name}_s{i}"
            geoms.append(gn)
            gx.append(f'<geom name="{gn}" class="hgb_pad" type="sphere" size="{_f(r)}" pos="{_fv((x, y, -r))}"'
                      f'{fr_attr}/>')
        xml = (f'<body name="{name}" pos="{_fv(an.pos)}" quat="{_fv(q)}" gravcomp="1">'
               f'<inertial pos="0 0 {_f(-r)}" mass="{_f(m)}" diaginertia="{_fv(I)}"/>'
               + "".join(jx) + "".join(gx) + "</body>")
        children[an.body] = children.get(an.body, "") + xml
        entity_map[name] = an.entity
        excludes.append((name, an.body))
        excludes += [(name, nb) for nb in an.neighbors]
        by_anchor.setdefault(an.body, []).append(name)
        pads.append({"name": name, "anchor": an.body, "entity": an.entity, "kind": an.kind, "joints": joints,
                     "geoms": geoms, "sphere_radius": r, "centres": centres, "stop": stop,
                     "friction": tuple(pf) if pf is not None else tuple(p["friction"]),
                     "dynamic": bool(p.get("dynamic"))})
    for names in by_anchor.values():          # pads on one body (thenar, hypothenar) never meet
        excludes += [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    seen, ex = set(), []
    for a, b in excludes:
        if a != b and (a, b) not in seen and (b, a) not in seen:
            seen.add((a, b))
            ex.append((a, b))
    c = P["tip"]
    prio = f' priority="{int(c["priority"])}"' if c.get("priority") is not None else ""
    default_xml = (f'<default class="hgb_pad"><geom condim="{int(c["condim"])}" friction="{_fv(c["friction"])}" '
                   f'solref="{_fv(c["solref"])}" solimp="{_fv(c["solimp"])}" solmix="{_f(c["solmix"])}" '
                   f'margin="{_f(c["margin"])}" rgba="{_fv(c["rgba"])}" group="{int(c["group"])}" mass="0"{prio}/>'
                   f'</default>')
    contact_xml = "".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in ex)
    dyn = [q["name"] for q in pads if q["dynamic"]]
    return PadParts(children_xml=children, default_xml=default_xml, contact_xml=contact_xml, entity_map=entity_map,
                    params=P, pads=pads, custom_xml=runtime_custom_xml(dyn))


# ---- runtime helpers -------------------------------------------------------------------------------------------
def pad_compression(model, data, parts: PadParts) -> dict[str, float]:
    """Compression (m, >= 0 inward) of every pad's slide."""
    out = {}
    for p in parts.pads:
        j = model.joint(f'{p["name"]}_slide')
        out[p["name"]] = float(-data.qpos[model.jnt_qposadr[j.id]])
    return out


# ---- dynamic pads (contact v3 tips): load-dependent friction, torsion and patch, per physics step ----------------------
# The model carries everything (a planning copy loaded from scene.xml behaves the same): <custom> text hgb_pad_dyn (the
# dynamic pads' names, ";"-separated) and numeric hgb_pad_law (RUNTIME_LAW below); the rest comes from the model's own
# fields: each pad's slide joint "<pad>_slide" (stiffness, margin, range, solreflimit, solimplimit, dof_invweight0: its
# static force law) and spheres "<pad>_s<i>" (their directions from the pad centre in geom_pos, radius in geom_size).
# PadRuntime.apply(model, data) writes geom_friction (mu, mu_t) and geom_pos (the ring radius) of those spheres from
# data.qpos alone, before mj_step1 (hoigenbench.sim.env.physics_step), so the next collision uses them: a deterministic
# function of the state (snapshots, restores and planning copies continue identically). It modifies the model, as
# body.Actuation.apply does with the torque caps.
RUNTIME_LAW = ("mu_1", "mu_exp", "mu_lo", "mu_hi", "area_1", "area_exp", "area_f_lo", "area_f_hi", "torsion_c", "ring_k",
               "spread")


def runtime_law() -> list[float]:
    """hgb_pad_law values from hoigenbench.sim.contact_model (see RUNTIME_LAW)."""
    from hoigenbench.sim import contact_model as cm
    if cm.SKIN_STATE is not None:    # contact_model.SKIN_STATE (off by default): mu(F) and its clip band x the skin scale
        s = cm.skin_scale()
        return [cm.MU_LOAD_FIT[0] * s, cm.MU_LOAD_FIT[1], cm.MU_LOAD_BAND[0] * s, cm.MU_LOAD_BAND[1] * s, cm.AREA_FIT[0],
                cm.AREA_FIT[1], cm.AREA_LOAD_RANGE[0], cm.AREA_LOAD_RANGE[1], cm.TORSION_FACTOR["uniform"], cm.RING_K, 1.0]
    return [cm.MU_LOAD_FIT[0], cm.MU_LOAD_FIT[1], cm.MU_LOAD_BAND[0], cm.MU_LOAD_BAND[1], cm.AREA_FIT[0], cm.AREA_FIT[1],
            cm.AREA_LOAD_RANGE[0], cm.AREA_LOAD_RANGE[1], cm.TORSION_FACTOR["uniform"], cm.RING_K, 1.0]


def runtime_custom_xml(names: list[str]) -> str:
    """<custom> children for the dynamic pads `names` ("" for none, e.g. body v2)."""
    if not names:
        return ""
    return (f'<text name="hgb_pad_dyn" data="{";".join(names)}"/>'
            f'<numeric name="hgb_pad_law" data="{" ".join(f"{v:.12g}" for v in runtime_law())}"/>')


def _impedance(x: np.ndarray, dmin, dmax, mid, power) -> np.ndarray:
    """MuJoCo's solimp sigmoid at x = violation / width (engine_core_constraint.c getimpedance), vectorised."""
    x = np.clip(x, 0.0, 1.0)
    p = np.asarray(power, float)
    mid = np.asarray(mid, float)
    lo = x ** p / np.where(p == 1, 1.0, mid ** (p - 1))
    hi = 1.0 - (1.0 - x) ** p / np.where(p == 1, 1.0, (1.0 - mid) ** (p - 1))
    y = np.where(p == 1, x, np.where(x <= mid, lo, hi))
    return dmin + y * (dmax - dmin)


class PadRuntime:
    """The dynamic pads of a compiled model. ``from_model`` (the model's hgb_pad_* fields) or ``from_parts`` (PadParts,
    for standalone rigs without <custom>); ``ok`` is False without dynamic pads (body v2: nothing happens)."""

    def __init__(self, model, names: list[str], law: list[float] | np.ndarray | None,
                 material: dict[str, float] | None = None):
        self.ok = bool(names) and law is not None
        self.names = list(names or [])
        self.pair_ids = np.zeros(0, dtype=np.int64)
        if not self.ok:
            return
        import mujoco
        L = dict(zip(RUNTIME_LAW, np.asarray(law, float)))
        self.law = L
        P = len(self.names)
        jid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_slide") for n in self.names])
        if (jid < 0).any():
            raise KeyError(f"dynamic pad without a slide joint: {[n for n, j in zip(self.names, jid) if j < 0]}")
        self.qadr = model.jnt_qposadr[jid].astype(np.int64)
        self.k = model.jnt_stiffness[jid].astype(float)
        self.margin = model.jnt_margin[jid].astype(float)
        self.lo = model.jnt_range[jid, 0].astype(float)
        sr, si = model.jnt_solref[jid].astype(float), model.jnt_solimp[jid].astype(float)
        dmax = si[:, 1]
        dt = float(model.opt.timestep)
        refsafe = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_REFSAFE)
        tc = np.where(refsafe, np.maximum(sr[:, 0], 2 * dt), sr[:, 0])
        # K of the reference acceleration (mj_makeImpedance): 1 / (dmax tc dampratio)^2, or -solref[0] / dmax^2
        self.K = np.where(sr[:, 0] > 0, 1.0 / (dmax * tc * np.where(sr[:, 0] > 0, sr[:, 1], 1.0)) ** 2,
                          -sr[:, 0] / dmax ** 2)
        self.si = si
        self.w = model.dof_invweight0[model.jnt_dofadr[jid]].astype(float)
        geoms = []
        for n in self.names:
            g = []
            while True:
                gi = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_s{len(g)}")
                if gi < 0:
                    break
                g.append(gi)
            if not g:
                raise KeyError(f"dynamic pad {n} has no spheres {n}_s0..")
            geoms.append(g)
        npt = {len(g) for g in geoms}
        if len(npt) != 1:
            raise ValueError("dynamic pads with different numbers of spheres")
        self.npt = npt.pop()
        self.g = np.array(geoms, dtype=np.int64)                     # (P, n)
        xy = model.geom_pos[self.g][..., :2].astype(float)
        rad = np.linalg.norm(xy, axis=-1, keepdims=True)
        self.dirs = np.where(rad > 1e-9, xy / np.maximum(rad, 1e-12), 0.0)     # unit direction from the pad centre
        self.mr = model.geom_friction[self.g][..., 2].astype(float)            # rolling: unchanged
        self.spread = bool(L["spread"])
        # material pairs (contact_model.MATERIAL_FRICTION): a pad sphere x an object geom whose body has factor f gets
        # the pad's mu(F) x f and mu_t x f every step (the pair, not the geom, sets that contact's friction)
        pid, ppad, pf = [], [], []
        if material and model.npair:
            import mujoco
            gpad = {int(g): k for k, row in enumerate(self.g) for g in row}
            g1, g2 = model.pair_geom1, model.pair_geom2
            for i in range(model.npair):
                a, b = int(g1[i]), int(g2[i])
                k = gpad.get(a, gpad.get(b))
                if k is None:
                    continue
                other = b if a in gpad else a
                f = material.get(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[other])))
                if f is not None:
                    pid.append(i)
                    ppad.append(k)
                    pf.append(float(f))
        self.pair_ids = np.array(pid, dtype=np.int64)
        self.pair_pad = np.array(ppad, dtype=np.int64)
        self.pair_f = np.array(pf, dtype=float)

    @staticmethod
    def material_map(model) -> dict[str, float]:
        """{object body: skin-friction factor} from the model's <custom> text hgb_skin_mat ({} without)."""
        import mujoco
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "hgb_skin_mat")
        if tid < 0:
            return {}
        a, sz = model.text_adr[tid], model.text_size[tid]
        raw = bytes(model.text_data[a:a + sz]).decode().rstrip("\x00")
        return {k: float(v) for k, v in (x.rsplit(":", 1) for x in raw.split(";") if x)}

    @classmethod
    def from_model(cls, model) -> "PadRuntime":
        import mujoco
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "hgb_pad_dyn")
        nid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "hgb_pad_law")
        if tid < 0 or nid < 0:
            return cls(model, [], None)
        a, sz = model.text_adr[tid], model.text_size[tid]
        names = [x for x in bytes(model.text_data[a:a + sz]).decode().rstrip("\x00").split(";") if x]
        ad, nn = model.numeric_adr[nid], model.numeric_size[nid]
        law = np.array(model.numeric_data[ad:ad + nn], float)
        if len(law) != len(RUNTIME_LAW):
            raise ValueError(f"hgb_pad_law has {len(law)} values, expected {len(RUNTIME_LAW)}")
        return cls(model, names, law, cls.material_map(model))

    @classmethod
    def from_parts(cls, model, parts, material: dict[str, float] | None = None) -> "PadRuntime":
        """From PadParts (one or a list): a standalone rig whose XML has no <custom> section; material: {object body:
        factor} of its material pairs (if any)."""
        parts = parts if isinstance(parts, (list, tuple)) else [parts]
        names = [p["name"] for pp in parts for p in pp.pads if p.get("dynamic")]
        return cls(model, names, runtime_law() if names else None, material)

    # -- the pad state
    def loads(self, qpos: np.ndarray) -> np.ndarray:
        """Normal load (N) on each pad from its slide compression: the slide's static law (joint spring + its limit's
        soft-constraint equilibrium, k c + K imp(r)^2 r / ((1 - imp(r)) w), r = margin - (q - lo))."""
        q = qpos[self.qadr]
        c = np.maximum(-q, 0.0)
        r = self.margin - (q - self.lo)
        act = r > 0
        si = self.si
        imp = _impedance(np.where(act, r, 0.0) / np.maximum(si[:, 2], 1e-12), si[:, 0], si[:, 1], si[:, 3], si[:, 4])
        lim = np.where(act, self.K * imp ** 2 * np.maximum(r, 0.0) / ((1.0 - imp) * self.w), 0.0)
        return np.maximum(self.k * c + lim, 0.0)

    def state(self, qpos: np.ndarray) -> dict[str, np.ndarray]:
        """Per pad (arrays in `names` order): load F (N), sliding mu, per-point torsion mu_t (m), patch radius a (m),
        ring radius R (m), the patch's T / F (m) and compression (m)."""
        L = self.law
        F = self.loads(qpos)
        mu = np.clip(L["mu_1"] * np.maximum(F, 1e-3) ** L["mu_exp"], L["mu_lo"], L["mu_hi"])
        a = np.sqrt(L["area_1"] * np.clip(F, L["area_f_lo"], L["area_f_hi"]) ** L["area_exp"] / math.pi)
        mt = L["torsion_c"] * mu * a / math.sqrt(self.npt)
        R = L["ring_k"] * a
        return {"load": F, "mu": mu, "mu_t": mt, "a": a, "R": R,
                "torsion": mu * np.sqrt(R ** 2 + (mt / np.maximum(mu, 1e-12)) ** 2),
                "compression": -qpos[self.qadr]}

    def apply(self, model, data) -> None:
        """Before mj_step1: the spheres' friction (mu, mu_t, rolling) and ring radius from data.qpos."""
        if not self.ok:
            return
        st = self.state(data.qpos)
        n = self.npt
        model.geom_friction[self.g, 0] = np.repeat(st["mu"][:, None], n, axis=1)
        model.geom_friction[self.g, 1] = np.repeat(st["mu_t"][:, None], n, axis=1)
        if len(self.pair_ids):
            mu_p = st["mu"][self.pair_pad] * self.pair_f
            model.pair_friction[self.pair_ids, 0] = mu_p
            model.pair_friction[self.pair_ids, 1] = mu_p
            model.pair_friction[self.pair_ids, 2] = st["mu_t"][self.pair_pad] * self.pair_f
        if self.spread:
            model.geom_pos[self.g, 0] = st["R"][:, None] * self.dirs[..., 0]
            model.geom_pos[self.g, 1] = st["R"][:, None] * self.dirs[..., 1]

    def hook(self):
        """A hook object (bind / reset / before_step / after_step, as hand.HandSim and the scene hooks use) that applies
        the runtime before each mj_step."""
        rt = self

        class _PadHook:
            def bind(self, m, d):
                pass

            def reset(self, m, d):
                rt.apply(m, d)

            def before_step(self, m, d):
                rt.apply(m, d)

            def after_step(self, m, d):
                pass

            def get_state(self, m, d):
                return {}

            def set_state(self, m, d, s):
                rt.apply(m, d)

            def extra(self, m, d):
                return {}

            def constraint_contacts(self, m, d):
                return []

        return _PadHook()


_RUNTIME: "dict[int, tuple[object, PadRuntime]]" = {}
RUNTIME_CACHE = 64


def pad_runtime(model) -> PadRuntime:
    """The PadRuntime of `model` (one per model object, from its hgb_pad_* fields; ok=False without, e.g. body v2)."""
    k = id(model)
    hit = _RUNTIME.get(k)
    if hit is not None and hit[0] is model:
        return hit[1]
    while len(_RUNTIME) >= RUNTIME_CACHE:
        _RUNTIME.pop(next(iter(_RUNTIME)))
    rt = PadRuntime.from_model(model)
    _RUNTIME[k] = (model, rt)
    return rt


def runtime_hook(model, parts=None, material: dict[str, float] | None = None):
    """A hook applying the dynamic pads' runtime for a model stepped with mj_step (hand.HandSim, test rigs): from the
    model's <custom> fields, else from `parts` (PadParts or a list; material: {object body: factor} of its material
    pairs). None without dynamic pads."""
    rt = pad_runtime(model)
    if not rt.ok and parts is not None:
        rt = PadRuntime.from_parts(model, parts, material)
    return rt.hook() if rt.ok else None


def pad_state(model, data, parts=None) -> dict[str, dict[str, float]]:
    """{pad: {"load_N", "mu", "mu_t_m", "patch_radius_m", "ring_radius_m", "torsion_m", "compression_m"}} of the
    dynamic pads at data's state: the effective friction a grasp meets now (e.g. its slip limit is sum mu_i F_i over the
    pads). {} without dynamic pads (their friction is the static XML value, model.geom_friction)."""
    rt = pad_runtime(model)
    if not rt.ok and parts is not None:
        rt = PadRuntime.from_parts(model, parts)
    if not rt.ok:
        return {}
    st = rt.state(data.qpos)
    keys = (("load", "load_N"), ("mu", "mu"), ("mu_t", "mu_t_m"), ("a", "patch_radius_m"), ("R", "ring_radius_m"),
            ("torsion", "torsion_m"), ("compression", "compression_m"))
    return {n: {out: float(st[k][i]) for k, out in keys} for i, n in enumerate(rt.names)}


def effective_mu(model, data, geom: int, other: int | None = None) -> float:
    """Sliding friction coefficient a contact of `geom` gets at data's state: a dynamic pad sphere's mu(F) at its pad's
    current load, otherwise the geom's model value (MuJoCo combines the pair by priority / max). With `other` (the
    touched geom) and an explicit pair between them (contact_model.MATERIAL_FRICTION), the pair's value: mu(F) x f for a
    pad sphere, the pair's friction otherwise."""
    rt = pad_runtime(model)
    if other is not None and model.npair:
        a, b = int(geom), int(other)
        ids = np.nonzero(((model.pair_geom1 == a) & (model.pair_geom2 == b)) |
                         ((model.pair_geom1 == b) & (model.pair_geom2 == a)))[0]
        if len(ids):
            i = int(ids[0])
            if rt.ok and len(rt.pair_ids):
                k = np.nonzero(rt.pair_ids == i)[0]
                if len(k):
                    return float(rt.state(data.qpos)["mu"][rt.pair_pad[k[0]]] * rt.pair_f[k[0]])
            return float(model.pair_friction[i, 0])
    if rt.ok:
        hit = np.nonzero(rt.g == int(geom))
        if len(hit[0]):
            return float(rt.state(data.qpos)["mu"][hit[0][0]])
    return float(model.geom_friction[int(geom), 0])


# ---- rigid contact patches (body option contact: v3, contact_model.PATCHES) ----------------------------------------------
# A few small spheres embedded in a rigid segment's collider (a proximal / middle phalanx capsule, the mid-palm), their
# outermost points `protrude` beyond its palmar surface on a flat face: a flat or large-radius surface pressed on the
# segment meets 3-5 points (a patch: twist and rocking resistance from lever arms) instead of the capsule's 1-2. No
# dofs, no mass (mass="0": the bodies carry explicit inertials), no recess. Each point gets the sub-patch torsion of
# the patch's footprint, like the pads' points.
PATCH_DEFAULTS: dict = {
    "sphere_radius": 0.0025,
    "protrude": 0.0005,                      # outermost points this far beyond the collider's palmar surface
    "lateral": 0.35,                         # phalanx: lateral points at +- lateral * capsule radius (flat face)
    "along": (0.15, 0.5, 0.85),              # phalanx: points along the capsule segment (fractions)
    "palm_offsets": ((0.0, 0.0), (0.012, 0.0), (-0.012, 0.0), (0.0, 0.010), (0.0, -0.010)),   # (distal, radial), m
    "torsion_model": "uniform",
    "rgba": (0.92, 0.5, 0.42, 1.0),
}


@dataclass
class PatchSegment:
    body: str                                 # MuJoCo body the spheres go into
    outer: list                               # outermost points of the spheres, body frame (m)
    normal: tuple                             # unit palmar normal, body frame
    footprint: tuple                          # (length, width) of the patch (m): its equivalent radius sqrt(L W) / 2
    kind: str = "phalanx"                     # "phalanx" | "palm"
    cells: int = 0                            # points of the whole patch (a patch split over bodies); 0 = len(outer)


def build_patches(segments: list[PatchSegment], skin: dict, params: dict | None = None) -> dict[str, str]:
    """Body -> XML of the patch spheres (geoms named <body>_patch<k>). `skin`: the segment colliders' contact
    attributes (condim, friction, solref, solimp[, priority]); friction's torsion is replaced by the patch's sub-patch
    value (2/3) mu a / sqrt(n)."""
    from hoigenbench.sim.contact_model import TORSION_FACTOR
    p = {**PATCH_DEFAULTS, **(params or {})}
    r = float(p["sphere_radius"])
    out: dict[str, str] = {}
    count: dict[str, int] = {}
    for sg in segments:
        n = np.asarray(sg.normal, float)
        n = n / np.linalg.norm(n)
        mu, _, mr = (float(x) for x in skin["friction"].split())
        a = math.sqrt(sg.footprint[0] * sg.footprint[1]) / 2
        mt = TORSION_FACTOR[p["torsion_model"]] * mu * a / math.sqrt(max(sg.cells or len(sg.outer), 1))
        pr = f' priority="{skin["priority"]}"' if "priority" in skin else ""
        attrs = (f'condim="{skin["condim"]}" friction="{_fv((mu, mt, mr))}" solref="{skin["solref"]}" '
                 f'solimp="{skin["solimp"]}"{pr} rgba="{_fv(p["rgba"])}" mass="0"')
        xml = []
        for q in sg.outer:
            k = count.get(sg.body, 0)
            count[sg.body] = k + 1
            c = np.asarray(q, float) - r * n
            xml.append(f'<geom name="{sg.body}_patch{k}" type="sphere" size="{_f(r)}" pos="{_fv(c)}" {attrs}/>')
        out[sg.body] = out.get(sg.body, "") + "".join(xml)
    return out
