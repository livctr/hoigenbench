"""Grasp primitives for policies: the GRASP taxonomy (Feix et al. 2016, 33 grasp types) and parametric hand shapes
placed on a chosen contact region of an object. Hand v2 only (`info["body"]["hand"] == "v2"`).

    from hoigenbench import grasping as G

    G.TAXONOMY[1]                                         # GraspType(num=1, name="Large Diameter", kind="power", ...)
    G.suggest("cylinder", 0.034, intent="hold")           # candidate grasp types for an object, with notes
    a = G.approach(1, "L", axis=(0, 0, 1), center=base, radius=0.034, region=(0.05, 200.0))
    pre = G.shape(1, "L", 0.034, close=0.0)                # preshape (open) for the transport
    grip = G.shape(1, "L", 0.034, close=1.0, squeeze=0.25) # closed, pressing
    q = G.to_action(q, info, G.blend(pre, grip, s))        # write a hand shape into a (nu,) target vector

Everything returns TARGETS for the PD actuators (API.md sections 4.3-4.5) or wrist POSES for your own IK (section
6); nothing here touches the simulation. Section 9 of API.md is the guide; the functions below are documented in
their docstrings (help(G.shape)).

Conventions
* side: "R" or "L" (also "right" / "left"). gtype: a taxonomy number (1-33) or a name ("Tripod").
* Joint targets in rad, keyed by actuator name (`R_index_mcp_flex`, `R_index_curl` = tendon length, ...). Shapes set
  the thumb and the four long fingers (17 actuators per hand); the palm-arch actuators (`*_ring_cmc_flex`,
  `*_little_cmc_flex`) and the wrist are yours.
* Hand frame = the `RightHand` / `LeftHand` link frame (= "the wrist pose" below): palm normal -z, thumb -y,
  fingers -x (right hand) / +x (left hand).
* Object frame for placement: `axis` (unit, e.g. the bottle's up axis), `center` (a point on the axis at the
  object's base; for a sphere grasped from above, the sphere's centre), `radius`; a contact region = (height along
  the axis from `center`, azimuth in deg around the axis, 0 = world +x projected off the axis, 90 = the next axis
  counter-clockwise seen from +axis).
* status(gtype): "validated" (picks up and holds a free object in this simulator), "static" (the contacts hold on a
  fixed object; not tested lifting), "shape only" (targets exist; not checked, or the check failed) or "data only"
  (taxonomy entry, no shape). EVIDENCE[num] says what was tested.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any

import numpy as np


def _load_impl():
    """The implementation: a pinned copy when the harness provides one (HGB_GRASP_IMPL, so the official run uses
    exactly the code you tested), else the workspace's copy (`_grasp_impl`), else the package's own."""
    p = os.environ.get("HGB_GRASP_IMPL")
    if p and os.path.exists(p):
        name = "hoigenbench._grasp_impl_pinned"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod             # dataclasses look their module up while the class is created
        spec.loader.exec_module(mod)
        return mod
    try:
        from . import _grasp_impl as mod        # noqa: PLC0415
    except ImportError:
        from .agents.reference import grasps as mod     # noqa: PLC0415
    return mod


_G = _load_impl()

GraspType = _G.GraspType
TAXONOMY: dict = _G.TAXONOMY
THUMB_ENVELOPE: dict = _G.THUMB_ENVELOPE
THUMB_ENVELOPES: dict = getattr(_G, "THUMB_ENVELOPES", {"functional": _G.THUMB_ENVELOPE})
Approach = _G.Approach
_PAD = set(getattr(_G, "PAD_DIGITS", {}))          # pad-opposition types with a solved shape (9, 24, 33, 27, 12)

# What was tested, in this simulator's hand harness (free objects lifted unless noted). Keep in step with the status
# flags of the implementation (GraspType.validated).
EVIDENCE = {
    1: "free cylinders r ~34 mm (0.3-0.5 kg): palm, fingers and thumb wrapped, held through a 10 cm lift; "
       "thumb='natural' also holds a free bottle-sized cylinder",
    2: "contacts hold on a fixed thin rod (r 15 mm); not tested lifting",
    3: "free bottle-sized cylinder (r 34 mm, 0.5 kg, either hand): palm, fingers and thumb wrapped through a lift "
       "(legacy thumb; thumb='natural' did not hold the palm)",
    9: "free thin rod (r 8 mm, 10 g), pads just under its top, opposed: closed and lifted 5 cm",
    11: "from above (sphere_frame), free spheres r 35-40 mm (0.15-0.2 kg): palm, >= 3 fingers and thumb through a "
        "10 cm lift; at r 30 mm only 2 fingers touch",
    14: "threaded ~15 mm cap (presented at 60 deg or upright) incl. a 60 deg wrist turn; free cap lifted and carried; "
        "preload (0.016, 0.011) presses 15-23 N per tip; roll adds ~20 deg of cap turn per stroke",
    24: "free rod r 6 mm (10 g), contacts near the fingertips: closed and lifted; on r 3-4 mm the pads are only "
        "130-150 deg apart",
    33: "as 9 (the solved posture is close to the palmar pinch)",
    27: "the shape solves, but on a free small cap the index and middle did not touch",
    12: "the shape solves on a r 25 mm lid, but the index did not touch",
}


def status(gtype) -> str:
    """"validated" (picks up and holds a free object), "static" (contacts hold on a fixed object; not tested
    lifting), "shape only" (targets exist: not checked, or the check failed) or "data only" (no shape). See
    EVIDENCE[num]."""
    g = _gtype(gtype)
    v = getattr(g, "validated", "")
    if v in ("validated", "static"):
        return v
    return "shape only" if (g.shape_family or g.num in _PAD or v == "shape") else "data only"


def by_name(name: str):
    """The GraspType called `name` (case-insensitive), e.g. by_name("tripod")."""
    return _G.by_name(name)


def list_types(implemented_only: bool = False) -> list[dict]:
    """[{num, name, kind, opposition, thumb, digits, status, evidence}] for the 33 types (only those with a shape if
    implemented_only)."""
    out = []
    for n, g in sorted(TAXONOMY.items()):
        st = status(n)
        if implemented_only and st == "data only":
            continue
        out.append({"num": n, "name": g.name, "kind": g.kind, "opposition": g.opposition, "thumb": g.thumb,
                    "digits": list(g.digits), "status": st, "evidence": EVIDENCE.get(n, "")})
    return out


def _gtype(gtype):
    if isinstance(gtype, GraspType):
        return gtype
    if isinstance(gtype, str) and not gtype.isdigit():
        return _G.by_name(gtype)
    return TAXONOMY[int(gtype)]


def _side(side: str) -> str:
    s = str(side).strip().lower()
    if s in ("r", "right"):
        return "R"
    if s in ("l", "left"):
        return "L"
    raise ValueError(f"side must be 'R' or 'L', not {side!r}")


# ---- shapes ---------------------------------------------------------------------------------------------------------
def shape(gtype, side: str, radius: float, close: float = 1.0, squeeze: float = 0.0, **options) -> dict[str, float]:
    """Hand targets {actuator name: value} for grasp `gtype` on an object of size `radius` (m).

    radius: cylinder / sphere radius for the wraps and spheres; the radius of the cylinder the pads hold for the
      tripod (14) and the pad grasps (9 palmar pinch, 24 tip pinch, 33 inferior pincer, 27 quadpod, 12 precision
      disk: a cap, a rod, a lid).
    close in [0, 1]: 0 = the preshape (open, thumb out of the way: use it during the transport), 1 = the shape whose
      pads just meet the object. Values in between interpolate (the thumb closes over the second half).
    squeeze (rad): added to the flexors past contact so the PD presses (0.2-0.3 holds a light object). How hard a
      finger can press is set by the grip channel (API.md 4.5), not by the shape.

    Options (all optional):
      wraps / spheres: tilt_deg (knuckle line vs the object axis, default 15), thumb ("legacy" = strong opposed
        thumb, default; "natural" = a thumb kept inside THUMB_ENVELOPE, gentler), thumb_squeeze (rad, the thumb's own
        squeeze; on a free object a thumb pressing as hard as the fingers can push it off the palm), natural (clip
        the thumb into THUMB_ENVELOPE), rim_h (m: short open containers, the rim this far above the grasp height;
        the thumb goes round the outside below the rim first, then the fingers), index ("straight" keeps the index
        tip out of an opening), palm_pull (True: middle / ring / little flex past contact and pull a free object
        onto the palm).
      tripod (14): h (m, pad height above the cap's base, default 0.011), preload=(thumb_m, fingers_m) (each pad aims
        that far inside the wall: (0.016, 0.011) presses ~15-23 N per tip on a cap held by something else; a FREE
        light cap pops out above ~(0.006, 0.006)), roll in [-1, 1] (the preloaded pads rolled round the cap axis by
        up to ~25 deg, + = counter-clockwise seen from above the cap = unscrewing; sweep it -1 -> +1 during a wrist
        turn and the fingers add ~20 deg of cap rotation to the stroke; tripod_roll() gives the two ends),
        axis_tilt_deg / axis_tilt_dir_deg (where the cap's axis points in the hand frame: tilt from the palm normal
        toward the wrist, and the tilt's direction, defaults 28.4 / 12; pick them so your arm can reach the pose
        and turn the cap).
      pad grasps (9, 24, 33, 27, 12): h (pad height above the object's base point, default 0.011); the shape is an
        IK solve putting the participating pads on the cylinder's side, opposed (pad="legacy": the older
        chord-model pinch for 9 / 24 / 33).
    The first call takes ~1 s (hand geometry); call shapes in __init__ or cache them, not every tick."""
    return _G.shape(_gtype(gtype).num, _side(side), float(radius), close=float(close), squeeze=float(squeeze),
                    **options)


def thumb_comfort(targets: dict, envelope=None, gtype=None) -> tuple[bool, list]:
    """(ok, violations): is every thumb joint in `targets` (rad, keys with or without the side prefix) inside a
    natural envelope, and no two joints near the ends of their range at once? Human thumbs rarely sit at their
    limits. envelope: a dict {joint: (lo_deg, hi_deg)} or a name in THUMB_ENVELOPES: "functional" (everyday
    activities: IP -5..35, MCP 0..45, opposition <= 45; the default), "power" (palm-opposition grasps), "pad"
    (fingertip grasps: opposition up to 54, IP -15..45), "twist" (loaded twisting: IP up to 74). gtype: use the
    envelope for that grasp type (envelope_for)."""
    if gtype is not None and envelope is None and hasattr(_G, "envelope_for"):
        envelope = _G.envelope_for(_gtype(gtype).num)
    try:
        return _G.thumb_comfort(targets, envelope)
    except TypeError:
        return _G.thumb_comfort(targets, THUMB_ENVELOPES[envelope] if isinstance(envelope, str) else envelope)


def envelope_for(gtype) -> dict:
    """The thumb envelope {joint: (lo_deg, hi_deg)} for a grasp type: palm opposition -> "power", pad / side
    opposition -> "pad"."""
    return _G.envelope_for(_gtype(gtype).num) if hasattr(_G, "envelope_for") else THUMB_ENVELOPE


def clamp_thumb(targets: dict, envelope=None) -> dict:
    """`targets` with every thumb joint clipped into an envelope (default the functional one; a name or a dict, as
    in thumb_comfort)."""
    try:
        return _G.clamp_thumb(targets, envelope)
    except TypeError:
        return _G.clamp_thumb(targets)


# ---- placement ------------------------------------------------------------------------------------------------------
def palm_frame(gtype, side: str, axis, center, radius: float, region=(0.0, 0.0), **options):
    """(wrist_pos (3,), R_world_hand (3, 3), info): the wrist pose (RightHand / LeftHand link) for grasp `gtype`.
    * Wraps (1-5): the palm on the object's side at `region` = (height along `axis` from `center` (m), azimuth
      (deg)): palm normal toward the axis, knuckle line along the axis (tilted by tilt_deg, default 15), thumb toward
      +axis. Options: tilt_deg, standoff, taper_deg or profile=[(h, r), ...] (tapered objects).
    * Spheres (10, 11, 26, 28): from above by default: `center` = the sphere's centre, `axis` = up, the palm over it
      and the fingers pointing toward azimuth region[1] (sphere_from_above=False: from the side, like a wrap).
    * Tripod (14) and pad grasps (9, 24, 33, 27, 12): `center` = the object's base point on its axis (a cap's frame
      origin), `axis` out of its top, region = (pad height above `center`, azimuth of the thumb pad); the hand comes
      down the axis. Options: axis_tilt_deg / axis_tilt_dir_deg (tripod).
    info: `p_contact`, `n_out` (outward normal), `c_hand` (object point in the hand frame); tripod / pads also `pads`
    (planned pad points), `pad_az`, `gap`. Reach the wrist pose with your IK (API.md section 6)."""
    return _G.palm_frame(_gtype(gtype).num, _side(side), axis, center, radius, region=region, **options)


def approach(gtype, side: str, axis, center, radius: float, region=(0.0, 0.0), standoff: float = 0.04,
             press: float | None = None, lift: float = 0.0, **options):
    """An Approach for grasp `gtype` at `region` (see palm_frame): `.pre_pos` (standoff pose, `standoff` m out along
    the outward normal), `.pos` (final wrist target: the contact pose pushed `press` m further in, so the palm seats on
    a free object; default 4 mm for wraps, 0 for the tripod and pad grasps), `.R` (fixed hand orientation), `.direction` (unit, the
    palm normal: the straight final approach), `.distance`, `.contact_pos` (the wrist position when the pads first
    touch), `.above` (a waypoint `lift` m above pre_pos, for over-and-down paths that keep the forearm off the
    table), `.at(s)` -> (pos, R) at fraction s of the straight approach, `.waypoints()`, `.info` (`p_contact`: the
    surface point under the palm centre; `n_out`: the outward surface normal there; for the tripod also `pads`: the
    planned fingertip contact points, and `gap`: their largest azimuth gap, deg)."""
    kw = dict(options)
    if press is not None:
        kw["press"] = press
    return _G.approach(_gtype(gtype).num, _side(side), axis, center, radius, region=region, standoff=standoff,
                       lift=lift, **kw)


def sphere_frame(side: str, axis, center, radius: float, az_deg: float = 0.0, standoff: float = 0.0):
    """Wrist pose (pos, R, info) for a power sphere from above: palm over the sphere centre `center` from the +axis
    side, fingers toward azimuth az_deg; standoff lifts the hand along +axis."""
    return _G.sphere_frame(_side(side), axis, center, radius, az_deg=az_deg, standoff=standoff)


def tripod_frame(side: str, axis, center, radius: float, region=(0.011, 0.0), standoff: float = 0.0, **options):
    """Wrist pose (pos, R, info) for the tripod (14) on a cap: `center` = the cap's base point, `axis` out of its
    top, region = (pad height, thumb azimuth). Options: axis_tilt_deg / axis_tilt_dir_deg."""
    return _G.tripod_frame(_side(side), axis, center, radius, region=region, standoff=standoff, **options)


def pad_frame(gtype, side: str, axis, center, radius: float, region=(0.011, 0.0), standoff: float = 0.0):
    """Wrist pose (pos, R, info) for a pad grasp (9, 24, 33, 27, 12) on a cylinder (as tripod_frame)."""
    return _G.pad_frame(_gtype(gtype).num, _side(side), axis, center, radius, region=region, standoff=standoff)


def tripod_roll(radius: float, h: float = 0.011, deg: float = 50.0, preload=(0.016, 0.011), side: str = "R",
                **options) -> tuple[dict, dict]:
    """(start, end) hand targets for an in-hand roll stroke of the tripod: the preloaded pads at -deg/2 and +deg/2
    round the cap axis (+ = counter-clockwise seen from above the cap: unscrewing), the cap fixed in the hand.
    Blend from start to end during the wrist turn (or use shape(14, ..., roll=s))."""
    a, b = _G.tripod_roll(radius, h, deg, preload, **options)
    S = _side(side)
    return {f"{S}_{k}": v for k, v in a.items()}, {f"{S}_{k}": v for k, v in b.items()}


def azimuth_toward(axis, point, target) -> float:
    """The region azimuth (deg) whose surface point faces `target` (e.g. your shoulder or current wrist position) for
    an object with `axis` through `point`: the palm then lands on the side the hand comes from."""
    return _G.azimuth_toward(axis, point, target)


def axis_basis(axis):
    """(a, e1, e2): the unit axis and the two directions azimuth 0 and 90 deg refer to."""
    return _G.axis_basis(axis)


def radius_at(profile, h: float) -> float:
    """Outer radius at height h from a profile [(h, r), ...] (linear)."""
    return _G.radius_at(profile, h)


def taper_at(profile, h: float) -> float:
    """Side slope (deg, > 0 = wider toward +axis) at height h from a profile [(h, r), ...]."""
    return _G.taper_at(profile, h)


# ---- composing actions ---------------------------------------------------------------------------------------------
def to_action(targets, info: dict, shape_targets: dict) -> np.ndarray:
    """A copy of the (nu,) target vector `targets` with the entries named in `shape_targets` replaced (actuator names
    from info["actuator_names"]). Raises KeyError for a name this body does not have."""
    idx = {n: i for i, n in enumerate(info["actuator_names"])}
    bad = [k for k in shape_targets if k not in idx]
    if bad:
        raise KeyError(f"not actuators of this body: {bad[:6]}")
    out = np.array(targets, dtype=np.float64).copy()
    for k, v in shape_targets.items():
        out[idx[k]] = float(v)
    return out


def blend(a: dict, b: dict, s: float) -> dict:
    """Per-key linear interpolation (1 - s) a + s b over the keys of both (a key in only one keeps its value). Use it
    to morph the hand from one shape to another while the arm moves (e.g. preshape -> grasp)."""
    s = float(s)
    out = {k: v for k, v in a.items() if k not in b}
    out.update({k: v for k, v in b.items() if k not in a})
    out.update({k: (1.0 - s) * a[k] + s * b[k] for k in a.keys() & b.keys()})
    return out


def min_jerk(s: float) -> float:
    """The minimum-jerk time profile 10 s^3 - 15 s^4 + 6 s^5 for s in [0, 1] (clipped): smooth start and stop."""
    s = min(max(float(s), 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


# ---- choosing a grasp ----------------------------------------------------------------------------------------------
_KINDS = {
    "cylinder": "cylinder", "bottle": "cylinder", "can": "cylinder", "cup": "cylinder", "glass": "cylinder",
    "mug": "cylinder", "jar": "cylinder", "handle": "cylinder", "rod": "cylinder", "tube": "cylinder",
    "sphere": "sphere", "ball": "sphere", "apple": "sphere", "orange": "sphere", "fruit": "sphere",
    "cap": "cap", "lid": "cap", "knob": "cap", "bottle cap": "cap", "dial": "cap",
    "small": "small", "pen": "small", "pencil": "small", "coin": "small", "key": "small", "card": "flat",
    "plate": "flat", "sheet": "flat", "book": "flat",
}


def suggest(kind: str, size: float, intent: str = "hold") -> list[dict]:
    """Candidate grasp types for an object, best first: [{num, name, status, why}].

    kind: "cylinder" (bottle, cup, can, handle, rod), "sphere" (ball, fruit), "cap" (lid, knob, dial), "small" (pen,
    key, coin) or "flat" (card, plate, book). size: the radius (m) of the part you grasp (half the thickness for flat
    objects). intent: "hold" / "lift" / "pour" / "carry" (power: palm contact, stable under load) or "twist" /
    "unscrew" / "place" / "precise" (precision: fingertips, fine control). A rule of thumb from the taxonomy, not a
    planner: check the result in simulation."""
    k = _KINDS.get(str(kind).strip().lower(), str(kind).strip().lower())
    r = float(size)
    precise = str(intent).strip().lower() in ("twist", "unscrew", "screw", "turn", "place", "precise", "precision",
                                              "pinch", "rotate")
    c: list[tuple[int, str]] = []
    if k == "cylinder":
        if precise and r <= 0.025:
            c += [(14, "fingertips around the side: twisting / fine placement of a small cylinder"),
                  (9, "thumb-index pads, when two contacts are enough")]
        if r >= 0.02:
            c += [(1, "palm wrapped round a large cylinder (r 20-45 mm): stable for lifting, carrying, pouring"),
                  (3, "medium wrap, thumb more adducted (along the fingers)")]
        elif r >= 0.008:
            c += [(2, "fingers wrapped round a thin cylinder (r 8-20 mm), thumb over them"),
                  (3, "medium wrap")]
        else:
            c += [(9, "palmar pinch: thumb and index pads on a thin rod, picked from above"),
                  (24, "tip pinch for a very thin rod"), (2, "small diameter wrap")]
        if precise and r > 0.025:
            c += [(14, "a tripod only for light, small objects; large cylinders want a power grasp")]
    elif k == "sphere":
        if precise:
            c += [(14, "tripod: fingertips around a small sphere"), (9, "palmar pinch for small spheres")]
        c += [(11, "power sphere from above: palm over the ball, all fingers round it (r 35-40 mm tested)"),
              (28, "sphere 3-finger (thumb, index, middle + palm), smaller balls")]
    elif k == "cap":
        c += [(14, "tripod on the cap's side: thumb, index and middle tips ~120 deg apart; turns the cap"),
              (9, "palmar pinch (thumb-index) when the cap is small or only lifted"),
              (24, "tip pinch for a very small cap")]
    elif k == "small":
        c += [(24, "tip pinch: thumb tip on index tip"), (9, "palmar pinch: pads"), (14, "tripod, for a pen-like object")]
    elif k == "flat":
        c += [(16, "lateral pinch: thumb pad on the side of the index (data only)"),
              (9, "palmar pinch on the edge")]
    else:
        raise ValueError(f"unknown kind {kind!r}: use cylinder, sphere, cap, small or flat")
    seen, out = set(), []
    for n, why in c:
        if n in seen:
            continue
        seen.add(n)
        out.append({"num": n, "name": TAXONOMY[n].name, "status": status(n), "why": why})
    return out


__all__ = ["GraspType", "TAXONOMY", "THUMB_ENVELOPE", "THUMB_ENVELOPES", "EVIDENCE", "Approach", "status",
           "by_name", "list_types", "shape", "thumb_comfort", "envelope_for", "clamp_thumb", "palm_frame",
           "approach", "sphere_frame", "tripod_frame", "pad_frame", "tripod_roll", "azimuth_toward", "axis_basis",
           "radius_at", "taper_at", "to_action", "blend", "min_jerk", "suggest"]


def __getattr__(name: str) -> Any:          # other implementation helpers, on request
    if name in ("tripod_solve", "pad_solve", "wrap_angles", "phalanges"):
        return getattr(_G, name)
    raise AttributeError(name)

