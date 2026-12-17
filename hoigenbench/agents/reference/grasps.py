"""Grasp primitives: the Feix GRASP taxonomy (33 types; the labels OpenTouch uses for its tactile maps), parametric
hand shapes for the types the reference controllers use, and their placement on an object's contact region.

    from hoigenbench.agents.reference import grasps as G

    G.TAXONOMY[1]                                   # GraspType(num=1, name="Large Diameter", kind="power", ...)
    q = G.shape(1, "L", radius=0.034, close=1.0)    # {"L_thumb_cmc_flex": rad, ..., "L_index_curl": rad, ...}
    q0 = G.shape(1, "L", radius=0.034, close=0.0)   # the preshape (open, thumb abducted) for the approach
    pos, R, info = G.palm_frame(1, "L", axis=(0, 0, 1), center=bottle_base, radius=0.034,
                                region=G.REGIONS["bottle.body"])   # wrist (= {S}Hand frame) target pose

API
* TAXONOMY {num: GraspType}: all 33 types as data; GraspType.validated ("validated" / "static" / "shape" / "") with the
  evidence in VALIDATION[num] (validated: 1, 3, 9, 11, 14, 24, 33; static: 2; shape only: 27, 12).
* Pad grasps by IK (9 palmar pinch, 24 tip pinch, 33 inferior pincer, 27 quadpod, 12 precision disk; PAD_DIGITS):
  shape(g, side, r, close, h=) (pad="legacy" = the old open-loop pinch shapes), palm_frame / approach(g, side, axis,
  base, r, region=(h, thumb_az)) = pad_frame (down the object's axis, as the tripod); pad_solve(g, r, h) the solve.
* Power sphere from above: palm_frame / approach(11, side, up_axis, sphere_centre, r, region=(0, finger_az)) =
  sphere_frame (sphere_from_above=False: the old cylinder-style placement).
* TAXONOMY {num: GraspType}: all 33 types as data (power / intermediate / precision, opposition palm / pad / side,
  thumb abducted / adducted, virtual fingers, participating digits). `by_name(name)`.
* shape(gtype, side, radius, close=1.0, squeeze=0.0) -> {actuator target name: value}: targets for the hand's
  position actuators (joint angles in rad; `*_curl` = the curl tendon pip + 0.4 dip). `radius` is the object's
  size parameter (cylinder / sphere radius; for pinches half the aperture). close 0 = preshape, 1 = the shape that
  just meets the object, `squeeze` (rad) is added to every flexor past contact so the PD presses (0.2-0.3 holds).
  Finger flexion is not tuned per object: each long finger is a chain (proximal, middle, distal phalanx lengths of
  this hand, hand_geometry) wrapped around a circle of radius radius + finger half-thickness, in the finger's
  flexion plane (an ellipse when the knuckle line is tilted off the axis); the MCP starts on the palm's tangent line.
  The thumb uses the same chord rule; its abduction grows with the aperture.
* Short objects / open containers (shape options, default off): rim_h (thumb tucked, then round the outside to
  below the rim along THUMB_UNDER_RIM_PATH, first), index ("straight" | (MCP deg, curl)), palm_pull (middle / ring /
  little flexed past contact to 90 deg / curl 2.9: pull a free object onto the palm). thumb_path(rim_h) gives the path.
  VARIANTS["cup_natural"]: the same recipe with the thumb (closed, path, tuck) and fingers inside the natural limits
  ("power" envelope, 6 deg joint margins), validated on the free cup at 4 azimuths.
  VARIANTS["cup"] = {"shape": {...}, "place": {...}}: fork D's calibrated cup recipe (tilt 12, cx 88 mm, h 46 mm,
  press 10 mm, over-and-down 5 cm); validated on the real tapered cup, free: test_grasps.run_cup.
* Tripod (14): shape(14, side, R_cap, close, h=, squeeze=) and palm_frame / approach(14, side, cap_axis, cap_base,
  R_cap, region=(h, thumb_az)) use tripod_solve: IK putting the thumb / index / middle fingertip contacts on the cap
  wall at height h, <= 130 deg apart (rubric surround: 180), pads toward the axis, the thumb inside the natural
  envelope; the hand comes down the cap axis; axis_tilt_deg 28.4 / axis_tilt_dir_deg 12 (TRIPOD2's cap axis in the
  hand frame); neck / shoulder / cap clearance for non-distal links. Preload: preload=(thumb_m, fingers_m) (or
  squeeze / thumb_squeeze rad x 10 mm/rad) aims each pad inside the wall with the cap pose FIXED (tripod_preload;
  preload_mode="free" = the old re-solve). (0.016, 0.011): 15-22 N per tip on the threaded cap; a free 3 g cap only
  stays in the pinch up to ~(0.006, 0.006) (3-7 N): the index / middle pads point down the axis and a hard squeeze
  pushes it out. tripod="legacy" = TRIPOD2.
  Screw variant (reach): shape / palm_frame / approach(14, ..., variant="screw") (or cap_pin=(x, y, z)) pin the cap's
  mid-skirt in the hand frame at TRIPOD2's CAP_IN_HAND2 (TRI_SCREW_PIN; solved 1.1 mm off), same axis, pads 135 deg,
  "pad" thumb, 6 deg joint margins; preload / roll work as for the default (default calls are unchanged).
  In-hand roll: shape(14, ..., preload=(t, f), roll=s), s in [-1, 1] -> the pads s x TRI_ROLL_MAX (25 deg) round the
  cap axis (+ = counter-clockwise from above = unscrew), cap pose fixed in the hand, thumb in the "pad" envelope;
  tripod_roll(R, h, deg, preload) -> (start, end) targets. Sweep -1 -> +1 during each stroke's wrist turn, regrip at
  -1: +18..21 deg of cap rotation per stroke on top of the wrist's (test_grasps.run_tripod_lib roll_sweep).
  shape(14, close=0, roll=s, preload=...) is the rolled OPEN shape (pads TRI_OPEN off the wall at the same azimuths):
  release a roll stroke to it (radial), reset the roll in the air (open s -> open -s), then close at -s (screw: mirrored).
  tripod_frame(...) is the placement; REGIONS["cap.side"] h 11 mm.
* Wrap thumb: shape(..., thumb="legacy") (default for now: the validated POWER-test thumb, IP 41 / cmc abd 35, outside
  the envelope) or thumb="natural": the hold inside the envelope (cmc -5 / 33 / 30, MCP ~23, IP <= 34, squeeze
  clipped), preshape (-29, 22, 24, 1, -4) (radial thumb, one joint near its end, approach only). NAT_WRAP holds it.
* Population thumb prior (reference): OpenTouch glove pose at grasp peaks, 778 clips / 8 recordings (fork A, results/
  assist_dev/grasps/A/opentouch): thumb IP 5-25, MCP 24-46 deg (5-95 %), nearly the same for every labelled grasp type
  (the glove pose does not resolve the thumb per grasp), so it is a population prior, not a per-grasp envelope.
* Natural thumb: thumb_comfort(targets, envelope=None, gtype=None) -> (ok, violations); per-grasp envelopes in
  THUMB_ENVELOPES ("functional" = THUMB_ENVELOPE, Hume 1990; "power"; "pad"; "twist"), envelope_for(gtype) picks
  power / pad from the Feix opposition type; sources in the comment above THUMB_ENVELOPES. Default (no gtype): the
  functional THUMB_ENVELOPE (>= 6 deg inside every range, IP
  -5..35, MCP 0..45, opposition <= 45, no two joints at an end); thumb_mid_residuals(q) for IK; clamp_thumb(q);
  shape(..., natural=True) clips the thumb.
* palm_frame(gtype, side, axis, center, radius, region=(h, az_deg), ...) -> (wrist_pos, R_world_hand, info): for the
  wraps / sphere, the palm sits on the surface at height h along the axis (from `center`) and azimuth az (deg, from
  the world x axis projected off `axis`), palm normal toward the axis, knuckle line along the axis tilted by `tilt`
  (the thumb end distal; the rubric's knuckle check allows 45), thumb toward +axis. `standoff` backs the palm off
  along the outward normal (approach start). info: contact point, outward normal, the object centre in the hand frame.
  Tapered objects: taper_deg, or profile=[(h, r), ...] (radius and taper at h; REGIONS["cup.body"]["profile"]);
  radius_at / taper_at read a profile.
* approach(gtype, side, axis, center, radius, region, standoff=0.04, press=0.004, lift=0.0) -> Approach: pre_pos
  (standoff pose, backed off along the outward normal), pos (final target: the palm_frame pose pushed `press` past
  contact so the palm seats on a free object), R (fixed), direction (unit, = palm normal), distance, contact_pos,
  above (over-and-down waypoint `lift` m above pre_pos), at(s) -> (pos, R) along the line, waypoints().
* azimuth_toward(axis, point, target) -> deg: the region azimuth whose surface point faces `target` (the shoulder or
  the current wrist), so the palm lands on the side the hand comes from.
* REGIONS: named contact regions (h above the object's base frame, azimuth) for the drink_water objects.
* wrap_angles(radius, side): the per-joint flexion the chord model gives (for diagnostics).

Validated (tests/test_grasps.py; numbers in results/assist_dev/grasps/A/validation.json): placed by palm_frame,
approached to the planned palm pose, closed (close 0.6 -> 1 -> squeeze 0.25), the rubric's cyl() parts (palm, >= 3
fingers, thumb, azimuth gap <= 180, knuckles <= 45) all hold for type 1 on static cylinders of r 15 (type 2), 33.5
(cup), 34 (bottle; also tilted 30 deg, and type 3) and 45 mm, pads off and on; r 50 mm fails the wrap (thumb CMC
abduction saturates). On a FREE object (0.5 kg bottle, 0.3 kg cup on a floor, no assist) the parts all hold once it is
lifted (bottle: palm 17 N, gap 149 deg, 7 mm / 9 deg slip over a 10 cm lift + 2 s hold); before the lift the palm is
at 0 N: the closing fingers press the object into the floor and its friction keeps the object ~6-9 mm off the palm.
So a controller (or the assist) that freezes the object-in-hand pose at the moment of closing, while the object still
stands on the table, freezes the palm gap: capture it after lift-off, or bias it a few mm into the palm.
Types 11, 14, 9, 24 are shape-only: 14 is the calibrated tripod (TRIPOD2, right_cap) opened radially for other cap
radii; 11 / 9 / 24 follow the same chord rule but are not yet checked against a rubric predicate.

Hand frame ({S}Hand body, both sides): palm normal -z, thumb -y; fingers -x (right) / +x (left).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

D = math.radians
LONG = ("index", "middle", "ring", "little")
SOMA = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
CURL_FREE = 1.0 + 0.4 * 2.0 / 3.0           # curl tendon per unit pip in free motion (dip = 2/3 pip)


# ---- the hand the shapes are solved on (2026-11-13, drink_water v2) -------------------------------------------------
# Every shape, pad solve and placement in this module was calibrated on SOMA-X c000's hand. set_subject(subject) solves
# them on another body's hand instead (the phalanges, the tripod and pad kinematics), and carries the placement
# constants calibrated on c000 (CYL_CX, SPHERE_CX, PALM_T, the VARIANTS' cx, the tripod's cap pin) over relative to the
# hand's measured MCP line and palm surface (hand_measures). SMPL-X neutral's index / middle MCPs sit 14.8 mm further
# from the wrist and its palm pads 5.8 mm nearer the hand frame than c000's. Without set_subject: c000 (unchanged to the
# bit) when its body is available, else the one body vendored with the package (a model-under-test workspace holds only
# its task's subject).
_SUBJECT: dict | None = None
C000_MCP = 0.0898207                # m, c000: wrist -> mean index / middle MCP along the hand's long axis (_measures)
C000_PALM_DEPTH = 0.032608036       # m, c000: mean thenar / hypothenar pad depth below the hand frame


def _subject_id(s) -> dict | None:
    if not s:
        return None
    from hoigenbench.sim.body import DEFAULT_SUBJECT
    s = {k: s[k] for k in ("set", "version", "id") if k in s}
    return None if s == {k: DEFAULT_SUBJECT[k] for k in ("set", "version", "id")} else s


@lru_cache(maxsize=1)
def _vendored_default() -> dict | None:
    """None (c000) if c000's body is available, else the only subject with a body.xml under the data roots."""
    from hoigenbench.assets import ASSETS_DIR, data_root
    from hoigenbench.sim.body import DEFAULT_SUBJECT
    roots = [data_root(), ASSETS_DIR]
    s = DEFAULT_SUBJECT
    if any((r / "people" / s["set"] / s["version"] / s["id"] / "body.xml").exists() for r in roots):
        return None
    found = sorted({p.parent for r in roots for p in (r / "people").glob("*/*/*/body.xml")})
    if len(found) == 1:
        d = found[0]
        return _subject_id({"set": d.parent.parent.name, "version": d.parent.name, "id": d.name})
    return None


def subject() -> dict | None:
    """The subject the shapes are solved on (None: c000)."""
    s = _SUBJECT if _SUBJECT is not None else _vendored_default()
    return None if s is None else dict(s)


def set_subject(subj) -> bool:
    """Solve every shape on `subj`'s hand from now on ({"set", "version", "id"}, e.g. info["constants"]["subject"];
    None = c000). Clears this module's caches. Returns True if the subject changed."""
    global _SUBJECT
    s = _subject_id(subj)
    if __import__("os").environ.get("HGB_GRASP_C000") == "1":     # dev A/B: keep c000's hand whatever the body
        s = None
    if s == _SUBJECT:
        return False
    _SUBJECT = s
    for f in list(globals().values()):
        if hasattr(f, "cache_clear") and getattr(f, "__module__", None) == __name__ and f is not _measures:
            f.cache_clear()
    return True


def clear_caches() -> None:
    """Drop this module's solve caches (e.g. after changing TRI_AXIS_DIR / TRI_AXIS_TILT)."""
    for f in list(globals().values()):
        if hasattr(f, "cache_clear") and getattr(f, "__module__", None) == __name__ and f is not _measures:
            f.cache_clear()


@lru_cache(maxsize=8)
def _measures(key: str | None) -> tuple[float, float]:
    """(wrist -> mean index / middle MCP along the hand's long axis, mean thenar / hypothenar pad depth below the hand
    frame) of the hand of subject `key` (json; None = c000), m."""
    import json
    from hoigenbench.sim.hand import build_hand, hand_geometry
    s = json.loads(key) if key else None
    P = np.asarray(hand_geometry(s)["sk"]["P"])
    mcp = 0.5 * (abs(P[6, 0] - P[0, 0]) + abs(P[11, 0] - P[0, 0]))
    hp = build_hand("Right", subject=s, pads=True)
    depth = -float(np.mean([a.pos[2] for a in hp.pad_anchors if a.body == "RightHand"]))
    return float(mcp), depth


def hand_measures() -> dict:
    """The current subject's palm vs c000's: "mcp" / "palm_depth" (m, see _measures) and their differences "d_mcp"
    (> 0: MCPs further from the wrist) and "d_palm" (> 0: palm surface further below the hand frame); 0 for c000."""
    import json
    s = subject()
    if s is None:
        return {"mcp": C000_MCP, "palm_depth": C000_PALM_DEPTH, "d_mcp": 0.0, "d_palm": 0.0}
    mcp, dep = _measures(json.dumps(s, sort_keys=True))
    return {"mcp": mcp, "palm_depth": dep, "d_mcp": mcp - C000_MCP, "d_palm": dep - C000_PALM_DEPTH}


def _shift_x() -> float:
    """c000-calibrated distances distal of the wrist -> this hand (along its long axis)."""
    return hand_measures()["d_mcp"]


def _shift_palm() -> float:
    """c000-calibrated palm-surface depths -> this hand."""
    return hand_measures()["d_palm"]


def _hand_pin(pin):
    """A c000 point in the right-hand frame (fingers -x, palm normal -z) carried over to this hand: shifted distally by
    d_mcp and toward the palm surface by d_palm."""
    if pin is None or subject() is None:
        return pin
    p = np.asarray(pin, float) + np.array([-_shift_x(), 0.0, -_shift_palm()])
    return tuple(float(v) for v in p)


# ---- taxonomy --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GraspType:
    num: int
    name: str
    kind: str                  # "power" | "intermediate" | "precision"
    opposition: str            # "palm" | "pad" | "side"
    thumb: str                 # "abd" | "add"
    vf: tuple[str, ...]        # virtual fingers, e.g. ("palm", "2-5") or ("1", "2")
    digits: tuple[str, ...]    # digits in contact (+ "palm")
    shape_family: str | None = None     # which parametric shape implements it (None: data only)
    note: str = ""
    validated: str = ""                  # "validated" | "static" | "shape" | "" (data only): see VALIDATION


_ALL = ("thumb", "index", "middle", "ring", "little")
_T = [
    # num, name, kind, opposition, thumb, virtual fingers, digits in contact, family
    (1, "Large Diameter", "power", "palm", "abd", ("palm", "2-5"), _ALL + ("palm",), "wrap"),
    (2, "Small Diameter", "power", "palm", "abd", ("palm", "2-5"), _ALL + ("palm",), "wrap"),
    (3, "Medium Wrap", "power", "palm", "add", ("palm", "2-5"), _ALL + ("palm",), "wrap"),
    (4, "Adducted Thumb", "power", "palm", "add", ("palm", "2-5", "1"), _ALL + ("palm",), "wrap"),
    (5, "Light Tool", "power", "palm", "add", ("palm", "2-5", "1"), _ALL + ("palm",), "wrap"),
    (6, "Prismatic 4 Finger", "precision", "pad", "abd", ("1", "2-5"), _ALL, None),
    (7, "Prismatic 3 Finger", "precision", "pad", "abd", ("1", "2-4"), ("thumb", "index", "middle", "ring"), None),
    (8, "Prismatic 2 Finger", "precision", "pad", "abd", ("1", "2-3"), ("thumb", "index", "middle"), None),
    (9, "Palmar Pinch", "precision", "pad", "abd", ("1", "2"), ("thumb", "index"), "pinch"),
    (10, "Power Disk", "power", "palm", "abd", ("palm", "2-5"), _ALL + ("palm",), "sphere"),
    (11, "Power Sphere", "power", "palm", "abd", ("palm", "2-5"), _ALL + ("palm",), "sphere"),
    (12, "Precision Disk", "precision", "pad", "abd", ("1", "2-5"), _ALL, None),
    (13, "Precision Sphere", "precision", "pad", "abd", ("1", "2-5"), _ALL, None),
    (14, "Tripod", "precision", "pad", "abd", ("1", "2", "3"), ("thumb", "index", "middle"), "tripod"),
    (15, "Fixed Hook", "power", "palm", "add", ("palm", "2-5"), ("index", "middle", "ring", "little", "palm"), None),
    (16, "Lateral", "intermediate", "side", "add", ("1", "2"), ("thumb", "index"), None),
    (17, "Index Finger Extension", "power", "palm", "add", ("palm", "3-5", "2"), _ALL + ("palm",), None),
    (18, "Extension Type", "power", "pad", "abd", ("1", "2-5"), _ALL, None),
    (19, "Distal Type", "power", "pad", "abd", ("1", "2-5"), _ALL, None),
    (20, "Writing Tripod", "precision", "side", "abd", ("1", "3"), ("thumb", "index", "middle"), None),
    (21, "Tripod Variation", "intermediate", "side", "abd", ("1", "3-4"), ("thumb", "index", "middle", "ring"), None),
    (22, "Parallel Extension", "precision", "pad", "add", ("1", "2-5"), _ALL, None),
    (23, "Adduction Grip", "intermediate", "side", "abd", ("2", "3"), ("index", "middle"), None),
    (24, "Tip Pinch", "precision", "pad", "abd", ("1", "2"), ("thumb", "index"), "pinch"),
    (25, "Lateral Tripod", "intermediate", "side", "add", ("1", "3"), ("thumb", "index", "middle"), None),
    (26, "Sphere 4-Finger", "power", "palm", "abd", ("palm", "2-4"), ("thumb", "index", "middle", "ring", "palm"),
     "sphere"),
    (27, "Quadpod", "precision", "pad", "abd", ("1", "2-4"), ("thumb", "index", "middle", "ring"), None),
    (28, "Sphere 3-Finger", "power", "palm", "abd", ("palm", "2-3"), ("thumb", "index", "middle", "palm"), "sphere"),
    (29, "Stick", "intermediate", "side", "add", ("1", "2"), ("thumb", "index"), None),
    (30, "Palmar", "power", "palm", "add", ("palm", "2-5"), ("index", "middle", "ring", "little", "palm"), None),
    (31, "Ring", "power", "pad", "abd", ("1", "2"), ("thumb", "index"), None),
    (32, "Ventral", "intermediate", "side", "add", ("1", "3"), ("thumb", "index", "middle"), None),
    (33, "Inferior Pincer", "precision", "pad", "abd", ("1", "2"), ("thumb", "index"), "pinch"),
]
# Physical validation in the standalone hand harness (tests/test_grasps.py; pads on unless noted). "validated" = the
# primitive (placement + shape) picks up and holds a FREE object with its contact pattern intact; "static" = the
# contact pattern holds on a fixed object only; "shape" = targets exist but the harness check fails / was not run.
VALIDATION = {
    1: dict(status="validated", evidence="bottle r34 / cup r33.5: rubric cyl() parts static and after a 10 cm free lift "
            "(0.5 / 0.3 kg); thumb='natural' also holds the free bottle (pads); cup: VARIANTS['cup'] (5 parts + tilt <= 5)"),
    2: dict(status="static", evidence="rod r15: cyl() parts on a fixed rod; a free 0.2 kg rod (h 18 cm) standing on the "
            "floor is knocked over by the approach (0/4)"),
    3: dict(status="validated", evidence="bottle r34: cyl() parts on a fixed cylinder; free 0.5 kg bottle (pads, legacy thumb) "
            "all parts after a 10 cm lift, L and R (palm 14-15 N, gap 152, slip 8 mm); thumb='natural' drops the palm (0/2)"),
    9: dict(status="validated", evidence="pad IK, free rod r8 h40 10 g, pads 6 mm under the top: tips / only tips / edge / "
            "opposed >= 150 deg closed and after a 5 cm lift, 2 azimuths x 2 preloads"),
    11: dict(status="validated", evidence="from above (sphere_frame), free sphere r35 / r40 (0.15 / 0.2 kg): palm, >= 3 "
             "fingers, thumb, surround after a 10 cm lift; r30: only 2 fingers (index misses)"),
    14: dict(status="validated", evidence="IK tripod: threaded cap (presented / upright) 6/6 incl. a 60 deg turn, free cap "
             "lift + carry 3/3; preload (16, 11) mm 15-23 N a tip; roll +20..24 deg per stroke"),
    24: dict(status="validated", evidence="pad IK (contact near the fingertip end), free rod r6 10 g, preload 1 mm: parts "
             "closed and lifted 2/2; r3-4 mm: lifted but contacts only 130-150 deg apart"),
    33: dict(status="validated", evidence="pad IK (index curled seed), free rod r8: as 9 (the solved posture is close to the "
             "palmar pinch: index PIP ~40 deg)"),
    27: dict(status="shape", evidence="pad IK solves (gap 116), but on a free 6 g cap index / middle never touch (lift 0/2)"),
    12: dict(status="shape", evidence="pad IK solves on a r25 lid, but the index never touches (lift 0/2)"),
}
TAXONOMY: dict[int, GraspType] = {t[0]: GraspType(*t) for t in _T}
TAXONOMY = {k: __import__("dataclasses").replace(g, validated=VALIDATION.get(k, {}).get("status", "")) for k, g in TAXONOMY.items()}


def by_name(name: str) -> GraspType:
    k = name.strip().lower().replace("-", " ")
    for g in TAXONOMY.values():
        if g.name.lower().replace("-", " ") == k:
            return g
    raise KeyError(name)


def _gtype(g) -> GraspType:
    if isinstance(g, GraspType):
        return g
    if isinstance(g, str):
        return by_name(g)
    return TAXONOMY[int(g)]


# ---- hand dimensions -------------------------------------------------------------------------------------------------
FINGER_HALF = 0.0085        # m, finger capsule radius + skin: the wrapped chain's axis sits this far off the surface
PALM_T = 0.024              # m, palm surface below the {S}Hand frame (tests/test_hand_grasp.py POWER)
CYL_CX = 0.072              # m, wrapped object's axis this far distal of the wrist under the palm (POWER, L_CYL_C)
TILT = 15.0                 # deg, knuckle line vs the object axis (thumb end distal), POWER
THUMB_ABD_PER_M = (600.0, 1800.0)   # deg of thumb CMC abduction per m of radius below / above 34 mm (r 45 mm
                                    # needs 1800 to close the wrap gap: 192 -> 176 deg; at 50 mm the CMC
                                    # abduction saturates (40 deg) and the gap stays 192: beyond this hand)


def cyl_cx(radius: float) -> float:
    """Object axis distal of the wrist for a wrap: 72 mm at r 34 mm (POWER), 65 mm at r 15 mm (a thin rod sits in the
    palm's flat part; at 72 mm it rides on the MCP pads and the palm never touches). On c000's hand; another subject's
    hand (set_subject) shifts it with its MCP line."""
    return CYL_CX + _shift_x() + min(0.0, radius - 0.034) * (0.007 / 0.019)


@lru_cache(maxsize=4)
def phalanges(subject_key: str | None = None) -> dict:
    """{digit: (proximal, middle, distal) lengths, m} and {digit: MCP distance distal of the palm-contact point} from
    the fitted hand (hand_geometry; the thumb has (proximal, distal))."""
    from hoigenbench.sim.hand import hand_geometry
    P = np.asarray(hand_geometry(subject())["sk"]["P"])
    out, mcp_x = {}, {}
    for d, j in (("index", 5), ("middle", 10), ("ring", 15), ("little", 20)):
        L = [float(np.linalg.norm(P[j + k + 1] - P[j + k])) for k in range(1, 4)]
        out[d] = tuple(L)
        mcp_x[d] = float(abs(P[j + 1, 0] - P[0, 0]))      # wrist -> MCP along the hand's long axis
    out["thumb"] = (float(np.linalg.norm(P[3] - P[2])), float(np.linalg.norm(P[4] - P[3])))
    return {"len": out, "mcp_x": mcp_x}


# ---- chord model -----------------------------------------------------------------------------------------------------
def _chord(l, R):
    return 2.0 * math.asin(min(1.0, l / (2.0 * R)))


def finger_wrap(l1, l2, l3, R, d):
    """(mcp, pip, dip) flexion (rad) for a finger whose MCP lies on the palm's tangent line, d past the tangent point,
    wrapping a circle of radius R (the chain's axis). Proximal phalanx from the MCP to the circle, then chords."""
    rho = math.hypot(R, d)
    beta = math.atan2(d, R)
    s = min(1.0, (d * d + l1 * l1) / (2.0 * l1 * rho))
    alpha = beta + math.asin(s)                 # flexion of the proximal phalanx off the palm line
    # with the centre at the origin, palm line y = R, fingers +x: end of the proximal phalanx
    E = np.array([d + l1 * math.cos(alpha), R - l1 * math.sin(alpha)])
    psi = math.atan2(E[1], E[0])
    t2, t3 = _chord(l2, R), _chord(l3, R)
    mcp = alpha
    pip = math.pi / 2 - alpha - psi + t2 / 2
    dip = (t2 + t3) / 2
    return mcp, pip, dip


def wrap_angles(radius: float, tilt_deg: float = TILT, d_scale: float = 1.0) -> dict:
    """{digit: (mcp, pip, dip)} (rad) wrapping a cylinder of `radius`, and the thumb's (mcp, ip)."""
    ph = phalanges()
    c = math.cos(D(tilt_deg))
    R = (radius + FINGER_HALF) / max(c, 0.5)              # the finger plane cuts the tilted cylinder in an ellipse
    out = {}
    for f in LONG:
        l1, l2, l3 = ph["len"][f]
        d = max(0.0, (ph["mcp_x"][f] - cyl_cx(radius))) * d_scale
        out[f] = finger_wrap(l1, l2, l3, R, d)
    lp, ld = ph["len"]["thumb"]
    Rt = radius + FINGER_HALF
    tp, td = _chord(lp, Rt), _chord(ld, Rt)
    out["thumb"] = (tp / 2, (tp + td) / 2)
    return out


# ---- shapes ----------------------------------------------------------------------------------------------------------
CYL_THUMB_PRE = (-30.0, 22.0, 24.0, -10.0, 0.0)     # thumb cmc_flex/abd/opp, mcp, ip (deg): POWER shape (open)
CYL_THUMB_34 = (-5.0, 35.0, 30.0)                   # cmc flex/abd/opp closed on the 34 mm cylinder (POWER close)
# tripod on the 15.2 mm cap (right_cap.TRIPOD2, calibrated in the integrated controller)
TRIPOD2 = {'thumb_cmc_flex': 0.3192, 'thumb_cmc_abd': 0.3949, 'thumb_cmc_opp': 1.0238, 'thumb_mcp_flex': 0.1506,
           'thumb_ip_flex': -0.3476, 'index_mcp_abd': -0.228, 'index_mcp_flex': 1.0213, 'index_curl': 0.3672,
           'middle_mcp_abd': -0.0889, 'middle_mcp_flex': 1.0426, 'middle_curl': 0.506, 'ring_mcp_flex': 1.3963,
           'ring_mcp_abd': 0.0873, 'ring_curl': 2.1002, 'little_mcp_flex': 1.4835, 'little_mcp_abd': 0.1745,
           'little_curl': 2.1002}
TRIPOD_R = 0.0152
LIMITS = {"thumb_cmc_flex": (-30, 45), "thumb_cmc_abd": (-30, 40), "thumb_cmc_opp": (-15, 60),
          "thumb_mcp_flex": (-15, 60), "thumb_ip_flex": (-20, 80), "mcp_flex": (-30, 90), "mcp_abd": (-15, 20),
          "curl": (-0.2, 2.9)}


def _lim(name, v):
    if name.endswith("_curl"):
        lo, hi = LIMITS["curl"]
        return float(np.clip(v, lo, hi))
    key = name if name.startswith("thumb") else ("mcp_flex" if name.endswith("mcp_flex") else "mcp_abd")
    lo, hi = LIMITS[key]
    return float(np.clip(v, D(lo), D(hi)))


# Natural wrap thumb (thumb="natural", the default): IP / MCP from the chord model, scaled and kept in the natural
# envelope (IP 15-30, MCP 15-35), CMC abduction <= 32; the preshape opens inside the envelope. thumb="legacy": the
# POWER-test thumb (IP 40-78 deg, cmc abd 35-37, preshape cmc flex -30 with MCP -10).
NAT_WRAP = {"cmc_flex": -5.0, "cmc_abd": 33.0, "cmc_opp": 30.0, "mcp_add": 4.0, "ip_scale": 1.0,
            "mcp_range": (15.0, 35.0), "ip_range": (15.0, 34.0), "abd_max": 33.0,
            # approach preshape: the thumb swung radially to -29 deg (one joint near its end, transient; MCP 1 / IP
            # -4 instead of the legacy -10 / 0, so never two ends): with cmc flex inside the envelope (>= -24) the
            # thumb meets the free bottle's near side during the close and knocks it over (test_grasps controls)
            "pre": (-29.0, 22.0, 24.0, 1.0, -4.0)}
INNER = 1.0                   # deg: commanded thumb targets stay this far inside THUMB_ENVELOPE (squeeze included)


def _nat_thumb(g: GraspType, radius: float, W: dict, da: float) -> tuple[dict, dict]:
    tm, ti = W["thumb"]
    N = NAT_WRAP
    fl, ab, op = N["cmc_flex"], N["cmc_abd"], N["cmc_opp"]
    if g.thumb == "add":
        ab, op, fl = ab - 15.0, op - 10.0, fl + 5.0
    if g.shape_family == "sphere":
        op, fl = op + 10.0, fl + 10.0
    mcp = float(np.clip(math.degrees(tm) + N["mcp_add"], *N["mcp_range"]))
    ip = float(np.clip(N["ip_scale"] * math.degrees(ti), *N["ip_range"]))
    cl = dict(thumb_cmc_flex=D(fl), thumb_cmc_abd=D(min(ab + da, N["abd_max"])), thumb_cmc_opp=D(min(op, 44.0)),
              thumb_mcp_flex=D(mcp), thumb_ip_flex=D(ip))
    p = N["pre"]
    pre = dict(thumb_cmc_flex=D(p[0]), thumb_cmc_abd=D(min(p[1] + max(0.0, da), N["abd_max"])), thumb_cmc_opp=D(p[2]),
               thumb_mcp_flex=D(p[3]), thumb_ip_flex=D(p[4]))
    return pre, cl


def clamp_thumb_inner(targets: dict, inner: float = INNER, envelope: dict | None = None) -> dict:
    """clamp_thumb with the envelope (default THUMB_ENVELOPE) shrunk by `inner` deg (a clamped joint is not 'at an
    end')."""
    env = {k: (lo + inner, hi - inner) for k, (lo, hi) in (envelope or THUMB_ENVELOPE).items()}
    out = dict(targets)
    for k, v in targets.items():
        j = k[2:] if k[:2] in ("R_", "L_") else k
        if j in env:
            out[k] = float(np.clip(v, D(env[j][0]), D(env[j][1])))
    return out


def _wrap_shape(g: GraspType, radius: float, tilt_deg: float, thumb: str = "natural") -> tuple[dict, dict]:
    """(preshape, closed-at-contact) for the cylindrical wraps (1-5) and the sphere family (10, 11, 26, 28)."""
    W = wrap_angles(radius, tilt_deg if g.shape_family == "wrap" else 0.0)
    pre, cl = {}, {}
    sphere = g.shape_family == "sphere"
    ks = SPHERE_SPREAD_SCALE * float(np.clip(radius / 0.04, 0.5, 1.25))
    spread = {"index": -8.0 * ks, "middle": 0.0, "ring": 6.0 * ks, "little": 12.0 * ks} if sphere else \
        {"index": 0.0, "middle": 0.0, "ring": 0.0, "little": 0.0}
    for f in LONG:
        mcp, pip, dip = W[f]
        if f not in g.digits:                        # e.g. 26 / 28: the unused fingers curl out of the way
            mcp, pip, dip = D(85), D(100), D(70)
        cl[f"{f}_mcp_flex"] = mcp
        cl[f"{f}_curl"] = pip + 0.4 * dip
        cl[f"{f}_mcp_abd"] = D(spread[f])
        pre[f"{f}_mcp_flex"] = 0.0
        pre[f"{f}_curl"] = 0.0
        pre[f"{f}_mcp_abd"] = D(spread[f])
    tm, ti = W["thumb"]
    da = (radius - 0.034) * THUMB_ABD_PER_M[radius > 0.034]   # deg: the thumb abducts with the aperture
    fl, ab, op = CYL_THUMB_34
    if g.thumb == "add":                             # medium wrap / adducted thumb: thumb lies along the object
        ab, op, fl = ab - 20.0, op - 15.0, fl + 5.0
    if sphere:
        op, fl = op + 15.0, fl + 10.0
    if thumb == "natural":
        tp, tc = _nat_thumb(g, radius, W, da)
        pre.update(tp)
        cl.update(tc)
        return pre, cl
    cl.update(thumb_cmc_flex=D(fl), thumb_cmc_abd=D(ab + da), thumb_cmc_opp=D(op), thumb_mcp_flex=tm,
              thumb_ip_flex=ti)
    p = CYL_THUMB_PRE
    pre.update(thumb_cmc_flex=D(p[0]), thumb_cmc_abd=D(p[1] + max(0.0, da)), thumb_cmc_opp=D(p[2]),
               thumb_mcp_flex=D(p[3]), thumb_ip_flex=D(p[4]))
    return pre, cl


def _tripod_shape(radius: float) -> tuple[dict, dict]:
    def radial_open(T, k):
        return {**T, "thumb_cmc_abd": T["thumb_cmc_abd"] + 0.25 * k, "thumb_ip_flex": T["thumb_ip_flex"] - 0.1 * k,
                "index_mcp_flex": T["index_mcp_flex"] - 0.2 * k, "middle_mcp_flex": T["middle_mcp_flex"] - 0.2 * k,
                "index_mcp_abd": T["index_mcp_abd"] - 0.1 * k, "middle_mcp_abd": T["middle_mcp_abd"] + 0.05 * k}
    k = (radius - TRIPOD_R) / 0.006                  # radial_open(1) moves the pads ~6 mm out (right_cap OPEN2)
    return radial_open(TRIPOD2, max(k, 0.0) + 1.0), radial_open(TRIPOD2, k)


def _pinch_shape(g: GraspType, radius: float) -> tuple[dict, dict]:
    """Palmar pinch (9) / tip pinch (24) / inferior pincer (33): thumb pad against the index pad (tip: DIPs flexed),
    aperture 2 * radius; middle-little curled out of the way."""
    tip = g.num in (24, 33)
    ph = phalanges()["len"]
    reach = sum(ph["index"]) * 0.9
    gap = min(2.0 * radius, reach)
    mcp = D(45) - math.asin(min(1.0, gap / (2 * reach)))       # index closes toward the thumb as the gap shrinks
    cl = {"index_mcp_flex": mcp, "index_curl": D(55 if tip else 30) * CURL_FREE, "index_mcp_abd": D(-5),
          "thumb_cmc_flex": D(15), "thumb_cmc_abd": D(30) + 0.5 * math.asin(min(1.0, gap / (2 * reach))),
          "thumb_cmc_opp": D(45), "thumb_mcp_flex": D(15), "thumb_ip_flex": D(20 if tip else 0)}
    for f in ("middle", "ring", "little"):
        cl.update({f"{f}_mcp_flex": D(80), f"{f}_curl": 2.1, f"{f}_mcp_abd": 0.0})
    pre = {**cl, "index_mcp_flex": cl["index_mcp_flex"] - D(20), "thumb_cmc_abd": cl["thumb_cmc_abd"] + D(15)}
    return pre, cl


# ---- natural thumb envelope ----------------------------------------------------------------------------------------
# Steady holds keep every thumb joint >= ~6 deg inside its range, IP in [-5, 35] (slight hyperextension only under
# load), MCP in [0, 45], CMC opposition <= 45; functional postures average ~21 deg MCP and ~18 deg IP flexion (Hume et
# al., J Hand Surg 15A:240 (1990)). Hard ranges: hoigenbench.sim.hand.RANGES.
THUMB_HARD = {"thumb_cmc_flex": (-30.0, 45.0), "thumb_cmc_abd": (-30.0, 40.0), "thumb_cmc_opp": (-15.0, 60.0),
              "thumb_mcp_flex": (-15.0, 60.0), "thumb_ip_flex": (-20.0, 80.0)}
THUMB_ENVELOPE = {"thumb_cmc_flex": (-24.0, 39.0), "thumb_cmc_abd": (-24.0, 34.0), "thumb_cmc_opp": (-9.0, 45.0),
                  "thumb_mcp_flex": (0.0, 45.0), "thumb_ip_flex": (-5.0, 35.0)}
THUMB_MID = {"thumb_cmc_flex": 15.0, "thumb_cmc_abd": 20.0, "thumb_cmc_opp": 30.0, "thumb_mcp_flex": 21.0,
             "thumb_ip_flex": 18.0}
END_MARGIN = 6.0              # deg: "at an end" = within this of a hard limit


# Per-grasp envelopes (docs/research/grasp_synergy_brief.md sections 4, 5, 7). Every range stays >= END_MARGIN inside
# the hand's hard range (THUMB_HARD), so "at an end" never passes as natural.
# * "functional" = THUMB_ENVELOPE: Hume et al. 1990 (11 ADLs, electrogoniometer): thumb MCP ~21, IP ~18 deg means.
# * "power" (palm opposition: wraps, sphere / disk): brief 7.7 keeps MCP 0-25 / IP 10-35 for power grasps; widened to
#   IP <= 45 / MCP >= -9 because loaded twisting of a jar lid reaches IP 36-86 deg with the MCP at -40..+6
#   (PMC3940744, Table 1) and no bottle / cup thumb data exist (brief 5); CMC abduction / opposition as functional
#   (the CMC carries the shape: Santello et al. 1998, thumb MCP / IP span only ~15 / ~5 deg across 57 postures).
# * "pad" (pad opposition: tripod, pinches, quadpod, precision disk): brief 5 / 7.7: IP in [-15, +40] (pulp-pinch IP
#   hyperextension has no norm; goniometry gives 0-20 deg passive), default +10..+25; MCP 0-15 (here -9..30);
#   CMC rotation up to ~60 deg (brief 7.7) -> opposition <= 54 (6 deg off the hard 60). Flag the pathological
#   "hitchhiker" pattern: IP hyperextended (< -5) together with MCP flexion > 30 deg (brief 5).
# * "twist" (loaded twisting strokes): IP up to 74 (jar twist 36-86, capped 6 deg off the hard 80), MCP -9..10.
THUMB_ENVELOPES = {
    "functional": THUMB_ENVELOPE,
    "power": {"thumb_cmc_flex": (-24.0, 39.0), "thumb_cmc_abd": (-24.0, 34.0), "thumb_cmc_opp": (-9.0, 45.0),
              "thumb_mcp_flex": (-9.0, 35.0), "thumb_ip_flex": (-5.0, 45.0)},
    "pad": {"thumb_cmc_flex": (-24.0, 39.0), "thumb_cmc_abd": (-24.0, 34.0), "thumb_cmc_opp": (-9.0, 54.0),
            "thumb_mcp_flex": (-9.0, 30.0), "thumb_ip_flex": (-15.0, 45.0)},
    "twist": {"thumb_cmc_flex": (-24.0, 39.0), "thumb_cmc_abd": (-24.0, 34.0), "thumb_cmc_opp": (-9.0, 54.0),
              "thumb_mcp_flex": (-9.0, 10.0), "thumb_ip_flex": (-5.0, 74.0)},
}


def envelope_for(gtype) -> dict:
    """The thumb envelope for a grasp type: palm opposition -> "power", pad / side opposition -> "pad"."""
    g = _gtype(gtype)
    return THUMB_ENVELOPES["power" if g.opposition == "palm" else "pad"]


def thumb_comfort(targets: dict, envelope: dict | str | None = None, gtype=None) -> tuple[bool, list]:
    """(ok, violations) for the thumb joints in `targets` (rad; keys with or without the side prefix): violations =
    [(joint, deg, (lo, hi), why)], why = "outside envelope", "N joints at an end" (within END_MARGIN of a hard
    limit at the same time) or "hitchhiker" (pad envelope: IP < -5 with MCP > 30). envelope: a dict, a name in
    THUMB_ENVELOPES, or None: envelope_for(gtype) if gtype is given, else the functional THUMB_ENVELOPE."""
    if isinstance(envelope, str):
        env = THUMB_ENVELOPES[envelope]
    elif envelope is not None:
        env = envelope
    else:
        env = envelope_for(gtype) if gtype is not None else THUMB_ENVELOPE
    out, ends = [], []
    deg = {}
    for k, v in targets.items():
        j = k[2:] if k[:2] in ("R_", "L_") else k
        if j not in env:
            continue
        dg = math.degrees(v)
        deg[j] = dg
        lo, hi = env[j]
        if not (lo - 1e-6 <= dg <= hi + 1e-6):
            out.append((j, round(dg, 1), (lo, hi), "outside envelope"))
        hl, hh = THUMB_HARD[j]
        if dg <= hl + END_MARGIN or dg >= hh - END_MARGIN:
            ends.append(j)
    if len(ends) >= 2:
        out.append((",".join(ends), None, None, f"{len(ends)} joints at an end"))
    if env is THUMB_ENVELOPES["pad"] and deg.get("thumb_ip_flex", 0.0) < -5.0 and deg.get("thumb_mcp_flex", 0.0) > 30.0:
        out.append(("thumb_ip_flex,thumb_mcp_flex", None, None, "hitchhiker"))
    return (not out), out


def thumb_mid_residuals(q: dict, sigma_out: float = 0.02, sigma_mid: float = 1.0) -> list[float]:
    """IK residuals (rad-scaled) for the thumb joints in q (rad, no prefix): a stiff hinge outside THUMB_ENVELOPE and
    a weak pull toward THUMB_MID."""
    r = []
    for j, (lo, hi) in THUMB_ENVELOPE.items():
        if j not in q:
            continue
        v = q[j]
        r.append((max(0.0, D(lo) - v) + max(0.0, v - D(hi))) / sigma_out)
        r.append((v - D(THUMB_MID[j])) / sigma_mid)
    return r


def clamp_thumb(targets: dict, envelope: dict | str | None = None) -> dict:
    """targets with every thumb joint clipped into `envelope` (dict or THUMB_ENVELOPES name; default the functional
    THUMB_ENVELOPE). For the tripod use envelope_for(14) ("pad"): its shapes are already inside it."""
    env = THUMB_ENVELOPES[envelope] if isinstance(envelope, str) else (envelope or THUMB_ENVELOPE)
    out = dict(targets)
    for k, v in targets.items():
        j = k[2:] if k[:2] in ("R_", "L_") else k
        if j in env:
            lo, hi = env[j]
            out[k] = float(np.clip(v, D(lo), D(hi)))
    return out


# ---- tripod (14) by inverse kinematics on the cap ---------------------------------------------------------------------
# The thumb, index and middle PAD points (hoigenbench.sim.pads anchors) are put on the side wall of a cylinder of radius
# R at height h above its base, ~120 deg apart (the rubric's tripod(): tips, only tips, edge >= 0.8 R, azimuth gap <=
# 180; the calibrated TRIPOD2 had index and middle side by side opposite the thumb: gap ~170-190 deg, "surround"
# failed on 61% of the unscrew frames), pad normals toward the axis, the cap pose in the hand frame free (5 dof), the
# joints regularised to TRIPOD2. Solved once per (R, h, opening) and cached.
TRI_JOINTS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex",
              "index_mcp_abd", "index_mcp_flex", "index_pip_flex", "middle_mcp_abd", "middle_mcp_flex", "middle_pip_flex")
TRI_CAP_IN_HAND2 = np.array([-0.09443, -0.02736, -0.0818])            # right_cap.CAP_IN_HAND2 (mid-skirt), seed
TRI_CAP_ROTVEC2 = np.array([-0.1062, 0.4941, 0.0])                    # right_cap.CAP_R_IN_HAND2, seed
TRI_REST = {"ring_mcp_flex": D(80), "little_mcp_flex": D(85), "ring_mcp_abd": D(5), "little_mcp_abd": D(10),
            "ring_curl": 2.1, "little_curl": 2.1}                     # ring / little curled into the palm (TRIPOD2)
TRI_AXIS_DIR = 12.0           # deg, azimuth of that tilt round the palm normal, from hand +x toward +y: (0.47, 0.10, 0.88)
                              # (fork D: a 36 deg lean toward +y shrank the unscrew window to 70 deg from TRIPOD2's 105)
TRI_BOTTLE = dict(neck_r=0.0137, neck_wall_r=0.0125, neck_exposed=0.004, shoulder_h=0.030, body_r=0.034)
TRI_CLEAR = {"palm": 0.012, "thumb1": 0.011, "joint": 0.009}   # m, link radius + margin off the bottle / cap
TRI_AXIS_TILT = 28.4          # deg, cap axis tilted toward the wrist (hand +x for the right hand) from the palm normal:
                              # TRIPOD2's (0.47, 0.10, 0.88); the forearm then lines up with the cap axis (a stroke is
                              # mostly pronation) and the presented bottle (60 deg) is reachable (fork D: at ~8 deg no
                              # azimuth had IK error < 6 mm)
TRI_SCREW_PIN = (-0.09443, -0.02736, -0.0818)  # m: right_cap.CAP_IN_HAND2 (TRIPOD2's cap mid-skirt in the RightHand frame):
                              # shape / palm_frame(14, variant="screw") pin the cap there (fork D: the arm reaches that
                              # pre-grasp at the re-presentation, 0.8 mm, but not the default type-14's, 12-20 mm off)
TRI_PIN_SIGMA = 0.001         # m, residual scale of the pin
TRI_H_SOLVE = 0.010           # m, pad height the shape is solved at (other h slide the cap along its axis)
TRI_H = 0.011                 # m, default pad height above the cap's base (cap 16 mm): upper skirt, tips off the neck;
                              # a free cap on a table at 10 mm: the fingertips catch the table and knock it (2/6 fail)
TRI_OPEN = 0.008              # m, pads this far out from the wall at close 0
TRI_PRELOAD_PER_RAD = 0.010   # m of pad preload (solve radius R - squeeze x this) per rad of `squeeze`: a joint-space
                              # squeeze curls index / middle under the cap's edge and turns the thumb pad off it
TRI_TIP_R = 0.008             # m, fingertip pulp radius: the contact lies on the radial line through the pulp centre
                              # (pad point - TRI_TIP_R x pad normal); 0 = plan the pad points themselves
TRI_FACE_MIN = 0.5            # min pad normal . (-radial) with the pulp model
TRI_FACE_SIGMA = 0.25        # pad-normal residual scale (smaller: pads face the axis more squarely)
# finger joints (index / middle: mcp_abd, mcp_flex, pip_flex) kept END_MARGIN (6 deg) inside the hard ranges
# (hand.RANGES: abd index -15..20, middle -15..15, mcp -30..90, pip -10..105) in every tripod shape (contact, preload, roll):
# fork D found index_mcp_abd at its -15 limit at roll -1
TRI_FINGER_LO = (-15 + END_MARGIN, -30 + END_MARGIN, -10 + END_MARGIN, -15 + END_MARGIN, -30 + END_MARGIN, -10 + END_MARGIN)
TRI_FINGER_HI = (20 - END_MARGIN, 90 - END_MARGIN, 105 - END_MARGIN, 15 - END_MARGIN, 90 - END_MARGIN, 105 - END_MARGIN)
TRI_PRELOAD_SIGMA = np.array([1.0, 0.08, 1.0, 1.0, 1.0, 0.08, 1.0, 1.0, 0.08, 1.0, 1.0])   # per TRI_JOINTS (rad)
TRI_AXIAL_SIGMA = None        # pad-normal . cap-axis residual scale; None = off (index / middle pads point down the
                              # axis from above: 0.15 could not be met, cost 34, and the free cap then fell out 9/9)
TRI_GAP_MAX = 130.0           # deg, largest pad azimuth gap the solve allows (rubric: 180; margin for roll / slip)


# ---- frozen solves (agent X2, round 5: the MuJoCo 4.0.1 flip; hoigenbench/skills/solve_store.py) -------------------
# The least-squares shape solves below (_tri_core, tripod_preload, tripod_roll_open, pad_solve) are chaotic in the last
# bits of MuJoCo's forward kinematics (4.0.1 vs 3.14: ~1e-14 m on the same model; the SMPL-X tripod contact shape's cost
# 2.90 -> 18.99, the cap pinch 4/4 -> 0/4). Under HGB_SOLVE_STORE=use they return the solution recorded on the reference
# engine (keyed by this module's source + constants, the arguments and the hand's forward kinematics); in the default
# mode "off" each wrapper is a plain call (no change).
def _frozen(ns: str):
    def deco(f):
        from functools import wraps

        @wraps(f)
        def w(*a, **k):
            try:
                from hoigenbench.skills import solve_store as SS
            except Exception:                                    # noqa: BLE001  (a workspace copy without the store)
                return f(*a, **k)
            return SS.frozen("grasps." + ns, lambda: f(*a, **k), (a, sorted(k.items())), _store_fingerprints)
        return w
    return deco


def _store_fingerprints():
    import sys
    from hoigenbench.skills import solve_store as SS
    return SS.module_fingerprint(sys.modules[__name__]), _hand_fingerprint()


@lru_cache(maxsize=1)
def _hand_fingerprint() -> str:
    """The subject and the tripod kinematic hand's pad points / normals and link origins at the tripod seed posture,
    rounded to 0.1 um (cleared with the other caches by set_subject)."""
    from hoigenbench.skills import solve_store as SS
    P, N, L = _tri_fk(_tri_seed())
    return SS.digest(repr(subject()), SS.hand_fingerprint([P, N] + [L[k] for k in sorted(L)]))
# <solve-store: miss path>


# Robust tripod shape solver (agent SS, round 5; docs/DECISIONS.md "Robust grasp-shape solver"). least_squares from
# _tri_core's fixed seeds stalls on the residual's kinks and steps (status 3 after 20-30 evaluations, cost 2-550), and
# where it stalls depends on the last bits of the forward kinematics: 1e-12 m moves the SMPL-X contact shape 20-50 deg.
# On a store miss (solve_store.robust_live(): no recorded value, or HGB_SHAPE_SOLVER=robust) _tri_core instead runs a
# comparison-only search: adaptive Nelder-Mead in three rounds of shrinking simplices from each of its seeds, keeping
# the lowest cost (a later seed must beat an earlier one by 1e-6 relative). Its iterates depend on cost comparisons
# only, so FK noise moves the result within its minimum (<= 0.35 deg at 1e-12 - 1e-9 m) instead of to another one,
# and the cost is lower than the least-squares stall (SMPL-X contact shape 1.58 vs 1.78 recorded on 3.14). This block
# does not enter the store fingerprint (solve_store.module_fingerprint): it never runs where a recorded value exists.
def _rs_live() -> bool:
    try:
        from hoigenbench.skills import solve_store as SS
    except Exception:                                    # noqa: BLE001  (a copy without the store)
        return False
    return SS.robust_live()


def _rs_nm(f, x0, lo, hi, scale: float, maxfev: int):
    """Adaptive Nelder-Mead (Gao and Han 2012 coefficients) inside the box [lo, hi] (points clipped), simplex edges
    scale x (hi - lo); stable sorts, so equal costs keep their order. Returns (x, f(x), evaluations)."""
    n = len(x0)
    ka, kg, kc, ks = 1.0, 1.0 + 2.0 / n, 0.75 - 1.0 / (2.0 * n), 1.0 - 1.0 / n
    X = [np.clip(np.asarray(x0, float), lo, hi)]
    for i in range(n):
        d = scale * (hi[i] - lo[i])
        y = X[0].copy()
        y[i] = y[i] + d if y[i] + d <= hi[i] else y[i] - d
        X.append(y)
    X = np.array(X)
    F = np.array([f(x) for x in X])
    nf = n + 1
    while nf < maxfev:
        o = np.argsort(F, kind="stable")
        X, F = X[o], F[o]
        if F[-1] - F[0] <= 1e-12 * max(1.0, abs(F[0])) and np.max(np.abs(X[1:] - X[0])) <= 1e-10:
            break
        xc = X[:-1].mean(axis=0)
        xr = np.clip(xc + ka * (xc - X[-1]), lo, hi)
        fr = f(xr)
        nf += 1
        if fr < F[0]:
            xe = np.clip(xc + kg * (xr - xc), lo, hi)
            fe = f(xe)
            nf += 1
            X[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            X[-1], F[-1] = xr, fr
        else:
            if fr < F[-1]:
                xk = np.clip(xc + kc * (xr - xc), lo, hi)
                fk = f(xk)
                ok = fk <= fr
            else:
                xk = np.clip(xc + kc * (X[-1] - xc), lo, hi)
                fk = f(xk)
                ok = fk < F[-1]
            nf += 1
            if ok:
                X[-1], F[-1] = xk, fk
            else:
                X[1:] = X[0] + ks * (X[1:] - X[0])
                F[1:] = [f(x) for x in X[1:]]
                nf += n
    i = int(np.argmin(F))
    return X[i], float(F[i]), nf


_rs_rounds = (1 / 16, 1 / 64, 1 / 256)   # simplex edge / box size per round: the multi-start at the nominal radius
_rs_local = (1 / 256, 1 / 1024)          # the radius continuation's local searches
_rs_dr = 0.001                           # m, continuation step
_rs_prox = 0.1                           # rad, continuation: the joints' pull toward the nominal radius's shape
_rs_mcp_min = -10.0                      # deg, index / middle MCP flexion floor of the robust search (soft, 0.05 rad)


def _rs_min(res, seeds, lo, hi, maxfev: int = 12000, rounds=(1 / 16, 1 / 64, 1 / 256)):
    """The robust minimum of 0.5 |res(z)|^2 over the box from `seeds` (in order): an object with .x, .cost (as
    least_squares reports it) and .nfev."""
    from types import SimpleNamespace

    def f(z):
        r = res(z)
        return 0.5 * float(np.dot(r, r))
    best, tot = None, 0
    for z0 in seeds:
        z, fz = np.asarray(z0, float), None
        for sc in rounds:
            z, fz, nf = _rs_nm(f, z, lo, hi, sc, maxfev)
            tot += nf
        if best is None or fz < best.cost * (1.0 - 1e-6):
            best = SimpleNamespace(x=z, cost=fz)
    best.nfev = tot
    return best
# </solve-store: miss path>


@lru_cache(maxsize=1)
def _tri_kin():
    from hoigenbench.sim.hand import HandSim, build_hand
    hp = build_hand("Right", subject=subject(), pads=True)
    sim = HandSim([hp], pads=True, gravity=False, wrist_pos={"Right": (0.0, 0.0, 0.0)})
    an = {a.body: a for a in hp.pad_anchors}
    pads = [an["RightHandThumb3"], an["RightHandIndex4"], an["RightHandMiddle4"]]
    links = {k: sim.model.body(k).id for k in ("RightHandIndex3", "RightHandIndex4", "RightHandMiddle3",
                                                 "RightHandMiddle4", "RightHandThumb2", "RightHandThumb3",
                                                 "RightHandThumb1", "RightHandIndex2", "RightHandMiddle2",
                                                 "RightHandRing2", "RightHandPinky2", "RightHandRing3", "RightHandPinky3")}
    palm_pads = [a for a in hp.pad_anchors if a.body == "RightHand"]
    sim._tri_palm_pads = palm_pads
    return sim, pads, links


def _tri_fk(x):
    """x: TRI_JOINTS values (rad; pip with dip = 2/3 pip) -> (pad points (3, 3), pad normals (3, 3), {link: origin})
    in the right-hand frame."""
    import mujoco
    sim, pads, links = _tri_kin()
    m, d = sim.model, sim.data
    for k, v in zip(TRI_JOINTS, x):
        d.qpos[sim.qadr["R_" + k]] = v
        if k.endswith("pip_flex"):
            d.qpos[sim.qadr["R_" + k.replace("pip", "dip")]] = v * 2.0 / 3.0
    for f in ("ring", "little"):                       # curled out of the way (TRI_REST)
        d.qpos[sim.qadr[f"R_{f}_mcp_flex"]] = TRI_REST[f"{f}_mcp_flex"]
        d.qpos[sim.qadr[f"R_{f}_mcp_abd"]] = TRI_REST[f"{f}_mcp_abd"]
        pip = TRI_REST[f"{f}_curl"] / CURL_FREE
        d.qpos[sim.qadr[f"R_{f}_pip_flex"]] = pip
        d.qpos[sim.qadr[f"R_{f}_dip_flex"]] = pip * 2.0 / 3.0
    mujoco.mj_kinematics(m, d)
    hid = m.body("RightHand").id
    Rh, ph = d.xmat[hid].reshape(3, 3), d.xpos[hid]
    P, N = [], []
    for a in pads:
        pw, nw = sim.pad_world(a)
        P.append(Rh.T @ (pw - ph))
        N.append(Rh.T @ nw)
    L = {k: Rh.T @ (d.xpos[b] - ph) for k, b in links.items()}
    for i, a in enumerate(sim._tri_palm_pads):         # palm points: thenar / hypothenar pads, and between them
        L[f"palm{i}"] = Rh.T @ (sim.pad_world(a)[0] - ph)
    if "palm0" in L and "palm1" in L:
        L["palm_mid"] = 0.5 * (L["palm0"] + L["palm1"])
    L["thumb1_mid"] = 0.5 * (L["RightHandThumb1"] + L["RightHandThumb2"])
    return np.array(P), np.array(N), L


def _tri_seed():
    return np.array([TRIPOD2[k] if not k.endswith("pip_flex") else TRIPOD2[k.replace("pip_flex", "curl")] / CURL_FREE
                     for k in TRI_JOINTS])


@lru_cache(maxsize=32)
def tripod_solve(radius: float = TRIPOD_R, h: float = TRI_H, cap_h: float = 0.016,
                 axis_tilt_deg: float | None = None, axis_tilt_dir_deg: float | None = None, cap_pin=None) -> dict:
    """IK for the tripod (right-hand frame): {"q": {joint: rad} (TRI_JOINTS, pip/dip implied), "c": cap base point,
    "u": cap axis (toward the palm), "e1": radial direction of the thumb pad, "az": pad azimuths (deg, thumb = 0),
    "gap": largest azimuth gap (deg), "rho": pad radii (m), "z": pad heights (m), "cost", "facing": pad normal . -radial}.
    The hand shape is solved once per radius with the pads at TRI_H (radii other than TRIPOD_R warm-start from the
    TRIPOD_R solution, so the open / contact / preload shapes are one continuous family); another h only slides the
    cap along its axis in the hand frame (same shape; links may then come closer to the cap's top for h > TRI_H).
    cap_pin: (x, y, z) m, the cap's mid-skirt point (base + 8 mm) in the hand frame at the default height TRI_H is
    pinned near this point (e.g. TRI_SCREW_PIN = TRIPOD2's CAP_IN_HAND2: the arm's reach at the re-presentation)."""
    tilt = TRI_AXIS_TILT if axis_tilt_deg is None else float(axis_tilt_deg)
    tdir = TRI_AXIS_DIR if axis_tilt_dir_deg is None else float(axis_tilt_dir_deg)
    if cap_pin is not None:
        base = _tri_core(round(float(radius), 5), float(cap_h), round(tilt, 3), round(tdir, 3),
                         tuple(round(float(v), 5) for v in cap_pin))
    else:
        base = _tri_core(round(float(radius), 5), float(cap_h), round(tilt, 3), round(tdir, 3))
    dz = float(h) - TRI_H_SOLVE
    out = dict(base)
    out["c"] = np.asarray(base["c"]) - dz * np.asarray(base["u"])
    out["z"] = np.asarray(base["z"]) + dz
    return out


@lru_cache(maxsize=32)
@_frozen("tri_core")
def _tri_core(radius: float, cap_h: float, tilt: float = TRI_AXIS_TILT, tdir: float = TRI_AXIS_DIR, pin=None) -> dict:
    h = TRI_H_SOLVE
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    x0 = _tri_seed()
    u0 = Rot.from_rotvec(TRI_CAP_ROTVEC2).apply([0.0, 0.0, 1.0])
    u_t = np.array([math.sin(D(tilt)) * math.cos(D(tdir)), math.sin(D(tilt)) * math.sin(D(tdir)), math.cos(D(tilt))])
    u0 = u_t.copy()                                    # the cap axis in the hand frame is prescribed (tilt, direction)
    c0 = np.asarray(_hand_pin(TRI_CAP_IN_HAND2)) - u0 * 0.008      # (c000's position, carried over to this hand)
    pin0, pin = pin, _hand_pin(pin)                    # (pin0: as given, for the recursive warm start below)
    # thumb inside the natural envelope (bounds); fingers in their hard ranges
    lo = np.array([D(THUMB_ENVELOPE[k][0]) for k in TRI_JOINTS[:5]] + [D(v) for v in TRI_FINGER_LO])
    hi = np.array([D(THUMB_ENVELOPE[k][1]) for k in TRI_JOINTS[:5]] + [D(v) for v in TRI_FINGER_HI])
    x_reg = x0.copy()
    x_reg[:5] = [D(THUMB_MID[k]) for k in TRI_JOINTS[:5]]

    def unpack(z):
        x = z[:11]
        c = c0 + z[11:14]
        u = Rot.from_rotvec([z[14], z[15], 0.0]).apply(u0)
        return x, c, u

    def geom(z):
        x, c, u = unpack(z)
        P, N, L = _tri_fk(x)
        if TRI_TIP_R > 0:                              # fingertip pulp as a sphere behind the pad: contact on its radial line
            P = P - TRI_TIP_R * N
        v = P - c
        zz = v @ u
        rv = v - np.outer(zz, u)
        rho = np.linalg.norm(rv, axis=1)
        rh = rv / rho[:, None]
        e1 = rh[0]
        e2 = np.cross(u, e1)
        az = np.arctan2(rv @ e2, rv @ e1)
        return x, c, u, P, N, L, zz, rho, rh, az

    def res(z):
        x, c, u, P, N, L, zz, rho, rh, az = geom(z)
        a_s = np.sort(az % (2 * np.pi))                                       # order-free circular gaps
        g1, g2 = a_s[1] - a_s[0], a_s[2] - a_s[1]
        g3 = 2 * np.pi - g1 - g2
        r = list((rho - radius - TRI_TIP_R) / 0.0005) + list((zz - h) / 0.001)
        if TRI_TIP_R > 0:                              # pads (not nails / sides) toward the axis: facing >= TRI_FACE_MIN
            r += [max(0.0, TRI_FACE_MIN - float(N[k] @ -rh[k])) / 0.05 for k in range(3)]
            # pad normals square to the axis: an axial component in the squeeze pushes a free cap out of the pinch
            if TRI_AXIAL_SIGMA:
                r += [float(N[k] @ u) / TRI_AXIAL_SIGMA for k in range(3)]
        else:
            r += list(((N + rh)).ravel() / TRI_FACE_SIGMA)                    # pads face the axis
        # spread: no gap over TRI_GAP_MAX (hinge), a weak pull toward 120 deg each
        r += [max(0.0, g - D(TRI_GAP_MAX)) / 0.02 for g in (g1, g2, g3)]
        r += [(g - 2 * np.pi / 3) / 0.5 for g in (g1, g2, g3)]
        # non-distal links (joints, thumb metacarpal, palm) clear of the cap (outside R + margin or above its top + 6
        # mm) and of the bottle below it: neck (4 mm), shoulder cone (30 mm), body (presented bottle geometry)
        for k, pk in L.items():
            mk = TRI_CLEAR["palm"] if k.startswith("palm") else TRI_CLEAR["thumb1"] if "Thumb1" in k or k == "thumb1_mid" \
                else TRI_CLEAR["joint"]
            vk = pk - c
            zk = vk @ u
            rk = np.linalg.norm(vk - zk * u)
            inside = max(0.0, radius + mk - rk) * max(0.0, min(1.0, (cap_h + 0.006 - zk) / 0.004)) * (zk >= -0.002)
            r.append(inside / 0.001)
            # always one entry per link (least_squares needs a fixed residual length)
            r.append(max(0.0, _bottle_r(zk) + mk - rk) / 0.001 if zk < 0.0 else 0.0)
        r += list((u - u_t) / 0.005)                                         # prescribed cap axis direction
        if pin is not None:                            # cap mid-skirt at the default height pinned in the hand frame
            r += list((c + (0.008 - (TRI_H - TRI_H_SOLVE)) * u - np.asarray(pin)) / TRI_PIN_SIGMA)
        r += list((x[5:] - x_reg[5:]) / 0.6)                                 # fingers: near TRIPOD2
        r += thumb_mid_residuals(dict(zip(TRI_JOINTS[:5], x[:5])))           # thumb: mid-range pull
        return np.array(r)

    zlo = np.r_[lo, [-0.05] * 3, [-0.8] * 2]
    zhi = np.r_[hi, [0.05] * 3, [0.8] * 2]
    best = None
    if abs(radius - TRIPOD_R) > 1e-9:
        # warm start from the nominal cap's solution: one continuous family of shapes over the radius
        nom = _tri_core(round(TRIPOD_R, 5), cap_h, tilt, tdir) if pin is None else \
            _tri_core(round(TRIPOD_R, 5), cap_h, tilt, tdir, pin0)
        zs = np.r_[[nom["q"][k] for k in TRI_JOINTS], nom["zvar"]]
        seeds = [np.clip(zs, zlo + 1e-6, zhi - 1e-6)]
    else:
        # seeds: TRIPOD2's fingers with the thumb at THUMB_MID (inside the envelope), and spread / flexed variants
        seeds = [np.clip(np.r_[x_reg + np.array(dx), np.zeros(5)], zlo + 1e-6, zhi - 1e-6)
                 for dx in ([0] * 11, [0, 0, 0, 0, 0, 0.1, 0, 0, -0.1, 0, 0], [0.15, 0, 0.1, 0.1, 0.1, 0, 0, 0, 0, 0, 0],
                            [-0.15, 0.1, -0.1, -0.1, 0, 0, 0.1, 0, 0, 0.1, 0])]
    # <solve-store: miss path>
    if _rs_live():
        # the index / middle MCP no more than _rs_mcp_min deg hyperextended (a tripod's MCPs flex): without it the
        # cheapest tilt-45 shape is a hook (MCP at the -24 deg bound, PIP 75 deg)
        i_mcp = [TRI_JOINTS.index(k) for k in ("index_mcp_flex", "middle_mcp_flex")]

        def res_nat(z):
            return np.r_[res(z), [max(0.0, D(_rs_mcp_min) - z[i]) / 0.05 for i in i_mcp]]
    if _rs_live() and len(seeds) > 1:                  # no recorded value: the robust search (block above)
        best, seeds = _rs_min(res_nat, seeds, zlo, zhi, rounds=_rs_rounds), []
        best.cost = 0.5 * float(np.dot(res(best.x), res(best.x)))      # reported: the solve's own residual
    elif _rs_live():
        # the warm start from the nominal radius: continuation in <= 1 mm radius steps, a local search at each, the
        # joints held near the nominal shape (sigma _rs_prox rad): the open / contact / preload shapes stay one family,
        # as the warm start intends (without it the search slid to a distant open shape, middle MCP 12 vs 55 deg in
        # contact, and the cap pinch failed 8/9: the middle pad arrived after thumb and index)
        r_end, zk, x_nom = radius, seeds[0], np.asarray(seeds[0][:11], float)

        def res_near(z):
            return np.r_[res_nat(z), (z[:11] - x_nom) / _rs_prox]
        nk = max(1, int(math.ceil(abs(r_end - TRIPOD_R) / _rs_dr - 1e-9)))
        for k in range(1, nk + 1):
            radius = TRIPOD_R + (r_end - TRIPOD_R) * k / nk                # (res reads radius from this scope)
            best = _rs_min(res_near, [zk], zlo, zhi, rounds=_rs_local)
            zk = best.x
        radius, seeds = r_end, []
        best.cost = 0.5 * float(np.dot(res(zk), res(zk)))                # reported: the solve's own residual
    # </solve-store: miss path>
    for zs in seeds:
        sol = least_squares(res, zs, bounds=(zlo, zhi), max_nfev=500)
        if best is None or sol.cost < best.cost:
            best = sol
    x, c, u, P, N, L, zz, rho, rh, az = geom(best.x)
    a = np.sort(np.degrees(az) % 360)
    gap = float(max(np.diff(np.r_[a, a[0] + 360])))
    if TRI_TIP_R > 0:                                  # report the contact points (pulp centre + R_tip toward the axis)
        P = P - TRI_TIP_R * rh
        rho = rho - TRI_TIP_R
    return {"q": dict(zip(TRI_JOINTS, map(float, x))), "c": c, "u": u, "e1": rh[0], "az": np.degrees(az),
            "gap": gap, "rho": rho, "z": zz, "cost": float(best.cost), "P": P, "N": N,
            "facing": np.einsum("ij,ij->i", N, -rh), "zvar": best.x[11:].copy(),
            "axial": np.round(N @ u, 2),
            "axis_tilt_deg": math.degrees(math.acos(min(1.0, u[2]))),
            "axis_tilt_dir_deg": math.degrees(math.atan2(u[1], u[0])),
            "clear_mm": _tri_clearance(L, c, u, radius, cap_h)}


def _tri_clearance(L, c, u, radius, cap_h) -> dict:
    """{link: mm of clearance to the cap / bottle surface (link point; negative = inside)} for the clearance links."""
    out = {}
    for k, pk in L.items():
        vk = pk - c
        zk = float(vk @ u)
        rk = float(np.linalg.norm(vk - zk * u))
        if zk < 0.0:
            out[k] = round(1e3 * (rk - _bottle_r(zk)), 1)
        elif zk <= cap_h:
            out[k] = round(1e3 * (rk - radius), 1)
        else:
            out[k] = round(1e3 * float(np.hypot(max(0.0, rk - radius), zk - cap_h)), 1)
    return out


@lru_cache(maxsize=256)
@_frozen("tripod_preload")
def tripod_preload(radius: float = TRIPOD_R, h: float = TRI_H, d_thumb: float = 0.010, d_fingers: float = 0.008,
                   axis_tilt_deg: float | None = None, axis_tilt_dir_deg: float | None = None,
                   roll_deg: float = 0.0, envelope: str = "functional", cap_pin=None) -> dict:
    """The preload ("squeeze") shape of the tripod: the contact solve's cap pose is held FIXED in the hand frame and
    the joints alone move each pad's aim d (m) inside the wall (thumb d_thumb, index / middle d_fingers), azimuths and
    heights kept, the thumb inside the envelope. The PD then presses each pad ~kp x the joint offset; with the cap pose
    free (preload_mode="free") the solve moved the cap toward the thumb and left the thumb nearly unloaded (fork D:
    thumb 2-3 N). roll_deg: all three pads also move round the cap axis by this angle (in-hand roll: the cap, held by
    the pads, turns with them relative to the hand). envelope: the thumb bounds (THUMB_ENVELOPES name; the roll uses
    "pad": IP to -15, opposition to 54). Returns {"q", "rho" (aimed pad radii), "dq_deg" (joint offsets from contact),
    "roll_deg" (achieved mean pad azimuth shift), "az_shift" (per pad), "cost"}."""
    from scipy.optimize import least_squares
    base = tripod_solve(round(float(radius), 5), TRI_H_SOLVE, axis_tilt_deg=axis_tilt_deg,
                        axis_tilt_dir_deg=axis_tilt_dir_deg, cap_pin=cap_pin)
    c, u = np.asarray(base["c"]), np.asarray(base["u"])
    x0 = np.array([base["q"][k] for k in TRI_JOINTS])
    e1 = np.asarray(base["e1"])
    e1 = e1 - e1.dot(u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    az0 = np.radians(base["az"])
    target = np.array([radius + TRI_TIP_R - d_thumb, radius + TRI_TIP_R - d_fingers, radius + TRI_TIP_R - d_fingers])
    env = THUMB_ENVELOPES[envelope]
    lo = np.array([D(env[k][0] + INNER) for k in TRI_JOINTS[:5]] + [D(v) for v in TRI_FINGER_LO])
    hi = np.array([D(env[k][1] - INNER) for k in TRI_JOINTS[:5]] + [D(v) for v in TRI_FINGER_HI])
    az_t = az0 + D(roll_deg)
    if roll_deg:                                       # warm start: the previous roll step (continuation)
        prev = 0.0 if abs(roll_deg) <= 5.0 else roll_deg - 5.0 * np.sign(roll_deg)
        x0w = np.array([tripod_preload(radius, h, d_thumb, d_fingers, axis_tilt_deg, axis_tilt_dir_deg,
                                       round(float(prev), 3), envelope, cap_pin)["q"][k] for k in TRI_JOINTS])
    else:
        x0w = x0

    def res(x):
        P, N, L = _tri_fk(x)
        P = P - TRI_TIP_R * N
        v = P - c
        zz = v @ u
        rv = v - np.outer(zz, u)
        rho = np.linalg.norm(rv, axis=1)
        az = np.arctan2(rv @ e2, rv @ e1)
        r = list((rho - target) / 0.0005) + list((zz - TRI_H_SOLVE) / 0.002)
        r += list(np.angle(np.exp(1j * (az - az_t))) / 0.05)                 # azimuths kept / rolled (balance)
        r += list((x - x0) / TRI_PRELOAD_SIGMA)                              # flexors carry the preload, not the
        return np.array(r)                                                   # (weak) abductors

    sol = least_squares(res, np.clip(x0w, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=300)
    P, N, L = _tri_fk(sol.x)
    P = P - TRI_TIP_R * N
    v = P - c
    zz = v @ u
    rv = v - np.outer(zz, u)
    rho = np.linalg.norm(rv, axis=1) - TRI_TIP_R
    az = np.arctan2(rv @ e2, rv @ e1)
    shift = np.degrees(np.angle(np.exp(1j * (az - az0))))
    return {"q": dict(zip(TRI_JOINTS, map(float, sol.x))), "rho": rho, "cost": float(sol.cost),
            "dq_deg": {k: round(math.degrees(a - b), 1) for k, a, b in zip(TRI_JOINTS, sol.x, x0)},
            "az_shift": np.round(shift, 1), "roll_deg": float(np.mean(shift))}


@lru_cache(maxsize=128)
@_frozen("tripod_roll_open")
def tripod_roll_open(radius: float = TRIPOD_R, h: float = TRI_H, roll_deg: float = 0.0, open_m: float = TRI_OPEN,
                     d_thumb: float = 0.016, d_fingers: float = 0.011, axis_tilt_deg: float | None = None,
                     axis_tilt_dir_deg: float | None = None, cap_pin=None) -> dict:
    """The rolled OPEN shape: starting from the rolled preload shape (tripod_preload(..., roll_deg, "pad")), the pads
    back off radially to open_m outside the wall while none moves back against the stroke (roll sign; continuation
    in 2 mm steps; a pad may rise along the axis, toward / over the cap's top, where it cannot back off), cap pose
    fixed, "pad" thumb envelope, 6 deg joint margins. A release from that roll then opens radially (the pads do not
    sweep the cap back). Returns {"q", "rho", "z", "az_change" (deg per pad vs the rolled grip)}."""
    from scipy.optimize import least_squares
    pin_a = () if cap_pin is None else (cap_pin,)
    sc = tripod_preload(round(float(radius), 5), h, round(float(d_thumb), 4), round(float(d_fingers), 4), axis_tilt_deg,
                        axis_tilt_dir_deg, round(float(roll_deg), 3), "pad", *pin_a)
    base = tripod_solve(round(float(radius), 5), TRI_H_SOLVE, axis_tilt_deg=axis_tilt_deg,
                        axis_tilt_dir_deg=axis_tilt_dir_deg, **({} if cap_pin is None else {"cap_pin": cap_pin}))
    c, u = np.asarray(base["c"]), np.asarray(base["u"])
    e1 = np.asarray(base["e1"])
    e1 = e1 - e1.dot(u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    env = THUMB_ENVELOPES["pad"]
    lo = np.array([D(env[k][0] + INNER) for k in TRI_JOINTS[:5]] + [D(v) for v in TRI_FINGER_LO])
    hi = np.array([D(env[k][1] - INNER) for k in TRI_JOINTS[:5]] + [D(v) for v in TRI_FINGER_HI])

    def pads(x):
        P, N, L = _tri_fk(x)
        P = P - TRI_TIP_R * N
        v = P - c
        zz = v @ u
        rv = v - np.outer(zz, u)
        return np.arctan2(rv @ e2, rv @ e1), np.linalg.norm(rv, axis=1), zz

    x = np.array([sc["q"][k] for k in TRI_JOINTS])
    az_g, _, _ = pads(x)
    fwd = float(np.sign(roll_deg))
    for step in np.arange(0.002, open_m + 1e-9, 0.002):
        target = radius + TRI_TIP_R + step
        x_prev = x.copy()

        def res(xx):
            az, rho, zz = pads(xx)
            da = np.angle(np.exp(1j * (az - az_g)))
            # no pad moves BACK against the stroke (sign of the roll); moving on with it only turns the cap further
            r = list(np.minimum(0.0, fwd * da) / 0.01) if fwd else list(da / 0.01)
            r += list(da / 0.3)
            r += list((rho - target) / 0.002)
            r += [max(0.0, TRI_H_SOLVE - 0.001 - z_) / 0.002 for z_ in zz]   # may rise toward / over the cap top
            r += list((xx - x_prev) / 1.0)
            return np.array(r)
        x = least_squares(res, np.clip(x, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=200).x
    az, rho, zz = pads(x)
    return {"q": dict(zip(TRI_JOINTS, map(float, x))), "rho": rho - TRI_TIP_R, "z": zz + (h - TRI_H_SOLVE),
            "az_change": np.round(np.degrees(np.angle(np.exp(1j * (az - az_g)))), 1)}


TRI_ROLL_MAX = 25.0           # deg: shape(14, roll=+-1) aims the pads this far round the axis (achieved mean -21 / +23);
                              # a -1 -> +1 sweep during a 60 deg wrist turn turned the threaded cap +18..21 deg more than
                              # the turn alone (test_grasps; the pads roll the cap ~40 % of their sweep)


def tripod_roll(radius: float = TRIPOD_R, h: float = TRI_H, deg: float = 2 * TRI_ROLL_MAX, preload=(0.016, 0.011),
                axis_tilt_deg: float | None = None, axis_tilt_dir_deg: float | None = None,
                cap_pin=None) -> tuple[dict, dict]:
    """(start, end) actuator targets (no side prefix) for an in-hand roll stroke of the tripod: the pads (preloaded)
    at -deg/2 .. +deg/2 round the cap axis, positive = counter-clockwise seen from above the cap (unscrew), with the
    cap pose fixed in the hand. Interpolate the targets during the wrist turn (or use shape(14, roll=s))."""
    out = []
    for r in (-deg / 2.0, deg / 2.0):            # (the solve continues from 0 in 5 deg steps)
        sol = tripod_preload(round(float(radius), 5), h, round(float(preload[0]), 4), round(float(preload[1]), 4),
                             axis_tilt_deg, axis_tilt_dir_deg, round(float(r), 3), "pad",
                             *(() if cap_pin is None else (cap_pin,)))
        out.append(_tri_targets({"q": sol["q"]}))
    return out[0], out[1]


def _bottle_r(z: float) -> float:
    """Outer radius of the bottle at z (m) below the seated cap's base (z < 0): neck, shoulder cone, body."""
    b = TRI_BOTTLE
    if z >= -b["neck_exposed"]:
        return b["neck_r"]
    zz = -z - b["neck_exposed"]
    if zz <= b["shoulder_h"]:
        return b["neck_wall_r"] + (b["body_r"] - b["neck_wall_r"]) * zz / b["shoulder_h"]
    return b["body_r"]


def _tri_targets(sol) -> dict:
    """Actuator targets (no side prefix) for a tripod_solve solution: curls from the pip (free dip ratio)."""
    q = {k: v for k, v in sol["q"].items() if not k.endswith("pip_flex")}
    for f in ("index", "middle"):
        q[f"{f}_curl"] = sol["q"][f"{f}_pip_flex"] * CURL_FREE
    q.update(TRI_REST)
    return q


def _tripod_ik_shape(radius: float, h: float, axis_tilt_deg: float | None = None,
                     axis_tilt_dir_deg: float | None = None, cap_pin=None) -> tuple[dict, dict]:
    kw = dict(axis_tilt_deg=axis_tilt_deg, axis_tilt_dir_deg=axis_tilt_dir_deg)
    if cap_pin is not None:
        kw["cap_pin"] = cap_pin
    return (_tri_targets(tripod_solve(round(radius + TRI_OPEN, 5), h, **kw)), _tri_targets(tripod_solve(radius, h, **kw)))


# ---- general pad-opposition grasps by IK (9 palmar pinch, 24 tip pinch, 33 inferior pincer, 27 quadpod, 12 precision
# disk): the tripod's machinery for any set of digits. The pads (tip pinch: the fingertip ends) of the participating
# digits are put on the side wall of a cylinder of radius R at height h, spread round it (two digits: opposed; more:
# no azimuth gap over PAD_GAP_MAX), pulp model, pads toward the axis, cap axis prescribed in the hand frame (tilt /
# direction as the tripod), joints >= 6 deg inside their ranges (thumb: "pad" envelope), non-participating fingers curled.
PAD_DIGITS = {9: ("thumb", "index"), 24: ("thumb", "index"), 33: ("thumb", "index"),
              27: ("thumb", "index", "middle", "ring"), 12: ("thumb", "index", "middle", "ring", "little")}
PAD_GAP_MAX = {2: 200.0, 4: 115.0, 5: 100.0}      # deg (two digits: the pads opposed, gap ~180)
PAD_FINGER_SEED = {"index": (-5.0, 55.0, 25.0), "middle": (0.0, 58.0, 25.0), "ring": (5.0, 60.0, 25.0),
                   "little": (10.0, 62.0, 25.0)}  # (abd, mcp, pip) deg
PAD_CURLED = {"mcp": 80.0, "curl": 2.1}            # non-participating long fingers
PAD_SEED_OVERRIDE = {33: {"index": (-5.0, 72.0, 65.0)}}   # inferior pincer: the index curled down over the object
PAD_ABD_RANGE = {"index": (-15, 20), "middle": (-15, 15), "ring": (-15, 15), "little": (-10, 25)}


@lru_cache(maxsize=1)
def _pad_kin():
    from hoigenbench.sim.hand import HandSim, build_hand
    hp = build_hand("Right", subject=subject(), pads=True)
    sim = HandSim([hp], pads=True, gravity=False, wrist_pos={"Right": (0.0, 0.0, 0.0)})
    an = {a.body: a for a in hp.pad_anchors}
    names = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4", "ring": "Ring4", "little": "Pinky4"}
    pads = {d: an[f"RightHand{n}"] for d, n in names.items()}
    ends = {d: sim.model.site(hp.sites[SOMA[d]]).id for d in names}
    links = {}
    for d, nm in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
        for k in ((1, 2) if d == "thumb" else (2, 3, 4)):
            links[f"{d}{k}"] = sim.model.body(f"RightHand{nm}{k}").id
    palm_pads = [a for a in hp.pad_anchors if a.body == "RightHand"]
    return sim, pads, ends, links, palm_pads


def _pad_joints(digits) -> list[str]:
    js = list(THUMB5)
    for f in digits[1:]:
        js += [f"{f}_mcp_abd", f"{f}_mcp_flex", f"{f}_pip_flex"]
    return js


def _pad_fk(x, digits, tip=False):
    import mujoco
    sim, pads, ends, links, palm_pads = _pad_kin()
    m, d = sim.model, sim.data
    js = _pad_joints(digits)
    for f in LONG:                                     # curl the others first
        if f not in digits:
            d.qpos[sim.qadr[f"R_{f}_mcp_flex"]] = D(PAD_CURLED["mcp"])
            pip = PAD_CURLED["curl"] / CURL_FREE
            d.qpos[sim.qadr[f"R_{f}_pip_flex"]] = pip
            d.qpos[sim.qadr[f"R_{f}_dip_flex"]] = pip * 2.0 / 3.0
            d.qpos[sim.qadr[f"R_{f}_mcp_abd"]] = 0.0
    for k, v in zip(js, x):
        d.qpos[sim.qadr["R_" + k]] = v
        if k.endswith("pip_flex"):
            d.qpos[sim.qadr["R_" + k.replace("pip", "dip")]] = v * (1.0 if tip else 2.0 / 3.0)
    mujoco.mj_kinematics(m, d)
    hid = m.body("RightHand").id
    Rh, ph = d.xmat[hid].reshape(3, 3), d.xpos[hid]
    P, N = [], []
    for dg in digits:
        pw, nw = sim.pad_world(pads[dg])
        if tip:                                        # tip pinch: the contact near the fingertip end (pad -> end)
            pw = 0.5 * (pw + d.site_xpos[ends[dg]]) + 0.002 * nw
        P.append(Rh.T @ (pw - ph))
        N.append(Rh.T @ nw)
    L = {k: Rh.T @ (d.xpos[b] - ph) for k, b in links.items() if not (k[-1] == "4" or (k == "thumb2" and False))}
    for i, a in enumerate(palm_pads):
        L[f"palm{i}"] = Rh.T @ (sim.pad_world(a)[0] - ph)
    return np.array(P), np.array(N), L


@lru_cache(maxsize=64)
@_frozen("pad_solve")
def pad_solve(gtype, radius: float, h: float = TRI_H, cap_h: float | None = None, axis_tilt_deg: float | None = None,
              axis_tilt_dir_deg: float | None = None) -> dict:
    """IK for a pad-opposition grasp (PAD_DIGITS) on a cylinder of `radius` (right-hand frame): {"q" (joints, pip with
    dip implied), "c", "u", "e1", "P", "az" (deg, thumb = 0), "gap", "rho", "z", "cost", "facing", "digits"}.
    cap_h: the object's top above its base (default h + 6 mm: the pads just under the top, as a pick from above);
    non-distal links are kept clear of the object below it."""
    from scipy.optimize import least_squares
    g = _gtype(gtype)
    cap_h = (h + 0.006) if cap_h is None else cap_h
    digits = PAD_DIGITS[g.num]
    tip = g.num == 24
    js = _pad_joints(digits)
    tilt = TRI_AXIS_TILT if axis_tilt_deg is None else float(axis_tilt_deg)
    tdir = TRI_AXIS_DIR if axis_tilt_dir_deg is None else float(axis_tilt_dir_deg)
    u_t = np.array([math.sin(D(tilt)) * math.cos(D(tdir)), math.sin(D(tilt)) * math.sin(D(tdir)), math.cos(D(tilt))])
    env = THUMB_ENVELOPES["pad"]
    lo, hi, x_reg = [], [], []
    for k in js:
        if k.startswith("thumb"):
            lo.append(D(env[k][0] + INNER)); hi.append(D(env[k][1] - INNER)); x_reg.append(D(THUMB_MID[k]))
        else:
            f, kind = k.split("_", 1)
            rng = {"mcp_abd": PAD_ABD_RANGE[f], "mcp_flex": (-30, 95 if f == "little" else 90), "pip_flex": (-10, 105)}[kind]
            lo.append(D(rng[0] + END_MARGIN)); hi.append(D(rng[1] - END_MARGIN))
            sd = PAD_SEED_OVERRIDE.get(g.num, {}).get(f, PAD_FINGER_SEED[f])
            x_reg.append(D({"mcp_abd": sd[0], "mcp_flex": sd[1], "pip_flex": sd[2]}[kind]))
    lo, hi, x_reg = np.array(lo), np.array(hi), np.array(x_reg)
    n = len(digits)
    gmax = D(PAD_GAP_MAX[n]) if n in PAD_GAP_MAX else D(TRI_GAP_MAX)
    tipr = 0.004 if tip else TRI_TIP_R
    c0 = np.asarray(_hand_pin(TRI_CAP_IN_HAND2)) - u_t * 0.008

    def unpack(z):
        x = z[:len(js)]
        c = c0 + z[len(js):len(js) + 3]
        from scipy.spatial.transform import Rotation as Rot
        u = Rot.from_rotvec([z[-2], z[-1], 0.0]).apply(u_t)
        return x, c, u

    def geom(z):
        x, c, u = unpack(z)
        P, N, L = _pad_fk(x, digits, tip)
        P = P - tipr * N
        v = P - c
        zz = v @ u
        rv = v - np.outer(zz, u)
        rho = np.linalg.norm(rv, axis=1)
        rh = rv / rho[:, None]
        e1 = rh[0]
        e2 = np.cross(u, e1)
        az = np.arctan2(rv @ e2, rv @ e1)
        return x, c, u, P, N, L, zz, rho, rh, az

    def res(z):
        x, c, u, P, N, L, zz, rho, rh, az = geom(z)
        r = list((rho - radius - tipr) / 0.0005) + list((zz - h) / 0.001)
        r += [max(0.0, TRI_FACE_MIN - float(N[k] @ -rh[k])) / 0.05 for k in range(n)]
        a_s = np.sort(az % (2 * np.pi))
        gaps = np.diff(np.r_[a_s, a_s[0] + 2 * np.pi])
        if n == 2:
            r.append((abs(np.angle(np.exp(1j * (az[1] - az[0])))) - np.pi) / 0.05)    # opposed
        else:
            r += [max(0.0, gg - gmax) / 0.02 for gg in gaps]
            r += [(gg - 2 * np.pi / n) / 0.5 for gg in gaps]
        for k, pk in L.items():                        # non-distal links / palm clear of the object
            mk = TRI_CLEAR["palm"] if k.startswith("palm") else TRI_CLEAR["joint"]
            vk = pk - c
            zk = vk @ u
            rk = np.linalg.norm(vk - zk * u)
            r.append(max(0.0, radius + mk - rk) * max(0.0, min(1.0, (cap_h + 0.006 - zk) / 0.004)) / 0.001)
        r += list((u - u_t) / 0.005)
        r += list((x - x_reg) / 0.6)
        r += thumb_mid_residuals(dict(zip(js[:5], x[:5])))
        return np.array(r)

    zlo = np.r_[lo, [-0.06] * 3, [-0.8] * 2]
    zhi = np.r_[hi, [0.06] * 3, [0.8] * 2]
    best = None
    for dx in (0.0, 0.15, -0.15):
        zs = np.clip(np.r_[x_reg + dx * np.sign(np.arange(len(js)) % 2 - 0.5), np.zeros(5)], zlo + 1e-6, zhi - 1e-6)
        sol = least_squares(res, zs, bounds=(zlo, zhi), max_nfev=500)
        if best is None or sol.cost < best.cost:
            best = sol
    x, c, u, P, N, L, zz, rho, rh, az = geom(best.x)
    a = np.sort(np.degrees(az) % 360)
    gap = float(max(np.diff(np.r_[a, a[0] + 360])))
    P = P - tipr * rh
    rho = rho - tipr
    return {"q": dict(zip(js, map(float, x))), "c": c, "u": u, "e1": rh[0], "P": P, "az": np.degrees(az), "gap": gap,
            "rho": rho, "z": zz, "cost": float(best.cost), "facing": np.einsum("ij,ij->i", N, -rh), "digits": digits}


def _pad_targets(sol) -> dict:
    q = {k: v for k, v in sol["q"].items() if not k.endswith("pip_flex")}
    tip = False
    for f in LONG:
        if f in sol["digits"]:
            q[f"{f}_curl"] = sol["q"][f"{f}_pip_flex"] * CURL_FREE
        else:
            q.update({f"{f}_mcp_flex": D(PAD_CURLED["mcp"]), f"{f}_curl": PAD_CURLED["curl"], f"{f}_mcp_abd": 0.0})
    return q


def _pad_ik_shape(g: GraspType, radius: float, h: float, open_m: float = 0.006) -> tuple[dict, dict]:
    return (_pad_targets(pad_solve(g.num, round(radius + open_m, 5), h)),
            _pad_targets(pad_solve(g.num, round(radius, 5), h)))


def pad_frame(gtype, side: str, axis, center, radius: float, region=(TRI_H, 0.0), standoff: float = 0.0):
    """Wrist pose (pos, R_world_hand, info) for a pad grasp (PAD_DIGITS) on a cylinder: as tripod_frame (center = the
    object's top-down reference = its base point on the axis, region = (pad height above it, thumb azimuth))."""
    S = "L" if str(side).upper().startswith("L") else "R"
    h, az = float(region[0]), D(float(region[1]))
    sol = pad_solve(_gtype(gtype).num, round(float(radius), 5), round(h, 4))
    c, u, e1, P = np.array(sol["c"]), np.array(sol["u"]), np.array(sol["e1"]), np.array(sol["P"])
    if S == "L":
        M = np.diag([-1.0, 1.0, 1.0])
        c, u, e1, P = M @ c, M @ u, M @ e1, P @ M
    e1 = _unit(e1 - e1.dot(u) * u)
    Fh = np.c_[e1, np.cross(u, e1), u]
    a, b1, b2 = axis_basis(axis)
    e1w = math.cos(az) * b1 + math.sin(az) * b2
    Fw = np.c_[e1w, np.cross(a, e1w), a]
    R = Fw @ Fh.T
    ctr = np.asarray(center, float)
    pos = ctr - R @ c + standoff * a
    return pos, R, dict(n_out=a, axis=a, c_hand=c, pads=(P - c) @ R.T + ctr, pad_az=sol["az"], gap=sol["gap"],
                        solve=sol, p_contact=ctr + h * a, radius=float(radius))


# ---- short objects / open containers (fork D's calibrated cup grasp, right_cup.py W3) -------------------------------
# Thumb path round the OUTSIDE of a short object's near side to below its rim (deg: cmc flex, abd, opp, mcp, ip),
# collision-free for the drink_water cup (rim 34-36 mm above the grasp height, tilt 12, cx 88 mm; right_cup_calib).
# The plain wrap's thumb points +axis: on the cup its metacarpal lands on the rim, props the palm off and tips the cup.
THUMB_UNDER_RIM_PATH = ((-28, -15, 2, 11, -18), (-20, 1, -5, 18, -15), (-26, 16, -8, 18, 3), (-16, 33, -9, 36, 8),
                        (-3, 40, -1, 41, 19), (7, 40, -1, 37, 26), (27, 39, -14, 15, 9), (40, 37, -14, 11, 24),
                        (40, 38, -9, 27, 57), (40, 30, -5, 6, 70))
THUMB_UNDER_RIM_RIM_H = (0.030, 0.040)   # m, rim heights above the grasp height the path is calibrated for
THUMB_TUCK = (-30.0, -30.0, 0.0, 0.0, 0.0)  # thumb folded behind the palm plane during the approach (legacy OPEN_HAND)
INDEX_PRESETS = {"straight": (20.0, 0.3)}   # (MCP flex deg, curl): near-straight keeps the tip out of a cup opening
PALM_PULL = (90.0, 2.9)                     # middle / ring / little (MCP deg, curl) flexed past contact: the low-effort
                                            # fingers pull a free object onto the palm (the chord shape leaves it off)
THUMB5 = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def thumb_path(rim_h: float | None = None) -> list[dict[str, float]]:
    """The under-rim thumb path as joint dicts (rad, no side prefix); shape(..., rim_h=...) follows it with close."""
    if rim_h is not None and not (THUMB_UNDER_RIM_RIM_H[0] - 1e-9 <= rim_h <= THUMB_UNDER_RIM_RIM_H[1] + 1e-9):
        import warnings
        warnings.warn(f"thumb_path: rim_h {rim_h:.3f} m is outside the calibrated {THUMB_UNDER_RIM_RIM_H} m")
    return [{k: D(v) for k, v in zip(THUMB5, wp)} for wp in THUMB_UNDER_RIM_PATH]


def _along_path(path: list[dict], s: float) -> dict:
    """Piecewise-linear point at s in [0, 1] along the waypoints (equal time per segment)."""
    if s <= 0.0:
        return dict(path[0])
    x = min(1.0, s) * (len(path) - 1)
    i = min(int(x), len(path) - 2)
    t = x - i
    return {k: path[i][k] + t * (path[i + 1][k] - path[i][k]) for k in path[i]}


def shape(gtype, side: str, radius: float, close: float = 1.0, squeeze: float = 0.0,
          tilt_deg: float = TILT, thumb_squeeze: float | None = None, rim_h: float | None = None,
          index=None, palm_pull=False, thumb_first: bool | None = None, h: float | None = None,
          tripod: str = "ik", natural: bool = False, thumb: str = "legacy", thumb_tuck=None,
          thumb_path_deg=None, axis_tilt_deg: float | None = None,
          axis_tilt_dir_deg: float | None = None, preload=None, preload_mode: str = "fixed",
          roll: float | None = None, pad: str = "ik", thumb_pre_deg=None,
          thumb_close_deg=None, variant: str | None = None, cap_pin=None) -> dict[str, float]:
    """Actuator targets ({side}_{joint} / {side}_{finger}_curl) for grasp `gtype` on an object of size `radius` (m).
    close in [0, 1]: preshape -> contact shape (the thumb trails the fingers: it closes over the second half);
    squeeze (rad): added to every flexor of a participating digit past contact (PD preload); thumb_squeeze (default
    = squeeze) for the thumb alone: on a free object a thumb pressing as hard as the fingers pushes it off the palm.

    Short objects / open containers (wraps only; all default off, so plain calls are unchanged):
    rim_h (m): the object's rim is this far above the grasp height. The thumb starts tucked behind the palm plane
      (THUMB_TUCK) and closes along THUMB_UNDER_RIM_PATH round the outside to below the rim, FIRST (close 0 .. 0.4),
      then the fingers wrap (0.4 .. 1); thumb_first overrides the order. Calibrated for rim_h 30-40 mm.
      thumb_path_deg / thumb_tuck: a custom path (list of 5-tuples, deg) / tuck for the rim mode.
    index: None (chord wrap) | "straight" (20 deg, curl 0.3: the tip stays out of the opening) | (MCP deg, curl).
    palm_pull: True | (MCP deg, curl): middle / ring / little close to PALM_PULL (90 deg, curl 2.9) instead of the
      chord shape; flexed past contact, they pull a free object onto the palm (squeeze is then not needed).
    Tripod (14): tripod="ik" (default): the tripod_solve shape for a cap of `radius` with the pads at height h (default
      TRI_H) above its base, ~120 deg apart; close 0 = the same solve TRI_OPEN (8 mm) further out (the pads open
      radially); squeeze s (rad) = the solve at radius R - s x TRI_PRELOAD_PER_RAD (0.3 -> pads 3 mm inside the wall:
      the PD presses along the pad normals). tripod="legacy": TRIPOD2 opened radially (index and middle side by side).
    natural: clip the thumb into THUMB_ENVELOPE (thumb_comfort); the IK tripod is inside it already. Off by default:
      the validated wraps / cup recipe put the thumb IP at 40-78 deg (see thumb_comfort / results/.../thumb_audit.txt)."""
    g = _gtype(gtype)
    fam = g.shape_family
    if g.num in PAD_DIGITS and (pad == "ik" or fam is None):
        # pad-opposition IK (9, 24, 33, 27, 12): open = the solve PAD_OPEN further out, close 1 = contact
        pre, cl = _pad_ik_shape(g, radius, TRI_H if h is None else h)
        c = float(np.clip(close, 0.0, 1.0))
        out = {}
        for k in cl:
            v = pre.get(k, cl[k]) + c * (cl[k] - pre.get(k, cl[k]))
            out[f"{side}_{k}"] = _lim(k, v) if not k.endswith("_curl") or True else v
        return out
    if fam in ("wrap", "sphere"):
        pre, cl = _wrap_shape(g, radius, tilt_deg, "natural" if thumb == "natural" else "legacy")
    elif fam == "tripod":
        if tripod == "legacy":
            pre, cl = _tripod_shape(radius)
        else:
            hh = TRI_H if h is None else h
            pin = TRI_SCREW_PIN if (variant == "screw" and cap_pin is None) else cap_pin
            pre, cl = _tripod_ik_shape(radius, hh, axis_tilt_deg, axis_tilt_dir_deg, *(() if pin is None else (pin,)))
            if roll is not None and close < 1.0:      # rolled OPEN shape: the pads TRI_OPEN outside the wall at the roll's
                # azimuths (cap pose fixed), so a release from roll s opens radially and the roll resets in the air;
                # close in (0, 1) blends it with the rolled contact / preload shape below (close 1)
                d_t, d_f = (0.0, 0.0) if preload is None else (float(preload[0]), float(preload[1]))
                if preload is None and (squeeze or thumb_squeeze):
                    d_f = (squeeze or 0.0) * TRI_PRELOAD_PER_RAD
                    d_t = (squeeze if thumb_squeeze is None else thumb_squeeze) * TRI_PRELOAD_PER_RAD
                rd = float(np.clip(roll, -1.0, 1.0)) * TRI_ROLL_MAX
                rd = round(5.0 * round(rd / 5.0), 3) if abs(rd - round(rd / 5.0) * 5.0) < 1e-9 else round(rd, 3)
                pin_a = () if pin is None else (pin,)
                so = tripod_roll_open(round(float(radius), 5), hh, rd, TRI_OPEN, round(d_t, 4), round(d_f, 4),
                                      axis_tilt_deg, axis_tilt_dir_deg, *pin_a)
                sc = tripod_preload(round(float(radius), 5), hh, round(d_t, 4), round(d_f, 4), axis_tilt_deg,
                                    axis_tilt_dir_deg, rd, "pad", *pin_a)
                pre, cl = _tri_targets({"q": so["q"]}), _tri_targets({"q": sc["q"]})
                squeeze, thumb_squeeze = 0.0, 0.0
            elif roll is not None and close >= 1.0:   # in-hand roll (fixed cap pose): roll x TRI_ROLL_MAX deg round the axis
                d_t, d_f = (0.0, 0.0) if preload is None else (float(preload[0]), float(preload[1]))
                if preload is None and (squeeze or thumb_squeeze):
                    d_f = (squeeze or 0.0) * TRI_PRELOAD_PER_RAD
                    d_t = (squeeze if thumb_squeeze is None else thumb_squeeze) * TRI_PRELOAD_PER_RAD
                rd = float(np.clip(roll, -1.0, 1.0)) * TRI_ROLL_MAX
                rd = round(5.0 * round(rd / 5.0), 3) if abs(rd - round(rd / 5.0) * 5.0) < 1e-9 else round(rd, 3)
                sol = tripod_preload(round(float(radius), 5), hh, round(d_t, 4), round(d_f, 4), axis_tilt_deg,
                                     axis_tilt_dir_deg, rd, "pad", *(() if pin is None else (pin,)))
                cl = _tri_targets({"q": sol["q"]})
                squeeze, thumb_squeeze = 0.0, 0.0
            elif (squeeze or thumb_squeeze or preload) and close >= 1.0:
                if preload is not None:               # (thumb, fingers) m: pad aims inside the wall
                    d_t, d_f = float(preload[0]), float(preload[1])
                else:                                 # squeeze / thumb_squeeze (rad) x TRI_PRELOAD_PER_RAD
                    d_f = (squeeze or 0.0) * TRI_PRELOAD_PER_RAD
                    d_t = (squeeze if thumb_squeeze is None else thumb_squeeze) * TRI_PRELOAD_PER_RAD
                if preload_mode == "free":            # the old preload: re-solve at a smaller radius, cap pose free
                    cl = _tri_targets(tripod_solve(round(radius - d_f, 5), hh, axis_tilt_deg=axis_tilt_deg,
                                                   axis_tilt_dir_deg=axis_tilt_dir_deg,
                                                   **({} if pin is None else {"cap_pin": pin})))
                else:                                 # cap pose fixed: every pad, the thumb included, presses
                    sol = tripod_preload(round(float(radius), 5), hh, round(d_t, 4), round(d_f, 4),
                                         axis_tilt_deg, axis_tilt_dir_deg,
                                         *(() if pin is None else (0.0, "functional", pin)))
                    cl = _tri_targets({"q": sol["q"]})
                squeeze, thumb_squeeze = 0.0, 0.0
    elif fam == "pinch":
        pre, cl = _pinch_shape(g, radius)
    else:
        raise NotImplementedError(f"grasp {g.num} {g.name}: data only (no parametric shape yet)")
    if fam in ("wrap", "sphere") and rim_h is None:   # explicit thumb preshape / closed pose (deg, THUMB5 order)
        if thumb_pre_deg is not None:
            pre.update({k: D(v) for k, v in zip(THUMB5, thumb_pre_deg)})
        if thumb_close_deg is not None:
            cl.update({k: D(v) for k, v in zip(THUMB5, thumb_close_deg)})
    if (rim_h is not None or index is not None or palm_pull) and fam not in ("wrap", "sphere"):
        raise ValueError("rim_h / index / palm_pull apply to the wraps (1-5) and the sphere family only")
    if index is not None:
        mi, ci = INDEX_PRESETS[index] if isinstance(index, str) else index
        cl["index_mcp_flex"], cl["index_curl"] = D(mi), ci
    if palm_pull:
        mp, cp = PALM_PULL if palm_pull is True else palm_pull
        for f in ("middle", "ring", "little"):
            cl[f"{f}_mcp_flex"], cl[f"{f}_curl"] = D(mp), cp
    path = None
    if rim_h is not None:
        path = (thumb_path(rim_h) if thumb_path_deg is None
                else [{k: D(v) for k, v in zip(THUMB5, wp)} for wp in thumb_path_deg])
        tuck_deg = THUMB_TUCK if thumb_tuck is None else tuple(thumb_tuck)
        pre.update({k: D(v) for k, v in zip(THUMB5, tuck_deg)})
        cl.update(path[-1])
        if thumb_first is None:
            thumb_first = True
    c = float(np.clip(close, 0.0, 1.0))
    if thumb_first:
        ct = min(1.0, c / 0.4)                        # the thumb goes round first (close 0 .. 0.4) ...
        cf = max(0.0, (c - 0.4) / 0.6)                # ... then the fingers wrap (0.4 .. 1)
    else:
        cf = min(1.0, c / 0.6)                        # fingers close first (by close = 0.6) ...
        ct = max(0.0, (c - 0.4) / 0.6)                # ... the thumb closes over 0.4 .. 1 (wraps: fingers pull, thumb locks)
        if thumb == "natural" and fam in ("wrap", "sphere"):
            ts = NAT_WRAP.get("thumb_start", 0.4)
            ct = max(0.0, (c - ts) / (1.0 - ts))
    thumb_now = None
    if path is not None:                              # tuck -> path start over the first 10 %, then along the path
        tuck = {k: D(v) for k, v in zip(THUMB5, THUMB_TUCK if thumb_tuck is None else tuple(thumb_tuck))}
        if ct < 0.1:
            thumb_now = {k: tuck[k] + (ct / 0.1) * (path[0][k] - tuck[k]) for k in tuck}
        else:
            thumb_now = _along_path(path, (ct - 0.1) / 0.9)
    out = {}
    for k in cl:
        if thumb_now is not None and k in thumb_now:
            v = thumb_now[k]
        else:
            s = ct if k.startswith("thumb") else cf
            v = pre.get(k, cl[k]) + s * (cl[k] - pre.get(k, cl[k]))
        digit = k.split("_")[0]
        sq = (squeeze if thumb_squeeze is None else thumb_squeeze) if digit == "thumb" else squeeze
        if sq and c >= 1.0 and digit in g.digits and ("_flex" in k or "_curl" in k or "_opp" in k):
            v += sq
        out[f"{side}_{k}"] = _lim(k, v)
    if fam in ("wrap", "sphere") and thumb == "natural" and rim_h is None and c >= 1.0:
        out = clamp_thumb_inner(out, envelope=envelope_for(g))   # natural wrap thumb: the hold's targets (squeeze
                                                      # included) inside the envelope; the approach preshape is not
    return clamp_thumb(out) if natural else out


# ---- placement -------------------------------------------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axis_basis(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, e1, e2): e1 = world x projected off a (y if a ~ x), e2 = a x e1; azimuth 0 = e1, 90 = e2."""
    a = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(ref - ref.dot(a) * a)
    return a, e1, np.cross(a, e1)


def palm_frame(gtype, side: str, axis, center, radius: float, region=(0.0, 0.0), tilt_deg: float = TILT,
               standoff: float = 0.0, gap: float = 0.001, palm_t: float | None = None, cx: float | None = None,
               thumb_up: bool = True, taper_deg: float = 0.0, profile=None, axis_tilt_deg: float | None = None,
               axis_tilt_dir_deg: float | None = None, sphere_from_above: bool = True, variant: str | None = None,
               cap_pin=None):
    """Wrist ({S}Hand frame) target (pos, R_world_hand, info) that puts the palm of a wrap / sphere grasp on the
    object's surface at region = (h along the axis from `center`, azimuth deg; see axis_basis), the palm normal
    toward the axis, the knuckle line along the axis tilted by tilt_deg (thumb end distal), the thumb toward +axis
    (thumb_up) and the object's axis cx distal of the wrist; standoff (m) backs the hand off along the outward
    normal. info: p_contact, n_out (outward normal at the contact), c_hand (object point in the hand frame).
    Tapered objects: taper_deg (> 0: the radius grows toward +axis) leans the palm onto the slanted side (palm normal
    along the cone's surface normal, knuckle line along its generator); or profile=[(h, r), ...] (outer radius vs
    height along the axis from `center`): the radius AND the taper at region h come from it (radius is then ignored).
    palm_t (default PALM_T) and an explicit cx are c000's (as calibrated); another subject's hand (set_subject) shifts
    them by its measured palm surface and MCP line (hand_measures)."""
    palm_t = (PALM_T if palm_t is None else palm_t) + _shift_palm()
    if cx is not None:
        cx = cx + _shift_x()
    g = _gtype(gtype)
    S = "L" if str(side).upper().startswith("L") else "R"
    if g.num in PAD_DIGITS:
        return pad_frame(g.num, S, axis, center, radius, region=region, standoff=standoff)
    if g.shape_family == "sphere" and sphere_from_above:
        return sphere_frame(S, axis, center, radius, az_deg=float(region[1]), standoff=standoff, gap=gap,
                            palm_t=palm_t, cx=cx)
    if g.shape_family == "tripod":
        pin = TRI_SCREW_PIN if (variant == "screw" and cap_pin is None) else cap_pin
        return tripod_frame(S, axis, center, radius, region=region, standoff=standoff, axis_tilt_deg=axis_tilt_deg,
                            axis_tilt_dir_deg=axis_tilt_dir_deg, **({} if pin is None else {"cap_pin": pin}))
    if g.shape_family not in ("wrap", "sphere"):
        raise NotImplementedError(f"palm_frame: {g.name} is not a palm-opposition grasp")
    a, e1, e2 = axis_basis(axis)
    if not thumb_up:
        a, e2 = -a, -e2
    h, az = float(region[0]), D(float(region[1]))
    if profile is not None:
        radius, taper_deg = radius_at(profile, h), taper_at(profile, h)
    u = math.cos(az) * e1 + math.sin(az) * e2          # radial direction at the contact
    tau = D(taper_deg)
    n_s = math.cos(tau) * u - math.sin(tau) * a        # surface normal (cone side; = u without taper)
    a_s = math.cos(tau) * a + math.sin(tau) * u        # surface generator toward +axis
    f = np.array([1.0, 0.0, 0.0]) if S == "L" else np.array([-1.0, 0.0, 0.0])
    t = D(tilt_deg) if g.shape_family == "wrap" else 0.0
    ax_h = -math.cos(t) * np.array([0.0, 1.0, 0.0]) + math.sin(t) * f     # hand direction mapped onto +axis
    n_h = np.array([0.0, 0.0, -1.0])                                      # palm normal (hand frame) -> -u
    Hm = np.c_[ax_h, n_h, np.cross(ax_h, n_h)]
    Wm = np.c_[a_s, -n_s, np.cross(a_s, -n_s)]
    R = Wm @ Hm.T
    cx = cyl_cx(radius) if cx is None else cx
    c_h = cx * f + np.array([0.0, 0.0, -(palm_t + radius + gap)])
    p_axis = np.asarray(center, float) + h * a
    p_contact = p_axis + radius * u
    # the palm point over the object (hand frame cx f - palm_t z) sits `gap` off the surface at p_contact
    pos = p_contact + gap * n_s - R @ (cx * f + np.array([0.0, 0.0, -palm_t])) + standoff * n_s
    return pos, R, dict(p_contact=p_contact, n_out=n_s, c_hand=c_h, axis=a, radius=radius, taper_deg=taper_deg)


SPHERE_CX = 0.068             # m, sphere centre distal of the wrist under the palm (power sphere from above)
SPHERE_SPREAD_SCALE = 1.0     # finger spread (abduction) of the sphere family, x radius / 40 mm (0.5-1.25)


def sphere_frame(side: str, axis, center, radius: float, az_deg: float = 0.0, standoff: float = 0.0, gap: float = 0.001,
                 palm_t: float | None = None, cx: float | None = None):
    """Wrist pose (pos, R_world_hand, info) for a power sphere (11 / 10 / 26 / 28) from above: the palm faces the
    sphere centre `center` from the +axis side (axis = up), fingers horizontal toward azimuth az_deg (axis_basis),
    the centre cx distal of the wrist; standoff backs the hand off along +axis. info: n_out (= axis), p_contact."""
    S = "L" if str(side).upper().startswith("L") else "R"
    a, b1, b2 = axis_basis(axis)
    az = D(az_deg)
    fw = math.cos(az) * b1 + math.sin(az) * b2            # finger direction (world)
    f = np.array([1.0, 0.0, 0.0]) if S == "L" else np.array([-1.0, 0.0, 0.0])
    n_h = np.array([0.0, 0.0, -1.0])
    Hm = np.c_[f, n_h, np.cross(f, n_h)]
    Wm = np.c_[fw, -a, np.cross(fw, -a)]
    R = Wm @ Hm.T
    palm_t = PALM_T + _shift_palm() if palm_t is None else palm_t     # (palm_frame passes its shifted values)
    cx = SPHERE_CX + _shift_x() if cx is None else cx
    c_h = cx * f + np.array([0.0, 0.0, -(palm_t + radius + gap)])
    ctr = np.asarray(center, float)
    pos = ctr - R @ c_h + standoff * a
    return pos, R, dict(n_out=a, axis=a, c_hand=c_h, p_contact=ctr + radius * a, radius=float(radius))


def tripod_frame(side: str, axis, center, radius: float = TRIPOD_R, region=(TRI_H, 0.0), standoff: float = 0.0,
                 axis_tilt_deg: float | None = None, axis_tilt_dir_deg: float | None = None, cap_pin=None):
    """Wrist pose (pos, R_world_hand, info) for the IK tripod (type 14) on a cap: `center` = the cap's base point
    (skirt bottom edge on the axis), `axis` = the cap axis pointing out of the bottle / up from the table, region =
    (h: pad height above the base, az: azimuth (deg, axis_basis) of the THUMB pad). The hand sits over the cap
    (fingers pointing down along the axis); standoff backs it off along +axis. info: n_out (= axis: the approach comes
    down along -axis), pads (world pad points at contact), pad_az (deg), gap (deg), solve."""
    S = "L" if str(side).upper().startswith("L") else "R"
    h, az = float(region[0]), D(float(region[1]))
    sol = tripod_solve(float(radius), h, axis_tilt_deg=axis_tilt_deg, axis_tilt_dir_deg=axis_tilt_dir_deg,
                       **({} if cap_pin is None else {"cap_pin": cap_pin}))
    c, u, e1 = np.array(sol["c"]), np.array(sol["u"]), np.array(sol["e1"])
    P = np.array(sol["P"])
    if S == "L":                                       # the left hand is the right one mirrored in x
        M = np.diag([-1.0, 1.0, 1.0])
        c, u, e1, P = M @ c, M @ u, M @ e1, P @ M
    e1 = _unit(e1 - e1.dot(u) * u)
    Fh = np.c_[e1, np.cross(u, e1), u]
    a, b1, b2 = axis_basis(axis)
    e1w = math.cos(az) * b1 + math.sin(az) * b2
    Fw = np.c_[e1w, np.cross(a, e1w), a]
    R = Fw @ Fh.T
    ctr = np.asarray(center, float)
    pos = ctr - R @ c + standoff * a
    pads = (P - c) @ R.T + ctr
    return pos, R, dict(n_out=a, axis=a, c_hand=c, pads=pads, pad_az=sol["az"], gap=sol["gap"], solve=sol,
                        p_contact=ctr + h * a, radius=float(radius))


def radius_at(profile, h: float) -> float:
    """Outer radius at height h from profile [(h, r), ...] (linear)."""
    P = np.asarray(profile, float)
    return float(np.interp(h, P[:, 0], P[:, 1]))


def taper_at(profile, h: float) -> float:
    """Side slope (deg, > 0 = wider toward +axis) at height h from profile [(h, r), ...]."""
    P = np.asarray(profile, float)
    i = int(np.clip(np.searchsorted(P[:, 0], h) - 1, 0, len(P) - 2))
    return math.degrees(math.atan2(P[i + 1, 1] - P[i, 1], P[i + 1, 0] - P[i, 0]))


def azimuth_toward(axis, point, target) -> float:
    """Azimuth (deg, axis_basis convention) of the surface point facing `target` (e.g. the shoulder or the current
    wrist) from an object whose axis passes through `point`: region=(h, azimuth_toward(...)) puts the palm on the side
    the hand comes from."""
    a, e1, e2 = axis_basis(axis)
    v = np.asarray(target, float) - np.asarray(point, float)
    v = v - v.dot(a) * a
    return math.degrees(math.atan2(v.dot(e2), v.dot(e1)))


@dataclass
class Approach:
    """A straight final approach along the palm normal: from the standoff pose `pre_*` to the contact pose (`pos`, `R`,
    = palm_frame) pushed `press` past it; the orientation is fixed along the line. `above` (if lift > 0): a waypoint
    `lift` m above pre_pos (world z) for an over-and-down reach that keeps the fingers clear of the object."""
    pre_pos: np.ndarray
    pos: np.ndarray                 # the final wrist target (contact pose + press along `direction`)
    R: np.ndarray                   # world <- hand, for every pose of the approach
    direction: np.ndarray           # unit approach direction (world) = the palm normal = -n_out
    distance: float                 # |pos - pre_pos|
    contact_pos: np.ndarray         # palm_frame pose (palm just on the surface, `gap` off it)
    above: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def at(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        """(wrist pos, R) at fraction s in [0, 1] of the straight approach."""
        s = float(np.clip(s, 0.0, 1.0))
        return self.pre_pos + s * (self.pos - self.pre_pos), self.R

    def waypoints(self) -> list[np.ndarray]:
        return ([self.above] if self.above is not None else []) + [self.pre_pos, self.pos]


def approach(gtype, side: str, axis, center, radius: float, region=(0.0, 0.0), standoff: float = 0.04,
             press: float | None = None, lift: float = 0.0, **palm_frame_kw) -> Approach:
    """The approach for a wrap / sphere grasp at `region` (see palm_frame): standoff pose, final pose and the approach
    direction along the palm normal. press (m): the final target goes this far past the planned contact pose, so the
    palm seats on a free object (stopping at the first palm contact leaves it on the hypothenar edge, 6 mm off the palm
    centre: test_grasps); for a fixed object use press=0 and stop on palm contact. lift: over-and-down waypoint.
    Tripod (14): the approach comes down the cap axis (direction = -axis) to the tripod_frame pose; press defaults
    to 0 there (the pad height h is the solve's)."""
    if press is None:                                  # wraps: seat the palm 4 mm in; pad grasps: the solved pose exactly
        press = 0.0 if (_gtype(gtype).shape_family == "tripod" or _gtype(gtype).num in PAD_DIGITS) else 0.004
    pos, R, info = palm_frame(gtype, side, axis, center, radius, region=region, **palm_frame_kw)
    n = info["n_out"]
    pre = pos + standoff * n
    fin = pos - press * n
    above = pre + np.array([0.0, 0.0, lift]) if lift > 0 else None
    return Approach(pre_pos=pre, pos=fin, R=R, direction=-n, distance=float(standoff + press), contact_pos=pos,
                    above=above, info=info)


# Named contact regions: (h above the object's base frame along its up axis, azimuth deg) + the size parameter.
# Azimuth is measured from world +x projected off the axis; the controllers usually pass their own azimuth.
REGIONS = {
    "bottle.body": dict(h=0.070, radius=0.034, gtype=1, note="mid-body, the index stays under the shoulder (z 0.15)"),
    "bottle.body_low": dict(h=0.050, radius=0.034, gtype=1, note="low on the body (pour: more lever on the tilt)"),
    "bottle.body_natural": dict(h=0.040, radius=0.034, gtype=1, note="VARIANTS['bottle_natural_L']: thumb top contact "
                                "107-122 mm, 28-43 mm under the shoulder (cyl placement)"),
    "cup.body": dict(h=0.046, radius=0.0335, gtype=1, note="mid-height (right_cup grasp_z); outer r 30-35 mm",
                     profile=((0.0015, 0.0300), (0.080, 0.0351)), rim_h=0.034),
    "cap.side": dict(h=0.011, radius=0.0152, gtype=14, note="cap skirt, upper part (tripod pads; tips off the neck)"),
}


# Named recipes: keyword sets for shape() and approach() (VARIANTS[name]["shape"] / ["place"]).
VARIANTS = {
    # fork D's working cup grasp (right_cup.py LIB, W3): tilt 12, cup axis 88 mm distal of the wrist, contact 46 mm up,
    # thumb tucked then round the outside under the rim first, straight index, palm-pull fingers, no squeeze
    "cup": dict(gtype=1, region="cup.body",
                shape=dict(tilt_deg=12.0, rim_h=0.034, index="straight", palm_pull=True, squeeze=0.0),
                place=dict(tilt_deg=12.0, cx=0.088, standoff=0.04, press=0.010, lift=0.05)),
}
VARIANTS["cup_legacy"] = VARIANTS["cup"]          # the validated W3 recipe under a stable name (thumb outside the envelope)
# Natural-thumb cup grasp (fork A, results/assist_dev/grasps/A/cup_natural): the same placement and order, with the
# legacy under-rim thumb path clipped 1 deg inside the "power" envelope, the closed thumb flexed at the MCP-light /
# IP-44 corner of that envelope instead of IP 70, the tuck 8 deg off the CMC limits (-22 / -22, not -30 / -30) and the
# palm-pull fingers 6 deg inside their limits (MCP 84, curl 2.2 ~ PIP 99). Free tapered cup (pads): all 5 cyl parts +
# tilt <= 5 deg closed and after a 5 cm lift at azimuths -20 / 0 / 90 / 160 and h 44-50 mm (palm 35-47 N closed, gap
# 127-132 / held 144, tilt <= 3.8 deg; thumb top contact 59-64 mm, rim 80).
THUMB_UNDER_RIM_PATH_NATURAL = ((-23.0, -15.0, 2.0, 11.0, -4.0), (-20.0, 1.0, -5.0, 18.0, -4.0), (-23.0, 16.0, -8.0, 18.0, 3.0),
                                (-16.0, 33.0, -8.0, 34.0, 8.0), (-3.0, 33.0, -1.0, 34.0, 19.0), (7.0, 33.0, -1.0, 34.0, 26.0),
                                (27.0, 33.0, -8.0, 15.0, 9.0), (38.0, 33.0, -8.0, 11.0, 24.0), (38.0, 33.0, -8.0, 27.0, 44.0),
                                (38.0, 30.0, -5.0, 6.0, 44.0))
# Natural left bottle wrap (fork A, results/assist_dev/grasps/A/bottle_natural_L): Large Diameter at h 40 mm, the thumb
# commanded inside the power envelope (closed (-5, 28, 30, 23, 30), preshape (-24, 28, 30, 1, -4): opposition set at the
# preshape, CMC flexion 6 deg off the radial limit), 2 mm press. Real bottle (pads, 0.45 kg), held while the hand closes
# (as the assist takes it at the grasp), then lifted 10 cm and tilted 60 deg: all drink_water cyl(L, bottle) parts incl.
# placement at azimuths 90 / 135 / 180 / 225 and h 40 / 45 mm; thumb top contact 107-122 mm (shoulder 150); palm 6-20 N;
# slip 7-10 mm. NOTE: under the load the MEASURED thumb CMC goes to abd 41-45 / opp 50-54 deg whatever is commanded
# (a 68 mm cylinder needs near-maximal palmar abduction); commanding less (abd 14-24) drives the CMC to its radial limit
# and opens the wrap (gap 209-216 > 200).
VARIANTS["bottle_natural_L"] = dict(
    gtype=1, region="bottle.body_natural",
    shape=dict(thumb="natural", thumb_pre_deg=(-24.0, 28.0, 30.0, 1.0, -4.0), thumb_close_deg=(-5.0, 28.0, 30.0, 23.0, 30.0),
               squeeze=0.25),
    place=dict(press=0.002, standoff=0.04))
# Thumb-in-line left bottle wrap (worker "bottle", 2026-11-09; see docs/DECISIONS.md). The integrated controller's legacy
# wrap closed the thumb over the TOP of the body: its distal phalanx pointed 66 deg up the bottle, tip 27-29 mm above the
# index tip, at the shoulder. Cause: placement. The bottle sat 72 mm distal of the wrist with the knuckle line 15 deg off
# its axis, and the fingers pulled it in against the thenar, so (kinematics on the logged hold) no thumb posture inside the
# power envelope touched the body below 135 mm. Recipe: the axis 80 mm distal (cx), a deeper trunk lean so the palm reaches
# the bottle (the arm alone ended 20 mm short), the thumb brought round the SIDE through a via posture (palmar abduction,
# de-rotated, straight) to a pre-wrap beside the body at the index's height, then wrapped; the thumb follows the
# fingers' close. Distal phalanx 28-33 deg up, tip 4-11 mm above the index tip (left.py --set L_bottle_inline=true).
VARIANTS["bottle_inline_L"] = dict(
    gtype=1, region="bottle.body", status="left.py default (stiff limits, 3 water seeds, mean 95.24 vs 94.07)",
    shape=dict(thumb="natural", thumb_pre_deg=(-24.0, 34.0, -3.0, 25.0, -2.0), thumb_close_deg=(-21.0, 30.0, -3.0, 27.0, 0.0),
               squeeze=0.25),
    place=dict(cx=0.080, press=0.010, standoff=0.04),
    thumb_via_deg=(-28.0, 26.0, -9.0, 0.0, 0.0), thumb_hold_deg=(-15.0, 32.0, -5.0, 30.0, 15.0), lean1=0.25,
    thumb_unwrap_deg=(-30.0, 38.0, -15.0, 9.0, 4.0))   # release: the whole thumb (pad AND proximal phalanx) off the body
VARIANTS["cup_natural"] = dict(
    gtype=1, region="cup.body",
    shape=dict(tilt_deg=12.0, rim_h=0.034, index="straight", palm_pull=(84.0, 2.2), squeeze=0.0,
               thumb_path_deg=THUMB_UNDER_RIM_PATH_NATURAL, thumb_tuck=(-22.0, -22.0, 0.0, 1.0, -4.0)),
    place=dict(tilt_deg=12.0, cx=0.088, standoff=0.04, press=0.010, lift=0.05))
# Higher-forearm cup grasp (fork A, results/assist_dev/grasps/A/cup_high), requested for fork F's forearm-clear
# placements (palm azimuth +20, tilt 0, h 0.060-0.070). NOT a full pass, best trade-off found: tilt 5 / h 0.050 /
# cx 88 mm with the cup_natural thumb path (rim 30 mm above the grasp): all 5 cyl parts closed and lifted on the free
# cup, but its tilt reaches 4.6-5.6 deg closed and 7.3-10.2 deg lifted (limit 5; azimuths 10-40); F IK scan: forearm
# centreline 4.3 cm above the table there (az +20; 5.0 cm needs tilt 0 at h >= 0.050 or tilt 5 at h >= 0.060). At tilt 0
# (h 0.046-0.055) the palm comes off and the cup tilts 7-15 deg; at h 0.065 / tilt 0 the thumb ends on the rim (z 80)
# and the cup tilts 12-36 deg or drops when lifted, whatever the thumb pose / squeeze / press (57 configurations).
VARIANTS["cup_high"] = dict(
    gtype=1, region="cup.body", h=0.050, status="trade-off: cup tilt 5.3 / 7.8 deg (closed / lifted) > 5",
    shape=dict(VARIANTS["cup_natural"]["shape"], tilt_deg=5.0, rim_h=0.030),
    place=dict(tilt_deg=5.0, cx=0.088, standoff=0.04, press=0.010, lift=0.05))
# Forearm-clear cup grasp with an in-line thumb (worker "cup", 2026-11-09; WORK IN PROGRESS, see docs/DECISIONS.md).
# Palm on the cup's far-right side (contact azimuth +20 deg from world +x), fingers pointing 5 deg down (tilt -5), contact
# 43 mm up: the wrist sits ~51 mm above the table (VARIANTS["cup"]: ~34) and the forearm clears it (IK, right arm, cup at
# its scene spot: ~20 mm vs -8 mm, i.e. resting, for VARIANTS["cup"] at azimuth -20). All four fingers wrap (index
# included, no pointing index); the thumb closes from the natural radial preshape to (0, 25, 35, 5, 0) deg, inside the
# power envelope, and lies along the cup's near side opposite the index, IN LINE with it (no tuck, no under-rim path).
# Geometry limit: the hand's ulnar edge must clear the table (hand contact at h <= 37 mm), which puts the index and the
# thumb at the top of this 80 mm cup (contacts at the rim edge, outside it: thumb contact radius >= 32 mm); the thenar
# and the thumb's proximal phalanx carry the opposition, the pad touches lightly. (5, 33, 20, 15, 0) puts the pad on
# (Thumb3 ~20 N) but the thenar then wedges the cup off the palm and tips it 7-11 deg in the full task.
# Free tapered cup, task grip efforts (0.3, little 0.15), compliant wrist: all cyl parts, tilt <= 1.5 deg closed, 7 of 7
# wrist placements within +-4 mm (scratchpad cupfree harness).
VARIANTS["cup_clear"] = dict(
    gtype=1, region="cup.body", h=0.043, az=20.0, status="in development",
    shape=dict(tilt_deg=-5.0, thumb="natural", squeeze=0.25, thumb_close_deg=(0.0, 25.0, 35.0, 5.0, 0.0)),
    place=dict(tilt_deg=-5.0, cx=0.088, standoff=0.04, press=0.006, lift=0.05))


def region(name: str, az_deg: float = 0.0) -> tuple[float, float]:
    r = REGIONS[name]
    return (r["h"], az_deg)
