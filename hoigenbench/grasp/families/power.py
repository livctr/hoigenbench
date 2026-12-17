"""Power grasps: whole-hand wraps of upright round bodies with either hand, sized from the
object's geometry; v2.0 arrives round the object without pushing it, then closes with the arm still.

    FAMILY = "power"; GRASP_TYPES = [1, 2, 3]; VERSION; TUNE; TUNED_ON
    applicable(obj, intent) -> float               0 cannot .. 1 the natural human choice
    grasp_steps(obj, name, side, ctx, tune) -> api.GraspSteps      TUNE["pipeline"]: "guarded" (v2.0) | "seek" (v1.3)
    choose_feasible(...)                           plan-time (azimuth, palm height) choice by IK reachability
    guarded_reach_class() / wide_shape / swept_clearance / choose_wide_shape   (drink_water dev options)

v2.0 "guarded" pipeline (every number a TUNE entry, chosen unless stated; evidence in
results/grasp/power/README.md):
1. Geometry: the radius profile and palm height as v1.3 (catalog round_profile / envelope of all parts / the task
   builder's profile; h = min(5 cm, 0.6 x height)); the validated C-approach wrap plan (validation/grasp_wrap.py).
2. Clearance preshape: wide_shape(): long fingers at the shape's open posture, the thumb opened along CMC flexion to its
   radial stop with MCP / IP extended (6 deg inside the stops). Swept clearance of EVERY hand collision geom along the
   40 deg C-approach (offline, policy-side model): the thumb and phalanges keep 9 / 15 / 20 mm at 10 / 20 / 30 mm from
   contact vs 5 / 6 / 9 mm for v1.3's preshape; the metacarpal heads (the palm's link) are the first contact by design.
3. Reachability: choose_feasible() tries (azimuth offset, palm height) candidates in order and keeps the first whose
   contact pose (closed hand) and pre-grasp station (wide preshape) a plan-time IK solve reaches with the reach's
   keep-outs (the pill bottle: unreachable at the default azimuth, 68 mm residual; +20 deg and +1 cm: 0.3 mm).
4. Reach to a pre-grasp station 3 cm back along the approach, its straight-in started 2 cm higher (approach_up): the
   final approach no longer runs along the table / chest keep-outs (max per-tick IK residual over the final approach
   13-31 mm -> 3-8 mm on the soda can, tuned seeds; the per-tick IK flipping between branches on active keep-outs made
   the hand swing 4-15 cm and hit the object: the 'flail' that skills/reach.py's tracking options address).
5. skills.grasp.GuardedWrap: slow insertion (<= 8 cm/s) to the LIVE contact pose; any palm-region touch stops the arm
   and closes; a digit touching first while the wrist is > 8 mm short triggers a corrective sub-movement (stop, back
   off, open that digit, re-insert; at most 2); else an anticipatory closure 6 mm before arrival, thumb and fingers
   together over 0.6 s, the arm still (no palm press: pressing a sliding object is what pushed it in v1.3).
6. Hold with a per-finger depth floor (digit_floor_N) and the anticipatory move brace (move_alpha: grip raised while
   the arm carries the object along a moving track, Flanagan & Wing 1997); Release as before.
v2.1: the same seated behaviour as 2.0 (same plan); applicable() declines objects with a side handle (the mug); on the
standing body (skills.standing.is_standing) the
plan-time reachability choice is skipped and GuardedWrap's contact pose follows the standing adapter's tilted reach goal
(2.0 inserted toward the untilted pose: matrix_v3 standing rows 0/80).
v2.2: the reach uses the reach's tracking options (feasible "project", track {homing_aw, ik_cont, cont_trunk}), reset
once grasped (GuardedWrap track_reset); evidence in results/grasp/power/README.md.
v1.3 "seek" pipeline (TUNE pipeline "seek"; TUNE_SEEK restores its defaults): one wrist goal 2 cm short horizontally,
WrapGrasp's force-gated horizontal seek, the shape's own preshape (see below).

v1.3 "seek". How a grasp is made (nothing per object: every number is a TUNE entry or comes from the geometry / live pose):
1. Geometry: the radius profile is the catalog entry's planner description (round_profile) or the outer envelope of
   ALL its parts (envelope_profile: a jar's wider lid, a bottle's cap and shoulder count), or the task builder's own
   profile (drink_water's bottle and cup). Palm contact height h = min(5 cm, 0.6 x height) (h_rule "legacy", the
   rule of the validated bottle_wrap_lift spec; the "power" rule 0.75 x height for short bodies did no better).
2. Hand shape: HandModel.shape("wrap") (validation/grasp_wrap.plan_wrap's C-approach wrap, thumb on the body) for that
   radius; a short open container keeps its index out of the opening (passenger). wrap_azimuths() scales the finger /
   thumb azimuth targets with the radius and plan_wrap's opt-in thumb_window keeps the planned thumb inside the hand v3
   power window (TUNE scale_wrap; off by default: it gained nothing measurable on the bench, small n).
3. Approach: ONE wrist goal from the object's live pose with the palm facing the shoulder (the shoulder from obs; the
   reach's own candidate choice from the lap posture failed on the bench: every candidate's IK was 15-200 mm off
   from under the table), backed off `standoff` 2 cm HORIZONTALLY along the shape's approach direction (backing off
   along it lowers the wrist: the C-approach rises 15-30 deg toward the object and the forearm then meets the table
   keep-out), Reach lead 8 cm and its straight-in at <= 0.15 m/s (approach_v_max); then WrapGrasp's contact-gated seek covers the rest along the same horizontal direction
   (seek_dir="horizontal", opt-in arg in skills/grasp.py) until the palm touches. Bench, soup can: 4/4 grasped vs 0-2/4
   without the standoff.
4. Closure and hold: WrapGrasp's validated recipe at the shape's efforts, then grasp.Hold (grip regulator, safety ratio
   2, slip reflexes; full thumb depth, no pull-in: an earlier palm-seating variant did no better here).
5. Release: grasp.Release.
Open (measured, results/grasp/power/README.md): short cans / glasses are lost in the bench's 30 deg turn (the grip
degenerates to thumb + index proximal phalanx with the palm off); objects that tip at < 0.5 N (50 g pill bottle) are
knocked over by the thumb tip in the transport; spheres (apple, bulb) are not grasped (no top / spread-finger shape);
boxes and lying handles are not handled (applicable 0).
"""
from __future__ import annotations

import math

import numpy as np

FAMILY = "power"
VERSION = "2.2"
# Feix et al. 2016 (IEEE Trans Human-Machine Syst 46(1):66-77) GRASP taxonomy numbers (hoigenbench.grasping TAXONOMY):
# 1 large diameter, 2 small diameter, 3 medium wrap (11 power sphere: not implemented yet, so not claimed)
GRASP_TYPES = [1, 2, 3]
# catalog objects the TUNE was chosen on (bench seeds 1-2; report.py splits tuned-on objects from the others)
TUNED_ON = ["water_bottle_500ml", "jam_jar_halfpint", "soda_can_12oz", "food_can_soup", "drinking_glass",
            "pill_bottle_childproof", "apple", "light_bulb_a19"]

TUNE = {
    # palm contact height (m above the support) for an upright body
    "h_tall": 0.055, "h_min": 0.035, "h_max": 0.065, "short_height": 0.12, "short_frac": 0.75,
    "below_shoulder": 0.03, "h": None, "h_rule": "legacy",
    # the guarded approach
    "standoff": 0.02, "standoff_dir": "horizontal", "seek_mm_s": 25.0, "seek_extra": 0.025, "thumb_open_deg": 20.0,
    "approach_up": 0.0, "forearm_clear": 0.006, "thumb_guard": False, "tip_guard_N": None, "retries": 1,
    "az_offset": 0.0, "trunk": True, "aperture_extra": 0.0,
    # Reach: lead 8 cm, and the straight final approach stretched so its peak speed stays <= 0.15 m/s (the opt-in
    # Reach(approach_v_max)): drink_water's left wrap 9/9 palm grasps vs 4/8; bench tuned seeds 1-2: soda
    # 4/4 vs 2/4, jam jar 4/4 vs 3/4 (v1.1 -> v1.2)
    "reach_kw": {"lead": 0.08, "approach_v_max": 0.15},
    # contact thresholds of the seek / thumb guard = tip_frac x the tipping force, clipped to F_contact (N); the palm
    # press waits for two wrapped fingers below press_after_fingers_below_N of tipping force (None: WrapGrasp defaults)
    "tip_frac": None, "F_contact": [0.1, 1.0], "press_after_fingers_below_N": 3.0,
    # ... and the sliding force on the support, mu_support_est x m g (chosen 0.2: the sourced hard-object-on-table
    # friction is 0.2-0.45), the smaller of the two decides (None: tipping only)
    "mu_support_est": None,
    # stop the seek / the palm press once the object itself has moved this far (mm; WrapGrasp push_stop_mm; None off)
    "push_stop_mm": None,
    # closure / hold (finger / thumb efforts: the wrap shape's validated recipe, hand.WRAP_EFFORTS)
    "ratio": 2.0, "thumb_alpha": 1.0, "pull_in": None,
    "brace_alpha": None, "alpha_min": 0.0, "hold_kw": {}, "grasp_kw": {}, "move_alpha": None,
    "digit_floor_N": None,
    # the bench's carries (lift, hold, shake, turn): None = the protocol's own Carry; False / True = this family's
    # transport hook with Carry(obj_integrate=...) (False: no integral on the measured object pose while carrying)
    "carry_integrate": None,
    # the planned thumb inside the hand v3 envelope
    "thumb_window": {"thumb_mcp_flex": [-9.0, 35.0], "thumb_ip_flex": [-5.0, 45.0]}, "cmc_margin_deg": 8.0,
    # a short open container (a cup, a glass under ~10 cm): the index stays out of the opening (passenger)
    "passenger_index_below": 0.10,
    # the wrap shape: knuckle-line tilt (None = hand.py's default: 15 deg short / 20 deg tall) and extra shape options
    "tilt_deg": None, "shape_kw": {}, "scale_wrap": False,
    # the thumb pad's azimuth target from the palm contact (deg; None = -145, or wrap_azimuths() with scale_wrap);
    # the human-prior seeds (grasp/priors) use it (OakInk side wraps: median -114)
    "thumb_az": None,
    # applicability: diameters (m) a person wraps with the whole hand
    "d_min": 0.02, "d_max": 0.09,
    # chosen: a whole-hand wrap needs ~3 finger widths of body (hand v3 finger breadths ~17-20 mm); one-hand body wraps
    # up to ~1.2 kg (heavier containers have handles); the round body must start at the support (within base_tol)
    "h_body_min": 0.06, "mass_max": 1.2, "base_tol": 0.01,
}

# v2.0 "guarded" pipeline: these entries override the v1.3 values above; TUNE_SEEK below restores
# v1.3's for pipeline "seek"
TUNE.update({
    "pipeline": "guarded",
    # clearance preshape and approach (wide_shape; approach 40 deg from the palm normal toward the fingers = hand.py's)
    "approach_deg": 40.0, "wide_thumb": {"thumb_cmc_flex": -0.6, "thumb_mcp_flex": -0.4, "thumb_ip_flex": -0.5},
    "fingers_a": -1.0,
    # reach to a pre-grasp station station_m back along the approach; its straight-in starts approach_up higher
    "station_m": 0.03, "gap_m": 0.0, "approach_up": 0.02, "tip_guard_N": 0.3,
    # v2.2: the reach's tracking options (skills/reach.py): feasible "project" (an unreachable goal replaced by
    # the closest reachable pose, <= 40 mm) and track {homing_aw, ik_cont, cont_trunk} (no one-tick IK branch flips,
    # no homing windup); GuardedWrap resets the track options once grasped (guard_kw track_reset) because, left on the
    # arm driver, they made transport.Place time out (paired held-out 101-110: soup 1 -> 16 / 20, jam 16 -> 20, pill
    # 12 -> 14, water 19 -> 20, soda 18 -> 13 with 7 place timeouts, which track_reset removed on the tuned seeds)
    "reach_kw": {"lead": 0.06, "approach_v_max": 0.15, "standoff": 0.05, "feasible": "project",
                 "track": {"homing_aw": True, "ik_cont": 0.003, "cont_trunk": True}},
    # GuardedWrap: insertion speed, anticipatory closure distance, corrective sub-movements, contact threshold, closure
    "v_ins": 0.08, "close_at_mm": 6.0, "react_far_mm": 8.0, "max_react": 2, "eps_N": 0.08, "close_T": 0.6,
    "fingers_by": 0.5, "thumb_from": 0.0, "squeeze_from": 0.5, "thumb_squeeze_from": 0.75, "press_mm": 0.0,
    "guard_kw": {"track_reset": True},
    # hold: per-finger floor (N) and the anticipatory move brace (alpha floor while the carried track moves)
    "digit_floor_N": 1.0, "move_alpha": 0.5,
    # plan-time reachability: (azimuth offset deg, palm height change m) in order; the first reached within feas_err_m
    # (contact with the closed hand, station with the wide preshape; position error + 2 x keep-out intrusion) is used,
    # else the best; the palm stays h_top_margin below the top
    "feasible": True, "feas_cands": [[0, 0.0], [20, 0.0], [0, 0.01], [20, 0.01], [40, 0.0], [-20, 0.0], [20, 0.02],
                                     [40, 0.015], [0, 0.02]],
    "feas_err_m": 0.006, "h_top_margin": 0.02,
    # closed bodies at least this tall get the tall wrap plan (tilt 20, thumb above the palm); None = hand.py's rule
    # (it did not help the soup can and cost the jam jar on the bench: off)
    "tall_plan_min_h": None,
    # OPT-IN (None = off): contact height below the rim / top edge. True or a dict over CONTACT_FIX
    # (below): choose_feasible may slide the palm up only while the plan's highest digit contact stays rim_gap_m under
    # the top, and an unreachable plan is re-planned with a smaller wrist refine box (wrist_dpos) first
    "contact_fix": None,
})
TUNE_SEEK = {"approach_up": 0.0, "reach_kw": {"lead": 0.08, "approach_v_max": 0.15}, "tip_guard_N": None,
             "digit_floor_N": None, "move_alpha": None, "feasible": False}

# Arc lengths (m) from the palm contact (metacarpal heads) round the object to the long fingers' proximal phalanx
# middle, middle phalanx middle and distal pad, and to the thumb pad going the other way. Calibrated on the validated
# drink_water bottle plan (r 34 mm: 35 / 80 / 120 deg, thumb -145 deg at an effective radius r + 8 mm skin / capsule
# offset); every other size gets azimuth = arc / (r + 8 mm), so a thin handle is wrapped further round (the fingers
# overlap the thumb: small diameter) and a large jar less (large diameter).
SKIN_M = 0.008
ARC = {"pp": 0.025656, "mp": 0.058643, "tip": 0.087965, "thumb": 0.106291}     # = 35 / 80 / 120 / 145 deg x 42 mm


def wrap_azimuths(radius: float) -> dict:
    """Azimuth targets (deg from the palm contact) for a wrap of an object of `radius` (m)."""
    r_eff = float(radius) + SKIN_M
    az = {k: math.degrees(v / r_eff) for k, v in ARC.items()}
    return {"finger_az": (min(az["pp"], 80.0), min(az["mp"], 150.0), min(az["tip"], 200.0)),
            "thumb_az": -min(max(az["thumb"], 90.0), 200.0)}


# =====================================================================================================================
# geometry from the catalog entry
# =====================================================================================================================
def _ptype(p: dict) -> str:
    return str(p.get("primitive") or p.get("type") or "").lower()


def _axis_up(p: dict, tol_deg: float = 20.0) -> bool:
    q = p.get("quat")
    if not q:
        return True
    from hoigenbench.grasp.api import quat_mat
    z = quat_mat(q)[:, 2]
    return math.degrees(math.acos(min(1.0, abs(float(z[2]))))) <= tol_deg


def round_part(obj: dict) -> dict | None:
    """The part this family wraps: the largest graspable cylinder / capsule with its axis up, or sphere / ellipsoid.
    Returns {kind: cyl|sphere, radius, z0, z1, part} in the object frame (z up, origin at the support contact)."""
    rpf = obj.get("round_profile") or {}
    if rpf.get("points"):
        pts = [[float(z), float(r)] for z, r in rpf["points"]]
        r = max(r for _, r in pts)
        return {"kind": "cyl", "radius": r, "z0": min(z for z, _ in pts), "z1": max(z for z, _ in pts),
                "part": "round_profile"}
    best = None
    for p in obj.get("parts") or []:
        if p.get("graspable", True) is False:
            continue
        t = _ptype(p)
        sz = [float(x) for x in (p.get("size") or [])]
        pos = [float(x) for x in (p.get("pos") or [0, 0, 0])]
        if t in ("cylinder", "capsule") and len(sz) >= 2 and _axis_up(p):
            r, hl = sz[0], sz[1]
            ext = hl + (r if t == "capsule" else 0.0)
            cand = {"kind": "cyl", "radius": r, "z0": pos[2] - ext, "z1": pos[2] + ext, "part": p.get("name")}
            score = r * 2 * ext
        elif t == "sphere" and sz:
            r = sz[0]
            cand = {"kind": "sphere", "radius": r, "z0": pos[2] - r, "z1": pos[2] + r, "part": p.get("name")}
            score = r * r * 2
        elif t == "ellipsoid" and len(sz) >= 3:
            r = 0.5 * (sz[0] + sz[1])
            cand = {"kind": "sphere", "radius": r, "z0": pos[2] - sz[2], "z1": pos[2] + sz[2], "part": p.get("name")}
            score = r * r * 2
        else:
            continue
        if best is None or score > best[0]:
            best = (score, cand)
    return None if best is None else best[1]


def applicable(obj: dict, intent: str = "lift-hold-place") -> float:
    """0 .. 1 for what this planner can actually do: wrap an upright round body standing on its support.
    0 when: no round part; not upright; the round part does not start at the support (a neck or a vertical handle
    above the base: not implemented); its height < h_body_min (a whole-hand wrap needs about three finger widths;
    caps, lids, rings, dosing cups); diameter outside [d_min, d_max]; mass > mass_max (one-hand body wrap; heavier
    containers are lifted by a handle: the handle family); a sphere (no top / spread-finger shape yet); or the
    catalog's grasp list (how people grasp it, sourced) names none of this family's Feix types. 1.0 when the first
    listed grasp is one of them, 0.6 when a later one is. v2.1: 0 when the object has a side handle (a part with
    role "handle" that is not the wrapped part: the mug): the body wrap does not avoid it (held-out 0/10, the mug
    pushed 25-148 mm by the ring / little fingers); the handle family takes such objects by the handle."""
    rp = round_part(obj)
    if rp is None or rp["kind"] == "sphere":
        return 0.0
    pose = str((obj.get("support") or {}).get("pose", "upright")).lower()
    if pose not in ("upright", "", "none"):
        return 0.0
    if rp["z0"] > TUNE["base_tol"]:
        return 0.0
    if rp["z1"] - max(0.0, rp["z0"]) < TUNE["h_body_min"]:
        return 0.0
    d = 2.0 * rp["radius"]
    if not (TUNE["d_min"] <= d <= TUNE["d_max"]):
        return 0.0
    m = obj.get("mass")
    if m is not None and float(m) > TUNE["mass_max"]:
        return 0.0
    if TUNE.get("decline_side_handle", True) and any(
            str(p.get("role") or "").lower() == "handle" and p.get("name") != rp.get("part") for p in obj.get("parts") or []):
        return 0.0
    feix = [int(g.get("feix")) for g in (obj.get("grasps") or []) if g.get("feix") is not None]
    if not feix:
        return 0.7
    if feix[0] in GRASP_TYPES:
        return 1.0
    return 0.6 if any(f in GRASP_TYPES for f in feix) else 0.0


# =====================================================================================================================
# the steps
# =====================================================================================================================
def envelope_profile(obj: dict, step: float = 0.002) -> np.ndarray | None:
    """[[z, r], ...]: the largest radial extent about the object's z axis of ALL its parts (graspable or not: every part
    collides) at each height, from the catalog entry (object frame: z up, origin at the support contact). Axis-up
    cylinders / capsules, spheres, ellipsoids, boxes (their corners' radius); parts turned off the axis are bounded by
    their AABB. None when the entry has no parts."""
    from hoigenbench.grasp import api
    parts = obj.get("parts") or []
    if not parts:
        return None
    lo, hi = api.aabb(obj)
    z_top = float(hi[2])
    zs = np.arange(0.0, z_top + 1e-9, step)
    if zs[-1] < z_top - 1e-6:
        zs = np.append(zs, z_top)
    r = np.zeros_like(zs)
    for pt in parts:
        t = _ptype(pt)
        sz = [float(x) for x in (pt.get("size") or [])]
        pos = np.asarray(pt.get("pos") or [0, 0, 0], float)
        off = float(np.hypot(pos[0], pos[1]))
        if t in ("cylinder", "capsule") and _axis_up(pt, 1.0):
            rad, hl = sz[0], sz[1]
            inside = np.abs(zs - pos[2]) <= hl
            r = np.where(inside, np.maximum(r, off + rad), r)
            if t == "capsule":
                for zc in (pos[2] - hl, pos[2] + hl):
                    dz = np.abs(zs - zc)
                    cap = np.where(dz < rad, np.sqrt(np.maximum(rad * rad - dz * dz, 0.0)), 0.0)
                    r = np.maximum(r, np.where(cap > 0, off + cap, 0.0))
        elif t == "sphere":
            rad = sz[0]
            dz = np.abs(zs - pos[2])
            r = np.maximum(r, np.where(dz < rad, off + np.sqrt(np.maximum(rad * rad - dz * dz, 0.0)), 0.0))
        elif t == "ellipsoid" and len(sz) >= 3 and _axis_up(pt, 1.0):
            a_, c_ = max(sz[0], sz[1]), sz[2]
            dz = np.abs(zs - pos[2])
            r = np.maximum(r, np.where(dz < c_, off + a_ * np.sqrt(np.maximum(1.0 - (dz / c_) ** 2, 0.0)), 0.0))
        else:                                       # boxes and turned parts: their corners
            c = api.part_corners(pt)
            zlo, zhi = float(c[:, 2].min()), float(c[:, 2].max())
            rc = float(np.max(np.hypot(c[:, 0], c[:, 1])))
            r = np.where((zs >= zlo) & (zs <= zhi), np.maximum(r, rc), r)
    # seams between stacked parts (a float gap of one step) take their neighbours' radius
    rp_ = np.concatenate([[r[0]], r, [r[-1]]])
    gap = r <= 1e-9
    r = np.where(gap, np.maximum(rp_[:-2], rp_[2:]), r)
    keep = [0]
    for i in range(1, len(zs) - 1):
        if abs(r[i] - r[i - 1]) > 1e-5 or abs(r[i + 1] - r[i]) > 1e-5:
            keep.append(i)
    keep.append(len(zs) - 1)
    return np.column_stack([zs[keep], r[keep]])


def tip_force(mass: float, r_base: float, h: float) -> float:
    """N: the horizontal push at height h that tips an upright body of base radius r_base about its far bottom edge
    (m g r_base / h). The contact thresholds of the approach are a fraction of it: a 50 g pill bottle tips at ~0.25 N,
    a 0.38 kg can at ~2.3 N (WrapGrasp's fixed 1 N palm threshold tipped the light ones)."""
    return 9.81 * float(mass) * float(r_base) / max(float(h), 1e-3)


def _plan_geometry(obj: dict, name: str, ctx, T: dict) -> dict:
    """Radius profile, height and palm height for the live object: the scene model's profile (task builders publish
    radius / height / profile), else the catalog part."""
    o = ctx.scene.obj(name)
    rp = round_part(obj) if obj else None
    kind = rp["kind"] if rp else "cyl"
    extra = o.extra or {}
    prof = np.asarray(o.profile, float) if getattr(o, "profile", None) is not None and len(o.profile) >= 2 else None
    height = float(o.height)
    if kind == "sphere":
        R = float(rp["radius"])
        h = float(rp["z0"] + R) if rp["z0"] > -1e-6 else R
        prof = np.array([[0.0, R], [2.0 * R, R]])
        return {"kind": kind, "profile": prof, "height": 2.0 * R, "h": h, "radius": R, "open": False}
    # a catalog-built object (grasp_object) or one the scene model only knows from its XML: the catalog parts' outer
    # envelope (a jar's wider lid, a bottle's cap); task builders (drink_water's cup / bottle) publish their own profile
    use_env = bool(obj) and (extra.get("kind") == "grasp_object" or o.source != "constants")
    env = envelope_profile(obj) if use_env else None
    rpf = (obj or {}).get("round_profile") or {}
    if use_env and rpf.get("points"):
        # the catalog's planner-only description of a round body whose walls are rings of boxes (glass, mug, ...)
        env = np.asarray(rpf["points"], float)
        is_open_rp = bool(rpf.get("open_top"))
    else:
        is_open_rp = None
    if env is not None and len(env) >= 2 and T.get("envelope", True):
        prof, height = env, float(env[-1, 0])
    elif prof is None and rp is not None:
        prof = np.array([[0.0, rp["radius"]], [rp["z1"], rp["radius"]]])
        height = float(rp["z1"])
    is_open = ("interior_profile" in extra and "neck_radius" not in extra) if is_open_rp is None else is_open_rp
    sh = extra.get("shoulder_z")
    if T.get("h_rule") == "legacy":
        h = float(min(0.05, 0.6 * height))           # the legacy adapter's rule (bottle_wrap_lift spec)
    elif height < T["short_height"]:
        h = float(np.clip(T["short_frac"] * height, T["h_min"], T["h_max"]))
    else:
        h = float(T["h_tall"])
    if sh:
        h = min(h, float(sh) - T["below_shoulder"])
    if T.get("h") is not None:
        h = float(T["h"])
    r = float(np.interp(h, prof[:, 0], prof[:, 1]))
    return {"kind": kind, "profile": prof, "height": height, "h": h, "radius": r, "open": is_open}


def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    """TUNE['pipeline']: 'guarded' (v2.0, default) or 'seek' (v1.3)."""
    pipe = str({**TUNE, **(tune or {})}.get("pipeline", "guarded"))
    if pipe == "top":
        return grasp_steps_top(obj, name, side, ctx, tune)
    if pipe == "seek":
        return grasp_steps_seek(obj, name, side, ctx, tune)
    return grasp_steps_guarded(obj, name, side, ctx, tune)


def grasp_steps_seek(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    """v1.3: one wrist goal 2 cm short horizontally + WrapGrasp's force-gated seek (TUNE_SEEK restores its defaults)."""
    from hoigenbench.grasp import api
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import Reach
    T = {**TUNE, **TUNE_SEEK, **(tune or {})}
    g = _plan_geometry(obj or {}, name, ctx, T)
    o = ctx.scene.obj(name)
    az = wrap_azimuths(g["radius"])
    fingers = ("index", "middle", "ring", "little")
    if g["open"] and g["height"] < T["passenger_index_below"]:
        fingers = ("middle", "ring", "little")
    plan_kw = {"finger_az": tuple(round(x, 2) for x in az["finger_az"]),
               "thumb_window": {k: tuple(v) for k, v in (T["thumb_window"] or {}).items()},
               "cmc_margin_deg": float(T["cmc_margin_deg"])} if T["scale_wrap"] else {}
    if not T["scale_wrap"]:
        az = {"finger_az": (35.0, 80.0, 120.0), "thumb_az": -145.0}
    if T.get("thumb_az") is not None:
        az = dict(az, thumb_az=float(T["thumb_az"]))
    shape = ctx.hands[side].shape("wrap", radius=g["radius"], profile=g["profile"].tolist(), height=g["height"],
                                  h=g["h"], thumb="body", thumb_az=round(az["thumb_az"], 2), fingers=fingers,
                                  plan_kw=plan_kw, **({"tilt_deg": float(T["tilt_deg"])} if T["tilt_deg"] is not None else {}),
                                  **dict(T["shape_kw"] or {}))
    h = g["h"]
    standoff = float(T["standoff"])
    size = 2.0 * g["radius"]
    S = side
    # the palm faces the shoulder (the side the hand comes from), from the live shoulder position (obs link_pos)
    links = list(ctx.info["link_names"])
    sh_link = "RightArm" if S == "R" else "LeftArm"
    if sh_link in links:
        shape.shoulder = np.asarray(ctx.obs["link_pos"][links.index(sh_link)], float).copy()
    # hand.py's wrap default turns the palm 45 deg from the shoulder direction (+45 R / -45 L); az_offset adds to it,
    # mirrored for the left hand
    sgn = 1.0 if S == "R" else -1.0
    shape.shoulder_az_offset = sgn * (45.0 + float(T["az_offset"]))
    horizontal = T["standoff_dir"] == "horizontal"

    def goal(c):
        """ONE wrist goal from the object's live pose: the palm contact at (h, the shoulder-facing azimuth), backed off
        `standoff` m (horizontally, or along the approach direction)."""
        ob = c.scene.obj(name)
        P0 = shape.wrist_for(ob, region=(h, None))
        if not standoff:
            return P0
        d = shape.approach_dir(P0.R)
        if horizontal:
            d = np.array([d[0], d[1], 0.0])
            d = d / max(float(np.linalg.norm(d)), 1e-9)
        return Pose(P0.p - standoff * d, P0.R, dict(P0.meta or {}, standoff=standoff))
    n_retry = int(T["retries"])
    fail_kw = {"on_fail": Retry(f"{S}_reach", max=n_retry)} if n_retry > 0 else {}
    reach = Reach(S, goal=goal, shape=shape, size=size + float(T["aperture_extra"]), trunk=bool(T["trunk"]), obj=name,
                  thumb_open_deg=float(T["thumb_open_deg"]), approach_up=float(T["approach_up"]),
                  forearm_clear=float(T["forearm_clear"]),
                  tip_guard_N=(float(T["tip_guard_N"]) if T["tip_guard_N"] else None), **dict(T["reach_kw"] or {}))
    mass = float(obj.get("mass")) if obj and obj.get("mass") else float(o.mass)
    # contact thresholds from the tipping force (light objects: a fraction of a newton), the palm press only once two
    # long fingers wrap
    F_tip = tip_force(mass, float(g["profile"][0, 1]), h)
    if T.get("mu_support_est"):
        F_tip = min(F_tip, float(T["mu_support_est"]) * 9.81 * mass)
    gk = {}
    if T["tip_frac"]:
        f_c = float(np.clip(T["tip_frac"] * F_tip, T["F_contact"][0], T["F_contact"][1]))
        gk.update(palm_min_N=f_c, thumb_guard_N=f_c)
        if F_tip < T["press_after_fingers_below_N"]:
            gk["press_after"] = "fingers"
    if T.get("push_stop_mm") is not None:
        gk["push_stop_mm"] = float(T["push_stop_mm"])
    gk.update(dict(T["grasp_kw"] or {}))
    grasp = WrapGrasp(S, name, shape, seek_mm_s=float(T["seek_mm_s"]), seek_max=standoff + float(T["seek_extra"]),
                      thumb_guard=bool(T["thumb_guard"]), **({"seek_dir": "horizontal"} if horizontal and standoff else {}),
                      **gk)
    hold = Hold(S, name, shape, mass_kg=mass, ratio=float(T["ratio"]), thumb_alpha=float(T["thumb_alpha"]),
                pull_in=(dict(T["pull_in"]) if T["pull_in"] else None), brace_alpha=T["brace_alpha"],
                alpha_min=float(T["alpha_min"]),
                **({"move_alpha": float(T["move_alpha"])} if T["move_alpha"] is not None else {}),
                **({"digit_floor_N": float(T["digit_floor_N"])} if T.get("digit_floor_N") is not None else {}),
                **dict(T["hold_kw"] or {}))
    steps = [
        Step(f"{S}_reach", reach, lane=S, **fail_kw),
        Step(f"{S}_grasp", grasp, lane=S, after=f"{S}_reach", overlap_s=0.15, **fail_kw),
        Step(f"{S}_hold", hold, lane=f"{S}_hand", after=f"{S}_grasp", until=api.hold_until(name)),
    ]

    transport = None
    if T.get("carry_integrate") is not None:
        from hoigenbench.grasp import protocol as _proto
        from hoigenbench.skills.transport import Carry

        def transport(n, goal, *, after, T_=None, hold_T=0.0, **kw):
            Tm = kw.get("T", T_)
            return Step(n, Carry(S, name, goal=goal, T=Tm, hold_T=hold_T, tol_m=_proto.TOL_M, tol_deg=_proto.TOL_DEG,
                                 obj_integrate=(T["carry_integrate"] if isinstance(T["carry_integrate"], str)
                                                else bool(T["carry_integrate"]))), lane=S, after=after)

    place = None
    if T.get("carry_integrate") == "slip":
        from hoigenbench.skills.transport import Place

        def place(n, spot_xy, yaw_deg, *, after):
            # the bench's default place (protocol.place_steps) with the slip-gated object integral
            return [Step(n, Place(S, name, spot_xy=[float(spot_xy[0]), float(spot_xy[1])], trunk=False,
                                  obj_integrate="slip"), lane=S, after=after, overlap_s=0.2)]

    def release(after: str):
        return [Step(f"{S}_release", Release(S, name, shape), lane=S, after=after, when=api.step_over(f"{S}_hold"))]
    gtype = 11 if g["kind"] == "sphere" else (2 if size < 0.035 else (1 if size > 0.07 else 3))
    meta = {"kind": g["kind"], "h": round(h, 4), "radius": round(g["radius"], 4), "height": round(g["height"], 4),
            "fingers": list(fingers), "finger_az": [round(x, 1) for x in az["finger_az"]],
            "thumb_az": round(az["thumb_az"], 1), "standoff": standoff, "F_tip_N": round(F_tip, 3),
            "grasp_kw": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in gk.items()},
            "profile": [[round(float(z), 4), round(float(r), 4)] for z, r in g["profile"]][:40],
            "thumb_ok_planned": shape.thumb_ok(shape.q_closed)[0]}
    return api.GraspSteps(steps, f"{S}_hold", release, grasp_type=gtype, shape=shape, meta=meta, transport=transport, place=place)


# =====================================================================================================================
# v2.0: the guarded pipeline
# =====================================================================================================================
def measured_reach_class():
    """skills.reach.Reach that records, from 0.3 s before its straight final approach on, the largest distance between
    the measured and the planned wrist and the largest per-tick IK residual (blackboard 'reach_diag_<side>'; GuardedWrap
    copies it into its events). Behaviour is the Reach's."""
    from hoigenbench.skills.reach import ArmDriver, Reach, hand_link, link_pose

    class MeasuredReach(Reach):
        def step(self, ctx):
            st = super().step(ctx)
            drv = ArmDriver.of(ctx, self.side)
            if drv.ik is not None and drv.track is not None and ctx.t >= getattr(self, "t_app", 1e9) - 0.3:
                pm, _ = link_pose(ctx, hand_link(self.side))
                pd, _ = drv.track.at(ctx.t)
                self.max_dev = max(getattr(self, "max_dev", 0.0), float(np.linalg.norm(pm - pd)))
                self.max_ik = max(getattr(self, "max_ik", 0.0), float(drv.ik.pos_err_m))
                ctx.blackboard[f"reach_diag_{self.side}"] = {"max_dev_mm": round(1e3 * self.max_dev, 1),
                                                            "max_ik_mm": round(1e3 * self.max_ik, 1)}
            return st
    return MeasuredReach


# The from-above rim grasp, TUNE pipeline "top" (opt-in). A can standing in a walled tote cannot
# be wrapped from the side (the forearm meets the near wall: 55-69 mm short with exact walls); a person
# takes it from above with the fingertips and thumb round the top rim (Feix 12 precision disk / 27 quadpod). The
# planner and skills are the precision family's (vertical descent beside the object, contact-gated closure, per-digit
# force loop), with the pads TOP_TUNE["h_from_top"] under the object's top (precision tune h_from_top) and every digit
# a grip channel. top_kw = further precision TUNE overrides.
TOP_TUNE = {
    "gtype": 12,               # precision disk: thumb + 4 fingers round the rim (27 = quadpod)
    "h_from_top": 0.008,       # m, pad contact under the top (chosen; pad_solve's own pick-from-above default is 6 mm)
    "all_digits": True,
    "rim_follow": 1.0,         # ring (+ little) next to the middle finger round the rim (precision.rim_follow)
    "pre_top_m": 0.04,         # m: the open fingertips arrive this far over the top before the vertical descent
    # grip: per-digit goal ratio x m|g+a| / (n mu) (skills.pinch.PinchGrip); ratio = grip_load x mu puts the SUMMED
    # normal force at grip_load x the load (K.grip_load band 4.5-6.2, docs/AUTHORING.md 7.4)
    "grip_load": 5.0,
    "trunk": True,
}


def grasp_steps_top(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    """TUNE pipeline "top": the precision family's pinch from above with the pads near the top rim."""
    from hoigenbench.grasp.families import precision as P
    T = {**TUNE, **(tune or {})}
    pt = {**P.TUNE, **TOP_TUNE, **dict(T.get("top_kw") or {})}
    gl = pt.pop("grip_load", None)
    if gl is not None:
        pt["grip_kw"] = {"ratio": float(gl) * float(pt.get("mu", 0.8)), **dict(pt.get("grip_kw") or {})}
    gs = P.grasp_steps_v05(obj, name, side, ctx, pt)
    gs.meta = dict(gs.meta or {}, pipeline="top", top_tune={k: pt[k] for k in ("gtype", "h_from_top", "all_digits")},
                   grip_kw=pt.get("grip_kw"))
    return gs


def choose_feasible(ctx, side: str, shape, ob, name: str, h0: float, g: dict, T: dict):
    """(azimuth offset deg, palm height change m, report): the first T['feas_cands'] candidate whose contact pose (closed
    hand) and pre-grasp station (wide preshape) a plan-time IK solve (kin.reachable from the current posture, trunk
    allowed, the reach's keep-outs) reaches within feas_err_m (position error + 2 x keep-out intrusion), else the
    candidate with the smallest error. Policy-side: the private kinematic model and the scene model. Event
    'feasibility'."""
    from hoigenbench.skills.kin import Pose
    from hoigenbench.skills.reach import keep_outs, trim_under
    kin = ctx.kin
    sgn = 1.0 if side == "R" else -1.0
    ko = trim_under(ctx, keep_outs(ctx, side, exclude=(name,), forearm_clear=float(T["forearm_clear"])), name)
    off0 = shape.shoulder_az_offset
    h_cap = g["height"] - float(T["h_top_margin"])
    q_now = np.asarray(ctx.obs["targets"], float)
    rows, best = [], None
    errs_f_of = {}                      # the same error at the returned posture (IKSolution.pos_err_true_m)
    for az_o, dh in T["feas_cands"]:
        hh = min(h0 + float(dh), h_cap)
        shape.shoulder_az_offset = off0 + sgn * float(az_o)
        P0 = shape.wrist_for(ob, region=(hh, None))
        d = shape.approach_dir(P0.R)
        errs, errs_f = [], []
        for s_, q in ((0.0, shape.at(1.0)), (float(T["station_m"]), shape.at(0.0))):
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(q_now)
            try:
                sol = kin.reachable(side, Pose(P0.p - s_ * d, P0.R), trunk=True, keep_out=ko, hand_q=q)
                errs.append(float(sol.pos_err_m) + 2.0 * float(sol.keepout_violation_m))
                errs_f.append(float(sol.pos_err_true_m) + 2.0 * float(sol.keepout_violation_m))
            except Exception:                                   # noqa: BLE001
                errs.append(9.0)
                errs_f.append(9.0)
            if errs[-1] > float(T["feas_err_m"]):
                break
        e = max(errs)
        errs_f_of[(float(az_o), hh - h0)] = max(errs_f)
        rows.append([float(az_o), round(hh - h0, 4), round(1e3 * e, 1)])
        if best is None or e < best[0]:
            best = (e, float(az_o), hh - h0)
        if e <= float(T["feas_err_m"]):
            break
    kin.sync(ctx.obs["mj_qpos"])
    shape.shoulder_az_offset = off0
    rep = {"chosen": [best[1], round(best[2], 4)], "err_mm": round(1e3 * best[0], 1), "tried": rows,
           "err_final_mm": round(1e3 * errs_f_of.get((best[1], best[2]), best[0]), 1)}
    ctx.mark(skill="power", side=side, event="feasibility", obj=name, **rep)
    return best[1], best[2], rep


# 2026-12-02: contact height below the rim, OPT-IN via TUNE["contact_fix"] (True or a dict over these).
# Measured (grasp bench, drinking_glass, seeds 131-150, default v2.2): thumb and middle contacts at 76-80 mm of the
# 80 mm glass. Cause, plan time: the wrap plan's wrist refine (grasp_wrap.plan_wrap, +-25 mm box) slides the hand
# link down to ~23 mm over the table for EVERY palm height h (palm site 32 mm); that pose is unreachable (forearm on
# the table keep-out, IK 16-65 mm off), so choose_feasible slides the whole plan +12 mm (h_top_margin only caps the
# PALM 2 cm under the top) and the reach's feasible "project" lifts the station another 13-17 mm.
# rim_gap_m: the highest planned digit contact (thumb pad, finger pads / phalanges of the plan report) after the
# slide stays this far under the top: CHOSEN 10 mm = about half a fingertip pad's length (distal pad ~15-20 mm), so the
# whole pad lies on the wall below the rim edge; people place the digits of a lift around the object's centre of
# mass (Lukos, Ansuini & Santello 2007, J Neurosci 27:3894, qualitative), not at the rim.
# wrist_dpos: when the plan's contact pose (or station) is unreachable (err > feas_err_m), re-plan with these smaller
# wrist refine boxes (m) in order and keep the first reachable one (else the smallest error): glass s151, box 10 mm,
# h 52 mm: thumb 58 / middle 52 mm, IK 2-3 mm (default plan: 20-24 mm).
CONTACT_FIX = {"rim_gap_m": 0.010, "wrist_dpos": [0.010, 0.005]}


def planned_top_z(shape):
    """The highest planned digit contact (m above the object's base) of a wrap shape's plan report: the thumb pad and
    the wrapping fingers' pad / middle / proximal sites (the thumb's no-touch proximal site excluded); None if none."""
    rep = getattr(shape, "plan_report", None) or {}
    zs = [float(v["z_mm"]) for k, v in rep.items() if isinstance(v, dict) and "z_mm" in v and k != "thumb_pp"
          and k.endswith(("_tip", "_mp", "_pp"))]
    return 1e-3 * max(zs) if zs else None


def contact_fix(ctx, side: str, base_kw: dict, base, shape, ob, name: str, h0: float, g: dict, T: dict):
    """(base, shape, azimuth offset deg, palm slide m, report): choose_feasible with the palm slide capped so the plan's
    highest digit contact stays rim_gap_m under the top, first on the family's own plan, then (only while unreachable)
    on plans re-solved with smaller wrist refine boxes. Policy-side (plan report, private kinematic model). Event
    'contact_fix'."""
    cf = dict(CONTACT_FIX, **(T["contact_fix"] if isinstance(T["contact_fix"], dict) else {}))
    gap = float(cf["rim_gap_m"])
    best = None
    for dp in [None] + [float(x) for x in (cf.get("wrist_dpos") or [])]:
        if dp is None:
            b, s = base, shape
        else:
            b = ctx.hands[side].shape("wrap", **dict(base_kw, plan_kw=dict(base_kw.get("plan_kw") or {}, wrist_dpos=dp)))
            b.shoulder, b.shoulder_az_offset = base.shoulder, base.shoulder_az_offset
            s = wide_shape(b, approach_deg=float(T["approach_deg"]), thumb=dict(T["wide_thumb"] or {}),
                           fingers_open=True, fingers_a=float(T["fingers_a"]))
            s.shoulder, s.shoulder_az_offset = base.shoulder, base.shoulder_az_offset
        top = planned_top_z(b)
        Tc = dict(T)
        if top is not None:          # palm cap: h0 + dh <= height - margin  <=>  top + dh <= height - gap
            Tc["h_top_margin"] = max(float(T["h_top_margin"]), top - float(b.options["h"]) + gap)
        az_o, dh, rep = choose_feasible(ctx, side, s, ob, name, h0, g, Tc)
        row = {"wrist_dpos": dp, "chosen": rep["chosen"], "err_mm": rep["err_mm"],
               "top_mm": None if top is None else round(1e3 * (top + dh), 1)}
        if best is None or rep["err_mm"] < best[0]["err_mm"]:
            best = (row, b, s, az_o, dh, rep)
        if rep["err_mm"] <= 1e3 * float(T["feas_err_m"]):
            break
    row, b, s, az_o, dh, rep = best
    top = row["top_mm"]
    out = dict(rep, contact_fix=dict(row, rim_gap_mm=None if top is None else round(1e3 * g["height"] - top, 1)))
    ctx.mark(skill="power", side=side, event="contact_fix", obj=name, **out["contact_fix"])
    return b, s, az_o, dh, out


def grasp_steps_guarded(obj: dict, name: str, side: str, ctx, tune: dict | None = None):
    """v2.0 (module docstring): clearance preshape, reachability choice, reach to a pre-grasp station, GuardedWrap,
    Hold with per-finger floors and the move brace."""
    from hoigenbench.grasp import api
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.grasp import GuardedWrap, Hold, Release
    from hoigenbench.skills.kin import Pose
    T = {**TUNE, **(tune or {})}
    g = _plan_geometry(obj or {}, name, ctx, T)
    o = ctx.scene.obj(name)
    fingers = ("index", "middle", "ring", "little")
    if g["open"] and g["height"] < T["passenger_index_below"]:
        fingers = ("middle", "ring", "little")
    thumb_az = float(T["thumb_az"]) if T.get("thumb_az") is not None else -145.0
    skw = dict(T["shape_kw"] or {})
    tilt = T["tilt_deg"]
    if (not g["open"]) and T.get("tall_plan_min_h") and float(T["tall_plan_min_h"]) <= g["height"] < 0.12:
        tilt = 20.0 if tilt is None else tilt
        skw.setdefault("thumb_z", (round(g["h"] + 0.005, 4), round(min(g["h"] + 0.065, g["height"] - 0.012), 4)))
    base_kw = dict(radius=g["radius"], profile=g["profile"].tolist(), height=g["height"],
                   h=g["h"], thumb="body", thumb_az=round(thumb_az, 2), fingers=fingers,
                   **({"tilt_deg": float(tilt)} if tilt is not None else {}), **skw)
    base = ctx.hands[side].shape("wrap", **base_kw)
    S = side
    links = list(ctx.info["link_names"])
    sh_link = "RightArm" if S == "R" else "LeftArm"
    if sh_link in links:
        base.shoulder = np.asarray(ctx.obs["link_pos"][links.index(sh_link)], float).copy()
    sgn = 1.0 if S == "R" else -1.0
    base.shoulder_az_offset = sgn * (45.0 + float(T["az_offset"]))
    shape = wide_shape(base, approach_deg=float(T["approach_deg"]), thumb=dict(T["wide_thumb"] or {}),
                       fingers_open=True, fingers_a=float(T["fingers_a"]))
    shape.shoulder, shape.shoulder_az_offset = base.shoulder, base.shoulder_az_offset
    h = g["h"]
    feas = None
    try:                                   # standing body: the standing adapter chooses its own (tilted) reachable goal
        from hoigenbench.skills.standing import is_standing
        standing = bool(is_standing(ctx))
    except Exception:                      # noqa: BLE001  (a workspace without skills/standing.py)
        standing = False
    if T.get("feasible") and not standing and T.get("contact_fix"):          # G10b opt-in (CONTACT_FIX)
        base, shape, az_o, dh, feas = contact_fix(ctx, S, base_kw, base, shape, o, name, h, g, T)
        shape.shoulder_az_offset = sgn * (45.0 + float(T["az_offset"]) + az_o)
        h = h + dh
    elif T.get("feasible") and not standing:
        az_o, dh, feas = choose_feasible(ctx, S, shape, o, name, h, g, T)
        shape.shoulder_az_offset = sgn * (45.0 + float(T["az_offset"]) + az_o)
        h = h + dh
    size = 2.0 * g["radius"]

    def contact0(c):
        """The hand-link pose at contact from the LIVE object pose (backed off gap_m along the approach)."""
        P0 = shape.wrist_for(c.scene.obj(name), region=(h, None))
        if T["gap_m"]:
            return Pose(P0.p - float(T["gap_m"]) * shape.approach_dir(P0.R), P0.R, dict(P0.meta or {}))
        return P0

    def station(c):
        P0 = contact0(c)
        d = shape.approach_dir(P0.R)
        return Pose(P0.p - float(T["station_m"]) * d, P0.R, dict(P0.meta or {}, station=float(T["station_m"])))

    def contact(c):
        """GuardedWrap's target: contact0; when a standing adapter (skills.standing) has tilted the reach's goal, that
        (tilted) station advanced station_m along its own approach direction, so the insertion continues the adapted
        reach (v2.1; seated: contact0, unchanged)."""
        if getattr(reach, "st_tilt", 0.0):
            G = reach._goal(c)
            return Pose(np.asarray(G.p, float) + float(T["station_m"]) * shape.approach_dir(G.R), np.asarray(G.R, float),
                        dict(getattr(G, "meta", None) or {}))
        return contact0(c)

    n_retry = int(T["retries"])
    fail_kw = {"on_fail": Retry(f"{S}_reach", max=n_retry)} if n_retry > 0 else {}
    Reach = measured_reach_class()
    reach = Reach(S, goal=station, shape=shape, size=size + float(T["aperture_extra"]), trunk=bool(T["trunk"]), obj=name,
                  thumb_open_deg=0.0, approach_up=float(T["approach_up"]), forearm_clear=float(T["forearm_clear"]),
                  **({"tip_guard_N": float(T["tip_guard_N"])} if T.get("tip_guard_N") else {}),
                  **dict(T["reach_kw"] or {}))
    mass = float(obj.get("mass")) if obj and obj.get("mass") else float(o.mass)
    grasp = GuardedWrap(S, name, shape, contact, v_ins=float(T["v_ins"]), close_at_mm=float(T["close_at_mm"]),
                        react_far_mm=float(T["react_far_mm"]), max_react=int(T["max_react"]), eps_N=float(T["eps_N"]),
                        close_T=float(T["close_T"]), fingers_by=float(T["fingers_by"]), thumb_from=float(T["thumb_from"]),
                        squeeze_from=float(T["squeeze_from"]), thumb_squeeze_from=float(T["thumb_squeeze_from"]),
                        press_mm=float(T["press_mm"]), **dict(T["guard_kw"] or {}))
    hold = Hold(S, name, shape, mass_kg=mass, ratio=float(T["ratio"]), thumb_alpha=float(T["thumb_alpha"]),
                pull_in=(dict(T["pull_in"]) if T["pull_in"] else None), brace_alpha=T["brace_alpha"],
                alpha_min=float(T["alpha_min"]),
                **({"move_alpha": float(T["move_alpha"])} if T.get("move_alpha") is not None else {}),
                **({"digit_floor_N": float(T["digit_floor_N"])} if T.get("digit_floor_N") is not None else {}),
                **dict(T["hold_kw"] or {}))
    steps = [
        Step(f"{S}_reach", reach, lane=S, **fail_kw),
        Step(f"{S}_grasp", grasp, lane=S, after=f"{S}_reach", overlap_s=0.15, **fail_kw),
        Step(f"{S}_hold", hold, lane=f"{S}_hand", after=f"{S}_grasp", until=api.hold_until(name)),
    ]

    def release(after: str):
        return [Step(f"{S}_release", Release(S, name, shape), lane=S, after=after, when=api.step_over(f"{S}_hold"))]
    gtype = 2 if size < 0.035 else (1 if size > 0.07 else 3)
    meta = {"pipeline": "guarded", "standing": standing, "kind": g["kind"], "h": round(h, 4), "radius": round(g["radius"], 4),
            "height": round(g["height"], 4), "fingers": list(fingers), "approach_deg": float(T["approach_deg"]),
            "station_m": float(T["station_m"]), "feasible": feas,
            "profile": [[round(float(z), 4), round(float(r), 4)] for z, r in g["profile"]][:40],
            "thumb_ok_planned": base.thumb_ok(base.q_closed)[0]}
    return api.GraspSteps(steps, f"{S}_hold", release, grasp_type=gtype, shape=shape, meta=meta)


# =====================================================================================================================
# GuardedReach: the target object as a keep-out for the digits while the open hand comes in
# =====================================================================================================================
def guarded_reach_class():
    """skills.reach.Reach with the TARGET object (normally excluded from the reach's keep-outs, since the hand must
    touch it) added back as a capsule keep-out for the hand and fingers during the transport (margin `guard_m`), and for
    the fingers only (margin `guard_approach_m`) through the final straight-in: the per-tick IK then keeps the opened
    thumb and the fingertips off the object instead of sweeping into it. Measured on drink_water's shifted starts
    every bottle / cup topple of the reach was a digit TIP (thumb tip 2-17 N, index / middle / pinky tips)
    striking the target while the wrist was still 11-19 cm from it, with the planned C-sweep clearance of the thumb tip
    only ~1-3 cm. The guard ends with the step (the grasp that follows needs the contacts). A subclass in this module
    (reach.py is shared): build it with the same arguments as Reach plus guard_m / guard_approach_m."""
    from hoigenbench.skills.kin import KeepOut
    from hoigenbench.skills.reach import ArmDriver, Reach

    class GuardedReach(Reach):
        name = "reach"

        def __init__(self, *a, guard_m: float = 0.010, guard_approach_m: float | None = 0.004, **kw):
            super().__init__(*a, **kw)
            self.guard_m, self.guard_approach_m = guard_m, guard_approach_m

        def _guard(self, ctx, groups, margin):
            obj = getattr(self, "target_obj", None) or self.obj
            if not obj:
                return None
            o = ctx.scene.obj(obj)
            r = float(np.max(o.profile[:, 1])) if len(o.profile) else 0.03
            return KeepOut("capsule", (np.asarray(o.base, float).copy(), np.asarray(o.top, float).copy(), r),
                           tuple(groups), float(margin), "target_guard")

        def _set_guard(self, ctx, ko):
            drv = ArmDriver.of(ctx, self.side)
            base = [k for k in (drv.keep_out or []) if getattr(k, "name", "") != "target_guard"]
            drv.keep_out = base + ([ko] if ko is not None else [])

        def start(self, ctx):
            super().start(ctx)
            self.guard_phase = "transport"
            self._set_guard(ctx, self._guard(ctx, ("hand", "fingers"), self.guard_m))
            ctx.mark(skill=self.name, side=self.side, event="target_guard", phase="transport", m=self.guard_m)

        def step(self, ctx):
            if self.guard_phase == "transport" and ctx.t >= getattr(self, "t_app", 1e9):
                self.guard_phase = "approach"
                ko = (self._guard(ctx, ("fingers",), self.guard_approach_m) if self.guard_approach_m is not None
                      else None)
                self._set_guard(ctx, ko)
                ctx.mark(skill=self.name, side=self.side, event="target_guard", phase="approach",
                         m=self.guard_approach_m)
            return super().step(ctx)

        def stop(self, ctx):
            self._set_guard(ctx, None)
            self.guard_phase = "off"
            sup = getattr(super(), "stop", None)
            if sup is not None:
                sup(ctx)

    return GuardedReach


# =====================================================================================================================
# Wide approach preshape + approach angle chosen by the digits' swept clearance (drink_water C2)
# =====================================================================================================================
THUMB_WIDE = {"thumb_cmc_flex": -0.6, "thumb_mcp_flex": -0.4, "thumb_ip_flex": -0.5}   # rad offsets from the preshape
#   (clipped by HandShape._clip to 6 deg inside the stops: CMC flexion to its radial stop, MCP / IP slightly
#   extended: a person opens the thumb wide and straight to pass round a bottle)
SWEPT_BODIES = ("Thumb2", "Thumb3", "Index3", "Index4", "Middle3", "Middle4", "Ring3", "Ring4", "Pinky3", "Pinky4")
CAPSULE_R = 0.008                  # m, the finger capsules' radius (hand v3: 7-9 mm), subtracted from the clearance


def wide_shape(shape, approach_deg: float | None = None, thumb: dict | None = None, fingers_open: bool = True,
               fingers_a: float = -1.0):
    """A copy of a wrap HandShape whose approach posture (q_pre = q_open, i.e. the reach's transport aperture and
    preshape and WrapGrasp's closure start) is WIDE: the long fingers at the shape's open posture (MCP / curl at 30 %
    of the preshape) and the thumb opened by `thumb` (rad offsets per joint suffix, default THUMB_WIDE); optionally a
    different straight-in direction (approach_deg from the palm normal toward the fingers; hand.py default 40). The
    closed / squeezed postures, the efforts and the grasp pose are the original's."""
    import copy as _copy
    w = _copy.copy(shape)
    side = shape.side
    th = THUMB_WIDE if thumb is None else thumb
    # fingers at the shape's aperture fingers_a in [-1, 0] (-1 = its open posture, 0 = the preshape)
    q = dict(shape.at(float(fingers_a)) if fingers_open else shape.q_pre)
    for k in list(q):
        if "thumb" in k:
            q[k] = shape.q_pre[k]
    for suf, off in th.items():
        k = f"{side}_{suf}"
        if k in q:
            q[k] = q[k] + float(off)
    q = shape._clip(q)
    w.q_pre, w.q_open = dict(q), dict(q)
    w.options = dict(shape.options)
    if approach_deg is not None:
        import math as _m
        f_local = np.array([-1.0, 0.0, 0.0]) if side == "R" else np.array([1.0, 0.0, 0.0])
        ad = _m.radians(float(approach_deg))
        v = _m.cos(ad) * np.array([0.0, 0.0, -1.0]) + _m.sin(ad) * f_local
        w.approach_dir_local = v / np.linalg.norm(v)
        w.options["approach_deg"] = float(approach_deg)
    w.options["wide"] = {"thumb": {k: float(v) for k, v in th.items()}, "fingers_open": bool(fingers_open),
                         "fingers_a": float(fingers_a)}
    return w


def swept_clearance(ctx, side: str, shape, goal, obj: str, s_range=(0.02, 0.13), n: int = 23,
                    approach_up: float = 0.015, up_over: float = 0.09) -> dict:
    """Clearance (m) of the digits' middle / distal phalanges and fingertips (minus the capsule radius) to the
    object's measured envelope (radius profile about its live axis) along the reach's straight-in: the wrist at
    goal.p - s d + approach_up min(1, s / up_over) z for s in s_range, the hand at the shape's approach posture
    (at(0)). Policy-side: the private kinematic model and the scene model only. Returns {min, thumb, fingers,
    worst: (point, s)}."""
    from hoigenbench.skills.reach import hand_link
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    kin.set_commanded(shape.at(0.0))
    if hasattr(kin, "_fk"):
        kin._fk()
    S = "Left" if side == "L" else "Right"
    b = kin.m.body(hand_link(side)).id
    p_h, R_h = kin.d.xpos[b].copy(), kin.d.xmat[b].reshape(3, 3).copy()
    names = [f"{S}Hand{x}" for x in SWEPT_BODIES]
    pts = [kin.d.xpos[kin.m.body(nm).id].copy() for nm in names] + list(kin.fingertips(side))
    names += ["tip_thumb", "tip_index", "tip_middle", "tip_ring", "tip_little"]
    loc = (np.asarray(pts) - p_h) @ R_h
    kin.sync(ctx.obs["mj_qpos"])                       # leave the private model as found
    kin.set_commanded(ctx.cmd.targets)
    o = ctx.scene.obj(obj)
    prof = np.asarray(o.profile, float)
    Ro, base = np.asarray(o.R, float), np.asarray(o.base, float)
    d = shape.approach_dir(goal.R)
    worst, wpt = 9.0, None
    th_min, fi_min = 9.0, 9.0
    for s in np.linspace(s_range[0], s_range[1], n):
        p = np.asarray(goal.p, float) - s * d + np.array([0.0, 0.0, approach_up * min(1.0, s / up_over)])
        X = p + loc @ np.asarray(goal.R, float).T
        rel = (X - base) @ Ro
        for i, (x, y, z) in enumerate(rel):
            if z < -0.005 or z > prof[-1, 0] + 0.005:
                continue
            c = math.hypot(x, y) - float(np.interp(z, prof[:, 0], prof[:, 1])) - CAPSULE_R
            if "humb" in names[i]:
                th_min = min(th_min, c)
            else:
                fi_min = min(fi_min, c)
            if c < worst:
                worst, wpt = c, (names[i].replace(f"{S}Hand", ""), round(float(s), 3))
    return {"min": float(worst), "thumb": float(th_min), "fingers": float(fi_min), "worst": wpt}


def choose_wide_shape(ctx, side: str, shape, goal_fn, obj: str, approach_degs=(15.0, 30.0, 40.0),
                      thumb: dict | None = None, s_range=(0.02, 0.13), approach_up: float = 0.015,
                      fingers_open: bool = True, fingers_a: float = -1.0) -> tuple:
    """(shape, report): the wide approach preshape with the straight-in angle whose digits keep the largest swept
    clearance to the object's measured pose (ties -> the larger angle, hand.py's design). Logged as event
    'wide_preshape'."""
    goal = goal_fn(ctx)
    rows = []
    for ad in approach_degs:
        w = wide_shape(shape, approach_deg=ad, thumb=thumb, fingers_open=fingers_open, fingers_a=fingers_a)
        c = swept_clearance(ctx, side, w, goal, obj, s_range=s_range, approach_up=approach_up)
        rows.append((round(c["min"], 4), float(ad), w, c))
    base = swept_clearance(ctx, side, shape, goal, obj, s_range=s_range, approach_up=approach_up)
    best = max(rows, key=lambda r: (r[0], r[1]))
    rep = {"chosen_deg": best[1], "clear_mm": round(1e3 * best[0], 1), "worst": best[3]["worst"],
           "thumb_mm": round(1e3 * best[3]["thumb"], 1), "fingers_mm": round(1e3 * best[3]["fingers"], 1),
           "by_deg": {r[1]: round(1e3 * r[0], 1) for r in rows},
           "original_mm": round(1e3 * base["min"], 1), "original_worst": base["worst"]}
    ctx.mark(skill="power", side=side, event="wide_preshape", obj=obj, **rep)
    return best[2], rep
