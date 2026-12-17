"""`threaded_bottle`: a hollow plastic water bottle, its screw cap on a kinematic thread, and the granular water inside.

One builder, three logged things: the object `bottle` (frame = base centre, z up), the object `cap` (frame = centre of
the cap's underside, z up) and the particle entity `water` (CONTRACT.md sections 4-5).

Geometry (defaults; a 500 ml water bottle on a 28 mm PCO-1881-like finish: thread diameter 27.4 mm, bore 21.8 mm,
cf. the 400-series container finish tables):
  * body: a 16-sided ring of 1.5 mm boxes, radius 34 mm, up to `shoulder_z`, on a base plate and five petaloid feet
    (spheres, so the bottle stands on 5 contacts instead of rocking on one cylinder contact);
  * shoulder: three conical rings of boxes from the body to the neck;
  * neck (child body `<name>_neck`): a ring of boxes, bore = `mouth_radius`, open at `mouth_z`;
  * cap (free body): a 16-box skirt, a top disc, and an 8-box inner lip that rests on the thread start.

The thread (decided design, CONTRACT.md section 5). A follower body hangs from the bottle on a hinge + slide about/along
the bottle axis, coupled by a joint equality slide = pitch/(2 pi) * hinge (the follower's frame is at h_seat when
hinge = 0), hinge range [0, phi_eng]. While ENGAGED the free cap is welded to the follower (weld equality on), so the
cap can only move along the helix; the hinge's frictionloss (higher near the seat: breakaway) and damping (running
torque) are what the fingers must overcome, and the hinge's lower limit is the seat (no over-tightening). Cap-neck
geometry never collides directly (body pair excluded); instead, cap-only collision proxies on the neck (a solid neck
cylinder and the thread envelope, `contype=0`, explicit <pair>s with the cap's geoms) are *parked* far away while
engaged and moved into place while disengaged (model.geom_pos is a runtime field; explicit pairs skip the broadphase).
  * engaged and the follower reaches phi_eng - 0.5 deg -> weld off, proxies in place: the cap is free, sits on the
    thread start (h = h_free - 0.3 mm) and lifts off; the follower waits at phi_eng.
  * disengaged, cap on the neck (tilt <= 10 deg, axis offset <= 2 mm, h_free - 2 mm <= h <= h_free + 1 mm) and turned
    clockwise by >= 8 deg there (the thread "catches") -> follower set to hinge = phi_eng - that angle (so h ~ h_free -
    0.07 mm and seating takes ~382 deg more) with the cap's angular velocity; the weld's relpose is set to the cap's
    actual pose relative to the follower (no snap) and eased to coaxial over 0.25 s; proxies parked; weld on.
Stiffness: the weld/helix/limit impedances are chosen so a seated cap moves <= 0.2 mm under a 10 N fingertip push and
the thread converges under the CG solver that the particle fill requires (see THREAD_SOLIMP, HELIX_SOLIMP and the
cap's inertia floor). Prop geoms use stiff contacts (solref 0.004, solmix 10) so 3-25 g parts don't sink into fingers.
Firm pinches (50-77 N tripod, soft pads) and blows: the hand never meets the thin shells. The cap's hand collider is
a solid 16-sided prism (`<cap>_core_*`), the neck's a support ring under the cap plus a solid neck cylinder that is
live only while the cap is off; the shells meet the water only (top disc) or nothing (skirt, lip). While engaged the
cap meets no bottle geometry at all (bitmasks switched by the hook, never a state write), so a squeeze or a knock that
shifts it within its weld cannot jam it; the weld pulls it back. The hook writes joint state only at the two thread
events (follower set at engagement and at release), never per step.
The engagement is logged as a (bottle, cap) contact of max(1 N, |weld force|) (Hook.constraint_contacts) and as
extra/<cap>_thread_{engaged,angle,h}.

Options (off by default; evidence results/objects/bottle_v2/):
  * neck_version 2 (NECK_V2): the free cap's colliders get lead-ins. The neck proxy is a convex mesh with a 45 deg
    chamfer on its top outer edge, the skirt has an inner chamfer at its bottom, and the rib (lip) is a ring of 24
    capsules raised 1.5 mm above the skirt's bottom, so the skirt centres a cap arriving up to ~3.5 mm off and the
    rib then needs <= 1.7 mm. The thread start (thread proxy) is a wide cylinder that meets only the rib, without
    friction, so a cap pressed at 0.3-10 N while turning cannot sink past it. The hook, its window (2 mm, 10 deg,
    h in [-2, +1] mm, 8 deg CW), the engaged thread and every torque are unchanged.
  * smooth_walls: one smooth convex collider per surface for skin contact: the body and shoulder as one hull mesh,
    the cap's 16-flat core as one mesh; the box shells hold the water only.
  * neck_version 3 (NECK_V3): v2's geometry with a
    catch that needs what a real cap needs. v2's free cap set down on the mouth screwed itself on within 0.6-2.4 s with
    no hand: its thread start was frictionless, the cap-neck pairs had friction 0.6 along one contact tangent and 0.005
    along the other (a pair takes 5 friction values; v1/v2 wrote 3), and the hook counted any CW drift. v3: isotropic
    PP-on-PET friction on the cap-neck pairs and on the thread start (NECK_V3 "neck_friction", "thread_friction"), and
    a CW turn counts toward the catch only while the rib presses on the thread start with at least "catch_press_N"
    (a light axial press; the cap's weight is 0.03 N), with the cap aligned (offset <= "catch_offset_mm", tilt <=
    "catch_tilt_deg"). Engaged thread, torques, rest height, obs and rubric signals are v2's.
  * thread_coast_stop: an engaged cap that nothing drives (no contact on its colliders, no applied wrench) stops at once
    instead of coasting on the thread hinge's 3e-4 kg m^2 armature (a numerical aid ~460x a real cap's inertia).
  * cap_knurl N: the cap's skin
    collider is a knurl instead of the 16 flats: a core cylinder 0.4 mm under the cap radius and N vertical rib boxes
    (60 or 120 on real 28 mm PCO 1881 closures) whose faces lie on the cap radius, ending 1.5 mm from the cap's top and
    bottom. Geometry only. On the skin friction rig it changes the torque a pad gets as much as the flats do (1.0-2x the
    pad's own friction, depending on where the pad sits), so it is kept as an option, not proposed as a default.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import (f, fv, profile_volume, quat_conj, quat_mul, quat_to_mat, quat_z, revolution_vertices,
                    ring_of_boxes, twist_angle_z, wrap_pi)
from . import particles as P

DEFAULTS: dict[str, Any] = {
    # body
    "body_radius": 0.034, "body_height": 0.150, "wall": 0.0015, "n_sides": 16,
    "shoulder_height": 0.030,
    # neck (28 mm finish): thread envelope radius, neck wall outer radius, bore
    "neck_radius": 0.0137, "neck_wall_radius": 0.0125, "mouth_radius": 0.0109,
    "neck_exposed": 0.004,            # neck visible between the shoulder and the seated cap's skirt
    # cap
    "cap_radius": 0.0152, "cap_height": 0.016, "cap_top": 0.0015, "cap_skirt": 0.001, "cap_lip_radius": 0.0131,
    "cap_lip_height": 0.0015,
    # thread
    "phi_eng_deg": 390.0, "pitch_mm": 3.2,
    "breakaway_torque": 0.12,         # N m, static friction of the thread at the seat (first `breakaway_deg`)
    "breakaway_deg": 20.0,
    "running_torque": 0.06,           # N m, thread friction elsewhere
    "thread_damping": 0.002,          # N m s/rad
    "engaged": True,
    # neck/cap geometry version of the free cap's colliders. 1 = the original
    # proxies (default, unchanged). 2 = lead-ins and a jam-free thread start (NECK_V2 below; its numbers can be
    # overridden here by the same keys). Only the cap-only proxies and the cap's shell geoms differ: the engaged
    # thread, the hand colliders, masses, friction torques and the ThreadHook's catch window are the same. 3 = v2's
    # geometry and a catch that needs alignment, a light axial press and a CW turn (NECK_V3 below; its keys can be
    # overridden here too).
    "neck_version": 1,
    # smooth skin colliders (off = the original ring-of-boxes colliders): the hand,
    # the table and the cup meet one smooth geom per surface (body: a cylinder; shoulder: one convex mesh; cap: one
    # convex 16-flat prism) instead of unions of boxes whose seams caught fingertip pads (impact peaks of 315-704 N at
    # dt 2 ms); the box shells keep holding the water.
    "smooth_walls": False,
    # thread coast stop (off = as before): the engaged
    # thread's hinge carries 3e-4 kg m^2 of armature (a numerical aid: the helix equality's conditioning), ~460x a real
    # cap's 6.5e-7, so a cap knocked or let go at speed coasts like a flywheel (175 deg in 0.15 s after one knock by a
    # passing finger; coast angle I w^2 / (2 tau): ~150 deg at 33 rad/s against 0.06-0.12 N m, ~0.3 deg for a
    # real cap). On: while engaged, a cap that nothing drives (no contact on its colliders, no applied wrench in the
    # last step) stops: the hook zeroes the thread's hinge / slide velocity, which is what friction does to a cap of
    # real inertia within one step (0.5 ms at 33 rad/s).
    "thread_coast_stop": False,
    # knurled cap (0 = off,
    # the 16-flat core as before): the cap's skin collider becomes `cap_knurl` vertical ribs (boxes, outer face at
    # cap_radius, `knurl_depth` deep, `knurl_width` = this fraction of the pitch wide) on a core cylinder of radius
    # cap_radius - knurl_depth, as a real 28 mm PCO 1881 closure's knurl (60 knurls: Bericap DS SUS 28/16 "60KN"; 120:
    # SACMI CSD-6 / XTRA-LOK 1881, ALPLA). Geometry only: friction, masses, the thread and every hook are unchanged.
    # Depth 0.4 mm and width 0.5 pitch are design values (no published knurl drawing found).
    "cap_knurl": 0, "knurl_depth": 0.0004, "knurl_width": 0.5,
    # masses (kg)
    # The shell is 200 g although a real empty 500 ml bottle is ~25 g: a 25 g rigid shell squeezed by a power grasp
    # (200-500 N over ~25 pad contacts) leaves the CG solver unconverged and explodes (bottle at km/s; reproduced
    # with and without water; 100 g holds up to ~60 % grip, 200 g at full effort). To keep the FULL bottle's weight
    # real (25 g + the water), the particles carry the rest: (real_bottle_mass + water - bottle_mass) / N each
    # (0.086 g instead of the 0.28 g of water they stand for; their volume, v_p, is unchanged).
    "bottle_mass": 0.2, "real_bottle_mass": 0.025, "cap_mass": 0.003, "cap_inertia_min": 1.0e-5,
    # fill
    "fill_count": 900, "particle_radius": 0.0035, "v_p": None,   # None -> calibrated value for the radius
    "particle_friction": None,
    # no-water dev mode (tools/simulate.py --no-water): no particles; their total mass is added to the shell as a
    # rigid load at the settled fill's centre of mass (grasp and lift feel the same weight; nothing sloshes or pours)
    "fill_as_mass": False,
    # names
    "cap_name": "cap", "fill_name": "water",
    # rendering
    "rgba_bottle": (0.72, 0.86, 1.0, 0.22), "rgba_cap": (0.10, 0.32, 0.85, 1.0),
}

# Settled volume per particle (m^3), radius -> v_p, such that count * v_p is the volume a settled bed occupies in the
# cup it is poured into (the rubric turns it into a fill height). Measured with particles.calibrate_v_p_in in the
# default cup (random poured-like start, surface = half-bulk-packing interface): 2.84e-7 / 2.79e-7 / 2.75e-7 at
# 46 / 78 / 100 % fill. (Bulk value in a wide cylinder, particles.calibrate_v_p: 2.6e-7 at r = 3.5 mm, 3.9e-7 at 4 mm;
# the cup's walls loosen the packing from 0.69 to ~0.64.)
V_P_CALIBRATED = {0.0035: 2.8e-7}

PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
# The cap's collision core: impedance 0.98 at first touch (0.95 lets a light pad pinch creep ~20 % behind the fingers;
# 0.99 chatters on the 3 g cap) rising to 0.998 over 2 mm, so a 50-77 N pinch sinks ~1-2 mm instead of the ~0.6 mm per
# 10 N of the props' 0.95-0.99. solmix 10: the cap's parameters govern the fingers'/pads' contacts.
CORE_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.98 0.998 0.002" solmix="10"'
# Collision bitmasks (contype bits): 1 = default geoms (hands, pads, table, floor, furniture), 2 = water, 4 = bottle,
# 8 = cup. Hands, the table and the cup only ever meet SOLID colliders of the bottle and cap (thin shells meet the
# water only): a ring of 1.5 mm boxes squeezed by a power grasp or a pinch (5+ contacts per finger, pads) exploded.
#   bottle colliders (body prism, shoulder hull, feet, neck ring, neck core)  contype 4 / conaffinity 1|8
#   cup colliders (cup.py)                                                    contype 8 / conaffinity 1|4
#   cap core while free / engaged colliders while engaged                    contype 0 / 1|4|8 and 1|8
#   thin shells (bottle and cup walls, base, cap top disc)                   contype 0 / 2
#   water (particles.py)                                                     contype 2 / 1|2
BOTTLE_BITS = 'contype="4" conaffinity="9"'
SHELL_BITS = 'contype="0" conaffinity="2"'
AFF_CAP_FREE, AFF_CAP_ENGAGED, AFF_NECK_CORE = 13, 9, 9

KNURL_END = 0.0015            # cap_knurl: the ribs end this far above the cap's underside and below its top (m)

THREAD_SOLREF = "0.004 1"
# The weld only glues the free (logged, visible) cap to the follower while engaged: fingers act on `<cap>_engaged`, a
# rigid child of the follower, so the weld carries the cap's 3 g alone (sag ~10 um) and a soft, quickly converging
# impedance is right (a near-hard 0.998 lagged up to 0.3 mm behind the follower when the hand kept CG at its cap).
THREAD_SOLIMP = "0.95 0.99 0.001"
LIMIT_SOLIMP = "0.99 0.999 0.001"
# MuJoCo regularizes a joint equality with the UNSCALED inverse weights of both joints (diagApprox ~ 1/m_slide +
# 1/I_hinge ~ 3300) although the helix row's true A is ~1/m_slide ~ 2 (the hinge enters scaled by pitch/2pi ~ 5e-4),
# so at imp 0.998 the helix itself would sag 0.66 mm under a 10 N push. imp = 0.9999 makes it ~0.05 mm and is still
# well conditioned (true A / R ~ 6).
HELIX_SOLIMP = "0.9999 0.9999 0.001"

# Neck v2 (bottle param neck_version: 2). Lengths in m. The finish is the task's
# 28 mm one (thread crest T/2 = neck_radius 13.7 mm, root E/2 = neck_wall_radius 12.5 mm, bore 10.9 mm; PCO 1881:
# T 27.40 mm, bore 21.74 mm, WO2016019321A1). What v2 adds, each a stand-in for a feature of a real neck finish/closure:
#   neck_chamfer   45 deg lead-in on the outer top edge of the neck proxy (the finish's rounded top edge; a radius on
#                  a real finish, a chamfer here because with the pair's friction 0.6 only slopes steeper than 31 deg
#                  cam a pressed cap, and a 1.2 mm round has ~0.6 mm of such slope). Size unverified.
#   skirt_chamfer  45 deg inner chamfer at the bottom of the cap's skirt (the tamper band's lead-in). Unverified.
#   lip_raise      the cap's thread rib ("lip") sits this far above the cap's underside, as a real rib sits above the
#                  tamper band, so the skirt (inner radius 14.2 mm, 1.7 mm clear of the neck) meets the neck first
#                  and centres a cap that arrives up to ~3.5 mm off; the rib then needs only <= 1.7 mm of centring.
#   lip_inner_radius, lip_tube, lip_segments
#                  the rib as a ring of horizontal capsules (rounded, as a real rib's flanks are): inner radius 12.8 mm
#                  = E/2 + 0.3 mm (radial play 0.3 mm), resting on the thread crest (r 13.7 mm) with its centre line
#                  inside the crest, so a pressed cap can sink only by ~0.8 mm of contact penetration before the
#                  contact normal can turn radial (v1: an 8-box lip overlapping the 13.7 mm ledge by 0.6 mm across
#                  its flats and ~0 at its corners jammed at a 1-2 N push while turning).
NECK_V2: dict[str, float] = {"neck_chamfer": 0.0012, "skirt_chamfer": 0.0006, "lip_raise": 0.0015,
                             "lip_inner_radius": 0.0130, "lip_tube": 0.0005, "lip_segments": 24}
NECK_V2_SEGMENTS = 32          # facets of the neck proxy's solid of revolution (a convex mesh)
LEDGE_V2_R, LEDGE_V2_H = 0.016, 0.006   # neck v2's thread proxy (rib-only support): radius, height

# Neck v3 (bottle param neck_version: 3): v2's geometry,
# and the thread catches only as a real one does.
#   neck_friction    the cap-neck pairs (skirt / chamfer / rib / top on the neck proxy): PP on PET, isotropic. v1/v2's
#                    pairs wrote friction="0.6 0.005 0.0001", which a <pair> reads as tangent1 0.6, tangent2 0.005: an
#                    anisotropic contact, nearly frictionless along one arbitrary tangent.
#   thread_friction  the rib on the thread start (v2: frictionless). The contact itself stays frictionless (with contact
#                    friction a pressed, turning cap fell through the thread start: MuJoCo's soft cone lifts a sliding
#                    contact); instead the ThreadHook puts a dry-friction torque
#                    thread_friction x (the rib's load on the thread start) x (the rib's radius) on the free cap's spin
#                    about its own axis (its free joint's z dof, frictionloss), only while the rib bears on the thread
#                    start and the thread is not engaged. 0.2: closure-thread static friction 0.17-0.19 on a 28 mm PP
#                    closure (Pisuchpen 2000, MSc thesis, Michigan State Univ.). A
#                    resting cap no longer spins by itself.
#   catch_press_N    a CW turn on the thread start counts toward the 8 deg catch only while the rib presses on the thread
#                    start with at least this force (low-pass 10 ms). The cap's own weight (0.03 N) cannot catch; a hand
#                    that presses lightly (10 g-force and up; ThreadSeat presses 1-2 N) and turns can. 0.1 N (3.4x the
#                    cap's weight) is a design value, not a measurement: no data found on the press a real thread start
#                    needs (physically any net downward force lets the starts drop together once aligned; the margin
#                    over the weight keeps a resting or knocked cap from counting).
#   catch_offset_mm  the cap's axis within this of the neck's (v2: 2 mm, which lets a cap perched on the chamfer count);
#                    the rib's radial play on the neck is 0.5 mm.
#   catch_tilt_deg   tilt limit (v2: 10).
NECK_V3: dict[str, float] = {"neck_friction": 0.2, "thread_friction": 0.2, "catch_press_N": 0.1,
                             "catch_offset_mm": 1.0, "catch_tilt_deg": 6.0}


# ---- dimensions --------------------------------------------------------------------------------------------------

def bottle_dims(params: dict) -> dict:
    p = {**DEFAULTS, **(params or {})}
    if "fill_radius" in p and p["fill_radius"]:
        p["particle_radius"] = p["fill_radius"]
    R, t = float(p["body_radius"]), float(p["wall"])
    d: dict[str, Any] = {"p": p, "R": R, "t": t, "n": int(p["n_sides"])}
    d["z_floor"] = 0.004                        # interior bottom (top of the base plate)
    d["shoulder_z"] = float(p["body_height"])
    d["r_in"] = R - t
    d["bore"] = float(p["mouth_radius"])
    d["neck_out"] = float(p["neck_wall_radius"])
    d["thread_r"] = float(p["neck_radius"])
    d["z_neck"] = d["shoulder_z"] + float(p["shoulder_height"])      # inner surface reaches the bore here
    d["R_cap"] = float(p["cap_radius"])
    d["cap_h"] = float(p["cap_height"])
    d["cap_top"] = float(p["cap_top"])
    d["skirt_in"] = d["R_cap"] - float(p["cap_skirt"])
    d["lip_in"] = float(p["cap_lip_radius"])
    d["lip_h"] = float(p["cap_lip_height"])
    d["h_seat"] = d["z_neck"] + float(p["neck_exposed"])
    d["mouth_z"] = d["h_seat"] + d["cap_h"] - d["cap_top"] - 0.0002   # 0.2 mm under the seated cap's top
    d["phi_eng"] = math.radians(float(p["phi_eng_deg"]))
    d["pitch"] = float(p["pitch_mm"]) / 1000.0
    d["dh"] = d["pitch"] * d["phi_eng"] / (2 * math.pi)
    d["h_free"] = d["h_seat"] + d["dh"]
    d["z_thread_top"] = d["h_free"] - 0.0003        # the free cap's lip rests here (0.3 mm below h_free)
    d["neck_version"] = int(p.get("neck_version") or 1)
    if d["neck_version"] not in (1, 2, 3):
        raise ValueError(f"threaded_bottle: neck_version {p.get('neck_version')!r} (choices: 1, 2, 3)")
    d["lip_raise"] = 0.0
    if d["neck_version"] == 3:                  # v2's geometry + the v3 catch (NECK_V3)
        d["v3"] = {k: float(p[k]) if p.get(k) is not None else float(v) for k, v in NECK_V3.items()}
    if d["neck_version"] >= 2:
        v2 = {k: float(p[k]) if p.get(k) is not None else float(v) for k, v in NECK_V2.items()}
        v2["lip_segments"] = int(v2["lip_segments"])
        d["v2"] = v2
        d["lip_in"] = v2["lip_inner_radius"]
        d["lip_raise"] = v2["lip_raise"]
        # the rib (lip_raise above the cap's underside) rests on the thread crest's top, the cap at h_free - 0.3 mm
        d["z_thread_top"] = d["h_free"] - 0.0003 + d["lip_raise"]
    d["cap_rest_z"] = d["z_thread_top"] - d["lip_raise"]   # the free cap's frame height when resting on the thread
    d["smooth"] = bool(p.get("smooth_walls"))
    d["knurl"] = int(p.get("cap_knurl") or 0)
    if d["knurl"]:
        if d["knurl"] < 8 or not 0.0 < float(p["knurl_depth"]) < float(p["cap_skirt"]) \
                or not 0.05 <= float(p["knurl_width"]) <= 0.95:
            raise ValueError(f"threaded_bottle: cap_knurl {d['knurl']} / knurl_depth {p['knurl_depth']} / knurl_width "
                             f"{p['knurl_width']} out of range (>= 8 ribs, depth < the skirt, width 0.05-0.95 pitch)")
        d["knurl_depth"], d["knurl_width"] = float(p["knurl_depth"]), float(p["knurl_width"])
    d["height"] = d["h_seat"] + d["cap_h"]          # capped height
    # shoulder: inner surface from (r_in, shoulder_z) to (bore, z_neck); a rounded cone
    zs, zn, ri, rb = d["shoulder_z"], d["z_neck"], d["r_in"], d["bore"]
    hS = zn - zs
    d["shoulder_pts"] = [(ri, zs), (ri - 0.12 * (ri - rb), zs + 0.27 * hS), (rb + 0.45 * (ri - rb), zs + 0.62 * hS),
                         (rb, zn)]
    prof = [[d["z_floor"], ri]] + [[z, r] for r, z in d["shoulder_pts"]] + [[d["mouth_z"], rb]]
    d["interior_profile"] = [[round(z, 6), round(r, 6)] for z, r in prof]
    d["V_interior"] = profile_volume(d["interior_profile"])
    # fill
    d["N"] = int(p["fill_count"])
    d["r_p"] = float(p["particle_radius"])
    d["v_p"] = float(p["v_p"]) if p.get("v_p") else V_P_CALIBRATED.get(round(d["r_p"], 6),
                                                                      4 / 3 * math.pi * d["r_p"] ** 3 / 0.59)
    water = P.PARTICLE_DEFAULTS["density_water"] * d["N"] * d["v_p"]
    extra_shell = float(p["bottle_mass"]) - float(p["real_bottle_mass"])
    d["m_p"] = max(0.0, water - extra_shell) / d["N"] if d["N"] > 0 else 0.0
    return d


# ---- MJCF pieces ---------------------------------------------------------------------------------------------------

def _bottle_main_geoms(name: str, d: dict) -> list[str]:
    """Geoms of the bottle's main body (bottle frame). The visible shell (walls, shoulder rings, base plate) holds the
    water and meets nothing else (SHELL_BITS). Hands, pads, the table, the cup and a free cap meet solid colliders
    (BOTTLE_BITS): the 16-sided prism of the body's outer faces (`<name>_body_*`, union of 8 boxes spanning opposite
    flats, below shoulder_z) and the five feet; at the shoulder the shell itself meets the hand too, backed by
    inscribed cylinders. An engaged cap's colliders do not meet the bottle (bit 4) at all."""
    R, t, n = d["R"], d["t"], d["n"]
    gc = f'{PROP_CONTACT} rgba="{fv(d["p"]["rgba_bottle"][:3])} 0.3" group="3" mass="0" {BOTTLE_BITS}'
    gs = f'{PROP_CONTACT} rgba="{fv(d["p"]["rgba_bottle"])}" group="0" {SHELL_BITS}'
    g = []
    g.append(f'<geom name="{name}_base" type="cylinder" size="{f(R - 0.0004)} 0.00125" pos="0 0 0.00275" {gs}/>')
    for i in range(5):
        a = 2 * math.pi * i / 5
        g.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.0025" '
                 f'pos="{fv((0.026 * math.cos(a), 0.026 * math.sin(a), 0.0025))}" {PROP_CONTACT} '
                 f'rgba="{fv(d["p"]["rgba_bottle"])}" group="0" {BOTTLE_BITS}/>')
    g += ring_of_boxes(f"{name}_wall", (d["r_in"], 0.0015), (d["r_in"], d["shoulder_z"]), t, n, gs, extend=0.0)
    if d["smooth"]:
        # smooth_walls: the shoulder's shell holds the water only; the hand, the table and the cup meet ONE convex
        # mesh of the bottle's outer surface, body and shoulder (`<name>_body_0`, 64 facets; the shoulder profile has
        # a slight inflection, so the hull stands <= 1.3 mm proud of the shell at 60 % of the shoulder's height),
        # hidden, inside the visible shell + 3 mm
        pts = d["shoulder_pts"]
        for k in range(len(pts) - 1):
            g += ring_of_boxes(f"{name}_shoulder{k}", pts[k], pts[k + 1], t, n, gs, extend=0.0012)
        g.append(f'<geom name="{name}_body_0" type="mesh" mesh="{name}_body_mesh" {gc}/>')
        return g
    # the shoulder (rarely gripped): its shell meets the hand as well as the water, with inscribed solid cylinders
    # behind it as backstops (no mesh assets, so fixtures that only copy the worldbody still compile)
    gsh = f'{PROP_CONTACT} rgba="{fv(d["p"]["rgba_bottle"])}" group="0" contype="4" conaffinity="11"'
    pts = d["shoulder_pts"]
    for k in range(len(pts) - 1):
        g += ring_of_boxes(f"{name}_shoulder{k}", pts[k], pts[k + 1], t, n, gsh, extend=0.0012)
        (ra, za), (rb, zb) = pts[k], pts[k + 1]
        r_bs = min(ra, rb) + 0.5 * t
        g.append(f'<geom name="{name}_shoulder_back{k}" type="cylinder" size="{f(r_bs)} {f((zb - za) / 2)}" '
                 f'pos="0 0 {f((za + zb) / 2)}" {gc}/>')
    # solid colliders
    z0, z1 = 0.0015, d["shoulder_z"]
    hw = R * math.tan(math.pi / n)
    for k in range(n // 2):
        g.append(f'<geom name="{name}_body_{k}" type="box" size="{f(R)} {f(hw)} {f((z1 - z0) / 2)}" '
                 f'pos="0 0 {f((z0 + z1) / 2)}" euler="0 0 {f(2 * math.pi * k / n)}" {gc}/>')
    return g


def _smooth_assets(name: str, d: dict) -> str:
    """smooth_walls' mesh assets: the bottle's outer surface (body of radius R from the base plate up, then the
    shoulder's inner profile offset outward by the wall along each segment's normal; 64 facets) and the cap's 16-flat
    collision prism."""
    t = d["t"]
    pts = [(d["r_in"], d["shoulder_z"] - 0.0005)] + list(d["shoulder_pts"])
    lines = []
    for (ra, za), (rb, zb) in zip(pts[:-1], pts[1:]):
        L = math.hypot(rb - ra, zb - za)
        ur, uz = (rb - ra) / L, (zb - za) / L
        nr, nz = uz, -ur                                  # outward normal (as ring_of_boxes)
        lines.append(((ra + nr * t, za + nz * t), (ur, uz)))
    outer = [lines[0][0]]
    for (p0, u0), (p1, u1) in zip(lines[:-1], lines[1:]):
        # intersection of the two offset lines p0 + s u0 and p1 + w u1
        den = u0[0] * u1[1] - u0[1] * u1[0]
        s = ((p1[0] - p0[0]) * u1[1] - (p1[1] - p0[1]) * u1[0]) / den
        outer.append((p0[0] + s * u0[0], p0[1] + s * u0[1]))
    (pl, ul) = lines[-1]
    zn = pts[-1][1]
    outer.append((pl[0] + (zn - pl[1]) / ul[1] * ul[0], zn))   # last offset line at the neck's height
    rings = [(d["R"], 0.0015)] + [(r, z) for r, z in outer]
    sh = f'<mesh name="{name}_body_mesh" vertex="{fv(revolution_vertices(rings, 64))}"/>'
    cap = d["p"]["cap_name"]
    core = f'<mesh name="{cap}_core_mesh" vertex="{fv(revolution_vertices([(d["R_cap"], 0.0), (d["R_cap"], d["cap_h"])], d["n"]))}"/>'
    return sh + core


def _neck_geoms(name: str, d: dict) -> list[str]:
    """The neck: a hollow ring of boxes that holds the water (bitmask: particles only), plus solid colliders for
    everything else (fingers, pads, table), so a squeezing fingertip cannot sink through the 1.6 mm wall:
      * `<name>_neck_ring`: a support ring (as on a real PCO-1881 neck) from the shoulder to just under the seated
        cap's rim, flush with the cap: a fingertip sliding under the cap meets an open corner, not the wedge between
        the cap's rim and the shoulder that jammed fingertips at kN;
      * `<name>_neck_core`: the neck's outer cylinder above the ring, collidable only while the cap is off (the hook
        switches its conaffinity): with the cap on, the cap's own solid core shields the neck, and a fingertip pressed
        into the cap must not find a static cylinder 1.7-2.7 mm behind the cap's surface.
    Same bitmasks as the cap's core/shell; the neck/cap body pair is excluded."""
    ga = f'{PROP_CONTACT} rgba="{fv(d["p"]["rgba_bottle"])}" group="0" {SHELL_BITS}'
    wall = d["neck_out"] - d["bore"]
    z0, z1 = d["z_neck"] - 0.0015, d["mouth_z"]
    zr0, zr1 = d["z_neck"] - 0.0035, d["h_seat"] - 0.0002
    ring = (f'<geom name="{name}_neck_ring" type="cylinder" size="{f(d["R_cap"])} {f((zr1 - zr0) / 2)}" '
            f'pos="0 0 {f((zr0 + zr1) / 2)}" {PROP_CONTACT} {BOTTLE_BITS} group="0" mass="0" '
            f'rgba="{fv(d["p"]["rgba_bottle"][:3])} 0.6"/>')
    aff = 0 if d["p"]["engaged"] else AFF_NECK_CORE
    core = (f'<geom name="{name}_neck_core" type="cylinder" size="{f(d["neck_out"])} {f((z1 - zr1) / 2)}" '
            f'pos="0 0 {f((zr1 + z1) / 2)}" {PROP_CONTACT} contype="4" conaffinity="{aff}" group="3" mass="0" '
            f'rgba="{fv(d["p"]["rgba_bottle"][:3])} 0.3"/>')
    return [ring, core] + ring_of_boxes(f"{name}_neck", (d["bore"], z0), (d["bore"], z1), wall, d["n"], ga,
                                        extend=0.0)


PARK = np.array([0.0, 0.0, -0.6])   # where the cap-only proxies wait while the cap is engaged (neck frame offset)


def _proxy_specs(name: str, d: dict) -> list[tuple[str, str, np.ndarray]]:
    """(geom name, size, active pos) of the cap-only collision proxies on the neck."""
    z0, z1 = d["z_neck"] - 0.001, d["mouth_z"]
    zt1 = d["z_thread_top"]
    zt0 = zt1 - 0.003
    return [
        (f"{name}_neckproxy", f"{f(d['neck_out'])} {f((z1 - z0) / 2)}", np.array([0, 0, (z0 + z1) / 2])),
        (f"{name}_threadproxy", f"{f(d['thread_r'])} {f((zt1 - zt0) / 2)}", np.array([0, 0, (zt0 + zt1) / 2])),
    ]


def _neck_proxy_v2(name: str, d: dict) -> tuple[str, str, np.ndarray]:
    """Neck v2's neck proxy: a convex mesh (asset `<name>_neckproxy_mesh`), a 32-sided solid of revolution of radius
    E/2 from the shoulder to the mouth with a 45 deg chamfer of `neck_chamfer` on its outer top edge. Returns (geom
    name, asset xml, active position in the neck frame of the mesh's coordinate origin)."""
    z0, z1 = d["z_neck"] - 0.001, d["mouth_z"]
    zc = 0.5 * (z0 + z1)
    r, c = d["neck_out"], d["v2"]["neck_chamfer"]
    rings = [(r, z0 - zc), (r, z1 - c - zc), (r - c, z1 - zc)]
    n = NECK_V2_SEGMENTS
    verts = []
    for rr, zz in rings:
        for i in range(n):
            a = 2 * math.pi * (i + 0.5) / n
            rv = rr / math.cos(math.pi / n)           # circumradius: the facets' apothem is rr
            verts += [rv * math.cos(a), rv * math.sin(a), zz]
    asset = f'<mesh name="{name}_neckproxy_mesh" vertex="{fv(verts)}"/>'
    return f"{name}_neckproxy", asset, np.array([0.0, 0.0, zc])


def _thread_visual(name: str, d: dict) -> list[str]:
    """A helical rib of small capsules between the neck wall and the thread envelope (visual only)."""
    out = []
    r = 0.5 * (d["neck_out"] + d["thread_r"])
    rad = 0.45 * (d["thread_r"] - d["neck_out"]) + 0.0002
    turns = 1.25
    nseg = 30
    z_top = d["z_thread_top"] - rad
    for i in range(nseg):
        a0, a1 = 2 * math.pi * turns * i / nseg, 2 * math.pi * turns * (i + 1) / nseg
        # right-hand thread: going down the neck = turning clockwise from above
        p0 = (r * math.cos(-a0), r * math.sin(-a0), z_top - d["pitch"] * a0 / (2 * math.pi))
        p1 = (r * math.cos(-a1), r * math.sin(-a1), z_top - d["pitch"] * a1 / (2 * math.pi))
        out.append(f'<geom name="{name}_threadvis_{i:02d}" type="capsule" size="{f(rad)}" fromto="{fv(p0)} {fv(p1)}" '
                   f'contype="0" conaffinity="0" group="1" mass="0" rgba="{fv(d["p"]["rgba_bottle"][:3])} 0.5"/>')
    return out


def _core_boxes(prefix: str, d: dict, aff: int, group: int) -> list[str]:
    """The cap's solid collider: the 16-sided prism of the skirt's outer faces (inscribed radius R_cap), built as the
    union of 8 boxes each spanning the cap between two opposite flats (exact, analytic box contacts). The flats act
    like a real cap's knurling: turning the cap pushes the fingertips outward against the flexors (form closure); a
    round core turned 30-40 % less than the fingers in the same pinch."""
    h, nf = d["cap_h"], d["n"]
    if d.get("knurl"):
        # cap_knurl: a core cylinder (radius R_cap - depth) and N vertical rib boxes whose outer faces lie on R_cap
        # (the grooves between them are the knurl's valleys); `<prefix>_0` is the core, `<prefix>_1..N` the ribs, so
        # the ThreadHook's name-prefix toggles and every core lookup keep working
        # The ribs stop KNURL_END above the cap's underside and below its top: a cap standing (or lying upside down) on
        # a flat surface touches it with the core only (all N ribs on the table top gave 4 multiccd contacts each,
        # 484 in all, overflowing the scene's constraint arena: the free cap fell through the table); real knurls end
        # above the tamper band and below the top's rim.
        N, dep = d["knurl"], d["knurl_depth"]
        rc = d["R_cap"] - dep
        hw = 0.5 * d["knurl_width"] * 2 * math.pi * d["R_cap"] / N
        z0, z1 = KNURL_END, h - KNURL_END
        rgba = f'rgba="{fv(d["p"]["rgba_cap"][:3])} 0.3"'
        out = [f'<geom name="{prefix}_0" type="cylinder" size="{f(rc)} {f(h / 2)}" pos="0 0 {f(h / 2)}" {CORE_CONTACT} '
               f'contype="0" conaffinity="{aff}" group="{group}" mass="0" {rgba}/>']
        for k in range(N):
            a = 2 * math.pi * k / N
            r = d["R_cap"] - dep / 2 - 0.00005          # 0.05 mm into the core: no seam at the rib's root
            out.append(f'<geom name="{prefix}_{k + 1}" type="box" size="{f(dep / 2 + 0.00005)} {f(hw)} {f((z1 - z0) / 2)}"'
                       f' pos="{f(r * math.cos(a))} {f(r * math.sin(a))} {f((z0 + z1) / 2)}" euler="0 0 {f(a)}" '
                       f'{CORE_CONTACT} contype="0" conaffinity="{aff}" group="{group}" mass="0" {rgba}/>')
        return out
    if d["smooth"]:
        # smooth_walls: the same 16-flat prism as ONE convex mesh (asset `<cap>_core_mesh`): the flats keep the
        # knurl's form closure, but a pad meets one geom, not the seams of 8 overlapping boxes
        mesh = f'{d["p"]["cap_name"]}_core_mesh'
        return [f'<geom name="{prefix}_0" type="mesh" mesh="{mesh}" {CORE_CONTACT} contype="0" conaffinity="{aff}" '
                f'group="{group}" mass="0" rgba="{fv(d["p"]["rgba_cap"][:3])} 0.3"/>']
    hw = d["R_cap"] * math.tan(math.pi / nf)
    return [f'<geom name="{prefix}_{k}" type="box" size="{f(d["R_cap"])} {f(hw)} {f(h / 2)}" pos="0 0 {f(h / 2)}" '
            f'euler="0 0 {f(2 * math.pi * k / nf)}" {CORE_CONTACT} contype="0" conaffinity="{aff}" group="{group}" '
            f'mass="0" rgba="{fv(d["p"]["rgba_cap"][:3])} 0.3"/>' for k in range(nf // 2)]


def _cap_geoms(cap: str, d: dict, engaged: bool) -> tuple[list[str], dict[str, list[str]]]:
    """Geoms of the free cap body (cap frame: origin at the centre of the underside, z up), names by part.

    The hollow shell (top disc, skirt, inner lip) is what you see. Skirt and lip meet only the neck proxies (explicit
    pairs; bitmask 0/0), so a particle can never be crushed between skirt and neck. While the cap is FREE, the top
    disc meets the water (0/2) and the solid core (`<cap>_core_*`) meets fingers, pads, table, cup and the bottle
    body (0/5: contype-1 geoms and the bottle's contype 4); while ENGAGED both are switched off (0/0) and their roles
    are taken by the same shapes on `<cap>_engaged`, a rigid child of the thread follower (_engaged_geoms)."""
    ga = f'{PROP_CONTACT} rgba="{fv(d["p"]["rgba_cap"])}" group="0" contype="0" conaffinity="0"'
    ga_top = (f'{PROP_CONTACT} rgba="{fv(d["p"]["rgba_cap"])}" group="0" contype="0" '
              f'conaffinity="{0 if engaged else 2}"')
    h, ttop = d["cap_h"], d["cap_top"]
    g = _core_boxes(f"{cap}_core", d, 0 if engaged else AFF_CAP_FREE, 3)
    g.append(f'<geom name="{cap}_top" type="cylinder" size="{f(d["R_cap"])} {f(ttop / 2)}" pos="0 0 {f(h - ttop / 2)}" '
             f'{ga_top}/>')
    if d["neck_version"] >= 2:
        v2 = d["v2"]
        bs = v2["skirt_chamfer"]
        skirt = ring_of_boxes(f"{cap}_skirt", (d["skirt_in"], bs), (d["skirt_in"], h - ttop), d["R_cap"] - d["skirt_in"],
                              d["n"], ga, extend=0.0)
        # the chamfer: a conical ring whose inner surface runs from (skirt_in + bs, 0) to (skirt_in, bs), material
        # above/outside it, kept inside R_cap
        t_ch = 0.8 * (d["R_cap"] - d["skirt_in"] - bs) / math.sqrt(0.5)
        skirt += ring_of_boxes(f"{cap}_skirtch", (d["skirt_in"] + bs, 0.0), (d["skirt_in"], bs), t_ch, d["n"], ga,
                               extend=0.0002)
        # the rib: horizontal capsules along the edges of an n-gon whose apothem is the tube's centre radius
        nl, rho = v2["lip_segments"], v2["lip_tube"]
        rc = d["lip_in"] + rho
        Rc = rc / math.cos(math.pi / nl)
        zl = d["lip_raise"] + rho
        lip = []
        for i in range(nl):
            a0, a1 = 2 * math.pi * (i - 0.5) / nl, 2 * math.pi * (i + 0.5) / nl
            p0, p1 = (Rc * math.cos(a0), Rc * math.sin(a0), zl), (Rc * math.cos(a1), Rc * math.sin(a1), zl)
            lip.append(f'<geom name="{cap}_lip_{i:02d}" type="capsule" size="{f(rho)}" fromto="{fv(p0)} {fv(p1)}" '
                       f'{ga}/>')
        g += skirt + lip
        names = {"top": [f"{cap}_top"], "skirt": [s.split('"')[1] for s in skirt],
                 "lip": [s.split('"')[1] for s in lip]}
        return g, names
    skirt = ring_of_boxes(f"{cap}_skirt", (d["skirt_in"], 0.0), (d["skirt_in"], h - ttop), d["R_cap"] - d["skirt_in"],
                          d["n"], ga, extend=0.0)
    lip = ring_of_boxes(f"{cap}_lip", (d["lip_in"], 0.0), (d["lip_in"], d["lip_h"]), d["skirt_in"] - d["lip_in"] + 0.0003,
                        8, ga, extend=0.0)
    g += skirt + lip
    names = {"top": [f"{cap}_top"], "skirt": [s.split('"')[1] for s in skirt], "lip": [s.split('"')[1] for s in lip]}
    return g, names


def _engaged_geoms(cap: str, d: dict, engaged: bool) -> list[str]:
    """The engaged cap's colliders on `<cap>_engaged` (child of the follower, invisible): the same solid prism (meets
    fingers, pads, table: 0/1, but not the bottle body, contype 4, nor the neck: body pair excluded) and top disc
    (meets the water: 0/2). Contacts on them load the follower's hinge/slide and the bottle through exact joints:
    no light body on a soft weld in the load path, so a 50-77 N pinch or a knock cannot shift or jam the cap."""
    h, ttop = d["cap_h"], d["cap_top"]
    g = _core_boxes(f"{cap}_engaged_core", d, AFF_CAP_ENGAGED if engaged else 0, 3)
    g.append(f'<geom name="{cap}_engaged_top" type="cylinder" size="{f(d["R_cap"])} {f(ttop / 2)}" '
             f'pos="0 0 {f(h - ttop / 2)}" {PROP_CONTACT} contype="0" conaffinity="{2 if engaged else 0}" group="3" '
             f'mass="0" rgba="{fv(d["p"]["rgba_cap"][:3])} 0.3"/>')
    return g


def _container_xml_for_settle(name: str, d: dict) -> str:
    """The bottle's base and body walls as static world geoms (bottle frame = world), the walls continued straight up
    as a tall tube so that the loose random start fits; the settled bed stays well below the shoulder."""
    ga = f'{PROP_CONTACT}'
    g = [f'<geom name="{name}_floor" type="box" size="{f(d["R"] + 0.01)} {f(d["R"] + 0.01)} 0.005" '
         f'pos="0 0 {f(d["z_floor"] - 0.005)}" {ga}/>']
    g += ring_of_boxes(f"{name}_tube", (d["r_in"], 0.0), (d["r_in"], 0.6), d["t"], d["n"], ga, extend=0.0)
    return "".join(g)


def settled_fill(name: str, d: dict) -> np.ndarray:
    """Settled particle centres in the bottle frame (cached on disk, see particles.settled_positions)."""
    pp = particle_params(d)
    mass = d["m_p"]
    key = {"R": d["R"], "t": d["t"], "n": d["n"], "z_floor": d["z_floor"], "N": d["N"], "r_p": d["r_p"]}
    pos = P.settled_positions(
        "bottle_fill", key,
        container_xml=lambda: _container_xml_for_settle("settle", d),
        init_pos=lambda: P.random_in_cylinder(d["N"], d["r_p"], d["r_in"], d["z_floor"]),
        mass=mass, p=pp, seconds=3.0)
    top = float(pos[:, 2].max()) + d["r_p"]
    if top > d["shoulder_z"]:
        raise ValueError(f"fill of {d['N']} particles reaches z={top:.3f} > shoulder_z={d['shoulder_z']:.3f}")
    return pos


def particle_params(d: dict) -> dict:
    pp = dict(P.PARTICLE_DEFAULTS)
    pp["radius"] = d["r_p"]
    if d["p"].get("particle_friction") is not None:
        pp["friction"] = float(d["p"]["particle_friction"])
    # opt-in (2026-11-21): condim of the fill spheres. The default (absent / None) keeps particles.py's condim 1,
    # which ignores friction; pill_organizer's frictional tablets set 3
    if d["p"].get("particle_condim") is not None:
        pp["condim"] = int(d["p"]["particle_condim"])
    return pp


# ---- builder -------------------------------------------------------------------------------------------------------

@register("threaded_bottle")
def build_threaded_bottle(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = bottle_dims(params)
    p = d["p"]
    dry = None                  # fill_as_mass: (mass, centre of mass, inertia about it) of the fill, bottle frame
    if bool(p.get("fill_as_mass")) and d["N"] > 0:
        local_full = settled_fill(name, d)
        m_w = d["N"] * d["m_p"]
        c_w = local_full.mean(axis=0)
        r = local_full - c_w
        I_w = (m_w / d["N"]) * (np.sum(r * r) * np.eye(3) - r.T @ r)
        dry = (m_w, c_w, I_w)
        full_fill = {"N": d["N"], "mass_each": round(float(d["m_p"]), 9), "total_volume": round(d["N"] * d["v_p"], 12)}
        d = bottle_dims({**params, "fill_count": 0})
        p = d["p"]
    cap, fill = p["cap_name"], p["fill_name"]
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    Rb = quat_to_mat(quat)
    engaged = bool(p["engaged"])

    m_b = float(p["bottle_mass"])
    m_neck = 0.08 * m_b
    m_main = m_b - m_neck
    R = d["R"]
    I_main = (m_main * (R * R / 2 + 0.18 ** 2 / 12), m_main * (R * R / 2 + 0.18 ** 2 / 12), m_main * R * R)
    main_inertial = f'<inertial pos="0 0 0.08" mass="{f(m_main)}" diaginertia="{fv(I_main)}"/>'
    if dry is not None:         # the shell plus the fill as one rigid body (parallel-axis theorem)
        m_w, c_w, I_w = dry
        c_m = np.array([0.0, 0.0, 0.08])
        M = m_main + m_w
        com = (m_main * c_m + m_w * c_w) / M
        shift = lambda m, c: m * (float((c - com) @ (c - com)) * np.eye(3) - np.outer(c - com, c - com))
        I_tot = np.diag(I_main) + shift(m_main, c_m) + I_w + shift(m_w, c_w)
        main_inertial = f'<inertial pos="{fv(com)}" mass="{f(M)}" diaginertia="{fv(np.diag(I_tot))}"/>'
    I_neck = (m_neck * 1.1e-4, m_neck * 1.1e-4, m_neck * 1.5e-4)
    m_c = float(p["cap_mass"])
    rc = d["R_cap"]
    I_cap = (m_c * (rc * rc / 2 + d["cap_h"] ** 2 / 12), m_c * (rc * rc / 2 + d["cap_h"] ** 2 / 12), m_c * rc * rc)
    # Rotational inertia floor (~15x a real cap's 6.5e-7): the weld's rotational rows otherwise have an inverse inertia
    # of ~1e6, three orders above everything else (particle contacts ~8e3), and the CG solver a particle scene needs
    # then leaves the thread unconverged (the cap twists/sags off the helix). Dynamically negligible: spinning the
    # cap at 100 rad/s^2 takes 1e-3 N m.
    I_cap = tuple(max(v, float(p["cap_inertia_min"])) for v in I_cap)

    neck_body_geoms = _neck_geoms(name, d)
    proxies = _proxy_specs(name, d)
    proxy_xml = [
        f'<geom name="{g}" type="cylinder" size="{s}" pos="{fv(a + PARK)}" contype="0" conaffinity="0" group="4" '
        f'mass="0" rgba="1 0 0 0.3"/>' for g, s, a in proxies
    ]
    assets = ""
    if d["neck_version"] >= 2:
        # the neck proxy becomes a chamfered convex mesh. The thread proxy (what the rib rests on: the thread start)
        # meets the rib only, and is a wide, tall cylinder (radius LEDGE_V2_R, inside the cap's envelope + 1 mm), so
        # that MuJoCo's minimum-penetration normal for a rib that sank into it stays vertical (up) to ~2.5 mm of
        # depth: a 3 g cap pushed at 1 N moves 1-2 mm per 2 ms step whenever its support drops out for a step, and
        # against v1's 13.7 mm crest such a rib wedged radially or fell through
        gname, assets, a_mesh = _neck_proxy_v2(name, d)
        proxies[0] = (gname, "", a_mesh)
        proxy_xml[0] = (f'<geom name="{gname}" type="mesh" mesh="{gname}_mesh" pos="{fv(a_mesh + PARK)}" contype="0" '
                        f'conaffinity="0" group="4" mass="0" rgba="1 0 0 0.3"/>')
        zt1 = d["z_thread_top"]
        a_t = np.array([0.0, 0.0, zt1 - LEDGE_V2_H / 2])
        proxies[1] = (f"{name}_threadproxy", f"{f(LEDGE_V2_R)} {f(LEDGE_V2_H / 2)}", a_t)
        proxy_xml[1] = (f'<geom name="{name}_threadproxy" type="cylinder" size="{proxies[1][1]}" pos="{fv(a_t + PARK)}" '
                        f'contype="0" conaffinity="0" group="4" mass="0" rgba="1 0 0 0.3"/>')
    follower = f"{name}_thread_follower"
    hinge, slide = f"{name}_thread_hinge", f"{name}_thread_slide"
    phi_eng = d["phi_eng"]
    tau_seat = float(p["breakaway_torque"])

    bottle_xml = (
        f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
        f'  <freejoint name="{name}_free"/>\n'
        f'  {main_inertial}\n  '
        + "\n  ".join(_bottle_main_geoms(name, d)) + "\n"
        f'  <body name="{name}_neck">\n'
        f'    <inertial pos="0 0 {f(0.5 * (d["z_neck"] + d["mouth_z"]))}" mass="{f(m_neck)}" '
        f'diaginertia="{fv(I_neck)}"/>\n    '
        + "\n    ".join(neck_body_geoms + proxy_xml + _thread_visual(name, d)) + "\n"
        f'  </body>\n'
        f'  <body name="{follower}" pos="0 0 {f(d["h_seat"])}">\n'
        f'    <inertial pos="0 0 0" mass="0.0001" diaginertia="1e-9 1e-9 1e-9"/>\n'
        f'    <joint name="{hinge}" type="hinge" axis="0 0 1" limited="true" range="0 {f(phi_eng)}" '
        f'armature="3e-4" damping="{f(p["thread_damping"])}" frictionloss="{f(tau_seat)}" '
        f'solreflimit="{THREAD_SOLREF}" solimplimit="{LIMIT_SOLIMP}" solreffriction="{THREAD_SOLREF}" '
        f'solimpfriction="0.99 0.999 0.001"/>\n'
        f'    <joint name="{slide}" type="slide" axis="0 0 1" armature="0.5"/>\n'
        f'    <body name="{cap}_engaged">\n'
        f'      <inertial pos="0 0 {f(0.5 * d["cap_h"])}" mass="0.0001" diaginertia="1e-9 1e-9 1e-9"/>\n      '
        + "\n      ".join(_engaged_geoms(cap, d, engaged)) + "\n"
        f'    </body>\n'
        f'  </body>\n'
        f'</body>'
    )
    cap_geoms, cap_parts = _cap_geoms(cap, d, engaged)
    # engaged: seated; disengaged: resting on the thread start (the follower then waits at phi_eng)
    cap_pos = pos + Rb @ np.array([0, 0, d["h_seat"] if engaged else d["cap_rest_z"]])
    cap_xml = (
        f'<body name="{cap}" pos="{fv(cap_pos)}" quat="{fv(quat)}">\n'
        f'  <freejoint name="{cap}_free"/>\n'
        f'  <inertial pos="0 0 {f(0.6 * d["cap_h"])}" mass="{f(m_c)}" diaginertia="{fv(I_cap)}"/>\n  '
        + "\n  ".join(cap_geoms) + "\n</body>"
    )

    # water
    local = settled_fill(name, d) if d["N"] > 0 else np.zeros((0, 3))
    world = pos + local @ Rb.T
    pnames = P.particle_names(fill, d["N"]) if d["N"] > 0 else []
    pp = particle_params(d)
    m_p = d["m_p"]
    water_xml = P.particle_bodies_xml(pnames, world, m_p, pp)

    # contacts: the neck never touches the cap directly; the proxies do, through explicit pairs
    pair_attr = 'condim="3" friction="0.6 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"'
    pairs = []
    cap_geom_names = cap_parts["top"] + cap_parts["skirt"] + cap_parts["lip"]
    # neck v2: the rib rests on the thread crest without friction. With any friction on that pair (tested 0.05-0.6)
    # a free cap turned on the thread start is lifted ~0.03 mm off it within a step (MuJoCo's soft elliptic cone
    # raises the normal force of a sliding contact to buy friction, the more the smaller mu), the contacts vanish for
    # one step (margin 0) and a pressed 3 g cap free-falls 1.3-3 mm into the crest: v1's jam at a 1-2 N push. The
    # real rib-on-thread friction torque under a light press is ~0.3 x 1-2 N x 13.7 mm ~ 0.004-0.008 N m (PP on PET
    # mu ~0.3, unverified), an order below the 0.06 N m running torque, so leaving it out costs little.
    pair_lip_crest = 'condim="1" solref="0.004 1" solimp="0.95 0.99 0.001"'
    if d["neck_version"] == 3:
        # v3: isotropic PP-on-PET friction on the cap-neck pairs (a <pair> takes 5 values: tangent1 tangent2 spin roll1
        # roll2). The rib-on-thread-start contact stays frictionless (v2's jam fix: with contact friction there, tested
        # 0.2, a cap pressed at 2-10 N while turning fell 3-14 mm through the thread start); its friction is the
        # ThreadHook's load-proportional rest friction instead (NECK_V3 "thread_friction")
        mu_n = d["v3"]["neck_friction"]
        pair_attr = (f'condim="3" friction="{f(mu_n)} {f(mu_n)} 0.005 0.0001 0.0001" solref="0.004 1" '
                     f'solimp="0.95 0.99 0.001"')
    for g, _, _ in proxies:
        for cg in cap_geom_names:
            if d["neck_version"] >= 2 and g == f"{name}_threadproxy":
                if cg in cap_parts["lip"]:             # v2: the thread start carries the rib only, frictionless
                    pairs.append(f'<pair geom1="{g}" geom2="{cg}" {pair_lip_crest}/>')
                continue
            pairs.append(f'<pair geom1="{g}" geom2="{cg}" {pair_attr}/>')
    contact = (f'<exclude body1="{name}_neck" body2="{cap}"/>\n<exclude body1="{name}_neck" body2="{cap}_engaged"/>\n'
               + "\n".join(pairs))

    equality = (
        f'<weld name="{name}_thread_weld" body1="{follower}" body2="{cap}" relpose="0 0 0 1 0 0 0" '
        f'active="{"true" if engaged else "false"}" solref="{THREAD_SOLREF}" solimp="{THREAD_SOLIMP}"/>\n'
        f'<joint name="{name}_thread_helix" joint1="{slide}" joint2="{hinge}" '
        f'polycoef="0 {f(d["pitch"] / (2 * math.pi))} 0 0 0" solref="{THREAD_SOLREF}" solimp="{HELIX_SOLIMP}"/>'
    )

    constants = {
        name: {"entity": name, "up_axis": [0, 0, 1], "radius": R, "height": round(d["height"], 6),
               "shoulder_z": d["shoulder_z"], "mouth_z": round(d["mouth_z"], 6), "mouth_radius": d["bore"],
               "neck_radius": d["thread_r"], "interior_profile": d["interior_profile"],
               "V_interior": round(float(d["V_interior"]), 12), "mass": m_b},
        cap: {"entity": cap, "parent": name, "R_cap": d["R_cap"], "height": d["cap_h"],
              "h_seat": round(d["h_seat"], 6), "h_free": round(d["h_free"], 6), "phi_eng": round(phi_eng, 6),
              "pitch": d["pitch"], "breakaway_torque": tau_seat, "running_torque": float(p["running_torque"]),
              "mass": m_c},
        "_top": {"particles": {"entity": fill, "N": d["N"], "radius": d["r_p"], "v_p": d["v_p"],
                               "start_container": name, "mass_each": round(m_p, 9), "total_volume": round(d["N"] * d["v_p"], 12)}},
    }
    if dry is not None:
        # no particles in the scene, but the constants stay those of the full scene (a policy reading them must work in
        # both modes: run fable-v3's crashed on a missing "particles" entry), flagged as not simulated
        constants["_top"]["particles"].update(full_fill, in_scene=False)
        constants[name]["fill_as_mass"] = round(float(dry[0]), 9)
    if d["neck_version"] >= 2:
        constants[name]["neck_version"] = d["neck_version"]
    if d["smooth"]:
        assets += _smooth_assets(name, d)
        constants[name]["smooth_walls"] = True
    hook = ThreadHook(name=name, cap=cap, d=d, proxies=[(g, a) for g, _, a in proxies], engaged=engaged)
    return ObjectParts(
        name=name,
        assets=assets,
        worldbody=bottle_xml + "\n" + cap_xml + "\n" + water_xml,
        contact=contact,
        equality=equality,
        entities={name: [name, f"{name}_neck"], cap: [cap, f"{cap}_engaged"], **({fill: pnames} if pnames else {})},
        object_frames={name: name, cap: cap},
        particles=pnames,
        unlogged_self_contacts=pnames,
        constants=constants,
        hooks=[hook],
        # settled particle states (also the bodies' XML positions): the composer applies these after compiling
        init_qpos={**{n: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for n, x in zip(pnames, world)},
                   **({} if engaged else {hinge: [phi_eng], slide: [d["dh"]]})},
    )


# ---- the thread's runtime behaviour --------------------------------------------------------------------------------

class ThreadHook(Hook):
    ENGAGE_TILT = math.radians(10.0)
    ENGAGE_OFFSET = 0.002
    ENGAGE_DH = 0.002                     # below h_free (contract: ~2 mm)
    ENGAGE_DH_UP = 0.001                  # above h_free: the cap must sit on the thread start (a lifted cap can't catch)
    CATCH_ANGLE = math.radians(8.0)       # CW turn on the thread start needed to catch the thread
    RELEASE_EPS = math.radians(0.5)       # disengage this close to phi_eng
    BLEND_S = 0.25                         # relpose easing after re-engagement

    def __init__(self, name: str, cap: str, d: dict, proxies: list[tuple[str, np.ndarray]], engaged: bool = True):
        self.name, self.cap, self.d = name, cap, d
        self.proxies = proxies
        self.engaged0 = engaged
        p = d["p"]
        self.tau_seat = float(p["breakaway_torque"])
        self.tau_run = float(p["running_torque"])
        self.phi_b = math.radians(float(p["breakaway_deg"]))
        self.phi_eng = d["phi_eng"]
        self.k = d["pitch"] / (2 * math.pi)
        self.h_seat, self.h_free = d["h_seat"], d["h_free"]
        self.n_engage = 0
        self.n_release = 0
        # neck v3: the catch needs alignment, a light axial press on the thread start and a CW turn (NECK_V3)
        v3 = d.get("v3")
        self.v3 = v3 is not None
        self.engage_tilt, self.engage_offset = self.ENGAGE_TILT, self.ENGAGE_OFFSET
        if self.v3:
            self.engage_tilt = math.radians(v3["catch_tilt_deg"])
            self.engage_offset = 1e-3 * v3["catch_offset_mm"]
            self.press_N = float(v3["catch_press_N"])
        self.n_ax_f = 0.0
        self.rib_load_last = 0.0
        self.coast_stop = bool(p.get("thread_coast_stop"))
        self.driven = True

    # -- setup
    def bind(self, model, data) -> None:
        import mujoco
        self.mj = mujoco
        nm = lambda t, n: mujoco.mj_name2id(model, t, n)
        self.b_bottle = nm(mujoco.mjtObj.mjOBJ_BODY, self.name)
        self.b_cap = nm(mujoco.mjtObj.mjOBJ_BODY, self.cap)
        self.b_fol = nm(mujoco.mjtObj.mjOBJ_BODY, f"{self.name}_thread_follower")
        jh = nm(mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_thread_hinge")
        js = nm(mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_thread_slide")
        self.qh, self.qs = model.jnt_qposadr[jh], model.jnt_qposadr[js]
        self.vh, self.vs = model.jnt_dofadr[jh], model.jnt_dofadr[js]
        self.eq = nm(mujoco.mjtObj.mjOBJ_EQUALITY, f"{self.name}_thread_weld")
        self.proxy_ids = [(nm(mujoco.mjtObj.mjOBJ_GEOM, g), np.asarray(a, float)) for g, a in self.proxies]
        # a mesh proxy (neck v2): the compiler moved the geom frame to the mesh's centroid (mesh_pos, in the
        # unrotated geom frame), so its active position is the mesh origin's plus that offset
        self.proxy_ids = [(gid, a + model.mesh_pos[model.geom_dataid[gid]]
                           if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH else a)
                          for gid, a in self.proxy_ids]
        self.neck_core = nm(mujoco.mjtObj.mjOBJ_GEOM, f"{self.name}_neck_core")
        gname = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        # (geom id, conaffinity engaged, conaffinity free)
        self.toggles = ([(g, 0, AFF_CAP_FREE) for g in range(model.ngeom) if gname(g).startswith(f"{self.cap}_core_")]
                        + [(nm(mujoco.mjtObj.mjOBJ_GEOM, f"{self.cap}_top"), 0, 2)]
                        + [(g, AFF_CAP_ENGAGED, 0) for g in range(model.ngeom)
                           if gname(g).startswith(f"{self.cap}_engaged_core_")]
                        + [(nm(mujoco.mjtObj.mjOBJ_GEOM, f"{self.cap}_engaged_top"), 2, 0)]
                        + [(nm(mujoco.mjtObj.mjOBJ_GEOM, f"{self.name}_neck_core"), 0, AFF_NECK_CORE)])
        # MuJoCo also filters collisions per body (body_contype / body_conaffinity: the OR of the body's geoms, fixed
        # at compile time). A cap compiled engaged has all-zero bits on its free body, so toggling only the geoms left
        # the unscrewed cap colliding with nothing but explicit pairs: it fell through the fingers and the table
        # (found by the object-level oracle, 2026-11-08). The toggled bodies' bits are refreshed with the geoms.
        self.toggle_bodies = sorted({int(model.geom_bodyid[g]) for g, _, _ in self.toggles})
        self.b_held = nm(mujoco.mjtObj.mjOBJ_BODY, f"{self.cap}_engaged")
        self.eq_helix = nm(mujoco.mjtObj.mjOBJ_EQUALITY, f"{self.name}_thread_helix")
        jc = model.body_jntadr[self.b_cap]
        self.cap_qadr, self.cap_vadr = model.jnt_qposadr[jc], model.jnt_dofadr[jc]
        jb = model.body_jntadr[self.b_bottle]
        free = jb >= 0 and model.jnt_type[jb] == mujoco.mjtJoint.mjJNT_FREE
        self.bot_qadr = model.jnt_qposadr[jb] if free else None      # None: a static bottle (tests)
        self.bot_vadr = model.jnt_dofadr[jb] if free else None
        self.dt = float(model.opt.timestep)
        self.EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        if self.coast_stop:                          # what can drive the engaged cap: its colliders' contacts, wrenches
            self.g_engcore = np.array([g for g in range(model.ngeom) if gname(g).startswith(f"{self.cap}_engaged_core_")],
                                      int)
        if self.v3:                                  # the thread start and the rib: the axial press is their contact
            self.g_tp = nm(mujoco.mjtObj.mjOBJ_GEOM, f"{self.name}_threadproxy")
            self.g_lip = np.array([g for g in range(model.ngeom) if gname(g).startswith(f"{self.cap}_lip_")], int)
            self.spin_dof = self.cap_vadr + 5         # the free cap's spin about its own axis (free joint, local z)
            v3 = self.d["v3"]
            self.rest_mu_r = float(v3["thread_friction"]) * (self.d["lip_in"] + self.d["v2"]["lip_tube"])

    def reset(self, model, data) -> None:
        self.n_ax_f = self.rib_load_last = 0.0
        self.driven = True
        if self.v3:
            model.dof_frictionloss[self.spin_dof] = 0.0
        self.engaged = None
        self._set_engaged(model, data, self.engaged0)
        model.eq_data[self.eq, 3:10] = [0, 0, 0, 1, 0, 0, 0]
        model.body_quat[self.b_held] = [1, 0, 0, 0]
        self.blend = None
        self.acc_cw = 0.0
        self.last_yaw = None
        model.dof_frictionloss[self.vh] = self._friction(float(data.qpos[self.qh]))

    def _set_engaged(self, model, data, on: bool) -> None:
        data.eq_active[self.eq] = 1 if on else 0
        for gid, active in self.proxy_ids:
            model.geom_pos[gid] = PARK + active if on else active
        for gid, a_on, a_off in self.toggles:        # engaged colliders on the follower <-> the free cap's own
            model.geom_conaffinity[gid] = a_on if on else a_off
        for b in self.toggle_bodies:                 # and the per-body filter bits (see bind)
            g0, n = model.body_geomadr[b], model.body_geomnum[b]
            model.body_contype[b] = int(np.bitwise_or.reduce(model.geom_contype[g0:g0 + n])) if n else 0
            model.body_conaffinity[b] = int(np.bitwise_or.reduce(model.geom_conaffinity[g0:g0 + n])) if n else 0
        self.engaged = on

    def _friction(self, phi: float) -> float:
        w = min(max(1.0 - phi / self.phi_b, 0.0), 1.0)
        return self.tau_run + (self.tau_seat - self.tau_run) * w

    # -- cap pose relative to the bottle
    def _cap_rel(self, data):
        pb, qb = data.xpos[self.b_bottle], data.xquat[self.b_bottle]
        pc, qc = data.xpos[self.b_cap], data.xquat[self.b_cap]
        Rb = data.xmat[self.b_bottle].reshape(3, 3)
        p_rel = Rb.T @ (pc - pb)
        q_rel = quat_mul(quat_conj(qb), qc)
        return p_rel, q_rel

    # -- per step
    def before_step(self, model, data) -> None:
        phi = float(data.qpos[self.qh])
        if self.v3:                                  # the rib's axial load on the thread start, low-pass 10 ms
            self.n_ax_f = 0.0 if self.engaged else \
                self.n_ax_f + min(1.0, self.dt / 0.01) * (self.rib_load_last - self.n_ax_f)
        model.dof_frictionloss[self.vh] = self._friction(phi)
        if self.v3:                                  # rest friction of the rib on the thread start (free cap only)
            model.dof_frictionloss[self.spin_dof] = 0.0 if self.engaged else self.rest_mu_r * self.n_ax_f
        if self.engaged:
            if phi >= self.phi_eng - self.RELEASE_EPS:
                self._set_engaged(model, data, False)
                self.blend = None
                self.acc_cw, self.last_yaw = 0.0, None
                self.n_release += 1
                # the follower (no contacts, no weld now) waits at the thread's free end
                data.qpos[self.qh], data.qpos[self.qs] = self.phi_eng, self.k * self.phi_eng
                data.qvel[self.vh] = data.qvel[self.vs] = 0.0
            elif self.blend is not None:
                self._advance_blend(model)
            if self.coast_stop and not self.driven:   # nothing drives the cap: friction stops a real one at once
                data.qvel[self.vh] = data.qvel[self.vs] = 0.0
            return
        p_rel, q_rel = self._cap_rel(data)
        Rrel = quat_to_mat(q_rel)
        tilt = math.acos(max(-1.0, min(1.0, Rrel[2, 2])))
        rho = math.hypot(p_rel[0], p_rel[1])
        h = p_rel[2]
        if (tilt <= self.engage_tilt and rho <= self.engage_offset
                and -self.ENGAGE_DH <= h - self.h_free <= self.ENGAGE_DH_UP):
            yaw = twist_angle_z(q_rel)
            if self.last_yaw is not None:
                dy = wrap_pi(yaw - self.last_yaw)
                if self.v3 and dy < 0.0 and self.n_ax_f < self.press_N:
                    dy = 0.0                         # v3: an unpressed CW turn does not bring the thread starts together
                self.acc_cw = max(0.0, self.acc_cw - dy)
            self.last_yaw = yaw
            if self.acc_cw >= self.CATCH_ANGLE:
                self._engage(model, data, p_rel, q_rel)
        else:
            self.acc_cw, self.last_yaw = 0.0, None

    def after_step(self, model, data) -> None:
        if self.v3:                                  # the rib's load in the step just solved (kept for the next step)
            self.rib_load_last = 0.0 if self.engaged else self._rib_load(data)
        if self.coast_stop:
            self.driven = (not self.engaged) or self._driven(data)

    def _driven(self, data) -> bool:
        """thread_coast_stop: does anything act on the engaged cap (a contact on its colliders, or a wrench applied to
        the cap or its engaged colliders' body) in the step just solved?"""
        if np.any(data.xfrc_applied[self.b_cap]) or np.any(data.xfrc_applied[self.b_held]):
            return True
        nc = int(data.ncon)
        if nc == 0:
            return False
        g = data.contact.geom[:nc]
        adr = data.contact.efc_address[:nc]
        sel = (np.isin(g[:, 0], self.g_engcore) | np.isin(g[:, 1], self.g_engcore)) & (adr >= 0)
        return bool(sel.any() and (data.efc_force[adr[sel]] > 0.0).any())

    def _rib_load(self, data) -> float:
        """Neck v3: the summed normal force (N) of the rib's contacts on the thread start (data's last solve)."""
        nc = int(data.ncon)
        if nc == 0:
            return 0.0
        g = data.contact.geom[:nc]
        adr = data.contact.efc_address[:nc]
        sel = (((g[:, 0] == self.g_tp) & np.isin(g[:, 1], self.g_lip)) |
               ((g[:, 1] == self.g_tp) & np.isin(g[:, 0], self.g_lip))) & (adr >= 0)
        return float(data.efc_force[adr[sel]].sum()) if sel.any() else 0.0

    def _engage(self, model, data, p_rel, q_rel) -> None:
        mj = self.mj
        phi_f = max(0.0, self.phi_eng - self.acc_cw)
        s_f = self.k * phi_f
        # relative angular velocity of the cap about the bottle axis -> follower velocity (no velocity snap)
        Rb = data.xmat[self.b_bottle].reshape(3, 3)
        w_cap = data.qvel[self.cap_vadr + 3:self.cap_vadr + 6]        # free joint: angular velocity, local frame
        Rc = data.xmat[self.b_cap].reshape(3, 3)
        wb = np.zeros(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, self.b_bottle, wb, 0)   # world frame [rot, lin]
        w_rel_axis = float((Rc @ w_cap - wb[:3]) @ Rb[:, 2])
        omega = min(w_rel_axis, 0.0)
        data.qpos[self.qh] = phi_f
        data.qpos[self.qs] = s_f
        data.qvel[self.vh] = omega
        data.qvel[self.vs] = self.k * omega
        # follower pose relative to the bottle: (0, 0, h_seat + s), rotated by phi about z
        pf = np.array([0.0, 0.0, self.h_seat + s_f])
        qf = quat_z(phi_f)
        Rf = quat_to_mat(qf)
        rel_p = Rf.T @ (p_rel - pf)
        rel_q = quat_mul(quat_conj(qf), q_rel)
        rel_q = rel_q / np.linalg.norm(rel_q)
        yaw = twist_angle_z(rel_q)
        target_q = quat_z(yaw)
        self.blend = {"p0": rel_p, "q0": rel_q, "q1": target_q, "t": 0.0}
        model.eq_data[self.eq, 3:6] = rel_p
        model.eq_data[self.eq, 6:10] = rel_q
        model.body_quat[self.b_held] = target_q       # the engaged colliders take the cap's yaw on the follower
        self._set_engaged(model, data, True)
        self.acc_cw, self.last_yaw = 0.0, None
        if self.v3:                                  # the welded cap's spin is the thread's now
            self.n_ax_f = self.rib_load_last = 0.0
            model.dof_frictionloss[self.spin_dof] = 0.0
        self.n_engage += 1

    def _advance_blend(self, model) -> None:
        b = self.blend
        b["t"] += self.dt
        s = min(1.0, b["t"] / self.BLEND_S)
        s = s * s * (3 - 2 * s)
        p = (1 - s) * b["p0"]
        q0, q1 = b["q0"], b["q1"]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - s) * q0 + s * q1
        q /= np.linalg.norm(q)
        model.eq_data[self.eq, 3:6] = p
        model.eq_data[self.eq, 6:10] = q
        if s >= 1.0:
            self.blend = None

    # -- logging
    def extra(self, model, data) -> dict[str, Any]:
        return {
            f"{self.cap}_thread_engaged": float(bool(self.engaged)),
            f"{self.cap}_thread_angle": float(data.qpos[self.qh]),
            f"{self.cap}_thread_h": float(self.h_seat + data.qpos[self.qs]),
        }

    def weld_force(self, model, data) -> float:
        """Thread load while engaged: the helix equality's force (axial load on the follower) plus the weld's
        translational force (the free cap's own weight and inertia)."""
        if not self.engaged or data.nefc == 0:
            return 0.0
        n = data.nefc
        eq = data.efc_type[:n] == self.EQ
        w = np.nonzero(eq & (data.efc_id[:n] == self.eq))[0]
        hx = np.nonzero(eq & (data.efc_id[:n] == self.eq_helix))[0]
        fw = float(np.linalg.norm(data.efc_force[w[:3]])) if len(w) >= 3 else 0.0
        fh = float(np.abs(data.efc_force[hx]).sum()) if len(hx) else 0.0
        return fw + fh

    def constraint_contacts(self, model, data):
        if not self.engaged:
            return []
        F = max(1.0, self.weld_force(model, data))
        Rb = data.xmat[self.b_bottle].reshape(3, 3)
        axis = Rb[:, 2].copy()
        point = data.xpos[self.b_cap] + axis * (0.5 * self.d["cap_h"])
        return [(self.name, self.cap, F, point.copy(), axis)]

    # -- snapshots
    def get_state(self, model, data) -> dict[str, Any]:
        b = self.blend
        return {
            "engaged": bool(self.engaged),
            "blend": None if b is None else {"p0": np.asarray(b["p0"], float).tolist(),
                                             "q0": np.asarray(b["q0"], float).tolist(),
                                             "q1": np.asarray(b["q1"], float).tolist(), "t": float(b["t"])},
            "acc_cw": float(self.acc_cw),
            "last_yaw": None if self.last_yaw is None else float(self.last_yaw),
            "n_engage": int(self.n_engage), "n_release": int(self.n_release),
            **({"driven": bool(self.driven)} if self.coast_stop else {}),
            **({"n_ax_f": float(self.n_ax_f), "rib_load_last": float(self.rib_load_last),
                "spin_frictionloss": float(model.dof_frictionloss[self.spin_dof])} if self.v3 else {}),
            # model fields changed at runtime (the colliders' geom_pos / conaffinity follow `engaged`)
            "eq_data": model.eq_data[self.eq].tolist(),
            "held_quat": model.body_quat[self.b_held].tolist(),
            "frictionloss": float(model.dof_frictionloss[self.vh]),
        }

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self._set_engaged(model, data, bool(state["engaged"]))      # eq_active, proxies, collider affinities
        b = state.get("blend")
        self.blend = None if b is None else {"p0": np.array(b["p0"]), "q0": np.array(b["q0"]),
                                             "q1": np.array(b["q1"]), "t": float(b["t"])}
        self.acc_cw = float(state["acc_cw"])
        self.last_yaw = None if state.get("last_yaw") is None else float(state["last_yaw"])
        self.n_engage, self.n_release = int(state["n_engage"]), int(state["n_release"])
        self.n_ax_f = float(state.get("n_ax_f", 0.0))
        self.rib_load_last = float(state.get("rib_load_last", 0.0))
        self.driven = bool(state.get("driven", True))
        if self.v3:
            model.dof_frictionloss[self.spin_dof] = float(state.get("spin_frictionloss", 0.0))
        model.eq_data[self.eq] = state["eq_data"]
        model.body_quat[self.b_held] = state["held_quat"]
        model.dof_frictionloss[self.vh] = float(state["frictionloss"])

    # -- convenience for tests / summaries
    def state(self, model, data) -> dict[str, Any]:
        p_rel, q_rel = self._cap_rel(data)
        return {"engaged": bool(self.engaged), "phi": float(data.qpos[self.qh]),
                "h_thread": float(self.h_seat + data.qpos[self.qs]), "h_cap": float(p_rel[2]),
                "yaw_cap": twist_angle_z(q_rel), "offset": float(math.hypot(p_rel[0], p_rel[1])),
                "tilt": math.degrees(math.acos(max(-1, min(1, quat_to_mat(q_rel)[2, 2]))))}
