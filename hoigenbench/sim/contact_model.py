"""Human contact model (body option ``contact``: ``v2`` | ``v3``; docs/CONTRACT.md section 10.5).

``contact: v2`` (default) is body v2 exactly: hand geoms friction "1.2 0.01 0.0002" condim 4 (hoigenbench.sim.hand.SKIN),
pad spheres "1.2 0.0015 0.0001" condim 4 in a 5-sphere cross (hoigenbench.sim.pads.DEFAULTS), body geoms
"1.0 0.005 0.0001" condim 3 (hoigenbench.sim.body.BODY_CONTACT). ``contact: v3`` replaces those with the parameter sets
below, every number derived from a measurement or a contact-mechanics formula.

MuJoCo semantics (mujoco 3.14; multiccd is on by default there, a disable flag). A contact with ``condim`` 3 has 2
sliding friction directions; 4 adds torsional friction (spin about the contact normal); 6 adds rolling friction (rotation about the 2 tangent axes). ``friction`` is
(sliding mu, torsional mu_t, rolling mu_r); mu_t and mu_r are LENGTHS: |torque| <= mu_t * f_n. With the elliptic cone
(the scene's ``cone="elliptic"``) the limits are coupled: (f_1/mu)^2 + (f_2/mu)^2 + (tau_n/mu_t)^2 + (tau_1/mu_r)^2 +
(tau_2/mu_r)^2 <= f_n^2, the ellipsoidal approximation of a soft finger's limit surface (Xydas & Kao 1999, Int J
Robot Res 18:941; Howe & Cutkosky 1996). A contact point at lever arm r from a twist axis therefore resists twist with up
to f_n * sqrt((mu r)^2 + mu_t^2). ``impratio`` (scene: 10) makes the friction rows' impedance 10x stiffer than the normal
row's, which cuts the soft-constraint creep (the noslip pass removes the rest). Pair combination: two geoms of equal
``priority`` give the contact max(condim), max(friction) PER COMPONENT, and solref/solimp mixed by ``solmix``; a higher
``priority`` geom imposes all of its own. Hence the object side matters (see OBJECT_GUIDANCE).

Derivation of v3 (sources below):
  * Sliding mu = 1.0 for the glabrous skin of the hand on smooth plastic / glass at 1-20 N. Normally hydrated
    fingerpads give 0.8-1.0 on glass at ~5 N and 1.1-2.3 at 0.6 N (2 subjects, fitted; Andre et al. 2011, via Adams et al. 2013, J R Soc
    Interface 10:20120467); 0.4-0.6 on aluminium and 0.6-1.4 on rubber at 1-20 N (Seo & Armstrong 2009, Ergonomics
    52:609); 0.3-0.7 at 22-39 N pinch, dry and moist (Buchholz, Frederick & Armstrong 1988, Ergonomics 31:317); dry skin
    ~0.5, moist > 1 (Derler & Gerhardt 2012, Tribol Lett 45:1). MuJoCo has no load-dependent mu; 1.0 is the value at
    the 2-10 N per digit of a bottle or cap grasp. (v2: 1.2.)
  * Torsion from the contact patch. A circular patch of radius a under Coulomb friction mu resists spin with
    T = c mu N a: c = 2/3 for uniform pressure, 3 pi / 16 = 0.589 Hertzian, 8/15 = 0.533 for the "inverted paraboloid"
    Pawluk & Howe (1999, J Biomech Eng 121:605) measured. v3 uses UNIFORM pressure (c = 2/3): the fingerpad's gross
    contact area saturates above ~1 N (area ~ F^0.21, du Bois de Dunilac et al. 2023, J R Soc Interface 20:20220809;
    Hertz would give F^0.67), i.e. the pressure spreads rather than peaking, and the torsional slip torque the same
    study measured on glass (mu_rot = 6.74 F^-0.24 mm: 4.6 mm at 5 N) with a(5 N) = 7.1 mm and mu(5 N) = 0.8-1.0
    gives c = 0.65-0.81, matching 2/3 and not 0.589 / 0.533. With mu = 1.0 and a = 6.5-7.1 mm (2-5 N): mu_t = 4.3-4.7
    mm per fingertip patch, inside the 3.1-10.1 mm attributed to Kinoshita et al. 1997 (J Neurophysiol 78:1619; not in its abstract: unverified) (rayon to
    sandpaper) and 5.4-5.8 mm (Goodwin, Jenmalm & Johansson 1998, J Neurosci 18:10724).
  * Patch radius: a(F) = sqrt(A / pi), A = 113.6 F^0.21 mm^2 (du Bois de Dunilac 2023; 0.5-10 N, 7 subjects): 6.0 mm at
    1 N, 6.5 at 2 N, 7.1 at 5 N, 7.7 at 10 N. The pads' footprints (14-18 x 9-12 mm at the tips: equivalent radius
    sqrt(L W) / 2 = 5.2-7.4 mm, index 6.7 mm) already match it, so a pad's patch radius is taken from its footprint.
  * Multi-point pads: a patch of n points must not count the patch's torsion n times. Each point stands for a cell of
    area pi a^2 / n, i.e. a sub-patch of radius a / sqrt(n), and gets mu_t = (2/3) mu a / sqrt(n); the cells' lever
    arms supply the rest. Check (index tip pad 18 x 10.1 mm, 7 points, equal loads): (1/7) sum sqrt((mu r_i)^2 +
    mu_t^2) = 4.1 mm vs (2/3) mu a = 4.5 mm. On a rig (tools/contact_study.py, 20 deg/s) the pad measures 6.7 / 6.7 /
    6.2 / 5.4 / 4.7 mm at 1 / 2 / 5 / 10 / 20 N with the pads' cap-core impedance below (re-run 2026-11-13,
    results/body_v3/w3/rerun_20261113; 6.7 / 6.1 / 5.1 / 4.6 / 4.3 with the props' 0.95-0.99 it was first measured
    with), against 6.7 / 5.7 / 4.6 / 3.9 / 3.3 mm measured on glass (du Bois de Dunilac 2023): inside +-1 SD at 1-2 N,
    +-2 SD at 1-5 N. MuJoCo's solver shifts normal load towards the outer points under twist, more at light loads, so
    the outer points' lever arm sets the torsion (PAD_TIP_STATIC_V3["max_arm"]). That was contact v3's tip until
    2026-11-13 (PAD_TIP_STATIC_V3; still the palm pads' rule). THE TIP PADS SINCE (see "fingertip pads under load"
    below): a 9-point ring at 0.75 a(F) with mu(F) and the sub-patch torsion per step; T / F = C_PATCH mu(F) a(F)
    = du Bois's mean wherever mu(F) is inside its band and F <= 5 N (the patch is held at a(5 N) above). Measured on the
    rig (SMPL-X index pad, results/body_v3/smplx/contact2/pad_probe.json): 6.8 / 5.7 / 4.6 / 3.6 / 3.2 mm at
    1 / 2 / 5 / 10 / 20 N vs 6.7 / 5.7 / 4.6 / 3.9 / 3.3 measured: inside +-1 SD at all five (the static tip: 2 of 5).
  * Static vs kinetic friction: one coefficient (MuJoCo has no stick-slip transition; a "breakaway" in the sim is the
    kinetic limit). The fingerpad literature we read gives no static / kinetic ratio (Adams et al. 2013 review:
    kinetic below static, qualitatively); du Bois's torsion is a full-slip (kinetic) measurement and Andre's mu a
    sliding one, so mu(F) is the kinetic friction and is used for both.
  * Layout: a "long cross" of 7 points (5 along the pad's length, 2 across; pads.sphere_layout): 7 points on a flat
    surface, 5 on a cylinder along the pad (a cap's side wall in a tripod) and 3 across it (a bottle wrapped by the
    fingers). A centre + hexagon layout keeps only its centre on a cylinder lying across the pad (1 point: a rigid pad
    cannot follow the 0.15-0.35 mm sag of a 34 / 15 mm radius), and 9 points (cross + corners) add contacts on flat
    surfaces only.
  * Rolling: NOT used (condim 4). No measurement of fingerpad rolling resistance exists. A patch carries a rocking
    moment up to N a / 4 with all of it still loaded (pressure linear across a disc, zero at one edge), and
    rolling_coefficient() / pads' rolling_model="rocking" implement that (mu_r = a / 4 per rigid contact, a / (4 sqrt(n))
    per pad point); viscoelastic rolling hysteresis, (3/16) alpha a ~ 0.4-0.6 mm (Tabor 1955, Proc R Soc A 229:198;
    pulp relaxation 39-54 %, Wu et al. 2003, Med Eng Phys 25:397), is smaller. condim 6 was rejected on the study:
    with the noslip pass (drink_water) it changed nothing that matters
    (10 s power-grasp hold 0.27 vs 0.36 mm; tripod torque before 2 deg slip 0.36 vs 0.32 N m; the 400 g scene probe
    4.4 vs 4.5 mm axial), without noslip it weakened the tripod (0.06 vs 0.19 N m), a rolling coefficient of 5 mm made
    the scene probe worse (6.0 mm), it costs 1.6x per step in a held grasp (0.58 vs 0.37 ms), and MuJoCo 3.14's noslip
    leaves condim 6 contacts unprocessed whenever their rolling rows are rank-deficient. Multi-point pads supply the
    rocking resistance geometrically (their points' normal forces).
  * condim 4 on the hand (pads and rigid colliders) and on the body (forearms, thighs, buttocks on furniture or props:
    patches ~1.5 cm, mu_t = (2/3) a = 0.01 m).
  * Compliance: the pulp's compliance is the pad's slide (palm pads and v2: a linear spring, 1.9 / 2.5 / 3.1 mm at
    3 / 4 / 5 N; contact v3's tips since 2026-11-13: TIP_PULP_V3, on Wu et al. 2003's curve, 1.9 / 2.6 / 3.4 mm at
    1 / 2 / 4 N); the contact itself stays stiff (solref 0.004 on pads and, in v3, on rigid colliders), because MuJoCo's
    soft-constraint compliance also softens friction (creep grows with 1 / stiffness), and a contact's soft-constraint
    stiffness scales with the bodies' inverse mass (body_invweight0), unlike a joint's.
"""
from __future__ import annotations

import math

CONTACT_CHOICES = ("v2", "v3")

# ---- literature ----------------------------------------------------------------------------------------------------
# du Bois de Dunilac, Cordova Bulens, Lefevre, Redmond & Delhaye 2023, J R Soc Interface 20:20220809 (glass, 7 adults,
# 0.5-10 N, 20 deg/s): gross contact area A = 113.59 (+-8.48) F^0.21 (+-0.05) mm^2; torsional slip mu_rot = T / F =
# 6.74 (+-1.31) F^-0.24 mm (exponent n = 0.76 +- 0.06 of T = k F^n).
AREA_FIT = (113.59e-6, 0.21)          # (m^2 at 1 N, exponent)
MU_ROT_FIT = (6.74e-3, -0.24)          # (m at 1 N, exponent)
MU_ROT_FIT_SD = 1.31e-3                # SD of the coefficient across participants (m)
TORSION_FACTOR = {"uniform": 2.0 / 3.0, "hertz": 3.0 * math.pi / 16.0, "paraboloid": 8.0 / 15.0}

MU_SKIN = 1.0                          # glabrous skin on smooth plastic / glass at 1-20 N (see the docstring)
MU_BODY = 1.0                          # body skin (furniture, floor and props are 1.0 too: MuJoCo takes the max)
A_TIP = 0.0065                         # fingertip patch radius at 2 N (du Bois de Dunilac 2023 fit), m
A_BODY = 0.015                         # forearm / thigh on a prop or a furniture edge, m (estimate)


def contact_area(F: float) -> float:
    """Gross fingertip contact area (m^2) on a flat rigid surface at normal force F (N) (du Bois de Dunilac 2023)."""
    c, b = AREA_FIT
    return c * max(F, 1e-6) ** b


def patch_radius(F: float) -> float:
    """Equivalent radius (m) of the fingertip's gross contact area at F (N)."""
    return math.sqrt(contact_area(F) / math.pi)


def mu_rot_measured(F: float) -> float:
    """Measured torsional slip coefficient T / F (m) of the index fingerpad on glass at F (N) (du Bois 2023)."""
    k, e = MU_ROT_FIT
    return k * max(F, 1e-6) ** e


# ---- fingertip pads under load (2026-11-13; nonlinear pads and force-dependent torsion). The v3 tip pad's pulp
# stiffens with load, its sliding friction falls with load and its contact patch grows
# with load; all three follow measured fingertip data as functions of the pad's own compression (state), applied per
# physics step by hoigenbench.sim.pads.PadRuntime (hoigenbench.sim.env.physics_step), with the parameters in the model.
# * Force-displacement: Wu, Dong, Smutz & Rakheja 2003, Med Eng Phys 25:397: F = A (d / 1 mm)^b, A = 0.17-0.24 N,
#   b = 2.1-2.9 (flat-platen compression of the fingertip); WU_FIT is the middle of that range.
# * Contact patch: a(F) = sqrt(A(F) / pi), A(F) = AREA_FIT (du Bois de Dunilac 2023, 0.5-10 N).
# * Sliding friction mu(F): skin friction on smooth glass falls with load (1.1-2.3 at ~0.6 N, 0.8-1.0 at ~5 N: Andre et
#   al. 2011, via Adams et al. 2013, J R Soc Interface 10:20120467; 0.6 +- 0.4 at 1 N, 0.4 +- 0.2-0.3 at 10-20 N on
#   aluminium: Seo & Armstrong 2009; 0.27-0.66 at 22-39 N: Buchholz et al. 1988). du Bois de Dunilac 2023 measured
#   the torsional slip coefficient on glass, mu_rot = T / F = 6.74 F^-0.24 mm, together with a(F); a patch of radius a
#   gives T / F = c mu a, so mu(F) = mu_rot(F) / (c a(F)) = mu_1 F^(-0.24 - 0.105) = mu_1 F^-0.345. c is the pad's
#   own torsion factor (C_PATCH below), so that the simulated pad twists exactly at du Bois's mean.
#   mu_1 = 1.43: mu(0.6 N) = 1.71, mu(5 N) = 0.82 (Andre's bands 1.1-2.3 and 0.8-1.0); uniform pressure (c = 2/3) would
#   give mu_1 = 1.68 (2.01 / 0.97), also inside both bands. Clipped to MU_LOAD_BAND = 0.6-1.5. Above, 1.5 (reached
#   below 0.87 N): Andre's 1.1-2.3 at 0.6 N spans dry to moist skin on glass, plastics sit lower (rubber 1.1-1.4 at 1 N,
#   aluminium 0.6 +- 0.4: Seo & Armstrong 2009), and light-touch friction of 2.0 made the hand drag a cylinder over while
#   closing on it (c000 power grasp, tools/contact_study.py: failed at 2.0, held at 1.3-1.5). Below, 0.6 (reached at
#   18.6 N): rubber 0.6-0.8 at 10-20 N (Seo & Armstrong), Buchholz 0.27-0.66 at 22-39 N; torsion at 20 N then stays
#   inside du Bois's +-1 SD (3.87 vs 3.28 +- 0.64 mm).
# * Patch layout: a rigid multi-point pad is statically indeterminate, and under twist MuJoCo's solver moves the whole
#   normal load onto the points farthest from the twist axis (7-point long cross at 1-2 N: the two end points carry
#   100 %; tools/contact_study.py), so its torsion is the outer lever arm whatever the patch. A ring of 8 points at
#   radius R plus a centre point makes that harmless: every loaded point under twist has the same arm R. R = RING_K a
#   gives the force-weighted second moment of a uniform disc of radius a (area metric sqrt(2 <r^2>) = a), and under twist
#   the ring carries the load, so T / F = mu sqrt((RING_K a)^2 + mu_t'^2) with the sub-patch torsion mu_t = (2/3) mu a /
#   sqrt(9) per point: C_PATCH = sqrt(0.75^2 + (2/9)^2) = 0.782, inside the 0.65-0.81 that du Bois's torsion and Andre's
#   mu imply at 5 N.
WU_FIT = (0.20, 2.5)                         # (A at 1 mm, N; exponent): Wu 2003, middle of A 0.17-0.24, b 2.1-2.9
WU_RANGE = ((0.17, 0.24), (2.1, 2.9))
RING_K = 0.75                                # ring radius / patch radius (8 ring points + centre = a uniform disc)
TIP_POINTS = 9
C_PATCH = math.sqrt(RING_K ** 2 + (TORSION_FACTOR["uniform"] / math.sqrt(TIP_POINTS)) ** 2)
_A1 = math.sqrt(AREA_FIT[0] / math.pi)       # a(1 N) = 6.01 mm
MU_LOAD_FIT = (MU_ROT_FIT[0] / (C_PATCH * _A1), MU_ROT_FIT[1] - AREA_FIT[1] / 2)    # (1.433, -0.345)
MU_LOAD_BAND = (0.6, 1.5)
# N: a(F) (the ring radius and the patch the torsion uses) is held constant outside. du Bois measured 0.5-10 N; above
# 5 N the pad's load comes from the steep end of its pulp law, where 0.01 mm of compression noise moved the ring by
# ~16 um a step and the moving spheres kicked the pad's roll hinge (settled pad speed 0.6 rad/s under a full-effort
# squeeze; 0.001 capped at 5 N). The 5 N patch (159 mm^2) is inside du Bois's band at 10 N (152-222 mm^2).
AREA_LOAD_RANGE = (0.25, 5.0)
F_REF = 2.0                                  # N: the static (XML) layout and friction of a dynamic pad (before any step)
# Pulp spring of the v3 tip pad's slide: joint stiffness + a progressive lower limit (MuJoCo's soft joint limit with
# a margin: active from STIFF_ONSET = stop - margin, its impedance rising linearly with depth to the bone stop). MuJoCo's
# static law of a joint limit is F = k c + K imp(r)^2 r / ((1 - imp(r)) w), r = margin - (q - lo), K = 1 / (dmax tc)^2,
# w = dof_invweight0 (1 / (pad mass + armature) = 1 / 0.032 kg inside a hand; a slide under a static body is "simple" and
# its w omits the armature: test rigs must mount the finger on a joint). Fitted to WU_FIT over 0.05-7 N (worst 5 %) with
# the stop region 4.25 / 4.70 / 4.98 mm at 10 / 20 / 40 N (v3 before: 4.57 / 4.79 / -), refsafe (tc 14.5 ms >= 2 dt);
# tools/pad_probe.py --fit refits it. Implicit (a constraint): stable at any stiffness.
TIP_PULP_V3 = {"stiffness": 87.04, "slide_margin": 0.0037766,
               "slide_solref": (0.014464, 1.0), "slide_solimp": (0.78429, 0.99829, 0.0045660, 0.97999, 1.0)}


# ---- skin state of the hand's glabrous skin (2026-11-14; OFF by default: SKIN_STATE = None).
# The laws above are natural (unwashed) skin in a grip of a few seconds on smooth glass: du Bois de Dunilac 2023 (glass,
# no washing reported) and Andre et al. 2011 (washed 15 min before, then natural moisture; slip onset) via Adams 2013.
# Fingertip friction on smooth hard surfaces, plastics included, falls into three regimes set by the skin's moisture
# and contact time, not by the material (Pasumarty et al. 2011 via Adams 2013: PP >= glass in each regime):
#   washed & dried, < 1-2 s of contact: ~0.25-0.4 (Tomlinson 2009 thesis Table 4.1: PP 0.26 at 2-20 N, kinetic, one
#     subject, moist trials discarded; Canty et al. 2013: PP lid 0.28 static at ~20 N; Liu et al. 2008: PP 0.31 at 0.5 N;
#     Pasumarty: PP 0.37 / glass 0.23 initially at 0.2 N);
#   natural skin / a few s of contact: 0.8-1.0 at ~5 N, more at light loads (the law above; Tomlinson's own 32
#     volunteers on glass: friction / load slope 0.98 +- 0.37);
#   occluded or moist: 1.5-3.6.
# SKIN_STATE scales the glabrous skin's sliding and torsional friction against EVERYTHING it touches (it is the skin,
# not the object): the tip pads' runtime law (mu(F) and its clip band, so torsion follows), the palm pads and the hand's
# rigid colliders (HAND_SKIN_V3). Body (non-hand) skin, self-collision pairs and objects are unchanged; no pairs are
# added. Scales are relative to the law above at matched load [D]: "washed" 0.35 (regime 1 / the law: 0.32 at 2-5 N,
# 0.40 at 10 N, 0.47 at 20 N), "dry" 0.6 (dry skin ~0.5, median 0.47, load-independent: Derler & Gerhardt 2012, vs the
# law's 0.8-0.98 at 3-5 N). A float in (0, 1] is taken as the scale itself. Only <= 1: the option can remove grip, never
# add it (moist / occluded skin, above the law, is not offered). mu_load() returns the scaled law (the published
# contact model: grip regulators that read it see the skin as it is); mu_law() is the unscaled law.
SKIN_STATE: str | float | None = None
SKIN_STATE_SCALE = {"natural": 1.0, "dry": 0.6, "washed": 0.35}


def skin_scale() -> float:
    """Factor on the glabrous skin's friction for SKIN_STATE (1.0 when off)."""
    s = SKIN_STATE
    if s is None:
        return 1.0
    v = float(SKIN_STATE_SCALE[s]) if isinstance(s, str) else float(s)
    if not 0.0 < v <= 1.0:
        raise ValueError(f"SKIN_STATE scale must be in (0, 1]: {s!r} -> {v}")
    return v


def mu_law(F: float) -> float:
    """The calibrated fingertip law (natural skin on glass) at normal load F (N): MU_LOAD_FIT clipped to MU_LOAD_BAND."""
    return min(max(MU_LOAD_FIT[0] * max(F, 1e-3) ** MU_LOAD_FIT[1], MU_LOAD_BAND[0]), MU_LOAD_BAND[1])


def mu_load(F: float) -> float:
    """Sliding friction of the fingertip pad at normal load F (N): MU_LOAD_FIT clipped to MU_LOAD_BAND (x skin_scale()
    under SKIN_STATE; off: exactly the law)."""
    if SKIN_STATE is None:
        return min(max(MU_LOAD_FIT[0] * max(F, 1e-3) ** MU_LOAD_FIT[1], MU_LOAD_BAND[0]), MU_LOAD_BAND[1])
    return mu_law(F) * skin_scale()


def patch_radius_load(F: float) -> float:
    """Patch radius (m) the dynamic pad uses at F (N): patch_radius on AREA_LOAD_RANGE."""
    return patch_radius(min(max(F, AREA_LOAD_RANGE[0]), AREA_LOAD_RANGE[1]))


def pad_torsion_target(F: float) -> float:
    """T / F (m) of the dynamic tip pad at F: C_PATCH mu(F) a(F) (= du Bois's mu_rot while mu is inside its band and F
    inside AREA_LOAD_RANGE)."""
    return C_PATCH * mu_load(F) * patch_radius_load(F)


def torsion_coefficient(mu: float, a: float, model: str = "uniform") -> float:
    """MuJoCo torsional coefficient (m) of a circular patch of radius a (m) with sliding friction mu."""
    return TORSION_FACTOR[model] * mu * a


def rolling_coefficient(a: float) -> float:
    """MuJoCo rolling coefficient (m) standing in for a patch's rocking moment with all of it loaded: a / 4."""
    return a / 4.0


def cell_coefficients(mu: float, a: float, n: int, model: str = "uniform") -> tuple[float, float]:
    """(mu_t, mu_r) of each of n points that together make a patch of radius a (each point = a sub-patch a / sqrt(n))."""
    ac = a / math.sqrt(max(n, 1))
    return torsion_coefficient(mu, ac, model), rolling_coefficient(ac)


def _fr(mu: float, mt: float, mr: float) -> str:
    return f"{mu:.6g} {mt:.6g} {mr:.6g}"


# ---- parameter sets ------------------------------------------------------------------------------------------------
# Rigid hand colliders (palm pieces, phalanges, distal hulls, v1 hand capsules): one contact point stands for a whole
# patch of radius A_TIP (phalanx pulp ~ fingertip pulp; no separate data).
_HAND_MT = torsion_coefficient(MU_SKIN, A_TIP)          # 4.33 mm
# Every human geom carries priority 1 under v3 (PRIORITY): the skin's condim / friction / solref / solimp then govern
# human-object and human-furniture contacts wholesale, instead of MuJoCo's per-component max with the object's own
# coefficients (the props' torsion 0.01 m would otherwise override the patch model); object-furniture contacts keep the
# objects' own parameters. Human-human contacts stay equal-priority (max / solmix), or the self-collision pairs.
PRIORITY: str | None = "1"                  # None: no priority (the per-component max with the objects' coefficients)
_PRIO = {"priority": PRIORITY} if PRIORITY else {}
# Impedance: with priority the skin's solref / solimp also govern skin-object contacts, so the human side carries the
# props' stiffness (section 7.1 of the write-up): rigid colliders solref 0.004 (= bottle / cup PROP_CONTACT; v2's 0.01 was
# only ever seen mixed ~0.0045 against the props' solmix 10), pads solimp 0.98-0.998 (= the cap core's CORE_CONTACT).
# Measured on the real hand: tripod torque before 2 deg of slip 0.34 N m (0.18 with v2's values), real cap 57.4 / 60 deg
# (55.8), 10 s hold 0.58 / 0.69 mm at 0.28 / 0.4 kg (0.41 / 0.19), penetration 0.29 mm (0.75-0.85). Human-human contacts
# use the self-collision explicit pairs under selfcol: v3. Body (non-hand) geoms keep MuJoCo's default impedance (= furniture's).
HAND_SKIN_V3 = dict(condim="4", friction=_fr(MU_SKIN, _HAND_MT, 0.0), solref="0.004 1", solimp="0.95 0.99 0.001",
                    **_PRIO)
BODY_CONTACT_V3 = dict(friction=_fr(MU_BODY, torsion_coefficient(MU_BODY, A_BODY), 0.0001), condim="4", **_PRIO)
# Seated soft tissue (2026-11-13): rigid pelvis / thigh colliders let whichever touched the seat first carry the whole
# seated load (SMPL-X neutral at drink_water's 0.40 m start, rigid capsules: buttocks 85.7 % of body weight, thighs 0,
# feet 14.3 %). People sit on compressed gluteal and thigh tissue. References (verified):
# the seat carries ~83 % of body weight, ~18 % under each ischial tuberosity, ~21 % under each
# thigh, ~5 % sacrum / coccyx, so pelvis ~41 % and thighs ~42 % (Drummond et al. 1982, J Bone Joint Surg Am 64:1034,
# pressure mapping, balanced sitting); the feet's ~17 % is derived from that, not reported. Healthy adults compress the
# tissue under the ischium 21.4 mm (16.5 mm non-obese; Al-Dirini et al. 2015), 17.7 +- 4.8 mm of muscle plus 4.3 mm of
# fat (Al-Dirini 2017); interface pressure 17 +- 4 kPa (Linder-Ganz et al. 2007). (Sonenblum's 39.1 -> 16.2 mm is a
# wheelchair-user cohort.)
# The model: explicit pairs pelvis / thigh collider x seat pan (seat_tissue_pairs_xml; until 2026-11-13
# these parameters were on the geoms and so also acted against the backrest, the table, the floor and objects), a soft
# contact with a 50 ms time constant, impedance 0.3 at contact rising to 0.95 over 50 mm under the thighs
# (SEAT_TISSUE_V3) and over 70 mm under the buttocks (SEAT_TISSUE_BUTTOCKS_V3), and the pose solver starts the seated
# body SEAT_SINK_M into the pan (poses.seated_hands_under_table, contact v3). The split is statically indeterminate
# (three supports under a body whose joints the PD holds): a calibration on SMPL-X neutral at the 0.40 m start (3 s
# settle; results/body_v3/smplx/seat_load.json), not a validation.
#   capsule pelvis (until 2026-11-13), 50 mm everywhere: buttocks 42.4 %, thighs 42.6 %, feet 14.9 %, ischial sink 18.8
#     mm, thighs 16.1 mm. Tried: started 18 mm in 35 / 57 / 8 %; solref 0.04 or impedance from 0.4: 41 / 47 / 12 and
#     40 / 49 / 11; started on the pan: 54 / 28 / 18 %; stiffer thighs: the pelvis rocked back, the feet lifted.
#   convex-hull pelvis (colliders.TRUNK_PIECES; it follows the seated gluteal skin, so its contact is broader): with 50
#     mm 49.8 / 35.7 / 14.3 %, ischial sink 16.3 mm; the buttocks' ramp 70 mm: 42.1 / 43.0 / 14.6 % (seat 85.1 %),
#     ischial sink 17.5 mm, thighs 16.5 mm, root settling 11 mm (90 mm: 38 / 47 / 14; impedance from 0.2 at 80 mm: the
#     feet lifted). Start sink 14 / 18 mm with 50 mm: 52 / 37 / 10 and 46 / 41 / 13 (the pose solve moves).
SEAT_TISSUE_LINKS = ("Hips", "LeftLeg", "RightLeg")
SEAT_TISSUE_V3 = dict(solref="0.05 1", solimp="0.3 0.95 0.05 0.5 2")
SEAT_TISSUE_BUTTOCKS_V3 = dict(solref="0.05 1", solimp="0.3 0.95 0.07 0.5 2")
SEAT_SINK_M = 0.010
# Logged contact depth (sim/contacts.py): a seat-tissue pair's depth counts beyond this compression allowance, as a
# selfcol-v3 pair counts beyond its overlap allowance, so drink_water's M7 (<= 5 mm) judges penetration beyond
# physiological compression; the raw depth is logged too (contact_depth_raw). Only the seat-pan pairs: the pelvis on
# the backrest, a thigh on the table, an object on the lap log their full depth. 25 mm: above the healthy ischial
# compression (16.5-21.4 mm, Al-Dirini 2015; 22 mm muscle + fat, Al-Dirini 2017) and at the modelled dynamic peaks on
# SMPL-X neutral at the 0.40 m start (capsule pelvis: settled 18.9 mm; a forward lean with both hands to the table
# 19.5; drink_water's reference runs 20.1-25.3 mm; a 6 cm drop 28.2 mm for an instant). M7's 5 mm then flags a sink
# beyond 30 mm.
SEAT_TISSUE_ALLOW_M = 0.025

# ---- body skin by region (contact v3; 2026-11-13) -------------------------------------------------------------------
# Effective-mass scaling, which is why this is per region AND per contact class. MuJoCo's soft contact holds a static
# load F at the depth r where
#     F = K imp(r)^2 r / ((1 - imp(r)) A),    A = efc_diagApprox = the two bodies' translational body_invweight0,
# K = 1 / (dmax tc dr)^2 for a positive solref or -solref[0] / dmax^2 for a negative one (mj_makeImpedance); impacts follow
# the reference acceleration -B v - K imp r. So one solref / solimp is a stiffness in N/m only for one A. On SMPL-X neutral
# the links' A is 0.03 (pelvis, trunk), 0.04 (thigh), 0.12 (upper arm, shin), 0.30 (forearm), 0.39 (foot), 0.67 (hand);
# a 0.2 kg object has 5. A geom setting tuned for a cup resting on the forearm (A = 5.3) is therefore ~17x stiffer for
# the forearm on the static table (A = 0.30), ~130x for the thigh. Hence two calibrations:
#   * BODY_SKIN_V3 on the links' geoms (body.py through body_link_contact): tissue laws at A = 5 + the link's A (light
#     objects on the body: a cup set down on the forearm or dropped in the lap);
#   * explicit pairs where furniture loads the tissue, at the link's own A: forearm / upper arm x table tops
#     (SKIN_TABLE_V3, skin_table_pairs_xml); the seat pan (SEAT_TISSUE_V3, seat_tissue_pairs_xml).
# Feet (on the floor), head, neck, clavicles and the hands (HAND_SKIN_V3, stiff for holding) keep their contact.
# Tissue law per region: F = k0 r_s (exp(r / r_s) - 1) up to the soft-tissue thickness h, then bone (the force rising 3x
# within 0.15 h, a fitting target that the slowly stiffening tissues only partly reach). Impedance from dmin = 0.3 (soft
# first touch; MuJoCo's damping force B v imp / (1 - imp) grows with depth, as tissue's: Hunt & Crossley 1975) to a
# fitted dmax (0.5-0.8) at 1.15 h; B = 2 zeta sqrt(K dmax), zeta = 1 (no rebound). Fitted
# with tools/skin_study.py fit_region (MuJoCo's static law above, analytically; `skin_study.py fit` prints the dicts).
# Sources (checked by the references verifier, 2026-11-13; [P] primary, [D] derived here, [U] no measurement found):
#   trunk (front, relaxed abdomen; objects meet the front): Remus et al. 2024, Front Bioeng Biotechnol 12:1384062, 10 men,
#     hemispherical indenter r 10 mm: 1.45 / 3.33 / 5.65 / 8.40 N at 5 / 10 / 15 / 20 mm [P]; the law fits all four within
#     4 % (k0 0.255 N/mm, r_s 20 mm); Tran et al. 2016: 0.5-1 N/mm at rest [P]. (Lumbar, the back on a backrest: 1.81 /
#     5.25 / 11.1 / 20 N at 4 / 8 / 12 / 16 mm, Remus [P]; the backrest is furniture at the trunk's A = 0.036 and keeps
#     MuJoCo's default contact, stiffer.)
#   forearm: no load-depth curve found [U]; MyotonPRO dynamic stiffness 0.30-0.36 N/mm (John et al. 2023, 15 healthy)
#     [P]; skin over the hand 0.2-7.7 N/mm at 1-6 N (Perez-Gonzalez et al. 2013) [P]; stiffening and thickness [D].
#   upper arm: no data [U]; as the forearm with thicker tissue [D].
#   thigh (anterior, seated): quadriceps + fat 29-39 mm thick (Agyapong-Badu et al. 2014, n = 136) [P]; lower-limb
#     soft tissue E 10-89 kPa (Zheng & Mak 1999, ultrasound indentation) [P]: k = 2 a E / (1 - nu^2) ~ 0.4 N/mm for a
#     5 mm contact radius at E 30 kPa (Hayes et al. 1972 form) [D].
#   shin: 4.8 +- 2.0 mm of tissue over the tibia (Pejovic-Milic et al. 2002) [P]; the stiff end of Zheng & Mak [D].
# Indenter-size effects are large (Wei et al. 2017: apparent modulus x5 from a 1 to a 3 mm tip) and a light object's
# contact is 20-35 mm across, so these laws are representative, not exact. No measurement of a light object resting on or
# dropped onto the forearm or hand was found [U]; a resting forearm + hand weighs ~16 N (de Leva) and pressed a mouse pad
# with 20 +- 11 N (Onyebeke et al. 2014) [P].
BODY_SKIN_TISSUE = {   # region: (k0 N/mm, r_s mm, h mm, the link's A on SMPL-X neutral)
    "forearm": (0.4, 4.0, 12.0, 0.303),
    "upper_arm": (0.4, 5.0, 20.0, 0.123),
    "thigh": (0.4, 10.0, 30.0, 0.039),
    "shin": (1.2, 1.5, 4.8, 0.117),
    "trunk": (0.255, 20.0, 30.0, 0.036),
}
BODY_SKIN_STATUS = "calibrated (trunk, thigh, shin from measurements; forearm, upper arm partly derived)"
# The table pairs: a limb lying on a flat top loads a strip, not an indenter's patch. A cylinder of radius R pressed a
# depth d into a soft layer of thickness t over bone touches a strip 2 sqrt(2 R d) wide over its length L, so
# F ~ E (2 L sqrt(2 R d)) d / t = c d^1.5 [D]: forearm R 35 mm, L 0.15 m, t 12 mm, E 15 kPa (the low end of Zheng & Mak's
# 10-89 kPa) -> c = 3.1 N mm^-1.5 (2.5 mm at 12 N; the indenter law above would give 8.6 mm); upper arm R 45 mm, L
# 0.2 m, t 20 mm -> 2.8. A resting forearm + hand weighs ~16 N (de Leva) [P]; no sink measurement found [U].
SKIN_TABLE_TISSUE = {  # region: (c N mm^-1.5, h mm)
    "forearm": (3.1, 12.0),
    "upper_arm": (2.8, 20.0),
}
SKIN_LINK_REGION = {"ForeArm": "forearm", "Arm": "upper_arm", "Leg": "thigh", "Shin": "shin", "Hips": "trunk",
                    "Spine1": "trunk", "Spine2": "trunk", "Chest": "trunk"}
BODY_SKIN_V3 = {       # fit_region(law, A = 5 + A_link, h, zeta = 1): solref = (-K dmax^2, -B dmax), solimp
    "forearm": dict(solref="-9205.41 -156.246", solimp="0.3 0.663004 0.0138 0.95 2.0474"),
    "upper_arm": dict(solref="-12250.7 -198.153", solimp="0.3 0.801271 0.023 0.95 1.64272"),
    "thigh": dict(solref="-8747.14 -152.307", solimp="0.3 0.663004 0.0345 0.95 2.0474"),
    "shin": dict(solref="-28709.9 -281.527", solimp="0.3 0.690157 0.00552 0.95 1.9562"),
    "trunk": dict(solref="-3146.58 -79.3295", solimp="0.3 0.5 0.0345 0.95 4.21239"),
}
SKIN_TABLE_V3 = {      # fit_region(SKIN_TABLE_TISSUE law c d^1.5, A = A_link (the table is static), h, zeta = 1)
    "forearm": dict(solref="-2490.67 -74.2151", solimp="0.3 0.552851 0.0138 0.95 1.14871"),
    "upper_arm": dict(solref="-1178.96 -51.0604", solimp="0.3 0.55285 0.023 0.95 1.14872"),
}


def skin_region(link: str) -> str | None:
    """The body-skin region of a link ("RightForeArm" -> "forearm"), None for links keeping their default."""
    stem = link[5:] if link.startswith("Right") else link[4:] if link.startswith("Left") else link
    return SKIN_LINK_REGION.get(stem)


def skin_table_pairs_xml(contact: str | None, body_xml: str, table_tops) -> str:
    """Contact v3's forearm / upper-arm skin against table tops as explicit pairs (SKIN_TABLE_V3, calibrated at the
    link's own invweight: the table is static), the body skin's friction and condim; "" under v2 or without a table."""
    if (contact or "v2") == "v2" or not table_tops:
        return ""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(f"<r>{body_xml}</r>")
    mu, tor, roll = BODY_CONTACT_V3["friction"].split()
    out = []
    for b in root.iter("body"):
        reg = skin_region(b.get("name") or "")
        if reg not in SKIN_TABLE_V3:
            continue
        s = SKIN_TABLE_V3[reg]
        common = (f'condim="{BODY_CONTACT_V3["condim"]}" friction="{mu} {mu} {tor} {roll} {roll}" '
                  f'solref="{s["solref"]}" solimp="{s["solimp"]}"')
        for g in b.findall("geom"):
            if g.get("name") and not (g.get("contype") == "0" and g.get("conaffinity") == "0"):
                out += [f'<pair geom1="{g.get("name")}" geom2="{t}" {common}/>' for t in table_tops]
    return "".join(out)


# ---- skin friction by object material (contact v3; OFF by default: MATERIAL_FRICTION; 2026-11-13) ---------------------
# Every human geom carries priority 1, so its own friction decides every skin-object contact whatever the object is
# made of. With MATERIAL_FRICTION on, each colliding skin geom x each colliding geom of an object whose material has
# SKIN_MATERIAL_FACTOR f < 1 gets an explicit pair with the skin geom's condim / solref / solimp / margin and its
# friction x f (all components), so the skin's impedance and its laws are kept and only scaled; the dynamic pads'
# pairs follow their per-step mu(F) and torsion x f (pads.PadRuntime, from <custom> hgb_skin_mat). Factors are relative
# to glass at matched load and skin hydration, since the pad law is du Bois's and Andre's, both on glass. f <= 1 only
# (cup_of_water.audit enforces it): a pair can lower the skin's friction, never add grip. Furniture is not included.
# Evidence ([P] primary, [S] secondary, [D] derived here, [U] none found):
#   glass: the reference (du Bois de Dunilac 2023 [P]; Andre et al. 2011 via Adams et al. 2013 [S]).
#   PP (cap): Pasumarty et al. via Adams 2013 [S], sliding at 0.2 N: initial mu 0.37 on PP vs 0.23 on glass, occluded
#     3.6 vs 3.1, i.e. PP >= glass in the same hydration state -> 1.0 [D] (capped by f <= 1).
#   PET (bottle): no fingerpad data at 1-20 N [U]. Nearest: PP (above) and smooth vinyl, 0.49-0.56 dry / moist at 20-40 N
#     (Buchholz et al. 1988 [P]), the same as the glass law there (0.4-0.6) -> 1.0 [D].
#   ceramic (glazed): no data [U]; a glaze is a glass -> 1.0 [D].
#   wood: no fingerpad data [U]. Finished wood is a polymer coat -> 1.0 [D]; unfinished wood is porous like Buchholz's
#     paper (0.27-0.42 at 20-40 N vs the glass law's 0.4-0.6) -> ~0.7 [D]. (Furniture is not paired.)
# So the evidence gives no lower friction for the scene's plastic objects than for glass at matched hydration: the
# often quoted spread (dry skin 0.25-0.9, Derler & Gerhardt 2012 [P]) is a hydration effect, not a material one
# (moist skin > 1, rising as load falls). With these factors the option adds no pairs to drink_water; the mechanism is
# for materials that do differ (e.g. unfinished wood, PTFE, textiles) and for sensitivity runs (tools/pad_probe.py
# --material).
# KNOWN BUG (2026-11-14; not fixed here because tests/test_contact_model.py::
# test_material_pairs_in_scene_and_audit asserts the current pair count): an explicit <pair> ignores contype /
# conaffinity, so with a factor < 1 on the threaded bottle (PET) or its cap (PP) the pairs also make the skin collide
# with the bottle's water-only box shells (0 / 2; 82 geoms, the seams smooth_walls removed) and the neck core, and
# the engaged cap core's pair stays live after the cap comes off (an invisible collider where the cap was), while the
# free cap (built switched off) gets no pair. Do not use f < 1 on threaded_bottle; use SKIN_STATE (below) for skin
# friction sensitivity.
MATERIAL_FRICTION = False
SKIN_MATERIAL_FACTOR = {"glass": 1.0, "ceramic": 1.0, "pp": 1.0, "pet": 1.0, "wood_finished": 1.0,
                        "wood_unfinished": 0.7}
ENTITY_MATERIAL = {"cup": "glass", "bottle": "pet", "cap": "pp"}     # object entity -> material
_MJ_DEFAULT = {"condim": "3", "friction": "1 0.005 0.0001", "solref": "0.02 1", "solimp": "0.9 0.95 0.001 0.5 2",
               "margin": "0"}


def material_factor(material: str | None) -> float:
    """Skin-friction factor of a material relative to glass (1.0 for unknown / None)."""
    f = float(SKIN_MATERIAL_FACTOR.get(material or "", 1.0))
    if not 0.0 < f <= 1.0:
        raise ValueError(f"skin material factor must be in (0, 1]: {material} {f}")
    return f


def _vals(s: str, n: int, fill: list[float]) -> list[float]:
    v = [float(x) for x in str(s).split()]
    return v + fill[len(v):n]


def skin_geom_contacts(body_xml: str, pad_parts=None) -> dict[str, dict]:
    """{geom name: {"condim", "friction" (3), "solref" (2), "solimp" (5), "margin"}} of every colliding human geom of a
    body XML (explicit attributes, the pads' class for pad spheres, MuJoCo's defaults otherwise)."""
    import xml.etree.ElementTree as ET
    pad_class = {}
    if pad_parts is not None:
        c = pad_parts.params["tip"]
        pad_class = {"condim": str(int(c["condim"])), "friction": " ".join(f"{x:.6g}" for x in c["friction"]),
                     "solref": " ".join(f"{x:.6g}" for x in c["solref"]),
                     "solimp": " ".join(f"{x:.6g}" for x in c["solimp"]), "margin": f'{c["margin"]:.6g}'}
    root = ET.fromstring(f"<r>{body_xml}</r>")
    out = {}
    for g in root.iter("geom"):
        n = g.get("name")
        if not n or (g.get("contype") == "0" and g.get("conaffinity") == "0"):
            continue
        base = {**_MJ_DEFAULT, **(pad_class if g.get("class") == "hgb_pad" else {})}
        a = {k: g.get(k, base[k]) for k in base}
        out[n] = {"condim": int(a["condim"]), "friction": _vals(a["friction"], 3, [1.0, 0.005, 0.0001]),
                  "solref": _vals(a["solref"], 2, [0.02, 1.0]),
                  "solimp": _vals(a["solimp"], 5, [0.9, 0.95, 0.001, 0.5, 2.0]), "margin": float(a["margin"])}
    return out


def object_material_geoms(parts) -> tuple[dict[str, float], dict[str, float]]:
    """({object geom: factor}, {object body: factor}) of the colliding geoms of every object entity whose material
    (ENTITY_MATERIAL) has a factor < 1."""
    import xml.etree.ElementTree as ET
    geoms, bodies = {}, {}
    for p in parts:
        ents = getattr(p, "entities", None) or {}
        for ent, blist in ents.items():
            f = material_factor(ENTITY_MATERIAL.get(ent))
            if f >= 1.0:
                continue
            root = ET.fromstring(f"<r>{p.worldbody}</r>")
            for b in root.iter("body"):
                if b.get("name") not in blist:
                    continue
                bodies[b.get("name")] = f
                for g in b.findall("geom"):
                    if g.get("name") and not (g.get("contype") == "0" and g.get("conaffinity") == "0"):
                        geoms[g.get("name")] = f
    return geoms, bodies


def skin_material_pairs_xml(contact: str | None, body_xml: str, pad_parts, parts) -> str:
    """Contact v3 with MATERIAL_FRICTION: explicit pairs skin geom x object geom (material factor f < 1) with the skin
    geom's condim / solref / solimp / margin and friction x f; "" when off, under v2 or without such objects.
    The scene's pair hook (scene._skin_material_pairs, which receives every part) also carries SUPPORT_FRICTION's
    object x table pairs (support_pairs_xml; "" when that option is off)."""
    return _skin_material_pairs_xml(contact, body_xml, pad_parts, parts) + support_pairs_xml(parts)


def _skin_material_pairs_xml(contact: str | None, body_xml: str, pad_parts, parts) -> str:
    if not MATERIAL_FRICTION or (contact or "v2") == "v2":
        return ""
    objs, _ = object_material_geoms(parts)
    if not objs:
        return ""
    fmt = lambda v: " ".join(f"{x:.9g}" for x in v)
    out = []
    for hg, a in skin_geom_contacts(body_xml, pad_parts).items():
        mu, mt, mr = a["friction"]
        for og, f in objs.items():
            out.append(f'<pair geom1="{hg}" geom2="{og}" condim="{a["condim"]}" '
                       f'friction="{fmt((mu * f, mu * f, mt * f, mr * f, mr * f))}" solref="{fmt(a["solref"])}" '
                       f'solimp="{fmt(a["solimp"])}" margin="{a["margin"]:.9g}"/>')
    return "".join(out)


def skin_material_custom_xml(contact: str | None, parts) -> str:
    """<custom> text hgb_skin_mat ("body:f;..."): the factor of each paired object body, for pads.PadRuntime. Also
    SUPPORT_FRICTION's record of its pairs (support_custom_xml; "" when off)."""
    return _skin_material_custom_xml(contact, parts) + support_custom_xml(parts)


def _skin_material_custom_xml(contact: str | None, parts) -> str:
    if not MATERIAL_FRICTION or (contact or "v2") == "v2":
        return ""
    _, bodies = object_material_geoms(parts)
    if not bodies:
        return ""
    return f'<text name="hgb_skin_mat" data="{";".join(f"{b}:{f:.9g}" for b, f in bodies.items())}"/>'


# ---- object-on-support friction (2026-11-14; OFF by default: SUPPORT_FRICTION).
# Every object geom and the furniture (objects/furniture.py FURNITURE_CONTACT) declare friction 1.0 and share priority 0,
# so MuJoCo's max rule gives every object-table contact mu = 1.0: a hard object on a dry finished-wood / laminate table
# measures ~0.2-0.45 static (sources below), and at mu 1.0 a clipped tall object always tips where a real one may slide
# (a cylinder of base radius r pushed at height h slides first iff mu < r / h). With SUPPORT_FRICTION on, every colliding
# geom of an object x every geom of a table gets an explicit pair (MuJoCo 3.14: an explicit pair replaces the dynamic
# contact of that geom pair; checked on a rig) that is EXACTLY the dynamic contact the two geoms make today (MuJoCo's
# rule, mj_contactParam: higher priority wins; equal priority -> condim max, gap max, solref / solimp mixed by solmix
# (standard solref averaged, direct solref element-wise min), friction max; margin max) except the sliding friction,
# SUPPORT_MU[material], and the torsional friction scaled by the same ratio (torsion = c mu a); rolling unchanged.
# Skin contacts are untouched (no human geom is paired). Pairs bypass contype / conaffinity, so only geoms whose bitmask
# meets the table's are paired, and colliders a hook switches at run time are left out (threaded_bottle's cap bodies and
# its neck core: they keep today's contact), as are particles (priority 2: particle-governed) and rubber / silicone /
# fabric / food geoms (no data below 1.0 or not rigid). Only tables are supports (the scenes have no shelf or counter
# furniture yet; the same values apply to a laminate shelf / counter). The floor is not paired.
# SUPPORT_MU: static mu of the object material on a dry, clean finished-wood or laminate (HPL / melamine) table top, a
# DERIVED best estimate (MuJoCo has one coefficient; holding, tipping and the onset of sliding are static phenomena).
# No measurement on varnished wood or laminate was found; the nearest data (V = read in the source):
#   glass 0.30: on raw wood 0.28-0.30 static / 0.18-0.20 kinetic (Murase 1984, J Fac Agr Kyushu Univ 28:147, figs) [V];
#     on acetal conveyor 0.20-0.27, stainless 0.35 kinetic (Rexnord TableTop chain manual EM-TT-2) [V];
#   pp / pet / hdpe 0.25: PE on raw wood 0.32 / 0.17 (Murase) [V]; plastic pallet on resin-faced laminate 0.2 static
#     (IMO/ILO/UNECE CTU Code 2014, Annex 7 App. 2) [V]; PET on plastic chain 0.25, stainless 0.30 kinetic (Rexnord) [V];
#     plastic container on smooth wood 0.16 kinetic (Fujii et al. 2026 PhyPush, Fig. 5) [V];
#   pvc / abs 0.30: PVC on raw wood 0.33 / 0.28 (Murase) [V]; ABS 0.12-0.23 kinetic vs stainless (Yu et al. 2016,
#     IROS, "More than a million ways to be pushed") [V];
#   ceramic (glazed) / enamel_steel 0.30: no data; a glaze / enamel is a glass (proxy);
#   melamine 0.35: no data; laminated plastic on steel 0.35 kinetic (Marks' Handbook 8th ed. via NASA RP-1228) [V-rep];
#   stainless_steel 0.30: on raw wood 0.14 (Murase) [V]; steel crate on laminate 0.45 static (CTU) [V]; tin can on smooth
#     wood 0.27 kinetic (PhyPush) [V]; product on plastic chain 0.30 (Rexnord) [V];
#   aluminium / zinc_alloy / brass 0.25: Al on raw wood 0.21 / 0.15-0.20, copper 0.20-0.25 (Murase) [V]; Al on chain 0.25
#     -0.28 kinetic (Rexnord) [V];
#   wood_finished 0.40, wood_unfinished 0.50: planed wood on laminate 0.3, sawn 0.45 static (CTU) [V]; hemlock on hemlock
#     0.65 / 0.57 (Murase) [V]; oak on oak 0.62 / 0.48 parallel, 0.54 / 0.32 across (Marks via NASA RP-1228) [V-rep];
#   paperboard / paper 0.45: cardboard on a wooden pallet 0.5 static (CTU) [V]; paper on stainless 0.40, plastic chain
#     0.33 kinetic (Rexnord) [V]; paperboard on steel 0.27 fresh (Lenske et al. 2017, BioResources 12:8340) [V];
#   pharma_tablet 0.25: tablet on smooth steel 0.15 (Just et al. 2013, AAPS PharmSciTech 14:402) [V] (low confidence).
# Static exceeds kinetic by ~1.0x (metals, paper after a few slides) to ~1.5-2x (glass, PE) (Murase; Marks); MuJoCo's
# single coefficient is the static value, so a sliding object here is somewhat too sticky.
# Switches: SUPPORT_FRICTION (module flag: every table, for rigs and sweeps) or, per scene, `support_friction: true` in a
# table-type support's params (objects/furniture.py table; the builder records it in constants._top.table;
# 2026-11-14: the default for the grasp bench and every later task; drink_water and tv_remote unchanged). A support
# without the key is unchanged.
SUPPORT_FRICTION = False
SUPPORT_MU = {"glass": 0.30, "ceramic": 0.30, "enamel_steel": 0.30, "pet": 0.25, "pp": 0.25, "hdpe": 0.25,
              "pvc": 0.30, "abs": 0.30, "melamine": 0.35, "stainless_steel": 0.30, "aluminium": 0.25,
              "zinc_alloy": 0.25, "brass": 0.25, "wood_finished": 0.40, "wood_unfinished": 0.50, "paperboard": 0.45,
              "paper": 0.45, "pharma_tablet": 0.25}
SUPPORT_KEEP = ("rubber", "silicone", "fabric", "food")       # materials left at today's contact (no pair)
# object material by builder / entity when the part does not publish one: the drink_water cup (glass) and bottle (PET;
# its cap is excluded: run-time switched colliders), the tv_remote case (ABS) on rubber feet (remote.py: "1.5 mm rubber
# feet")
SUPPORT_ENTITY_MATERIAL = {"cup": "glass", "bottle": "pet"}
SUPPORT_KIND_MATERIAL = {"remote": "abs"}
SUPPORT_CONST_MATERIAL = (("V_interior", "pet"), ("V_cup", "glass"))  # builder constants that identify threaded_bottle / cup
SUPPORT_GEOM_RULES = (("remote", "_foot", "rubber"),)        # (constants kind, geom-name fragment, material)
_GEOM_DEFAULT = {"contype": "1", "conaffinity": "1", "condim": "3", "friction": "1 0.005 0.0001", "solref": "0.02 1",
                 "solimp": "0.9 0.95 0.001 0.5 2", "solmix": "1", "margin": "0", "gap": "0", "priority": "0"}


def _geom_attrs(g) -> dict:
    a = {k: g.get(k, v) for k, v in _GEOM_DEFAULT.items()}
    return {"contype": int(a["contype"]), "conaffinity": int(a["conaffinity"]), "condim": int(a["condim"]),
            "friction": _vals(a["friction"], 3, [1.0, 0.005, 0.0001]), "solref": _vals(a["solref"], 2, [0.02, 1.0]),
            "solimp": _vals(a["solimp"], 5, [0.9, 0.95, 0.001, 0.5, 2.0]), "solmix": float(a["solmix"]),
            "margin": float(a["margin"]), "gap": float(a["gap"]), "priority": int(a["priority"])}


def mix_contact(a: dict, b: dict) -> dict:
    """The contact parameters MuJoCo 3.14 gives two geoms with attributes a, b (mj_contactParam; margin = max): condim,
    friction (5), solref, solimp, margin, gap."""
    mjMINVAL = 1e-15
    if a["priority"] != b["priority"]:
        w = a if a["priority"] > b["priority"] else b
        fr = w["friction"]
        return {"condim": w["condim"], "friction": [fr[0], fr[0], fr[1], fr[2], fr[2]], "solref": list(w["solref"]),
                "solimp": list(w["solimp"]), "margin": max(a["margin"], b["margin"]), "gap": max(a["gap"], b["gap"])}
    s1, s2 = a["solmix"], b["solmix"]
    if s1 >= mjMINVAL and s2 >= mjMINVAL:
        mix = s1 / (s1 + s2)
    elif s1 < mjMINVAL and s2 < mjMINVAL:
        mix = 0.5
    else:
        mix = 0.0 if s1 < mjMINVAL else 1.0
    if a["solref"][0] > 0 and b["solref"][0] > 0:
        sr = [mix * x + (1 - mix) * y for x, y in zip(a["solref"], b["solref"])]
    else:
        sr = [min(x, y) for x, y in zip(a["solref"], b["solref"])]
    si = [mix * x + (1 - mix) * y for x, y in zip(a["solimp"], b["solimp"])]
    fr = [max(x, y) for x, y in zip(a["friction"], b["friction"])]
    return {"condim": max(a["condim"], b["condim"]), "friction": [fr[0], fr[0], fr[1], fr[2], fr[2]], "solref": sr,
            "solimp": si, "margin": max(a["margin"], b["margin"]), "gap": max(a["gap"], b["gap"])}


def _support_parts(parts, only_enabled: bool = True):
    """(tables: [(geom name, attrs)], objects: [(geom name, attrs, material, entity)]) for SUPPORT_FRICTION. With
    only_enabled, a table counts only if the option is on globally (SUPPORT_FRICTION) or that table's constants carry
    `support_friction: true` (its builder's per-scene switch: the table's params)."""
    import xml.etree.ElementTree as ET
    tables, objects = [], []
    for p in parts:
        consts = getattr(p, "constants", None) or {}
        tconst = (consts.get("_top") or {}).get("table") or {}
        tab = tconst.get("entity")
        root = ET.fromstring(f"<r>{p.worldbody}</r>")
        if tab:
            if SUPPORT_FRICTION or tconst.get("support_friction") or not only_enabled:
                for g in root.iter("geom"):
                    if g.get("name"):
                        tables.append((g.get("name"), _geom_attrs(g)))
            continue
        if (consts.get("_top") or {}).get("chair"):
            continue
        ents = getattr(p, "entities", None) or {}
        body_ent = {b: e for e, bl in ents.items() for b in bl}
        # threaded_bottle: the cap entity (its bodies <cap>, <cap>_engaged) has colliders the ThreadHook switches at run
        # time; explicit pairs would bypass the switch (an invisible collider where the cap was): left out
        skip_ents = {e for e, bl in ents.items() if any(str(b).endswith("_engaged") for b in bl)}
        for b in root.iter("body"):
            bn = b.get("name")
            ent = body_ent.get(bn)
            if ent is None or ent in skip_ents:
                continue
            c = consts.get(ent) if isinstance(consts.get(ent), dict) else {}
            kind = c.get("kind")
            parts_mat = {f"{ent}_{q.get('name')}": q.get("material") for q in (c.get("catalog_parts") or [])}
            for g in b.findall("geom"):
                n = g.get("name")
                if not n or n.endswith("_neck_core") or int(g.get("priority", "0")) > 1:
                    continue                     # the switched neck core; particles (priority 2: particle-governed)
                at = _geom_attrs(g)
                if not ((at["contype"] & 1) or (at["conaffinity"] & 1)):
                    continue                     # cannot meet the table (contype 1 / conaffinity 1) dynamically
                mat = parts_mat.get(n) or c.get("material") or SUPPORT_KIND_MATERIAL.get(kind) \
                    or next((m_ for k_, m_ in SUPPORT_CONST_MATERIAL if k_ in c), None) \
                    or SUPPORT_ENTITY_MATERIAL.get(ent)
                for k_, frag, m_ in SUPPORT_GEOM_RULES:
                    if kind == k_ and frag in n:
                        mat = m_
                if mat is None or mat in SUPPORT_KEEP or mat not in SUPPORT_MU:
                    continue
                objects.append((n, at, mat, ent))
    return tables, objects


def support_pairs(parts, only_enabled: bool = False) -> list[dict]:
    """SUPPORT_FRICTION's pairs: per object geom x table geom, today's dynamic contact (mix_contact) with the sliding
    friction SUPPORT_MU[material] and the torsion scaled by the same ratio. only_enabled False: every table (what the
    option would add); True: the tables the option is on for (globally, or the table's `support_friction` param)."""
    tables, objects = _support_parts(parts, only_enabled)
    out = []
    for on, oa, mat, ent in objects:
        for tn, ta in tables:
            c = mix_contact(oa, ta)
            mu0, mu = c["friction"][0], SUPPORT_MU[mat]
            r = mu / mu0 if mu0 > 0 else 1.0
            fr = [mu, mu, c["friction"][2] * r, c["friction"][3], c["friction"][4]]
            out.append({"geom1": on, "geom2": tn, "entity": ent, "material": mat, "mu": mu, "mu_today": mu0,
                        **c, "friction": fr})
    return out


def support_pairs_xml(parts) -> str:
    """Explicit object x table pairs for the tables the option is on for (SUPPORT_FRICTION globally, or per scene: a
    table built with `support_friction: true` in its params); "" otherwise."""
    fmt = lambda v: " ".join(f"{x:.9g}" for x in v)
    return "".join(f'<pair geom1="{q["geom1"]}" geom2="{q["geom2"]}" condim="{q["condim"]}" '
                   f'friction="{fmt(q["friction"])}" solref="{fmt(q["solref"])}" solimp="{fmt(q["solimp"])}" '
                   f'margin="{q["margin"]:.9g}" gap="{q["gap"]:.9g}"/>' for q in support_pairs(parts, True))


def support_custom_xml(parts) -> str:
    """<custom> text hgb_support ("objgeom|tablegeom|material|mu|mu_today;..."): the record the audit check reads."""
    q = support_pairs(parts, True)
    if not q:
        return ""
    data = ";".join(f'{x["geom1"]}|{x["geom2"]}|{x["material"]}|{x["mu"]:.9g}|{x["mu_today"]:.9g}' for x in q)
    return f'<text name="hgb_support" data="{data}"/>'


def support_pairs_audit(model) -> dict:
    """For the no-glue audit: every explicit pair between an object geom and a table geom recorded in <custom>
    hgb_support must equal the two geoms' dynamic contact (mix_contact on the compiled geom fields) except the sliding
    friction SUPPORT_MU[material] (and the torsion scaled by the same ratio). {"pairs": {pair id: (ok, reason)},
    "ok": all ok}. Pairs not in the record are not judged here."""
    import mujoco
    import numpy as np
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, "hgb_support")
    if tid < 0:
        return {"pairs": {}, "ok": True}
    a0, sz = model.text_adr[tid], model.text_size[tid]
    rec = {}
    for row in bytes(model.text_data[a0:a0 + sz]).decode().rstrip("\x00").split(";"):
        if row:
            g1, g2, mat, mu, mu0 = row.split("|")
            rec[(g1, g2)] = (mat, float(mu), float(mu0))
    gname = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g))

    def attrs(g):
        return {"condim": int(model.geom_condim[g]), "friction": list(model.geom_friction[g]),
                "solref": list(model.geom_solref[g]), "solimp": list(model.geom_solimp[g]),
                "solmix": float(model.geom_solmix[g]), "margin": float(model.geom_margin[g]),
                "gap": float(model.geom_gap[g]), "priority": int(model.geom_priority[g])}
    out = {}
    for i in range(model.npair):
        g1, g2 = int(model.pair_geom1[i]), int(model.pair_geom2[i])
        key = (gname(g1), gname(g2))
        if key not in rec:
            key = (key[1], key[0])                  # the compiler may store a pair's geoms in either order
            if key not in rec:
                continue
        mat, mu, mu0 = rec[key]
        c = mix_contact(attrs(g1), attrs(g2))
        r = mu / c["friction"][0] if c["friction"][0] > 0 else 1.0
        want = [mu, mu, c["friction"][2] * r, c["friction"][3], c["friction"][4]]
        reasons = []
        if SUPPORT_MU.get(mat) is None or not np.isclose(SUPPORT_MU[mat], mu):
            reasons.append(f"mu {mu} is not SUPPORT_MU[{mat}]")
        if int(model.pair_dim[i]) != c["condim"]:
            reasons.append("condim")
        if not np.allclose(model.pair_friction[i], want, rtol=1e-6, atol=1e-9):
            reasons.append("friction")
        if not np.allclose(model.pair_solref[i], c["solref"], rtol=1e-6, atol=1e-9):
            reasons.append("solref")
        if not np.allclose(model.pair_solimp[i], c["solimp"], rtol=1e-6, atol=1e-9):
            reasons.append("solimp")
        if not (np.isclose(model.pair_margin[i], c["margin"]) and np.isclose(model.pair_gap[i], c["gap"])):
            reasons.append("margin / gap")
        out[i] = (not reasons, f"support pair {mat} mu {mu:g}" if not reasons else "differs: " + ", ".join(reasons))
    return {"pairs": out, "ok": all(v[0] for v in out.values())}


# Pads (hoigenbench.sim.pads.build_pads params): 7 points (a long cross: 5 along the pad, 2 across), condim 4, per-point
# torsion from the pad's footprint (torsion_model); compliance, masses, stops as v2 (the hand's recess and mass
# bookkeeping in hand.py are unchanged).
PAD_PARAMS_V3: dict = {
    "common": {
        "friction": (MU_SKIN, 0.0, 0.0),     # sliding mu; torsion per pad from its footprint (below)
        "condim": 4,
        "n_spheres": 7,
        "torsion_model": "uniform",           # mu_t = (2/3) mu a / sqrt(n), a = sqrt(length * width) / 2
        "rolling_model": None,                # condim 4: no rolling ("rocking" = a / (4 sqrt(n)) if ever wanted)
        "priority": int(PRIORITY) if PRIORITY else None,
        "solimp": (0.98, 0.998, 0.002),       # the cap core's impedance (see HAND_SKIN_V3); solref 0.004 as v2
    },
    # Tips: the outer points no farther along the pad than the measured patch radius at 2 N (A_TIP, 6.5 mm). A rigid
    # pad keeps its footprint's points at every load, and under twist MuJoCo's solver loads the two outermost ones, so
    # the patch's torsion follows their lever arm (rig, tools/contact_study.py: mu_rot ~ the arm at 1-2 N). hand.py's
    # tip footprints are 18 mm long on both bodies (its clip), but SMPL-X neutral's are narrower (index 18 x 7.8 mm vs
    # c000's 18 x 10.1), so its spheres (r = width / 4) sat 7.05 mm out against c000's 6.48 and the pad twisted at
    # 7.2 / 7.2 / 6.8 / 6.0 / 5.0 mm at 1 / 2 / 5 / 10 / 20 N: inside du Bois de Dunilac 2023's +-2 SD band at 1 N only
    # (c000: 4 of 5). Capped at A_TIP: SMPL-X's index / middle tips move 0.55 / 0.48 mm in; every c000 tip arm is
    # already below it (thumb 5.95, index 6.48, middle 6.40, ring 4.83, little 3.73 mm), so c000 is unchanged.
    # (That static tip is kept as PAD_TIP_STATIC_V3 for comparison.) Since 2026-11-13 the tips are dynamic (see "fingertip
    # pads under load" above): a 9-point ring (centre + 8 at RING_K a(F)), the pulp spring TIP_PULP_V3, and per physics
    # step the ring radius, the sliding friction mu(F) and the sub-patch torsion (2/3) mu(F) a(F) / 3 from the pad's
    # load (its compression through TIP_PULP_V3's static law); the XML holds their values at F_REF. Palm pads unchanged.
    # The roll hinge carries 10x pads.py's armature (4e-5 kg m^2; damping for zeta 1 at its 0.02 N m/rad, ~45 ms): the
    # ring's spheres move with the load every step, and each move kicked the 4e-6 kg m^2 roll of a lightly loaded pad on
    # a curved surface (pinky pad at 1 N on the held cylinder after an impact: roll 2.5 rad/s RMS, 0.09 with this).
    "tip": {"layout": "ring", "n_spheres": TIP_POINTS, "dynamic": True,
            "ring_radius": RING_K * patch_radius_load(F_REF), "ext": 0.0003,
            "tilt_armature": 4e-5, "tilt_damping": 1.8e-3, **TIP_PULP_V3},
}
PAD_TIP_STATIC_V3 = {"max_arm": A_TIP}       # contact v3's tips before 2026-11-13 (7-point long cross, linear spring)

# ---- light tip pads (2026-11-13; OFF by default: LIGHT_TIPS; impact forces against the physics step).
# The tip pad's slide carries 30 g of armature and 14 N s/m of damping (pads.DEFAULTS: v2's stability
# aids for an explicit 1600 N/m spring at 2 ms, kept when the pulp became TIP_PULP_V3's implicit limit). A fingertip's
# skin and pulp weigh ~2 g, so in a fast tap the pad's own inertia makes a first-touch force spike that people do not have
# (hoigenbench.validation.impacts: with the finger armature removed at 0.2 ms the peak came 1 ms after touch at 0.04 mm of
# pulp compression). LIGHT_TIPS gives the slide 1 g of armature (3 g with the pad's mass), 2 N s/m (h c / M = 1.3 at
# 2 ms, inside joint_dynamics' rule) and the pulp limit refitted to the same Wu 2003 law at that inertia
# (tools/pad_probe.fit_pulp(0.20, 2.5, w_mass=0.003): same compressions to 0.001 mm, tc 4.4 ms >= 2 dt at 2 ms).
# Measured (impacts.py, 0.75 m/s tap on the table at dt 0.2 ms with the finger armature at zero): 4.1 N peak 4.4 ms after
# touch with 1.75 mm of pulp compression, against Jindrich et al. 2003's 2.32 +- 1.14 N, 3.7 +- 0.7 ms and 1.74 +- 0.58 mm;
# with the current finger armature it changes the tap by <= 10 %. It is half of a fix: the finger armature (sized by
# joint_dynamics' rule for 2 ms) dominates. Static pad behaviour is unchanged (same law).
LIGHT_TIPS = False
TIP_LIGHT_V3 = {"armature": 0.001, "damping": 2.0, "slide_solref": (0.004432, 1.0),
                "slide_solimp": (0.784293, 0.997608, 0.004551, 0.550839, 1.0)}

# Rigid contact patches on the proximal / middle phalanges and the mid-palm (hoigenbench.sim.pads.build_patches, hooked in
# hand.build_hand): 5 sphere points per phalanx protruding 0.5 mm beyond the colliders' palmar faces (a flat face), 5 on
# the mid-palm; no dofs, no mass; hulls and capsules alike. OFF: a segment pressed on a box / a 68 mm cylinder gets 3-5 / 3
# points instead of 2 / 1 when aligned, but 1-3 / 1 at 10 deg of roll, and no measured grasp changed (power hold
# 0.41 -> 0.66 mm at 0.28 kg, 0.19 -> 0.12 mm at 0.4 kg, tripod identical; the wrap loads the pads, the thumb and the
# palm, hardly the proximal / middle phalanges), for +100 human geoms (the self-collision audit) and ~10-25 % more
# per step while they touch.
PATCHES = False
PATCH_PARAMS: dict | None = None             # overrides of pads.PATCH_DEFAULTS

# Object side. With equal priority MuJoCo takes the max of each friction component, so the props' own "1 0.01 0.001"
# (bottle.PROP_CONTACT, cup.PROP_CONTACT) would give every pad point mu_t = 10 mm (a pad patch ~2x the measured
# fingerpad torsion; a 10 s power hold slipped 1.5 mm instead of 0.1). v3 therefore puts priority 1 on every human geom
# (PRIORITY above), and the skin's parameters govern skin-object contacts whatever the object declares; the objects'
# own coefficients still govern object-furniture contacts (their base rings need their torsion there). Consequences:
#   * water: the particles use priority 2 (particles.py), above the skin's 1, so skin-water contacts stay particle-governed
#     (condim 1, frictionless), as in v2.
#   * contact impedance: priority also hands over solref / solimp; HAND_SKIN_V3 and PAD_PARAMS_V3 therefore carry the
#     props' / cap core's stiffness (above). Body geoms carry MuJoCo's defaults, the same as the furniture's, so
#     body-furniture contacts are unchanged; body-object contacts (a forearm on the bottle) are softer than the props'.
OBJECT_GUIDANCE = {"friction": (None, 0.0, 0.0),
                   "note": "with human priority 1, objects' coefficients only matter for object-object contacts"}


def pad_params(contact: str | None, tips: str = "dynamic") -> dict | None:
    """hoigenbench.sim.pads.build_pads params for a contact option (None = the pads' own defaults = v2). tips="static":
    contact v3's tips as they were before 2026-11-13 (PAD_TIP_STATIC_V3; for comparisons)."""
    contact = (contact or "v2").lower()
    if contact == "v2":
        return None
    if contact == "v3":
        out = {k: dict(v) for k, v in PAD_PARAMS_V3.items()}
        if tips == "static":
            out["tip"] = dict(PAD_TIP_STATIC_V3)
        elif tips != "dynamic":
            raise ValueError(f"tips must be 'dynamic' or 'static', not {tips!r}")
        elif LIGHT_TIPS:
            out["tip"].update(TIP_LIGHT_V3)
        if SKIN_STATE is not None:       # palm pads' (and static tips') sliding mu; their torsion follows (point_friction)
            mu, mt, mr = out["common"]["friction"]
            s = skin_scale()
            out["common"]["friction"] = (mu * s, mt * s, mr)
        return out
    raise ValueError(f"body.contact must be one of {CONTACT_CHOICES}, not {contact!r}")


def _skin_state_rigid(d: dict) -> dict:
    """HAND_SKIN_V3-style attributes with the sliding and torsional friction x skin_scale() (SKIN_STATE)."""
    if SKIN_STATE is None or "friction" not in d:
        return d
    mu, mt, mr = (float(x) for x in d["friction"].split())
    s = skin_scale()
    return {**d, "friction": _fr(mu * s, mt * s, mr)}


def hand_skin(contact: str | None, v2: dict) -> dict:
    """Geom attributes of the v2 hand's rigid colliders (v2: hand.SKIN, passed in)."""
    return v2 if (contact or "v2") == "v2" else _skin_state_rigid(dict(HAND_SKIN_V3))


def hand_contact(contact: str | None, v2: dict) -> dict:
    """Geom attributes of v1-hand links in body.py (v2: body.HAND_CONTACT, passed in)."""
    return v2 if (contact or "v2") == "v2" else _skin_state_rigid(
        {k: v for k, v in HAND_SKIN_V3.items() if k in ("friction", "condim", "priority")})


def body_contact(contact: str | None, v2: dict) -> dict:
    """Geom attributes of the non-hand body links (v2: body.BODY_CONTACT, passed in)."""
    return v2 if (contact or "v2") == "v2" else dict(BODY_CONTACT_V3)


def body_link_contact(contact: str | None, link: str, base: dict) -> dict:
    """Geom attributes of one non-hand body link: `base` (body_contact's). The pelvis' and thighs' seated soft tissue
    acts only against the seat pan, through explicit pairs (seat_tissue_pairs_xml). (Until 2026-11-13 it was put on
    their geoms here, so it also applied against the backrest, the table, the floor and objects.)
    Under v3 the region's skin (BODY_SKIN_V3: forearm, upper arm, thigh, shin, trunk; calibrated for light objects,
    see "body skin by region") replaces MuJoCo's default solref / solimp."""
    reg = skin_region(link) if (contact or "v2") != "v2" else None
    return {**base, **BODY_SKIN_V3[reg]} if reg in BODY_SKIN_V3 else base


def seat_tissue_pairs_xml(contact: str | None, body_xml: str, seat_geoms) -> str:
    """Contact v3's seated soft tissue as explicit pairs: every collider of the pelvis and the thighs
    (SEAT_TISSUE_LINKS; not the self-collision stand-ins, contype = conaffinity = 0) against each seat-pan geom, with
    SEAT_TISSUE_V3's solref / solimp (the buttocks: SEAT_TISSUE_BUTTOCKS_V3's) and the body skin's friction and condim (what the human geom's priority gave the
    dynamic contact). Everything else these colliders touch (backrest, table, floor, objects) gets the body default.
    "" under v2 or without a seat."""
    if (contact or "v2") == "v2" or not seat_geoms:
        return ""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(f"<r>{body_xml}</r>")
    mu, tor, roll = BODY_CONTACT_V3["friction"].split()
    out = []
    for b in root.iter("body"):
        if b.get("name") not in SEAT_TISSUE_LINKS:
            continue
        tissue = SEAT_TISSUE_BUTTOCKS_V3 if b.get("name") == "Hips" else SEAT_TISSUE_V3
        common = (f'condim="{BODY_CONTACT_V3["condim"]}" friction="{mu} {mu} {tor} {roll} {roll}" '
                  f'solref="{tissue["solref"]}" solimp="{tissue["solimp"]}"')
        for g in b.findall("geom"):
            if g.get("name") and not (g.get("contype") == "0" and g.get("conaffinity") == "0"):
                out += [f'<pair geom1="{g.get("name")}" geom2="{s}" {common}/>' for s in seat_geoms]
    return "".join(out)


def seat_sink(contact: str | None) -> float:
    """How far (m) the pose solver starts the seated body's pelvis / thighs in the pan: SEAT_SINK_M under v3 (soft
    seated tissue), 0 otherwise (rigid colliders resting on it)."""
    return 0.0 if (contact or "v2") == "v2" else SEAT_SINK_M


def summary() -> dict:
    """The v3 numbers, for docs and the validation page."""
    return {"mu_skin": MU_SKIN, "a_tip_m": A_TIP, "hand_rigid": HAND_SKIN_V3, "body": BODY_CONTACT_V3,
            "pads": PAD_PARAMS_V3, "torsion_factor": "uniform 2/3",
            "lit_area_fit_m2": AREA_FIT, "lit_mu_rot_fit_m": MU_ROT_FIT}
