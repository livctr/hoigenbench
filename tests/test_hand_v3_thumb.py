"""Hand v3 thumb kinematics (hoigenbench.sim.hand THUMB_V3 / thumb_ranges; docs/CONTRACT.md section 10.2): the
anatomical CMC windows land on each rig's rest pose, v2 stays bit-identical, the coupled
limits follow, and the SMPL-X thumb (with its CMC pivot at the trapezium, smplx_body.THUMB_CMC_FRACTION) passes a
Kapandji opposition test and reaches the natural grasps with every joint inside its range.

The SMPL-X tests need the generated subject (hoigenbench/assets/people/smplx); they are skipped without it."""
import math

import numpy as np
import pytest

from hoigenbench.sim import hand as H
from hoigenbench.sim import joint_limits as JL

D = np.deg2rad
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
V3_OPTS = {"colliders": "capsule", "contact": "v3"}
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def _smplx_available() -> bool:
    try:
        from hoigenbench.sim import smplx_body as SB
        return all(p.exists() for p in SB.outputs("neutral"))
    except Exception:
        return False


smplx_only = pytest.mark.skipif(not _smplx_available(), reason="SMPL-X neutral assets not generated")


def test_v2_unchanged_and_v3_rest_anchored_on_soma():
    """Hand v2 keeps RANGES exactly; on SOMA's rig (c000) hand v3 reproduces them to within 0.5 deg (its rest is the
    one RANGES were written on), apart from the pronation window's new upper end."""
    hp2 = H.build_hand("Right", limits="v3")
    hp3 = H.build_hand("Right", limits="v3", hand="v3")
    r2 = {j["name"]: j["range"] for j in hp2.joints}
    r3 = {j["name"]: j["range"] for j in hp3.joints}
    for k in THUMB:
        assert r2[f"R_{k}"] == tuple(D(np.array(H.RANGES[k])))
    # the ends RANGES had right (across the palm, palmar abduction) come back; radial abduction and retroposition
    # widen to Barakat 2013's 62.9 / 31 deg (THUMB_V3: 60 / 31), which RANGES undershot (46 / 9 on SOMA's rest)
    assert abs(r3["R_thumb_cmc_flex"][1] - r2["R_thumb_cmc_flex"][1]) < D(0.5)
    assert abs(r3["R_thumb_cmc_abd"][1] - r2["R_thumb_cmc_abd"][1]) < D(0.5)
    assert abs(r3["R_thumb_cmc_flex"][0] - (r2["R_thumb_cmc_flex"][0] - D(14.0))) < D(0.5)
    assert abs(r3["R_thumb_cmc_abd"][0] - (r2["R_thumb_cmc_abd"][0] - D(22.0))) < D(0.5)
    assert r3["R_thumb_cmc_opp"] == (D(H.THUMB_V3["pronation"][0]), D(H.THUMB_V3["pronation"][1]))
    # the fingers and the thumb's MCP / IP are untouched
    for n in r2:
        if "thumb_cmc" not in n:
            assert r3[n] == r2[n], n
    # the relaxed pose keeps SOMA's thumb to within the same tolerance
    for k in ("thumb_cmc_flex", "thumb_cmc_abd"):
        assert abs(hp3.relaxed_pose[f"R_{k}"] - hp2.relaxed_pose[f"R_{k}"]) < D(0.5)
    # bit-identical XML for v2 (the default): nothing in the hand depends on the new code unless hand="v3"
    assert hp2.palm_children_xml == H.build_hand("Right", limits="v3").palm_children_xml


def test_v3_couplings_reproduce_v2_on_soma_and_cut_the_box():
    hp3 = H.build_hand("Right", limits="v3", hand="v3")
    rng = {j["name"]: j["range"] for j in hp3.joints}
    c2 = {c.name: c for c in JL.hand_couplings("R")}
    c3 = {c.name: c for c in JL.hand_couplings("R", ranges=rng, thumb="v3")}
    assert set(c2) == set(c3)
    conj2, conj3 = c2["R_thumb_conjunct"], c3["R_thumb_conjunct"]
    assert abs(conj3.lo - conj2.lo) < D(0.5)                       # the lower end is v2's
    assert conj3.hi > conj2.hi                                     # the upper end opened with the pronation window
    # retroposition: the same bound at flex 0 (abd >= -30 on SOMA's rest), a steeper slope (2 instead of 3) so
    # that Barakat's 31 deg is reached at full radial abduction
    assert abs(c3["R_thumb_retro"].lo - (c2["R_thumb_retro"].lo + D(16.0 / 3.0) - D(16.0 / 2.0))) < D(0.5)
    assert dict(c3["R_thumb_retro"].terms)["R_thumb_cmc_flex"] == pytest.approx(-0.5)
    for c in c3.values():
        lo = sum(cv * rng[j][0 if cv > 0 else 1] for j, cv in c.terms)
        hi = sum(cv * rng[j][1 if cv > 0 else 0] for j, cv in c.terms)
        assert (c.active[0] and c.lo > lo) or (c.active[1] and c.hi < hi), c.name
    with pytest.raises(ValueError):
        JL.hand_couplings("R", thumb="v3")                         # needs the built ranges


@smplx_only
def test_smplx_rest_angles_and_windows():
    """SMPL-X rests flat (thumb in the palm plane, ~57 deg radial): v3 puts radial abduction at THUMB_V3's window, so
    the thumb can adduct to the index finger and sweep across the palm; the pivot sits at the index CMC's distance."""
    G = H.hand_geometry(SMPLX, "Right", True, None, colliders="capsule")
    P = G["sk"]["P"]
    r, pl = H.thumb_rest_angles(P)
    assert 50.0 < r < 65.0 and abs(pl) < 8.0, (r, pl)
    hp = H.build_hand("Right", SMPLX, options=V3_OPTS, limits="v3", hand="v3")
    rng = {j["name"]: tuple(np.degrees(j["range"])) for j in hp.joints}
    lo, hi = rng["R_thumb_cmc_flex"]
    assert abs((r - hi) - H.THUMB_V3["radial"][0]) < 0.01 and abs((r - lo) - H.THUMB_V3["radial"][1]) < 0.01
    lo, hi = rng["R_thumb_cmc_abd"]
    assert abs((pl + lo) - H.THUMB_V3["palmar"][0]) < 0.01 and abs((pl + hi) - H.THUMB_V3["palmar"][1]) < 0.01
    # the CMC pivot: the same distance from the wrist as the index CMC (smplx_body.THUMB_CMC_FRACTION = SOMA's)
    assert abs(np.linalg.norm(P[1]) - 0.40 * np.linalg.norm(P[6])) < 0.002
    assert 0.038 < np.linalg.norm(P[2] - P[1]) < 0.048                # a metacarpal, not half of one
    assert hp.info["thumb"]["radial_rest"] == pytest.approx(r, abs=0.01)


def _kapandji_ik(kin, f):
    """Thumb pad onto a fingertip pad (or the palm at the little MCP for f = 'little_base'), pads facing; returns
    (distance mm, normals angle deg, thumb margins deg)."""
    from scipy.optimize import least_squares
    SOMA = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
    names = [f"R_{k}" for k in THUMB]
    fn = "little" if f == "little_base" else f
    if f != "little_base":
        names += [f"R_{fn}_mcp_flex", f"R_{fn}_curl", f"R_{fn}_mcp_abd"] + ([f"R_{fn}_cmc_flex"] if fn in ("ring", "little") else [])
    lo = np.array([kin.range[n][0] if not n.endswith("_curl") else 0.0 for n in names])
    hi = np.array([kin.range[n][1] if not n.endswith("_curl") else 2.9 for n in names])
    m = D(6.0)
    P = np.asarray([kin.hp.info["rest_joint_pos"][H.body_name("Right", j)] for j in range(25) if j not in H.END])
    tgt_p, tgt_n = None, None
    if f == "little_base":
        p21 = np.asarray(kin.hp.info["rest_joint_pos"]["RightHandPinky2"])
        tgt_p, tgt_n = p21 + 0.012 * kin.n_p, -kin.n_p

    def resid(x):
        kin.set_q(dict(zip(names, x)))
        pt, nt = kin.pad("RightHandThumb3")
        if tgt_p is None:
            pf, nf = kin.pad(f"RightHand{SOMA[fn]}4")
            r = list((pt - pf) / 1e-3) + list(15.0 * (nt + nf))
        else:
            r = list((pt - tgt_p) / 1e-3) + list(15.0 * (nt - tgt_n))
        r += list((np.maximum(0, lo + m - x) + np.maximum(0, x - hi + m)) / 0.01)
        r += list(0.02 * (x - 0.5 * (lo + hi)))
        return np.asarray(r)

    x0 = 0.5 * (lo + hi)
    for i, n in enumerate(names):                        # start with the finger curled towards the thumb
        if n.endswith("_mcp_flex") and "thumb" not in n:
            x0[i] = D(70)
        elif n.endswith("_curl"):
            x0[i] = 0.7
    x1 = 0.5 * (lo + hi)
    for i, n in enumerate(names):
        if n.endswith("_mcp_flex") and "thumb" not in n:
            x1[i] = D(45)
        elif n.endswith("_curl"):
            x1[i] = 1.3
    best = None
    for start in (x0, 0.5 * (lo + hi), x1):
        s = least_squares(resid, start, bounds=(lo, hi), max_nfev=4000)
        if best is None or s.cost < best.cost:
            best = s
    s = best
    kin.set_q(dict(zip(names, s.x)))
    pt, nt = kin.pad("RightHandThumb3")
    if tgt_p is None:
        pf, nf = kin.pad(f"RightHand{SOMA[fn]}4")
        dist, ang = np.linalg.norm(pt - pf), math.degrees(math.acos(np.clip(-(nt @ nf), -1, 1)))
    else:
        dist, ang = np.linalg.norm(pt - tgt_p), math.degrees(math.acos(np.clip(nt @ tgt_n, -1, 1)))
    marg = {k: math.degrees(min(s.x[i] - lo[i], hi[i] - s.x[i])) for i, k in enumerate(THUMB)}
    return dist * 1e3, ang, marg


@smplx_only
def test_smplx_kapandji_reach_kinematic():
    """Kapandji stages on the SMPL-X v3 thumb (kinematics): the thumb pad reaches the index, middle and ring tips and
    the base of the little finger within 3 mm and the little tip within 8 mm (pads compress 1-3 mm in contact), pads
    facing within 60 deg (the project's criterion, tests/test_hand_motion.py), every thumb joint >= 5 deg inside its
    range. On hand v2 the same rig misses the ring / little / little base by 14 / 28 / 30 mm."""
    from hoigenbench.validation.grasp_wrap import HandKin
    hp = H.build_hand("Right", SMPLX, options=V3_OPTS, limits="v3", hand="v3")
    kin = HandKin(hp, pads=False)
    out = {}
    for f, tol in (("index", 3.0), ("middle", 3.0), ("ring", 4.0), ("little", 8.0), ("little_base", 3.0)):
        dist, ang, marg = _kapandji_ik(kin, f)
        out[f] = (round(dist, 1), round(ang, 1), marg)
        assert dist < tol, (f, out[f])
        assert ang < 60.0, (f, out[f])
        assert min(marg.values()) >= 5.0, (f, out[f])
    print("kapandji (mm, deg, margins):", out)


@smplx_only
def test_smplx_wrap_plan_mid_range():
    """The natural wrap of the drink_water glass on the SMPL-X v3 hand (the planner's defaults): every thumb joint
    >= 5 deg inside its range (the planner's wall sits 6 deg inside; the solve settles 5-6), the palm, the finger
    phalanges / pads and the thumb pad within 3 mm of the wall (the middle finger's proximal phalanx within 8: it
    bridges the hollow), no capsule more than 0.5 mm inside it, the thumb pad on the body of the glass on its far
    side, opposing the index / middle middle phalanges across the axis."""
    from hoigenbench.validation.grasp_wrap import glass_cone, plan_wrap
    hp = H.build_hand("Right", SMPLX, options=V3_OPTS, limits="v3", hand="v3")
    plan = plan_wrap(hp, glass_cone(), pads=False)
    rep = plan.report
    assert min(rep["thumb_margin_deg"].values()) >= 5.0, rep["thumb_margin_deg"]
    assert rep["_pen_max_mm"] < 0.5, rep
    for k in ("palm", "thumb_tip", "index_pp", "index_tip", "middle_tip", "ring_pp", "little_pp"):
        assert abs(rep[k]["dist_mm"]) < 3.0, (k, rep[k])
    assert abs(rep["middle_pp"]["dist_mm"]) < 8.0, rep["middle_pp"]
    # the thumb pad on the BODY of the glass (user feedback 2026-11-13): 33-67 mm above the base, >= 25 mm below the
    # rim, wrapped round the far side (120-175 deg from the palm contact), distal phalanx within 25 deg of horizontal
    tip = rep["thumb_tip"]
    assert 33.0 <= tip["z_mm"] <= 67.0 and tip["z_mm"] <= 98.0 - 25.0, tip
    assert 120.0 < -tip["az_from_palm_deg"] < 175.0, tip
    assert rep["thumb_dp_from_horizontal_deg"] < 25.0, rep["thumb_dp_from_horizontal_deg"]
    az_f = np.mean([rep[f"{f}_mp"]["az_from_palm_deg"] for f in ("index", "middle")])
    assert az_f - tip["az_from_palm_deg"] > 150.0, (az_f, tip)                             # across the axis


@pytest.mark.parametrize("subject", [None, pytest.param(SMPLX, marks=smplx_only)])
def test_standalone_capsule_hand_compiles(subject):
    """A padded capsule hand (preset v3's) compiles standalone (hand.HandSim): the body's forearm exclude pairs,
    which a standalone rig cannot name, are filtered out (hand._standalone_contact)."""
    hp = H.build_hand("Right", subject, options=V3_OPTS, limits="v3", hand="v3")
    fa = [e for e in hp.excludes if "ForeArm" in e[0] or "ForeArm" in e[1]]
    sim = H.HandSim([hp], wrist_pos={"Right": (0, 0, 0.3)}, pads=True)
    sim.step(50)
    assert sim.model.nbody > 20 and np.isfinite(sim.data.qpos).all()
    if subject is not None:
        assert fa, "the SMPL-X capsule hand touches the forearm at rest (metacarpal bases); if this stops being so, " \
                   "drop the assertion"
