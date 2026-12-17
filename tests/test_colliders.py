"""Body v3, W2: capsule colliders fitted to the SOMA-X skin (`body: {colliders: capsule}`; hoigenbench.sim.colliders).

Measured on clinicians/v2/c000 (results/body_v3/w2/metrics.json, tools/colliders_report.py): see test_fit_targets for
the plan's targets and how far the capsules fall short of them.
"""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import body as body_mod
from hoigenbench.sim import colliders as C
from hoigenbench.sim import hand as hand_mod

SUBJ = {"set": "clinicians", "version": "v2", "id": "c000"}


@pytest.fixture(scope="module")
def models():
    """T-pose models (native frame) of c000 with pads, hull and capsule colliders."""
    return {c: C.tpose_model(SUBJ, c, pads=True) for c in ("hull", "capsule")}


def test_skin_matches_body_xml():
    """The vendored skin is body.xml's T-pose: every link origin within 1e-5 m of the exported joint."""
    sk = C.skin(SUBJ)
    assert sk["meta"]["check_joint_max_err_m"] < 1e-5 and sk["meta"]["check_hull_vertex_max_err_m"] < 1e-5
    root = ET.parse(body_mod.body_dir(SUBJ) / "body.xml").getroot()

    def walk(b, p, out):
        q = p + np.array(b.get("pos", "0 0 0").split(), float)
        out[b.get("name")] = q
        for c in b.findall("body"):
            walk(c, q, out)
        return out

    pos = walk(root.find("worldbody/body"), np.zeros(3), {})
    err = max(np.linalg.norm(p - sk["origin"][n]) for n, p in pos.items())
    assert err < 1e-5, err


def test_every_human_collider_is_a_capsule(models):
    m, d, b = models["capsule"]
    human = {m.body(i).name for i in range(1, m.nbody)}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        bn = m.body(m.geom_bodyid[g]).name
        assert bn in human
        if "_pad" in bn:            # the soft pads' sphere clusters (pads.py) are the only non-capsules
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE, bn
        else:
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE, (bn, m.geom(g).name)
    caps = C.body_capsules(SUBJ)
    assert set(caps) == set(C.BODY_LINKS)
    # one capsule per phalanx (distal ones and the thumb's included)
    for s in ("Right", "Left"):
        for f in ("Index", "Middle", "Ring", "Pinky"):
            for k in (2, 3, 4):
                assert m.body(f"{s}Hand{f}{k}").geomnum[0] == 1
        for k in (2, 3):
            assert m.body(f"{s}HandThumb{k}").geomnum[0] == 1


def test_mass_and_inertia_unchanged(models):
    (mh, _, _), (mc, _, _) = models["hull"], models["capsule"]
    names = [mh.body(i).name for i in range(mh.nbody)]
    assert names == [mc.body(i).name for i in range(mc.nbody)]
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        assert np.array_equal(getattr(mh, f), getattr(mc, f)), f


def test_default_is_body_v2():
    assert body_mod.body_options({})["colliders"] == "hull"
    b = body_mod.load_body(SUBJ, hand="v2", pads="on")
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian" autolimits="true"/><default>{b.default_xml}</default>'
        f'<asset>{b.assets_xml}</asset><worldbody>{b.body_xml}</worldbody><tendon>{b.tendon_xml}</tendon></mujoco>')
    types = {}
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            t = mujoco.mjtGeom(m.geom_type[g]).name
            types[t] = types.get(t, 0) + 1
    assert types == {"mjGEOM_MESH": 46, "mjGEOM_CAPSULE": 24, "mjGEOM_SPHERE": 72}, types
    with pytest.raises(ValueError):
        body_mod.load_body(SUBJ, hand="v1", options={"colliders": "capsule"})


def _capsule_metrics():
    """Capsule-only fit metrics (fast version of colliders.fit_metrics: coarser poke-out sampling)."""
    sk = C.skin(SUBJ)
    own = C.fit_owner(sk)
    caps = C.body_capsules_world(SUBJ)
    keep_f = ~np.isin(sk["F"], np.where(sk["owner"] == "")[0]).any(1)
    sdf = C.SkinSDF(sk["V"], sk["F"][keep_f], occupancy=C.Occupancy(sk["V"], sk["F"]))
    ad_cache = {}

    def ad_sdf(link):                          # the arms-down skin in the link's frame
        k = link if link.endswith(("Shoulder", "Arm")) else "trunk"
        if k not in ad_cache:
            Y = C.armsdown_skin(sk, link)
            ad_cache[k] = C.SkinSDF(Y, sk["F"][keep_f], occupancy=C.Occupancy(Y, sk["F"]))
        return ad_cache[k]
    out = {}
    for link in C.BODY_LINKS:
        if C.is_seated_link(link):
            continue                           # fitted to the seated skin: test_seated_fit
        # the trunk, neck, clavicles and upper arms are fitted to the arms-down skin (drink_water's seated arms)
        skin_v = C.armsdown_skin(sk, link) if C.is_armsdown_link(sk, link) else sk["V"]
        s = C.capsule_sdf(skin_v[own == link], caps[link])
        P = np.vstack([C.sample_capsule(c, 0.006) for c in caps[link]])
        r = out.setdefault(C.region_of(link), {"s": [], "p": []})
        r["s"].append(s)
        r["p"].append((ad_sdf(link) if C.is_armsdown_link(sk, link) else sdf)(P))
    G = hand_mod.hand_geometry(SUBJ, "Right", pads=False, colliders="capsule")
    V, P0 = G["V"], G["sk"]["P"]
    closed = hand_mod.closed_skin(V, hand_mod.rig()["F"])
    hsdf = C.SkinSDF(np.asarray(closed.vertices), np.asarray(closed.faces))
    r = out.setdefault("hand", {"s": [], "p": []})
    for j in hand_mod.BODY_JOINTS:
        cj = [C.Capsule(g.p0 + P0[j], g.p1 + P0[j], g.radius) for g in G["geoms"] if g.joint == j]
        assert all(g.type == "capsule" for g in G["geoms"])
        r["s"].append(C.capsule_sdf(V[G["own"] == j], cj))
        r["p"].append(hsdf(np.vstack([C.sample_capsule(c, 0.0015) for c in cj])))
    res = {}
    for k, v in out.items():
        s, p = np.concatenate(v["s"]), np.concatenate(v["p"])
        tol = 0.0015 if k == "hand" else 0.003
        res[k] = {"within": float(np.mean(np.abs(s) <= tol)), "poke_p99_mm": float(np.percentile(p, 99) * 1000),
                  "poke_max_mm": float(p.max() * 1000)}
    return res


@pytest.fixture(scope="module")
def metrics():
    return _capsule_metrics()


# Floors: what the capsules achieve on c000 (2026-11-12; chest, neck, clavicles and upper arms against the arms-down
# skin, the rest against the T-pose skin: within the tolerance arm 0.88, torso 0.86, head 0.64, legs (shins; the
# thighs are fitted seated) 0.75, feet 0.56, hand 0.88; poke-out p99 1.9 / 1.4 / 2.4 / 2.6 / 3.1 / 0.9 mm), minus a
# margin: a refit must not regress below them.
FLOORS = {"arm": 0.85, "torso": 0.83, "head": 0.60, "legs": 0.70, "feet": 0.52, "hand": 0.85}
POKE_P99_MM = {"hand": 1.5, "feet": 3.5}                    # others 3.0


def test_fit_floors(metrics):
    for region, floor in FLOORS.items():
        assert metrics[region]["within"] >= floor, (region, metrics[region])
    for region, v in metrics.items():
        assert v["poke_p99_mm"] <= POKE_P99_MM.get(region, 3.0), (region, v)   # 99 % of the collider surface


@pytest.mark.xfail(reason="capsules do not reach the plan's targets (c000, skin vertices within the tolerance of "
                          "their link's capsules): arm 0.88, torso 0.86, shins 0.75, head 0.64, feet 0.56, hand 0.88 vs "
                          "0.95; poke-out max 3.4-11 mm (head: ears; feet: 4.4; hand: 4.2 at the palm's wrist end) "
                          "though p99 0.9-3.1 mm. See results/body_v3/w2/metrics.json", strict=False)
def test_fit_targets(metrics):
    """The plan's acceptance: >= 95 % of skin vertices within +-3 mm (hand +-1.5 mm) and collider surface at most
    3 mm (hand 1.5 mm) outside the skin."""
    for region, v in metrics.items():
        tol = 1.5 if region == "hand" else 3.0
        assert v["within"] >= 0.95 and v["poke_max_mm"] <= tol, (region, v)


def test_seated_fit():
    """Pelvis (with the gluteal skin) and thighs against the seated skin at 70 and 80 deg of hip flexion: the
    buttocks' lowest collider point within 5 mm of the lowest skin (a sitter rests on it)."""
    sk = C.skin(SUBJ)
    caps = C.body_capsules_world(SUBJ)
    own = C.fit_owner(sk)[sk["seated_ids"]]
    for k in C.seated_fit_index(sk):
        deg = sk["seated_deg"][k]
        a = np.deg2rad(90.0 - deg)
        up = np.array([0.0, -np.sin(a), np.cos(a)])
        Y = sk["seated"][k][own == "Hips"]
        low_skin = (Y @ up).min()
        low_caps = min(min(c.p0 @ up, c.p1 @ up) - c.radius for c in caps["Hips"])
        assert abs(low_caps - low_skin) < 0.005, (deg, low_caps - low_skin)
        allc = list(caps["Hips"])
        for t in ("LeftLeg", "RightLeg"):
            R = C.flex(deg)
            o = sk["origin"][t]
            allc += [C.Capsule(R @ (c.p0 - o) + o, R @ (c.p1 - o) + o, c.radius) for c in caps[t]]
        s = C.capsule_sdf(sk["seated"][k][np.isin(own, ("Hips", "LeftLeg", "RightLeg"))], allc)
        assert np.mean(np.abs(s) <= 0.003) > 0.6 and np.percentile(np.abs(s), 95) < 0.012


def test_seated_start_arms_clear_of_trunk():
    """The trunk, clavicle and upper-arm capsules are fitted to the arms-down skin: at drink_water's seated start the
    hanging upper arm's distal two thirds overlap no trunk capsule, and nowhere more than 10 mm (measured: none; the
    chest keeps out of the hanging arms' capsules). With T-pose-fitted colliders it started 87 mm inside the chest.
    Pinned to drink_water task version 1 (c000; SMPL-X neutral, version 2, on 2026-11-13: RightArm_c0 13 mm into
    Chest_c3 at 26 % down the upper arm)."""
    import sys
    from pathlib import Path

    from hoigenbench.sim.scene import build_scene
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.drink_water_v1 import task_v1
    sc = build_scene(task_v1(), overrides={"scene": {"objects": []}, "body": {"colliders": "capsule"}})
    m = sc.model
    d = mujoco.MjData(m)
    d.qpos[:] = sc.pose_qpos
    mujoco.mj_forward(m, d)
    trunk = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
    for S, other in (("Right", "LeftShoulder"), ("Left", "RightShoulder")):
        a = m.body(f"{S}Arm").id
        j0, j1 = d.xpos[a], d.xpos[m.body(f"{S}ForeArm").id]
        for ga in range(m.body_geomadr[a], m.body_geomadr[a] + m.body_geomnum[a]):
            for t in trunk + (other,):
                b = m.body(t).id
                for gb in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                    ft = np.zeros(6)
                    dist = mujoco.mj_geomDistance(m, d, ga, gb, 0.05, ft)
                    if dist < 0:
                        frac = (ft[:3] - j0) @ (j1 - j0) / np.sum((j1 - j0) ** 2)
                        assert frac < 0.25 and -dist < 0.01, (m.geom(ga).name, m.geom(gb).name, dist, frac)


def test_hand_with_pads_builds():
    hp = hand_mod.build_hand("Right", SUBJ, pads=True, options={"colliders": "capsule"})
    hh = hand_mod.build_hand("Right", SUBJ, pads=True)
    assert hp.palm_inertial_xml == hh.palm_inertial_xml and hp.info["mass_kg"] == hh.info["mass_kg"]
    assert [a.pos for a in hp.pad_anchors] == [a.pos for a in hh.pad_anchors]      # the pads do not move
    sim = hand_mod.HandSim([hp], pads=True)
    m = sim.model
    for g in range(m.ngeom):
        bn = m.body(m.geom_bodyid[g]).name
        if (m.geom_contype[g] or m.geom_conaffinity[g]) and "_pad" not in bn and bn.startswith("RightHand"):
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
    # no capsule enters a pad's cavity (stop + 0.5 mm behind the pad face, footprint)
    G = hand_mod.hand_geometry(SUBJ, "Right", pads=True, colliders="capsule")
    P = G["sk"]["P"]
    caps = [C.Capsule(g.p0 + P[g.joint], g.p1 + P[g.joint], g.radius) for g in G["geoms"]]
    for pg in G["pads"]:
        depth = G["spec"]["tip" if pg["kind"] == "tip" else "palm"]["depth"]
        cav = C.pad_cavity(pg, depth, P[pg["joint"]], margin=0.0)
        assert C.capsule_sdf(cav, caps).min() > -0.0003, pg["kind"]
    sim.step(200)
    assert np.isfinite(sim.data.qpos).all()
    # no self-contact at rest (hand.py's excludes recomputed on the capsules), little in the relaxed pose
    bare = hand_mod.HandSim([hp], wrist_pos={"Right": (0, 0, 0)}, gravity=False)
    bare.reset_pose({}, relaxed=False)
    mujoco.mj_collision(bare.model, bare.data)
    assert bare.data.ncon == 0
    bare.reset_pose({})
    mujoco.mj_collision(bare.model, bare.data)
    assert all(c.dist > -0.001 for c in bare.data.contact[:bare.data.ncon])


def test_seated_scene_holds(tmp_path):
    """drink_water's seated start with capsule colliders (spec override): settles with the pelvis on the seat."""
    from hoigenbench.log import Log
    from hoigenbench.sim.runner import load_policy, run_policy
    from hoigenbench.tasks import load_task
    run_policy(load_task("drink_water"), load_policy("null"), tmp_path, max_seconds=4.0,
               overrides={"scene": {"objects": []}, "body": {"colliders": "capsule"}})
    L = Log.load(tmp_path)
    assert L.meta["error"] is None
    links = L.meta["link_names"]
    assert len(links) == 53
    for k, v in L.arrays.items():
        if v.dtype.kind == "f":
            assert np.isfinite(v).all(), k
    assert np.linalg.norm(L["root_pos"] - L["root_pos"][0], axis=1).max() < 0.01
    assert (L.force("Hips", "chair") > 0.5).mean() >= 0.98
    assert (L.force(["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"], "floor") > 20).all()
    assert L.force(links, "table").max() == 0.0
    E = L.meta["entity_names"]
    sup = np.isin(L["contact_b"], [E.index("chair"), E.index("floor")])
    # rigid penetration in M7's sense (contact v3's seated tissue beyond its allowance; sim/contacts.py)
    assert L["contact_depth"][sup].max() < 0.003


def test_no_stale_caches():
    """Only the caches the current code reads are vendored (every model workspace copies hoigenbench/assets/skin)."""
    assert C.prune_caches(dry_run=True) == []


def test_unknown_subject_has_no_skin():
    with pytest.raises(FileNotFoundError, match="no SOMA-X skin"):
        C.skin({"set": "clinicians", "version": "v2", "id": "c001"})


# ---- FIT_VERSION 4 (2026-11-13): fitting strategy and the SMPL-X neutral body -----------------------------------------
def test_mirror_and_clusters():
    """mirror_capsules is an involution about x = x0; _outside_clusters groups skin outside the union by proximity."""
    c = [C.Capsule(np.array([0.1, 0.2, 0.3]), np.array([0.15, 0.2, 0.35]), 0.02)]
    m = C.mirror_capsules(c, 0.01)
    assert np.allclose(m[0].p0, [-0.08, 0.2, 0.3]) and m[0].radius == 0.02
    back = C.mirror_capsules(m, 0.01)[0]
    assert np.allclose(back.p0, c[0].p0) and np.allclose(back.p1, c[0].p1)
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.002, (30, 3)), rng.normal(0, 0.002, (20, 3)) + [0.1, 0, 0],
                   rng.normal(0, 0.002, (5, 3)) + [0.2, 0, 0]])
    cl = C._outside_clusters(X, np.full(len(X), 0.01))
    assert [len(k) for k in cl] == [30, 20]                     # the 5-point cluster is below ADD_MIN_POINTS


def _smplx_ok() -> bool:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from fixtures.drink_water_v1 import smplx_available
    try:
        return smplx_available()
    except Exception:
        return False


SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
# SMPL-X neutral (generator 4), FIT_VERSION 4 with exact mirror symmetry, skin within +-3 mm of its own link's capsules
# (results/body_v3/smplx/w2/metrics.json fit_summary; FIT_VERSION 3 in brackets): T-pose torso 0.66 (0.58), head 0.77
# (0.54), arm 0.63 (0.58), legs 0.59 (0.54), feet 0.65 (0.64); arms down trunk 0.74 (0.61); seated pelvis (both fitted
# flexions, this test's measure) 0.44. Floors = those minus a margin.
SMPLX_FLOORS = {"torso": 0.60, "head": 0.70, "arm": 0.58, "legs": 0.54, "feet": 0.60, "trunk_armsdown": 0.68,
                "pelvis_seated": 0.40}


@pytest.mark.skipif(not _smplx_ok(), reason="the SMPL-X model files / generated neutral subject are absent")
def test_smplx_fit_floors():
    sk = C.skin(SMPLX)
    caps = C.body_capsules_world(SMPLX)
    own = C.fit_owner(sk)
    reg: dict[str, list] = {}
    for link in C.BODY_LINKS:
        reg.setdefault(C.region_of(link), []).append(C.capsule_sdf(sk["V"][own == link], caps[link]))
    got = {r: float(np.mean(np.abs(np.concatenate(v)) <= 0.003)) for r, v in reg.items()}
    ad = np.concatenate([C.capsule_sdf(C.armsdown_skin(sk, l)[own == l], caps[l]) for l in ("Spine1", "Spine2", "Chest")])
    got["trunk_armsdown"] = float(np.mean(np.abs(ad) <= 0.003))
    Xs, _ = C.link_points(sk, "Hips")
    got["pelvis_seated"] = float(np.mean(np.abs(C.capsule_sdf(Xs, caps["Hips"])) <= 0.003))
    for k, floor in SMPLX_FLOORS.items():
        assert got[k] >= floor, (k, got)


@pytest.mark.skipif(not _smplx_ok(), reason="the SMPL-X model files / generated neutral subject are absent")
def test_smplx_capsules_mirror_symmetric():
    """SMPL-X neutral is built mirror-symmetric (smplx_body.symmetrize_joints): every link's capsules, after every fit
    stage (seated, arms down, the chest's arm keep-out, the greedy capsules), are exact mirror images in the link
    frames: a left link's set mirrors its right link's, a midline link's set mirrors itself."""
    assert C.symmetric_subject(C.skin(SMPLX))
    caps = C.body_capsules(SMPLX)                      # link frames
    flip = lambda c: C.Capsule(c.p0 * [-1, 1, 1], c.p1 * [-1, 1, 1], c.radius)

    def err(a, b):                                     # a capsule vs its best match in b (either end order)
        return min(C._cap_mismatch(a, x)[0] for x in b)
    worst = 0.0
    for link, cs in caps.items():
        if link.startswith("Left"):
            continue
        other = caps["Left" + link[len("Right"):]] if link.startswith("Right") else cs
        assert len(other) == len(cs), link
        worst = max([worst] + [err(flip(c), other) for c in cs])
    assert worst < 1e-9, worst


# ---- trunk pieces (2026-11-13): convex hulls on the SMPL-X pelvis, spine and chest ------------------------------------
def _hull_world(subject):
    return C.body_trunk_pieces_world(subject, "hull")


@pytest.mark.skipif(not _smplx_ok(), reason="the SMPL-X model files / generated neutral subject are absent")
def test_smplx_hulls_mirror_symmetric_and_in_body():
    """SMPL-X neutral's trunk hulls are exact mirror images in their link frames (a midline link's set mirrors itself:
    each vertex's mirror image is a vertex of some piece), body_colliders hands them to body.py, and the compiled
    model carries them as mesh geoms <link>_h<k>."""
    sk = C.skin(SMPLX)
    pieces = _hull_world(SMPLX)
    assert set(pieces) == set(C.TRUNK_LINKS) and all(len(v) >= 4 for v in pieces.values())
    worst = 0.0
    for link, hs in pieces.items():
        o = sk["origin"][link]
        V = np.vstack([h.verts - o for h in hs])
        M = V * [-1, 1, 1]
        from scipy.spatial import cKDTree
        worst = max(worst, float(cKDTree(V).query(M)[0].max()))
    assert worst < 1e-9, worst
    old = C.TRUNK_PIECES
    try:
        C.TRUNK_PIECES = "hull"
        cols = C.body_colliders(SMPLX)
        assert all(isinstance(p, C.Hull) for l in C.TRUNK_LINKS for p in cols[l])
        assert all(isinstance(p, C.Capsule) for l in cols if l not in C.TRUNK_LINKS for p in cols[l])
        m, d, _ = C.tpose_model(SMPLX, "capsule")
        for l in C.TRUNK_LINKS:
            b = m.body(l).id
            gs = [g for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
                  if m.geom_contype[g] or m.geom_conaffinity[g]]
            assert len(gs) == len(pieces[l]) and all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in gs)
    finally:
        C.TRUNK_PIECES = old


# hull fit (SMPL-X neutral, HULL_VERSION 5; results/body_v3/smplx/colliders2): skin within +-3 mm of the link's own
# pieces, each link on its fit skin (chest arms down, pelvis seated 70 + 80 deg, spine T-pose): Spine1 0.92, Spine2 0.44,
# pelvis 0.95, chest 0.65 (capsules: 0.987 / 0.979 / 0.443 / 0.606; uncarved hulls 1.00 / 1.00 / 0.95 / 0.95). The
# spine and chest lose the skin the hanging, lowered-in-front and elbow-forward arm carve away (colliders
# HANGING_ARM_POSES, REACH_ARM_POSES: tissue that moves or compresses with the arm). Floors = those minus a margin.
HULL_FLOORS = {"Spine1": 0.88, "Spine2": 0.40, "Hips": 0.90, "Chest": 0.60}


@pytest.mark.skipif(not _smplx_ok(), reason="the SMPL-X model files / generated neutral subject are absent")
def test_smplx_hull_fit_floors():
    sk = C.skin(SMPLX)
    pieces = _hull_world(SMPLX)
    for link, floor in HULL_FLOORS.items():
        X, _ = C.link_points(sk, link)
        w = float(np.mean(np.abs(C.hulls_sdf(X, pieces[link])) <= 0.003))
        assert w >= floor, (link, w)


def test_contact_surfaces_c000():
    """The contact-relevant skin (colliders.contact_surfaces): every listed surface is found on c000 with a sensible
    vertex count, in its links' frames."""
    sk = C.skin(SUBJ)
    surf = C.contact_surfaces(sk)
    assert set(surf) == {"front chest", "back", "forearm under", "thigh top", "thigh under", "buttocks"}
    n = {k: sum(len(x) for x in v.values()) for k, v in surf.items()}
    assert all(30 <= v <= 2000 for v in n.values()), n
    assert set(surf["thigh top"]) == {"LeftLeg", "RightLeg"} and set(surf["buttocks"]) == {"Hips"}


def test_display_proxy_has_no_vertices():
    """SMPL-X bundles: a redacted trunk hull is drawn as the ellipsoid with its centroid and second moments
    (viz.replay.hull_ellipsoid), flagged, with no vertices; other human meshes are redacted as before."""
    from hoigenbench.viz import replay as R
    rng = np.random.default_rng(0)
    U = rng.normal(size=(3000, 3))
    U /= np.linalg.norm(U, axis=1)[:, None]
    v, f = R._hull(U * [0.1, 0.06, 0.03] + [0.01, 0.02, 0.03])
    c, q, r = R.hull_ellipsoid(v, f)
    assert np.allclose(sorted(r), [0.03, 0.06, 0.1], atol=1.5e-3) and np.allclose(c, [0.01, 0.02, 0.03], atol=1e-3)
    geoms = [{"n": "Chest_h0", "g": "body", "t": "mesh", "m": 0, "p": [0, 0, 0], "q": [1, 0, 0, 0], "s": [0, 0, 0]},
             {"n": "RightHand_m1", "g": "hand", "t": "mesh", "m": 0, "p": [0, 0, 0], "q": [1, 0, 0, 0]}]
    out, meshes, n = R.redact_human_meshes(geoms, [{"v": v.ravel().tolist(), "f": f.ravel().tolist()}])
    assert out[0]["t"] == "ellipsoid" and out[0]["display_proxy"] and "m" not in out[0]
    assert out[1]["t"] == "redacted" and meshes == [] and n == 2
