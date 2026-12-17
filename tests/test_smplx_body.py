"""SMPL-X subjects (hoigenbench.sim.smplx_body): generation, FK against SMPL-X's joints, mass, loading with body presets
v2 and v3, and the hand rig. Needs the user's SMPL-X model files (not redistributable): skipped without them."""
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import smplx_body as S

pytestmark = pytest.mark.skipif(
    not S.model_file("neutral").exists(),
    reason=f"SMPL-X model files not installed ({S.model_file('neutral')}): SMPL-X may not be redistributed; download "
           f"SMPL-X v1.1 from {S.DOWNLOAD_URL} and run `hgb smplx install <zip>`")

SUBJ = {"set": "smplx", "version": "v1_1", "id": "neutral"}


@pytest.fixture(scope="module")
def built():
    """The neutral subject's folder (generated on demand, or up to date already)."""
    from hoigenbench.sim.body import body_dir
    return body_dir(SUBJ)


def _origins(path):
    root = ET.parse(path).getroot()
    out = {}

    def walk(b, p):
        assert b.get("quat") is None                       # every link frame world-aligned at qpos0
        q = p + np.array(b.get("pos", "0 0 0").split(), float)
        out[b.get("name")] = q
        for c in b.findall("body"):
            walk(c, q)

    walk(root.find("worldbody/body"), np.zeros(3))
    return out


def test_generation_and_key(built):
    for p in S.outputs("neutral"):
        assert p.exists(), p
    key = S._key_str(S.model_key("neutral"))
    assert S._stored_key("neutral") == key                 # every output carries the same, current key
    js = json.loads((built / "subject.json").read_text())
    assert js["smplx"]["model_sha1"] == S.load_model("neutral")["sha1"] and js["smplx"]["betas"] == [0.0] * S.N_BETAS
    assert js["targets"]["sex"] is None and js["targets"]["age"] == S.AGE
    from hoigenbench.sim import joint_limits as JL
    assert JL.subject_profile(SUBJ) == {"sex": None, "age": S.AGE}     # both sexes, young adult
    a = js["achieved"]
    assert 170 < a["stature_cm"] < 175 and 72 < a["model_mass_kg"] < 78
    assert 17 < a["hand_length_cm"] < 21 and 8 < a["hand_breadth_cm"] < 10.5
    # names follow SOMA's rig (c000's links, in c000's order)
    c000 = _origins(S.ASSETS_DIR / "people" / "clinicians" / "v2" / "c000" / "body.xml")
    assert list(_origins(built / "body.xml")) == list(c000)


def test_fk_matches_smplx_joints(built):
    """body.xml's link origins = SMPL-X's joints in the rest pose: the zero pose turned by the straightening rotations
    subject.json records, through SMPL-X's kinematic chain (J_regressor . v_template, recomputed here), in the native
    frame (+90 deg about x; pelvis at x = y = 0, lowest skin on z = 0)."""
    from scipy.spatial.transform import Rotation
    js = json.loads((built / "subject.json").read_text())
    m = S.load_model("neutral")
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    Ln = np.tile(np.eye(3), (55, 1, 1))
    for name, e in js["rest_pose"]["straightening"]["joints"].items():
        Ln[S.JOINT_NAMES.index(name)] = Rotation.from_rotvec(np.deg2rad(e["rotvec_deg"])).as_matrix()
    J0 = (m["J_regressor"] @ m["v_template"]) @ R.T                 # zero-pose joints, native frame
    names = list(S.JOINT_NAMES)                                     # mirror-averaged (x -> -x), midline x = 0
    Js = J0.copy()
    for i, n in enumerate(names):
        if n.startswith("left_"):
            k = names.index("right_" + n[5:])
            Js[i] = 0.5 * (J0[i] + J0[k] * [-1, 1, 1])
            Js[k] = Js[i] * [-1, 1, 1]
        elif not n.startswith("right_"):
            Js[i, 0] = 0.0
    assert js["rest_pose"]["symmetrized"] and np.allclose(
        [js["rest_pose"]["joint_shift_mm"].get(n, [0, 0, 0]) for n in names], 1000 * (Js - J0), atol=1e-3)
    J0 = Js
    par = m["parents"]
    W, P = np.zeros((55, 3, 3)), np.zeros((55, 3))
    for j in range(55):                                            # rigid forward kinematics of the rest pose
        if par[j] < 0:
            W[j], P[j] = Ln[j], J0[j]
        else:
            W[j], P[j] = W[par[j]] @ Ln[j], P[par[j]] + W[par[j]] @ (J0[j] - J0[par[j]])
    v, _, _ = S.lbs(m, local=np.array([R.T @ L @ R for L in Ln]), symmetric=True)
    Vn = v @ R.T
    shift = np.array([-P[0, 0], -P[0, 1], -Vn[:9383, 2].min()])  # the skin: the first 9383 vertices (then eyeballs)
    pos = _origins(built / "body.xml")
    # every link origin is SMPL-X's joint, except the thumb CMC (thumb1): since GEOMETRY_VERSION 6 it is relocated
    # from SMPL-X's mid-metacarpal joint to the trapezium, on the thumb2 -> thumb1 line at THUMB_CMC_FRACTION x the
    # wrist -> index MCP distance from the wrist (smplx_body._thumb_cmc; SOMA's own proportion)
    ix = S.joint_index
    expect = {S.LINK[j]: P[i] + shift for i, j in enumerate(S.JOINT_NAMES) if S.LINK[j] in pos}
    for s_ in ("left", "right"):
        expect[S.LINK[f"{s_}_thumb1"]] = S._thumb_cmc(P[ix(f"{s_}_wrist")], P[ix(f"{s_}_thumb1")],
                                                     P[ix(f"{s_}_thumb2")], P[ix(f"{s_}_index1")]) + shift
        moved = np.linalg.norm(expect[S.LINK[f"{s_}_thumb1"]] - (P[ix(f"{s_}_thumb1")] + shift))
        assert 0.008 < moved < 0.016, moved                       # ~12 mm proximally on the neutral body
    err = max(np.linalg.norm(pos[l] - e) for l, e in expect.items())
    assert err < 1e-6, err
    assert np.allclose(pos["Neck2"], 0.5 * (P[12] + P[15]) + shift, atol=1e-6)
    sk = np.load(S.skin_file("neutral"))
    meta = json.loads(str(sk["meta"]))
    assert meta["check_joint_max_err_m"] < 1e-6 and meta["check_hull_vertex_max_err_m"] < 1e-6   # hulls on the skin
    assert meta["armsdown"]["check_chain_max_err_m"] < 1e-9


def test_rest_pose_is_a_straight_t_pose(built):
    """qpos0 is SOMA's T-pose: humerus, forearm, hand and finger phalanges along +-x, palms facing down, each leg
    straight and abducted LEG_ABDUCTION_DEG (4 deg); with mirror-averaged joints, left = mirrored right exactly."""
    p = _origins(built / "body.xml")
    for l in p:
        if l.startswith("Left"):
            assert np.allclose(p[l] * [-1, 1, 1], p["Right" + l[4:]], atol=1e-8), l
        elif not l.startswith("Right"):
            assert abs(p[l][0]) < 1e-9, l
    u = lambda a, b: (p[b] - p[a]) / np.linalg.norm(p[b] - p[a])
    for S_, sx in (("Right", -1.0), ("Left", 1.0)):
        chain = [f"{S_}Arm", f"{S_}ForeArm", f"{S_}Hand", f"{S_}HandMiddle2", f"{S_}HandMiddle3", f"{S_}HandMiddle4"]
        for a, b in zip(chain, chain[1:]):
            assert np.allclose(u(a, b), [sx, 0, 0], atol=1e-6), (a, b, u(a, b))
        for f in ("Index", "Ring", "Pinky"):
            assert np.allclose(u(f"{S_}Hand{f}2", f"{S_}Hand{f}3"), [sx, 0, 0], atol=1e-6)
        a = np.deg2rad(S.LEG_ABDUCTION_DEG)
        for a_, b in ((f"{S_}Leg", f"{S_}Shin"), (f"{S_}Shin", f"{S_}Foot")):
            assert np.allclose(u(a_, b), [sx * np.sin(a), 0, -np.cos(a)], atol=1e-6)
        n = np.cross(p[f"{S_}HandIndex2"] - p[f"{S_}Hand"], p[f"{S_}HandPinky2"] - p[f"{S_}Hand"])
        n = (n if S_ == "Right" else -n) / np.linalg.norm(n)
        assert n[2] < -0.995 and abs(n[1]) < 1e-6, n               # palm down (no roll; the palm plane is pitched
        #   ~3.4 deg from the wrist -> middle MCP line, which is the bone laid along +-x)
        assert u(f"{S_}Foot", f"{S_}ToeBase")[1] < -0.8            # toes forward
    rp = json.loads((built / "subject.json").read_text())["rest_pose"]
    assert all(abs(v - (S.LEG_ABDUCTION_DEG if k.endswith("thigh_abduction_deg") else 0.0)) < 1e-6
               for k, v in rp["after"].items() if k != "note")
    st = rp["straightening"]["joints"]                              # symmetric joints: symmetric straightening
    for n, e in st.items():
        if n.startswith("left_"):
            assert abs(e["angle_deg"] - st["right_" + n[5:]]["angle_deg"]) < 0.01, n   # (distal: skin centroid)
    lens = rp["asymmetry"]["bone_length_cm_R_L"]
    assert all(abs(r - l) < 1e-6 for r, l in lens.values())
    tw = rp["straightening"]["wrist_twist_deg"]
    assert abs(tw["left_wrist"] + tw["right_wrist"]) < 1e-3 and abs(tw["left_wrist"]) < 20


def test_anatomical_joint_refs(built):
    """The legs rest abducted 4 deg, but joint values stay anatomical: hip abduction (and ankle inversion) read +4 deg at
    qpos0 (MuJoCo `ref`), so 0 is the vertical leg, and the ranges (limits v3 included) are c000's / the norms'. SOMA
    subjects keep their refs."""
    from hoigenbench.sim.body import load_body, subject_joint_refs
    assert subject_joint_refs(SUBJ) == S.JOINT_REFS == {"hip_abd": 4.0, "ankle_inv": 4.0}
    assert subject_joint_refs(None) == {}
    for limits in ("stiff", "v3"):
        b = load_body(SUBJ, hand="v2", pads="on", limits=limits)
        c = load_body(None, hand="v2", pads="on", limits=limits)
        rb, rc = {j.name: j for j in b.joints}, {j.name: j for j in c.joints}
        for n in ("R_hip_abd", "L_hip_abd", "R_ankle_inv", "L_ankle_inv"):
            assert abs(np.degrees(rb[n].ref) - 4.0) < 1e-9 and rc[n].ref == 0.0
            if limits == "stiff":                                  # (v3 ranges depend on sex / age: c000 differs)
                assert rb[n].range == rc[n].range
        from hoigenbench.sim import joint_limits as JL
        if limits == "v3":
            want = JL.v3_body_ranges(SUBJ)
            for n, key in (("R_hip_abd", ("Leg", "hip_abd")), ("L_ankle_inv", ("Foot", "ankle_inv"))):
                if key in want:
                    assert np.allclose(np.degrees(rb[n].range), want[key]["range"], atol=1e-6)
        m = _compile(b)
        j = m.joint("R_hip_abd").id
        assert abs(np.degrees(m.qpos0[m.jnt_qposadr[j]]) - 4.0) < 1e-6


def test_lbs_basics():
    m = S.load_model("neutral")
    v0, J0 = S.shaped(m)
    v, J, _ = S.lbs(m)
    assert np.allclose(v, v0) and np.allclose(J, J0)       # zero pose: no blend shapes, no motion
    from scipy.spatial.transform import Rotation
    L = np.tile(np.eye(3), (55, 1, 1))
    L[0] = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()  # the root alone: a rigid turn about the pelvis joint
    v, J, _ = S.lbs(m, local=L)
    assert np.allclose(v - J0[0], (v0 - J0[0]) @ L[0].T, atol=1e-6)    # (float32 weights: sums 1 +- 5e-8)
    L = np.tile(np.eye(3), (55, 1, 1))
    L[S.joint_index("left_elbow")] = Rotation.from_rotvec([0, -1.2, 0]).as_matrix()
    v1, _, _ = S.lbs(m, local=L, pose_blend=True)
    v2, _, _ = S.lbs(m, local=L, pose_blend=False)
    d = np.linalg.norm(v1 - v2, axis=1)
    assert 1e-3 < d.max() < 0.05                           # posedirs act (a few mm .. cm near the elbow)


def test_mass_and_inertia(built):
    js = json.loads((built / "subject.json").read_text())
    seg = js["inertia"]["segment_mass_kg"]
    M = sum(seg.values())
    assert abs(M - js["achieved"]["model_mass_kg"]) < 1e-3
    # generator 5: the whole-body mass from BMI-consistent body fat + the lungs' air (whole_body_mass), distributed by
    # Dempster's regional densities (one scale factor)
    wb = S.whole_body_mass(js["inertia"]["volume_m3"], js["achieved"]["stature_cm"] / 100, js["targets"]["sex"],
                           js["targets"]["age"])
    assert abs(M - wb["mass_kg"]) < 2e-3 * M                                 # (volume / stature rounded)
    assert 990 < M / js["inertia"]["volume_m3"] < 1005 and 1030 < wb["tissue_density_kg_m3"] < 1045
    rho = js["inertia"]["region_density_kg_m3"]
    k = js["inertia"]["density_scale"]
    for r, d0 in S.DEMPSTER_DENSITY.items():
        assert abs(rho[r] - k * d0) < 0.01
    for l, m_ in seg.items():                                                # mass = region density x volume
        assert abs(m_ - rho[S._region(l)] * js["inertia"]["segment_volume_l"][l] / 1000) < 1e-4 + 1e-4 * m_
    for l in seg:                                                            # mirror-symmetric ownership
        if l.startswith("Right"):
            assert abs(seg[l] - seg["Left" + l[5:]]) < 0.01 * seg[l] + 2e-4, l
    frac = lambda *ls: sum(seg[l] for l in ls) / M
    # broad plausibility against de Leva (1996) / Dempster (1955) fractions
    assert 0.06 < frac("Head", "Neck1", "Neck2") < 0.09
    assert 0.42 < frac("Hips", "Spine1", "Spine2", "Chest", "RightShoulder", "LeftShoulder") < 0.53
    assert abs(frac("RightLeg") - frac("LeftLeg")) < 0.005      # de Leva hip planes; SMPL-X's left femur is 17 mm longer
    for s in ("Right", "Left"):
        assert 0.10 < frac(f"{s}Leg") < 0.15 and 0.035 < frac(f"{s}Shin") < 0.05
        assert 0.007 < frac(f"{s}Foot", f"{s}ToeBase") < 0.015
        assert 0.022 < frac(f"{s}Arm") < 0.033 and 0.011 < frac(f"{s}ForeArm") < 0.017
        assert 0.0035 < frac(*[l for l in seg if l.startswith(f"{s}Hand")]) < 0.007
    m = mujoco.MjModel.from_xml_path(str(built / "body.xml"))
    assert abs(m.body_subtreemass[1] - M) < 1e-3
    assert (m.body_mass[1:] > 0).all() and (m.body_inertia[1:] > 0).all()


def _compile(b):
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian" autolimits="true"/><size memory="64M"/><default>{b.default_xml}</default>'
        f'<asset>{b.assets_xml}</asset><worldbody>{b.body_xml}</worldbody><tendon>{b.tendon_xml}</tendon>'
        f'<equality>{b.equality_xml}</equality><contact>{b.contact_xml}</contact><actuator>{b.actuator_xml}'
        f'</actuator><custom>{b.custom_xml}</custom></mujoco>')


@pytest.mark.parametrize("preset", ["v2", "v3"])
def test_load_body_presets(built, preset):
    from hoigenbench.sim.body import load_body, resolve_body
    o = resolve_body({"preset": preset})
    b = load_body(SUBJ, hand=o["hand"], pads=o["pads"], limits=o["limits"], options=o)
    m = _compile(b)
    assert abs(b.mass_kg - m.body_subtreemass[1]) < 1e-3 and 72 < b.mass_kg < 78
    c = load_body(None, hand=o["hand"], pads=o["pads"], limits=o["limits"], options=o)     # c000, same options
    assert b.actuator_names == c.actuator_names and b.joint_names == c.joint_names and b.link_names == c.link_names
    if preset == "v3":
        from hoigenbench.sim import colliders as C
        hull = C.trunk_pieces(C.skin(SUBJ)) == "hull"           # (2026-11-13) the SMPL-X trunk's convex pieces
        for g in range(m.ngeom):
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                bn = m.body(m.geom_bodyid[g]).name
                want = mujoco.mjtGeom.mjGEOM_SPHERE if "_pad" in bn else \
                    mujoco.mjtGeom.mjGEOM_MESH if hull and bn in C.TRUNK_LINKS else mujoco.mjtGeom.mjGEOM_CAPSULE
                assert m.geom_type[g] == want, m.geom(g).name
        assert b.selfcol is not None


def test_hand_rig(built):
    """The v2 hand is SMPL-X's own right hand: sized to the generated body.xml it needs no scaling (bone_scale 1,
    g 1); the rig skin caps cleanly at the wrist; every hand body (incl. the synthesized metacarpals) owns skin."""
    from hoigenbench.sim import hand as H
    key = H.rig_key(SUBJ)
    assert key == S.rig_file("neutral").name
    r = H.rig(key)
    assert r["bind"].shape == (25, 4, 4) and r["W"].shape == (len(r["V"]), 25)
    assert np.allclose(r["W"].sum(1), 1.0, atol=1e-5) and (r["W"] >= -1e-7).all()
    closed = H.closed_skin(r["V"], r["F"])
    assert closed.is_watertight and closed.is_winding_consistent and closed.volume > 0
    G = H.hand_geometry(SUBJ, "Right", pads=True)
    assert np.allclose(G["sk"]["bone_scale"], 1.0, atol=1e-6) and abs(G["sk"]["g"] - 1.0) < 1e-6
    own = G["own"]
    for j in H.BODY_JOINTS:
        assert (own == j).sum() >= 8, H.JOINTS[j]
    hp = H.build_hand("Right", SUBJ, pads=True)
    assert abs(hp.info["mass_kg"] + hp.info["pad_mass_kg"] - hp.info["subject_hand_mass_kg"]) < 1e-6
    assert abs(100 * hp.info["hand_length_m"] - hp.info["subject_hand_length_cm"]) < 1.0
    sim = H.HandSim([hp], pads=True)
    sim.step(200)
    assert np.isfinite(sim.data.qpos).all()


def test_mass_only_rebuild_keeps_geometry(built, monkeypatch, tmp_path):
    """A GENERATOR_VERSION bump alone (masses) rewrites body.xml and subject.json only: the skin, topology and hand rig
    (and so the capsule caches keyed on them) stay byte-identical, body.xml's geometry is unchanged; the geometry key
    carries GEOMETRY_VERSION, not GENERATOR_VERSION. On a copy of the outputs."""
    import shutil
    people, skin = tmp_path / "people", tmp_path / "skin"
    (people / S.VERSION / "neutral").mkdir(parents=True)
    skin.mkdir()
    for p in S.outputs("neutral"):
        shutil.copy2(p, (people / S.VERSION / "neutral" / p.name) if p.parent == built else skin / p.name)
    monkeypatch.setattr(S, "PEOPLE_DIR", people)
    monkeypatch.setattr(S, "SKIN_DIR", skin)
    monkeypatch.setattr(S, "_VERIFIED", {})
    monkeypatch.setattr(S, "_clear_caches", lambda: None)
    key = S.model_key("neutral")
    assert key["generator_version"] == S.GEOMETRY_VERSION
    sj = S.subject_dir("neutral") / "subject.json"
    js = json.loads(sj.read_text())
    js["smplx"]["generator_version"] = S.GENERATOR_VERSION - 1               # as if written by the previous generator
    sj.write_text(json.dumps(js))
    geo = [skin / p.name for p in S.outputs("neutral")[2:]]
    before = {p: p.read_bytes() for p in geo}
    xml0 = (S.subject_dir("neutral") / "body.xml").read_text()
    calls = []
    monkeypatch.setattr(S, "build", lambda *a, **k: calls.append(a))         # a full rebuild would be a failure
    S.ensure(SUBJ)
    assert not calls
    assert S._stored_generator("neutral") == S.GENERATOR_VERSION
    assert S._stored_key("neutral") == S._key_str(key)
    assert all(p.read_bytes() == before[p] for p in geo)
    # the copy was written by the full build at this GENERATOR_VERSION (the `built` fixture): the mass-only path gives
    # the same file, inertials included, bit for bit (both write smplx_body._body_xml's output)
    assert (S.subject_dir("neutral") / "body.xml").read_text() == xml0


def test_missing_model_files(monkeypatch, tmp_path):
    """Without the model files: generated outputs (this generator version) are used as they are; with none, a clear
    error says where to get SMPL-X."""
    monkeypatch.setenv(S.MODEL_ENV, str(tmp_path / "no_models"))
    monkeypatch.setattr(S, "_VERIFIED", {})
    S.ensure(SUBJ)                                         # the generated neutral subject is enough
    monkeypatch.setattr(S, "_VERIFIED", {})
    monkeypatch.setattr(S, "PEOPLE_DIR", tmp_path / "people")
    with pytest.raises(FileNotFoundError, match="smpl-x.is.tue.mpg.de"):
        S.ensure(SUBJ)
    with pytest.raises(ValueError):
        S.ensure({"set": "smplx", "version": "v1_1", "id": "child"})
