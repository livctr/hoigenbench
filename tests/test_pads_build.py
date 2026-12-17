"""hoigenbench.sim.pads.build_pads: names, frames, XML, exclusions, entities and parameters (no physics)."""
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.pads import DEFAULTS, PadAnchor, PadParts, build_pads, pad_frame, resolve_params, soma_neighbors


def anchors():
    return [
        PadAnchor("RightHandIndex4", "RightHandIndex4", (-0.016, 0.0, -0.0062), (0, 0, -1), (-1, 0, 0), 0.014, 0.012,
                  "tip", neighbors=("RightHandIndex3",)),
        PadAnchor("RightHand", "RightHand", (-0.035, -0.02, -0.02), (0, 0, -1), (-1, 0, 0), 0.026, 0.018, "thenar",
                  neighbors=("RightHandThumb1",)),
        PadAnchor("RightHand", "RightHand", (-0.05, 0.026, -0.02), (0, 0, -1), (-1, 0, 0), 0.026, 0.018, "hypothenar"),
    ]


def model(parts: PadParts):
    bodies = "".join(
        f'<body name="{b}" pos="{i * 0.1} 0 0.3"><joint name="{b}_j" type="hinge"/>'
        f'<geom type="capsule" size="0.005 0.01" mass="0.01"/>{parts.children_xml.get(b, "")}</body>'
        for i, b in enumerate(("RightHand", "RightHandIndex4", "RightHandIndex3", "RightHandThumb1")))
    xml = (f'<mujoco><compiler angle="radian" autolimits="true"/><default>{parts.default_xml}</default>'
           f'<worldbody>{bodies}</worldbody><contact>{parts.contact_xml}</contact></mujoco>')
    return mujoco.MjModel.from_xml_string(xml)


def test_names_entities_and_exclusions():
    parts = build_pads(anchors())
    assert [p["name"] for p in parts.pads] == ["RightHandIndex4_pad", "RightHand_pad_thenar", "RightHand_pad_hypothenar"]
    assert parts.entity_map == {"RightHandIndex4_pad": "RightHandIndex4", "RightHand_pad_thenar": "RightHand",
                                "RightHand_pad_hypothenar": "RightHand"}
    assert set(parts.children_xml) == {"RightHandIndex4", "RightHand"}
    ex = {(e.get("body1"), e.get("body2")) for e in ET.fromstring(f"<c>{parts.contact_xml}</c>")}
    assert ex == {("RightHandIndex4_pad", "RightHandIndex4"), ("RightHandIndex4_pad", "RightHandIndex3"),
                  ("RightHand_pad_thenar", "RightHand"), ("RightHand_pad_thenar", "RightHandThumb1"),
                  ("RightHand_pad_hypothenar", "RightHand"), ("RightHand_pad_thenar", "RightHand_pad_hypothenar")}
    tilt = DEFAULTS["common"]["tilt_axes"]
    per_pad = 1 + {"both": 2, "roll": 1, "pitch": 1}[tilt]
    assert len(parts.joint_names) == 3 * per_pad
    assert all(j.startswith(p["name"] + "_") for p in parts.pads for j in p["joints"])
    assert [p["joints"][0] for p in parts.pads] == [f'{p["name"]}_slide' for p in parts.pads]


def test_compiles_passive_with_gravcomp_and_frames():
    parts = build_pads(anchors())
    m = model(parts)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert m.nu == 0                                            # tissue: no actuators
    for p in parts.pads:
        b = m.body(p["name"])
        assert m.body_gravcomp[b.id] == 1.0
        assert m.body(b.parentid[0]).name == p["anchor"]
        assert 0.001 <= m.body_mass[b.id] <= 0.005
        j = m.joint(p["joints"][0])
        assert j.type[0] == mujoco.mjtJoint.mjJNT_SLIDE
        lo, hi = m.jnt_range[j.id]
        assert lo == pytest.approx(-p["stop"]) and 0 < hi <= 0.002
        assert m.jnt_stiffness[j.id] > 0 and m.dof_damping[m.jnt_dofadr[j.id]] > 0
        assert len(p["geoms"]) == 5 and all(m.geom(g).type[0] == mujoco.mjtGeom.mjGEOM_SPHERE for g in p["geoms"])
        assert m.geom(p["geoms"][0]).condim[0] == 4 and m.geom(p["geoms"][0]).friction[0] == pytest.approx(1.2)
    # the pad's outer face (sphere surfaces) sits on the anchor's skin point; its z axis is the palmar normal
    an = anchors()[0]
    pb = m.body("RightHandIndex4_pad").id
    ab = m.body("RightHandIndex4").id
    R = d.xmat[pb].reshape(3, 3)
    Ra = d.xmat[ab].reshape(3, 3)
    assert np.allclose(R[:, 2], Ra @ np.array(an.normal), atol=1e-9)
    assert np.allclose(R[:, 0], Ra @ np.array(an.axis), atol=1e-9)
    g = m.geom(parts.pads[0]["geoms"][0]).id
    face = d.geom_xpos[g] + R[:, 2] * m.geom_size[g][0]
    assert np.allclose(face, d.xpos[ab] + Ra @ np.array(an.pos), atol=1e-9)


def test_params_override_and_rigid_option():
    P = resolve_params({"tip": {"stiffness": 2000.0}, "tilt_deg": 0, "friction": (1.0, 0.002, 0.0001)})
    assert P["tip"]["stiffness"] == 2000.0 and P["palm"]["stiffness"] == DEFAULTS["palm"]["stiffness"]
    assert P["tip"]["tilt_deg"] == 0 and P["palm"]["tilt_deg"] == 0 and P["palm"]["friction"][0] == 1.0
    parts = build_pads(anchors(), {"tilt_deg": 0})
    assert parts.joint_names == [f'{p["name"]}_slide' for p in parts.pads]
    parts = build_pads(anchors(), {"tilt_axes": "both"})
    assert len(parts.joint_names) == 9
    m = model(parts)
    j = m.joint("RightHandIndex4_pad_pitch")
    assert m.jnt_range[j.id][1] == pytest.approx(math.radians(DEFAULTS["tip"]["tilt_deg"]))


def test_errors_and_helpers():
    bad = PadAnchor("A", "A", (0, 0, 0), (0, 0, 1), (0, 0, 1), 0.01, 0.01, "tip")
    with pytest.raises(ValueError):
        build_pads([bad])                                       # axis parallel to the normal
    with pytest.raises(ValueError):
        build_pads([anchors()[0], anchors()[0]])                # duplicate pad
    with pytest.raises(ValueError):
        build_pads([PadAnchor("A", "A", (0, 0, 0), (0, 0, 1), (1, 0, 0), 0.01, 0.01, "heel")])
    R = pad_frame(PadAnchor("A", "A", (0, 0, 0), (0, 0, 2), (1, 0, 0.3), 0.01, 0.01, "tip"))
    assert np.allclose(R.T @ R, np.eye(3)) and np.allclose(R[:, 2], [0, 0, 1]) and np.isclose(np.linalg.det(R), 1)
    bodies = {"RightHand", "RightHandIndex3", "RightHandIndex4", "RightHandThumb1", "RightHandIndex2"}
    assert soma_neighbors("RightHandIndex4", bodies) == ("RightHandIndex3",)
    assert set(soma_neighbors("RightHand", bodies)) == {"RightHandThumb1", "RightHandIndex2"}


# ---- dynamic pads (contact v3 tips, 2026-11-13): the per-step runtime -------------------------------------------------
def _dyn_model(parts: PadParts, custom: bool):
    bodies = "".join(
        f'<body name="{b}" pos="{i * 0.1} 0 0.3"><joint name="{b}_j" type="hinge"/>'
        f'<geom type="capsule" size="0.005 0.01" mass="0.01"/>{parts.children_xml.get(b, "")}</body>'
        for i, b in enumerate(("RightHand", "RightHandIndex4", "RightHandIndex3", "RightHandThumb1")))
    cu = f"<custom>{parts.custom_xml}</custom>" if custom else ""
    xml = (f'<mujoco><compiler angle="radian" autolimits="true"/><default>{parts.default_xml}</default>{cu}'
           f'<worldbody>{bodies}</worldbody><contact>{parts.contact_xml}</contact></mujoco>')
    return mujoco.MjModel.from_xml_string(xml)


def test_dynamic_pad_runtime():
    """The tip pad of contact v3 is dynamic: its <custom> data round-trips (from_model == from_parts), its load is the
    slide's static law (a MuJoCo joint limit's soft-constraint equilibrium: checked against a simulated slide pressed with
    a constant force), mu / torsion / ring radius follow contact_model, apply() is a function of qpos alone (repeatable,
    order-free) and touches only the dynamic pad's spheres; v2 has no runtime."""
    from hoigenbench.sim import contact_model as cm
    from hoigenbench.sim.pads import PadRuntime, effective_mu, pad_runtime, pad_state
    parts = build_pads(anchors(), cm.pad_params("v3"))
    assert [p["dynamic"] for p in parts.pads] == [True, False, False] and parts.custom_xml
    assert build_pads(anchors()).custom_xml == "" and build_pads(anchors(), cm.pad_params("v2")).custom_xml == ""
    m = _dyn_model(parts, custom=True)
    rt, rp = pad_runtime(m), PadRuntime.from_parts(_dyn_model(parts, custom=False), parts)
    assert rt.ok and rp.ok and rt.names == rp.names == ["RightHandIndex4_pad"] and rt.npt == 9
    assert not pad_runtime(model(build_pads(anchors()))).ok
    d = mujoco.MjData(m)
    q = m.jnt_qposadr[m.joint("RightHandIndex4_pad_slide").id]
    # the static law against a simulated equilibrium: the slide pressed with F (dof_invweight0 = 1 / (mass + armature)
    # inside a tree, as here and in a hand)
    for F in (0.3, 1.0, 3.0, 8.0):
        d2 = mujoco.MjData(m)
        m.opt.gravity[:] = 0
        dof = m.jnt_dofadr[m.joint("RightHandIndex4_pad_slide").id]
        d2.qfrc_applied[dof] = -F
        hinge = [m.jnt_dofadr[m.joint(f"{b}_j").id] for b in ("RightHand", "RightHandIndex4")]
        for _ in range(1500):
            d2.qvel[hinge] = 0
            mujoco.mj_step(m, d2)
        assert abs(rt.loads(d2.qpos)[0] - F) < 0.02 * F + 0.005, (F, rt.loads(d2.qpos)[0])
    for c in (0.0, 0.0015, 0.003, 0.0045):
        d.qpos[q] = -c
        st = rt.state(d.qpos)
        F = st["load"][0]
        assert abs(st["mu"][0] - cm.mu_load(F)) < 1e-9 and abs(st["a"][0] - cm.patch_radius_load(F)) < 1e-12
        assert abs(st["R"][0] - cm.RING_K * st["a"][0]) < 1e-12
        assert abs(st["mu_t"][0] - (2 / 3) * st["mu"][0] * st["a"][0] / 3) < 1e-12
        before = (m.geom_friction.copy(), m.geom_pos.copy())
        rt.apply(m, d)
        f1, p1 = m.geom_friction.copy(), m.geom_pos.copy()
        rt.apply(m, d)
        assert np.array_equal(f1, m.geom_friction) and np.array_equal(p1, m.geom_pos)
        changed = np.nonzero((f1 != before[0]).any(1) | (p1 != before[1]).any(1))[0]
        assert set(changed) <= set(rt.g.ravel().tolist())
        g = int(rt.g[0, 3])
        assert abs(effective_mu(m, d, g) - st["mu"][0]) < 1e-12
        assert abs(np.hypot(*m.geom_pos[g][:2]) - st["R"][0]) < 1e-12
        assert set(pad_state(m, d)) == {"RightHandIndex4_pad"}
    pal = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("RightHand_pad_thenar_s")]
    assert effective_mu(m, d, pal[0]) == float(m.geom_friction[pal[0], 0])
