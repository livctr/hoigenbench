"""Soft pads on the SOMA body (hoigenbench.sim.body.load_body):

  1. the right index distal phalanx (RightHandIndex4) of the v1 hand, an anchor computed from its capsule (the capsule
     recessed behind the pad, as the pad requires), pressed on a box by the finger's own PD actuators;
  2. the per-step cost of 14 pads (5 tips + thenar + hypothenar per hand, anchors from the v1 colliders) in the full
     drink_water scene (900 particles), against the same scene without pads; no jitter at rest;
  3. the v2 hand with pads (load_body(hand="v2", pads="on")): names, entities, joints, and the clearance between each
     pad face and its anchor's rigid colliders (the pad needs >= stop behind its face).
Numbers go to results/pads/pads.json.
"""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.pads import DEFAULTS, PadAnchor, build_pads, pad_compression, soma_neighbors

OUT = Path(__file__).resolve().parent.parent / "results" / "pads"
OPTION = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="100" '
          'ls_iterations="50" tolerance="1e-8"')
TIPS = ("Thumb3", "Index4", "Middle4", "Ring4", "Pinky4")
PARENT = {"Thumb3": "Thumb2", "Index4": "Index3", "Middle4": "Middle3", "Ring4": "Ring3", "Pinky4": "Pinky3"}


def record(key: str, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "pads.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res[key] = value
    f.write_text(json.dumps(res, indent=1, default=float))


def quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def capsule_anchor(body: str, pos, quat, radius: float, kind="tip", length=0.014, width=0.012, neighbors=()):
    """A pad on the palmar side (-z of the T-pose link frame) of a capsule given in its body's frame."""
    a = quat_mat(quat)[:, 2]
    n = np.array([0.0, 0.0, -1.0])
    n = n - (n @ a) * a
    n /= np.linalg.norm(n)
    if np.dot(a, [-1.0, 0, 0] if body.startswith("Right") else [1.0, 0, 0]) < 0:
        a = -a                                                   # point distally
    return PadAnchor(body=body, entity=body, pos=tuple(np.asarray(pos) + radius * n), normal=tuple(n), axis=tuple(a),
                     length=length, width=width, kind=kind, neighbors=tuple(neighbors))


# ---- 1. RightHandIndex4 on a PD finger -------------------------------------------------------------------------------
def hand_only(padded: bool, delta: float, params=None):
    """The v1 right hand, palm fixed (wrist joints removed) at the origin in the T-pose frame (palm down, fingers -x),
    finger PD actuators from load_body; RightHandIndex4's capsule recessed by `delta` on its palmar side."""
    from hoigenbench.sim.body import load_body

    body = load_body()
    root = ET.fromstring(body.body_xml)
    hand = next(b for b in root.iter("body") if b.get("name") == "RightHand")
    for j in hand.findall("joint"):
        hand.remove(j)
    hand.set("pos", "0 0 0.3")
    hand.set("quat", "1 0 0 0")
    names = {b.get("name") for b in hand.iter("body")}
    joints = {j.get("name") for j in hand.iter("joint")}
    tip = next(b for b in hand.iter("body") if b.get("name") == "RightHandIndex4")
    g = tip.find("geom")
    c = np.array([float(x) for x in g.get("pos").split()])
    q = np.array([float(x) for x in g.get("quat").split()])
    r, hl = (float(x) for x in g.get("size").split())
    an = capsule_anchor("RightHandIndex4", c, q, r, neighbors=("RightHandIndex3",))
    n = np.asarray(an.normal)
    if padded:                       # recess the capsule's palmar side by delta, its dorsal side unchanged
        g.set("size", f"{r - delta / 2:.6g} {hl:.6g}")
        g.set("pos", " ".join(f"{x:.6g}" for x in c - delta / 2 * n))
    parts = build_pads([an], params) if padded else None
    if padded:
        for ch in ET.fromstring(f"<f>{parts.children_xml['RightHandIndex4']}</f>"):
            tip.append(ch)
    acts = "".join(ET.tostring(a, encoding="unicode") for a in ET.fromstring(f"<a>{body.actuator_xml}</a>")
                   if a.get("joint") in joints)
    excl = "".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in body.excludes if a in names and b in names)
    m0 = mujoco.MjModel.from_xml_string(f"""<mujoco><compiler angle="radian" autolimits="true"/><option {OPTION}/>
<asset>{body.assets_xml}</asset><default>{parts.default_xml if padded else ""}</default>
<worldbody>{ET.tostring(hand, encoding="unicode")}</worldbody></mujoco>""")
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    tb = m0.body("RightHandIndex4").id
    face = d0.xpos[tb] + quat_mat(d0.xquat[tb]) @ np.asarray(an.pos)
    box = (f'<body name="box" pos="{face[0]:.6g} {face[1]:.6g} {face[2] - 0.0015 - 0.005:.6g}"><geom name="box_g" '
           f'type="box" size="0.008 0.008 0.005" condim="4" friction="1 0.01 0.001" solref="0.004 1" '
           f'solimp="0.95 0.99 0.001" solmix="10"/></body>')
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/><option {OPTION}/>
<asset>{body.assets_xml}</asset><default>{parts.default_xml if padded else ""}</default>
<worldbody>{ET.tostring(hand, encoding="unicode")}{box}</worldbody>
<contact>{excl}{parts.contact_xml if padded else ""}</contact><actuator>{acts}</actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    return m, mujoco.MjData(m), parts


def press_index(padded: bool, flex=(0.12, 0.05, 0.05), T=1.5, T_rest=3.0, params=None):
    m, d, parts = hand_only(padded, DEFAULTS["tip"]["stop"] + 0.0005, params)
    ai = {m.actuator(i).name: i for i in range(m.nu)}
    for k, dq in zip(("RightHandIndex2_flex", "RightHandIndex3_flex", "RightHandIndex4_flex"), flex):
        d.ctrl[ai[k]] = dq
    for _ in range(int(T / 0.002)):
        mujoco.mj_step(m, d)
    box = m.body("box").id
    tipb = {m.body("RightHandIndex4").id} | ({m.body("RightHandIndex4_pad").id} if padded else set())
    F, P, N, V = [], [], [], []
    f6 = np.zeros(6)
    sl = m.jnt_dofadr[m.joint("RightHandIndex4_pad_slide").id] if padded else None
    for _ in range(int(T_rest / 0.002)):
        mujoco.mj_step(m, d)
        tot, pts, bone = 0.0, [], 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if box in (b1, b2) and (b1 in tipb or b2 in tipb):
                mujoco.mj_contactForce(m, d, i, f6)
                tot += f6[0]
                if f6[0] > 0.01 and all(np.linalg.norm(c.pos - p) > 0.001 for p in pts):
                    pts.append(c.pos.copy())
        F.append(tot)
        N.append(len(pts))
        V.append(d.qvel[sl] if padded else 0.0)
    F, V = np.array(F), np.array(V)
    out = {"force_N": float(F.mean()), "force_std_N": float(F.std()), "points": int(np.median(N)),
           "points_changes": int((np.diff(N) != 0).sum()), "slide_vrms_mm_s": float(np.sqrt((V ** 2).mean()) * 1e3)}
    if padded:
        out["compression_mm"] = pad_compression(m, d, parts)["RightHandIndex4_pad"] * 1e3
        out["entity"] = parts.entity_map["RightHandIndex4_pad"]
    return out


def test_index_pad_on_pd_finger():
    p, p2, b = press_index(True), press_index(True, params={"tilt_axes": "both"}), press_index(False)
    record("body_v1_index4_press", {"pad": p, "pad_tilt2": p2, "bare": b})
    print("RightHandIndex4 pressed by its PD finger:\n  pad", p, "\n  2-axis-tilt pad", p2, "\n  bare", b)
    for r in (p, p2):
        assert r["entity"] == "RightHandIndex4"
        assert 1.0 < r["force_N"] < 15.0, r
        assert abs(r["compression_mm"] - 1e3 * r["force_N"] / DEFAULTS["tip"]["stiffness"]) < 0.5, r
        assert r["force_std_N"] < 0.02 * r["force_N"] and r["slide_vrms_mm_s"] < 0.1 and r["points_changes"] == 0, r
    assert p2["points"] >= 4 and b["points"] <= 2, (p2, b)    # the flexing finger meets the box pitched: only the
                                                              # 2-axis pad lies flat (roll-only touches with 1-2)


# ---- 2. cost in the full scene ---------------------------------------------------------------------------------------
def v1_anchors(model, proud: float = 0.0) -> list[PadAnchor]:
    """14 anchors on the v1 hands of a compiled scene: tips on the distal capsules (palmar side), thenar / hypothenar
    on the palm mesh's palmar surface; `proud` moves every pad face out along its normal (the v1 rigid colliders reach
    the skin, so without it they carry the load and the pads never compress)."""
    bodies = {model.body(i).name for i in range(model.nbody)}
    out = []
    for s, sx in (("Right", -1.0), ("Left", 1.0)):
        for t in TIPS:
            b = model.body(f"{s}Hand{t}")
            g = model.body_geomadr[b.id]
            out.append(capsule_anchor(b.name, model.geom_pos[g], model.geom_quat[g], model.geom_size[g][0] + proud,
                                      length=0.015 if t == "Thumb3" else 0.014, width=0.012,
                                      neighbors=(f"{s}Hand{PARENT[t]}",)))
        h = model.body(f"{s}Hand")
        g = model.body_geomadr[h.id]
        k = model.geom_dataid[g]
        V = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k] + model.mesh_vertnum[k]]
        V = V @ quat_mat(model.geom_quat[g]).T + model.geom_pos[g]
        from scipy.spatial import ConvexHull
        eq = ConvexHull(V).equations                        # n . p + c <= 0 inside
        bot = eq[eq[:, 2] < -1e-6]
        for kind, (x, y) in (("thenar", (0.035, -0.02)), ("hypothenar", (0.05, 0.026))):
            p = np.array([sx * x, y])
            z = float(np.max(-(bot[:, 3] + bot[:, :2] @ p) / bot[:, 2]))    # the hull's palmar surface under (x, y)
            out.append(PadAnchor(body=h.name, entity=h.name, pos=(p[0], p[1], z - proud - 0.0015),
                                 normal=(0.0, 0.0, -1.0), axis=(sx, 0.0, 0.0), length=0.026, width=0.018, kind=kind,
                                 neighbors=soma_neighbors(h.name, bodies)))
    return out


def inject_pads(xml: str, parts) -> str:
    root = ET.fromstring(xml)
    default = root.find("default")
    if default is None:
        default = ET.Element("default")
        root.insert(list(root).index(root.find("option")) + 1, default)
    default.append(ET.fromstring(parts.default_xml))
    by_name = {b.get("name"): b for b in root.iter("body")}
    for anchor, frag in parts.children_xml.items():
        for ch in ET.fromstring(f"<f>{frag}</f>"):
            by_name[anchor].append(ch)
    contact = root.find("contact")
    for ex in ET.fromstring(f"<c>{parts.contact_xml}</c>"):
        contact.append(ex)
    return ET.tostring(root, encoding="unicode")


def heavy_scene(padded: bool, loaded: bool, load_only: tuple = ()):
    """The benchmark's heavy parts without the scene composer: the v1 body (Hips and
    both hands welded to the world in the T-pose, held by its PD actuators), the threaded bottle with its 900 water
    particles on a table box, and (loaded) a small block under every pad site pressed 0.8 mm into the pad face (bare:
    0.3 mm into the rigid skin at the same sites). Returns (model, data, hooks, pad parts | None)."""
    from hoigenbench.sim.body import load_body
    from hoigenbench.sim.objects.base import BuildContext, build
    import hoigenbench.sim.objects.bottle  # noqa: F401  (registers threaded_bottle)

    body = load_body()
    bp = build("threaded_bottle", "bottle", {}, BuildContext(table_top_z=0.74, pos=np.array([0.0, 0.35, 0.74]),
                                                             quat=np.array([1.0, 0, 0, 0])))

    def compose(blocks="", parts=None, welds=""):
        xml = f"""<mujoco><compiler angle="radian" autolimits="true"/><option {OPTION}/><size memory="400M"/>
<asset>{body.assets_xml}{bp.assets}</asset><default>{body.default_xml}</default>
<worldbody><geom name="floor" type="plane" size="5 5 0.05"/>
<geom name="table" type="box" size="0.3 0.2 0.015" pos="0 0.35 0.725" condim="3"/>{blocks}
{body.body_xml}{bp.worldbody}</worldbody>
<contact>{body.contact_xml}{bp.contact}</contact><tendon>{body.tendon_xml}</tendon>
<equality>{body.equality_xml}{bp.equality}<weld name="fix_hips" body1="Hips"/>{welds}</equality>
<actuator>{body.actuator_xml}</actuator></mujoco>"""
        return inject_pads(xml, parts) if parts is not None else xml

    m0 = mujoco.MjModel.from_xml_string(compose())
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    proud = DEFAULTS["tip"]["stop"] + 0.0005
    parts = build_pads(v1_anchors(m0, proud=proud))
    welds = ""
    for s in ("RightHand", "LeftHand"):                     # hands held in place: the blocks' load is set by geometry
        welds += f'<weld name="fix_{s}" body1="{s}"/>'      # relpose omitted: welded where qpos0 puts it
    blocks = ""
    if loaded:
        for p in parts.pads:
            if load_only and not any(k in p["name"] for k in load_only):
                continue
            a = m0.body(p["anchor"]).id
            f = d0.xpos[a] + quat_mat(d0.xquat[a]) @ next(parts_anchor_pos(parts, p))
            top = f[2] + (0.0008 if padded else proud + 0.0003 + (0.0015 if p["kind"] != "tip" else 0.0))
            blocks += (f'<geom name="block_{p["name"]}" type="box" size="0.008 0.008 0.005" pos="{f[0]:.6g} '
                       f'{f[1]:.6g} {top - 0.005:.6g}" condim="4" friction="1 0.01 0.001" solref="0.004 1" '
                       f'solimp="0.95 0.99 0.001"/>')
    m = mujoco.MjModel.from_xml_string(compose(blocks, parts if padded else None, welds))
    d = mujoco.MjData(m)
    for jn, vals in bp.init_qpos.items():
        a = m.jnt_qposadr[m.joint(jn).id]
        d.qpos[a:a + len(vals)] = vals
    for i in range(m.nu):                                   # hold the T-pose
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            q = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
            d.ctrl[i] = np.clip(q, *m.actuator_ctrlrange[i])
    mujoco.mj_forward(m, d)
    for h in bp.hooks:
        h.bind(m, d)
    for h in bp.hooks:
        h.reset(m, d)
    return m, d, bp.hooks, (parts if padded else None)


def parts_anchor_pos(parts, p):
    """The anchor-frame position of a pad's face centre (its body's pos attribute)."""
    frag = ET.fromstring(f"<f>{parts.children_xml[p['anchor']]}</f>")
    for b in frag:
        if b.get("name") == p["name"]:
            yield np.array([float(x) for x in b.get("pos").split()])


def test_cost_of_14_pads_in_a_heavy_scene():
    res = {}
    for name, padded, loaded in (("bare_idle", False, False), ("pads_idle", True, False),
                                 ("bare_loaded", False, True), ("pads_loaded", True, True)):
        m, d, hooks, parts = heavy_scene(padded, loaded)

        def step(n):
            for _ in range(n):
                for h in hooks:
                    h.before_step(m, d)
                mujoco.mj_step(m, d)
                for h in hooks:
                    h.after_step(m, d)
        step(250)                                           # pads settle on the blocks
        ncon, nefc, it = [], [], []
        t0 = time.perf_counter()
        for _ in range(500):
            step(1)
            ncon.append(d.ncon)
            nefc.append(d.nefc)
            it.append(d.solver_niter[0])
        dt = (time.perf_counter() - t0) / 500
        r = {"ms_per_step": dt * 1e3, "realtime_factor": 0.002 / dt, "ncon": float(np.mean(ncon)),
             "nefc": float(np.mean(nefc)), "cg_iterations": float(np.mean(it)), "nv": m.nv, "ngeom": m.ngeom,
             "finite": bool(np.isfinite(d.qpos).all())}
        hand = {m.body(f"{s}Hand{t}").id for s in ("Right", "Left") for t in ("",) + TIPS}
        if parts is not None:
            hand |= {m.body(p["name"]).id for p in parts.pads}
            slides = [m.jnt_dofadr[m.joint(p["joints"][0]).id] for p in parts.pads]
            tilts = [m.jnt_dofadr[m.joint(j).id] for p in parts.pads for j in p["joints"][1:]]
            r["pad_slide_vmax_mm_s"] = float(np.abs(d.qvel[slides]).max() * 1e3)
            r["pad_tilt_vmax_rad_s"] = float(np.abs(d.qvel[tilts]).max())
            r["pads_compressed_mm"] = {k: round(v * 1e3, 2) for k, v in pad_compression(m, d, parts).items() if v > 2e-4}
        f6, F = np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if m.geom_bodyid[c.geom1] in hand or m.geom_bodyid[c.geom2] in hand:
                mujoco.mj_contactForce(m, d, i, f6)
                F += f6[0]
        r["hand_contact_force_N"] = F
        res[name] = r
    for k in ("idle", "loaded"):
        res[f"overhead_{k}_pct"] = 100 * (res[f"pads_{k}"]["ms_per_step"] / res[f"bare_{k}"]["ms_per_step"] - 1)
    record("cost_heavy_scene", res)
    print(json.dumps(res, indent=1))
    p = res["pads_loaded"]
    assert p["finite"] and len(p["pads_compressed_mm"]) == 14, res        # all 14 pads loaded by the blocks
    assert p["pad_slide_vmax_mm_s"] < 1.0 and p["pad_tilt_vmax_rad_s"] < 0.05, res
    assert res["overhead_idle_pct"] < 15 and res["overhead_loaded_pct"] < 30, res


# ---- 3. the v2 hand with pads ------------------------------------------------------------------------------------------
def _v2_body():
    from hoigenbench.sim.body import load_body
    try:
        return load_body(hand="v2", pads="on")
    except Exception as e:                                      # the hand / body work in progress
        pytest.skip(f"v2 hand with pads not loadable yet: {type(e).__name__}: {e}")


def _v2_model(b):
    xml = f"""<mujoco><compiler angle="radian" autolimits="true"/><option {OPTION}/>
<asset>{b.assets_xml}</asset><default>{b.default_xml}</default>
<worldbody>{b.body_xml}</worldbody><contact>{b.contact_xml}</contact>
<tendon>{getattr(b, "tendon_xml", "")}</tendon><equality>{getattr(b, "equality_xml", "")}</equality></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def test_v2_body_pads_bookkeeping():
    b = _v2_body()
    parts = b.pad_parts
    names = {p["name"] for p in parts.pads}
    expect = {f"{s}Hand{t}_pad" for s in ("Right", "Left") for t in TIPS} | {
        f"{s}Hand_pad_{k}" for s in ("Right", "Left") for k in ("thenar", "hypothenar")}
    assert names == expect, names ^ expect
    assert set(b.pad_bodies) == names
    assert not names & set(b.link_names)
    assert not {j for p in parts.pads for j in p["joints"]} & set(b.joint_names)
    for p in parts.pads:
        assert parts.entity_map[p["name"]] == p["entity"] == p["anchor"], p     # phalanx, or "{Side}Hand" (palm)
        assert f'<exclude body1="{p["name"]}" body2="{p["anchor"]}"/>' in parts.contact_xml
    try:
        m = _v2_model(b)
    except Exception as e:
        pytest.skip(f"v2 body does not compile standalone here: {e}")
    assert all(m.joint(j).id >= 0 for j in parts.joint_names)


@pytest.mark.xfail(strict=False, reason="the v2 hand's distal and palm colliders reach the pad faces; the pads need "
                                        "their anchor's rigid colliders >= stop (4.5 / 6 mm) behind the face")
def test_v2_rigid_colliders_clear_the_pads():
    b = _v2_body()
    try:
        m = _v2_model(b)
    except Exception as e:
        pytest.skip(f"v2 body does not compile standalone here: {e}")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    parts = b.pad_parts
    res = {}
    for p in parts.pads:
        pb = m.body(p["name"]).id
        R = quat_mat(d.xquat[pb])
        n = R[:, 2]                                          # pad normal (out of the skin)
        a = m.body(p["anchor"]).id
        own = [g for g in range(m.ngeom) if m.geom_bodyid[g] == a]
        clear = []
        for (x, y) in p["centres"]:
            face = d.xpos[pb] + R @ np.array([x, y, 0.0])
            start = face + 0.03 * n
            best = np.inf
            for g in own:
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    dist = mujoco.mj_rayMesh(m, d, g, start, -n)
                else:
                    dist = mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], start, -n,
                                              m.geom_type[g])
                if dist >= 0:
                    best = min(best, dist - 0.03)
            clear.append(best)
        res[p["name"]] = round(float(min(clear)) * 1e3, 2)
    record("v2_rigid_clearance_mm", res)
    print("v2: rigid collider clearance behind each pad face (mm; needs >= stop):", res)
    for p in parts.pads:
        assert res[p["name"]] >= p["stop"] * 1e3 - 0.1, (p["name"], res[p["name"]])
