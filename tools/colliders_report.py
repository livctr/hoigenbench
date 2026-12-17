"""Body v3 (W2) collider evidence: fit metrics (hulls vs capsules), rest overlaps, 3D-viewer geometry and renders.

    .venv/bin/python tools/colliders_report.py [--subjects clinicians/v2/c000 smplx/v1_1/neutral ...] [--no-render]

Writes results/body_v3/w2/: metrics.json (per link / region / seated, both collider sets, every subject),
geometry_tpose.json and geometry_seated.json (the first subject, c000 by default: skin mesh (SOMA's low LOD, 9006
faces; an SMPL-X subject's full mesh) plus the v2 hand's rig skin, and every collider in world coordinates: capsules
p0/p1/radius, pad spheres, the v2 hulls for comparison), and PNG renders (MUJOCO_GL=egl) of hulls vs capsules, whole body
and right hand. SMPL-X subjects work too (`--subjects smplx/v1_1/neutral clinicians/v2/c000`; hoigenbench.sim.smplx_body).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one core per worker (shared machine)
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "results" / "body_v3" / "w2"
SUBJECTS = ("clinicians/v2/c000",)


def _subj(s: str) -> dict:
    return dict(zip(("set", "version", "id"), s.split("/")))


def _r(x, nd=5):
    return np.round(np.asarray(x, float), nd).tolist()


def metrics_job(args):
    sid, col = args
    from hoigenbench.sim import colliders as C
    return sid, col, C.fit_metrics(_subj(sid), col)


def rest_overlaps(subject: dict, colliders: str) -> dict:
    """Body pairs (not parent-child) whose colliders interpenetrate at the T-pose (pads on, as in the scene), and
    whether body.py / hand.py already exclude them."""
    import mujoco
    from hoigenbench.sim import colliders as C
    m, d, b = C.tpose_model(subject, colliders, pads=True)
    ex = {tuple(sorted(p)) for p in b.excludes}
    m2 = mujoco.MjModel.from_xml_string(_no_excludes(m, b, subject, colliders))
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    pairs = {}
    for i in range(d2.ncon):
        c = d2.contact[i]
        b1, b2 = m2.geom_bodyid[c.geom1], m2.geom_bodyid[c.geom2]
        if m2.body_parentid[b1] == b2 or m2.body_parentid[b2] == b1:
            continue
        p = tuple(sorted((m2.body(b1).name, m2.body(b2).name)))
        if "_pad" in p[0] or "_pad" in p[1]:
            continue
        pairs[p] = min(pairs.get(p, 0.0), float(c.dist))
    out = []
    for p, dist in sorted(pairs.items()):
        out.append({"pair": list(p), "depth_mm": round(-dist * 1000, 2), "excluded": p in ex})
    return {"overlaps": out, "n_excludes": len(ex)}


def _no_excludes(m, b, subject, colliders) -> str:
    return (f'<mujoco><compiler angle="radian" autolimits="true"/><size memory="64M"/>'
            f'<default>{b.default_xml}</default><asset>{b.assets_xml}</asset><worldbody>{b.body_xml}</worldbody>'
            f'<tendon>{b.tendon_xml}</tendon><equality>{b.equality_xml}</equality></mujoco>')


def seated_start_overlaps(colliders: str, subject: dict | None = None) -> dict:
    """Upper arm vs trunk colliders (pelvis, spine, chest, neck, head, both clavicles) at drink_water's seated start:
    every interpenetrating geom pair with its depth and where along the humerus (0 = shoulder joint, 1 = elbow) the
    arm-side point lies. The arm and its own clavicle are parent and child (MuJoCo never collides them)."""
    import mujoco
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    ov = {"scene": {"objects": []}, "body": {"colliders": colliders}, **({"subject": subject} if subject else {})}
    sc = build_scene(load_task("drink_water"), overrides=ov)
    m = sc.model
    d = mujoco.MjData(m)
    d.qpos[:] = sc.pose_qpos
    mujoco.mj_forward(m, d)
    trunk = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "RightShoulder"]
    out = {}
    for S in ("Right", "Left"):
        a = m.body(f"{S}Arm").id
        j0, j1 = d.xpos[a], d.xpos[m.body(f"{S}ForeArm").id]
        rows = []
        for ga in range(m.body_geomadr[a], m.body_geomadr[a] + m.body_geomnum[a]):
            for t in trunk:
                b = m.body(t).id
                for gb in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                    ft = np.zeros(6)
                    dist = mujoco.mj_geomDistance(m, d, ga, gb, 0.05, ft)
                    if dist < 0:
                        rows.append({"arm": m.geom(ga).name, "trunk": m.geom(gb).name, "depth_mm": round(-dist * 1000, 1),
                                     "at_humerus_frac": round(float((ft[:3] - j0) @ (j1 - j0) / np.sum((j1 - j0) ** 2)),
                                                              2),
                                     "parent_child": t == f"{S}Shoulder"})
        rows.sort(key=lambda r: -r["depth_mm"])
        np_rows = [r for r in rows if not r["parent_child"]]
        out[S] = {"pairs": rows,
                  "max_depth_mm_non_parent": max([r["depth_mm"] for r in np_rows], default=0.0),
                  "max_depth_mm_distal_two_thirds": max([r["depth_mm"] for r in np_rows if r["at_humerus_frac"] > 1 / 3],
                                                        default=0.0)}
    return out


# ---- geometry for the 3D viewer -------------------------------------------------------------------------------------
def _geom_json(m, d, bodies: set) -> dict:
    from hoigenbench.sim import colliders as C
    caps, spheres, hulls, ells = [], [], [], []
    for e in C.model_geoms(m, d, bodies):
        if e["type"] == "capsule":
            caps.append({"name": e["name"], "link": e["link"], "p0": _r(e["p0"]), "p1": _r(e["p1"]),
                         "radius": round(e["radius"], 5)})
        elif e["type"] == "sphere":
            spheres.append({"name": e["name"], "link": e["link"], "center": _r(e["p0"]), "radius": round(e["radius"], 5),
                            "pad": "_pad" in e["link"]})
        elif e["type"] == "mesh":
            hulls.append({"name": e["name"], "link": e["link"], "vertices": _r(e["verts"]),
                          "faces": np.asarray(e["faces"]).tolist()})
        elif e["type"] == "ellipsoid":
            ells.append({"name": e["name"], "link": e["link"], "center": _r(e["center"]), "R": _r(e["R"]),
                         "radii": _r(e["radii"])})
    return {"capsules": caps, "spheres": spheres, "hulls": hulls, "ellipsoids": ells}


def _skin_lbs(sk, topo, m, d, rest_pos: dict) -> np.ndarray:
    """SOMA skin (all vertices) skinned to the model's current link poses: v = sum_j w_j (R_b (v - o_b) + x_b), with
    each SOMA joint mapped to the MuJoCo body that carries it (rest frames world-aligned in the native frame)."""
    names = [str(n) for n in topo["joint_names"]]
    bodies = {mbody: i for i, mbody in enumerate(m.body(i).name for i in range(m.nbody))}

    def body_of(j):
        n = names[j]
        if n.endswith("End") and "Hand" in n:
            base = n[:-3]
            n = base + ("3" if "Thumb" in base else "4")
        from hoigenbench.sim.colliders import link_of
        n = link_of(n)
        return n if n in bodies else None

    jb = [body_of(j) for j in range(len(names))]
    V = sk["V"]
    out = np.zeros_like(V)
    wsum = np.zeros(len(V))
    for k in range(topo["w_idx"].shape[1]):
        idx, w = topo["w_idx"][:, k], topo["w_val"][:, k].astype(float)
        for j in np.unique(idx[w > 0]):
            bn = jb[j]
            if bn is None:
                continue
            sel = (idx == j) & (w > 0)
            b = bodies[bn]
            R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
            out[sel] += w[sel, None] * ((V[sel] - rest_pos[bn]) @ R.T + x)
            wsum[sel] += w[sel]
    return out / np.maximum(wsum, 1e-9)[:, None]


def _hand_skin(m, d, G, side: str):
    """The v2 hand's rig skin at the model's pose (linear blend with the rig's weights mapped to the hand bodies)."""
    from hoigenbench.sim import hand as H
    Mv = H.M_MIRROR if side == "Left" else np.eye(3)
    V = G["V"] @ Mv.T
    P = G["sk"]["P"] @ Mv.T
    W = H.rig(G.get("rig"))["W"]               # the subject's hand rig (SOMA's, or an SMPL-X subject's own)
    out = np.zeros_like(V)
    for j in range(25):
        jj = j - 1 if j in H.END else j
        b = m.body(H.body_name(side, jj)).id
        R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
        out += W[:, j:j + 1] * ((V - P[jj]) @ R.T + x)
    F = H.rig(G.get("rig"))["F"]
    return out, (F[:, ::-1] if side == "Left" else F)


def geometry(subject: dict, out_dir: Path) -> dict:
    import mujoco
    from hoigenbench.sim import colliders as C, hand as H
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    sk = C.skin(subject)
    topo = C.topology(C.topology_name(subject))      # SOMA's, or an SMPL-X subject's own (faces_low = faces)
    low = topo["lod_mid_to_low"]
    Flow = topo["faces_low"]
    res = {}
    # T-pose (native frame), pads on (as in the scene)
    mc, dc, bc = C.tpose_model(subject, "capsule", pads=True)
    mh, dh, _ = C.tpose_model(subject, "hull", pads=True)
    human = {mc.body(i).name for i in range(1, mc.nbody)}
    G = H.hand_geometry(subject, "Right", pads=True, colliders="capsule")
    hand_skins = {s: _hand_skin(mc, dc, G, s) for s in ("Right", "Left")}
    tpose = {"frame": "body.xml native frame (z up, the subject faces -y, left = +x), metres, T-pose (qpos0)",
             "subject": subject,
             "skin": {"vertices": _r(sk["V"][low], 4), "faces": Flow.tolist(),
                      "note": "SOMA-X low LOD (lod_mid_to_low / triangles_low); its hands are coarse: see hand_skin"},
             "hand_skin": {s: {"vertices": _r(v, 5), "faces": f.tolist()} for s, (v, f) in hand_skins.items()},
             "capsule_colliders": _geom_json(mc, dc, human),
             "hull_colliders_v2": _geom_json(mh, dh, {mh.body(i).name for i in range(1, mh.nbody)})}
    (out_dir / "geometry_tpose.json").write_text(json.dumps(tpose))
    res["tpose_bytes"] = (out_dir / "geometry_tpose.json").stat().st_size
    # seated (drink_water's initial pose, world frame), capsules
    rest_pos = {mc.body(i).name: dc.xpos[i].copy() for i in range(mc.nbody)}
    seated = {}
    for col in ("capsule", "hull"):
        sc = build_scene(load_task("drink_water"), overrides={"scene": {"objects": []}, "body": {"colliders": col},
                                                              "subject": subject})
        m = sc.model
        d = mujoco.MjData(m)
        d.qpos[:] = sc.pose_qpos
        mujoco.mj_kinematics(m, d)
        names = {m.body(i).name for i in range(m.nbody)}
        seated[col] = (m, d, sc, {n for n in names if n in human or n.startswith(("Left", "Right"))})
    m, d, sc, hb = seated["capsule"]
    V = _skin_lbs(sk, topo, m, d, rest_pos)
    hand_skins = {s: _hand_skin(m, d, G, s) for s in ("Right", "Left")}
    mh2, dh2, sch, hbh = seated["hull"]
    seat = {"frame": "drink_water world frame (z up, origin on the floor under the table's near edge, the subject "
                     "faces +y), metres; the initial seated pose (hoigenbench.sim.poses seated_hands_under_table) "
                     "solved for each collider set",
            "subject": subject,
            "skin": {"vertices": _r(V[low], 4), "faces": Flow.tolist(),
                     "note": "linear blend skinning of the T-pose skin to the capsule body's seated link poses (no "
                             "pose correctives)"},
            "hand_skin": {s: {"vertices": _r(v, 5), "faces": f.tolist()} for s, (v, f) in hand_skins.items()},
            "capsule_colliders": _geom_json(m, d, {n for n in hb if n in human}),
            "hull_colliders_v2": _geom_json(mh2, dh2, {n for n in hbh if n in human}),
            "pose": {"capsule": {k: sc.pose_info[k] for k in ("hip_flexion_deg", "pelvis_tilt_deg", "root_pos")},
                     "hull": {k: sch.pose_info[k] for k in ("hip_flexion_deg", "pelvis_tilt_deg", "root_pos")}},
            "furniture": sc.constants.get("chair"), "table": sc.constants.get("table")}
    (out_dir / "geometry_seated.json").write_text(json.dumps(seat, default=float))
    res["seated_bytes"] = (out_dir / "geometry_seated.json").stat().st_size
    res["seated_excludes"] = {"capsule": sc.pose_info["excludes"], "hull": sch.pose_info["excludes"]}
    return res


# ---- renders ----------------------------------------------------------------------------------------------------------
def render(subject: dict, out_dir: Path) -> list[str]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image
    from hoigenbench.sim import colliders as C
    sk = C.skin(subject)
    topo = C.topology(C.topology_name(subject))
    low = topo["lod_mid_to_low"]
    files = []
    for col in ("hull", "capsule"):
        m0, d0, b = C.tpose_model(subject, col, pads=True)
        skin_v = " ".join(f"{x:.5f}" for x in sk["V"][low].ravel())
        skin_f = " ".join(map(str, topo["faces_low"].ravel()))
        xml = (f'<mujoco><compiler angle="radian" autolimits="true"/><size memory="64M"/>'
               f'<visual><global offwidth="1600" offheight="1600"/><quality shadowsize="0"/>'
               f'<headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55"/></visual>'
               f'<default>{b.default_xml}</default>'
               f'<asset>{b.assets_xml}<mesh name="skinvis" vertex="{skin_v}" face="{skin_f}"/></asset>'
               f'<worldbody><light pos="0 -2 3" dir="0 0.6 -1" diffuse="0.8 0.8 0.8"/>'
               f'<light pos="1 2 2" dir="-0.3 -0.6 -1" diffuse="0.4 0.4 0.4"/>{b.body_xml}'
               f'<geom name="skinvis" type="mesh" mesh="skinvis" contype="0" conaffinity="0" group="3" '
               f'rgba="0.95 0.85 0.75 0.3"/></worldbody>'
               f'<tendon>{b.tendon_xml}</tendon><equality>{b.equality_xml}</equality></mujoco>')
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        for g in range(m.ngeom):
            if m.geom_contype[g] or m.geom_conaffinity[g]:
                t = m.geom_type[g]
                pad = "_pad" in m.body(m.geom_bodyid[g]).name
                m.geom_rgba[g] = ((0.95, 0.75, 0.2, 1.0) if pad else (0.25, 0.5, 0.85, 0.85)
                                  if t == mujoco.mjtGeom.mjGEOM_CAPSULE else (0.85, 0.45, 0.25, 0.85)
                                  if t == mujoco.mjtGeom.mjGEOM_MESH else (0.3, 0.75, 0.4, 0.85))
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1
        for name, size, look, dist, az, el in (
                ("body", 1200, sk["origin"]["Spine2"] + [0, 0, -0.05], 2.4, 90, -5),
                ("hand", 1000, d.xpos[m.body("RightHand").id] + [-0.085, -0.01, 0.0], 0.26, 120, 55)):
            r = mujoco.Renderer(m, size, size)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = look
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            r.update_scene(d, cam, opt)
            img = r.render()
            f = out_dir / f"render_{name}_{col}.png"
            Image.fromarray(img).save(f)
            files.append(f.name)
            r.close()
    return files


def region_rows(M: dict) -> dict:
    """{row: within fraction} of one subject's capsule metrics: T-pose regions (own link's colliders), arms-down
    trunk / arm / head, seated (70 deg) pelvis / thighs, and the area-free 'all colliders' T-pose share."""
    k = M["capsule"]
    out = {f"{r} (T-pose)": k["regions"][r]["link_union"]["within"] for r in k["regions"]}
    for r, v in (k.get("armsdown", {}).get("pooled") or {}).items():
        out[f"{r} (arms down)"] = v["within"]
    s70 = (k.get("seated") or {}).get("70") or {}
    for r in ("pelvis", "thighs"):
        if r in s70:
            out[f"{r} (seated 70 deg)"] = s70[r]["within"]
    for r, v in (k.get("contact") or {}).items():           # the skin that touches things (colliders.contact_surfaces)
        out[f"{r} (contact)"] = v["within"]
    return out


def fit_summary(before: dict, after: dict) -> dict:
    """Per subject and row: within fraction before / after (e.g. FIT_VERSION 3 -> 4)."""
    res = {"before_fit_version": before.get("fit_version", "3 (pre-2026-11-13)"),
           "after_fit_version": after.get("fit_version"), "subjects": {}}
    for sid, M in after["subjects"].items():
        b = before["subjects"].get(sid)
        ra, rb = region_rows(M), (region_rows(b) if b else {})
        res["subjects"][sid] = [{"row": r, "before": rb.get(r), "after": v} for r, v in ra.items()]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=list(SUBJECTS))
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--only", choices=("metrics", "geometry", "render", "all"), default="all")
    ap.add_argument("--out", default=str(OUT), help="output folder (default results/body_v3/w2)")
    ap.add_argument("--before", default=None, help="a previous metrics.json (e.g. FIT_VERSION 3's): adds a fit_summary "
                                                    "block with per-region before / after tables for every subject")
    ap.add_argument("--pieces", choices=("capsule", "ellipsoid", "hull"), default=None,
                    help="trunk pieces of trunk-piece subjects (colliders.TRUNK_PIECES; default: the module's)")
    a = ap.parse_args(argv)
    if a.pieces is not None:
        from hoigenbench.sim import colliders as C
        C.TRUNK_PIECES = None if a.pieces == "capsule" else a.pieces
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    c000 = _subj(a.subjects[0])
    out = {}
    if a.only in ("metrics", "all"):
        jobs = [(s, c) for s in a.subjects for c in ("hull", "capsule")]
        if a.processes > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(a.processes) as pool:
                res = pool.map(metrics_job, jobs)
        else:
            res = [metrics_job(j) for j in jobs]
        per = {}
        for sid, col, M in res:
            per.setdefault(sid, {})[col] = M
        overl = {c: rest_overlaps(c000, c) for c in ("hull", "capsule")}
        start = {c: seated_start_overlaps(c, c000) for c in ("hull", "capsule")}
        from hoigenbench.sim import colliders as C
        sizes = {p.name: p.stat().st_size for p in sorted(C.SKIN_DIR.glob("*")) if p.is_file()}
        out = {"targets": {"within_mm": {"body": 3.0, "hand": 1.5}, "fraction": 0.95,
                           "poke_out_mm": {"body": 3.0, "hand": 1.5}},
               "notes": ["link_union: skin vertex -> its own link's colliders; all_colliders: -> any collider of the "
                         "body (hand: of that hand). Positive = skin outside the colliders (gap).",
                         "poke_out: collider surface samples (3 mm body, 1 mm hand) -> signed distance outside the "
                         "skin (SOMA-X skin without the eye / mouth bags; the hand's rig skin closed at the wrist).",
                         "Body skin ownership: SOMA-X's dominant joint, except a thigh's gluteal skin (above "
                         "body.xml's seated thigh hull, behind the hips), which belongs to the pelvis.",
                         "Pelvis and thighs are fitted to the seated skin (hulls: body.xml's; capsules: 70 and 80 "
                         "deg of hip flexion): their T-pose rows compare with the standing skin, the 'seated' block "
                         "with the seated skin.",
                         "Hand colliders measured without pads (unrecessed); with pads the colliders under each pad "
                         "keep the stop + 0.5 mm cavity by design.",
                         "Trunk (Spine1, Spine2, Chest), neck, clavicle and upper-arm capsules are fitted to the "
                         "arms-down skin (drink_water's seated arms, SOMA-X correctives on): their T-pose rows compare "
                         "with the T-pose skin, the 'armsdown' block with the arms-down skin."],
               "subjects": per, "rest_overlaps_c000": overl, "seated_start_arm_overlaps_c000": start,
               "vendored_skin_bytes": sizes, "fit_version": C.FIT_VERSION, "trunk_pieces": C.TRUNK_PIECES,
               "contact_surfaces": "colliders.contact_surfaces: front chest (arms down), back, forearm undersides, "
                                   "thigh tops / undersides and buttocks (seated 70 deg), palm and finger pads (palmar "
                                   "rig skin); within +-3 mm (hand +-1.5 mm) of the own link's colliders"}
        if a.before:
            out["fit_summary"] = fit_summary(json.loads(Path(a.before).read_text()), out)
        (out_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
        print("metrics ->", out_dir / "metrics.json")
    if a.only in ("geometry", "all"):
        g = geometry(c000, out_dir)
        print("geometry ->", g)
        if out:
            out["geometry"] = g
            (out_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    if a.only in ("render", "all") and not a.no_render:
        print("renders ->", render(c000, out_dir))


if __name__ == "__main__":
    main()
