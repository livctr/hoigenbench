"""Body-skin contact study (contact v3, phase 2 of the 2026-11-13 contact work: body-skin contact by region).
A 0.2 kg probe dropped from 10 cm on a body region of the seated drink_water body (SMPL-X neutral, preset
v3, no water), or rested on it; the forearm resting on the table; the drink_water settle; cost.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python tools/skin_study.py drops [--out results/body_v3/smplx/skin]
    ... skin_study.py rest settle cost

Probe: a flat-bottomed cylinder (r 34 mm, h 60 mm, 0.2 kg: a cup) or a sphere (r 20 mm), held by a weld while the scene
settles, then placed with its bottom `height` above the region's surface (found by a ray straight down at the region's
point) and released. Recorded: the probe's normal force from human (or table) contacts, its largest penetration depth
(sink), the depth at rest (last 0.3 s), the rebound (the probe's highest rise above its height at first contact, and
the coefficient of restitution |v_out| / v_in at the first separation, 0 if it never separates), and the region's own
displacement (the link pushed down by the impact).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from hoigenbench.sim.objects.base import REGISTRY, ObjectParts, register  # noqa: E402

OUT = ROOT / "results" / "body_v3" / "smplx" / "skin"
PROBES = {"cup": dict(type="cylinder", size=(0.034, 0.03), mass=0.2), "ball": dict(type="sphere", size=(0.02,), mass=0.2),
          "cup35": dict(type="cylinder", size=(0.0175, 0.045), mass=0.2)}   # the functional suite's cup: 35 mm base
# region -> (link that must be hit, point: (link a, link b, t) = a + t (b - a) in the settled pose, lateral offset m)
# the props' (cup, bottle) own contact parameters: skin contacts take the skin's (priority 1), the table the mix
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
BASE = (3.0, 3.0, 1.0)            # the probe body's frame (its slides move it from here)
REGIONS = {
    "back_of_hand": ("RightHand", ("RightHand", "RightHandMiddle2", 0.5), (0.0, 0.0)),
    "forearm": ("RightForeArm", ("RightForeArm", "RightHand", 0.55), (0.0, 0.0)),
    "thigh": ("LeftLeg", ("LeftLeg", "LeftShin", 0.78), (0.0, 0.0)),
    "table": ("table", None, None),
}


def _probe_xml(name: str, kind: str) -> str:
    p = PROBES[kind]
    size = " ".join(f"{v:.6g}" for v in p["size"])
    # an indenter: x / y held by stiff springs (their rest positions set at run time), free along z, no rotation, so the
    # probe neither slides off a sloped limb nor tips (a drop test, not a fall)
    sl = 'type="slide" stiffness="2e4" damping="200" armature="0.01"'
    return (f'<body name="{name}" pos="{BASE[0]} {BASE[1]} {BASE[2]}"><joint name="{name}_x" axis="1 0 0" {sl}/>'
            f'<joint name="{name}_y" axis="0 1 0" {sl}/><joint name="{name}_z" type="slide" axis="0 0 1"/>'
            f'<geom name="{name}_g" type="{p["type"]}" size="{size}" mass="{p["mass"]}" {PROP} '
            f'rgba="0.9 0.5 0.2 1"/></body>')


def _free_probe_xml(name: str, kind: str) -> str:
    p = PROBES[kind]
    size = " ".join(f"{v:.6g}" for v in p["size"])
    return (f'<body name="{name}" pos="{BASE[0]} {BASE[1]} {BASE[2]}"><freejoint name="{name}_free"/>'
            f'<geom name="{name}_g" type="{p["type"]}" size="{size}" mass="{p["mass"]}" {PROP} '
            f'rgba="0.9 0.5 0.2 1"/></body>')


def _register_free(kind: str):
    tname = f"_skin_free_{kind}"
    if tname not in REGISTRY:
        @register(tname)
        def _probe(name, params, ctx):
            eq = f'<weld name="{name}_hold" body1="{name}" active="true"/>'
            return ObjectParts(name=name, worldbody=_free_probe_xml(name, kind), equality=eq, entities={name: [name]},
                               object_frames={name: name})
    return tname


def drop_free(region: str, kind: str = "cup35", height: float = 0.10, T: float = 1.5, tilt_deg: float = 0.0,
              scene=None) -> dict:
    """As drop() but the probe free (6 dof, as an object really falls): it may land on its rim, tip, slide off or
    bounce. tilt_deg: initial tilt about x. Records the probe's rebound (rise of its centre above its height at first
    contact), e (vertical speed out / in at the first separation), its rotation, the contacts' count."""
    from hoigenbench.sim.env import physics_step
    if scene is None:
        from hoigenbench.sim.env import initial_state, no_water_overrides
        from hoigenbench.sim.scene import build_scene
        from hoigenbench.tasks import load_task
        task = load_task("drink_water")
        ov = no_water_overrides(task)
        ov["scene"]["objects"] = list(ov["scene"]["objects"]) + [{"name": "probe", "type": _register_free(kind),
                                                                   "pos": list(BASE)}]
        sc = build_scene(task, overrides=ov)
        scene = (sc, sc.model, mujoco.MjData(sc.model), initial_state(sc))
    sc, m, d, (q0, v0, c0) = scene
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    mujoco.mj_forward(m, d)
    pb = m.body("probe").id
    x = _point(m, d, region)
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x[0], x[1], x[2] + 0.5]), np.array([0, 0, -1.0]), None, 1, pb, gid)
    hit_body = m.body(m.geom_bodyid[gid[0]]).name
    z_surf = x[2] + 0.5 - dist
    p = PROBES[kind]
    half = p["size"][1] if p["type"] == "cylinder" else p["size"][0]
    a = m.jnt_qposadr[m.joint("probe_free").id]
    va = m.jnt_dofadr[m.joint("probe_free").id]
    th = math.radians(tilt_deg)
    d.qpos[a:a + 7] = [x[0], x[1], z_surf + height + half, math.cos(th / 2), math.sin(th / 2), 0, 0]
    d.qvel[va:va + 6] = 0
    d.eq_active[m.equality("probe_hold").id] = 0
    mujoco.mj_forward(m, d)
    human = np.zeros(m.nbody, bool)
    hips = m.body("Hips").id
    for bb in range(1, m.nbody):
        p_ = bb
        while p_ not in (0, hips):
            p_ = m.body_parentid[p_]
        human[bb] = p_ == hips
    f6 = np.zeros(6)
    rows = []
    for i in range(int(T / m.opt.timestep)):
        physics_step(m, d, sc.root_dof, (), 1)
        fz, pen, n = 0.0, 0.0, 0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if pb not in (b1, b2) or not human[b2 if b1 == pb else b1]:
                continue
            mujoco.mj_contactForce(m, d, k, f6)
            fz += f6[0]
            pen = max(pen, -c.dist)
            n += 1
        R = d.xmat[pb].reshape(3, 3)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        rows.append((d.time, float(d.xpos[pb][2]), float(d.qvel[va + 2]), fz, pen, n, tilt))
    out = _metrics([r[:5] for r in rows], m.opt.timestep, {"region": region, "probe": kind + "_free", "hit": hit_body,
                                                           "tilt0_deg": tilt_deg})
    Rr = np.array(rows)
    i0 = int(np.nonzero(Rr[:, 3] > 0)[0][0]) if (Rr[:, 3] > 0).any() else 0
    out.update({"contacts_at_first_touch": int(Rr[i0, 5]), "contacts_max": int(Rr[:, 5].max()),
                "tilt_max_deg": float(Rr[:, 6].max()), "tilt_end_deg": float(Rr[-1, 6]),
                "end_z_rel_mm": float((Rr[-1, 1] - Rr[i0, 1]) * 1e3)})
    return out


def study_free(tag=""):
    res = []
    for kind in ("cup35", "ball"):
        for tilt in ((0.0, 3.0) if kind == "cup35" else (0.0,)):
            r = drop_free("thigh", kind, tilt_deg=tilt)
            res.append(r)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"free_drops{tag}.json").write_text(json.dumps({"rows": res}, indent=1))
    return res


def _register(kind: str):
    tname = f"_skin_probe_{kind}"
    if tname in REGISTRY:
        return tname

    @register(tname)
    def _probe(name, params, ctx):
        eq = f'<weld name="{name}_hold" body1="{name}" active="true"/>'
        return ObjectParts(name=name, worldbody=_probe_xml(name, kind), equality=eq, entities={name: [name]},
                           object_frames={name: name})
    return tname


def build(kind: str = "cup", body: dict | None = None, extra_furniture: list | None = None):
    """The drink_water scene without water, plus the probe (welded far away); (scene, model, data, init state)."""
    from hoigenbench.sim.env import initial_state, no_water_overrides
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = no_water_overrides(task)
    objs = list(ov["scene"]["objects"]) + [{"name": "probe", "type": _register(kind), "pos": [3, 3, 1]}]
    ov["scene"]["objects"] = objs
    if extra_furniture:
        ov["scene"]["furniture"] = list(task.spec["scene"].get("furniture") or []) + extra_furniture
    if body:
        ov["body"] = {**(ov.get("body") or {}), **body}
    sc = build_scene(task, overrides=ov)
    m = sc.model
    d = mujoco.MjData(m)
    q0, v0, c0 = initial_state(sc)
    return sc, m, d, (q0, v0, c0)


def _point(m, d, region: str) -> np.ndarray:
    link, spec, off = REGIONS[region]
    if spec is None:                                    # table: the middle of the table top, 15 cm in from its edge
        g = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("table") and m.geom_type[i] ==
             mujoco.mjtGeom.mjGEOM_BOX]
        g = max(g, key=lambda i: d.geom_xpos[i][2])
        c = d.geom_xpos[g].copy()
        return c + np.array([0.0, 0.0, 0.0])
    a, b, t = spec
    pa, pb = d.xpos[m.body(a).id], d.xpos[m.body(b).id]
    return pa + t * (pb - pa) + np.array([off[0], off[1], 0.0])


def drop(region: str, kind: str = "cup", height: float = 0.10, T: float = 1.5, body: dict | None = None,
         scene=None) -> dict:
    sc, m, d, (q0, v0, c0) = scene or build(kind, body)
    from hoigenbench.sim.env import physics_step
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    mujoco.mj_forward(m, d)
    pb = m.body("probe").id
    pg = m.body_geomadr[pb]
    x = _point(m, d, region)
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x[0], x[1], x[2] + 0.5]), np.array([0, 0, -1.0]), None, 1, pb, gid)
    if dist < 0:
        raise RuntimeError(f"no surface under {region}")
    hit_body = m.body(m.geom_bodyid[gid[0]]).name
    want = REGIONS[region][0]
    if not hit_body.startswith(want):
        raise RuntimeError(f"{region}: the ray hits {hit_body}, not {want}")
    z_surf = x[2] + 0.5 - dist
    half = PROBES[kind]["size"][1] if PROBES[kind]["type"] == "cylinder" else PROBES[kind]["size"][0]
    ja = [m.joint(f"probe_{c}").id for c in "xyz"]
    qa = [m.jnt_qposadr[j] for j in ja]
    da = [m.jnt_dofadr[j] for j in ja]
    for q_, v_, b_ in zip(qa, (x[0], x[1], z_surf + height + half), BASE):
        d.qpos[q_] = v_ - b_
    m.qpos_spring[qa[0]], m.qpos_spring[qa[1]] = x[0] - BASE[0], x[1] - BASE[1]
    d.qvel[da] = 0
    va = da[2] - 2
    d.eq_active[m.equality("probe_hold").id] = 0
    mujoco.mj_forward(m, d)
    link = m.body(want).id if want != "table" else None
    l0 = d.xpos[link].copy() if link is not None else None
    human = np.zeros(m.nbody, bool)
    hips = m.body("Hips").id
    for bb in range(1, m.nbody):
        p_ = bb
        while p_ not in (0, hips):
            p_ = m.body_parentid[p_]
        human[bb] = p_ == hips
    f6 = np.zeros(6)
    rows = []
    n = int(T / m.opt.timestep)
    t0 = time.perf_counter()
    for i in range(n):
        physics_step(m, d, sc.root_dof, (), 1)
        fz, pen = 0.0, 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if pb not in (b1, b2):
                continue
            other = b2 if b1 == pb else b1
            if not (human[other] or (want == "table" and m.body(other).name.startswith("table"))):
                continue
            mujoco.mj_contactForce(m, d, k, f6)
            fz += f6[0]
            pen = max(pen, -c.dist)
        rows.append((d.time, float(d.xpos[pb][2]), float(d.qvel[va + 2]), fz, pen,
                     float(np.linalg.norm(d.xpos[link] - l0)) if link is not None else 0.0))
    wall = (time.perf_counter() - t0) / n
    R = np.array(rows)
    t, z, vz, F, P, L = R.T
    touch = np.nonzero(F > 0)[0]
    out = {"region": region, "probe": kind, "height_m": height, "hit": hit_body, "finite": bool(np.isfinite(R).all()),
           "ms_per_step": wall * 1e3}
    if not len(touch):
        out["error"] = "no contact"
        return out
    i0 = touch[0]
    v_in = float(-vz[max(i0 - 1, 0)])
    sep = np.nonzero(F[i0:] == 0)[0]
    e = 0.0
    if len(sep):
        j = i0 + sep[0]
        e = float(max(vz[j], 0.0) / max(v_in, 1e-9))
    tail = slice(-int(0.3 / m.opt.timestep), None)
    out.update({"v_in_m_s": v_in, "peak_N": float(F.max()), "t_peak_ms": float((t[np.argmax(F)] - t[i0]) * 1e3),
                "sink_max_mm": float(P.max() * 1e3), "sink_rest_mm": float(P[tail].mean() * 1e3),
                "rest_force_N": float(F[tail].mean()), "rebound_mm": float((z[i0:].max() - z[i0]) * 1e3),
                "restitution": e, "separations": int(np.sum(np.diff((F[i0:] > 0).astype(int)) == -1)),
                "link_disp_max_mm": float(L.max() * 1e3), "link_disp_end_mm": float(L[-1] * 1e3),
                "probe_end_z_rel_mm": float((z[-1] - z[i0]) * 1e3)})
    return out


def study_drops(regions=("back_of_hand", "forearm", "thigh", "table"), kinds=("cup", "ball"), body=None, tag=""):
    res = []
    for kind in kinds:
        scene = build(kind, body)
        for rg in regions:
            try:
                r = drop(rg, kind, scene=scene)
            except Exception as ex:
                r = {"region": rg, "probe": kind, "error": repr(ex)}
            res.append(r)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"drops{tag}.json").write_text(json.dumps({"body": body, "rows": res}, indent=1))
    return res


def hand_drop(side_up: str = "palm", kind: str = "cup", height: float = 0.10, T: float = 1.2,
              subject: dict | None = None) -> dict:
    """The subject's right hand (contact v3, capsule colliders, pads; standalone, the wrist welded to a fixed mocap),
    palm up ("palm") or down ("back"); the probe dropped on the palm's / the back's centre."""
    from hoigenbench.sim import hand as H
    subject = subject or {"set": "smplx", "version": "v1_1", "id": "neutral"}
    hp = H.build_hand("Right", pads=True, options={"contact": "v3", "colliders": "capsule"}, subject=subject)
    quat = (0.0, 1.0, 0.0, 0.0) if side_up == "palm" else (1.0, 0.0, 0.0, 0.0)
    sim = H.HandSim([hp], pads=True, wrist_pos={"Right": (0.0, 0.0, 0.3)}, wrist_quat={"Right": quat},
                    extra_worldbody=_probe_xml("probe", kind))
    m, d = sim.model, sim.data
    sim.step(200)
    hb, mb = m.body("RightHand").id, m.body("RightHandMiddle2").id
    x = 0.45 * d.xpos[hb] + 0.55 * d.xpos[mb]
    pb = m.body("probe").id
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x[0], x[1], x[2] + 0.3]), np.array([0, 0, -1.0]), None, 1, pb, gid)
    hit = m.body(m.geom_bodyid[gid[0]]).name
    z_surf = x[2] + 0.3 - dist
    half = PROBES[kind]["size"][1] if PROBES[kind]["type"] == "cylinder" else PROBES[kind]["size"][0]
    qa = [m.jnt_qposadr[m.joint(f"probe_{c}").id] for c in "xyz"]
    dz = m.jnt_dofadr[m.joint("probe_z").id]
    for q_, v_, b_ in zip(qa, (x[0], x[1], z_surf + height + half), BASE):
        d.qpos[q_] = v_ - b_
    m.qpos_spring[qa[0]], m.qpos_spring[qa[1]] = x[0] - BASE[0], x[1] - BASE[1]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    hand = {i for i in range(m.nbody) if m.body(i).name.startswith("Right")}
    f6 = np.zeros(6)
    rows = []
    for i in range(int(T / m.opt.timestep)):
        sim.step()
        fz, pen = 0.0, 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if pb in (b1, b2) and (b1 in hand or b2 in hand):
                mujoco.mj_contactForce(m, d, k, f6)
                fz += f6[0]
                pen = max(pen, -c.dist)
        rows.append((d.time, float(d.xpos[pb][2]), float(d.qvel[dz]), fz, pen))
    return _metrics(rows, m.opt.timestep, {"region": side_up + "_standalone_hand", "probe": kind, "hit": hit})


def _metrics(rows, dt, out):
    R = np.array(rows)
    t, z, vz, F, P = R.T[:5]
    touch = np.nonzero(F > 0)[0]
    if not len(touch):
        return {**out, "error": "no contact"}
    i0 = touch[0]
    v_in = float(-vz[max(i0 - 1, 0)])
    sep = np.nonzero(F[i0:] == 0)[0]
    e = float(max(vz[i0 + sep[0]], 0.0) / max(v_in, 1e-9)) if len(sep) else 0.0
    tail = slice(-int(0.3 / dt), None)
    return {**out, "finite": bool(np.isfinite(R).all()), "v_in_m_s": v_in, "peak_N": float(F.max()),
            "t_peak_ms": float((t[np.argmax(F)] - t[i0]) * 1e3), "sink_max_mm": float(P.max() * 1e3),
            "sink_rest_mm": float(P[tail].mean() * 1e3), "rest_force_N": float(F[tail].mean()),
            "rebound_mm": float((z[i0:].max() - z[i0]) * 1e3), "restitution": e,
            "separations": int(np.sum(np.diff((F[i0:] > 0).astype(int)) == -1))}


def _register_support():
    """A static table-like box (geom <name>_top, MuJoCo's default contact as the table, and a table entry in its
    constants, so that scene.py's table pairs apply to it)."""
    tname = "_skin_support"
    if tname not in REGISTRY:
        @register(tname)
        def _support(name, params, ctx):
            pos = " ".join(f"{v:.6g}" for v in params["pos"])
            size = " ".join(f"{v:.6g}" for v in params["size"])
            wb = (f'<body name="{name}" pos="{pos}"><geom name="{name}_top" type="box" size="{size}" '
                  f'rgba="0.6 0.5 0.4 1"/></body>')
            const = {"entity": name, "z_top": params["pos"][2] + params["size"][2]}
            return ObjectParts(name=name, worldbody=wb, entities={name: [name]}, object_frames={name: name},
                               constants={"_top": {"table": const}})
    return tname


ARM_FWD = {"R_shoulder_flex": math.radians(10), "R_shoulder_abd": math.radians(10), "R_shoulder_rot": 0.0,
           "R_elbow_flex": math.radians(90), "R_forearm_pron": math.radians(80), "R_wrist_flex": 0.0,
           "R_wrist_dev": 0.0}


def _rest_scene(objects: list):
    from hoigenbench.sim.env import initial_state, no_water_overrides
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov = no_water_overrides(task)
    ov["scene"]["objects"] = objects
    ov["scene"]["furniture"] = [f for f in task.spec["scene"]["furniture"] if f["type"] == "chair"]
    sc = build_scene(task, overrides=ov)
    return sc, sc.model, mujoco.MjData(sc.model), initial_state(sc)


def forearm_rest(drop_deg: float = 3.0, stiff: float = 0.3, T: float = 2.0) -> dict:
    """The right forearm resting on a table-like support: the arm held forward with the forearm horizontal and palm
    down (tests/test_sim_grasp.py's pose, pronated 80 deg; the drink_water table removed), a static 10 x 6 cm box under
    the forearm only (the hand overhangs it; a table top, so the forearm-table skin pairs apply), then the shoulder
    target lowered by drop_deg with the R_arm stiffness channel at `stiff` (the arm's actuators are gravity compensated:
    the PD offset is the load). Force, sink, drift, speed."""
    from hoigenbench.sim.body import STIFFNESS_GROUPS
    from hoigenbench.sim.env import physics_step, set_channels

    def pose(sc, m, d, q0, c0, targets):
        ji = {n: sc.joint_qadr[i] for i, n in enumerate(sc.joint_names)}
        ai = {n: i for i, n in enumerate(sc.actuator_names)}
        d.qpos[:] = q0
        for n_, v_ in ARM_FWD.items():
            d.qpos[ji[n_]] = v_
        d.qvel[:] = 0
        d.ctrl[:] = c0
        for n_, v_ in targets.items():
            d.ctrl[ai[n_]] = np.clip(v_, *sc.ctrlrange[ai[n_]])
        mujoco.mj_forward(m, d)
        return ai

    sc, m, d, (q0, v0, c0) = _rest_scene([])
    pose(sc, m, d, q0, c0, ARM_FWD)
    for _ in range(int(0.6 / m.opt.timestep)):
        physics_step(m, d, sc.root_dof, (), 1)
    fa, hd = m.body("RightForeArm").id, m.body("RightHand").id
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == fa and (m.geom_contype[g] or m.geom_conaffinity[g])]
    a, b = d.xpos[fa], d.xpos[hd]
    mid = a + 0.6 * (b - a)
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([mid[0], mid[1], mid[2] - 0.2]), np.array([0, 0, 1.0]), None, 1, -1, gid)
    lo = mid[2] - 0.2 + dist
    sup = {"name": "support", "type": _register_support(),
           "params": {"pos": [float(mid[0]), float(mid[1]), float(lo - 0.0005 - 0.02)], "size": [0.05, 0.03, 0.02]}}
    sc, m, d, (q0, v0, c0) = _rest_scene([sup])
    ai = pose(sc, m, d, q0, c0, ARM_FWD)
    for _ in range(int(0.3 / m.opt.timestep)):
        physics_step(m, d, sc.root_dof, (), 1)
    st = np.ones(len(STIFFNESS_GROUPS))
    st[list(STIFFNESS_GROUPS).index("R_arm")] = stiff
    set_channels(m, st, None)
    d.ctrl[ai["R_shoulder_flex"]] = np.clip(ARM_FWD["R_shoulder_flex"] - math.radians(drop_deg),
                                            *sc.ctrlrange[ai["R_shoulder_flex"]])
    sb = m.body("support").id
    f6 = np.zeros(6)
    rows = []
    t0 = time.perf_counter()
    for i in range(int(T / m.opt.timestep)):
        physics_step(m, d, sc.root_dof, (), 1)
        F, pen, oth = 0.0, 0.0, 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if sb not in (b1, b2):
                continue
            o = b2 if b1 == sb else b1
            mujoco.mj_contactForce(m, d, k, f6)
            if o == fa:
                F += f6[0]
                pen = max(pen, -c.dist)
            else:
                oth += f6[0]
        rows.append((F, oth, pen, float(d.xpos[fa][2]), float(np.linalg.norm(d.cvel[fa][3:]))))
    wall = (time.perf_counter() - t0) / len(rows)
    tail = np.array(rows[-int(0.5 / m.opt.timestep):])
    n_pairs = sum(1 for i in range(m.npair) if "support_top" in (m.geom(m.pair_geom1[i]).name
                                                                  + m.geom(m.pair_geom2[i]).name))
    return {"test": "forearm_rest", "drop_deg": drop_deg, "stiffness": stiff, "support_pairs": n_pairs,
            "forearm_force_N": float(tail[:, 0].mean()), "other_force_N": float(tail[:, 1].mean()),
            "forearm_sink_mm": float(tail[:, 2].mean() * 1e3), "forearm_sink_max_mm": float(max(r[2] for r in rows) * 1e3),
            "forearm_drift_mm_last_0.5s": float((tail[-1, 3] - tail[0, 3]) * 1e3),
            "forearm_speed_rms_last_0.5s": float(np.sqrt((tail[:, 4] ** 2).mean())),
            "finite": bool(np.isfinite(d.qpos).all()), "ms_per_step": wall * 1e3}


def forearm_on_table(drop_deg: float = 4.0, stiff: float = 0.3, T: float = 2.0) -> dict:
    """The right forearm laid on the drink_water table (IK: forearm horizontal along +y, its middle >= 4 cm past the
    table's near edge, palm down, 3 mm above the top), then the shoulder flexion target lowered by drop_deg with the R_arm stiffness
    channel at `stiff`: the arm's weight (and that much PD) rests on the table. Forearm-table force, sink, hand-table
    force, drift and speed in the last 0.5 s."""
    from scipy.optimize import least_squares
    from hoigenbench.sim.body import STIFFNESS_GROUPS
    from hoigenbench.sim.env import physics_step, set_channels
    sc, m, d, (q0, v0, c0) = build("cup")
    ji = {n: sc.joint_qadr[i] for i, n in enumerate(sc.joint_names)}
    ai = {n: i for i, n in enumerate(sc.actuator_names)}
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    tg = m.geom("table_top").id
    top = d.geom_xpos[tg][2] + m.geom_size[tg][2]
    edge = d.geom_xpos[tg][1] - m.geom_size[tg][1]
    fa, hd = m.body("RightForeArm").id, m.body("RightHand").id
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == fa and (m.geom_contype[g] or m.geom_conaffinity[g])]
    rad = max(float(m.geom_size[g][0]) for g in gs)
    sh = d.xpos[m.body("RightArm").id].copy()
    names = ["R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron"]
    want = np.array([sh[0], edge + 0.10, top + rad + 0.003])

    def fk(x):
        for n_, v_ in zip(names, x):
            d.qpos[ji[n_]] = v_
        mujoco.mj_kinematics(m, d)
        a, b = d.xpos[fa], d.xpos[hd]
        ax = (b - a) / np.linalg.norm(b - a)
        palm = d.xmat[hd].reshape(3, 3) @ np.array([0, 0, -1.0])
        return a + 0.75 * (b - a), ax, palm

    def resid(x):           # the forearm's distal part on the top past the edge, sloping down toward the wrist
        mid, ax, palm = fk(x)
        return np.r_[(mid[2] - want[2]) * 10, max(0.0, edge + 0.04 - mid[1]) * 10, (mid[0] - want[0]) * 2,
                     max(0.0, -ax[2] - 0.35) * 2, ax[0] * 0.5, (palm[2] + 1) * 0.2]

    rng = [m.jnt_range[m.joint(n_).id] for n_ in names]
    lo, hi = np.array([r[0] for r in rng]), np.array([r[1] for r in rng])
    x0 = np.clip([math.radians(40), math.radians(10), 0.0, math.radians(90), math.radians(70)], lo + 1e-3, hi - 1e-3)
    sol = least_squares(resid, x0, bounds=(lo, hi))
    mid, ax, palm = fk(sol.x)
    pose = dict(zip(names, sol.x))
    d.qpos[:] = q0
    for n_, v_ in pose.items():
        d.qpos[ji[n_]] = v_
    d.qvel[:] = 0
    d.ctrl[:] = c0
    for n_, v_ in pose.items():
        d.ctrl[ai[n_]] = np.clip(v_, *sc.ctrlrange[ai[n_]])
    mujoco.mj_forward(m, d)
    for _ in range(int(0.3 / m.opt.timestep)):
        physics_step(m, d, sc.root_dof, (), 1)
    st = np.ones(len(STIFFNESS_GROUPS))
    st[list(STIFFNESS_GROUPS).index("R_arm")] = stiff
    set_channels(m, st, None)
    d.ctrl[ai["R_shoulder_flex"]] = np.clip(pose["R_shoulder_flex"] - math.radians(drop_deg),
                                            *sc.ctrlrange[ai["R_shoulder_flex"]])
    tb = m.body("table").id
    f6 = np.zeros(6)
    rows = []
    t0 = time.perf_counter()
    for i in range(int(T / m.opt.timestep)):
        physics_step(m, d, sc.root_dof, (), 1)
        Ff = Fh = pen = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if tb not in (b1, b2):
                continue
            o = b2 if b1 == tb else b1
            mujoco.mj_contactForce(m, d, k, f6)
            if o == fa:
                Ff += f6[0]
                pen = max(pen, -c.dist)
            elif m.body(o).name.startswith("RightHand"):
                Fh += f6[0]
        rows.append((Ff, Fh, pen, float(d.xpos[fa][2]), float(np.linalg.norm(d.cvel[fa][3:]))))
    wall = (time.perf_counter() - t0) / len(rows)
    tail = np.array(rows[-int(0.5 / m.opt.timestep):])
    return {"test": "forearm_on_table", "ik_cost": float(sol.cost), "pose_deg": {k: round(math.degrees(v), 1)
                                                                              for k, v in pose.items()},
            "drop_deg": drop_deg, "stiffness": stiff, "forearm_force_N": float(tail[:, 0].mean()),
            "hand_force_N": float(tail[:, 1].mean()), "forearm_sink_mm": float(tail[:, 2].mean() * 1e3),
            "forearm_sink_max_mm": float(max(r[2] for r in rows) * 1e3),
            "forearm_drift_mm_last_0.5s": float((tail[-1, 3] - tail[0, 3]) * 1e3),
            "forearm_speed_rms_last_0.5s": float(np.sqrt((tail[:, 4] ** 2).mean())),
            "finite": bool(np.isfinite(d.qpos).all()), "ms_per_step": wall * 1e3}


def study_table(tag=""):
    res = [forearm_on_table(dd) for dd in (2.0, 5.0)]
    for r in res:
        print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"forearm_on_table{tag}.json").write_text(json.dumps({"rows": res}, indent=1))
    return res


def settle(body: dict | None = None, T: float = 2.0) -> dict:
    """drink_water (SMPL-X preset v3, water) from its settled initial state, held T s: finite, warnings, root drift,
    peak human joint speed in the second half, penetration human-furniture, and the seated load split (pelvis /
    thighs on the seat pan, feet on the floor, in % of body weight) at the end."""
    from hoigenbench.sim.env import initial_state, physics_step
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    sc = build_scene(task, overrides={"body": body} if body else None)
    m, d = sc.model, mujoco.MjData(sc.model)
    q0, v0, c0 = initial_state(sc)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q0, v0, c0
    mujoco.mj_forward(m, d)
    hips = m.body("Hips").id
    human = np.zeros(m.nbody, bool)
    for b in range(1, m.nbody):
        p_ = b
        while p_ not in (0, hips):
            p_ = m.body_parentid[p_]
        human[b] = p_ == hips
    root = m.jnt_qposadr[m.joint("Hips").id]
    r0 = d.qpos[root:root + 3].copy()
    hd = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if human[m.jnt_bodyid[j]] and m.jnt_type[j] == 3])
    n = int(T / m.opt.timestep)
    vmax, pen = 0.0, 0.0
    t0 = time.perf_counter()
    for i in range(n):
        physics_step(m, d, sc.root_dof, (), 1)
        if i > n // 2:
            vmax = max(vmax, float(np.abs(d.qvel[hd]).max()))
        if i % 10 == 0:
            for k in range(d.ncon):
                c = d.contact[k]
                h1, h2 = human[m.geom_bodyid[c.geom1]], human[m.geom_bodyid[c.geom2]]
                if h1 != h2:
                    pen = max(pen, -c.dist)
    wall = (time.perf_counter() - t0) / n
    W = float(m.body_subtreemass[hips]) * 9.81
    f6 = np.zeros(6)
    load = {"pelvis": 0.0, "thighs": 0.0, "feet": 0.0, "other": 0.0}
    for k in range(d.ncon):
        c = d.contact[k]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if human[b1] == human[b2]:
            continue
        hb = b1 if human[b1] else b2
        ob = m.body(b2 if human[b1] else b1).name
        mujoco.mj_contactForce(m, d, k, f6)
        nm = m.body(hb).name
        if nm == "Hips":
            load["pelvis"] += f6[0]
        elif nm in ("LeftLeg", "RightLeg"):
            load["thighs"] += f6[0]
        elif "Foot" in nm or "Toe" in nm:
            load["feet"] += f6[0]
        else:
            load["other"] += f6[0]
    W_ = {k: round(100 * v / W, 1) for k, v in load.items()}
    return {"test": "settle", "finite": bool(np.isfinite(d.qpos).all()),
            "warnings": {mujoco.mjtWarning(w).name: int(d.warning[w].number) for w in range(len(d.warning))
                         if d.warning[w].number},
            "root_drift_mm": float(np.linalg.norm(d.qpos[root:root + 3] - r0) * 1e3), "max_qvel_2nd_half": vmax,
            "max_pen_human_other_mm": pen * 1e3, "load_pct_body_weight": W_, "ms_per_step": wall * 1e3}


def study_rest(tag=""):
    res = [forearm_rest(dd) for dd in (1.0, 3.0, 6.0)]
    for r in res:
        print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"forearm_rest{tag}.json").write_text(json.dumps({"rows": res}, indent=1))
    return res


def study_settle(body=None, tag=""):
    r = settle(body)
    print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"settle{tag}.json").write_text(json.dumps(r, indent=1))
    return r


# ---- fitting a region's contact impedance to a tissue force-depth law ---------------------------------------------------
def contact_law(r, solref, solimp, A):
    """MuJoCo's static force (N) of a soft contact at depth r (m): K imp(r)^2 r / ((1 - imp(r)) A), K = 1 / (dmax tc dr)^2
    (positive solref) or -solref[0] / dmax^2, A = efc_diagApprox = the two bodies' translational body_invweight0."""
    from hoigenbench.sim.pads import _impedance
    tc, dr = solref
    dmin, dmax, width, mid, power = solimp
    K = 1.0 / (dmax * max(tc, 0.004) * dr) ** 2 if tc > 0 else -tc / dmax ** 2      # mj_makeImpedance
    im = _impedance(np.asarray(r, float) / width, dmin, dmax, mid, power)
    return K * im ** 2 * np.asarray(r, float) / ((1 - im) * A)


def fit_region(target, A: float, h: float, zeta: float = 1.5, r_max: float | None = None, seed: int = 0,
               K_max: float = 1e5) -> dict:
    """Direct solref (-K, -B) and solimp (dmin <= 0.3, dmax, width 1.15 h, mid, power) whose static law at A (the two
    bodies' invweight, e.g. a light object's + the link's) follows target(r) (N, r in m) over 0.08 h .. r_max (default h)
    and rises 3x over 0.15 h beyond it (bone). B = 2 zeta sqrt(K dmax): the reference dynamics overdamped (zeta) at the
    stiff end. K <= K_max keeps sqrt(K dmax) dt <= ~0.6 at 2 ms. A low dmin makes the contact soft at first touch, and
    its damping force (B v scaled by imp / (1 - imp)) grows with depth, as tissue's (Hunt & Crossley 1975)."""
    from scipy.optimize import least_squares
    r_max = r_max or h
    rs = np.linspace(0.08 * h, r_max, 25)
    T = np.array([target(r) for r in rs])
    rb = np.linspace(1.03 * h, 1.15 * h, 5)                 # bone under the tissue
    rs = np.r_[rs, rb]
    T = np.r_[T, target(h) * (1 + 2 * (rb - h) / (0.15 * h))]
    width = 1.15 * h

    def law(x, r):
        lk, dmin, dmax, mid, power = x
        K = 10 ** lk
        return contact_law(r, (-K * dmax ** 2, -1.0), (dmin, dmax, width, mid, power), A)

    def resid(x):
        return np.log(np.maximum(law(x, rs), 1e-6) / T)

    lo = np.array([2.5, 0.01, 0.5, 0.05, 1.0])
    hi = np.array([math.log10(K_max), 0.3, 0.999, 0.95, 6.0])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(40):
        x0 = lo + rng.uniform(0.05, 0.95, 5) * (hi - lo)
        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=hi - lo, max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    lk, dmin, dmax, mid, power = best.x
    K = 10 ** lk
    B = 2 * zeta * math.sqrt(K * dmax)
    # MuJoCo (negative solref): K_ref = -solref[0] / dmax^2, B_ref = -solref[1] / dmax
    return {"solref": [round(-K * dmax ** 2, 3), round(-B * dmax, 4)],
            "solimp": [round(float(dmin), 6), round(float(dmax), 6), round(width, 6), round(float(mid), 6),
                       round(float(power), 6)],
            "K": K, "B": B, "rms_log_err": float(np.sqrt(np.mean(best.fun ** 2))),
            "check": {f"{r * 1e3:.1f}mm": [round(float(t), 3), round(float(law(best.x, r)), 3)]
                      for r, t in zip(rs[::3], T[::3])}}


def study_hand_drops(kinds=("cup", "ball"), tag=""):
    res = [hand_drop(s_, k) for k in kinds for s_ in ("palm", "back")]
    for r in res:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hand_drops{tag}.json").write_text(json.dumps({"rows": res}, indent=1))
    return res


LINK_REGION = {"ForeArm": "forearm", "Arm": "upper_arm", "Leg": "thigh", "Shin": "shin", "Hips": "trunk",
               "Spine1": "trunk", "Spine2": "trunk", "Chest": "trunk"}


def apply_trial(path: str) -> dict:
    """Patch contact_model.body_link_contact in this process with {region: {"solref": [...], "solimp": [...]}} from a
    JSON file (trials before the values go into contact_model)."""
    from hoigenbench.sim import contact_model as cm
    trial = json.loads(Path(path).read_text())
    base_fn = cm.body_link_contact

    def body_link_contact(contact, link, base):
        out = base_fn(contact, link, base)
        stem = link.replace("Left", "").replace("Right", "")
        reg = LINK_REGION.get(stem)
        if (contact or "v2") != "v2" and reg in trial:
            t = trial[reg]
            out = {**out, "solref": " ".join(f"{v:.6g}" for v in t["solref"]),
                   "solimp": " ".join(f"{v:.6g}" for v in t["solimp"])}
        return out
    cm.body_link_contact = body_link_contact
    return trial


def study_fit():
    """Fit contact_model.BODY_SKIN_V3 (light objects, A = 5 + the link's) and SKIN_TABLE_V3 (the table, A = the link's)
    from contact_model.BODY_SKIN_TISSUE; prints the dicts to paste into contact_model.py."""
    from hoigenbench.sim import contact_model as cm
    law = lambda k0, rs: (lambda r: k0 * rs * (math.exp(r * 1e3 / rs) - 1))
    obj, tab = {}, {}
    for reg, (k0, rs, h, al) in cm.BODY_SKIN_TISSUE.items():
        f = fit_region(law(k0, rs), A=5.0 + al, h=h * 1e-3, zeta=1.0)
        obj[reg] = dict(solref=" ".join(f"{v:.6g}" for v in f["solref"]), solimp=" ".join(f"{v:.6g}" for v in f["solimp"]))
        print(reg, "object", obj[reg], "rms log err", round(f["rms_log_err"], 3))
        if reg in cm.SKIN_TABLE_TISSUE:
            c_, ht = cm.SKIN_TABLE_TISSUE[reg]
            g = fit_region(lambda r, c_=c_: c_ * (r * 1e3) ** 1.5, A=al, h=ht * 1e-3, zeta=1.0)
            tab[reg] = dict(solref=" ".join(f"{v:.6g}" for v in g["solref"]),
                            solimp=" ".join(f"{v:.6g}" for v in g["solimp"]))
            print(reg, "table", tab[reg], "rms log err", round(g["rms_log_err"], 3))
    print("BODY_SKIN_V3 =", json.dumps(obj, indent=1))
    print("SKIN_TABLE_V3 =", json.dumps(tab, indent=1))
    return obj, tab


def baseline():
    """Contact v3 with MuJoCo's default body skin (before 2026-11-13 phase 2): no region skin, no table pairs."""
    from hoigenbench.sim import contact_model as cm
    cm.BODY_SKIN_V3 = {}
    cm.SKIN_TABLE_V3 = {}


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--baseline" in args:
        args.remove("--baseline")
        baseline()
    if "--trial" in args:
        i = args.index("--trial")
        apply_trial(args[i + 1])
        del args[i:i + 2]
    if "--out" in args:
        i = args.index("--out")
        OUT = Path(args[i + 1])
        del args[i:i + 2]
    for a in args or ["drops"]:
        globals()[f"study_{a}"]()
