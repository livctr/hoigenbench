"""Build the hoigenbench results site: one page that replays each reference solution in 3D next to its rubric.

    python tools/build_bench_site.py [--runs ../hoigenbench-hf/runs] [--out results/bench_site] [--fps 15]
                                     [--max-frames 2400] [--tasks scrape_scraps,hang_coat] [--jobs 6]
    cd results/bench_site && python3 -m http.server 8000      # then open http://localhost:8000

Inputs (read only): tasks/catalog.yaml (ids, titles, levels), tasks/adl_triage.csv (ADL category per ADL id),
tasks/<id>/text.md (the task text), and per task the run directory <runs>/<id>/ with log.npz + log_meta.json (--runs:
the runs/ folder of the hoigenbench Hugging Face dataset, by default ../hoigenbench-hf/runs next to this repo). The runs
carry no scene.xml (it embeds meshes derived from SMPL-X): the scene is rebuilt from the task with
hoigenbench.sim.scene.build_scene, the same XML the run's Env compiled (its scene.xml = this XML + a header comment + the
settled keyframe, neither of which the site reads). A task with no run shows its starting scene only (Env.reset). The
rubric is re-evaluated on each log with the current rubric (hoigenbench.rubric.engine.evaluate_run, write=False), so
the page shows the score the benchmark gives today.

Output: index.html (hoigenbench/viz/bench/index.html), data/index.json (every catalog scenario, topic tree, overall
numbers) and per replayed task data/tasks/<id>.json (meta, geoms, rubric, text) + data/tasks/<id>.frames.txt (gzip +
base64 of little-endian int16 blocks: body poses T x B x 7 (xyz in 0.2 mm, quaternion w x y z x 32767), cloth / cable
vertices T x nv x 3 and particles T x N x 3 (0.2 mm)).

Replay: when <runs>/<id>/replay_full.npz holds a tools/record_replay.py recording of the run (one pose per body of the
task's scene, and the logged links' poses within 0.1 mm of the log's at every recorded frame), every body pose and flex
vertex comes from that recording. Otherwise (reconstruction, no re-simulation): every
sampled frame sets the logged human joints, the root and the free
objects into qpos, plus each extra/<name>_q channel whose name matches one joint, runs mj_kinematics, then re-anchors
every body on its nearest logged ancestor (human link or object pose from the log). A moving body whose pose depends on
a joint the log does not carry is hidden (reported per task as "hidden_bodies").

Licence: the subject is SMPL-X (no redistribution of the model or meshes derived from it). Human geoms are exported as
primitives only (hoigenbench.viz.replay.redact_human_meshes: trunk hull pieces become display ellipsoids, any other
human mesh is dropped); the build fails if any human mesh payload is left (check_site).

The output folder is static and uses relative URLs only, so it can be served from any sub-path.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PAGE = ROOT / "hoigenbench" / "viz" / "bench" / "index.html"
POS_SCALE = 2e-4                       # m per int16 unit (+-6.55 m)
Q_SCALE = 32767.0

# ADL categories (tasks/adl_triage.csv) grouped into a few overarching topics for the navigation.
TOPICS = [
    ("Kitchen and meals", ["Food Preparation", "Meal Setup & Cleanup", "Eating & Drinking", "Groceries & Storage"]),
    ("Housekeeping", ["Cleaning", "Tidying & Organizing", "Laundry", "Home Maintenance", "Plant Care", "Pet Care"]),
    ("Personal care", ["Hygiene & Grooming", "Bathing", "Toileting", "Dressing", "Medication & Health",
                       "Sleep & Rest"]),
    ("Getting around and safety", ["Mobility & Transfers", "Leaving the Home", "Safety & Security"]),
    ("Work, leisure and others", ["Communication & Technology", "Finances & Paperwork", "Work & Study",
                                  "Leisure & Hobbies", "Caring for Others"]),
]
OTHER_TOPIC, OTHER_CAT = "Other", "Not from the ADL list"
LEVEL_NAMES = {"L3": "Solved and verified", "L1": "Feasible, not solved", "L0": "Authored, physics pending",
               None: "Idea only"}
RUNS = ROOT.parent / "hoigenbench-hf" / "runs"         # default --runs: the Hugging Face dataset's runs/ folder


# ----------------------------------------------------------------------------------------------------- catalog
def load_catalog() -> list[dict]:
    import yaml
    cat = yaml.safe_load((ROOT / "tasks/catalog.yaml").read_text())["scenarios"]
    tri = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/adl_triage.csv"))}
    topic_of = {c: t for t, cs in TOPICS for c in cs}
    out = []
    for s in cat:
        adl = s.get("adl")
        catg = tri[adl]["category"] if adl in tri else OTHER_CAT
        out.append({"id": s["id"], "title": s.get("title", s["id"]), "adl": adl, "category": catg,
                    "topic": topic_of.get(catg, OTHER_TOPIC), "level": s.get("level"), "status": s.get("status"),
                    "adl_task": tri[adl]["task"] if adl in tri else None})
    return out


def find_run(runs: Path, task: str) -> Path | None:
    """The task's run directory <runs>/<task>/ (log.npz + log_meta.json), else None."""
    c = runs / task
    return c if all((c / f).exists() for f in ("log.npz", "log_meta.json")) else None


def task_model(task: str):
    """The task's compiled scene, as the run's Env built it: hoigenbench.sim.scene.build_scene(task).xml (the run's
    scene.xml is this XML plus a header comment and the settled keyframe; the site reads neither)."""
    import mujoco
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    return mujoco.MjModel.from_xml_string(build_scene(load_task(task)).xml)


# ----------------------------------------------------------------------------------------------------- replay
def _quat_conj(q):
    return q * np.array([1, -1, -1, -1.0])


def _quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat_rot(q, v):
    qv = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], -1)
    return _quat_mul(_quat_mul(q, qv), _quat_conj(q))[..., 1:]


def full_recording(run: Path, M, z, meta: dict):
    """<run>/replay_full.npz (tools/record_replay.py) if it is a recording of this run, else None: one pose per body
    of the task's model, and at every recorded frame each logged link's position within 0.1 mm of the log's."""
    p = run / "replay_full.npz"
    if not p.exists():
        return None
    full = np.load(p)
    if full["xpos"].shape[1] != M.nbody:
        return None
    t_log = np.asarray(z["t"], float)
    fidx = np.minimum(np.searchsorted(t_log, np.asarray(full["t"], float) - 1e-6), len(t_log) - 1)
    ids = [M.body(n).id for n in meta["link_names"]]
    if np.abs(full["xpos"][:, ids] - np.asarray(z["link_pos"])[fidx]).max(initial=0) > 1e-4:
        return None
    return full


def facing_of(quat_wxyz) -> list[float]:
    """The subject's horizontal facing: the pelvis's local -y axis (SMPL-X rig) in the world, unit length."""
    f = _quat_rot(np.asarray(quat_wxyz, float), np.array([0.0, -1.0, 0.0]))
    f[2] = 0.0
    n = np.linalg.norm(f)
    return [round(float(x), 4) for x in (f / n if n > 1e-6 else np.array([0.0, 1.0, 0.0]))]


def export_task(task: str, run: Path, fps: float, max_frames: int, max_particles: int) -> tuple[dict, bytes, dict]:
    import mujoco
    from hoigenbench.viz.replay import _GeomTable, particle_bodies_of, redact_human_meshes, restricted_subject

    z = np.load(run / "log.npz", allow_pickle=True)
    meta = json.loads((run / "log_meta.json").read_text())
    M = task_model(task)
    D = mujoco.MjData(M)
    bname = lambda b: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{b}"
    jname = lambda j: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or f"joint{j}"
    hips = M.body("Hips").id
    human = np.zeros(M.nbody, bool)
    for b in range(M.nbody):
        c = b
        while c > 0 and c != hips:
            c = M.body_parentid[c]
        human[b] = c == hips
    pent = meta.get("particle_entity")
    parts = sorted(set(particle_bodies_of(M).tolist()) |
                   ({b for b in range(M.nbody) if re.fullmatch(rf"{re.escape(pent)}_p\d+", bname(b))} if pent else set()))
    parts = np.array(parts, np.int64)

    t_log = np.asarray(z["t"], float)
    T = len(t_log)
    pend = meta.get("policy_end_frame") or T
    dur = float(t_log[-1] - t_log[0])
    full = full_recording(run, M, z, meta)
    if full is not None:
        t_rec = np.asarray(full["t"], float)
        fidx = np.minimum(np.searchsorted(t_log, t_rec - 1e-6), T - 1)
        fps_eff = float(1.0 / np.median(np.diff(t_rec)))
    else:
        full = None
        fps_eff = min(fps, max_frames / max(dur, 1e-6))
        ts = np.arange(0.0, dur + 1e-9, 1.0 / fps_eff) + t_log[0]
        fidx = np.minimum(np.searchsorted(t_log, ts - 1e-9), T - 1)
    Tf = len(fidx)
    t_first = float(t_log[fidx[0]] - t_log[0]) if full is None else float(full["t"][0] - t_log[0])

    # --- qpos writers: human joints, root, free objects, matched extra channels
    covered = set()
    writes = []                                         # (qpos slice start, values (T, k))
    hq = np.asarray(z["qpos"], float)
    for i, n in enumerate(meta["joint_names"]):
        j = M.joint(n).id
        writes.append((M.jnt_qposadr[j], hq[:, i:i + 1]))
        covered.add(j)
    if M.body_jntnum[hips] and M.jnt_type[M.body_jntadr[hips]] == mujoco.mjtJoint.mjJNT_FREE:
        j = M.body_jntadr[hips]
        writes.append((M.jnt_qposadr[j], np.concatenate([z["root_pos"], z["root_quat"]], 1).astype(float)))
        covered.add(j)
    objs = list(meta.get("object_names") or [])
    logged = {}                                         # body id -> (pos (T,3), quat (T,4))
    for i, n in enumerate(meta["link_names"]):
        logged[M.body(n).id] = (np.asarray(z["link_pos"][:, i], float), np.asarray(z["link_quat"][:, i], float))
    for i, n in enumerate(objs):
        try:
            b = M.body(n).id
        except KeyError:
            continue
        p, q = np.asarray(z["obj_pos"][:, i], float), np.asarray(z["obj_quat"][:, i], float)
        logged[b] = (p, q)
        if M.body_jntnum[b] and M.jnt_type[M.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE \
                and M.body_parentid[b] == 0:
            j = M.body_jntadr[b]
            writes.append((M.jnt_qposadr[j], np.concatenate([p, q], 1)))
            covered.add(j)
    names = [jname(j) for j in range(M.njnt)]
    matched_extra, unmatched_extra = [], []
    for k in z.files:
        if not (k.startswith("extra/") and k.endswith("_q")):
            continue
        a = np.asarray(z[k], float)
        if a.ndim != 1 or len(a) != T:
            continue
        base = k[6:-2]
        cand = [j for j, n in enumerate(names) if n == base] or \
               [j for j, n in enumerate(names) if n in (base + "_hinge", base + "_slide", base + "_joint")] or \
               [j for j, n in enumerate(names) if n.startswith(base) and M.jnt_type[j] in (2, 3)] or \
               [j for j, n in enumerate(names) if base in n and M.jnt_type[j] in (2, 3)]
        cand = [j for j in cand if j not in covered]
        if len(cand) == 1:
            writes.append((M.jnt_qposadr[cand[0]], a[:, None]))
            covered.add(cand[0])
            matched_extra.append(f"{k}->{names[cand[0]]}")
        else:
            unmatched_extra.append(k)
    for j in range(M.njnt):                             # the subject's fingertip pads etc.: drawn at rest
        if human[M.jnt_bodyid[j]]:
            covered.add(j)

    # --- which bodies we can place: nearest logged ancestor-or-self, all joints in between covered
    anchor = -np.ones(M.nbody, int)
    reliable = np.zeros(M.nbody, bool)
    for b in range(1, M.nbody):
        c, ok = b, True
        while c > 0 and c not in logged:
            ok &= all(j in covered for j in range(M.body_jntadr[c], M.body_jntadr[c] + M.body_jntnum[c]))
            c = M.body_parentid[c]
        anchor[b] = c if c in logged else -1
        reliable[b] = ok or full is not None

    # --- geom table at the first frame
    D.qpos[:] = M.qpos0
    for adr, v in writes:
        D.qpos[adr:adr + v.shape[1]] = v[fidx[0]]
    mujoco.mj_kinematics(M, D)
    tab = _GeomTable(M, D, human, set(), parts)
    geoms, meshes = tab.geoms, tab.meshes
    restricted = restricted_subject(meta.get("subject"))
    redacted = 0
    if restricted is None or restricted:
        geoms, meshes, redacted = redact_human_meshes(geoms, meshes)
    bodies = tab.bodies
    hidden = [bname(b) for b in bodies if not reliable[b]]
    hide_idx = {i for i, b in enumerate(bodies) if not reliable[b]}
    geoms = [g for g in geoms if g.get("t") != "redacted" and g.get("b", -1) not in hide_idx]
    used = sorted({g["m"] for g in geoms if "m" in g})          # drop meshes only hidden geoms used
    remap = {o: i for i, o in enumerate(used)}
    meshes = [meshes[i] for i in used]
    for g in geoms:
        if "m" in g:
            g["m"] = remap[g["m"]]

    # --- poses per sampled frame
    B = len(bodies)
    P = np.zeros((Tf, B, 7))
    bl = np.array(bodies)
    if full is not None:
        P[:, :, :3] = full["xpos"][:, bl]
        P[:, :, 3:] = full["xquat"][:, bl]
    for fi, f in enumerate(fidx if full is None else []):
        D.qpos[:] = M.qpos0
        for adr, v in writes:
            D.qpos[adr:adr + v.shape[1]] = v[f]
        mujoco.mj_kinematics(M, D)
        xp, xq = D.xpos[bl].copy(), D.xquat[bl].copy()
        anc = anchor[bl]
        for i, (b, a) in enumerate(zip(bodies, anc)):
            if a < 0:
                continue
            lp, lq = logged[a][0][f], logged[a][1][f]
            if a == b:
                xp[i], xq[i] = lp, lq
                continue
            kq = D.xquat[a]
            corr = _quat_mul(lq, _quat_conj(kq))
            xp[i] = _quat_rot(corr, xp[i] - D.xpos[a]) + lp
            xq[i] = _quat_mul(corr, xq[i])
        P[fi, :, :3], P[fi, :, 3:] = xp, xq
    P[..., 3:] /= np.linalg.norm(P[..., 3:], axis=-1, keepdims=True) + 1e-12
    for fi in range(1, Tf):                             # sign-continuous quaternions (the page interpolates)
        flip = (P[fi, :, 3:] * P[fi - 1, :, 3:]).sum(-1) < 0
        P[fi, flip, 3:] *= -1

    blocks, offset, chunks = {}, 0, []

    def add(name, arr_i16):
        nonlocal offset
        blocks[name] = {"offset": offset, "shape": list(arr_i16.shape)}
        offset += arr_i16.size
        chunks.append(arr_i16.astype("<i2").tobytes())

    def qpos16(a):
        return np.clip(np.round(a / POS_SCALE), -32767, 32767).astype(np.int16)

    pose16 = np.concatenate([qpos16(P[..., :3]), np.round(P[..., 3:] * Q_SCALE).astype(np.int16)], -1)
    add("poses", pose16)

    # --- cloth / cable vertices
    flex = []
    fnames = [mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_FLEX, f) or f"flex{f}" for f in range(M.nflex)]

    def flex_entry(fid: int, name: str, nv: int) -> dict:
        """Render topology: cloth = its triangles, a solid (dim 3) = its surface triangles, a cable = its segments."""
        dim = int(M.flex_dim[fid])
        if dim == 3:
            sa, sn = M.flex_shelldataadr[fid], M.flex_shellnum[fid]
            elem, rdim = M.flex_shell[sa:sa + sn * 3], 2
        else:
            ea, en = M.flex_elemdataadr[fid], M.flex_elemnum[fid]
            elem, rdim = M.flex_elem[ea:ea + en * (dim + 1)], dim
        return {"name": name, "nv": int(nv), "block": f"flex_{name}", "dim": rdim, "elem": elem.astype(int).tolist(),
                "c": [round(float(x), 3) for x in M.flex_rgba[fid]]}

    if full is not None:
        fv = np.asarray(full["flexvert"], float)
        for fid in range(M.nflex):
            va, nv = M.flex_vertadr[fid], M.flex_vertnum[fid]
            ent = flex_entry(fid, fnames[fid], nv)
            flex.append(ent)
            add(ent["block"], qpos16(fv[:, va:va + nv]))
    for k in (z.files if full is None else []):
        if not (k.startswith("extra/") and k.endswith("_verts")):
            continue
        a = np.asarray(z[k], float)
        if a.ndim == 2 and a.shape[1] % 3 == 0:
            a = a.reshape(len(a), -1, 3)
        if a.ndim != 3 or len(a) != T:
            continue
        nv = a.shape[1]
        base = k[6:-6]
        fid = next((f for f in range(M.nflex) if M.flex_vertnum[f] == nv and fnames[f] == base), None)
        if fid is None:
            fid = next((f for f in range(M.nflex) if M.flex_vertnum[f] == nv), None)
        if fid is not None:
            ent = flex_entry(fid, base, nv)
        else:
            ent = {"name": base, "nv": nv, "block": f"flex_{base}", "dim": 1,
                   "elem": [x for i in range(nv - 1) for x in (i, i + 1)], "c": [0.92, 0.92, 0.92, 1]}
        flex.append(ent)
        add(ent["block"], qpos16(a[fidx]))

    # --- particles
    part_meta = None
    if "particles" in z.files and len(parts):
        a = np.asarray(z["particles"], float)
        if a.ndim == 3 and len(a) == T:
            step = max(1, int(np.ceil(a.shape[1] / max_particles)))
            a = a[fidx][:, ::step]
            g0 = int(np.where(M.geom_bodyid == parts[0])[0][0])
            part_meta = {"n": int(a.shape[1]), "of": int(len(parts)), "block": "particles",
                         "radius": round(float(M.geom_size[g0][0]), 5),
                         "c": [round(float(x), 3) for x in M.geom_rgba[g0]],
                         "entity": meta.get("particle_entity")}
            add("particles", qpos16(a))

    # --- framing: the subject's pelvis and the props at the first frame; the box everything moves in (1-99 %)
    vis = [i for i in range(B) if i not in hide_idx]
    allp = P[:, vis, :3].reshape(-1, 3)
    lo, hi = np.percentile(allp, 1, axis=0), np.percentile(allp, 99, axis=0)
    hip0 = P[0, bodies.index(hips), :3] if hips in bodies else np.zeros(3)
    props = [P[0, i, :3] for i, b in enumerate(bodies) if not human[b] and i not in hide_idx]
    focus = (0.5 * hip0 + 0.5 * np.mean(props, 0)) if props else hip0
    info = {"full_recording": full is not None, "hidden_bodies": hidden, "extra_joints": matched_extra, "unmatched_extra": unmatched_extra,
            "redacted_human_meshes": redacted}
    out = {
        "fps": round(float(fps_eff), 4), "n_frames": int(Tf), "t0": float(t_log[0]), "t_first": round(t_first, 4),
        "duration_s": round(dur, 3), "full_recording": full is not None, "hidden": hidden,
        "policy_end_s": round(float(t_log[min(pend, T) - 1] - t_log[0]), 3),
        "pos_scale": POS_SCALE, "q_scale": Q_SCALE, "bodies": [bname(b) for b in bodies],
        "body_human": [bool(human[b]) for b in bodies], "geoms": geoms, "meshes": meshes, "flex": flex,
        "particles": part_meta, "blocks": blocks, "focus": [round(float(x), 4) for x in focus],
        "facing": facing_of(P[0, bodies.index(hips), 3:]) if hips in bodies else [0.0, 1.0, 0.0],
        "hips0": [round(float(x), 4) for x in hip0], "bbox": [[round(float(x), 3) for x in lo], [round(float(x), 3) for x in hi]], "subject": meta.get("subject"),
        "primitives_only": bool(restricted is None or restricted),
    }
    return out, b"".join(chunks), info


# ----------------------------------------------------------------------------------------------------- per task
def build_one(entry: dict, out: Path, fps: float, max_frames: int, max_particles: int) -> dict:
    from hoigenbench.rubric.engine import evaluate_run
    t0 = time.time()
    task, run = entry["id"], Path(entry["run"])
    score = evaluate_run(str(run), task, write=False)
    replay, frames, info = export_task(task, run, fps, max_frames, max_particles)
    text_p = ROOT / "tasks" / task / "text.md"
    doc = {
        **{k: entry[k] for k in ("id", "title", "adl", "adl_task", "category", "topic", "level", "status")},
        "run": f"runs/{task}",                          # the run's folder in the Hugging Face dataset
        "score": {"total": round(float(score["total"]), 2), "max": score.get("max", 100),
                  "by_category": score.get("by_category"), "progress": score.get("progress"),
                  "events": [{"id": e["id"], "name": e["name"], "t": e.get("t")} for e in score.get("events", [])],
                  "items": [{k: it.get(k) for k in ("id", "category", "part", "requirement", "pts", "points",
                                                    "score", "multiplier", "gated", "gate", "note")}
                            for it in score.get("items", [])]},
        "text": text_p.read_text() if text_p.exists() else "",
        "replay": {**replay, "file": f"{task}.frames.txt"},
    }
    (out / "data/tasks").mkdir(parents=True, exist_ok=True)
    (out / f"data/tasks/{task}.json").write_text(json.dumps(doc, separators=(",", ":")))
    enc = base64.b64encode(gzip.compress(frames, compresslevel=9, mtime=0))
    (out / f"data/tasks/{task}.frames.txt").write_bytes(enc)
    return {"id": task, "total": doc["score"]["total"], "events": sum(e["t"] is not None for e in doc["score"]["events"]),
            "n_events": len(doc["score"]["events"]), "duration_s": replay["duration_s"],
            "kb": round((len(enc) + (out / f"data/tasks/{task}.json").stat().st_size) / 1024),
            "sec": round(time.time() - t0, 1), **info}


def build_scene_only(entry: dict, out: Path, max_particles: int) -> dict:
    """A task with no run yet: its starting scene (Env.reset, no simulation), one frame, no score."""
    import mujoco
    from hoigenbench.sim.env import Env
    from hoigenbench.tasks import load_task
    from hoigenbench.viz.replay import _GeomTable, particle_bodies_of, redact_human_meshes
    t0 = time.time()
    task = entry["id"]
    with tempfile.TemporaryDirectory() as wd:           # Env writes its scene.xml there; the site reads the model
        env = Env(load_task(task), workdir=wd)
    env.reset()
    M, D = env.model, env.data
    mujoco.mj_kinematics(M, D)
    bname = lambda b: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{b}"
    hips = M.body("Hips").id
    human = np.zeros(M.nbody, bool)
    for b in range(M.nbody):
        c = b
        while c > 0 and c != hips:
            c = M.body_parentid[c]
        human[b] = c == hips
    parts = np.array(sorted(set(particle_bodies_of(M).tolist()) |
                            {b for b in range(M.nbody) if re.fullmatch(r".+_p\d+", bname(b)) and not human[b]
                             and M.body_jntnum[b] and M.jnt_type[M.body_jntadr[b]] == 0
                             and np.sum(M.geom_bodyid == b) == 1 and M.geom_type[np.where(M.geom_bodyid == b)[0][0]] == 2}),
                     np.int64)
    tab = _GeomTable(M, D, human, set(), parts)
    geoms, meshes, redacted = redact_human_meshes(tab.geoms, tab.meshes)
    geoms = [g for g in geoms if g.get("t") != "redacted"]
    bodies = tab.bodies
    blocks, chunks, offset = {}, [], 0

    def add(name, arr):
        nonlocal offset
        a16 = np.asarray(arr).astype("<i2")
        blocks[name] = {"offset": offset, "shape": list(a16.shape)}
        offset += a16.size
        chunks.append(a16.tobytes())

    q16 = lambda a: np.clip(np.round(np.asarray(a) / POS_SCALE), -32767, 32767)
    P = np.concatenate([D.xpos[bodies], D.xquat[bodies]], 1)[None]
    add("poses", np.concatenate([q16(P[..., :3]), np.round(P[..., 3:] * Q_SCALE)], -1))
    flex = []
    for fid in range(M.nflex):
        name = mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_FLEX, fid) or f"flex{fid}"
        dim, va, nv = int(M.flex_dim[fid]), M.flex_vertadr[fid], M.flex_vertnum[fid]
        if dim == 3:
            sa, sn = M.flex_shelldataadr[fid], M.flex_shellnum[fid]
            elem, rdim = M.flex_shell[sa:sa + sn * 3], 2
        else:
            ea, en = M.flex_elemdataadr[fid], M.flex_elemnum[fid]
            elem, rdim = M.flex_elem[ea:ea + en * (dim + 1)], dim
        flex.append({"name": name, "nv": int(nv), "block": f"flex_{name}", "dim": rdim,
                     "elem": elem.astype(int).tolist(), "c": [round(float(x), 3) for x in M.flex_rgba[fid]]})
        add(f"flex_{name}", q16(D.flexvert_xpos[va:va + nv])[None])
    part_meta = None
    if len(parts):
        sel = parts[::max(1, int(np.ceil(len(parts) / max_particles)))]
        g0 = int(np.where(M.geom_bodyid == parts[0])[0][0])
        part_meta = {"n": int(len(sel)), "of": int(len(parts)), "block": "particles", "radius": round(float(M.geom_size[g0][0]), 5),
                     "c": [round(float(x), 3) for x in M.geom_rgba[g0]], "entity": None}
        add("particles", q16(D.xpos[sel])[None])
    hip0 = D.xpos[hips].copy()
    near = [g for g in range(M.ngeom) if M.geom_type[g] != 0 and not human[M.geom_bodyid[g]]   # furniture within 2 m
            and np.linalg.norm(D.geom_xpos[g][:2] - hip0[:2]) < 2.0]
    allp = np.concatenate([D.xpos[bodies], D.geom_xpos[near]], 0) if near else D.xpos[bodies]
    lo, hi = allp.min(0), allp.max(0)
    props = [D.xpos[b] for b in bodies if not human[b]]
    focus = (0.5 * hip0 + 0.5 * np.mean(props, 0)) if props else hip0
    rp = lambda v: [round(float(x), 4) for x in v]
    replay = {"fps": 1.0, "n_frames": 1, "t0": 0.0, "t_first": 0.0, "duration_s": 0.0, "full_recording": False, "hidden": [],
              "scene_only": True, "pos_scale": POS_SCALE, "q_scale": Q_SCALE, "bodies": [bname(b) for b in bodies],
              "body_human": [bool(human[b]) for b in bodies], "geoms": geoms, "meshes": meshes, "flex": flex,
              "particles": part_meta, "blocks": blocks, "focus": rp(focus), "hips0": rp(hip0), "facing": facing_of(D.xquat[hips]),
              "bbox": [rp(lo), rp(hi)], "primitives_only": True, "file": f"{task}.frames.txt"}
    text_p = ROOT / "tasks" / task / "text.md"
    doc = {**{k: entry[k] for k in ("id", "title", "adl", "adl_task", "category", "topic", "level", "status")},
           "run": None, "score": None, "text": text_p.read_text() if text_p.exists() else "", "replay": replay}
    (out / "data/tasks").mkdir(parents=True, exist_ok=True)
    (out / f"data/tasks/{task}.json").write_text(json.dumps(doc, separators=(",", ":")))
    enc = base64.b64encode(gzip.compress(b"".join(chunks), compresslevel=9, mtime=0))
    (out / f"data/tasks/{task}.frames.txt").write_bytes(enc)
    return {"id": task, "scene_only": True, "kb": round((len(enc) + (out / f"data/tasks/{task}.json").stat().st_size) / 1024),
            "sec": round(time.time() - t0, 1), "redacted_human_meshes": redacted, "hidden_bodies": [], "unmatched_extra": []}


# ----------------------------------------------------------------------------------------------------- display body
SOMA_SKIN = ROOT / "hoigenbench/assets/skin"
DISPLAY_SUBJECT = "clinicians_v2_c000"
TRUNK = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2"]


def export_display_body(out: Path, task: str, run: Path) -> dict:
    """A display skin for the page: SOMA-X's mesh (NVIDIA, Apache-2.0) with an Anny identity (NAVER; data CC0),
    retargeted onto the simulated SMPL-X rig's rest pose (T-pose, every link frame aligned with the root), with SOMA's
    own skinning weights merged onto the rig's links. The physics never used this mesh; the page GPU-skins it with each
    run's logged link poses. Limb links: rotate + scale each SOMA segment onto the rig's bone; trunk: one axis-wise fit;
    head: moved onto the rig's head. The rig is `task`'s scene, its posed links those of `run`'s log. Writes
    data/body/display_body.json (+ .bin.txt: gzip + base64 of the arrays)."""
    import mujoco
    topo = np.load(SOMA_SKIN / "soma_topology.npz")
    subj = np.load(SOMA_SKIN / f"{DISPLAY_SUBJECT}.npz")
    jn = [str(x) for x in topo["joint_names"]]
    Js = {n: subj["joints"][i] - subj["joints"][jn.index("Hips")] for i, n in enumerate(jn)}
    V = subj["verts"].astype(float) - subj["joints"][jn.index("Hips")]
    M = task_model(task)
    D = mujoco.MjData(M)
    D.qpos[:] = M.qpos0
    mujoco.mj_kinematics(M, D)
    hip = M.body("Hips").id
    R0 = D.xmat[hip].reshape(3, 3)

    def has(n):
        try:
            M.body(n)
            return True
        except KeyError:
            return False

    logged = set(json.loads((run / "log_meta.json").read_text())["link_names"])   # the 53 posed links
    Jm = {n: R0.T @ (D.xpos[M.body(n).id] - D.xpos[hip]) for n in jn if has(n) and n in logged}

    def link_of(n: str) -> str:
        if n in Jm:
            return n
        if n in ("HeadEnd", "Jaw", "LeftEye", "RightEye"):
            return "Head"
        m = re.fullmatch(r"(Left|Right)Hand(Index|Middle|Ring|Pinky)1", n)
        if m:
            return f"{m.group(1)}Hand"
        if n.endswith("End"):                       # ...ThumbEnd -> Thumb3, IndexEnd -> Index4, ToeEnd -> ToeBase
            base = n[:-3]
            for c in (base + "4", base + "3", base + "Base", base):
                if c in Jm:
                    return c
        raise KeyError(n)

    links = sorted({link_of(n) for n in jn}, key=lambda n: list(Jm).index(n))
    child = {}
    for side in ("Left", "Right"):
        child.update({f"{side}Shoulder": f"{side}Arm", f"{side}Arm": f"{side}ForeArm", f"{side}ForeArm": f"{side}Hand",
                      f"{side}Hand": f"{side}HandMiddle2", f"{side}Leg": f"{side}Shin", f"{side}Shin": f"{side}Foot",
                      f"{side}Foot": f"{side}ToeBase", f"{side}HandThumb1": f"{side}HandThumb2",
                      f"{side}HandThumb2": f"{side}HandThumb3"})
        for f in ("Index", "Middle", "Ring", "Pinky"):
            child.update({f"{side}Hand{f}2": f"{side}Hand{f}3", f"{side}Hand{f}3": f"{side}Hand{f}4"})
    inherit = {}                                    # last segments reuse their parent's rotation and scale
    for side in ("Left", "Right"):
        inherit.update({f"{side}HandThumb3": f"{side}HandThumb2", f"{side}ToeBase": f"{side}Foot"})
        for f in ("Index", "Middle", "Ring", "Pinky"):
            inherit[f"{side}Hand{f}4"] = f"{side}Hand{f}3"

    def swing(a, b):                                # the minimal rotation taking direction a to direction b
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        v, c = np.cross(a, b), float(a @ b)
        if np.linalg.norm(v) < 1e-9:
            return np.eye(3)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + K + K @ K / (1 + c)

    seg = {}
    for L, C in child.items():
        ds, dm = Js[C] - Js[L], Jm[C] - Jm[L]
        seg[L] = (swing(ds, dm), np.linalg.norm(dm) / np.linalg.norm(ds))
    for L, P in inherit.items():
        seg[L] = seg[P]
    tj = TRUNK + ["LeftShoulder", "RightShoulder", "LeftArm", "RightArm", "LeftLeg", "RightLeg"]
    S = np.array([Js[n] for n in tj])
    T = np.array([Jm[n] for n in tj])
    ax = float(np.mean([abs(Jm[n][0] / Js[n][0]) for n in ("LeftArm", "RightArm")]))   # width: shoulder joints only
    # (the rigs place the hip joints differently, which says nothing about body width)
    az, bz = np.polyfit(S[:, 2], T[:, 2], 1)
    by = float(np.mean(T[:, 1] - ax * S[:, 1]))

    def mapped(L, v):                               # v: (N, 3) points -> rig rest pose
        if L in TRUNK:
            return np.stack([ax * v[:, 0], ax * v[:, 1] + by, az * v[:, 2] + bz], 1)
        if L == "Head":
            return v - Js["Head"] + Jm["Head"]
        R, sc = seg[L]
        return (sc * (v - Js[L])) @ R.T + Jm[L]

    widx, wval = topo["w_idx"].astype(int), topo["w_val"].astype(float)
    jl = np.array([links.index(link_of(n)) for n in jn])
    newV = np.zeros_like(V)
    for k in range(widx.shape[1]):
        w = wval[:, k]
        for li in np.unique(jl[widx[:, k]]):
            sel = (jl[widx[:, k]] == li) & (w > 0)
            if sel.any():
                newV[sel] += w[sel, None] * mapped(links[li], V[sel])
    newV /= np.maximum(wval.sum(1, keepdims=True), 1e-9)
    nv = len(V)
    acc = np.zeros((nv, len(links)))
    for k in range(widx.shape[1]):
        np.add.at(acc, (np.arange(nv), jl[widx[:, k]]), wval[:, k])
    top = np.argsort(-acc, 1)[:, :4]
    tw = np.take_along_axis(acc, top, 1)
    tw /= np.maximum(tw.sum(1, keepdims=True), 1e-9)
    inner = topo["inner"].astype(bool)
    faces = topo["faces"].astype(np.int64)
    faces = faces[~inner[faces].any(1)]
    used = np.unique(faces)                          # drop the inner (eye / mouth) vertices
    remap = -np.ones(nv, np.int64)
    remap[used] = np.arange(len(used))
    faces = remap[faces]
    arrays = [("verts", newV[used].astype("<f4")), ("weights", tw[used].astype("<f4")),
              ("faces", faces.astype("<u4")), ("joints", top[used].astype("<u2"))]
    blob, blocks = b"", {}
    for name, a in arrays:
        blocks[name] = {"offset": len(blob), "count": int(a.size), "type": a.dtype.str}
        blob += a.tobytes()
        blob += b"\0" * (-len(blob) % 4)
    meta = {"source": "SOMA-X body mesh (NVIDIA, Apache-2.0) with the Anny identity c000 (NAVER; Apache-2.0 code, "
                      "CC0 data), retargeted to the simulated rig's proportions for display only",
            "subject": DISPLAY_SUBJECT, "links": links, "rest": {n: [round(float(x), 5) for x in Jm[n]] for n in links},
            "n_verts": int(len(used)), "n_faces": int(len(faces)), "blocks": blocks, "file": "display_body.bin.txt",
            "fit": {"ax": round(ax, 4), "az": round(float(az), 4), "bz": round(float(bz), 4), "by": round(by, 4)}}
    (out / "data/body").mkdir(parents=True, exist_ok=True)
    (out / "data/body/display_body.json").write_text(json.dumps(meta, separators=(",", ":")))
    (out / "data/body/display_body.bin.txt").write_bytes(base64.b64encode(gzip.compress(blob, compresslevel=9, mtime=0)))
    return {"n_verts": meta["n_verts"], "n_faces": meta["n_faces"], "fit": meta["fit"],
            "kb": round((out / "data/body/display_body.bin.txt").stat().st_size / 1024)}


def check_site(out: Path) -> list[str]:
    """Problems (empty = clean): a human mesh geom or payload in any task file, or a skin payload anywhere."""
    from hoigenbench.viz.replay import HUMAN_GROUPS, check_no_mesh, restricted_subject
    probs = list(check_no_mesh(out / "data/tasks")) + list(check_no_mesh(out / "data/index.json"))
    # the one mesh the site ships on purpose: the display body, allowed only for a redistributable (SOMA-X) subject
    for f in sorted((out / "data").rglob("*.json")):
        if f.parent.name in ("tasks",) or f.name == "index.json":
            continue
        if f == out / "data/body/display_body.json":
            subj = json.loads(f.read_text()).get("subject", "")
            if restricted_subject({"set": subj.split("_")[0]}) is not False:
                probs.append(f"{f}: display body subject {subj!r} is not a redistributable (SOMA-X) subject")
        else:
            probs += check_no_mesh(f)
    for f in sorted((out / "data/tasks").glob("*.json")):
        js = json.loads(f.read_text())
        rp = js.get("replay", {})
        bad = [g["n"] for g in rp.get("geoms", []) if g.get("g") in HUMAN_GROUPS and (g.get("t") == "mesh" or "m" in g)]
        if bad:
            probs.append(f"{f}: human mesh geoms {bad[:5]}")
        used = {g["m"] for g in rp.get("geoms", []) if "m" in g}
        if len(used) != len(rp.get("meshes", [])):
            probs.append(f"{f}: mesh payloads no geom uses")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS), help="the run directories <runs>/<task>/ (default: %(default)s)")
    ap.add_argument("--out", default="results/bench_site")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-frames", type=int, default=2400)
    ap.add_argument("--max-particles", type=int, default=400)
    ap.add_argument("--tasks", default="", help="comma list (default: every scenario with a run)")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    out = (ROOT / a.out) if not os.path.isabs(a.out) else Path(a.out)
    runs = (ROOT / a.runs) if not os.path.isabs(a.runs) else Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    cat = [e for e in load_catalog() if e["adl"]]       # the 100 ADL scenarios (the 4 early non-ADL stubs stay out)
    for e in cat:
        r = find_run(runs, e["id"]) if e["status"] == "implemented" else None
        e["run"] = str(r) if r else None
    want = set(filter(None, a.tasks.split(",")))
    todo = [e for e in cat if e["run"] and (not want or e["id"] in want)]
    prev = {}
    idx_p = out / "data/index.json"
    if idx_p.exists():
        prev = {s["id"]: s for s in json.loads(idx_p.read_text())["scenarios"] if s.get("replay")}
    results = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(build_one, e, out, a.fps, a.max_frames, a.max_particles): e["id"] for e in todo}
        futs.update({ex.submit(build_scene_only, e, out, a.max_particles): e["id"] for e in cat
                     if not e["run"] and (not want or e["id"] in want)})
        for fu in as_completed(futs):
            tid = futs[fu]
            try:
                r = fu.result()
                results[tid] = r
                print(f"{tid:24s} {('scene' if r.get('scene_only') else format(r['total'], '6.2f')):>6s}  {r['kb']:6d} KB  "
                      f"{r['sec']:5.1f} s  hidden {len(r['hidden_bodies'])}  extra-unmatched {len(r['unmatched_extra'])}", flush=True)
            except Exception as exc:                    # report and keep going
                print(f"{tid:24s} FAILED {exc!r}"[:300], flush=True)
    scen = []
    for e in cat:
        r = results.get(e["id"])
        p = prev.get(e["id"]) if not r else None
        s = {k: e[k] for k in ("id", "title", "adl", "adl_task", "category", "topic", "level", "status")}
        if r and r.get("scene_only"):
            s.update(replay=True, scene_only=True)
        elif r:
            s.update(score=r["total"], events=f"{r['events']}/{r['n_events']}", replay=True, duration_s=r["duration_s"])
        elif p:
            s.update({k: p[k] for k in ("score", "events", "replay", "duration_s", "scene_only") if k in p})
        scen.append(s)
    l3 = [s for s in scen if s["level"] == "L3" and s.get("score") is not None]
    overall = {
        "n_scenarios": len(scen), "n_verified": sum(s["level"] == "L3" for s in scen),
        "n_verified_80": sum(s["score"] >= 80 for s in l3),
        "mean_verified": round(float(np.mean([s["score"] for s in l3])), 2) if l3 else None,
        "mean_all": round(float(sum(s["score"] for s in l3) / len(scen)), 2),
        "built": time.strftime("%Y-%m-%d %H:%M"),
    }
    topics = []
    for tname, cats in TOPICS + [(OTHER_TOPIC, [OTHER_CAT])]:
        cs = [{"name": c, "ids": [s["id"] for s in scen if s["category"] == c]} for c in cats]
        cs = [c for c in cs if c["ids"]]
        if cs:
            topics.append({"name": tname, "categories": cs})
    idx_p.parent.mkdir(parents=True, exist_ok=True)
    idx_p.write_text(json.dumps({"overall": overall, "topics": topics, "levels": {str(k): v for k, v in LEVEL_NAMES.items()},
                                 "scenarios": scen}, indent=1))
    ref = next((e for e in cat if e.get("run")), None)
    if ref is not None:
        print("display body:", json.dumps(export_display_body(out, ref["id"], Path(ref["run"]))))
    shutil.copy(PAGE, out / "index.html")
    (out / "build_report.json").write_text(json.dumps(results, indent=1))
    probs = check_site(out)
    print(json.dumps(overall))
    if probs:
        print("LICENCE CHECK FAILED:\n  " + "\n  ".join(probs[:20]))
        return 2
    print(f"site: {out} ({sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
