"""Export the compact motion files (motions/<task>.npz + motions/index.json) from the raw reference-run logs.

    python tools/export_motions.py [--runs ../hoigenbench-hf/runs] [--out motions] [--fps 30] [--tasks a,b]
                                   [--jobs 4] [--verts 64] [--check] [--report check.json] [--quant angle=16,...]
                                   [--runs-index ../hoigenbench-hf/index.json]

Input: one run directory per task, <runs>/<task>/ with log.npz, log_meta.json and score.json (the layout of the
Hugging Face dataset's runs/ folder). Task titles, levels and ADL categories come from tasks/catalog.yaml,
tasks/adl_triage.csv and tools/build_bench_site.py (TOPICS).

Per task (format and conventions: docs/MOTIONS.md, loader: hoigenbench.motion_io.load_motion):
  * frames: for every multiple of 1/fps the log frame nearest in time (the logs run at 60 Hz, so 30 fps keeps every
    second frame); `t` keeps the exact simulation times, `src_frame` the log frame index;
  * body: root pose, hinge angles, the world pose of every link; objects: logged frames and articulated joint values
    (extra/<name>_q); grip and stiffness channels; per-pair contact force for pairs with a body link (> 0.5 N at some
    kept frame); small extra/* state channels (<= 16 values per frame); cloth / cable / film vertices reduced to at
    most --verts vertices (farthest-point subset of the first frame), 0 drops them. Particles are not exported.
  * values are float32 rounded to fixed grids (QUANT below; the max rounding error is half a step) so that the files
    deflate well: the whole folder stays under ~80 MB at 30 fps.

--check reloads every written file and compares it with the raw log at the kept frames (max abs errors per field; a
field passes when its error is within half a quantisation step plus float32 rounding). --runs-index FILE also writes
the dataset's index.json (the motion index plus each run directory's file sizes). The output is deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from hoigenbench.motion_io import FIELDS, FORMAT, VERSION, load_motion, save_motion  # noqa: E402

RUNS = ROOT.parent / "hoigenbench-hf" / "runs"
CONTACT_THRESHOLD_N = 0.5          # hoigenbench.log.CONTACT_THRESHOLD_N
MAX_EXTRA_WIDTH = 16               # extra/* channels with more values per frame are dropped (except vertices)
# quantisation steps (powers of two, so the rounded float32 values have short mantissas and deflate well)
QUANT = {"position_m": 2.0 ** -14,  # 61 um grid (<= 31 um error): root, link and object positions
         "quaternion": 2.0 ** -13,  # 1.2e-4 grid: root, link and object quaternion components
         "angle": 2.0 ** -14,       # 6.1e-5 grid: body hinge angles (rad), object joint values (rad or m)
         "vertex_m": 2.0 ** -14,    # 61 um grid: cloth / cable / film vertices
         "force_N": 2.0 ** -6,      # 15.6 mN grid: contact forces
         "channel": 2.0 ** -12,     # grip and stiffness channels (dimensionless)
         "extra_rel": 2.0 ** -16}   # extra/* channels: float32 with the mantissa rounded to 16 bits (relative)
UNITS = {"t": "s", "root_pos": "m", "link_pos": "m", "obj_pos": "m", "verts": "m", "qpos": "rad",
         "obj_joint_q": "rad (hinge) or m (slide)", "contact_force": "N", "quaternions": "w, x, y, z (unit)"}


def grid(x: np.ndarray, step: float) -> np.ndarray:
    """x rounded to multiples of `step`, as float32."""
    return (np.round(np.asarray(x, np.float64) / step) * step).astype(np.float32)


def trim(x: np.ndarray, rel: float) -> np.ndarray:
    """x as float32 with the mantissa rounded to log2(1 / rel) bits (relative error <= rel / 2)."""
    drop = 23 - int(round(-np.log2(rel)))
    u = np.ascontiguousarray(np.asarray(x, np.float64).astype(np.float32)).view(np.uint32)
    half = np.uint32(1 << (drop - 1))
    out = ((u + half) & np.uint32(~((1 << drop) - 1) & 0xFFFFFFFF)).view(np.float32)
    return np.where(np.isfinite(out), out, np.asarray(x, np.float32))


def select_frames(t: np.ndarray, fps: float) -> np.ndarray:
    """Indices of the log frames nearest to t0 + k / fps, k = 0, 1, ... (strictly increasing)."""
    n = int(np.floor((t[-1] - t[0]) * fps + 1e-6)) + 1
    target = t[0] + np.arange(n) / fps
    j = np.clip(np.searchsorted(t, target), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - target) <= np.abs(t[j] - target), j - 1, j)
    return np.unique(j)


def farthest_points(p: np.ndarray, k: int) -> np.ndarray:
    """k indices of a farthest-point subset of the points p (N, 3), starting at point 0, sorted."""
    n = len(p)
    if k >= n:
        return np.arange(n)
    sel = [0]
    d = np.linalg.norm(p - p[0], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(p - p[i], axis=1))
    return np.sort(np.array(sel))


def catalog_info() -> dict[str, dict]:
    """id -> title, adl, adl_task, category, topic, level (tools/build_bench_site.load_catalog)."""
    from build_bench_site import load_catalog
    keys = ("title", "adl", "adl_task", "category", "topic", "level")
    return {e["id"]: {k: e.get(k) for k in keys} for e in load_catalog()}


def _sha1(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------ export
def export_one(run: Path, out: Path, fps: float, info: dict, max_verts: int, check: bool,
               quant: dict | None = None) -> dict:
    Q = {**QUANT, **(quant or {})}
    t0 = time.time()
    task = run.name
    lm = json.loads((run / "log_meta.json").read_text())
    sp = run / "score.json"
    score = json.loads(sp.read_text()) if sp.exists() else {}
    with np.load(run / "log.npz", allow_pickle=False) as z:
        R = {k: z[k] for k in z.files if k != "particles"}
        has_particles = "particles" in z.files
    t_src = np.asarray(R["t"], np.float64)
    Ts = len(t_src)
    keep = select_frames(t_src, fps)
    T = len(keep)
    hz = float(lm["control_hz"])
    if fps > hz + 1e-9:
        raise ValueError(f"{task}: --fps {fps} exceeds the log rate {hz}")
    links, ents = list(lm["link_names"]), list(lm["entity_names"])
    L, E = len(links), len(ents)
    q_pos, q_quat, q_ang = Q["position_m"], Q["quaternion"], Q["angle"]

    A: dict[str, np.ndarray] = {
        "t": t_src[keep], "src_frame": keep.astype(np.int32),
        "root_pos": grid(R["root_pos"][keep], q_pos), "root_quat": grid(R["root_quat"][keep], q_quat),
        "qpos": grid(R["qpos"][keep], q_ang),
        "joint_names": np.array(lm["joint_names"]), "joint_ranges": np.asarray(lm["joint_ranges"], np.float32),
        "link_pos": grid(R["link_pos"][keep], q_pos), "link_quat": grid(R["link_quat"][keep], q_quat),
        "link_names": np.array(links), "link_parents": np.asarray(lm["link_parents"], np.int16),
        "obj_pos": grid(R["obj_pos"][keep], q_pos), "obj_quat": grid(R["obj_quat"][keep], q_quat),
        "object_names": np.array(list(lm["object_names"]), dtype="<U64"),
        "grip": grid(R["grip"][keep], Q["channel"]), "grip_channels": np.array(lm["grip_channels"]),
        "stiffness": grid(R["stiffness"][keep], Q["channel"]),
        "stiffness_groups": np.array(lm["stiffness_groups"]),
        "entity_names": np.array(ents),
    }

    # contact summary: per kept frame, the summed normal force of every entity pair with at least one body link
    human = np.zeros(E, bool)
    human[[ents.index(n) for n in links if n in ents]] = True
    at = np.full(Ts, -1, np.int64)
    at[keep] = np.arange(T)
    cf, ca, cb = (np.asarray(R[k], np.int64) for k in ("contact_frame", "contact_a", "contact_b"))
    k = at[cf]
    m = (k >= 0) & (human[ca] | human[cb])
    code, inv = np.unique(ca[m] * E + cb[m], return_inverse=True)
    F = np.zeros((T, len(code)), np.float64)
    np.add.at(F, (k[m], inv), np.asarray(R["contact_force"], np.float64)[m])
    big = F.max(axis=0, initial=0.0) > CONTACT_THRESHOLD_N
    A["contact_pairs"] = np.stack([code[big] // E, code[big] % E], 1).astype(np.int16).reshape(-1, 2)
    A["contact_force"] = grid(F[:, big], Q["force_N"])

    # extra/*: object joints, vertices, small state channels
    oj_names, oj, verts, kept_extra, dropped = [], [], {}, [], []
    for key in sorted(R):
        if not key.startswith("extra/"):
            continue
        name, a = key[6:], np.asarray(R[key])
        if a.shape[:1] != (Ts,) or not np.issubdtype(a.dtype, np.number):
            dropped.append(name)
        elif name.endswith("_q") and a.ndim == 1:
            oj_names.append(name[:-2])
            oj.append(grid(a[keep], q_ang))
        elif name.endswith("_verts"):
            v = a.reshape(Ts, -1, 3) if a.ndim == 2 else a
            if max_verts > 0:
                idx = farthest_points(np.asarray(v[0], np.float64), max_verts)
                A[f"verts/{name}"] = grid(v[keep][:, idx], Q["vertex_m"])
                A[f"verts_idx/{name}"] = idx.astype(np.int32)
                verts[name] = {"n_vertices": int(v.shape[1]), "kept": int(len(idx))}
            else:
                dropped.append(name)
        elif int(np.prod(a.shape[1:], dtype=np.int64)) <= MAX_EXTRA_WIDTH:
            A[f"extra/{name}"] = trim(a[keep], Q["extra_rel"])
            kept_extra.append(name)
        else:
            dropped.append(name)
    A["obj_joint_q"] = np.stack(oj, 1) if oj else np.zeros((T, 0), np.float32)
    A["obj_joint_names"] = np.array(oj_names, dtype="<U64")

    pe = lm.get("policy_end_frame")
    events = [{"id": e["id"], "name": e["name"], "t": e.get("t")} for e in score.get("events", [])]
    meta = {
        "task": task, **info,
        "score": {"total": score.get("total"), "max": score.get("max", 100), "by_category": score.get("by_category"),
                  "progress": score.get("progress")} if score else None,
        "events": events, "events_reached": [e["id"] for e in events if e["t"] is not None],
        "fps": fps, "n_frames": T, "duration_s": round(float(t_src[keep[-1]] - t_src[keep[0]]), 6),
        "policy_end_t": None if pe is None else float(t_src[min(int(pe), Ts - 1)]),
        "units": UNITS, "quantization": Q,
        "frame_convention": "world z up, subject faces +y, +x = subject's right (docs/CONTRACT.md section 3); link and "
                            "object poses are the kinematics MuJoCo computed at the start of the frame's last physics "
                            "step (one sim_dt before t); root_pos/root_quat/qpos are the state at t",
        "body": {"subject": lm.get("subject"), "options": lm.get("body"),
                 "model_included": False, "note": "SMPL-X v1.1 neutral; build it locally (docs/MOTIONS.md)"},
        "extra_channels": kept_extra, "vertex_sets": verts,
        "not_exported": sorted(dropped) + (["particles"] if has_particles else []),
        "source": {"file": f"runs/{task}/log.npz", "sha1": _sha1(run / "log.npz"), "control_hz": hz,
                   "sim_dt": lm.get("sim_dt"), "n_frames": Ts, "policy_end_frame": pe,
                   "simulator": "MuJoCo 4.0.1"},
        "fields": FIELDS,
    }
    path = out / f"{task}.npz"
    size = save_motion(path, A, meta)
    res = {"task": task, "file": path.name, "bytes": size, "frames": T, "src_frames": Ts,
           "duration_s": meta["duration_s"], "sec": round(time.time() - t0, 1)}
    if check:
        res["check"] = check_one(path, R, keep, fps, Q)
    return res


# ------------------------------------------------------------------------------------------------------- check
def check_one(path: Path, R: dict, keep: np.ndarray, fps: float, Q: dict) -> dict:
    """Max abs error of the written file against the raw log arrays R at the kept frames."""
    m = load_motion(path)
    out = {"t_grid_max_ms": float(np.max(np.abs(m.t - (m.t[0] + np.arange(m.T) / fps))) * 1e3),
           "src_frame_ok": bool(np.array_equal(m.src_frame, keep)),
           "t_exact": bool(np.array_equal(m.t, np.asarray(R["t"], np.float64)[keep]))}
    pairs = [("root_pos", m.root_pos, "position_m"), ("root_quat", m.root_quat, "quaternion"),
             ("qpos", m.qpos, "angle"), ("link_pos", m.link_pos, "position_m"),
             ("link_quat", m.link_quat, "quaternion"), ("obj_pos", m.obj_pos, "position_m"),
             ("obj_quat", m.obj_quat, "quaternion"), ("grip", m.grip, "channel"), ("stiffness", m.stiffness, "channel")]
    errs, ok = {}, True
    for name, a, qk in pairs:
        ref = np.asarray(R[name], np.float64)[keep]
        e = float(np.max(np.abs(a.astype(np.float64) - ref), initial=0.0))
        tol = Q[qk] / 2 + 1e-6 * max(1.0, float(np.max(np.abs(ref), initial=0.0)))
        errs[name] = e
        ok &= e <= tol
    for i, n in enumerate(m.obj_joint_names):
        ref = np.asarray(R[f"extra/{n}_q"], np.float64)[keep]
        e = float(np.max(np.abs(m.obj_joint_q[:, i] - ref), initial=0.0))
        errs[f"obj_joint_q/{n}"] = e
        ok &= e <= Q["angle"] / 2 + 1e-6 * max(1.0, float(np.max(np.abs(ref), initial=0.0)))
    for n, a in m.verts.items():
        raw = np.asarray(R[f"extra/{n}"], np.float64)
        raw = raw.reshape(len(raw), -1, 3)[keep][:, m.verts_idx[n]]
        e = float(np.max(np.abs(a - raw), initial=0.0))
        errs[f"verts/{n}"] = e
        ok &= e <= Q["vertex_m"] / 2 + 1e-5
    for n, a in m.extra.items():
        ref = np.asarray(R[f"extra/{n}"], np.float64)[keep]
        fin = np.isfinite(ref)
        e = np.abs(a - ref) / np.maximum(np.abs(ref), 1e-30)
        rel = float(np.max(e, initial=0.0, where=fin & (ref != 0)))
        errs[f"extra/{n}"] = rel                           # relative error; non-finite values must match exactly
        ok &= rel <= Q["extra_rel"] / 2 * 1.001 + 2.0 ** -24 and \
            bool(np.array_equal(a[~fin], ref[~fin].astype(np.float32), equal_nan=True))
    # contacts: recompute the stored pairs' forces from the raw records
    E = len(m.entity_names)
    at = np.full(len(R["t"]), -1, np.int64)
    at[keep] = np.arange(m.T)
    cf, ca, cb = (np.asarray(R[k], np.int64) for k in ("contact_frame", "contact_a", "contact_b"))
    code = m.contact_pairs[:, 0].astype(np.int64) * E + m.contact_pairs[:, 1]
    sel = (at[cf] >= 0) & np.isin(ca * E + cb, code)
    F = np.zeros((m.T, len(code)))
    np.add.at(F, (at[cf][sel], np.searchsorted(code, (ca * E + cb)[sel])), np.asarray(R["contact_force"])[sel])
    e = float(np.max(np.abs(F - m.contact_force), initial=0.0))
    errs["contact_force"] = e
    ok &= e <= Q["force_N"] / 2 + 1e-4 * max(1.0, float(F.max(initial=0.0)))
    out["max_abs_err"] = errs
    out["ok"] = bool(ok and out["src_frame_ok"] and out["t_exact"])
    return out


# -------------------------------------------------------------------------------------------------------- main
def dump_index(index: dict) -> str:
    """JSON with one line per task (diff-friendly)."""
    head = [f" {json.dumps(k)}: {json.dumps(v)}," for k, v in index.items() if k != "tasks"]
    rows = [f"  {json.dumps(e)}" for e in index["tasks"]]
    return "{\n" + "\n".join(head) + '\n "tasks": [\n' + ",\n".join(rows) + "\n ]\n}\n"


def index_entry(res: dict, motion_meta: dict) -> dict:
    mm = motion_meta
    keys = ("title", "adl", "adl_task", "category", "topic", "level")
    sc = mm.get("score") or {}
    return {"task": mm["task"], **{k: mm.get(k) for k in keys},
            "score": None if sc.get("total") is None else round(float(sc["total"]), 3),
            "events_reached": mm["events_reached"], "n_events": len(mm["events"]),
            "duration_s": round(mm["duration_s"], 3), "frames": mm["n_frames"], "fps": mm["fps"],
            "file": res["file"], "bytes": res["bytes"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS), help="folder with one <task>/ run directory per task")
    ap.add_argument("--out", default=str(ROOT / "motions"))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: every run directory)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--verts", type=int, default=64, help="max vertices kept per cloth / cable / film (0: none)")
    ap.add_argument("--check", action="store_true", help="reload each file and compare it with the raw log")
    ap.add_argument("--quant", default="", help="override QUANT steps as name=bits (step 2^-bits), comma-separated")
    ap.add_argument("--report", default="", help="write the per-task results (and checks) to this JSON file")
    ap.add_argument("--runs-index", default="", help="also write the dataset index (motions/index.json + each "
                    "run directory's file sizes) to this file, e.g. <dataset>/index.json")
    a = ap.parse_args(argv)
    runs, out = Path(a.runs), Path(a.out)
    want = [s for s in a.tasks.split(",") if s]
    dirs = sorted(d for d in runs.iterdir() if (d / "log.npz").exists() and (not want or d.name in want))
    if not dirs:
        print(f"no run directories with log.npz under {runs}")
        return 1
    cat = catalog_info()
    quant = {k: 2.0 ** -float(v) for k, v in (kv.split("=") for kv in a.quant.split(",") if kv)}
    if set(quant) - set(QUANT):
        ap.error(f"--quant: unknown names {sorted(set(quant) - set(QUANT))} (known: {sorted(QUANT)})")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {ex.submit(export_one, d, out, a.fps, cat.get(d.name, {}), a.verts, a.check, quant): d.name
                for d in dirs}
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            chk = r.get("check")
            print(f"{r['task']:24s} {r['frames']:6d} frames {r['bytes'] / 1e6:6.2f} MB {r['sec']:6.1f} s"
                  + ("" if chk is None else f"  check {'ok' if chk['ok'] else 'FAILED'}"), flush=True)
    results.sort(key=lambda r: r["task"])
    # index.json covers every motion file in --out (so a partial re-export keeps the others)
    entries = []
    for p in sorted(out.glob("*.npz")):
        m = load_motion(p)
        entries.append(index_entry({"file": p.name, "bytes": p.stat().st_size}, m.meta))
    total = sum(e["bytes"] for e in entries)
    index = {"format": FORMAT, "version": VERSION, "fps": a.fps, "n_tasks": len(entries), "total_bytes": total,
             "tasks": entries}
    (out / "index.json").write_text(dump_index(index))
    if a.runs_index:
        rows = []
        for e in entries:
            d = runs / e["task"]
            files = {p.name: p.stat().st_size for p in sorted(d.iterdir()) if p.is_file()} if d.is_dir() else {}
            rows.append({**{k: v for k, v in e.items() if k not in ("file", "bytes")}, "run": f"runs/{e['task']}/",
                         "run_files": files, "run_bytes": sum(files.values()),
                         "motion_file": f"motions/{e['file']}", "motion_bytes": e["bytes"]})
        Path(a.runs_index).write_text(dump_index({
            "n_tasks": len(rows), "run_bytes": sum(r["run_bytes"] for r in rows), "motion_bytes": total,
            "motion_format": f"{FORMAT} v{VERSION}, {a.fps:g} fps", "tasks": rows}))
        print(f"dataset index -> {a.runs_index}")
    print(f"{len(entries)} motion files, {total / 1e6:.1f} MB, largest "
          f"{max(e['bytes'] for e in entries) / 1e6:.2f} MB -> {out}")
    if a.report:
        Path(a.report).write_text(json.dumps(results, indent=1))
    bad = [r["task"] for r in results if r.get("check") and not r["check"]["ok"]]
    if bad:
        print("check FAILED:", ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
