"""pierce_check: is a cloth hold HONEST (pad friction) or a HOOK (a digit through the cloth's collision shell)?
(2026-12-14)

  .venv/bin/python tools/pierce_check.py RUN [--cloth NAME] [--t0 S --t1 S --dt S] [--hold T0 T1] [--json]

RUN = a run dir with scene.xml, log.npz (with extra/<cloth>_verts) and log_meta.json. For every finger capsule of both
hands (all phalanges), per probe time:
  cross  = number of cloth triangles the capsule AXIS segment crosses (> 0: the digit passes through the sheet = HOOK);
  depth  = how far the capsule sinks into the sheet's mid-surface, mm: capsule radius - distance(axis, nearest triangle),
           clipped at 0 (a pad pressed on the cloth reads 0-2 mm; >= the capsule radius = the axis is in the sheet).
Per hand: thumb vs finger cloth force (link-level normal sums from the contact log, +-0.25 s mean) and their ratio.
Verdict per hand over the window (--hold T0 T1, default = the probe window; give the airborne hold for a strict check):
HOOK = a capsule axis crosses a triangle at any probe; else UNBALANCED = on the probes where thumb AND fingers both
load the cloth (> 0.3 N; a one-digit press on a support is not counted) the thumb / fingers ratio leaves [1 / R, R]
(R = 2.5) on > 10 % of them; else HONEST. Exit code 0 = every hand that touched the cloth is HONEST, 1 otherwise.
Forces are link-level NORMAL sums from the contact log (no friction): the geometric crossing is the hard evidence. A folded sheet has several layers: a crossing of ONE
layer by a digit that pinches a fold from outside is still a crossing (the digit must stay outside every triangle)."""
import argparse, collections, json, os, re, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco

DIG = re.compile(r"^(Left|Right)Hand(Thumb|Index|Middle|Ring|Pinky)(\d)_c\d+$")


def seg_tri(p, q, A, B, C):
    """Segment p-q vs triangles (A, B, C): (number crossed, min distance of the segment to any triangle).
    Distance by sampling 9 points on the segment (point-triangle distance, exact per point)."""
    e1, e2, dv = B - A, C - A, q - p
    h = np.cross(dv, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-14; f = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = p - A; u = f * (s * h).sum(1); qq = np.cross(s, e1); v = f * (qq @ dv); tt = f * (e2 * qq).sum(1)
    ncross = int((ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (tt >= 0) & (tt <= 1)).sum())
    if ncross:
        return ncross, 0.0                      # the axis is in the sheet
    dmin = np.inf
    for a in np.linspace(0, 1, 9):
        dmin = min(dmin, float(pt_tri(p + a * dv, A, B, C).min()))
    return ncross, dmin


def pt_tri(P, A, B, C):
    """Distance from point P to each triangle (Ericson's closest point, vectorised)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = P - B; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = P - C; d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    den = np.where(np.abs(va + vb + vc) > 1e-30, va + vb + vc, 1.0)
    v, w = vb / den, vc / den
    X = A + ab * v[:, None] + ac * w[:, None]                                      # interior
    def put(mask, val):
        X[mask] = val[mask]
    sab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-30, d1 - d3, 1.0), 0, 1)
    sac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-30, d2 - d6, 1.0), 0, 1)
    sbc = np.clip((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-30, (d4 - d3) + (d5 - d6), 1.0), 0, 1)
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + (C - B) * sbc[:, None])
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * sac[:, None])
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * sab[:, None])
    put((d6 >= 0) & (d5 <= d6), C); put((d3 >= 0) & (d4 <= d3), B); put((d1 <= 0) & (d2 <= 0), A)
    return np.linalg.norm(P - X, axis=1)


def analyse(run, cloth=None, t0=None, t1=None, dt=0.25, hold=None, ratio=2.5, fmin=0.3):
    m = mujoco.MjModel.from_xml_path(os.path.join(run, "scene.xml")); d = mujoco.MjData(m)
    L = np.load(os.path.join(run, "log.npz"), allow_pickle=True); meta = json.load(open(os.path.join(run, "log_meta.json")))
    t = L["t"]
    keys = [k[6:-6] for k in L.files if k.startswith("extra/") and k.endswith("_verts")]
    cloth = cloth or (keys[0] if len(keys) == 1 else None)
    if cloth is None or f"extra/{cloth}_verts" not in L.files:
        raise SystemExit(f"--cloth needed; logged cloths: {keys}")
    VB = L[f"extra/{cloth}_verts"]
    fid = next((i for i in range(m.nflex) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i) == cloth), 0)
    if m.flex_vertnum[fid] != VB.shape[1]:
        raise SystemExit(f"flex {fid}: {m.flex_vertnum[fid]} vertices, log has {VB.shape[1]}")
    elem = m.flex_elem[m.flex_elemadr[fid]:m.flex_elemadr[fid] + m.flex_elemnum[fid] * 3].reshape(-1, 3)
    qa = [m.jnt_qposadr[m.joint(n).id] for n in meta["joint_names"]]
    geoms = [(g, DIG.match(m.geom(g).name)) for g in range(m.ngeom)]
    geoms = [(g, mt) for g, mt in geoms if mt and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    ents = list(meta["entity_names"]); ci = ents.index(cloth) if cloth in ents else -1
    F = collections.defaultdict(lambda: np.zeros(len(t)))
    ca, cb, fr, cf = L["contact_a"], L["contact_b"], L["contact_frame"], L["contact_force"]
    i0 = int(fr.min()) if len(fr) and fr.max() >= len(t) else 0
    for i in np.where((ca == ci) | (cb == ci))[0]:
        o = ents[cb[i]] if ca[i] == ci else ents[ca[i]]
        k = fr[i] - i0
        if 0 <= k < len(t):
            F[o][k] += float(np.linalg.norm(cf[i])) if np.ndim(cf[i]) else float(cf[i])
    t0 = float(t[0]) if t0 is None else t0; t1 = float(t[-1]) if t1 is None else t1
    hold = hold or (t0, t1)
    rows = []
    for T in np.arange(t0, t1 + 1e-9, dt):
        i = int(np.argmin(abs(t - T)))
        d.qpos[qa] = L["qpos"][i]; d.qpos[0:3] = L["root_pos"][i]; d.qpos[3:7] = L["root_quat"][i]
        mujoco.mj_kinematics(m, d)
        X = VB[i]; A, B, C = X[elem[:, 0]], X[elem[:, 1]], X[elem[:, 2]]
        cen = (A + B + C) / 3
        row = {"t": round(float(T), 3), "cross": {}, "depth": {}, "F": {}}
        for g, mt in geoms:
            c = d.geom_xpos[g]; R = d.geom_xmat[g].reshape(3, 3); r, hl = m.geom_size[g][0], m.geom_size[g][1]
            near = np.linalg.norm(cen - c, axis=1) < hl + r + 0.06
            if not near.any():
                continue
            nc, dm = seg_tri(c - R[:, 2] * hl, c + R[:, 2] * hl, A[near], B[near], C[near])
            nm = mt.group(1)[0] + "." + mt.group(2) + mt.group(3)
            if nc:
                row["cross"][nm] = row["cross"].get(nm, 0) + nc
            dep = max(0.0, r - dm) * 1e3
            if dep > 0.05:
                row["depth"][nm] = float(round(max(row["depth"].get(nm, 0.0), dep), 1))
        w = (t >= T - 0.25) & (t < T + 0.25)
        for hs, hn in (("L", "Left"), ("R", "Right")):
            th = sum(F[k][w].mean() for k in F if k.startswith(hn + "HandThumb"))
            fi = sum(F[k][w].mean() for k in F if k.startswith(hn + "Hand") and not k.startswith(hn + "HandThumb"))
            row["F"][hs] = [round(float(th), 2), round(float(fi), 2)]
        rows.append(row)
    verdict = {}
    for hs in ("L", "R"):
        win = [r for r in rows if hold[0] <= r["t"] <= hold[1]]
        act = [r for r in win if max(r["F"][hs]) > fmin]
        if not act:
            continue
        cross = sorted({k for r in win for k in r["cross"] if k.startswith(hs + ".")})
        both = [r for r in act if min(r["F"][hs]) > fmin] or act          # a one-digit press / drag on a support is not a pinch
        bal = [1.0 / ratio <= (r["F"][hs][0] + 1e-9) / (r["F"][hs][1] + 1e-9) <= ratio for r in both]
        dep = max([v for r in win for k, v in r["depth"].items() if k.startswith(hs + ".")] or [0.0])
        verdict[hs] = {"honest": (not cross) and float(np.mean(bal)) >= 0.9, "label": "HOOK" if cross else "HONEST" if float(np.mean(bal)) >= 0.9 else "UNBALANCED", "crossing": cross, "n_cross_probes": sum(1 for r in win if any(k.startswith(hs + ".") for k in r["cross"])),
                       "balanced_frac": round(float(np.mean(bal)), 2), "depth_max_mm": dep, "F_thumb_mean": round(float(np.mean([r["F"][hs][0] for r in act])), 2),
                       "F_fingers_mean": round(float(np.mean([r["F"][hs][1] for r in act])), 2), "probes_with_force": len(act)}
    return rows, verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--cloth"); ap.add_argument("--t0", type=float); ap.add_argument("--t1", type=float)
    ap.add_argument("--dt", type=float, default=0.25); ap.add_argument("--hold", type=float, nargs=2); ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    rows, verdict = analyse(a.run, a.cloth, a.t0, a.t1, a.dt, a.hold)
    if a.json:
        print(json.dumps({"rows": rows, "verdict": verdict}))
    else:
        if not a.quiet:
            print("t      cross (capsule: triangles)      depth mm (> 0.05)        F thumb/fingers L | R")
            for r in rows:
                if r["cross"] or r["depth"] or max(max(v) for v in r["F"].values()) > 0.05:
                    print(f"{r['t']:6.2f} {r['cross']}  {r['depth']}  {r['F']['L']} | {r['F']['R']}")
        for hs, v in verdict.items():
            print("VERDICT", hs, v["label"], json.dumps({k: x for k, x in v.items() if k not in ("honest", "label")}))
    return 0 if verdict and all(v["honest"] for v in verdict.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
