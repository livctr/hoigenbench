"""Plan-time pose-family scoring (2026-11-24; opt-in, dev / planning aid; reads only ctx.kin's private model).

After an IK solve the private model is left AT the solution, so exact geom distances describe that posture:

    from _lib import posescore as PS
    sol = FH.solve(ctx, "R", pose, hand_q, ko, restarts=True)
    r = PS.score(ctx, "R", sol, plane=(np.array([0, -1.0, 0]), 0.0))   # plane: n . x >= d is free space (a wall at y = 0)
    print(PS.row("pick psi 30", r))

r: err_mm, margin_deg, elbow (mm, elbow minus shoulder: +x out for the right arm in a +x-right world), up_mm / fa_mm
(upper arm / forearm to the trunk + thighs, exact mj_geomDistance; compare with PS.score at rest: the upper arm rests
~0 mm from the chest), wall_mm + wall_link (the hand geom nearest the plane), q (arm joints, deg), tight (joint).
Use it to scan a grasp family (pinch-line yaw x pitch x trunk mode x carry roll) BEFORE any sim and keep only poses
with fa_mm > ~20, wall_mm >= 6 and err < 2 at EVERY knot of the carry (pick AND place), not at the pick alone.
Plan-time only: not a sim validation (door_locks probes).
"""
from __future__ import annotations

import math

import numpy as np

_SN = {"R": "Right", "L": "Left"}
TRUNK_BODIES = ("Hips", "Spine1", "Spine2", "Chest", "RightUpLeg", "LeftUpLeg")
ARM_JOINTS = ("shoulder_abd", "shoulder_flex", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")


def _geoms(k, pred):
    m = k.m
    return [g for g in range(m.ngeom) if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))
            and pred(m.body(int(m.geom_bodyid[g])).name)]


def gap(k, A, B):
    """(min distance m, (body a, body b)) between two geom lists at the model's current pose."""
    import mujoco
    best, pair = 9.0, None
    for a in A:
        for b in B:
            v = mujoco.mj_geomDistance(k.m, k.d, a, b, 0.5, None)
            if v < best:
                best, pair = v, (k.m.body(int(k.m.geom_bodyid[a])).name, k.m.body(int(k.m.geom_bodyid[b])).name)
    return best, pair


def plane_gap(k, G, n, d):
    """(min clearance m, body) of capsule / sphere geoms G from the half space n . x >= d (other types: bounding sphere)."""
    import mujoco
    m, dd, n = k.m, k.d, np.asarray(n, float)
    best, who = 9.0, None
    for g in G:
        c, R, sz = dd.geom_xpos[g], dd.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        t = int(m.geom_type[g])
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            v = min(n @ (c + R[:, 2] * sz[1]), n @ (c - R[:, 2] * sz[1])) - sz[0] - d
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            v = n @ c - sz[0] - d
        else:
            v = n @ c - float(m.geom_rbound[g]) - d
        if v < best:
            best, who = float(v), m.body(int(m.geom_bodyid[g])).name
    return best, who


def score(ctx, side, sol=None, plane=None):
    """Scores of the posture the private model is at (call right after the solve; sol=None: e.g. the rest pose)."""
    k, S = ctx.kin, _SN[side]
    tr = _geoms(k, lambda b: b in TRUNK_BODIES)
    up, fa = gap(k, _geoms(k, lambda b: b == f"{S}Arm"), tr), gap(k, _geoms(k, lambda b: b == f"{S}ForeArm"), tr)
    el = k.d.xpos[k.m.body(f"{S}ForeArm").id] - k.shoulder(side)
    out = {"elbow": np.round(el * 1e3).astype(int).tolist(), "up_mm": 1e3 * up[0], "fa_mm": 1e3 * fa[0], "fa_pair": fa[1]}
    if plane is not None:
        w, who = plane_gap(k, _geoms(k, lambda b: b.startswith(f"{S}Hand")), plane[0], plane[1])
        out.update(wall_mm=1e3 * w, wall_link=who)
    if sol is not None:
        s = sol.summary()
        out.update(err_mm=s["pos_err_final_mm"], margin_deg=s["min_margin_deg"],
                   q={j: round(math.degrees(sol.targets[f"{side}_{j}"])) for j in ARM_JOINTS if f"{side}_{j}" in sol.targets},
                   tight=min(sol.margins, key=sol.margins.get) if sol.margins else "")
    return out


def row(tag, r):
    q = " ".join(str(v) for v in r.get("q", {}).values())
    return (f"{tag}: err {r.get('err_mm', 0):.1f} mar {r.get('margin_deg', 0):.0f} | elbow {r['elbow']} | up {r['up_mm']:.0f} fa "
            f"{r['fa_mm']:.0f} | wall {r.get('wall_mm', float('nan')):.0f} {r.get('wall_link', '')} | q {q} | {r.get('tight', '')}")
