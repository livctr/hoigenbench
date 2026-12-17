"""Plan-time clearance of the kin model's hand / forearm capsules from the juice box and its sleeve (box SDF)."""
import mujoco
import numpy as np


def boxes(ctx, C, box_pose):
    bp, bR = box_pose(ctx)
    b = C(ctx, "box")
    W, D, H = b["size"]
    sl = b["sleeve"]
    si = sl["inner_half"]
    out = [("box", bp + bR @ np.array([0, 0, H / 2]), bR, np.array([W / 2, D / 2, H / 2]))]
    sc = np.asarray(sl["centre_local"], float)
    zb, zt = sl["bottom_local"][2], sl["top_local"][2]
    hw = si + 0.0015
    out.append(("sleeve", bp + bR @ np.array([sc[0], (-D / 2 - 2 * si - 0.0015) / 2 - 0.0, (zb + zt) / 2]), bR,
                np.array([hw, (2 * si + 0.0015) / 2, (zt - zb) / 2])))
    return out


def sdf(p, c, R, h):
    q = np.abs(R.T @ (p - c)) - h
    return float(np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0.0))


def clear(k, ctx, C, box_pose, prefixes=("RightHand", "RightForeArm"), n=7, skip=()):
    """(min clearance m, geom body, box name) over capsule geoms of bodies starting with prefixes."""
    m, d = k.m, k.d
    B = boxes(ctx, C, box_pose)
    best = (9.0, None, None)
    for g in range(m.ngeom):
        bn = m.body(int(m.geom_bodyid[g])).name
        if not bn.startswith(prefixes) or bn in skip or not (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])):
            continue
        c, R, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        t = int(m.geom_type[g])
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            pts = [c + R[:, 2] * sz[1] * s for s in np.linspace(-1, 1, n)]
            r = sz[0]
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            pts, r = [c], sz[0]
        else:
            pts, r = [c], float(m.geom_rbound[g])
        for nm, bc, bR, h in B:
            v = min(sdf(p, bc, bR, h) for p in pts) - r
            if v < best[0]:
                best = (v, bn, nm)
    return best
