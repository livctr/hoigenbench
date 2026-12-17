"""Re-plan a carry from the object as the hand REALLY holds it (2026-11-24; opt-in).

A pinch rarely holds an object the way the grasp was planned: closing on an overhanging edge tilted file_bill's bill 51 deg
on the desk edge and it pivoted 12 deg more as it left the desk, so a hold planned from the flat bill showed it 33 deg
off and the other hand's grip pose was out of reach. Lift a few cm first, then:

    X = IH.measure(ctx, "L", "bill")                    # (R, p): the object's pose in the wrist frame, from obs
    G = IH.wrist_for(X, p_goal, R_goal)                 # wrist Pose that puts the object at (p_goal, R_goal)
    mid = IH.wrist_for(X, 0.5 * (X[2] + p_goal), IH.slerp(X[3], R_goal, 0.5))

Validated in reference/file_bill/handover.py (inline copy: l_lift / in_hand / WLm; in a dev run the
bill arrived 1.5 deg / 20 mm from the planned hold, the right hand's grip IK 0.1 mm). It does not stop a later pivot.
"""
import math

import numpy as np

from hoigenbench.skills.kin import Pose


def measure(ctx, side, obj):
    """(R_obj_in_wrist, p_obj_in_wrist, p_obj_world, R_obj_world) at this tick (measured body + object poses)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    o = ctx.scene.obj(obj)
    p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    return WR.T @ R, WR.T @ (p - Wp), p, R


def wrist_for(X, p_obj, R_obj) -> Pose:
    Rw = np.asarray(R_obj, float) @ X[0].T
    return Pose(np.asarray(p_obj, float) - Rw @ X[1], Rw)


def slerp(Ra, Rb, f):
    """Rotation a fraction f of the way from Ra to Rb (shortest turn)."""
    dR = Rb @ Ra.T
    ang = math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    if ang < 1e-4:
        return Ra
    a = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); t = f * ang
    return (np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K) @ Ra
