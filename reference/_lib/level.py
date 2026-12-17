"""Levelling a pinched object in the hover (baby_bottle; opt-in helper).

A firm fingertip pinch rarely holds a light part level (baby_bottle's cap: 7-17 deg), and a tilted part jams on a snap
bead or a peg. In the hover servo, rotate the WRIST pose about the object's centre by the measured tilt:

    tilt_deg, dR = level_rotation(z_obj, z_goal)          # world rotation taking the object's axis onto the goal's
    p_new, R_new = rotate_about(p_wrist, R_wrist, c_obj, dR)

then re-solve the hover / down knots with (p_new, R_new) and run the position servo again (the rotation moves the part a
few mm). Measured on baby_bottle (dev runs): 17.4 -> 1.8 -> 0.6 deg in two 0.7 s passes."""
from __future__ import annotations

import math

import numpy as np


def level_rotation(z_obj, z_goal, max_deg: float = 20.0, gain: float = 1.0):
    """(tilt in deg, 3x3 world rotation by min(tilt, max_deg) * gain about z_obj x z_goal)."""
    zc, zr = np.asarray(z_obj, float), np.asarray(z_goal, float)
    ax = np.cross(zc, zr)
    sn, cs = float(np.linalg.norm(ax)), float(zc @ zr)
    ang = math.atan2(sn, cs)
    if sn < 1e-6:
        return math.degrees(ang), np.eye(3)
    k = ax / sn
    a = min(ang, math.radians(max_deg)) * gain
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return math.degrees(ang), np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def rotate_about(p, R, c, dR):
    """The pose (p, R) turned by the world rotation dR about the point c."""
    p, c = np.asarray(p, float), np.asarray(c, float)
    return c + dR @ (p - c), dR @ np.asarray(R, float)
