"""leverkey: key pinch on the END of a flat tool handle with the thumb laid ALONG the handle as a lever
(2026-11-25). Opt-in, plan-local; builds on keypinch.KeyShape. Reads only ctx.kin / scene constants.

A plain key pinch ~10 mm from a handle's end (thumb pad on top, index side under) holds a spoon's weight but has no
stiffness against pitch: the heavy end swung 15-31 deg in every arm motion. Put the pinch point FROM_END (~20 mm)
from the end instead: the thumb's proximal phalanx then rests on the handle's end, behind the index (the fulcrum under the
handle), and the pitch torque is taken by a lever. Approach from behind the end with the open thumb ABOVE the handle top
(a lower approach pushes the end face: the spoon slid 14 mm and the pinch landed 6 mm from the end).

    from _lib import leverkey as LK
    Pg, Pp, q_open, q_close = LK.poses(ctx, "R", end_w, x_w, roll_deg=-30.0, w=0.003)
    # chain [via, Pp, Pg] with q_open, then close to q_close (over-closed 12 mm), then measure the in-hand pose
    # (inhand.measure) and plan every carry / turn from it (the grip settles ~15-20 deg tip-up on the close).
"""
import math

import numpy as np

from hoigenbench.skills.kin import Pose

from . import keypinch as KP

FROM_END = 0.0195      # m from the handle's end to the pinch point (validated); the thumb's proximal phalanx sits on the end
DEEP = 0.012           # m the thumb is over-closed past the handle (9-12 N per side on a 30 g spoon)


def poses(ctx, side, end_w, x_w, roll_deg=-30.0, w=0.003, from_end=FROM_END, deep=DEEP, z_w=None, slope_deg=0.0):
    """end_w: handle end centre (world, mid-thickness); x_w: unit handle axis toward the working end; roll_deg: the thumb ->
    index axis turned about x_w from straight down; w: handle thickness; slope_deg: the handle rises this much toward its
    end (spoon: 5.4). Returns (grasp wrist Pose, pre-approach Pose, open hand q, closed hand q)."""
    ks = KP.KeyShape.of(ctx, side)
    x = np.asarray(x_w, float) / np.linalg.norm(x_w)
    z = np.array([0.0, 0.0, 1.0]) if z_w is None else np.asarray(z_w, float)
    z = z - (z @ x) * x; z /= np.linalg.norm(z)
    c = np.asarray(end_w, float) + from_end * x - from_end * math.sin(math.radians(slope_deg)) * z
    a = math.radians(roll_deg)
    y = np.cross(z, x)
    u = -(math.cos(a) * z) + math.sin(a) * y          # thumb on top -> index under, rolled about x
    Pg = ks.wrist(c, u, x, w)
    Pp = Pose(Pg.p + 0.007 * u - (from_end + 0.0125) * x, Pg.R)
    return Pg, Pp, ks.q(w + 0.014), ks.q(w - deep)
