"""handle_claw: a tool lying on a table taken by its round handle from above and CARRIED (claw.ClawShape on the bar).
Plan-local, opt-in (made for sweep_crumbs' dustpan). Status: one audited carry + 60 deg pour + return + set-down
of a 0.12 kg dustpan (dev run); grip is light (thumb 4-7 N, index 1-6 N) and needs a slow carry.

    shape = handle_claw.shape(ctx, "L", "pan", station_m=0.08)          # cached ClawShape (thumb near side, fingers far side)
    spec  = handle_claw.spec(ctx, "pan", station_m=0.08, far=(0, 1, 0))  # {"c", "u", "a", "w"} for pickplace._wrist_pose

Close / hold / open skills: reference/sweep_crumbs/plan.py PinchClose / PinchHold / PinchOpen (per-finger force
stops and floors). Measured rules (sweep_crumbs):
  * the thumb pad sits 50-65 mm toward the thumb side of the claw's centre and the little finger ~50-70 mm the other way
    (mark `pads_uvz_mm`): choose station_m so the thumb pad is >= 15 mm from any wall at that end, or the open thumb lands
    on the wall and presses the tool down instead of closing beside the handle;
  * the thumb is outside the fingers' span, so thumb force yaws the tool in the hand: keep the thumb floor low and the
    per-finger floor up (4 N), and carry slowly (<= 0.25 m/s);
  * the OPEN thumb's pad is only ~13 mm off the handle axis, so a straight descent lands it on the handle (28 N):
    come down 20 mm to the thumb's side (goal.p - 0.02 * spec["u"]), then slide in over 0.5 s (plan.py p_pre / P_in);
    with it the grip held 16 s on the table + carry + pour, 3 fingers + thumb + palm;
  * pads lower than ~5 mm under the axis (dz -0.007 / -0.009) lost a handle that lies 23 mm over the table: no closure.
"""
from __future__ import annotations

import numpy as np

from . import claw
from . import pour as PL


def bar(ctx, obj: str, station_m: float):
    """(point on the handle axis station_m from its tool end, unit axis, radius) from the object's `handle` constants."""
    c = ctx.info["constants"]["objects"][obj]["handle"]
    p, R = PL.obj_frame(ctx, obj)
    a, b = p + R @ np.asarray(c["from"], float), p + R @ np.asarray(c["to"], float)
    ax = (b - a) / np.linalg.norm(b - a)
    return a + station_m * ax, ax, float(c["radius"])


def shape(ctx, side: str, obj: str, station_m: float, *, dz: float = -0.004, palm_gap: float = 0.003, rv: float = 0.09,
          psi_lim=(15.0, 35.0), palm_max: float = 0.008, **kw):
    """The cached claw for obj's handle as it lies now (call first with the tool at rest: the height is frozen)."""
    r = bar(ctx, obj, station_m)[2]
    key = f"handle_claw_hc_{side}_{obj}"
    if key not in ctx.blackboard:
        ctx.blackboard[key] = round(float(bar(ctx, obj, station_m)[0][2] - ctx.info["constants"]["table"]["z_top"]), 3)
    return claw.ClawShape.of(ctx, side, (r, rv, r), dz=dz, palm_gap=palm_gap, h_c=ctx.blackboard[key], psi_lim=psi_lim,
                             palm_max=palm_max, **kw)


def spec(ctx, obj: str, station_m: float, far=(0.0, 1.0, 0.0)):
    """Grasp dict: centre on the axis, u = thumb -> fingers (horizontal, across the handle, on the side of `far`), down."""
    c, ax, r = bar(ctx, obj, station_m)
    u = np.cross(ax, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    return {"c": c, "u": u if float(u @ np.asarray(far, float)) > 0 else -u, "a": np.array([0.0, 0.0, -1.0]), "w": 2.0 * r}
