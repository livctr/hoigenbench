"""set_place_setting reference (2026-11-22), copied with imports renamed to the sps_* copies; defaults: LIFT 0.10 (the plate clears the knife), FG 8 (the plate pivoted in a 5.5 N hold), GX -0.03 / GY 0.145 (centred within 3 cm). Shared config: trunk box (the no-extension box, absolute bounds about the start posture) and helpers."""
import os, math, numpy as np
E = os.environ.get


def trunk_box(ctx):
    from hoigenbench.skills.kin import TRUNK
    rng = {"flex": (-1.0, float(E("FLEX", "8"))), "rot": (-float(E("ROT", "12")), float(E("ROTL", "5"))),
           "lat": (-float(E("LAT", "3")), float(E("LAT", "3")))}
    it = ctx.info["init_targets"]
    out = {}
    for n in TRUNK:
        q0 = float(it[n] if isinstance(it, dict) else it[ctx.cmd.index[n]])
        lo, hi = rng[n.split("_")[-1]]
        out[n] = (q0 + math.radians(lo), q0 + math.radians(hi))
    return out


ARM = ("R_clav_elev", "R_clav_prot", "R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex",
       "R_forearm_pron", "R_wrist_flex", "R_wrist_dev")


def arm_report(ctx, q):
    """deg and margin-to-limit (deg) of the right arm joints in q."""
    k = ctx.kin
    out = {}
    for n in ARM:
        if n not in q or n not in k.index:
            continue
        i = k.index[n]
        lo, hi = k.jlo[i], k.jhi[i]
        v = q[n]
        out[n[2:]] = (round(math.degrees(v)), round(math.degrees(min(v - lo, hi - v))))
    return out
