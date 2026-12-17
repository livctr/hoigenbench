"""Right-hand box grip (palm on the box's +x end wall, fingers forward round the back face, thumb on the front
face; a book-spine grip). Geometry helpers shared by the probe and the plan. Box frame: origin bottom centre, +x right
(the end wall at +0.0975), +y back (faces at +-0.04), +z up."""
from __future__ import annotations

import numpy as np
from hoigenbench.skills.kin import Pose
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import palmpress as PM  # noqa: E402

LONG = ("index", "middle", "ring", "little")
D = {"mcp0": 0.15, "curl0": 0.1, "mcp": 1.45, "curl": 0.35, "abd": 0.0,
     "t_flex0": 0.2, "t_abd0": 0.9, "t_opp0": 0.3, "t_mcp0": 0.0, "t_ip0": 0.0,
     "t_flex": 0.35, "t_abd": 0.6, "t_opp": 0.6, "t_mcp": 0.25, "t_ip": 0.25,
     "hoff": 0.016, "yh": -0.050, "zg": 0.16, "pitch": 0.0, "roll": 0.0}


def k_(K, n):
    return K.get(n, D[n])


def q_open(K, s="R"):
    q = {f"{s}_{f}_{j}": v for f in LONG for j, v in (("mcp_flex", k_(K, "mcp0")), ("curl", k_(K, "curl0")), ("mcp_abd", k_(K, "abd")))}
    q.update({f"{s}_thumb_cmc_flex": k_(K, "t_flex0"), f"{s}_thumb_cmc_abd": k_(K, "t_abd0"), f"{s}_thumb_cmc_opp": k_(K, "t_opp0"),
              f"{s}_thumb_mcp_flex": k_(K, "t_mcp0"), f"{s}_thumb_ip_flex": k_(K, "t_ip0")})
    return q


def q_grip(K, s="R", extra=0.0, t_extra=0.0):
    """The grip posture; extra (rad) added to the long fingers' mcp / curl, t_extra to the thumb's flex (squeeze past contact)."""
    q = {f"{s}_{f}_{j}": v for f in LONG for j, v in (("mcp_flex", k_(K, "mcp") + extra), ("curl", k_(K, "curl") + extra), ("mcp_abd", k_(K, "abd")))}
    q.update({f"{s}_thumb_cmc_flex": k_(K, "t_flex") + t_extra, f"{s}_thumb_cmc_abd": k_(K, "t_abd"), f"{s}_thumb_cmc_opp": k_(K, "t_opp") + t_extra,
              f"{s}_thumb_mcp_flex": k_(K, "t_mcp") + t_extra, f"{s}_thumb_ip_flex": k_(K, "t_ip") + t_extra})
    return q


def local_pose(ctx, K, q, side="R"):
    """Wrist pose in the box frame: the palm's heel on the end wall (offset hoff out), heel at (yh, zg); fingers +y
    (pitched down by `pitch` rad toward -z), palmar normal -x (rolled by `roll` about the finger axis)."""
    heel, n_loc, f_loc = PM.heel_local(ctx, side, q)
    pi, ro = k_(K, "pitch"), k_(K, "roll")
    f_b = np.array([0.0, np.cos(pi), -np.sin(pi)])
    n_b = np.array([-1.0, 0.0, 0.0])
    n_b = FH.rot_about(f_b, ro) @ n_b
    R = FH.frame(f_loc, f_b, n_loc, n_b)
    h_b = np.array([0.0975 + k_(K, "hoff"), k_(K, "yh"), k_(K, "zg")])
    return Pose(h_b - R @ heel, R)


def wrist_pose(ctx, K, q, side="R", obj="cereal_box", bpos=None, bR=None):
    o = ctx.scene.obj(obj)
    bp = np.asarray(o.pos if bpos is None else bpos, float)
    bR = np.asarray(o.R if bR is None else bR, float)
    L = local_pose(ctx, K, q, side)
    return Pose(bp + bR @ L.p, bR @ L.R)


def digit_points(ctx, side, q, pose):
    k, S = ctx.kin, FH.SIDE_NAME[side] + "Hand"
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(q); k._fk()
    W = k.wrist(side)
    out = {}
    names = ["_pad_thenar", "_pad_hypothenar"] + [f"{f}{i}" for f in ("Thumb",) for i in ("1", "2", "3", "3_pad")] + \
        [f"{f}{i}" for f in ("Index", "Middle", "Ring", "Pinky") for i in ("1", "2", "3", "4_pad")]
    for nm in names:
        try:
            p = np.asarray(k.body_pose(S + nm).p, float)
        except Exception:
            continue
        out[nm] = np.asarray(pose.R, float) @ (W.R.T @ (p - W.p)) + np.asarray(pose.p, float)
    for f, p in zip(("thumb", "index", "middle", "ring", "little"), k.fingertips(side)):
        out["tip_" + f] = np.asarray(pose.R, float) @ (W.R.T @ (np.asarray(p, float) - W.p)) + np.asarray(pose.p, float)
    k.sync(ctx.obs["mj_qpos"])
    return out
