"""Banana geometry for a given cup_len (total length kept), strip FK, logged L pinch rel poses."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# (no external path; logged_rel is unused by the plan)
from hoigenbench.sim.objects import a10_banana as AB  # noqa: E402

OFF = str(Path(__file__).resolve().parent / "official")
TOT = 0.025 + 2 * 0.072


def params(cup_len):
    p = dict(AB.BANANA); p["cup_len"] = cup_len; p["seg_len"] = (TOT - cup_len) / 2
    return p, AB.geometry(p)


def rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def upper_frame(G, cdeg, thL, thU, tab_len=0.008):
    """(p, R) in the cup frame of the upper strip's TIP frame: origin = the strip tip on the mid-thickness line
    (x_t + tab_len/2), axes = cup axes rotated with the strip (closed: x along the banana axis, er outward)."""
    er = AB._er(cdeg); ax = np.array([0, 0, G["z_ax"]])
    axis = np.cross([1.0, 0, 0], er)
    hL = np.array([G["x_c"], 0, 0]) + G["r_v"] * er + ax
    hU0 = np.array([G["x_m"], 0, 0]) + G["r_v"] * er + ax
    tip0 = np.array([G["x_t"] + tab_len / 2, 0, 0]) + G["a_mid"] * er + ax
    RL, RU = rot(axis, thL), rot(axis, thU)
    hU = hL + RL @ (hU0 - hL)
    p = hU + RL @ RU @ (tip0 - hU0)
    return p, RL @ RU


def logged_rel(t, k, cup_len_old=0.025):
    """L wrist pose in flap k's upper tip frame at time t of the official run (old geometry)."""
    from mock import Ctx
    import numpy as np
    d = np.load(f"{OFF}/log.npz")
    i = int(np.argmin(np.abs(d["t"] - t)))
    c = Ctx(OFF, float(d["t"][i])); c.kin.sync(c.obs["mj_qpos"]); W = c.kin.wrist("L")
    o = c.scene.obj("banana"); P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    _, G = params(cup_len_old)
    p, Rl = upper_frame(G, AB.FLAPS[k], float(d[f"extra/banana_{k}L_x"][i]), float(d[f"extra/banana_{k}U_x"][i]))
    pw, Rw = P + R @ p, R @ Rl
    return Rw.T @ (np.asarray(W.p) - pw), Rw.T @ np.asarray(W.R), (float(d[f"extra/banana_{k}L_x"][i]), float(d[f"extra/banana_{k}U_x"][i]))
