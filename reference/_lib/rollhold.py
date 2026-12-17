"""rollhold (2026-12-07): thumb-around power grip on a BOX stick handle (pan / pot handle), opt-in, new module.
BoxFist = toolfist.ToolFist for a box handle geom whose LONG axis is the geom's local x (toolfist reads capsules along z).
Nothing in toolfist.py is changed; every ToolFist method (X, close, thumb_to, pre_shape, squeeze, wrist_for, measure) works
on the box through mj_geomDistance. radius = the half thickness along the palm face normal, half = the half length.
Status: plan-time + sim bench on dry_pot_towel's rested pan."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from _lib import finehand as FH
from _lib.toolfist import SN, ToolFist, unit


class BoxFist(ToolFist):
    def __init__(self, ctx, side, obj, handle, *, toward="obj", palm_axis=2, extra=(), gamma=0.0, rho=0.0,
                 pc=(0.080, 0.010), station=0.0):
        """toward: 'obj' = the working end is the end nearest the object's frame origin (pan body), 'free' = the free end.
        palm_axis: the box local axis (+-1 or +-2; the sign picks the face) whose face the palm lies on (2 = the top face of a flat handle)."""
        self.ctx, self.side, self.obj, self.k = ctx, side, obj, ctx.kin
        m = self.m = self.k.m
        self.d = self.k.d
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.hg = gid(handle)
        self.tool_geoms = [self.hg] + [gid(n) for n in extra]
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[self.hg])
        Rg = Rg.reshape(3, 3)
        self.hc = np.asarray(m.geom_pos[self.hg], float).copy()
        ax = Rg[:, 0] * (1.0 if float(Rg[:, 0] @ self.hc) < 0 else -1.0)   # unit axis toward the body origin
        self.tip = unit(ax if toward == "obj" else -ax)
        pa = abs(int(palm_axis))
        self.palm_face = unit(Rg[:, pa] * (1.0 if palm_axis > 0 else -1.0))
        sz = m.geom_size[self.hg]
        self.radius, self.half = float(sz[pa]), float(sz[0])
        self.gamma, self.rho, self.pc, self.station = float(gamma), float(rho), tuple(pc), float(station)
        S = SN[side]
        self.geoms = {}
        for b in range(m.nbody):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bn.startswith(S + "Hand"):
                self.geoms[bn[len(S) + 4:] or "palm"] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        self._ft = np.zeros(6)
        self.names = FH.hand_names(ctx.info, side)
        jr = lambda n: m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.rng = {n: np.degrees(jr(n)) for n in self.names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0}
        self.F, self.U = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]) * (1.0 if side == "R" else -1.0)
        self.P = np.cross(self.F, self.U) * (1.0 if side == "R" else -1.0)
        if side == "L":   # measured: the L wrist frame has the fingers along +x, the little finger +y, the palm -z
            self.F, self.U, self.P = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
        self.q_open = {n: 0.0 for n in self.names}
        self.q_open.update({f"{side}_thumb_cmc_abd": math.radians(40), f"{side}_thumb_cmc_opp": math.radians(10)})


def contact_report(tf, q, X):
    """Per hand part: gap (mm) to the handle at hand q, tool pose X (wrist frame)."""
    tf.place(q, X)
    return {p: round(tf.dist([p]) * 1e3, 1) for p in tf.geoms if tf.geoms[p]}
