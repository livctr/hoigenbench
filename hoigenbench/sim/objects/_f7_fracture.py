"""Shared stress-driven fracture law for the cutting tasks (2026-11-21).

The rule (2026-11-21): cutting is allowed as a stress-driven fracture model: material
separates only where the blade's contact pressure exceeds a sourced material strength, with no pre-cut pieces and no
weld released by a timer or a script. This module is the ONE mechanism every cutting task uses.

**Model: a bonded lattice (the bonded-particle model of Potyondy & Cundall 2004, lumped).** A cuttable object is a
lattice of rigid cells in ONE kinematic tree. Two neighbouring cells share an *interface*: the child cell hangs on the
parent by its own joints (three slides + a ball: all six relative freedoms), and the interface carries a grid of
*ligaments* (material points of area A_j) that bond the two faces. While a ligament is intact it is a linear spring
of stiffness kappa * A_j between the two faces (isotropic, tension = compression = shear). There is no weld, no
equality and no actuator: the bond is the sum of its ligament springs, applied on the interface's own joints.

**Fracture criterion (the only way a ligament fails).** Every ligament has a *fiber*: a thin hidden capsule fixed
to the parent cell that bridges the interface at the ligament point and collides ONLY with declared blade geoms. A
blade can reach a fiber only edge-first, by wedging the two cells apart against the bond, and it cannot pass an intact
fiber. Each physics step, for every fiber j:
  1. F_j = the blade's contact force on the fiber, projected on the blade's cutting direction (spine -> edge; a spine
     or a side gives <= 0 and never counts), low-passed over TAU_F (10 ms; a one-step solver spike is not a pressure);
  2. p_j = F_j / (w_e * delta): the blade's contact pressure on that ligament, with w_e the blade's declared edge
     width (its sharpness) and delta the ligament pitch (the length of edge that the ligament carries);
  3. the ligament fails iff p_j > sigma_j, its material's SOURCED strength (skin or flesh). Its fiber then stops
     colliding (the material there is cut) and its spring is gone; it never heals.
  Nothing else breaks a ligament: no timer, no script, no hand force, no stretch. The blade, not the author, picks
  the interface (the cut site), and the crack front is wherever the edge has out-pressed the strength.
When the last ligament of an interface has failed the two sides are separate bodies in every physical sense (six free
relative freedoms, no force between them but contact).

**How the bond acts (the RemoteHook / BreakawayHook pattern).** The six joints carry an MJCF stiffness; FractureHook
moves their spring references each step so that the passive spring force equals the summed ligament force (slides:
ref = q + Q / k; ball: ref = q * exp(tau / k)). It reads only its own joints and the blade contacts, and writes only
its own joints' spring references, a failed fiber's collision bits (-> 0: that material is cut) and, at full
separation, the interface joints' numerical armature / damping (-> 0).

**Numerics (chosen, labelled).** The springs are explicit, so each interface's joints carry armature K / OMEGA_MAX^2
(as _a5_breakaway) and damping 2 ZETA sqrt(K a); both are numerical regularisers of the BOND and are removed when the
bond is gone. kappa is chosen far below the tissue's real stiffness (rigid cells cannot deform locally around a blade,
so the bond's compliance stands in for it); it never enters the fracture criterion.

**Logged (Hook.extra):** extra/<o>_cut_intact (fraction of all ligaments intact), extra/<o>_cut_sep (number of
separated interfaces), extra/<o>_cut_p (the largest blade pressure this frame, Pa), extra/<o>_cut_F (its force, N),
extra/<o>_cut_if<k> (intact fraction of interface k).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .base import Hook

OMEGA_MAX = 300.0     # rad/s, chosen: explicit-spring stability margin (2 / dt = 1000 rad/s at dt 2 ms), as _a5_breakaway
ZETA = 0.5            # chosen: bond damping ratio (numerical)
TAU_F = 0.010         # s, chosen: low-pass of the blade force (a solver spike of one step is not a pressure)
K_REF = 100.0         # the joints' MJCF stiffness (any value > 0: the hook sets the force through the reference)
ARM_FREE = 1e-7       # armature left on a separated interface (not 0: keeps the mass matrix well conditioned)


@dataclass
class Interface:
    """One bonded interface between two cells. Frames: the parent cell's body frame (= the child's at rest)."""
    key: str
    parent: str                       # MuJoCo body names
    child: str
    slides: Sequence[str]             # three slide joints (x, y, z of the parent frame) of the child
    ball: str                         # the child's ball joint (anchor = `anchor`)
    anchor: Sequence[float]           # interface centre (parent frame)
    normal_axis: int                  # the parent-frame axis normal to the interface plane (0 = x)
    pts: np.ndarray                   # (n, 3) ligament points (parent frame)
    area: np.ndarray                  # (n,) m^2
    sigma: np.ndarray                 # (n,) Pa
    fibers: Sequence[str] = ()        # (n,) geom names: one hidden fiber per ligament, bridging the interface


@dataclass
class Blade:
    """A declared blade: geoms that belong to it, its edge line and cutting direction in the frame of `body`."""
    body: str
    geoms: Sequence[str]
    p0: Sequence[float]
    p1: Sequence[float]
    cut_dir: Sequence[float]          # unit, spine -> edge
    edge_width: float                 # m: the edge's bearing width (sharpness)
    refs: list[str] = field(default_factory=list)


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _exp_quat(v):
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
    s = math.sin(0.5 * a) / a
    return np.array([math.cos(0.5 * a), s * v[0], s * v[1], s * v[2]])


def bond_stiffness(area: np.ndarray, pts: np.ndarray, anchor, kappa: float) -> tuple[float, float]:
    """(K translational N/m, K rotational N m/rad, the largest axis) of a fully intact interface."""
    k = kappa * np.asarray(area, float)
    r = np.asarray(pts, float) - np.asarray(anchor, float)
    K = float(k.sum())
    M2 = (k[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0)
    Kr = float(np.trace(M2))           # >= every principal rotational stiffness (tr M2 - eigenvalue)
    return K, Kr


def pressure(F_cut: float, edge_width: float, L: float, delta: float) -> float:
    """The blade's contact pressure (Pa): F / (w_e * max(L, delta)). Pure (rigs and tests use it)."""
    return max(float(F_cut), 0.0) / (float(edge_width) * max(float(L), float(delta)))


class FractureHook(Hook):
    """Applies the ligament bonds of `interfaces` on their own joints and fails ligaments by the blade-pressure
    criterion. kappa: bond stiffness per area (N/m^3, chosen); delta: process zone (m, = the ligament pitch)."""

    def __init__(self, obj: str, interfaces: Sequence[Interface], blades: Sequence[Blade], *, kappa: float,
                 delta: float):
        self.obj, self.ifs, self.blades = obj, list(interfaces), list(blades)
        self.kappa, self.delta = float(kappa), float(delta)
        self.intact = [np.ones(len(i.area), bool) for i in self.ifs]
        self.sep = [False] * len(self.ifs)
        self.p_max = 0.0
        self.F_max = 0.0
        self.p_frame = 0.0
        self.F_frame = 0.0
        self.n_failed = 0

    # ---- set-up ------------------------------------------------------------------------------------------------------
    def bind(self, model, data) -> None:
        import mujoco
        self.mj = mujoco
        m = model
        self.I = []
        for it in self.ifs:
            sl = [m.joint(j).id for j in it.slides]
            b = m.joint(it.ball).id
            d = dict(pb=m.body(it.parent).id, cb=m.body(it.child).id,
                     sq=[int(m.jnt_qposadr[j]) for j in sl], sd=[int(m.jnt_dofadr[j]) for j in sl],
                     bq=int(m.jnt_qposadr[b]), bd=int(m.jnt_dofadr[b]),
                     r=np.asarray(it.pts, float) - np.asarray(it.anchor, float),
                     k=self.kappa * np.asarray(it.area, float),
                     ks=[float(m.jnt_stiffness[j]) for j in sl], kb=float(m.jnt_stiffness[b]))
            d["dofs"] = d["sd"] + [d["bd"], d["bd"] + 1, d["bd"] + 2]
            d["arm0"] = [float(m.dof_armature[i]) for i in d["dofs"]]
            d["damp0"] = [float(m.dof_damping[i]) for i in d["dofs"]]
            self.I.append(d)
        self.B = []
        for bl in self.blades:
            self.B.append(dict(body=m.body(bl.body).id, geoms=np.array([m.geom(g).id for g in bl.geoms], int),
                               p0=np.asarray(bl.p0, float), p1=np.asarray(bl.p1, float),
                               c=np.asarray(bl.cut_dir, float) / np.linalg.norm(bl.cut_dir), w=float(bl.edge_width)))
        self.dt = float(m.opt.timestep)
        # fibers: one hidden capsule per ligament, bridging the interface (the material the edge bears on)
        fg, fif, sg = [], [], []
        for k, it in enumerate(self.ifs):
            for i, g in enumerate(it.fibers):
                fg.append(m.geom(g).id)
                fif.append((k, i))
                sg.append(float(it.sigma[i]))
        self.fib_geom, self.fib_if, self.sigma = np.asarray(fg, int), fif, np.asarray(sg, float)
        self.nf = len(fg)
        self.g_lo, self.g_hi = (int(self.fib_geom.min()), int(self.fib_geom.max()) + 1) if self.nf else (0, 1)
        self.is_fiber = np.zeros(self.g_hi - self.g_lo, bool)
        self.fib_index = np.zeros(self.g_hi - self.g_lo, int)
        if self.nf:
            self.is_fiber[self.fib_geom - self.g_lo] = True
            self.fib_index[self.fib_geom - self.g_lo] = np.arange(self.nf)
        self.fib_bits = [(int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in self.fib_geom]
        self.blade_of = {int(g): bi for bi, b in enumerate(self.B) for g in b["geoms"]}
        self.w_ref = self.B[0]["w"] if self.B else 1.0
        self.Ff = np.zeros(self.nf)
        self.p = np.zeros(self.nf)
        self.alive = np.ones(self.nf, bool)
        self._sums()

    def _sums(self) -> None:
        for d, ok in zip(self.I, self.intact):
            k = d["k"] * ok
            r = d["r"]
            d["K"] = float(k.sum())
            d["S1"] = (k[:, None] * r).sum(0)
            d["M2"] = (k[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0)

    # ---- the bond ----------------------------------------------------------------------------------------------------
    def _apply(self, model, data) -> None:
        qpos, qs = data.qpos, model.qpos_spring
        for i, d in enumerate(self.I):
            sq, bq = d["sq"], d["bq"]
            if self.sep[i]:
                for a in sq:
                    qs[a] = qpos[a]
                qs[bq:bq + 4] = qpos[bq:bq + 4]
                continue
            t = np.array([qpos[sq[0]], qpos[sq[1]], qpos[sq[2]]])
            q = np.array(qpos[bq:bq + 4])
            R = _quat_to_mat(q)
            S1, M2, K = d["S1"], d["M2"], d["K"]
            # f_j = -k_j (t + R r_j - r_j);  Q = sum f_j;  tau_local = sum r_j x (R^T f_j)
            Q = -(K * t + R @ S1 - S1)
            A = R.T @ M2                                   # sum k_j r_j x (R^T r_j) = eps_abc (R^T M2)_cb
            cr = np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
            tau = -np.cross(S1, R.T @ t) + cr
            for a, Qa, ks in zip(sq, Q, d["ks"]):
                qs[a] = qpos[a] + Qa / ks
            qs[bq:bq + 4] = _quat_mul(q, _exp_quat(tau / d["kb"]))

    # ---- the fracture criterion ----------------------------------------------------------------------------------------
    def _fiber_forces(self, model, data) -> np.ndarray:
        """(n_fibers,) per ligament: the blade's contact force on its fiber along the blade's cutting direction (N),
        divided by that blade's edge width (N/m): summed over blades."""
        mj = self.mj
        F = np.zeros(self.nf)
        n = data.ncon
        if n == 0:
            return F
        geom = data.contact.geom[:n]
        g1, g2 = geom[:, 0], geom[:, 1]
        f1 = (g1 >= self.g_lo) & (g1 < self.g_hi) & self.is_fiber[np.clip(g1 - self.g_lo, 0, self.g_hi - self.g_lo - 1)]
        f2 = (g2 >= self.g_lo) & (g2 < self.g_hi) & self.is_fiber[np.clip(g2 - self.g_lo, 0, self.g_hi - self.g_lo - 1)]
        idx = np.flatnonzero(f1 | f2)
        if not idx.size:
            return F
        f6 = np.zeros(6)
        for ci in idx:
            a, b = int(g1[ci]), int(g2[ci])
            fib, other, sgn = (b, a, 1.0) if f2[ci] else (a, b, -1.0)
            bl = self.blade_of.get(other)
            if bl is None:
                continue
            B = self.B[bl]
            con = data.contact[ci]
            mj.mj_contactForce(model, data, int(ci), f6)
            c_w = data.xmat[B["body"]].reshape(3, 3) @ B["c"]
            fc = sgn * f6[0] * float(con.frame[:3] @ c_w)        # force on the fiber along the cutting direction
            if fc > 0.0:
                F[self.fib_index[fib - self.g_lo]] += fc / B["w"]
        return F

    def _fracture(self, model, data) -> None:
        F = self._fiber_forces(model, data)
        a = self.dt / (TAU_F + self.dt)
        self.Ff += a * (F - self.Ff)
        self.p = self.Ff / self.delta                             # Pa: F / (w_e * ligament pitch)
        pm = float(self.p.max()) if self.nf else 0.0
        if pm > self.p_frame:
            j = int(self.p.argmax())
            self.p_frame, self.F_frame = pm, float(self.Ff[j] * self.w_ref)
        fail = self.alive & (self.p > self.sigma)
        if not fail.any():
            return
        for j in np.flatnonzero(fail):
            k, i = self.fib_if[j]
            self.intact[k][i] = False
            self.alive[j] = False
            g = int(self.fib_geom[j])
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
            self.n_failed += 1
            if not self.intact[k].any():
                self._separate(model, k)
        self._sums()

    def _separate(self, model, k: int) -> None:
        self.sep[k] = True
        for i in self.I[k]["dofs"]:
            model.dof_armature[i] = ARM_FREE
            model.dof_damping[i] = 0.0

    # ---- Hook interface ----------------------------------------------------------------------------------------------
    def reset(self, model, data) -> None:
        self.intact = [np.ones(len(i.area), bool) for i in self.ifs]
        self.sep = [False] * len(self.ifs)
        self.Ff[:] = 0.0
        self.alive[:] = True
        self.n_failed = 0
        for g, (ct, ca) in zip(self.fib_geom, self.fib_bits):
            model.geom_contype[g], model.geom_conaffinity[g] = ct, ca
        for d in self.I:
            for i, a, c in zip(d["dofs"], d["arm0"], d["damp0"]):
                model.dof_armature[i], model.dof_damping[i] = a, c
        self._sums()
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._fracture(model, data)
        self._apply(model, data)

    def extra(self, model, data) -> dict[str, Any]:
        n = sum(len(o) for o in self.intact)
        out = {f"{self.obj}_cut_intact": float(sum(int(o.sum()) for o in self.intact)) / max(n, 1),
               f"{self.obj}_cut_sep": float(sum(self.sep)),
               f"{self.obj}_cut_p": float(self.p_frame), f"{self.obj}_cut_F": float(self.F_frame)}
        for k, o in enumerate(self.intact):
            out[f"{self.obj}_cut_if{k}"] = float(o.mean())
        self.p_max, self.F_max = max(self.p_max, self.p_frame), max(self.F_max, self.F_frame)
        self.p_frame = self.F_frame = 0.0
        return out

    def get_state(self, model, data) -> dict[str, Any]:
        return {"intact": [o.astype(int).tolist() for o in self.intact], "sep": [bool(s) for s in self.sep],
                "Ff": self.Ff.tolist()}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        if state.get("intact") is not None:
            self.intact = [np.asarray(o, bool) for o in state["intact"]]
            self.sep = [bool(s) for s in state["sep"]]
            self.Ff = np.asarray(state["Ff"], float)
            self.alive = np.concatenate([o for o in self.intact]) if self.nf else self.alive
            for g, ok, (ct, ca) in zip(self.fib_geom, self.alive, self.fib_bits):
                model.geom_contype[g], model.geom_conaffinity[g] = (ct, ca) if ok else (0, 0)
            for k, d in enumerate(self.I):
                for i, a, c in zip(d["dofs"], d["arm0"], d["damp0"]):
                    model.dof_armature[i], model.dof_damping[i] = (ARM_FREE, 0.0) if self.sep[k] else (a, c)
        self._sums()
        self._apply(model, data)
