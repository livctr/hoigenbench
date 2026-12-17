"""Batched rollouts of a HandRig: W worlds stepped together, the bench's hooks every physics step.

    B = WarpBatch(rig, nworld)          # GPU: MuJoCo Warp (needs warp + mujoco_warp; noslip is not implemented there)
    B = CpuBatch(rig, nworld)           # CPU: MuJoCo with the same hooks, the env's order (the fidelity reference)
    B.reset(qpos)                       # (W, nq)
    B.tick(ctrl, grip, nsub)            # ctrl (W, nu), grip efforts (W, 10) in GRIP_CHANNELS order, nsub physics steps
    s = B.state()                       # numpy: qpos, qvel, obj_pos, obj_quat, hand_pos, hand_mat, seg_N (W, 6) hand-object
                                        # normal force per segment (palm, thumb, index, middle, ring, little), obj_support_N,
                                        # hand_table_N

Physics order per step (hoigenbench.sim.env.physics_step): dynamic pads' friction / ring from qpos -> step1 -> caps
(angle x speed x grip) and passive end-range torques -> step2. The GPU path runs the same order with Warp kernels
(mjw.step1 / mjw.step2) and captures one control tick in a CUDA graph.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .hooks import RigHooks

SEGMENTS = ("palm", "thumb", "index", "middle", "ring", "little")
SEG_KEYS = {"Thumb": 1, "Index": 2, "Middle": 3, "Ring": 4, "Pinky": 5}
OBJ_CLASS, TABLE_CLASS = 10, 20


def geom_classes(rig) -> np.ndarray:
    """Per geom: 0..5 hand segment, 10 the object, 20 the table, -1 other."""
    m = rig.model
    hand = "RightHand" if rig.side == "R" else "LeftHand"
    out = np.full(m.ngeom, -1, np.int32)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        # the body or its ancestors up to the hand
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        root = b
        while root > 0 and m.body_parentid[root] != 0 and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root) != rig.obj:
            root = m.body_parentid[root]
        if name.startswith(hand):
            rest = name[len(hand):]
            out[g] = 0
            for k, v in SEG_KEYS.items():
                if rest.startswith(k):
                    out[g] = v
        elif name == rig.obj:
            out[g] = OBJ_CLASS
        elif name == "table":
            out[g] = TABLE_CLASS
    return out


class _Base:
    def __init__(self, rig, nworld: int):
        self.rig, self.W = rig, int(nworld)
        self.H = RigHooks(rig)
        self.gcls = geom_classes(rig)
        self.mass = float(rig.model.body_subtreemass[rig.obj_body])

    def caps(self, grip: np.ndarray):
        return self.H.base_caps(grip)


class CpuBatch(_Base):
    """W independent CPU MjData (sequential): the reference for fidelity checks, not for throughput."""

    def __init__(self, rig, nworld: int = 1, noslip: bool = True):
        super().__init__(rig, nworld)
        self.models = []
        for _ in range(self.W):
            m = _copy_model(rig.model)
            if not noslip:
                m.opt.noslip_iterations = 0
            self.models.append(m)
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.lob = self.hib = None

    def reset(self, qpos: np.ndarray, ctrl: np.ndarray | None = None):
        for w, (m, d) in enumerate(zip(self.models, self.datas)):
            mujoco.mj_resetData(m, d)
            d.qpos[:] = qpos[w]
            if ctrl is not None:
                d.ctrl[:] = ctrl[w]
            mujoco.mj_forward(m, d)

    def tick(self, ctrl: np.ndarray, grip: np.ndarray, nsub: int):
        lob, hib = self.caps(grip)
        for w, (m, d) in enumerate(zip(self.models, self.datas)):
            d.ctrl[:] = ctrl[w]
            self.H.step_cpu(m, d, lob[w:w + 1], hib[w:w + 1], n=nsub)

    def state(self) -> dict:
        r = self.rig
        W = self.W
        out = {k: [] for k in ("qpos", "qvel", "obj_pos", "obj_quat", "hand_pos", "hand_mat")}
        seg = np.zeros((W, 8))
        for w, (m, d) in enumerate(zip(self.models, self.datas)):
            out["qpos"].append(d.qpos.copy())
            out["qvel"].append(d.qvel.copy())
            out["obj_pos"].append(d.xpos[r.obj_body].copy())
            out["obj_quat"].append(d.xquat[r.obj_body].copy())
            out["hand_pos"].append(d.xpos[r.hand_body].copy())
            out["hand_mat"].append(d.xmat[r.hand_body].reshape(3, 3).copy())
            for i in range(d.ncon):
                c = d.contact[i]
                if c.efc_address < 0:
                    continue
                f = float(d.efc_force[c.efc_address])
                _acc(seg[w], self.gcls[c.geom1], self.gcls[c.geom2], f)
        s = {k: np.array(v) for k, v in out.items()}
        s["seg_N"], s["obj_support_N"], s["hand_table_N"] = seg[:, :6], seg[:, 6], seg[:, 7]
        return s


def _acc(row, c1, c2, f):
    if c1 == OBJ_CLASS and 0 <= c2 < 6:
        row[c2] += f
    elif c2 == OBJ_CLASS and 0 <= c1 < 6:
        row[c1] += f
    elif (c1 == OBJ_CLASS and c2 == TABLE_CLASS) or (c2 == OBJ_CLASS and c1 == TABLE_CLASS):
        row[6] += f
    elif (0 <= c1 < 6 and c2 == TABLE_CLASS) or (0 <= c2 < 6 and c1 == TABLE_CLASS):
        row[7] += f


def _copy_model(m):
    import copy
    return copy.deepcopy(m)


# ---------------------------------------------------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------------------------------------------------
_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import warp as wp

    @wp.func
    def impedance(x: float, dmin: float, dmax: float, mid: float, power: float) -> float:
        x = wp.clamp(x, 0.0, 1.0)
        y = x
        if power != 1.0:
            if x <= mid:
                y = wp.pow(x, power) / wp.pow(mid, power - 1.0)
            else:
                y = 1.0 - wp.pow(1.0 - x, power) / wp.pow(1.0 - mid, power - 1.0)
        return dmin + y * (dmax - dmin)

    @wp.kernel
    def k_pads(qpos: wp.array2d(dtype=float), qadr: wp.array(dtype=int), pk: wp.array(dtype=float),
               margin: wp.array(dtype=float), plo: wp.array(dtype=float), pK: wp.array(dtype=float),
               pw: wp.array(dtype=float), si: wp.array2d(dtype=float), law: wp.array(dtype=float),
               pg: wp.array2d(dtype=int), dirs: wp.array3d(dtype=float), npt: int, spread: int,
               geom_friction: wp.array2d(dtype=wp.vec3), geom_pos: wp.array2d(dtype=wp.vec3)):
        w, p = wp.tid()
        q = qpos[w, qadr[p]]
        c = wp.max(-q, 0.0)
        r = margin[p] - (q - plo[p])
        lim = float(0.0)
        if r > 0.0:
            imp = impedance(r / wp.max(si[p, 2], 1e-12), si[p, 0], si[p, 1], si[p, 3], si[p, 4])
            lim = pK[p] * imp * imp * r / ((1.0 - imp) * pw[p])
        F = wp.max(pk[p] * c + lim, 0.0)
        # law: mu_1, mu_exp, mu_lo, mu_hi, area_1, area_exp, area_f_lo, area_f_hi, torsion_c, ring_k, spread
        mu = wp.clamp(law[0] * wp.pow(wp.max(F, 1e-3), law[1]), law[2], law[3])
        a = wp.sqrt(law[4] * wp.pow(wp.clamp(F, law[6], law[7]), law[5]) / 3.141592653589793)
        mt = law[8] * mu * a / wp.sqrt(float(npt))
        R = law[9] * a
        for k in range(npt):
            g = pg[p, k]
            fr = geom_friction[w, g]
            geom_friction[w, g] = wp.vec3(mu, mt, fr[2])
            if spread != 0:
                gp = geom_pos[w, g]
                geom_pos[w, g] = wp.vec3(R * dirs[p, k, 0], R * dirs[p, k, 1], gp[2])

    @wp.kernel
    def k_caps(alen: wp.array2d(dtype=float), avel: wp.array2d(dtype=float), act: wp.array(dtype=int),
               jid: wp.array(dtype=int), lob: wp.array2d(dtype=float), hib: wp.array2d(dtype=float),
               P: wp.array2d(dtype=float), fv_min: float, ecc_half: float,
               forcerange: wp.array2d(dtype=wp.vec2), jfr: wp.array2d(dtype=wp.vec2)):
        w, i = wp.tid()
        a = act[i]
        L = alen[w, a]
        v = avel[w, a]
        # P columns: c2p c3p flp c2n c3n fln bp cp bn cn ecc
        fhi = wp.clamp(wp.cos(P[i, 0] * (L - P[i, 1])), P[i, 2], 1.0)
        flo = wp.clamp(wp.cos(P[i, 3] * (L - P[i, 4])), P[i, 5], 1.0)
        vp = wp.max(v, 0.0)
        vn = wp.max(-v, 0.0)
        fhi = fhi * wp.max((1.0 + P[i, 6] * vp) / (1.0 + P[i, 7] * vp), fv_min)
        fhi = fhi * (1.0 + P[i, 10] * vn / (vn + ecc_half))
        flo = flo * wp.max((1.0 + P[i, 8] * vn) / (1.0 + P[i, 9] * vn), fv_min)
        flo = flo * (1.0 + P[i, 10] * vp / (vp + ecc_half))
        lo = lob[w, i] * flo
        hi = hib[w, i] * fhi
        forcerange[w, a] = wp.vec2(lo, hi)
        j = jid[i]
        if j >= 0:
            jfr[w, j] = wp.vec2(lo, hi)

    @wp.kernel
    def k_passive(qpos: wp.array2d(dtype=float), qadr: wp.array2d(dtype=int), dadr: wp.array2d(dtype=int),
                  C: wp.array2d(dtype=float), Wt: wp.array2d(dtype=float), T: wp.array2d(dtype=float),
                  nq: int, nv: int, qfrc: wp.array2d(dtype=float)):
        w, t = wp.tid()
        x = float(0.0)
        for k in range(3):
            qa = qadr[t, k]
            if qa < nq:
                x += C[t, k] * qpos[w, qa]
        # T columns: A beta x0 s zmax lin eA
        z = T[t, 1] * T[t, 3] * (x - T[t, 2])
        mom = float(0.0)
        if z > T[t, 4]:
            mom = T[t, 6] * (1.0 + T[t, 5] * (z - T[t, 4]))
        else:
            mom = T[t, 0] * wp.exp(z)
        for k in range(3):
            da = dadr[t, k]
            if da < nv:
                wp.atomic_add(qfrc, w, da, Wt[t, k] * mom)

    @wp.kernel
    def k_contacts(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
                   efc_address: wp.array2d(dtype=int), efc_force: wp.array2d(dtype=float),
                   gcls: wp.array(dtype=int), out: wp.array2d(dtype=float)):
        c = wp.tid()
        if c >= nacon[0]:
            return
        adr = efc_address[c, 0]
        if adr < 0:
            return
        w = worldid[c]
        f = efc_force[w, adr]
        c1 = gcls[geom[c][0]]
        c2 = gcls[geom[c][1]]
        if c1 == 10 and c2 >= 0 and c2 < 6:
            wp.atomic_add(out, w, c2, f)
        elif c2 == 10 and c1 >= 0 and c1 < 6:
            wp.atomic_add(out, w, c1, f)
        elif (c1 == 10 and c2 == 20) or (c2 == 10 and c1 == 20):
            wp.atomic_add(out, w, 6, f)
        elif (c1 >= 0 and c1 < 6 and c2 == 20) or (c2 >= 0 and c2 < 6 and c1 == 20):
            wp.atomic_add(out, w, 7, f)

    @wp.kernel
    def k_rootgc(dofs: wp.array(dtype=int), qfrc_gravcomp: wp.array2d(dtype=float),
                 qfrc_applied: wp.array2d(dtype=float)):
        w, i = wp.tid()
        d = dofs[i]
        qfrc_applied[w, d] = -qfrc_gravcomp[w, d]

    _KERNELS = dict(pads=k_pads, caps=k_caps, passive=k_passive, contacts=k_contacts, rootgc=k_rootgc)
    return _KERNELS


class WarpBatch(_Base):
    def __init__(self, rig, nworld: int, nconmax: int = 96, njmax: int = 600, solver: str | None = None,
                 iterations: int | None = None, graph: bool = True, root_dofs=None):
        import warp as wp
        import mujoco_warp as mjw
        super().__init__(rig, nworld)
        self.wp, self.mjw = wp, mjw
        m = _copy_model(rig.model)
        self.noslip_dropped = int(m.opt.noslip_iterations)
        m.opt.noslip_iterations = 0                     # MuJoCo Warp 3.14: noslip not implemented
        if solver == "newton":
            m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        if iterations:
            m.opt.iterations = int(iterations)
        self.m = m
        W = self.W
        self.mw = mjw.put_model(m, batch_sizes={"geom_friction": W, "geom_pos": W, "actuator_forcerange": W,
                                                "jnt_actfrcrange": W})
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.dw = mjw.put_data(m, d, nworld=W, nconmax=nconmax, njmax=njmax)
        H = self.H
        f = lambda a, dt=float: wp.array(np.ascontiguousarray(a), dtype=dt)
        self.p_qadr, self.p_k, self.p_margin = f(H.pad_qadr, int), f(H.pad_k), f(H.pad_margin)
        self.p_lo, self.p_K, self.p_w = f(H.pad_lo), f(H.pad_K), f(H.pad_w)
        self.p_si = wp.array(np.ascontiguousarray(H.pad_si), dtype=float)
        from hoigenbench.sim.pads import RUNTIME_LAW
        self.p_law = f(np.array([H.L[k] for k in RUNTIME_LAW]))
        self.p_g = wp.array(H.pad_g.astype(np.int32), dtype=int)
        self.p_dirs = wp.array(np.ascontiguousarray(H.pad_dirs), dtype=float)
        C = H.cols
        self.c_act = f(H.cap_act.astype(np.int32), int)
        self.c_jid = f(H.cap_jid.astype(np.int32), int)
        self.c_P = wp.array(np.stack([C[k] for k in ("c2p", "c3p", "flp", "c2n", "c3n", "fln", "bp", "cp", "bn", "cn",
                                                      "ecc")], axis=1), dtype=float)
        ncap = len(H.cap_act)
        self.lob = wp.zeros((W, ncap), dtype=float)
        self.hib = wp.zeros((W, ncap), dtype=float)
        if H.plim_ok:
            K = H.pl_qadr.shape[1]
            qa = np.full((len(H.pl_A), 3), m.nq, np.int32)
            da = np.full((len(H.pl_A), 3), m.nv, np.int32)
            Cc = np.zeros((len(H.pl_A), 3))
            Wt = np.zeros((len(H.pl_A), 3))
            qa[:, :K], da[:, :K], Cc[:, :K], Wt[:, :K] = H.pl_qadr, H.pl_dadr, H.pl_C, H.pl_W
            self.l_qadr, self.l_dadr = wp.array(qa, dtype=int), wp.array(da, dtype=int)
            self.l_C, self.l_W = wp.array(Cc, dtype=float), wp.array(Wt, dtype=float)
            self.l_T = wp.array(np.stack([H.pl_A, H.pl_beta, H.pl_x0, H.pl_s, H.pl_zmax, H.pl_lin, H.pl_eA], 1),
                                dtype=float)
            self.nterm = len(H.pl_A)
        self.gcls_w = wp.array(self.gcls.astype(np.int32), dtype=int)
        self.seg = wp.zeros((W, 8), dtype=float)
        self.K = _kernels()
        # the full body's free root: cancel the links' gravity compensation on it (body.cancel_root_gravcomp)
        self.root_dofs = None if root_dofs is None else wp.array(np.asarray(root_dofs, np.int32), dtype=int)
        self.use_graph = graph
        self.graphs: dict[int, object] = {}
        self._substep()                                  # compile every kernel once (reset() restores the state)
        self._contacts()
        wp.synchronize()

    def _substep(self):
        wp, mjw, K, H = self.wp, self.mjw, self.K, self.H
        mw, dw, W = self.mw, self.dw, self.W
        if H.pads_ok:
            wp.launch(K["pads"], dim=(W, len(H.pad_names)),
                      inputs=[dw.qpos, self.p_qadr, self.p_k, self.p_margin, self.p_lo, self.p_K, self.p_w, self.p_si,
                              self.p_law, self.p_g, self.p_dirs, H.npt, int(H.spread), mw.geom_friction, mw.geom_pos])
        mjw.step1(mw, dw)
        if self.root_dofs is not None:
            wp.launch(K["rootgc"], dim=(W, self.root_dofs.shape[0]), inputs=[self.root_dofs, dw.qfrc_gravcomp,
                                                                           dw.qfrc_applied])
        wp.launch(K["caps"], dim=(W, len(H.cap_act)),
                  inputs=[dw.actuator_length, dw.actuator_velocity, self.c_act, self.c_jid, self.lob, self.hib,
                          self.c_P, float(H.FV_MIN), float(H.ECC_HALF), mw.actuator_forcerange, mw.jnt_actfrcrange])
        if H.plim_ok:
            wp.launch(K["passive"], dim=(W, self.nterm),
                      inputs=[dw.qpos, self.l_qadr, self.l_dadr, self.l_C, self.l_W, self.l_T, self.m.nq, self.m.nv,
                              dw.qfrc_passive])
        mjw.step2(mw, dw)

    def _contacts(self):
        wp, dw = self.wp, self.dw
        self.seg.zero_()
        wp.launch(self.K["contacts"], dim=dw.naconmax,
                  inputs=[dw.nacon, dw.contact.geom, dw.contact.worldid, dw.contact.efc_address, dw.efc.force,
                          self.gcls_w, self.seg])

    def reset(self, qpos: np.ndarray, ctrl: np.ndarray | None = None):
        wp, dw = self.wp, self.dw
        self.mjw.reset_data(self.mw, dw)
        dw.qpos.assign(wp.array(np.ascontiguousarray(qpos, dtype=np.float32), dtype=float))
        dw.qvel.zero_()
        if ctrl is not None:
            dw.ctrl.assign(wp.array(np.ascontiguousarray(ctrl, dtype=np.float32), dtype=float))
        self.mjw.forward(self.mw, dw)

    def tick(self, ctrl: np.ndarray, grip: np.ndarray, nsub: int):
        wp = self.wp
        lob, hib = self.caps(grip)
        self.lob.assign(wp.array(lob.astype(np.float32), dtype=float))
        self.hib.assign(wp.array(hib.astype(np.float32), dtype=float))
        self.dw.ctrl.assign(wp.array(np.ascontiguousarray(ctrl, dtype=np.float32), dtype=float))
        if self.use_graph:
            g = self.graphs.get(nsub)
            if g is None:
                with wp.ScopedCapture() as cap:
                    for _ in range(nsub):
                        self._substep()
                    self._contacts()
                self.graphs[nsub] = g = cap.graph
            wp.capture_launch(g)
        else:
            for _ in range(nsub):
                self._substep()
            self._contacts()

    def state(self) -> dict:
        r, dw = self.rig, self.dw
        xpos = dw.xpos.numpy()
        xquat = dw.xquat.numpy()
        xmat = dw.xmat.numpy()
        seg = self.seg.numpy()
        return {"qpos": dw.qpos.numpy().astype(float), "qvel": dw.qvel.numpy().astype(float),
                "obj_pos": xpos[:, r.obj_body].astype(float), "obj_quat": xquat[:, r.obj_body].astype(float),
                "hand_pos": xpos[:, r.hand_body].astype(float), "hand_mat": xmat[:, r.hand_body].astype(float),
                "seg_N": seg[:, :6].astype(float), "obj_support_N": seg[:, 6].astype(float),
                "hand_table_N": seg[:, 7].astype(float)}
