"""The bench's per-physics-step hooks (hoigenbench.sim.env.physics_step) in batched form, for a rig cut from a scene.

    H = RigHooks(rig)                         # parameters read from the source scene's <custom> fields, mapped to the rig
    H.before_step(qpos)        -> pad friction (W, P*n, 2), pad sphere xy (W, P*n, 2) [contact v3 dynamic pads]
    H.mid_step(act_len, act_vel, grip)   -> actuator forcerange (W, nu, 2) [body.Actuation: caps x angle x speed x grip]
    H.passive(qpos)            -> qfrc (W, nv) [joint_limits v3 passive end-range torques]
    H.apply_cpu(model, data, grip)       # the env's order on one CPU MjData: pads before mj_step1, caps + passive after

Formulas copied from hoigenbench.sim.pads.PadRuntime.state / apply, body.Actuation.factors / set_channels (grip
channel) and joint_limits.PassiveLimits.torque, vectorised over a leading world axis; check_against_repo() compares
them with those classes on the full scene. Not ported: impedance v4 (off in preset v3), the standing balance, the
free root's gravcomp cancel (the rig has no free root), material friction pairs (contact_model.MATERIAL_FRICTION, off).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

GRIP_CHANNELS = tuple(f"{p}_{f}" for p in "RL" for f in ("thumb", "index", "middle", "ring", "little"))


def _numeric(m, name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, name)
    if i < 0:
        return None
    a, n = m.numeric_adr[i], m.numeric_size[i]
    return np.array(m.numeric_data[a:a + n], float)


def _text(m, name):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, name)
    if i < 0:
        return None
    a, n = m.text_adr[i], m.text_size[i]
    return bytes(m.text_data[a:a + n]).decode().rstrip("\x00")


def _impedance(x, dmin, dmax, mid, power):
    x = np.clip(x, 0.0, 1.0)
    p = np.asarray(power, float)
    mid = np.asarray(mid, float)
    lo = x ** p / np.where(p == 1, 1.0, mid ** (p - 1))
    hi = 1.0 - (1.0 - x) ** p / np.where(p == 1, 1.0, (1.0 - mid) ** (p - 1))
    y = np.where(p == 1, x, np.where(x <= mid, lo, hi))
    return dmin + y * (dmax - dmin)


class RigHooks:
    def __init__(self, rig, src_model=None):
        from hoigenbench.sim.body import ECC_HALF, FV_MIN, GRIP_MIN
        from hoigenbench.sim.pads import RUNTIME_LAW
        m = rig.model
        src = src_model if src_model is not None else rig.src_model
        self.m = m
        self.FV_MIN, self.ECC_HALF = FV_MIN, ECC_HALF
        # ---- caps (body.Actuation) ----------------------------------------------------------------------------------
        sname = [mujoco.mj_id2name(src, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(src.nu)]
        sidx = {n: i for i, n in enumerate(sname)}
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
        self.cap_act = np.array([i for i, n in enumerate(names) if n in sidx], int)      # rig actuators with caps
        src_i = np.array([sidx[names[i]] for i in self.cap_act], int)
        cols = {}
        for k in ("group", "grip", "lo", "hi", "c2p", "c3p", "flp", "c2n", "c3n", "fln", "bp", "cp", "bn", "cn", "ecc"):
            v = _numeric(src, f"hgb_act_{k}")
            cols[k] = v[src_i]
        self.cols = cols
        self.grip_ch = cols["grip"].astype(int)
        gm = _numeric(src, "hgb_grip_min")
        self.grip_min = float(gm[0]) if gm is not None else GRIP_MIN
        self.cap_jid = np.array([m.actuator_trnid[i, 0] if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else -1
                                 for i in self.cap_act], int)
        # ---- pads (pads.PadRuntime) -------------------------------------------------------------------------------
        pad_names = [n for n in (_text(src, "hgb_pad_dyn") or "").split(";") if n]
        pad_names = [n for n in pad_names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_slide") >= 0]
        self.pad_names = pad_names
        law = _numeric(src, "hgb_pad_law")
        self.L = dict(zip(RUNTIME_LAW, law)) if law is not None else None
        self.pads_ok = bool(pad_names) and law is not None
        if self.pads_ok:
            jid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_slide") for n in pad_names])
            self.pad_qadr = m.jnt_qposadr[jid].astype(int)
            self.pad_k = m.jnt_stiffness[jid].astype(float)
            self.pad_margin = m.jnt_margin[jid].astype(float)
            self.pad_lo = m.jnt_range[jid, 0].astype(float)
            sr, si = m.jnt_solref[jid].astype(float), m.jnt_solimp[jid].astype(float)
            dmax = si[:, 1]
            dt = float(m.opt.timestep)
            refsafe = not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_REFSAFE)
            tc = np.where(refsafe, np.maximum(sr[:, 0], 2 * dt), sr[:, 0])
            self.pad_K = np.where(sr[:, 0] > 0, 1.0 / (dmax * tc * np.where(sr[:, 0] > 0, sr[:, 1], 1.0)) ** 2,
                                  -sr[:, 0] / dmax ** 2)
            self.pad_si = si
            self.pad_w = m.dof_invweight0[m.jnt_dofadr[jid]].astype(float)
            geoms = []
            for n in pad_names:
                g = []
                while True:
                    gi = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_s{len(g)}")
                    if gi < 0:
                        break
                    g.append(gi)
                geoms.append(g)
            self.npt = len(geoms[0])
            self.pad_g = np.array(geoms, int)                              # (P, n)
            xy = m.geom_pos[self.pad_g][..., :2].astype(float)
            rad = np.linalg.norm(xy, axis=-1, keepdims=True)
            self.pad_dirs = np.where(rad > 1e-9, xy / np.maximum(rad, 1e-12), 0.0)
            self.spread = bool(self.L["spread"])
        # ---- passive limits (joint_limits.PassiveLimits) --------------------------------------------------------------
        raw = _text(src, "hgb_plim_joints")
        self.plim_ok = False
        if raw:
            terms = [t.split(",") for t in raw.split(";")]
            pc = {k: _numeric(src, f"hgb_plim_{k}") for k in ("A", "beta", "x0", "s", "zmax", "lin", "c0", "c1", "c2")}
            keep = [i for i, js in enumerate(terms)
                    if all(j in ("-", "") or mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0 for j in js)
                    and any(j not in ("-", "") for j in js)]
            if keep:
                self.plim_ok = True
                n = len(keep)
                K = len(terms[0])
                qadr = np.full((n, K), m.nq, int)
                dadr = np.full((n, K), m.nv, int)
                for r, i in enumerate(keep):
                    for k, jn in enumerate(terms[i]):
                        if jn in ("-", ""):
                            continue
                        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                        qadr[r, k], dadr[r, k] = m.jnt_qposadr[j], m.jnt_dofadr[j]
                self.pl_qadr, self.pl_dadr = qadr, dadr
                for k in ("A", "beta", "x0", "s", "zmax", "lin"):
                    setattr(self, f"pl_{k}", pc[k][keep])
                self.pl_C = np.stack([pc["c0"][keep], pc["c1"][keep], pc["c2"][keep]], axis=1)[:, :K]
                self.pl_eA = self.pl_A * np.exp(self.pl_zmax)
                self.pl_W = -self.pl_s[:, None] * self.pl_C
                self.plim_terms = [terms[i] for i in keep]

    # ---- pads -------------------------------------------------------------------------------------------------------
    def pad_loads(self, qpos: np.ndarray) -> np.ndarray:
        qpos = np.atleast_2d(qpos)
        q = qpos[:, self.pad_qadr]
        c = np.maximum(-q, 0.0)
        r = self.pad_margin - (q - self.pad_lo)
        act = r > 0
        si = self.pad_si
        imp = _impedance(np.where(act, r, 0.0) / np.maximum(si[:, 2], 1e-12), si[:, 0], si[:, 1], si[:, 3], si[:, 4])
        lim = np.where(act, self.pad_K * imp ** 2 * np.maximum(r, 0.0) / ((1.0 - imp) * self.pad_w), 0.0)
        return np.maximum(self.pad_k * c + lim, 0.0)

    def before_step(self, qpos: np.ndarray):
        """(mu (W, P), mu_t (W, P), ring radius R (W, P))."""
        L = self.L
        F = self.pad_loads(qpos)
        mu = np.clip(L["mu_1"] * np.maximum(F, 1e-3) ** L["mu_exp"], L["mu_lo"], L["mu_hi"])
        a = np.sqrt(L["area_1"] * np.clip(F, L["area_f_lo"], L["area_f_hi"]) ** L["area_exp"] / math.pi)
        mt = L["torsion_c"] * mu * a / math.sqrt(self.npt)
        R = L["ring_k"] * a
        return mu, mt, R

    # ---- caps -------------------------------------------------------------------------------------------------------
    def base_caps(self, grip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(lo_base, hi_base) (W, ncap) for grip efforts (W, 10) in GRIP_CHANNELS order."""
        grip = np.atleast_2d(np.clip(grip, 0.0, 1.0))
        W = grip.shape[0]
        g = np.ones((W, len(self.cap_act)))
        mask = self.grip_ch >= 0
        g[:, mask] = np.maximum(grip[:, self.grip_ch[mask]], self.grip_min)
        return np.broadcast_to(self.cols["lo"], g.shape).copy(), self.cols["hi"] * g

    def mid_step(self, length: np.ndarray, velocity: np.ndarray, lo_base: np.ndarray, hi_base: np.ndarray):
        """(lo, hi) (W, ncap): base caps x the angle and speed factors at actuator length / velocity (W, ncap)."""
        C = self.cols
        fhi = np.clip(np.cos(C["c2p"] * (length - C["c3p"])), C["flp"], 1.0)
        flo = np.clip(np.cos(C["c2n"] * (length - C["c3n"])), C["fln"], 1.0)
        vp = np.maximum(velocity, 0.0)
        vn = np.maximum(-velocity, 0.0)
        fhi = fhi * np.maximum((1.0 + C["bp"] * vp) / (1.0 + C["cp"] * vp), self.FV_MIN)
        fhi = fhi * (1.0 + C["ecc"] * vn / (vn + self.ECC_HALF))
        flo = flo * np.maximum((1.0 + C["bn"] * vn) / (1.0 + C["cn"] * vn), self.FV_MIN)
        flo = flo * (1.0 + C["ecc"] * vp / (vp + self.ECC_HALF))
        return lo_base * flo, hi_base * fhi

    # ---- passive limits ---------------------------------------------------------------------------------------------
    def passive(self, qpos: np.ndarray) -> np.ndarray:
        qpos = np.atleast_2d(qpos)
        W = qpos.shape[0]
        qb = np.concatenate([qpos, np.zeros((W, 1))], axis=1)
        x = (self.pl_C[None] * qb[:, self.pl_qadr]).sum(axis=2)
        z = self.pl_beta * self.pl_s * (x - self.pl_x0)
        mom = self.pl_A * np.exp(np.minimum(z, self.pl_zmax))
        mom = np.where(z > self.pl_zmax, self.pl_eA * (1.0 + self.pl_lin * (z - self.pl_zmax)), mom)
        out = np.zeros((W, self.m.nv + 1))
        wts = self.pl_W[None] * mom[:, :, None]                         # (W, n, K)
        for k in range(self.pl_dadr.shape[1]):
            np.add.at(out, (slice(None), self.pl_dadr[:, k]), wts[:, :, k])
        return out[:, :self.m.nv]

    # ---- one CPU MjData, the env's order ------------------------------------------------------------------------------
    def apply_cpu_before(self, m, d):
        if self.pads_ok:
            mu, mt, R = self.before_step(d.qpos)
            n = self.npt
            m.geom_friction[self.pad_g, 0] = np.repeat(mu[0][:, None], n, axis=1)
            m.geom_friction[self.pad_g, 1] = np.repeat(mt[0][:, None], n, axis=1)
            if self.spread:
                m.geom_pos[self.pad_g, 0] = R[0][:, None] * self.pad_dirs[..., 0]
                m.geom_pos[self.pad_g, 1] = R[0][:, None] * self.pad_dirs[..., 1]

    def apply_cpu_mid(self, m, d, lo_base, hi_base):
        a = self.cap_act
        lo, hi = self.mid_step(d.actuator_length[a][None], d.actuator_velocity[a][None], lo_base, hi_base)
        m.actuator_forcerange[a, 0] = lo[0]
        m.actuator_forcerange[a, 1] = hi[0]
        j = self.cap_jid >= 0
        m.jnt_actfrcrange[self.cap_jid[j], 0] = lo[0][j]
        m.jnt_actfrcrange[self.cap_jid[j], 1] = hi[0][j]
        if self.plim_ok:
            d.qfrc_passive += self.passive(d.qpos)[0]

    def step_cpu(self, m, d, lo_base, hi_base, n: int = 1):
        for _ in range(n):
            self.apply_cpu_before(m, d)
            mujoco.mj_step1(m, d)
            self.apply_cpu_mid(m, d, lo_base, hi_base)
            mujoco.mj_step2(m, d)


def check_against_repo(scene_xml: str, rig, seed: int = 0) -> dict:
    """Max abs differences between these hooks on the rig and the repo's classes on the full scene, at a random
    perturbation of the scene's init hand posture (the same joint values on both models)."""
    from hoigenbench.sim.body import actuation
    from hoigenbench.sim.joint_limits import passive as passive_limits
    from hoigenbench.sim.pads import pad_runtime
    src = rig.src_model
    sd = mujoco.MjData(src)
    mujoco.mj_resetDataKeyframe(src, sd, src.keyframe("init").id)
    rng = np.random.default_rng(seed)
    m = rig.model
    d = mujoco.MjData(m)
    d.qpos[:] = rig.qpos_at(*rig.src_hand_pose)
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        sj = mujoco.mj_name2id(src, mujoco.mjtObj.mjOBJ_JOINT, nm) if nm else -1
        if sj < 0 or m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        lo, hi = src.jnt_range[sj] if src.jnt_limited[sj] else (-0.3, 0.3)
        v = float(rng.uniform(lo, hi))
        sd.qpos[src.jnt_qposadr[sj]] = v
        d.qpos[m.jnt_qposadr[j]] = v
    sd.qvel[:] = 0
    mujoco.mj_forward(src, sd)
    mujoco.mj_forward(m, d)
    H = RigHooks(rig)
    out = {}
    prt = pad_runtime(src)
    st = prt.state(sd.qpos)
    mu, mt, R = H.before_step(d.qpos)
    pidx = [prt.names.index(n) for n in H.pad_names]
    out["pad_mu"] = float(np.abs(st["mu"][pidx] - mu[0]).max())
    out["pad_mu_t"] = float(np.abs(st["mu_t"][pidx] - mt[0]).max())
    out["pad_R"] = float(np.abs(st["R"][pidx] - R[0]).max())
    act = actuation(src)
    grip = rng.uniform(0.05, 1.0, 10)
    act.set_channels(src, None, grip)
    flo, fhi = act.factors(sd.actuator_length, sd.actuator_velocity)
    lob, hib = H.base_caps(grip[None])
    sname = [mujoco.mj_id2name(src, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(src.nu)]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in H.cap_act]
    si = np.array([sname.index(n) for n in names])
    lo, hi = H.mid_step(d.actuator_length[H.cap_act][None], d.actuator_velocity[H.cap_act][None], lob, hib)
    out["cap_hi"] = float(np.abs(act.hi_base[si] * fhi[si] - hi[0]).max())
    out["cap_lo"] = float(np.abs(act.lo_base[si] * flo[si] - lo[0]).max())
    act.set_channels(src, None, None)
    pl = passive_limits(src)
    tq = pl.torque(sd.qpos)
    tr = H.passive(d.qpos)[0] if H.plim_ok else np.zeros(m.nv)
    # compare on the hand joints
    diffs = []
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        sj = mujoco.mj_name2id(src, mujoco.mjtObj.mjOBJ_JOINT, nm) if nm else -1
        if sj < 0 or m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        diffs.append(abs(tq[src.jnt_dofadr[sj]] - tr[m.jnt_dofadr[j]]))
    out["passive"] = float(max(diffs)) if diffs else 0.0
    out["passive_max_abs"] = float(np.abs(tr).max())
    out["n_pads"], out["n_caps"] = len(H.pad_names), len(H.cap_act)
    out["n_plim_terms"] = len(getattr(H, "plim_terms", []))
    return out
