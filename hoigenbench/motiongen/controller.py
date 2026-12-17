"""A vectorised emulation of the power family's wrap (approach, contact-gated seek, closure recipe, hold) and the bench
protocol (lift 10 cm, hold 3 s, 15 cm carry toward the midline, 30 deg wrist turn and back) on the HandRig, for W
worlds at once (numpy, 60 Hz control ticks).

    P = Prior.load(prior_json); C = WrapController(rig, P, theta, starts)   # theta (N, len(PARAMS)) in [0, 1]
    for k in range(C.n_ticks): ctrl, grip = C.act(state); B.tick(ctrl, grip, nsub)   # W = N x len(starts) worlds
    score, m = C.result()                                                              # per world

Parameters (PARAMS: name, lo, hi, prior value): every one maps onto a key the power family already takes
(TUNE / shape_kw / grasp_kw), so a candidate is verified on the bench unchanged with `to_tune()`:
az_off -> az_offset, dh -> h = the family's h + dh, standoff, v_app -> reach_kw.approach_v_max, seek_v -> seek_mm_s,
press -> grasp_kw.press_max, tilt -> tilt_deg (snapped to the prior's TILTS), thumb_from / fingers_by -> shape_kw,
sq_f / sq_t -> shape_kw squeeze / thumb_squeeze (x the shape's recipe values), close_T -> grasp_kw.close_T, e_f / e_t ->
grasp_kw.efforts, thumb_open -> thumb_open_deg (the Reach's thumb swung out of the preshape). The hold efforts e_fh / e_th
have no family key: the rig holds at fixed efforts, the bench keeps its Hold regulator (an emulation gap).

What the rig does NOT emulate: the arm (IK, the forearm keep-outs, the trunk lean), the Reach transport from the lap
(the rig starts at the end of it, `lead` before the standoff point), the Hold's grip regulator and slip reflexes.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from .handrig import rot_zyx

G = 9.81
PARAMS = [  # name, lo, hi, prior
    ("az_off", -40.0, 40.0, 0.0),
    ("dh", -0.015, 0.025, 0.0),
    ("standoff", 0.0, 0.05, 0.02),
    ("v_app", 0.05, 0.25, 0.15),
    ("seek_v", 0.01, 0.06, 0.025),
    ("press", 0.0, 0.015, 0.006),
    ("thumb_open", 0.0, 40.0, 20.0),
    ("tilt", 5.0, 25.0, 15.0),
    ("thumb_from", 0.2, 0.8, 0.5),
    ("fingers_by", 0.2, 0.6, 0.4),
    ("close_T", 0.5, 2.0, 1.2),
    ("sq_f", 0.0, 2.0, 1.0),
    ("sq_t", 0.0, 2.0, 1.0),
    ("e_f", 0.02, 0.3, 0.06),
    ("e_t", 0.05, 0.4, 0.15),
    ("e_fh", 0.02, 0.3, 0.06),
    ("e_th", 0.02, 0.4, 0.05),
]
PNAMES = [p[0] for p in PARAMS]
LO = np.array([p[1] for p in PARAMS])
HI = np.array([p[2] for p in PARAMS])
PRIOR = np.array([p[3] for p in PARAMS])
LEAD = 0.08                     # the Reach's straight-in lead (power TUNE reach_kw.lead)
PALM_N = 1.0                    # WrapGrasp palm_min_N
SEEK_EXTRA = 0.025              # power TUNE seek_extra
SETTLE_S, LIFT_S, LIFT_M, HOLD_S = 0.15, 0.8, 0.10, 3.0
CARRY_M, CARRY_S, TURN_DEG, TURN_S, TURN_HOLD_S = 0.15, 0.8, 30.0, 0.5, 0.2
GL_BAND = (1.2, 3.0)            # the bench's chosen grip / load band (grasp/metrics.py)
THUMB_WIN = {"mcp": (-9.0, 35.0), "ip": (-5.0, 45.0)}      # hand.THUMB_WINDOWS["power"] (deg)


def to_unit(x):
    return (np.asarray(x, float) - LO) / (HI - LO)


def from_unit(u):
    return LO + np.clip(np.asarray(u, float), 0.0, 1.0) * (HI - LO)


def minjerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def rotvec_mat(axis, ang):
    """(W, 3, 3) rotations about unit axes (W, 3) by angles (W,)."""
    axis = np.asarray(axis, float)
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = axis[..., 2], -axis[..., 1], axis[..., 0]
    s, c = np.sin(ang)[..., None, None], np.cos(ang)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


@dataclass
class Prior:
    d: dict

    @classmethod
    def load(cls, path) -> "Prior":
        return cls(json.loads(open(path).read()))

    @property
    def tilts(self):
        return [t for t in self.d["tilts"] if "error" not in self.d["shapes"][str(t)]]

    def shape(self, tilt):
        return self.d["shapes"][str(float(tilt))]


class WrapController:
    def __init__(self, rig, prior: Prior, theta_unit: np.ndarray, starts: list[dict], dt: float = 1.0 / 60):
        self.rig, self.P, self.dt = rig, prior, dt
        th = from_unit(np.atleast_2d(theta_unit))
        N, K = th.shape[0], len(starts)
        self.N, self.K, self.W = N, K, N * K
        self.theta = np.repeat(th, K, axis=0)                      # (W, P) world w = candidate w // K, start w % K
        self.p = {n: self.theta[:, i] for i, n in enumerate(PNAMES)}
        tilts = np.array(prior.tilts, float)
        self.tilt_idx = np.abs(self.p["tilt"][:, None] - tilts[None]).argmin(axis=1)
        self.p["tilt"] = tilts[self.tilt_idx]
        names = rig.act_names()
        self.names = names
        nu = len(names)
        init = rig.init_ctrl()
        # finger tables per tilt: (T, nu) for open / pre / closed / squeezed; lo / hi clip
        tabs = {k: np.tile(init, (len(tilts), 1)) for k in ("q_open", "q_pre", "q_closed", "q_squeezed")}
        lo = np.full((len(tilts), nu), -np.inf)
        hi = np.full((len(tilts), nu), np.inf)
        self.T_pos, self.T_R, self.adl = [], [], []
        for ti, t in enumerate(tilts):
            s = prior.shape(t)
            for k in tabs:
                for a, v in s[k].items():
                    if a in names:
                        tabs[k][ti, names.index(a)] = v
            for a, v in s["lo"].items():
                if a in names:
                    lo[ti, names.index(a)] = v
            for a, v in s["hi"].items():
                if a in names:
                    hi[ti, names.index(a)] = v
            self.T_pos.append(np.array(s["T_obj_pos"]))
            self.T_R.append(np.array(s["T_obj_R"]))
            self.adl.append(np.array(s["approach_dir_local"]))
        self.tabs = {k: v[self.tilt_idx] for k, v in tabs.items()}     # (W, nu)
        self.lo, self.hi = lo[self.tilt_idx], hi[self.tilt_idx]
        self.thumb_mask = np.array(["thumb" in n for n in names])
        self.finger_mask = np.array([any(f in n for f in ("index", "middle", "ring", "little")) for n in names])
        self.hand_mask = self.thumb_mask | self.finger_mask
        self.base_act = rig.base_act
        self.init = init
        # geometry per world from the start (object base, shoulder: what the policy sees)
        ov = prior.d["obj_view"]
        base0 = np.array(ov["base"])
        h_fam = float(prior.d["meta"]["h"])
        sh = np.array(prior.d["shoulder"])
        sgn = 1.0 if rig.side == "R" else -1.0
        self.starts = starts
        st_xy = np.array([s["xy"] for s in starts])
        st_yaw = np.array([s.get("yaw_deg", 0.0) for s in starts])
        base = np.repeat(base0[None], self.W, axis=0)
        base[:, :2] = np.tile(st_xy, (N, 1))
        self.obj_base0 = base
        self.obj_yaw0 = np.tile(st_yaw, N)
        v = sh[None] - base                                          # hand._default_az (upright axis: Fr = I)
        az_def = np.degrees(np.arctan2(v[:, 1], v[:, 0])) + sgn * 45.0
        az = np.radians(az_def + sgn * self.p["az_off"])
        h = h_fam + self.p["dh"]
        Tp = np.array(self.T_pos)[self.tilt_idx]
        TR = np.array(self.T_R)[self.tilt_idx]
        h_shape = np.array([prior.shape(t)["recipe"]["h"] or h_fam for t in tilts])[self.tilt_idx]
        Rz = rotvec_mat(np.tile([0.0, 0.0, 1.0], (self.W, 1)), az)
        pc = Tp + np.stack([np.zeros(self.W), np.zeros(self.W), h - h_shape], 1)
        self.p_c = base + np.einsum("wij,wj->wi", Rz, pc)             # the hand link at contact (no press)
        self.R_c = Rz @ TR
        d = np.einsum("wij,wj->wi", self.R_c, np.array(self.adl)[self.tilt_idx])
        dh_ = d.copy()
        dh_[:, 2] = 0.0
        self.d_h = dh_ / np.maximum(np.linalg.norm(dh_, axis=1, keepdims=True), 1e-9)
        self.p_pre = self.p_c - self.p["standoff"][:, None] * self.d_h
        self.p_start = self.p_pre - LEAD * self.d_h
        # the hand link's rotation in the base frame with the wrist joints at their command (0 here)
        import mujoco
        R_loc = np.zeros(9)
        mujoco.mju_quat2Mat(R_loc, rig.model.body_quat[rig.hand_body])
        self.R_loc = R_loc.reshape(3, 3)
        hl = rig.model.body_pos[rig.hand_body] + 0.0
        # forearm axis (elbow -> wrist) in the base frame: the hand's offset in the forearm frame
        fa = -np.asarray(rig.model.body_pos[rig.hand_body], float)       # frame offset was -hand_local
        self.fore_local = (fa / np.linalg.norm(fa)) if np.linalg.norm(fa) > 1e-9 else np.array([-1.0, 0, 0])
        # timing
        self.T_A = np.maximum(0.3, 1.875 * LEAD / self.p["v_app"])
        self.t = 0.0
        self.phase = np.zeros(self.W, int)               # 0 settle/approach, 1 seek, 2 close, 3 lift, 4 hold, 5 carry, 6 turn, 7 done
        self.t_seek0 = SETTLE_S + self.T_A
        self.t_c = np.full(self.W, np.inf)
        self.seek_d = np.zeros(self.W)
        self.p_contact_cmd = self.p_pre.copy()
        self.q_start = self.at(np.zeros(self.W))       # the Reach ends at the grasp preshape (shape.at(0)) ...
        kt = f"{rig.side}_thumb_cmc_flex"                # ... with the thumb swung out (Reach thumb_open_deg)
        if kt in names:
            self.q_start[:, names.index(kt)] -= np.radians(self.p["thumb_open"])
        self.wrist_cmd = self.p_start.copy()
        self.R_cmd = self.R_c.copy()
        # metrics
        self.m = {k: np.zeros(self.W) for k in ("pushed_mm", "tilt_pre_deg", "slip_mm", "slip_deg", "hand_table_N",
                                                 "z_lift", "z_hold", "z_end", "support_lift", "support_end", "thumb_out_deg",
                                                 "contact_ok", "palm_N", "t_contact", "n_seg")}
        self.m["t_contact"][:] = np.nan
        self.gl_samples = []
        self.gl_mask = []
        self.ref_rel = None
        self.obj_z0 = None
        self.n_ticks = int(math.ceil(self.t_end_max() / dt))

    # ---- hand postures ---------------------------------------------------------------------------------------------
    def at(self, a):
        """(W, nu) HandShape.at(a) by piecewise-linear interpolation of open (-1) / pre (0) / closed (1) / squeezed (2)."""
        a = np.asarray(a, float)[:, None]
        T = self.tabs
        q = np.where(a < 0, T["q_pre"] + (-a) * (T["q_open"] - T["q_pre"]),
                     np.where(a < 1, T["q_pre"] + a * (T["q_closed"] - T["q_pre"]),
                              T["q_closed"] + (a - 1) * (T["q_squeezed"] - T["q_closed"])))
        return q

    def closure(self, u):
        """HandShape.closure(u) from this world's start posture (the approach aperture) with its recipe."""
        p, T = self.p, self.tabs
        u = np.clip(u, 0.0, 1.0)
        sf = minjerk(u / np.maximum(p["fingers_by"], 1e-3))[:, None]
        st = minjerk((u - p["thumb_from"]) / np.maximum(1.0 - p["thumb_from"], 1e-3))[:, None]
        wf = minjerk((u - np.maximum(p["fingers_by"], 0.0)) / 0.2)[:, None]
        wt = minjerk((u - 0.8) / 0.2)[:, None]
        q0 = self.q_start
        dq_sq = T["q_squeezed"] - T["q_closed"]
        qf = q0 + sf * (T["q_closed"] - q0) + wf * p["sq_f"][:, None] * dq_sq
        qt = q0 + st * (T["q_closed"] - q0) + wt * p["sq_t"][:, None] * dq_sq
        q = np.where(self.thumb_mask[None], qt, qf)
        return np.clip(q, self.lo, self.hi)

    # ---- timing ---------------------------------------------------------------------------------------------------
    def t_end_max(self):
        seek_max = (self.p["standoff"] + SEEK_EXTRA) / self.p["seek_v"]
        return float(np.max(SETTLE_S + self.T_A + seek_max + self.p["close_T"] + 0.2 + LIFT_S + HOLD_S + CARRY_S
                            + 2 * TURN_S + TURN_HOLD_S + 0.3))

    # ---- one control tick -----------------------------------------------------------------------------------------
    def act(self, s: dict):
        t = self.t
        W = self.W
        p = self.p
        rig = self.rig
        if self.obj_z0 is None:
            self.obj_z0 = s["obj_pos"][:, 2].copy()
            self.obj_xy0 = s["obj_pos"][:, :2].copy()
            self.obj_quat0 = s["obj_quat"].copy()
        palm = s["seg_N"][:, 0]
        # --- phase transitions
        in_seek = (self.phase == 0) & (t >= self.t_seek0)
        self.phase[in_seek] = 1
        seeking = self.phase == 1
        if seeking.any():
            self.seek_d[seeking] = np.minimum(self.seek_d[seeking] + p["seek_v"][seeking] * self.dt,
                                              p["standoff"][seeking] + SEEK_EXTRA)
            hit = seeking & ((palm >= PALM_N) | (self.seek_d >= p["standoff"] + SEEK_EXTRA - 1e-9))
            self.t_c[hit] = t
            self.phase[hit] = 2
            self.m["t_contact"][hit] = t
            self.p_contact_cmd[hit] = self.p_pre[hit] + self.seek_d[hit, None] * self.d_h[hit]
        tc = self.t_c
        u = (t - tc) / p["close_T"]
        closing = self.phase == 2
        t_lift0 = tc + p["close_T"] + 0.2
        lifting = (self.phase == 2) & (t >= t_lift0)
        if lifting.any():
            # end of closure: digits on
            seg = s["seg_N"]
            ok = (seg[:, 0] > 0.5) & (seg[:, 1] > 0.5) & ((seg[:, 2:6] > 0.5).sum(1) >= 2)
            self.m["contact_ok"][lifting] = ok[lifting]
            self.m["n_seg"][lifting] = (seg > 0.5).sum(1)[lifting]
            self.m["palm_N"][lifting] = seg[lifting, 0]
            q = s["qpos"]
            tm = self._thumb_out(q)
            self.m["thumb_out_deg"][lifting] = tm[lifting]
            self.phase[lifting] = 3
        t_hold0 = t_lift0 + LIFT_S
        holding = (self.phase == 3) & (t >= t_hold0)
        if holding.any():
            self.m["z_lift"][holding] = s["obj_pos"][holding, 2] - self.obj_z0[holding]
            self.m["support_lift"][holding] = s["obj_support_N"][holding]
            self.phase[holding] = 4
            self._set_ref(s, holding)
        t_carry0 = t_hold0 + HOLD_S
        carrying = (self.phase == 4) & (t >= t_carry0)
        if carrying.any():
            self.m["z_hold"][carrying] = s["obj_pos"][carrying, 2] - self.obj_z0[carrying]
            self.phase[carrying] = 5
        t_turn0 = t_carry0 + CARRY_S
        turning = (self.phase == 5) & (t >= t_turn0)
        self.phase[turning] = 6
        t_done = t_turn0 + 2 * TURN_S + TURN_HOLD_S + 0.2
        done = (self.phase == 6) & (t >= t_done)
        if done.any():
            self.m["z_end"][done] = s["obj_pos"][done, 2] - self.obj_z0[done]
            self.m["support_end"][done] = s["obj_support_N"][done]
            self.phase[done] = 7
        # --- metrics every tick
        before_lift = self.phase <= 2
        dxy = np.linalg.norm(s["obj_pos"][:, :2] - self.obj_xy0, axis=1) * 1000
        self.m["pushed_mm"] = np.where(before_lift, np.maximum(self.m["pushed_mm"], dxy), self.m["pushed_mm"])
        tilt = self._tilt_deg(s["obj_quat"])
        self.m["tilt_pre_deg"] = np.where(before_lift, np.maximum(self.m["tilt_pre_deg"], tilt), self.m["tilt_pre_deg"])
        self.m["hand_table_N"] = np.maximum(self.m["hand_table_N"], s["hand_table_N"])
        if self.ref_rel is not None:
            inwin = (self.phase >= 4) & (self.phase <= 6)
            dp, da = self._rel_change(s)
            self.m["slip_mm"] = np.where(inwin, np.maximum(self.m["slip_mm"], dp * 1000), self.m["slip_mm"])
            self.m["slip_deg"] = np.where(inwin, np.maximum(self.m["slip_deg"], da), self.m["slip_deg"])
        hold_now = self.phase == 4
        self.gl_samples.append(s["seg_N"].sum(1) / (self.mass_of() * G))
        self.gl_mask.append(hold_now.copy())
        # --- wrist command
        pos = self.wrist_cmd.copy()
        R = self.R_c.copy()
        a = minjerk((t - SETTLE_S) / self.T_A)[:, None]
        app = self.phase == 0
        pos[app] = (self.p_start + a * (self.p_pre - self.p_start))[app]
        pos[seeking & (self.phase == 1)] = (self.p_pre + self.seek_d[:, None] * self.d_h)[seeking & (self.phase == 1)]
        cl = self.phase >= 2
        press = (p["press"] * minjerk(np.where(np.isfinite(u), u * 2.0, 0.0)))[:, None] * self.d_h
        base_c = self.p_contact_cmd + press
        pos[cl] = base_c[cl]
        lift = minjerk((t - t_lift0) / LIFT_S)
        up = np.where(self.phase >= 3, lift, 0.0)[:, None] * np.array([0.0, 0.0, LIFT_M])
        pos = np.where(cl[:, None], pos + up, pos)
        car = minjerk((t - t_carry0) / CARRY_S)
        sgn = -1.0 if rig.side == "R" else 1.0
        side_ = np.where(self.phase >= 5, car, 0.0)[:, None] * np.array([sgn * CARRY_M, 0.0, 0.0])
        pos = np.where(cl[:, None], pos + side_, pos)
        tu = t - t_turn0
        ang = np.where(self.phase >= 6, np.radians(TURN_DEG) * (minjerk(tu / TURN_S) - minjerk((tu - TURN_S - TURN_HOLD_S) / TURN_S)), 0.0)
        base_R = R @ self.R_loc.T
        axis = np.einsum("wij,j->wi", base_R, self.fore_local)
        Rt = rotvec_mat(axis, ang)
        base_R = Rt @ base_R
        self.wrist_cmd = pos
        ctrl = np.tile(self.init, (W, 1))
        ctrl[:, self.base_act] = rig.base_targets(pos, base_R)
        # unwrap the Euler angles near the previous command (no 2 pi jumps)
        if hasattr(self, "_prev_base"):
            dq = ctrl[:, self.base_act[3:]] - self._prev_base[:, 3:]
            ctrl[:, self.base_act[3:]] -= 2 * np.pi * np.round(dq / (2 * np.pi))
        self._prev_base = ctrl[:, self.base_act].copy()
        # fingers
        qh = np.where((self.phase >= 2)[:, None], self.closure(np.where(np.isfinite(u), u, 0.0)), self.q_start)
        ctrl[:, self.hand_mask] = qh[:, self.hand_mask]
        # grip efforts (GRIP_CHANNELS: R thumb..little, L thumb..little)
        grip = np.ones((W, 10))
        off = 0 if rig.side == "R" else 5
        e_f = np.where(self.phase >= 3, p["e_fh"], p["e_f"])
        e_t = np.where(self.phase >= 3, p["e_th"], p["e_t"])
        cl2 = self.phase >= 2
        grip[:, off] = np.where(cl2, e_t, 1.0)
        for k in range(1, 5):
            grip[:, off + k] = np.where(cl2, e_f * (0.67 if k == 1 else 1.0), 1.0)
        self.t = t + self.dt
        return ctrl, grip

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def mass_of(self):
        return float(self.rig.model.body_subtreemass[self.rig.obj_body])

    def _thumb_out(self, qpos):
        m = self.rig.model
        out = np.zeros(qpos.shape[0])
        side = self.rig.side
        for key, jn in (("mcp", f"{side}_thumb_mcp_flex"), ("ip", f"{side}_thumb_ip_flex")):
            j = self.rig.jid(jn)
            if j < 0:
                continue
            v = np.degrees(qpos[:, m.jnt_qposadr[j]])
            lo, hi = THUMB_WIN[key]
            out = np.maximum(out, np.maximum(lo - v, v - hi))
        return np.maximum(out, 0.0)

    @staticmethod
    def _tilt_deg(quat):
        # angle between the object's z axis and world z
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        zz = 1 - 2 * (x * x + y * y)
        return np.degrees(np.arccos(np.clip(zz, -1, 1)))

    @staticmethod
    def _qmat(q):
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                         np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                         np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)

    def _rel(self, s):
        Rh = s["hand_mat"]
        p = np.einsum("wji,wj->wi", Rh, s["obj_pos"] - s["hand_pos"])
        Ro = np.einsum("wji,wjk->wik", Rh, self._qmat(s["obj_quat"]))
        return p, Ro

    def _set_ref(self, s, mask):
        p, R = self._rel(s)
        if self.ref_rel is None:
            self.ref_rel = (p.copy(), R.copy())
        else:
            self.ref_rel[0][mask] = p[mask]
            self.ref_rel[1][mask] = R[mask]

    def _rel_change(self, s):
        p, R = self._rel(s)
        dp = np.linalg.norm(p - self.ref_rel[0], axis=1)
        dR = np.einsum("wji,wjk->wik", self.ref_rel[1], R)
        ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        return dp, ang

    # ---- outcome --------------------------------------------------------------------------------------------------
    def result(self):
        m = self.m
        gl = np.array(self.gl_samples)            # (T, W)
        msk = np.array(self.gl_mask)
        glm = np.full(self.W, np.nan)
        for w in range(self.W):
            v = gl[msk[:, w], w]
            if len(v):
                glm[w] = float(np.median(v))
        m["grip_load"] = glm
        lifted = (m["z_lift"] >= 0.08) & (m["support_lift"] < 0.05 * self.mass_of() * G)
        held = lifted & (m["z_hold"] >= 0.05)
        shaken = held & (m["z_end"] >= 0.05) & (m["slip_mm"] < 40) & (m["slip_deg"] < 30)
        m["lifted"], m["held"], m["shaken"] = lifted.astype(float), held.astype(float), shaken.astype(float)
        # stage score with continuous shaping (digits on at the end of the closure, lift / hold / end heights)
        S = (0.5 * m["n_seg"] / 6.0 + 0.5 * m["contact_ok"] + 1.0 * np.clip(m["z_lift"] / 0.08, 0, 1)
             + 2.0 * np.clip(m["z_hold"] / 0.05, 0, 1) * (m["z_lift"] > 0.02) + 4.0 * shaken)
        g = np.nan_to_num(glm, nan=0.0)
        pen_g = np.where(held, np.maximum(0.0, np.log(np.maximum(g, 1e-3) / GL_BAND[1]))
                         + np.maximum(0.0, np.log(GL_BAND[0] / np.maximum(g, 1e-3))), 0.0)
        pen = (1.0 * pen_g + 0.5 * np.minimum(m["pushed_mm"] / 20.0, 1.0) + 0.5 * np.minimum(m["slip_mm"] / 20.0, 1.0)
               + 0.5 * np.minimum(m["thumb_out_deg"] / 20.0, 1.0) + 0.3 * np.minimum(m["hand_table_N"] / 20.0, 1.0))
        sc = S - pen
        m["unstable"] = (~np.isfinite(sc)).astype(float)          # a world whose state went NaN (counted, scored low)
        m["score"] = np.where(np.isfinite(sc), sc, -2.0)
        return m["score"], m

    def candidate_scores(self):
        sc, m = self.result()
        return sc.reshape(self.N, self.K).mean(axis=1), {k: v.reshape(self.N, self.K) for k, v in m.items()}


def to_tune(theta_unit, prior: Prior, side: str = "R") -> dict:
    """The power family's TUNE overrides for one candidate (unit vector), for `hgb grasptest --tune`."""
    x = dict(zip(PNAMES, from_unit(theta_unit)))
    tilts = np.array(prior.tilts, float)
    tilt = float(tilts[np.abs(tilts - x["tilt"]).argmin()])
    rec = prior.shape(tilt)["recipe"]
    eff = prior.shape(tilt)["efforts"]
    S = side
    return {"az_offset": round(x["az_off"], 2), "h": round(float(prior.d["meta"]["h"]) + x["dh"], 4),
            "standoff": round(x["standoff"], 4), "reach_kw": {"lead": LEAD, "approach_v_max": round(x["v_app"], 3)},
            "seek_mm_s": round(1000 * x["seek_v"], 1), "tilt_deg": tilt,
            "shape_kw": {"thumb_from": round(x["thumb_from"], 3), "fingers_by": round(x["fingers_by"], 3),
                         "squeeze_from": round(x["fingers_by"], 3),
                         "squeeze": round(float(rec["squeeze"]) * x["sq_f"], 4),
                         # the shape's thumb squeeze is squeeze x thumb_squeeze (hand.py _wrap): keep the rig's thumb delta
                         "thumb_squeeze": round(float(rec["thumb_squeeze"]) * x["sq_t"] / max(x["sq_f"], 0.05), 4)},
            "grasp_kw": {"close_T": round(x["close_T"], 3), "press_max": round(x["press"], 4),
                         "efforts": {f"{S}_thumb": round(x["e_t"], 3), f"{S}_index": round(0.67 * x["e_f"], 3),
                                     f"{S}_middle": round(x["e_f"], 3), f"{S}_ring": round(x["e_f"], 3),
                                     f"{S}_little": round(x["e_f"], 3)}},
            "thumb_open_deg": round(x["thumb_open"], 2),
            "_rig_only": {"e_fh": round(x["e_fh"], 3), "e_th": round(x["e_th"], 3)}}
