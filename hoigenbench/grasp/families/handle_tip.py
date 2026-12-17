"""The lever-tip lateral pinch for a lever that points at the user (the single-lever faucet), opt-in.

The catalog's first grasp for faucet_lever_single is Feix 16 "lateral pinch / push the lever up with the fingers"; the
family's default for levers is the bar wrap, which drapes the hand over the faucet lever's side with the wrist ~12 cm
above it (0 / 20 held-out, IK residual ~40 mm at the grasp). Here the hand takes the lever's free end the way a key
is held: the hand in the handshake orientation (radial side up, fingers pointing along the lever toward the pivot), the
index curled under the lever near its tip, the thumb pad on top; the other fingers curled beside the index. The index
pushes the lever up (open), the thumb pushes it down (close).

Selected with the handle family's TUNE lever_grasp="tip". Keys lt_* (LT_TUNE below) are this grasp's; each lt_X is
passed to the knob lateral skills as kl_X (the key grip's skills are shared: KnobLateralGrasp / Hold / Release with the
lever's directions). Everything else (Actuate, the protocol) is the family's.

Steps: Reach to the planned pose moved lt_b0 back along the lever (toward the user) and lt_side_gap below it ->
LeverTipGrasp: slide forward along the lever lt_b0 (the tip enters between the thumb and the index), rise until the
index presses the lever (the seat), close the thumb onto the top -> KnobLateralHold (the thumb's effort regulated to
grip_margin x the cartridge's friction torque / the index's lever arm) -> Actuate (the family's) -> LeverTipRelease
(thumb open, the hand down by gap + 3 mm, back along the lever by b0 + 30 mm).
All numbers are chosen (no source for a person's pinch placement on a faucet lever)."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.grasp import api
from hoigenbench.grasp.families import handle as H
from hoigenbench.skills.executor import Step
from hoigenbench.skills.hand import HandShape
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, Reach, ex, keep_outs, write
from hoigenbench.skills.transport import Carry

VERSION = "0.3"                                         # 0.3 (2026-11-16): lt_fd_trunk=False by default
try:                                                    # this module's own sha (the family's sha hashes handle.py only)
    import hashlib as _hl
    from pathlib import Path as _P
    SHA = _hl.sha256(_P(__file__).read_bytes()).hexdigest()[:12]
except Exception:                                       # noqa: BLE001
    SHA = None
LT_TUNE = dict(
    lt_stations=(-0.028, -0.018),   # m: the index contact along the lever from its tip-end centre (toward the pivot < 0)
    lt_alphas=(-15.0, 0.0, 15.0, 30.0),   # deg: the forearm pitched (+: the wrist below the fingers)
    lt_betas=(-25.0, 0.0, 25.0),    # deg: the hand rolled about the forearm
    lt_yaws=(0.0,),                 # deg: the forearm turned about the vertical (+: toward the midline for R); (-20, 0, 20) = x3 time
    lt_rot_bound_deg=25.0, lt_nfev=400, lt_ik_top=8, lt_arc_step_deg=8.0, lt_clear_m=0.002,
    lt_fist_mcp_deg=70.0, lt_fist_curl=0.75, lt_index_mcp_deg=45.0, lt_index_curl=0.55,
    lt_pre_thumb_clear_m=0.010,     # m: every thumb capsule this far off the lever in the preshape (the approach is
                                    # lt_side_gap lower; the planned 2 mm let the thumb strike the lever)
    lt_app_clear_m=0.005,           # m: a plan whose approach pose (preshape, gap below) brings a non-index capsule
                                    # nearer the lever than this ranks after every clear one
    lt_thumb_open_m=0.022,          # m: the preshape's thumb pad above the lever's top (the tip slides in under it)
    lt_squeeze_m=0.012,             # m: the squeezed thumb target inside the lever (the effort caps the force)
    lt_b0=0.04,                     # m: the reach ends this far back along the lever (toward the user)
    lt_seek_mm_s=40.0, lt_touch_N=1.5, lt_press_m=0.0,
    lt_side_gap=0.004,              # m: the approach keeps the index this far under the lever; the seat closes it
    lt_seat_mm_s=10.0, lt_seat_N=0.5, lt_seat_extra=0.010,
    lt_close_T=0.5, lt_close_squeeze=1.0, lt_hold_squeeze=1.0,
    lt_effort_thumb=0.12, lt_effort_thumb_min=0.06, lt_effort_thumb_max=0.40, lt_effort_index=0.10, lt_effort_fist=0.06,
    lt_grip_floor_N=2.0, lt_lose_s=0.8, lt_lost_any=True,
    lt_grip_margin=1.0,             # the hold's grip goal = max(floor, this x the cartridge's friction / the index's lever
                                    # arm): the index lifts by pushing (no friction grip needed); a firm thumb fought the
                                    # lift (thumb 4-5 N down while the index pushed 6-8 N up)
    lt_corr_clip=False,             # Actuate's corrections stop at the joint's range (the family's actuate_corr_clip)
    lt_arc_q=None,                  # rad: the arc checked for reach (None: the protocol's other end)
    lt_relax_a=0.85,                # while the lever is lifted the thumb (pushed down: the index) eases to this aperture of
                                    # the closure (1 = the contact posture; ~3 mm off the lever), so it does not fight
                                    # the digit that drives the lever (the thumb's 3 N stalled the lift at 4 deg)
    lt_relax_T=0.2,                 # s: the aperture's ramp
    lt_effort_thumb_push=0.25,      # the thumb's effort floor while it pushes the lever down
    lt_push_cap_N=None,             # opt-in (N): while the lever moves, the driving digit's force above this backs the
                                    # hand off (an offset on the arm's command against the motion; ArmDriver.press)
    lt_push_backoff_mm_s=40.0, lt_push_backoff_max_m=0.025,
    lt_rot_frac=0.0,                # the hand turns by this fraction of the lever's rotation; the pinch point (on the
                                    # lever's axis at the index contact) keeps the arc (Actuate actuate_rot_point)
    # opt-in (lt_force_drive): the lift / push-down driven by the driving digit's force instead of a position arc
    # (LeverTipForceActuate): the commanded joint displacement q_c advances at lt_fd_vmax_mps x (1 - F / lt_fd_F_N)
    # (backs off when F > target), never more than lt_fd_lead_m ahead of the lever (at the pinch's radius); the opposite
    # digit opens until it presses < lt_fd_free_N (LeverTipHold). All numbers chosen (see the class).
    lt_force_drive=False,
    lt_fd_F_N=6.0,                  # N: the driving digit's force target (the cartridge needs ~3 N at the tip: 0.30 N m
                                    # / ~0.095 m; target = 2x, chosen)
    lt_fd_vmax_mps=0.10,            # m/s at the pinch: the command's top speed (the arc's ~0.05 m/s mean at F = target/2)
    lt_fd_tau_s=0.08,               # s: the command speed's first-order filter (no stop-go steps)
    lt_fd_lead_m=0.020,             # m: the command at most this far ahead of the lever along the arc
    lt_fd_lead_push_m=0.045,        # m: the lead while pushing down (None: lt_fd_lead_m); the thumb is soft (~0.1 N/mm):
                                    # dev 1-8: 0.045 lifted the close's stalls (thumb 3 N at 0.020)
    lt_fd_back_m=0.004,             # m: ... and at most this far behind it (when F > target the hand backs off)
    lt_fd_extra_s=2.5,              # s: FAILED this long after the nominal time if the lever is not at the target
    lt_fd_free_N=1.0,               # N: the opposite digit's force above this opens it further (aperture rate below)
    lt_fd_a_min=0.0, lt_fd_a_rate=1.5,   # the opposite digit's aperture floor (1 = contact posture) and its rate (/s)
    lt_fd_effort_push=0.6, lt_fd_effort_lift=0.3,
    lt_fd_stiff_push=1.5,           # the hand's stiffness channel while the thumb pushes down (1 = default; range max)   # the driving digit's effort floor (thumb down / index up)
    lt_fd_hold_N=3.0, lt_fd_hold_lo_N=0.5,
    lt_fd_squeeze_N=4.0,            # N: the opposite side pressing more than this opens the driving digit  # N: while the lever does not move, a digit pressing more opens, less closes
    # opt-in (lt_fd_ramp, with lt_force_drive): while the lever stays still with F near the target, the target ramps
    # up at lt_fd_ramp_rate_Nps, capped by the derived pinch band: summed pinch <= lt_fd_band_hi x F_req with
    # F_req = the lever's rig torque / the pinch's radius; it decays back to lt_fd_F_N once the lever moves again
    # (LeverTipForceActuate._target). Before: 5 / 40 lifts stalled at F = 6 N, the lever creeping < 1 mm/s.
    lt_fd_ramp=False,
    lt_fd_tau_lift_Nm=0.36, lt_fd_tau_push_Nm=0.24,   # N m: the faucet's rig torque (the faucet rig, faucet_v2: the
                                    # breakaway torque up / down = frictionloss 0.30 (Sedal / Genebre 0.20-0.40) +- the
                                    # lever's weight moment); used only for the cap
    lt_fd_band_lo=1.2, lt_fd_band_hi=3.0,   # the per-digit grip/load ratio's band (Westling & Johansson 1984)
    lt_fd_ramp_rate_Nps=4.0,        # N/s: the target's ramp (chosen)
    lt_fd_ramp_still_mps=0.005,     # m/s at the pinch: slower counts as still (chosen; the stalls crept < 0.001)
    lt_fd_ramp_still_s=0.25,        # s: still this long with F >= 0.8 x target before the ramp starts (chosen)
    lt_fd_ramp_lead_max_m=None,     # m (None = off; with lt_fd_ramp): while the lever is still with F < 0.8 x target
                                    # and the command at its lead, the lead grows at lt_fd_ramp_lead_mps up to this (the
                                    # digit under the lever is a soft servo, ~0.1 N/mm: 9 / 40 fresh lifts stalled
                                    # at the 20 mm lead with F 1-2 N); it shrinks back once the lever moves
    lt_fd_ramp_lead_mps=0.02,       # m/s: the lead's growth (chosen)
    # with lt_force_drive: False = the force drive moves the arm alone (the trunk keeps its targets). With
    # the trunk in the IK the hand's lead went into the trunk's servo lag (dev L 8, fd8: arm joints within 0.01 rad of
    # their targets, the trunk 0.015-0.028 rad per joint behind: the wrist ~20 mm short of its command at F ~0).
    # Default False since 0.3 (2026-11-16: part of the faucet tip recipe FAUCET_TIP_RECIPE; paired
    # held-out 120 R+L 65 -> 78, sign test p 0.047). It acts only with lt_force_drive (the position arc ignores it).
    lt_fd_trunk=False,
)


# 2026-11-15 / 2026-11-16: the faucet's tip recipe, the handle family's TUNE overrides for a
# single-lever faucet (faucet_lever_single). lt_fd_trunk=False is LT_TUNE's default since 0.3, listed for clarity.
# Held-out (both hands, paired with the force drive + trunk): 101-140 53/80, 141-160 25/40.
FAUCET_TIP_RECIPE = {"lever_grasp": "tip", "lt_force_drive": True, "lt_fd_trunk": False}


def tune_lt(T: dict) -> dict:
    """T with LT_TUNE's defaults under it and every lt_X copied to kl_X (for the shared key-grip skills)."""
    T2 = {**LT_TUNE, **T}
    T2.update({"kl_" + k[3:]: v for k, v in T2.items() if k.startswith("lt_")})
    T2["grip_margin"] = float(T2["lt_grip_margin"])
    T2["actuate_corr_clip"] = bool(T2["lt_corr_clip"])
    return T2


def lever_tip_frame(ctx, name: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(origin = the centre of the lever's tip-end sphere, RF = [e_s, e_u, e_z], grip length, radius): e_z along the
    lever from the pivot to the tip, e_u world up made normal to it, e_s = e_u x e_z. From the measured handle pose."""
    o, RB, L, rb = H.bar_frame(ctx, name)
    ez = RB[:, 2]
    up = np.array([0.0, 0.0, 1.0])
    tu = ((H.fixture_const(ctx, name) or {}).get("adapted") or {}).get("tip_up_world")
    if tu is not None:
        # an adapted lever turning about the vertical (cam lock, twin faucet): 'up' = the free end's direction of
        # motion at +q, so the index (under = behind the motion) drives it and the thumb holds the other side
        up = np.asarray(tu, float)
    eu = up - ez * float(up @ ez)
    eu /= max(float(np.linalg.norm(eu)), 1e-9)
    es = np.cross(eu, ez)
    return o + ez * (L - rb), np.c_[es, eu, ez], float(L), float(rb)


class LeverTipPlanner:
    """Least squares over the hand pose (in the lever-tip frame F) and the thumb / index joints, as the knob lateral
    planner: the index's middle / distal segments touch the lever's underside at the station, the thumb pad sits
    thumb_open above its top opposite the index contact (pad normal within 25 deg of down), the rest of the hand clears
    the lever, the hub, the post, the mount plate and the table by lt_clear_m; the forearm within 55 deg of the shoulder
    direction; joint priors."""

    def __init__(self, ctx, side: str, name: str, T: dict):
        self.ctx, self.S, self.name, self.T = ctx, side, name, T
        pF, RF, L, rb = lever_tip_frame(ctx, name)
        self.pF, self.RF, self.L, self.rb = pF, RF, L, rb
        self.glen = L - rb
        ob = H.bar_obstacles(ctx, name)
        # the bar wrap's 'face' (a plane under the faucet lever) is dropped: this grip's fingers curl under the lever
        self.ob = {"bar": ob["bar"], "posts": ob["posts"], "planes": list(ob["planes"][1:])}
        hm = ctx.hands[side]
        self.hm, S = hm, side
        self.keys = [f"{S}_{j}" for j in H.THUMB_J] + [f"{S}_index_{j}" for j in H.KL_IJ]
        m6 = math.radians(6.0)
        self.lo = np.array([hm.lo[k] + m6 for k in self.keys])
        self.hi = np.array([hm.hi[k] - m6 for k in self.keys])
        qb = dict(hm.relaxed())
        for f in ("middle", "ring", "little"):
            qb[f"{S}_{f}_mcp_flex"] = math.radians(T["lt_fist_mcp_deg"])
            k = f"{S}_{f}_curl"
            qb[k] = hm.lo[k] + T["lt_fist_curl"] * (hm.hi[k] - hm.lo[k])
        qb[f"{S}_index_mcp_flex"] = math.radians(T["lt_index_mcp_deg"])
        k = f"{S}_index_curl"
        qb[k] = hm.lo[k] + T["lt_index_curl"] * (hm.hi[k] - hm.lo[k])
        self.q_base = qb
        A, B, r, names = H.hand_caps(ctx, side, qb)
        self.names = names
        Sx = "Right" if side == "R" else "Left"
        self.Sx = Sx
        self.i_idx = [k for k, n in enumerate(names) if n in (f"{Sx}HandIndex2", f"{Sx}HandIndex3")]
        self.i_idx_all = [k for k, n in enumerate(names) if n.startswith(f"{Sx}HandIndex") and not n.startswith(f"{Sx}HandIndex1")]
        self.i_thumb = [k for k, n in enumerate(names) if n.startswith(f"{Sx}HandThumb3")]
        self.i_other = [k for k in range(len(names)) if k not in self.i_idx_all and k not in self.i_thumb]
        self.i_thumb_all = [k for k, n in enumerate(names) if n.startswith(f"{Sx}HandThumb")]
        ci = H._pad_point(A, B, r, names, Sx, "Index4")[0]
        iL = [k for k, n in enumerate(names) if n == f"{Sx}HandPinky4_pad"]
        self.radial_h = np.array([0.0, 1.0, 0.0]) * float(np.sign(ci[1] - A[iL].mean(axis=0)[1]))
        self.wrist_h = np.array([1.0, 0, 0]) if side == "R" else np.array([-1.0, 0, 0])
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self.sh_F = RF.T @ (np.asarray(ctx.kin.shoulder(side), float) - pF)

    def q_of(self, xd) -> dict:
        q = dict(self.q_base)
        q.update(dict(zip(self.keys, (float(v) for v in xd))))
        return q

    def geom(self, x, R0, q=None):
        """Hand capsules sampled in F (Pk [n, 7, 3]), radii, the thumb pad (centre, normal, radius) in F, R (hand -> F),
        q, and the capsules' world end points (for the obstacle clearances)."""
        p = x[:3]
        R = ex(x[3:6]) @ R0
        q = self.q_of(x[6:]) if q is None else q
        A, B, r, names = H.hand_caps(self.ctx, self.S, q)
        s = np.linspace(0, 1, 7)
        Pk = p + (A[:, None, :] + s[None, :, None] * (B - A)[:, None, :]) @ R.T
        c, n, rt = H._pad_point(A, B, r, names, self.Sx, "Thumb3")
        Rw = self.RF @ R
        pw = self.pF + self.RF @ p
        return Pk, r, (p + R @ c, R @ n, rt), R, q, pw + A @ Rw.T, pw + B @ Rw.T

    def index_contact(self, Pk, r):
        """(signed gap to the lever's surface, the contact point in F, segment index) of the index segment nearest the
        lever's axis (the z axis of F, -glen <= z <= 0)."""
        best = None
        for k in self.i_idx:
            P = Pk[k]
            zc = np.clip(P[:, 2], -self.glen, 0.0)
            d = np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2 + (P[:, 2] - zc) ** 2) - r[k] - self.rb
            j = int(np.argmin(d))
            if best is None or d[j] < best[0]:
                best = (float(d[j]), P[j].copy(), k)
        return best

    def residuals(self, x, R0, z_st, thumb_open=0.0, x_fixed=None):
        T = self.T
        if x_fixed is not None:
            x = np.r_[x_fixed[:6], x, x_fixed[11:]]
        Pk, r, (ct, nt, rt), R, q, AW, BW = self.geom(x, R0)
        rb = self.rb
        e = []
        if x_fixed is None:
            sI, pI, kI = self.index_contact(Pk, r)
            e.append(sI * 1e3)                                   # the index touches the lever
            e.append(1e3 * (pI[2] - z_st))                       # at the station
            rad = math.hypot(pI[0], pI[1])
            e.append(30.0 * (pI[0] / max(rad, 1e-6)))            # under it (not beside it)
            e.append(2e3 * max(0.0, pI[1]))
            self._zI = float(pI[2])
        rad_t = math.hypot(ct[0], ct[1])
        e.append((rad_t - (rb + rt + thumb_open)) * 1e3)          # the thumb pad on / above the top
        e.append(30.0 * ct[0] / max(rad_t, 1e-6))
        e.append(2e3 * max(0.0, -ct[1]))
        ang = math.degrees(math.acos(float(np.clip(nt @ np.array([0.0, -1.0, 0.0]), -1, 1))))
        e.append(1.5 * max(0.0, ang - 25.0))
        e.append(0.5e3 * (ct[2] - getattr(self, "_zI", z_st)))   # opposite the index contact
        e.append(2e3 * max(0.0, ct[2] - (-0.004)))               # on the lever (not past its end)
        dbar, dpost, dpl = H._clearances(AW, BW, r, self.ob)
        cl = float(T["lt_clear_m"])
        o, ii, it = self.i_other, self.i_idx_all, self.i_thumb
        th_t = -0.0015 if thumb_open <= 0 else cl
        pen = np.r_[np.maximum(0, cl - dbar[o]), np.maximum(0, cl - dpost[o]), np.maximum(0, cl - dpl[o]),
                    np.maximum(0, -0.001 - dbar[ii]), np.maximum(0, cl - dpost[ii]), np.maximum(0, cl - dpl[ii]),
                    np.maximum(0, th_t - dbar[it]), np.maximum(0, cl - dpost[it]), np.maximum(0, cl - dpl[it])]
        e.extend(3e3 * pen)
        if thumb_open > 0:                                      # the preshape: the whole thumb well off the lever
            e.extend(3e3 * np.maximum(0, float(T.get("lt_pre_thumb_clear_m", cl)) - dbar[self.i_thumb_all]))
        if x_fixed is None:
            w = R @ self.wrist_h
            u_sh = self.sh_F - x[:3]
            u_sh = u_sh / max(float(np.linalg.norm(u_sh)), 1e-9)
            e.append(20.0 * max(0.0, math.cos(math.radians(55.0)) - float(w @ u_sh)))
        for j, (wl, wh) in (("thumb_mcp_flex", (-9.0, 30.0)), ("thumb_ip_flex", (-15.0, 45.0))):
            v = math.degrees(q[f"{self.S}_{j}"])
            e.append(0.5 * (max(0.0, wl + 3 - v) + max(0.0, v - wh + 3)))
        xd0 = np.array([self.q_base.get(k, 0.0) for k in self.keys])
        e.extend(0.1 * (x[6:] - xd0) / math.radians(20.0))
        return np.asarray(e, float)

    def init(self, z_st, alpha_deg, beta_deg=0.0, yaw_deg=0.0):
        a = math.radians(alpha_deg)
        w_k = np.array([0.0, -math.sin(a), math.cos(a)])         # the forearm direction (fingers -> wrist), toward the user
        rad_k = np.array([0.0, math.cos(a), math.sin(a)])       # the radial side up
        Rb = np.c_[self.wrist_h, self.radial_h, np.cross(self.wrist_h, self.radial_h)]
        Rk = np.c_[w_k, rad_k, np.cross(w_k, rad_k)]
        R0 = Rk @ Rb.T
        if beta_deg:
            R0 = H._rotv(w_k, math.radians(beta_deg)) @ R0
        if yaw_deg:
            sgn = 1.0 if self.S == "R" else -1.0
            R0 = H._rotv(np.array([0.0, 1.0, 0.0]), sgn * math.radians(yaw_deg)) @ R0
        A, B, r, names = H.hand_caps(self.ctx, self.S, self.q_base)
        k3 = [k for k, n in enumerate(names) if n == f"{self.Sx}HandIndex3"][0]
        c3 = 0.5 * (A[k3] + B[k3])
        tgt = np.array([0.0, -(self.rb + r[k3] + 0.001), z_st])
        return R0, tgt - R0 @ c3

    def solve(self, z_st, alpha_deg, beta_deg=0.0, yaw_deg=0.0):
        from scipy.optimize import least_squares
        R0, p = self.init(z_st, alpha_deg, beta_deg, yaw_deg)
        xd0 = np.clip(np.array([self.q_base.get(k, 0.0) for k in self.keys]), self.lo + 1e-6, self.hi - 1e-6)
        x0 = np.r_[p, 0, 0, 0, xd0]
        rbd = math.radians(float(self.T["lt_rot_bound_deg"]))
        blo = np.r_[p - 0.08, -rbd, -rbd, -rbd, self.lo]
        bhi = np.r_[p + 0.08, rbd, rbd, rbd, self.hi]
        res = least_squares(self.residuals, x0, args=(R0, z_st), bounds=(blo, bhi), diff_step=1e-3,
                            max_nfev=int(self.T["lt_nfev"]),
                            x_scale=np.r_[0.01, 0.01, 0.01, 0.1, 0.1, 0.1, np.full(len(self.keys), 0.2)])
        e = self.residuals(res.x, R0, z_st)
        return dict(x=res.x, R0=R0, z_st=z_st, alpha=alpha_deg, beta=beta_deg, yaw=yaw_deg, fit=float(np.max(np.abs(e))))

    def thumb_solve(self, s: dict, thumb_open: float) -> dict:
        from scipy.optimize import least_squares
        x = s["x"]
        Pk, r, _, _, _, _, _ = self.geom(x, s["R0"])
        self._zI = float(self.index_contact(Pk, r)[1][2])
        lo, hi = self.lo[:5], self.hi[:5]
        rr = least_squares(self.residuals, np.clip(x[6:11], lo + 1e-6, hi - 1e-6), args=(s["R0"], s["z_st"], thumb_open, x),
                           bounds=(lo, hi), diff_step=1e-3, max_nfev=200)
        return self.q_of(np.r_[rr.x, x[11:]])

    def world_pose(self, s: dict) -> Pose:
        R = ex(s["x"][3:6]) @ s["R0"]
        return Pose(self.pF + self.RF @ s["x"][:3], self.RF @ R)


def plan_lever_tip(ctx, side: str, name: str, T: dict) -> dict:
    pl = LeverTipPlanner(ctx, side, name, T)
    c = H.fixture_const(ctx, name)
    j = c["joint"]
    q_now = H.joint_q(ctx, name)
    lo, hi = j["range"]
    qa = T.get("lt_arc_q")
    if qa is None:
        qa = H.q_open_for(c) if abs(q_now - float(j["q_closed"])) < math.radians(10.0) else float(j["q_closed"])
    qa = float(np.clip(float(qa), lo, hi))
    n_st = max(1, int(math.ceil(abs(qa - q_now) / math.radians(float(T["lt_arc_step_deg"])))))
    dqs = [i * (qa - q_now) / n_st for i in range(n_st + 1)]
    ax, piv = np.asarray(j["axis_world"], float), np.asarray(j["pivot_world"], float)
    sols = [pl.solve(z, a, b, y) for z in T["lt_stations"] for a in T["lt_alphas"] for b in T["lt_betas"]
            for y in T["lt_yaws"]]
    sols.sort(key=lambda s: s["fit"])
    ko = keep_outs(ctx, side, exclude=(name,))
    rows, best = [], None
    kin = ctx.kin
    back = float(T["lt_b0"]) * pl.RF[:, 2] - float(T["lt_side_gap"]) * pl.RF[:, 1]
    frac = float(T["lt_rot_frac"]) if T.get("lt_rot_frac") is not None else 1.0
    for s in sols[:int(T["lt_ik_top"])]:
        P = pl.world_pose(s)
        q = pl.q_of(s["x"][6:])
        Pk, r, _, _, _, _, _ = pl.geom(s["x"], s["R0"], q)
        g0 = pl.pF + pl.RF[:, 2] * float(pl.index_contact(Pk, r)[1][2])     # the pinch point on the lever's axis
        prev, worst, ok_all, errs = None, 0.0, True, []
        poses = [Pose(P.p + back, P.R)]
        for dq in dqs:
            Rq, Rp = H._rotv(ax, dq), H._rotv(ax, frac * dq)
            poses.append(Pose(piv + Rq @ (g0 - piv) + Rp @ (P.p - g0), Rp @ P.R))
        for Pq in poses:
            if prev is None:
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
            else:
                kin.d.qpos[:] = prev.qpos
                kin._fk()
            try:
                sol = kin.reachable(side, Pq, trunk=True, keep_out=ko, margin_deg=4.0, iters=120, hand_q=q)
            except Exception:                           # noqa: BLE001
                ok_all, worst = False, max(worst, 50.0)
                break
            prev = sol
            cst = H._arm_posture_cost(ctx, side, sol) + (0.0 if sol.ok else 10.0 + 100.0 * float(sol.pos_err_m))
            worst, ok_all = max(worst, cst), ok_all and bool(sol.ok)
            errs.append(round(sol.pos_err_m * 1e3, 1))
        kin.sync(ctx.obs["mj_qpos"])
        # the approach: the preshape (thumb opened) at the planned pose lt_side_gap lower
        s["q_pre"] = pl.thumb_solve(s, float(T["lt_thumb_open_m"]))
        xa = np.array(s["x"], float).copy()
        xa[1] -= float(T["lt_side_gap"])
        _, ra, _, _, _, AWa, BWa = pl.geom(xa, s["R0"], s["q_pre"])
        dbar_a = H._clearances(AWa, BWa, ra, pl.ob)[0]
        app = float(np.min(dbar_a[pl.i_other + pl.i_thumb]))
        clear_ok = app >= float(T["lt_app_clear_m"])
        key = (0 if (ok_all and clear_ok) else 1 if ok_all else 2, worst + s["fit"] / 3.0)
        rows.append({"z_mm": round(s["z_st"] * 1e3), "alpha": s["alpha"], "beta": s["beta"], "yaw": s["yaw"],
                     "fit_mm": round(s["fit"], 2), "ok": ok_all, "worst": round(worst, 2), "ik_mm": errs,
                     "app_clear_mm": round(app * 1e3, 1)})
        if best is None or key < best[0]:
            best = (key, s)
    s = best[1]
    q_cl = pl.q_of(s["x"][6:])
    q_pre = s["q_pre"]
    q_sq = pl.thumb_solve(s, -float(T["lt_squeeze_m"]))
    P = pl.world_pose(s)
    hm = ctx.hands[side]
    keep = lambda qq: {k: float(v) for k, v in qq.items() if k in hm.lo}
    S = side
    eff = {f"{S}_{f}": float(T["lt_effort_fist"]) for f in ("middle", "ring", "little")}
    eff.update({f"{S}_index": float(T["lt_effort_index"]), f"{S}_thumb": float(T["lt_effort_thumb"])})
    shape = HandShape("pinch", S, pl.rb, {"lever_tip": True, "lateral": True, "gtype": 16}, (f"{S}_thumb", f"{S}_index"),
                      (f"{S}_middle", f"{S}_ring", f"{S}_little"), P.R.T @ (-pl.RF[:, 2]), q_open=keep(q_pre),
                      q_pre=keep(q_pre), q_closed=keep(q_cl), q_squeezed=keep(q_sq), efforts=eff, lo=dict(hm.lo),
                      hi=dict(hm.hi))
    Pk, r, th, R, q, AW, BW = pl.geom(s["x"], s["R0"], q_cl)
    sI, pI, kI = pl.index_contact(Pk, r)
    pIw = pl.pF + pl.RF @ pI
    lever_m = float(np.linalg.norm(np.cross(pIw - piv, ax)))
    return {"shape": shape, "sig": 1, "alpha": s["alpha"], "beta": s["beta"], "yaw": s["yaw"], "z_st": s["z_st"],
            "fit_mm": s["fit"], "P_rel": (pl.RF.T @ (P.p - pl.pF), pl.RF.T @ P.R), "rows": rows, "q_arc": qa,
            "index_contact_F_mm": [round(float(v) * 1e3, 1) for v in pI], "index_link": pl.names[kI],
            "lever_m": max(0.02, lever_m), "best_ok": bool(best[0][0] == 0), "app_clear_mm": next(
                (r["app_clear_mm"] for r in rows if r["alpha"] == s["alpha"] and r["beta"] == s["beta"]
                 and r["z_mm"] == round(s["z_st"] * 1e3) and r["yaw"] == s["yaw"]), None)}


class LeverTipGrasp(H.KnobLateralGrasp):
    """KnobLateralGrasp with the lever's directions: the slide goes forward along the lever (the tip enters the pinch),
    the seat rises until the index presses the lever's underside, then the thumb closes on its top."""
    name = "lever_tip_grasp"

    def _dirs(self, ctx):
        _, RF, _, _ = lever_tip_frame(ctx, self.obj)
        return -RF[:, 2], -RF[:, 1]


def _recapture(ctx, side: str) -> None:
    """The arm driver's next capture anchors the hand-handle relation afresh. ArmDriver.capture keeps an existing capture
    of the same object, so the open's anchor (taken at q = 0) carried into the hold and the close; with the hand not
    turning with the lever (lt_rot_frac 0) the hold then turned the hand by the lever's 25 deg and moved it ~5 cm off
    the lever (every trial lost the lever in bench_ahold)."""
    ArmDriver.of(ctx, side).obj = None


class LeverTipCarry(Carry):
    """skills.transport.Carry with a fresh capture (the protocol's hold on the handle)."""

    def start(self, ctx):
        _recapture(ctx, self.side)
        super().start(ctx)


class LeverTipActuate(H.Actuate):
    """The family's Actuate with a fresh capture; it posts the lever's direction (+1 up, -1 down) for LeverTipHold while
    it runs."""

    def start(self, ctx):
        _recapture(ctx, self.side)
        super().start(ctx)
        ctx.blackboard[f"lever_tip_dir_{self.obj}"] = int(np.sign(self.qt - self.q0))

    def stop(self, ctx):
        ctx.blackboard[f"lever_tip_dir_{self.obj}"] = 0
        sup = getattr(super(), "stop", None)
        if sup is not None:
            sup(ctx)


class LeverTipForceActuate(LeverTipActuate):
    """Opt-in lt_force_drive: the lever moved by the driving digit's force, not a position arc. The position arc
    turned every mismatch between the arc and the lever (a short slide, the lever turning inside the pinch, lag released
    at the stop) into 20-100 N in a stiff pinch (held-out: the summed pinch force peaked > 20 N in about half the
    trials, the lever needs ~3 N). Here the commanded joint displacement q_c (the family's arc pose at q_c, with
    actuate_rot_frac / actuate_rot_point as set) is an admittance on the driving digit's measured normal force F (the
    index and the rest of the hand under the lever while lifting; the thumb while pushing down):
        v_c -> lt_fd_vmax_mps x clip(1 - F / lt_fd_F_N, -1, 1)   (first-order, lt_fd_tau_s)
    q_c stays within [-lt_fd_back_m, +lt_fd_lead_m] of the measured q (at the pinch's radius) and within the lead past
    the target (the lever's stop: the force, not a position, then holds it there). No corrections. DONE when |q - qt| <=
    tol for max(0.1 s, hold_T); FAILED lt_fd_extra_s after the nominal time (the arc's length at half the top speed)."""

    def start(self, ctx):
        from hoigenbench.sim.objects.fixtures import handle_pose_at
        super().start(ctx)                                  # capture, the family's setup (its arc track is replaced)
        T = self.T
        drv = ArmDriver.of(ctx, self.side)
        self.fd_ref = (np.asarray(H.obj_pose(ctx, self.obj)[0], float), np.asarray(H.obj_pose(ctx, self.obj)[1], float))
        p_n, R_n = handle_pose_at(self.c, self.q0)
        self.fd_n = (np.asarray(p_n, float), np.asarray(R_n, float))
        self.fd_sg = 1.0 if self.qt >= self.q0 else -1.0
        piv = np.asarray(self.j["pivot_world"], float)
        ax = np.asarray(self.j["axis_world"], float)
        pt = self._rot_pt[0] if getattr(self, "_rot_pt", None) is not None else self.fd_ref[0]
        v = pt - piv
        self.fd_r = max(float(np.linalg.norm(v - ax * float(v @ ax))), 0.03)
        self.fd_qc, self.fd_v, self.fd_t0 = float(self.q0), 0.0, ctx.t
        self.fd_Fmax, self.fd_n_back = 0.0, 0
        self.fd_Ft, self.fd_vq, self.fd_still, self.fd_qp, self.fd_ramped = float(T["lt_fd_F_N"]), 0.0, 0.0, None, 0.0
        tau = float(T.get("lt_fd_tau_lift_Nm", 0.36) if self.fd_sg > 0 else T.get("lt_fd_tau_push_Nm", 0.24))
        self.fd_Freq = tau / self.fd_r                      # the tip force the lever needs at the pinch's radius
        self.fd_Fcap = max(self.fd_Ft, float(T.get("lt_fd_band_hi", 3.0)) * self.fd_Freq - float(T["lt_fd_free_N"]))
        Tn = abs(self.qt - self.q0) * self.fd_r / (0.5 * float(T["lt_fd_vmax_mps"]))
        self.t_end = ctx.t + Tn
        self.t_expected_end = self.t_end + self.hold_T
        self.t_ok = None
        drv.track = H.M.PoseTrack(*self._pose(self.fd_qc))
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="force_drive", q0=round(self.q0, 4),
                 q_target=round(self.qt, 4), r=round(self.fd_r, 4), T_nom=round(Tn, 3))

    def _pose(self, q: float):
        from hoigenbench.sim.objects.fixtures import handle_pose_at
        p_m, R_m = self.fd_ref
        p_n, R_n = self.fd_n
        p_i, R_i = handle_pose_at(self.c, q)
        dR = R_i @ R_n.T
        p_goal = p_m + (p_i - p_n) + (dR - np.eye(3)) @ (p_m - p_n)
        R_goal = dR @ R_m
        if self.T.get("actuate_rot_frac") is not None:
            R_goal = H._slerp_R(R_m, R_goal, float(self.T["actuate_rot_frac"]))
            if getattr(self, "_rot_pt", None) is not None:
                c0, p_o0, R_o0 = self._rot_pt
                piv = np.asarray(self.j["pivot_world"], float)
                p_goal = piv + dR @ (c0 - piv) - (R_goal @ R_o0.T) @ (c0 - p_o0)
        return p_goal, R_goal

    def drive_force(self, ctx) -> tuple[float, float, float, float]:
        """(F, the hand's torque on the lever about the hinge along the motion / the pinch's radius (N); the summed
        normal force (N, the squeeze); the thumb's and the rest's normal force). Contact force on the lever = +force x
        normal when the lever is the contact's second entity (MuJoCo: the normal points from geom1 to geom2)."""
        from hoigenbench.skills.reach import finger_of_link
        pre = H.hand_link(self.side)
        piv = np.asarray(self.j["pivot_world"], float)
        ax = np.asarray(self.j["axis_world"], float)
        tau, Fs, Fth = 0.0, 0.0, 0.0
        for c_ in ctx.obs.get("contacts") or []:
            if c_["b"] == self.obj and str(c_["a"]).startswith(pre):
                sgn, lk = 1.0, c_["a"]
            elif c_["a"] == self.obj and str(c_["b"]).startswith(pre):
                sgn, lk = -1.0, c_["b"]
            else:
                continue
            f = float(c_["force"])
            fv = sgn * f * np.asarray(c_["normal"], float)
            tau += float(np.cross(np.asarray(c_["point"], float) - piv, fv) @ ax)
            Fs += f
            if finger_of_link(self.side, lk) == "thumb":
                Fth += f
        return self.fd_sg * tau / self.fd_r, Fs, Fth, Fs - Fth

    def _target(self, ctx, q: float, F: float) -> float:
        """The driving force's target (N). lt_fd_F_N unless lt_fd_ramp: while the lever is still (its filtered
        speed at the pinch < lt_fd_ramp_still_mps) with F >= 0.8 x target for lt_fd_ramp_still_s, the target rises at
        lt_fd_ramp_rate_Nps up to fd_Fcap (the band's top x F_req minus the opposite digit's free force); once the
        lever moves on (faster than the still speed, along the motion) it falls back at the same rate."""
        T = self.T
        if not T.get("lt_fd_ramp"):
            return float(T["lt_fd_F_N"])
        dt = ctx.dt
        if self.fd_qp is not None and dt > 0:
            self.fd_vq += ((q - self.fd_qp) / dt - self.fd_vq) * min(1.0, dt / 0.1)
        self.fd_qp = q
        v_tip = self.fd_sg * self.fd_vq * self.fd_r
        still_v = float(T["lt_fd_ramp_still_mps"])
        self.fd_still = self.fd_still + dt if (abs(v_tip) < still_v and F >= 0.8 * self.fd_Ft) else 0.0
        rate = float(T["lt_fd_ramp_rate_Nps"]) * dt
        if self.fd_still >= float(T["lt_fd_ramp_still_s"]):
            if self.fd_Ft < self.fd_Fcap and self.fd_ramped == 0.0:
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="fd_ramp", q=round(q, 4),
                         F_req=round(self.fd_Freq, 2), F_cap=round(self.fd_Fcap, 2))
            self.fd_Ft = min(self.fd_Ft + rate, self.fd_Fcap)
            self.fd_ramped = max(self.fd_ramped, self.fd_Ft)
        elif v_tip > still_v:
            self.fd_Ft = max(self.fd_Ft - rate, float(T["lt_fd_F_N"]))
        return self.fd_Ft

    def _lead(self, ctx, q: float, F: float, lead_m: float) -> float:
        """The command's lead (m at the pinch). lead_m unless lt_fd_ramp with lt_fd_ramp_lead_max_m: while the
        lever is still (as in _target) with F < 0.8 x target and the last command at its lead, an extra lead grows at
        lt_fd_ramp_lead_mps up to the max; once the lever moves on it shrinks at the same rate. The admittance still
        backs the hand off when F passes the target, so the force stays bounded by the (ramped) target."""
        T = self.T
        if not (T.get("lt_fd_ramp") and T.get("lt_fd_ramp_lead_max_m")):
            return lead_m
        ex = getattr(self, "fd_lead_x", 0.0)
        v_tip = self.fd_sg * self.fd_vq * self.fd_r
        still = abs(v_tip) < float(T["lt_fd_ramp_still_mps"])
        at_lead = self.fd_sg * (self.fd_qc - q) * self.fd_r >= lead_m + ex - 0.002
        self.fd_lstill = (getattr(self, "fd_lstill", 0.0) + ctx.dt) if (still and F < 0.8 * self.fd_Ft and at_lead) \
            else 0.0
        rate = float(T["lt_fd_ramp_lead_mps"]) * ctx.dt
        top = max(float(T["lt_fd_ramp_lead_max_m"]) - lead_m, 0.0)
        if self.fd_lstill >= float(T["lt_fd_ramp_still_s"]):
            if ex == 0.0:
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="fd_lead", q=round(q, 4), F=round(F, 2))
            ex = min(ex + rate, top)
        elif v_tip > float(T["lt_fd_ramp_still_mps"]):
            ex = max(ex - rate, 0.0)
        self.fd_lead_x = ex
        return lead_m + ex

    def _diag(self, ctx, drv) -> dict:
        """The arm's tracking: the commanded wrist minus the measured one (mm, world; along the lever's motion at the
        pinch) and the IK residual (mm)."""
        try:
            ph = np.asarray(H.link_pose(ctx, H.hand_link(self.side))[0], float)
            ew = np.asarray(drv.wrist_cmd[0], float) - ph
            ax = np.asarray(self.j["axis_world"], float)
            piv = np.asarray(self.j["pivot_world"], float)
            a = np.cross(ax, ph - piv)
            a = self.fd_sg * a / max(float(np.linalg.norm(a)), 1e-9)
            return {"ew_mm": round(float(np.linalg.norm(ew)) * 1e3, 1), "ew_mot_mm": round(float(ew @ a) * 1e3, 1),
                    "ik_mm": round(float(drv.ik.pos_err_m) * 1e3, 1) if drv.ik is not None else None}
        except Exception:                               # noqa: BLE001  (diagnostics never break the skill)
            return {}

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return H.Status.DONE
        T, dt, sg, r = self.T, ctx.dt, self.fd_sg, self.fd_r
        q = H.joint_q(ctx, self.obj)
        F, Fs, Fth, Fo = self.drive_force(ctx)
        self.fd_Fmax = max(self.fd_Fmax, Fs)
        v_goal = float(T["lt_fd_vmax_mps"]) * float(np.clip(1.0 - F / self._target(ctx, q, F), -1.0, 1.0))
        self.fd_v += (v_goal - self.fd_v) * min(1.0, dt / max(float(T["lt_fd_tau_s"]), 1e-3))
        if self.fd_v < 0:
            self.fd_n_back += 1
        qc = self.fd_qc + sg * self.fd_v / r * dt
        lead_m = float(T["lt_fd_lead_m"]) if (sg > 0 or T.get("lt_fd_lead_push_m") is None) else float(T["lt_fd_lead_push_m"])
        lead_m = self._lead(ctx, q, F, lead_m)
        lead, back = lead_m / r, float(T["lt_fd_back_m"]) / r
        u = float(np.clip(sg * (qc - q), -back, lead))      # the command relative to the lever, along the motion
        u = min(u, sg * (self.qt - q) + lead)               # never more than the lead past the target
        qc = q + sg * u
        if sg * (qc - self.fd_qc) < 0 and self.fd_v > 0:     # the lever fell behind the clip: the speed restarts from 0
            self.fd_v = 0.0
        self.fd_qc = qc
        drv.track = H.M.PoseTrack(*self._pose(qc))
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", T["stiff_arm"])
        if ctx.t - getattr(self, "_t_fd", -1.0) >= 0.1 - 1e-9:
            self._t_fd = ctx.t
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="fd", q=round(q, 4), q_c=round(qc, 4),
                     F=round(F, 2), v=round(self.fd_v, 4), Fsum=round(Fs, 1), Fth=round(Fth, 1), Fo=round(Fo, 1),
                     **self._diag(ctx, drv), **({"Ft": round(self.fd_Ft, 2)} if T.get("lt_fd_ramp") else {}))
        ok = abs(q - self.qt) <= self.tol
        self.t_ok = (ctx.t if self.t_ok is None else self.t_ok) if ok else None
        if self.t_ok is not None and ctx.t - self.t_ok >= max(0.1, self.hold_T):
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="arrived", q=round(q, 4),
                     err=round(q - self.qt, 4), force_drive=True, F_max=round(self.fd_Fmax, 2),
                     T_s=round(ctx.t - self.fd_t0, 2), back_ticks=self.fd_n_back)
            return H.Status.DONE
        if ctx.t > self.t_end + float(T["lt_fd_extra_s"]) + self.hold_T:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="not_arrived", q=round(q, 4),
                     err=round(q - self.qt, 4), force_drive=True, F_max=round(self.fd_Fmax, 2))
            return H.Status.FAILED
        return H.Status.RUNNING


class LeverTipHold(H.KnobLateralHold):
    """KnobLateralHold; while the lever moves, the digit opposite the driving one eases to lt_relax_a (the thumb while the
    index lifts, the index while the thumb pushes down) and the pushing thumb's effort has a floor."""
    name = "lever_tip_hold"

    def start(self, ctx):
        super().start(ctx)
        self.a_th, self.a_ix = 1.0 + float(self.T["kl_hold_squeeze"]), 1.0 + float(self.T["kl_hold_squeeze"])
        self.d_prev, self.back = 0, 0.0

    def _cap(self, ctx, d: int) -> None:
        """lt_push_cap_N: the driving digit's force (the index lifting, the thumb pushing down) above the cap moves the
        arm's command back against the motion at lt_push_backoff_mm_s (at most lt_push_backoff_max_m); below half the
        cap it returns. The offset lives in ArmDriver.press, which a fresh capture (the next Actuate / hold) zeroes."""
        cap = self.T.get("lt_push_cap_N")
        if d != self.d_prev:
            self.back = 0.0
        self.d_prev = d
        if not cap or d == 0:
            return
        g = H._hand_seg_forces(ctx, self.side, self.obj, 0.05)
        Fd = (g.get("index", 0.0) + g.get("palm", 0.0)) if d > 0 else g.get("thumb", 0.0)
        rate = float(self.T["lt_push_backoff_mm_s"]) * 1e-3 * ctx.dt
        b0 = self.back
        if Fd > float(cap):
            self.back = min(self.back + rate, float(self.T["lt_push_backoff_max_m"]))
        elif Fd < 0.5 * float(cap):
            self.back = max(self.back - rate, 0.0)
        if self.back != b0:
            _, RF, _, _ = lever_tip_frame(ctx, self.obj)
            drv = ArmDriver.of(ctx, self.side)
            drv.press = drv.press - (self.back - b0) * d * RF[:, 1]

    def step(self, ctx):
        st = super().step(ctx)
        S, T = self.side, self.T
        d = int(ctx.blackboard.get(f"lever_tip_dir_{self.obj}", 0))
        self._cap(ctx, d)
        a_hold, a_rel = 1.0 + float(T["kl_hold_squeeze"]), float(T["lt_relax_a"])
        rate = (a_hold - a_rel) / max(float(T["lt_relax_T"]), 1e-3) * ctx.dt
        tth, tix = (a_rel if d > 0 else a_hold), (a_rel if d < 0 else a_hold)
        if T.get("lt_force_drive"):
            # the digits' apertures regulated on their own forces (the lever turning inside a pinch the hand does
            # not turn with squeezed it at 20-50 N). While the lever moves, the opposite digit opens
            # further while it presses > lt_fd_free_N and returns toward lt_relax_a below half that; the driving digit
            # keeps the hold's posture. While it does not move, each digit opens while it presses > lt_fd_hold_N and
            # closes toward the hold's posture while it presses < lt_fd_hold_lo_N (a light pinch: the cartridge's
            # friction holds the lever; the hold needs no squeeze)
            if not hasattr(self, "fd_a"):
                self.fd_a = {"thumb": a_hold, "index": a_hold}
            g = H._hand_seg_forces(ctx, S, self.obj, 0.05)
            ra = float(T["lt_fd_a_rate"]) * ctx.dt
            amin = float(T["lt_fd_a_min"])
            for dg, drv_d in (("thumb", -1), ("index", 1)):
                Fd = float(g.get(dg, 0.0))
                if d == 0:
                    hi_N, lo_N, top = float(T["lt_fd_hold_N"]), float(T["lt_fd_hold_lo_N"]), a_hold
                elif d == drv_d:                    # the driving digit: closes toward the hold's posture unless the
                    # opposite side is squeezed (> lt_fd_free_N: it holds its aperture; > lt_fd_squeeze_N: it opens);
                    # before: the closing thumb squeezed the lever against the index at 20 + 18 N on the push-down
                    th_ = float(g.get("thumb", 0.0))
                    Fopp = (float(sum(g.values())) - th_) if dg == "thumb" else th_
                    cur = self.a_th if dg == "thumb" else self.a_ix
                    if Fopp > float(T["lt_fd_squeeze_N"]):
                        self.fd_a[dg] = max(amin, cur - ra)
                    elif Fopp > float(T["lt_fd_free_N"]):
                        self.fd_a[dg] = cur
                    else:
                        self.fd_a[dg] = a_hold
                    continue
                else:
                    hi_N, lo_N, top = float(T["lt_fd_free_N"]), 0.5 * float(T["lt_fd_free_N"]), a_rel
                    self.fd_a[dg] = min(self.fd_a[dg], top)
                if Fd > hi_N:
                    self.fd_a[dg] = max(amin, self.fd_a[dg] - ra)
                elif Fd < lo_N:
                    self.fd_a[dg] = min(top, self.fd_a[dg] + ra)
            tth, tix = self.fd_a["thumb"], self.fd_a["index"]
            rate = max(rate, ra)
            # the driving digit closes at lt_fd_a_rate only (before: thumb and index pressed 27 + 27 N when the thumb
            # closed at the relax rate before the index had opened, at the push-down's start); opening stays fast
            r_th = (rate, ra) if d < 0 else (rate, rate)
            r_ix = (rate, ra) if d > 0 else (rate, rate)
            self.a_th += float(np.clip(tth - self.a_th, -r_th[0], r_th[1]))
            self.a_ix += float(np.clip(tix - self.a_ix, -r_ix[0], r_ix[1]))
        else:
            self.a_th += float(np.clip(tth - self.a_th, -rate, rate))
            self.a_ix += float(np.clip(tix - self.a_ix, -rate, rate))
        q = {}
        if self.a_th != a_hold:
            q.update({k: v for k, v in self.shape.at(self.a_th).items() if k.startswith(f"{S}_thumb")})
        if self.a_ix != a_hold:
            q.update({k: v for k, v in self.shape.at(self.a_ix).items() if k.startswith(f"{S}_index")})
        if q:
            write(ctx, q)
        if T.get("lt_force_drive"):                 # the driving digit can pass the force target (the arm's
            # admittance bounds the force). The hand's stiffness while the thumb pushes down: the thumb is a PD servo
            # whose force is its gain x the posture error, ~0.1 N/mm here (at 20 mm lead it pressed 3 N, the
            # lever needs ~4 N at the pinch; its effort cap did not bind)
            ctx.cmd.stiff(f"{S}_hand", float(T["lt_fd_stiff_push"]) if d < 0 else 1.0)
            if d < 0:
                ctx.cmd.effort(f"{S}_thumb", max(self.eff, float(T["lt_fd_effort_push"])))
            elif d > 0:
                ctx.cmd.effort(f"{S}_index", max(float(T["kl_effort_index"]), float(T["lt_fd_effort_lift"])))
        elif d < 0:
            ctx.cmd.effort(f"{S}_thumb", max(self.eff, float(T["lt_effort_thumb_push"])))
        return st


class LeverTipRelease(H.KnobLateralRelease):
    """KnobLateralRelease with the lever's directions: thumb open, the hand down off the lever, back toward the user."""
    name = "lever_tip_release"

    def _dirs(self, ctx):
        _, RF, _, _ = lever_tip_frame(ctx, self.obj)
        return -RF[:, 1], RF[:, 2]


def lever_tip_steps(obj: dict, name: str, side: str, ctx, T: dict) -> api.GraspSteps:
    import time as _time
    t0 = _time.perf_counter()
    T = tune_lt(T)
    plan = plan_lever_tip(ctx, side, name, T)
    shape = plan["shape"]
    p_rel, R_rel = plan["P_rel"]
    b0, gap = float(T["lt_b0"]), float(T["lt_side_gap"])
    ctx.mark(event="handle_plan", obj=name, side=side, grasp="lever_tip", alpha=plan["alpha"], beta=plan["beta"],
             yaw=plan["yaw"], z_st_mm=round(plan["z_st"] * 1e3, 1), fit_mm=round(plan["fit_mm"], 2),
             q_arc=round(plan["q_arc"], 3), rows=plan["rows"], index_contact_F_mm=plan["index_contact_F_mm"],
             index_link=plan["index_link"], lever_m=round(plan["lever_m"], 4), best_ok=plan["best_ok"], app_clear_mm=plan["app_clear_mm"],
             plan_s=round(_time.perf_counter() - t0, 2))

    def goal(cx):
        pF, RF, _, _ = lever_tip_frame(cx, name)
        return Pose(pF + RF @ p_rel + b0 * RF[:, 2] - gap * RF[:, 1], RF @ R_rel, {"kind": "lever_tip", "obj": name})
    S = side
    steps = [
        Step(f"{S}_reach", Reach(S, goal=goal, shape=shape, size=None, trunk=True, obj=name, standoff=0.04,
                                 lead=float(T["reach_lead"]), arrive_m=float(T["reach_arrive_m"]), tilt_fail_deg=1e9,
                                 **H._reach_kw(T)), lane=S),
        Step(f"{S}_hook", LeverTipGrasp(S, name, plan, T), lane=S, after=f"{S}_reach", overlap_s=0.15),
        Step(f"{S}_hold", LeverTipHold(S, name, shape, T, plan["lever_m"], lose_s=float(T["lt_lose_s"])),
             lane=f"{S}_hand", after=f"{S}_hook", until=api.hold_until(name)),
    ]

    def release(after: str) -> list:
        return [Step(f"{S}_release", LeverTipRelease(S, name, plan, T), lane=S, after=after, when=api.step_over(f"{S}_hold"))]
    T_all = T

    z_I = float(plan["index_contact_F_mm"][2]) * 1e-3

    def grip_point(cx):
        """The pinch on the lever's axis: the hand's contact points on the lever (force-weighted) projected onto the
        axis; the plan's index station without contacts (the slide stopped 12 mm short of the plan, the arc of
        the planned station then jammed the pinch at 40-50 N)."""
        pF, RF, L_, rb_ = lever_tip_frame(cx, name)
        pre = ("Right" if side == "R" else "Left") + "Hand"
        num, den = np.zeros(3), 0.0
        for c_ in cx.obs.get("contacts") or []:
            for a_, b_ in ((c_["a"], c_["b"]), (c_["b"], c_["a"])):
                if b_ == name and str(a_).startswith(pre):
                    num += float(c_["force"]) * np.asarray(c_["point"], float)
                    den += float(c_["force"])
        z = float(np.clip((num / den - pF) @ RF[:, 2], -(L_ - rb_), 0.0)) if den > 0.2 else z_I
        return pF + RF[:, 2] * z

    def act(n: str, q_target, *, after: str, T=None, hold_T: float = 0.0) -> list:
        tk = dict(T_all)
        if T_all.get("lt_rot_frac") is not None:
            tk.update(actuate_rot_frac=float(T_all["lt_rot_frac"]), actuate_rot_point=grip_point)
        cls = LeverTipForceActuate if T_all.get("lt_force_drive") else LeverTipActuate
        kw = {} if (cls is LeverTipActuate or T_all.get("lt_fd_trunk", LT_TUNE["lt_fd_trunk"])) else {"trunk": False}   # lt_fd_trunk
        return [Step(n, cls(side, name, q_target, tk, hold_T=hold_T, **kw), lane=side, after=after)]
    gs = api.GraspSteps(steps, f"{S}_hold", release, grasped_step=f"{S}_hook", grasp_type=16, shape=shape,
                        meta={"grasp": "lever_tip", "fit_mm": round(plan["fit_mm"], 2), "best_ok": plan["best_ok"],
                              "lever_tip_version": VERSION, "lever_tip_sha": SHA,
                              "actuate": act})
    gs.actuate = act

    def transport(n, goal, *, after, T=None, hold_T=0.0):
        from hoigenbench.grasp import protocol as PR
        return Step(n, LeverTipCarry(side, name, goal=goal, T=T, hold_T=hold_T, tol_m=PR.TOL_M, tol_deg=PR.TOL_DEG),
                    lane=side, after=after)
    gs.transport = transport
    return gs
