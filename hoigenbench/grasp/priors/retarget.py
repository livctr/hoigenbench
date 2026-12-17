"""Retarget a human hand pose (21 keypoints from MANO / SMPL-X / a dataset's 3D joints) to hand v3 joint targets.

    from hoigenbench.grasp.priors.retarget import HandRetargeter
    rt = HandRetargeter("R")                      # SMPL-X neutral, hand v3 (the body of every task), built in ~1.5 s
    res = rt.fit(kp21)                            # kp21: (21, 3) in ANY frame, metres (keypoints.NAMES order)
    res.q            # joint angles (rad) by joint name, inside the v3 ranges and the thumb / MCP coupled limits
    res.targets      # actuator targets (rad; *_curl = pip + DIP_COEF dip), what a policy commands
    res.T            # (s, R, t): dataset frame -> this hand's {S}Hand frame, p_hand = s R p + t
    res.resid_mm     # per-keypoint residual of the fitted joints; res.resid_cmd_mm: of the commanded (curl) posture
    res.thumb        # thumb comfort vs the hand v3 windows (power / pad), skills.hand.THUMB_WINDOWS

Method (no dataset numbers in this file):
1. Similarity alignment (Umeyama 1991, IEEE TPAMI 13(4):376) of the dataset's rigid palm points (wrist + the four
   MCPs) onto this hand's rest palm points: scale s normalises hand size (a person's hand to SMPL-X neutral's 18.6 cm),
   R / t remove the dataset's frame convention, so nothing depends on MANO's or SMPL-X's axis conventions.
2. Inverse kinematics on the private hand model (validation.grasp_wrap.HandKin: this body's own MuJoCo hand, wrist at
   the origin): scipy least squares over the 23 hand joints plus a small wrist correction (3 rotation, 3 translation,
   penalised), bounds = the built hand's joint ranges (hard), the coupled limits (joint_limits.hand_couplings: MCP
   abduction vs flexion, thumb CMC opposition vs radial abduction, retroposition) as stiff penalties, a weak pull to
   free-motion DIP = FREE_RATIO x PIP (what the curl tendon produces without contact) and a weak pull to the rest;
   the thumb kept DEFAULT_MARGIN (6 deg) inside its range (the comfort rule). Default mode "bones": every phalanx
   DIRECTION (BONE_WEIGHTS; scale-free per bone, so a person's finger / palm proportions need not equal SMPL-X's),
   the palm points and the thumb MCP by position (POS_WEIGHTS_BONES). The thumb1 -> thumb2 direction is left out:
   MANO's thumb1 joint sits ~11 mm off this rig's metacarpal line even at rest (this body's CMC pivot was moved 12.3 mm
   to the trapezium; keypoints.py). Mode "positions" (DEFAULT_WEIGHTS) matches the aligned keypoints themselves.
   Validated on synthetic postures (tests/test_grasp_priors.py); the thumb on real human data is NOT validated.
3. Actuator targets: thumb, MCP abduction / flexion and ring / little CMC as fitted; curl = pip + DIP_COEF dip (the
   fixed tendon of hand.py). The commanded posture differs from the fitted one where the human DIP / PIP ratio is not
   FREE_RATIO; resid_cmd_mm reports what the hand reaches without contact.
A left hand is fitted as the mirror image (x -> -x) of a right one on the right model and renamed (the v3 hands are
exact mirrors, hand.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import keypoints as K

DEFAULT_WEIGHTS = np.array([0.0,                      # wrist (fixed by the alignment)
                            0.2, 0.6, 0.8, 1.0,       # thumb1, MCP, IP, tip
                            0.4, 0.6, 0.8, 1.0,       # index MCP, PIP, DIP, tip
                            0.4, 0.6, 0.8, 1.0,
                            0.4, 0.6, 0.8, 1.0,
                            0.4, 0.6, 0.8, 1.0])
# "bones" mode: every phalanx direction (a -> b keypoints), weighted, and the palm points' positions
BONES = np.array([(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15),
                  (15, 16), (17, 18), (18, 19), (19, 20)])
BONE_WEIGHTS = np.array([0.0, 0.8, 1.0] + [0.8, 0.9, 1.0] * 4)   # thumb1 -> thumb2 left out: see POS_WEIGHTS_BONES
POS_WEIGHTS_BONES = np.zeros(21)
POS_WEIGHTS_BONES[[0, 5, 9, 13, 17]] = 0.5
POS_WEIGHTS_BONES[2] = 0.8      # the thumb MCP by position: MANO's thumb1 joint sits ~11 mm from this hand's
                                # metacarpal line even at rest (flat MANO vs SMPL-X v3 after the palm alignment), so
                                # the thumb1 -> thumb2 "metacarpal" direction is not comparable; measured 2026-11-14
# residual units: keypoint errors in mm x weight; the terms below in the same units
W_COUPLING = 300.0         # per rad past a coupled limit (stiff: ~5 mm of keypoint error per degree)
W_RATIO = 3.0              # per rad of DIP - FREE_RATIO * PIP (weak: the human ratio wins when the data say so)
W_REST = 0.5               # per rad from the rest posture (weak: only resolves redundancy)
W_WRIST_ROT = 5.0          # per rad of wrist correction
W_WRIST_POS = 0.3          # per mm of wrist correction
DEFAULT_MARGIN = {"thumb": 6.0}   # deg inside the range: skills.hand.END_MARGIN_DEG (the thumb comfort rule)


def umeyama(src: np.ndarray, dst: np.ndarray, scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising sum |s R src_i + t - dst_i|^2 (Umeyama 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    C = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / max((xs ** 2).sum() / len(src), 1e-12)) if scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


@dataclass
class RetargetResult:
    q: dict
    targets: dict
    T: tuple
    resid_mm: np.ndarray
    resid_cmd_mm: np.ndarray
    thumb: dict
    kp_hand: np.ndarray               # the dataset keypoints in this hand's frame (after the similarity transform)
    kp_fit: np.ndarray                # this hand's keypoints at the fitted joints (+ wrist correction)
    wrist_corr: np.ndarray            # rotvec (3) + translation (3) of the small wrist correction
    cost: float = 0.0
    notes: list = field(default_factory=list)

    def summary(self) -> dict:
        r = self.resid_mm
        return {"scale": round(float(self.T[0]), 4), "resid_mm_mean": round(float(r[1:].mean()), 2),
                "resid_mm_max": round(float(r[1:].max()), 2), "tips_mm_mean": round(float(r[list(K.TIPS)].mean()), 2),
                "resid_cmd_mm_mean": round(float(self.resid_cmd_mm[1:].mean()), 2),
                "wrist_corr_deg": round(math.degrees(float(np.linalg.norm(self.wrist_corr[:3]))), 2),
                "wrist_corr_mm": round(1000 * float(np.linalg.norm(self.wrist_corr[3:])), 2),
                "thumb_ok": self.thumb.get("ok"), "notes": list(self.notes)}


class HandRetargeter:
    def __init__(self, side: str = "R", subject: str = "smplx", hand: str = "v3"):
        from hoigenbench.sim import joint_limits as JL
        from hoigenbench.sim.hand import DIP_COEF, FREE_RATIO
        from hoigenbench.validation.grasp_wrap import HandKin, build_subject_hand
        self.side = "R" if str(side).upper().startswith("R") else "L"
        self.hp = build_subject_hand(subject, hand)                 # the right hand; left = mirror
        self.kin = HandKin(self.hp)
        self.m, self.d = self.kin.m, self.kin.d
        self.DIP_COEF, self.FREE_RATIO = DIP_COEF, FREE_RATIO
        self.joints = [j["name"] for j in self.hp.joints]
        self.lo = np.array([j["range"][0] for j in self.hp.joints], float)
        self.hi = np.array([j["range"][1] for j in self.hp.joints], float)
        self.qadr = np.array([self.kin.qadr[n] for n in self.joints])
        self.ranges = {n: (lo, hi) for n, lo, hi in zip(self.joints, self.lo, self.hi)}
        self.couplings = JL.hand_couplings("R", self.ranges, thumb=hand)
        self.cidx = [([self.joints.index(n) for n, _ in c.terms], np.array([w for _, w in c.terms]), c.lo, c.hi,
                      c.active) for c in self.couplings if all(n in self.joints for n, _ in c.terms)]
        S = "Right"
        self._ids = []
        for i in range(21):
            kind, suf = K.OURS[i]
            if kind == "site":
                self._ids.append(("site", self.m.site(f"{S}Hand{suf}").id))
            elif kind == "thumb1":
                self._ids.append(("thumb1", (self.m.body(f"{S}HandThumb1").id, self.m.body(f"{S}HandThumb2").id)))
            else:
                self._ids.append(("body", self.m.body(f"{S}Hand{suf}").id))
        self._hand_id = self.m.body(f"{S}Hand").id
        self.pip = {f: self.joints.index(f"R_{f}_pip_flex") for f in ("index", "middle", "ring", "little")}
        self.dip = {f: self.joints.index(f"R_{f}_dip_flex") for f in ("index", "middle", "ring", "little")}
        self.q_rest = np.clip(np.zeros(len(self.joints)), self.lo, self.hi)
        self.rest_kp = self.keypoints(self.q_rest)

    # -- forward kinematics ------------------------------------------------------------------------------------------
    def keypoints(self, q: np.ndarray) -> np.ndarray:
        """(21, 3) this hand's keypoints in its {S}Hand frame at joint angles q (len(self.joints))."""
        import mujoco
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        p0 = self.d.xpos[self._hand_id]
        R0 = self.d.xmat[self._hand_id].reshape(3, 3)
        out = np.zeros((21, 3))
        for i, (kind, ref) in enumerate(self._ids):
            if kind == "site":
                p = self.d.site_xpos[ref]
            elif kind == "thumb1":
                a, b = self.d.xpos[ref[0]], self.d.xpos[ref[1]]
                u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
                p = a + K.THUMB1_OFFSET_M * u
            else:
                p = self.d.xpos[ref]
            out[i] = R0.T @ (p - p0)
        return out

    # -- the fit -----------------------------------------------------------------------------------------------------
    def fit(self, kp21: np.ndarray, mode: str = "bones", weights: np.ndarray | None = None,
            q0: np.ndarray | None = None, wrist_free: bool = True,
            margin_deg: float | dict | None = None) -> RetargetResult:
        """Fit this hand to 21 keypoints. mode "bones" (default): match every phalanx DIRECTION (scale-free per bone,
        so a person's finger / palm proportions need not equal SMPL-X's) plus the palm points' positions; "positions":
        match the similarity-aligned keypoint positions (exact only for a hand of SMPL-X's proportions).
        margin_deg: keep joints this far inside their ranges (a float for all, or {joint-name substring: deg}, e.g.
        {"thumb": 6.0}: the comfort margin of skills.hand.END_MARGIN_DEG); the residual then shows what it costs."""
        kp = np.asarray(kp21, float).reshape(21, 3)
        if self.side == "L":
            kp = K.mirror_x(kp)
        s, R, t = umeyama(kp[list(K.PALM)], self.rest_kp[list(K.PALM)], scale=True)
        target = (s * (R @ kp.T)).T + t
        n = len(self.joints)
        x0 = np.concatenate([self.q_rest if q0 is None else np.clip(q0, self.lo, self.hi), np.zeros(6)])
        if margin_deg is None:
            margin_deg = DEFAULT_MARGIN
        mg = np.zeros(n)
        for i, j in enumerate(self.joints):
            if isinstance(margin_deg, dict):
                mg[i] = max([v for k2, v in margin_deg.items() if k2 in j] or [0.0])
            else:
                mg[i] = float(margin_deg)
        mg = np.minimum(np.radians(mg), 0.45 * (self.hi - self.lo))
        lo = np.concatenate([self.lo + mg, -np.full(6, np.inf)])
        hi = np.concatenate([self.hi - mg, np.full(6, np.inf)])
        if not wrist_free:
            lo[n:], hi[n:] = -1e-9, 1e-9
        w = (DEFAULT_WEIGHTS if mode == "positions" else POS_WEIGHTS_BONES) if weights is None else np.asarray(weights, float)
        a_i, b_i = BONES[:, 0], BONES[:, 1]
        u_dat = target[b_i] - target[a_i]
        u_dat /= np.linalg.norm(u_dat, axis=1, keepdims=True)
        L = np.linalg.norm(self.rest_kp[b_i] - self.rest_kp[a_i], axis=1)          # this hand's bone lengths

        def model_kp(x):
            p = self.keypoints(x[:n])
            Rc = Rotation.from_rotvec(x[n:n + 3]).as_matrix()
            return (Rc @ p.T).T + x[n + 3:n + 6]

        def bone_err(P):
            u = P[b_i] - P[a_i]
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            return (L[:, None] * (u - u_dat))                    # m: the bone end's offset at this hand's length

        def resid(x):
            q = x[:n]
            P = model_kp(x)
            r = [(1000.0 * (P - target) * w[:, None]).ravel()]
            if mode == "bones":
                r.append((1000.0 * bone_err(P) * BONE_WEIGHTS[:, None]).ravel())
            cp = []
            for idx, coef, clo, chi, act in self.cidx:
                c = float(coef @ q[idx])
                cp.append(W_COUPLING * (max(0.0, clo - c) if act[0] else 0.0))
                cp.append(W_COUPLING * (max(0.0, c - chi) if act[1] else 0.0))
            r.append(np.array(cp))
            r.append(W_RATIO * np.array([q[self.dip[f]] - self.FREE_RATIO * q[self.pip[f]] for f in self.pip]))
            r.append(W_REST * (q - self.q_rest))
            r.append(np.r_[W_WRIST_ROT * x[n:n + 3], 1000.0 * W_WRIST_POS * x[n + 3:]])
            return np.concatenate(r)

        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=1.0, ftol=1e-9, xtol=1e-9, gtol=1e-9,
                            max_nfev=800)
        self._last_bounds = (lo[:n], hi[:n])
        q = sol.x[:n]
        fitted = model_kp(sol.x)
        targets = self.targets_from_q(q)
        qc = self.q_from_targets(targets)
        x_cmd = np.concatenate([qc, sol.x[n:]])
        if mode == "bones":                    # per keypoint: the bone-end offset (bone ends) / position (palm points)
            res = np.linalg.norm(fitted - target, axis=1) * 1000.0
            res[b_i] = np.linalg.norm(bone_err(fitted), axis=1) * 1000.0
            res_cmd = np.linalg.norm(model_kp(x_cmd) - target, axis=1) * 1000.0
            res_cmd[b_i] = np.linalg.norm(bone_err(model_kp(x_cmd)), axis=1) * 1000.0
        else:
            res = np.linalg.norm(fitted - target, axis=1) * 1000.0
            res_cmd = np.linalg.norm(model_kp(x_cmd) - target, axis=1) * 1000.0
        notes = []
        for idx, coef, clo, chi, act in self.cidx:
            c = float(coef @ q[idx])
            if c < clo - 1e-3 or c > chi + 1e-3:
                notes.append("coupled limit active")
                break
        at_end = [j for j, v, a, b in zip(self.joints, q, lo[:n], hi[:n]) if min(v - a, b - v) < math.radians(1.0)]
        if at_end:
            notes.append("at range end: " + ", ".join(at_end))
        qd = dict(zip(self.joints, q.astype(float)))
        thumb = self.thumb_check(qd)
        if self.side == "L":
            qd = {"L" + k[1:]: v for k, v in qd.items()}
            targets = {"L" + k[1:]: v for k, v in targets.items()}
        return RetargetResult(qd, targets, (s, R, t), res, res_cmd, thumb, target, fitted, sol.x[n:].copy(),
                              float(sol.cost), notes)

    # -- joints <-> actuator targets ---------------------------------------------------------------------------------
    def targets_from_q(self, q: np.ndarray) -> dict:
        """Actuator targets (right-hand names) from joint angles: curl = pip + DIP_COEF dip, the rest as fitted."""
        qd = dict(zip(self.joints, q))
        out = {}
        for a in self.hp.actuators:
            nme = a["name"]
            if nme.endswith("_curl"):
                b = nme[:-5]
                out[nme] = float(qd[b + "_pip_flex"] + self.DIP_COEF * qd[b + "_dip_flex"])
            elif nme in qd:
                out[nme] = float(qd[nme])
        return out

    def q_from_targets(self, targets: dict) -> np.ndarray:
        """The free-motion posture an actuator target produces (curl split at FREE_RATIO; hand.py's springs)."""
        q = np.array(self.q_rest, float)
        for nme, v in targets.items():
            nme = "R" + nme[1:] if nme.startswith("L_") else nme
            if nme.endswith("_curl"):
                b = nme[:-5]
                pip = v / (1 + self.DIP_COEF * self.FREE_RATIO)
                q[self.joints.index(b + "_pip_flex")] = pip
                q[self.joints.index(b + "_dip_flex")] = self.FREE_RATIO * pip
            elif nme in self.joints:
                q[self.joints.index(nme)] = v
        return np.clip(q, self.lo, self.hi)

    def thumb_check(self, q: dict) -> dict:
        """Thumb MCP / IP against the hand v3 windows (skills.hand.THUMB_WINDOWS, power and pad) and every thumb
        joint's margin to its range ends (deg)."""
        from hoigenbench.skills.hand import THUMB_WINDOWS
        out = {"margin_deg": {}, "in_window": {}}
        for j in ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"):
            k = f"R_{j}"
            v = q[k] if k in q else q.get("L" + k[1:])
            lo, hi = self.ranges[k]
            out["margin_deg"][j] = round(math.degrees(min(v - lo, hi - v)), 1)
        for fam, win in THUMB_WINDOWS.items():
            out["in_window"][fam] = all(win[j][0] - 1e-6 <= math.degrees(q.get(f"R_{j}", q.get(f"L_{j}", 0.0)))
                                        <= win[j][1] + 1e-6 for j in win)
        out["ok"] = min(out["margin_deg"].values()) >= 6.0
        return out
