"""Lid stage (from an earlier rig_hook): hook the lip, tip-push along the face, rise. Was: a scrub_toilet lid lift rig with the LEFT hand from the official start (dev only). Sequential skills:
hold -> ArcReach (approach the lid's front face with the index pad; push along the hinge arc indexed by the measured
lid angle; release) -> ArcRise -> hold. Env knobs: STAGE (1 = approach + press only), LEAD, A_OFF, B_OFF, TH_END.
Per-tick log -> $HGB_ADL_LOG_DIR/rig.json (lid / seat angle, stance margin, foot loads, hand-link forces)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcreach import ArcReach, ArcRise, RR, mj  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))
D = math.radians
SIDE = os.environ.get("LID_SIDE", "L")          # task v3: env LID_SIDE picks the hand
SX = 1.0 if SIDE == "L" else -1.0            # the right hand's finger frames are mirrored (distal = local -x)
HN = "LeftHand" if SIDE == "L" else "RightHand"
H = np.array([0.0, 0.645, 0.472])          # lid hinge (scene: toilet at y 0.62, A9 lid_dy 0.025, lid_dz 0.02)
A_EDGE = 0.445                             # v3: hinge -> free edge of the plate (flush with the ring front); the tab spans a 0.445-0.4545
B_UNDER, B_TOP = -0.0155, -0.004           # v3: under-face; top face near the free edge (11 mm nose, tapering thicker to the hinge)


def u_(th):
    return np.array([0.0, -math.cos(th), math.sin(th)])


def n_(th):
    return np.array([0.0, math.sin(th), math.cos(th)])


def lid_pt(th, a, b, x):
    return H + a * u_(th) + b * n_(th) + np.array([x, 0.0, 0.0])


class Hold(Skill):
    def __init__(self, T, name="hold"):
        self.T, self.name, self.claims = T, name, ()

    def start(self, ctx):
        self.t0 = float(ctx.t)

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def lid_skills(info):
    X0, X1 = E("XL", 0.112), E("XL1", -0.01)      # v3: the lift tab is 0.112 right of centre; XL1 = where the tip ends on the under-face
    XA, XB = E("XTH0", 17.0), E("XTH1", 32.0)       # sideways only once the tip is under the plate (slid off the tab end at 13 deg)
    Xf = lambda t: X0 + (X1 - X0) * (lambda a_: a_ * a_ * (3 - 2 * a_))(min(1.0, max(0.0, (t - XA) / (XB - XA))))
    X = X0
    a_f, b_f = A_EDGE + 0.0045 + E("A_OFF", 0.0), B_UNDER - 0.0085 + E("B_OFF", 0.0)   # tip centre under the tab's middle, 8.5 mm low (+ PRESS)
    PAD = HN + "Index4"
    TIP = True; AXW = E("AXW", 2.0)           # 1: the index TIP end pushes the face axially (finger along -u); 0: the pad
    THUMB = {f"{SIDE}_thumb_cmc_abd": D(E("TABD", -25)), f"{SIDE}_thumb_cmc_flex": D(E("TFLX", 20)), f"{SIDE}_thumb_cmc_opp": 0.0,
             f"{SIDE}_thumb_mcp_flex": D(10), f"{SIDE}_thumb_ip_flex": D(10)}
    if TIP:
        def ornt(th, wf=0.5):
            if E("AX", 1) > 0:     # axial: hook pad (finger +y) -> tilt up to n(th) by TH1 -> tip along n(th) beyond
                t0, t1 = D(E("TH0", 20)), D(E("TH1", 45))
                tl = 0.0 if th <= t0 else (t1 * (th - t0) / (t1 - t0) if th <= t1 else 0.5 * math.pi - th)
                tl = tl * E("TKU", 1.0)
            else:
                tl = D(E("TILT", 0)) - E("TK", 1.0) * max(0.0, th - D(E("TH0", 10)))
            return [{"body": PAD, "local": [SX, 0, 0], "world": [0.0, math.cos(tl), math.sin(tl)], "w": AXW}]
    else:
        ornt = lambda th, wf=0.5: [{"body": PAD, "local": [0, 0, -1.0], "world": list(-u_(th)), "w": 2.0}] + \
            ([{"body": PAD, "local": [SX, 0, 0], "world": list(-n_(th)), "w": wf}] if wf > 0 else [])
    pre = lid_pt(0.0, a_f + 0.03, b_f - 0.02, X)
    approach = [(pre + np.array([0.0, -0.03, 0.10]), ornt(0.0)), (pre, ornt(0.0)), (lid_pt(0.0, a_f, b_f, X), ornt(0.0))]
    stage = int(E("STAGE", 2))
    if TIP:
        c, o, oc = E("CURL", 63), E("OMCP", 80), E("OCURL", 90)   # v3: the other fingers in a fist (straight, they rest on the lid's front edge)
        hand = {f"{SIDE}_index_mcp_flex": D(5), f"{SIDE}_index_curl": D(c), **{f"{SIDE}_{f}_mcp_flex": D(o) for f in ("middle", "ring", "little")},
                **{f"{SIDE}_{f}_curl": D(oc) for f in ("middle", "ring", "little")}, **THUMB}
        pose = {f"{SIDE}_index_mcp_flex": D(5), f"{SIDE}_index_pip_flex": D(c * 87 / 110), f"{SIDE}_index_dip_flex": D(c * 58 / 110),
                **{f"{SIDE}_{f}_mcp_flex": D(o) for f in ("middle", "ring", "little")}, **{f"{SIDE}_{f}_pip_flex": D(oc * 87 / 110) for f in ("middle", "ring", "little")},
                **{f"{SIDE}_{f}_dip_flex": D(oc * 58 / 110) for f in ("middle", "ring", "little")}, **THUMB}
    if stage == 1:
        arc = [(0.0, lid_pt(0.0, a_f, b_f, X), ornt(0.0)), (D(0.5), lid_pt(0.0, a_f, b_f, X), ornt(0.0))]
    else:
        ths = [0, 4, 8, 14, 20, 30, 40, 50, 60, 70, 80, 88, 94, 100][:int(E("NTH", 13))]
        pr = E("PRESS", 0.010)
        # the tip is locked on the tab while loaded (hook from above, mu ~1.1: 45-60 mm of commanded slide moved it
        # 1-2 mm). First family: on the tab, no slide. Second family (after the regrip dip): the tip AIN deeper, under the
        # plate, and sideways to XL1 where the mid-arc is reachable (x 0.112 is on the body midline: 30-47 mm short at 30-50 deg).
        arc = [(D(t), lid_pt(D(t), a_f, b_f + pr, X0), ornt(D(t), 0.5 if t <= 20 else 0.0)) for t in ths]
        arc2 = [(D(t), lid_pt(D(t), a_f - E("AIN", 0.014), b_f + pr, Xf(t)), ornt(D(t), 0.5 if t <= 20 else 0.0)) for t in ths]
    th_last = arc[-1][0]
    X = X1
    if E("RELB", 0.04) > 0:     # back off from the face toward the body and down
        rel = [(lid_pt(th_last, a_f - E("RELD", 0.0), b_f - E("RELB", 0.08), X), ornt(th_last, 0.0))]
    else:
        rel = [(lid_pt(th_last, a_f + 0.05, b_f, X) + np.array([0, -0.05, 0]), ornt(th_last, 0.0))]
    hand_p = {f"{SIDE}_index_mcp_flex": D(15), f"{SIDE}_index_curl": D(12), f"{SIDE}_middle_mcp_flex": D(15), f"{SIDE}_middle_curl": D(12),
            **{f"{SIDE}_{f}_mcp_flex": D(60) for f in ("ring", "little")}, **{f"{SIDE}_{f}_curl": D(90) for f in ("ring", "little")},
            **THUMB}
    pose_p = {f"{SIDE}_index_mcp_flex": D(15), f"{SIDE}_index_pip_flex": D(9), f"{SIDE}_index_dip_flex": D(5),
            f"{SIDE}_middle_mcp_flex": D(15), f"{SIDE}_middle_pip_flex": D(9), f"{SIDE}_middle_dip_flex": D(5),
            **{f"{SIDE}_{f}_mcp_flex": D(60) for f in ("ring", "little")}, **{f"{SIDE}_{f}_pip_flex": D(68) for f in ("ring", "little")},
            **{f"{SIDE}_{f}_dip_flex": D(45) for f in ("ring", "little")}, **THUMB}
    if not TIP:
        hand, pose = hand_p, pose_p
    sg = ["toilet_seat_front", "toilet_seat_l", "toilet_seat_r", "brush_handle", "brush_disk"]
    if os.environ.get("LID_SG"):                       # dev probe: another keep-out list
        sg = [g for g in os.environ["LID_SG"].split(",") if g != "none"]
    ar = ArcReach(SIDE, approach, arc, rel, q_name="toilet_lid_q", th_end=D(E("TH_END", 94)) if stage > 1 else 9.0,
                  lead=E("LEAD", 0.05), rate=E("RATE", 0.3), T_app=E("TAPP", 3.2), T_rel=1.0, point=(PAD, [SX * E("PX", 0.020), 0.0, 0.0]) if TIP else (PAD + "_pad", [0, 0, 0]),
                  hand_pose=pose, hand_cmd=hand, scene_geoms=sg, hand_scene=["toilet_seat_front"] if E("HS", 0) > 0 else [],
                  arc_timeout=E("ATO", 11.0) if stage > 1 else 1.0, log=True, F_min=E("FMIN", 1.0), stiff={f"{SIDE}_arm": E("STIFF", 1.0), f"{SIDE}_hand": E("HSTIFF", 1.0)},
                  press_vec=(0.0, E("APRESS", 0.0), 0.0) if E("APRESS", 0.0) > 0 else None,
                  lead_i_rate=E("LIR", 0.1), lead_i_max=E("LIM", 0.12), com_bias=E("COMB", 0.025),
                  regrip=({"th_on": D(E("RG_ON", 11.0)), "rate": D(E("RG_RATE", 35.0)), "T": E("RG_T", 0.3), "arc": arc2}
                          if stage > 1 and E("RG", 0) > 0 else None),
                  force=lambda c: sum(float(k["force"]) for k in c.obs["contacts"]
                                      if (k["a"].startswith(HN) and k["b"] == "toilet_lid")
                                      or (k["b"].startswith(HN) and k["a"] == "toilet_lid")))
    return [Hold(0.3), ar, ArcRise(SIDE, T=E("TRISE", 3.5), hand_open={k: 0.0 for k in hand}, via=E("RVIA", 0) > 0)]




# ---------------------------------------------------------------------------------------------------------------------
# task v3: two-hand lid lift. The RIGHT index lifts the lid by its tab (x 0.112) to ~15 deg and holds it there
# (the commanded angle saturates softly at the last knot); the LEFT arm alone (body frozen) brings its index under the
# lifted front edge at x XE (-0.05), then the left hand pushes the lid up its arc to the stop (the old stage's axial
# push) while the right hand lets go and returns to its hanging posture. No sideways slide under load.
def _side(side, tabd=None, tflx=None, flat=False):
    sx = 1.0 if side == "L" else -1.0
    hn = "LeftHand" if side == "L" else "RightHand"
    pad = hn + "Index4"
    thumb = {f"{side}_thumb_cmc_abd": D(E("TABD", -25) if tabd is None else tabd), f"{side}_thumb_cmc_flex": D(E("TFLX", 20) if tflx is None else tflx), f"{side}_thumb_cmc_opp": 0.0,
             f"{side}_thumb_mcp_flex": D(10), f"{side}_thumb_ip_flex": D(10)}

    def ornt(th, wf=0.5):
        if flat:      # the flat fingers lie under the plate (tip deepest); the finger turns to the face normal by E_TH1
            t0, t1 = D(E("E_TH0", 16)), D(E("E_TH1", 60))
            tl = 0.0 if th <= t0 else ((0.5 * math.pi - t1) * (th - t0) / (t1 - t0) if th <= t1 else 0.5 * math.pi - th)
            o_ = [{"body": pad, "local": [sx, 0, 0], "world": [0.0, math.cos(tl), math.sin(tl)], "w": AXW_}]
            if E("E_ROLLW", 0.0) > 0:       # palm side of the finger toward the plate (roll about the finger axis)
                o_.append({"body": pad, "local": [0, 0, -1.0], "world": [0.0, -math.sin(tl), math.cos(tl)], "w": E("E_ROLLW", 0.0)})
            return o_
        t0, t1 = D(E("TH0", 20)), D(E("TH1", 45))
        tl = 0.0 if th <= t0 else (t1 * (th - t0) / (t1 - t0) if th <= t1 else 0.5 * math.pi - th)
        return [{"body": pad, "local": [sx, 0, 0], "world": [0.0, math.cos(tl), math.sin(tl)], "w": AXW_}]
    AXW_ = E("AXW", 2.0)
    c, o, oc = E("CURL", 63), E("OMCP", 80), E("OCURL", 90)
    if flat:
        c, o, oc = E("E_CURL", 20), E("E_OMCP", 25), E("E_OCURL", 20)   # knuckles bent: the fingers lie level under the plate, the palm stands in front of its edge
    hand = {f"{side}_index_mcp_flex": D(E("E_IMCP", 25) if flat else 5), f"{side}_index_curl": D(c), **{f"{side}_{f}_mcp_flex": D(o) for f in ("middle", "ring", "little")},
            **{f"{side}_{f}_curl": D(oc) for f in ("middle", "ring", "little")}, **thumb}
    pose = {f"{side}_index_mcp_flex": D(E("E_IMCP", 25) if flat else 5), f"{side}_index_pip_flex": D(c * 87 / 110), f"{side}_index_dip_flex": D(c * 58 / 110),
            **{f"{side}_{f}_mcp_flex": D(o) for f in ("middle", "ring", "little")}, **{f"{side}_{f}_pip_flex": D(oc * 87 / 110) for f in ("middle", "ring", "little")},
            **{f"{side}_{f}_dip_flex": D(oc * 58 / 110) for f in ("middle", "ring", "little")}, **thumb}
    force = lambda c_: sum(float(k["force"]) for k in c_.obs["contacts"]
                           if (k["a"].startswith(hn) and k["b"] == "toilet_lid") or (k["b"].startswith(hn) and k["a"] == "toilet_lid"))
    return {"sx": sx, "hn": hn, "pad": pad, "ornt": ornt, "hand": hand, "pose": pose, "force": force,
            "point": (pad, [sx * E("PX", 0.020), 0.0, 0.0])}


SG = ["toilet_seat_front", "toilet_seat_l", "toilet_seat_r", "brush_handle", "brush_disk"]


class EdgeReach(ArcReach):
    """ArcReach for the SECOND hand while the first one (`sup_pt` = (body, local) working point) holds the part: the
    approach knots and the first arc knot are whole-body solves with the first hand's point and finger direction held at
    their measured place (the planner's support slot); the contact correction is arm-only; later arc knots are free of the
    first hand. Knots are applied as deltas on the present command (commanded - measured offset carried through)."""

    def __init__(self, *a, sup_side="R", sup_pt=None, sup_dir=None, sup_fixed=None, sup_wdir=None, all_dual=False,
                 app_arm=True, corr_arm=True, ref_meas=False, upper_only=False, w_near=0.0, arc0_arm=False, tan_ref=None,
                 tan_gain=4.0, w_lim=0.0, lim_side=None, **kw):
        """sup_fixed / sup_wdir: a fixed world target / direction for the other hand's point (None: where it is measured).
        all_dual: every knot holds the other hand (else: approach + first arc knot). app_arm: approach knots arm-only."""
        super().__init__(*a, **kw)
        self.sup_side, self.sup_pt, self.sup_dir = sup_side, sup_pt, sup_dir
        self.sup_fixed, self.sup_wdir, self.all_dual, self.app_arm, self.corr_arm = sup_fixed, sup_wdir, all_dual, app_arm, corr_arm
        self.pkw["support"] = sup_side
        self.ref_meas, self.upper_only, self.w_near = ref_meas, upper_only, float(w_near)
        # arc0_arm = the first arc knot (the press) is arm-only too (its upper-body solve moved the trunk 12 deg and
        # the frozen tab hand left the tab, lid fell 2.6 deg onto the edge hand). tan_ref = (a, x): the working point is kept
        # at that place ON the part (measured, lid frame) by an integral arm correction (it crept 2 mm/deg outward
        # from ~45 deg and left the plate at 60-76 deg).
        self.lim_side = lim_side
        self.arc0_arm, self.tan_ref, self.tan_gain, self.w_lim = arc0_arm, tan_ref, float(tan_gain), float(w_lim)

    def _prep(self, pl):
        import mujoco
        mujoco.mj_kinematics(pl.m, pl.d)
        b, off = pl.m.body(self.sup_pt[0]).id, np.asarray(self.sup_pt[1], float)
        pl.sup_palm = lambda: pl.d.xpos[b] + pl.d.xmat[b].reshape(3, 3) @ off
        pl.sup_normal_w = 0.0
        self.sup_tgt = pl.sup_palm().copy() if (self.sup_fixed is None or callable(self.sup_fixed)) else np.asarray(self.sup_fixed, float)
        v = pl.d.xmat[b].reshape(3, 3) @ np.asarray(self.sup_dir, float) if self.sup_wdir is None else np.asarray(self.sup_wdir, float)
        self.sup_or = {"body": self.sup_pt[0], "local": list(self.sup_dir), "world": list(v / np.linalg.norm(v)), "w": 2.0}
        self.meas0 = {n: float(pl.q0[a_]) for n, a_ in pl.qa.items()}
        if self.w_near > 0:
            # continuation regulariser: every knot stays near its SEED (the planner's own regulariser is 0.05: knot 0 jumped
            # 32 deg of spine + 68 deg of elbow for a 13 mm gain). Spine w_near, arms 0.3.
            orig = pl.residual
            isp = [6, 7, 8] + [pl.i_more + k for k, n in enumerate(pl.names_more) if n.startswith(("Spine", "Chest"))]
            iar = [9, 10, 11] + [pl.i_more + k for k, n in enumerate(pl.names_more) if not n.startswith(("Spine", "Chest"))]
            pl.residual = lambda x, *a_, **k_: np.r_[orig(x, *a_, **k_), self.w_near * (np.asarray(x)[isp] - self._xa[isp]),
                                                     0.3 * (np.asarray(x)[iar] - self._xa[iar])]
        if self.w_lim > 0:
            # soft comfort bounds (both forearms sat at -83..-86 of -87.8 deg and the left wrist at 75 of 80)
            lim = []
            for k, n in enumerate(pl.names_more):
                if self.lim_side and not n.startswith(self.lim_side):
                    continue
                if n.endswith("wrist_dev"):
                    lim.append((pl.i_more + k, D(-12.0), D(20.0)))
                if n.endswith("shoulder_abd") and E("L2_ABDMIN", 5.0) > -90:   # the riding arm's upper arm off the chest (56 N, 0.7 s above 50 N)
                    lim.append((pl.i_more + k, D(E("L2_ABDMIN", 5.0)), D(85.0)))
                if n.endswith("forearm_pron"):
                    lim.append((pl.i_more + k, D(-E("L2_PRONLIM", 76.0)), D(60.0)))
                elif n.endswith("wrist_flex"):
                    lim.append((pl.i_more + k, D(-50.0), D(50.0)))
            orig2 = pl.residual
            ii, lo, hi = (np.array(v) for v in zip(*lim))
            pl.residual = lambda x, *a_, **k_: np.r_[orig2(x, *a_, **k_), self.w_lim * np.maximum(0.0, lo - np.asarray(x)[ii]),
                                                     self.w_lim * np.maximum(0.0, np.asarray(x)[ii] - hi)]
        self._xa = pl.x0()

    def _x0(self, pl):
        if self.ref_meas:                                 # balance reference = where the COM is now (the body is held, not re-posed)
            print("EDGE ref", round(self.ref, 4), "-> measured com_ap", round(float(pl.com_ap()), 4), flush=True)
            self.ref = float(pl.com_ap())
        return pl.x0()

    def _free(self, pl):
        return [9, 10, 11] + [pl.i_more + k for k, n in enumerate(pl.names_more) if n.startswith(self.side + "_")]

    def _solve(self, pl, tgt, orient, x):
        self._n = getattr(self, "_n", 0) + 1
        on = self.all_dual or self._n <= self._n_app + 1 or self._corr
        arm = (self._corr and self.corr_arm) or (self.app_arm and self._n <= self._n_app) or (self.arc0_arm and self._n == self._n_app + 1)
        pl.orient = []
        for o_ in list(orient or []) + ([self.sup_or] if on else []):
            o2 = dict(o_)
            o2["_b"] = pl.m.body(o2["body"]).id
            pl.orient.append(o2)
        pl.support = self.sup_side if on else None
        if callable(self.sup_fixed):
            self.sup_tgt = np.asarray(self.sup_fixed(np.asarray(tgt, float)), float)
        tg = (np.asarray(tgt, float), self.sup_tgt) if on else (np.asarray(tgt, float),)
        self._xa = np.asarray(x, float).copy()
        r = RR.solve(pl, tg, self.ref, x_init=x, free=self._free(pl) if arm else (
            list(range(6, 12)) + list(range(pl.i_more, len(x))) if self.upper_only else None))   # upper_only: legs and pelvis stay
        if on and self.log is not None and not self._corr:
            print("SUP err mm %.1f" % (1e3 * float(np.linalg.norm(pl.sup_palm() - self.sup_tgt))), "orient", r["orient_err_deg"], flush=True)
        return r

    def start(self, ctx):
        self._n, self._n_app, self._corr = 0, 4 + 2 * (len(self.approach) - 1), False
        super().start(ctx)
        pl = self.pl
        self.arm_names = set(pl.names_arm) | {n for n in pl.names_more if n.startswith(self.side + "_")}
        self.body_off = {n: self.q0[n] - self.meas0[n] for n in self.names if n not in self.arm_names}
        for q in self.app[1:]:
            for n, v in self.body_off.items():
                q[n] += v
        if self.log is not None:
            print("EDGE knot0-meas deg", {n: round(math.degrees(self.arcq[0][i_] - self.meas0[n]), 1) for i_, n in enumerate(self.names)
                                          if abs(self.arcq[0][i_] - self.meas0[n]) > 0.01}, flush=True)
            print("EDGE names", self.names, flush=True)
            print("EDGE body_off deg", {k: round(math.degrees(v), 1) for k, v in self.body_off.items() if abs(v) > 0.005}, flush=True)

    def _correction_arm(self, ctx, tgt, orient):
        """Arm-only re-solve from the MEASURED posture (the other hand's slot off); increment on the reach arm only."""
        pl = RR.RimReachPlanner(ctx, **self.pkw)
        pl.support, pl.sup_normal_w = None, 0.0
        pl.orient = []
        for o_ in orient or []:
            o2 = dict(o_)
            o2["_b"] = pl.m.body(o2["body"]).id
            pl.orient.append(o2)
        e0 = float(np.linalg.norm(pl.palm() - np.asarray(tgt, float)))
        r = RR.solve(pl, (np.asarray(tgt, float),), self.ref, free=self._free(pl))
        dq = {n: float(np.clip(self.corr_gain * (r["targets"][n] - pl.q0[pl.qa[n]]), -self.corr_clip, self.corr_clip)) for n in self.arm_names}
        if self.log is not None:
            print("CORRA", round(1e3 * e0, 1), "->", round(1e3 * r["err_m"][self.side], 1), flush=True)
        return dq

    def _correction(self, ctx, tgt, orient):
        self._corr = True
        try:
            dq = super()._correction(ctx, tgt, orient)
        finally:
            self._corr = False
        return {n: v for n, v in dq.items() if n in self.arm_names} if self.corr_arm else dq

    def _tan(self, ctx):
        import mujoco
        m = ctx.kin.m
        if not hasattr(self, "_sd"):
            self._sd = mujoco.MjData(m)
            self._sb, self._so = m.body(self.pkw["point"][0]).id, np.asarray(self.pkw["point"][1], float)
            self._sj = [n for n in self.names if n.startswith(self.side + "_") and any(k_ in n for k_ in ("shoulder", "elbow", "forearm", "wrist"))]
            self._sdof = [int(m.jnt_dofadr[m.joint(n).id]) for n in self._sj]
            self._tn, self._tsum = 0, np.zeros(len(self._sj))
        d = self._sd
        d.qpos[:] = ctx.obs["mj_qpos"]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.xpos[self._sb] + d.xmat[self._sb].reshape(3, 3) @ self._so
        th = self.th_meas(ctx)
        u = u_(th)
        ea, ex = float((p - H) @ u) - self.tan_ref[0], float(p[0]) - self.tan_ref[1]
        e = -ea * u - np.array([ex, 0.0, 0.0])
        ne = float(np.linalg.norm(e))
        if ne > 0.03:
            e *= 0.03 / ne
        jp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, None, p, self._sb)
        J = jp[:, self._sdof]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e)
        self._tsum = np.clip(self._tsum + self.tan_gain * ctx.dt * dq, -0.6, 0.6)
        new = dict(zip(self._sj, self._tsum))
        for n in self._sj:
            self.corr_sum[n] = self.corr_sum.get(n, 0.0) + new[n] - getattr(self, "_tprev", {}).get(n, 0.0)
        self._tprev = new
        self._tn += 1
        if self.log is not None and self._tn % 15 == 0:
            print("TAN t %.2f th %.1f ea_mm %.1f ex_mm %.1f |dq|deg %.1f" % (float(ctx.t), math.degrees(th), 1e3 * ea, 1e3 * ex,
                                                                         math.degrees(float(np.abs(self._tsum).max()))), flush=True)

    def step(self, ctx):
        ph = self.phase
        if ph == "arc" and self.tan_ref is not None and hasattr(self, "t_gate") and self.force(ctx) > 0.2:
            self._tan(ctx)
        st = super().step(ctx)
        if ph == "corr" and self.phase == "arc":
            self.app[-1] = dict(self.app[-1])
            for n, v in self.body_off.items():
                self.app[-1][n] -= v
                self.corr_sum[n] = self.corr_sum.get(n, 0.0) + v
        return st


class TwoHandLid(Skill):
    name = "lid2"

    def __init__(self, A, mkB, th_cap, T_ret=2.0):
        self.A, self.mkB, self.th_cap, self.T_ret = A, mkB, float(th_cap), float(T_ret)
        self.claims = ("legs", "trunk", "L_arm", "L_hand", "R_arm", "R_hand")
        self.B = None

    def start(self, ctx):
        self.A.start(ctx)
        self.rate0 = self.A.rate
        self.bbA = dict(ctx.blackboard["arc_rise"])
        self.ph, self.t_sat = "A", None
        self.t_expected_end = float(ctx.t) + 30.0
        pl = self.A.pl
        self.r_arm = list(pl.names_arm) + [n for n in pl.names_more if n.startswith("R_")]
        self.r_home = {n: self.A.q0[n] for n in self.r_arm}
        # while the trunk stays bent the freed tab arm HANGS (shoulder flexed by about the trunk's lean, a little
        # abducted): its upright home posture laid the hand on the right thigh (123 N, 5.9 s above 50 N) and pushed the
        # upper arm into the trunk (67 N). ArcRise takes it back to the start posture as the trunk comes up.
        for n_, d_ in (("R_shoulder_flex", E("L2_HF", 40.0)), ("R_shoulder_abd", E("L2_HA", 10.0)), ("R_elbow_flex", E("L2_HE", 12.0))):
            if n_ in self.r_home:
                self.r_home[n_] += D(d_)
            else:
                print("RHANG missing", n_, flush=True)
        if E("L2_PROBE", 0) > 0:                     # dev: plan the second hand on the first hand's PLANNED hold posture
            class _Sh:
                def __init__(s_, c, q):
                    s_._c, s_.obs = c, dict(c.obs)
                    s_.obs["mj_qpos"] = q

                def __getattr__(s_, k):
                    return getattr(s_._c, k)
            B = self.mkB(self.th_cap)
            sh = _Sh(ctx, pl.d.qpos.copy())
            B._pctx = lambda c: sh
            B.start(ctx)
            ctx.blackboard["arc_rise"] = dict(self.bbA)
        self.r_hand0 = {n: v for n, v in self.A.hand0.items() if n.startswith("R_")}

    def _via_R(self, ctx):
        """The tab hand's way out: arm-only, its tip 10 cm toward the body and 2 cm down from where it holds (in dev runs
        the direct joint path home, or the frozen arm carried by the trunk, crossed the lid's top at 14-21 N)."""
        A = self.A
        pl = RR.RimReachPlanner(ctx, **A.pkw)
        pl.support, pl.sup_normal_w, pl.orient = None, 0.0, []
        for o_ in A.arc[-1][2] or []:
            o2 = dict(o_)
            o2["_b"] = pl.m.body(o2["body"]).id
            pl.orient.append(o2)
        tgt = pl.palm() + np.array([E("L2_VX", 0.02), -E("L2_VY", 0.10), -E("L2_VZ", 0.02)])
        r = RR.solve(pl, (tgt,), A.ref, free=A._free(pl))
        print("RVIA err mm %.1f" % (1e3 * r["err_m"][A.side]), flush=True)
        return {n: self.r_frz[n] + float(r["targets"][n] - pl.q0[pl.qa[n]]) for n in self.r_home}

    def _keep_R(self, ctx):
        ctx.cmd.stiff("R_arm", 1.0)
        ctx.cmd.stiff("R_hand", 1.0)

    def step(self, ctx):
        A = self.A
        t = float(ctx.t)
        th = A.th_meas(ctx)
        if self.ph == "A":
            # soft landing of the commanded angle on the last knot
            A.rate = self.rate0 * float(np.clip((self.th_cap - A.th_c) / D(E("L2_SOFT", 5.0)), 0.04, 1.0))
            A.step(ctx)
            if A.phase == "arc" and A.th_c >= self.th_cap - D(E("L2_EPS", 0.7)):
                if self.t_sat is None:
                    self.t_sat = t
                if t - self.t_sat >= E("L2_DW", 0.3):
                    ctx.mark(skill=self.name, event="lid2_hold", th=round(math.degrees(th), 1), F=round(A.force(ctx), 1))
                    self.B = self.mkB(th)
                    self.r_frz = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.r_home}
                    self.B.start(ctx)
                    ctx.blackboard["arc_rise"] = dict(self.bbA)
                    self.ph, self.t_ret = "B", None
                    self.r_via = self._via_R(ctx)
            if A.phase == "arc" and getattr(A, "t_gate", None) is None and t - A.t0 > 4.0:
                return Status.DONE                       # the tab was never loaded
            return Status.RUNNING
        st = self.B.step(ctx)
        B = self.B
        if self.t_ret is None:
            self._keep_R(ctx)
            for n, v in self.r_frz.items():              # the tab arm keeps its hold command until the edge hand has the lid
                ctx.cmd.set(n, v)                        # (the edge hand's free knots raised it and its way home crossed the lid top, 41 N)
            if B.phase == "arc" and (th >= self.th0 + D(E("L2_GO", 1.5)) if hasattr(self, "th0") else False):
                self.t_ret = t
                self.r_q = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.r_home}
                self.r_h = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.r_hand0}
                B._li = 0.0                                # the lead wound up while both hands held (lid 18 -> 43 deg in 0.5 s)
                ctx.mark(skill=self.name, event="lid2_R_release", th=round(math.degrees(th), 1))
            if B.phase == "arc" and not hasattr(self, "th0"):
                self.th0 = th
        else:
            self._keep_R(ctx)
            Tv = E("L2_TV", 0.5)                         # out from under the tab first (arm only), then the way home
            w1, w = mj((t - self.t_ret) / Tv), mj((t - self.t_ret - 0.6 * Tv) / self.T_ret)
            for n, v in self.r_home.items():
                qv = (1 - w1) * self.r_q[n] + w1 * self.r_via[n]
                ctx.cmd.set(n, (1 - w) * qv + w * v)
            wh = mj((t - self.t_ret - Tv) / (0.6 * self.T_ret))
            for n, v in self.r_hand0.items():
                ctx.cmd.set(n, (1 - wh) * self.r_h[n] + wh * v)
        if st == Status.DONE and self.t_ret is not None and t - self.t_ret < self.T_ret + 0.6 * E("L2_TV", 0.5):
            return Status.RUNNING
        return st


def lid_skills2(info):
    # the edge hand's thumb is laid back (measured: at cmc_flex 23 it sat on the lid's top edge, 2-4 N, the index 11 mm short)
    FLAT = E("E_FLAT", 1) > 0     # left hand flat, fingers 5 cm under the plate (the hooked tip sat 3-5 mm from the edge and slid out at 52-60 deg)
    R, L = _side("R"), _side("L", E("E_TABD", -8.0 if FLAT else 0.0), E("E_TFLX", 10.0 if FLAT else 2.0), flat=FLAT)   # thumb beside the palm (abd -24 is blocked by the hand: measured -10, mcp bent back to -15)
    XT, XE = E("XL", 0.112), E("XE", -0.12)
    pr = E("PRESS", 0.010)
    # right index on the tab (the first family, unchanged), knots up to the cap only
    a_f, b_f = A_EDGE + 0.0045 + E("A_OFF", 0.0), B_UNDER - 0.0085 + E("B_OFF", 0.0)
    cap = E("L2_CAP", 16.0)
    pre = lid_pt(0.0, a_f + 0.03, b_f - 0.02, XT)
    appA = [(pre + np.array([0.0, -0.03, 0.10]), R["ornt"](0.0)), (pre, R["ornt"](0.0)), (lid_pt(0.0, a_f, b_f, XT), R["ornt"](0.0))]
    thsA = [t for t in (0, 4, 8, 12) if t < cap - 1] + [cap]
    arcA = [(D(t), lid_pt(D(t), a_f, b_f + pr, XT), R["ornt"](D(t))) for t in thsA]
    a_e, b_e = A_EDGE - E("E_AIN", 0.03 if FLAT else 0.008), B_UNDER - 0.0085 + E("E_BOFF", 0.0)
    hoff = np.array([XE - XT, -E("E_HY", 0.03), -E("E_HZ", 0.045)])
    z0 = float(lid_pt(0.0, a_f, b_f + pr, XT)[2])

    def hov(tgt):                                   # the left tip rides beside the tab hand, below and in front of the edge;
        p = tgt + hoff                              # flat hand: it slides in under the plate once the gap is open (8 -> 16 deg)
        if FLAT:
            th = math.asin(float(np.clip((tgt[2] - z0) / a_f, 0.0, 1.0)))
            w = mj((th - D(E("E_IN0", 8.0))) / D(E("E_IN1", 16.0) - E("E_IN0", 8.0)))
            p = (1 - w) * p + w * lid_pt(th, a_e, b_e - E("E_HB", 0.035), XE)
        return p
    SM = E("L2_SM", 0.02)
    A = EdgeReach("R", appA, arcA, [], q_name="toilet_lid_q", th_end=9.0, lead=E("LEAD", 0.05), rate=E("RATE", 0.3), T_app=E("TAPP", 3.2),
                  T_rel=1.0, point=R["point"], hand_pose={**R["pose"], **L["pose"]}, hand_cmd={**R["hand"], **L["hand"]}, scene_geoms=SG, hand_scene=[],
                  arc_timeout=1e6, log=True, F_min=E("FMIN", 1.0), stiff={"R_arm": 1.0, "R_hand": 1.0, "L_arm": 1.0, "L_hand": 1.0},
                  lead_i_rate=E("LIR", 0.1), lead_i_max=E("LIM", 0.12), com_bias=E("COMB", 0.025), force=R["force"],
                  sup_side="L", sup_pt=L["point"], sup_dir=[L["sx"], 0.0, 0.0], sup_fixed=hov, sup_wdir=[0.0, 1.0, 0.0], all_dual=True,
                  app_arm=False, corr_arm=False, self_margin=SM, w_lim=E("L2_WLIMA", 3.0), lim_side="L")

    def mkB(th_m):
        t0 = th_m
        preB = lid_pt(t0, a_e + E("E_PA", 0.0 if FLAT else 0.03), b_e - E("E_PB", 0.02 if FLAT else 0.03), XE)
        app = [(preB, L["ornt"](0.0)), (lid_pt(t0, a_e, b_e, XE), L["ornt"](0.0))]
        ths = [t0] + [D(t) for t in (20, 30, 40, 50, 60, 70, 80, 88, 94, 100) if D(t) > t0 + D(3)]
        arc = [(t, lid_pt(t, a_e, b_e + pr, XE), L["ornt"](t if i else 0.0)) for i, t in enumerate(ths)]
        tl = ths[-1]
        rel = [(lid_pt(tl, a_e - E("RELD", 0.0), b_e - E("RELB", 0.08), XE), L["ornt"](tl))] if E("RELB", 0.04) > 0 else []
        return EdgeReach("L", app, arc, rel, q_name="toilet_lid_q", th_end=D(E("TH_END", 94)), lead=E("E_LEAD", 0.15), rate=E("E_RATE", 0.4),
                         T_app=E("E_TAPP", 1.3), T_rel=1.0, point=L["point"], hand_pose=L["pose"], hand_cmd=L["hand"], scene_geoms=SG,
                         hand_scene=[], arc_timeout=E("ATO", 11.0), log=True, F_min=E("FMIN", 1.0), stiff={"L_arm": 1.0, "L_hand": 1.0},
                         lead_i_rate=E("E_LIR", 0.1), lead_i_max=E("E_LIM", 0.10), com_bias=0.0, force=L["force"], name="edge_reach",
                         sup_side="R", sup_pt=R["point"], sup_dir=[R["sx"], 0.0, 0.0],
                         self_margin=E("L2_SMB", 0.008), app_arm=E("L2_APPARM", 1) > 0, ref_meas=E("L2_REFM", 1) > 0, upper_only=E("L2_UPPER", 1) > 0, w_near=E("L2_WNEAR", 1.5),
                         corr_mode="arm", corr_iters=int(E("E_CORR", 1)), arc0_arm=E("E_ARC0ARM", 1) > 0,
                         tan_ref=(a_e, XE) if E("E_TAN", 1) > 0 else None, tan_gain=E("E_TANG", 8.0), w_lim=E("L2_WLIMB", 3.0), lim_side="L")

    return [Hold(0.3), TwoHandLid(A, mkB, D(cap)), ArcRise("L", T=E("TRISE", 3.0), hand_open={k: 0.0 for k in L["hand"]}, via=False)]
