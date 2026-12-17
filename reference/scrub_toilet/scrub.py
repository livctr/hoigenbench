"""scrub_toilet stages after the brush take: carry (HeldReach: the whole-body planner on the brush HEAD as the hand's
working point), scrub (BowlServo: a ToolServo copy that presses radially on the bowl wall inside a force band), return.
Knobs: SC_*."""
from __future__ import annotations

import math
import os

import numpy as np

from _lib import cylwrap as CW
from _lib import pour as PL
from _lib import toolservo as TS
from arcreach import PoseReach
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose

import brush as BR

E = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
_S: dict = {}
HEAD_R = 0.04


def bowl(ctx):
    b = ctx.info["constants"]["objects"]["toilet"]["bowl"] if "constants" in ctx.info else ctx.scene.constants["objects"]["toilet"]["bowl"]
    return np.array(b["centre_world"], float), np.array(b["cells_world"], float), np.array(b["cell_normals_world"], float)


class _Proxy:
    def __init__(self, ctx, qpos):
        self._c, self.obs = ctx, dict(ctx.obs, mj_qpos=np.asarray(qpos, float).copy())

    def __getattr__(self, k):
        return getattr(self._c, k)


def stand_qpos(ctx):
    if "stand" not in _S and os.environ.get("SC_STAND_NPZ"):         # dev resume only
        _S["stand"] = np.load(os.environ["SC_STAND_NPZ"], allow_pickle=True)["obs_mj_qpos"]
    return _S.get("stand")


def save_stand0(ctx):
    """The planners' seed posture is the t = 0 standing posture (identical in every run). Seeded from the posture
    MEASURED after the lid stage the chained planner changed basin with every upstream change (carry end hip 41 / 67 deg,
    one plan with 86 mm knot errors that lost the stance)."""
    _S["stand0"] = np.asarray(ctx.obs["mj_qpos"], float).copy()
    if os.environ.get("SC_STAND_OUT"):                               # dev only
        np.savez(os.environ["SC_STAND_OUT"], obs_mj_qpos=_S["stand0"])


def save_stand(ctx):
    if "stand0" in _S and E("SC_STAND0", 0) > 0:               # OFF: the carry from the t = 0 seed found a third basin (hip 94)
        _S["stand"] = _S["stand0"]
        return
    _S["stand"] = np.asarray(ctx.obs["mj_qpos"], float).copy()
    if os.environ.get("SC_STAND_OUT"):                               # dev only
        np.savez(os.environ["SC_STAND_OUT"], obs_mj_qpos=_S["stand"])


def dbg_pose(ctx, tag="DBG"):
    """Dev print: commanded vs measured joints (largest gaps), hand and brush head position, brush tilt."""
    import mujoco
    k = ctx.kin
    m = k.m
    d = mujoco.MjData(m)
    d.qpos[:] = ctx.obs["mj_qpos"]
    mujoco.mj_kinematics(m, d)
    gaps = {}
    for n, i in ctx.cmd.index.items():
        try:
            a = int(m.jnt_qposadr[m.joint(n).id])
        except Exception:                                            # noqa: BLE001
            continue
        g = math.degrees(float(ctx.cmd.targets[i]) - float(d.qpos[a]))
        if abs(g) > 2.0 and not any(f in n for f in ("thumb", "index", "middle", "ring", "little")):
            gaps[n] = round(g, 1)
    p, R = PL.obj_frame(ctx, "brush")
    print(tag, round(float(ctx.t), 2), "hand", np.round(d.xpos[m.body("RightHand").id], 3).tolist(), "head", np.round(p, 3).tolist(),
          "tilt", round(math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2]))))), 1), "cmd-meas deg", gaps,
          "F", {k_: round(v, 1) for k_, v in CW.grip_forces(ctx, "R", "brush").items()},
          "slip mm/deg", [round(v, 1) for v in CW.slip(ctx.blackboard["cylwrap"]["brush"]["ref"], CW.in_hand(ctx, "R", "brush"))]
          if "ref" in ctx.blackboard.get("cylwrap", {}).get("brush", {}) else None,
          "axis tilt in hand deg", round(math.degrees(math.acos(max(-1.0, min(1.0, float(ctx.blackboard["cylwrap"]["brush"]["ref"][1][:, 2] @ CW.in_hand(ctx, "R", "brush")[1][:, 2]))))), 1)
          if "ref" in ctx.blackboard.get("cylwrap", {}).get("brush", {}) else None,
          "bowl N", round(TS.contact_force(ctx, ("brush_head",), ("toilet_bowl",)), 1),
          "head any N", {f'{c["a"]}>{c["b"]}': round(float(c["force"]), 1) for c in ctx.obs["contacts"] if (c["a"].startswith("brush") and c["b"].startswith("toilet")) or (c["b"].startswith("brush") and c["a"].startswith("toilet"))}, flush=True)


def left_out_knots(ctx):
    from hoigenbench.skills.reach import commanded
    q = commanded(ctx, ["L_shoulder_abd", "L_elbow_flex"])
    _S["L0"] = dict(q)
    return [{"L_shoulder_abd": q["L_shoulder_abd"] + E("LH_ABD", 0.35), "L_elbow_flex": q["L_elbow_flex"] + E("LH_ELB", 0.3)}]


def prep(pl):
    """Dev (ST_PREP=1). (1) The planner's legs are symmetric and its root has no lateral / yaw freedom, but its planted
    feet are the MEASURED ones: after the lid stage the left foot is 11.7 mm off the symmetric model, the (near hard) foot
    residual cannot be met and every solve ends in a 69 deg bend (cost 1.3-1.6 vs 0.003 at the official start). The feet
    are re-referenced to the model's own at the start posture. (2) Trunk twist <= SC_TW (right shoulder forward only),
    side bend <= SC_LT, spinal flexion <= SC_SPF deg (totals; without the flexion bound the take is 50-73 deg of spine)."""
    pl.apply(pl.x0())
    for s_, (b, p0, R0) in list(pl.feet.items()):
        pl.feet[s_] = (b, pl.d.xpos[b].copy(), pl.d.xmat[b].reshape(3, 3).copy())
    tw, lt, spf = math.radians(E("SC_TW", 15.0)), math.radians(E("SC_LT", 8.0)), math.radians(E("SC_SPF", 20.0))
    fr = {"Spine1_rot": 0.08, "Spine2_rot": 0.32, "Chest_rot": 0.60}
    for n in pl.names_more:
        if n in fr:
            pl.rng[n] = (max(pl.rng[n][0], -1e-3), min(pl.rng[n][1], tw * fr[n] + 1e-3))
        elif n.endswith("_lat"):
            pl.rng[n] = (max(pl.rng[n][0], -lt / 3), min(pl.rng[n][1], lt / 3))
    for n in pl.names_sp:
        pl.rng[n] = (max(pl.rng[n][0], -math.radians(5.0) / 3), min(pl.rng[n][1], spf / 3))


class PrepReach(PoseReach):
    def _prep(self, pl):
        if E("ST_PREP", 1) > 0:
            prep(pl)


class HandKeep(Skill):
    """Dev resume only (the grasp regulator's state is not in a snapshot): rebuild the cylwrap regulator on the present
    finger targets and keep regulating, as `br_hold` does in a full run."""

    def __init__(self, side, name="hand_keep"):
        self.side, self.name, self.claims = side, name, (f"{side}_hand",)

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        w = BR.wrap(ctx, E("BR_GAM", 60), E("BR_TS", -1))
        q0 = commanded(ctx, list(w.q_contact))
        self.reg = CW._Reg(self.side, "brush", q0, w.press_dirs(), dict(thumb=E("BR_FT", 8), index=4, middle=4, ring=4, little=2))
        ctx.blackboard.setdefault("cylwrap", {})["brush"] = {"q": dict(q0), "reg": self.reg, "ref": CW.in_hand(ctx, self.side, "brush")}
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        self.reg.update(ctx)
        ctx.blackboard["cylwrap"]["brush"]["q"] = dict(self.reg.q)
        return Status.RUNNING


class Firm(Skill):
    """Raise the wrap's per-digit force targets before the scrub (the carry's 8 / 4 / 4 / 4 / 2 N wrap lost the thumb
    under a 2-4 N head load on the 0.49 m lever in a dev run) and wait T for the regulator to reach them. Claims nothing:
    the hand lane's hold keeps running the same regulator."""

    def __init__(self, targets, T=0.8, past_max=0.9, name="firm"):
        self.tg, self.T, self.pm, self.name, self.claims = dict(targets), float(T), float(past_max), name, ()

    def start(self, ctx):
        g = ctx.blackboard.get("cylwrap", {}).get("brush")
        if g is not None:
            g["reg"].tg.update(self.tg)
            g["reg"].past_max = self.pm
            g["ref"] = CW.in_hand(ctx, "R", "brush")
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class HeldReach(PoseReach):
    """PoseReach with a tool in the hand: the working point is the tool's origin (brush head centre) as MEASURED in the
    hand frame at start, and one orientation term keeps the tool's axis on a world direction (yaw about it is free)."""

    def __init__(self, side, head_knots, obj="brush", axis_world=(0.0, 0.0, 1.0), w=2.0, **kw):
        self._hk, self.obj, self._aw, self._w = head_knots, obj, axis_world, float(w)
        super().__init__(side, self._knots, hand_fn=None, **kw)
        self.claims = ("legs", "trunk", f"{side}_arm")

    def _pctx(self, ctx):
        """Plan from the STANDING posture (the planner bounds the pelvis pitch to -17 deg of its start and regularises to
        it: started from the deep bend of the brush take it stays in a deep squat)."""
        q = stand_qpos(ctx)
        self._ctx = ctx
        return ctx if q is None else _Proxy(ctx, q)

    def _prep(self, pl):
        # joints the planner does not own keep their COMMANDED value in its model (the take's arm IK left the
        # clavicle at -18 deg of protraction; the planner assumed the standing 0 and the head ended 0.2 m off in x)
        for n in (f"{self.side}_clav_elev", f"{self.side}_clav_prot"):
            if n in self._ctx.cmd.index and n not in pl.names_more:
                pl.q0[int(pl.m.jnt_qposadr[pl.m.joint(n).id])] = float(self._ctx.cmd.targets[self._ctx.cmd.index[n]])
        pl.d.qpos[:] = pl.q0
        if E("ST_PREP", 1) > 0:
            prep(pl)
        sl, rl = getattr(self, "sp_lo", None), getattr(self, "rot_lo", None)
        if sl:                                               # summed spinal flexion >= sp_lo deg (the chain went 20 -> 5 -> 20 deg
            for n in pl.names_sp:                            # and snapped back in one knot: 62.7 deg/s at 35.55 s)
                pl.rng[n] = (min(max(pl.rng[n][0], math.radians(sl) / 3), pl.rng[n][1] - 1e-3), pl.rng[n][1])
        if rl:                                               # same for the twist (right shoulder forward): 1.5 -> 16 deg in one knot
            fr = {"Spine1_rot": 0.08, "Spine2_rot": 0.32, "Chest_rot": 0.60}
            for n in pl.names_more:
                if n in fr:
                    pl.rng[n] = (min(max(pl.rng[n][0], math.radians(rl) * fr[n]), pl.rng[n][1] - 1e-3), pl.rng[n][1])
        hm = getattr(self, "hip_min", None)
        if hm:                                               # the body does not straighten up fully between two bent postures
            for a_, _b in pl.names_sym:
                if "hip_flex" in a_:
                    pl.rng[a_] = (max(pl.rng[a_][0], math.radians(hm)), pl.rng[a_][1])

    def _x0(self, pl):
        if E("ST_PREP", 1) > 0:
            return pl.x0()
        return self._x0_multi(pl)

    def _x0_multi(self, pl):
        """Multi-start. The plain standing seed can fall into a deep-bend local minimum (pitch 69, spine
        -24); a pre-bent seed finds the near-upright posture with the forearm above the handle (scan: pelvis 11-23)."""
        tgt, orient = self.approach[0]
        best = None
        for sd in (None, 0.5, 1.0):
            x = pl.x0()
            if sd is not None:
                x = x.copy(); x[2], x[3], x[4] = sd, 1.3 * sd, 0.6 * sd
            pl.apply(x)
            p0, xs = pl.palm().copy(), x
            for k in range(1, 5):
                r = self._solve(pl, (1 - k / 4) * p0 + (k / 4) * np.asarray(tgt, float), orient, x)
                x = r["x"]
            sc = 1e3 * r["err_m"][self.side] + max(r["orient_err_deg"] or [0.0]) + 0.2 * math.degrees(x[2] + abs(sum(x[6:9])))
            print("HELD seed", sd, "score", round(sc, 1), "pitch", round(math.degrees(x[2])), "spine", round(math.degrees(sum(x[6:9]))), flush=True)
            if best is None or sc < best[0]:
                best = (sc, xs)
        pl.apply(best[1])
        return best[1]

    def _path(self, P, u):
        """Knot timing by HEAD path length (the base class uses joint-space length: the unbend leg took 4 of 4.5 s and
        the traverse ran at 0.2 m/s); leg 0 (present posture -> first knot, same head point) gets the share `self.s0`."""
        if P is not getattr(self, "app", None) or getattr(self, "_hs", None) is None or len(self._hs) != len(P):
            return PoseReach._path(P, u)
        s = self._hs
        i = int(np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(P) - 2))
        a = float(np.clip((u - s[i]) / max(s[i + 1] - s[i], 1e-9), 0.0, 1.0))
        return {k: (1 - a) * P[i][k] + a * P[i + 1][k] for k in P[0]}

    def _solve(self, pl, tgt, orient, x):
        """Escape from the shallow basin. Chained from a near-upright knot the planner can stay too upright to reach
        the next head point (carry: the last knots 8-15 mm short at hip 41 deg, shoulder 5 cm further from the bowl, far
        wall of the lower ring then out of the arm's reach). When a knot misses by more than `rebend_mm`, it is solved
        again from deeper-bent seeds (pelvis / hip / knee) and the better solution kept."""
        hp = getattr(self, "hip_prof", None)
        if hp:                                                # hip flexion prescribed along the head path (corridor +-2 deg)
            h = math.radians(hp(np.asarray(tgt, float)))
            hipn = [a_ for a_, _b in pl.names_sym if "hip_flex" in a_][0]
            wd = getattr(self, "prof_w", 0.035)
            pl.rng[hipn] = (h - wd, h + wd)
            x = np.array(x, float)
            if abs(x[3] - h) > 0.17:                          # far seed (the standing posture): start on the bend family
                x[2], x[4] = 0.54 * h, 0.5 * h + 0.03
            x[3] = float(np.clip(x[3], h - 0.85 * wd, h + 0.85 * wd))
            kp = getattr(self, "knee_prof", None)
            if kp:                                            # the knee too (inside the +-2 deg hip corridor the chain
                kk = math.radians(kp(np.asarray(tgt, float)))  # still changed family between two knots: knee +3, pitch -5 deg,
                kn = [a_ for a_, _b in pl.names_sym if "knee_flex" in a_][0]   # margin 3.7 mm)
                pl.rng[kn] = (kk - wd, kk + wd)
                x[4] = float(np.clip(x[4], kk - 0.85 * wd, kk + 0.85 * wd))
        if getattr(self, "hip_min", None):
            lo, hi = pl.bounds()
            x = np.clip(np.asarray(x, float), np.asarray(lo) + 1e-6, np.asarray(hi) - 1e-6)
        r = super()._solve(pl, tgt, orient, x)
        if hasattr(self, "_xs"):
            self._xs.append(np.array(r["x"], float))
        tol = getattr(self, "rebend_mm", None)
        if not tol or 1e3 * r["err_m"][self.side] <= tol:
            return r
        best = r
        for d in (10.0, 20.0, 30.0):
            x2 = np.array(r["x"], float).copy()
            x2[2] += math.radians(0.5 * d); x2[3] += math.radians(d); x2[4] += math.radians(0.5 * d)
            r2 = super()._solve(pl, tgt, orient, x2)
            if r2["err_m"][self.side] < best["err_m"][self.side] - 0.002:
                best = r2
            if 1e3 * best["err_m"][self.side] <= tol:
                break
        if best is not r:
            print("HELD rebend err mm", round(1e3 * r["err_m"][self.side], 1), "->", round(1e3 * best["err_m"][self.side], 1),
                  "hip", round(math.degrees(r["x"][3]), 1), "->", round(math.degrees(best["x"][3]), 1), flush=True)
        pl.apply(best["x"])                                   # the planner's model is left at the kept solution
        return best

    def start(self, ctx):
        self._xs = []
        super().start(ctx)
        ht = getattr(self, "hip_tgt", None)
        if ht:
            self._pin_hip(ht)

    def _pin_hip(self, ht):
        """The end posture of the chain is PINNED, not left to the planner's basin (hip 41 / 46 / 61 deg for the same
        head point; the scrub's arm-only servo then has or has not the reach for the lower ring's far wall). Second pass
        over the knots after the most upright one: each is solved again with the hip flexion fixed on the first pass's
        profile scaled to end at `ht` deg, chained from the knot before (the planner's model is set by pl.apply)."""
        pl, n = self.pl, len(self.approach)
        X = [np.array(self._xs[3 + 2 * i], float) for i in range(n)]
        hips = [math.degrees(x[3]) for x in X]
        im = 1 + int(np.argmin(hips[1:]))
        if im >= n - 1 or hips[-1] - hips[im] < 5.0 or hips[-1] >= ht - 3.0:
            print("HELD pin: kept (no bend leg, or already deep)", [round(h, 1) for h in hips], flush=True)   # the deep basin (hip 67, 2.5 mm) is fine as planned
            return
        hipn = [a_ for a_, _b in pl.names_sym if "hip_flex" in a_][0]
        rng0, x = pl.rng[hipn], X[im].copy()
        for i in range(im + 1, n):
            h = math.radians(hips[im] + (hips[i] - hips[im]) * (ht - hips[im]) / (hips[-1] - hips[im]))
            k = h / max(X[i][3], 1e-3)
            pl.rng[hipn] = (h - 0.004, h + 0.004)
            x = x.copy(); x[2], x[3], x[4] = k * X[i][2], h, k * X[i][4]
            pl.apply(x)
            r = PoseReach._solve(self, pl, self.approach[i][0], self.approach[i][1], x)
            x = np.array(r["x"], float)
            self.app[i + 1] = dict(r["targets"])
            print("PLAN2", i, {"err_mm": round(1e3 * r["err_m"][self.side], 1), "orient": r["orient_err_deg"], "self_mm": round(1e3 * r["self_clear_m"], 1),
                               "pitch": round(math.degrees(x[2]), 1), "spine": round(math.degrees(sum(x[6:9])), 1), "hip": round(math.degrees(x[3]), 1),
                               "knee": round(math.degrees(x[4]), 1), "was_hip": round(hips[i], 1)}, flush=True)
        pl.rng[hipn] = rng0                                    # a pinned end correction lost coverage (0.94 / 0.63 vs 0.98 / 0.77)
        self.arcq = np.array([[r["targets"][n_] for n_ in self.names]])
        self.rel = [dict(r["targets"])]
        self.x_c, self.q_c = x.copy(), dict(r["targets"])

    def _knots(self, ctx):
        body = "RightHand" if self.side == "R" else "LeftHand"
        rp, rR, _ = CW.in_hand(ctx, self.side, self.obj)
        self.pkw["point"] = (body, [float(v) for v in rp])
        K = []
        for kn in (self._hk(ctx) if callable(self._hk) else self._hk):
            p, aw = (kn, self._aw) if not isinstance(kn, tuple) else kn
            K.append((np.asarray(p, float), [{"body": body, "local": [float(v) for v in rR[:, 2]], "world": [float(v) for v in aw], "w": self._w}]))
        d = [float(np.linalg.norm(K[i + 1][0] - K[i][0])) for i in range(len(K) - 1)]
        s0 = getattr(self, "s0", None)
        self._hs = None if (s0 is None or sum(d) < 1e-6) else np.r_[0.0, s0, s0 + (1 - s0) * np.cumsum(d) / sum(d)]
        print("HELD in-hand p", np.round(rp, 3).tolist(), "axis", np.round(rR[:, 2], 3).tolist(), flush=True)
        return K


def _vertical(R0):
    """The rotation nearest R0 whose z axis is world z (keeps the brush's yaw)."""
    z = R0[:, 2]
    ax = np.cross(z, [0, 0, 1.0])
    s = float(np.linalg.norm(ax))
    if s < 1e-9:
        return R0.copy()
    return PL.rot_about(ax / s, math.asin(min(1.0, s))) @ R0


def ring(ctx, rows, laps, pen):
    """Head-centre knots at the 12 facet CORNERS of the ring whose contact line is midway between cell rows `rows`."""
    c, cw, cn = bowl(ctx)
    mid = [0.5 * (cw[12 * rows[0] + j] + cw[12 * rows[1] + j]) + (HEAD_R - pen) * cn[12 * rows[0] + j] for j in range(12)]
    K = []
    j0 = int(E("SC_J0", 9))                                  # start at the near wall (-y), go round
    n = int(round(12 * laps)) + 1
    for i in range(n):
        a, b = mid[(j0 + i) % 12], mid[(j0 + i + 1) % 12]
        m = 0.5 * (a + b)
        k = np.array([c[0] + (m[0] - c[0]) / math.cos(math.radians(15)) ** 2, c[1] + (m[1] - c[1]) / math.cos(math.radians(15)) ** 2, m[2]])
        K.append(k)
    return K


def scrub_poses(ctx):
    c, cw, cn = bowl(ctx)
    p0, R0 = PL.obj_frame(ctx, "brush")
    Rv = _vertical(R0)
    Rup = Rv
    tl = E("SC_TLT", 12.0 if BR.FIST() else 0.0)             # handle top tilted SC_TLT deg toward azimuth SC_TAZ (plan-time
    if tl > 0:                                               # scan: 45 / 12 gives arm IK error 0.0 at six wall points x two rows,
        az = math.radians(E("SC_TAZ", 45.0))                 # trunk fixed; vertical gives 30-65 at the near wall)
        Rv = PL.rot_about(np.array([-math.sin(az), math.cos(az), 0.0]), math.radians(tl)) @ Rv
    pen = E("SC_PEN", 0.002)
    up = ring(ctx, (0, 1), E("SC_LAP_U", 2.0), pen)
    lo = ring(ctx, (2, 3), E("SC_LAP_L", 1.5), pen)
    P = [(np.array([c[0], c[1], up[0][2]]), Rv, False)]
    if E("SC_ONE", 0) > 0:                                   # dev acceptance rig: one short wall segment, pressed
        return P + [(up[0], Rv, True), (up[1], Rv, True)]
    P += [(k, Rv, True) for k in up]

    az_lo = az if tl > 0 else 0.0
    if tl > 0 and E("SC_TLOSH", 0) > 0:
        # (OFF: made coverage worse, 0.69-0.79): on the lower ring the handle top leans toward the right SHOULDER (measured at the scrub's start), not toward
        # the fixed azimuth SC_TAZ: with the carry's body 3-5 cm further from the bowl (hip 41 instead of 46-61 deg; the
        # planner's end posture varies run to run) the far wall of the lower ring was out of the arm's reach (elbow 4 deg,
        # head 10 mm high and 20 mm inside, 10 of 48 cells missed).
        k_ = ctx.kin; k_.sync(ctx.obs["mj_qpos"]); k_._fk()
        sh = np.array(k_.d.xpos[k_.m.body("RightArm").id])
        az_lo = math.atan2(float(sh[1] - c[1]), float(sh[0] - c[0]))
        print("SCRUB lower-ring lean azimuth deg", round(math.degrees(az_lo), 1), "shoulder", np.round(sh, 3).tolist(), flush=True)

    def Rlo(k):
        """On the lower ring the brush's disk (r 0.06, 0.1 m above the head) sits at the rim: a handle leaning toward
        the wall being scrubbed pushes the disk into it (3 N disk-bowl, head off the wall, 73 mm in-hand slip). The
        tilt fades to 0 where the wall lies in the tilt's direction."""
        if tl <= 0 or E("SC_TW", 1) <= 0:
            return Rv
        w = float(np.clip(1.0 - math.cos(math.atan2(k[1] - c[1], k[0] - c[0]) - az_lo), 0.0, 1.0))
        return PL.rot_about(np.array([-math.sin(az_lo), math.cos(az_lo), 0.0]), math.radians(E("SC_TLTLO", tl)) * w) @ Rup
    P += [(k, Rlo(k), True) for k in lo]
    P += [(np.array([c[0], c[1], lo[-1][2] + 0.03]), Rup, False), (np.array([c[0], c[1], E("SC_ZOUT", 0.56)]), Rup, False)]
    _S["c"] = c
    print("SCRUB ring z", round(up[0][2], 3), round(lo[0][2], 3), "r", round(float(np.hypot(*(up[0][:2] - c[:2]))), 3),
          round(float(np.hypot(*(lo[0][:2] - c[:2]))), 3), flush=True)
    return P


def arm_solve(ctx, G, seed):
    w = BR.wrap(ctx, E("BR_GAM", 60), E("BR_TS", -1))
    e, pen, q = BR.asolve(ctx, "R", G, w.q(1.0), seed=seed, trunk=False)
    return e, q


class BowlServo(TS.ToolServo):
    """ToolServo with (a) the press along the bowl's outward radial direction at the desired head position (d > 0 =
    outward), stepped to keep the head-bowl force in floor=(Fmin, Fmax, heads, bowls); (b) constant path speed v with
    smooth ends (T = length / v + ramp) instead of one minimum-jerk sweep."""

    def __init__(self, *a, v=0.08, ramp=1.0, centre=None, **kw):
        super().__init__(*a, **kw)
        self.v, self.ramp, self.centre = float(v), float(ramp), centre

    def start(self, ctx):
        super().start(ctx)
        P = self.P
        seg = [float(np.linalg.norm(P[i + 1][0] - P[i][0])) for i in range(len(P) - 1)]
        self.L = sum(seg)
        self.S = np.concatenate([[0.0], np.cumsum(seg) / max(self.L, 1e-9)])
        self.T = self.L / self.v + self.ramp
        self.timeout_s = self.T + 6.0
        self.t_expected_end = ctx.t + self.T + 0.3
        self.d = 0.0
        self.cxy = np.asarray(self.centre(ctx) if callable(self.centre) else self.centre, float)[:2]
        print("SCRUB path m", round(self.L, 3), "T", round(self.T, 1), flush=True)
        if E("SC_TSCAN", 0) > 0:                               # dev: plan-time IK error over handle tilt at wall points
            c, cw, cn = bowl(ctx)
            Rv = P[1][1]
            for row in (0, 3):
                for j in (9, 7, 11, 6, 0, 3):
                    hp = cw[12 * row + j] + (HEAD_R - 0.002) * cn[12 * row + j]
                    out = []
                    for az in (None, 0, 45, 90, 135, 180, 270):
                        for tl in ((0,) if az is None else (12, 24)):
                            ax = np.array([0, 0, 1.0]) if az is None else np.array([-math.sin(math.radians(az)), math.cos(math.radians(az)), 0.0])
                            R = PL.rot_about(ax, math.radians(tl)) @ Rv
                            Rw = R @ self.rR.T
                            for tr in (False, True):
                                e, pen, q = BR.asolve(ctx, "R", Pose(hp - Rw @ self.rp, Rw), BR.wrap(ctx, 60, -1).q(1.0), seed=None, trunk=tr)
                                out.append((az, tl, int(tr), round(e, 1)))
                    print("TSCAN row", row, "j", j, out, flush=True)

    def _rel(self, ctx):
        """The brush is round: its spin about the handle in the hand is not an error. The measured in-hand rotation
        is replaced by the reference turned the shortest way onto the measured handle axis (in a dev run the servo chased
        100 deg of spin with the wrist and lost the wrap)."""
        rp, rR = super()._rel(ctx)
        R0 = getattr(self, "rR0", None)
        if R0 is None:
            return rp, rR
        z0, z = R0[:, 2], rR[:, 2]
        ax = np.cross(z0, z)
        sn = float(np.linalg.norm(ax))
        if sn < 1e-9:
            return rp, R0.copy()
        return rp, PL.rot_about(ax / sn, math.atan2(sn, float(z0 @ z))) @ R0

    def prog(self, t):
        T, r = self.T, self.ramp
        t = float(np.clip(t, 0.0, T))
        vm = 1.0 / (T - r)
        if t < r:
            return 0.5 * vm * t * t / r
        if t > T - r:
            return 1.0 - 0.5 * vm * (T - t) ** 2 / r
        return vm * (t - 0.5 * r)

    def step(self, ctx):
        from _lib.finehand import ArmDriver, commanded, write
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        t = ctx.t - self.t0
        if ctx.t - self.tk >= self.dt - 1e-9:
            rp, rR = self._rel(ctx)
            dv = rp - self.rp0
            n = np.linalg.norm(dv)
            if n > self.max_corr[0]:
                rp = self.rp0 + dv * self.max_corr[0] / n
            self.rp = self.rp + self.alpha * (rp - self.rp)
            self.rR = self.rR @ TS._exp(self.alpha * TS._rotvec(self.rR.T @ rR))
            w = TS._rotvec(self.rR0.T @ self.rR)
            if np.linalg.norm(w) > self.max_corr[1]:
                self.rR = self.rR0 @ TS._exp(w * self.max_corr[1] / np.linalg.norm(w))
            p, R, fl = self.des(self.prog(t + self.dt))
            pm, Rm = self.frame(ctx)
            pn, _, fn = self.des(self.prog(t))
            F = TS.contact_force(ctx, self.floor[2], self.floor[3])
            if fn:
                if F < self.floor[0]:
                    self.d = min(self.d + self.press_step, self.press_max)
                elif F > self.floor[1]:
                    self.d = max(self.d - self.press_step, -self.press_max)
            self.terr.append((round(ctx.t, 2), np.round((np.asarray(pm) - pn) * 1e3).tolist(), fn, round(F, 1), round(self.d * 1e3, 1)))
            rad = p[:2] - self.cxy
            nr = float(np.linalg.norm(rad))
            off = np.array([rad[0] / nr, rad[1] / nr, 0.0]) * self.d if (fl and nr > 1e-6) else np.zeros(3)
            Rw = R @ self.rR.T
            pw = p + off - Rw @ self.rp
            e, q = self.solve(ctx, Pose(pw, Rw), self.qb)
            self.errs.append(round(e, 1))
            self.qa = commanded(ctx, list(q))
            self.qb, self.tk = q, ctx.t
        u = float(np.clip((ctx.t - self.tk + ctx.dt) / self.dt, 0, 1))
        write(ctx, {n: (1 - u) * self.qa[n] + u * self.qb[n] for n in self.qb})
        for g, s in self.stiff_.items():
            ctx.cmd.stiff(g, s)
        if t >= self.T + 0.25:
            ctx.mark(skill=self.name, event="done", ik_err_max=max(self.errs), d_mm=round(self.d * 1e3, 1))
            if self.log:
                self.log(self)
            return Status.DONE
        return Status.RUNNING


def _log(sv):
    F = [r[3] for r in sv.terr if r[2]]
    er = [float(np.linalg.norm(r[1])) for r in sv.terr if r[2]]
    print("SERVO", sv.name, "ik max", max(sv.errs), "F med/p95/max", np.round(np.percentile(F, [50, 95, 100]), 1).tolist() if F else None,
          "share F>=1", round(float(np.mean(np.array(F) >= 1.0)), 2) if F else None, "track mm med/max", round(float(np.median(er)), 1) if er else None,
          round(max(er), 1) if er else None, flush=True)
    for r in sv.terr[::int(E("SC_LOGN", 10))]:
        print("  ", r, flush=True)


def carry_knots(ctx):
    """The carry over the seat is TILTED (handle top back toward the right shoulder, SC_TILT deg): with the brush
    vertical at head z >= 0.50 the wrist must be at ~1.03 with the forearm above it, and the planner falls into the deep
    bend (pitch 68 at every seed); the scan's near-upright postures all have the wrist at z <= ~0.93."""
    c, _, _ = bowl(ctx)
    zc = E("SC_ZC", 0.50)
    t = math.radians(E("SC_TILT", 40.0))
    d = np.array([E("SC_TX", 0.3), -1.0, 0.0]); d /= np.linalg.norm(d)
    ax = tuple(float(v) for v in (math.sin(t) * d + np.array([0.0, 0.0, math.cos(t)])))
    return [(np.array([E("SC_VX", 0.20), E("SC_VY", 0.20), zc]), ax), (np.array([c[0], c[1] - 0.02, zc]), ax),
            (np.array([c[0], c[1], E("SC_ZIN", 0.40)]), (0.0, 0.0, 1.0))]


def carry_knots2(ctx):
    """Dense head knots (every SC_DS m) on a rise - traverse - descend path with the brush vertical: PoseReach blends
    its knots in JOINT space, so with a 0.5 m lever sparse knots let the head wander (0.3 m off the line)."""
    c, _, _ = bowl(ctx)
    p0, _ = PL.obj_frame(ctx, "brush")
    zc, ds = E("SC_ZC", 0.55), E("SC_DS", 0.06)
    # the first knot (and the rise) SC_P0X / SC_P0Y m away from the seat's front corner: on the first leg the joint
    # blend let the head wander 4-9 cm toward the toilet and the handle rubbed the seat corner (1-3 N for 0.97 s, C4)
    p0 = np.array(p0, float) + np.array([E("SC_P0X", 0.04), E("SC_P0Y", -0.02), 0.0])
    _S["carry_p0"] = p0.copy()
    W = [np.array(p0, float), np.array([p0[0], p0[1], zc]), np.array([c[0], c[1], zc]), np.array([c[0], c[1], E("SC_ZIN", 0.42)])]
    K = [W[0].copy()]
    for a_, b_ in zip(W[:-1], W[1:]):
        n = max(1, int(math.ceil(float(np.linalg.norm(b_ - a_)) / ds)))
        K += [a_ + (b_ - a_) * (i + 1) / n for i in range(n)]
    return K


class Dbg(Skill):
    """Dev logger: scrub.dbg_pose every `every` s while `until` is false (claims nothing)."""

    def __init__(self, every=0.5, name="dbg"):
        self.every, self.name, self.claims = float(every), name, ()

    def start(self, ctx):
        self.tn = float(ctx.t)
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if ctx.t >= self.tn - 1e-9:
            self.tn += self.every
            dbg_pose(ctx, "DBG")
        return Status.RUNNING


def carry_steps(resume=False):
    S = []
    if resume:
        if BR.FIST():
            import fist as FI
            S.append(("hand_keep", FI.Hold(name="hand_keep"), "Rh"))
        else:
            S.append(("hand_keep", HandKeep("R"), "Rh"))
    if E("SC_DBG", 0) > 0:
        S.append(("dbg", Dbg(E("SC_DBG", 0.5)), "dbg"))
    sg = ["toilet_seat_front", "toilet_seat_r", "toilet_lid_plate"]
    kn = carry_knots2 if E("SC_K2", 1) > 0 else carry_knots
    hr = HeldReach("R", kn, T_app=E("SC_TC", 8.5), scene_geoms=sg, log=True, com_bias=0.0, stiff={"R_arm": 1.0},
                   corr_iters=int(E("SC_CI", 2)), name="carry")
    hr.s0 = E("SC_S0", 0.25)
    hr.rebend_mm = E("SC_REBEND", 0.0)      # OFF (plan-only probes: partial, not run in sim)
    hr.hip_min = E("SC_HIPMIN", 0.0)        # OFF (same)
    if E("SC_HPROF", 1) > 0:
        # the carry's body posture is PRESCRIBED, not left to the chained planner's basin (end hip 41 / 67 / 94 deg and
        # one stance loss for sub-degree changes of the seed): hip H0 at the lift, HM at the top of the rise, HE over the
        # bowl, HT at the end of the descent; the planner solves the rest (pitch / knee by balance, spine, arm).
        H0, HM, HE, HT = E("SC_H0", 56.0), E("SC_HM", 35.0), E("SC_HE", 42.0), E("SC_HT", 50.0)

        def prof(p):
            if "k" not in prof.__dict__:
                c, _, _ = bowl(hr._ctx)
                p0, _ = PL.obj_frame(hr._ctx, "brush")
                p0 = _S.get("carry_p0", p0)
                prof.k = (np.array(p0, float), np.array(c, float), E("SC_ZC", 0.55), E("SC_ZIN", 0.42))
            p0, c, zc, zin = prof.k
            sxy = float(np.clip(np.linalg.norm(p[:2] - p0[:2]) / max(np.linalg.norm(c[:2] - p0[:2]), 1e-6), 0.0, 1.0))
            if sxy < 1e-3:
                return H0 + (HM - H0) * float(np.clip((p[2] - p0[2]) / max(zc - p0[2], 1e-6), 0.0, 1.0))
            if sxy < 1.0 - 1e-3:
                return HM + (HE - HM) * sxy
            return HE + (HT - HE) * float(np.clip((zc - p[2]) / max(zc - zin, 1e-6), 0.0, 1.0))
        hr.hip_prof = prof
    hr.hip_tgt = E("SC_HIPT", 0.0)         # end posture pinned (hip flexion deg at the last knot); 0 = off
    hr.sp_lo, hr.rot_lo = E("SC_SPLO", 17.0), E("SC_ROTLO", 12.0)   # trunk kept on the bend family through the carry
    S.append(("carry", hr, "M"))
    return S


def scrub_steps():
    fl = (E("SC_FMIN", 1.2), E("SC_FMAX", 2.0 if BR.FIST() else 3.0), ("brush_head",), ("toilet_bowl",))
    k = E("SC_FIRM", 2.0)
    S = [("firm", Firm(dict(thumb=8 * k, index=4 * k, middle=4 * k, ring=4 * k, little=2 * k)), "M")]
    if BR.FIST():                                            # the fist is squeezed at the take (SeatSqueeze); no regulator to firm
        S = []
    if E("SC_DBG", 0) > 0 and E("SC_SKIP_CARRY", 0) > 0:
        S.append(("dbg", Dbg(E("SC_DBG", 0.5)), "dbg"))
    return S + [("scrub", BowlServo("R", scrub_poses, 10.0, lambda c: PL.obj_frame(c, "brush"), arm_solve, dt=E("SC_DT", 0.15), alpha=E("SC_AL", 0.3),
                                floor=fl, press_step=E("SC_PS", 0.0015), press_max=E("SC_PM", 0.03), stiff={"R_arm": 1.0}, name="scrub", log=_log,
                                v=E("SC_V", 0.11), centre=lambda c: bowl(c)[0]), "M")]


# ---- return the brush to its holder (reverse of the carry), let go, back the hand off -----------------------------
def ret_knots(ctx):
    """Dense head knots: rise over the bowl, traverse to above the holder (its MEASURED place), lower until the disk is
    SC_ZGAP above the holder's rim (head z = rim - 0.096 + gap)."""
    p0, _ = PL.obj_frame(ctx, "brush")
    ph, _ = PL.obj_frame(ctx, "brush_holder")
    zc, ds = E("SC_ZC", 0.55), E("SC_DS", 0.06)
    zr = float(ph[2]) + 0.2 - 0.096 + E("SC_ZGAP", 0.004)
    zh = float(ph[2]) + 0.2 + HEAD_R + E("SC_ZHOV", 0.04)       # hover: the head's underside SC_ZHOV above the holder's rim
    if _S.get("ret_low"):                                    # second reach (one reach lowered the head 92 mm off the axis,
        W = [np.array(p0, float), np.array([ph[0], ph[1], 0.5 * (zh + zr)]), np.array([ph[0], ph[1], zr])]   # onto the rim)
    else:
        W = [np.array(p0, float), np.array([p0[0], p0[1], zc]), np.array([ph[0], ph[1], zc]), np.array([ph[0], ph[1], zh])]
    K = [W[0].copy()]
    for a_, b_ in zip(W[:-1], W[1:]):
        n = max(1, int(math.ceil(float(np.linalg.norm(b_ - a_)) / ds)))
        K += [a_ + (b_ - a_) * (i + 1) / n for i in range(n)]
    print("RET holder", np.round(ph, 3).tolist(), "head from", np.round(p0, 3).tolist(), "knots", len(K), flush=True)
    return K


def low_solve(ctx, G, seed):
    w = BR.wrap(ctx, E("BR_GAM", 60), E("BR_TS", -1))
    e, pen, q = BR.asolve(ctx, "R", G, w.q(1.0), seed=seed, restarts=False, trunk=E("SC_LTR", 0) > 0)
    if E("SC_LDBG", 0) > 0:
        print("LOWIK", round(ctx.t, 2), "err", round(e, 1), "pen", round(pen, 1), "wrist z", round(float(G.p[2]), 3), flush=True)
    return e, q


def low_poses(ctx):
    """From the hover straight down the holder's MEASURED axis: the head is brought onto the axis and upright while
    its underside is still above the rim, then lowered until the disk is SC_ZGAP above the rim."""
    p0, R0 = PL.obj_frame(ctx, "brush")
    ph, _ = PL.obj_frame(ctx, "brush_holder")
    Rv = _vertical(R0) if E("SC_LVERT", 0) > 0 else np.asarray(R0, float)   # upright is out of the arm's reach here (IK 120-145)
    zr = float(ph[2]) + 0.2 - 0.096 + E("SC_ZGAP", 0.004)
    zin = float(ph[2]) + 0.2 + HEAD_R + E("SC_ZIN2", 0.01)
    Rf = _vertical(R0)
    Rl = np.asarray(R0, float) @ TS._exp(E("SC_LVK", 0.5) * TS._rotvec(np.asarray(R0, float).T @ Rf))   # part of the way to upright
    P = [(np.array([ph[0], ph[1], max(zin, min(float(p0[2]), zin + 0.03))]), Rv, False), (np.array([ph[0], ph[1], zr]), Rl, False)]
    print("LOW from", np.round(p0, 3).tolist(), "to", [np.round(k[0], 3).tolist() for k in P], flush=True)
    return P


def flat_open(ctx):
    """Fingers straight (the take's pre-shape is a hook: on the way out it kept the handle between thumb and index and
    lifted the brush 9-14 cm); the thumb stays at the pre-shape's open pose."""
    q = dict(BR.wrap(ctx, 60, -1).q(-1.0))
    if E("SC_RFLAT", 1) > 0:
        # the pre-shape's thumb and the relaxed thumb both stayed across the handle and pinched it against the
        # palm on the way out. Thumb laid in the palm plane, 62 mm radial (offline scan; mid-range).
        th = {"R_thumb_cmc_flex": math.radians(72), "R_thumb_cmc_abd": math.radians(-15), "R_thumb_cmc_opp": math.radians(20),
              "R_thumb_mcp_flex": 0.17, "R_thumb_ip_flex": 0.17}
        if E("SC_RTH", 1) > 0:                               # the in-plane thumb is blocked by the handle (41 N); open it AWAY from the palm
            th = {"R_thumb_cmc_flex": math.radians(40), "R_thumb_cmc_abd": math.radians(E("SC_RTHA", 50)), "R_thumb_cmc_opp": 0.0,
                  "R_thumb_mcp_flex": 0.0, "R_thumb_ip_flex": 0.0}
        for n in q:
            q[n] = th.get(n, q[n]) if "thumb" in n else 0.0
    return q


def back_knots(ctx):
    """Arm-only deltas from the measured wrist: back off along the fist's approach line (open hand), then up."""
    from hoigenbench.skills.reach import commanded
    w = BR.wrap(ctx, 60, -1)
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); Wm = k.wrist("R")
    pm, Rm = np.array(Wm.p), np.array(Wm.R)
    e0, _, q0 = BR.asolve(ctx, "R", Pose(pm, Rm), flat_open(ctx), trunk=False, grasp=())
    c0 = commanded(ctx, list(q0))
    K, q, out = [], q0, []
    fo = flat_open(ctx) if E("SC_RHOLD", 1) > 0 else {}      # the idle hand went back to its home curl during the retreat
    dirv = -(Rm @ w.along)
    if E("SC_RDORS", 2) > 0:                                 # away from the handle, through the open fingers (the planned
        import mujoco                                        # approach line kept the handle between thumb and index and lifted the brush)
        pb, Rb = PL.obj_frame(ctx, "brush")
        cm = 0.5 * (pm + np.array(k.d.xpos[mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, "RightHandMiddle1")]))
        z = np.asarray(Rb, float)[:, 2]
        dv = cm - (np.asarray(pb, float) + z * float((cm - pb) @ z))
        bid = lambda n_: np.array(k.d.xpos[mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, n_)])  # noqa: E731
        nrm = np.cross(bid("RightHandIndex1") - pm, bid("RightHandPinky1") - pm)
        nrm /= max(float(np.linalg.norm(nrm)), 1e-9)
        if E("SC_RDORS", 2) > 1:                             # the palm plane's normal, on the side away from the handle
            print("RET palm normal", np.round(nrm, 2).tolist(), "handle->palm", np.round(dv, 3).tolist(), flush=True)
            Fd = bid("RightHandMiddle1") - pm
            Fd /= max(float(np.linalg.norm(Fd)), 1e-9)
            dv = E("SC_RN", 1.0) * nrm * (1.0 if float(nrm @ dv) > 0 else -1.0) - E("SC_RR", 1.0) * np.cross(nrm, Fd)   # (0, -n, -r) is free with the thumb abducted
            dv /= max(float(np.linalg.norm(dv)), 1e-9)
        else:
            dv[2] = 0.0
        print("RET back dir", np.round(dv, 3).tolist(), "old", np.round(dirv, 2).tolist(), flush=True)
        dirv = dv / max(float(np.linalg.norm(dv)), 1e-6)
    disp = [back * dirv + np.array([0.0, 0.0, dz]) for back, dz in ((0.03, 0.0), (E("SC_RB", 0.10), 0.0), (E("SC_RB", 0.10), E("SC_RUP", 0.0)))]
    rk = os.environ.get("SC_RK", "0,0.04;0,0.075;0.04,0.085;0.06,0.10,0.08;0.06,0.13,0.20")
    if rk and E("SC_RDORS", 2) > 1:
        # (nearest-link log): the handle lies under the abducted thumb, so a dorsal retreat slides it along the
        # thumb to the tip (0.1-0.4 N, never free) and a radial one alone ends with the palm's heel 0.2 mm from it. Radial
        # first (the thumb leaves the handle sideways), then dorsal. Knots "dorsal,radial" in m.
        nn = nrm * (1.0 if float(nrm @ (cm - (np.asarray(pb, float) + z * float((cm - pb) @ z)))) > 0 else -1.0)
        rr = -np.cross(nrm, Fd)
        disp = [float(v[0]) * nn + float(v[1]) * rr + np.array([0.0, 0.0, float(v[2]) if len(v) > 2 else 0.0])
                for v in (kk.split(",") for kk in rk.split(";"))]   # third value: up (world z), only once the hand is clear
    for dp in disp:
        e, pen, q = BR.asolve(ctx, "R", Pose(pm + dp, Rm), flat_open(ctx), seed=q, trunk=False, grasp=())
        K.append(dict({n: c0[n] + q[n] - q0[n] for n in q0}, **fo)); out.append(round(e, 1))   # the hand stays claimed + open
    print("RET back ik", out, "ik0", round(e0, 1), flush=True)
    return K


def ret_dbg(ctx):
    p, R = PL.obj_frame(ctx, "brush"); ph, _ = PL.obj_frame(ctx, "brush_holder")
    print("RET at", round(ctx.t, 2), "head", np.round(p, 3).tolist(), "off holder axis mm", round(1e3 * float(np.hypot(*(p[:2] - ph[:2]))), 1),
          "tilt deg", round(math.degrees(math.acos(min(1.0, abs(float(R[2, 2]))))), 1), "grip", BR_grip(ctx), flush=True)


def near_log(ctx):
    """Dev: the three hand links nearest to the brush (mm, exact geom distance) and the finger joints (deg)."""
    import mujoco
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k._fk(); m, d = k.m, k.d
    if "nl" not in _S:
        nb = lambda g: m.body(int(m.geom_bodyid[g])).name    # noqa: E731
        _S["nl"] = ([g for g in range(m.ngeom) if "RightHand" in nb(g)],
                    [g for g in range(m.ngeom) if nb(g).startswith("brush") and "holder" not in nb(g)], nb)
    hg, bg, nb = _S["nl"]
    best = {}
    for a in hg:
        x = min(mujoco.mj_geomDistance(m, d, a, b, 0.15, None) for b in bg)
        best[nb(a)] = min(best.get(nb(a), 9.0), x)
    q = ctx.obs["mj_qpos"]
    jd = lambda n: round(math.degrees(float(q[m.jnt_qposadr[m.joint(n).id]])))    # noqa: E731
    print("   NEAR", [(n.replace("RightHand", ""), round(1e3 * v, 1)) for n, v in sorted(best.items(), key=lambda kv: kv[1])[:4]],
          "idx", [jd(f"R_index_{j}_flex") for j in ("mcp", "pip", "dip")], "lit", [jd(f"R_little_{j}_flex") for j in ("mcp", "pip", "dip")],
          "th", [jd(f"R_thumb_{j}") for j in ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")], flush=True)


class RetLog(Skill):
    def __init__(self, every=0.2, name="ret_log"):
        self.every, self.name, self.claims = every, name, ()

    def start(self, ctx):
        self.tn = float(ctx.t); self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if ctx.t >= self.tn - 1e-9:
            self.tn += self.every
            ret_dbg(ctx)
            print("   F", {k_: round(v, 1) for k_, v in CW.grip_forces(ctx, "R", "brush").items()}, "brush c",
                  {f'{c["a"]}>{c["b"]}': round(float(c["force"]), 1) for c in ctx.obs["contacts"] if "brush" in c["a"] + c["b"] and "Hand" not in c["a"] + c["b"]}, flush=True)
            near_log(ctx)
        return Status.RUNNING


def BR_grip(ctx):
    try:
        from _lib import finehand as FH
        return round(float(FH.link_force(ctx, "R", "brush")), 1)
    except Exception as ex:                                  # dev print only
        return str(ex)[:40]


def return_steps(Call):
    from _lib import finehand as FH
    S = []
    if E("SC_RLOG", 0) > 0:
        S.append(("ret_log", RetLog(E("SC_RLOG", 0.2)), "retlog"))
    sg = ["toilet_seat_front", "toilet_seat_r", "brush_holder_base"]
    hr = HeldReach("R", ret_knots, T_app=E("SC_TRET", 6.5), scene_geoms=sg, log=True, com_bias=0.0, stiff={"R_arm": 1.0},
                   corr_iters=int(E("SC_RCI", 3)), name="ret")
    hr.s0 = E("SC_RS0", 0.08)
    if E("SC_RPROF", 1) > 0:
        # as the carry: the return's hip flexion is PRESCRIBED along the head path. Free, the chain went from
        # the scrub's 58-65 deg to 6 deg over the traverse and back to 62 at the hover (hips 65 deg/s, 3.3 s above 40).
        # Measured hip at the start -> SC_RHM at the end of the traverse -> SC_RHT at the hover over the holder.
        HM, HT = E("SC_RHM", 45.0), E("SC_RHT", 64.0)

        def rprof(p):
            if "k" not in rprof.__dict__:
                c_ = hr._ctx
                p0, _ = PL.obj_frame(c_, "brush"); ph, _ = PL.obj_frame(c_, "brush_holder")
                q = c_.obs["mj_qpos"]; m_ = c_.kin.m
                h0 = math.degrees(float(q[m_.jnt_qposadr[m_.joint("R_hip_flex").id]]))
                rprof.k = (np.array(p0, float), np.array(ph, float), E("SC_ZC", 0.55), float(ph[2]) + 0.2 + HEAD_R + E("SC_ZHOV", 0.04), h0)
                print("RET hip profile", round(h0, 1), HM, HT, flush=True)
            p0, ph, zc, zh, h0 = rprof.k
            sxy = float(np.clip(np.linalg.norm(p[:2] - p0[:2]) / max(np.linalg.norm(ph[:2] - p0[:2]), 1e-6), 0.0, 1.0))
            dsc = float(np.clip((zc - p[2]) / max(zc - zh, 1e-6), 0.0, 1.0)) * float(np.clip((sxy - 0.8) / 0.15, 0.0, 1.0))
            rprof.w = (sxy, dsc)
            return h0 + (HM - h0) * sxy + (HT - HM) * dsc    # continuous in xy: the end correction's shifted target (30 mm off
        hr.hip_prof = rprof                                  # the holder's axis) must stay on the hover's hip, not the traverse's
        if E("SC_RKPROF", 1) > 0:
            KM, KT = E("SC_RKM", 22.0), E("SC_RKT", 32.0)

            def rkprof(p):                                   # called after rprof(p) in _solve: same path weights
                if "k0" not in rkprof.__dict__:
                    q = hr._ctx.obs["mj_qpos"]; m_ = hr._ctx.kin.m
                    rkprof.k0 = math.degrees(float(q[m_.jnt_qposadr[m_.joint("R_knee_flex").id]]))
                    print("RET knee profile", round(rkprof.k0, 1), KM, KT, flush=True)
                sxy, dsc = rprof.w
                return rkprof.k0 + (KM - rkprof.k0) * sxy + (KT - KM) * dsc
            hr.knee_prof = rkprof
            hr.prof_w = math.radians(E("SC_RPW", 1.0))
        hr.sp_lo, hr.rot_lo = E("SC_RSPLO", 17.0), E("SC_RROTLO", 12.0)   # the chain let the spine go 20 -> 0 -> 20 deg (48 deg/s)
    if E("SC_RSKIP", 0) <= 0:                                # dev resume at the hover: SC_RSKIP=1
        S.append(("ret", hr, "M"))
    S.append(("ret_dbg0", Call(ret_dbg), "M"))
    if E("SC_RSKIP", 0) > 1:                                 # dev resume with the brush already lowered
        pass
    elif E("SC_RSV", 1) > 0:                                   # tip servo on the measured head, arm + trunk IK, no re-plan
        S.append(("ret_low", BowlServo("R", low_poses, 10.0, lambda c: PL.obj_frame(c, "brush"), low_solve, dt=E("SC_DT", 0.15), alpha=E("SC_AL", 0.3),
                                       floor=(0.0, 1e9, (), ()), stiff={"R_arm": 1.0}, name="ret_low", log=_log, claims=("R_arm", "trunk"),
                                       v=E("SC_VLOW", 0.06), ramp=E("SC_RLOW", 1.0), centre=lambda c: PL.obj_frame(c, "brush_holder")[0]), "M"))
    else:
        S.append(("ret_low_set", Call(lambda c: _S.__setitem__("ret_low", True)), "M"))
        h2 = HeldReach("R", ret_knots, T_app=E("SC_TRET2", 2.5), scene_geoms=sg, log=True, com_bias=0.0, stiff={"R_arm": 1.0},
                       corr_iters=int(E("SC_RCI2", 1)), name="ret_low")
        h2.s0 = 0.05
        S.append(("ret_low", h2, "M"))
    S.append(("ret_dbg", Call(ret_dbg), "M"))
    S.append(("ret_rel", Call(lambda c: c.blackboard.__setitem__("br_release", True)), "M"))
    ho = FH.HandTo("R", {}, T=E("SC_TOPEN", 0.8), name="ret_open")
    ho.q1 = flat_open
    S.append(("ret_open", ho, "M"))
    S.append(("ret_wait", FH.JointPath("R", lambda c: [flat_open(c)], E("SC_RWAIT", 0.8), name="ret_wait", claims=("R_hand",)), "M"))   # hands-off dwell (E6)
    S.append(("ret_back", FH.JointPath("R", back_knots, E("SC_TBACK", 3.5), name="ret_back", claims=(("R_arm", "R_hand") if E("SC_RHOLD", 1) > 0 else ("R_arm",)), stiff={"R_arm": 1.0}), "M"))
    S.append(("ret_dbg2", Call(ret_dbg), "M"))
    return S
