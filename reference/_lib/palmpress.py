"""palmpress: a force-controlled flat-palm press DOWN on a part (2026-11-21). Plan-local and
opt-in: a new module, nothing else changes; only plans that import it use it.

Why: some ADLs press a part down with the flat of the hand, the arm (and a leaned trunk) loading it: a stapler's top
(staple_papers: >= 33 N on the stack), a hole punch, a soap pump, a lid snapped shut. The kit's presses are
fingertip presses (skills/press.py, press_turn.JointPress: the index tip, F_set 9 N); a fingertip press reached ~20 N
on the stapler and a deep joint-path press with no force law gave nothing usable (the hand ran
onto the desk on the way). People press a stapler with the HEEL of the flat hand, the elbow nearly straight
over the part and the trunk leaned over it, and they push until they feel it give, then lift.

  * flat_q(side): a relaxed flat hand (fingers slightly curved, thumb alongside).
  * heel_local(ctx, side, hand_q): the palm heel (mid-point of the thenar / hypothenar pads), the palm's outward
    normal and the finger direction, all in the WRIST frame (private copy, hand at hand_q).
  * plan(ctx, side, point, ...): the wrist pose with the heel `gap` m above `point`, the palm facing down, tilted
    `tilt` deg (the fingers rise from the heel, so the heel lands first), the fingers along `heading` turned by each of
    `yaws` deg; IK with the trunk at its commanded targets plus `assume` (e.g. seatlean.lean_targets: a lean that will
    be held). Returns the best {q, P, hand_q, yaw, err} (first with err < tol, else the smallest error).
  * lean_for(ctx, side, point, degs, **plan_kw): seatlean.plan_lean wrapper: the smallest seated lean (deg) for which
    plan() solves within tol (use: SeatedLean(lambda c: lean_for(c, ...)[0], ...)).
  * reach_target(...): a target callable for jointpath.JointPathReach (collision-checked joint path to the plan).
  * PalmPress(side, point, parts, done, ...): press_turn.JointPress with the HEEL as the driven point: from the reach's
    end the commanded heel runs down along -normal (wrist orientation held, one damped Jacobian step per tick at the
    commanded posture, arm joints only by default); the depth grows at v_free until the hand touches `parts`, then at
    v_press while the hand's summed force on `parts` is under F_set, backs off above F_max; done(ctx) (e.g. the force
    reached F_done) -> hold hold_s -> retract on a minimum-jerk joint path to the start posture. FAILED if the depth
    passes seek_max without done. The force is what the hand feels (obs contacts of its own links); no object state.

  * fk="commanded" (opt-in; default "measured" = unchanged): the press's forward kinematics take EVERY
    joint from the command (clavicles, trunk, other arm) instead of syncing the joints it does not drive from obs. With
    the default, the measured clavicle (not driven: ARM[2:]) enters the commanded heel each tick, so the full-gain
    Jacobian step answers the clavicle's own sway with an arm move that sways it more: on sippy_cup (elbow ~18 deg,
    the heel ~0.5 m out) this grew into a 5-6 Hz, +-35 mm sideways swing within 0.5 s of the press start, BEFORE the
    touch (clavicle prot -8.6..-9.7 deg), and the swinging palm threw the 15 g lid off the cup. With
    "commanded" the drive is open loop on the command (only the slow, rate-limited axis term reads the measured heel).

  * hand_spheres(ctx, side, hand_q) / plan_contact(...) (opt-in; plan() is unchanged): a palm-COLLIDER-
    aware press pose. hand_spheres: the hand's collision geoms (pad spheres, palm / finger capsules sampled along their
    axis) as (centre, radius) in the WRIST frame at hand_q. plan_contact: like plan() (tilts x yaws x rolls) but the
    driven point is the hand's real first contact on a flat top: the support points of those spheres along the press
    direction, the ones within `band` of the lowest averaged into a contact-patch centre `heel` (the heel-pad midpoint
    of heel_local sat 6 mm above the thenar pad's surface and ~25 mm off it: on sippy_cup the thenar pad, not the heel
    midpoint, met the 75 mm lid at its edge). The patch centre is put `gap` above point (+ each of `offsets`);
    accept(ctx, P0, spheres_w) (optional) rejects a pose by geometry (e.g. clearance to a spout) at contact (P0, the
    pose with the patch ON point); IK only for accepted candidates. Pass the result's "heel" to PalmPress(heel=...).

Numbers are per plan (each plan documents its own); the defaults are starting points.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import press_turn as PT

UP = np.array([0.0, 0.0, 1.0])


def flat_q(side: str, mcp: float = 0.15, curl: float = 0.2) -> dict:
    q = {}
    for f in ("index", "middle", "ring", "little"):
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"], q[f"{side}_{f}_mcp_abd"] = mcp, curl, 0.0
    q.update({f"{side}_thumb_cmc_flex": 0.2, f"{side}_thumb_cmc_abd": 0.3, f"{side}_thumb_cmc_opp": 0.4,
              f"{side}_thumb_mcp_flex": 0.15, f"{side}_thumb_ip_flex": 0.15})
    return q


def heel_local(ctx, side: str, hand_q: dict):
    """(heel point, palm outward normal, finger direction) in the wrist frame, hand at hand_q (private copy)."""
    k, S = ctx.kin, FH.SIDE_NAME[side] + "Hand"
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k._fk()
    W = k.wrist(side)
    loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)   # noqa: E731
    heel = 0.5 * (loc(k.body_pose(S + "_pad_thenar").p) + loc(k.body_pose(S + "_pad_hypothenar").p))
    i2, p2 = loc(k.body_pose(S + "Index2").p), loc(k.body_pose(S + "Pinky2").p)
    f_loc = FH.unit(0.5 * (i2 + p2) - heel)                 # heel -> knuckles
    n_loc = FH.unit(np.cross(f_loc, i2 - p2))               # normal of the palm plane (heel, knuckles)
    if float(n_loc @ (heel - float(heel @ f_loc) * f_loc)) < 0.0:   # palmar side: where the heel pads sit
        n_loc = -n_loc
    k.sync(ctx.obs["mj_qpos"])
    return heel, n_loc, f_loc


def plan(ctx, side: str, point, *, hand_q=None, heading=(0.0, 1.0, 0.0), yaws=(-20.0, -10.0, 0.0, 10.0),
         tilt: float = 20.0, gap: float = 0.03, assume=None, ko=None, tol: float = 0.003, seed=None):
    hq = hand_q or flat_q(side)
    heel, n_loc, f_loc = heel_local(ctx, side, hq)
    ko = ko if ko is not None else FH.keep_outs(ctx, side, cross_body=False)
    hd = FH.unit(np.array([heading[0], heading[1], 0.0]))
    best = None
    for yaw in yaws:
        y, tl = np.radians(yaw), np.radians(tilt)
        h = FH.unit(np.array([hd[0] * np.cos(y) - hd[1] * np.sin(y), hd[0] * np.sin(y) + hd[1] * np.cos(y), 0.0]))
        R = FH.frame(f_loc, h * np.cos(tl) + UP * np.sin(tl), n_loc, h * np.sin(tl) - UP * np.cos(tl))  # fingers up
        P = Pose(np.asarray(point, float) + UP * gap - R @ heel, R)
        sd = dict(assume or {})
        if seed:
            sd.update(seed)
        s = FH.solve(ctx, side, P, hq, ko, seed=sd or None, trunk=False)
        e = float(s.pos_err_m)
        if best is None or e < best["err"]:
            q = {n: v for n, v in FH.arm_q(s, side, hq).items() if n.startswith(side + "_")}
            best = dict(q=q, P=P, hand_q=hq, yaw=yaw, err=e, heel=heel)
        if e < tol:
            break
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return best


def hand_spheres(ctx, side: str, hand_q: dict, step: float = 0.5) -> list:
    """[(centre, radius, geom name)] of the side's hand collision geoms in the WRIST frame at hand_q (private copy):
    spheres as they are, capsules as spheres along the axis every <= step x radius, other types as their bounding
    sphere (conservative)."""
    import mujoco as _mj
    k, S = ctx.kin, FH.SIDE_NAME[side] + "Hand"
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k._fk()
    W, m, d = k.wrist(side), k.m, k.d
    out = []
    for g in range(m.ngeom):
        if not m.body(m.geom_bodyid[g]).name.startswith(S) or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        c = W.R.T @ (np.asarray(d.geom_xpos[g], float) - W.p)
        ax = W.R.T @ np.asarray(d.geom_xmat[g], float).reshape(3, 3)[:, 2]
        t, sz, nm = int(m.geom_type[g]), m.geom_size[g], m.geom(g).name
        if t == _mj.mjtGeom.mjGEOM_SPHERE:
            out.append((c, float(sz[0]), nm))
        elif t == _mj.mjtGeom.mjGEOM_CAPSULE:
            r, h = float(sz[0]), float(sz[1])
            n = max(2, int(np.ceil(2.0 * h / (step * r))) + 1)
            out.extend((c + u * ax, r, nm) for u in np.linspace(-h, h, n))
        else:
            out.append((c, float(m.geom_rbound[g]), nm))
    k.sync(ctx.obs["mj_qpos"])
    return out


def _rot(v, a, ang):
    a = FH.unit(a)
    return v * np.cos(ang) + np.cross(a, v) * np.sin(ang) + a * float(a @ v) * (1.0 - np.cos(ang))


def plan_contact(ctx, side: str, point, *, hand_q=None, heading=(0.0, 1.0, 0.0), yaws=(0.0, -10.0, 10.0),
                 tilts=(20.0,), rolls=(0.0,), gap: float = 0.03, offsets=((0.0, 0.0, 0.0),), band: float = 0.003,
                 press=(0.0, 0.0, -1.0), accept=None, assume=None, ko=None, tol: float = 0.003, seed=None,
                 max_ik: int = 12):
    """Palm-collider-aware plan() (module docstring). Returns the first IK-solved accepted candidate (else the
    smallest-error one; None when nothing is accepted) as plan()'s dict plus tilt, roll, off, n_low (spheres in the
    contact patch) and "heel" = the patch centre in the wrist frame."""
    hq = hand_q or flat_q(side)
    heel0, n_loc, f_loc = heel_local(ctx, side, hq)
    sph = hand_spheres(ctx, side, hq)
    C = np.array([c for c, _, _ in sph])
    r = np.array([rr for _, rr, _ in sph])
    ko = ko if ko is not None else FH.keep_outs(ctx, side, cross_body=False)
    hd = FH.unit(np.array([heading[0], heading[1], 0.0]))
    pd = FH.unit(np.asarray(press, float))
    best, n_ik = None, 0
    for tilt in tilts:
        for yaw in yaws:
            for roll in rolls:
                y, tl = np.radians(yaw), np.radians(tilt)
                h = FH.unit(np.array([hd[0] * np.cos(y) - hd[1] * np.sin(y), hd[0] * np.sin(y) + hd[1] * np.cos(y), 0.0]))
                fw = h * np.cos(tl) + UP * np.sin(tl)
                nw = _rot(h * np.sin(tl) - UP * np.cos(tl), fw, np.radians(roll))
                R = FH.frame(f_loc, fw, n_loc, nw)
                dl = R.T @ pd                                    # press direction in the wrist frame
                hgt = C @ dl + r
                low = hgt >= hgt.max() - band
                cp = (C[low] + r[low, None] * dl).mean(axis=0)   # contact-patch centre (wrist frame)
                for off in offsets:
                    p0 = np.asarray(point, float) + np.asarray(off, float)
                    P0 = Pose(p0 - R @ cp, R)
                    if accept is not None and not accept(ctx, P0, [(P0.p + R @ c, rr) for c, rr in zip(C, r)]):
                        continue
                    if n_ik >= max_ik:
                        break
                    P = Pose(P0.p - pd * gap, R)
                    sd = dict(assume or {})
                    if seed:
                        sd.update(seed)
                    s = FH.solve(ctx, side, P, hq, ko, seed=sd or None, trunk=False)
                    n_ik += 1
                    e = float(s.pos_err_m)
                    if best is None or e < best["err"]:
                        q = {n: v for n, v in FH.arm_q(s, side, hq).items() if n.startswith(side + "_")}
                        best = dict(q=q, P=P, hand_q=hq, yaw=yaw, tilt=tilt, roll=roll, off=tuple(off), err=e, heel=cp,
                                    n_low=int(low.sum()))
                    if e < tol:
                        ctx.kin.sync(ctx.obs["mj_qpos"])
                        return best
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return best


def lean_for(ctx, side, point, degs=(0, 6, 10, 14, 18, 22), tol=0.003, reserve=0.04, elbow_min=0.0, **plan_kw):
    """(deg, plan) of the smallest seated lean in degs for which plan() solves within tol both at `point` and `reserve`
    m under it, with the elbow flexed >= elbow_min deg at `point` (press travel: a pose reached only with the elbow
    nearly straight cannot push down; in dev runs the press straightened the elbow 24 -> 2.5 deg and stalled)."""
    from . import seatlean as SL

    def ok(c, targets):
        b = plan(c, side, point, assume=targets, tol=tol, **plan_kw)
        if b["err"] >= tol or np.degrees(b["q"].get(f"{side}_elbow_flex", 9.0)) < elbow_min:
            return None
        if reserve > 0.0:
            kw = {k_: v for k_, v in plan_kw.items() if k_ != "yaws"}
            bd = plan(c, side, np.asarray(point, float) - UP * reserve, assume=targets, tol=tol, yaws=(b["yaw"],),
                      seed=b["q"], **kw)
            if bd["err"] >= tol:
                return None
        return b
    d, res = SL.plan_lean(ctx, ok, degs)
    if res is None:
        res = plan(ctx, side, point, assume=SL.lean_targets(ctx, d), tol=tol, **plan_kw)
    ctx.mark(skill="palm_press", event="lean_plan", deg=d, err_mm=round(res["err"] * 1e3, 1), yaw=res["yaw"])
    return d, res


def reach_target(plan_fn):
    """jointpath.JointPathReach target from plan_fn(ctx) -> plan() dict."""
    def fn(ctx):
        b = plan_fn(ctx)
        return b["q"], b["P"], b["hand_q"]
    return fn


class PalmPress(PT.JointPress):
    """press_turn.JointPress with the palm HEEL as the driven point (module docstring). heel: the heel in the wrist
    frame (default from heel_local at hand_q)."""
    name = "palm_press"

    def __init__(self, side, point, parts, done, *, hand_q=None, normal=(0.0, 0.0, 1.0), heel=None, F_touch=1.0,
                 F_set=45.0, F_max=70.0, v_free=0.03, v_press=0.03, seek_max=0.09, stiff_press=1.5, hold_s=0.15,
                 retract=0.03, retract_T=0.6, timeout_s=8.0, fk="measured", **kw):
        super().__init__(side, point, normal, parts, done, hand_q=hand_q or flat_q(side), F_touch=F_touch,
                         F_set=F_set, F_max=F_max, v_free=v_free, v_press=v_press, seek_max=seek_max,
                         stiff_press=stiff_press, hold_s=hold_s, retract=retract, retract_T=retract_T,
                         timeout_s=timeout_s, **kw)
        self.heel = None if heel is None else np.asarray(heel, float)
        self.fk = fk                       # "measured" (default) | "commanded" | "clav" | "lowpass" (PT.fk_sync)

    def start(self, ctx):
        if self.heel is None:
            self.heel = heel_local(ctx, self.side, self.hand_q)[0]
        super().start(ctx)

    def _fk_cmd(self, ctx):
        k = ctx.kin
        PT.fk_sync(ctx, self.side, self.fk, self._fk_state, self.fk_tau)   # shared helper (PT.fk_sync)
        k.set_commanded({**self.qc, **self.hand_q})
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return np.asarray(W.p, float) + np.asarray(W.R, float) @ self.heel, np.asarray(W.R, float).copy()

    def _tip_meas(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(self.side)
        return np.asarray(W.p, float) + np.asarray(W.R, float) @ self.heel
