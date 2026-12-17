"""Fixed-button press with a fingertip (promoted from the plan-local skills of reference/reset_gfci/plan.py).

`press.py` presses a button on a HELD object with the thumb and claims the hand only. This module presses a button that
is fixed in the scene (a wall outlet's Reset, a light switch, a doorbell, an appliance key) with the index finger:

    point_q(side)                          the pointing hand: index straight, other fingers curled, thumb tucked
    PointShape(q, approach_dir_local)      a minimal hand shape for Reach / JointReach (the same posture at every aperture)
    finger_frame(ctx, side, q=None)        index tip offset, finger and palm directions in the wrist frame (private model)
    press_poses(ctx, side, point, normal)  wrist poses with the index tip `gap` in front of the button, pointing into it
    part_force(ctx, side, parts)           summed contact force of the side's hand links on the named parts (obs contacts)
    JointReach(side, goals, hand_q=...)    one plan-time IK solve (restarts, range centring, keep-outs, optional
                                           self-collision check) of the first goal that solves cleanly, then a
                                           minimum-jerk joint path
    ButtonPress(side, point, normal, parts, done)
                                           a closed loop on the measured fingertip (aligned `align_gap` in front of the
                                           button), then a force-limited seek along -normal until done(ctx); hold; back
                                           off. FAILED when the seek travels `seek_max` without done(ctx)

Everything reads info / obs and the policy's private kinematic model only (no simulator state). All numbers are that plan's
(chosen on reset_gfci's official start; held-out 5/5 there) unless a comment says otherwise. Tested with the right hand
only; the left hand's palm normal and roll are mirrored (untested).
"""
from __future__ import annotations

import math

import numpy as np

from .context import SIDE_LINK, Skill, SkillContext, Status
from .kin import Pose

# pointing hand: index straight, middle / ring / little curled into the palm, thumb tucked against the middle
_POINT = {"index_mcp_flex": 0.05, "index_curl": 0.10, "index_mcp_abd": 0.0, "middle_mcp_flex": 1.3, "middle_curl": 1.9,
          "ring_mcp_flex": 1.3, "ring_curl": 1.9, "little_mcp_flex": 1.3, "little_curl": 1.9, "thumb_cmc_flex": 0.5,
          "thumb_cmc_abd": 0.2, "thumb_cmc_opp": 0.5, "thumb_mcp_flex": 0.5, "thumb_ip_flex": 0.4}
# (finger yaw from the wall normal, tilt (+ up), roll of the palm about the finger from palm-down), tried in order
# (arm-only poses with the finger nearly perpendicular to the plate load it along its length)
YAW_TILT_ROLL = ((0.0, -30.0, 270.0), (0.0, -10.0, 270.0))


def point_q(side: str) -> dict:
    return {f"{side}_{k}": v for k, v in _POINT.items()}


def _arm_prefixes(side: str) -> tuple:
    """Link-name prefixes of one side's arm (shoulder, upper arm, forearm, hand and digits)."""
    S = SIDE_LINK[side]
    return (f"{S}Shoulder", f"{S}Arm", f"{S}ForeArm", f"{S}Hand")


class PointShape:
    """A minimal hand shape for Reach / JointReach: one posture at every aperture; the final approach along the finger."""

    def __init__(self, q: dict, approach_dir_local):
        self.q = dict(q)
        self.approach_dir_local = np.asarray(approach_dir_local, float)

    def at(self, a: float) -> dict:
        return dict(self.q)


def tip_site(side: str) -> str:
    return f"{SIDE_LINK[side]}HandIndexEnd"


def finger_frame(ctx: SkillContext, side: str, q: dict | None = None):
    """(index tip offset, finger direction, palmar normal) in the wrist frame for the posture q (default point_q)."""
    S = SIDE_LINK[side]
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q or point_q(side))
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    tip = k.site(tip_site(side))
    kn = k.body_pose(f"{S}HandIndex2").p
    pk = k.body_pose(f"{S}HandPinky2").p
    f = (tip - kn) / np.linalg.norm(tip - kn)
    across = (pk - kn) / np.linalg.norm(pk - kn)
    n = np.cross(f, across) * (1.0 if side == "R" else -1.0)
    n /= np.linalg.norm(n)
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (tip - W.p), W.R.T @ f, W.R.T @ n


def _rot_about(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def press_poses(ctx: SkillContext, side: str, point, normal, *, up=(0.0, 0.0, 1.0), gap: float = 0.030,
                yaw_tilt_roll=YAW_TILT_ROLL, q: dict | None = None, frame=None) -> list:
    """Wrist poses with the index tip `gap` m in front of `point` (world) along `normal` (out of the surface), the
    finger pointing into the surface, one per (yaw, tilt, roll) in degrees. frame = finger_frame(...) if precomputed."""
    tip_loc, f_loc, n_loc = frame if frame is not None else finger_frame(ctx, side, q)
    nrm = np.asarray(normal, float) / np.linalg.norm(normal)
    up = np.asarray(up, float)
    side_ax = np.cross(up, nrm)
    btn = np.asarray(point, float)
    A = np.stack([f_loc, n_loc, np.cross(f_loc, n_loc)], 1)
    sg = 1.0 if side == "R" else -1.0
    out = []
    for yaw, tilt, roll in yaw_tilt_roll:
        a, tl = math.radians(sg * yaw), math.radians(tilt)
        fw = math.cos(tl) * (math.cos(a) * (-nrm) + math.sin(a) * side_ax) + math.sin(tl) * up
        n0 = -up - fw * float(-up @ fw)
        n0 /= np.linalg.norm(n0)
        nw = _rot_about(fw, math.radians(sg * roll)) @ n0
        B = np.stack([fw, nw, np.cross(fw, nw)], 1)
        U, _, Vt = np.linalg.svd(B @ A.T)
        R = U @ Vt
        out.append(Pose(btn + gap * nrm - R @ tip_loc, R))
    return out


def part_force(ctx: SkillContext, side: str, parts) -> float:
    """Summed contact force (N) of the side's hand links on any of `parts` (entity / body names) this tick."""
    pre = f"{SIDE_LINK[side]}Hand"
    parts = (parts,) if isinstance(parts, str) else tuple(parts)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b in parts:
                tot += float(c["force"])
    return tot


def self_penetration(kin, side: str, margin: float = 0.0, links=("Arm", "ForeArm", "Hand"), baseline=None):
    """Deepest penetration (m, >= 0) of the side's arm links into the rest of the body (trunk, head, legs, other arm) in
    the private model's current posture (mj_collision on its own MjData; geom margins raised to `margin` for the call
    only), and the worst geom pair. Pairs listed in `baseline` (a set of (geom, geom) ids in contact at the start) are
    ignored."""
    m, d, mj = kin.m, kin.d, kin.mj
    pre = SIDE_LINK[side]
    key = (side, tuple(links))
    cache = kin.__dict__.setdefault("_selfpen_cache", {})
    if key not in cache:
        arm_b = {b for b in range(m.nbody) if m.body(b).name.startswith(tuple(pre + x for x in links))}
        hips = m.body("Hips").id if "Hips" in [m.body(b).name for b in range(m.nbody)] else 1
        root = int(m.body_rootid[hips])
        cache[key] = (np.array([int(m.geom_bodyid[g]) in arm_b for g in range(m.ngeom)]),
                      np.array([int(m.body_rootid[m.geom_bodyid[g]]) == root for g in range(m.ngeom)]))
    arm_g, body_g = cache[key]
    save = m.geom_margin.copy()
    if margin > 0:
        m.geom_margin[:] = np.maximum(save, 0.5 * margin)
    try:
        mj.mj_collision(m, d)
    finally:
        m.geom_margin[:] = save
    worst, pair = 0.0, None
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if arm_g[g1] == arm_g[g2] or not (body_g[g1] and body_g[g2]):
            continue
        if baseline and ((g1, g2) in baseline or (g2, g1) in baseline):
            continue
        pen = margin - float(c.dist)
        if pen > worst:
            worst, pair = pen, (m.geom(g1).name, m.geom(g2).name)
    return worst, pair


class JointReach(Skill):
    """Reach in joint space: one plan-time IK solve (restarts, range centring, keep-outs, the hand in hand_q) of the
    first goal pose that solves cleanly, then a minimum-jerk joint interpolation of the arm (and the hand into hand_q).
    goals(ctx) -> [Pose] (or one Pose). T None = motion.reach_duration(wrist distance), at least min_T.
    Keep-outs: kin.default_keep_outs with `grasp` excluded, mounted objects as their own geoms (mounted="geom") and the
    upper arm vs the trunk (cross_body). selfcol (opt-in, m): solutions whose arm comes within selfcol of the body
    (self_penetration, pairs in contact at the start ignored) rank after clean ones and are marked.

    Opt-ins (a standing reach to a via the arm cannot reach was accepted at plan time,
    18-44 mm, and the arm then sagged by up to 19 mm more; all off by default = the old path):
    - max_err (m): plan-time gate. When the best goal's IK residual is above it, the reach FAILS at its first tick
      (event 'infeasible') instead of moving to a pose it cannot reach; with trunk_fallback=True (claims the trunk)
      the goals are first re-solved with the trunk and that solution is used if it passes ('trunk_fallback').
      Order `goals` from preferred to fallback (e.g. a via 12, 8, 4 cm above the target): the first that solves
      cleanly is taken, as before.
    - servo=True: closed loop on the measured wrist over the path's last part (u >= servo_from) and a short hold after
      it (<= servo_s): the planned wrist of this tick (FK of the path's joints on the posture at plan time) minus the
      measured wrist is integrated (gain servo_k 1/s, at most servo_v m/s, total servo_max m) through one damped
      Jacobian step of the arm per tick (kin.jacobian_step at the measured posture). It removes arm sag and body sway,
      not an infeasible goal. Gated off while the side's hand touches anything (> servo_touch_N); DONE once the
      error is within servo_tol or the hold is over. Event 'servo_end' (error, correction).

    Opt-in (20-127 N arm-fixture contacts in standing reaches near a door ended the episodes; a
    timed path keeps driving into what it meets): guard=True or a dict. The path's progress advances by
    hinge.GuardedProgress at the scale of a contact-and-margin guard (hinge.ContactGuard's rule: the force term is 1 up
    to f_cap, 0 (hold) up to f_hard, negative (back along the path) above; the margin term 1 above margin_soft, 0 at
    margin_hard, negative below). Keys: parts (default every scene object; the contact force of `links` on them),
    links "hand" | "arm" (default "arm": shoulder, upper arm, forearm and hand), f_cap / f_hard (N, default
    hinge.F_CAP_N / F_HARD_N), margin_soft / margin_hard (m, hinge defaults), back_T (s, default T / 2), approach
    (default False: also hinge.approach_scale on the parts, slowing the last d_slow m), block_s (default 1.5: a hold or
    retreat that lasts this long ends the reach) and on_block "fail" (default; event 'guard_blocked') | "done".
    Event 'guard_end' (holds, retreats, peak force, smallest margin). Off (None) = the timed path, unchanged."""
    name = "joint_reach"

    def __init__(self, side: str, goals, hand_q: dict | None = None, *, T: float | None = None, min_T: float = 1.0,
                 trunk: bool = False, grasp=None, mounted: str = "geom", cross_body: bool = True, iters: int = 200,
                 w_center: float = 3e-3, selfcol: float | None = None, timeout_s: float = 6.0, stiff: float = 1.0,
                 max_err: float | None = None, trunk_fallback: bool = False, servo: bool = False,
                 servo_from: float = 0.6, servo_s: float = 0.5, servo_k: float = 5.0, servo_v: float = 0.12,
                 servo_max: float = 0.08, servo_tol: float = 0.005, servo_touch_N: float = 2.0, guard=None):
        self.side, self.goals, self.hand_q = side, goals, dict(hand_q or {})
        self.max_err, self.trunk_fallback = (None if max_err is None else float(max_err)), bool(trunk_fallback)
        self.servo, self.servo_from, self.servo_s, self.servo_k = bool(servo), float(servo_from), float(servo_s), float(servo_k)
        self.servo_v, self.servo_max, self.servo_tol, self.servo_touch_N = (float(servo_v), float(servo_max),
                                                                             float(servo_tol), float(servo_touch_N))
        self.T, self.min_T, self.trunk, self.grasp = T, float(min_T), bool(trunk), grasp
        self.mounted, self.cross_body, self.iters, self.w_center = mounted, cross_body, int(iters), float(w_center)
        self.selfcol, self.stiff = selfcol, float(stiff)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk or self.trunk_fallback else ())
        self.timeout_s = timeout_s
        self.t_expected_end = None
        if guard is True:
            guard = {}
        if guard is not None and not isinstance(guard, dict):
            raise TypeError("JointReach guard: None, True or a dict")
        if guard:
            bad = set(guard) - {"parts", "links", "f_cap", "f_hard", "margin_soft", "margin_hard", "back_T", "approach",
                                "block_s", "on_block"}
            if bad:
                raise ValueError(f"JointReach guard: unknown keys {sorted(bad)}")
        self.guard = guard

    def _pick(self, ctx, G, ko, base, trunk):
        kin, s = ctx.kin, self.side
        best = None
        for i, P in enumerate(G):
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            sol = kin.solve(s, P, trunk=trunk, keep_out=ko, hand_q=self.hand_q or None, iters=self.iters,
                            restarts=True, w_center=self.w_center)
            pen, pair = (0.0, None)
            if self.selfcol is not None:
                pen, pair = self_penetration(kin, s, float(self.selfcol), baseline=base)
            key = (not sol.ok, pen > 0.0, round(sol.pos_err_m, 3), pen)
            if best is None or key < best[0]:
                best = (key, i, sol, pen, pair)
            if sol.ok and pen <= 0.0:
                break
        return best

    def start(self, ctx: SkillContext) -> None:
        from . import motion as M
        from .reach import commanded
        kin, s = ctx.kin, self.side
        ko = kin.default_keep_outs(ctx.scene, s, grasp=self.grasp, cross_body=self.cross_body, mounted=self.mounted)
        G = self.goals(ctx) if callable(self.goals) else self.goals
        G = [G] if hasattr(G, "p") else list(G)
        base = None
        if self.selfcol is not None:
            kin.sync(ctx.obs["mj_qpos"])
            kin.mj.mj_kinematics(kin.m, kin.d)
            kin.mj.mj_collision(kin.m, kin.d)
            base = {(int(kin.d.contact[i].geom1), int(kin.d.contact[i].geom2)) for i in range(kin.d.ncon)}
        best = self._pick(ctx, G, ko, base, self.trunk)
        _, i, sol, pen, pair = best
        self.failed, fb = None, None
        if self.max_err is not None and sol.pos_err_m > self.max_err:
            if self.trunk_fallback and not self.trunk:
                b2 = self._pick(ctx, G, ko, base, True)
                fb = {"arm_only_mm": round(sol.pos_err_m * 1e3, 1), "trunk_mm": round(b2[2].pos_err_m * 1e3, 1)}
                if b2[2].pos_err_m < sol.pos_err_m:
                    best = b2
                    _, i, sol, pen, pair = best
                ctx.mark(skill=self.name, side=s, event="trunk_fallback", used=bool(best is b2), **fb)
            if sol.pos_err_m > self.max_err:
                self.failed = round(sol.pos_err_m * 1e3, 1)
                ctx.mark(skill=self.name, side=s, event="infeasible", pose=i, err_mm=self.failed,
                         max_err_mm=round(self.max_err * 1e3, 1), note=sol.note,
                         penetration_mm=round(sol.penetration_m * 1e3, 1))
        other = "L_" if s == "R" else "R_"
        self.q1 = {k: v for k, v in sol.targets.items() if not k.startswith(other) and k not in self.hand_q}
        self.q1.update(self.hand_q)
        self.q0 = commanded(ctx, list(self.q1))
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        p0 = np.asarray(kin.wrist(s).p, float)
        dist = float(np.linalg.norm(np.asarray(G[i].p, float) - p0))
        self.T_run = float(self.T) if self.T else max(M.reach_duration(dist), self.min_T)
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T_run
        self.g = None
        if self.guard is not None:
            from .hinge import F_CAP_N, F_HARD_N, MARGIN_HARD_M, MARGIN_SOFT_M, ContactGuard, GuardedProgress
            g = self.guard
            parts = g.get("parts")
            parts = tuple(ctx.info.get("object_names") or ()) if parts is None else (
                (parts,) if isinstance(parts, str) else tuple(parts))
            self.g = ContactGuard(s, parts, f_cap=float(g.get("f_cap", F_CAP_N)), f_hard=float(g.get("f_hard", F_HARD_N)),
                                  margin_soft=float(g.get("margin_soft", MARGIN_SOFT_M)),
                                  margin_hard=float(g.get("margin_hard", MARGIN_HARD_M)))
            links = str(g.get("links", "arm"))
            if links not in ("hand", "arm"):
                raise ValueError(f"JointReach guard links: {links!r} (hand | arm)")
            self.g_pre = _arm_prefixes(s) if links == "arm" else (f"{SIDE_LINK[s]}Hand",)
            self.g_prog = GuardedProgress(self.T_run, g.get("back_T"))
            self.g_parts, self.g_blocked_since, self.g_peak, self.g_back = parts, None, 0.0, 0
            self.timeout_s = float(self.timeout_s) + 2.0 * float(g.get("block_s", 1.5))
        ev = dict(skill=self.name, side=s, event="plan", pose=i, T=round(self.T_run, 2), **sol.summary())
        if self.selfcol is not None:
            ev.update(selfpen_mm=round(pen * 1e3, 1), selfpen_pair=pair)
        ctx.mark(**ev)
        if self.servo:
            # the posture at plan time (root, legs, everything not on the path): the reference for the planned wrist
            self.q_plan0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
            self.cmd_plan0 = np.asarray(ctx.cmd.targets, float).copy()
            self.qcorr, self.pcorr, self.err = {}, np.zeros(3), None
            self.links = set(ctx.info.get("link_names") or ())

    def _servo(self, ctx: SkillContext, q: dict, uraw: float) -> dict:
        """One tick of the measured-wrist correction (opt-in servo): returns q with the integrated correction added."""
        kin, s, dt = ctx.kin, self.side, ctx.dt
        if uraw >= self.servo_from:
            kin.sync(self.q_plan0)
            kin.set_commanded(self.cmd_plan0)
            kin.set_commanded(q)
            p_ref = np.asarray(kin.wrist(s).p, float).copy()
            kin.sync(ctx.obs["mj_qpos"])
            err = p_ref - np.asarray(kin.wrist(s).p, float)
            self.err = err
            pre = f"{SIDE_LINK[s]}Hand"
            touch = 0.0
            for c in ctx.obs["contacts"]:
                for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                    if a.startswith(pre) and b not in self.links:
                        touch += float(c["force"])
            if touch <= self.servo_touch_N:
                d = self.servo_k * dt * err
                n = float(np.linalg.norm(d))
                if n > self.servo_v * dt:
                    d *= self.servo_v * dt / n
                room = self.servo_max - float(np.linalg.norm(self.pcorr + d))
                if room >= 0.0:
                    for k, v in kin.jacobian_step(s, d).items():
                        self.qcorr[k] = self.qcorr.get(k, 0.0) + v
                    self.pcorr = self.pcorr + d
        if self.qcorr:
            q = dict(q)
            for k, v in self.qcorr.items():
                if k in q:
                    q[k] = q[k] + v
        return q

    def _guard_force(self, ctx: SkillContext) -> float:
        tot = 0.0
        for c in ctx.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if str(a).startswith(self.g_pre) and b in self.g_parts:
                    tot += float(c["force"])
        return tot

    def _guard_tick(self, ctx: SkillContext):
        """Guard: advance the guarded progress one tick; a Status when the reach ends here, else None."""
        g = self.g
        if not hasattr(self, "g_done_t"):
            self.g_done_t = None
        g.update(ctx)                                   # margin term (and the hand-only force, replaced below)
        F = self._guard_force(ctx)
        g.F, g.peak = F, max(g.peak, F)
        sf = 1.0 if F <= g.f_cap else 0.0 if F <= g.f_hard else -min(1.0, (F - g.f_hard) / max(g.f_hard, 1e-6))
        m = g.margin
        sm = 1.0 if (m is None or m >= g.m_soft) else ((m - g.m_hard) / max(g.m_soft - g.m_hard, 1e-6) if m >= g.m_hard
                                                       else -min(1.0, (g.m_hard - m) / max(g.m_hard, 1e-6)))
        sc = min(sf, sm)
        g.scale = sc
        if sc > 0.0 and self.guard.get("approach"):
            from .hinge import approach_scale
            sc = min(sc, approach_scale(ctx, self.side, self.g_parts))
        self.g_peak = max(self.g_peak, F)
        self.g_back += int(sc < 0.0)
        self.g_prog.step(float(ctx.dt), sc)
        if sc <= 0.0 and self.g_prog.u < 1.0:
            self.g_blocked_since = ctx.t if self.g_blocked_since is None else self.g_blocked_since
            if ctx.t - self.g_blocked_since >= float(self.guard.get("block_s", 1.5)):
                self._guard_mark(ctx, "guard_blocked")
                return Status.DONE if self.guard.get("on_block", "fail") == "done" else Status.FAILED
        else:
            self.g_blocked_since = None
        self.t_expected_end = ctx.t + (1.0 - self.g_prog.u) * self.T_run
        return None

    def _guard_mark(self, ctx: SkillContext, event: str) -> None:
        g = self.g
        ctx.mark(skill=self.name, side=self.side, event=event, u=round(self.g_prog.u, 3), holds=self.g_prog.n_hold,
                 retreats=self.g_back, peak_N=round(self.g_peak, 1),
                 min_margin_mm=(None if g.min_margin is None else round(g.min_margin * 1e3, 1)))

    def step(self, ctx: SkillContext) -> Status:
        st = self._step(ctx)
        if st == Status.DONE:
            # the arm now stands where this joint path put it; the side's ArmDriver forgets its
            # last wrist goal (an earlier Reach's via or press pose), so the next to_wrist starts from the commanded
            # posture instead of jumping 4-13 cm back toward that goal (soda_pour v3-v5, open_sliding_door v10-v11)
            from .reach import ArmDriver
            drv = ArmDriver.of(ctx, self.side)        # (JointReach holds the arm's claim: no other arm skill runs)
            drv.wrist_cmd, drv.mode, drv.track = None, None, None
        return st

    def _step(self, ctx: SkillContext) -> Status:
        from . import motion as M
        from .reach import blend, write
        if self.failed is not None:
            return Status.FAILED
        if self.g is not None:
            st = self._guard_tick(ctx)
            if st is not None:
                return st
            uraw = self.g_prog.u
        else:
            uraw = (ctx.t - self.t0) / self.T_run
        u = M.minjerk(uraw)
        q = blend(self.q0, self.q1, u)
        if self.servo:
            q = self._servo(ctx, q, uraw)
        write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        if not self.servo:
            if self.g is not None:
                if uraw >= 1.0 and self.g_done_t is None:
                    self.g_done_t = ctx.t
                if self.g_done_t is not None and ctx.t - self.g_done_t >= 0.1:
                    self._guard_mark(ctx, "guard_end")
                    return Status.DONE
                return Status.RUNNING
            return Status.DONE if ctx.t - self.t0 >= self.T_run + 0.1 else Status.RUNNING
        if self.g is not None:                         # the servo's hold counts from the guarded path's end
            if uraw >= 1.0 and self.g_done_t is None:
                self.g_done_t = ctx.t
            if self.g_done_t is None:
                return Status.RUNNING
            el = ctx.t - self.g_done_t
        else:
            el = ctx.t - self.t0 - self.T_run
        ok = self.err is not None and float(np.linalg.norm(self.err)) <= self.servo_tol
        if el >= 0.1 and (ok or el >= self.servo_s):
            ctx.mark(skill=self.name, side=self.side, event="servo_end", within=bool(ok),
                     err_mm=(np.round(self.err * 1e3, 1).tolist() if self.err is not None else None),
                     corr_mm=np.round(self.pcorr * 1e3, 1).tolist())
            return Status.DONE
        return Status.RUNNING


class ButtonPress(Skill):
    """Press a fixed button with the pointing index. point: the button's centre (world, or callable ctx -> point);
    normal: out of the surface; parts: the names whose contact force counts as the press (the button); plate: names
    whose contact means the tip landed beside the button (back off, re-align); done(ctx) -> bool: the state that ends
    the press (a latch flag, a light on), None = the force reached F_set. Phases: align (fingertip servo to align_gap
    in front of the button, <= align_s), seek (force-limited advance along -normal, the tip kept on the button's axis),
    hold (hold_s), retract (back off `retract` past the first touch over 0.5 s; DONE when the force is gone)."""
    name = "button_press"

    def __init__(self, side: str, point, normal, parts, done=None, *, plate=(), hand_q: dict | None = None,
                 F_touch: float = 0.5, F_set: float = 21.0, F_max: float = 26.0, v_free: float = 0.04,
                 v_press: float = 0.04, hold_s: float = 0.20, retract: float = 0.03, k_align: float = 4.0,
                 v_align: float = 0.05, align_max: float = 0.08, align_gap: float = 0.015, align_s: float = 1.5,
                 seek_max: float = 0.06, plate_N: float = 2.0, stiff_press: float = 1.3, timeout_s: float = 6.0):
        self.side, self.point, self.done = side, point, done
        self.nrm = np.asarray(normal, float) / np.linalg.norm(normal)
        self.parts = (parts,) if isinstance(parts, str) else tuple(parts)
        self.plate = (plate,) if isinstance(plate, str) else tuple(plate or ())
        self.hand_q = dict(hand_q) if hand_q else point_q(side)
        self.F_touch, self.F_set, self.F_max = F_touch, F_set, F_max
        self.v_free, self.v_press, self.hold_s, self.retract = v_free, v_press, hold_s, retract
        self.k_align, self.v_align, self.align_max, self.align_gap, self.align_s = k_align, v_align, align_max, align_gap, align_s
        self.seek_max, self.plate_N, self.stiff_press = seek_max, plate_N, stiff_press
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s

    def _btn(self, ctx):
        return np.asarray(self.point(ctx) if callable(self.point) else self.point, float)

    def tip(self, ctx: SkillContext) -> np.ndarray:
        ctx.kin.sync(ctx.obs["mj_qpos"])
        return np.asarray(ctx.kin.site(tip_site(self.side)), float)

    def start(self, ctx: SkillContext) -> None:
        from .reach import ArmDriver
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        drv.seek_dir = -self.nrm
        drv.seek = 0.0
        drv.homing = False
        self.phase, self.t_phase, self.touch, self.peak, self.s0 = "align", ctx.t, None, 0.0, 0.0
        ctx.mark(skill=self.name, side=self.side, event="start",
                 tip_err_mm=np.round((self.tip(ctx) - self._btn(ctx)) * 1e3, 1).tolist())

    def _correct(self, ctx, drv, err) -> None:
        d = self.k_align * ctx.dt * err
        n = float(np.linalg.norm(d))
        if n > self.v_align * ctx.dt:
            d *= self.v_align * ctx.dt / n
        drv.press = drv.press + d
        m = float(np.linalg.norm(drv.press))
        if m > self.align_max:
            drv.press = drv.press * self.align_max / m

    def step(self, ctx: SkillContext) -> Status:
        from .reach import ArmDriver, write
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        s = self.side
        write(ctx, self.hand_q)
        ctx.cmd.stiff(f"{s}_hand", self.stiff_press)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_press if self.touch is not None else 1.0)
        F = part_force(ctx, s, self.parts)
        self.peak = max(self.peak, F)
        dt, btn, dirn = ctx.dt, self._btn(ctx), -self.nrm
        tip = self.tip(ctx)
        e = btn - tip
        e_plane = e - float(e @ dirn) * dirn
        F_plate = part_force(ctx, s, self.plate) if self.plate else 0.0
        if self.phase == "align":
            goal = btn + self.align_gap * self.nrm
            self._correct(ctx, drv, goal - tip)
            if float(np.linalg.norm(goal - tip)) < 0.004 or ctx.t - self.t_phase > self.align_s:
                self.phase = "seek"
                ctx.mark(skill=self.name, side=s, event="aligned", err_mm=np.round(e * 1e3, 1).tolist())
        if self.phase == "seek":
            if F < self.F_touch:
                self._correct(ctx, drv, e_plane)
                if F_plate > self.plate_N:
                    drv.seek = max(0.0, drv.seek - 0.005)
                    self.phase, self.t_phase = "align", ctx.t
                    ctx.mark(skill=self.name, side=s, event="on_plate", err_mm=np.round(e * 1e3, 1).tolist())
            if F > self.F_touch and self.touch is None:
                self.touch = drv.seek
                ctx.mark(skill=self.name, side=s, event="touch", seek_mm=round(drv.seek * 1e3, 1))
            fin = self.done(ctx) if self.done is not None else F >= self.F_set
            if fin:
                self.phase, self.t_phase = "hold", ctx.t
                ctx.mark(skill=self.name, side=s, event="pressed", F=round(F, 1), peak=round(self.peak, 1))
            elif F > self.F_max:
                drv.seek = max(0.0, drv.seek - self.v_press * dt)
            elif F < self.F_set:
                drv.seek += (self.v_free if self.touch is None else self.v_press) * dt
            if drv.seek > self.seek_max:
                ctx.mark(skill=self.name, side=s, event="failed", reason="not pressed", peak=round(self.peak, 1))
                drv.update(ctx)
                return Status.FAILED
        elif self.phase == "hold":
            if F > self.F_max:
                drv.seek = max(0.0, drv.seek - self.v_press * dt)
            if ctx.t - self.t_phase >= self.hold_s:
                self.phase, self.t_phase, self.s0 = "retract", ctx.t, drv.seek
        elif self.phase == "retract":
            u = min(1.0, (ctx.t - self.t_phase) / 0.5)
            u = u * u * (3 - 2 * u)
            drv.seek = (self.s0 - u * (self.s0 + self.retract - self.touch) if self.touch is not None
                        else self.s0 * (1 - u))
            if u >= 1.0 and F < 0.05:
                ctx.mark(skill=self.name, side=s, event="released", peak=round(self.peak, 1))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING
