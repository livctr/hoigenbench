"""jointpath: a planned joint-space reach to a known IK posture (2026-11-21). Plan-local and opt-in.

Why: some reach targets are solved well at plan time (an IK solution with restarts and exact keep-outs, e.g. a
leverlift.plan_push start pose with a trunk lean assumed) but the library Reach's per-tick warm-started IK stalls short
of them in its own branch (wash_basin: 21-40 mm short), and a plain 2-point joint interpolation from the
lap ran the fingers under the counter (465-549 N) or onto the target. This drives the solved posture directly
along ONE smooth path, chosen at plan time against collisions:

  * the path: a clamped cubic spline in joint space through P0 (the arm as commanded now), P1 (P0 with the wrist moved
    by `via` m: out of the lap and over a counter edge; damped Jacobian steps), P2 (the target posture's IK solution
    with the wrist moved by `pre` m, same orientation: the last part of the path arrives along -pre) and P3 (the
    target posture), at path parameters `knots`, under one minimum-jerk time law of T s; the hand blends from its
    current posture to `hand_q` over path parameter `hand_window`. One movement, no stop at the vias.
  * the choice: each `via` candidate's path is sampled (41 points) on the private kinematic model (trunk = the
    commanded targets plus `assume`, e.g. a lean still under way) and scored by the deepest penetration (a `margin`
    m inflation of this arm's geoms) of this arm's links into the environment (every non-body geom except names
    starting with `allow`) and into the rest of the body (pairs touching at the start, e.g. the hand on the thigh,
    are ignored); the first clean candidate wins, else the least bad (event 'path', with every candidate's score).
    Opt-ins: chest="trim" measures this arm against the Chest on the hulls trimmed clear of the raised arm
    (the v4 shoulder-top hull artefact no longer hides real head / scene hits); start_pairs="delta" keys pairs by body
    and scores a pair touching at the start by its depth beyond the start depth.
  * JointPathReach(side, target, ...): the step; target(ctx) -> (arm posture dict, wrist Pose, hand_q), evaluated at
    its start. Claims the side's arm and hand, never the trunk.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.kin import ARM, Pose
from hoigenbench.skills.reach import commanded, write

_SL = {"L": "Left", "R": "Right"}
VIAS = ((0.0, 0.02, 0.20), (0.0, 0.0, 0.25), (0.03, 0.0, 0.22), (0.0, -0.03, 0.22), (0.05, 0.02, 0.18))


def _arm_geoms(kin, side: str) -> set:
    pre = _SL[side]
    out = set()
    for g in range(kin.m.ngeom):
        b = kin.m.body(kin.m.geom_bodyid[g]).name
        if b.startswith(pre) and any(k in b for k in ("Arm", "ForeArm", "Hand")) and not b.endswith("Shoulder"):
            out.add(g)
    return out


class JointPathReach(Skill):
    """See the module docstring."""
    name = "joint_path_reach"

    def __init__(self, side: str, target, *, T: float = 1.8, vias=VIAS, pre=(0.0, -0.05, 0.01),
                 knots=(0.0, 0.35, 0.8, 1.0), hand_window=(0.25, 0.85), assume=None, margin: float = 0.004,
                 allow=(), hold_s: float = 0.05, stiff: float = 1.0, assume_at=None, mirror_x: bool = False,
                 chest: str | None = None, start_pairs: str | None = None):
        self.side, self.target, self.T = side, target, float(T)
        # opt-ins (None = unchanged; the v4 shoulder-top chest hull is 15-30 mm into the arm on every
        # raised-arm path, so a real head / scene hit never decided the via):
        # chest="trim": this arm's capsules against the Chest are measured on the hulls TRIMMED clear of the raised arm
        #   (kin.chest_trim_hulls(), body option chest: overhead) with the trim's own allowance (capsules shrunk by
        #   colliders.RAISED_SHRINK, RAISED_TOL overlap) instead of the model's Chest geoms;
        # start_pairs="delta": pairs are keyed by (arm body, other body) and a pair touching at the path start scores
        #   only its depth beyond its start depth (default: geom pairs touching at the start are ignored entirely).
        self.chest, self.start_pairs = chest, start_pairs
        self.vias, self.pre, self.knots = [np.asarray(v, float) for v in vias], np.asarray(pre, float), tuple(knots)
        self.hand_window, self.assume, self.margin = tuple(hand_window), assume, float(margin)
        self.allow, self.hold_s, self.stiff = tuple(allow), float(hold_s), float(stiff)
        # assume_at(ctx, t_rel) -> trunk targets at t_rel s into the reach (a lean still under way: the path check
        # then sees the trunk where it will be, not the final lean all along); mirror_x: via x components are given
        # for the LEFT arm (+x = toward the midline) and mirrored for the right
        self.assume_at = assume_at
        if mirror_x and side == "R":
            self.vias = [v * np.array([-1.0, 1.0, 1.0]) for v in self.vias]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = self.T + 3.0
        self.t_expected_end = None

    # -- planning ---------------------------------------------------------------------------------------------------
    def _base(self, ctx, t_rel=None):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        if t_rel is not None and self.assume_at is not None:
            k.set_commanded(self.assume_at(ctx, t_rel))
        elif self.assume is not None:
            k.set_commanded(self.assume(ctx) if callable(self.assume) else self.assume)

    def _via_posture(self, ctx, q0, dp):
        k, s = ctx.kin, self.side
        self._base(ctx)
        k.set_commanded(q0)
        k.mj.mj_kinematics(k.m, k.d)
        p0 = np.asarray(k.wrist(s).p, float).copy()
        q1 = dict(q0)
        jn = [f"{s}_{j}" for j in ARM[2:]]
        for _ in range(10):
            d = p0 + dp - np.asarray(k.wrist(s).p, float)
            for n, v in k.jacobian_step(s, d, None, joints=jn).items():
                q1[n] = q1.get(n, 0.0) + v
            k.set_commanded(q1)
            k.mj.mj_kinematics(k.m, k.d)
        return q1

    def _hand_at(self, u):
        a, b = self.hand_window
        w = M.minjerk(min(1.0, max(0.0, (u - a) / max(b - a, 1e-6))))
        return {n: self.h0[n] + w * (self.h1[n] - self.h0[n]) for n in self.h1}

    def _score(self, ctx, spl, names):
        """Deepest penetration (m, >= 0) of this arm into the scene / the rest of the body along the path, and where."""
        k = ctx.kin
        arm = self.arm_g
        old = k.m.geom_margin.copy()
        for g in arm:
            k.m.geom_margin[g] = self.margin
        worst, where, base = 0.0, None, None
        trim, delta = self.chest == "trim", self.start_pairs == "delta"
        if trim:
            from hoigenbench.skills.kin import KeepOut
            from hoigenbench.sim.colliders import RAISED_SHRINK as _RAISED_SHRINK, RAISED_TOL as _RAISED_TOL
            chest_g = {g for g in range(k.m.ngeom) if k.m.body(k.m.geom_bodyid[g]).name == "Chest"}
            ko_t = KeepOut("hull", ("Chest", k.chest_trim_hulls()), ("upper", "forearm", "hand", "fingers"), 0.0,
                           "chest_trim")
            prb = k.probes(self.side)
            # capsule / sphere arm geoms only (exact against the hulls); other arm geoms (boxes, meshes: the palm) keep
            # the model's Chest contacts (a bounding sphere would over-report them; the artefact is the upper arm's)
            cap_g = {int(g) for g in prb["g"] if int(k.m.geom_type[g]) in (int(k.mj.mjtGeom.mjGEOM_CAPSULE),
                                                                          int(k.mj.mjtGeom.mjGEOM_SPHERE))}
        try:
            for i in range(41):
                u = M.minjerk(i / 40.0)                      # samples evenly in TIME (u = the path parameter then)
                q = dict(zip(names, (float(v) for v in spl(u))))
                q.update(self._hand_at(u))
                self._base(ctx, t_rel=self.T * i / 40.0)
                k.set_commanded(q)
                k.mj.mj_kinematics(k.m, k.d)
                k.mj.mj_collision(k.m, k.d)
                pairs = {}
                for j in range(k.d.ncon):
                    c = k.d.contact[j]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    if (g1 in arm) == (g2 in arm):
                        continue
                    other = g2 if g1 in arm else g1
                    nm = k.m.geom(other).name or k.m.body(k.m.geom_bodyid[other]).name
                    if self.allow and nm.startswith(self.allow):
                        continue
                    if other in arm:
                        continue
                    if trim and other in chest_g and (g1 if g1 in arm else g2) in cap_g:
                        continue
                    if delta:
                        ab = g1 if g1 in arm else g2
                        key = (k.m.body(k.m.geom_bodyid[ab]).name, k.m.body(k.m.geom_bodyid[other]).name)
                        pairs[key] = min(pairs.get(key, 0.0), float(c.dist) - self.margin)
                        continue
                    pairs[(min(g1, g2), max(g1, g2))] = min(pairs.get((min(g1, g2), max(g1, g2)), 0.0),
                                                           float(c.dist) - self.margin)
                if trim:                                     # this arm vs the trimmed chest hulls
                    # as the trim itself was cut (colliders.trim_chest_overhead): the arm capsules shrunk by
                    # RAISED_SHRINK (tissue compression), RAISED_TOL of overlap allowed
                    sel, dist, _, _, _ = k._eval(self.side, ko_t)
                    dist = dist + _RAISED_SHRINK - _RAISED_TOL
                    for j_ in np.nonzero((dist - self.margin < 0.0) & np.isin(prb["g"][sel], list(cap_g)))[0]:
                        key = (str(prb["bname"][sel[j_]]), "Chest(trim)")
                        pairs[key] = min(pairs.get(key, 0.0), float(dist[j_]) - self.margin)
                if trim or delta:
                    if base is None:
                        base = dict(pairs)
                    for pr, dpth in pairs.items():
                        if pr in base:
                            if not delta:
                                continue
                            pen = float(base[pr]) - dpth     # deeper than at the start
                        else:
                            pen = -dpth
                        if pen > worst:
                            worst = pen
                            a_, b_ = pr
                            where = (round(u, 3), f"{a_}-{b_}" if isinstance(a_, str) else
                                     f"{k.m.body(k.m.geom_bodyid[a_]).name}-{k.m.body(k.m.geom_bodyid[b_]).name}")
                    continue
                if base is None:
                    base = set(pairs)
                for pr, dpth in pairs.items():
                    if pr in base:
                        continue
                    if -dpth > worst:
                        a_, b_ = pr
                        worst = -dpth
                        where = (round(u, 3), f"{k.m.body(k.m.geom_bodyid[a_]).name}-{k.m.body(k.m.geom_bodyid[b_]).name}")
        finally:
            k.m.geom_margin[:] = old
            k.sync(ctx.obs["mj_qpos"])
        return worst, where

    def start(self, ctx: SkillContext) -> None:
        from scipy.interpolate import CubicSpline
        s = self.side
        q3, P3, hq = self.target(ctx)
        arm_names = [f"{s}_{j}" for j in ARM]
        names = [n for n in arm_names if n in q3]
        q3 = {n: float(q3[n]) for n in names}
        q0 = commanded(ctx, names)
        self.h0 = commanded(ctx, list(hq))
        self.h1 = dict(hq)
        k = ctx.kin
        self.arm_g = _arm_geoms(k, s)
        # P2: the target posture with the wrist moved by `pre` (warm-started from P3: the same branch)
        self._base(ctx)
        k.set_commanded({**q3, **hq})
        sol = k.solve(s, Pose(np.asarray(P3.p, float) + self.pre, P3.R), trunk=False, keep_out=None, hand_q=hq,
                      iters=150, restarts=False)
        q2 = {n: float(sol.targets.get(n, q3[n])) for n in names}
        best, table = None, []
        for dp in self.vias:
            q1 = self._via_posture(ctx, q0, dp)
            Q = np.array([[q[n] for n in names] for q in (q0, q1, q2, q3)])
            spl = CubicSpline(np.array(self.knots), Q, axis=0, bc_type="clamped")
            w, where = self._score(ctx, spl, names)
            table.append({"via": [round(float(x), 3) for x in dp], "pen_mm": round(1e3 * w, 1), "at": where})
            if best is None or w < best[0] - 1e-9:
                best = (w, spl)
            if w <= 0.0:
                break
        self.spl, self.names = best[1], names
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill=self.name, side=s, event="path", T=self.T, pre_err_mm=round(1e3 * sol.pos_err_m, 1),
                 table=table)

    def step(self, ctx: SkillContext) -> Status:
        u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        q = dict(zip(self.names, (float(v) for v in self.spl(u))))
        q.update(self._hand_at(u))
        write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        return Status.DONE if ctx.t - self.t0 >= self.T + self.hold_s else Status.RUNNING
