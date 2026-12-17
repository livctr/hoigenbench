"""armplan: a plan-time arm planner: exact IK goals, a collision-checked blended joint path, and a feasibility report

STATUS (2026-12-02): opt-in, no plan imports it. A test suite: 3 stuck cases
(peel_banana start, fridge_note hand-over, soda_pour steadying reach) + 4 regression reaches feasible at plan time with
<= 1.4 mm residual; executed in sim on peel_banana (chest contact 68.9 N -> none), shoes_on_rack (47.6 N -> none) and
soda_pour (trunk 272 -> 35 deg/s, but the leaned trunk is stopped by the IDLE arm: hand 36 mm short). NOT validated:
held objects / carry_goals / two-hand carries, trunk="search" in sim.
Same day: the IDLE arm is checked on the leaned-trunk spline and re-solved when the lean would push it into the
thighs / belly (idle="auto"; its joints ride in the same knots): soda_pour executed hand 35.9 -> 8.1 mm, + settle_goal
corrective sub-movement -> 1.8 mm. A blocked straight line now tries ONE smooth arc (least offset, single speed peak)
before the RRT: off-line 140 -> 56 mm on water_plant.

    from _lib import armplan as AP
    res = AP.plan_path(ctx, "L", [Pose(p, R), ...], hand_q=hq, held="lettuce", allow=("lettuce",), trunk="search")
    print(AP.table(res.report))                      # residual per goal, clearance per pair, trunk rate, flips, T_min
    Step("reach", FH.JointPath("L", res.knots, res.T), lane="L")     # or AP.path_step("L", lambda ctx: plan_path(...))

What it does (all on a PRIVATE kinematic copy of info["scene_xml_path"], synced to obs["mj_qpos"]; nothing is stepped):
  1. goals: every wrist goal is solved by a Levenberg-Marquardt IK on the arm's 9 joints (clavicle .. wrist) from several
     seeds; candidates are chained by a Viterbi pass so the path never changes posture branch. Residuals are measured by
     FK at the returned posture. Hinges keep the WHOLE arm, the hand shape and a held object `margin` clear of the trunk,
     legs, the other arm, furniture and other objects (exact mj_geomDistance on the sim's own collision pairs), the
     joints inside their limits and the clavicle inside a natural window (no shrug). trunk="search": ONE small trunk
     lean shared by all goals is solved with them when the fixed trunk cannot reach.
  2. path: knots along the straight hand line between goals are optimised together (smoothness + line + clearance
     hinges), the spline FH.JointPath will run is sampled and re-checked, violations are repaired by more knots, and
     an RRT-Connect search in joint space (then shortcut + the same smoothing) is the fallback.
  3. report: IK residual per goal, least clearance per (arm part, obstacle group), peak Chest-vs-Hips rate and the T
     that keeps it under `trunk_rate_dps`, joint-limit margins, posture-flip flags, hand straightness / speed peaks.
     An unreachable goal returns the NEAREST feasible posture and `why`: the active blockers and how many mm each one
     costs (re-solved with that blocker relaxed). That is the evidence for choosing another goal.
Only obs / info / the private model are used. The planner commands nothing: it returns knots for FH.JointPath.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hoigenbench.skills.kin import ARM, TRUNK, Kin, Pose, expmap, rotvec

_SN = {"R": "Right", "L": "Left"}
TRUNK_OBST = ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")
LEG_OBST = ("RightLeg", "LeftLeg", "RightShin", "LeftShin", "RightFoot", "LeftFoot", "RightToeBase", "LeftToeBase")
MARGIN = {"up": 0.010, "fa": 0.010, "hand": 0.005, "fing": 0.003, "held": 0.005}   # m, required clearance per moving part
# natural window (deg vs the neutral clavicle, widened to include the start) of the clavicle: no shrug / no deep retraction
NATURAL = {"clav_elev": (-6.0, 10.0), "clav_prot": (-12.0, 18.0)}
# posture cost (per rad) toward the nominal: clavicle and wrist stay near neutral, the shoulder is free
W_POST = {"clav_elev": 14.0, "clav_prot": 10.0, "shoulder_flex": 0.4, "shoulder_abd": 1.2, "shoulder_rot": 0.8,
          "elbow_flex": 0.3, "forearm_pron": 0.5, "wrist_flex": 1.6, "wrist_dev": 2.4}
W_TRUNK = {"flex": 5.0, "rot": 7.0, "lat": 18.0}                           # per rad, toward the start trunk
# deg of TOTAL lean (summed over the 3 spine joints) the search may add; since 12-02 a larger total needs a stated
# reason (trunk_limit={"flex": 28, "reason": "..."}); the report flags an added total flexion above TRUNK_CAVEAT_FLEX
TRUNK_LIMIT = {"flex": 22.0, "rot": 14.0, "lat": 5.0}
TRUNK_CAVEAT_FLEX = 30.0
WP, WR, WC, WL = 1000.0, 150.0, 10000.0, 30.0                              # residual weights: m, rad, m (hinge), rad (soft
# hinge over the last LIM_ZONE before a bound; the bound itself is a hard box in the solver)
LIM_ZONE = math.radians(1.0)
COMFORT_ZONE, W_COMFORT = math.radians(10.0), 4.0                          # a mild pull out of the last 10 deg before a limit
# opt-in posture="adl": one-sided hinges keeping the elbow / forearm / wrist inside the ADL table (_lib/posture.py,
# pulled in by margin_deg) and the upper arm below shoulder height (humerothoracic elevation <= elev_deg); w per rad
POSTURE_ADL = {"margin_deg": 4.0, "w": 60.0, "elev_deg": 86.0, "w_elev": 60.0, "w_cost": 1.0}
TOL_MM, TOL_DEG = 1.5, 1.0


def minjerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _slerp(R0, R1, u):
    return R0 @ expmap(u * rotvec(R0.T @ R1))


@dataclass
class Result:
    ok: bool
    knots: list            # [q dict] for FH.JointPath (arm [+ trunk] [+ hand_q]); the nearest feasible path if not ok
    T: float               # the duration the report was computed for (>= T_min)
    report: dict
    goals_q: list = field(default_factory=list)      # the posture at each goal


class Model:
    """The private model + the collision sets of one arm. q vectors are over self.names (arm joints, then trunk)."""

    def __init__(self, ctx, side, *, held=None, allow=(), margin=None, hand_q=None, objects=True, ignore=(),
                 q_base=None, held_other=False, other_moves=False):
        import mujoco
        self.mj = mujoco
        k = getattr(ctx, "_armplan_kin", None)
        if k is None:
            k = ctx._armplan_kin = Kin(ctx.info)
        self.k, self.m, self.d, self.side, self.ctx = k, k.m, k.d, side, ctx
        m, S = self.m, _SN[side]
        self.margin = dict(MARGIN, **(margin or {}))
        k.sync(ctx.obs["mj_qpos"])
        self.hand_b = m.body(f"{S}Hand").id
        self.held = [held] if isinstance(held, str) else list(held or ())
        self.rel = []                                              # held bodies: (qpos adr of the free joint, p_rel, R_rel)
        Hp, HR = self.d.xpos[self.hand_b].copy(), self.d.xmat[self.hand_b].reshape(3, 3).copy()
        held_bodies = set()
        for nm in self.held:
            b = m.body(nm).id
            r = int(m.body_rootid[b])
            j = int(m.body_jntadr[r])
            if j < 0 or int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
                raise ValueError(f"armplan: held object {nm!r} has no free joint")
            self.rel.append((int(m.jnt_qposadr[j]), HR.T @ (self.d.xpos[r] - Hp), HR.T @ self.d.xmat[r].reshape(3, 3)))
            held_bodies |= {x for x in range(m.nbody) if int(m.body_rootid[x]) == r}
        tg = np.asarray(ctx.cmd.targets, float)
        base = q_base if q_base is not None else (tg if np.any(tg) else np.asarray(ctx.obs["targets"], float))
        k.set_commanded(base)
        self.hn = [n for n in k.actuator_names if n.startswith(f"{side}_") and n.split("_")[1] in
                   ("thumb", "index", "middle", "ring", "little")] if hand_q else []
        self.h0 = np.array([float(base[k.index[n]]) for n in self.hn])
        self._hlast = None
        self.arm = [f"{side}_{j}" for j in ARM]
        self.trunk = list(TRUNK)
        self.names = self.arm + self.trunk
        self.qadr = np.array([k.qadr[k.index[n]] for n in self.names])
        self.dadr = np.array([k.dadr[k.index[n]] for n in self.names])
        self.lo = np.array([k.jlo[k.index[n]] for n in self.names])
        self.hi = np.array([k.jhi[k.index[n]] for n in self.names])
        self.q0 = np.concatenate([self.d.qpos[self.qadr], self.h0])
        self.nb = len(self.names)
        # ---- collision sets (the sim's own pairs: masks, excludes, parent-child filter) ----
        human = set(ctx.info.get("link_names") or ())
        other = _SN["L" if side == "R" else "R"]
        col = [g for g in range(m.ngeom) if int(m.geom_contype[g]) | int(m.geom_conaffinity[g])]
        bname = {g: m.body(int(m.geom_bodyid[g])).name for g in col}
        allow, ignore = tuple(allow), tuple(ignore)
        self.movers, self.obst = {"up": [], "fa": [], "hand": [], "fing": [], "held": []}, {}
        for g in col:
            b, bid = bname[g], int(m.geom_bodyid[g])
            gn = m.geom(g).name
            if bid in held_bodies:
                self.movers["held"].append(g)
            elif b == f"{S}Arm":
                self.movers["up"].append(g)
            elif b == f"{S}ForeArm":
                self.movers["fa"].append(g)
            elif b == f"{S}Hand" or b.startswith(f"{S}Hand_pad"):
                self.movers["hand"].append(g)
            elif b.startswith(f"{S}Hand"):
                self.movers["fing"].append(g)
            elif b in ignore or gn in ignore or b == f"{S}Shoulder":
                continue
            elif b in TRUNK_OBST or b == f"{other}Shoulder":
                self.obst.setdefault("trunk", []).append(g)
            elif b in LEG_OBST:
                self.obst.setdefault("legs", []).append(g)
            elif b.startswith(other):
                if other_moves:                                    # a two-hand carry (the follower is checked
                    continue                                       # against this arm after it is solved)
                self.obst.setdefault("other_arm", []).append(g)
            elif b in human:
                continue
            elif int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            elif int(m.body_weldid[bid]) == 0:
                self.obst.setdefault("static", []).append(g)
            elif objects:
                self.obst.setdefault("objects", []).append(g)
        excl = {int(s) for s in m.exclude_signature}
        self.allow_g = {g for g in col if bname[g] in allow or m.geom(g).name in allow}
        self.held_other = bool(held_other)
        expl = {}
        for a, b, mg in zip(m.pair_geom1, m.pair_geom2, m.pair_margin):      # explicit pairs beat excludes; their
            expl[(int(a), int(b))] = expl[(int(b), int(a))] = float(mg)      # (negative) margin is a tolerated overlap
        A, B, GA, GB, OFF = [], [], [], [], []
        for ga, la in self.movers.items():
            for gb, lb in self.obst.items():
                for a in la:
                    for b in lb:
                        ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
                        if (a, b) not in expl:
                            if not ((int(m.geom_contype[a]) & int(m.geom_conaffinity[b]))
                                    or (int(m.geom_contype[b]) & int(m.geom_conaffinity[a]))):
                                continue
                            if ((min(ba, bb) << 16) + max(ba, bb)) in excl or ((max(ba, bb) << 16) + min(ba, bb)) in excl:
                                continue
                        if ga in ("hand", "fing", "held") and b in self.allow_g:
                            continue
                        if ga == "held" and self.held_other and bname[b].startswith(f"{other}Hand"):
                            continue
                        A.append(a), B.append(b), GA.append(ga), GB.append(gb), OFF.append(-expl.get((a, b), 0.0))
        self.pa, self.pb = np.array(A, int), np.array(B, int)
        self.pga, self.pgb = np.array(GA), np.array(GB)
        self.pkey = np.array([f"{a}-{b}" for a, b in zip(GA, GB)])
        self.rb = m.geom_rbound[self.pa] + m.geom_rbound[self.pb] if len(A) else np.zeros(0)
        self.pmar = np.array([self.margin[a] for a in GA]) if len(A) else np.zeros(0)
        self.poff = np.array(OFF) if len(A) else np.zeros(0)       # gap = distance + tolerated overlap
        self.jbody_a = np.array([self.hand_b if ga == "held" else int(m.geom_bodyid[a]) for a, ga in zip(A, GA)], int)
        self.jbody_b = m.geom_bodyid[self.pb] if len(A) else np.zeros(0, int)
        self.n_eval = 0
        self.relax = {}                                            # pair key -> start gap (m): "no closer than at the start"
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self._ft = np.zeros(6)
        self.sh_b, self.fa_b, self.chest_b, self.hips_b = (m.body(f"{S}Arm").id, m.body(f"{S}ForeArm").id,
                                                           m.body("Chest").id, m.body("Hips").id)
        self.rebase(self.q0)

    def rebase(self, q0):
        """Make q0 the start posture: the gaps there are what the path may keep near the start."""
        self.q0 = np.array(q0, float)
        self.set(self.q0)
        self.p_start = self.d.xpos[self.hand_b].copy()
        g = self.gaps(act=0.05)
        for key in set(self.pkey):
            v = [x[0] for x in g if x[4] == key]
            self.relax[key] = min(v) if v else 9.0

    # -- state --------------------------------------------------------------------------------------------------
    def set(self, q, nv=None):
        d = self.d
        nb = min(len(q), self.nb)
        d.qpos[self.qadr[:nb]] = q[:nb]
        if len(q) > self.nb and (self._hlast is None or not np.array_equal(self._hlast, q[self.nb:])):
            self._hlast = np.array(q[self.nb:], float)
            self.k.set_commanded(dict(zip(self.hn, self._hlast)))
        else:
            self.k._fk()
        if self.rel:
            Hp, HR = d.xpos[self.hand_b], d.xmat[self.hand_b].reshape(3, 3)
            for adr, p, R in self.rel:
                d.qpos[adr: adr + 3] = Hp + HR @ p
                qq = np.zeros(4)
                self.mj.mju_mat2Quat(qq, (HR @ R).reshape(-1))
                d.qpos[adr + 3: adr + 7] = qq
            self.k._fk()
        self.n_eval += 1

    def wrist(self):
        return self.d.xpos[self.hand_b].copy(), self.d.xmat[self.hand_b].reshape(3, 3).copy()

    def jac_wrist(self, nq):
        self.mj.mj_jacBody(self.m, self.d, self._jp, self._jr, self.hand_b)
        return self._jp[:, self.dadr[:nq]].copy(), self._jr[:, self.dadr[:nq]].copy()

    def gaps(self, act=0.03, nq=0, only=None):
        """Pairs closer than margin + act at the model's pose: [(gap m, margin m, body a, body b, key, d gap / dq)]."""
        if not len(self.pa):
            return []
        d, m, mj = self.d, self.m, self.mj
        cd = np.linalg.norm(d.geom_xpos[self.pa] - d.geom_xpos[self.pb], axis=1) - self.rb + self.poff
        cand = np.nonzero((cd < self.pmar + act) | (m.geom_rbound[self.pb] <= 0))[0]
        out = []
        for i in cand:
            if only is not None and self.pkey[i] not in only:
                continue
            dmax = float(self.pmar[i] + act)
            v = mj.mj_geomDistance(m, d, int(self.pa[i]), int(self.pb[i]), dmax, self._ft)
            if v >= dmax:
                continue
            raw, v = v, v + float(self.poff[i])
            if v >= dmax:
                continue
            J = None
            if nq:
                pa_, pb_ = self._ft[:3].copy(), self._ft[3:].copy()
                if abs(raw) > 1e-7:
                    n = (pb_ - pa_) / raw
                    mj.mj_jac(m, d, self._jp, None, pb_, int(self.jbody_b[i]))
                    Jb = self._jp[:, self.dadr[:nq]].copy()
                    mj.mj_jac(m, d, self._jp, None, pa_, int(self.jbody_a[i]))
                    J = n @ (Jb - self._jp[:, self.dadr[:nq]])
            out.append((float(v), float(self.pmar[i]), m.body(int(m.geom_bodyid[self.pa[i]])).name,
                        m.body(int(m.geom_bodyid[self.pb[i]])).name, str(self.pkey[i]), J))
        return out

    def req(self, key, mar, relax):
        """Required gap of a pair: its margin, or (relax, path knots) no closer than at the start when the start is
        closer, growing by 0.15 mm per mm of hand travel past 5 cm (a forearm resting on the lap or the belly leaves it smoothly)."""
        if relax:                                                  # ... and clears progressively as the hand leaves
            d = float(np.linalg.norm(self.d.xpos[self.hand_b] - self.p_start))
            return min(mar, self.relax.get(key, 9.0) - 0.0005 + 0.15 * max(0.0, d - 0.05))
        if key == "up-trunk":                                      # the upper arm hangs next to the chest
            return min(mar, max(self.relax.get(key, 9.0), 0.002))
        return mar

    def clearance(self, q, relax=False, drop=()):
        """(worst gap - required m, its (key, body a, body b, gap), {key: (least gap, a, b)}) at q."""
        self.set(q)
        worst, least = (9.0, None), {}
        for v, mar, a, b, key, _ in self.gaps(act=0.06):
            if key not in least or v < least[key][0]:
                least[key] = (v, a, b)
            if key in drop:
                continue
            s = v - self.req(key, mar, relax)
            if s < worst[0]:
                worst = (s, (key, a, b, v))
        return worst[0], worst[1], least

    def swivel(self):
        """Elbow swivel angle (rad) about the shoulder -> wrist axis, 0 = elbow straight down."""
        d = self.d
        s, e, w = d.xpos[self.sh_b], d.xpos[self.fa_b], d.xpos[self.hand_b]
        ax = (w - s) / max(np.linalg.norm(w - s), 1e-9)
        dn = np.array([0, 0, -1.0]) - ax * ax[2] * -1.0
        dn = dn / max(np.linalg.norm(dn), 1e-9)
        ev = (e - s) - ax * float(ax @ (e - s))
        return math.atan2(float(np.cross(dn, ev) @ ax), float(dn @ ev))

    def trunk_rel(self):
        d = self.d
        return d.xmat[self.hips_b].reshape(3, 3).T @ d.xmat[self.chest_b].reshape(3, 3)


class _Problem:
    """Stacked Levenberg-Marquardt over K arm configurations (+ one shared trunk posture when nt > 0)."""

    def __init__(self, M: Model, *, nt=0, natural=None, w_post=None, q_nom=None, drop=(), relax_lim=None,
                 trunk_limit=None, limit_margin_deg=3.0, posture=None):
        self.M, self.na, self.nt = M, len(M.arm), nt
        self.posture = _posture_cfg(posture)
        if self.posture:                                           # ADL zones (rad) per arm column, inf = none
            from .posture import ADL_DEG
            mg = self.posture["margin_deg"]
            self.adl_lo = np.array([math.radians(ADL_DEG[n.split("_", 1)[1]][0] + mg) if n.split("_", 1)[1] in ADL_DEG
                                    else -np.inf for n in M.arm])
            self.adl_hi = np.array([math.radians(ADL_DEG[n.split("_", 1)[1]][1] - mg) if n.split("_", 1)[1] in ADL_DEG
                                    else np.inf for n in M.arm])
            self._j3 = [np.zeros((3, M.m.nv)) for _ in range(3)]
        nat = dict(NATURAL, **(natural or {}))
        lo, hi = M.lo.copy(), M.hi.copy()
        self.hard_lo, self.hard_hi = lo.copy(), hi.copy()
        for j, (a, b) in nat.items():                              # vs the NEUTRAL clavicle (0), widened to the start
            i = M.names.index(f"{M.side}_{j}")                     # when it lies outside: chained plans (a settle step) no
            lo[i] = max(lo[i], min(math.radians(a), M.q0[i]))      # longer re-base the window (soda settle reached +20 elev)
            hi[i] = min(hi[i], max(math.radians(b), M.q0[i]))
        na_ = len(M.arm)                                           # stay limit_margin_deg off every stop (or at the start)
        mar = math.radians(limit_margin_deg)
        lo[:na_] = np.maximum(lo[:na_], np.minimum(self.hard_lo[:na_] + mar, M.q0[:na_]))
        hi[:na_] = np.minimum(hi[:na_], np.maximum(self.hard_hi[:na_] - mar, M.q0[:na_]))
        for n, extra in (relax_lim or {}).items():
            i = M.names.index(n)
            lo[i], hi[i] = self.hard_lo[i] - extra, self.hard_hi[i] + extra
        tl = _trunk_limit(trunk_limit)
        n_ax = {a: sum(1 for n in TRUNK if n.endswith("_" + a)) for a in ("flex", "rot", "lat")}
        for i, n in enumerate(M.names):
            if n in TRUNK:                                         # each trunk joint: an equal share of the TOTAL (the
                a = n.split("_")[1]                                # posture cost spreads a lean evenly anyway)
                lim = math.radians(tl[a]) / n_ax[a]
                lo[i], hi[i] = max(lo[i], M.q0[i] - lim), min(hi[i], M.q0[i] + lim)
        self.lo, self.hi, self.limit_margin_deg = lo, hi, limit_margin_deg
        wp = dict(W_POST, **(w_post or {}))
        self.wn = np.array([wp[n.split("_", 1)[1]] for n in M.arm] + [W_TRUNK[n.split("_")[1]] for n in M.trunk])
        self.q_nom = M.q0.copy() if q_nom is None else np.asarray(q_nom, float)
        self.drop = tuple(drop)

    def knot(self, q, goal, *, wpos=WP, wrot=WR, line=None, relax=False, w_cont=0.0, q_ref=None, buf=0.0):
        """Residuals and Jacobian (wrt arm [+ trunk]) of one configuration."""
        M, na, nt = self.M, self.na, self.nt
        nq = na + nt
        M.set(q)
        r, J = [], []
        if goal is not None:
            p, R = M.wrist()
            Jp, Jr = M.jac_wrist(nq)
            e = p - goal.p
            if line is not None:                                   # weak along the line, full across it
                u, w_al = line
                P = np.eye(3) - (1.0 - w_al) * np.outer(u, u)
                e, Jp = P @ e, P @ Jp
            r.append(wpos * e), J.append(wpos * Jp)
            er = rotvec(R @ goal.R.T)
            r.append(wrot * er), J.append(wrot * Jr)
        for v, mar, a, b, key, Jg in M.gaps(act=0.02, nq=nq):
            if key in self.drop or Jg is None:
                continue
            h = M.req(key, mar, relax) + buf - v
            if h > 0:
                r.append(np.array([WC * h])), J.append(-WC * Jg[None, :])
        x = q[:nq]
        for sgn, bound in ((1.0, self.lo[:nq] + LIM_ZONE), (-1.0, self.hi[:nq] - LIM_ZONE)):
            h = sgn * (bound - x)
            for i in np.nonzero(h > 0)[0]:
                row = np.zeros(nq)
                row[i] = -sgn * WL
                r.append(np.array([WL * h[i]])), J.append(row[None, :])
        for sgn, bound in ((1.0, self.hard_lo[:na] + COMFORT_ZONE), (-1.0, self.hard_hi[:na] - COMFORT_ZONE)):
            h = sgn * (bound - x[:na])
            for i in np.nonzero(h > 0)[0]:
                row = np.zeros(nq)
                row[i] = -sgn * W_COMFORT
                r.append(np.array([W_COMFORT * h[i]])), J.append(row[None, :])
        if self.posture:                                           # opt-in: ADL hinges + elevation hinge
            pc = self.posture
            for sgn, bound in ((1.0, self.adl_lo), (-1.0, self.adl_hi)):
                h = sgn * (bound - x[:na])
                for i in np.nonzero(h > 0)[0]:
                    row = np.zeros(nq)
                    row[i] = -sgn * pc["w"]
                    r.append(np.array([pc["w"] * h[i]])), J.append(row[None, :])
            if pc["w_elev"] > 0:
                th, dth = M.k._hum_elev(M.sh_b, M.fa_b, M.chest_b, M.dadr[:nq], *self._j3)
                h = th - math.radians(pc["elev_deg"])
                if h > 0:
                    r.append(np.array([pc["w_elev"] * h])), J.append(pc["w_elev"] * np.asarray(dth, float)[None, :])
        r.append(self.wn[:nq] * (x - self.q_nom[:nq])), J.append(np.diag(self.wn[:nq]))
        if w_cont > 0 and q_ref is not None:
            r.append(w_cont * (x[:na] - q_ref[:na])), J.append(np.hstack([w_cont * np.eye(na), np.zeros((na, nt))]))
        return np.concatenate(r), np.vstack(J)

    def solve(self, Q, goals, *, iters=60, fixed=(), smooth=0.0, ends=None, **kw):
        """LM over the rows of Q (K, na + nt). The trunk columns are shared (taken from row 0). `fixed`: row indices
        kept. smooth: weight of the second differences (with `ends` = (q before, q after))."""
        M, na, nt = self.M, self.na, self.nt
        Q = np.array(Q, float)
        K = len(Q)
        free = [i for i in range(K) if i not in fixed]
        nx = nt + na * len(free)
        col = {i: nt + na * c for c, i in enumerate(free)}
        kws = kw.pop("per_knot", None) or [{}] * K

        def unpack(x):
            Qn = Q.copy()
            for i in free:
                Qn[i, :na] = x[col[i]: col[i] + na]
            if nt:
                Qn[:, na: na + nt] = x[:nt]
            return Qn


        def build(x):
            Qn = unpack(x)
            rs, Js = [], []
            for i in free:
                r, J = self.knot(Qn[i], goals[i], **{**kw, **kws[i]})
                Jf = np.zeros((len(r), nx))
                Jf[:, col[i]: col[i] + na] = J[:, :na]
                if nt:
                    Jf[:, :nt] = J[:, na:]
                rs.append(r), Js.append(Jf)
            if smooth > 0:
                seq = ([ends[0]] if ends else []) + [Qn[i] for i in range(K)] + ([ends[1]] if ends else [])
                idx = ([None] if ends else []) + list(range(K)) + ([None] if ends else [])
                for a in range(1, len(seq) - 1):
                    r = smooth * (seq[a - 1][:na] - 2 * seq[a][:na] + seq[a + 1][:na])
                    Jf = np.zeros((na, nx))
                    for off, c in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                        i = idx[a + off]
                        if i is not None and i in col:
                            Jf[:, col[i]: col[i] + na] += smooth * c * np.eye(na)
                    rs.append(r), Js.append(Jf)
            return np.concatenate(rs), np.vstack(Js)

        x = np.concatenate(([Q[0, na: na + nt]] if nt else []) + [Q[i, :na] for i in free])
        lo = np.concatenate(([self.lo[na: na + nt]] if nt else []) + [self.lo[:na]] * len(free))
        hi = np.concatenate(([self.hi[na: na + nt]] if nt else []) + [self.hi[:na]] * len(free))
        x = np.clip(x, lo, hi)
        r, J = build(x)
        c, lam = float(r @ r), 1e-2
        for _ in range(iters):
            g, H = J.T @ r, J.T @ J
            done = False
            for _try in range(6):
                fr = ~(((x <= lo + 1e-9) & (g > 0)) | ((x >= hi - 1e-9) & (g < 0)))      # active set: joints on a bound stay
                dx = np.zeros(nx)
                Hf = H[np.ix_(fr, fr)]
                dx[fr] = -np.linalg.solve(Hf + lam * (np.diag(np.diag(Hf)) + 1e-6 * np.eye(int(fr.sum()))), g[fr])
                s = np.max(np.abs(dx))
                if s > 0.25:
                    dx *= 0.25 / s
                xn = np.clip(x + dx, lo, hi)
                rn, Jn = build(xn)
                cn = float(rn @ rn)
                if cn < c:
                    done = (c - cn) < 1e-7 * (1 + c) and np.max(np.abs(xn - x)) < 1e-5
                    x, r, J, c, lam = xn, rn, Jn, cn, max(lam * 0.4, 1e-6)
                    break
                lam *= 5.0
            else:
                break
            if done:
                break
        return unpack(x), c


def _posture_cfg(posture):
    """None / False = off; True / "adl" = POSTURE_ADL; a dict overrides its keys."""
    if not posture:
        return None
    return dict(POSTURE_ADL, **(posture if isinstance(posture, dict) else {}))


def _posture_eval(M, q):
    """(posture cost, terms, flags) of arm posture q on the planner's model (_lib/posture.py's table)."""
    from . import posture as PO
    M.set(q)
    terms = PO.posture_terms(None, None, M.side, kin=M.k, names=M.arm + [n for n in M.hn if "_thumb_" in n])
    return PO.cost_of(terms), terms, PO.flags_of(terms)


def _posture_path(M, QQ, T, names=None):
    """Per judged arm joint / elevation along a sampled path: the worst value past its zone and how long (s) it is out."""
    from . import posture as PO
    out, n = {}, len(QQ)
    dt = T / max(n - 1, 1)
    for q in QQ:
        _, terms, _ = _posture_eval(M, q)
        for nm, v in terms.items():
            if v["adl"] > 0 or v["stop"] > 0:
                o = out.setdefault(nm, {"worst_deg": v["deg"], "out_s": 0.0, "adl": 0.0, "stop": 0.0})
                o["out_s"] = round(o["out_s"] + dt, 2)
                if v["adl"] + v["stop"] > o["adl"] + o["stop"]:
                    o.update(worst_deg=v["deg"], adl=v["adl"], stop=v["stop"])
    return out


def _err(M, q, goal):
    M.set(q)
    p, R = M.wrist()
    return float(np.linalg.norm(p - goal.p)), float(np.linalg.norm(rotvec(R @ goal.R.T)))


def _seeds(M, prob, q_prev):
    """Arm seeds: the previous posture, the start, and elbow-out / elbow-in / reach-forward variants of them."""
    na = len(M.arm)
    ix = {j: M.arm.index(f"{M.side}_{j}") for j in ARM}
    out = [q_prev.copy()]
    if np.max(np.abs(q_prev - M.q0)) > 1e-6:
        out.append(np.concatenate([M.q0[:na], q_prev[na:]]))
    for dabd, drot, dflex, delb in ((0.45, -0.3, 0.3, 0.2), (-0.15, 0.4, 0.5, 0.0), (0.2, 0.0, 0.9, -0.5), (0.7, -0.6, 0.6, 0.3)):
        q = q_prev.copy()
        q[ix["shoulder_abd"]] += dabd
        q[ix["shoulder_rot"]] += drot
        q[ix["shoulder_flex"]] += dflex
        q[ix["elbow_flex"]] += delb
        q[:na] = np.clip(q[:na], prob.lo[:na], prob.hi[:na])
        out.append(q)
    return out


def _trunk_limit(trunk_limit):
    """TRUNK_LIMIT merged with a plan's override (deg of total lean per axis); the "reason" key is dropped."""
    return {k: float(v) for k, v in dict(TRUNK_LIMIT, **(trunk_limit or {})).items() if k != "reason"}


def _trunk_total(names, QQ, q0):
    """Peak total lean over a path, deg per axis: added vs the start (summed over the spine joints) and absolute."""
    out = {}
    for a in ("flex", "rot", "lat"):
        idx = [names.index(n) for n in TRUNK if n.endswith("_" + a) and n in names]
        if idx:
            d = np.degrees(QQ[:, idx].sum(1) - q0[idx].sum())
            out[a] = round(float(d[np.argmax(np.abs(d))]), 1)
            if a == "flex":
                out["flex_abs"] = round(float(np.degrees(np.abs(QQ[:, idx].sum(1)).max())), 1)
    return out


def _why(M, prob, q, goal, err_mm, kw, trunk_free, natural, trunk_limit):
    """The blockers active at the nearest feasible posture and what each costs (mm of residual removed if relaxed)."""
    na = len(M.arm)
    M.set(q)
    p, R = M.wrist()
    miss = goal.p - p
    why = {"miss_mm": np.round(1e3 * miss, 1).tolist(), "blockers": []}
    act = []
    for i, n in enumerate(M.arm):
        for bound, hard, tag in ((prob.lo[i], prob.hard_lo[i], "min"), (prob.hi[i], prob.hard_hi[i], "max")):
            if abs(q[i] - bound) < math.radians(0.8) or (tag == "min" and q[i] < bound) or (tag == "max" and q[i] > bound):
                kind = "limit" if abs(bound - hard) < 1e-6 else "limit margin / natural window"
                act.append((f"{kind} {n} {tag} ({math.degrees(bound):.0f} deg)", dict(relax_lim={n: math.radians(15.0)})))
    seen = set()
    for v, mar, a, b, key, _ in M.gaps(act=0.004):
        if v - M.req(key, mar, False) < 0.0035 and key not in seen:
            seen.add(key)
            act.append((f"keep-out {key} ({a} vs {b}, gap {1e3 * v:.1f} mm, required {1e3 * M.req(key, mar, False):.0f})",
                        dict(drop=(key,))))
    sw = np.linalg.norm(M.d.xpos[M.hand_b] - M.d.xpos[M.sh_b])
    ie = M.arm.index(f"{M.side}_elbow_flex")
    if q[ie] < math.radians(12.0):
        why["blockers"].append({"what": f"arm near full extension (elbow {math.degrees(q[ie]):.0f} deg, shoulder-wrist "
                                        f"{1e3 * sw:.0f} mm): the goal is beyond reach for this trunk", "gain_mm": None})
    for label, opt in act:
        P2 = _Problem(M, nt=prob.nt, natural=natural, trunk_limit=trunk_limit, limit_margin_deg=prob.limit_margin_deg, **opt)
        Q2, _ = P2.solve([q], [goal], iters=40, **kw)
        e2 = 1e3 * _err(M, Q2[0], goal)[0]
        why["blockers"].append({"what": label, "gain_mm": round(err_mm - e2, 1)})
    if not trunk_free:
        P2 = _Problem(M, nt=len(M.trunk), natural=natural, trunk_limit=trunk_limit, limit_margin_deg=prob.limit_margin_deg)
        Q2, _ = P2.solve([q], [goal], iters=50, **kw)
        e2 = 1e3 * _err(M, Q2[0], goal)[0]
        lean = np.degrees(Q2[0][na:] - M.q0[na:])
        why["blockers"].append({"what": "trunk fixed (a lean of " + ", ".join(
            f"{n} {v:+.0f}" for n, v in zip(M.trunk, lean) if abs(v) >= 1.0) + " deg would help)",
            "gain_mm": round(err_mm - e2, 1)})
    why["blockers"].sort(key=lambda b: -(b["gain_mm"] or 0.0))
    return why


class _Spline:
    """FH.JointPath's path: Catmull-Rom Hermite over the wrist-travel parameter, run on a minimum-jerk progress."""

    def __init__(self, M: Model, Q):
        self.Q = Q = np.array(Q, float)
        wp = []
        for q in Q:
            M.set(q)
            wp.append(M.wrist()[0])
        seg = np.array([np.linalg.norm(wp[i + 1] - wp[i]) + 0.02 * np.linalg.norm(Q[i + 1] - Q[i]) for i in range(len(Q) - 1)])
        self.S = np.concatenate([[0.0], np.cumsum(seg) / max(seg.sum(), 1e-9)])
        self.Mt = np.zeros_like(Q)
        for i in range(1, len(Q) - 1):
            self.Mt[i] = (Q[i + 1] - Q[i - 1]) / max(self.S[i + 1] - self.S[i - 1], 1e-9)

    def at(self, s_):
        S, Q, Mt = self.S, self.Q, self.Mt
        i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, len(S) - 2))
        h = S[i + 1] - S[i]
        t = float(np.clip((s_ - S[i]) / max(h, 1e-9), 0.0, 1.0))
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * Q[i] + h10 * h * Mt[i] + h01 * Q[i + 1] + h11 * h * Mt[i + 1]


def _sample(M, Q, T, n=81, near=0.08, goal_idx=(), drop=(), extra=0.0):
    """Sample the commanded spline on the minimum-jerk clock: clearances, hand path, trunk rate, joint rates."""
    sp = _Spline(M, Q)
    ts = np.linspace(0.0, T, n)
    P, Rr, QQ, viol, least, away = [], [], [], [], {}, 0.06
    M.set(Q[0])
    p_start = M.wrist()[0]
    ends = []
    for gi in goal_idx:
        M.set(Q[gi])
        ends.append(M.wrist()[0])
    for t in ts:
        q = sp.at(float(minjerk(t / T)))
        M.set(q)
        p = M.wrist()[0]
        P.append(p), Rr.append(M.trunk_rel()), QQ.append(q)
        relax = True
        in_start = np.linalg.norm(p - p_start) < near
        at_goal = any(np.linalg.norm(p - e) < 0.03 for e in ends)
        for v, mar, a, b, key, _ in M.gaps(act=0.06):
            if key not in least or v < least[key][0]:
                least[key] = (v, a, b, float(t / T))
            if not in_start:
                away = min(away, v)
            if key in drop:
                continue
            need = M.req(key, mar, relax) - (0.0025 if at_goal else 0.001) + extra
            if v < need:
                viol.append((float(need - v), key, a, b, float(t), float(minjerk(t / T))))
    P, QQ = np.array(P), np.array(QQ)
    dt = ts[1] - ts[0]
    sp_h = np.linalg.norm(np.diff(P, axis=0), axis=1) / dt
    tr = np.array([np.linalg.norm(rotvec(Rr[i + 1] @ Rr[i].T)) for i in range(n - 1)]) / dt
    jr = np.abs(np.diff(QQ, axis=0)) / dt
    return {"P": P, "speed": sp_h, "trunk_dps": np.degrees(tr), "joint_dps": np.degrees(jr), "viol": viol, "least": least, "away": away,
            "S": sp.S, "QQ": QQ, "ts": ts}


def _rrt(M, qa, qb, prob, *, max_nodes=1500, step=0.18, seed=0, drop=(), buf=0.004):
    """RRT-Connect on the arm joints between two postures (trunk as in qa .. qb, blended); returns a list of q or None."""
    rng = np.random.default_rng(seed)
    na = len(M.arm)
    lo, hi = prob.lo[:na], prob.hi[:na]

    def full(x, u):
        return np.concatenate([x, qa[na:] + u * (qb[na:] - qa[na:])])

    roots = []
    for qr in (qa, qb):
        sl = M.clearance(qr, relax=True, drop=drop)[0]
        roots.append((M.wrist()[0], sl))

    def free(x, u):
        sl = M.clearance(full(x, u), relax=True, drop=drop)[0]
        p = M.wrist()[0]
        need = buf
        for pr, sr in roots:
            if np.linalg.norm(p - pr) < 0.08:
                need = min(need, sr - 0.001)
        return sl > need

    def edge(x0, x1, u0, u1):
        n = max(2, int(np.ceil(np.max(np.abs(x1 - x0)) / 0.06)))
        return all(free(x0 + (x1 - x0) * k / n, u0 + (u1 - u0) * k / n) for k in range(1, n + 1))

    Ta, Tb = [(qa[:na].copy(), -1, 0.0)], [(qb[:na].copy(), -1, 1.0)]

    def extend(Tr, x, u_t):
        d = np.array([np.linalg.norm(n[0] - x) for n in Tr])
        i = int(np.argmin(d))
        x0, u0 = Tr[i][0], Tr[i][2]
        v = x - x0
        L = np.linalg.norm(v)
        if L < 1e-9:
            return i, True
        xn = x0 + v * min(1.0, step / L)
        un = u0 + (u_t - u0) * min(1.0, step / L)
        if edge(x0, xn, u0, un):
            Tr.append((xn, i, un))
            return len(Tr) - 1, L <= step
        return None, False

    def trace(Tr, i):
        out = []
        while i >= 0:
            out.append((Tr[i][0], Tr[i][2]))
            i = Tr[i][1]
        return out

    A, B, swapped = Ta, Tb, False
    while len(Ta) + len(Tb) < max_nodes:
        u = rng.uniform()
        base = qa[:na] + u * (qb[:na] - qa[:na])
        x = np.clip(base + rng.normal(0.0, 0.45, na) * (rng.uniform() < 0.8) + (rng.uniform(lo, hi) - base) * (rng.uniform() < 0.1), lo, hi)
        ia, _ = extend(A, x, u)
        if ia is not None:
            xt, ut = A[ia][0], A[ia][2]
            while True:
                ib, reached = extend(B, xt, ut)
                if ib is None:
                    break
                if reached:
                    pa_, pb_ = trace(A, ia)[::-1], trace(B, ib)
                    path = pa_ + pb_
                    if swapped:
                        path = path[::-1]
                    # shortcut
                    for _ in range(80):
                        if len(path) <= 2:
                            break
                        i, j = sorted(rng.choice(len(path), 2, replace=False))
                        if j - i >= 2 and edge(path[i][0], path[j][0], path[i][1], path[j][1]):
                            path = path[: i + 1] + path[j:]
                    return [full(x_, u_) for x_, u_ in path]
        A, B, swapped = B, A, not swapped
    return None


def _peaks(v, prom=0.10):
    """Number of speed peaks whose prominence exceeds prom x the top speed (1 = one bell)."""
    v = np.asarray(v, float)
    top, n = float(v.max()), 0
    for i in range(1, len(v) - 1):
        if v[i] > v[i - 1] and v[i] >= v[i + 1]:
            l = i
            while l > 0 and v[l - 1] <= v[i]:
                l -= 1
            r = i
            while r < len(v) - 1 and v[r + 1] <= v[i]:
                r += 1
            base = max(v[l:i].min() if i > l else v[i], v[i + 1:r + 1].min() if r > i else v[i])
            if l == 0 and r == len(v) - 1:
                base = 0.0
            if v[i] - base > prom * top:
                n += 1
    return n


def _resample(M, path, n):
    """n interior knots equally spaced in joint distance along a piecewise-linear joint path."""
    path = np.array(path)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for k in range(1, n + 1):
        x = s[-1] * k / (n + 1)
        i = int(np.clip(np.searchsorted(s, x, side="right") - 1, 0, len(seg) - 1))
        u = (x - s[i]) / max(seg[i], 1e-9)
        out.append(path[i] + u * (path[i + 1] - path[i]))
    return out


def _herm(S, Q, Mt, s_):
    i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, len(S) - 2))
    h = S[i + 1] - S[i]
    t = float(np.clip((s_ - S[i]) / max(h, 1e-9), 0.0, 1.0))
    h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
    h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * Q[i] + h10 * h * Mt[i] + h01 * Q[i + 1] + h11 * h * Mt[i + 1]


def _idle_arm(ctx, M, Qs_all, T, *, mode="auto", ignore=(), q_base=None, lift_m=0.012, n=61, follow=None):
    """The IDLE arm (the other side) while the trunk moves. Its joints are held, so a lean carries it into the
    thighs / belly (soda_pour: the idle forearm on the lap stopped a 13 deg lean, 50 N). Checks it on the spline the
    planning arm runs; mode "auto"/"plan": when it would come closer than at the start (its own margins), re-solve it
    per knot so its wrist stays where it rests (lifted lift_m off the support) with the same clearance terms.
    Returns (report, {joint: [value per knot of Qs_all[1:]]} or None)."""
    na, nb = len(M.arm), M.nb
    trq = np.array([q[na:nb] for q in Qs_all])
    if follow is None and np.max(np.abs(trq - trq[0])) < 2e-3:
        return {"moved": False}, None
    other = "L" if M.side == "R" else "R"
    if follow is not None:                                        # two-hand carry: the follower holds `follow` too
        Mo = Model(ctx, other, ignore=ignore, q_base=q_base, held=follow.get("held"), held_other=True,
                   allow=follow.get("allow", ()))
    else:
        Mo = Model(ctx, other, ignore=ignore, q_base=q_base)
    M._hlast = None                                               # the shared private model was reset by Mo
    nao = len(Mo.arm)
    held_keys = tuple(k_ for k_ in ("hand-objects", "fing-objects", "held-objects") if Mo.relax.get(k_, 9.0) < 0.002)
    sp = _Spline(M, Qs_all)

    def qo_of(arm, k):
        return np.concatenate([arm, trq[k]])

    def scan(Qo):
        """(worst slack m, (key, a, b, t), {key: least gap}) of the idle arm along the commanded spline."""
        Q2 = np.array([q[:nao] for q in Qo])
        Mt = np.zeros_like(Q2)
        for i in range(1, len(Q2) - 1):
            Mt[i] = (Q2[i + 1] - Q2[i - 1]) / max(sp.S[i + 1] - sp.S[i - 1], 1e-9)
        worst, least = (9.0, None), {}
        for t in np.linspace(0.0, T, n):
            s_ = float(minjerk(t / T))
            q = sp.at(s_)
            M.set(q)
            Mo.set(np.concatenate([_herm(sp.S, Q2, Mt, s_), q[na:nb]]))
            for v, mar, a, b, key, _ in Mo.gaps(act=0.04):
                if key in held_keys:                              # the idle hand holds / rests on an object
                    continue
                least[key] = min(least.get(key, 9.0), v)        # vs the moving arm: no touch (0.5 mm); the full
                need = 0.0005 if key.endswith("other_arm") else Mo.req(key, mar, True) - 0.001   # margin is the planning arm's
                sl = v - need
                if sl < worst[0]:
                    worst = (sl, (key, a, b, round(float(t), 2)))
        M._hlast = None
        return worst, least

    Q0 = [qo_of(Mo.q0[:nao], k) for k in range(len(Qs_all))]
    if follow is None:
        w0, l0 = scan(Q0)
        rep = {"moved": True, "side": other, "skipped": list(held_keys), "held_worst_mm": round(1e3 * w0[0], 1), "held_pair": w0[1],
               "held_least_mm": {k: round(1e3 * v, 1) for k, v in sorted(l0.items())}}
        if w0[0] >= 0 or mode == "check":
            rep["ok"] = bool(w0[0] >= 0)
            return rep, None
    else:
        rep = {"moved": True, "side": other, "mode": "follow", "skipped": list(held_keys)}
    # plan: wrist held where it rests (lifted), arm re-solved per knot against trunk / legs / furniture, then smoothed
    Mo.set(Mo.q0)
    pw, Rw = Mo.wrist()
    goal = Pose(pw + np.array([0.0, 0.0, lift_m]), Rw)
    if follow is not None:                                        # follower wrist = lead wrist motion x (lead0^-1 follower0)
        M.set(Qs_all[0]); pl0, Rl0 = M.wrist()
        prel, Rrel = Rl0.T @ (pw - pl0), Rl0.T @ Rw
        gk = []
        for q in Qs_all:
            M.set(q); pl, Rl = M.wrist()
            gk.append(Pose(pl + Rl @ prel, Rl @ Rrel))
    else:
        gk = [goal] * len(Qs_all)
    prob = _Problem(Mo, nt=0, drop=held_keys)                     # per knot: the planning arm is at that knot
    oth = ("up-other_arm", "fa-other_arm", "hand-other_arm", "fing-other_arm")
    Qo, prev = [Q0[0]], Mo.q0[:nao].copy()
    for k in range(1, len(Qs_all)):
        M.set(Qs_all[k])
        best = None
        for s in [prev] + [x[:nao] for x in _seeds(Mo, prob, qo_of(prev, k))[1:3]]:
            Qs_, c = prob.solve([qo_of(s, k)], [gk[k]], iters=60, per_knot=[dict(relax=True)], wpos=300.0, wrot=40.0, buf=0.006)
            if best is None or c < best[1]:
                best = (Qs_[0], c)
        Qo.append(best[0])
        prev = best[0][:nao].copy()
    if len(Qo) > 2:                                               # one smoothing pass over the inner knots
        prob.drop = oth + held_keys                               # (the planning arm is not at each knot here)
        per = [dict(relax=True, w_cont=3.0, q_ref=q.copy()) for q in Qo[1:]]
        Qm, _ = prob.solve(Qo[1:], gk[1:], iters=30, smooth=15.0, ends=(Qo[0], Qo[-1]), fixed=(len(Qo) - 2,),
                           per_knot=per, wpos=300.0, wrot=40.0, buf=0.003)
        Qo = [Qo[0]] + [q for q in Qm]
    w1, l1 = scan(Qo)
    if follow is not None:                                        # how rigid the two-hand hold stays between knots
        sp2, Q2 = _Spline(M, Qs_all), np.array([q[:nao] for q in Qo])
        Mt2 = np.zeros_like(Q2)
        for i in range(1, len(Q2) - 1):
            Mt2[i] = (Q2[i + 1] - Q2[i - 1]) / max(sp2.S[i + 1] - sp2.S[i - 1], 1e-9)
        dev = [0.0, 0.0]
        for s_ in np.linspace(0.0, 1.0, n):
            q = sp2.at(float(s_)); M.set(q); pl, Rl = M.wrist()
            Mo.set(np.concatenate([_herm(sp2.S, Q2, Mt2, float(s_)), q[na:nb]])); pf, Rf = Mo.wrist()
            dev[0] = max(dev[0], float(np.linalg.norm(pf - (pl + Rl @ prel))))
            dev[1] = max(dev[1], float(np.degrees(np.linalg.norm(rotvec(Rf @ (Rl @ Rrel).T)))))
        rep["rigid_dev_mm_deg"] = (round(1e3 * dev[0], 1), round(dev[1], 1))
        rep["knot_err_mm"] = round(1e3 * max(float(np.linalg.norm(fk_p - g.p)) for fk_p, g in
                                             zip([(Mo.set(q), Mo.wrist()[0])[1] for q in Qo], gk)), 1)
    Mo.set(Qo[-1])
    rep.update(ok=bool(w1[0] >= 0), planned=True, worst_mm=round(1e3 * w1[0], 1), pair=w1[1],
               least_mm={k: round(1e3 * v, 1) for k, v in sorted(l1.items())},
               wrist_moved_mm=round(1e3 * float(np.linalg.norm(Mo.wrist()[0] - pw)), 1),
               joint_range_deg={j.split("_", 1)[1]: round(float(np.degrees(np.ptp([q[i] for q in Qo]))), 1)
                                for i, j in enumerate(Mo.arm) if np.ptp([q[i] for q in Qo]) > math.radians(1.0)})
    M._hlast = None
    return rep, {j: [float(q[i]) for q in Qo[1:]] for i, j in enumerate(Mo.arm)}


def plan_path(ctx, side, goals, *, hand_q=None, held=None, allow=(), ignore=(), keepouts="auto", margin=None,
              trunk="fixed", trunk_limit=None, natural=None, w_post=None, q_nom=None, T=None, v_peak=0.9,
              trunk_rate_dps=40.0, joint_rate_dps=220.0, knot_m=0.07, tol_mm=TOL_MM, tol_deg=TOL_DEG, q_start=None,
              q_base=None, held_other=False, rrt=True, arc=True, seed=0, why=True, line_w=220.0, via_blend_m=0.0, limit_margin_deg=3.0,
              idle="auto", idle_lift_m=0.012, carry_with=False, verbose=False, posture=None, goals_only=False) -> Result:
    """A blended joint path of `side`'s arm from its commanded posture through the wrist `goals` (kin.Pose list).

    hand_q: the hand posture carried along (it shapes the collision check and is copied into the knots).
    held: object body name(s) rigidly carried by this hand (pose relative to the hand as measured now).
    allow: body / geom names the HAND and the held object may touch (the target, the support under the held object).
    ignore: obstacle body / geom names left out altogether. keepouts="auto": trunk, legs, other arm, furniture welded
    to the world and (movable) objects where obs has them; None: no collision terms. margin: {up, fa, hand, held: m}.
    trunk: "fixed" (the commanded trunk), "search" (one small lean for all goals, only when needed), or a
    {trunk joint: rad} posture to move to. T: duration (None = the shortest that keeps the hand under v_peak m/s, the
    trunk under trunk_rate_dps and every joint under joint_rate_dps). q_start: {joint: rad} start override.
    carry_with=True: a two-hand carry of `held`; the other arm is no obstacle while this one is planned, then
    solved per knot so its wrist keeps its commanded pose relative to this wrist (report["idle"], mode "follow":
    rigid_dev_mm_deg between knots, knot_err_mm); its joints are merged into the knots (one JointPath, both arms).
    limit_margin_deg: every arm joint stays this far from its stops (0 = may sit on them). natural: clavicle window.
    via_blend_m > 0: an intermediate goal is a via point the hand may pass within that distance (no speed dip there).
    idle: when the trunk moves, the OTHER arm (joints held, so the lean carries it) is checked on the same spline;
    "auto" (default; "check" when held_other) / "plan": if it would close on the thighs / belly / furniture it is
    re-solved per knot (wrist kept where it rests, idle_lift_m up) and its joints are merged into the knots
    (one JointPath runs both arms); "check": report only (report["idle"]); None: off.
    posture (opt-in): "adl" / True / {POSTURE_ADL keys}: goals, path knots, arcs and the RRT smoothing keep the
    elbow / forearm / wrist inside the ADL table (_lib/posture.py, minus margin_deg) and the upper arm under elev_deg by
    one-sided LM hinges; goal candidates are also ranked by posture_cost (x w_cost); report goals[i]["posture"] (cost +
    flags) and report["posture_path"] (per item out of its zone on the sampled spline: worst deg, seconds out).
    goals_only=True: return after the goal solve (knots = goal postures, T = 0, no path): a cheap natural IK.
    Returns Result(ok, knots, T, report, goals_q); knots go to FH.JointPath(side, knots, T)."""
    M = Model(ctx, side, held=held, allow=allow, ignore=ignore, margin=margin, hand_q=hand_q,
              objects=keepouts is not None, q_base=q_base, held_other=held_other or bool(carry_with),
              other_moves=bool(carry_with))
    if keepouts is None:
        M.pa = M.pb = np.zeros(0, int)
    na, nT = len(M.arm), len(M.trunk)
    if q_start:
        for n, v in q_start.items():
            if n in M.names + M.hn:
                M.q0[(M.names + M.hn).index(n)] = float(v)
        M.rebase(M.q0)
    goals = [g if isinstance(g, Pose) else Pose(np.asarray(g[0], float), np.asarray(g[1], float)) for g in goals]
    G = len(goals)
    nb = M.nb
    hq_list = hand_q if isinstance(hand_q, (list, tuple)) else [hand_q] * G
    H = [np.array([float((hq or {}).get(n, M.h0[i])) for i, n in enumerate(M.hn)]) for hq in hq_list]
    q_tr = M.q0.copy()
    q_trs = None                                                   # trunk=[{joint: rad} | None per goal]: a lean per goal
    if isinstance(trunk, (list, tuple)):                           # (the trunk rides the blend between goals)
        q_trs, cur = [], M.q0.copy()
        for d in trunk:
            cur = cur.copy()
            for n, v in (d or {}).items():
                cur[M.names.index(n)] = float(v)
            q_trs.append(cur)
        trunk = dict(zip(M.trunk, q_trs[-1][na:nb]))
    lean_given = isinstance(trunk, dict)
    if lean_given:
        for n, v in trunk.items():
            q_tr[M.names.index(n)] = float(v)
    nom = M.q0.copy() if q_nom is None else np.array([q_nom.get(n, M.q0[i]) for i, n in enumerate(M.names)])
    kwp = dict(natural=natural, w_post=w_post, q_nom=nom, trunk_limit=trunk_limit, limit_margin_deg=limit_margin_deg,
               posture=posture)
    prob = _Problem(M, nt=0, **kwp)

    def solve_goals(q_trunk):
        """Per goal: candidate postures [(q, err m, rot rad, clearance slack m, cost)] with the trunk fixed."""
        cands, prev = [], [np.concatenate([M.q0[:na], q_trunk[na:]])]
        for gi_, g in enumerate(goals):
            if q_trs is not None:
                q_trunk = q_trs[gi_]
            cs = []
            for pq in prev[:2]:
                for s in _seeds(M, prob, pq):
                    s = np.concatenate([s[:na], q_trunk[na:nb], H[gi_]])
                    Qs, _ = prob.solve([s], [g], iters=60)
                    q = Qs[0]
                    if any(np.max(np.abs(q - c[0])) < 0.03 for c in cs):
                        continue
                    e, er = _err(M, q, g)
                    slack = M.clearance(q)[0]
                    post = float(np.sum((prob.wn[:na] * (q[:na] - nom[:na])) ** 2))
                    lim = float(np.min(np.minimum(q[:na] - prob.hard_lo[:na], prob.hard_hi[:na] - q[:na])))
                    cost = 1e3 * max(0.0, 1e3 * e - tol_mm) + 1e3 * max(0.0, -slack - 0.001) * 1e3 + post \
                        + 30.0 * max(0.0, math.radians(8.0) - lim) + 200.0 * max(0.0, math.degrees(er) - tol_deg)
                    if prob.posture:                                 # the natural candidate wins a near tie
                        cost += prob.posture["w_cost"] * _posture_eval(M, q)[0]
                    cs.append((q, e, er, slack, cost))
            cs.sort(key=lambda c: c[4])
            cands.append(cs[:5])
            prev = [c[0] for c in cs[:2]]
        # Viterbi: node cost + joint travel between consecutive goals (posture continuity)
        best = [[(c[4] + 0.6 * float(np.linalg.norm(c[0][:na] - M.q0[:na])) ** 2, -1) for c in cands[0]]]
        for gi in range(1, G):
            row = []
            for c in cands[gi]:
                opts = [(best[gi - 1][j][0] + c[4] + 2.0 * float(np.linalg.norm(c[0][:na] - p[0][:na])) ** 2, j)
                        for j, p in enumerate(cands[gi - 1])]
                row.append(min(opts))
            best.append(row)
        j = int(np.argmin([b[0] for b in best[-1]]))
        pick = []
        for gi in range(G - 1, -1, -1):
            pick.append(cands[gi][j])
            j = best[gi][j][1]
        return pick[::-1]

    def bad(pick):
        return [i for i, c in enumerate(pick) if 1e3 * c[1] > tol_mm or math.degrees(c[2]) > tol_deg or c[3] < -0.0015]

    pick = solve_goals(q_tr)
    trunk_used = lean_given
    if bad(pick) and trunk == "search":
        probT = _Problem(M, nt=nT, **kwp)
        Qs, _ = probT.solve([c[0] for c in pick], goals, iters=80)
        q_tr2 = Qs[0].copy()
        pick2 = solve_goals(q_tr2)
        if len(bad(pick2)) < len(bad(pick)) or sum(c[1] for c in pick2) < sum(c[1] for c in pick) - 1e-4:
            pick, q_tr, trunk_used = pick2, q_tr2, True
    Qg = [c[0] for c in pick]
    rep = {"side": side, "goals": [], "trunk_lean_deg": {n: round(math.degrees(q_tr[na + i] - M.q0[na + i]), 1)
                                                         for i, n in enumerate(M.trunk) if abs(q_tr[na + i] - M.q0[na + i]) > 2e-3}}
    infeasible = bad(pick)
    for gi, (q, e, er, slack, _) in enumerate(pick):
        M.set(q)
        lim = np.degrees(np.minimum(q[:na] - prob.hard_lo[:na], prob.hard_hi[:na] - q[:na]))
        w = M.clearance(q)[1]
        row = {"i": gi, "ok": gi not in infeasible, "err_mm": round(1e3 * e, 2), "rot_deg": round(math.degrees(er), 2),
               "slack_mm": round(1e3 * min(slack, 0.05), 1), "tight_pair": (w[0], w[1], w[2], round(1e3 * w[3], 1)) if w else None,
               "limit_margin_deg": round(float(lim.min()), 1), "limit_joint": M.arm[int(np.argmin(lim))],
               "q_deg": {n.split("_", 1)[1]: round(math.degrees(v), 1) for n, v in zip(M.arm, q[:na])}}
        if gi in infeasible and why:
            row["why"] = _why(M, prob, q, goals[gi], 1e3 * e, {}, trunk_used and trunk == "search", natural, trunk_limit)
        if prob.posture:
            pc_, _, pf_ = _posture_eval(M, q)
            row["posture"] = {"cost": round(pc_, 2), "flags": pf_}
        rep["goals"].append(row)
    if goals_only:                                                 # the natural IK alone, no path
        names_ = M.arm + (M.trunk if (trunk_used or lean_given) else [])
        gq = [dict({n: float(q[M.names.index(n)]) for n in names_}, **{n: float(v) for n, v in zip(M.hn, q[nb:])}) for q in Qg]
        rep["feasible"] = not infeasible
        M.k.sync(ctx.obs["mj_qpos"])
        return Result(not infeasible, gq, 0.0, rep, gq)
    # ---- the path: straight hand line between goals, optimised knots, checked on the commanded spline ----
    Qs_all, goal_idx, notes = [M.q0.copy()], [], []
    q_prev = M.q0.copy()
    for gi, qg in enumerate(Qg):
        M.set(q_prev)
        p0, R0 = M.wrist()
        M.set(qg)
        p1, R1 = M.wrist()
        dist = float(np.linalg.norm(p1 - p0))
        n_mid = int(np.clip(round(max(dist / knot_m, np.max(np.abs(qg - q_prev)) / 0.35)) - 1, 1, 7))
        u_line = (p1 - p0) / max(dist, 1e-9)

        def refine(mid, lw, iters=40):
            n = len(mid)
            us = [(k + 1) / (n + 1) for k in range(n)]
            for k in range(n):                                       # the trunk rides the blend
                mid[k][na:] = q_prev[na:] + us[k] * (qg[na:] - q_prev[na:])
            tg = [Pose(p0 + u * (p1 - p0), _slerp(R0, R1, u)) for u in us]
            per = []
            for k in range(n):
                M.set(mid[k])
                near0 = np.linalg.norm(M.wrist()[0] - p0) < 0.08
                per.append(dict(relax=True))
            Qm, _ = prob.solve(mid, tg, iters=iters, smooth=25.0, ends=(q_prev, qg), wpos=lw, wrot=12.0,
                               line=(u_line, 0.25), per_knot=per, buf=0.004)
            return [q for q in Qm]

        def refine_arc(c_off, n, lw, iters=50, a=0.5):
            """Knots on ONE smooth arc: a quadratic Bezier p0 -> p1 with its control point at p0 + a (p1 - p0) + c_off,
            or (a=None, c_off = (c1, c2)) a cubic "up and over" one."""
            us = [(k + 1) / (n + 1) for k in range(n)]
            if a is None:
                c1, c2 = p0 + c_off[0], p1 + c_off[1]
                bz = lambda u: (1 - u) ** 3 * p0 + 3 * u * (1 - u) ** 2 * c1 + 3 * u ** 2 * (1 - u) * c2 + u ** 3 * p1
                dz = lambda u: 3 * (1 - u) ** 2 * (c1 - p0) + 6 * u * (1 - u) * (c2 - c1) + 3 * u ** 2 * (p1 - c2)
            else:
                cp = p0 + a * (p1 - p0) + c_off
                bz = lambda u: (1 - u) ** 2 * p0 + 2 * u * (1 - u) * cp + u ** 2 * p1
                dz = lambda u: 2 * (1 - u) * (cp - p0) + 2 * u * (p1 - cp)
            mid = [q_prev + u * (qg - q_prev) for u in us]
            for k in range(n):
                mid[k][na:] = q_prev[na:] + us[k] * (qg[na:] - q_prev[na:])
            tg, per = [], []
            for u in us:
                tn = dz(u)
                tg.append(Pose(bz(u), _slerp(R0, R1, u)))
                per.append(dict(relax=True, line=(tn / max(np.linalg.norm(tn), 1e-9), 0.25)))
            qk = q_prev.copy()                                       # follow the arc knot by knot (warm start), so the
            for k in range(n):                                       # hand starts out ABOVE what it must clear
                qk = np.concatenate([qk[:na], mid[k][na:]])
                Qk, _ = prob.solve([qk], [tg[k]], iters=30, per_knot=[dict(relax=True)], wrot=12.0, buf=0.004)
                qk = mid[k] = Qk[0]
            Qm, _ = prob.solve(mid, tg, iters=iters, smooth=25.0, ends=(q_prev, qg), wpos=lw, wrot=12.0, per_knot=per, buf=0.004)
            return [q for q in Qm]

        def arcs():
            """The least-curved single arc that clears (lift first: raised mid, then sideways), before any RRT."""
            z = np.array([0.0, 0.0, 1.0])
            vu = z - (z @ u_line) * u_line
            vu = vu / max(np.linalg.norm(vu), 1e-9)
            vl = np.cross(u_line, vu)
            cands = [(h, vu, 0.5) for h in (0.06, 0.10, 0.15, 0.20, 0.26)]          # raised mid
            cands += [(h, z, 0.15) for h in (0.08, 0.14, 0.20, 0.28)]                  # lift first, then reach
            cands += [(h, (vu + sg * vl) / math.sqrt(2.0), 0.5) for h in (0.12, 0.22) for sg in (1.0, -1.0)]
            cands += [(h, sg * vl, 0.5) for h in (0.12, 0.22) for sg in (1.0, -1.0)]
            cands += [(h, (h * z, 0.4 * h * z), None) for h in (0.12, 0.18, 0.24)]   # cubic: straight up, over, down
            cands.sort(key=lambda c: c[0])
            fails.clear()
            n = int(np.clip(n_mid + 2, 4, 9))
            for h, v, a_ in cands:
                mid_a = refine_arc(v if a_ is None else h * v, n, line_w, a=a_)
                sm_a = _sample(M, [q_prev] + mid_a + [qg], 1.0, n=81, goal_idx=(len(mid_a) + 1,), extra=0.001)
                if sm_a["viol"] and max(x[0] for x in sm_a["viol"]) < 0.012:       # nearly clear: let the knots give
                    mid_a = refine_free(mid_a)                                       # way locally (kept near the arc)
                    sm_a = _sample(M, [q_prev] + mid_a + [qg], 1.0, n=81, goal_idx=(len(mid_a) + 1,), extra=0.001)
                if not sm_a["viol"] and _peaks(sm_a["speed"]) <= 1:         # clear AND one bell-shaped speed peak
                    return mid_a, h
                if not sm_a["viol"]:
                    fails.append(f"{100 * h:.0f}cm: clear but {_peaks(sm_a["speed"])} speed peaks")
                    continue
                w = max(sm_a["viol"], key=lambda v: v[0])
                fails.append(f"{100 * h:.0f}cm{'cubic' if a_ is None else 'lift' if a_ < 0.5 else 'up' if v @ vu > 0.5 else 'side'}:{w[1]} {w[2]}/{w[3]} {1e3 * w[0]:.0f}mm@s{w[5]:.2f}")
            return None, None

        def refine_free(mid, iters=40):
            n = len(mid)
            for k in range(n):
                mid[k][na:] = q_prev[na:] + (k + 1) / (n + 1) * (qg[na:] - q_prev[na:])
            per = []
            for k in range(n):
                M.set(mid[k])
                per.append(dict(relax=True, w_cont=2.0, q_ref=mid[k].copy()))
            Qm, _ = prob.solve(mid, [None] * n, iters=iters, smooth=25.0, ends=(q_prev, qg), per_knot=per, buf=0.006)
            return [q for q in Qm]

        def insert(mid, sm):
            sp = _Spline(M, [q_prev] + mid + [qg])
            worst = max(sm["viol"], key=lambda v: v[0])
            ins = int(np.clip(np.searchsorted(sp.S, worst[5], side="right") - 1, 0, len(mid)))
            return mid[:ins] + [sp.at(worst[5])] + mid[ins:]

        mid = refine([q_prev + (k + 1) / (n_mid + 1) * (qg - q_prev) for k in range(n_mid)], line_w)
        seg_ok, mode, tried_arc = False, "line", False
        fails = []
        for attempt in range(10):
            sm = _sample(M, [q_prev] + mid + [qg], 1.0, n=81, goal_idx=(len(mid) + 1,), extra=0.001)
            if not sm["viol"]:
                seg_ok = True
                break
            if mode == "line" and attempt < 2:                       # more knots where the spline cuts the margin
                mid = refine(insert(mid, sm), line_w)
            elif mode == "line" and attempt == 2:                    # let the hand leave the line
                mid = refine(mid, 0.25 * line_w, iters=60)
            elif mode == "line" and arc and not tried_arc:
                tried_arc = True
                mid_a, h = arcs()
                if mid_a is None:
                    notes.append(f"segment {gi}: arcs blocked: " + "; ".join(fails[:9]))
                if mid_a is not None:
                    mid = mid_a
                    notes.append(f"segment {gi}: straight hand line blocked; one arc, control point offset {100 * h:.0f} cm"
                                 + (f" (smaller arcs blocked: {'; '.join(fails[:4])})" if fails else ""))
                    seg_ok = True
                    break
            elif mode == "line":
                if not rrt:
                    break
                path = _rrt(M, q_prev, qg, prob, seed=seed)
                if path is None:
                    notes.append(f"segment {gi}: RRT-Connect found no path")
                    break
                notes.append(f"segment {gi}: straight hand line blocked; RRT-Connect path ({len(path)} nodes) smoothed")
                mode = "free"
                mid = refine_free(_resample(M, path, int(np.clip(len(path) * 2, 6, 10))))
            elif len(mid) < 14:
                mid = refine_free(insert(mid, sm))
            else:
                break
        if not seg_ok:
            sm = _sample(M, [q_prev] + mid + [qg], 1.0, n=81, goal_idx=(len(mid) + 1,), extra=0.001)
            seg_ok = not sm["viol"]
            if not seg_ok:
                w = max(sm["viol"], key=lambda v: v[0])
                notes.append(f"segment {gi}: path cuts {w[1]} ({w[2]} vs {w[3]}) by {1e3 * w[0]:.1f} mm at s={w[5]:.2f}")
        Qs_all += mid + [qg]
        goal_idx.append(len(Qs_all) - 1)
        q_prev = qg
    # ---- via goals: round the corner by dropping the via knot when the hand still passes within via_blend_m ----
    if via_blend_m > 0:
        for gk in range(len(goal_idx) - 2, -1, -1):
            i = goal_idx[gk]
            Q2 = Qs_all[:i] + Qs_all[i + 1:]
            gi2 = [j if j < i else j - 1 for j in goal_idx if j != i]
            s2 = _sample(M, Q2, 1.0, n=81, goal_idx=gi2)
            M.set(Qs_all[i])
            miss = float(np.min(np.linalg.norm(s2["P"] - M.wrist()[0], axis=1)))
            if not s2["viol"] and miss <= via_blend_m:
                Qs_all, goal_idx = Q2, gi2
                notes.append(f"via goal {gk}: corner rounded, the hand passes {1e3 * miss:.0f} mm from it")
    # ---- timing + report on the whole commanded spline ----
    Tt = 1.0 if T is None else float(T)
    sm = _sample(M, Qs_all, Tt, n=121, goal_idx=goal_idx)
    scale = max(sm["speed"].max() / v_peak, sm["trunk_dps"].max() / trunk_rate_dps, sm["joint_dps"].max() / joint_rate_dps)
    T_min = Tt * float(scale)
    if T is None:
        Tt = max(0.5, math.ceil(T_min * 1.05 * 20) / 20.0)
        sm = _sample(M, Qs_all, Tt, n=121, goal_idx=goal_idx)
    P, spd = sm["P"], sm["speed"]
    idle_rep, idle_q = None, None
    if carry_with:                                                 # the other hand holds `held` too: solved per knot
        idle_rep, idle_q = _idle_arm(ctx, M, Qs_all, Tt, mode="plan", ignore=ignore, q_base=q_base,
                                     follow={"held": held, "allow": allow})
    elif idle and (trunk_used or lean_given):
        idle_rep, idle_q = _idle_arm(ctx, M, Qs_all, Tt, mode="check" if (idle == "check" or (held_other and idle == "auto")) else "plan",
                                     ignore=ignore, q_base=q_base, lift_m=idle_lift_m)
    wps = [P[0]] + [g.p if i not in infeasible else None for i, g in enumerate(goals)]
    for i in infeasible:
        M.set(Qg[i])
        wps[i + 1] = M.wrist()[0]
    straight = sum(np.linalg.norm(wps[i + 1] - wps[i]) for i in range(len(wps) - 1))
    length = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    dev = 0.0
    for p in P:
        dev = max(dev, min(np.linalg.norm((p - wps[i]) - np.clip((p - wps[i]) @ (wps[i + 1] - wps[i]) / max(np.sum((wps[i + 1] - wps[i]) ** 2), 1e-12), 0, 1) * (wps[i + 1] - wps[i])) for i in range(len(wps) - 1)))
    pk = _peaks(spd)
    dP = np.diff(P, axis=0)
    dP = dP[np.linalg.norm(dP, axis=1) > 5e-4]
    tn = dP / np.linalg.norm(dP, axis=1)[:, None]
    turn = float(np.degrees(np.sum(np.arccos(np.clip(np.sum(tn[1:] * tn[:-1], axis=1), -1.0, 1.0))))) if len(tn) > 1 else 0.0
    sw, flips = [], []
    for q in Qs_all:
        M.set(q)
        sw.append(M.swivel())
    for i in range(len(Qs_all) - 1):
        dj = np.degrees(np.abs(Qs_all[i + 1][:na] - Qs_all[i][:na]))
        dsw = abs(math.degrees((sw[i + 1] - sw[i] + math.pi) % (2 * math.pi) - math.pi))
        M.set(Qs_all[i]); a = M.wrist()[0]
        M.set(Qs_all[i + 1]); b = M.wrist()[0]
        if (dsw > 45.0 or dj.max() > 60.0) and np.linalg.norm(b - a) < 0.10:
            flips.append({"knot": i + 1, "swivel_deg": round(dsw, 0), "joint": M.arm[int(np.argmax(dj))], "deg": round(float(dj.max()), 0)})
    lim_all = np.degrees(np.minimum(sm["QQ"][:, :na] - prob.hard_lo[:na], prob.hard_hi[:na] - sm["QQ"][:, :na]))
    jmin = np.unravel_index(int(np.argmin(lim_all)), lim_all.shape)
    clav = {j: (round(float(np.degrees(sm["QQ"][:, M.arm.index(f"{side}_{j}")].min())), 1),
                round(float(np.degrees(sm["QQ"][:, M.arm.index(f"{side}_{j}")].max())), 1)) for j in ("clav_elev", "clav_prot")}
    rep.update(
        clearance_mm={k: {"gap": round(1e3 * v[0], 1), "a": v[1], "b": v[2], "s": round(v[3], 2), "start_gap": round(1e3 * min(M.relax.get(k, 9.0), 0.099), 1)}
                      for k, v in sorted(sm["least"].items())},
        min_clearance_mm=round(1e3 * sm["away"], 1),
        violations=[{"mm": round(1e3 * v[0], 1), "pair": v[1], "a": v[2], "b": v[3], "t": round(v[4], 2)} for v in
                    sorted(sm["viol"], key=lambda v: -v[0])[:4]],
        T=Tt, T_min=round(T_min, 2), trunk_peak_dps=round(float(sm["trunk_dps"].max()), 1),
        hand_peak_mps=round(float(spd.max()), 2), speed_profile=np.round(spd[::4], 2).tolist(), joint_peak_dps=round(float(sm["joint_dps"].max()), 0),
        path_len_m=round(length, 3), straightness=round(length / max(straight, 1e-9), 3), line_dev_mm=round(1e3 * dev, 1), turn_deg=round(turn, 0),
        speed_peaks=pk, flips=flips, limit_margin_deg=round(float(lim_all.min()), 1), limit_joint=M.arm[int(jmin[1])],
        clav_range_deg=clav, n_knots=len(Qs_all) - 1, notes=notes, fk_evals=M.n_eval)
    rep["idle"] = idle_rep
    if prob.posture:
        rep["posture_path"] = _posture_path(M, sm["QQ"], Tt)
    if trunk_used or lean_given:                                   # since 12-02: totals over the spine, caveat > 30 deg
        tt = _trunk_total(M.names, sm["QQ"], M.q0)
        rep["trunk_total_deg"] = tt
        tl = _trunk_limit(trunk_limit)
        if any(tl[a] > TRUNK_LIMIT[a] for a in TRUNK_LIMIT) and not (trunk_limit or {}).get("reason"):
            notes.append(f"CAVEAT: trunk_limit {tl} above the default {TRUNK_LIMIT} without a stated reason")
        if abs(tt.get("flex", 0.0)) > TRUNK_CAVEAT_FLEX:
            notes.append(f"CAVEAT: added total spine flexion {tt['flex']} deg > {TRUNK_CAVEAT_FLEX:.0f} deg"
                         + (f" (reason: {trunk_limit['reason']})" if (trunk_limit or {}).get("reason") else ""))
        elif tt.get("flex_abs", 0.0) > TRUNK_CAVEAT_FLEX:
            notes.append(f"caveat: absolute spine flexion {tt['flex_abs']} deg > {TRUNK_CAVEAT_FLEX:.0f} (added {tt['flex']})")
    ok = (not infeasible) and (not sm["viol"]) and (not flips) and (idle_rep is None or idle_rep.get("ok", True))
    rep["feasible"] = bool(ok)
    names = M.arm + (M.trunk if (trunk_used or lean_given) else [])

    def qd(q):
        return dict({n: float(q[M.names.index(n)]) for n in names}, **{n: float(v) for n, v in zip(M.hn, q[nb:])})
    knots = [qd(q) for q in Qs_all[1:]]
    if idle_q:
        for k_, kn in enumerate(knots):
            kn.update({j: v[k_] for j, v in idle_q.items()})
    goals_q = [qd(q) for q in Qg]
    M.k.sync(ctx.obs["mj_qpos"])
    if verbose:
        print(table(rep), flush=True)
    return Result(ok, knots, Tt, rep, goals_q)


def check_path(ctx, side, knots, T, *, hand_q=None, held=None, allow=(), ignore=(), margin=None, q_start=None,
               q_base=None, held_other=False, goal_idx=None, posture=False):
    """The same report for a GIVEN joint path (an existing plan's knots: [q dict]): clearances, trunk rate, flips.
    posture=True: + report["posture_path"] (per item out of its ADL / stop / elevation zone on the spline)."""
    M = Model(ctx, side, held=held, allow=allow, ignore=ignore, margin=margin, hand_q=hand_q or knots[-1], q_base=q_base,
              held_other=held_other)
    alln = M.names + M.hn
    Q = [M.q0.copy()]
    for kq in [q_start or {}] + list(knots):
        q = Q[-1].copy()
        for n, v in kq.items():
            if n in alln:
                q[alln.index(n)] = float(v)
        Q.append(q)
    Q = Q[1:]
    M.rebase(Q[0])
    gi = tuple(goal_idx) if goal_idx is not None else (len(Q) - 1,)
    sm = _sample(M, Q, float(T), n=121, goal_idx=gi)
    rep = {"side": side, "T": float(T), "min_clearance_mm": round(1e3 * sm["away"], 1), "speed_peaks": _peaks(sm["speed"]),
           "clearance_mm": {k: {"gap": round(1e3 * v[0], 1), "a": v[1], "b": v[2], "s": round(v[3], 2), "start_gap": round(1e3 * min(M.relax.get(k, 9.0), 0.099), 1)}
                            for k, v in sorted(sm["least"].items())},
           "violations": [{"mm": round(1e3 * v[0], 1), "pair": v[1], "a": v[2], "b": v[3], "t": round(v[4], 2)}
                          for v in sorted(sm["viol"], key=lambda v: -v[0])[:4]],
           "trunk_peak_dps": round(float(sm["trunk_dps"].max()), 1), "hand_peak_mps": round(float(sm["speed"].max()), 2),
           "joint_peak_dps": round(float(sm["joint_dps"].max()), 0), "P": sm["P"]}
    if posture:
        rep["posture_path"] = _posture_path(M, sm["QQ"], float(T))
    M.k.sync(ctx.obs["mj_qpos"])
    return rep


def carry_goals(ctx, side, obj, obj_poses, ref="cmd"):
    """Wrist goals that carry `obj` (held rigidly, as measured now) through obj_poses [(p (3,), R (3, 3))]: world
    poses of the object's body frame. Use with plan_path(..., held=obj) (a two-hand carry: once per side, with
    held_other=True and the second arm planned on the first one's trunk, trunk=<its lean dict>).
    ref="cmd": the COMMANDED wrist relative to the measured object, so a squeeze (the command sits inside the
    object; produce_to_crisper's palms ~18 mm per side) is kept; "meas": the measured wrist (drops the squeeze)."""
    M = Model(ctx, side, held=obj)
    k, m = M.k, M.m
    k.sync(ctx.obs["mj_qpos"])
    b = m.body(obj).id
    po, Ro = k.d.xpos[b].copy(), k.d.xmat[b].reshape(3, 3).copy()
    if ref == "cmd":
        M.set(M.q0)
    pw, Rw = M.wrist()
    out = [Pose(np.asarray(p, float) + np.asarray(R, float) @ Ro.T @ (pw - po), np.asarray(R, float) @ Ro.T @ Rw)
           for p, R in obj_poses]
    return out


def settle_goal(ctx, side, goal, gain=1.0, cap_m=0.02):
    """Target of a corrective sub-movement at the end of a reach: `goal` shifted by the wrist's static error
    measured NOW from obs (measured wrist - FK of the commanded posture on the measured root: pelvis tilt under a lean,
    servo sag), capped at cap_m. Plan to it with plan_path(..., trunk="fixed", idle=None, T~0.4) (closed loop on obs)."""
    M = Model(ctx, side)
    p_cmd = M.wrist()[0]
    M.k.sync(ctx.obs["mj_qpos"])
    e = M.d.xpos[M.hand_b] - p_cmd
    n = float(np.linalg.norm(e))
    e = e * min(1.0, cap_m / max(n, 1e-9)) * gain
    return Pose(np.asarray(goal.p, float) - e, np.asarray(goal.R, float))


def fk(ctx, side, q, q_base=None):
    """Wrist Pose of posture q ({joint: rad}) on the planner's private model (the FK check of any IK result)."""
    M = Model(ctx, side, q_base=q_base)
    M.k.set_commanded(q)
    p, R = M.wrist()
    M.k.sync(ctx.obs["mj_qpos"])
    return Pose(p, R)


def path_step(side, plan_fn, T=None, **kw):
    """FH.JointPath running plan_fn(ctx) -> Result, planned when the step starts (so it sees the scene as it is then)."""
    from . import finehand as FH
    box = {}

    def knots(ctx):
        box["res"] = plan_fn(ctx)
        return box["res"].knots

    class _P(FH.JointPath):
        def start(self, ctx):
            ks = knots(ctx)
            self.knots_fn = ks
            if T is None:
                self.T = box["res"].T
                self.timeout_s = self.T + 4.0
            super().start(ctx)
            ctx.mark(skill=self.name, event="armplan", ok=bool(box["res"].ok), T=self.T,
                     min_clear_mm=box["res"].report.get("min_clearance_mm"))
    st = _P(side, None, T or 1.0, **kw)
    st.armplan = box
    return st


def table(rep, tag=""):
    """A few lines of text for one report."""
    L = [f"[armplan {tag}{rep.get('side', '')}] feasible {rep.get('feasible')} | T {rep.get('T')} s (T_min {rep.get('T_min')}) | "
         f"min clearance {rep.get('min_clearance_mm')} mm | trunk {rep.get('trunk_peak_dps')} deg/s | hand {rep.get('hand_peak_mps')} m/s, "
         f"{rep.get('speed_peaks')} speed peak(s), straightness {rep.get('straightness')}, off-line {rep.get('line_dev_mm')} mm, turn {rep.get('turn_deg')} deg | "
         f"limit margin {rep.get('limit_margin_deg')} deg ({rep.get('limit_joint')}) | clav {rep.get('clav_range_deg')} | "
         f"knots {rep.get('n_knots')} | flips {rep.get('flips')} | lean {rep.get('trunk_lean_deg')} | trunk total {rep.get('trunk_total_deg')}"]
    for g in rep.get("goals", ()):
        L.append(f"  goal {g['i']}: {'ok ' if g['ok'] else 'NOT REACHED'} err {g['err_mm']} mm / {g['rot_deg']} deg | slack {g['slack_mm']} mm "
                 f"{g['tight_pair']} | limit {g['limit_margin_deg']} deg ({g['limit_joint']}) | q {list(g['q_deg'].values())}")
        if "posture" in g:
            L.append(f"    posture cost {g['posture']['cost']} | {'; '.join(g['posture']['flags']) or 'natural'}")
        if "why" in g:
            L.append(f"    miss (goal - reached) mm {g['why']['miss_mm']}")
            for b in g["why"]["blockers"]:
                L.append(f"    blocker: {b['what']}" + (f" -> relaxing it gains {b['gain_mm']} mm" if b["gain_mm"] is not None else ""))
    for k, v in (rep.get("clearance_mm") or {}).items():
        L.append(f"  clear {k}: {v['gap']} mm ({v['a']} vs {v['b']}) at s={v['s']} (start {v['start_gap']})")
    for v in rep.get("violations", ()):
        L.append(f"  VIOLATION {v['pair']} {v['a']} vs {v['b']}: {v['mm']} mm inside the margin at t={v['t']}")
    for n in rep.get("notes", ()):
        L.append(f"  note: {n}")
    if rep.get("idle"):
        L.append(f"  idle arm: {rep['idle']}")
    if rep.get("posture_path") is not None:
        L.append(f"  posture on the path: {rep['posture_path'] or 'natural'}")
    return "\n".join(L)
