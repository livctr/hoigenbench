"""jointhome: a joint-space way home with a plan-time clearance check and a soft landing (2026-11-24). OPT-IN.

Why: the library Home is a Cartesian wrist path followed by a per-tick IK; near the trunk that IK flips the elbow or
drags the forearm over Spine1 (dust_bookshelf R_home 51-118 N, toys_in_lidded_bin shut_home 55-63 N; single knobs and
SoftHome did not fix either). milk_to_fridge's way home (back out, then a joint blend
with a checked via) is the pattern made general here.

    from _lib import jointhome as JH
    Step("R_home", JH.JointHome("R", gate="R_release", trunk=True, retreat="up", scene=("toy_box_lid",)), lane="R", after="R_release")

One commanded joint trajectory, planned once (when the gate opens), no per-tick IK:
  1. retreat   the wrist moves `retreat_m` along `retreat` ("forearm" = back along the forearm, "palm" = off the palm's
               face, "up", a world 3-vector, callable(ctx) -> one of these, None = no retreat), attitude kept: ONE
               plan-time IK solve, then a minimum-jerk joint blend over `retreat_T`. The hand relaxes over `hand_T`.
  2. blend     arm (+ trunk with trunk=True) to the hover posture, minimum jerk over T. T is stretched so that no trunk
               joint passes `trunk_rate` (deg/s) and no arm joint `arm_rate`. It starts at `overlap` of the retreat's time
               (the two submovements sum: no stop between them). `via` {joint: rad} is a sin^2 joint bump over retreat + blend (zero at
               both ends, e.g. {"shoulder_abd": 0.2} = elbow out mid-way).
  3. check     the whole trajectory is sampled (`n`) by forward kinematics: exact geom distances of upper arm, forearm
               and hand to the trunk, the thighs, the furniture (static=True: every collision geom welded to the
               world, e.g. table, chair, shelf) and `scene` (names of movable bodies or geoms, e.g. a lid). A sample
               passes when each pair is `margin` clear; while the wrist is within `near` of its start / its rest
               position, no closer than at the start / at rest is enough (the hand arrives on the thigh). If it fails, the smallest
               extra bump from `bumps` that passes is added to `via` (none passes: the least violation, ok=False).
               The choice is printed and marked (skill "joint_home", event "plan").
  4. landing   hover = the rest wrist pose raised by `land_m` (one IK solve from the rest posture); the last blend
               hover -> rest takes max(land_T, height / land_v) and overlaps the main blend's end by `land_overlap`
               of its time. When no bump passes the check at land_m, the next hover height of `lands` is tried (a hand
               coming back over a table edge needs the higher hover: back first, then down behind the edge).
  5. driver    reach.ArmDriver's stale targets are dropped at the start and at the end (drvsync); the step ends ON the
               rest targets (info["init_targets"]; the hand at its relaxed / init pose as Home).
gate: None | "<step name>" (waits until that step is done / failed / skipped, at most gate_timeout_s) | callable(ctx).
Not collision-free by construction: the check is against the COMMANDED path; verify in sim (tools/trunk_episodes.py).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, FINGERS, blend, commanded, group_members, hand_actuators, write

from . import drvsync as DS

_SN = {"R": "Right", "L": "Left"}
TRUNK_BODIES = ("Hips", "Spine1", "Spine2", "Chest")
THIGH_BODIES = ("RightUpLeg", "LeftUpLeg")
def _grid():
    g = [{k: v for k, v in (("shoulder_abd", a), ("shoulder_flex", f), ("elbow_flex", e)) if v}
         for a in (0.0, 0.15, 0.3) for f in (0.0, 0.15) for e in (0.0, 0.3)]
    return tuple(sorted(g, key=lambda b: (sum(b.values()), len(b))))


BUMPS = _grid()                       # smallest first: shoulder abduction (elbow out), shoulder flexion, elbow flexion (hand up)


def _geoms(k, pred):
    m = k.m
    return [g for g in range(m.ngeom) if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))
            and pred(m.body(int(m.geom_bodyid[g])).name, m.geom(g).name)]


def _gap(k, A, B, dmax=0.08):
    import mujoco
    m, d, best = k.m, k.d, dmax
    for a in A:
        pa, ra = d.geom_xpos[a], float(m.geom_rbound[a])
        for b in B:
            rb = float(m.geom_rbound[b])
            if rb > 0.0 and np.linalg.norm(pa - d.geom_xpos[b]) - ra - rb > best:      # bounding spheres (planes: rbound 0)
                continue
            v = mujoco.mj_geomDistance(m, d, a, b, dmax, None)
            if v < best:
                best = v
    return float(best)


class Traj:
    """q(t) = q0 + mj(t / Tr) (qr - q0) + mj((t - t1) / T) (qh - qr) + mj((t - t2) / Tl) (q1 - qh) + sin^2 via."""

    def __init__(self, q0, qr, qh, q1, Tr, T, Tl, overlap, land_overlap, via):
        self.q0, self.qr, self.qh, self.q1 = q0, qr, qh, q1
        self.Tr, self.T, self.Tl = float(Tr), float(T), float(Tl)
        self.t1 = overlap * self.Tr if self.Tr > 0 else 0.0
        self.t2 = self.t1 + self.T - land_overlap * self.Tl
        self.t_end = self.t2 + self.Tl
        self.via = dict(via or {})

    def at(self, t):
        a = float(M.minjerk(min(1.0, max(0.0, t / self.Tr)))) if self.Tr > 0 else 1.0
        u = min(1.0, max(0.0, (t - self.t1) / self.T))
        b = float(M.minjerk(u))
        s = math.sin(math.pi * min(1.0, max(0.0, t / (self.t1 + self.T)))) ** 2      # the via spans retreat + blend
        c = float(M.minjerk(min(1.0, max(0.0, (t - self.t2) / self.Tl))))
        q = {}
        for k in self.q1:
            q[k] = (self.q0[k] + a * (self.qr[k] - self.q0[k]) + b * (self.qh[k] - self.qr[k]) + c * (self.q1[k] - self.qh[k])
                    + s * self.via.get(k, 0.0))
        return q


class JointHome(Skill):
    name = "joint_home"

    def __init__(self, side: str, T: float = 1.6, *, trunk: bool = False, trunk_rate: float = 10.0, arm_rate: float = 110.0,
                 retreat="forearm", retreat_m: float = 0.04, retreat_T: float = 0.4, overlap: float = 0.6,
                 via: dict | None = None, bumps=BUMPS, margin: float = 0.012, tol: float = 0.001, scene=(), static: bool = True, n: int = 31, near: float = 0.08,
                 land_m: float = 0.03, lands=(0.07, 0.11, 0.15, 0.19), land_v: float = 0.15, land_T: float = 0.6, land_overlap: float = 0.5, hand_T: float = 0.6,
                 grip: float = 0.1, hover_d=None, gate=None, gate_timeout_s: float = 3.0, check=("up", "fa", "hand"), verbose: bool = True):
        self.side, self.T, self.trunk = side, float(T), bool(trunk)
        self.trunk_rate, self.arm_rate = float(trunk_rate), float(arm_rate)
        self.retreat, self.retreat_m, self.retreat_T, self.overlap = retreat, float(retreat_m), float(retreat_T), float(overlap)
        self.via, self.bumps, self.margin, self.tol = dict(via or {}), tuple(bumps), float(margin), float(tol)
        self.scene, self.n = ((scene,) if isinstance(scene, str) else tuple(scene or ())), int(n)
        self.land_m, self.land_T, self.land_overlap = float(land_m), float(land_T), float(land_overlap)
        self.hand_T, self.grip, self.gate, self.gate_timeout_s = float(hand_T), float(grip), gate, float(gate_timeout_s)
        self.check, self.verbose = tuple(check), bool(verbose)
        self.near = float(near)
        self.lands, self.land_v = tuple(lands), float(land_v)
        self.static = bool(static)
        self.hover_d = None if hover_d is None else np.array([float(hover_d[0]), float(hover_d[1]), 0.0])   # opt-in: world xy offset of the hover (land from behind a table edge)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = 4.0 * self.T + self.retreat_T + self.land_T + self.gate_timeout_s + 6.0
        self.traj = None

    # -- plan ---------------------------------------------------------------------------------------------------------
    def _set(self, ctx, q):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(q)
        k._fk()

    def _retreat_vec(self, ctx):
        r = self.retreat(ctx) if callable(self.retreat) else self.retreat
        if r is None or self.retreat_m <= 0.0:
            return None
        k, S = ctx.kin, _SN[self.side]
        w = k.wrist(self.side)
        if isinstance(r, str):
            if r == "up":
                d = np.array([0.0, 0.0, 1.0])
            elif r == "palm":
                d = np.asarray(w.R, float)[:, 2]                       # the palm's normal is -z of the hand link
            elif r == "forearm":
                d = k.d.xpos[k.m.body(f"{S}ForeArm").id] - np.asarray(w.p, float)
            else:
                raise ValueError(f"retreat {r!r}")
            return self.retreat_m * d / max(np.linalg.norm(d), 1e-9)
        return np.asarray(r, float)                                    # a world displacement (its own length)

    def _groups(self, ctx):
        k, S = ctx.kin, _SN[self.side]
        links = {"up": _geoms(k, lambda b, g: b == f"{S}Arm"), "fa": _geoms(k, lambda b, g: b == f"{S}ForeArm"),
                 "hand": _geoms(k, lambda b, g: b.startswith(f"{S}Hand"))}
        obst = {"trunk": _geoms(k, lambda b, g: b in TRUNK_BODIES), "thigh": _geoms(k, lambda b, g: b in THIGH_BODIES)}
        body = set(ctx.info.get("link_names") or ())
        if self.static:                                               # furniture: collision geoms welded to the world
            import mujoco
            obst["static"] = [g for g in _geoms(k, lambda b, g: b not in body) if int(k.m.body_weldid[k.m.geom_bodyid[g]]) == 0
                              and int(k.m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)]
        if self.scene:
            obst["scene"] = _geoms(k, lambda b, g: b in self.scene or g in self.scene)
            if not obst["scene"] and self.verbose:
                print(f"[jointhome] no collision geom matches scene={self.scene}", flush=True)
        return {f"{a}-{b}": (links[a], B) for a in self.check for b, B in obst.items() if B}

    def _score(self, ctx, traj, groups):
        """(worst violation m, its pair, its time, least gap per pair, wrist path) of the commanded trajectory."""
        ts = np.linspace(0.0, traj.t_end, self.n)
        G, W = [], []
        for t in ts:
            self._set(ctx, {**traj.at(float(t)), **self._hand_at(float(t))})
            W.append(np.array(ctx.kin.wrist(self.side).p, float))
            G.append({name: _gap(ctx.kin, A, B) for name, (A, B) in groups.items()})
        W = np.array(W)
        d0, d1 = np.linalg.norm(W - W[0], axis=1), np.linalg.norm(W - W[-1], axis=1)
        worst, least = (-9.0, None, 0.0), {}
        for name in groups:
            g = np.array([x[name] for x in G])
            req = np.full(len(g), self.margin)                         # margin clear, except near the two ends:
            if name.startswith("up-"):                                 # the upper arm hangs next to the chest: its rest gap
                req[:] = min(self.margin, max(g[-1], 0.002))           # (a few mm) is all the path can be asked to keep
            req[d0 < self.near] = min(self.margin, g[0])               # no closer than at the start
            req[d1 < self.near] = np.minimum(req[d1 < self.near], g[-1])   # no closer than at rest (the hand arrives)
            v = req - g - self.tol
            i = int(np.argmax(v))
            least[name] = round(1e3 * float(g.min()), 1)
            if v[i] > worst[0]:
                worst = (float(v[i]), name, float(ts[i]))
        sp = np.linalg.norm(np.diff(W, axis=0), axis=1) / max(float(ts[1] - ts[0]), 1e-9)
        return worst, least, W, float(sp.max()), float(sp[-max(2, self.n // 10):].max())

    def _hand_at(self, t):
        return blend(self.q_h0, self.q_h1, float(M.minjerk(min(1.0, max(0.0, t / max(self.hand_T, 1e-3))))))

    def _plan(self, ctx):
        import time
        s, k, tic = self.side, ctx.kin, time.time()
        DS.sync(ctx, s, mark=False)
        ArmDriver.of(ctx, s).claim(self)
        names = [n for n in group_members(ctx.info, f"{s}_arm") + (group_members(ctx.info, "trunk") if self.trunk else [])
                 if n in ctx.cmd.index]
        arm = [n for n in names if n.startswith(f"{s}_")]
        init, an = np.asarray(ctx.info["init_targets"], float), list(ctx.info["actuator_names"])
        q1 = {n: float(init[an.index(n)]) for n in names}
        q0 = commanded(ctx, names)
        self.hand_names = hand_actuators(ctx, s)
        self.q_h0 = commanded(ctx, self.hand_names)
        hm = ctx.hands.get(s) if ctx.hands else None
        try:
            rel = hm.relaxed() if hm is not None else None
        except NotImplementedError:
            rel = None
        self.q_h1 = {n: float(rel[n]) if rel and n in rel else float(init[an.index(n)]) for n in self.hand_names}
        try:
            # 1. the retreat posture: one IK solve from the commanded posture, attitude kept
            self._set(ctx, q0)
            w0 = k.wrist(s)
            dv, qr, err_r = self._retreat_vec(ctx), dict(q0), 0.0
            if dv is not None:
                sol = k.solve(s, Pose(np.asarray(w0.p, float) + dv, np.asarray(w0.R, float)), q_nom=dict(q0), iters=200, err="final")
                qr.update({n: float(sol.targets[n]) for n in arm if n in sol.targets})
                err_r = float(sol.pos_err_m)
            # 4. hover postures: the rest wrist pose raised by h, solved from the rest posture (h = land_m, then lands)
            self._set(ctx, q1)
            w1, hov = k.wrist(s), []
            for h in (self.land_m,) + tuple(x for x in self.lands if x > self.land_m):
                qh, err_h = dict(q1), 0.0
                if h > 0.0:
                    self._set(ctx, q1)
                    sol = k.solve(s, Pose(np.asarray(w1.p, float) + np.array([0.0, 0.0, h]) + (self.hover_d if self.hover_d is not None else 0.0), np.asarray(w1.R, float)),
                                  q_nom={n: q1[n] for n in arm}, iters=200, err="final")
                    err_h = float(sol.pos_err_m)
                    if err_h > 0.008:
                        continue
                    qh.update({n: float(sol.targets[n]) for n in arm if n in sol.targets})
                hov.append((h, qh, err_h))
            hov = hov or [(0.0, dict(q1), 0.0)]
            Tr = self.retreat_T if dv is not None else 0.0
            # 3. the clearance check: the lowest hover, then the smallest bump, that passes
            groups = self._groups(ctx)
            best, tried = None, []
            for h, qh, err_h in hov:
                # 2. durations from the joint-rate caps (minimum jerk: peak rate = 1.875 * range / T)
                d_arm = max(abs(qh[n] - qr[n]) for n in arm)
                d_tr = max([abs(qh[n] - qr[n]) for n in names if n not in arm] or [0.0])
                T = max(self.T, 1.875 * math.degrees(d_arm) / self.arm_rate, 1.875 * math.degrees(d_tr) / self.trunk_rate)
                Tl = max(self.land_T, h / self.land_v)
                for i, b in enumerate(self.bumps):
                    via = {f"{s}_{j}": float(v) for j, v in self.via.items()}
                    for j, v in b.items():
                        via[f"{s}_{j}"] = via.get(f"{s}_{j}", 0.0) + float(v)
                    tr = Traj(q0, qr, qh, q1, Tr, T, Tl, self.overlap, self.land_overlap, via)
                    sc = self._score(ctx, tr, groups)
                    tried.append(f"{int(1e3 * h)}/{i}:{-1e3 * sc[0][0]:.0f}:{sc[0][1]}@{sc[0][2]:.1f}")
                    if best is None or sc[0][0] < best[2][0][0]:
                        best = (i, b, sc, tr, h, err_h, T, d_arm, d_tr)
                    if sc[0][0] <= 0.0:
                        break
                if best[2][0][0] <= 0.0:
                    break
        finally:
            k.sync(ctx.obs["mj_qpos"])
        i, b, (worst, least, W, v_max, v_land), self.traj, h, err_h, T, d_arm, d_tr = best
        ok = worst[0] <= 0.0
        self.q1, self.t0 = q1, float(ctx.t)
        self.t_expected_end = self.t0 + self.traj.t_end
        ev = dict(plan_s=round(time.time() - tic, 2), ok=bool(ok), bump=dict(b), bump_i=i, hover_mm=int(1e3 * h),
                  land_T=round(self.traj.Tl, 2), tried=" ".join(tried[-12:]), n_tried=len(tried), T=round(T, 2),
                  rate_arm_deg_s=round(1.875 * math.degrees(d_arm) / T), rate_trunk_deg_s=round(1.875 * math.degrees(d_tr) / T, 1), t_total=round(self.traj.t_end, 2),
                  retreat_mm=(np.round(1e3 * dv).astype(int).tolist() if dv is not None else None),
                  err_retreat_mm=round(1e3 * err_r, 1), err_hover_mm=round(1e3 * err_h, 1),
                  worst_mm=round(-1e3 * worst[0], 1), worst_pair=worst[1], worst_t=round(worst[2], 2), least_gap_mm=least,
                  wrist_path_mm=int(1e3 * np.linalg.norm(np.diff(W, axis=0), axis=1).sum()),
                  v_wrist_max=round(v_max, 2), v_wrist_land=round(v_land, 3))
        ctx.mark(skill=self.name, side=s, event="plan", **ev)
        if self.verbose:
            print(f"[jointhome] {s} t {ctx.t:.2f}: {ev}", flush=True)

    # -- skill --------------------------------------------------------------------------------------------------------
    def start(self, ctx):
        self.traj, self._t_gate = None, float(ctx.t)
        if self.gate is None:
            self._plan(ctx)

    def _gate_open(self, ctx):
        g = self.gate
        if ctx.t - self._t_gate >= self.gate_timeout_s:
            ctx.mark(skill=self.name, side=self.side, event="gate", timed_out=True)
            return True
        if callable(g):
            return bool(g(ctx))
        return ctx.blackboard.get("steps", {}).get(g) in ("done", "failed", "skipped")

    def step(self, ctx):
        s = self.side
        if self.traj is None:
            if not self._gate_open(ctx):
                return Status.RUNNING
            self._plan(ctx)
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        t = float(ctx.t) - self.t0
        write(ctx, self.traj.at(t))
        write(ctx, self._hand_at(t))
        for f in FINGERS:
            ctx.cmd.effort(f"{s}_{f}", self.grip)
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        if t >= self.traj.t_end:
            write(ctx, self.q1)
            return Status.DONE
        return Status.RUNNING

    def stop(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if self.traj is not None and (drv.owner is None or drv.owner is self):
            DS.sync(ctx, self.side, mark=False)
