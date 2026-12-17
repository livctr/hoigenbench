"""slidepick: method (c) for a thin object lying flat away from the table edge (2026-11-24). Opt-in.

People take a card / coin / phone / flat utensil off a table by sliding it to the edge and pinching the overhang
with the thumb underneath. Steps built here (all poses from the object's aabb + live pose, the table polygon and IK):
  1. rake:  hooked index + middle + ring tips land just beyond the object's FAR face (objects >= 4 mm: the tip
            spheres push the face, friction-independent) or on its top (thinner: friction drag), thumb held up, and
            pull it toward the nearest table edge until its near face overhangs by `over` (stop on the MEASURED pose).
  2. pinch: flatpinch.plan_edge / pinch_lift_steps with flatpinch's palm-down thumb-under recipe on the overhang (planned
            from the measured pose after the rake), FlatHold force loop at F_goal (default scaled with the weight).
  3. lift + carry (closed loop on the object's measured pinch point), hold.

    from _lib import slidepick as SP
    steps, key = SP.slide_pick_steps("R", "phone", after=None)       # lane = side; hand lane f"{side}_hand"
    Step("mon", SP.Monitor("R", "phone", key), lane="mon")            # optional: overhang, pad forces, in-hand drift
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import flatpick as FK
from . import flatpinch as FP
from . import inhand

UP = np.array([0.0, 0.0, 1.0])
G = 9.81


def nearest_edge(ctx, cxy):
    """(outward unit normal xy, distance) of the table polygon edge nearest to cxy (axis-aligned polygon)."""
    poly = np.asarray(ctx.info["constants"]["table"]["polygon"], float)
    c = [(cxy[1] - poly[:, 1].min(), (0.0, -1.0)), (poly[:, 1].max() - cxy[1], (0.0, 1.0)),
         (cxy[0] - poly[:, 0].min(), (-1.0, 0.0)), (poly[:, 0].max() - cxy[0], (1.0, 0.0))]
    d, n = min(c)
    return np.array(n), float(d)


def geom(ctx, obj, edge_n=None):
    """Live box of the object relative to the table edge it is slid to: dict(cxy, e (unit xy toward the edge),
    t (unit xy along the edge), he / ht (half extents along e / t), H, zt, overhang (near face past the edge, m))."""
    cxy, al, aw, L, W, H, zt = FK.dims(ctx, obj)
    n, _ = nearest_edge(ctx, cxy) if edge_n is None else (np.asarray(edge_n, float), 0)
    e = np.array([n[0], n[1], 0.0])
    t = np.array([-e[1], e[0], 0.0])
    al3, aw3 = np.array([al[0], al[1], 0.0]), np.array([aw[0], aw[1], 0.0])
    he = 0.5 * (L * abs(al3 @ e) + W * abs(aw3 @ e))
    ht = 0.5 * (L * abs(al3 @ t) + W * abs(aw3 @ t))
    poly = np.asarray(ctx.info["constants"]["table"]["polygon"], float)
    edge_s = max(float(p @ e[:2]) for p in poly)                 # the edge's coordinate along e
    return dict(cxy=cxy, e=e, t=t, he=he, ht=ht, H=H, zt=zt, edge_s=edge_s, overhang=float(cxy @ e[:2]) + he - edge_s)


def rake_q(ctx, side, mcp=0.55, curl=0.55):
    """Hooked long fingers side by side; the thumb at the candidate posture whose tip is highest above the fingertips
    along the fingers' direction (kept off the table during the rake)."""
    s = side
    q = {}
    for f in ("index", "middle", "ring", "little"):
        q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = mcp, curl + (0.5 if f == "little" else 0.0), 0.0
    best = None
    for cf in (0.0, 0.3):
        for ab in (0.0, 0.4, 0.8):
            for op in (0.0, 0.4):
                qt = dict(q, **{f"{s}_thumb_cmc_flex": cf, f"{s}_thumb_cmc_abd": ab, f"{s}_thumb_cmc_opp": op,
                                f"{s}_thumb_mcp_flex": 0.0, f"{s}_thumb_ip_flex": 0.0})
                hg = FH.HandGeo(ctx, side, qt)
                f_dir = FH.unit(0.5 * (hg.tip["index"] + hg.tip["middle"]) - hg.knuckle)
                up = float((0.5 * (hg.tip["index"] + hg.tip["middle"]) - hg.tip["thumb"]) @ f_dir)
                if best is None or up > best[0]:
                    best = (up, qt, hg, f_dir)
    return best[1], best[2], best[3], best[0]


def plan_rake(ctx, side, obj, *, mode=None, over=0.03, tilts=(20.0, 0.0, 40.0), trunk=True, gap=0.006, press=0.004, verbose=True):
    """Scan finger tilt (deg from vertical, tips trailing) x hand side for the rake's start pose; returns the best
    dict (pose, q knots builder data). mode 'push' (H >= 4 mm: tips beyond the far face) or 'drag' (tips on top)."""
    from . import posescore as PS
    g = geom(ctx, obj)
    hq, hg, f_dir, thumb_up = rake_q(ctx, side)
    tipc = (hg.tip["index"] + hg.tip["middle"] + hg.tip["ring"]) / 3.0
    acr = FH.unit(hg.tip["ring"] - hg.tip["index"])
    mode = mode or ("push" if g["H"] >= 0.004 else "drag")
    c3 = np.array([g["cxy"][0], g["cxy"][1], g["zt"]])
    tgt = c3 - g["e"] * (g["he"] + gap) + UP * 0.003 if mode == "push" else c3 + UP * (g["H"] - press)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    best, rows = None, []
    for sg in (1.0, -1.0):
        for tl in tilts:
            fw = FH.rot_about(g["t"], math.radians(tl) * (1.0 if float(np.cross(g["t"], -UP) @ g["e"]) < 0 else -1.0)) @ (-UP)
            R = FH.frame(f_dir, fw, acr, sg * g["t"])
            pose = Pose(tgt - R @ tipc, R)
            sol = FH.solve(ctx, side, pose, hq, ko, trunk=trunk, restarts=True)
            r = PS.score(ctx, side, sol)
            rot = float(getattr(sol, "rot_err_rad", 0.0))
            rows.append(PS.row(f"rake t{sg:+.0f} tilt{tl:.0f} rot {math.degrees(rot):.0f}", r))
            cand = dict(pose=pose, sol=sol, err_mm=r["err_mm"] + 130.0 * rot, rot_deg=math.degrees(rot), margin=r["margin_deg"], tilt=tl, sg=sg)
            if best is None or cand["err_mm"] + (2.0 if tl > 30 else 0.0) + (0 if cand["margin"] >= 5 else 5) < best["err_mm"] + (2.0 if best["tilt"] > 30 else 0.0) + (0 if best["margin"] >= 5 else 5) - 0.3:
                best = cand
    ctx.kin.sync(ctx.obs["mj_qpos"])
    best.update(g=g, hq=hq, mode=mode, ko=ko, tipc=tipc, tgt=tgt, thumb_up_mm=round(1e3 * thumb_up, 1))
    if verbose:
        for r in rows:
            print("SLIDEPICK", r, flush=True)
        print(f"SLIDEPICK rake mode {mode} tilt {best['tilt']} sg {best['sg']} err {best['err_mm']:.1f} mm thumb_up {best['thumb_up_mm']} mm "
              f"overhang0 {1e3 * g['overhang']:.0f} mm", flush=True)
    return best


def _diag(ctx, rk, sol):
    """One-off IK-vs-sim table for a stalled descent: per joint the IK target, the command and the measured angle,
    and what the IK joints that are NOT driven would add to the tip position (FK on the measured posture)."""
    k, ix = ctx.kin, ctx.cmd.index
    jn = {n: i for i, n in enumerate(ctx.info["joint_names"])}
    tj = {a["name"]: a["target"] for a in ctx.info["actuators"] if a.get("kind") != "tendon" and a.get("target") in jn}
    meas = lambda n: float(ctx.obs["qpos"][jn[tj[n]]])
    rows = {n: (round(math.degrees(v), 1), round(math.degrees(float(ctx.cmd.targets[ix[n]])), 1), round(math.degrees(meas(n)), 1))
            for n, v in sol.targets.items() if n in ix and n in tj and abs(v - meas(n)) > 0.01}
    print("SLIDEPICK rake DIAG joint: (IK deg, cmd deg, measured deg) where IK - measured > 0.6 deg:", rows, flush=True)
    print("SLIDEPICK rake DIAG IK joints not driven:", [n for n in sol.targets if n not in rk.names and n[:2] != ("L_" if rk.side == "R" else "R_")], flush=True)

    def tip(extra):
        k.sync(ctx.obs["mj_qpos"])
        if extra:
            k.set_commanded(extra)
        k._fk()
        W = k.wrist(rk.side)
        return W.p + W.R @ rk.b["tipc"]
    t0 = tip(None)
    und = {n: v for n, v in sol.targets.items() if n not in rk.names and n[:2] not in ("L_", "R_")}
    t_all = tip(dict(sol.targets))
    print("SLIDEPICK rake DIAG tip mm: measured", np.round(1e3 * t0, 1), "cmd point", np.round(1e3 * rk.c, 1), "IK full solution", np.round(1e3 * t_all, 1), flush=True)
    for grp in ("Spine1", "Spine2", "Chest"):
        d = tip({n: v for n, v in und.items() if n.startswith(grp)}) - t0
        print(f"SLIDEPICK rake DIAG   undriven {grp}: tip shift mm", np.round(1e3 * d, 1), flush=True)
    print("SLIDEPICK rake DIAG   all undriven: tip shift mm", np.round(1e3 * (tip(und) - t0), 1), "| driven joints only (IK vs measured):", np.round(1e3 * (tip({n: v for n, v in sol.targets.items() if n in rk.names}) - t0), 1), flush=True)
    k.sync(ctx.obs["mj_qpos"])
    print("SLIDEPICK rake DIAG hand contacts:", [(c["a"], c["b"], round(float(c["force"]), 1)) for c in ctx.obs["contacts"] if float(c["force"]) > 0.5 and ("Right" if rk.side == "R" else "Left") in c["a"] + c["b"] and "floor" not in c["a"] + c["b"] and "chair" not in c["a"] + c["b"]][:8], flush=True)


class Rake(Skill):
    """Closed-loop rake: every `every` s read the object's pose, keep the hooked fingertips' centre behind its
    FAR face (across-edge coordinate on the object's centre line) and push toward the table edge at `v` m/s, never
    commanding the tips more than `lead` past the measured far face; DONE when the measured overhang reaches the
    target. If the tips ride over the object (tip centre > `lost` past the far face) the hand lifts, goes back behind
    the far face and tries again (`retries`). Online IK (warm start) of a fixed hand orientation from the rake plan."""
    name = "slidepick_rake"

    def __init__(self, side, obj, st, over_fn, *, trunk=True, v=0.08, lead=0.008, gap=0.008, z_tip=0.001, lost=0.012, stall_s=1.5,
                 retries=3, every=0.08, T=12.0, name=None, verbose=True, track_all=True, sag=0.3, lean_box_deg=2.0, down_tol=0.008):
        self.down_tol = down_tol   # "down" ends when the measured tips are within down_tol of the push height (0.008 let 8 mm objects be engaged 5 mm high: the tips rode over)
        self.side, self.obj, self.st, self.over_fn, self.trunk, self.track_all, self.sag = side, obj, st, over_fn, trunk, track_all, (sag if track_all else 0.0)
        self.lean_box_deg = lean_box_deg
        self.v, self.lead, self.gap, self.z_tip, self.lost, self.retries, self.every, self.T, self.stall_s = v, lead, gap, z_tip, lost, retries, every, T, stall_s
        self.claims, self.timeout_s, self.verbose = (f"{side}_arm", f"{side}_hand"), T + 3.0, verbose
        if name:
            self.name = name

    def _tip(self, ctx, cmd):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        if cmd:
            k.set_commanded(ctx.cmd.targets)
        k._fk()
        W = k.wrist(self.side)
        p = W.p + W.R @ self.b["tipc"]
        k.sync(ctx.obs["mj_qpos"])
        return p

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver
        ArmDriver.of(ctx, self.side).claim(self)
        self.b = b = self.st(ctx)
        self.e, self.t, self.Rw = b["g"]["e"], b["g"]["t"], b["pose"].R
        self.c = self._tip(ctx, True)
        self.state, self.n_try, self.t0, self.tn, self.qa, self.qb, self.ta = "over", 0, ctx.t, ctx.t, None, None, ctx.t
        self.names, self.corr, self.ik_ok, self.oh_ref, self.t_ref = None, np.zeros(3), True, -9.0, None
        self.bias, self.q_ik, self._mj = {}, None, None
        self.tbox = None
        if self.trunk and self.lean_box_deg is not None and self.track_all:      # no lean beyond the plan's / the start's
            m_, tp = math.radians(self.lean_box_deg), {k: v for k, v in b["sol"].targets.items() if k[:2] not in ("L_", "R_")}
            tc = {k: float(ctx.cmd.targets[i]) for k, i in ctx.cmd.index.items() if k.split("_")[0] in ("Spine1", "Spine2", "Chest")}
            self.tbox = {k: (min(0.0, v, tp.get(k, 0.0)) - m_, max(0.0, v, tp.get(k, 0.0)) + m_) for k, v in tc.items()}

    def _goal(self, ctx):
        g = geom(ctx, self.obj, self.e[:2])
        far = float(g["cxy"] @ self.e[:2]) - g["he"]
        ot = float(g["cxy"] @ self.t[:2])
        m = self._tip(ctx, False)
        ms, mz = float(m @ self.e), float(m[2]) - g["zt"]
        zp = min(self.z_tip, max(0.001, g["H"] - 0.003))
        if self.state == "over":
            tgt, v = (far - self.gap, ot, 0.05), 0.20
            if abs(ms - tgt[0]) < 0.012 and abs(float(m @ self.t) - ot) < 0.012 and mz > 0.025:
                self.state = "down"
        if self.state == "down":
            tgt, v = (far - self.gap, ot, zp), 0.15
            if mz < zp + self.down_tol:
                self.state, self.t_ref = "push", None
        if self.state == "push":
            tgt, v = (far + self.lead, ot, zp), float(np.clip(1.5 * (self.over_fn(g) - g["overhang"]), 0.03, self.v))
            if g["overhang"] > self.oh_ref + 0.002 or self.t_ref is None:
                self.oh_ref, self.t_ref = g["overhang"], ctx.t
            if ms > far + self.lost or ctx.t - self.t_ref > self.stall_s:      # riding on top, or pushing without progress
                self.t_ref = None
                self.n_try += 1
                self.state = "over" if self.n_try <= self.retries else "fail"
                tgt, v = (far - self.gap, ot, 0.05), 0.20
                print(f"SLIDEPICK rake LOST the object (tips {1e3 * (ms - far):.0f} mm past its far face), retry {self.n_try}", flush=True)
        if self.state == "fail":
            tgt, v = (float(self.c @ self.e), float(self.c @ self.t), 0.05), 0.15
        self.m = m
        return g, np.array(tgt), v, (ms - far, mz)

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver, commanded, write
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        if ctx.t >= self.tn:
            g, tgt, v, dbg = self._goal(ctx)
            if g["overhang"] >= self.over_fn(g):
                print(f"SLIDEPICK rake done t={ctx.t - self.t0:.2f}s overhang {1e3 * g['overhang']:.0f} mm tries {self.n_try}", flush=True)
                return Status.DONE
            cur = np.array([float(self.c @ self.e), float(self.c @ self.t), float(self.c[2]) - g["zt"]])
            d = tgt - cur
            if self.state == "over" and cur[2] < 0.03:                 # lift first, then go back over the far face
                d = np.array([0.0, 0.0, d[2]])
            n = float(np.linalg.norm(d))
            cur = cur + d * min(1.0, v * self.every / max(n, 1e-9))
            self.c = self.e * cur[0] + self.t * cur[1] + UP * (cur[2] + g["zt"])
            ft = FK.table_force(ctx, self.side)
            if self.state == "down" and n < 0.004 and ft < 3.0 and self.ik_ok:      # measured-tip height integral (IK model vs sim)
                self.corr[2] = float(np.clip(self.corr[2] + 0.25 * (self.c[2] - self.m[2]), -0.07, 0.02))
            elif (self.state == "push" and ft > 6.0) or not self.ik_ok:
                self.corr *= 0.85
            sol = FH.solve(ctx, self.side, Pose(self.c + self.corr - self.Rw @ self.b["tipc"], self.Rw), self.b["hq"], self.b["ko"], iters=40,
                           trunk=self.trunk, restarts=False, seed=self.q_ik if self.sag else None, **({"trunk_bounds": self.tbox} if self.tbox else {}))
            q = FH.arm_q(sol, self.side, self.b["hq"])
            self.ik_ok = sol.pos_err_m < 0.004
            # the driven set GROWS with the solution. kin.solve(trunk=True, trunk_mode="auto") returns trunk targets
            # only when the arm alone cannot reach, so a set frozen at the first (near) solve dropped the lean of every
            # later (far) one: the IK believed a pose the trunk was never commanded to (tips 50 mm high, IK err small).
            if self.names is None or not self.track_all:
                self.names = self.names or [k for k in q if k in ctx.cmd.index]
            else:
                self.names += [k for k in q if k not in self.names and k in ctx.cmd.index]
            self.qa = np.array(list(commanded(ctx, self.names).values()))
            qi = np.array([q.get(k, a) for k, a in zip(self.names, self.qa)])
            # sag term: at a far reach the position actuators hold the arm and the leaned trunk 0.6-1 deg short of
            # their targets under gravity (24 mm at the tips, 0.75 m from Spine1), and the Cartesian `corr` cannot help
            # because the IK model is already on the table keep-out. So, while the hand touches nothing and the command
            # is at rest, integrate (IK angle - measured angle) per arm / trunk joint into a clipped command bias.
            bias = np.array([self.bias.get(k, 0.0) for k in self.names])
            if self.sag and self.q_ik is not None and self.state in ("down", "push"):
                if n < 0.004 and ft < 1.0 and FH.link_force(ctx, self.side, self.obj) < 0.3:
                    if self._mj is None:
                        jn = {x: i for i, x in enumerate(ctx.info["joint_names"])}
                        self._mj = {a["name"]: jn[a["target"]] for a in ctx.info["actuators"] if a.get("kind") != "tendon" and a.get("target") in jn}
                    for i, k in enumerate(self.names):
                        if k in self._mj and k in self.q_ik and k not in self.b["hq"]:
                            bias[i] = float(np.clip(bias[i] + self.sag * (self.q_ik[k] - float(ctx.obs["qpos"][self._mj[k]])), -0.06, 0.06))
                    self.bias = dict(zip(self.names, bias))
            else:
                bias *= 0.0
            self.q_ik = dict(zip(self.names, qi))
            self.qb, self.ta = qi + bias, ctx.t
            self.tn = ctx.t + self.every
            if self.verbose and int((ctx.t - self.t0) / 0.4) != int((ctx.t - self.t0 - self.every) / 0.4):
                print(f"SLIDEPICK rake {self.state} t={ctx.t - self.t0:.2f} oh={1e3 * g['overhang']:.0f} tip-far={1e3 * dbg[0]:.0f} tipz={1e3 * dbg[1]:.0f} "
                      f"cmd-far={1e3 * (cur[0] - (float(g['cxy'] @ self.e[:2]) - g['he'])):.0f} cmdz={1e3 * cur[2]:.0f} ik={1e3 * sol.pos_err_m:.1f}/{math.degrees(sol.rot_err_rad):.0f}deg dq={float(np.abs(self.qb - self.qa).max()):.3f} lean={sum(math.degrees(v) for k, v in self.q_ik.items() if k in ("Spine1_flex", "Spine2_flex", "Chest_flex")):.0f} bias={math.degrees(max(map(abs, self.bias.values()), default=0.0)):.1f} F={FH.link_force(ctx, self.side, self.obj):.1f}", flush=True)
            if self.verbose and self.state == "down" and ctx.t - self.t0 > 2.5 and not getattr(self, "_dbg", 0):
                self._dbg = 1
                _diag(ctx, self, sol)
        g1 = geom(ctx, self.obj, self.e[:2])
        if self.names is not None and g1["overhang"] >= self.over_fn(g1) - 0.002:
            print(f"SLIDEPICK rake done t={ctx.t - self.t0:.2f}s overhang {1e3 * g1['overhang']:.0f} mm tries {self.n_try}", flush=True)
            return Status.DONE
        f = min(1.0, (ctx.t - self.ta + ctx.dt) / self.every)
        write(ctx, dict(zip(self.names, self.qa + f * (self.qb - self.qa))))
        if ctx.t - self.t0 > self.T or (self.state == "fail" and ctx.t - self.ta > 1.0):
            return Status.DONE
        return Status.RUNNING


def slide_pick_steps(side, obj, *, after=None, over=None, lift=0.13, hold_s=2.0, carry=(-0.20, 0.0, 0.0), F_goal=None, inset=0.025,
                     trunk=True, key=None, T_rake=None, end_hold_s=3.0, via_back=0.16, pinch_kw=None, rake=True, mode=None, min_over=0.008, loop=True, rake_kw=None, headings=None, place=None, inset_frac=0.6):
    """Steps: reach over the object -> rake it to the nearest table edge until it overhangs `over` (default
    min(35 mm, 45 % of its depth)) -> back off -> thumb-under edge pinch (flatpinch's thumb-under recipe) -> lift -> carry.
    Returns (steps, key); blackboard[key]: rake plan, blackboard[key + '_fp_plan']: the pinch plan."""
    from . import edgepinch as EP
    from . import pickplace as PP
    key = key or f"slidepick_{side}_{obj}"
    L = side
    n = lambda s: f"{key}_{s}"

    def over_m(g):
        return over if over is not None else min(0.035, 0.9 * g["he"])

    def st(ctx):
        bb = ctx.blackboard
        if key not in bb:
            b = plan_rake(ctx, side, obj, trunk=trunk, mode=mode)
            g, P = b["g"], b["pose"]
            travel = max(0.0, over_m(g) - g["overhang"]) + 0.035
            via = Pose(np.array([P.p[0], 0, 0]) * 0 + P.p * np.array([1, 0, 0]) + (g["edge_s"] + via_back) * g["e"] * np.array([1, 1, 0])
                       + UP * max(P.p[2] + 0.02, g["zt"] + 0.15), P.R) if abs(g["e"][1]) > 0.5 else Pose(P.p + 0.12 * UP, P.R)
            pre = Pose(P.p + 0.06 * UP, P.R)
            nk = max(2, int(math.ceil(travel / 0.03)))
            drag = [Pose(P.p + g["e"] * travel * (i + 1) / nk, P.R) for i in range(nk)]
            ch = FH.chain(ctx, side, [via, pre, P] + drag, [b["hq"]] * (3 + nk), b["ko"], trunk=trunk)
            b["reach"], b["drag"], b["travel"] = [c[0] for c in ch[:3]], [c[0] for c in ch[3:]], travel
            print(f"SLIDEPICK travel {1e3 * travel:.0f} mm knots {3 + nk}", flush=True)
            bb[key] = b
        return bb[key]

    def there(ctx):
        g = geom(ctx, obj, st(ctx)["g"]["e"][:2])
        return g["overhang"] >= over_m(g)

    def up_knots(ctx):                                  # fingers straight up 4 cm, then the pinch takes over
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        W = k.wrist(side)
        k.sync(ctx.obs["mj_qpos"])
        b = st(ctx)
        ch = FH.chain(ctx, side, [Pose(W.p + 0.04 * UP, W.R)], [b["hq"]], b["ko"], trunk=trunk)
        return [c[0] for c in ch]

    def plan_fn(ctx):
        bb = ctx.blackboard
        if key + "_fp_plan" not in bb:
            g = geom(ctx, obj, st(ctx)["g"]["e"][:2]) if rake else geom(ctx, obj)
            c = np.array([g["cxy"][0], g["cxy"][1], g["zt"] + 0.5 * g["H"]]) + g["e"] * (g["he"] - min(inset, inset_frac * max(g["overhang"], 0.004)))
            kw = dict(thick=g["H"], g_thumb=0.008, g_fing=0.022, fingers=2, headings=headings or ((-45, -30, -15) if side == "R" else (45, 30, 15)), tilts=(50, 65, 80),
                      shape=PP.PinchShape.of(ctx, side), close_frame=True, hits=True, hand_table_m=-0.004, table_clear=0.006,
                      back=0.07, level=True, trunk=trunk, key=key + "_fp")
            kw.update(pinch_kw or {})
            p = FP.plan_edge(ctx, side, obj, c, [0, 0, -1], -g["e"], **kw)
            print(f"SLIDEPICK pinch overhang {1e3 * g['overhang']:.0f} mm c {np.round(c, 3).tolist()} err {1e3 * p['best']['err']:.1f} mm "
                  f"hd {p['best']['hd']} tl {p['best']['tl']}", flush=True)
        return bb[key + "_fp_plan"]

    def Fg(ctx):
        m = float(ctx.info["constants"]["objects"][obj].get("mass", 0.05))
        return F_goal if F_goal is not None else float(np.clip(4.0 * m * G, 2.0, 10.0))

    steps = []
    kw0 = dict(after=after) if after else {}
    prev = after
    if rake:
        steps += [Step(n("reach"), FH.JointPath(side, lambda c: st(c)["reach"][:2] if loop else st(c)["reach"], T=2.4, name=n("reach")), lane=L, **kw0),
                  Step(n("rake"), Rake(side, obj, st, over_m, trunk=trunk, name=n("rake"), **(rake_kw or {})) if loop else
                       FH.JointPath(side, lambda c: st(c)["drag"], T=T_rake or 2.0, until=there, name=n("rake")), lane=L, after=n("reach")),
                  Step(n("up"), FH.JointPath(side, up_knots, T=0.5, name=n("up")), lane=L, after=n("rake"))]
        prev = n("up")
    def enough(ctx):                                    # never send the thumb-under pinch at an object still on the table
        ok = geom(ctx, obj, st(ctx)["g"]["e"][:2] if rake else None)["overhang"] >= min_over or (key + "_fp_plan") in ctx.blackboard
        if not ok and not ctx.blackboard.get(key + "_fail"):
            ctx.blackboard[key + "_fail"] = "overhang"
            print("SLIDEPICK FAIL: overhang below min_over after the rake; pinch skipped", flush=True)
        return ok
    ps = FP.pinch_lift_steps(side, obj, plan_fn, key=key + "_fp", lift=lift, hold_s=hold_s, F_goal=2.0, set_back=False, T_slide=1.2, after=prev)
    ps[0].when = enough
    hold = next(x.skill for x in ps if x.name == f"{L}_grip")
    _hs = hold.start

    def _start(ctx):
        _hs(ctx)
        hold.F_goal = Fg(ctx)
    hold.start = _start

    def pt(ctx):
        return EP.obj_point(obj, plan_fn(ctx)["c_loc"])(ctx)

    def carry_wp(ctx):
        return [pt(ctx) + np.asarray(carry, float)]
    steps += ps
    steps.append(Step(n("carry"), EP.CartPath(L, carry_wp, T=1.8, point=pt, hold_s=end_hold_s), lane=L, after=f"{L}_lift"))
    if place is not None:                               # controlled set-down + release (flatpinch.edge_place_steps: the piece is
        steps += FP.edge_place_steps(side, obj, plan_fn, key=key + "_fp", after=n("carry"), **(place if isinstance(place, dict) else {}))   # laid over the table edge it was taken from, thumb drops away)
    return steps, key


class Monitor(Skill):
    """Log lane: overhang, rise, table force on the hand, thumb / finger force on the object, in-hand drift since the
    object was first 20 mm up. Result in blackboard[key + '_mon']."""
    name = "slidepick_mon"
    claims = ()

    def __init__(self, side, obj, key, every=0.5, T=30.0):
        self.side, self.obj, self.key, self.every, self.T = side, obj, key, every, T
        self.timeout_s = T + 5

    def start(self, ctx):
        self.t0 = self.tn = ctx.t
        self.X, self.z0, self.dmax, self.amax, self.zmax, self.ftmax, self.p_up = None, None, 0.0, 0.0, 0.0, 0.0, None
        self.hmax, self.fmin, self.rel, self.R0, self.p_rel, self.d_hold = 0.0, [9e9, 9e9], None, None, None, (0.0, 0.0)

    def step(self, ctx):
        from . import edgepinch as EP
        o = ctx.scene.obj(self.obj)
        p = np.asarray(o.pos, float)
        self.z0 = float(p[2]) if self.z0 is None else self.z0
        dz = float(p[2]) - self.z0
        ft = FK.table_force(ctx, self.side)
        self.ftmax = max(self.ftmax, ft)
        dm = da = float("nan")
        on_tab = any((self.obj in (c["a"], c["b"])) and ("table" in c["a"] or "table" in c["b"]) for c in ctx.obs["contacts"])
        if self.X is None and dz > 0.003 and not on_tab:      # baseline = the first tick the object is clear of the table
            self.X, self.p_up = inhand.measure(ctx, self.side, self.obj), p.copy()
        if self.X is not None:
            R, x = inhand.measure(ctx, self.side, self.obj)[:2]
            dm = 1e3 * float(np.linalg.norm(x - self.X[1]))
            da = math.degrees(math.acos(float(np.clip((np.trace(self.X[0].T @ R) - 1) / 2, -1, 1))))
            self.dmax, self.amax, self.zmax = max(self.dmax, dm), max(self.amax, da), max(self.zmax, dz)
        self.R0 = np.asarray(o.R, float).copy() if self.R0 is None else self.R0
        if self.X is not None and self.rel is None:
            th, fi, nf = EP.side_forces(ctx, self.side, self.obj)
            if dz > 0.05:                                    # held in the air: carry distance, weakest hold force, drift while held
                self.hmax = max(self.hmax, 1e3 * float(np.linalg.norm((p - self.p_up)[:2])))
                self.fmin = [min(self.fmin[0], th), min(self.fmin[1], fi)]
                self.d_hold = (self.dmax, self.amax)
            if self.zmax > 0.05 and on_tab and th + fi < 0.05 and FH.link_force(ctx, self.side, self.obj) < 0.05:
                self.rel, self.p_rel = ctx.t, p.copy()       # released: back on the table, the hand off it
        if ctx.t >= self.tn or ctx.t - self.t0 > self.T:
            self.tn += self.every
            th, fi, nf = EP.side_forces(ctx, self.side, self.obj)
            if ctx.t - self.t0 > self.T:
                tilt = math.degrees(math.acos(float(np.clip((np.asarray(o.R, float) @ self.R0.T)[2, 2], -1, 1))))
                print(f"SLIDEPICK RESULT {self.obj} lift={1e3 * self.zmax:.0f}mm carry={self.hmax:.0f}mm drift_held={self.d_hold[0]:.1f}mm/{self.d_hold[1]:.1f}deg "
                      f"Fmin_thumb/fing={min(self.fmin[0], 99):.1f}/{min(self.fmin[1], 99):.1f}N Ftab_max={self.ftmax:.0f}N released={'no' if self.rel is None else f'{self.rel:.1f}s'} "
                      f"end: dz={1e3 * dz:.0f}mm tilt={tilt:.1f}deg moved_after_release={'-' if self.p_rel is None else f'{1e3 * float(np.linalg.norm(p - self.p_rel)):.0f}mm'} "
                      f"on_table={on_tab} hand_on_obj={FH.link_force(ctx, self.side, self.obj):.1f}N", flush=True)
            oh = geom(ctx, self.obj)["overhang"] if self.X is None else float("nan")
            hz = 1e3 * float(np.linalg.norm((p - self.p_up)[:2])) if self.p_up is not None else 0.0
            ctx.blackboard[self.key + "_mon"] = dict(drift_mm_max=round(self.dmax, 1), drift_deg_max=round(self.amax, 1), dz_mm=round(1e3 * dz), carry_mm=round(hz))
            print(f"SLIDEPICK MON t={ctx.t:.2f} oh={1e3 * oh:.0f}mm dz={1e3 * dz:.0f}mm xy={hz:.0f}mm Ftab={ft:.1f}(max {self.ftmax:.0f}) thumb={th:.1f} fing={fi:.1f} n={nf} "
                  f"drift={dm:.1f}mm/{da:.1f}deg (max {self.dmax:.1f}/{self.amax:.1f})", flush=True)
        return Status.DONE if ctx.t - self.t0 > self.T else Status.RUNNING
