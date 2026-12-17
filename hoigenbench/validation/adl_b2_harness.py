"""Per-skill harness for the B2 skills (pinch / twist / pour) on the drink_water body and objects.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -m hoigenbench.validation.adl_b2_harness pinch --seeds 0,1,2
    ... twist --pose presented --direction +1 --seeds 0,1,2 [--counter 30]
    ... seat --seeds 0,1,2            (pinch the cap on the table, carry it over the neck, ThreadSeat, screw strokes)
    ... unscrew --seeds 0,10,11 --tag T [--present x,y,z,tilt,toward] [--shape-kw JSON] [--twist-kw JSON]
        (the plan's path -- the library's layers, the plan's tripod, Reach, the plan's TripodPinch,
        TwistStrokes, the plan's lid-off -- recorded as a Log and scored with the drink_water rubric; the bottle pin
        is `pin_mode="grounded"`; results/adl/twist/r2_<T>/)

What is REAL here: the seated SMPL-X body (body v3), its own arm and hand under the PD servos, every contact between
the hand and the objects, the thread mechanism. The skills under test move the body through the policy API only.
What is a RIG (labelled in every result): (1) `PinBody`, a kinematic pin that holds the BOTTLE at a pose (the
stand-in for the other hand's hold; it also plays the other hand's counter-twist as
a yaw of the pinned bottle when asked); (2) the free cap relocated onto the table at reset (an initial condition);
(3) the stand-ins for the library's layers (B2Scene / B2Kin / B2Hand / HReach / HRelease below), written before the
real layers and Reach / Release existed. Nothing touches the objects during an episode but
the hand (and the bottle pin), and the no-glue audit of the compiled model is written with every result.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hoigenbench.skills import _b2util as U
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.executor import Plan, PlanExecutor, Step
from hoigenbench.skills.hand import HandModel, HandShape
from hoigenbench.skills.kin import ARM, TRUNK, IKSolution, Pose
from hoigenbench.skills.scene import ObjectView, SceneModel

OUT = Path(__file__).resolve().parents[2] / "results" / "adl"
D = math.radians
SIDE_LINK = {"L": "Left", "R": "Right"}
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


# =====================================================================================================================
# layer stand-ins (the library's interfaces)
# =====================================================================================================================
class B2Scene(SceneModel):
    def _describe(self, name: str) -> ObjectView:
        objs = self.constants.get("objects") or {}
        c = objs.get(name) or next((v for v in objs.values() if v.get("entity") == name), {})
        pc = self.constants.get("particles") or {}
        mass = float(c.get("mass", 0.1))
        if pc.get("start_container") == name:
            mass += float(pc.get("N", 0)) * float(pc.get("mass_each", 0.0))
        if "R_cap" in c:
            r, h = float(c["R_cap"]), float(c["height"])
            return ObjectView(name, "cap", mass, h, np.array([[0.0, r], [h, r]]), extra=dict(c))
        if "rim_z" in c:
            r, h = float(c.get("outer_radius", 0.035)), float(c["rim_z"])
            return ObjectView(name, "cylinder", mass, h, np.array([[0.0, r], [h, r]]), extra=dict(c))
        if "shoulder_z" in c:
            r = float(c["radius"])
            prof = np.array([[0.0, r], [float(c["shoulder_z"]), r], [float(c["mouth_z"]), float(c.get("neck_radius", r))]])
            return ObjectView(name, "cylinder", mass, float(c.get("height", c["mouth_z"])), prof, extra=dict(c))
        return ObjectView(name, "unknown", mass, float(c.get("height", 0.1)), np.array([[0.0, 0.03], [0.1, 0.03]]), extra=dict(c))

    def support_z(self, xy) -> float:
        poly = np.asarray(self.constants["table"].get("polygon", []), float)
        if len(poly) >= 3:
            x, y = float(xy[0]), float(xy[1])
            if poly[:, 0].min() <= x <= poly[:, 0].max() and poly[:, 1].min() <= y <= poly[:, 1].max():
                return self.table_z
            return 0.0
        return self.table_z

    def _inside(self, container: str) -> np.ndarray:
        P = self.particles
        if P is None or not len(P):
            return np.zeros(0, bool)
        o = self.obj(container)
        prof = np.asarray((o.extra or {}).get("interior_profile", o.profile), float)
        R = U.quat_to_mat(o.quat)
        loc = (np.asarray(P, float) - o.pos) @ R
        z = loc[:, 2]
        r = np.interp(z, prof[:, 0], prof[:, 1])
        return (z >= prof[0, 0] - 0.004) & (z <= prof[-1, 0] + 0.004) & (np.hypot(loc[:, 0], loc[:, 1]) <= r + 0.001)

    def particles_inside(self, container: str) -> int:
        return int(self._inside(container).sum())

    def fill_fraction(self, container: str) -> float:
        from hoigenbench.sim.objects._geom import fill_height
        o = self.obj(container)
        c = o.extra or {}
        n = self.particles_inside(container)
        v_p = float((self.constants.get("particles") or {}).get("v_p", 2.8e-7))
        prof = c.get("interior_profile")
        H = float(c.get("inner_height", o.height))
        if not prof or n == 0:
            return 0.0
        return float(fill_height(n * v_p, prof) / H)


class B2Kin:
    """IK on the private model (hoigenbench.agents.reference.drink_water_scripted.Kin) with joint margins, the
    clavicle kept near neutral (the planning model has no self-collision) and the forearm above the table."""
    CLAV = {"clav_elev": (D(-5), D(5)), "clav_prot": (D(0), D(20))}

    def __init__(self, info: dict):
        import mujoco
        from hoigenbench.agents.reference.drink_water_scripted import Kin
        self.info, self.mj = info, mujoco
        self.k = Kin(info)
        self.names = list(info["actuator_names"])
        self.index = {n: i for i, n in enumerate(self.names)}
        self.table_z = float(info["constants"]["table"]["z_top"])
        self.q_meas = self.k.d.qpos.copy()
        for side in ("L", "R"):
            for j, (lo, hi) in self.CLAV.items():
                i = self.k.idx[f"{side}_{j}"]
                self.k.jlo[i], self.k.jhi[i] = max(self.k.jlo[i], lo), min(self.k.jhi[i], hi)
        self.trunk_names = [n for n in TRUNK if n in self.k.idx]
        self.jacp, self.jacr = np.zeros((3, self.k.m.nv)), np.zeros((3, self.k.m.nv))

    def sync(self, mj_qpos) -> None:
        self.q_meas = np.asarray(mj_qpos, float).copy()
        self.k.sync(self.q_meas)

    def set_commanded(self, targets) -> None:
        """Arms and hands at their commanded targets, the trunk and root as measured."""
        self.k.d.qpos[:] = self.q_meas
        t = np.asarray(targets, float)
        for i, n in enumerate(self.names):
            qa = self.k.qadr[i]
            if qa >= 0 and n not in self.trunk_names and not n.startswith(("Spine", "Chest", "Neck", "Head", "R_hip", "L_hip",
                                                                            "R_knee", "L_knee", "R_ankle", "L_ankle", "R_toe", "L_toe")):
                self.k.d.qpos[qa] = t[i]
        self.k.fk()

    def wrist(self, side: str) -> Pose:
        p, R = self.k.body(f"{SIDE_LINK[side]}Hand")
        return Pose(p, R)

    def site(self, name: str) -> np.ndarray:
        return self.k.body(name)[0]

    def _dls(self, tasks, joints, q_nom, w_nom, iters, margin, step=0.15, damping=1e-4):
        from scipy.spatial.transform import Rotation as Rot
        k, m, d = self.k, self.k.m, self.k.d
        ids = np.array([k.idx[j] for j in joints])
        qa, da = k.qadr[ids], k.dadr[ids]
        lo = np.maximum(k.jlo[ids], k.lo[ids]) + margin
        hi = np.minimum(k.jhi[ids], k.hi[ids]) - margin
        bad = lo > hi
        mid = 0.5 * (lo + hi)
        lo[bad], hi[bad] = mid[bad] - 1e-3, mid[bad] + 1e-3
        pe = re = np.inf
        for _ in range(iters):
            rows, es, pes, res_ = [], [], [0.0], [0.0]
            for t in tasks:
                if t[0] == "pos":
                    _, body, loc, tgt, w = t
                    b = m.body(body).id
                    p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(loc, float)
                    e = np.asarray(tgt, float) - p
                    self.mj.mj_jac(m, d, self.jacp, None, p, b)
                    rows.append(w * self.jacp[:, da]); es.append(w * e); pes.append(float(np.linalg.norm(e)))
                else:
                    _, body, Rt, w = t
                    b = m.body(body).id
                    e = Rot.from_matrix(np.asarray(Rt) @ d.xmat[b].reshape(3, 3).T).as_rotvec()
                    self.mj.mj_jacBody(m, d, None, self.jacr, b)
                    rows.append(w * self.jacr[:, da]); es.append(w * e); res_.append(float(np.linalg.norm(e)))
            pe, re = max(pes), max(res_)
            J, e = np.vstack(rows), np.concatenate(es)
            if float(np.linalg.norm(e)) < 1e-6:
                break
            q = d.qpos[qa].copy()
            Jm = J.copy()
            for _p in range(2):                      # limit projection: joints pushing into a limit drop out
                H = Jm.T @ Jm + damping * np.eye(len(joints))
                g = Jm.T @ e
                if q_nom is not None:
                    H += w_nom * np.eye(len(joints)); g += w_nom * (q_nom - q)
                dq = np.clip(np.linalg.solve(H, g), -step, step)
                blocked = ((q <= lo + 1e-9) & (dq < 0)) | ((q >= hi - 1e-9) & (dq > 0))
                if not blocked.any():
                    break
                Jm[:, blocked] = 0.0
            d.qpos[qa] = np.clip(q + dq, lo, hi)
            k.fk()
        return pe, re

    def solve(self, side: str, goal: Pose, *, trunk: bool = False, keep_out=None, q_nom=None, w_rot: float = 0.4,
              margin_deg: float = 4.0, iters: int = 150, extra_points=None, table_clear: float = 0.015,
              w_nom: float = 1e-3, seed: dict | None = None) -> IKSolution:
        S = SIDE_LINK[side]
        joints = [f"{side}_{j}" for j in ARM] + (self.trunk_names if trunk else [])
        k = self.k
        if seed:                                       # start the descent from this posture (branch choice)
            k.set_joints({j: v for j, v in seed.items() if j in k.idx})
        q0 = k.get(joints)
        nom = q0 if q_nom is None else np.array([q_nom.get(j, q0[i]) for i, j in enumerate(joints)])
        tasks = [("pos", f"{S}Hand", (0, 0, 0), goal.p, 1.0), ("rot", f"{S}Hand", goal.R, w_rot)]
        for (body, loc, tgt, w) in (extra_points or []):
            tasks.append(("pos", body, loc, tgt, w))
        margin = D(margin_deg)
        pe, re = self._dls(tasks, joints, nom, w_nom, iters, margin)
        # the forearm above the table (only for a wrist goal above it, and only for forearm points over the table's
        # footprint: the arm starts on the lap, under the table): push the points below table_z + clearance up
        viol = 0.0
        for _ in range(2 if goal.p[2] > self.table_z + 0.01 else 0):
            pe_, Re = k.body(f"{S}ForeArm")
            pw, _ = k.body(f"{S}Hand")
            lw = Re.T @ (pw - pe_)
            extra = []
            for f, rad in ((0.3, 0.045), (0.55, 0.04), (0.8, 0.035)):
                x = pe_ + Re @ (f * lw)
                if x[1] < -0.06:
                    continue
                v = self.table_z + table_clear + rad - float(x[2])
                if v > 0:
                    viol = max(viol, v)
                    extra.append(("pos", f"{S}ForeArm", f * lw, x + np.array([0, 0, v + 0.003]), 0.6))
            if not extra:
                break
            pe, re = self._dls(tasks + extra, joints, nom, w_nom, iters, margin)
        q = k.get(joints)
        margins = {}
        for j, v in zip(joints, q):
            i = k.idx[j]
            margins[j] = math.degrees(min(v - k.jlo[i], k.jhi[i] - v))
        return IKSolution(ok=pe < 0.006 and re < D(6), pos_err_m=float(pe), rot_err_rad=float(re),
                          targets={j: float(v) for j, v in zip(joints, q)}, margins=margins, keepout_violation_m=viol)

    def reachable(self, side: str, goal: Pose, trunk: bool = False, **kw) -> IKSolution:
        q = self.k.d.qpos.copy()
        sol = self.solve(side, goal, trunk=trunk, **kw)
        self.k.d.qpos[:] = q
        self.k.fk()
        return sol

    def default_keep_outs(self, scene, side: str):
        return []

    def jacobian_step(self, side: str, dp, dR=None) -> dict:
        S = SIDE_LINK[side]
        joints = [f"{side}_{j}" for j in ARM]
        k = self.k
        ids = np.array([k.idx[j] for j in joints])
        da = k.dadr[ids]
        b = k.m.body(f"{S}Hand").id
        self.mj.mj_jacBody(k.m, k.d, self.jacp, self.jacr, b)
        J = np.vstack([self.jacp[:, da], 0.4 * self.jacr[:, da]])
        e = np.concatenate([np.asarray(dp, float), 0.4 * (np.zeros(3) if dR is None else np.asarray(dR, float))])
        dq = np.linalg.solve(J.T @ J + 1e-4 * np.eye(len(joints)), J.T @ e)
        return dict(zip(joints, dq))


class B2Shape(HandShape):
    """Tripod (grasping type 14) / pad pinch (9) shapes as one closure scalar, through hoigenbench.grasping; shapes
    are memoised (a preload / roll solve costs 10-20 ms)."""

    def __init__(self, kind: str, side: str, radius: float, options: dict):
        from hoigenbench import grasping as G
        self.G = G
        self.gtype = 14 if kind == "tripod" else 9
        chans = ("thumb", "index", "middle") if kind == "tripod" else ("thumb", "index")
        super().__init__(kind=kind, side=side, radius=float(radius), options=dict(options),
                         channels=tuple(f"{side}_{c}" for c in chans),
                         idle=tuple(f"{side}_{c}" for c in ("thumb", "index", "middle", "ring", "little") if c not in chans))
        self.preload = tuple(options.get("preload", (0.004, 0.004)))
        self.h = float(options.get("h", 0.011))
        self.tilt = {k: options[k] for k in ("axis_tilt_deg", "axis_tilt_dir_deg") if k in options}
        self._cache: dict = {}
        self.q_open = G.shape(self.gtype, side, self.radius + 0.012, close=0.0, **self._kw())
        self.q_pre = G.shape(self.gtype, side, self.radius, close=0.0, **self._kw())
        self.q_touch = G.shape(self.gtype, side, self.radius, close=1.0, **self._kw())

    def _kw(self):
        kw = dict(self.tilt)
        if self.gtype == 14:
            kw["h"] = self.h
        return kw

    def at(self, a: float, roll: float | None = None) -> dict:
        a = float(a)
        if a <= 0.0:
            return U.blend_targets(self.q_open, self.q_pre, 1.0 + max(a, -1.0))
        if a <= 1.0 and roll is None:
            return U.blend_targets(self.q_pre, self.q_touch, a)
        key = (round(min(a, 2.0), 2), None if roll is None else round(float(roll), 2))
        q = self._cache.get(key)
        if q is None:
            s = min(max(a - 1.0, 0.0), 1.0)
            pre = (self.preload[0] * s, self.preload[1] * s)
            kw = dict(self._kw())
            if self.gtype == 14:
                kw["preload"] = pre
                if roll is not None:
                    kw["roll"] = float(np.clip(roll, -1, 1))
                q = self.G.shape(14, self.side, self.radius, close=1.0, **kw)
                q = self.G.clamp_thumb(q, envelope=self.G.envelope_for(14))
            else:
                q = self.G.shape(self.gtype, self.side, self.radius, close=1.0, squeeze=0.25 * s, **kw)
            self._cache[key] = q
        return dict(q)

    def thumb_ok(self, q: dict) -> tuple[bool, list]:
        return self.G.thumb_comfort(q, gtype=self.gtype)

    def wrist_for(self, obj, region=(0.011, 0.0), standoff: float = 0.0) -> Pose:
        h, az = region
        a = self.G.approach(self.gtype, self.side, obj.axis, obj.base, self.radius, region=(h, az or 0.0),
                            standoff=float(standoff), **self.tilt)
        self.approach_dir_local = a.R.T @ a.direction
        return Pose(np.asarray(a.pre_pos if standoff > 0 else a.pos, float), np.asarray(a.R, float))


class B2Hand(HandModel):
    def __init__(self, info: dict, side: str):
        super().__init__(info, side)
        from hoigenbench.agents.reference import grasps as RG
        RG.set_subject(info["constants"].get("subject") or info.get("subject"))

    def shape(self, kind: str, radius: float, **options) -> HandShape:
        if kind in ("tripod", "pinch"):
            return B2Shape(kind, self.side, radius, options)
        raise NotImplementedError(f"B2 harness: shape {kind!r} (wraps are not in this harness)")

    def relaxed(self) -> dict:
        init = np.asarray(self.info["init_targets"], float)
        return {n: float(init[i]) for i, n in enumerate(self.info["actuator_names"])
                if n.startswith(self.prefix) and n.split("_")[1] in ("thumb", "index", "middle", "ring", "little")}


# =====================================================================================================================
# harness skills (stand-ins for Reach / Release)
# =====================================================================================================================
class HReach(Skill):
    """Over-the-table-edge reach to a wrist pose with the hand opening to the shape's preshape (harness stand-in)."""
    name = "h_reach"

    def __init__(self, side: str, goal, shape, T: float | None = None, lift: float = 0.20, a_open: float = -0.3,
                 trunk: bool = False, timeout_s: float = 8.0):
        self.side, self.goal, self.shape, self.T, self.lift, self.a_open, self.trunk = side, goal, shape, T, lift, a_open, trunk
        self.timeout_s = timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())

    def start(self, ctx: SkillContext) -> None:
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        g = self.goal(ctx)
        d = float(np.linalg.norm(g.p - w.p))
        T = self.T or (0.7 + 2.4 * d)
        self.track = U.PoseTrack(w.p, w.R)
        if w.p[2] < ctx.scene.table_z + 0.03:          # from the lap: up and out past the table edge first
            via = np.array([0.5 * (w.p[0] + g.p[0]), min(-0.10, g.p[1] - 0.15), ctx.scene.table_z + self.lift])
            R_via = U.ex(0.5 * U.rv(g.R @ w.R.T)) @ w.R
            self.track.add(ctx.t, 0.55 * T, p=via, R=R_via, label="up")
            self.t_end = self.track.add(ctx.t + 0.3 * T, 0.7 * T, p=g.p, R=g.R, label="reach")
        else:
            self.t_end = self.track.add(ctx.t, T, p=g.p, R=g.R, label="reach")
        a0 = float(ctx.blackboard.get("hand_a", -1.0))
        self.a = U.ScalarTrack(a0)
        self.a.add(ctx.t, 0.4 * T, self.a_open)
        self.a.add(ctx.t + 0.6 * T, 0.35 * T, 0.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)

    def step(self, ctx: SkillContext) -> Status:
        p, R = self.track.at(ctx.t)
        sol = U.solve_arm(ctx, self.side, p, R, trunk=self.trunk)
        U.apply_targets(ctx, sol.targets)
        U.apply_targets(ctx, self.shape.at(self.a.at(ctx.t)))
        U.set_efforts(ctx, self.shape.channels, 0.3)
        U.set_efforts(ctx, self.shape.idle, 0.1)
        p_m, _ = U.hand_pose(ctx, self.side)
        arrived = float(np.linalg.norm(p_m - self.track.p_end)) <= 0.012
        if (ctx.t >= self.t_end - 0.1 and arrived) or ctx.t >= self.t_end + 1.0:
            ctx.blackboard["hand_a"] = 0.0
            ctx.mark(skill=self.name, event="done", err_mm=1e3 * float(np.linalg.norm(p_m - self.track.p_end)))
            return Status.DONE
        return Status.RUNNING


class HRelease(Skill):
    """Open the pinch radially (preload off first), then back the hand off along the object's axis (harness)."""
    name = "h_release"

    def __init__(self, side: str, obj: str, shape, back_off: float = 0.04, T: float = 0.35, timeout_s: float = 3.0):
        self.side, self.obj, self.shape, self.back_off, self.T, self.timeout_s = side, obj, shape, back_off, T, timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")

    def start(self, ctx: SkillContext) -> None:
        a0 = float(ctx.blackboard.get(f"pinch_a_{self.obj}", 1.15))
        self.a = U.ScalarTrack(a0)
        self.a.add(ctx.t, 0.12, 1.0)
        self.a.add(ctx.t + 0.1, self.T, -0.3)
        self.bal = ctx.blackboard.get(f"finger_balance_{self.obj}")
        self.q_contact = ctx.blackboard.get(f"q_contact_{self.obj}")
        self.alpha0 = float(ctx.blackboard.get(f"pinch_alpha_{self.obj}", 1.0))
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        axis = U.unit(ctx.scene.obj(self.obj).axis)
        self.track = U.PoseTrack(w.p, w.R)
        self.t_end = self.track.add(ctx.t + 0.3, 0.5, p=w.p + axis * self.back_off)
        ctx.cmd.stiff(f"{self.side}_arm", 0.8)

    def step(self, ctx: SkillContext) -> Status:
        a = self.a.at(ctx.t)
        q = self.shape.at(a)
        if a > 1.0 and self.bal is not None and self.q_contact:      # unload from the regulated depth, balanced
            q = self.bal.apply(self.q_contact, q, self.alpha0, self.side)
        U.apply_targets(ctx, q)
        U.set_efforts(ctx, self.shape.channels, 0.3)
        p, R = self.track.at(ctx.t)
        sol = U.solve_arm(ctx, self.side, p, R)
        U.apply_targets(ctx, sol.targets)
        if ctx.t >= self.t_end and not U.hand_links_on(ctx, self.side, self.obj, 0.05):
            ctx.blackboard["hand_a"] = -0.3
            return Status.DONE
        return Status.RUNNING


class HWait(Skill):
    name = "h_wait"

    def __init__(self, T: float):
        self.T = T
        self.claims = ()

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


# =====================================================================================================================
# rigs
# =====================================================================================================================
class PinBody:
    """RIG: holds a free body at a pose by writing its free joint every physics step (the stand-in for the other
    hand's hold). `state["yaw"]` (rad, about the body's own axis) plays the other hand's counter-twist."""

    def __init__(self, body: str, pos, quat):
        self.body, self.pos, self.quat = body, np.asarray(pos, float), np.asarray(quat, float)
        self.state = {"yaw": 0.0, "yaw_rate": 0.0}

    def bind(self, model, data):
        import mujoco
        j = model.body_jntadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body)]
        self.qa, self.va = model.jnt_qposadr[j], model.jnt_dofadr[j]

    def reset(self, model, data):
        self.before_step(model, data)

    def pose(self):
        from hoigenbench.sim.objects._geom import quat_mul, quat_z
        return self.pos, quat_mul(self.quat, quat_z(self.state["yaw"]))

    def before_step(self, model, data):
        p, q = self.pose()
        data.qpos[self.qa:self.qa + 3] = p
        data.qpos[self.qa + 3:self.qa + 7] = q
        data.qvel[self.va:self.va + 6] = 0.0
        data.qvel[self.va + 5] = self.state["yaw_rate"]

    def after_step(self, model, data):
        pass

    def extra(self, model, data):
        return {"rig_pin_yaw": float(self.state["yaw"])}

    def constraint_contacts(self, model, data):
        return []

    def get_state(self, model, data):
        return dict(self.state)

    def set_state(self, model, data, state):
        self.state.update(state)


class RigCounterTwist(Skill):
    """RIG: the other hand's counter-twist played by the bottle pin (the product skill twist.CounterTwist drives a
    real arm; this one just turns the pinned bottle against the stroke and back once the twisting hand is off)."""
    name = "rig_counter_twist"

    def __init__(self, pin: PinBody, deg: float, lid: str, return_T: float = 0.5):
        self.pin, self.deg, self.lid, self.return_T = pin, float(deg), lid, return_T
        self.claims = ()

    def start(self, ctx):
        self.ang = U.ScalarTrack(0.0)
        self.loaded = False
        ctx.blackboard[f"counter_twist_deg_{self.lid}"] = self.deg

    def step(self, ctx):
        ph = ctx.blackboard.get("stroke_phase")
        if ph == "loaded" and not self.loaded:
            self.loaded = True
            self.ang.add(ctx.t, float(ctx.blackboard.get("stroke_T", 0.7)), self.ang.x_end - self.deg)
        elif ph in ("back", "approach", "idle", "done") and self.loaded:
            self.loaded = False
            self.ang.add(ctx.t, self.return_T, 0.0)
        y0 = self.pin.state["yaw"]
        y = D(self.ang.at(ctx.t))
        self.pin.state["yaw"], self.pin.state["yaw_rate"] = y, (y - y0) / ctx.dt
        return Status.RUNNING


# =====================================================================================================================
# scene building
# =====================================================================================================================
def tilt_quat(tilt_deg: float, toward_deg: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    d = np.array([math.cos(D(toward_deg)), math.sin(D(toward_deg)), 0.0])
    q = Rot.from_rotvec(np.cross([0, 0, 1], d) * D(tilt_deg)).as_quat()
    return np.r_[q[3], q[:3]]


PRESENT_P = np.array([-0.02, 0.0, 0.78])          # the assisted reference's presentation pose (bottle base)
PRESENT_Q = tilt_quat(60.0, -45.0)
TABLE_BOTTLE_XY = (0.02, 0.16)                     # a bottle standing on the table in front of the right shoulder


def seed_offsets(seed: int) -> dict:
    rng = np.random.default_rng(1000 + seed)
    return {"dxy": rng.uniform(-0.01, 0.01, 2), "yaw": rng.uniform(-math.pi, math.pi), "dz_present": rng.uniform(-0.01, 0.01)}


def make_env(kind: str, seed: int = 0, water: bool = False, duration: float = 30.0, workdir=None, cap_spot=(0.17, 0.12),
             bottle_pose: str = "presented", objects_v2: bool = False, bottle_custom=None, pin_mode: str = "write"):
    """kind: 'cap_table' (free cap on the table, bottle engaged=false on the table), 'cap_bottle' (cap screwed on the
    pinned bottle), 'seat' (free cap on the table + pinned bottle to re-cap). Returns (env, rigs, meta)."""
    import mujoco
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    objs = copy.deepcopy(task.spec["scene"]["objects"])
    so = seed_offsets(seed)
    for o in objs:
        if objects_v2:                       # the object-physics option: neck lead-in + smooth walls
            o["params"] = {**o.get("params", {}), "smooth_walls": True, **({"neck_version": 2} if o["type"] == "threaded_bottle" else {})}
        if o["type"] == "threaded_bottle":
            o["params"] = {**o.get("params", {}), "engaged": kind == "cap_bottle"}
            if bottle_pose == "table":
                o["on_table"] = [TABLE_BOTTLE_XY[0] + float(so["dxy"][0]), TABLE_BOTTLE_XY[1] + float(so["dxy"][1])]
    ov = {"scene": {"objects": objs}, "episode": {"duration_s": float(duration), "settle_s": 0.5, "seed": int(seed)}}
    ov = ov if water else no_water_overrides(task, ov)
    env = Env(task, ov, workdir=workdir)
    m, d = env.model, env.data
    rigs = {}
    meta = {"kind": kind, "seed": seed, "water": water, "objects_v2": objects_v2,
            "offsets": {k: np.asarray(v).tolist() for k, v in so.items()}}
    if kind in ("cap_bottle", "seat", "cap_mouth"):
        if bottle_pose == "presented":
            p = PRESENT_P + np.array([0.0, 0.0, so["dz_present"]])
            q = PRESENT_Q
        elif bottle_pose == "custom":            # (x, y, z, tilt_deg, toward_deg): e.g. the plan's work spot
            x, y, z, tilt, toward = bottle_custom
            p = np.array([x, y, z]) + np.array([0.0, 0.0, so["dz_present"]])
            q = tilt_quat(tilt, toward) if tilt else np.array([1.0, 0, 0, 0])
        else:
            ob = next(o for o in objs if o["type"] == "threaded_bottle")
            p = np.array([ob["on_table"][0], ob["on_table"][1], float(env.info["constants"]["table"]["z_top"])])
            q = np.array([1.0, 0, 0, 0])
        pin = PinBody("bottle", p, q)
        pin.bind(m, d)
        env.hooks.append(pin)
        rigs["pin"] = pin
        meta["rig_bottle_pin"] = {"pos": p.tolist(), "quat": np.asarray(q).tolist(), "pose": bottle_pose, "mode": pin_mode}
        if pin_mode == "grounded":
            # RIG fix: PinBody rewrites the bottle's pose every physics step, but inside each step the
            # bottle is free, so its weight (2.7 N with the fill) hung on the engaged cap's weld and from there on the
            # pinching pads, using up their friction cones (a pinned-rig artefact, here on the cap: weld
            # force median 1.9 N / max 11 N during a stroke and the seated cap not breaking at 1.3-2x the Coulomb
            # torque). Grounded: the bottle subtree is gravity-compensated and 20x as
            # heavy (inertia too), so in-step drift is negligible. The cap (a free body) keeps its own weight.
            import mujoco
            b0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bottle")
            sub = [b for b in range(m.nbody) if b == b0 or _is_descendant(m, b, b0)]
            for b in sub:
                m.body_gravcomp[b] = 1.0
            m.body_mass[b0] *= 20.0
            m.body_inertia[b0] *= 20.0
            meta["rig_bottle_pin"]["grounded_bodies"] = [m.body(b).name for b in sub]
    obs = env.reset()
    jc = m.joint("cap_free")
    qa = m.jnt_qposadr[jc.id]
    va = m.jnt_dofadr[jc.id]
    cc = env.info["constants"]["objects"]["cap"]
    if kind == "cap_bottle":
        # the engaged cap rides with the pinned bottle: put it at its seated pose
        p, q = rigs["pin"].pose()
        R = U.quat_to_mat(q)
        d.qpos[qa:qa + 3] = p + R @ np.array([0, 0, cc["h_seat"]])
        d.qpos[qa + 3:qa + 7] = q
        d.qvel[va:va + 6] = 0.0
    elif kind == "cap_mouth":
        # RIG initial condition: the free (uncaught) cap set down on the mouth 3.5 mm off centre and cocked 4 deg (a
        # person's set-down; at 2 mm / 0 deg the v2 mouth self-centred it and the hook caught it on its own within
        # 0.6 s of settling, before any hand touched it)
        from hoigenbench.sim.objects._geom import quat_mul
        p, q = rigs["pin"].pose()
        R = U.quat_to_mat(q)
        off_mm, tilt_deg = 3.5, 4.0
        off = 1e-3 * off_mm * np.array([math.cos(so["yaw"]), math.sin(so["yaw"]), 0.0])
        d.qpos[qa:qa + 3] = p + R @ (np.array([0, 0, cc["h_free"] + 0.0015]) + off)
        d.qpos[qa + 3:qa + 7] = quat_mul(q, tilt_quat(tilt_deg, math.degrees(so["yaw"]) + 90.0))
        d.qvel[va:va + 6] = 0.0
        meta["cap_mouth_offset_mm"], meta["cap_mouth_tilt_deg"] = off_mm, tilt_deg
    else:
        # RIG initial condition: the free cap upright on the table at the spot (seed-perturbed), not on the bottle
        spot = np.array([cap_spot[0] + so["dxy"][0], cap_spot[1] + so["dxy"][1], env.info["constants"]["table"]["z_top"] + 0.0005])
        from hoigenbench.sim.objects._geom import quat_z
        d.qpos[qa:qa + 3] = spot
        d.qpos[qa + 3:qa + 7] = quat_z(so["yaw"])
        d.qvel[va:va + 6] = 0.0
        meta["cap_spot"] = spot.tolist()
    mujoco.mj_forward(m, d)
    # settle the relocated objects under the initial targets (0.4 s)
    a0 = {"targets": np.asarray(env.info["init_targets"]).copy()}
    for _ in range(24):
        obs = env.step(a0)
    return env, rigs, meta, obs


def _is_descendant(m, b: int, root: int) -> bool:
    while b > 0:
        b = int(m.body_parentid[b])
        if b == root:
            return True
    return False


def audit_env(env) -> dict:
    from hoigenbench.validation.cup_of_water import audit
    try:
        raw = audit(env.model, env, cup="cap")
    except Exception as e:
        return {"ok": None, "error": repr(e)}
    bad = [v for v in raw.get("violations", []) if any(s in v for s in ("Hand", "assist", "mocap", "gravcomp"))
           and "thread" not in v]
    return {"base_audit_ok": raw.get("ok"), "n_violations_total": len(raw.get("violations", [])),
            "hand_or_assist_violations": bad, "note": "bottle-internal thread mechanism violations are the object's own; "
            "the bottle pin (PinBody) is a runtime rig hook, listed under rig_bottle_pin"}


# =====================================================================================================================
# the run loop and metrics
# =====================================================================================================================
KIN_KIND = "lead"          # "lead": the library's hoigenbench.skills.kin.Kin (the plan's runtime; clavicle free, restarts,
                           # keep-outs, wrist range centering); "b2": the stand-in B2Kin (clavicle clamped +-5 / 0-20,
                           # no restarts: it gave 20-30 deg stroke windows where the library's Kin gives 105-120)


def build_ctx(env) -> SkillContext:
    info = env.info
    ctx = SkillContext(info=info, dt=1.0 / float(info["control_hz"]))
    ctx.scene = B2Scene(info)
    if KIN_KIND == "lead":
        from hoigenbench.skills.kin import Kin
        ctx.kin = Kin(info)
        ctx.kin.solve_defaults = {"w_center": 1e-4, "center_joints": ("wrist_flex", "wrist_dev")}   # the plan's defaults
    else:
        ctx.kin = B2Kin(info)
    ctx.hands = {s: B2Hand(info, s) for s in ("L", "R")}
    return ctx


def thumb_q(obs, info, side="R") -> dict:
    jn = info["joint_names"]
    return {f"{side}_{j}": float(obs["qpos"][jn.index(f"{side}_{j}")]) for j in THUMB if f"{side}_{j}" in jn}


class Stills:
    """Primitive-only PNG stills (the hand camera) at step starts and ends, written next to the metrics."""

    def __init__(self, env, out: Path, cams=("hand_right",), every_step: bool = True):
        os.environ.setdefault("MUJOCO_GL", "egl")
        from hoigenbench.report.render import Renderer
        self.env, self.out, self.cams = env, out, cams
        self.ren = Renderer(env.model, 480, 360)
        self.done: set = set()
        self.n = 0

    def shoot(self, label: str) -> None:
        import imageio.v2 as imageio
        if label in self.done or self.n > 40:
            return
        self.done.add(label)
        self.n += 1
        for cam in self.cams:
            try:
                imageio.imwrite(str(self.out / f"still_{label}_{cam}.png"), self.ren.render(self.env.data, cam))
            except Exception:
                pass


def run_plan(env, rigs, plan, seconds: float, log, label: str = "", on_tick=None, stills: Stills | None = None) -> tuple[list[dict], dict, SkillContext]:
    """Tick the executor against the Env; returns the per-tick trace, the executor summary and the context."""
    from hoigenbench import grasping as G
    from hoigenbench.sim.env import SimulationError
    ctx = build_ctx(env)
    ex = PlanExecutor(env.info, plan, ctx=ctx)
    last_marks = 0
    info = env.info
    li, oi = info["link_names"], info["object_names"]
    hi = li.index("RightHand")
    obs = env._obs()
    trace = []
    t_wall = time.perf_counter()
    err = None
    n = int(seconds * info["control_hz"])
    for k in range(n):
        ctx.kin.sync(obs["mj_qpos"])
        a = ex.tick(obs)
        if a is None:
            break
        try:
            obs = env.step(a)
        except SimulationError as e:
            err = repr(e)
            log(f"[{label}] {err}")
            break
        cap_i = oi.index("cap")
        R_cap = U.quat_to_mat(obs["obj_quat"][cap_i])
        tip_local = [(R_cap.T @ (np.asarray(obs["link_pos"][li.index(f"RightHand{l}")]) - np.asarray(obs["obj_pos"][cap_i]))).tolist()
                     for l in ("Thumb3", "Index4", "Middle4")] if "RightHandThumb3" in li else None
        tips = U.tip_forces(ctx, "R", "cap")
        jn = info["joint_names"]
        hand_q = {j: float(obs["qpos"][jn.index(j)]) for j in jn if j.startswith("R_") and j.split("_")[1] in ("thumb", "index", "middle")}
        ctx.kin.set_commanded(a["targets"])
        w_cmd = ctx.kin.wrist("R")
        R_meas = U.quat_to_mat(obs["link_quat"][hi])
        wrist_err = {"mm": 1e3 * float(np.linalg.norm(w_cmd.p - np.asarray(obs["link_pos"][hi]))),
                     "deg": math.degrees(float(np.linalg.norm(U.rv(w_cmd.R @ R_meas.T))))}
        ok, inf = U.tripod_state(ctx, "R", "cap", 0.0152)
        tq = thumb_q(obs, info)
        trace.append({
            "t": float(obs["t"]), "hand_p": obs["link_pos"][hi].tolist(), "hand_q": obs["link_quat"][hi].tolist(),
            "cap_p": obs["obj_pos"][cap_i].tolist(), "cap_q": obs["obj_quat"][cap_i].tolist(),
            "bottle_p": obs["obj_pos"][oi.index("bottle")].tolist(), "bottle_q": obs["obj_quat"][oi.index("bottle")].tolist(),
            "tips": [tips.get(f, 0.0) for f in ("thumb", "index", "middle")], "tripod": bool(ok), "gap": inf["gap_deg"],
            "tip_local": tip_local, "finger_q": hand_q, "wrist_err": wrist_err,
            "links_on_cap": U.hand_links_on(ctx, "R", "cap", 0.05), "cap_bottle_N": ctx.scene.contact_force("cap", "bottle"),
            "cap_table_N": ctx.scene.contact_force("cap", "table"), "extra": {k: float(v) for k, v in obs["extra"].items()},
            "thumb_ok": bool(G.thumb_comfort(tq, gtype=14)[0]), "phase": ctx.blackboard.get("stroke_phase"),
            "grip": np.asarray(obs["grip"][:3]).tolist(), "active": [s for s, st in ex.state.items() if st.status == "active"],
        })
        if on_tick is not None:
            on_tick(k, obs, ctx)
        if stills is not None:
            for mk in ctx.log[last_marks:]:
                if mk.get("event") in ("start", "done", "failed", "contact", "caught", "no_catch", "turn", "stroke", "rest", "dropped", "placed", "lost"):
                    stills.shoot(f"{obs['t']:05.2f}_{mk.get('step') or mk.get('skill')}_{mk.get('event')}")
            last_marks = len(ctx.log)
        if k % 120 == 0:
            log(f"[{label}] t={obs['t']:.1f} active={trace[-1]['active']} tips={np.round(trace[-1]['tips'], 1).tolist()} "
                f"cap_z={obs['obj_pos'][cap_i][2]:.3f} extra={ {k: round(v, 3) for k, v in obs['extra'].items()} }")
    summary = {"executor": ex.summary(), "finished": ex.finished, "error": err, "wall_s": time.perf_counter() - t_wall,
               "marks": [m for m in ctx.log if m.get("event") not in ("start",)][-80:], "blackboard": _jsonable(ctx.blackboard)}
    return trace, summary, ctx


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not str(k).startswith("pinch_shape")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return repr(x)


def ldlj(p: np.ndarray, hz: float) -> float | None:
    try:
        from hoigenbench.agents.reference.motion import ldlj as _ldlj
        return float(_ldlj(np.asarray(p, float), hz))
    except Exception:
        return None


def stroke_metrics(trace: list[dict], hz: float, direction: int) -> dict:
    """Rubric-style strokes from the trace: grip episodes (>= 2 of the 3 tips on the cap), the cap's thread rotation
    inside each (direction-signed), productive if >= 45 deg; release gaps (>= 50 ms with no hand link on the cap,
    counter-rotation <= 10 deg); per-stroke wrist turn about the bottle axis, slip and tip forces."""
    if not trace:
        return {}
    t = np.array([r["t"] for r in trace])
    tips = np.array([r["tips"] for r in trace])
    grip = (tips >= 0.5).sum(1) >= 2
    on = np.array([len(r["links_on_cap"]) > 0 for r in trace])
    eng = np.array([r["extra"].get("cap_thread_engaged", 0.0) > 0.5 for r in trace])
    phi = np.array([r["extra"].get("cap_thread_angle", 0.0) for r in trace])
    dphi = np.zeros(len(t))
    dphi[1:] = np.where(eng[1:] & eng[:-1], np.diff(phi), 0.0)
    cphi = np.cumsum(dphi)
    # clean grip episodes: fill gaps < 50 ms
    g = grip.copy()
    i = 0
    while i < len(g):
        if not g[i]:
            j = i
            while j < len(g) and not g[j]:
                j += 1
            if 0 < i and j < len(g) and (j - i) / hz < 0.05:
                g[i:j] = True
            i = j
        else:
            i += 1
    eps = []
    i = 0
    while i < len(g):
        if g[i]:
            j = i
            while j + 1 < len(g) and g[j + 1]:
                j += 1
            eps.append((i, j))
            i = j + 1
        else:
            i += 1
    axis = U.quat_to_mat(trace[0]["bottle_q"])[:, 2]
    strokes = []
    for (a, b) in eps:
        d = float(cphi[b] - cphi[a])
        Rh0, Rh1 = U.quat_to_mat(trace[a]["hand_q"]), U.quat_to_mat(trace[b]["hand_q"])
        wrist = math.degrees(U.angle_about(Rh0, Rh1, axis)) * direction
        cap = math.degrees(d) * direction
        F = tips[a:b + 1]
        strokes.append({"t0": float(t[a]), "t1": float(t[b]), "cap_deg": cap, "wrist_deg": wrist,
                        "slip": (1.0 - cap / wrist) if wrist > 10 else None, "productive": cap >= 45.0,
                        "tip_N_mean": F.mean(0).tolist(), "tip_N_max": F.max(0).tolist(),
                        "tripod_frac": float(np.mean([trace[k]["tripod"] for k in range(a, b + 1)]))})
    prod = [s for s in strokes if s["productive"]]
    gaps = []
    for s0, s1 in zip(prod[:-1], prod[1:]):
        a, b = int(np.searchsorted(t, s0["t1"])) + 1, int(np.searchsorted(t, s1["t0"])) - 1
        if b < a:
            gaps.append({"release_s": 0.0, "counter_deg": 0.0, "valid": False})
            continue
        free = ~on[a:b + 1]
        runs, cur = [], 0
        for f in free:
            cur = cur + 1 if f else 0
            runs.append(cur)
        rel = max(runs) / hz if runs else 0.0
        x = cphi[a - 1:b + 2] * direction
        counter = float(np.max(np.maximum.accumulate(x) - x)) if len(x) else 0.0
        gaps.append({"release_s": rel, "counter_deg": math.degrees(counter),
                     "valid": rel >= 0.05 and counter <= D(10)})
    return {"n_grip_episodes": len(strokes), "n_productive": len(prod), "strokes": strokes, "gaps": gaps,
            "total_cap_deg": math.degrees(float(cphi[-1] - cphi[0])) * direction,
            "thumb_ok_frac_in_grips": float(np.mean([r["thumb_ok"] for r, gg in zip(trace, g) if gg])) if g.any() else None,
            "tripod_frac_in_grips": float(np.mean([r["tripod"] for r, gg in zip(trace, g) if gg])) if g.any() else None}


# =====================================================================================================================
# experiments
# =====================================================================================================================
def tripod_shape(ctx: SkillContext, preload=(0.004, 0.004), h=0.011, **opts) -> HandShape:
    return ctx.hands["R"].shape("tripod", radius=ctx.scene.obj("cap").radius_at(h), h=h, preload=preload, **opts)


def run_pinch(seed: int, out: Path, log=print, seconds: float = 14.0, carry=(-0.12, -0.05), lift: float = 0.05,
              cap_spot=(0.17, 0.12), stills: bool = True, h: float = 0.011, preload=(0.004, 0.004),
              shape_opts: dict | None = None, objects_v2: bool = False, grip_mode: str = "regulator") -> dict:
    """(d) the free-cap harness: reach, tripod pinch, lift 5 cm, carry 14 cm, place upright, release."""
    from hoigenbench.skills.pinch import PinchCarry, TripodPinch
    out.mkdir(parents=True, exist_ok=True)
    env, rigs, meta, obs = make_env("cap_table", seed, workdir=out / "ws", cap_spot=cap_spot, objects_v2=objects_v2)
    meta["audit"] = audit_env(env)
    meta["grip_mode"] = grip_mode
    ctx0 = build_ctx(env)
    ctx0.scene.update(obs)
    shape = tripod_shape(ctx0, preload=preload, h=h, **(shape_opts or {}))
    meta["shape"] = {"h": h, "preload": list(preload), **(shape_opts or {})}
    cap = ctx0.scene.obj("cap")
    az = -90.0                                   # thumb toward the person: the reachable thumb azimuth on a table cap
    goal_pre = lambda c: shape.wrist_for(c.scene.obj("cap"), region=(h, az), standoff=0.07)
    place_xy = np.array(meta["cap_spot"][:2]) + np.array(carry)
    z_t = ctx0.scene.table_z

    def lifted_goal(c):
        o = c.scene.obj("cap")
        return Pose(np.array([o.pos[0], o.pos[1], z_t + lift]), np.eye(3) if o.axis[2] > 0.9 else U.quat_to_mat(o.quat))

    def carry_goal(c):
        return Pose(np.array([place_xy[0], place_xy[1], z_t + lift]), np.eye(3))

    def place_goal(c):
        return Pose(np.array([place_xy[0], place_xy[1], z_t - 0.002]), np.eye(3))

    plan = Plan(
        Step("reach", HReach("R", goal_pre, shape), lane="R"),
        Step("pinch", TripodPinch("R", "cap", shape, grip=0.3, az=az, squeeze=0.3), lane="R", after="reach"),
        Step("lift", PinchCarry("R", "cap", lifted_goal, T=0.8, shape=shape, grip_mode=grip_mode), lane="R", after="pinch"),
        Step("carry", PinchCarry("R", "cap", carry_goal, shape=shape, grip_mode=grip_mode), lane="R", after="lift"),
        Step("place", PinchCarry("R", "cap", place_goal, T=1.0, shape=shape, lower_to_contact=True, grip_mode=grip_mode), lane="R", after="carry"),
        Step("release", HRelease("R", "cap", shape), lane="R", after="place"),
        Step("settle", HWait(0.8), lane="R", after="release"),
    )
    trace, summary, ctx = run_plan(env, rigs, plan, seconds, log, label=f"pinch s{seed}",
                                   stills=Stills(env, out) if stills else None)
    # metrics
    t = np.array([r["t"] for r in trace])
    st = summary["executor"]
    res = {"meta": meta, "seed": seed, "steps": {k: v["status"] for k, v in st.items()}, "error": summary["error"]}
    cap_p = np.array([r["cap_p"] for r in trace])
    cap_axis_z = np.array([U.quat_to_mat(r["cap_q"])[2, 2] for r in trace])
    tips = np.array([r["tips"] for r in trace])

    def win(name):
        s = st.get(name, {})
        if s.get("t_start") is None:
            return None
        a = int(np.searchsorted(t, s["t_start"]))
        b = int(np.searchsorted(t, s["t_end"])) if s.get("t_end") is not None else len(t) - 1
        return slice(a, max(a + 1, b))

    for name in ("pinch", "lift", "carry", "place"):
        w = win(name)
        if w is None:
            continue
        hp = np.array([r["hand_p"] for r in trace[w]])
        res[name] = {"tip_N_mean": tips[w].mean(0).tolist(), "tip_N_max": tips[w].max(0).tolist(),
                     "tripod_frac": float(np.mean([r["tripod"] for r in trace[w]])),
                     "thumb_ok_frac": float(np.mean([r["thumb_ok"] for r in trace[w]])),
                     "ldlj_wrist": ldlj(hp, 60.0) if len(hp) > 20 else None}
    # in-hand slip during the carry: cap position in the hand frame
    w = win("carry")
    if w is not None:
        rel = []
        for r in trace[w]:
            Rh = U.quat_to_mat(r["hand_q"])
            rel.append(Rh.T @ (np.array(r["cap_p"]) - np.array(r["hand_p"])))
        rel = np.array(rel)
        res["carry"]["slip_mm"] = float(np.linalg.norm(rel[-1] - rel[0]) * 1e3)
        res["carry"]["max_cap_speed"] = float(np.max(np.linalg.norm(np.diff(cap_p[w], axis=0), axis=1)) * 60.0)
    end = trace[-1]
    final_xy = np.array(end["cap_p"][:2])
    res["final"] = {"cap_z_above_table": float(end["cap_p"][2] - z_t), "cap_upright": bool(cap_axis_z[-1] > 0.95),
                    "cap_tilt_deg": float(math.degrees(math.acos(float(np.clip(cap_axis_z[-1], -1, 1))))),
                    "place_err_mm": float(np.linalg.norm(final_xy - place_xy) * 1e3),
                    "hand_on_cap": bool(end["links_on_cap"]), "lifted_max_mm": float((cap_p[:, 2].max() - z_t) * 1e3)}
    res["success"] = bool(res["steps"].get("release") == "done" and res["final"]["cap_upright"]
                          and res["final"]["place_err_mm"] < 30 and not res["final"]["hand_on_cap"])
    res["wall_s"] = summary["wall_s"]
    res["marks"] = summary["marks"]
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "trace.json").write_text(json.dumps(trace[::3], default=_jsonable))
    log(f"[pinch s{seed}] success={res['success']} steps={res['steps']} final={res['final']}")
    return res


def run_twist(seed: int, out: Path, log=print, seconds: float = 22.0, direction: int = +1, pose: str = "presented",
              counter: float = 0.0, n_strokes: int = 3, grip: float = 0.3, ratio: float = 1.35, preload=(0.006, 0.006),
              roll: bool = True, h: float = 0.011, shape_opts: dict | None = None, objects_v2: bool = False,
              pinch_a_max: float = 2.5, grasp_dz: float = 0.0, min_tips: int = 3, edge_margin: float = 5.0,
              bottle_custom=None, twist_kw: dict | None = None, prepinch: bool = False) -> dict:
    """(c) cap on the pinned bottle: TwistStrokes unscrewing (direction +1) in n strokes; `counter` > 0 plays the
    other hand's counter-twist on the pin (RIG)."""
    from hoigenbench.skills.twist import TwistStrokes
    out.mkdir(parents=True, exist_ok=True)
    env, rigs, meta, obs = make_env("cap_bottle", seed, workdir=out / "ws", bottle_pose=pose, objects_v2=objects_v2,
                                    bottle_custom=bottle_custom)
    meta["audit"] = audit_env(env)
    meta["rig_counter_twist_deg"] = counter
    meta["twist_kw"] = dict(twist_kw or {})
    meta["kin"] = KIN_KIND
    ctx0 = build_ctx(env)
    ctx0.scene.update(obs)
    shape = tripod_shape(ctx0, preload=preload, h=h, **(shape_opts or {}))
    meta["shape"] = {"h": h, "preload": list(preload), **(shape_opts or {})}
    lid_axis = lambda c: (c.scene.obj("cap").base, c.scene.obj("bottle").axis)
    steps = []
    if prepinch:
        # the plan's path: a reach to the cap (Reach stood in by HReach: over the table edge, trunk allowed), the
        # plan's TripodPinch (touch_hold close at 1 N), then TwistStrokes turning from that pinch
        import inspect
        from hoigenbench.skills.pinch import TripodPinch
        goal_pre = lambda c: shape.wrist_for(c.scene.obj("cap"), region=(h, None), standoff=0.06)
        pkw = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0)
        pkw = {k: v for k, v in pkw.items() if k in inspect.signature(TripodPinch.__init__).parameters}
        steps += [Step("reach", HReach("R", goal_pre, shape, trunk=True), lane="R"),
                  Step("pinch", TripodPinch("R", "cap", shape, **pkw), lane="R", after="reach")]
    steps += [
        Step("twist", TwistStrokes("R", "cap", lid_axis, shape, direction=direction, n_strokes=n_strokes, mate="bottle",
                                   grip=grip, ratio=ratio, roll=roll, pinch_a_max=pinch_a_max, grasp_dz=grasp_dz,
                                   pinch_min_tips=min_tips, edge_margin_deg=edge_margin, **(twist_kw or {})), lane="R",
             **({"after": "pinch"} if prepinch else {})),
        Step("settle", HWait(0.6), lane="R", after="twist"),
    ]
    if counter > 0:
        steps.append(Step("counter", RigCounterTwist(rigs["pin"], counter, "cap"), lane="L",
                          until=lambda c: c.blackboard.get("stroke_phase") == "done"))
    plan = Plan(*steps)
    trace, summary, ctx = run_plan(env, rigs, plan, seconds, log, label=f"twist s{seed}", stills=Stills(env, out))
    sm = stroke_metrics(trace, 60.0, direction)
    st = summary["executor"]
    res = {"meta": meta, "seed": seed, "steps": {k: v["status"] for k, v in st.items()}, "error": summary["error"],
           "pinch_degraded": ctx.blackboard.get("pinch_degraded_cap"),
           "skill_strokes": ctx.blackboard.get("twist_strokes_cap"), "skill_summary": ctx.blackboard.get("twist_summary_cap"),
           "rubric_like": sm, "free_at_end": not bool(trace[-1]["extra"].get("cap_thread_engaged", 1.0)) if trace else None,
           "thread_angle_end_deg": math.degrees(trace[-1]["extra"].get("cap_thread_angle", 0.0)) if trace else None,
           "wall_s": summary["wall_s"], "marks": summary["marks"]}
    hp = np.array([r["hand_p"] for r in trace])
    res["ldlj_wrist_all"] = ldlj(hp, 60.0) if len(hp) > 20 else None
    res["success"] = bool(res["steps"].get("twist") == "done" and (res["free_at_end"] if direction > 0 else True))
    res["exactly_n"] = bool(sm.get("n_productive") == n_strokes)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "trace.json").write_text(json.dumps(trace[::3], default=_jsonable))
    log(f"[twist s{seed}] success={res['success']} productive={sm.get('n_productive')} strokes="
        f"{[(round(s['cap_deg']), round(s['wrist_deg']), s['slip'] and round(s['slip'], 3)) for s in sm.get('strokes', [])]} free={res['free_at_end']}")
    return res


def run_seat(seed: int, out: Path, log=print, seconds: float = 24.0, h: float = 0.008, preload=(0.006, 0.006),
             pose: str = "custom", bottle_custom=(0.04, 0.09, 0.77, 0, 0), az: float = -75.0, push_N: float = 1.0,
             push_N_max: float = 2.0, n_strokes: int = 3, twist_kw: dict | None = None) -> dict:
    """ThreadSeat + screw strokes on neck v2: the free cap rests on the mouth of the pinned bottle (2 mm off), the
    hand reaches, pinches it at the twist force, ThreadSeat aligns / lowers / presses push_N and turns CW until the
    thread catches (drop-in capture only as the labelled fallback), then TwistStrokes(-1) screws it to the seat."""
    from hoigenbench.skills.pinch import TripodPinch
    from hoigenbench.skills.twist import ThreadSeat, TwistStrokes
    out.mkdir(parents=True, exist_ok=True)
    env, rigs, meta, obs = make_env("cap_mouth", seed, workdir=out / "ws", bottle_pose=pose, bottle_custom=bottle_custom)
    meta["audit"] = audit_env(env)
    meta["kin"] = KIN_KIND
    ctx0 = build_ctx(env)
    ctx0.scene.update(obs)
    shape = tripod_shape(ctx0, preload=preload, h=h)
    cc = env.info["constants"]["objects"]["cap"]
    lid_axis = lambda c: (c.scene.obj("cap").base, c.scene.obj("bottle").axis)
    goal_pre = lambda c: shape.wrist_for(c.scene.obj("cap"), region=(h, az), standoff=0.06)
    seated = lambda c: abs(float(c.obs["extra"].get("cap_thread_h", 1.0)) - float(cc["h_seat"])) <= 0.00035 \
        and bool(c.obs["extra"].get("cap_thread_engaged", 0.0))
    plan = Plan(
        Step("reach", HReach("R", goal_pre, shape), lane="R"),
        Step("pinch", TripodPinch("R", "cap", shape, grip=0.3, az=az, region_h=h, F_tip_N=3.5, seek_mm_s=25.0), lane="R", after="reach"),
        Step("seat", ThreadSeat("R", "cap", "bottle", lid_axis, shape, push_N=push_N, push_N_max=push_N_max), lane="R", after="pinch"),
        Step("screw", TwistStrokes("R", "cap", lid_axis, shape, direction=-1, n_strokes=n_strokes, mate="bottle",
                                   done_fn=seated, **(twist_kw or {})), lane="R", after="seat"),
        Step("settle", HWait(0.6), lane="R", after="screw"),
    )
    meta["engaged_at_start"] = bool(obs["extra"].get("cap_thread_engaged", 0.0))
    trace, summary, ctx = run_plan(env, rigs, plan, seconds, log, label=f"seat s{seed}", stills=Stills(env, out))
    sm = stroke_metrics(trace, 60.0, -1)
    t_eng = next((r["t"] for r in trace if r["extra"].get("cap_thread_engaged", 0.0) > 0.5), None)
    t_seat = next((m["t"] for m in summary["marks"] if m.get("skill") == "thread_seat" and m.get("event") == "rest"), None)
    st = summary["executor"]
    end = trace[-1] if trace else {}
    ex = end.get("extra", {})
    res = {"meta": meta, "seed": seed, "steps": {k: v["status"] for k, v in st.items()}, "error": summary["error"],
           "seat_mode": ctx.blackboard.get("seat_mode_cap"), "seat_turn_deg": ctx.blackboard.get("seat_turn_deg"),
           "seat_marks": [m for m in summary["marks"] if m.get("skill") == "thread_seat"],
           "skill_strokes": ctx.blackboard.get("twist_strokes_cap"), "rubric_like": sm,
           "engaged_at_end": bool(ex.get("cap_thread_engaged", 0.0)),
           "h_minus_seat_mm_end": 1e3 * (float(ex.get("cap_thread_h", 0.0)) - float(cc["h_seat"])) if ex else None,
           "thread_angle_end_deg": math.degrees(float(ex.get("cap_thread_angle", 0.0))) if ex else None,
           "wall_s": summary["wall_s"], "marks": summary["marks"]}
    res["caught"] = any(m.get("event") == "caught" for m in res["seat_marks"])
    res["t_engaged"], res["t_seat_rest"] = t_eng, t_seat
    res["caught_by_seat"] = bool(res["caught"] and t_eng is not None and t_seat is not None and t_eng >= t_seat - 0.05)
    res["seated"] = bool(res["engaged_at_end"] and res["h_minus_seat_mm_end"] is not None and abs(res["h_minus_seat_mm_end"]) <= 0.35)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "trace.json").write_text(json.dumps(trace[::3], default=_jsonable))
    log(f"[seat s{seed}] steps={res['steps']} caught={res['caught']} mode={res['seat_mode']} seated={res['seated']} "
        f"h-seat={res['h_minus_seat_mm_end']} strokes={[(round(x['cap_deg']), round(x['wrist_deg'])) for x in sm.get('strokes', [])]}")
    return res


# =====================================================================================================================
# 2026-11-14: the unscrew on the PLAN's path -- the plan's layers (SceneModel / Kin / HandModel, the
# plan's tripod at h 8 mm), Reach, the plan's TripodPinch, then TwistStrokes from that pinch; the run recorded as
# a hoigenbench Log and scored offline with the drink_water rubric (events E5 / E6, items M3 / C2 / C3 / X3).
# RIG (labelled): the bottle pinned at the presentation pose (the other hand's hold; `--hold` is for the real left-hand hold).
# =====================================================================================================================
PLAN_TRIPOD_H = 0.008                     # the plan's TRIPOD_H
PLAN_PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0)     # the plan's PINCH_KW


def build_ctx_plan(env) -> SkillContext:
    """The plan's layers exactly as the executor builds them, with the plan's IK defaults."""
    from hoigenbench.skills.kin import Kin
    info = env.info
    ctx = SkillContext(info=info, dt=1.0 / float(info["control_hz"]))
    ctx.scene = SceneModel(info)
    ctx.kin = Kin(info)
    ctx.kin.solve_defaults = {"w_center": 1e-4, "center_joints": ("wrist_flex", "wrist_dev")}
    ctx.hands = {s: HandModel(info, s) for s in ("L", "R")}
    return ctx


def plan_present(obs, info, dxyz=(0.0, 0.0, 0.0), tilt: float = 5.0, toward: float | None = None) -> tuple:
    """The plan's presentation (bottle_pour.scene_poses with TUNE of 2026-11-14 00:00: base at chest x + 0.0, y =
    max(0.08, chest y + 0.52), table + 0.08 m), axis tilted `tilt` deg toward the right shoulder (toward=None) or
    toward the world azimuth `toward` (deg). -> (x, y, z, tilt, toward_deg) for make_env(bottle_custom=...)."""
    li = info["link_names"]
    shL = np.asarray(obs["link_pos"][li.index("LeftArm")], float)
    shR = np.asarray(obs["link_pos"][li.index("RightArm")], float)
    chest = 0.5 * (shL + shR)
    tz = float(info["constants"]["table"]["z_top"])
    p = np.array([chest[0] + 0.0, max(0.08, chest[1] + 0.52), tz + 0.08]) + np.asarray(dxyz, float)
    if toward is None:
        d = shR - shL
        toward = math.degrees(math.atan2(d[1], d[0]))
    return (float(p[0]), float(p[1]), float(p[2]), float(tilt), float(toward))


def _log_meta(env) -> dict:
    sc = env.scene
    return {"task": sc.task_id, "control_hz": env.control_hz, "sim_dt": env.dt, "joint_names": list(sc.joint_names),
            "joint_ranges": sc.joint_ranges.tolist(), "link_names": list(sc.link_names),
            "link_parents": list(sc.link_parents), "object_names": list(sc.object_names),
            "entity_names": list(sc.entities), "particle_entity": sc.particle_entity, "subject": sc.constants["subject"],
            "stiffness_groups": list(env.info["stiffness_groups"]["names"]),
            "grip_channels": list(env.info["grip_channels"]["names"]), "actuator_names": list(sc.actuator_names),
            "body": dict(env.info["body"]), "assist": env.info.get("assist"), "harness": "adl_b2_harness unscrew (RIG: pinned bottle)"}


def pad_points_local(ctx, side: str, obj: str) -> dict:
    """Force-weighted contact point of each pinch digit's distal link on obj, in the object frame (mm): the pad's
    true position (the link origin sits 15-20 mm from the pad)."""
    S = SIDE_LINK[side]
    keys = {f"{S}Hand{U.TIP_LINKS[f]}": f for f in ("thumb", "index", "middle")}
    p_o, R_o = U.object_pose(ctx, obj)
    acc: dict = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj:
                continue
            f = keys.get(a.split("_")[0])
            if f is None:
                continue
            w = float(c["force"])
            s = acc.setdefault(f, [0.0, np.zeros(3)])
            s[0] += w
            s[1] += w * np.asarray(c["point"], float)
    return {f: (1e3 * (R_o.T @ (v[1] / v[0] - p_o))).round(2).tolist() for f, v in acc.items() if v[0] > 1e-6}


def rubric_unscrew(log) -> dict:
    """The drink_water rubric on a harness log: E5 / E6, the unscrew phase's strokes and the items that score them."""
    import importlib.util
    from hoigenbench.rubric.engine import Context
    spec = importlib.util.spec_from_file_location("dw_rubric", str(Path(__file__).resolve().parents[2] / "tasks" / "drink_water" / "rubric.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    ctx = Context(log, R.build_rubric())
    ev = {k: ctx.time(ctx.event(k)) for k in ("E5", "E6", "E7")}
    out = {"events": ev}
    try:
        ph = R.phase(ctx, "un")
        out["n_productive"] = ph["n"]
        out["strokes_all"] = [dict(s.as_dict(ctx.t), productive=bool(s.productive)) for s in ph["all"]]
        out["gaps"] = [g.as_dict(ctx.t) for g in ph["gaps"]]
    except Exception as e:                      # noqa: BLE001
        out["phase_error"] = repr(e)
    for iid in ("M3", "C2", "C3", "X3", "C4", "X4"):
        try:
            r = ctx.item(iid)
            gate_ok, why = (True, "")
            it = ctx._item_defs[iid]
            if it.gate is not None:
                gate_ok, why = it.gate(ctx)
            out[iid] = {"score": round(float(r.score), 3), "gated_ok": bool(gate_ok), "gate": why, "note": r.note}
        except Exception as e:                  # noqa: BLE001
            out[iid] = {"error": repr(e)}
    try:
        ok, rot = R.x3_gate_info(ctx)
        out["x3_rotation_at_E6_deg"] = None if rot is None else float(np.degrees(rot))
    except Exception:                           # noqa: BLE001
        pass
    return out


def run_unscrew(seed: int, out: Path, log=print, seconds: float = 40.0, n_strokes: int = 3, present=None,
                twist_kw: dict | None = None, pinch_kw: dict | None = None, start_az: str | float | None = "window",
                stills: bool = True, water: bool = False, shape_kw: dict | None = None, pin_mode: str = "grounded",
                until_free: bool = False) -> dict:
    """Pinned bottle at the plan's presentation (or `present` = (x, y, z, tilt, toward)), cap engaged at its seat. Plan:
    Reach (to the tripod contact pose at the stroke window's start azimuth: start_az "window"; None = the shape's
    default facing the shoulder, as the plan's reach) -> TripodPinch(plan's PINCH_KW) -> TwistStrokes(from the pinch) ->
    settle. The Log is scored with the rubric."""
    from hoigenbench.log import Log
    from hoigenbench.sim.env import SimulationError
    from hoigenbench.sim.runner import Recorder
    from hoigenbench.skills.pinch import TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.twist import TwistStrokes, stroke_start_az
    from hoigenbench import grasping as G
    out.mkdir(parents=True, exist_ok=True)
    env0, _, _, obs0 = make_env("cap_bottle", seed, workdir=out / "ws0", bottle_pose="custom",
                                bottle_custom=(0.04, 0.09, 0.77, 0, 0), water=water)
    pres = tuple(present) if present is not None else plan_present(obs0, env0.info)
    del env0
    env, rigs, meta, obs = make_env("cap_bottle", seed, workdir=out / "ws", bottle_pose="custom", bottle_custom=pres,
                                    water=water, pin_mode=pin_mode)
    try:
        from hoigenbench.skills.audit import audit_run
        meta["audit"] = audit_run(env.model, env)
    except Exception as e:                      # noqa: BLE001
        meta["audit"] = {"error": repr(e), "fallback": audit_env(env)}
    meta.update(present=list(pres), twist_kw=dict(twist_kw or {}), layers="plan (A SceneModel/Kin/HandModel)",
                start_az=start_az, n_strokes=n_strokes)
    ctx = build_ctx_plan(env)
    ctx.obs = obs
    ctx.scene.update(obs)
    ctx.kin.sync(obs["mj_qpos"])
    cap = ctx.scene.obj("cap")
    skw = dict(shape_kw or {})
    th = float(skw.pop("h", PLAN_TRIPOD_H))
    shape = ctx.hands["R"].shape("tripod", radius=cap.radius_at(th), h=th, **skw)
    meta["shape_kw"] = dict(shape_kw or {})
    lid_axis = lambda c: (c.scene.obj("cap").base, c.scene.obj("bottle").axis)
    pkw = dict(PLAN_PINCH_KW, **(pinch_kw or {}))
    tkw = dict(twist_kw or {})

    from hoigenbench.skills.pinch import PinchCarry

    def thread_free(c):
        return not bool((c.obs.get("extra") or {}).get("cap_thread_engaged", 1.0))

    def lid_clear(c):
        b = c.scene.obj("bottle")
        return Pose(np.asarray(b.base) + U.unit(b.axis) * (b.height + 0.05), np.eye(3))

    def reach_goal(c):
        az = start_az
        if az == "window":
            az = stroke_start_az(c, "R", "cap", shape, mate="bottle", trunk=bool(tkw.get("trunk", False)))
        return shape.wrist_for(c.scene.obj("cap"), region=(th, az))

    plan = Plan(
        Step("R_reach_lid", Reach("R", goal=reach_goal, shape=shape, size=2 * cap.radius_at(th), obj="cap",
                                  other_arm_clear=0.005, stiff_arrive=1.0, tilt_fail_deg=80.0), lane="R"),
        Step("R_pinch_lid", TripodPinch("R", "cap", shape, **pkw), lane="R", after="R_reach_lid"),
        Step("R_unscrew", TwistStrokes("R", "cap", lid_axis, shape, direction=+1, n_strokes=n_strokes, mate="bottle", **tkw),
             lane="R", after="R_pinch_lid", until=(thread_free if until_free else None)),
        # the plan's lid-off (bottle_pour R_lid_off: PinchCarry to 5 cm above the neck, PINCH_GRIP), so E6 can fire
        Step("R_lid_off", PinchCarry("R", "cap", goal=lid_clear, T=0.6, grip_mode="depth", F_floor_N=1.0,
                                     grip_kw={"stiff_hand": 0.5}), lane="R", after="R_unscrew"),
        Step("settle", HWait(0.8), lane="R", after="R_lid_off"),
    )
    ex = PlanExecutor(env.info, plan, ctx=ctx)
    rec = Recorder(env)
    rec.add(obs)
    st_obj = Stills(env, out) if stills else None
    info = env.info
    li, oi = info["link_names"], info["object_names"]
    hi_ = li.index("RightHand")
    trace, err, last_marks = [], None, 0
    t_wall = time.perf_counter()
    for k in range(int(seconds * info["control_hz"])):
        ctx.kin.sync(obs["mj_qpos"])
        a = ex.tick(obs)
        if a is None:
            break
        try:
            obs = env.step(a)
        except SimulationError as e:
            err = repr(e)
            log(f"[unscrew s{seed}] {err}")
            break
        rec.add(obs)
        ok, inf = U.tripod_state(ctx, "R", "cap", float(cap.radius_at(th)))
        tips = U.tip_forces(ctx, "R", "cap")
        jn = info["joint_names"]
        ctx.kin.set_commanded(a["targets"])
        w_cmd = ctx.kin.wrist("R")
        trace.append({
            "t": float(obs["t"]), "hand_p": obs["link_pos"][hi_].tolist(), "hand_q": obs["link_quat"][hi_].tolist(),
            "cap_p": obs["obj_pos"][oi.index("cap")].tolist(), "cap_q": obs["obj_quat"][oi.index("cap")].tolist(),
            "bottle_q": obs["obj_quat"][oi.index("bottle")].tolist(),
            "tips": [tips.get(f, 0.0) for f in ("thumb", "index", "middle")], "tripod": bool(ok), "gap": inf["gap_deg"],
            "others": inf["others"], "pads": pad_points_local(ctx, "R", "cap"),
            "finger_q": {j: round(float(obs["qpos"][jn.index(j)]), 4) for j in jn if j.startswith("R_") and j.split("_")[1] in ("thumb", "index", "middle")},
            "finger_cmd": {n: round(float(a["targets"][i]), 4) for i, n in enumerate(info["actuator_names"]) if n.startswith("R_") and n.split("_")[1] in ("thumb", "index", "middle")},
            "arm_q": {j: round(float(obs["qpos"][jn.index(j)]), 4) for j in jn if j.startswith("R_") and j.split("_")[1] in ("clav", "shoulder", "elbow", "forearm", "wrist")},
            "wrist_err_mm": 1e3 * float(np.linalg.norm(w_cmd.p - np.asarray(obs["link_pos"][hi_]))),
            "links_on_cap": U.hand_links_on(ctx, "R", "cap", 0.05), "extra": {k_: float(v) for k_, v in obs["extra"].items()},
            "phase": ctx.blackboard.get("stroke_phase"), "grip": np.asarray(obs["grip"][:3]).tolist(),
            "active": [s for s, st in ex.state.items() if st.status == "active"],
            "thumb_ok": bool(G.thumb_comfort(thumb_q(obs, info), gtype=14)[0]),
        })
        if st_obj is not None:
            for mk in ctx.log[last_marks:]:
                if mk.get("event") in ("done", "failed", "contact", "turn", "stroke", "from_pinch", "done_degraded"):
                    st_obj.shoot(f"{obs['t']:05.2f}_{mk.get('step') or mk.get('skill')}_{mk.get('event')}")
            last_marks = len(ctx.log)
        if k % 120 == 0:
            log(f"[unscrew s{seed}] t={obs['t']:.1f} active={trace[-1]['active']} tips={np.round(trace[-1]['tips'], 1).tolist()} "
                f"ang={math.degrees(obs['extra'].get('cap_thread_angle', 0.0)):.0f} eng={obs['extra'].get('cap_thread_engaged')}")
        if ex.finished:
            break
    lg = Log(rec.arrays(), _log_meta(env), env.scene.constants)
    lg.save(out)
    rub = rubric_unscrew(lg)
    sm = stroke_metrics(trace, 60.0, +1)
    st = ex.summary()
    res = {"meta": meta, "seed": seed, "steps": {k_: v["status"] for k_, v in st.items()}, "error": err,
           "skill_strokes": ctx.blackboard.get("twist_strokes_cap"), "skill_summary": ctx.blackboard.get("twist_summary_cap"),
           "rubric": rub, "harness_strokes": sm,
           "free_at_end": not bool(trace[-1]["extra"].get("cap_thread_engaged", 1.0)) if trace else None,
           "thread_angle_end_deg": math.degrees(trace[-1]["extra"].get("cap_thread_angle", 0.0)) if trace else None,
           "wall_s": time.perf_counter() - t_wall, "marks": [m for m in ctx.log if m.get("event") != "start"][-120:]}
    res["success"] = bool(res["free_at_end"])
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "trace.json").write_text(json.dumps(trace[::3], default=_jsonable))
    log(f"[unscrew s{seed}] free={res['free_at_end']} E5={rub['events'].get('E5')} E6={rub['events'].get('E6')} "
        f"productive={rub.get('n_productive')} strokes={[(round(s['dphi_deg']), round(s['dpsi_deg'])) for s in rub.get('strokes_all', [])]} "
        f"M3={rub.get('M3', {}).get('score')} C2={rub.get('C2', {}).get('score')} C3={rub.get('C3', {}).get('score')} "
        f"X3={rub.get('X3', {}).get('score')}")
    return res


# =====================================================================================================================
# 2026-11-14: the RE-SCREW on the plan's path. The free cap on the table at the plan's lid spot (where the
# lid phase sets it down, seed-perturbed +-1 cm, random yaw), the bottle PINNED (grounded; the stand-in for the left
# hand's hold, labelled) at one of two poses: "p50" = the unscrew presentation (base chest-0.03 / chest y+0.472 /
# table+0.06, 50 deg toward az -45: the bottle re-presented in the air for the re-screw) or "table" = upright on the
# table at the plan's work spot (chest x-0.03, y 0.12). Plan: Reach (the plan's R_reach_lid2) -> TripodPinch (the
# plan's first-pinch kwargs) -> PinchCarry up off the table -> PinchCarry over the neck along the bottle's axis ->
# ThreadSeat (align, lower, light press, CW turn until the thread catches; no drop-in) -> TwistStrokes(direction -1)
# to the seat -> PinchRelease -> Home. Recorded as a Log, scored with the drink_water rubric (E7, E13-E16; C6, C7,
# M4, X9, C9, M8; the left-hand items do not apply on the pin).
# =====================================================================================================================
RESCREW_LID_SPOT = (0.20, 0.14)          # the plan's lid spot for tilted50: (chest x + 0.20, 0.14)


class HLean(Skill):
    """Harness stand-in for a trunk lean (claims the trunk): the spine joints' targets move by (flex, rot) deg, spread
    over Spine1 / Spine2 / Chest, over T s (minimum jerk), then held. Not glue: the body's own trunk servos."""
    name = "h_lean"

    def __init__(self, flex_deg: float, rot_deg: float = 0.0, T: float = 1.2):
        self.flex, self.rot, self.T = math.radians(flex_deg), math.radians(rot_deg), T
        self.claims = ("trunk",)

    def start(self, ctx):
        self.t0 = ctx.t
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.cmd.index
                   if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}

    def step(self, ctx):
        s = U.minjerk((ctx.t - self.t0) / self.T)
        for n, v in self.q0.items():
            ax = n.split("_")[-1]
            d = self.flex if ax == "flex" else (self.rot if ax == "rot" else 0.0)
            ctx.cmd.set(n, v + s * d / 3.0)
        return Status.RUNNING


def rescrew_pose(obs, info, pose: str) -> tuple:
    """(x, y, z, tilt, toward) of the pinned bottle's base for make_env(bottle_custom=...)."""
    li = info["link_names"]
    chest = 0.5 * (np.asarray(obs["link_pos"][li.index("LeftArm")], float) + np.asarray(obs["link_pos"][li.index("RightArm")], float))
    tz = float(info["constants"]["table"]["z_top"])
    if pose == "p50":
        return (float(chest[0] - 0.03), float(chest[1] + 0.472), tz + 0.06, 50.0, -45.0)
    if pose == "table":
        return (float(chest[0] - 0.03), 0.12, tz, 0.0, 0.0)
    x, y, z, tilt, toward = (float(v) for v in pose.split(","))
    return (x, y, z, tilt, toward)


def rubric_items(log, events=("E7", "E13", "E14", "E15", "E16"), items=("C6", "C7", "M4", "X9", "C9", "M8"),
                 phase: str = "sc") -> dict:
    """The drink_water rubric on a harness log: the given events, a stroke phase and items (gates reported)."""
    import importlib.util
    from hoigenbench.rubric.engine import Context
    spec = importlib.util.spec_from_file_location("dw_rubric", str(Path(__file__).resolve().parents[2] / "tasks" / "drink_water" / "rubric.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    ctx = Context(log, R.build_rubric())
    out = {"events": {k: ctx.time(ctx.event(k)) for k in events}}
    try:
        ph = R.phase(ctx, phase)
        out["n_productive"] = ph["n"]
        out["strokes_all"] = [dict(s.as_dict(ctx.t), productive=bool(s.productive)) for s in ph["all"]]
        out["gaps"] = [g.as_dict(ctx.t) for g in ph["gaps"]]
    except Exception as e:                      # noqa: BLE001
        out["phase_error"] = repr(e)
    for iid in items:
        try:
            r = ctx.item(iid)
            gate_ok, why = (True, "")
            it = ctx._item_defs[iid]
            if it.gate is not None:
                gate_ok, why = it.gate(ctx)
            out[iid] = {"score": round(float(r.score), 3), "gated_ok": bool(gate_ok), "gate": why, "note": r.note,
                        "detail": _jsonable(r.detail) if hasattr(r, "detail") else None}
        except Exception as e:                  # noqa: BLE001
            out[iid] = {"error": repr(e)}
    return out


def _wrist_cmd(ctx, a) -> list:
    """The commanded right wrist position (m) + the rotation (deg) between the commanded and the measured hand."""
    ctx.kin.set_commanded(a["targets"])
    w = ctx.kin.wrist("R")
    _, R_m = U.hand_pose(ctx, "R")
    rot = math.degrees(float(np.linalg.norm(U.rv(np.asarray(w.R) @ R_m.T))))
    return np.round(np.asarray(w.p, float), 4).tolist() + [round(rot, 1)]


def run_rescrew(seed: int, out: Path, log=print, seconds: float = 45.0, pose: str = "p50", n_strokes: int = 4,
                twist_kw: dict | None = None, pinch_kw: dict | None = None, seat_kw: dict | None = None,
                carry_kw: dict | None = None, release_kw: dict | None = None, shape_kw: dict | None = None,
                lid_spot=RESCREW_LID_SPOT, over_neck_mm: float = 12.0, lift_m: float = 0.06, home: bool = True,
                water: bool = False, stills: bool = True, carry_T: float | None = None, seat_az="window",
                seat_margin: float = 4.0, seat_edge: float = 8.0, pinch_mode: str = "seat", lean=None,
                path_weights: dict | None = None, win_pick: str = "cost", win_margin: float = 4.0,
                lean_first: bool = False, screw_shape_kw: dict | None = None, win_ik_kw: dict | None = None) -> dict:
    from hoigenbench.log import Log
    from hoigenbench.sim.env import SimulationError
    from hoigenbench.sim.runner import Recorder
    from hoigenbench.skills.pinch import PinchCarry, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Home, Reach
    from hoigenbench.skills.twist import ThreadSeat, TwistStrokes, seat_approach_pose, seat_pinch_az
    from hoigenbench import grasping as G
    out.mkdir(parents=True, exist_ok=True)
    env0, _, _, obs0 = make_env("cap_bottle", seed, workdir=out / "ws0", bottle_pose="custom",
                                bottle_custom=(0.04, 0.09, 0.77, 0, 0), water=water)
    pres = rescrew_pose(obs0, env0.info, pose)
    li0 = env0.info["link_names"]
    chest_x = 0.5 * float(obs0["link_pos"][li0.index("LeftArm")][0] + obs0["link_pos"][li0.index("RightArm")][0])
    del env0
    spot = (chest_x + float(lid_spot[0]), float(lid_spot[1]))
    env, rigs, meta, obs = make_env("seat", seed, workdir=out / "ws", bottle_pose="custom", bottle_custom=pres,
                                    water=water, pin_mode="grounded", cap_spot=spot)
    try:
        from hoigenbench.skills.audit import audit_run
        meta["audit"] = audit_run(env.model, env)
    except Exception as e:                      # noqa: BLE001
        meta["audit"] = {"error": repr(e), "fallback": audit_env(env)}
    meta.update(harness="adl_b2_harness rescrew (RIG: bottle pinned, grounded; free cap set on the table)", pose=pose,
                present=list(pres), lid_spot=list(spot), twist_kw=dict(twist_kw or {}), pinch_kw=dict(pinch_kw or {}),
                seat_kw=dict(seat_kw or {}), carry_kw=dict(carry_kw or {}), release_kw=dict(release_kw or {}),
                shape_kw=dict(shape_kw or {}), n_strokes=n_strokes, over_neck_mm=over_neck_mm, lift_m=lift_m,
                seat_az=seat_az, seat_margin=seat_margin, seat_edge=seat_edge, pinch_mode=pinch_mode, lean=lean,
                path_weights=path_weights, win_pick=win_pick, win_margin=win_margin, lean_first=lean_first,
                screw_shape_kw=dict(screw_shape_kw or {}), win_ik_kw=dict(win_ik_kw or {}))
    ctx = build_ctx_plan(env)
    ctx.obs = obs
    ctx.scene.update(obs)
    ctx.kin.sync(obs["mj_qpos"])
    cap = ctx.scene.obj("cap")
    cc = env.info["constants"]["objects"]["cap"]
    skw = {"axis_tilt_deg": 45.0, **dict(shape_kw or {})}
    th = float(skw.pop("h", PLAN_TRIPOD_H))
    shape = ctx.hands["R"].shape("tripod", radius=cap.radius_at(th), h=th, **skw)
    lid_axis = lambda c: (c.scene.obj("cap").base, c.scene.obj("bottle").axis)
    pkw = dict(PLAN_PINCH_KW, seek_through_N=2.0, timeout_s=5.0, center=True, **(pinch_kw or {}))
    gkw = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, arm_rate_deg_s=150,
               ik_kw={"restarts": False})
    gkw.update(carry_kw or {})
    tkw = dict(twist_kw or {})
    skw_seat = dict(drop_in=False, control="track", grip_mode="depth", F_floor_N=1.0, press_gain=0.002,
                    grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, ik_kw={"restarts": False, "margin_deg": seat_margin}, arm_rate_deg_s=150,
                    q_nom_key="twist_window_cap_seat_q")
    skw_seat.update(seat_kw or {})
    rkw = dict(soft=True, unpress=True, ik_kw={"restarts": False})
    rkw.update(release_kw or {})

    def axis_R(axis):
        a = U.unit(axis)
        tilt = math.degrees(math.acos(float(np.clip(a[2], -1, 1))))
        if tilt < 1e-3:
            return np.eye(3)
        from scipy.spatial.transform import Rotation as Rot
        t = np.array([a[0], a[1], 0.0]) / max(np.linalg.norm(a[:2]), 1e-9)
        return Rot.from_rotvec(np.cross([0, 0, 1.0], t) * math.radians(tilt)).as_matrix()

    def lid_up(c):
        # up lift_m, and at least above the over-neck goal (the bottle top + over_neck_mm + 15 mm): a cap carried up from
        # the table past the bottle at the seat's height fired the rubric's E14 (no lateral check; up_c1 s0)
        lid = c.scene.obj("cap")
        b = c.scene.obj("bottle")
        z_top = float(np.asarray(b.base)[2]) + float(cc["h_free"]) + 1e-3 * over_neck_mm + 0.015
        p = np.asarray(lid.base, float).copy()
        p[2] = max(p[2] + lift_m, z_top)
        return Pose(p, np.eye(3))

    WKEY = "twist_window_cap_seat"

    def pinch_az(c):
        if pinch_mode != "seat":
            return None
        return seat_pinch_az(c, "R", "cap", "bottle", shape, direction=-1, key=WKEY, edge_margin_deg=seat_edge)

    shape2 = None
    if screw_shape_kw:
        sk2 = dict(screw_shape_kw)
        th2 = float(sk2.pop("h", th))
        shape2 = ctx.hands["R"].shape("tripod", radius=cap.radius_at(th2), h=th2, **sk2)
    WKEY2 = "twist_window_cap_screw"

    def over_neck(c):
        if shape2 is not None:              # the strokes' own (second) tripod frame: its window planned now as well
            from hoigenbench.skills.twist import seat_window
            seat_window(c, "R", "cap", "bottle", shape2, key=WKEY2, weights=path_weights, pick=win_pick, margin_deg=win_margin)
        if seat_az == "free":                       # the cap's yaw left to the carry (the hand's azimuth unplanned)
            b = c.scene.obj("bottle")
            a = U.unit(b.axis)
            return Pose(np.asarray(b.base, float) + a * (float(cc["h_free"]) + 1e-3 * over_neck_mm), axis_R(a))
        return seat_approach_pose(c, "R", "cap", "bottle", shape, direction=-1, up_m=1e-3 * over_neck_mm, key=WKEY,
                                  az=None if seat_az == "window" else float(seat_az), edge_margin_deg=seat_edge,
                                  weights=path_weights, pick=win_pick, margin_deg=win_margin, ik_kw=win_ik_kw)

    def seated(c):
        e = c.obs.get("extra") or {}
        return bool(e.get("cap_thread_engaged", 0.0)) and abs(float(e.get("cap_thread_h", 1.0)) - float(cc["h_seat"])) <= 0.0002

    steps = [
        Step("R_reach_lid2", Reach("R", goal=lambda c: shape.wrist_for(c.scene.obj("cap"), region=(th, pinch_az(c))), shape=shape,
                                   size=2 * cap.radius_at(th), obj="cap", other_arm_clear=0.005, stiff_arrive=1.0), lane="R"),
        Step("R_pinch_lid2", TripodPinch("R", "cap", shape, **pkw), lane="R", after="R_reach_lid2"),
        Step("R_lid_up", PinchCarry("R", "cap", goal=lid_up, T=None, **gkw), lane="R", after="R_pinch_lid2"),
        Step("R_lid_carry", PinchCarry("R", "cap", goal=over_neck, T=carry_T, **dict(gkw, free_yaw=(seat_az == "free"),
                                                                                          q_nom_key=WKEY + "_q",
                                                                                          ik_kw=dict(gkw.get("ik_kw") or {}, margin_deg=seat_margin))),
             lane="R", after="R_lid_wait" if (lean and not lean_first) else "R_lid_up"),
        Step("R_seat", ThreadSeat("R", "cap", "bottle", lid_axis, shape, **skw_seat), lane="R", after="R_lid_carry"),
        Step("R_screw", TwistStrokes("R", "cap", lid_axis, shape2 if shape2 is not None else shape, direction=-1,
                                     n_strokes=n_strokes, mate="bottle",
                                     **dict({"window_key": WKEY2 if shape2 is not None else WKEY, "use_live": False}, **tkw)),
             lane="R", after="R_seat"),
        Step("R_release", PinchRelease("R", "cap", shape, **rkw), lane="R", after="R_screw"),
    ]
    if home:
        steps.append(Step("R_home", Home("R"), lane="R", after="R_release", overlap_s=0.2))
    steps.append(Step("settle", HWait(1.5), lane="R", after=("R_home" if home else "R_release")))
    if lean and lean_first:
        # the right hand first goes over the table (as it comes from the cup in the plan: a hover 12 cm above the cap),
        # then the lean, then the reach to the cap (from the lap the leaned reach failed on the keep-outs: l1-l4)
        lean_t0 = {}

        def lean_done(c):
            if c.blackboard.get("steps", {}).get("trunk_lean") == "active":
                lean_t0.setdefault("t", c.t)
            return "t" in lean_t0 and c.t - lean_t0["t"] > 1.4
        steps[0].when = lean_done
        steps[0].after = "R_hover"
        steps.insert(0, Step("R_hover", Reach("R", goal=lambda c: Pose(
            np.asarray(shape.wrist_for(c.scene.obj("cap"), region=(th, None)).p) + np.array([0.0, 0.0, 0.12]),
            shape.wrist_for(c.scene.obj("cap"), region=(th, None)).R), shape=shape, size=2 * cap.radius_at(th)), lane="R"))
        steps.append(Step("trunk_lean", HLean(float(lean[0]), float(lean[1]) if len(lean) > 1 else 0.0), lane="trunk",
                          when=lambda c: c.blackboard.get("steps", {}).get("R_hover") == "done",
                          until=lambda c: c.blackboard.get("steps", {}).get("R_release") == "done"))
    elif lean:
        from hoigenbench.skills.pinch import PinchHold
        lean_t = {}

        def leaned(c):                     # the cap held up until the lean has settled (the seat window is planned then)
            if c.blackboard.get("steps", {}).get("trunk_lean") == "active":
                lean_t.setdefault("t", c.t)
            return "t" in lean_t and c.t - lean_t["t"] > 1.5
        steps.insert(3, Step("R_lid_wait", PinchHold("R", "cap", shape, grip_mode="depth"), lane="R", after="R_lid_up",
                             until=leaned))
        steps.append(Step("trunk_lean", HLean(float(lean[0]), float(lean[1]) if len(lean) > 1 else 0.0), lane="trunk",
                          when=lambda c: c.blackboard.get("steps", {}).get("R_lid_up") == "done",
                          until=lambda c: c.blackboard.get("steps", {}).get("R_release") == "done"))
    plan = Plan(*steps)
    ex = PlanExecutor(env.info, plan, ctx=ctx)
    rec = Recorder(env)
    rec.add(obs)
    st_obj = Stills(env, out) if stills else None
    info = env.info
    li, oi = info["link_names"], info["object_names"]
    hi_ = li.index("RightHand")
    trace, err, last_marks = [], None, 0
    t_wall = time.perf_counter()
    for k in range(int(seconds * info["control_hz"])):
        ctx.kin.sync(obs["mj_qpos"])
        a = ex.tick(obs)
        if a is None:
            break
        try:
            obs = env.step(a)
        except SimulationError as e:
            err = repr(e)
            log(f"[rescrew s{seed}] {err}")
            break
        rec.add(obs)
        ok, inf = U.tripod_state(ctx, "R", "cap", float(cap.radius_at(th)))
        tips = U.tip_forces(ctx, "R", "cap")
        jn = info["joint_names"]
        trace.append({
            "t": float(obs["t"]), "hand_p": obs["link_pos"][hi_].tolist(), "hand_q": obs["link_quat"][hi_].tolist(),
            "cap_p": obs["obj_pos"][oi.index("cap")].tolist(), "cap_q": obs["obj_quat"][oi.index("cap")].tolist(),
            "tips": [tips.get(f, 0.0) for f in ("thumb", "index", "middle")], "tripod": bool(ok), "gap": inf["gap_deg"],
            "others": inf["others"], "cap_bottle_N": ctx.scene.contact_force("cap", "bottle"),
            "cap_table_N": ctx.scene.contact_force("cap", "table"),
            "arm_q": {j: round(float(obs["qpos"][jn.index(j)]), 4) for j in jn if j.startswith("R_") and j.split("_")[1] in ("clav", "shoulder", "elbow", "forearm", "wrist")},
            "links_on_cap": U.hand_links_on(ctx, "R", "cap", 0.05), "extra": {k_: float(v) for k_, v in obs["extra"].items()},
            "phase": ctx.blackboard.get("stroke_phase"),
            "active": [s for s, st in ex.state.items() if st.status == "active"],
            "thumb_ok": bool(G.thumb_comfort(thumb_q(obs, info), gtype=14)[0]),
            "seat": dict(ctx.blackboard.get("seat_diag") or {}) if "R_seat" in [s for s, st in ex.state.items() if st.status == "active"] else None,
            "pinch": dict(ctx.blackboard.get("pinch_diag") or {}),
            "wrist_cmd": _wrist_cmd(ctx, a),
        })
        if st_obj is not None:
            for mk in ctx.log[last_marks:]:
                if mk.get("event") in ("done", "failed", "aligned", "rest", "caught", "no_catch", "from_pinch", "not_live"):
                    st_obj.shoot(f"{obs['t']:05.2f}_{mk.get('step') or mk.get('skill')}_{mk.get('event')}")
            last_marks = len(ctx.log)
        if k % 120 == 0:
            e_ = obs["extra"]
            log(f"[rescrew s{seed}] t={obs['t']:.1f} active={trace[-1]['active']} tips={np.round(trace[-1]['tips'], 1).tolist()} "
                f"eng={e_.get('cap_thread_engaged')} ang={math.degrees(e_.get('cap_thread_angle', 0.0)):.0f} "
                f"h-seat={1e3 * (e_.get('cap_thread_h', 0.0) - cc['h_seat']):.2f}mm")
        if ex.finished:
            break
    lg = Log(rec.arrays(), dict(_log_meta(env), harness=meta["harness"]), env.scene.constants)
    lg.save(out)
    rub = rubric_items(lg)
    st = ex.summary()
    marks = [m for m in ctx.log if m.get("event") != "start"]
    seat_marks = [m for m in marks if m.get("skill") == "thread_seat"]
    ex_end = trace[-1]["extra"] if trace else {}
    res = {"meta": meta, "seed": seed, "steps": {k_: v["status"] for k_, v in st.items()},
           "step_times": {k_: [v.get("t_start"), v.get("t_end")] for k_, v in st.items()}, "error": err,
           "seat_marks": seat_marks, "seat_mode": ctx.blackboard.get("seat_mode_cap"),
           "skill_strokes": ctx.blackboard.get("twist_strokes_cap"), "skill_summary": ctx.blackboard.get("twist_summary_cap"),
           "rubric": rub, "engaged_end": bool(ex_end.get("cap_thread_engaged", 0.0)),
           "h_minus_seat_mm_end": 1e3 * (float(ex_end.get("cap_thread_h", 0.0)) - float(cc["h_seat"])) if ex_end else None,
           "thread_angle_end_deg": math.degrees(float(ex_end.get("cap_thread_angle", 0.0))) if ex_end else None,
           "wall_s": time.perf_counter() - t_wall, "marks": marks[-150:]}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    (out / "trace.json").write_text(json.dumps(trace[::3], default=_jsonable))
    ev = rub["events"]
    log(f"[rescrew s{seed}] steps={res['steps']} E13={ev.get('E13')} E14={ev.get('E14')} E15={ev.get('E15')} E16={ev.get('E16')} "
        f"n_sc={rub.get('n_productive')} strokes={[(round(s['dphi_deg']), round(s['dpsi_deg'])) for s in rub.get('strokes_all', [])]} "
        f"C6={rub.get('C6', {}).get('score')} C7={rub.get('C7', {}).get('score')} M4={rub.get('M4', {}).get('score')} "
        f"X9={rub.get('X9', {}).get('score')} h-seat={res['h_minus_seat_mm_end']}")
    return res


# ---- the re-screw on the REAL left hold, as a harness spec (hoigenbench/harness/specs/rescrew_air.yaml) --------------
RESCREW_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, arm_rate_deg_s=150,
                    ik_kw={"restarts": False})
RESCREW_PINCH = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
RESCREW_SEAT = dict(control="track", drop_in=False, grip_mode="depth", F_floor_N=1.0,
                    grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, ik_kw={"restarts": False, "margin_deg": 4.0},
                    arm_rate_deg_s=150, q_nom_key="twist_window_cap_seat_q")
RESCREW_SCREW = dict(n_strokes=4, window_key="twist_window_cap_seat", use_live=False, comply=True, stiff_comply=0.6,
                     load_T=0.35, approach=0.015, return_T=0.6, regrip_seek_mm_s=50, regrip_feel_lost=True,
                     regrip_open_a=-0.3, back_guard=True, regrip_seek_through_N=2.0, center_tripod=True, lift_freeze=True,
                     edge_margin_end_deg=1.0)
RESCREW_RELEASE = dict(soft=True, unpress=True, ik_kw={"restarts": False})


def rescrew_steps(ctx, shape, *, lid: str = "cap", src: str = "bottle", lift_m: float = 0.06, up_m: float = 0.04,
                  edge_deg: float = 8.0, carry_when=None, grip: dict | None = None, pinch: dict | None = None,
                  seat: dict | None = None, screw: dict | None = None, release: dict | None = None, home: bool = True,
                  reach_after: str | None = None, reach_when=None) -> list:
    """The right hand's re-screw as plan steps (the arguments recommended for the plan): reach + pinch the free part on
    the table (default azimuth), lift it lift_m, hold it there until `carry_when`, carry it over the mate
    (seat_approach_pose: up_m above the thread start along the mate's axis, the hand at the re-screw window's start),
    ThreadSeat(control="track"), TwistStrokes(-1) to the seat, PinchRelease, Home."""
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Home, Reach
    from hoigenbench.skills.twist import ThreadSeat, TwistStrokes, seat_approach_pose
    g = dict(RESCREW_GRIP, **(grip or {}))
    th = float(shape.options.get("h", 0.008))
    o = ctx.scene.obj(lid)
    axis_fn = lambda c: (c.scene.obj(lid).base, c.scene.obj(src).axis)
    WK = "twist_window_cap_seat"

    def up_goal(c):
        m = c.scene.obj(src)
        p = np.asarray(c.scene.obj(lid).base, float).copy()
        h_free = next((float(v["h_free"]) for v in (c.scene.constants.get("objects") or {}).values() if "h_free" in v), 0.19)
        p[2] = max(p[2] + lift_m, float(np.asarray(m.base)[2]) + h_free + up_m + 0.015)   # above the neck before the carry
        return Pose(p, np.eye(3))

    steps = [
        Step("R_reach_lid2", Reach("R", goal=lambda c: shape.wrist_for(c.scene.obj(lid), region=(th, None)), shape=shape,
                                   size=2 * o.radius_at(th), obj=lid, other_arm_clear=0.005, stiff_arrive=1.0), lane="R",
             after=reach_after, when=reach_when),
        Step("R_pinch_lid2", TripodPinch("R", lid, shape, **dict(RESCREW_PINCH, **(pinch or {}))), lane="R", after="R_reach_lid2"),
        Step("R_lid_up", PinchCarry("R", lid, goal=up_goal, T=None, **g), lane="R", after="R_pinch_lid2"),
    ]
    if carry_when is not None:
        steps.append(Step("R_lid_wait", PinchHold("R", lid, shape, grip_mode="depth"), lane="R", after="R_lid_up",
                          until=carry_when))
    steps += [
        Step("R_lid_carry", PinchCarry("R", lid, goal=lambda c: seat_approach_pose(c, "R", lid, src, shape, direction=-1,
                                                                              up_m=up_m, key=WK, edge_margin_deg=edge_deg),
                                       **dict(g, free_yaw=False, q_nom_key=WK + "_q",
                                              ik_kw=dict(g.get("ik_kw") or {}, margin_deg=4.0))),
             lane="R", after="R_lid_wait" if carry_when is not None else "R_lid_up"),
        Step("R_seat", ThreadSeat("R", lid, src, axis_fn, shape, **dict(RESCREW_SEAT, **(seat or {}))), lane="R",
             after="R_lid_carry"),
        Step("R_screw", TwistStrokes("R", lid, axis_fn, shape, direction=-1, mate=src, **dict(RESCREW_SCREW, **(screw or {}))),
             lane="R", after="R_seat"),
        Step("R_release", PinchRelease("R", lid, shape, **dict(RESCREW_RELEASE, **(release or {}))), lane="R", after="R_screw"),
    ]
    if home:
        steps.append(Step("R_home", Home("R"), lane="R", after="R_release", overlap_s=0.2))
    return steps


def rescrew_air_plan(ctx, params, builder):
    """Harness plan (spec rescrew_air): the plan's own left half (bottle_pour.build_plan's L_reach / L_grasp / L_hold /
    L_lift / L_present at its default presentation, imported read-only) holds the bottle in the air at the unscrew
    presentation, the cap starts off the bottle on the table (spec placement, a RIG initial condition); the right hand
    runs rescrew_steps with the spec's parameters. The left hand keeps holding to the end (no set-down here)."""
    from hoigenbench.agents.adl.plans import bottle_pour as BP
    from hoigenbench.skills import events as E
    from hoigenbench.skills.executor import Plan
    full = BP.build_plan(ctx.info, ctx)
    keep = ("L_reach", "L_grasp", "L_hold", "L_lift", "L_present")
    left = [st for st in full.steps if st.name in keep]
    for st in left:
        if st.name in ("L_present", "L_hold"):
            st.until = None
    cap = ctx.scene.obj("cap")
    shape = ctx.hands["R"].shape("tripod", radius=cap.radius_at(0.008), h=0.008, axis_tilt_deg=float(params.get("axis_tilt", 45.0)))
    pres = E.all_of(lambda c: c.blackboard.get("steps", {}).get("L_present") == "active",
                    E.held_for(E.stationary("bottle", v=0.03, w=0.3), 0.5))
    right = rescrew_steps(ctx, shape, carry_when=pres, lift_m=float(params.get("lift_m", 0.06)),
                          up_m=float(params.get("up_m", 0.04)), edge_deg=float(params.get("edge_deg", 8.0)),
                          grip=params.get("grip_kw") or None, pinch=params.get("pinch_kw") or None,
                          seat=params.get("seat_kw") or None, screw=params.get("screw_kw") or None,
                          release=params.get("release_kw") or None, home=bool(params.get("home", True)))
    return Plan(*(left + right))


def rescrew_table_plan(ctx, params, builder):
    """Harness plan (spec rescrew_table): the UPRIGHT re-screw (the chosen one). The bottle stands on the table at the
    spec's placement with the cap off (RIG initial condition); the plan's own left reach / wrap / hold (bottle_pour
    L_reach / L_grasp / L_hold, imported read-only) hold it on the table (no lift); the right hand runs rescrew_steps
    with the upright arguments (comfortable 10 deg window picked for the longest path, position-homed strokes, no roll,
    two-tip re-grips accepted; the rig's settings). On the pinned rig these arguments seated the cap on some seeds;
    with the plan's left hold from the lap this spec failed at the left wrap."""
    from hoigenbench.agents.adl.plans import bottle_pour as BP
    from hoigenbench.skills import events as E
    from hoigenbench.skills.executor import Plan
    full = BP.build_plan(ctx.info, ctx)
    left = [st for st in full.steps if st.name in ("L_reach", "L_grasp", "L_hold")]
    for st in left:
        if st.name == "L_hold":
            st.until = None
    cap = ctx.scene.obj("cap")
    shape = ctx.hands["R"].shape("tripod", radius=cap.radius_at(0.008), h=0.008, axis_tilt_deg=float(params.get("axis_tilt", 45.0)))
    WC = {"wrist_flex": 1.0, "wrist_dev": 1.0}
    # the rig's settings: plain-shape re-grips (memory / pre-close made them
    # slide), the clavicle range-centred in the carry and seat solves (the catch 4/4)
    IKC = {"w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}
    screw = dict(RESCREW_SCREW, path_weights=WC, comply=False, roll=False, pinch_min_tips=2, regrip_window_s=1.5,
                 min_turn_deg=15.0, edge_margin_deg=5.0, edge_margin_end_deg=3.0, path_margin_deg=10.0, back_home_ki=2.0,
                 regrip_home_ki=2.0, n_strokes=30, max_strokes=40, max_failed=8, timeout_s=100.0, use_live=True,
                 regrip_memory=False, regrip_branch_ik=True)
    # the spec's searchable stroke numbers (each a TwistStrokes keyword of the same name)
    screw.update({k: float(params[k]) for k in ("path_margin_deg", "regrip_window_s", "return_T", "load_T",
                                                 "regrip_home_ki", "regrip_arrive_mm") if params.get(k) is not None})
    screw.update(params.get("screw_kw") or {})
    seat = dict(press_gain=0.004, tilt_gain=2.0, grip_kw={"stiff_hand": 1.0, "stiff_ramp": True}, max_tries=3,
                dz_max=0.0005, dz_backoff=3e-5, ik_kw={"restarts": False, "margin_deg": 4.0, **IKC})
    if params.get("press_gain") is not None:
        seat["press_gain"] = float(params["press_gain"])
    seat.update(params.get("seat_kw") or {})
    grip = dict(RESCREW_GRIP, ik_kw={"restarts": False, **IKC})
    held = E.held_for(lambda c: c.blackboard.get("steps", {}).get("L_hold") == "active", 1.0)
    right = rescrew_steps(ctx, shape, carry_when=None, up_m=float(params.get("up_m", 0.04)),
                          edge_deg=float(params.get("edge_deg", 6.0)), seat=seat, screw=screw, reach_when=held, grip=grip)
    # the carry over the neck plans the comfortable window (10 deg margins, longest path)
    for st in right:
        if st.name == "R_lid_carry":
            from hoigenbench.skills.twist import seat_approach_pose
            st.skill.goal = lambda c: seat_approach_pose(c, "R", "cap", "bottle", shape, direction=-1,
                                                         up_m=float(params.get("up_m", 0.04)), key="twist_window_cap_seat",
                                                         edge_margin_deg=float(params.get("edge_deg", 6.0)), weights=WC,
                                                         pick="span", margin_deg=10.0)
    return Plan(*(left + right))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pinch", "twist", "seat", "unscrew", "rescrew"])
    ap.add_argument("--present", default=None, help="unscrew: x,y,z,tilt,toward of the pinned bottle (default: the plan's pose)")
    ap.add_argument("--ptilt", type=float, default=None, help="unscrew: the plan's pose with this tilt (deg)")
    ap.add_argument("--ptoward", type=float, default=None, help="unscrew: ... toward this world azimuth (deg; default the right shoulder)")
    ap.add_argument("--pdxyz", default="0,0,0", help="unscrew: offset of the plan's presentation (m)")
    ap.add_argument("--start-az", default="window", help="unscrew: reach azimuth: 'window' (stroke start) | 'none' (the plan's) | deg")
    ap.add_argument("--pinch-kw", default="{}", help="unscrew: JSON of TripodPinch keyword overrides")
    ap.add_argument("--shape-kw", default="{}", help="unscrew: JSON of extra tripod shape options (e.g. axis_tilt_deg)")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--pose", default="presented", choices=["presented", "table", "custom"])
    ap.add_argument("--bpose", default="0.04,0.09,0.77,0,-45", help="custom bottle pose x,y,z,tilt_deg,toward_deg")
    ap.add_argument("--direction", type=int, default=1)
    ap.add_argument("--counter", type=float, default=0.0)
    ap.add_argument("--grip", type=float, default=0.3)
    ap.add_argument("--ratio", type=float, default=1.35)
    ap.add_argument("--preload", default="0.006,0.006")
    ap.add_argument("--no-roll", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--h", type=float, default=0.011)
    ap.add_argument("--tiltdir", type=float, default=None, help="tripod axis_tilt_dir_deg (library default 12)")
    ap.add_argument("--tilt", type=float, default=None, help="tripod axis_tilt_deg (library default 28.4)")
    ap.add_argument("--objv2", action="store_true", help="bottle neck_version 2 + smooth walls (object-physics option)")
    ap.add_argument("--grip-mode", default="regulator", choices=("regulator", "posture"))
    ap.add_argument("--amax", type=float, default=2.5, help="per-digit closure limit of the stroke pinch")
    ap.add_argument("--dz", type=float, default=0.0, help="stroke grasp offset up the axis (m)")
    ap.add_argument("--min-tips", type=int, default=3, help="accept a degraded stroke pinch with this many digits")
    ap.add_argument("--edge-margin", type=float, default=5.0, help="stroke start this far inside the window edge (deg)")
    ap.add_argument("--twist-kw", default="{}", help="JSON of extra TwistStrokes keyword arguments (gains, stiffness)")
    ap.add_argument("--kin", default="lead", choices=("lead", "b2"), help="kinematics layer: the library's Kin (runtime) or the B2 stand-in")
    ap.add_argument("--prepinch", action="store_true", help="the plan's path: reach + TripodPinch(1 N, touch_hold) first, then TwistStrokes from that pinch")
    ap.add_argument("--rpose", default="p50", help="rescrew: p50 | table | x,y,z,tilt,toward (the pinned bottle)")
    ap.add_argument("--seat-kw", default="{}", help="rescrew: JSON of ThreadSeat keyword overrides")
    ap.add_argument("--carry-kw", default="{}", help="rescrew: JSON of PinchCarry keyword overrides (both carries)")
    ap.add_argument("--release-kw", default="{}", help="rescrew: JSON of PinchRelease keyword overrides")
    ap.add_argument("--over-neck-mm", type=float, default=12.0, help="rescrew: carry goal, cap base this far above h_free")
    ap.add_argument("--no-home", action="store_true")
    ap.add_argument("--seat-az", default="window", help="rescrew: window | free | deg (hand azimuth at the neck)")
    ap.add_argument("--pinch-mode", default="seat", help="rescrew: seat (pinch az for the least carry turn) | default")
    ap.add_argument("--seat-edge", type=float, default=8.0)
    ap.add_argument("--lean", default=None, help="rescrew: trunk lean flex,rot deg (harness stand-in skill)")
    ap.add_argument("--win-pick", default="cost", help="rescrew: stroke window start choice: cost | span")
    ap.add_argument("--lean-first", action="store_true", help="rescrew: the lean before the reach (the reach waits for it)")
    ap.add_argument("--screw-shape-kw", default=None, help="rescrew: JSON tripod options of a separate shape for the strokes")
    ap.add_argument("--win-ik-kw", default=None, help="rescrew: JSON Kin.solve keywords for the window's start posture")
    ap.add_argument("--win-margin", type=float, default=4.0, help="rescrew: joint margin (deg) of the seat window's paths")
    ap.add_argument("--path-w", default=None, help="rescrew: JSON of path weights for the window (and pass the same to TwistStrokes' path_weights)")
    a = ap.parse_args(argv)
    global KIN_KIND
    KIN_KIND = a.kin
    seeds = [int(s) for s in a.seeds.split(",") if s != ""]
    tag = a.tag or ("" if not a.counter else f"c{int(a.counter)}")
    root = OUT / {"unscrew": "twist", "rescrew": "rescrew"}.get(a.what, a.what) / ((("r2_" if a.what == "unscrew" else "") + tag) if tag else "base")
    so = {}
    if a.tiltdir is not None:
        so["axis_tilt_dir_deg"] = a.tiltdir
    if a.tilt is not None:
        so["axis_tilt_deg"] = a.tilt
    rows = []
    for s in seeds:
        out = root / f"seed{s}"
        if a.what == "pinch":
            rows.append(run_pinch(s, out, seconds=a.seconds or 14.0, h=a.h, shape_opts=so, objects_v2=a.objv2, grip_mode=a.grip_mode))
        elif a.what == "unscrew":
            present = tuple(float(x) for x in a.present.split(",")) if a.present else None
            if present is None and (a.ptilt is not None or a.ptoward is not None or a.pdxyz != "0,0,0"):
                env0, _, _, obs0 = make_env("cap_bottle", s, workdir=out / "ws0", bottle_pose="custom",
                                            bottle_custom=(0.04, 0.09, 0.77, 0, 0))
                present = plan_present(obs0, env0.info, tuple(float(x) for x in a.pdxyz.split(",")),
                                       5.0 if a.ptilt is None else a.ptilt, a.ptoward)
                del env0
            saz = None if a.start_az.lower() == "none" else (a.start_az if a.start_az == "window" else float(a.start_az))
            rows.append(run_unscrew(s, out, seconds=a.seconds or 40.0, n_strokes=a.n, present=present,
                                    twist_kw=json.loads(a.twist_kw), pinch_kw=json.loads(a.pinch_kw), start_az=saz,
                                    shape_kw=json.loads(a.shape_kw)))
        elif a.what == "rescrew":
            rows.append(run_rescrew(s, out, seconds=a.seconds or 45.0, pose=a.rpose, n_strokes=a.n,
                                    twist_kw=json.loads(a.twist_kw), pinch_kw=json.loads(a.pinch_kw),
                                    seat_kw=json.loads(a.seat_kw), carry_kw=json.loads(a.carry_kw),
                                    release_kw=json.loads(a.release_kw), shape_kw=json.loads(a.shape_kw),
                                    over_neck_mm=a.over_neck_mm, home=not a.no_home, seat_az=a.seat_az,
                                    pinch_mode=a.pinch_mode, seat_edge=a.seat_edge,
                                    lean=[float(v) for v in a.lean.split(",")] if a.lean else None,
                                    path_weights=json.loads(a.path_w) if a.path_w else None,
                                    win_pick=a.win_pick, win_margin=a.win_margin, lean_first=a.lean_first,
                                    screw_shape_kw=json.loads(a.screw_shape_kw) if a.screw_shape_kw else None,
                                    win_ik_kw=json.loads(a.win_ik_kw) if a.win_ik_kw else None))
        elif a.what == "seat":
            rows.append(run_seat(s, out, seconds=a.seconds or 24.0, h=a.h, pose=a.pose,
                                 bottle_custom=tuple(float(x) for x in a.bpose.split(",")), twist_kw=json.loads(a.twist_kw)))
        elif a.what == "twist":
            pre = tuple(float(x) for x in a.preload.split(","))
            rows.append(run_twist(s, out, seconds=a.seconds or 22.0, direction=a.direction, pose=a.pose, counter=a.counter,
                                  n_strokes=a.n, grip=a.grip, ratio=a.ratio, preload=pre, roll=not a.no_roll, h=a.h, shape_opts=so,
                                  objects_v2=a.objv2, pinch_a_max=a.amax, grasp_dz=a.dz, min_tips=a.min_tips,
                                  edge_margin=a.edge_margin, twist_kw=json.loads(a.twist_kw), prepinch=a.prepinch,
                                  bottle_custom=tuple(float(x) for x in a.bpose.split(","))))
    (root / "summary.json").write_text(json.dumps([{k: v for k, v in r.items() if k not in ("marks",)} for r in rows],
                                                  indent=1, default=_jsonable))
    return 0


if __name__ == "__main__":
    sys.exit(main())
