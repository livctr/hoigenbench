"""Scooping with a held, handled tool under load (2026-12-09). Opt-in; nothing else imports it.

A handled scoop / measuring cup held in a powerwrap grip (`_lib/powerwrap.py`) is moved through TOOL poses: the wrist goals come
from the MEASURED in-hand transform at the start of each path (so a few mm / deg of slip in the hand does not shift the tool), the IK is
warm-started knot to knot on a fixed trunk, and a push along a tool-frame axis can ride on the path (joint-space force
feed-forward, `_lib/axialpush.py`, ki 0 while the base path moves).

    from _lib import scoopdig as SD
    g, G, tf = SD.grasp(ctx, "R", "cup", "cup_handle", tip=-1)          # PW.plan on the handle (cup on the thumb side) -> PW.pick_steps
    P = SD.dig_poses(bed_c, bed_z, az=180, tilt=60, depth=0.02, back=0.02, sweep=0.055)   # hover, entry, plunge, sweep end, rolled, lifted
    Step("dig_in", SD.ToolPath("R", "cup", lambda c: P[:2], 2.5))                          # free approach
    Step("dig", SD.ToolPath("R", "cup", lambda c: P[2:4], 2.5, push=20.0, tip=(0, 0, rim), axis=(0, 0, 1)))
    Step("dig_out", SD.ToolPath("R", "cup", lambda c: P[4:], 2.0))                         # push ramps back to 0, roll upright, lift
    SD.pose(p_mouth, psi, beta, theta)   # cup pose: handle yaw psi (deg), tilted theta toward the horizontal direction beta
    SD.release_steps("R", "cup", lambda c: g.q_open, key="pw", after="set_down")   # after a ToolPath set-down: free the wrap, open, planner retreat

Frames: the tool frame is the cup body (z = cup axis out of the mouth, +x = the handle); p_mouth = the mouth centre (rim plane).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose, arm_joints
from hoigenbench.skills.reach import commanded

from . import axialpush as AP
from . import cylwrap as CW
from . import finehand as FH
from . import powerwrap as PW
from . import toolfist as TF

RIM = 0.048          # catalog 1-cup measure: rim plane above the cup origin (base centre)


def pose(p_mouth, psi, beta=0.0, theta=0.0, rim=RIM):
    """(p, R) of the cup body: handle (+x) at yaw psi deg when upright, then tilted theta deg toward the horizontal direction beta deg
    (the mouth turns toward beta); p_mouth = the mouth centre."""
    b = np.array([math.cos(math.radians(beta)), math.sin(math.radians(beta)), 0.0])
    ax = np.cross([0.0, 0.0, 1.0], b)
    th = math.radians(theta)
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rt = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
    cy, sy = math.cos(math.radians(psi)), math.sin(math.radians(psi))
    R = Rt @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    return np.asarray(p_mouth, float) - R[:, 2] * rim, R


def ladle(p_mouth, az, tilt, rim=RIM):
    """Scoop pose: the mouth tilted `tilt` deg toward az, the handle on the far side (rising behind the cup)."""
    return pose(p_mouth, az + 180.0, az, tilt, rim)


def dig_poses(bed_c, bed_z, *, az=180.0, tilt=60.0, depth=0.02, back=0.02, sweep=0.055, enter=0.03, enter_z=0.012, hover=0.07, roll_tilt=8.0, roll_fwd=0.005,
              roll_z=0.0, lift=0.10, lift_tilt=5.0, rim=RIM):
    """Tool poses of one scoop along az through bed_c (xy) in a bed whose top is bed_z:
    [hover, entry (mouth centre `enter_z` over the surface, `enter` m before the plunge point; keep the whole tilted cup inside the walls), plunge (mouth centre `depth` under the surface, `back` m
    before bed_c), sweep end (`sweep` m further), rolled upright (roll_tilt) in the bed, lifted `lift` m]."""
    a = np.array([math.cos(math.radians(az)), math.sin(math.radians(az))])
    c = np.asarray(bed_c, float)[:2]
    s0, s1 = c - back * a, c + (sweep - back) * a
    e0 = s0 - enter * a
    return [ladle((*e0, bed_z + hover), az, tilt, rim), ladle((*e0, bed_z + enter_z), az, tilt, rim),
            ladle((*s0, bed_z - depth), az, tilt, rim), ladle((*s1, bed_z - depth), az, tilt, rim),
            ladle((*(s1 + roll_fwd * a), bed_z + roll_z), az, roll_tilt, rim), ladle((*(s1 + roll_fwd * a), bed_z + lift), az, lift_tilt, rim)]


def grasp(ctx, side, obj, handle, *, tip=-1.0, palm=(0, 0, 1), station=-0.02, gamma=20.0, mcp_deg=70.0):
    """PW.plan of a powerwrap on `handle` (geom of obj; the cup on the thumb side for tip -1). Returns (g, G, tf): G = the wrist Pose at the
    tool's present pose (for PW.pick_steps' grasp_fn use `lambda c: SD.grasp(...)[:2]`)."""
    import mujoco
    m = ctx.kin.m
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, obj)
    extra = tuple(n for n in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom) if m.geom_bodyid[i] == b) if n and n != handle)
    tf = TF.ToolFist(ctx, side, obj, handle, tip=(float(tip), 0, 0), palm=tuple(palm), extra=extra)
    g = PW.plan(tf, gamma=gamma, station=station, mcp_deg=mcp_deg)
    o = ctx.scene.obj(obj)
    return g, tf.wrist_for(g.X, np.asarray(o.pos, float), np.asarray(o.R, float)), tf


def push_axis(tilt, down=0.0):
    """Tool-frame axis of a push along the scoop's horizontal travel direction, `down` deg below horizontal, for a ladle() pose at `tilt`
    (the cup axis itself points UP out of the mouth: pushing along it lifts the cup out of the bed)."""
    a = math.radians(tilt - down)
    return (-math.cos(a), 0.0, math.sin(a))


def wrist_pose(ih, p, R):
    """Wrist Pose that puts the tool at (p, R), given ih = CW.in_hand(ctx, side, tool)."""
    Rw = np.asarray(R, float) @ ih[1].T
    return Pose(np.asarray(p, float) - Rw @ ih[0], Rw)


class ToolPath(AP.AxialPush):
    """One smooth arm path that takes the HELD tool through poses(ctx) -> [(p, R)] in T s (FH.JointPath: no stop at the knots), with an
    optional push of `push` N along `axis` at `tip` (tool frame) riding on it (feed-forward only; push 0 ramps a carried push away).
    The in-hand transform is measured when the step starts. Arm lane only: a PW.WrapServo keeps the hand. Prints one plan line:
    IK error per knot and the range of elbow / clavicle / pronation / wrist angles over the knots (the motion-bar gate)."""
    name = "tool_path"

    def __init__(self, side, tool, poses, T, *, push=0.0, tip=(0, 0, RIM), axis=(0, 0, 1), iters=100, tol_mm=3.0, hand_q=None, ramp_s=0.5, **kw):
        self._poses, self._iters, self._tol, self._hq = poses, int(iters), float(tol_mm), hand_q
        super().__init__(side, self._knots, T, tool=tool, target=float(push), tip=tip, axis=axis, ki=0.0, ramp_s=ramp_s, **kw)
        self.plan_err = []

    def _knots(self, ctx):
        side, names = self.side, arm_joints(self.side)
        ih = CW.in_hand(ctx, side, self.tool)
        hq = self._hq(ctx) if callable(self._hq) else self._hq
        if hq is None:
            g = ctx.blackboard.get("pw_g")                  # PW.pick_steps' cached (g, G): the wrapped hand shape
            hq = dict(g[0].q_fist) if g is not None else {}
        ko = FH.keep_outs(ctx, side, table=True)
        st = ctx.blackboard.get(f"axp_{side}") or {}
        cmd = commanded(ctx, names)
        seed = {n: cmd[n] - (st.get("bias") or {}).get(n, 0.0) for n in names}
        out, errs = [], []
        for p, R in self._poses(ctx):
            G = wrist_pose(ih, p, R)
            s = FH.solve(ctx, side, G, dict(hq), ko, seed=seed, iters=self._iters, restarts=False, margin_deg=5.0)
            e = 1e3 * float(getattr(s, "pos_err_true_m", s.pos_err_m))
            if e > self._tol:
                s2 = FH.solve(ctx, side, G, dict(hq), ko, seed=seed, iters=150, restarts=True, margin_deg=5.0)
                e2 = 1e3 * float(getattr(s2, "pos_err_true_m", s2.pos_err_m))
                if e2 < e - 0.5:
                    s, e = s2, e2
            q = FH.arm_q(s, side)
            seed = {n: float(q[n]) for n in names}
            out.append(dict(seed)); errs.append(round(e, 1))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self.plan_err = errs
        rng = {}
        for key in ("elbow", "clav_elev", "pron", "wrist_flex", "wrist_dev"):
            n = [x for x in names if key in x]
            if n:
                v = [math.degrees(q[n[0]]) for q in out]
                rng[key] = (round(min(v)), round(max(v)))
        print(f"SD {self.name} t {ctx.t:.2f} knots {len(out)} IK err mm {errs} ranges {rng}", flush=True)
        ctx.blackboard.setdefault("sd_plan", {})[self.name] = dict(err=errs, ranges=rng)
        return out


class Release(Skill):
    """Sets blackboard[key + '_release'] (the WrapServo then frees the hand lane) and is DONE after wait_s."""

    def __init__(self, key="pw", wait_s=0.1, name=None):
        self.key, self.wait_s, self.name, self.claims = key, float(wait_s), name or f"{key}_release", ()

    def start(self, ctx):
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.wait_s
        ctx.blackboard[self.key + "_release"] = True

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.wait_s else Status.RUNNING


def release_steps(side, tool, q_open, *, key="pw", prefix=None, after=None, T_open=0.8, retreat=(0.03, 0.10), T_retreat=1.2, allow=("table*",)):
    """StagePlan items: free the wrap servo, open the hand to q_open(ctx) (PW g.q_open), then lift the open hand off along the palm normal
    (planned like PW.pick_steps' reach, in reverse; the tool is in `allow`). `after`: the set-down step's name. The set-down itself is a
    ToolPath to the rest pose (stand the tool ~4 mm over its support, where the pick's finger room exists again)."""
    from hoigenbench.skills.executor import Step
    from . import stageplan as SP
    prefix = prefix or f"{side}_sd"
    hand = f"{side}_hand"

    def goals(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k._fk()
        W = k.wrist(side)
        g = ctx.blackboard.get(key + "_g")
        a = np.asarray(W.R) @ g[0].tf_P if g is not None else np.array([0.0, 0.0, -1.0])
        return [Pose(np.asarray(W.p) - d * a, np.asarray(W.R)) for d in retreat]

    first = dict(after=after) if after is not None else {}
    return [SP.Raw(Step(f"{prefix}_free", Release(key, name=f"{prefix}_free"), lane=f"{side}_flag", **first)),
            SP.Hand(f"{prefix}_open", side, q_open, T_open, lane=hand, after=f"{prefix}_free"),
            SP.Move(f"{prefix}_retreat", side, goals=goals, hand_q=q_open, allow=(tool + "*",) + tuple(allow), T=T_retreat, after=f"{prefix}_open",
                    reach_tol=(8.0, 6.0))]
