"""Reference plan for open_sliding_door (ADL-047, standing), 2026-11-21, body v4.
Score 94.64 on the official start (94.44 before the rhythm solve default; held-out h1 93.08, h2 / h4 stance lost).

Built on an earlier attempt (best 27.9 on the builder's 35 mm bar: the hook's index PIP met the
glass). A scene change set the bar 57 mm off the glass (45 mm clear behind it). Changes from the earlier attempt:
  - the right hand takes the closed bar itself with the hand layer's wrap shape for the 24 mm bar (the earlier edge push,
    hook and left-palm start are gone); plan-time IK on v4 (probes): the wrap at
    tilt 20 with its palm azimuth rolling az = 40 - 200 q reaches the bar along the whole slide (<= 2.2 mm), the hand
    3-16 mm in front of the glass;
  - the pull's force guard reads the NET hand force along the track (NetGuard; the grip's squeeze cancels, as in rubric
    C4) and a servo holds the force across the track at FY_SET (else the rolling palm pushes the bar into the glass and
    the standing body leans back off its heels);
  - body v4: the IK's clavicle cost (kin.solve joint_cost; open_lever_door's lines).

A scripted policy on the public skill library (button.py's JointReach / ButtonPress, hinge.ContactGuard's rule, the
ArmDriver, the hand layer's wrap shape, standing.tilt_pose) plus plan-local skills (API.md 10.4). It reads only `info` /
`obs` and the policy's private kinematic copy (ctx.kin): no simulator state, no glue.

    python reference/run_ref.py open_sliding_door reference/open_sliding_door/plan.py <out>

The person stands in front of the closed sliding panel.
1. Left hand (from the earlier attempt): a joint-space reach brings the pointing index under the latch's thumb tab (finger level, pad up),
   button.ButtonPress pushes the tab UP until the latch is 10 deg past its release angle (obs extra patio_latch_q); the
   hand backs straight off 10 cm and the arm hangs again (joint-space return).
2. Right hand, at the same time: a joint-space reach (plan-time IK, arm only) to a via 7.5 cm right of and 3.5 cm behind
   the grip, fingers in the wrap's preshape and the thumb held out (CMC abduction +0.6 rad); in two overlapping legs the
   hand moves forward and then left, the curled fingers passing through the 45 mm gap behind the bar; the fingers close
   round the bar's back to its left side, then the thumb closes on its front. Once the latch is open the hand pulls the
   bar to the right (the reference leads the measured handle by at most LEAD_MAX, minimum-jerk speed ramp; NetGuard on
   the pull and the stance margin), the grip rolling round the bar as the arm sweeps right; at 61 cm (or once the
   panel's predicted coast reaches Q_COAST) the hand opens, backs off left and toward the person, and the arm hangs.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills import button as B
from hoigenbench.skills import motion as M
from hoigenbench.skills import standing as SS
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.hinge import ContactGuard
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, blend, commanded, write

DOOR, LATCH, PANEL = "patio", "patio_latch", "patio_panel"
# ---- latch (left index) ----
LATCH_MARGIN = math.radians(10.0)   # chosen: the press ends this far past the release angle
LATCH_OK = math.radians(3.0)        # chosen: the slide may start once the latch is this far past release
TAB_R = 0.020              # chosen: press point this far along the tab from its frame origin (frame origin 6 mm from
                           # the hinge axis: 26 mm lever arm; the latch needs ~0.05 N m -> ~2 N); a dev run at 12 mm:
                           # the index's base lay over the left jamb (52 N)
TAB_RAD = 0.005            # tab capsule radius (builder)
L_GAP = 0.020              # m: the reach puts the index tip this far below the press point
# finger poses under the tab: (elevation of the finger above horizontal, yaw toward +x, roll about the finger from palm
# up), deg; tried in order, the first clean IK solve is used (the panel is excluded from the keep-outs, the handle bar
# below the tab is not): the index lies level under the tab pointing forward-right and lifts it
L_POSES = ((0, 45, 60), (0, 45, 180), (0, 20, 180), (0, 20, 60))   # probe: plan-time
                           # IK 3.4 / 5.7 / 8.9 / 23 mm with the keep-outs; finger-up poses 20-200 mm (the forearm
                           # meets the trunk keep-outs)
F_SET, F_MAX = 6.0, 9.0    # N: press force goal / cap (rubric C2 full credit <= 10 N; the tab needs ~3 N)
T_LREACH = 1.4             # s
L_BACK0 = 0.10             # m: from the latch the hand first backs straight off this far (-y) (a dev run: a direct
                           # move swept the fingers through the bar's top and the glass, 65-86 N)
# ---- handle (right hand): the hand layer's wrap shape for the 24 mm bar, used as a four-finger hook + thumb ----
BAR_R = 0.012              # m: bar radius (constants handle.radius; the shape is solved for it)
BAR_H = 0.09               # m: the palm contact this far up the bar from its root (the bar is 0.18 m: its middle)
TILT = 20.0                # deg: fingers below horizontal (standing.tilt_pose; the forearm slopes down to the bar)
AZ0, AZ_RATE, AZ_MIN = 40.0, -200.0, -60.0   # deg, deg/m: the wrap's palm azimuth about the bar at q = 0, its turn per
                           # m of slide, its floor. Probe (v4, clavicle cost): tilt 20
                           # on az = 40 - 200 q reaches 2.2 / 0.4 / 0.1 / 0.1 / 0.1 / 0.1 mm at q 0 .. 0.5 with the
                           # hand 3-16 mm in front of the glass; a fixed az leaves the reach after ~0.3 m (the grip rolls
                           # round the bar as the arm sweeps right)
THUMB_OUT = 0.60           # rad: thumb CMC abduction added while the fingers pass behind the bar (probe:
                           # the shape's thumb crosses the bar's front at 5 mm; +0.6 puts its tip 45 mm in front)
A_APP = 0.0                # wrap aperture while approaching (preshape: tips 43-46 mm behind the bar axis, glass at 57)
A_GRIP = 1.20              # aperture held (just past contact: the grip effort sets the squeeze)
STANDOFF = 0.012           # m: the grip pose backed off along the approach (a dev run: at the shape's pose the thumb base
                           # and palm lay 9-14 mm inside the bar and squeezed it at 185 N)
VIA_DX, VIA_DY = 0.075, -0.035   # m: the reach ends this far right of and behind the grip pose; then forward (leg A),
                           # then left (leg B): the curled fingers pass through the gap behind the bar from its right
T_RREACH = 1.3             # s
T_IN = 0.9                 # s: via -> grip (two overlapping legs)
T_CLOSE = 0.45             # s: fingers close, then the thumb
GRIP_EFFORT = 0.15         # chosen: grip channel effort while holding (0..1)
Q_END = 0.61               # m: the hand lets go here at the latest (the text's 60 cm + 1 cm)
Q_CMD_MAX = 0.64           # m: the reference never goes past this (a dev run: a reference stopping at 0.62 left the panel
                           # at 0.608 under a still hand for 2.7 s)
Q_COAST = 0.66             # m: the hand lets go once the panel's predicted coast (rolling friction + damping, from the
Q_REL_MIN = 0.50           # constants) ends at Q_COAST, but not before Q_REL_MIN (a person's push and let-roll)
V_SLIDE = 0.32             # m/s: slide speed (a hand-paced slide ~0.3-0.5 m/s; the stance holds ~30 N sideways: the
                           # door rolls at 20 N + 20 N s/m)
T_ACC = 1.6                # s: ramp to V_SLIDE (40 kg panel: ~10 N peak)
LEAD_MAX = 0.07            # m: the reference may lead the measured handle by this much (a dev run at 0.04: the hand
                           # lagged its goal ~2 cm and pulled only ~15-20 N, the panel crawled at 0.1 m/s)
FY_SET = -6.0              # N: the hand's net force on the door across the track (+ = into the glass) is held here
                           # during the slide by moving the grip goal toward / away from the person (a dev run without it:
K_FY = 0.0008              # the rolling palm pushed the bar into the glass 3-15 N and the body leaned back to 2 mm of
DY_LIM = (-0.03, 0.015)    # stance margin; a fixed 10 mm pull-in popped the fingertips off the bar). m/(N s); m
F_CAP, F_HARD = 60.0, 95.0  # N: the guard on the hand's NET force on the door along its track (NetGuard: the grip's
                           # squeeze cancels in it, as in rubric C4; the door rolls at 20-30 N, C4 full <= 65 N)
T_LETGO = 0.6              # s: open and back off
BACK = (-0.03, -0.06)      # m: the let-go backs the hand off this far (x, y world: left of the moving bar, toward the
                           # person) while the fingers open
T_HOME = 1.6               # s
T_REST = 1.5               # s: still at the end (rubric E6 needs the arm still; X5 the door still over 1 s)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot_about(axis, ang):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def obj_pose(ctx, name):
    i = ctx.info["object_names"].index(name)
    return np.asarray(ctx.obs["obj_pos"][i], float), quat_R(ctx.obs["obj_quat"][i])


def latch_q(ctx):
    return float(ctx.obs["extra"].get(f"{LATCH}_q", 0.0))


def door_q(ctx):
    return float(ctx.obs["extra"].get(f"{DOOR}_q", 0.0))


# ---------------------------------------------------------------------------------------------------------------- latch
def latch_poses(ctx, side, point, q_hand):
    """Wrist poses with the index tip L_GAP below `point`, the finger forward-up (pad up) per L_POSES."""
    tip_loc, f_loc, n_loc = B.finger_frame(ctx, side, q_hand)
    A = np.stack([f_loc, n_loc, np.cross(f_loc, n_loc)], 1)
    out = []
    for el, yaw, roll in L_POSES:
        e = math.radians(el)
        fw = np.array([0.0, math.cos(e), math.sin(e)])
        nw = np.array([0.0, -math.sin(e), math.cos(e)])
        Rz = rot_about([0.0, 0.0, 1.0], -math.radians(yaw))
        fw, nw = Rz @ fw, Rz @ nw
        nw = rot_about(fw, math.radians(roll)) @ nw
        Bm = np.stack([fw, nw, np.cross(fw, nw)], 1)
        U, _, Vt = np.linalg.svd(Bm @ A.T)
        R = U @ Vt
        out.append(Pose(np.asarray(point, float) - np.array([0.0, 0.0, L_GAP]) - R @ tip_loc, R))
    return out


# --------------------------------------------------------------------------------------------------------------- handle
class BarModel:
    """The vertical pull bar (root from the first obs, slide axis from the constants) and the wrap shape's wrist pose on
    it at any slide displacement q: the hand layer's wrap for the bar's radius (fingers round the bar's back, from its
    right side to its left), tilted TILT fingers-down, turned about the bar to az(q)."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][DOOR]
        self.axis = unit(c["joint"].get("axis_world", [1.0, 0.0, 0.0]))
        self.p0, R0 = obj_pose(ctx, DOOR)                  # bar root (handle frame origin), z up the bar
        self.up = unit(R0[:, 2])
        self.q0 = door_q(ctx)
        r = float(c["handle"]["radius"])
        L = float(c["handle"]["length"])
        self.sh = ctx.hands["R"].shape("wrap", radius=r, thumb="body", h=BAR_H, height=L, profile=[[0.0, r], [L, r]])
        self.vo = SimpleNamespace(axis=self.up, base=self.p0, name=DOOR)
        q_app = dict(self.sh.at(A_APP))
        q_app["R_thumb_cmc_abd"] += THUMB_OUT
        q_app["R_thumb_mcp_flex"], q_app["R_thumb_ip_flex"] = 0.0, 0.0
        self.q_app = q_app
        self.q_fing = {k: (self.sh.at(A_GRIP)[k] if "thumb" not in k else v) for k, v in q_app.items()}   # fingers shut
        self.q_grip = dict(self.sh.at(A_GRIP))

    def root(self, q):
        return self.p0 + (q - self.q0) * self.axis

    def az(self, q):
        return max(AZ_MIN, AZ0 + AZ_RATE * (q - self.q0))

    def grip(self, q, dx=0.0, dy=0.0, az=None):
        P0 = SS.tilt_pose(self.sh.wrist_for(self.vo, region=(BAR_H, self.az(q) if az is None else az), standoff=STANDOFF),
                          self.p0 + BAR_H * self.up, TILT)
        return Pose(np.asarray(P0.p, float) + (q - self.q0) * self.axis + np.array([dx, dy, 0.0]), np.asarray(P0.R, float))

    def via(self, q):
        return self.grip(q, VIA_DX, VIA_DY)


class NetGuard(ContactGuard):
    """hinge.ContactGuard (force cap + stance margin) on the hand's NET contact force on the door parts along the slide
    axis (a squeeze of the bar cancels; obs contacts: force x normal, geom1 -> geom2), not the summed magnitude."""

    def __init__(self, side, parts, axis, **kw):
        super().__init__(side, parts, **kw)
        self.axis = np.asarray(axis, float)
        self.net_vec = np.zeros(3)

    def net(self, ctx):
        pre, f = ("RightHand" if self.side == "R" else "LeftHand"), np.zeros(3)
        for c in ctx.obs["contacts"]:
            if c["a"].startswith(pre) and c["b"] in self.parts:
                f += c["force"] * np.asarray(c["normal"], float)
            elif c["b"].startswith(pre) and c["a"] in self.parts:
                f -= c["force"] * np.asarray(c["normal"], float)
        self.net_vec = f
        return float(f @ self.axis)

    def update(self, ctx):
        """ContactGuard.update's rule with F = |net force along the axis|."""
        from hoigenbench.skills.hinge import stance_margin
        self.F = abs(self.net(ctx))
        self.peak = max(self.peak, self.F)
        sf = 1.0 if self.F <= self.f_cap else (0.0 if self.F <= self.f_hard else
                                                 -min(1.0, (self.F - self.f_hard) / max(self.f_hard, 1e-6)))
        m = stance_margin(ctx)
        self.margin = m
        if m is None or m >= self.m_soft:
            sm = 1.0
        elif m >= self.m_hard:
            sm = (m - self.m_hard) / max(self.m_soft - self.m_hard, 1e-6)
        else:
            sm = -min(1.0, (self.m_hard - m) / max(self.m_hard, 1e-6))
        if m is not None:
            self.min_margin = m if self.min_margin is None else min(self.min_margin, m)
        self.scale = min(sf, sm)
        self.n_hold += int(self.scale < 1.0)
        return self.scale


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class WrapSlide(Skill):
    """In onto the bar, close, wait for the latch, pull the panel open (the grip rolling round the bar), let go."""
    name = "wrap_slide"

    def __init__(self, side, bm_key="bar_model", unlocked=None, timeout_s=16.0):
        self.side, self.bm_key, self.unlocked = side, bm_key, unlocked
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.bm: BarModel = ctx.blackboard[self.bm_key]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None     # G23: a joint-space reach leaves the driver's last wrist goal stale
        drv.to_wrist(ctx, rebase=True)
        Wv = drv.commanded_wrist(ctx)
        self.q_cmd = door_q(ctx)
        self.e_via = np.asarray(Wv[0], float) - np.asarray(self.bm.via(self.q_cmd).p, float)
        self.v = 0.0
        c = ctx.info["constants"]["objects"][DOOR]
        self.m_door = float((c.get("moving") or {}).get("mass", 40.0))
        self.f_c, self.c_d = float(c["joint"]["frictionloss"]), float(c["joint"]["damping"])
        self.q_prev, self.v_meas = door_q(ctx), 0.0
        self.s_in, self.letgo_d, self.dy_fy = 0.0, 0.0, 0.0
        self.guard = NetGuard(self.side, (DOOR, PANEL, LATCH), self.bm.axis, f_cap=F_CAP, f_hard=F_HARD)
        self.phase, self.t_ph = "in", ctx.t
        drv.track = _FnTrack(self.wrist_goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start", e_via_mm=np.round(self.e_via * 1e3, 1).tolist())

    def wrist_goal(self, t):
        sa, sb = M.minjerk(self.s_in / 0.6), M.minjerk((self.s_in - 0.4) / 0.6)   # leg A forward, leg B left
        dx, dy = VIA_DX * (1.0 - sb), VIA_DY * (1.0 - sa)
        dy += self.dy_fy
        if self.letgo_d:
            dx += self.letgo_d * BACK[0]
            dy += self.letgo_d * BACK[1]
        G = self.bm.grip(self.q_cmd, dx, dy)
        p = np.asarray(G.p, float) + (1.0 - sa) * self.e_via    # the reach's end error fades out over leg A
        return p, np.asarray(G.R, float)

    def coast(self, v):
        """Distance the panel rolls from speed v with no hand on it: m dv/dt = -(F_c + c v)."""
        if v <= 0.0:
            return 0.0
        m, fc, cd = self.m_door, max(self.f_c, 1e-6), max(self.c_d, 1e-6)
        return (m / cd) * (v - (fc / cd) * math.log1p(cd * v / fc))

    def set_phase(self, ctx, ph, **kw):
        self.phase, self.t_ph = ph, ctx.t
        ctx.mark(skill=self.name, event=ph, q=round(door_q(ctx), 4), latch=round(math.degrees(latch_q(ctx)), 1),
                 F=round(self.guard.F, 1), **kw)

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        dt, u = ctx.dt, ctx.t - self.t_ph
        q = door_q(ctx)
        if int(round(ctx.t / dt)) % 6 == 0:
            i = ctx.info["link_names"].index("RightHand")
            g, _ = self.wrist_goal(ctx.t)
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(q, 3), goal=np.round(g, 3).tolist(),
                     meas=np.round(np.asarray(ctx.obs["link_pos"][i], float), 3).tolist(), F=round(self.guard.F, 1),
                     ik=(None if drv.ik is None else round(1e3 * drv.ik.pos_err_m, 1)),
                     fy=round(float(self.guard.net_vec[1]), 1), dy=round(1e3 * self.dy_fy, 1),
                     mg=(None if self.guard.margin is None else round(1e3 * self.guard.margin, 1)))
        self.v_meas += 0.3 * ((q - self.q_prev) / dt - self.v_meas)
        self.q_prev = q
        scale = self.guard.update(ctx)
        bm = self.bm
        if self.phase == "in":
            self.s_in = min(1.0, u / T_IN)
            write(ctx, bm.q_app)
            if u >= T_IN:
                self.set_phase(ctx, "close")
        elif self.phase == "close":
            s1, s2 = M.minjerk(min(1.0, u / T_CLOSE)), M.minjerk(min(1.0, (u - 0.5 * T_CLOSE) / T_CLOSE))
            write(ctx, blend(blend(bm.q_app, bm.q_fing, s1), bm.q_grip, s2))   # fingers first, then the thumb
            if u >= 1.5 * T_CLOSE + 0.1:
                self.set_phase(ctx, "wait")
        elif self.phase == "wait":
            write(ctx, bm.q_grip)
            if self.unlocked is None or self.unlocked(ctx):
                self.q_cmd = q
                self.set_phase(ctx, "slide")
        elif self.phase == "slide":
            write(ctx, bm.q_grip)
            fy = self.guard.net_vec @ np.array([0.0, 1.0, 0.0])
            self.dy_fy = float(np.clip(self.dy_fy - K_FY * (fy - FY_SET) * dt, *DY_LIM))
            v_goal = V_SLIDE * M.minjerk(min(1.0, u / T_ACC))
            if scale <= 0.0:
                self.v = 0.0
            else:
                self.v = v_goal * scale
            self.q_cmd = min(Q_CMD_MAX, self.q_cmd + self.v * dt, q + LEAD_MAX)
            d_coast = self.coast(self.v_meas)
            if (q >= Q_REL_MIN and q + d_coast >= Q_COAST) or q >= Q_END or u > 8.0:
                self.set_phase(ctx, "letgo", peak_N=round(self.guard.peak, 1), v=round(self.v_meas, 3),
                               coast_to=round(q + d_coast, 3),
                               min_margin_mm=(None if self.guard.min_margin is None
                                              else round(1e3 * self.guard.min_margin, 1)))
        elif self.phase == "letgo":
            s_open = M.minjerk(min(1.0, u / (0.5 * T_LETGO)))
            write(ctx, blend(bm.q_grip, bm.q_app, s_open))     # the hand opens first, then backs off
            self.letgo_d = M.minjerk(min(1.0, max(0.0, u - 0.15) / (T_LETGO - 0.15)))
            if u >= T_LETGO + 0.1:
                ctx.mark(skill=self.name, event="released", q=round(q, 4), F=round(self.guard.F, 1))
                drv.update(ctx)
                return Status.DONE
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        if self.phase in ("close", "wait", "slide"):
            e = GRIP_EFFORT * (M.minjerk(min(1.0, u / T_CLOSE)) if self.phase == "close" else 1.0)
            for f in ("thumb", "index", "middle", "ring", "little"):
                ctx.cmd.effort(f"{self.side}_{f}", e)
        drv.update(ctx)
        return Status.RUNNING


def backed_off(ctx, side, d):
    """The side's measured wrist pose moved d m straight back (-y, toward the person)."""
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W = ctx.kin.wrist(side)
    return Pose(np.asarray(W.p, float) - np.array([0.0, d, 0.0]), np.asarray(W.R, float).copy())


# ----------------------------------------------------------------------------------------------------------- common
class JointHome(Skill):
    """The arm (and hand) back to the start posture in joint space, minimum jerk (open_lever_door's)."""
    name = "joint_home"

    def __init__(self, side, T=T_HOME, timeout_s=4.0):
        self.side, self.T = side, float(T)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        names = [n for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_")]
        init = ctx.info["init_targets"]
        self.q1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.q0 = commanded(ctx, names)
        self.t0 = ctx.t
        ctx.mark(skill=self.name, side=self.side, event="start")

    def step(self, ctx):
        u = M.minjerk((ctx.t - self.t0) / self.T)
        write(ctx, blend(self.q0, self.q1, u))
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", 0.1)
        return Status.DONE if ctx.t - self.t0 >= self.T + 0.2 else Status.RUNNING


class Rest(Skill):
    """Wait T s (claims nothing): the plan, and so the episode, ends with the body still."""
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        # body v4 (2026-11-21): the clavicle costs 20x the other arm joints in the IK (open_lever_door's lines)
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True    # scapulohumeral rhythm (kin.RHYTHM_PARAMS)
        c = info["constants"]["objects"]
        release = math.radians(float(c[LATCH]["release_deg"]))
        unlocked = lambda cc: latch_q(cc) >= release + LATCH_OK
        p, R = obj_pose(ctx, LATCH)
        pt = p + TAB_R * R[:, 2] - np.array([0.0, 0.0, TAB_RAD])
        nrm = np.array([0.0, 0.0, -1.0])
        qL = B.point_q("L")
        bm = BarModel(ctx)
        ctx.blackboard["bar_model"] = bm
        return Plan(
            Step("L_reach", B.JointReach("L", lambda cc: latch_poses(cc, "L", pt, qL), qL, T=T_LREACH,
                                         grasp=(LATCH, PANEL)), lane="L"),
            Step("L_flip", B.ButtonPress("L", pt, nrm, LATCH, lambda cc: latch_q(cc) >= release + LATCH_MARGIN,
                                         hand_q=qL, F_set=F_SET, F_max=F_MAX, seek_max=0.05), lane="L",
                 after="L_reach"),
            Step("L_back", B.JointReach("L", lambda cc: [backed_off(cc, "L", L_BACK0)], qL, T=0.5,
                                        grasp=(DOOR, PANEL, LATCH)), lane="L", after="L_flip"),
            Step("L_home", JointHome("L"), lane="L", after="L_back", overlap_s=0.1),
            Step("R_reach", B.JointReach("R", lambda cc: [bm.via(door_q(cc))], bm.q_app, T=T_RREACH,
                                         grasp=(DOOR, PANEL)), lane="R"),
            Step("R_slide", WrapSlide("R", unlocked=unlocked), lane="R", after="R_reach"),
            Step("R_home", JointHome("R"), lane="R", after="R_slide", overlap_s=0.1),
            Step("rest", Rest(T_REST), lane="watch", after="R_home"),
        )


def _dump_log(policy, obs, a):
    """Diagnostics only (never changes an action): the executor log to $HGB_ADL_LOG_DIR on finish and twice a second."""
    import json
    import os
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 30 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
