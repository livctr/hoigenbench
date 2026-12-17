"""Reference plan for wash_basin (ADL, two-valve mixing faucet), 2026-11-21.

Design: the hip-hinge lean and the thumb opening, then the pointing-index close (BlendPush, BackOff, the
release and home order), with every environment knob fixed to the value of
the official run (97.60, E1-E7, audit OK). Nothing else changed.

A scripted policy on the public skill library plus the plan-local _lib modules leverlift (Lever, plan_push, LeverPush),
jointpath (JointPathReach), pour (particles in a container), seatlean (FLEX joint names) and seathinge (SeatedHinge). It
reads only `info` (the valves' published hinges, the basin's interior, the scene xml), `obs` (joint angles, the valves'
angles, the water particles) and the policy's private kinematic copy (ctx.kin): no simulator state, hooks, welds or
assist; every contact is the hand's.

    python reference/run_ref.py wash_basin \
        reference/wash_basin/plan.py <out> [--start h1]

Both hands at once, mirror-symmetric (text: "the left hand to the hot lever and the right hand to the cold lever ...
turn both levers open together ... turn both levers back"):
  * trunk lane: seathinge.SeatedHinge, a seated lean that HINGES AT THE HIPS (pelvis rolls forward on the seat, plus
    SPINE_DEG of spine flexion), the smallest of HIP_DEGS at which both opening poses are arm-only IK-tight (<= TIGHT_MM
    at the stroke's start and end) and the stroke's swing clears the hand; held until both levers are closed, then sits
    back (1.6 s).
  * reach: jointpath.JointPathReach from the lap (REACH_VIAS, planned on the hinged posture) to a pre-pose PRE_OPEN above
    and outside the thumb's start, fingers extended above the lever.
  * OPEN by the thumb alone: the thumb's pad on the lever's INNER side, the other fingers extended over it (CURL), the
    index not on the outer side (nothing to wedge the bar against). LeverPush settles the thumb onto the start on the
    MEASURED trunk (SETTLE_OPEN_T), then pushes the free end outward along its arc (hot to 55 deg, cold to 50), the hand
    turning TURN_WITH of the lever's turn; force-guarded (F_SET / F_MAX_OPEN); let go 12 mm back.
  * move over (RE_T): the hand goes over the lever's end to its OUTER side, in the "point" shape (index pointing, the
    other fingers curled), to the first PRE_CLOSES offset whose posture clears the lever by >= 8 mm; it waits there
    (HoldHand) until the basin holds N_STOP particles.
  * CLOSE by the index's pad at CLOSE_S from the pivot (the middle phalanx then lies on the bar, not on its end cap),
    finger toward the hub 20-40 deg down (CLOSE_GRID; the right hand the left's mirror image): BlendPush = LeverPush whose
    lift is the plan's JOINT blend from the touch posture to the stroke-end IK (the blend the plan's sweep check
    validated) plus Jacobian steps keeping the commanded contact on the lever's arc, paced by the commanded lever angle
    (w_lift W_C, LeverPush's force / lead guard). Released REL_OUT straight out and REL_UP (down) with the commanded
    wrist orientation held. A failed close backs off (BackOff: out + up) and re-plans (2 retries).
  * home: both hands Home 1.8 s, HOME_DELAY after both closes are done (the sit-back has started then).

Chosen constants and their reasons (dev runs, official start unless noted):
  Q_OPEN        hot 55 / cold 50 deg: hot a little further (text: warm water), ~33 C mixed, ~55 mL/s.
  HIP_DEGS      16-22 deg hip hinge tried smallest first; the shoulders come ~20 cm forward, elbow ~55 deg.
  SPINE_DEG     4 deg of spine flexion added to the hinge (a person leans mostly at the hips).
  TIGHT_MM      6 mm plan IK residual accepted at the opening stroke's start and end.
  HALF_AP       16 mm: the tip pinch's half aperture, the frame the thumb pad's push normal is measured in.
  GAP / GAP_CLOSE  10 / 12 mm: thumb / index pad short of the lever face at the end of the reach / move over.
  TURN_WITH / TURN_CLOSE  0.3: the hand turns with 30 % of the lever's turn (a held hand jams the bar diagonally).
  LEVER_R       7 mm: the lever capsule's radius (hoigenbench/sim/objects/a23_basin.py).
  N_STOP        520 particles: start closing a little under the rubric's 2/3 target (n_target 548), the water still
                running in while the levers close.
  F_SET, F_MAX_OPEN  8 / 18 N: the valves turn at 0.30 N m (~5.3 N at 57 mm); backing off at 14 N on contact transients
                made the thumb chatter.
  F_SET_C, F_MAX_C   10 / 14 N for the close (C4 full credit <= 15 N); measured peaks 8.5 / 11.3 N.
  PRESS         stiff_press 1.5 (the stiffness channel's maximum), lead 0.2 rad, press_in 5 mm: at the defaults the
                extended arm's thumb pressed 1.7 N, short of the 5.3 N needed.
  PRESS_CLOSE   lead 0.35 rad, press_in 8 mm: the finger pad is softer than the thumb.
  TILTS / YAWS  opening search grid: thumb forward, 0-40 deg down onto the inner side (probes).
  CURL          fingers EXTENDED over the lever during the opening so it swings out under them.
  THUMB_OK      links allowed on the lever during the opening sweep check.
  CLOSE_MODE / CLOSE_S  "point" at 45 mm: at 57 mm the contact walked onto the hemispherical end cap (normal ~30 deg off
                the tangent), at 37-40 mm toward the hub (too little torque).
  CLOSE_GRID    yaw 140 / 160, tilt (0, 0) / (0, 20): finger toward the hub 20-40 deg down (both levers
                closed in 0.63-0.8 s; yaw 130 jammed on the cap).
  PADS_OK       Index4 / its pad / Index3: links allowed on the lever during the closing sweep check.
  SWEEP_M       3 mm sweep-check margin for the close.
  Q_END / DONE_Q  -4 / 3 deg: the plan's stroke end lies past the 0 stop (the hand lags its command by F / k ~ 1-2 cm at
                the finger pad); the stroke is done under 3 deg (the dead band is 5 deg).
  W_C           0.45 rad/s: the commanded lever angle's rate for the close (closes take 0.6-0.8 s).
  REL_OUT / REL_UP  30 mm straight out, 12 mm DOWN: 2 cm up lifted the finger lying under the bar's outer edge into it
                (8.7 N, never released).
  HOME_DELAY    1.0 s: homes during the sit-back put the arms into the chest and the hands met; after it, noisy
                (held-out starts); 1 s into it was best.
  LEAN_T / REACH_T / RE_T / SETTLE_T / SETTLE_OPEN_T  1.2 / 2.0 / 1.3 / 0.45 / 0.65 s: human-paced segments.
  PRE_DP / PRE_OPEN / REACH_VIAS / RE_VIAS / PRE_CLOSES  approach geometry (x mirrored for the right hand): from above-
                behind the thumb met the spout's nozzle; via x -0.05 the two thumbs met near the midline;
                ending the reach 3 cm above, the fingers still hit the levers, hence 6 cm and a measured settle.
Known loss: M4 3.6 / 6 (the opening reach's settle is a separate segment, LDLJ -10 vs -9; 7-11 mm forearm-to-belly
self-penetration on the way home).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import leverlift as LL  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import pour as PL  # noqa: E402
from _lib import seatlean as SL  # noqa: E402
from _lib import seathinge as SH  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Retry, Step  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.kin import DEFAULT_GROUPS, KeepOut  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402

SIDES = (("L", "hot"), ("R", "cold"))
Q_OPEN = {"L": math.radians(55.0), "R": math.radians(50.0)}
HIP_DEGS = (16.0, 18.0, 20.0, 22.0)
SPINE_DEG = 4.0
TIGHT_MM = 6.0
HALF_AP = 0.016
GAP = 0.010
GAP_CLOSE = 0.012
TURN_WITH = 0.3
TURN_CLOSE = 0.3
LEVER_R = 0.007
N_STOP = 520
F_SET, F_MAX_OPEN = 8.0, 18.0
F_SET_C, F_MAX_C = 10.0, 14.0
W_CENTER = 1e-3
PRESS = dict(stiff_press=1.5, lead_max=0.2, press_in=0.005)
PRESS_CLOSE = dict(stiff_press=1.5, lead_max=0.35, press_in=0.008)
TILTS = tuple((p, r) for p in (15.0, 30.0, 45.0) for r in (-15.0, 0.0, 15.0))
YAWS = (165, 180, 195, 210)
CURL = {"index": (0.1, 0.25), "middle": (0.15, 0.3), "ring": (0.2, 0.35), "little": (0.25, 0.4)}
THUMB_OK = ("Thumb2", "Thumb3", "Thumb3_pad")
CLOSE_MODE = "point"
CLOSE_S = 0.045
CLOSE_GRID = dict(yaws=(140, 160), tilts=((0.0, 0.0), (0.0, 20.0)))
PADS_OK = ("Index4", "Index4_pad", "Index3")
SWEEP_M = 0.003
Q_END = math.radians(-4.0)
DONE_Q = math.radians(3.0)
W_C = 0.45
REL_OUT, REL_UP = 0.03, -0.012
HOME_DELAY = 1.0
LEAN_T = 1.2
REACH_T = 2.0
PRE_DP = (-0.01, 0.0, 0.015)
REACH_VIAS = ((-0.09, 0.03, 0.26), (-0.07, 0.03, 0.26), (-0.05, 0.04, 0.24), (-0.06, 0.02, 0.24))   # +x = midline (L)
PRE_OPEN = (-0.01, 0.0, 0.06)
PRE_CLOSES = ((0.025, 0.025), (0.035, 0.03), (0.045, 0.035), (0.05, 0.05), (0.06, 0.06))
SETTLE_T = 0.45
SETTLE_OPEN_T = 0.65
RE_T = 1.3
RE_VIAS = ((-0.02, -0.03, 0.05), (-0.03, -0.04, 0.04), (0.0, -0.04, 0.06), (-0.03, -0.02, 0.07))   # +x = midline (L)


def _done(c, *names):
    st = c.blackboard.get("steps", {})
    return all(st.get(n) == "done" for n in names)


def ko_for(ctx, side, tag):
    """Plan keep-outs: the library's, with the basin as its own geoms and the faucet's own geoms except the lever
    being pushed."""
    k = ctx.kin
    ko = k.default_keep_outs(ctx.scene, side, cross_body=True, mounted="geom", containers=("wash_basin",),
                             exclude=("faucet", f"faucet_{tag}"))
    gs = [k.m.geom(g).name for g in range(k.m.ngeom)
          if k.m.geom(g).name.startswith("faucet") and not k.m.geom(g).name.startswith(f"faucet_{tag}_")
          and (int(k.m.geom_contype[g]) | int(k.m.geom_conaffinity[g]))]
    return ko + [KeepOut("geom", tuple(gs), DEFAULT_GROUPS, 0.010, "faucet_rest")]


def thumb_alone(hp: dict, side: str) -> dict:
    q = dict(hp)
    for f, (a, b) in CURL.items():
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"] = a, b
    return q


def pre_pose(ctx, side, lp, dp, assume=None, hip=0.0):
    """(arm posture, wrist Pose) with the wrist at lp.start + dp (same orientation), warm-started from lp.sol_start."""
    from hoigenbench.skills.kin import Pose
    k = ctx.kin
    with SH.assumed(ctx, hip):
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        if assume:
            k.set_commanded(assume)
        k.set_commanded({**lp.sol_start.targets, **lp.hand_q})
        P = Pose(np.asarray(lp.start.p, float) + np.asarray(dp, float), lp.start.R)
        sol = k.solve(side, P, trunk=False, keep_out=None, hand_q=lp.hand_q, iters=150, restarts=False)
    k.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="wb_plan", side=side, event="pre_pose", err_mm=round(1e3 * sol.pos_err_m, 1))
    return sol.targets, P


def hand_clear(ctx, side, tag, q, hand_q):
    """Smallest distance (m) between the side's hand / forearm geoms and the lever's geoms with the arm at posture q
    (kin model synced to the measured state)."""
    k = ctx.kin
    m, d = k.m, k.d
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    k.set_commanded({**q, **hand_q})
    k.mj.mj_kinematics(m, d)
    pre = "Left" if side == "L" else "Right"
    hand = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith((pre + "Hand", pre + "ForeArm"))
            and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))]
    lev = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == f"faucet_{tag}"
           and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))]
    best = 1.0
    for a in hand:
        for b in lev:
            best = min(best, float(k.mj.mj_geomDistance(m, d, a, b, 0.05, None)))
    k.sync(ctx.obs["mj_qpos"])
    return best


class HoldHand(Skill):
    """Keep the arm and hand where they are (claimed, nothing new written) until `until(ctx)`: the hand waits beside the
    lever in its closing shape (an unclaimed hand relaxes after 0.25 s and the relaxed thumb sank onto the
    lever: 3-6 N for 30 s, and the closing push then started from a hand already touching)."""
    name = "hold_hand"

    def __init__(self, side, until):
        self.until = until
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s, self.t_expected_end = 120.0, None

    def start(self, ctx):
        pass

    def step(self, ctx):
        return Status.DONE if self.until(ctx) else Status.RUNNING


class BlendPush(LL.LeverPush):
    """LeverPush whose lift is the plan's JOINT blend (from the posture at the touch to the plan's stroke-end
    solution), parameterised by the commanded lever angle theta (which keeps LeverPush's guard: it advances at w_lift
    only while the force is under F_set and theta leads the measured lever by < lead_max), plus up to 3 Jacobian steps
    per tick putting the commanded contact on the lever's arc at theta (the blend's orientation held). The plan's sweep
    check validated exactly this blend (start -> end solution) against the swinging lever (per-tick
    Jacobian strokes drifted the wrist deviation 5 -> 23 deg and the contact walked onto the end cap, stall at ~40 deg).
    Sets fail_flag[side] on failure (the back-off step reads it)."""

    def __init__(self, *a, fail_flag=None, q_plan_end=None, **kw):
        super().__init__(*a, **kw)
        self.fail_flag = fail_flag if fail_flag is not None else {}
        self.q_plan_end = q_plan_end

    def start(self, ctx):
        for a in ("qb0", "thb0"):
            if hasattr(self, a):
                delattr(self, a)
        self.lp_ = self._plan(ctx)               # the plan callable re-plans once the lever moved 3 deg:
        super().start(ctx)                       # fixed for the stroke (sol_end of THIS plan)

    def _drive(self, ctx):
        from hoigenbench.skills.kin import rotvec
        from hoigenbench.skills.reach import write
        if self.phase == "hold" and hasattr(self, "qb0"):
            write(ctx, {**self.qc, **self.hq})   # the Jacobian re-anchor after a blend jumped the hand
            return
        if self.phase != "lift":
            return super()._drive(ctx)
        lp = self.lp_
        if not hasattr(self, "qb0"):
            self.qb0, self.thb0 = dict(self.qc), float(self.theta)
        q1 = lp.sol_end.targets
        qe = self.q_plan_end if self.q_plan_end is not None else self.q_target
        u = float(np.clip((self.theta - self.thb0) / (qe - self.thb0), 0.0, 1.0)) if abs(qe - self.thb0) > 1e-6 else 1.0
        self.qc = {n: (1 - u) * v + u * float(q1.get(n, v)) for n, v in self.qb0.items()}
        L = self.lever                           # the blend's orientation, the contact on the lever's arc at theta
        goal = L.face(self.theta) + self.press_in * L.tangent(self.theta) + self.off
        _, Rb = self._fk_cmd(ctx)
        for _ in range(3):
            c, R = self._fk_cmd(ctx)
            dp = goal - c
            if float(np.linalg.norm(dp)) < 2e-4:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, rotvec(Rb @ R.T), joints=self.names)
            for n, v in dq.items():
                self.qc[n] += float(np.clip(v, -self.dq_max, self.dq_max))
        write(ctx, {**self.qc, **self.hq})

    def _release_posture(self, ctx):
        """The arm posture with the contact `drop` m back along -push and `back` m along back_dir, the COMMANDED wrist
        orientation held (LeverPush's turn_with goal differed from the blend's orientation by 15.6 deg and the
        release swung the finger back into the lever, 2 -> 30 deg)."""
        if not hasattr(self, "qb0"):
            return super()._release_posture(ctx)
        from hoigenbench.skills.kin import Pose
        L = self.lever
        t = L.tangent(L.q(ctx))
        c, R = self._fk_cmd(ctx)
        k = ctx.kin
        W = k.wrist(self.side)
        dp = -self.drop * t + (self.back * LL._unit(self.back_dir) if self.back_dir is not None and self.back else 0.0)
        sol = k.solve(self.side, Pose(W.p + dp, np.asarray(W.R, float)), trunk=False, keep_out=None, iters=100,
                      restarts=False)
        q_rel = dict(self.qc)
        q_rel.update({n: float(v) for n, v in sol.targets.items() if n in q_rel})
        ctx.mark(skill=self.name, event="release_plan", err_mm=round(1e3 * sol.pos_err_m, 1), held_R=True)
        return q_rel

    def step(self, ctx):
        st = super().step(ctx)
        if st == Status.FAILED:
            self.fail_flag[self.side] = True
        return st


class BackOff(Skill):
    """After a failed close, the hand moves straight away from the lever (out along -push, up) on a minimum-jerk
    joint blend (arm-only IK of the shifted wrist, orientation held) before the move over is re-planned (
    a retry settling straight to the planned start passed through the lever and pushed it open again). DONE at
    once when no close has failed."""
    name = "back_off"

    def __init__(self, side, lever, fail_flag, out=0.03, up=0.03, T=0.5):
        self.side, self.lever, self.flag = side, lever, fail_flag
        self.out, self.up, self.T = float(out), float(up), float(T)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s, self.t_expected_end = 5.0, None

    def start(self, ctx):
        from hoigenbench.skills.kin import ARM, Pose
        from hoigenbench.skills.reach import commanded
        self.active = bool(self.flag.get(self.side))
        self.t0 = ctx.t
        if not self.active:
            return
        self.flag[self.side] = False
        k = ctx.kin
        names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.q0 = commanded(ctx, names)
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        t = self.lever.tangent(self.lever.q(ctx))
        dp = -self.out * t + np.array([0.0, 0.0, self.up])
        sol = k.solve(self.side, Pose(np.asarray(W.p, float) + dp, np.asarray(W.R, float)), trunk=False, keep_out=None,
                      iters=120, restarts=False)
        self.q1 = {n: float(sol.targets.get(n, v)) for n, v in self.q0.items()}
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill=self.name, side=self.side, event="back_off", err_mm=round(1e3 * sol.pos_err_m, 1),
                 q_deg=round(math.degrees(self.lever.q(ctx)), 1))

    def step(self, ctx):
        from hoigenbench.skills.reach import blend, write
        if not self.active:
            return Status.DONE
        u = min(1.0, (ctx.t - self.t0) / self.T)
        u = u * u * u * (10 - 15 * u + 6 * u * u)
        write(ctx, blend(self.q0, self.q1, u))
        return Status.DONE if u >= 1.0 else Status.RUNNING


def _row(lp):
    return next(r for r in lp.table if r["mode"] == lp.mode and r["ytr"] == lp.yaw_tilt_roll)


def _mirror_grid(grid):
    """The right hand's search grid = the left's mirror image (yaw -> 360 - yaw, roll -> -roll)."""
    return dict(yaws=tuple((360 - y) % 360 for y in grid["yaws"]), tilts=tuple((p_, -r_) for p_, r_ in grid["tilts"]))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        for s, _ in SIDES:
            ctx.kin.set_container_keep_outs(("wash_basin",), side=s)
        C = info["constants"]["objects"]["faucet"]["valves"]
        lev, dn = {}, {}
        for s, tag in SIDES:
            v = dict(C[tag])
            v["tip_world"] = v["lever_tip_world_closed"]
            lev[s] = LL.Lever(ctx, "faucet", spec=v, q_key=f"faucet_q_{tag}", radius=LEVER_R)
            dn[s] = LL.Lever(ctx, "faucet", spec=v, q_key=f"faucet_q_{tag}", radius=LEVER_R, direction=-1, s=CLOSE_S)
        box: dict = {}
        fails: dict = {}

        def plan_all(c):
            if "lps" in box:
                return box
            hp = {s: LL.pinch_q(c, s, HALF_AP) for s, _ in SIDES}
            hq = {s: thumb_alone(hp[s], s) for s, _ in SIDES}
            box["base"] = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in SH.HIPS + SL.FLEX}

            def solve(cc, A):
                lps = {}
                for s, tag in SIDES:
                    kw = {"tilts": TILTS, "yaws": YAWS}
                    if s == "R" and "L" in lps:          # the mirror image of the left (the scene is symmetric)
                        y, p_, r_ = lps["L"].yaw_tilt_roll
                        kw = dict(yaws=((360 - y) % 360,), tilts=((p_, -r_),))
                    lp = LL.plan_push(cc, s, lev[s], Q_OPEN[s], modes=("thumb",), hand_qs={"thumb": hq[s]},
                                      frame_qs={"thumb": hp[s]}, turn_with=TURN_WITH, assume=A, gap=GAP,
                                      keep_out=ko_for(cc, s, tag), w_center=W_CENTER, top=8,
                                      sweep={"joint": f"faucet_{tag}_valve", "n": 6, "margin": 0.004,
                                             "allow": THUMB_OK}, **kw)
                    if lp is None:
                        return None
                    cc.mark(skill="wb_plan", side=s, event="lean_try", row=_row(lp))
                    lps[s] = lp
                return lps

            best = None
            for d in HIP_DEGS:
                with SH.assumed(c, d):
                    lp_d = solve(c, SH.hinge_targets(c, d, SPINE_DEG))
                if not lp_d:
                    continue
                rows = [_row(lp_d[s]) for s in lp_d]
                e = max(r["err0_mm"] for r in rows) + max(r["err1_mm"] for r in rows)
                tight = all(r["ok"] for r in rows) and all(r["err0_mm"] <= TIGHT_MM and r["err1_mm"] <= TIGHT_MM
                                                         for r in rows)
                key = (not tight, d if tight else e)
                if best is None or key < best[0]:
                    best = (key, d, lp_d)
                if tight:
                    break
            if best is None:
                raise RuntimeError("wash_basin: no opening pose at any lean")
            _, deg, lps = best
            box.update(deg=deg, lps=lps, hq=hq)
            c.mark(skill="wb_plan", event="plan", lean_deg=deg, rows={s: _row(lps[s]) for s in lps})
            return box

        def close_plan(c, s):
            """The closing pose for the lever where it is now: the index's pad on its outer side (the right: the left's
            mirror). A retry after the lever moved >= 3 deg re-plans at its new angle."""
            key = f"cl_{s}"
            if key in box and abs(dn[s].q(c) - box[key + "_q"]) < math.radians(3.0):
                return box[key]
            box[key + "_q"] = dn[s].q(c)
            tag = dict(SIDES)[s]
            kw = _mirror_grid(CLOSE_GRID) if s == "R" else dict(CLOSE_GRID)
            if s == "R" and "cl_L" in box and abs(box["cl_L_q"] - dn[s].q(c)) < math.radians(3.0):
                y, p_, r_ = box["cl_L"].yaw_tilt_roll
                kw = dict(yaws=((360 - y) % 360,), tilts=((p_, -r_),))
            sweep = {"joint": f"faucet_{tag}_valve", "n": 6, "margin": SWEEP_M, "allow": PADS_OK}
            lp = LL.plan_push(c, s, dn[s], Q_END, modes=(CLOSE_MODE,), turn_with=TURN_CLOSE, gap=GAP_CLOSE,
                              keep_out=ko_for(c, s, tag), w_center=W_CENTER, top=8, sweep=sweep, **kw)
            if lp is None:                      # fallback: the unmirrored grid
                lp = LL.plan_push(c, s, dn[s], Q_END, modes=(CLOSE_MODE,), turn_with=TURN_CLOSE, gap=GAP_CLOSE,
                                  keep_out=ko_for(c, s, tag), w_center=W_CENTER, top=8, sweep=sweep, **CLOSE_GRID)
            box[key] = lp
            c.mark(skill="wb_plan", side=s, event="close_plan", q_deg=round(math.degrees(dn[s].q(c)), 1),
                   row=_row(lp))
            return lp

        def home_delay(c):
            """The homes start HOME_DELAY s after both closes are done (the sit-back started then)."""
            if not _done(c, "L_close", "R_close"):
                return False
            box.setdefault("t_cl", c.t)
            return c.t - box["t_cl"] >= HOME_DELAY

        def filled(c):
            return int(np.count_nonzero(PL.in_container_mask(c, "wash_basin"))) >= N_STOP

        def A_of(c, frac=1.0):
            return SH.hinge_targets(c, plan_all(c)["deg"] * frac, SPINE_DEG * frac, base=box["base"])

        class HingedReach(JP.JointPathReach):
            """The path is planned / checked on the hinged posture (the pelvis where the hinge will have it)."""
            def _base(self, ctx, t_rel=None):
                f = 1.0 if t_rel is None else float(M.minjerk(min(1.0, t_rel / LEAN_T)))
                k = ctx.kin
                k.sync(SH.assumed_qpos(ctx, plan_all(ctx)["deg"] * f))
                k.set_commanded(ctx.cmd.targets)
                k.set_commanded(A_of(ctx, f))

        steps = [Step("trunk_lean", SH.SeatedHinge(lambda c: plan_all(c)["deg"], SPINE_DEG, T=LEAN_T, back=True,
                                                   T_back=1.6, until=lambda c: _done(c, "L_close", "R_close")),
                      lane="trunk")]
        for s, tag in SIDES:
            mx = np.array([-1.0, 1.0, 1.0]) if s == "R" else np.ones(3)

            def tgt(c, s=s, mx=mx):
                lp = plan_all(c)["lps"][s]
                q, P = pre_pose(c, s, lp, np.array(PRE_OPEN) * mx, A_of(c), hip=plan_all(c)["deg"])
                return q, P, lp.hand_q
            reach = HingedReach(s, tgt, T=REACH_T, pre=np.array(PRE_DP) * mx, vias=REACH_VIAS, mirror_x=True)
            re = JP.JointPathReach(s, None, T=RE_T, vias=RE_VIAS, mirror_x=True)

            def tgt_re(c, s=s, re=re):
                lp = close_plan(c, s)
                t = dn[s].tangent(dn[s].q(c))
                re.pre = -0.015 * t + np.array([0.0, 0.0, 0.015])   # arrive along the push, from a little above
                for out_, up_ in PRE_CLOSES:
                    q, P = pre_pose(c, s, lp, -out_ * t + np.array([0.0, 0.0, up_]))
                    cl = hand_clear(c, s, dict(SIDES)[s], q, lp.hand_q)
                    if cl >= 0.008:
                        break
                c.mark(skill="wb_plan", side=s, event="pre_close", out_up=(out_, up_), clear_mm=round(1e3 * cl, 1))
                return q, P, lp.hand_q
            re.target = tgt_re
            parts = (f"faucet_{tag}",)
            steps += [
                Step(f"{s}_reach", reach, lane=s),
                Step(f"{s}_open", LL.LeverPush(s, lev[s], (lambda c, s=s: plan_all(c)["lps"][s]), Q_OPEN[s], parts,
                                               F_set=F_SET, F_max=F_MAX_OPEN, turn_with=TURN_WITH, hold_s=0.3,
                                               w_lift=0.35, v_free=0.025, **PRESS,
                                               drop=0.012, release_T=0.35, stall_s=0.8, stall_ok=math.radians(12.0),
                                               timeout_s=8.0, settle_T=SETTLE_OPEN_T),
                     lane=s, after=f"{s}_reach", when=lambda c: _done(c, "L_reach", "R_reach"),
                     on_fail=Retry(f"{s}_open", 2)),
                Step(f"{s}_back", BackOff(s, dn[s], fails), lane=s, after=f"{s}_open"),
                Step(f"{s}_over", re, lane=s, after=f"{s}_back"),
                Step(f"{s}_wait", HoldHand(s, filled), lane=s, after=f"{s}_over"),
                Step(f"{s}_close", BlendPush(
                    s, dn[s], (lambda c, s=s: close_plan(c, s)), Q_END, parts,
                    F_set=F_SET_C, F_max=F_MAX_C, turn_with=TURN_CLOSE, w_lift=W_C, **PRESS_CLOSE,
                    hold_s=0.2, drop=REL_OUT, back=REL_UP, back_dir=(0.0, 0.0, 1.0), release_T=0.5, stall_s=1.0,
                    stall_ok=math.radians(4.0), timeout_s=10.0, settle_T=SETTLE_T,
                    fail_flag=fails, done_q=DONE_Q, over=0.5),
                     lane=s, after=f"{s}_wait", on_fail=Retry(f"{s}_back", 2)),
                Step(f"{s}_home", Home(s, T=1.8), lane=s, after=f"{s}_close", overlap_s=0.2, when=home_delay),
            ]
        return Plan(*steps)
