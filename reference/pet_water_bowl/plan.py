"""Reference plan for pet_water_bowl (ADL-090, task v2: hollow bowl), 2026-11-21.

A scripted policy on the public skill library plus the plan-local helpers in reference/_lib: rimgrip (
the one-hand rim grip, thumb INSIDE the wall, fingers outside) and leverlift (the faucet lever pushed along
its arc by hand contact). It reads only `info` / `obs` and the policy's private kinematic copy (ctx.kin): no simulator
state, no hooks, no welds, no assist.

    python reference/run_ref.py pet_water_bowl \
        reference/pet_water_bowl/plan.py <out_dir> [--start h1]

Right hand (one skill, `PetBowl`, a subclass of rimgrip.InRimCarry; every arm motion is one blended joint spline of
overlapping minimum-jerk segments through IK knots, the trunk included):
  reach over the bowl, take its far rim (thumb inside, fingers outside; rimgrip's InRimShape), close on force, lift 10 cm,
  carry it over the sink basin while turning it PSI_D deg about the vertical, tip it sideways (about the world y axis =
  the radial line through the grip, through the bowl's mid-height centre) so the old water runs out into the basin,
  set it upright; the bowl turns ~25 deg in the hand about the grip line during the dump, so the measured tilt is
  turned back (hand + bowl about the grip point, re-solved IK) on the move under the faucet outlet (rim FILL_GAP under
  it); there a level servo (integral of the measured tilt, IK every 0.15 s, first-order follow) holds it level while
  it fills; when the lever is down again, carry it back to the mat (lifted, the servo's correction kept), set it down
  (InRimCarry's servo + guarded descent), open, retreat; then home. The grip force follows the load (bowl + water).
Left hand: when the tour starts it comes up off the lap to wait over the counter's front edge (L_READY: its elbow
  then clears the chair back while the trunk turns toward the sink); on the bowl's arrival leverlift.planned_reach +
  LeverPush lift the lever from below by its free end to Q_ON and let go (it stays); a second planned reach waits over
  the lever and pushes it down to Q_OFF once N_STOP particles are in the bowl; back to L_READY; home after the bowl is
  let go.

Constants (all poses from info["constants"] + IK; hand shapes come from the rimgrip search). Chosen on the official
start in dev runs (and offline IK / clearance probes):
  AZ        rim azimuths tried for the grasp (deg, world): rimgrip's 60 / 90 / 30 (far right of the bowl, reach-over).
  PSI_D, PSI  the bowl's turn about the vertical at the dump / under the outlet (deg): 30 puts the grip on the far rim;
            psi 45-60 brought the hand within 7-19 mm of the spout (palm on the spout, bowl knocked out).
  DUMP_C    the bowl's mid-height centre over the basin while tipping (m): clear of the spout column, the lip inside
            the basin. TILT 110 deg about +y: 28 / 28 old water in the basin. The +x (toward the person) tilt
            turns the bowl 20-47 deg in the hand about the grip line (the pinch's weak axis) and slipped it.
  FILL_D, FILL_GAP  the bowl centre's offset from the outlet axis and the rim's depth under the outlet (m): 45 mm of
            hand-spout clearance and room for the left hand under the lever (gap 0.10: the left reach
            failed against the bowl).
  GRIP_LOAD 12 x the held weight (held the bowl better than 9; C2 median ~10, full credit <= 25).
  COCK_PER_KG  deg of hand turn about the grip line per kg (the rim grip's measured compliance) for the light-bowl knots.
  Q_ON 12 deg (43 % flow): at 25 deg the stream jostled and splashed ~13 particles out; N_STOP 222 particles =
            push the lever down then (~70 % of the brim at the end; the band is 60-90 %).
  L_LIFT    the left reach's rise over the counter edge (0.02: the fist's curled fingers swept the edge, 380 N).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import leverlift as LL  # noqa: E402
from _lib import pour as PL  # noqa: E402
from _lib import rimgrip as RG  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import motion as _M  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.motion import _exp, _rotvec  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.reach import Home, commanded, write  # noqa: E402

E = os.environ
R, L, OBJ = "R", "L", "bowl"
AZ = [float(a) for a in E.get("PW_AZ", "60,90,30").split(",")]
SHAPE = {"over": 35.0, "w_orient": 1.0, "d_thumb": 0.012, "d_fing": 0.034}       # rimgrip's InRimShape keywords
GRIP_LOAD = float(E.get("PW_LOAD", "12"))      # grip force / weight held (rimgrip's 9; C2 full credit <= 25)
PSI = float(E.get("PW_PSI", "30"))
PSI_D = float(E.get("PW_PSID", "30"))
DUMP_C = tuple(float(v) for v in E.get("PW_DUMPC", "0.02,0.20,0.90").split(","))
K_LEV = float(E.get("PW_KLEV", "2.5"))        # 1/s: level servo gain (integral of the bowl's tilt, about the grip)
LEV_DT = 0.15                                  # s between level-servo IK updates
LEV_TAU = 0.2                                  # s: the arm's first-order approach to the latest servo solution
LEV_MAX = math.radians(30.0)
UP_DWELL = 0.25                                # s: the bowl upright over the basin before the move to the outlet
T_TO_FILL = float(E.get("PW_TFILL", "1.6"))
T_BACK = tuple(float(v) for v in E.get("PW_TBACK", "1.6,1.8").split(","))   # s: outlet -> lifted -> over the mat   # s: upright over the basin -> under the outlet
TILT = float(E.get("PW_TILT", "110"))
T_AXIS = tuple(float(v) for v in E.get("PW_TAXIS", "0,1,0").split(","))   # world axis of the dump tilt
DUMP_HOLD = float(E.get("PW_DHOLD", "0.8"))
FILL_D = tuple(float(v) for v in E.get("PW_FILLD", "0.045,0.005").split(","))
FILL_GAP = float(E.get("PW_GAP", "0.14"))
LIFT = 0.10
COCK_PER_KG = float(E.get("PW_COCK", "28"))
Q_ON = math.radians(float(E.get("PW_QON", "12")))
Q_OFF = math.radians(0.6)
LEVER_S = 0.115            # m from the pivot: 15 mm from the lever's free end (it is 0.130 m long)
N_FULL = 245               # the rubric's 'full' count (0.75 V_brim / v_p)
N_STOP = int(E.get("PW_NSTOP", "222"))
FILL_MAX_S = float(E.get("PW_FILLMAX", "16"))  # s at the outlet before the right hand gives up waiting for the lever
LEV_PARTS = ("faucet", "faucet_lever")
L_LIFT = float(E.get("PW_LLIFT", "0.05"))     # m: the left reach's rise over the counter edge (0.02: the curled
                                               # fingers of the 'side' fist swept the counter's front edge, 380 N)
STOP_AT = E.get("PW_STOP", "")
DBG = E.get("PW_DBG", "0") == "1"
L_READY = tuple(float(v) for v in E.get("PW_LREADY", "-0.20,-0.12,0.86").split(","))  # left wrist waiting pose (m)
T_HOME = float(E.get("PW_THOME", "1.6"))      # s: both hands' return to the lap
T_DN = float(E.get("PW_TDN", "0"))            # s: the left reach over the lever for the push-down (0: Reach's own)
L_EARLY = E.get("PW_LEARLY", "0") == "1"      # the left reach starts as the bowl leaves for the outlet (else on arrival)                 # dev: stop the right hand's tour after this phase


def PP_commanded(ctx, names) -> dict:
    return RG.PP.commanded(ctx, names)


def n_in(ctx) -> int:
    return int(np.count_nonzero(PL.in_container_mask(ctx, OBJ)))


def steps(c) -> dict:
    return c.blackboard.get("steps", {})


class JointMove(Skill):
    """Move one arm on a minimum-jerk joint path to an IK pose of its wrist (arm only, orientation kept as it is at
    the start), hand unchanged: the free left hand comes up off the lap to wait over the counter's front edge (its
    elbow then stays clear of the chair back while the trunk turns toward the sink: LeftArm-chair 2.6 s in a dev run)."""
    name = "joint_move"

    def __init__(self, side, p_world, T=1.2, timeout_s=10.0):
        self.side, self.p, self.T, self.timeout_s = side, np.asarray(p_world, float), float(T), timeout_s
        self.claims = (f"{side}_arm",)

    def start(self, ctx) -> None:
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        W = k.wrist(self.side)
        ko = k.default_keep_outs(ctx.scene, self.side)
        sol = k.solve(self.side, Pose(self.p, W.R), trunk=False, keep_out=ko, iters=200, restarts=True)
        self.names = [n for n in sol.targets if n.startswith(self.side + "_") and not RG.PP._is_hand(n)
                      and any(j in n for j in ("clav", "shoulder", "elbow", "forearm", "wrist"))]
        self.q0 = commanded(ctx, self.names)
        self.q1 = {n: float(sol.targets[n]) for n in self.names}
        k.sync(ctx.obs["mj_qpos"])
        self.t0 = ctx.t
        ctx.mark(skill=self.name, side=self.side, event="plan", p=np.round(self.p, 3).tolist(), ok=bool(sol.ok),
                 err_mm=round(float(sol.pos_err_m) * 1e3, 1))

    def step(self, ctx):
        u = _M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        write(ctx, {n: self.q0[n] + u * (self.q1[n] - self.q0[n]) for n in self.names})
        return Status.DONE if u >= 1.0 else Status.RUNNING


class PetBowl(RG.InRimCarry):
    """InRimCarry with a tour between the lift and the set-down: over the basin, tip, upright, hold under the
    outlet (load-following cock) until `fill_done(ctx)`, then back over the mat; the set-down is InRimCarry's."""
    cock_deg = 0.0             # the static cock off: this skill turns the hand with the measured load instead
    via_overlap = 0.25
    hand_stiff = 1.5

    def __init__(self, *a, fill_done=None, m_water=0.00137, **kw):
        super().__init__(*a, **kw)
        self.fill_done = fill_done or (lambda c: False)
        self.m_water = m_water

    # ---- plan-time knots ------------------------------------------------------------------------------------------
    def _wrist_at(self, pg, Rg, th_deg, om=None):
        """The wrist when the bowl frame is at (pg, Rg) with the grip as at the grasp, turned th_deg about the grip
        line (the rim tangent through the grip point, carried with the bowl): the rim grip's cock construction; om (world
        rotation vector, rad): a further turn of hand + bowl about the grip point (the level servo's correction)."""
        P1, p0, R0 = self.poses[1], self.p0, self.R0
        dR = Rg @ R0.T
        W = Pose(pg + dR @ (P1.p - p0), dR @ P1.R)
        c = pg + dR @ (self._c0 - p0)
        u = dR @ self._u0
        Rc = _exp(math.radians(th_deg) * u / np.linalg.norm(u))
        if om is not None:
            Rc = _exp(np.asarray(om, float)) @ Rc
        return Pose(c + Rc @ (W.p - c), Rc @ W.R)

    def start(self, ctx) -> None:
        super().start(ctx)
        g = min(self.grasp(ctx), key=lambda g_: float(np.linalg.norm(
            RG.PP._wrist_pose(self.shape, float(g_["w"]), g_["c"], np.asarray(g_["u"], float), g_["a"]).p
            - self.poses[1].p)))
        self._c0, self._u0 = np.asarray(g["c"], float), np.asarray(g["u"], float)
        c = ctx.info["constants"]
        em = c["objects"]["faucet"]["emitter"]
        bc = c["objects"][OBJ]
        outlet = np.asarray(em["outlet"], float)
        rim = float(bc["rim_z"])
        mid = np.array([0.0, 0.0, 0.5 * rim])                    # the bowl's mid-height centre (bowl frame)
        p0, R0 = self.p0, self.R0
        Rpsi = _exp(math.radians(PSI) * np.array([0.0, 0.0, 1.0])) @ R0
        Rd = _exp(math.radians(PSI_D) * np.array([0.0, 0.0, 1.0])) @ R0
        self._Rfill = Rpsi
        m0 = self.mass + 28 * self.m_water                        # bowl + old water
        self._m_bowl = self.mass
        th0 = COCK_PER_KG * m0
        th_e = COCK_PER_KG * self.mass                            # empty (after the dump)
        th_f = COCK_PER_KG * (self.mass + N_FULL * self.m_water)   # full

        def at_mid(pm, Rg):                                        # bowl frame origin from its mid-height centre
            return np.asarray(pm, float) - Rg @ mid

        dc = np.asarray(DUMP_C, float)
        tilt = lambda d: _exp(math.radians(d) * np.asarray(T_AXIS, float)) @ Rd      # noqa: E731
        fill_p = np.array([outlet[0] + FILL_D[0], outlet[1] + FILL_D[1], outlet[2] - FILL_GAP - rim])
        G = self.G
        back_p = 0.5 * (fill_p + np.asarray(G.p, float))
        back_p[2] = max(fill_p[2], float(G.p[2]) + LIFT)
        Rback = _exp(0.5 * math.radians(PSI) * np.array([0.0, 0.0, 1.0])) @ R0
        names = ["load", "lift", "over", "t45", "tilt", "up", "fill0", "back", "hov", "down"]
        gp = np.asarray(G.p, float)
        self.spec = {"load": (p0 + np.array([0, 0, 0.002]), R0, th0), "lift": (p0 + np.array([0, 0, LIFT]), R0, th0),
                     "over": (at_mid(dc, Rd), Rd, th0), "t45": (at_mid(dc, tilt(0.5 * TILT)), tilt(0.5 * TILT), th0),
                     "tilt": (at_mid(dc, tilt(TILT)), tilt(TILT), th0), "up": (at_mid(dc, Rd), Rd, th_e),
                     "fill0": (fill_p, Rpsi, th_e), "back": (back_p, Rback, th_e),
                     "hov": (gp + np.array([0, 0, self.hover]), R0, th_e), "down": (gp, R0, th_e)}
        poses = [self._wrist_at(*self.spec[n]) for n in names]
        qs, bad, err = self._chain(ctx, [self.poses[0], self.poses[1]] + poses, [self.q_grip] * (len(poses) + 2))
        errs = self._errs[2:]
        self.K = dict(zip(names, qs[2:]))
        self.KP = dict(zip(names, poses))
        ctx.mark(skill="pet_bowl", event="tour_plan", th=[round(th0, 1), round(th_e, 1), round(th_f, 1)],
                 knots={n: e for n, e in zip(names, errs)}, fill_p=np.round(fill_p, 3).tolist())
        # the set-down knots (InRimCarry's servo / no_rise read poses[3] / poses[4] and q_hov / q_down)
        self.poses = list(self.poses[:3]) + [poses[8], poses[9]] + list(self.poses[5:])
        self.qs = list(self.qs[:3]) + [self.K["hov"], self.K["down"]] + list(self.qs[5:])
        self.t_expected_end = None
        self.timeout_s = 90.0

    # ---- run time -------------------------------------------------------------------------------------------------
    def _load(self, ctx) -> float:
        """Water in the bowl (kg) from the particle count, and the grip target follows the weight held."""
        mw = n_in(ctx) * self.m_water
        self.mass = self._m_bowl + mw
        return mw

    def step(self, ctx):
        ph = self.phase
        if ph in ("tour", "tour2", "fill"):
            return self._tour_step(ctx)
        r = super().step(ctx)
        if ph == "close" and self.phase == "carry":
            K = self.K
            T = [0.5, 1.0, 1.7, 0.9, 0.9, 1.0]
            ks = [self.qs[1], K["load"], K["lift"], K["over"], K["t45"], K["tilt"], K["up"]]
            t, timing = 0.0, []
            for i, Ti in enumerate(T):
                timing.append((t, Ti))
                ov = {1: 0.45, 2: 0.25, 3: 0.4, 4: 0.0}.get(i, 0.25)    # overlap with the next segment (4: dwell)
                t += Ti * (1.0 - ov) + (DUMP_HOLD if i == 4 else 0.0)
            self._spl_tour = self._spline(ks, timing)
            self.phase, self.t0 = "tour", ctx.t
            ctx.blackboard["pwb_tour"] = ctx.t
            ctx.mark(skill="pet_bowl", event="tour", T=round(self._spl_tour.T, 2))
        return r

    def _tour_step(self, ctx):
        t = ctx.t - self.t0
        if self.phase == "tour":
            self._load(ctx)
            self._arm(ctx, self._spl_tour(t))
            self._grip(ctx)
            if t >= self._spl_tour.T + UP_DWELL:
                # the bowl turns in the hand at the dump (20-25 deg about the grip): level it again before the
                # move to the outlet (the measured tilt as a turn of hand + bowl about the grip point)
                zb = np.asarray(ctx.scene.obj(OBJ).R, float)[:, 2]
                e = np.cross(zb, [0.0, 0.0, 1.0])
                sn = float(np.linalg.norm(e))
                om = e / sn * math.asin(min(1.0, sn)) if sn > 1e-6 else np.zeros(3)
                n = float(np.linalg.norm(om))
                self._om = om * min(1.0, LEV_MAX / n) if n > 1e-9 else om
                # the spec's om is about the grip at the fill pose: express the measured turn in the bowl frame
                Wf = self._wrist_at(*self.spec["fill0"], om=self._om)
                qs, bad, err = self._chain(ctx, [Wf], [self.q_grip])
                self._q_fill = qs[0]
                ctx.mark(skill="pet_bowl", event="relevel", tilt_deg=round(math.degrees(n), 1), ik_err_mm=round(err * 1e3, 1),
                         n_in=n_in(ctx))
                q_up = PP_commanded(ctx, self.names)
                self._spl_tour2 = self._spline([q_up, self._q_fill], [(0.0, T_TO_FILL)])
                ctx.blackboard["pwb_to_fill"] = ctx.t
                self.phase, self.t0 = "tour2", ctx.t
            return RG.PP.Status.RUNNING
        if self.phase == "tour2":
            self._load(ctx)
            self._arm(ctx, self._spl_tour2(t))
            self._grip(ctx)
            if t >= self._spl_tour2.T:
                ctx.mark(skill="pet_bowl", event="at_fill", n_in=n_in(ctx))
                ctx.blackboard["pwb_at_fill"] = ctx.t
                if STOP_AT == "tour":
                    return RG.PP.Status.DONE
                self.phase, self.t0 = "fill", ctx.t
                self._lv_t = ctx.t
                self._q_cur = dict(self._q_fill)
                self._q_goal = dict(self._q_fill)
            return RG.PP.Status.RUNNING
        if self.phase == "fill":
            self._load(ctx)
            self._level(ctx, "fill0")
            self._arm(ctx, [self._q_cur[n] for n in self.names])
            self._grip(ctx)
            if self.fill_done(ctx) or t > FILL_MAX_S:
                om_l = self._Rfill.T @ self._om
                ctx.mark(skill="pet_bowl", event="fill_end", n_in=n_in(ctx), t=round(t, 2),
                         om_deg=np.round(np.degrees(self._om), 1).tolist())
                if STOP_AT == "fill":
                    return RG.PP.Status.DONE
                ks = ["back", "hov", "down"]
                Ws = [self._wrist_at(*self.spec[k], om=self.spec[k][1] @ self._Rfill.T @ self._om) for k in ks]
                qs, bad, err = self._chain(ctx, Ws, [self.q_grip] * 3)
                ctx.mark(skill="pet_bowl", event="back_plan", errs=self._errs, om_local=np.round(om_l, 3).tolist())
                q_now = dict(self._q_cur)
                Tb = T_BACK
                self._spl_carry = self._spline([q_now, qs[0], qs[1]], [(0.0, Tb[0]), (0.6 * Tb[0], Tb[1])])
                self.Tc = self._spl_carry.T
                self.q_hov, self.q_down = qs[1], qs[2]
                self.poses[3], self.poses[4] = Ws[1], Ws[2]
                self.qs[3], self.qs[4] = qs[1], qs[2]
                self.phase, self.t0 = "carry", ctx.t          # InRimCarry: carry -> servo / no_rise -> down -> open
            return RG.PP.Status.RUNNING
        return RG.PP.Status.RUNNING

    def _level(self, ctx, knot):
        """Level servo while held still: every LEV_DT the bowl's measured tilt (obs) is integrated into a turn `om`
        of hand + bowl about the grip point (gain K_LEV), the wrist pose re-solved by IK (seeded at the commanded
        pose), and the arm follows the solution with a LEV_TAU first-order lag (no steps)."""
        if ctx.t - self._lv_t >= LEV_DT - 1e-9:
            dtl = LEV_DT if self._lv_t > 0 else 0.0
            self._lv_t = ctx.t
            zb = np.asarray(ctx.scene.obj(OBJ).R, float)[:, 2]
            e = np.cross(zb, [0.0, 0.0, 1.0])
            if np.linalg.norm(e) > math.radians(0.5) and self._F(ctx) > 1.0:
                self._om = self._om + K_LEV * dtl * e
                n = float(np.linalg.norm(self._om))
                if n > LEV_MAX:
                    self._om *= LEV_MAX / n
                W = self._wrist_at(*self.spec[knot], om=self._om)
                ctx.kin.sync(ctx.obs["mj_qpos"])
                ctx.kin.set_commanded(ctx.cmd.targets)
                sol, q = self._ik(ctx, W, self.q_grip, restart=False)
                ctx.kin.sync(ctx.obs["mj_qpos"])
                qg = {n_: float(q.get(n_, self._q_goal[n_])) for n_ in self.names}
                if DBG:
                    dq = max(abs(qg[n_] - self._q_goal[n_]) for n_ in self.names)
                    big = max(self.names, key=lambda n_: abs(qg[n_] - self._q_goal[n_]))
                    ctx.mark(skill="pet_bowl", event="lev", om=np.round(np.degrees(self._om), 1).tolist(),
                             dq_deg=round(math.degrees(dq), 2), big=big, ik=round(float(sol.pos_err_m) * 1e3, 1))
                self._q_goal = qg
        a = min(1.0, ctx.dt / LEV_TAU)
        self._q_cur = {n: self._q_cur[n] + a * (self._q_goal[n] - self._q_cur[n]) for n in self.names}

    def _grip(self, ctx):
        if self.phase in ("carry", "servo", "down", "tour", "tour2", "fill"):
            self._load(ctx)
        super()._grip(ctx)


@FH.dump_log_hook
class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        o = ctx.scene.obj(OBJ)
        p0, R0 = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
        goal = lambda c: Pose(p0.copy(), R0.copy())                                    # noqa: E731
        grasp = lambda c: RG.rim_grasps(c, R, OBJ, AZ, shape=RG.InRimShape.of(c, R, OBJ, **SHAPE),  # noqa: E731
                                        approach_deg=90.0)
        off_done = lambda c: steps(c).get("L_down") in ("done", "failed")              # noqa: E731
        bowl = PetBowl(R, OBJ, grasp, goal, shape_kw=SHAPE, supports=("mat",), pre=0.10, grip_load=GRIP_LOAD,
                       apex=0.3, timeout_s=90.0, hover=0.06, stiff_arm=1.4, fill_done=off_done)
        lev_up = LL.Lever(ctx, "faucet", s=LEVER_S)
        lev_dn = LL.Lever(ctx, "faucet", s=LEVER_S, direction=-1)
        lp_up, reach_up = LL.planned_reach(L, lev_up, Q_ON, modes=("side", "pads", "point"), lift=L_LIFT)
        lp_dn, reach_dn = LL.planned_reach(L, lev_dn, Q_OFF, modes=("point", "pads", "side"), label="leverpush_down",
                                           lift=L_LIFT, reach_kw=({"T": T_DN} if T_DN else None))
        to_fill = lambda c: "pwb_to_fill" in c.blackboard if L_EARLY else "pwb_at_fill" in c.blackboard  # noqa: E731
        full = lambda c: n_in(c) >= N_STOP                                             # noqa: E731
        st = [Step("R_bowl", bowl, lane=R),
              Step("R_home", Home(R, T=T_HOME), lane=R, after="R_bowl")]
        toured = lambda c: "pwb_tour" in c.blackboard                                  # noqa: E731
        bowl_done = lambda c: steps(c).get("R_bowl") in ("done", "failed")             # noqa: E731
        if STOP_AT not in ("tour",):
            st += [Step("L_ready", JointMove(L, L_READY, T=1.4), lane=L, when=toured),
                   Step("L_reach", reach_up, lane=L, after="L_ready", when=to_fill),
                   Step("L_lift", LL.LeverPush(L, lev_up, lp_up, Q_ON, LEV_PARTS, hold_s=0.2, drop=0.035),
                        lane=L, after="L_reach"),
                   Step("L_dn_reach", reach_dn, lane=L, after="L_lift"),
                   Step("L_down", LL.LeverPush(L, lev_dn, lp_dn, Q_OFF, LEV_PARTS, hold_s=0.2, drop=0.03, F_set=8.0,
                                               F_max=14.0, lead_max=0.15, v_free=0.06), lane=L, after="L_dn_reach",
                        when=full),
                   Step("L_park", JointMove(L, L_READY, T=1.4), lane=L, after="L_down", overlap_s=0.1),
                   Step("L_home", Home(L, T=T_HOME), lane=L, after="L_park", when=bowl_done)]
        return Plan(*st)
