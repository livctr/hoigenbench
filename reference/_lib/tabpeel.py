"""tabpeel (2026-12-09): two-hand PEEL of a tab / flap off a surface. OPT-IN: nothing uses this file unless a plan imports it.

Why (measured): on a seated body the hand cannot come from above a tab 0.82 m high (every "hand axis down" pinch is
60-350 mm out of reach) and the key pinch (keypinch.KeyShape) leaves the index 37 mm past the pinch along the tab, so it meets the rim at
strip 1 for any pull angle. What is reachable AND leaves nothing under the pinch: a palm-down SIDE pinch, fingers ALONG the crease (the tab
between the thumb pad and the index, forearm from the near side), so the tab's rotation during the peel is forearm roll.

Pieces:
  side_pinch(ctx, side, half, frame, origin=, sign=, phis=, hand_axis=, obstacles=, off=) -> padpinch.PadGrasp
      padpinch.plan on the tab box (pinched across its thickness) with the hand's long axis asked along `hand_axis` (object frame: give
      the crease direction) and the cup / surface as obstacles; first candidate whose IK reaches `frame` within ik_mm.
  TabPeel(side, key, grasp, frame_fn, front_fn, entities=, ...)   arm + hand Skill, from a pre pose near grasp.wrist(frame, back):
      pre / in (tracks the MEASURED tab frame) -> close (both sides, guarded) -> hold (ONE force integrator: the thumb; the index is the
      position anchor) -> peel -> lay-back -> open -> retreat. The peel re-aims every tick: front_fn(ctx) gives the measured peel front
      (dict k, n, front, out, up, chain, total, hinge); the tab root is asked at front + u (chain + lead), u = the pull direction at
      `theta_deg` from the surface (90 = straight up; the hinge-chain seal models need the load NORMAL to the surface, so pull near 90 and
      NOT at 180), the tab turned along u, lead growing while the strip holds and cut back when the base lifts; wrist target rate-limited.
      Pinch lost / slipped -> open, re-seat on the measured tab (<= regrips). All strips free -> on_free(ctx) (e.g. lift the other hand),
      arc about front_fn's hinge to lay_deg, open.  Blackboard: key_held / _F / _slip_mm / _k / _regrips / _free / _done / _lost.
  yogurt_frame(ctx), yogurt_front(ctx): the two callbacks for k8_yogurt_cup with the opt-in hinged tab (obs extra lid_tab / lid_sealed).
The counter-hold is keyseat.PalmHold (arm force servo); WHERE it presses decides everything (tipping lines).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import rotvec
from hoigenbench.skills.reach import write

from . import finehand as FH
from . import keyseat as KS
from . import padpinch as PD

FINGERS = ("thumb", "index", "middle", "ring", "little")


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def side_pinch(ctx, side, half, frame, *, origin, sign, phis, hand_axis, obstacles=(), off=(0.0, 0.0, 0.0), cone_deg=25.0, w_axis=30.0,
               ik_mm=4.0, prefer_phi=None, verbose=True):
    """phis are solved in the given order, each warm-started from the previous (a single phi can land in a degenerate solve); prefer_phi (deg):
    take the reachable candidate nearest to it instead of the cheapest."""
    gs = PD.plan(ctx, side, half, 2, sign=sign, obstacles=obstacles, phis=np.radians(np.asarray(phis, float)), origin=origin, off=off, pose=frame,
                 ik=True, ko=FH.keep_outs(ctx, side, table=True), top=len(phis), hand_axis=np.asarray(hand_axis, float), cone_deg=cone_deg, w_axis=w_axis)
    ok = [g for g in gs if g.ik["err_mm"] <= ik_mm] or gs
    g = ok[0] if prefer_phi is None else min(ok, key=lambda c: abs((math.degrees(c.phi) - prefer_phi + 180.0) % 360.0 - 180.0))
    if verbose:
        pr = g.report()["parts"]
        print("TABPEEL pinch", side, "phi", round(math.degrees(g.phi)), "ik", g.ik, "thumb_n", round(pr["thumb_n_deg"]), "finger_n", round(pr["finger_n_deg"]),
              "gap_mm", round(pr["gap_mm"], 1), "clear obj/obs mm", round(pr["clear_obj_mm"], 1), round(pr["clear_obs_mm"], 1), flush=True)
    return g


def frame_of(root, x, y_hint):
    x = _unit(x)
    y = _unit(np.asarray(y_hint, float) - (np.asarray(y_hint, float) @ x) * x)
    return np.asarray(root, float), np.stack([x, y, np.cross(x, y)], 1)


def _blend(P0, P1, u):
    rv = rotvec(P1[1] @ P0[1].T)
    a = float(np.linalg.norm(rv))
    R = P0[1] if a < 1e-9 else KS._rot(rv / a, u * a) @ P0[1]
    return P0[0] + u * (P1[0] - P0[0]), R


class TabPeel(Skill):
    name = "tab_peel"

    def __init__(self, side, key, grasp, frame_fn, front_fn, *, entities, F_goal=10.0, F_touch=0.4, back=0.03, open_m=0.008, v_close=0.02,
                 kf=1.2e-3, T_pre=0.5, T_in=0.6, theta_deg=95.0, lead0=0.003, lead_rate=0.012, lead_max=0.02, lift_cut=0.005, v_max=0.05,
                 w_max=1.5, lay_deg=150.0, T_arc=1.5, T_open=0.35, retreat=(0.0, 0.0, 0.04), slip_mm=8.0, slip_soft=3.0, regrip_mm=4.5, relax_each=False, lay_slip_x=3.0, regrips=3, on_free=None,
                 settle_s=0.3, need_both=False, arm_kw=None, timeout_s=60.0, debug=True):
        self.side, self.key, self.grasp, self.frame_fn, self.front_fn = side, key, grasp, frame_fn, front_fn
        self.entities = tuple(entities)
        self.F_goal, self.F_touch, self.back, self.open_m, self.v_close, self.kf = F_goal, F_touch, back, open_m, v_close, kf
        self.T_pre, self.T_in, self.theta = T_pre, T_in, math.radians(theta_deg)
        self.lead0, self.lead_rate, self.lead_max, self.lift_cut = lead0, lead_rate, lead_max, lift_cut
        self.v_max, self.w_max, self.lay, self.T_arc, self.T_open = v_max, w_max, math.radians(lay_deg), T_arc, T_open
        self.retreat, self.slip_mm, self.regrips, self.on_free, self.settle_s = np.asarray(retreat, float), slip_mm, int(regrips), on_free, settle_s
        self.lay_slip_x = float(lay_slip_x)      # nothing loads the pinch in the lay-back: only a LOST contact (no force) re-seats there
        self.need_both, self.slip_soft, self.regrip_mm, self.relax_each = bool(need_both), float(slip_soft), float(regrip_mm), bool(relax_each)
        self.arm = PD._Arm(side, **(arm_kw or {}))
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s, self.debug = float(timeout_s), bool(debug)

    # ---- helpers ------------------------------------------------------------------------------------------------------------------------
    def _to(self, ctx, ph):
        self.phase, self.t0 = ph, ctx.t
        ctx.mark(skill=self.name, event=ph)
        if self.debug:
            print("TABPEEL t", round(ctx.t, 2), "->", ph, flush=True)

    def _wrist(self, frame, back=0.0):
        P = self.g.wrist(frame[0], frame[1], back=back)
        return np.asarray(P.p, float), np.asarray(P.R, float)

    def _toward(self, p, R, dt):
        dp = p - self.Tp
        n = float(np.linalg.norm(dp))
        self.Tp = self.Tp + (dp if n <= self.v_max * dt else dp * (self.v_max * dt / n))
        rv = rotvec(R @ self.TR.T)
        a = float(np.linalg.norm(rv))
        if a > 1e-9:
            self.TR = KS._rot(rv / a, min(a, self.w_max * dt)) @ self.TR

    def _relax(self, ctx):
        """A strip just let go: the arm command still holds the stretch (lead + the servo's integral, 15-30 mm for 5 N). Drop the target onto
        the MEASURED wrist so the hand does not spring away (the last strip's release otherwise runs the lid taut on its hinge and out of the pinch)."""
        pm, Rm = self.arm.meas(ctx)
        self.Tp, self.TR = pm.copy(), Rm.copy()
        self.arm.corr[:] = 0.0

    def _local(self, ctx):
        pw, Rw = self.arm.meas(ctx)          # the PINCH POINT on the tab in the wrist frame (the root alone moves 8 mm when the tab only turns in the pinch)
        root, R = self.frame_fn(ctx)
        return Rw.T @ (np.asarray(root, float) + np.asarray(R, float) @ self.c_o - pw)

    def start(self, ctx):
        self.g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        self.arm.start(ctx)
        self.c_o = np.asarray(getattr(self.g, "c_o", None) if getattr(self.g, "c_o", None) is not None else self.g.pl.origin, float)
        self.W0 = self.arm.meas(ctx)
        self.d = [-self.open_m, -self.open_m]
        self.n_re, self.t_held, self.t_lost, self.t_ok, self.lead, self.k = 0, None, None, None, self.lead0, -1
        self.base_z0, self.arc, self.F = None, None, (0.0, 0.0)
        self.t_weak = None
        self._to(ctx, "pre")
        self.t_expected_end = ctx.t + 20.0

    def step(self, ctx):
        bb, key, dt, ph = ctx.blackboard, self.key, ctx.dt, self.phase
        for f in FINGERS:
            ctx.cmd.effort(f"{self.side}_{f}", 1.0)
        th, ix, _ = KS.digit_forces(ctx, self.side, self.entities)
        self.F = (0.8 * self.F[0] + 0.2 * th, 0.8 * self.F[1] + 0.2 * ix)
        th, ix = self.F
        bb[key + "_F"] = self.F
        if ph == "pre":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_pre))
            self.arm.go(ctx, *_blend(self.W0, self._wrist(self.frame_fn(ctx), self.back), u))
            if u >= 1.0:
                self.f_in = None
                self._to(ctx, "in")
        elif ph == "in":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_in))
            if u < 0.3 or self.f_in is None:          # a free tab swings when brushed: the frame is frozen for the last part of the way in
                self.f_in = self.frame_fn(ctx)
            self.Ws = self._wrist(self.f_in, self.back * (1.0 - u))
            self.arm.go(ctx, *self.Ws)
            if u >= 1.0:
                self._to(ctx, "close")
        elif ph == "close":
            self.arm.go(ctx, *self.Ws)
            both = th > self.F_touch and (ix > self.F_touch or not self.need_both)
            if not both:
                self.d = [min(d + self.v_close * dt, float(self.g.D[-1])) for d in self.d]
                if self.d[0] >= float(self.g.D[-1]) - 1e-9 and ctx.t - self.t0 > 1.5:
                    bb[key + "_lost"] = "no_touch"
                    return Status.FAILED
            else:
                self.t_ok = None
                self._to(ctx, "hold")
        elif ph == "hold":
            self.arm.go(ctx, *self.Ws)
            self.d[0] = float(np.clip(self.d[0] + self.kf * (self.F_goal - th) * dt, self.g.D[0], self.g.D[-1]))
            ok = th > 0.6 * self.F_goal
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if self.t_ok is not None and ctx.t - self.t_ok >= self.settle_s:
                self.t_held, self.c0 = ctx.t, self._local(ctx)
                self.c_seat = self.c0.copy()
                self.Tp, self.TR = self.Ws[0].copy(), self.Ws[1].copy()
                self.lead, self.k = self.lead0, -1
                bb[key + "_held"] = True
                self.arc = None
                self._to(ctx, "lay" if bb.get(key + "_free") else "peel")
            elif ctx.t - self.t0 > 4.0:
                bb[key + "_lost"] = "no_force"
                return Status.FAILED
        elif ph in ("peel", "lay"):
            self.d[0] = float(np.clip(self.d[0] + self.kf * (self.F_goal - th) * dt, self.g.D[0], self.g.D[-1]))
            fr = self.front_fn(ctx)
            out, up = _unit(fr["out"]), _unit(fr["up"])
            yh = np.cross(up, out)
            if self.base_z0 is None:
                self.base_z0 = float(fr["front"] @ up)
            if ph == "lay" and self.arc is None:          # back from a re-seat during the lay-back: arc from where the tab is now
                v = np.asarray(self.frame_fn(ctx)[0], float) - np.asarray(fr["hinge"], float)
                self.arc = (math.atan2(float(v @ up), float(v @ out)), float(np.linalg.norm(v)))
                self.t0 = ctx.t
            if ph == "peel" and fr["k"] >= fr["n"]:
                bb[key + "_free"] = True
                if self.on_free is not None:
                    self.on_free(ctx)
                root = np.asarray(self.frame_fn(ctx)[0], float)
                v = root - np.asarray(fr["hinge"], float)
                self.arc = (math.atan2(float(v @ up), float(v @ out)), float(np.linalg.norm(v)))
                self.c0 = self._local(ctx)          # the last strip's release jerks the pinch: creep is judged afresh in the lay-back
                self._relax(ctx)
                self._to(ctx, "lay")
                ph = "lay"
            if ph == "peel":
                if fr["k"] != self.k:
                    self.k, self.lead = fr["k"], self.lead0
                    self.c0 = self._local(ctx)                    # creep budget per strip
                    if fr["k"] > 0 and self.relax_each:
                        self._relax(ctx)
                    creep = 1e3 * float(np.linalg.norm(self.c0 - self.c_seat))
                    if creep > self.regrip_mm and self.n_re < self.regrips and 0 < fr["k"] < fr["n"]:
                        # the tab creeps a few mm through the pinch per strip: re-seat at the planned point NOW (just released = no load)
                        self.n_re += 1
                        bb[key + "_regrips"] = self.n_re
                        self.d0, self.t_lost = list(self.d), None
                        if self.debug:
                            print("TABPEEL t", round(ctx.t, 2), "creep regrip", round(creep, 1), "mm at k", self.k, flush=True)
                        self._to(ctx, "reopen")
                        write(ctx, self.g.q(self.d[0], self.d[1]))
                        return Status.RUNNING
                    bb[key + "_k"] = self.k
                    if self.debug:
                        print("TABPEEL t", round(ctx.t, 2), "front at strip", self.k, flush=True)
                lifted = float(fr["front"] @ up) - self.base_z0 > self.lift_cut
                sl = 1e3 * float(np.linalg.norm(self._local(ctx) - self.c0))
                # the lead is the pull (the arm servo is stiff): it grows while the pinch does not creep, stops at slip_soft mm, backs off above
                self.lead = float(np.clip(self.lead + (-2.0 if lifted else float(np.clip(1.0 - sl / self.slip_soft, -1.0, 1.0))) * self.lead_rate * dt, 0.0, self.lead_max))
                u = math.cos(self.theta) * out + math.sin(self.theta) * up
                want = frame_of(np.asarray(fr["front"], float) + u * (fr["chain"] + self.lead), u, yh)
            else:
                a0, r = self.arc
                s = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_arc))
                a = a0 + s * (self.lay - a0)
                u = math.cos(a) * out + math.sin(a) * up
                want = frame_of(np.asarray(fr["hinge"], float) + u * r, u, yh)
                if s >= 1.0 and ctx.t - self.t0 > self.T_arc + 0.3:
                    self.d0 = list(self.d)
                    self._to(ctx, "open")
            self._toward(*self._wrist(want), dt)
            self.arm.go(ctx, self.Tp, self.TR)
            slip = 1e3 * float(np.linalg.norm(self._local(ctx) - self.c0))
            bb[key + "_slip_mm"] = slip
            self.t_lost = (self.t_lost if self.t_lost is not None else ctx.t) if th < self.F_touch else None
            self.t_weak = (self.t_weak if self.t_weak is not None else ctx.t) if th < 0.5 * self.F_goal else None      # the tab slid to the pad's edge
            why = "lost" if (self.t_lost is not None and ctx.t - self.t_lost > 0.2) else ("slip" if slip > self.slip_mm * (self.lay_slip_x if self.phase == "lay" else 1.0) else (
                "weak" if (self.t_weak is not None and ctx.t - self.t_weak > 0.6 and self.phase == "peel") else None))
            if why and self.phase in ("peel", "lay"):
                self.t_weak = None
                ctx.mark(skill=self.name, event=why, slip_mm=round(slip, 1))
                if self.debug:
                    print("TABPEEL t", round(ctx.t, 2), why, "slip_mm", round(slip, 1), "k", self.k, "regrip", self.n_re, flush=True)
                if self.n_re >= self.regrips:
                    bb[key + "_lost"] = why
                    return Status.FAILED
                self.n_re += 1
                bb[key + "_regrips"] = self.n_re
                self.d0, self.t_lost = list(self.d), None
                self._to(ctx, "reopen")
            if self.debug and int(ctx.t / dt) % 30 == 0:
                print("TABPEEL t", round(ctx.t, 2), self.phase, "k", fr["k"], "F th/ix", round(th, 1), round(ix, 1), "slip", round(slip, 1), "lead_mm", round(1e3 * self.lead, 1),
                      "d_mm", [round(1e3 * v, 1) for v in self.d], "wrist err mm", round(1e3 * float(np.linalg.norm(self.arm.meas(ctx)[0] - self.Tp)), 1), flush=True)
        elif ph in ("reopen", "open"):
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_open))
            self.d = [d0 + u * (-self.open_m - d0) for d0 in self.d0]
            self.arm.go(ctx, self.Tp, self.TR)
            if u >= 1.0:
                if ph == "reopen":
                    self.W0 = self.arm.meas(ctx)
                    self._to(ctx, "pre")
                else:
                    bb[key + "_released"] = True
                    self.W0 = (self.Tp.copy(), self.TR.copy())
                    self._to(ctx, "retreat")
        elif ph == "retreat":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / 0.6))
            self.arm.go(ctx, self.W0[0] + u * self.retreat, self.W0[1])
            if u >= 1.0:
                bb[key + "_done"] = True
                return Status.DONE
        write(ctx, self.g.q(self.d[0], self.d[1]))
        return Status.RUNNING


# ---- k8_yogurt_cup callbacks (opt-in hinged tab) ---------------------------------------------------------------------------------------------
YOG = dict(RF=0.0395, HR=0.066, NS=6, TL=0.015, TW=0.018, T=0.001)


def _extra(ctx, name):
    ex = ctx.obs["extra"]
    return np.asarray(ex[[k for k in ex if name in k][0]], float)


def yogurt_frame(ctx, cup="cup"):
    v = _extra(ctx, "lid_tab").ravel()
    return frame_of(v[:3], v[3:6], np.asarray(ctx.scene.obj(cup).R, float)[:, 1])


def yogurt_front(ctx, cup="cup", pose=None):
    """pose = (pos, R) of the cup to use instead of the measured one (the pose at the seat: the tracker then does not chase a lifted cup)."""
    o = ctx.scene.obj(cup)
    pc, Rc = (np.asarray(o.pos, float), np.asarray(o.R, float)) if pose is None else pose
    sl = _extra(ctx, "lid_sealed").ravel()
    n = YOG["NS"]
    w = 2 * YOG["RF"] / n
    k = int(np.argmax(sl > 0.5)) if (sl > 0.5).any() else n
    z = YOG["HR"] + 0.0005
    return dict(k=k, n=n, front=pc + Rc @ np.array([YOG["RF"] - min(k, n - 1) * w, 0.0, z]), out=Rc[:, 0], up=Rc[:, 2], chain=min(k, n - 1) * w,
                total=n * w, hinge=pc + Rc @ np.array([-YOG["RF"], 0.0, z]), sealed=sl)


def yogurt_obstacles(tab_up_deg=80.0):
    """The lid + cup as one slab under the tab root, in the tab-box frame (for side_pinch's obstacles)."""
    a0 = math.radians(tab_up_deg)
    Rct = np.array([[math.cos(a0), 0, -math.sin(a0)], [0, 1, 0], [math.sin(a0), 0, math.cos(a0)]])
    org = np.array([YOG["TL"] / 2, 0.0, -YOG["T"] / 2])
    return [(Rct.T @ np.array([-YOG["RF"], 0.0, -0.034]) - org, Rct.T, np.array([YOG["RF"], YOG["RF"] + 0.04, 0.0335]))], org


class KeyGrasp:
    """keypinch.KeyShape as a TabPeel grasp (same .wrist / .q / .q_open / .D as a padpinch.PadGrasp). The index's middle phalanx lies on the
    tab's OUTER face pointing from the free end toward the root (tilt_deg: turned in the tab plane toward +y of the tab frame), the thumb pad
    presses on the other face. along = 1.0 puts the contact at the DIP end of the phalanx: thumb pad normal 2.9 deg off the pinch line
    (13.1 at along 0) and ~25 mm of finger past the pinch instead of 37. frame = (root, R): x root -> free end,
    z the tab normal; out = -1: the index on the -z face."""

    def __init__(self, ctx, side, frame, *, t, at, tilt_deg=0.0, out=-1.0, along=1.0, clear=0.005, deep=0.012, open_m=0.014, shape=None):
        from . import keypinch as KP
        from hoigenbench.skills.kin import Pose
        self._Pose = Pose
        self.side, self.t, self.clear = side, float(t), float(clear)
        self.ks = shape or KP.KeyShape.of(ctx, side, along=along)
        root, R = np.asarray(frame[0], float), np.asarray(frame[1], float)
        psi = math.radians(tilt_deg)
        u = float(out) * R[:, 2]
        P = KS.poses(ctx, self.ks, (root + R @ np.array([at, 0.0, -self.t / 2]), u, R @ np.array([-math.cos(psi), math.sin(psi), 0.0])), self.t)
        self.R_rel, self.p_rel = R.T @ np.asarray(P["seat"].R, float), R.T @ (np.asarray(P["seat"].p, float) - root)
        self.l, self.u = R.T @ np.asarray(P["line"], float), R.T @ u
        self.c_o = np.array([at, 0.0, -self.t / 2])            # pinch point in the tab frame
        self.D = np.array([-open_m / 2, deep])          # per-side offset range (m): the thumb alone may press `deep` past the face
        self.rep = self.ks.report(self.t)

    def wrist(self, pos, R, back: float = 0.0):
        R = np.asarray(R, float)
        b1 = 0.006          # two legs as keyseat: slide down the phalanx with the index `clear` off the face, THEN close the normal gap (the fingertip
        off = -self.l * max(0.0, float(back) - b1) + self.u * self.clear * min(1.0, float(back) / b1)   # leads by ~25 mm and must pass outside the rim first)
        return self._Pose(np.asarray(pos, float) + R @ (self.p_rel + off), R @ self.R_rel)

    def q(self, dt: float = 0.0, df: float = 0.0) -> dict:
        return self.ks.q(self.t - (float(dt) + float(df)))

    def q_open(self) -> dict:
        return self.q(self.D[0], self.D[0])
