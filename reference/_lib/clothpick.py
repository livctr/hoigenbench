"""clothpick: a cloth pick that works from several cloth states (2026-12-08). Opt-in: a new module; it only
reuses clothpinch's helpers (DigitJac, dls, SlipWatch, plan_pinch, lift_knots) and changes nothing else.

Why (measured): clothpinch's gather failed on the body because
  1. the press was too light for the friction budget: a pad pressing 0.6 N drags the cloth with at most 1.13 x 0.6 N
     while the table holds the same patch with 0.3 x (0.6 N + the towel's weight on it): the pad slid over the cloth;
  2. the press was done by the digits alone: when the finger loads, the hand rides up and the THUMB unloads (0.1 N),
     so nothing anchors the cloth and the fold never builds;
  3. the force loops were bang-bang (k / dt gains clipped at the speed limit): pad forces chatter, and `held` (both
     pads above a floor on EVERY tick for 0.2 s) never fired although the pads held 3-7 N;
  4. `fold_height` used an 8 mm window on a 15 mm mesh and read 0-4 mm for a 20 mm fold.
What a person does: plant the thumb (the arm leans on it), press the fingertip and draw it to the thumb so the cloth
buckles up between them, close on the fold, and try again if the fingers come together bare.

  ClothPick(ClothPinch)   lane <side>_hand. gather mode: press -> gather -> squeeze -> hold (-> reopen -> press, up to
                          `tries`); straddle mode (a free layer / a ridge between the open pads): squeeze -> hold.
                          Filtered pad forces, proportional force loops, fold measured from the vertices between the pads.
  ArmTrim                 lane <side> (arm). Blends two IK knots (grasp, grasp - depth along the normal) with a slow
                          integral loop on the THUMB's cloth force (F_anchor) while the pinch presses and gathers.
  pick_steps(...)         reach -> [ClothPick || ArmTrim] -> lift (when held) -> hold. Returns (steps, pinch).
Blackboard (key "cp"): cp_held, cp_failed, cp_F (raw thumb, finger N), cp_Ff (filtered), cp_slip, cp_fold, cp_try;
set cp_open to release (opens to the open posture, then cp_released).
"""
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import commanded, write

from _lib import finehand as FH
from _lib import clothpinch as CP
from _lib.clothpinch import unit, cloth_verts, digit_force, dls


def fold_between(V, pa, pb, n, lat=0.018):
    """(height m, n vertices): the highest cloth vertex between the two pads (within `lat` of the pad-pad line) above
    the cloth's level around them (20th percentile height of the vertices within 5 cm of the midpoint)."""
    pa, pb, n = np.asarray(pa, float), np.asarray(pb, float), unit(n)
    ab = pb - pa
    ab = ab - n * float(ab @ n)
    L = float(np.linalg.norm(ab))
    if L < 1e-6:
        return 0.0, 0
    e = ab / L
    X = V - pa
    s = X @ e
    h = V @ n
    latd = np.linalg.norm(X - np.outer(s, e) - np.outer(X @ n, n), axis=1)
    mid = (latd < lat) & (s > 0.0) & (s < L)
    Xm = V - 0.5 * (pa + pb)
    near = np.linalg.norm(Xm - np.outer(Xm @ n, n), axis=1) < 0.05
    if not mid.any() or not near.any():
        return 0.0, 0
    return float(h[mid].max() - np.percentile(h[near], 20)), int(mid.sum())


class ClothPick(CP.ClothPinch):
    """See the module doc. Extra knobs over ClothPinch: F_anchor (thumb force the arm keeps, N), kv_n / kv_s (m/s per N
    of force error, normal / squeeze), tau_f (force filter s), tries, T_squeeze (s before a bare squeeze re-opens),
    lift_mm (the lift-off check: ArmTrim raises the hand this far and the pinch must still read force, else re-open
    and try again; 20 on a flat cloth, 40 on a heap, where a wisp can pass a short check), T_press (press timeout s; 6 on a heap),
    arm (True: the thumb is a strut and ArmTrim presses it; False: the thumb servoes its own press as the finger does)."""
    name = "cloth_pick"

    def __init__(self, side, cloth, key, n, q_open, *, F_anchor=2.5, kv_n=0.006, kv_s=0.008, tau_f=0.05, tries=3,
                 T_squeeze=1.5, arm=True, lift_mm=20.0, T_press=3.0, **kw):
        for k_, v in (("F_press", 2.5), ("share_th", 0.1), ("d_min", 0.016), ("k_mid", 2.0), ("h_fold", 0.015),
                      ("F_hold", 4.0), ("d_squeeze", 0.028), ("T_gather", 4.0), ("v_gather", 0.03)):
            kw.setdefault(k_, v)
        super().__init__(side, cloth, key, n, q_open, **kw)
        self.F_anchor, self.kv_n, self.kv_s, self.tau_f = float(F_anchor), float(kv_n), float(kv_s), float(tau_f)
        self.tries, self.T_squeeze, self.arm, self.lift_mm = int(tries), float(T_squeeze), bool(arm), float(lift_mm)
        self.T_press = float(T_press)
        self.Ff, self.n_try = None, 1

    def start(self, ctx):
        super().start(ctx)
        self.Ff = {d: 0.0 for d in self.digits}
        self.q0 = dict(self.q)
        self.n_try = 1
        ctx.blackboard[self.key + "_try"] = 1

    def _reopen(self, ctx, Ff, dpad, why=""):
        """Back to the open posture with the finger raised (mcp 0.15 rad less flexed: it must not drag the cloth back);
        the next press lowers it again."""
        self.n_try += 1
        ctx.blackboard[self.key + "_try"] = self.n_try
        self.q_rel0 = dict(self.q)
        self.q_re = dict(self.q0)
        for x in self.q_re:
            if x.endswith(self.digits[1] + "_mcp_flex") and self.mode == "gather":
                self.q_re[x] = self.q0[x] - 0.15
        self._set_phase(ctx, "reopen", F_th=Ff[self.digits[0]], F_fi=Ff[self.digits[1]], d=dpad, n_try=self.n_try, why=why)

    def _first(self):
        return "press" if self.mode == "gather" else "squeeze"

    def step(self, ctx):
        bb, dt, key = ctx.blackboard, ctx.dt, self.key
        self._efforts(ctx)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        th, fi = self.digits
        F = {d: digit_force(ctx, self.side, d, self.cloth)[0] for d in self.digits}
        al = dt / max(self.tau_f, dt)
        for d in self.digits:
            self.Ff[d] += al * (F[d] - self.Ff[d])
            self.peak[d] = max(self.peak[d], F[d])
        Ff = self.Ff
        P, J = {}, {}
        for d in self.digits:
            P[d], J[d] = self.jac[d].eval(ctx)
        W = k.wrist(self.side)
        mid = 0.5 * (P[th] + P[fi])
        dpad = float(np.linalg.norm(P[th] - P[fi]))
        n = self._n(ctx)
        V = cloth_verts(ctx, self.cloth)
        if self.phase == "hold":
            if getattr(self, "rewatch", False):
                self.rewatch = False
                self.watch.start(V, mid, W)
                self.slip_ref = 0.0
                ctx.mark(skill=self.name, event="rewatch", nv=len(self.watch.idx))
            self.slip = self.watch.drift(V, mid, W)
        fold = fold_between(V, P[th], P[fi], n)[0] if self.phase in ("press", "gather", "squeeze", "check") else 0.0
        bb[key + "_fold"], bb[key + "_F"], bb[key + "_Ff"], bb[key + "_slip"] = fold, (F[th], F[fi]), (Ff[th], Ff[fi]), self.slip

        if self.phase != "open" and bb.get(key + "_open"):
            self._set_phase(ctx, "open", F_th=F[th], F_fi=F[fi])
            self.q_rel0 = dict(self.q)
        dx = {d: np.zeros(3) for d in self.digits}

        def press_v(d, goal):
            """Normal speed (m/s, + = into the cloth) of pad d toward its force goal."""
            if Ff[d] < self.F_touch:
                return self.v_press
            return float(np.clip(self.kv_n * (goal - Ff[d]), -self.v_press, self.v_press))

        if self.phase == "press":
            dx[fi] = -n * press_v(fi, self.F_press) * dt
            if not self.arm:
                dx[th] = -n * press_v(th, self.F_anchor) * dt
            ready = Ff[fi] >= 0.5 * self.F_press and Ff[th] >= 0.5 * self.F_anchor
            if (ready and ctx.t - self.t_phase > 0.15) or ctx.t - self.t_phase > self.T_press:
                self.P_g0 = {d: P[d].copy() for d in self.digits}
                self._set_phase(ctx, "gather", F_th=Ff[th], F_fi=Ff[fi], d=dpad, ready=bool(ready), n_try=self.n_try)
        elif self.phase == "gather":
            t = P[th] - P[fi]
            t = unit(t - n * float(t @ n))
            # the finger draws the cloth to the planted thumb; it slows down when its own press or the anchor is weak
            sc = float(np.clip(min(Ff[fi] / (0.6 * self.F_press), Ff[th] / (0.4 * self.F_anchor)), 0.15, 1.0))
            dx[fi] = (t * self.v_gather * sc - n * press_v(fi, self.F_press)) * dt
            if not self.arm:
                dx[th] = -n * press_v(th, self.F_anchor) * dt
            dP = P[fi] - self.P_g0[fi]
            trav = float(np.linalg.norm(dP - n * float(dP @ n)))
            ok = trav >= self.d_travel and fold >= (self.h_fold or 0.0) and dpad <= self.d_squeeze
            if ok or dpad <= self.d_min or ctx.t - self.t_phase > self.T_gather:
                why = "ok" if ok else "d_min" if dpad <= self.d_min else "timeout"
                if not ok and fold < 0.6 * (self.h_fold or 0.0) and self.n_try < self.tries:
                    self._reopen(ctx, Ff, dpad, why="small fold %.0f mm" % (fold * 1e3))   # ratchet: draw more cloth in
                else:
                    self._set_phase(ctx, "squeeze", F_th=Ff[th], F_fi=Ff[fi], d=dpad, trav=trav, fold=fold, why=why)
                    self.t_held = None
        elif self.phase in ("squeeze", "check", "hold"):
            if self.phase == "hold" and self.slip - self.slip_ref > self.slip_up and self.F_goal < self.F_max:
                self.F_goal = min(self.F_max, self.F_goal + self.F_step)
                self.slip_ref = self.slip
                ctx.mark(skill=self.name, event="slip_up", slip=round(self.slip, 4), F_goal=self.F_goal)
            for d, o in ((th, fi), (fi, th)):
                a = unit(P[o] - P[d])
                v = float(np.clip(self.kv_s * (self.F_goal - Ff[d]), -self.v_max, self.v_max))
                if Ff[d] < self.F_touch:
                    v = self.v_press
                v *= 2.0 * (self.share_th if d == th else 1.0 - self.share_th)
                if F[d] > self.F_ceil:
                    v = -self.v_max
                if self.phase == "squeeze" and Ff[d] > self.F_touch and Ff[o] <= self.F_touch and self.mode != "gather":
                    v = 0.0                        # a free layer: the pad that touches waits for the other (no push)
                dx[d] = a * v * dt
            if self.mid0 is None or (self.phase == "squeeze" and self.share_th != 0.5):
                self.mid0 = W.R.T @ (mid - W.p)
            err = mid - (W.p + W.R @ self.mid0)
            for d in self.digits:
                dx[d] = dx[d] - err * min(1.0, dt / self.tau_cm)
            both = min(Ff.values()) >= self.F_held
            def hold_now():
                self.watch.start(V, mid, W)
                bb[key + "_held"] = True
                self._set_phase(ctx, "hold", F_th=Ff[th], F_fi=Ff[fi], d=dpad, nv=len(self.watch.idx), n_try=self.n_try)

            def give_up_or_retry(why):
                if self.n_try < self.tries:
                    self._reopen(ctx, Ff, dpad, why=why)
                elif not bb.get(key + "_failed"):
                    bb[key + "_failed"] = True
                    ctx.mark(skill=self.name, event="failed", tries=self.n_try, why=why)

            if self.phase == "squeeze":
                if both:
                    self.t_held = self.t_held if self.t_held is not None else ctx.t
                    if ctx.t - self.t_held >= self.held_s:
                        if self.arm and self.lift_mm > 0.0:      # the pads still lean on the table: prove the fold is IN the pinch
                            self._set_phase(ctx, "check", F_th=Ff[th], F_fi=Ff[fi], d=dpad)
                        else:
                            hold_now()
                else:
                    self.t_held = None
                    if ctx.t - self.t_phase > self.T_squeeze:
                        give_up_or_retry("bare squeeze")
            elif self.phase == "check":                          # ArmTrim raises the hand lift_mm; the pinch must still read force
                if ctx.t - self.t_phase > self.lift_mm * 1e-3 / 0.02 + 0.3:
                    if both:
                        hold_now()
                    else:
                        give_up_or_retry("lost in the lift-off check")
        elif self.phase in ("open", "reopen"):
            u = min(1.0, (ctx.t - self.t_phase) / self.T_open)
            tgt = self.q_open if self.phase == "open" else self.q_re
            for nme in self.q:
                if nme in tgt:
                    self.q[nme] = self.q_rel0[nme] + u * (tgt[nme] - self.q_rel0[nme])
            write(ctx, self.q)
            if u >= 1.0:
                if self.phase == "open":
                    bb[key + "_released"] = True
                    return Status.DONE
                self.mid0 = None
                self._set_phase(ctx, self._first(), n_try=self.n_try)
            return Status.RUNNING
        for d in self.digits:
            nm = self.jac[d].names
            w = [next((v for k_, v in self.w_thumb.items() if k_ in x), 1.0) for x in nm] if d == "thumb" else None
            dq = dls(J[d], dx[d], w=w, dq_null=self._mid_pull(ctx, nm) if d == "thumb" and self.phase in ("squeeze", "hold") else None)
            for x, v in zip(nm, dq):
                self.q[x] += float(v)
        self._clamp_lead(ctx)
        write(ctx, self.q)
        if self.verbose and ctx.t >= self.next_log:
            self.next_log = ctx.t + self.verbose
            print("CK", (round(ctx.t, 2), self.phase, self.n_try, round(F[th], 2), round(F[fi], 2), round(dpad * 1e3, 1),
                         round(self.slip * 1e3, 1), round(fold * 1e3, 1)), flush=True)
        return Status.RUNNING


class ArmTrim(Skill):
    """Arm lane, beside a ClothPick in gather mode: q = A + b (B - A), A = the arm's targets when it starts (the grasp
    knot), B - A = the IK step `depth` m into the surface; b falls on the thumb's filtered cloth force toward F_anchor
    (v_down m/s until touch, then kv m/s per N) while the pinch presses / gathers, and freezes in the squeeze. Done
    when the pinch holds, fails or opens."""
    name = "cloth_arm_trim"

    def __init__(self, side, pinch, knots2, *, depth=0.03, v_down=0.02, kv=0.004, b_lim=(-0.4, 1.0), trunk=False, f_fast=0.0):
        self.side, self.pinch, self.knots2, self.depth = side, pinch, knots2, float(depth)
        self.v_down, self.kv, self.b_lim, self.b = float(v_down), float(kv), b_lim, 0.0
        self.f_fast = float(f_fast)   # press at v_down until the thumb reads f_fast x F_anchor (0 = until touch; 0.5 on a soft heap)
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.timeout_s = 90.0

    def start(self, ctx):
        A, B = self.knots2(ctx)
        self.names = list(A)
        self.dq = {x: float(B[x]) - float(A[x]) for x in self.names}
        self.A = commanded(ctx, self.names)
        self.b, self.b_chk = 0.0, None

    def step(self, ctx):
        p, bb = self.pinch, ctx.blackboard
        ph = getattr(p, "phase", None)
        if bb.get(p.key + "_held") or bb.get(p.key + "_failed") or ph in ("hold", "open"):
            return Status.DONE
        if ph == "check":
            if self.b_chk is None:
                self.b_chk = self.b - p.lift_mm * 1e-3 / self.depth
            self.b = max(self.b_chk, self.b - self.v_down / self.depth * ctx.dt)
        else:
            self.b_chk = None
        if ph in ("press", "gather") and p.Ff is not None:
            F = p.Ff[p.digits[0]]
            v = self.v_down if (F < max(p.F_touch, self.f_fast * p.F_anchor) and ph == "press") else float(np.clip(self.kv * (p.F_anchor - F), -self.v_down, self.v_down))
            self.b = float(np.clip(self.b + v / self.depth * ctx.dt, *self.b_lim))
            bb[p.key + "_b"] = self.b
        write(ctx, {x: self.A[x] + self.b * self.dq[x] for x in self.names})
        return Status.RUNNING

    def stop(self, ctx):
        ctx.mark(skill=self.name, event="stop", b=round(self.b, 3))


class Release(Skill):
    """Ask the pinch `key` to open (blackboard <key>_open) and wait until it has (<key>_released). No lane claims."""
    name = "cloth_release"
    claims = ()

    def __init__(self, key="cp", timeout_s=5.0):
        self.key, self.timeout_s = key, float(timeout_s)

    def start(self, ctx):
        ctx.blackboard[self.key + "_open"] = True
        self.t_expected_end = ctx.t + 0.6

    def step(self, ctx):
        return Status.DONE if ctx.blackboard.get(self.key + "_released") else Status.RUNNING


def pick_steps(side, cloth, plan_fn, *, key="cp", lift=((0.0, 0.0, 0.05), (0.0, -0.02, 0.15)), T_reach=1.8, T_lift=1.6,
               hold_s=3.0, pinch_kw=None, after=None, trunk=False, depth=0.03, arm=None, mode="gather", pre_lift=None, trim_kw=None):
    """Steps: reach (blended joint path, hand open) -> ClothPick (hand lane) with ArmTrim (arm lane; gather mode only)
    -> lift (arm, when held) -> hold of hold_s. plan_fn(ctx) -> clothpinch.plan_pinch dict (or the dict). Returns
    (steps, pinch)."""
    from hoigenbench.skills.executor import Step
    st = {}
    arm = (mode == "gather") if arm is None else arm

    def plan(ctx):
        if "p" not in st:
            pl = st["p"] = plan_fn(ctx) if callable(plan_fn) else plan_fn
            offs = [(0.0, 0.0, 0.0), tuple(-np.asarray(pl["n"], float) * depth)] + [tuple(o) for o in lift]
            kn, sols = CP.lift_knots(ctx, side, pl, offs, trunk=trunk)
            st["A"], st["B"], st["lift"] = kn[0], kn[1], kn[2:]
            st["lift_err_mm"] = [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols]
            print("CK plan trim/lift err mm", st["lift_err_mm"], flush=True)
        return st["p"]

    class _Pick(ClothPick):
        def start(self, ctx):
            pl = plan(ctx)
            self.n0, self.q_open = pl["n"], dict(pl["q_open"])
            return ClothPick.start(self, ctx)

    kw = dict(pinch_kw or {})
    reach = FH.JointPath(side, lambda c: plan(c)["knots"], T_reach, name=f"{key}_reach")
    pinch = _Pick(side, cloth, key, (0, 0, 1), {}, mode=mode, arm=arm, **kw)
    lift_s = FH.JointPath(side, lambda c: (plan(c), st["lift"])[1], T_lift, name=f"{key}_lift", hold_s=hold_s,
                          claims=(f"{side}_arm",) + (("trunk",) if trunk else ()))
    steps = [Step(f"{key}_reach", reach, lane=side, after=after),
             Step(f"{key}_pinch", pinch, lane=f"{side}_hand", after=f"{key}_reach")]
    prev = f"{key}_reach"
    if arm:
        steps.append(Step(f"{key}_trim", ArmTrim(side, pinch, lambda c: (plan(c), (st["A"], st["B"]))[1], depth=depth, trunk=trunk, **(trim_kw or {})),
                          lane=side, after=f"{key}_reach"))
        prev = f"{key}_trim"
    if pre_lift:      # straddle on a bar: the first lift knot alone, slowly (pre_lift s), so the pads can close over the bar's top; then the
        # slip watch restarts on the pinch that formed above the bar
        class _Pre(FH.JointPath):
            def stop(self_, ctx):
                pinch.rewatch = True
        steps.append(Step(f"{key}_prelift", _Pre(side, lambda c: (plan(c), st["lift"][:1])[1], float(pre_lift), name=f"{key}_prelift", hold_s=0.3,
                                                 claims=(f"{side}_arm",) + (("trunk",) if trunk else ())),
                          lane=side, after=prev, when=lambda c: bool(c.blackboard.get(key + "_held"))))
        prev = f"{key}_prelift"
    steps.append(Step(f"{key}_lift", lift_s, lane=side, after=prev, when=lambda c: bool(c.blackboard.get(key + "_held"))))
    return steps, pinch
