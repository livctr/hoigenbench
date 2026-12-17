"""hemfold: a wrist turn-over for cloth folds on a table + a closed-loop hem sweep (2026-12-12). Opt-in: a new
module; it reuses clothfold / clothpinch / finehand and changes nothing else.

What a person does when folding a towel edge over: the hand that carries the pinched edge TURNS as it goes over, so at the
landing the fingers point toward the new crease with the thumb underneath and the palm down, and the cloth leaves the pinch
flat instead of hanging out of it in a loop.

  turn_schedule(n, deg, i0=1)            per-knot angles (rad): 0 up to knot i0, then linear to `deg` at the last knot.
  turn_knots(ctx, side, plan, offsets, axis, ang, w_rot=1.0)
                                         arm-only IK knots for wrist offsets from the grasp pose with the hand turned ang[i]
                                         about `axis` (the hem direction) through the pinch point. Use for the carry knots of
                                         clothfold.carry_steps (and for any land / off knot that must keep the turned pose).
  HemSweep(side, cloth, plan, V0, ex, ey, ...)   EXPERIMENTAL: a pad comes down on the laid hem strip (whole-hand cloth force,
                                         contact-seeking), sweeps toward the other hem until the measured hem vertices meet.

Measured on fold_towel v3 (the 5 cm top gather pinch of clothfold.pick_steps, far edge onto near edge):
  - turn +35 deg about ex with the carry travel c 0.05: crease row 13.3 -> 14.8 (ideal 17), E5 area ratio 0.418 -> 0.46,
    short side 0.126 -> 0.143 (ideal 0.14), E5 fires; wrist flexion at the landing 10 deg (was 54-76 for 6.7 s).
  - c is bistable: at c 0.05 the release slides the far layer ~1 cm and the lead ends on the near hem; at c >= 0.055 it does
    not, the lead stays 1.5 cm short and the hems 4-5 cm apart (no E5). Check E5 after any change of c / ze / turn angle.
  - the gather is laid down as a doubled strip (2.9 cm): the far HEM ends 2-3 cm inside the leading edge. The turn-over does
    not remove that; only a pinch within ~1.5 cm of the hem would (not available: 3 gather variants fail).
  - HemSweep unrolls the strip only partly and drags the whole stack 3-4 cm (cloth-cloth friction = cloth-table friction):
    do not use it without something holding the stack.

Additions (2026-12-13; all opt-in, nothing above changed):
  make_total_pick() / hem_pick_steps(...)   the NEAR-EDGE pinch: clothpick.ClothPick whose MOVER digit is servoed on cloth +
                                         surface force in press / gather (the pad may stand on the bare table at the hem);
                                         swap=True: the finger anchors and the thumb moves. hem_pick_steps = clothfold.pick_steps
                                         with it. fold_towel: first-try hold by 7.05 s on 6 of 6 hands (official and two held-out starts).
                                         (garment.GarmentPick reads cloth + support on BOTH digits in ALL phases; this one keeps
                                         the anchor, squeeze, check and hold on the cloth force.)
  hem_keys / side_t / hem_gap            live hem measures from the cloth's hem lists (yaw-proof): the gap between the two long
                                         hems on one hand's third. Use it (a) as the carry travel of a far-to-near fold
                                         (travel = gap at the carry start - 1.2 cm: lands within 1 mm of target on the official
                                         start), (b) for a small squaring move while still pinched (keep it <= 2 cm: larger
                                         moves drag both layers).
"""
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded, write

from _lib import finehand as FH
from _lib import clothpinch as CP
from _lib import clothfold as CF


def turn_schedule(n, deg, i0=1):
    """Angles (rad) for n carry knots: 0 up to knot i0, then linear to `deg` at the last knot."""
    return [float(np.radians(deg)) * max(0.0, (i - i0) / max(n - 1 - i0, 1)) for i in range(n)]


def turn_knots(ctx, side, plan, offsets, axis, ang, w_rot=1.0, base=None):
    """clothfold.wrist_knots with the hand turned by ang[i] (rad) about a world `axis` through the pinch point (the turn-over
    of a fold: axis = the hem direction, + = fingers swing from down toward the crease side), IK with orientation weight
    w_rot (clothfold.wrist_knots' 0.3 does not track a turned pose; 1.0 gave 0 mm / 0 deg at every knot). Returns
    (knots, pos err mm); prints the rotation error and the wrist joints of the last knot."""
    from scipy.spatial.transform import Rotation as Rot
    base = plan.get("base") if base is None else base
    ko = FH.keep_outs(ctx, side)
    P_g, poses = plan["P_grasp"], []
    for o, a_ in zip(offsets, ang):
        Rq = Rot.from_rotvec(CP.unit(axis) * float(a_)).as_matrix()
        c = plan["p"] + np.asarray(o, float)
        poses.append(Pose(c + Rq @ (P_g.p + np.asarray(o, float) - c), Rq @ P_g.R))
    sols = CF._chain(ctx, side, poses, plan["q_open"], ko, plan["seed"], base, w_rot=w_rot)
    print("HF turn", side, "deg", np.round(np.degrees(ang), 0).tolist(), "rot err deg", [round(float(np.degrees(so.rot_err_true_rad)), 1) for _, so in sols],
          "wrist", [{k.split("_", 1)[1]: round(float(np.degrees(v)), 0) for k, v in q.items() if "rist" in k or "ronat" in k or "orearm" in k} for q, _ in sols][-1], flush=True)
    return [CF._own(ctx, side, q, hand=False) for q, _ in sols], [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols]


class HemSweep(Skill):
    """EXPERIMENTAL (it drags the whole stack, see the module docstring). Closed-loop unroll / smoothing sweep after a fold has been let go. One digit pad comes down just beyond the laid
    hem strip (contact-seeking on the cloth force), then sweeps toward the other hem with a light regulated force until the
    measured hem vertices on this hand's side lie on the other hem (hem-on-hem), then lifts off. Arm only (the hand keeps its
    open pinch shape, turned `ang` deg about the hem axis so the sweeping pad is the lowest)."""
    name = "hem_sweep"

    def __init__(self, side, cloth, plan, V0, ex, ey, *, digit="index", ang=-10.0, lead=0.012, S=0.08, tgt=0.0, F_touch=0.15, F_goal=0.4,
                 v_down=0.03, v=0.03, T_reach=1.0, zup=0.03, zdn=0.04, kz=0.02, w=0.046, xin=0.0, T_up=0.5):
        self.side, self.cloth, self.plan, self.V0 = side, cloth, plan, np.asarray(V0, float)
        self.ex, self.ey, self.digit, self.ang = CP.unit(ex), CP.unit(ey), digit, float(np.radians(ang))
        self.lead, self.S, self.tgt, self.F_touch, self.F_goal = lead, S, tgt, F_touch, F_goal
        self.v_down, self.v, self.T_reach, self.zup, self.zdn, self.kz, self.w, self.xin, self.T_up = v_down, v, T_reach, zup, zdn, kz, w, xin, T_up
        self.claims = (f"{side}_arm",)
        self.timeout_s = 30.0

    def _hems(self, V):
        e = self.ey
        return float((V[self.fm] @ e).mean()), float((V[self.nm] @ e).mean())

    def start(self, ctx):
        from scipy.spatial.transform import Rotation as Rot
        pl, V0 = self.plan, self.V0
        V = CP.cloth_verts(ctx, self.cloth)
        sg = 1.0 if self.side == "R" else -1.0
        y0 = V0 @ self.ey
        x0 = V0 @ self.ex
        px = float(np.asarray(pl["p"], float) @ self.ex) - sg * self.xin
        col = np.abs(x0 - px) < 0.05
        self.fm, self.nm = col & (y0 > y0.max() - 0.005), col & (y0 < y0.min() + 0.005)
        yf, yn = self._hems(V)
        Hf = V[self.fm].mean(axis=0)
        T0 = Hf + self.ey * self.lead
        T0 = T0 + self.ex * (px - float(T0 @ self.ex))
        near = np.linalg.norm((V - T0)[:, :2], axis=1) < 0.025
        zc = float(V[near, 2].max()) if near.any() else float(Hf[2])
        Rq = Rot.from_rotvec(self.ex * self.ang).as_matrix()
        u = CP.unit(pl["u"])
        pad = Rq @ (u * (0.5 * self.w if self.digit == "index" else -0.5 * self.w))
        P = np.asarray(pl["p"], float)
        tg = [np.array([T0[0], T0[1], zc + self.zup]), np.array([T0[0], T0[1], zc - self.zdn]), np.array([T0[0], T0[1], zc + self.zup]) - self.ey * self.S]
        kn, err = turn_knots(ctx, self.side, pl, [tuple(t - pad - P) for t in tg], self.ex, [self.ang] * 3, w_rot=1.0)
        self.names = list(kn[0])
        self.q0 = commanded(ctx, self.names)
        self.A, self.dB, self.dC = kn[0], {x: kn[1][x] - kn[0][x] for x in self.names}, {x: kn[2][x] - kn[0][x] for x in self.names}
        self.ph, self.t0, self.bz, self.by, self.Ff = "reach", ctx.t, 0.0, 0.0, 0.0
        ctx.mark(skill=self.name, event="start", side=self.side, hem_far=round(yf, 4), hem_near=round(yn, 4), err=err, zc=round(zc, 4))
        print("SWEEP", self.side, "t", round(ctx.t, 2), "far hem", round(yf, 4), "near hem", round(yn, 4), "err mm", err, flush=True)

    def step(self, ctx):
        dt = ctx.dt
        # the whole hand's force on the cloth (v1-v3: the index-only reading stayed 0 while other fingers dragged the stack)
        F = float(CP.digit_force(ctx, self.side, "thumb", self.cloth)[0]) + float(CP.digit_force(ctx, self.side, "index", self.cloth)[0]) \
            + float(np.sum(CP.other_force(ctx, self.side, self.cloth)))
        self.Ff += min(1.0, dt / 0.05) * (F - self.Ff)
        if self.ph == "reach":
            u = min(1.0, (ctx.t - self.t0) / self.T_reach)
            u = u * u * (3 - 2 * u)
            write(ctx, {x: self.q0[x] + u * (self.A[x] - self.q0[x]) for x in self.names})
            if u >= 1.0:
                self.ph = "down"
            return Status.RUNNING
        yf, yn = self._hems(CP.cloth_verts(ctx, self.cloth))
        d = yf - yn - self.tgt
        if self.ph == "down":
            self.bz += self.v_down / (self.zup + self.zdn) * dt
            if self.Ff >= self.F_touch or self.bz >= 1.0:
                self.ph = "sweep"
                ctx.mark(skill=self.name, event="touch", side=self.side, bz=round(self.bz, 3), F=round(self.Ff, 2), d=round(d, 4))
        elif self.ph == "sweep":
            self.by += self.v * float(np.clip(d / 0.01, 0.25, 1.0)) / self.S * dt
            self.bz = float(np.clip(self.bz + self.kz * (self.F_goal - self.Ff) / (self.zup + self.zdn) * dt, 0.0, 1.0))
            if d <= 0.0 or self.by >= 1.0:
                self.ph, self.t0, self.bz0 = "up", ctx.t, self.bz
                ctx.mark(skill=self.name, event="swept", side=self.side, by=round(self.by, 3), bz=round(self.bz, 3), F=round(self.Ff, 2), d=round(d, 4))
                print("SWEPT", self.side, "t", round(ctx.t, 2), "travel mm", round(self.by * self.S * 1e3, 1), "hem offset mm", round(d * 1e3 + self.tgt * 1e3, 1), "F", round(self.Ff, 2), flush=True)
        elif self.ph == "up":
            u = min(1.0, (ctx.t - self.t0) / self.T_up)
            self.bz = self.bz0 * (1.0 - u)
            if u >= 1.0:
                write(ctx, {x: self.A[x] + self.by * self.dC[x] for x in self.names})
                return Status.DONE
        write(ctx, {x: self.A[x] + self.bz * self.dB[x] + self.by * self.dC[x] for x in self.names})
        return Status.RUNNING


# ---- 2026-12-13: contact-seeking near-edge pinch = ClothPick whose MOVER digit is regulated on its TOTAL force -----------
def digit_total(ctx, side, digit, objs):
    """(N) summed contact force of one digit's links on any of `objs` (cloth + the surface under it)."""
    return float(CP.digit_force(ctx, side, digit, tuple(objs))[0])


def make_total_pick(base_cls=None):
    """ClothPick subclass (opt-in; clothpick.py itself is unchanged). A bench measured why a gather with the moving pad on / at
    the cloth's edge never closes: ClothPick servoes that pad's press on its CLOTH force only, so a pad that is partly on the
    bare table keeps pressing (3-6 N on the table), props the hand, and ArmTrim can never load the anchor digit. Here, in the
    press and gather phases only, the mover's force is cloth + `surface` (names of the bodies under the cloth), so the pad
    stops at F_press whatever it stands on; the anchor (ArmTrim's signal), squeeze, check and hold stay on the cloth force.
    Extra kwargs: surface=("table",), mover=None (default digits[1] = the finger), swap=False (True: digits = (finger,
    thumb): the finger anchors, the thumb is the mover; share_th then applies to the finger)."""
    from _lib import clothpick as CK
    base_cls = base_cls or CK.ClothPick

    class TotalPick(base_cls):
        name = "cloth_pick"

        def __init__(self, *a, surface=("table",), mover=None, swap=False, **kw):
            super().__init__(*a, **kw)
            self.surface, self.mover = tuple(surface), mover
            if swap:                     # roles swapped: the FINGER is the planted anchor (ArmTrim's signal), the THUMB draws to it
                self.digits = (self.digits[1], self.digits[0])
            self.F_surf = 0.0

        def step(self, ctx):
            mover = self.mover or self.digits[1]
            orig = CK.digit_force

            def df(c, side, d, cloth):
                F, n = orig(c, side, d, cloth)
                if d == mover and self.phase in ("press", "gather"):
                    Fs = orig(c, side, d, self.surface)[0]
                    self.F_surf += min(1.0, c.dt / 0.05) * (Fs - self.F_surf)
                    c.blackboard[self.key + "_Fsurf"] = self.F_surf
                    F += Fs
                return F, n
            CK.digit_force = df          # scoped: ClothPick.step reads the module-level name; restored right after
            try:
                return super().step(ctx)
            finally:
                CK.digit_force = orig
    return TotalPick


def hem_pick_steps(side, cloth, plan, *, after=None, when=None, T_reach=2.0, depth=0.03, pinch_kw=None, trim_kw=None, tag="",
                   surface=("table",), mover=None, swap=False):
    """clothfold.pick_steps with the total-force pick (same steps, names and return): reach -> TotalPick || ArmTrim."""
    from hoigenbench.skills.executor import Step
    from _lib import clothfold as CF, clothpick as CK, finehand as FH
    key = CF.KEY[side]
    st = {}

    def trim(ctx):
        if "A" not in st:
            pl = plan(ctx) if callable(plan) else plan
            kn, err = CF.wrist_knots(ctx, side, pl, [(0.0, 0.0, 0.0), tuple(-np.asarray(pl["n"], float) * depth)], table=False)
            st["A"], st["B"], st["pl"] = kn[0], kn[1], pl
        return st["A"], st["B"]

    Base = make_total_pick()

    class _Pick(Base):
        def start(self, ctx):
            trim(ctx)
            pl = st["pl"]
            self.n0, self.q_open = pl["n"], dict(pl["q_open"])
            return Base.start(self, ctx)

    kw = dict(F_hold=4.0, F_max=10.0, effort=0.7)
    kw.update(pinch_kw or {})
    pinch = _Pick(side, cloth, key, (0, 0, 1), {}, mode="gather", arm=True, surface=surface, mover=mover, swap=swap, **kw)
    n = f"{key}{tag}"
    steps = [Step(f"{n}_reach", FH.JointPath(side, lambda c: (trim(c), st["pl"])[1]["knots"], T_reach, name=f"{n}_reach"), lane=side, after=after, when=when),
             Step(f"{n}_pinch", pinch, lane=f"{side}_hand", after=f"{n}_reach"),
             Step(f"{n}_trim", CK.ArmTrim(side, pinch, trim, depth=depth, **(trim_kw or {})), lane=side, after=f"{n}_reach")]
    return steps, pinch, f"{n}_trim"


# ---- live hem measures for closed-loop fold corrections (pure functions on clothfold.ClothGeom; yaw-proof) -----------------
def hem_keys(G, V):
    """(near key, far key, flip) of a ClothGeom's long hems for a cloth in front of the subject: near = the hem at lower y;
    flip = the hem parameter runs from the subject's right to left."""
    f = G.frame(V)
    return (("y0", "y1") if f["ey"][1] > 0 else ("y1", "y0")) + (bool(f["ex"][0] < 0),)


def side_t(side, flip, n=8):
    """Hem fractions of one hand's third of the long hems (side 'L' / 'R' / 'M')."""
    if side == "M":
        return np.linspace(0.33, 0.67, n)
    return np.linspace(0.67, 1.0, n) if (side == "R") != flip else np.linspace(0.0, 0.33, n)


def hem_gap(G, V, side, ey, keys):
    """(gap, near) for one hand's third: gap = mean (far hem - near hem) along the unit axis ey (m; 0 = hem on hem, + = the far
    hem still beyond the near hem), near = mean world y of the near hem there. keys = hem_keys(G, V_plan).
    Use: after a far-to-near fold's carry, while still pinched, move each pinch -(gap - target) along ey (fold_towel:
    official hems within 5 mm, align 0.012); before the carry, draw the cloth away from a table edge by (want - (near - edge))."""
    kn, kf, flip = keys
    tt = side_t(side, flip)
    pn, pf = G.hem_pts(V, kn, tt), G.hem_pts(V, kf, tt)
    return float(((pf - pn) @ np.asarray(ey, float)).mean()), float(pn[:, 1].mean())
