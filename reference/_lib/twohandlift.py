"""twohandlift: standing TWO-HAND garment lift over a support, placement, balance-checked withdrawal.

Pattern (hang_coat v3, load_washer): a limp garment rests on / hangs over a support (rail, rim). Two pinches (lead: a loop /
edge; follow: a second point of the same edge, >= 13 cm away) carry it as a two-point hold. The path NEVER pulls the far
side over the support: `over_support()` raises both pinches on the near side only while the cloth between the hands and the
support never moves AWAY from the support's near top edge on the near side: it arcs round the top at a fixed radius and
leaves on the far side, where the far side's own weight has already pulled the near flap over the top (see over_support).
Dev runs that lifted on the near side: 20-118 N at the rail, loop lost.

Every segment is solved at its start on the MEASURED body (arms only, trunk and legs as they are), both hands in one call,
and balance-checked (standbal.check_knots: uncompensated static margin + shift rate) before either arm moves.

API
  TwoHand(cloth, holds)              holds {side: {"key": pinch key, "u": pinch normal (thumb side -> finger side), "a": finger dir, "w0", "fingers"}}
    .shape(ctx, side), .pose(ctx, side, c)
    .seg(name, pts_fn, T, after=, ...)   -> [Step per side]   pts_fn(ctx) -> {side: [pinch-centre points]}
    .pinch(side, **ClothPick kw)         -> ClothPick (straddle, arm=False) opening to the reach's shape
  over_support(top_z, near_y, far_y, lead, follow, r=, far=) -> (near, cross) waypoint dicts for .seg
  WaitAll(keys)                          wait step until every blackboard key is truthy
  Hold(T)                                stand still T s (a released garment stops swinging before the episode ends)
Status: baked in hang_coat v3 (87.46, E1-E6, official start); the hang itself is fragile.
"""
import numpy as np
from . import clothpick as CK
from . import clothpinch as CP
from . import finehand as FH
from . import standbal as SB
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded

BODY_SKIP = ("Spine", "Chest", "Neck", "Head", "R_hip", "R_knee", "R_ankle", "R_toe", "L_hip", "L_knee", "L_ankle", "L_toe")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class WaitAll(Skill):
    """Wait (no claims) until every blackboard key is truthy."""
    claims = ()

    def __init__(self, keys, name="wait_all", timeout_s=8.0):
        self.keys, self.name, self.timeout_s = tuple(keys), name, float(timeout_s)

    def start(self, ctx):
        pass

    def step(self, ctx):
        return Status.DONE if all(ctx.blackboard.get(k) for k in self.keys) else Status.RUNNING


class Hold(Skill):
    """Stand still for T s (no claims): lets a released garment stop swaying before the episode ends."""
    claims = ()

    def __init__(self, T, name="hold"):
        self.T, self.name, self.timeout_s = float(T), name, float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class TwoHand:
    def __init__(self, cloth, holds, tag="th", mass=None, margin=0.020, rate=0.10, verbose=True):
        self.cloth, self.holds, self.tag, self.mass = cloth, holds, tag, mass
        self.margin, self.rate, self.verbose = float(margin), float(rate), verbose
        self.trim_max = 0.05
        self._sh = {}

    def shape(self, ctx, side):
        if side not in self._sh:
            h = self.holds[side]
            self._sh[side] = CP.open_shape(ctx, side, h.get("w0", 0.035), h.get("fingers", 1))      # (q, c_loc, u_loc, a_loc)
        return self._sh[side]

    def pose(self, ctx, side, c):
        q, c_loc, u_loc, a_loc = self.shape(ctx, side)
        h = self.holds[side]
        R = FH.frame(u_loc, unit(h["u"]), a_loc, unit(h["a"]))
        return Pose(np.asarray(c, float) - R @ c_loc, R)

    def droop(self, ctx, side):
        """Commanded-minus-measured wrist position (world m): the arm's steady tracking error under the garment's load
        (a dev run: 3 cm short in y at the hook). knots() adds it to the segment's targets (trim=True)."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k._fk()
        pm = k.wrist(side).p.copy()
        k.set_commanded(ctx.cmd.targets, skip=BODY_SKIP)
        k._fk()
        pc = k.wrist(side).p.copy()
        k.sync(ctx.obs["mj_qpos"])
        e = pc - pm
        n = float(np.linalg.norm(e))
        return e if n <= self.trim_max else e * (self.trim_max / n)

    def _solve(self, ctx, side, pts, hand_q, w_rot=0.5, trim=None):
        k = ctx.kin
        out, seed = [], None
        if trim is not None:
            pts = [np.asarray(p, float) + trim for p in pts]
        for p in pts:
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets, skip=BODY_SKIP)
            if seed:
                k.set_commanded({n: v for n, v in seed.items() if n.startswith(side + "_")})
            so = k.solve(side, self.pose(ctx, side, p), trunk=False, keep_out=FH.keep_outs(ctx, side, table=False), hand_q=hand_q,
                         iters=200, restarts=(True if seed is None else None), err="final", w_rot=w_rot)
            seed = FH.arm_q(so, side, hand_q)
            out.append((seed, float(so.pos_err_true_m) * 1e3))
        return out

    def knots(self, ctx, name, pts, open_hand=False, trim=False):
        """Both hands' knots for one segment, solved once (cached on the blackboard) + the combined balance check.
        trim: add each arm's measured droop (commanded - measured wrist) to its targets."""
        key = f"{self.tag}_{name}"
        if key in ctx.blackboard:
            return ctx.blackboard[key]
        res, errs, tr = {}, {}, {}
        for side, P in pts.items():
            q0 = self.shape(ctx, side)[0]
            hq = dict(q0) if open_hand else dict(commanded(ctx, list(q0.keys())))
            tr[side] = self.droop(ctx, side) if trim else None
            r = self._solve(ctx, side, P, hq, trim=tr[side])
            res[side], errs[side] = [q for q, _ in r], [round(e, 1) for _, e in r]
        n = max(len(v) for v in res.values())
        merged = [{k_: v for s in res for k_, v in res[s][min(i, len(res[s]) - 1)].items()} for i in range(n)]
        bal = None
        try:
            bal = SB.check_knots(ctx, merged, tag=key, load=((self.mass, None) if self.mass else None), margin=self.margin, rate=self.rate,
                                 verbose=False)
        except Exception as ex:                                                     # never let the check kill a path silently
            print("TH balance check error", key, ex, flush=True)
        if self.verbose:
            w = bal["worst"] if bal else None
            if trim:
                print("S", key, "droop mm", {s_: (v * 1e3).round(0).tolist() for s_, v in tr.items()}, flush=True)
            print("S", key, "err mm", errs, "bal ok", (bal or {}).get("ok"), "worst", w, "t", round(ctx.t, 2), flush=True)
        ctx.blackboard[key] = res
        ctx.blackboard[key + "_bal"] = bal
        return res

    def seg(self, name, pts_fn, T, *, after, hold_s=0.05, open_hand=False, sides=None, claims_hand=False, lanes=None, trim=False):
        """One synchronized segment: a JointPath per side (same T), knots solved together at the first start."""
        steps = []
        for side in (sides or tuple(self.holds)):
            def kn(ctx, side=side):
                try:
                    P = pts_fn(ctx)
                    return self.knots(ctx, name, P, open_hand, trim)[side]
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise
            cl = (f"{side}_arm", f"{side}_hand") if claims_hand else (f"{side}_arm",)
            jp = FH.JointPath(side, kn, T, name=f"{name}{side}", hold_s=hold_s, claims=cl)
            aft = after[side] if isinstance(after, dict) else after
            steps.append(Step(f"{name}{side}", jp, lane=(lanes or {}).get(side, side), after=aft))
        return steps

    def pinch(self, side, n=(0.0, -1.0, 0.0), **kw):
        th = self
        kw.setdefault("F_hold", 6.0), kw.setdefault("F_max", 20.0), kw.setdefault("F_ceil", 22.0)

        class _P(CK.ClothPick):
            def start(self_, c):
                self_.q_open = dict(th.shape(c, side)[0])
                return CK.ClothPick.start(self_, c)
        return _P(side, self.cloth, self.holds[side]["key"], n, {}, mode="straddle", arm=False, **kw)


def over_support(top_z, near_y, far_y, lead, follow, *, r=0.10, far=0.04, lead_up=0.0):
    """Waypoints for carrying a two-point hold from the near side of a support (top edge lines y = near_y / far_y at
    top_z, the person on the -y side) to its far side WITHOUT dragging the far side back over it. lead / follow =
    (side, grasp point). Rule (measured): once the hands take the near flap's weight the far side slides down
    and keeps the cloth taut, so the pinch's distance to the near top edge must never GROW on the near side (a dev run: 6 cm
    of growth = the far side dragged back over the rail, 20-70 N, one pinch lost). So: approach the edge monotonically
    to radius r, arc round the top at r, and leave on the far side. r must exceed the pinch-to-garment-edge length
    (loop height) by ~4 cm so the edge clears the top. Returns (near, cross): {side: [points]} each:
      near   to (near_y - r, top_z), then (near_y - 0.7 r, top_z + 0.7 r)
      cross  to (mid, top_z + r), then (far_y + far, top_z + r): the garment hangs from the hands beyond the support."""
    out = ({}, {})
    for (s_, p), up in ((lead, lead_up), (follow, 0.0)):
        x = float(np.asarray(p, float)[0])
        out[0][s_] = [np.array([x, near_y - r, top_z + up]), np.array([x, near_y - 0.7 * r, top_z + 0.7 * r + up])]
        out[1][s_] = [np.array([x, 0.5 * (near_y + far_y), top_z + r + up]), np.array([x, far_y + far, top_z + r + up])]
    return out
