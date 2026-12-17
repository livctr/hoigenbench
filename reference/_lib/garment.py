"""Garment handling on the body (2026-12-10): a hold on a folded / hanging garment whose cloth has cloth-on-cloth
friction through the flex-priority route (`self_friction`, take_out_sweater v5), where clothpick's pad force on the cloth
reads low.

  GarmentPick   clothpick.ClothPick with (a) the pad force read on the cloth AND its supports (`support`: object names;
                the pad presses the wood through / beside the cloth), (b) an optional finger that starts OFF the cloth
                beside a fold edge and sweeps the edge to the planted thumb ("edge gather"), (c) a vertex-follow hold
                test (`follow`): the cloth vertices near the pad midpoint must rise with the hand in the lift-off check.
  reach_table   plan-time: pinch poses at world points for both hands (IK error, elbow / wrist angles), with keep-outs.
  hold_stats    measured: vertices above a height, rigid RMS to a reference shape (the rubric's kept test stand-in).
"""
from __future__ import annotations

import math

import numpy as np

from _lib import clothpick as CK
from _lib import clothpinch as CP
from _lib import finehand as FH

SIDE_NAME = CP.SIDE_NAME
LINK_PREFIX = CP.LINK_PREFIX


def digit_force_on(ctx, side, digit, objs):
    """(N, n) summed contact force of one digit's links on any of objs (names; prefix match with '*')."""
    pre = SIDE_NAME[side] + "Hand" + LINK_PREFIX[digit]
    exact = tuple(o for o in objs if not o.endswith("*"))
    pref = tuple(o[:-1] for o in objs if o.endswith("*"))
    tot, n = 0.0, 0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and (b in exact or (pref and b.startswith(pref))):
                tot += float(c["force"])
                n += 1
    return tot, n


class GarmentPick(CK.ClothPick):
    """See the module doc. support: names of the objects under / beside the cloth whose pad contacts count as press
    force (default none = ClothPick). follow_mm: in the lift-off check the mean height of the vertices within follow_r
    of the pad midpoint (taken at the squeeze) must have risen by at least this much (0 = off)."""
    name = "garment_pick"

    def __init__(self, side, cloth, key, n, q_open, *, support=(), follow_mm=0.0, follow_r=0.035, **kw):
        super().__init__(side, cloth, key, n, q_open, **kw)
        self.support, self.follow_mm, self.follow_r = tuple(support), float(follow_mm), float(follow_r)
        self._fidx, self._fz0 = None, None

    def _force(self, ctx, side, digit, cloth):
        return digit_force_on(ctx, side, digit, (cloth,) + self.support)

    def step(self, ctx):
        old = CK.digit_force
        CK.digit_force = self._force
        ph0 = self.phase
        try:
            out = super().step(ctx)
        finally:
            CK.digit_force = old
        bb = ctx.blackboard
        Fc = {d: CP.digit_force(ctx, self.side, d, self.cloth)[0] for d in self.digits}
        bb[self.key + "_Fcloth"] = (Fc[self.digits[0]], Fc[self.digits[1]])
        if self.verbose and ctx.t >= getattr(self, "_gm_next", 0.0):
            self._gm_next = ctx.t + self.verbose
            print("GM", self.side, round(ctx.t, 2), self.phase, "F cloth th/fi %.2f %.2f" % (Fc[self.digits[0]], Fc[self.digits[1]]),
                  "F all %.2f %.2f" % tuple(self._force(ctx, self.side, d, self.cloth)[0] for d in self.digits), flush=True)
        if self.follow_mm > 0.0:
            V = CP.cloth_verts(ctx, self.cloth)
            if self.phase == "check" and ph0 != "check":
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"])
                mid = 0.5 * (self.jac[self.digits[0]].eval(ctx)[0] + self.jac[self.digits[1]].eval(ctx)[0])
                d = np.linalg.norm(V - mid, axis=1)
                self._fidx = np.where(d < self.follow_r)[0]
                if len(self._fidx) < 3:
                    self._fidx = np.argsort(d)[:3]
                self._fz0 = float(V[self._fidx, 2].mean())
            if self.phase == "hold" and ph0 == "check" and self._fidx is not None:
                rise = float(V[self._fidx, 2].mean()) - self._fz0
                ctx.mark(skill=self.name, event="follow", rise_mm=round(rise * 1e3, 1), nv=int(len(self._fidx)))
                bb[self.key + "_follow_mm"] = rise * 1e3
                if rise * 1e3 < self.follow_mm:            # the pads closed on each other / on a wisp: not a hold
                    bb[self.key + "_held"] = False
                    if self.n_try < self.tries:
                        self._reopen(ctx, self.Ff, 0.0, why="no follow %.0f mm" % (rise * 1e3))
                    else:
                        bb[self.key + "_failed"] = True
                        ctx.mark(skill=self.name, event="failed", tries=self.n_try, why="no follow")
        return out


def pick_steps(side, cloth, plan_fn, *, support=(), follow_mm=8.0, pinch_kw=None, **kw):
    """clothpick.pick_steps with GarmentPick (same arguments; `support`, `follow_mm` added)."""
    old = CK.ClothPick
    pk = dict(pinch_kw or {})
    pk.update(support=tuple(support), follow_mm=follow_mm)

    CK.ClothPick = GarmentPick
    try:
        steps, pinch = CK.pick_steps(side, cloth, plan_fn, pinch_kw=pk, **kw)
    finally:
        CK.ClothPick = old
    return steps, pinch


ANG = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")


def reach_table(ctx, rows, *, boxes=(), w0=0.05, fingers=1, trunk=(False, True), verbose=True):
    """rows: [(label, side, p, n, u, a)] pinch poses (clothpinch.plan_pinch frames). Prints / returns per row and trunk
    option: IK error mm, arm angles deg, trunk flex deg. A plan-time gate: nothing moves."""
    out = []
    for label, side, p, n, u, a in rows:
        for tr in trunk:
            ko = FH.keep_outs(ctx, side, boxes=list(boxes))
            try:
                pl = CP.plan_pinch(ctx, side, p, n, u, w0=w0, a=a, fingers=fingers, trunk=tr, ko=ko, via=None, verbose=False)
            except Exception as e:                                       # noqa: BLE001
                out.append((label, side, tr, None, str(e)[:80]))
                print("GM reach", label, side, "trunk" if tr else "fixed", "ERR", str(e)[:80], flush=True)
                continue
            q = pl["knots"][-1]
            ang = {k: round(math.degrees(q.get(f"{side}_{k}", float("nan")))) for k in ANG}
            tfl = round(math.degrees(sum(float(q.get(k, 0.0)) for k in ("Spine1_flex", "Spine2_flex", "Chest_flex"))))
            err = round(pl["err_mm"][-1], 1)
            out.append((label, side, tr, err, ang, tfl))
            if verbose:
                print("GM reach %-14s %s %-5s err %6.1f mm | " % (label, side, "trunk" if tr else "fixed", err)
                      + " ".join(f"{k.split('_')[0][:2]}{k.split('_')[1][:3]} {v:4d}" for k, v in ang.items()) + f" | trunk {tfl}", flush=True)
    return out


def kabsch_rms(V, V0):
    """RMS distance (m) of V to V0 after the best rigid alignment (rotation + translation)."""
    A, B = V - V.mean(0), V0 - V0.mean(0)
    U, _, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return float(np.sqrt(((A @ R - B) ** 2).sum(1).mean()))


def hold_stats(V, V0, z_ref):
    """dict: share of the vertices above z_ref, lowest vertex, rigid RMS to V0 (cm)."""
    return {"above": round(float((V[:, 2] > z_ref).mean()), 3), "z_min": round(float(V[:, 2].min()), 3),
            "rms_cm": round(kabsch_rms(V, V0) * 100, 2)}
