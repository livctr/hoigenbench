"""sheethold (edge_hold): moment-capable thin-sheet / tab holds (2026-12-07). OPT-IN: nothing imports it.
STATUS: EXPERIMENTAL. Bench 1 FAILED, bench 2 PARTIAL, bench 3 FAILED (reach).
  * plan_sheet_hold: plan-time statics only (loadhold.capacity). A one-hand fingertip hold can't carry the unwrap_bandage
    peel moment at margin 1.5 (0.24 N m at 8 N pads needs a >= 45 mm couple; best reachable tri-pinch 0.62). Only
    support_contact (a back push near the load) passes (4.7). In sim, loadhold's pinch on the 1.2 mm wrapper never loads
    a pad (0 N, 6/6).
  * TabSeat (validated envelope): yogurt cup tab, hinged 80 deg, 15 x 18 x 1 mm, R hand, tab facing the person, cup at
    (0.08, 0.20) +-1 cm / +-10 deg, settings tries=0, moved_max 0.03, F 7-8 N, padpinch.plan off=(0.005, 0, 0) with the
    rim as an obstacle. Seats 5/6 (seed 1: the tab lay flat), pad F_min 6.6-7.3 N through 2.8 s, no release. Tab-in-hand
    drift is 0.1 / 0.6 / 2.0 / 4.4 / 7.6 mm: the cup slides along the hinge axis under a pad-tilt wedge, so the drift bar
    (< 2 mm) is NOT met. At the official yogurt_spoon pose (L hand) the reach misses by 24 mm.

Plan time
  * Sheet(c, n, ax, half, t): the sheet in WORLD: c = centre of the held region, n = unit normal of the face the "over"
    digits press (they push along -n), ax = unit in-plane direction from the hold toward the load (the lever), half =
    (half length along ax, half width), t = thickness (m).
  * patch(contact, r=0.004, k=3): the torsional-pad model = one digit's soft pad as k point contacts on a disc of radius
    r (each f_max / k, mu_t 0). It credits the pad's finite patch (the 9-sphere pad) with a torsion mu x N x ~r instead of
    loadhold's derated MU_T x N. Opt-in per call (patch_r=...); loadhold is NOT changed.
  * plan_sheet_hold(ctx, side, sheet, load_wrench, candidates=(...), ...) -> list[loadhold.Hold] ranked by wrench margin
    (loadhold.capacity, derated friction; target >= 1.5). Candidates:
      "tri_pinch"               thumb between index and middle, row along the lever (loadhold three-jaw on the faces)
      "thumb_under_index_over"  two-pad / three-jaw pinches on the faces with the row tilted (rows_deg), thumb on the
                                back face (u = -n) only
      "two_pad"                 the failure-like baseline (thumb + index, both thumb sides)
      "support_contact"         each pinch above + a back-face support at the load's projection (`support` = point, or
                                None -> sheet.c + 0.8 x lever x ax): a palm / other-hand / stand push (digit None).
    load_wrench: [(F, tau)] about `origin` (default sheet.c), e.g. loadhold.load(F, at, origin=sheet.c).
    close_ap (m): closed-hand aperture (loadhold floors it at 2 mm, which never squeezes a 1.2 mm wrapper; use 0.0).
    reach=True runs loadhold.choose (armplan reach) on the ranked list and returns [chosen] + rest.
Run time
  * TabSeat(side, tab, grasp, key, part_pose_fn, entities=...): padpinch's closed-loop seat (approach -> close -> sense /
    recentre -> squeeze) on the MEASURED pose of a part that is not a scene object (a hinged lid tab: part_pose_fn(ctx)
    -> (pos, R) of the tab box frame), then a force-trimmed hold: each pad's measured force kept inside [F_lo, F_hi]
    (default 5-8 N) by padpinch's force loop aimed at the band centre, the wrist servoed on the measured pose, and
    RELEASE detection: blackboard[key + "_released"] = reason when a pad drops below F_rel (0.5 N) for > 0.12 s or the
    pad drift passes drift_mm. hold_s > 0: the skill stays RUNNING that long after the seat (FAILED on a release);
    follow: "none" (default; the wrist stays at its seated pose through the hold) | "rigid" (carry it with the part's
    measured motion: only for a rigid part on a moving parent, unstable on a hinged tab).
    freeze=True (default): the seat's pose target is frozen from the close until the squeeze is held (see _pose).
    hold_s = 0: DONE at the seat (blackboard state is padpinch's, so PadHold / PadPinchPull can continue it).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from hoigenbench.skills.context import Skill, Status

from . import loadhold as LH
from . import padpinch as PD


@dataclass
class Sheet:
    c: np.ndarray
    n: np.ndarray
    ax: np.ndarray
    half: tuple = (0.035, 0.025)
    t: float = 0.0002


def patch(c: LH.Contact, r=0.004, k=3, mu=None):
    """One soft pad -> k contacts on a disc of radius r around c.p (in the face plane), each f_max / k, no torsion."""
    n, a, b = LH._tangents(np.asarray(c.n, float))
    out = []
    for i in range(k):
        th = 2 * np.pi * i / k
        out.append(LH.Contact(np.asarray(c.p, float) + r * (np.cos(th) * a + np.sin(th) * b), n, c.mu if mu is None else mu, 0.0,
                              c.f_max / k, f"{c.name}~{i}", c.digit))
    return out


def _patched(h: LH.Hold, r):
    cs = []
    for c in h.contacts:
        cs += patch(c, r) if (r and c.digit) else [c]
    return replace(h, contacts=cs)


def plan_sheet_hold(ctx, side, sheet: Sheet, load_wrench, candidates=("thumb_under_index_over", "tri_pinch", "support_contact"), *,
                    origin=None, f_max=8.0, rows_deg=(0.0, 30.0, -30.0), toward="both", patch_r=None, support=None,
                    support_fmax=20.0, need=1.5, reach=False, verbose=True, close_ap=None, **choose_kw):
    n, ax = np.asarray(sheet.n, float), np.asarray(sheet.ax, float)
    c = np.asarray(sheet.c, float)
    o = c if origin is None else np.asarray(origin, float)
    face = [(n, max(sheet.t, 0.0005))]
    base = []
    if "two_pad" in candidates:
        base += LH.pinch_cands(ctx, side, c, face, ax, fingers=(1,), toward=toward, f_max=f_max, tag="two_")
    if "tri_pinch" in candidates or "support_contact" in candidates:
        base += LH.pinch_cands(ctx, side, c, face, ax, fingers=(2,), toward=toward, f_max=f_max, tag="tri_")
    if "thumb_under_index_over" in candidates:
        tu = LH.pinch_cands(ctx, side, c, face, ax, fingers=(1, 2), rows=tuple(rows_deg), toward=toward, f_max=f_max, tag="tuio_")
        base += [h for h in tu if float(np.asarray(h.contacts[0].n) @ n) > 0.5]      # thumb pushes along +n = on the back face
    out = list(base)
    if "support_contact" in candidates:
        sp = c + 0.8 * sheet.half[0] * ax if support is None else np.asarray(support, float)
        for h in base:
            out.append(replace(h, key="sup_" + h.key, contacts=list(h.contacts) + [LH.Contact(sp, n, LH.MU, LH.MU_T, support_fmax, "support", None)]))
    if close_ap is not None:                          # loadhold closes to >= 2 mm aperture: a thin sheet is never squeezed
        from . import pickplace as PP
        shp = PP.PinchShape.of(ctx, side, tip=True)
        for h in out:
            h.hq_close = shp.q(float(close_ap), fingers=len(h.digits) - 1)
    if patch_r:
        out = [_patched(h, patch_r) for h in out]
    LH.score(out, load_wrench, o)
    out.sort(key=lambda h: -h.margin)
    if verbose:
        for h in out[:12]:
            print("SH cand", h.key, round(h.margin, 2), h.per, None if h.forces is None else {k: round(v, 1) for k, v in h.forces.items()}, flush=True)
    if reach:
        best = LH.choose(ctx, side, out, load_wrench, o, need=need, verbose=verbose, **choose_kw)
        out = [best] + [h for h in out if h is not best]
    return out


class TabSeat(Skill):
    """PadSeat on a part that is not a scene object (see module docstring). grasp: padpinch.PadGrasp (planned in the tab
    box frame) or ctx -> PadGrasp. Claims the arm + hand."""
    name = "tab_seat"

    def __init__(self, side, tab, grasp, key, part_pose_fn, *, entities=None, F_lo=5.0, F_hi=8.0, F_rel=0.5, drift_mm=4.0,
                 hold_s=0.0, grip_kw=None, freeze=True, follow="none", hold_correct=False, **seat_kw):
        self.freeze, self._frz, self.follow, self.hold_correct = freeze, None, follow, hold_correct
        self.side, self.tab, self.grasp, self.key, self.pose_fn = side, tab, grasp, key, part_pose_fn
        self.F_lo, self.F_hi, self.F_rel, self.drift_mm, self.hold_s = F_lo, F_hi, F_rel, drift_mm, hold_s
        gk = dict(grip_kw or {})
        if entities is not None:
            gk["entities"] = tuple(entities)
        self.grip_kw, self.seat_kw = gk, seat_kw
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = seat_kw.get("timeout_s", 8.0) + 1.0 + hold_s

    def _pose(self, ctx):
        """The part pose the seat uses: MEASURED while approaching / holding; FROZEN (at its value when the close starts)
        through close / sense / squeeze when freeze=True: a light hinged tab swings away from the first pad, and chasing
        it pushes it further (bench 2: a thumb-first touch laid an 80 deg foil tab over, 15 mm)."""
        ph = getattr(getattr(self, "seat", None), "phase", "approach")
        if self.freeze and ph in ("close", "sense", "squeeze"):
            if self._frz is None:
                self._frz = self.pose_fn(ctx)
            return self._frz
        self._frz = None
        return self.pose_fn(ctx)

    def _swap(self):
        orig = PD.obj_pose
        PD.obj_pose = lambda ctx, obj: self._pose(ctx) if obj == self.tab else orig(ctx, obj)
        return orig

    def start(self, ctx):
        orig = self._swap()
        try:
            PD.ArmDriver.of(ctx, self.side).claim(self)
            g = self.grasp(ctx) if callable(self.grasp) else self.grasp
            self.g = g
            self.arm = PD._Arm(self.side)
            self.arm.start(ctx)
            self.grip = PD._Grip(self.side, g, self.tab, self.key, F_goal=0.5 * (self.F_lo + self.F_hi), **self.grip_kw)
            self.seat = PD._Seat(self.arm, self.grip, name=self.name, **self.seat_kw)
            self.seat.start(ctx)
        finally:
            PD.obj_pose = orig
        self.phase, self.t_seat, self.t_low = "seat", None, None
        self.stats = dict(F_min=[1e9, 1e9], drift_max=0.0)
        ctx.mark(skill=self.name, event="start", tab=self.tab)

    def _hold_tick(self, ctx):
        gr, bb = self.grip, ctx.blackboard
        gr.read(ctx)
        pos, R = self.pose_fn(ctx)
        # follow the part's MOTION since the seat (rigidly carry the seated wrist), not its planned grasp pose: the seat
        # ended on a frozen target, and re-targeting the planned pose drags the pinch (bench 2: 6.7-13 mm slip, 18 N spike)
        # follow="none" (default): keep the wrist at its seated pose. A hinged tab swings under the pads, and carrying the
        # wrist with its rotation is a positive feedback on a ~90 mm lever (bench 2: the hand flew off in 0.5 s, 3 of 3)
        if self.follow == "rigid":
            dR = R @ self.T0[1].T
            self.arm.go(ctx, pos + dR @ (self.W0[0] - self.T0[0]), dR @ self.W0[1], correct=False)
        else:
            self.arm.go(ctx, self.W0[0], self.W0[1], correct=self.hold_correct)
        Fm = (gr.Ff["thumb"], gr.Ff["finger"])
        # trim: aim at the band centre; push harder when a pad is under F_lo, ease when over F_hi
        lo = min(Fm)
        goal = 0.5 * (self.F_lo + self.F_hi) + (self.F_lo - lo if lo < self.F_lo else 0.0) - (max(Fm) - self.F_hi if max(Fm) > self.F_hi else 0.0)
        gr.force_tick(ctx, F_goal=float(np.clip(goal, self.F_lo, self.F_hi + 2.0)))
        m = gr.monitor(ctx)
        gr.write(ctx)
        if ctx.t - self.t_seat > 0.2:                       # stats after the squeeze settles
            self.stats["F_min"] = [min(a, b) for a, b in zip(self.stats["F_min"], Fm)]
            self.stats["drift_max"] = max(self.stats["drift_max"], m["drift"])
        bb[self.key + "_hold_stats"] = self.stats
        low = lo < self.F_rel
        self.t_low = (self.t_low if self.t_low is not None else ctx.t) if low else None
        why = "pad_lost" if (self.t_low is not None and ctx.t - self.t_low > 0.12) else ("drift" if m["drift"] > self.drift_mm else None)
        if why:
            bb[self.key + "_released"] = why
            ctx.mark(skill=self.name, event="released", why=why, F=[round(v, 1) for v in Fm], drift_mm=round(m["drift"], 1))
            return Status.FAILED
        if ctx.t - self.t_seat >= self.hold_s:
            ctx.mark(skill=self.name, event="hold_done", F_min=[round(v, 1) for v in self.stats["F_min"]], drift_mm=round(self.stats["drift_max"], 1))
            return Status.DONE
        return Status.RUNNING

    def step(self, ctx):
        orig = self._swap()
        try:
            if self.phase == "seat":
                r = self.seat.step(ctx)
                if r == "fail":
                    return Status.FAILED
                if r == "done":
                    if self.hold_s <= 0:
                        return Status.DONE
                    self.phase, self.t_seat = "hold", ctx.t
                    self.grip.ref = None              # re-reference the drift in the MEASURED frame (the seat ended frozen)
                    self.W0, self.T0 = self.arm.cmd_pose(ctx), self.pose_fn(ctx)
                return Status.RUNNING
            return self._hold_tick(ctx)
        finally:
            PD.obj_pose = orig
