"""clothrelease: let go of a pinched cloth so that it stays where it was placed (2026-12-08). Opt-in: a new
module; it reuses clothpinch / clothpick / finehand and changes nothing else.

Why (measured on hang_hand_towel): after a gather pinch has carried a cloth, the
cloth is wound round the index (the centre strand under the pad, the neighbouring hem part over the dorsum, a free
end beyond) and the finger still carries the hanging cloth. With skin-cloth friction ~1.1 this is a capstan: opening
the pads does NOT free it (1.7 N stays on the index pad), and any hand move then drags the cloth with about the
load the finger carries. What frees it:
  1. EASE: before opening, carry the pinch to where the cloth would hang by itself (toward `anchor`, the support it
     hangs from, and / or by a world offset), so the support carries the cloth and the finger carries ~nothing;
  2. THUMB FIRST: open the thumb only; the index keeps its posture (opening the index lifts it INTO the cloth that
     lies on its dorsum);
  3. SLIDE OUT: withdraw the hand ALONG the index's own axis (the only direction in which a wound finger is not a
     hook), optionally tipping the fingertip down about the pad, slowly while the index still feels the cloth;
  4. then open the index and leave.

  release_steps(side, cloth, pinch, after=..., ...) -> (steps, last_step_name)
Blackboard (key "cp"): <key>_rl_F (index force on the cloth, N, every tick of the slide), <key>_let_go when done.
"""
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded

from _lib import finehand as FH
from _lib import clothpinch as CP
from _lib.clothpinch import unit

SIDE_NAME = {"R": "Right", "L": "Left"}


def live_frame(ctx, side, finger="Index", distal=True):
    """Commanded-posture hand frame: dict(W wrist Pose, pad (index pad, world), f (finger axis, knuckle -> pad),
    n (palmar: index pad -> thumb pad, normal to f), l (f x n)). distal=True: f = the MEASURED axis of the distal
    phalanx (a wound finger slides out along it), else commanded knuckle -> pad."""
    k, S = ctx.kin, SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    k._fk()                                                                        # measured: the distal phalanx axis
    f_act = unit(np.asarray(k.body_pose(f"{S}Hand{finger}4").p, float) - np.asarray(k.body_pose(f"{S}Hand{finger}3").p, float))
    k.set_commanded(ctx.cmd.targets)
    k._fk()
    W = k.wrist(side)
    pad = np.asarray(k.body_pose(f"{S}Hand{finger}4_pad").p, float)
    kn = np.asarray(k.body_pose(f"{S}Hand{finger}2").p, float)
    th = np.asarray(k.body_pose(f"{S}HandThumb3_pad").p, float)
    k.sync(ctx.obs["mj_qpos"])
    f = f_act if distal else unit(pad - kn)
    n = th - pad
    n = unit(n - f * float(n @ f))
    return {"W": Pose(np.asarray(W.p, float), np.asarray(W.R, float)), "pad": pad, "f": f, "n": n, "l": np.cross(f, n)}


def _knots(ctx, side, moves, *, w_rot=0.5, trunk=False, table=False, tag="rl"):
    """Arm knots for a list of (translation world m, tilt deg about the lateral axis through the index pad: + = the
    fingertip turns toward the palmar side) from the LIVE commanded hand pose. Hand joints stay as commanded."""
    fr = live_frame(ctx, side)
    W, c = fr["W"], fr["pad"]
    hq = commanded(ctx, FH.hand_names(ctx.info, side))
    poses = []
    for d, tilt in moves:
        Rm = FH.rot_about(fr["l"], np.radians(tilt)) if abs(tilt) > 1e-6 else np.eye(3)
        poses.append(Pose(c + Rm @ (W.p - c) + np.asarray(d, float), Rm @ W.R))
    ko = FH.keep_outs(ctx, side, table=table)
    seed = commanded(ctx, FH.arm_names(ctx.info, side, trunk))
    sols = FH.chain(ctx, side, poses, [hq] * len(poses), ko, seed=seed, iters=150, trunk=trunk, w_rot=w_rot)
    names = set(FH.arm_names(ctx.info, side, trunk))
    err = [round(float(s.pos_err_true_m) * 1e3, 1) for _, s in sols]
    print(f"CR {tag} knots err mm", err, "f", np.round(fr["f"], 2).tolist(), "n", np.round(fr["n"], 2).tolist(), flush=True)
    ctx.mark(skill="cloth_release", event=tag, err_mm=err, f=np.round(fr["f"], 3).tolist())
    return [{k_: v for k_, v in q.items() if k_ in names} for q, _ in sols], fr


class ThumbFirst(Skill):
    """Ask the pinch to open, but only the digits in `open_digits` (default: the thumb); the other pinch joints keep
    their current command. DONE when <key>_released. No lane claims (the pinch skill owns the hand)."""
    name = "cloth_release_thumb"
    claims = ()

    def __init__(self, pinch, key="cp", open_digits=("thumb",), timeout_s=8.0, relax=0.0, F_soft=None, T_soft=0.8, dwell=0.2, T_thumb=None):
        self.pinch, self.key, self.open_digits, self.timeout_s = pinch, key, tuple(open_digits), float(timeout_s)
        self.relax = relax                         # rad taken off the kept digits' measured flexion (None: keep the command)
        self.F_soft, self.T_soft, self.dwell = F_soft, float(T_soft), float(dwell)
        self.T_thumb = T_thumb                     # s for the thumb to open (None: the pinch's own T_open)

    def start(self, ctx):
        p = self.pinch
        self.t0, self.F0, self.opened = ctx.t, float(getattr(p, "F_goal", 0.0)), False
        self.t_expected_end = ctx.t + self.T_soft + 0.8
        ctx.mark(skill=self.name, event="soften", F0=round(self.F0, 2), F_soft=self.F_soft, T=self.T_soft)

    def _open(self, ctx):
        p = self.pinch
        keep = {nme: v for nme, v in p.q.items() if not any(f"_{d}_" in nme for d in self.open_digits)}
        if self.relax is not None:                 # the pinch command LEADS the measured posture (that is its force): a kept
            k = ctx.kin                            # digit would go on squeezing the cloth wound round it (bench: 6 N)
            k.sync(ctx.obs["mj_qpos"])
            for nme in keep:
                i = k.index[nme]
                if k.qadr[i] >= 0:
                    keep[nme] = float(k.d.qpos[k.qadr[i]]) - (self.relax if "_flex" in nme else 0.0)
        self.q_open_full = dict(p.q_open)
        p.q_open = {**p.q_open, **keep}
        ctx.blackboard[self.key + "_q_open_full"] = self.q_open_full
        ctx.blackboard[self.key + "_rl_n"] = live_frame(ctx, p.side)["n"]          # palmar normal while still pinched
        if self.T_thumb:
            p.T_open = float(self.T_thumb)
        ctx.blackboard[self.key + "_open"] = True
        self.opened = True

    def step(self, ctx):
        if not self.opened:                        # SOFTEN: ramp the pinch's hold force down before the pads part, so the
            p = self.pinch                         # cloth is not pressed round the pad rims when the thumb leaves
            u = 1.0 if self.T_soft <= 0 or self.F_soft is None else min(1.0, (ctx.t - self.t0) / self.T_soft)
            if self.F_soft is not None and self.F0 > self.F_soft:
                p.F_goal = self.F0 + u * (self.F_soft - self.F0)
                p.F_max = p.F_goal                 # no slip ratchet while softening
            if u >= 1.0 and ctx.t - self.t0 >= self.T_soft + (self.dwell if self.F_soft is not None else 0.0):
                self._open(ctx)
            return Status.RUNNING
        return Status.DONE if ctx.blackboard.get(self.key + "_released") else Status.RUNNING


def release_steps(side, cloth, pinch, *, after, key="cp", anchor=None, ease=0.0, ease_w=(0.0, 0.0, 0.0), ease_tilt=0.0,
                  T_ease=1.0, thumb_first=True, settle=0.3, out=0.09, out_w=(0.0, 0.0, 0.0), out_tilt=0.0, sink=0.0,
                  T_out=1.6, F_slow=0.6, slow=0.35, w_rot=0.5, trunk=False, T_open=0.4, relax=0.0, F_soft=None, T_soft=0.8, soft_with_ease=False, T_thumb=None, tag="rl"):
    """Steps (lanes: <side> arm; "rel" for the open request; <side>_hand for the final open):
      <tag>_ease   arm: the pinch moves `ease` m toward `anchor` (world point or ctx -> point; None: skipped) plus
                   `ease_w` (world m), tilting `ease_tilt` deg about the index pad; cloth still pinched;
      <tag>_thumb  the thumb opens (the index keeps its posture) [thumb_first=False: the pinch's normal open];
      <tag>_out    arm: after `settle` s the hand slides `out` m back along the index axis (+ `sink` m palmar,
                   + `out_w` world, tilting `out_tilt` deg); progress slows to `slow` while the index force on the
                   cloth is above `F_slow` N;
      <tag>_open   hand: the full open posture.
    Returns (steps, name of the last step). All knots are solved at each step's start from the live hand pose."""
    from hoigenbench.skills.executor import Step
    arm = (side + "_arm",) + (("trunk",) if trunk else ())
    bb_F = key + "_rl_F"
    steps, prev = [], after

    def ease_knots(ctx):
        fr = live_frame(ctx, side)
        d = np.asarray(ease_w, float)
        if anchor is not None and ease:
            a = np.asarray(anchor(ctx) if callable(anchor) else anchor, float)
            d = d + unit(a - fr["pad"]) * float(ease)
        return _knots(ctx, side, [(0.5 * d, 0.5 * ease_tilt), (d, ease_tilt)], w_rot=w_rot, trunk=trunk, tag=tag + "_ease")[0]

    if (anchor is not None and ease) or np.any(np.asarray(ease_w, float) != 0.0) or ease_tilt:
        steps.append(Step(tag + "_ease", FH.JointPath(side, ease_knots, T_ease, name=tag + "_ease", hold_s=settle, claims=arm), lane=side, after=prev))
        prev = tag + "_ease"
    eased = bool(steps)
    if eased and soft_with_ease:                   # soften WHILE the hand eases (no still hand): the thumb opens as the ease ends
        T_soft, prev = T_ease + settle, after
    rel = ThumbFirst(pinch, key, relax=relax, F_soft=F_soft, T_soft=T_soft, T_thumb=T_thumb) if thumb_first else __import__("_lib.clothpick", fromlist=["Release"]).Release(key)
    steps.append(Step(tag + "_thumb", rel, lane="rel", after=prev))

    def out_knots(ctx):
        fr = live_frame(ctx, side)
        n_ = ctx.blackboard.get(key + "_rl_n")
        n_ = fr["n"] if n_ is None else unit(n_ - fr["f"] * float(np.dot(n_, fr["f"])))
        d = -fr["f"] * float(out) + n_ * float(sink) + np.asarray(out_w, float)
        return _knots(ctx, side, [(0.35 * d, 0.5 * out_tilt), (0.7 * d, out_tilt), (d, out_tilt)], w_rot=w_rot, trunk=trunk, tag=tag + "_out")[0]

    def gate(ctx):
        F = CP.digit_force(ctx, side, "index", cloth)[0]
        ctx.blackboard[bb_F] = F
        return slow if F > F_slow else 1.0

    class _Wait(Skill):
        name, claims = tag + "_settle", ()

        def start(self, ctx):
            self.t0 = ctx.t
            self.t_expected_end = ctx.t + settle

        def step(self, ctx):
            return Status.DONE if ctx.t - self.t0 >= settle else Status.RUNNING

    class _Out(FH.JointPath):
        def step(self, ctx):
            st = FH.JointPath.step(self, ctx)
            if st != Status.RUNNING:
                ctx.blackboard[key + "_rl_slid"] = True
            return st

    # the hand keeps its posture (index as pinched, thumb open) through the slide: an unclaimed hand is relaxed by the
    # executor after its grace time, which opens the index INTO the cloth
    class _Hold(FH.HandTo):
        def start(self, ctx):
            self.q1 = commanded(ctx, FH.hand_names(ctx.info, side))
            return FH.HandTo.start(self, ctx)

    hold = _Hold(side, {}, 0.05, name=tag + "_hold", hold_until=lambda c: bool(c.blackboard.get(key + "_rl_slid")),
                 timeout_s=T_out / max(slow, 0.05) + settle + 6.0)
    steps.append(Step(tag + "_hold", hold, lane=side + "_hand", after=tag + "_thumb"))
    steps.append(Step(tag + "_settle", _Wait(), lane="rel", after=tag + "_thumb"))
    steps.append(Step(tag + "_out", _Out(side, out_knots, T_out, name=tag + "_out", hold_s=0.05, claims=arm, gate=gate,
                                         timeout_s=T_out / max(slow, 0.05) + 4.0), lane=side, after=tag + "_settle"))

    class _Open(FH.HandTo):
        def start(self, ctx):
            self.q1 = dict(ctx.blackboard.get(key + "_q_open_full") or pinch.q_open)
            return FH.HandTo.start(self, ctx)

        def step(self, ctx):
            st = FH.HandTo.step(self, ctx)
            if st == Status.DONE:
                ctx.blackboard[key + "_let_go"] = True
            return st

    steps.append(Step(tag + "_open", _Open(side, {}, T_open, name=tag + "_open"), lane=side + "_hand", after=tag + "_out"))
    return steps, tag + "_open"
