"""Opt-in: drop the stale state of reach.ArmDriver before a driver skill (2026-11-24; cause found on milk_to_fridge).

reach.ArmDriver keeps the joint targets, rates, IK solution and wrist goal of its LAST use. A skill that writes the arm
itself (button.JointReach, pickplace joint knots, FH.JointHome, ...) does not update them. The next driver skill
(drv.track user: ArcPush, WrapPull, Reach, Lift, Carry, Home without fresh_start="full") then starts its bounded-
acceleration follower from the old joint targets: the arm AND the trunk jump toward the old posture at the first tick.

    from _lib import drvsync as DS
    DS.sync(ctx, "R")                                    # in a Skill.start, BEFORE the driver is set up / super().start
    Step("R_sync", DS.Sync("R"), lane="R", after=prev)   # as a one-tick step before the driver skill (claims the arm)
    Step("R_push", DS.synced(HD.ArcPush("R", ...)), ...) # or wrap the skill: sync at its start, nothing else changes

sync = the driver's joint targets become the COMMANDED ones (ctx.cmd.targets: what the actuators follow now, so the
command is continuous; not the measured pose, which would step the command by the tracking error), rates zero, the IK
warm start / continuity history and the wrist goal are dropped (the next to_wrist starts from the FK of the command).
The driver's options (trunk, keep_out, q_nom, ik_cont, ...) are NOT touched. stale(ctx, side) reports the gap.
"""
from __future__ import annotations

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import ArmDriver


def stale(ctx, side: str) -> tuple[float, str | None]:
    """(largest |driver target - commanded target| in rad, its joint) for the side's driver; (0, None) when in sync."""
    drv = ctx.blackboard.get(f"arm_{side}")
    worst, name = 0.0, None
    for k, v in (getattr(drv, "targets", None) or {}).items():
        i = ctx.cmd.index.get(k)
        if i is not None and abs(float(v) - float(ctx.cmd.targets[i])) > worst:
            worst, name = abs(float(v) - float(ctx.cmd.targets[i])), k
    return worst, name


def sync(ctx, side: str, track: bool = True, mark: bool = True) -> float:
    """Re-sync the side's ArmDriver to the commanded joints (see the module docstring). track=False keeps the wrist goal
    and track (only the joint follower restarts). Returns the gap that was dropped (rad)."""
    drv = ArmDriver.of(ctx, side)
    gap, name = stale(ctx, side)
    drv.targets, drv.vel, drv.ik = {}, {}, None
    drv._cont_q1 = drv._cont_q2 = None
    drv._qs_prev, drv._vs, drv._acc = {}, {}, {}
    if track:
        drv.wrist_cmd, drv.mode, drv.track, drv.obj, drv.cap = None, None, None, None, None
        drv._reset_offsets()
    if mark:
        ctx.mark(skill="drv_sync", side=side, event="sync", gap_deg=round(57.2958 * gap, 2), joint=name)
    return gap


class Sync(Skill):
    """One-tick step: sync(ctx, side). Put it right before the driver skill on the same lane."""
    name = "drv_sync"

    def __init__(self, side: str, track: bool = True):
        self.side, self.track = side, track
        self.claims = (f"{side}_arm",)
        self.timeout_s = 1.0

    def start(self, ctx):
        sync(ctx, self.side, self.track)

    def step(self, ctx):
        return Status.DONE


def synced(skill, side: str | None = None, track: bool = True):
    """The same skill object, with sync(ctx, side) run at the beginning of its start()."""
    s, start0 = side or skill.side, skill.start

    def start(ctx):
        sync(ctx, s, track)
        return start0(ctx)
    skill.start = start
    return skill


def watch(auto: bool = False, thr_deg: float = 2.0) -> None:
    """Opt-in, once per process (call it in Policy.build): wraps ArmDriver.update. When a driver is updated again after
    it sat idle (>= 2 ticks) and its joint targets differ from the command by more than thr_deg, the event 'stale'
    (gap, joint) is marked; auto=True also restarts the joint follower from the command (sync(track=False): the skill's
    own track / wrist goal is kept). auto=False changes nothing in the motion (a detector for plan_log.json)."""
    if getattr(ArmDriver, "_h9v_watch", None) is not None:
        ArmDriver._h9v_watch = (auto, thr_deg)
        return
    ArmDriver._h9v_watch = (auto, thr_deg)
    update0 = ArmDriver.update

    def update(self, ctx):
        au, thr = ArmDriver._h9v_watch
        if self.t_last is not None and ctx.t - self.t_last > 1.5 * ctx.dt and self.targets:
            gap, name = stale(ctx, self.side)
            if 57.2958 * gap > thr:
                ctx.mark(skill="drv_sync", side=self.side, event="stale", gap_deg=round(57.2958 * gap, 2), joint=name,
                         owner=getattr(getattr(self, "owner", None), "name", None), fixed=bool(au))
                if au:
                    sync(ctx, self.side, track=False, mark=False)
        return update0(self, ctx)
    ArmDriver.update = update
