"""What every skill sees and returns: SkillContext, Skill, Status.

A skill is a small closed-loop controller for one hand (or both, for bimanual skills) that writes into the shared
action buffers of the context every tick and reports its status. Skills never read simulator state a policy cannot
see: everything comes through `ctx.obs` / `ctx.info` and the private model in `ctx.kin`.

    class MySkill(Skill):
        def start(self, ctx): ...                 # called once, when the executor activates the step
        def step(self, ctx) -> Status: ...        # every control tick while active; writes ctx.cmd
        def stop(self, ctx): ...                  # on DONE / FAILED / cancel (release buffers, log)

Ownership of actuators: a skill claims actuator groups through `Skill.claims` (e.g. ("R_arm", "R_hand")); the
executor fails a step whose claims collide with an active step and blends hand-overs (motion.Blender).

Blackboard keys (agreed names; add new ones here so every skill uses the same):
    grasp_T_<obj>      (p, R): the hand link's pose expressed in the object frame, captured when the grasp held
    q_contact_<obj>    dict actuator -> value, the hand as measured at first contact (grip regulation's q_contact)
    grasp_shape_<obj>  the HandShape used for the grasp
    a_planned_<obj>    np (3,) m/s^2, the planned object acceleration this tick (Lift / Carry / Place write, Hold reads)
    stabilised_<obj>   True while Stabilise holds the object still (Pour waits for it)
    presented_<obj>    True while Present holds the object within tolerance of its goal (the other hand's cue)
    stroke_phase       "approach" | "loaded" | "open" | "return" (TwistStrokes writes, CounterTwist reads)
    counter_twist_deg_<lid>  deg the holding hand turns the mate per stroke (CounterTwist(lid=) writes, TwistStrokes sizes with it)
    present_pose, lid_clear_pose, lid_over_neck_pose   kin.Pose goals the plan computes from the scene
    lid_off, poured, release_src                       plan-level flags set by skills on completion
Skills may set `t_expected_end` (absolute s) so the executor can start the next step `overlap_s` earlier.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

STIFF = ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs")
GRIPS = ("R_thumb", "R_index", "R_middle", "R_ring", "R_little", "L_thumb", "L_index", "L_middle", "L_ring", "L_little")
SIDE_LINK = {"L": "Left", "R": "Right"}


class Status(enum.Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Command:
    """The action buffers one tick writes. `targets` is the full (nu,) vector; skills write only the actuators they
    claim (by name through `set`), the executor sends the whole buffer every tick (channels are not remembered)."""
    targets: np.ndarray
    stiffness: np.ndarray
    grip: np.ndarray
    index: dict[str, int]

    def set(self, name: str, value: float) -> None:
        self.targets[self.index[name]] = float(value)

    def set_many(self, values: dict[str, float]) -> None:
        for k, v in values.items():
            self.targets[self.index[k]] = float(v)

    def stiff(self, group: str, s: float) -> None:
        self.stiffness[STIFF.index(group)] = float(s)

    def effort(self, channel: str, e: float) -> None:
        self.grip[GRIPS.index(channel)] = float(e)

    def as_action(self) -> dict:
        return {"targets": self.targets.copy(), "stiffness": self.stiffness.copy(), "grip": self.grip.copy()}


@dataclass
class SkillContext:
    """Shared per-policy state. Built once by the executor from `info`; `obs` is replaced every tick before any skill
    steps. `scene`, `kin`, `hands` are the layer objects (scene.SceneModel, kin.Kin, hand.HandModel per side); `log`
    collects per-tick diagnostics for offline analysis (written next to the run by the policy adapter)."""
    info: dict
    obs: dict | None = None
    scene: Any = None
    kin: Any = None
    hands: dict[str, Any] = field(default_factory=dict)
    cmd: Command | None = None
    t: float = 0.0
    dt: float = 1.0 / 60.0
    log: list[dict] = field(default_factory=list)
    blackboard: dict[str, Any] = field(default_factory=dict)    # skills leave facts for later steps (grasp pose, ...)
    blender: Any = None                                            # motion.Blender: hand-over cross-fades (executor)

    def mark(self, **kw) -> None:
        self.log.append({"t": self.t, **kw})


class Skill:
    """Base class. Subclasses set `claims` (actuator groups, see STIFF names) and implement start / step / stop.
    `name` is for logs and failure reports; `timeout_s` makes the executor fail the step if it runs longer."""
    claims: tuple[str, ...] = ()
    name: str = "skill"
    timeout_s: float | None = None

    def start(self, ctx: SkillContext) -> None:
        raise NotImplementedError

    def step(self, ctx: SkillContext) -> Status:
        raise NotImplementedError

    def stop(self, ctx: SkillContext) -> None:
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


Predicate = Callable[[SkillContext], bool]
