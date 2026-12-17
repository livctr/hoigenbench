"""scrub_toilet reference plan. Standing body, balance v2. Stages (env ST_FROM / ST_TO, dev only):
lid  : left index hooks the lid's front lip, lifts it, the fingertips push its under-face past vertical (lid.py, from
       an earlier ArcReach), the body rises to the start posture.
brush, scrub, back, close, home: see the step builders below."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

import lid as LID  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
ORDER = ["lid", "brush", "scrub", "back", "close", "home"]
ST_FROM = os.environ.get("ST_FROM", "lid")
ST_TO = os.environ.get("ST_TO", "home")    # carry + scrub in an earlier version (22.11; brush ends held over the bowl; return / lid / home not written)


class Wait(Skill):
    def __init__(self, T, name="wait"):
        self.T, self.name, self.claims = float(T), name, ()

    def start(self, ctx):
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Call(Skill):
    def __init__(self, fn, name="call"):
        self.fn, self.name, self.claims = fn, name, ()

    def start(self, ctx):
        self.fn(ctx)

    def step(self, ctx):
        return Status.DONE


class Mon(Skill):
    """Logger (claims nothing): lid / seat angle, stance, body-object contacts, L index pad, brush pose -> rig.json."""
    name = "mon"

    def __init__(self):
        self.claims, self.rows = (), []

    def start(self, ctx):
        self.t_expected_end = 1e9

    def step(self, ctx):
        import json
        import mujoco
        obs = ctx.obs
        ex = obs.get("extra") or {}
        hl = {}
        for c in obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b.startswith(("toilet", "brush")) and not a.startswith(("toilet", "floor")) and not (a.startswith("brush") and b.startswith("brush")):
                    hl[f"{a}>{b}"] = round(hl.get(f"{a}>{b}", 0.0) + float(c["force"]), 2)
        k = ctx.kin
        if not hasattr(self, "_d"):
            self._d = mujoco.MjData(k.m)
        self._d.qpos[:] = obs["mj_qpos"]
        mujoco.mj_kinematics(k.m, self._d)
        pad = self._d.xpos[k.m.body(LID.HN + "Index4_pad").id]
        rh = self._d.xpos[k.m.body("RightHand").id]
        i = ctx.info["object_names"].index("brush")
        bp = np.asarray(obs["obj_pos"][i], float)
        self.rows.append({"t": round(float(obs["t"]), 3), "lid": round(math.degrees(ex.get("toilet_lid_q", 0.0)), 2),
                          "seat": round(math.degrees(ex.get("toilet_seat_q", 0.0)), 2),
                          "margin": round(1e3 * float(ex.get("stance_margin", float("nan"))), 1), "lost": ex.get("stance_lost"),
                          "loads": [round(v, 1) for v in ex.get("stance_loads", [])], "c": hl,
                          "skill": ",".join(s.name for s in getattr(ctx, "_active", []) or []) or None,
                          "pad": [round(float(v), 4) for v in pad], "rh": [round(float(v), 3) for v in rh],
                          "br": [round(float(v), 3) for v in bp]})
        d = os.environ.get("HGB_ADL_LOG_DIR")
        if d and os.environ.get("ST_SHOT"):              # dev: mj_qpos at the listed times -> state_<t>.npz (for a render)
            if not hasattr(self, "_shots"):
                self._shots = sorted(float(v) for v in os.environ["ST_SHOT"].split(","))
            if self._shots and float(obs["t"]) >= self._shots[0]:
                np.savez(os.path.join(d, "state_%.2f.npz" % self._shots.pop(0)), qpos=np.asarray(obs["mj_qpos"]))
        if d and len(self.rows) % 30 == 0:
            with open(os.path.join(d, "rig.json"), "w") as fh:
                json.dump({"done": {}, "plan": [], "rows": self.rows}, fh)
        return Status.RUNNING


class ArmKeep(Skill):
    """Keeps an unused arm at its present targets with a set stiffness (the executor would idle it at 0.5)."""

    def __init__(self, side, stiff=1.0, T=None, name=None):
        self.side, self.stiff, self.T = side, float(stiff), T
        self.name = name or f"{side}_keep"
        self.claims = (f"{side}_arm",)

    def start(self, ctx):
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + (self.T or 1e6)

    def step(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        return Status.DONE if self.T is not None and ctx.t - self.t0 >= self.T else Status.RUNNING


def lid_steps(info, ctx):
    two = E("LID2", 1) > 0 and LID.SIDE == "L"         # v3: right index on the tab, left hand takes the lifted edge
    sk = LID.lid_skills2(info) if two else LID.lid_skills(info)
    names = ["lid_wait", "lid_arc", "lid_rise"]
    rows = [(n, s, "M") for n, s in zip(names, sk)]
    import scrub as SC
    rows.append(("stand_save", Call(SC.save_stand), "M"))
    if E("RKEEP", 1) > 0 and not two:
        rows.insert(0, ("R_keep_lid", ArmKeep("R" if LID.SIDE == "L" else "L", E("RKEEP", 1.0)), "Rk", {"until": lambda c: c.blackboard.get("steps", {}).get("lid_rise") == "done"}))
    return rows


def brush_steps(info, ctx):
    from _lib import standbend as SB
    import brush as BR
    if os.environ.get("BR_FPROBE"):                      # dev: plan-time scan of the tool-fist grasp (no motion)
        return [("br_fprobe", Call(BR.fist_probe), "M")]
    if os.environ.get("BR_FTPROBE"):                     # dev: whole-body plan-time scan of the fist's take pose
        import fist as FI
        return [("br_ftprobe", Call(FI.take_probe), "M")]
    if E("BR_WB", 1) > 0:
        return BR.wb_take_steps()
    rows = [("br_bend", SB.Bend(E("BR_SP", 20), E("BR_KN", 15), E("BR_TB", 2.5)), "M")]
    if os.environ.get("BR_PROBE"):
        rows.append(("br_probe", Call(BR.probe), "M"))
        return rows
    return rows + BR.take_steps()


def left_hang():
    """The idle left arm is abducted + bent a little while the trunk bends, so the forearm passes outside the left
    thigh (forearm-thigh 108 N for 67 s; a pendulum hang 17 cm out lost the stance sideways)."""
    from _lib import finehand as FH
    import scrub as SC
    return ("L_out", FH.JointPath("L", SC.left_out_knots, E("LH_T", 2.0), name="L_out", claims=("L_arm",), stiff={"L_arm": 1.0}), "L",
            ({"after": "lid_rise"} if ST_FROM == "lid" else {}))


def brush_steps2(info, ctx):
    rows = brush_steps(info, ctx)
    if ST_FROM == "brush":                               # dev resume from the standing snapshot: the lid stage's stand_save did not run
        import scrub as SC
        rows.insert(0, ("stand_save", Call(SC.save_stand), "M"))
    if E("LHANG", 1) > 0:
        rows.insert(0, left_hang())
    return rows


def scrub_steps(info, ctx):
    import scrub as SC
    if E("SC_SKIP_CARRY", 0) > 0:                        # dev resume from a snapshot with the brush over the bowl
        return SC.carry_steps(resume=True)[:1] + SC.scrub_steps()
    return SC.carry_steps(resume=(ST_FROM == "scrub")) + SC.scrub_steps()


def back_steps(info, ctx):
    import scrub as SC
    return (SC.carry_steps(resume=True)[:1] if ST_FROM == "back" else []) + SC.return_steps(Call)   # dev resume: the hold


def close_steps(info, ctx):
    import close as CL
    import scrub as SC
    return (SC.carry_steps(resume=True)[:1] if ST_FROM == "close" else []) + CL.close_steps(Call)   # dev resume: the hold


def home_steps(info, ctx):
    import close as CL
    return CL.home_steps(Call)


BUILDERS = {"lid": lid_steps, "brush": brush_steps2, "scrub": scrub_steps, "back": back_steps, "close": close_steps, "home": home_steps}


class Policy(PlanPolicy):
    def build(self, info, ctx):
        i0, i1 = ORDER.index(ST_FROM), ORDER.index(ST_TO)
        rows = [("mon", Mon(), "mon")]
        if ST_FROM == "lid":                                 # the t = 0 joint targets = the home posture
            import close as CL
            rows.append(("home_save", Call(CL.save_home), "hs"))
            import scrub as SC0
            rows.append(("stand0_save", Call(SC0.save_stand0), "hs"))
        for st in ORDER[i0:i1 + 1]:
            if st in BUILDERS:
                rows += BUILDERS[st](info, ctx)
        rows.append(("end_wait", Wait(E("END_WAIT", 70.0)), "M"))
        steps, prev = [], {}
        for r in rows:
            n, s, lane = r[:3]
            kw = dict(r[3]) if len(r) > 3 else {}
            if "after" not in kw and lane in prev:
                kw["after"] = prev[lane]
            steps.append(Step(n, s, lane=lane, **kw))
            prev[lane] = n
        return Plan(*steps)
