"""Whole-arm clearance for a plan (2026-12-12; opt-in: nothing here runs unless a plan calls it).

Why: the motion bar kept failing on arm-trunk contacts, table-edge grazes, raised arms and trunk snaps. The measured cause on
soda_pour was not one bad pose: the library's per-tick IK (Reach / Carry / TiltPour with trunk=True) is free to lean the
trunk to its stops (33 deg forward + 17 deg sideways in 0.3 s, 287 deg/s, held for 40 s), which wedges BOTH arms between chest and
lap; the reach / home paths are per-tick IK lines with no whole-arm check. This module puts four existing pieces behind one API:

  limit_trunk(ctx, flex=22, lat=5, rot=14)   ABSOLUTE trunk box (rest posture + a total lean split over Spine1 / Spine2 / Chest) for
                                             EVERY per-tick / plan-time kin.solve of the plan (ctx.kin.solve_defaults["trunk_bounds"]).
                                             The same totals as armplan.TRUNK_LIMIT, so an armplan lean always lies inside the box.
  lean(ctx, flex=15) / boxed(skill, box)     a lean inside the box for reach(trunk=...), and "install the box when this step starts".
  reach(side, goal, hand_q, allow=...)       one armplan path (upper arm / forearm / hand vs trunk, legs, other arm, furniture incl.
                                             the table edge, objects; posture="adl"; trunk "search" inside the same limit, <= 40 deg/s;
                                             the idle arm re-solved when the lean would press it on the lap), run by FH.JointPath.
                                             A near miss (<= soft_mm) is accepted: follow it with a closed-loop skill (press / seek).
  choose(ctx, side, goals, hand_q)           the most natural reachable wrist pose of a family (armplan goal solves: posture + stop margin).
  lift_off(side, hand_q, up=0.06)            the hand straight up off an object (trunk fixed) before the trunk moves / before home().
  home(side, gate=...)                       jointhome.JointHome (planned joint trajectory, FK-checked against trunk / thighs /
                                             furniture, hover above the lap behind the table edge, slow landing).
  gaps(ctx, side, hand_q=None)               whole-arm clearance of the COMMANDED posture now: {key: (mm, body a, body b)} + worst.
  Watch(sides, every=0.25, warn_mm=0)        a lane skill that logs gaps() while holds / per-tick skills run (mark event "armclear");
                                             plan-side evidence of which hold closes on the trunk, at no cost to the motion.

Use: in build(): `AC.limit_trunk(ctx)`; lap take-off `Step("L_reach", AC.reach("L", goal_fn, hand_q, allow=(obj,)), lane="L")`;
`Step("L_home", AC.home("L", gate="L_press"), lane="L", after="L_press")`.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status

from . import armplan as AP
from . import jointhome as JH

TRUNK_BODIES = ("Spine1", "Spine2", "Chest")
AXES = ("flex", "lat", "rot")


def _cmd(ctx, name):
    an = list(ctx.info["actuator_names"])
    return float(ctx.cmd.targets[an.index(name)]) if name in an else None


def trunk_box(ctx, flex=22.0, lat=5.0, rot=14.0, back=3.0, eps=0.3, rest=None):
    """{trunk joint: (lo, hi) rad}, ABSOLUTE: each of Spine1 / Spine2 / Chest may leave its rest target (the command now, or
    `rest` {joint: rad}) by total / 3 (+ eps deg): forward `flex`, backward `back`, +-`lat`, +-`rot` (deg of TOTAL lean)."""
    box = {}
    for b in TRUNK_BODIES:
        for ax, (lo, hi) in (("flex", (-back, flex)), ("lat", (-lat, lat)), ("rot", (-rot, rot))):
            n = f"{b}_{ax}"
            q0 = (rest or {}).get(n, _cmd(ctx, n))
            if q0 is None:
                continue
            box[n] = (q0 + math.radians(lo / 3.0 - eps), q0 + math.radians(hi / 3.0 + eps))
    return box


def limit_trunk(ctx, between=None, eps=0.5, **kw):
    """Install trunk_box(ctx, **kw) for every kin.solve of this plan (per-tick IK included). Call once in build(), at rest
    (or later from a skill: the commanded trunk must already lie inside the new box, else the next solve clips it in one tick).
    between={trunk joint: rad}: instead, each joint may only lie between its target NOW and that posture (+- eps deg): a
    planned lean (reach(trunk={...})) that per-tick skills may relax but never exceed or leave sideways."""
    if between is not None:
        box = {}
        for n, v in between.items():
            q0 = _cmd(ctx, n)
            if q0 is not None:
                box[n] = (min(q0, float(v)) - math.radians(eps), max(q0, float(v)) + math.radians(eps))
    else:
        box = trunk_box(ctx, **kw)
    ctx.kin.solve_defaults["trunk_bounds"] = box
    ctx.blackboard["armclear_trunk_box"] = {k: (round(math.degrees(a), 1), round(math.degrees(b), 1)) for k, (a, b) in box.items()}
    return box


def boxed(skill, box):
    """`skill` whose start() first installs `box` (a trunk_box made at build time, at rest) for every later kin.solve: use it
    on the first per-tick-IK step after a reach(trunk={...}) that brought the trunk back inside that box."""
    orig = skill.start

    def start(ctx):
        ctx.kin.solve_defaults["trunk_bounds"] = dict(box)
        ctx.mark(skill="armclear", event="trunk_box", joints=len(box))
        return orig(ctx)

    skill.start = start
    return skill


def lean(ctx, flex=15.0, lat=0.0, rot=0.0):
    """{trunk joint: rad}: the commanded trunk NOW (call at rest, in build()) leaned by TOTAL flex / lat / rot deg, split
    evenly over Spine1 / Spine2 / Chest: a trunk target for reach(trunk=...) that lies inside trunk_box(flex >= this)."""
    out = {}
    for b_ in TRUNK_BODIES:
        for ax, v in (("flex", flex), ("lat", lat), ("rot", rot)):
            q0 = _cmd(ctx, f"{b_}_{ax}")
            if q0 is not None:
                out[f"{b_}_{ax}"] = q0 + math.radians(v / 3.0)
    return out


def reach(side, goal, hand_q=None, *, allow=(), trunk="search", trunk_limit=None, posture="adl", v_peak=0.7, T=None, T_min=0.0,
          soft_mm=8.0, settle_s=0.3, name=None, verbose=True, plan_kw=None, **jp_kw):
    """A FH.JointPath skill that plans ONE armplan path when it starts (from the commanded posture, on the scene as observed).
    goal: Pose | [Pose, ...] | fn(ctx) -> either. hand_q: the hand shape carried along (it is in the collision check).
    allow: bodies the hand may touch (the target). T: None = armplan's shortest T with the hand <= v_peak m/s and the trunk
    <= 40 deg/s (never below T_min). Ends DONE at the last knot; the plan's own miss is marked (`armclear` / reach: ok,
    err_mm, min_clear_mm, trunk_total_deg) and FAILS the step only above soft_mm. settle_s: the command is held this long
    at the last knot (JointPath hold_s): the arm arrives 10-20 mm behind its command, and a closed-loop skill that calibrates
    a static offset in its start() (ringpull, palmpress) must not read that lag as sag (soda_pour dev runs: runaway seek)."""
    from . import finehand as FH
    box = {}

    class _Reach(FH.JointPath):
        def start(self, ctx):
            g = goal(ctx) if callable(goal) else goal
            goals = list(g) if isinstance(g, (list, tuple)) else [g]
            r = AP.plan_path(ctx, side, goals, hand_q=hand_q, allow=tuple(allow), trunk=trunk, trunk_limit=trunk_limit,
                             **dict({"posture": posture, "v_peak": v_peak, "T": T}, **(plan_kw or {})))
            box["res"] = r
            rep = r.report
            if verbose:
                print(AP.table(rep, tag=f"{name or 'reach'} "), flush=True)
            self.knots_fn = r.knots
            self.T = max(float(T if T is not None else r.T), float(T_min))
            self.timeout_s = self.T + 4.0
            err = max((float(x.get("err_mm", 0.0)) for x in rep.get("goals", ())), default=0.0)
            self._miss = err > soft_mm
            ctx.mark(skill="armclear", side=side, event="reach", name=name, ok=bool(r.ok), err_mm=round(err, 1), T=round(self.T, 2),
                     min_clear_mm=rep.get("min_clearance_mm"), trunk_total_deg=rep.get("trunk_total_deg"),
                     trunk_peak_dps=rep.get("trunk_peak_dps"), hand_peak_mps=rep.get("hand_peak_mps"))
            super().start(ctx)

        def step(self, ctx):
            s = super().step(ctx)
            return Status.FAILED if (s == Status.DONE and self._miss) else s

    st = _Reach(side, None, T or 1.0, name=name, **dict({"hold_s": float(settle_s)}, **jp_kw))
    st.armplan = box
    return st


def choose(ctx, side, goals, hand_q=None, *, allow=(), trunk="fixed", margin_deg=12.0, w_margin=0.05, tol_mm=1.0, w_err=1.0,
           verbose=True, tag="", **kw):
    """The most natural reachable candidate of `goals` ([Pose] | {key: Pose}) for the WHOLE arm, each solved by armplan
    (goals_only, posture="adl": exact geom clearances, ADL posture hinges, clavicle window; the trunk as commanded unless
    trunk="search"). score = posture cost + w_err x (mm past tol_mm) + w_margin x (deg short of margin_deg to the nearest
    joint stop). The stop margin matters for what FOLLOWS the reach: a Jacobian servo (padpinch._Arm: ringpull, padpinch)
    has no limit handling and runs away once a joint reaches its stop (soda_pour dev run: wrist_dev 5 deg from its stop at the
    entry -> the seek diverged 0.7 m in 0.5 s). Returns (best row, rows sorted): key, goal, score, err_mm, cost, flags,
    limit_margin_deg, limit_joint, q ({joint: rad}), q_deg. Use it to pick a wrist pose from a family (roll / yaw / pitch,
    grasp azimuths) BEFORE reach(): kin.solve ranks by position error only (shrugged / abducted branches)."""
    items = list(goals.items()) if isinstance(goals, dict) else list(enumerate(goals))
    rows = []
    for key, g in items:
        r = AP.plan_path(ctx, side, [g], hand_q=hand_q, allow=tuple(allow), trunk=trunk, goals_only=True,
                         **dict({"posture": "adl", "idle": None, "why": False}, **kw))
        gr = r.report["goals"][0]
        po = gr.get("posture") or {"cost": 0.0, "flags": []}
        lm = float(gr.get("limit_margin_deg", 90.0))
        sc = float(po["cost"]) + w_err * max(0.0, float(gr["err_mm"]) - tol_mm) + w_margin * max(0.0, margin_deg - lm)
        rows.append({"key": key, "goal": g, "score": round(sc, 3), "err_mm": float(gr["err_mm"]), "cost": float(po["cost"]),
                     "flags": list(po["flags"]), "limit_margin_deg": lm, "limit_joint": gr.get("limit_joint"),
                     "q": r.goals_q[0], "q_deg": gr.get("q_deg")})
    rows.sort(key=lambda r_: r_["score"])
    if verbose:
        for r_ in rows[:4]:
            print(f"[armclear choose {tag}{side}] {r_['key']} score {r_['score']} err {r_['err_mm']:.2f} mm cost {r_['cost']:.2f} stop margin "
                  f"{r_['limit_margin_deg']} ({r_['limit_joint']}) flags {r_['flags']} q {list((r_['q_deg'] or {}).values())}", flush=True)
    return rows[0], rows


def lift_off(side, hand_q=None, *, up=0.06, offset=(0.0, 0.0, 0.0), allow=(), T=0.6, name=None, **kw):
    """A short reach() straight up (+ offset, world m) from the COMMANDED wrist pose, trunk fixed: take the hand off an
    object before the trunk moves (soda_pour x1: the trunk sat back 22 deg while the left hand was still on the can's
    lid and dragged the can over) or before a home() whose plan-time check must not start inside a contact."""
    from hoigenbench.skills.kin import Pose

    def goal(ctx):
        P = AP.fk(ctx, side, {})
        return Pose(np.asarray(P.p, float) + np.array([0.0, 0.0, float(up)]) + np.asarray(offset, float), P.R)

    return reach(side, goal, hand_q, allow=allow, trunk="fixed", T=T, settle_s=0.0, soft_mm=30.0, name=name or f"{side}_off",
                 plan_kw=dict({"idle": None, "posture": None}, **kw.pop("plan_kw", {})), **kw)


def home(side, gate=None, *, trunk=False, retreat="up", T=1.6, **kw):
    """The way home as one planned joint trajectory (jointhome.JointHome): retreat, blend to a hover above the rest pose
    (3..19 cm, the lowest that clears trunk / thighs / furniture at plan time), slow landing. trunk=True also brings the
    trunk back (<= 10 deg/s): use it on the LAST arm to go home."""
    return JH.JointHome(side, T=T, gate=gate, trunk=trunk, retreat=retreat, **kw)


def gaps(ctx, side, hand_q=None, allow=(), ignore=(), act=0.06):
    """Whole-arm clearance of the commanded posture: ({key: (gap mm, body a, body b)}, worst (mm below its margin, key, a, b)).
    Keys are armplan's pair groups (up-trunk, fa-trunk, hand-trunk, *-legs, *-furn, *-other, *-obj ...)."""
    M = AP.Model(ctx, side, allow=tuple(allow), ignore=tuple(ignore), hand_q=hand_q)
    s, w, least = M.clearance(M.q0)
    M.k.sync(ctx.obs["mj_qpos"])
    out = {k: (round(1e3 * v[0], 1), v[1], v[2]) for k, v in sorted(least.items())}
    return out, (round(1e3 * s, 1),) + tuple(w[:3] if w else ())


class Watch(Skill):
    """Lane skill: every `every` s, gaps() of each side's commanded posture; marks `armclear` / watch when the worst pair is
    less than warn_mm above its margin (and once per second otherwise when verbose). Ends when until(ctx) is true."""
    name = "armclear_watch"
    claims = ()

    def __init__(self, sides="LR", until=None, every=0.25, warn_mm=0.0, allow=(), verbose=False, timeout_s=1e9):
        self.sides, self.until, self.every, self.warn_mm = tuple(sides), until, float(every), float(warn_mm)
        self.allow, self.verbose, self.timeout_s = tuple(allow), bool(verbose), timeout_s

    def start(self, ctx):
        self._t, self.worst = -1e9, {}

    def step(self, ctx):
        if self.until is not None and self.until(ctx):
            ctx.mark(skill="armclear", event="watch_end", worst=self.worst)
            return Status.DONE
        if ctx.t - self._t >= self.every:
            self._t = ctx.t
            for s in self.sides:
                g, w = gaps(ctx, s, allow=self.allow)
                if len(w) > 1 and (s not in self.worst or w[0] < self.worst[s][0]):
                    self.worst[s] = (w[0], w[1], w[2], w[3], round(ctx.t, 2))
                if len(w) > 1 and w[0] < self.warn_mm:
                    ctx.mark(skill="armclear", side=s, event="watch", below_margin_mm=w[0], pair=w[1], a=w[2], b=w[3])
        return Status.RUNNING

    def stop(self, ctx):
        pass
