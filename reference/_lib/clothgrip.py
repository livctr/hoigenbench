"""clothgrip: a reactive HANDFUL grip on cloth (flex) by an in-hand re-grip: from a pinch that holds the cloth, the free
fingers fold the hanging cloth into the palm; plus a wall-stroke load skill and a raking grab that FAILS (2026-12-04). Opt-in.
STATUS: EXPERIMENTAL. Measured, right hand only:
  - in-hand RE-GRIP from a pinch (from_hold) in dry_pot_towel's scene: held 22 s of pan-wall strokes, no drop (1 config);
    it LOST the towel in a 25 cm carry (2 of 2) and where the cloth's pull makes the hand frame unreachable (2 of 2);
  - the raking GRAB off a support (grab_steps: heap on a table, towel over a table edge): 0 of 6, the fist closes on top
    of the cloth with none inside. Do not use it as a pick.

Why: the two-pad pinch (_lib/clothpinch.py) holds 4-8 N on two pads and lost the towel after 6-10 s of wipe strokes
in dev runs. A fist traps the cloth between four fingers, the thumb and the palm.

Pieces (all read info / obs / ctx.kin only; no simulator state, no hooks):
  shapes(ctx, side)                  -> (q_open claw, q_fist) actuator targets (thumb MCP / IP inside the power window)
  geo(ctx, side, q_open, q_fist)     -> Geo: finger direction f, palm normal n (out of the palm), claw centre c, lowest claw
                                        point depth, fist centre g and fist radius rho (all in the wrist frame)
  bunch(V, n=(0,0,1), r=0.07)        -> the densest patch of cloth vertices (sensed): centre, top, base, count
  plan_grab(ctx, side, c, n, ...)    -> wrist poses + IK knots (via) pre -> deep; heading chosen by IK error + posture cost
  touch_force(ctx, side, cloth, support, skip=()) -> N of the hand on the support + of the non-`skip` digits / palm on the cloth
  ClothGrip(side, cloth, key, q_open, q_fist, ...)  Skill, lane <side>_hand:
      open  : hand to the claw. from_hold=True, keep=(digits) = an IN-HAND RE-GRIP from a pinch that already holds the
              cloth: only the other fingers open; the plan then turns the hand thumb-up (the cloth hangs from the pinch
              past the open fingers' pads) and sets key+"_go"; they close first (cloth against the palm), then the
              pinching fingers, then the thumb. This is the route that works (bench); raking a flat / piled cloth off a
              support does NOT put cloth inside the fist (measured)
      wait  : until touch_force >= F_touch (the arm step lowers the hand and keeps pressing while the fingers close:
              gate=press_gate(key), until key+"_closed"; see grab_steps)
      close : each digit runs its own claw -> fist path; it pauses while its cloth force > F_rake, backs off above
              F_ceil; the thumb starts once the long fingers are thumb_from along (it lands over the index / middle)
      hold  : squeeze kept; F_digit +F_step per slip_up of slip (<= F_max); the hold check runs every tick
      release on blackboard[key + "_open"]
    blackboard: key+"_touch", "_held" (the hold check: >= n_min digits or the palm loaded by the cloth AND the watched
    vertices still in the hand), "_lost" (not held for lost_s), "_F" {digit: N, "palm": N}, "_Ftot", "_slip" (m, median
    drift of the watched vertices in the WRIST frame), "_nin" (watched vertices still within 2 r_in of the fist centre).
  exit_dir(V, pin) / across_dir(d, side) / regrip_frame(g, f_w, d, max_deg=0) -> the sensed direction the cloth leaves a
                                        pinch in, the finger direction that draws it onto the freed fingers' pads, and
                                        the thumb-up wrist rotation for the re-grip
  hold_ok(ctx, key)                  -> bool for a plan's `when=` / `until=` / stage exit
  StrokeLoad(side, key, stroke_fn, hand_q, wall=..., cloth=...)  Skill, lane <side>_arm: back-and-forth strokes
      (stroke_fn(ctx, depth, i) -> wrist poses of stroke i), press depth adapted per stroke toward a wall normal-force
      band; ends on T_total, `until`, or a lost grip. Contact forces are NORMAL forces (obs contacts): the tangential
      load = mu x N (flex friction; the plan / bench passes mu).

    from _lib import clothgrip as CG
    qo, qf = CG.shapes(ctx, "R"); g = CG.geo(ctx, "R", qo, qf)
    b = CG.bunch(CG.cloth_verts(ctx, "towel"))
    pl = CG.plan_grab(ctx, "R", b["c"], (0, 0, 1), q_open=qo, g=g)
    steps = CG.grab_steps("R", "towel", pl, qo, qf, key="cg", support=("table",))   # reach -> lower until touch -> grip
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, commanded, write

from _lib import finehand as FH
from _lib.clothpinch import SIDE_NAME, cloth_verts, unit

LONG = ("index", "middle", "ring", "little")
DIGITS = ("thumb",) + LONG
LINK = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
# degrees (joint space; curl = PIP, DIP follows at 2/3): a relaxed open claw and a closed fist
CLAW = {"mcp": 20.0, "pip": 30.0, "thumb": (10.0, 25.0, 30.0, 8.0, 10.0)}
FIST = {"mcp": 80.0, "pip": 95.0, "thumb": (30.0, 50.0, 75.0, 25.0, 40.0)}
THUMB_J = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def _curl(ctx, name, pip_deg):
    c = ctx.kin.curl[name][2] if name in getattr(ctx.kin, "curl", {}) else 1.0
    return math.radians(pip_deg) * (1.0 + c * 2.0 / 3.0)


def _posture(ctx, side, spec):
    q, names = {}, set(ctx.info["actuator_names"])
    for f in LONG:
        q[f"{side}_{f}_mcp_flex"] = math.radians(spec["mcp"])
        q[f"{side}_{f}_curl"] = _curl(ctx, f"{side}_{f}_curl", spec["pip"])
        q[f"{side}_{f}_mcp_abd"] = 0.0
    for f in ("ring", "little"):
        q[f"{side}_{f}_cmc_flex"] = math.radians(spec.get("cmc", 0.0))
    for j, v in zip(THUMB_J, spec["thumb"]):
        q[f"{side}_{j}"] = math.radians(v)
    rng, idx = ctx.info["actuator_ranges"], {n: i for i, n in enumerate(ctx.info["actuator_names"])}
    return {k: float(np.clip(v, rng[idx[k]][0], rng[idx[k]][1])) for k, v in q.items() if k in names}


def shapes(ctx, side, claw=None, fist=None):
    """(q_open, q_fist): the open claw and the fist as actuator targets (dicts over every hand actuator)."""
    return _posture(ctx, side, dict(CLAW, **(claw or {}))), _posture(ctx, side, dict(FIST, cmc=8.0, **(fist or {})))


class Geo:
    """Hand geometry of the claw / fist in the wrist frame (private model FK)."""

    def __init__(self, ctx, side, q_open, q_fist, pad_r=0.008):
        ho, hf = FH.HandGeo(ctx, side, q_open), FH.HandGeo(ctx, side, q_fist)
        self.f = unit(0.5 * (ho.knuckle + ho.little_knuckle))        # wrist -> the middle of the knuckle row
        lat = ho.little_knuckle - ho.knuckle
        lat = unit(lat - self.f * float(lat @ self.f))
        po = np.mean([ho.pad[d] for d in LONG], 0)
        n = unit(np.cross(self.f, lat))
        n = n if float((po - 0.5 * (ho.knuckle + ho.little_knuckle)) @ n) > 0 else -n
        self.n, self.lat = n, lat                                     # out of the palm; index -> little
        self.c = 0.5 * (ho.pad["thumb"] + 0.5 * (ho.pad["index"] + ho.pad["middle"]))     # claw centre (between the pads)
        self.depth = max(float(ho.pad[k] @ self.n) for k in DIGITS) + pad_r               # lowest claw point along n
        pf = np.mean([hf.pad[d] for d in LONG], 0)
        self.g = pf + self.n * 0.004                                  # fist centre (the cavity at the fingertips)
        mid = 0.5 * (hf.knuckle + hf.little_knuckle)
        self.rho = float(max(np.linalg.norm(hf.pad[d] - self.g) for d in LONG)) + 0.02    # fist radius about g (rough)
        self.palm = mid * 0.6 + self.n * 0.012                        # palm centre
        k, S = ctx.kin, SIDE_NAME[side]                               # the fist's working face: the middle phalanges' backs
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(q_fist); k._fk()
        W = k.wrist(side)
        P = [W.R.T @ (np.asarray(k.body_pose(f"{S}Hand{LINK[d]}{j}").p, float) - W.p) for d in ("index", "middle", "ring") for j in (3, 4)]
        k.sync(ctx.obs["mj_qpos"])
        self.knock = np.mean(P, 0) + self.n * 0.009                   # point on that face (wrist frame); it faces along n


def geo(ctx, side, q_open, q_fist):
    return Geo(ctx, side, q_open, q_fist)


def bunch(V, n=(0.0, 0.0, 1.0), r=0.07, region=None):
    """The densest patch of cloth vertices: dict(c centre (on the patch top along n), top, base (heights along n), count,
    idx). region(V) -> bool mask limits the search (e.g. inside a pan)."""
    V, n = np.asarray(V, float), unit(n)
    m = np.ones(len(V), bool) if region is None else np.asarray(region(V), bool)
    ids = np.where(m)[0]
    if len(ids) == 0:
        return None
    X = V[ids]
    P = X - np.outer(X @ n, n)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) < r
    i = int(np.argmax(D.sum(1)))
    sel = ids[D[i]]
    h = V[sel] @ n
    c = V[sel].mean(0)
    c = c + n * (float(np.percentile(h, 90)) - float(c @ n))
    return {"c": c, "top": float(h.max()), "base": float(h.min()), "count": int(len(sel)), "idx": sel}


def hand_forces(ctx, side, objs):
    """{digit: N, "palm": N}: normal force of each digit's links / the palm on objs (a name or names) this tick."""
    S = SIDE_NAME[side] + "Hand"
    objs = (objs,) if isinstance(objs, str) else tuple(objs)
    out = {d: 0.0 for d in DIGITS}
    out["palm"] = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b in objs and a.startswith(S):
                k = next((d for d in DIGITS if a.startswith(S + LINK[d])), "palm")
                out[k] += float(c["force"])
    return out


def pair_force(ctx, a_names, b_names):
    """Summed normal force between two entity groups this tick (names; a prefix ending in '*' matches)."""
    def hit(x, names):
        return any(x == n or (n.endswith("*") and x.startswith(n[:-1])) for n in names)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        if (hit(c["a"], a_names) and hit(c["b"], b_names)) or (hit(c["b"], a_names) and hit(c["a"], b_names)):
            tot += float(c["force"])
    return tot


def touch_force(ctx, side, cloth, support=(), skip=()):
    """N: the hand on the support objects + the digits not in `skip` (and the palm) on the cloth."""
    Fc = hand_forces(ctx, side, cloth)
    tot = sum(v for k, v in Fc.items() if k not in skip)
    if support:
        tot += sum(hand_forces(ctx, side, support).values())
    return tot


def exit_dir(V, pin, r0=0.04, r1=0.13):
    """Sensed direction (unit, world) in which the cloth leaves a pinch at `pin`: toward the mean of the vertices r0..r1 away."""
    V, pin = np.asarray(V, float), np.asarray(pin, float)
    d = np.linalg.norm(V - pin, axis=1)
    m = (d >= r0) & (d <= r1)
    if m.sum() < 3:
        m = np.argsort(d)[:8]
    return unit(V[m].mean(0) - pin)


def across_dir(d_cloth, side="R", across_deg=65.0, up=0.1, default=(0.1, 0.99, 0.1), h_min=0.35):
    """Finger direction (world, unit) for an in-hand re-grip with the thumb up: horizontal, turned across_deg from the
    cloth's horizontal pull so that the pull has a component INTO the palm side (toward the palm plane) and one toward the
    fingertips: the cloth leaving the pinch is then drawn onto the pad faces of the freed (straight, reaching) fingers.
    (Bench: with the fingers pointing against the pull the cloth hung 6-10 cm out of the palm, proximal of them.)
    CHECK THE REACH of the result (bench: a pull toward the body gave fingers pointing backward, IK 250-450 mm off): first
    carry the pinch over the cloth's bulk so the cloth hangs down; below h_min of horizontal pull `default` is returned."""
    d = np.asarray(d_cloth, float)
    if float(np.hypot(d[0], d[1])) < h_min:          # the cloth hangs straight down: no pull to turn across
        return unit(default)
    a = math.atan2(d[1], d[0]) + math.radians(across_deg if side == "R" else -across_deg)
    return unit(np.array([math.cos(a), math.sin(a), up]))


def regrip_frame(g, f_w, d_cloth, ref=(0.0, 0.0, -1.0), max_deg=35.0, lean_deg=0.0):
    """Wrist rotation for an in-hand re-grip: fingers along f_w, the little-finger side (g.lat) along the cloth's exit
    direction d_cloth (so the cloth crosses the freed fingers), but at most max_deg from `ref` (default straight down =
    thumb up, a neutral forearm), then leaned lean_deg about the fingers so the palm faces partly away from the cloth's
    direction (palm up-ish). Returns (R, deg between the cloth direction and the little-finger direction before the lean)."""
    f_w, ref = unit(f_w), unit(ref)
    perp = lambda v: unit(np.asarray(v, float) - f_w * float(np.asarray(v, float) @ f_w))   # noqa: E731
    d, r = perp(d_cloth), perp(ref)
    ang = math.degrees(math.acos(float(np.clip(d @ r, -1.0, 1.0))))
    if ang > max_deg:
        ax = unit(np.cross(r, d))
        d = FH.rot_about(ax, math.radians(max_deg)) @ r if float(np.linalg.norm(ax)) > 0 else r
    off = float(math.degrees(math.acos(float(np.clip(perp(d_cloth) @ d, -1.0, 1.0)))))
    R = FH.frame(g.lat, d, g.f, f_w)
    if lean_deg:
        # optional: lean the palm back from the cloth (supination side). At 35 deg the pinch LOST the towel in the
        # turn; default 0
        Rs = [FH.rot_about(f_w, math.radians(sg * lean_deg)) @ R for sg in (1.0, -1.0)]
        R = min(Rs, key=lambda X: float((X @ g.n) @ unit(d_cloth)))
    return R, off


def hold_ok(ctx, key):
    bb = ctx.blackboard
    return bool(bb.get(key + "_held")) and not bb.get(key + "_lost")


class ClothGrip(Skill):
    """Reactive handful grip (lane <side>_hand). See the module doc."""
    name = "cloth_grip"

    def __init__(self, side, cloth, key, q_open, q_fist, *, support=(), from_hold=False, keep=(), stage_from=0.7, F_stage=0.5, effort_hold=None, reach_deg=65.0, g=None, F_touch=1.0, F_hard=6.0, near=0.012,
                 F_digit=2.0, F_rake=6.0, F_step=1.0, F_max=6.0, F_ceil=10.0, T_open=0.5, T_close=1.2, thumb_from=0.45, lead=0.6,
                 effort=0.5, n_min=2, F_held=0.3, held_s=0.3, lost_s=0.5, r_in=0.045, slip_up=0.01, slip_lost=0.09,
                 skip_touch=(), go=None, timeout_s=600.0, verbose=0.0):
        self.side, self.cloth, self.key = side, cloth, key
        self.q_open, self.q_fist, self.support, self.from_hold = dict(q_open or {}), dict(q_fist), tuple(support), from_hold
        self.g_loc = None if g is None else np.asarray(g.g if hasattr(g, "g") else g, float)
        self.F_rake, self.F_hard, self.near = F_rake, F_hard, near
        self.keep, self.stage_from, self.F_stage, self.effort_hold = tuple(keep), stage_from, F_stage, effort_hold
        self.reach_deg = reach_deg
        self.F_touch, self.F_digit, self.F_step, self.F_max, self.F_ceil = F_touch, F_digit, F_step, F_max, F_ceil
        self.T_open, self.T_close, self.thumb_from, self.lead, self.effort = T_open, T_close, thumb_from, lead, effort
        self.n_min, self.F_held, self.held_s, self.lost_s = n_min, F_held, held_s, lost_s
        self.r_in, self.slip_up, self.slip_lost, self.skip_touch, self.go = r_in, slip_up, slip_lost, tuple(skip_touch), go
        self.claims = (f"{side}_hand",)
        self.timeout_s, self.verbose, self.log = timeout_s, verbose, []

    def _names(self, d):
        return [n for n in self.q_fist if n.split("_")[1] == d]

    def start(self, ctx):
        self.q0 = commanded(ctx, list(self.q_fist))                 # the posture the hand comes with
        if not self.q_open:
            self.q_open = dict(self.q0)
        if self.from_hold:                                          # the digits that hold the cloth stay as they are
            for d in (self.keep or DIGITS):
                for n in self._names(d):
                    self.q_open[n] = self.q0[n]
            free = tuple(d for d in LONG if d not in (self.keep or DIGITS))
            # the freed fingers open to a REACH posture: straight, flexed reach_deg at the MCP (a little more than the pinching
            # index), so their tips stand ~8.5 cm out of the palm, just DISTAL of the cloth that leaves the pinch toward the
            # little finger: the cloth passes on their PAD side and they fold it into the palm. A claw or fingers
            # less flexed than the index (tips 6 cm out, the cloth 6-10 cm out) close on nothing.
            if self.reach_deg is not None:
                for d in free:
                    self.q_open[f"{self.side}_{d}_mcp_flex"] = math.radians(self.reach_deg)
                    self.q_open[f"{self.side}_{d}_curl"] = _curl(ctx, f"{self.side}_{d}_curl", 5.0)
            held = tuple(d for d in LONG if d not in free)
            self.stages = [st for st in (free, held, ("thumb",)) if st]
        else:
            self.stages = [LONG, ("thumb",)]
        self.s = {d: 0.0 for d in DIGITS}
        self.phase, self.t_phase = "open", ctx.t
        self.Fd = self.F_digit
        self.idx, self.rel0, self.n0, self.slip, self.slip_ref, self.nin = None, None, 0, 0.0, 0.0, 0
        self.t_ok, self.t_bad, self.next_log, self.n_touch = None, None, 0.0, 0
        self.t_expected_end = ctx.t + self.T_open + self.T_close + 1.0
        bb = ctx.blackboard
        self.t_stage1 = None
        for k in ("_touch", "_held", "_lost", "_closed", "_failed"):
            bb[self.key + k] = False
        if self.g_loc is None:
            self.g_loc = Geo(ctx, self.side, self.q_open, self.q_fist).g
        ctx.mark(skill=self.name, event="start", phase=self.phase)

    def _set(self, ctx, ph, **kw):
        self.phase, self.t_phase = ph, ctx.t
        ctx.mark(skill=self.name, event=ph, **kw)

    def _q(self):
        q = {}
        for d in DIGITS:
            s = self.s[d]
            for n in self._names(d):
                q[n] = self.q_open[n] + s * (self.q_fist[n] - self.q_open[n])
        return q

    def _clamp_lead(self, ctx, q):
        """Targets at most `lead` rad past the measured joint (bounds the squeeze torque through the finger gains)."""
        k, rng = ctx.kin, ctx.info["actuator_ranges"]
        for x in q:
            i = k.index[x]
            if k.qadr[i] >= 0:
                qm = float(k.d.qpos[k.qadr[i]])
            else:
                qa, qb, c = k.curl[x]
                qm = float(k.d.qpos[qa]) + c * float(k.d.qpos[qb])
            lo, hi = rng[i]
            q[x] = float(np.clip(q[x], max(lo, qm - self.lead), min(hi, qm + self.lead)))
        return q

    def _watch_start(self, V, G, W):
        d = np.linalg.norm(V - G, axis=1)
        idx = np.where(d <= self.r_in)[0]
        if len(idx) < 4:
            idx = np.argsort(d)[:4]
        self.idx, self.rel0, self.n0 = idx, (V[idx] - W.p) @ W.R, len(idx)

    def step(self, ctx):
        bb, dt, S = ctx.blackboard, ctx.dt, self.side
        eff = self.effort_hold if (self.effort_hold is not None and getattr(self, "phase", "open") in ("close", "hold")) else self.effort
        if isinstance(eff, dict):                                   # {channel: effort} (e.g. the pinch's own efforts)
            for ch, e in eff.items():
                ctx.cmd.effort(ch, float(e))
        else:
            for f in DIGITS:
                ctx.cmd.effort(f"{S}_{f}", eff)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(S)
        G = np.asarray(W.p, float) + np.asarray(W.R, float) @ self.g_loc
        F = hand_forces(ctx, S, self.cloth)
        Ftot = float(sum(F.values()))
        bb[self.key + "_F"], bb[self.key + "_Ftot"] = F, Ftot
        V = cloth_verts(ctx, self.cloth)
        bb[self.key + "_press"] = touch_force(ctx, S, self.cloth, self.support, self.skip_touch)
        # the support's reaction while the fingers close: without the thumb / index (their mutual pinch is not a press)
        bb[self.key + "_press_long"] = touch_force(ctx, S, self.cloth, self.support, ("thumb", "index") + self.skip_touch)
        if self.phase in ("open", "wait"):
            u = min(1.0, (ctx.t - self.t_phase) / self.T_open) if self.phase == "open" else 1.0
            u = u * u * (3.0 - 2.0 * u)
            write(ctx, {n: self.q0[n] + u * (self.q_open[n] - self.q0[n]) for n in self.q0})
            if self.phase == "open" and u >= 1.0:
                self._set(ctx, "wait")
            tf = bb[self.key + "_press"]
            near = float(bb.get(self.key + "_gap", 0.0)) <= self.near     # the lowering step's distance to the support
            self.n_touch = self.n_touch + 1 if (tf >= self.F_touch and near) or tf >= self.F_hard else 0
            if self.phase == "wait" and ((self.n_touch >= 2 and not self.from_hold) or (self.go is not None and self.go(ctx)) or bb.get(self.key + "_go")):
                bb[self.key + "_touch"] = True
                self._set(ctx, "close", F_touch=round(tf, 2))
            return Status.RUNNING
        if self.phase == "release":
            u = min(1.0, (ctx.t - self.t_phase) / self.T_open)
            write(ctx, {n: self.q_rel[n] + u * (self.q_open[n] - self.q_rel[n]) for n in self.q_rel})
            if u >= 1.0:
                bb[self.key + "_released"], bb[self.key + "_held"] = True, False
                return Status.DONE
            return Status.RUNNING
        if bb.get(self.key + "_open"):
            self.q_rel = commanded(ctx, list(self.q_fist))
            self._set(ctx, "release")
            return Status.RUNNING
        # close / hold: each digit on its own force
        bb[self.key + "_touch"] = True
        rate = dt / self.T_close
        wait_d = set()                                              # digits whose stage has not started yet
        if self.phase == "close":
            for i in range(1, len(self.stages)):
                prev = float(np.mean([self.s[d] for d in self.stages[i - 1]]))
                thr = self.thumb_from if (self.stages[i] == ("thumb",) and not self.from_hold) else self.stage_from
                if self.from_hold and i == 1:
                    # re-grip: the pinching digits may leave the pinch only once the freed fingers are closed AND loaded
                    # by the cloth; if they closed on nothing the pinch is kept and key+"_failed" set (the plan decides)
                    ok1 = (all(self.s[d] >= 0.999 or F[d] >= self.F_stage for d in self.stages[0])   # closed, or stopped on cloth
                           and sum(F[d] for d in self.stages[0]) >= self.F_stage)
                    if not ok1:
                        wait_d.update(self.stages[i])
                        if ctx.t - self.t_phase > 2.5 * self.T_close and not bb.get(self.key + "_failed"):
                            bb[self.key + "_failed"] = True
                            ctx.mark(skill=self.name, event="regrip_failed", F={d: round(F[d], 2) for d in self.stages[0]})
                    elif not getattr(self, "t_stage1", None):
                        self.t_stage1 = ctx.t
                elif (prev < thr and ctx.t - self.t_phase < self.T_close * (i + 0.5)) or self.stages[i - 1][0] in wait_d:
                    wait_d.update(self.stages[i])
        for d in DIGITS:
            if d in wait_d:
                continue
            if F[d] > self.F_ceil:
                self.s[d] = max(0.0, self.s[d] - 0.5 * rate)
            elif F[d] < (self.F_rake if self.phase == "close" else self.Fd):
                s1 = min(1.0, self.s[d] + (rate if self.phase == "close" else 0.3 * rate))
                if s1 > self.s[d]:
                    self.t_adv = ctx.t
                self.s[d] = s1
        write(ctx, self._clamp_lead(ctx, self._q()))
        t_ref = getattr(self, "t_stage1", None) if self.from_hold else self.t_phase
        # re-grip: digits still loaded above F_rake by the cloth they pinch stay where they are (the pinch is kept inside the
        # grip): the close ends once the freed fingers hold and nothing has moved for 0.5 s
        settled = self.from_hold and self.t_stage1 is not None and ctx.t - max(self.t_stage1, getattr(self, "t_adv", 0.0)) > 0.5
        if self.phase == "close" and (min(self.s.values()) >= 1.0 or settled or (t_ref is not None and ctx.t - t_ref > (len(self.stages) + 0.5) * self.T_close)):
            self._watch_start(V, G, W)
            bb[self.key + "_closed"] = True
            self._set(ctx, "hold", s={d: round(v, 2) for d, v in self.s.items()}, nv=self.n0, Ftot=round(Ftot, 2))
        if self.phase == "hold":
            rel = (V[self.idx] - W.p) @ W.R
            self.slip = float(np.median(np.linalg.norm(rel - self.rel0, axis=1)))
            self.nin = int((np.linalg.norm(V[self.idx] - G, axis=1) <= 2.0 * self.r_in).sum())
            if self.slip - self.slip_ref > self.slip_up and self.Fd < self.F_max:
                self.Fd, self.slip_ref = min(self.F_max, self.Fd + self.F_step), self.slip
                ctx.mark(skill=self.name, event="slip_up", slip=round(self.slip, 4), F_digit=self.Fd)
            n_load = sum(1 for d in DIGITS if F[d] >= self.F_held) + (1 if F["palm"] >= self.F_held else 0)
            ok = n_load >= self.n_min and self.nin >= max(1, self.n0 // 3) and self.slip < self.slip_lost
            if ok:
                self.t_ok = ctx.t if self.t_ok is None else self.t_ok
                self.t_bad = None
                if ctx.t - self.t_ok >= self.held_s and not bb[self.key + "_lost"]:
                    bb[self.key + "_held"] = True
            else:
                self.t_ok = None
                self.t_bad = ctx.t if self.t_bad is None else self.t_bad
                if ctx.t - self.t_bad >= self.lost_s:
                    if bb[self.key + "_held"] or ctx.t - self.t_phase > 2.0:
                        if not bb[self.key + "_lost"]:
                            ctx.mark(skill=self.name, event="lost", slip=round(self.slip, 4), nin=self.nin, n_load=n_load)
                        bb[self.key + "_lost"] = True
                    bb[self.key + "_held"] = False
            bb[self.key + "_slip"], bb[self.key + "_nin"] = self.slip, self.nin
        if self.verbose and ctx.t >= self.next_log:
            self.next_log = ctx.t + self.verbose
            row = {"t": round(ctx.t, 2), "ph": self.phase, "F": {a: round(b, 2) for a, b in F.items()}, "Ftot": round(Ftot, 2),
                   "s": [round(self.s[d], 2) for d in DIGITS], "slip": round(self.slip, 4), "nin": self.nin, "n0": self.n0,
                   "held": bool(bb[self.key + "_held"]), "lost": bool(bb[self.key + "_lost"]), "Fd": self.Fd}
            self.log.append(row)
            bb.setdefault(self.key + "_log", []).append(row)
        return Status.RUNNING

    def stop(self, ctx):
        ctx.mark(skill=self.name, event="stop", phase=self.phase, slip=round(self.slip, 4))


# -- plan time --------------------------------------------------------------------------------------------------------
def grab_pose(g, c, n, heading, pitch_deg=30.0, h=0.0, into=0.0):
    """Wrist Pose of the claw over cloth point c on a support with normal n: fingers along `heading` (in the support
    plane), wrist raised by pitch_deg, the claw's lowest point h above c (into > 0: pushed that far along -n)."""
    c, n = np.asarray(c, float), unit(n)
    hd = np.asarray(heading, float)
    hd = unit(hd - n * float(hd @ n))
    p = math.radians(pitch_deg)
    f_w = hd * math.cos(p) - n * math.sin(p)
    a_w = -n * math.cos(p) - hd * math.sin(p)
    R = FH.frame(g.n, a_w, g.f, f_w)
    low = R @ (g.c + g.n * (g.depth - float(g.c @ g.n)))            # the claw centre projected to its lowest level
    return Pose(c + n * (h - into) - low, R)


def plan_grab(ctx, side, c, n, *, q_open, g, headings=None, pitch_deg=30.0, pre=0.07, into=0.02, via=None, ko=None,
              trunk=False, verbose=True):
    """Plan-time: the claw over the sensed bunch c. Heading (finger direction in the support plane) chosen from
    `headings` (unit vectors; default 5 around 'away from the shoulder') by IK error, then posture cost.
    Returns dict(P_pre, P_touch (h 0), P_deep (into m past the support: the guarded descent's end), knots [via,] pre,
    deep (q dicts incl. the hand), err_mm, heading)."""
    from _lib import posture as PO
    c, n = np.asarray(c, float), unit(n)
    ko = ko if ko is not None else FH.keep_outs(ctx, side, table=False)
    if headings is None:
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        sh = np.asarray(k.body_pose(SIDE_NAME[side] + "Arm").p, float) if hasattr(k, "body_pose") else np.zeros(3)
        d0 = unit((c - sh) - n * float((c - sh) @ n))
        ax = n
        headings = [FH.rot_about(ax, math.radians(a)) @ d0 for a in (0.0, 25.0, -25.0, 50.0, -50.0)]
    rows = []
    for hd in headings:
        P = grab_pose(g, c, n, hd, pitch_deg, 0.0)
        sol = FH.solve(ctx, side, P, q_open, ko, restarts=True, trunk=trunk)
        q = FH.arm_q(sol, side, q_open)
        e = float(getattr(sol, "pos_err_true_m", sol.pos_err_m)) * 1e3
        try:
            pc = float(PO.posture_cost(q, ctx, side))
        except Exception:
            pc = 0.0
        rows.append((round(e / 3.0) * 3.0 + pc, e, pc, hd, q))
    rows.sort(key=lambda r: r[0])
    _, e, pc, hd, q = rows[0]
    P_t = grab_pose(g, c, n, hd, pitch_deg, 0.0)
    P_pre = Pose(P_t.p + n * pre, P_t.R)
    P_deep = Pose(P_t.p - n * into, P_t.R)
    via = via(P_pre) if callable(via) else via                     # offset from the pre pose (or fn(P_pre) -> offset)
    poses = [P_pre] + ([Pose(P_pre.p + np.asarray(via, float), P_t.R)] if via is not None else [])
    back = FH.chain(ctx, side, poses, [q_open] * len(poses), ko, seed=q, iters=120, trunk=trunk)[::-1]
    deep = FH.chain(ctx, side, [P_deep], [q_open], ko, seed=back[-1][0], iters=120, trunk=trunk)
    err = [float(getattr(s, "pos_err_true_m", s.pos_err_m)) * 1e3 for _, s in back + deep]
    if verbose:
        print("CG plan heading", np.round(hd, 2).tolist(), "posture %.1f" % pc, "err mm (via) pre deep", [round(x, 1) for x in err],
              "wrist", np.round(P_t.p, 3).tolist(), flush=True)
    return {"P_pre": P_pre, "P_touch": P_t, "P_deep": P_deep, "knots": [x for x, _ in back] + [deep[0][0]], "err_mm": err,
            "heading": hd, "n": n, "c": c}


def arm_only(ctx, side, q, trunk=False):
    names = set(FH.arm_names(ctx.info, side, trunk))
    return {k: v for k, v in q.items() if k in names}


def press_gate(key, lo=2.0, hi=4.0, hard=6.0):
    """gate(ctx) for the lowering arm step. Before the fingers close: full speed, stopped only above `hard` N (a pile is
    pushed through down to the support). While they close: full speed below `lo` N of the support's reaction on the
    middle / ring / little fingers and the palm, stopped at `hi` (the fingertips keep raking on the support)."""
    def gate(c):
        bb = c.blackboard
        if not bb.get(key + "_touch"):
            return 0.0 if float(bb.get(key + "_press", 0.0)) > hard else 1.0
        return float(np.clip((hi - float(bb.get(key + "_press_long", 0.0))) / max(hi - lo, 1e-6), 0.0, 1.0))
    return gate


def grab_steps(side, cloth, plan_fn, q_open, q_fist, *, key="cg", support=(), T_reach=2.0, v_down=0.04, after=None,
               grip_kw=None, efforts=None, press=(2.0, 4.0)):
    """Steps: reach (hand opening to the claw, to the pre pose) -> lower (arm only; it keeps lowering toward P_deep while
    the fingers close, gated on the measured press `press` (lo, hi) N, so the fingertips rake the cloth along the support;
    ends when the fist is closed) -> grip. plan_fn(ctx) -> plan_grab dict (or the dict). Returns (steps, grip skill).
    The arm is free once key+"_closed" (check hold_ok before loading the grip)."""
    from hoigenbench.skills.executor import Step
    st = {}

    def plan(ctx):
        if "p" not in st:
            st["p"] = plan_fn(ctx) if callable(plan_fn) else plan_fn
        return st["p"]

    def T_down(ctx):
        pl = plan(ctx)
        return float(np.linalg.norm(pl["P_pre"].p - pl["P_deep"].p)) / v_down

    grip = ClothGrip(side, cloth, key, q_open, q_fist, support=support, **dict(grip_kw or {}))
    reach = FH.JointPath(side, lambda c: plan(c)["knots"][:-1], T_reach, name=f"{key}_reach", efforts=efforts)

    class _Down(FH.JointPath):
        def start(self, ctx):
            self.T = T_down(ctx)
            self.timeout_s = self.T + 12.0
            pl = plan(ctx)
            self.D, self.into = float(np.linalg.norm(pl["P_pre"].p - pl["P_deep"].p)), float(np.linalg.norm(pl["P_touch"].p - pl["P_deep"].p))
            return FH.JointPath.start(self, ctx)

        def step(self, ctx):
            ctx.blackboard[key + "_gap"] = (1.0 - float(self.progress())) * self.D - self.into
            return FH.JointPath.step(self, ctx)

    down = _Down(side, lambda c: [arm_only(c, side, plan(c)["knots"][-1])], 1.0, name=f"{key}_down", profile="linear",
                 gate=press_gate(key, *press), until=lambda c: bool(c.blackboard.get(key + "_closed")), claims=(f"{side}_arm",))
    return [Step(f"{key}_reach", reach, lane=side, after=after),
            Step(f"{key}_grip", grip, lane=f"{side}_hand", after=f"{key}_reach"),
            Step(f"{key}_down", down, lane=side, after=f"{key}_reach")], grip


class StrokeLoad(Skill):
    """Back-and-forth strokes of the gripping hand along a wall under a regulated press (lane <side>_arm).
    stroke_fn(ctx, depth, i) -> [Pose] (wrist poses of stroke i; depth m = how far the hand is commanded INTO the wall).
    After each stroke the mean wall normal force N (cloth + hand on `wall`) moves depth toward N_goal (lo, hi):
    +/- k_d m per N of error, <= d_step per stroke, within [d_min, d_max]. Ends DONE after T_total s (at a stroke end), on
    until(ctx), or when blackboard[key + "_lost"] (the grip's hold check) is set (blackboard[key + "_abort"] = t)."""
    name = "stroke_load"

    def __init__(self, side, key, stroke_fn, hand_q, *, wall, cloth, T_total=20.0, T_stroke=1.6, N_goal=(17.0, 33.0),
                 d0=0.0, k_d=0.0004, d_step=0.004, d_min=-0.01, d_max=0.03, ko=None, trunk=False, until=None,
                 stop_on_lost=True, iters=80, name=None, verbose=True):
        self.side, self.key, self.fn, self.hand_q = side, key, stroke_fn, dict(hand_q)
        self.wall = (wall,) if isinstance(wall, str) else tuple(wall)
        self.cloth, self.T_total, self.T_stroke, self.N_goal = cloth, T_total, T_stroke, N_goal
        self.depth, self.k_d, self.d_step, self.d_min, self.d_max = d0, k_d, d_step, d_min, d_max
        self.ko, self.trunk, self.until, self.stop_on_lost, self.iters, self.verbose = ko, trunk, until, stop_on_lost, iters, verbose
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.timeout_s = T_total + 30.0
        if name:
            self.name = name

    def _plan(self, ctx):
        poses = self.fn(ctx, self.depth, self.i)
        ko = self.ko(ctx) if callable(self.ko) else (self.ko if self.ko is not None else FH.keep_outs(ctx, self.side, table=False))
        seed = dict(commanded(ctx, FH.arm_names(ctx.info, self.side, self.trunk)), **self.hand_q)
        sols = FH.chain(ctx, self.side, poses, [self.hand_q] * len(poses), ko, seed=seed, iters=self.iters, trunk=self.trunk)
        self.err = max(float(getattr(s, "pos_err_true_m", s.pos_err_m)) for _, s in sols) * 1e3
        q0 = commanded(ctx, FH.arm_names(ctx.info, self.side, self.trunk))
        self.Q = [q0] + [dict(q0, **arm_only(ctx, self.side, q, self.trunk)) for q, _ in sols]
        self.t0, self.acc = ctx.t, []

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.i, self.t_start, self.rows = 0, ctx.t, []
        self.t_expected_end = ctx.t + self.T_total + 2.0
        ctx.blackboard[self.key + "_strokes"] = self.rows
        self._plan(ctx)

    def step(self, ctx):
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        bb = ctx.blackboard
        u = float(np.clip((ctx.t - self.t0) / self.T_stroke, 0.0, 1.0))
        s = 0.5 * (1.0 - math.cos(math.pi * u)) * (len(self.Q) - 1)
        j = min(int(s), len(self.Q) - 2)
        a, b, w = self.Q[j], self.Q[j + 1], s - j
        write(ctx, {n: a[n] + w * (b[n] - a[n]) for n in b})
        hand = (SIDE_NAME[self.side] + "Hand*",)
        Nc, Nh = pair_force(ctx, (self.cloth,), self.wall), pair_force(ctx, hand, self.wall)
        if 0.15 <= u <= 0.85:
            self.acc.append((Nc, Nh))
        if self.stop_on_lost and bb.get(self.key + "_lost"):
            bb[self.key + "_abort"] = ctx.t
            ctx.mark(skill=self.name, event="abort_lost", i=self.i)
            return Status.DONE
        if self.until is not None and self.until(ctx):
            return Status.DONE
        if u >= 1.0:
            A = np.array(self.acc) if self.acc else np.zeros((1, 2))
            N = float(A.sum(1).mean())
            row = {"i": self.i, "t": round(ctx.t, 2), "depth_mm": round(self.depth * 1e3, 1), "N_cloth": round(float(A[:, 0].mean()), 2),
                   "N_hand": round(float(A[:, 1].mean()), 2), "N_peak": round(float(A.sum(1).max()), 2), "ik_mm": round(self.err, 1),
                   "slip_mm": round(1e3 * float(bb.get(self.key + "_slip", 0.0)), 1), "Ftot": round(float(bb.get(self.key + "_Ftot", 0.0)), 2),
                   "held": bool(bb.get(self.key + "_held"))}
            self.rows.append(row)
            if self.verbose:
                print("STROKE", row, flush=True)
            lo, hi = self.N_goal
            e = (lo - N) if N < lo else (hi - N) if N > hi else 0.0
            self.depth = float(np.clip(self.depth + float(np.clip(self.k_d * e, -self.d_step, self.d_step)), self.d_min, self.d_max))
            if ctx.t - self.t_start >= self.T_total:
                bb[self.key + "_strokes_done"] = True
                return Status.DONE
            self.i += 1
            self._plan(ctx)
        return Status.RUNNING

    def stop(self, ctx):
        ctx.mark(skill=self.name, event="stop", strokes=len(self.rows))
