"""Wipe / sweep / scrape helpers for reference plans (2026-11-21).

    from _lib import wipe
    shape = wipe.FlatShape("R", wipe.FLAT_R)
    fr = wipe.hand_frame(ctx, "R", wipe.FLAT_R)                       # palm skin point / normal / finger dir (wrist frame)
    goal = wipe.flat_wrist_pose(fr, point, fdir_world)                # palm on `point`, palm facing -normal
    Step("wipe", wipe.ForceWipe("R", "towel", fr, pattern=..., done=...), lane="R")

Pieces:
* `FLAT_R`: a flat pressing hand (fingers straight and together, thumb alongside the index). A hand shape is a constant
  (a plan rule); every arm pose comes from scene constants + IK on ctx.kin.
* `hand_frame`: the palm's skin point and palmar normal for a hand posture, in the wrist frame, from the private
  kinematic model (the palm link's collision capsules), so a plan can put the palm on a surface point.
* `ForceWipe`: a contact-servoed stroke pattern. The wrist follows a chain of overlapping minimum-jerk strokes
  (motion.PoseTrack segments started before the previous one ends: one blended back-and-forth movement, no stop-go);
  the press depth along the surface normal is a force loop on the measured hand-on-tool force (obs contacts): it grows
  while the force is under F_goal and backs off above it (force-limited, as the reset_gfci / press.py presses).
  Stroke waypoints are re-anchored each stroke to the TOOL's measured position (the tool may slip under the hand:
  the next stroke is planned from where the tool is, not where the hand is).
* `Coverage`: the visit grid a person keeps in mind ("have I gone over every part twice"): cells of a disc, a visit =
  the tool footprint entering a cell from outside while the tool is pressed and moving. ForceWipe can end on it.
Everything reads only info / obs / ctx.kin (no simulator state), like the plans.

STATUS (2026-11-21): EXPERIMENTAL, not validated in a scored run. Dev evidence (wipe_spill with the towel laid on
the spill by a dev override): with the proposed towel-table friction fix
the towel follows the pressed palm for whole passes (coverage 0.885); open issues: (1) lateral strokes lift the hand
10-13 mm at their onset (arm servo lag) and contact is lost; (2) the 3 g towel penetrates / runs away above ~5 N or when the
thenar touches it; (3) with FLAT_R's thumb (abd -0.30) the thumb presses the palm (~5 N self-contact): try -0.2;
(4) when contact is lost the stroke plan holds (F < 0.3 N) but the re-press can stall near the body (seek_max / forearm keep-out).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, write

# flat pressing hand (right): fingers straight and together, thumb adducted alongside the index (chosen; natural ranges)
FLAT_R = {"R_index_mcp_flex": 0.05, "R_index_curl": 0.08, "R_index_mcp_abd": 0.0,
          "R_middle_mcp_flex": 0.05, "R_middle_curl": 0.08, "R_middle_mcp_abd": 0.0,
          "R_ring_mcp_flex": 0.05, "R_ring_curl": 0.08, "R_ring_mcp_abd": 0.0, "R_ring_cmc_flex": 0.0,
          "R_little_mcp_flex": 0.05, "R_little_curl": 0.08, "R_little_mcp_abd": 0.0, "R_little_cmc_flex": 0.0,
          "R_thumb_cmc_flex": 0.10, "R_thumb_cmc_abd": -0.30, "R_thumb_cmc_opp": 0.0, "R_thumb_mcp_flex": 0.0,
          "R_thumb_ip_flex": 0.0}
# (hand probes: with this thumb its metacarpal (thenar) is ~6 mm and its tip ~15 mm above the palm skin plane, the long
# fingertips 22-28 mm above it, so pressing the palm on a 3 mm pad keeps the digits off the surface around it)
SIDE = {"R": "Right", "L": "Left"}


def mirror(q: dict) -> dict:
    """A right-hand posture for the left hand (same joint values)."""
    return {("L_" + k[2:]): v for k, v in q.items()}


class FlatShape:
    """Minimal hand shape for Reach: one posture at every aperture; the final approach along the palmar normal."""

    def __init__(self, q: dict, approach_dir_local):
        self.q = dict(q)
        self.approach_dir_local = np.asarray(approach_dir_local, float)

    def at(self, a: float) -> dict:
        return dict(self.q)


def _geoms_of(k, body: str):
    mj = k.mj
    b = mj.mj_name2id(k.m, mj.mjtObj.mjOBJ_BODY, body)
    return [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == b and k.m.geom_contype[g] + k.m.geom_conaffinity[g] > 0]


def hand_frame(ctx: SkillContext, side: str, q: dict) -> dict:
    """Palm frame for posture q in the wrist frame: `n` palmar normal, `f` finger direction, `a` across (to the little
    finger), `palm` the palm's skin point (the lowest point of the palm link's colliders along n, under the palm's
    centre), `tips` the mean of the index..little tips; private model only (synced back after)."""
    k = ctx.kin
    S = SIDE[side]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    kn = k.body_pose(f"{S}HandIndex2").p                  # knuckles (MCP): the proximal phalanges' frames
    pk = k.body_pose(f"{S}HandPinky2").p
    mid = 0.5 * (kn + pk)
    tips = np.mean(k.fingertips(side)[1:], axis=0)
    f = mid - W.p
    f /= np.linalg.norm(f)
    a = pk - kn
    a = a - f * float(a @ f)
    a /= np.linalg.norm(a)
    n = np.cross(f, a) if side == "R" else np.cross(a, f)
    n /= np.linalg.norm(n)
    depth = -1e9
    for g in _geoms_of(k, f"{S}Hand"):
        c = k.d.geom_xpos[g]
        ax = k.d.geom_xmat[g].reshape(3, 3)[:, 2]
        r, h = float(k.m.geom_size[g][0]), float(k.m.geom_size[g][1])
        for e in (c + h * ax, c - h * ax):
            depth = max(depth, float((e - W.p) @ n) + r)
    ctr = 0.5 * (W.p + mid)
    palm = ctr + n * (depth - float((ctr - W.p) @ n))
    out = {"n": W.R.T @ n, "f": W.R.T @ f, "a": W.R.T @ a, "palm": W.R.T @ (palm - W.p),
           "tips": W.R.T @ (tips - W.p), "mid": W.R.T @ (mid - W.p), "q": dict(q)}
    k.sync(ctx.obs["mj_qpos"])
    return out


def flat_wrist_pose(fr: dict, point, fdir_world, normal_world=(0.0, 0.0, 1.0), lift: float = 0.0,
                    pitch_deg: float = 0.0, use: str = "palm") -> Pose:
    """Wrist pose putting the hand frame's `use` point (palm skin point, or any local vector) at point + lift * normal,
    the palm facing the surface (palmar normal = -normal), the fingers along fdir_world projected on the surface, then
    pitched by pitch_deg about the across axis (+ = fingertips down)."""
    nrm = np.asarray(normal_world, float)
    nrm /= np.linalg.norm(nrm)
    fw = np.asarray(fdir_world, float)
    fw = fw - nrm * float(fw @ nrm)
    fw /= np.linalg.norm(fw)
    nw = -nrm
    if pitch_deg:
        th = math.radians(pitch_deg)
        fw, nw = math.cos(th) * fw - math.sin(th) * nrm, math.cos(th) * nw + math.sin(th) * (fw)
        nw -= fw * float(nw @ fw)
        nw /= np.linalg.norm(nw)
    A = np.stack([fr["f"], fr["n"], np.cross(fr["f"], fr["n"])], 1)
    B = np.stack([fw, nw, np.cross(fw, nw)], 1)
    U, _, Vt = np.linalg.svd(B @ A.T)
    R = U @ Vt
    loc = fr[use] if isinstance(use, str) else np.asarray(use, float)
    p = np.asarray(point, float) + lift * nrm - R @ loc
    return Pose(p, R)


def surface_keep_outs(ctx: SkillContext, side: str, tool: str, surface: str = "table"):
    """The library keep-outs with the wiped surface kept for the forearm only (the hand and fingers press the tool onto
    it) and the tool itself left out."""
    from dataclasses import replace
    ko = ctx.kin.default_keep_outs(ctx.scene, side, grasp=tool)
    return [replace(k, links=("forearm",), margin=0.01) if k.name == surface else k for k in ko]


def hand_force(ctx: SkillContext, side: str, obj: str) -> float:
    """Summed normal force of one hand's links on `obj` (an entity name or a prefix ending in '*') this tick."""
    pre = f"{SIDE[side]}Hand"
    star = obj.endswith("*")
    o = obj[:-1] if star else obj
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and (b.startswith(o) if star else b == o):
                tot += float(c["force"])
    return tot


def pair_force(ctx: SkillContext, a0: str, b0: str) -> float:
    tot = 0.0
    for c in ctx.obs["contacts"]:
        if (c["a"] == a0 and c["b"] == b0) or (c["a"] == b0 and c["b"] == a0):
            tot += float(c["force"])
    return tot


class Coverage:
    """Visit grid over a disc (centre, radius), `cell` m cells; a visit = the footprint disc (radius r_fp) around the
    tool centre entering a cell from outside, counted when the tool is wiping on any frame of the visit."""

    def __init__(self, centre, radius: float, r_fp: float, cell: float = 0.01):
        c = np.asarray(centre, float)[:2]
        n = int(math.ceil(radius / cell))
        pts = [(c[0] + i * cell, c[1] + j * cell) for i in range(-n, n + 1) for j in range(-n, n + 1)
               if math.hypot(i * cell, j * cell) <= radius]
        self.cells = np.array(pts)
        self.r_fp = float(r_fp)
        self.inside = np.zeros(len(pts), bool)
        self.wiped_this = np.zeros(len(pts), bool)
        self.visits = np.zeros(len(pts), int)

    def update(self, xy, wiping: bool) -> None:
        d = np.linalg.norm(self.cells - np.asarray(xy, float)[:2], axis=1)
        now = d <= self.r_fp
        ended = self.inside & ~now
        self.visits[ended & self.wiped_this] += 1
        self.wiped_this[ended] = False
        self.wiped_this |= now & wiping
        self.inside = now

    def share(self, n: int = 2) -> float:
        v = self.visits + (self.inside & self.wiped_this)
        return float(np.mean(v >= n))

    def worst(self, n: int = 2):
        """Centre of the cells still under n visits (or None)."""
        v = self.visits + (self.inside & self.wiped_this)
        m = v < n
        return None if not m.any() else self.cells[m].mean(axis=0)


class ForceWipe(Skill):
    """Press the tool under the hand onto the surface and wipe it through `pattern` (contact-servoed, force-limited).

    pattern(ctx, tool_xy) -> list of tool-centre waypoints (world xy) for the next pass; strokes of `stroke_T` s each,
    started `overlap` of a stroke before the previous ends (blended). The press depth along -normal follows the force
    loop: d(depth)/dt = k_f (F_goal - F) clipped to +-v_press, F = hand-on-tool force. Ends when done(ctx) or after
    max_passes passes; then lifts `lift` m in `T_lift` s (DONE). `wiping(ctx)` feeds the Coverage if given.
    """
    name = "force_wipe"

    def __init__(self, side: str, tool: str, fr: dict, *, pattern, surface: str = "table", normal=(0, 0, 1),
                 F_goal: float = 1.8, F_max: float = 3.0, k_f: float = 0.008, v_press: float = 0.012,
                 stroke_T: float = 0.9, overlap: float = 0.35, max_passes: int = 6, done=None, coverage=None,
                 lift: float = 0.05, T_lift: float = 0.6, q_hand: dict | None = None, stiff_arm: float = 1.0,
                 timeout_s: float = 40.0, seek_max: float = 0.05, settle_s: float = 0.3):
        self.side, self.tool, self.fr, self.pattern = side, tool, fr, pattern
        self.surface, self.nrm = surface, np.asarray(normal, float) / np.linalg.norm(normal)
        self.F_goal, self.F_max, self.k_f, self.v_press = F_goal, F_max, k_f, v_press
        self.stroke_T, self.overlap, self.max_passes, self.done = stroke_T, overlap, max_passes, done
        self.cov, self.lift, self.T_lift = coverage, lift, T_lift
        self.q_hand = dict(q_hand or fr["q"])
        self.stiff_arm, self.seek_max, self.settle_s = stiff_arm, seek_max, settle_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        drv.seek_dir = -self.nrm
        drv.seek = 0.0
        drv.homing = False
        drv.keep_out = surface_keep_outs(ctx, self.side, self.tool, self.surface)
        self.phase, self.t_phase = "touch", ctx.t
        self.passes, self.t_next, self.F_log, self.t_touch = 0, None, [], None
        self.wps, self.i, self.ending, self.t_last_end = None, 0, False, None
        self.prev_xy = None
        ctx.mark(skill=self.name, event="start", tool=np.round(ctx.scene.obj(self.tool).pos, 3).tolist())

    def _tool_xy(self, ctx):
        return np.asarray(ctx.scene.obj(self.tool).pos, float)[:2].copy()

    def _next_stroke(self, ctx, drv) -> bool:
        """Start the next stroke now (re-anchored on the tool's measured position); False when the pass is over."""
        if self.wps is None or self.i >= len(self.wps):
            return False
        txy = self._tool_xy(ctx)
        d = np.zeros(3)
        d[:2] = np.asarray(self.wps[self.i], float)[:2] - txy
        d -= self.nrm * float(d @ self.nrm)
        drv.track.add_delta(ctx.t, self.stroke_T, dp=d, label="stroke")
        ctx.kin.sync(ctx.obs["mj_qpos"])
        W = ctx.kin.wrist(self.side)
        palm = W.p + W.R @ self.fr["palm"]
        ctx.mark(skill=self.name, event="stroke", i=self.i, tool=np.round(txy, 3).tolist(),
                 off_mm=np.round((palm[:2] - txy) * 1e3, 0).tolist(), F=round(hand_force(ctx, self.side, self.tool), 1))
        self.t_next = ctx.t + (1.0 - self.overlap) * self.stroke_T
        self.t_last_end = ctx.t + self.stroke_T
        self.i += 1
        return True

    def _new_pass(self, ctx) -> None:
        txy = self._tool_xy(ctx)
        self.wps, self.i = list(self.pattern(ctx, txy)), 0
        self.passes += 1
        ctx.mark(skill=self.name, event="pass", n=self.passes, tool=np.round(txy, 3).tolist(),
                 cov=None if self.cov is None else round(self.cov.share(), 3))

    def step(self, ctx: SkillContext) -> Status:
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, self.q_hand)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)
        F = hand_force(ctx, self.side, self.tool)
        dt = ctx.dt
        if self.cov is not None:
            xy = self._tool_xy(ctx)
            v = 0.0 if self.prev_xy is None else float(np.linalg.norm(xy - self.prev_xy)) / max(dt, 1e-6)
            Fs = pair_force(ctx, self.tool, self.surface)
            self.cov.update(xy, Fs >= 1.0 and v >= 0.02 and F > 0.05)
            self.prev_xy = xy
        if self.phase in ("touch", "wipe"):
            if self.phase == "touch":
                if self.t_touch is None:
                    drv.seek += self.v_press * dt if F < 0.5 * self.F_goal else 0.0
                    if F >= 0.5 * self.F_goal:
                        self.t_touch = ctx.t
                        ctx.mark(skill=self.name, event="touch", F=round(F, 2), seek_mm=round(drv.seek * 1e3, 1))
                else:                                   # settle onto the goal force before the first stroke
                    drv.seek = float(np.clip(drv.seek + float(np.clip(self.k_f * (self.F_goal - F), -self.v_press,
                                                                       self.v_press)) * dt, 0.0, self.seek_max))
                    if ctx.t - self.t_touch >= self.settle_s:
                        self.phase, self.t_phase = "wipe", ctx.t
                if self.t_touch is None and drv.seek > self.seek_max:
                    ctx.mark(skill=self.name, event="failed", reason="no touch")
                    drv.update(ctx)
                    return Status.FAILED
            else:
                rate = float(np.clip(self.k_f * (self.F_goal - F), -self.v_press, self.v_press))
                if F > self.F_max:
                    rate = -self.v_press
                drv.seek = float(np.clip(drv.seek + rate * dt, 0.0, self.seek_max))
                self.F_log.append(F)
                fin = self.done is not None and self.done(ctx)
                if F < 0.3 and self.t_next is not None and ctx.t >= self.t_next:
                    self.t_next = ctx.t + ctx.dt               # contact lost: hold the stroke plan until re-pressed
                    self.n_hold = getattr(self, "n_hold", 0) + 1
                elif not self.ending and (self.t_next is None or ctx.t >= self.t_next):
                    if fin:
                        self.ending = True
                    elif not self._next_stroke(ctx, drv):          # this pass is over (or none started yet)
                        if self.passes >= self.max_passes:
                            self.ending = True
                        else:
                            self._new_pass(ctx)
                            self._next_stroke(ctx, drv)
                if self.ending and ctx.t >= (self.t_last_end or ctx.t):
                    self.phase, self.t_phase, self.s0 = "lift", ctx.t, drv.seek
                    Fl = np.array(self.F_log) if self.F_log else np.zeros(1)
                    ctx.mark(skill=self.name, event="wiped", passes=self.passes, held_ticks=getattr(self, "n_hold", 0), F_med=round(float(np.median(Fl)), 2),
                             F_max=round(float(Fl.max()), 2),
                             cov=None if self.cov is None else round(self.cov.share(), 3))
        elif self.phase == "lift":
            u = M.minjerk(min(1.0, (ctx.t - self.t_phase) / self.T_lift))
            drv.seek = self.s0 * (1.0 - u) - self.lift * u
            if u >= 1.0:
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING


def back_and_forth(rows, half: float, centre_fn, n_cycles: int = 2, axis=(1.0, 0.0)):
    """Pattern: for each row offset (m, across the stroke axis) n_cycles of out-and-back strokes of +-half (m) about
    the target centre (centre_fn(ctx) -> world xy), all in one pass (one list of waypoints)."""
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    ac = np.array([-ax[1], ax[0]])

    def pat(ctx, tool_xy):
        c = np.asarray(centre_fn(ctx), float)[:2]
        out = []
        for r in rows:
            for _ in range(n_cycles):
                out.append(c + r * ac + half * ax)
                out.append(c + r * ac - half * ax)
        return out
    return pat
