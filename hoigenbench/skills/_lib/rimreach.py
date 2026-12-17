"""Standing low reach OVER A RIM with a supporting hand (opt-in, nothing imports it).

The fill_bathtub option-B layout (trip lever on the drain-end wall, 0.06-0.07 m below a 0.43 m tub rim, 0.38 m in from
the apron) is out of reach of LowReach / LowReach2 from standing when the COM stays at the quiet-stance reference: the
upper arm has to cross the rim and the shoulder must be ~0.15-0.20 m beyond the apron. People do this reach with the
free hand propped on the rim and the body leaning over it. This module plans and runs exactly that:

  * RimReachPlanner (LowPosturePlanner + lowreach2 keep-outs): a whole-body posture (feet planted, symmetric legs,
    spine flexion / twist / side bend) with
      - the REACH hand's working point (any hand-local point on any hand body, e.g. the index pad) at its target and,
        optionally, a hand-local direction (e.g. the pad normal) along a world direction (soft, weight w_orient);
      - the SUPPORT hand's palm centre on the rim top (a press depth below it) with the palm facing down (soft);
      - the COM `lean` m ahead of the balance controller's quiet reference (com_ap = stance_ref + lean); the support
        hand's load moves the required COP back over the feet (balance v2 senses external contacts: Balance._preq);
      - keep-outs against the tub (scene geoms by mj_geomDistance): arms, trunk, head, legs; the reach hand stays clear
        of the listed shell geoms (it may touch only the control), the support hand is not kept out (it rests on the rim).
  * RimReach (skill): plans segments (each a palm polyline: vias + target) warm-started in a chain, then runs them as
    minimum-jerk sweeps (joint-space arc-length pacing, as LowReach) with an optional dwell between them; the lean is
    ramped with the first segment's progress (balance v2's lean command = the ankle targets); arm-only corrections from
    the measured posture at the end of a segment (lowreach2's), carried into the later segments. Leaves the whole path on
    the blackboard (low_reach_path, with the lean as the pseudo-joint '__lean') for RimRise.
  * RimRise: back along the stored path, reversed (so back out over the rim), the lean undone along the way, then the
    rise lean (10 mm, Rise2's) over the second half.

Needs `body: {..., stance: standing, balance: v2}`.
"""
from __future__ import annotations

import math

import numpy as np

from .. import motion as M
from .. import standing as SS
from ..context import Skill, Status
from . import lowreach2 as LR2

SIDE_LINK = {"R": "Right", "L": "Left"}
KO_DEFAULT = ("RightArm", "RightForeArm", "LeftArm", "LeftForeArm", "LeftShoulder", "RightShoulder", "Chest", "Spine2",
              "Spine1", "Hips", "Head", "Neck", "RightLeg", "LeftLeg", "RightShin", "LeftShin")
ARM_DOFS = ("shoulder_rot", "forearm_pron", "wrist_flex", "wrist_dev")
LEAN_RAMP = "first"          # the lean ramps over the first segment's sweep
SELF_KO = ("Hips", "Spine1", "Spine2", "Chest", "LeftLeg", "RightLeg", "Head")   # the reach arm keeps clear of these


class RimReachPlanner(LR2.KeepOutMixin, SS.LowPosturePlanner):
    """One reaching hand (`reach`) with a hand-local working point + orientation, an optional support hand (`support`)
    on a world point with its palm down, the COM at com_ap, keep-outs. palms() = {reach: point, support: palm}."""

    def __init__(self, ctx, reach="L", support="R", point=None, orient=None, sup_normal_w=3.0, hand_pose=None,
                 obst=(), scene_geoms=(), ko_bodies=KO_DEFAULT, ko_w=300.0, ko_margin=0.008, hand_scene=(),
                 arm_dofs=ARM_DOFS, spine_dofs=LR2.SPINE_TWIST_LAT, mode="mixed", scene_all=True,
                 self_ko=SELF_KO, self_margin=0.02, hand_margin=None):
        self.reach, self.support = reach, support
        self.hand_margin = float(ko_margin if hand_margin is None else hand_margin)
        o = support
        sup = ([f"{o}_{j}" for j in SS.LOW_ARM] + [f"{o}_{j}" for j in arm_dofs]) if support else []
        cl = {"w": 0.0, "self": False, "scene": False, "arm_dofs": tuple(arm_dofs),
              "spine_dofs": tuple(spine_dofs) + tuple(sup)}
        super().__init__(ctx, reach, mode, clear=cl)
        m = self.m
        if hand_pose:                                   # the planned finger pose (the hand lane sets it in the sim)
            for n, v in hand_pose.items():
                self.q0[int(m.jnt_qposadr[m.joint(n).id])] = float(v)
            self.d.qpos[:] = self.q0
        self.n_sup = len(sup)
        # the working point: (body, local offset); default the reach palm centre
        if point is None:
            point = (f"{SIDE_LINK[reach]}Hand", SS.PALM_LOCAL[reach])
        self.pt_b, self.pt_off = m.body(point[0]).id, np.asarray(point[1], float)
        # orient: {"body": name, "local": dir, "world": dir, "w": weight} (several allowed as a list)
        self.orient = [orient] if isinstance(orient, dict) else list(orient or [])
        for o_ in self.orient:
            o_["_b"] = m.body(o_["body"]).id
        self.sup_b = m.body(f"{SIDE_LINK[support]}Hand").id if support else None
        self.sup_normal_w = float(sup_normal_w)
        self.keepout_init(obst, ko_bodies, ko_w, ko_margin, scene_geoms, scene_all)
        # the reach hand vs the shell geoms it must not touch (the control itself is not listed)
        pre = f"{SIDE_LINK[reach]}Hand"
        self.hs_g = [g for g in range(m.ngeom) if m.geom_contype[g] and int(m.geom_type[g]) in (3, 7)
                     and m.body(int(m.geom_bodyid[g])).name.startswith(pre)]          # capsules / hulls (no pad dots)
        self.hs_sg = [m.geom(g).id if isinstance(g, str) else int(g) for g in hand_scene]
        # self keep-out: the reach arm's upper arm / forearm colliders vs the trunk, thighs and head (distance, the start
        # state not excused: the folded arm was trapped between belly and thigh in runs r3-r8, 250-510 N)
        self.self_margin = float(self_margin)
        self.self_pairs = []
        if self_ko:
            L_ = SIDE_LINK[reach]
            col = lambda b: [g for g in range(m.ngeom) if m.geom_contype[g] and int(m.geom_bodyid[g]) == m.body(b).id]
            for ab in (f"{L_}Arm", f"{L_}ForeArm"):
                ag = col(ab)
                og = [g for b in self_ko for g in col(b)]
                self.self_pairs.append((ab, [(a, o) for a in ag for o in og]))

    def point(self) -> np.ndarray:
        return self.d.xpos[self.pt_b] + self.d.xmat[self.pt_b].reshape(3, 3) @ self.pt_off

    def palm(self) -> np.ndarray:                      # the base residual's hand target uses palm(): the working point
        return self.point()

    def sup_palm(self) -> np.ndarray:
        return self.d.xpos[self.sup_b] + self.d.xmat[self.sup_b].reshape(3, 3) @ SS.PALM_LOCAL[self.support]

    def palms(self) -> dict:
        out = {self.reach: self.point()}
        if self.support:
            out[self.support] = self.sup_palm()
        return out

    def arm_idx(self) -> list:
        n_r = len([n for n in self.names_more if n.startswith(self.reach + "_")])
        return [9, 10, 11] + [self.i_more + k for k in range(n_r)] + \
            [self.i_more + len(self.names_more) - self.n_sup + k for k in range(self.n_sup)]

    def clear_by_body(self) -> dict:
        """Report only: the smallest distance (m) of each keep-out body to the listed scene geoms."""
        import mujoco
        ft = np.zeros(6)
        out = {}
        for g in self.ko_g + self.ko_mg:
            bn = self.m.body(int(self.m.geom_bodyid[g])).name
            for sg in self.ko_sg:
                v = mujoco.mj_geomDistance(self.m, self.d, int(g), int(sg), 0.30, ft)
                out[bn] = min(out.get(bn, 1.0), float(v))
        return out

    def self_clear(self) -> dict:
        import mujoco
        ft = np.zeros(6)
        return {ab: min([mujoco.mj_geomDistance(self.m, self.d, a, o, 0.10, ft) for a, o in prs] or [1.0])
                for ab, prs in self.self_pairs}

    def hand_clear(self) -> float:
        if not self.hs_sg:
            return 1.0
        import mujoco
        ft = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.m, self.d, g, s, 0.10, ft) for g in self.hs_g for s in self.hs_sg)

    def residual(self, x, target, com_ap, w_hand=30.0, w_reg=0.05, x_nom=None):
        tR = target[0]
        r = list(super().residual(x, tR, com_ap, w_hand, w_reg, x_nom))
        if self.support:
            tS = target[1]
            r += list(w_hand * (self.sup_palm() - np.asarray(tS, float)))
            R = self.d.xmat[self.sup_b].reshape(3, 3)
            r += list(self.sup_normal_w * (-R[:, 2] - np.array([0.0, 0.0, -1.0])))     # palm down on the rim
        for o_ in self.orient:
            R = self.d.xmat[o_["_b"]].reshape(3, 3)
            v = R @ np.asarray(o_["local"], float)
            v = v / max(np.linalg.norm(v), 1e-9)
            r += list(float(o_["w"]) * (v - np.asarray(o_["world"], float)))
        if self.hs_sg:
            r.append(self.ko_w * max(0.0, self.hand_margin - self.hand_clear()))
        if self.self_pairs:
            r += [self.ko_w * max(0.0, self.self_margin - v) for v in self.self_clear().values()]
        return np.r_[r, self.keepout_residual()]


def solve(pl, targets, com_ap, x_init=None, w_hand=30.0, free=None):
    r = LR2.solve(pl, targets, com_ap, x_init=x_init, w_hand=w_hand, free=free)
    r["hand_clear_m"] = pl.hand_clear()
    r["self_clear_m"] = min(pl.self_clear().values()) if pl.self_pairs else 1.0
    r["orient_err_deg"] = []
    for o_ in pl.orient:
        R = pl.d.xmat[o_["_b"]].reshape(3, 3)
        v = R @ np.asarray(o_["local"], float)
        v = v / max(np.linalg.norm(v), 1e-9)
        r["orient_err_deg"].append(round(math.degrees(math.acos(float(np.clip(v @ np.asarray(o_["world"]), -1, 1)))), 1))
    return r


def _minjerk(a: float) -> float:
    return M.minjerk(a)


class RimReach(SS.LowReach):
    """Plan + run a supported reach over a rim (module docstring). Arguments:
      reach / support: the reaching side ("L"/"R") and the support side (None = no support hand);
      point: (body, local offset) of the reach hand's working point; orient: RimReachPlanner orient terms;
      hand_pose: {joint: rad} planned finger pose; hand_cmd: {actuator: rad} the same pose as hand-lane targets
        (blended in over the first segment's first half);
      segments: [{"knots": [{"L": xyz, "R": xyz}, ...], "T": s or None, "dwell": s, "n": waypoints per knot leg}];
        the first segment starts from where the hands are; the support side's knots are the support palm's (a press
        depth below the rim top for the last ones); a side missing from a knot keeps its previous point;
      lean: COM shift (m) ahead of the quiet reference, ramped over the first segment;
      correct_after: index of the segment after which the reach arm is corrected (arm-only, from the measured
        posture, corr_iters x corr_period s, gain corr_gain), the correction carried into the later segments.
    Claims legs, trunk, both arms and the reach hand. DONE settle s after the last segment."""

    def __init__(self, segments, reach="L", support="R", point=None, orient=None, hand_pose=None, hand_cmd=None,
                 lean=0.0, scene_geoms=(), hand_scene=(), obst=(), ko_bodies=KO_DEFAULT, ko_margin=0.012,
                 arm_dofs=ARM_DOFS, spine_dofs=LR2.SPINE_TWIST_LAT, mode="mixed", correct_after=0, corr_iters=3,
                 corr_period=0.6, corr_gain=0.6, corr_clip=0.2, settle=0.4, support_stiff=None,
                 stiff_window=(0.2, 0.5), hand_margin=None, self_margin=0.02, name="rim_reach"):
        super().__init__(reach, None, None, 1, settle, None, False, True, name)
        self.reach, self.support = reach, support
        self.segments = [dict(s) for s in segments]
        self.pkw = dict(reach=reach, support=support, point=point, orient=orient, hand_pose=hand_pose, obst=obst,
                        scene_geoms=scene_geoms, ko_bodies=ko_bodies, ko_margin=ko_margin, hand_scene=hand_scene,
                        arm_dofs=arm_dofs, spine_dofs=spine_dofs, mode=mode, hand_margin=hand_margin,
                        self_margin=self_margin)
        self.hand_cmd = dict(hand_cmd or {})
        # support_stiff: the support arm's stiffness channel (body.STIFFNESS_GROUPS, 0.2-1.5) while it rests on the
        # rim (ramped 1 -> s over stiff_window of the first segment's time): the propped hand then carries about the
        # arm's own weight instead of a position servo's press (a stiff press moved the required COP behind the heels:
        # step_back, runs r1 / r2)
        self.support_stiff, self.stiff_window = support_stiff, tuple(stiff_window)
        self.lean = float(lean)
        self.correct_after = correct_after
        self.corr_iters, self.corr_period, self.corr_gain, self.corr_clip = int(corr_iters), float(corr_period), \
            float(corr_gain), float(corr_clip)
        self.claims = ("legs", "trunk", f"{reach}_arm", f"{reach}_hand") + ((f"{support}_arm",) if support else ()) \
            + ((f"{support}_hand",) if support and any(k.startswith(support + "_") for k in self.hand_cmd) else ())

    def planner(self, ctx):
        return RimReachPlanner(ctx, **self.pkw)

    def start(self, ctx):
        pl = self.planner(ctx)
        ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
        self.ref = float(ref[0]) if ref is not None else pl.com_ap()
        self.h = SS.com_height(ctx)
        self.ank0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in SS.ANKLES}
        sides = [self.reach] + ([self.support] if self.support else [])
        cur = {s: v.copy() for s, v in pl.palms().items()}
        x = pl.x0()
        self.seg_paths, self.rows, self.seg_len = [], [], []
        for si, seg in enumerate(self.segments):
            knots = [dict(cur)]
            for kn in seg["knots"]:
                knots.append({s: np.asarray(kn.get(s, knots[-1][s]), float) for s in sides})
            self.seg_len.append(sum(max(float(np.linalg.norm(b[s] - a[s])) for s in sides)
                                    for a, b in zip(knots, knots[1:])))
            n = int(seg.get("n", 5))
            path = []
            nleg = len(knots) - 1
            for i in range(nleg):
                for k in range(1, n + 1):
                    a = k / n
                    tg = tuple((1 - a) * knots[i][s] + a * knots[i + 1][s] for s in sides)
                    f = (i + a) / nleg if si == 0 else 1.0
                    com = self.ref + self.lean * f
                    r = solve(pl, tg, com, x_init=x)
                    x = r["x"]
                    q = dict(r["targets"])
                    q["__lean"] = self.lean * f
                    path.append(q)
                    cb = pl.clear_by_body()
                    wb = min(cb, key=cb.get) if cb else None
                    self.rows.append({"seg": si, "leg": i, "k": k, "worst_body": wb,
                                      "worst_body_mm": round(1e3 * cb[wb], 1) if wb else None, **{f"err{s}_mm": round(1e3 * r["err_m"][s], 1)
                                                                     for s in sides},
                                      "clear_mm": round(1e3 * r["clear_min_m"], 1),
                                      "hand_clear_mm": round(1e3 * r["hand_clear_m"], 1),
                                      "self_clear_mm": round(1e3 * r["self_clear_m"], 1),
                                      "orient_deg": r["orient_err_deg"], "com": round(r["com_ap"], 4)})
            self.seg_paths.append(path)
            cur = knots[-1]
        names = list(self.seg_paths[0][0])
        q0 = {n: (float(ctx.cmd.targets[ctx.cmd.index[n]]) if n != "__lean" else 0.0) for n in names}
        self.seg_paths[0] = [q0] + self.seg_paths[0]
        for si in range(1, len(self.seg_paths)):
            self.seg_paths[si] = [self.seg_paths[si - 1][-1]] + self.seg_paths[si]
        self.T_seg = []
        for si, seg in enumerate(self.segments):           # LowReach's pace rule: 1.6 s + 1.5 s/m of palm path
            self.T_seg.append(float(seg["T"]) if seg.get("T") else 1.6 + 1.5 * self.seg_len[si])
        self.dwell = [float(s.get("dwell", 0.0)) for s in self.segments]
        self.hand0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.hand_cmd}
        self.t0 = float(ctx.t)
        self.k_seg, self.t_seg0 = 0, self.t0
        self.corr_sum, self._corr_done, self._corr_list = {}, False, []
        self._s_cache = {}
        self.t_expected_end = self.t0 + sum(self.T_seg) + sum(self.dwell) + self.corr_iters * self.corr_period
        ctx.mark(skill=self.name, event="rim_reach_plan", ref=round(self.ref, 4), lean=self.lean,
                 T=[round(t, 2) for t in self.T_seg], rows=self.rows[-4:],
                 worst_clear_mm=min(r["clear_mm"] for r in self.rows),
                 worst_err_mm=max(max(v for k, v in r.items() if k.startswith("err")) for r in self.rows))

    def _qpath(self, si, u):
        P = self.seg_paths[si]
        if si not in self._s_cache:
            keys = [k for k in P[0] if k != "__lean"]
            A = np.array([[q[k] for k in keys] for q in P])
            seg = np.linalg.norm(np.diff(A, axis=0), axis=1)
            self._s_cache[si] = np.r_[0.0, np.cumsum(seg)] / max(float(seg.sum()), 1e-9)
        s = self._s_cache[si]
        n = len(P) - 1
        f = float(np.clip(u, 0.0, 1.0))
        i = int(np.clip(np.searchsorted(s, f, side="right") - 1, 0, n - 1))
        a = float(np.clip((f - s[i]) / max(s[i + 1] - s[i], 1e-9), 0.0, 1.0))
        return {k: (1 - a) * P[i][k] + a * P[i + 1][k] for k in P[0]}

    def _apply(self, ctx, q):
        lean = q.pop("__lean", 0.0)
        for k, v in q.items():
            ctx.cmd.set(k, v + self.corr_sum.get(k, 0.0))
        for n in SS.ANKLES:
            ctx.cmd.set(n, self.ank0[n] - lean / max(self.h, 0.5))
        self._last_q = q
        self._last_lean = lean

    def _correction_arm(self, ctx) -> dict:
        try:
            pl = self.planner(ctx)
            sides = [self.reach] + ([self.support] if self.support else [])
            tg_last = self.segments[self.correct_after]["knots"][-1]
            tg = tuple(np.asarray(tg_last.get(s, pl.palms()[s]), float) for s in sides)
            e0 = float(np.linalg.norm(pl.palms()[self.reach] - tg[0]))
            free = [9, 10, 11] + [pl.i_more + k for k, n in enumerate(pl.names_more) if n.startswith(self.reach + "_")]
            if self.support:            # the support palm keeps its measured place (its target = where it is)
                tg = (tg[0], pl.palms()[self.support].copy())
            r = solve(pl, tg, self.ref + self.lean, free=free)
            meas = {n: float(pl.q0[pl.qa[n]]) for n in r["targets"]}
            dq = {n: float(np.clip(self.corr_gain * (r["targets"][n] - meas[n]), -self.corr_clip, self.corr_clip))
                  for n in r["targets"] if n.startswith(self.reach + "_")}
            ctx.mark(skill=self.name, event="rim_reach_correct", err_mm=round(1e3 * e0, 1),
                     dq_deg={k: round(math.degrees(v), 1) for k, v in dq.items() if abs(v) > 0.01})
            return dq
        except Exception as ex_:                             # noqa: BLE001
            ctx.mark(skill=self.name, event="rim_reach_correct", error=repr(ex_)[:160])
            return {}

    def step(self, ctx) -> Status:
        t = float(ctx.t) - self.t_seg0
        si = self.k_seg
        T, dw = self.T_seg[si], self.dwell[si]
        q = self._qpath(si, _minjerk(t / T))
        if si == 0 and self.support and self.support_stiff is not None:
            a0, a1 = self.stiff_window
            w = _minjerk((t / T - a0) / max(a1 - a0, 1e-3))
            ctx.cmd.stiff(f"{self.support}_arm", 1.0 + w * (float(self.support_stiff) - 1.0))
        if si == 0 and self.hand_cmd:
            w = _minjerk(t / max(0.5 * T, 1e-3))
            for n, v in self.hand_cmd.items():
                ctx.cmd.set(n, self.hand0[n] + w * (v - self.hand0[n]))
        # arm-only corrections after segment correct_after: corr_iters steps, corr_period apart, during its dwell
        extra = 0.0
        if si == self.correct_after and self.correct and t >= T:
            te = t - T
            k = min(int(te // self.corr_period), self.corr_iters - 1)
            while len(self._corr_list) <= k:
                prev = dict(self.corr_sum)
                d = self._correction_arm(ctx)
                self._corr_list.append(d)
                self._corr_prev = prev
                self._corr_t0 = te
            # blend the newest step in over the period
            last = self._corr_list[-1]
            w = _minjerk((te - (len(self._corr_list) - 1) * self.corr_period) / self.corr_period)
            self.corr_sum = {n: self._corr_prev.get(n, 0.0) + w * last.get(n, 0.0)
                             for n in set(self._corr_prev) | set(last)}
            extra = self.corr_iters * self.corr_period
        self._apply(ctx, q)
        if t >= T + max(dw, extra):
            if si + 1 < len(self.segments):
                if si == self.correct_after and self._corr_list:
                    last = self._corr_list[-1]
                    self.corr_sum = {n: self._corr_prev.get(n, 0.0) + last.get(n, 0.0)
                                     for n in set(self._corr_prev) | set(last)}
                self.k_seg += 1
                self.t_seg0 = float(ctx.t)
                return Status.RUNNING
            if t >= T + max(dw, extra) + self.settle:
                path = []
                for P in self.seg_paths:
                    path += [{k: (v + self.corr_sum.get(k, 0.0)) for k, v in qq.items()} for qq in P]
                path[0] = {k: (v - self.corr_sum.get(k, 0.0)) if k != "__lean" else v for k, v in path[0].items()}
                ctx.blackboard["low_reach_path"] = path
                ctx.blackboard["low_reach_T"] = float(sum(self.T_seg))
                ctx.blackboard["rim_reach_h"] = self.h
                ctx.blackboard["rim_reach_ank0"] = self.ank0
                ctx.blackboard["rim_reach_support_stiff"] = self.support_stiff
                return Status.DONE
        return Status.RUNNING


class RimRise(Skill):
    """Back along RimReach's stored path, reversed (out over the rim), the lean undone along it; the rise lean
    (lean_mm, Rise2's 10 mm) over the second half. T default: the stored sweep time + 0.3 s."""

    def __init__(self, reach="L", support="R", T=None, settle=0.6, lean_mm=LR2.RISE2_LEAN_MM, hand_open=None,
                 resume=None, name="rim_rise"):
        self.T, self.settle, self.lean_mm, self.name = T, float(settle), float(lean_mm), name
        # resume (opt-in; None = the whole stored path reversed): an index into the stored path; the rise goes
        # from the current posture straight to path[resume] and then back along path[resume..0]. With a final
        # "release" segment in RimReach (e.g. the hooked finger slid out from under a raised lever), resume = the
        # over-rim knot (knot k of segment 0 -> k * n) skips replaying the lift / lever part in reverse
        self.resume = None if resume is None else int(resume)
        self.hand_open = dict(hand_open or {})
        self.claims = ("legs", "trunk", f"{reach}_arm", f"{reach}_hand") + ((f"{support}_arm",) if support else ()) \
            + ((f"{support}_hand",) if support and any(k.startswith(support + "_") for k in self.hand_open) else ())

    def start(self, ctx):
        path = ctx.blackboard.get("low_reach_path")
        if not path:
            raise RuntimeError("RimRise needs a RimReach before it")
        if self.resume is not None:
            path = list(path[:self.resume + 1]) + [path[-1]]
        cur = {n: (float(ctx.cmd.targets[ctx.cmd.index[n]]) if n != "__lean" else path[-1].get("__lean", 0.0))
               for n in path[0]}
        self.path = [cur] + list(reversed(path[:-1]))
        self.h = float(ctx.blackboard.get("rim_reach_h", 0.9))
        self.ank0 = dict(ctx.blackboard.get("rim_reach_ank0"))
        self.T_run = float(self.T) if self.T else float(ctx.blackboard.get("low_reach_T", 2.5)) + 0.3
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T_run + self.settle
        self.hand0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.hand_open}
        self.s_sup = ctx.blackboard.get("rim_reach_support_stiff")
        self.sup_side = next((c[0] for c in self.claims if c.endswith("_arm") and c != self.claims[2]), None)
        keys = [k for k in self.path[0] if k != "__lean"]
        A = np.array([[q[k] for k in keys] for q in self.path])
        seg = np.linalg.norm(np.diff(A, axis=0), axis=1)
        self._s = np.r_[0.0, np.cumsum(seg)] / max(float(seg.sum()), 1e-9)

    def step(self, ctx) -> Status:
        tt = float(ctx.t) - self.t0
        u = _minjerk(tt / self.T_run)
        P, s = self.path, self._s
        n = len(P) - 1
        i = int(np.clip(np.searchsorted(s, u, side="right") - 1, 0, n - 1))
        a = float(np.clip((u - s[i]) / max(s[i + 1] - s[i], 1e-9), 0.0, 1.0))
        q = {k: (1 - a) * P[i][k] + a * P[i + 1][k] for k in P[0]}
        lean = q.pop("__lean", 0.0)
        for k, v in q.items():
            ctx.cmd.set(k, v)
        w = _minjerk((tt / self.T_run - 0.4) / 0.5) * (1.0 - _minjerk((tt - self.T_run) / max(self.settle, 0.3)))
        for nm in SS.ANKLES:
            ctx.cmd.set(nm, self.ank0[nm] - (lean + w * 1e-3 * self.lean_mm) / max(self.h, 0.5))
        if self.s_sup is not None and self.sup_side:
            w = _minjerk((tt / self.T_run) / 0.3)
            ctx.cmd.stiff(f"{self.sup_side}_arm", float(self.s_sup) + w * (1.0 - float(self.s_sup)))
        if self.hand_open:
            wh = _minjerk((tt / self.T_run - 0.5) / 0.4)
            for nm, v in self.hand_open.items():
                ctx.cmd.set(nm, self.hand0[nm] + wh * (v - self.hand0[nm]))
        return Status.DONE if tt >= self.T_run + self.settle else Status.RUNNING
