"""Reactive turning strokes with a re-grip (2026-12-02). Opt-in; no plan uses it unless it imports it.

RatchetTurn(side, obj, counter, axis_fn, hand_closed, hand_open, sense=+1, target_deg=360, ...)
    One hand turns `obj` about an axis relative to `counter` (held by the other hand or fixed) in repeated strokes:
      close   hand to `hand_closed` (grip effort on) until the hand presses obj with >= F_grip N (contact gate);
      turn    the wrist pose rotated about the axis (o, d) by sense x the stroke's amplitude, as ONE joint path planned
              at the stroke's start from the commanded posture (IK chain, natural-range box `joint_box`: the stroke ends
              at the last knot inside the box / IK tolerance; that is the measured "forearm range" limit), optionally
              pressed `push_m` along `push_dir`; ends early when the net angle reaches the target;
      release the hand opens to `hand_open` with the arm still, until the hand's force on obj is < F_free;
      return  ONE blended joint path, hand open: retreat (`retreat_fn` or radially away from the axis) -> rotate back
              about the axis -> the re-grip pose -> in; the re-grip pose is the start pose rotated by the MEASURED turn
              of obj since the first grip, wrapped by the object's symmetry `sym_deg` (None = a round part: re-grip at
              the start pose); then close again.
    The net angle is read every tick from the object quaternions: the rotation of obj relative to counter, projected on
    the axis, unwrapped, times `sense` (so it grows when the turn succeeds). Per stroke it logs the hand's turn, the
    object's gain while gripped (slip = 1 - gain / hand turn), the drag-back while released, and the counter's own turn
    (its world rotation about the axis). Blackboard: ratchet_<obj> = {"net_deg", "strokes", "log"}. Status DONE with the
    hand closed on obj when net >= target_deg - tol_deg, FAILED after max_strokes or timeout_s.
Reads only obs (object poses, contacts) and the private kinematics; names no task.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import grip_effort

from _lib import finehand as FH

# natural ranges (deg) checked on the stroke knots: Ryu 1991 wrist, Morrey 1981 supination 50, pronation ~70
NATURAL = {"wrist_flex": (-60.0, 54.0), "wrist_dev": (-17.0, 40.0), "forearm_pron": (-50.0, 70.0)}


def rel_axis_increment(Ro_prev, Rc_prev, Ro, Rc, d):
    """Increment (rad) of obj's rotation relative to counter, about world axis d, between two ticks."""
    rel0, rel1 = Rc_prev.T @ Ro_prev, Rc.T @ Ro
    dR = rel1 @ rel0.T                                  # in the counter frame
    from scipy.spatial.transform import Rotation as Rot
    rv = Rc @ Rot.from_matrix(dR).as_rotvec()           # to world
    return float(rv @ d)


def own_axis_increment(R_prev, R, d):
    from scipy.spatial.transform import Rotation as Rot
    return float(Rot.from_matrix(R @ R_prev.T).as_rotvec() @ d)


class RatchetTurn(Skill):
    name = "ratchet_turn"

    def __init__(self, side, obj, counter, axis_fn, hand_closed, hand_open, *, sense=+1, target_deg=360.0,
                 stroke_deg=90.0, n_knots=6, stroke_T=0.7, close_T=0.25, open_T=0.2, return_T=0.7, retreat_m=0.012,
                 retreat_fn=None, F_grip=1.0, F_free=0.15, ko_fn=None, sym_deg=None, push_m=0.0, push_dir=None,
                 effort=1.0, joint_box=NATURAL, margin_deg=2.0, ik_tol_m=0.004, min_stroke_deg=15.0, max_strokes=40,
                 timeout_s=120.0, tol_deg=1.0, close_timeout_s=1.0, hold_s=0.05, regrip_window=None,
                 on_mark=None, name=None):
        self.side, self.obj, self.counter, self.axis_fn = side, obj, counter, axis_fn
        self.hc, self.ho = hand_closed, hand_open
        self.sense, self.target = float(np.sign(sense) or 1.0), float(target_deg)
        self.stroke_deg, self.n_knots, self.stroke_T = float(stroke_deg), int(n_knots), float(stroke_T)
        self.close_T, self.open_T, self.return_T = float(close_T), float(open_T), float(return_T)
        self.retreat_m, self.retreat_fn = float(retreat_m), retreat_fn
        self.F_grip, self.F_free, self.ko_fn = float(F_grip), float(F_free), ko_fn
        self.sym, self.push_m, self.push_dir, self.effort = sym_deg, float(push_m), push_dir, float(effort)
        self.box, self.margin = dict(joint_box or {}), float(margin_deg)
        self.ik_tol, self.min_stroke = float(ik_tol_m), float(min_stroke_deg)
        self.max_strokes, self.timeout_s, self.tol = int(max_strokes), float(timeout_s), float(tol_deg)
        self.close_timeout, self.hold_s = float(close_timeout_s), float(hold_s)
        # regrip_window: (lo, hi) deg of the re-grip rotation about the axis relative to the first grip pose (the arc in
        # which a re-grip pose is reachable); a symmetric part re-grips at the image nearest the middle of it
        self.window = regrip_window
        self.on_mark = on_mark
        self.claims = (f"{side}_arm", f"{side}_hand")
        if name:
            self.name = name

    # -- measurement -------------------------------------------------------------------------------------------
    def _R(self, c, nm):
        return np.asarray(c.scene.obj(nm).R, float)

    def _hq(self, c, which):
        q = which(c) if callable(which) else which
        return dict(q)

    def _force(self, c):
        return FH.link_force(c, self.side, self.obj)

    def _track(self, c):
        o, d = self.axis_fn(c)
        Ro = self._R(c, self.obj)
        Rc = self._R(c, self.counter) if self.counter else np.eye(3)
        if self.prev is not None:
            Rop, Rcp = self.prev
            self.net += self.sense * math.degrees(rel_axis_increment(Rop, Rcp, Ro, Rc, d))
            self.obj_turn += math.degrees(own_axis_increment(Rop, Ro, d))
            if self.counter:
                self.counter_turn += math.degrees(own_axis_increment(Rcp, Rc, d))
        self.prev = (Ro, Rc)
        self.maxnet = max(self.maxnet, self.net)
        return o, d

    def mark(self, c, ev, **kw):
        c.mark(skill=self.name, event=ev, **kw)
        if self.on_mark:
            self.on_mark(c, ev, kw)

    # -- kinematics --------------------------------------------------------------------------------------------
    def _wrist_cmd(self, c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        W = k.wrist(self.side)
        p, R = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
        k.sync(c.obs["mj_qpos"])
        return p, R

    def _in_box(self, q):
        for n, v in q.items():
            suf = n[2:]
            if suf in self.box:
                lo, hi = self.box[suf]
                x = math.degrees(v)
                if x < lo + self.margin or x > hi - self.margin:
                    return False, f"{suf} {x:.0f}"
        return True, ""

    def _chain(self, c, poses, hq, check=True):
        """IK chain from the commanded posture; stops at the first knot off tolerance / outside the box."""
        ko = self.ko_fn(c) if self.ko_fn else FH.keep_outs(c, self.side)
        out, sd, why = [], None, ""
        for P in poses:
            so = FH.solve(c, self.side, P, hq, ko, seed=sd, restarts=False, trunk=False)
            q = {k: float(v) for k, v in FH.arm_q(so, self.side, hq).items() if k.split("_")[0] not in ("Spine1", "Spine2", "Chest")}
            if so.pos_err_m > self.ik_tol:
                why = f"ik {so.pos_err_m * 1e3:.1f} mm"; break
            if check:
                ok, w = self._in_box(q)
                if not ok:
                    why = w; break
            out.append(q); sd = dict(so.targets)
        return out, why

    def _rot_pose(self, p, R, o, d, ang_deg, off=None):
        Rr = FH.rot_about(d, math.radians(ang_deg))
        pp = o + Rr @ (p - o)
        if off is not None:
            pp = pp + off
        return Pose(pp, Rr @ R)

    # -- phases -----------------------------------------------------------------------------------------------
    def start(self, c):
        self.t0 = c.t
        self.prev, self.net, self.maxnet, self.obj_turn, self.counter_turn = None, 0.0, 0.0, 0.0, 0.0
        self._track(c)
        self.base = self._wrist_cmd(c)            # the first grip's wrist pose (commanded)
        self.obj_turn0 = 0.0
        self.k, self.log, self.sub = 0, [], None
        self.cur_rot = 0.0                        # the current grip's rotation about the axis vs the base pose (deg)
        self._begin_close(c)

    def _begin_close(self, c):
        self.phase, self.tp = "close", c.t
        self.sub = FH.HandTo(self.side, self._hq(c, self.hc), T=self.close_T)
        self.sub.start(c)

    def _begin_turn(self, c):
        o, d = self.axis_fn(c)
        p, R = self._wrist_cmd(c)
        hq = self._hq(c, self.hc)
        amp = self.stroke_deg
        if self.window is not None:
            amp = min(amp, max(0.0, self.window[1] - self.cur_rot))
        angs = np.linspace(0.0, amp, self.n_knots)[1:]
        pdir = (self.push_dir(c) if callable(self.push_dir) else (self.push_dir if self.push_dir is not None else d))
        poses = [self._rot_pose(p, R, o, d, self.sense * a, off=self.push_m * min(1.0, 2.0 * a / amp) * np.asarray(pdir, float))
                 for a in angs]
        q, why = self._chain(c, poses, hq)
        got = float(angs[len(q) - 1]) if q else 0.0
        self.st = {"k": self.k, "t": round(c.t, 2), "net0": self.net, "obj0": self.obj_turn, "cnt0": self.counter_turn,
                   "hand": got, "limit": why, "rot0": self.cur_rot}
        if q:
            js = ("forearm_pron", "wrist_flex", "wrist_dev")
            self.st["j"] = {j: [round(math.degrees(x[f"{self.side}_{j}"])) for x in (q[0], q[-1])] for j in js if f"{self.side}_{j}" in q[0]}
        if got < self.min_stroke:
            self.mark(c, "no_stroke", hand=got, why=why, rot=round(self.cur_rot, 1))
            self.phase = "fail"; return
        T = self.stroke_T * max(0.4, got / max(self.stroke_deg, 1e-6))
        self.sub = FH.JointPath(self.side, [dict(x, **hq) for x in q], T, hold_s=0.0, name="ratchet_stroke")
        self.sub.start(c)
        self.phase, self.tp = "turn", c.t
        self.cur_rot += got

    def _begin_release(self, c):
        self.st["gain"] = self.net - self.st["net0"]
        self.st["slip"] = 1.0 - self.st["gain"] / max(self.st["hand"], 1e-6)
        self.st["netA"] = self.net
        self.phase, self.tp = "release", c.t
        self.sub = FH.HandTo(self.side, self._hq(c, self.ho), T=self.open_T)
        self.sub.start(c)

    def _regrip_rot(self):
        """The next grip's rotation vs the base pose: the object's measured turn, wrapped by its symmetry."""
        if self.sym is None:
            return float(self.window[0]) if self.window is not None else 0.0
        turn = self.sense * (self.obj_turn - self.obj_turn0)      # the object's turn, in the stroke sense (deg)
        if self.window is None:
            return turn - round(turn / self.sym) * self.sym
        lo, hi = self.window
        imgs = [turn - k * self.sym for k in range(-8, 9)]
        ok = [r for r in imgs if lo <= r <= hi - self.min_stroke]
        return min(ok) if ok else min(imgs, key=lambda r: abs(r - lo))

    def _begin_return(self, c):
        o, d = self.axis_fn(c)
        p, R = self._wrist_cmd(c)
        hq = self._hq(c, self.ho)
        off = self.retreat_fn(c, p, o, d) if self.retreat_fn else None
        if off is None:
            r = (p - o) - ((p - o) @ d) * d
            off = self.retreat_m * r / max(np.linalg.norm(r), 1e-9)
        nxt = self._regrip_rot()
        back = nxt - self.cur_rot                  # deg about the axis (signed in the turn sense frame)
        n = max(2, int(abs(back) // 25) + 2)
        poses = [Pose(p + off, R)]
        for j in range(1, n + 1):
            poses.append(self._rot_pose(p, R, o, d, self.sense * back * j / n, off=off))
        bp, bR = self.base
        P_in = self._rot_pose(bp, bR, o, d, self.sense * nxt)
        poses[-1] = Pose(np.asarray(P_in.p, float) + off, np.asarray(P_in.R, float))
        poses.append(P_in)
        q, why = self._chain(c, poses, hq, check=False)
        if len(q) < len(poses):
            self.mark(c, "return_ik", why=why, n=len(q), of=len(poses))
            if not q:
                self.phase = "fail"; return
        self.st["regrip_rot"] = round(nxt, 1)
        self.cur_rot = nxt
        self.sub = FH.JointPath(self.side, [dict(x, **hq) for x in q], self.return_T, hold_s=0.0, name="ratchet_return")
        self.sub.start(c)
        self.phase, self.tp = "return", c.t

    def _end_stroke(self, c):
        st = self.st
        st["drag"] = self.net - st["netA"]
        st["cnt"] = self.counter_turn - st["cnt0"]
        st["net"] = self.net
        st = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in st.items()}
        self.log.append(st)
        self.mark(c, "stroke", **st)
        self.k += 1

    def _bb(self, c):
        c.blackboard[f"ratchet_{self.obj}"] = {"net_deg": self.net, "max_deg": self.maxnet, "strokes": self.k,
                                               "counter_deg": self.counter_turn, "log": self.log, "phase": self.phase}

    def step(self, c):
        self._track(c)
        self._bb(c)
        if c.t - self.t0 > self.timeout_s:
            self.mark(c, "timeout", net=round(self.net, 1)); return Status.FAILED
        ph = self.phase
        if ph == "fail":
            return Status.FAILED
        if ph in ("close", "turn"):
            grip_effort(c, self.side, self.effort)
        st = self.sub.step(c) if self.sub is not None else Status.DONE
        F = self._force(c)
        if ph == "close":
            if (st == Status.DONE and F >= self.F_grip) or c.t - self.tp > self.close_T + self.close_timeout:
                if F < self.F_grip:
                    self.mark(c, "close_weak", F=round(F, 2))
                if self.maxnet >= self.target - self.tol:
                    self.phase = "done"; return Status.DONE
                if self.k >= self.max_strokes:
                    return Status.FAILED
                self._begin_turn(c)
        elif ph == "turn":
            if self.maxnet >= self.target - self.tol:
                self.st["gain"] = self.net - self.st["net0"]; self.st["early"] = True
                self.st["netA"] = self.net; self._end_stroke(c)
                self.sub = FH.HandTo(self.side, self._hq(c, self.hc), T=0.05)
                self.sub.start(c); self.phase = "done"
                return Status.DONE
            if st == Status.DONE:
                self._begin_release(c)
        elif ph == "release":
            if (st == Status.DONE and F <= self.F_free) or c.t - self.tp > self.open_T + 0.5:
                self.st["F_rel"] = round(F, 2)
                self._begin_return(c)
        elif ph == "return":
            if st == Status.DONE:
                self._end_stroke(c)
                self._begin_close(c)
        elif ph == "done":
            grip_effort(c, self.side, self.effort)
            return Status.DONE
        return Status.RUNNING

    def stop(self, c):
        self._bb(c)
