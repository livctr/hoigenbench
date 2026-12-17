"""sharpen_pencil v4 plan (2026-12-03). Scene v4: the pencil stands POINT-DOWN in the cup, the canister
sharpener stands on its end on the desk, hole up. Chain: R pinch near the pencil's upper (back) end -> lift out -> carry,
pencil vertical over the hole -> insert point-down -> push + RatchetTurn strokes (pencil stands in the cone while R
re-grips) -> draw out -> back into the cup point-down -> release -> home. L: pinch the standing sharpener's sides near the
top and hold it on the desk, then let go -> home. Knobs: env SN (JSON)."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa
from _lib import pickplace as PP  # noqa
from _lib import jointtakeoff as JT  # noqa
from _lib import squeeze as SQ  # noqa
from _lib.tipservo import TipServo  # noqa
from _lib.ratchet import RatchetTurn  # noqa
from _lib.jointhome import JointHome  # noqa
from hoigenbench.harness.policy import PlanPolicy  # noqa
from hoigenbench.skills.context import Skill, Status  # noqa
from hoigenbench.skills.executor import Plan, Step  # noqa
from hoigenbench.skills.kin import Pose  # noqa

SP = json.loads(os.environ.get("SN", "{}"))
HL = 0.095                                   # pencil half length (190 mm)
GTOP = SP.get("gtop", 0.050)                 # pick: grip this far below the pencil's top (back) end
WO, WC, NF = SP.get("wo", 0.045), SP.get("wc", 0.0), 2
PP.PinchShape.NATURAL_FRAC = SP.get("nfrac", 0.15)      # thumb CMC kept >= 15 % of its range off each stop
RNG = SP.get("rng", "natural")


def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def pen(c):
    o = c.scene.obj("pencil"); return np.asarray(o.pos, float), np.asarray(o.R, float)


def sharp(c):
    o = c.scene.obj("sharpener"); return np.asarray(o.pos, float), np.asarray(o.R, float)


def mark(c, ev, **kw):
    c.mark(skill="sn", event=ev, **kw)
    print(f"SN {c.t:6.2f} {ev} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def Rb(d):
    """A frame with x along d (the pencil's tip direction)."""
    ref = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
    e1 = unit(np.cross(d, ref)); return np.stack([d, e1, np.cross(d, e1)], 1)


ADL = {"wrist_flex": (-60, 54), "wrist_dev": (-17, 40), "forearm_pron": (-50, 70.5), "elbow_flex": (30, 130)}


class Policy(PlanPolicy):
    def build(self, info, ctx):
        S = ctx.blackboard.setdefault("sn", {})
        shp = lambda: PP.PinchShape.of(ctx, "R", in_range=RNG)
        shl = lambda: PP.PinchShape.of(ctx, "L", in_range=RNG)
        ko_r = lambda c: FH.keep_outs(c, "R", table=True, finger_table_m=0.0)
        ko_l = lambda c: FH.keep_outs(c, "L", table=True, finger_table_m=0.0)
        eff = lambda side, e=1.0: (lambda c: (PP.grip_effort(c, side, e), False)[1])
        g_loc = np.array([-(HL - GTOP), 0.0, 0.0])
        m = ctx.kin.m
        JR = {m.joint(j).name: np.degrees(m.jnt_range[j]) for j in range(m.njnt)}

        def judge(side, q, stopm=10.0):
            bad = []
            for n, v in q.items():
                if not n.startswith(side + "_") or n[2:].split("_")[0] not in ("shoulder", "elbow", "forearm", "wrist"):
                    continue
                x = math.degrees(v); lo, hi = JR.get(n, (-1e9, 1e9)); a, b = ADL.get(n[2:], (-1e9, 1e9))
                if x < a or x > b or min(x - lo, hi - x) < stopm:
                    bad.append(f"{n[2:]} {x:.0f}")
            return bad

        def wrist_pt(c, pt):
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist("R")
            return np.asarray(W.p, float) + np.asarray(W.R, float) @ pt, np.asarray(W.R, float)

        def bore(c):
            sp_, sR = sharp(c); b = c.scene.constants["objects"]["sharpener"]["bore"]
            return sp_ + sR @ np.asarray(b["opening_local"], float), unit(sR @ np.asarray(b["axis_local"], float))

        def inhand(c):                      # measured pencil-in-wrist: Rwp, tip in the wrist frame
            pp, pR = pen(c); Wp, WR = wrist_pt(c, np.zeros(3))
            return WR.T @ pR, WR.T @ (pp + HL * pR[:, 0] - Wp)

        def rpose(tip, d, psi, Rwp, tw):
            Rw = FH.rot_about(d, math.radians(psi)) @ Rb(d) @ Rwp.T
            return Pose(tip - Rw @ tw, Rw)

        HQ = lambda c: dict(S["hq"]) if "hq" in S else shp().q(WC, NF)

        # ---------------- R pick (the baked construction, pencil point-down: grip below the TOP end)
        def pick_wps(c):
            pp, pR = pen(c); d0 = pR[:, 0]
            g = pp + pR @ g_loc
            hq, ko = shp().q(WO, NF), ko_r(c)
            e1 = unit(np.cross(d0, [1.0, 0, 0])); e2 = np.cross(d0, e1)
            best = None
            for s in SP.get("ss", [-1.0]):
                for th in SP.get("ths", [150]):
                    a = math.cos(math.radians(th)) * e1 + math.sin(math.radians(th)) * e2
                    u = s * unit(np.cross(a, d0))
                    P = PP._wrist_pose(shp(), SP.get("wpt", 0.045), g, u, a)
                    R_ = np.asarray(P.R, float); pt = R_.T @ (g - np.asarray(P.p, float))
                    s0 = FH.solve(c, "R", Pose(g - R_ @ pt, R_), hq, ko, restarts=True, trunk=False)
                    T1 = {}
                    if s0.pos_err_m > 0.004:
                        s0 = FH.solve(c, "R", Pose(g - R_ @ pt, R_), hq, ko, restarts=True, trunk=True)
                        T1 = {n: float(v) for n, v in s0.targets.items() if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}
                    lean = sum(math.degrees(v) for n, v in T1.items() if n.endswith("flex"))
                    pre = g - SP.get("pre", 0.05) * a
                    sp = FH.solve(c, "R", Pose(pre - R_ @ pt, R_), hq, ko, seed=dict(s0.targets), restarts=False)
                    sc = max(s0.pos_err_m, sp.pos_err_m) * 1e3 + 0.5 * abs(lean)
                    mark(c, "cand", s=s, th=th, err=[round(s0.pos_err_m * 1e3, 1), round(sp.pos_err_m * 1e3, 1)], lean=round(lean),
                         bad=judge("R", s0.targets))
                    if best is None or sc < best[0]:
                        best = (sc, s, th, a, u, R_, pt, s0, sp, pre, T1)
            _, s, th, a, u, R_, pt, s0, sp, pre, T1 = best
            S.update(pt=pt, R=R_, a=a, u=u, d0=d0, trunk=T1, seed0=dict(s0.targets))
            via = np.array(SP.get("via", [g[0] - 0.03, -0.06, 0.92]))
            sv = FH.solve(c, "R", Pose(via - R_ @ pt, R_), hq, ko, seed=dict(sp.targets), restarts=False)
            cur = lambda c_: pen(c_)[0] + pen(c_)[1] @ g_loc
            return [{"p": via, "R": R_, "T": SP.get("vT", 1.0), "servo": 0, "seed": dict(sv.targets)},
                    {"p": pre, "R": R_, "T": SP.get("pT", 0.9), "servo": 1, "seed": dict(sp.targets)},
                    {"p": (lambda c_: cur(c_)), "R": R_, "T": SP.get("gT", 0.7), "servo": 2, "seed": dict(s0.targets)}]

        def sq_done(sk, c):
            S["hq"] = dict(sk.q); mark(c, "squeeze", **sk.reg.summary())

        # ---------------- lift out + carry to the pre-insert pose (one blended joint path)
        def carry_knots(c):
            Rwp, tw = inhand(c); S["Rwp"], S["tw"] = Rwp, tw
            pp, pR = pen(c); tip = pp + HL * pR[:, 0]
            Wp, WR = wrist_pt(c, np.zeros(3))
            hole, bax = bore(c)
            hq, ko = HQ(c), ko_r(c)
            up = -pR[:, 0]
            lift = SP.get("lift", 0.16)
            k1 = Pose(Wp + up * lift * 0.5, WR); k2 = Pose(Wp + up * lift, WR)
            s1 = FH.solve(c, "R", k1, hq, ko, seed=None, restarts=False)
            s2 = FH.solve(c, "R", k2, hq, ko, seed=dict(s1.targets), restarts=False)
            hpre = SP.get("hpre", 0.03)
            best = None
            for psi in SP.get("psis", list(range(0, 360, 15))):
                P_ = rpose(hole - bax * hpre, bax, psi, Rwp, tw)
                so = FH.solve(c, "R", P_, hq, ko, seed=dict(s2.targets), restarts=True)
                if so.pos_err_m > 0.003:
                    continue
                bad = judge("R", so.targets)
                arc, sd = 0, dict(so.targets)               # forward stroke arc from here (cutting sense = +about bax)
                for ph in range(10, 121, 10):
                    Pr = rpose(hole + bax * SP.get("dep", 0.020), bax, psi + ph, Rwp, tw)
                    sr = FH.solve(c, "R", Pr, hq, ko, seed=sd, restarts=False)
                    if sr.pos_err_m > 0.004 or judge("R", sr.targets, stopm=SP.get("stopm", 3.0)):
                        break
                    sd, arc = dict(sr.targets), ph
                sc = -arc + 30 * len(bad)
                mark(c, "psi", psi=psi, err=round(so.pos_err_m * 1e3, 1), arc=arc, bad=bad)
                if best is None or sc < best[0]:
                    best = (sc, psi, so, arc)
            _, psi, so, arc = best
            S["psi"] = psi
            mark(c, "carry_plan", psi=psi, arc=arc, tip=np.round(tip, 3).tolist(), hole=np.round(hole, 3).tolist())
            # a mid knot above the straight line so the low end clears the cup rim and the sharpener
            mid = FH.solve(c, "R", Pose(0.5 * (np.asarray(k2.p) + np.asarray(rpose(hole - bax * hpre, bax, psi, Rwp, tw).p)) + [0, 0, SP.get("mz", 0.03)],
                                         FH.rot_about(bax, 0.0) @ np.asarray(rpose(hole - bax * hpre, bax, psi, Rwp, tw).R)), hq, ko,
                           seed=dict(so.targets), restarts=False)
            S["q_pre"] = FH.arm_q(so, "R")
            return [FH.arm_q(s1, "R"), FH.arm_q(s2, "R"), FH.arm_q(mid, "R"), FH.arm_q(so, "R")]

        def ins_wps(c):
            Rwp, tw = inhand(c); S["tw"] = tw
            hole, bax = bore(c); psi = S["psi"]
            dep = SP.get("dep", 0.020) + SP.get("ipush", 0.004)
            P1 = rpose(hole - bax * SP.get("hpre", 0.03), bax, psi, Rwp, tw)
            P2 = rpose(hole + bax * dep, bax, psi, Rwp, tw)
            P3 = rpose(hole - bax * SP.get("hent", 0.004), bax, psi, Rwp, tw)
            return [{"p": hole - bax * SP.get("hpre", 0.03), "R": np.asarray(P1.R), "T": 0.3, "servo": SP.get("isv", 4)},
                    {"p": hole - bax * SP.get("hent", 0.004), "R": np.asarray(P3.R), "T": 0.4, "servo": SP.get("isv", 4)},
                    {"p": hole + bax * dep, "R": np.asarray(P2.R), "T": SP.get("iT", 0.8), "servo": 0}]

        def cmd_wrist(c):
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist("R"); p, R = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
            k.sync(c.obs["mj_qpos"]); return p, R

        def push_now(c):
            tot = 0.0
            for k_ in c.obs["contacts"]:
                a, b = k_["a"], k_["b"]
                if (a == "pencil" and b.startswith("sharpener")) or (b == "pencil" and a.startswith("sharpener")):
                    tot += float(k_["force"])
            return tot

        class AlignInsert(Skill):
            """Closed-loop point-first insertion (after an earlier AxisServo): every Tf s re-aim the COMMANDED wrist about the
            MEASURED pencil tip so the pencil axis goes onto the bore axis (gain kr) and the tip onto the axis line (kp);
            advance along the bore by v*Tf only while radial < rtol and angle < atol; DONE when the tip is at dep (or the
            push >= flo), then hold the push in [flo, fhi] for hold_s."""
            name = "align_insert"
            claims = ("R_arm", "R_hand")

            def start(self, c):
                FH.ArmDriver.of(c, "R").claim(self)
                self.t0, self.tl, self.mv, self.n, self.phase, self.tp = c.t, c.t - 1.0, None, 0, "in", None
                self.hq = HQ(c)
                self.ko = FH.keep_outs(c, "R", table=True, other_arm=bool(SP.get("ioa", 0)), finger_table_m=0.0)

            def _iter(self, c):
                Cp, CR = cmd_wrist(c)
                o, d = bore(c); pp, pR = pen(c); ax = pR[:, 0]; tip = pp + HL * ax
                depth = float((tip - o) @ d); re = (tip - o) - depth * d; rad = float(np.linalg.norm(re))
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(ax @ d)))))
                push = float(c.blackboard.get("_push", 0.0))
                Re = np.eye(3); cr = np.cross(ax, d); sn = np.linalg.norm(cr)
                if sn > 1e-6:
                    Re = FH.rot_about(cr / sn, SP.get("kr", 0.6) * math.asin(min(1.0, sn)))
                shift = -SP.get("kp", 0.6) * re
                dep = SP.get("dep", 0.020); v = SP.get("iv", 0.04) * SP.get("Tf", 0.1)
                flo, fhi = SP.get("flo", 3.0), SP.get("fhi", 8.0)
                if self.phase == "in":
                    if rad < SP.get("rtol", 0.003) and ang < SP.get("atol", 3.0) or depth > 0.002:
                        shift += min(v, max(0.0, dep + SP.get("ipush", 0.004) - depth)) * d
                    if depth >= dep - 0.002 or push >= flo:
                        self.phase, self.tp = "push", c.t
                        mark(c, "seated", depth=round(depth * 1e3, 1), rad=round(rad * 1e3, 1), ang=round(ang, 1), push=round(push, 2))
                else:
                    ds = SP.get("dstep", 0.001)
                    if push < flo: shift += ds * d
                    elif push > fhi: shift -= 0.5 * ds * d
                CR2 = Re @ CR; Cp2 = Re @ (Cp - tip) + tip + shift
                sol = FH.solve(c, "R", Pose(Cp2, CR2), self.hq, self.ko, restarts=False, trunk=False, iters=60)
                q = {n_: float(x) for n_, x in FH.arm_q(sol, "R", self.hq).items() if n_.split("_")[0] not in ("Spine1", "Spine2", "Chest")}
                self.mv = (c.t, SP.get("Tf", 0.1), PP.commanded(c, list(q)), q)
                self.n += 1
                if self.n % 3 == 1:
                    mark(c, "ai", ph=self.phase, depth=round(depth * 1e3, 1), rad=round(rad * 1e3, 1), ang=round(ang, 1), push=round(push, 2),
                         ik=round(sol.pos_err_m * 1e3, 1), kov=round(getattr(sol, "keepout_violation_m", 0.0) * 1e3, 1), bad=judge("R", q))

            def step(self, c):
                if FH.ArmDriver.of(c, "R").superseded(self):
                    return Status.DONE
                c.blackboard["_push"] = push_now(c)
                if c.t - self.tl >= SP.get("Tf", 0.1) - 1e-6:
                    self.tl = c.t; self._iter(c)
                if self.mv:
                    t0, T, a, b = self.mv
                    uu = float(np.clip((c.t - t0) / T, 0.0, 1.0))
                    FH.write(c, {n_: a[n_] + uu * (b[n_] - a[n_]) for n_ in b})
                PP.grip_effort(c, "R", 1.0)
                if self.phase == "push" and c.t - self.tp >= SP.get("phold", 0.3):
                    return Status.DONE
                if c.t - self.t0 > SP.get("aiT", 4.0):
                    mark(c, "ai_timeout"); return Status.FAILED
                return Status.RUNNING

            def stop(self, c):
                pass

        def axis_fn(c):
            return bore(c)

        def axis_now(c):                    # measured pencil axis: tip point, unit direction (towards the point)
            pp, pR = pen(c); ax = pR[:, 0]; return pp + HL * ax, ax

        def frame2(a, b):                   # orthonormal frame from axis a and a direction b (made perpendicular)
            b = unit(b - (b @ a) * a); return np.stack([a, b, np.cross(a, b)], 1)

        class RT(RatchetTurn):
            """Plan-local: CLOSED-LOOP re-grip. The re-grip wrist pose is built from the MEASURED pencil axis and the
            measured in-hand pencil (actual wrist frame, latest firm grip), at a wrist azimuth about the axis `rgr` deg from
            the first grip (measured azimuth, so no drift); the return path aims at it with the last cmd-actual offset as
            feed-forward, then an `align` phase servoes the ACTUAL wrist onto it (<= na moves) before the contact-gated close."""
            def start(self, c):
                self.v0, self.ff, self.need_align, self.alog = None, None, False, []
                tip, ax = axis_now(c); Wp, WR = wrist_pt(c, np.zeros(3))
                self.grip = (WR.T @ (tip - Wp), WR.T @ ax)
                v = Wp - tip; self.v0 = unit(v - (v @ ax) * ax)
                Cp, CR = cmd_wrist(c); self.ff = (Cp - Wp, CR @ WR.T)
                super().start(c)
                if SP.get("probe", 0):
                    self._probe(c)

            def _probe(self, c):
                o, d = self.axis_fn(c); p, R = self._wrist_cmd(c); hq = self._hq(c, self.hc)
                for sgn in (+1, -1):
                    poses = [self._rot_pose(p, R, o, d, sgn * a) for a in range(10, 101, 10)]
                    ko = self.ko_fn(c); sd = None
                    for a, P in zip(range(10, 101, 10), poses):
                        so = FH.solve(c, self.side, P, hq, ko, seed=sd, restarts=False, trunk=False)
                        q = {k: float(v) for k, v in FH.arm_q(so, self.side, hq).items() if k.split("_")[0] not in ("Spine1", "Spine2", "Chest")}
                        ok, w = self._in_box(q); sd = dict(so.targets)
                        print(f"PROBE rot {sgn * a:4d} err {so.pos_err_m * 1e3:5.1f} kov {getattr(so, 'keepout_violation_m', 0.0) * 1e3:5.1f} box {ok} {w} "
                              f"pron {math.degrees(q['R_forearm_pron']):4.0f} flex {math.degrees(q['R_wrist_flex']):4.0f} dev {math.degrees(q['R_wrist_dev']):4.0f} "
                              f"elb {math.degrees(q['R_elbow_flex']):4.0f}", flush=True)

            def _az(self, c):
                tip, ax = axis_now(c); Wp, _ = wrist_pt(c, np.zeros(3))
                v = Wp - tip; v = unit(v - (v @ ax) * ax); v0 = unit(self.v0 - (self.v0 @ ax) * ax)
                return math.degrees(math.atan2(float(np.cross(v0, v) @ ax), float(v0 @ v)))

            def _des(self, c, az):
                """Actual-wrist target: in-hand pencil (tw, aw) onto the measured axis, wrist azimuth az from the first grip."""
                tip, ax = axis_now(c); tw, aw = self.grip
                v0 = unit(self.v0 - (self.v0 @ ax) * ax)
                vd = FH.rot_about(ax, math.radians(az)) @ v0
                rw = -tw                                        # wrist origin from the tip, wrist frame
                Rd = frame2(ax, vd) @ frame2(aw, rw).T
                return tip - Rd @ tw, Rd

            def _regrip_rot(self):
                return float(SP.get("rgr", 0.0))

            def _begin_turn(self, c):
                F = self._force(c)
                if F >= self.F_grip:                          # a firm grip: refresh the in-hand pencil
                    tip, ax = axis_now(c); Wp, WR = wrist_pt(c, np.zeros(3))
                    self.grip = (WR.T @ (tip - Wp), WR.T @ ax)
                super()._begin_turn(c)

            def _begin_return(self, c):
                o, d = self.axis_fn(c)
                p, R = self._wrist_cmd(c)
                hq = self._hq(c, self.ho)
                r = (p - o) - ((p - o) @ d) * d
                nxt = self._regrip_rot(); aze = self._az(c); back = nxt - aze
                n = max(2, int(abs(back) // 25) + 2)
                Dp, DR = self._des(c, nxt)
                fp, fR = self.ff
                P_in = Pose(Dp + fp, fR @ DR)
                for sc in (1.0, 0.5, 0.0):
                    off = sc * self.retreat_m * r / max(np.linalg.norm(r), 1e-9) + sc * SP.get("rup", 0.0) * (-d)
                    poses = [Pose(p + off, R)] + [self._rot_pose(p, R, o, d, back * j / n, off=off) for j in range(1, n + 1)]
                    poses[-1] = Pose(np.asarray(P_in.p, float) + off, np.asarray(P_in.R, float))
                    poses.append(P_in)
                    q, why = self._chain(c, poses, hq, check=False)
                    if len(q) == len(poses):
                        break
                    self.mark(c, "return_ik", why=why, n=len(q), of=len(poses), sc=sc)
                if not q:
                    self.phase = "fail"; return
                self.st["regrip_rot"] = round(nxt, 1); self.st["az_end"] = round(aze, 1)
                self.cur_rot = nxt
                self.sub = FH.JointPath(self.side, [dict(x, **hq) for x in q], self.return_T, hold_s=0.0, name="ratchet_return")
                self.sub.start(c)
                self.phase, self.tp = "return", c.t
                self.need_align = bool(SP.get("align", 1))

            def _begin_close(self, c):
                if self.need_align:
                    self.need_align = False; self.na = 0
                    self.phase = "align"; self._align(c); return
                super()._begin_close(c)

            def _align(self, c):
                Dp, DR = self._des(c, self.cur_rot)
                Wp, WR = wrist_pt(c, np.zeros(3)); Cp, CR = self._wrist_cmd(c)
                dp = Dp - Wp; dR = DR @ WR.T
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
                err = float(np.linalg.norm(dp)) * 1e3
                if (err < SP.get("atolmm", 1.5) and ang < SP.get("atoldeg", 4.0)) or self.na >= SP.get("na", 3):
                    self.ff = (Cp - Wp, CR @ WR.T)
                    self.alog.append((round(c.t, 2), self.na, round(err, 1), round(ang, 1)))
                    print(f"RT {c.t:6.2f} align n={self.na} err={err:.1f}mm ang={ang:.1f}", flush=True)
                    if SP.get("hp", 0.0) > 0:
                        self.phase, self.tp = "settle", c.t; return
                    self.phase = "close_pre"; RatchetTurn._begin_close(self, c); return
                hq = self._hq(c, self.ho)
                q, why = self._chain(c, [Pose(Cp + dp, dR @ CR)], hq, check=False)
                if not q:
                    self.mark(c, "align_ik", why=why); RatchetTurn._begin_close(self, c); return
                self.sub = FH.JointPath(self.side, [dict(q[0], **hq)], SP.get("aT", 0.12), hold_s=0.0, name="ratchet_align")
                self.sub.start(c); self.tp = c.t; self.na += 1

            def step(self, c):
                ph0 = getattr(self, "_lp", None)
                if ph0 != self.phase:
                    if ph0 is not None:
                        self._cyc[ph0] = self._cyc.get(ph0, 0.0) + (self.net - self._ln)
                        if self.phase == "turn":
                            print(f"CYC {c.t:6.2f} k={self.k} F={self._force(c):.1f} " + " ".join(f"{k_}={v:+.1f}" for k_, v in self._cyc.items()) + f" net={self.net:.1f}", flush=True)
                            self._cyc = {}
                    else:
                        self._cyc = {}
                    self._lp, self._ln = self.phase, self.net
                self.effort = SP.get("ceff", 1.0) if self.phase == "close" else 1.0
                if self.phase == "settle":
                    self._track(c); self._bb(c)
                    if c.t - self.tp >= SP.get("hp", 0.0):
                        RatchetTurn._begin_close(self, c)
                    return Status.RUNNING
                if self.phase == "align":
                    self._track(c); self._bb(c)
                    st = self.sub.step(c)
                    if st == Status.DONE and c.t - self.tp >= SP.get("aT", 0.12) + SP.get("aS", 0.04):
                        self._align(c)
                    return Status.RUNNING
                return super().step(c)

        RHC = (lambda c: shp().q(SP["rwc"], NF)) if "rwc" in SP else HQ
        rt = RT("R", "pencil", "sharpener", axis_fn, RHC, lambda c: shp().q(SP.get("rwo", 0.022), NF),
                         sense=+1, target_deg=SP.get("tgt", 2400.0), stroke_deg=SP.get("sdeg", 75.0), n_knots=SP.get("nk", 9),
                         stroke_T=SP.get("sT", 0.6), close_T=SP.get("cT", 0.2), open_T=SP.get("oT", 0.15),
                         return_T=SP.get("rT", 0.6), retreat_m=SP.get("ret", 0.012), F_grip=SP.get("Fg", 1.0),
                         F_free=SP.get("Ff", 0.15), ko_fn=lambda c: FH.keep_outs(c, "R", table=True, other_arm=bool(SP.get("roa", 0)), cross_body=bool(SP.get("rcb", 1)), body=bool(SP.get("rbd", 1)), finger_table_m=0.0), sym_deg=None, push_m=SP.get("push", 0.004),
                         effort=1.0, margin_deg=SP.get("mdeg", 2.0), joint_box={"wrist_flex": (-60.0, 54.0), "wrist_dev": (-17.0, SP.get("dvhi", 24.0)), "forearm_pron": (-50.0, 70.0)}, max_strokes=SP.get("ns", 70),
                         timeout_s=SP.get("rtT", 85.0), name="ratchet", ik_tol_m=SP.get("iktol", 0.004),
                         on_mark=lambda c, ev, kw: print(f"RT {c.t:6.2f} {ev} " + " ".join(f"{k}={v}" for k, v in kw.items() if k not in ("tgt",)), flush=True))

        def out_wps(c):
            Rwp, tw = inhand(c); S["tw"] = tw
            hole, bax = bore(c); Wp, WR = wrist_pt(c, np.zeros(3))
            pp, pR = pen(c); tip = pp + HL * pR[:, 0]
            return [{"p": tip - bax * SP.get("outm", 0.06), "R": WR, "T": SP.get("outT", 0.7), "servo": 0}]

        def cup_knots(c):
            Rwp, tw = inhand(c)
            cup = np.asarray(c.scene.obj("pen_cup").pos, float)
            hq, ko = HQ(c), ko_r(c)
            d = unit(np.array([0, SP.get("cuplean", 0.25), -1.0]))       # point down, leaning like the start
            Wp, WR = wrist_pt(c, np.zeros(3))
            best = None
            for psi in range(0, 360, 15):
                P_ = rpose(cup + np.array([0, SP.get("cupdy", 0.012), 0.105 + SP.get("cuph", 0.03)]), d, psi, Rwp, tw)
                so = FH.solve(c, "R", P_, hq, ko, restarts=True)
                sc = so.pos_err_m * 1e3 + 10 * len(judge("R", so.targets)) + 0.02 * abs(((psi - S["psi"] + 180) % 360) - 180)
                if best is None or sc < best[0]:
                    best = (sc, psi, so)
            _, psi, so = best
            S["cpsi"] = psi
            lo = rpose(cup + np.array([0, SP.get("cupdy", 0.012), SP.get("cupz", 0.012)]), d, psi, Rwp, tw)
            sl = FH.solve(c, "R", lo, hq, ko, seed=dict(so.targets), restarts=False)
            mark(c, "cup_plan", psi=psi, err=[round(so.pos_err_m * 1e3, 1), round(sl.pos_err_m * 1e3, 1)], bad=judge("R", sl.targets))
            mid = FH.solve(c, "R", Pose(0.5 * (Wp + np.asarray(P_.p)) + [0, 0, 0.03], np.asarray(P_.R)), hq, ko, seed=dict(so.targets), restarts=False)
            S["q_cuplo"] = FH.arm_q(sl, "R")
            return [FH.arm_q(mid, "R"), FH.arm_q(so, "R")]

        # ---------------- L: pinch the standing sharpener's sides near its top, hold on the desk
        LWO, LWC = SP.get("lwo", 0.05), SP.get("lwc", 0.028)

        def lpick_wps(c):
            sp_, sR = sharp(c); S.setdefault("sh_z0", float(sp_[2]))
            cen = sp_ + sR @ np.array([0.0, 0.0, 0.015]); cen[2] = 0.74 + SP.get("lhz", 0.045)
            az = math.radians(SP.get("laz", 0.0))
            a = np.array([math.cos(az), math.sin(az), -math.tan(math.radians(SP.get("ldn", 0.0)))]); a = unit(a)
            u = SP.get("ls", 1.0) * unit(np.cross([0, 0, 1.0], a))
            hq = shl().q(LWO, 2)
            P = PP._wrist_pose(shl(), LWO, cen, u, a)
            R_ = np.asarray(P.R, float); pt = R_.T @ (cen - np.asarray(P.p, float))
            s0 = FH.solve(c, "L", Pose(cen - R_ @ pt, R_), hq, ko_l(c), restarts=True)
            pre = cen - SP.get("lpre", 0.05) * a + [0, 0, 0.02]
            sp = FH.solve(c, "L", Pose(pre - R_ @ pt, R_), hq, ko_l(c), seed=dict(s0.targets), restarts=False)
            S["l_pt"] = pt
            mark(c, "lpick", err=[round(sp.pos_err_m * 1e3, 1), round(s0.pos_err_m * 1e3, 1)], bad=judge("L", s0.targets))
            return [{"p": pre, "R": R_, "T": SP.get("lpT", 1.2), "servo": 1, "seed": dict(sp.targets)},
                    {"p": cen, "R": R_, "T": SP.get("lgT", 0.6), "servo": 1, "seed": dict(s0.targets)}]

        def cmd_wrist_L(c):
            k = c.kin; k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist("L"); p, R = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
            k.sync(c.obs["mj_qpos"]); return p, R

        class LSteady(Skill):
            """Hold the sharpener ON the desk, upright: every `lsp` s, if it is tilted > lst deg or lifted > lsz mm
            above its resting height, rotate the commanded L wrist about the grip centre to bring its up axis vertical and
            lower it to the resting height + `lpz` (negative = press). Runs until R has released the pencil in the cup."""
            name = "l_steady"
            claims = ("L_arm", "L_hand")
            def start(self, c):
                self.sub, self.tn, self.n = None, c.t, 0
                self.h = FH.HandTo("L", shl().q(LWC, 2), T=0.1); self.h.start(c)
            def _fix(self, c):
                sp_, sR = sharp(c); up = unit(sR @ np.asarray(c.scene.constants["objects"]["sharpener"].get("up_axis", (0, 0, 1.0)), float))
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))
                dz = float(sp_[2] - S["sh_z0"]) * 1e3
                if tilt < SP.get("lst", 2.0) and abs(dz - SP.get("lpz", 0.0)) < SP.get("lsz", 1.5):
                    return
                ax = np.cross(up, [0, 0, 1.0]); sn = np.linalg.norm(ax)
                Rc = FH.rot_about(ax / sn, math.asin(min(1.0, sn))) if sn > 1e-6 else np.eye(3)
                cen = sp_ + sR @ np.array([0.0, 0.0, 0.015])
                p, R = cmd_wrist_L(c)
                p2 = cen + Rc @ (p - cen) + np.array([0, 0, -(dz - SP.get("lpz", 0.0)) * 1e-3])
                so = FH.solve(c, "L", Pose(p2, Rc @ R), shl().q(LWC, 2), FH.keep_outs(c, "L", table=bool(SP.get("ltab", 0)), finger_table_m=0.0), restarts=False)
                if so.pos_err_m > SP.get("lerr", 0.003):
                    mark(c, "lfix_skip", tilt=round(tilt, 1), dz=round(dz, 1), err=round(so.pos_err_m * 1e3, 1)); return
                q = {k_: float(v) for k_, v in FH.arm_q(so, "L", shl().q(LWC, 2)).items()}
                self.sub = FH.JointPath("L", [q], SP.get("lsT", 0.25), hold_s=0.0, name="l_fix"); self.sub.start(c); self.n += 1
                mark(c, "lfix", tilt=round(tilt, 1), dz=round(dz, 1), err=round(so.pos_err_m * 1e3, 1), n=self.n)
            def step(self, c):
                PP.grip_effort(c, "L", 1.0)
                if self.sub is not None:
                    if self.sub.step(c) == Status.DONE:
                        self.sub = None
                else:
                    self.h.step(c)
                    if c.t >= self.tn and SP.get("lsteady", 1) and not ("twirl_on" in S and SP.get("lsoff", 1)):
                        self.tn = c.t + SP.get("lsp", 0.5); self._fix(c)
                return Status.DONE if "r_rel" in S else Status.RUNNING

        def flag(k):
            def f(c):
                S[k] = c.t; return True
            return f

        class Mark(Skill):
            def __init__(self, k, claims=()):
                self.k, self.claims = k, tuple(claims)
                self.name = "mark_" + k
            def start(self, c):
                S[self.k] = c.t; mark(c, self.k)
            def step(self, c):
                return Status.DONE

        class Wait(Skill):
            def __init__(self, side, q, until, name):
                self.side, self.q, self.until, self.name = side, q, until, name
                self.claims = (f"{side}_hand",)
            def start(self, c):
                self.h = FH.HandTo(self.side, self.q(c) if callable(self.q) else self.q, T=0.1); self.h.start(c)
            def step(self, c):
                PP.grip_effort(c, self.side, 1.0); self.h.step(c)
                return Status.DONE if self.until(c) else Status.RUNNING

        class Twirl(Skill):
            """Probe: arm held; the hand cycles open X -> close Y -> hold, per SP tw = [[X, Y, n, To, Tc, Th], ...];
            X / Y = {"ap": aperture} (PinchShape) or the squeeze shape HQ, plus "d": {joint: deg}. Prints the pencil roll
            (deg about its axis, + = cutting sense) per phase, R-pencil force and push."""
            name = "twirl"; claims = ("R_arm", "R_hand")
            def start(self, c):
                from scipy.spatial.transform import Rotation as Rot_
                self.Rot = Rot_; self.hq0 = dict(HQ(c)); self.prev = None; self.acc = 0.0
                self.seq = SP["tw"]; self.vi, self.ci, self.pi = 0, 0, -1; self.sub = None
                if SP.get("twj", 0):
                    self._jac(c)
                self.arm = None
                if SP.get("tpush", 0.0) > 0:
                    hole, bax = bore(c); p_, R_ = cmd_wrist(c)
                    so = FH.solve(c, "R", Pose(p_ + bax * SP["tpush"], R_), self.hq0, ko_r(c), restarts=False)
                    qa = {k_: float(v) for k_, v in FH.arm_q(so, "R", self.hq0).items()}
                    self.arm = FH.JointPath("R", [qa], 0.3, hold_s=0.0, name="tw_push"); self.arm.start(c)
                    mark(c, "tpush", err=round(so.pos_err_m * 1e3, 1))
                    self.t1 = c.t + 0.3; self.sub = self.arm; self.eff = 1.0; return
                self._adv(c)
            def _jac(self, c):
                k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
                pp, pR = pen(c); a = pR[:, 0]
                cps = {}
                for k_ in c.obs["contacts"]:
                    o = k_["b"] if k_["a"] == "pencil" else (k_["a"] if k_["b"] == "pencil" else None)
                    if o and o.startswith("Right"):
                        cps.setdefault(o, []).append((np.asarray(k_["point"], float), float(k_["force"])))
                pts = []
                for o, lst in cps.items():
                    w = np.array([f for _, f in lst]); x = sum(p_ * f for p_, f in lst) / w.sum()
                    b = k.m.body(o).id; xb, Rb_ = k.d.xpos[b].copy(), k.d.xmat[b].reshape(3, 3).copy()
                    r = (x - pp) - ((x - pp) @ a) * a; n = unit(r)
                    pts.append((o, b, Rb_.T @ (x - xb), n, np.cross(a, n), w.sum()))
                    print(f"TWJ contact {o:18s} F {w.sum():5.1f} rad {np.linalg.norm(r)*1e3:4.1f} along {((x-pp)@a)*1e3:5.0f}", flush=True)
                def P(b, loc):
                    return k.d.xpos[b] + k.d.xmat[b].reshape(3, 3) @ loc
                for j in sorted(self.hq0):
                    js = [j.replace("_curl", "_pip_flex"), j.replace("_curl", "_dip_flex")] if j.endswith("_curl") else [j]
                    try:
                        ads = [k.m.jnt_qposadr[k.m.joint(x).id] for x in js]
                    except Exception:
                        continue
                    base = [P(b, loc).copy() for (_, b, loc, _, _, _) in pts]
                    q0 = [k.d.qpos[ad] for ad in ads]
                    for ad in ads:
                        k.d.qpos[ad] += math.radians(1.0)
                    k.mj.mj_kinematics(k.m, k.d)
                    txt = []
                    for (o, b, loc, n, t, _), x0 in zip(pts, base):
                        dx = (P(b, loc) - x0) * 1e3
                        txt.append(f"{o.replace('RightHand', '')}: t {dx @ t:+.2f} n {dx @ n:+.2f} a {dx @ a:+.2f}")
                    for ad, v in zip(ads, q0):
                        k.d.qpos[ad] = v
                    k.mj.mj_kinematics(k.m, k.d)
                    print(f"TWJ {j:20s} q {math.degrees(self.hq0[j]):6.1f} | " + " | ".join(txt), flush=True)
                k.sync(c.obs["mj_qpos"])
            def _shape(self, spec):
                q = dict(shp().q(spec["ap"], NF)) if "ap" in spec else dict(self.hq0)
                d = dict(spec.get("d", {}))
                for j, dv in (SP.get("twd") or {}).items():
                    d[j] = d.get(j, 0.0) + spec.get("u", 0.0) * dv
                for j, dv in d.items():
                    q[j] = q.get(j, 0.0) + math.radians(dv)
                return q
            def _roll(self, c):
                _, R = pen(c); Rr = self.Rot.from_matrix(R)
                if self.prev is not None:
                    self.acc += math.degrees((self.prev.inv() * Rr).as_rotvec()[0])
                self.prev = Rr
            def _force(self, c):
                return sum(float(k_["force"]) for k_ in c.obs["contacts"] if (k_["a"] == "pencil" and k_["b"].startswith("Right")) or (k_["b"] == "pencil" and k_["a"].startswith("Right")))
            def _adv(self, c):
                if self.pi >= 0:
                    print(f"TW {c.t:6.2f} v{self.vi} c{self.ci} p{self.pi} roll {self.acc - self.r0:+6.1f} tot {self.acc:7.1f} F {self._force(c):5.1f} push {push_now(c):5.1f}", flush=True)
                self.r0 = self.acc
                self.pi += 1
                if self.vi < len(self.seq) and self.pi >= len(self.seq[self.vi]["ph"]):
                    self.pi = 0; self.ci += 1
                    if self.ci >= self.seq[self.vi]["n"]:
                        self.ci = 0; self.vi += 1
                if self.vi >= len(self.seq):
                    self.sub = None; return
                spec, T, self.eff = self.seq[self.vi]["ph"][self.pi]
                self.sub = FH.HandTo("R", self._shape(spec), T=T); self.sub.start(c); self.t1 = c.t + T
            def step(self, c):
                self._roll(c)
                if self.sub is None:
                    return Status.DONE
                PP.grip_effort(c, "R", self.eff)
                self.sub.step(c)
                if c.t >= self.t1 - 1e-6:
                    self._adv(c)
                return Status.RUNNING

        TWD = {"R_thumb_cmc_flex": -0.6, "R_thumb_cmc_opp": 1.0, "R_index_mcp_flex": -1.0, "R_index_curl": 0.6,
               "R_middle_curl": 1.0, "R_middle_mcp_flex": -0.6}     # per deg: every pad moves ~0.65 mm forward-tangential, ~0 normal

        # per unit: every pad ~0.65 mm forward-tangential, 0 normal, 0 axial (pinv of the TWJ pad Jacobian)
        TWD2 = {"R_thumb_cmc_abd": -0.57, "R_thumb_cmc_flex": 0.391, "R_thumb_cmc_opp": -0.023, "R_thumb_ip_flex": -1.113,
                "R_thumb_mcp_flex": -1.005, "R_index_mcp_flex": -0.831, "R_index_curl": 0.278, "R_index_mcp_abd": -0.946,
                "R_middle_curl": 0.688, "R_middle_mcp_flex": -0.32}
        TWO_T = {"R_thumb_cmc_abd": 1.094, "R_thumb_cmc_flex": -0.859, "R_thumb_cmc_opp": 0.009, "R_thumb_ip_flex": 0.906, "R_thumb_mcp_flex": 0.669}
        TWO_I = {"R_index_mcp_flex": 0.757, "R_index_curl": -1.311, "R_index_mcp_abd": 2.418}
        TWO_M = {"R_middle_curl": 0.993, "R_middle_mcp_flex": -1.536}     # per mm of pad opening (normal), ~0 tangential / axial

        class TwirlTurn(Skill):
            """Turn the seated pencil with the FINGERS (a finger twirl), arm held with a small push along the bore.
            Pad Jacobian at the squeeze grip (TWJ probe): thumb / index flexion roll the pencil BACK, middle flexion
            forward, thumb CMC abduction is a pure normal motion. Cycle: twirl (G0 -> G0 + u * TWD, pads forward,
            ~0 normal) -> open (zero-tangential opening of thumb, index, middle) -> return (to G0 + open) -> close (G0).
            Ends gripped at G0 once the measured relative spin's running max >= target."""
            name = "twirl_turn"; claims = ("R_arm", "R_hand")
            def __init__(self, target_deg, timeout_s):
                self.target, self.timeout = float(target_deg), float(timeout_s)
            def start(self, c):
                from scipy.spatial.transform import Rotation as Rot_
                self.Rot = Rot_; self.G0 = dict(HQ(c)); self.prev = None; self.net = 0.0; self.top = 0.0
                self.t0 = c.t; self.k = 0; self.pi = -1; self.done = False
                u, pr = SP.get("tu", 8.0), SP.get("tpr", 3.0)
                ot, oi, om, ab = SP.get("tot", 4.0), SP.get("toi", 5.0), SP.get("tom", 8.0), SP.get("tab", 0.0)
                if SP.get("tw2", 0):            # v2 deltas: pad tangential / normal / AXIAL solved (TWJ probe), no axial drag
                    op = {}
                    for D_, sc in ((TWO_T, ot), (TWO_I, oi), (TWO_M, om)):
                        for j, v in D_.items():
                            op[j] = op.get(j, 0.0) + sc * v
                    tw = {j: u * v for j, v in TWD2.items()}
                    for j, v in TWO_T.items():
                        tw[j] = tw.get(j, 0.0) - pr * v
                else:
                    op = {"R_thumb_ip_flex": -ot, "R_thumb_cmc_opp": -1.8 * ot, "R_thumb_cmc_abd": ab, "R_index_mcp_flex": oi,
                          "R_index_curl": -1.73 * oi, "R_middle_mcp_flex": -om, "R_middle_curl": 0.73 * om}
                    tw = {j: u * v * (SP.get("topp", 1.0) if j == "R_thumb_cmc_opp" else 1.0) for j, v in TWD.items()}; tw["R_thumb_cmc_abd"] = tw.get("R_thumb_cmc_abd", 0.0) - pr
                twop = dict(tw)
                for j, v in op.items():
                    twop[j] = twop.get(j, 0.0) + v
                Tt, To, Tr, Tc = SP.get("tT", [0.3, 0.15, 0.2, 0.15])
                self.ph = [(self._sh(tw), Tt, 1.0, "twirl"), (self._sh(twop), To, 0.0, "open"), (self._sh(op), Tr, 0.0, "return"),
                           (dict(self.G0), Tc, 1.0, "close")]
                hole, bax = bore(c); p_, R_ = cmd_wrist(c)
                arm = lambda so: {k_: float(v) for k_, v in FH.arm_q(so, "R", self.G0).items() if not k_[2:].startswith(("thumb", "index", "middle", "ring", "little"))}
                so = FH.solve(c, "R", Pose(p_ + bax * SP.get("tpush", 0.002), R_), self.G0, ko_r(c), restarts=False)
                sb = FH.solve(c, "R", Pose(p_ - bax * SP.get("tlift", 0.0), R_), self.G0, ko_r(c), seed=dict(so.targets), restarts=False)
                self.qpush, self.qbase = arm(so), arm(sb)
                self.arm = FH.JointPath("R", [self.qpush], 0.3, hold_s=0.0, name="tw_push"); self.arm.start(c)
                self.sub = FH.HandTo("R", dict(self.G0), T=0.3); self.sub.start(c)
                self.t1, self.eff = c.t + 0.3, 1.0
                S["twirl_on"] = c.t
                mark(c, "twirl_start", push_err=round(so.pos_err_m * 1e3, 1), base_err=round(sb.pos_err_m * 1e3, 1), target=self.target)
            def _sh(self, d):
                q = dict(self.G0)
                for j, v in d.items():
                    q[j] = q.get(j, 0.0) + math.radians(v)
                return q
            def _track(self, c):
                _, Rp = pen(c); _, Rs = sharp(c); rel = self.Rot.from_matrix(Rs.T @ Rp)
                if self.prev is not None:
                    self.net += math.degrees((self.prev.inv() * rel).as_rotvec()[0]); self.top = max(self.top, self.net)
                self.prev = rel
                c.blackboard["twirl"] = {"net": self.net, "top": self.top, "k": self.k}
            def step(self, c):
                self._track(c)
                PP.grip_effort(c, "R", self.eff)
                st = self.sub.step(c)
                if self.arm is not None:
                    self.arm.step(c)
                if c.t < self.t1 - 1e-6 and st != Status.FAILED:
                    return Status.RUNNING
                if self.done:
                    mark(c, "twirl_done", net=round(self.net, 1), top=round(self.top, 1), cycles=self.k, dt=round(c.t - self.t0, 1))
                    return Status.DONE
                if self.pi == 0 and self.top >= self.target:
                    self.done = True
                    self.sub = FH.HandTo("R", dict(self.G0), T=0.15); self.sub.start(c); self.t1 = c.t + 0.15; self.eff = 1.0
                    return Status.RUNNING
                if c.t - self.t0 > self.timeout:
                    mark(c, "twirl_timeout", net=round(self.net, 1), top=round(self.top, 1)); return Status.FAILED
                self.pi = (self.pi + 1) % 4
                if self.pi == 0:
                    self.k += 1
                    if self.k % 10 == 0:
                        print(f"TWC {c.t:6.2f} k={self.k} net={self.net:.1f} top={self.top:.1f} push={push_now(c):.1f}", flush=True)
                q, T, self.eff, nm = self.ph[self.pi]
                self.sub = FH.HandTo("R", q, T=T); self.sub.start(c); self.t1 = c.t + T
                if SP.get("talt", 1):
                    self.arm = FH.JointPath("R", [self.qpush if nm in ("twirl", "close") else self.qbase], T, hold_s=0.0, name="tw_arm"); self.arm.start(c)
                return Status.RUNNING

        steps = [
            Step("R_off", JT.JointTakeoff("R", T=SP.get("rT0", 0.6), abd=SP.get("rabd", 0.3), nom=SP.get("rnom", {"elbow_flex": 0.35})), lane="R"),
            Step("R_pick", TipServo("R", pick_wps, lambda c: S["pt"], lambda c: shp().q(WO, NF), ko=ko_r, trunk=lambda c: S["trunk"], name="r_pick"), lane="R", after="R_off", overlap_s=0.05),
            Step("R_close", FH.HandTo("R", shp().q(WC, NF), T=0.5, until=eff("R")), lane="R", after="R_pick"),
            Step("R_sq", SQ.Squeeze("R", "pencil", ("thumb", "index", "middle"), target_N=SP.get("sqN", 5.0), timeout_s=SP.get("sqT", 3.0), on_done=sq_done), lane="R", after="R_close"),
            Step("R_carry", FH.JointPath("R", carry_knots, SP.get("cyT", 2.4), until=eff("R")), lane="R", after="R_sq"),
            Step("R_wait", Wait("R", HQ, lambda c: "lheld" in S, "r_wait"), lane="R", after="R_carry"),
            Step("R_ins", AlignInsert(), lane="R", after="R_wait"),
            Step("R_turn", Twirl() if "tw" in SP else (rt if SP.get("ratchet", 0) else TwirlTurn(SP.get("ttgt", 2300.0), SP.get("ttT", 90.0))), lane="R", after="R_ins"),
            Step("R_out", TipServo("R", out_wps, lambda c: S["tw"], HQ, ko=ko_r, effort=1.0, name="r_out"), lane="R", after="R_turn"),
            Step("R_cup", FH.JointPath("R", cup_knots, SP.get("cupT", 1.8), until=eff("R")), lane="R", after="R_out"),
            Step("R_down", FH.JointPath("R", lambda c: [S["q_cuplo"]], SP.get("dnT", 0.8), until=eff("R")), lane="R", after="R_cup"),
            Step("R_rel", FH.HandTo("R", shp().q(WO, NF), T=0.4), lane="R", after="R_down"),
            Step("R_mark", Mark("r_rel"), lane="R", after="R_rel"),
            Step("R_home", JointHome("R", retreat="up", retreat_m=SP.get("rret", 0.08), scene=("pen_cup", "pencil")), lane="R", after="R_mark"),
            Step("L_off", JT.JointTakeoff("L", T=SP.get("lT0", 0.6), abd=SP.get("labd", 0.3), nom=SP.get("lnom", {"elbow_flex": 1.0})), lane="L"),
            Step("L_pick", TipServo("L", lpick_wps, lambda c: S["l_pt"], lambda c: shl().q(LWO, 2), ko=ko_l, name="l_pick"), lane="L", after="L_off", overlap_s=0.05),
            Step("L_close", FH.HandTo("L", shl().q(LWC, 2), T=SP.get("lclT", 0.5), until=eff("L")), lane="L", after="L_pick"),
            Step("L_mark", Mark("lheld"), lane="L", after="L_close"),
            Step("L_hold", LSteady(), lane="L", after="L_mark"),
            Step("L_rel", FH.HandTo("L", shl().q(LWO, 2), T=SP.get("lrT", 0.5)), lane="L", after="L_hold"),
            Step("L_home", JointHome("L", retreat="up", retreat_m=SP.get("lret", 0.06), scene=("sharpener",)), lane="L", after="L_rel"),
        ]
        return Plan(*steps)
