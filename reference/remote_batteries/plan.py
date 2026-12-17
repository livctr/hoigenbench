"""remote_batteries plan (2026-12-07: clean cover-off (RB_CD 0.001, RB_DZ 0.003, as_carry ignore=table: no index-in-cover
penetration), tip-out with no yaw 4 cm higher (clear of the new cells), measured put-back (tp_back goal from the remote's pose in the
hand, set down at start + (30,-40) mm yaw 30 for the R-hand inserts; tp_up straight up), N_disc_new_b (old cell lying at new_b's
thumb site pinched: it slips, topples ~10 mm aside, site clear). Knobs pinned via os.environ.setdefault. Official 63.24 E1-E5.)
Previous: (2026-12-07: + N_new_a / N_new_b = steps 3-4: each new cell top-pinched (wrist shifted 14 mm
along the pinch line so the index starts beside the cell and the thumb closes onto it), lifted, carried so its + matches the
well, tilted 40 deg head end low, released; then Z2_home. Official 62.18 E1-E5.)
Previous docstring: (2026-12-04, task v4: remote y 0.14, bay 6 mm longer). Stage graph (_lib/stageplan):
A cover off: the LEFT index pad pushes the cover's ridge toward the tail (-x) past the 12 mm lips (RB_DX), then a TOP
  pinch of the overhanging tail's two SIDE EDGES (thumb on the near edge, index on the far edge, PinchShape tip,
  aperture = the cover's width; plan-time probe: 1 mm at 25-30 mm slide), lift off along the rails.
B park: carry the cover to the table's front edge turned +90 deg (tail toward the person, ~20 mm over the edge, so the
  same side-edge pinch can take it again), lay it down, open, retreat.
C / D old cell A / B out: the L index pad presses the cell's -x end down and toward -x (the bay's spring room), the
  +x end tips up; the R hand tip-pinches the raised end, lifts it out, sets it aside on the table; the L finger lifts.
Z home.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

# 2026-12-07: dev knobs pinned as defaults (an explicit env still overrides)
os.environ.setdefault("RB_CLOSE", "1")
# 2026-12-08: the cover stays pinched in L through the swap (no set-down / re-pick; the held cover moves on a slow
# 2 cm loop while R works), R presses each new cell in, R sets the remote back at its start (-20 mm x), L lays the cover
# on its rails, pushes its tail edge, presses it once
# 2026-12-08: hold pose lower and closer to the body (elbow bent ~90 deg at the side); the held cover wanders on an
# irregular slow path (radius / angular rate modulated, drifting toward the work) from the end of the carry (hd_wait) on
for _k, _v in (("RB_HOLD", "1"), ("RB_TAFTER", "hd_wait"), ("RB_HDP", "-0.20,-0.03,0.11"), ("RB_SHX", "-0.02"), ("RB_CPEDGE", "1"),
               ("RB_NPUSH", "0.016"), ("RB_CLY", "0.0025"), ("RB_CPTOP", "1"), ("RB_DRIFT", "1"), ("RB_CLAFT", "hd_drift"), ("RB_DRT", "3.8")):
    os.environ.setdefault(_k, _v)
os.environ.setdefault("RB_ASIG", "table")
os.environ.setdefault("RB_CD", "0.001")
os.environ.setdefault("RB_DZ", "0.003")
os.environ.setdefault("RB_TBIG", "table")
os.environ.setdefault("RB_TPSI", "0")
os.environ.setdefault("RB_PBL", "1")
os.environ.setdefault("RB_PBZ", "0.0")
os.environ.setdefault("RB_TBT", "2.6")
os.environ.setdefault("RB_TGP", "0.06,0.10,0.905")
os.environ.setdefault("RB_PBX", "0.03")
os.environ.setdefault("RB_PBY", "-0.04")
os.environ.setdefault("RB_PBYAW", "30")
os.environ.setdefault("RB_DISCARD", "new_b")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import drawer_door as dd  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import stageplan as SP  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = os.environ.get
STAGE = int(E("RB_STAGE", "2"))
EFFL = {f"L_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
UP = np.array([0.0, 0.0, 1.0])
DOWN = -UP
LIDF_Q = {"index_mcp_flex": 0.1, "index_curl": 0.15, "middle_mcp_flex": 0.7, "middle_curl": 0.9, "ring_mcp_flex": 0.9,
          "ring_curl": 1.2, "little_mcp_flex": 0.9, "little_curl": 1.2, "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.15,
          "thumb_cmc_abd": 0.3, "thumb_cmc_opp": 0.2, "thumb_mcp_flex": 0.2, "thumb_ip_flex": 0.2}
TUCK = {"middle_mcp_flex": 1.3, "middle_curl": 1.4, "ring_mcp_flex": 1.3, "ring_curl": 1.5, "little_mcp_flex": 1.3, "little_curl": 1.5}
COVER_TOP = 0.021          # case frame z of the cover's top face (groove_lo 0.019 + 0.25 mm + 2 mm plate)


def fl(key, d):
    return float(E(key, str(d)))


def vec(key, d):
    return np.array([float(v) for v in E(key, d).split(",")])


def hq(side, q):
    return {f"{side}_{k}": float(v) for k, v in q.items()}


def obj(c, n):
    o = c.scene.obj(n)
    return np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()


def contacts_on(c, ent):
    out = {}
    for x in c.obs["contacts"]:
        a, b = x["a"], x["b"]
        if b.startswith(ent) and not a.startswith(ent):
            a, b = b, a
        if a.startswith(ent) and not b.startswith(ent):
            out[b] = out.get(b, 0.0) + float(x["force"])
    return out


class Mon(Skill):
    """Log lane: remote travel, cover offset from closed (case frame), cells' centres in the case frame, contacts."""
    name = "rb_mon"
    claims = ()

    def __init__(self, every=0.25, T=60.0):
        self.every, self.T = every, T
        self.timeout_s = T + 5

    def start(self, ctx):
        self.t0 = self.tn = ctx.t
        self.t_expected_end = ctx.t + self.T
        self.p0 = obj(ctx, "remote")[0]

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            p, R = obj(ctx, "remote")
            k = ctx.info["constants"]["objects"]["remote"]
            pc, Rc = obj(ctx, "remote_cover")
            cl = R.T @ (pc - p) - np.asarray(k["cover_closed"]["pos"], float)
            s = []
            for n in ("remote_old_a", "remote_old_b", "new_a", "new_b"):
                q, Rq = obj(ctx, n)
                l = R.T @ (q - p)
                s.append(f"{n[-5:]}=({1e3 * l[0]:.0f},{1e3 * l[1]:.0f},{1e3 * l[2]:.0f})")
                if n.startswith("remote_old"):
                    s.append(f"W{n[-1]}=({1e3 * q[0]:.0f},{1e3 * q[1]:.0f},{1e3 * q[2]:.0f})")
            cs = {kk: round(v, 1) for kk, v in contacts_on(ctx, "remote").items() if v > 0.2 and not kk.startswith("table")}
            cs.update({"cov>" + kk: round(v, 1) for kk, v in contacts_on(ctx, "remote_cover").items() if v > 0.05 and not kk.startswith("remote")})
            kk_ = ctx.kin
            kk_.sync(ctx.obs["mj_qpos"]); kk_.mj.mj_kinematics(kk_.m, kk_.d)
            for sd, pre in (("L", "LeftHand"), ("R", "RightHand")):
                tip = R.T @ (np.asarray(kk_.site(f"{pre}IndexEnd"), float) - p)
                if sd == "L" or (abs(tip[0]) < 0.25 and abs(tip[1]) < 0.15 and tip[2] < 0.12):
                    cs[sd + "tip"] = tuple(int(round(1e3 * v)) for v in tip)
            print(f"RBMON t={ctx.t:.2f} remote_d=({1e3 * (p - self.p0)[0]:.0f},{1e3 * (p - self.p0)[1]:.0f},{1e3 * (p - self.p0)[2]:.0f})mm "
                  f"yaw={math.degrees(math.atan2(R[1, 0], R[0, 0])):.1f} tilt={math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1)))):.1f} "
                  f"cover=({1e3 * cl[0]:.0f},{1e3 * cl[1]:.0f},{1e3 * cl[2]:.0f}) {' '.join(s)} | {cs}", flush=True)
        return Status.DONE if ctx.t - self.t0 > self.T else Status.RUNNING


def lap_via(c, P, dx=0.0):
    zt = float(c.info["constants"]["table"]["z_top"])
    return Pose(np.array([P.p[0] + dx, min(P.p[1], fl("RB_VIAY", -0.20)), zt + fl("RB_VIAZ", 0.13)]), P.R)


def knots(side, poses_fn, hand, tag, table=True):
    def f(c):
        poses = list(poses_fn(c))
        h = hand(c) if callable(hand) else hand
        hs = h if isinstance(h, list) else [h] * len(poses)
        ko = FH.keep_outs(c, side, table=table, other_arm=False)
        out = FH.chain(c, side, poses, hs, ko, iters=150)
        print("KNOT", tag, "err mm", [round(float(s.summary()["pos_err_final_mm"]), 1) for _, s in out], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return [q for q, _ in out]
    return f


def stages(info, ctx):
    if True:
        ctx.kin.solve_defaults["rhythm"] = True
        G = {}

        # ------------------------------------------------------------ stage 1: cover off (left index drag)
        def cov(c):
            if "pt" not in G:
                qh = hq("L", {**LIDF_Q, **(TUCK if E("RB_TUCK", "1") == "1" else {}), "index_mcp_flex": fl("RB_IMCP", 0.1)})
                pf = dd.pad_frame(c, "L", qh, fingers=("Index",), point=E("RB_PT", "pads"))
                pitch = math.radians(fl("RB_CP", 27.6))
                fh = FH.unit(vec("RB_CF", "0.6,1,0"))
                f = FH.unit(math.cos(pitch) * fh + math.sin(pitch) * DOWN)
                n = FH.unit(DOWN - (DOWN @ f) * f)
                P = dd.pad_pose(pf, np.zeros(3), np.array([-1.0, 0, 0]), f, 0.0, n_w=n)
                G["pt"], G["R"], G["qh"] = np.asarray(pf[0], float), np.asarray(P.R, float), qh
                G["p0"], G["R0"] = obj(c, "remote")
            return G

        def cpt(c, x, z):
            g = cov(c)
            return g["p0"] + g["R0"] @ np.array([x, fl("RB_CY", -0.007), z])

        CX, CZ, CD, DX = fl("RB_CX", -0.0684), fl("RB_CZ", 0.0015), fl("RB_CD", 0.002), fl("RB_DX", 0.0347)

        def cov_reach(c):
            g = cov(c)
            P = Pose(cpt(c, CX, COVER_TOP + 0.035) - g["R"] @ g["pt"], g["R"])
            if "Rv" not in G:
                fh = FH.unit(vec("RB_CF", "0.6,1,0"))
                pv = math.radians(fl("RB_VP", 10.0))
                f = FH.unit(math.cos(pv) * fh + math.sin(pv) * DOWN)
                pf = dd.pad_frame(c, "L", g["qh"], fingers=("Index",), point=E("RB_PT", "pads"))
                G["Rv"] = dd.pad_pose(pf, np.zeros(3), np.array([-1.0, 0, 0]), f, 0.0, n_w=FH.unit(DOWN - (DOWN @ f) * f)).R
            v1 = lap_via(c, P)
            v2 = Pose(P.p + np.array([0.0, -fl("RB_V2Y", 0.10), fl("RB_V2Z", 0.04)]), P.R)
            return [Pose(v1.p, G["Rv"]), v2, P]

        def cov_wps(c):
            g = cov(c)
            R = g["R"]
            z0, z1 = COVER_TOP + CZ, COVER_TOP + CZ - CD
            w = [{"p": cpt(c, CX, COVER_TOP + fl("RB_HOV", 0.006)), "R": R, "T": 0.6, "servo": 2, "Tf": 0.25},
                 {"p": cpt(c, CX, z1), "R": R, "T": 0.5}]
            nd = 5
            for i in range(1, nd + 1):
                w.append({"p": cpt(c, CX - DX * i / nd, z1 + fl("RB_DZ", 0.006) * (i / nd) ** 2), "R": R, "T": fl("RB_DT", 1.8) / nd})
            w.append({"p": cpt(c, CX - DX, COVER_TOP + fl("RB_UPZ", 0.03)), "R": R, "T": 0.5})
            return w

        def flat_rel(q):
            """RB_FLAT=1: the release also extends the curled middle / ring / little (they trapped the cover's edge)."""
            if E("RB_FLAT", "0") != "1":
                return q
            q = dict(q)
            v = fl("RB_FLATV", 0.1)
            for f in ("middle", "ring", "little"):
                q[f"L_{f}_mcp_flex"] = v
                q[f"L_{f}_curl"] = v
            return q

        def pinch(c):
            """Top pinch of the cover's tail overhang by its two side edges: c = the cover's mid-thickness RB_BACK in from
            its tail edge, u = the cover's +y (thumb on the near edge), approach straight down; the pads close
            RB_SQZ past the cover's width."""
            if "pk" not in G:
                pc, Rc = obj(c, "remote_cover")
                kc = c.info["constants"]["objects"]["remote_cover"]
                lo, hi = (np.asarray(v, float) for v in kc["aabb"])
                cen = pc + Rc @ np.array([lo[0] + fl("RB_BACK", 0.010), 0.0, 0.5 * (lo[2] + hi[2])])
                w = float(hi[1] - lo[1])
                sh = PP.PinchShape.of(c, "L", tip=True, in_range=E("RB_PSR", "natural"))
                u = Rc @ np.array([0.0, 1.0, 0.0])
                Pg = PP._wrist_pose(sh, w, cen, u, DOWN)
                qo, qc = sh.q(w + fl("RB_OPEN", 0.022), fingers=1), sh.q(w - fl("RB_SQZ", 0.010), fingers=1)
                pre = Pose(Pg.p + np.array([0.0, 0.0, fl("RB_PRE", 0.04)]), Pg.R)
                xr = Rc @ np.array([1.0, 0.0, 0.0])
                xr[2] = 0.0
                xr /= np.linalg.norm(xr)
                lift = [Pose(Pg.p - 0.015 * xr + np.array([0.0, 0.0, 0.012]), Pg.R),
                        Pose(Pg.p - fl("RB_LX", 0.04) * xr + np.array([0.0, -0.01, fl("RB_LZ", 0.05)]), Pg.R)]
                zt = float(c.info["constants"]["table"]["z_top"])
                dz = float(Pg.p[2] - cen[2])
                ax = vec("RB_ASIDE", "-0.21,0.14")
                aside = [Pose(np.array([ax[0], ax[1], zt + fl("RB_ASZ", 0.05) + dz]), Pg.R),
                         Pose(np.array([ax[0], ax[1], zt + fl("RB_ASZ2", 0.011) + dz]), Pg.R)]
                pr_, Rr_ = obj(c, "remote")
                ov = float(c.info["constants"]["objects"]["remote"]["aabb"][0][0]) - float((Rr_.T @ (pc - pr_))[0] + lo[0])
                print("PINCH overhang mm", round(1e3 * ov, 1), "w mm", round(1e3 * w, 1), flush=True)
                G["pk"] = dict(goals=[pre, Pg], lift=lift, aside=aside, qo=qo, qc=qc, qr=flat_rel(sh.q(w + fl("RB_ROPEN", 0.0), fingers=1) if fl("RB_ROPEN", 0.0) else qo),
                               up=([Pose(aside[1].p + Rc @ np.array([0.0, fl("RB_UPW", 0.0), 0.0]) + np.array([0.0, 0.0, fl("RB_UPWZ", 0.0)]), Pg.R)] if fl("RB_UPW", 0.0) else [])
                                  + [Pose(aside[1].p + np.array([0.0, fl("RB_UPY", -0.02), 0.06]), Pg.R)])
            return G["pk"]

        def cover_slid(c):
            p, R = obj(c, "remote")
            pc, _ = obj(c, "remote_cover")
            k = c.info["constants"]["objects"]["remote"]
            dx = float((R.T @ (pc - p))[0] - k["cover_closed"]["pos"][0])
            return (dx <= -0.016, f"cover dx {1e3 * dx:.1f} mm")

        def cover_off_ok(c):
            p, R = obj(c, "remote")
            pc, _ = obj(c, "remote_cover")
            d = R.T @ (pc - p) - np.asarray(c.info["constants"]["objects"]["remote"]["cover_closed"]["pos"], float)
            return (bool(np.linalg.norm(d) >= 0.06 or (d[0] <= -0.014 and d[2] >= 0.01)), f"cover d {np.round(1e3 * d, 1).tolist()} mm")

        A = SP.Stage("A_cover_off", [
            SP.Raw(Step("cov_reach", FH.JointPath("L", knots("L", cov_reach, lambda c: cov(c)["qh"], "cov_reach"), fl("RB_CRT", 2.2),
                                                  name="cov_reach", hold_s=0.1), lane="L", after=SP.AUTO)),
            SP.Raw(Step("cov_drag", TipServo("L", cov_wps, lambda c: cov(c)["pt"], lambda c: cov(c)["qh"],
                                             ko=lambda c: FH.keep_outs(c, "L", table=True, other_arm=False, finger_table_m=0.0),
                                             name="cov_drag"), lane="L", after=SP.AUTO)),
            SP.Move("pk_reach", "L", goals=lambda c: pinch(c)["goals"], hand_q=lambda c: pinch(c)["qo"], allow=("remote_cover",),
                    T=fl("RB_PKT", 1.6), step_kw=dict(efforts=EFFL, hold_s=0.1)),
            SP.Raw(Step("pk_close", SP.LazyHand("L", lambda c: pinch(c)["qc"], 0.5, efforts=EFFL, name="pk_close"), lane="L", after=SP.AUTO)),
            SP.Move("pk_lift", "L", goals=lambda c: pinch(c)["lift"], hand_q=lambda c: pinch(c)["qc"], held="remote_cover",
                    allow=("remote",), T=fl("RB_LT", 1.4), step_kw=dict(efforts=EFFL, hold_s=0.3)),
        ], exit=cover_off_ok, events=("E1",), physics=True)
        # ------------------------------------------------------------ stage B: park the cover over the table's front edge
        def park(c):
            if "pkk" not in G:
                pc, Rc = obj(c, "remote_cover")
                w = c.kin; w.sync(c.obs["mj_qpos"]); w.mj.mj_kinematics(w.m, w.d)
                W = w.wrist("L")
                kc = c.info["constants"]["objects"]["remote_cover"]
                chx = float(kc["aabb"][1][0])
                yaw = math.atan2(Rc[1, 0], Rc[0, 0]) + math.radians(fl("RB_PKYAW", 90.0))
                Rt = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1.0]])
                zt = float(c.info["constants"]["table"]["z_top"])
                tail = Rt @ np.array([-chx, 0.0, 0.0])
                px = fl("RB_PKX", -0.10)
                pt = np.array([px, -fl("RB_OVH", 0.020) - tail[1], zt + fl("RB_PKZ", 0.003)])
                M = Rt @ Rc.T
                Rw = M @ np.asarray(W.R, float)
                pw = pt + M @ (np.asarray(W.p, float) - pc)
                up = np.array([0.0, 0.0, fl("RB_PKUP", 0.04)])
                G["pkk"] = dict(carry=[Pose(pw + up, Rw), Pose(pw, Rw)], up=[Pose(pw + up + np.array([0, 0, 0.02]), Rw)],
                                regrip=[Pose(pw + up, Rw), Pose(pw - np.array([0, 0, fl("RB_RGZ", 0.0)]), Rw)], Rw=Rw, pw=pw)
                print("PARK cover target", np.round(pt, 3).tolist(), "wrist", np.round(pw, 3).tolist(), flush=True)
            return G["pkk"]

        B = SP.Stage("B_park", [
            SP.Move("pa_carry", "L", goals=lambda c: park(c)["carry"], hand_q=lambda c: pinch(c)["qc"], held="remote_cover",
                    T=fl("RB_PAT", 2.0), step_kw=dict(efforts=EFFL, hold_s=0.2)),
            SP.Raw(Step("pa_open", SP.LazyHand("L", lambda c: pinch(c)["qo"], 0.4, efforts=EFFL, name="pa_open"), lane="L", after=SP.AUTO)),
            SP.Move("pa_up", "L", goals=lambda c: park(c)["up"], hand_q=lambda c: pinch(c)["qo"], allow=("remote_cover",),
                    T=0.8, step_kw=dict(hold_s=0.1)),
        ], physics=True)

        # ------------------------------------------------------------ stages C / D: old cells out (L press, R pinch)
        def cell_pt(c, n, lx, lz):
            q, Rq = obj(c, n)
            return q + Rq @ np.array([lx, 0.0, lz])

        def end_x(c, n, sgn):
            """cell-frame x of the cell's end toward case sgn*x (cells A / B are anti-parallel)."""
            _, Rr = obj(c, "remote")
            _, Rq = obj(c, n)
            return sgn * float(np.sign((Rq @ np.array([1.0, 0, 0])) @ (Rr @ np.array([1.0, 0, 0]))))

        k_ = info["constants"]["objects"]["remote"]
        HC, RC = float(k_["cell"]["half_length"]), float(k_["cell"]["radius"])

        def press_wps(n):
            def f(c):
                if "pw_" + n in G:
                    return G["pw_" + n]
                g = cov(c)
                R = g["R"]
                s_ = end_x(c, n, -1.0)                       # the -x end
                ins, cd, dx = fl("RB_PIN", 0.005), fl("RB_PCD", 0.004), fl("RB_PDX", 0.004)
                _, Rr = obj(c, "remote")
                xr = Rr @ np.array([1.0, 0, 0])
                top = cell_pt(c, n, s_ * (HC - ins), 2 * RC - 0.0004)
                w = [{"p": top + np.array([0, 0, fl("RB_PHOV", 0.008)]), "R": R, "T": 0.6, "servo": 2, "Tf": 0.25},
                        {"p": top - np.array([0, 0, cd]), "R": R, "T": 0.5},
                        {"p": top - np.array([0, 0, cd + fl("RB_PCD2", 0.003)]) - dx * xr, "R": R, "T": fl("RB_PDT", 1.0)}]
                G["pw_" + n] = w = [{**x, "p": np.asarray(x["p"], float)} for x in w]
                return w
            return f

        def tilted(n):
            def f(c):
                _, Rr = obj(c, "remote")
                _, Rq = obj(c, n)
                return bool(math.degrees(math.asin(min(1.0, abs(float((Rq @ np.array([1.0, 0, 0])) @ (Rr @ np.array([0, 0, 1.0]))))))) > fl("RB_TILT", 6.0))
            return f

        def lifted(n):
            def f(c):
                p, _ = obj(c, "remote")
                q, _ = obj(c, n)
                return bool(q[2] - p[2] > fl("RB_LIFTED", 0.03))
            return f

        def hold_wps(n):
            def f(c):
                w = press_wps(n)(c)[-1]
                return [{**w, "T": fl("RB_HOLD", 4.5)}]
            return f

        def rel_wps(n):
            def f(c):
                w = press_wps(n)(c)[-1]
                return [{"p": w["p"] + np.array([0, 0, 0.03]), "R": w["R"], "T": 0.6}]
            return f

        def cpk(n, ax):
            key = "ck_" + n
            def f(c):
                if key not in G:
                    s_ = end_x(c, n, +1.0)                   # the raised +x end
                    q, Rq = obj(c, n)
                    cen = cell_pt(c, n, s_ * (HC - fl("RB_CIN", 0.007)), RC)
                    _, Rr0 = obj(c, "remote")
                    u = Rr0 @ np.array([0.0, 1.0, 0.0])          # thumb on the near side, index on the far side
                    sh = PP.PinchShape.of(c, "R", tip=True, in_range="natural")
                    a = FH.unit(DOWN + fl("RB_CTILT", 0.0) * (Rq @ np.array([s_, 0, 0])))
                    Pg = PP._wrist_pose(sh, 2 * RC, cen, u, a)
                    _, Rr = obj(c, "remote")
                    xr = Rr @ np.array([1.0, 0, 0])
                    zt = float(c.info["constants"]["table"]["z_top"])
                    dz = float(Pg.p[2] - cen[2])
                    pre = Pose(Pg.p + np.array([0, 0, fl("RB_CPRE", 0.04)]), Pg.R)
                    lift = [Pose(Pg.p + np.array([0, 0, 0.02]) + 0.01 * xr, Pg.R), Pose(Pg.p + np.array([0, 0, 0.06]) + 0.03 * xr, Pg.R)]
                    aside = [Pose(np.array([ax[0], ax[1], zt + RC + dz + 0.05]), Pg.R),
                             Pose(np.array([ax[0], ax[1], zt + RC + dz + fl("RB_CREL", 0.008)]), Pg.R)]
                    G[key] = dict(goals=[pre, Pg], lift=lift, aside=aside, up=[Pose(aside[1].p + np.array([0, -0.02, 0.06]), Pg.R)],
                                  qo=sh.q(2 * RC + fl("RB_COPEN", 0.025), fingers=1), qc=sh.q(2 * RC - fl("RB_CSQZ", 0.006), fingers=1))
                    print("CPK", n, "cen", np.round(cen, 4).tolist(), flush=True)
                return G[key]
            return f

        def out_ok(n):
            def f(c):
                p, R = obj(c, "remote")
                q, _ = obj(c, n)
                l = R.T @ (q - p)
                b = c.info["constants"]["objects"]["remote"]["bay"]
                d = max(float(b["lo"][0] - l[0]), float(l[0] - b["hi"][0]), float(b["lo"][1] - l[1]), float(l[1] - b["hi"][1]), float(l[2] + RC - b["hi"][2]), 0.0)
                return (d > 0.01, f"{n} out of bay {1e3 * d:.0f} mm")
            return f

        def cell_stage(tag, n, ax, ev):
            pk = cpk(n, ax)
            return SP.Stage(tag, [
                SP.Raw(Step(f"{tag}_press", TipServo("L", press_wps(n), lambda c: cov(c)["pt"], lambda c: cov(c)["qh"],
                                                     ko=lambda c: FH.keep_outs(c, "L", table=True, other_arm=False, finger_table_m=0.0),
                                                     name=f"{tag}_press"), lane="L", after=SP.AUTO)),
                SP.Raw(Step(f"{tag}_hold", TipServo("L", hold_wps(n), lambda c: cov(c)["pt"], lambda c: cov(c)["qh"],
                                                    ko=lambda c: FH.keep_outs(c, "L", table=True, other_arm=False, finger_table_m=0.0),
                                                    until=lifted(n), name=f"{tag}_hold"), lane="L", after=SP.AUTO)),
                SP.Move(f"{tag}_reach", "R", goals=lambda c: pk(c)["goals"], hand_q=lambda c: pk(c)["qo"], allow=(n, "remote"),
                        after=SP.AUTO, step_opts=dict(when=tilted(n)), T=fl("RB_CRT2", 1.6), step_kw=dict(hold_s=0.1)),
                SP.Raw(Step(f"{tag}_close", SP.LazyHand("R", lambda c: pk(c)["qc"], 0.45, name=f"{tag}_close"), lane="R", after=SP.AUTO)),
                SP.Move(f"{tag}_lift", "R", goals=lambda c: pk(c)["lift"], hand_q=lambda c: pk(c)["qc"], held=n, allow=("remote",),
                        T=fl("RB_CLT", 1.2), step_kw=dict(hold_s=0.1)),
                SP.Move(f"{tag}_aside", "R", goals=lambda c: pk(c)["aside"], hand_q=lambda c: pk(c)["qc"], held=n,
                        T=fl("RB_CAT", 1.6), step_kw=dict(hold_s=0.15)),
                SP.Raw(Step(f"{tag}_open", SP.LazyHand("R", lambda c: pk(c)["qo"], 0.35, name=f"{tag}_open"), lane="R", after=SP.AUTO)),
                SP.Move(f"{tag}_up", "R", goals=lambda c: pk(c)["up"], hand_q=lambda c: pk(c)["qo"], allow=(n,), T=0.8, step_kw=dict(hold_s=0.05)),
                SP.Raw(Step(f"{tag}_rel", TipServo("L", rel_wps(n), lambda c: cov(c)["pt"], lambda c: cov(c)["qh"], name=f"{tag}_rel"),
                            lane="L", after=f"{tag}_lift")),
            ], exit=out_ok(n), exit_on=f"{tag}_up", events=(ev,), physics=True)


        # ------------------------------------------------------------ stage C: tip the old cells out
        # (text step 2 "or tip the remote so they fall out"): the right hand pinches the remote's front (non-bay) half
        # across its width from above, lifts it, turns it over (supination; bay normal ~139 deg from up, checked at plan
        # time) so the cells drop onto the table, turns it back and sets it down.
        from scipy.spatial.transform import Rotation as _Rot, Slerp as _Slerp

        def tipg(c):
            if "tip" not in G:
                p0, R0 = obj(c, "remote")
                sh = PP.PinchShape.of(c, "R", tip=False, in_range="natural")
                W = fl("RB_TW", 0.047)
                x0, ph = fl("RB_TX0", 0.033), math.radians(fl("RB_TPH", -4.0))
                cl = np.array([x0, 0.0, fl("RB_TZC", 0.020)])
                ul = np.array([0.0, 1.0, 0.0])
                al = math.cos(ph) * np.array([0.0, 0.0, -1.0]) + math.sin(ph) * np.array([-1.0, 0.0, 0.0])
                Rw = _Rot.from_rotvec(vec("RB_TRV", "-0.9542,2.2194,-0.112")).as_matrix() @ R0
                sl = _Slerp([0, 1], _Rot.from_matrix([R0, Rw]))
                gs = p0 + R0 @ cl
                lift = gs + np.array([0, 0, fl("RB_TLIFT", 0.06)])
                g0 = vec("RB_TG", "0.067,0.037,0.896")

                def wp(t):
                    g = gs + (lift - gs) * min(1.0, 3 * t) if t < 0.34 else lift + (g0 - lift) * (t - 0.33) / 0.67
                    R_ = sl([max(0.0, (t - 0.15) / 0.85)]).as_matrix()[0]
                    return PP._wrist_pose(sh, W, g, R_ @ ul, R_ @ al)
                Pg = wp(0.0)
                pre = Pose(Pg.p + np.array([0, 0, fl("RB_TPRE", 0.05)]), Pg.R)
                turn = ([Pose(Pg.p + np.array([0, 0, fl("RB_TUP0", 0.0)]), Pg.R)] if fl("RB_TUP0", 0.0) > 0 else []) + [wp(t) for t in (0.2, 0.45, 0.7, 1.0)]
                sh_ = vec("RB_TSHK", "0,0,0.02")
                shake = [Pose(turn[-1].p + sh_, turn[-1].R), turn[-1]]
                back = [wp(t) for t in (0.7, 0.45, 0.2)] + [Pose(Pg.p + np.array([0, 0, fl("RB_TPUT", 0.004)]), Pg.R)]
                # second tilt: gravity toward -y in the case frame so cell A drifts toward the rib, not
                # under its ledge (A wedged between ledge_l and cradle_ao on the first tilt)
                Rw2 = _Rot.from_rotvec(vec("RB_TRV2", "-1.0047,2.6299,0.6903")).as_matrix() @ R0
                sl2 = _Slerp([0, 1], _Rot.from_matrix([Rw, Rw2])); g2 = vec("RB_TG2", "0.094,0.002,0.922")
                turn2 = []
                for t in (0.5, 1.0):
                    R_ = sl2([t]).as_matrix()[0]
                    turn2.append(PP._wrist_pose(sh, W, g0 + (g2 - g0) * t, R_ @ ul, R_ @ al))
                turn2 += [Pose(turn2[-1].p + sh_, turn2[-1].R), turn2[-1]]
                if E("RB_TMODE", "pitch") == "pitch":
                    # lift, yaw psi with the remote flat, then pitch END OVER END about its own y (the
                    # pinch axis) by theta: gravity stays in the case x-z plane, so neither cell drifts under its ledge
                    psi, th = math.radians(fl("RB_TPSI", 30)), math.radians(fl("RB_TTH", 140))
                    gp = vec("RB_TGP", "0.06,0.10,0.865")
                    Rz_ = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1.0]])
                    def Ry_(a):
                        return np.array([[math.cos(a), 0, math.sin(a)], [0, 1.0, 0], [-math.sin(a), 0, math.cos(a)]])
                    def pw(Rm, gg):
                        Rm = Rm @ R0
                        return PP._wrist_pose(sh, W, gg, Rm @ ul, Rm @ al)
                    lp = Pose(Pg.p + np.array([0, 0, fl("RB_TLIFT", 0.06)]), Pg.R)
                    flat = pw(Rz_, gp)
                    mids = [pw(Rz_ @ Ry_(th * f), gp) for f in (0.5, 1.0)]
                    turn = [lp, flat] + mids
                    shake = [Pose(mids[-1].p + sh_, mids[-1].R), mids[-1], Pose(mids[-1].p + sh_, mids[-1].R), mids[-1]]
                    back = [mids[0], flat, lp, Pose(Pg.p + np.array([0, 0, fl("RB_TPUT", 0.004)]), Pg.R)]
                G["tip0"] = (p0, R0, back[:-2])
                G["tip"] = dict(goals=[pre, Pg], turn=turn, shake=shake, turn2=turn2, back=back, up=[pre],
                                qo=sh.q(W + fl("RB_TOPEN", 0.02), fingers=4), qc=sh.q(W - fl("RB_TSQZ", 0.012), fingers=4))
            return G["tip"]

        def back_live(c):
            # measured put-back: remote pose in the hand NOW -> wrist goal that sets the remote at its start pose
            if E("RB_PBL", "0") != "1":
                return tipg(c)["back"]
            p0, R0, vias = G["tip0"]
            kk = c.kin; kk.sync(c.obs["mj_qpos"]); kk.mj.mj_kinematics(kk.m, kk.d)
            W = kk.wrist("R"); pm, Rm = obj(c, "remote")
            Rrel, prel = W.R.T @ Rm, W.R.T @ (pm - W.p)
            G["rel"] = (Rrel, prel)
            pt = p0 + np.array([fl("RB_PBX", 0.0), fl("RB_PBY", 0.0), fl("RB_PBZ", 0.003)])
            yw = math.radians(fl("RB_PBYAW", 0.0))
            Rt = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1.0]]) @ R0
            Rf = Rt @ Rrel.T; Wf = Pose(pt - Rf @ prel, Rf)
            up = Pose(Wf.p + np.array([0, 0, fl("RB_PBH", 0.05)]), Rf)
            print(f"PUTBACK prel_mm={np.round(1e3 * prel, 1).tolist()} Wf={np.round(Wf.p, 3).tolist()}", flush=True)
            return list(vias[:int(fl("RB_PBV", 1))]) + [up, Wf]

        def up_live(c):
            if E("RB_PBL", "0") != "1":
                return tipg(c)["up"]
            kk = c.kin; kk.sync(c.obs["mj_qpos"]); kk.mj.mj_kinematics(kk.m, kk.d); W = kk.wrist("R")
            return [Pose(W.p + np.array([0, 0, fl("RB_PBU", 0.06)]), W.R)]

        def tip_stage():
            g = lambda k: (lambda c: tipg(c)[k])
            return SP.Stage("C_tip", [
                SP.Move("tp_reach", "R", goals=g("goals"), hand_q=g("qo"), allow=("remote",), after=E("RB_TAFTER", "as_up"), T=fl("RB_TRT", 1.6),
                        step_kw=dict(hold_s=0.1)),
                SP.Raw(Step("tp_close", SP.LazyHand("R", g("qc"), fl("RB_TCLT", 0.3), name="tp_close"), lane="R", after=SP.AUTO)),
                SP.Move("tp_turn", "R", goals=g("turn"), hand_q=g("qc"), held="remote", T=fl("RB_TTT", 2.2), step_kw=dict(hold_s=0.1)),
                *([] if E("RB_NOSHAKE", "1") == "1" else [
                SP.Move("tp_shake", "R", goals=g("shake"), hand_q=g("qc"), held="remote", T=fl("RB_TST", 0.6), step_kw=dict(hold_s=0.05))]),
                *([SP.Move("tp_turn2", "R", goals=g("turn2"), hand_q=g("qc"), held="remote", T=fl("RB_TT2", 1.6), step_kw=dict(hold_s=0.05))]
                  if E("RB_TURN2", "0") == "1" else []),
                SP.Move("tp_back", "R", goals=back_live, hand_q=g("qc"), held="remote", ignore=tuple(x for x in E("RB_TBIG", "").split(",") if x), T=fl("RB_TBT", 2.0), step_kw=dict(hold_s=0.1)),
                SP.Raw(Step("tp_open", SP.LazyHand("R", g("qo"), 0.35, name="tp_open"), lane="R", after=SP.AUTO)),
                SP.Move("tp_up", "R", goals=up_live, hand_q=g("qo"), allow=("remote",), T=0.8, step_kw=dict(hold_s=0.05)),
            ], physics=True)

        NEWS = ("new_a", "new_b")

        def newg(c, cell, k):
            """Top pinch of a new cell (pinch line = world y-ish fore-aft, approach down, centre RB_NZ above the
            cell axis), carried by the rigid motion that puts the cell + along well k's + end, tilted RB_NTH deg with its
            case-tail end low against the tail wall (the earlier tilted insert), then released."""
            key = ("new", cell)
            if key not in G:
                po, Ro = obj(c, cell)
                rcn = c.info["constants"]["objects"]["remote"]
                r = float(rcn["cell"]["radius"])
                w_ = c.info["constants"]["objects"]["remote"]["wells"][k]
                hi_sign = float(w_["plus"]) * (1.0 if fl("RB_NTH", -40.0) >= 0 else -1.0)   # +1: the cell's + end goes high
                cen = po + Ro @ np.array([hi_sign * fl("RB_NOFF", 0.012), 0.0, r + fl("RB_NZ", 0.004)])
                if cell.startswith("remote_old"):     # a rolled cell's frame origin can be on top: centre + world-up offset
                    cen = po + Ro @ np.array([0.0, 0.0, r]) + np.array([0, 0, fl("RB_NZO", 0.004)])
                    print(f"OLDPICK {cell} centre_z_above_table_mm={1e3 * (cen[2] - float(c.info['constants']['table']['z_top'])):.1f}", flush=True)
                sh = PP.PinchShape.of(c, "R", tip=True, in_range="natural")
                W = 2 * r
                qc0 = sh.q(W - fl("RB_NSQZ", 0.014), fingers=2)
                ay = math.degrees(math.atan2(Ro[1, 0], Ro[0, 0]))
                best = None
                for du in ((0,) if E("RB_NSCAN_" + cell, E("RB_NSCAN", "0")) == "0" else (0, 15, -15, 25, -25)):          # pinch line within 25 deg of the cell's perpendicular, toward fore-aft
                    for base in ((90.0 + ay - ay,) if E("RB_NSCAN_" + cell, E("RB_NSCAN", "0")) == "0" else (ay + 90, ay - 90)):
                        uy = math.radians(base + du) if E("RB_NSCAN_" + cell, E("RB_NSCAN", "0")) == "1" else math.radians(fl("RB_NUY", 90.0)); u = np.array([math.cos(uy), math.sin(uy), 0.0])
                        if u[1] < 0.3:                    # thumb nearer the body (u = thumb -> fingers away)
                            continue
                        for tl in ((fl("RB_NTL", 0.0),) if E("RB_NSCAN_" + cell, E("RB_NSCAN", "0")) == "0" else (0, 20, 40, -20)):
                            from hoigenbench.skills.motion import _exp
                            a = _exp(math.radians(tl) * u) @ DOWN
                            P = PP._wrist_pose(sh, W, cen + fl("RB_NSH", -0.014) * u, u, a)
                            ok, err = PP.feasible(c, "R", P, qc0)
                            if best is None or err < best[0] - 1e-4:
                                best = (err, P, du, tl, base - ay)
                Pg = best[1]
                print(f"NEWPICK {cell} err={best[0]*1e3:.1f}mm du={best[2]} tl={best[3]} side={best[4]:.0f}", flush=True)
                pre = Pose(Pg.p + np.array([0, 0, fl("RB_NPRE", 0.05)]), Pg.R)
                lift = Pose(Pg.p + np.array([0, 0, fl("RB_NLIFT", 0.06)]), Pg.R)
                G[key] = dict(sh=sh, W=W, Pg=Pg, cen0=cen, ax0=Ro[:, 0].copy(), goals=[pre, Pg], lift=[lift],
                              qo=sh.q(W + fl("RB_NOPEN", 0.02), fingers=2), qc=sh.q(W - fl("RB_NSQZ", 0.014), fingers=2))
            return G[key]

        def newcarry(c, cell, k):
            d = G[("new", cell)]
            key = ("newc", cell)
            if key in G:
                return G[key]
            po, Ro = obj(c, cell)
            rcn = c.info["constants"]["objects"]["remote"]
            r = float(rcn["cell"]["radius"]); L = 0.0505
            pr, Rr = obj(c, "remote")
            w = rcn["wells"][k]; plus = float(w["plus"])
            th = math.radians(fl("RB_NTH", -40.0))
            cen_l = po + Ro @ np.array([0, 0, r]); ax_l = Ro[:, 0]
            t_ax = plus * math.cos(th) * Rr[:, 0] + plus * math.sin(th) * Rr[:, 2]
            v = np.cross(ax_l, t_ax); sn = np.linalg.norm(v); cs = float(ax_l @ t_ax)
            K_ = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            Rt = np.eye(3) + K_ + K_ @ K_ * ((1 - cs) / max(sn * sn, 1e-12))
            yc = 0.5 * (w["lo"][1] + w["hi"][1])
            sg = 1.0 if th >= 0 else -1.0     # th < 0: the head end low against the bay's head wall
            xe = w["lo"][0] + fl("RB_NGAP", 0.003) if sg > 0 else w["hi"][0] - fl("RB_NGAP", 0.003)
            low = np.array([xe, yc, w["lo"][2] + r + fl("RB_NZL", 0.002)])
            tc = pr + Rr @ (low + 0.5 * L * np.array([sg * math.cos(th), 0, sg * math.sin(th)]))
            Pg = d["lift"][0]                         # the wrist where the live cell pose was read (after the lift)
            from hoigenbench.skills.motion import _exp
            best = None
            for ph_ in (range(-90, 91, 15) if E("RB_NROLL", "0") == "" else (int(E("RB_NROLL", "0")),)):                # free roll about the cell's own axis (a cylinder): pick the reachable one
                Rt2 = _exp(math.radians(ph_) * t_ax) @ Rt
                P = Pose(tc + Rt2 @ (Pg.p - cen_l), Rt2 @ Pg.R)
                ok, err = PP.feasible(c, "R", P, d["qc"], obj=cell)
                if best is None or err < best[0] - 1e-4:
                    best = (err, P, ph_)
            ins = best[1]; Rh, ph = ins.R, ins.p
            print(f"NEWINS {cell} err={best[0]*1e3:.1f}mm roll={best[2]}", flush=True)
            above = Pose(ph + np.array([0, 0, fl("RB_NABOVE", 0.04)]), Rh)
            up = Pose(ph + np.array([0, 0, fl("RB_NUP", 0.05)]), Rh)
            print(f"NEWPLAN {cell} k={k} cen_l={np.round(cen_l,3)} tc={np.round(tc,3)} rot={math.degrees(math.atan2(sn, cs)):.0f}", flush=True)
            G[key] = dict(carry=[above, ins], up=[up])
            return G[key]

        def clrg(c, cell, k):
            """Clear the pick site: an old cell lying within RB_CLRD of the new cell's thumb site is pushed RB_CLRL away with
            the closed R pinch tip (direction chosen from 8 so the start/end keep clear of the other cells and the remote)."""
            key = ("clr", cell)
            if key not in G:
                pn, _ = obj(c, cell)
                ng = newg(c, cell, k)
                fallback = dict(reach=ng["goals"][:1], push=ng["goals"][:1], up=ng["goals"][:1], tgt=None)
                sh, Wc = ng["sh"], 0.004
                thumb = pn + np.array([0.0, -0.014, 0.0])
                zt = float(c.info["constants"]["table"]["z_top"])
                cands = []
                for o_ in ("remote_old_a", "remote_old_b"):
                    po_, _ = obj(c, o_)
                    if abs(po_[2] - pn[2]) < 0.02 and np.linalg.norm((po_ - thumb)[:2]) < fl("RB_CLRD", 0.026):
                        cands.append((np.linalg.norm((po_ - thumb)[:2]), o_, po_))
                if not cands:
                    print(f"CLEAR {cell}: site clear", flush=True); G[key] = fallback; return fallback
                _, oc, po_ = min(cands, key=lambda t: t[0])
                pr, Rr = obj(c, "remote")
                others = [obj(c, x)[0] for x in ("new_a", "new_b", "remote_old_a", "remote_old_b") if x != oc]
                L_ = fl("RB_CLRL", 0.035); zc = zt + fl("RB_CLRZ", 0.009)
                best = None
                for ang in range(0, 360, 45):
                    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0.0])
                    st = po_ - d * fl("RB_CLRS", 0.017); en = po_ + d * L_
                    st[2] = en[2] = zc
                    def clear(p):
                        m = min(np.linalg.norm((p - q)[:2]) for q in others)
                        loc = Rr.T @ (p - pr)
                        rm = max(abs(loc[0]) - 0.12, abs(loc[1]) - 0.03)
                        return min(m, rm + 0.02)
                    sc = min(clear(st), clear(en) - 0.008, clear(0.5 * (st + en)))
                    u = np.array([-d[1], d[0], 0.0])
                    if u[1] < 0:
                        u = -u
                    Ps = PP._wrist_pose(sh, Wc, st, u, DOWN)
                    ok, err = PP.feasible(c, "R", Ps, sh.q(Wc, fingers=2))
                    sc -= 3 * err
                    if best is None or sc > best[0]:
                        best = (sc, ang, st, en, u)
                sc, ang, st, en, u = best
                Ps, Pe = (PP._wrist_pose(sh, Wc, p, u, DOWN) for p in (st, en))
                print(f"CLEAR {cell}: push {oc} ang={ang} score_mm={1e3 * sc:.1f} st={np.round(st, 3).tolist()}", flush=True)
                G[key] = dict(reach=[Pose(Ps.p + np.array([0, 0, 0.04]), Ps.R), Ps], push=[Pe],
                              up=[Pose(Pe.p + np.array([0, 0, 0.05]), Pe.R)], tgt=oc, q=sh.q(Wc, fingers=2))
            return G[key]

        def discg(c, cell, k):
            """Set aside an old cell lying at the new cell's thumb site: pinch it (scan), lift, carry RB_DISC (world dx,dy),
            release low, up. Falls back to the new cell's pre-pose (no-op) when the site is clear."""
            key = ("disc", cell)
            if key not in G:
                pn, _ = obj(c, cell)
                ng = newg(c, cell, k)
                thumb = pn + np.array([0.0, -0.014, 0.0])
                cands = []
                for o_ in ("remote_old_a", "remote_old_b"):
                    po_, _ = obj(c, o_)
                    if abs(po_[2] - pn[2]) < 0.02 and np.linalg.norm((po_ - thumb)[:2]) < fl("RB_CLRD", 0.026):
                        cands.append((np.linalg.norm((po_ - thumb)[:2]), o_))
                if not cands:
                    print(f"DISCARD {cell}: site clear", flush=True)
                    G[key] = dict(tgt=None, goals=ng["goals"][:1], down=ng["goals"][:1], lift=ng["goals"][:1], carry=ng["goals"][:1],
                                  up=ng["goals"][:1], qo=ng["qo"], qc=ng["qo"])
                    return G[key]
                oc = min(cands)[1]
                os.environ.setdefault("RB_NSCAN_" + oc, "1")
                og = newg(c, oc, k)
                dv = np.r_[vec("RB_DISC", "0.07,0.0"), 0.0]
                Pd = Pose(og["Pg"].p + dv + np.array([0, 0, fl("RB_DISCZ", 0.008)]), og["Pg"].R)
                print(f"DISCARD {cell}: {oc} -> +{np.round(dv, 3).tolist()}", flush=True)
                G[key] = dict(tgt=oc, goals=og["goals"][:1], down=og["goals"][1:], lift=og["lift"],
                              carry=[Pose(og["lift"][0].p + dv, og["Pg"].R), Pd], up=[Pose(Pd.p + np.array([0, 0, 0.05]), Pd.R)],
                              qo=og["qo"], qc=og["qc"])
            return G[key]

        def disc_stage(cell, k):
            g = lambda kk: (lambda c: discg(c, cell, k)[kk])
            ig = ("table", "remote_old_a", "remote_old_b", "new_b", "new_a")
            # site clear -> skip the no-op down/close/lift/carry/open/up (they parked R ~4 s)
            sk = (lambda c: E("RB_DSKIP", "1") == "1" and ("disc", cell) in G and G[("disc", cell)]["tgt"] is None)
            return SP.Stage(f"N_disc_{cell}", [
                SP.Move(f"{cell}_dsc_reach", "R", goals=g("goals"), hand_q=g("qo"), ignore=("remote_old_a", "remote_old_b"), after=SP.AUTO, T=1.0, step_kw=dict(hold_s=0.05)),
                SP.Move(f"{cell}_dsc_down", "R", goals=g("down"), hand_q=g("qo"), ignore=ig, T=0.6, step_kw=dict(hold_s=0.05), step_opts=dict(skip_if=sk)),
                SP.Raw(Step(f"{cell}_dsc_close", SP.LazyHand("R", g("qc"), 0.3, name=f"{cell}_dsc_close"), lane="R", after=SP.AUTO, skip_if=sk)),
                SP.Move(f"{cell}_dsc_lift", "R", goals=g("lift"), hand_q=g("qc"), ignore=ig, T=0.6, step_kw=dict(hold_s=0.05), step_opts=dict(skip_if=sk)),
                SP.Move(f"{cell}_dsc_carry", "R", goals=g("carry"), hand_q=g("qc"), ignore=ig, T=1.0, step_kw=dict(hold_s=0.05), step_opts=dict(skip_if=sk)),
                SP.Raw(Step(f"{cell}_dsc_open", SP.LazyHand("R", g("qo"), 0.3, name=f"{cell}_dsc_open"), lane="R", after=SP.AUTO, skip_if=sk)),
                SP.Move(f"{cell}_dsc_up", "R", goals=g("up"), hand_q=g("qo"), ignore=ig, T=0.5, step_kw=dict(hold_s=0.05), step_opts=dict(skip_if=sk)),
            ], physics=True)

        def clr_stage(cell, k):
            g = lambda kk: (lambda c: clrg(c, cell, k)[kk])
            hqf = lambda c: clrg(c, cell, k).get("q") if clrg(c, cell, k)["tgt"] else newg(c, cell, k)["qo"]
            return SP.Stage(f"N_clr_{cell}", [
                SP.Move(f"{cell}_clr_reach", "R", goals=g("reach"), hand_q=hqf, ignore=("remote_old_a", "remote_old_b", "table"), after=SP.AUTO, T=1.0, step_kw=dict(hold_s=0.05)),
                SP.Move(f"{cell}_clr_push", "R", goals=g("push"), hand_q=hqf, ignore=("remote_old_a", "remote_old_b", "table"), T=fl("RB_CLRT", 1.0), step_kw=dict(hold_s=0.05)),
                SP.Move(f"{cell}_clr_up", "R", goals=g("up"), hand_q=hqf, ignore=("remote_old_a", "remote_old_b"), T=0.5, step_kw=dict(hold_s=0.05)),
            ], physics=True)

        def new_stage(tag, cell, k):
            g = lambda kk: (lambda c: newg(c, cell, k)[kk])
            h = lambda kk: (lambda c: newcarry(c, cell, k)[kk])
            return SP.Stage(tag, [
                SP.Move(f"{cell}_reach", "R", goals=lambda c: newg(c, cell, k)["goals"][:1], hand_q=g("qo"), allow=(cell,), ignore=("remote_old_a", "remote_old_b"), after=SP.AUTO, T=fl("RB_NRT", 1.4), step_kw=dict(hold_s=0.05)),
                SP.Move(f"{cell}_down", "R", goals=lambda c: newg(c, cell, k)["goals"][1:], hand_q=g("qo"), allow=(cell,), ignore=tuple(x for x in E("RB_NIGR", "table,remote_old_a,remote_old_b,new_a").split(",") if x), T=fl("RB_NDT", 0.6), step_kw=dict(hold_s=0.1)),
                SP.Raw(Step(f"{cell}_close", SP.LazyHand("R", g("qc"), 0.3, name=f"{cell}_close"), lane="R", after=SP.AUTO)),
                SP.Move(f"{cell}_lift", "R", goals=g("lift"), hand_q=g("qc"), held=cell, T=0.7, step_kw=dict(hold_s=0.05)),
                SP.Move(f"{cell}_carry", "R", goals=h("carry"), hand_q=g("qc"), held=cell, allow=("remote",), ignore=tuple(x for x in E("RB_NIGC", "remote,table,new_a,new_b").split(",") if x), T=fl("RB_NCT", 1.8), step_kw=dict(hold_s=0.1)),
                SP.Raw(Step(f"{cell}_open", SP.LazyHand("R", g("qo"), 0.3, name=f"{cell}_open"), lane="R", after=SP.AUTO)),
                *([] if fl("RB_NPUSH", 0.0) <= 0 else [
                    # press the released cell down into its well with the closed fingertips (it rests ~1-2 mm proud)
                    SP.Raw(Step(f"{cell}_pc", SP.LazyHand("R", g("qc"), 0.25, name=f"{cell}_pc"), lane="R", after=SP.AUTO)),
                    SP.Move(f"{cell}_push", "R", goals=lambda c: [Pose(newcarry(c, cell, k)["carry"][1].p - np.array([0, 0, fl("RB_NPUSH", 0.0)]), newcarry(c, cell, k)["carry"][1].R)],
                            hand_q=g("qc"), allow=(cell, "remote"), ignore=(cell, "remote", "table", "new_a", "new_b"), T=0.5, step_kw=dict(hold_s=0.15))]),
                SP.Move(f"{cell}_up", "R", goals=h("up"), hand_q=g("qo"), allow=(cell, "remote"), T=0.6, step_kw=dict(hold_s=0.05)),
            ], physics=True)

        # ------------------------------------------------------------ stages F: cover back on
        def cpk(c):
            """Re-pick the cover where it rests: the same top side-edge pinch near its tail edge, by the cover's yaw only."""
            if "cp" not in G:
                pc, Rc = obj(c, "remote_cover")
                kc = c.info["constants"]["objects"]["remote_cover"]
                lo, hi = (np.asarray(v, float) for v in kc["aabb"])
                cen = pc + Rc @ np.array([lo[0] + fl("RB_CBACK", 0.007), 0.0, 0.5 * (lo[2] + hi[2])])
                w = float(hi[1] - lo[1])
                sh = PP.PinchShape.of(c, "L", tip=True, in_range=E("RB_PSR", "natural"))
                u = Rc[:, 1].copy(); u[2] = 0.0; u /= np.linalg.norm(u)
                Pg = PP._wrist_pose(sh, w, cen, u, DOWN)
                qo, qc = sh.q(w + fl("RB_OPEN", 0.022), fingers=1), sh.q(w - fl("RB_SQZ", 0.010), fingers=1)
                G["cp"] = dict(goals=[Pose(Pg.p + np.array([0.0, 0.0, 0.04]), Pg.R), Pg], qo=qo, qc=qc,
                               lift=[Pose(Pg.p + np.array([0.0, 0.0, fl("RB_CLIFT", 0.03)]), Pg.R)])
                print("CPICK cover", np.round(pc, 3).tolist(), "zaxis", np.round(Rc[:, 2], 2).tolist(), "u", np.round(u, 2).tolist(), flush=True)
            return G["cp"]

        def clay(c):
            """Carry: the cover laid on its rails RB_CLX toward the tail (case x) and RB_CLZ above them; the wrist from the
            planned lift pose and the live cover pose (rigid hold)."""
            if "cl" not in G:
                Pw = cpk(c)["lift"][0]
                pc, Rc = obj(c, "remote_cover")
                pr, Rr = obj(c, "remote")
                kcl = c.info["constants"]["objects"]["remote"]["cover_closed"]
                pcw, Rcw = Pw.R.T @ (pc - Pw.p), Pw.R.T @ Rc
                pt = pr + Rr @ (np.asarray(kcl["pos"], float) + np.array([fl("RB_CLX", -0.016), 0.0, fl("RB_CLZ", 0.002)]))
                Rw = Rr @ Rcw.T
                pw = pt - Rw @ pcw
                G["cl"] = dict(carry=[Pose(pw + np.array([0.0, 0.0, fl("RB_CVZ", 0.03)]), Rw), Pose(pw, Rw)],
                               up=[Pose(pw + np.array([0.0, -0.01, 0.04]), Rw)])
                print("CLAY target", np.round(pt, 3).tolist(), "wrist", np.round(pw, 3).tolist(), flush=True)
            return G["cl"]

        def cpush(c):
            """Index pad on the cover's top, tail side of its ridge, pressed RB_CD2 and dragged toward the head until the
            cover is RB_COV past closed (the stop under the lips ends it)."""
            if "cpu" not in G:
                g = cov(c)
                pr, Rr = obj(c, "remote")
                pc, _ = obj(c, "remote_cover")
                kcl = c.info["constants"]["objects"]["remote"]["cover_closed"]
                d = Rr.T @ (pc - pr) - np.asarray(kcl["pos"], float)
                x0 = float(kcl["pos"][0] + d[0]) + fl("RB_CPX", -0.029)
                L = -float(d[0]) + fl("RB_COV", 0.004)
                P = lambda x, z: pr + Rr @ np.array([x, fl("RB_CY", -0.007), z])
                R = g["R"]
                z1 = COVER_TOP + d[2] + CZ - fl("RB_CD2", 0.001)
                w = [{"p": P(x0, COVER_TOP + d[2] + fl("RB_HOV", 0.006)), "R": R, "T": 0.5, "servo": 2, "Tf": 0.25},
                     {"p": P(x0, z1), "R": R, "T": 0.4}]
                nd = 5
                for i in range(1, nd + 1):
                    w.append({"p": P(x0 + L * i / nd, z1 - fl("RB_CDZ", 0.0) * (i / nd)), "R": R, "T": fl("RB_CPT", 1.5) / nd})
                w.append({"p": P(x0 + L, COVER_TOP + 0.03), "R": R, "T": 0.5})
                if E("RB_CPEDGE", "0") == "1":
                    # push the cover's TAIL EDGE horizontally (fingertip behind it), no press on its top
                    lo_x = float(c.info["constants"]["objects"]["remote_cover"]["aabb"][0][0])
                    x0 = float(kcl["pos"][0] + d[0]) + lo_x - fl("RB_CEB", 0.012)
                    Pe = lambda x, z: pr + Rr @ np.array([x, fl("RB_CEY", 0.0), z])
                    zc = fl("RB_CEZ", 0.020)
                    w = [{"p": Pe(x0, COVER_TOP + d[2] + 0.015), "R": R, "T": 0.5, "servo": 2, "Tf": 0.25},
                         {"p": Pe(x0, zc), "R": R, "T": 0.5}]
                    for i in range(1, nd + 1):
                        w.append({"p": Pe(x0 + L * i / nd, zc), "R": R, "T": fl("RB_CPT", 1.5) / nd})
                    w.append({"p": Pe(x0 + L - 0.008, COVER_TOP + 0.03), "R": R, "T": 0.5})
                    if E("RB_CPTOP", "0") == "1":
                        # then press the closed cover's top once (seat it; a real cover is pressed to click)
                        xt_ = float(kcl["pos"][0]) + fl("RB_CTX", -0.018)
                        Pt = lambda z: pr + Rr @ np.array([xt_, fl("RB_CY", -0.007), z])
                        w += [{"p": Pt(COVER_TOP + 0.012), "R": R, "T": 0.5},
                              {"p": Pt(COVER_TOP - fl("RB_CTD", 0.0015)), "R": R, "T": 0.4},
                              {"p": Pt(COVER_TOP - fl("RB_CTD", 0.0015)), "R": R, "T": 0.4},
                              {"p": Pt(COVER_TOP + 0.03), "R": R, "T": 0.5}]
                    P = Pe
                reach = Pose(P(x0, COVER_TOP + 0.035) - R @ g["pt"], R)
                G["cpu"] = dict(w=w, reach=[reach])
                if E("RB_CPDBG", "0") == "1":
                    ko = FH.keep_outs(c, "L", table=True, other_arm=False, finger_table_m=0.0)
                    print("CPDBG ik_mm", [round(1e3 * FH.solve(c, "L", Pose(x["p"] - R @ g["pt"], R), g["qh"], ko).pos_err_m, 1) for x in w], flush=True)
                print("CPUSH d mm", np.round(1e3 * d, 1).tolist(), "x0", round(x0, 4), "L", round(L, 4), flush=True)
            return G["cpu"]

        def close_stages():
            F1 = SP.Stage("F_repick", [
                SP.Move("cc_reach", "L", goals=lambda c: cpk(c)["goals"], hand_q=lambda c: cpk(c)["qo"], allow=("remote_cover",),
                        ignore=tuple(x for x in E("RB_CIGR", "table").split(",") if x), after="R_home2", T=fl("RB_CRT2", 1.6), step_kw=dict(efforts=EFFL, hold_s=0.1)),
                SP.Raw(Step("cc_close", SP.LazyHand("L", lambda c: cpk(c)["qc"], 0.4, efforts=EFFL, name="cc_close"), lane="L", after=SP.AUTO)),
                SP.Move("cc_lift", "L", goals=lambda c: cpk(c)["lift"], hand_q=lambda c: cpk(c)["qc"], held="remote_cover", T=0.6, step_kw=dict(efforts=EFFL, hold_s=0.05)),
                SP.Move("cc_carry", "L", goals=lambda c: clay(c)["carry"], hand_q=lambda c: cpk(c)["qc"], held="remote_cover", allow=("remote",),
                        ignore=tuple(x for x in E("RB_CIGC", "remote").split(",") if x), T=fl("RB_CCT", 1.6), step_kw=dict(efforts=EFFL, hold_s=0.1)),
                SP.Raw(Step("cc_open", SP.LazyHand("L", lambda c: cpk(c)["qo"], 0.3, efforts=EFFL, name="cc_open"), lane="L", after=SP.AUTO)),
                SP.Move("cc_up", "L", goals=lambda c: clay(c)["up"], hand_q=lambda c: cpk(c)["qo"], allow=("remote_cover", "remote"), T=0.5, step_kw=dict(hold_s=0.05)),
            ], physics=True)
            F2 = SP.Stage("F_push", [
                SP.Move("cp_reach", "L", goals=lambda c: cpush(c)["reach"], hand_q=lambda c: cov(c)["qh"], allow=("remote_cover", "remote"), T=0.7, step_kw=dict(hold_s=0.05)),
                SP.Raw(Step("cp_drag", TipServo("L", lambda c: cpush(c)["w"], lambda c: cov(c)["pt"], lambda c: cov(c)["qh"],
                                                ko=lambda c: FH.keep_outs(c, "L", table=True, other_arm=False, finger_table_m=0.0),
                                                name="cp_drag"), lane="L", after=SP.AUTO)),
            ], physics=True)
            F3 = SP.Stage("Z3_home", [SP.Raw(Step("L_home3", JH.JointHome("L", T=1.6, retreat=None, scene=("remote", "remote_cover") + NEWS), lane="L", after=SP.AUTO))])
            return [F1, F2, F3][: int(E("RB_CNUM", "3"))]

        B0 = SP.Stage("B_aside", [
            SP.Move("as_carry", "L", goals=lambda c: pinch(c)["aside"], hand_q=lambda c: pinch(c)["qc"], held="remote_cover",
                    ignore=tuple(x for x in E("RB_ASIG", "").split(",") if x),
                    T=fl("RB_AST", 1.6), step_kw=dict(efforts=EFFL, hold_s=0.2)),
            SP.Raw(Step("as_open", SP.LazyHand("L", lambda c: pinch(c)["qr"], 0.4, efforts=EFFL, name="as_open"), lane="L", after=SP.AUTO)),
            SP.Move("as_up", "L", goals=lambda c: pinch(c)["up"], hand_q=lambda c: pinch(c)["qo"], allow=("remote_cover",),
                    T=0.8, step_kw=dict(hold_s=0.1)),
        ], physics=True)
        HOLD = E("RB_HOLD", "0") == "1"
        SEAT = E("RB_SEAT", "0") == "1"

        def hold_goals(c):
            # the L hand keeps the cover pinched (no set-down, no re-pick): carry it to a hold pose out of R's way
            if "hd" not in G:
                pk = pinch(c)
                zt = float(c.info["constants"]["table"]["z_top"])
                if E("RB_HDP"):
                    h = vec("RB_HDP", "-0.20,0.08,0.10")
                    G["hd"] = [Pose(np.array([h[0], h[1], zt + h[2]]), pk["aside"][0].R)]
                else:
                    G["hd"] = [pk["aside"][0]]
            return G["hd"]

        class Drift(TipServo):
            dur = None
            """The held cover moves on a slow horizontal loop (constant speed) while the other hand works."""
            def start(self, ctx):
                try:
                    self._start(ctx)
                except Exception:
                    import traceback; traceback.print_exc(); sys.stdout.flush(); raise

            def _start(self, ctx):
                FH.ArmDriver.of(ctx, self.side).claim(self)
                self.hq = self.hq_fn(ctx) if callable(self.hq_fn) else dict(self.hq_fn)
                self.t_start = ctx.t
                if "drift" not in G:
                    kk = ctx.kin; kk.sync(ctx.obs["mj_qpos"]); kk.mj.mj_kinematics(kk.m, kk.d)
                    W = kk.wrist(self.side); c0, R0 = np.asarray(W.p, float), np.asarray(W.R, float)
                    r0, dt, H = fl("RB_DRR", 0.02), 0.1, fl("RB_DRH", 60.0)
                    w = 2 * math.pi / fl("RB_DRT", 4.0)
                    ko = FH.keep_outs(ctx, self.side, table=True, other_arm=False)
                    qs, errs = [], []
                    for k in range(int(H / dt) + 1):
                        tt = k * dt
                        th = w * tt + 0.2 * math.sin(2 * math.pi * tt / 7.3)
                        r = r0 * (1.0 + 0.2 * math.sin(2 * math.pi * tt / 9.1 + 1.0)) * min(1.0, tt / 1.0)
                        p = c0 + np.array([r * (1.0 - math.cos(th)), r * math.sin(th), fl("RB_DRZ0", 0.004) * min(1.0, tt) + 0.25 * r * (1.0 - math.cos(0.5 * th))])
                        sol = FH.solve(ctx, self.side, Pose(p, R0), self.hq, ko, restarts=False)
                        errs.append(round(1e3 * sol.pos_err_m, 1))
                        qs.append({n: float(v) for n, v in FH.arm_q(sol, self.side, self.hq).items() if n.split("_")[0] not in ("Spine1", "Spine2", "Chest")})
                    G["drift"] = dict(qs=qs, t0=ctx.t, dt=dt)
                    print("DRIFT ik_mm max", max(errs), "n", len(errs), flush=True)
                self.t_expected_end = ctx.t + 90.0

            def step(self, ctx):
                try:
                    return self._step(ctx)
                except Exception:
                    import traceback; traceback.print_exc(); sys.stdout.flush(); raise

            def _step(self, ctx):
                if FH.ArmDriver.of(ctx, self.side).superseded(self):
                    print("DRIFT superseded", round(ctx.t, 2), flush=True)
                    return Status.DONE
                if self.until is not None and self.until(ctx):
                    return Status.DONE
                if self.dur is not None and ctx.t - self.t_start >= self.dur:
                    return Status.DONE
                D = G["drift"]; qs = D["qs"]
                ph = min((ctx.t - D["t0"]) / D["dt"], len(qs) - 1.001)
                k = int(ph); u = ph - k
                a, b = qs[k], qs[k + 1]
                if E("RB_DRRET", "1") == "1" and self.dur is None and G.get("shup_t") is not None:
                    # R is done; ease the held cover back to the hold pose (the lay plans from there)
                    if "dret" not in G:
                        G["dret"] = (ctx.t, {n: a[n] + u * (b[n] - a[n]) for n in a})
                    t_r, q_r = G["dret"]; x = min(1.0, (ctx.t - t_r) / fl("RB_DRRT", 0.8)); x = x * x * (3 - 2 * x)
                    a, b, u = q_r, {n: q_r[n] + x * (qs[0][n] - q_r[n]) for n in q_r}, 1.0
                FH.write(ctx, {**{n: a[n] + u * (b[n] - a[n]) for n in a}, **self.hq})
                PP.grip_effort(ctx, self.side, 1.0)
                return Status.RUNNING

        def _dw(d):
            d.dur = fl("RB_HDW", 1.4)
            return d

        hold_done = lambda c: G.get("shup_t") is not None and c.t >= G["shup_t"] + fl("RB_HDE", 0.9)
        BH = SP.Stage("B_hold", [
            SP.Move("hd_carry", "L", goals=hold_goals, hand_q=lambda c: pinch(c)["qc"], held="remote_cover",
                    T=fl("RB_HDT", 1.6), step_kw=dict(efforts=EFFL, hold_s=0.1)),
            (SP.Raw(Step("hd_wait", _dw(Drift("L", lambda c: [], np.zeros(3), lambda c: pinch(c)["qc"], name="hd_wait")), lane="L", after=SP.AUTO))
             if E("RB_DRWAIT", "1") == "1" else
             SP.Raw(Step("hd_wait", SP.LazyHand("L", lambda c: pinch(c)["qc"], fl("RB_HDW", 1.4), efforts=EFFL, name="hd_wait"), lane="L", after=SP.AUTO))),
            *([] if E("RB_DRIFT", "0") == "1" else [SP.Raw(Step("hd_hold", SP.LazyHand("L", lambda c: pinch(c)["qc"], 0.3, efforts=EFFL, name="hd_hold",
                                               hold_until=lambda c: G.get("shup_t") is not None and c.t >= G["shup_t"] + fl("RB_HDE", 0.9)),
                        lane="L", after=SP.AUTO, timeout_s=fl("RB_HDTO", 85.0)))]),
            *([SP.Raw(Step("hd_drift", Drift("L", lambda c: [], np.zeros(3), lambda c: pinch(c)["qc"], until=hold_done, name="hd_drift"),
                           lane="L", after=SP.AUTO, timeout_s=fl("RB_HDTO", 85.0)))] if E("RB_DRIFT", "0") == "1" else []),
        ], physics=True)

        def shg(c):
            # R re-grasps the remote exactly as it released it (stored in-hand pose) and sets it back at its start pose
            if "sh" not in G:
                pm, Rm = obj(c, "remote")
                if E("RB_SHREL", "0") == "1":
                    Rrel, prel = G["rel"]
                    Rw = Rm @ Rrel.T
                    Pg = Pose(pm - Rw @ prel + np.array([0, 0, fl("RB_SHGZ", 0.0)]), Rw)
                else:   # the designed tip-out grasp (tipg) on the live remote pose
                    sh = PP.PinchShape.of(c, "R", tip=False, in_range="natural")
                    ph = math.radians(fl("RB_TPH", -4.0))
                    cl = np.array([fl("RB_TX0", 0.033), 0.0, fl("RB_TZC", 0.020)])
                    al = math.cos(ph) * np.array([0.0, 0.0, -1.0]) + math.sin(ph) * np.array([-1.0, 0.0, 0.0])
                    Pg = PP._wrist_pose(sh, fl("RB_TW", 0.047), pm + Rm @ cl, Rm @ np.array([0.0, 1.0, 0.0]), Rm @ al)
                G["sh"] = dict(goals=[Pose(Pg.p + np.array([0, 0, 0.05]), Pg.R), Pg])
            return G["sh"]

        def sh_back(c):
            p0, R0, _ = G["tip0"]
            kk = c.kin; kk.sync(c.obs["mj_qpos"]); kk.mj.mj_kinematics(kk.m, kk.d)
            W = kk.wrist("R"); pm, Rm = obj(c, "remote")
            Rrel, prel = W.R.T @ Rm, W.R.T @ (pm - W.p)
            pt = p0 + np.array([fl("RB_SHX", 0.0), fl("RB_SHY", 0.0), fl("RB_SHZ", 0.003)])
            yw = math.radians(fl("RB_SHYAW", 0.0))
            Rt = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1.0]]) @ R0
            Rf = Rt @ Rrel.T; Wf = Pose(pt - Rf @ prel, Rf)
            h = np.array([0, 0, fl("RB_SHH", 0.025)])
            Ws = Pose(np.asarray(W.p, float), np.asarray(W.R, float))
            print(f"SHIFT from {np.round(pm, 3).tolist()} to {np.round(pt, 3).tolist()}", flush=True)
            return [Pose(Ws.p + h, Ws.R), Pose(Wf.p + h, Rf), Wf]

        def lay_live(c):
            # the cover's lay pose on its rails from the LIVE wrist / cover / remote (rigid hold)
            if "cll" not in G:
                kk = c.kin; kk.sync(c.obs["mj_qpos"]); kk.mj.mj_kinematics(kk.m, kk.d)
                W = kk.wrist("L")
                pc, Rc = obj(c, "remote_cover")
                pr, Rr = obj(c, "remote")
                kcl = c.info["constants"]["objects"]["remote"]["cover_closed"]
                Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
                pcw, Rcw = WR.T @ (pc - Wp), WR.T @ Rc
                pt = pr + Rr @ (np.asarray(kcl["pos"], float) + np.array([fl("RB_CLX", -0.016), fl("RB_CLY", 0.0), fl("RB_CLZ", 0.002)]))
                Rw = Rr @ Rcw.T
                pw = pt - Rw @ pcw
                G["cll"] = dict(carry=[Pose(pw + np.array([0.0, 0.0, fl("RB_CVZ", 0.03)]), Rw), Pose(pw, Rw)],
                                up=[Pose(pw + np.array([0.0, -0.01, 0.04]), Rw)])
                print("LAYLIVE target", np.round(pt, 3).tolist(), "wrist", np.round(pw, 3).tolist(), flush=True)
            return G["cll"]

        def rpad(c):
            # R index pad pointing down-forward (seat the new cells)
            if "rp" not in G:
                qh = hq("R", {**LIDF_Q, **TUCK})
                pf = dd.pad_frame(c, "R", qh, fingers=("Index",), point="pads")
                pitch = math.radians(fl("RB_SPP", 40.0))
                fh = FH.unit(vec("RB_SPF", "-0.3,1,0"))
                f = FH.unit(math.cos(pitch) * fh + math.sin(pitch) * DOWN)
                n = FH.unit(DOWN - (DOWN @ f) * f)
                P = dd.pad_pose(pf, np.zeros(3), DOWN, f, 0.0, n_w=n)
                G["rp"] = dict(pt=np.asarray(pf[0], float), R=np.asarray(P.R, float), qh=qh)
            return G["rp"]

        def seat_wps(cell, last):
            def f(c):
                g = rpad(c)
                pcl, Rcl = obj(c, cell)
                top = pcl + Rcl @ np.array([fl("RB_SEX", 0.0), 0.0, 0.0145])
                R = g["R"]
                w = [{"p": top + np.array([0, 0, 0.015]), "R": R, "T": 0.9, "servo": 2, "Tf": 0.25},
                     {"p": top - np.array([0, 0, fl("RB_SEATD", 0.002)]), "R": R, "T": 0.5},
                     {"p": top - np.array([0, 0, fl("RB_SEATD", 0.002)]), "R": R, "T": 0.3},
                     {"p": top + np.array([0, 0, 0.03]), "R": R, "T": 0.5}]
                if last:
                    G["shup_t"] = c.t + 2.8
                ko = FH.keep_outs(c, "R", table=True, other_arm=False, finger_table_m=0.0)
                print(f"SEAT {cell} top {np.round(top, 4).tolist()} ik_mm", [round(1e3 * FH.solve(c, "R", Pose(x["p"] - R @ g["pt"], R), g["qh"], ko).pos_err_m, 1) for x in w], flush=True)
                return w
            return f

        def shift_stages():
            g = lambda k: (lambda c: tipg(c)[k])
            M = SP.Stage("M_shift", [
                SP.Move("sh_reach", "R", goals=lambda c: shg(c)["goals"], hand_q=g("qo"), allow=("remote",), after=SP.AUTO,
                        ignore=tuple(x for x in E("RB_SHIG", "").split(",") if x), T=fl("RB_SHRT", 1.4), step_kw=dict(hold_s=0.1)),
                SP.Raw(Step("sh_close", SP.LazyHand("R", g("qc"), 0.3, name="sh_close"), lane="R", after=SP.AUTO)),
                SP.Move("sh_back", "R", goals=sh_back, hand_q=g("qc"), held="remote", ignore=tuple(x for x in E("RB_TBIG", "").split(",") if x),
                        T=fl("RB_SHT", 2.2), step_kw=dict(hold_s=0.1)),
                SP.Raw(Step("sh_open", SP.LazyHand("R", g("qo"), 0.35, name="sh_open"), lane="R", after=SP.AUTO)),
                SP.Move("sh_up", "R", goals=lambda c: ((None if SEAT else G.__setitem__("shup_t", c.t)), up_live(c))[1], hand_q=g("qo"), allow=("remote",), T=0.8, step_kw=dict(hold_s=0.05)),
                *[SP.Raw(Step(f"st_{cl}", TipServo("R", seat_wps(cl, i == 1), lambda c: rpad(c)["pt"], lambda c: rpad(c)["qh"],
                                                    ko=lambda c: FH.keep_outs(c, "R", table=True, other_arm=False, finger_table_m=0.0), name=f"st_{cl}"),
                              lane="R", after=SP.AUTO)) for i, cl in enumerate(NEWS if SEAT else ())],
                SP.Raw(Step("R_home4", JH.JointHome("R", T=1.6, retreat=None, scene=("remote", "remote_cover") + NEWS), lane="R", after=SP.AUTO)),
            ], physics=True)
            F = SP.Stage("F_lay", [
                SP.Move("cl_carry", "L", goals=lambda c: lay_live(c)["carry"], hand_q=lambda c: pinch(c)["qc"], held="remote_cover", allow=("remote",),
                        ignore=tuple(x for x in E("RB_CIGC", "remote").split(",") if x), after=E("RB_CLAFT", "hd_hold"), T=fl("RB_CCT", 1.6), step_kw=dict(efforts=EFFL, hold_s=0.1)),
                SP.Raw(Step("cl_open", SP.LazyHand("L", lambda c: pinch(c)["qo"], 0.3, efforts=EFFL, name="cl_open"), lane="L", after=SP.AUTO)),
                SP.Move("cl_up", "L", goals=lambda c: lay_live(c)["up"], hand_q=lambda c: pinch(c)["qo"], allow=("remote_cover", "remote"), T=0.5, step_kw=dict(hold_s=0.05)),
            ], physics=True)
            return [M, F]

        out = [A, BH if HOLD else (B if E("RB_PARK", "0") == "1" else B0)]
        if STAGE >= 3:
            out.append(cell_stage("C_oldA", "remote_old_a", vec("RB_AXA", "0.07,0.05"), "E2"))
        if STAGE >= 4:
            out.append(cell_stage("D_oldB", "remote_old_b", vec("RB_AXB", "0.10,0.07"), "E3"))
        if E("RB_TIP", "1") == "1":
            out.append(tip_stage())
        out.append(SP.Stage("Z_home", ([] if HOLD else [SP.Raw(Step("L_home", JH.JointHome("L", T=1.6, retreat=None, scene=("remote", "remote_cover")), lane="L", after=SP.AUTO))]) + [
                                       SP.Raw(Step("R_home", JH.JointHome("R", T=1.6, retreat=None, scene=("remote", "remote_cover")), lane="R", after=(SP.AUTO if STAGE >= 3 else out[-1].items[-1].name)))]))
        if E("RB_NEW", "1") == "1":
            for k, cell in ((0, "new_a"), (1, "new_b"))[: int(E("RB_NNUM", "2"))]:
                if cell in E("RB_DISCARD", "").split(","):
                    out.append(disc_stage(cell, k))
                if cell in E("RB_CLEAR", "").split(","):
                    out.append(clr_stage(cell, k))
                out.append(new_stage(f"N_{cell}", cell, k))
            out.append(SP.Stage("Z2_home", [SP.Raw(Step("R_home2", JH.JointHome("R", T=1.6, retreat=None, scene=("remote", "remote_cover") + NEWS), lane="R", after=SP.AUTO))]))
        if HOLD and E("RB_SHIFT", "1") == "1":
            out += shift_stages()
            if E("RB_CLOSE", "1") == "1":
                out += close_stages()[1:]
        elif E("RB_CLOSE", "1") == "1":
            out += close_stages()
        return out


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return Plan(Step("mon", Mon(every=fl("RB_MONDT", 0.25)), lane="mon"), *SP.steps(stages(info, ctx)))
