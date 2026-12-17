"""yogurt_spoon reference (2026-11-25): WORK IN PROGRESS. Stage rigs (env YS_STAGE):
  spoon: right hand picks the spoon by its raised handle end (thumb TIP under the end from the near side, index tip on
         top: a tip pinch pitched 55 deg toward the bowl), lifts 5 cm, turns to the dig attitude over the cup (bowl heading
         PSI), holds there; a monitor prints which hand links touch which object and with what force.
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from _lib import jointtakeoff as JT  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = os.environ.get
for _k, _v in dict(YS_SCAN="1", K_PLIFT="0.05", YS_ROUT="0", YS_RUPZ="0.10", YS_REMEAS="1", YS_PSIS="155", YS_THS="20", YS_DGX="0", YS_DGZ="30", YS_DGT="35", YS_UPT="2", YS_SCX="15", YS_SCZ="47", YS_SCT="30",
                       YS_IKX="rh,cf", YS_RHC="12", YS_CFW="3e-3", YS_CFP="-40", YS_CFF="50", YS_CFD="25", YS_BLEND="1", YS_MERGE="1", YS_DX0="-0.02", YS_OVL="0.5",
                       YS_THOLD2="1.5", YS_TCARRY="4.5", YS_ENDCUT="0.6", YS_CF0="3e-4,60,50,25", K_TILT="5").items():   # pinned: R spoon chain rhythm+comfort (no shrug), blended scoop / hold+carry toward the mouth, plan ends mid-carry, drag tip 1.6 cm nearer, comfort from t0, L key pinch tilt 5   # (earlier: PSIS 165, THS 50, DGZ 34, DGT = THS, UPT 8)
    os.environ.setdefault(_k, _v)
g = lambda k, d: float(E(k, str(d)))  # stage knobs (env); defaults = a dev run (drag 0.22 m, key pinch, deep 0.004)
STAGE = E("YS_STAGE", "tab")     # tab = tabpeel (L key pinch, R palm hold) + the spoon chain + dig / scoop / level
UP = np.array([0.0, 0.0, 1.0])
XG, PITCH, ROLL, PHI = g("YS_XG", -0.078), g("YS_PITCH", 55), g("YS_ROLL", -30), g("YS_PHI", 120)
W, WO = g("YS_W", 0.003), g("YS_WO", 0.035)
SQN = g("YS_SQN", 8.0)
PSI = g("YS_PSI", 135)
HOV = g("YS_HOV", 0.10)          # dig attitude this far above the dig knot (rig: over the cup, lid on)
HOLD = g("YS_HOLD", 5.0)
KEY = E("YS_GRIP", "key") == "key"
EFF = {f"R_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}


TRK = os.environ.get("YS_TRK", "0") == "1"     # solve the trunk with the R arm in the spoon chain (lean toward the cup)
JDN = ["R_clav_elev", "R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex", "R_wrist_dev"]


def jdump(c, tag, ch):
    for i_, (q_, so_) in enumerate(ch):
        print("YSJ %s k%d err %.1fmm/%.1fdeg " % (tag, i_, 1e3 * so_.pos_err_m, math.degrees(so_.rot_err_rad))
              + " ".join("%s=%.0f" % (j[2:], math.degrees(q_[j])) for j in JDN if j in q_)
              + " trunk=" + ",".join("%s%.0f" % (k_[:3] + k_[-3:], math.degrees(v)) for k_, v in so_.targets.items() if not k_.startswith(("R_", "L_"))), flush=True)


def rz(a):
    a = math.radians(a); return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def ry(a):
    a = math.radians(a); return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rx(a):
    a = math.radians(a); return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def tilt_deg(R):
    return math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))


def rot_deg(Ra, Rb):
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class Monitor(Skill):
    """Prints, every `every` s: hand-link contacts (link: object force N) for both hands on spoon / cup / lid, the spoon's
    lift and tilt, and its in-hand drift vs the reference stored on the blackboard ('ys_X0')."""
    name = "ys_mon"

    def __init__(self, T=60.0, every=0.25):
        self.T, self.every = T, every
        self.claims = ()

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t
        self.z0 = float(ctx.scene.obj("spoon").pos[2])

    def step(self, ctx):
        lg = getattr(ctx, "log", [])
        for e_ in lg[getattr(self, "_li", 0):]:
            if e_.get("event") in ("failed", "skipped", "expect_error") or "error" in str(e_.get("note", "")):
                print("YSFAIL", e_, flush=True)
        self._li = len(lg)
        if ctx.t >= self.tn:
            self.tn += self.every
            agg, px = {}, {}
            for c in ctx.obs["contacts"]:
                for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                    if ("Hand" in a) and (b.startswith("spoon") or b.startswith("cup") or b.startswith("lid") or b == "table"):
                        key = (a.replace("RightHand", "R").replace("LeftHand", "L"), b.split("_")[0])
                        agg[key] = agg.get(key, 0.0) + float(c["force"])
                        if b.startswith("spoon") or b.startswith("cup"):
                            px[key] = px.get(key, 0.0) + float(c["force"]) * np.asarray(c["point"], float)
            o = ctx.scene.obj("spoon")
            po, Ro = np.asarray(o.pos, float), np.asarray(o.R, float)
            co = ctx.scene.obj("cup")
            pc_, Rc_ = np.asarray(co.pos, float), np.asarray(co.R, float)
            loc = {k_: (Ro.T @ (v / max(agg[k_], 1e-6) - po) if k_[1] == "spoon" else Rc_.T @ (v / max(agg[k_], 1e-6) - pc_))
                   for k_, v in px.items()}
            s = f"YSMON t={ctx.t:.2f} lift={1e3 * (float(o.pos[2]) - self.z0):.0f}mm tilt={tilt_deg(np.asarray(o.R)):.0f}"
            X0 = ctx.blackboard.get("ys_X0")
            if X0 is not None:
                X = IH.measure(ctx, "R", "spoon")
                s += f" drift={1e3 * float(np.linalg.norm(X[1] - X0[1])):.1f}mm/{rot_deg(X0[0], X[0]):.1f}deg"
            ex = ctx.obs.get("extra", {})
            if STAGE.startswith("peel"):
                ctx.kin.sync(ctx.obs["mj_qpos"]); ctx.kin._fk()
                cpos = np.asarray(ctx.scene.obj('cup').pos)
                s += f" Lw={np.round(1e3 * (np.asarray(ctx.kin.wrist('L').p) - cpos), 0).tolist()} Rw={np.round(1e3 * (np.asarray(ctx.kin.wrist('R').p) - cpos), 0).tolist()}"
                ctx.kin.set_commanded(ctx.cmd.targets); ctx.kin._fk()
                s += f" Rcmd={np.round(1e3 * (np.asarray(ctx.kin.wrist('R').p) - cpos), 0).tolist()}"
                ctx.kin.sync(ctx.obs["mj_qpos"])
                s += f" cup={np.round(1e3 * cpos[:2], 0).tolist()}"
            if "lid_sealed" in ex:
                cp_ = np.asarray(ctx.scene.obj("cup").pos, float)
                tb = np.asarray(ex["lid_strips"])[0] - cp_
                s += f" seals={int(np.sum(ex['lid_sealed']))} tab0={np.round(1e3 * tb, 0).tolist()}"
                try:
                    s += f" lidtilt={tilt_deg(np.asarray(ctx.scene.obj('lid').R)):.0f}"
                except Exception:
                    pass
            if "cup_yog_load_g" in ex:
                s += f" load={float(ex['cup_yog_load_g']):.1f}g"
            s += " | " + " ".join(f"{k[0]}:{k[1]}={v:.1f}" + (f"@{1e3 * loc[k][0]:.0f},{1e3 * loc[k][1]:.0f},{1e3 * loc[k][2]:.0f}" if k in loc else "")
                                  for k, v in sorted(agg.items()) if v >= 0.05)
            st = {k_: v_ for k_, v_ in ctx.blackboard.get("steps", {}).items() if k_ != "mon"}
            if st != getattr(self, "_st", None):
                s += " || " + " ".join(f"{k_}:{v_}" for k_, v_ in st.items() if v_ != "pending")
                self._st = dict(st)
            print(s, flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def peel_steps(ctx, info, ko_fn, cur_wrist):
    """Stage 2: L hand wraps the cup from the near side and holds it on the table; R hand key-pinches the foil tab (thumb
    pad on top, index side under, forearm from the near side, tilted down) and pulls along the peel way points."""
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.grasp import WrapGrasp
    from hoigenbench.skills.transport import HoldOnSupport
    from _lib import keypinch as KP
    bb, S = ctx.blackboard, "R"
    cupo = ctx.scene.obj("cup")
    hL = ctx.hands["L"]
    wrap = hL.shape("wrap", radius=float(info["constants"]["objects"]["cup"]["radius"]), obj=cupo, thumb="body")
    LH, LAZ = g("YS_LH", 0.035), g("YS_LAZ", -90)
    RIM = 0.0658
    TAB = np.array([0.047 + g("YS_TDX", 0.004), 0.0, RIM])
    HINGE = np.array([-0.0395, 0.0, RIM + 0.0013])
    TW = 0.001

    def pk(c):
        if "ys_pk" not in bb:
            ks = KP.KeyShape.of(c, S)
            cup = np.asarray(c.scene.obj("cup").pos, float)
            ah_v = rz(g("YS_TAH", 90)) @ np.array([1.0, 0, 0]); sd = np.cross(UP, ah_v)
            Rel = FH.rot_about(sd, math.radians(g("YS_TEL", 20)))
            a0 = Rel @ ah_v
            uz = g("YS_TUZ", -1.0)        # -1: thumb on top (index under); +1: thumb pad UNDER the tab, index on top
            u0 = FH.rot_about(a0, math.radians(g("YS_TROLL", 30))) @ (Rel @ np.array([0, 0, uz]))
            hq_o, hq_c = ks.q(TW + 0.014), ks.q(TW - g("YS_TDEEP", 0.010))
            out = np.array([1.0, 0, 0])
            Pg = ks.wrist(cup + TAB, u0, a0, TW)
            Pp = Pose(Pg.p + g("YS_TPU", 0.012 if uz < 0 else 0.008) * u0 + g("YS_TPO", 0.020) * out, Pg.R)
            Ps = Pose(Pg.p + g("YS_TPU", 0.012 if uz < 0 else 0.008) * u0, Pg.R)
            via = Pose(Pp.p + np.array([0.02, -0.06, 0.06]), Pg.R)
            via0 = Pose(np.array([Pp.p[0] + 0.08, -0.10, float(info["constants"]["table"]["z_top"]) + 0.14]), Pg.R)
            ko = ko_fn(c)
            ch = FH.chain(c, S, [via0, via, Pp, Ps, Pg], [hq_o] * 5, ko, iters=150)
            pts = [TAB + [-0.004, 0, 0.020], [0.020, 0, RIM + 0.035], [-0.005, 0, RIM + 0.045], [-0.025, 0, RIM + 0.060],
                   [-0.035, 0, RIM + 0.070]][:int(g("YS_NPEEL", 5))]
            poses = []
            for p_ in pts:
                r = np.asarray(p_) - HINGE
                Rt = ry(-math.degrees(math.atan2(r[2], r[0])) * g("YS_RF", 0.5))
                poses.append(ks.wrist(cup + np.asarray(p_), Rt @ u0, Rt @ a0, TW))
            ch2 = FH.chain(c, S, poses, [hq_c] * len(poses), ko, seed=ch[-1][0], iters=150)
            print("YS tab errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], "peel", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch2], flush=True)
            bb["ys_pk"] = dict(app=[x[0] for x in ch[:3]], grasp=[ch[3][0], ch[4][0]], peel=[x[0] for x in ch2], hq_c=hq_c, hq_o=hq_o)
        return bb["ys_pk"]

    n = lambda s_: f"ys_{s_}"
    JP, HT = FH.JointPath, FK.LazyHandTo
    return [
        Step("L_reach", Reach("L", goal=lambda c: wrap.wrist_for(c.scene.obj("cup"), region=(LH, LAZ)), shape=wrap, trunk=E("YS_LT", "0") == "1",
                              size=2 * float(info["constants"]["objects"]["cup"]["radius"]), obj="cup", approach_up=0.015,
                              upper_margin=0.01, approach_v_max=0.15), lane="L"),
        Step("L_grasp", WrapGrasp("L", "cup", wrap), lane="L", after="L_reach", overlap_s=0.15),
        Step("L_hold", HoldOnSupport("L", "cup"), lane="L", after="L_grasp", until=lambda c: False),
        Step(n("off"), JT.JointTakeoff(S, T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane=S),
        Step(n("t_app"), JP(S, lambda c: pk(c)["app"], T=2.8, efforts=EFF, name=n("t_app")), lane=S, after=n("off")),
        Step(n("t_in"), JP(S, lambda c: pk(c)["grasp"], T=1.0, efforts=EFF, name=n("t_in")), lane=S, after=n("t_app")),
        Step(n("t_close"), HT(S, lambda c: pk(c)["hq_c"], T=0.6, efforts=EFF, name=n("t_close")), lane=S, after=n("t_in")),
        Step(n("t_peel"), JP(S, lambda c: pk(c)["peel"], T=g("YS_TPEEL", 3.0), efforts=EFF, hold_s=2.0, name=n("t_peel")), lane=S, after=n("t_close")),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        C = info["constants"]
        YC = C["objects"]["cup"]["yogurt"]
        bb = ctx.blackboard
        S = "R"
        ko_fn = lambda c: FH.keep_outs(c, S, finger_table_m=0.0)
        if E("YS_CF0"):       # comfort preference for every solve from t 0 (L peel pronation / wrist): "w,pron_hi,flex_hi,dev_hi"
            from hoigenbench.skills import kin as _KIN
            w0, p0, f0, d0 = [float(v) for v in E("YS_CF0").split(",")]
            ctx.kin.solve_defaults["comfort"] = dict(_KIN.COMFORT_PARAMS, w=w0, zone_deg={"forearm_pron": (-50.0, p0), "wrist_flex": (-40.0, f0), "wrist_dev": (-10.0, d0)})

        def cur_wrist(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            Wp = k.wrist(S)
            Wp = Pose(np.asarray(Wp.p, float).copy(), np.asarray(Wp.R, float).copy())
            k.sync(c.obs["mj_qpos"])
            return Wp

        def sp(c):
            if "ys_sp" not in bb:
                o = c.scene.obj("spoon")
                p, R = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
                shape = PP.PinchShape.of(c, S, tip=True)
                c_loc = np.array([XG, 0.0, 0.0065 - (XG + 0.045) * math.sin(math.radians(5.4))])
                cc = p + R @ c_loc
                u = R @ (ry(PITCH) @ rx(ROLL) @ UP)
                a = R @ np.array([math.sin(math.radians(PHI)), -math.cos(math.radians(PHI)), 0.0])
                back = R @ np.array([-1.0, 0, 0])
                if E("YS_GRIP", "key") == "key":
                    from _lib import keypinch as KP
                    ks = KP.KeyShape.of(c, S)
                    u = R @ (rx(ROLL) @ np.array([0, 0, -1.0]))          # thumb on top -> index under
                    a = -back
                    if E("YS_LK", "1") == "1":     # _lib/leverkey: pinch 19.5 mm from the end, thumb along the handle
                        from _lib import leverkey as LK
                        end_w = p + R @ np.array([-0.0975, 0.0, 0.0065 + 0.0525 * math.sin(math.radians(5.4))])
                        Pg, Pp, hq_o, hq_c = LK.poses(c, S, end_w, R @ np.array([1.0, 0, 0]), roll_deg=ROLL, w=W,
                                                      from_end=g("YS_FE", LK.FROM_END), z_w=R @ UP, slope_deg=5.4)
                        Po = Pg
                    else:
                        hq_c, hq_o = ks.q(W - g("YS_DEEP", 0.012)), ks.q(W + 0.014)
                        Pg = ks.wrist(cc, u, a, W)
                        Po = Pg
                        Pp = Pose(Po.p + g("YS_PPU", 0.015) * u + g("YS_PPB", 0.02) * back, Po.R)
                else:
                    hq_c, hq_o = shape.q(W, fingers=2), shape.q(WO, fingers=2)
                    Pg = PP._wrist_pose(shape, W, cc, u, a)
                    Po = PP._wrist_pose(shape, WO, cc + 0.5 * (WO - W) * u, u, a)      # thumb where it closes, index open
                    Pp = Pose(Po.p + 0.025 * back + 0.006 * UP, Po.R)
                via = Pose(np.array([Pp.p[0] + 0.03, Pp.p[1] - 0.04, Pp.p[2] + 0.06]), Pp.R)
                ko = ko_fn(c)
                ch = FH.chain(c, S, [via, Pp, Po], [hq_o] * 3, ko, iters=150)
                sol_g = FH.solve(c, S, Pg, hq_o if Po is Pg else hq_c, ko, seed=ch[-1][0], restarts=False)
                print("YS pick errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], "grasp", round(1e3 * sol_g.pos_err_m, 1), flush=True)
                bb["ys_sp"] = dict(Pg=Pg, knots=[x[0] for x in ch], q_open=hq_o, q_close=hq_c, p0=p, R0=R, shape=shape,
                                   q_grasp=FH.arm_q(sol_g, S, hq_o if Po is Pg else hq_c))
            return bb["ys_sp"]

        def tips(c, tag):
            import mujoco
            k = c.kin
            k.sync(c.obs["mj_qpos"]); mujoco.mj_kinematics(k.m, k.d)
            b = sp(c)
            o = c.scene.obj("spoon"); p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
            out = []
            names = ("RightHandThumb3", "RightHandIndex4", "RightHandMiddle4")
            for nm in names:
                bid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, nm)
                out.append(f"{nm[9:]} {np.round(1e3 * (R.T @ (k.d.xpos[bid] - p)), 0).tolist()}")
            k.set_commanded(c.cmd.targets); k.set_commanded(b["q_grasp"]); mujoco.mj_kinematics(k.m, k.d)
            for nm in names:
                bid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, nm)
                out.append(f"plan {nm[9:]} {np.round(1e3 * (b['R0'].T @ (k.d.xpos[bid] - b['p0'])), 0).tolist()}")
            Wm = k.wrist(S)
            out.append(f"spoon moved since plan (plan frame mm) {np.round(1e3 * (b['R0'].T @ (p - b['p0'])), 1).tolist()} rot {rot_deg(b['R0'], R):.1f}deg")
            print(f"YS tips[{tag}] (spoon frame mm, distal body origins):", "; ".join(out),
                  "wrist err vs grasp plan mm", round(1e3 * float(np.linalg.norm(np.asarray(Wm.p) - b["Pg"].p)), 1), flush=True)
            k.sync(c.obs["mj_qpos"])
            return True

        def drag(c):
            if "ys_dg" not in bb:
                q = {n: 0.0 for n in FH.hand_names(info, S)}
                q.update({"R_index_mcp_flex": g("YS_DIX", 0.35), "R_index_curl": g("YS_DIC", 0.35), "R_index_mcp_abd": 0.0})
                for f in ("middle", "ring", "little"):
                    q.update({f"R_{f}_mcp_flex": g("YS_DFM", 0.35), f"R_{f}_curl": g("YS_DFC", 1.9), f"R_{f}_mcp_abd": 0.0})
                q.update({"R_thumb_cmc_flex": 0.3, "R_thumb_cmc_abd": 0.3, "R_thumb_mcp_flex": 0.5, "R_thumb_ip_flex": 0.5})
                hg = FH.HandGeo(c, S, q)
                d_loc = FH.unit(hg.tip["index"] - hg.knuckle)
                o = c.scene.obj("spoon"); p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
                el = math.radians(g("YS_DEL", 60))
                fwd = R @ np.array([1.0, 0, 0])
                d_w = math.cos(el) * fwd - math.sin(el) * UP
                Rw = FH.align(d_loc, d_w, hg.little_knuckle - hg.knuckle, R @ np.array([0, -1.0, 0]))
                tip0 = p + R @ np.array([0.0665 + g("YS_DX0", -0.004), 0.0, g("YS_DZ", 0.0)])
                back = -fwd * g("YS_DRAG", 0.22)
                P = lambda t: Pose(t - Rw @ hg.tip["index"], Rw)
                ko = FH.keep_outs(c, S, finger_table_m=0.0)
                v0 = P(tip0)
                via0 = Pose(np.array([v0.p[0] + 0.04, -0.14, float(C["table"]["z_top"]) + 0.15]), Rw)
                via = P(tip0 + 0.10 * UP - 0.12 * fwd)
                ch = FH.chain(c, S, [via0, via, P(tip0 + 0.035 * UP), P(tip0)], [q] * 4, ko, iters=150)
                ch2 = FH.chain(c, S, [P(tip0 + 0.5 * back), P(tip0 + back), P(tip0 + back + 0.04 * UP)], [q] * 3, ko, seed=ch[-1][0], iters=150)
                print("YS drag errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch + ch2], flush=True)
                bb["ys_dg"] = dict(down=[x[0] for x in ch], pull=[x[0] for x in ch2[:2]], up=[ch2[2][0]])
            return bb["ys_dg"]

        def overhang(c):
            o = c.scene.obj("spoon")
            end = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([-0.0975, 0, 0])
            return -float(end[1])

        def touching(c):
            return FH.touching(c, "RightHandThumb", "spoon", 0.3) and FH.touching(c, "RightHandIndex", "spoon", 0.3)

        def squeezed(sk, c):
            sp(c)["q_hold"] = dict(sk.q)
            print("YS squeeze", sk.reg.summary(), flush=True)

        def lift_knots(c):
            b = sp(c)
            if E("YS_RHY"):       # scapulohumeral rhythm for the spoon chain (no shrug: clav_elev <= c + k x humeral elevation)
                from hoigenbench.skills import kin as _KIN
                c.kin.solve_defaults["rhythm"] = dict(_KIN.RHYTHM_PARAMS, c_deg=g("YS_RHY", 4.0))
            if E("YS_IKX"):       # IK preferences for the spoon chain: rh = rhythm (YS_RHC c_deg), cf = comfort
                from hoigenbench.skills import kin as _KIN
                tk = E("YS_IKX").split(",")
                if "rh" in tk:
                    c.kin.solve_defaults["rhythm"] = dict(_KIN.RHYTHM_PARAMS, c_deg=g("YS_RHC", 4.0), w=g("YS_RHW", 1.0))
                if "cf" in tk:
                    c.kin.solve_defaults["comfort"] = dict(_KIN.COMFORT_PARAMS, w=g("YS_CFW", 3e-4), zone_deg={"forearm_pron": (g("YS_CFP", -50.0), 50.0), "wrist_flex": (-40.0, g("YS_CFF", 40.0)), "wrist_dev": (-10.0, g("YS_CFD", 20.0))})
            Wc = cur_wrist(c)
            ch = FH.chain(c, S, [Pose(Wc.p + f * UP, Wc.R) for f in (0.025, 0.05)], [b["q_hold"]] * 2, ko_fn(c), trunk=TRK)
            jdump(c, "lift", ch)
            b["lift_q"] = ch[-1][0]
            print("YS lift errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            return [x[0] for x in ch]

        def turn_knots(c, fix=False):
            b = sp(c)
            X = IH.measure(c, S, "spoon")
            if not fix:
                bb["ys_X0"] = X
            cup = np.asarray(c.scene.obj("cup").pos, float)
            BC = np.array([YC["dish"]["cx"], 0.0, YC["dish"]["z_rim"]])
            x, zz, th = -7, 31, 50
            psi = PSI
            if not fix and E("YS_SCAN", "1") == "1" and "ys_psi" not in bb:     # plan-time scan of the dig heading / tilt (IK on the measured grip)
                best, rows = None, []
                for ps in [float(v) for v in E("YS_PSIS", "45,75,105,135,165,195,225,255").split(",")]:
                    for t_ in [float(v) for v in E("YS_THS", "30,50,70").split(",")]:
                        R_ = rz(ps) @ ry(t_)
                        pt_ = cup + rz(ps - 180) @ np.array([x * 1e-3, 0, 0]) + np.array([0, 0, zz * 1e-3 + 0.03])
                        so = FH.solve(c, S, IH.wrist_for(X, pt_ - R_ @ BC, R_), b["q_hold"], ko_fn(c), seed=b["lift_q"], iters=150, restarts=False)
                        sc_ = 1e3 * so.pos_err_m + 2.0 * math.degrees(so.rot_err_rad)
                        rows.append((ps, t_, round(1e3 * so.pos_err_m, 1), round(math.degrees(so.rot_err_rad), 1)))
                        if best is None or sc_ < best[0]:
                            best = (sc_, ps, t_)
                print("YS scan (psi, th, pos_mm, rot_deg)", rows, "best", best, flush=True)
                bb["ys_psi"] = (best[1], best[2])
            if "ys_psi" in bb:
                psi, th = bb["ys_psi"]
            Rg = rz(psi) @ ry(th)
            pt = cup + rz(psi - 180) @ np.array([x * 1e-3, 0, 0]) + np.array([0, 0, zz * 1e-3 + HOV])
            pg = pt - Rg @ BC
            G = IH.wrist_for(X, pg, Rg)
            mid = IH.wrist_for(X, 0.5 * (X[2] + pg) + 0.03 * UP, IH.slerp(X[3], Rg, 0.5))
            if E("YS_TEST"):          # hold test: 15 cm move + a turn of YS_TEST deg about world z (or the spoon's y: YS_TESTAX=y)
                ang = g("YS_TEST", 60)
                Rt = rz(ang) if E("YS_TESTAX", "z") == "z" else X[3] @ ry(ang) @ X[3].T
                dp = np.array([g("YS_TDX_", -0.12), g("YS_TDY_", 0.06), g("YS_TDZ_", 0.06)])
                G = IH.wrist_for(X, X[2] + dp, Rt @ X[3])
                mid = IH.wrist_for(X, X[2] + 0.5 * dp + 0.02 * UP, IH.slerp(X[3], Rt @ X[3], 0.5))
            if fix and E("YS_TEST"):
                return [b["turn_q"]]
            if fix:
                ch = FH.chain(c, S, [G], [b["q_hold"]], ko_fn(c), seed=b["turn_q"], iters=150, trunk=TRK)
            else:
                ch = FH.chain(c, S, [mid, G], [b["q_hold"]] * 2, ko_fn(c), seed=b["lift_q"], iters=150, trunk=TRK)
            b["turn_q"] = ch[-1][0]
            jdump(c, "turn%s" % ("fix" if fix else ""), ch)
            print("YS turn errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], "in-hand R", np.round(X[0], 2).tolist(),
                  "p", np.round(1e3 * X[1], 1).tolist(), flush=True)
            return [x[0] for x in ch]

        def dig_knot(c, x, zz, th, seed_key, psi_o=None, off=(0.0, 0.0, 0.0)):
            """Wrist for the dish centre at cup-frame x (mm, along rz(PSI-180)), zz (mm above the cup origin), dish tilt th (deg)."""
            b = sp(c)
            X = bb["ys_X0"]
            cup = np.asarray(c.scene.obj("cup").pos, float)
            BC = np.array([YC["dish"]["cx"], 0.0, YC["dish"]["z_rim"]])
            psi = bb.get("ys_psi", (PSI, 50))[0]
            psp = psi if psi_o is None else psi_o      # the hold may turn to its own heading (the dish stays at the cup-frame x of the dig heading)
            Rg = rz(psp) @ ry(th)
            pt = cup + rz(psi - 180) @ np.array([x * 1e-3, 0, 0]) + np.array([0, 0, zz * 1e-3]) + np.asarray(bb.get("ys_cupoff", (0, 0, 0)), float) + np.asarray(off, float)
            return IH.wrist_for(X, pt - Rg @ BC, Rg)

        def scoop_knots(c, which):
            b = sp(c)
            if "ys_sc" not in bb:
                if E("YS_REMEAS", "0") == "1":      # the spoon slips in the pinch during the turn: plan the dig on the grip as it is now
                    X_old = bb["ys_X0"]; bb["ys_X0"] = IH.measure(c, S, "spoon")
                    print("YS remeasure dp_mm", np.round(1e3 * (np.asarray(bb["ys_X0"][1]) - np.asarray(X_old[1])), 1).tolist(), flush=True)
                ko = ko_fn(c)
                if E("YS_GATE"):      # plan-time gate: R arm angles of the dig/scoop/hold knots for cup offsets / headings / trunk
                    JN = ["R_elbow_flex", "R_forearm_pron", "R_wrist_flex", "R_wrist_dev", "R_shoulder_rot", "R_clav_elev", "R_shoulder_flex", "R_shoulder_abd"]
                    psi0 = bb.get("ys_psi", (PSI, 50))
                    for dy in [float(v) for v in E("YS_GATE").split(",")]:
                        for ps_ in [float(v) for v in E("YS_GPSI", str(psi0[0])).split(",")]:
                          for dt_ in [float(v) for v in E("YS_GDGT", str(g("YS_DGT", psi0[1]))).split(",")]:
                           for up_, upt_ in [(None if v == "x" else float(v), float(w)) for v in E("YS_GUP", "x").split(",") for w in E("YS_GUPT", str(g("YS_UPT", 8))).split(",")]:
                            for tr, jcs in [(t1 == "1", j1) for t1 in E("YS_GTR", "0").split(",") for j1 in E("YS_GJC", "-").split(";")]:
                                jkw = {} if jcs == "-" else dict(joint_cost={k_: float(v_) for k_, _, v_ in (t_.partition("=") for t_ in jcs.split(","))})
                                bb["ys_cupoff"] = (0.0, dy, 0.0); bb["ys_psi"] = (ps_, psi0[1])
                                KK = [dig_knot(c, g("YS_DGX", -7), g("YS_DGZ", 31) + 30, dt_, 0), dig_knot(c, g("YS_DGX", -7), g("YS_DGZ", 31), dt_, 0),
                                      dig_knot(c, g("YS_SCX", 3), g("YS_SCZ", 34), g("YS_SCT", 18), 0), dig_knot(c, g("YS_UPX", 0), g("YS_UPZ", 85), upt_, 0, psi_o=up_),
                                      dig_knot(c, g("YS_UPX", 0), g("YS_UPZ", 85) + 15, upt_, 0, psi_o=up_)]
                                ch = FH.chain(c, S, KK, [b["q_hold"]] * 5, ko, seed=b["turn_q"], iters=150, trunk=tr or TRK, **jkw)
                                A = np.array([[1e3 * so_.pos_err_m] + [math.degrees(q_.get(j, 0.0)) for j in JN] for q_, so_ in ch]).round(0).astype(int)
                                print("YSG dy %.3f psi %d dgt %d tr %d jc %s | err %s | elb %s | pron %s | wfl %s | wdev %s | srot %s | clav %s | sflex %s | sabd %s" % (dy, ps_, dt_, tr, jcs, A[:, 0].tolist(), A[:, 1].tolist(), A[:, 2].tolist(), A[:, 3].tolist(), A[:, 4].tolist(), A[:, 5].tolist(), A[:, 6].tolist(), A[:, 7].tolist(), A[:, 8].tolist()) + (" trunk " + str([[round(math.degrees(v), 0) for k_, v in q_.items() if not k_.startswith(("R_", "L_"))] for q_, so_ in ch]) if tr else ""), flush=True)
                                for i_, (q_, so_) in enumerate(ch if E("YS_GV") else []):
                                    print("YSGATE dy %.3f psi %d trunk %d k%d err %.1fmm/%.1fdeg " % (dy, ps_, tr, i_, 1e3 * so_.pos_err_m, math.degrees(so_.rot_err_rad))
                                          + " ".join("%s=%.0f" % (j[2:], math.degrees(q_.get(j, float("nan")))) for j in JN)
                                          + (" trunk=" + ",".join("%.0f" % math.degrees(v) for k_, v in q_.items() if not k_.startswith(("R_", "L_"))) if tr else ""), flush=True)
                    bb.pop("ys_cupoff"); bb["ys_psi"] = psi0
                    if E("YS_GATEX"):
                        os._exit(0)
                K1 = [dig_knot(c, g("YS_DGX", -7), g("YS_DGZ", 31) + 30, g("YS_DGT", bb.get("ys_psi", (0, 50))[1]), 0), dig_knot(c, g("YS_DGX", -7), g("YS_DGZ", 31), g("YS_DGT", bb.get("ys_psi", (0, 50))[1]), 0)]
                K2 = [dig_knot(c, g("YS_SCX", 3), g("YS_SCZ", 34), g("YS_SCT", 18), 0)]
                upo = g("YS_UPPSI", 0) if E("YS_UPPSI") else None      # optional own heading for the up / hold knots
                K3 = [dig_knot(c, g("YS_UPX", 0), g("YS_UPZ", 85), g("YS_UPT", 8), 0, psi_o=upo), dig_knot(c, g("YS_UPX", 0), g("YS_UPZ", 85) + 15, g("YS_UPT", 8), 0, psi_o=upo, off=(g("YS_BX", 0.0), g("YS_BY", 0.0), g("YS_BZ", 0.0)))]   # slow bring toward the person in the hold
                ch = FH.chain(c, S, K1 + K2 + K3, [b["q_hold"]] * 5, ko, seed=b["turn_q"], iters=150, trunk=TRK)
                jdump(c, "scoop", ch)
                print("YS scoop errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                q = [x[0] for x in ch]
                bb["ys_sc"] = dict(dig=q[:2], scoop=q[2:3], up=q[3:4], hold=q[4:5])
            return bb["ys_sc"][which]

        def set_ref(c):
            bb["ys_X0"] = IH.measure(c, S, "spoon")
            return True

        n = lambda s: f"ys_{s}"
        if STAGE == "peel3":
            import peel3 as P3
            return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon"), *P3.steps(ctx, info))
        if STAGE == "peel2":
            import peel2 as P2
            return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon"), *P2.steps(ctx, info))
        if STAGE == "peel":
            return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon"), *peel_steps(ctx, info, ko_fn, cur_wrist))
        JP, HT = FH.JointPath, FK.LazyHandTo
        dsteps = [
            Step(n("off"), JT.JointTakeoff(S, T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane=S),
            Step(n("dg_down"), JP(S, lambda c: drag(c)["down"], T=2.4, efforts=EFF, name=n("dg_down")), lane=S, after="R_up" if STAGE == "full" else n("off")),
            Step(n("dg_pull"), JP(S, lambda c: drag(c)["pull"], T=g("YS_TDRAG", 3.2), efforts=EFF, hold_s=0.1, name=n("dg_pull"),
                                 until=lambda c: overhang(c) >= g("YS_OVH", 0.058)), lane=S, after=n("dg_down")),
            Step(n("dg_up"), JP(S, lambda c: (print(f"YS overhang {1e3 * overhang(c):.1f} mm", flush=True), drag(c)["up"])[1], T=0.5, efforts=EFF, name=n("dg_up")), lane=S, after=n("dg_pull")),
        ]
        steps = [
            Step(n("reach"), JP(S, lambda c: sp(c)["knots"], T=2.0, efforts=EFF, name=n("reach")), lane=S, after=n("dg_up")),
            Step(n("slide"), JP(S, lambda c: (tips(c, "reach"), [sp(c)["q_grasp"]])[1], T=0.6, efforts=EFF, name=n("slide")), lane=S, after=n("reach")),
            Step(n("close"), HT(S, lambda c: (tips(c, "slide"), sp(c)["q_close"])[1], T=0.6, efforts=EFF, until=None if KEY else touching, name=n("close")), lane=S, after=n("slide")),
            Step(n("sq"), HT(S, lambda c: (sp(c).__setitem__("q_hold", sp(c)["q_close"]), sp(c)["q_close"])[1], T=0.4, efforts=EFF, name=n("sq")) if KEY else SQ.Squeeze(S, "spoon", ("thumb", "index"), target_N=SQN, on_done=squeezed, drift_mm=40.0, drift_deg=60.0, name=n("sq")), lane=S, after=n("close")),
            Step(n("lift"), JP(S, lift_knots, T=1.0, efforts=EFF, hold_s=0.3, until=None, name=n("lift")), lane=S, after=n("sq")),
            Step(n("turn"), JP(S, turn_knots, T=g("YS_TTURN", 2.5), efforts=EFF, hold_s=0.4, name=n("turn")), lane=S, after=n("lift")),
            Step(n("fix"), JP(S, lambda c: turn_knots(c, True), T=1.0, efforts=EFF, hold_s=HOLD, name=n("fix")), lane=S, after=n("turn")),
        ]
        if STAGE == "tab":
            import tabchain as TC
            import dataclasses as _dc
            def out_knots(c):
                # R slides out toward the person at palm height (a lift pushed the laid-back lid closed in a dev run)
                Wc = cur_wrist(c)
                hq = {k_: float(c.cmd.targets[k_]) for k_ in FH.hand_names(info, S) if k_ in c.cmd.targets}
                ch = FH.chain(c, S, [Pose(Wc.p + np.array([g("YS_OX1", 0.0), g("YS_OY1", -0.07), g("YS_OZ1", 0.0)]), Wc.R),
                                     Pose(Wc.p + np.array([g("YS_OX2", 0.02), g("YS_OY2", -0.13), g("YS_OZ2", 0.03)]), Wc.R)], [hq] * 2, ko_fn(c), iters=150)
                print("YS out errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [x[0] for x in ch]
            rout = Step("R_out", JP(S, out_knots, T=g("YS_TOUT", 1.2), efforts=EFF, name="R_out"), lane=S, after="p_hold")
            def up_knots(c):
                # R lifts straight off the pack first (the drag's joint path from the hold caught the pack with the thumb in a dev run)
                Wc = cur_wrist(c)
                hq = {k_: float(c.cmd.targets[k_]) for k_ in FH.hand_names(info, S) if k_ in c.cmd.targets}
                ch = FH.chain(c, S, [Pose(Wc.p + np.array([0.0, 0.0, g("YS_RUPZ", 0.06)]), Wc.R)], [hq], ko_fn(c), iters=150)
                print("YS rup errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                return [x[0] for x in ch]
            if E("YS_RUP", "1") == "1":
                rout = Step("R_out", JP(S, up_knots, T=g("YS_TRUP", 0.6), efforts=EFF, name="R_out"), lane=S, after="p_hold")
            if E("YS_ROUT", "1") == "1" or E("YS_RUP", "1") == "1":
                ds = [rout] + [_dc.replace(x, after="R_out") if x.name == n("dg_down") else x for x in dsteps[1:]]
            else:
                ds = [_dc.replace(x, after="p_hold") if x.name == n("dg_down") else x for x in dsteps[1:]]
            def carry_knots(c):
                # after the level hold, carry the spoonful slowly toward the mouth (no frozen end hold)
                upo = g("YS_UPPSI", 0) if E("YS_UPPSI") else None
                K = [dig_knot(c, g("YS_UPX", 0), g("YS_UPZ", 85) + 15, g("YS_UPT", 8), 0, psi_o=upo,
                              off=(g("YS_BX", 0.0) + f * g("YS_CX", -0.05), g("YS_BY", 0.0) + f * g("YS_CY", -0.08), g("YS_BZ", 0.0) + f * g("YS_CZ", 0.07))) for f in (0.5, 1.0)]
                ch = FH.chain(c, S, K, [sp(c)["q_hold"]] * 2, ko_fn(c), seed=bb["ys_sc"]["hold"][0], iters=150, trunk=TRK)
                jdump(c, "carry", ch)
                bb["ys_carry_end"] = c.t + g("YS_THOLD2", 3.0) + g("YS_TCARRY", 5.0) - g("YS_ENDCUT", 0.3)
                return [x[0] for x in ch]
            BL = E("YS_BLEND", "0")
            if BL != "0":
                hs = lambda k_, d_: g(k_, d_) if BL == "1" else d_
                sc = [
                    Step(n("dig"), JP(S, lambda c: scoop_knots(c, "dig"), T=g("YS_TDIG", 1.6), efforts=EFF, hold_s=g("YS_HDIG", 0.05), name=n("dig")), lane=S, after=n("turn"), overlap_s=g("YS_OVL", 0.0)),
                    Step(n("scoop"), JP(S, lambda c: scoop_knots(c, "scoop") + scoop_knots(c, "up"), T=g("YS_TSC", 1.2) + g("YS_TUP", 1.2), efforts=EFF, hold_s=0.0, name=n("scoop")), lane=S, after=n("dig"), overlap_s=g("YS_OVL", 0.0)),
                    Step(n("hold"), JP(S, lambda c: scoop_knots(c, "hold") + carry_knots(c), T=g("YS_THOLD2", 3.0) + g("YS_TCARRY", 5.0), efforts=EFF, hold_s=0.5, name=n("hold"), until=lambda c: bb.get("ys_carry_end", 1e9) <= c.t), lane=S, after=n("scoop"), overlap_s=g("YS_OVL", 0.0)),
                ]
                if E("YS_MERGE", "0") == "1":      # dig + scoop + up in one blended path
                    sc = [Step(n("scoop"), JP(S, lambda c: scoop_knots(c, "dig") + scoop_knots(c, "scoop") + scoop_knots(c, "up"), T=g("YS_TDIG", 1.6) + g("YS_TSC", 1.2) + g("YS_TUP", 1.2), efforts=EFF, hold_s=0.0, name=n("scoop")), lane=S, after=n("turn"))] + sc[2:]
                if E("YS_MERGE", "0") == "2":      # dig, scoop, up, level hold and the carry toward the mouth in ONE blended path
                    TT = g("YS_TDIG", 1.6) + g("YS_TSC", 1.2) + g("YS_TUP", 1.2) + g("YS_THOLD2", 2.0) + g("YS_TCARRY", 5.0)
                    def all_knots(c):
                        K = scoop_knots(c, "dig") + scoop_knots(c, "scoop") + scoop_knots(c, "up") + scoop_knots(c, "hold") + carry_knots(c)
                        bb["ys_carry_end"] = c.t + TT - g("YS_ENDCUT", 0.3)
                        return K
                    sc = [Step(n("scoop"), JP(S, all_knots, T=TT, efforts=EFF, hold_s=0.5, name=n("scoop")), lane=S, after=n("turn"), overlap_s=g("YS_OVL", 0.0))]
                return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon", until=lambda c: bb.get("ys_carry_end", 1e9) <= c.t), *TC.steps(ctx, info), *ds,
                            *[_dc.replace(x, skill=JP(S, lift_knots, T=1.0, efforts=EFF, hold_s=g("YS_HLIFT", 0.05), name=n("lift"))) if x.name == n("lift") else
                              (_dc.replace(x, skill=JP(S, turn_knots, T=g("YS_TTURN", 2.5), efforts=EFF, hold_s=g("YS_HTURN", 0.05), name=n("turn"))) if x.name == n("turn") else x)
                              for x in steps[:-1]], *sc)
            sc = [
                Step(n("dig"), JP(S, lambda c: scoop_knots(c, "dig"), T=g("YS_TDIG", 1.6), efforts=EFF, hold_s=0.2, name=n("dig")), lane=S, after=n("turn")),
                Step(n("scoop"), JP(S, lambda c: scoop_knots(c, "scoop"), T=g("YS_TSC", 1.2), efforts=EFF, hold_s=0.1, name=n("scoop")), lane=S, after=n("dig")),
                Step(n("up"), JP(S, lambda c: scoop_knots(c, "up"), T=g("YS_TUP", 1.2), efforts=EFF, name=n("up")), lane=S, after=n("scoop")),
                Step(n("hold"), JP(S, lambda c: scoop_knots(c, "hold"), T=g("YS_THOLD2", 3.0), efforts=EFF, hold_s=g("YS_HOLDS", 30.0), name=n("hold")), lane=S, after=n("up")),
            ]
            return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon"), *TC.steps(ctx, info), *ds, *steps[:-1], *sc)
        if STAGE == "full":
            import peel3 as P3
            return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon"), *P3.steps(ctx, info), *dsteps[1:], *steps)
        return Plan(Step("mon", Monitor(T=60.0, every=float(E("YS_MON", "0.25"))), lane="mon"), *dsteps, *steps)
