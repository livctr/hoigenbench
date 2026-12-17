"""Peel bench: official yogurt_spoon cup pose (pack 4 + pack_y) + the hinged tab (80 deg). L palm-down SIDE pinch on the tab
(tabpeel.side_pinch + TabPeel), R flat-hand hold (keyseat.PalmHold) on the RIGHT neighbour's inner half; R lifts when all strips are free."""
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import stageplan as SP, keyseat as KS, tabpeel as TP  # noqa: E402
from hoigenbench.skills.executor import Step, Skip  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
E = os.environ.get
# the dev-run settings pinned as defaults (env still overrides for dev)
for _k, _v in dict(TS_SIDE="L", K_F="18", K_PF="28", K_PX="-0.079", K_PY="0.045", K_FTILT="35", K_FR="0.055", K_FP1="78", K_FSX="-0.095,-0.110", K_FSZ="0.078", K_FSXE="-0.110", K_FPZ="0.070", K_PHD="5", K_VMAX="0.03", K_L0="0", K_LR="0.008", K_BACK="0.041", K_LAY="115", K_KEEP="1", K_TH="95", K_AT="0.0095").items():
    os.environ.setdefault(_k, _v)
g = lambda k, d: float(E(k, str(d)))
S = E("TS_SIDE", "L"); O = "R" if S == "L" else "L"
Y = TP.YOG
ST = {}


def cupf(ctx):
    o = ctx.scene.obj("cup")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def grasp(ctx):
    if "g" not in ST and E("K_GRASP", "key") == "key":
        ST["g"] = TP.KeyGrasp(ctx, S, TP.yogurt_frame(ctx), t=Y["T"], at=g("K_AT", 0.0095), tilt_deg=g("K_TILT", 0.0), along=g("K_ALONG", 1.0), deep=g("K_DEEP", 0.02))
        r = ST["g"].rep
        print("TABPEEL pinch key", {k: v for k, v in r.items() if k in ("normal_deg", "gap_mm", "pen_mm", "index_mcp_flex", "index_curl")}, flush=True)
    if "g" not in ST:
        obs, org = TP.yogurt_obstacles(g("YS_TABUP", 80.0))
        ST["g"] = TP.side_pinch(ctx, S, (Y["TL"] / 2, Y["TW"] / 2, Y["T"] / 2), TP.yogurt_frame(ctx), origin=tuple(org), sign=int(g("K_SIGN", -1)),
                                phis=[float(v) for v in E("K_PHIS", "60,75,90,105,120").split(",")], hand_axis=(0.0, g("K_HAY", -1.0), g("K_HAZ", 0.0)), obstacles=obs,
                                off=(g("K_AT", 0.0095) - Y["TL"] / 2, 0.0, 0.0), prefer_phi=g("K_PREF", 90.0))
    return ST["g"]


def front(ctx):
    fr = TP.yogurt_front(ctx, pose=ST.get("cup0"))
    cp, Rc = cupf(ctx)
    if "cup0" not in ST:
        ST["cup0"] = (cp.copy(), Rc.copy())
    c0p, c0R = ST["cup0"]
    yaw = abs(math.degrees(math.atan2(float((c0R.T @ Rc)[1, 0]), float((c0R.T @ Rc)[0, 0]))))
    ST["mv"] = max(ST.get("mv", 0.0), 1e3 * float(np.linalg.norm((cp - c0p)[:2]))); ST["yaw"] = max(ST.get("yaw", 0.0), yaw)
    ST["dz"] = max(ST.get("dz", 0.0), 1e3 * float(cp[2] - c0p[2])); ST["tilt"] = max(ST.get("tilt", 0.0), math.degrees(math.acos(min(1.0, float(Rc[2, 2])))))
    ST["nmin"] = min(ST.get("nmin", 9), int((fr["sealed"] > 0.5).sum()))
    if int(ctx.t / ctx.dt) % 30 == 0:
        print("PEEL t", round(ctx.t, 2), "sealed", fr["sealed"].astype(int).tolist(), "pack mv_mm", round(ST["mv"], 1), "yaw", round(ST["yaw"], 1), "dz_mm", round(1e3 * float(cp[2] - c0p[2]), 1),
              "tilt", round(math.degrees(math.acos(min(1.0, float(Rc[2, 2])))), 1), "palm", [round(v, 1) if isinstance(v, float) else v for v in ctx.blackboard.get("ph_F", (0, 0))], flush=True)
    return fr


def on_free(ctx):
    if E("K_KEEP", "1") != "1":
        ctx.blackboard["ph_open"] = True
    ST["t_free"] = ctx.t; ST["mv_free"] = (ST.get("mv"), ST.get("yaw"), ST.get("dz"))
    print("PEEL all strips free t", round(ctx.t, 2), flush=True)


def palm(ctx):
    if "palm" not in ST:
        cp, Rc = cupf(ctx)
        p = cp + Rc @ np.array([g("K_PX", -0.065), g("K_PY", 0.012), Y["HR"] + 0.002])     # cup frame (yaw 180: -x = world right, +y = toward the person)
        yaw = math.degrees(math.atan2(Rc[1, 0], Rc[0, 0])) - 180.0
        ST["palm"] = KS.palm_plan(ctx, O, p, (g("K_PHD", 15.0) * (1 if O == "R" else -1)) + yaw, mcp=g("K_PMCP", 0.15), curl=g("K_PCURL", 0.12), back=g("K_PBACK", 0.06))
        print("PEEL palm point", p.round(3).tolist(), flush=True)
    return ST["palm"]


class TabPeel2(TP.TabPeel):
    """K_LEXT m added to the lay-back arc radius once (pulls the creased chain taut so it lies flat, not curled over the mouth)."""
    def step(self, ctx):
        if getattr(self, "phase", None) == "lay" and self.arc is not None and not getattr(self, "_ext", False):
            self.arc = (self.arc[0], self.arc[1] + g("K_LEXT", 0.0)); self._ext = True; self._tf = ctx.t
        if getattr(self, "phase", None) == "lay" and getattr(self, "_tf", None) is not None and ctx.t - self._tf < g("K_LDELAY", 0.0):
            self.t0 = ctx.t          # hold the lid where it is while R's palm leaves the pack (K_KEEP 0: on_free opens it)
        return super().step(ctx)


class Rel(Skill):
    """after the peel: R's palm hold lifts off (keyseat.PalmHold ends on ph_open)."""
    claims = ()
    def start(self, c):
        c.blackboard["ph_open"] = True
        bb = c.blackboard
        print("TABCHAIN rel t", round(c.t, 2), "free", bool(bb.get("k_free")), "done", bool(bb.get("k_done")), "regrips", bb.get("k_regrips", 0), "lost", bb.get("k_lost"),
              "sealed", TP._extra(c, "lid_sealed").ravel().astype(int).tolist(), "pack mv/yaw/dz", round(ST.get("mv", -1), 1), round(ST.get("yaw", -1), 1), round(ST.get("dz", -1), 1), flush=True)
    def step(self, c): return Status.DONE


def pre(c):
    gr = grasp(c)
    fr = TP.yogurt_frame(c)
    P = gr.wrist(fr[0], fr[1], back=g("K_BACK", 0.035))
    return [Pose(P.p + np.array([0.0, 0.0, g("K_PREUP", 0.0)]), P.R)]


def steps(ctx, info):
    from _lib import jointhome as JH
    items = [
        SP.Move("p_reach", O, goals=lambda c: [palm(c)["pose"](0.03)], hand_q=lambda c: palm(c)["q"], after=SP.FIRST, settle=True),
        SP.Raw(Step("p_hold", KS.PalmHold(O, "ph", palm, ("cup", "lid"), F_goal=g("K_PF", 18.0), lift=g("K_PLIFT", 0.006)), lane=O, after="p_reach_settle", on_fail=Skip())),
        SP.Move("reach", S, goals=pre, hand_q=lambda c: grasp(c).q_open(), after=SP.FIRST, settle=True),
        SP.Raw(Step("peel", TabPeel2(S, "k", grasp, TP.yogurt_frame, front, entities=("lid", "lid_t"), F_goal=g("K_F", 10.0), v_close=g("K_VC", 0.012), open_m=g("K_OPEN", 0.008), back=g("K_BACK", 0.035), theta_deg=g("K_TH", 95.0),
                                       lead0=g("K_L0", 0.003), lead_rate=g("K_LR", 0.012), lead_max=g("K_LMAX", 0.02), v_max=g("K_VMAX", 0.05), lay_deg=g("K_LAY", 150.0),
                                       slip_mm=g("K_SLIP", 12.0), slip_soft=g("K_SSOFT", 6.0), regrip_mm=g("K_RGMM", 4.5), regrips=int(g("K_RE", 6)), on_free=on_free, timeout_s=45.0), lane=S, after="reach_settle",
                    when=lambda c: bool(c.blackboard.get("ph_on")), on_fail=Skip())),
        SP.Raw(Step("tab_rel", Rel(), lane="fin", after="L_fold1" if FOLD else "peel")),
    ]
    out = SP.steps([SP.Stage("tab", items, exit=lambda c: (True, "peel done"), exit_on="tab_rel", physics=True)])
    if not FOLD:
        return out + [Step("L_home", JH.JointHome(S, scene=("table", "cup")), lane=S, after="peel")]
    from _lib.tipservo import TipServo
    from _lib import finehand as FH
    q = {f"{S}_{k}": float(v) for k, v in LIDF_Q.items()}

    class TS2(TipServo):
        def step(self, ctx):
            if int(round(ctx.t / ctx.dt)) % 10 == 0:
                cp, Rc = cupf(ctx)
                m = (self._meas(ctx) - cp) @ Rc
                tg = (np.asarray(self.tgt) - cp) @ Rc if getattr(self, "tgt", None) is not None else None
                print("FOLDTIP t", round(ctx.t, 2), self.name, "i", getattr(self, "i", -1), "meas_mm", (1e3 * m).round(0).tolist(), "tgt_mm", None if tg is None else (1e3 * tg).round(0).tolist(), flush=True)
            return super().step(ctx)

        def _go(self, ctx, pose, T):
            e = super()._go(ctx, pose, T)
            print("FOLDIK t", round(ctx.t, 2), self.name, "i", self.i, "ik_mm", round(1e3 * float(e), 1), "rot_deg", round(getattr(self, "rot_deg", -1), 1), flush=True)
            return e
    TipServo = TS2
    return out + [Step("L_fold1", TipServo(S, lambda c: fold_wps(c, 1), lambda c: FD["pt"], q, ko=lambda c: FD["ko"], name="L_fold1", timeout_s=12.0), lane=S, after="peel"),
                  Step("L_fold2", TipServo(S, lambda c: fold_wps(c, 2), lambda c: FD["pt"], q, ko=lambda c: FD["ko"], name="L_fold2", timeout_s=12.0), lane=S, after="L_fold1"),
                  Step("L_home", JH.JointHome(S, scene=("table", "cup")), lane=S, after="L_fold2")]


# L folds the laid-back lid flat. After the lay the creased chain stands balanced over its root hinge (strips 3-4 over the
# mouth, the rest leaning on R's hand) and falls shut when R leaves. L's index (pointing down, palm facing the hinge side) pushes
# the lid's inner face outward about the root hinge while R still holds (fold1); R leaves with the lid on L's finger; L lays it
# down on the right neighbour's lid and lifts away (fold2). Real foil lids stay where they are folded (plastic creases).
FOLD = E("K_FOLD", "1") == "1"
LIDF_Q = {"index_mcp_flex": 0.1, "index_curl": 0.15, "middle_mcp_flex": 0.7, "middle_curl": 0.9, "ring_mcp_flex": 0.9,
          "ring_curl": 1.2, "little_mcp_flex": 0.9, "little_curl": 1.2, "index_mcp_abd": 0.0, "thumb_cmc_flex": 0.15,
          "thumb_cmc_abd": 0.3, "thumb_cmc_opp": 0.2, "thumb_mcp_flex": 0.2, "thumb_ip_flex": 0.2}   # crack_egg / pack_lunch_bag lid flip
if E("K_FFLAT", "1") == "1":      # flat hand: the curled fingers of LIDF_Q hang below the index and land on the rim
    LIDF_Q = {**LIDF_Q, **{f"{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 0.15), ("curl", 0.2))}}
FD = {}


def fold_wps(c, part):
    from _lib import drawer_door as dd
    from _lib import finehand as FH
    if "cup" not in FD:          # the cup frame frozen at the fold's start (targets must not chase a pack that slides)
        FD["cup"] = cupf(c)
    cp, Rc = FD["cup"]
    if "pt" not in FD:
        q = {f"{S}_{k}": float(v) for k, v in LIDF_Q.items()}
        pf = dd.pad_frame(c, S, q, fingers=("Index", "Middle") if E("K_FFLAT", "1") == "1" else ("Index",), point="tips")
        if E("K_FPOSE", "tip") == "tip":    # palm down, the fingers pointing toward the hinge side (and away): the index tip leads the push
            fh = Rc @ np.array([-1.0, -g("K_FFY", 0.6), 0.0]); fh = fh / np.linalg.norm(fh)
            b = math.radians(g("K_FTILT", 30.0)); dn_ = np.array([0.0, 0.0, -1.0])
            fw = math.cos(b) * fh + math.sin(b) * dn_; nw = math.cos(b) * dn_ - math.sin(b) * fh     # the fingers tilted down by b: the palm stays high
            P = dd.pad_pose(pf, np.zeros(3), fw, fw, n_w=nw)
        else:
            dn = Rc @ np.array([-math.cos(math.radians(g("K_FDA", 35))), 0.0, -math.sin(math.radians(g("K_FDA", 35)))])
            P = dd.pad_pose(pf, np.zeros(3), dn, np.array([0.0, 0.0, -1.0]) + g("K_FFY", 0.3) * (Rc @ np.array([0.0, -1.0, 0.0])))
        FD["pt"], FD["R"] = np.asarray(pf[0], float), np.asarray(P.R, float)
        FD["ko"] = FH.keep_outs(c, S, table=True, other_arm=False)
        try:
            st = _extra(c).reshape(-1, 3)
            print("FOLD strips cup-frame mm", (1e3 * ((st - cp) @ Rc)).round(0).tolist(), flush=True)
        except Exception as ex:
            print("FOLD no strips", ex, flush=True)
    H = np.array([g("K_HX", -0.037), 0.0, g("K_HZ", 0.066)])
    r = g("K_FR", 0.030); o = g("K_FO", 0.006)
    W = lambda ph, rr, oo: cp + Rc @ (H + rr * np.array([-math.sin(math.radians(ph)), 0.0, math.cos(math.radians(ph))])
                                         + oo * np.array([math.cos(math.radians(ph)), 0.0, math.sin(math.radians(ph))]))
    R_ = FD["R"]; up = np.array([0.0, 0.0, 1.0]); T = g("K_FT", 0.35)
    C = lambda x, z: cp + Rc @ np.array([x, 0.0, z])
    if part == 1:          # touch the lid's inner face (no push: R's hand still blocks the lay, a push slides the pack)
        p0 = g("K_FP0", -25.0)
        return [{"p": cp + Rc @ np.array([0.0, 0.0, g("K_FVZ", 0.17)]), "R": R_, "T": g("K_FT0", 0.8)},
                {"p": W(p0, r, 0.035) + 0.03 * up, "R": R_, "T": 0.5},
                {"p": W(p0, r, o + g("K_FT1O", 0.002)), "R": R_, "T": 0.5, "servo": 1, "Tf": 0.25}]
    p0 = g("K_FP0", -25.0)
    w = [{"p": W(p0, r, o + g("K_FT1O", 0.002)), "R": R_, "T": g("K_FWAIT", 0.7)}]          # R lifts off meanwhile
    for ph in np.arange(p0 + 12, g("K_FP1", 47.0) + 0.1, 12):                                  # the lid swings out about its root hinge
        w.append({"p": W(ph, r, o - g("K_FPR", 0.002)), "R": R_, "T": T})
    zs = g("K_FSZ", 0.075)
    for x in [float(v) for v in E("K_FSX", "-0.034,-0.048,-0.060").split(",")]:         # sweep the hinge strips flat over the far rim
        w.append({"p": C(x, zs), "R": R_, "T": T})
        zs -= 0.0015
    if E("K_FNOPRESS", "0") != "1":     # optional press
        w.append({"p": C(g("K_FSXE", -0.060), g("K_FPZ", 0.069)), "R": R_, "T": 0.3})               # press the folded lid down
    w.append({"p": C(g("K_FSXE", -0.060) + 0.03, 0.13), "R": R_, "T": 0.6})                     # lift away
    return w


def _extra(c):
    return TP._extra(c, "lid_strips")
