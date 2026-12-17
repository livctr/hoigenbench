"""Peel stage for task v3 (cup yaw 180, tab at world -x, hinge at world +x).
R hand: index-tip press on the lid (strip 1, next to the tab strip's crease) holds the cup down on the table.
L hand: tip pinch on the tab (tip-scan best: heading HD60, pitch EL-20, pinch-line tilt TL40, roll factor RF 0.35),
approach from the tab's outer end, then pull along the peel way points (first knot = tab strip ~46 deg)."""
import math
import os
import numpy as np
from _lib import finehand as FH
from _lib import flatpick as FK
from _lib import pickplace as PP
from _lib import jointtakeoff as JT
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

E = os.environ.get
g = lambda k, d: float(E(k, str(d)))
UP = np.array([0.0, 0.0, 1.0])
EFFR = {f"R_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
EFFL = {f"L_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
RIM = 0.0658
HINGE = np.array([-0.0395, 0.0, RIM + 0.0013])


def ry(a):
    a = math.radians(a); return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def cup_frame(c):
    o = c.scene.obj("cup")
    return np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()


def press_plan(c, info):
    """R index points down-forward onto the lid at cup-frame (PX, PY); knots: high via, 3 cm above, touch, pressed."""
    bb = c.blackboard
    if "ys_pr" in bb:
        return bb["ys_pr"]
    S = "R"
    q = {n: 0.0 for n in FH.hand_names(info, S)}
    q.update({"R_index_mcp_flex": g("YS_PIX", 0.30), "R_index_curl": g("YS_PIC", 0.30), "R_index_mcp_abd": 0.0})
    for f in ("middle", "ring", "little"):
        q.update({f"R_{f}_mcp_flex": 0.6, f"R_{f}_curl": 1.9, f"R_{f}_mcp_abd": 0.0})
    q.update({"R_thumb_cmc_flex": 0.3, "R_thumb_cmc_abd": 0.3, "R_thumb_mcp_flex": 0.5, "R_thumb_ip_flex": 0.5})
    hg = FH.HandGeo(c, S, q)
    d_loc = FH.unit(hg.tip["index"] - hg.knuckle)
    cup, Rc = cup_frame(c)
    hd = math.radians(g("YS_PHD", 120))           # world heading of the finger (from the right-near side)
    el = math.radians(g("YS_PEL", 45))            # pitched down
    fwd = np.array([math.cos(hd), math.sin(hd), 0.0])
    d_w = math.cos(el) * fwd - math.sin(el) * UP
    side = np.cross(fwd, UP)
    Rw = FH.align(d_loc, d_w, hg.little_knuckle - hg.knuckle, -side if E("YS_PSIDE", "0") == "1" else side)
    tip_r = g("YS_PTR", 0.007)                    # tip body origin above the contact (finger pad radius)
    tgt = cup + Rc @ np.array([g("YS_PX", 0.0), g("YS_PY", 0.079), RIM + 0.0005]) + tip_r * UP
    P = lambda t: Pose(t - Rw @ hg.tip["index"], Rw)
    ko = FH.keep_outs(c, S, finger_table_m=0.0)
    via0 = Pose(np.array([tgt[0] + 0.10, -0.10, float(info["constants"]["table"]["z_top"]) + 0.16]) - Rw @ hg.tip["index"] * 0, Rw)
    ch = FH.chain(c, S, [via0, P(tgt + 0.06 * UP - 0.03 * fwd), P(tgt + 0.02 * UP), P(tgt), P(tgt - g("YS_PDEP", 0.025) * UP)],
                  [q] * 5, ko, iters=150)
    print("YS press errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
    bb["ys_pr"] = dict(app=[x[0] for x in ch[:3]], touch=[ch[3][0]], press=[ch[4][0]], q=q)
    return bb["ys_pr"]


def tab_plan(c):
    """Tip pinch for side L (YS_TS): thumb pad on top of the tab, index pad under it; the pinch rolls with the tab (RF x phi)."""
    bb = c.blackboard
    if "ys_tp" in bb:
        return bb["ys_tp"]
    S = E("YS_TS", "L")
    sh = PP.PinchShape.of(c, S, tip=True)
    nf = int(g("YS_NF", 1))
    cup, Rc = cup_frame(c)
    TAB = np.array([g("YS_TABR", 0.049), g("YS_TABY", 0.0), RIM])
    W, WO = g("YS_W", 0.001), g("YS_WO", 0.030)
    yw = np.array([0, 1.0, 0])
    hd = math.radians(g("YS_THD", 30))
    f = np.array([math.cos(hd), math.sin(hd), 0.0])
    f = FH.rot_about(np.cross(UP, f), math.radians(g("YS_TEL", -20))) @ f
    u0 = FH.rot_about(f, math.radians(g("YS_TTL", 40))) @ FH.unit(-UP - (-UP @ f) * f)
    a0 = f
    hq_o, hq_c = sh.q(WO, fingers=nf), sh.q(W - g("YS_TDEEP", 0.008), fingers=nf)
    P = lambda cen, u, a, w: PP._wrist_pose(sh, w, cen, u, a)
    cen0 = cup + Rc @ TAB
    Pg = P(cen0, u0, a0, W)
    Po = P(cen0, u0, a0, WO)
    out = Rc @ np.array([1.0, 0, 0])
    Pb = Pose(Po.p + g("YS_TBK", 0.028) * out, Po.R)
    via = Pose(Pb.p + 0.03 * out + 0.06 * UP, Pb.R)
    via0 = Pose(np.array([Pb.p[0] - 0.06, -0.10, 0.88]), Pb.R)
    ko = FH.keep_outs(c, S, finger_table_m=0.0)
    ch = FH.chain(c, S, [via0, via, Pb, Po, Pg], [hq_o] * 5, ko, iters=150)
    pts = [TAB + [g("YS_K1X", -0.010), 0, g("YS_K1Z", 0.05)], [0.020, 0, RIM + 0.035], [-0.005, 0, RIM + 0.045], [-0.025, 0, RIM + 0.060], [-0.035, 0, RIM + 0.070]]
    path = [(np.asarray(p, float), math.degrees(math.atan2((np.asarray(p) - HINGE)[2], (np.asarray(p) - HINGE)[0]))) for p in pts]
    r0 = path[-1][0] - HINGE; rho0, ph0 = math.hypot(r0[0], r0[2]), math.atan2(r0[2], r0[0])
    for s_ in (0.33, 0.66, 1.0):
        ph, rh = ph0 + s_ * (math.radians(g("YS_ARC", 140)) - ph0), rho0 + s_ * (0.066 - rho0)
        path.append((HINGE + np.array([rh * math.cos(ph), 0, rh * math.sin(ph)]), math.degrees(ph)))
    RF = g("YS_RF", 0.35)
    if E("YS_V45", "0") == "1":
        # vertical-pull peel: the free flap hangs straight down from the pinch over the current peel front (crease k at
        # x = R - k w), so each pull lifts that crease (no fold at crease 1); the pads hold the tab vertical (roll 90).
        Rf, w_, L0, dz = 0.0395, 0.0395 / 3, g("YS_L0", 0.0207), g("YS_VDZ", 0.003)
        a45 = math.radians(45)
        path = [(np.array([Rf - w_ + L0 * math.cos(a45), 0, RIM + L0 * math.sin(a45)]), 45.0)]
        path += [(np.array([Rf - k * w_ - g("YS_VLEAD", 0.0), 0, RIM + L0 + (k - 1) * w_ + dz]), 90.0) for k in range(1, 7)]
        path += [(np.array([-Rf - g("YS_VOVER", 0.008), 0, RIM + L0 + 5 * w_ + dz]), 90.0 + g("YS_VTIP", 10.0))]
        RF = 1.0
    sp = [float(x) for x in E("YS_SPIN", "0").split(",")]
    poses, ch2, q_, best_prev, spins = [], [], ch[-1][0], 0.0, []
    for i, (p_, ph) in enumerate(path):
        Rr = Rc @ ry(-ph * RF) @ Rc.T
        uu, aa = Rr @ u0, Rr @ a0
        best = None
        for ps in sp:
            ar = FH.rot_about(uu, math.radians(ps)) @ aa
            Pk = P(cup + Rc @ np.asarray(p_), uu, ar, W)
            sol = FH.solve(c, S, Pk, hq_c, ko, seed=q_, iters=150, restarts=False)
            sc = sol.pos_err_m + 0.0004 * abs(ps) / 10 + 0.0004 * abs(ps - (best_prev if i else 0.0)) / 10
            if best is None or sc < best[0]:
                best = (sc, sol, ps, Pk)
        q_ = FH.arm_q(best[1], S, hq_c)
        best_prev = best[2]; spins.append(best[2])
        ch2.append((q_, best[1])); poses.append(best[3])
    print("YS spins", spins, flush=True)
    Pl = poses[-1]
    rel = [Pose(Pl.p, Pl.R), Pose(Pl.p + 0.035 * yw + 0.02 * UP, Pl.R)]
    ch3 = FH.chain(c, S, rel, [hq_o] * 2, ko, seed=ch2[-1][0], iters=150)
    e = lambda xs: [round(1e3 * float(x[1].pos_err_m), 1) for x in xs]
    print("YS tip tab errs_mm", e(ch), "peel", e(ch2), "rel", e(ch3), "margins", [x[1].summary().get("min_margin_deg") for x in ch[3:] + ch2], flush=True)
    bb["ys_tp"] = dict(app=[x[0] for x in ch[:3]], grasp=[ch[3][0], ch[4][0]], peel=[x[0] for x in (ch2 if E("YS_V45", "0") == "1" else ch2[:5])], arc=[x[0] for x in ch2[5:]],
                       rel=[x[0] for x in ch3], hq_c=hq_c, hq_o=hq_o)
    return bb["ys_tp"]


def l_rel(c, S):
    """Open the pinch where the hand is, then lift 4 cm and back off 4 cm (toward the tab side / body)."""
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k._fk()
    Wc = k.wrist(S)
    Wc = Pose(np.asarray(Wc.p, float).copy(), np.asarray(Wc.R, float).copy())
    cup, Rc = cup_frame(c)
    out = Rc @ np.array([1.0, 0, 0])
    tp = tab_plan(c)
    ko = FH.keep_outs(c, S, finger_table_m=0.0)
    ch = FH.chain(c, S, [Pose(Wc.p + 0.01 * UP, Wc.R), Pose(Wc.p + 0.05 * UP + 0.04 * out + np.array([0, -0.03, 0]), Wc.R)],
                  [tp["hq_o"]] * 2, ko, iters=120)
    print("YS L rel errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
    return [x[0] for x in ch]


def r_up(c):
    """R index off the lid: back to the 2 cm-above knot, then 6 cm up."""
    return [press_plan(c, None)["touch"][0], press_plan(c, None)["app"][2], press_plan(c, None)["app"][1]]


def steps(ctx, info):
    from _lib import jointhome as JH
    JP, HT = FH.JointPath, FK.LazyHandTo
    n = lambda s_: f"ysL_{s_}"
    S = E("YS_TS", "L")
    EFF = EFFL if S == "L" else EFFR
    npeel = int(g("YS_NPEEL", 1))
    done = lambda nm: (lambda c: c.blackboard.get("steps", {}).get(nm) == "done")
    st = []
    if E("YS_NOPRESS") != "1":
        st += [
            Step("R_off", JT.JointTakeoff("R", T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane="R"),
            Step("R_app", JP("R", lambda c: press_plan(c, info)["app"], T=g("YS_PT", 2.0), efforts=EFFR, stiff={"R_arm": 1.0}, name="R_app"), lane="R", after="R_off"),
            Step("R_touch", JP("R", lambda c: press_plan(c, info)["touch"], T=0.6, efforts=EFFR, stiff={"R_arm": 1.0}, name="R_touch"), lane="R", after="R_app"),
            Step("R_press", JP("R", lambda c: press_plan(c, info)["press"], T=0.5, efforts=EFFR, stiff={"R_arm": 1.0}, hold_s=g("YS_PHOLD", 30.0), timeout_s=80.0, name="R_press",
                               until=done(n("t_rel"))), lane="R", after="R_touch"),
            Step("R_up", JP("R", r_up, T=0.9, efforts=EFFR, stiff={"R_arm": 1.0}, name="R_up"), lane="R", after="R_press"),
        ]
    st += [
        Step(n("off"), JT.JointTakeoff(S, T=0.6, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane=S),
        Step(n("t_app"), JP(S, lambda c: tab_plan(c)["app"], T=2.4, efforts=EFF, stiff={f"{S}_arm": 1.0}, name=n("t_app")), lane=S, after=n("off")),
        Step(n("t_in"), JP(S, lambda c: tab_plan(c)["grasp"], T=1.0, efforts=EFF, stiff={f"{S}_arm": 1.0}, name=n("t_in")), lane=S, after=n("t_app")),
        Step(n("t_close"), HT(S, lambda c: tab_plan(c)["hq_c"], T=0.6, efforts=EFF, name=n("t_close")), lane=S, after=n("t_in")),
        Step(n("t_peel"), JP(S, lambda c: tab_plan(c)["peel"][:npeel], T=g("YS_TPEEL", 2.0), efforts=EFF, stiff={f"{S}_arm": 1.0}, hold_s=g("YS_THOLD", 0.6), name=n("t_peel")), lane=S, after=n("t_close")),
        Step(n("t_rel"), JP(S, lambda c: l_rel(c, S), T=1.0, efforts=EFF, stiff={f"{S}_arm": 1.0}, name=n("t_rel")), lane=S, after=n("t_peel")),
    ]
    if E("YS_REACT", "0") == "1":
        # reactive vertical pull: knot i (above crease i) is held until strip i lets go (seals <= 5 - i), then the next.
        nseal = lambda c: int(np.sum(np.asarray(c.obs.get("extra", {}).get("lid_sealed", [1] * 6))))
        knot = lambda i: (lambda c: [tab_plan(c)["peel"][i]])
        prev, out = n("t_close"), []
        for i in range(8):
            unt = (lambda c, i=i: nseal(c) <= 5 - i) if 1 <= i <= 5 else None
            nm = n(f"t_pk{i}")
            out.append(Step(nm, JP(S, knot(i), T=g("YS_KT", 0.8), efforts=EFF, stiff={f"{S}_arm": 1.0}, hold_s=g("YS_KH", 2.0) if unt else 0.2,
                                   timeout_s=g("YS_KT", 0.8) + 6.0, until=unt, name=nm), lane=S, after=prev))
            prev = nm
        st = [x for x in st if x.name != n("t_peel")]
        st = [x if x.name != n("t_rel") else Step(n("t_rel"), JP(S, lambda c: l_rel(c, S), T=1.0, efforts=EFF, stiff={f"{S}_arm": 1.0}, name=n("t_rel")), lane=S, after=prev)
              for x in st] + out
    if E("YS_LHOME", "1") == "1":
        st.append(Step(n("home"), JH.JointHome(S, scene=("table", "cup")), lane=S, after=n("t_rel")))
    return st
