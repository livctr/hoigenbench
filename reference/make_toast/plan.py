"""make_toast v2 plan (2026-12-07: toaster in the grasp obstacles): slices lean on the loaf's cut face (task v2).
take:   R lap exit, reach, PadSeat pad pinch on slice1's two faces near its free near-top corner (thumb on the inner
        face), lift straight up (away from slice2).
insert: carry the slice, turned upright, over the near slot; lower it onto the rack; release; hand up.
press:  index tip over the lever knob, force-limited press down until the latch holds; JointHome.
v5 (12-07): lever on the toaster RIGHT end, chair 8 cm nearer; press with a forward trunk bend (PXJ), knob outer half
(KPX), home retreat toward the body (RETY), softer hold (F_HOLD 2.5). Reads only info / obs / ctx; knobs via _lib.knobs (dev); defaults are the plan."""
import math
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))   # reference (_lib)
from _lib import stageplan as SP, padpinch as PD, jointhome as JH, seatlean as SL, press_turn as PT  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills import button as B  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

R = "R"
S1 = "slice1"
HALF = (0.0605, 0.054, 0.00635)
ORIGIN = (0.0, 0.0, 0.00635)
OFFX, OFFY = knob("OFFX", 0.040), knob("OFFY", 0.028)
PHI = knob("PHI", 120.0)           # phi 120: IK 0.2 mm, wrist flex 31 dev 14 pron 47
PRE = knob("PRE", 0.04)
F_GOAL = knob("F_GOAL", 1.5)
F_HOLD = knob("F_HOLD", 2.5)       # firmer hold after the seat (the slice pivots about a light pinch)
GKW = dict(open_t=knob("OPEN", 0.012), open_f=knob("OPEN_F", 0.008), effort=knob("EFF", 0.3), v_close=knob("VCL", 0.03),
           F_touch=knob("FT", 0.2), kf=knob("KF", 30.0))
LEAN = knob("LEAN", 0.0)       # 8 -> 12 (R elbow < 30 for 3.65 s at the reach -> 1.17 s)
LIFT = knob("LIFT", 0.12)
T_LIFT = knob("T_LIFT", 1.2)
T_CARRY = knob("T_CARRY", 2.2)
ABOVE = knob("ABOVE", 0.05)        # slice bottom above the toaster top before lowering
DROP = knob("DROP", 0.004)         # slice bottom above the rack at release
T_LOWER = knob("T_LOWER", 1.6)
F_SET, F_MAX = knob("F_SET", 18.0), knob("F_MAX", 26.0)
HA = None if knob("HA", 1.0) == 0 else (knob("HAX", -0.3), knob("HAY", -1.0), knob("HAZ", 0.0))
S = {}
ABDX = knob("ABDX", 50.0)       # (v6 knob in front of the shoulder): press reach picks the least-abduction candidate
CTRUNK = {"trunk": "search"} if knob("CTRUNK", 1.0) > 0 else {}


def C(ctx, o):
    return ctx.info["constants"]["objects"][o]


def box_o(pos, Rm, c_w, R_w, h):
    return (Rm.T @ (np.asarray(c_w, float) - pos) - np.asarray(ORIGIN), Rm.T @ np.asarray(R_w, float), np.asarray(h, float))


def obstacles(ctx):
    pos, Rm = PD.obj_pose(ctx, S1)
    p2, R2 = PD.obj_pose(ctx, "slice2")
    pl, Rl = PD.obj_pose(ctx, "loaf")
    I = np.eye(3)
    tm = np.asarray(C(ctx, "toaster")["mount_pos"], float)
    return [box_o(pos, Rm, p2 + R2 @ np.array(ORIGIN), R2, HALF),
            box_o(pos, Rm, pl + Rl @ np.array([0, 0, 0.054]), Rl, (0.0508, 0.0605, 0.054)),
            box_o(pos, Rm, (-0.11, 0.25, 0.749), I, (0.14, 0.10, 0.009)),   # board (task v3: 5 cm left)
            box_o(pos, Rm, (pos[0], pos[1], 0.72), I, (0.4, 0.4, 0.02)),
            box_o(pos, Rm, tm + np.array([0, 0, 0.095]), I, (0.14, 0.085, 0.095)),   # toaster body (the pinky hit it in a dev run)
            box_o(pos, Rm, knob_c(ctx), I, np.asarray(C(ctx, "toaster")["knob"]["half"]) + 0.005)]   # lever knob + margin (from constants, v4)


def knob_c(ctx):
    from hoigenbench.rubric import signals as Sg
    tc = C(ctx, "toaster")
    return np.asarray(tc["mount_pos"], float) + Sg.qrot(np.asarray(tc["mount_quat"], float), np.asarray(tc["knob"]["centre_local"], float))


def grasp(ctx):
    if "g" not in S:
        pos, Rm = PD.obj_pose(ctx, S1)
        phis = np.radians(np.arange(0, 360, 30)) if PHI < 0 else [math.radians(PHI)]
        kw = {} if HA is None else {"hand_axis": HA}
        gs = PD.plan(ctx, R, HALF, 2, sign=int(knob("SIGN", -1)), obstacles=obstacles(ctx), pose=(pos, Rm), top=6, phis=phis,
                     origin=ORIGIN, off=(OFFX, OFFY, 0.0), fingers=int(knob("NF", 1)), **kw)
        for g in gs:
            r = g.report(); print("PADGRASP cand phi", r.get("phi"), "cost", r.get("cost"), "axis", r["parts"].get("axis_deg"), "ik", getattr(g, "ik", None), flush=True)
        S["g"] = gs[0]
        ctx.mark(skill="s11hs", event="grasp", **{k: str(v) for k, v in gs[0].report().items()})
    return S["g"]


def open_q(ctx):
    return grasp(ctx).q_open(GKW["open_t"], GKW["open_f"])


def pre_pose(ctx):
    pos, Rm = PD.obj_pose(ctx, S1)
    return grasp(ctx).wrist(pos, Rm, back=PRE)


def exit_goals(ctx):
    from hoigenbench.skills.motion import _exp, _rotvec
    W0 = ctx.kin.wrist(R)
    pre = pre_pose(ctx)
    R0 = np.asarray(W0.R, float)
    p1 = np.array([W0.p[0] + 0.5 * (pre.p[0] - W0.p[0]), -0.06, 0.74 + 0.10])
    return [Pose(np.asarray(W0.p, float) + np.array([0.0, 0.0, 0.06]), R0),
            Pose(p1, _exp(0.6 * _rotvec(np.asarray(pre.R) @ R0.T)) @ R0)]


def slot(ctx):
    tc = C(ctx, "toaster")
    sl = sorted(tc["slots"], key=lambda q: q["box_world"][0][1])[int(knob("SLOT", 0))]   # 0: the near slot
    lo, hi = (np.asarray(v, float) for v in sl["box_world"])
    top = 0.74 + float(tc["size"][2])
    rack = float(np.asarray(tc["mount_pos"], float)[2]) + float(tc["rack_z_local"])
    return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])]), top, rack


R_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # slice x -> world x, y -> up, z -> world -y (faces the person)


def slice_target(ctx, bottom_z):
    xy, _, _ = slot(ctx)
    c = np.array([xy[0], xy[1], bottom_z + HALF[1]])
    return c - R_UP @ np.array(ORIGIN), R_UP


def held_goals(ctx, targets):
    """Wrist poses that put the held slice at each (pos, R) target, from the measured hold transform."""
    ctx.kin.sync(ctx.obs["mj_qpos"])     # measured pose (kin was stale at R_lower in dev runs: hand sent 40 cm left)
    W = ctx.kin.wrist(R)
    pos, Rm = PD.obj_pose(ctx, S1)
    Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    rel_p, rel_R = Rm.T @ (Wp - pos), Rm.T @ WR
    return [Pose(p + Rt @ rel_p, Rt @ rel_R) for p, Rt in targets]


def lift_goals(ctx):
    ctx.kin.sync(ctx.obs["mj_qpos"])     # measured pose (kin was stale at R_lower in dev runs: hand sent 40 cm left)
    W = ctx.kin.wrist(R)
    return [Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, LIFT]), np.asarray(W.R, float))]


def carry_goals(ctx):
    _, top, _ = slot(ctx)
    pos, Rm = PD.obj_pose(ctx, S1)
    pt, Rt = slice_target(ctx, top + ABOVE)
    mid = 0.5 * (pos + pt) + np.array([0.0, 0.0, 0.02])
    from scipy.spatial.transform import Rotation as Rot, Slerp
    Rmid = Slerp([0, 1], Rot.from_matrix([Rm, Rt]))(0.6).as_matrix()
    return held_goals(ctx, [(mid, Rmid), (pt, Rt)])


def lower_goals(ctx):
    """Re-aim over the slot at carry height first (the loaded arm tracks the carry ~3 cm low / short), then down."""
    _, top, rack = slot(ctx)
    return held_goals(ctx, [slice_target(ctx, top + ABOVE), slice_target(ctx, rack + DROP)])


def up_goals(ctx):
    ctx.kin.sync(ctx.obs["mj_qpos"])     # measured pose (kin was stale at R_lower in dev runs: hand sent 40 cm left)
    W = ctx.kin.wrist(R)
    return [Pose(np.asarray(W.p, float) + np.array([0.0, -0.01, 0.07]), np.asarray(W.R, float))]


def knob_point(ctx):
    tc = C(ctx, "toaster")
    from hoigenbench.rubric import signals as Sg
    kl = np.asarray(tc["knob"]["centre_local"], float) + [0, 0, float(tc["knob"]["half"][2])]
    return np.asarray(tc["mount_pos"], float) + Sg.qrot(np.asarray(tc["mount_quat"], float), kl) + Sg.qrot(np.asarray(tc["mount_quat"], float), np.array([knob("KPX", 0.004), 0.0, 0.0])) + np.array([0.0, knob("PY", 0.016), 0.0])   # KPX knob-local (= world +x at yaw 0); PY world y aim (v6: the tip landed short)   # outer half of the knob (the tip landed on the housing in a dev run)


def taken(ctx):
    pos, _ = PD.obj_pose(ctx, S1)
    return (pos[2] > 0.86, f"slice1 at {np.round(pos, 3).tolist()}")


def inserted(ctx):
    pos, Rm = PD.obj_pose(ctx, S1)
    xy, top, _ = slot(ctx)
    ok = abs(pos[1] + Rm[1, 2] * 0.00635 - xy[1]) < 0.012 and pos[2] < top + 0.03   # centre sits ~8 mm above the top on the rack
    return (ok, f"slice1 at {np.round(pos, 3).tolist()} z-axis {np.round(Rm[:, 2], 2).tolist()}")


def latched(ctx):
    v = ctx.obs.get("extra", {}).get("toaster_latched") if isinstance(ctx.obs.get("extra"), dict) else None
    return (bool(v and v > 0.5), f"latched {v}")


TF = {}


def _fwd(kin, s):
    """A forward-only trunk box (no recline onto the backrest) and a comfort pull off the shoulder-rot / abd stops."""
    out = {}
    if knob("TBF", 1.0) > 0:
        cur = kin.get(SL.FLEX)
        out["trunk_bounds"] = {n: (cur[n] + math.radians(knob("TBLO", 0.0) * f), cur[n] + math.radians(knob("TBHI", 30.0) * f)) for n, f in zip(SL.FLEX, SL.SPLIT) if n in cur}
    if knob("CMF", 1.0) > 0:
        out["comfort"] = {"joints": ("forearm_pron", "wrist_flex", "wrist_dev", "shoulder_rot", "shoulder_abd"), "w": knob("CW", 3e-3), "frac": 0.2, "zone_deg": {}}
    return out


def _post(kin, s, sol, P):
    """Gate: clavicle elevation, shoulder-rot margin to its model stop, elbow height vs the shoulder (cm, + = above),
    and the same pose solved 85 mm lower (the end of the lever travel)."""
    dg = lambda n: float(np.degrees(sol.targets.get(f"{s}_{n}", 0.0)))   # noqa: E731
    lo, hi = np.degrees(kin.m.joint(f"{s}_shoulder_rot").range)
    rot = dg("shoulder_rot")
    out = {"clav": dg("clav_elev"), "rot": rot, "rotm": min(rot - lo, hi - rot), "abd": dg("shoulder_abd"), "flex": dg("shoulder_flex"), "elbf": dg("elbow_flex")}
    cl = [float(v) for g in (sol.clearances or {}).values() for v in (g.values() if isinstance(g, dict) else [g])]
    out["clr"] = 1000.0 * min(cl) if cl else 99.0
    out.update({"wf": dg("wrist_flex"), "wd": dg("wrist_dev"), "pr": dg("forearm_pron")})
    if sol.qpos is not None:
        kin.sync(sol.qpos)
        out["elb"] = 100.0 * (kin.body_pose(("Right" if s == "R" else "Left") + "ForeArm").p[2] - kin.shoulder(s)[2])
        if TF:   # curled fingers / thumb inside the housing's footprint below its top (they hit toaster_mount in dev runs)
            tl = (kin.fingertips(s)[[0, 2, 3, 4]] - TF["pos"]) @ TF["R"]
            out["wall"] = 1000.0 * max([max(0.0, TF["wall"] + knob("WMG", 0.012) - x) for x, _, z in tl if z < TF["top"] + 0.012] + [0.0])
        out["tflex"] = sum(float(v) for k, v in sol.lean_deg.items() if "flex" in k.lower()) if sol.lean_deg else 0.0
    else:
        out["elb"] = 99.0
    return out


def _exc(m):
    """Excess over the motion-quality bar (deg; elbow height in cm): clav <= 18, rot >= 12 from its stop, abd <= 35,
    wrist flex <= 45, dev -12..18, pronation <= 65, elbow >= 6 cm below the shoulder."""
    return (knob("WCL", 2.0) * max(0.0, m["clav"] - 18.0) + knob("WRT", 2.0) * max(0.0, 12.0 - m["rotm"]) + max(0.0, abs(m["abd"]) - 35)
            + max(0.0, abs(m["wf"]) - 45) + max(0.0, m["wd"] - 18) + max(0.0, -12 - m["wd"]) + max(0.0, m["pr"] - 65) + max(0.0, knob("PRL", -40.0) - m["pr"])
            + knob("WEL", 3.0) * max(0.0, m["elb"] + 6.0) + knob("WCR", 3.0) * max(0.0, knob("CLR", 8.0) - m["clr"]) + knob("WWL", 3.0) * m.get("wall", 0.0))


def _travel(kin, s, sol, P, solve_kw):
    """Plan-time gate over the whole lever travel: warm-start the same hand pose 85 mm (+ the near gap) lower."""
    if sol.qpos is None:
        return None, 1.0
    kin.sync(sol.qpos)
    P2 = Pose(np.asarray(P.p, float) - np.array([0.0, 0.0, knob("TRV", 0.085) + 0.025]), np.asarray(P.R, float))
    s2 = kin.solve(s, P2, **solve_kw)
    return _post(kin, s, s2, P2), s2.pos_err_m


class LimReach(B.JointReach):
    """JointReach whose trunk IK is capped (kin.solve trunk_limit_deg): a forward lean, little rotation / side lean
    (a free trunk rotated 33 deg and pinned the resting left arm on the chair back at 107 N)."""
    def __init__(self, *a, tlim=None, **k):
        super().__init__(*a, **k)
        self.tlim = tlim

    def _pick(self, ctx, G, ko, base, trunk):
        from hoigenbench.skills.button import self_penetration
        kin, s = ctx.kin, self.side
        from hoigenbench.rubric import signals as Sg
        tc = C(ctx, "toaster")
        TF["pos"], TF["R"] = np.asarray(tc["mount_pos"], float), np.stack([Sg.qrot(np.asarray(tc["mount_quat"], float), e) for e in np.eye(3)], axis=1)
        TF["wall"], TF["top"] = 0.5 * float(tc["size"][0]), float(tc["size"][2])
        if knob("HRHY", 1.0) > 0:   # the scapulohumeral rhythm + clavicle cost for every later solve too (JointHome shrugged 35 deg)
            kin.solve_defaults["rhythm"] = True
            kin.solve_defaults.setdefault("joint_cost", {"clav_elev": 20.0, "clav_prot": 20.0})
        best = None
        for i, P in enumerate(G):
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            sol = kin.solve(s, P, trunk=trunk, keep_out=ko, hand_q=self.hand_q or None, iters=self.iters,
                            restarts=True, w_center=self.w_center, trunk_limit_deg=self.tlim if trunk else None,
                            **_fwd(kin, s), **({"rhythm": True, "joint_cost": {"clav_elev": knob("JCC", 20.0), "clav_prot": knob("JCC", 20.0)}} if knob("RHY", 1.0) > 0 else {}))
            m3 = None
            m2 = _post(kin, s, sol, P) if knob("NR", 1.0) > 0 else None   # clav / rot margin / elbow height
            if m2 is not None and knob("TRG", 1.0) > 0:
                m3, e3 = _travel(kin, s, sol, P, dict(trunk=trunk, keep_out=ko, hand_q=self.hand_q or None, iters=self.iters, restarts=False,
                                                      w_center=self.w_center, trunk_limit_deg=self.tlim if trunk else None, rhythm=True,
                                                      joint_cost={"clav_elev": knob("JCC", 20.0), "clav_prot": knob("JCC", 20.0)}, **_fwd(kin, s)))
            pen, pair = (0.0, None)
            if self.selfcol is not None:
                pen, pair = self_penetration(kin, s, float(self.selfcol), baseline=base)
            abd = float(np.degrees(sol.targets.get(f"{s}_shoulder_abd", 0.0)))
            if ABDX > 0:   # rank every candidate; abduction <= ABDX a hard preference, then the least abduction
                dg = lambda n: abs(float(np.degrees(sol.targets.get(f"{s}_{n}", 0.0))))   # noqa: E731
                exc = max(0.0, dg("shoulder_abd") - 35) + max(0.0, dg("shoulder_rot") - 55) + max(0.0, dg("wrist_flex") - 45) + max(0.0, dg("wrist_dev") - 18)
                if m2 is not None:
                    exc = _exc(m2) if m3 is None else max(_exc(m2), _exc(m3)) + (100.0 if e3 > 0.015 else 0.0)
                key = (sol.pos_err_m > knob("ERRX", 0.012) or np.degrees(sol.rot_err_rad) > 5.0, pen > 0.0, abs(abd) > ABDX, round(exc, 0), round(sol.pos_err_m, 3))
            else:
                key = (not sol.ok, pen > 0.0, round(sol.pos_err_m, 3), pen)
            if knob("ABDDBG", 0.0) > 0:
                print(f"[abdc] {i} ok {int(sol.ok)} pen {pen*1000:.0f} err {sol.pos_err_m*1000:.0f} rot {np.degrees(sol.rot_err_rad):.0f} ko {sol.keepout_violation_m*1000:.0f} pair {pair} abd {abd:.0f} flex {np.degrees(sol.targets.get(f'{s}_shoulder_flex', 0.0)):.0f} elb {np.degrees(sol.targets.get(f'{s}_elbow_flex', 0.0)):.0f} wf {np.degrees(sol.targets.get(f'{s}_wrist_flex', 0.0)):.0f}", flush=True)
            if m2 is not None and knob("GDBG", 1.0) > 0:
                if m3 is not None:
                    print(f"[gate_end] {i} err {e3*1000:.0f} " + " ".join(f"{k} {v:.1f}" for k, v in m3.items()), flush=True)
                print(f"[gate] {i} err {sol.pos_err_m*1000:.0f} rot_err {np.degrees(sol.rot_err_rad):.0f} pen {pen*1000:.0f} " + " ".join(f"{k} {v:.1f}" for k, v in m2.items()) + f" exc {exc:.0f}", flush=True)
            if best is None or key < best[0]:
                best = (key, i, sol, pen, pair)
            if ABDX <= 0 and sol.ok and pen <= 0.0:
                break
        if ABDX > 0:
            tg = best[2].targets
            print(f"[abdpick] {s} cand {best[1]}/{len(G)} ok {best[2].ok} pen {best[3]:.4f} " + " ".join(
                f"{k[2:]} {np.degrees(tg.get(k, 0.0)):.0f}" for k in (f"{s}_shoulder_flex", f"{s}_shoulder_abd", f"{s}_shoulder_rot", f"{s}_elbow_flex", f"{s}_wrist_flex", f"{s}_wrist_dev")), flush=True)
        return best


def press_q():
    q = B.point_q(R)
    if knob("TUCK", 0.0) > 0:   # thumb tucked onto the curled fingers (it landed on the housing end wall in a dev run)
        q.update({f"{R}_thumb_cmc_flex": 0.8, f"{R}_thumb_cmc_opp": 1.0, f"{R}_thumb_mcp_flex": 0.9, f"{R}_thumb_ip_flex": 0.6})
    return q


def stages(info, ctx):
    lat = PT.q_extra("toaster_latched", lo=0.5)
    kp = knob_point
    TB = (knob("TBX", -0.2), -1.0, 0.0)     # forearm from the front-left, the hand outside the housing
    RL = knob("ROLL", -1.0)
    TLIM = {"flex": knob("TLF", 25.0), "rot": knob("TLR", 6.0), "lat": knob("TLL", 3.0)}   # press trunk caps (PTRUNK 1)
    PLEAN = knob("PLEAN", 3.0)          # >0 = the via is an armplan Move with a forward trunk lean (deg), no rotation
    YTR = PT.DOWN_YTR if RL < 0 else tuple((0.0, tl, RL) for tl in (knob("TILT", -25.0), -25.0, -40.0))
    if ABDX > 0:   # the whole tilt x roll grid, ranked by LimReach._pick (least shoulder abduction)
        YTR = tuple((0.0, float(tl), float(rl)) for tl in (-10, -25, -40, -55, -70, -80, -90) for rl in (0, 45, 90, 135, 180, 225, 270, 315))
    if knob("GRID3", 1.0) > 0:   # wide yaw x roll x tilt grid, ranked by the motion-quality-bar excess over the whole travel
        YTR = tuple((float(yw), float(tl), float(rl)) for yw in (-60, -30, 0, 30) for rl in range(0, 360, 45) for tl in (-25, -40, -55, -70))
        if knob("GRID4", 1.0) > 0:   # finer around the yaw 30 / roll 270 / tilt -70 press (palm outward, fingers clear of the housing)
            YTR = YTR + tuple((float(yw), float(tl), float(rl)) for yw in (10, 20, 30, 40, 50, 60) for rl in (240, 255, 270, 285, 300) for tl in (-60, -65, -70, -75, -80, -88))
    elif knob("GRID2", 1.0) > 0:   # yaw x roll x tilt around an earlier latch pose (yaw -30 roll 135 tilt -40), ranked by joint excess
        YTR = tuple((float(yw), float(tl), float(rl)) for yw in (-30, -50, -15, -70) for rl in (135, 90, 180) for tl in (-40, -55, -70, -25))
    elif knob("FIXR", 135.0) >= 0:   # tilt -70 roll 135 = finger forward-down, abd 0 / flex 58 / elbow 65
        YTR = tuple((knob("FIXY", 0.0), float(tl), knob("FIXR", 135.0)) for tl in (knob("FIXT", -70.0), -55.0, -80.0, -40.0))
    via = lambda c: PT.down_press_poses(c, R, kp(c), TB, gap=knob("VIA", 0.04), ytr=YTR)   # noqa: E731
    via1 = lambda c: PT.down_press_poses(c, R, kp(c), TB, gap=knob("VIA", 0.04), ytr=((knob("VY", -15.0), knob("VT", -55.0), knob("VR", 135.0)),))   # noqa: E731  ONE goal (Move goals are sequential waypoints)
    near = lambda c: PT.down_press_poses(c, R, kp(c), TB, gap=0.025, ytr=YTR)              # noqa: E731
    if knob("VDEF", 1.0) > 0:   # the via's armplan IK parked the wrist at dev 26 / flex -65: rhythm + comfort defaults from the via on
        via0 = via1

        def via1(c):
            c.kin.solve_defaults["rhythm"] = True
            c.kin.solve_defaults.setdefault("joint_cost", {"clav_elev": 20.0, "clav_prot": 20.0})
            c.kin.solve_defaults["comfort"] = _fwd(c.kin, R).get("comfort")
            if knob("VPICK", 0.0) <= 0:
                return via0(c)
            lr = LimReach(R, via, hand_q=press_q(), trunk=knob("PTRUNK", 1.0) > 0, tlim=TLIM, w_center=knob("WC", 3e-3), selfcol=0.005)   # the via goal = the gate's best pose (gap 0.04)
            kin = c.kin
            ko = kin.default_keep_outs(c.scene, R, grasp=lr.grasp, cross_body=lr.cross_body, mounted=lr.mounted)
            kin.sync(c.obs["mj_qpos"]); kin.mj.mj_kinematics(kin.m, kin.d); kin.mj.mj_collision(kin.m, kin.d)
            base = {(int(kin.d.contact[i].geom1), int(kin.d.contact[i].geom2)) for i in range(kin.d.ncon)}
            G = list(via(c))
            best = lr._pick(c, G, ko, base, lr.trunk)
            kin.sync(c.obs["mj_qpos"])
            print(f"[via_pick] {best[1]}", flush=True)
            return [G[best[1]]]
    return [SP.Stage("take", [
        SP.Move("R_exit", R, goals=exit_goals, hand_q=open_q, after=SP.FIRST, reach_tol=(15.0, 10.0)),
        SP.Move("R_reach", R, goals=lambda c: [pre_pose(c)], hand_q=open_q, after="R_exit", settle=True,
                plan_kw=({"trunk": SL.lean_targets(ctx, LEAN)} if LEAN > 0 else {"trunk": "search"})),
        SP.Raw(Step("R_seat", PD.PadSeat(R, S1, grasp, "pk", F_goal=F_GOAL, grip_kw=GKW, edge_mm=knob("EDGE", 0.5),
                                         tries=1, tol=knob("TOL", 0.006), moved_max=knob("MOVED", 0.035)), lane="R", after="R_reach_settle")),
        SP.Raw(Step("R_hold", PD.PadHold(R, S1, grasp, "pk", F_goal=F_HOLD, **GKW), lane="R_hand", after="R_seat")),
        SP.Move("R_lift", R, goals=lift_goals, held=S1, allow=("slice*",), T=T_LIFT, after="R_seat",
                step_kw={"claims": ("R_arm",)}),
    ], exit=taken, exit_on="R_lift", physics=True),
        SP.Stage("insert", [
        SP.Move("R_carry", R, goals=carry_goals, held=S1, allow=("slice1*",), T=T_CARRY, after=None,
                step_kw={"claims": ("R_arm",)}, plan_kw=CTRUNK),
        SP.Move("R_lower", R, goals=lower_goals, held=S1, allow=("slice1*", "toaster*"), T=T_LOWER, after="R_carry",
                step_kw={"claims": ("R_arm",)}, step_opts={"overlap_s": knob("LOVL", 0.2)}, plan_kw=CTRUNK),
        SP.Raw(Step("R_rel", SP.Flag("pk_open"), lane="R_flag", after="R_lower")),
        SP.Raw(Step("R_relw", SP.Rest(knob("RELW", 0.3)), lane="R_flag2", after="R_rel")),
        SP.Move("R_up", R, goals=up_goals, allow=("slice1*",), T=knob("UPT", 0.7), after="R_rel" if knob("UPA", 1.0) > 0 else "R_relw",
                step_kw=({"claims": ("R_arm",)} if knob("UPC", 1.0) > 0 else {})),   # UPC 1 = rise while R_hold opens the pads (was a 0.3 s wait on the hand claim)   # UPA 1 = rise while the pads open
    ], exit=inserted, exit_on="R_up", physics=True),
        SP.Stage("press", [
        (SP.Move("R_via", R, goals=via1, hand_q=lambda c: press_q(), after=None,
                 plan_kw={"trunk": SL.lean_targets(ctx, PLEAN)}) if PLEAN > 0 else
         SP.Raw(Step("R_via", LimReach(R, via, hand_q=press_q(), trunk=knob("PTRUNK", 1.0) > 0, tlim=TLIM, w_center=knob("WC", 3e-3), selfcol=0.005), lane="R", after=None))),
        SP.Raw(Step("R_near", LimReach(R, near, hand_q=press_q(), trunk=knob("PTRUNK", 1.0) > 0, tlim=TLIM, w_center=knob("WC", 3e-3), selfcol=0.005, servo=True, servo_s=knob("SVS", 0.2)),   # shorter servo hold (0.5 s still before the press)
                    lane="R", after="R_via", overlap_s=knob("NOV", 0.6))),
        SP.Raw(Step("R_press", PT.JointPress(R, kp, (0.0, 0.0, 1.0), ("toaster",), lat, hand_q=press_q(), F_set=F_SET, F_max=F_MAX, v_free=knob("VF", 0.08), v_press=knob("VP", 0.08),
                                             seek_max=knob("SEEK", 0.15), extra_joints=PT.TRUNK_FLEX if knob("PXJ", 1.0) > 0 else ()), lane="R", after="R_near")),
        SP.Raw(Step("R_home", JH.JointHome(R, T=knob("JH_T", 1.8), trunk=knob("JHTR", 1.0) > 0, retreat="up" if knob("RETY", 0.20) <= 0 else (0.0, -knob("RETY", 0.20), knob("RETZ", 0.04)), scene=("toaster_lever", "toaster_mount"),
                                       hover_d=(knob("HDX", 0.03), -knob("HDY", 0.05)) if knob("HDY", 0.05) > 0 else None),   # land from behind the table front edge
                    lane="R", after="R_press")),
    ], exit=latched, exit_on="R_home", physics=True)]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))
