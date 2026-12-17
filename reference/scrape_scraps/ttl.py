"""thintool: pick a thin tool (fork, spoon, table knife) lying flat on a table and test the hold under a tip load
(2026-11-26). Opt-in; generalises the yogurt_spoon spoon stage and reuses leverkey / inhand / forcepath.

Route: (1) the index tip presses on the working end and DRAGS the tool toward the body until its handle overhangs the
table edge; (2) lever key pinch on the handle end from behind (`leverkey.poses`); (3) lift; (4) every later pose is
planned from the MEASURED in-hand pose (`inhand.measure`); (5) `press_steps` = a force-trimmed press of the tool's tip
on the table (a physical test load, no hook) with a monitor that prints per-digit forces and the in-hand turn.

    from _lib import thintool as TT
    tool = TT.FORK                                  # geometry in the tool's own frame (see the dict)
    steps, key = TT.pick_steps(info, "R", tool, prefix="tt")            # ends with the tool lifted 5 cm, blackboard[key]
    steps += TT.press_steps(info, "R", tool, key, [("across", 15.0), ("along", 65.0)], F=4.0, after=steps[-1].name)
    Plan(Step("mon", TT.Monitor("R", tool, key), lane="mon"), *steps)

Table frame assumption: the table's near edge is at world y = 0 and the tool points away from the body (+y).
"""
import math
import os

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

from _lib import finehand as FH
from _lib import flatpick as FK
from _lib import forcepath as FP
from _lib import inhand as IH
from _lib import jointtakeoff as JT
from _lib import leverkey as LK

UP = np.array([0.0, 0.0, 1.0])
# end = handle end centre (mid-thickness), slope = the handle's rise toward its end (deg), w = handle thickness at the
# pinch, drag = where the index tip presses for the drag (top face), tip = the working tip (load point)
FORK = dict(obj="fork", end=(-0.099, 0.0, 0.0114), slope=5.4, w=0.003, drag=(0.060, 0.0, -0.004), tip=(0.099, 0.0, 0.001))
SPOON = dict(obj="spoon", end=(-0.0975, 0.0, 0.0114), slope=5.4, w=0.003, drag=(0.0625, 0.0, 0.0), tip=(0.095, 0.0, 0.001))
CHEF_KNIFE = dict(obj="knife", end=(-0.140, 0.0, 0.011), slope=0.0, w=0.022, drag=(0.10, -0.01, 0.012), tip=(0.20, -0.01, 0.011))


def _rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _ry(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def rot_deg(Ra, Rb):
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def _pose(c, obj):
    o = c.scene.obj(obj)
    return np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()


def cur_wrist(c, S):
    k = c.kin
    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
    W = k.wrist(S)
    W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
    k.sync(c.obs["mj_qpos"])
    return W


def overhang(c, tool):
    p, R = _pose(c, tool["obj"])
    return -float((p + R @ np.asarray(tool["end"], float))[1])


def forces(c, S, obj):
    """{link group: N} of the hand on obj (object geoms matched by prefix) + 'table' = obj on the table."""
    H = FH.SIDE_NAME[S] + "Hand"
    out = {}
    for ct in c.obs["contacts"]:
        for a, b in ((ct["a"], ct["b"]), (ct["b"], ct["a"])):
            if not b.startswith(obj):
                continue
            if a.startswith(H):
                r = a[len(H):]
                kname = next((n for n in ("Thumb", "Index", "Middle", "Ring", "Pinky") if r.startswith(n)), "palm")
                out[kname] = out.get(kname, 0.0) + float(ct["force"])
            elif not a.startswith(obj):
                out["ext:" + a.split("_")[0]] = out.get("ext:" + a.split("_")[0], 0.0) + float(ct["force"])
    return out


class Monitor(Skill):
    """Prints `TT ...` lines every `every` s: lift, step states, per-digit forces on the tool, external force on the tool
    and the in-hand drift (mm / deg) against blackboard[key]['X0'] (set by the lift and re-set before each press)."""
    name = "tt_mon"

    def __init__(self, side, tool, key, T=80.0, every=0.25):
        self.S, self.tool, self.key, self.T, self.every = side, tool, key, T, every
        self.claims = ()

    def start(self, ctx):
        self.t0 = self.tn = ctx.t
        self.z0 = float(ctx.scene.obj(self.tool["obj"]).pos[2])

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.every
            b = ctx.blackboard.get(self.key, {})
            p, R = _pose(ctx, self.tool["obj"])
            s = f"TT t={ctx.t:.2f} lift={1e3 * (p[2] - self.z0):.0f}mm ovh={1e3 * overhang(ctx, self.tool):.0f}"
            if b.get("X0") is not None:
                X = IH.measure(ctx, self.S, self.tool["obj"])
                s += f" drift={1e3 * float(np.linalg.norm(X[1] - b['X0'][1])):.1f}mm/{rot_deg(b['X0'][0], X[0]):.1f}deg"
            s += " | " + " ".join(f"{k}={v:.1f}" for k, v in sorted(forces(ctx, self.S, self.tool["obj"]).items()) if v >= 0.05)
            st = {k: v for k, v in ctx.blackboard.get("steps", {}).items() if v not in ("pending", "done")}
            s += " || " + " ".join(f"{k}:{v}" for k, v in st.items() if k != "mon")
            print(s, flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def pick_steps(info, side, tool, prefix="tt", after=None, ovh=0.058, roll=-30.0, drag_len=0.22, from_end=LK.FROM_END,
               deep=LK.DEEP, takeoff=True, lift=0.05):
    """Drag to the edge + lever key pinch + lift. Returns (steps, key); blackboard[key] holds q_hold, X0 (in-hand pose
    after the lift), lift_q. The last step is f'{prefix}_lift'."""
    S, obj, key = side, tool["obj"], f"{prefix}_{tool['obj']}"
    C = info["constants"]
    EFF = {f"{S}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    ko_fn = lambda c: FH.keep_outs(c, S, finger_table_m=0.0)   # noqa: E731
    n = lambda s: f"{prefix}_{s}"   # noqa: E731
    bb = lambda c: c.blackboard.setdefault(key, {})   # noqa: E731

    def drag(c):
        b = bb(c)
        if "dg" not in b:
            q = {nm: 0.0 for nm in FH.hand_names(info, S)}
            q.update({f"{S}_index_mcp_flex": 0.35, f"{S}_index_curl": 0.35, f"{S}_index_mcp_abd": 0.0})
            for f in ("middle", "ring", "little"):
                q.update({f"{S}_{f}_mcp_flex": 0.35, f"{S}_{f}_curl": 1.9, f"{S}_{f}_mcp_abd": 0.0})
            q.update({f"{S}_thumb_cmc_flex": 0.3, f"{S}_thumb_cmc_abd": 0.3, f"{S}_thumb_mcp_flex": 0.5, f"{S}_thumb_ip_flex": 0.5})
            hg = FH.HandGeo(c, S, q)
            p, R = _pose(c, obj)
            fwd = R @ np.array([1.0, 0, 0])
            psi = math.radians(float(os.environ.get("FDYAW", "0")))   # hand yawed (index toward the bin side) to keep the curled fingers off the bin
            Rz_ = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1.0]])
            d_w = math.cos(math.radians(60)) * (Rz_ @ fwd) - math.sin(math.radians(60)) * UP
            Rw = FH.align(FH.unit(hg.tip["index"] - hg.knuckle), d_w, hg.little_knuckle - hg.knuckle,
                          Rz_ @ R @ np.array([0, -1.0 if S == "R" else 1.0, 0]))
            tip0 = p + R @ np.asarray(tool["drag"], float)
            back = -fwd * drag_len
            if os.environ.get("FDDIR"):          # world yaw (deg) of the pull direction instead of along the handle
                a_ = math.radians(float(os.environ["FDDIR"])); back = drag_len * np.array([math.cos(a_), math.sin(a_), 0.0])
            lat = np.array([-float(os.environ.get("FLAT", "0")), 0.0, 0.0])   # lateral slide (-x) before the pull
            tip0 = tip0 + 0.0
            P = lambda t: Pose(t - Rw @ hg.tip["index"], Rw)   # noqa: E731
            ko = ko_fn(c)
            v0 = P(tip0)
            via0 = Pose(np.array([v0.p[0] + 0.04 * (1 if S == "R" else -1), -0.14, float(C["table"]["z_top"]) + 0.15]), Rw)
            ch = FH.chain(c, S, [via0, P(tip0 + 0.10 * UP - 0.12 * fwd), P(tip0 + 0.035 * UP), P(tip0)], [q] * 4, ko, iters=150)
            pl = ([P(tip0 + lat)] if lat[0] != 0 else []) + [P(tip0 + lat + 0.5 * back), P(tip0 + lat + back), P(tip0 + lat + back + 0.04 * UP)]
            ch2 = FH.chain(c, S, pl, [q] * len(pl), ko, seed=ch[-1][0], iters=150)
            print("TT drag errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch + ch2], flush=True)
            b["dg"] = dict(down=[x[0] for x in ch], pull=[x[0] for x in ch2[:-1]])
        return b["dg"]

    def drag_up(c):
        W = cur_wrist(c, S)
        q = {k_: v for k_, v in drag(c)["down"][-1].items() if k_ in FH.hand_names(info, S)}
        ch = FH.chain(c, S, [Pose(W.p + 0.04 * UP, W.R)], [q], ko_fn(c), iters=150)
        print(f"TT overhang {1e3 * overhang(c, tool):.1f} mm", flush=True)
        return [ch[0][0]]

    def grasp(c):
        b = bb(c)
        if "kn" not in b:
            p, R = _pose(c, obj)
            Pg, Pp, hq_o, hq_c = LK.poses(c, S, p + R @ np.asarray(tool["end"], float), R @ np.array([1.0, 0, 0]),
                                          roll_deg=float(os.environ.get("FROLL", roll)) if S == "R" else -roll, w=tool["w"], from_end=from_end, deep=deep,
                                          z_w=R @ UP, slope_deg=tool["slope"])
            vo = [float(v) for v in os.environ.get("FVIA", "0.03,-0.04,0.06").split(",")]
            via = Pose(np.array([Pp.p[0] + vo[0], Pp.p[1] + vo[1], Pp.p[2] + vo[2]]), Pp.R)
            ko = ko_fn(c)
            if os.environ.get("FPRS"):          # global restarts on the first knot, then warm-started
                s0 = FH.solve(c, S, via, hq_o, ko, iters=300, restarts=None)
                ch = [(FH.arm_q(s0, S, hq_o), s0)] + FH.chain(c, S, [Pp, Pg], [hq_o] * 2, ko, seed=FH.arm_q(s0, S, hq_o), iters=200)
            else:
                ch = FH.chain(c, S, [via, Pp, Pg], [hq_o] * 3, ko, iters=150)
            print("TT pick errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], "rot_deg",
                  [round(math.degrees(float(x[1].rot_err_rad)), 1) for x in ch], "fork", np.round(p, 3).tolist(),
                  "yaw", round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 1), "Pg", np.round(Pg.p, 3).tolist(), flush=True)
            b.update(kn=[x[0] for x in ch], q_close=hq_c, q_hold=hq_c)
        return b

    def lift_knots(c):
        b = bb(c)
        W = cur_wrist(c, S)
        ch = FH.chain(c, S, [Pose(W.p + f * lift * UP, W.R) for f in (0.5, 1.0)], [b["q_hold"]] * 2, ko_fn(c))
        b["lift_q"] = ch[-1][0]
        return [x[0] for x in ch]

    def set_ref(c):
        bb(c)["X0"] = IH.measure(c, S, obj)
        return True

    JP, HT = FH.JointPath, FK.LazyHandTo
    steps = []
    a0 = after
    if takeoff:
        steps.append(Step(n("off"), JT.JointTakeoff(S, T=0.5, abd=0.3, nom={"shoulder_rot": -0.1, "elbow_flex": 0.35}), lane=S, after=a0))
        a0 = n("off")
    if os.environ.get("FNODRAG"):        # the handle already overhangs the table edge: no drag
        steps += [
            Step(n("reach"), JP(S, lambda c: grasp(c)["kn"][:2], T=float(os.environ.get("FTR", "2.0")), efforts=EFF, name=n("reach")), lane=S, after=a0),
            Step(n("slide"), JP(S, lambda c: grasp(c)["kn"][2:], T=0.6, efforts=EFF, name=n("slide")), lane=S, after=n("reach")),
            Step(n("close"), HT(S, lambda c: grasp(c)["q_close"], T=0.8, efforts=EFF, name=n("close")), lane=S, after=n("slide")),
            Step(n("lift"), JP(S, lift_knots, T=1.0, efforts=EFF, hold_s=0.3, name=n("lift"), until=None), lane=S, after=n("close")),
            Step(n("ref"), FK.LazyHandTo(S, lambda c: (set_ref(c), bb(c)["q_hold"])[1], T=0.1, efforts=EFF, name=n("ref")), lane=S, after=n("lift")),
        ]
        return steps, key
    steps += [
        Step(n("dg_down"), JP(S, lambda c: drag(c)["down"], T=2.4, efforts=EFF, name=n("dg_down")), lane=S, after=a0),
        Step(n("dg_pull"), JP(S, lambda c: drag(c)["pull"], T=3.2 * drag_len / 0.22, efforts=EFF, hold_s=0.1, name=n("dg_pull"),
                              until=lambda c: overhang(c, tool) >= ovh), lane=S, after=n("dg_down")),
        Step(n("dg_up"), JP(S, drag_up, T=0.5, efforts=EFF, name=n("dg_up")), lane=S, after=n("dg_pull")),
        Step(n("reach"), JP(S, lambda c: grasp(c)["kn"][:2], T=2.0, efforts=EFF, name=n("reach")), lane=S, after=n("dg_up")),
        Step(n("slide"), JP(S, lambda c: grasp(c)["kn"][2:], T=0.6, efforts=EFF, name=n("slide")), lane=S, after=n("reach")),
        Step(n("close"), HT(S, lambda c: grasp(c)["q_close"], T=0.8, efforts=EFF, name=n("close")), lane=S, after=n("slide")),
        Step(n("lift"), JP(S, lift_knots, T=1.0, efforts=EFF, hold_s=0.3, name=n("lift"), until=None), lane=S, after=n("close")),
        Step(n("ref"), FK.LazyHandTo(S, lambda c: (set_ref(c), bb(c)["q_hold"])[1], T=0.1, efforts=EFF, name=n("ref")), lane=S, after=n("lift")),
    ]
    return steps, key


def press_steps(info, side, tool, key, tests, F=4.0, spot=None, after=None, prefix="tt", hold_s=4.0, carry=(-0.12, 0.04, 0.12)):
    """For each (tag, pitch_deg) in tests: carry via a point `carry` away (so each test includes a >= 20 cm carry), then
    press the tool's tip on the table at `spot` (world xy; default: under the tool's start) with the tool pitched
    pitch_deg tip-down, force-trimmed to F N for hold_s s (forcepath). Shallow pitch = load ACROSS the tool, steep =
    mostly ALONG. Poses come from the measured in-hand pose. The drift reference is re-set before each press."""
    S, obj = side, tool["obj"]
    C = info["constants"]
    zt = float(C["table"]["z_top"])
    EFF = {f"{S}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
    ko_fn = lambda c: FH.keep_outs(c, S, finger_table_m=0.0)   # noqa: E731
    tipl = np.asarray(tool["tip"], float)
    steps, a0 = [], after

    def mk(tag, pitch):
        def knots2(c):
            b = c.blackboard[key]
            X = IH.measure(c, S, obj)
            sp_ = np.asarray(spot if spot is not None else b.setdefault("spot", (X[2] + X[3] @ tipl)[:2] + np.array([0.0, -0.02])), float)
            yaw = math.degrees(math.atan2(X[3][1, 0], X[3][0, 0]))
            Rg = _rz(yaw) @ _ry(pitch)
            G = lambda dz: IH.wrist_for(X, np.array([sp_[0], sp_[1], zt + dz]) - Rg @ tipl, Rg)   # noqa: E731
            far = IH.wrist_for(X, X[2] + np.asarray(carry, float), IH.slerp(X[3], Rg, 0.5))
            ko = ko_fn(c)
            ch = FH.chain(c, S, [far, G(0.05), G(0.010)], [b["q_hold"]] * 3, ko, seed=b.get("lift_q"), iters=150)
            deep = FH.chain(c, S, [G(-0.03)], [b["q_hold"]], ko, seed=ch[-1][0], iters=150)
            print(f"TT press[{tag}] pitch {pitch} errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch + deep], flush=True)
            b["lift_q"] = ch[1][0]
            b[f"press_{tag}"] = (ch[2][0], deep[0][0])
            return [x[0] for x in ch[:2]]

        def k2(c):
            a, d = c.blackboard[key][f"press_{tag}"]
            c.blackboard[key]["X0"] = IH.measure(c, S, obj)
            return [a], [d]

        def back(c):
            return [c.blackboard[key]["lift_q"]]
        nm = f"{prefix}_{tag}"
        return [
            Step(nm + "_carry", FH.JointPath(S, knots2, T=2.6, efforts=EFF, name=nm + "_carry"), lane=S, after=None),
            Step(nm + "_press", FP.ForcePath(S, k2, 1.2, force=lambda c: sum(v for k_, v in forces(c, S, obj).items() if k_.startswith("ext:")),
                                             target=F, b0=0.0, active=(0, 1), hold_s=hold_s, efforts=EFF, name=nm + "_press", timeout_s=hold_s + 6.0),
                 lane=S, after=nm + "_carry"),
            Step(nm + "_up", FH.JointPath(S, back, T=1.0, efforts=EFF, name=nm + "_up"), lane=S, after=nm + "_press"),
        ]
    for tag, pitch in tests:
        ss = mk(tag, pitch)
        ss[0].after = a0
        steps += ss
        a0 = ss[-1].name
    return steps


# ---- working hold (2026-11-26): index-extended oblique fist on a flat handle. PLAN-TIME GEOMETRY ONLY: no steps,
# never run in sim. Opt-in: nothing calls it. ------------------------
# Why: the lever key pinch turns 13 deg at 0.5 N of tip load. Here the handle's TOP face lies on the rigid palm
# (index metacarpal head in front, palm heel at the butt), the index lies straight along the top toward the working end,
# and the middle fingertip clamps the handle up against the palm from below (the intent: a tip-up load is taken by the
# palm's contacts and the clamp's preload, not by a finger spring; NOT tested).
import mujoco  # noqa: E402

from _lib import toolfist as TF  # noqa: E402


class BoxFist(TF.ToolFist):
    """ToolFist geometry for a flat BOX handle whose long axis is the geom's x (ToolFist itself reads a capsule)."""

    def __init__(self, ctx, side, obj, handle, *, tip=(1.0, 0.0, 0.0), palm=(0.0, 0.0, 1.0), extra=(), gamma=60.0, rho=0.0,
                 pc=(0.100, -0.0225), station=0.0175):
        self.ctx, self.side, self.obj, self.k = ctx, side, obj, ctx.kin
        m = self.m = self.k.m
        self.d = self.k.d
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)   # noqa: E731
        self.hg = gid(handle)
        self.tool_geoms = [self.hg] + [gid(n) for n in extra]
        self.tip = TF.unit(tip)
        self.palm_face = TF.unit(np.asarray(palm, float) - float(np.dot(palm, self.tip)) * self.tip)
        self.hc = np.asarray(m.geom_pos[self.hg], float).copy()
        self.radius, self.half = float(m.geom_size[self.hg][2]), float(m.geom_size[self.hg][0])
        self.gamma, self.rho, self.pc, self.station = float(gamma), float(rho), tuple(pc), float(station)
        S = TF.SN[side]
        self.geoms = {}
        for b in range(m.nbody):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bn.startswith(S + "Hand"):
                self.geoms[bn[len(S) + 4:] or "palm"] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        self._ft = np.zeros(6)
        self.names = FH.hand_names(ctx.info, side)
        jr = lambda n: m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]   # noqa: E731
        self.rng = {n: np.degrees(jr(n)) for n in self.names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0}
        self.F, self.U = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]) * (1.0 if side == "R" else -1.0)
        self.P = np.cross(self.F, self.U) * (1.0 if side == "R" else -1.0)
        self.q_open = {n: 0.0 for n in self.names}
        self.q_open.update({f"{side}_thumb_cmc_abd": math.radians(40), f"{side}_thumb_cmc_opp": math.radians(10)})

    def half_dists(self, q, X, parts=("palm", "_pad_thenar", "_pad_hypothenar")):
        """(front, back) distances (m) from the hand parts to the working-end half and the butt half of the box handle."""
        self.place(q, X)
        m, d, g = self.m, self.d, self.hg
        size0, pos0 = m.geom_size[g].copy(), d.geom_xpos[g].copy()
        ax = d.geom_xmat[g].reshape(3, 3)[:, 0]
        out = []
        try:
            m.geom_size[g][0] = size0[0] / 4
            for e in (1.0, -1.0):
                d.geom_xpos[g] = pos0 + e * ax * size0[0] * 0.75
                out.append(min(float(mujoco.mj_geomDistance(m, d, int(a), int(g), 0.08, self._ft)) for p in parts for a in self.geoms.get(p, [])))
        finally:
            m.geom_size[g] = size0
            d.geom_xpos[g] = pos0
        return tuple(out)

    def tool_pts(self, q, X, parts):
        """[(part, geom centre in the TOOL frame, radius, half-length vector in the tool frame)] of the hand parts."""
        W = self.place(q, X)
        out = []
        for p in parts:
            for a in self.geoms.get(p, []):
                c = X[0].T @ (W.R.T @ (self.d.geom_xpos[a] - W.p) - X[1])
                h = np.zeros(3)
                if self.m.geom_type[a] == 3:
                    h = X[0].T @ (W.R.T @ (self.d.geom_xmat[a].reshape(3, 3)[:, 2] * self.m.geom_size[a][1]))
                out.append((p, c, float(self.m.geom_size[a][0]), h))
        return out

    def stations(self, q, X, butt_x, touch=0.002):
        """{part: (station mm from the butt, 'top' / 'bot' / 'side', gap mm)} for hand parts within `touch` of the handle."""
        self.place(q, X)
        W, out = self._W, {}
        for p, gs in self.geoms.items():
            best = None
            for a in gs:
                dd = float(mujoco.mj_geomDistance(self.m, self.d, int(a), int(self.hg), 0.05, self._ft))
                if best is None or dd < best[0]:
                    best = (dd, self._ft[3:].copy())
            if best is not None and best[0] <= touch:
                pt = X[0].T @ (W.R.T @ (best[1] - W.p) - X[1]) - self.hc
                face = "top" if pt[2] > 0.8 * self.radius else "bot" if pt[2] < -0.8 * self.radius else "side"
                out[p] = (round(1e3 * (pt[0] + self.hc[0] - butt_x)), face, round(1e3 * best[0], 1))
        return out


def _rot(axis, deg):
    return FH.rot_about(np.asarray(axis, float), math.radians(deg))


def work_hold(ctx, side, tool, gamma=62.0, knuckle=0.075, pc=(0.100, -0.008), squeeze=(10.0, 0.25), index_press=4.0,
              tuck=(91.0, 3.0), thumb=(20.0, 20.0), open_curl=0.4, verbose=True):
    """Plan-time shape of the working hold. knuckle: m from the butt to the handle point under the index knuckle (pc).
    thumb_st: m from the butt to the thumb pad (under the handle). deep: m the thumb is over-closed. tuck: MCP deg / curl
    of the middle, ring, little fingers (curled beside the handle; stopped earlier by contact).
    Returns dict(tf, X, q_fist, q_sq, q_pre, arm (m between the rearmost and foremost TOP contacts of the palm / index),
    need_ovh (m of overhang the thumb and the curled fingers need), st (contact stations), fit)."""
    from scipy.optimize import least_squares
    from hoigenbench.skills.hand import END_MARGIN_DEG, THUMB_WINDOWS
    S = side
    hgeom, extra = tool.get("handle", tool["obj"] + "_handle"), tuple(tool.get("extra", (tool["obj"] + "_tines",)))
    tf = BoxFist(ctx, S, tool["obj"], hgeom, extra=extra, gamma=gamma, pc=pc, station=0.0)
    butt_x = float(tf.hc[0] - tf.half)
    tf.station = knuckle - tf.half
    TOP = ["palm", "Index1", "Middle1", "Ring1", "Pinky1", "_pad_thenar", "_pad_hypothenar"]
    q0 = dict(tf.q_open)
    q0.update({f"{S}_thumb_cmc_abd": math.radians(45), f"{S}_thumb_cmc_opp": 0.0, f"{S}_index_mcp_flex": math.radians(-12.0)})
    # seat: pitch the handle about its transverse axis until the palm touches its top near BOTH ends
    Xf, best = tf.X(seat=False), None
    ty = np.cross(tf.palm_face, tf.tip)
    for a in np.arange(-20.0, 6.1, 1.0):
        R = Xf[0] @ _rot(ty, a)
        X = (R, Xf[1] + Xf[0] @ tf.hc - R @ tf.hc + 0.03 * tf.P)
        for _ in range(140):
            tf.place(q0, X)
            if tf.dist(TOP) < 0.0005:
                break
            X = (X[0], X[1] - 0.0005 * tf.P)
        fb = tf.half_dists(q0, X, parts=TOP)
        if best is None or max(fb) < best[0]:
            best = (max(fb), a, X, fb)
    X = best[2]
    # index: abduct it onto the tool's line; close() flexes it to contact
    bi = None
    for abd in np.arange(tf.rng[f"{S}_index_mcp_abd"][0] + 2, tf.rng[f"{S}_index_mcp_abd"][1] - 1.9, 1.0):
        q0[f"{S}_index_mcp_abd"] = math.radians(abd)
        y = abs([c for p, c, r, h in tf.tool_pts(q0, X, ["Index4"])][0][1])
        if bi is None or y < bi[0]:
            bi = (y, abd)
    q0[f"{S}_index_mcp_abd"] = math.radians(bi[1])
    q, rep = tf.close(X, q0=q0, fingers=("index",), thumb=False)
    q, rep2 = tf.close(X, q0=q, fingers=("middle", "ring", "little"), thumb=False, curl_max=tuck[1])
    for f in ("middle", "ring", "little"):                      # a finger that misses the handle: relaxed curl, not its range end
        if tf.dist(tf.links(f)) > 0.002:
            q[f"{S}_{f}_mcp_flex"] = min(q[f"{S}_{f}_mcp_flex"], math.radians(tuck[0] - 6.0))
        if q[f"{S}_{f}_curl"] >= tuck[1] - 0.03:
            q[f"{S}_{f}_curl"] = 1.9
    # thumb: adducted against the handle's radial edge / the index, inside the pad window (a guide, not a force digit)
    q.update({f"{S}_thumb_cmc_abd": math.radians(thumb[0]), f"{S}_thumb_cmc_opp": math.radians(thumb[1])})
    q, rep3 = tf.close(X, q0=q, fingers=(), thumb=True, thumb_order=("cmc_flex", "mcp_flex", "ip_flex"),
                       thumb_max={"cmc_flex": 45.0, "mcp_flex": 27.0, "ip_flex": 42.0})
    q_sq = tf.squeeze(q, mcp_deg=squeeze[0], curl=squeeze[1], thumb_deg=0.0, fingers=("middle", "ring", "little"))
    q_sq[f"{S}_thumb_cmc_flex"] = q[f"{S}_thumb_cmc_flex"] + math.radians(5.0)
    q_sq[f"{S}_index_mcp_flex"] = q[f"{S}_index_mcp_flex"] + math.radians(index_press)
    q_pre = dict(q)
    for f in ("middle", "ring", "little"):
        q_pre[f"{S}_{f}_curl"] = max(0.0, q[f"{S}_{f}_curl"] - open_curl)
    q_pre[f"{S}_index_mcp_flex"] = q[f"{S}_index_mcp_flex"] - math.radians(6.0)
    q_pre[f"{S}_thumb_cmc_flex"] = 0.0
    fit = rep3.get("thumb")
    st = tf.stations(q, X, butt_x)
    top = [v[0] for p, v in st.items() if v[1] == "top" and p in TOP]
    ixt = [c for p, c, r, h in tf.tool_pts(q, X, ["Index4_pad"])]
    ix_tip = 1e3 * (float(np.mean([c[0] for c in ixt])) - butt_x)
    arm = 1e-3 * ((max(top) - min(top)) if top else 0.0)
    need = 0.0
    parts = [l for f in ("middle", "ring", "little", "thumb") for l in tf.links(f)] + ["palm", "_pad_thenar", "_pad_hypothenar"]
    for qq in (q, q_pre):
        for p, c, r, h in tf.tool_pts(qq, X, parts):
            for e in (c + h, c - h):
                if e[2] - r < 0.001:
                    need = max(need, float(e[0] + r - butt_x))
    tf.k.sync(ctx.obs["mj_qpos"])
    if verbose:
        dg = lambda v: round(float(math.degrees(v)), 1)   # noqa: E731
        print(f"TT hold gamma {gamma} knuckle {1e3 * knuckle:.0f}mm pc_u {1e3 * pc[1]:.0f} pitch {best[1]:.0f} palm gaps front/back mm "
              f"{1e3 * best[3][0]:.1f}/{1e3 * best[3][1]:.1f} index_abd {bi[1]:.0f} (pad {1e3 * bi[0]:.1f}mm off axis) | COUPLE ARM (top contacts) "
              f"{1e3 * arm:.0f}mm, index tip at {ix_tip:.0f}mm | needs overhang >= {1e3 * need:.0f}mm | close {rep} {rep2} thumb {fit}", flush=True)
        print("TT hold stations (mm from butt, face, gap):", st, flush=True)
        print("TT hold q_fist:", {n.split("_", 1)[1]: (dg(v) if "curl" not in n else round(v, 2)) for n, v in q.items() if abs(v) > 1e-6}, flush=True)
        mg = {n.split("_", 1)[1]: round(float(min(math.degrees(v) - tf.rng[n][0], tf.rng[n][1] - math.degrees(v))), 1) for n, v in q.items() if n in tf.rng}
        print("TT hold plan margins deg:", mg, flush=True)
    return dict(tf=tf, X=X, q_fist=q, q_sq=q_sq, q_pre=q_pre, arm=arm, need_ovh=need, st=st, fit=fit)
