"""set_place_setting reference (2026-11-22), copied with imports renamed to the ss_* copies; defaults: LIFT 0.10 (the plate clears the knife), FG 8 (the plate pivoted in a 5.5 N hold), GX -0.03 / GY 0.145 (centred within 3 cm). Draw the plate toward the table edge with the fingertips on its well floor, palm down.

plan(ctx): from the LIVE plate pose. The index / middle pads go onto the floor's near part (r R_T from the centre,
inside the foot ring, so the press does not tip the plate); the hand draws straight toward the person by D =
min(c_y - Y_T, D_MAX) (the plate's start minus its target overhang, capped below the 12 cm rule) at constant height,
with the press depth servoed on the measured hand-on-plate force (two IK paths: the surface and DEPTH below it, blended
in joint space). Then the fingertips lift off. Env: PULL_RT PULL_YT PULL_DMAX PULL_PITCH PULL_FG PULL_T PULL_SHK."""
import os, math, json, numpy as np
from _lib import underrim as UR, finehand as FH
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.context import Skill, Status
import ss_cfg as cfg
E = os.environ.get
SIDE, OBJ = "R", "plate"
FLOOR_TOP = 0.024   # dinner_plate solid stack, flat top 24 mm
PAD_H = 0.005               # pad point above the skin contact (offline: 0.0075 left the pads 3 mm off the floor)
DEPTH = 0.010               # the deep path below the surface path
NSEG = 5


class PullShape:
    """The pull's hand posture (env PULL_SHK: mcp, curl, spread, ring/little extra, thumb) and its frame in the wrist
    frame: T0 = index / middle pad midpoint, lat = index -> middle pad, e_f = index MCP -> T0."""
    def __init__(self, ctx, kw):
        s = SIDE
        q = {}
        sp = float(kw.get("spread", 0.0))
        for f, a in (("index", sp), ("middle", 0.0), ("ring", -sp), ("little", -1.5 * sp)):
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = float(kw["mcp"]), float(kw["curl"]), a
        for f in ("index", "middle", "ring", "little"):
            dm, dc = kw.get(f, (0.0, 0.0))
            q[f"{s}_{f}_mcp_flex"] += float(dm)
            q[f"{s}_{f}_curl"] += float(dc)
        for n, v in zip(UR._TH, kw["thumb0"]):
            q[f"{s}_{n}"] = float(v)
        self.hq = q
        g = FH.HandGeo(ctx, s, q)
        self.pad = g.pad
        self.T0 = 0.5 * (g.pad["index"] + g.pad["middle"])
        self.lat = FH.unit(g.pad["middle"] - g.pad["index"])
        self.e_f = FH.unit(self.T0 - g.knuckle)


def shape(ctx):
    kw = json.loads(E("PULL_SHK", '{"mcp": 0.45, "curl": 0.35, "spread": 0.0, "thumb0": [1.0, -0.1, 0.25, 0.25, 0.25], '
                                  '"ring": [-0.2, 0.0], "little": [-0.3, 0.0]}'))
    key = "pull_shape_" + json.dumps(kw, sort_keys=True)
    if key not in ctx.blackboard:
        ctx.blackboard[key] = PullShape(ctx, kw)
    return ctx.blackboard[key]


def wrist_at(sh, pad_pt, pitch_deg, yaw_deg=90.0):
    """Wrist pose with the index / middle pad midpoint at pad_pt, the two pads level (index -> middle pointing to the
    right of the pull direction yaw, deg from +x), the pads' direction (MCP -> pads) pitched pitch_deg down."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    h = np.array([math.cos(y), math.sin(y), 0.0])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    d_f = math.cos(p) * h + np.array([0, 0, -math.sin(p)])
    R = FH.frame(sh.lat, right, sh.e_f, d_f)
    return Pose(np.asarray(pad_pt, float) - R @ sh.T0, R)


def plan(ctx, key="pull_plan"):
    bb = ctx.blackboard
    if key in bb:
        return bb[key]
    sh = shape(ctx)
    o = ctx.scene.obj(OBJ)
    c = np.asarray(o.pos, float)
    rt, yt, dmax = float(E("PULL_RT", "0.090")), float(E("PULL_YT", "0.062")), float(E("PULL_DMAX", "0.105"))
    pitch, yaw = float(E("PULL_PITCH", "60")), float(E("PULL_YAW", "85"))
    D = float(np.clip(c[1] - yt, 0.0, dmax))
    z_s = c[2] + FLOOR_TOP + 0.0 + PAD_H    # floor / well wall
    extra = float(E("PULL_EXTRA", "0.03"))              # path beyond D: the drag ends on the PLATE's travel (slip)
    p0 = np.array([c[0] + float(E("PULL_DX", "0.0")), c[1] - rt, z_s])
    ko = FH.keep_outs(ctx, SIDE, finger_table_m=0.002)
    ikw = {"margin_deg": 3.0, "trunk_bounds": cfg.trunk_box(ctx)}
    hq = sh.hq
    dxt = (float(E("PULL_XT")) - c[0]) if E("PULL_XT") else 0.0          # diagonal pull to x PULL_XT
    Dn = math.hypot(D, dxt); u = np.array([dxt, -D, 0.0]) / max(Dn, 1e-9)
    pts = [p0 + u * (Dn + extra) * i / NSEG for i in range(NSEG + 1)]
    above = p0 + np.array([0.0, -0.015, 0.035])
    via = above + np.array(json.loads(E("PULL_VIA", "[-0.02, -0.12, 0.04]")))
    up = p0 + u * (Dn + 0.01) + np.array([0.0, 0.0, 0.035])
    back = np.array([p0[0] + dxt, c[1] - D - 0.129 - 0.05, c[2] + 0.05])     # pads back past the pulled plate's near rim
    sol = FH.solve(ctx, SIDE, wrist_at(sh, above, pitch, yaw), hq, ko, iters=200, trunk=True, **ikw)
    qa = FH.arm_q(sol, SIDE, hq)
    err = {"above": round(sol.pos_err_m * 1e3, 1)}
    sV = FH.solve(ctx, SIDE, wrist_at(sh, via, pitch - 10, yaw), hq, ko, seed=qa, trunk=True, **ikw)
    err["via"] = round(sV.pos_err_m * 1e3, 1)
    chS = FH.chain(ctx, SIDE, [wrist_at(sh, q, pitch, yaw) for q in pts], [hq] * len(pts), ko, seed=qa, iters=120, trunk=True, **ikw)
    koD = FH.keep_outs(ctx, SIDE, finger_table_m=-DEPTH - 0.004)      # the deep path is a spring target under the floor
    chD = FH.chain(ctx, SIDE, [wrist_at(sh, q - np.array([0, 0, DEPTH]), pitch, yaw) for q in pts], [hq] * len(pts), koD,
                   seed=chS[0][0], iters=120, trunk=True, **ikw)
    sU = FH.solve(ctx, SIDE, wrist_at(sh, up, pitch + 10, yaw), hq, ko, seed=chS[-1][0], trunk=True, **ikw)
    err.update({f"S{i}": round(s.pos_err_m * 1e3, 1) for i, (q, s) in enumerate(chS)})
    err.update({f"D{i}": round(s.pos_err_m * 1e3, 1) for i, (q, s) in enumerate(chD)})
    err["up"] = round(sU.pos_err_m * 1e3, 1)
    sB = FH.solve(ctx, SIDE, wrist_at(sh, back, pitch, yaw), hq, ko, seed=FH.arm_q(sU, SIDE, hq), trunk=True, **ikw)
    err["back"] = round(sB.pos_err_m * 1e3, 1)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    out = dict(c0=c, D=Dn, via=FH.arm_q(sV, SIDE, hq), above=qa, S=[q for q, s in chS], Dp=[q for q, s in chD], up=FH.arm_q(sU, SIDE, hq), back=FH.arm_q(sB, SIDE, hq), err=err,
               shape=sh, hq=hq, pts=pts)
    ctx.mark(skill="pull", event="plan", D_mm=round(D * 1e3, 1), c=np.round(c, 4).tolist(), err_mm=err)
    bb[key] = out
    return out


class PullDrag(Skill):
    """Press (depth servo on the hand-on-plate force) then drag along the surface path; the depth keeps servoing.
    Ends when the drag is done (or the plate has come D); writes blackboard['pull_done']."""
    name = "pull_drag"

    def __init__(self, plan_fn=plan, F_goal=None, T=None, k=None, claims=None):
        self.plan_fn = plan_fn
        self.F_goal = float(E("PULL_FG", "4.0")) if F_goal is None else F_goal
        self.T = float(E("PULL_T", "1.6")) if T is None else T
        self.k = float(E("PULL_K", "2.0")) if k is None else k
        self.claims = tuple(claims) if claims else (f"{SIDE}_arm", f"{SIDE}_hand")
        self.timeout_s = self.T + 6.0

    def start(self, ctx):
        p = self.plan_fn(ctx)
        self.names = list(p["S"][0].keys())
        self.QS = np.array([[q[n] for n in self.names] for q in p["S"]])
        self.QD = np.array([[q[n] for n in self.names] for q in p["Dp"]])
        self.d, self.s, self.tau, self.phase, self.t_ok = 0.0, 0.0, 0.0, "press", None
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T + 1.0
        self.c0 = np.asarray(ctx.scene.obj(OBJ).pos, float).copy()
        self.p = p
        FH.ArmDriver.of(ctx, SIDE).claim(self)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k._fk()
        act = 0.5 * (k.body_pose("RightHandIndex4_pad").p + k.body_pose("RightHandMiddle4_pad").p)
        tha = k.body_pose("RightHandThumb3_pad").p.copy(); wa = k.wrist(SIDE).p.copy()
        k.set_commanded(ctx.cmd.targets); k._fk()
        cmd = 0.5 * (k.body_pose("RightHandIndex4_pad").p + k.body_pose("RightHandMiddle4_pad").p)
        thc = k.body_pose("RightHandThumb3_pad").p.copy(); wc = k.wrist(SIDE).p.copy()
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill=self.name, event="start", pad_act_mm=np.round((act - p["pts"][0]) * 1e3, 1).tolist(),
                 pad_cmd_mm=np.round((cmd - p["pts"][0]) * 1e3, 1).tolist(),
                 th_act_mm=np.round((tha - p["pts"][0]) * 1e3, 1).tolist(), th_cmd_mm=np.round((thc - p["pts"][0]) * 1e3, 1).tolist(),
                 wr_err_mm=np.round((wa - wc) * 1e3, 1).tolist())

    def q_at(self, s, d):
        n = len(self.QS) - 1
        x = float(np.clip(s, 0, 1)) * n
        i = min(int(x), n - 1)
        u = x - i
        qs = (1 - u) * self.QS[i] + u * self.QS[i + 1]
        qd = (1 - u) * self.QD[i] + u * self.QD[i + 1]
        return qs + float(np.clip(d, 0.0, 1.0)) * (qd - qs)

    def step(self, ctx):
        if FH.ArmDriver.of(ctx, SIDE).superseded(self):
            return Status.DONE
        F = sum(FH.link_force(ctx, SIDE, OBJ, finger=f) for f in ("index", "middle", "ring", "little"))
        self.d = float(np.clip(self.d + self.k * (self.F_goal - F) / self.F_goal * ctx.dt, 0.0, 1.0))
        if self.phase == "press":
            ok = F > 0.6 * self.F_goal
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if (self.t_ok is not None and ctx.t - self.t_ok > 0.12) or ctx.t - self.t0 > 2.5:
                self.phase, self.t1 = "drag", ctx.t
                ctx.mark(skill=self.name, event="drag", F=round(F, 2), d=round(self.d, 3))
        elif self.phase == "drag":
            self.tau = min(1.0, (ctx.t - self.t1) / self.T)
            self.s = FH.M.minjerk(self.tau)
            moved = float(np.linalg.norm((np.asarray(ctx.scene.obj(OBJ).pos, float) - self.c0)[:2]))
            if moved >= self.p["D"] - 0.002 and not getattr(self, "frozen", False):
                self.frozen, self.s_freeze = True, self.s
            if getattr(self, "frozen", False):
                self.s = self.s_freeze
            if self.tau >= 1.0 or (getattr(self, "frozen", False) and ctx.t - self.t1 > 0.3):
                c = np.asarray(ctx.scene.obj(OBJ).pos, float)
                ctx.mark(skill=self.name, event="done", moved_mm=np.round((c - self.c0) * 1e3, 1).tolist(), F=round(F, 2))
                ctx.blackboard["pull_done"] = True
                FH.write(ctx, dict(zip(self.names, self.q_at(1.0, self.d))))
                return Status.DONE
        FH.write(ctx, dict(zip(self.names, self.q_at(self.s, self.d))))
        ctx.cmd.stiff(f"{SIDE}_arm", float(E("PULL_STIFF", "1.5")))
        ctx.cmd.stiff(f"{SIDE}_hand", float(E("PULL_HSTIFF", "1.5")))
        return Status.RUNNING
