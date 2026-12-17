"""set_place_setting reference (2026-11-22), copied with imports renamed to the sps_* copies; defaults: LIFT 0.10 (the plate clears the knife), FG 8 (the plate pivoted in a 5.5 N hold), GX -0.03 / GY 0.145 (centred within 3 cm). Plate stage (set_place_setting): pull the plate to the table edge (pullplate.py), then the
carry grasp at the overhang (below), lift, carry to the placemat, set down, release, home. From the LIVE plate pose.
Plate carry grasp at the table-edge overhang. The hand comes up out of the lap under the overhanging near
rim: forearm half supinated (the palm rolled ROLL deg from palm-up toward thumb-up), fingers curled (mcp 0.8, curl 0.6),
pads up under the well wall ~4 cm in, the thumb pad down on the rim top (UR's chain: enter, tilt about the far foot
edge, slide, ThumbHold, lift, carry / set back, release, out, home). Plan-local roll of UR's hand frame (roll.py).
env: AZ ROLL TH PIV ENTER SLIDE HOLD THUMB SHK HSHK PB PU PP LIFT GX GY GYAW CARRY FG TR TC"""
import os, sys, math, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import underrim as UR, finehand as FH
import sps_cfg as cfg, sps_roll as roll, sps_pullplate as PP, sps_carry_release as CR
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.context import Skill, Status
E = os.environ.get
J = lambda n, d: json.loads(E(n, d))
SIDE, OBJ = "R", "plate"


def plan_fn(ctx):
    bb = ctx.blackboard
    if "ur_plan" in bb:
        return bb["ur_plan"]
    roll.enable(float(E("ROLL", "-50")))
    c = np.asarray(ctx.scene.obj(OBJ).pos, float)
    carry = False                                  # the carry knots come from carry_release.py (measured grip)
    gs = (0.0, 0.0)
    ikw = {"margin_deg": 3.0, "trunk_bounds": cfg.trunk_box(ctx)}
    az, enter = float(E("AZ", "-80")), list(J("ENTER", "[0.052, 10, 0.004]"))
    rho_edge = 0.129 - c[1] / max(0.2, -math.sin(math.radians(az)))     # rho where the grasp radial meets the table edge
    rho_max = rho_edge - float(E("EDGE_CLR", "0.012"))
    shift = min(0.0, rho_max - enter[0])                                  # pull came short: everything moves out
    enter[0] += shift
    enter = tuple(enter)
    ctx.mark(skill="hm6a", event="entry", rho_edge_mm=round(rho_edge * 1e3, 1), shift_mm=round(shift * 1e3, 1))
    shk, hshk = J("SHK", '{"mcp": 0.8, "curl": 0.6}'), J("HSHK", '{"mcp": 0.8, "curl": 0.6}')
    if E("THOPEN", "1") == "1":       # the open thumb: its pad THOPEN_AT (G frame) at the entry pose, above the rim
        sh0 = UR.UnderShape.of(ctx, SIDE, **shk)
        rp = UR.RelPose(ctx, sh0, UR.GraspFrame.at(ctx, OBJ, az, 0.129))
        WrA = rp.support(enter[0], enter[1], enter[2])[0]
        xo, rep = rp.thumb_solve(WrA, np.array(J("THOPEN_AT", "[0.0, -0.015, 0.038]")))
        ctx.mark(skill="hm5r", event="thumb_open", rep=rep)
        shk = dict(shk, thumb0=tuple(round(float(v), 4) for v in xo))
        hshk = dict(hshk, thumb0=shk["thumb0"])
    dmid = J("DMID", '{"middle_mcp_flex": 0.6, "middle_curl": 0.4, "index_mcp_flex": -0.1}')             # extra flexion of the middle finger (rad) so its pad meets the underside beside the index
    if dmid:
        for kw_ in (shk, hshk):
            sh_ = UR.UnderShape.of(ctx, SIDE, **kw_)
            if not getattr(sh_, "_hm5r_dmid", False):
                for k_, v_ in dmid.items():
                    sh_.q_fing[f"{SIDE}_{k_}"] = sh_.q_fing.get(f"{SIDE}_{k_}", 0.0) + v_
                sh_._hm5r_dmid = True
    saved = np.array(ctx.cmd.targets, float).copy()      # seed the IKs from the start posture, not the pull's palm-down arm
    it = ctx.info["init_targets"]
    if isinstance(it, dict):
        for n_, v_ in it.items():
            if n_ in ctx.cmd.index:
                ctx.cmd.targets[ctx.cmd.index[n_]] = float(v_)
    else:
        ctx.cmd.targets[:] = np.asarray(it, float)
    p = UR.plan_scoop(ctx, SIDE, OBJ, az=az, r_edge=0.129, theta=float(E("TH", "10")), pivot_x=float(E("PIV", "0.192")),
                      enter=enter, slide=tuple((s[0] + shift, s[1]) for s in J("SLIDE", "[[0.052, 10], [0.053, 10]]")),
                      hold=tuple([h + (shift if i == 0 else 0.0) for i, h in enumerate(J("HOLD", "[0.054, 10, -0.003]"))]), thumb_at=tuple(J("THUMB", "[0.008, -0.015, 0.024]")), thumb_sq=float(E("TSQ", "0.020")),
                      lift=float(E("LIFT", "0.10")), goal_shift=gs, cock=float(E("COCK", "0")), goal_yaw=float(E("GYAW", "0")) if carry else 0.0,
                      pre_back=float(E("PB", "0.04")), pre_up=float(E("PU", "0.0")), pre_pitch=float(E("PP", "0")),
                      trunk=True, finger_table_m=0.001, ik_kw=ikw, shape_kw=shk, hold_shape_kw=hshk)
    ctx.cmd.targets[:] = saved
    return p


class Log(Skill):
    name = "hm5r_log"; claims = (); timeout_s = 400.0
    def start(self, ctx):
        self.tn = ctx.t; self.t_expected_end = ctx.t + 300
        self.p0 = np.asarray(ctx.scene.obj(OBJ).pos, float).copy()
    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += 0.1
            o = ctx.scene.obj(OBJ); R = np.asarray(o.R, float)
            F = {f[0]: round(FH.link_force(ctx, SIDE, OBJ, finger=f), 1) for f in FH.FINGERS}
            F["p"] = round(FH.link_force(ctx, SIDE, OBJ, palm=True), 1)
            tl = {}
            for c in ctx.obs["contacts"]:
                for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                    if a.startswith("Right") and b in ("table", "chair", "placemat"):
                        tl[a[9:] + "|" + b[:3]] = round(tl.get(a[9:] + "|" + b[:3], 0.0) + float(c["force"]), 1)
            sup = round(sum(float(c["force"]) for c in ctx.obs["contacts"] if OBJ in (c["a"], c["b"]) and
                            ({c["a"], c["b"]} & {"table", "placemat"})), 1)
            cp = {}
            P0 = np.asarray(o.pos, float)
            for c in ctx.obs["contacts"]:
                for a, b, sg in ((c["a"], c["b"], 1.0), (c["b"], c["a"], -1.0)):
                    if a.startswith("RightHand") and b == OBJ and a[9:] not in cp:
                        lp = R.T @ (np.asarray(c["point"], float) - P0)
                        cp[a[9:]] = [round(129 - 1e3 * math.hypot(lp[0], lp[1])), round(1e3 * lp[2]),
                                     round(math.degrees(math.atan2(lp[1], lp[0]))), round(float(c["force"]), 1)]
            ctx.mark(skill="hm5r_log", cp=cp, F=F, body=tl, sup=sup, d_mm=np.round((np.asarray(o.pos) - self.p0) * 1e3, 0).tolist(),
                     tilt=round(math.degrees(math.acos(max(-1, min(1, R[2, 2])))), 1),
                     tin=round(math.degrees(math.asin(float(np.dot(R[:2, 2], -np.array([math.cos(math.radians(float(E("AZ", "-80")))),
                                                                                    math.sin(math.radians(float(E("AZ", "-80"))))]))))), 1))
        return Status.RUNNING


class _Sq:
    """The hold shape with the long fingers squeezed with the thumb: q(x) + f * dq, f = min(1, s / S_FULL) (0 -> 1 as the
    thumb's squeeze builds; back to 0 while the thumb opens)."""
    def __init__(self, sh, h):
        self._sh, self._h = sh, h
    def __getattr__(self, n):
        return getattr(self._sh, n)
    def q(self, x):
        q = dict(self._sh.q(x)); h = self._h
        f = min(1.0, h.s / float(E("S_FULL", "0.8")))
        if h.phase == "open":
            f *= max(0.0, 1.0 - (h.ctx_t - h.t_rel) / h.T_open)
        for k, v in h.dq.items():
            if k in q:
                q[k] = q[k] + f * v
        return q


class GripHold(UR.ThumbHold):
    """UR.ThumbHold whose long fingers squeeze with the thumb (a whole-hand grip, not a thumb-only press)."""
    def __init__(self, *a, dq=None, **kw):
        super().__init__(*a, **kw)
        self.dq = dict(dq or {})
    def start(self, ctx):
        super().start(ctx)
        self.sh = _Sq(self.sh, self)
        self.ctx_t = ctx.t
    def step(self, ctx):
        self.ctx_t = ctx.t
        return super().step(ctx)


def reach_knots(ctx):
    Q = plan_fn(ctx)["Q"]
    P = PP.plan(ctx)
    return [P["up"], P["back"]] + [Q[n] for n in E("REACH", "via,pre,A").split(",")]


def pull_reach_knots(ctx):
    P = PP.plan(ctx)
    return [P["via"], P["above"], P["S"][0]]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        cl = (f"{SIDE}_arm", f"{SIDE}_hand", "trunk")
        st = UR.scoop_steps(SIDE, OBJ, plan_fn, F_goal=float(E("FG", "8")), carry=E("CARRY", "0") == "1",
                            T_carry=float(E("TC", "2.4")), hold_s=float(E("HOLD_S", "0.6")), T_tilt=float(E("TT", "0.7")),
                            T_scoop=float(E("TS", "0.8")),
                            hand_stiff=float(E("HSTIFF", "1.5")) if E("HSTIFF", "1.5") else None,
                            stiff_arm=float(E("ASTIFF", "1.0")) if E("ASTIFF") else None)
        fq = J("FQ", '{}')
        for s in st:
            if s.name.endswith("_ur_thumb"):
                s.skill = GripHold(SIDE, OBJ, plan_fn, "ur", F_goal=float(E("FG", "8")),
                                   stiff=float(E("HSTIFF", "1.5")) if E("HSTIFF", "1.5") else None,
                                   dq={f"{SIDE}_{k}": v for k, v in fq.items()})
                s.skill.s_max = float(E("SMAX", "3.0"))
        if E("CARRY", "1") == "1":                   # carry + set-down by contact + release (carry_release.py)
            held = lambda ctx: bool(ctx.blackboard.get("ur_held"))
            rel = lambda ctx: bool(ctx.blackboard.get("ur_released"))
            st = [s for s in st if not s.name.endswith(("_ur_carry", "_ur_open", "_ur_out", "_ur_home"))]
            ref = {}
            jp = FH.JointPath(SIDE, lambda c: CR.carry_knots(c, plan_fn(c)), T=float(E("TC", "3.6")), hold_s=0.0,
                              claims=(f"{SIDE}_arm", "trunk"), until=CR.Touch(ref, float(E("TOUCH_AFTER", "0.75"))))
            ref["skill"] = jp
            st += [Step(f"{SIDE}_carry", jp, lane=SIDE, after=f"{SIDE}_ur_scoop", when=held),
                   Step(f"{SIDE}_open", UR._SetKey("ur_open"), lane=f"{SIDE}k", after=f"{SIDE}_carry"),
                   Step(f"{SIDE}_rel", FH.JointPath(SIDE, lambda c: CR.release_knots(c, plan_fn(c)), T=float(E("TREL", "2.0")),
                                                    hold_s=0.1, claims=cl), lane=SIDE, after=f"{SIDE}_open", when=rel),
                   Step(f"{SIDE}_home", FH.JointHome(SIDE, T=float(E("THOME", "2.2")), trunk=True, knots=lambda c: c.blackboard.get("hm6a_via")),
                        lane=SIDE, after=f"{SIDE}_rel", overlap_s=0.1)]
        tail = [s for s in st if not s.name.endswith("_ur_reach")]
        head = [Step("log", Log(), lane="log"),
                Step(f"{SIDE}_pull_reach", FH.JointPath(SIDE, pull_reach_knots, T=float(E("TPR", "2.2")), hold_s=0.0, claims=cl,
                                                                    stiff={f"{SIDE}_hand": 1.5, f"{SIDE}_arm": 1.3}), lane=SIDE),
                Step(f"{SIDE}_pull", PP.PullDrag(claims=cl), lane=SIDE, after=f"{SIDE}_pull_reach"),
                Step(f"{SIDE}_ur_reach", FH.JointPath(SIDE, reach_knots, T=float(E("TR", "2.8")), hold_s=0.2, claims=cl), lane=SIDE,
                     after=f"{SIDE}_pull")]
        return Plan(*head, *tail)
FH.dump_log_hook(Policy)
