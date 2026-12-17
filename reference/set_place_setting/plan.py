"""set_place_setting reference plan (2026-11-22). Official start, unassisted, contact only, rhythm on.

Built in steps: the knife stage, the fork from the handle's live pose (home via), the plate stage (pull <= 12 cm,
under-rim grasp, measured-grip carry, contact set-down, un-roll release), the napkin width pinch (plan-local trunk
hold), then the napkin pinch at its CoM with the trunk solved at the grasp knot, the four-stage chain, the fork on the
napkin's live pose, plate goal / lift / grip and the left-hand re-seat.

Order (text: the napkin before the fork; the plate after the pieces on it): knife, napkin, fork, plate, all with the
right hand (either hand; the stack is on the right). Each piece: PinchPickPlace (reference/_lib/
pickplace.py: one blended reach spline, a servoed seek descent, a thumb-index tip pinch closed on the measured force,
one blended carry spline, a contact set-down and release), then the hand goes home to the lap; the plate's steps are
from sps_plate_stage.py and its sps_* helpers (copies with the defaults below).

Chosen constants (and why):
  * knife (sps_knife.KNIFE): tip pinch across the handle at the knife's CoM (x -0.035: no pitch moment in
    the carry), approach leaned 30 deg, aperture +5 cm, goal (0.215, 0.215) yaw 95 -> lands ~(0.20, 0.17) yaw 79 on
    the mat (the arm-only turn saturates; the remaining turn is in-hand slip about the pinch).
  * napkin (MODE width): the rigid 254 x 85 x 6 mm stand-in (text adaptation 4) is pinched from above ACROSS its width:
    the thumb pad on the near edge's face, the index pad on the far edge's face (85 mm aperture), at its CoM (XL 0:
    a dev run pinched 8 cm off the CoM and the napkin swung out of a 1.4 N pinch). The near-edge thumb-on-top pinch needs
    the curled fingers 28-46 mm under the napkin, with 17.5 mm above the plate floor (a plan-time probe). The pinch
    point is reached with TrunkGrasp (TRUNK 4): the trunk is solved once at the grasp knot pushed OS 1.5 cm further
    from the right shoulder (Spine1 ~24 deg lean), then held for the arm-only pre / seek / grasp knots, so every near
    knot shares one trunk posture (trunk reach knots solved separately landed 11-145 mm off in dev runs);
    the carry knots are solved with the trunk. Set down at (-0.215, 0.17) yaw 75 (lands ~(-0.217, 0.176) yaw 72: X2's
    footprint window at x -0.215 is yaw 90 +- 27). Seek tol 8 mm (one final 3-D correction). Home with the trunk.
  * fork (TRUNK 2: arm-only near knots, trunk in the carry): tip pinch across the handle 12 mm along the handle part
    (handle_live: from the handle part's live pose; the fork lies 8 deg tilted in the well), aperture +5 cm (with +3 cm
    the open thumb landed on the handle), set down on the napkin's LIVE centre + (0.011, 0.008) (the measured
    in-hand slip), yaw 95, hover 10 cm (the fork pitches ~25-30 deg in the tip pinch; at 3-6 cm its tines touched
    the napkin before the set-down). Home via up + back over the table's near edge, with the trunk.
  * plate: GX -0.03 / GY 0.145 (GX 0 / GY 0.158 left it 3.9 cm from the mat centre with LIFT 0.10),
    LIFT 0.10 (at 0.08 the tilted plate's rim hit the knife), FG 8 N hold (at 5.5 N the plate pivoted ~30 deg
    in the hand). Defaults baked into the sps_* copies.
  * left hand: rests on the lap; at the end it is lifted 4 cm and set back on its start pose (stiffness 1.0; the
    leaning trunk drags it ~6 cm over the thigh while its arm is compliant: a dev run missed E10 at 5.4 cm).
Poses come from info / obs / ctx.kin / ctx.scene (live object poses) and the catalog part geometry; no simulator
state, hooks, welds, teleports or assist. Env knobs (K_ / N_ / F_<key>, STAGES, ...) exist for dev runs only."""
import os, sys, math, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import pickplace as PP
import sps_knife as D
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import Home
from hoigenbench.skills.motion import _exp
E = os.environ.get
MAT_Z = 0.743


def _qR(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def part_frame(ctx, obj, part):
    """World pose (p, R) and half-size of a catalog part of `obj`, from the LIVE object pose (obs) + the catalog."""
    cat = PP.catalog_of(ctx, obj)
    pt = next(p for p in cat["parts"] if p["name"] == part)
    o = ctx.scene.obj(obj)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    Rp = _qR(pt.get("quat", [1, 0, 0, 0]))
    return p + R @ np.asarray(pt["pos"], float), R @ Rp, np.asarray(pt["size"], float)


def handle_live(obj, s, dz, w, fingers=2, tilt=0.0, part="handle"):
    """Pinch across the handle's width at s m along the handle part's own axis (from its centre), dz m above its
    mid-plane (the part's z), approach down the part's -z leaned `tilt` deg about the pinch axis. From the handle
    part's live pose: the fork lies tilted ~8 deg in the plate's well and its 3 mm handle is pitched 5.4 deg."""
    def g(ctx):
        c0, Rh, hs = part_frame(ctx, obj, part)
        u = Rh[:, 1].copy()
        a = _exp(math.radians(tilt) * u) @ (-Rh[:, 2])
        return {"c": c0 + Rh @ np.array([s, 0.0, dz]), "u": u, "a": a, "w": w, "fingers": fingers}
    return g


def napkin_width(xl, dz=0.0, w=0.085, fingers=2, tilt=0.0, cy=0.0):
    """Top-down pinch ACROSS the napkin's width (85 mm): the thumb pad on the NEAR edge's face, the finger pads
    on the far edge's face, approach from above leaned `tilt` deg about the pinch axis (+ = from the near side), at xl m
    along the napkin, dz m above its mid-plane. (The thumb-on-top edge pinch needs the curled fingers 45 mm under the
    napkin: there is 17.5 mm above the plate floor; the end pinch puts them into the table.)"""
    def g(ctx):
        o = ctx.scene.obj("napkin")
        R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
        u = R[:, 1].copy()
        a = _exp(math.radians(tilt) * R[:, 0]) @ (-R[:, 2])
        return {"c": p + R @ np.array([xl, cy, dz]), "u": u, "a": a, "w": w, "fingers": fingers}
    return g


KNIFE = dict(D.KNIFE, EX="plate,placemat,napkin", NEAR=0.15, LEAN=0, RET=0.07, HV=0)
# napkin: top-down tip pinch across its 85 mm width at its CoM (XL 0, CY -5 mm), thumb on the near edge's face;
# approach path leaned 40 deg from the near side (TILT: the pre / seek points lie behind and above the grasp), aperture
# +4 cm, grip 8 x its weight; TrunkGrasp (TRUNK 4, OS 1.5 cm); set-down (-0.215, 0.17) yaw 75; seek tol 8 mm (see the
# module docstring for the reasons)
NAPKIN = dict(KNIFE, XL=0.0, DZ=0.0, W=0.085, NF=1, TIP=1, XY="[-0.215, 0.17]", YAW=75, GL=8,
              PRE=0.06, OM=0.04, APEX=0.12, TR=2.2, TC=2.6, SEEK='{"tol": 0.008}', TRUNK=4, TH=1.8, TILT=40, CY=-0.005,
              EX="plate,placemat,fork,knife", NEAR=0.20, LEAN=0, OS=0.015, OSZ=0.0, SQ=0.02, HV=1, HT=1)
FORK = dict(KNIFE, S=0.012, DZ=0.0, W=0.013, XY="[-0.17, 0.19]", YAW=95, OM=0.05, TRUNK=2, RET=0.10, HV=1, TH=2.2,
            ONNAP=1, FDX=0.011, FDY=0.008, HT=1, HOV=0.10)
# ONNAP: the fork's set-down xy = the napkin's LIVE centre + (FDX, FDY) (a dev run: commanded (-0.17, 0.19) landed at
# (-0.181, 0.182), i.e. ~(-0.011, -0.008) of in-hand slip), so its centre lands over the napkin wherever it was laid
class CarryTrunk(D.CarryTrunkPP):
    """sps_knife's CarryTrunkPP with NEAR measured from the grasp centre (the napkin's origin is 4 cm from its near edge,
    so wrist poses 12-17 cm from it were solved with the trunk, and trunk reach knots are not tracked: e0 68 mm in dev runs)."""
    NEAR = 0.15

    def _ik(self, ctx, pose, hand_q, restart):
        if not hasattr(self, "_c0"):
            self._c0 = np.asarray(self.grasp(ctx)["c"], float)
        o = ctx.scene.obj(self.obj)
        p_o = np.asarray(o.pos, float)
        near = float(np.linalg.norm(np.asarray(pose.p, float) - self._c0)) < self.NEAR
        kin = ctx.kin
        if not near:
            return PP.PinchPickPlace._ik(self, ctx, pose, hand_q, restart)
        names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not PP._is_hand(n))
                 or n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        held = kin.get(names)
        self.trunk = False
        try:
            sol, q = PP.PinchPickPlace._ik(self, ctx, pose, hand_q, restart)
        finally:
            self.trunk = True
        return sol, {**held, **q}


class TrunkNear(CarryTrunk):
    """CarryTrunk whose NEAR poses (pre, seek stop, grasp) are solved arm-only with the trunk HELD at one leaned
    solution (the first near pose solved with the trunk), not at the commanded start posture: every reach knot near the
    object then shares one trunk posture (a dev run: q_st had the trunk unmoved while the pre knot leaned -> e0 50-87 mm).
    The far (carry) poses are solved with the trunk, as in CarryTrunk."""

    def _ik(self, ctx, pose, hand_q, restart):
        if not hasattr(self, "_c0"):
            self._c0 = np.asarray(self.grasp(ctx)["c"], float)
        near = float(np.linalg.norm(np.asarray(pose.p, float) - self._c0)) < self.NEAR
        kin = ctx.kin
        tq = getattr(self, "_tq", None)
        if not near or tq is None:
            keys = list(tq) if tq else []
            held = kin.get(keys) if keys else {}       # the previous knot's values (the private model sits there)
            self.trunk = True
            sol, q = PP.PinchPickPlace._ik(self, ctx, pose, hand_q, restart)
            if near:
                self._tq = dict(q)                      # the first near pose: its whole solution is the held posture
            return sol, {**held, **q}
        kin.set_commanded(tq)
        self.trunk = False
        try:
            sol, q = PP.PinchPickPlace._ik(self, ctx, pose, hand_q, restart)
        finally:
            self.trunk = True
        return sol, {**tq, **q}


class TrunkGrasp(TrunkNear):
    """TrunkNear whose held trunk posture is solved at the GRASP knot (not the pre knot), pushed OS m further
    along the horizontal line from the right shoulder (and OSZ m down), so the arm-only near knots (pre, seek stop,
    grasp) have slack: dev runs (pinch at the napkin's CoM) had the arm-only grasp knot 11-35 mm short with the
    trunk held at the pre knot's lean."""
    OS, OSZ = 0.0, 0.0

    def _chain(self, ctx, poses, hand_qs):
        if getattr(self, "_tq", None) is None:
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.mj.mj_kinematics(kin.m, kin.d)
            sh = np.asarray(kin.body_pose("RightShoulder" if self.side == "R" else "LeftShoulder").p, float)
            Wg = poses[1]
            d = np.asarray(Wg.p, float) - sh
            d[2] = 0.0
            d /= np.linalg.norm(d) + 1e-9
            P = Pose(np.asarray(Wg.p, float) + self.OS * d - np.array([0.0, 0.0, self.OSZ]), Wg.R)
            self.trunk = True
            sol, q = PP.PinchPickPlace._ik(self, ctx, P, hand_qs[1], True)
            self._tq = dict(q)
            self._tq_err = round(float(sol.pos_err_m) * 1e3, 1)
            self._tq_lean = getattr(sol, "lean_deg", None)
            kin.sync(ctx.obs["mj_qpos"])
        return super()._chain(ctx, poses, hand_qs)


KO = {"containers": "free", "exclude": ("plate", "placemat", "napkin"), "table": False}


def stage(pre, obj, d):
    g = lambda n: E(f"{pre}_{n}", str(d[n]))
    if obj == "knife":
        grasp = D.handle_grasp(obj, float(g("GX")), float(g("ZL")), float(g("W")), int(g("NF")), float(g("TILT")))
    elif obj == "fork":
        grasp = handle_live(obj, float(g("S")), float(g("DZ")), float(g("W")), int(g("NF")), float(g("TILT")))
    else:
        grasp = napkin_width(float(g("XL")), float(g("DZ")), float(g("W")), int(g("NF")), float(g("TILT")), float(g("CY")))
    cls = TrunkGrasp if g("TRUNK") == "4" else TrunkNear if g("TRUNK") == "3" else CarryTrunk if g("TRUNK") == "2" else PP.PinchPickPlace
    ko = dict(KO, exclude=tuple(x for x in g("EX").split(",") if x and x != obj))
    goal = D.goal_pose(json.loads(g("XY")), float(g("YAW")))
    if obj == "fork" and g("ONNAP") == "1":
        def goal(ctx, yaw=float(g("YAW")), dx=float(g("FDX")), dy=float(g("FDY"))):
            pn = np.asarray(ctx.scene.obj("napkin").pos, float)
            return Pose(np.array([pn[0] + dx, pn[1] + dy, MAT_Z]), PP.rz(yaw))
    k = cls("R", obj, grasp, goal, tip=g("TIP") == "1", flip=False,
               keep_out_kw=ko, grip_load=float(g("GL")), pre=float(g("PRE")), open_margin=float(g("OM")),
               apex=float(g("APEX")), T_reach=float(g("TR")), T_carry=float(g("TC")), seek=json.loads(g("SEEK")),
               hover=float(E(f"{pre}_HOV", str(d.get("HOV", 0.03)))), trunk=g("TRUNK") in ("1", "2", "3", "4"), squeeze_max=float(E(f"{pre}_SQ", str(d.get("SQ", 0.02)))))
    k.NEAR, k.LEAN = float(g("NEAR")), float(g("LEAN"))
    if "OS" in d:
        k.OS, k.OSZ = float(g("OS")), float(g("OSZ"))
    k.retreat = float(g("RET"))
    if g("HV") == "1":
        from _lib import finehand as FH
        # HT=1: the trunk goes home too (a dev run: the napkin's lean stayed on and the fork's reach knots started from it)
        return k, FH.JointHome("R", T=float(g("TH")), knots=home_via, trunk=E(f"{pre}_HT", str(d.get("HT", 0))) == "1")
    return k, Home("R", T=float(g("TH")))


def home_via(ctx, vy=-0.06):
    """Home path's via: the wrist straight up to >= table + 0.17 and back over the table's near edge (y -0.06), its
    attitude kept (a dev run: Home from the fork's set-down drove the thumb into the placemat at 330-360 N and flung the
    knife and fork off the table)."""
    from _lib import finehand as FH
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    kin.mj.mj_kinematics(kin.m, kin.d)
    W = kin.wrist("R")
    tz = float(ctx.scene.table_z)
    p = np.array([0.5 * W.p[0] + 0.05, min(float(W.p[1]), vy), max(float(W.p[2]), tz + 0.17)])
    sol = kin.solve("R", Pose(p, W.R), trunk=False, iters=200, restarts=False)
    kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="hm6g_home", via=np.round(p, 3).tolist(), err_mm=round(float(sol.pos_err_m) * 1e3, 1))
    return FH.arm_q(sol, "R")


def lreseat_knots(ctx):
    """The resting left hand is dragged ~6.5 cm / 17 deg over the thigh while the trunk leans (E10 then
    misses it). At the end it is lifted LRZ m (default 4 cm) off the thigh and set back on its start pose: two knots,
    the start wrist pose raised (arm-only IK) and the start (t = 0) arm targets."""
    from hoigenbench.skills.kin import TRUNK
    kin = ctx.kin
    init = ctx.info["init_targets"]
    get = lambda n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]])
    names = [n for n in ctx.info["actuator_names"] if n.startswith("L_") and not PP._is_hand(n)
             and not any(n.endswith(x) for x in ("hip_flex", "hip_abd", "hip_rot", "knee_flex", "ankle_plantar", "ankle_inv", "toe_flex"))]
    kin.sync(ctx.obs["mj_qpos"])
    kin.set_commanded({**{n: get(n) for n in names}, **{n: get(n) for n in TRUNK}})
    kin.mj.mj_kinematics(kin.m, kin.d)
    W0 = kin.wrist("L")
    sol = kin.solve("L", Pose(W0.p + np.array([0.0, 0.0, float(E("LRZ", "0.04"))]), W0.R), trunk=False, iters=200,
                    restarts=True)
    qv = {k: float(v) for k, v in sol.targets.items() if k in names}
    kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="hm6m_lreseat", err_mm=round(float(sol.pos_err_m) * 1e3, 1))
    return [{n: qv.get(n, get(n)) for n in names}, {n: get(n) for n in names}]


def _done(step):
    return lambda ctx: step in getattr(ctx, "done_steps", set()) or bool(ctx.blackboard.get(f"done_{step}"))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        stages = E("STAGES", "knife,napkin,fork,plate").split(",")
        st, prev = [], None
        tab = {"knife": ("K", KNIFE), "napkin": ("N", NAPKIN), "fork": ("F", FORK)}
        for obj in stages:
            if obj not in tab:
                continue
            pre, d = tab[obj]
            pp, home = stage(pre, obj, d)
            st += [Step(f"{pre}_pp", pp, lane="R", after=prev), Step(f"{pre}_home", home, lane="R", after=f"{pre}_pp")]
            prev = f"{pre}_home"
        if "plate" in stages:
            # the plate stage (pull <= 12 cm, overhang grasp, measured-grip carry, contact set-down,
            # un-roll release, home), planned from the LIVE plate pose when its steps start; first step after the last home
            import sps_plate_stage as PS
            pst = [x for x in PS.Policy.build(self, info, ctx).steps if x.name != "log"]
            for x in pst:
                if x.name == "R_pull_reach":
                    x.after = prev
            st += pst
            if E("LRESEAT", "1") == "1":
                from _lib import finehand as FH
                st.append(Step("L_reseat", FH.JointPath("L", lreseat_knots, T=float(E("T_LRS", "1.6")), hold_s=0.2,
                                                        claims=("L_arm", "L_hand"), stiff={"L_arm": 1.0}), lane="L", after="R_rel"))
        return Plan(*st)


from _lib import finehand as FH  # noqa: E402
FH.dump_log_hook(Policy)
