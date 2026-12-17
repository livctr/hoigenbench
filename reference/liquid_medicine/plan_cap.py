"""DEV stage plan: the push-and-turn unscrew alone, the bottle already standing on the table (dev start).
The RIGHT hand wraps the bottle body (wrap at h 55 mm, az 20: wrist right-front, the grip the full plan keeps from the
cabinet to the pour) and HoldOnSupport keeps it still; the LEFT palm pushes and turns the cap (text step 3, rubric C2)."""
import math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from pushturn import PALM_LOC, PalmPushTurn, pre_knots  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Skip, Step  # noqa: E402
from hoigenbench.skills import events as EV  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch  # noqa: E402
from hoigenbench.agents.adl.plans.bottle_pour import _up_frame  # noqa: E402
from hoigenbench.skills.grasp import Hold, WrapGrasp  # noqa: E402
from hoigenbench.skills.reach import Reach  # noqa: E402
from hoigenbench.skills.transport import HoldOnSupport  # noqa: E402
from _lib import finehand as FH, press_turn as PT  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))
R_H, R_AZ = E("LM_RH", "0.055"), E("LM_RAZ", "20")
HEAD = (E("LM_HX", "0.4"), E("LM_HY", "0.92"), 0.0)     # the left hand's distal direction (fingers) on the cap
# stroke recipe (dev run: 390 deg in 12 strokes, 38 deg per stroke, every landing drops the lugs in): lift-off strokes
# of 55 deg (th -27.5..27.5 about HEAD: IK clean -25..30 at the cap spot (-0.03, 0.12)), no seek, unload 6 deg at 5 N
PT_DEF = dict(stiff=1.5, seek_deg=0.0, v_press=0.04, v_free=0.06, omega_deg_s=80.0, lift=0.01, T_back=0.3, T_dwell=0.12,
              T_up=0.18, T_unload=0.2, stroke_deg=55.0, max_strokes=20, timeout_s=60.0, unload_deg=6.0)
# (g1: these timings, 2.35 s per stroke, 390 deg in 12 strokes 9.7 -> 35.1 s, then the tripod pick puts the cap upright on
# the table at CAP_SPOT; dev 15.09, E5, X4 5/5, C2 5/5, C3 4/4 (peak push 18 N))
TRI_H, TRI_AZ = 0.008, E("LM_TAZ", "-105")   # tripod pad height on the cap, thumb azimuth (offline IK clean at -120..-90)
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
CAP_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5})   # drink_water / bottle_backpack lid carry
CAP_SPOT = (E("LM_CSX", "-0.20"), E("LM_CSY", "0.05"))   # the cap's place on the table, left of the bottle


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        top_dz = float(info["constants"]["objects"]["cap"]["cr"]["shell_top_z"])
        done = lambda c: float(c.obs["extra"].get("cap_thread_engaged", 1.0)) < 0.5
        kw = dict(PT_DEF, **{k[3:]: float(v) for k, v in os.environ.items() if k.startswith("PT_")})
        src = ctx.scene.obj("bottle")
        cap = ctx.scene.obj("cap")
        tri = ctx.hands["L"].shape("tripod", radius=cap.radius_at(TRI_H), h=TRI_H)
        wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(0.05), obj=src, thumb="body")
        # palm point offset (L hand frame, m) toward the thenar pad so its side meets the shell's top band (a side
        # contact at r 16.7 mm for the turn's friction torque; the palm alone slips: its torque is mostly torsional)
        pl = PALM_LOC * np.array([-1.0, 1.0, 1.0]) + np.array([E("LM_PLX", "0"), E("LM_PLY", "0"), E("LM_PLZ", "0")])
        pt = PalmPushTurn("L", "cap", top_dz, HEAD, done, reach=False, palm_loc=pl, **kw)
        kn = pre_knots("L", "cap", top_dz, HEAD, stroke_deg=kw.get("stroke_deg", 50.0), th_start_deg=kw.get("th_start_deg"))
        return Plan(
            Step("R_reach", Reach("R", goal=lambda c: wrap.wrist_for(c.scene.obj("bottle"), region=(R_H, R_AZ)), shape=wrap,
                                  size=2 * src.radius_at(0.05), obj="bottle", T=E("LM_RT", "2.0"),
                                  approach_v_max=E("LM_RV", "0.12"), thumb_open_deg=E("LM_RTH", "20")), lane="R"),
            Step("R_grasp", WrapGrasp("R", "bottle", wrap, grip=(E("LM_GRIP", "0") or None)), lane="R", after="R_reach", overlap_s=0.15),
            Step("R_hold", Hold("R", "bottle", wrap, mass_kg=E("LM_HMASS", "0.2")), lane="R_hand", after="R_grasp"),
            (Step("R_hos", HoldOnSupport("R", "bottle", stiff_arm=E("LM_RSTIFF", "1.4")), lane="R", after="R_grasp")
             if os.environ.get("LM_HOS", "1") == "1" else
             Step("R_hos", PT.HoldArm("R", stiff=E("LM_RSTIFF", "1.4"), hand=False, timeout_s=None), lane="R", after="R_grasp")),
            Step("L_pre", FH.JointPath("L", kn, 2.0), lane="L", after="R_grasp"),
            Step("L_unscrew", pt, lane="L", after="L_pre", overlap_s=0.1),
            Step("L_reach_cap", Reach("L", goal=lambda c: tri.wrist_for(c.scene.obj("cap"), region=(TRI_H, TRI_AZ)), shape=tri,
                                      size=2 * cap.radius_at(TRI_H), obj="cap", T=1.0), lane="L", after="L_unscrew"),
            Step("L_pinch", TripodPinch("L", "cap", tri, **PINCH_KW), lane="L", after="L_reach_cap"),
            Step("L_cap_off", PinchCarry("L", "cap", goal=lambda c: Pose(np.asarray(c.scene.obj("cap").base, float) + [0, 0, 0.05], _up_frame()),
                                         T=0.6, **CAP_GRIP), lane="L", after="L_pinch"),
            Step("L_cap_place", PinchCarry("L", "cap", goal=lambda c: Pose(np.array([CAP_SPOT[0], CAP_SPOT[1], c.scene.table_z + 0.002]), _up_frame()),
                                           T=1.0, lower_to_contact=True, **CAP_GRIP), lane="L", after="L_cap_off", on_fail=Skip()),
            Step("L_cap_settle", PinchHold("L", "cap", tri, grip_mode="depth"), lane="L", after="L_cap_place",
                 until=EV.held_for(EV.stationary("cap"), 0.3)),
            Step("L_cap_release", PinchRelease("L", "cap", tri), lane="L", after="L_cap_settle"),
            Step("L_home", FH.JointHome("L"), lane="L", after="L_cap_release"))
