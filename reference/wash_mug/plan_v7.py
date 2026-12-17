"""DEV reference plan for wash_mug (ADL-012, seated at the roll-under sink) (2026-11-24).

A scripted policy on the public skill library + _lib helpers (leverlift, press_turn, pickplace). Reads only info / obs
and ctx.kin; every pose comes from scene constants and IK.

    python reference/run_ref.py wash_mug \
        reference/wash_mug/plan.py <out>

Stages (WM_STAGES, comma list, dev knob; default = all that work):
  on    right hand lifts the faucet lever from below (leverlift, kettle_fill's lever lift mirrored to the right hand)
  wet   right hand pinches the sponge out of its caddy, holds it under the stream, stands it back
  cap   right index lifts the soap bottle's flip cap by its tab and presses it shut again (DEV)
  off   right hand pushes the lever down from above
  mug / mug2 (opt-in): L rim pinch basin -> upright on the rack tray / tray wrap -> turn -> rack. mug2 does NOT
        hold yet (grasp registers, slips on the lift)
  home  hands back to the lap
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))   # dev copy lives outside reference
from _lib import leverlift as LL  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Skip, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

_f = lambda k, d: float(os.environ.get(k, d))                                          # noqa: E731
WAIT2_ON = os.environ.get("WM_WAIT2_ON", "L_home")   # the step R_wait2 waits for (L_home = after the rack)
STAGES = os.environ.get("WM_STAGES", "on,wet,scrub,cap,off,home,mug,mug2").split(",")   # + soap (WM_SOAP) between cap open (early, scrub window) and cap close   # + mug, mug2 (X5). + wet, scrub (official 47.07, X4 lost). Scrub chain default, X4 back via one off-phase trunk (OFF_TQ). Old default: on,cap,off,home,mug,mug2 (34.67)
SCRUB = "scrub" in STAGES and "wet" in STAGES and ("mug2" in STAGES or "laydev" in STAGES)   # (laydev: dev rig, R chain alone)
EARLY = bool(int(os.environ.get("WM_EARLY", "0")))   # soap BEFORE the scrub: R leans the wet sponge on the caddy's near wall, cap open, squeeze, cap close, re-pick
STAND = bool(int(os.environ.get("WM_STAND", "0")))   # (scene v5, 34 mm slot): with EARLY, R stands the wet sponge back in the caddy (the wet stage's own place) and re-picks it from above; no R_lay
PAR = bool(int(os.environ.get("WM_PAR", "0")))   # parallel order: L_mug1 while R holds the wet sponge; then L wrap / lift / scrub-hold beside R's lay / cap / soap / re-pick on ONE trunk (the wet lean); rinse; R set-down + cap close beside L's rack chain
PAR_LAY1 = bool(int(os.environ.get("WM_PAR_LAY1", "0")))   # UNTESTED: with PAR, R lays the sponge BEFORE L_mug1 (same paper total)
RINSE = eval(os.environ.get("WM_RINSE", "{'p': (0.05, 0.262, 0.80), 'T': 1.6, 'hold': 2.4}"))   # mug origin (world) under the stream (outlet axis (0.08, 0.285), E6 radius 4 cm), carry s, hold s
_TRK = ("Spine1", "Spine2", "Chest")
_nt = lambda fn: (lambda c: [{n: v for n, v in q.items() if n.split("_")[0] not in _TRK} for q in fn(c)])   # noqa: E731  knots without the trunk joints
LAY = eval(os.environ.get("WM_LAY", "{'x': 0.37, 'd': 0.019, 'lean': 25, 'dz': 0.002, 'T': (2.0, 0.8, 0.6), 'ret': (0.0, 0.0, 0.07), 'T_reach': 1.6}"))
R, L = "R", "L"
LEVER_R = _f("WM_LEVER_R", "0.115")   # m from the pivot: 15 mm from the lever's free end (kettle_fill's value)
Q_ON = math.radians(_f("WM_QON", "21"))     # lift end (range 25 deg; E2 needs 15)
Q_OFF = math.radians(0.6)                   # pushed down below this (X4 needs <= 3 deg)
LEV_PARTS = ("faucet", "faucet_lever")
HOME_T = 1.8
TAKEOFF = eval(os.environ.get("WM_TAKEOFF", "{'T': 0.6, 'abd': 0.4}"))   # JointTakeoff keywords; None = off
HOME_JH = bool(int(_f("WM_HOME_JH", "1")))
UP_RKW = eval(os.environ.get("WM_UP_RKW", "{}"))   # extra Reach keywords for the lever-up reach
# v4: the push search has no spout keep-out; its best pose (point, yaw 160) put the hand 21-23 mm INTO the spout
# (plan-time FK; 29 N, reach failed). Pads at yaw 140: IK 1.6 / 2.1 mm, spout clearance 17 / 72 mm.
DN_MODES = tuple(os.environ.get("WM_DN_MODES", "pads").split(","))
DN_YAWS = eval(os.environ.get("WM_DN_YAWS", "(150,)"))
DN_TILTS = eval(os.environ.get("WM_DN_TILTS", "((0.0, 20.0),)"))   # with all 5 tilts the rank chose (-20, 0) after the cap, whose path ran the forearm into the nozzle (129 N)
DN_REL = eval(os.environ.get("WM_DN_REL", "{'drop': 0.015, 'back': 0.03, 'back_dir': (1.0, 0.0, 0.0)}"))   # the ring tip wraps under the bar's right flank: release right, then up (straight up lifted the lever 2-14 deg and never released)
DN_S = _f("WM_DN_S", "0.085")         # push radius (pads 32 / 68 mm clear of the spout at start / end; 0.115 = 17 mm, its paths all hit the nozzle)
DN_AX = _f("WM_DN_AX", "0.012")        # push point this far left of the bar's centreline (along the hinge axis; the hand away from the nozzle)
DN_CH = os.environ.get("WM_DN_CH", "trim")   # JointPathReach chest="trim" + start_pairs="delta" (the default chest hull flags every raised-arm path)
DN_TRUNK = bool(int(_f("WM_DN_TRUNK", "0")))       # the push plan without trunk joints (JointPathReach drives the arm only)
DN_JP = bool(int(_f("WM_DN_JP", "1")))
DN_T = _f("WM_DN_T", "2.0")
DN_VIAS = eval(os.environ.get("WM_DN_VIAS", "((0.0, -0.04, 0.10), (0.0, -0.05, 0.08), (-0.02, -0.06, 0.08))"))   # the first is clean (4 mm margin) from the post-lift state
DN_PRE = eval(os.environ.get("WM_DN_PRE", "(-0.04, -0.02, 0.05)"))   # r_off3: with DN_AX 0.012 no hand-spout contact (pre -0.02,-0.04,0.04: 23.6 N on the nozzle)
SP = "sponge"
GD = _f("WM_GD", "0.010")             # m: the pinch centre this far below the standing sponge's top edge
WET_T = _f("WM_WET_T", "5.0")         # s: the there-and-back carry; its turning point is under the outlet
WET_HOVER = _f("WM_WET_HOVER", "0.07")  # m: carry height above the caddy pose (sponge centre 6 cm below the outlet)
WET_LEAN = _f("WM_WET_LEAN", "10")    # deg: seated lean held for the sponge chain (feasibility: under-stream is class B)
NF = int(_f("WM_NF", "1"))
GX = _f("WM_GX", "0.0")                # m: v4 pinch centre from the middle of the length along world x (right of centre: the hand stays right of the stream)
TIP = bool(int(_f("WM_TIP", "1")))    # thumb - index tip pinch, the other fingers tucked (extended ring / little fingers land on the caddy: 150 N)
TILT = math.radians(_f("WM_TILT", "0"))  # v4: the approach tilted this far from vertical toward +x (plan-time probe rows)
MID_OFF = eval(os.environ.get("WM_MID_OFF", "(0.035, 0.0)"))   # m: the sponge centre from the outlet axis (E3: <= 4 cm; v4: the stream lands 3 cm left of the centre, clear of the hand)
KW = eval(os.environ.get("WM_KW", "{}"))
WET_YAW = _f("WM_WET_YAW", "0")       # deg: under the stream the hand turned about the vertical (v3: 35, fingers forward-left)
WET_LIFT = _f("WM_WET_LIFT", "0.06")  # m: the sponge rises this far out of the caddy before it moves sideways
WET_DWELL = _f("WM_WET_DWELL", "1.25") # s under the stream (E3: 1 s); 1.4 -> 1.25 (offsets UP_TRAMP's +0.15 s on R_lift)
WET_TS = eval(os.environ.get("WM_WET_TS", "(0.8, 1.7, 1.9)"))   # s: lift, lift -> stream, stream -> over the caddy
WET_REACH = _f("WM_WET_REACH", "2.4")
WET_GRIP = _f("WM_WET_GRIP", "80")    # x weight (6.2 g): ~4.9 N summed pad force
WET_SEEK = eval(os.environ.get("WM_WET_SEEK", "{'stop': 0.035, 'v': 0.05}"))
WET_TH = eval(os.environ.get("WM_WET_TH", "{\"fix\": False}"))   # extra trunk_hold keys (the place re-solve about the measured trunk was 20 mm off)
WET_VDN = _f("WM_WET_VDN", "0.035")   # m/s set-down descent (time for the bottom-edge fixes)
WET_UZ = _f("WM_WET_UZ", "0.04")      # m: the sponge centre under the stream above its caddy height (at 0.07 the hand touched the nozzle)
WET_CVIA = eval(os.environ.get("WM_WET_CVIA", "(0.25, 0.16)"))          # (x, y) world: the sponge centre's carry knot in front of the soap bottle
WET_VIA = eval(os.environ.get("WM_WET_VIA", "((-0.26, -0.01, 0.054), (-0.11, -0.10, 0.174))"))   # wrist vias relative to the grasp centre (m): back from the lever, then in front of the soap bottle (a dev run knocked it over)


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _mj(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


# (fault b): the lever-up reach's trunk on ONE minimum-jerk ramp from the reach's start to the lean the earlier per-tick IK
# reached at the arrival (it came in 0.25 s late in the reach: Spine1_flex 60.5 deg/s); the Reach's per-tick IK then solves
# the arm only, on that ramp, so the wrist's world path is the Reach's own. None = off (the per-tick trunk IK).
UP_TRAMP = eval(os.environ.get("WM_UP_TRAMP", "{'T': 1.75, 'q': {'Spine1_flex': 28.0, 'Spine1_lat': -0.6, 'Spine1_rot': 0.6, 'Spine2_flex': 8.2, 'Spine2_lat': -0.5, 'Spine2_rot': 3.2, 'Chest_flex': 2.5, 'Chest_lat': 0.0, 'Chest_rot': 9.1}}"))   # on (the ramp; Spine1 60.5 -> 23 deg/s)   # e.g. {'T': 1.7, 'q': {trunk joint: deg}}


def ramp_trunk(skill, side, q_end_deg, T, name="up_tramp"):
    """Wrap a driver skill (library Reach): after its start the arm driver solves the arm only and the trunk follows a
    min-jerk ramp commanded -> q_end_deg in T s (written before and after every tick, the driver's targets kept equal)."""
    from hoigenbench.skills.reach import ArmDriver, write
    st0, sp0, box = skill.start, skill.step, {}

    def apply(ctx, drv):
        u = min(1.0, max(0.0, (ctx.t - box["t0"]) / T))
        q = {n: box["q0"][n] + _mj(u) * (box["q1"][n] - box["q0"][n]) for n in box["q1"]}
        write(ctx, q)
        if getattr(drv, "targets", None):
            for n, v in q.items():
                if n in drv.targets:
                    drv.targets[n] = v

    def start(ctx):
        r = st0(ctx)
        drv = ArmDriver.of(ctx, side)
        drv.trunk = False
        box["t0"] = ctx.t
        box["q1"] = {n: math.radians(v) for n, v in q_end_deg.items() if n in ctx.cmd.index}
        box["q0"] = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in box["q1"]}
        ctx.mark(skill=name, event="start", T=T, q0_deg={n: round(math.degrees(v), 1) for n, v in box["q0"].items()})
        apply(ctx, drv)
        return r

    def step(ctx):
        drv = ArmDriver.of(ctx, side)
        apply(ctx, drv)
        r = sp0(ctx)
        apply(ctx, drv)
        return r
    skill.start, skill.step = start, step
    return skill


def hold_arm(side, until):
    """Keep the side's arm at its commanded posture (claims the arm, re-writes the targets) until `until(ctx)`.
    Why: a Wait leaves the arm unclaimed and the other arm's trunk-held PinchPickPlace then drives it back to its
    idle posture (the hovering L hand was thrown onto the counter in 0.1 s, 190 N)."""
    from hoigenbench.skills.context import Skill, Status
    from hoigenbench.skills.reach import commanded, write

    class _Hold(Skill):
        name = "hold_arm"
        claims = (f"{side}_arm",)
        timeout_s = 1e6

        def start(self, ctx):
            self.q = commanded(ctx, _arm_names(ctx, side))

        def step(self, ctx):
            write(ctx, self.q)
            return Status.DONE if until(ctx) else Status.RUNNING
    return _Hold()


def make_wet(PP, repick=False):
    from hoigenbench.skills.context import Status
    class WetPP(PP.PinchPickPlace):
        """PinchPickPlace for pick spot = place spot (plan-local): the carry is grasp -> lift (straight up out of
        the caddy) -> under the stream (hand turned WET_YAW about the vertical through the pinch, dwell) -> hover over
        the caddy; one overlapped min-jerk spline, arm-only knots about the held trunk."""

        def start(self, ctx):
            super().start(ctx)
            V0 = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
            self._slot, self._bot0 = V0.mean(0)[:2], float(V0[:, 2].min())       # the standing sponge's slot centre / bottom
            Wg, c = self.poses[1], np.asarray(self.g_sel["c"], float)
            up = np.array([0.0, 0.0, 1.0])
            Wl = Pose(Wg.p + WET_LIFT * up, Wg.R)
            Rz = _rz(WET_YAW)
            sc = sponge_frame(ctx)[0]                                   # the sponge's centre goes under the stream, not the pinch
            cu = np.array([*under_outlet(ctx), sc[2] + WET_UZ]) - Rz @ (sc - c)
            Wu = Pose(cu + Rz @ (Wg.p - c), Rz @ Wg.R)
            sl, ql = self._arm_solve(ctx, Wl, self.q_grip, self.names, base=self.qs[1])
            su, qu = self._arm_solve(ctx, Wu, self.q_grip, self.names, base=ql, restart=True)
            qv = None
            if WET_CVIA is not None:
                # the carry's straight blend ran the index into the soap bottle (it stands between the caddy and the
                # stream): one knot in front of it, used both ways (the sponge centre at WET_CVIA, carry height, no yaw)
                cv = np.array([WET_CVIA[0], WET_CVIA[1], sc[2] + WET_UZ])
                Wv = Pose(Wl.p + (cv - (sc + WET_LIFT * up)), Wl.R)
                sv, qv = self._arm_solve(ctx, Wv, self.q_grip, self.names, base=ql)
                ctx.mark(skill=self.name, event="wet_via", p=np.round(Wv.p, 3).tolist(), err_mm=round(float(sv.pos_err_m) * 1e3, 1))
            if repick:   # the carry ends at the same via with the hand turned back to the hanging hold (fingers down, thumb on the near face)
                a_ = np.asarray(self.g_sel["a"], float)
                Rr = _rot([1.0, 0.0, 0.0], -(math.pi / 2 - math.atan2(-a_[2], a_[1])))
                pv = np.array([WET_CVIA[0], WET_CVIA[1], 0.744 + 0.072 - GD + WET_UZ])
                if LAY.get("pron") is not None:   # thumb-on-top pick: pronate about the finger line (thumb up -> left; the slab on edge, faces +-x, fingers forward)
                    Rr = _rot(a_ / np.linalg.norm(a_), -math.radians(LAY["pron"]))
                    pv = np.asarray(LAY.get("pv", (0.25, 0.10, 0.85)), float)
                Wv = Pose(pv + Rr @ (Wg.p - c), Rr @ Wg.R)
                sv, qv = self._arm_solve(ctx, Wv, self.q_grip, self.names, base=ql, restart=True)
                ctx.mark(skill=self.name, event="repick_via", p=np.round(Wv.p, 3).tolist(), err_mm=round(float(sv.pos_err_m) * 1e3, 1), lift_mm=round(float(sl.pos_err_m) * 1e3, 1))
            self._wet = (ql, qu, qv)
            ctx.mark(skill=self.name, event="wet_plan", lift_mm=round(float(sl.pos_err_m) * 1e3, 1), under_mm=round(float(su.pos_err_m) * 1e3, 1),
                     pre=np.round(self.poses[0].p, 3).tolist(), grasp=np.round(Wg.p, 3).tolist(), under=np.round(Wu.p, 3).tolist(), c=np.round(c, 3).tolist())

        def step(self, ctx):
            if SCRUB and not (STAND and EARLY and not repick) and self.phase == "carry" and ctx.t - self.t0 >= self.Tc:      # wet done, the sponge stays in the pinch (RScrub next)
                ctx.mark(skill=self.name, event="wet_keep", F=round(self._F(ctx), 2))
                return Status.DONE
            # v4 set-down servo: the held sponge drapes (its bottom edge hangs 8-14 mm off the pinch in y), so the
            # library servo's corner-node error put it on the caddy's wall top. Re-aim the goal so the MEASURED bottom
            # edge's centre goes over the slot centre (the library servo then shifts hover + down by that error).
            if self.phase == "carry" and ctx.t - self.t0 >= self.Tc and not getattr(self, "_gfix", False) and self.servo:
                self._gfix = True
                V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
                bot = V[[(ix * 5 + 0) * 3 + iz for ix in range(7) for iz in range(3)]].mean(0)
                tgt = np.array([*self._slot, self._bot0 + 0.003])
                self.G = Pose(np.asarray(ctx.scene.obj(SP).pos, float) + (tgt - bot), self.G.R)   # the frame node is not verts[0]
                ctx.mark(skill=self.name, event="bottom_servo", bot=np.round(bot, 3).tolist(), tgt=np.round(tgt, 3).tolist())
                self._E = (np.asarray(self.G.p, float) + np.array([0, 0, self.hover])) - np.asarray(ctx.scene.obj(SP).pos, float)
                self._dn = {"n": 0, "t": ctx.t + 0.2}
            elif self.phase == "down" and getattr(self, "_dn", None) is not None and self.servo:
                # the arm followed ~half of the servo's shift and the draped edge still met the far wall: re-measure the
                # bottom edge while it is above the walls and blend the hover / down knots onto the remaining error (<= 3x)
                V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
                bot = V[[(ix * 5 + 0) * 3 + iz for ix in range(7) for iz in range(3)]].mean(0)
                D = self._dn
                if "b" in D:
                    u = min(1.0, (ctx.t - D["tb"]) / 0.25)
                    self.q_hov2 = {n: D["a0"][n] + u * (D["a1"][n] - D["a0"][n]) for n in self.names}
                    self.q_down = {n: D["b0"][n] + u * (D["b1"][n] - D["b0"][n]) for n in self.names}
                    if u >= 1.0:
                        D.pop("b")
                elif D["n"] < 6 and ctx.t >= D["t"] and bot[2] > self._bot0 + 0.025:
                    e = np.array([*(self._slot - bot[:2]), 0.0])
                    if np.linalg.norm(e) > 0.002:
                        self._E = self._E + e
                        Wh, Wd = self.poses[3], self.poses[4]
                        c2, _, _ = self._chain(ctx, [Pose(Wh.p + self._E, Wh.R), Pose(Wd.p + self._E, Wd.R)], [self.q_grip, self.q_grip])
                        D.update(a0=dict(self.q_hov2), b0=dict(self.q_down), a1=c2[0], b1=c2[1], b=1, tb=ctx.t)
                        ctx.mark(skill=self.name, event="bottom_fix", n=D["n"], e_mm=np.round(e * 1e3, 1).tolist(), bz=round(float(bot[2]), 3))
                    D["n"] += 1
                    D["t"] = ctx.t + 0.2
                # lowering past the light touch (support ignored) did NOT get the flared edge (26 mm, slot 20 mm) in:
                # the sponge buckled on the wall top. The return to the caddy works only when the edge hangs <= 20 mm.
            return super().step(ctx)

        def _spline(self, knots, timing):
            if len(knots) == 3 and knots[0] is self.qs[1] and getattr(self, "_wet", None):
                ql, qu, qv = self._wet
                a, b, d = WET_TS
                t1 = 0.6 * a
                if repick:                              # grasp -> lift -> the carry via (the scrub follows)
                    f = super()._spline([knots[0], ql, qv], [(0.0, a), (t1, 0.55 * b)])
                elif qv is None:
                    t2 = t1 + b + WET_DWELL
                    f = super()._spline([knots[0], ql, qu, knots[2]], [(0.0, a), (t1, b), (t2, d)])
                else:                                   # lift -> via -> under (dwell) -> via -> hover, overlapped halves
                    bv, bu = 0.55 * b, 0.6 * b
                    tu = t1 + 0.6 * bv
                    t2 = tu + bu + WET_DWELL
                    dv, dh = 0.5 * d, 0.6 * d
                    if SCRUB and not (STAND and EARLY):                           # the carry ends at the via (the scrub follows), not over the caddy
                        f = super()._spline([knots[0], ql, qv, qu, qv], [(0.0, a), (t1, bv), (tu, bu), (t2, dv)])
                    else:
                        f = super()._spline([knots[0], ql, qv, qu, qv, knots[2]], [(0.0, a), (t1, bv), (tu, bu), (t2, dv), (t2 + 0.6 * dv, dh)])
                self.Tc = f.T
                return f
            return super()._spline(knots, timing)
    return WetPP


def sp_grasp2(ctx):
    """The sponge leaning on the caddy wall: pinch from above across world y at its TOP edge (GD down its plane)."""
    V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
    top = V[[(ix * 5 + 4) * 3 + iz for ix in range(7) for iz in range(3)]].mean(0)
    bot = V[[(ix * 5 + 0) * 3 + iz for ix in range(7) for iz in range(3)]].mean(0)
    s_ = (bot - top) / np.linalg.norm(bot - top)
    th = float(ctx.info["constants"]["objects"][SP]["size"][2]) / max(abs(float(s_[2])), 0.7) + 0.002
    ctx.mark(skill="sp_grasp2", event="pose", top=np.round(top, 3).tolist(), bot=np.round(bot, 3).tolist(), lean_deg=round(math.degrees(math.acos(min(1.0, abs(float(s_[2]))))), 1))
    return {"c": top + GD * s_ + np.array([GX, 0.0, 0.0]), "u": np.array([0.0, 1.0, 0.0]), "a": np.array([0.0, 0.0, -1.0]), "w": th, "fingers": NF}


def sp_grasp3(ctx):
    """The sponge lying as a bridge across the caddy walls: edge pinch on its NEAR overhang, thumb under, index on
    top, the fingers pointing forward and LAY['tilt'] deg down (the wrist above the counter), RP_GD in from the edge."""
    V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
    edge = lambda iy: V[[(ix * 5 + iy) * 3 + iz for ix in range(7) for iz in range(3)]].mean(0)   # noqa: E731
    en, ef = sorted((edge(0), edge(4)), key=lambda e: e[1])
    s_ = (ef - en) / np.linalg.norm(ef - en)
    n = np.array([0.0, -s_[2], s_[1]]); n /= np.linalg.norm(n)                     # the slab's upward normal (y-z plane)
    tau = math.radians(LAY.get("tilt", 30.0))
    a, u = math.cos(tau) * s_ - math.sin(tau) * n, math.sin(tau) * s_ + math.cos(tau) * n
    th = float(ctx.info["constants"]["objects"][SP]["size"][2]) / math.cos(tau) + 0.002
    ctx.mark(skill="sp_grasp3", event="pose", near=np.round(en, 3).tolist(), far=np.round(ef, 3).tolist(), zmin=round(float(V[:, 2].min()), 3))
    if LAY.get("top"):                                                             # thumb ON TOP, index under the overhang (the wrist above the pads)
        u = -u
    return {"c": en + LAY.get("gd", 0.012) * s_ + np.array([LAY.get("gx", 0.0), 0.0, 0.0]), "u": u, "a": a, "w": th, "fingers": NF}


def make_rlay():
    from hoigenbench.skills.context import Skill, Status
    from hoigenbench.skills.reach import commanded, write

    class RLay(Skill):
        """The right hand stands the pinched (hanging) sponge on its bottom edge on the counter LAY['d'] in front of the
        caddy's near wall, tips its top LAY['dy'] back onto the wall top (it leans there), opens and backs up along the lean.
        Targets from the MEASURED bottom edge and wrist; arm knots by IK about the cached wet lean."""
        name = "r_lay"
        claims = ("R_arm", "R_hand", "trunk")

        def start(self, ctx):
            k = ctx.kin
            legs = ("hip", "knee", "ankle", "toe", "foot")
            fing = ("thumb", "index", "middle", "ring", "pinky", "little", "finger")
            self.names = [n for n in _arm_names(ctx, R) if not any(x in n for x in legs)] + list(_MG["tqw"])
            self.hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.kin.actuator_names if n.startswith("R_") and any(h in n for h in fing)}
            yw = float(ctx.info["constants"]["objects"]["caddy"]["regions"]["slot"]["box_world"][0][1]) - 0.005   # near wall's outer face
            self.foot = np.array([LAY["x"], yw - LAY["d"], 0.74 + 0.003])
            self.Q, self.T, self.i, self.t0 = [commanded(ctx, self.names)], [LAY["T"][0]], 0, ctx.t
            self._knots(ctx, [self.foot + np.array([0, 0, 0.05])], top=True)
            self.h0 = dict(self.hq)
            self.h1 = {n: (0.0 if ("flex" in n or "curl" in n) else v) for n, v in self.hq.items()}

        def _knots(self, ctx, cs, top=False):
            """Arm knots putting the sponge's bottom edge centre at cs (top=True: its top edge 72 mm above cs: the swinging
            bottom edge is no reference during the carry); offsets from the MEASURED wrist and edge."""
            k = ctx.kin
            V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
            edge = lambda iy: V[[(ix * 5 + iy) * 3 + iz for ix in range(7) for iz in range(3)]].mean(0)   # noqa: E731
            ref = edge(4) - np.array([0, 0, 0.072]) if top else edge(0)
            k.sync(ctx.obs["mj_qpos"]); k._fk()
            Wr = k.wrist(R)
            d0, R0, E = np.asarray(Wr.p, float) - ref, np.asarray(Wr.R, float), []
            for c in cs:
                if isinstance(c, tuple):                                           # ("top", p): the TOP edge centre at p
                    c = c[1] - edge(4) + ref
                e, q = _mg_solve(ctx, R, Pose(c + d0, R0), self.hq, _MG["tqw"], seed=self.Q[-1])
                self.Q.append({n: q[n] for n in self.names}); E.append(round(e, 1))
            ctx.mark(skill=self.name, event="plan", err_mm=E, d0=np.round(d0, 3).tolist(), foot=np.round(self.foot, 3).tolist(), ref=np.round(ref, 3).tolist())

        def step(self, ctx):
            t, i = ctx.t, self.i
            if i == 3 and t - self.t0 < 0.45:                                      # open first (0.4 s), then back up
                v = _mj(min(1.0, (t - self.t0) / 0.4))
                write(ctx, self.Q[3]); write(ctx, {n: self.h0[n] + v * (self.h1[n] - self.h0[n]) for n in self.hq})
                ctx.cmd.stiff("R_arm", 1.0); ctx.cmd.stiff("R_hand", 1.0)
                return Status.RUNNING
            u = _mj(min(1.0, (t - self.t0 - (0.45 if i == 3 else 0.0)) / self.T[i]))
            write(ctx, {n: self.Q[i][n] + u * (self.Q[i + 1][n] - self.Q[i][n]) for n in self.names})
            write(ctx, self.h1 if i == 3 else self.hq)
            ctx.cmd.stiff("R_arm", 1.0); ctx.cmd.stiff("R_hand", 1.0)
            if i == 0 and len(self.T) == 1:
                if t - self.t0 < self.T[0] + LAY.get("settle", 0.5):               # the sponge stops swinging over the spot
                    return Status.RUNNING
                f, lean = self.foot, math.radians(LAY["lean"])                    # stand it, tip the top back over the wall, open, slide the open pinch out along the edge (+x)
                tp = f + 0.072 * np.array([0.0, math.sin(lean), math.cos(lean)]) - np.array([0, 0, LAY["dz"]])
                rl = LAY.get("rlean")                                              # deg: back up ALONG the leaning face (neither pad pushes it); None = LAY["ret"]
                rv = np.asarray(LAY["ret"], float) if rl is None else 0.08 * np.array([0.0, math.sin(math.radians(rl)), math.cos(math.radians(rl))])
                self._knots(ctx, [f, ("top", tp), ("top", tp + rv)])
                self.T += list(LAY["T"][1:]) + [0.8]
                self.i, self.t0 = 1, t
                return Status.RUNNING
            if u >= 1.0:
                self.i, self.t0 = i + 1, t
                if self.i >= len(self.T):
                    return Status.DONE
            return Status.RUNNING
    return RLay


def make_rscrub():
    from hoigenbench.skills.context import Skill, Status
    from hoigenbench.skills.reach import commanded, write

    class RScrub(Skill):
        """The right hand rubs the pinched sponge's face on the held mug's outer wall (sponge-centre targets from the
        MEASURED mug pose and the measured wrist-to-sponge offset; strokes along the wall's horizontal tangent, the face
        SC_PRESS inside the wall), then lowers the sponge onto the counter at SP_DOWN, opens and backs up. Arm knots by IK
        about one cached trunk posture (_MG["tqw"], the one the L scrub-hold knot was solved on); finger targets held."""
        name = "r_scrub"
        claims = ("R_arm", "R_hand", "trunk")

        def start(self, ctx):
            k = ctx.kin
            legs = ("hip", "knee", "ankle", "toe", "foot")
            fing = ("thumb", "index", "middle", "ring", "pinky", "little", "finger")
            self.names = [n for n in _arm_names(ctx, R) if not any(x in n for x in legs)] + list(_MG["tqw"])
            self.hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.kin.actuator_names if n.startswith("R_") and any(h in n for h in fing)}
            V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
            k.sync(ctx.obs["mj_qpos"]); k._fk()
            Wr = k.wrist(R)
            d0, R0 = np.asarray(Wr.p, float) - V.mean(0), np.asarray(Wr.R, float)
            hb = V.mean(0)[2] - V[:, 2].min()                                    # sponge centre above its lowest vertex
            n0 = np.linalg.svd(V - V.mean(0))[2][2]                                  # the sponge's face normal (world), signed toward the face away from the wrist
            n0 = n0 if float(np.dot(n0, np.asarray(Wr.p, float) - V.mean(0))) < 0 else -n0
            o = ctx.scene.obj(MUG)
            pm, Rm = np.asarray(o.pos, float), np.asarray(o.R, float)
            zax = Rm[:, 2]
            q0 = commanded(ctx, self.names)
            Q, T, E, self.ev = [q0], [], [], {}
            def add(c, Rz, dur, tag=None):                                         # Rz: any world rotation of the start hand pose about the sponge centre
                e, q = _mg_solve(ctx, R, Pose(c + Rz @ d0, Rz @ R0), self.hq, _MG["tqw"], seed=Q[-1])
                Q.append({n: q[n] for n in self.names}); T.append(dur); E.append(round(e, 1))
                if tag:
                    self.ev[len(T)] = tag
            if SC_FACES:                                                          # general passes: radial offset r (m from the axis; r < 0.035 = in the mouth),
                for j, fc in enumerate(SC_FACES):                                 # heights z (stroke ends, alternated), tangent half-stroke dx, hand yaw, n strokes
                    az = fc["az"]
                    n = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
                    tg = np.cross(np.array([0.0, 0.0, 1.0]), n)
                    Rz = _rz(fc.get("yaw", az + 90.0))
                    if "roll" in fc:                                                  # spin the sponge in its own plane (about its MEASURED face normal n0) by
                        Rn = _rot(n0, math.radians(fc["roll"]))                        # roll deg, then yaw it so n0 points at the mug axis (face tangent at az); the
                        m_ = Rn @ n0                                                  # wrist stays on the sponge's back side (d0 . n0 < 0)
                        yw = math.degrees(math.atan2(-n[1], -n[0]) - math.atan2(m_[1], m_[0])) + fc.get("dyaw", 0.0)
                        Rz = _rz(yw) @ Rn
                    cf = lambda zz, r=fc["r"]: pm + zax * zz + n * r                  # noqa: E731
                    zs, dx, bias = fc["z"], fc.get("dx", 0.0), fc.get("bias", 0.0)
                    up = fc.get("up", 0.03)
                    t_app = SC_TS["app"] if j == 0 else SC_TS["out"]
                    for vv in fc.get("via", ()):                                      # way points (sponge centre at world az, r, mug-frame z) taken out of
                        nv = np.array([math.cos(math.radians(vv["az"])), math.sin(math.radians(vv["az"])), 0.0])   # the approach time (same total)
                        add(pm + zax * vv["z"] + nv * vv["r"], Rz, vv["t"]); t_app -= vv["t"]
                    add(cf(zs[0]) + n * fc.get("out", 0.05) + np.array([0, 0, up]), Rz, t_app)
                    add(cf(zs[0]) + tg * (bias - dx), Rz, fc.get("t_in", SC_TS["in"]))
                    for i in range(fc.get("n", SC_N)):
                        add(cf(zs[(i + 1) % len(zs)]) + tg * (bias + dx * (1 if i % 2 == 0 else -1)), Rz, fc.get("t_st", SC_TS["st"]))
                    add(cf(zs[0]) + n * fc.get("out", 0.05) + np.array([0, 0, up + 0.01]), Rz, SC_TS["out"], tag="scrub_done" if j == len(SC_FACES) - 1 else None)
            for j, az in enumerate(() if SC_FACES else SC_AZ):
                n = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
                tg = np.cross(np.array([0.0, 0.0, 1.0]), n)
                Rz = _rz(SC_YAW.get(az, az + 90.0))                                # the face stays tangent at az (yaw 0 at the front, az -90)
                cf = lambda zz: pm + zax * zz + n * (MUG_R + 0.007 - SC_PRESS)  # noqa: E731
                z0 = SC_Z[0]
                add(cf(z0) + n * 0.05 + np.array([0, 0, 0.03]), Rz, SC_TS["app"] if j == 0 else SC_TS["out"])
                add(cf(z0) + tg * (SC_BIAS - SC_DX), Rz, SC_TS["in"])
                for i in range(SC_N):
                    add(cf(SC_Z[(i + 1) % len(SC_Z)]) + tg * (SC_BIAS + SC_DX * (1 if i % 2 == 0 else -1)), Rz, SC_TS["st"])
                add(cf(z0) + n * 0.05 + np.array([0, 0, 0.04]), Rz, SC_TS["out"], tag="scrub_done" if j == len(SC_AZ) - 1 else "face_done")   # (in a dev run L left for the rinse after the FIRST face: flag set per face)
            c_dn = np.array([SP_DOWN[0], SP_DOWN[1], 0.74 + hb + 0.004])
            add(c_dn + np.array([0, 0, 0.05]), np.eye(3), SC_TS["home"])
            add(c_dn, np.eye(3), 0.9, tag="open")
            self.n_open = len(T)
            add(c_dn + np.array([0, 0, 0.07]), np.eye(3), 0.8)
            self.Q, self.T, self.i, self.t0 = Q, T, 0, ctx.t
            self.h0 = dict(self.hq)
            self.h1 = {n: (0.0 if ("flex" in n or "curl" in n) else v) for n, v in self.hq.items()}   # opened (flexions 0)
            ctx.mark(skill=self.name, event="plan", err_mm=E, d0=np.round(d0, 3).tolist(), mug=np.round(pm, 3).tolist(), hb=round(hb, 3), n0=np.round(n0, 2).tolist())

        def step(self, ctx):
            t, i = ctx.t, self.i
            u = _mj(min(1.0, (t - self.t0) / self.T[i]))
            write(ctx, {n: self.Q[i][n] + u * (self.Q[i + 1][n] - self.Q[i][n]) for n in self.names})
            ctx.cmd.stiff("R_arm", 1.0)
            if i + 1 > self.n_open:                                              # released: the fingers open over the first 0.4 s of the rise
                v = _mj(min(1.0, (t - self.t0) / 0.4))
                write(ctx, {n: self.h0[n] + v * (self.h1[n] - self.h0[n]) for n in self.hq})
            else:
                write(ctx, self.hq)
            ctx.cmd.stiff("R_hand", 1.0)
            if u >= 1.0:
                self.i, self.t0 = i + 1, t
                if (i + 1) in self.ev:
                    ctx.mark(skill=self.name, event=self.ev[i + 1])
                    if self.ev[i + 1] == "scrub_done":
                        _MG["scrub_done"] = True
                if self.i >= len(self.T):
                    return Status.DONE
            return Status.RUNNING
    return RScrub


# ---- soap flip cap: right index lifts the tab from below-front to CAP_Q, then presses it shut from above ------
CAP_Q = _f("WM_CAP_Q", "72")          # deg commanded (E4 / X6 gate: >= 60; under 90 so a downward press closes it)
CAP_R = _f("WM_CAP_R", "0.033")       # m from the hinge: the pad centre under the tab's outer half (tab edge 34 mm)
CAP_OFF = _f("WM_CAP_OFF", "0.009")   # m: finger radius + half the tab's thickness
CAP_LEAN = _f("WM_CAP_LEAN", "12")    # deg: one fixed seated lean for the cap stage (cap 0.65 m from the shoulder)
CAP_ROLL = _f("WM_CAP_ROLL", "45")    # deg: the palm rolled from palm-down toward thumb-up (the radial side lifts the tab)
CAP_BACK = eval(os.environ.get("WM_CAP_BACK", "(0.03, -0.365, 0.09)"))   # m from the lever's pivot: the fingertip's way point before the lever-down reach
CAP_F = eval(os.environ.get("WM_CAP_F", "(-0.25, 0.95, -0.08)"))   # the index points forward, a little left and down
POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},   # noqa: E731
                   f"{s}_index_mcp_flex": 0.12, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}


_CAPG = {}
CAP_BACK_TQ0 = bool(int(_f("WM_CAP_BACK_TQ0", "1")))
OFF_TQ = eval(os.environ.get("WM_OFF_TQ", "{'Spine1_flex': 26.1, 'Spine1_lat': 0.0, 'Spine1_rot': 0.1, 'Spine2_flex': 5.7, 'Spine2_lat': 0.2, 'Spine2_rot': 1.8, 'Chest_flex': 1.1, 'Chest_lat': 0.1, 'Chest_rot': 7.2}"))   # deg, the trunk a dev run had at R_dn_reach (41.5 s); scrub chain only
CAP_BACK_T = _f("WM_CAP_BACK_T", "1.8")
CAP_RC2 = _f("WM_CAP_RC2", "0.021")      # m from the hinge for the retry close pass (cap disk 28 mm across)
CAP_RETRY = bool(int(_f("WM_CAP_RETRY", "1")))   # a second close pass when the cap is still > CAP_OPEN_DEG after the first (the pad slid off the tab, cap 29 deg)


def cap_closed(c):
    q = math.degrees(float(c.obs["extra"]["soap_q"]))
    return q < 5.0 and f"cap {q:.1f} deg"
CAP_EARLY = bool(int(_f("WM_CAPEARLY", "1")))   # scrub chain: the cap is opened in the scrub window (after a shorter scrub), on the scrub lean
CAP_HOVER = eval(os.environ.get("WM_CAP_HOVER", "(0.0, -0.03, 0.06)"))   # m: wrist move after the early cap open (clear of the open cap while the trunk moves)
CAP_HOVER_T = _f("WM_CAP_HOVER_T", "0.6")
CAP_OVER = _f("WM_CAP_OVER", "4")      # deg: with the soap, the close pad starts this far past the MEASURED cap angle


def cap_hover_knots(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(R)
    hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.kin.actuator_names if n.startswith("R_") and n not in _arm_names(ctx, R)}
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in _arm_names(ctx, R)}
    e, q = _mg_solve(ctx, R, Pose(np.asarray(W.p) + np.asarray(CAP_HOVER, float), np.asarray(W.R)), hq, _MG["tqw"], seed=seed)
    ctx.mark(skill="cap_hover", event="plan", err_mm=round(e, 1))
    return [{**{n: v for n, v in q.items() if n not in _MG["tqw"]}, **hq}]


def make_cap(tq_home, phase, tq_fn=None):
    """TipServo step: phase "open" (via in front of the counter edge -> under the tab -> along the cap's arc to CAP_Q ->
    back off) or "close" (over the tab tip -> down along the arc to 0 -> up). Poses from the soap constants + scene pose."""
    from _lib import finehand as FH, leanreach as LR, palmpress as PM
    from _lib.tipservo import TipServo
    S = {}

    def trunk(c):
        if phase == "open" and "tq0" not in _CAPG:
            _CAPG["tq0"] = LR.trunk_q(c)                               # the trunk the cap stage starts from (post-lift)
            if SCRUB and OFF_TQ:                                       # the scrub chain reaches the cap from another trunk (L chain): back to the earlier lever-down posture
                _CAPG["tq0"] = {k_: math.radians(v) for k_, v in OFF_TQ.items()}
        if tq_fn is not None and phase != "back":                        # the early cap open (scrub window) stays on the scrub lean
            return tq_fn(c)
        if phase == "back" and CAP_BACK_TQ0:
            # back on the cap lean the lever-down plan (arm only) was 63 mm short: return to the post-lift trunk
            return _CAPG.get("tq0") or LR.trunk_q(c)
        if "tq" not in S:
            S["tq"] = LR.posture(c, flex=CAP_LEAN, base=tq_home)     # once: posture() is relative to its base
        return S["tq"]

    def wps(c):
        o, K = c.scene.obj("soap"), c.info["constants"]["objects"]["soap"]
        bp, bR = np.asarray(o.pos, float), np.asarray(o.R, float)
        hl = np.asarray(K["hinge_pos_local"], float)
        hq, k = POINT(R), c.kin
        _, n_loc, _ = PM.heel_local(c, R, hq)
        k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
        W = k.wrist(R)
        tip = np.asarray(W.R, float).T @ (k.fingertips(R)[1] - np.asarray(W.p, float))
        f_loc = FH.unit(np.asarray(W.R, float).T @ (np.asarray(k.fingertips(R)[1], float) - np.asarray(k.body_pose("RightHandIndex3").p, float)))
        k.sync(c.obs["mj_qpos"])
        fw = bR @ FH.unit(CAP_F)
        pw = FH.rot_about(fw, -math.radians(CAP_ROLL)) @ np.array([0.0, 0.0, -1.0])
        Rw = FH.frame(f_loc, fw, n_loc, pw)
        S["pt"] = tip - 0.007 * f_loc
        S["ko"] = FH.keep_outs(c, R, table=True)

        def P(qd, off, r=CAP_R, dy=0.0, dz=0.0):          # world point: on the arc at angle qd, `off` m along the opening tangent
            q = math.radians(qd)
            loc = hl + r * np.array([0.0, -math.cos(q), math.sin(q)]) + off * np.array([0.0, math.sin(q), math.cos(q)]) + np.array([0.0, dy, dz])
            return bp + bR @ loc
        if phase == "open":
            w = [{"p": P(0, 0.0, dy=-0.10, dz=-0.02), "R": Rw, "T": 1.6},
                 {"p": P(0, 0.0, dy=-0.035, dz=-0.02), "R": Rw, "T": 0.8},
                 {"p": P(0, -CAP_OFF - 0.003), "R": Rw, "T": 0.6, "servo": 2},
                 {"p": P(CAP_Q / 3, -CAP_OFF), "R": Rw, "T": 0.4},
                 {"p": P(2 * CAP_Q / 3, -CAP_OFF), "R": Rw, "T": 0.4},
                 {"p": P(CAP_Q, -CAP_OFF + 0.002), "R": Rw, "T": 0.4, "servo": 1},
                 {"p": P(CAP_Q, -CAP_OFF - 0.02), "R": Rw, "T": 0.4}]
        elif phase == "back":
            # straight from the cap to the lever's top the hand ran into the spout (thumb 88 N, reach failed): first back
            # toward the person to a point in front of the basin's far half, in line with the lever
            piv = np.asarray(c.info["constants"]["objects"]["faucet"]["joint"]["pivot_world"], float)
            w = [{"p": piv + np.array(CAP_BACK), "R": Rw, "T": CAP_BACK_T if SCRUB else 1.3}]   # <= ~15 deg/s trunk for the scrub chain's 13 -> 26 deg
        else:
            # lifted straight up, the pad dragged the cap's top back (+y, above the hinge) and re-opened it 0 -> 9.8 deg
            # (hinge friction 0.004 N m): the finger leaves toward the person (-y: that drag closes the cap) before it rises
            rc = CAP_RC2 if phase == "close2" else CAP_R - 0.004                                       # the retry presses on the cap body nearer the hinge (wider than the 12 mm tab)
            top = lambda qd, e=0.0, dy=0.0: P(qd, 0.0, r=rc, dy=dy, dz=CAP_OFF + e)     # noqa: E731  above the tab at angle qd
            qa = CAP_Q
            if SQ_ON:   # after the soap the cap stood at 72.9 deg and the pad path (planned at CAP_Q 72) passed just in front of the tab
                qa = max(CAP_Q, math.degrees(float(c.obs["extra"]["soap_q"])) + (14.0 if EARLY else CAP_OVER))   # the squeeze over the caddy leaves the cap at 90 deg (pad at +4 passed in front of it)
                c.mark(skill="cap_close", event="aim", q_meas=round(math.degrees(float(c.obs["extra"]["soap_q"])), 1), q_aim=round(qa, 1))
            w = [{"p": top(qa, 0.03), "R": Rw, "T": 0.7},
                 {"p": top(qa, 0.004), "R": Rw, "T": 0.4, "servo": 1},
                 {"p": top(qa / 2), "R": Rw, "T": 0.5},
                 {"p": top(10), "R": Rw, "T": 0.4},
                 {"p": top(0, -0.002), "R": Rw, "T": 0.4, "servo": 1},
                 {"p": top(0, -0.001, -0.016), "R": Rw, "T": 0.5},      # up-and-back at once still re-opened it 0.5 -> 3.7 deg: slide off first
                 {"p": top(0, 0.05, -0.035), "R": Rw, "T": 0.6}]
        return w
    return TipServo(R, wps, lambda c: S["pt"], POINT(R), ko=lambda c: S["ko"], name="cap_" + phase, trunk=trunk)


def sponge_frame(ctx):
    """(centre, top z) of the standing sponge from its vertices (a flex has no oriented object frame)."""
    V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
    return V.mean(0), float(V[:, 2].max())


def sp_grasp(ctx):
    """v4 (caddy turned: thickness along world y): pinch from above across the 14 mm thickness (world y), thumb on
    the near face, GX along the length (world x) from its middle, GD below the top edge; the approach tilted TILT about y
    (the hand comes from the upper left, fingers down-right). Plan-time row: tilt 25, IK 2-4 mm, caddy 23 mm."""
    c, top = sponge_frame(ctx)
    th = float(ctx.info["constants"]["objects"][SP]["size"][2]) + 0.002
    return {"c": np.array([c[0] + GX, c[1], top - GD]), "u": np.array([0.0, 1.0, 0.0]), "a": np.array([math.sin(TILT), 0.0, -math.cos(TILT)]),
            "w": th, "fingers": NF}


def sp_back(ctx):
    """Set-down = where it stood (the object frame back at its start, 3 mm up: lowered by the place)."""
    return Pose(np.asarray(ctx.scene.obj(SP).pos, float) + np.array([0.0, 0.0, 0.003]), np.eye(3))


def under_outlet(ctx):
    return np.asarray(ctx.info["constants"]["objects"]["faucet"]["emitter"]["outlet"], float)[:2] + np.array(MID_OFF)


# ---- mug: L rim pinch out of the basin -> upright on the rack tray -> L side wrap (hold for scrub / rinse) ->
# inverted over the tray -> set down, released. Plan-time (probe_wrap / probe_spot): the side wrap in the basin is
# 100-260 mm short (hand cannot get down beside the mug), on the tray 0-1 mm; inverted over the tray 0-5 mm.
MUG = "mug"
MUG_R = 0.040
M_AZP = _f("WM_M_AZP", "100")          # 100 (plan-time sweep at the hover state, M_TPICK trunk: az 120 = pre / grasp knots 16.3 / 11.6 mm short with the arm straight (elbow 3 deg; not a keep-out); az 90-100 = 0.4-2.1 mm, all six knots ok). Was 120: its pick only closed on the mug after the lap-via collision had shoved the pelvis 9 mm   # deg: rim azimuth of the pinch (thumb inside)
M_DEP = _f("WM_M_DEP", "0.015")        # m: pinch centre below the rim
M_SPOT = eval(os.environ.get("WM_M_SPOT", "(-0.295, 0.134, 0.776)"))   # y 0.13 -> 0.134 with az 100 (official at 0.13: 60.35, 8 scrub strokes; at 0.134: 61.10, M6 full). (-0.303, 0.134) gave 11 scrub strokes (M6 full) but the sponge then came to lie elsewhere and the squeeze missed it (official 54.32: E4, X7 lost)   # a dev snapshot spot (lands ~(-0.322, 0.142)); was (-0.33, 0.15): landed 4 cm left, the wrap missed   # upright set-down on the tray (base frame)
M_KW = eval(os.environ.get("WM_M_KW", "{'keep_out_kw': {'cross_body': True, 'trunk': {'chair': True, 'idle': 'relax', 'upper': True}}}"))   # default now (scrub chain: R reach is done before the L pick; L arm-Chest 150 N -> none)   # {'keep_out_kw': {'cross_body': True, 'trunk': {'chair': True, 'idle': 'relax', 'upper': True}}} removes the L arm-chest wedge (126 N -> none) and keeps X5, but the R_reach after it failed (E2 lost): off by default
M_RFIRST = bool(int(os.environ.get("WM_M_RFIRST", "0")))   # R chain first, L mug chain after R_home: the L pinch pick knot 33 mm off, mug missed: off
M_TLEAD = eval(os.environ.get("WM_M_TLEAD", "0"))   # default 0 with the hover (was None)   # 0 (chest rotation 49.8 -> 27 deg/s) moves the mug in the pinch: the tray touch is 5-9 mm out of reach, it lands at y 200-203 and the turn knot misses by 50 mm (X5 lost)   # s, PinchPickPlace trunk_hold["lead"] for the L pick (None = its default: the ramp began ~1.1 s in)
M_PVIA = eval(os.environ.get("WM_M_PVIA", "None"))   # wrist via points (world) for the L pick reach from the lap: up behind the counter's front edge, then over it (the auto via was 60 mm out of reach, the hand dipped and hit the edge, 242 N)
M_PTR = eval(os.environ.get("WM_M_PTR", "1.7"))   # default 1.7 with the hover (was None)     # s, T_reach of the last reach leg (None = the library's)
M_LHOV = eval(os.environ.get("WM_M_LHOV", "{'p': (-0.46, -0.01, 0.88), 't0': 999.0, 'T': 1.8}"))   # v9: hover LEFT-front of the counter mug (from (-0.13, 0.03) the path to the left-side standoff crossed the mug: knocked over)   # default ON (was None = the lap via, 242 N hand-counter hit)   # {'p': wrist point (world), 't0': start time s, 'T': s, ...JointPathReach kw}: the L hand leaves the lap on a planned, collision-checked joint path to a hover over the counter's front edge while R still wets the sponge (arm only, no trunk); the pick then starts above the counter (no via)
M_LTO = eval(os.environ.get("WM_M_LTO", "None"))   # L JointTakeoff before the mug pinch, e.g. {'T': 0.6, 'abd': 0.4} (pick knot 34 mm off, mug missed, arm-chest still 108 N): off


def mug_rim(ctx):
    o = ctx.scene.obj(MUG)
    p0, R0 = np.asarray(o.pos, float), np.asarray(o.R, float)
    d = R0 @ np.array([math.cos(math.radians(M_AZP)), math.sin(math.radians(M_AZP)), 0.0])
    return {"c": p0 + d * 0.0375 + R0 @ np.array([0.0, 0.0, 0.096 - M_DEP]), "u": d, "a": np.array([0.0, 0.0, -1.0]),
            "w": 0.007, "fingers": 2}


M_WH, M_WAZ = _f("WM_M_WH", "0.05"), _f("WM_M_WAZ", "225")   # side wrap on the tray: palm contact height / azimuth (deg)
M_SO = _f("WM_M_SO", "0.07")          # m: wrap approach standoff
M_VIA = eval(os.environ.get("WM_M_VIA", "(0.10, 0.08)"))   # wrap reach via: the wrist this far out along the palm azimuth / up (m 3: from above the mug the hand toppled it)
M_INV = _f("WM_M_INV", "170")          # deg: the turn over the tray (X5: > 150; it lands flat on its rim)
M_PHI = _f("WM_M_PHI", "0")            # deg: azimuth of the horizontal turn axis (0 = world +x: the mouth tilts toward the person)
M_RACK = eval(os.environ.get("WM_M_RACK", "(-0.345, 0.185)"))   # v9: rack 6 cm back (tray front y 0.145); + M_DSH = (-0.345, 0.205). Was (-0.345, 0.20)   # inverted set-down (tray centre)
M_UP = eval(os.environ.get("WM_M_UP", "(0.10, 0.04, 0.006)" if os.environ.get("WM_M_CYL", "1") != "0" else "(0.10, 0.04, 0.006)"))   # lift 5 cm with cylwrap   # lift after the wrap, rim height over the tray before / at the drop   # v9: 5 -> 10 cm (the 3.5 cm-lifted mug hit the rack tray corner on the carry to the scrub, 73 N, and turned 22 deg in the hand)


def _rot(ax, a):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K_ = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * K_ + (1 - math.cos(a)) * K_ @ K_


def mug_inv(dz):
    """Inverted mug base-frame pose over the tray: rim `dz` m above the tray top (base frame on the bottom, now up)."""
    def g(ctx):
        tz = float(ctx.info["constants"]["objects"]["rack"].get("tray_top_z", 0.774)) if False else 0.774
        Rt = _rot([math.cos(math.radians(M_PHI)), math.sin(math.radians(M_PHI)), 0.0], math.radians(M_INV))
        rim = Rt @ np.array([0.0, 0.0, 0.096])
        lo = min((Rt @ np.array([0.04 * math.cos(b), 0.04 * math.sin(b), 0.096]))[2] for b in np.linspace(0, 2 * math.pi, 25))
        return Pose(np.array([M_RACK[0], M_RACK[1], tz + dz - lo]) - np.array([rim[0], rim[1], 0.0]), Rt)
    return g


# the tray wrap on ONE cached trunk lean, arm-only IK, a joint-space spline into a LEVEL straight-in approach along
# the palm normal (plan-time probe: tray >= 22 mm, rails >= 11 mm, IK 0-2 mm at flex 14, H 0.07-0.08); then
# lift / hold / turn / drop as joint splines from the MEASURED wrist-in-mug transform (no free trunk anywhere).
M_DFLEX = _f("WM_M_DFLEX", "0")         # deg of extra forward lean for the turn + drop knots (0 = the M_FLEX lean)
M_FLEX = _f("WM_M_FLEX", "14")          # deg: the cached forward lean for the wrap and the turn
M_WAZW = _f("WM_M_WAZW", "183")         # deg: WORLD azimuth of the palm contact (object az = this - mug yaw)
M_SS = eval(os.environ.get("WM_M_SS", "((0.10, 0.05), (0.06, 0.0), (0.035, 0.0), (0.010, 0.0))"))   # end 10 mm short (thumb base at the mug; 0.0 tips it 5 deg)   # approach knots: (out, up) m
M_PHIS = eval(os.environ.get("WM_M_PHIS", "(0, 30, -30, 60, 90)"))   # turn-axis azimuths tried (deg, world)
M_TURN = eval(os.environ.get("WM_M_TURN", "(60, 120)"))   # intermediate turn angles (deg) before M_INV
M_THQ = eval(os.environ.get("WM_M_THQ", "{'cmc_flex': 10, 'cmc_abd': 50, 'cmc_opp': 10, 'mcp_flex': 0, 'ip_flex': 0}"))   # deg: open, palm-clear approach thumb
M_APP = os.environ.get("WM_M_APP", "radial")   # approach: "c" = the wrap's C-approach direction, "radial" = toward the mug axis
M_CYL = bool(int(os.environ.get("WM_M_CYL", "1")))   # mug2 = _lib/cylwrap by default
M_T = eval(os.environ.get("WM_M_T", "{'path': 2.2, 'lift': 1.2, 'hold': 1.0, 'turn': 2.6, 'ihold': 2.0, 'drop': 0.9}" if M_CYL else "{'path': 1.8, 'lift': 0.9, 'hold': 3.0, 'turn': 2.6, 'drop': 0.9}"))
_MG = {}
# scrub (stage "scrub", with wet + mug2): L holds the mug at SC_POS (base, world), R rubs the held sponge's face on its
# outer wall at world azimuth SC_AZ (strokes along the wall's horizontal tangent), then stands the sponge back
SC_POS = eval(os.environ.get("WM_SC_POS", "(0.03, 0.17, 0.80)"))
SC_AZ = eval(os.environ.get("WM_SC_AZ", "(-90, -55)"))      # deg world: faces of the mug scrubbed (one pass each)
SC_Z = eval(os.environ.get("WM_SC_Z", "(0.085, 0.075)"))      # m: sponge centre height in the mug frame (alternated per stroke)
SC_DX = _f("WM_SC_DX", "0.02")
SC_BIAS = _f("WM_SC_BIAS", "0.015")   # L hand on the sponge 44 % -> 6 % of scrub frames (C1 full), M6 15 strokes                     # m: stroke centre shifted along +tangent (toward the handle side, away from the L hand)                           # m: stroke half-length along the tangent
SC_PRESS = _f("WM_SC_PRESS", "0.003")                    # m: sponge face this far inside the wall
SC_N = int(_f("WM_SC_N", "9"))                           # one-way strokes per face (12 -> 9 at 0.30 s, 13 counted, M6 full; the time went to the early cap open)
SC_TS = eval(os.environ.get("WM_SC_TS", "{'app': 1.4, 'in': 0.6, 'st': 0.30, 'out': 0.8, 'home': 1.8}"))   # was st 0.45, home 2.4
SC_TQ = os.environ.get("WM_SC_TQ", "wet")             # trunk of the scrub hold knot: "wet" = the R chain's cached lean, else the L lean
M_TPICK = eval(os.environ.get("WM_M_TPICK", "{'Spine1_flex': 16.1, 'Spine1_lat': 6.1, 'Spine1_rot': -0.7, 'Spine2_flex': -5.1, 'Spine2_lat': 8.5, 'Spine2_rot': -8.9, 'Chest_flex': 0.6, 'Chest_lat': 4.3, 'Chest_rot': -19.9}"))   # deg: a dev run's L pick trunk (from the official start)
M_TPLACE = eval(os.environ.get("WM_M_TPLACE", "{'Spine1_flex': 15.3, 'Spine1_lat': 6.5, 'Spine1_rot': -0.6, 'Spine2_flex': -6.3, 'Spine2_lat': 9.2, 'Spine2_rot': -7.9, 'Chest_flex': 0.2, 'Chest_lat': 4.7, 'Chest_rot': -14.9}"))
SP_DOWN = eval(os.environ.get("WM_SP_DOWN", "(0.33, 0.07)"))   # (x, y) world: the sponge centre laid on the counter after the scrub
SC_T = eval(os.environ.get("WM_SC_T", "{'sc': 2.0, 'back': 2.0}"))   # s: L carries to / from the scrub pose
SC_FACES = eval(os.environ.get("WM_SC_FACES", "()"))   # () = SC_AZ faces; else ({az, r, z, dx, yaw, n, bias, out, up}, ...) passes (see RScrub)
SC_PSI = _f("WM_SC_PSI", "0")                           # deg, the held mug turned about the vertical for the scrub hold (+ = counter-clockwise from above)
SC_YAW = eval(os.environ.get("WM_SC_YAW", "{}"))       # {az: deg}: the hand turned about the vertical for that face


def _arm_names(ctx, side):
    return [n for n in ctx.kin.actuator_names if n.startswith(side + "_") and not any(h in n for h in ("thumb", "index", "middle", "ring", "pinky", "little", "finger"))]


def _mg_solve(ctx, side, pose, hq, tq, seed=None, restarts=False):
    from _lib import leanreach as LR
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(tq)
    if seed:                                                                     # (PAR): a seed taken from the commanded targets carries the OLD trunk and undid tq (R_lay after L_mug1: hand 27 cm off)
        k.set_commanded({n: v for n, v in seed.items() if n.split("_")[0] not in _TRK} if PAR else seed)
    s = k.solve(side, pose, trunk=False, keep_out=LR.guard(ctx, side, 0.010), hand_q=hq, iters=250, restarts=restarts,
                err="final", w_center=3e-3)
    k.set_commanded(s.targets); k._fk()
    e = 1e3 * float(np.linalg.norm(np.asarray(k.wrist(side).p) - pose.p))
    dR = np.asarray(k.wrist(side).R).T @ np.asarray(pose.R)
    _MG["rot_err"] = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))   # the rotation error too (the scrub hold tilted the mug 18 deg at 4.7 mm)
    q = {**tq, **{n: float(s.targets[n]) for n in _arm_names(ctx, side) if n in s.targets}}
    k.sync(ctx.obs["mj_qpos"])
    return e, q


def _mug_yaw(o):
    R0 = np.asarray(o.R, float)
    return math.degrees(math.atan2(R0[1, 0], R0[0, 0]))


def mug_wrap_knots(mwrap):
    def g(ctx):
        o = ctx.scene.obj(MUG)
        az = M_WAZW - _mug_yaw(o)
        W = mwrap.wrist_for(o, region=(M_WH, az))
        dl = getattr(mwrap, "approach_dir_local", None)
        d = np.asarray(W.R) @ np.asarray(dl, float) if dl is not None else np.array([1.0, 0.0, 0.0])
        if M_APP == "radial":                                                      # straight in toward the mug axis
            d = np.asarray(o.pos, float) - np.asarray(W.p)
        d = np.array([d[0], d[1], 0.0]); d /= np.linalg.norm(d)
        hq = dict(mwrap.at(0.0))
        hq.update({f"L_thumb_{a}": math.radians(v) for a, v in M_THQ.items()})    # the wrap's thumb CMC (80, -25, 2) is 18 mm
        tq = _MG["tq"]                                                             # into the palm: the sim thumb stalls on it (110-120 N)
        best = None
        for _ in range(3):
            e0, q0 = _mg_solve(ctx, L, Pose(np.asarray(W.p) - d * M_SS[-1][0], W.R), hq, tq, restarts=True)
            if best is None or e0 < best[0]:
                best = (e0, q0)
            if e0 < 3.0:
                break
        e0, q = best
        Q, E = [{**q, **hq}], [e0]
        for s, up in reversed(M_SS[:-1]):
            e, q = _mg_solve(ctx, L, Pose(np.asarray(W.p) - d * s + np.array([0.0, 0.0, up]), W.R), hq, tq, seed=q)
            Q.insert(0, {**q, **hq}); E.insert(0, e)
        _MG["wrap"] = {"W": W, "d": d, "err": E}
        ctx.mark(skill="mug_wrap", event="plan", err_mm=[round(x, 1) for x in E], az_obj=round(az, 1), d=np.round(d, 3).tolist())
        return Q
    return g


def mug_carry_knots(phase):
    """Joint knots (arm + trunk) for the held mug: wrist = mug target o (measured wrist-in-mug transform)."""
    def g(ctx):
        k = ctx.kin
        o = ctx.scene.obj(MUG)
        pm, Rm = np.asarray(o.pos, float), np.asarray(o.R, float)
        k.sync(ctx.obs["mj_qpos"]); k._fk()
        Wm = k.wrist(L)
        pl, Rl = Rm.T @ (np.asarray(Wm.p) - pm), Rm.T @ np.asarray(Wm.R)
        if phase == "lift":
            _MG["pl"], _MG["Rl"], _MG["m0"] = pl, Rl, (pm.copy(), Rm.copy())
        hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.kin.actuator_names if n.startswith("L_") and n not in _arm_names(ctx, L)}
        tq = _MG["tq"]
        if SCC is not None and SCC.get("tr") and phase in ("back", "turn", "drop") and SCC.get("one_trunk", True):
            tq = _MG.get("tq_pre", tq)
        if phase in ("turn", "drop") and M_DFLEX:                                   # drop knot 43 mm short on the 14 deg lean (mug fell 29 mm): extra lean for turn + drop
            from _lib import leanreach as LR
            if "tqd" not in _MG:
                _MG["tqd"] = LR.posture(ctx, flex=M_DFLEX, base=_MG["tq"])         # once (relative to its base)
            tq = _MG["tqd"]
        seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in _arm_names(ctx, L)}
        W = lambda P, R_: Pose(P + R_ @ pl, R_ @ Rl)                                     # noqa: E731
        if phase == "lift":
            dz_ = -SCC["dz"] if SCC is not None else M_UP[0]                       # counter scrub = no lift, the wrap presses the mug onto the counter
            e, q = _mg_solve(ctx, L, W(pm + np.array([0.0, 0.0, dz_]), Rm), hq, _MG.get("tq_pre", tq), seed=seed)
            ctx.mark(skill="mug_lift", event="plan", err_mm=round(e, 1))
            return [q]
        if phase in ("sc", "back", "rinse"):                                                 # held for the scrub in front of the body, then back over the tray
            m0p, m0R = _MG["m0"]
            P = (m0p + np.array([0.0, 0.0, -SCC["dz"]]) if SCC is not None else np.asarray(SC_POS, float)) if phase == "sc" else (np.asarray(RINSE["p"], float) if phase == "rinse" else m0p + np.array([0.0, 0.0, M_UP[0]]))
            if phase in ("sc", "rinse") and SC_TQ == "wet":                                     # from the 14 deg L lean the R reach hit the table / faucet
                tq = _MG["tqw"]                                                       # and its trunk dropped the held mug onto the rack: the wet lean
            if phase == "sc" and SCC is not None and SCC.get("tr"):                       # one scrub trunk for both arms (plan-time probe: R wand reach at the counter mug 28.5 mm -> 7.4 with rot 15-20 deg left)
                from _lib import leanreach as LR
                import wand as WN
                fl_, la_, ro_ = SCC["tr"]
                tq = LR.posture(ctx, flex=fl_, lat=la_, rot=ro_, base=WN.ST["tq"])
                WN.ST["tq_scrub"] = tq
            Rg = (m0R if SCC is not None else _rz(SC_PSI) @ m0R) if phase == "sc" else ((_rz(RINSE.get("psi", SC_PSI)) @ m0R) if phase == "rinse" else m0R)
            e, q = _mg_solve(ctx, L, W(P, Rg), hq, tq, seed=seed)
            ctx.mark(skill="mug_" + phase, event="plan", err_mm=round(e, 1), rot_deg=round(_MG.get("rot_err", -1), 1), p=np.round(P, 3).tolist())
            return [q]
        if phase == "turn":
            best = None
            for phi, rs in [(ph, r_) for r_ in (False, True) for ph in (eval(os.environ['WM_TURN_PROBE']) if os.environ.get('WM_TURN_PROBE') else (M_DPHIS or M_PHIS))]:   # dev probe: WM_TURN_PROBE = phis
                Q, E, sd = [], [], (None if rs else seed)
                for j, th in enumerate(tuple(M_TURN) + (M_INV,)):
                    f = (j + 1) / (len(M_TURN) + 1)
                    Rt = _rot([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0], math.radians(th)) @ Rm
                    goal = mug_inv_at(M_UP[1], phi)(ctx)
                    c0, c1 = pm + Rm @ np.array([0, 0, 0.048]), goal.p + goal.R @ np.array([0, 0, 0.048])   # interpolate the mug CENTRE
                    P = c0 + f * (c1 - c0) + np.array([0.0, 0.0, 0.03 * math.sin(math.pi * f)]) - Rt @ np.array([0, 0, 0.048])
                    if j == len(M_TURN):
                        P, Rt = goal.p, goal.R
                    e, q = _mg_solve(ctx, L, W(P, Rt), hq, tq, seed=sd, restarts=(rs and sd is None))
                    Q.append(q); E.append(e); sd = q
                if os.environ.get('WM_TURN_PROBE'):
                    print('TPROBE phi', phi, 'restart', rs, 'err', [round(x, 1) for x in E], flush=True)
                if best is None or max(E) < max(best[1]):
                    best = (Q, E, phi)
                if max(E) < 4.0 and not os.environ.get('WM_TURN_PROBE'):
                    break
            if max(best[1]) > TURN_MAX and TURN_PC:                                   # carry-then-turn: the mug carried UPRIGHT to above the goal, then turned in place (centre fixed, descending to the goal)
                for phi in (eval(os.environ['WM_TURN_PROBE']) if os.environ.get('WM_TURN_PROBE') else (M_DPHIS or M_PHIS)):
                    goal = mug_inv_at(M_UP[1], phi)(ctx)
                    c0, c1 = pm + Rm @ np.array([0, 0, 0.048]), goal.p + goal.R @ np.array([0, 0, 0.048])
                    hi = max(c0[2], c1[2] + TURN_PC)
                    Q, E, sd = [], [], seed
                    plan_ = [(np.array([c1[0], c1[1], hi]), 0.0)] + [(np.array([c1[0], c1[1], hi + (c1[2] - hi) * (j + 1) / (len(M_TURN) + 1)]), th) for j, th in enumerate(tuple(M_TURN))]
                    for cc, th in plan_:
                        Rt = _rot([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0], math.radians(th)) @ Rm
                        e, q = _mg_solve(ctx, L, W(cc - Rt @ np.array([0, 0, 0.048]), Rt), hq, tq, seed=sd)
                        Q.append(q); E.append(e); sd = q
                    e, q = _mg_solve(ctx, L, W(goal.p, goal.R), hq, tq, seed=sd)
                    Q.append(q); E.append(e)
                    if os.environ.get('WM_TURN_PROBE'):
                        print('TPROBE-PC phi', phi, 'err', [round(x, 1) for x in E], flush=True)
                    ctx.mark(skill="mug_turn", event="plan_pc", err_mm=[round(x, 1) for x in E], phi=phi)
                    if max(E) < max(best[1]):
                        best = (Q, E, phi)
                    if max(E) <= 4.0 and not os.environ.get('WM_TURN_PROBE'):
                        break
            if max(best[1]) > TURN_MAX and TURN_JS:                                   # the straight-line knots' IK sat in local minima (95 / 49 mm) while the inverted goal itself solved to 1.6 mm.
                for phi in (M_DPHIS or M_PHIS):                                        # a pure joint-space turn swung the hand over the basin and lost the mug. Now: solve the goal first, then the SAME
                    goal = mug_inv_at(M_UP[1], phi)(ctx)                               # Cartesian intermediate knots, each IK seeded on the joint-space line current posture -> goal
                    eg, qg = _mg_solve(ctx, L, W(goal.p, goal.R), hq, tq, seed=best[0][-1] if best[1][-1] < TURN_MAX else seed)
                    if eg > TURN_MAX:
                        eg, qg = _mg_solve(ctx, L, W(goal.p, goal.R), hq, tq, seed=None, restarts=True)
                    q0 = {n: seed.get(n, qg[n]) for n in qg}
                    Q, E = [], []
                    c0, c1 = pm + Rm @ np.array([0, 0, 0.048]), goal.p + goal.R @ np.array([0, 0, 0.048])
                    for j, th in enumerate(tuple(M_TURN)):
                        f = (j + 1) / (len(M_TURN) + 1)
                        Rt = _rot([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0], math.radians(th)) @ Rm
                        P = c0 + f * (c1 - c0) + np.array([0.0, 0.0, 0.03 * math.sin(math.pi * f)]) - Rt @ np.array([0, 0, 0.048])
                        sdj = {n: q0[n] + f * (qg[n] - q0[n]) for n in qg}
                        e, q = _mg_solve(ctx, L, W(P, Rt), hq, tq, seed=sdj)
                        Q.append(q); E.append(e)
                    Q.append(qg); E.append(eg)
                    ctx.mark(skill="mug_turn", event="plan_js", err_mm=[round(x, 1) for x in E], phi=phi)
                    if max(E) < max(best[1]):
                        best = (Q, E, phi)
                    if max(E) <= TURN_MAX:
                        break
            _MG["phi"] = best[2]
            ctx.mark(skill="mug_turn", event="plan", err_mm=[round(x, 1) for x in best[1]], phi=best[2])
            if max(best[1]) > TURN_MAX:                                            # a dev run executed a 61-271 mm-off turn + a 684 mm drop: the arm threw the body off the chair
                _MG["turn_bad"] = f"turn knots {max(best[1]):.0f} mm off (> {TURN_MAX:.0f}): mug set back down upright, not racked"
                print("S11 TURN REFUSED:", _MG["turn_bad"], flush=True)
                ctx.mark(skill="mug_turn", event="refused", why=_MG["turn_bad"])
                return [seed]
            return best[0]
        if _MG.get("turn_bad"):                                                     # safe fallback: lower the upright mug onto its counter spot
            m0p, m0R = _MG["m0"]
            e, q = _mg_solve(ctx, L, W(m0p + np.array([0.0, 0.0, 0.004]), m0R), hq, tq, seed=seed)
            ctx.mark(skill="mug_drop", event="plan_fallback", err_mm=round(e, 1), why=_MG["turn_bad"])
            return [q]
        goal = mug_inv_at(M_DROP["dz"] if M_DROP else M_UP[2], _MG.get("phi", M_PHI))(ctx)
        if M_DFL:                                                                   # extra lean for the drop knot only
            from _lib import leanreach as LR
            if "tqdd" not in _MG:
                _MG["tqdd"] = LR.posture(ctx, flex=M_DFL, base=tq)
            tq = _MG["tqdd"]
        if os.environ.get("WM_DROP_PROBE"):                                         # dev probe: (dx, dy, dz_extra, dfl) grid over the drop goal
            from _lib import leanreach as LR
            G_ = globals()
            psi0, inv0 = G_["M_DPSI"], G_["M_INV"]
            for row in eval(os.environ["WM_DROP_PROBE"]):
                dx_, dy_, dz2, dfl_, dla, dro, dps, inv_ = (tuple(row) + (0.0, 0.0, None, None))[:8]
                tq_ = LR.posture(ctx, flex=dfl_, lat=dla, rot=dro, base=tq) if (dfl_ or dla or dro) else tq
                if dps is not None:
                    G_["M_DPSI"] = dps
                if inv_ is not None:
                    G_["M_INV"] = inv_
                gl = mug_inv_at(M_DROP["dz"] if M_DROP else M_UP[2], _MG.get("phi", M_PHI))(ctx)
                G_["M_DPSI"], G_["M_INV"] = psi0, inv0
                Pg = np.asarray(gl.p, float) + np.array([dx_, dy_, dz2])
                e_, q_ = _mg_solve(ctx, L, W(Pg, gl.R), hq, tq_, seed=seed)
                e2_, q2_ = _mg_solve(ctx, L, W(Pg, gl.R), hq, tq_, restarts=True)
                qb = q_ if e_ <= e2_ else q2_
                k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(qb); k._fk(); wp = np.asarray(k.wrist(L).p)
                gp = LR.gap_mm(ctx, L, qb); k.sync(ctx.obs["mj_qpos"])
                print("DPROBE", row, "err", round(e_, 1), round(e2_, 1), "rot", round(_MG.get("rot_err", -1), 1), "dvec_mm", np.round(1e3 * (wp - np.asarray(W(Pg, gl.R).p)), 1), "gap", round(gp, 1),
                      "q", {n: round(math.degrees(v)) for n, v in qb.items() if n.startswith("L_")}, flush=True)
        e, q = _mg_solve(ctx, L, W(goal.p, goal.R), hq, tq, seed=seed)
        if e > TURN_MAX:
            e2, q2 = _mg_solve(ctx, L, W(goal.p, goal.R), hq, tq, restarts=True)
            if e2 < e:
                e, q = e2, q2
        if e > DROP_MAX:                                                            # never execute a far-off drop knot (684 mm); own limit (32 mm refused -> released 4 cm above the tray)
            ctx.mark(skill="mug_drop", event="refused", err_mm=round(e, 1)); print("S11 DROP REFUSED", round(e, 1), flush=True)
            return [seed]
        ctx.mark(skill="mug_drop", event="plan", err_mm=round(e, 1), dz=M_DROP["dz"] if M_DROP else M_UP[2], dfl=M_DFL)
        return [q]
    return g


# mug2 with WM_M_CYL=1: _lib/cylwrap instead of the library wrap: opposed palm-clear thumb, per-digit force
# closure, LiftCheck before the turn.
M_CAZ = eval(os.environ.get("WM_M_CAZ", "(180, 165, 195)"))   # v9 counter mug (probe_wrap: az 180 knots 1.6-5.2 mm, scrub hold 5.1); was (168,)   # (handle opposite the palm); was (183, 168, 198, 153, 213)   # WORLD azimuths of the palm side tried (deg)
M_CKW = eval(os.environ.get("WM_M_CKW", "{'zc': 0.014, 'floor_clear': 0.002}"))
M_CT = eval(os.environ.get("WM_M_CT", "{'thumb': 16, 'index': 8, 'middle': 8, 'ring': 6, 'little': 4}"))   # was thumb 8 / 4 / 4 / 4 / 2: the mug turned 22 deg in the hand on the carry to the scrub and the wand head pushed it out (dropped into the basin, 70 s)   # dev-run settings                          # per-digit force targets (N), CylGrasp defaults otherwise
M_CSS = eval(os.environ.get("WM_M_CSS", "((0.10, 0.06), (0.06, 0.03), (0.03, 0.008), (0.0, 0.0))"))   # v9 (was ((0.17, 0.14), (0.11, 0.06), ...))   # (back-and-up first knot)   # approach knots: (back along the approach, up) m
M_RET = eval(os.environ.get("WM_M_RET", "(0.06, 0.02)"))   # after the release the wrist backs out along the wrap's approach line (m) and up (m), then JointHome
                                                          # (a world -x retreat pulled the mug off the rack with the curled fingers)


def mug_retreat(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    d = -np.asarray(k.wrist(L).R, float) @ np.asarray(_MG["cw"].approach_local, float)
    v = M_RET[0] * d / max(np.linalg.norm(d), 1e-9) + np.array([0.0, 0.0, M_RET[1]])
    ctx.mark(skill="mug_retreat", event="plan", v_mm=np.round(1e3 * v, 1).tolist())
    return v


M_CLEAR = eval(os.environ.get("WM_M_CLEAR", "None"))   # {'d': m, 'up': m, 'T': s}: after CylRelease the OPEN hand (wrap pre-grasp) backs off along the palm normal (two Cartesian knots)
                                                       # before L_home (JointHome's overlapping retreat + relaxing fingers re-gripped the racked mug, 12 N, and carried it into the lap); None = off


def mug_clear_knots(ctx):
    from _lib import leanreach as LR
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    Wl = k.wrist(L); Rw = np.asarray(Wl.R, float); p0 = np.asarray(Wl.p, float)
    d = -Rw @ np.asarray(_MG["cw"].approach_local, float); d = d / max(np.linalg.norm(d), 1e-9)
    hq = _MG["cw"].q(-1.0)
    tq = LR.trunk_q(ctx)
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in _arm_names(ctx, L)}
    Q, E = [], []
    for f in (0.5, 1.0):
        P = p0 + f * (M_CLEAR["d"] * d + np.array([0.0, 0.0, M_CLEAR.get("up", 0.0)]))
        e, q = _mg_solve(ctx, L, Pose(P, Rw), hq, tq, seed=seed)
        Q.append({**q, **hq}); E.append(e); seed = q
    ctx.mark(skill="mug_clear", event="plan", err_mm=[round(x, 1) for x in E], dir=np.round(d, 2).tolist())
    return Q


def mug_cyl_knots(ctx):
    from _lib import cylwrap as CW
    o = ctx.scene.obj(MUG)
    pc, Ro = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0, 0, 0.048]), np.asarray(o.R, float)
    ob = [(a - np.array([0, 0, 0.048]), b - np.array([0, 0, 0.048]), r) for a, b, r in CW.geom_capsules(ctx, MUG, ("mug_handle_top", "mug_handle_grip", "mug_handle_bottom"))]
    tq, best = _MG.get("tq_pre", _MG["tq"]), None
    for azw in M_CAZ:
        w = CW.CylWrap(ctx, L, 0.040, 0.096, palm_az=azw - _mug_yaw(o), obstacles=ob, **M_CKW)
        if not w.report["thumb_touch"] or w.report["pre_clear_mm"] < 0.0:
            continue
        hq = w.q(-1.0)
        Q, E, q = [], [], None
        for back, up in reversed(M_CSS):
            W = w.wrist_pose(pc, Ro, back=back)
            e, q = _mg_solve(ctx, L, Pose(W.p + np.array([0.0, 0.0, up]), W.R), hq, tq, seed=q, restarts=q is None)
            Q.insert(0, {**q, **hq}); E.insert(0, e)
        if best is None or max(E) < max(best[1]):
            best = (Q, E, w, azw)
        if max(E) < 3.0:
            break
    Q, E, w, azw = best
    _MG["cw"], _MG["cyl_err"], _MG["cyl_goal"] = w, E, Q[-1]
    ctx.mark(skill="mug_cyl", event="plan", err_mm=[round(x, 1) for x in E], az_world=azw, report={k_: v for k_, v in w.report.items() if k_ not in ("q", "c", "t")})
    return Q[:-1]                                                                # the last knot is mug_cyl_final's (trimmed)


def mug_cyl_final(ctx):
    """The seat knot, trimmed by the MEASURED wrist error at the standoff (joints tracked to 0.1 deg, yet the wrist was 10 mm
    off the kin plan after the lean: the thumb missed the mug)."""
    w, k = _MG["cw"], ctx.kin
    o = ctx.scene.obj(MUG)
    pc, Ro = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0, 0, 0.048]), np.asarray(o.R, float)
    back, up = M_CSS[-2]
    Ws, Wg = w.wrist_pose(pc, Ro, back=back), w.wrist_pose(pc, Ro)
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    err = np.asarray(Ws.p) + np.array([0.0, 0.0, up]) - np.asarray(k.wrist(L).p)
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in _arm_names(ctx, L)}
    e, q = _mg_solve(ctx, L, Pose(np.asarray(Wg.p) + err, Wg.R), w.q(-1.0), _MG.get("tq_pre", _MG["tq"]), seed=seed)
    ctx.mark(skill="mug_cyl", event="trim", standoff_err_mm=np.round(1e3 * err, 1).tolist(), ik_mm=round(e, 1))
    return [{**q, **w.q(0.0)}]


def mug_inv_at(dz, phi):
    """Inverted mug pose over the tray about a horizontal axis at azimuth phi, keeping the mug's yaw; rim dz above the tray."""
    def g(ctx):
        Rm = np.asarray(ctx.scene.obj(MUG).R, float) if "m0" not in _MG else _MG["m0"][1]
        Rt = _rz(M_DPSI) @ _rot([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0], math.radians(M_INV)) @ Rm   # + yaw M_DPSI (0 = the earlier default)
        rim = Rt @ np.array([0.0, 0.0, 0.096])
        lo = min((Rt @ np.array([0.04 * math.cos(b), 0.04 * math.sin(b), 0.096]))[2] for b in np.linspace(0, 2 * math.pi, 25))
        return Pose(np.array([M_RACK[0] + M_DSH[0], M_RACK[1] + M_DSH[1], 0.774 + dz - lo]) - np.array([rim[0], rim[1], 0.0]), Rt)
    return g


# (fault c): the drop knot set down rim-first instead of released 20 mm up: M_DROP {'dz': rim height of the drop knot
# over the tray (m; < 0 = aimed into it), 'F': mug-rack force (N) that stops the descent}. Once the mug touches the rack
# the path is frozen where it is and the step still ends on its own schedule (no timing change). None = off.
M_DROP = eval(os.environ.get("WM_M_DROP", "{'dz': -0.004, 'F': 0.5}"))   # on (released 7.2 mm above rest, was 20.6)
M_DPHIS = eval(os.environ.get("WM_M_DPHIS", "(115,)"))   # turn-axis azimuths for the turn (None = M_PHIS); with M_DROP
M_DPSI = _f("WM_M_DPSI", "-15")                          # deg, the inverted mug's yaw about the vertical at the turn end / drop
M_DSH = eval(os.environ.get("WM_M_DSH", "(0.0, 0.02)"))  # m, set-down point shift on the tray (x, y)
M_DFL = _f("WM_M_DFL", "0")
LH_LANDS = eval(os.environ.get("WM_LH_LANDS", "(0.11,)"))   # L_home hover heights (the set-down pose made JointHome pick 190 mm, +0.33 s, R_home unfinished at 90 s; was 110)                            # deg of extra trunk flex for the DROP knot only (ramped inside L_mdrop)


SCC = eval(os.environ.get("WM_SCC", "{'dz': 0.003, 'tr': (8.0, -8.0, 20.0), 'rinse': False}"))   # scrub with the mug STANDING ON THE COUNTER, the L wrap steadying it (the wand's push goes into the counter, not down the grip: in dev runs it slid 9-11 cm); then lift (LiftCheck), rinse under the stream, turn over the basin, rack. None = the old in-air hold
TURN_PC = _f("WM_TURN_PC", "0.03")   # m, carry-then-turn fallback (turn starts this far above the goal centre); 0 = off
TURN_JS = _f("WM_TURN_JS", "0.05")   # m, joint-space turn fallback (knot this far above the inverted goal); 0 = off
TURN_MAX = _f("WM_TURN_MAX", "20")
DROP_MAX = _f("WM_DROP_MAX", "20")   # mm (40 executed the 32 mm knot, the mug rested 1 cm over the tray tilted 17 deg, then the retreating open hand caught it and carried it into the lap: needs a palm-normal retreat first), the largest drop knot IK error executed (the knot only lowers the inverted mug 4.4 cm onto the tray; M_DROP stops it on contact)   # mm, the largest turn / drop knot IK error executed
M_PIV = eval(os.environ.get("WM_M_PIV", "None"))   # rack set-down pivot, e.g. {} (defaults in touch_pivot); None = touch_hold


def touch_pivot(skill, F=0.5, name="mug_drop", T=0.45, sink=0.002, N=4, emax=6.0, fracs=(1.0, 0.6), r=0.040):
    """touch_hold variant: at the first mug-rack touch (>= F N) the inverted mug, held tilted (the 170 deg turn +
    slip), is turned with the hand (rigid wrap) about its LOWEST rim point until its rim lies flat (axis straight down),
    pressed `sink` m, in T s; then held until the step's normal end (no timing change). Knots: arm-only IK about the
    commanded trunk, from the MEASURED mug pose; a turn whose IK misses by > emax mm is cut to the next frac, else frozen."""
    from hoigenbench.skills.context import Status
    from hoigenbench.skills.reach import write
    sp0, box, ez = skill.step, {}, np.array([0.0, 0.0, 1.0])

    def plan(ctx):
        o = ctx.scene.obj(MUG)
        p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
        u = R[:, 2]
        n = ez - float(ez @ u) * u
        n = n / max(np.linalg.norm(n), 1e-9)
        Lp = p + R @ np.array([0.0, 0.0, 0.096]) - r * n                   # the lowest rim point (on the tray)
        th = math.acos(float(np.clip(-u[2], -1.0, 1.0)))
        a = np.cross(u, -ez)
        a = a / max(np.linalg.norm(a), 1e-9)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets)
        W = k.wrist(L)
        W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
        k.sync(ctx.obs["mj_qpos"])
        names = _arm_names(ctx, L) + [n_ for n_ in ctx.kin.actuator_names if n_.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        y0 = {n_: float(ctx.cmd.targets[ctx.cmd.index[n_]]) for n_ in names}
        tq = {n_: v for n_, v in y0.items() if n_.split("_")[0] in ("Spine1", "Spine2", "Chest")}
        hq = {n_: float(ctx.cmd.targets[ctx.cmd.index[n_]]) for n_ in ctx.kin.actuator_names if n_.startswith("L_") and n_ not in _arm_names(ctx, L)}
        for fr in fracs:
            ks, es, seed = [], [], {n_: y0[n_] for n_ in _arm_names(ctx, L)}
            for s in np.linspace(0.0, 1.0, int(N) + 1)[1:]:
                Rs = _rot(a, s * fr * th)
                e, q = _mg_solve(ctx, L, Pose(Lp + Rs @ (W.p - Lp) - s * sink * ez, Rs @ W.R), hq, tq, seed=seed)
                ks.append(q); es.append(round(e, 1)); seed = q
            if max(es) <= emax:
                break
        ok = max(es) <= emax
        ctx.mark(skill=name, event="pivot", tilt=round(math.degrees(th), 1), frac=fr if ok else 0.0, ik_mm=es,
                 low=np.round(Lp * 1e3, 1).tolist(), mug_z=round(float(p[2]), 4))
        return (y0, ks) if ok else None

    def step(ctx):
        if not box:
            f = float(ctx.scene.contact_force(MUG, "rack"))
            if f >= F:
                box["t"] = ctx.t
                skill.gate = lambda c: 0.0
                ctx.mark(skill=name, event="touch", tau=round(skill.tau, 3), F=round(f, 2), mug_z=round(float(ctx.scene.obj(MUG).pos[2]), 4))
                box["piv"] = plan(ctx)
        if box and box.get("piv") is not None:
            y0, ks = box["piv"]
            from hoigenbench.skills import motion as _M
            uu = _M.minjerk(min(1.0, (ctx.t - box["t"]) / T)) * len(ks)
            i = min(int(uu), len(ks) - 1)
            w = uu - i
            qa = y0 if i == 0 else ks[i - 1]
            qb = ks[i]
            if uu >= len(ks):
                qa, w = ks[-1], 0.0
            write(ctx, {n_: qa[n_] + w * (qb[n_] - qa[n_]) for n_ in qb})
            ctx.cmd.stiff("L_arm", 1.0)
            r_ = Status.RUNNING
        else:
            r_ = sp0(ctx)
        if box and ctx.t - skill.t0 >= skill.T + skill.hold_s - 1e-9:
            return Status.DONE
        return r_
    skill.step = step
    return skill


def touch_hold(skill, F=0.5, name="mug_drop"):
    """FH.JointPath wrapper: when the mug touches the rack (>= F N) the path's progress is frozen (gate 0) and the step
    ends at the time it would have ended anyway (T + hold_s after its start)."""
    from hoigenbench.skills.context import Status
    sp0, box = skill.step, {}

    def step(ctx):
        if not box:
            f = float(ctx.scene.contact_force(MUG, "rack"))
            if f >= F:
                box["t"] = ctx.t
                skill.gate = lambda c: 0.0
                ctx.mark(skill=name, event="touch", tau=round(skill.tau, 3), F=round(f, 2), mug_z=round(float(ctx.scene.obj(MUG).pos[2]), 4))
        r = sp0(ctx)
        if box and ctx.t - skill.t0 >= skill.T + skill.hold_s - 1e-9:
            return Status.DONE
        return r
    skill.step = step
    return skill


def mug_spot(ctx):
    return Pose(np.asarray(M_SPOT, float), np.asarray(ctx.scene.obj(MUG).R, float))


# L_mug1's set-down was a drop (the rim-pinched mug hangs ~30-50 deg tilted; it was released ~30 mm up and landed
# 0 to -42 deg turned, 30 mm apart, run to run). Toe-first set-down (like a shoe's toe on the rack): at the carry's end
# the hand carries the hanging mug so its LOW base edge sits `clr` above the contact point C (chosen so that the upright
# mug's centre ends on the spot S), lowers it until the edge touches the tray, then moves the pinch on the arc about the
# touching edge (hand orientation held: the mug turns in the pinch) until the mug stands upright, a little pressed in
# (`sink`); holds, opens, leaves straight up. Every knot: arm-only IK about the commanded trunk, from MEASURED poses.
M_TOE = eval(os.environ.get("WM_M_TOE", "{}"))   # on ({} = the defaults below); None = the library set-down
_TOE = {"hover": 0.06, "clr": 0.008, "v": 0.05, "Tm": 0.4, "Ta": 0.6, "N": 6, "k": 0.0, "sink": 0.002, "Ft": 0.4,
        "sink0": 0.003, "over": 3.0, "hold": 0.15, "Th": 0.4, "To": 0.3, "up": 0.06, "Tu": 0.4, "S": (-0.2996, 0.187),
        "rb": 0.039, "yaw": -15.8, "fix": True, "pred": "arc", "ybias": 3.0, "ymax": 6.0, "ygain": 1.0}   # upright at rest when let go (0 mm drop); S: aimed (+6, -6) mm so it lands on a dev run's spot (-305.6, 177.5)
# (k 0.4 = the hand turned with the mug: 9 deg left at the end, IK 3.8 mm; no press at the start / no overshoot:
# the edge slid ~5 mm at 0.2 N and 3.7 deg were left, it dropped 2.6 mm)


def toe_pp(PP, *a, **kw):
    from hoigenbench.skills.context import Status
    cfg = {**_TOE, **(M_TOE or {})}
    pin_m = np.array([0.0375 * math.cos(math.radians(M_AZP)), 0.0375 * math.sin(math.radians(M_AZP)), 0.096 - M_DEP])
    ez = np.array([0.0, 0.0, 1.0])

    class ToePP(PP.PinchPickPlace):
        def _wcmd(self, ctx):
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets)
            W = k.wrist(self.side)
            k.sync(ctx.obs["mj_qpos"])
            return Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())

        def _mug(self, ctx):
            o = ctx.scene.obj(MUG)
            p, R = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
            u = R[:, 2]
            n = ez - float(ez @ u) * u
            n = n / max(np.linalg.norm(n), 1e-9)
            return p, R, u, p - cfg["rb"] * n            # pos, R, axis, low base edge

        def _solve(self, ctx, poses, hq):
            qs_, bad, err = self._chain(ctx, poses, [hq] * len(poses))
            k, fk = ctx.kin, []
            for q, P in zip(qs_, poses):                                    # the FK error (the solver's own can be stale)
                k.sync(ctx.obs["mj_qpos"])
                k.set_commanded(ctx.cmd.targets)
                k.set_commanded(q)
                fk.append(round(float(np.linalg.norm(np.asarray(k.wrist(self.side).p) - P.p)) * 1e3, 1))
            k.sync(ctx.obs["mj_qpos"])
            return qs_, bad, fk

        def _y(self, q):
            return [float(q[n]) for n in self.names]

        def _wmeas(self, ctx):
            ctx.kin.sync(ctx.obs["mj_qpos"])
            return np.asarray(ctx.kin.wrist(self.side).R, float).copy()

        def step(self, ctx):
            if self.phase == "carry" and getattr(self, "_pk", None) is None:     # the mug upright in the pinch (just closed)
                self._pk = self._wmeas(ctx).T @ np.asarray(ctx.scene.obj(MUG).R, float)
            if getattr(self, "_toe", None) is None and self.phase in ("servo", "down"):
                self._toe_start(ctx)
            if getattr(self, "_toe", None) is None:
                return super().step(ctx)
            if self.effort is not None:
                PP.grip_effort(ctx, self.side, self.effort, ("thumb",) + PP._FING[:getattr(self, "nf", 4)])
            return self._toe_step(ctx)

        def _toe_start(self, ctx):
            p, R, u, C0 = self._mug(ctx)
            S = np.asarray(cfg["S"] if cfg["S"] is not None else M_SPOT, float)[:2]
            th = math.acos(min(1.0, float(u[2])))
            a = np.cross(u, ez)
            a = a / max(np.linalg.norm(a), 1e-9)
            Rf = _rot(a, th) @ R                                             # the mug once stood up (yaw predicted)
            psi = math.degrees(math.atan2(Rf[1, 0], Rf[0, 0]))
            Rf2 = self._wmeas(ctx) @ self._pk if getattr(self, "_pk", None) is not None else Rf   # stood up = the in-hand pose at the pick
            psi2 = math.degrees(math.atan2(Rf2[1, 0], Rf2[0, 0]))
            pe = psi2 if cfg["pred"] == "pick" else psi
            dpsi = 0.0 if cfg["yaw"] is None or cfg["pred"] == "arc" else (cfg["yaw"] - pe + 180.0) % 360.0 - 180.0
            Rz = _rot(ez, math.radians(dpsi))                                # the hanging mug turned about its own vertical
            C0r = p + Rz @ (C0 - p)
            h = C0r[:2] - p[:2]
            h = h / max(np.linalg.norm(h), 1e-9)
            C = np.array([S[0] + cfg["rb"] * h[0], S[1] + cfg["rb"] * h[1], 0.774])
            W = self._wcmd(ctx)
            Wr = Pose(p + Rz @ (W.p - p), Rz @ W.R)
            d1 = C + np.array([0, 0, cfg["clr"]]) - C0r
            d2 = C + np.array([0, 0, -0.012]) - C0r
            (q1, q2), bad, errs = self._solve(ctx, [Pose(Wr.p + d1, Wr.R), Pose(Wr.p + d2, Wr.R)], self.q_grip)
            y0 = self._y(PP.commanded(ctx, self.names))
            self._toe = {"ph": "move", "t0": ctx.t, "y0": y0, "y1": self._y(q1), "y2": self._y(q2), "f": 0.0,
                         "dz": cfg["clr"] + 0.012, "C": C}
            ctx.mark(skill="toe", event="plan", tilt=round(math.degrees(th), 1), psi=round(psi, 1), psi2=round(psi2, 1), dpsi=round(dpsi, 1),
                     C=np.round(C * 1e3, 1).tolist(), C0=np.round(C0 * 1e3, 1).tolist(), d1_mm=np.round(d1 * 1e3, 1).tolist(),
                     ik_fk_mm=errs, rack_N=round(float(ctx.scene.contact_force(MUG, "rack")), 2))

        def _toe_fix(self, ctx):
            """At the end of the move: the low edge MEASURED, the descent knot re-aimed at C (closes the IK / swing error)."""
            T = self._toe
            p, R, u, C0 = self._mug(ctx)
            W = self._wcmd(ctx)
            d2 = T["C"] + np.array([0, 0, -0.012]) - C0
            (q2,), bad, errs = self._solve(ctx, [Pose(W.p + d2, W.R)], self.q_grip)
            ctx.mark(skill="toe", event="fix", e_mm=np.round((T["C"] - C0)[:2] * 1e3, 1).tolist(), dz_mm=round(float(C0[2] - 0.774) * 1e3, 1),
                     ik_fk_mm=errs)
            T.update(y1=self._y(PP.commanded(ctx, self.names)), y2=self._y(q2), dz=max(0.005, float(C0[2] - 0.774) + 0.012))

        def _toe_arc(self, ctx):
            p, R, u, C = self._mug(ctx)
            th = math.acos(min(1.0, float(u[2])))
            th1 = th + math.radians(cfg["over"])                 # a little past upright (the pinch lags the arc)
            a = np.cross(u, ez)
            a = a / max(np.linalg.norm(a), 1e-9)
            P0 = p + R @ pin_m
            W = self._wcmd(ctx)
            Rf = _rot(a, th) @ R
            psi = math.degrees(math.atan2(Rf[1, 0], Rf[0, 0])) + cfg["ybias"]   # yaw once stood up (+ the measured bias)
            dpsi = 0.0
            if cfg["yaw"] is not None and cfg["pred"] == "arc":                   # turned about the vertical through the
                dpsi = float(np.clip(((cfg["yaw"] - psi + 180.0) % 360.0 - 180.0) / cfg["ygain"], -cfg["ymax"], cfg["ymax"]))   # touching edge
            self._toe["dpsi"] = (round(psi, 1), round(dpsi, 1))
            poses = []
            for s in np.linspace(0.0, 1.0, int(cfg["N"]) + 1)[1:]:
                Rs, Rh, Rz = _rot(a, s * th1), _rot(a, cfg["k"] * s * th1), _rot(ez, math.radians(s * dpsi))
                Ps = C + Rs @ (P0 - C) - np.array([0, 0, cfg["sink0"] * min(1.0, 3 * s) + s * cfg["sink"]])
                Ps = C + Rz @ (Ps - C)
                poses.append(Pose(Ps + Rz @ Rh @ (W.p - P0), Rz @ Rh @ W.R))
            qk, bad, errs = self._solve(ctx, poses, self.q_grip)
            ctx.mark(skill="toe", event="touch", tilt=round(math.degrees(th), 1), psi_dpsi=self._toe["dpsi"], C=np.round(C * 1e3, 1).tolist(),
                     mug=np.round(p * 1e3, 1).tolist(), ik_fk_mm=errs, rack_N=round(float(ctx.scene.contact_force(MUG, "rack")), 2))
            return [self._y(q) for q in qk]

        def _toe_step(self, ctx):
            T, t = self._toe, ctx.t
            mj = PP._M.minjerk
            if T["ph"] == "move":
                u = mj(min(1.0, (t - T["t0"]) / cfg["Tm"]))
                self._arm(ctx, [a + u * (b - a) for a, b in zip(T["y0"], T["y1"])])
                self._grip(ctx)
                if u >= 1.0:
                    T.update(ph="desc", t0=t)
                    if cfg["fix"]:
                        self._toe_fix(ctx)
            elif T["ph"] == "desc":
                T["f"] += cfg["v"] * ctx.dt * mj(min(1.0, (t - T["t0"]) / 0.2)) / T["dz"]
                f = min(T["f"], 1.0)
                y = [a + f * (b - a) for a, b in zip(T["y1"], T["y2"])]
                self._arm(ctx, y)
                self._grip(ctx)
                if float(ctx.scene.contact_force(MUG, "rack")) >= cfg["Ft"] or f >= 1.0:
                    T.update(ph="arc", t0=t, ya=y, knots=self._toe_arc(ctx))
            elif T["ph"] == "arc":
                u = mj(min(1.0, (t - T["t0"]) / cfg["Ta"]))
                ks = [T["ya"]] + T["knots"]
                x = u * (len(ks) - 1)
                i = min(int(x), len(ks) - 2)
                w = x - i
                y = [a + w * (b - a) for a, b in zip(ks[i], ks[i + 1])]
                self._arm(ctx, y)
                self._grip(ctx)
                if u >= 1.0:
                    T.update(ph="hold", t0=t, yh=y, h0=PP.commanded(ctx, list(self.q_open)))
            elif T["ph"] == "hold":
                self._arm(ctx, T["yh"])
                self._grip(ctx)
                tl = math.degrees(math.acos(min(1.0, float(np.asarray(ctx.scene.obj(MUG).R, float)[2, 2]))))
                if (t - T["t0"] >= cfg["hold"] and tl < 2.0) or t - T["t0"] >= cfg["Th"]:
                    ctx.mark(skill="toe", event="upright", tilt=round(tl, 2), rack_N=round(float(ctx.scene.contact_force(MUG, "rack")), 2),
                             mug=np.round(np.asarray(ctx.scene.obj(MUG).pos, float) * 1e3, 1).tolist())
                    T.update(ph="open", t0=t, h0=PP.commanded(ctx, list(self.q_open)))
            elif T["ph"] == "open":
                self._arm(ctx, T["yh"])
                u = mj(min(1.0, (t - T["t0"]) / cfg["To"]))
                PP.write(ctx, PP.blend_q(T["h0"], self.q_open, u))
                if u >= 1.0 and (self._F(ctx) < 0.1 or t - T["t0"] > cfg["To"] + 0.3):
                    W = self._wcmd(ctx)
                    (qu,), bad, errs = self._solve(ctx, [Pose(W.p + np.array([0, 0, cfg["up"]]), W.R)], self.q_open)
                    ctx.mark(skill="toe", event="released", F=round(self._F(ctx), 2), ik_fk_mm=errs)
                    T.update(ph="up", t0=t, yu=self._y(qu))
            elif T["ph"] == "up":
                u = mj(min(1.0, (t - T["t0"]) / cfg["Tu"]))
                self._arm(ctx, [a + u * (b - a) for a, b in zip(T["yh"], T["yu"])])
                PP.write(ctx, self.q_open)
                if u >= 1.0:
                    return self._done(ctx) if self.sync else Status.DONE
            return Status.RUNNING

    return ToePP(*a, **kw)


# ---- soap onto the sponge (E4 / X7): the right hand wraps the open soap bottle (_lib/cylwrap), lifts it, turns it
# over with the nozzle just above the sponge lying on the counter (SP_DOWN), squeezes (per-digit force targets raised for
# SQ_T['sq'] s: the summed grip rises > 8 N over its holding force), turns it back, sets it down where it stood, lets go.
# Between R_cap_open and R_cap_close (opt-in WM_SOAP=1). Arm knots by IK about ONE trunk posture (_SQ["tq"]).
SOAP = "soap"
SQ_ON = bool(int(_f("WM_SOAP", "1")))   # default on (official 61.48)
SQ_CAZ = eval(os.environ.get("WM_SQ_CAZ", "(0, -20, 20, -40)"))       # WORLD azimuths of the palm on the bottle tried (deg)
SQ_ZC = _f("WM_SQ_ZC", "0.0")                                          # m: middle finger base above the body's centre (z 0.085)
SQ_CT = eval(os.environ.get("WM_SQ_CT", "{'thumb': 15, 'index': 8, 'middle': 8, 'ring': 6, 'little': 4}"))   # N per digit (0.44 kg bottle; ~5 x weight summed)
SQ_K = _f("WM_SQ_K", "1.6")                                            # squeeze: targets x this (summed +25 N planned; E4 needs +8 N for 0.3 s)
SQ_INV = _f("WM_SQ_INV", "140")                                        # deg: the bottle's axis from up while squeezing (E4: > 120)
SQ_PHIS = eval(os.environ.get("WM_SQ_PHIS", "(-90, -60, -120, 90, 60, 0, 180)"))   # deg world: turn-axis azimuths tried
SQ_TURN = eval(os.environ.get("WM_SQ_TURN", "(50, 100)"))              # intermediate turn angles (deg)
SQ_NZ = _f("WM_SQ_NZ", "0.02")                                         # m: nozzle above the sponge's top (E4: 0-6 cm)
SQ_NXY = eval(os.environ.get("WM_SQ_NXY", "(0.0, 0.0)"))               # m: nozzle offset from the sponge centre (xy)
SQ_CSS = eval(os.environ.get("WM_SQ_CSS", "((0.12, 0.08), (0.06, 0.03), (0.03, 0.008), (0.0, 0.0))"))   # approach knots (back, up) m
SQ_T = eval(os.environ.get("WM_SQ_T", "{'path': 1.4, 'grasp': 0.45, 'ghold': 0.15, 'lift': 0.5, 'turn': 1.4, 'thold': 0.2, 'sq': 0.6, 'back': 1.4, 'rel': 0.4, 'ret': 0.5, 'settle': 1.5}"))
SQ_UP = _f("WM_SQ_UP", "0.05")                                          # m: the first lift
SQ_RET = eval(os.environ.get("WM_SQ_RET", "(0.06, 0.03)"))             # m: retreat along the approach line / up after the release
_SQ = {}
SQ_TQB = eval(os.environ.get("WM_SQ_TQB", "{}"))                       # sqdev only: the build-time trunk of the official run


def soap_cyl_knots(ctx):
    from _lib import cylwrap as CW
    o = ctx.scene.obj(SOAP)
    Ro = np.asarray(o.R, float)
    pc = np.asarray(o.pos, float) + Ro @ np.array([0, 0, 0.085])
    yaw = math.degrees(math.atan2(Ro[1, 0], Ro[0, 0]))
    tq, best = _SQ["tq"], None
    _SQ["o0"] = (np.asarray(o.pos, float).copy(), Ro.copy())
    for azw in SQ_CAZ:
        w = CW.CylWrap(ctx, R, 0.030, 0.170, palm_az=azw - yaw, zc=SQ_ZC, floor_clear=0.004)
        if not w.report["thumb_touch"] or w.report["pre_clear_mm"] < 0.0:
            continue
        hq = w.q(-1.0)
        Q, E, q = [], [], None
        for back, up in reversed(SQ_CSS):
            W = w.wrist_pose(pc, Ro, back=back)
            e, q = _mg_solve(ctx, R, Pose(W.p + np.array([0.0, 0.0, up]), W.R), hq, tq, seed=q, restarts=q is None)
            Q.insert(0, {**q, **hq}); E.insert(0, e)
        if best is None or max(E) < max(best[1]):
            best = (Q, E, w, azw)
        if max(E) < 3.0:
            break
    Q, E, w, azw = best
    _SQ["cw"], _SQ["err"] = w, E
    ctx.mark(skill="soap_cyl", event="plan", err_mm=[round(x, 1) for x in E], az_world=azw, report={k_: v for k_, v in w.report.items() if k_ not in ("q", "c", "t")})
    return Q


def soap_inv_goal(ctx, phi, R0):
    """Bottle pose turned SQ_INV about the horizontal axis at azimuth phi, nozzle SQ_NZ above the sponge's top."""
    if "wand" in STAGES:                                                         # v7: the head of the wand standing in its cup (frame origin = tip)
        c = np.asarray(ctx.scene.obj(SP).pos, float); top = float(c[2]) + 0.070
    else:
        V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
        c, top = V.mean(0), float(V[:, 2].max())
    nl = np.asarray(ctx.info["constants"]["objects"][SOAP]["nozzle_local"], float)
    Rt = _rot([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0], math.radians(SQ_INV)) @ R0
    nz = np.array([c[0] + SQ_NXY[0], c[1] + SQ_NXY[1], top + SQ_NZ])
    return Pose(nz - Rt @ nl, Rt)


def soap_knots(phase):
    """Joint knots (arm + trunk) for the held bottle: wrist = bottle target o (measured wrist-in-bottle transform)."""
    def g(ctx):
        k = ctx.kin
        o = ctx.scene.obj(SOAP)
        pb, Rb = np.asarray(o.pos, float), np.asarray(o.R, float)
        k.sync(ctx.obs["mj_qpos"]); k._fk()
        Wm = k.wrist(R)
        if phase == "lift":
            _SQ["pl"], _SQ["Rl"] = Rb.T @ (np.asarray(Wm.p) - pb), Rb.T @ np.asarray(Wm.R)
        pl, Rl = _SQ["pl"], _SQ["Rl"]
        hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.kin.actuator_names if n.startswith("R_") and n not in _arm_names(ctx, R)}
        tq = _SQ["tq"]
        seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in _arm_names(ctx, R)}
        W = lambda P, R_: Pose(P + R_ @ pl, R_ @ Rl)                                     # noqa: E731
        p0, R0 = _SQ["o0"]
        if phase == "lift":
            e, q = _mg_solve(ctx, R, W(p0 + np.array([0.0, 0.0, SQ_UP]), R0), hq, tq, seed=seed)
            _SQ["q_lift"] = q
            ctx.mark(skill="soap_lift", event="plan", err_mm=round(e, 1))
            return [q]
        if phase == "turn":
            best = None
            pu = p0 + np.array([0.0, 0.0, SQ_UP])
            for phi in SQ_PHIS:
                Q, E, sd = [], [], seed
                goal = soap_inv_goal(ctx, phi, R0)
                c0, c1 = pu + R0 @ np.array([0, 0, 0.085]), goal.p + goal.R @ np.array([0, 0, 0.085])
                for j, th in enumerate(tuple(SQ_TURN) + (SQ_INV,)):
                    f = (j + 1) / (len(SQ_TURN) + 1)
                    Rt = _rot([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0], math.radians(th)) @ R0
                    P = c0 + f * (c1 - c0) + np.array([0.0, 0.0, 0.04 * math.sin(math.pi * f)]) - Rt @ np.array([0, 0, 0.085])
                    if j == len(SQ_TURN):
                        P, Rt = goal.p, goal.R
                    e, q = _mg_solve(ctx, R, W(P, Rt), hq, tq, seed=sd)
                    Q.append(q); E.append(e); sd = q
                if best is None or max(E) < max(best[1]):
                    best = (Q, E, phi)
                if max(E) < 4.0:
                    break
            _SQ["turn"], _SQ["phi"] = best[0], best[2]
            ctx.mark(skill="soap_turn", event="plan", err_mm=[round(x, 1) for x in best[1]], phi=best[2])
            return best[0]
        if phase == "sq":                                                             # stay on the last turn knot
            return [_SQ["turn"][-1]]
        if phase == "back":                                                           # the turn reversed, then set down where it stood
            pl2, Rl2 = Rb.T @ (np.asarray(Wm.p) - pb), Rb.T @ np.asarray(Wm.R)          # the bottle turned ~7 deg in the hand: set it down upright (in-hand pose now)
            e, q = _mg_solve(ctx, R, Pose(p0 + np.array([0.0, 0.0, 0.004]) + R0 @ pl2, R0 @ Rl2), hq, tq, seed=_SQ["q_lift"])
            ctx.mark(skill="soap_back", event="plan", err_mm=round(e, 1))
            return [{**qq} for qq in _SQ["turn"][-2::-1]] + [_SQ["q_lift"], q]
        # "ret": back out along the wrap's approach line and up
        d = -np.asarray(Wm.R, float) @ np.asarray(_SQ["cw"].approach_local, float)
        v = SQ_RET[0] * d / max(np.linalg.norm(d), 1e-9) + np.array([0.0, 0.0, SQ_RET[1]])
        e, q = _mg_solve(ctx, R, Pose(np.asarray(Wm.p) + v, np.asarray(Wm.R)), hq, tq, seed=seed)
        ctx.mark(skill="soap_ret", event="plan", err_mm=round(e, 1), v_mm=np.round(1e3 * v, 1).tolist())
        return [{**q, **hq}]                                                          # an unclaimed hand relaxes (curls) and re-grasped the bottle
    return g


def make_squeeze():
    from _lib import finehand as FH
    from hoigenbench.skills.context import Status

    class SoapSqueeze(FH.JointPath):
        """Hold the turned bottle (arm on its knot) and raise the wrap's per-digit force targets x SQ_K for the step,
        then put them back (the regulator backs off above 1.8 x). E4: summed hand force >= 8 N over its holding force."""
        name = "soap_squeeze"

        def start(self, ctx):
            super().start(ctx)
            self.reg = ctx.blackboard["cylwrap"][SOAP]["reg"]
            self.tg0 = dict(self.reg.tg)
            self.reg.tg.update({d: SQ_K * v for d, v in self.tg0.items()})
            ctx.mark(skill=self.name, event="start", tg={d: round(v, 1) for d, v in self.reg.tg.items()})

        def step(self, ctx):
            st = super().step(ctx)
            if st is not Status.RUNNING:
                self.reg.tg.update(self.tg0)
                ctx.mark(skill=self.name, event="end", F=self.reg.row())
            return st
    return SoapSqueeze


def soap_steps(after):
    """R lane steps of the soap squeeze, the first after `after`; returns (steps, last)."""
    from _lib import cylwrap as CW
    from _lib import finehand as FH
    tr = ("R_arm", "trunk")
    jp = lambda ph, T, **kw: dict(knots=soap_knots(ph), T=T, stiff={"R_arm": 1.0}, claims=tr, **kw)   # noqa: E731
    stp = lambda c, n: c.blackboard.get("steps", {}).get(n)          # noqa: E731
    down = lambda c: stp(c, "R_sq_back") in ("done", "failed")         # noqa: E731
    st = [Step("R_sq_path", FH.JointPath(R, soap_cyl_knots, SQ_T["path"], stiff={"R_arm": 1.0}, claims=("R_arm", "R_hand", "trunk"), name="soap_path"), lane=R, after=after, overlap_s=0.0),
          Step("R_sq_grasp", CW.CylGrasp(R, SOAP, lambda c: _SQ["cw"], targets=SQ_CT, T=SQ_T.get("grasp", 0.6), hold_s=SQ_T.get("ghold", 0.25)), lane=R, after="R_sq_path", overlap_s=0.0),
          Step("R_sq_hold", CW.CylHold(R, SOAP), lane="R_hand", after="R_sq_grasp", until=down),
          Step("R_sq_lift", CW.LiftCheck(R, SOAP, slip_mm=9.0, frac=_f("WM_SQ_LFRAC", "0.6"), **jp("lift", SQ_T["lift"], hold_s=0.1, name="soap_lift")), lane=R, after="R_sq_grasp", overlap_s=0.0),
          Step("R_sq_turn", FH.JointPath(R, **jp("turn", SQ_T["turn"], hold_s=SQ_T["thold"], name="soap_turn")), lane=R, after="R_sq_lift", overlap_s=0.0),
          Step("R_sq_sq", make_squeeze()(R, **jp("sq", SQ_T["sq"], hold_s=0.05, name="soap_squeeze")), lane=R, after="R_sq_turn", overlap_s=0.0),
          Step("R_sq_back", FH.JointPath(R, **jp("back", SQ_T["back"], hold_s=0.15, name="soap_back")), lane=R, after="R_sq_sq", overlap_s=0.0),
          Step("R_sq_rel", CW.CylRelease(R, lambda c: _SQ["cw"], T=SQ_T["rel"]), lane=R, after="R_sq_back"),
          Step("R_sq_ret", FH.JointPath(R, soap_knots("ret"), SQ_T["ret"], stiff={"R_arm": 1.0}, claims=("R_arm", "R_hand", "trunk"), hold_s=0.05, name="soap_ret"), lane=R, after="R_sq_rel", overlap_s=0.0),
          Step("R_sq_settle", PT.HoldArm(R, until=soap_still, T=SQ_T.get("settle", 1.5), timeout_s=None), lane=R, after="R_sq_ret", overlap_s=0.0)]   # the cap close planned on a rocking bottle missed the tab
    return st, "R_sq_settle"


_SQS = {"n": 0}


def soap_still(c):
    """The bottle upright (< 1.5 deg) and still for 0.2 s (the cap close plans its tab path from the bottle's pose)."""
    Rm = np.asarray(c.scene.obj(SOAP).R, float)
    _SQS["n"] = _SQS["n"] + 1 if Rm[2, 2] > math.cos(math.radians(1.5)) else 0
    return _SQS["n"] * c.dt >= 0.2


def l_failed(c):
    """The first failed L step (None if none): the R chain then skips the scrub instead of waiting forever."""
    for n, v in c.blackboard.get("steps", {}).items():
        if n.startswith("L_") and v in ("failed", "skipped"):
            return n
    return None


from hoigenbench.skills.context import Skill as _Skill, Status as _Status  # noqa: E402


class SkipIf(_Skill):
    """Run `sk` unless cond(ctx) holds when the step starts; then DONE at once with a logged reason."""
    def __init__(self, sk, cond, why):
        self.sk, self.cond, self.why = sk, cond, why
        self.name = getattr(sk, "name", "skip_if"); self.claims = getattr(sk, "claims", ())

    def __getattr__(self, k):
        if k in ("sk", "cond", "why", "skip"):
            raise AttributeError(k)
        return getattr(self.sk, k)

    def start(self, ctx):
        r = self.cond(ctx)
        self.skip = bool(r)
        if self.skip:
            ctx.mark(skill="skip_if", event="skip", step=self.name, why=f"{self.why}: {r}")
            print(f"S11 SKIP {self.name}: {self.why}: {r}", flush=True)
        else:
            self.sk.start(ctx)

    def step(self, ctx):
        return _Status.DONE if self.skip else self.sk.step(ctx)


class Policy(PlanPolicy):
    def act(self, obs):
        a = super().act(obs)
        if "wand" in STAGES and self.ex is not None:
            import wand as WN
            try:
                WN.log(self.ex.ctx, obs, float(obs["t"])); WN.log_in(self.ex.ctx, obs, float(obs["t"]))
            except Exception:
                import traceback; print("LOGERR", traceback.format_exc()[-500:], flush=True)
        return a

    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        ctx.kin.sync(ctx.obs["mj_qpos"])
        if os.environ.get("WM_PROBE"):                                               # dev: plan-time probe script, then stop
            exec(open(os.environ["WM_PROBE"]).read(), {**globals(), "ctx": ctx, "info": info})
            return Plan()
        if "scdev" in STAGES:                                                         # DEV ONLY (snapshot resume at the scrub start): L holds, R scrubs
            from _lib import leanreach as LR
            _MG["tqw"] = {'Spine1_flex': 0.2202, 'Spine1_lat': 0.0, 'Spine1_rot': 0.0, 'Spine2_flex': 0.06109, 'Spine2_lat': 0.0, 'Spine2_rot': 0.0,
                          'Chest_flex': 0.03491, 'Chest_lat': 0.0, 'Chest_rot': 0.0}           # = LR.posture(flex=WET_LEAN) at t = 0 (probed)
            done = lambda c: c.blackboard.get("steps", {}).get("R_scrub") in ("done", "failed")   # noqa: E731
            return Plan(Step("L_hold", PT.HoldArm(L, until=done, hand=True, timeout_s=None), lane=L),
                        Step("R_scrub", make_rscrub()(), lane=R))
        R_SCEND = "R_cap_hover" if (CAP_EARLY and "cap" in STAGES and not EARLY) else "R_scrub"     # the L hold ends with R's scrub-window steps
        if "sqdev" in STAGES:                                                         # DEV ONLY (snapshot resume at R_cap_open): the scrub chain's cap / off / home
            globals()["SCRUB"] = True
        steps = lambda c: c.blackboard.get("steps", {})                               # noqa: E731
        st, last = [], None
        RGATE = "V_lift" if "wand" in STAGES else "R_repick" if (EARLY and SCRUB and not PAR) else ("R_lay" if (PAR and PAR_LAY1 and EARLY and SCRUB and not STAND) else "R_wet")                          # the step the L chain waits for
        # the L mug chain and the R faucet chain both claim the trunk (R_reach failed on the claim): the L chain runs
        # first (as in the dev snapshot: R idle), the R chain starts after its last step
        lfirst = ("L_home" if M_CYL else "L_mrel") if "mug2" in STAGES else ("L_mug1" if "mug" in STAGES else None)
        if "on" in STAGES:
            lev_up = LL.Lever(ctx, "faucet", s=LEVER_R)
            lp_up, reach_up = LL.planned_reach(R, lev_up, Q_ON, modes=("side", "pads", "point"), trunk=True, **({"reach_kw": UP_RKW} if UP_RKW else {}))   # UP_RKW e.g. {'T': 2.8} (trunk spike)
            if TAKEOFF is not None:   # _lib/jointtakeoff: elbow out before the hand rises (Chest-RightArm was 94.5 N at 0.53 s)
                from _lib import jointtakeoff as JT
                if lfirst and not M_RFIRST and not SCRUB:                            # the idle R arm sagged onto the chair (C3 0) while L worked
                    rgo = "L_msc" if SCRUB else lfirst                                # R starts once L holds the mug in front
                    st.append(Step("R_wait", PT.HoldArm(R, until=lambda c: steps(c).get(rgo) in ("done", "failed"), timeout_s=None), lane=R))
                st.append(Step("R_off", JT.JointTakeoff(R, **TAKEOFF), lane=R, **({"after": "R_wait", "overlap_s": 0.0} if lfirst and not M_RFIRST and not SCRUB else {})))
            if UP_TRAMP:                                                             # the reach trunk on a ramp
                reach_up = ramp_trunk(reach_up, R, UP_TRAMP["q"], UP_TRAMP["T"])
            st += [Step("R_reach", reach_up, lane=R, **({"after": "R_off", "overlap_s": 0.05} if TAKEOFF is not None else {})),
                   Step("R_lift", LL.LeverPush(R, lev_up, lp_up, Q_ON, LEV_PARTS, hold_s=0.1, drop=0.03, back=0.03,
                                               back_dir=(1.0, -0.3, 0.0), release_T=0.5), lane=R, after="R_reach")]
            last = "R_lift"
        if "wand" in STAGES:                                                         # v7: dish wand (wand.py)
            import wand as WN
            s_, last = WN.steps(ctx, last, globals()); st += s_
        if "wet" in STAGES:
            from _lib import pickplace as PP
            from _lib import leanreach as LR
            tqw = LR.posture(ctx, flex=WET_LEAN, base=LR.trunk_q(ctx))         # one cached lean for pick + place knots (no free trunk solve)
            kw = {"flip": False, "servo": False, "sync": True, "trunk_hold": {"pick": tqw, "place": tqw, **WET_TH}, "mid_obj": under_outlet, "T_reach": WET_REACH, "seek": WET_SEEK,
                  "via": (None if WET_VIA is None else (lambda c: np.asarray(sp_grasp(c)["c"]) + np.asarray(WET_VIA))),
                  "grip_load": WET_GRIP, "k_grip": 0.01, "squeeze_max": 0.008, "tip": TIP,
                  "keep_out_kw": {"containers": "exact", "table": False, "cross_body": True, "trunk": {"chair": True, "idle": "relax", "upper": True}},
                  "hover": WET_HOVER, "T_carry": WET_T, "v_down": WET_VDN, "effort": 1.0, "servo": True, **KW}
            if "wand" in STAGES:                                                     # v7: the wet wand back into its cup (toolservo on the measured tip)
                s_, last = WN.back_steps(ctx, last, pre="B1"); st += s_
            else:
                st.append(Step("R_wet", make_wet(PP)(R, SP, sp_grasp, sp_back, **kw), lane=R, after=last))
                last = "R_wet"
            if SCRUB and EARLY:                                                      # soap before the scrub (R alone; the L chain waits for R_repick)
                _MG["tqw"] = _SQ["tq"] = tqw
                _h1 = lambda aft: Step("R_h1", PT.HoldArm(R, until=lambda c: steps(c).get("L_mug1") in ("done", "failed"), timeout_s=None), lane=R, after=aft, overlap_s=0.0)   # noqa: E731  the trunk is L_mug1's until it ends
                if PAR and not PAR_LAY1:                                             # the hand held through L_mug1's trunk swing drags the sponge on the counter; the lay then fails
                    st.append(_h1(last)); last = "R_h1"
                if not STAND:
                    st.append(Step("R_lay", make_rlay()(), lane=R, after=last, overlap_s=0.0)); last = "R_lay"
                if PAR and PAR_LAY1:                                                 # UNTESTED: lay first (L_gate must then wait for R_lay), the empty hand held through L_mug1
                    st.append(_h1(last)); last = "R_h1"
                if "cap" in STAGES:
                    st.append(Step("R_cap_open", make_cap(LR.trunk_q(ctx), "open", tq_fn=lambda c: _MG["tqw"]), lane=R, after=last, overlap_s=0.0))
                    s_, last = soap_steps("R_cap_open"); st += s_
                    if not PAR:
                        st.append(Step("R_cap_close", make_cap(LR.trunk_q(ctx), "close", tq_fn=lambda c: _MG["tqw"]), lane=R, after=last)); last = "R_cap_close"
                        if CAP_RETRY:
                            st.append(Step("R_cap_close2", SkipIf(make_cap(LR.trunk_q(ctx), "close2", tq_fn=lambda c: _MG["tqw"]), cap_closed, "cap already closed"), lane=R, after=last)); last = "R_cap_close2"
                if "wand" in STAGES:
                    s_, last = WN.steps(ctx, last, globals(), pre="V", mode="scrub"); st += s_
                else:
                  st.append(Step("R_repick", make_wet(PP, repick=True)(R, SP, (sp_grasp2 if (STAND or LAY.get("rlean") is not None) else sp_grasp3), sp_back, **{**kw, "via": None, "T_reach": LAY["T_reach"], **LAY.get("kw", {})}), lane=R, after=last, overlap_s=0.0))
                last = last if "wand" in STAGES else "R_repick"
            if SCRUB and "wand" in STAGES:                                           # v7: inside pass with the wand, wand back in the cup, then wait for L
                st.append(Step("R_schold", PT.HoldArm(R, until=lambda c: steps(c).get("L_msc") in ("done", "failed") or l_failed(c), timeout_s=None), lane=R, after=last, overlap_s=0.0))
                s_, last = WN.scrub_steps(ctx, "R_schold", final="R_scrub")
                if SCC is not None:                                                  # the L rack chain (lift / turn / drop / home) runs while R holds the wand up; then R stands it back (one trunk owner at a time)
                    i3 = [x.name for x in s_].index("R_scout") + 1
                    s_.insert(i3, Step("R_h3", PT.HoldArm(R, until=lambda c: steps(c).get("L_home") in ("done", "failed") or (l_failed(c) and steps(c).get("L_home") in ("done", "failed")), timeout_s=None), lane=R, after="R_scout", overlap_s=0.0))
                    for x in s_:
                        if x.name == "B2_over":
                            x.after = "R_h3"
                for x in s_:                                                         # no mug held (an L step failed) -> skip the scrub, go on to the faucet
                    if x.name.startswith(("R_sc", "B2_")) or x.name == "R_scrub":
                        x.skill = SkipIf(x.skill, l_failed, "L chain failed")
                st += s_
                st.append(Step("R_wait2", PT.HoldArm(R, until=lambda c: steps(c).get(WAIT2_ON) in ("done", "failed") or l_failed(c), timeout_s=None), lane=R, after=last, overlap_s=0.0))
                last = "R_wait2"
            elif SCRUB:                                                                # the cap / lever-off wait for the L chain (both claim the trunk)
                st += [Step("R_schold", PT.HoldArm(R, until=lambda c: steps(c).get("L_msc") in ("done", "failed"), timeout_s=None), lane=R, after=last, overlap_s=0.0),
                       Step("R_scrub", make_rscrub()(), lane=R, after="R_schold", overlap_s=0.0)]
                if CAP_EARLY and "cap" in STAGES and not EARLY:                     # cap open in the scrub window (the L chain after it keeps its timing)
                    from _lib import finehand as FH
                    st += [Step("R_cap_open", make_cap(LR.trunk_q(ctx), "open", tq_fn=lambda c: _MG["tqw"]), lane=R, after="R_scrub", overlap_s=0.0),
                           Step("R_cap_hover", FH.JointPath(R, cap_hover_knots, CAP_HOVER_T, stiff={"R_arm": 1.0}, name="cap_hover"), lane=R, after="R_cap_open", overlap_s=0.0)]
                if PAR and EARLY and "cap" in STAGES:                               # cap close beside L's rack chain, on L's trunk (no trunk claim; same targets)
                    st.append(Step("R_h2", hold_arm(R, lambda c: steps(c).get("L_mback") in ("done", "failed")), lane=R, after="R_scrub", overlap_s=0.0))
                    cc = make_cap(LR.trunk_q(ctx), "close", tq_fn=lambda c: _MG["tq"]); cc.claims = (R + "_arm", R + "_hand")
                    st.append(Step("R_cap_close", cc, lane=R, after="R_h2", overlap_s=0.0))
                st.append(Step("R_wait2", PT.HoldArm(R, until=lambda c: steps(c).get("L_home") in ("done", "failed"), timeout_s=None), lane=R, after=st[-1].name, overlap_s=0.0))
                last = "R_wait2"
        elif "mid" in STAGES:
            st.append(Step("R_mid", Home(R, T=HOME_T, trunk=True, fresh_start=True, nom_blend=True), lane=R, after=last))
            last = "R_mid"
        if "cap" in STAGES:
            from _lib import leanreach as LR
            tq_home = LR.trunk_q(ctx) if "sqdev" not in STAGES else dict(SQ_TQB)      # sqdev: the official build-time trunk (probed)
            if not (CAP_EARLY and SCRUB):
                st.append(Step("R_cap_open", make_cap(tq_home, "open"), lane=R, after=last))
                last = "R_cap_open"
            if SQ_ON and not (EARLY and SCRUB):                                                                 # soap onto the sponge between cap open and close
                _SQ["tq"] = LR.posture(ctx, flex=CAP_LEAN, base=tq_home)             # = the cap stage's lean (no trunk move)
                s_, last = soap_steps(last)
                st += s_
            if not (EARLY and SCRUB):
                st.append(Step("R_cap_close", make_cap(tq_home, "close"), lane=R, after=last))
                last = "R_cap_close"
            if "off" in STAGES:
                st.append(Step("R_cap_back", make_cap(tq_home, "back"), lane=R, after=last))
                last = "R_cap_back"
        if "off" in STAGES:
            lev_dn = LL.Lever(ctx, "faucet", s=DN_S, direction=-1)
            lev_dn.axial = DN_AX
            lp_dn, reach_dn = LL.planned_reach(R, lev_dn, Q_OFF, modes=DN_MODES, label="leverpush_down", trunk=DN_TRUNK, yaws=DN_YAWS, tilts=DN_TILTS)
            if DN_JP:
                # the library Reach's straight path from under the lever ran the pinky into the spout (617 N): one
                # collision-checked joint-space spline (_lib/jointpath, every scene geom incl. the spout) via a point back
                # toward the person and up, arriving down / forward onto the push start
                from _lib import jointpath as JP
                reach_dn = JP.JointPathReach(R, lambda c: (dict(lp_dn(c).sol_start.targets), lp_dn(c).start, lp_dn(c).hand_q),
                                             T=DN_T, vias=DN_VIAS, pre=DN_PRE, allow=("water",),   # water particles scored as obstacles
                                             **({"chest": "trim", "start_pairs": "delta"} if DN_CH == "trim" else {}))
            elif "cap" in STAGES:                                                     # joint-space TipServo -> driver Reach
                from _lib import drvsync as DS
                reach_dn = DS.synced(reach_dn)
            st += [Step("R_dn_reach", reach_dn, lane=R, after=last, overlap_s=0.0),
                   Step("R_down", LL.LeverPush(R, lev_dn, lp_dn, Q_OFF, LEV_PARTS, hold_s=0.2, F_set=8.0,
                                               F_max=14.0, lead_max=0.15, press_in=0.006, settle_T=0.4, **DN_REL), lane=R,
                        after="R_dn_reach")]
            last = "R_down"
        if "mug" in STAGES:
            from _lib import pickplace as PP
            kw = {"flip": False, "sync": True, "trunk_hold": {"at": "both"}, "apex": 0.22, "grip_load": 3.0, "effort": 1.0,
                  "servo": True, **M_KW}
            loff = {}
            if M_LTO is not None:   # from the lap the pinch reach wedged the L upper arm on the chest (126 N, 0.5 s > 50 N): elbow out first (_lib/jointtakeoff)
                from _lib import jointtakeoff as JT
                st.append(Step("L_off", JT.JointTakeoff(L, **M_LTO), lane=L))
                loff = {"after": "L_off", "overlap_s": 0.05}
            if M_RFIRST and "home" in STAGES and not loff:   # R chain first (as tuned in dev runs), the L mug chain after R_home (R_reach after the L chain failed)
                loff = {"after": "R_home", "overlap_s": 0.0}
            if SCRUB:   # R on + wet first; the L pick then starts from a different trunk (33 mm off): a dev run's trunk postures, fixed
                D = math.pi / 180
                kw["trunk_hold"] = {"pick": {k_: v * D for k_, v in M_TPICK.items()}, "place": {k_: v * D for k_, v in M_TPLACE.items()}}
                if M_TLEAD is not None:                                             # (fault b, chest rot 49.8 deg/s at 15.7 s): the pick lean starts earlier
                    kw["trunk_hold"]["lead"] = M_TLEAD
                if M_LHOV is not None:
                    from _lib import jointpath as JPL
                    hv = dict(M_LHOV); hp = np.asarray(hv.pop("p"), float); ht0 = float(hv.pop("t0"))

                    def l_hover(c, hp=hp):
                        e, q = _mg_solve(c, L, Pose(hp, np.asarray(c.kin.wrist(L).R, float)), {}, {})
                        c.mark(skill="l_hover", event="plan", err_mm=round(e, 1))
                        return {n: v for n, v in q.items()}, Pose(hp, np.asarray(c.kin.wrist(L).R, float)), {}
                    st.append(Step("L_gate0", PT.Wait(1e6, until=lambda c, t0=ht0: c.t >= t0 or steps(c).get(RGATE) in ("done", "failed")), lane=L))
                    st.append(Step("L_off", JPL.JointPathReach(L, l_hover, **{"allow": ("water",), "margin": 0.012, "chest": "trim", "start_pairs": "delta", **hv}), lane=L, after="L_gate0", overlap_s=0.0))
                st.append(Step("L_gate", (hold_arm(L, lambda c: steps(c).get(RGATE) in ("done", "failed")) if M_LHOV is not None else PT.Wait(1e6, until=lambda c: steps(c).get(RGATE) in ("done", "failed"))), lane=L, **({"after": "L_off", "overlap_s": 0.0} if M_LHOV is not None else {})))
                loff = {"after": "L_gate", "overlap_s": 0.0}
            if M_PVIA is not None:
                kw["via"] = lambda c: np.asarray(M_PVIA, float)
            if M_PTR is not None:
                kw["T_reach"] = M_PTR
            if M_TOE is not None:                                                   # toe-first set-down (no drop)
                kw["hover"] = {**_TOE, **M_TOE}["hover"]
            st.append(Step("L_mug1", (toe_pp(PP, L, MUG, mug_rim, mug_spot, **kw) if M_TOE is not None else PP.PinchPickPlace(L, MUG, mug_rim, mug_spot, **kw)), lane=L, **loff))   # after R_lift (R held at the lever) the L wrap knots were 110 mm off
        if "mug2" in STAGES:
            from hoigenbench.skills.grasp import WrapGrasp, Hold, Release
            from _lib import finehand as FH
            from _lib import leanreach as LR
            _MG["tq"] = LR.posture(ctx, flex=M_FLEX, base=LR.trunk_q(ctx))         # ONE cached lean (never per knot)
            if SCRUB:
                _MG["tqw"] = LR.posture(ctx, flex=WET_LEAN, base=LR.trunk_q(ctx))
                if PAR:
                    _MG["tq_pre"] = _MG["tqw"]
                if SCC is not None and SCC.get("tr"):                                # rotating the trunk to the scrub lean WHILE the L wrap held the mug on the counter dragged it 4.9 cm (lifted 2.6 cm):
                    import wand as WN                                                  # the whole L chain (wrap, press, scrub hold, lift, turn, drop) now uses the scrub trunk, reached during the free-hand approach
                    fl_, la_, ro_ = SCC["tr"]
                    _MG["tq_pre"] = WN.ST["tq_scrub"] = LR.posture(ctx, flex=fl_, lat=la_, rot=ro_, base=WN.ST["tq"])
            mo = ctx.scene.obj(MUG)
            mwrap = ctx.hands[L].shape("wrap", radius=mo.radius_at(M_WH), obj=mo, thumb="body")
            stp = lambda c, n: c.blackboard.get("steps", {}).get(n)          # noqa: E731
            placed = lambda c: stp(c, "L_mdrop") in ("done", "failed")         # noqa: E731
            aft = {"after": "L_mug1", "overlap_s": 0.0} if "mug" in STAGES else {}
            if "mug" not in STAGES and SCRUB:                                      # v9: the mug on the counter, no basin pick: hover, then wrap after RGATE
                if M_LHOV is not None:
                    from _lib import jointpath as JPL
                    hv = dict(M_LHOV); hp = np.asarray(hv.pop("p"), float); ht0 = float(hv.pop("t0"))

                    def l_hover(c, hp=hp):
                        e, q = _mg_solve(c, L, Pose(hp, np.asarray(c.kin.wrist(L).R, float)), {}, {})
                        c.mark(skill="l_hover", event="plan", err_mm=round(e, 1))
                        return {n: v for n, v in q.items()}, Pose(hp, np.asarray(c.kin.wrist(L).R, float)), {}
                    st.append(Step("L_gate0", PT.Wait(1e6, until=lambda c, t0=ht0: c.t >= t0 or steps(c).get(RGATE) in ("done", "failed")), lane=L))
                    st.append(Step("L_off", JPL.JointPathReach(L, l_hover, **{"allow": ("water",), "margin": 0.012, "chest": "trim", "start_pairs": "delta", **hv}), lane=L, after="L_gate0", overlap_s=0.0))
                st.append(Step("L_gate", (hold_arm(L, lambda c: steps(c).get(RGATE) in ("done", "failed")) if M_LHOV is not None else PT.Wait(1e6, until=lambda c: steps(c).get(RGATE) in ("done", "failed"))), lane=L, **({"after": "L_off", "overlap_s": 0.0} if M_LHOV is not None else {})))
                aft = {"after": "L_gate", "overlap_s": 0.0}
            if "mug" in STAGES and M_CYL:                                         # planned at the release, the mug still rocking (14 deg): knots 40 mm off
                _st = {"n": 0}

                def settled(c):
                    Rm = np.asarray(c.scene.obj(MUG).R, float)
                    _st["n"] = _st["n"] + 1 if Rm[2, 2] > math.cos(math.radians(1.0)) else 0
                    return _st["n"] * c.dt >= 0.25
                st.append(Step("L_msettle", PT.Wait(1.5, until=settled), lane=L, **aft))
                aft = {"after": "L_msettle", "overlap_s": 0.0}
            arm_tr = ("L_arm", "trunk")
            if M_CYL:
                from _lib import cylwrap as CW
                jp = lambda ph, T, **kw: dict(knots=mug_carry_knots(ph), T=T, stiff={"L_arm": 1.0}, claims=arm_tr, **kw)   # noqa: E731
                st += [Step("L_mpath", FH.JointPath(L, mug_cyl_knots, M_T["path"], stiff={"L_arm": 1.0}, claims=("L_arm", "L_hand", "trunk"), name="mug_cyl_path"), lane=L, **aft),
                       Step("L_mseat", FH.JointPath(L, mug_cyl_final, M_T.get("seat", 0.6), stiff={"L_arm": 1.0}, claims=("L_arm", "L_hand", "trunk"), hold_s=0.15, name="mug_cyl_seat"),
                            lane=L, after="L_mpath", overlap_s=0.0),
                       Step("L_mgrasp", CW.CylGrasp(L, MUG, lambda c: _MG["cw"], targets=M_CT), lane=L, after="L_mseat", overlap_s=0.0, on_fail=Skip()),
                       Step("L_mhold", CW.CylHold(L, MUG, targets=M_CT), lane="L_hand", after="L_mgrasp", until=placed),
                       Step("L_mlift", (FH.JointPath(L, **jp("lift", SCC.get("Tp", 0.6), hold_s=0.2, name="mug_press")) if SCC is not None else CW.LiftCheck(L, MUG, **jp("lift", M_T["lift"], hold_s=M_T["hold"], name="mug_lift"))), lane=L, after="L_mgrasp", overlap_s=0.0, on_fail=Skip()),
                       *([Step("L_msc", FH.JointPath(L, **jp("sc", SC_T["sc"], hold_s=0.3, name="mug_sc")), lane=L, after="L_mlift", overlap_s=0.0),
                          Step("L_mschold", PT.HoldArm(L, until=(lambda c: steps(c).get("R_scout" if SCC is not None else R_SCEND) in ("done", "failed", "skipped") or (PAR and _MG.get("scrub_done"))), hand=False, timeout_s=None), lane=L, after="L_msc", overlap_s=0.0),
                          *([Step("L_rinse", FH.JointPath(L, _nt(mug_carry_knots("rinse")), RINSE["T"], stiff={"L_arm": 1.0}, claims=("L_arm",), hold_s=RINSE["hold"], name="mug_rinse"), lane=L, after="L_mschold", overlap_s=0.0),
                             Step("L_rhold", PT.HoldArm(L, until=lambda c: steps(c).get("R_scrub") in ("done", "failed"), hand=False, timeout_s=None), lane=L, after="L_rinse", overlap_s=0.0)] if PAR else []),
                          Step("L_mback", (CW.LiftCheck(L, MUG, **jp("back", SC_T["back"], hold_s=0.2, name="mug_back")) if SCC is not None else FH.JointPath(L, **jp("back", SC_T["back"], hold_s=0.2, name="mug_back"))), lane=L, after="L_rhold" if PAR else "L_mschold", overlap_s=0.0, **({"on_fail": Skip()} if SCC is not None else {})),
                          *([Step("L_rinse", FH.JointPath(L, **jp("rinse", RINSE["T"], hold_s=RINSE["hold"], name="mug_rinse")), lane=L, after="L_mback", overlap_s=0.0)] if (SCC is not None and SCC.get("rinse", True) and not PAR) else [])] if SCRUB else []),
                       Step("L_minv", FH.JointPath(L, **jp("turn", M_T["turn"], hold_s=M_T.get("ihold", 0.05), name="mug_turn")), lane=L, after=("L_rinse" if (SCC is not None and SCC.get("rinse", True) and not PAR) else "L_mback") if SCRUB else "L_mlift", overlap_s=0.0),
                       Step("L_mdrop", ((touch_pivot(FH.JointPath(L, **jp("drop", M_T["drop"], hold_s=0.2, name="mug_drop")), F=M_DROP.get("F", 0.5), **M_PIV) if M_PIV is not None else
                                         touch_hold(FH.JointPath(L, **jp("drop", M_T["drop"], hold_s=0.2, name="mug_drop")), F=M_DROP.get("F", 0.5))) if M_DROP
                                        else FH.JointPath(L, **jp("drop", M_T["drop"], hold_s=0.2, name="mug_drop"))), lane=L, after="L_minv", overlap_s=0.0),
                       Step("L_mrel", CW.CylRelease(L, lambda c: _MG["cw"]), lane=L, after="L_mdrop")]
                if M_CLEAR:
                    st.append(Step("L_mclear", FH.JointPath(L, mug_clear_knots, M_CLEAR.get("T", 0.7), stiff={"L_arm": 1.0}, claims=("L_arm", "L_hand", "trunk"), hold_s=0.05, name="mug_clear"),
                                   lane=L, after="L_mrel", overlap_s=0.0))
                for x in st:                                                        # after a failed wrap / lift the L chain skips to L_home (logged)
                    if x.name in ("L_mhold", "L_mlift", "L_msc", "L_mschold", "L_mback", "L_rinse", "L_minv", "L_mdrop", "L_mrel", "L_mclear") and x.lane in (L, "L_hand"):
                        x.skill = SkipIf(x.skill, l_failed, "L wrap / lift failed")
                from _lib import jointhome as JH                                    # without it the hand stayed on the racked mug (X5 lost)
                _lg = "L_mclear" if M_CLEAR else "L_mrel"
                st.append(Step("L_home", JH.JointHome(L, gate=_lg, trunk=True, retreat=(None if M_CLEAR else mug_retreat), retreat_m=(0.0 if M_CLEAR else float(np.hypot(*M_RET))), scene=("mug",), **({"lands": LH_LANDS} if LH_LANDS else {})),
                               lane=L, after=_lg, overlap_s=0.0))
            st += [] if M_CYL else [Step("L_mpath", FH.JointPath(L, mug_wrap_knots(mwrap), M_T["path"], stiff={"L_arm": 1.0}, claims=("L_arm", "L_hand", "trunk"),
                                                name="mug_wrap_path"), lane=L, **aft),
                   Step("L_mgrasp", WrapGrasp(L, MUG, mwrap, **eval(os.environ.get("WM_M_WG", "{'palm_first': False, 'grip': 1.0, 'grip_thumb': 1.0, 'squeeze': 2.0}"))), lane=L, after="L_mpath", overlap_s=0.0),
                   Step("L_mhold", Hold(L, MUG, mwrap, mass_kg=0.33, lose_s=1e6), lane="L_hand", after="L_mgrasp", until=placed),
                   Step("L_mlift", FH.JointPath(L, mug_carry_knots("lift"), M_T["lift"], hold_s=M_T["hold"], stiff={"L_arm": 1.0}, claims=arm_tr,
                                                name="mug_lift"), lane=L, after="L_mgrasp", overlap_s=0.0),
                   Step("L_minv", FH.JointPath(L, mug_carry_knots("turn"), M_T["turn"], stiff={"L_arm": 1.0}, claims=arm_tr, name="mug_turn"),
                        lane=L, after="L_mlift", overlap_s=0.0),
                   Step("L_mdrop", FH.JointPath(L, mug_carry_knots("drop"), M_T["drop"], hold_s=0.2, stiff={"L_arm": 1.0}, claims=arm_tr,
                                                name="mug_drop"), lane=L, after="L_minv", overlap_s=0.0),
                   Step("L_mrel", Release(L, MUG, mwrap, back_off=0.04, up=0.03), lane=L, after="L_mdrop")]
        if "home" in STAGES:
            if HOME_JH:   # the library Home grazed the trunk (Chest-RightArm 176 N, Spine2-RightHand 62 N): planned joint path home
                from _lib import jointhome as JH
                st.append(Step("R_home", JH.JointHome(R, gate=last, trunk=True, retreat="up", scene=("faucet_spout", "faucet_lever")), lane=R, after=last))
            else:
                st.append(Step("R_home", Home(R, T=HOME_T, trunk=True, fresh_start=True, nom_blend=True), lane=R, after=last, overlap_s=0.2))
        if PAR:                                                                  # pre-scrub L steps: arm only, on the wet lean R's steps hold
            for s_ in st:
                if s_.name in ("L_mpath", "L_mseat", "L_mlift", "L_msc"):
                    s_.skill.knots_fn = _nt(s_.skill.knots_fn)
                    s_.skill.claims = tuple(x for x in s_.skill.claims if x != "trunk")
        return Plan(*st)
