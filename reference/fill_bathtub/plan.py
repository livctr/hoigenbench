"""Reference plan for fill_bathtub (task v2), 2026-11-22.

Lineage: RimReach / RimRise (hoigenbench/skills/_lib/rimreach.py) -> the drain config -> a chained contact-only rig
-> the chain as a Policy through the official runner (94.58, E1-E6, audit OK) -> this file (the same chain with
frozen constants, scene-relative points, a docstring; dev-only variants that skip standing up between drain and faucet).

    python reference/run_ref.py fill_bathtub reference/fill_bathtub/plan.py runs/fill_bathtub [--start h1]

Reads only `info` (scene constants: tub rim height and interior corner, trip lever pivot / rest direction, faucet handle
pose; scene geoms by NAME for the planner's keep-outs, on the policy's own kinematic model), `obs` (stance_ref, the
faucet lever angle `tub_faucet_q` and the water level `tub_water_level_m`, both of which the person sees) and the policy's
private kinematic model (ctx.kin). Every arm / trunk / leg target comes from IK (RimReachPlanner: whole-body posture,
feet planted, keep-outs against the tub and the body itself) on points built from those constants; hand shapes are
constants. No simulator state, hooks, welds, teleports or assist. Within a skill the motion is one minimum-jerk sweep
per segment (joint-space arc-length pacing through the IK waypoints); hand shapes and the support arm's stiffness are
blended in, never stepped.

Approach (standing at the tub's apron, feet (-0.47, -0.25) by task.yaml; the drain-end wall is on the person's left):
  1. drain_reach (RimReach, L reaches, R supports): the right palm goes onto the rim (support, stiffness 0.3 so it
     carries about the arm's weight), the body leans 15 mm over it, the left hand reaches over the rim and down with the
     index and middle fingers extended (pads up) to 10 mm under the trip lever's working point (28 mm out from the
     pivot), arm-only corrections from the measured posture, then the index lifts the lever 50 mm (it flips up through
     its 40 deg travel; the plunger seats, E1), holds it, and slides out from under it.
  2. drain_rise (RimRise): back out over the rim along the stored path, the lean undone, the hand opened; a 0.6 s pause.
  3. faucet_on (FaucetPush): the R palm is lifted onto the rim again, the left index (pointed, other fingers curled,
     thumb relaxed beside them) comes 50 mm off the faucet lever's near side, in, onto it; arm-only corrections;
     then the index orbits with the lever about the valve axis (85 mm out, 10 mm behind the contact side) from the
     MEASURED angle to qon in 15-deg knots (warm, E2/E3), and backs off 50 mm. on_rise: back to the stance.
  4. wait_level: stand still watching the level until lgo (the person sees the water at the depth they want).
  5. faucet_off (FaucetPush, the same from standing): planned from the measured lever angle down to qoff (water off,
     E5), then off_rise and a 3 s hold (E6: wrists home, stance kept).

Tried and not adopted (official start, --max-seconds 40): going from the raised trip
lever straight to the faucet without standing up (direct=1; FaucetFromDrain) would cut onset -> faucet-on from 23.0 s
to 13.9 s (M3 0 -> 1.84/3), but: rsup=0 (R palm left on the rim) -> R upper arm 22 mm into the chest, 49 N on the faucet
lever, a 2.95 m/s wrist flick on the rise, head bent down by the faucet; rsup=1 (R palm re-placed) -> stance lost at
18.5 s (step_side); rsup=2 (via the over-the-rim posture, Tfd 3.2) -> gentle push (17 N), balance kept, but the R arm
21 mm into the chest (the library's self keep-out covers the reach arm only); + supko=1 (SupSelfPlanner: R arm vs trunk
keep-out) full run 86.42: R arm clear, M3 1.55/3, but the open-loop orbit overshot to ~232 deg (43.6 C, no E3).
Kept as dev options only (FB_DEV=1 FB_KV="direct=1 rsup=2 Tfd=3.2"); a successor could add lever-angle feedback to the
orbit (stop at the measured qon) and retry.

Chosen constants (frozen in DEFAULTS; a dev override `FB_KV="k=v ..."` is read only when FB_DEV=1):
  drain (the drain seated 4/4 in the rig's runs):
    rc 0.028     m from the pivot along the lever's rest direction to the finger's working point (lever starts 12 mm out;
                 the 22 mm lever's middle-to-end: lifts with a short moment arm without slipping off the tip)
    gap 0.010    m below the lever's underside at the end of the reach (the finger arrives without touching it)
    dz 0.050     m lift: more than the lever's 40-deg arc at 28 mm (19 mm) + finger compliance, so it flips fully up
    sx -0.30, sy 0.045  m: the R palm's rim point (x 0.17 m to the right of the feet centre,
                 body-relative; y on the 40 mm rim, moved with the tub by SH) + 18 mm above the rim top
                 (palm thickness); sup_up 60 mm above it (the palm comes down onto the rim); sxf -0.32 for the faucet
    L-hand vias (official-frame, moved with the tub): (lever x + 0.03, 0.06, 0.72) over the apron, (+0.02, 0.22, 0.56)
                 over the rim, (+v3x, 0.30, lever z) inside the tub at the lever's height; release (+0.04, 0.30, lift
                 + 0.01): the finger slides out from under the raised lever toward the person
    v3x 0.015    m: x offset of the third (over-the-rim, low) knot from the lever point, keeps the forearm off the end wall
    T0 5.0 s     the four-knot reach over the rim (lean, support, reach down 0.4 m); n 4 waypoints per knot leg
    lean 0.015   m COM ahead of the quiet reference (balance v2 senses the support hand's load)
    ko 0.025, sm 0.012, hm 0.012  m keep-out margins: body-tub, body-body, reach hand-shell
    ci 4         arm-only corrections (0.6 s each) after the reach (errors 34 -> 8-13 mm in F2)
    finger shapes: index / middle MCP 35, PIP 15, DIP 10 deg (pads up under the lever); ring / little curled
                 (60 / 70 / 45); thumb MCP 30, IP 20 deg (relaxed, inside the anatomical windows of hand v3)
  faucet:
    fdx -0.020   m: the orbit axis 20 mm toward the wall from the handle's reference point (the rig's value)
    rf 0.085     m: the finger's radius on the 110 mm lever (most of its length: a long moment arm, still on the lever)
    sf 0.010     m: the finger centre this far behind the lever on the pushing side, so it keeps pressing through the
                 orbit (the rig's value; its earlier default was 0.014)
    qon 202      deg: the warm setting (temp = 15 + 34 (q - 30) / 240 = 39.4 C on the 270-deg arc; X3's warm band)
    qoff 4       deg: the off stop (the valve shuts below on_deg 30; the push overshoots toward the 0 stop)
    qstep 15     deg per orbit knot; Ts 3.2 s for the whole orbit (~60 deg/s, a calm single-finger push)
    out 0.050    m: the finger starts / ends 50 mm out from the wall-side approach point
    Tf 3.5 s     the approach from standing (R palm re-placed on the rim, finger 0.4-0.5 m)
    pw 2.0       weight of the finger-into-the-wall orientation term (index along -x)
    leanf 0.010  m lean for the faucet from standing; cif 3 corrections before the orbit
    finger shape: index MCP 8, PIP 8, DIP 5 deg (pointed); middle / ring / little curled (85 / 95 / 63); thumb MCP 30,
                 IP 20 deg, CMC not commanded (official run: CMC flex 46 / abd 26 / opp 6 deg, inside hand v3's windows;
                 the thumb hangs relaxed in front of the palm, not tucked onto the middle finger)
  rises / waits:
    Tu 6.0 s (drain_rise: 0.4 m back out over the rim, unhurried), Tuf 4.5 s (the rises from the faucet), pause 0.6 s
    lgo 0.1475   m: the level the person waits for (15 cm target; the hook's level keeps rising ~0.25 cm while the
                 lever travels back from Q_ON past on_deg)
    tmax 700 s   give-up time for the wait (18 L/min fills 15 cm in ~420 s)
  dev only: direct 0 / rsup 0 / supko 1 (see "Tried"), Tfd 2.6 s (direct approach time)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from hoigenbench.skills._lib import rimreach as RR
from hoigenbench.skills.context import Status

DEFAULTS = {"rc": 0.028, "gap": 0.010, "dz": 0.050, "sx": -0.30, "sy": 0.045, "v3x": 0.015, "T0": 5.0, "n": 4,
            "lean": 0.015, "ko": 0.025, "sm": 0.012, "hm": 0.012, "ci": 4, "Tu": 6.0, "pause": 0.6,
            "fdx": -0.020, "rf": 0.085, "sf": 0.010, "qon": 202.0, "qoff": 4.0, "qstep": 15.0, "out": 0.05,
            "pw": 2.0, "sxf": -0.32, "Tf": 3.5, "Tfd": 2.6, "nf": 3, "Ts": 3.2, "leanf": 0.010, "cif": 3,
            "Tuf": 4.5, "lgo": 0.1475, "tmax": 700.0, "direct": 0, "rsup": 0, "supko": 1}
KV = dict(DEFAULTS)
if os.environ.get("FB_DEV") == "1":
    KV.update({k: float(v) for k, v in (a.split("=", 1) for a in os.environ.get("FB_KV", "").split() if "=" in a)})
g = KV.__getitem__
D = math.radians
SHELL = ("tub_apron", "tub_end_l", "tub_wall_l", "tub_overflow_plate", "tub_spout", "tub_faucet_plate", "tub_faucet_hubg")


class _Hold:
    """Keep the current targets for `secs`."""
    name, claims = "hold", ()

    def __init__(self, secs):
        self.secs = float(secs)

    def start(self, ctx):
        self.t0 = float(ctx.t)

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.secs else Status.RUNNING


class WaitLevel:
    """Stand still until the water (obs extra tub_water_level_m: the level the person watches) reaches `lvl`."""
    claims = ()

    def __init__(self, lvl, tmax, name="wait_level"):
        self.lvl, self.tmax, self.name = lvl, tmax, name

    def start(self, ctx):
        self.t0 = float(ctx.t)

    def step(self, ctx):
        e = ctx.obs["extra"]
        return Status.DONE if float(e["tub_water_level_m"]) >= self.lvl or ctx.t - self.t0 > self.tmax else Status.RUNNING


def build_skills(info):
    C = info["constants"]["objects"]
    rim_z = info["constants"]["bathtub"]["rim_z"]
    lo = info["constants"]["bathtub"]["interior_world"]["lo"]
    # the hand-tuned points below are written in the official scene (tub interior corner x -0.72 / y 0.04, rim 0.43 m);
    # SH moves them with the tub (zero at the official start); x of the support palm stays body-relative (feet fixed)
    SH = np.array([lo[0] + 0.72, lo[1] - 0.04, rim_z - 0.43])
    # ---------------- 1. drain: the left index lifts the trip lever ----------------
    TL = C["tub_stopper"]["trip_lever"]
    piv, rest = np.array(TL["pivot_world"]), np.array(TL["rest_dir_world"])
    lev_pt = piv + np.array([0.012, 0, 0]) + (g("rc") - 0.012) * rest
    pre = np.array([lev_pt[0], lev_pt[1], lev_pt[2] - 0.005 - g("gap")])
    lift = pre + np.array([0, 0, g("dz")])
    release = np.array([pre[0] + 0.04, 0.30 + SH[1], lift[2] + 0.01])
    sup_on = np.array([g("sx"), g("sy") + SH[1], rim_z + 0.018])
    sup_up = sup_on + np.array([0, 0, 0.06])
    POSE_X = {**{f"L_{f}_mcp_flex": D(35) for f in ("index", "middle")}, **{f"L_{f}_pip_flex": D(15) for f in ("index", "middle")},
              **{f"L_{f}_dip_flex": D(10) for f in ("index", "middle")},
              **{f"L_{f}_mcp_flex": D(60) for f in ("ring", "little")}, **{f"L_{f}_pip_flex": D(70) for f in ("ring", "little")},
              **{f"L_{f}_dip_flex": D(45) for f in ("ring", "little")}, "L_thumb_mcp_flex": D(30), "L_thumb_ip_flex": D(20)}
    R_CMD = {**{f"R_{f}_mcp_flex": D(10) for f in ("index", "middle", "ring", "little")},
             **{f"R_{f}_curl": D(12) for f in ("index", "middle", "ring", "little")}}
    # the curl actuator drives PIP + DIP (DIP = 2/3 PIP coupling): curl = PIP (1 + 0.4 * 2/3)
    CMD_X = {**{f"L_{f}_mcp_flex": D(35) for f in ("index", "middle")}, **{f"L_{f}_curl": D(15) * (1 + 0.4 * 2 / 3) for f in ("index", "middle")},
             **{f"L_{f}_mcp_flex": D(60) for f in ("ring", "little")}, **{f"L_{f}_curl": D(70) * (1 + 0.4 * 2 / 3) for f in ("ring", "little")},
             "L_thumb_mcp_flex": D(30), "L_thumb_ip_flex": D(20), **R_CMD}
    SUP_OR = {"body": "RightHand", "local": [-1.0, 0, 0], "world": [0, 1.0, 0], "w": 1.5}
    orient_x = [{"body": "LeftHandIndex4", "local": [0, 0, -1.0], "world": [0, 0, 1.0], "w": 3.0},
                {"body": "LeftHandIndex4", "local": [1.0, 0, 0], "world": [0, 1.0, 0], "w": 2.0}, SUP_OR]
    n_d = int(g("n"))
    segs_d = [{"knots": [{"L": [pre[0] + 0.03, 0.06 + SH[1], 0.72 + SH[2]], "R": sup_up.tolist()},
                         {"L": [pre[0] + 0.02, 0.22 + SH[1], 0.56 + SH[2]], "R": sup_on.tolist()},
                         {"L": [pre[0] + g("v3x"), 0.30 + SH[1], pre[2]]},
                         {"L": pre.tolist()}], "T": g("T0"), "n": n_d},
              {"knots": [{"L": lift.tolist()}], "T": 0.9, "dwell": 0.6, "n": 4}]
    if not g("direct"):
        segs_d.append({"knots": [{"L": release.tolist()}], "T": 1.0, "dwell": 0.2, "n": 3})
    KW = dict(lean=g("lean"), ko_margin=g("ko"), self_margin=g("sm"), hand_margin=g("hm"),
              correct_after=0, corr_iters=int(g("ci")), corr_gain=0.8, support_stiff=0.3,
              scene_geoms=list(SHELL) + ["tub_faucet_lever"])
    rr_d = RR.RimReach(segs_d, "L", "R", point=("LeftHandIndex4_pad", [0, 0, 0]), orient=orient_x, hand_pose=POSE_X,
                       hand_cmd=CMD_X, hand_scene=list(SHELL) + ["tub_faucet_lever"], name="drain_reach", **KW)
    # ---------------- 2/5. faucet: a finger orbit about the valve axis ----------------
    FC = C["tub_faucet"]
    A = np.array(FC["handle_pose0"]["pos"], float) + [g("fdx"), 0, 0]
    R_F, S_F = g("rf"), g("sf")
    Q_ON, Q_OFF, STEP = g("qon"), g("qoff"), g("qstep")
    dq = lambda q: np.array([0.0, math.sin(D(q)), -math.cos(D(q))])     # lever direction at angle q (0 = down)
    tq = lambda q: np.array([0.0, math.cos(D(q)), math.sin(D(q))])      # its tangent (+ = opening)
    OUT = np.array([g("out"), 0, 0])
    POSE_P = {"L_index_mcp_flex": D(8), "L_index_pip_flex": D(8), "L_index_dip_flex": D(5),
              **{f"L_{f}_mcp_flex": D(85) for f in ("middle", "ring", "little")},
              **{f"L_{f}_pip_flex": D(95) for f in ("middle", "ring", "little")},
              **{f"L_{f}_dip_flex": D(63) for f in ("middle", "ring", "little")}, "L_thumb_mcp_flex": D(30), "L_thumb_ip_flex": D(20)}
    CMD_P = {"L_index_mcp_flex": D(8), "L_index_curl": D(8) * (1 + 0.4 * 2 / 3),
             **{f"L_{f}_mcp_flex": D(85) for f in ("middle", "ring", "little")},
             **{f"L_{f}_curl": D(95) * (1 + 0.4 * 2 / 3) for f in ("middle", "ring", "little")},
             "L_thumb_mcp_flex": D(30), "L_thumb_ip_flex": D(20), **R_CMD}
    orient_p = [{"body": "LeftHandIndex4", "local": [1.0, 0, 0], "world": [-1.0, 0, 0], "w": g("pw")}, SUP_OR]
    sup_f = np.array([g("sxf"), g("sy") + SH[1], rim_z + 0.018])
    nf = int(g("nf"))

    def contact(q, sgn, s=S_F):
        return A + R_F * dq(q) - sgn * s * tq(q)

    def orbit_segs(q0, q1):
        """The orbit from q0 to q1 in STEP knots, then 50 mm back out."""
        sgn = 1.0 if q1 > q0 else -1.0
        qs = list(np.arange(q0, q1, sgn * STEP)[1:]) + [q1]
        return [{"knots": [{"L": contact(q, sgn).tolist()} for q in qs], "T": g("Ts"), "dwell": 0.2, "n": 1},
                {"knots": [{"L": (contact(q1, sgn, 0.03) + OUT).tolist()}], "T": 0.8, "dwell": 0.1, "n": 2}]

    def faucet_segs(q0, q1):
        """From standing: R palm lifted onto the rim, finger 50 mm out, in, onto the lever; then the orbit."""
        sgn = 1.0 if q1 > q0 else -1.0
        return [{"knots": [{"L": (contact(q0, sgn, 0.05) + OUT).tolist(), "R": (sup_f + [0, 0, 0.06]).tolist()},
                           {"L": (contact(q0, sgn, 0.05) + OUT * 0.3).tolist(), "R": sup_f.tolist()},
                           {"L": contact(q0, sgn, 0.035).tolist()}], "T": g("Tf"), "n": nf}] + orbit_segs(q0, q1)

    def faucet_segs_direct(q0, q1):
        """From the raised trip lever: one sweep out from under it, up, 50 mm out, in, onto the faucet lever; the R palm
        keeps its place on the rim."""
        sgn = 1.0 if q1 > q0 else -1.0
        r_up, r_on = ({"R": (sup_f + [0, 0, 0.06]).tolist()}, {"R": sup_f.tolist()}) if g("rsup") else ({}, {})
        over = [{"L": [pre[0] + 0.03, 0.06 + SH[1], 0.72 + SH[2]], "R": sup_up.tolist()}] if g("rsup") >= 2 else []
        return [{"knots": [{"L": release.tolist()}] + over + [
                           {"L": (contact(q0, sgn, 0.05) + OUT).tolist(), **r_up},
                           {"L": (contact(q0, sgn, 0.05) + OUT * 0.3).tolist(), **r_on},
                           {"L": contact(q0, sgn, 0.035).tolist()}], "T": g("Tfd"), "n": nf}] + orbit_segs(q0, q1)

    KWF = dict(KW, lean=g("leanf"), correct_after=0, corr_iters=int(g("cif")),
               scene_geoms=list(SHELL) + ["tub_faucet_lever"])

    class FaucetPush(RR.RimReach):
        """Plans its orbit at start from the MEASURED lever angle (obs extra), as a person sees where the handle is."""
        seg_fn = staticmethod(faucet_segs)

        def __init__(self, target, name, **kw):
            super().__init__([], "L", "R", point=("LeftHandIndex4_pad", [0, 0, 0]), orient=orient_p, hand_pose=POSE_P,
                             hand_cmd=CMD_P, hand_scene=list(SHELL), name=name, **dict(KWF, **kw))
            self.q_goal = target

        def start(self, ctx):
            q0 = math.degrees(float(ctx.obs["extra"]["tub_faucet_q"]))
            self.segments = self.seg_fn(q0, self.q_goal)
            ctx.mark(skill=self.name, event="faucet_plan", q0=round(q0, 1), q1=self.q_goal)
            return super().start(ctx)

    class SupSelfPlanner(RR.RimReachPlanner):
        """RimReachPlanner + the SUPPORT arm's self keep-out (upper arm / forearm vs the trunk), which the library
        applies to the reach arm only: from the bent-over drain posture the trunk turns toward the faucet and the
        propped right arm would otherwise sink into the chest (direct runs d1 / d1c: 21-22 mm)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            m = self.m
            col = lambda b: [i for i in range(m.ngeom) if m.geom_contype[i] and int(m.geom_bodyid[i]) == m.body(b).id]
            og = [i for b in ("Hips", "Spine1", "Spine2", "Chest") for i in col(b)]
            for ab in ("RightArm", "RightForeArm"):
                self.self_pairs.append((ab, [(a_, o_) for a_ in col(ab) for o_ in og]))

    class FaucetFromDrain(FaucetPush):
        """faucet_on straight from drain_reach's end posture (still bent over the rim, R palm on it, leaned): the lean
        and the support arm's low stiffness carry over unchanged; on DONE the stored path for the rise becomes
        standing -> the drain reach's over-the-rim knot -> this path from its 50-mm-out knot on (RimRise resume=2:
        out from the lever, over the rim, R palm lifted, back to the stance)."""
        seg_fn = staticmethod(faucet_segs_direct)

        def __init__(self, target, name):
            super().__init__(target, name, support_stiff=None)

        def planner(self, ctx):
            return SupSelfPlanner(ctx, **self.pkw) if g("supko") else super().planner(ctx)

        def start(self, ctx):
            dp = ctx.blackboard["low_reach_path"]                 # drain_reach's stored path (corrections included)
            self._stand, self._over = dp[0], dp[n_d]              # its start (standing) and its first knot
            self._ank_base = dict(ctx.blackboard["rim_reach_ank0"])
            self._h = float(ctx.blackboard["rim_reach_h"])
            self._sup_stiff = ctx.blackboard.get("rim_reach_support_stiff")
            lean0 = float(dp[-1].get("__lean", 0.0))              # drain_reach's lean
            if g("rsup") < 2:
                self.lean = lean0                                 # kept
            super().start(ctx)
            self.ank0, self.h = self._ank_base, self._h           # ankles = the unleaned base - lean / h, as before
            for si, P in enumerate(self.seg_paths):
                for k, q in enumerate(P):
                    if g("rsup") < 2:
                        q["__lean"] = lean0
                    elif si == 0:                                 # blended from drain_reach's lean to this one's
                        f = 0.0 if k == 0 else q["__lean"] / max(self.lean, 1e-9)
                        q["__lean"] = lean0 + f * (self.lean - lean0)

        def step(self, ctx):
            if self.k_seg == 0 and g("rsup"):     # R arm stiff while it lifts and moves, soft again as it lands
                s = RR._minjerk((float(ctx.t) - self.t_seg0) / self.T_seg[0])
                a_up, a_dn = (0.25, 0.55) if g("rsup") >= 2 else (0.2, 0.45)
                w = RR._minjerk(s / a_up) * (1.0 - RR._minjerk((s - a_dn) / 0.25))
                ctx.cmd.stiff("R_arm", self._sup_stiff + w * (1.0 - self._sup_stiff))
            st = super().step(ctx)
            if st == Status.DONE:
                path = ctx.blackboard["low_reach_path"]
                k_out = (3 if g("rsup") >= 2 else 2) * nf         # the 50-mm-out knot of the first segment
                ctx.blackboard["low_reach_path"] = ([self._stand] if g("rsup") else [self._stand, self._over]) + path[k_out:]
                ctx.blackboard["rim_reach_support_stiff"] = self._sup_stiff
            return st

    hand_open = {k: 0.0 for k in CMD_P}
    if g("direct"):
        fon = FaucetFromDrain(Q_ON, "faucet_on")
        up_on = RR.RimRise("L", "R", hand_open=hand_open, T=g("Tuf"), resume=1 if g("rsup") else 2, name="on_rise")
        head = [_Hold(0.3), rr_d, fon, up_on]
    else:
        up_d = RR.RimRise("L", "R", hand_open={k: 0.0 for k in CMD_X}, T=g("Tu"), resume=2 * n_d, name="drain_rise")
        fon = FaucetPush(Q_ON, "faucet_on")
        up_on = RR.RimRise("L", "R", hand_open=hand_open, T=g("Tuf"), resume=nf, name="on_rise")
        head = [_Hold(0.3), rr_d, up_d, _Hold(g("pause")), fon, up_on]
    foff = FaucetPush(Q_OFF, "faucet_off")
    up_off = RR.RimRise("L", "R", hand_open=hand_open, T=g("Tuf"), resume=nf, name="off_rise")
    return head + [WaitLevel(g("lgo"), g("tmax")), foff, up_off, _Hold(3.0)]


class Policy:
    """The skills one after another, every tick, through a PlanExecutor's SkillContext; None after the final hold."""

    def __init__(self, info):
        self.info = info
        self.queue = build_skills(info)
        self.ctx, self.cur, self.started = None, None, False
        self.done = {}

    def act(self, obs):
        if self.ctx is None:
            from hoigenbench.skills.executor import Plan, PlanExecutor
            self.ctx = ctx = PlanExecutor(self.info, Plan()).ctx
            ctx.cmd.targets[:] = np.asarray(obs["targets"], float)
            ctx.cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
            ctx.cmd.grip[:] = np.asarray(obs["grip"], float)
        ctx = self.ctx
        ctx.obs, ctx.t = obs, float(obs["t"])
        ctx.scene.update(obs)
        if self.cur is None:
            if not self.queue:
                self._dump()
                return None
            self.cur, self.started = self.queue.pop(0), False
        if not self.started:
            self.cur.start(ctx)
            self.started = True
        st = self.cur.step(ctx)
        if st != Status.RUNNING:
            self.done[self.cur.name] = round(float(ctx.t), 2)
            self.cur = None
            self._dump()
        return ctx.cmd.as_action()

    def _dump(self):
        d = os.environ.get("HGB_ADL_LOG_DIR")
        if d:
            log = [{k: v for k, v in r.items() if k in ("t", "skill", "event", "T", "worst_clear_mm", "worst_err_mm",
                                                        "q0", "q1", "err_mm")} for r in self.ctx.log
                   if r.get("event") in ("rim_reach_plan", "faucet_plan", "rim_reach_correct")]
            with open(os.path.join(d, "plan_log.json"), "w") as fh:
                json.dump({"kv": KV, "done": self.done, "log": log}, fh, default=str, indent=0)
