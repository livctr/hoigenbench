"""dry_pot_towel v4 (2026-12-04: towel held through a wipe stage; built on the v3 and v2 plans): stage plan (_lib/stageplan.py). Rubric v4.
v3 scene: pot yaw -150 (handle to the front-left), y 0.32. Grip chosen by reach + posture at plan time
(plan-time scan: armplan posture adl, trunk search): overhand medium wrap, palm down, fingers forward over
the handle, A.az / HH pinned; approach = gated SP.Move from the lap (armplan keep-outs), never a straight JointReach.
Stage towel   : towel_s9ll.py's right-hand towel take (E2) + hang-back (E7), unchanged steps (physics stage).
Stage pot_pick: LEFT hand, burner_off_pot's overhand hook grip on the stick handle (pour.bar_hook_shape on a 10 mm bar,
                palm on the handle's top face, fingers round its far side and under it), lift out of the drainer (E3).
Stage pot_dry : the pot held up in front of the body (the wipe goes here; for now a hold).
Stage pot_set : set it down upright on the counter in front of the drainer, release, retreat, home (E6, E8).
Knobs (_lib.knobs: $HGB_KNOBS / env / default). Reads info / obs / ctx.kin only; no glue."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

REF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REF))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import armplan as AP  # noqa: E402
from _lib import clothgrip as CG  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import flatpinch as FP  # noqa: E402
from _lib import pour as PL  # noqa: E402
from _lib import stageplan as SP  # noqa: E402
from _lib import thintool as TT  # noqa: E402
from _lib.knobs import knob  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.button import JointReach  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.transport import Carry  # noqa: E402

_spec = importlib.util.spec_from_file_location("dp_s9ll", REF / "dry_pot_towel" / "towel_s9ll.py")   # the v1 plan (towel stage), kept as-is
S9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S9)

SIDE, POT = "L", "pot"
BAR_R = 0.010                     # m: the 24 x 14 mm handle box as a bar for the hand shape (burner_off_pot)
HH = knob("HH", 0.10)             # m: grip (palm contact) along the handle from its FREE end (handle 137 mm)
AZ = knob("A.az", 300.0)          # deg: palm azimuth round the bar (scan2: 270-330 reach with no ADL flag; 300 = palm down)
VIA_UP, PRE, DESC_T = knob("VIA_UP", 0.11), 0.015, 0.7   # f1: at 0.08 the ring / little fingertips skimmed the rim (15 N, pan toppled)
VIA_MARGIN = dict(up=0.010, fa=0.010, hand=knob("VIA_MH", 0.02), fing=knob("VIA_MF", 0.025), held=0.005)   # armplan default fing 3 mm
MASS = 0.68
HOLD_KW = dict(digit_floor_N=knob("FLOOR", 8.0), pull_in={"mcp": -0.1, "curl": 0.4}, ratio=knob("RATIO", 3.5))
TOWEL_WAIT = int(knob("P.twait", 1))        # R waits for the hung towel to be still before going home
KB_HANG2 = int(knob("P.hang2", 1))           # the hang keeps the clothgrip fist (dp_kb.py)
TOWEL = int(knob("P.towel", 1))              # dev: 0 = pot chain only (from t 0), the towel left on the bar
START_AFTER = "R_park"   # R park moves toward +x drag the towel onto the bar (out of the pinch); an L pick in
PICK_FIRST = 1       # parallel with the towel take lost E2; the pick waits for a short R park. f6: a trunk lean (L_via search) shook the R pinch loose: L moves keep the trunk fixed     # the pot chain starts after this towel step
LIFT_DZ = knob("LIFT_DZ", 0.12)             # m: straight up off the wires (the front lip is 2 cm; the base is 3 cm over it)
LIFT_T = knob("LIFT_T", 1.4)
DRY_P = (knob("DRY_X", -0.10), knob("DRY_Y", 0.04), knob("DRY_Z", 0.92))   # at (-0.06, 0.16) the R wipe hand was 27-75 mm short   # pot base centre while dried (0.93 stalls the wrist at shoulder height)
DRY_T, DRY_HOLD = knob("DRY_T", 2.6), knob("DRY_HOLD", 3.0)   # r2: at 1.8 s the trunk peaked 60.6 deg/s (30.8 s)
SET_P = (knob("SET_X", -0.15), knob("SET_Y", 0.135))                     # on the table in front of the drainer
SET_ABOVE, SET_T, DOWN_T = 0.03, knob("SET_T", 2.0), knob("DOWN_T", 1.2)
REL_T, REL_BACK_T, RET_UP, UP_T = 0.4, 0.5, knob("RET_UP", 0.03), 0.9
RET_BACK = knob("RET_BACK", 0.15)
RET_CURL = knob("RET_CURL", 1.0)                # d6: open fingers (12 cm forward) swept the handle on the way home: curl them               # m: toward the body, away from the handle, before going home
HOME_T, HOME_REST = 1.6, 1.5
# p1/p2: the pan sags 12-19 deg in the overhand hook (~0.8-1.1 N m about the grip); the carries plan from the measured pose,
# so they accept that sag instead of failing the step (Carry's default 15 mm / 6 deg)
# r1: the dry carry ends 55-72 mm under its goal (the object integral clips at 5 cm, reach.py ArmDriver.off_max, + the
# 12-14 deg sag); the stage exit (pan >= 5 cm over the table, tilt < 30) is the test, so only this carry's tolerance widens
CTOL_DRY = dict(tol_m=knob("C.tol_dry_m", 0.09), tol_deg=knob("C.tol_deg", 22.0))
KEEP_SAG = int(knob("KEEP_SAG", 0))   # carry goals keep the pan's measured orientation (a level goal fights the sag)
CTOL = dict(tol_m=knob("C.tol_m", 0.06), tol_deg=knob("C.tol_deg", 22.0))
# ---- the R hand keeps the towel (towel_s9ll.py's pinch) after the take, parks, wipes the held pan, then hangs it back
PARK_P = (knob("PARK_X", 0.10), knob("PARK_Y", 0.15), knob("PARK_Z", 1.10))   # f9: at x -0.08 the L reach grabbed the towel out of the pinch   # f2 / f3: a park move toward +x at y < 0.2 drags
PARK_VIA = (knob("PARKV_X", -0.10), knob("PARKV_Y", 0.18), knob("PARKV_Z", 1.12))   # the hanging towel over the bar (pulled out of the pinch): go forward over the table first   # wrist park while the L hand fetches the pan
W_AZ = knob("W.az", -120.0)        # deg: world azimuth the R palm faces while the fingers point down into the pan
W_TILT = knob("W.tilt", 20.0)      # deg: fingers tilted from the pan's -z toward the person
W_RIN = knob("W.rin", 0.014)       # m: pinch centre this far inside the inner wall on the strokes
W_ZM, W_ZH, W_ZC = knob("W.zm", 0.030), knob("W.zh", 0.050), knob("W.zc", 0.022)   # m above the pan's base: strokes / centre press
W_LAPS = knob("W.laps", 1.5)       # laps of the mid-height stroke (then one high lap)
W_A0 = knob("W.a0", 180.0)         # deg (pan frame): stroke start azimuth
W_T = knob("W.T", 16.0)            # s: whole inside wipe
W_ABOVE = knob("W.above", 0.07)    # m: pinch over the rim on entry / exit
W_SCAN = int(knob("W.scan", 0))    # 1: choose (az, tilt) by the runtime natural-IK scan (dev); pin W.az / W.tilt after
W_KEEPR = int(knob("W.keepR", 1))  # 1: the wipe keeps the hand orientation it holds the towel in
W_TOVER = knob("W.Tover", 4.0)
# ---- the pan RESTS on the counter while the R hand wipes (held up, the pan tilted 14 -> 56 deg under the strokes);
# the L hand keeps its handle grip and steadies it (a supported object takes the push, not the grip: wash_mug)
REST = int(knob("P.rest", 1))
REST_P = (knob("REST_X", -0.10), knob("REST_Y", 0.10))
REST_T, RDOWN_T = knob("REST_T", 2.0), knob("RDOWN_T", 1.2)     # s: park -> over the pan (f10: the towel slipped out of the pinch on this move)


def handle_def(info, radius):
    part = [q for q in info["constants"]["objects"][POT]["catalog_parts"] if q["name"] == "handle"][0]
    th = 2.0 * math.asin(abs(float(part["quat"][2])))
    return dict(axis=(math.cos(th), 0.0, math.sin(th)), centre=tuple(part["pos"]), length=2.0 * part["size"][0],
                radius=radius)


def pot_z(ctx):
    return float(PL.obj_frame(ctx, POT)[0][2])


def tilt_deg(ctx):
    R = np.asarray(PL.obj_frame(ctx, POT)[1], float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))


class TowelStill(SP.Rest):
    """Wait (no claims) until every towel vertex (obs extra/towel_verts) moves < V m/s for HOLD s, or TMAX s.
    The R hand's lap home lies inside the hung towel's footprint; t_home swept the front layer at 23.0 s while
    the towel was still settling (E7 needs it still with no hand for 0.5 s), so the hand waits for it first."""
    name = "towel_still"

    def __init__(self, v=0.012, hold=0.7, tmax=5.0):
        super().__init__(tmax)
        self.v, self.hold = float(v), float(hold)

    def start(self, ctx):
        super().start(ctx)
        self.prev, self.t_still = None, None

    def step(self, ctx):
        V = S9.towel_grid(ctx.obs).reshape(-1, 3)
        if self.prev is not None and ctx.dt > 0:
            vmax = float(np.linalg.norm(V - self.prev, axis=1).max()) / ctx.dt
            if vmax < self.v:
                self.t_still = ctx.t if self.t_still is None else self.t_still
            else:
                self.t_still = None
        self.prev = V.copy()
        if self.t_still is not None and ctx.t - self.t_still >= self.hold:
            ctx.mark(skill=self.name, event="still", t_still=round(self.t_still, 2))
            return SP.Status.DONE
        return super().step(ctx)


def stages(info, ctx):
    towel_all = list(S9.Policy.build(S9.Policy.__new__(S9.Policy), info, ctx).steps) if TOWEL else []
    towel = [st for st in towel_all if st.name in ("log", "t_reach", "t_close", "t_lift")]
    hang = [st for st in towel_all if st.name in ("t_hang", "t_open", "t_exit", "t_home")]
    if hang and KB_HANG2:                                # the fist-kept hang (dp_kb.py H_place / H_open / H_exit) replaces
        hang = [st for st in hang if st.name == "t_home"]  # towel_s9ll.py's t_hang / t_open / t_exit; its t_home stays
        hang[0].after = "H_exit"
    if hang:
        hang[0].after = hang[0].after if KB_HANG2 else "W_exit"
        if TOWEL_WAIT:
            k = next(i for i, st in enumerate(hang) if st.name == "t_home")
            hang.insert(k, Step("t_wait", TowelStill(), lane="R", after=hang[k].after))
            hang[k + 1].after = "t_wait"
    ctx.kin.solve_defaults["rhythm"] = True             # (after the towel steps: their plan-time IK stays towel_s9ll.py's)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    H = handle_def(info, BAR_R)
    hs = PL.bar_hook_shape(ctx, SIDE, radius=H["radius"], thumb_closed=PL.THUMB_SIDE,
                           thumb_squeezed=PL.THUMB_SIDE_SQ, thumb_open=PL.THUMB_SPREAD)
    p0, R0 = PL.obj_frame(ctx, POT)
    p0, R0 = np.array(p0, float), PL.level_yaw(R0)
    z_table = float(info["constants"]["table"]["z_top"]) if "table" in info["constants"] else 0.74
    L = H["length"]
    down = np.array([0.0, 0.0, -1.0])

    def grasp_pose(c):
        v = PL.bar_view(c, POT, H, flip=True)           # h runs from the handle's free end
        return hs.wrist_for(v, region=(HH, AZ))

    def backed(c, d):                                   # backed off along the approach (palm normal, hand -z)
        P = grasp_pose(c)
        return Pose(np.asarray(P.p, float) - d * (P.R @ down), P.R)

    def lift_goal(c):
        return Pose(p0 + np.array([0.0, 0.0, LIFT_DZ]), R0)

    def R_held(c):                                      # carry with the pan's measured sag (yaw kept level)
        return np.asarray(PL.obj_frame(c, POT)[1], float) if KEEP_SAG else R0

    def dry_goal(c):
        return Pose(np.array(DRY_P, float), R_held(c))

    def above_goal(c):
        return Pose(np.array([SET_P[0], SET_P[1], z_table + SET_ABOVE]), R_held(c))

    def rest_above(c):
        return Pose(np.array([REST_P[0], REST_P[1], z_table + SET_ABOVE]), R_held(c))

    def rest_down(c):
        return Pose(np.array([REST_P[0], REST_P[1], z_table + 0.001]), R_held(c))

    def down_goal(c):
        return Pose(np.array([SET_P[0], SET_P[1], z_table + 0.001]), R_held(c))

    def retreat_pose(c):                                # from the grasp pose the index hooked the handle
        W = TT.cur_wrist(c, SIDE)                       # again (46 N, pan spun 85 deg): retreat from where the hand is
        return Pose(np.asarray(W.p, float) + np.array([0.0, -RET_BACK, RET_UP]), W.R)

    done = lambda n: (lambda c: c.blackboard.get("steps", {}).get(n) == "done")   # noqa: E731
    # ---- the towel hand (towel_s9ll.py's closed palm pinch, w_min) for the park / wipe moves
    gripR = FP.Grip(FP.PalmPinchShape.of(ctx, "R"), fingers=2)
    qR = gripR.q(float(S9.SP["w_min"]))
    hgR = FH.HandGeo(ctx, "R", qR)
    pinch_loc = 0.5 * (hgR.pad["thumb"] + hgR.pad["index"])
    fR = FH.unit(hgR.knuckle)
    nR = FH.unit(np.cross(fR, FH.unit(hgR.little_knuckle - hgR.knuckle)))
    effR = dict(efforts=S9.EFF)
    g = None

    def pot_dims(c):
        pc = info["constants"]["objects"][POT]["catalog_parts"]
        walls = [q for q in pc if q.get("role") == "body"]
        r_c = float(np.hypot(*walls[0]["pos"][:2]))
        th = 2.0 * math.asin(abs(float(walls[0]["quat"][2])))       # wall lean
        hz = float(walls[0]["size"][2])
        r_bot, r_top = r_c + 0.0015 - hz * math.sin(th), r_c + 0.0015 + hz * math.sin(th)
        H = float(walls[0]["pos"][2]) + hz * math.cos(th)
        return r_bot, r_top, H

    def wipe_R(c, az=None, tilt=None):
        p, Rp = PL.obj_frame(c, POT)
        p, Rp = np.asarray(p, float), np.asarray(Rp, float)
        zt = Rp[:, 2]
        tow = np.array([0.0, -1.0, 0.0]); tow -= zt * float(zt @ tow); tow /= np.linalg.norm(tow)
        if az is None and W_KEEPR:                      # r1: rotating the hand to the wipe orientation pulled the towel
            if "W_R0" not in c.blackboard:              # out of the pinch: keep the towel-hold orientation (towel_s9ll.py's)
                c.blackboard["W_R0"] = np.asarray(TT.cur_wrist(c, "R").R, float)
            return c.blackboard["W_R0"]
        if az is None:
            az, tilt = c.blackboard.get("W_choice", (W_AZ, W_TILT))
        tl = math.radians(tilt)
        f_w = -math.cos(tl) * zt + math.sin(tl) * tow
        a = math.radians(az)
        return FH.frame(fR, f_w, nR, np.array([math.cos(a), math.sin(a), 0.0]))

    def wipe_scan(c):                                   # (-120, 20) was 74-192 mm out: pick the hand
        if "W_choice" in c.blackboard or not W_SCAN:     # orientation by a natural-IK scan on 5 wipe knots
            return
        rows = []
        for tilt in (-45.0, -25.0, 0.0, 20.0):
            for az in range(-180, 180, 45):
                gs = wipe_goals(c, float(az), tilt)
                sub = [gs[2], gs[3], gs[6], gs[9], gs[12]]
                res = AP.plan_path(c, "R", sub, hand_q=qR, allow=("pot",), posture="adl", goals_only=True)
                e = max(g["err_mm"] for g in res.report["goals"])
                pc = sum(g.get("posture", {}).get("cost", 0.0) for g in res.report["goals"])
                rows.append((e + 2.0 * pc, e, pc, float(az), tilt))
        rows.sort()
        for r in rows[:6]:
            print("WSCAN score %.1f err %.1f post %.1f az %.0f tilt %.0f" % r, flush=True)
        c.blackboard["W_choice"] = (rows[0][3], rows[0][4])
        c.mark(skill="wipe_scan", best=rows[0])

    def wipe_goals(c, az=None, tilt=None):
        p, Rp = PL.obj_frame(c, POT)
        p, Rp = np.asarray(p, float), np.asarray(Rp, float)
        r_bot, r_top, H = pot_dims(c)
        slope = (r_top - r_bot) / H
        Rw = wipe_R(c, az, tilt)
        off = Rw @ pinch_loc
        ri = lambda z: r_bot + slope * z - 0.003 - W_RIN                      # noqa: E731
        knots = [np.array([0.0, 0.0, H + W_ABOVE]), np.array([0.0, 0.0, W_ZC + 0.02]), np.array([0.0, 0.0, W_ZC])]
        n_mid = int(round(W_LAPS * 12))
        a0 = math.radians(W_A0)
        for i in range(n_mid + 1):
            a = a0 + 2 * math.pi * i / 12
            knots.append(np.array([ri(W_ZM) * math.cos(a), ri(W_ZM) * math.sin(a), W_ZM]))
        for i in range(1, 13):
            a = a0 + 2 * math.pi * (n_mid + i) / 12
            knots.append(np.array([ri(W_ZH) * math.cos(a), ri(W_ZH) * math.sin(a), W_ZH]))
        knots.append(np.array([0.0, 0.0, H + W_ABOVE]))
        return [Pose(p + Rp @ k - off, Rw) for k in knots]

    def wipe_entry(c):                                  # over the pan, pinch above the rim
        wipe_scan(c)
        return wipe_goals(c)[:1]

    def park_goals(c):
        W = TT.cur_wrist(c, "R")
        return [Pose(np.array(PARK_VIA, float), W.R), Pose(np.array(PARK_P, float), W.R)]

    items_t = [SP.Raw(s) for s in towel]
    # f2 / f6 / f7: the towel fell out of the pinch ~0.2 s after R_park ENDED (claims released, the hand no longer held):
    # the park holds (pinch commanded) until the pan is at the dry pose
    items_t.append(SP.Move("R_park", "R", goals=lambda c: park_goals(c)[1:], hand_q=qR, after="t_lift",
                           step_kw=effR, T=2.5, plan_kw=dict(tol_deg=30.0)))
    items_t.append(SP.Raw(Step("R_grip", FH.HandTo("R", qR, T=0.3, efforts=S9.EFF, hold_until=done("L_dry"), name="R_grip"),
                               lane="R", after="R_park")))
    import dp_kb as KB                                   # in-hand re-grip to a fist + wall strokes
    wipe = KB.wipe_items(SP, info, qR, pot_dims, done, S9.EFF, pinch_loc)
    pick = [
        # f1: a straight JointReach from the lap jammed the L hand under the table edge (150 N, wrist z 0.71): armplan
        # path with the scene's exact keep-outs instead (gate-checked)
        SP.Move("L_via", SIDE, goals=lambda c: [backed(c, VIA_UP)], hand_q=hs.at(0.0), after=START_AFTER,
                plan_kw=dict(trunk="fixed" if PICK_FIRST else "search", margin=VIA_MARGIN)),
        SP.Move("L_reach", SIDE, goals=lambda c: [backed(c, PRE)], hand_q=hs.at(0.0), allow=("pot",),
                plan_kw=dict(trunk="search"), T=DESC_T),
        SP.Raw(Step("L_grasp", PL.HookGrasp(SIDE, POT, hs), lane=SIDE, after="L_reach")),
        SP.Raw(Step("L_hold", Hold(SIDE, POT, hs, mass_kg=MASS, lose_s=1e6, **HOLD_KW), lane=f"{SIDE}_hand",
                    after="L_grasp", until=done("L_dry_hold" if REST else "L_down"))),
        SP.Raw(Step("L_lift", Carry(SIDE, POT, goal=lift_goal, T=LIFT_T, trunk=not PICK_FIRST, obj_integrate=True, **CTOL_DRY),
                    lane=SIDE, after="L_grasp")),
    ]
    dry = [
        SP.Raw(Step("L_dry", Carry(SIDE, POT, goal=dry_goal, T=DRY_T, trunk=not PICK_FIRST, obj_integrate=True, **CTOL_DRY), lane=SIDE,
                    after="L_lift", when=done("t_lift") if TOWEL else None)),
        # d2: a re-grip over the RESTED pan failed (the freed fingers closed on nothing: the towel piled on the pan floor):
        # re-grip over the held pan instead, then set the pan down with the fist over it (G_over waits for L_rdown)
        *([SP.Raw(Step("L_rest", Carry(SIDE, POT, goal=rest_above, T=REST_T, trunk=True, obj_integrate=True, **CTOL), lane=SIDE,
                       after="L_dry", when=lambda c: done("G_roll")(c) and CG.hold_ok(c, "cg"))),
           SP.Raw(Step("L_rdown", Carry(SIDE, POT, goal=rest_down, T=RDOWN_T, trunk=True, obj_integrate=True, **CTOL), lane=SIDE,
                       after="L_rest"))] if REST else []),
        SP.Raw(Step("L_dry_hold", SP.WaitFor("L_dry_hold", done("W_exit")), lane=SIDE, after="L_rdown" if REST else "L_dry",
                    timeout_s=90.0)),   # a 30 s wait timed out
    ]
    sett = [] if REST else [
        SP.Raw(Step("L_above", Carry(SIDE, POT, goal=above_goal, T=SET_T, trunk=True, obj_integrate=True, **CTOL), lane=SIDE,
                    after="L_dry_hold")),
        SP.Raw(Step("L_down", Carry(SIDE, POT, goal=down_goal, T=DOWN_T, trunk=True, obj_integrate=True, **CTOL), lane=SIDE,
                    after="L_above")),
    ]
    sett += [
        SP.Raw(Step("L_release", Release(SIDE, POT, hs, back_off=0.03, up=0.05, T=REL_T, back_T=REL_BACK_T), lane=SIDE,
                    after="L_dry_hold" if REST else "L_down", when=done("L_hold"))),
        # d4 / d5: a JointReach back to the grasp pose, then a joint-space home, swept the fingers through the handle
        # (46 N; the pan spun / fell off the table): armplan path with the scene's keep-outs (pot included) instead
        SP.Move("L_up", SIDE, goals=lambda c: [retreat_pose(c)], hand_q=hs.at(RET_CURL), after="L_release",
                plan_kw=dict(trunk="search")),
        SP.Raw(Step("L_home", FH.JointHome(SIDE, T=HOME_T, rest_s=HOME_REST, trunk=True), lane=SIDE, after="L_up",
                    overlap_s=0.25)),
    ]
    z0 = float(p0[2])
    return [
        *([SP.Stage("towel", items_t, physics=True, events=("E1", "E2"))] if TOWEL else []),
        SP.Stage("pot_pick", pick, exit_on="L_lift", events=("E3",),
                 exit=lambda c: (pot_z(c) > z0 + 0.05, f"pot z {pot_z(c):.3f} (start {z0:.3f})")),
        SP.Stage("pot_dry", dry + wipe, events=("E4", "E5"),
                 exit=lambda c: ((REST or pot_z(c) > z_table + 0.05) and tilt_deg(c) < 30, f"pot z {pot_z(c):.3f} tilt {tilt_deg(c):.0f}")),
        SP.Stage("pot_set", sett, exit_on="L_release", events=("E6", "E8"),
                 exit=lambda c: (pot_z(c) < z_table + 0.01 and tilt_deg(c) < 15, f"pot z {pot_z(c):.3f} tilt {tilt_deg(c):.0f}")),
        *([SP.Stage("hang", [SP.Raw(st) for st in hang], physics=True, events=("E7",))] if hang else []),
    ]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))


FH.dump_log_hook(Policy)
