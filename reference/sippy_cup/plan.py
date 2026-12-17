"""Reference plan: sippy_cup (ADL-092), 2026-11-21..22.

Approach: drink_water's L3 plan (hoigenbench/agents/adl/plans/bottle_pour.py, 90.97 on v4) runs the bottle chain with
the names remapped (bottle -> jug, cap -> jug_cap, cup -> cup): the left hand lifts and presents the milk bottle, the
right tripod-pinches and unscrews the cap and sets it on the table, steadies the cup while the left pours to 3/4 and
sets the bottle down, then re-seats and screws the cap while the left holds the bottle on the table. Its R_home is
moved behind the lid steps added here (right hand, after the cap is released and the trunk is back up):
  1. R_lidpp  (LidPP = _lib/pickplace.PinchPickPlace + repeated hover servo): a precision disc grip on the lid's rigid
     upper skirt (thumb near, index + middle far), lifted level, lined up over the cup from obs, set on the rim, opened.
  2. R_preach (_lib/jointpath.JointPathReach): the flat hand to a heel-press pose over the lid (_lib/palmpress.plan).
  3. R_press  (_lib/palmpress.PalmPress): the palm pushes the lid down along the cup axis, force-limited, until the lid
     is at its snapped height on the cup for 0.1 s (seen from obs: object poses), holds, lifts off. The
     press pose is palmpress.plan_contact (the hand's real first-contact patch, the thenar pad, put 8 mm behind the lid
     centre with a vertical normal and every other hand geom >= 2 mm clear of the lid and its spout: tilt 50, yaw 35,
     roll -20) and the press runs with fk="commanded" (an earlier throw was a 5-6 Hz arm swing from the measured
     clavicle in the press IK) and the trunk flexors free (elbow reserve). Stage runs: snaps at 5-6 N net.
  4. R_home   (drink_water's R_home, unchanged).
Reads only info (constants), obs (object poses, contacts) and ctx.kin (the policy's private model: the lid's top and
spout geometry). No simulator state, hooks, welds or assist. DEV knobs: env S38_* (unset in an official run).

Constants (defaults below; each with its reason):
  RIM_DEPTH 6 mm: the pads on the lid's rigid upper skirt (z 10-24 mm of the lid frame), above its spring fingers.
  PINCH_LOAD 20 x the 15 g lid's weight (~2.9 N): a light pinch (the kit default 5 x ended the close at the first touch).
  LID_DROP 4 mm: the set-down goal 4 mm above the snapped height (the rig: an unsnapped lid rests >= 4 mm up).
  HOVER 4 cm, DWELL 0.3 s, SERVO tol 1.5 mm, 4 passes: one servo pass left the lid 9-11 mm off; three passes
    put it 0.6 mm off and it sat on the rim centred to 0.2 mm, inside the 3 mm capture range of the rim chamfer.
  keep_out containers "exact": the default capsule over the cup reaches 45 mm above its rim (the lid's set-down pose
    was IK-short by 26 mm); trunk=True: the lid stands 32 cm in, out of the seated arm-only reach.
  PRESS_TILT 45 deg, HEEL_BACK 8 mm: the heel press (HK_MODE=heel only): the palm rises over the 18 mm spout.
  Contact press (default): HK_OFFS patch 8 mm behind centre (fallbacks 5 mm behind, 4 mm aside: all well inside the
    ~33 mm rim, so the off-centre load does not tip the lid), HK_REST 2 mm clearance, HK_GAP 25 mm reach gap,
    v_free 25 mm/s (1.25 s sooner than 30 mm at 15 mm/s, same 5 N peak).
  F_SET / F_MAX 14 / 22 N: the lid snaps at 6-15 N (rig); C4 full credit <= 25 N.
2026-11-22 defaults = the best full run so far (50.43, E1-E4):
  NO_JC + PRESENT_DX 0.0 (cap off at 31.5 s, the fastest unscrew found on this start);
  pour_fallback_s 1.5 + steady_stall_s None (bottle_pour's documented fallback: people pour into a cup they hold loosely;
    the right hand's steady grip on the 60 g sippy cup never gets the palm on, so Stabilise's flag never comes and the
    pour was skipped; with the fallback the pour runs: fill in band, spill <= 5 %);
  screw n_strokes 10 (larger planned re-screw strokes; no effect while the strokes are slip-limited).
  (The blocker then: both twists slipped 25-80 % in the adducted, wrist-flexed right-arm branch of the upright trunk.)
2026-11-22:
  LEAN -8.5 deg (S66_LEAN): the left reach (trunk claimed) is pulled toward a trunk side bend of -8.5 deg summed over
    Spine1 / Spine2 / Chest lat, split 0.31 / 0.42 / 0.27 = drink_water's own reach posture (-2.6 / -3.6 / -2.3 deg).
    Why: the per-tick IK pulls the trunk only toward its previous tick, so the lean was path-dependent
    (drink_water -8.5, sippy +4; dropping two far keep-outs gave -15). People lean toward a bottle they reach for off
    the midline; with the lean the right arm takes drink_water's abducted branch for both twists (cap pinch: abd 31 vs
    -10, wrist -11 vs +57 deg): the unscrew slips ~20 % (cap off 26.9 s vs 31.5) and the re-screw seats at 96.8 s.
  L_aside (S66_ASIDE=1, OFF by default, failed): after the recap the left hand sets the capped jug down 18 cm left /
    5 cm further out (Place, on_fail Skip), because at the work spot it stands in the right forearm's path to the lid
    and the cup (the press met the jug's neck, RightForeArm-jug 4.2 s). It never touched down (the wrap slid ~2 cm
    down the jug in the re-screw hold; the hand's edge meets the table with the base 9 mm up) and L_release then
    dragged the jug off the table. Defaults then: 54.97, E1-E5.
2026-11-22: defaults = 74.51, E1-E7 + JointHome:
  WORK_SPOT (-0.07, 0.05) (S69_WS; was TAIL_ARGS u3c10's (0.03, 0.05), set on BP.TAIL_ARGS because tune() merges it last):
    the capped jug stood under the right forearm on its way to the lid and the cup (forearm-jug axis gap 39 mm, the
    lid pick's plan IK 15 mm off, the press path through the jug's neck). 7.5 cm left (-0.04): the pick plan back to
    9 mm but the lid slipped out in the carry; 10 cm left: pick, set-down and snap all work (forearm gap >= 70 mm).
    The left hand sets the bottle down nearer its own side; the right hand's re-screw reaches 10 cm across the midline.
  R_screw until cap_seated_here() 0.3 s (S69_SS): events.cap_seated reads obs extra cap_thread_h (drink_water's cap
    name); here the key is jug_cap_thread_h, so the until never fired and the strokes went on 4.9 s past E5.
  LidPP HOVER 3 cm, V_DOWN 40 mm/s (was 4 cm, 25 mm/s); R_preach T 1.0 s (was 1.2); press v_free 35 mm/s (was 25):
    together 0.85 s sooner, which brings E7 inside the episode (before: E6 at 119.65 s, no E7). A 15 mm press
    gap jarred the cup (fill 72 -> 61 %, spill 19 %): kept at 25 mm.
  R_home = finehand.JointHome("R", T 2.5 s, trunk=True) (S69_RHJ): the library Home after the press swung the arm at
    2.7-3.1 m/s (~5 Hz) despite fresh_start / nom_blend (119.4-119.7 s; stage runs 1.5-2.1 m/s).
  Tried and left off (knobs default off): S69_CUE=release (lid pick from the re-screw lean without trunk_home: reach 57 mm
    off, press plan 21 mm, no snap by 120 s); S69_PW=1.6 (first cap pinch window: E2 1.5 s sooner but the left hold
    dropped the jug at 37 s); S69_LKO / S69_LSEEK (idle-arm keep-outs / trunk seek for the lid pick, untested).
  Rubric note: E5's 90 % net-CW gate is unscaled: a dev run seated the cap with 0.899 phi_eng.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hoigenbench.agents.adl import policy as _pol  # noqa: E402
from hoigenbench.agents.adl.plans import bottle_pour as BP  # noqa: E402
from hoigenbench.skills import events as EV  # noqa: E402
from hoigenbench.skills.executor import Plan, Skip, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402
from hoigenbench.skills.transport import Place  # noqa: E402

from _lib import finehand as FH  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

BP.SRC, BP.LID, BP.DST = "jug", "jug_cap", "cup"
LID, CUP = "cup_lid", "cup"


def E(k, d):
    return os.environ.get(k, d)       # DEV knobs (unset in the official run)


STAGE = E("S38_STAGE", "full")        # "lid": the lid steps alone from the lap (stage test)
SPOUT_DEPTH = float(E("S38_SD", "0.005"))
LID_DROP = 0.004
HEEL_BACK = float(E("S38_HB", "0.008"))
PRESS_TILT = float(E("S38_PT", "45"))
F_SET, F_MAX = float(E("S38_FS", "14")), float(E("S38_FM", "22"))
SPOUT_TILTS = tuple(float(x) for x in E("S38_ST", "40,25,55").split(","))
GRASP = E("S38_GR", "rim")             # "rim" (disc grip on the lid's edge) | "spout"
RIM_DEPTH = float(E("S38_RD", "0.006"))   # pads 6 mm under the lid top: on its rigid upper skirt (z 10-24 mm)
PINCH_LOAD = float(E("S38_PL", "20"))  # grip target x the 15 g lid's weight (~5.9 N): toys_in_lidded_bin's light-block
                                      # value (the default 5 x ended the close at the first touch, the block slipped)
PRESENT_DX = float(E("S38_PDX", "0.0"))   # default: bottle presented at the chest midline
OPEN_MARGIN = float(E("S38_OM", "0.025"))
DWELL_S, SERVO_TOL_M, SERVO_N = 0.3, 0.0015, 4
HOVER, V_DOWN = float(E("S38_HV", "0.03")), float(E("S38_VD", "0.04"))   # 4 cm / 25 mm/s cost 0.85 s
SEEK = {"stop": 0.03, "v": 0.04} if E("S38_SEEK", "1") == "1" else None
LID_KO_TRUNK = json.loads(E("S69_LKO", "{}"))      # e.g. {"trunk": {"idle": "hold", "chair": true, "upper": true}}
if SEEK is not None:
    SEEK.update(json.loads(E("S69_LSEEK", "{}")))    # e.g. {"trunk": {"n": 2}} (close the reach end on the measured trunk)
NOM_REACH = E("S38_NOM", "0") == "1"
THUMB_ABD = float(E("S38_TABD", "0.0"))   # press-hand thumb CMC palmar abduction (rad); < 0 lays it back into the palm plane
NO_JC = E("S38_NOJC", "1") == "1"         # default: no clavicle cost on the cap phase (best unscrew)
PRESENT_YAW_KW = json.loads(E("S38_YAWKW", "{}"))
SNAP_DZ, SNAP_XY, SNAP_HOLD_S = 0.0008, 0.0015, 0.1     # the plan's "it gave" cue: the lid within 0.8 mm of its snapped height, centred


def _geom(ctx, name):
    m = ctx.kin.m
    g = m.geom(name)
    return np.asarray(g.pos, float).copy(), np.asarray(g.size, float).copy()


def lid_geo(ctx) -> dict:
    bb = ctx.blackboard
    if "s38_lid" not in bb:
        sp, ss = _geom(ctx, f"{LID}_spout")
        tp, ts = _geom(ctx, f"{LID}_top")
        C = ctx.info["constants"]["objects"]
        bb["s38_lid"] = {"spout_c": sp, "spout_half": ss, "top_z": float(tp[2] + ts[1]),
                         "lid_z": float(C[LID]["snap"]["lid_z_on_cup"]), "mass": float(C[LID]["mass"]),
                         "r_out": float(C[LID]["radius"])}
    return bb["s38_lid"]


def spout_pinch(ctx) -> list:
    """Candidates (PinchPickPlace takes the first whose whole movement solves): the pads across the spout's 18 mm x
    faces with the approach leaned toward the person by SPOUT_TILTS deg (the lid stands 32 cm in: a vertical approach
    is beyond the seated reach), then across its 12 mm y faces from straight above."""
    g = lid_geo(ctx)
    o = ctx.scene.obj(LID)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    top = g["spout_c"][2] + g["spout_half"][2]
    c = p + R @ np.array([g["spout_c"][0], g["spout_c"][1], top - SPOUT_DEPTH])
    out = []
    for t in SPOUT_TILTS:
        a = np.radians(t)
        out.append({"c": c, "u": R[:, 0].copy(), "a": R @ np.array([0.0, np.sin(a), -np.cos(a)]),
                    "w": 2.0 * float(g["spout_half"][0]), "fingers": 1})
    out.append({"c": c, "u": R[:, 1].copy(), "a": np.array([0.0, 0.0, -1.0]), "w": 2.0 * float(g["spout_half"][1]),
                "fingers": 1})
    return out


def rim_pinch(ctx) -> list:
    """The lid picked up by its edge (a precision disc grip): the thumb pad on the near side of its rigid upper skirt,
    the index and middle pads on the far side (pinch axis along the lid's y, the hand pointing forward over the spout),
    RIM_DEPTH below the lid's top, then the same across x with the approach leaned toward the person. The lid hangs
    level and centred under the hand (a spout pinch held it 21 mm off its axis and 8-9 deg tilted)."""
    g = lid_geo(ctx)
    o = ctx.scene.obj(LID)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    c = p + R @ np.array([0.0, 0.0, g["top_z"] - RIM_DEPTH])
    w = 2.0 * g["r_out"]
    out = [{"c": c, "u": R[:, 1].copy(), "a": np.array([0.0, 0.0, -1.0]), "w": w, "fingers": 2}]
    for t in (30.0, 15.0, 0.0):
        a = np.radians(t)
        out.append({"c": c, "u": R[:, 0].copy(), "a": R @ np.array([0.0, np.sin(a), -np.cos(a)]), "w": w, "fingers": 2})
    return out


def lid_goal(ctx) -> Pose:
    g = lid_geo(ctx)
    c = ctx.scene.obj(CUP)
    Rc, pc = np.asarray(c.R, float), np.asarray(c.pos, float)
    return Pose(pc + Rc @ np.array([0.0, 0.0, g["lid_z"] + LID_DROP]), np.asarray(ctx.scene.obj(LID).R, float).copy())


def snapped(ctx) -> bool:
    g = lid_geo(ctx)
    c, l_ = ctx.scene.obj(CUP), ctx.scene.obj(LID)
    rel = np.asarray(c.R, float).T @ (np.asarray(l_.pos, float) - np.asarray(c.pos, float))
    return abs(rel[2] - g["lid_z"]) <= SNAP_DZ and float(np.hypot(rel[0], rel[1])) <= SNAP_XY


def snapped_held(ctx) -> bool:
    """snapped() for SNAP_HOLD_S in a row (an impact dipped the lid through the band for one tick)."""
    bb = ctx.blackboard
    if not snapped(ctx):
        bb["s38_snap_t0"] = None
        return False
    if bb.get("s38_snap_t0") is None:
        bb["s38_snap_t0"] = ctx.t
    return ctx.t - bb["s38_snap_t0"] >= SNAP_HOLD_S


def heel_point(ctx):
    g = lid_geo(ctx)
    o = ctx.scene.obj(LID)
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, -HEEL_BACK, g["top_z"]])


def press_hand() -> dict:
    """The pressing hand: palmpress's relaxed flat hand with the thumb laid alongside the index in the palm plane (CMC
    abduction / opposition 0, MCP / IP 6 deg): with the default thumb (CMC abd 17 deg, opp 23 deg) its tip hung ~2 cm
    under the palm and met the lid's edge first, tipping it off the cup."""
    q = PM.flat_q("R")
    q.update({"R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": THUMB_ABD, "R_thumb_cmc_opp": 0.0, "R_thumb_mcp_flex": 0.1,
              "R_thumb_ip_flex": 0.1})
    return q


def press_plan(ctx):
    bb = ctx.blackboard
    if "s38_pplan" not in bb:
        bb["s38_pplan"] = PM.plan(ctx, "R", heel_point(ctx), heading=(0.0, 1.0, 0.0), yaws=(0.0, -10.0, 10.0, -20.0),
                                  tilt=PRESS_TILT, gap=0.035, hand_q=press_hand())
        ctx.mark(event="s38_press_plan", err_mm=round(bb["s38_pplan"]["err"] * 1e3, 1), yaw=bb["s38_pplan"]["yaw"])
    return bb["s38_pplan"]


# ---- palm-collider-aware press (palmpress.plan_contact) --------------------------------------------
HK_MODE = E("HK_MODE", "contact")       # "contact" | "heel" (palmpress.plan)
HK_TILTS = tuple(float(x) for x in E("HK_TILTS", "50,45,55").split(","))
HK_YAWS = tuple(float(x) for x in E("HK_YAWS", "35,25,40,15").split(","))
HK_ROLLS = tuple(float(x) for x in E("HK_ROLLS", "-10,-20,0").split(","))
HK_OFFS = tuple(tuple(float(v) / 1e3 for v in o.split(":")) + (0.0,) for o in E("HK_OFFS", "0:-8,0:-5,-4:-8,4:-8").split(","))
HK_REST = float(E("HK_REST", "0.002"))   # other hand geoms >= 2 mm above the lid when the patch touches
HK_TRUNK = E("HK_TRUNK", "1") == "1"     # the press may flex the trunk (elbow reserve: a dev run straightened the elbow, stalled)
HK_GAP = float(E("HK_GAP", "0.025"))  # 25 mm + v_free 25 mm/s snaps 1.25 s sooner than 30 mm, 15 mm/s, same force


def _lid_clear(ctx, Ll, r):
    """Per hand sphere (lid frame Ll, radius r): vertical descent to the lid (top disc, spout box top), the contact
    point and the contact normal's z (the lid's geometry from ctx.kin's model: geoms cup_lid_top / cup_lid_spout)."""
    g = lid_geo(ctx)
    tp, ts = _geom(ctx, f"{LID}_top")
    top, rad = g["top_z"], float(ts[0])
    lo = g["spout_c"] - g["spout_half"]
    hi = g["spout_c"] + g["spout_half"]
    n = len(r)
    rho = np.hypot(Ll[:, 0], Ll[:, 1])
    dh = np.maximum(0.0, rho - rad)
    ok = dh < r
    t = np.where(ok, Ll[:, 2] - top - np.sqrt(np.maximum(r ** 2 - dh ** 2, 0.0)), 9.0)
    nz = np.where(ok, np.sqrt(np.maximum(r ** 2 - dh ** 2, 0.0)) / r, 1.0)
    zc = np.full(n, top)
    q = np.clip(Ll[:, :2], lo[:2], hi[:2])
    dh2 = np.linalg.norm(Ll[:, :2] - q, axis=1)
    t2 = np.where(dh2 < r, Ll[:, 2] - hi[2] - np.sqrt(np.maximum(r ** 2 - dh2 ** 2, 0.0)), 9.0)
    b = t2 < t
    return np.where(b, t2, t), np.where(b, np.sqrt(np.maximum(r ** 2 - dh2 ** 2, 0.0)) / r, nz), np.where(b, hi[2], zc)


def _accept(ctx, P0, sph):
    """The palm patch meets the lid's flat top first, with vertical normals, and every other hand geom (fingers,
    thumb, the rest of the palm) is >= HK_REST above the lid (spout included) at that moment."""
    o = ctx.scene.obj(LID)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    Ll = np.array([R.T @ (c - p) for c, _ in sph])
    r = np.array([rr for _, rr in sph])
    t, nz, zc = _lid_clear(ctx, Ll, r)
    tm = float(t.min())
    cs = t <= tm + 0.002
    if float(nz[cs].min()) < 0.9 or float(zc[cs].max()) > lid_geo(ctx)["top_z"] + 1e-4:
        return False
    rest = t[~cs]
    return rest.size == 0 or float(rest.min()) - tm >= HK_REST


def contact_point(ctx):
    g = lid_geo(ctx)
    o = ctx.scene.obj(LID)
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, 0.0, g["top_z"]])


def press_plan_contact(ctx):
    bb = ctx.blackboard
    if "s38_pplan" not in bb:
        o = ctx.scene.obj(LID)
        R = np.asarray(o.R, float)
        offs = tuple(tuple(R @ np.asarray(of, float)) for of in HK_OFFS)
        b = PM.plan_contact(ctx, "R", contact_point(ctx), hand_q=press_hand(), heading=(0.0, 1.0, 0.0), yaws=HK_YAWS,
                            tilts=HK_TILTS, rolls=HK_ROLLS, gap=HK_GAP, offsets=offs, accept=_accept)
        bb["s38_pplan"] = b
        bb["hk_target"] = (None if b is None else np.asarray(R.T @ np.asarray(b["off"], float), float))
        ctx.mark(event="hk_press_plan", ok=b is not None, **({} if b is None else dict(
            err_mm=round(b["err"] * 1e3, 1), tilt=b["tilt"], yaw=b["yaw"], roll=b["roll"], n_low=b["n_low"],
            off_mm=np.round(np.asarray(b["off"]) * 1e3, 1).tolist(), heel_mm=np.round(b["heel"] * 1e3, 1).tolist())))
    return bb["s38_pplan"]


def press_point(ctx):
    """The planned contact-patch target on the lid top (lid frame offset fixed at plan time), from the lid's pose now."""
    off = ctx.blackboard.get("hk_target")
    o = ctx.scene.obj(LID)
    return contact_point(ctx) + np.asarray(o.R, float) @ (np.zeros(3) if off is None else off)


class _HeelLate(PM.PalmPress):
    """PalmPress whose driven point (heel) is read from the press plan at start (plan_contact's patch centre)."""

    def start(self, ctx):
        b = press_plan_contact(ctx)
        if b is not None:
            self.heel = np.asarray(b["heel"], float)
        super().start(ctx)


class LidPP(PP.PinchPickPlace):
    """PinchPickPlace with the hover servo repeated: after each servo the lid hangs still for DWELL_S, its measured
    position (obs) is compared with the hover goal over the cup again, and the hover / descent knots are shifted by the
    accumulated error until it is within SERVO_TOL_M across (at most SERVO_N passes), as a person lines a lid up over
    a cup before lowering it. One pass left the lid 9-11 mm off (the arm's sag changes with the shift)."""

    def _err(self, ctx):
        o = ctx.scene.obj(self.obj)
        return (np.asarray(self.G.p, float) + np.array([0.0, 0.0, self.hover])) - np.asarray(o.pos, float)

    def step(self, ctx):
        ph0 = self.phase
        if ph0 == "dwell":
            self._arm(ctx, [self.q_hov2[n] for n in self.names])
            self._grip(ctx)
            if ctx.t - self.t_dw >= DWELL_S:
                e = self._err(ctx)
                if float(np.hypot(e[0], e[1])) > SERVO_TOL_M and self.n_srv < SERVO_N:
                    self.E = self.E + e
                    Wh, Wd = self.poses[3], self.poses[4]
                    c2, _, _ = self._chain(ctx, [Pose(Wh.p + self.E, Wh.R), Pose(Wd.p + self.E, Wd.R)],
                                           [self.q_grip, self.q_grip])
                    self.q_hov, (self.q_hov2, self.q_down) = self.q_hov2, (c2[0], c2[1])
                    self.n_srv += 1
                    ctx.mark(skill=self.name, event="servo", err_mm=np.round(e * 1e3, 1).tolist(), n=self.n_srv)
                    self.phase, self.t0 = "servo", ctx.t
                else:
                    ctx.mark(skill=self.name, event="servo_ok", err_mm=np.round(e * 1e3, 1).tolist(), n=self.n_srv)
                    self.phase, self.t0, self.zd = "down", ctx.t, 0.0
            return PP.Status.RUNNING
        st = super().step(ctx)
        if ph0 == "carry" and self.phase == "servo":
            self.E, self.n_srv = self._err(ctx), 1
        if ph0 == "servo" and self.phase == "down":
            self.phase, self.t_dw = "dwell", ctx.t
        return st


def lid_steps(ctx, after=None, when=None) -> list:
    pp = LidPP("R", LID, grasp=rim_pinch if GRASP == "rim" else spout_pinch, goal=lid_goal, tip=GRASP != "rim", grip_load=PINCH_LOAD, k_grip=6e-3,
                           open_margin=OPEN_MARGIN, hover=HOVER, seek=SEEK, v_down=V_DOWN, retreat=0.06,
                           trunk=True, keep_out_kw={"containers": "exact", **LID_KO_TRUNK})
    return [
        Step("R_lidpp", pp, lane="R", after=after, overlap_s=0.2 if after else 0.0, when=when),
        Step("R_preach", JP.JointPathReach("R", PM.reach_target(press_plan_contact if HK_MODE == "contact" else press_plan),
                                           T=float(E("S69_PT", "1.0")), vias=((0.0, -0.02, 0.06),),
                                           pre=(0.0, -0.02, 0.02)), lane="R", after="R_lidpp",
             when=BP.step_is("R_lidpp", "done")),
        Step("R_press", (_HeelLate if HK_MODE == "contact" else PM.PalmPress)(
            "R", press_point if HK_MODE == "contact" else heel_point, (LID,), snapped_held, hand_q=press_hand(),
            F_touch=0.8, F_set=F_SET, F_max=F_MAX, v_free=float(E("HK_VF", "0.035")), v_press=0.012, seek_max=0.06 + HK_GAP, axis_max=0.012,
            hold_s=0.35, retract=0.04, retract_T=0.6, timeout_s=8.0, fk=E("HK_FK", "commanded"),
            extra_joints=PT.TRUNK_FLEX if HK_TRUNK else ()), lane="R", after="R_preach"),
    ]


def nom_reach(step) -> None:
    """The cap reach's per-tick IK pulled from its start toward a plan-time restarts solve of its goal (the Reach's
    own retry_branch nominal, used here on the first attempt). Without it the reach inherited an adducted branch from
    the upright trunk (shoulder abd -20, wrist flexed 62-68 deg; drink_water's run: abd 44, wrist -26) and the tripod
    closed degraded (middle 7-9 N), the strokes slipping 40-60 %."""
    from hoigenbench.skills.reach import ArmDriver
    inner = step.skill.__dict__.get("_s", step.skill)
    orig = inner.start

    def start(ctx):
        orig(ctx)
        inner._branch_nominal(ctx, ArmDriver.of(ctx, inner.side))
    inner.start = start


BRANCH = E("S65_BR", "")                  # steps whose reach picks its IK branch at start ("R_reach_lid,R_reach_lid2")
BRANCH_W = float(E("S65_BW", "1.0"))       # weight of the forearm misalignment (deg) vs the wrist bend (deg) in that choice


def branch_reach(step, obj) -> None:
    """The reach's per-tick IK pulled toward the most comfortable of the library's IK branches for its own goal
    (the tripod wrist pose on the cap): at its start the goal is solved from the current posture and from each of
    kin.SEEDS; among the solutions that reach it (kin ok), the one with the least forearm misalignment to the cap's
    axis plus wrist bend (|flex| + |dev|, deg) becomes the nominal (the cost of twist.stroke_window). Without it the
    reach kept the warm branch: on the sippy start an adducted, wrist-flexed arm (shoulder abd -10, wrist flex +57 deg;
    drink_water's run: abd 35, wrist -25), the strokes slipping 25-65 %."""
    from hoigenbench.skills.kin import ARM, SEEDS, TRUNK
    from hoigenbench.skills.reach import ArmDriver
    inner = step.skill.__dict__.get("_s", step.skill)
    orig = inner.start

    def start(ctx):
        orig(ctx)
        kin = ctx.kin
        a = np.asarray(ctx.scene.obj(obj).axis, float)
        a = a / np.linalg.norm(a)
        kw = {"hand_q": inner.shape.at(1.0)} if inner.shape is not None else {}
        cands, best = [], None
        for k, seed in enumerate([None] + list(SEEDS)):
            try:
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                if seed is not None:
                    kin.set_commanded({f"R_{j}": float(np.radians(v)) for j, v in zip(ARM[2:], seed)})
                sol = kin.solve("R", inner.G, keep_out=inner._ko, iters=200, restarts=False, **kw)
            except Exception as e:                   # noqa: BLE001
                cands.append([k, repr(e)[:60]])
                continue
            u = np.asarray(kin.wrist("R").p) - np.asarray(kin.body_pose("RightForeArm").p)
            mis = float(np.degrees(np.arccos(min(1.0, abs(float(u @ a)) / np.linalg.norm(u)))))
            wr = float(np.degrees(abs(sol.targets.get("R_wrist_flex", 0.0)) + abs(sol.targets.get("R_wrist_dev", 0.0))))
            cost = BRANCH_W * mis + wr
            cands.append([k, bool(sol.ok), round(1e3 * sol.pos_err_m, 1), round(mis, 1), round(wr, 1),
                          round(float(np.degrees(sol.targets.get("R_shoulder_abd", 0.0))), 1)])
            if sol.ok and (best is None or cost < best[0]):
                best = (cost, k, sol)
        if best is not None:
            ArmDriver.of(ctx, "R").q_nom = {n: float(v) for n, v in best[2].targets.items()
                                            if n not in TRUNK and n.startswith("R_")}
        ctx.mark(event="s65_branch", step=step.name, pick=None if best is None else best[1], cands=cands)
    inner.start = start


KO_DROP = json.loads(E("S66_KODROP", "{}"))   # DEV probe {step: [keep-out names to drop]}


def ko_probe(step, drop) -> None:
    """DEV probe: log the reach's keep-out names at its start and drop the named ones."""
    from hoigenbench.skills.reach import ArmDriver
    inner = step.skill.__dict__.get("_s", step.skill)
    orig = inner.start

    def start(ctx):
        orig(ctx)
        ko = list(inner._ko or [])
        names = [getattr(k, "name", "") for k in ko]
        if drop:
            inner._ko = [k for k in ko if getattr(k, "name", "") not in drop]
            ArmDriver.of(ctx, inner.side).keep_out = inner._ko
        ctx.mark(event="s66_ko", step=step.name, names=names, drop=list(drop))
    inner.start = start


ASIDE = E("S66_ASIDE", "0") == "1"       # after the recap the left hand sets the jug back at its start place
ASIDE_T = float(E("S66_ASIDE_T", "1.2"))
ASIDE_TO = float(E("S66_ASIDE_TO", "2.8"))   # Place timeout: the wrap slid ~2 cm down the jug in the re-screw hold, so the
                                              # hand's edge meets the table with the jug's base ~9 mm up; let go there


def step_over(name):
    """The step has ended, done or skipped (a skipped L_aside must not stall the left hold and the lid chain)."""
    return lambda c: c.blackboard.get("steps", {}).get(name) in ("done", "skipped")
ASIDE_DXY = tuple(float(x) for x in E("S66_ASIDE_DXY", "-0.18,0.05").split(","))   # from the work spot
TRUNK_HOME = E("S66_TH", "end")          # "end": the trunk sits back with R_home; "before": before the lid pick
LID_CUE = E("S66_LIDCUE", "aside")        # the lid pick starts when the jug is set aside ("aside") or at R_release ("release")
LEAN_DEG = float(E("S66_LEAN", "-8.5"))      # summed trunk side bend (deg, < 0 = toward the left) the left reach settles in
LEAN_SPLIT = {"Spine1_lat": 0.31, "Spine2_lat": 0.42, "Chest_lat": 0.27}   # drink_water's split (-2.6 / -3.6 / -2.3)


def lean_reach(step, lean_deg) -> None:
    """The left reach's per-tick IK (trunk claimed) pulled toward a trunk side bend of lean_deg (summed over the
    spine and chest, split as in drink_water's run) instead of its previous tick's trunk (no restoring pull: the
    lean was path-dependent, +4 deg on the sippy start vs -8.5 deg in drink_water)."""
    from hoigenbench.skills.reach import ArmDriver
    inner = step.skill.__dict__.get("_s", step.skill)
    orig = inner.start

    def start(ctx):
        orig(ctx)
        drv = ArmDriver.of(ctx, inner.side)
        names = list(ctx.info["actuator_names"])
        init = np.asarray(ctx.info["init_targets"], float)
        qn = {n: float(init[names.index(n)]) + np.radians(lean_deg) * w for n, w in LEAN_SPLIT.items() if n in names}
        drv.q_nom = {**(drv.q_nom or {}), **qn}
        ctx.mark(event="s66_lean", step=step.name, q_nom_deg={n: round(float(np.degrees(v)), 1) for n, v in qn.items()})
    inner.start = start


R_HOME_JOINT = E("S69_RHJ", "1") == "1"
R_HOME_T = float(E("S69_RHT", "2.5"))
R_HOME_VIA = E("S69_RHV", "1") == "1"


# 2026-12-14: home trim. JointHome ends 5-9 deg short of the t = 0 joint values on the arm (steady-state PD / gravity
# error: R wrist 6.6 cm, L wrist 6.3 cm from their start in a dev run, E8 needs <= 5 cm). The trim adds a slow integral of the
# measured tracking error (planned minus measured; arm joints only, not the trunk or fingers) to the minimum-jerk command after 60 % of T.
HOME_TRIM = E("P14B_TRIM", "1") == "1"
HOME_KI = float(E("P14B_KI", "1.5"))        # 1/s
HOME_LIM = float(E("P14B_LIM", "0.15"))     # rad
HOME_REST = float(E("P14B_REST", "1.5"))    # s of trim after the minimum-jerk path
HOME_F = float(E("P14B_F", "0.8"))          # the trim starts at this fraction of T (0.6 pushed the thumb into the table edge at 121.5 s)
from hoigenbench.skills.kin import TRUNK as _TRUNK  # noqa: E402
from hoigenbench.skills.reach import commanded as _commanded, write as _write  # noqa: E402


class JointHomeTrim(FH.JointHome):
    name = "joint_home_trim"

    def __init__(self, side, T=2.5, trunk=False, knots=None, rest_s=None, timeout_s=8.0):
        super().__init__(side, T=T, rest_s=HOME_REST if rest_s is None else rest_s, trunk=trunk, knots=knots,
                         timeout_s=timeout_s)

    def start(self, ctx):
        super().start(ctx)
        self.arm_n = [n for n in self.q1 if n.split("_")[1] not in FH.FINGERS and n not in _TRUNK]
        self.acc = {n: 0.0 for n in self.arm_n}

    def step(self, ctx):
        st = super().step(ctx)
        tt = ctx.t - self.t0
        if tt > HOME_F * self.T and HOME_KI > 0:
            ctx.kin.sync(ctx.obs["mj_qpos"])
            m = ctx.kin.get(self.arm_n)
            q = _commanded(ctx, self.arm_n)
            for n in self.arm_n:
                if n in m:
                    self.acc[n] = float(np.clip(self.acc[n] + HOME_KI * (q[n] - m[n]) / 60.0, -HOME_LIM, HOME_LIM))
            _write(ctx, {n: q[n] + self.acc[n] for n in self.arm_n if n in q})
        return st


def home_via(ctx) -> dict:
    """JointHome's via (a pull at mid-path, no stop): the elbow and wrist reach their rest values early and the
    shoulder stays at its press value through mid-path, so the hand first folds up and back off the lid, then lowers
    (as people withdraw a hand). Without it the straight joint path lowered the fingers onto the lid within 0.5 s
    (an official try: hand on the lid from 119.97 s, X5 0)."""
    from hoigenbench.skills.reach import commanded
    names = ["R_shoulder_flex", "R_shoulder_abd", "R_elbow_flex", "R_wrist_flex"]
    q0 = commanded(ctx, names)
    init = ctx.info["init_targets"]
    an = list(ctx.info["actuator_names"])
    q1 = {n: float(init[n] if isinstance(init, dict) else init[an.index(n)]) for n in names}
    return {"R_shoulder_flex": q0["R_shoulder_flex"], "R_shoulder_abd": q0["R_shoulder_abd"],
            "R_elbow_flex": q1["R_elbow_flex"], "R_wrist_flex": q1["R_wrist_flex"]}
WORK_SPOT = tuple(float(x) for x in E("S69_WS", "-0.07,0.05").split(","))   # re-screw set-down spot (x from the chest midline, y)
SCREW_SEATED_S = float(E("S69_SS", "0.3"))
PINCH1_WINDOW = float(E("S69_PW", "0"))   # first cap pinch: the tripod must form within close_T + this of first touch (0: preset's 3.0 s)
LID_CUE2 = E("S69_CUE", "trunk")    # "trunk": the lid pick after trunk_home; "release": after both releases   # R_screw ends once the cap is seated (E5's tolerance) this long


def cap_seated_here(ctx) -> bool:
    """events.cap_seated with this scene's cap name: the obs extra keys are <cap>_thread_h / _engaged
    (jug_cap_thread_h here; events.cap_seated reads cap_thread_h, drink_water's name, so it was always False and the
    re-screw went on 4.9 s past E5). Tolerance = the rubric's: min(1.5 mm, 10 % of h_free - h_seat)."""
    c = ctx.info["constants"]["objects"][BP.LID]
    e = ctx.obs["extra"]
    k = f"{BP.LID}_thread_h"
    if k not in e:
        return False
    h_seat, h_free = float(c["h_seat"]), float(c["h_free"])
    h = float(e[k])
    h = h * 1e-3 if h > 1.0 else h
    return bool(e.get(f"{BP.LID}_thread_engaged")) and abs(h - h_seat) <= min(0.0015, 0.1 * (h_free - h_seat))


S65_TUNE = json.loads(E("S65_TUNE", '{"pour_fallback_s": 1.5, "steady_stall_s": null}'))   # {TUNE key: value} set on bottle_pour.TUNE
S65_KWX = json.loads(E("S65_KWX", '{"screw_kw": {"n_strokes": 10}}'))     # {dict TUNE key: {k: v}} merged via kw_extra


class Policy(_pol.PlanPolicy):
    def build(self, info, ctx):
        if STAGE == "lid":
            return Plan(*lid_steps(ctx), Step("R_home", Home("R"), lane="R", after="R_press", overlap_s=0.2))
        if PINCH1_WINDOW:
            pz = BP.POSES[BP.TUNE["pose"]]
            pz["pinch_kw"] = {**pz["pinch_kw"], "window_s": PINCH1_WINDOW}
        if PRESENT_DX == PRESENT_DX:
            BP.POSES["tilted50"]["present_dx"] = PRESENT_DX
        if NO_JC:
            BP.TUNE["step_joint_cost"] = {}
        BP.TUNE.update(S65_TUNE)
        if S65_KWX:
            kx = dict(BP.TUNE.get("kw_extra") or {})
            for k, v in S65_KWX.items():
                kx[k] = {**(kx.get(k) or {}), **v}
            BP.TUNE["kw_extra"] = kx
        BP.TAIL_ARGS[BP.TUNE["tail_args"]] = {**BP.TAIL_ARGS[BP.TUNE["tail_args"]], "work_spot": WORK_SPOT}
        plan = BP.build_plan(info, ctx)
        if SCREW_SEATED_S > 0:
            plan.by_name("R_screw").until = EV.held_for(cap_seated_here, SCREW_SEATED_S)
        if LEAN_DEG:
            lean_reach(plan.by_name("L_reach"), LEAN_DEG)
        for nm, dr in KO_DROP.items():
            ko_probe(plan.by_name(nm), dr)
        for nm in [x for x in BRANCH.split(",") if x]:
            branch_reach(plan.by_name(nm), BP.LID)
        if PRESENT_YAW_KW:
            plan.by_name("L_present").skill.yaw_kw = dict(PRESENT_YAW_KW)
        names = [s.name for s in plan.steps]
        if NOM_REACH:
            nom_reach(plan.by_name("R_reach_lid"))
        r_home = plan.by_name("R_home")
        keep = [s for s in plan.steps if s.name != "R_home"]
        cue = BP.step_is("trunk_home", "done") if "trunk_home" in names else BP.step_is("L_home", "done")
        if ASIDE:
            ws = ctx.blackboard["work_spot_xy"]
            aside = Step("L_aside", Place("L", BP.SRC, spot_xy=(float(ws[0]) + ASIDE_DXY[0], float(ws[1]) + ASIDE_DXY[1]),
                                          T=ASIDE_T, timeout_s=ASIDE_TO), lane="L", after="L_hold_table", when=BP.step_is("R_release", "done"),
                         on_fail=Skip())
            plan.by_name("L_hold").until = step_over("L_aside")
            lrel = plan.by_name("L_release")
            lrel.after = "L_aside"
            k = [s.name for s in keep].index("L_release")
            keep.insert(k, aside)
            cue = step_over("L_aside") if LID_CUE == "aside" else None
            if "trunk_home" in names and TRUNK_HOME == "end":
                th = plan.by_name("trunk_home")
                th.after, th.when = "R_press", None
            elif "trunk_home" in names:
                cue = BP.step_is("trunk_home", "done")
        if LID_CUE2 == "release" and not ASIDE:
            # the lid pick starts once both hands are off the bottle (R_release, L_release); the trunk sits back
            # with R_home at the end instead of sitting up and leaning again for the lid (1.5 s lost)
            cue = BP.step_is("L_release", "done")
            if "trunk_home" in names:
                th = plan.by_name("trunk_home")
                th.after, th.when = "R_press", None
        lid = lid_steps(ctx, after="R_release", when=cue)
        r_home.after = "R_press"
        r_home.when = None
        if R_HOME_JOINT:
            # the right hand (and the trunk) back to the start posture along one minimum-jerk joint path (finehand.
            # JointHome): the Cartesian Home after the press swung the arm at 2.7-3.1 m/s, ~5 Hz (119.4-119.7 s; the earlier
            # stage runs 1.5-2.1 m/s), a joint path cannot
            r_home = Step("R_home", FH.JointHome("R", T=R_HOME_T, trunk=True, knots=home_via if R_HOME_VIA else None),
                          lane="R", after="R_press")
        if HOME_TRIM:
            r_home = Step("R_home", JointHomeTrim("R", T=R_HOME_T, trunk=True, knots=home_via if R_HOME_VIA else None),
                          lane="R", after="R_press")
            return Plan(*keep, *lid, r_home,
                        Step("L_trim", JointHomeTrim("L", T=R_HOME_T, trunk=False), lane="L", after="R_press", on_fail=Skip()))
        return Plan(*keep, *lid, r_home)
