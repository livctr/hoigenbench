"""Reference plan for close_shower_curtain v3 (ADL-040, standing), 2026-12-03.

Task v3: the liner hangs INSIDE the tub (rod y 0.11), the refined grasp zone is at chest height
(z 1.28), the body stands at [0.04, -0.30]. No tuck: the hem hangs inside the tub; the plan keeps the drawn edge inside
the rim line (pinch y >= the front wall's inner face).
Chain (the plan-time gate, re-run on v3):
  A  L pinches the leading edge at z 1.32 (pad pinch, thumb on the room face) and draws it to x 0.03;
  H  R pinches the edge 8 cm lower, under L's still pinch (hand-over); L opens and slips off past the free edge;
  B  R draws the edge to x 0.70 (far wall 0.76), opens, retreats toward the room and goes home; L goes home once R's
     hand has moved away.
Every arm path: _lib/armplan plan_path(posture="adl", trunk="fixed"), planned when its step starts from obs (the live
leading edge from extra/curtain_verts + the "lead" landmark, the tub from the constants), executed by FH.JointPath.
The pinch attitude per knot (fingers' heading th about the edge, spin psi about the vertical edge line, thumb side us)
is PINNED from the plan-time gate (no plan-time search). Only the hand shape is a constant (EdgeGrip PinchShape).
Dev knobs are read only with CSC_DEV=1 (defaults = the plan).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _lib import armplan as AP  # noqa: E402
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import posture as PO  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

_ENV = os.environ if os.environ.get("CSC_DEV") == "1" else {}


def _f(k, d):
    return float(_ENV.get(k, d))


def _picks(k, d):
    """'th/psi,th/psi,...' -> [(th, psi)] (deg)."""
    return [tuple(float(v) for v in p.split("/")) for p in _ENV.get(k, d).split(",")]


CUR = "curtain"
ALLOW = ("curtain", "curtain_c00", "curtain_c10", "curtain_c01", "curtain_c11")
X_HAT, Y_HAT, Z_HAT = np.eye(3)
W_OPEN, W_CLOSE, E_GRIP = 0.045, 0.005, _f("EGRIP", "0.35")
K_SQ = _f("KSQ", "1.5")             # closed pinch target past contact (a1: at the 5 mm grid end the L pads held 1-2 N)
E_GRIP_B = _f("EGRIPB", "0.6")     # R's grip for stroke B (d5: at 0.35 the pinch slid off the edge at x 0.52)
TUG = _f("TUG", "0.15")             # m: B's end: the pinch lowered this much (0.15 -> lead mean 0.695 after release; 0.12 -> 0.66) (the taut lead strip drags the lead ring on)
T_TUG, T_TUG_HOLD = _f("TTUG", "0.8"), _f("TTUGH", "0.5")
Z_A = _f("ZA", "1.30")              # m: L's pinch height (the refined zone is centred at rod_z - pinch_drop = 1.28)
DZ_H = _f("DZH", "-0.08")           # m: R takes the edge this far under L's pinch
INSET = _f("INSET", "0.035")        # m: pinch centre in from the leading edge (C1: <= 10 cm)
PRE_GAP = _f("PREGAP", "0.05")      # m: the pre pose's pinch centre this far beyond the free edge (+x, open side)
X_MID = _f("XMID", "0.00")          # m: L's last pinch x, 8 cm left of the body (gate: 1 cm right of the body the L wrist sits
                                    # on its deviation stop, 8 cm left no flag)
X_END = _f("XEND", "0.70")          # m: R's last pinch x (far wall 0.76; the edge 3.5 cm further)
Y_PULL = _f("YPULL", "0.09")        # m: the pinch's y during the pulls (front wall inner face 0.08, rod 0.11): the
                                    # edge stays inside the rim line, so the hem hangs inside the tub
# pinned pinch attitudes (th, psi) per goal, from the v3 gate, thumb side us = +1
PK_A = _picks("PKA", "-30/-15,-30/-15,-60/-15,-60/-15,-90/-45,-90/-45")   # [0] unused, pull1..4
TH_A = _f("THA", "-30")             # deg: L's grasp: fingers 30 deg down from "into the cloth" (plan-time gate)
PSI_A = tuple(float(v) for v in _ENV.get("PSIA", "-40/-30").split("/"))   # deg: L's grasp spin, clipped
INSET_A = _f("INSA", "0.05")        # m: along the strip (it runs diagonally into the tub at the bunched start)
PK_H = _picks("PKH", "0/30")                                              # H_MODE edge: hand-over grasp (pre = grasp's)
H_MODE = _ENV.get("HMODE", "fold")   # fold: R pinches the curled edge fold; panel: the flat panel behind it; edge: the edge itself (first version)
INSET_H = _f("INSH", "0.07")        # m: R's pinch centre this far in (-x) from the edge vertex (the flap is 3-4 cm wide)
DY_H = _f("DYH", "0.0")             # m: R's jaw centre vs the panel's median y
TH_H = _f("THH", "0")               # deg: R's fingers' heading tilt (gate at the hand-over: th -30..30 reachable)
PSI_H = tuple(float(v) for v in _ENV.get("PSIH", "0/30").split("/"))    # deg: R's reachable spin window (gate)
PSI_H_OFF = _f("PSIHO", "0")
W_OPEN_H = _f("WOPH", "0.065")   # m: R's open aperture (h3: at 0.045 the tips, 6.5 cm apart, caught the fold's legs)
FOLD_IN = _f("FOLDIN", "0.03")      # m: H_MODE fold: R's pinch centre this far in from the fold's outermost point
REFRESH_H = _ENV.get("REFH", "1") == "1"
PK_B = _picks("PKB", "30/-45,30/-45,0/-45,-60/-45,-90/-45")              # pull1..5
EXIT_L = tuple(float(v) for v in _ENV.get("EXL", "0.06/-0.02/0.03").split("/"))     # L slips off past the free edge (+x)
BACK_L = tuple(float(v) for v in _ENV.get("BKL", "0.03/-0.12/-0.08").split("/"))   # (d5: a room-side exit dragged the sheet, 40 N)
EXIT_R = tuple(float(v) for v in _ENV.get("EXR", "0.02/-0.10/-0.03").split("/"))    # from the tug's end: toward the room
BACK_R = tuple(float(v) for v in _ENV.get("BKR", "-0.10/-0.12/-0.15").split("/"))   # (the free edge is on the thumb's side)
W_OPEN_R = _f("WOPR", "0.08")       # m: R opens wide before the exit (h6: the index tip dragged the fold at 0.045)
L_GO = _f("LGO", "0.20")            # m: L heads home once R's wrist is this far right of its hand-over x
T_PULL_A, T_PULL_B = _f("TPA", "3.0"), _f("TPB", "4.0")      # s: ~0.4 m/s draws (C2: light pull)
T_CLOSE, T_OPEN, T_HOME = 0.35, 0.3, 1.8
T_SETTLE, T_SLIDE, SETTLE_CAP = _f("TSET", "0.5"), _f("TSLIDE", "0.7"), _f("SCAP", "0.03")
STAGE = _ENV.get("STAGE", "AHB")


def _href():
    if H_MODE == "edge":
        return ()
    return ((lambda ctx, tag: h_targets(ctx, tag)) if REFRESH_H else None), W_OPEN_H


def efforts(side, e):
    return {f"{side}_{f}": e for f in ("thumb", "index", "middle", "ring", "little")}


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Flag(Skill):
    def __init__(self, key):
        self.key, self.claims, self.timeout_s, self.name = key, (), 2.0, f"flag_{key}"

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class WaitFor(Skill):
    """DONE once cond(ctx) holds (a blackboard flag or a measured condition)."""

    def __init__(self, name, cond, timeout_s=30.0):
        self.cond, self.claims, self.timeout_s, self.name = cond, (), timeout_s, name

    def start(self, ctx):
        pass

    def step(self, ctx):
        return Status.DONE if self.cond(ctx) else Status.RUNNING


def lead_at(ctx, z):
    """The live leading-edge vertex nearest height z."""
    C = ctx.info["constants"]["objects"][CUR]
    V = np.asarray(ctx.obs["extra"][CUR + "_verts"], float)
    L = V[np.asarray(C["landmarks"]["lead"], int)]
    return L[int(np.argmin(np.abs(L[:, 2] - z)))].copy()


def strip_dir(ctx, e, r0=0.03, r1=0.08):
    """Horizontal unit direction from the edge vertex e into the cloth (the strip 3-8 cm in; the bunched liner's lead
    panel runs diagonally into the tub, not along the rod), or -x if too few vertices."""
    V = np.asarray(ctx.obs["extra"][CUR + "_verts"], float)
    d = V - e
    r = np.hypot(d[:, 0], d[:, 1])
    m = (np.abs(d[:, 2]) < 0.03) & (r > r0) & (r < r1)
    if m.sum() < 2:
        return -X_HAT.copy()
    v = d[m].mean(0)
    v[2] = 0.0
    return v / max(np.linalg.norm(v), 1e-9)


def q_squeeze(grip):
    """The closed pinch posture driven K_SQ x (q(5 mm) - q(15 mm)) past the 5 mm aperture (the PinchShape grid ends at
    5 mm): on a 1 mm liner the pads then press (force set by the effort cap) instead of stopping 4 mm apart."""
    q5, q15 = grip.q(W_CLOSE), grip.q(W_CLOSE + 0.01)
    return {k: q5[k] + K_SQ * (q5[k] - q15[k]) for k in q5}


def pinch(grip, c, th, psi, w, us=1):
    """Pad pinch with its centre at c: thumb -> fingers along us*y (across the sheet), fingers heading
    cos(th)(-x) + sin(th) z (in the sheet plane, -x = into the cloth from the free edge), spun by psi about the
    vertical edge line through c."""
    a = math.cos(math.radians(th)) * (-X_HAT) + math.sin(math.radians(th)) * Z_HAT
    P = grip.wrist(np.asarray(c, float), us * Y_HAT, a, w)
    return PO.spin(P, c, Z_HAT, [psi])[float(psi)] if psi else P


BOX: dict = {}


def _plan(ctx, side, name, goals, hq, **kw):
    res = AP.plan_path(ctx, side, goals, hand_q=hq, allow=ALLOW, posture="adl", trunk="fixed", **kw)
    g = res.report.get("goals", [])
    print(f"PLAN {name} t {ctx.t:.2f} ok {res.ok} T {res.T} err_mm {[x['err_mm'] for x in g]} "
          f"clear {res.report.get('min_clearance_mm')}", flush=True)
    print(AP.table(res.report, f"{name} "), flush=True)
    ctx.mark(skill="plan", stage=name, ok=bool(res.ok), T=res.T, err_mm=[x["err_mm"] for x in g])
    BOX[name] = res
    return res


def plan_A_reach(ctx):
    """L's pre pose: the pinch frame aligned with the live strip (spin psi = the strip's heading - 180, clipped to
    PSI_A), its centre INSET_A along the strip from the edge, the pre PRE_GAP beyond the free edge along the strip."""
    grip = EP.EdgeGrip(ctx, "L", fingers=2, flat=False)
    e = lead_at(ctx, Z_A)
    din = strip_dir(ctx, e)
    psi = float(np.clip(math.degrees(math.atan2(din[1], din[0])) - 180.0, *PSI_A))
    a = math.radians(psi + 180.0)
    din = np.array([math.cos(a), math.sin(a), 0.0])
    c = np.array([e[0], e[1], Z_A]) + INSET_A * din
    BOX["cA"] = c
    th = TH_A
    BOX["A_pre"] = pinch(grip, c - (INSET_A + PRE_GAP) * din, th, psi, W_OPEN)
    BOX["A_grasp"] = pinch(grip, c, th, psi, W_OPEN)
    print(f"PLAN A edge {np.round(e, 3).tolist()} psi {psi:.1f} c {np.round(c, 3).tolist()}", flush=True)
    return _plan(ctx, "L", "A_reach", [BOX["A_pre"]], [grip.q(W_OPEN)])


def settle_plan(side, key, name, T, refresh=None, w_open=None):
    """Closed-loop corrective sub-movement to BOX[key] (armplan settle_goal: the wrist's static error measured now);
    refresh(ctx, name) first re-measures the targets from the live cloth."""
    def fn(ctx):
        if refresh is not None:
            refresh(ctx, name)
        grip = EP.EdgeGrip(ctx, side, fingers=2, flat=False)
        g = AP.settle_goal(ctx, side, BOX[key], cap_m=SETTLE_CAP)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        w = ctx.kin.wrist(side).p
        print(f"PLAN {name} wrist err mm {np.round(1e3 * (w - BOX[key].p), 1).tolist()} shift mm "
              f"{np.round(1e3 * (g.p - BOX[key].p), 1).tolist()}", flush=True)
        return _plan(ctx, side, name, [g], [grip.q(w_open or W_OPEN)], T=T, idle=None)
    return fn


def plan_A_pull(ctx):
    grip = EP.EdgeGrip(ctx, "L", fingers=2, flat=False)
    c = BOX["cA"]
    pts = [c + s * np.array([X_MID - c[0], Y_PULL - c[1], 0.0]) for s in (0.25, 0.5, 0.75, 1.0)]
    goals = [pinch(grip, p, th, psi, W_CLOSE) for p, (th, psi) in zip(pts, PK_A[1:5])]
    return _plan(ctx, "L", "A_pull", goals, [q_squeeze(grip)] * len(goals))


def panel_at(ctx, e, z, x0, x1, dz=0.02):
    """The live panel behind the leading edge at height z: (median y, spin psi) of the cloth vertices whose x lies
    x0..x1 in from the edge vertex e (the edge itself curls into a 3-4 cm flap; the flat panel runs along -x behind it,
    measured), and the flap's largest x within 8 cm of e."""
    V = np.asarray(ctx.obs["extra"][CUR + "_verts"], float)
    m = np.abs(V[:, 2] - z) < dz
    P = V[m]
    w = P[(P[:, 0] < e[0] - x0) & (P[:, 0] > e[0] - x1) & (np.abs(P[:, 1] - e[1]) < 0.08)]
    near = P[np.hypot(P[:, 0] - e[0], P[:, 1] - e[1]) < 0.08]
    xmax = float(near[:, 0].max()) if len(near) else float(e[0])
    BOX["y_fold"] = float(near[near[:, 0] > xmax - 0.02, 1].mean()) if len(near) else float(e[1])
    if len(w) < 2:
        return float(e[1]), 0.0, xmax, len(w)
    b = np.polyfit(w[:, 0], w[:, 1], 1)[0] if np.ptp(w[:, 0]) > 0.01 else 0.0
    psi = math.degrees(math.atan2(-b, -1.0)) - 180.0
    psi = (psi + 180.0) % 360.0 - 180.0
    return float(np.median(w[:, 1])), psi, xmax, len(w)


def h_targets(ctx, tag):
    """R's hand-over pinch from the live cloth: centre INSET_H in from the edge on the flat panel behind the
    curled flap (jaws across the panel: psi from the panel's heading, clipped to R's reachable window), the pre pose
    PRE_GAP beyond the flap's free end on the same line (the open jaws slide along the panel, -x)."""
    grip = EP.EdgeGrip(ctx, "R", fingers=2, flat=False)
    z = Z_A + DZ_H
    e = lead_at(ctx, z)
    yp, psi_p, xmax, n = panel_at(ctx, e, z, INSET_H - 0.02, INSET_H + 0.03)
    psi = float(np.clip(psi_p + PSI_H_OFF, *PSI_H))
    th = TH_H
    if H_MODE == "fold":   # pinch the folded edge FOLD_IN in from its outermost point (the edge curls back
        c = np.array([xmax - FOLD_IN, BOX["y_fold"] + DY_H, z])   # into a 5 cm U; the jaws cannot pass it)
    else:
        c = np.array([e[0] - INSET_H, yp + DY_H, z])
    BOX["cH"] = c
    BOX["H_pre"] = pinch(grip, np.array([max(xmax, e[0]) + PRE_GAP, c[1], z]), th, psi, W_OPEN_H)
    BOX["H_grasp"] = pinch(grip, c, th, psi, W_OPEN_H)
    print(f"PLAN H {tag} t {ctx.t:.2f} edge {np.round(e, 3).tolist()} panel y {yp:.3f} psi_p {psi_p:.1f} n {n} "
          f"xmax {xmax:.3f} psi {psi:.1f} c {np.round(c, 3).tolist()}", flush=True)
    return grip


def plan_H_reach(ctx):
    if H_MODE == "edge":
        return plan_H_reach_edge(ctx)
    grip = h_targets(ctx, "reach")
    return _plan(ctx, "R", "H_reach", [BOX["H_pre"]], [grip.q(W_OPEN_H)])


def plan_H_reach_edge(ctx):
    grip = EP.EdgeGrip(ctx, "R", fingers=2, flat=False)
    e = lead_at(ctx, Z_A + DZ_H)
    c = np.array([e[0] - INSET, max(float(e[1]), Y_PULL - 0.02), Z_A + DZ_H])
    BOX["cH"] = c
    th, psi = PK_H[0]
    BOX["H_pre"] = pinch(grip, c + (INSET + PRE_GAP) * X_HAT - 0.02 * Y_HAT, th, psi, W_OPEN)
    BOX["H_grasp"] = pinch(grip, c, th, psi, W_OPEN)
    print(f"PLAN H edge {np.round(e, 3).tolist()} c {np.round(c, 3).tolist()}", flush=True)
    return _plan(ctx, "R", "H_reach", [BOX["H_pre"]], [grip.q(W_OPEN)])


def plan_L_exit(ctx):
    grip = EP.EdgeGrip(ctx, "L", fingers=2, flat=False)
    c = BOX["cA"]
    c1 = np.array([X_MID, Y_PULL, c[2]])
    th, psi = PK_A[4]
    goals = [pinch(grip, c1 + np.asarray(EXIT_L), th, psi, W_OPEN), pinch(grip, c1 + np.asarray(BACK_L), th, psi, W_OPEN)]
    return _plan(ctx, "L", "L_exit", goals, [grip.q(W_OPEN)] * 2)


def plan_B_pull(ctx):
    grip = EP.EdgeGrip(ctx, "R", fingers=2, flat=False)
    c = BOX["cH"]
    xe = X_END - ((INSET_H - INSET) if H_MODE == "panel" else 0.0)
    pts = [c + s * np.array([xe - c[0], Y_PULL - c[1], 0.0]) for s in (0.2, 0.4, 0.6, 0.8, 1.0)]
    goals = [pinch(grip, p, th, psi, W_CLOSE) for p, (th, psi) in zip(pts, PK_B)]
    BOX["cB"] = pts[-1]
    return _plan(ctx, "R", "B_pull", goals, [q_squeeze(grip)] * len(goals))


def plan_B_tug(ctx):
    grip = EP.EdgeGrip(ctx, "R", fingers=2, flat=False)
    th, psi = PK_B[-1]
    return _plan(ctx, "R", "B_tug", [pinch(grip, BOX["cB"] - TUG * Z_HAT, th, psi, W_CLOSE)], [q_squeeze(grip)])


def plan_R_exit(ctx):
    grip = EP.EdgeGrip(ctx, "R", fingers=2, flat=False)
    c1 = BOX["cB"] - TUG * Z_HAT     # from the tug's end (from B's end the exit rose 10 cm and dragged 136 N)
    th, psi = PK_B[-1]
    goals = [pinch(grip, c1 + np.asarray(EXIT_R), th, psi, W_OPEN_R), pinch(grip, c1 + np.asarray(BACK_R), th, psi, W_OPEN_R)]
    return _plan(ctx, "R", "R_exit", goals, [grip.q(W_OPEN_R)] * 2)


class LazyHand(FH.HandTo):
    """HandTo whose goal hand posture is computed when the step starts."""

    def __init__(self, side, q_fn, T, **kw):
        super().__init__(side, {}, T, **kw)
        self.q1 = q_fn


def hand_q(side, w):
    if w == W_CLOSE:
        return lambda ctx: q_squeeze(EP.EdgeGrip(ctx, side, fingers=2, flat=False))
    return lambda ctx: EP.EdgeGrip(ctx, side, fingers=2, flat=False).q(w)


def steps_all():
    L, R = dict(lane="L"), dict(lane="R")
    gL = efforts("L", E_GRIP)
    gR = efforts("R", E_GRIP_B)
    if STAGE == "T":     # dev resume (snapshot with R holding at B's end): tug, let go, homes
        BOX["cB"] = np.array([X_END, Y_PULL, Z_A + DZ_H])
        return [Step("B_tug", AP.path_step("R", plan_B_tug, T=T_TUG, efforts=gR, hold_s=T_TUG_HOLD, name="B_tug"), **R),
                Step("R_open", LazyHand("R", hand_q("R", W_OPEN_R), T_OPEN, efforts=efforts("R", 0.2), name="R_open"),
                     after="B_tug", **R),
                Step("R_exit", AP.path_step("R", plan_R_exit, name="R_exit"), after="R_open", **R),
                Step("R_home", FH.JointHome("R", T=T_HOME), after="R_exit", **R),
                Step("rest", Rest(2.0), lane="watch", after="R_home")]
    rH = STAGE.startswith("r")   # dev resume (snapshot with L holding after A_pull): from H_reach on
    if rH:
        BOX["cA"] = np.array([X_MID, Y_PULL, Z_A])
    aH = {} if rH else dict(after="A_pull")
    s = [] if rH else [
        Step("A_reach", AP.path_step("L", plan_A_reach, hold_s=0.1, name="A_reach"), **L),
        Step("A_settle", AP.path_step("L", settle_plan("L", "A_pre", "A_settle", T_SETTLE), T=T_SETTLE, hold_s=0.15,
                                      name="A_settle"), after="A_reach", **L),
        Step("A_slide", AP.path_step("L", settle_plan("L", "A_grasp", "A_slide", T_SLIDE), T=T_SLIDE, hold_s=0.1,
                                     name="A_slide"), after="A_settle", **L),
        Step("A_close", LazyHand("L", hand_q("L", W_CLOSE), T_CLOSE, efforts=gL, name="A_close"), after="A_slide", **L),
        Step("A_pull", AP.path_step("L", plan_A_pull, T=T_PULL_A, efforts=gL, hold_s=0.1, name="A_pull"), after="A_close", **L),
    ]
    s += [
        Step("A_hold", LazyHand("L", hand_q("L", W_CLOSE), 0.1, efforts=gL, name="A_hold",
                                 hold_until=lambda ctx: ctx.blackboard.get("H_closed"), timeout_s=20.0), **aH, **L),
    ]
    if "H" not in STAGE:
        return s + [Step("rest", Rest(3.0), lane="watch", after="A_pull")]
    s += [
        Step("H_reach", AP.path_step("R", plan_H_reach, hold_s=0.1, name="H_reach"), **aH, **R),
        Step("H_settle", AP.path_step("R", settle_plan("R", "H_pre", "H_settle", T_SETTLE, *_href()), T=T_SETTLE, hold_s=0.15,
                                      name="H_settle"), after="H_reach", **R),
        Step("H_slide", AP.path_step("R", settle_plan("R", "H_grasp", "H_slide", T_SLIDE, *_href()), T=T_SLIDE, hold_s=0.1,
                                     name="H_slide"), after="H_settle", **R),
        Step("H_close", LazyHand("R", hand_q("R", W_CLOSE), T_CLOSE, efforts=gR, name="H_close"), after="H_slide", **R),
        Step("H_flag", Flag("H_closed"), lane="watch", after="H_close"),
        Step("L_open", LazyHand("L", hand_q("L", W_OPEN), T_OPEN, efforts=efforts("L", 0.2), name="L_open"),
             after="A_hold", **L),
        Step("L_exit", AP.path_step("L", plan_L_exit, name="L_exit"), after="L_open", **L),
        Step("L_flag", Flag("L_out"), lane="watch", after="L_exit"),
    ]
    if "B" not in STAGE:
        return s + [Step("R_hold", LazyHand("R", hand_q("R", W_CLOSE), 2.0, efforts=gR, name="R_hold"), after="H_close", **R),
                    Step("rest", Rest(2.0), lane="watch", after="L_exit")]
    s += [
        Step("B_wait", LazyHand("R", hand_q("R", W_CLOSE), 0.1, efforts=gR, name="B_wait",
                                 hold_until=lambda ctx: ctx.blackboard.get("L_out"), timeout_s=20.0), after="H_close", **R),
        Step("B_pull", AP.path_step("R", plan_B_pull, T=T_PULL_B, efforts=gR, hold_s=0.15, name="B_pull"), after="B_wait", **R),
        Step("B_tug", AP.path_step("R", plan_B_tug, T=T_TUG, efforts=gR, hold_s=T_TUG_HOLD, name="B_tug"),
             after="B_pull", **R),
        Step("R_open", LazyHand("R", hand_q("R", W_OPEN_R), T_OPEN, efforts=efforts("R", 0.2), name="R_open"),
             after="B_tug", **R),
        Step("R_exit", AP.path_step("R", plan_R_exit, name="R_exit"), after="R_open", **R),
        Step("R_home", FH.JointHome("R", T=T_HOME), after="R_exit", **R),
        Step("L_go", WaitFor("L_go", lambda ctx: ctx.blackboard.get("R_away")), lane="watch", after="L_exit"),
        Step("R_away", WaitFor("R_away_w", lambda ctx: _r_away(ctx)), lane="watch2", after="B_wait"),   # own lane (else L_go blocked "watch", L never went home)
        Step("R_awayflag", Flag("R_away"), lane="watch2", after="R_away"),
        Step("L_home", FH.JointHome("L", T=T_HOME), after="L_go", **L),
        Step("rest", Rest(2.0), lane="watch", after="R_home"),
    ]
    return s


def _r_away(ctx):
    c = BOX.get("cH")
    if c is None:
        return False
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return float(ctx.kin.wrist("R").p[0]) > float(c[0]) + L_GO


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return Plan(*steps_all())


FH.dump_log_hook(Policy)
