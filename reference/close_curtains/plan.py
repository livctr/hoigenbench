"""Reference plan for close_curtains (ADL-100, standing), 2026-11-21, body v4.

Final (90.05 on the official start = these defaults; E1-E8, audit OK): the right hand's
tug goes 3 cm on past the centre (TUG 0.03/0.06, was 0.02/0.06): the right lead ring now reaches the centre bracket
(before: it stopped at +1.5 cm and the settled gap was 3.3-5 cm); settled gap 2.3-3.2 cm, coverage 0.96-0.97. Every dev
knob (S29_* / S33_* / S39_* / S47_*) is read only with CC_DEV=1, so the official plan is these defaults. The L-only
knobs (S47_EXITL / BACKL / DROPL / DROPELB / HOMEL / ROTD / TEXITL / EXELBL) default to the previous path (unused).
Known flaw: after its release the left forearm brushes the left panel on the way out (12-13 s it swings ~20 cm open,
then falls back closed under its ring); E6 holds in the settled state.

Before (dev 56.23 = these defaults; E1-E5, both panels END closed: L -0.03, R +0.01, gap
3.6-4.8 cm vs GAP_M 3, coverage 0.93-0.97, no E6): the lead ring trailed the pinch 11 cm at the pull end (the 21 cm of
edge between them ran diagonally), so the released column hung back there; a TUG knot (pinch down 6-8 cm and on 2-5 cm)
draws the ring to the centre bracket; the hand then exits toward the centre and down (EXIT, no elbow goal: the hand
slips off the edge) and the back knot pulls the elbow down-out-back (EX_ELB: without it the elbow swung into the closed
panel and the forearm dragged it open). Remaining: the gap (needs <= 3 cm) and run-to-run sensitivity.

Earlier (dev 45.80 = these defaults; E1-E5, no E6): the hands work one after the other (R
first, L T_LAG later: each pinch ends past the centre line with its hand on the far side, so simultaneous hands would
collide), the pull ends with the fingers up-inward (THETA 110: IK 0 mm 4 cm past the centre, plan-time probe), the
pinch sits DY toward the room (wall), and the arm goes home by a lateral arc (HOME: a forward arc hits the curtain /
wall 29 cm in front and the stance is lost). Open: the released fingers stay caught in the fabric and drag it ~10 cm
back open (exit / home), so the panels never meet (E6). Dev probes: S33_PROBE=pull|chain|home (no sim steps).

Approach: each hand takes its own panel's leading edge near the top (the pull
height of task adaptation 4, ~25 cm under the rod) in a pad pinch - thumb on the room face, index + middle pads on the
window face (thumb -> fingers along +y), fingers pointing up and out (THETA up from
outward, i.e. away from the window centre) - and draws it along the rod to the window centre; the hands let go, slip
off the edge toward the centre and the room, and the arms hang again.

A scripted policy on the public skill library plus plan-local helpers (_lib/finehand JointPath / HandTo / JointHome,
_lib/pickplace PinchShape via _lib/edgepinch EdgeGrip). Reads only `info` / `obs` / the policy's private kinematic
copy (ctx.kin): no simulator state, no glue. Poses: the edge from obs (the panel's live lead-column vertex nearest the
pinch height) and the constants; every arm posture from plan-time IK (kin.solve, warm-started along the path); only the
hand shape is a constant (PinchShape per aperture).

    python reference/run_ref.py close_curtains reference/close_curtains/plan.py <out>

Per hand (lanes "L", "R", mirrored):
1. reach (JointPath, minimum-jerk progress through IK knots): from the side up in front of the curtain to a pre pose in
   the open window, the pinch open (W_OPEN) and straddling the fabric plane, PRE_GAP on the window side of the edge;
2. slide (JointPath): sideways onto the edge until the pinch centre is INSET in from it;
3. close (HandTo): the pads close on the fabric (W_CLOSE, grip effort E_GRIP caps the squeeze);
4. pull (JointPath through IK knots along the rod direction, minimum jerk): the pinch centre to END_EDGE past the
   centre line (minus INSET), the edge ends at the centre;
5. let go (HandTo open), slip off the edge toward the centre (EXIT_DX) and back toward the room / down (BACK), home.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

_ENV = os.environ if os.environ.get("CC_DEV") == "1" else {}   # dev knobs (S29_* / S33_* / S39_* / S47_*) are read
                           # only with CC_DEV=1; otherwise every knob is its default below (the frozen official plan)
PANEL = {"L": "curtain_l", "R": "curtain_r"}
# ---- geometry (chosen) ----
DZ = {"L": 0.0, "R": 0.0}  # m: pinch height offset from the panel's pinch zone (rod_z - pinch_drop, the refine centre)
INSET = float(_ENV.get("S39_INSET", "0.020"))              # m: pinch centre this far in from the leading edge (C1 needs <= 10 cm; the pad rig used 4 cm)
PRE_GAP = 0.06             # m: the pre pose's pinch centre this far on the window side of the edge
THETA = tuple(float(v) for v in _ENV.get("S33_TH", "40/75/110").split("/"))  # deg: fingers' angle up from outward at the grasp / mid-pull / end (plan-time probe, v4, no
                           # cross-body keep-out: IK <= 7 mm along the pull; a fixed 60 drifts to 27 mm at the end). 40
                           # at the grasp: the palm crosses the fabric plane >= 4 cm inside the window side of the pads
                           # (at 60 only 2.2 cm: the edge met the palm)
END_EDGE = float(_ENV.get("S29_END", "0.06"))            # m: the hand puts the edge this far past the centre line (the lead lags 0-2 cm)
VIA_DY, VIA_DZ = -0.06, 0.0    # m: reach via: the pre pose moved toward the room (the fingers come in front of the plane)
RISE = tuple(tuple(float(v) for v in k.split("/")) for k in
             _ENV.get("S29_RISE", "0.42/0.25/1.10/50,0.48/0.24/1.38/90,0.42/0.24/1.62/150,0.36/0.25/1.78/170").split(","))   # reach knots: pinch centre (|x| outward, y, z) m and
                           # the fingers' angle up from outward (deg): the arm rises out to the side and up in front of
                           # the body, 12-20 cm clear of the fabric plane / 20 cm of the wall (dev runs with a joint
                           # path straight to the edge or via a chest knot: the fingers struck the wall (86 N) and the
                           # standing body lost its stance backward)
TOP = tuple(float(v) for v in _ENV.get("S29_TOP", "0.0/-0.05/-0.08").split("/"))  # m: last reach knot, pinch frame at the grasp attitude: offset from the pre pose (inward,
                           # y, z): the
                           # hand comes up in front of the fabric inside the window, never behind the bunched panel
                           # (the fingers went behind the pleats during the reach and dragged the edge)
REACH = _ENV.get("S29_REACH", "elbow")
ELB = (((0.22, 0.30, 1.25), (0.20, 0.13, 1.10), 0.05),    # reach knots on the grasp's branch: (wrist |x|, y, z), (elbow
       ((0.32, 0.34, 1.60), (0.36, 0.40, 1.36), 0.05),    # goal |x|, y, z), w_rot: curl with the elbow back, elbow
       ((0.30, 0.32, 1.78), (0.24, 0.37, 1.55), 0.10))    # forward-out at shoulder height, up to the via
ELB_W = float(_ENV.get("S29_ELBW", "1.0"))
N_TURN = 4                 # knots between the last rise pose and the via
W_ROT_TURN = 0.3
W_ROT_TOP = 0.2            # IK orientation weight of the last reach knot
W_ROT_RISE = float(_ENV.get("S29_WR", "0.1"))         # IK orientation weight of the reach knots
FLAT = _ENV.get("S33_FLAT", "0") == "1"   # let go by extending the fingers (flat hand) instead of the open pinch
EXIT_A = float(_ENV.get("S33_EXITA", "0.0"))   # m: > 0: after opening, withdraw this far along the fingers' axis
EXIT_D = tuple(float(v) for v in _ENV.get("S33_EXIT", "0.06/0.0/-0.06").split("/"))   # m: after opening, the pinch centre slips off the edge (toward the centre line, y, z):
                           # straight toward the room: the open fingers slide off the hanging fabric (a withdrawal
                           # along the fingers' axis, outward-down here, dragged the released edge 5 cm back open; a5:
                           # toward the centre the forearm hit the head (114 N) and the hand pushed the panel 12 cm on)
HOME = (((0.18, 0.24, 1.74), (0.27, 0.28, 1.52)),   # m: the way home, (wrist (|x| outward, y, z), elbow goal): a
        ((0.33, 0.24, 1.58), (0.34, 0.25, 1.46)),   # lateral arc of the wrist out to the side and down, the elbow out
        ((0.44, 0.25, 1.36), (0.38, 0.24, 1.38)),   # (frontal plane), knots dense enough that the joint-space path
        ((0.46, 0.26, 1.14), (0.37, 0.24, 1.24)),   # between them stays on the arc (a goal-post -> side
        ((0.36, 0.27, 0.97), (0.30, 0.24, 1.13)))   # knot pair swung the hand to y 0.71, into the wall); the
                           # arm comes down in the frontal plane (29 cm from the wall a forward arc of the arm hits the
                           # curtain / wall and the stance is lost: step_back); the hand clears the
                           # panel by >= 15 cm in y (a path near the closed panel re-opened it 26 cm)
BACK = (-0.12, -0.05)      # m: then (y, z) toward the room and down
BACK_L = tuple(float(v) for v in _ENV.get("S47_BACKL", "-0.12/-0.05").split("/"))   # the left hand's back offset
DROP_L = [tuple(float(v) for v in k.split("/")) for k in _ENV.get("S47_DROPL", "").split(",") if k]   # left
                           # knots between exit and back: (y, z) offsets from the exit pinch (the hand drops in front of
                           # the face before the arm goes out: c0 the left elbow swept out at y 0.43 and dragged the panel)
HOME_L = ([tuple(tuple(float(v) for v in k.split("/")[i:i + 3]) for i in (0, 3)) for k in _ENV["S47_HOMEL"].split(",") if k != "-"]
          if _ENV.get("S47_HOMEL") else None)   # the left hand's home knots (wrist |x|,y,z / elbow |x|,y,z)
DROP_ELB = (tuple(float(v) for v in _ENV["S47_DROPELB"].split("/")) if _ENV.get("S47_DROPELB") else None)
                           # elbow goal (|x|, y, z, weight) of the left drop knots (the elbow low in front of the chest)
ROT_D = float(_ENV.get("S47_ROTD", "0"))   # > 0: the left drop / back knots turn the hand toward its hanging
                           # attitude (slerp exit -> start wrist attitude, IK orientation weight ROT_D) and keep the wrist
                           # offsets (the back -> home sweep otherwise swings the fingers forward into the panel)
T_EXIT_L = float(_ENV.get("S47_TEXITL", "0.9"))   # s: the left exit (exit .. back) duration
EXIT_L = tuple(float(v) for v in _ENV.get("S47_EXITL", "/".join(str(v) for v in EXIT_D)).split("/"))   # left exit
W_ROT_BACK = 0.05          # IK orientation weight of the back knot (the hand's attitude there is free)
N_PULL = 6                 # IK knots along the pull
TUG = tuple(float(v) for v in _ENV.get("S39_TUG", "0.03/0.06").split("/"))   # m: (on past the centre, down) of the
                           # pull's last knot: at the plain pull end the lead ring trails the pinch by 11 cm (the 21 cm
                           # of edge between them runs diagonally, 6.5 s) and the released column hangs back there
TUG_L = (tuple(float(v) for v in _ENV.get("S39_TUGL", "0.05/0.08").split("/")) if _ENV.get("S39_TUGL", "0.05/0.08") else None)   # the
                           # left hand's tug if it differs (with 0.02/0.06 the left ring stopped 3.8 cm short)
T_REST = float(_ENV.get("S39_REST", "3.0"))   # s: the final rest (the panels settle; E6-E8 need time after it)
# ---- hand ----
W_OPEN = 0.045             # m: pad aperture while approaching (fabric ~1 mm; +-2 cm of y error tolerated)
W_CLOSE = 0.005            # m: commanded aperture when closed (the grip effort caps the squeeze)
E_GRIP = 0.35              # grip channel effort while closed (0..1)
# ---- timing (s) ----
T_SETTLE = 0.35            # s: closed-loop settle on the pre pose (measured wrist: arm sag / tracking error)
CORR_MAX = 0.06            # m: CartPath's integral correction cap (the reach ended 3-6 cm off the pre pose)
T_REACH, T_SLIDE, T_CLOSE, T_PULL, T_OPEN, T_EXIT, T_HOME = 2.2, 0.7, 0.4, 2.6, 0.35, 0.9, 2.4
T_HOLD = 0.3               # s: the pinch stays at the pull end (the lead ring catches up to the centre bracket)
DY = float(_ENV.get("S33_DY", "-0.015"))   # m: pinch centre toward the room of the fabric plane (otherwise the
                           # middle finger behind the fabric pressed the wall, 89 N)
FIRST = _ENV.get("S33_FIRST", "R")         # the hand that closes its panel first
T_LAG = float(_ENV.get("S33_LAG", "3.4"))  # s: the second hand starts this much later (the hands would cross at
                           # the centre: each pinch ends past the centre line, its hand on the far side)
DY_FRONT = float(_ENV.get("S33_FRONT", "0.0"))   # m: the second pinch ends this far toward the room: its
                           # panel overlaps IN FRONT of the first (panels do not collide; its fingers clear the first)
TRUNK = _ENV.get("S29_TRUNK", "0") == "1"   # trunk_mode auto: tried without the trunk first (plan-time probe: better end poses)
U_SIGN = float(_ENV.get("S29_U", "1"))   # +1: thumb on the room face, fingers behind; -1: thumb behind
N_RISE = 6                 # reach knots between the hanging hand and the via (slerped orientation, Bezier wrist path)
RISE_CTRL = (0.10, 0.30, 0.0)   # m: the wrist path's Bezier control point: |x| outward of the straight line's middle,
                           # y (absolute; in front of the body, clear of the fabric / wall), z offset
CROSS = _ENV.get("S29_CROSS", "0") == "1"   # the upper-arm/neck keep-out blocks the overhead reach near the midline
RESTART = _ENV.get("S29_RESTART") == "1"
PROBE = _ENV.get("S29_PROBE")
STAGE = _ENV.get("S29_STAGE", "")   # dev: "R" / "L" = one hand only


def a_dir(side, theta_deg, out):
    t = math.radians(theta_deg)
    return np.array([out * math.cos(t), 0.0, math.sin(t)])


class Edge:
    """The panel's leading edge at the pinch height (live obs vertex), the pull line, and the pinch poses."""

    def __init__(self, ctx, side):
        self.side, self.panel = side, PANEL[side]
        C = ctx.info["constants"]["objects"][self.panel]
        c = C["curtain"]
        self.sign = float(c["sign"])          # closing direction along x (+1: the left panel)
        self.out = -self.sign                 # outward (toward the panel's fixed side)
        self.cx = float(c["centre_x"])
        self.z = float(c["rod_z"]) - float(c["pinch_drop"]) + DZ[side]
        V = np.asarray(ctx.obs["extra"][self.panel + "_verts"], float)
        L = V[np.asarray(C["landmarks"]["lead"], int)]
        self.e0 = L[int(np.argmin(np.abs(L[:, 2] - self.z)))].copy()
        self.y = float(self.e0[1]) + DY
        self.front = DY_FRONT if side != FIRST else 0.0
        self.grip = EP.EdgeGrip(ctx, side, fingers=2, flat=False)
        self.u = np.array([0.0, U_SIGN, 0.0])
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self.R0 = np.asarray(ctx.kin.wrist(side).R, float)    # the hanging hand's wrist attitude (start)

    def centre(self, edge_x, dy=0.0):
        """Pinch centre with the edge at edge_x (dy: toward the room)."""
        return np.array([edge_x + self.out * INSET, self.y + dy, self.z])

    def pose(self, c, theta, w):
        return self.grip.wrist(c, self.u, a_dir(self.side, theta, self.out), w)

    def path(self):
        """[(name, Pose, aperture)] from the via to the pull's end."""
        ex0 = float(self.e0[0])
        ex1 = self.cx + self.sign * END_EDGE
        th0, thm, th1 = THETA
        pre = self.centre(ex0) - self.out * np.array([INSET + PRE_GAP, 0.0, 0.0])
        out = [               ("via", self.pose(pre + np.array([0.0, VIA_DY, VIA_DZ]), th0, W_OPEN), W_OPEN),
               ("pre", self.pose(pre, th0, W_OPEN), W_OPEN),
               ("grasp", self.pose(self.centre(ex0), th0, W_OPEN), W_OPEN)]
        for i in range(1, N_PULL + 1):
            s = i / N_PULL
            th = th0 + (thm - th0) * min(1.0, 2 * s) + (th1 - thm) * max(0.0, 2 * s - 1)
            dy = self.front * max(0.0, 2 * s - 1)
            out.append((f"pull{i}", self.pose(self.centre(ex0 + s * (ex1 - ex0), dy), th, W_CLOSE), W_CLOSE))
        c1 = self.centre(ex1, self.front)
        tug = TUG_L if (self.side == "L" and TUG_L is not None) else TUG
        if tug[1] > 0:      # the pinch moves down (and on) at the pull's end: the lead ring, 11 cm behind the pinch
            c1 = self.centre(ex1 + self.sign * tug[0], self.front) + np.array([0.0, 0.0, -tug[1]])   # (b3), is drawn
            out.append(("tug", self.pose(c1, th1, W_CLOSE), W_CLOSE))   # to the bracket by the taut edge
        if EXIT_A > 0:      # withdraw along the fingers' axis (at THETA 85 the released edge stayed put)
            cx = c1 - EXIT_A * a_dir(self.side, th1, self.out)
        else:
            ed = EXIT_L if self.side == "L" else EXIT_D
            cx = c1 + np.array([self.sign * ed[0], ed[1], ed[2]])
        bk = BACK_L if self.side == "L" else BACK
        out.append(("exit", self.pose(cx, th1, W_OPEN), W_OPEN, W_ROT_BACK))
        if self.side == "L" and ROT_D > 0:
            from scipy.spatial.transform import Rotation as Rot, Slerp
            Pe = self.pose(cx, th1, W_OPEN)
            sl = Slerp([0.0, 1.0], Rot.from_matrix([np.asarray(Pe.R, float), self.R0]))
            ks = list(DROP_L) + [tuple(bk)]
            for i, (dy_, dz_) in enumerate(ks, 1):
                P = Pose(np.asarray(Pe.p, float) + np.array([0.0, dy_, dz_]), sl([i / len(ks)]).as_matrix()[0])
                out.append(((f"drop{i}" if i < len(ks) else "back"), P, W_OPEN, ROT_D))
            return out
        if self.side == "L":
            for i, (dy_, dz_) in enumerate(DROP_L, 1):
                out.append((f"drop{i}", self.pose(cx + np.array([0.0, dy_, dz_]), th1, W_OPEN), W_OPEN, W_ROT_BACK))
        out.append(("back", self.pose(cx + np.array([0.0, bk[0], bk[1]]), th1, W_OPEN), W_OPEN, W_ROT_BACK))
        return out


FD = {}
FINGERS_ = ("thumb", "index", "middle", "ring", "little")
HEAD_KO = _ENV.get("S29_HEADKO", "1") == "1"
ELBOW_W = float(_ENV.get("S29_ELBOW", "0"))   # IK pull of the elbow toward a point out to the side (pull / exit
                           # knots): without it the v4 IK put the right elbow in front of the face at the window centre
                           # (elbow x 0.01, upper arm on the neck 289 N)
ELBOW_OUT = (0.15, -0.05)  # m: elbow goal = shoulder-wrist midpoint + this (outward, down)


def head_ko(ctx):
    """The head and neck geoms as a keep-out for the arm (the default keep-outs leave them out)."""
    from hoigenbench.skills.kin import KeepOut
    m = ctx.kin.m
    names = []
    for g in range(m.ngeom):
        if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0:
            continue
        b = m.body(int(m.geom_bodyid[g])).name
        if b in ("Head", "Neck1", "Neck2") and m.geom(g).name:
            names.append(m.geom(g).name)
    return KeepOut("geom", tuple(names), ("upper", "forearm", "hand"), 0.015, "head")


EX_ELB = {n: (tuple(float(v) for v in k.split("/")[:3]), float(k.split("/")[3])) for n, k in
          zip(("exit", "back"), _ENV.get("S39_EXELB", ",0.28/0.26/1.45/1").split(",")) if k}   # elbow goals (|x| outward,
                           # y, z, weight) of the exit / back knots: without them the IK swung the elbow forward into the
                           # closed panel as the wrist came back (elbow y 0.44 at 8.0-8.8 s, the panel dragged
                           # 20 cm open by the forearm on the lateral home arc)
EX_ELB_L = ({n: (tuple(float(v) for v in k.split("/")[:3]), float(k.split("/")[3])) for n, k in
             zip(("exit", "back"), _ENV["S47_EXELBL"].split(",")) if k} if "S47_EXELBL" in _ENV else EX_ELB)
                           # the left hand's exit / back elbow goals (same format; default = EX_ELB)
CLAV_UP = float(_ENV.get("S33_CLAV", "0"))   # deg: clavicle elevation the IK is pulled toward (0 = off)


def CLAV_KW(side):
    if CLAV_UP <= 0:
        return {}
    return {"q_cont": {f"{side}_clav_elev": math.radians(CLAV_UP)}, "w_cont": float(_ENV.get("S33_WC", "1.0"))}


def plan_ik(ctx, side, path):
    """Warm-started IK along the path: the main chain (via .. back) from the current posture, then the reach knots
    (rise*) backward from the via's solution (one posture branch): {name: (q dict incl. hand, summary)}."""
    ko = FH.keep_outs(ctx, side, table=False, other_arm=True, body=True, cross_body=CROSS)
    if HEAD_KO:
        ko.append(head_ko(ctx))
    eg = EP.EdgeGrip(ctx, side, fingers=2, flat=False)
    FD[side] = FH.HandGeo(ctx, side, eg.q(W_OPEN)).fingers_dir()
    ctx.kin.sync(ctx.obs["mj_qpos"])
    S = FH.SIDE_NAME[side]
    sh = np.asarray(ctx.kin.body_pose(f"{S}Arm").p, float)
    o = 1.0 if side == "R" else -1.0
    res = {}

    def run(items, seed):
        for name, P, w, *wr in items:
            hq = eg.q(w)
            kw = dict(CLAV_KW(side))
            exelb = EX_ELB_L if side == "L" else EX_ELB
            if name.startswith("drop") and DROP_ELB:
                kw["extra_points"] = [(f"{S}ForeArm", np.zeros(3), np.array([o * DROP_ELB[0], DROP_ELB[1], DROP_ELB[2]]), DROP_ELB[3])]
            elif name in exelb:     # the elbow down and out to the side, behind the fabric plane, on the way out
                (ex, ey, ez), ew = exelb[name]
                kw["extra_points"] = [(f"{S}ForeArm", np.zeros(3), np.array([o * ex, ey, ez]), ew)]
            elif ELBOW_W > 0 and (name.startswith("pull") or name in ("exit", "back")):
                e = 0.5 * (sh + np.asarray(P.p, float)) + np.array([o * ELBOW_OUT[0], 0.0, ELBOW_OUT[1]])
                kw["extra_points"] = [(f"{S}ForeArm", np.zeros(3), e, ELBOW_W)]
            sol = FH.solve(ctx, side, P, hq, ko, seed=seed, iters=150, trunk=TRUNK,
                           restarts=(seed is None or RESTART or name == "via"), w_rot=(wr[0] if wr else 0.5), **kw)
            q = FH.arm_q(sol, side, hq)
            sm = sol.summary()
            sm["elbow"] = np.round(np.asarray(ctx.kin.body_pose(f"{S}ForeArm").p, float), 2).tolist()
            sm["fy"] = float((np.asarray(P.R) @ FD[side])[1]) if side in FD else 0.0
            res[name] = (q, sm)
            seed = q
    # ONE warm-started chain from the hanging posture: the side raise (rise*: the hanging hand's attitude turned about
    # the sagittal axis, wrist positions out to the side), N_TURN knots lerp / slerp from the last rise pose to the via
    # (the hand turns into the pinch attitude out in free space), then via .. back
    from scipy.spatial.transform import Rotation as Rot, Slerp
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W0 = ctx.kin.wrist(side)
    out = 1.0 if side == "R" else -1.0
    items = []
    for i, (dx, y, z, phi) in enumerate(RISE, 1):
        R = FH.rot_about([0.0, 1.0, 0.0], -out * math.radians(phi)) @ np.asarray(W0.R, float)
        items.append((f"rise{i}", Pose(np.array([out * dx, y, z]), R), W_OPEN, W_ROT_RISE))
    Pv = [p for p in path if p[0] == "via"][0][1]
    Pr = items[-1][1]
    sl = Slerp([0.0, 1.0], Rot.from_matrix([np.asarray(Pr.R, float), np.asarray(Pv.R, float)]))
    for j in range(1, N_TURN + 1):
        s_ = j / (N_TURN + 1)
        p = (1 - s_) * np.asarray(Pr.p, float) + s_ * np.asarray(Pv.p, float)
        items.append((f"turn{j}", Pose(p, sl([s_]).as_matrix()[0]), W_OPEN, W_ROT_TURN))
    if REACH == "elbow":
        run(list(path), None)
        S = FH.SIDE_NAME[side]
        Rp = np.asarray([p for p in path if p[0] == "via"][0][1].R, float)
        seed = res["via"][0]
        for i in range(len(ELB), 0, -1):          # backward from the via: the grasp's own branch
            (wx, wy, wz), (ex, ey, ez), wr = ELB[i - 1]
            hq = EP.EdgeGrip(ctx, side, fingers=2, flat=False).q(W_OPEN)
            ko = FH.keep_outs(ctx, side, table=False, other_arm=True, body=True, cross_body=CROSS) + [head_ko(ctx)]
            sol = FH.solve(ctx, side, Pose(np.array([out * wx, wy, wz]), Rp), hq, ko, seed=seed, iters=150,
                           trunk=False, restarts=False, w_rot=wr,
                           extra_points=[(f"{S}ForeArm", np.zeros(3), np.array([out * ex, ey, ez]), ELB_W)])
            q = FH.arm_q(sol, side, hq)
            sm = sol.summary()
            sm["fy"] = 0.0
            sm["elbow"] = np.round(np.asarray(ctx.kin.body_pose(f"{S}ForeArm").p, float), 2).tolist()
            res[f"elb{i}"] = (q, sm)
            seed = q
        ctx.kin.sync(ctx.obs["mj_qpos"])
        names = [k for k in res["via"][0] if not any(f in k for f in FINGERS_)]
        seq = [{k: 0.0 for k in names}] + [res[f"elb{i}"][0] for i in range(1, len(ELB) + 1)] + [res["via"][0]]
        init = ctx.info["init_targets"]
        seq[0] = {k: float(init.get(k, 0.0) if isinstance(init, dict) else init[ctx.cmd.index[k]]) for k in names}
        res["via"][1]["jump_deg"] = [round(max(abs(math.degrees(seq[j + 1][k] - seq[j][k])) for k in names), 0)
                                     for j in range(len(seq) - 1)]
        res["turn%d" % N_TURN] = res["via"]
        hq = EP.EdgeGrip(ctx, side, fingers=2, flat=False).q(W_OPEN)
        ko = FH.keep_outs(ctx, side, table=False, other_arm=True, body=True, cross_body=CROSS) + [head_ko(ctx)]
        seed = res["back"][0]
        R0 = np.asarray(ctx.kin.wrist(side).R, float)          # the hanging hand's attitude (synced above)
        for i, ((wx, wy, wz), (ex, ey, ez)) in enumerate(home_list(side), 1):
            sol = FH.solve(ctx, side, Pose(np.array([out * wx, wy, wz]), R0), hq, ko, seed=seed, iters=200,
                           trunk=False, restarts=False, w_rot=float(_ENV.get("S33_HWR", "0.0")),
                           extra_points=[(f"{S}ForeArm", np.zeros(3), np.array([out * ex, ey, ez]), ELB_W)])
            res[f"home{i}"] = (FH.arm_q(sol, side, hq), sol.summary())
            res[f"home{i}"][1]["elbow"] = np.round(np.asarray(ctx.kin.body_pose(f"{S}ForeArm").p, float), 2).tolist()
            seed = res[f"home{i}"][0]
        ctx.kin.sync(ctx.obs["mj_qpos"])
        return res
    run(list(path), None)      # the grasp / pull chain from the hanging posture (its own branch: plan-time probe, chained
    run(items, None)           # after the reach it drifted to 78 mm with the elbow in front of the face)
    a = np.array([res["turn%d" % N_TURN][0][k] for k in res["via"][0]])
    b = np.array([res["via"][0][k] for k in res["via"][0]])
    res["turn%d" % N_TURN][1]["jump_deg"] = {k: (round(math.degrees(res["turn%d" % N_TURN][0][k]), 0),
                                                 round(math.degrees(res["via"][0][k]), 0))
                                             for k in res["via"][0] if not any(f in k for f in FINGERS_)}
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return res


def home_list(side):
    return HOME_L if (side == "L" and HOME_L is not None) else HOME


def home_knots(ctx, side, res, qo):
    """The way home: the HOME knots (out to the side, then down at the side) to the start posture; the hand relaxes on
    the way."""
    init = ctx.info["init_targets"]
    names = FH.arm_names(ctx.info, side) + FH.hand_names(ctx.info, side)
    q_end = {k: float(init[k] if isinstance(init, dict) else init[ctx.cmd.index[k]]) for k in names}
    hn = FH.hand_names(ctx.info, side)
    out = []
    H = home_list(side)
    for i in range(1, len(H) + 1):
        k = {n: v for n, v in res[f"home{i}"][0].items() if n in names}
        f = i / (len(H) + 1)
        k.update({n: (1 - f) * qo[n] + f * q_end[n] for n in hn if n in qo})
        out.append(k)
    return out + [q_end]


def knots(res, names):
    return [res[n][0] for n in names]


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def efforts(side, e):
    return {f"{side}_{f}": e for f in ("thumb", "index", "middle", "ring", "little")}


def probe(ctx):
    """Offline IK table (S29_PROBE=1): THETA x hand x path point -> pos err mm / keep-out mm."""
    global THETA, DZ
    rows = []
    for th in _ENV.get("S29_TH", "60/60/60").split(","):
        for dz in [float(x) for x in _ENV.get("S29_DZ", "0").split(",")]:
            THETA = tuple(float(x) for x in th.split("/"))
            for side in ("R", "L"):
                DZ[side] = dz
                E = Edge(ctx, side)
                res = plan_ik(ctx, side, E.path())
                tq = {k: round(math.degrees(v), 1) for k, v in res["pull6"][0].items() if not any(f in k for f in ("thumb", "index", "middle", "ring", "little"))}
                print("TRUNK", side, tq, flush=True)
                rows.append((th, dz, side, {n: (s["pos_err_final_mm"], s["rot_err_final_deg"], s["fy"] * 100, s["elbow"])
                                            for n, (q, s) in res.items()}, res["turn%d" % N_TURN][1].get("jump_deg")))
    for th in (20.0, 40.0, 60.0, 80.0):
        E = Edge(ctx, "R")
        c = E.centre(float(E.e0[0]))
        P = E.pose(c, th, W_OPEN)
        hg = FH.HandGeo(ctx, "R", E.grip.q(W_OPEN))
        R, p = np.asarray(P.R), np.asarray(P.p)
        pts = {**{"pad_" + k: v for k, v in hg.pad.items()}, **{"tip_" + k: v for k, v in hg.tip.items()},
               "knI": hg.knuckle, "knL": hg.little_knuckle, "wrist": np.zeros(3)}
        print("GEOM", th, " ".join(f"{k}:{np.round((R @ v + p - c) * 100, 1).tolist()}" for k, v in pts.items()), flush=True)
    for r in rows:
        print("ELBOW", r[2], {n: v[3] for n, v in r[3].items()}, flush=True)
        print("JUMP", r[2], r[4], flush=True)
        print("PROBE", r[0], r[1], r[2], " ".join(f"{n}:{v[0]:.0f}/{v[1]:.0f}/{v[2]:.0f}" for n, v in r[3].items()),
              flush=True)


def probe_pull(ctx):
    """Dev (S33_PROBE=pull): IK of pull-end poses (pinch x, dy toward the room, THETA) seeded from pull5."""
    for side in ("R", "L"):
        E = Edge(ctx, side)
        res = plan_ik(ctx, side, E.path())
        S = FH.SIDE_NAME[side]
        ko = FH.keep_outs(ctx, side, table=False, other_arm=True, body=True, cross_body=CROSS) + [head_ko(ctx)]
        hq = E.grip.q(W_CLOSE)
        for xi in (0.02, 0.0, -0.02, -0.04):
            for dy in (0.0, -0.04):
                for th in (85.0, 110.0, 130.0):
                    c = np.array([E.cx + E.out * xi, E.y + dy, E.z])   # xi < 0: past the centre
                    P = E.pose(c, th, W_CLOSE)
                    sol = FH.solve(ctx, side, P, hq, ko, seed=res["pull5"][0], iters=150, trunk=TRUNK,
                                   restarts=False, w_rot=0.5)
                    sm = sol.summary()
                    cl = {k: min(v.values()) for k, v in sm["clearance_mm"].items() if v}
                    worst = sorted(cl.items(), key=lambda kv: kv[1])[:2]
                    el = np.round(np.asarray(ctx.kin.body_pose(f"{S}ForeArm").p, float), 2).tolist()
                    print(f"PP {side} x{xi:+.2f} dy{dy:+.2f} th{th:.0f} err {sm['pos_err_final_mm']:.0f}mm/"
                          f"{sm['rot_err_final_deg']:.0f}d ko {sm['keepout_violation_mm']} marg {sm['min_margin_deg']} "
                          f"lean {sm['lean_deg']} el {el} cl {worst}", flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def arm_chest_mm(ctx, side):
    """Dev: min distance (mm, < 0 = penetration) of the upper arm's geoms to the Chest / Spine2 geoms (kin state)."""
    import mujoco
    m, d = ctx.kin.m, ctx.kin.d
    S = FH.SIDE_NAME[side]
    A = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == f"{S}Arm"
         and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))]
    B = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name in ("Chest", "Spine2", "Neck1")
         and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))]
    ft = np.zeros(6)
    return min(1000 * mujoco.mj_geomDistance(m, d, a, b, 0.2, ft) for a in A for b in B)


def probe_chain(ctx):
    """Dev (S33_PROBE=chain): the R chain per config 'jc/cross/TH' (S33_CFG, ';'-separated): per-knot IK error (mm),
    keep-out violation, arm-chest distance, clavicle elevation."""
    global CROSS, THETA, TRUNK, END_EDGE, CLAV_UP
    for cfg in _ENV.get("S33_CFG", "20/0/0/0.06/0/40/75/110").split(";"):
        jc, cr, tr, en, cu, *th = cfg.split("/")
        CLAV_UP = float(cu)
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": float(jc), "clav_prot": 20.0}
        CROSS, THETA, TRUNK, END_EDGE = cr == "1", tuple(float(x) for x in th), tr == "1", float(en)
        for side in _ENV.get("S33_SIDES", "R").split(","):
            E = Edge(ctx, side)
            res = plan_ik(ctx, side, E.path())
            row = []
            for n in ["via", "grasp", "pull2", "pull4", "pull6", "exit", "back", "elb1", "elb2", "elb3"]:
                q, sm = res[n]
                ctx.kin.sync(ctx.obs["mj_qpos"])
                ctx.kin.set_commanded(ctx.cmd.targets)
                ctx.kin.set_commanded(q)
                ctx.kin._fk()
                import mujoco
                mujoco.mj_kinematics(ctx.kin.m, ctx.kin.d)
                ce = math.degrees(q.get(f"{side}_clav_elev", 0.0))
                ln = sm.get("lean_deg") or {}
                tl = "".join(f"{k[0]}{k.split('_')[1][0]}{v:.0f}" for k, v in ln.items() if abs(v) >= 2)
                row.append(f"{n}:{sm['pos_err_final_mm']:.0f}/{sm['keepout_violation_mm']:.0f}/{arm_chest_mm(ctx, side):.0f}/{ce:.0f}{('/' + tl) if tl else ''}")
            print("CH", cfg, side, " ".join(row), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


def probe_home(ctx):
    """Dev (S33_PROBE=home): FK along linear joint interpolation of exit -> back -> home knots -> start: per segment
    the max y of the hand links (curtain plane ~0.43) and the min hand-to-head distance."""
    import mujoco
    for side in _ENV.get("S47_PSIDE", "R").split(","):
        E = Edge(ctx, side)
        res = plan_ik(ctx, side, E.path())
        qo = E.grip.q(W_OPEN)
        S = FH.SIDE_NAME[side]
        last = "tug" if "tug" in res else "pull6"
        print("HK", side, last, res[last][1]["pos_err_final_mm"], res[last][1].get("elbow"), flush=True)
        seq = [(last, res[last][0]), ("exit", res["exit"][0])] + [(k, res[k][0]) for k in sorted(res) if k.startswith("drop")] + [("back", res["back"][0])]
        hk = home_knots(ctx, side, res, qo)
        seq += [(f"h{i}", k) for i, k in enumerate(hk, 1)]
        m = ctx.kin.m
        hb = [b for b in range(m.nbody) if m.body(b).name.startswith(f"{S}Hand")]
        fa = m.body(f"{S}ForeArm").id
        head = m.body("Head").id
        for j in range(len(seq) - 1):
            (n0, a), (n1, b) = seq[j], seq[j + 1]
            ymax, dmin, zmin, eymax = -9.0, 9.0, 9.0, -9.0
            for u in np.linspace(0, 1, 11):
                q = {k: (1 - u) * a.get(k, b[k]) + u * b[k] for k in b}
                ctx.kin.sync(ctx.obs["mj_qpos"])
                ctx.kin.set_commanded(ctx.cmd.targets)
                ctx.kin.set_commanded(q)
                ctx.kin._fk()
                mujoco.mj_kinematics(m, ctx.kin.d)
                P = ctx.kin.d.xpos
                ymax = max(ymax, max(P[h][1] for h in hb))
                eymax = max(eymax, P[fa][1], 0.5 * (P[fa][1] + P[m.body(S + 'Hand').id][1]))
                dmin = min(dmin, min(np.linalg.norm(P[h] - P[head]) for h in hb + [fa]))
            print(f"HP {side} {n0}->{n1} ymax {ymax:.3f} elb_ymax {eymax:.3f} head_d {dmin:.3f} wrist_end {np.round(P[m.body(S + 'Hand').id], 2).tolist()}", flush=True)
        for n in ["exit"] + sorted(k for k in res if k.startswith("drop")) + ["back"] + [f"home{i}" for i in range(1, len(home_list(side)) + 1)]:
            print("HK", n, res[n][1]["pos_err_final_mm"], res[n][1].get("elbow"), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        if _ENV.get("S33_PROBE") == "home":
            probe_home(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if _ENV.get("S33_PROBE") == "chain":
            probe_chain(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if _ENV.get("S33_PROBE") == "pull":
            probe_pull(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if PROBE:
            probe(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        steps = []
        sides = [s for s in ("L", "R") if not STAGE or s in STAGE]
        for side in sides:
            lag = T_LAG if (side != FIRST and len(sides) > 1) else 0.0
            if lag > 0:
                steps.append(Step(f"{side}_wait", Rest(lag), lane=side))
            E = Edge(ctx, side)
            path = E.path()
            res = plan_ik(ctx, side, path)
            Pw = {n: np.asarray(P.p, float) for n, P, *_ in path}
            ctx.mark(skill="plan", side=side, ik={n: (s["pos_err_final_mm"], s["rot_err_final_deg"],
                                                      s["keepout_violation_mm"]) for n, (q, s) in res.items()},
                     edge=np.round(E.e0, 3).tolist())
            eg = E.grip
            qo, qc = eg.q(W_OPEN), eg.q(W_CLOSE)
            pulls = [f"pull{i}" for i in range(1, N_PULL + 1)] + (["tug"] if "tug" in res else [])
            steps += [
                Step(f"{side}_reach", **({"after": f"{side}_wait"} if lag > 0 else {}), skill=FH.JointPath(side, knots(res, ([f"elb{i}" for i in range(1, len(ELB) + 1)] if REACH == "elbow" else
                                                  [f"rise{i}" for i in range(1, len(RISE) + 1)] + [f"turn{j}" for j in range(1, N_TURN + 1)]) + ["via", "pre"]), T_REACH, name="reach"), lane=side),
                Step(f"{side}_settle", EP.CartPath(side, [Pw["pre"]], T_SETTLE, corr_max=CORR_MAX, hold_s=0.15,
                                                   name="settle"), lane=side, after=f"{side}_reach"),
                Step(f"{side}_slide", EP.CartPath(side, [Pw["grasp"]], T_SLIDE, corr_max=CORR_MAX, hold_s=0.1,
                                                  name="slide"), lane=side, after=f"{side}_settle"),
                Step(f"{side}_close", FH.HandTo(side, qc, T_CLOSE, efforts=efforts(side, E_GRIP), name="close"),
                     lane=side, after=f"{side}_slide"),
                Step(f"{side}_pull", FH.JointPath(side, knots(res, pulls), T_PULL, efforts=efforts(side, E_GRIP),
                                                  hold_s=T_HOLD, name="pull"), lane=side, after=f"{side}_close"),
                Step(f"{side}_open", FH.HandTo(side, ({k: 0.0 for k in qo} if FLAT else qo), T_OPEN,
                                               efforts=efforts(side, 0.2), name="open"), lane=side,
                     after=f"{side}_pull"),
                Step(f"{side}_exit", FH.JointPath(side, knots(res, ["exit"] + sorted(k for k in res if k.startswith("drop")) + ["back"]),
                                                  (T_EXIT_L if side == "L" else T_EXIT), name="exit"), lane=side,
                     after=f"{side}_open"),
                Step(f"{side}_home", FH.JointPath(side, home_knots(ctx, side, res, qo), T_HOME, name="home"), lane=side,
                     after=f"{side}_exit"),
            ]
        steps.append(Step("rest", Rest(T_REST), lane="watch", after=f"{[x for x in sides if x != FIRST][0] if len(sides) > 1 else sides[0]}_home"))
        return Plan(*steps)


FH.dump_log_hook(Policy)
