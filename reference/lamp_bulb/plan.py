"""lamp_bulb v6 plan (E9 "snug" <= 15 deg; stage G: sat grip below 35 deg of thread, stop at 12 deg; on the
v5 dev plan: roll kept, 46 deg stroke cap, screw timeout 105 s; BlendCarry, first-stroke depth grip). Was: lamp_bulb v4 plan (T10 bulbs; from the v3 plan, bare-bulb lamp; stage-graph template _lib/stageplan.py).
Stages: A old_reach (armplan from the lap to the tripod pose at TwistStrokes' first-stroke azimuth, the ring / little
fingers held OPEN so they clear the 60 mm globe: the earlier blocker) -> B old_grip (TripodPinch) -> C unscrew (TwistStrokes on
the thread signals) -> D old_aside (carry, place, release) -> home. Stage-2 code from an earlier plan.
Every pose from scene constants / obs + IK."""
# 2026-12-04 (task v7: table front edge y -0.10): defaults LB_LIFTV=1 (the old reach / home lift the hand out from under
# the table edge via a pitched-up wrist pose), LB_REGRIP=1 (re-grip step before old_up + Retry), LB_OSA=0.6 (old_up / old_over keep the
# unscrew's arm stiffness: the 0.6 -> 1.0 step at the hand-over dropped the freed bulb in 5 of 5 v7 runs), LB_SNUG=14.5 (the thread
# stalls at 14-15 deg; E9 is <= 15). Previous bake: v6 78.60.
# 2026-12-04 (task v7): defaults LB_LST=1 (the L hand's fingertips steady the lamp base, palmpress.PalmPress 5-10 N, from the
# new bulb's seat until snug, then home), LB_GCEN=6.7e-05 on LB_GCJ=wrist_flex only (stage G's own IK solves: a weak wrist-flexion
# centering), LB_SSD=39.7 (stroke cap, deg), from a tools/search.py search. Previous bake 78.35.
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import armplan as AP  # noqa: E402
from _lib import knobturn as KT  # noqa: E402
from _lib import stageplan as SP  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Retry, Step  # noqa: E402
from hoigenbench.skills.context import Status  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills import twist as TW  # noqa: E402
from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch  # noqa: E402
from hoigenbench.skills import events as EV  # noqa: E402
from hoigenbench.skills import _b2util as U  # noqa: E402

R = "R"
E = os.environ.get
F = lambda k, d: float(E(k, d))  # noqa: E731
STAGE = E("LB_STAGES", "ABCDEFG")
GR = 0.015875                              # catalog.d light_bulb_t10: glass tube radius (full width 44-106 mm, top 122 mm)
RR = GR                                    # tube radius at the pads
TRI_H = F("LB_TRIH", "0.102")              # pad height above the bulb base (0.102 unscrews 14 strokes; 0.095 slips, 0.108 lifts the lamp)
OLD_SPOT = (F("LB_OX", "0.03"), F("LB_OY", "0.10"))   # the v3 spot (0, -0.10) is 10 cm off the table's front edge (y 0); 0.155 m from the socket axis (E6 >= 0.12)
PINCH_KW = dict(F_tip_N=F("LB_PF", "1.0"), touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True,
                a_seek=(F("LB_ASK", "0") if E("LB_ASK") else None))
TWIST_KW = dict(comply=True, stiff_comply=0.6, load_T=0.35, approach=0.015, return_T=0.6,
                regrip_seek_mm_s=50, regrip_feel_lost=True, regrip_open_a=-0.3, back_guard=True, regrip_seek_through_N=2.0,
                center_tripod=True, lift_freeze=True, edge_margin_end_deg=1.0, lift_off_m=F("LB_LIFT", "0.025"), lift_T=0.5,
                edge_margin_deg=F("LB_EM", "5.0"), max_strokes=int(F("LB_MAXS", "30")), timeout_s=F("LB_TTO", "75"))
LID_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, arm_rate_deg_s=150,
                ik_kw={"restarts": False})
NEW_GRIP = dict(LID_GRIP, F_floor_N=F("LB_NFF", "2.5"))   # at the 1 N floor the pads slid up off the new bulb's dome on the lift
PLACE_KW = dict(touch_h=0.04, touch_v=0.04, touch_press_m=0.003, place_tol_m=0.04, ik_rescue_mm=30)
RELEASE_KW = dict(soft=True, unpress=True, ik_kw={"restarts": False})
PARTS = {"old_bulb": 0, "new_bulb": 1}
TRI = []
# ring / little held open: mcp flex (deg), curl (fraction of its actuator range), abduction offset (deg, + = spread)
RL_MCP, RL_CURL, RL_ABD = F("LB_RLM", "12"), F("LB_RLC", "0.10"), F("LB_RLA", "0")


def open_ulnar(hs):
    """Per-plan override of a tripod HandShape: the idle ring / little fingers lightly flexed and open (their library
    preshape curls them under the palm, where they hit a 60 mm globe from above). Applied to every
    aperture table and the rolled postures, so TwistStrokes / TripodPinch command the same ulnar fingers throughout."""
    if RL_MCP < 0:
        return hs
    ks = [k for k in hs.q_pre if ("_ring_" in k or "_little_" in k)]

    def fix(q):
        for k in ks:
            if k not in q:
                continue
            lo, hi = hs.lo.get(k, -1.0), hs.hi.get(k, 1.0)
            if k.endswith("_mcp_flex"):
                q[k] = float(np.radians(RL_MCP))
            elif k.endswith("_curl"):
                q[k] = float(lo + RL_CURL * (hi - lo))
            elif k.endswith("_mcp_abd") and RL_ABD:
                q[k] = float(q[k] + np.radians(RL_ABD) * (1.0 if "_little_" in k else 0.5))
        return q
    for q in (hs.q_open, hs.q_pre, hs.q_closed, hs.q_squeezed):
        fix(q)
    o = hs.options
    if "_table" in o:
        o["_table"] = [(c, fix(dict(q))) for c, q in o["_table"]]
    if o.get("_roll_fn") is not None and not o.get("_s11bx_wrapped"):
        f0 = o["_roll_fn"]
        o["_roll_fn"] = lambda r, f0=f0: tuple(fix(dict(q)) for q in f0(r))
        o["_s11bx_wrapped"] = True
        o.pop("_roll_cache", None)
    return hs


# v4 T10 bulb: from above, the index finger's middle phalanx (Index3) comes to rest on the dome top
# of the 122 mm tube while the three tips hold its side (contacts z 98-112 mm, Index3 z 117-120 mm r 8-12 mm, 6 / 6 runs, any
# pad height / tilt): a finger resting over the top of a bulb is a normal human grip, and the library tripod predicate
# rejects it as an "other link". These tolerate the middle phalanges ON THE TOP ONLY (contact rho < the tube radius);
# every other rule of U.tripod_state stays (3 tips >= touch_N on the side wall, gap <= 180 deg, no other link).
OVER_TOP = tuple(f"RightHand{k}" for k in ("Index3", "Middle3"))
OVER_TOP_ON = E("LB_OVERTOP", "1") == "1"


def _over_top_links(ctx, obj, radius):
    p_o, R_o = U.object_pose(ctx, obj)
    out = set()
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b == obj and a.split("_")[0] in OVER_TOP:
                loc = R_o.T @ (np.asarray(c["point"], float) - p_o)
                if np.hypot(loc[0], loc[1]) < 0.95 * radius:
                    out.add(a)
    return out


def top_tolerant_state(ctx, obj, radius, touch_N):
    ok, inf = U.tripod_state(ctx, R, obj, radius, touch_N)
    if not OVER_TOP_ON or not inf["others"]:
        return ok, inf
    top = _over_top_links(ctx, obj, GR)
    oth = [k for k in inf["others"] if k not in top]
    edge = all(r >= 0.8e3 * radius for r in inf["rho_mm"]) if inf["rho_mm"] else False
    ok = not inf["missing"] and not oth and edge and inf["gap_deg"] <= 180.0
    return ok, dict(inf, others=oth, over_top=sorted(top))


class TopTolerantTwist(TW.TwistStrokes):
    """TwistStrokes whose live-grip check tolerates the middle phalanges resting on the bulb's top (above)."""

    def _live_grip(self, ctx):
        ok, inf = top_tolerant_state(ctx, self.obj, self.shape.radius, self.live_N)
        n_on = sum(1 for v in inf["forces"].values() if v >= self.live_N)
        why = []
        if n_on < 3:
            why.append(f"{n_on} tips >= {self.live_N} N")
        if inf["others"]:
            why.append("other links: " + ",".join(inf["others"]))
        if inf["rho_mm"] and min(inf["rho_mm"]) < 0.8e3 * self.shape.radius:
            why.append(f"a tip on the top face (rho {min(inf['rho_mm']):.1f} mm)")
        if inf["gap_deg"] > self.gap_live_deg:
            why.append(f"gap {inf['gap_deg']:.0f} deg")
        live = not why or (bool(ctx.blackboard.get(f"twist_live_{self.obj}")) and n_on >= 2 and not inf["others"])
        return live, why, inf

    def _begin_close(self, ctx):
        """The re-grip pinch with the same top-tolerant state (TwistStrokes builds its own TripodPinch)."""
        super()._begin_close(ctx)
        if OVER_TOP_ON:
            self.pinch.state_fn = pinch_state(self.obj)


class ScrewTwist(TopTolerantTwist):
    """The screw-in strokes start from ThreadSeat's grip as it IS: TwistStrokes takes its digit closure from
    blackboard pinch_af_<obj> (the closure the pick's TripodPinch left ~6 s earlier), not from the shared PinchGrip's
    current af; at the hand-over the thumb jumped 7-12 deg per joint (cmc 24 -> 31, mcp 38 -> 26) and the three tips rolled
    the bulb back 9 deg, off its 8 deg of fresh thread (h3 61.60-61.85 s; g1 the same). LB_AFH=0: off."""

    def start(self, ctx):
        # LB_GWIN=cost: the strokes use their own seat window planned with the unscrew's settings (pick "cost", margin LB_GMG,
        # no wrist weights; at tilt 25: wrist flexion 17-26 deg over -92..-42), not stage F's "span" window (wrist flexion
        # 41-48, pronation 36-42); stage F's carry / catch keep theirs (w1: the cost window there lost the catch).
        if E("LB_GWIN") and self.window0 is None:
            key = "twist_window_new_seat_" + E("LB_GWIN")
            w = TW.seat_window(ctx, R, self.obj, "lamp", self.shape, key=key, pick=E("LB_GWIN"), margin_deg=F("LB_GMG", "4"),
                               weights=(SEAT_GOAL_KW["weights"] if E("LB_GWT", "0") == "1" else None))
            if w is not None:
                self.window_key = key
            ctx.mark(skill="S11cq", event="g_window", key=key, ok=w is not None,
                     win={k: (round(v, 1) if isinstance(v, float) else v) for k, v in (w or {}).items() if k in ("lo", "hi", "span", "az_mid", "wrist_mid_deg")})
        g = ctx.blackboard.get(f"pinch_grip_{self.obj}")
        if E("LB_AFH", "1") == "1" and g is not None and getattr(g, "af", None):
            ctx.blackboard[f"pinch_af_{self.obj}"] = {f: float(v) for f, v in g.af.items()}
            ctx.mark(skill="S11cd", event="af_handover", af={f: round(float(v), 3) for f, v in g.af.items()})
        self._gkw0 = dict(self.grip_kw)
        super().start(ctx)

    def _begin_turn(self, ctx, from_live=False):
        """LB_SGM1=depth: the stroke turned from ThreadSeat's live grip uses the position-controlled closure (j1: no roll-back
        at the hand-over); the later strokes, from their own re-grips, the configured mode."""
        if E("LB_SGM1", "depth"):
            self.grip_kw = dict(self._gkw0, mode=E("LB_SGM1", "depth")) if from_live else dict(self._gkw0)
        # in the seat window (thread angle < LB_SSAT deg) the strokes use the saturated-flexor grip ("sat": the tip
        # force = effort x cap, insensitive to mm of arm lag); the depth grip's ~5 N summed cannot turn into the rising seat
        # torque (6-14 deg per stroke below 25 deg). LB_SSAT=0: off. LB_SFMAX: TwistGripSpec F_max there (N per tip).
        en, ang, part = thread(ctx)
        if F("LB_SSAT", "35") > 0 and en and part == PARTS[self.obj] and ang < np.radians(F("LB_SSAT", "35")):
            self.grip_kw = dict(self._gkw0, mode=E("LB_SSATM", "sat"))
            if E("LB_SFMAX"):
                self.grip_kw["F_max"] = F("LB_SFMAX", "8")
            ctx.mark(skill="S11cn", event="seat_grip", ang_deg=round(float(np.degrees(ang)), 1), kw=dict(self.grip_kw))
        out = super()._begin_turn(ctx, from_live=from_live)
        self._path_jump_cap(ctx)
        return out

    def _begin_back(self, ctx):
        """(With LB_GWIN=cost the window is the unscrew-like branch.) LB_BWALL=1: every return between strokes runs along the stroke window's own posture path, the arm's posture blended
        from the stroke's end posture to the window's (TwistStrokes back_window, which only does this when the return is cut short).
        o1: without it the re-grips drift through the arm's null space (shoulder_rot 31 -> -14, wrist_flex 29 -> 55 deg at the
        stroke starts over 68-120 s; 54-69 deg flexion for 40 s)."""
        super()._begin_back(ctx)
        if E("LB_BWALL", "0") != "1" or getattr(self, "back_path", None) is None or self.back_blend is not None:
            return
        c, axis = self.frame(ctx)
        alt = self._back_path_window(ctx, self.az_back0, c, axis, self.back_d)
        if alt is not None and abs(alt[0][-1][0]) >= abs(self.back_d) - 2.0:
            self.back_path, self.back_blend = alt
            ctx.mark(skill="S11cn", event="back_window_all", d_back=round(float(self.back_d), 1),
                     blend_deg=round(max(abs(np.degrees(v)) for v in alt[1].values()), 1))

    PJ_JOINTS = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron")

    def _path_jump_cap(self, ctx):
        """The stroke-end arm jump (two runs, at 88.7 s / 95.6 s: clav_elev -3 -> 17, shoulder_abd 55 -> 0 deg in 0.25 s while
        the pads hold the engaged bulb, lamp tilt 18-28 deg). Logs the turn path's largest joint step; LB_PJUMP > 0 (deg per path
        step) ends the stroke LB_PJM deg before the first step above it (the arm stays on its branch; the next stroke re-grips)."""
        path = getattr(self, "path", None)
        if not path or len(path) < 3:
            return
        names = [f"{self.side}_{j}" for j in self.PJ_JOINTS]
        steps = []
        for i in range(1, len(path)):
            a, b = path[i - 1][1], path[i][1]
            dq = {n: abs(float(b.get(n, 0.0)) - float(a.get(n, 0.0))) for n in names if n in a and n in b}
            n_ = max(dq, key=dq.get) if dq else None
            steps.append((abs(float(path[i][0])), np.degrees(dq[n_]) if n_ else 0.0, n_))
        i_max = int(np.argmax([x[1] for x in steps]))
        thr = F("LB_PJUMP", "0")
        first = next((x for x in steps if x[1] > thr), None) if thr > 0 else None
        wrist = float(self.cur.get("wrist_deg", 0.0))
        cut = None
        if first is not None and first[0] - F("LB_PJM", "2") < wrist:
            cut = float(max(F("LB_PJMIN", "15"), first[0] - F("LB_PJM", "2")))
            if cut < wrist:
                T = max(0.45, cut / max(self.turn_rate, 1.0)) if self.path is not None else self.stroke_T * max(0.6, cut / 100.0)
                self.az_track = U.ScalarTrack(self.az0)
                self.t_turn_end = self.az_track.add(self.t_load_end, T, self.az0 + self.direction * cut)
                ctx.blackboard["stroke_T"] = T + self.load_T
                self.cur["wrist_deg"] = cut
                self.cur["T_turn"] = T
            else:
                cut = None
        ctx.mark(skill="S11cn", event="path_jump", k=self.cur.get("k"), wrist=round(wrist, 1), room=round(abs(float(path[-1][0])), 1),
                 max_step=round(steps[i_max][1], 1), at_az=round(steps[i_max][0], 1), joint=steps[i_max][2], cut=cut)


def pinch_state(obj):
    def fn(ctx, tips):
        return top_tolerant_state(ctx, obj, tripod(ctx).radius, 0.5)
    return fn


def tripod(ctx):
    if not TRI:
        TRI.append(open_ulnar(ctx.hands[R].shape("tripod", radius=F("LB_SHR", str(RR)), h=TRI_H, axis_tilt_deg=F("LB_TILT", "25"),
                                                 axis_tilt_dir_deg=F("LB_TDIR", "-90"))))
    return TRI[0]


def thread(ctx):
    ex = ctx.obs.get("extra") or {}
    return (float(ex.get("lamp_socket_thread_engaged", 0.0)) > 0.5, float(ex.get("lamp_socket_thread_angle", 0.0)),
            int(round(float(ex.get("lamp_socket_thread_part", -1)))))


def phi_eng(ctx):
    return float(ctx.info["constants"]["objects"]["lamp"]["thread"]["phi_eng"])


def on_thread(ctx, name):
    en, _, part = thread(ctx)
    return en and part == PARTS[name]


def remaining_fn(name, direction):
    def fn(ctx):
        en, ang, part = thread(ctx)
        if not (en and part == PARTS[name]):
            return 0.0 if direction > 0 else None
        return float(np.degrees(phi_eng(ctx) - ang)) if direction > 0 else float(np.degrees(ang))
    return fn


def torque_fn(ctx):
    _, ang, _ = thread(ctx)
    return 0.30 if ang < np.radians(35.0) else F("LB_TRUN", "0.05")


def socket_frame(ctx, name):
    """(base, axis): the socket axis through the bulb's base (TwistStrokes' frame with mate 'lamp')."""
    L = ctx.scene.obj("lamp")
    ax = np.asarray(L.R, float) @ np.array([0.0, 0.0, 1.0])
    lp = np.asarray(L.pos, float)
    b = np.asarray(ctx.scene.obj(name).pos, float)
    return lp + ax * float((b - lp) @ ax), ax


def bulb_view(name):
    return lambda c: TW.frame_view(*socket_frame(c, name), RR)


def blend_hand(ctx, res, qh, frac):
    """Command the hand along the arm knots: from its commanded shape to qh over the first `frac` of the path."""
    h0 = {k: float(ctx.cmd.targets[ctx.cmd.index[k]]) for k in qh}
    n_ = max(len(res.knots) - 1, 1)
    res.knots = [{**q_, **{k: h0[k] + min(1.0, i_ / max(frac * n_, 1e-6)) * (float(qh[k]) - h0[k]) for k in qh}}
                 for i_, q_ in enumerate(res.knots)]


def _rot(ax, deg):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def lift_vias(ctx, pre):
    """LB_LIFTV=1 (task v7: the table's front edge at y -0.10 is ~52 mm in front of the resting fingertips): lift the
    hand out from under the table. v0: the wrist up LB_LZ and back LB_LB along the fingers' heading, the hand pitched up LB_LP deg about
    the horizontal axis across the fingers (the fingertips rise and draw back, in front of the edge). Optional v1 (LB_LV1=1): the wrist
    over the edge, LB_L1Z above the top, its orientation halfway to the pre pose."""
    from hoigenbench.skills.reach import Reach
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W0 = ctx.kin.wrist(R)
    f = ctx.kin.fingertips(R)[1:4].mean(0) - W0.p
    f[2] = 0.0
    f /= np.linalg.norm(f)
    ax = np.cross(f, np.array([0.0, 0.0, 1.0]))
    R0 = _rot(ax, F("LB_LP", "30")) @ np.asarray(W0.R, float)
    v0 = Pose(np.asarray(W0.p, float) + np.array([0.0, 0.0, F("LB_LZ", "0.05")]) - F("LB_LB", "0.05") * f, R0)
    out = [v0]
    if E("LB_LV1", "0") == "1":
        from hoigenbench.skills.motion import _exp, _rotvec
        edge, tz = float(Reach._edge_y(ctx)), float(ctx.scene.table_z)
        p1 = np.array([W0.p[0] + 0.5 * (pre.p[0] - W0.p[0]), edge - F("LB_L1B", "0.05"), tz + F("LB_L1Z", "0.08")])
        out.append(Pose(p1, _exp(0.5 * _rotvec(np.asarray(pre.R) @ R0.T)) @ R0))
    ctx.blackboard["s11cs_lift_v0"] = v0
    ctx.mark(skill="S11cs", event="lift_vias", n=len(out), v0=[round(float(x), 3) for x in v0.p])
    return out


def old_reach_plan(ctx):
    """armplan reach from the lap (exact geoms; the lamp an obstacle) to the tripod pose at the first unscrew stroke's start
    azimuth (TwistStrokes' window, cached on the blackboard), via a pre pose up the approach axis."""
    tri = tripod(ctx)
    az0 = TW.stroke_start_az(ctx, R, "old_bulb", tri, mate="lamp", direction=+1, edge_margin_deg=F("LB_EM", "5.0"))
    if E("LB_AZ0"):
        az0 = F("LB_AZ0", "0")
    ctx.blackboard["old_az0"] = float(az0)
    view = bulb_view("old_bulb")(ctx)
    pre = tri.wrist_for(view, region=(TRI_H, az0), standoff=F("LB_SO1", "0.07"))
    P = tri.wrist_for(view, region=(TRI_H, az0), standoff=F("LB_SO", "0.025"))
    hq = dict(tri.at(F("LB_PA", "-0.3")))
    goals = [pre, P]
    if E("LB_LIFTV", "1") == "1":
        goals = lift_vias(ctx, pre) + goals
    res = AP.plan_path(ctx, R, goals, hand_q=hq, posture="adl", trunk=E("LB_BTR", "fixed"),
                       via_blend_m=F("LB_LVB", "0.02"), margin={"hand": F("LB_BMH", "0.012"), "fing": F("LB_BMF", "0.010")},
                       T=(F("LB_BT", "0") or None))
    blend_hand(ctx, res, hq, F("LB_HBL", "0.5"))
    ctx.mark(skill="S11bx", event="old_reach", az0=round(float(az0), 1), win=str(ctx.blackboard.get("twist_window_old_bulb"))[:200])
    print(AP.table(res.report, tag="S11bx old_reach "), flush=True)
    return res


def bulb_pose_goal(name, dxyz):
    def fn(c):
        o = c.scene.obj(name)
        return Pose(np.asarray(o.pos, float) + np.asarray(dxyz, float), np.asarray(o.R, float))
    return fn


def spot_goal(name, spot, dz):
    return lambda c: Pose(np.array([spot[0], spot[1], float(c.scene.table_z) + dz]), np.eye(3))


class RegripIfLost(TripodPinch):
    """LB_REGRIP=1: between the unscrew and old_up. Done at once when >= 2 tips hold the freed bulb (the live hand-over
    goes on); on old_up's Retry (its grip lost) a fresh tripod pinch at the hand's current azimuth. v7 e0 / l1 / l2: the
    hand-over to PinchCarry dropped the freed bulb (tips 1.2 -> 0.1 N at the first carry tick, 'lost' 0.2 s later); the
    v6 bake's tips recovered from the same dip."""

    def start(self, ctx):
        tips = U.tip_forces(ctx, self.side, self.obj)
        self.skip = sum(1 for v in tips.values() if v >= 0.3) >= 2
        ctx.mark(skill="S11cs", event="regrip_check", skip=bool(self.skip), tips={k: round(float(v), 2) for k, v in tips.items()})
        if not self.skip:
            super().start(ctx)

    def step(self, ctx):
        if self.skip:
            return Status.DONE
        return super().step(ctx)


class OldPinch(TripodPinch):
    """TripodPinch at the azimuth the reach planned (blackboard old_az0)."""

    def start(self, ctx):
        self.az = ctx.blackboard.get("old_az0")
        super().start(ctx)


def lamp_tilt_deg(ctx):
    Rl = np.asarray(ctx.scene.obj("lamp").R, float)
    return float(np.degrees(np.arccos(np.clip(Rl[2, 2], -1.0, 1.0))))


def lamp_ok(ctx):
    t = lamp_tilt_deg(ctx)
    return (t < 3.0, f"lamp tilt {t:.1f} deg")


def gripped(ctx, name):
    c = ctx.contacts_of(name) if hasattr(ctx, "contacts_of") else None
    return True if c is None else bool(c)


def init_home(ctx):
    init = ctx.info["init_targets"]
    get = (lambda n: float(init[n])) if isinstance(init, dict) else (lambda n: float(init[ctx.cmd.index[n]]))
    names = list(KT.TRUNK) + KT._arm_names(ctx, R)
    q0 = {n: get(n) for n in names}
    hand = [n for n in ctx.kin.actuator_names if n.startswith("R_") and any(k in n for k in ("thumb", "index", "middle", "ring", "little"))]
    return q0, {n: get(n) for n in hand}


def home_plan(ctx):
    """Planned way home (armplan, exact geoms) to the t0 wrist pose with the t0 hand and trunk."""
    q0, h_rest = init_home(ctx)
    W0 = AP.fk(ctx, R, q0)
    goals = [W0]
    if E("LB_LIFTV", "1") == "1" and E("LB_HOMEV", "1") == "1" and ctx.blackboard.get("s11cs_lift_v0") is not None:
        goals = [ctx.blackboard["s11cs_lift_v0"], W0]       # back down under the table edge the way the hand came out
    res = AP.plan_path(ctx, R, goals, hand_q=h_rest, posture="adl", trunk={n: q0[n] for n in KT.TRUNK}, q_nom=q0)
    print(AP.table(res.report, tag="S11bx home ").split("\n")[0][:400], flush=True)
    return res


# ---- new bulb (stages E-G): pick from the carton, seat (catch the thread), screw in to snug -------------------------
NEW_AZ = F("LB_NAZ", "-110")              # plan-time gate: -100..-120 pass at the carton
NEW_H = F("LB_NTRIH", str(TRI_H))         # the new bulb's pad height (on the straight tube, 44-106 mm, not the dome start)
SEAT_H = 0.098 + 0.00998                  # lamp constants: seat 0.098 + h_start (the thread start above the lamp's base)
SEATCARRY = {"free_yaw": False, "q_nom_key": "twist_window_new_seat_q",
             "ik_kw": {"restarts": False, "margin_deg": 4.0, "w_center": 1e-4,
                       "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}}
SEAT_GOAL_KW = {"up_m": F("LB_SUP", "0.03"), "key": "twist_window_new_seat", "edge_margin_deg": 6.0,
                "weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "pick": "span", "margin_deg": 10.0}
# the seat window's start-posture pick. "span" + margin 10 + wrist weights picks a branch with wrist flexion 41-48 deg,
# pronation 36-42, shoulder adduction over the window (tilt 25); "cost" + margin 4 (the unscrew's own stroke_window settings)
# picks the unscrew's branch at the same socket: wrist flexion 17-26 deg over -92..-42 (the unscrew strokes never tilted the lamp > 1.1 deg).
if E("LB_SPICK"):
    SEAT_GOAL_KW = dict(SEAT_GOAL_KW, pick=E("LB_SPICK"), margin_deg=F("LB_SMG", "4"))
    if E("LB_SWT", "0") == "0":
        SEAT_GOAL_KW["weights"] = None
SEAT_KW = {"control": "track", "drop_in": False, "grip_mode": "depth", "F_floor_N": 1.0, "rest_h": SEAT_H,
           "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}, "ik_kw": SEATCARRY["ik_kw"], "arm_rate_deg_s": 150,
           "q_nom_key": "twist_window_new_seat_q", "press_gain": 0.004, "tilt_gain": 2.0, "max_tries": 4,
           "dz_max": 0.0005, "dz_backoff": 3e-05, "push_N": 1.5}
if E("LB_CWC", "0") == "0":           # no range centering in the seat either (it flips the arm branch)
    SEAT_KW["ik_kw"] = {k: v for k, v in SEAT_KW["ik_kw"].items() if k not in ("w_center", "center_joints")}
if E("LB_SAR"):
    SEAT_KW["arm_rate_deg_s"] = F("LB_SAR", "150")
SCREW_KW = dict(TWIST_KW, window_key="twist_window_new_seat", seat_tol_deg=2.0, timeout_s=F("LB_STO", "105"))
# stage G re-grip / return posture control (opt-in). LB_GRB=1: re-grips solve in the stroke's branch (q_nom = the posture the
# return arrived in, warm, no restarts); LB_GCEN: range-centering weight on LB_GCJ joints for the skill's own solves (and the re-grips
# with LB_GRB=1). d4: the re-grips drifted to wrist flexion 53-59 deg (median) over 100-175 s.
if E("LB_GRB", "0") == "1":
    SCREW_KW["regrip_branch_ik"] = True
if E("LB_GCEN", "6.7e-05"):
    SCREW_KW["ik_extra"] = {"w_center": F("LB_GCEN", "6.7e-05"), "center_joints": E("LB_GCJ", "wrist_flex").split(",")}
# drink_water's official re-screw tail (via bottle_backpack SCREW_KW: no roll, no comply, branch-keeping re-grips, 2-tip
# minimum), the window / seat tolerance / timeout of this plan. f1 (TWIST_KW): stroke 1 lifted the hand 9 mm 8 deg into the
# thread and the helix spun the bulb back off it (61.5-61.8 s).
DW_SCREW = {"window_key": "twist_window_new_seat", "use_live": True, "load_T": 0.15, "approach": 0.012,
            "return_T": 0.3, "regrip_seek_mm_s": 80, "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True,
            "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True, "min_turn_deg": 15.0,
            "edge_margin_deg": 5.0, "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0, "back_home_ki": 2.0,
            "regrip_home_ki": 4.0, "comply": False, "pinch_min_tips": 2, "regrip_window_s": 0.6, "roll": False,
            "max_strokes": 40, "max_failed": 8, "timeout_s": F("LB_STO", "85"), "regrip_branch_ik": True, "regrip_memory": False,
            "path_weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "regrip_arrive_mm": 2.0, "seat_tol_deg": 2.0,
            "release_wait_s": 0.12, "release_open_T": 0.2, "release_unload_T": 0.08}
if E("LB_SKW", "tw") == "dw":
    SCREW_KW = DW_SCREW
if E("LB_SLIFT", "0.012"):         # the screw strokes' lift-off after each release (k1: the lamp tilted 6-12 deg at stroke ends)
    SCREW_KW = dict(SCREW_KW, lift_off_m=F("LB_SLIFT", "0.012"))
if E("LB_SWK"):           # the strokes' window (e.g. twist_window_old_bulb: the unscrew's window at the same socket)
    SCREW_KW = dict(SCREW_KW, window_key=E("LB_SWK"))
if E("LB_SGM", "depth"):           # the strokes' TwistGrip mode ("depth": position-controlled closure, as ThreadSeat's PinchGrip)
    SCREW_KW = dict(SCREW_KW, grip_kw={**SCREW_KW.get("grip_kw", {}), "mode": E("LB_SGM", "depth")})
# the in-hand roll adds nothing on the screw-in (object turn = wrist turn; the depth grip keeps the thumb / index depth <= 1,
# where rolled_at returns the plain shape), so its 20 deg roll gain made slip_est 0.3-0.6 and the wrist ran to the window's hi edge,
# where the arm flips (clav_elev 4 -> 21 deg in 0.05 s) and pulls the lamp over (28 deg, m3 88.7 s). LB_SROLL=0: no roll, LB_SSD: a cap
# on each stroke's wrist turn (deg), LB_SMAXS: max strokes.
if E("LB_SROLL", "1") == "0":
    SCREW_KW = dict(SCREW_KW, roll=False)
if E("LB_SSD", "39.7"):             # default (LB_SSD= for the window)
    SCREW_KW = dict(SCREW_KW, stroke_deg=F("LB_SSD", "39.7"))
if E("LB_SMAXS", "40"):
    SCREW_KW = dict(SCREW_KW, max_strokes=int(F("LB_SMAXS", "40")))
if E("LB_SRATIO"):                 # TwistStrokes' grip ratio over the slip limit (default 1.35)
    SCREW_KW = dict(SCREW_KW, ratio=F("LB_SRATIO", "1.35"))
if E("LB_SFMIN"):                  # TwistGripSpec F_min, N per tip
    SCREW_KW = dict(SCREW_KW, grip_kw={**SCREW_KW.get("grip_kw", {}), "F_min": F("LB_SFMIN", "1.0")})


def carry_kw():
    """The seat carry's keywords. o1 / d1: at 57.13 s the per-tick IK jumped 83 deg to another arm branch (same hand
    pose, err 0.8 mm) and the rate-limited swing threw the bulb: LB_CQN=0 drops the window-posture pull (q_nom_key),
    LB_CWC=0 the range centering (w_center)."""
    kw = {**NEW_GRIP, **SEATCARRY}
    ik = dict(kw["ik_kw"])
    if E("LB_CQN", "1") == "0":
        kw["q_nom_key"] = None
    if E("LB_CWC", "0") == "0":
        ik.pop("w_center", None)
        ik.pop("center_joints", None)
    kw["ik_kw"] = ik
    if E("LB_CAR"):
        kw["arm_rate_deg_s"] = F("LB_CAR", "150")
    return kw


class DbgCarry(PinchCarry):
    """Probe: prints the per-tick IK of the carry's first 0.5 s (LB_DBG=1)."""

    def step(self, ctx):
        if E("LB_DBG") != "1" or ctx.t > getattr(self, "_t0", ctx.t) + 0.5:
            return super().step(ctx)
        self._t0 = getattr(self, "_t0", ctx.t)
        f0 = U.solve_arm
        rec = {}

        def f(ctx_, side, p, R_, **kw):
            sol = f0(ctx_, side, p, R_, **kw)
            rec.update(p=np.round(1e3 * np.asarray(p), 0).tolist(), err=round(1e3 * float(sol.pos_err_m), 1),
                       rot=round(float(np.degrees(sol.rot_err_rad)), 1), qn=sorted(kw.get("q_nom", {}) or {})[:3],
                       dq=round(float(max(abs(np.degrees(v - float(ctx_.cmd.targets[ctx_.cmd.index[k]]))) for k, v in sol.targets.items() if k in ctx_.cmd.index)), 1))
            return sol
        U.solve_arm = f
        try:
            st = super().step(ctx)
        finally:
            U.solve_arm = f0
        p_o, _ = U.object_pose(ctx, self.obj)
        print(f"DBG carry t {ctx.t:.3f} obj {np.round(1e3 * p_o).tolist()} {rec}", flush=True)
        return st


class BlendCarry(DbgCarry):
    """The seat carry whose IK posture pull (q_nom) moves from the commanded arm posture at its start to the stroke
    window's posture (seat_approach_pose's blackboard q) along the carry's min-jerk time course. With the window posture as
    q_nom from the first tick, the per-tick solve (200 DLS iterations) swung 83 deg through the arm's self-motion in one tick
    and the 150 deg/s rate limit threw the bulb (o1 / d1 57.13 s); without any pull the carry arrives in the other branch
    (wrist flexion 74 deg) and ThreadSeat's pull flips it there instead (c3 58.6 s)."""

    def start(self, ctx):
        super().start(ctx)
        idx = ctx.cmd.index
        self._qw = dict(ctx.blackboard.get(SEATCARRY["q_nom_key"]) or {})
        self._q0 = {k: float(ctx.cmd.targets[idx[k]]) for k in self._qw if k in idx}
        self._tb = (ctx.t, float(self.t_end - ctx.t))
        self.q_nom_key = "s11cd_carry_qnom" if self._qw else None
        self._blend(ctx)

    def _blend(self, ctx):
        if not self._qw:
            return
        u = min(1.0, max(0.0, (ctx.t - self._tb[0]) / max(F("LB_QBF", "1.0") * self._tb[1], 1e-6)))
        s_ = u * u * u * (10 - 15 * u + 6 * u * u)
        ctx.blackboard["s11cd_carry_qnom"] = {k: (1 - s_) * self._q0[k] + s_ * float(v) for k, v in self._qw.items() if k in self._q0}

    def step(self, ctx):
        self._blend(ctx)
        return super().step(ctx)


def window_q_at(ctx, key, az):
    """The stroke window's scanned arm posture at thumb azimuth az (interpolated as TwistStrokes.q_nom_at)."""
    q_at = (ctx.blackboard.get(key) or {}).get("q_at") or {}
    if not q_at:
        return None
    a = U.wrap_deg(az)
    ks = sorted(q_at, key=lambda k: abs(U.wrap_deg(k - a)))[:2]
    if len(ks) < 2 or abs(U.wrap_deg(ks[1] - a)) > 30:
        return dict(q_at[ks[0]])
    d0, d1 = abs(U.wrap_deg(ks[0] - a)), abs(U.wrap_deg(ks[1] - a))
    s_ = d0 / max(d0 + d1, 1e-9)
    return {k: (1 - s_) * q_at[ks[0]][k] + s_ * q_at[ks[1]].get(k, q_at[ks[0]][k]) for k in q_at[ks[0]]}


def hand_az(ctx, shape, h):
    """The hand's thumb azimuth about the lamp's socket axis (TwistStrokes.az_of_hand, measured wrist)."""
    L = ctx.scene.obj("lamp")
    axis = U.unit(np.asarray(L.axis, float))
    c = np.asarray(L.base, float)
    R_ref = shape.wrist_for(TW.frame_view(c, axis, shape.radius), region=(h, 0.0)).R
    _, R_h = U.hand_pose(ctx, R)
    return U.wrap_deg(float(np.degrees(U.angle_about(R_ref, R_h, axis))))


class SeatQ(TW.ThreadSeat):
    """ThreadSeat whose posture pull (q_nom) is the stroke window's posture at the hand's CURRENT azimuth, not the
    window start's: the press-turn turned the hand 26-33 deg (in-hand slip) away from the start, the arm stayed in the
    start's posture (wrist ulnar 24, clavicle protraction at -20) and the first stroke's pull toward the window posture
    raised the hand 22 mm and the helix spun the bulb back off its 8 deg of thread (f1 / g1 61.5-61.8 s). LB_SQ=0: off."""

    def step(self, ctx):
        if E("LB_SQ", "0") == "1":
            key = SEAT_GOAL_KW["key"]
            q = window_q_at(ctx, key, hand_az(ctx, self.shape, float(self.shape.options.get("h", 0.011))))
            if q:
                ctx.blackboard["s11cd_seat_qnom"] = q
                self.q_nom_key = "s11cd_seat_qnom"
        return super().step(ctx)


def new_reach_plan(ctx):
    tri = tripod(ctx)
    az = NEW_AZ
    ctx.blackboard["new_az0"] = float(az)
    view = bulb_view_free("new_bulb")(ctx)
    pre = tri.wrist_for(view, region=(NEW_H, az), standoff=F("LB_NSO1", "0.07"))
    P = tri.wrist_for(view, region=(NEW_H, az), standoff=F("LB_NSO", "0.025"))
    hq = dict(tri.at(-0.3))
    res = AP.plan_path(ctx, R, [pre, P], hand_q=hq, posture="adl", trunk=E("LB_BTR", "fixed"), allow=("box",),
                       via_blend_m=0.02, margin={"hand": 0.012, "fing": 0.010})
    blend_hand(ctx, res, hq, 0.5)
    print(AP.table(res.report, tag="S11bx new_reach ").split("\n")[0][:300], flush=True)
    return res


def bulb_view_free(name):
    return lambda c: TW.frame_view(np.asarray(c.scene.obj(name).pos, float), np.asarray(c.scene.obj(name).R, float)[:, 2], RR)


class NewPinch(TripodPinch):
    def start(self, ctx):
        self.az = ctx.blackboard.get("new_az0")
        super().start(ctx)


def new_axis(c):
    o = c.scene.obj("new_bulb")
    return (np.asarray(o.pos, float), np.asarray(o.R, float)[:, 2])


SNUG_DEG = F("LB_SNUG", "14.5")   # v6: E9 "snug" = thread angle <= 15 deg; the hand stops turning once the thread is this
                                # far into the seat window (it turns against >= 0.6 of the seat torque there); v5: 2.5


def seated(ctx, name):
    en, ang, part = thread(ctx)
    return en and part == PARTS[name] and ang <= np.radians(SNUG_DEG)


# ---- the L hand steadies the lamp's base during the screw-in strokes (text.md reading 1, rubric C3; opt-in LB_LST=1) -----
# The fingertips of a lightly curled L hand rest on the base's top (radius LB_LR from the axis at azimuth LB_LAZ deg, lamp frame) and
# press down with a moderate force (palmpress.PalmPress, force band LB_LFS..LB_LFM N) from the end of the new bulb's seat until it
# is snug, then lift off and the hand goes home the way it came (out from under the table edge by a pitched-up via, as stage A).
LS = "L"
L_AZ, L_RAD = F("LB_LAZ", "-100"), F("LB_LR", "0.048")
L_HEAD, L_TILTS = F("LB_LHD", "60"), [float(x) for x in E("LB_LTL", "15,5,25").split(",")]
L_MCP, L_CURL = F("LB_LMC", "0.6"), F("LB_LCU", "0.8")


def l_hand_q():
    from _lib import palmpress as PM
    return PM.flat_q(LS, mcp=L_MCP, curl=L_CURL)


def l_point(ctx):
    Lm = ctx.scene.obj("lamp")
    a = np.radians(L_AZ)
    return np.asarray(Lm.pos, float) + np.asarray(Lm.R, float) @ np.array([L_RAD * np.cos(a), L_RAD * np.sin(a), 0.024])


def l_press_pose(ctx):
    """palmpress.plan_contact: the wrist pose with the hand's lowest patch (the fingertips at a negative tilt) LB_LGAP above the
    press point, fingers heading LB_LHD deg (world, from +x) turned by the yaws."""
    if ctx.blackboard.get("s11cx_lpp") is None:
        from _lib import palmpress as PM
        h = np.radians(L_HEAD)
        res = PM.plan_contact(ctx, LS, l_point(ctx), hand_q=l_hand_q(), heading=(np.cos(h), np.sin(h)),
                              yaws=(0.0, -15.0, 15.0, -30.0, 30.0), tilts=tuple(L_TILTS), gap=F("LB_LGAP", "0.03"), max_ik=30)
        ctx.blackboard["s11cx_lpp"] = res
        ctx.mark(skill="S11cx", event="l_press_pose", err_mm=round(1e3 * float(res["err"]), 1), yaw=res["yaw"], tilt=res["tilt"],
                 heel=np.round(np.asarray(res["heel"]) * 1e3, 1).tolist(), P=np.round(np.asarray(res["P"].p) * 1e3, 1).tolist())
    return ctx.blackboard["s11cx_lpp"]


def l_lift_v0(ctx):
    """lift_vias' v0 for the L hand (its resting fingertips are under the table's front edge)."""
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W0 = ctx.kin.wrist(LS)
    f = ctx.kin.fingertips(LS)[1:4].mean(0) - W0.p
    f[2] = 0.0
    f /= np.linalg.norm(f)
    ax = np.cross(f, np.array([0.0, 0.0, 1.0]))
    R0 = _rot(ax, F("LB_LLP", "30")) @ np.asarray(W0.R, float)
    v0 = Pose(np.asarray(W0.p, float) + np.array([0.0, 0.0, F("LB_LLZ", "0.05")]) - F("LB_LLB", "0.05") * f, R0)
    ctx.blackboard["s11cx_lv0"] = v0
    return v0


def l_reach_plan(ctx):
    pp = l_press_pose(ctx)
    P = pp["P"]
    pre = Pose(np.asarray(P.p, float) + np.array([0.0, 0.0, F("LB_LPRE", "0.05")]), P.R)
    goals = ([l_lift_v0(ctx)] if E("LB_LLV", "0") == "1" else []) + [pre, P]
    res = AP.plan_path(ctx, LS, goals, hand_q=pp["hand_q"], posture="adl", trunk="fixed", via_blend_m=0.02,
                       margin={"hand": 0.010, "fing": 0.008})
    print(AP.table(res.report, tag="S11cx l_reach ")[:(None if E("LB_LDBG") else 400)], flush=True)
    return res


def l_init(ctx):
    init = ctx.info["init_targets"]
    get = (lambda n: float(init[n])) if isinstance(init, dict) else (lambda n: float(init[ctx.cmd.index[n]]))
    q0 = {n: get(n) for n in list(KT.TRUNK) + KT._arm_names(ctx, LS)}
    hand = [n for n in ctx.kin.actuator_names if n.startswith("L_") and any(k in n for k in ("thumb", "index", "middle", "ring", "little"))]
    return q0, {n: get(n) for n in hand}


def l_home_plan(ctx):
    q0, h_rest = l_init(ctx)
    goals = [AP.fk(ctx, LS, q0)]
    if ctx.blackboard.get("s11cx_lv0") is not None:
        goals = [ctx.blackboard["s11cx_lv0"]] + goals
    res = AP.plan_path(ctx, LS, goals, hand_q=h_rest, posture="adl", trunk={n: q0[n] for n in KT.TRUNK}, q_nom=q0)
    print(AP.table(res.report, tag="S11cx l_home ").split("\n")[0][:400], flush=True)
    return res


def l_stage():
    from _lib import palmpress as PM
    n = "new_bulb"
    press = PM.PalmPress(LS, l_point, ("lamp",), lambda c: seated(c, n) or bool(c.blackboard.get("s11cx_lrel")),
                         hand_q=l_hand_q(), heel=None, F_touch=0.5, F_set=F("LB_LFS", "5"), F_max=F("LB_LFM", "10"), v_free=0.03,
                         v_press=0.01, seek_max=F("LB_LSK", "0.08"), stiff_press=F("LB_LSP", "1.0"), hold_s=0.1, retract=0.04,
                         retract_T=0.8, timeout_s=150.0, fk="commanded")
    _st = press.start

    def start(ctx):                              # the contact patch of the planned pose, not the palm heel
        press.heel = np.asarray(l_press_pose(ctx)["heel"], float)
        press.hand_q = dict(l_press_pose(ctx)["hand_q"])
        _st(ctx)
    press.start = start
    return SP.Stage("S", [SP.Move("l_reach", LS, plan=l_reach_plan, after=E("LB_LAFT", "new_seat")),
                          SP.Raw(Step("l_press", press, lane=LS, after="l_reach")),
                          SP.Move("l_home", LS, plan=l_home_plan, after="l_press")], physics=True)


def new_stages(tri):
    n = "new_bulb"
    return [SP.Stage("E", [SP.Move("new_reach", R, plan=new_reach_plan),
                           SP.Raw(Step("new_pinch", NewPinch(R, n, tri, region_h=NEW_H, view_fn=bulb_view_free(n), state_fn=pinch_state(n), **PINCH_KW),
                                       lane=R, after=SP.AUTO)),
                           SP.Raw(Step("new_up", PinchCarry(R, n, goal=bulb_pose_goal(n, (0.0, 0.0, F("LB_NUP", "0.10"))), T=0.9,
                                                            **NEW_GRIP), lane=R, after=SP.AUTO))],
                     events=("E7",), physics=True),
            SP.Stage("F", [SP.Raw(Step("new_carry", (BlendCarry if E("LB_QB", "1") == "1" else DbgCarry)(R, n, goal=lambda c: TW.seat_approach_pose(c, R, n, "lamp", tri, direction=-1,
                                                                                                         **SEAT_GOAL_KW),
                                                               T=F("LB_CT", "1.6"), **carry_kw()), lane=R, after=SP.AUTO)),
                           SP.Raw(Step("new_seat", SeatQ(R, n, "lamp", new_axis, tri, engaged_fn=lambda c: on_thread(c, n),
                                                                 **SEAT_KW), lane=R, after=SP.AUTO))],
                     exit=lambda c: (on_thread(c, n), f"new bulb engaged {on_thread(c, n)}"), events=("E8",), physics=True),
            SP.Stage("G", [SP.Raw(Step("new_screw", ScrewTwist(R, n, new_axis, tri, direction=-1, mate="lamp", trunk=False,
                                                                    n_strokes=int(F("LB_NSS", "30")), remaining_fn=remaining_fn(n, -1),
                                                                    done_fn=lambda c: seated(c, n), torque_fn=torque_fn, **SCREW_KW),
                                       lane=R, after=SP.AUTO, until=EV.held_for(lambda c: seated(c, n), 0.3))),
                           SP.Raw(Step("new_release", PinchRelease(R, n, tri, **RELEASE_KW), lane=R, after=SP.AUTO))],
                     exit=lambda c: (seated(c, n), f"seated {seated(c, n)}"), events=("E9",), physics=True)] + \
        ([l_stage()] if E("LB_LST", "1") == "1" else [])


def stages(info, ctx):
    tri = tripod(ctx)
    n = "old_bulb"
    out = [SP.Stage("A", [SP.Move("old_reach", R, plan=old_reach_plan)], entry=lamp_ok, exit=lamp_ok, events=("E1",),
                    choices={"tilt": F("LB_TILT", "25"), "ring_little": (RL_MCP, RL_CURL, RL_ABD)}),
           SP.Stage("B", [SP.Raw(Step("old_pinch", OldPinch(R, n, tri, region_h=TRI_H, view_fn=bulb_view(n), state_fn=pinch_state(n), **PINCH_KW),
                                      lane=R, after=SP.AUTO))], exit=lamp_ok, events=("E4",)),
           SP.Stage("C", [SP.Raw(Step("old_unscrew", TopTolerantTwist(R, n, None, tri, direction=+1, mate="lamp", trunk=False,
                                                                     n_strokes=int(F("LB_NS", "16")), remaining_fn=remaining_fn(n, +1),
                                                                     done_fn=lambda c: not on_thread(c, n), torque_fn=torque_fn, **TWIST_KW),
                                      lane=R, after=SP.AUTO, until=EV.held_for(lambda c: not on_thread(c, n), 1.5)))],
                    exit=lambda c: (not on_thread(c, n), f"thread engaged {on_thread(c, n)}"), events=("E5",), physics=True),
           SP.Stage("D", ([SP.Raw(Step("old_regrip", RegripIfLost(R, n, tri, region_h=TRI_H, view_fn=bulb_view(n), state_fn=pinch_state(n),
                                                                **PINCH_KW), lane=R, after=SP.AUTO))] if E("LB_REGRIP", "1") == "1" else []) +
                          [SP.Raw(Step("old_up", PinchCarry(R, n, goal=bulb_pose_goal(n, (0.0, 0.0, F("LB_OUP", "0.035"))), T=0.6,
                                                        **{**LID_GRIP, **({"stiff_arm": F("LB_OSA", "0.6")} if E("LB_OSA", "0.6") else {}),
                                                           **({"F_floor_N": F("LB_OFF", "1")} if E("LB_OFF") else {})}),
                                      lane=R, after=SP.AUTO, **({"on_fail": Retry("old_regrip", max=2)} if E("LB_REGRIP", "1") == "1" else {}))),
                          SP.Raw(Step("old_over", PinchCarry(R, n, goal=spot_goal(n, OLD_SPOT, F("LB_OVZ", "0.05")), T=1.4,
                                                          **{**LID_GRIP, **({"stiff_arm": F("LB_OSA", "0.6")} if E("LB_OSA", "0.6") else {})}),
                                      lane=R, after=SP.AUTO)),
                          SP.Raw(Step("old_place", PinchCarry(R, n, goal=spot_goal(n, OLD_SPOT, 0.002), T=1.0, lower_to_contact=True,
                                                              **{**LID_GRIP, **PLACE_KW}), lane=R, after=SP.AUTO)),
                          SP.Raw(Step("old_settle", PinchHold(R, n, tri, grip_mode="depth"), lane=R, after=SP.AUTO,
                                      until=EV.held_for(EV.stationary(n, v=0.004, w=0.05), 0.25), timeout_s=1.2)),
                          SP.Raw(Step("old_release", PinchRelease(R, n, tri, **RELEASE_KW), lane=R, after=SP.AUTO))],
                    events=("E6",), physics=True)] + new_stages(tri)
    out = [s for s in out if s.name in STAGE + "S"]
    out.append(SP.Stage("H", [SP.Move("home", R, plan=home_plan)], events=("E11",)))
    return out


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        return SP.plan(stages(info, ctx))
