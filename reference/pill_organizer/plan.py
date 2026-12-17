"""pill_organizer (ADL-014) reference plan (2026-11-24).

Roles: the RIGHT hand wraps the bottle and keeps it from the uncapping to the recap; the LEFT hand pushes-and-turns the
cap (liquid_medicine's PalmPushTurn), opens / closes Wednesday's lid with the index fingertip (_lib/tipservo) and recaps.
Dev knobs: PO_* env (defaults = the reference configuration); PO_STAGE cuts the plan short.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "liquid_medicine"))
import numpy as np  # noqa: E402
from _lib import finehand as FH, press_turn as PT  # noqa: E402
from pushturn import PALM_LOC, PalmPushTurn, pre_knots  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import events as EV  # noqa: E402
from hoigenbench.skills.executor import Plan, Skip, Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, WrapGrasp  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch  # noqa: E402
from hoigenbench.skills.reach import Reach  # noqa: E402
from hoigenbench.skills.transport import Carry, Lift  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))
R_H, R_AZ = E("PO_RH", "0.066"), E("PO_RAZ", "0")       # wrap height on the bottle body, wrist azimuth
# plan-time scan: at (0.05, 0.10) the L upper arm is 1 mm from the chest over the whole stroke (161 N in
# sim); at (0.03, 0.06) it is 16-31 mm clear for palm headings 30-75 deg (HEAD = the middle, stroke 45)
WORK = (E("PO_WX", "0.03"), E("PO_WY", "0.06"))          # the bottle's work spot (uncap / recap)
HEAD = (E("PO_HX", "0.609"), E("PO_HY", "0.793"), 0.0)      # the L hand's distal direction on the cap
PT_DEF = dict(stiff=1.5, seek_deg=0.0, v_press=0.04, v_free=0.06, omega_deg_s=60.0, lift=0.01, T_back=0.3, T_dwell=0.12,
              T_up=0.18, T_unload=0.2, stroke_deg=70.0, max_strokes=22, timeout_s=40.0, unload_deg=0.0, F_set=18.0, F_max=24.0, F_light=4.0)
TRI_H, TRI_AZ = 0.008, E("PO_TAZ", "-105")
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
CAP_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5})
CAP_SPOT = (E("PO_CSX", "-0.22"), E("PO_CSY", "0.06"))


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _up():
    return np.eye(3)


def _hold_kw():
    return {"thumb_alpha": 0.3, "pull_in": {"mcp": -0.2, "curl": 0.35, "cmc": 0.3}, "brace_alpha": 0.6,
            "alpha_min": E("PO_HAMIN", "0.7"), "ratio": E("PO_HRATIO", "4.5"), "move_alpha": E("PO_HMOVE", "0.9"), "digit_floor_N": (E("PO_DFN", "6") or None)}


def _palm_q(side="L"):
    from _lib.palmpress import flat_q
    q = flat_q(side)
    q.update({f"{side}_thumb_cmc_abd": E("PO_TABD", "-0.15"), f"{side}_thumb_cmc_opp": E("PO_TOPP", "0.2")})
    return q


S_ARM = {}


class _PTU(PalmPushTurn):
    """The uncap remembers its arm posture at the end of a LOADED stroke (palm pressed, the CCW end). The recap's
    CW stroke starts from that heading: seeding its pre-knots there keeps the arm on the uncap's branch (clavicle up /
    forward), which reaches 62 deg of palm yaw; the branch the cap carry leaves stalls at 45 (shoulder_rot / wrist_dev)."""
    def step(self, ctx):
        st = super().step(ctx)
        if getattr(self, "phase", "") == "dwell":
            S_ARM["q"] = dict(self.qc)
        return st


def _pre_knots(top_dz, hq, stroke_deg, pl, cap="cap", direction=+1):
    """pushturn.pre_knots' way in (up from the lap right in front of the cap) runs the L fingers through the R
    hand at this work spot (127 N, the bottle tipped 12 deg). Here: up in front of the table edge well to the LEFT of the
    holding hand, palm 6 cm above its top, then across over the cap and down to the pre-stroke gap."""
    def knots(ctx):
        pt = PalmPushTurn("L", cap, top_dz, HEAD, None, stroke_deg=stroke_deg, hand_q=hq, palm_loc=pl, direction=direction)
        top, ax = pt._top(ctx)
        Rm = pt._R(-0.5 * pt.stroke)
        P = lambda p: Pose(np.asarray(p, float) - Rm @ pt.palm_loc, Rm)
        if direction < 0 and S_ARM.get("q") and E("PO_SEED", "1") > 0:
            ps = [P(top + ax * E("PO_PRE_UP", "0.06")), P(top + ax * 0.03)]
            sd = dict(S_ARM["q"])
            for j in ("shoulder_abd", "shoulder_flex", "shoulder_rot", "clav_elev", "elbow_flex"):   # elbow-out seed (chest clearance)
                if f"L_{j}" in sd:
                    sd[f"L_{j}"] = sd[f"L_{j}"] + math.radians(E(f"PO_SD_{j.upper()}", "0"))
            out = FH.chain(ctx, "L", ps, [pt.hand_q] * 2, FH.keep_outs(ctx, "L"), seed={**sd, **pt.hand_q})
            ctx.mark(skill="pre_knots", seeded=True, ik_mm=[round(1e3 * s.pos_err_m, 1) for _, s in out])
            return [q for q, _ in out]
        ps = [P([top[0] + E("PO_P0X", "-0.16"), E("PO_P0Y", "-0.13"), top[2] + 0.05]), P(top + [-0.03, -0.03, 0.06]),
              P(top + ax * 0.03)]
        out = FH.chain(ctx, "L", ps, [pt.hand_q] * 3, FH.keep_outs(ctx, "L"))
        ctx.mark(skill="pre_knots", ik_mm=[round(1e3 * s.pos_err_m, 1) for _, s in out])
        return [q for q, _ in out]
    return knots


POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
                   f"{s}_index_mcp_flex": 0.7, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}
DAY = 3                                                   # Wednesday
LID_R, LID_TAB = 0.040, 0.043                             # lid depth from the hinge line, tab's outer edge


def _lid_geo(ctx):
    """Index-finger geometry for the lid (plan-time scan: index MCP 0.7, finger 70 deg below the horizontal,
    heading -30 deg (from the left): IK <= 2 mm at the tab, the open arc and behind the open lid, upper arm 24-34 mm clear)."""
    from _lib import palmpress as PM
    hq = POINT("L")
    _, n_loc, _ = PM.heel_local(ctx, "L", hq)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist("L"); WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
    tip = WR.T @ (k.fingertips("L")[1] - Wp)
    f_loc = FH.unit(WR.T @ (np.asarray(k.fingertips("L")[1], float) - np.asarray(k.body_pose("LeftHandIndex3").p, float)))
    k.sync(ctx.obs["mj_qpos"])
    a, b = math.radians(E("PO_LPITCH", "70")), math.radians(E("PO_LYAW", "-30"))
    Rw = FH.frame(f_loc, _Rz(b) @ np.array([0, math.cos(a), -math.sin(a)]), n_loc, _Rz(b) @ np.array([0, -math.sin(a), -math.cos(a)]))
    o = ctx.scene.obj(f"organizer_lid{DAY}")                # frame on the hinge line; closed = the organizer's orientation
    org = ctx.scene.obj("organizer")
    hinge, oR = np.asarray(o.pos, float), np.asarray(org.R, float)
    return hq, tip - 0.007 * f_loc, Rw, (lambda y, z, x=0.0: hinge + oR @ np.array([x, y, z]))


def _lid_deg(c):
    return math.degrees(float(c.obs["extra"][f"organizer_lid{DAY}_q"]))


def lid_open(ctx, S):
    """L index fingertip under Wednesday's tab (3 mm overhang, 22 mm over the table), up, then along the lid's arc from
    the inside until it leans back past the vertical (hinge friction holds it)."""
    from _lib.tipservo import TipServo

    def wps(c):
        hq, tipc, Rw, P = _lid_geo(c)
        S.update(lid_hq=hq, lid_pt=tipc, lid_ko=FH.keep_outs(c, "L"))
        tz = float(c.scene.table_z)
        w = [{"p": np.array([-0.14, -0.10, tz + 0.14]), "R": Rw, "T": 0.9},
             {"p": P(-LID_TAB - 0.022, 0.012), "R": Rw, "T": 0.9, "servo": 1},
             {"p": P(-LID_TAB - 0.007, -0.010), "R": Rw, "T": 0.45, "servo": 2},
             {"p": P(-LID_TAB - 0.007, 0.012), "R": Rw, "T": 0.3}]
        for th in (30, 60, 90, E("PO_LEND", "112")):          # the pad's centre 8 mm inside the lid's underside, 35 mm from the hinge
            t = math.radians(th)
            w.append({"p": P(-0.035 * math.cos(t) - 0.008 * math.sin(t), 0.035 * math.sin(t) - 0.008 * math.cos(t)), "R": Rw, "T": 0.25})
        w.append({"p": P(-0.035, 0.085), "R": Rw, "T": 0.4})
        return w
    return [Step("L_lid_open", TipServo("L", wps, lambda c: S["lid_pt"], lambda c: S["lid_hq"], ko=lambda c: S["lid_ko"], name="lid_open"),
                 lane="L")], "L_lid_open"


def _done(name):
    return lambda c: c.blackboard.get("steps", {}).get(name) in ("done", "failed", "skipped")


class LevelHold(PT.HoldArm):
    """The holding arm keeps still but levels the bottle: the commanded wrist turns about the bottle's base by the
    measured tilt (rate k /s, capped), damped Jacobian steps of the commanded arm (as PalmPushTurn._drive). In a dev run under the
    18 N palm press the firm wrap let the bottle lean 5-7 deg into the holding palm, which then braked the cap (26 N)."""
    name = "level_hold"

    def __init__(self, side, obj, k=2.0, max_deg_s=8.0, dead_deg=0.5, **kw):
        super().__init__(side, hand=False, **kw)
        self.obj, self.k, self.w_max, self.dead = obj, k, math.radians(max_deg_s), dead_deg

    def start(self, ctx):
        from hoigenbench.skills.kin import ARM
        from hoigenbench.skills.reach import commanded
        super().start(ctx)
        self.names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.qc = commanded(ctx, self.names)

    def step(self, ctx):
        from hoigenbench.skills.kin import rotvec
        from hoigenbench.skills.reach import write
        from _lib.level import level_rotation
        st = super().step(ctx)
        o = ctx.scene.obj(self.obj)
        tilt, _ = level_rotation(np.asarray(o.R, float)[:, 2], [0, 0, 1.0])
        if tilt > self.dead:
            g = min(self.k * ctx.dt, self.w_max * ctx.dt / math.radians(tilt))
            _, dR = level_rotation(np.asarray(o.R, float)[:, 2], [0, 0, 1.0], gain=g)
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(self.qc); k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist(self.side)
            c = np.asarray(o.base, float)
            if getattr(self, "z0", None) is None:
                self.z0 = float(W.p[2])
            dp = c + dR @ (W.p - c) - W.p
            dp[2] = self.z0 - float(W.p[2])               # a dev run: turning about the base raised the hand 9 mm onto the cap's rim
            dq = k.jacobian_step(self.side, dp, rotvec(dR), joints=self.names)
            for n, v in dq.items():
                self.qc[n] += float(np.clip(v, -0.01, 0.01))
            write(ctx, self.qc)
        return st


class _IdxHold(Hold):
    """The bottle hand's index (Index2) lay on the cap shell's side (11-17 N) during the recap and braked it:
    the lugs rode on their tops. Once the cap is set on the neck (L_rc_release done) the hold lifts the index off the
    bottle top (0.5 s minimum jerk); the thumb and the other three fingers keep the bottle."""
    def step(self, ctx):
        st = super().step(ctx)
        if E("PO_RIX", "0") > 0 and _done("L_rc_release")(ctx):
            goal = {"R_index_mcp_flex": E("PO_RIX_MCP", "-0.3"), "R_index_curl": E("PO_RIX_CURL", "0.2")}
            if not hasattr(self, "_ix_t0"):
                self._ix_t0, self._ix_q0 = ctx.t, FH.commanded(ctx, list(goal))
            u = min(1.0, (ctx.t - self._ix_t0) / 0.5)
            u = u * u * u * (10 - 15 * u + 6 * u * u)
            FH.write(ctx, {n: self._ix_q0[n] + u * (goal[n] - self._ix_q0[n]) for n in goal})
        return st


def bottle_take(ctx):
    src = ctx.scene.obj("bottle")
    tz = float(ctx.scene.table_z)
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(R_H), obj=src, thumb="body", **({"tilt_deg": E("PO_TILT", "15")} if "PO_TILT" in os.environ else {}))
    # dev runs: the 24 g bottle topples at a 0.7 N fingertip graze and the library Reach's preshape (shape.at(0)) passes it
    # with ~0 mm (ring tip 0.8 N): the reach runs on the same shape held OPEN (PO_OPEN) to the end; WrapGrasp closes it
    class _Open:
        def __getattr__(self, k):
            return getattr(wrap, k)

        def at(self, a):
            return wrap.at(min(float(a), E("PO_OPEN", "-0.7")))
    return [
        Step("R_reach", Reach("R", goal=lambda c: wrap.wrist_for(c.scene.obj("bottle"), region=(R_H, R_AZ)), shape=_Open(),
                              size=E("PO_SIZE", "0.09"), obj="bottle", T=E("PO_RT", "2.0"), approach_v_max=0.12,
                              thumb_open_deg=E("PO_THO", "45"), blend=0.0, standoff=E("PO_SO", "0.09"),
                              via=(E("PO_VX", "0.28"), E("PO_VY", "-0.06"), tz + E("PO_VZ", "0.14"))), lane="R"),
        Step("R_grasp", WrapGrasp("R", "bottle", wrap, palm_first=bool(E("PO_PF", "0")), push_stop_mm=E("PO_PSM", "2"),
                                   grip=(E("PO_GRIP", "0.15") or None)), lane="R", after="R_reach"),
        Step("R_hold", _IdxHold("R", "bottle", wrap, mass_kg=E("PO_HMASS", "1.0"), lose_s=1e6, **_hold_kw()), lane="R_hand",
             after="R_grasp", until=_done("R_pour" if E("PO_REGRIP", "1") > 0 else "R_final_release")),
        Step("R_lift", Lift("R", "bottle", dz=0.03, T=0.6), lane="R", after="R_grasp"),
        Step("R_set", Carry("R", "bottle", goal=lambda c: Pose(np.array([WORK[0], WORK[1], tz + 0.003]), _up()),
                            T=1.4, free_yaw=True), lane="R", after="R_lift", overlap_s=0.2),
        Step("R_still", (LevelHold("R", "bottle", stiff=1.4, timeout_s=None, until=_done("L_cap_place")) if E("PO_LEVEL", "1") else
                         PT.HoldArm("R", stiff=1.4, hand=False, timeout_s=None, until=_done("L_cap_place"))),
             lane="R", after="R_set"),
    ], "R_set"


def _synced(cls):
    from _lib.drvsync import synced
    return lambda *a, **k: synced(cls(*a, **k))


def _handover_knots(tri):
    def knots(ctx):
        from _lib import jointtakeoff as JT
        G = tri.wrist_for(ctx.scene.obj("cap"), region=(TRI_H, TRI_AZ))
        hq = tri.at(0.0)
        out = FH.chain(ctx, "L", [Pose(np.asarray(G.p, float) + [0.0, 0.0, E("PO_HO_DZ", "0.035")], G.R)], [hq], FH.keep_outs(ctx, "L"))
        q1 = out[0][0]
        q0 = FH.commanded(ctx, list(q1))
        gaps = JT.path_gap(ctx, "L", q0, q1)
        ctx.mark(skill="handover", ik_mm=round(1e3 * out[0][1].pos_err_m, 1), gap_mm=round(1e3 * min(g for _, g in gaps), 1),
                 dq_deg={k: round(math.degrees(q1[k] - q0[k]), 1) for k in q1 if "clav" in k or "shoulder" in k or "elbow" in k})
        return [q1]
    return knots


def cap_off(ctx, after, when=None):
    top_dz = float(ctx.info["constants"]["objects"]["cap"]["cr"]["shell_top_z"])
    phi = float(ctx.info["constants"]["objects"]["cap"]["phi_eng"])
    # a dev run: the thread ran out at 385 deg (30 s) but `engaged` stayed 1 with the loose cap under the palm: 6 s of
    # idle strokes. Done = the thread's turn used up (within 6 deg) or disengaged.
    done = lambda c: (float(c.obs["extra"].get("cap_thread_engaged", 1.0)) < 0.5
                      or float(c.obs["extra"].get("cap_thread_angle", 0.0)) >= phi - math.radians(E("PO_DONE_DEG", "-999")))
    kw = dict(PT_DEF, **{k[3:]: float(v) for k, v in os.environ.items() if k.startswith("PT_")})
    cap = ctx.scene.obj("cap")
    tri = ctx.hands["L"].shape("tripod", radius=cap.radius_at(TRI_H), h=TRI_H)
    pl = PALM_LOC * np.array([-1.0, 1.0, 1.0]) + [E("PO_PLX", "0.010"), E("PO_PLY", "0.0"), 0.0]
    # plan-time probe: flat_q's thumb (cmc_abd 0.3) hangs 23-36 mm under the palm plane and lands on the holding hand; with
    # cmc_abd -0.3 it lies in the palm plane beside the index (-2..+3 mm)
    hq = _palm_q()
    pt = _PTU("L", "cap", top_dz, HEAD, done, reach=False, palm_loc=pl, hand_q=hq, **kw)
    kn = _pre_knots(top_dz, hq, kw.get("stroke_deg", 70.0), pl)
    cs = CAP_SPOT
    return [
        Step("L_pre", FH.JointPath("L", kn, 2.0), lane="L", after=after, when=when),
        Step("L_unscrew", pt, lane="L", after="L_pre", overlap_s=0.1),
        # the library Reach straight from the palm posture retracted the clavicle 10 / 14 deg in 0.07 s, 0.3 s into
        # the reach (Chest-LeftArm 109.5 N). Hand-over = one joint-space blend to the tripod pre-grasp posture above
        # the cap (plan-time chest gap logged), then a short synced Reach for the last centimetres.
        Step("L_handover", FH.JointPath("L", _handover_knots(tri), E("PO_HO_T", "0.6")), lane="L", after="L_unscrew"),
        Step("L_reach_cap", _synced(Reach)("L", goal=lambda c: tri.wrist_for(c.scene.obj("cap"), region=(TRI_H, TRI_AZ)), shape=tri,
                                           size=2 * cap.radius_at(TRI_H), obj="cap", T=E("PO_RC_T", "0.5")), lane="L", after="L_handover"),
        Step("L_pinch", TripodPinch("L", "cap", tri, **PINCH_KW), lane="L", after="L_reach_cap"),
        Step("L_cap_off", PinchCarry("L", "cap", goal=lambda c: Pose(np.asarray(c.scene.obj("cap").base, float) + [0, 0, 0.05], _up()),
                                     T=0.6, **CAP_GRIP), lane="L", after="L_pinch"),
        Step("L_cap_place", PinchCarry("L", "cap", goal=lambda c: Pose(np.array([cs[0], cs[1], c.scene.table_z + 0.002]), _up()),
                                       T=1.2, lower_to_contact=True, **CAP_GRIP), lane="L", after="L_cap_off", on_fail=Skip()),
        Step("L_cap_settle", PinchHold("L", "cap", tri, grip_mode="depth"), lane="L", after="L_cap_place",
             until=EV.held_for(EV.stationary("cap"), 0.3)),
        Step("L_cap_release", PinchRelease("L", "cap", tri), lane="L", after="L_cap_settle"),
    ], "L_cap_release"


# ---------------------------------------------------------------------------------------------------------------- pour
POUR_PSI, POUR_REL = E("PO_PSI", "180"), E("PO_PREL", "119")     # pour direction (deg, world), wrist azimuth - psi
POUR_MZ, POUR_LIP = E("PO_MZ", "0.07"), E("PO_LIPX", "0.004")    # mouth centre over the table; mouth short of the compartment centre
RAISE = ((0.0, 30.0, 60.0, 80.0, 90.0, 105.0), (0.0, 0.03, 0.05, 0.03, 0.015, 0.0))   # a dev run: the base grazed lid 6 at 60-70 deg (4 N)
TILTS = (0.0, 30.0, 60.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0)


def _pills_local(ctx):
    P = np.asarray(ctx.obs["particles"], float)
    o = ctx.scene.obj("bottle")
    loc = (P - np.asarray(o.pos, float)) @ np.asarray(o.R, float)
    return loc, np.hypot(loc[:, 0], loc[:, 1])


def pills_out(ctx, mouth_z):
    loc, r = _pills_local(ctx)
    return int(np.sum((loc[:, 2] > mouth_z) | (loc[:, 2] < -0.005) | (r > 0.03)))


class TiltFeed(FH.Skill):
    """Shake ONE tablet out. The holding arm follows joint knots solved at the start from the MEASURED grasp:
    lift, swing over the +x side of the open compartment while tilting about the mouth (RAISE keeps the base off the lids).
    Shake: rock back to `rock` (the tablets roll to the base), swing to a peak that grows by `dpeak` per attempt, wait: the
    leading tablet hops the 30-deg shoulder on its run-up, the rest jam there (stable to ~120 deg). The first peak that
    lets one through ends it (measured tilt = command + ~7 deg). Dead ends: a slow creep (the pile unjams at 126 deg
    and 3 leave in 0.3 s) and a flick back (the flick itself floats two more over the shoulder)."""
    name = "tilt_feed"

    def __init__(self, side, obj, comp, *, rock=E("PO_ROCK", "68"), peak0=E("PO_PEAK0", "94"), dpeak=E("PO_DPEAK", "4"), swing=E("PO_SWING", "45"),
                 rate=45.0, back=E("PO_BACK", "90"), acc=400.0, want=1, timeout_s=30.0):
        self.side, self.obj, self.comp = side, obj, comp
        self.rock, self.peak0, self.dpeak, self.swing, self.rate, self.back, self.acc, self.want = rock, peak0, dpeak, swing, rate, back, acc, want
        self.i = 0
        self.claims, self.timeout_s = (f"{side}_arm",), timeout_s

    def start(self, ctx):
        from hoigenbench.skills.kin import ARM
        from hoigenbench.skills.reach import commanded
        from _lib import posescore as PS
        k = ctx.kin
        o = ctx.scene.obj(self.obj)
        c = ctx.info["constants"]["objects"][self.obj]
        self.mz_loc = float(c["mouth_z"])
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
        W = k.wrist(self.side)
        b0, Rb0 = np.asarray(o.pos, float), np.asarray(o.R, float)
        pl, Rl = Rb0.T @ (np.asarray(W.p, float) - b0), Rb0.T @ np.asarray(W.R, float)
        z = np.array([0, 0, 1.0])
        psi = math.radians(POUR_PSI)
        u = np.array([math.cos(psi), math.sin(psi), 0.0])
        ax = np.cross(z, u)
        az = math.atan2(*(Rb0 @ pl)[[1, 0]])
        dyaw = (psi + math.radians(POUR_REL) - az + math.pi) % (2 * math.pi) - math.pi
        m0 = b0 + [0, 0, self.mz_loc + 0.05]
        tz = float(ctx.scene.table_z)
        mT = np.array([*(np.asarray(self.comp(ctx), float)[:2] - POUR_LIP * u[:2]), tz + POUR_MZ])
        poses = []
        for th in TILTS:
            w = min(th / 60.0, 1.0)
            Rb = FH.rot_about(ax, math.radians(th)) @ FH.rot_about(z, dyaw * w) @ Rb0
            m = m0 + w * (mT - m0) + z * (0.03 * math.sin(math.pi * w) + float(np.interp(th, RAISE[0], RAISE[1])))
            pb = m - Rb @ np.array([0, 0, self.mz_loc])
            poses.append(Pose(pb + Rb @ pl, Rb @ Rl))
        self.names = [f"{self.side}_{j}" for j in ARM]
        self.q0 = commanded(ctx, self.names)
        ko = FH.keep_outs(ctx, self.side)
        hand = PS._geoms(k, lambda b: b.startswith("RightHand" if self.side == "R" else "LeftHand"))
        org = PS._geoms(k, lambda b: b.startswith("organizer"))
        Q, errs, gaps, q = [], [], [], dict(self.q0)
        for P in poses:
            sol = FH.solve(ctx, self.side, P, None, ko, seed=q, iters=80, restarts=False)
            q = {n: float(sol.targets[n]) for n in self.names if n in sol.targets}
            Q.append([q.get(n, self.q0[n]) for n in self.names]); errs.append(round(1e3 * sol.pos_err_m, 1))
            gaps.append(round(1e3 * PS.gap(k, hand, org)[0]))
        k.sync(ctx.obs["mj_qpos"])
        self.Q = np.array([[self.q0[n] for n in self.names]] + Q)      # s = -1: the set-down pose; s = tilt deg from 0
        self.S = np.array([-50.0] + list(TILTS))
        self.s, self.v, self.ph, self.t0, self.t_ph = -50.0, 0.0, "go", ctx.t, ctx.t
        self.n0 = pills_out(ctx, self.mz_loc)
        ctx.mark(skill=self.name, event="start", ik_mm=errs, gap_mm=gaps, dyaw=round(math.degrees(dyaw), 1), mouth=np.round(mT, 3).tolist())

    def _to(self, ctx, goal, rate, acc=None):
        acc = acc or self.acc
        dv = acc * ctx.dt
        d = goal - self.s
        v_des = float(np.clip(math.copysign(math.sqrt(2 * self.acc * abs(d)), d), -rate, rate))   # brakes into the goal
        self.v += float(np.clip(v_des - self.v, -dv, dv))
        self.s += self.v * ctx.dt
        return abs(d) < 0.3 and abs(self.v) < 3.0

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        loc, r = _pills_local(ctx)
        out = pills_out(ctx, self.mz_loc) - self.n0
        neck = int(np.sum((loc[:, 2] > E("PO_NECKZ", "0.083")) & (loc[:, 2] <= self.mz_loc) & (r < 0.012)))
        ph = self.ph
        if ph == "go" and self._to(ctx, self.rock, self.rate):
            self.ph = "settle"
        elif ph == "settle":                                  # level-ish: the tablets roll back to the base
            self._to(ctx, self.rock, self.rate)
            if ctx.t - self.t_ph > E("PO_TSET", "0.4") and not neck:
                self.ph, self.i = "swing", self.i + 1
        elif ph == "swing":                                   # a swing to a peak that grows by attempt: the leading tablet hops the shoulder
            if self._to(ctx, min(self.peak0 + self.dpeak * (self.i - 1), TILTS[-1]), self.swing):
                self.ph = "peak"
        elif ph == "peak" and ctx.t - self.t_ph > E("PO_TPEAK", "0.45") and not neck:
            self.ph = "go"
        if self.ph in ("swing", "peak", "settle") and (out >= self.want or ctx.t - self.t0 > self.timeout_s - 6.0):
            self.ph = "back"
        if self.ph == "back":
            if self._to(ctx, 75.0, self.back) or self.s < 78.0:
                self.ph = "home"
        elif self.ph == "home" and self._to(ctx, -50.0, self.rate):
            ctx.mark(skill=self.name, event="done", out=out)
            return FH.Status.DONE
        if self.ph != ph:
            ctx.mark(skill=self.name, event=self.ph, tilt=round(self.s, 1), out=out, neck=neck, t=round(ctx.t, 2), i=self.i)
            self.t_ph = ctx.t
        if self.ph == "home" and self.s < 45.0:
            ctx.blackboard["pour_back"] = True
        write(ctx, dict(zip(self.names, [float(np.interp(self.s, self.S, self.Q[:, j])) for j in range(len(self.names))])))
        ctx.cmd.stiff(f"{self.side}_arm", 1.4)
        return FH.Status.RUNNING


def _comp(ctx):
    o = ctx.scene.obj("organizer")
    c = ctx.info["constants"]["objects"]["organizer"]["compartments"][DAY]["centre_local"]
    return np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.asarray(c, float)


def lid_close(ctx, S, when):
    """L index pad behind the open lid (it leans back past the vertical), then along the lid's arc on its OUTER face down
    to closed, a light press, and off (reachable at plan time)."""
    from _lib.tipservo import TipServo

    def wps(c):
        hq, tipc, Rw, P = _lid_geo(c)
        S.update(lid_hq=hq, lid_pt=tipc, lid_ko=FH.keep_outs(c, "L"))
        th0 = _lid_deg(c)
        r, off = E("PO_CR", "0.030"), E("PO_COFF", "0.011")
        arc = lambda th, o=off: P(-r * math.cos(math.radians(th)) + o * math.sin(math.radians(th)),
                                  r * math.sin(math.radians(th)) + o * math.cos(math.radians(th)))
        w = [{"p": P(0.045, 0.085), "R": Rw, "T": E("PO_CT0", "1.6")},
             {"p": arc(th0, off + 0.012), "R": Rw, "T": 0.6, "servo": 1}]
        for th in (90, 60, 30, 8):
            if th < th0 - 5:
                w.append({"p": arc(th), "R": Rw, "T": 0.3})
        w.append({"p": arc(0, E("PO_CPRESS", "0.004")), "R": Rw, "T": 0.3, "servo": 1})
        w.append({"p": P(-0.03, 0.06), "R": Rw, "T": 0.5})
        return w
    return [Step("L_wait_pour", PT.HoldArm("L", stiff=1.0, timeout_s=None, until=when), lane="L", after="L_cap_release"),
            Step("L_lid_close", TipServo("L", wps, lambda c: S["lid_pt"], lambda c: S["lid_hq"], ko=lambda c: S["lid_ko"], name="lid_close"),
                 lane="L", after="L_wait_pour")], "L_lid_close"


def pour(ctx, after):
    return [Step("R_pour", TiltFeed("R", "bottle", _comp), lane="R", after=after)], "R_pour"


# -------------------------------------------------------------------------------------------------------------- regrip
def regrip(ctx, after):
    """The bottle hand moves DOWN the bottle before the recap (the wrap for the pour sits at the shoulder: its
    index / palm web lie on the cap shell's side and brake it). With the bottle standing on the table the fingers
    open a little, the hand slides down PO_RG_DZ, closes again and holds: the whole hand then sits below the cap skirt."""
    src = ctx.scene.obj("bottle")
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(R_H), obj=src, thumb="body")
    q_open = wrap.at(E("PO_RG_OPEN", "-0.35"))

    S = {}

    class _Open(FH.HandTo):          # remembers the hold's commanded hand posture, then opens a little
        def start(self, c):
            S["q"] = FH.commanded(c, list(q_open))
            super().start(c)

    class _Close(FH.HandTo):         # back to the remembered posture (the hold's own squeeze), then Hold regulates again
        def start(self, c):
            self.q1 = dict(S["q"])
            super().start(c)

    def down(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        w = k.wrist("R")
        # a dev run: with the table keep-out the 10 mm came out as 2.5 mm (ik 7.5 mm): the hand's ulnar side may come down to
        # the table top here (a person rests the hand on the table to steady a vial)
        out = FH.chain(c, "R", [Pose(np.asarray(w.p, float) + [0.0, 0.0, -E("PO_RG_DZ", "0.010")], w.R)], [q_open],
                       FH.keep_outs(c, "R", table=False))
        c.mark(skill="r_regrip", ik_mm=round(1e3 * out[0][1].pos_err_m, 1))
        return [out[0][0]]
    return [
        Step("R_rg_open", _Open("R", q_open, T=E("PO_RG_TO", "0.4")), lane="R", after=after),
        Step("R_rg_down", FH.JointPath("R", down, E("PO_RG_TD", "0.5"), hold_s=0.0), lane="R", after="R_rg_open"),
        Step("R_rg_grasp", _Close("R", q_open, T=E("PO_RG_TC", "0.4")), lane="R", after="R_rg_down"),
        Step("R_hold2", Hold("R", "bottle", wrap, mass_kg=E("PO_HMASS", "1.0"), lose_s=1e6, **_hold_kw()), lane="R_hand",
             after="R_rg_grasp", until=(EV.held_for(_press_on, 0.2) if BT else _done("R_final_release"))),
    ], "R_rg_grasp"


# --------------------------------------------------------------------------------------------------------------- recap
def recap(ctx, after):
    """The cap back on: tripod pick from CAP_SPOT (the uncap's hand-over), carried over the mouth and set on the
    thread start, let go, then the uncap's palm push-and-turn with the sense reversed (CW) until seated."""
    top_dz = float(ctx.info["constants"]["objects"]["cap"]["cr"]["shell_top_z"])
    h_free = float(ctx.info["constants"]["objects"]["cap"]["h_free"])
    seat_deg = E("PO_SEAT_DEG", "3")
    done = lambda c: (float(c.obs["extra"].get("cap_thread_engaged", 0.0)) > 0.5
                      and float(c.obs["extra"].get("cap_thread_angle", 9.0)) <= math.radians(seat_deg))
    kw = dict(PT_DEF, **{k[3:]: float(v) for k, v in os.environ.items() if k.startswith("PT_")})
    kw.update({k[3:]: float(v) for k, v in os.environ.items() if k.startswith("RS_")})
    cap = ctx.scene.obj("cap")
    tri = ctx.hands["L"].shape("tripod", radius=cap.radius_at(TRI_H), h=TRI_H)
    pl = PALM_LOC * np.array([-1.0, 1.0, 1.0]) + [E("PO_PLX", "0.010"), E("PO_PLY", "0.0"), 0.0]
    hq = _palm_q()
    if E("PO_PHASED", "1") > 0:
        from _lib import recap as RC
        kw["omega_deg_s"] = E("RS_omega_deg_s", "120")      # drive at 120 deg/s once the lugs are in
        kw.update({k[3:]: float(v) for k, v in os.environ.items() if k.startswith("RC_")})
        pt = RC.phased(PalmPushTurn)("L", "cap", top_dz, HEAD, done, direction=-1, reach=False, palm_loc=pl, hand_q=hq, **kw)
    else:
        pt = PalmPushTurn("L", "cap", top_dz, HEAD, done, direction=-1, reach=False, palm_loc=pl, hand_q=hq, **kw)
    kn = _pre_knots(top_dz, hq, kw.get("stroke_deg", 70.0), pl, direction=-1)

    def over(c, up):
        b = c.scene.obj("bottle")
        ax = np.asarray(b.axis, float); ax = ax / np.linalg.norm(ax)
        return Pose(np.asarray(b.base, float) + ax * (h_free + up), _up())
    st_ = [
        Step("L_rc_to", FH.JointPath("L", _handover_knots(tri), E("PO_RC_TO_T", "1.0")), lane="L", after=after),
        Step("L_rc_reach", _synced(Reach)("L", goal=lambda c: tri.wrist_for(c.scene.obj("cap"), region=(TRI_H, TRI_AZ)), shape=tri,
                                          size=2 * cap.radius_at(TRI_H), obj="cap", T=E("PO_RC_T", "0.5")), lane="L", after="L_rc_to"),
        Step("L_rc_pinch", TripodPinch("L", "cap", tri, **PINCH_KW), lane="L", after="L_rc_reach"),
        Step("L_rc_up", PinchCarry("L", "cap", goal=lambda c: Pose(np.asarray(c.scene.obj("cap").base, float) + [0, 0, 0.05], _up()),
                                   T=0.6, **CAP_GRIP), lane="L", after="L_rc_pinch"),
        Step("L_rc_over", PinchCarry("L", "cap", goal=lambda c: over(c, E("PO_RC_UP", "0.03")), T=E("PO_RC_OT", "1.4"), **CAP_GRIP),
             lane="L", after="L_rc_up"),
        Step("L_rc_set", PinchCarry("L", "cap", goal=lambda c: over(c, 0.0), T=E("PO_RC_ST", "0.8"), lower_to_contact=True, **CAP_GRIP),
             lane="L", after="L_rc_over", on_fail=Skip()),
        Step("L_rc_settle", PinchHold("L", "cap", tri, grip_mode="depth"), lane="L", after="L_rc_set",
             until=EV.held_for(EV.stationary("cap"), 0.3)),
        Step("L_rc_release", PinchRelease("L", "cap", tri), lane="L", after="L_rc_settle"),
        Step("L_rc_pre", FH.JointPath("L", kn, 1.5), lane="L", after="L_rc_release"),
        Step("L_screw", pt, lane="L", after="L_rc_pre", overlap_s=0.1),
    ]
    if BT:
        return recap_bt(ctx, after, st_)
    return st_, "L_screw"


# ------------------------------------------------------------------------------------- turn the bottle, not the cap
BT = E("PO_BT", "1") > 0                                   # L palm presses the cap still, R turns the bottle
CAP_DEPRESSED = E("PO_BT_DEP", "0.0009")                   # shell depression that tells R the press is on (lug gap 1 mm)


def _seated_fn(seat_deg):
    return lambda c: (float(c.obs["extra"].get("cap_thread_engaged", 0.0)) > 0.5
                      and float(c.obs["extra"].get("cap_thread_angle", 9.0)) <= math.radians(seat_deg))


def _press_on(c):
    return float(c.obs["extra"].get("cap_push", 0.0)) >= CAP_DEPRESSED


def _press_knots(top_dz, hq, pl):
    """Over the cap and down to a small gap above it: palm flat, distal direction HEAD turned by PO_BT_YAW (no stroke)."""
    def knots(c):
        pt = PalmPushTurn("L", "cap", top_dz, HEAD, None, stroke_deg=0.0, hand_q=hq, palm_loc=pl, direction=-1)
        top, ax = pt._top(c)
        Rm = pt._R(math.radians(E("PO_BT_YAW", "0")))
        P = lambda p: Pose(np.asarray(p, float) - Rm @ pt.palm_loc, Rm)
        ps = [P(top + ax * E("PO_BT_UP", "0.05")), P(top + ax * E("PO_BT_GAP", "0.012"))]
        out = FH.chain(c, "L", ps, [hq] * 2, FH.keep_outs(c, "L"))
        c.mark(skill="bt_pre", ik_mm=[round(1e3 * s.pos_err_m, 1) for _, s in out])
        return [q for q, _ in out]
    return knots


def recap_bt(ctx, after, steps):
    """The L palm only PRESSES the set cap (axial push over the lug spring, no twist) and holds the shell still
    by friction; the R hand turns the bottle under it (bottle_turn below). Replaces the earlier L_rc_pre / L_screw."""
    from _lib.palmpress import PalmPress
    top_dz = float(ctx.info["constants"]["objects"]["cap"]["cr"]["shell_top_z"])
    pl = PALM_LOC * np.array([-1.0, 1.0, 1.0]) + [E("PO_PLX", "0.010"), E("PO_PLY", "0.0"), 0.0]
    hq = _palm_q()
    done = EV.held_for(_seated_fn(E("PO_SEAT_DEG", "3")), E("PO_BT_HOLD", "0.4"))
    point = lambda c: np.asarray(c.scene.obj("cap").pos, float) + np.asarray(c.scene.obj("cap").R, float)[:, 2] * top_dz
    pr = PalmPress("L", point, ("cap",), done, hand_q=hq, heel=pl, F_touch=1.0, F_set=E("PO_BT_FSET", "16"),
                   F_max=E("PO_BT_FMAX", "20"), v_free=0.03, v_press=0.02, seek_max=0.06, hold_s=0.15, retract=0.03,
                   retract_T=0.6, timeout_s=E("PO_BT_TO", "50"))
    steps = [s for s in steps if s.name not in ("L_rc_pre", "L_screw")]
    steps += [Step("L_bt_pre", FH.JointPath("L", _press_knots(top_dz, hq, pl), E("PO_BT_PRE_T", "1.2")), lane="L",
                   after="L_rc_release"),
              Step("L_bt_press", pr, lane="L", after="L_bt_pre")]
    return steps, "L_bt_press"


def bottle_turn(ctx, after, lastL):
    """R turns the standing bottle CCW (seen from above; = the cap's CW turn relative to it) about its axis in
    strokes with re-grips (_lib/ratchet.py RatchetTurn: obj = bottle, counter = cap held by the L palm), until seated."""
    from _lib.ratchet import RatchetTurn
    src = ctx.scene.obj("bottle")
    wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(R_H), obj=src, thumb="body")
    q_open = dict(wrap.at(E("PO_BT_OPEN", "-1.0")))
    if E("PO_BT_THO", "1") > 0:      # a dev run: the thumb's proximal link stayed wedged on the bottle (22.7 N) at the release
        q_open.update({"R_thumb_cmc_flex": q_open.get("R_thumb_cmc_flex", 0.0) - E("PO_BT_THF", "0.85"), "R_thumb_mcp_flex": 0.0,
                       "R_thumb_ip_flex": 0.0, "R_thumb_cmc_abd": E("PO_BT_THAB", "0.75")})
    names = list(q_open)
    seated = _seated_fn(E("PO_SEAT_DEG", "3"))
    S = {}

    class _BTurn(RatchetTurn):
        def start(self, c):
            S["hc"] = dict(FH.commanded(c, names))
            super().start(c)

        def step(self, c):
            if seated(c):
                self.target = -1e9
            return super().step(c)

    def axis(c):
        b = c.scene.obj("bottle")
        d = np.asarray(b.axis, float)
        return np.asarray(b.base, float), d / np.linalg.norm(d)
    rt = _BTurn("R", "bottle", "cap", axis, lambda c: S["hc"], q_open, sense=+1, target_deg=1e6,
                stroke_deg=E("PO_BT_STROKE", "50"), n_knots=int(E("PO_BT_NK", "11")), stroke_T=E("PO_BT_ST", "0.5"), close_T=E("PO_BT_CT", "0.15"), open_T=E("PO_BT_OT", "0.15"),
                return_T=E("PO_BT_RT", "0.45"), retreat_m=E("PO_BT_RET", "0.025"), F_grip=E("PO_BT_FG", "1.0"),
                F_free=0.3, ko_fn=lambda c: FH.keep_outs(c, "R", table=E("PO_BT_KOT", "0") > 0, other_arm=E("PO_BT_KOA", "0") > 0), effort=E("PO_BT_EFF", "1.0"), max_strokes=24, timeout_s=E("PO_BT_TO", "50"),
                name="r_bottle_turn")
    return [Step("R_bt_turn", rt, lane="R", after=after),
            Step("R_hold3", Hold("R", "bottle", wrap, mass_kg=E("PO_HMASS", "1.0"), lose_s=1e6, **_hold_kw()), lane="R_hand",
                 after="R_bt_turn", until=_done("R_final_release")),
            Step("R_wait_lid", PT.HoldArm("R", stiff=1.2, hand=False, timeout_s=None, until=_done(lastL)), lane="R",
                 after="R_bt_turn")], "R_wait_lid"


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        stage = int(E("PO_STAGE", "9"))
        if os.environ.get("PO_PROBE"):
            sys.path.insert(0, os.environ["PO_PROBE"]); import probe
            probe.run(info, ctx)
        S = {}
        st, last = bottle_take(ctx)
        s, lastL = lid_open(ctx, S)
        st += s
        if stage >= 2:
            s, last = cap_off(ctx, lastL, when=_done(last))
            st += s
        if stage >= 3:
            s, last = pour(ctx, "L_cap_place")
            st += s
        if stage >= 4:
            s, lastL = lid_close(ctx, S, lambda c: bool(c.blackboard.get("pour_back")))
            st += s
            if E("PO_RECAP", "1") > 0:
                s, lastL = recap(ctx, lastL)
                st += s
            rwait = "R_pour"
            if E("PO_REGRIP", "1") > 0:
                s, rwait = regrip(ctx, "R_pour")
                st += s
            if BT and E("PO_RECAP", "1") > 0:
                st.append(Step("R_wait_bt", PT.HoldArm("R", stiff=1.2, hand=False, timeout_s=None,
                                                       until=EV.held_for(_press_on, 0.3)), lane="R", after=rwait))
                s, last = bottle_turn(ctx, "R_wait_bt", lastL)
                st += s
            else:
                st.append(Step("R_wait_lid", PT.HoldArm("R", stiff=1.2, hand=False, timeout_s=None, until=_done(lastL)), lane="R", after=rwait))
                last = "R_wait_lid"
        st.append(Step("R_final_release", PT.HoldArm("R", stiff=1.0, hand=False, T=0.3), lane="flags", after=last))
        if stage >= 5:
            from _lib import jointhome as JH
            from _lib.drvsync import synced
            from hoigenbench.skills.grasp import Release
            src = ctx.scene.obj("bottle")
            wrap = ctx.hands["R"].shape("wrap", radius=src.radius_at(R_H), obj=src, thumb="body")
            def q_open(c):
                # a dev run: the library Release left the bottle wedged between the thumb's proximal link and the palm (11.7 / 15 N)
                # and carried it off: open the thumb wide first, then back off the palm's face
                q = dict(wrap.at(-1.0))
                q.update({"R_thumb_cmc_flex": q.get("R_thumb_cmc_flex", 0.0) - E("PO_RTHF", "0.85"), "R_thumb_mcp_flex": 0.0, "R_thumb_ip_flex": 0.0,
                          "R_thumb_cmc_abd": E("PO_RTHAB", "1.05")})
                # plan-time FK on a dev-run posture: with abd 0.85 the thumb tip sat 20 mm from the bottle's axis plane
                # (hooked behind it: r 23.7); abd 1.05 + flex 0.2 puts every thumb segment >= 48 mm from the axis, and
                # MCP -0.3 takes the little fingertip from 28 to 40 mm on the other side
                q.update({f"R_{f}_mcp_flex": E("PO_RMCP", "-0.3") for f in ("index", "middle", "ring", "little")})
                return q
            # a dev run: retreat="palm" was (59, 31, 23) mm: +y, INTO the bottle for the thumb that lies behind it on the -y
            # side, and the home's lift began at 60 % of it: Thumb2 hooked the bottle (11.7 N) and tipped it over.
            # Now: 8 cm straight back along world +x (the thumb lies along the -y side, the fingers along +y: both slide off), the home starts after it.
            # a dev run: JointHome relaxes the hand to rest DURING its retreat (hand_T from t = 0): the ring / little fingers
            # curled back in behind the bottle and carried it off. The back-off is its own joint-space step with the hand
            # held open; the home (no retreat of its own) starts once the hand is 8 cm clear.
            def back_knots(c):
                k = c.kin
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
                w = k.wrist("R")
                dv = E("PO_RBACK", "0.08") * np.array([1.0, E("PO_RDY", "-0.15"), 0.0]) / math.hypot(1.0, E("PO_RDY", "-0.15"))
                out = FH.chain(c, "R", [Pose(np.asarray(w.p, float) + dv, w.R)], [q_open(None)], FH.keep_outs(c, "R"))
                c.mark(skill="r_back", ik_mm=round(1e3 * out[0][1].pos_err_m, 1))
                return [out[0][0]]
            st += [Step("R_release", FH.HandTo("R", q_open(None), T=0.7), lane="R", after="R_final_release"),
                   Step("R_back", FH.JointPath("R", back_knots, E("PO_RBACK_T", "0.7"), hold_s=0.0), lane="R", after="R_release"),
                   Step("R_home", JH.JointHome("R", gate="R_back", retreat=None,
                                               scene=("bottle",)), lane="R", after="R_release"),
                   Step("L_home", JH.JointHome("L", scene=("organizer", "cap")), lane="L", after=lastL)]
        return Plan(*st)
