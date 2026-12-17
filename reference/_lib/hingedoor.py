"""hingedoor: open a hinged appliance / cabinet door by its bar handle while standing, swing it wide, close it.
Opt-in, plan-local. Reads only info constants / obs / ctx.kin: no simulator state, no glue.

    from _lib import hingedoor as HD
    HD.configure(door="fridge_door", leaf="fridge_door_leaf", cab="fridge", q_pull_deg=26)   # BEFORE HD.setup
    steps, last = HD.open_steps(ctx, side="R", q_wide_deg=50, s=0.60, z=1.13)   # bar pull, then inner-face push to q_wide
    steps2, last2 = HD.close_steps(ctx, after=last)                              # flat pads on the outer face, to 0

Pieces:
- Door / BarGrip / WrapPull / DoorClose / JointHome: the bar pull (gasket breakaway with an anticipatory lean, grip rolled
  with the door, thumb-first release, hand home along door-frame waypoints) and the palm push shut, ported UNCHANGED from the
  milk_to_fridge dev plan with its tuned knobs frozen in _TUNED
  (os.environ still overrides). Hinge pivot / axis, bar radius / length and the handle pose come from the object's constants
  (joint.pivot_world, handle, obs pose); the door must log obs extra <door>_q. Right hand only (the wrap shape is "R").
- push_steps: after the pull (door past its self-close zone), flat pads on the INNER face at radius s / height z, pushed along
  the arc to q_wide with drawer_door.LeafPush (force-regulated, rides the leaf).
"""
from __future__ import annotations

import os as _os
_TUNED = {'HM_AZ': '-30', 'HM_CATCH': '1', 'HM_LB': '0.008', 'HM_QEND': '26', 'HM_TBOX': '2', 'HM_TILT': '40', 'HM_WCN': '-0.15', 'HM_WCS': '0.90', 'HM_WCZ': '1.02', 'HM_WDN': '0.10', 'HM_WDS': '0.88', 'HM_WDZ': '1.10', 'HM_WEN': '-0.02', 'HM_WES': '0.93', 'HM_WEZ': '1.08', 'HM_WON': '0.10', 'HM_WOS': '-0.01', 'HU_MEAS': '1', 'HU_PDELAY': '0.3', 'HU_REL': '1', 'HU_SIMPLE': '1', 'HU_WP2': '0.0,0.16,-0.14', 'S36_TRUNK': '0', 'S57_MLK': '1', 'S57_NOMG': '1'}
ENV = dict(_TUNED)
ENV.update(_os.environ)
import math
import os
from types import SimpleNamespace

import numpy as np

from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills import button as B
from hoigenbench.skills import motion as M
from hoigenbench.skills import standing as SS
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.hinge import ContactGuard
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, blend, body_keep_outs, commanded, write

DOOR, LEAF, CAB = "fridge_door", "fridge_door_leaf", "fridge"
TRUNK_J = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot", "Chest_flex", "Chest_lat", "Chest_rot")
STAGE = int(ENV.get("S36_STAGE", "9"))      # DEV knob (unused)

# ---- door bar grip (right hand): the hand layer's wrap for the 25 mm bar ----
BAR_H = float(ENV.get("S36_BARH", "0.15"))  # m: palm contact this far up the bar from its root (bar 0.95-1.25 m: its middle, 1.10 m)
TILT = float(ENV.get("HM_TILT", "40"))  # plan-time probe: tilt 40 / az -30 + trunk solves q 15-28                # deg: fingers below horizontal (standing.tilt_pose)
AZ = float(ENV.get("HM_AZ", "-30"))                 # deg (world, the wrap's palm-contact azimuth about the bar), held FIXED while the door turns:
                           # plan-time probe (v4, clavicle cost, door-leaf keep-out 4 mm): tilt 20 / az -60 solves
                           # 0.1-0.2 mm at q 0-30 deg (4.3 at 35), fingers 18-26 mm off the leaf; a door-rigid grip
                           # (az + q) leaves the reach after 10-20 deg (fingers into the leaf / upper arm into the trunk)
STANDOFF = 0.012           # m: the grip pose backed off along the approach (an earlier plan's value for the same shape)
A_APP, A_GRIP = 0.0, 1.20  # wrap aperture approaching / held
THUMB_OUT = 0.60           # rad: thumb CMC abduction added while the fingers pass behind the bar
VIA_D = 0.07               # m: the reach ends this far back along the approach (palm normal); then straight in
T_RREACH = 1.3             # s
T_IN = 0.8                 # s
T_CLOSE = 0.45             # s
GRIP_EFFORT = 0.25         # chosen: grip channel effort while pulling (0.15 gave 20-30 N; the seal needs ~50-60 N)
RATE = float(ENV.get("HM_RATE", "30"))                # deg/s: cap of the reference's speed (the coast rule below lets go well before)
T_ACC = 0.6                # s: minimum-jerk ramp to RATE
LEAD0, LEAD1, T_LEAD = 2.0, float(ENV.get("HM_LEAD1", "7")), 1.5   # deg: the reference's lead over the measured door while the seal holds grows
                           # LEAD0 -> LEAD1 over T_LEAD (the arm's pull ramps up to the breakaway, ~50-60 N)
LEAD_RUN = float(ENV.get("S36_LRUN", "6"))             # deg: lead once the door has moved > 2 deg
Q_CMD_MAX = float(ENV.get("HM_QEND", "27"))           # deg: the reference never goes past this (past ~11 deg the hand at the bar is level
                           # with the chest and the upper arm meets it, so the door is swung, not carried, to E1)
Q_TARGET = 32.0            # deg: let go once the predicted coast (cam, friction, damping, leaf inertia from the
                           # constants) ends here (E1 >= 25 deg; the bin reach is A at 25-30 deg, B at 40)
Q_REL_MIN, Q_REL = 5.0, float(ENV.get("S36_QREL", "99"))   # deg: the let-go comes no earlier / no later than this
F_CAP, F_HARD = 75.0, 110.0  # N: NetGuard on the hand's net force along the arc (C4 full <= 72 N; seal ~50-60 N)
T_LETGO = float(ENV.get("HM_TLETGO", "0.8"))             # s
BACK = 0.10                # m: the let-go moves the hand this far toward the hinge and the person (out of the bar's path)
RIDE = 6.0                 # deg: while the fingers open the hand rides on with the bar at most this far
T_UNLOAD = float(ENV.get("HM_TUNL", "0.3"))            # s: before the fingers open, the reference sits on the measured door (no lead: the pull
                           # fades, so the body is not released from a 30-40 N pull at once)
TRUNK_LIM = {"flex": float(ENV.get("S36_TFLEX", "3")), "rot": float(ENV.get("HM_TROT", "25")), "lat": 3.0}   # deg: the pull may turn
                           # the chest toward the door (unbounded, the trunk leaned back and the stance was lost)
CARRY = ENV.get("HM_CARRY", "1") == "1"   # carry the door to Q_CMD_MAX (no fling)
BAL = ENV.get("HM_BAL", "1") == "1"        # balance-aware pull (WrapPull.balance)
LEAN_BACK = float(ENV.get("HM_LB", "0.015"))   # m: APA lean back before the pull
LEAN_CAP = 0.045           # m: the catch lean never exceeds this
CATCH = ENV.get("HM_CATCH", "1") == "1"
CATCH_K = float(ENV.get("HM_CATCHK", "1.0"))   # share of the COM's offset from the reference taken into the lean
T_DECAY = float(ENV.get("HM_TDECAY", "1.6"))   # s
ML_K = float(ENV.get("S57_MLK", "0"))   # share of the sideways COM offset taken into a sideways lean at the breakaway
ML_DECAY = float(ENV.get("S57_MLDECAY", "1.6"))
T_OPEN = 0.3               # s: release: fingers open with the wrist still
T_OUT = 0.6                # s: then back off along the approach (reverse of "in")
TRUNK_LATE = ENV.get("HM_TLATE", "0") == "1"   # the trunk joins the per-tick IK only after the breakaway
CLR_E, CLR_N, T_CLR = float(ENV.get("HM_CLRE", "0.15")), 0.04, 0.6   # m, m, s: after the back-off
                           # the hand moves past the free edge (and off the outer face) before the joint-space home
T_HOME = 1.6               # s
# ---- release path round the free edge + absolute trunk box ----
PATH = ENV.get("HM_PATH", "1") == "1"     # the hand's way home: Cartesian waypoints in the door frame
T_PATH = float(ENV.get("HM_TPATH", "2.4"))  # s: whole path, one minimum-jerk time scaling over its arc length
# wrist waypoints (s along the leaf from the hinge, n out of the outer face, z) after the start (the grip):
# back off while the fingers open, down beside the outer face (the arm hangs), past the free edge, across the leaf's
# plane beyond the edge, then the start wrist (rest)
WP_OUT = (float(ENV.get("HM_WOS", "0.02")), float(ENV.get("HM_WON", "0.06")), float(ENV.get("HM_WOZ", "0.0")))          # ds, dn, dz from the grip
WP_DOWN = (float(ENV.get("HM_WDS", "0.76")), float(ENV.get("HM_WDN", "0.13")), float(ENV.get("HM_WDZ", "0.98")))
WP_EDGE = (float(ENV.get("HM_WES", "0.86")), float(ENV.get("HM_WEN", "0.08")), float(ENV.get("HM_WEZ", "0.95")))
WP_CROSS = (float(ENV.get("HM_WCS", "0.83")), float(ENV.get("HM_WCN", "-0.06")), float(ENV.get("HM_WCZ", "0.92")))
HB0, HB1 = float(ENV.get("HM_HB0", "0.12")), float(ENV.get("HM_HB1", "0.45"))   # path share: hand -> rest shape
ROT_K = float(ENV.get("HM_ROTK", "2.0"))   # the hand's turn to the rest orientation ends at path share 1 / ROT_K
PATH_NOUPPER = ENV.get("HM_NOUPPER", "0") == "1"   # drop the upper-arm vs chest keep-out on the way home
PATH_QNOM = ENV.get("HM_QNOM", "0") == "1"         # pull the per-tick IK toward the start arm posture on the way home
U_TRUNK = float(ENV.get("HM_UTRUNK", "0.55"))   # path share after which the trunk box shrinks to the start posture
TBOX_MODE = ENV.get("HM_TBOX", "2")      # 0 off, 1 box from the start, 2 box only from the release (from where the trunk is)
TBOX = TBOX_MODE != "0"   # absolute trunk box for the per-tick IK (the relative trunk_limit_deg creeps)
TB_ROT = float(ENV.get("HM_TBROT", "12"))   # deg per segment toward the door (right, -)
TB_LAT, TB_FLEX = float(ENV.get("HM_TBLAT", "3")), float(ENV.get("HM_TBFLEX", "3"))
T_REST = 1.5               # s
HU_REL = ENV.get("HU_REL", "0") == "1"      # thumb-first release (thumb off the bar's front during the unload)
HU_ZL = ENV.get("HU_ZL", "0") == "1"        # at the unload the reference moves onto the measured door (+ HU_ZLEAD)
HU_ZLEAD = float(ENV.get("HU_ZLEAD", "0.5"))
HU_MEAS = ENV.get("HU_MEAS", "0") == "1"    # at the unload the wrist reference = the MEASURED wrist (no spring on the bar)
HU_WP2 = tuple(float(x) for x in ENV["HU_WP2"].split(",")) if ENV.get("HU_WP2") else None   # extra (ds, dn, dz) after WP_OUT
HU_SIMPLE = ENV.get("HU_SIMPLE", "0") == "1"
HU_PDELAY = float(ENV.get("HU_PDELAY", "0"))  # s: the path waits this long after the fingers start to open
# ---- (opt-in): the hand complies with the hinge. The wrist reference gives way ALONG THE LEAF (hinge <-> bar) to where
# the bar actually holds the hand, so the arm's servo does not press the door into / out of its hinge (a force the hinge
# reacts and the body takes sideways: 31-38 N measured = 56-70 mm of the 100 mm lateral stance budget). Tangential lead kept.
RADIAL_FREE = ENV.get("H9S_RFREE", "0") == "1"
RF_TAU = float(ENV.get("H9S_RFTAU", "0.12"))   # s: time constant of the give
RF_MAX = float(ENV.get("H9S_RFMAX", "0.04"))   # m: the give never exceeds this
LOAD_LEAN_K = float(ENV.get("H9S_LLK", "0"))   # (opt-in, 0 = off): share of the hand load's sideways COP shift (obs extra
                           # stance_ext_shift, the body's own load sense) leaned AGAINST with the hips (a person props against a
                           # sideways handle load); low-passed LOAD_LEAN_TAU, capped LOAD_LEAN_MAX
LOAD_LEAN_TAU, LOAD_LEAN_MAX = float(ENV.get("H9S_LLTAU", "0.25")), 0.04
CARRY_DWELL, CARRY_Q1 = float(ENV.get("H9T_DWELL", "0")), float(ENV.get("H9T_Q1", "12"))   # (opt-in, 0 = off) s, deg: two-stage carry:
                           # to CARRY_Q1, hold the bar still CARRY_DWELL s (the breakaway sway dies out), then on to Q_CMD_MAX
CARRY_LEAN_T0 = 1.6         # s after the breakaway: the CARRY_LEAN ramp (1.5 s) starts here
CARRY_LEAN = float(ENV.get("H9T_CLEAN", "0"))   # (opt-in, 0 = off) m: after the breakaway the catch lean settles to this forward
                           # lean (not 0) and holds it to the release: a wide pull (> 30 deg) leaves the COM ~20 mm behind its reference

COM_TRIM_K = float(ENV.get("H9U_CTK", "0"))    # (opt-in, 0 = off) 1/s: after the breakaway the fore-aft lean (ankles, the body's own
                           # posture) integrates the measured COM's offset from where it stood before the pull (the arm + turned trunk
                           # reaching back with a wide door carry the COM 20-25 mm back: the fore-aft analogue of LOAD_LEAN_K)
COM_TRIM_T0, COM_TRIM_MAX, COM_TRIM_BACK, COM_TRIM_FWD = 0.8, 0.045, 0.0, 0.0   # s after the breakaway; m caps (forward, back); m: hold the COM this far ahead of its start


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def obj_pose(ctx, name):
    i = ctx.info["object_names"].index(name)
    return np.asarray(ctx.obs["obj_pos"][i], float), quat_R(ctx.obs["obj_quat"][i])


def door_q(ctx):
    """Door angle (rad) as the task logs it (obs extra fridge_door_q, + = open)."""
    return float(ctx.obs["extra"].get(f"{DOOR}_q", 0.0))


class Door:
    """The door from the constants: hinge pivot / axis, the bar root at q = 0 (first obs) and maps of door-fixed points."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][DOOR]
        self.c = c
        self.piv = np.asarray(c["joint"]["pivot_world"], float)
        self.q0 = door_q(ctx)
        p, R = obj_pose(ctx, DOOR)
        Rb = Rz(-self.q0)
        self.p0 = self.piv + Rb @ (p - self.piv)             # bar root at q = 0
        self.up = unit(R[:, 2])

    def at(self, p0, q):
        """World point of the door-fixed point p0 (given at q = 0) with the door at q (rad)."""
        return self.piv + Rz(q) @ (np.asarray(p0, float) - self.piv)

    def local(self, x, y, z, q):
        """World point of door-frame (x, y, z) (origin on the hinge axis, axes of the mount at q = 0) at q."""
        return self.at(self.piv + np.array([x, y, 0.0]) + np.array([0.0, 0.0, z]), q)

    def coast_end(self, q, w):
        """Angle (rad) where the leaf stops if let go at angle q with speed w (rad/s): I dw/dt = -(F_c + c w + cam(q)),
        I = m (w^2 + t^2) / 3 of the leaf (constants moving mass, door width / thickness), the self-close cam from the
        constants (triangle: 0 at 0, tau_peak at q_peak, 0 at q_end)."""
        c = self.c
        I = float(c["moving"]["mass"]) * (float(c["door_width"]) ** 2 + float(c["door_thickness"]) ** 2) / 3.0
        fc, cd = float(c["joint"]["frictionloss"]), float(c["joint"]["damping"])
        sc = (c.get("model") or {}).get("self_close") or {}
        tp, qp, qe = float(sc.get("tau_peak", 0.0)), float(sc.get("q_peak", 1.0)), float(sc.get("q_end", 1.0))
        h = 0.002
        for _ in range(3000):
            if w <= 0.0:
                break
            cam = 0.0 if q >= qe else tp * (q / qp if q <= qp else (qe - q) / (qe - qp))
            w -= h * (fc + cd * w + cam) / I
            q += h * max(w, 0.0)
        return q

    def tangent(self, q):
        """Unit direction a door point moves as q grows, at the bar."""
        r = self.at(self.p0, q) - self.piv
        return unit(np.cross([0.0, 0.0, 1.0], r))


AZ0, TILT0 = float(ENV.get("HM_AZ0", "-60")), float(ENV.get("HM_TILT0", "20"))   # approach / breakaway grip
QB0, QB1 = float(ENV.get("HM_QB0", "6")), float(ENV.get("HM_QB1", "16"))   # deg: the grip rolls from
                           # (AZ0, TILT0) to (AZ, TILT) as the door goes QB0 -> QB1 (plan-time probe)


def grip_angles(q):
    u = M.minjerk(min(1.0, max(0.0, (math.degrees(q) - QB0) / max(QB1 - QB0, 1e-6))))
    return AZ0 + u * (AZ - AZ0), TILT0 + u * (TILT - TILT0)


class BarGrip:
    """The wrap shape's wrist pose on the bar at door angle q, palm azimuth AZ fixed in the world."""

    def __init__(self, ctx, door: Door):
        self.door = door
        c = door.c
        r, L = float(c["handle"]["radius"]), float(c["handle"]["length"])
        self.sh = ctx.hands["R"].shape("wrap", radius=r, thumb="body", h=BAR_H, height=L, profile=[[0.0, r], [L, r]])
        q_app = dict(self.sh.at(A_APP))
        q_app["R_thumb_cmc_abd"] += THUMB_OUT
        q_app["R_thumb_mcp_flex"], q_app["R_thumb_ip_flex"] = 0.0, 0.0
        self.q_app = q_app
        self.q_fing = {k: (self.sh.at(A_GRIP)[k] if "thumb" not in k else v) for k, v in q_app.items()}
        self.q_grip = dict(self.sh.at(A_GRIP))

    def grip(self, q, back=0.0):
        pq = self.door.at(self.door.p0, q)
        vo = SimpleNamespace(axis=self.door.up, base=pq, name=DOOR)
        az, tl = grip_angles(q)
        P = SS.tilt_pose(self.sh.wrist_for(vo, region=(BAR_H, az), standoff=STANDOFF), pq + BAR_H * self.door.up, tl)
        a = unit(self.sh.approach_dir(np.asarray(P.R, float)))
        return Pose(np.asarray(P.p, float) - back * a, np.asarray(P.R, float))

    def via(self, q):
        return self.grip(q, VIA_D)


class NetGuard(ContactGuard):
    """hinge.ContactGuard (force cap + stance margin) on the hand's NET contact force on the door along an axis."""

    def __init__(self, side, parts, axis_fn, **kw):
        super().__init__(side, parts, **kw)
        self.axis_fn = axis_fn
        self.net_vec = np.zeros(3)

    def net(self, ctx):
        pre, f = ("RightHand" if self.side == "R" else "LeftHand"), np.zeros(3)
        for c in ctx.obs["contacts"]:
            if c["a"].startswith(pre) and c["b"] in self.parts:
                f += c["force"] * np.asarray(c["normal"], float)
            elif c["b"].startswith(pre) and c["a"] in self.parts:
                f -= c["force"] * np.asarray(c["normal"], float)
        self.net_vec = f
        return float(f @ self.axis_fn(ctx))

    def update(self, ctx):
        from hoigenbench.skills.hinge import stance_margin
        self.F = abs(self.net(ctx))
        self.peak = max(self.peak, self.F)
        sf = 1.0 if self.F <= self.f_cap else (0.0 if self.F <= self.f_hard else
                                                 -min(1.0, (self.F - self.f_hard) / max(self.f_hard, 1e-6)))
        m = stance_margin(ctx)
        self.margin = m
        if m is None or m >= self.m_soft:
            sm = 1.0
        elif m >= self.m_hard:
            sm = (m - self.m_hard) / max(self.m_soft - self.m_hard, 1e-6)
        else:
            sm = -min(1.0, (self.m_hard - m) / max(self.m_hard, 1e-6))
        if m is not None:
            self.min_margin = m if self.min_margin is None else min(self.min_margin, m)
        self.scale = min(sf, sm)
        self.n_hold += int(self.scale < 1.0)
        return self.scale


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class WrapPull(Skill):
    """In onto the bar, close, pull the door open along its arc (the grip at a fixed world azimuth), let go."""
    name = "wrap_pull"

    def __init__(self, side, key="bar_grip", timeout_s=12.0, trunk=False):
        self.side, self.key, self.trunk = side, key, trunk
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ()) + (("legs",) if BAL else ())
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.bg: BarGrip = ctx.blackboard[self.key]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        Wv = drv.commanded_wrist(ctx)
        self.q_cmd = door_q(ctx)
        self.e_via = np.asarray(Wv[0], float) - np.asarray(self.bg.via(self.q_cmd).p, float)
        self.s_in, self.letgo_d, self.lead, self.moved = 0.0, 0.0, math.radians(LEAD0), False
        self.q_prev, self.w_meas = door_q(ctx), 0.0
        if ENV.get("S36_BKO", "1") == "1":
            drv.keep_out = body_keep_outs(ctx, self.side)
        if self.trunk:
            drv.trunk = not TRUNK_LATE
            ctx.kin.solve_defaults["trunk_limit_deg"] = dict(TRUNK_LIM)
            if TBOX:
                init = ctx.info["init_targets"]
                self.tq0 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in TRUNK_J}
                self.tbox = {}
                for n, q0 in self.tq0.items():
                    a = n.split("_")[-1]
                    lo, hi = {"rot": (-TB_ROT, 4.0), "lat": (-TB_LAT, TB_LAT), "flex": (-TB_FLEX, TB_FLEX)}[a]
                    self.tbox[n] = (q0 + math.radians(lo), q0 + math.radians(hi))
                if TBOX_MODE == "1":
                    drv.trunk_bounds = dict(self.tbox)
        door = self.bg.door
        mgk = {} if ENV.get("S57_NOMG", "0") != "1" else {"margin_soft": -0.5, "margin_hard": -1.0}
        self.guard = NetGuard(self.side, (DOOR, LEAF), lambda cc: -door.tangent(door_q(cc)), f_cap=F_CAP, f_hard=F_HARD, **mgk)
        self.phase, self.t_ph = "in", ctx.t
        ex = ctx.obs["extra"]
        self.com0 = float(np.ravel(ex.get("stance_com", [0.0]))[0])
        self.lean, self.t_bk, self.lean_bk = 0.0, None, 0.0
        self.rest = ctx.blackboard["rest_wrist"]
        init = ctx.info["init_targets"]
        self.hand_rest = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in self.bg.q_grip}
        drv.track = _FnTrack(self.wrist_goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start", e_via_mm=np.round(self.e_via * 1e3, 1).tolist())

    def wrist_goal(self, t):
        if getattr(self, "path", None) is not None:
            return self.path_pose(t)
        if getattr(self, "hold", None) is not None:
            return self.hold
        s = M.minjerk(self.s_in)
        G = self.bg.grip(self.q_cmd, back=VIA_D * (1.0 - s))
        p = np.asarray(G.p, float) + (1.0 - s) * self.e_via
        if self.letgo_d:
            p = p + self.letgo_d * self.clr
        if getattr(self, "rf_off", 0.0):
            p = p + self.rf_off * self.rf_dir()
        return p, np.asarray(G.R, float)

    def rf_dir(self):
        """Unit vector hinge -> bar (horizontal) at the commanded door angle."""
        door = self.bg.door
        r = door.at(door.p0, self.q_cmd) - door.piv
        r[2] = 0.0
        return unit(r)

    def rf_update(self, ctx):
        """RADIAL_FREE: integrate the wrist's radial tracking error into a radial offset of the reference."""
        i = ctx.info["link_names"].index("RightHand")
        g, _ = self.wrist_goal(ctx.t)
        e = float((np.asarray(ctx.obs["link_pos"][i], float) - np.asarray(g, float)) @ self.rf_dir())
        self.rf_off = float(np.clip(getattr(self, "rf_off", 0.0) + ctx.dt / RF_TAU * e, -RF_MAX, RF_MAX))

    def set_phase(self, ctx, ph, **kw):
        self.phase, self.t_ph = ph, ctx.t
        ctx.mark(skill=self.name, event=ph, q=round(math.degrees(door_q(ctx)), 2), F=round(self.guard.F, 1), **kw)

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        dt, u = ctx.dt, ctx.t - self.t_ph
        q = door_q(ctx)
        if int(round(ctx.t / dt)) % 6 == 0:
            i = ctx.info["link_names"].index("RightHand")
            g, _ = self.wrist_goal(ctx.t)
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 2),
                     qc=round(math.degrees(self.q_cmd), 2), goal=np.round(g, 3).tolist(),
                     meas=np.round(np.asarray(ctx.obs["link_pos"][i], float), 3).tolist(), F=round(self.guard.F, 1),
                     ik=(None if drv.ik is None else round(1e3 * drv.ik.pos_err_m, 1)),
                     rf=round(1e3 * getattr(self, "rf_off", 0.0), 1),
                     mg=(None if self.guard.margin is None else round(1e3 * self.guard.margin, 1)))
        scale = self.guard.update(ctx)
        bg = self.bg
        if self.phase == "in":
            self.s_in = min(1.0, u / T_IN)
            write(ctx, bg.q_app)
            if u >= T_IN:
                self.set_phase(ctx, "close")
        elif self.phase == "close":
            s1, s2 = M.minjerk(min(1.0, u / T_CLOSE)), M.minjerk(min(1.0, (u - 0.5 * T_CLOSE) / T_CLOSE))
            write(ctx, blend(blend(bg.q_app, bg.q_fing, s1), bg.q_grip, s2))
            if u >= 1.5 * T_CLOSE + 0.1:
                self.q_cmd = q
                self.set_phase(ctx, "pull")
        elif self.phase == "pull":
            write(ctx, bg.q_grip)
            if RADIAL_FREE:
                self.rf_update(ctx)
            if not self.moved and q - self.q0_pull(q) > math.radians(2.0):
                self.moved = True
                if self.trunk:
                    drv.trunk = True
                ctx.mark(skill=self.name, event="breakaway", q=round(math.degrees(q), 2), F=round(self.guard.F, 1),
                         peak=round(self.guard.peak, 1))
            if self.moved:
                self.lead = math.radians(LEAD_RUN)
            else:
                self.lead = math.radians(LEAD0 + (LEAD1 - LEAD0) * min(1.0, u / T_LEAD))
            v = math.radians(RATE) * M.minjerk(min(1.0, u / T_ACC)) * max(0.0, scale)
            if self.moved and CARRY:
                if not hasattr(self, "t_mv"):
                    self.t_mv, self.q_mv = ctx.t, max(q, self.q_cmd)
                    self.T_cv = max(0.6, 1.875 * (math.radians(Q_CMD_MAX) - self.q_mv) / math.radians(RATE))
                qp = self.q_mv + (math.radians(Q_CMD_MAX) - self.q_mv) * M.minjerk(min(1.0, (ctx.t - self.t_mv) / self.T_cv))
                if CARRY_DWELL:
                    if not hasattr(self, "q_s1"):
                        self.q_s1 = min(math.radians(Q_CMD_MAX), max(self.q_mv, math.radians(CARRY_Q1)))
                        self.T_s1 = max(0.6, 1.875 * (self.q_s1 - self.q_mv) / math.radians(RATE))
                        self.T_s2 = max(0.6, 1.875 * (math.radians(Q_CMD_MAX) - self.q_s1) / math.radians(RATE))
                        self.T_cv = self.T_s1 + CARRY_DWELL + self.T_s2
                    tc = ctx.t - self.t_mv
                    qp = (self.q_mv + (self.q_s1 - self.q_mv) * M.minjerk(min(1.0, tc / self.T_s1)) if tc < self.T_s1 + CARRY_DWELL else
                          self.q_s1 + (math.radians(Q_CMD_MAX) - self.q_s1) * M.minjerk(min(1.0, (tc - self.T_s1 - CARRY_DWELL) / self.T_s2)))
                self.q_cmd = min(qp, q + self.lead) if scale >= 0.0 else self.q_cmd
            else:
                self.q_cmd = min(math.radians(Q_CMD_MAX), self.q_cmd + v * dt, q + self.lead)
            if scale < 0.0:
                self.q_cmd = max(q, self.q_cmd + scale * math.radians(RATE) * dt)
            self.w_meas += 0.3 * ((q - self.q_prev) / dt - self.w_meas)
            self.q_prev = q
            q_end = self.bg.door.coast_end(q, self.w_meas) if self.moved else q
            done_carry = CARRY and self.moved and hasattr(self, "t_mv") and ctx.t - self.t_mv >= self.T_cv + 0.15 \
                and abs(self.w_meas) < math.radians(4.0)
            if (not CARRY and self.moved and q >= math.radians(Q_REL_MIN) and q_end >= math.radians(Q_TARGET)) \
                    or q >= math.radians(Q_REL) or done_carry or u > 9.0:
                ctx.mark(skill=self.name, event="coast", q=round(math.degrees(q), 2),
                         w_dps=round(math.degrees(self.w_meas), 1), q_end=round(math.degrees(q_end), 1))
                self.set_phase(ctx, "unload", peak_N=round(self.guard.peak, 1),
                               min_margin_mm=(None if self.guard.min_margin is None
                                              else round(1e3 * self.guard.min_margin, 1)))
                door = self.bg.door
                r = door.at(door.p0, q) - door.piv
                r[2] = 0.0
                self.d_back = unit(-0.8 * unit(r) + 0.6 * door.tangent(q))   # toward the hinge and the person: out of
                self.q_rel = q                                                # the bar's path, the open fingers first
        elif self.phase == "unload":
            if HU_REL:                                      # the thumb leaves the bar's front first (fingers keep the hook)
                if HU_MEAS and getattr(self, "hold", None) is None:
                    iH = ctx.info["link_names"].index("RightHand")
                    self.hold = (np.asarray(ctx.obs["link_pos"][iH], float).copy(),
                                 quat_R(np.asarray(ctx.obs["link_quat"][iH], float)))
                    ctx.mark(skill=self.name, event="hold_meas", p=np.round(self.hold[0], 3).tolist())
                if HU_ZL and not getattr(self, "_zl", False):
                    self._zl = True
                    self.q_cmd = q + math.radians(HU_ZLEAD)
                write(ctx, blend(bg.q_grip, bg.q_fing, M.minjerk(min(1.0, u / T_UNLOAD))))
            else:
                write(ctx, bg.q_grip)                       # the reference stays where the carry ended (frozen)
            if u >= T_UNLOAD:
                self.set_phase(ctx, "open")
        elif self.phase == "open" and PATH:
            if getattr(self, "path", None) is None:
                self.make_path(ctx)
                if self.trunk and TBOX_MODE == "2":
                    cur = commanded(ctx, list(TRUNK_J))
                    self.tbox = {n: (min(cur[n], self.tq0[n]) - math.radians(0.5), max(cur[n], self.tq0[n]) + math.radians(0.5))
                                 for n in TRUNK_J}
                    drv.trunk_bounds = dict(self.tbox)
                if PATH_NOUPPER and drv.keep_out:
                    drv.keep_out = [k for k in drv.keep_out if getattr(k, "name", "") != "body_upper"]
                if PATH_QNOM:
                    init = ctx.info["init_targets"]
                    drv.q_nom = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]])
                                 for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_")
                                 and any(j in n for j in ("clav", "shoulder", "elbow", "pron", "wrist"))}
            uu = min(1.0, max(0.0, (u - HU_PDELAY) / T_PATH))
            hq = blend(bg.q_fing if HU_REL else bg.q_grip, bg.q_app, M.minjerk(min(1.0, u / T_OPEN)))
            write(ctx, blend(hq, self.hand_rest, M.minjerk(min(1.0, max(0.0, (uu - HB0) / (HB1 - HB0))))))
            if self.trunk and TBOX and uu > U_TRUNK:
                w = M.minjerk(min(1.0, (uu - U_TRUNK) / max(1.0 - U_TRUNK, 1e-3)))
                drv.trunk_bounds = {n: (lo + w * (self.tq0[n] - math.radians(0.5) - lo),
                                        hi + w * (self.tq0[n] + math.radians(0.5) - hi)) for n, (lo, hi) in self.tbox.items()}
            if u >= T_PATH + HU_PDELAY + 0.1:
                ctx.mark(skill=self.name, event="released", q=round(math.degrees(q), 2), F=round(self.guard.F, 1))
                drv.update(ctx)
                return Status.DONE
        elif self.phase == "open":
            write(ctx, blend(bg.q_grip, bg.q_app, M.minjerk(min(1.0, u / T_OPEN))))
            if u >= T_OPEN + 0.05:
                self.set_phase(ctx, "out")
        elif self.phase == "out":
            write(ctx, bg.q_app)
            self.s_in = 1.0 - min(1.0, u / T_OUT)           # reverse of the approach (wrist_goal backs off VIA_D)
            if u >= T_OUT + 0.05:
                door = self.bg.door
                qr = door_q(ctx)
                e_d = np.array([math.cos(qr), math.sin(qr), 0.0])          # along the leaf toward the hinge
                n_out = np.array([math.sin(qr), -math.cos(qr), 0.0])       # the leaf's outer normal
                self.clr = CLR_E * (-e_d) + CLR_N * n_out                 # past the free edge, off the outer face
                self.set_phase(ctx, "clear")
        elif self.phase == "clear":
            write(ctx, bg.q_app)
            self.letgo_d = M.minjerk(min(1.0, u / T_CLR))
            if u >= T_CLR + 0.05:
                ctx.mark(skill=self.name, event="released", q=round(math.degrees(q), 2), F=round(self.guard.F, 1))
                drv.update(ctx)
                return Status.DONE
        if BAL:
            self.balance(ctx, u)
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        if self.phase in ("close", "pull", "unload"):
            e = GRIP_EFFORT * (M.minjerk(min(1.0, u / T_CLOSE)) if self.phase == "close" else
                               (1.0 - 0.8 * M.minjerk(min(1.0, u / T_UNLOAD))) if self.phase == "unload" else 1.0)
            for f in ("thumb", "index", "middle", "ring", "little"):
                ctx.cmd.effort(f"{self.side}_{f}", e)
        drv.update(ctx)
        return Status.RUNNING

    def balance(self, ctx, u):
        """Balance-aware pull: an anticipatory lean back (APA) while the fingers close, held until the seal
        breaks; at the breakaway the lean command jumps to where the pull has carried the COM (so the controller does
        not snap it back) and decays to zero (minimum jerk, T_DECAY)."""
        if self.phase == "in":
            self.lean = 0.0
        elif self.phase == "close":
            self.lean = -LEAN_BACK * M.minjerk(min(1.0, u / (1.5 * T_CLOSE + 0.1)))
        elif self.phase == "pull" and not self.moved:
            self.lean = -LEAN_BACK
        else:
            if self.t_bk is None:
                self.t_bk = ctx.t
                ex = ctx.obs["extra"]
                c = float(np.ravel(ex.get("stance_com", [self.com0]))[0])
                r = float(np.ravel(ex.get("stance_ref", [c]))[0])
                self.lean_bk = min(LEAN_CAP, max(-LEAN_BACK, self.lean + CATCH_K * (c - r))) if CATCH else self.lean
                cm = np.ravel(ex.get("stance_com", [0.0, 0.0])); rm = np.ravel(ex.get("stance_ref", [0.0, 0.0]))
                self.ml_bk = float(np.clip(ML_K * (float(cm[1]) - float(rm[1])), -0.04, 0.04)) if len(cm) > 1 and len(rm) > 1 else 0.0
                ctx.mark(skill=self.name, event="lean_catch", com_mm=round(1e3 * (c - self.com0), 1),
                         lean_mm=round(1e3 * self.lean_bk, 1))
            self.lean = self.lean_bk * (1.0 - M.minjerk(min(1.0, (ctx.t - self.t_bk) / T_DECAY)))
            if CARRY_LEAN:
                self.lean = self.lean + CARRY_LEAN * M.minjerk(min(1.0, max(0.0, ctx.t - self.t_bk - CARRY_LEAN_T0) / 1.5))
            if COM_TRIM_K:      # slow integral trim of the fore-aft lean on the measured COM's offset from where it stood
                c = float(np.ravel(ctx.obs["extra"].get("stance_com", [self.com0]))[0])
                if ctx.t - self.t_bk >= COM_TRIM_T0 and np.isfinite(c):
                    self.trim = float(np.clip(getattr(self, "trim", 0.0) + COM_TRIM_K * ctx.dt * (self.com0 + COM_TRIM_FWD - c), -COM_TRIM_BACK, COM_TRIM_MAX))
                self.lean = self.lean + getattr(self, "trim", 0.0)
            self.ml = self.ml_bk * (1.0 - M.minjerk(min(1.0, (ctx.t - self.t_bk) / ML_DECAY)))
        ml = getattr(self, "ml", 0.0)
        if LOAD_LEAN_K:
            xs = np.ravel(ctx.obs["extra"].get("stance_ext_shift", [0.0, 0.0]))
            x = float(xs[1]) if len(xs) > 1 and np.isfinite(xs[1]) else 0.0
            self.ll = getattr(self, "ll", 0.0) + ctx.dt / LOAD_LEAN_TAU * (x - getattr(self, "ll", 0.0))
            ml = float(np.clip(ml - LOAD_LEAN_K * self.ll, -LOAD_LEAN_MAX, LOAD_LEAN_MAX))
        if CARRY_LEAN or COM_TRIM_K:
            ctx.blackboard["hd_lean"] = (float(self.lean), float(ml))
            ctx.blackboard["hd_com0"] = float(self.com0)
        for n, v in SS.lean_targets(ctx, self.lean, ml).items():
            ctx.cmd.set(n, v)

    def make_path(self, ctx):
        """The wrist's way home from the grip, waypoints in the frame of the door as measured now (s along the
        leaf from the hinge, n out of its outer face, z), a Catmull-Rom curve through them, one minimum-jerk time
        scaling over its arc length; the hand turns from the grip to the start orientation (front-loaded)."""
        from scipy.spatial.transform import Rotation as Rot, Slerp
        door, qr = self.bg.door, door_q(ctx)
        piv = door.piv
        ed = np.array([-math.cos(qr), -math.sin(qr), 0.0])
        no = np.array([math.sin(qr), -math.cos(qr), 0.0])
        def W(s_, n_, z_):
            return np.array([piv[0], piv[1], 0.0]) + s_ * ed + n_ * no + np.array([0.0, 0.0, z_])
        p0, R0 = self.wrist_goal(ctx.t)
        p0 = np.asarray(p0, float)
        s0, n0 = float((p0 - piv) @ ed), float((p0 - piv) @ no)
        pts = [p0, W(s0 + WP_OUT[0], n0 + WP_OUT[1], p0[2] + WP_OUT[2])] + \
              ([W(s0 + HU_WP2[0], n0 + HU_WP2[1], p0[2] + HU_WP2[2])] if HU_WP2 else []) + [W(*WP_DOWN), W(*WP_EDGE), W(*WP_CROSS),
               np.asarray(self.rest[0], float)]
        if HU_SIMPLE:                                  # out, down beside the outer face, then the rest wrist
            pts = [p0, W(s0 + WP_OUT[0], n0 + WP_OUT[1], p0[2] + WP_OUT[2])] + \
                  ([W(s0 + HU_WP2[0], n0 + HU_WP2[1], p0[2] + HU_WP2[2])] if HU_WP2 else []) + [np.asarray(self.rest[0], float)]
        if EXIT_FN is not None:                        # opt-in: leave toward another pose instead of home
            pts = [p0] + EXIT_FN(ctx, self, W, s0, n0, p0)
        P = np.array(pts)
        # Catmull-Rom (centripetal enough for these spacings: uniform) sampled densely, then arc-length table
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        samp = []
        for i in range(1, len(ext) - 2):
            a, b, c, d = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            for tt in np.linspace(0.0, 1.0, 40, endpoint=False):
                samp.append(0.5 * ((2 * b) + (-a + c) * tt + (2 * a - 5 * b + 4 * c - d) * tt ** 2 + (-a + 3 * b - 3 * c + d) * tt ** 3))
        samp.append(P[-1])
        S = np.array(samp)
        L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
        self.path = (S, L / max(L[-1], 1e-9))
        self.path_t0 = ctx.t + HU_PDELAY
        self.path_slerp = Slerp([0.0, 1.0], Rot.from_matrix([np.asarray(R0, float), np.asarray(self.rest[1], float)]))
        ctx.mark(skill=self.name, event="path", q=round(math.degrees(qr), 2), length_m=round(float(L[-1]), 3),
                 wps=[np.round(p, 3).tolist() for p in pts])

    def path_pose(self, t):
        S, Ln = self.path
        u = M.minjerk(min(1.0, max(0.0, (t - self.path_t0) / T_PATH)))
        p = np.array([np.interp(u, Ln, S[:, k]) for k in range(3)])
        ur = min(1.0, ROT_K * u)                       # the hand turns early (fingers down by the time it descends)
        R = self.path_slerp([ur]).as_matrix()[0]
        return p, R

    def q0_pull(self, q):
        if not hasattr(self, "_q0p"):
            self._q0p = q
        return self._q0p

CL_S = float(ENV.get("CL_S", "0.716"))         # m: push point along the leaf from the hinge (0.716 = the bar)
CL_Z = float(ENV.get("CL_Z", "1.08"))          # m: push height (bar 0.95-1.25)
CL_PALM = float(ENV.get("CL_PALM", "0.016"))   # m: palm centre off the surface it pushes (hand link geometry)
CL_N0 = float(ENV.get("CL_N0", "0.0625"))      # m: the pushed surface's n (bar front 0.05 + r 0.0125; face 0)
CL_PRE = float(ENV.get("CL_PRE", "0.05"))      # m: pre-push palm standoff
CL_PRESS = float(ENV.get("CL_PRESS", "0.012")) # m: palm reference this far into the surface while pushing
CL_ROLL = float(ENV.get("CL_ROLL", "20"))      # deg: fingers up, rolled toward the free edge
CL_QEND = float(ENV.get("CL_QEND", "-1.0"))    # deg: the push reference ends here (the gasket finishes)
CL_LEAD = float(ENV.get("CL_LEAD", "4.0"))     # deg: reference at most this far ahead of the measured door
T_GO = float(ENV.get("CL_TGO", "1.8"))
CL_ROT0 = float(ENV.get("CL_ROT0", "0"))      # the hand's turn to the push attitude starts at this path share
T_APP2 = 0.5
T_PUSH = float(ENV.get("CL_TPUSH", "1.6"))
T_BACK = 0.6
CL_BACK = 0.08
CL_W1 = tuple(float(x) for x in ENV.get("CL_W1", "0.90,-0.06,0.0").split(","))   # (s, n, dz from start) past the free edge, inner side
CL_W2 = tuple(float(x) for x in ENV.get("CL_W2", "0.92,0.16,0.04").split(","))   # (s, n, dz over CL_Z) round the edge, outer side
PALM_R = np.array([-0.07, 0.0, -0.015])               # standing.PALM_LOCAL["R"]: palm centre in the hand link


def catmull(pts, n=40):
    P = np.array(pts, float)
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    samp = []
    for i in range(1, len(ext) - 2):
        a, b, c, d = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for tt in np.linspace(0.0, 1.0, n, endpoint=False):
            samp.append(0.5 * ((2 * b) + (-a + c) * tt + (2 * a - 5 * b + 4 * c - d) * tt ** 2 + (-a + 3 * b - 3 * c + d) * tt ** 3))
    samp.append(P[-1])
    S = np.array(samp)
    L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
    return S, L / max(L[-1], 1e-9)


class DoorClose(Skill):
    """The hand goes from the bin round the free edge to the outer side, the palm onto the bar (fingers up), pushes
    the door shut along its arc (reference = palm point carried about the hinge, at most CL_LEAD ahead of the measured
    door), then backs off along the outer normal."""
    name = "door_close"

    def __init__(self, side="R", timeout_s=10.0):
        self.side, self.timeout_s = side, timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")

    def frame(self, q):
        return door_frame(q)

    def W(self, q, s_, n_, z_):
        ed, no = self.frame(q)
        return np.array([self.piv[0], self.piv[1], 0.0]) + s_ * ed + n_ * no + np.array([0.0, 0.0, z_])

    def Rpush(self, q):
        ed, no = self.frame(q)
        r = math.radians(CL_ROLL)
        f = math.cos(r) * np.array([0.0, 0.0, 1.0]) + math.sin(r) * ed
        z = no                      # hand -z (palm out) = -n
        x = -unit(f - (f @ z) * z)  # hand -x = fingers
        return np.column_stack([x, np.cross(z, x), z])

    def wrist_of_palm(self, pp, R):
        return np.asarray(pp, float) - R @ PALM_R

    def start(self, ctx):
        from scipy.spatial.transform import Rotation as Rot, Slerp
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.keep_out = body_keep_outs(ctx, self.side)
        p0, R0 = drv.commanded_wrist(ctx)
        p0, R0 = np.asarray(p0, float), np.asarray(R0, float)
        door = ctx.blackboard["door"]
        self.piv = door.piv
        self.qs = door_q(ctx)
        Rp = self.Rpush(self.qs)
        pre = self.wrist_of_palm(self.W(self.qs, CL_S, CL_N0 + CL_PALM + CL_PRE, CL_Z), Rp)
        pts = [p0, self.W(self.qs, CL_W1[0], CL_W1[1], p0[2] + CL_W1[2]), self.W(self.qs, CL_W2[0], CL_W2[1], CL_Z + CL_W2[2]), pre]
        if ENV.get("CL_WW"):                   # world wrist waypoints instead (from rest: out, up, behind the free edge)
            pts = [p0] + [np.array(v, float) for v in _f3(ENV["CL_WW"])] + [pre]
        self.path = catmull(pts)
        self.slerp = Slerp([0.0, 1.0], Rot.from_matrix([R0, Rp]))
        self.t0, self.phase, self.t_ph = ctx.t, "go", ctx.t
        self.q_cmd, self.t_closed = self.qs, None
        drv.track = _FnTrack(self.wrist_goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start", q=round(math.degrees(self.qs), 2), wps=[np.round(p, 3).tolist() for p in pts])

    def push_pose(self, q, n_off):
        Rp = self.Rpush(q)
        return self.wrist_of_palm(self.W(q, CL_S, CL_N0 + CL_PALM + n_off, CL_Z), Rp), Rp

    def wrist_goal(self, t):
        u = t - self.t_ph
        if self.phase == "go":
            S, Ln = self.path
            w = M.minjerk(min(1.0, u / T_GO))
            p = np.array([np.interp(w, Ln, S[:, k]) for k in range(3)])
            return p, self.slerp([float(np.clip((w - CL_ROT0) / max(1e-3, 1.0 / 1.6 - CL_ROT0 * 0.0) , 0.0, 1.0)) if CL_ROT0 > 0 else min(1.0, 1.6 * w)]).as_matrix()[0]
        if self.phase == "app":
            return self.push_pose(self.qs, CL_PRE - (CL_PRE + CL_PRESS) * M.minjerk(min(1.0, u / T_APP2)))
        if self.phase == "push":
            return self.push_pose(self.q_cmd, -CL_PRESS)
        p, R = self.push_pose(self.q_end, -CL_PRESS)
        _, no = self.frame(self.q_end)
        return p + (CL_BACK + CL_PRESS) * M.minjerk(min(1.0, u / T_BACK)) * no, R

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        u, q = ctx.t - self.t_ph, door_q(ctx)
        if int(round(ctx.t / ctx.dt)) % 6 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 2),
                     qc=round(math.degrees(self.q_cmd), 2), ik=(None if drv.ik is None else round(1e3 * drv.ik.pos_err_m, 1)))
        if self.phase == "go" and u >= T_GO:
            self.phase, self.t_ph = "app", ctx.t
            ctx.mark(skill=self.name, event="app", q=round(math.degrees(q), 2))
        elif self.phase == "app" and u >= T_APP2:
            self.phase, self.t_ph, self.qp0 = "push", ctx.t, q
            ctx.mark(skill=self.name, event="push", q=round(math.degrees(q), 2))
        elif self.phase == "push":
            qr = self.qp0 + (math.radians(CL_QEND) - self.qp0) * M.minjerk(min(1.0, u / T_PUSH))
            self.q_cmd = max(qr, q - math.radians(CL_LEAD))
            if q <= math.radians(1.0):
                self.t_closed = self.t_closed if self.t_closed is not None else ctx.t
            else:
                self.t_closed = None
            if (self.t_closed is not None and ctx.t - self.t_closed >= 0.15) or u > T_PUSH + 2.0:
                self.phase, self.t_ph, self.q_end = "back", ctx.t, self.q_cmd
                ctx.mark(skill=self.name, event="back", q=round(math.degrees(q), 2))
        elif self.phase == "back" and u >= T_BACK + 0.05:
            ctx.mark(skill=self.name, event="done", q=round(math.degrees(q), 2))
            drv.update(ctx)
            return Status.DONE
        flat = {n: 0.0 for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_") and
                any(f in n for f in ("index", "middle", "ring", "little")) and "flex" in n}
        write(ctx, flat)
        ctx.cmd.stiff(f"{self.side}_arm", 1.1)
        drv.update(ctx)
        return Status.RUNNING


class JointHome(Skill):
    """The arm (and hand) back to the start posture in joint space, minimum jerk (open_lever_door's)."""
    name = "joint_home"

    def __init__(self, side, T=T_HOME, timeout_s=4.0, trunk=False):
        self.side, self.T, self.trunk = side, float(T), trunk
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        names = [n for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_")
                 or (self.trunk and n.split("_")[0] in ("Spine1", "Spine2", "Chest"))]
        if self.trunk:
            drv.trunk = False
        init = ctx.info["init_targets"]
        self.q1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.q0 = commanded(ctx, names)
        self.t0 = ctx.t
        ctx.mark(skill=self.name, side=self.side, event="start")

    def step(self, ctx):
        u = M.minjerk((ctx.t - self.t0) / self.T)
        write(ctx, blend(self.q0, self.q1, u))
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", 0.1)
        return Status.DONE if ctx.t - self.t0 >= self.T + 0.2 else Status.RUNNING


class Rest(Skill):
    """Wait T s (claims nothing): the plan, and so the episode, ends with the body still."""
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING



# ---- the carton's pick and carry along Cartesian paths (joint knots on a C2 spline, one min-jerk scaling) ----------


# ---------------------------------------------------------------- generic entry points -------------------------------
_GEN = {"ed0": np.array([-1.0, 0.0, 0.0]), "axis": np.array([0.0, 0.0, 1.0]), "piv": np.zeros(3)}


def _rot(axis, a):
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def door_frame(q):
    """(ed, no) at door angle q: unit vector from the hinge to the free edge, and the OUTER face's normal (vertical hinge)."""
    ed = _rot(_GEN["axis"], q) @ _GEN["ed0"]
    return ed, np.cross(_GEN["axis"], ed)


def door_point(q, s, n, z):
    """World point s m from the hinge along the leaf, n m out of the outer face (inner face = -thickness), at height z."""
    ed, no = door_frame(q)
    pv = _GEN["piv"]
    return np.array([pv[0], pv[1], 0.0]) + s * ed + n * no + np.array([0.0, 0.0, z])


def configure(door="fridge_door", leaf="fridge_door_leaf", cab="fridge", q_pull_deg=None):
    """Name the door object (constants + obs pose of its handle), its leaf entity and its cabinet; optional pull end angle."""
    global DOOR, LEAF, CAB, Q_CMD_MAX
    DOOR, LEAF, CAB = door, leaf, cab
    if q_pull_deg is not None:
        Q_CMD_MAX = float(q_pull_deg)


def setup(ctx, side="R"):
    """Build the Door / BarGrip on the blackboard (call once in Policy.build, at the start pose) and derive the frame:
    hinge pivot + axis from the constants, the closed-door direction from the handle's pose at q = 0."""
    assert side == "R", "hingedoor: the bar wrap is right-handed (mirror not validated)"
    ctx.kin.solve_defaults.setdefault("joint_cost", {"clav_elev": 20.0, "clav_prot": 20.0})
    ctx.kin.solve_defaults.setdefault("joint_cost_relax", True)
    ctx.kin.solve_defaults.setdefault("rhythm", True)
    door = Door(ctx)
    bg = BarGrip(ctx, door)
    j = door.c["joint"]
    ax = unit(np.asarray(j.get("axis_world", [0, 0, 1]), float))
    r = np.asarray(door.p0, float) - door.piv
    r = r - ax * float(r @ ax)
    _GEN.update(ed0=unit(r), axis=ax, piv=door.piv.copy(), r_bar=float(np.linalg.norm(r)))
    iH = ctx.info["link_names"].index("RightHand")
    ctx.blackboard["rest_wrist"] = (np.asarray(ctx.obs["link_pos"][iH], float).copy(),
                                    quat_R(np.asarray(ctx.obs["link_quat"][iH], float)))
    ctx.blackboard["door"], ctx.blackboard["bar_grip"] = door, bg
    return door, bg


FLAT_Q = {"R_thumb_cmc_abd": 0.3}


def push_steps(ctx, side="R", q_target_deg=50.0, face="inner", s=0.60, z=1.13, thick=0.07, after=None, T=2.0, tag="wide",
               standoff=0.03, f_set=12.0, f_max=30.0, tol_deg=1.0, via_past=0.04, via_out=0.12):
    """Reach flat pads to a face of the door (radius s from the hinge, height z) and push it along its arc to q_target_deg
    with drawer_door.LeafPush. face "inner" (leaf thickness `thick`) opens it wider, "outer" closes it. The arm is taken
    to come from the free-edge side: fingers toward the hinge, or up. Returns (steps, last step name)."""
    from _lib import drawer_door as dd
    bg = ctx.blackboard["bar_grip"]
    hq = {k: FLAT_Q.get(k, 0.0) for k in bg.q_app}
    pf = dd.pad_frame(ctx, side, hq)
    sg, n = (1.0, -thick) if face == "inner" else (-1.0, 0.0)

    def goals(cc):
        q = door_q(cc)
        ed, no = door_frame(q)
        up = _GEN["axis"]
        return [dd.pad_pose(pf, door_point(q, s, n, z), sg * no, f, standoff) for f in (-ed, unit(up - ed), up)]

    def via(cc):                                  # outer face: first round the free edge, 12 cm outside the leaf's plane
        q = door_q(cc)
        ed, no = door_frame(q)
        w = float(door.c.get("door_width", _GEN["r_bar"] + 0.04))
        return [dd.pad_pose(pf, door_point(q, w + via_past, via_out, z), sg * no, f, 0.0) for f in (-ed, unit(_GEN["axis"] - ed))]

    door = ctx.blackboard["door"]
    r, p = f"{side}_{tag}_reach", f"{side}_{tag}_push"
    steps = []
    if face == "outer":
        steps.append(Step(f"{side}_{tag}_via", B.JointReach(side, via, hq, T=1.4, grasp=(DOOR, LEAF)), lane=side, after=after))
        after = f"{side}_{tag}_via"
    steps += [Step(r, B.JointReach(side, goals, hq, T=1.6, grasp=(DOOR, LEAF)), lane=side, after=after),
              Step(p, dd.LeafPush(side, DOOR, math.radians(q_target_deg), lambda cc: sg * door_frame(door_q(cc))[1], hq,
                                 parts=(DOOR, LEAF), T=T, seek_max=standoff + 0.05, f_set=f_set, f_max=f_max,
                                 tol=math.radians(tol_deg), keep_out_grasp=(DOOR, LEAF), timeout_s=T + 6.0),
                  lane=side, after=r)]
    return steps, p


def open_steps(ctx, side="R", q_wide_deg=None, after=None, trunk=False, pull_timeout_s=None, **kw):
    """Bar pull (to Q_CMD_MAX, hand back at rest), then optionally push_wide_steps to q_wide_deg. setup(ctx) first."""
    bg = ctx.blackboard["bar_grip"]
    steps = [Step(f"{side}_reach", B.JointReach(side, lambda cc: [bg.via(door_q(cc))], bg.q_app, T=T_RREACH, grasp=(DOOR,)),
                  lane=side, after=after),
             Step(f"{side}_pull", WrapPull(side, trunk=trunk, **({} if pull_timeout_s is None else {"timeout_s": pull_timeout_s})),
                  lane=side, after=f"{side}_reach")]
    last = f"{side}_pull"
    if q_wide_deg is not None:
        more, last = push_steps(ctx, side, q_wide_deg, "inner", after=last, **kw)
        steps += more
    return steps, last


def close_steps(ctx, side="R", after=None, home=True, trunk=False, **kw):
    """Flat pads on the OUTER face push the door shut (the gasket finishes the last degree), back off; then JointHome.
    Reachable only while the outer face can be reached past the free edge (measured: door <= ~26 deg at a stance on the
    free-edge side); from a wide angle the door must first be brought back (not implemented: hook pull on the free edge)."""
    kw.setdefault("s", 0.64)
    kw.setdefault("z", 1.34)                      # above a 0.95-1.25 m bar handle: pass the handle's top + 9 cm
    steps, last = push_steps(ctx, side, 0.0, "outer", after=after, tag="shut", tol_deg=0.6, **kw)
    if home:
        steps.append(Step(f"{side}_home", JointHome(side, trunk=trunk), lane=side, after=last, overlap_s=0.1))
        last = f"{side}_home"
    return steps, last


# ---- soft arc push with a plan-time reach probe, follow-through and a two-stage open / close -------------------------
ARC_CAND = ((0.60, 1.13), (0.70, 1.30), (0.66, 1.20), (0.72, 1.40))   # (share-free radius s m from the hinge, height z m)


def _coast_speed(door, q_from, q_to):
    """Leaf speed (rad/s) at q_from that lets the freed door stop at q_to (bisection on Door.coast_end)."""
    lo, hi = 0.0, 3.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if door.coast_end(q_from, mid) < q_to else (lo, mid)
    return hi


def arc_probe(ctx, side, face, q_from, q_to, thick=None, cands=None, trunk=True, tol=0.015, key=None):
    """Plan-time reach probe (IK err='final'): for each face point (s, z) and finger direction (fixed in the door frame)
    how far along q_from -> q_to the flat pads stay on the face within tol. Returns the best as a dict
    (s, z, n, sg, f=(along ed, along axis), q_reach rad, errs mm) and caches it on the blackboard under `key`."""
    from _lib import drawer_door as dd
    bb = ctx.blackboard
    if key and key in bb:
        return bb[key]
    door = bb["door"]
    thick = float(door.c.get("door_thickness", 0.04)) if thick is None else thick
    hq = {k: FLAT_Q.get(k, 0.0) for k in bb["bar_grip"].q_app}
    pf = dd.pad_frame(ctx, side, hq)
    sg, n = (1.0, -thick) if face == "inner" else (-1.0, 0.0)
    ko = body_keep_outs(ctx, side)
    qs = np.linspace(q_from, q_to, max(2, int(abs(math.degrees(q_to - q_from)) // 5) + 1))
    best = None
    for s, z in (cands or ARC_CAND):
        for fe, fa in ((-1.0, 0.0), (-1.0, 1.0), (0.0, 1.0)):
            errs, q_reach = [], None
            for q in qs:
                ed, no = door_frame(q)
                P = dd.pad_pose(pf, door_point(q, s, n, z), sg * no, fe * ed + fa * _GEN["axis"], 0.0)
                e = float(ctx.kin.solve(side, P, trunk=trunk, hand_q=hq, err="final", keep_out=ko).pos_err_m)
                errs.append(round(1e3 * e))
                if e > tol:
                    break
                q_reach = float(q)
            if q_reach is None:
                continue
            c = dict(s=s, z=z, n=n, sg=sg, f=(fe, fa), q_reach=q_reach, errs=errs, hq=hq, pf=pf, face=face)
            if best is None or abs(q_reach - q_from) > abs(best["q_reach"] - q_from) + 1e-6:
                best = c
    if best is None:
        best = dict(s=(cands or ARC_CAND)[0][0], z=(cands or ARC_CAND)[0][1], n=n, sg=sg, f=(-1.0, 0.0), q_reach=float(q_from),
                    errs=[], hq=hq, pf=pf, face=face, unreachable=True)
    ctx.mark(skill="arc_probe", face=face, s=best["s"], z=best["z"], f=best["f"], q_from=round(math.degrees(q_from), 1),
             q_reach=round(math.degrees(best["q_reach"]), 1), errs_mm=best["errs"], unreachable=best.get("unreachable", False))
    if key:
        bb[key] = best
    return best


def arc_pose(c, q, standoff=0.0):
    from _lib import drawer_door as dd
    ed, no = door_frame(q)
    return dd.pad_pose(c["pf"], door_point(q, c["s"], c["n"], c["z"]), c["sg"] * no, c["f"][0] * ed + c["f"][1] * _GEN["axis"], standoff)


class ArcPush(Skill):
    """Flat pads on a door face follow the door's arc from the measured angle to q_target (rad).
    touch: from the standoff the pads go to the MEASURED face, minimum jerk (zero approach speed at contact);
    push: the reference angle follows a cubic to q_end (never more than `lead` ahead of the measured door; the lead
    shrinks to 0 between f_set and f_max of measured hand force), press depth ramped in; when q_target is beyond the
    probed reach the cubic ends at the reach limit with the speed that lets the door coast to q_target
    (Door.coast_end), and the hand decelerates behind it (follow-through); back: retract off the face.
    lean = (forward, right) m of COM lean held while pushing (standing.lean_targets), ramped in and out."""
    name = "arc_push"

    def __init__(self, side, key, q_target, T=2.0, standoff=0.08, press=0.006, lead_deg=3.0, f_set=8.0, f_max=20.0,
                 T_touch=0.9, retract=0.06, lean=(0.0, 0.0), trunk=True, settle_deg=None, timeout_s=14.0, over_deg=2.0):
        self.side, self.key, self.q_target, self.T = side, key, float(q_target), float(T)
        self.standoff, self.press, self.lead = float(standoff), float(press), math.radians(lead_deg)
        self.f_set, self.f_max, self.T_touch, self.retract = float(f_set), float(f_max), float(T_touch), float(retract)
        self.lean, self.trunk, self.over = lean, bool(trunk), math.radians(over_deg)
        self.settle = None if settle_deg is None else math.radians(settle_deg)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.c = ctx.blackboard[self.key]
        self.door = ctx.blackboard["door"]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.keep_out = body_keep_outs(ctx, self.side)
        drv.trunk = self.trunk
        p0, _ = drv.commanded_wrist(ctx)
        self.q0 = door_q(ctx)
        self.e0 = np.asarray(p0, float) - np.asarray(arc_pose(self.c, self.q0, self.standoff).p, float)
        self.dirn = 1.0 if self.q_target >= self.q0 else -1.0
        qr = self.c["q_reach"]
        self.w1 = 0.0
        self.q_end = self.q_target
        if self.dirn > 0 and self.q_target > qr + math.radians(1.0):
            self.q_end = qr
            self.w1 = min(_coast_speed(self.door, qr, self.q_target + self.over), math.radians(70.0))
        self.phase, self.t_ph, self.q_ref, self.depth, self.so = "touch", ctx.t, self.q0, 0.0, self.standoff
        self.peak, self.F_touch, self.t_hit, self.q_hold = 0.0, None, None, None
        drv.track = _FnTrack(self.goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start", q=round(math.degrees(self.q0), 2), q_end=round(math.degrees(self.q_end), 1),
                 w1_dps=round(math.degrees(self.w1), 1), e0_mm=np.round(1e3 * self.e0, 1).tolist())

    def goal(self, t):
        P = arc_pose(self.c, self.q_ref, self.so - self.depth)
        return np.asarray(P.p, float) + self.e_w * self.e0, np.asarray(P.R, float)

    e_w = 1.0

    def step(self, ctx):
        from _lib import drawer_door as dd
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        u, q = ctx.t - self.t_ph, door_q(ctx)
        F = dd.hand_force_on(ctx, self.side, (DOOR, LEAF))
        self.peak = max(self.peak, F)
        lw = 1.0
        if self.phase == "touch":
            w = M.minjerk(min(1.0, u / self.T_touch))
            self.q_ref, self.so, self.e_w = q, self.standoff * (1.0 - w), 1.0 - w
            if u >= self.T_touch or F > 1.0:
                self.F_touch = F
                self.phase, self.t_ph, self.qp0, self.so_hit = "push", ctx.t, q, self.so
                d = self.q_end - q
                self.Tp = max(self.T, (1.6 * abs(d) / self.w1) if self.w1 > 0 else 0.0)
                ctx.mark(skill=self.name, event="push", q=round(math.degrees(q), 2), F_touch=round(F, 1), T=round(self.Tp, 2))
        elif self.phase == "push":
            tau, d, Tp = min(u, self.Tp), self.q_end - self.qp0, self.Tp
            a, b = (3 * d - self.w1 * Tp) / Tp ** 2, (self.w1 * Tp - 2 * d) / Tp ** 3
            qr = self.qp0 + a * tau ** 2 + b * tau ** 3
            k = float(np.clip((self.f_max - F) / max(self.f_max - self.f_set, 1e-6), 0.0, 1.0))
            self.q_ref = (min(qr, q + k * self.lead) if self.dirn > 0 else max(qr, q - k * self.lead))
            ww = M.minjerk(min(1.0, u / 0.4))
            self.so, self.e_w, self.depth = self.so_hit * (1.0 - ww), self.e_w * (1.0 - ww), self.press * ww
            done = (q - self.q_end) * self.dirn >= -math.radians(0.7) or u > Tp + 2.5
            if self.settle is not None and self.dirn < 0 and q <= self.settle:
                done = True
            if done:
                self.phase, self.t_ph, self.q_hold, self.w_end = "follow", ctx.t, self.q_ref, (self.w1 if u <= Tp + 0.05 else 0.0)
                ctx.mark(skill=self.name, event="follow", q=round(math.degrees(q), 2), F=round(F, 1), peak_N=round(self.peak, 1))
        elif self.phase == "follow":                       # decelerate behind the door (0.35 s), then off the face
            Td = 0.35
            tau = min(u, Td)
            self.q_ref = self.q_hold + self.dirn * self.w_end * (tau - 0.5 * tau ** 2 / Td)
            self.depth = self.press * (1.0 - M.minjerk(min(1.0, u / Td)))
            if u >= Td:
                self.phase, self.t_ph, self.q_hold = "back", ctx.t, self.q_ref
        elif self.phase == "back":
            self.q_ref, self.depth = self.q_hold, -self.retract * M.minjerk(min(1.0, u / 0.6))
            lw = 1.0 - M.minjerk(min(1.0, u / 0.6))
            if u >= 0.65:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(q), 2), peak_N=round(self.peak, 1),
                         F_touch=(None if self.F_touch is None else round(self.F_touch, 1)))
                drv.update(ctx)
                return Status.DONE
        if self.lean[0] or self.lean[1]:
            if self.phase == "touch":
                lw = M.minjerk(min(1.0, u / self.T_touch))
            for nme, v in SS.lean_targets(ctx, lw * self.lean[0], lw * self.lean[1]).items():
                ctx.cmd.set(nme, v)
        if int(round(ctx.t / ctx.dt)) % 12 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 2),
                     qr=round(math.degrees(self.q_ref), 2), F=round(F, 1))
        write(ctx, self.c["hq"])
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        drv.update(ctx)
        return Status.RUNNING


def arc_steps(ctx, side, q_target_deg, face, after=None, tag="arc", trunk=True, via=None, T_reach=1.6, **kw):
    """Reach (optionally round the free edge: via=True, default for the outer face) to a probed face point at a standoff,
    then ArcPush to q_target_deg. Returns (steps, last). The probe runs when the reach starts (door angle as measured)."""
    key = f"arc_{tag}"
    so = kw.get("standoff", 0.08)
    qt = math.radians(q_target_deg)
    via = (face == "outer") if via is None else via

    def cand(cc):
        return arc_probe(cc, side, face, door_q(cc), qt, trunk=trunk, key=key)

    def g_via(cc):
        c, q = cand(cc), door_q(cc)
        w = float(ctx.blackboard["door"].c.get("door_width", _GEN["r_bar"] + 0.04))
        c2 = dict(c, s=w + 0.05, n=(0.12 if face == "outer" else -0.14 - abs(c["n"])))
        return [arc_pose(c2, q, 0.0)]

    steps = []
    if via:
        steps.append(Step(f"{side}_{tag}_via", B.JointReach(side, g_via, None, T=1.4, grasp=(DOOR, LEAF), trunk=trunk),
                          lane=side, after=after))
        after = f"{side}_{tag}_via"
    steps += [Step(f"{side}_{tag}_reach", B.JointReach(side, lambda cc: [arc_pose(cand(cc), door_q(cc), so)], None, T=T_reach,
                                                      grasp=(DOOR, LEAF), trunk=trunk), lane=side, after=after),
              Step(f"{side}_{tag}_push", ArcPush(side, key, qt, trunk=trunk, **kw), lane=side, after=f"{side}_{tag}_reach")]
    return steps, f"{side}_{tag}_push"


EXIT_FN = None


def open_wide_steps(ctx, side="R", q_wide_deg=60.0, after=None, tol=0.03, **kw):
    """Bar pull (WrapPull); after the release the wrist goes round the free edge (Cartesian path in the door frame) to
    the standoff of the probed inner-face point; then ArcPush with follow-through to q_wide_deg. setup(ctx) first."""
    global EXIT_FN
    key, so, qt = "arc_wide", kw.get("standoff", 0.08), math.radians(q_wide_deg)

    def exit_fn(cc, pull, W, s0, n0, p0):
        q = door_q(cc)
        c = arc_probe(cc, side, "inner", q, qt, trunk=True, tol=tol, key=key)
        w = float(cc.blackboard["door"].c.get("door_width", _GEN["r_bar"] + 0.04))
        P = arc_pose(c, q, so)
        pull.rest, pull.hand_rest = (np.asarray(P.p, float), np.asarray(P.R, float)), dict(c["hq"])
        zz = 0.5 * (p0[2] + P.p[2])
        return [W(s0, n0 + 0.07, p0[2]), W(w + 0.13, 0.04, zz), W(w + 0.12, c["n"] - 0.12, P.p[2]), np.asarray(P.p, float)]

    EXIT_FN = exit_fn
    steps, last = open_steps(ctx, side, q_wide_deg=None, after=after)
    steps.append(Step(f"{side}_wide_push", ArcPush(side, key, qt, **kw), lane=side, after=last))
    return steps, f"{side}_wide_push"


def close_soft_steps(ctx, side="R", after=None, home=True, q_end_deg=1.5, **kw):
    """Outer-face ArcPush to q_end_deg with zero end speed (the catch finishes), then JointHome(trunk)."""
    kw.setdefault("settle_deg", q_end_deg + 0.5)
    steps, last = arc_steps(ctx, side, q_end_deg, "outer", after=after, tag="shut", **kw)
    if home:
        steps.append(Step(f"{side}_home", JointHome(side, trunk=True), lane=side, after=last, overlap_s=0.1))
        last = f"{side}_home"
    return steps, last


# ---- (opt-in): close a wide door by the bar it was opened with; lean hand-over between door skills --------------------
class BarPush(Skill):
    """Close (or re-position) the door with the wrap on its bar: from bg.via at the MEASURED angle the hand goes in
    and closes on the bar (zero speed at contact), then the wrist reference carries the bar along the arc to q_end,
    minimum jerk at rate_dps, never more than lead_deg ahead of the measured door (the lead shrinks to 0 between
    f_set and f_max N of hand force), radially free (the hinge sets the radius, as RADIAL_FREE); fingers open, hand
    backs off VIA_D. The hips lean against the sensed hand-load COP shift (share lean_k, both axes, low-passed,
    capped 40 mm) on top of `lean` m forward; the lean starts from blackboard "hd_lean" and is left there."""
    name = "bar_push"

    def __init__(self, side, q_end_deg=0.0, rate_dps=14.0, lead_deg=3.0, f_set=10.0, f_max=30.0, lean=0.0, lean_k=0.7,
                 trunk=True, key="bar_grip", done_deg=0.7, timeout_s=20.0):
        self.side, self.key, self.q_end, self.rate = side, key, math.radians(q_end_deg), math.radians(rate_dps)
        self.lead, self.f_set, self.f_max, self.lean0, self.lean_k = math.radians(lead_deg), float(f_set), float(f_max), float(lean), float(lean_k)
        self.trunk, self.done_tol = bool(trunk), math.radians(done_deg)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.bg = ctx.blackboard[self.key]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        Wv = drv.commanded_wrist(ctx)
        self.q_cmd = self.q0 = door_q(ctx)
        self.e_via = np.asarray(Wv[0], float) - np.asarray(self.bg.via(self.q_cmd).p, float)
        drv.keep_out = body_keep_outs(ctx, self.side)
        drv.trunk = self.trunk
        if self.trunk:
            ctx.kin.solve_defaults.setdefault("trunk_limit_deg", dict(TRUNK_LIM))
        self.s_in, self.rf_off, self.peak = 0.0, 0.0, 0.0
        self.l0 = tuple(ctx.blackboard.get("hd_lean", (0.0, 0.0)))
        self.ll, self.t0 = np.zeros(2), ctx.t
        self.phase, self.t_ph = "in", ctx.t
        drv.track = _FnTrack(self.goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start", q=round(math.degrees(self.q0), 2), e_via_mm=np.round(1e3 * self.e_via, 1).tolist())

    def rf_dir(self):
        door = self.bg.door
        r = door.at(door.p0, self.q_cmd) - door.piv
        r[2] = 0.0
        return unit(r)

    def goal(self, t):
        s = M.minjerk(self.s_in)
        G = self.bg.grip(self.q_cmd, back=VIA_D * (1.0 - s))
        return np.asarray(G.p, float) + (1.0 - s) * self.e_via + self.rf_off * self.rf_dir(), np.asarray(G.R, float)

    def step(self, ctx):
        from _lib import drawer_door as dd
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        u, q, bg = ctx.t - self.t_ph, door_q(ctx), self.bg
        F = dd.hand_force_on(ctx, self.side, (DOOR, LEAF))
        self.peak = max(self.peak, F)
        eff = 0.1
        if self.phase == "in":
            self.s_in = min(1.0, u / T_IN)
            self.q_cmd = q
            write(ctx, bg.q_app)
            if u >= T_IN:
                self.phase, self.t_ph = "close", ctx.t
        elif self.phase == "close":
            s1, s2 = M.minjerk(min(1.0, u / T_CLOSE)), M.minjerk(min(1.0, (u - 0.5 * T_CLOSE) / T_CLOSE))
            write(ctx, blend(blend(bg.q_app, bg.q_fing, s1), bg.q_grip, s2))
            eff = GRIP_EFFORT * s1
            if u >= 1.5 * T_CLOSE + 0.1:
                self.phase, self.t_ph, self.qp0 = "push", ctx.t, q
                self.q_cmd = q
                self.dirn = 1.0 if self.q_end >= q else -1.0
                self.Tp = max(0.8, 1.875 * abs(self.q_end - q) / self.rate)
                ctx.mark(skill=self.name, event="push", q=round(math.degrees(q), 2), T=round(self.Tp, 2))
        elif self.phase == "push":
            write(ctx, bg.q_grip)
            eff = GRIP_EFFORT
            i = ctx.info["link_names"].index("RightHand" if self.side == "R" else "LeftHand")
            e = float((np.asarray(ctx.obs["link_pos"][i], float) - np.asarray(self.goal(ctx.t)[0], float)) @ self.rf_dir())
            self.rf_off = float(np.clip(self.rf_off + ctx.dt / RF_TAU * e, -RF_MAX, RF_MAX))
            qp = self.qp0 + (self.q_end - self.qp0) * M.minjerk(min(1.0, u / self.Tp))
            k = float(np.clip((self.f_max - F) / max(self.f_max - self.f_set, 1e-6), 0.0, 1.0))
            self.q_cmd = max(qp, q - k * self.lead) if self.dirn < 0 else min(qp, q + k * self.lead)
            if (q - self.q_end) * self.dirn >= -self.done_tol or u > self.Tp + 3.0:
                self.phase, self.t_ph = "unload", ctx.t
                ctx.mark(skill=self.name, event="unload", q=round(math.degrees(q), 2), F=round(F, 1), peak_N=round(self.peak, 1))
        elif self.phase == "unload":
            w = M.minjerk(min(1.0, u / T_UNLOAD))
            self.q_cmd += min(1.0, ctx.dt / 0.1) * (q - self.q_cmd)
            write(ctx, bg.q_grip)
            eff = GRIP_EFFORT * (1.0 - 0.8 * w)
            if u >= T_UNLOAD:
                self.phase, self.t_ph = "open", ctx.t
        elif self.phase == "open":
            write(ctx, blend(bg.q_grip, bg.q_app, M.minjerk(min(1.0, u / T_OPEN))))
            if u >= T_OPEN + 0.05:
                self.phase, self.t_ph = "out", ctx.t
        elif self.phase == "out":
            write(ctx, bg.q_app)
            self.s_in = 1.0 - min(1.0, u / T_OUT)
            e_w = 1.0 - M.minjerk(self.s_in)
            self.e_via = self.e_via * 0.0 if e_w > 0 else self.e_via
            if u >= T_OUT + 0.05:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(q), 2), peak_N=round(self.peak, 1))
                drv.update(ctx)
                return Status.DONE
        xs = np.ravel(ctx.obs["extra"].get("stance_ext_shift", [0.0, 0.0]))[:2]
        if len(xs) == 2 and np.all(np.isfinite(xs)):
            self.ll += ctx.dt / LOAD_LEAN_TAU * (np.asarray(xs, float) - self.ll)
        w = M.minjerk(min(1.0, (ctx.t - self.t0) / 0.8))
        ap = float(np.clip(self.l0[0] + w * (self.lean0 - self.l0[0]) - self.lean_k * self.ll[0], -0.02, 0.045))
        ml = float(np.clip(self.l0[1] * (1.0 - w) - self.lean_k * self.ll[1], -LOAD_LEAN_MAX, LOAD_LEAN_MAX))
        ctx.blackboard["hd_lean"] = (ap, ml)
        for n, v in SS.lean_targets(ctx, ap, ml if ml else 1e-9).items():
            ctx.cmd.set(n, v)
        if int(round(ctx.t / ctx.dt)) % 12 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 2), qc=round(math.degrees(self.q_cmd), 2),
                     F=round(F, 1), rf=round(1e3 * self.rf_off, 1), lean_mm=[round(1e3 * ap), round(1e3 * ml)])
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", eff)
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        drv.update(ctx)
        return Status.RUNNING


class LeanRelax(Skill):
    """Ramp the lean left on blackboard "hd_lean" by WrapPull (CARRY_LEAN) / BarPush to (ap, ml) m over T s (claims nothing)."""
    name = "lean_relax"

    def __init__(self, T=1.2, ap=0.0, ml=0.0):
        self.T, self.to, self.claims, self.timeout_s = float(T), (float(ap), float(ml)), (), float(T) + 2.0

    def start(self, ctx):
        self.t0, self.l0 = ctx.t, tuple(ctx.blackboard.get("hd_lean", (0.0, 0.0)))

    def step(self, ctx):
        w = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        ap, ml = (self.l0[k] + w * (self.to[k] - self.l0[k]) for k in (0, 1))
        ctx.blackboard["hd_lean"] = (ap, ml)
        for n, v in SS.lean_targets(ctx, ap, ml if ml else 1e-9).items():
            ctx.cmd.set(n, v)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def bar_close_steps(ctx, side="R", after=None, home=True, T_reach=None, **kw):
    """Close the door from any angle the bar can be reached at (verified from 46-50 deg at the fridge stance): reach
    bg.via at the measured angle (trunk in the IK), BarPush to q_end_deg (default 0), JointHome(trunk) with the lean
    ramped out alongside. setup(ctx) first. Returns (steps, last)."""
    bg = ctx.blackboard["bar_grip"]
    steps = [Step(f"{side}_cl_reach", B.JointReach(side, lambda cc: [bg.via(door_q(cc))], bg.q_app, T=T_reach or 1.8, grasp=(DOOR,),
                                                  trunk=True), lane=side, after=after),
             Step(f"{side}_cl_push", BarPush(side, **kw), lane=side, after=f"{side}_cl_reach")]
    last = f"{side}_cl_push"
    if home:
        steps += [Step(f"{side}_cl_home", JointHome(side, trunk=True), lane=side, after=last, overlap_s=0.1),
                  Step(f"{side}_cl_relax", LeanRelax(), lane="watch", after=last)]
        last = f"{side}_cl_home"
    return steps, last


class ArmTuck(Skill):
    """Ramp the named actuator targets of one arm by `delta` rad over T s (minimum jerk) and leave them there, e.g. the
    idle arm swung forward while the trunk turns with a wide door pull (else that hand swings back into whatever
    stands behind the body: measured 30 N on a table = the stance lost). ArmTuck(side, {n: -d ...}) undoes it."""
    name = "arm_tuck"

    def __init__(self, side, delta, T=1.5, delay=0.0):
        self.side, self.delta, self.T, self.delay = side, dict(delta), float(T), float(delay)
        self.claims, self.timeout_s = (f"{side}_arm",), float(T) + delay + 2.0

    def start(self, ctx):
        self.t0, self.q0 = ctx.t + self.delay, commanded(ctx, list(self.delta))

    def step(self, ctx):
        w = M.minjerk(min(1.0, max(0.0, ctx.t - self.t0) / self.T))
        write(ctx, {n: q + w * self.delta[n] for n, q in self.q0.items()})
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING
