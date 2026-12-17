"""Reference plan for milk_to_fridge (ADL-020, standing), 2026-11-21, body v4.

Early status (2026-11-21): door stage only. The seal breaks (65-80 N, stance kept), but arm-only the door stalls at
8-11 deg (upper arm on the chest) and recloses (cam < 13 deg); with S36_TRUNK=1 S36_BKO=1 the fling reaches 30-40 deg/s
but the stance is lost after the release. Dev env knobs
(S36_STAGE, S36_TRUNK, S36_BKO, S36_BARH, S36_QREL, S36_LRUN, S36_TFLEX).

A scripted policy on the public skill library (button.JointReach, the ArmDriver, the hand layer's wrap shape,
standing.tilt_pose, hinge.ContactGuard's rule) plus plan-local skills (API.md 10.4), patterned on open_sliding_door's
WrapSlide. It reads only `info` / `obs` and the policy's private kinematic copy (ctx.kin): no simulator state,
no glue.

    python reference/run_ref.py milk_to_fridge reference/milk_to_fridge/plan.py <out>

The person stands at the counter's end, the refrigerator to the right. The right hand
1. reaches (plan-time IK, joint space) to a via in front of and right of the door's vertical bar, the wrap preshape
   open, moves in along the palm normal until the curled fingers are behind the bar, closes the fingers, then the
   thumb (a power grip);
2. pulls the door open along its arc: the reference (door angle q_cmd) advances at a minimum-jerk speed ramp and leads
   the measured door angle (obs extra fridge_door_q) by a bounded lead that grows while the seal holds (the gasket's
   breakaway) and shrinks once the door moves; the grip keeps a fixed world azimuth (the hand rolls round the bar as
   the door turns, as a person's grip does); NetGuard (net hand force along the arc tangent + stance margin) gates it;
3. at the release angle the fingers open and the hand backs straight off the bar; the door stays (hinge friction);
4. ... (carton, close: next stages).
"""
from __future__ import annotations

import math
import os

# 2026-11-24: the settings of the tuned dev runs (incl. the trunk box / retreat) as DEFAULTS.
# The knobs below are read through os.environ further down; setdefault keeps them overridable for development.
_DEFAULTS = {
    'CL_MODE': 'arc',          # close = flat right hand on the door's outer face above the bar (hingedoor.ArcPush)
    'CL_TR': '0.8',            # joint reach to the standoff pose over the contact, then a straight 8 cm touch (zero force at contact)
    'CL_TT': '0.7',
    'CL_MG': '0.12,0.08,0;0.12,0.12,0;0.08,0.08,0;0.08,0.12,0;0.12,0.08,-0.1;0.12,0.12,-0.1;0.08,0.10,-0.2;0.12,0.08,0,0,1;0.12,0.08,-0.1,0,1;0.12,0.08,0,-1,1;0.12,0.16,-0.1,-1,1;0.16,0.0,0;0.2,0,-0.1',   # close via searched in the door frame at the measured angle
    'CL_SYNC': '1',            # drop the arm driver's stale joint targets at the push's start (they were the pull's: arm + trunk jumped)
    'CL_TKR': '8',             # deg/s per trunk joint toward neutral during the push
    'CT_RVT': '1',             # carton reach vias on a trunk RAMP (free-trunk vias twisted it to -37 deg and back: chest on arm 83-95 N)
    'HU_PTS': '0.01,0.065,0.03;0.10,0.06,0.0;0.16,-0.08,-0.15',   # way home from the measured wrist: back out, along the leaf, past the free edge
    'HU_TRK': '8',
    'HU_ROTD': '0.3',
    'HM_HB0': '0.3',
    'HM_HB1': '0.6',
    'CL_CAND': '0.66,1.36;0.70,1.36;0.62,1.36',
    'CT_ALONG': '0.003',
    'CT_BX': '-0.625',
    'CT_BY': '-0.003',
    'CT_CART': '1',
    'CT_CV': '0.30,-0.05,1.19,0.3;0.30,-0.15,1.07,0.8',
    'CT_DEPTH': '0.04',
    'CT_EBOX': '-1,5,2.7',
    'CT_EG': '0.6',
    'CT_ENT': '-0.20,0.008',
    'CT_ENTN': '2',
    'CT_ES': '0.45',
    'CT_ESET': '0.2',
    'CT_EY': '0.03',
    'CT_FING': '3',
    'CT_GRIP': '1.0',
    'CT_GYAW': '0',
    'CT_HOV2': '0.09',
    'CT_HOVER': '0.112',
    'CT_INN': '14',
    'CT_KN': '1',
    'CT_KOUP': '1',
    'CT_KOX': 'fridge_door',
    'CT_LEAN': '3',
    'CT_LG': '0.6',
    'CT_LIFTZ': '1.21',
    'CT_MVN': '0.008',
    'CT_MVS': '0.04',
    'CT_PRE': '0.12',
    'CT_RETV': '0.08,0.03,-0.14',
    'CT_RV': '0.27,-0.10,1.16;0.22,-0.02,1.32',
    'CT_SEEK': '1',
    'CT_SF': '1.5',
    'CT_SG': '2',
    'CT_SQ': '0.03',
    'CT_SSTOP': '0.05',
    'CT_SUB': '3',
    'CT_TC': '3.5',
    'CT_TCAP': '56',
    'CT_TE': '2.0',
    'CT_TILT': '-55',
    'CT_TIP': '0',
    'CT_TIPAX': 'x',
    'CT_TL': '1.8',
    'CT_TLIM': '6,15,3',
    'CT_TOL1': '0.007',
    'CT_TOL2': '0.006',
    'CT_TTIP': '2.0',
    'CT_VERT': '1',
    'CT_W': '0.04',
    'CT_YG': '0.6',
    'CT_YOFF': '0.03',
    'CT_ZOFF': '0.04',
    'HM_AZ': '-30',
    'HM_CATCH': '1',
    'HM_LB': '0.008',
    'HM_QEND': '27.5',         # with the trunk in the pull (HU_TQ / HU_TRKQ) and the joint-space way home (HX_JH)
    'HX_JH': '1', 'HX_BOA': '1', 'HX_BO': '0.045', 'HU_TQ': '12', 'HU_TRKQ': '5',
    'HM_TBOX': '2',
    'HM_TILT': '40',
    'HM_WCN': '-0.15',
    'HM_WCS': '0.90',
    'HM_WCZ': '1.02',
    'HM_WDN': '0.10',
    'HM_WDS': '0.88',
    'HM_WDZ': '1.10',
    'HM_WEN': '-0.02',
    'HM_WES': '0.93',
    'HM_WEZ': '1.08',
    'HM_WON': '0.06',
    'HM_WOS': '0.05',
    'HU_MEAS': '1',
    'HU_PDELAY': '0',
    'HU_REL': '1',
    'HU_SIMPLE': '1',
    'HU_WP2': '0.10,0.08,-0.14',
    'S36_TRUNK': '0',
    'S57_MLK': '1',
    'S57_NOMG': '1',
}
_DEFAULTS.update({                 # 2026-11-24: bounded-trunk carry + the close by the door's bar
    'CT_TC': '5.5', 'CT_EBS': '1.5', 'CT_ENT': '-0.14,0.008', 'CT_TBOX': '-3.3,10,6.7,5', 'CT_CRT': '1', 'CT_LEAN': '0.5', 'CT_BY': '0.0',
    'CT_DEPTH': '0.06', 'CT_LIFTZ': '1.30', 'CT_CV': '0.31,0.00,1.29,0.3;0.40,-0.16,1.07,0.8',
    'DE_BAR': '1',             # close: home, the pull's way home in reverse (BarReturn), open hand on the bar (BarNudge), the cam shuts
    'DE_TR': '1.5', 'DE_TH': '1.3',
    'CT_TR': '2.7', 'DE_RAB': '30', 'DE_RABP': '1.8',   # reach to the carton: slower, elbow out (upper arm on the chest 130 N -> 61 N)
})
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)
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
STAGE = int(os.environ.get("S36_STAGE", "9"))      # dev knob

# ---- door bar grip (right hand): the hand layer's wrap for the 25 mm bar ----
BAR_H = float(os.environ.get("S36_BARH", "0.15"))  # m: palm contact this far up the bar from its root (bar 0.95-1.25 m: its middle, 1.10 m)
TILT = float(os.environ.get("HM_TILT", "40"))  # a probe: tilt 40 / az -30 + trunk solves q 15-28                # deg: fingers below horizontal (standing.tilt_pose)
AZ = float(os.environ.get("HM_AZ", "-30"))                 # deg (world, the wrap's palm-contact azimuth about the bar), held FIXED while the door turns:
                           # a probe (v4, clavicle cost, door-leaf keep-out 4 mm): tilt 20 / az -60 solves
                           # 0.1-0.2 mm at q 0-30 deg (4.3 at 35), fingers 18-26 mm off the leaf; a door-rigid grip
                           # (az + q) leaves the reach after 10-20 deg (fingers into the leaf / upper arm into the trunk)
STANDOFF = 0.012           # m: the grip pose backed off along the approach (open_sliding_door's value for the same shape)
A_APP, A_GRIP = 0.0, 1.20  # wrap aperture approaching / held (open_sliding_door's)
THUMB_OUT = 0.60           # rad: thumb CMC abduction added while the fingers pass behind the bar (open_sliding_door's)
VIA_D = 0.07               # m: the reach ends this far back along the approach (palm normal); then straight in
T_RREACH = 1.3             # s
T_IN = 0.8                 # s
T_CLOSE = 0.45             # s
GRIP_EFFORT = 0.25         # chosen: grip channel effort while pulling (open_sliding_door 0.15 at 20-30 N; the seal needs ~50-60 N)
RATE = float(os.environ.get("HM_RATE", "30"))                # deg/s: cap of the reference's speed (the coast rule below lets go well before)
T_ACC = 0.6                # s: minimum-jerk ramp to RATE
LEAD0, LEAD1, T_LEAD = 2.0, float(os.environ.get("HM_LEAD1", "7")), 1.5   # deg: the reference's lead over the measured door while the seal holds grows
                           # LEAD0 -> LEAD1 over T_LEAD (the arm's pull ramps up to the breakaway, ~50-60 N)
LEAD_RUN = float(os.environ.get("S36_LRUN", "6"))             # deg: lead once the door has moved > 2 deg
Q_CMD_MAX = float(os.environ.get("HM_QEND", "27"))           # deg: the reference never goes past this (past ~11 deg the hand at the bar is level
                           # with the chest and the upper arm meets it, so the door is swung, not carried, to E1)
Q_TARGET = 32.0            # deg: let go once the predicted coast (cam, friction, damping, leaf inertia from the
                           # constants) ends here (E1 >= 25 deg; the bin reach is A at 25-30 deg, B at 40)
Q_REL_MIN, Q_REL = 5.0, float(os.environ.get("S36_QREL", "99"))   # deg: the let-go comes no earlier / no later than this
F_CAP, F_HARD = 75.0, 110.0  # N: NetGuard on the hand's net force along the arc (C4 full <= 72 N; seal ~50-60 N)
T_LETGO = float(os.environ.get("HM_TLETGO", "0.8"))             # s
BACK = 0.10                # m: the let-go moves the hand this far toward the hinge and the person (out of the bar's path)
RIDE = 6.0                 # deg: while the fingers open the hand rides on with the bar at most this far
T_UNLOAD = float(os.environ.get("HM_TUNL", "0.3"))            # s: before the fingers open, the reference sits on the measured door (no lead: the pull
                           # fades, so the body is not released from a 30-40 N pull at once)
TRUNK_LIM = {"flex": float(os.environ.get("S36_TFLEX", "3")), "rot": float(os.environ.get("HM_TROT", "25")), "lat": 3.0}   # deg: the pull may turn
                           # the chest toward the door (unbounded, the trunk leaned back and the stance was lost)
CARRY = os.environ.get("HM_CARRY", "1") == "1"   # carry the door to Q_CMD_MAX (no fling)
BAL = os.environ.get("HM_BAL", "1") == "1"        # balance-aware pull (WrapPull.balance)
LEAN_BACK = float(os.environ.get("HM_LB", "0.015"))   # m: APA lean back before the pull
LEAN_CAP = 0.045           # m: the catch lean never exceeds this
CATCH = os.environ.get("HM_CATCH", "1") == "1"
CATCH_K = float(os.environ.get("HM_CATCHK", "1.0"))   # share of the COM's offset from the reference taken into the lean
T_DECAY = float(os.environ.get("HM_TDECAY", "1.6"))   # s
ML_K = float(os.environ.get("S57_MLK", "0"))   # share of the sideways COM offset taken into a sideways lean at the breakaway
ML_DECAY = float(os.environ.get("S57_MLDECAY", "1.6"))
T_OPEN = 0.3               # s: release: fingers open with the wrist still
T_OUT = 0.6                # s: then back off along the approach (reverse of "in")
TRUNK_LATE = os.environ.get("HM_TLATE", "0") == "1"   # the trunk joins the per-tick IK only after the breakaway
CLR_E, CLR_N, T_CLR = float(os.environ.get("HM_CLRE", "0.15")), 0.04, 0.6   # m, m, s: after the back-off
                           # the hand moves past the free edge (and off the outer face) before the joint-space home
T_HOME = 1.6               # s
# ---- release path round the free edge + absolute trunk box ----
PATH = os.environ.get("HM_PATH", "1") == "1"     # the hand's way home: Cartesian waypoints in the door frame
T_PATH = float(os.environ.get("HM_TPATH", "2.4"))  # s: whole path, one minimum-jerk time scaling over its arc length
# wrist waypoints (s along the leaf from the hinge, n out of the outer face, z) after the start (the grip):
# back off while the fingers open, down beside the outer face (the arm hangs), past the free edge, across the leaf's
# plane beyond the edge, then the start wrist (rest)
WP_OUT = (float(os.environ.get("HM_WOS", "0.02")), float(os.environ.get("HM_WON", "0.06")), float(os.environ.get("HM_WOZ", "0.0")))          # ds, dn, dz from the grip
WP_DOWN = (float(os.environ.get("HM_WDS", "0.76")), float(os.environ.get("HM_WDN", "0.13")), float(os.environ.get("HM_WDZ", "0.98")))
WP_EDGE = (float(os.environ.get("HM_WES", "0.86")), float(os.environ.get("HM_WEN", "0.08")), float(os.environ.get("HM_WEZ", "0.95")))
WP_CROSS = (float(os.environ.get("HM_WCS", "0.83")), float(os.environ.get("HM_WCN", "-0.06")), float(os.environ.get("HM_WCZ", "0.92")))
HB0, HB1 = float(os.environ.get("HM_HB0", "0.12")), float(os.environ.get("HM_HB1", "0.45"))   # path share: hand -> rest shape
ROT_K = float(os.environ.get("HM_ROTK", "2.0"))   # the hand's turn to the rest orientation ends at path share 1 / ROT_K
PATH_NOUPPER = os.environ.get("HM_NOUPPER", "0") == "1"   # drop the upper-arm vs chest keep-out on the way home
PATH_QNOM = os.environ.get("HM_QNOM", "0") == "1"         # pull the per-tick IK toward the start arm posture on the way home
U_TRUNK = float(os.environ.get("HM_UTRUNK", "0.55"))   # path share after which the trunk box shrinks to the start posture
TBOX_MODE = os.environ.get("HM_TBOX", "2")      # 0 off, 1 box from the start, 2 box only from the release (from where the trunk is)
TBOX = TBOX_MODE != "0"   # absolute trunk box for the per-tick IK (the relative trunk_limit_deg creeps)
TB_ROT = float(os.environ.get("HM_TBROT", "12"))   # deg per segment toward the door (right, -)
TB_LAT, TB_FLEX = float(os.environ.get("HM_TBLAT", "3")), float(os.environ.get("HM_TBFLEX", "3"))
T_REST = 1.5               # s
HU_REL = os.environ.get("HU_REL", "0") == "1"      # thumb-first release (thumb off the bar's front during the unload)
HU_ZL = os.environ.get("HU_ZL", "0") == "1"        # at the unload the reference moves onto the measured door (+ HU_ZLEAD)
HU_ZLEAD = float(os.environ.get("HU_ZLEAD", "0.5"))
HU_MEAS = os.environ.get("HU_MEAS", "0") == "1"    # at the unload the wrist reference = the MEASURED wrist (no spring on the bar)
HU_WP2 = tuple(float(x) for x in os.environ["HU_WP2"].split(",")) if os.environ.get("HU_WP2") else None   # extra (ds, dn, dz) after WP_OUT
HU_SIMPLE = os.environ.get("HU_SIMPLE", "0") == "1"
HU_ROTD = float(os.environ.get("HU_ROTD", "0"))    # the hand starts to turn only after this share of the path (fingers clear of the bar first)
HU_TRK = float(os.environ.get("HU_TRK", "0"))      # deg per spinal joint of rotation toward the door on the way home (0 = arm only)
HU_TRKL = float(os.environ.get("HU_TRKL", "1"))    # deg per spinal joint of flexion / side lean on the way home
HU_FIST = float(os.environ.get("HU_FIST", "0"))    # share of the bar grip's curl the fingers take between path shares HU_FS0..HU_FS1
HU_FS0, HU_FS1 = float(os.environ.get("HU_FS0", "0.08")), float(os.environ.get("HU_FS1", "0.22"))
HU_TRKQ = float(os.environ.get("HU_TRKQ", os.environ.get("HU_TRK", "0")))   # the trunk's turn allowance in the PULL (past HU_TQ); HU_TRK = way home
HU_TQ = float(os.environ.get("HU_TQ", "0"))        # deg of door angle past which the trunk joins the pull's IK (0 = only on the way home)
HU_UM = float(os.environ.get("HU_UM", "0"))        # m, upper arm vs chest keep-out margin late in the pull (0 = off, library 5 mm)
HU_UQ0, HU_UQ1 = float(os.environ.get("HU_UQ0", "6")), float(os.environ.get("HU_UQ1", "16"))   # deg of door angle: the margin ramps in
HX_JH = os.environ.get("HX_JH", "0") == "1"        # way home = back out along the leaf's outer normal, then a JOINT-space blend to rest
HX_BO, HX_TBO = float(os.environ.get("HX_BO", "0.06")), float(os.environ.get("HX_TBO", "0.6"))   # m, s: the back-out
HX_BOS = float(os.environ.get("HX_BOS", "0"))      # m: the back-out's share along the leaf toward its free edge
HX_TJ = float(os.environ.get("HX_TJ", "1.8"))      # s: least duration of the joint blend (longer if the trunk would exceed HX_TRATE)
HX_TRATE = float(os.environ.get("HX_TRATE", "8"))  # deg/s per trunk joint
HX_CLR, HX_BAND = float(os.environ.get("HX_CLR", "0.05")), float(os.environ.get("HX_BAND", "0.03"))   # m: least distance past the free edge; slab edge
HX_CLRB = float(os.environ.get("HX_CLRB", "0.015"))  # m: least distance of the finger points to the bar's surface on the way
HX_SEARCH = os.environ.get("HX_SEARCH", "1") == "1"
HX_VIA = os.environ.get("HX_VIA", "")              # optional joint-space via "name=deg,...": offsets added as a sin^2 bump over the blend
HU_PDELAY = float(os.environ.get("HU_PDELAY", "0"))  # s: the path waits this long after the fingers start to open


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


AZ0, TILT0 = float(os.environ.get("HM_AZ0", "-60")), float(os.environ.get("HM_TILT0", "20"))   # approach / breakaway grip
QB0, QB1 = float(os.environ.get("HM_QB0", "6")), float(os.environ.get("HM_QB1", "16"))   # deg: the grip rolls from
                           # (AZ0, TILT0) to (AZ, TILT) as the door goes QB0 -> QB1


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
        if os.environ.get("S36_BKO", "1") == "1":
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
        mgk = {} if os.environ.get("S57_NOMG", "0") != "1" else {"margin_soft": -0.5, "margin_hard": -1.0}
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
        if getattr(self, "jh", None) is not None:
            p0, R0, no, t0 = self.jh
            ed = np.array([no[1], -no[0], 0.0])           # along the leaf, away from the hinge (the open fingers slide off the bar)
            return p0 + M.minjerk(min(1.0, max(0.0, (t - t0) / HX_TBO))) * (HX_BO * no + HX_BOS * ed), R0
        if getattr(self, "path", None) is not None:
            return self.path_pose(t)
        if getattr(self, "hold", None) is not None:
            return self.hold
        s = M.minjerk(self.s_in)
        G = self.bg.grip(self.q_cmd, back=VIA_D * (1.0 - s))
        p = np.asarray(G.p, float) + (1.0 - s) * self.e_via
        if self.letgo_d:
            p = p + self.letgo_d * self.clr
        return p, np.asarray(G.R, float)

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
            if not self.moved and q - self.q0_pull(q) > math.radians(2.0):
                self.moved = True
                if self.trunk:
                    drv.trunk = True
                ctx.mark(skill=self.name, event="breakaway", q=round(math.degrees(q), 2), F=round(self.guard.F, 1),
                         peak=round(self.guard.peak, 1))
            if HU_TQ > 0 and HU_TRK > 0 and not self.trunk and not getattr(self, "trunk_home", False) and q > math.radians(HU_TQ):
                init = ctx.info["init_targets"]             # past HU_TQ deg the trunk may turn toward the door (the bar is behind the frontal
                self.tq0 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in TRUNK_J}   # plane: the arm alone presses on the chest)
                self.tbox = {n: ((q0 - math.radians(HU_TRKQ), q0 + math.radians(1.0)) if n.endswith("_rot") else
                                 (q0 - math.radians(HU_TRKL), q0 + math.radians(HU_TRKL))) for n, q0 in self.tq0.items()}
                drv.trunk = True
                drv.trunk_bounds = dict(self.tbox)
                self.trunk_home = True
                ctx.mark(skill=self.name, event="trunk_on", q=round(math.degrees(q), 2))
            if HU_UM > 0 and drv.keep_out and q > math.radians(HU_UQ0):   # the upper arm's clearance off the chest grows as the bar
                import dataclasses                                           # comes toward the body (5 mm let the arm rub the chest from 19 deg)
                w_ = M.minjerk(min(1.0, (q - math.radians(HU_UQ0)) / math.radians(max(HU_UQ1 - HU_UQ0, 1e-3))))
                drv.keep_out = [dataclasses.replace(k, margin=0.005 + w_ * (HU_UM - 0.005)) if getattr(k, "name", "") == "body_upper"
                                and dataclasses.is_dataclass(k) else k for k in drv.keep_out]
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
        elif self.phase == "open" and HX_JH:
            if getattr(self, "jh", None) is None:
                iH = ctx.info["link_names"].index("RightHand")
                no = np.array([math.sin(q), -math.cos(q), 0.0])
                self.jh = (np.asarray(ctx.obs["link_pos"][iH], float).copy(), quat_R(np.asarray(ctx.obs["link_quat"][iH], float)), no, ctx.t + HU_PDELAY)
                if os.environ.get("HX_BOA", "0") == "1":    # back out against the grip's approach direction (out of the leaf and up)
                    self.jh = (self.jh[0], self.jh[1], -unit(self.bg.sh.approach_dir(self.jh[1])), self.jh[3])
                ctx.mark(skill=self.name, event="jh_out", q=round(math.degrees(q), 2), p=np.round(self.jh[0], 3).tolist())
            write(ctx, blend(bg.q_fing if HU_REL else bg.q_grip, bg.q_app, M.minjerk(min(1.0, u / T_OPEN))))
            if u >= HU_PDELAY + HX_TBO + 0.05:
                self.jh_start(ctx, drv)
                ctx.blackboard["de_jh"] = (dict(self.jq0), dict(self.jq1), dict(self.jvia), float(self.jh_T), float(q),
                                           dict(getattr(self, "tbox", {}) or {}))     # the bar close replays this way home in reverse
                self.set_phase(ctx, "jhome")
        elif self.phase == "jhome":
            w = M.minjerk(min(1.0, u / self.jh_T))
            tg = blend(self.jq0, self.jq1, w)
            for n, d in self.jvia.items():
                tg[n] += d * math.sin(math.pi * w) ** 2
            write(ctx, tg)
            if u >= self.jh_T + 0.1:
                drv.targets, drv.vel = {}, {}
                drv.trunk = False
                ctx.mark(skill=self.name, event="released", q=round(math.degrees(q), 2), F=round(self.guard.F, 1))
                return Status.DONE
        elif self.phase == "open" and PATH:
            if getattr(self, "path", None) is None:
                self.make_path(ctx)
                if self.trunk and TBOX_MODE == "2":
                    cur = commanded(ctx, list(TRUNK_J))
                    self.tbox = {n: (min(cur[n], self.tq0[n]) - math.radians(0.5), max(cur[n], self.tq0[n]) + math.radians(0.5))
                                 for n in TRUNK_J}
                    drv.trunk_bounds = dict(self.tbox)
                if HU_TRK > 0 and not self.trunk:           # the trunk may turn a little toward the door for the way home only
                    init = ctx.info["init_targets"]         # (the wrist is behind the frontal plane: the arm alone is 20 mm short and wedges on the chest)
                    self.tq0 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in TRUNK_J}
                    self.tbox = {n: ((q0 - math.radians(HU_TRK), q0 + math.radians(1.0)) if n.endswith("_rot") else
                                     (q0 - math.radians(HU_TRKL), q0 + math.radians(HU_TRKL))) for n, q0 in self.tq0.items()}
                    drv.trunk = True
                    drv.trunk_bounds = dict(self.tbox)
                    self.trunk_home = True
                if PATH_NOUPPER and drv.keep_out:
                    drv.keep_out = [k for k in drv.keep_out if getattr(k, "name", "") != "body_upper"]
                if PATH_QNOM:
                    init = ctx.info["init_targets"]
                    drv.q_nom = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]])
                                 for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_")
                                 and any(j in n for j in ("clav", "shoulder", "elbow", "pron", "wrist"))}
            uu = min(1.0, max(0.0, (u - HU_PDELAY) / T_PATH))
            hq = blend(bg.q_fing if HU_REL else bg.q_grip, bg.q_app, M.minjerk(min(1.0, u / T_OPEN)))
            if HU_FIST > 0:                               # a loose fist once backed out of the bar (open fingers pass it by ~1 cm)
                hq = blend(hq, blend(bg.q_app, bg.q_grip, HU_FIST), M.minjerk(min(1.0, max(0.0, (uu - HU_FS0) / (HU_FS1 - HU_FS0)))))
            write(ctx, blend(hq, self.hand_rest, M.minjerk(min(1.0, max(0.0, (uu - HB0) / (HB1 - HB0))))))
            if (self.trunk or getattr(self, "trunk_home", False)) and TBOX and uu > U_TRUNK:
                w = M.minjerk(min(1.0, (uu - U_TRUNK) / max(1.0 - U_TRUNK, 1e-3)))
                eps_ = math.radians(0.02 if getattr(self, "trunk_home", False) else 0.5)   # the borrowed trunk goes back to the start exactly
                drv.trunk_bounds = {n: (lo + w * (self.tq0[n] - eps_ - lo),
                                        hi + w * (self.tq0[n] + eps_ - hi)) for n, (lo, hi) in self.tbox.items()}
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
        if self.phase != "jhome":
            drv.update(ctx)
        return Status.RUNNING

    def jh_start(self, ctx, drv):
        """Joint-space way home (arm, hand, trunk -> start posture), trunk rate capped. Plan-time check of the
        forearm / wrist / finger path against the leaf's free edge (door frame at the measured angle, forward kinematics
        of the blend); if a point passes the leaf's plane nearer than HX_CLR to the free edge, a joint-space via (a
        sin^2 bump on shoulder / elbow / wrist, the smallest that clears) is added."""
        import itertools
        arm = ("clav", "shoulder", "elbow", "forearm", "wrist", "thumb", "index", "middle", "ring", "little")
        names = [n for n in ctx.info["actuator_names"] if (n.startswith(f"{self.side}_") and n.split("_")[1] in arm) or n in TRUNK_J]
        init = ctx.info["init_targets"]
        self.jq1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.jq0 = commanded(ctx, names)
        dmax = max(abs(self.jq1[n] - self.jq0[n]) for n in TRUNK_J)
        self.jh_T = max(HX_TJ, 1.875 * math.degrees(dmax) / HX_TRATE)
        self.jvia = {}
        qd = door_q(ctx)
        door = self.bg.door
        ed, no = np.array([-math.cos(qd), -math.sin(qd), 0.0]), np.array([math.sin(qd), -math.cos(qd), 0.0])
        wd = float(door.c.get("door_width", 0.756))
        k = ctx.kin
        bodies = ["RightForeArm", "RightHand"] + [f"RightHand{f}{i}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for i in (2, 3, 4)]
        bodies = [b for b in bodies if b in ctx.info["link_names"]]
        ws = [float(M.minjerk(w)) for w in np.linspace(0.0, 1.0, 21)]

        def clearance(via, full=False):
            """least (s - door width) over the points while they are in the leaf's slab (n in -0.10 .. HX_BAND)"""
            c, cb, rows = 9.0, 9.0, []
            for w in ws:
                tg = blend(self.jq0, self.jq1, w)
                for n, d in via.items():
                    tg[n] += d * math.sin(math.pi * w) ** 2
                k.sync(ctx.obs["mj_qpos"]); k.set_commanded(tg); k._fk()
                P = [np.asarray(k.body_pose(b).p, float) - door.piv for b in bodies]
                P.append(0.5 * (P[0] + P[1]))
                sn = [(float(p @ ed), float(p @ no)) for p in P]
                for s_, n_ in sn:
                    if -0.10 < n_ < HX_BAND:
                        c = min(c, s_ - wd)
                if w > 0.02:                                # the bar (a vertical rod at sb, nb): fingers pass it, not through it
                    cb = min(cb, min(math.hypot(s_ - sb, n_ - nb) for s_, n_ in sn[2:-1]) - rb)
                rows.append([round(sn[1][0], 3), round(sn[1][1], 3), round(float(P[1][2] + door.piv[2]), 3), round(min(x[1] for x in sn[2:-1]), 3),
                             round(sn[bodies.index("RightHandMiddle4")][0], 3), round(sn[bodies.index("RightHandMiddle4")][1], 3)])
            return (c, cb, rows) if full else (c, cb)

        try:
            pb = door.at(door.p0, qd) - door.piv
            sb, nb, rb = float(pb @ ed), float(pb @ no), float(door.c["handle"]["radius"])
            c0, b0, rows = clearance({}, True)
            best, c1, b1 = {}, c0, b0
            if HX_VIA:
                best = {kv.split("=")[0]: math.radians(float(kv.split("=")[1])) for kv in HX_VIA.split(",")}
                c1, b1, rows = clearance(best, True)
            elif (c0 < HX_CLR or b0 < HX_CLRB) and HX_SEARCH:
                S = self.side
                # no extra shoulder extension (the upper arm would press on the chest: 81 N) and no adduction: elbow out
                grid = {f"{S}_shoulder_flex": (0, 15), f"{S}_shoulder_abd": (0, 12, 25), f"{S}_shoulder_rot": (-25, -12, 0, 12, 25),
                        f"{S}_elbow_flex": (-25, -12, 0, 12, 25), f"{S}_wrist_flex": (0, 30), "fist": (0, 35)}
                fist = [n for n in names if n.split("_")[1] in ("index", "middle", "ring", "little") and n.endswith(("mcp_flex", "curl"))]
                cands = []
                for combo in itertools.product(*grid.values()):
                    via = {n: math.radians(v) for n, v in zip(grid, combo) if v and n != "fist"}
                    if combo[-1]:
                        via.update({n: math.radians(combo[-1]) for n in fist})
                    cc = clearance(via)
                    cands.append((min(cc[0] - HX_CLR, cc[1] - HX_CLRB, 0.0), -sum(abs(v) for v in combo), via))
                _, _, best = max(cands, key=lambda x: (round(x[0], 3), x[1]))       # clears both, else the best; then the smallest via
                c1, b1, rows = clearance(best, True)
            k.sync(ctx.obs["mj_qpos"])
            self.jvia = best
            ctx.mark(skill=self.name, event="jh_check", q=round(math.degrees(qd), 2), T=round(self.jh_T, 2), wd=wd,
                     trunk_d_deg=round(math.degrees(dmax), 1), clr0=round(c0, 3), clr=round(c1, 3), bar0=round(b0, 3), bar=round(b1, 3), bar_sn=[round(sb, 3), round(nb, 3), rb],
                     via={n: round(math.degrees(v)) for n, v in best.items()}, wrist_s_n_z_fingermin_n_mid4_s_n=rows[::2])
        except Exception as e:                          # the check is a report only
            k.sync(ctx.obs["mj_qpos"])
            ctx.mark(skill=self.name, event="jh_check", err=repr(e)[:300])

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
            self.ml = self.ml_bk * (1.0 - M.minjerk(min(1.0, (ctx.t - self.t_bk) / ML_DECAY)))
        for n, v in SS.lean_targets(ctx, self.lean, getattr(self, "ml", 0.0)).items():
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
        if os.environ.get("HU_PTS"):                   # way home round the free edge from the MEASURED wrist: (ds, dn, dz) per point in the
            iH = ctx.info["link_names"].index("RightHand")    # door's frame as it stands (the old p0 was the hold of 0.3 s before: 3 cm off)
            p0 = np.asarray(ctx.obs["link_pos"][iH], float).copy()
            R0 = quat_R(np.asarray(ctx.obs["link_quat"][iH], float))
            s0, n0 = float((p0 - piv) @ ed), float((p0 - piv) @ no)
            a_dir = unit(self.bg.sh.approach_dir(R0))
            ctx.mark(skill=self.name, event="appr", a_sn=[round(float(a_dir[:2] @ ed[:2]), 3), round(float(a_dir[:2] @ no[:2]), 3), round(float(a_dir[2]), 3)],
                     Rx=np.round(R0[:, 0], 2).tolist(), Ry=np.round(R0[:, 1], 2).tolist(), Rz=np.round(R0[:, 2], 2).tolist(), sn0=[round(s0, 3), round(n0, 3)])
            pts = [p0] + [W(s0 + a_, n0 + b_, p0[2] + c_) for a_, b_, c_ in
                          (tuple(float(v) for v in t_.split(",")) for t_ in os.environ["HU_PTS"].split(";"))] + [np.asarray(self.rest[0], float)]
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
        ur = min(1.0, max(0.0, ROT_K * (u - HU_ROTD)))                       # the hand turns early (fingers down by the time it descends)
        R = self.path_slerp([ur]).as_matrix()[0]
        return p, R

    def q0_pull(self, q):
        if not hasattr(self, "_q0p"):
            self._q0p = q
        return self._q0p


# ---- carton + close constants ----
CT_TILT = float(os.environ.get("CT_TILT", "-40"))     # deg: top pinch approach tilt about the pinch axis (probe: wrist toward -x)
CT_DEPTH = float(os.environ.get("CT_DEPTH", "0.08"))  # m: pads this far below the carton's gable top
CT_BX = float(os.environ.get("CT_BX", "-0.62"))       # door-frame x of the carton centre in bin0 (bin's free-edge end -0.681)
CT_HOVER = float(os.environ.get("CT_HOVER", "0.10"))  # m: base over the bin floor at the end of the carry (lip 0.08 + 2 cm)
CT_APEX = float(os.environ.get("CT_APEX", "0.06"))
CT_PRE = float(os.environ.get("CT_PRE", "0.06"))
CT_RETREAT = float(os.environ.get("CT_RETREAT", "0.05"))
CT_TRUNK = os.environ.get("CT_TRUNK", "1") == "1"
_v = os.environ.get("CT_VIA", "")
CT_VIA = (lambda cc, _p=[[float(x) for x in t.split(",")] for t in _v.split(";")]: _p) if _v else None   # wrist vias before the pre pose
CT_KO = {"containers": "exact"}
if os.environ.get("CT_KOUP", "0") == "1":
    CT_KO["trunk"] = {"upper": True}
CL_S = float(os.environ.get("CL_S", "0.716"))         # m: push point along the leaf from the hinge (0.716 = the bar)
CL_Z = float(os.environ.get("CL_Z", "1.08"))          # m: push height (bar 0.95-1.25)
CL_PALM = float(os.environ.get("CL_PALM", "0.016"))   # m: palm centre off the surface it pushes (hand link geometry)
CL_N0 = float(os.environ.get("CL_N0", "0.0625"))      # m: the pushed surface's n (bar front 0.05 + r 0.0125; face 0)
CL_PRE = float(os.environ.get("CL_PRE", "0.05"))      # m: pre-push palm standoff
CL_PRESS = float(os.environ.get("CL_PRESS", "0.012")) # m: palm reference this far into the surface while pushing
CL_ROLL = float(os.environ.get("CL_ROLL", "20"))      # deg: fingers up, rolled toward the free edge
CL_QEND = float(os.environ.get("CL_QEND", "-1.0"))    # deg: the push reference ends here (the gasket finishes)
CL_LEAD = float(os.environ.get("CL_LEAD", "4.0"))     # deg: reference at most this far ahead of the measured door
T_GO = float(os.environ.get("CL_TGO", "1.8"))
CL_ROT0 = float(os.environ.get("CL_ROT0", "0"))      # the hand's turn to the push attitude starts at this path share
T_APP2 = 0.5
T_PUSH = float(os.environ.get("CL_TPUSH", "1.6"))
T_BACK = 0.6
CL_BACK = 0.08
CL_W1 = tuple(float(x) for x in os.environ.get("CL_W1", "0.90,-0.06,0.0").split(","))   # (s, n, dz from start) past the free edge, inner side
CL_W2 = tuple(float(x) for x in os.environ.get("CL_W2", "0.92,0.16,0.04").split(","))   # (s, n, dz over CL_Z) round the edge, outer side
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
        ed = np.array([-math.cos(q), -math.sin(q), 0.0])
        no = np.array([math.sin(q), -math.cos(q), 0.0])
        return ed, no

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
        if os.environ.get("CL_WW"):                   # world wrist waypoints instead (from rest: out, up, behind the free edge)
            pts = [p0] + [np.array(v, float) for v in _f3(os.environ["CL_WW"])] + [pre]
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



# ---- the carton's pick and carry along Cartesian paths (joint knots on a C2 spline, one min-jerk scaling) ----
CT_CART = os.environ.get("CT_CART", "0") == "1"
_f3 = lambda s: [[float(x) for x in t.split(",")] for t in s.split(";")] if s else []
CT_RV = _f3(os.environ.get("CT_RV", ""))        # wrist vias of the reach (world) before the pre pose
CT_LIFTZ = float(os.environ.get("CT_LIFTZ", "1.145"))           # carton base z at the end of the vertical lift (rim 1.11)
CT_CV = _f3(os.environ.get("CT_CV", "0.33,0.00,1.16,0.3;0.46,-0.08,1.08,0.8"))   # carton (x, y, base z, turn share) vias
CT_TR = float(os.environ.get("CT_TR", "2.2"))                   # s: reach to the pre pose
CT_TD = float(os.environ.get("CT_TD", "0.8"))                   # s: descent pre -> grasp
CT_TL = float(os.environ.get("CT_TL", "1.4"))                   # s: vertical lift
CT_TC = float(os.environ.get("CT_TC", "2.0"))                   # s: lift end -> hover
CT_PREY = float(os.environ.get("CT_PREY", "-0.012"))           # m: pre pose shift in world y
CT_SEEK = None
if os.environ.get("CT_SEEK", "0") == "1":                      # servoed final descent, trunk gate
    CT_SEEK = {"stop": float(os.environ.get("CT_SSTOP", "0.04")), "v": 0.05, "tol": 0.004, "max": 0.03, "f": float(os.environ.get("CT_SF", "0.5")),
               "trunk": {"n": 2, "tol": 0.006}}
CT_VERT = os.environ.get("CT_VERT", "0") == "1"
CT_IKC = os.environ.get("CT_IKC", "1") == "1"
CT_NL = int(os.environ.get("CT_NL", "4"))                       # knots on the lift


def _cs_track(names, qs, P, T, s_shape=None):
    """Joint knots qs (dicts) at Cartesian points P on a C2 spline over arc length, one min-jerk time scaling of T s."""
    from scipy.interpolate import CubicSpline
    Y = np.array([[q[n] for n in names] for q in qs])
    P = np.asarray(P, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = s / max(s[-1], 1e-9)
    for i in range(1, len(s)):
        s[i] = max(s[i], s[i - 1] + 1e-4)
    s = s / s[-1]
    cs = CubicSpline(s, Y, axis=0, bc_type="clamped")

    def f(tau):
        return cs(M.minjerk(float(np.clip(tau / T, 0.0, 1.0))))
    f.T = T
    return f


CT_SUB = int(os.environ.get("CT_SUB", "1"))
# bin entry. CT_ENT = "dx,dy" (door frame, m): the carry ends at an ENTRY point this far from the hover (outside the
# bin's free end, at the hover height); there the carton's MEASURED base pose corrects the hand (CT_ENTN times, 0.4 s each:
# the carton hangs ~3 cm lower in the pinch than planned and the arm sags under the 2 kg), then the hand moves the carton
# straight in over the end wall (CT_TE s) to the hover, where the skill's own measured servo and guarded descent follow.
CT_ENT = [float(x) for x in os.environ["CT_ENT"].split(",")] if os.environ.get("CT_ENT") else None
CT_EG = float(os.environ.get("CT_EG", "1.0"))        # entry servo gain, move time, settle time
CT_MVS = float(os.environ.get("CT_MVS", "0"))        # >0 = the move into the bin as measured servo steps, each at most this far (m)
CT_MVN = float(os.environ.get("CT_MVN", "0.015"))   # step cap within 3 cm of the goal along the bin
CT_TOL1 = float(os.environ.get("CT_TOL1", "0.004"))   # horizontal tolerance of the move-in servo (first stage)
CT_TOL2 = float(os.environ.get("CT_TOL2", "0.004"))   # and of the stage just over the rim
CT_HOV2 = float(os.environ.get("CT_HOV2", "0"))      # second servo stage at this height over the bin floor (just over the rim), m
CT_INN2 = int(os.environ.get("CT_INN2", "5"))        # at most this many steps there
CT_KN = os.environ.get("CT_KN", "0") == "1"          # servo steps through a mid knot (straight in space)
CT_YG = float(os.environ.get("CT_YG", "0"))          # yaw servo gain (hand turned about the vertical through the pinch)
CT_BY = float(os.environ.get("CT_BY", "0"))          # goal offset across the bin, m (the slot between leaf and lip is centred 3 mm nearer the leaf than the floor)
CT_LG = float(os.environ.get("CT_LG", "0"))          # lean servo gain (hand rolled about the door's x axis through the pinch)
CT_LEAN = float(os.environ.get("CT_LEAN", "0"))      # target lean of the carton's top away from the leaf, deg
CT_YOFF = float(os.environ.get("CT_YOFF", "0"))      # offset away from the leaf while still far from the goal, m
CT_EBOX = tuple(float(x) for x in os.environ["CT_EBOX"].split(",")) if os.environ.get("CT_EBOX") else None   # (flex lo, flex hi, |lat|) deg per spinal joint
CT_EBR = float(os.environ.get("CT_EBR", "3"))
CT_EBS = float(os.environ.get("CT_EBS", "0"))        # deg per spinal joint per servo step inside the pick's absolute box (0 = CT_EBOX)
CT_LTOL = float(os.environ.get("CT_LTOL", "1.5"))   # deg, lean error that keeps the in-bin servo iterating
CT_INN = int(os.environ.get("CT_INN", "0"))            # damped servo steps over the bin before the descent
CT_ES = float(os.environ.get("CT_ES", "0.4"))
CT_ESET = float(os.environ.get("CT_ESET", "0.15"))
CT_ENTN = int(os.environ.get("CT_ENTN", "2"))
CT_TE = float(os.environ.get("CT_TE", "1.2"))
CT_ZOFF = float(os.environ.get("CT_ZOFF", "0.03"))    # m: planned entry height over the measured target (in-hand drop)
CT_RETV = [float(x) for x in os.environ.get("CT_RETV", "0.04,0.05").split(",")]   # retreat after the release: up, out (+y door)
# tip-in entry over the bin's free END. CT_GYAW 90 = the carton's gable ridge along the bin, the wrist on the free-end
# side; the pinch is a pivot about the ridge's normal, so the hand turned CT_TIP deg about that axis (the thumb's base comes
# down on the ridge's near end: a lever) leans the carton's top toward the wrist, out from under bin 1.
CT_GYAW = float(os.environ.get("CT_GYAW", "0"))
CT_TIP = float(os.environ.get("CT_TIP", "0"))
CT_TTIP = float(os.environ.get("CT_TTIP", "1.5"))
CT_TIN = float(os.environ.get("CT_TIN", "2.5"))
CT_TIPSTOP = os.environ.get("CT_TIPSTOP", "0") == "1"
CT_TIPAX = os.environ.get("CT_TIPAX", "y")
CT_ZP = float(os.environ.get("CT_ZP", "0.235"))       # m: the pads' height on the carton (measured)
CT_F1 = [float(x) for x in os.environ.get("CT_F1", "0.008,0.012").split(",")]   # low corner past the end wall / over its top
CT_HREM = float(os.environ.get("CT_HREM", "0.02"))    # m: base over the floor at the end of the tip-in (guarded descent follows)
CT_GRIP = float(os.environ.get("CT_GRIP", "0.6"))   # grip channel effort while the carton is held
SQ_GAIN = float(os.environ.get("CT_SG", "1"))   # squeeze gain of the commanded aperture below the object width
W_OBJ = float(os.environ.get("CT_W", "0.095"))


def capped_shape(PP, ctx, side, cap_deg):
    """PP.PinchShape with the thumb's CMC abduction bounded by the BODY's range: hand v3's window is -31..61 deg
    (log_meta joint_ranges), but PinchShape's bound is 78 deg (pickplace._HI), so its open / wide shapes plan the thumb
    ~2 cm from where it lands (measured 52-55 deg against 78 commanded). Same solve, the bound at cap_deg."""
    import math as _m
    from scipy.optimize import minimize

    class _Capped(PP.PinchShape):
        def __init__(self, ctx, side):
            self.side, self.ctx, self.tip = side, ctx, False
            self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
            hi = PP._HI.copy()
            hi[1] = min(hi[1], _m.radians(cap_deg))
            x0 = np.minimum(PP._X0, hi)
            xs, prev = [], x0.copy()
            for w in self.GRID:
                def cost(x, w=w, prev=prev):
                    T, F_, tn, fn = self._fk(x)[:4]
                    d = F_ - T
                    n = float(np.linalg.norm(d))
                    u = d / (n + 1e-9)
                    return (400.0 * (n - w) ** 2 + 0.3 * (1 - tn @ u) + 0.3 * (1 + fn @ u)
                            + 0.02 * float(np.sum(((x - x0) / (PP._HI - PP._LO)) ** 2))
                            + 0.05 * float(np.sum(((x - prev) / (PP._HI - PP._LO)) ** 2)))
                r = minimize(cost, prev, bounds=list(zip(PP._LO, hi)), method="L-BFGS-B", options={"maxiter": 200})
                xs.append(r.x)
                prev = r.x
            self.xs = np.array(xs)
            self.w_real = np.array([float(np.linalg.norm(self._fk(x)[1] - self._fk(x)[0])) for x in self.xs])
            ctx.kin.sync(self.q0)
            self._hi = hi
            print("CAPSHAPE w_real", np.round(self.w_real, 3).tolist(), flush=True)

        def x(self, w):
            # below the object's width W_OBJ the commanded aperture closes SQ_GAIN x faster (the pads are on the
            # faces: this is squeeze, not motion), and below the smallest solved aperture the shape is extrapolated
            # along its own closing direction, inside the shape bounds (the joint PD caps bound the force).
            w = float(w)
            if SQ_GAIN > 1.0 and w < W_OBJ:
                w = W_OBJ - SQ_GAIN * (W_OBJ - w)
            w0, w1 = float(self.w_real[0]), float(self.w_real[1])
            if w >= w0:
                return np.array([np.interp(w, self.w_real, self.xs[:, j]) for j in range(self.xs.shape[1])])
            xe = self.xs[0] + (self.xs[1] - self.xs[0]) / (w1 - w0) * (w - w0)
            return np.clip(xe, PP._LO, self._hi)
    return _Capped(ctx, side)


def make_carton_pp(PP):
    class _CartonPP(PP.PinchPickPlace):
        """PinchPickPlace with the reach and the carry along Cartesian paths: the reach comes up in front of the tote and
        over its rim to a pre pose above the carton, then straight down the approach; the carry lifts the carton straight
        up until its base clears the rim, then brings it toward the body and round the cabinet's corner to the hover over
        the door bin (turning it on the way). Joint knots from the skill's own IK (trunk box, keep-outs)."""

        # IK residual compensation: the solver's answer sits a near-constant 5-10 mm off its target near the body
        # (regularisation; no joint at a limit, keep-outs not active); one re-solve aimed at target - residual
        # lands within ~1 mm. Kept only if the true error drops.
        def _ik(self, ctx, pose, hand_q, restart):
            sol, q = super()._ik(ctx, pose, hand_q, restart)
            if not CT_IKC or sol.qpos is None:
                return sol, q
            kin = ctx.kin
            kin.sync(sol.qpos)
            r = kin.wrist(self.side).p - pose.p
            if float(np.linalg.norm(r)) > 0.002:
                sol2, q2 = super()._ik(ctx, Pose(pose.p - r, pose.R), hand_q, False)
                if sol2.qpos is not None:
                    kin.sync(sol2.qpos)
                    r2 = kin.wrist(self.side).p - pose.p
                    if float(np.linalg.norm(r2)) < float(np.linalg.norm(r)):
                        sol2.pos_err_m = float(np.linalg.norm(r2))
                        return sol2, q2
                kin.sync(sol.qpos)
            sol.pos_err_m = float(np.linalg.norm(r))
            return sol, q

        def _arm_solve(self, ctx, pose, hand_q, names, base=None, tbias=None):
            sol, q = super()._arm_solve(ctx, pose, hand_q, names, base=base, tbias=tbias)
            if not CT_IKC or sol.qpos is None:
                return sol, q
            kin = ctx.kin
            kin.sync(sol.qpos)
            r = kin.wrist(self.side).p - pose.p
            kin.sync(ctx.obs["mj_qpos"])
            if float(np.linalg.norm(r)) > 0.002:
                sol2, q2 = super()._arm_solve(ctx, Pose(pose.p - r, pose.R), hand_q, names, base=base, tbias=tbias)
                if sol2.qpos is not None:
                    kin.sync(sol2.qpos)
                    r2 = kin.wrist(self.side).p - pose.p
                    kin.sync(ctx.obs["mj_qpos"])
                    if float(np.linalg.norm(r2)) < float(np.linalg.norm(r)):
                        sol2.pos_err_m = float(np.linalg.norm(r2))
                        return sol2, q2
            sol.pos_err_m = float(np.linalg.norm(r))
            return sol, q

        def _seq(self, ctx, base, poses, hqs):
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(base)
            out, errs = [], []
            for P, hq in zip(poses, hqs):
                sol, q = self._ik(ctx, P, hq, restart=False)
                out.append({n: q.get(n, base[n]) for n in self.names})
                errs.append((int(sol.ok), round(float(sol.pos_err_m) * 1e3, 1)))
                kin.set_commanded(out[-1])
            kin.sync(ctx.obs["mj_qpos"])
            return out, errs

        def start(self, ctx):
            if os.environ.get("CT_TBOX"):                 # an ABSOLUTE trunk box for every IK from the pick on
                a_, b_, r_, l_ = (float(x) for x in os.environ["CT_TBOX"].split(","))   # (the relative limit crept: chest turned ~45 deg)
                SS.trunk_box(ctx, box_deg={"flex": (a_, b_), "rot": (-r_, r_), "lat": (-l_, l_)}, install=True)
                ctx.kin.solve_defaults.pop("trunk_limit_deg", None)
            super().start(ctx)
            from hoigenbench.skills.motion import _exp, _rotvec
            s = self.side
            W0 = ctx.kin.wrist(s)
            Wpre, Wg = self.poses[0], self.poses[1]
            if CT_VERT:                                   # the tilted hand comes straight DOWN onto the grasp (the thumb does
                up = np.array([0.0, 0.0, 1.0])            # not sweep across the carton's top edge, as along the tilted approach)
                self.g_sel["a"] = -up
                Wpre = Pose(Wg.p + self.pre * up, Wg.R)
                self.poses[0] = Wpre
                if self.seek is not None:
                    self.W_st = Pose(Wg.p + self.seek["stop"] * up, Wg.R)
                    _, self.q_st = self._arm_solve(ctx, self.W_st, self.q_open, list(self.qs[0]), base=self.qs[1])
                if not CT_PREY:
                    (qpre,), _ = self._seq(ctx, self.qs[1], [Wpre], [self.q_open])
                    self.qs[0] = qpre
            if CT_PREY:                                   # the pre pose shifted toward the person (the thumb clears the near face)
                Wpre = Pose(Wpre.p + np.array([0.0, CT_PREY, 0.0]), Wpre.R)
                (qpre,), _ = self._seq(ctx, self.qs[1], [Wpre], [self.q_open])
                self.poses[0], self.qs[0] = Wpre, qpre
            # reach: start -> vias -> pre (one spline), then pre -> grasp (straight, short)
            pts = [np.asarray(v, float) for v in CT_RV]
            rv = _rotvec(Wpre.R @ W0.R.T)
            Ws = [Pose(p, _exp((k + 1) / (len(pts) + 1) * rv) @ W0.R) for k, p in enumerate(pts)]
            q0 = {n: float(v) for n, v in self.q_start.items()}
            if os.environ.get("CT_RVT", "0") == "1":       # the trunk on a RAMP from its start to the pre knot's (by path share),
                tn_ = [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]   # the arm solved on that trunk, back
                Pp_ = [W0.p] + pts + [Wpre.p]                                                       # from the pre knot. (Free-trunk vias
                L_ = np.cumsum([0.0] + [float(np.linalg.norm(Pp_[i + 1] - Pp_[i])) for i in range(len(Pp_) - 1)])   # twisted it to -37 deg
                qv, ev, prev_ = [], [], self.qs[0]                                                  # and back to -12 in 1.4 s: chest on arm)
                for k in reversed(range(len(Ws))):
                    w_ = float(L_[k + 1] / L_[-1]) ** float(os.environ.get("CT_RVTP", "1.0"))
                    base_ = dict(prev_)
                    base_.update({n: q0[n] + w_ * (self.qs[0][n] - q0[n]) for n in tn_})
                    sol_, q_ = self._arm_solve(ctx, Ws[k], self.q_open, list(self.names), base=base_)
                    qv.insert(0, {n: q_.get(n, base_[n]) for n in self.names})
                    ev.insert(0, (int(sol_.ok), round(float(sol_.pos_err_m) * 1e3, 1)))
                    prev_ = qv[0]
            elif os.environ.get("CT_RVREV", "1") == "1":     # vias solved back from the pre knot (its arm branch)
                qv, ev = self._seq(ctx, self.qs[0], Ws[::-1], [self.q_open] * len(Ws))
                qv, ev = qv[::-1], ev[::-1]
            else:
                qv, ev = self._seq(ctx, q0, Ws, [self.q_open] * len(Ws))
            P = [W0.p] + pts + [Wpre.p]
            self._spl_r1 = _cs_track(self.names, [q0] + qv + [self.qs[0]], P, CT_TR)
            if self.seek is not None:                     # the reach ends at the seek start; the servoed descent follows
                self._spl_r2 = _cs_track(self.names, [self.qs[0], self.q_st], [Wpre.p, self.W_st.p], CT_TD)
            else:
                self._spl_r2 = _cs_track(self.names, [self.qs[0], self.qs[1]], [Wpre.p, Wg.p], CT_TD)
            T = CT_TR + CT_TD

            _bi = [self.names.index(n_) for n_ in (f"{s}_shoulder_abd",) if n_ in self.names]
            _bd = math.radians(float(os.environ.get("DE_RAB", "0")))    # elbow-out bump on the reach (the knots' IK adducts the upper
                                                                        # arm 18 deg while the trunk leans: 130 N on the chest's side)
            def fr(tau, a=self._spl_r1, b=self._spl_r2):
                if tau >= CT_TR:
                    return b(tau - CT_TR)
                v = a(tau)
                if _bd and _bi:
                    v = np.array(v, float)
                    v[_bi[0]] += _bd * math.sin(math.pi * (max(0.0, tau) / CT_TR) ** float(os.environ.get("DE_RABP", "1.0"))) ** 2
                return v
            fr.T = T
            self._spl_reach, self.Tr = fr, T
            # carry knots: the carton's base centre and its turn share
            p0, dR = self.p0, self.dR
            rvc = _rotvec(dR)

            def Wc(pc, r):
                Rr = _exp(r * rvc)
                return Pose(np.asarray(pc, float) + Rr @ (Wg.p - p0), Rr @ Wg.R)
            z0 = float(p0[2])
            lift = [Wc([p0[0], p0[1], z0 + (CT_LIFTZ - z0) * (k + 1) / CT_NL], 0.0) for k in range(CT_NL)]
            cv = [Wc(v[:3], v[3]) for v in CT_CV]
            self._cposes = lift + cv + [self.poses[3]]
            if CT_SUB > 1:
                # the lateral part as a Catmull-Rom curve through (lift end, vias, hover) in the CARTON's base centre,
                # CT_SUB knots per span (rounded corners, short joint-space spans: the hanging carton is a pendulum and
                # swung 14 deg off the sparse knots' fast corner); the turn share follows the same curve.
                Rg = _exp(rvc)
                p_hov = self.poses[3].p - Rg @ (Wg.p - p0)
                C = [np.r_[p0[0], p0[1], z0 + (CT_LIFTZ - z0) * (CT_NL - 1) / CT_NL, 0.0], np.r_[p0[0], p0[1], CT_LIFTZ, 0.0]]
                self._ent = None
                if CT_ENT:
                    qd = door_q(ctx)
                    ex, ey = np.array([math.cos(qd), math.sin(qd), 0.0]), np.array([-math.sin(qd), math.cos(qd), 0.0])
                    p_hov = p_hov + CT_ENT[0] * ex + CT_ENT[1] * ey + np.array([0.0, 0.0, CT_ZOFF])
                    self._ent = Wc(p_hov, 1.0)
                C += [np.asarray(v, float) for v in CT_CV] + [np.r_[p_hov, 1.0]]
                C.append(2 * C[-1] - C[-2])
                C = np.array(C)
                dense = []
                for i in range(1, len(C) - 2):
                    for k in range(1, CT_SUB + 1):
                        u_ = k / CT_SUB
                        q_ = 0.5 * ((2 * C[i]) + (-C[i - 1] + C[i + 1]) * u_ + (2 * C[i - 1] - 5 * C[i] + 4 * C[i + 1] - C[i + 2]) * u_ ** 2
                                    + (-C[i - 1] + 3 * C[i] - 3 * C[i + 1] + C[i + 2]) * u_ ** 3)
                        dense.append(Wc(q_[:3], float(np.clip(q_[3], 0.0, 1.0))))
                dense[-1] = self.poses[3] if self._ent is None else self._ent
                self._cposes = lift + dense
            ctx.mark(skill=self.name, event="cart_plan", reach_err=ev)

        def _fk_cmd(self, ctx):
            kin = ctx.kin
            kin.set_commanded(ctx.cmd.targets); kin.mj.mj_kinematics(kin.m, kin.d)
            W = kin.wrist(self.side)
            W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
            kin.sync(ctx.obs["mj_qpos"])
            return W

        def _ebox(self, ctx):
            """ABSOLUTE trunk box for the move into the bin (the relative limit crept to flexion 42 / side 24 deg):
            per spinal joint, flexion / side lean within CT_EBOX of the START posture (hull with the carry's), rotation
            within CT_EBR of the carry's."""
            if CT_EBS > 0:                                # the box installed for the pick (CT_TBOX) stays the hull; each servo
                from hoigenbench.skills.kin import TRUNK      # step may move a spinal joint at most CT_EBS deg from its commanded value
                if not hasattr(self, "_hull"):                # (the hull alone let the flexion jump 25 deg in one 0.45 s step)
                    self._hull = dict(ctx.kin.solve_defaults.get("trunk_bounds") or {})
                names = list(ctx.info["actuator_names"])
                cur = commanded(ctx, [n for n in TRUNK if n in names])
                s_ = math.radians(CT_EBS)
                ctx.kin.solve_defaults["trunk_bounds"] = {n: (min(c, max(self._hull[n][0], c - s_)) if n in self._hull else c - s_,
                                                              max(c, min(self._hull[n][1], c + s_)) if n in self._hull else c + s_)
                                                          for n, c in cur.items()}
                return
            if not CT_EBOX or getattr(self, "_ebox_on", False):
                return
            self._ebox_on = True
            from hoigenbench.skills.kin import TRUNK
            f0, f1, l_ = CT_EBOX
            names = list(ctx.info["actuator_names"]); init = np.asarray(ctx.info["init_targets"], float)
            cur = commanded(ctx, [n for n in TRUNK if n in names])
            box, r = {}, math.radians
            for n, c in cur.items():
                q0 = float(init[names.index(n)]); k = n.split("_")[-1]
                lo, hi = {"flex": (r(f0), r(f1)), "lat": (-r(l_), r(l_)), "rot": (c - q0 - r(CT_EBR), c - q0 + r(CT_EBR))}[k]
                box[n] = (min(q0 + lo, c), max(q0 + hi, c))
            ctx.kin.solve_defaults["trunk_bounds"] = box
            ctx.mark(skill=self.name, event="ebox", cur={n: round(math.degrees(v - float(init[names.index(n)])), 1) for n, v in cur.items()})

        def _ent_targets(self, ctx):
            """Fresh goal (the door may have moved), the entry point and the door axes."""
            G = self.goal(ctx)
            qd = door_q(ctx)
            ex, ey = np.array([math.cos(qd), math.sin(qd), 0.0]), np.array([-math.sin(qd), math.cos(qd), 0.0])
            p_h = np.asarray(G.p, float) + np.array([0.0, 0.0, self.hover])
            return G, p_h, p_h + CT_ENT[0] * ex + CT_ENT[1] * ey, ex, ey

        def _ent_servo(self, ctx):
            self._ebox(ctx)
            o = ctx.scene.obj(self.obj)
            G, p_h, p_e, ex, ey = self._ent_targets(ctx)
            inn = getattr(self, "_ent_in", False)
            e = (p_h if inn else p_e) - np.asarray(o.pos, float)   # the same servo over the bin
            Ro = np.asarray(o.R, float)
            cmd = CT_EG * e
            if inn and CT_MVS > 0:                                  # stepwise move in on the measured base
                far = abs(float(e @ ex)) > 0.03
                if far and CT_YOFF:
                    e = e + CT_YOFF * ey
                    cmd = CT_EG * e
                nh = float(np.linalg.norm(e[:2]))
                cap = CT_MVS if far else min(CT_MVS, CT_MVN)      # near the goal: short sideways steps (the hanging carton swings)
                if CT_EG * nh > cap:
                    cmd[:2] = e[:2] / nh * cap
                cmd[2] = e[2]                                     # the arm sags as it extends: full gain on the height
            zc = Ro[:, 2]
            lean = math.degrees(math.atan2(float(zc @ ey), float(zc[2])))
            yaw = math.degrees(math.atan2(Ro[1, 0], Ro[0, 0]) - math.atan2(G.R[1, 0], G.R[0, 0]))
            self._yaw_err = (yaw + 180) % 360 - 180
            self._ent_err, self._lean_err = float(np.linalg.norm(e)), CT_LEAN - lean
            W = self._fk_cmd(ctx)
            Wt = Pose(W.p + cmd, W.R)
            Wm = None
            if CT_LG:                                               # roll the hand about the door's x axis through the carton's top
                from hoigenbench.skills.motion import _exp
                dR = _exp(-math.radians(float(np.clip(CT_LG * self._lean_err, -4.0, 4.0))) * ex)
                yw_ = (yaw + 180) % 360 - 180
                dR = _exp(np.array([0.0, 0.0, -math.radians(float(np.clip(CT_YG * yw_, -4.0, 4.0)))])) @ dR   # and about the vertical (the slot is 104 mm for 95)
                c = np.asarray(o.pos, float) + 0.25 * zc
                Wt = Pose(c + dR @ (W.p - c) + cmd, dR @ W.R)
                if CT_KN:                                           # a mid knot on the straight line (joint-space steps bowed 2 cm toward the leaf)
                    dRh = _exp(np.array([0.0, 0.0, -0.5 * math.radians(float(np.clip(CT_YG * yw_, -4.0, 4.0)))])) \
                        @ _exp(-0.5 * math.radians(float(np.clip(CT_LG * self._lean_err, -4.0, 4.0))) * ex)
                    Wm = Pose(c + dRh @ (W.p - c) + 0.5 * cmd, dRh @ W.R)
            if Wm is not None:
                (qm, q2), ek = self._seq(ctx, self._qc, [Wm, Wt], [self.q_grip] * 2)
                self._spl_srv = _cs_track(self.names, [self._qc, qm, q2], [W.p, Wm.p, Wt.p], CT_ES)
            else:
                (q2,), ek = self._seq(ctx, self._qc, [Wt], [self.q_grip])   # damped (the pinch is a hinge: the base overshoots)
                self._spl_srv = None
            self._qa, self._qb = self._qc, q2
            self._n_ent += 1
            ctx.mark(skill=self.name, event="ent_servo", n=self._n_ent, err_mm=np.round(e * 1e3, 1).tolist(), lean_y=round(lean, 1), inn=bool(inn), yaw_err_deg=round((yaw + 180) % 360 - 180, 1),
                     tilt_deg=round(math.degrees(math.acos(float(np.clip(Ro[2, 2], -1, 1)))), 1), ik=ek, door_deg=round(math.degrees(door_q(ctx)), 2))
            self.phase, self.t0 = "ent_servo", ctx.t

        def _ent_move(self, ctx):
            self._ebox(ctx)
            o = ctx.scene.obj(self.obj)
            G, p_h, p_e, ex, ey = self._ent_targets(ctx)
            d = p_h - np.asarray(o.pos, float)
            W = self._fk_cmd(ctx)
            n = 3
            Ws = [Pose(W.p + d * (k + 1) / n, W.R) for k in range(n)]
            qk, ek = self._seq(ctx, self._qc, Ws, [self.q_grip] * n)
            self._spl_ent = _cs_track(self.names, [self._qc] + qk, [W.p] + [w_.p for w_ in Ws], CT_TE)
            up = np.array([0.0, 0.0, 1.0])
            self.G = G
            self.poses[3] = Ws[-1]
            self.poses[4] = Pose(Ws[-1].p - self.hover * up, W.R)
            self.q_hov = qk[-1]
            ctx.mark(skill=self.name, event="ent_move", d_mm=np.round(d * 1e3, 1).tolist(), ik=ek)
            self.phase, self.t0 = "ent_move", ctx.t

        def _tilt(self, ctx):
            """Measured lean of the carton's top toward the bin's free end (-x door), rad."""
            o = ctx.scene.obj(self.obj)
            qd = door_q(ctx)
            ex = np.array([math.cos(qd), math.sin(qd), 0.0])
            zc = np.asarray(o.R, float)[:, 2]
            return math.atan2(-float(zc @ ex), float(zc[2]))

        def _tip_start(self, ctx):
            from hoigenbench.skills.motion import _exp
            o = ctx.scene.obj(self.obj)
            G, p_h, p_e, ex, ey = self._ent_targets(ctx)
            W = self._fk_cmd(ctx)
            pf = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, 0.0, CT_ZP])
            n = 5
            Ws = []
            for k in range(n):
                Rk = _exp(-math.radians(CT_TIP) * (k + 1) / n * (ex if CT_TIPAX == "x" else ey))   # "x" = about the pinch axis (the fin pinch is a hinge: the hand lowers, the carton hangs)
                Ws.append(Pose(pf + Rk @ (W.p - pf), Rk @ W.R))
            qk, ek = self._seq(ctx, self._qc, Ws, [self.q_grip] * n)
            self._spl_tip = _cs_track(self.names, [self._qc] + qk, [W.p] + [w_.p for w_ in Ws], CT_TTIP)
            self._q_tip = qk[-1]
            self._tmark = 0.0
            ctx.mark(skill=self.name, event="tip_plan", ik=ek, tilt0=round(math.degrees(self._tilt(ctx)), 1))
            self.phase, self.t0 = "tip", ctx.t

        def _tipin_start(self, ctx):
            from hoigenbench.skills.motion import _exp
            o = ctx.scene.obj(self.obj)
            G, p_h, p_e, ex, ey = self._ent_targets(ctx)
            ez = np.array([0.0, 0.0, 1.0])
            W = self._fk_cmd(ctx)
            c0 = np.asarray(o.pos, float).copy()
            t0 = self._tilt(ctx)
            Ro = np.asarray(o.R, float)
            yaw = math.atan2(Ro[1, 0], Ro[0, 0]) - math.atan2(G.R[1, 0], G.R[0, 0])
            yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
            Ryaw = Rz(-yaw) if abs(yaw) < math.radians(12) else np.eye(3)
            b0 = ctx.blackboard["bin0"]
            xw = float(b0["centre"][0]) - float(b0["half"][0]) - CT_BX      # the free-end wall's inner face, from the goal (m, < 0)
            lip = float(b0["lip_top_z"]) - float(b0["floor_z"])
            hw = 0.0475
            F1 = np.array([xw + CT_F1[0], lip + CT_F1[1]])
            F3 = np.array([-hw, CT_HREM])
            te = math.radians(2.0)
            kn = [(F1, t0)] + [(F1 + s_ * (F3 - F1), t0 + s_ * (te - t0)) for s_ in (0.33, 0.67, 1.0)]
            Ws, cs_ = [], []
            for F, tt in kn:
                b = math.cos(tt) * ex + math.sin(tt) * ez
                c = np.asarray(G.p, float) + F[0] * ex + F[1] * ez + hw * b
                Rk = Ryaw @ _exp(-(tt - t0) * ey)
                Ws.append(Pose(c + Rk @ (W.p - c0), Rk @ W.R))
                cs_.append(np.round(c, 3).tolist())
            Wd = Pose(Ws[-1].p - 0.04 * ez, Ws[-1].R)
            qk, ek = self._seq(ctx, self._qc, Ws + [Wd], [self.q_grip] * (len(Ws) + 1))
            self._spl_tin = _cs_track(self.names, [self._qc] + qk[:-1], [W.p] + [w_.p for w_ in Ws], CT_TIN)
            self._q_tin, self._q_tdn = qk[-2], qk[-1]
            self.G = G
            self._tmark = 0.0
            ctx.mark(skill=self.name, event="tipin_plan", ik=ek, tilt0=round(math.degrees(t0), 1), yaw_err=round(math.degrees(yaw), 1),
                     c0=np.round(c0, 3).tolist(), cs=cs_, xw=round(xw, 3), door_deg=round(math.degrees(door_q(ctx)), 2))
            self.phase, self.t0 = "tipin", ctx.t

        def _tip_mark(self, ctx, ev):
            if ctx.t - self._tmark >= 0.25:
                self._tmark = ctx.t
                o = ctx.scene.obj(self.obj)
                G, p_h, p_e, ex, ey = self._ent_targets(ctx)
                d = np.asarray(o.pos, float) - np.asarray(G.p, float)
                ctx.mark(skill=self.name, event=ev, tilt=round(math.degrees(self._tilt(ctx)), 1), F=round(self._F(ctx), 1),
                         rel_mm=[round(1e3 * float(d @ ex)), round(1e3 * float(d @ ey)), round(1e3 * float(d[2]))],
                         door_deg=round(math.degrees(door_q(ctx)), 2))

        def step(self, ctx):
            ph = self.phase
            t = ctx.t
            if os.environ.get("CT_DBGL") and ph in ("close", "carry", "ent_servo", "ent_move") and t - getattr(self, "_dbgl_t", -1.0) >= 0.1:
                self._dbgl_t = t                              # dev: commanded vs measured wrist and joints
                Wc_ = self._fk_cmd(ctx)
                kin_ = ctx.kin; kin_.mj.mj_kinematics(kin_.m, kin_.d); Wm_ = kin_.wrist(self.side)
                o_ = ctx.scene.obj(self.obj)
                cq_ = commanded(ctx, list(self.names))
                ctx.mark(skill=self.name, event="lift_dbg", ph=ph, tau=round(t - self.t0, 2), wc=np.round(Wc_.p, 4).tolist(), wm=np.round(np.asarray(Wm_.p, float), 4).tolist(),
                         op=np.round(np.asarray(o_.pos, float), 4).tolist(), cq={n: round(float(v), 4) for n, v in cq_.items()})
            if CT_ENT and ph == "carry" and self._spl_carry is not None and getattr(self, "_ent", None) is not None \
                    and not getattr(self, "_ent_done", False) and t - self.t0 >= self.Tc:
                self._qc = {n: float(v) for n, v in zip(self.names, self._spl_carry(self.Tc))}
                self._n_ent = 0
                self._ent_servo(ctx)
                ph = self.phase
            if ph == "ent_servo":
                u = M.minjerk(min(1.0, (t - self.t0) / CT_ES))
                if getattr(self, "_spl_srv", None) is not None:
                    self._arm(ctx, self._spl_srv(min(t - self.t0, CT_ES)))
                else:
                    self._arm(ctx, [self._qa[n] + u * (self._qb[n] - self._qa[n]) for n in self.names])
                self._grip(ctx)
                if t - self.t0 >= CT_ES + CT_ESET:                     # settled: measure again or move in
                    self._qc = self._qb
                    _in = getattr(self, "_ent_in", False)
                    if _in and CT_MVS > 0:
                        o_ = ctx.scene.obj(self.obj)
                        G_, ph_, pe_, ex_, ey_ = self._ent_targets(ctx)
                        zc_ = np.asarray(o_.R, float)[:, 2]
                        le_ = CT_LEAN - math.degrees(math.atan2(float(zc_ @ ey_), float(zc_[2])))
                        more = self._n_ent < CT_INN and (float(np.linalg.norm((ph_ - np.asarray(o_.pos, float))[:2])) > (CT_TOL2 if getattr(self, '_hov2', False) else CT_TOL1) or (CT_LG and abs(le_) > CT_LTOL) or (CT_YG and abs((math.degrees(math.atan2(o_.R[1][0], o_.R[0][0]) - math.atan2(G_.R[1, 0], G_.R[0, 0])) + 180) % 360 - 180) > 1.5))
                    else:
                        more = self._n_ent < (CT_INN if _in else CT_ENTN)
                    if more:
                        self._ent_servo(ctx)
                    elif _in and CT_MVS > 0 and CT_HOV2 > 0 and not getattr(self, "_hov2", False):
                        self._hov2, self._n_ent, self.hover = True, max(0, CT_INN - CT_INN2), CT_HOV2   # second stage just over the rim, measured again
                        self._ent_servo(ctx)
                    elif getattr(self, "_ent_in", False):          # over the bin and measured in place: straight down from here
                        W = self._fk_cmd(ctx)
                        up = np.array([0.0, 0.0, 1.0])
                        (qd_,), ed_ = self._seq(ctx, self._qc, [Pose(W.p - self.hover * up, W.R)], [self.q_grip])
                        self.G = self._ent_targets(ctx)[0]
                        self.poses[3], self.poses[4] = W, Pose(W.p - self.hover * up, W.R)
                        self.q_hov, self.q_hov2, self.q_down = self._qc, self._qc, qd_
                        ctx.mark(skill=self.name, event="in_down", ik=ed_)
                        self.phase, self.t0, self.zd = "down", t, 0.0
                    elif CT_TIP and not getattr(self, "_tipped", False):
                        self._tip_start(ctx)
                    elif CT_MVS > 0:
                        self._ent_done, self._ent_in, self._n_ent = True, True, 0
                        self._ent_servo(ctx)
                    else:
                        self._ent_move(ctx)
                st = Status.RUNNING
            elif ph == "tip":
                self._arm(ctx, self._spl_tip(t - self.t0))
                self._grip(ctx)
                self._tip_mark(ctx, "tip")
                if t - self.t0 >= CT_TTIP + 0.3:
                    self._qc = self._q_tip
                    if CT_TIPSTOP:
                        self.phase, self.t0 = "tip_hold", t
                    elif CT_TIPAX == "x":                     # hand lowered about the pinch axis; servo the carton back onto the entry point
                        self._tipped, self._n_ent = True, 0
                        self._ent_servo(ctx)
                    else:
                        self._tipin_start(ctx)
                st = Status.RUNNING
            elif ph == "tip_hold":
                self._arm(ctx, [self._q_tip[n] for n in self.names])
                self._grip(ctx)
                self._tip_mark(ctx, "tip_hold")
                st = Status.RUNNING
            elif ph == "tipin":
                self._arm(ctx, self._spl_tin(t - self.t0))
                self._grip(ctx)
                self._tip_mark(ctx, "tipin")
                if t - self.t0 >= CT_TIN + 0.2:
                    self._ent_done = True
                    self.hover = 0.04
                    self.q_hov2, self.q_down = self._q_tin, self._q_tdn
                    self.phase, self.t0, self.zd = "down", t, 0.0
                st = Status.RUNNING
            elif ph == "ent_move":
                self._arm(ctx, self._spl_ent(t - self.t0))
                self._grip(ctx)
                if t - self.t0 >= CT_TE + 0.15:
                    self._ent_done = True
                    if CT_INN > 0:
                        self._ent_in, self._n_ent, self._qc = True, 0, self.q_hov
                        self._ent_servo(ctx)
                    else:
                        qh = [self.q_hov[n] for n in self.names]
                        self._spl_carry, self.Tc = (lambda tau, _q=qh: _q), 0.0
                        self.phase, self.t0 = "carry", t
                st = Status.RUNNING
            else:
                st = super().step(ctx)
            if CT_ENT and ph == "down" and self.phase == "open":      # the retreat from where the hand is: up, then out of the door
                W = self._fk_cmd(ctx)
                qd = door_q(ctx)
                ey = np.array([-math.sin(qd), math.cos(qd), 0.0])
                ex = np.array([math.cos(qd), math.sin(qd), 0.0])
                Wr = Pose(W.p + np.array([0.0, 0.0, CT_RETV[0]]) + CT_RETV[1] * ey + (CT_RETV[2] if len(CT_RETV) > 2 else 0.0) * ex, W.R)
                base = commanded(ctx, self.names)
                (qr,), er = self._seq(ctx, base, [Wr], [self.q_open])
                self.qs[5] = qr
                ctx.mark(skill=self.name, event="ent_retreat", ik=er)
                if hasattr(self, "_hull") and self._hull:     # the later skills get the pick's box back, not the last step's
                    ctx.kin.solve_defaults["trunk_bounds"] = dict(self._hull)
            if ph == "close" and self.phase == "carry":
                if os.environ.get("CT_KOX"):              # the carry / entry IK without these neighbours' keep-outs (the
                    self.keep_out_kw = {**self.keep_out_kw, "exclude": tuple(os.environ["CT_KOX"].split(","))}   # measured servo places the carton)
                base = {n: float(v) for n, v in zip(self.names, self._spl_reach(self.Tr))}
                qk, ek = self._seq(ctx, base, self._cposes, [self.q_grip] * len(self._cposes))
                P = [self.poses[1].p] + [W.p for W in self._cposes]
                if os.environ.get("CT_BSCAN"):                # dev: IK error of the carry knots / entry / in-bin hover per trunk box
                    sd_ = ctx.kin.solve_defaults; keep_ = sd_.get("trunk_bounds")
                    for bx in os.environ["CT_BSCAN"].split(";"):
                        a_, b_, r0_, r1_, l0_, l1_ = (float(x) for x in bx.split(","))
                        SS.trunk_box(ctx, box_deg={"flex": (a_, b_), "rot": (r0_, r1_), "lat": (l0_, l1_)}, install=True)
                        q_s, e_s = self._seq(ctx, base, self._cposes + [self.poses[3]], [self.q_grip] * (len(self._cposes) + 1))
                        tn_ = [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
                        sm_ = lambda q, ax: round(sum(math.degrees(q[n] - base[n]) for n in tn_ if n.endswith(ax)), 1)
                        print("BSCAN", bx, "errs", [e[1] for e in e_s[4:-2]], "entry", e_s[-2][1], "inbin", e_s[-1][1],
                              "trunk d(entry) f/l/r", [sm_(q_s[-2], a) for a in ("flex", "lat", "rot")],
                              "d(inbin)", [sm_(q_s[-1], a) for a in ("flex", "lat", "rot")], flush=True)
                    if keep_ is not None:
                        sd_["trunk_bounds"] = keep_
                    qk, ek = self._seq(ctx, base, self._cposes, [self.q_grip] * len(self._cposes))
                if os.environ.get("CT_CRT", "0") == "1":      # the carry's trunk on ONE ramp from the grasp posture to the end
                    tn_ = [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]   # knot's (smooth in path share);
                    L_ = np.cumsum([float(np.linalg.norm(P[i + 1] - P[i])) for i in range(len(P) - 1)])   # the arm solved on it knot by
                    qe_, prev_, qk2, ek2 = qk[-1], base, [], []                                         # knot. (Free-trunk knots whipped
                    for k, Wk in enumerate(self._cposes):                                               # the twist 44 deg in 0.5 s.)
                        w_ = M.minjerk(float(L_[k] / L_[-1]) ** float(os.environ.get("CT_CRTP", "1.0")))
                        base_ = dict(prev_)
                        base_.update({n: base[n] + w_ * (qe_[n] - base[n]) for n in tn_})
                        sol_, q_ = self._arm_solve(ctx, Wk, self.q_grip, list(self.names), base=base_)
                        qk2.append({n: (base_[n] if n in tn_ else q_.get(n, base_[n])) for n in self.names})
                        ek2.append((int(sol_.ok), round(float(sol_.pos_err_m) * 1e3, 1)))
                        prev_ = qk2[-1]
                    ctx.mark(skill=self.name, event="carry_ramp", err_free=ek, err=ek2,
                             trunk_deg={n: [round(math.degrees(base[n]), 1), round(math.degrees(qe_[n]), 1)] for n in tn_})
                    qk, ek = qk2, ek2
                f = _cs_track(self.names, [base] + qk, P, CT_TL + CT_TC)
                self._spl_carry, self.Tc = f, f.T
                self.q_hov = qk[-1]
                kin = ctx.kin
                kin.set_commanded(qk[-1]); kin.mj.mj_kinematics(kin.m, kin.d)
                rv_ = (kin.wrist(self.side).p - self._cposes[-1].p) * 1e3
                kin.sync(ctx.obs["mj_qpos"])
                if os.environ.get("CT_SCAN"):                 # DEV: IK residual (mm) of the planned hand over a door-frame grid
                    qd = door_q(ctx)
                    ex, ey = np.array([math.cos(qd), math.sin(qd), 0.0]), np.array([-math.sin(qd), math.cos(qd), 0.0])
                    Wh = self.poses[3]
                    yaws = [float(v) for v in os.environ.get("CT_SCANYAW", "0").split(",")]
                    for yw in yaws:
                        Ry = Rz(math.radians(yw))
                        for dz in [float(v) for v in os.environ.get("CT_SCANZ", "0,0.04,0.08").split(",")]:
                            rows = []
                            for dy in (0.0, 0.06, 0.12):
                                row = []
                                for dx in (0.0, -0.06, -0.12, -0.18, -0.24):
                                    P_ = Pose(Wh.p + dx * ex + dy * ey + np.array([0.0, 0.0, dz]), Ry @ Wh.R)
                                    (_q,), e_ = self._seq(ctx, qk[-1], [P_], [self.q_grip])
                                    row.append(e_[0][1])
                                rows.append(row)
                            print("SCAN yaw", yw, "dz", dz, "rows dy 0/.06/.12, cols dx 0..-0.24:", rows, flush=True)
                ctx.mark(skill=self.name, event="cart_carry", err=ek, hov_res_mm=np.round(rv_, 1).tolist(), hov_w=np.round(self._cposes[-1].p, 3).tolist())
            # the grip channels scale the fingers' flexion torque caps. The bar release left them at the floor
            # (5 %: 2-3 N per finger, the 2 kg carton never left the tote); for the carton they go to CT_GRIP
            # while the pads close and hold (the aperture force loop sets the grip force), back to the default to open.
            if not hasattr(self, "_g0"):
                self._g0 = float(ctx.cmd.grip[5])                 # the idle hand's default effort
            hold = self.phase in ("close", "carry", "servo", "down", "ent_servo", "ent_move", "tip", "tip_hold", "tipin")
            tgt = CT_GRIP if hold else self._g0
            for i in range(5):
                ctx.cmd.grip[i] += float(np.clip(tgt - ctx.cmd.grip[i], -2.0 * ctx.dt, 2.0 * ctx.dt))
            return st
    return _CartonPP


CL_MODE = os.environ.get("CL_MODE", "0")             # "bar" = close with the wrap on the bar
CL_MS = float(os.environ.get("CL_MS", "0.12"))       # m: mid pose this far past the free edge
CL_MN = float(os.environ.get("CL_MN", "0.06"))       # m: and this far outside the leaf's plane
CL_MZ = float(os.environ.get("CL_MZ", "0.0"))
CL_TM = float(os.environ.get("CL_TM", "1.0"))
CL_TR = float(os.environ.get("CL_TR", "1.0"))
CL_TBR = float(os.environ.get("CL_TBR", "13"))     # deg per spinal joint the trunk may turn toward the door in the close
CL_QE = float(os.environ.get("CL_QE", "8.0"))        # deg: the bar is carried to here; the self-closing cam finishes
CL_RATE = float(os.environ.get("CL_RATE", "30"))
CL_LK = float(os.environ.get("CL_LK", "0.7"))
CL_DONE = float(os.environ.get("CL_DONE", "0.7"))
CL_LEAD = float(os.environ.get("CL_LEAD", "3.0"))
CL_ATR = os.environ.get("CL_ATR", "1") == "1"
CL_SO = float(os.environ.get("CL_SO", "0.08"))
CL_TP = float(os.environ.get("CL_TP", "2.0"))
CL_TT = float(os.environ.get("CL_TT", "0.9"))
CL_FS = float(os.environ.get("CL_FS", "8"))
CL_FM = float(os.environ.get("CL_FM", "15"))
CL_LEANF = float(os.environ.get("CL_LEANF", "0.0"))

CX_CL = os.environ.get("CX_CL", "0") == "1"          # after the release go home (jointhome, leaf + cabinet in the check), then reach the
CX_TB = [float(x) for x in os.environ.get("CX_TB", "-1,4,8,3").split(",")]   # leaf's OUTER face from outside the free edge. Trunk box of that reach,
CX_T = float(os.environ.get("CX_T", "1.8"))          # deg per spinal joint about the start posture: flex lo, flex hi, turn toward the door, side lean.
CX_MARGIN = float(os.environ.get("CX_MARGIN", "0.02"))   # m: least planned gap of arm / hand to the leaf, the cabinet and the trunk on the way
CX_VIAS = os.environ.get("CX_VIAS", "0.6,0.04,0.10,0.10;0.6,0.08,0.12,0.10;0.5,0.06,0.15,0.15;0.7,0.04,0.08,0.05;0.5,0.10,0.10,0.10;0.6,0.0,0.16,0.12;0.5,0.12,0,0;-1,0,0,0")
#   wrist via = start + a (standoff - start) + d (outer normal of the leaf) + b (along the leaf, away from the hinge) + dz (up), in the standoff's attitude; a < 0 = no via (direct blend).
#   The first candidate whose sampled path passes the clearance check is used.


DE_BAR = os.environ.get("DE_BAR", "0") == "1"       # close by the bar: the pull's way home replayed in reverse, then hingedoor.BarPush
DE_TR = float(os.environ.get("DE_TR", "1.8"))        # s: the reversed way (the pull's own took 1.8 s)
DE_BACK = float(os.environ.get("DE_BACK", "0.012"))  # m: palm-to-bar slack while the fingers close
DE_HOME = os.environ.get("DE_HOME", "blend")         # way home from the bar of the CLOSED door: joint blend (the reverse of the first reach)
DE_TH = float(os.environ.get("DE_TH", "1.5"))
DE_QE = float(os.environ.get("DE_QE", "0.0"))        # deg: the hand takes the bar all the way to the shut door
DE_GE = float(os.environ.get("DE_GE", "0.12"))       # grip effort on the bar in the close (light: the door needs ~2 N at the bar)


class BarReturn(Skill):
    """Back to the bar the way the hand left it: the opening pull's joint-space way home (arm, hand, trunk; its
    plan-time leaf / bar clearance check holds for the same door angle) replayed in reverse from the commanded posture,
    ending at the backed-out pose in front of the bar with the hand open."""
    name = "bar_return"

    def __init__(self, side, T=DE_TR, timeout_s=8.0):
        self.side, self.T = side, float(T)
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s

    def start(self, ctx):
        from _lib import drvsync as DS
        DS.sync(ctx, self.side, mark=False)
        ArmDriver.of(ctx, self.side).claim(self)
        self.jq0, self.jq1, self.jvia, _, qd, _ = ctx.blackboard["de_jh"]
        self.qa = commanded(ctx, list(self.jq0))
        self.t0 = ctx.t
        ctx.mark(skill=self.name, event="start", q=round(math.degrees(door_q(ctx)), 2), q_rec=round(math.degrees(qd), 2), T=self.T,
                 d_start_deg=round(math.degrees(max(abs(self.qa[n] - self.jq1[n]) for n in self.jq1)), 1))

    def step(self, ctx):
        w = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        tg = blend(self.qa, self.jq0, w)
        for n, d in self.jvia.items():
            tg[n] += d * math.sin(math.pi * w) ** 2
        write(ctx, tg)
        if ctx.t - self.t0 >= self.T + 0.05:
            ctx.mark(skill=self.name, event="done", q=round(math.degrees(door_q(ctx)), 2))
            return Status.DONE
        return Status.RUNNING


DE_QN = float(os.environ.get("DE_QN", "12.0"))       # deg: the hand goes with the bar to here (follow-through), then lets the cam finish
DE_TIN = float(os.environ.get("DE_TIN", "0.8"))
DE_TOUT = float(os.environ.get("DE_TOUT", "0.5"))
DE_LEAD = float(os.environ.get("DE_LEAD", "3.0"))


class BarNudge(Skill):
    """Shut the self-closing door with the open hand on its bar. From the backed-out pose in front of the bar the
    hand goes straight in along the grasp's approach (the reference frozen at the door's angle); at the touch (hand force
    or door motion) the reference carries on along the hinge arc to DE_QN deg at CL_RATE, never more than DE_LEAD deg
    ahead of the measured door while the hand force is above f_max; the door's cam takes over below 20 deg and the hand
    backs off. No wrap, no squeeze: the fingers stay in the open approach shape."""
    name = "bar_nudge"

    def __init__(self, side, q_end_deg=DE_QN, rate_dps=30.0, f_set=6.0, f_max=15.0, key="bar_grip", timeout_s=8.0):
        self.side, self.key, self.q_end, self.rate = side, key, math.radians(q_end_deg), math.radians(rate_dps)
        self.f_set, self.f_max = float(f_set), float(f_max)
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s

    def start(self, ctx):
        from _lib import hingedoor as HD
        self.HD = HD
        self.bg = ctx.blackboard[self.key]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        Wv = drv.commanded_wrist(ctx)
        self.q_cmd = self.q0 = door_q(ctx)
        self.e_via = np.asarray(Wv[0], float) - np.asarray(self.bg.via(self.q_cmd).p, float)
        drv.keep_out = body_keep_outs(ctx, self.side)
        drv.trunk = True
        tb_ = ctx.blackboard["de_jh"][5]
        if tb_:
            drv.trunk_bounds = dict(tb_)
        self.t0 = self.t_ph = ctx.t
        self.phase, self.peak, self.back = "in", 0.0, 0.0
        drv.track = HD._FnTrack(self.goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start", q=round(math.degrees(self.q0), 2), e_via_mm=np.round(1e3 * self.e_via, 1).tolist())

    def goal(self, t):
        s = M.minjerk(min(1.0, (t - self.t0) / DE_TIN))
        G = self.bg.grip(self.q_cmd, back=self.HD.VIA_D * (1.0 - s) + self.back)
        return np.asarray(G.p, float) + (1.0 - s) * self.e_via, np.asarray(G.R, float)

    def step(self, ctx):
        from _lib import drawer_door as dd
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        u, q = ctx.t - self.t_ph, door_q(ctx)
        F = dd.hand_force_on(ctx, self.side, (DOOR, "fridge_door_leaf"))
        self.peak = max(self.peak, F)
        write(ctx, self.bg.q_app)
        if self.phase == "in":
            if F > 1.5 or q < self.q0 - math.radians(0.5) or u >= DE_TIN:
                self.phase, self.t_ph, self.qp0 = "push", ctx.t, q
                self.q_cmd = q
                self.Tp = max(0.6, 1.875 * abs(self.q_end - q) / self.rate)
                ctx.mark(skill=self.name, event="push", q=round(math.degrees(q), 2), F=round(F, 1), T=round(self.Tp, 2), u=round(u, 2))
        elif self.phase == "push":
            qp = self.qp0 + (self.q_end - self.qp0) * M.minjerk(min(1.0, u / self.Tp))
            k = float(np.clip((self.f_max - F) / max(self.f_max - self.f_set, 1e-6), 0.0, 1.0))
            self.q_cmd = min(self.q_cmd, max(qp, q - k * math.radians(DE_LEAD)))
            if u >= self.Tp:
                self.phase, self.t_ph = "out", ctx.t
                ctx.mark(skill=self.name, event="out", q=round(math.degrees(q), 2), qc=round(math.degrees(self.q_cmd), 2), F=round(F, 1), peak_N=round(self.peak, 1))
        elif self.phase == "out":
            self.back = self.HD.VIA_D * M.minjerk(min(1.0, u / DE_TOUT))
            if u >= DE_TOUT:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(q), 2), peak_N=round(self.peak, 1))
                drv.update(ctx)
                return Status.DONE
        if int(round(ctx.t / ctx.dt)) % 6 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 2), qc=round(math.degrees(self.q_cmd), 2), F=round(F, 1))
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", 0.1)
        drv.update(ctx)
        return Status.RUNNING


class CloseApproach(Skill):
    """From the hanging arm to the standoff pose over the leaf's outer face, round the free edge from OUTSIDE.
    One joint-space spline home -> via -> standoff (arm + trunk, trunk solved inside the CX_TB box), chosen at plan time:
    each via candidate's path is sampled by forward kinematics with the leaf at its MEASURED angle and the arm / hand
    geoms' exact distances to the leaf, the cabinet (static geoms), the trunk and the thighs are checked (jointhome's
    helpers). No per-tick IK. The hand flattens to the push shape on the way."""
    name = "cl_approach"

    def __init__(self, side, cand, T=CX_T, scene=(DOOR, DOOR + "_handle"), margin=CX_MARGIN, n=31, timeout_s=10.0):
        self.side, self.cand, self.T, self.scene, self.margin, self.n = side, cand, float(T), tuple(scene), float(margin), int(n)
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s
        self.spl = None

    def _set(self, ctx, q):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(q)
        k._fk()

    def start(self, ctx):
        from _lib import drvsync as DS
        from _lib import hingedoor as HD
        from _lib import jointhome as JH
        from hoigenbench.skills.kin import TRUNK
        from hoigenbench.skills.reach import group_members
        s, k = self.side, ctx.kin
        DS.sync(ctx, s, mark=False)
        ArmDriver.of(ctx, s).claim(self)
        an, init = list(ctx.info["actuator_names"]), np.asarray(ctx.info["init_targets"], float)
        arm = [n for n in group_members(ctx.info, f"{s}_arm") if n in ctx.cmd.index]
        tr = [n for n in TRUNK if n in ctx.cmd.index]
        self.names = arm + tr
        q0 = commanded(ctx, self.names)
        r = math.radians
        tb = {}
        for n in tr:
            i0 = float(init[an.index(n)]); kind = n.split("_")[-1]
            lo, hi = {"flex": (r(CX_TB[0]), r(CX_TB[1])), "rot": (-r(CX_TB[2]), r(1.0)), "lat": (-r(CX_TB[3]), r(CX_TB[3]))}[kind]
            tb[n] = (min(i0 + lo, q0[n]), max(i0 + hi, q0[n]))
        self.tb = tb
        sd = ctx.kin.solve_defaults
        old_tb = sd.get("trunk_bounds")
        sd["trunk_bounds"] = dict(tb)                 # the candidate probe and the later skills solve inside this box
        c = self.cand(ctx)
        q = door_q(ctx)
        wd = float(ctx.blackboard["door"].c.get("door_width", 0.756))
        hq = dict(c["hq"])
        self.hand_names = list(hq)
        self.h0 = commanded(ctx, self.hand_names)
        self.h1 = hq
        ko = body_keep_outs(ctx, s)
        Pso = HD.arc_pose(c, q, CL_SO)
        edge = HD.door_point(q, wd, 0.0, c["z"])
        S = {"R": "Right", "L": "Left"}[s]
        links = {"up": JH._geoms(k, lambda b, g: b == f"{S}Arm"), "fa": JH._geoms(k, lambda b, g: b == f"{S}ForeArm"),
                 "hand": JH._geoms(k, lambda b, g: b.startswith(f"{S}Hand"))}
        body = set(ctx.info.get("link_names") or ())
        import mujoco
        obst = {"leaf": JH._geoms(k, lambda b, g: b in self.scene or g in self.scene),
                "static": [g for g in JH._geoms(k, lambda b, g: b not in body) if int(k.m.body_weldid[k.m.geom_bodyid[g]]) == 0
                           and int(k.m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)],
                "trunk": JH._geoms(k, lambda b, g: b in JH.TRUNK_BODIES), "thigh": JH._geoms(k, lambda b, g: b in JH.THIGH_BODIES)}
        best, tried = None, []
        ed_, no_ = (np.asarray(v, float) for v in HD.door_frame(q))
        try:
            self._set(ctx, q0)
            w0 = np.array(k.wrist(s).p, float)
            for g_ in CX_VIAS.split(";"):
                v_ = [float(x_) for x_ in g_.split(",")]
                self._set(ctx, q0)
                if v_[0] < 0:
                    Pm, e_m, qm = None, 0.0, None
                    ss = k.solve(s, Pso, trunk=True, hand_q=hq, err="final", keep_out=ko, trunk_bounds=tb)
                    qs = {n: float(ss.targets.get(n, q0[n])) for n in self.names}
                    spl = _cs_track(self.names, [q0, qs], [w0, Pso.p], self.T)
                else:
                    Pm = Pose(w0 + v_[0] * (np.asarray(Pso.p, float) - w0) + v_[1] * no_ + v_[2] * ed_ + np.array([0.0, 0.0, v_[3]]), np.asarray(Pso.R, float))
                    sm = k.solve(s, Pm, trunk=True, hand_q=hq, err="final", keep_out=ko, trunk_bounds=tb)
                    e_m = float(sm.pos_err_m)
                    qm = {n: float(sm.targets.get(n, q0[n])) for n in self.names}
                    self._set(ctx, {**qm, **hq})
                    ss = k.solve(s, Pso, trunk=True, hand_q=hq, err="final", keep_out=ko, trunk_bounds=tb, q_nom=qm)
                    qs = {n: float(ss.targets.get(n, qm[n])) for n in self.names}
                    spl = _cs_track(self.names, [q0, qm, qs], [w0, Pm.p, Pso.p], self.T)
                worst, least = (9.0, None, 0.0), {}
                G0 = None
                for i, t in enumerate(np.linspace(0.0, self.T, self.n)):
                    u = float(M.minjerk(min(1.0, t / (0.6 * self.T))))
                    self._set(ctx, {**dict(zip(self.names, (float(x) for x in spl(float(t))))), **blend(self.h0, self.h1, u)})
                    near0 = float(np.linalg.norm(np.array(k.wrist(s).p, float) - w0)) < 0.10
                    for a, A in links.items():
                        for b, B_ in obst.items():
                            if not A or not B_:
                                continue
                            gp = JH._gap(k, A, B_, dmax=0.12)
                            nm = f"{a}-{b}"
                            if i == 0:
                                least[nm] = gp
                                G0 = G0 or {}
                                G0[nm] = gp
                            least[nm] = min(least[nm], gp)
                            req = self.margin
                            if b in ("trunk", "thigh"):       # the arm hangs next to the body: no closer than at the start (hand near
                                req = min(0.008, G0[nm]) if not near0 else min(G0[nm], 0.008) - 0.004   # the thigh), 8 mm clear later
                            if gp - req < worst[0]:
                                worst = (gp - req, nm, float(t))
                e_s = float(ss.pos_err_m)
                ok = worst[0] >= 0.0 and e_s < 0.008 and e_m < 0.03
                key = (not ok, max(0.0, -worst[0]) + max(0.0, e_s - 0.008) + 0.3 * max(0.0, e_m - 0.03))
                tried.append([g_, round(1e3 * e_m), round(1e3 * e_s), round(1e3 * worst[0]), worst[1], round(worst[2], 2)])
                if best is None or key < best[0]:
                    best = (key, g_, spl, qm, qs, Pm, least, worst, e_m, e_s)
                if ok:
                    break
        finally:
            k.sync(ctx.obs["mj_qpos"])
        _, g_, self.spl, qm, qs, Pm, least, worst, e_m, e_s = best
        self.q_end = qs
        deg = lambda qq: {n: round(math.degrees(qq[n] - float(init[an.index(n)])), 1) for n in tr}
        ev = dict(door_deg=round(math.degrees(q), 2), via=g_, ok=bool(best[0][0] is False), start_wrist_world=np.round(w0, 3).tolist(),
                  via_wrist_world=(np.round(Pm.p, 3).tolist() if Pm is not None else None), free_edge_world=np.round(edge, 3).tolist(), standoff_wrist_world=np.round(Pso.p, 3).tolist(),
                  outer_normal=np.round(HD.door_frame(q)[1], 3).tolist(), err_via_mm=round(1e3 * e_m, 1), err_standoff_mm=round(1e3 * e_s, 1),
                  worst_mm=round(1e3 * worst[0], 1), worst_pair=worst[1], worst_t=round(worst[2], 2), least_gap_mm={n: round(1e3 * v) for n, v in least.items()},
                  trunk_end=deg(qs), cand=dict(s=c["s"], z=c["z"], f=list(c["f"]), q_reach=round(math.degrees(c["q_reach"]), 1)), tried=tried)
        ctx.mark(skill=self.name, event="plan", **ev)
        print(f"[cl_approach] t {ctx.t:.2f}: {ev}", flush=True)
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T

    def step(self, ctx):
        s = self.side
        if ArmDriver.of(ctx, s).superseded(self):
            return Status.DONE
        t = float(ctx.t) - self.t0
        write(ctx, dict(zip(self.names, (float(x) for x in self.spl(min(t, self.T))))))
        write(ctx, blend(self.h0, self.h1, float(M.minjerk(min(1.0, t / (0.6 * self.T))))))
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        if t >= self.T:
            write(ctx, self.q_end)
            return Status.DONE
        return Status.RUNNING

    def stop(self, ctx):
        from _lib import drvsync as DS
        drv = ArmDriver.of(ctx, self.side)
        if self.spl is not None and (drv.owner is None or drv.owner is self):
            DS.sync(ctx, self.side, mark=False)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        # body v4 (2026-11-21): the clavicle costs 20x the other arm joints in the IK (open_lever_door's lines)
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        if os.environ.get("HM_WTRUNK"):
            ctx.kin.solve_defaults["w_trunk"] = float(os.environ["HM_WTRUNK"])
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        hd_bg = None
        if CL_MODE in ("bar", "push", "arc"):                          # close by the bar (hingedoor.BarPush); its own Door / BarGrip
            from _lib import hingedoor as HD
            HD.configure()
            _, hd_bg = HD.setup(ctx)
            ctx.blackboard["hd_bar_grip"] = hd_bg
        door = Door(ctx)
        bg = BarGrip(ctx, door)
        iH = info["link_names"].index("RightHand")
        ctx.blackboard["rest_wrist"] = (np.asarray(ctx.obs["link_pos"][iH], float).copy(),
                                        quat_R(np.asarray(ctx.obs["link_quat"][iH], float)))
        ctx.blackboard["door"] = door
        ctx.blackboard["bar_grip"] = bg
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from _lib import pickplace as PP
        trunk = os.environ.get("S36_TRUNK", "1") == "1"
        stg = int(os.environ.get("HU_STAGE", "3"))
        b0 = door.c["bins"][0]
        ctx.blackboard["bin0"] = b0

        def bin_goal(cc):
            q = door_q(cc)
            pg = door.at(door.piv + np.array([CT_BX, b0["centre"][1] + CT_BY, 0.0]), q)
            pg[2] = float(b0["floor_z"])
            return Pose(pg, Rz(q - math.pi / 2 + math.radians(CT_GYAW)))

        if os.environ.get("CT_TLIM"):                 # trunk box for the pick's IK (flex, rot, lat deg)
            f_, r_, l_ = (float(x) for x in os.environ["CT_TLIM"].split(","))
            ctx.kin.solve_defaults["trunk_limit_deg"] = {"flex": f_, "rot": r_, "lat": l_}
        if os.environ.get("CT_TCAP"):                 # thumb CMC abduction bounded by the body's range
            ctx.blackboard["pp_pinchshape_R"] = capped_shape(PP, ctx, "R", float(os.environ["CT_TCAP"]))
        g = PP.top_pinch(ctx, "milk", across="y", depth=CT_DEPTH, tilt_deg=CT_TILT, along=float(os.environ.get("CT_ALONG", "0")))
        g["c"] = np.asarray(g["c"], float) + np.array([0.0, float(os.environ.get("CT_GY", "0")), 0.0])   # pinch centre toward the person (the thumb clears the near face on the way down)
        if os.environ.get("CT_FLIP", "0") == "1":     # the pinch the other way round (thumb on the far face: thumb UP)
            g["u"] = -np.asarray(g["u"], float)
        if os.environ.get("CT_W"):                    # pinch the 40 mm gable top, not the 95 mm body
            g["w"] = float(os.environ["CT_W"])
        if os.environ.get("CT_FING"):
            g["fingers"] = int(os.environ["CT_FING"])
        steps = [
            Step("R_reach", B.JointReach("R", lambda cc: [bg.via(door_q(cc))], bg.q_app, T=T_RREACH,
                                         grasp=(DOOR,)), lane="R"),
            Step("R_pull", WrapPull("R", trunk=trunk), lane="R", after="R_reach"),
        ]
        last = "R_pull"
        if stg >= 2 and stg != 13:                    # HU_STAGE=13 (dev): door, then the close (no carton)
            _PPC = make_carton_pp(PP) if CT_CART else PP.PinchPickPlace
            steps.append(Step("R_pp", _PPC("R", "milk", lambda cc: g, bin_goal, flip=False, hover=CT_HOVER,
                                                        apex=CT_APEX, pre=CT_PRE, retreat=CT_RETREAT,
                                                        keep_out_kw=CT_KO, trunk=CT_TRUNK, via=CT_VIA, seek=CT_SEEK,
                                                        timeout_s=float(os.environ.get("CT_TO", "40")), squeeze_max=float(os.environ.get("CT_SQ", "0.02")), stiff_arm=float(os.environ.get("CT_STIFF", "1.1")), grip_load=float(os.environ.get("CT_GL", "5.0"))),
                              lane="R", after=last))
            last = "R_pp"
        if stg >= 3 and CL_MODE == "push":            # hingedoor's outer-face push (via round the free edge), softened; the cam finishes
            if os.environ.get("CL_HOME0", "0") == "1":    # upright and out of the door first (the place posture is a deep lean)
                steps.append(Step("R_home0", HD.JointHome("R", trunk=True), lane="R", after=last))
                last = "R_home0"
            more, lp = HD.push_steps(ctx, "R", CL_QE, "outer", s=0.64, z=float(os.environ.get("CL_Z2", "1.34")), after=last, T=float(os.environ.get("CL_TP", "1.5")),
                                     tag="shut", standoff=float(os.environ.get("CL_SO", "0.06")), f_set=8.0, f_max=20.0, tol_deg=1.0)
            steps += more + [Step("R_home", HD.JointHome("R", trunk=True), lane="R", after=lp, overlap_s=0.1),
                             Step("rest", Rest(T_REST), lane="watch", after="R_home")]
            return Plan(*steps)
        if stg >= 3 and DE_BAR:
            from _lib import hingedoor as HD
            from _lib import jointhome as JH
            HD.configure()
            HD.GRIP_EFFORT = DE_GE

            class _BarPushT(HD.BarPush):
                def start(self, cc):
                    super().start(cc)
                    tb_ = cc.blackboard["de_jh"][5]
                    if tb_:
                        ArmDriver.of(cc, self.side).trunk_bounds = dict(tb_)

                def goal(self, t):                    # the palm stops DE_BACK short of the bar until the fingers hold it (the free door runs
                    s_ = M.minjerk(self.s_in)           # from a touch: below 20 deg its cam shuts it), then takes it up in the push
                    b_ = DE_BACK * (1.0 - M.minjerk(min(1.0, (t - self.t_ph) / 0.4))) if self.phase == "push" else (DE_BACK if self.phase in ("in", "close") else 0.0)
                    G = self.bg.grip(self.q_cmd, back=HD.VIA_D * (1.0 - s_) + b_ * s_)
                    return np.asarray(G.p, float) + (1.0 - s_) * self.e_via + self.rf_off * self.rf_dir(), np.asarray(G.R, float)
            if last == "R_pp":
                steps.append(Step("R_home1", JH.JointHome("R", trunk=True, scene=(DOOR, DOOR + "_handle"), T=float(os.environ.get("CX_TH", "1.6")),
                                                          retreat=os.environ.get("CX_RET", "forearm"), retreat_m=float(os.environ.get("CX_RETM", "0.04"))), lane="R", after=last))
                last = "R_home1"
            steps += [Step("R_cl_ret", BarReturn("R"), lane="R", after=last),
                      (Step("R_close", BarNudge("R", rate_dps=CL_RATE), lane="R", after="R_cl_ret") if os.environ.get("DE_WRAP", "0") != "1" else
                       Step("R_close", _BarPushT("R", q_end_deg=DE_QE, rate_dps=CL_RATE, key="bar_grip", lean_k=CL_LK, done_deg=CL_DONE,
                                                f_set=float(os.environ.get("DE_FS", "6")), f_max=float(os.environ.get("DE_FM", "15"))), lane="R", after="R_cl_ret")),
                      (Step("R_home", HD.JointHome("R", trunk=True, T=DE_TH), lane="R", after="R_close", overlap_s=0.1) if DE_HOME == "blend" else
                       Step("R_home", JH.JointHome("R", trunk=True, scene=(DOOR, DOOR + "_handle"), retreat=os.environ.get("CX_RET2", "forearm")), lane="R", after="R_close")),
                      Step("rest", Rest(T_REST), lane="watch", after="R_home")]
            return Plan(*steps)
        if stg >= 3 and CL_MODE == "arc":             # flat right hand round the free edge onto the OUTER face, ArcPush to CL_QE
            wd = float(door.c.get("door_width", 0.756))
            qt = math.radians(CL_QE)
            _cz = [tuple(float(v) for v in c_.split(",")) for c_ in os.environ.get("CL_CAND", "0.60,1.13;0.66,1.20;0.70,1.30;0.70,1.13").split(";")]

            def _cand(cc):
                return HD.arc_probe(cc, "R", "outer", door_q(cc), qt, trunk=True, key="arc_shut", cands=_cz)

            def _tb(cc):
                tb = cc.kin.solve_defaults.get("trunk_bounds")
                if tb and CL_TBR:
                    names_ = list(cc.info["actuator_names"]); init_ = np.asarray(cc.info["init_targets"], float)
                    for n_, (lo_, hi_) in list(tb.items()):
                        q0_ = float(init_[names_.index(n_)])
                        if n_.endswith("_rot"):
                            tb[n_] = (min(lo_, q0_ - math.radians(CL_TBR)), max(hi_, q0_ + math.radians(4.0)))
                        if n_.endswith("_flex"):
                            tb[n_] = (max(lo_, q0_ - math.radians(1.0)), max(hi_, q0_ + math.radians(1.0)))
                cc.mark(skill="cl_arc", event="tb", tb={k_: [round(math.degrees(a_), 1) for a_ in v_] for k_, v_ in (tb or {}).items()})

            def _mid(cc):
                _tb(cc)
                q = door_q(cc)
                c = _cand(cc)
                c2 = dict(c, s=wd + CL_MS, n=CL_MN, z=c["z"] + CL_MZ)
                if os.environ.get("CL_DBG", "0") == "1":
                    ko_ = body_keep_outs(cc, "R")
                    for s_, z_ in ((0.55, 1.13), (0.60, 1.13), (0.66, 1.13), (0.70, 1.13), (0.74, 1.13), (0.66, 1.25), (0.70, 1.0), (0.74, 1.25)):
                        for f_ in ((-1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)):
                            c3 = dict(c, s=s_, z=z_, f=f_)
                            e_ = [round(1e3 * float(cc.kin.solve("R", HD.arc_pose(c3, math.radians(qd_), so_), trunk=True, hand_q=c["hq"], err="final", keep_out=ko_).pos_err_m))
                                  for qd_, so_ in ((26.0, 0.08), (26.0, 0.04), (26.0, 0.0), (17.0, 0.0), (8.0, 0.0), (3.0, 0.0))]
                            cc.mark(skill="cl_arc", event="probe", s=s_, z=z_, f=f_, e=e_)
                if os.environ.get("CL_MG"):                  # the via is SEARCHED in the door frame at the measured angle: the first
                    ko_ = body_keep_outs(cc, "R")            # (ds past the free edge, n outside the leaf, dz, finger dir) the arm reaches cleanly
                    best_, tried_ = None, []
                    for g_ in os.environ["CL_MG"].split(";"):
                        v_ = [float(x_) for x_ in g_.split(",")]
                        c3 = dict(c, s=wd + v_[0], n=v_[1], z=c["z"] + v_[2], f=((v_[3], v_[4]) if len(v_) > 4 else c["f"]))
                        e_ = float(cc.kin.solve("R", HD.arc_pose(c3, q, 0.0), trunk=True, hand_q=c["hq"], err="final", keep_out=ko_).pos_err_m)
                        tried_.append(round(1e3 * e_))
                        if best_ is None or e_ < best_[0] - 0.004:
                            best_ = (e_, c3, g_)
                        if e_ < 0.008:
                            break
                    cc.mark(skill="cl_arc", event="mid", q=round(math.degrees(q), 2), pick=best_[2], errs_mm=tried_)
                    c2 = best_[1]
                return [HD.arc_pose(c2, q, 0.0)]
            if CX_CL:
                from _lib import jointhome as JH
                steps.append(Step("R_home1", JH.JointHome("R", trunk=True, scene=(DOOR, DOOR + "_handle"), T=float(os.environ.get("CX_TH", "1.6")),
                                                          retreat=os.environ.get("CX_RET", "forearm"), retreat_m=float(os.environ.get("CX_RETM", "0.04"))), lane="R", after=last))
                steps.append(Step("R_cl_app", CloseApproach("R", _cand), lane="R", after="R_home1"))
                last = "R_cl_app"
            if os.environ.get("CL_PV") and not CX_CL:        # a via past the free edge, in the leaf's plane, before the mid pose
                def _pv(cc):                                 # (with the bounded trunk the joint path to the mid cut through the leaf
                    _tb(cc)                                  # and pushed the door open to 61 deg)
                    v_ = [float(x_) for x_ in os.environ["CL_PV"].split(",")]
                    c = _cand(cc)
                    c3 = dict(c, s=wd + v_[0], n=v_[1], z=c["z"] + v_[2], f=((v_[3], v_[4]) if len(v_) > 4 else c["f"]))
                    P_ = HD.arc_pose(c3, door_q(cc), 0.0)
                    cc.mark(skill="cl_arc", event="pv", p=np.round(P_.p, 3).tolist())
                    return [P_]
                steps.append(Step("R_cl_pv", B.JointReach("R", _pv, None, T=float(os.environ.get("CL_TPV", "0.9")), grasp=(DOOR, "fridge_door_leaf"), trunk=True), lane="R", after=last))
                last = "R_cl_pv"
            if not CX_CL:
                steps.append(Step("R_cl_mid", B.JointReach("R", _mid, None, T=CL_TM, grasp=(DOOR, "fridge_door_leaf"), trunk=True), lane="R", after=last))
                last = "R_cl_mid"
            if CL_TR > 0 and not CX_CL:
                steps.append(Step("R_cl_reach", B.JointReach("R", lambda cc: [HD.arc_pose(_cand(cc), door_q(cc), CL_SO)], None, T=CL_TR, grasp=(DOOR, "fridge_door_leaf"), trunk=True),
                                  lane="R", after=last))
                last = "R_cl_reach"
            CL_TKR = float(os.environ.get("CL_TKR", "0"))

            class _ArcPushT(HD.ArcPush):
                """ArcPush whose per-tick IK may move each trunk joint from where it IS toward its start value at most
                CL_TKR deg/s (0 = off: the solve's minimal-lean cost un-twisted the trunk 35 deg in 0.3 s at the push's first
                ticks and the chest hit the upper arm, 186-225 N)."""
                def start(self, ctx):
                    if os.environ.get("CL_SYNC", "0") == "1":      # the driver's joint targets are those of its LAST use (the
                        drv_ = ArmDriver.of(ctx, self.side)        # pull / way home); its follower started from them = a jump of the
                        drv_.targets, drv_.vel = {}, {}            # arm and trunk at the first tick (the 2.2 m/s hand-over)
                    super().start(ctx)
                    init = ctx.info["init_targets"]
                    self._tq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in HD.TRUNK_J}
                    self._tn = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in HD.TRUNK_J}
                    self._tt0 = ctx.t
                    self._tbx(ctx)

                def _tbx(self, ctx):
                    if CL_TKR <= 0:
                        return
                    d, e, b = math.radians(CL_TKR) * (ctx.t - self._tt0), math.radians(0.3), {}
                    for n, c0 in self._tq.items():
                        c1 = c0 + float(np.clip(self._tn[n] - c0, -d, d))
                        b[n] = (min(c0, c1) - e, max(c0, c1) + e)
                    ArmDriver.of(ctx, self.side).trunk_bounds = b

                def step(self, ctx):
                    self._tbx(ctx)
                    return super().step(ctx)
            steps += [Step("R_close", _ArcPushT("R", "arc_shut", qt, T=CL_TP, standoff=CL_SO, f_set=CL_FS, f_max=CL_FM, lean=(CL_LEANF, 0.0), settle_deg=CL_QE + 0.5,
                                                 T_touch=CL_TT, lead_deg=CL_LEAD, trunk=CL_ATR), lane="R", after=last),
                      (Step("R_home", JH.JointHome("R", trunk=True, scene=(DOOR, DOOR + "_handle"), retreat=os.environ.get("CX_RET2", "forearm")), lane="R", after="R_close") if CX_CL else
                       Step("R_home", HD.JointHome("R", trunk=True), lane="R", after="R_close", overlap_s=0.1)),
                      Step("rest", Rest(T_REST), lane="watch", after="R_home")]
            return Plan(*steps)
        if stg >= 3 and CL_MODE == "bar":
            wd = float(door.c.get("door_width", 0.756))

            def _mid(cc):                             # round the free edge: the via's orientation, outside the leaf's plane
                tb = cc.kin.solve_defaults.get("trunk_bounds")
                if tb and CL_TBR:                       # the close may turn the trunk toward the door / back to neutral
                    names_ = list(cc.info["actuator_names"]); init_ = np.asarray(cc.info["init_targets"], float)
                    for n_, (lo_, hi_) in list(tb.items()):
                        if n_.endswith("_rot"):
                            q0_ = float(init_[names_.index(n_)])
                            tb[n_] = (min(lo_, q0_ - math.radians(CL_TBR)), max(hi_, q0_ + math.radians(4.0)))
                        if n_.endswith("_flex"):         # no lean back (flexion +13 -> -13 deg in 2 s lost the stance backward)
                            q0_ = float(init_[names_.index(n_)])
                            tb[n_] = (max(lo_, q0_ - math.radians(1.0)), max(hi_, q0_ + math.radians(1.0)))
                q = door_q(cc)
                V = hd_bg.via(q)
                p = HD.door_point(q, wd + CL_MS, CL_MN, float(V.p[2]) + CL_MZ)
                return [Pose(p, np.asarray(V.R, float))]
            steps += [Step("R_cl_mid", B.JointReach("R", _mid, hd_bg.q_app, T=CL_TM, grasp=(DOOR, "fridge_door_leaf"), trunk=True), lane="R", after=last),
                      Step("R_cl_reach", B.JointReach("R", lambda cc: [hd_bg.via(door_q(cc))], hd_bg.q_app, T=CL_TR, grasp=(DOOR,), trunk=True),
                           lane="R", after="R_cl_mid"),
                      Step("R_close", HD.BarPush("R", q_end_deg=CL_QE, rate_dps=CL_RATE, key="hd_bar_grip", lean_k=CL_LK, done_deg=CL_DONE), lane="R", after="R_cl_reach"),
                      Step("R_home", HD.JointHome("R", trunk=True), lane="R", after="R_close", overlap_s=0.1),
                      Step("R_relax", HD.LeanRelax(), lane="watch", after="R_close"),
                      Step("rest", Rest(T_REST), lane="watch", after="R_home")]
            return Plan(*steps)
        if stg >= 3:
            steps.append(Step("R_close", DoorClose("R"), lane="R", after=last))
            last = "R_close"
        steps += [Step("R_home", JointHome("R", trunk=trunk or CT_TRUNK), lane="R", after=last, overlap_s=(0.0 if last == "R_pp" else 0.1)),
                  Step("rest", Rest(T_REST), lane="watch", after="R_home")]
        return Plan(*steps)


def _dump_log(policy, obs, a):
    """Diagnostics only (never changes an action): the executor log to $HGB_ADL_LOG_DIR on finish and twice a second."""
    import json
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 30 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
