"""Whole-arm kinematics on the policy's private model, with keep-outs.

    kin = Kin(info)                                   # loads info["scene_xml_path"] once (~0.2 s)
    kin.sync(obs["mj_qpos"])                          # the measured pose
    kin.set_commanded(cmd.targets)                    # or plan from the commanded pose (less sag)
    sol = kin.solve(side="R", goal=Pose(p, R), trunk=True, keep_out=kin.default_keep_outs(scene, "R", grasp="cup"),
                    q_nom=None, margin_deg=6.0, hand_q=shape.at(1.0))
    sol.ok, sol.pos_err_m, sol.rot_err_rad, sol.targets (dict actuator -> value), sol.margins (joint -> deg to range)
    sol.pos_err_final_m / rot_err_final_rad / ok_final: the error at the RETURNED posture (pos_err_m is measured before
    the solver's last step; solve(err="final") makes ok / pos_err_m / the restart choice use the final one)
    sol.clearances ({keep-out: {link group: m}}), sol.lean_deg (trunk change from the start), sol.keepout_violation_m
    kin.wrist(side) -> Pose; kin.site(name) -> xyz; kin.fingertips(side) -> (5, 3)
    kin.reachable(side, pose, trunk=False) -> IKSolution (plan-time check from the current pose, restored afterwards)
    kin.choose(side, [pose, ...], ...) -> (index, IKSolution): the best of several candidate goals (e.g. azimuths)
    kin.jacobian_step(side, dp, dR) -> {actuator: dq}: one damped step for closed-loop homing

Keep-outs (the B1 de-risk showed the forearm 3-42 mm inside the table when IK ignored it): half-spaces, capsules,
spheres, boxes and model geoms (exact distances with mj_geomDistance: the table top, the other arm, the trunk and
thighs). Each applies to link groups of the solving arm ("upper" = upper arm, "forearm", "hand" = palm + metacarpals,
"fingers" = phalanges) with a clearance margin per group (forearm / upper arm 10 mm, hand 5 mm, fingers 3 mm unless
the KeepOut sets its own). They enter the damped least-squares solve as one-sided residuals on the nearest point of
each probe capsule (active set: only pairs inside margin + 2 mm), so the arm swings its elbow up / leans the trunk
rather than passing through. Joint limits come from the model; `margin_deg` keeps every solved joint inside by that
much (min(margin_deg, 10 % of the range): Spine1_rot's +-5 deg range gets 1 deg); the model's coupled limits (limited
fixed tendons, e.g. shoulder external rotation x abduction) are kept the same way.

Trunk: `trunk=True` lets the spine lean (Spine1/Spine2/Chest flex, lat, rot) only when the arm alone cannot reach the
goal with clearance (`trunk_mode="auto"`, the default; "always" includes it from the start). The lean is pulled toward
the start posture with a weight per joint scaled by 1 / range^2, so it is shared over the spine in proportion to each
joint's range. Note the trunk carries both arms: a skill applying a leaned trunk while the other hand holds something
should solve that arm too (`keep_other=True` adds the other wrist's current pose as a goal with its arm free).

Robust to tracking lag: the solve plans from whatever pose the caller puts in the model (measured or commanded); the
targets are absolute joint angles (no rate assumptions), the margins leave room for overshoot, and `jacobian_step`
gives the small corrections a closed loop on the measured pose needs.

Arm joint sets (API.md 4.2): ARM = clav_elev, clav_prot, shoulder_flex, shoulder_abd, shoulder_rot, elbow_flex,
forearm_pron, wrist_flex, wrist_dev; TRUNK = Spine1/Spine2/Chest flex, lat, rot (Spine1_rot is +-5 deg only).
Hand frame ({S}Hand link): palm normal -z, thumb -y, fingers -x (right) / +x (left).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

ARM = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
       "wrist_flex", "wrist_dev")
TRUNK = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot",
         "Chest_flex", "Chest_lat", "Chest_rot")
SIDE = {"L": "Left", "R": "Right"}
# scapulohumeral-rhythm coupling (solve(rhythm=...)). The clavicle may elevate at most
# c + k x the humerothoracic elevation (the humerus axis vs the thorax's down axis): healthy people elevate the clavicle
# "typically below 10 deg" over humeral elevation in any plane (Ludewig et al., JBJS Am 91:378, 2009; bone pins, n = 12),
# i.e. k ~ 10/120. Our clavicle link also carries the arm (no scapula), so an IK with equal joint costs shrugs it
# 28-35 deg to move the hand (body v4: the SC pivot lifts the GH ~7 cm at 30 deg). A soft one-sided row (weight w,
# rad) in every DLS step keeps clav_elev <= c + k theta_h; the arm then elevates at the GH. None = off.
RHYTHM_PARAMS = {"k": 10.0 / 120.0, "c_deg": 4.0, "w": 1.0}
RHYTHM_DEFAULT: dict | None = None       # the solve() default when neither the caller nor solve_defaults set it


def _rhythm_from_env():
    """HGB_IK_RHYTHM (dev A/B knob): "0"/"off" disables, "1"/"on" = RHYTHM_PARAMS, "k=..,c_deg=..,w=.." overrides."""
    v = os.environ.get("HGB_IK_RHYTHM", "").replace(" ", "")
    if not v:
        return "unset"
    if v.lower() in ("0", "off", "none"):
        return None
    out = dict(RHYTHM_PARAMS)
    if v.lower() not in ("1", "on"):
        out.update({k: float(x) for k, _, x in (t.partition("=") for t in v.split(","))})
    return out


# joint-comfort preference (solve(comfort=...), solve_defaults["comfort"]; opt-in, None = off).
# People do everyday tasks well inside the wrist's and forearm's range and take up the rest with the elbow, shoulder
# and trunk; an IK with equal joint costs parks the distal joints on their limits instead (L3 references:
# wrist flexion 74 of 80, extension 68-70 of 70, supination 80-86 of 88; tools/posture_report.py). The cost is a
# one-sided barrier per joint: zero inside the joint's comfortable zone, 1/2 w s^2 outside it, with s = 0 at the zone
# edge and 1 at the range end (classic joint-limit avoidance by redundancy, Liegeois 1977, IEEE Trans SMC 7:868; with a
# dead zone so mid-range postures are untouched, as in Chan & Dubey 1995, IEEE Trans Rob Autom 11:286). It acts in
# the first two DLS phases; the last phase then solves the goal alone from that posture (pull 1e-5 toward it, no
# comfort term), so the returned error is the legacy solve's: the task is not traded for comfort.
# Zones (deg, model sign: wrist_flex + flexion, wrist_dev + ulnar, forearm_pron + pronation):
#   wrist_flex [-40, 40], wrist_dev [-10, 20]: 24 ADLs need 40 flexion / 40 extension and 40 of radio-ulnar deviation
#     (10 radial / 30 ulnar) (Ryu, Cooney, Askew, An & Chao, J Hand Surg 16A:409, 1991, n = 40); most ADLs fit in
#     5 flexion / 30 extension, 10 radial / 15 ulnar (Palmer, Werner, Murphy & Glisson, J Hand Surg 10A:39, 1985,
#     n = 10). Ulnar 20 = between the two, and leaves a band inside the model's 30.
#   forearm_pron [-50, 50]: 15 ADLs need 50 pronation / 50 supination (Morrey, Askew & Chao, JBJS 63A:872, 1981,
#     n = 33).
#   any other joint named in "joints": the inner 1 - 2 x frac of its model range (frac 0.2; descriptive, unsourced).
# "w" maps joint suffix -> weight (rad^-2 units of the solve's cost; the goal's position rows weigh 1 per m^2); the
# default 3e-4 buys ~10 deg of trunk lean for a wrist halfway into its band (the trunk's own pull is
# w_trunk x TRUNK_COST / range^2 / 4 ~ 8e-4 per rad^2 for flexion).
COMFORT_ZONE_DEG = {"wrist_flex": (-40.0, 40.0), "wrist_dev": (-10.0, 20.0), "forearm_pron": (-50.0, 50.0)}
COMFORT_PARAMS = {"joints": ("forearm_pron", "wrist_flex", "wrist_dev"), "w": 3e-4, "frac": 0.2, "zone_deg": {}}
COMFORT_DEFAULT: dict | None = None      # the solve() default when neither the caller nor solve_defaults set it


def _comfort_from_env():
    """HGB_IK_COMFORT (dev A/B knob): "0"/"off" disables, "1"/"on" = COMFORT_PARAMS, "w=..,frac=..,joints=a+b+c"
    overrides (joints: arm joint suffixes joined by +)."""
    v = os.environ.get("HGB_IK_COMFORT", "").replace(" ", "")
    if not v:
        return "unset"
    if v.lower() in ("0", "off", "none"):
        return None
    out = dict(COMFORT_PARAMS)
    if v.lower() not in ("1", "on"):
        for k, _, x in (t.partition("=") for t in v.split(",")):
            out[k] = tuple(x.split("+")) if k == "joints" else float(x)
    return out


# the upper arm against the trunk (keep-out "body_upper"): first for cross-body goals only (Chest, Neck);
# then with Spine2 (the left upper arm met it at 56 N in the hold) and reach.keep_outs asks for it on every solve
# when reach.UPPER_GUARD == "always" (M7: the deepest self-penetration of the run was the left upper arm in the
# chest at the START of the left reach, 17.9 mm at 0.22 s, with a 1.15 m/s speed spike as it popped out)
UPPER_GUARD_BODIES = ("Spine2", "Chest", "Neck1", "Neck2")
UPPER_GUARD_MARGIN = float(os.environ.get("HGB_ADL_UPPER_MARGIN", 0.0))   # m; env for dev comparisons only
# trunk keep-outs (default_keep_outs(trunk=...), opt-in):
TRUNK_PROBE_BODIES = ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "LeftShoulder", "RightShoulder")
IDLE_GUARD_BODIES = ("Hips", "Spine1", "Spine2", "Chest", "LeftLeg", "RightLeg")   # + the table top
TRUNK_KO_MARGIN = {"chair": 0.010, "idle": 0.010, "upper": 0.005}               # m
HOLD_W = (0.3, 0.05)            # idle "hold": the resting wrist's position / rotation row weights (the goal's are 1 / 0.5:
                                # it yields to the reach; at 1 / 0.5 the dC lean dropped 34 -> 13 deg, plan IK 6 -> 15 mm)
BACKREST_TOKENS = ("_back", "_post", "_rail")   # chair geoms that form the backrest (chair: <n>_back; dining_chair:
                                                # <n>_post*, <n>_rail); a chair body = one with a <n>_seat* geom
TIPS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
GROUP_MARGIN = {"upper": 0.010, "forearm": 0.010, "hand": 0.005, "fingers": 0.003}   # m, default clearance per group
DEFAULT_GROUPS = ("forearm", "hand", "fingers")
FREE_DIP = 2.0 / 3.0                         # dip / pip in free motion (API.md 4.3: passive springs set the ratio)
ACTIVE_BAND = 0.002                          # m: a keep-out pair enters the solve this far outside its margin
CENTER_JOINTS = ("forearm_pron", "wrist_flex", "wrist_dev")   # joints the range-centering cost acts on by default
TRUNK_COST = {"flex": 1.0, "rot": 1.5, "lat": 6.0}   # relative cost of trunk flexion / rotation / side bend: a seated
                                             # person reaching forward-right leans forward and turns the chest, with
                                             # little side bend (descriptive choice, not fitted to data)
# arm seeds for restarts (deg: shoulder flex, abd, rot, elbow, pronation, wrist flex, wrist dev): the de-risk's set
SEEDS = ((35.6, 7.2, 10.5, 53.0, -13.2, -24.1, -14.4), (50.0, 20.0, 0.0, 70.0, 0.0, 0.0, 0.0),
         (40.0, 10.0, -20.0, 90.0, 40.0, 0.0, 0.0), (60.0, 30.0, 20.0, 60.0, -40.0, -20.0, 10.0))


def _cont_on(q_cont, w_cont) -> bool:
    """kin.solve continuity is active: a prediction and a positive weight (a float, or {joint: weight})."""
    if not q_cont:
        return False
    if isinstance(w_cont, dict):
        return any(float(v) > 0 for v in w_cont.values())
    return float(w_cont or 0.0) > 0


def arm_joints(side: str) -> list[str]:
    return [f"{side}_{j}" for j in ARM]


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix (robust near pi)."""
    R = np.asarray(R, float)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    if a > math.pi - 1e-4:
        w, v = np.linalg.eigh(0.5 * (R + R.T))
        ax = v[:, int(np.argmax(w))]
        return ax * a
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (a / (2.0 * math.sin(a)))


def expmap(w) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    w = np.asarray(w, float)
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


@dataclass
class Pose:
    p: np.ndarray
    R: np.ndarray                              # (3, 3) world rotation of the hand link (palm normal -z, thumb -y)
    meta: dict = field(default_factory=dict)   # where it came from (HandShape.wrist_for: kind, h, az, standoff)

    def point(self, local) -> np.ndarray:
        return self.p + self.R @ np.asarray(local, float)


@dataclass
class KeepOut:
    kind: str                                  # "halfspace" (n . x >= d), "capsule" (a, b, r), "sphere" (c, r),
                                               # "box" (centre, half sizes[, R]), "geom" (model geom names)
    params: tuple
    links: tuple[str, ...] = ()                # link groups ("upper", "forearm", "hand", "fingers") or body names;
                                               # () = DEFAULT_GROUPS
    margin: float | None = None                # clearance (m); None = GROUP_MARGIN per group
    name: str = ""
    weight: float = 3.0                        # residual weight in the solve (the wrist goal has weight 1 per m)
    # opt-in: regions EXEMPT from this keep-out, ((world centre (3,), radius m), ...): a probe pair
    # whose nearest point ON THE KEEP-OUT lies inside one is ignored (clearance reported as 1 m). E.g. the target
    # object's body as a keep-out with its grasp region (a handle, a contact patch) exempt (reach.Reach target_keepout)
    exclude: tuple = ()
    # opt-ins, defaults = unchanged (default_keep_outs(trunk=...) builds them):
    # probe: whose links meet this keep-out: "" = the solving arm (as before); "trunk" = the trunk links that the
    #   trunk joints carry (TRUNK_PROBE_BODIES; `links` = body names, () = all; exact distances with kind "geom" only);
    #   "other" = the other (idle) arm's links (groups as for the solving arm). A "trunk" keep-out acts only in
    #   solves that move the trunk; an "other" one only when the trunk moves or `relax` solves the idle arm.
    # relative: each probe pair may not get closer than it is at the solve's start (its margin becomes min(margin,
    #   start clearance - ACTIVE_BAND); penetration counts only beyond that): a forearm resting on the lap stays
    #   resting, it is not lifted off; it is not pressed deeper either.
    # relax (probe "other" only): the idle arm's joints are solved too, pulled toward `rest` ({joint: rad}; None =
    #   its posture at the solve's start), so the idle arm moves clear instead of stopping the trunk; the solution's
    #   targets then include them (the caller must command them, e.g. PinchPickPlace does when this is on).
    #   "hold": the same, plus the idle wrist kept at its world pose at the solve's start (keep_other's goal rows).
    probe: str = ""
    relative: bool = False
    relax: bool | str = False
    rest: dict | None = None
    hold_w: tuple | None = None                # relax "hold": (position, rotation) row weights; None = HOLD_W


@dataclass
class IKSolution:
    ok: bool
    pos_err_m: float
    rot_err_rad: float
    targets: dict[str, float]
    margins: dict[str, float] = field(default_factory=dict)
    keepout_violation_m: float = 0.0           # deepest intrusion into a keep-out's margin zone (0 = all clear)
    note: str = ""
    clearances: dict = field(default_factory=dict)      # {keep-out name: {group: min clearance m}} (< 0: penetrating)
    lean_deg: dict = field(default_factory=dict)        # trunk joints moved by the solve (deg, from the start)
    penetration_m: float = 0.0                 # deepest actual penetration (clearance < 0) of any keep-out
    qpos: np.ndarray | None = None             # the private model's qpos at the solution
    joints: list = field(default_factory=list)  # the joints the solve moved
    tendon_margins: dict = field(default_factory=dict)  # coupled limits: deg (or m) to the limit
    # 2026-11-16: pos_err_m / rot_err_rad are measured at the START of the solver's last DLS
    # iteration, i.e. before its last step (the legacy value, kept so plan choices stay bit-identical). The *_final
    # fields are measured at the returned posture (after the last step); ok_final = ok's criteria on them. They differ
    # only when the solve did not settle (e.g. keep-outs fighting the goal: 4 mm reported vs 80 mm at the returned
    # posture behind the body). Checkers that report residuals read the final fields. With the
    # opt-in solve(err="final") (or solve_defaults["err"] = "final") pos_err_m / rot_err_rad / ok and the restart
    # choice use the final values too. None = a solution not built by Kin.solve (stubs, rigs).
    pos_err_final_m: float | None = None
    rot_err_final_rad: float | None = None
    ok_final: bool | None = None

    @property
    def pos_err_true_m(self) -> float:
        """The position error at the returned posture (pos_err_final_m; pos_err_m for a solution without it)."""
        return float(self.pos_err_m if self.pos_err_final_m is None else self.pos_err_final_m)

    @property
    def rot_err_true_rad(self) -> float:
        return float(self.rot_err_rad if self.rot_err_final_rad is None else self.rot_err_final_rad)

    @property
    def ok_true(self) -> bool:
        return bool(self.ok if self.ok_final is None else self.ok_final)

    def summary(self) -> dict:
        return {"ok": self.ok, "pos_err_mm": round(self.pos_err_m * 1e3, 2),
                "rot_err_deg": round(math.degrees(self.rot_err_rad), 2),
                "ok_final": self.ok_true, "pos_err_final_mm": round(self.pos_err_true_m * 1e3, 2),
                "rot_err_final_deg": round(math.degrees(self.rot_err_true_rad), 2),
                "min_margin_deg": round(min(self.margins.values()), 1) if self.margins else None,
                "keepout_violation_mm": round(self.keepout_violation_m * 1e3, 1),
                "penetration_mm": round(self.penetration_m * 1e3, 1),
                "clearance_mm": {k: {g: round(v * 1e3, 1) for g, v in c.items()} for k, c in self.clearances.items()},
                "lean_deg": {k: round(v, 1) for k, v in self.lean_deg.items()}, "note": self.note}


# ---- geometry helpers ----------------------------------------------------------------------------------------------
def _seg_seg(p1, q1, p2, q2):
    """Closest points between segments p1q1 and p2q2: (point on 1, point on 2)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return p1, p2
    if a <= 1e-12:
        s, t = 0.0, min(max(f / e, 0.0), 1.0)
    else:
        c = d1 @ r
        if e <= 1e-12:
            t, s = 0.0, min(max(-c / a, 0.0), 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    return p1 + s * d1, p2 + t * d2


def _point_box(x, c, h, R):
    """Signed distance from x to an oriented box and the outward direction at the nearest point."""
    loc = R.T @ (x - c)
    q = np.abs(loc) - h
    out = np.maximum(q, 0.0)
    if np.any(q > 0):
        dist = float(np.linalg.norm(out))
        n_loc = np.sign(loc) * out / max(dist, 1e-12)
    else:
        k = int(np.argmax(q))
        dist = float(q[k])
        n_loc = np.zeros(3)
        n_loc[k] = 1.0 if loc[k] >= 0 else -1.0
    return dist, R @ n_loc


def _hull_piece(V: np.ndarray) -> dict:
    """A convex piece (vertices (n, 3)) prepared for _hull_dist: face planes, triangles, unique edges."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(np.asarray(V, float))
    P = h.points
    tri = P[h.simplices]                                   # (T, 3, 3)
    E = h.equations[:, :3]
    # the face normals in the triangle order (simplices and equations correspond 1:1)
    ed = set()
    for a, b, c in h.simplices:
        for u, v in ((a, b), (b, c), (c, a)):
            ed.add((min(u, v), max(u, v)))
    ed = np.array(sorted(ed), int)
    return {"A": E.copy(), "b": h.equations[:, 3].copy(), "tri": tri, "e0": P[ed[:, 0]], "e1": P[ed[:, 1]]}


def _hull_dist(X: np.ndarray, pc: dict):
    """Signed distance from points X (n, 3) to a convex piece (exact: inside = the deepest face plane; outside = the
    nearest face interior or edge) and the outward unit direction at the nearest point (n, 3)."""
    v = X @ pc["A"].T + pc["b"]                            # (n, F)
    j = np.argmax(v, axis=1)
    dmax = v[np.arange(len(X)), j]
    nrm = pc["A"][j].copy()
    out = dmax > 0
    if not out.any():
        return dmax, nrm
    Xo = X[out]
    tri, A = pc["tri"], pc["A"]
    best = np.full(len(Xo), np.inf)
    cp = np.zeros_like(Xo)
    # face interiors: the projection inside the triangle (barycentric test)
    a, b_, c = tri[:, 0], tri[:, 1], tri[:, 2]
    pd = (Xo @ A.T + pc["b"])                              # (m, T) plane distances
    proj = Xo[:, None, :] - pd[..., None] * A[None]        # (m, T, 3)
    v0, v1 = b_ - a, c - a
    v2 = proj - a[None]
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0[None]).sum(-1), (v2 * v1[None]).sum(-1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    ins = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1) & (pd >= 0)
    if ins.any():
        pdi = np.where(ins, pd, np.inf)
        k = np.argmin(pdi, axis=1)
        dk = pdi[np.arange(len(Xo)), k]
        upd = dk < best
        best = np.where(upd, dk, best)
        cp[upd] = proj[np.arange(len(Xo)), k][upd]
    # edges (vertices are their end points)
    e0, e1 = pc["e0"], pc["e1"]
    de = e1 - e0
    t = np.clip(((Xo[:, None, :] - e0[None]) * de[None]).sum(-1) / np.maximum((de * de).sum(-1), 1e-18)[None], 0, 1)
    q = e0[None] + t[..., None] * de[None]                 # (m, E, 3)
    dd = np.linalg.norm(Xo[:, None, :] - q, axis=2)
    k = np.argmin(dd, axis=1)
    dk = dd[np.arange(len(Xo)), k]
    upd = dk < best
    best = np.where(upd, dk, best)
    cp[upd] = q[np.arange(len(Xo)), k][upd]
    dirv = Xo - cp
    nn = np.linalg.norm(dirv, axis=1)
    dirv = np.where((nn > 1e-12)[:, None], dirv / np.maximum(nn, 1e-12)[:, None], nrm[out])
    dmax = dmax.copy()
    dmax[out] = best
    nrm[out] = dirv
    return dmax, nrm


class Kin:
    def __init__(self, info: dict):
        import mujoco
        self.mj = mujoco
        self.info = info
        self.solve_defaults: dict = {}             # plan-level defaults for solve() keywords the caller leaves unset
        # body v4 dev knob: HGB_IK_JOINT_COST="clav_elev=20,clav_prot=20" seeds solve_defaults["joint_cost"]
        # for A/B runs without editing a plan (plans set ctx.kin.solve_defaults["joint_cost"] themselves)
        _jc = os.environ.get("HGB_IK_JOINT_COST", "").replace(" ", "")
        if _jc:
            self.solve_defaults["joint_cost"] = {k: float(v) for k, _, v in (t.partition("=") for t in _jc.split(","))}
        self.actuator_names = list(info["actuator_names"])
        self.index = {n: i for i, n in enumerate(self.actuator_names)}
        self.m = m = mujoco.MjModel.from_xml_path(info["scene_xml_path"])
        self.d = mujoco.MjData(m)
        nu = len(self.actuator_names)
        self.qadr = np.full(nu, -1)
        self.dadr = np.full(nu, -1)
        self.jlo = np.full(nu, -np.inf)
        self.jhi = np.full(nu, np.inf)
        self.alo, self.ahi = (np.asarray(info["actuator_ranges"], float).T if "actuator_ranges" in info
                              else (np.full(nu, -np.inf), np.full(nu, np.inf)))
        self.curl: dict[str, tuple[int, int, float]] = {}      # tendon actuator -> (pip qadr, dip qadr, dip coef)
        for i, n in enumerate(self.actuator_names):
            a = m.actuator(n)
            if int(a.trntype[0]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                j = int(a.trnid[0])
                self.qadr[i], self.dadr[i] = m.jnt_qposadr[j], m.jnt_dofadr[j]
                if m.jnt_limited[j]:
                    self.jlo[i], self.jhi[i] = m.jnt_range[j]
            elif int(a.trntype[0]) == int(mujoco.mjtTrn.mjTRN_TENDON):
                t = int(a.trnid[0])
                adr, num = m.tendon_adr[t], m.tendon_num[t]
                js = [(int(m.wrap_objid[adr + k]), float(m.wrap_prm[adr + k])) for k in range(num)
                      if m.wrap_type[adr + k] == mujoco.mjtWrap.mjWRAP_JOINT]
                if len(js) == 2:
                    (j1, c1), (j2, c2) = js
                    self.curl[n] = (int(m.jnt_qposadr[j1]), int(m.jnt_qposadr[j2]), c2 / max(c1, 1e-9))
        # coupled limits: limited fixed tendons over joints -> [(tendon name, [(dof adr, coef)], lo, hi)]
        self.coupled = []
        for t in range(m.ntendon):
            if not m.tendon_limited[t]:
                continue
            adr, num = m.tendon_adr[t], m.tendon_num[t]
            terms = [(int(m.jnt_dofadr[m.wrap_objid[adr + k]]), int(m.jnt_qposadr[m.wrap_objid[adr + k]]),
                      float(m.wrap_prm[adr + k])) for k in range(num) if m.wrap_type[adr + k] == mujoco.mjtWrap.mjWRAP_JOINT]
            if terms:
                self.coupled.append((m.tendon(t).name, terms, float(m.tendon_range[t, 0]), float(m.tendon_range[t, 1])))
        try:
            self.d.qpos[:] = m.key("init").qpos
        except KeyError:
            pass
        self._fk()
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self._ft = np.zeros(6)
        self._body_names = [m.body(b).name for b in range(m.nbody)]
        self._probes: dict[str, list] = {}
        self.container_mode: dict[str, object] = {}   # per-side open-container keep-out mode
        self._geom_cache: dict[tuple, np.ndarray] = {}
        self._ko_floor: dict = {}                     # relative keep-outs' start clearances, per solve

    # -- state -----------------------------------------------------------------------------------------------------
    def _fk(self) -> None:
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)

    def sync(self, mj_qpos: np.ndarray) -> None:
        self.d.qpos[:] = np.asarray(mj_qpos, float)
        self._fk()

    def set_commanded(self, targets, skip=()) -> None:
        """Put commanded targets into the private model's joints: a full (nu,) vector in info["actuator_names"] order
        or a dict {actuator: value}; tendon actuators (`*_curl`) as pip = curl / (1 + c 2/3), dip = 2/3 pip (the
        free-motion split). Actuators whose name starts with a prefix in `skip` keep their synced value."""
        if not isinstance(targets, dict):
            targets = dict(zip(self.actuator_names, np.asarray(targets, float)))
        for n, v in targets.items():
            if skip and n.startswith(tuple(skip)):
                continue
            i = self.index.get(n)
            if i is None:
                continue
            if self.qadr[i] >= 0:
                self.d.qpos[self.qadr[i]] = float(v)
            elif n in self.curl:
                qa, qb, c = self.curl[n]
                pip = float(v) / (1.0 + c * FREE_DIP)
                self.d.qpos[qa], self.d.qpos[qb] = pip, FREE_DIP * pip
        self._fk()

    def get(self, names) -> dict[str, float]:
        """Current model values of joint actuators (rad) by name."""
        return {n: float(self.d.qpos[self.qadr[self.index[n]]]) for n in names if self.qadr[self.index[n]] >= 0}

    def targets_vector(self, base: np.ndarray | None = None) -> np.ndarray:
        """The model's pose as a full (nu,) target vector (tendon actuators: their current length); `base` supplies
        the values of actuators that are neither joints nor curl tendons."""
        out = np.array(base, float) if base is not None else np.zeros(len(self.actuator_names))
        self.mj.mj_tendon(self.m, self.d)
        for i, n in enumerate(self.actuator_names):
            if self.qadr[i] >= 0:
                out[i] = self.d.qpos[self.qadr[i]]
            elif n in self.curl:
                out[i] = self.d.ten_length[self.m.actuator(n).trnid[0]]
        return out

    # -- queries ---------------------------------------------------------------------------------------------------
    def body_pose(self, name: str) -> Pose:
        b = self.m.body(name).id
        return Pose(self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy())

    def wrist(self, side: str) -> Pose:
        return self.body_pose(f"{SIDE[side]}Hand")

    def site(self, name: str) -> np.ndarray:
        return self.d.site_xpos[self.m.site(name).id].copy()

    def fingertips(self, side: str) -> np.ndarray:
        """(5, 3) fingertip sites thumb, index, middle, ring, little ({S}Hand<Finger>End)."""
        return np.stack([self.site(f"{SIDE[side]}Hand{f}End") for f in TIPS])

    def shoulder(self, side: str) -> np.ndarray:
        return self.d.xpos[self.m.body(f"{SIDE[side]}Arm").id].copy()

    # -- probes and keep-outs --------------------------------------------------------------------------------------
    def _group_of(self, side: str, bname: str) -> str | None:
        S = SIDE[side]
        if bname == f"{S}Arm":
            return "upper"
        if bname == f"{S}ForeArm":
            return "forearm"
        if not bname.startswith(f"{S}Hand") or "_pad" in bname:
            return None
        rest = bname[len(f"{S}Hand"):]
        if rest == "" or rest in ("Thumb1", "Index1", "Middle1", "Ring1", "Pinky1"):
            return "hand"
        return "fingers"

    def probes(self, side: str) -> dict:
        """Collision geoms of one arm as arrays: geom ids, body ids, group names, radius and half length (capsules;
        spheres have half length 0; other types are treated as spheres of their bounding radius)."""
        if side in self._probes:
            return self._probes[side]
        m = self.m
        g_, b_, grp_, r_, h_ = [], [], [], [], []
        for g in range(m.ngeom):
            if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0:
                continue
            b = int(m.geom_bodyid[g])
            grp = self._group_of(side, self._body_names[b])
            if grp is None:
                continue
            t = int(m.geom_type[g])
            if t == self.mj.mjtGeom.mjGEOM_CAPSULE:
                r, h = float(m.geom_size[g, 0]), float(m.geom_size[g, 1])
            elif t == self.mj.mjtGeom.mjGEOM_SPHERE:
                r, h = float(m.geom_size[g, 0]), 0.0
            else:
                r, h = float(m.geom_rbound[g]), 0.0
            g_.append(g), b_.append(b), grp_.append(grp), r_.append(r), h_.append(h)
        pr = {"g": np.array(g_, int), "b": np.array(b_, int), "grp": np.array(grp_), "r": np.array(r_),
              "h": np.array(h_), "bname": np.array([self._body_names[b] for b in b_])}
        self._probes[side] = pr
        return pr

    def _probes_trunk(self) -> dict:
        """The trunk links' collision geoms (TRUNK_PROBE_BODIES) as a probe set (group = body name; meshes and
        boxes get half length 0 and their bounding radius, exact only with kind "geom")."""
        if "T" in self._probes:
            return self._probes["T"]
        m = self.m
        g_, b_, r_, h_ = [], [], [], []
        for g in range(m.ngeom):
            if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0:
                continue
            b = int(m.geom_bodyid[g])
            if self._body_names[b] not in TRUNK_PROBE_BODIES:
                continue
            t = int(m.geom_type[g])
            cap = t == self.mj.mjtGeom.mjGEOM_CAPSULE
            g_.append(g), b_.append(b), r_.append(float(m.geom_size[g, 0] if cap else m.geom_rbound[g]))
            h_.append(float(m.geom_size[g, 1]) if cap else 0.0)
        bn = np.array([self._body_names[b] for b in b_])
        pr = {"g": np.array(g_, int), "b": np.array(b_, int), "grp": bn, "r": np.array(r_), "h": np.array(h_),
              "bname": bn}
        self._probes["T"] = pr
        return pr

    def _probe_set(self, side: str, ko: KeepOut) -> dict:
        """The probes a keep-out applies to (KeepOut.probe: "" = the solving arm, "other" = the idle arm, "trunk")."""
        p = getattr(ko, "probe", "")
        if not p:
            return self.probes(side)
        if p == "other":
            return self.probes("L" if side == "R" else "R")
        if p == "trunk":
            return self._probes_trunk()
        raise ValueError(f"KeepOut.probe {p!r} ('' | 'other' | 'trunk')")

    def _floor_mg(self, ko: KeepOut, mgs: np.ndarray) -> np.ndarray:
        """Relative keep-outs: margin per probe = min(margin, start clearance - ACTIVE_BAND)."""
        f = self._ko_floor.get(id(ko)) if self._ko_floor else None
        if f is None or len(f) != len(mgs):
            return mgs
        return np.minimum(mgs, f - ACTIVE_BAND)

    def chest_trim_hulls(self) -> list:
        """The Chest's hull pieces trimmed clear of the raised arm (body option `chest: overhead`, colliders.
        chest_overhead_pieces; gap 19) in the Chest body frame, as _hull_piece dicts (kind "hull" keep-outs).
        The subject comes from info["constants"]["subject"] (else body.DEFAULT_SUBJECT); cached."""
        if getattr(self, "_chest_trim", None) is not None:
            return self._chest_trim
        from hoigenbench.sim import colliders as C
        from hoigenbench.sim.body import DEFAULT_SUBJECT
        subj = {**DEFAULT_SUBJECT, **((self.info.get("constants") or {}).get("subject") or {})}
        o = np.asarray(C.skin(subj)["origin"]["Chest"], float)
        out = [_hull_piece(np.asarray(h.verts, float) - o) for h in C.chest_overhead_pieces(subj)]
        self._chest_trim = out
        return out

    def _geom_ids(self, names) -> np.ndarray:
        key = tuple(names)
        if key not in self._geom_cache:
            ids = []
            for n in names:
                if isinstance(n, (int, np.integer)):         # geom ids (a mounted object's unnamed geoms)
                    ids.append(int(n))
                    continue
                try:
                    ids.append(self.m.geom(n).id)
                except KeyError:
                    continue
            self._geom_cache[key] = np.array(ids, int)
        return self._geom_cache[key]

    def _eval(self, side: str, ko: KeepOut):
        """Vectorised keep-out evaluation over the probes of `side` that `ko` applies to: (probe indices (k,),
        clearance (k,) m, nearest world point on each probe (k, 3), outward unit normal (k, 3), margin (k,)).
        Pairs whose nearest keep-out point lies in one of `ko.exclude`'s regions get clearance 1 m (ignored)."""
        sel, dist, x, nrm, mg = self._eval_raw(side, ko)
        ex = getattr(ko, "exclude", None)
        if ex and len(sel):
            obst = x - dist[:, None] * nrm              # the nearest point on the keep-out (x: on the probe surface)
            drop = np.zeros(len(sel), bool)
            for c, rad in ex:
                drop |= np.linalg.norm(obst - np.asarray(c, float), axis=1) < float(rad)
            if drop.any():
                dist = np.where(drop, 1.0, dist)
        return sel, dist, x, nrm, mg

    def _eval_raw(self, side: str, ko: KeepOut):
        pr = self._probe_set(side, ko)
        links = ko.links or (TRUNK_PROBE_BODIES if getattr(ko, "probe", "") == "trunk" else DEFAULT_GROUPS)
        sel = np.nonzero(np.isin(pr["grp"], links) | np.isin(pr["bname"], links))[0]
        if len(sel) == 0:
            z = np.zeros(0)
            return sel, z, np.zeros((0, 3)), np.zeros((0, 3)), z
        G, r = pr["g"][sel], pr["r"][sel]
        mg = np.array([ko.margin if ko.margin is not None else GROUP_MARGIN.get(x, 0.005) for x in pr["grp"][sel]])
        c = self.d.geom_xpos[G]
        ax = self.d.geom_xmat[G].reshape(-1, 3, 3)[:, :, 2] * pr["h"][sel][:, None]
        a, b = c - ax, c + ax
        up = np.array([0.0, 0.0, 1.0])
        if ko.kind == "halfspace":
            n = np.asarray(ko.params[0], float)
            n = n / np.linalg.norm(n)
            da, db = a @ n, b @ n
            x = np.where((da <= db)[:, None], a, b)
            dist = np.minimum(da, db) - float(ko.params[1]) - r
            nrm = np.broadcast_to(n, x.shape).copy()
        elif ko.kind in ("capsule", "sphere"):
            if ko.kind == "capsule":
                p0, p1, R0 = np.asarray(ko.params[0], float), np.asarray(ko.params[1], float), float(ko.params[2])
            else:
                p0 = p1 = np.asarray(ko.params[0], float)
                R0 = float(ko.params[1])
            xs, ys = zip(*(_seg_seg(a[k], b[k], p0, p1) for k in range(len(sel))))
            x, y = np.array(xs), np.array(ys)
            v = x - y
            dd = np.linalg.norm(v, axis=1)
            nrm = np.where((dd > 1e-9)[:, None], v / np.maximum(dd, 1e-9)[:, None], up)
            dist = dd - r - R0
        elif ko.kind == "box":
            cb, hb = np.asarray(ko.params[0], float), np.asarray(ko.params[1], float)
            Rb = np.asarray(ko.params[2], float) if len(ko.params) > 2 else np.eye(3)
            best_d = np.full(len(sel), np.inf)
            x = c.copy()
            nrm = np.tile(up, (len(sel), 1))
            for s_ in np.linspace(0.0, 1.0, 5):
                pts = a + s_ * (b - a)
                loc = (pts - cb) @ Rb
                q = np.abs(loc) - hb
                outv = np.maximum(q, 0.0)
                outside = np.any(q > 0, axis=1)
                d_out = np.linalg.norm(outv, axis=1)
                k_in = np.argmax(q, axis=1)
                d_in = q[np.arange(len(q)), k_in]
                dd = np.where(outside, d_out, d_in)
                n_loc = np.where(outside[:, None], np.sign(loc) * outv / np.maximum(d_out, 1e-12)[:, None], 0.0)
                n_loc[~outside, k_in[~outside]] = np.sign(loc[~outside, k_in[~outside]]) + (loc[~outside, k_in[~outside]] == 0)
                better = dd < best_d
                best_d = np.where(better, dd, best_d)
                x[better] = pts[better]
                nrm[better] = n_loc[better] @ Rb.T
            dist = best_d - r
        elif ko.kind == "hull":
            # convex pieces fixed to a body, params = (body name, [piece, ...]) in that body's frame; a piece is
            # a _hull_piece dict (exact signed distance: chest_trim_hulls()) or (A (k, 3), b (k,)) with A x + b <= 0
            # inside (the max face-plane distance: exact inside, a lower bound outside); min over 7 points per probe.
            bid = self.m.body(ko.params[0]).id
            Rh, ph = self.d.xmat[bid].reshape(3, 3), self.d.xpos[bid]
            best_d = np.full(len(sel), np.inf)
            x = c.copy()
            nrm = np.tile(up, (len(sel), 1))
            for s_ in np.linspace(0.0, 1.0, 7):
                pts = a + s_ * (b - a)
                loc = (pts - ph) @ Rh
                for pc in ko.params[1]:
                    if isinstance(pc, dict):               # exact (a _hull_piece)
                        dd, nl = _hull_dist(loc, pc)
                    else:                                  # (A, b): the max face-plane distance only
                        A, bb = pc
                        v = loc @ A.T + bb
                        j = np.argmax(v, axis=1)
                        dd, nl = v[np.arange(len(v)), j], A[j]
                    better = dd < best_d
                    if better.any():
                        best_d = np.where(better, dd, best_d)
                        x[better] = pts[better]
                        nrm[better] = nl[better] @ Rh.T
            dist = best_d - r
        elif ko.kind == "geom":
            ids = self._geom_ids(ko.params)
            dist = np.full(len(sel), 1.0)
            x = c.copy()
            nrm = np.tile(up, (len(sel), 1))
            if len(ids):
                rbp = self.m.geom_rbound[G]
                far = (np.linalg.norm(c[:, None, :] - self.d.geom_xpos[ids][None, :, :], axis=2)
                       - rbp[:, None] - self.m.geom_rbound[ids][None, :])
                for k, j in zip(*np.nonzero(far < (mg + 0.03)[:, None])):
                    o = int(ids[j])
                    dmax = float(mg[k]) + 0.03
                    dd = self.mj.mj_geomDistance(self.m, self.d, int(G[k]), o, dmax, self._ft)
                    if dd < dist[k]:
                        v = self._ft[:3] - self._ft[3:]
                        nv = math.sqrt(float(v @ v))
                        if nv > 1e-9:
                            n = v / nv * (1.0 if dd >= 0 else -1.0)
                        else:
                            n = c[k] - self.d.geom_xpos[o]
                            n = n / max(float(np.linalg.norm(n)), 1e-9)
                        dist[k], x[k], nrm[k] = dd, self._ft[:3], n
            return sel, dist, x, nrm, mg
        else:
            raise ValueError(f"unknown keep-out kind {ko.kind!r}")
        return sel, dist, x - r[:, None] * nrm, nrm, mg

    def clearances(self, side: str, keep_out: list[KeepOut]) -> dict:
        """{keep-out name: {group: min clearance m}} at the model's current pose (< 0: penetrating)."""
        out = {}
        for i, ko in enumerate(keep_out or []):
            nm = ko.name or f"{ko.kind}{i}"
            c = out.setdefault(nm, {})
            sel, dist, _, _, _ = self._eval(side, ko)
            grp = self._probe_set(side, ko)["grp"][sel]
            for gname in np.unique(grp):
                c[str(gname)] = min(c.get(str(gname), np.inf), float(dist[grp == gname].min()))
        return out

    def default_keep_outs(self, scene=None, side: str = "R", grasp: str | tuple | None = None, *, objects: bool = True,
                          other_arm: bool = True, body: bool = True, table: bool = True,
                          object_margin: float = 0.010, exclude: str | tuple | None = None,
                          cross_body: bool = False, mounted: str = "capsule", containers=None,
                          trunk=False) -> list[KeepOut]:
        """Table top for the forearm and hand, every object not being grasped as a capsule, the other forearm.
        * table: the geoms of the model body named "table" (exact box distances), for the forearm (10 mm), hand
          (5 mm) and fingers (3 mm);
        * objects (needs `scene`, a SceneModel): each object except `grasp` (a name or several) as a capsule along its
          axis from its base to its top, radius = its widest radius, `object_margin` clearance for every group;
        * other_arm: the other side's forearm, hand and finger geoms (15 mm);
        * body: the trunk (Hips, Spine1, Spine2, Chest) and both thighs for the forearm and hand (10 mm).
        Objects held in the other hand stay keep-outs (reaching round them is what a person does).
        mounted (opt-in): "capsule" (default, as before) or "geom" = an object with no free joint between its
        body and the world (a wall outlet, a switch plate, a fixture) is its own collision geoms (exact distances, the
        body subtree's geoms with contype | conaffinity) instead of a capsule along its +z with its widest radius (a
        wall outlet, +z = the wall normal, became a 68 mm capsule: every press pose 59-61 mm short).
        containers (opt-in): None = this side's `container_mode` (set_container_keep_outs; default
        "capsule", as before); "geom" = every FREE HOLLOW object (open_container_geoms: the centre of its collision
        geoms' bounding box is free space, e.g. a tote's floor + 4 walls) is its own collision geoms (exact distances;
        mounted ones stay with `mounted`: a cabinet's own geoms broke the left bar wrap on its door, 6/6 starts); a name
        or a tuple of names = those objects as their own geoms, hollow or not, free or mounted. An open tote (36 x 22 cm, 12 cm walls)
        was a 0.21 m solid capsule over the cans standing in it (power choose_feasible 156-237 mm short).
        More opt-ins: "free" = EVERY free neighbour (hollow or not) as its own collision geoms
        (mounted ones stay with `mounted`); "exact" = every neighbour, free or mounted, as its own geoms (the 'exact'
        model). A capsule of the widest radius along +z over-covers flat, lying and offset objects (a plate under a
        fork, a pot beside a stove knob, a tray in a drawer).
        trunk (opt-in; False = unchanged): True or a dict appends trunk_keep_outs(side, trunk): the chair
        backrest vs the trunk links, the idle arm vs the trunk / lap / table, the upper arm vs the trimmed chest."""
        m, out = self.m, []
        cm = containers if containers is not None else getattr(self, "container_mode", {}).get(side, "capsule")
        if isinstance(cm, str) and cm not in ("capsule", "geom", "free", "exact"):
            cm = (cm,)
        names_by_body: dict[str, list[str]] = {}
        for g in range(m.ngeom):
            if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0:
                continue
            nm = m.geom(g).name
            if nm:
                names_by_body.setdefault(self._body_names[int(m.geom_bodyid[g])], []).append(nm)
        if table and "table" in names_by_body:
            out.append(KeepOut("geom", tuple(names_by_body["table"]), DEFAULT_GROUPS, None, "table"))
        if objects and scene is not None:
            skip = set()
            for g in (grasp, exclude):                   # `exclude` is an alias of `grasp` (both may be given)
                skip |= {g} if isinstance(g, str) else set(g or ())
            for n in scene.names:
                if n in skip:
                    continue
                o = scene.obj(n)
                if cm in ("free", "exact"):              # opt-in: neighbours as their own geoms
                    if cm == "exact" or not self._mounted_geoms(n, scene):
                        gid = self.open_container_geoms(n, scene, force=True)
                        if gid:
                            out.append(KeepOut("geom", gid, DEFAULT_GROUPS, object_margin, n))
                            continue
                elif cm != "capsule" and ((cm == "geom" and not self._mounted_geoms(n, scene)) or (cm != "geom" and n in cm)):
                    gid = self.open_container_geoms(n, scene, force=(cm != "geom"))
                    if gid:
                        out.append(KeepOut("geom", gid, DEFAULT_GROUPS, object_margin, n))
                        continue
                if mounted == "geom":
                    gid = self._mounted_geoms(n, scene)
                    if gid:
                        out.append(KeepOut("geom", gid, DEFAULT_GROUPS, object_margin, n))
                        continue
                r = float(np.max(o.profile[:, 1])) if len(o.profile) else 0.02
                out.append(KeepOut("capsule", (o.base.copy(), o.top.copy(), r), DEFAULT_GROUPS, object_margin, n))
        if other_arm:
            S2 = SIDE["L" if side == "R" else "R"]
            geoms = [nm for b, ns in names_by_body.items() if b == f"{S2}ForeArm" or
                     (b.startswith(f"{S2}Hand") and "_pad" not in b) for nm in ns]
            out.append(KeepOut("geom", tuple(geoms), DEFAULT_GROUPS, 0.015, "other_arm"))
        if body:
            geoms = [nm for b in ("Hips", "Spine1", "Spine2", "Chest", "LeftLeg", "RightLeg") for nm in names_by_body.get(b, [])]
            out.append(KeepOut("geom", tuple(geoms), ("forearm", "hand"), 0.010, "body"))
            # the upper arm against the trunk and neck: a cross-body reach the IK considered free jammed the right
            # upper arm into the chest at 888 N (selfcol v3 stops it), 14 cm short of a cap near the midline
            if cross_body:
                # only for reaches across the midline (the right hand to a cap near the body's left-front jammed its
                # upper arm into the chest at 888 N): applied to every reach it changed the left wrap's
                # approach enough to topple the bottle
                tg = [nm for b in UPPER_GUARD_BODIES for nm in names_by_body.get(b, [])]
                out.append(KeepOut("geom", tuple(tg), ("upper",), UPPER_GUARD_MARGIN, "body_upper"))
        if trunk:
            out += self.trunk_keep_outs(side, trunk, names_by_body)
        return out

    def trunk_keep_outs(self, side: str = "R", trunk=True, names_by_body: dict | None = None) -> list[KeepOut]:
        """Opt-in: the body contacts that stop a seated, trunk-leaning solution in physics.
        default_keep_outs(trunk=True) appends all three; a dict picks parts:
        {"chair": bool | margin m, "idle": bool | margin | "keep" | "relax" | "hold" | {"relax": bool | "hold",
        "rest": {joint: rad}, "margin": m, "hold_w": (w_pos, w_rot)}, "upper": bool | margin, "forearm_table":
        bool | margin (not in True: the solving forearm vs the table top, 10 mm, for plans with table=False)}. Every one is `relative` (a pair touching at the solve's start may stay
        as it is but not press deeper; a resting forearm is not lifted off the lap).
        * chair: the trunk links (Spine1 .. Head, both clavicle links) vs the chair BACKREST geoms (BACKREST_TOKENS),
          10 mm: back-leaning trunk solutions pressed the backrest at 205-386 N. Acts in trunk solves.
        * idle: the idle arm's forearm, hand and fingers vs the trunk, hips, both thighs and the table top, 10 mm: a
          trunk lean pinned the resting forearm between Spine1 and the lap (65 N) and stopped each flex joint ~2 deg
          short. "keep" (True) = the trunk may not lean the idle arm into them (the solve stops the lean);
          "relax" = the idle arm's joints are solved too (pulled toward `rest`, default its posture at each solve's
          start: give `rest` = its posture at the skill start so later knots return it) and the solution's targets
          include them (the caller must command them: PinchPickPlace does); "hold" = relax with the idle wrist kept
          at its world pose (the resting hand stays on the thigh and the arm folds with the lean: a soft idle arm
          does that in physics anyway, and a relaxed command that lifts the hand acts as a strut).
        * upper: the solving arm's upper arm vs the Chest's hulls TRIMMED clear of the raised arm (chest: overhead,
          chest_trim_hulls(); the shoulder-top artefact is not a keep-out) and Spine2's geoms, 5 mm: the
          upper arm jammed on the chest at 297 N; the default `body` keep-out covers the forearm and hand
          only. Acts in every solve (the solving arm's own probes)."""
        if names_by_body is None:
            names_by_body = {}
            m = self.m
            for g in range(m.ngeom):
                nm = m.geom(g).name
                if nm and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])):
                    names_by_body.setdefault(self._body_names[int(m.geom_bodyid[g])], []).append(nm)
        cfg = {"chair": True, "idle": True, "upper": True} if trunk is True else dict(trunk)
        mg = lambda v, k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else TRUNK_KO_MARGIN[k]
        out = []
        if cfg.get("chair"):
            back = [nm for b, ns in names_by_body.items() if any(n.startswith(b + "_seat") for n in ns)
                    for nm in ns if any(t in nm[len(b):] for t in BACKREST_TOKENS)]
            if back:
                out.append(KeepOut("geom", tuple(back), TRUNK_PROBE_BODIES, mg(cfg["chair"], "chair"), "chair_back", probe="trunk",
                                   relative=True))
        idl = cfg.get("idle")
        if idl:
            d = idl if isinstance(idl, dict) else {"relax": idl if idl in ("relax", "hold") else False,
                                                   "margin": idl if not isinstance(idl, (bool, str)) else None}
            geoms = [nm for b in IDLE_GUARD_BODIES for nm in names_by_body.get(b, [])] + list(names_by_body.get("table", []))
            m_ = d.get("margin")
            out.append(KeepOut("geom", tuple(geoms), ("forearm", "hand", "fingers"),
                               TRUNK_KO_MARGIN["idle"] if m_ is None else float(m_), "idle_arm", probe="other",
                               relative=True, relax=("hold" if d.get("relax") == "hold" else bool(d.get("relax"))),
                               rest=d.get("rest"), hold_w=d.get("hold_w")))
        if cfg.get("forearm_table") and names_by_body.get("table"):
            # the solving forearm vs the table top (relative), for plans that switch the table keep-out off so the
            # fingers may touch an object on it (the leaned reach laid the right forearm on the table, 75 N)
            out.append(KeepOut("geom", tuple(names_by_body["table"]), ("forearm",), mg(cfg["forearm_table"], "idle"),
                               "table_forearm", relative=True))
        if cfg.get("upper"):
            u = mg(cfg["upper"], "upper")
            out.append(KeepOut("hull", ("Chest", self.chest_trim_hulls()), ("upper",), u, "chest_upper", relative=True))
            sp = names_by_body.get("Spine2", [])
            if sp:
                out.append(KeepOut("geom", tuple(sp), ("upper",), u, "spine_upper", relative=True))
        return out

    def set_container_keep_outs(self, mode="geom", side: str | None = None) -> None:
        """Opt-in: how default_keep_outs models open containers for `side` ("R", "L"; None = both) when
        its `containers` argument is left None: "capsule" (default), "geom" (every hollow object as its own geoms),
        "free" (every free neighbour as its own geoms), "exact" (every neighbour, free or mounted) or a
        tuple of object names. Every skill that builds the library's keep-outs (Reach, the families' feasibility
        checks, Carry, ...) then sees it."""
        cm = self.__dict__.setdefault("container_mode", {})
        for s_ in (("R", "L") if side is None else (side,)):
            cm[s_] = mode if isinstance(mode, str) else tuple(mode)

    def _subtree_geoms(self, b0: int) -> tuple:
        m = self.m
        sub = {b0}
        for bb in range(b0 + 1, m.nbody):                    # bodies are ordered parents first
            if int(m.body_parentid[bb]) in sub:
                sub.add(bb)
        return tuple(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub
                     and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) != 0) if b0 > 0 else ()

    def open_container_geoms(self, name: str, scene=None, force: bool = False) -> tuple:
        """The collision geom ids of `name`'s body subtree if the object is HOLLOW, else (). Hollow = it
        has >= 2 collision geoms and the centre of their joint bounding box (in the object's body frame) lies outside
        every one of them by > 5 mm (a tote's floor + walls, a bin, a box, a tray; a solid bottle, a can or a one-mesh
        cup is not: MuJoCo collides a mesh as its convex hull). force=True: the subtree's geoms whenever there are any.
        The body is the object's constants `entity`, else its name. Pose-independent (cached)."""
        cache = self.__dict__.setdefault("_container_geom_cache", {})
        key = (name, bool(force))
        if key in cache:
            return cache[key]
        m = self.m
        ent = name
        try:
            ent = ((((getattr(scene, "constants", None) or {}).get("objects")) or {}).get(name) or {}).get("entity") or name
        except AttributeError:
            pass
        try:
            b0 = int(m.body(ent).id)
        except (KeyError, TypeError):
            cache[key] = ()
            return ()
        gids = self._subtree_geoms(b0)
        d = None
        if not force and len(gids) >= 2:              # relative geometry only: a scratch MjData at qpos0
            d = self.mj.MjData(m)
            self.mj.mj_kinematics(m, d)
        out = gids if (force and gids) else ()
        if d is not None:
            pb, Rb = d.xpos[b0].copy(), d.xmat[b0].reshape(3, 3).copy()
            boxes = []                                       # (centre, half sizes, rotation) of each geom's local AABB
            for g in gids:
                Rg = d.geom_xmat[g].reshape(3, 3)
                c_loc, h_loc = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                boxes.append((d.geom_xpos[g] + Rg @ c_loc, np.asarray(h_loc, float), Rg))
            corners = []
            for c, h, Rg in boxes:
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            corners.append(Rb.T @ (c + Rg @ (h * np.array([sx, sy, sz]))) - Rb.T @ pb)
            corners = np.asarray(corners)
            ctr_w = pb + Rb @ (0.5 * (corners.min(0) + corners.max(0)))
            inside = any(np.all(np.abs(Rg.T @ (ctr_w - c)) <= h + 0.005) for c, h, Rg in boxes)
            out = gids if not inside else ()
        cache[key] = out
        return out

    def _mounted_geoms(self, name: str, scene=None) -> tuple:
        """The collision geom ids of a MOUNTED object's body subtree (no free joint between the body and the world),
        else () (free or unknown: the capsule stays). The body is the object's constants `entity`, else its name."""
        cache = self.__dict__.setdefault("_mounted_geom_cache", {})
        if name in cache:
            return cache[name]
        m = self.m
        ent = name
        try:
            ent = ((((getattr(scene, "constants", None) or {}).get("objects")) or {}).get(name) or {}).get("entity") or name
        except AttributeError:
            pass
        try:
            b0 = int(m.body(ent).id)
        except (KeyError, TypeError):
            cache[name] = ()
            return ()
        b = b0
        while b > 0:
            for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])):
                if int(m.jnt_type[j]) == 0:                  # mjJNT_FREE: a free object keeps its capsule
                    cache[name] = ()
                    return ()
            b = int(m.body_parentid[b])
        sub = {b0}
        for bb in range(b0 + 1, m.nbody):                    # bodies are ordered parents first
            if int(m.body_parentid[bb]) in sub:
                sub.add(bb)
        out = tuple(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub
                    and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) != 0) if b0 > 0 else ()
        cache[name] = out
        return out

    # -- the solve -------------------------------------------------------------------------------------------------
    def _limits(self, names, margin_deg: float):
        ids = np.array([self.index[n] for n in names])
        lo = np.maximum(self.jlo[ids], self.alo[ids])
        hi = np.minimum(self.jhi[ids], self.ahi[ids])
        rng = hi - lo
        mg = np.minimum(math.radians(margin_deg), 0.1 * rng)
        return ids, lo, hi, lo + mg, hi - mg

    def _comfort_rows(self, names, lo, hi, comfort, idle=None):
        """solve(comfort=...) -> per solved joint (zone lo, zone hi, band to the lower limit, band to the upper limit,
        weight), or None when no solved joint is in the comfort set. Zones are clipped into the joint's own range
        (a hand / body with a narrower joint keeps a band of >= 10 % of its range)."""
        joints = tuple(comfort.get("joints") or ())
        zone = {**COMFORT_ZONE_DEG, **(comfort.get("zone_deg") or {})}
        w, frac = comfort.get("w", 3e-4), float(comfort.get("frac", 0.2))
        n = len(names)
        c_lo, c_hi, c_w = lo.copy(), hi.copy(), np.zeros(n)
        for k, nm in enumerate(names):
            suf = nm.split("_", 1)[-1]
            if nm in TRUNK or (idle and nm in idle) or not (suf in joints or nm in joints):
                continue
            wk = float(w.get(suf, w.get(nm, 0.0)) if isinstance(w, dict) else w)
            rng = hi[k] - lo[k]
            if wk <= 0.0 or not np.isfinite(rng) or rng <= 1e-6:
                continue
            z = zone.get(nm, zone.get(suf))
            zl, zh = ((math.radians(z[0]), math.radians(z[1])) if z is not None
                      else (lo[k] + frac * rng, hi[k] - frac * rng))
            c_lo[k] = min(max(zl, lo[k] + 0.1 * rng), hi[k] - 0.1 * rng)
            c_hi[k] = max(min(zh, hi[k] - 0.1 * rng), c_lo[k])
            c_w[k] = wk
        if not c_w.any():
            return None
        return c_lo, c_hi, np.maximum(c_lo - lo, 1e-3), np.maximum(hi - c_hi, 1e-3), c_w

    def _hum_elev(self, ba, bf, b_ch, da, j1, j2, jr):
        """Humerothoracic elevation theta (rad; 0 = arm hanging along the thorax) and d theta / dq over the dofs da."""
        m, d, mj = self.m, self.d, self.mj
        v = d.xpos[bf] - d.xpos[ba]
        L = float(np.linalg.norm(v))
        u = v / L
        down = -d.xmat[b_ch].reshape(3, 3)[:, 2]
        c = float(np.clip(u @ down, -1.0, 1.0))
        theta = math.acos(c)
        mj.mj_jac(m, d, j1, None, d.xpos[bf], bf)
        mj.mj_jac(m, d, j2, None, d.xpos[ba], ba)
        mj.mj_jac(m, d, None, jr, d.xpos[b_ch], b_ch)
        du = (np.eye(3) - np.outer(u, u)) @ (j1[:, da] - j2[:, da]) / L
        dz = np.cross(jr[:, da].T, -down).T                # d(z_chest)/dq; down = -z
        dc = down @ du - u @ dz
        return theta, -dc / max(math.sin(theta), 0.15)

    def _dls(self, side, names, goal, keep_out, q_nom, w_nom, w_rot, lo_m, hi_m, iters, extra_points, other=None,
             step=0.12, damping=1e-4, tol_p=1e-4, tol_r=1e-3, w_tendon=2.0, tendon_margin_deg=6.0, ko_every=3,
             cont=None, rhythm=None, comfort=None):
        m, d, mj = self.m, self.d, self.mj
        ids = np.array([self.index[n] for n in names])
        qa, da = self.qadr[ids], self.dadr[ids]
        dof_col = {int(x): k for k, x in enumerate(da)}
        bw = m.body(f"{SIDE[side]}Hand").id
        n = len(names)
        coupled = [(nm, [(dof_col[t[0]], t[1], t[2]) for t in terms if t[0] in dof_col], lo, hi)
                   for nm, terms, lo, hi in self.coupled]
        coupled = [c for c in coupled if c[1]]
        tm = math.radians(tendon_margin_deg)
        rh = []                                        # rhythm rows: (clav column, Arm, ForeArm body ids)
        if rhythm:
            for s_ in ("R", "L"):
                nm = f"{s_}_clav_elev"
                if nm in names:
                    rh.append((names.index(nm), m.body(f"{SIDE[s_]}Arm").id, m.body(f"{SIDE[s_]}ForeArm").id))
            if rh:
                r_k, r_c, r_w = float(rhythm["k"]), math.radians(float(rhythm["c_deg"])), float(rhythm["w"])
                b_ch = m.body("Chest").id
                j1, j2, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        pe = re = np.inf
        dq_last = np.inf                               # the last step's largest joint move (comfort's stop test)
        active = []
        for it in range(iters):
            rows, errs = [], []
            p = d.xpos[bw]
            e_p = goal.p - p
            mj.mj_jac(m, d, self.jacp, self.jacr, p, bw)
            rows.append(self.jacp[:, da].copy())
            errs.append(e_p)
            pe = float(np.linalg.norm(e_p))
            re = 0.0
            if goal.R is not None and w_rot > 0:
                e_r = rotvec(goal.R @ d.xmat[bw].reshape(3, 3).T)
                rows.append(w_rot * self.jacr[:, da].copy())
                errs.append(w_rot * e_r)
                re = float(np.linalg.norm(e_r))
            for body, loc, tgt, w in (extra_points or []):
                b = m.body(body).id
                x = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(loc, float)
                mj.mj_jac(m, d, self.jacp, None, x, b)
                rows.append(w * self.jacp[:, da].copy())
                errs.append(w * (np.asarray(tgt, float) - x))
            if other is not None:                         # keep the other wrist where it was (trunk moves both)
                ob, op, oR, ow = other
                mj.mj_jac(m, d, self.jacp, self.jacr, d.xpos[ob], ob)
                if ow is None:                            # keep_other (as before)
                    rows.append(self.jacp[:, da].copy())
                    errs.append(op - d.xpos[ob])
                    rows.append(0.5 * self.jacr[:, da].copy())
                    errs.append(0.5 * rotvec(oR @ d.xmat[ob].reshape(3, 3).T))
                else:                                     # relax "hold": weights (position, rotation)
                    rows.append(ow[0] * self.jacp[:, da].copy())
                    errs.append(ow[0] * (op - d.xpos[ob]))
                    if ow[1] > 0:
                        rows.append(ow[1] * self.jacr[:, da].copy())
                        errs.append(ow[1] * rotvec(oR @ d.xmat[ob].reshape(3, 3).T))
            viol = 0.0
            if keep_out and it % ko_every == 0:
                # full evaluation; in between, the active pairs are carried with their probe body (point in body
                # coordinates, clearance updated to first order along the stored normal)
                pb0 = self.probes(side)["b"]
                active = []
                for ko in keep_out:
                    sel, dist, xs, nrms, mgs = self._eval(side, ko)
                    pb = pb0
                    if getattr(ko, "probe", "") or getattr(ko, "relative", False):   # probe / relative / relax opt-ins
                        pb = self._probe_set(side, ko)["b"]
                        mgs = self._floor_mg(ko, mgs)
                    for k in np.nonzero(dist < mgs + ACTIVE_BAND + (0.01 if ko_every > 1 else 0.0))[0]:
                        b = int(pb[sel[k]])
                        Rb = d.xmat[b].reshape(3, 3)
                        active.append((b, Rb.T @ (xs[k] - d.xpos[b]), nrms[k].copy(), float(dist[k]), xs[k].copy(),
                                       float(mgs[k]), ko.weight))
            for b, loc, nrm, d0, x0, mgk, wk in active:
                x = d.xpos[b] + d.xmat[b].reshape(3, 3) @ loc
                dist = d0 + float(nrm @ (x - x0))
                if dist >= mgk + ACTIVE_BAND:
                    continue
                viol = max(viol, mgk - dist)
                mj.mj_jac(m, d, self.jacp, None, x, b)
                rows.append((wk * nrm @ self.jacp[:, da])[None, :])
                errs.append(np.array([wk * (mgk + 0.5 * ACTIVE_BAND - dist)]))
            q = d.qpos[qa].copy()
            for nm, terms, lo, hi in coupled:
                L = sum(c * d.qpos[qadr] for _, qadr, c in terms)
                rowv = np.zeros(n)
                for col, _, c in terms:
                    rowv[col] = c
                if L > hi - tm:
                    rows.append(w_tendon * rowv[None, :])
                    errs.append(np.array([w_tendon * (hi - tm - L)]))
                elif L < lo + tm:
                    rows.append(w_tendon * rowv[None, :])
                    errs.append(np.array([w_tendon * (lo + tm - L)]))
            for col, ba, bf in rh:                         # rhythm (opt-in): clav_elev <= c + k theta_h
                theta, dth = self._hum_elev(ba, bf, b_ch, da, j1, j2, jr)
                over = q[col] - (r_c + r_k * theta)
                if over > 0.0:
                    rowv = -r_k * dth
                    rowv[col] += 1.0
                    rows.append(r_w * rowv[None, :])
                    errs.append(np.array([-r_w * over]))
            J = np.vstack(rows)
            e = np.concatenate(errs)
            if (pe < tol_p and re < tol_r and viol <= 0.0 and it > 2 and (not keep_out or it % ko_every == 0)
                    and (comfort is None or dq_last < 2e-4)):
                break
            H = J.T @ J + damping * np.eye(n) + np.diag(w_nom)
            g = J.T @ e + w_nom * (q_nom - q)
            if comfort is not None:                       # comfort barrier (opt-in): 1/2 w s^2 outside the zone
                c_lo, c_hi, c_bl, c_bh, c_w = comfort
                over, under = q > c_hi, q < c_lo
                band = np.where(over, c_bh, c_bl)
                s_c = np.where(over, (q - c_hi) / c_bh, np.where(under, (q - c_lo) / c_bl, 0.0))
                H = H + np.diag(np.where(over | under, c_w / band ** 2, 0.0))
                g = g - c_w * s_c / band
            if cont is not None:                          # continuity (opt-in): pull toward the predicted posture
                q_c, w_c = cont
                H = H + np.diag(w_c)
                g = g + w_c * (q_c - q)
            dq = np.linalg.solve(H, g)
            # bounds: a joint on its (margin) limit whose step points outward is frozen and the step re-solved over
            # the others (a plain clip stalls the solve in a corner: the arm stopped 118 mm short with the elbow at
            # 42 deg because the clavicle and the wrist sat on their walls)
            free = np.ones(n, bool)
            for _ in range(3):
                out = free & (((q <= lo_m + 1e-9) & (dq < 0)) | ((q >= hi_m - 1e-9) & (dq > 0)))
                if not out.any():
                    break
                free &= ~out
                dq = np.zeros(n)
                if free.any():
                    f = np.nonzero(free)[0]
                    dq[f] = np.linalg.solve(H[np.ix_(f, f)], g[f])
            dq = np.clip(dq, -step, step)
            d.qpos[qa] = np.clip(q + dq, lo_m, hi_m)
            dq_last = float(np.max(np.abs(d.qpos[qa] - q)))
            self._fk()
        return pe, re

    def solve(self, side: str, goal: Pose, *, trunk: bool = False, keep_out: list[KeepOut] | None = None,
              q_nom: dict[str, float] | None = None, w_rot: float = 0.5, margin_deg: float = 6.0,
              iters: int = 200, extra_points: list[tuple] | None = None, trunk_mode: str = "auto",
              hand_q: dict[str, float] | None = None, keep_other: bool = False, restarts: bool | None = None,
              clavicle: bool = True, tol_pos: float = 0.005, tol_rot_deg: float = 5.0,
              w_trunk: float = 3e-3, w_center: float = 0.0, center_joints=CENTER_JOINTS,
              trunk_limit_deg: dict | None = None, trunk_bounds: dict | None = None,
              q_cont: dict[str, float] | None = None, w_cont: float | dict = 0.0,
              continuation: bool = True, err: str | None = None,
              joint_cost: dict | None = None, rhythm: dict | bool | None = None,
              comfort: dict | bool | None = None) -> IKSolution:
        """Damped least squares from the model's current pose. `extra_points`: [(body, local, world_target, w)] for
        fingertip-level goals (e.g. the thumb pad on the object). Returns the solution without applying it to any
        buffer; the caller reads `targets` and feeds them to a motion track. The private model is LEFT at the solution
        (FK queries then describe it): sync / set_commanded before the next solve, or use reachable().

        hand_q: hand actuator targets set before solving (e.g. the grasp shape), so the finger keep-outs are checked
        in that posture. keep_other: with the trunk moving, the other arm keeps its wrist pose (its joints are solved
        too and returned). ok = position within tol_pos, orientation within tol_rot_deg and no keep-out penetration
        (intrusions into the margins are reported in keepout_violation_m and in the note). Restarts from SEEDS when
        the first solve is not ok (restarts=None: only for plan-time solves, iters >= 100; a per-tick warm-started solve
        with few iterations never restarts); the best (errors, then penetration, then margins) is returned.

        Range centering (a posture priority: people reaching across the midline spread the motion over the
        trunk and shoulder rather than parking the wrist at its end of range): w_center > 0 pulls each joint in
        `center_joints` (default the forearm and wrist) toward the middle of its range with weight
        w_center x (2 / range)^2, i.e. a unit cost at the range end; the trunk's own pull toward its start posture is
        w_trunk x TRUNK_COST / range^2 / 4, so w_center > w_trunk trades trunk motion for wrist margin.
        trunk_limit_deg = {"flex": 15, "rot": 15, "lat": 5} caps the trunk joints at start +- that (a comfortable
        range), so the centering cannot buy wrist margin with an uncomfortable lean. trunk_bounds = {joint: (lo, hi)}
        (rad, absolute) narrows those joints' limits further (e.g. a reach that may lean forward but not back:
        ArmDriver.trunk_bounds).

        Opt-ins (defaults = unchanged): q_cont = {joint: rad} and w_cont > 0 pull each named solved joint
        toward that value with weight w_cont per rad^2 (a float, or {joint: weight}; continuity of a per-tick solve:
        ArmDriver.ik_cont);
        continuation=False skips the plan-time "goal alone first" phase (a start beside the table would be dragged
        into it by the goal-only iterations and the keep-outs then hold it there: penetrating plan-time solutions,
        Reach feasible="project").

        err (opt-in): None = solve_defaults.get("err", "legacy"). "legacy" (default): ok, pos_err_m / rot_err_rad
        and the restart choice use the error measured before the last DLS step (as before; the true error at the
        returned posture is in pos_err_final_m / rot_err_final_rad / ok_final). "final": all of them use the error at
        the returned posture.

        joint_cost (opt-in; None = solve_defaults.get("joint_cost")): {arm joint suffix: multiplier} on that
        joint's pull toward q_nom (default its start), e.g. {"clav_elev": 20, "clav_prot": 20}: the arm moves the
        clavicle less than the glenohumeral joint, as people do (scapulohumeral rhythm: the SC joint elevates ~5-11 deg
        over a full arm elevation, Ludewig et al. 2009). With body v4's SC pivot the clavicle is a cheap way to move
        the hand and an equal-cost IK over-uses it.

        rhythm: scapulohumeral-rhythm coupling, a soft one-sided row clav_elev <= c + k x humerothoracic
        elevation for each solved arm (RHYTHM_PARAMS: k 10/120, c 4 deg, w 1; Ludewig 2009). None = solve_defaults
        ["rhythm"], else HGB_IK_RHYTHM, else RHYTHM_DEFAULT; False = off; True = RHYTHM_PARAMS; a dict overrides keys.

        comfort (opt-in): joint-comfort preference, a dead-zone barrier that keeps the forearm and wrist
        (COMFORT_PARAMS["joints"]) inside their comfortable zone (COMFORT_ZONE_DEG, sourced; other joints: the inner
        1 - 2 frac of the range) when the arm's redundancy (elbow swivel, clavicle, and the trunk when it is solved)
        allows it; the last DLS phase solves the goal alone from that posture, so pos_err / rot_err are the legacy
        solve's. None = solve_defaults["comfort"], else HGB_IK_COMFORT, else COMFORT_DEFAULT; False = off; True =
        COMFORT_PARAMS; a dict overrides keys: {"joints": (suffixes or full names), "w": float | {suffix: float},
        "frac": 0.2, "zone_deg": {suffix: (lo, hi)}, "tick": False}. Plan-time solves only (iters >= 100) unless
        "tick" is set. Zero cost (and an unchanged solution) for a posture already
        inside the zones. Combine with rhythm / joint_cost so the relief does not come from a shrug."""
        if err is None:
            err = str((self.solve_defaults or {}).get("err", "legacy"))
        if err not in ("legacy", "final"):
            raise ValueError(f"Kin.solve err={err!r} ('legacy' | 'final')")
        if restarts is None:
            restarts = iters >= 100
        if self.solve_defaults:
            if w_center == 0.0 and "w_center" in self.solve_defaults:
                w_center = float(self.solve_defaults["w_center"])
            if center_joints is CENTER_JOINTS and "center_joints" in self.solve_defaults:
                center_joints = tuple(self.solve_defaults["center_joints"])
            if trunk_limit_deg is None and "trunk_limit_deg" in self.solve_defaults:
                trunk_limit_deg = dict(self.solve_defaults["trunk_limit_deg"])
            if trunk_bounds is None and self.solve_defaults.get("trunk_bounds"):   # opt-in: an ABSOLUTE trunk box
                trunk_bounds = dict(self.solve_defaults["trunk_bounds"])           # for every solve (standing.trunk_box)
            if joint_cost is None and self.solve_defaults.get("joint_cost"):
                joint_cost = dict(self.solve_defaults["joint_cost"])
                if self.solve_defaults.get("joint_cost_relax"):     # the 10:10 variant (open_lever_door's v4 plan)
                    joint_cost["_relax"] = 1.0
        if rhythm is None:
            if self.solve_defaults and "rhythm" in self.solve_defaults:
                rhythm = self.solve_defaults["rhythm"]
            else:
                ev = _rhythm_from_env()
                rhythm = RHYTHM_DEFAULT if ev == "unset" else ev
        if rhythm is True:
            rhythm = dict(RHYTHM_PARAMS)
        elif isinstance(rhythm, dict):
            rhythm = {**RHYTHM_PARAMS, **rhythm}
        else:
            rhythm = None
        if comfort is None:
            if self.solve_defaults and "comfort" in self.solve_defaults:
                comfort = self.solve_defaults["comfort"]
            else:
                ev = _comfort_from_env()
                comfort = COMFORT_DEFAULT if ev == "unset" else ev
        if comfort is True:
            comfort = dict(COMFORT_PARAMS)
        elif isinstance(comfort, dict):
            comfort = {**COMFORT_PARAMS, **comfort}
        else:
            comfort = None
        if comfort and iters < 100 and not comfort.get("tick"):
            comfort = None      # plan-time solves only: a per-tick warm-started solve follows its planned path
                                # (burner_stir's closed-loop knob turn failed with the term on in every tick)
        if hand_q:
            self.set_commanded(hand_q)
        q_start = self.d.qpos.copy()
        arm = arm_joints(side) if clavicle else [f"{side}_{j}" for j in ARM[2:]]
        tries = [False, True] if (trunk and trunk_mode == "auto") else [bool(trunk)]
        best = None
        # opt-ins (KeepOut probe / relative / relax; none given = the old path exactly)
        hm6n = bool(keep_out) and any(getattr(ko, "probe", "") or getattr(ko, "relative", False) for ko in keep_out)
        relax_ko = [ko for ko in (keep_out or []) if ko.probe == "other" and ko.relax] if hm6n else []
        self._ko_floor = ({id(ko): self._eval(side, ko)[1].copy() for ko in keep_out if ko.relative}
                          if hm6n else {})
        try:
            return self._solve_tries(side, goal, tries, arm, keep_out, hm6n, relax_ko, keep_other, q_start, restarts,
                                     q_nom, w_rot, margin_deg, iters, extra_points, tol_pos, tol_rot_deg, w_trunk,
                                     w_center, center_joints, trunk_limit_deg, trunk_bounds, q_cont, w_cont,
                                     continuation, err, joint_cost, rhythm, comfort)
        finally:
            self._ko_floor = {}

    def _solve_tries(self, side, goal, tries, arm, keep_out, hm6n, relax_ko, keep_other, q_start, restarts, q_nom,
                     w_rot, margin_deg, iters, extra_points, tol_pos, tol_rot_deg, w_trunk, w_center, center_joints,
                     trunk_limit_deg, trunk_bounds, q_cont, w_cont, continuation, err, joint_cost, rhythm,
                     comfort=None):
        best = None
        ko_all = keep_out
        for use_trunk in tries:
            names = (list(TRUNK) if use_trunk else []) + arm
            other = None
            s2 = "L" if side == "R" else "R"
            if use_trunk and keep_other:
                names = names + arm_joints(s2)
                ob = self.m.body(f"{SIDE[s2]}Hand").id
                other = (ob, self.d.xpos[ob].copy(), self.d.xmat[ob].reshape(3, 3).copy(), None)
            idle = None
            if hm6n:
                # a "trunk" keep-out acts only when the trunk moves; an "other" one when the trunk moves or the idle
                # arm is relaxed (solved too, pulled toward its rest posture)
                keep_out = [ko for ko in ko_all if not ko.probe or (ko.probe == "trunk" and use_trunk)
                            or (ko.probe == "other" and (use_trunk or bool(relax_ko)))]
                if relax_ko:
                    if not (use_trunk and keep_other):
                        names = names + arm_joints(s2)
                    if other is None and any(ko.relax == "hold" for ko in relax_ko):
                        # relax "hold": the idle wrist keeps its world pose at the solve's start (the resting hand
                        # stays on the thigh; the arm folds as the shoulder moves with the trunk)
                        ob = self.m.body(f"{SIDE[s2]}Hand").id
                        self.d.qpos[:] = q_start
                        self._fk()
                        hw = next((ko.hold_w for ko in relax_ko if ko.relax == "hold"), None)
                        other = (ob, self.d.xpos[ob].copy(), self.d.xmat[ob].reshape(3, 3).copy(),
                                 tuple(hw) if hw is not None else HOLD_W)
                    rest = {}
                    for ko in relax_ko:
                        rest.update(ko.rest or {})
                    idle = {n: float(rest.get(n, q_start[self.qadr[self.index[n]]])) for n in arm_joints(s2)}
            starts = [None] + (list(SEEDS) if restarts else [])
            for seed in starts:
                self.d.qpos[:] = q_start
                if seed is not None:
                    for jn, v in zip(ARM[2:], seed):
                        self.d.qpos[self.qadr[self.index[f"{side}_{jn}"]]] = math.radians(v)
                self._fk()
                sol = self._solve_once(side, names, goal, keep_out, q_nom, w_rot, margin_deg, iters, extra_points,
                                       other, q_start, tol_pos, tol_rot_deg, w_trunk, use_trunk,
                                       w_center, center_joints, trunk_limit_deg, trunk_bounds,
                                       **({"q_cont": q_cont, "w_cont": w_cont} if _cont_on(q_cont, w_cont) else {}),
                                       **({} if continuation else {"continuation": False}),
                                       **({"err_final": True} if err == "final" else {}),
                                       **({"joint_cost": joint_cost} if joint_cost else {}),
                                       **({"rhythm": rhythm} if rhythm else {}),
                                       **({"comfort": comfort} if comfort else {}),
                                       **({"idle": idle} if idle else {}))
                if best is None or sol[0] < best[0]:
                    best = sol
                if best[1].ok:
                    break
            if best[1].ok:
                break
        self.d.qpos[:] = best[1].qpos
        self._fk()
        return best[1]

    def _solve_once(self, side, names, goal, keep_out, q_nom, w_rot, margin_deg, iters, extra_points, other, q_start,
                    tol_pos, tol_rot_deg, w_trunk, use_trunk, w_center=0.0, center_joints=CENTER_JOINTS,
                    trunk_limit_deg=None, trunk_bounds=None, q_cont=None, w_cont=0.0, continuation=True,
                    err_final=False, joint_cost=None, rhythm=None, idle=None, comfort=None):
        ids, lo, hi, lo_m, hi_m = self._limits(names, margin_deg)
        qa = self.qadr[ids]
        q0 = self.d.qpos[qa].copy()
        qs = q_start[qa]
        qn = np.array([(q_nom or {}).get(nm, qs[k]) for k, nm in enumerate(names)])
        rng = np.maximum(hi - lo, 1e-3)
        is_trunk = np.array([nm in TRUNK for nm in names])
        mult = np.array([TRUNK_COST.get(nm.split("_")[-1], 1.0) if nm in TRUNK else 1.0 for nm in names])
        w1 = np.where(is_trunk, w_trunk * mult * (1.0 / rng) ** 2 / 4.0, 1e-3)
        w2 = np.where(is_trunk, w1, 1e-5)
        if joint_cost:                  # opt-in per-joint cost multipliers (solve's joint_cost)
            relax = bool(joint_cost.get("_relax"))
            jm = np.array([1.0 if nm in TRUNK else float(joint_cost.get(nm.split("_", 1)[-1], 1.0)) for nm in names])
            # a costed joint keeps its pull in the last phase too (the other arm joints' pull relaxes 1e-3 -> 1e-5 there,
            # which left the final posture's clavicle unconstrained: reset_gfci's 35 deg shrug was unchanged at 20x)
            w2 = w2 * jm if relax else np.where(jm > 1.0, w1 * jm, w2 * jm)   # relax: solve_defaults joint_cost_relax
            w1 = w1 * jm
        if w_center > 0:
            cj = np.array([nm.split("_", 1)[-1] in center_joints or nm in center_joints for nm in names])
            qn = np.where(cj, 0.5 * (lo + hi), qn)
            wc = w_center * (2.0 / rng) ** 2
            w1 = np.where(cj, wc, w1)
            w2 = np.where(cj, wc, w2)
        if idle:                        # relaxed idle arm: pulled toward its rest posture (1e-3 / rad^2, both
            ij = np.array([nm in idle for nm in names])          # phases), moved only by its keep-outs
            qn = np.where(ij, np.array([idle.get(nm, 0.0) for nm in names]), qn)
            w1 = np.where(ij, 1e-3, w1)
            w2 = np.where(ij, 1e-3, w2)
        if trunk_limit_deg:
            for k, nm in enumerate(names):
                if nm in TRUNK:
                    lim = trunk_limit_deg.get(nm.split("_")[-1])
                    if lim is not None:
                        lo_m[k] = max(lo_m[k], qs[k] - math.radians(lim))
                        hi_m[k] = min(hi_m[k], qs[k] + math.radians(lim))
        if trunk_bounds:
            for k, nm in enumerate(names):
                b = trunk_bounds.get(nm)
                if b is not None:
                    lo2, hi2 = max(lo_m[k], float(b[0])), min(hi_m[k], float(b[1]))
                    if lo2 <= hi2:
                        lo_m[k], hi_m[k] = lo2, hi2
        self.d.qpos[qa] = np.clip(q0, lo_m, hi_m)
        self._fk()
        # continuation: the goal alone first (a start pose under the table would otherwise be pushed further under
        # by the table keep-out: IK places the goal posture, it is not a path planner), then the keep-outs, then the
        # nominal pull relaxed
        n1 = iters // 4 if (keep_out and iters >= 100 and continuation) else 0   # plan-time solves only (a per-tick
                                                                   # solve keeps the keep-outs on from its 1st step)
        cf = self._comfort_rows(names, lo, hi, comfort, idle) if comfort else None   # opt-in (None = old path)
        cfk = {"comfort": cf} if cf is not None else {}
        if n1:
            self._dls(side, names, goal, None, qn, w1, w_rot, lo_m, hi_m, n1, extra_points, other, rhythm=rhythm,
                      **cfk)
        ck = {}
        if _cont_on(q_cont, w_cont):
            # continuity (opt-in): every solved joint named in q_cont is pulled toward its value there
            # (the caller's prediction of this tick's posture) with weight w_cont per rad^2, so a conflicted goal (keep-
            # outs, walls) cannot flip the solution to another branch in one tick; joints not named are not pulled
            qc = np.array([float(q_cont.get(nm, 0.0)) for nm in names])
            wf = (lambda nm: float(w_cont.get(nm, 0.0))) if isinstance(w_cont, dict) else (lambda nm: float(w_cont))
            wc = np.array([wf(nm) if nm in q_cont else 0.0 for nm in names])
            ck = {"cont": (qc, wc)}
        if rhythm:
            ck["rhythm"] = rhythm
        self._dls(side, names, goal, keep_out, qn, w1, w_rot, lo_m, hi_m, iters // 2 - n1, extra_points, other, **ck,
                  **cfk)
        if cf is not None:
            # last phase: the goal alone from the comfort posture (the relaxed pull holds that posture, not the
            # start, so the relief is kept and the error is the legacy solve's)
            qn = self.d.qpos[qa].copy()
        pe, re = self._dls(side, names, goal, keep_out, qn, w2, w_rot, lo_m, hi_m, iters - iters // 2, extra_points,
                           other, **ck)
        # _dls returns the error at the start of its last iteration (before that step); the error at the
        # posture actually returned (the model holds it: _dls ends with _fk after its step, or broke before stepping)
        bw = self.m.body(f"{SIDE[side]}Hand").id
        pe_f = float(np.linalg.norm(goal.p - self.d.xpos[bw]))
        re_f = (float(np.linalg.norm(rotvec(goal.R @ self.d.xmat[bw].reshape(3, 3).T)))
                if (goal.R is not None and w_rot > 0) else 0.0)
        if err_final:
            pe, re = pe_f, re_f
        cl = self.clearances(side, keep_out)
        viol, pen = 0.0, 0.0
        for i, ko in enumerate(keep_out or []):
            if getattr(ko, "relative", False):   # per probe vs its floored margin (penetration beyond the start)
                sel, dist, _, _, mgs = self._eval(side, ko)
                if len(sel):
                    mge = self._floor_mg(ko, mgs)
                    viol = max(viol, float(np.max(mge - dist)))
                    pen = max(pen, float(np.max(np.minimum(mge, 0.0) - dist)))
                continue
            nm = ko.name or f"{ko.kind}{i}"
            for grp, v in cl.get(nm, {}).items():
                mg = ko.margin if ko.margin is not None else GROUP_MARGIN.get(grp, 0.005)
                viol = max(viol, mg - v)
                pen = max(pen, -v)
        q = self.d.qpos[qa]
        margins = {nm: round(math.degrees(min(q[k] - lo[k], hi[k] - q[k])), 2) for k, nm in enumerate(names)}
        tmarg = {}
        for nm, terms, tlo, thi in self.coupled:
            if any(t[1] in set(qa.tolist()) for t in terms):
                L = sum(c * self.d.qpos[qadr] for _, qadr, c in terms)
                tmarg[nm] = round(math.degrees(min(L - tlo, thi - L)), 2)
        lean = {nm: round(math.degrees(q[k] - qs[k]), 2) for k, nm in enumerate(names)
                if nm in TRUNK and abs(q[k] - qs[k]) > math.radians(0.2)}
        ok = bool(pe <= tol_pos and re <= math.radians(tol_rot_deg) and pen <= 1e-4)
        ok_f = bool(pe_f <= tol_pos and re_f <= math.radians(tol_rot_deg) and pen <= 1e-4)
        notes = []
        if pe > tol_pos or re > math.radians(tol_rot_deg):
            notes.append("goal not reached")
        if pen > 1e-4:
            notes.append(f"keep-out penetrated by {pen * 1e3:.1f} mm")
        elif viol > 1e-4:
            notes.append(f"keep-out margin intruded by {viol * 1e3:.1f} mm")
        if use_trunk:
            notes.append("trunk used")
        sol = IKSolution(ok=ok, pos_err_m=pe, rot_err_rad=re, targets={nm: float(q[k]) for k, nm in enumerate(names)},
                         margins=margins, keepout_violation_m=max(0.0, viol), note="; ".join(notes), clearances=cl,
                         lean_deg=lean, penetration_m=max(0.0, pen), qpos=self.d.qpos.copy(), joints=list(names),
                         tendon_margins=tmarg, pos_err_final_m=pe_f, rot_err_final_rad=re_f, ok_final=ok_f)
        score = (0 if ok else 1, pe * 1e3 + 2.0 * math.degrees(re) + 1e3 * pen + 10.0 * viol * 1e3
                 - 0.1 * min(min(margins.values()), 10.0))
        return score, sol

    def reachable(self, side: str, goal: Pose, trunk: bool = False, **kw) -> IKSolution:
        """A plan-time check from the current pose, restored afterwards."""
        q = self.d.qpos.copy()
        try:
            return self.solve(side, goal, trunk=trunk, **kw)
        finally:
            self.d.qpos[:] = q
            self._fk()

    def choose(self, side: str, goals: list[Pose], **kw) -> tuple[int, IKSolution]:
        """The best of several candidate goals (e.g. one grasp pose per azimuth): every one is solved from the current
        pose (restored afterwards); the winner is ok first, then no margin intrusion, then the least trunk lean and the
        largest joint margin. Returns (index, its IKSolution)."""
        best = None
        for i, g in enumerate(goals):
            s = self.reachable(side, g, **kw)
            lean = sum(abs(v) for v in s.lean_deg.values())
            key = (0 if s.ok else 1, round(s.keepout_violation_m * 1e3, 0), s.pos_err_m * 1e3 + math.degrees(s.rot_err_rad)
                   if not s.ok else 0.0, lean - 0.5 * min(min(s.margins.values()), 12.0))
            if best is None or key < best[0]:
                best = (key, i, s)
        return best[1], best[2]

    def load_offsets(self, side: str, mass_kg: float, p_world, s: float = 1.0, joints=None) -> dict[str, float]:
        """Joint-target offsets that make the arm's PD servos carry a held load (the policy-side answer of the
        kp feed-forward review): dq_i = tau_i / kp_i(s) with tau = J(p)^T (m g) at the load's point of application
        p_world (its centre of mass; the private model must hold the current pose). kp_i(s) = kp_i x max(s, 0.4) under
        body v3 (the gravity term and kp follow s); ramp the caller's targets by these offsets over the lift and remove
        them over the release. Only for a held object: the body already compensates its own limbs. Returns a dict
        {actuator: dq (rad)} over the arm joints (default arm_joints(side))."""
        import numpy as np
        m, d = self.m, self.d
        names = list(joints) if joints is not None else arm_joints(side)
        ids = np.array([self.index[n] for n in names])
        da = self.dadr[ids]
        b = m.body(f"{SIDE[side]}Hand").id
        jacp = np.zeros((3, m.nv))
        self.mj.mj_jac(m, d, jacp, None, np.asarray(p_world, float), b)
        tau = jacp[:, da].T @ np.array([0.0, 0.0, -9.81 * float(mass_kg)])        # torque the load applies
        kp = np.asarray(self.info["kp"], float)[ids] * max(float(s), 0.4)
        out = {}
        for k, n in enumerate(names):
            if kp[k] > 1e-9:
                out[n] = float(-tau[k] / kp[k])                                    # offset that cancels it
        return out

    def jacobian_step(self, side: str, dp: np.ndarray, dR: np.ndarray | None = None, *, joints=None,
                      damping: float = 1e-4, w_rot: float = 0.5, margin_deg: float = 2.0) -> dict[str, float]:
        """One damped Jacobian step for small closed-loop corrections (a homing term), in actuator space: the arm
        joint increments (rad) that move the wrist by dp (m) and rotate it by dR (a rotation vector, or a 3x3
        matrix) at the model's current pose, clipped so no joint passes margin_deg inside its range."""
        names = list(joints) if joints is not None else [f"{side}_{j}" for j in ARM[2:]]
        ids, lo, hi, lo_m, hi_m = self._limits(names, margin_deg)
        da = self.dadr[ids]
        bw = self.m.body(f"{SIDE[side]}Hand").id
        self.mj.mj_jac(self.m, self.d, self.jacp, self.jacr, self.d.xpos[bw], bw)
        rows, errs = [self.jacp[:, da].copy()], [np.asarray(dp, float)]
        if dR is not None:
            w = np.asarray(dR, float)
            w = rotvec(w) if w.shape == (3, 3) else w
            rows.append(w_rot * self.jacr[:, da].copy())
            errs.append(w_rot * w)
        J, e = np.vstack(rows), np.concatenate(errs)
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(e)), e)
        q = self.d.qpos[self.qadr[ids]]
        dq = np.clip(q + dq, lo_m, hi_m) - q
        return {n: float(v) for n, v in zip(names, dq)}
