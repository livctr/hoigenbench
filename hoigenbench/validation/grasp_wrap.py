"""A natural wrap grasp of a glass (a truncated cone) with the v2 / v3 hand: planner, standalone physics check, CLI.

    from hoigenbench.validation.grasp_wrap import Cone, plan_wrap, glass_cone
    cone = glass_cone()                                      # drink_water's glass: cup_of_water.CUP_PARAMS (outer wall)
    plan = plan_wrap(hp, cone, h_palm=0.050)                 # hp: hand.build_hand(...) of the subject's right hand
    plan.T_hand         # (pos, R): the {Side}Hand frame in the cone frame (cone base centre at the origin, axis +z)
    plan.q_closed       # actuator targets at contact (joint angles, curl tendons), rad
    plan.q_pre          # the open preshape the closure starts from
    plan.report         # per-site distance to the wall, azimuth, height; thumb joint margins

What "natural" means here (the thumb wraps around the cup, so gravity and friction help keep the cup in the grip),
and how it is encoded:
* the thumb curls round the far side opposing the fingers: the palmar surface of its proximal phalanx and its distal
  pad lie on the wall, pad facing the axis, the thenar eminence on the wall; every thumb joint stays inside the middle
  of its range (a soft pull to the window's middle plus a stiff wall 6 deg inside the limits, so the hold leaves the
  muscles, not the joint stops, to carry the load: the earlier grasp held the thumb on its radial-extension stop and
  the stop reacted the fingers' squeeze);
* the four fingers wrap the near side: proximal and middle phalanges and the distal pads on the wall, the mid-palm and
  the thenar in contact (palm-first closure, no fingertip-first tipping of a free glass);
* the hand height is chosen so that the ring of thumb, web and index sits where the taper is narrower below it: the
  glass cannot drop through a closed ring whose radius it exceeds lower down, so gravity wedges it in (the glass is
  3.8 deg wider at the top); friction carries the rest;
* the thumb pad lands on the BODY of the glass (33-60 mm above the base, 38+ mm below the rim), its distal phalanx
  roughly horizontal, opposite the index / middle middle phalanges (2026-11-13: not on the rim). On the
  SMPL-X v3 hand this needs the knuckle line tilted ~30 deg (little finger lower), the palm contact at the metacarpal
  heads 35-40 mm up and the thumb CMC at ~55 deg of palmar abduction (its 6 deg wall; Barakat 2013: 61 +- 4) with
  radial 32-39, MCP 27-34, IP 26-29 deg: results/body_v3/smplx/grasp2/plan_body_t30_z60/.
The planner is kinematic (scipy least squares over the wrist pose and the hand's joints on the hand's own MuJoCo
model); `simulate_wrap` checks the result in physics: a floating hand welded to a mocap (hand.HandSim), the glass a
free convex mesh of the cone of the glass's mass, approach along the palm normal, closure at an effort, lift and hold.

Posture references (what to compare the solved angles with): Buchholz & Armstrong 1992 (J Biomech 25:149) kinematic model of cylindrical power grasps, finger MCP /
PIP / DIP flexion falling with cylinder size (65 mm: roughly MCP 40-50, PIP 50-65, DIP 20-35 deg); Lee & Rim 1991 and
Lee & Jung 2014 (Appl Ergon) measured cylindrical-grip finger angles; thumb MCP ~20-30 and IP ~20-40 deg in power
grasps (Hume et al. 1990's functional range: MCP 21, IP 18 mean over daily tasks). The solved angles are reported
next to these bands by `compare_with_literature`.

Contact sites (hand frame, from the built hand's geometry): the palm's capsules' palmar surface points, the thenar
pad, each finger phalanx capsule's palmar surface midpoint, the distal pads (hand.pad_anchors), the thumb's proximal
phalanx palmar midpoint and distal pad. Non-penetration is enforced for every hand capsule.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hoigenbench.sim import hand as H
from hoigenbench.sim.hand import DIP_COEF, FREE_RATIO, HandParts, HandSim, build_hand

D = math.radians
R2D = math.degrees
LONG = ("index", "middle", "ring", "little")
SOMA = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
SUBJECTS = {"c000": {"set": "clinicians", "version": "v2", "id": "c000"},
            "smplx": {"set": "smplx", "version": "v1_1", "id": "neutral"}}
PRESET_V3 = {"colliders": "capsule", "contact": "v3", "selfcol": "v3"}
END_MARGIN_DEG = 6.0                   # "near a limit" = within this of a hard range end (grasps.END_MARGIN)
THUMB_FUNCTIONAL = {"mcp": 21.0, "ip": 18.0}   # deg, mean thumb MCP / IP flexion over daily tasks (Hume et al. 1990)
LITERATURE = {                         # deg, cylindrical power grasp of a ~65 mm cylinder (see the module docstring)
    "finger_mcp": (35.0, 60.0), "finger_pip": (45.0, 75.0), "finger_dip": (15.0, 45.0),
    "thumb_mcp": (10.0, 40.0), "thumb_ip": (10.0, 45.0),
}


# =================================================================================================================
# the object
# =================================================================================================================
@dataclass
class Cone:
    """A truncated cone standing on z = 0 (base centre at the origin, axis +z): outer radius r(z) linear from
    (z0, r0) to (z1, r1). `mass` is the whole glass's (with its water) for simulate_wrap."""
    z0: float
    r0: float
    z1: float
    r1: float
    mass: float = 0.393
    name: str = "glass"

    @property
    def slope(self) -> float:
        return (self.r1 - self.r0) / (self.z1 - self.z0)

    @property
    def taper_deg(self) -> float:
        return R2D(math.atan(self.slope))

    def radius(self, z) -> np.ndarray:
        return self.r0 + (np.asarray(z, float) - self.z0) * self.slope

    def sdf(self, p: np.ndarray) -> np.ndarray:
        """Signed distance (m) to the lateral wall (its infinite extension), + outside. p (..., 3)."""
        p = np.asarray(p, float)
        rho = np.hypot(p[..., 0], p[..., 1])
        return (rho - self.radius(p[..., 2])) * math.cos(math.atan(self.slope))

    def normal(self, p: np.ndarray) -> np.ndarray:
        """Outward unit normal of the wall at the point's azimuth."""
        p = np.asarray(p, float)
        rho = max(float(np.hypot(p[0], p[1])), 1e-9)
        a = math.atan(self.slope)
        return np.array([p[0] / rho * math.cos(a), p[1] / rho * math.cos(a), -math.sin(a)])

    def azimuth_deg(self, p) -> float:
        return R2D(math.atan2(float(p[1]), float(p[0])))

    def centroid_z(self) -> float:
        """Height of the solid truncated cone's centroid above z = 0 (its base at z0 included as solid)."""
        a, b, h = self.r0, self.r1, self.z1 - 0.0
        r0 = self.radius(0.0)
        return float(h * (r0 * r0 + 2 * r0 * b + 3 * b * b) / (4 * (r0 * r0 + r0 * b + b * b)))

    def mesh(self, n: int = 48) -> np.ndarray:
        """Vertices of the solid (convex) cone for a MuJoCo mesh geom."""
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        ring = np.c_[np.cos(t), np.sin(t)]
        return np.r_[np.c_[self.radius(0.0) * ring, np.zeros(n)], np.c_[self.r1 * ring, np.full(n, self.z1)]]


def glass_cone(params: dict | None = None, mass: float | None = None) -> Cone:
    """drink_water's glass as cup_of_water builds it (outer wall; base thickness = wall)."""
    from hoigenbench.validation.cup_of_water import CUP_PARAMS
    p = {**CUP_PARAMS, **(params or {})}
    t = float(p["wall"])
    z0 = t                                                  # the inner floor; the wall below is the base
    return Cone(0.0, float(p["inner_radius_bottom"]) + t, z0 + float(p["inner_height"]),
                float(p["inner_radius_top"]) + t, mass=0.393 if mass is None else float(mass))


# =================================================================================================================
# the hand as a kinematic model
# =================================================================================================================
def _strip_forearm(hp: HandParts) -> HandParts:
    """A HandParts for a standalone rig: the body's forearm exclude pairs have no body here."""
    cx = "\n".join(l for l in hp.contact_xml.split("\n") if "ForeArm" not in l)
    return dataclasses.replace(hp, contact_xml=cx, excludes=[e for e in hp.excludes if "ForeArm" not in e])


class HandKin:
    """Forward kinematics of a built hand on its own MuJoCo model (hand frame = world: the wrist at the origin,
    identity rotation), with its contact sites and capsules; joint targets by actuator name (curl -> pip / dip at
    the free ratio)."""

    def __init__(self, hp: HandParts, pads: bool = True):
        import mujoco
        self.mj = mujoco
        self.hp = hp = _strip_forearm(hp)
        self.sim = HandSim([hp], wrist_pos={hp.side: (0.0, 0.0, 0.0)}, pads=pads, gravity=False)
        self.m, self.d = self.sim.model, self.sim.data
        self.p = "R" if hp.side == "Right" else "L"
        self.qadr = self.sim.qadr
        self.range = {j["name"]: tuple(j["range"]) for j in hp.joints}
        self.act_names = [a["name"] for a in hp.actuators]
        self.ctrl = {a["name"]: tuple(a["ctrlrange"]) for a in hp.actuators}
        self.pads = {a.body: a for a in hp.pad_anchors}
        hand_bodies = set(hp.body_names)
        self.caps = []                                   # (body id, p0, p1, r) in body frames, hand capsules only
        for g in range(self.m.ngeom):
            b = self.m.geom_bodyid[g]
            if self.m.body(b).name not in hand_bodies or self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                continue
            r, hl = float(self.m.geom_size[g, 0]), float(self.m.geom_size[g, 1])
            ax = Rotation.from_quat(self.m.geom_quat[g][[1, 2, 3, 0]]).apply([0, 0, 1.0])
            c = self.m.geom_pos[g].copy()
            self.caps.append((int(b), c - hl * ax, c + hl * ax, r))
        # palmar directions per body (hand frame at rest = body frames): fingers from joint_frames' n, thumb its pad
        self.palmar = {}
        P = np.asarray([hp.info["rest_joint_pos"][H.body_name(hp.side, j)] for j in range(25) if j not in H.END])
        n_p = self._palm_normal()
        for f in LONG:
            j1 = H.JOINTS.index(SOMA[f] + "1")
            for k in (0, 1, 2, 3):
                self.palmar[H.body_name(hp.side, j1 + k)] = n_p
        tp = self.pads.get(H.body_name(hp.side, 3))
        tn = np.asarray(tp.normal, float) if tp is not None else n_p
        rp3 = hp.info["rest_joint_pos"]
        self.thumb_dp_axis = np.asarray(tp.axis, float) if tp is not None else \
            (np.asarray(rp3[H.body_name(hp.side, 3)]) * 0 + np.array([-1.0, 0.0, 0.0]))
        for j in (2, 3):
            self.palmar[H.body_name(hp.side, j)] = tn
        self.palmar[H.body_name(hp.side, 0)] = n_p
        self.n_p = n_p

    def _palm_normal(self) -> np.ndarray:
        rp = self.hp.info["rest_joint_pos"]
        S = self.hp.side
        P0, P6, P21 = (np.asarray(rp[f"{S}Hand{s}"]) if s else np.asarray(rp[f"{S}Hand"]) for s in ("", "Index2", "Pinky2"))
        n = np.cross(P6 - P0, P21 - P0)
        n /= np.linalg.norm(n)
        return n if n[2] < 0 else -n

    # -- state
    def set_q(self, q: dict[str, float]) -> None:
        d = self.d
        for n, v in q.items():
            if n in self.qadr:
                d.qpos[self.qadr[n]] = v
            elif n.endswith("_curl"):
                b = n[:-5]
                pip = v / (1 + DIP_COEF * FREE_RATIO)
                d.qpos[self.qadr[b + "_pip_flex"]] = pip
                d.qpos[self.qadr[b + "_dip_flex"]] = FREE_RATIO * pip
        self.mj.mj_kinematics(self.m, d)

    def body(self, name: str):
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def pad(self, body: str):
        a = self.pads[body]
        p, R = self.body(body)
        return p + R @ np.asarray(a.pos), R @ np.asarray(a.normal)

    def surface_point(self, body: str, which: str = "mid"):
        """The palmar surface point of a body's (first / longest) capsule: axis point + radius along the palmar
        direction, and that direction (hand frame)."""
        b = self.m.body(body).id
        cs = [c for c in self.caps if c[0] == b]
        if not cs:
            return None, None
        c = max(cs, key=lambda c: np.linalg.norm(c[2] - c[1]))
        p, R = self.body(body)
        n = R @ self.palmar[body]
        t = {"mid": 0.5, "prox": 0.3, "dist": 0.7}[which]
        axis_pt = p + R @ (c[1] + t * (c[2] - c[1]))
        return axis_pt + c[3] * n, n

    PALM_FRAC = 1.0       # the palm contact of a glass-sized wrap: the metacarpal heads (the MCP row). A 31 mm glass
                          # tangent to the palm reaches 31 mm proximally of its contact; seated any deeper in the
                          # palm (the hollow under the shafts is 10-15 mm less palmar than the eminences and the
                          # heads) its proximal edge runs into the thumb's metacarpal, and against the palm's centre
                          # the MCP row sits past the glass's side (the fingers would bend 85 deg at the knuckle)

    def palm_site(self, frac: float | None = None):
        """The palm's contact point and its outward (palmar) normal: the most palmar surface among the palm's and
        metacarpals' capsules under the point `frac` of the way from the wrist to the middle of the MCP line
        (PALM_FRAC), i.e. on the palmar envelope, not in the hollow."""
        S = self.hp.side
        frac = self.PALM_FRAC if frac is None else frac
        rp = self.hp.info["rest_joint_pos"]
        centre = 0.5 * (np.asarray(rp[f"{S}HandIndex2"]) + np.asarray(rp[f"{S}HandPinky2"])) * frac
        palm_bodies = [self.m.body(n).id for n in (f"{S}Hand", f"{S}HandIndex1", f"{S}HandMiddle1", f"{S}HandRing1",
                                                   f"{S}HandPinky1", f"{S}HandThumb1")]      # Thumb1: the distal thenar
        pb0, Rb0 = self.body(f"{S}Hand")
        n_w = Rb0 @ self.n_p                                   # palmar direction (hand frame at rest)
        c_w = pb0 + Rb0 @ centre
        best = None
        for b, p0, p1, r in self.caps:
            if b not in palm_bodies:
                continue
            pb, Rb = self.d.xpos[b], self.d.xmat[b].reshape(3, 3)
            a0, a1 = pb + Rb @ p0, pb + Rb @ p1
            u = a1 - a0
            t = float(np.clip(((c_w - a0) @ u) / max(u @ u, 1e-12), 0.0, 1.0))
            q = a0 + t * u
            lateral = np.linalg.norm((q - c_w) - ((q - c_w) @ n_w) * n_w)
            if lateral > 0.015:                                # under the point, within 15 mm
                continue
            depth = float((q - c_w) @ n_w) + r                 # palmar extent of this capsule's surface
            if best is None or depth > best[0]:
                best = (depth, q + r * n_w, n_w)
        if best is None:                                       # nothing under the point: nearest capsule instead
            b, p0, p1, r = min((c for c in self.caps if c[0] in palm_bodies),
                               key=lambda c: np.linalg.norm(0.5 * (c[1] + c[2]) + self.d.xpos[c[0]] - c_w))
            pb, Rb = self.d.xpos[b], self.d.xmat[b].reshape(3, 3)
            q = pb + Rb @ (0.5 * (p0 + p1))
            best = (0.0, q + r * n_w, n_w)
        return best[1], best[2]

    def capsules_world(self):
        out = []
        for b, p0, p1, r in self.caps:
            p, R = self.d.xpos[b], self.d.xmat[b].reshape(3, 3)
            out.append((p + R @ p0, p + R @ p1, r, self.m.body(b).name))
        return out


# =================================================================================================================
# the plan
# =================================================================================================================
@dataclass
class WrapPlan:
    T_hand: tuple                       # (pos (3,), R (3,3)): hand frame in the cone frame
    q_closed: dict[str, float]          # actuator targets at contact (rad)
    q_pre: dict[str, float]             # open preshape
    report: dict = field(default_factory=dict)
    cost: float = 0.0

    def to_json(self) -> dict:
        p, R = self.T_hand
        return {"hand_pos": [float(x) for x in p], "hand_quat_wxyz": [float(x) for x in Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]],
                "q_closed_deg": {k: (round(R2D(v), 2) if not k.endswith("_curl") else round(v, 4)) for k, v in self.q_closed.items()},
                "q_pre_deg": {k: (round(R2D(v), 2) if not k.endswith("_curl") else round(v, 4)) for k, v in self.q_pre.items()},
                "report": self.report, "cost": self.cost}


def _hand_pose(x6: np.ndarray):
    return x6[:3].copy(), Rotation.from_rotvec(x6[3:6]).as_matrix()


def initial_hand_pose(cone: Cone, h_palm: float, az_deg: float = 0.0, tilt_deg: float = 15.0,
                      side: str = "Right") -> tuple[np.ndarray, np.ndarray]:
    """A first guess: the palm (hand -z) facing the cone axis at azimuth az_deg, fingers (hand -x) pointing
    horizontally round the glass (right hand: counter-clockwise seen from above, i.e. the thumb comes round the
    other way), the knuckle line tilted tilt_deg from the axis (thumb end up); the wrist 24 mm (palm surface) + the
    radius off the axis at height h_palm."""
    a = D(az_deg)
    n_out = np.array([math.cos(a), math.sin(a), 0.0])              # wall normal at the palm contact
    up = np.array([0.0, 0.0, 1.0])
    tang = np.cross(up, n_out)                                      # horizontal, counter-clockwise
    if side != "Right":
        tang = -tang
    # hand axes in the cone frame: -z_hand = -n_out (palm looks at the axis), fingers = tang tilted = -x_hand (right
    # hand) / +x_hand (left hand: its fingers point along +x, API.md 9)
    z_h = n_out
    fingers = math.cos(D(tilt_deg)) * tang + math.sin(D(tilt_deg)) * up
    x_h = -fingers if side == "Right" else fingers
    x_h -= (x_h @ z_h) * z_h
    x_h /= np.linalg.norm(x_h)
    y_h = np.cross(z_h, x_h)
    R = np.c_[x_h, y_h, z_h]
    r = float(cone.radius(h_palm))
    pos = n_out * (r + 0.024) + up * h_palm + x_h * 0.045            # the mid-palm ~45 mm distal of the wrist
    return pos, R


def wrist_from_palm(kin: "HandKin", cone: Cone, h_palm: float, az_deg: float = 0.0, tilt_deg: float = 15.0,
                    gap: float = 0.002, q: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The hand frame in the cone frame that puts the hand's mid-palm surface point `gap` off the wall at height
    h_palm and azimuth az_deg, palm normal onto the axis, the knuckle line parallel to the axis tilted tilt_deg
    (index end up, as grasps.TILT), fingers pointing round the glass (right hand: counter-clockwise from above)."""
    kin.set_q(q or kin.hp.relaxed_pose)
    palm_pt, palm_n = kin.palm_site()
    a = D(az_deg)
    n_out = np.array([math.cos(a), math.sin(a), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    tang = np.cross(up, n_out) * (1.0 if kin.hp.side == "Right" else -1.0)
    # hand axes: the palm normal (hand frame palm_n ~ -z) maps onto -n_out; the fingers (hand -x) onto the tangent
    # tilted up by tilt_deg
    z_h = -palm_n / np.linalg.norm(palm_n)                       # hand-frame vector that must map to +n_out
    f_w = math.cos(D(tilt_deg)) * tang + math.sin(D(tilt_deg)) * up
    f_w -= (f_w @ n_out) * n_out
    f_w /= np.linalg.norm(f_w)
    # build R with R z_h = n_out and R (finger axis) = f_w: use an orthonormal pair in each frame. The finger axis is
    # the hand frame's -x for the right hand and +x for the left (API.md 9); using -x for both sides turned left-hand
    # solves upside down (index lowest, cost 750-900: the de-risk's "left solves come out inverted"), fixed
    # 2026-11-13 (implementer A); the right-hand branch is unchanged to the bit
    x_h = -np.array([1.0, 0.0, 0.0]) if kin.hp.side == "Right" else np.array([1.0, 0.0, 0.0])
    x_h -= (x_h @ z_h) * z_h
    x_h /= np.linalg.norm(x_h)
    y_h = np.cross(z_h, x_h)
    A = np.c_[x_h, y_h, z_h]
    B = np.c_[f_w, np.cross(n_out, f_w), n_out]
    R = B @ A.T
    wall_pt = n_out * (float(cone.radius(h_palm)) + gap) + up * h_palm
    pos = wall_pt - R @ palm_pt
    return pos, R


def plan_wrap(hp: HandParts, cone: Cone, h_palm: float = 0.040, az_deg: float = 0.0, tilt_deg: float = 30.0,
              thumb_az_deg: float = -110.0, w_thumb_mid: float = 0.2, pads: bool = True, refine_wrist: bool = True,
              thumb_pp_clear: bool = False, thumb_z: tuple | None = (0.033, 0.060), w_thumb_horizontal: float = 1.0,
              palm_frac: float | None = None, az_tol_deg: float = 25.0, table_clear: float = 0.015,
              wrist_dpos: float = 0.025, wrist_drot_deg: float = 12.0, x0: dict | None = None,
              rim_clear: float = 0.0, rim_band: float = 0.015, w_thumb_az: float = 0.12,
              thumb_abd_max_deg: float | None = None, thumb_flex_min_deg: float | None = None,
              thumb_opp_min_deg: float | None = None, wrap_fingers: tuple = LONG,
              thumb_pp_az_deg: float = -85.0, pre_thumb: str = "up", finger_az: tuple | None = None,
              thumb_window: dict | None = None, cmc_margin_deg: float | None = None,
              iters: int = 60, verbose: bool = False) -> WrapPlan:
    """Solve the wrap in two stages: the wrist from the palm contact (wrist_from_palm), then the hand's joints
    (thumb 5, per finger mcp_flex / pip / mcp_abd, ring and little CMC) by least squares; then, if refine_wrist,
    the joints again together with a bounded wrist adjustment (+- wrist_dpos m, +- wrist_drot_deg).
    h_palm: height of the mid-palm contact above the glass base (the taper wedge: lower = narrower under the ring)."""
    kin = HandKin(hp, pads=pads)
    if palm_frac is not None:
        kin.PALM_FRAC = palm_frac
    p = kin.p
    S = hp.side
    bn = lambda j: H.body_name(S, j)
    names = [f"{p}_{k}" for k in THUMB]
    for f in LONG:
        names += [f"{p}_{f}_mcp_flex", f"{p}_{f}_pip_flex", f"{p}_{f}_mcp_abd"]
    names += [f"{p}_ring_cmc_flex", f"{p}_little_cmc_flex"]
    lo = np.array([kin.range[n][0] for n in names])
    hi = np.array([kin.range[n][1] for n in names])
    if thumb_abd_max_deg is not None:                 # cap the thumb's palmar abduction (the thumb stays nearer the
        i_abd = names.index(f"{p}_thumb_cmc_abd")     # palm plane: its metacarpal then passes outside the rim circle)
        hi[i_abd] = min(hi[i_abd], D(thumb_abd_max_deg) + D(END_MARGIN_DEG))
    if thumb_flex_min_deg is not None:                # floor on CMC flexion = cap on radial abduction: the metacarpal
        i_fl = names.index(f"{p}_thumb_cmc_flex")     # lies along the glass below the rim instead of pointing up it
        lo[i_fl] = max(lo[i_fl], D(thumb_flex_min_deg) - D(END_MARGIN_DEG))
    if thumb_opp_min_deg is not None:                 # floor on pronation: the MCP / IP flexion plane turns round the
        i_op = names.index(f"{p}_thumb_cmc_opp")      # glass (the pad curls along the wall) instead of over the rim
        lo[i_op] = max(lo[i_op], D(thumb_opp_min_deg) - D(END_MARGIN_DEG))
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    rel = dict(hp.relaxed_pose)
    q0 = []
    for i, n in enumerate(names):
        if "thumb" in n:
            q0.append(float(np.clip(mid[i], lo[i], hi[i])))
        elif n.endswith("_mcp_flex"):
            q0.append(D(45))
        elif n.endswith("_pip_flex"):
            q0.append(D(55))
        else:
            q0.append(0.0)
    q0 = np.array(q0)
    if x0:
        for i, n in enumerate(names):
            if n in x0:
                q0[i] = x0[n]
    pos0, R0 = wrist_from_palm(kin, cone, h_palm, az_deg, tilt_deg)
    thumb_idx = [names.index(f"{p}_{k}") for k in THUMB]
    wall_in = D(END_MARGIN_DEG)
    sgn = 1.0 if S == "Right" else -1.0
    # contact sites: (kind, body, which, weight, want_normal, azimuth target deg from the palm's, going the fingers'
    # way round the axis; None = free). The fingers wrap one way round the glass, the thumb comes round the other
    # way to meet them (a glass of this size: thumb tip opposite the index / middle middle phalanges).
    sites = [("palm", bn(0), "palm", 1.5, False, None, 0.04), ("thenar", bn(0), "thenar", 0.3, False, None, 0.0)]
    for f in LONG:
        if f not in wrap_fingers:          # a finger left out of the wrap (e.g. the index lying along the rim) only
            continue                       # keeps the no-penetration and mid-range terms
        j1 = H.JOINTS.index(SOMA[f] + "1")
        # finger_az (opt-in): the (proximal, middle, distal-pad) azimuth targets round the axis from
        # the palm contact; None = the drink_water bottle's 35 / 80 / 120 deg (they scale with arc length / radius:
        # grasp/families/power.py)
        a_pp, a_mp, a_tip = (35.0, 80.0, 120.0) if finger_az is None else tuple(float(x) for x in finger_az)
        sites += [(f + "_pp", bn(j1 + 1), "mid", 1.0, False, a_pp, 0.02), (f + "_mp", bn(j1 + 2), "mid", 1.0, False, a_mp, 0.02),
                  (f + "_tip", bn(j1 + 3), "pad", 0.8, True, a_tip, 0.02)]
    # the thumb's proximal phalanx is a no-touch site (>= 2 mm off the wall, one-sided): sweeping in, it reaches the
    # near side first and a phalanx that is meant to press there shoves a free glass off the palm; the pad presses
    sites += [("thumb_pp", bn(2), "mid", (-0.6 if thumb_pp_clear else 1.2), False, thumb_pp_az_deg, 0.08),
              ("thumb_tip", bn(3), "pad", 1.2, True, thumb_az_deg, w_thumb_az)]
    z_lo, z_hi = table_clear, cone.z1 + 0.002  # contacts clear of the table (a finger's radius + margin), up to the rim

    def site_point(kind, body, which):
        if which == "pad":
            return kin.pad(body)
        if which == "thenar":
            a = next((a for a in hp.pad_anchors if a.kind == "thenar"), None)
            if a is None:
                return None, None
            pb, Rb = kin.body(a.body)
            return pb + Rb @ np.asarray(a.pos), Rb @ np.asarray(a.normal)
        if which == "palm":
            return kin.palm_site()
        return kin.surface_point(body, which)

    def world(T, v):
        return T[0] + T[1] @ v

    def residual_q(X, T, final=False):
        q = dict(zip(names, X))
        kin.set_q(q)
        r = []
        rep = {}
        az_palm = cone.azimuth_deg(world(T, site_point("palm", bn(0), "palm")[0]))
        for kind, body, which, w, want_n, az_t, w_az in sites:
            pt, nrm = site_point(kind, body, which)
            if pt is None:
                continue
            pw = world(T, pt)
            dist = float(cone.sdf(pw))
            if w < 0:                                            # one-sided: stay >= 2 mm off the wall
                r.append(-w * min(0.0, dist - 0.002) / 1e-3)
            else:
                r.append(w * dist / 1e-3)
            if want_n:
                nw = T[1] @ nrm
                r.append(3.0 * w * (1.0 + float(nw @ cone.normal(pw))))      # pad normal against the outward normal
            az = cone.azimuth_deg(pw)
            if az_t is not None:
                da = (sgn * (az - az_palm) - az_t + 180.0) % 360.0 - 180.0
                if kind == "thumb_tip" and az_tol_deg > 0:
                    da = math.copysign(max(0.0, abs(da) - az_tol_deg), da)
                r.append(w_az * da)
            r.append((max(0.0, z_lo - pw[2]) + max(0.0, pw[2] - z_hi)) / 1e-3)
            if kind == "thumb_tip" and thumb_z is not None:      # the thumb pad on the body of the glass, not the rim
                r.append((max(0.0, thumb_z[0] - pw[2]) + max(0.0, pw[2] - thumb_z[1])) / 1e-3)
            if kind == "thumb_tip" and w_thumb_horizontal > 0:  # distal phalanx horizontal (the ring round the body)
                p3, R3 = kin.body(bn(3))
                ax = T[1] @ (R3 @ kin.thumb_dp_axis)
                r.append(w_thumb_horizontal * abs(float(ax[2])) / 0.1)
            if final:
                rep[kind] = {"dist_mm": round(dist * 1e3, 2), "az_deg": round(az, 1), "z_mm": round(pw[2] * 1e3, 1),
                             "az_from_palm_deg": round(float((sgn * (az - az_palm) + 180.0) % 360.0 - 180.0), 1)}
        pen = 0.0
        pen_by: dict[str, float] = {}
        r_rim = float(cone.radius(cone.z1))
        for p0, p1, rad, bname in kin.capsules_world():
            is_thumb = "Thumb" in bname
            for t in (0.0, 0.5, 1.0):
                pw = world(T, p0 + t * (p1 - p0))
                d_ = float(cone.sdf(pw)) - rad
                if d_ < 0:
                    pen_by[bname] = max(pen_by.get(bname, 0.0), -d_)
                r.append(min(0.0, d_) / 0.125e-3)        # fixed-length residual: 0 unless penetrating (a 1 mm
                                                          # overlap costs 64: the first contact in physics is the
                                                          # most palmar capsule, so the plan must not bury it)
                pen = max(pen, -d_)
                if rim_clear > 0 and is_thumb:
                    # the thumb's capsules stay rim_clear outside the rim circle within rim_band of the rim height
                    # (fixed-length residual, 0 when clear or below the band): the thumb swings in over the near
                    # shoulder, and a metacarpal skimming the rim by a few mm lands on it in physics (the hand
                    # arrives +-5-10 mm off the plan)
                    gap = math.hypot(pw[0], pw[1]) - r_rim - rad
                    above = min(1.0, max(0.0, (pw[2] - (cone.z1 - rim_band)) / 0.005))   # smooth switch over 5 mm
                    r.append(above * min(0.0, gap - rim_clear) / 1e-3)
        for i in thumb_idx:
            tgt = mid[i]
            if names[i].endswith("_mcp_flex"):
                tgt = D(THUMB_FUNCTIONAL["mcp"])
            elif names[i].endswith("_ip_flex"):
                tgt = D(THUMB_FUNCTIONAL["ip"])
            r.append(w_thumb_mid * (X[i] - tgt) / half[i])
        if thumb_window:
            # (opt-in) the thumb MCP / IP inside the grasp family's window (hand.THUMB_WINDOWS
            # "power": MCP -9..35, IP -5..45 deg) and every CMC joint cmc_margin_deg inside its range: the planned
            # thumb then sits in the hand v3 envelope instead of on its MCP hyperextension stop
            for i in thumb_idx:
                k = names[i].split("_", 1)[1]
                if k in thumb_window:
                    wl, wh = (D(x) for x in thumb_window[k])
                    r.append((max(0.0, wl + D(2.0) - X[i]) + max(0.0, X[i] - wh + D(2.0))) / 0.005)
                elif cmc_margin_deg is not None:
                    cm = D(cmc_margin_deg) + D(2.0)
                    r.append((max(0.0, lo[i] + cm - X[i]) + max(0.0, X[i] - hi[i] + cm)) / 0.005)
        for i, n in enumerate(names):
            v = X[i]
            r.append((max(0.0, lo[i] + wall_in - v) + max(0.0, v - hi[i] + wall_in)) / 0.01)
            if n.endswith("_mcp_abd"):
                r.append(2.0 * v)
            if n.endswith("_cmc_flex") and "thumb" not in n:
                r.append(0.5 * v)
            if "thumb" not in n and not any(f in n for f in wrap_fingers) and n.endswith(("_mcp_flex", "_pip_flex")):
                r.append(0.5 * (v - D(15.0)) / D(10.0))        # a non-wrapping finger stays nearly straight (15 deg)
        if final:
            rep["_pen_max_mm"] = round(pen * 1e3, 3)
            rep["_pen_by_body_mm"] = {k.replace(S + "Hand", ""): round(v * 1e3, 2) for k, v in
                                      sorted(pen_by.items(), key=lambda kv: -kv[1])[:4]}
            rep["_thumb_tip_az_deg"] = rep["thumb_tip"]["az_deg"]
            rep["_palm_az_deg"] = round(az_palm, 1)
            return np.asarray(r), rep
        return np.asarray(r)

    T0 = (pos0, R0)
    # stage 1: every joint from the chord-like start (the fingers find the wall; the thumb lands wherever)
    sol = least_squares(lambda X: residual_q(X, T0), q0, bounds=(lo, hi), max_nfev=iters * len(q0),
                        xtol=1e-9, ftol=1e-9, verbose=1 if verbose else 0)
    xq = sol.x.copy()
    # stage 2: the thumb alone from a grid of starts (palmar abduction x radial angle x pronation), the fingers
    # fixed: from the near side the thumb cannot pass through the glass to the far side, so the start decides
    # which side it ends on; the best (lowest cost) start wins
    anchors = hp.info.get("thumb", {})
    r_rest = anchors.get("radial_rest", 16.0)
    p_rest = anchors.get("palmar_rest", 21.0)
    ti = np.array(thumb_idx)
    tlo, thi = lo[ti], hi[ti]

    def thumb_resid(xt, base):
        X = base.copy()
        X[ti] = xt
        return residual_q(X, T0)

    best = None
    grid = []
    for abd in (20.0, 40.0, 55.0):
        for rad in (-15.0, 5.0, 25.0):                 # radial angle of the metacarpal from the index's
            for opp in (20.0, 50.0, 80.0):
                st = np.array([D(r_rest - rad), D(abd - p_rest), D(opp), D(20.0), D(20.0)])
                st = np.clip(st, tlo + wall_in, thi - wall_in)
                s_ = least_squares(thumb_resid, st, bounds=(tlo, thi), args=(xq,), max_nfev=400, xtol=1e-6, ftol=1e-6)
                X_ = xq.copy()
                X_[ti] = s_.x
                kin.set_q(dict(zip(names, X_)))
                grid.append({"start": (abd, rad, opp), "cost": round(float(s_.cost), 1),
                             "tip_az": round(cone.azimuth_deg(world(T0, kin.pad(bn(3))[0])), 1),
                             "thumb_deg": [round(R2D(v), 1) for v in s_.x]})
                if best is None or s_.cost < best.cost:
                    best = s_
    xq[ti] = best.x
    # stage 3: every joint again from there
    sol = least_squares(lambda X: residual_q(X, T0), xq, bounds=(lo, hi), max_nfev=iters * len(q0),
                        xtol=1e-9, ftol=1e-9, verbose=1 if verbose else 0)
    xq, T = sol.x, T0
    if refine_wrist:
        def residual_w(Y):
            dT = (pos0 + Y[:3], Rotation.from_rotvec(Y[3:6]).as_matrix() @ R0)
            return np.r_[residual_q(Y[6:], dT), 0.3 * Y[:3] / wrist_dpos, 0.3 * Y[3:6] / D(wrist_drot_deg)]
        Y0 = np.r_[np.zeros(6), xq]
        LO = np.r_[np.full(3, -wrist_dpos), np.full(3, -D(wrist_drot_deg)), lo]
        HI = np.r_[np.full(3, wrist_dpos), np.full(3, D(wrist_drot_deg)), hi]
        sol = least_squares(residual_w, Y0, bounds=(LO, HI), max_nfev=iters * len(Y0), xtol=1e-9, ftol=1e-9,
                            verbose=1 if verbose else 0)
        T = (pos0 + sol.x[:3], Rotation.from_rotvec(sol.x[3:6]).as_matrix() @ R0)
        xq = sol.x[6:]
    res, rep = residual_q(xq, T, final=True)
    q = dict(zip(names, xq))
    # actuator targets: curl tendons from pip (dip at the free ratio: the tendon decides the split in contact)
    q_closed = {}
    for n, v in q.items():
        if n.endswith("_pip_flex"):
            q_closed[n[:-9] + "_curl"] = float(v * (1 + DIP_COEF * FREE_RATIO))
        else:
            q_closed[n] = float(v)
    q_pre = dict(q_closed)
    for n in q_pre:
        if ("_mcp_flex" in n or n.endswith("_curl")) and "thumb" not in n:
            q_pre[n] *= 0.35
    # thumb preshape: fully radially abducted (END_MARGIN inside), 5 deg behind the palm plane, lightly pronated and
    # nearly straight: clear of a glass the palm approaches. A thumb in the palm's tangent plane stands on the wall
    # at rim height (the glass is wider at the rim than at the palm's contact) and tips it as the arm presses in; a
    # palmarly abducted one stands in front of the palm and sweeps it away.
    if pre_thumb == "c":
        # "C" preshape (2026-11-13 night, the human reach-to-grasp aperture): the thumb keeps its closed CMC angles
        # (fully palmarly abducted, so it stands perpendicular to the palm, ~50 mm off the approach axis) with the
        # MCP / IP extended: the open thumb already reaches round the far side 15 mm off the wall, the glass passes
        # between it and the fingertips when the hand comes in obliquely (cup_of_water wrap approach_deg), and the
        # closure is MCP / IP flexion only: the pad comes in radially onto the far wall below the rim
        for k in ("thumb_mcp_flex", "thumb_ip_flex"):
            n = f"{p}_{k}"
            q_pre[n] = float(np.clip(0.0, kin.range[n][0] + D(END_MARGIN_DEG), kin.range[n][1] - D(END_MARGIN_DEG)))
    elif pre_thumb == "side":
        # "side" preshape (2026-11-13 evening): the thumb keeps its closed radial angle, pronation and most of its
        # flexion and only lies back into the palm plane (10 deg behind it): the closure is then one short palmar
        # sweep that brings the pad onto the near wall below the rim, instead of a thumb that stands up along the
        # knuckle line and swings over the rim (which it hit in physics whenever the hand arrived 3-5 mm off)
        n = f"{p}_thumb_cmc_abd"
        q_pre[n] = float(np.clip(D(-10.0 - p_rest), kin.range[n][0] + D(END_MARGIN_DEG), q_closed[n]))
        for k, frac in (("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 0.6)):
            n = f"{p}_{k}"
            q_pre[n] = float(max(kin.range[n][0] + D(END_MARGIN_DEG), q_closed[n] * frac))
    else:
        for k, frac in (("thumb_cmc_opp", 0.25), ("thumb_mcp_flex", 0.3), ("thumb_ip_flex", 0.3)):
            n = f"{p}_{k}"
            l_, h_ = kin.range[n]
            q_pre[n] = float(l_ + frac * (h_ - l_))
        n = f"{p}_thumb_cmc_flex"                      # 55 deg radial of the index metacarpal (this rig's scale)
        q_pre[n] = float(np.clip(D(r_rest - 55.0), kin.range[n][0] + D(END_MARGIN_DEG), kin.range[n][1]))
        n = f"{p}_thumb_cmc_abd"                       # 20 deg behind the palm plane
        q_pre[n] = float(np.clip(D(-20.0 - p_rest), kin.range[n][0] + D(END_MARGIN_DEG), kin.range[n][1]))
    rep["thumb_deg"] = {k: round(R2D(q[f"{p}_{k}"]), 1) for k in THUMB}
    rep["thumb_margin_deg"] = {k: round(min(R2D(q[f"{p}_{k}"] - kin.range[f"{p}_{k}"][0]),
                                            R2D(kin.range[f"{p}_{k}"][1] - q[f"{p}_{k}"])), 1) for k in THUMB}
    rep["finger_deg"] = {f: {"mcp": round(R2D(q[f"{p}_{f}_mcp_flex"]), 1), "pip": round(R2D(q[f"{p}_{f}_pip_flex"]), 1),
                             "dip": round(R2D(q[f"{p}_{f}_pip_flex"] * FREE_RATIO), 1),
                             "abd": round(R2D(q[f"{p}_{f}_mcp_abd"]), 1)} for f in LONG}
    rep["_thumb_grid"] = sorted(grid, key=lambda g: g["cost"])[:8]
    p3, R3 = kin.body(bn(3))
    ax = T[1] @ (R3 @ kin.thumb_dp_axis)
    rep["thumb_dp_from_horizontal_deg"] = round(R2D(math.asin(min(1.0, abs(float(ax[2]))))), 1)
    rep["thumb_pad_z_mm"] = rep["thumb_tip"]["z_mm"]
    rep["palm_frac"] = kin.PALM_FRAC
    rep["h_palm_mm"] = round(h_palm * 1e3, 1)
    rep["tilt_deg"] = tilt_deg
    rep["hand"] = hp.info.get("hand", "v2")
    rep["wrist_shift_mm"] = [round(float(x) * 1e3, 1) for x in (T[0] - pos0)]
    rep["literature"] = compare_with_literature(rep)
    return WrapPlan(T_hand=T, q_closed=q_closed, q_pre=q_pre, report=rep, cost=float(sol.cost))


def compare_with_literature(rep: dict) -> dict:
    """Each solved angle against LITERATURE's bands: {"in": bool, "value": deg, "band": (lo, hi)}."""
    out = {}
    for f in LONG:
        for k in ("mcp", "pip", "dip"):
            v = rep["finger_deg"][f][k]
            lo, hi = LITERATURE[f"finger_{k}"]
            out[f"{f}_{k}"] = {"value": v, "band": [lo, hi], "in": bool(lo <= v <= hi)}
    for k in ("mcp", "ip"):
        v = rep["thumb_deg"][f"thumb_{k}_flex"]
        lo, hi = LITERATURE[f"thumb_{k}"]
        out[f"thumb_{k}"] = {"value": v, "band": [lo, hi], "in": bool(lo <= v <= hi)}
    out["_n_in"] = sum(1 for k, v in out.items() if not k.startswith("_") and v["in"])
    out["_n"] = sum(1 for k in out if not k.startswith("_"))
    return out


def render_plan(hp: HandParts, plan: WrapPlan, cone: Cone, out_dir: Path, views: dict | None = None,
                pads: bool = True) -> list[str]:
    """Stills of the planned posture on the glass (kinematic: the hand set to q_closed at T_hand, the glass at the
    origin): side view (from the thumb side), front view and top view. Returns the paths."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import imageio.v2 as imageio
    from hoigenbench.sim.joint_limits import TASK_OPTION
    hp = _strip_forearm(hp)
    S = hp.side
    pos_h, R_h = plan.T_hand
    verts = cone.mesh()
    glass = (f'<body name="{cone.name}" pos="0 0 0.0005"><geom name="{cone.name}_g" type="mesh" mesh="{cone.name}_m" '
             f'contype="0" conaffinity="0" rgba="0.55 0.7 0.9 0.45"/></body>')
    asset = f'<mesh name="{cone.name}_m" vertex="{" ".join(f"{x:.6g}" for x in verts.ravel())}"/>'
    quat = Rotation.from_matrix(R_h).as_quat()[[3, 0, 1, 2]]
    sim = HandSim([hp], wrist_pos={S: tuple(pos_h)}, wrist_quat={S: tuple(quat)}, floor=True, extra_worldbody=glass,
                  extra_assets=asset, pads=pads, option=TASK_OPTION, gravity=False)
    m, d = sim.model, sim.data
    sim.reset_pose(plan.q_closed)
    mujoco.mj_forward(m, d)
    ren = mujoco.Renderer(m, 600, 800)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.05]
    views = views or {"side": (0.42, 150.0, -10.0), "front": (0.42, 60.0, -10.0), "top": (0.42, 150.0, -85.0),
                      "thumb": (0.36, 200.0, 5.0)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (dist, az, el) in views.items():
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        ren.update_scene(d, cam)
        pth = out_dir / f"plan_{name}.png"
        imageio.imwrite(pth, ren.render())
        paths.append(str(pth))
    ren.close()
    return paths


def cached_plan(subject: dict | None, body: dict, cone: Cone, side: str = "Right", **kw) -> WrapPlan:
    """plan_wrap for the hand of `subject` under a resolved task.yaml `body` block (hand / limits / options), cached
    on disk (hoigenbench/validation/data/wrap_plan_<hash>.json, keyed by subject, body, cone and kwargs, and the
    hand's XML hash so a changed hand replans). side: "Right" (default; the key is unchanged from before the side
    argument existed) or "Left" (keyed with the side)."""
    import hashlib
    from hoigenbench.sim.body import body_options
    side = {"R": "Right", "L": "Left"}.get(side, side)
    opts = body_options(body)
    hp = build_hand(side, subject, options=opts, limits=body.get("limits"), hand=str(body.get("hand", "v2")))
    hx = hashlib.sha1(hp.palm_children_xml.encode()).hexdigest()[:10]
    key = {"subject": subject, "body": body, "cone": dataclasses.asdict(cone), "kw": kw, "hand_xml": hx, "v": 6}
    if side != "Right":
        key["side"] = side
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = Path(__file__).resolve().parent / "data" / f"wrap_plan_{h}.json"
    if path.exists():
        js = json.loads(path.read_text())
        return WrapPlan(T_hand=(np.array(js["hand_pos"]), Rotation.from_quat(np.array(js["hand_quat_wxyz"])[[1, 2, 3, 0]]).as_matrix()),
                        q_closed=js["q_closed"], q_pre=js["q_pre"], report=js["report"], cost=js["cost"])
    plan = plan_wrap(hp, cone, **kw)
    js = plan.to_json()
    js["q_closed"], js["q_pre"] = plan.q_closed, plan.q_pre
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(js, indent=0, default=float))
    os.replace(tmp, path)
    return plan


# =================================================================================================================
# physics check: floating hand, free glass
# =================================================================================================================
GLASS_CONTACT = 'condim="4" friction="1.0 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'


def simulate_wrap(hp: HandParts, plan: WrapPlan, cone: Cone, effort: float = 0.08, squeeze: float = 0.15,
                  approach: float = 0.03, press: float = 0.006, T_close: float = 0.8, lift: float = 0.10, hold: float = 3.0,
                  pads: bool = True, option: str | None = None, log=None, stills: Path | None = None) -> dict:
    """Place the glass on a floor, the hand `approach` m back along the palm normal from the planned pose, drive in,
    close to q_closed + squeeze (rad, past contact on every flexor) with the grip channels at `effort`, lift and
    hold. Reports normal force per hand segment, grip / slip-limit ratio, slip in the palm frame, thumb margins and
    the contact map. Standalone (mocap-welded hand): the arm is not modelled; the effort is applied as actuator
    force limits (the body's grip channel semantics: caps x effort)."""
    import mujoco
    from hoigenbench.sim.joint_limits import TASK_OPTION
    hp = _strip_forearm(hp)
    S = hp.side
    p = "R" if S == "Right" else "L"
    pos_h, R_h = plan.T_hand
    # the hand is placed relative to the glass standing at the origin: world = cone frame
    verts = cone.mesh()
    # (MuJoCo re-centres the mesh on its centroid and moves the geom frame to compensate: the base stands on z = 0
    # with the body at the origin, body frame = cone frame)
    glass = (f'<body name="{cone.name}" pos="0 0 0.0005"><freejoint name="{cone.name}_free"/>'
             f'<geom name="{cone.name}_g" type="mesh" mesh="{cone.name}_m" mass="{cone.mass}" '
             f'{GLASS_CONTACT} rgba="0.6 0.75 0.9 0.6"/></body>')
    asset = f'<mesh name="{cone.name}_m" vertex="{" ".join(f"{x:.6g}" for x in verts.ravel())}"/>'
    n_in = -R_h[:, 2]                                   # palm normal (hand -z) in the world
    start = pos_h - approach * n_in
    quat = Rotation.from_matrix(R_h).as_quat()[[3, 0, 1, 2]]
    sim = HandSim([hp], wrist_pos={S: tuple(start)}, wrist_quat={S: tuple(quat)}, floor=True,
                  extra_worldbody=glass, extra_assets=asset, pads=pads, option=option or TASK_OPTION)
    m, d = sim.model, sim.data
    # effort: scale the flexion caps of the grip-channel actuators (and their joints' actuatorfrcrange)
    for a in hp.actuators:
        if a.get("grip_channel"):
            i = m.actuator(a["name"]).id
            m.actuator_forcerange[i, 1] = a["cap_flex"] * max(effort, 0.05)
            if a["kind"] == "joint":
                j = m.joint(a["target"]).id
                m.jnt_actfrcrange[j, 1] = a["cap_flex"] * max(effort, 0.05)
    for j in hp.joints:
        if j.get("grip_channel") and j["kind"] == "coupled":
            jid = m.joint(j["name"]).id
            m.jnt_actfrcrange[jid, 1] = j["cap_flex"] * max(effort, 0.05)
    sim.reset_pose(plan.q_pre)
    gid = m.body(cone.name).id
    hid = m.body(f"{S}Hand").id
    seg_of = {}
    for f, soma in SOMA.items():
        ks = (1, 2, 3) if f == "thumb" else (2, 3, 4)
        for k in ks:
            seg_of[f"{S}Hand{soma}{k}"] = f
    seg_of[f"{S}Hand"] = "palm"
    for f in LONG:
        seg_of[f"{S}Hand{SOMA[f]}1"] = "palm"
    body_of_geom = {g: m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)}

    def seg_name(bname: str) -> str | None:
        for root_, s in seg_of.items():
            if bname == root_ or bname.startswith(root_ + "_"):
                return s
        return None

    f6 = np.zeros(6)

    def forces():
        out = {s: 0.0 for s in ("palm", "thumb", "index", "middle", "ring", "little")}
        cmap = {}
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = body_of_geom[c.geom1], body_of_geom[c.geom2]
            other = b2 if b1 == cone.name else (b1 if b2 == cone.name else None)
            if other is None:
                continue
            s = seg_name(other)
            if s is None:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            out[s] += float(f6[0])
            key = other.split("_")[0]
            cmap[key] = cmap.get(key, 0.0) + float(f6[0])
        return out, cmap

    def rel_pose():
        Rh = d.xmat[hid].reshape(3, 3)
        return Rh.T @ (d.xpos[gid] - d.xpos[hid]), Rh.T @ d.xmat[gid].reshape(3, 3)

    def thumb_margin():
        out = {}
        for k in THUMB:
            n = f"{p}_{k}"
            lo, hi = sim.spec[n]["ctrlrange"] if False else (m.jnt_range[m.joint(n).id])
            v = d.qpos[sim.qadr[n]]
            out[k] = R2D(min(v - lo, hi - v))
        return out

    frames = []
    ren = None
    if stills is not None:
        import os
        os.environ.setdefault("MUJOCO_GL", "egl")
        ren = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, 0, 0.06]
        cam.distance, cam.azimuth, cam.elevation = 0.35, 150, -20

    def snap(label):
        if ren is None:
            return
        ren.update_scene(d, cam)
        frames.append((label, ren.render().copy()))

    # 1. drive in along the palm normal, then `press` past the planned pose during the closure (the palm seats on a
    #    free glass only if the arm keeps pushing a little: grasps.approach's press; the fingers would otherwise
    #    draw the glass off the palm)
    g0 = d.xpos[gid].copy()
    sim.ramp(0.8, plan.q_pre, mocap={S: (tuple(pos_h), None)})
    snap("arrived")
    pos_press = pos_h + press * n_in
    diag = {"arrival_glass_moved_mm": round(float(np.linalg.norm(d.xpos[gid] - g0)) * 1e3, 2),
            "arrival_hand_err_mm": round(float(np.linalg.norm(d.xpos[hid] - pos_h)) * 1e3, 2),
            "arrival_contacts_N": {k: round(v, 2) for k, v in sorted(forces()[1].items())}}
    # 2. close: targets past contact by `squeeze` on every flexor; the effort caps the force
    q_close = dict(plan.q_closed)
    for n in q_close:                       # flexors only: finger MCP + curl; thumb MCP / IP, half on CMC flexion
        if n.endswith("_curl"):
            q_close[n] += 1.5 * squeeze
        elif n.endswith("_mcp_flex") or n.endswith("thumb_ip_flex"):
            q_close[n] += squeeze
        elif n.endswith("thumb_cmc_flex"):
            q_close[n] += 0.5 * squeeze
        if n in sim.spec and sim.spec[n]["kind"] == "joint":   # never a target on a joint stop: END_MARGIN inside
            lo_, hi_ = sim.spec[n]["ctrlrange"]
            q_close[n] = float(np.clip(q_close[n], lo_ + D(END_MARGIN_DEG), hi_ - D(END_MARGIN_DEG)))
    # fingers first (they draw the glass onto the palm while the arm presses), the thumb over the last part: a thumb
    # closing with the fingers pinches the free glass against the fingertips and pushes it off the palm
    q_fingers = {n: v for n, v in q_close.items() if "thumb" not in n}
    q_thumb = {n: v for n, v in q_close.items() if "thumb" in n}
    sim.ramp(0.6 * T_close, q_fingers, mocap={S: (tuple(pos_press), None)})
    sim.ramp(0.4 * T_close, q_thumb)
    sim.step(int(0.3 / m.opt.timestep))
    F0, cmap0 = forces()
    ref = rel_pose()
    diag["close_glass_moved_mm"] = round(float(np.linalg.norm(d.xpos[gid] - g0)) * 1e3, 2)
    diag["close_glass_tilt_deg"] = round(math.degrees(math.acos(min(1.0, float(d.xmat[gid].reshape(3, 3)[2, 2])))), 2)
    snap("closed")
    # 3. lift
    z_lift = tuple(pos_press + np.array([0, 0, lift]))
    sim.ramp(1.2, {}, mocap={S: (z_lift, None)})
    snap("lifted")
    # 4. hold
    n_hold = int(hold / m.opt.timestep)
    Fs, margins, slips = [], [], []
    for i in range(n_hold):
        sim.step()
        if i % 25 == 0:
            F, cm = forces()
            Fs.append(sum(F.values()))
            margins.append(min(thumb_margin().values()))
            pr, Rr = rel_pose()
            slips.append(float(np.linalg.norm(pr - ref[0])) * 1e3)
    F_end, cmap_end = forces()
    snap("held")
    z_glass = float(d.xpos[gid][2])
    lifted = z_glass > 0.5 * lift
    load = cone.mass * 9.81
    mu = 1.0
    grip = float(np.mean(Fs)) if Fs else 0.0
    out = {"effort": effort, "squeeze": squeeze, "lifted": bool(lifted), "glass_z_mm": round(z_glass * 1e3, 1),
           "grip_N_mean_hold": round(grip, 2), "grip_N_min_hold": round(float(min(Fs)) if Fs else 0.0, 2),
           "load_N": round(load, 3), "grip_over_slip_limit": round(grip * mu / load, 2),
           "per_segment_N_end": {k: round(v, 2) for k, v in F_end.items()},
           "contact_map_N": {k: round(v, 2) for k, v in sorted(cmap_end.items())},
           "force_share": {k: round(v / max(sum(cmap_end.values()), 1e-9), 3) for k, v in sorted(cmap_end.items())},
           "slip_in_palm_mm_max": round(float(max(slips)) if slips else 0.0, 2),
           "thumb_margin_deg_min_hold": round(float(min(margins)) if margins else 0.0, 1),
           "thumb_margin_deg_end": {k: round(v, 1) for k, v in thumb_margin().items()},
           "thumb_deg_end": {k: round(R2D(d.qpos[sim.qadr[f'{p}_{k}']]), 1) for k in THUMB},
           "thumb_near_limit_frac_hold": round(float(np.mean([x < END_MARGIN_DEG for x in margins])) if margins else 0.0, 3),
           "contacts_at_close_N": {k: round(v, 2) for k, v in sorted(cmap0.items())}, **diag}
    if ren is not None and stills is not None:
        import imageio.v2 as imageio
        stills.mkdir(parents=True, exist_ok=True)
        for label, img in frames:
            imageio.imwrite(stills / f"wrap_{label}.png", img)
        out["stills"] = [str(stills / f"wrap_{l}.png") for l, _ in frames]
        ren.close()
    if log:
        log(json.dumps(out, indent=1))
    return out


# =================================================================================================================
# CLI
# =================================================================================================================
def build_subject_hand(subject_key: str = "smplx", hand: str = "v3", options: dict | None = None,
                       limits: str = "v3") -> HandParts:
    subject = SUBJECTS.get(subject_key, None)
    if subject is None and "/" in subject_key:
        s, v, i = subject_key.split("/")
        subject = {"set": s, "version": v, "id": i}
    return build_hand("Right", subject, options=PRESET_V3 if options is None else options, limits=limits, hand=hand)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.validation.grasp_wrap", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "sim"))
    ap.add_argument("--subject", default="smplx")
    ap.add_argument("--hand", default="v3", choices=H.HAND_VERSIONS)
    ap.add_argument("--h", type=float, default=0.040, help="palm contact height above the glass base (m)")
    ap.add_argument("--tilt", type=float, default=30.0, help="knuckle line vs the glass axis (deg, little finger lower)")
    ap.add_argument("--thumb-az", type=float, default=-110.0, help="thumb pad azimuth target from the palm's (deg, "
                    "+- 25 free); the pad is also held 33-60 mm above the base with its phalanx horizontal")
    ap.add_argument("--effort", type=float, default=0.08)
    ap.add_argument("--squeeze", type=float, default=0.15)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    hp = build_subject_hand(a.subject, a.hand)
    cone = glass_cone()
    plan = plan_wrap(hp, cone, h_palm=a.h, tilt_deg=a.tilt, thumb_az_deg=a.thumb_az, verbose=False)
    print(json.dumps(plan.to_json(), indent=1))
    if a.cmd == "sim":
        out = Path(a.out) if a.out else None
        res = simulate_wrap(hp, plan, cone, effort=a.effort, squeeze=a.squeeze, stills=out)
        print(json.dumps(res, indent=1))
        if out:
            (out / "plan.json").write_text(json.dumps(plan.to_json(), indent=1))
            (out / "sim.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
