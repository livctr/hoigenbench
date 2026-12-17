"""Flat-object (slab) grasp: pick a remote / phone / slab lying flat on the table the way people do, by tilting it up.

    shape = SlabShape(ctx, "R", "remote", thumb_x=0.06)          # designed on this subject's hand, in the slab frame
    Reach("R", goal=lambda c: shape.wrist_for(c.scene.obj("remote")), shape=shape, obj="remote", ...)
    SlabGrasp("R", "remote", shape)          # thumb onto the top face, fingertips under the far edge: tilt it up
    SlabHold("R", "remote", shape)           # keep the hold (claims the hand only; runs beside Carry / Present)
    SlabPlace("R", "remote", shape, spot_xy) # the reverse: lower the free edge first, roll it flat, fingers out
    SlabSetDown("R", "remote", shape, spot_xy)  # opt-in: keep roll / heading, force-held, touch-down read from
                                                # contacts / stall, roll flat, open only once supported (never stalls)
    SlabRelease("R", "remote", shape)        # open and withdraw up and back

Why this grasp. A slab lying flat offers only
horizontal opposition (its sides) to a hand: every top grasp (palm over the top face, thumb on one side, fingers on
the other) puts the palm on the face with the buttons, so the thumb can never reach the buttons without an in-hand
regrasp, which this hand cannot do (no finger gaiting). The grip a person
points a remote with is the cradle: palm along one long side, fingers under the bottom face, thumb on the top face.
People get there from the table by tilting the slab up: the thumb rests on the top face near the edge nearer to them
(that edge becomes the pivot), the fingertips press into the FAR bottom edge (remotes and phones have rounded edges)
and curl, the far edge rises and the slab rolls into the fingers. Lifted and turned (forearm supination + shoulder
rotation), that same hand is the cradle: thumb on top near the buttons, fingers under, palm at the side. The reverse
puts it down: the free long edge touches first, the slab rolls flat about it and the fingers slide out.

Mechanics (descriptive): the fingertip can only meet a rounded bottom edge within ~10-20 deg of horizontal (its pad
also touches the table), so the far edge rises mostly by the pad's friction as the finger curls up the side
(friction-driven lift); the thumb's downward press near the pivot edge keeps the pivot from sliding (table friction
on the remote ~ mu (m g + F_thumb)). Thumb at the near edge + fingertips under the far edge form a couple about the
long axis that rolls the slab INTO the hand (onto the curled fingers / palm): the hold seats itself.

Slab geometry comes from the scene constants of the object (length, width, height, edge_r; else its aabb) and its
frame: origin at the centre of the bottom face, +z = top-face normal, +x = the long axis (front).
Hand frame ({S}Hand link): palm normal -z, thumb -y, fingers -x (right) / +x (left). Right hand only is designed and
tested (the left hand would mirror the design; not done).
"""
from __future__ import annotations

import math

import numpy as np

from . import motion as M
from .context import GRIPS, Skill, SkillContext, Status
from .kin import Pose
from .reach import (ArmDriver, blend, commanded, finger_of_actuator, grasp_links, hand_actuators, hand_forces,
                    hand_link, link_pose, obj_pose, write)

LONG = ("index", "middle", "ring", "little")
PAD_BODY = {"thumb": "Thumb3_pad", "index": "Index4_pad", "middle": "Middle4_pad", "ring": "Ring4_pad",
            "little": "Pinky4_pad"}
SIDE = {"L": "Left", "R": "Right"}

# The designed preshape for the right hand on the rig remote (180 x 48 x 20 mm, edges r 7 mm), the initial guess of
# the per-object design (a design scan): [index mcp, curl, thumb cmc flex, cmc abd,
# cmc opp, thumb mcp, thumb ip, wrist pos in the slab frame (3), wrist rotvec in the slab frame (3), middle / ring
# curl offsets (2, mcp gets half), unused]
DESIGN_Z0 = np.array([0.292, 0.564, 0.239, 0.471, 0.562, 0.247, 0.338, -0.0005, 0.0764, 0.1157,
                      0.0, 0.0, 0.0, 0.194, 0.078, 0.0])


def slab_dims(o) -> dict:
    """L, W, H, r of a slab ObjectView from its constants (length / width / height / edge_r, else the aabb)."""
    c = dict(getattr(o, "extra", None) or {})
    if "length" in c and "width" in c and "height" in c:
        L, W, H = float(c["length"]), float(c["width"]), float(c["height"])
    elif "aabb" in c:
        lo, hi = np.asarray(c["aabb"][0], float), np.asarray(c["aabb"][1], float)
        L, W, H = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
    else:                                            # profile only: a square slab of the bounding radius
        L = W = float(2.0 * o.radius / math.sqrt(2.0))
        H = float(o.height)
    r = float(c.get("edge_r", c.get("edge_radius", min(0.3 * H, 0.008))))
    btn = c.get("button") or {}
    return {"L": L, "W": W, "H": H, "r": r, "button": btn}


def _rot(rv) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.asarray(rv, float)).as_matrix()


def _rv(R) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(np.asarray(R, float)).as_rotvec()


class SlabShape:
    """A HandShape-like object for Reach (at(a), approach_dir_local, kind, side, channels, idle, efforts, thumb_ok)
    plus the slab grasp's facts: the wrist pose in the slab frame (T_obj, for the slab with its near edge +y), the
    preshape (a = 0), the tilt closure (a = 1: fingers curled under the far edge), the open hand (a = -1).

    Design (at construction, ~1-2 s on the private model): least squares over the finger / thumb posture and the
    wrist pose so that the thumb pad sits on the top face `thumb_inset` m in from the near long edge at x = thumb_x,
    the index / middle / ring pads 6 mm outside the far long side at mid-edge height, spaced along the slab behind
    the thumb, the palm down and the fingers pointing at the far side (designed for the near side = +y of the slab
    frame; wrist_for flips it 180 deg about z when the slab lies the other way round)."""
    kind = "slab"

    def __init__(self, ctx: SkillContext, side: str, obj: str, thumb_x: float | None = None, thumb_inset: float = 0.009,
                 tip_in: float = -0.006, tip_z: float = 0.004, hook_deg: float = 35.0, w_hook: float = 0.5,
                 thumb_z: float = 0.020, w_palm_down: float = 0.5, mode: str = "tilt", thumb_out: float = 0.006,
                 palm_back: float = 0.03, palm_z: float = 0.007, tip_out_box: float = 0.004,
                 pinch_thumb_z: float | None = None, pinch_pads: bool = False, w_thumb_down: float = 0.0,
                 wrist_min_y: float = 0.03, wrist_min_dz: float = 0.045, thumb_pad_target: bool = True,
                 thumb_angle: float = 45.0, thumb_pad_off: float = 0.006, tip_out_diag: float = 0.006,
                 finger_yaw: float = 0.0, tip_dz=None, edge_overhang: float = 0.018, edge_in: float = 0.010,
                 edge_in_f: float = 0.008, edge_clear: float = 0.004, w_palm_up: float = 1.0,
                 edge_thumb: str = "top", edge_dir: str = "in", edge_sign: float = 1.0, edge_floor: float = 0.0,
                 edge_top: float | None = None, edge_wrist_above: float | None = None,
                 caliper_z: float | None = None, caliper_gap: float = 0.008, caliper_pad_off: float = 0.006,
                 caliper_starts: int = 6, mid_frac: float | None = None, mid_gap: float = 0.003,
                 mid_gap_f: float | None = None, mid_w_n: float = 1.0, mid_end_min: float = 0.002, mid_starts=None,
                 mid_frac_f: float | None = None,
                 finger_dx=(0.012, 0.030, 0.048), close_mcp: float = 0.55,
                 close_curl: float = 1.1, open_mcp: float = -0.25, open_curl: float = -0.35, design: bool = True):
        if side not in ("R", "L"):
            raise ValueError(f"SlabShape: side {side!r}")
        # the left hand: the exact mirror of the right-hand design. The left hand is the right hand
        # reflected through its hand frame's yz plane (same joint values; pads measured equal to 0.01 mm), so
        # the design is solved as the right hand's on the slab mirrored in x (the thumb at
        # -thumb_x) and reflected back: T_obj = (M p, M R M_h), M = M_h = diag(-1, 1, 1). The right-hand path is unchanged.
        self.side, self.obj = side, obj
        o = ctx.scene.obj(obj)
        self.dims = d = slab_dims(o)
        if thumb_x is None:
            b = d["button"] or {}
            bx = b.get("pos", b.get("centre"))
            thumb_x = (float(bx[0]) - 0.004) if bx else 0.25 * d["L"]
        self.thumb_x, self.thumb_inset = float(thumb_x), float(thumb_inset)
        self.tip_in, self.tip_z, self.finger_dx = float(tip_in), float(tip_z), tuple(finger_dx)
        self.hook_deg, self.w_hook = float(hook_deg), float(w_hook)
        # thumb_z: the thumb pad BODY origin this far over the top face at the design pose (its pad surface touches
        # there: at 5 mm the thumb touched with the hand 8 mm over the design pose and the fingertips 12 mm too high, tv3)
        self.thumb_z = float(thumb_z)
        self.w_palm_down = float(w_palm_down)
        # mode "tilt": thumb on the top face, fingertips at the far bottom edge (the tilt-up pickup, see the module
        # docstring); "pinch": the lateral pinch from above (thumb pad on the near side face, finger pads on the far
        # side face, palm over the top), the robust fallback (the tilt-up did not converge in the time box)
        self.mode, self.thumb_out = str(mode), float(thumb_out)
        self.palm_back, self.palm_z, self.tip_out_box = float(palm_back), float(palm_z), float(tip_out_box)
        self.pinch_thumb_z, self.pinch_pads = pinch_thumb_z, bool(pinch_pads)
        self.w_thumb_down = float(w_thumb_down)
        self.wrist_min_y, self.wrist_min_dz = float(wrist_min_y), float(wrist_min_dz)
        self.thumb_angle, self.thumb_pad_off, self.tip_out_diag = float(thumb_angle), float(thumb_pad_off), float(tip_out_diag)
        self.finger_yaw = float(finger_yaw)
        # tip_dz (opt-in, mode "diag"): per-finger offsets (index, middle, ring; m) on tip_z: the middle finger, the
        # longest, reached the table first and left the index / ring tips 6-8 mm higher on the far face (tv runs)
        self.tip_dz = tuple(float(v) for v in tip_dz) if tip_dz is not None else (0.0, 0.0, 0.0)
        # mode "edge": the slab overhangs a table edge on its near side by edge_overhang; the thumb pad on
        # the top face edge_in in from the near edge, the finger pads on the bottom face edge_in_f in, the fingertip ends
        # edge_clear short of the table edge, the palm up (w_palm_up): the pickup after a slide to the edge
        self.edge_overhang, self.edge_in, self.edge_in_f = float(edge_overhang), float(edge_in), float(edge_in_f)
        self.edge_clear, self.w_palm_up = float(edge_clear), float(w_palm_up)
        self.edge_thumb = str(edge_thumb)          # "top": the thumb pad on the top face; "edge": on the near top edge
        # edge_dir "in": the fingers point into the slab across the edge (from the near side); "along": they lie along
        # the edge (pointing edge_sign x the slab's +x), the index pad under the overhang strip, the middle on the near
        # face's lower part, the thumb over the top (the hand beside the slab's end, palm up / turned to the table)
        self.edge_dir, self.edge_sign = str(edge_dir), float(edge_sign)
        # edge_floor: the height (m, slab frame) of the underside the finger pads press up on (0 = the slab's bottom;
        # a plate's rim underside 18 mm up); edge_top: the height the thumb presses down on (None = the top, H)
        self.edge_floor, self.edge_top = float(edge_floor), edge_top
        # edge_wrist_above: the wrist at least this far above the slab's top (the hand comes from above and hooks the
        # fingers under: a plate rim on the table leaves no room for a palm below it)
        self.edge_wrist_above = edge_wrist_above
        # mode "caliper" (opt-in): the two-sided lateral pinch from above: the thumb pad beside the near
        # SIDE face and the index / middle / ring pads beside the far side face, all at height caliper_z (m; None: half
        # the height, at least 6.5 mm, at most 14 mm), each caliper_gap outside its face (the pad body origin sits
        # caliper_pad_off off the skin surface it presses with); the palm over the top. Solved from caliper_starts
        # initial guesses (the remote-derived single start stuck in a local minimum with the thumb inside the slab for
        # widths >= 64 mm); SlabCaliper closes it from both sides.
        self.caliper_z, self.caliper_gap, self.caliper_pad_off = caliper_z, float(caliper_gap), float(caliper_pad_off)
        self.caliper_starts = int(caliper_starts)
        # mid-height pads (opt-in; mode "diag" only; None = off, the design unchanged): the thumb pad's
        # skin point (the pad body origin; its spheres lie on its -z side, outward normal +z) on the near SIDE face at
        # z = mid_frac x H, mid_gap outside it, its normal facing the slab (weight mid_w_n); the index / middle / ring
        # pads' skin points on the far side face at the same height, mid_gap_f (None: mid_gap) outside it, their
        # normals facing the slab, the distal phalanges down as hook_deg, at z = mid_frac_f x H (None: mid_frac); every
        # digit end at least mid_end_min over the table, the thumb's end and distal joint outside the near face. The 45 deg design left the caliper's thumb on the near top rounded edge (contact normal 15-25 deg up,
        # z/H ~0.9), where the held slab was lost in the shake and the turn
        self.mid_frac = None if mid_frac is None else float(mid_frac)
        self.mid_gap, self.mid_w_n, self.mid_end_min = float(mid_gap), float(mid_w_n), float(mid_end_min)
        self.mid_gap_f = float(mid_gap) if mid_gap_f is None else float(mid_gap_f)
        self.mid_frac_f = self.mid_frac if mid_frac_f is None else float(mid_frac_f)   # the finger pads' height (x H)
        # extra starts for the mid design: (thumb cmc flex, cmc abd, cmc opp, mcp, ip), wrist dz (m)
        self.mid_starts = tuple(mid_starts) if mid_starts is not None else (
            ((0.3, 0.6, 0.9, 0.0, 0.0), 0.02), ((0.5, 0.4, 1.2, 0.1, 0.0), 0.02), ((0.1, 0.9, 0.6, 0.0, -0.1), 0.03),
            ((0.6, 0.2, 0.8, 0.2, 0.1), 0.0))
        self.kind = {"tilt": "slab", "pinch": "slab_pinch", "box": "slab_box", "diag": "slab_diag",
                     "edge": "slab_edge", "caliper": "slab_caliper"}.get(self.mode, "slab")
        self.options = {"thumb_x": self.thumb_x, "fingers": LONG}
        self.channels = tuple(f"{side}_{f}" for f in ("thumb",) + LONG)
        self.idle = ()
        self.efforts = {f"{side}_thumb": 0.12, **{f"{side}_{f}": 0.2 for f in LONG}}
        self.lo, self.hi = {}, {}
        ar = dict(zip(ctx.info["actuator_names"], np.asarray(ctx.info["actuator_ranges"], float)))
        jr = dict(zip(ctx.info["joint_names"], np.asarray(ctx.info["joint_ranges"], float)))
        for a in ctx.info["actuators"]:
            n = a["name"]
            if n.startswith(side + "_") and finger_of_actuator(n):
                lo, hi = ar[n]
                if a["kind"] == "joint" and a["target"] in jr:
                    lo, hi = max(lo, jr[a["target"]][0]), min(hi, jr[a["target"]][1])
                self.lo[n], self.hi[n] = float(lo), float(hi)
        self.report = {}
        z = self._design(ctx) if design else DESIGN_Z0.copy()
        self.z = z
        self.q_pre = self._fingerq(z)
        # the closure (tilt): long fingers flex at the MCP and curl (the pads hook the far edge and roll it up); the
        # thumb keeps its posture (the arm presses it on the top face)
        self.q_closed = dict(self.q_pre)
        for f in LONG:
            self.q_closed[f"{side}_{f}_mcp_flex"] += close_mcp
            self.q_closed[f"{side}_{f}_curl"] += close_curl
        self.q_open = dict(self.q_pre)
        for f in LONG:
            self.q_open[f"{side}_{f}_mcp_flex"] += open_mcp
            self.q_open[f"{side}_{f}_curl"] += open_curl
        self.q_open[f"{side}_thumb_cmc_abd"] += 0.15
        self.q_open[f"{side}_thumb_ip_flex"] -= 0.15
        self.T_obj = (np.asarray(z[7:10], float), _rot(z[10:13]))       # wrist in the slab frame (near edge +y)
        if side == "L":                                                  # reflect the mirrored design back
            Mx = np.diag([-1.0, 1.0, 1.0])
            self.T_obj = (Mx @ self.T_obj[0], Mx @ self.T_obj[1] @ Mx)
        # final approach: straight down in the world (the slab lies flat), expressed in the hand frame
        self.approach_dir_local = self.T_obj[1].T @ np.array([0.0, 0.0, -1.0])

    # -- design ------------------------------------------------------------------------------------------------------
    def _fingerq(self, z) -> dict:
        s = self.side
        q = {}
        for f, k in (("index", 0.0), ("middle", z[13]), ("ring", z[14]), ("little", z[14])):
            q[f"{s}_{f}_mcp_flex"] = float(z[0] + 0.5 * k)
            q[f"{s}_{f}_curl"] = float(z[1] + k)
            q[f"{s}_{f}_mcp_abd"] = 0.0
        q[f"{s}_little_curl"] += 0.6                      # the little finger tucked (it cannot reach the edge behind)
        q[f"{s}_little_mcp_flex"] += 0.3
        for i, j in enumerate(("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")):
            q[f"{s}_{j}"] = float(z[2 + i])
        for k in ("ring_cmc_flex", "little_cmc_flex"):
            if f"{s}_{k}" in self.lo:
                q[f"{s}_{k}"] = 0.05
        return self._clip(q)

    def _clip(self, q: dict) -> dict:
        m = math.radians(6.0)
        out = {}
        for k, v in q.items():
            lo, hi = self.lo.get(k, -np.inf), self.hi.get(k, np.inf)
            if k.endswith("_curl"):
                out[k] = float(np.clip(v, lo, hi))
            else:
                out[k] = float(np.clip(v, min(lo + m, 0.5 * (lo + hi)), max(hi - m, 0.5 * (lo + hi))))
        return out

    def _design(self, ctx: SkillContext) -> np.ndarray:
        from scipy.optimize import least_squares
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        S = SIDE[self.side]
        d = self.dims
        W, H = d["W"], d["H"]
        XT, YT = self.thumb_x, W / 2 - self.thumb_inset
        mir = self.side == "L"                   # solved as the right hand on the slab mirrored in x (see __init__)
        if mir:
            XT = -XT
        Mh = np.diag([-1.0, 1.0, 1.0])
        cache = {}

        TIPN = {"index": "Index", "middle": "Middle", "ring": "Ring"}
        dd = np.array([0.0, math.sin(math.radians(self.hook_deg)), -math.cos(math.radians(self.hook_deg))])

        def pads_hand(z):
            key = tuple(np.round(np.r_[z[:7], z[13:15]], 7))
            if key not in cache:
                kin.set_commanded(self._fingerq(z))
                w = kin.wrist(self.side)
                out = {f: w.R.T @ (kin.body_pose(f"{S}Hand{b}").p - w.p) for f, b in PAD_BODY.items()}
                out["thumb_dist"] = w.R.T @ (kin.body_pose(f"{S}HandThumb3").p - w.p)
                out["thumb_end"] = w.R.T @ (kin.site(f"{S}HandThumbEnd") - w.p)
                out["thenar"] = w.R.T @ (kin.body_pose(f"{S}Hand_pad_thenar").p - w.p)
                out["hypothenar"] = w.R.T @ (kin.body_pose(f"{S}Hand_pad_hypothenar").p - w.p)
                for f, n in TIPN.items():
                    out[f + "_end"] = w.R.T @ (kin.site(f"{S}Hand{n}End") - w.p)
                    out[f + "_dist"] = w.R.T @ (kin.body_pose(f"{S}Hand{n}4").p - w.p)
                if self.mode == "caliper":                       # the middle phalanges' origins (PIP; thumb MCP)
                    for f, n in TIPN.items():
                        out[f + "_mid"] = w.R.T @ (kin.body_pose(f"{S}Hand{n}3").p - w.p)
                    out["thumb_mid"] = w.R.T @ (kin.body_pose(f"{S}HandThumb2").p - w.p)
                if self.mode == "diag" and self.mid_frac is not None:    # the pads' outward normals (pad +z)
                    for f, b in PAD_BODY.items():
                        out[f + "_n"] = w.R.T @ kin.body_pose(f"{S}Hand{b}").R[:, 2]
                if mir:                                          # the left hand's pads as the mirrored right hand's
                    out = {k: Mh @ v for k, v in out.items()}
                cache[key] = out
            return cache[key]

        def resid(z):
            p, R = z[7:10], _rot(z[10:13])
            ph = pads_hand(z)
            if self.mode == "caliper":
                zc = self.caliper_zc
                off = self.caliper_pad_off + self.caliper_gap
                r = list((p + R @ ph["thumb"] - np.array([XT, W / 2 + off, zc])) * 100)
                sa, ca = math.sin(math.radians(15.0)), math.cos(math.radians(15.0))
                for f, dx, wf in zip(("index", "middle", "ring"), self.finger_dx, (1.0, 1.0, 0.5)):
                    P = p + R @ ph[f]
                    r += [(P[1] + W / 2 + off) * 100 * wf, (P[2] - zc) * 100 * wf, (P[0] - (XT - dx)) * 30 * wf]
                    u = R @ (ph[f + "_end"] - ph[f + "_dist"])  # the distal phalanx down, 15 deg in toward the slab
                    u = u / max(float(np.linalg.norm(u)), 1e-9)
                    r += list((u - np.array([0.0, sa, -ca])) * 1.0 * wf)
                ut = R @ (ph["thumb_end"] - ph["thumb_dist"])    # the thumb's distal phalanx down, 15 deg in
                ut = ut / max(float(np.linalg.norm(ut)), 1e-9)
                r += list((ut - np.array([0.0, -sa, -ca])) * 0.5)
                r += [(float((R @ [0, 0, -1.0])[2]) + 1.0) * self.w_palm_down]
                r += [max(0.0, (H + self.wrist_min_dz) - p[2]) * 100]
                # clearance: no finger / thumb joint or end over the slab's footprint lower than H + 7 mm (the
                # first design put the distal phalanges inside the remote)
                for k in ("index_end", "middle_end", "ring_end", "thumb_end", "index_dist", "middle_dist", "ring_dist",
                          "thumb_dist", "index_mid", "middle_mid", "ring_mid", "thumb_mid"):
                    Q = p + R @ ph[k]
                    inside = abs(Q[1]) < W / 2 + 0.003
                    r += [max(0.0, (H + 0.007) - Q[2]) * 100 * (1.0 if inside else 0.0)]
                r += list((np.asarray(z[2:7]) - np.array([0.7, 0.3, 0.6, 0.3, 0.3])) * 0.1)
                r += list(np.asarray(z[13:15]) * 0.05)
                return np.array(r)
            if self.mode == "edge" and self.edge_dir == "along":
                ov, sg = self.edge_overhang, (-self.edge_sign if mir else self.edge_sign)
                T_ = np.array([XT, W / 2 - self.edge_in, H + self.thumb_pad_off])
                r = list((p + R @ ph["thumb"] - T_) * np.array([30, 100, 100]))
                P = p + R @ ph["index"]
                r += list((P - np.array([XT, W / 2 - self.edge_in_f, -self.thumb_pad_off])) * np.array([30, 60, 100]))
                P = p + R @ ph["middle"]
                r += list((P - np.array([XT, W / 2 + self.thumb_pad_off, 0.25 * H])) * np.array([10, 60, 60]))
                for f in ("index", "middle", "ring"):
                    Ee = p + R @ ph[f + "_end"]
                    r += [max(0.0, (W / 2 - ov + self.edge_clear) - Ee[1]) * 100]
                for f in ("index", "middle"):
                    u = R @ (ph[f + "_end"] - ph[f + "_dist"])
                    u = u / max(float(np.linalg.norm(u)), 1e-9)
                    r += list((u - np.array([sg, 0.0, 0.0])) * max(self.w_hook, 2.0))
                # the wrist beside the slab's end region, not out toward the body (the seated torso is there: the "in"
                # designs put it 15 cm out and the arm could not reach, edge_ik)
                r += [(p[1] - (W / 2 + 0.02)) * 30]
                r += list((np.asarray(z[2:7]) - np.array([0.7, 0.3, 0.6, 0.3, 0.3])) * 0.3)
                r += list(np.asarray(z[13:15]) * 0.05)
                return np.array(r)
            if self.mode == "edge":
                ov = self.edge_overhang
                if self.edge_thumb == "edge":
                    r_e = d["r"]
                    a = math.radians(self.thumb_angle)
                    tgt = np.array([XT, W / 2 - r_e + (r_e + self.thumb_pad_off) * math.cos(a),
                                    H - r_e + (r_e + self.thumb_pad_off) * math.sin(a)])
                else:
                    tz = H if self.edge_top is None else float(self.edge_top)
                    tgt = np.array([XT, W / 2 - self.edge_in, tz + self.thumb_pad_off])
                r = list((p + R @ ph["thumb"] - tgt) * 100)
                for f, dx in zip(("index", "middle", "ring"), self.finger_dx):
                    P = p + R @ ph[f]
                    r += [(P[1] - (W / 2 - self.edge_in_f)) * 60, (P[2] - self.edge_floor + self.thumb_pad_off) * 100,
                          (P[0] - (XT + dx - 0.030)) * 30]
                    Ee = p + R @ ph[f + "_end"]
                    r += [max(0.0, (W / 2 - ov + self.edge_clear) - Ee[1]) * 100]
                    u = R @ (ph[f + "_end"] - ph[f + "_dist"])
                    u = u / max(float(np.linalg.norm(u)), 1e-9)
                    r += list((u - np.array([0.0, -1.0, 0.0])) * self.w_hook)
                r += [(float((R @ [0, 0, -1.0])[2]) - 1.0) * self.w_palm_up]
                r += [max(0.0, (W / 2 + 0.02) - p[1]) * 100]
                if self.edge_wrist_above is not None:
                    r += [max(0.0, (H + float(self.edge_wrist_above)) - p[2]) * 100]
                r += list((np.asarray(z[2:7]) - np.array([0.7, 0.3, 0.6, 0.3, 0.3])) * 0.3)
                r += list(np.asarray(z[13:15]) * 0.05)
                return np.array(r)
            if self.mode == "diag":
                # diagonal antipodal pinch across the cross-section: the thumb pad on the top edge nearer the hand,
                # pushed in along that edge's normal at thumb_angle; the fingertips straight down beside the far side,
                # tip_out outside it, tip_z over the table (they close in under the far bottom edge)
                r_e = d["r"]
                a = math.radians(self.thumb_angle)
                mid = self.mid_frac is not None
                if mid:                                  # opt-in: the thumb pad on the near side face at mid height
                    zc = float(self.mid_frac) * H
                    tc = np.array([XT, W / 2 + self.mid_gap, zc])
                else:
                    tc = np.array([XT, W / 2 - r_e + (r_e + self.thumb_pad_off) * math.cos(a), H - r_e + (r_e + self.thumb_pad_off) * math.sin(a)])
                r = list((p + R @ ph["thumb"] - tc) * 100)
                # finger_yaw: the hand turned that many deg about z toward the slab's front (+x): the fingers cross the
                # slab diagonally (pointing to the far side and the front), their tips spread along the far side
                phi = math.radians(-self.finger_yaw if mir else self.finger_yaw)
                shift = W * math.tan(phi)
                for f, dx, tdz in zip(("index", "middle", "ring"), self.finger_dx, self.tip_dz):
                    if mid:                              # the finger pads' skin points on the far face at zc
                        F = p + R @ ph[f]
                        r += [(F[1] + W / 2 + self.mid_gap_f) * 100, (F[2] - float(self.mid_frac_f) * H - tdz) * 100,
                              (F[0] - (XT + shift - dx / max(math.cos(phi), 0.3))) * 30]
                    else:
                        F = p + R @ ph[f + "_end"]
                        r += [(F[1] + W / 2 + self.tip_out_diag) * 100, (F[2] - self.tip_z - tdz) * 100,
                              (F[0] - (XT + shift - dx / max(math.cos(phi), 0.3))) * 30]
                    u = R @ (ph[f + "_end"] - ph[f + "_dist"])
                    u = u / max(float(np.linalg.norm(u)), 1e-9)
                    r += list((u - dd) * self.w_hook)
                r += [(float((R @ [0, 0, -1.0])[2]) + 1.0) * self.w_palm_down]
                fdir = R @ [-1.0, 0, 0]
                r += [(float(fdir @ np.array([math.sin(phi), -math.cos(phi), 0.0])) - 0.9) * -2.0]
                r += [max(0.0, self.wrist_min_y - p[1]) * 100, max(0.0, (H + self.wrist_min_dz) - p[2]) * 100]
                r += list((np.asarray(z[2:7]) - np.array([0.7, 0.3, 0.6, 0.3, 0.3])) * 0.6)
                r += list(np.asarray(z[13:15]) * 0.05)
                if mid:                                  # pads facing the slab; digit ends over the table
                    r += list((R @ ph["thumb_n"] - np.array([0.0, -1.0, 0.0])) * self.mid_w_n)
                    for f in ("index", "middle", "ring"):
                        r += list((R @ ph[f + "_n"] - np.array([0.0, 1.0, 0.0])) * 0.5 * self.mid_w_n)
                    for k in ("thumb_end", "index_end", "middle_end", "ring_end"):
                        r += [max(0.0, self.mid_end_min - float((p + R @ ph[k])[2])) * 100]
                    # the thumb's end beside the near face, not tucked under the pad into the slab (the 45 deg and the
                    # first mid designs put ThumbEnd 8-16 mm inside the near face, below the top)
                    r += [max(0.0, (W / 2 + self.mid_gap) - float((p + R @ ph["thumb_end"])[1])) * 100]
                    r += [max(0.0, (W / 2 + self.mid_gap) - float((p + R @ ph["thumb_dist"])[1])) * 100]
                return np.array(r)
            if self.mode == "box":
                # power grasp from above: palm on the top face, thumb pad on the near side face, finger pads on the far
                # side face (the fingers' pads, not their ends)
                r = list((p + R @ ph["thumb"] - np.array([XT, W / 2 + self.thumb_out, 0.5 * H])) * 100)
                pc = p + R @ (0.5 * (ph["thenar"] + ph["hypothenar"]))
                r += list((pc - np.array([XT - self.palm_back, 0.0, H + self.palm_z])) * np.array([20, 60, 100]))
                for f, dx in zip(("index", "middle", "ring"), self.finger_dx):
                    F = p + R @ ph[f]
                    r += [(F[1] + W / 2 + self.tip_out_box) * 100, (F[2] - 0.5 * H) * 60, (F[0] - (XT - dx)) * 30]
                r += [(float((R @ [0, 0, -1.0])[2]) + 1.0) * 3.0]
                r += [(float((R @ [-1.0, 0, 0])[1]) + 0.9) * 2.0]
                r += list((np.asarray(z[2:7]) - np.array([0.7, 0.3, 0.6, 0.3, 0.3])) * 0.3)
                r += list(np.asarray(z[13:15]) * 0.05)
                return np.array(r)
            if self.mode == "pinch":
                # lateral pinch: the thumb pad on the NEAR side face at mid height, its palmar side toward the slab
                r = list((p + R @ ph["thumb"] - np.array([XT, W / 2 + self.thumb_out, self.pinch_thumb_z if self.pinch_thumb_z is not None else 0.5 * H + 0.001])) * 100)
                ut = R @ (ph["thumb"] - ph["thumb_dist"])
                ut = ut / max(float(np.linalg.norm(ut)), 1e-9)
                r += list((ut - np.array([0.0, -1.0, 0.0])) * 0.3)
                # the thumb's distal phalanx pointing DOWN (its tip comes down outside the near side face instead of
                # crossing over the near top edge: tp2 landed the thumb on the edge 15 mm inside the design)
                ua = R @ (ph["thumb_end"] - ph["thumb_dist"])
                ua = ua / max(float(np.linalg.norm(ua)), 1e-9)
                r += list((ua - np.array([0.0, 0.0, -1.0])) * self.w_thumb_down)
            else:
                r = list((p + R @ ph["thumb"] - np.array([XT, YT, H + self.thumb_z])) * 100)
            for f, dx in zip(("index", "middle", "ring"), self.finger_dx):
                F = p + R @ ph[f + ("_end" if not self.pinch_pads else "")]
                r += [(F[1] + W / 2 - self.tip_in) * 100, (F[2] - self.tip_z) * 100, (F[0] - (XT - dx)) * 30]
                u = R @ (ph[f + "_end"] - ph[f + "_dist"])
                u = u / max(float(np.linalg.norm(u)), 1e-9)
                r += list((u - dd) * self.w_hook)
            r += [(float((R @ [0, 0, -1.0])[2]) + 1.0) * self.w_palm_down]    # palm (rather) down
            r += [(float((R @ [-1.0, 0, 0])[1]) + 0.9) * 2.0]                 # fingers toward the far side (-y)
            r += [max(0.0, self.wrist_min_y - p[1]) * 100, max(0.0, (H + self.wrist_min_dz) - p[2]) * 100]   # wrist near side, above
            r += list((np.asarray(z[2:7]) - np.array([0.7, 0.3, 0.6, 0.3, 0.3])) * 0.6)   # thumb mid-range
            r += list(np.asarray(z[13:15]) * 0.05)
            return np.array(r)
        z0 = DESIGN_Z0.copy()
        R0 = np.array([[-0.229, -0.973, 0.032], [0.874, -0.22, -0.433], [0.428, -0.071, 0.901]])
        z0[10:13] = _rv(R0)
        z0[7:10] = [XT - 0.0605, 0.0764 + (W / 2 - 0.024), 0.1157 + (H - 0.020)]
        if self.mode == "edge" and self.edge_dir == "along":     # palm up, fingers along edge_sign x
            sg = -self.edge_sign if mir else self.edge_sign
            z0[10:13] = _rv(np.array([[-sg, 0.0, 0.0], [0.0, sg, 0.0], [0.0, 0.0, -1.0]]))
            z0[7:10] = [XT - sg * 0.09, W / 2 + 0.01, -0.01]
        elif self.mode == "edge":                # palm up, fingers along -y under the slab, wrist outside the near edge
            z0[10:13] = _rv(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
            z0[7:10] = [XT, W / 2 + 0.08, -0.01]
        lo = np.r_[-0.3, -0.2, -0.05, -0.5, -0.25, -0.25, -0.3, -0.4, -0.3, 0.0, -10, -10, -10, -0.8, -0.8, -1]
        hi = np.r_[2.0, 2.9, 2.0, 1.5, 1.9, 1.5, 1.8, 0.4, 0.4, 0.4, 10, 10, 10, 0.8, 0.8, 1]
        if self.mode == "edge":
            lo[9] = -0.15                        # the wrist may sit below the slab's bottom (palm up under it)
        if self.mode == "caliper":
            # several starts: palm down over the slab, fingers toward the far side (-y), the thumb opened by steps
            self.caliper_zc = (float(self.caliper_z) if self.caliper_z is not None
                               else float(np.clip(0.5 * H, 0.0065, 0.014)))
            Rc = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # hand x = +y (fingers -y), palm down
            best = None
            starts = [(0.9, 0.7, 0.0, 0.3, 0.0, 0.06), (1.2, 0.9, -0.1, 0.5, 0.0, 0.08), (0.6, 0.5, 0.3, 0.2, 0.2, 0.05),
                      (1.4, 0.95, -0.15, 0.8, -0.1, 0.09), (1.0, 0.3, 0.6, 0.3, 0.3, 0.07), (0.3, 0.6, 0.2, 0.3, 0.2, 0.04)]
            for k, (fl, ab, op, mc, ip, dz) in enumerate(starts[:max(1, self.caliper_starts)]):
                zs = DESIGN_Z0.copy()
                zs[0], zs[1] = 0.6, 0.5
                zs[2:7] = [fl, ab, op, mc, ip]
                zs[7:10] = [XT - 0.02, W / 2 + 0.02, H + dz]
                zs[10:13] = _rv(Rc)
                zs[13:15] = 0.0
                zs = np.clip(zs, lo + 1e-6, hi - 1e-6)
                sk = least_squares(resid, zs, bounds=(lo, hi), max_nfev=400)
                if best is None or sk.cost < best.cost:
                    best = sk
            sol = best
        else:
            sol = least_squares(resid, z0, bounds=(lo, hi), max_nfev=600)
            if self.mode == "diag" and self.mid_frac is not None:
                # mid design: more starts (the remote start leaves the thumb flexed with its end tucked into the
                # slab): straighter, opposed thumbs pointing down and a higher wrist; the lowest cost wins
                for th, dz in self.mid_starts:
                    zs = z0.copy()
                    zs[2:7] = th
                    zs[9] += dz
                    zs = np.clip(zs, lo + 1e-6, hi - 1e-6)
                    sk = least_squares(resid, zs, bounds=(lo, hi), max_nfev=600)
                    if sk.cost < sol.cost:
                        sol = sk
        res = resid(sol.x)
        self.report = {"cost": round(float(sol.cost), 4), "thumb_err_mm": round(float(np.linalg.norm(res[:3])) * 10, 2),
                       "tips_err_mm": ([round(float(np.linalg.norm(res[3 + 6 * i:5 + 6 * i])) * 10, 2) for i in range(3)]
                                       if self.mode not in ("box",) else [round(float(np.linalg.norm(res[6 + 3 * i:8 + 3 * i])) * 10, 2) for i in range(3)]),
                       "palm_err": (round(float(np.linalg.norm(res[3:6])), 3) if self.mode == "box" else None),
                       "hook_err": [round(float(np.linalg.norm(res[6 + 6 * i:9 + 6 * i])) / max(self.w_hook, 1e-9), 3) for i in range(3)],
                       "q": {k: round(v, 3) for k, v in self._fingerq(sol.x).items()}}
        try:
            ctx.mark(skill="slab_shape", event="design", obj=self.obj, **self.report)
        except Exception:
            pass
        return sol.x

    # -- HandShape interface -----------------------------------------------------------------------------------------
    def at(self, a: float, roll=None) -> dict:
        a = float(np.clip(a, -1.0, 2.0))
        if a <= 0.0:
            w = a + 1.0
            q = {k: (1 - w) * self.q_open[k] + w * self.q_pre[k] for k in self.q_pre}
        else:
            q = {k: self.q_pre[k] + min(a, 1.0) * (self.q_closed[k] - self.q_pre[k]) for k in self.q_pre}
            if a > 1.0:
                for f in LONG:
                    q[f"{self.side}_{f}_curl"] += 0.2 * (a - 1.0)
        return self._clip(q)

    def closure(self, u: float) -> dict:
        return self.at(float(np.clip(u, 0.0, 1.0)))

    def approach_dir(self, R) -> np.ndarray:
        return np.asarray(R, float) @ self.approach_dir_local

    def thumb_ok(self, q: dict, cmc_margin_deg: float = 6.0):
        out = []
        for j in ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"):
            k = f"{self.side}_{j}"
            if k in q and k in self.lo:
                m = math.degrees(min(q[k] - self.lo[k], self.hi[k] - q[k]))
                if m < cmc_margin_deg:
                    out.append((j, round(math.degrees(q[k]), 1), None, f"{m:.1f} deg from its range end"))
        return (not out), out

    def near_sign(self, o, toward) -> float:
        """+1 if the slab's +y side faces `toward` (a world point, e.g. the shoulder), else -1."""
        R = o.R
        return 1.0 if float(R[:, 1] @ (np.asarray(toward, float) - o.pos)) >= 0.0 else -1.0

    def flip(self, o, toward=None) -> np.ndarray:
        """Slab frame -> the design frame (near edge +y): identity, or 180 deg about z."""
        sh = toward if toward is not None else getattr(self, "shoulder", None)
        if sh is None:
            return np.eye(3)
        return np.eye(3) if self.near_sign(o, sh) > 0 else np.diag([-1.0, -1.0, 1.0])

    def wrist_for(self, o, region=None, standoff: float = 0.0, up: float = 0.0) -> Pose:
        """The wrist (hand link) pose at contact for slab view `o`; `up` m higher (world z)."""
        F = self.flip(o)
        p_l, R_l = self.T_obj
        R = o.R @ F
        p = o.pos + R @ p_l + np.array([0.0, 0.0, up])
        if standoff:
            p = p - standoff * (R @ R_l @ self.approach_dir_local)
        return Pose(p, R @ R_l, {"kind": "slab", "side": self.side, "obj": self.obj, "standoff": float(standoff)})


def tilt_deg(o) -> float:
    return float(o.tilt_deg)


def _table_force(ctx: SkillContext, side: str) -> float:
    pre = hand_link(side)
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b == "table":
                tot += float(c["force"])
    return tot


class SlabGrasp(Skill):
    """Continue the reach down until the thumb pad touches the top face (or the fingertips the table); then
    (squeeze) close each long finger until its pad presses the far side with F_finger (per-digit contact-stopped
    closure: a deeper target drags the slab across the table toward the thumb, rig1), the arm keeping the thumb
    pressing thumb_N on the top face near the near edge (the pivot); then (roll) rotate the hand rigidly about the
    slab's near bottom edge by roll_deg (the far edge rises along its arc with the pads, the thumb near the pivot
    stays put), the finger forces still regulated. DONE once the slab is tilted >= tilt_done_deg with the thumb and
    >= 2 long fingers on it for 0.15 s (the grasp facts go to the blackboard as WrapGrasp's do); FAILED if it slides
    > slide_fail_m, tips past 80 deg, or the roll ends without a grasp."""
    name = "slab_grasp"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, seek_mm_s: float = 25.0, seek_max: float = 0.05,
                 touch_N: float = 0.3, thumb_N: tuple = (1.5, 3.5), press_mm_s: float = 15.0, F_finger: tuple = (0.6, 1.6),
                 curl_rate: float = 1.5, squeeze_max_s: float = 0.8, roll_deg: float = 65.0, roll_T: float = 1.2,
                 tilt_done_deg: float = 40.0, thumb_rate: float = 2.0, slide_fail_m: float = 0.04, grip: float = 0.25, grip_thumb: float = 0.12,
                 pre_T: float = 0.25, table_max_N: float = 5.0, timeout_s: float = 6.0, stiff_arm: float = 1.0,
                 fingers=("index", "middle", "ring"), table_margin: float = 0.003, thumb_stop_N: float = 2.5,
                 thumb_T: float = 0.35, thumb_depth: float = 0.004, pad_off: float = 0.0045, table_N: tuple = (0.3, 2.5),
                 thumb_mode: str = "flex", thumb_flex_rad: float = 0.8, box_open_a: float = -0.6,
                 thumb_vec=(("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)),
                 hook_first: bool = False, hook_N: tuple = (0.3, 0.9), hook_max_s: float = 0.8, tilt_fail_deg: float = 80.0,
                 thumb_guard: bool = False, thumb_backoff: float = 1.0, thumb_catch_deg: float | None = None):
        self.side, self.obj, self.shape = side, obj, shape
        self.hook_first, self.hook_N, self.hook_max_s, self.tilt_fail_deg = hook_first, tuple(hook_N), hook_max_s, tilt_fail_deg
        # thumb_guard: the arm never lowers while the thumb presses over its band; thumb_backoff: the thumb eases off this
        # many times faster than it presses (tr / th runs: 10-16 N overshoot; both OFF = the tze / tv_gate_a behaviour)
        self.thumb_guard, self.thumb_backoff = thumb_guard, thumb_backoff
        # thumb_catch_deg: the thumb hovers (no press) until the fingers have tipped the slab this far, then closes onto
        # the top face rotating into it (the fingers alone tipped it to 70 deg in tza / tzc but it slid and flipped)
        self.thumb_catch_deg = thumb_catch_deg
        self.table_margin = table_margin
        self.thumb_stop_N, self.thumb_T, self.thumb_depth, self.pad_off = thumb_stop_N, thumb_T, thumb_depth, pad_off
        self.table_N = tuple(table_N)
        self.thumb_mode, self.thumb_flex_rad = thumb_mode, thumb_flex_rad
        self.box_open_a = box_open_a
        # the thumb's "down" direction (joint weights per rad of thumb_flex_rad): palmar abduction lowers the pad
        # onto the top face of a slab under a palm-down hand (flexion alone swept it across, tz runs)
        self.thumb_vec = tuple((str(j), float(w)) for j, w in thumb_vec)
        self.seek_mm_s, self.seek_max, self.touch_N = seek_mm_s, seek_max, touch_N
        self.thumb_N, self.press_mm_s, self.F_finger, self.curl_rate = tuple(thumb_N), press_mm_s, tuple(F_finger), curl_rate
        self.squeeze_max_s, self.roll_deg, self.roll_T = squeeze_max_s, roll_deg, roll_T
        self.thumb_rate = thumb_rate
        self.tilt_done_deg, self.slide_fail_m = tilt_done_deg, slide_fail_m
        self.grip, self.grip_thumb, self.pre_T, self.table_max_N = grip, grip_thumb, pre_T, table_max_N
        self.timeout_s, self.stiff_arm, self.fingers = timeout_s, stiff_arm, tuple(fingers)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        drv.seek_dir = np.array([0.0, 0.0, -1.0])
        # the fingertips go down to the table top beside the far edge (their pads ride it into the rounded edge): the
        # table keep-out for the hand / fingers is relaxed to contact (the forearm keeps its clearance); with the
        # default 3 mm the IK held the hand up and the thumb never reached the top face (rig3)
        # The fingers get no table keep-out at all here: the private model puts them at their COMMANDED posture, which
        # sat 10+ mm lower than the real (passively lagging) fingers, so even a -3 mm margin stalled the descent with
        # the real fingertips well above the table (tv5: IK 38 mm short, table_hand -6 mm, no table contact); the
        # palm keeps a table_margin clearance, the forearm its own
        import dataclasses
        ko = []
        for k in (drv.keep_out or []):
            if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
                ko.append(dataclasses.replace(k, links=("forearm",)))
                ko.append(dataclasses.replace(k, links=("hand",), margin=float(self.table_margin), name="table_hand"))
            else:
                ko.append(k)
        drv.keep_out = ko
        self.hand_names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.hand_names)
        self.q_pre = self.shape.at(0.0)
        self.t0 = ctx.t
        self.phase = "seek"
        self.t_phase = ctx.t
        self.held_since = None
        o = ctx.scene.obj(self.obj)
        self.xy0 = np.asarray(o.pos[:2], float).copy()
        self.t_expected_end = max(tr.t_end, ctx.t) + self.squeeze_max_s + self.roll_T + 0.3
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)

    def _finger_forces(self, ctx: SkillContext) -> dict:
        out = {f: 0.0 for f in LONG}
        from .reach import finger_of_link
        for ln, F in hand_forces(ctx, self.side, self.obj).items():
            f = finger_of_link(self.side, ln)
            if f in out:
                out[f] += F
        return out

    def _pivot(self, ctx: SkillContext):
        """(point, unit axis) of the slab's near bottom edge in the world, the axis signed so that a positive rotation
        lifts the far edge."""
        o = ctx.scene.obj(self.obj)
        d = self.shape.dims
        F = self.shape.flip(o)
        R = o.R @ F                                      # design frame: near edge +y
        p_e = o.pos + R @ np.array([0.0, d["W"] / 2 - 0.5 * d["r"], 0.0])
        far = o.pos + R @ np.array([0.0, -d["W"] / 2, 0.0])
        ax = R[:, 0]
        # +rotation about ax must move the far point up: d(far)/dth = ax x (far - p_e)
        if float(np.cross(ax, far - p_e)[2]) < 0.0:
            ax = -ax
        return p_e, ax

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        if float(np.linalg.norm(o.pos[:2] - self.xy0)) > self.slide_fail_m or o.tilt_deg > self.tilt_fail_deg:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="slab_lost", tilt=round(o.tilt_deg, 1),
                     moved_mm=round(float(np.linalg.norm(o.pos[:2] - self.xy0)) * 1e3, 1))
            return Status.FAILED
        g = grasp_links(ctx, s, self.obj, min_N=0.05)
        Fth = g.get("thumb", 0.0)
        Ftab = _table_force(ctx, s)
        Ff = self._finger_forces(ctx)
        track_done = t >= drv.track.t_end - 0.05
        drv.homing = (self.phase == "seek" and not g and Ftab < 0.3)
        drv.homing_mask = None
        dt = ctx.dt
        if self.phase == "seek":
            # down until the FINGERTIPS reach the table beside the far edge (the thumb is designed to hover over the
            # top face then: a thumb landing first stopped the hand with the fingertips 12 mm up the far side, tv3/tv4)
            write(ctx, blend(self.q_from, self.shape.at(self.box_open_a) if self.shape.mode == "box" else self.q_pre,
                             M.minjerk((t - self.t0) / self.pre_T)))
            Fpalm = g.get("palm", 0.0)
            if (Ftab >= 0.5 or Fth >= self.thumb_stop_N or (self.shape.mode == "box" and Fpalm >= 0.5)
                    or (track_done and drv.seek >= self.seek_max - 1e-6)):
                self.phase, self.t_phase = (("hook" if self.hook_first else ("squeeze" if self.thumb_catch_deg is not None else "thumb"))
                                            if self.shape.mode == "tilt" else "squeeze"), t
                if self.shape.mode == "box":
                    self.q = dict(self.shape.at(self.box_open_a))
                self.q = commanded(ctx, self.hand_names)
                self._thumb_plan(ctx)
                self.t_expected_end = t + self.thumb_T + self.squeeze_max_s + self.roll_T + 0.3
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch", thumb_N=round(Fth, 2),
                         table_N=round(Ftab, 2), seek_mm=round(drv.seek * 1e3, 1))
            elif track_done:
                drv.seek = min(self.seek_max, drv.seek + self.seek_mm_s * 1e-3 * dt)
        if self.phase == "hook":
            # fingertips first: each long finger curls until its pad / tip presses the far bottom edge lightly
            # (hook_N), the thumb still hovering, the fingertips kept on the table; a light touch, so the free slab is not
            # dragged toward the hand (with the thumb down first the pads met the far side 10-15 mm up, tz runs)
            hl, hh = self.hook_N
            for f in self.fingers:
                kc, km = f"{s}_{f}_curl", f"{s}_{f}_mcp_flex"
                if Ff[f] < hl:
                    self.q[kc] += 0.7 * self.curl_rate * dt
                    self.q[km] += 0.2 * self.curl_rate * dt
                elif Ff[f] > hh:
                    self.q[kc] -= 0.5 * self.curl_rate * dt
            write(ctx, self.shape._clip(self.q))
            self._table_loop(drv, Ftab, dt)
            n_h = sum(Ff[f] >= hl for f in self.fingers)
            if n_h >= 2 or o.tilt_deg > 3.0 or t - self.t_phase > self.hook_max_s:
                self.phase, self.t_phase = "thumb", t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="hooked", fingers={f: round(Ff[f], 2) for f in self.fingers},
                         tilt=round(o.tilt_deg, 1), table_N=round(Ftab, 2))
        if self.phase == "thumb":
            # the thumb comes down onto the top face near the near edge by itself (thumb IK toward a point
            # thumb_depth under the surface, force-limited by its grip effort): the pivot is held before the fingers pull
            u = (t - self.t_phase) / self.thumb_T
            if self.thumb_mode == "flex":
                if Fth < self.thumb_N[0]:
                    self.u_t = min(1.0, self.u_t + dt / self.thumb_T)
            else:
                self.u_t = M.minjerk(u)
            self._thumb_write(ctx)
            self._table_loop(drv, Ftab, dt, Fth)
            if (Fth >= self.thumb_N[0] and u >= 0.5) or u >= 1.4:
                self.phase, self.t_phase = "squeeze", t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="thumb_on", thumb_N=round(Fth, 2),
                         table_N=round(Ftab, 2))
        if self.phase in ("squeeze", "roll"):
            # per-digit contact-stopped closure: curl (and a third as much MCP flexion) until the pad presses F_lo,
            # back off above F_hi
            lo, hi = self.F_finger
            for f in self.fingers:
                kc, km = f"{s}_{f}_curl", f"{s}_{f}_mcp_flex"
                if Ff[f] < lo:
                    self.q[kc] += self.curl_rate * dt
                    self.q[km] += 0.33 * self.curl_rate * dt
                elif Ff[f] > hi:
                    self.q[kc] -= 0.5 * self.curl_rate * dt
                    self.q[km] -= 0.17 * self.curl_rate * dt
            # the thumb's depth along its planned line (u_t = 1: thumb_depth under the face) regulated to thumb_N: it
            # must stay on the top face while the slab rolls (tv6: the open-loop thumb lost it at 20 deg and the
            # grasp failed with the slab at 36 deg on three fingers)
            tl, th = self.thumb_N
            r_ = self.thumb_rate * (0.4 if self.thumb_mode == "flex" else 1.0)
            o_ = ctx.scene.obj(self.obj)
            if self.thumb_catch_deg is not None and o_.tilt_deg < self.thumb_catch_deg and Fth < 0.3:
                pass                                   # catch: the thumb waits over the top face until it tips up
            elif Fth < tl:
                self.u_t = min(2.5, self.u_t + r_ * dt)
            elif Fth > th:
                self.u_t = max(0.0, self.u_t - self.thumb_backoff * r_ * dt)
            self._thumb_write(ctx)
            # the arm keeps the fingertips light on the table until the roll
            if self.phase == "squeeze":
                self._table_loop(drv, Ftab, dt, Fth)
            n_on = sum(Ff[f] >= lo for f in self.fingers)
            if self.shape.mode in ("pinch", "box") and self.phase == "squeeze":
                # lateral pinch: thumb and >= 2 long fingers in their bands for 0.2 s = held (no roll)
                ok = Fth >= tl and n_on >= 2
                self.held_since = (t if self.held_since is None else self.held_since) if ok else None
                if self.held_since is not None and t - self.held_since >= 0.2:
                    self._capture(ctx)
                    drv.update(ctx)
                    return Status.DONE
                if t - self.t_phase > self.squeeze_max_s + 1.5:
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", contacts={k: round(v_, 2) for k, v_ in g.items()})
                    return Status.FAILED
            elif self.phase == "squeeze" and ((n_on >= 2 and Fth >= 0.5 * tl) or t - self.t_phase > self.squeeze_max_s):
                self.phase, self.t_phase = "roll", t
                p_e, ax = self._pivot(ctx)
                tr = drv.track
                p_w, R_w = tr.p_end, tr.R_end
                from .reach import ex
                Rr = ex(ax * math.radians(self.roll_deg))
                tr.add(t, self.roll_T, p=p_e + Rr @ (p_w - p_e), R=Rr @ R_w, label="slab_roll_up")
                self.t_roll_end = t + self.roll_T
                self.t_expected_end = self.t_roll_end + 0.2
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="roll", thumb_N=round(Fth, 2),
                         fingers={f: round(Ff[f], 2) for f in self.fingers}, table_N=round(Ftab, 2))
            if self.phase == "roll":
                ok = Fth >= 0.3 and n_on >= 2
                if ok and o.tilt_deg >= self.tilt_done_deg:
                    self.held_since = t if self.held_since is None else self.held_since
                else:
                    self.held_since = None
                if self.held_since is not None and t - self.held_since >= 0.15 and t >= self.t_roll_end - 0.05:
                    self._capture(ctx)
                    return Status.DONE
                if t > self.t_roll_end + 1.0:
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", tilt=round(o.tilt_deg, 1),
                             contacts={k: round(v_, 2) for k, v_ in g.items()}, table_N=round(Ftab, 2))
                    return Status.FAILED
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING

    def _table_loop(self, drv, Ftab: float, dt: float, Fth: float = 0.0) -> None:
        """Vertical seek keeping the fingertips' table force within table_N (down if lighter, up if heavier), and never
        down while the thumb already presses over its band (the arm's descent crushed the thumb at 10-16 N, tr runs)."""
        lo, hi = self.table_N
        v = self.press_mm_s if Ftab < lo else (-self.press_mm_s if Ftab > hi else 0.0)
        if self.thumb_guard and Fth > self.thumb_N[1]:
            v = min(v, 0.0) - 0.5 * self.press_mm_s
        drv.seek = float(np.clip(drv.seek + v * 1e-3 * dt, -0.03, self.seek_max + 0.02))

    def _thumb_write(self, ctx: SkillContext) -> None:
        if self.thumb_mode == "flex":
            # the thumb flexes (CMC flexion, MCP, IP together) from its preshape: no IK target (the IK target on the
            # top face was 15-24 mm out of the thumb's reach and the thumb slammed down at 8-14 N, tv8 / tv9)
            d = self.u_t * self.thumb_flex_rad
            for j, w in self.thumb_vec:
                k = f"{self.side}_{j}"
                self.q[k] = self.q0_thumb[k] + w * d
            write(ctx, self.shape._clip(self.q))
            return
        qt = self.qt0 + self.u_t * (self.qt1 - self.qt0)
        for n, v in zip(self.tn, qt):
            self.q[n] = float(v)
        write(ctx, self.shape._clip(self.q))

    def _thumb_plan(self, ctx: SkillContext) -> None:
        """Thumb joints now (qt0) and onto the top face (qt1): the pad body at the design's thumb point, thumb_depth
        under the top face (so the pad presses), with its palmar offset facing down the slab's z."""
        self.q0_thumb = {f"{self.side}_{j}": self.q[f"{self.side}_{j}"] for j, _ in self.thumb_vec}
        if self.thumb_mode == "flex":
            self.u_t = 0.0
            self.tn = []
            return
        from .press import ThumbIK
        ik = ThumbIK(ctx, self.side)
        self.tn = ik.names
        self.qt0 = np.array([self.q[n] for n in self.tn], float)
        o = ctx.scene.obj(self.obj)
        d = self.shape.dims
        F = self.shape.flip(o)
        R = o.R @ F
        p_top = o.pos + R @ np.array([self.shape.thumb_x * (1.0 if F[0, 0] > 0 else 1.0),
                                       d["W"] / 2 - self.shape.thumb_inset, d["H"]])
        p_h, R_h = link_pose(ctx, hand_link(self.side))
        n_h = R_h.T @ (R[:, 2])
        tgt = R_h.T @ (p_top - p_h) + n_h * (self.pad_off - self.thumb_depth)
        self.qt1, err = ik.solve(self.q, tgt, n_h, q0=self.qt0)
        self.u_t = 0.0
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="thumb_plan", err_mm=round(err * 1e3, 2),
                 dq_deg=[round(math.degrees(float(v)), 1) for v in self.qt1 - self.qt0])

    def _capture(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.homing, drv.homing_mask = False, None
        p_h, R_h = link_pose(ctx, hand_link(s))
        p_o, R_o = obj_pose(ctx, self.obj)
        ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
        hm = ctx.hands.get(s) if ctx.hands else None
        ctx.blackboard[f"q_contact_{self.obj}"] = hm.measured(ctx.obs) if hm is not None else {}
        ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
        o = ctx.scene.obj(self.obj)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", tilt=round(o.tilt_deg, 1),
                 contacts={k: round(v, 2) for k, v in grasp_links(ctx, s, self.obj, 0.05).items()})


class DigitForce:
    """Per-digit force control around the MEASURED hand: target = measured posture + an offset that integrates the
    force error (k_i rad per N s), so a digit closes until its pad presses F_goal and then holds that force, whatever
    the closure depth (targets far past contact made the thumb press 10-16 N, tr runs). Long fingers act on curl
    (and MCP flexion at mcp_frac of it); the thumb on a weighted joint vector (palmar abduction + flexion: down onto
    a top face under a palm-down hand)."""

    def __init__(self, ctx: SkillContext, side: str, *, thumb_vec, k_i: float = 0.6, off_lo: float = -0.25,
                 off_hi: float = 0.8, mcp_frac: float = 0.3):
        self.side, self.thumb_vec, self.k_i, self.off_lo, self.off_hi, self.mcp_frac = side, tuple(thumb_vec), k_i, off_lo, off_hi, mcp_frac
        self.off = {f: 0.0 for f in ("thumb",) + LONG}
        self.goal = {f: None for f in ("thumb",) + LONG}
        self.line = None
        self.k_i_line = 0.0015           # m per N s along the thumb's pressing line
        self.max_rate = None             # rad/s cap on the offset change (None = uncapped: the earlier behaviour)
        self.line_cap_fix = True         # thumb line under a binding max_rate: depth step = capped step x k_i_line / k_i
                                         # (default since 2026-11-16; False = the legacy sum, which reversed the depth)
        self.curl_frac = 1.0             # curl moves by curl_frac x the offset (opt-in < 1 with mcp_frac ~1: an MCP-led
                                         # closure keeps fingertips pointing down low on a far side face, flat family)

    def set_goal(self, digit: str, F) -> None:
        self.goal[digit] = F

    def init_from(self, ctx: SkillContext, q_cmd: dict) -> None:
        """Start the offsets at the current deflection (command - measured), so taking over a held grasp keeps its
        forces (from offset 0 the targets fell to the measured posture and a tilted slab dropped flat at once: rh runs)."""
        s = self.side
        qm = ctx.hands[s].measured(ctx.obs)
        for f in LONG:
            k = f"{s}_{f}_curl" if self.curl_frac >= self.mcp_frac else f"{s}_{f}_mcp_flex"
            fr = max(self.curl_frac, self.mcp_frac) if self.curl_frac != 1.0 else 1.0
            if k in q_cmd and k in qm:
                self.off[f] = float(np.clip((q_cmd[k] - qm[k]) / max(fr, 1e-6), self.off_lo, self.off_hi))
        num = sum(w * (q_cmd[f"{s}_{j}"] - qm[f"{s}_{j}"]) for j, w in self.thumb_vec if f"{s}_{j}" in q_cmd)
        den = sum(w * w for _, w in self.thumb_vec)
        self.off["thumb"] = float(np.clip(num / max(den, 1e-9), self.off_lo, self.off_hi))

    def thumb_line(self, ctx: SkillContext, q_cmd: dict, obj: str, depths=(-0.004, -0.002, 0.0, 0.002, 0.004, 0.006),
                   n_world=None) -> float:
        """Switch the thumb to a pressing LINE: thumb joint solutions (ThumbIK, private model) that move the thumb pad
        from where it is now along the object's face normal (its +z in the hand frame, from the measured poses) by each
        depth (m, + = into the face); the force loop then integrates the depth (k_i_line m per N s). With a joint-space
        "press" vector the pad slid off the top face's near edge within 0.2 s of touching (tx runs). Returns the IK
        residual (m, worst over the line)."""
        from .press import ThumbIK
        s = self.side
        ik = ThumbIK(ctx, s)
        p_h, R_h = link_pose(ctx, hand_link(s))
        R_o = obj_pose(ctx, obj)[1]
        # n_world (opt-in, caliper): the pressed face's outward normal in the world (default: the object's +z)
        n_h = R_h.T @ (R_o[:, 2] if n_world is None else np.asarray(n_world, float))
        qt0 = np.array([q_cmd[n] for n in ik.names], float)
        p0, _ = ik.fk(q_cmd, qt0)
        sols, worst, q_prev = [], 0.0, qt0
        for d in depths:
            qt, err = ik.solve(q_cmd, p0 - n_h * d, n_h, q0=q_prev, w_dir=0.0)
            sols.append(qt)
            worst = max(worst, err)
            q_prev = qt
        self.line = (np.asarray(depths, float), np.asarray(sols, float), list(ik.names))
        self.off["thumb"] = 0.0
        return worst

    def targets(self, ctx: SkillContext, Fd: dict, q_cmd: dict) -> dict:
        s, dt = self.side, ctx.dt
        hm = ctx.hands.get(s)
        qm = hm.measured(ctx.obs)
        q = dict(q_cmd)
        for f in ("thumb",) + LONG:
            Fg = self.goal[f]
            if Fg is None:
                continue
            e = float(Fg) - Fd.get(f, 0.0)
            if f == "thumb" and getattr(self, "line", None) is not None and getattr(self, "line_exact", False):
                # opt-in (caliper): the line's depth integrates exactly k_i_line x error (m per N s), capped at
                # line_rate m/s; the default path below adds the rate-capped joint step first, which reverses the
                # depth's direction whenever |k_i e| exceeds max_rate (e > 1.33 N at k_i 0.6, max_rate 0.8)
                ds, sols, names = self.line
                st = self.k_i_line * e * dt
                lr = getattr(self, "line_rate", None)
                if lr is not None:
                    st = float(np.clip(st, -lr * dt, lr * dt))
                self.off[f] = float(np.clip(self.off[f] + st, ds[0], ds[-1]))
                for i, n in enumerate(names):
                    q[n] = float(np.interp(self.off[f], ds, sols[:, i]))
                continue
            step = raw = self.k_i * e * dt
            if self.max_rate is not None:                 # a person closes slowly round a light object
                step = float(np.clip(step, -self.max_rate * dt, self.max_rate * dt))
            off0 = self.off[f]
            self.off[f] = float(np.clip(self.off[f] + step, self.off_lo, self.off_hi))
            if f == "thumb" and getattr(self, "line", None) is not None:
                ds, sols, names = self.line
                if step != raw and getattr(self, "line_cap_fix", True):
                    # default since 2026-11-16: when the rate cap binds, the line's depth moves by the capped
                    # step scaled k_i_line / k_i (the same fraction of its full-error speed as the joints). The legacy
                    # sum below (capped step + (k_i_line - k_i) e dt) reversed the depth's direction once |k_i e| >
                    # max_rate (e > 1.33 N at k_i 0.6, max_rate 0.8). Uncapped ticks keep the legacy arithmetic, bit
                    # for bit. line_cap_fix = False restores the legacy sum.
                    self.off[f] = float(np.clip(off0 + step * (self.k_i_line / self.k_i), ds[0], ds[-1]))
                else:
                    self.off[f] = float(np.clip(self.off[f] + (self.k_i_line - self.k_i) * e * dt, ds[0], ds[-1]))
                for i, n in enumerate(names):
                    q[n] = float(np.interp(self.off[f], ds, sols[:, i]))
            elif f == "thumb":
                for j, w in self.thumb_vec:
                    k = f"{s}_{j}"
                    q[k] = qm[k] + w * self.off[f]
            else:
                kc, km = f"{s}_{f}_curl", f"{s}_{f}_mcp_flex"
                q[kc] = qm[kc] + self.curl_frac * self.off[f]
                q[km] = qm[km] + self.mcp_frac * self.off[f]
        return q


def digit_forces(ctx: SkillContext, side: str, obj: str) -> dict:
    from .reach import finger_of_link
    out = {f: 0.0 for f in ("thumb",) + LONG + ("palm",)}
    for ln, F in hand_forces(ctx, side, obj).items():
        f = finger_of_link(side, ln)
        if f in out:
            out[f] += F
    return out


class SlabTilt(Skill):
    """The tilt-up pickup with per-digit force control around the measured hand (DigitForce):
    seek   down until the fingertips reach the table beside the far side (outside it) or the thumb the top face;
    settle the thumb presses the top face near the near edge at thumb_N (it pins the pivot edge) while the arm brings
           the fingertips down onto the table;
    hook   the long fingers close to hook_N: their tips wedge under the far BOTTOM edge lightly;
    roll   the hand rotates rigidly about the slab's near bottom edge by roll_deg over roll_T (min-jerk) with the
           fingers at F_roll and the thumb at thumb_N: the far edge rises with the hooked fingertips;
    DONE when tilted >= tilt_done_deg with the thumb and >= 2 long fingers on it for 0.15 s after the roll; FAILED if it
    slides > slide_fail_m, tips past tilt_fail_deg, or no hold 1 s after the roll. Claims arm + hand."""
    name = "slab_tilt"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, seek_mm_s: float = 25.0, seek_max: float = 0.05,
                 hook_N: float = 0.6, thumb_N: float = 1.2, F_roll: float = 1.2, roll_deg: float = 60.0,
                 roll_T: float = 1.2, tilt_done_deg: float = 30.0, tilt_fail_deg: float = 100.0,
                 slide_fail_m: float = 0.04, hook_max_s: float = 0.8, thumb_max_s: float = 0.8, k_i: float = 0.6,
                 table_margin: float = 0.003, grip: float = 0.3, grip_thumb: float = 0.3, stiff_arm: float = 1.0,
                 fingers=("index", "middle", "ring"), timeout_s: float = 8.0, arm_rate: float = 0.006,
                 catch: bool = False, catch_deg: float = 15.0,
                 thumb_vec=(("thumb_cmc_abd", 0.7), ("thumb_cmc_flex", 0.2), ("thumb_mcp_flex", 0.3), ("thumb_ip_flex", 0.6))):
        self.side, self.obj, self.shape = side, obj, shape
        self.seek_mm_s, self.seek_max, self.hook_N, self.thumb_N, self.F_roll = seek_mm_s, seek_max, hook_N, thumb_N, F_roll
        self.roll_deg, self.roll_T, self.tilt_done_deg, self.tilt_fail_deg = roll_deg, roll_T, tilt_done_deg, tilt_fail_deg
        self.slide_fail_m, self.hook_max_s, self.thumb_max_s, self.k_i = slide_fail_m, hook_max_s, thumb_max_s, k_i
        self.table_margin, self.grip, self.grip_thumb, self.stiff_arm = table_margin, grip, grip_thumb, stiff_arm
        self.fingers, self.timeout_s, self.thumb_vec = tuple(fingers), timeout_s, tuple(tuple(x) for x in thumb_vec)
        self.arm_rate = arm_rate
        self.catch, self.catch_deg = bool(catch), float(catch_deg)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        import dataclasses
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        drv.seek_dir = np.array([0.0, 0.0, -1.0])
        ko = []
        for k in (drv.keep_out or []):          # fingers free to touch the table, the palm keeps table_margin
            if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
                ko.append(dataclasses.replace(k, links=("forearm",)))
                ko.append(dataclasses.replace(k, links=("hand",), margin=float(self.table_margin), name="table_hand"))
            else:
                ko.append(k)
        drv.keep_out = ko
        self.hand_names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.hand_names)
        self.q = dict(self.shape.at(0.0))
        self.df = DigitForce(ctx, s, thumb_vec=self.thumb_vec, k_i=self.k_i)
        self.t0 = self.t_phase = ctx.t
        self.phase = "seek"
        self.held_since = None
        self.xy0 = np.asarray(ctx.scene.obj(self.obj).pos[:2], float).copy()
        self.t_expected_end = max(tr.t_end, ctx.t) + self.hook_max_s + self.thumb_max_s + self.roll_T + 0.5
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)

    def _pivot(self, ctx: SkillContext):
        o = ctx.scene.obj(self.obj)
        d = self.shape.dims
        R = o.R @ self.shape.flip(o)
        p_e = o.pos + R @ np.array([0.0, d["W"] / 2 - 0.5 * d["r"], 0.0])
        far = o.pos + R @ np.array([0.0, -d["W"] / 2, 0.0])
        ax = R[:, 0]
        if float(np.cross(ax, far - p_e)[2]) < 0.0:
            ax = -ax
        return p_e, ax

    def _set(self, phase: str, ctx: SkillContext, **mark) -> None:
        self.phase, self.t_phase = phase, ctx.t
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event=phase, **mark)

    def step(self, ctx: SkillContext) -> Status:
        s, t, dt = self.side, ctx.t, ctx.dt
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        moved = float(np.linalg.norm(o.pos[:2] - self.xy0))
        if moved > self.slide_fail_m or o.tilt_deg > self.tilt_fail_deg:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="slab_lost", tilt=round(o.tilt_deg, 1), moved_mm=round(moved * 1e3, 1))
            return Status.FAILED
        Fd = digit_forces(ctx, s, self.obj)
        Ftab = _table_force(ctx, s)
        drv.homing = self.phase == "seek" and sum(Fd.values()) < 0.1 and Ftab < 0.3
        n_on = sum(Fd[f] >= 0.5 * self.hook_N for f in self.fingers)
        if self.phase == "seek":
            write(ctx, blend(self.q_from, self.q, M.minjerk((t - self.t0) / 0.25)))
            track_done = t >= drv.track.t_end - 0.05
            if Ftab >= 0.5 or Fd["thumb"] >= 0.8 or (track_done and drv.seek >= self.seek_max - 1e-6):
                self.q = commanded(ctx, self.hand_names)
                if self.catch:
                    # catch mode: the fingertips hook under the far edge and tip the slab up by themselves; the thumb
                    # hovers over the top face and catches it as that face rotates into it (tza / tzc: the fingers alone
                    # tipped it to 70 deg; with the thumb pinning first, the hand's roll dragged it 40 mm)
                    for f in self.fingers:
                        self.df.set_goal(f, self.hook_N)
                    self._set("hook", ctx, table_N=round(Ftab, 2), thumb_N=round(Fd["thumb"], 2), seek_mm=round(drv.seek * 1e3, 1))
                else:
                    self.df.set_goal("thumb", self.thumb_N)
                    self._set("settle", ctx, table_N=round(Ftab, 2), thumb_N=round(Fd["thumb"], 2), seek_mm=round(drv.seek * 1e3, 1))
            elif track_done:
                drv.seek = min(self.seek_max, drv.seek + self.seek_mm_s * 1e-3 * dt)
        else:
            self.q = self.df.targets(ctx, Fd, self.q)
            write(ctx, self.shape._clip(self.q))
            if int(ctx.obs.get("frame", 0)) % 6 == 0:
                qm = ctx.hands[s].measured(ctx.obs)
                ctx.mark(skill=self.name, side=s, event="trace", phase=self.phase, F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                         off={k: round(v, 3) for k, v in self.df.off.items() if self.df.goal[k] is not None},
                         tab=round(Ftab, 2), seek_mm=round(drv.seek * 1e3, 1), tilt=round(o.tilt_deg, 1),
                         thumb_q={j: round(math.degrees(qm[f"{s}_{j}"]), 1) for j, _ in self.thumb_vec},
                         thumb_cmd={j: round(math.degrees(self.q[f"{s}_{j}"]), 1) for j, _ in self.thumb_vec})
        if self.phase in ("settle", "hook", "roll") and self.df.line is None and Fd["thumb"] >= 0.3:
            err = self.df.thumb_line(ctx, self.q, self.obj)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="thumb_line", err_mm=round(err * 1e3, 2),
                     thumb_N=round(Fd["thumb"], 2))
        if self.catch and self.phase in ("hook", "roll"):
            if self.df.goal["thumb"] is None and (o.tilt_deg >= self.catch_deg or Fd["thumb"] >= 0.3):
                self.df.set_goal("thumb", self.thumb_N)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="catch", tilt=round(o.tilt_deg, 1), thumb_N=round(Fd["thumb"], 2))
            if self.phase == "hook" and o.tilt_deg >= self.tilt_done_deg:
                self._set("roll", ctx, tilt=round(o.tilt_deg, 1), thumb_N=round(Fd["thumb"], 2),
                          fingers={f: round(Fd[f], 2) for f in self.fingers})
                self.t_roll_end = ctx.t
            elif self.phase == "hook" and ctx.t - self.t_phase > self.hook_max_s:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_tilt", tilt=round(o.tilt_deg, 1),
                         contacts={k: round(v, 2) for k, v in Fd.items() if v > 0})
                return Status.FAILED
        elif self.phase in ("settle", "hook", "roll"):
            # the ARM regulates the thumb's press (its pad sits near the pivot edge): down while it is light, up while it
            # is heavy (the thumb's own loop alone let the arm's descent and the roll crush it at 5-11 N, tv*y); fingertips
            # pressing the table hard also lift it
            v = 0.0
            if Fd["thumb"] > 1.6 * self.thumb_N or Ftab > 4.0:
                v = -self.arm_rate
            elif Fd["thumb"] < 0.6 * self.thumb_N and Ftab < 2.0:
                v = self.arm_rate
            drv.seek = float(np.clip(drv.seek + v * dt, -0.03, self.seek_max + 0.02))
        if self.phase == "settle":
            if (Ftab >= 0.3 and Fd["thumb"] >= 0.6 * self.thumb_N) or t - self.t_phase > self.thumb_max_s:
                for f in self.fingers:
                    self.df.set_goal(f, self.hook_N)
                self._set("hook", ctx, table_N=round(Ftab, 2), thumb_N=round(Fd["thumb"], 2), tilt=round(o.tilt_deg, 1))
        elif self.phase == "hook" and not self.catch:
            if n_on >= 2 or o.tilt_deg > 3.0 or t - self.t_phase > self.hook_max_s:
                for f in self.fingers:
                    self.df.set_goal(f, self.F_roll)
                p_e, ax = self._pivot(ctx)
                tr = drv.track
                from .reach import ex
                Rr = ex(ax * math.radians(self.roll_deg))
                p_w, R_w = tr.p_end, tr.R_end
                tr.add(t, self.roll_T, p=p_e + Rr @ (p_w - p_e), R=Rr @ R_w, label="slab_roll_up")
                self.t_roll_end = t + self.roll_T
                self.t_expected_end = self.t_roll_end + 0.3
                self._set("roll", ctx, thumb_N=round(Fd["thumb"], 2), fingers={f: round(Fd[f], 2) for f in self.fingers},
                          tilt=round(o.tilt_deg, 1), table_N=round(Ftab, 2))
        elif self.phase == "roll":
            ok = Fd["thumb"] >= 0.3 and n_on >= 2 and o.tilt_deg >= self.tilt_done_deg
            self.held_since = (t if self.held_since is None else self.held_since) if ok else None
            if self.held_since is not None and t - self.held_since >= 0.15 and t >= self.t_roll_end - 0.05:
                self._capture(ctx, Fd)
                drv.update(ctx)
                return Status.DONE
            if t > self.t_roll_end + 1.0:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", tilt=round(o.tilt_deg, 1),
                         contacts={k: round(v, 2) for k, v in Fd.items() if v > 0})
                return Status.FAILED
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING

    def _capture(self, ctx: SkillContext, Fd: dict) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.homing, drv.homing_mask = False, None
        p_h, R_h = link_pose(ctx, hand_link(s))
        p_o, R_o = obj_pose(ctx, self.obj)
        ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
        ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[s].measured(ctx.obs)
        ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
        ctx.blackboard[f"digit_force_{self.obj}"] = self.df
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", tilt=round(ctx.scene.obj(self.obj).tilt_deg, 1),
                 contacts={k: round(v, 2) for k, v in Fd.items() if v > 0})


def digit_contacts_local(ctx: SkillContext, side: str, obj: str) -> dict:
    """digit -> list of (point in the object frame, force) of its contacts with obj this tick."""
    from .reach import finger_of_link
    o = ctx.scene.obj(obj)
    pre = hand_link(side)
    out: dict = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b == obj:
                f = finger_of_link(side, a)
                if f:
                    out.setdefault(f, []).append((o.to_local(np.asarray(c["point"], float)), float(c["force"])))
    return out


class SlabRegrip(Skill):
    """After the tilt-up (the slab leaning on its near bottom edge, ~50-70 deg, the long fingers pressing its far SIDE
    face, the thumb its top face): move the finger pads onto the BOTTOM face so they oppose the thumb (a hold that
    survives the lift: with the fingers on the side face the two digits push at 90 deg to each other and the slab fell
    out at every lift, tv_gate_a / pert_s1 / pert_s2). The thumb eases off, the hand slides `slide_m` along the slab's
    -z (the finger pads ride the side face past the far-bottom edge) with the fingers light, then the fingers curl
    onto the bottom face (F_hook) and the thumb presses the top face again (F_thumb). DONE when >= 2 long fingers touch
    at <= bottom_z m above the bottom face and the thumb at >= top_frac of the height for 0.2 s (the rubric's E2
    geometry); the grasp facts are re-captured. FAILED after timeout_s. Claims arm + hand."""
    name = "slab_regrip"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, slide_m: float = 0.016, slide_T: float = 0.6,
                 F_light: float = 0.5, F_hook: float = 1.8, F_thumb: float = 1.5, thumb_ease: float = 0.12,
                 bottom_z: float = 0.009, top_frac: float = 0.75, timeout_s: float = 3.5, k_i: float = 0.5,
                 F_thumb_slide: float | None = 0.6,
                 thumb_vec=(("thumb_cmc_abd", 0.7), ("thumb_cmc_flex", 0.2), ("thumb_mcp_flex", 0.3), ("thumb_ip_flex", 0.6)),
                 fingers=("index", "middle", "ring")):
        self.side, self.obj, self.shape = side, obj, shape
        self.slide_m, self.slide_T, self.F_light, self.F_hook, self.F_thumb = slide_m, slide_T, F_light, F_hook, F_thumb
        self.thumb_ease, self.bottom_z, self.top_frac, self.timeout_s, self.k_i = thumb_ease, bottom_z, top_frac, timeout_s, k_i
        self.F_thumb_slide = F_thumb_slide
        self.thumb_vec, self.fingers = tuple(tuple(x) for x in thumb_vec), tuple(fingers)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx, rebase=True)
        self.names = hand_actuators(ctx, s)
        self.q = commanded(ctx, self.names)
        self.df = DigitForce(ctx, s, thumb_vec=self.thumb_vec, k_i=self.k_i)
        self.df.init_from(ctx, self.q)
        for f in self.fingers:
            self.df.set_goal(f, self.F_light)
        # the thumb stays on its face lightly while the fingers slide (F_thumb_slide; eased off entirely, the slab fell
        # back flat at 48 deg: rg2), or is eased off by thumb_ease rad when F_thumb_slide is None
        if self.F_thumb_slide is not None:
            self.df.set_goal("thumb", self.F_thumb_slide)
        else:
            for j, w in self.thumb_vec:
                self.q[f"{s}_{j}"] -= w * self.thumb_ease
        o = ctx.scene.obj(self.obj)
        d = -o.R[:, 2]
        self.t_slide_end = tr.add(ctx.t, self.slide_T, p=tr.p_end + self.slide_m * d, label="slab_regrip_slide")
        self.t0 = ctx.t
        self.phase = "slide"
        self.ok_since = None
        self.t_expected_end = self.t_slide_end + 0.8
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="start", tilt=round(o.tilt_deg, 1))

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        Fd = digit_forces(ctx, s, self.obj)
        self.q = self.df.targets(ctx, Fd, self.q)
        write(ctx, self.shape._clip(self.q))
        if self.phase == "slide" and t >= self.t_slide_end:
            self.phase = "hook"
            for f in self.fingers:
                self.df.set_goal(f, self.F_hook)
            self.df.set_goal("thumb", self.F_thumb)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="hook", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     tilt=round(ctx.scene.obj(self.obj).tilt_deg, 1))
        if self.phase == "hook":
            loc = digit_contacts_local(ctx, s, self.obj)
            H = self.shape.dims["H"]
            low = sum(1 for f in self.fingers if any(p[2] <= self.bottom_z and F >= 0.2 for p, F in loc.get(f, [])))
            top = any(p[2] >= self.top_frac * H and F >= 0.2 for p, F in loc.get("thumb", []))
            ok = low >= 2 and top
            self.ok_since = (t if self.ok_since is None else self.ok_since) if ok else None
            if self.ok_since is not None and t - self.ok_since >= 0.2:
                p_h, R_h = link_pose(ctx, hand_link(s))
                p_o, R_o = obj_pose(ctx, self.obj)
                ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
                ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[s].measured(ctx.obs)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="regripped", tilt=round(ctx.scene.obj(self.obj).tilt_deg, 1),
                         F={k: round(v, 2) for k, v in Fd.items() if v > 0})
                drv.update(ctx)
                return Status.DONE
        if t - self.t0 > self.timeout_s:
            loc = digit_contacts_local(ctx, s, self.obj)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_regrip",
                     z_mm={f: [round(1e3 * float(p[2]), 1) for p, F in v] for f, v in loc.items()})
            return Status.FAILED
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        return Status.RUNNING


class SlabPinch(Skill):
    """The diagonal antipodal pinch of a slab lying flat: the thumb on the top edge nearer the hand,
    the fingertips under the far bottom edge, the two forces collinear across the cross-section through its centre.
    seek  down from the reach until the fingertips reach the table beside the far side (the shape puts them tip_out
          outside it); a thumb that lands on the near top edge first yields at thumb_yield_N (force loop), so the
          descent goes on (before: a thumb landing first left the fingertips 10-20 mm up the far side);
    close each long finger closes to F_finger (curl + MCP, rate-capped: an uncapped 2-3 N loop flicked the 90 g remote
          4-6 cm), the thumb presses to F_thumb; the arm keeps the fingertips light on the table;
    DONE  the thumb touching at >= thumb_z_frac of the height and >= 2 long fingers at <= finger_z_frac, each >= 0.3 N,
          for hold_s (tv_remote's slab grip geometry); the grasp facts and the DigitForce go to the blackboard.
    FAILED if the slab slides > slide_fail_m or tips > 30 deg before the grip, or no grip close_max_s after the touch."""
    name = "slab_pinch"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, seek_mm_s: float = 20.0, seek_max: float = 0.06,
                 thumb_yield_N: float = 1.0, F_finger: float = 1.5, F_thumb: float = 1.5, k_i: float = 0.5,
                 max_rate: float = 0.8, table_margin: float = 0.003, close_max_s: float = 2.0, hold_s: float = 0.2,
                 thumb_z_frac: float = 0.72, finger_z_frac: float = 0.5, slide_fail_m: float = 0.03,
                 table_N: tuple = (0.3, 3.0), grip: float = 0.3, grip_thumb: float = 0.3, stiff_arm: float = 1.0,
                 fingers=("index", "middle", "ring"), timeout_s: float = 8.0, thumb_anvil: bool = True,
                 thumb_press: float = 0.06, stop_on_thumb: bool = False, thumb_stop_N: float = 0.8,
                 glide_mm: float = 0.0, glide_T: float = 0.6, glide_press: float = 0.002,
                 thumb_vec=(("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)),
                 thumb_seek_cap: bool = False, thumb_first: bool = False, thumb_first_N: float = 0.4,
                 thumb_first_max: float = 0.5, thumb_first_s: float = 1.0, unload: bool = False,
                 unload_mm_s: float = 60.0, unload_tol: float = 0.002, unload_max_s: float = 0.6,
                 unload_rise: float = 0.003, close_mcp_frac: float | None = None, close_curl_frac: float | None = None,
                 thumb_place: bool = False, thumb_place_angle: float = 45.0, thumb_place_out: float = 0.004,
                 thumb_place_press: float = 0.004, thumb_place_T: float = 0.45, slide_xy0=None,
                 contact_N: float = 0.3):
        self.side, self.obj, self.shape = side, obj, shape
        # unload (opt-in, flat family): once gripped, the seek depth is wound back until the commanded wrist is within
        # unload_tol of the measured one (the hand stops pressing the fingertips into the table) before DONE: without it
        # the next skill's capture started 20-26 mm below the real hand, the lift stalled, then its integral snapped the
        # hand up and the slab shot out of the pinch (F_dev3 runs)
        self.unload, self.unload_mm_s, self.unload_tol, self.unload_max_s = unload, unload_mm_s, unload_tol, unload_max_s
        self.unload_rise = unload_rise
        self.close_mcp_frac, self.close_curl_frac = close_mcp_frac, close_curl_frac
        # thumb_place (opt-in, flat family / tv_remote): at the touch the thumb pad is put on the near TOP edge (the
        # rounded edge at thumb_place_angle from the side face, from the measured hand and slab poses, ThumbIK on the
        # private model): out from where it is, over to thumb_place_out outside the edge, then thumb_place_press into it
        # (the anvil). The yielding thumb otherwise slid down the near side face as the hand went 10 mm deeper than its
        # design (contact at 7-15 mm of 22: the lateral pinch, below the task's slab grip)
        self.thumb_place, self.thumb_place_angle, self.thumb_place_out = thumb_place, thumb_place_angle, thumb_place_out
        self.thumb_place_press, self.thumb_place_T = thumb_place_press, thumb_place_T
        # slide_xy0 (opt-in): the slab's start (x, y), so slide_fail_m counts from where it lay before the reach, across
        # retries (the no-pushing rule: abort once it has moved that far before the pads close); contact_N: the force a
        # digit contact needs to count for DONE (lowered with light, load-scaled grip goals)
        self.slide_xy0, self.contact_N = slide_xy0, float(contact_N)
        # thumb_seek_cap (opt-in, flat family): during the seek the thumb's yield loop only OPENS the thumb (never past
        # its preshape toward the palm: with no contact the integral loop curled it under the palm, F_dev1 runs)
        # thumb_first (opt-in): at the touch, a thumb without contact closes first (force loop to thumb_first_N, at most
        # thumb_first_max rad along thumb_vec, thumb_first_s s) while the fingers keep their posture; then the closure
        # (without it the fingers pushed the slab 33 mm across the table into an absent thumb, F_dev1 seeds 2-3)
        self.thumb_seek_cap, self.thumb_first, self.thumb_first_N = thumb_seek_cap, thumb_first, thumb_first_N
        self.thumb_first_max, self.thumb_first_s = thumb_first_max, thumb_first_s
        self.thumb_anvil, self.thumb_press = thumb_anvil, thumb_press
        self.stop_on_thumb, self.thumb_stop_N = stop_on_thumb, thumb_stop_N
        self.glide_mm, self.glide_T, self.glide_press = glide_mm, glide_T, glide_press
        self.seek_mm_s, self.seek_max, self.thumb_yield_N, self.F_finger, self.F_thumb = seek_mm_s, seek_max, thumb_yield_N, F_finger, F_thumb
        self.k_i, self.max_rate, self.table_margin, self.close_max_s, self.hold_s = k_i, max_rate, table_margin, close_max_s, hold_s
        self.thumb_z_frac, self.finger_z_frac, self.slide_fail_m, self.table_N = thumb_z_frac, finger_z_frac, slide_fail_m, tuple(table_N)
        self.grip, self.grip_thumb, self.stiff_arm, self.fingers, self.timeout_s = grip, grip_thumb, stiff_arm, tuple(fingers), timeout_s
        self.thumb_vec = tuple(tuple(x) for x in thumb_vec)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        import dataclasses
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        drv.seek_dir = np.array([0.0, 0.0, -1.0])
        ko = []
        for k in (drv.keep_out or []):          # fingers free to touch the table, the palm keeps table_margin
            if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
                ko.append(dataclasses.replace(k, links=("forearm",)))
                ko.append(dataclasses.replace(k, links=("hand",), margin=float(self.table_margin), name="table_hand"))
            else:
                ko.append(k)
        drv.keep_out = ko
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.q = dict(self.shape.at(0.0))
        self.df = DigitForce(ctx, s, thumb_vec=self.thumb_vec, k_i=self.k_i)
        self.df.max_rate = self.max_rate
        if self.close_mcp_frac is not None:
            self.df.mcp_frac = float(self.close_mcp_frac)
        if self.close_curl_frac is not None:
            self.df.curl_frac = float(self.close_curl_frac)
        self.t0 = self.t_phase = ctx.t
        self.phase = "seek"
        self.ok_since = None
        o = ctx.scene.obj(self.obj)
        self.xy0 = (np.asarray(self.slide_xy0, float)[:2].copy() if self.slide_xy0 is not None
                    else np.asarray(o.pos[:2], float).copy())
        self.t_expected_end = max(tr.t_end, ctx.t) + 1.5
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)

    def step(self, ctx: SkillContext) -> Status:
        s, t, dt = self.side, ctx.t, ctx.dt
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        moved = float(np.linalg.norm(o.pos[:2] - self.xy0))
        if moved > self.slide_fail_m or o.tilt_deg > 30.0:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="slab_lost", tilt=round(o.tilt_deg, 1), moved_mm=round(moved * 1e3, 1))
            return Status.FAILED
        Fd = digit_forces(ctx, s, self.obj)
        Ftab = _table_force(ctx, s)
        drv.homing = self.phase == "seek" and sum(Fd.values()) < 0.1 and Ftab < 0.3
        if self.phase == "seek":
            if Fd["thumb"] >= 0.3 and self.df.goal["thumb"] is None and not self.stop_on_thumb:
                self.q = commanded(ctx, self.names)
                self.df.init_from(ctx, self.q)
                self.df.set_goal("thumb", self.thumb_yield_N)
            if self.df.goal["thumb"] is None:
                write(ctx, blend(self.q_from, self.q, M.minjerk((t - self.t0) / 0.25)))
            else:
                self.q = self.df.targets(ctx, Fd, self.q)
                if self.thumb_seek_cap:
                    q_pre = self.shape.at(0.0)
                    for j, w in self.thumb_vec:
                        k = f"{s}_{j}"
                        if k in q_pre:
                            self.q[k] = min(self.q[k], q_pre[k]) if w > 0 else max(self.q[k], q_pre[k])
                write(ctx, self.shape._clip(self.q))
            track_done = t >= drv.track.t_end - 0.05
            thumb_stop = self.stop_on_thumb and Fd["thumb"] >= self.thumb_stop_N
            if Ftab >= 0.5 or thumb_stop or (track_done and drv.seek >= self.seek_max - 1e-6):
                self.q = commanded(ctx, self.names)
                self.df.init_from(ctx, self.q)
                if self.thumb_first and not self.thumb_place and Fd["thumb"] < self.thumb_first_N:
                    self.df.set_goal("thumb", self.thumb_first_N)
                    for f in self.fingers:
                        self.df.set_goal(f, None)
                    self.q_thumb0 = {f"{s}_{j}": self.q[f"{s}_{j}"] for j, w in self.thumb_vec}
                    self.phase, self.t_phase = "thumb", t
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="thumb_first", table_N=round(Ftab, 2),
                             thumb_N=round(Fd["thumb"], 2), seek_mm=round(drv.seek * 1e3, 1))
                    drv.update(ctx)
                    ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
                    return Status.RUNNING
                if self.thumb_place and self._thumb_place_plan(ctx):
                    self.df.set_goal("thumb", None)
                    for f in self.fingers:
                        self.df.set_goal(f, None)
                    self.phase, self.t_phase = "thumb_place", t
                    drv.update(ctx)
                    ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
                    return Status.RUNNING
                self._to_close(ctx, Fd, Ftab, drv)
            elif track_done:
                drv.seek = min(self.seek_max, drv.seek + self.seek_mm_s * 1e-3 * dt)
        elif self.phase == "thumb":
            self.q = self.df.targets(ctx, Fd, self.q)
            for j, w in self.thumb_vec:                 # at most thumb_first_max rad along thumb_vec past the touch
                k = f"{s}_{j}"
                lim = self.q_thumb0[k] + w * self.thumb_first_max
                self.q[k] = min(self.q[k], lim) if w > 0 else max(self.q[k], lim)
            write(ctx, self.shape._clip(self.q))
            if Fd["thumb"] >= self.thumb_first_N or t - self.t_phase > self.thumb_first_s:
                self.q = commanded(ctx, self.names)
                self.df.init_from(ctx, self.q)
                self._to_close(ctx, Fd, Ftab, drv)
        elif self.phase == "thumb_place":
            u = (t - self.t_phase) / self.thumb_place_T
            k = min(len(self.tp_sols) - 1.0, max(0.0, u * (len(self.tp_sols) - 1)))
            i0 = int(np.floor(k))
            i1 = min(i0 + 1, len(self.tp_sols) - 1)
            w = M.minjerk(k - i0) if i1 > i0 else 0.0
            qt = (1.0 - w) * self.tp_sols[i0] + w * self.tp_sols[i1]
            for n, v in zip(self.tp_names, qt):
                self.q[n] = float(v)
            write(ctx, self.shape._clip(self.q))
            if u >= 1.0:
                self.q = dict(self.q)
                self.df.init_from(ctx, self.q)
                self._to_close(ctx, Fd, Ftab, drv, thumb_extra=False)
        elif self.phase == "unload":
            self.q = self.df.targets(ctx, Fd, self.q)
            write(ctx, self.shape._clip(self.q))
            pm, _ = link_pose(ctx, hand_link(s))
            pc = drv.wrist_cmd[0] if drv.wrist_cmd is not None else pm
            gap = float(pm[2] - pc[2])               # > 0: the command is below the real hand (pressing)
            risen = float(o.pos[2]) - self.z_unload  # the slab leaving the table = the hand no longer presses down
            if gap > self.unload_tol and risen < self.unload_rise and t - self.t_phase < self.unload_max_s:
                drv.seek = max(drv.seek - self.unload_mm_s * 1e-3 * dt, -0.02)
            else:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="unloaded", gap_mm=round(gap * 1e3, 1),
                         risen_mm=round(risen * 1e3, 1),
                         seek_mm=round(drv.seek * 1e3, 1), table_N=round(Ftab, 2), s=round(t - self.t_phase, 2))
                drv.update(ctx)
                return Status.DONE
        else:
            self._close_step(ctx, Fd, Ftab, drv, o, moved)
            if self._ret is Status.DONE and self.unload:
                self._ret = None
                self.phase, self.t_phase = "unload", t
                self.z_unload = float(o.pos[2])
                return Status.RUNNING
            if self._ret is not None:
                return self._ret
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING

    def _thumb_place_plan(self, ctx) -> bool:
        """ThumbIK waypoints for thumb_place (see __init__): (from where it is) -> thumb_place_out off the near top
        edge -> thumb_place_press into it; False (no plan) when the IK misses by > 6 mm."""
        from .press import ThumbIK
        s = self.side
        ik = ThumbIK(ctx, s)
        o = ctx.scene.obj(self.obj)
        p_h, R_h = link_pose(ctx, hand_link(s))
        p_o, R_o = obj_pose(ctx, self.obj)
        Rw = R_o @ self.shape.flip(o)                     # the design frame (near edge +y) in the world
        q_now = commanded(ctx, self.names)
        qt0 = np.array([q_now[n] for n in ik.names], float)
        pad0, _ = ik.fk(q_now, qt0)
        pad0_w = p_h + R_h @ pad0
        x_t = float((Rw.T @ (pad0_w - p_o))[0])
        d = self.shape.dims
        r = float(d["r"])
        a = math.radians(self.thumb_place_angle)
        n_d = np.array([0.0, math.cos(a), math.sin(a)])
        surf = np.array([x_t, d["W"] / 2 - r + r * math.cos(a), d["H"] - r + r * math.sin(a)])
        off = float(self.shape.thumb_pad_off)

        def to_h(pd):
            return R_h.T @ (p_o + Rw @ pd - p_h)
        n_h = R_h.T @ (Rw @ n_d)
        targets = [pad0 + n_h * 0.0 + R_h.T @ (Rw @ np.array([0.0, 1.0, 0.0])) * self.thumb_place_out,
                   to_h(surf + n_d * (off + self.thumb_place_out)),
                   to_h(surf + n_d * (off - self.thumb_place_press))]
        sols, q_prev, worst = [qt0], qt0, 0.0
        for i, tg in enumerate(targets):
            qt, err = ik.solve(q_now, tg, n_h, q0=q_prev, w_dir=0.0)
            if i > 0:
                worst = max(worst, err)
            sols.append(qt)
            q_prev = qt
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="thumb_place", err_mm=round(worst * 1e3, 1),
                 x_mm=round(x_t * 1e3, 1), z_mm=round(float(surf[2]) * 1e3, 1))
        if worst > 0.006:
            return False
        self.tp_sols, self.tp_names = sols, list(ik.names)
        return True

    def _to_close(self, ctx, Fd, Ftab, drv, thumb_extra: bool = True):
        s, t = self.side, ctx.t
        for f in self.fingers:
            self.df.set_goal(f, self.F_finger)
        if self.thumb_anvil:
            # the thumb as an anvil: its commanded posture fixed (pressing thumb_press rad past where it is), the
            # fingers' force pulls the slab against it (with a thumb force loop too the fingers out-pushed it
            # and the remote shot 30 mm out of the pinch toward the person: dp runs)
            self.df.set_goal("thumb", None)
            for j, w in self.thumb_vec:
                self.q[f"{s}_{j}"] += w * self.thumb_press * (1.0 if thumb_extra else 0.0)
        else:
            self.df.set_goal("thumb", self.F_thumb)
        self.phase, self.t_phase = "close", t
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch", table_N=round(Ftab, 2), thumb_N=round(Fd["thumb"], 2),
                 seek_mm=round(drv.seek * 1e3, 1))

    def _close_step(self, ctx, Fd, Ftab, drv, o, moved):
        s, t, dt = self.side, ctx.t, ctx.dt
        self._ret = None
        self.q = self.df.targets(ctx, Fd, self.q)
        write(ctx, self.shape._clip(self.q))
        lo, hi = self.table_N
        if Ftab > hi:
            drv.seek -= 5e-3 * dt
        elif Ftab < lo and Fd["thumb"] < 2.0 * self.F_thumb:
            drv.seek = min(self.seek_max + 0.02, drv.seek + 3e-3 * dt)
        loc = digit_contacts_local(ctx, s, self.obj)
        H = self.shape.dims["H"]
        cN = self.contact_N
        th_ok = any(p[2] >= self.thumb_z_frac * H and F >= cN for p, F in loc.get("thumb", []))
        n_low = sum(1 for f in self.fingers if any(p[2] <= self.finger_z_frac * H and F >= cN for p, F in loc.get(f, [])))
        ok = th_ok and n_low >= 2
        # thumb glide: a lateral pinch reached with the thumb low on the near side face (it yields and slides down
        # the side while the hand descends to the table) -> the thumb pad slides up onto the near top edge under
        # pressure (ThumbIK path), so the two forces become the diagonal opposition (and the task's slab grip)
        if (self.glide_mm > 0 and self.phase == "close" and not th_ok and n_low >= 2 and Fd["thumb"] >= 0.5
                and t - self.t_phase > 0.3):
            self._glide_plan(ctx)
            self.phase, self.t_glide = "glide", t
        if self.phase == "glide":
            u = min(1.0, (t - self.t_glide) / self.glide_T)
            qt = np.array([np.interp(M.minjerk(u), self.g_s, self.g_sol[:, i]) for i in range(len(self.g_names))])
            for n, v in zip(self.g_names, qt):
                self.q[n] = float(v)
            write(ctx, self.shape._clip(self.q))
        self.ok_since = (t if self.ok_since is None else self.ok_since) if ok else None
        if int(ctx.obs.get("frame", 0)) % 6 == 0:
            ctx.mark(skill=self.name, side=s, event="trace", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     z_mm={f: [round(1e3 * float(p[2]), 1) for p, F_ in v] for f, v in loc.items()},
                     tab=round(Ftab, 2), tilt=round(o.tilt_deg, 1))
        if self.ok_since is not None and t - self.ok_since >= self.hold_s:
            p_h, R_h = link_pose(ctx, hand_link(s))
            p_o, R_o = obj_pose(ctx, self.obj)
            ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
            ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[s].measured(ctx.obs)
            ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
            ctx.blackboard[f"digit_force_{self.obj}"] = self.df
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     tilt=round(o.tilt_deg, 1), moved_mm=round(moved * 1e3, 1))
            drv.update(ctx)
            self._ret = Status.DONE
            return
        if t - self.t_phase > self.close_max_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     z_mm={f: [round(1e3 * float(p[2]), 1) for p, F_ in v] for f, v in loc.items()})
            self._ret = Status.FAILED
            return


def _slab_glide_plan(self, ctx: SkillContext) -> None:
    """ThumbIK path for SlabPinch's glide: the thumb pad from where it is, glide_mm up the slab's +z and glide_press m
    into the slab (toward its centre across the width), as joint solutions at 5 points of the path."""
    from .press import ThumbIK
    s = self.side
    ik = ThumbIK(ctx, s)
    p_h, R_h = link_pose(ctx, hand_link(s))
    p_o, R_o = obj_pose(ctx, self.obj)
    o = ctx.scene.obj(self.obj)
    up_h = R_h.T @ R_o[:, 2]
    # into the slab: from the thumb's contact toward the slab's axis line, horizontal in the slab frame
    loc = digit_contacts_local(ctx, s, self.obj).get("thumb") or []
    y_c = float(np.mean([p[1] for p, F in loc])) if loc else self.shape.dims["W"] / 2
    in_h = R_h.T @ (R_o @ np.array([0.0, -np.sign(y_c), 0.0]))
    qt0 = np.array([self.q[n] for n in ik.names], float)
    p0, _ = ik.fk(self.q, qt0)
    self.g_s = np.linspace(0.0, 1.0, 5)
    sols, q_prev, worst = [], qt0, 0.0
    for sv in self.g_s:
        qt, err = ik.solve(self.q, p0 + up_h * sv * self.glide_mm * 1e-3 + in_h * sv * self.glide_press, up_h, q0=q_prev, w_dir=0.0)
        sols.append(qt)
        q_prev = qt
        worst = max(worst, err)
    self.g_sol, self.g_names = np.asarray(sols), list(ik.names)
    self.df.set_goal("thumb", None)
    ctx.mark(skill=self.name, side=s, obj=self.obj, event="glide", err_mm=round(worst * 1e3, 2), y_mm=round(y_c * 1e3, 1))


SlabPinch._glide_plan = _slab_glide_plan


class SlabForceHold(Skill):
    """Keep a slab grip with the grasp's per-digit force loops (the DigitForce SlabPinch left on the blackboard, or a
    new one started at the current deflection): each digit keeps its force goal (F_finger / F_thumb, rate-capped) through
    the lift, the carry and the aim. Claims the hand only; FAILED if the hand loses the slab for lose_s."""
    name = "slab_force_hold"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, F_finger: float | None = None, F_thumb: float | None = None,
                 lose_s: float = 0.3, grip: float = 0.3, grip_thumb: float = 0.3, log_every: int = 30,
                 fingers=("index", "middle", "ring"), rest_ok: bool = False, rest_lift_m: float = 0.03,
                 rest_dz: float = 0.006, rest_tilt_deg: float = 10.0, cage_lift_m: float | None = None,
                 cage_curl: float = 0.35, cage_T: float = 0.5, cage_thumb_ease: float = 0.0,
                 cage_F_after: float | None = None):
        self.side, self.obj, self.shape = side, obj, shape
        # cage (opt-in, flat family): once the slab is cage_lift_m above where the hold started (off the table), the
        # long fingers curl cage_curl rad further over cage_T s (their force loops paused), so the fingertip ends, which
        # reach below the pads' contacts on the far side face, hook under the bottom edge: support from below instead
        # of friction alone (pinched slabs crept down 5-15 mm and squirted out over the rounded top edges);
        # cage_thumb_ease: the thumb anvil eases this many rad along its vector meanwhile (the slab settles onto the
        # hooks); then the force loops resume from the new deflection
        self.cage_lift_m, self.cage_curl, self.cage_T, self.cage_thumb_ease = cage_lift_m, cage_curl, cage_T, cage_thumb_ease
        self.cage_F_after = cage_F_after          # the fingers' force goal once caged (None: the goal they had)
        # rest_ok (opt-in, flat family): once the slab has been carried (risen >= rest_lift_m), losing the grip while it
        # lies on the support (bottom within rest_dz of the table, tilt <= rest_tilt_deg) is a set-down, not a drop:
        # DONE instead of FAILED (the bench's place lowered the slab until the fingertips under it met the table)
        self.rest_ok, self.rest_lift_m, self.rest_dz, self.rest_tilt_deg = rest_ok, rest_lift_m, rest_dz, rest_tilt_deg
        self.F_finger, self.F_thumb, self.lose_s, self.grip, self.grip_thumb = F_finger, F_thumb, lose_s, grip, grip_thumb
        self.log_every, self.fingers = log_every, tuple(fingers)
        self.claims = (f"{side}_hand",)

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        self.names = hand_actuators(ctx, s)
        self.q = commanded(ctx, self.names)
        df = ctx.blackboard.get(f"digit_force_{self.obj}")
        if df is None:
            df = DigitForce(ctx, s, thumb_vec=(("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)))
            df.max_rate = 0.8
            df.init_from(ctx, self.q)
        self.df = df
        if self.F_finger is not None:
            for f in self.fingers:
                df.set_goal(f, self.F_finger)
        if self.F_thumb is not None:
            df.set_goal("thumb", self.F_thumb)
        self.lost_since = None
        self.n = 0
        o = ctx.scene.obj(self.obj)
        self.z0, self.carried = float(o.pos[2]), False
        self.cage_t0, self.cage_done, self.cage_goals = None, False, None

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        Fd = digit_forces(ctx, s, self.obj)
        o = ctx.scene.obj(self.obj)
        self.carried = self.carried or float(o.pos[2]) - self.z0 >= self.rest_lift_m
        if (self.cage_lift_m is not None and not self.cage_done and self.cage_t0 is None
                and float(o.pos[2]) - self.z0 >= self.cage_lift_m):
            self.cage_t0, self.cage_q0 = t, dict(self.q)
            self.cage_goals = {f: self.df.goal[f] for f in self.fingers}
            for f in self.fingers:
                self.df.set_goal(f, None)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="cage", F={k: round(v, 2) for k, v in Fd.items() if v > 0})
        if self.cage_t0 is not None and not self.cage_done:
            u = M.minjerk(min(1.0, (t - self.cage_t0) / self.cage_T))
            q = dict(self.cage_q0)
            for f in self.fingers:
                q[f"{s}_{f}_curl"] = self.cage_q0[f"{s}_{f}_curl"] + u * self.cage_curl
            for j, w in self.df.thumb_vec:
                q[f"{s}_{j}"] = self.cage_q0[f"{s}_{j}"] - u * w * self.cage_thumb_ease
            self.q = q
            if t - self.cage_t0 >= self.cage_T:
                self.cage_done = True
                self.df.init_from(ctx, self.q)
                for f, g in (self.cage_goals or {}).items():
                    self.df.set_goal(f, self.cage_F_after if self.cage_F_after is not None else g)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="caged", F={k: round(v, 2) for k, v in Fd.items() if v > 0})
        else:
            self.q = self.df.targets(ctx, Fd, self.q)
        write(ctx, self.shape._clip(self.q))
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)
        tot = sum(Fd.values())
        tz = getattr(ctx.scene, "table_z", None)
        bottom = float(o.pos[2]) - (float(tz) if tz is not None else -1e9)
        if tot < 0.2 and self.lost_since is None:
            self.bottom_at_loss = bottom             # where the slab was when the hand let go
        self.lost_since = (t if self.lost_since is None else self.lost_since) if tot < 0.2 else None
        self.n += 1
        if self.n % self.log_every == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     total_N=round(tot, 2), tilt=round(ctx.scene.obj(self.obj).tilt_deg, 1))
        if self.lost_since is not None and t - self.lost_since >= self.lose_s:
            # a set-down only if the slab was already on (within rest_dz of) the support when the hand let go: a slab
            # dropped from the lift that lands flat is a drop (the first rest_ok counted those)
            if (self.rest_ok and self.carried and bottom <= self.rest_dz and o.tilt_deg <= self.rest_tilt_deg
                    and getattr(self, "bottom_at_loss", 1.0) <= self.rest_dz):
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="rested", bottom_mm=round(bottom * 1e3, 1),
                         tilt=round(o.tilt_deg, 1))
                return Status.DONE
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost")
            return Status.FAILED
        return Status.RUNNING


class SlabHold(Skill):
    """Keep the slab hold: per digit, the long fingers' curl (and a third as much MCP flexion) and the thumb's flexion
    (cmc flex / mcp / ip together) move slowly toward their force band (F_finger, F_thumb: under it they close, over
    it they open), grip efforts at grip / grip_thumb (the torque caps). The bands set the squeeze: people hold a light
    object with a grip force of ~1.5-3 x its weight more than needed to stop it slipping (descriptive). Claims the hand
    only (runs beside Carry / Present on the arm). FAILED if no digit touches it for lose_s. Never DONE by itself."""
    name = "slab_hold"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, grip: float = 0.2, grip_thumb: float = 0.15,
                 F_finger: tuple = (0.8, 2.0), F_thumb: tuple = (1.5, 3.5), rate: float = 0.8, lose_s: float = 0.3,
                 log_every: int = 30, fingers=("index", "middle", "ring"), little_follow: bool = True,
                 thumb_vec=(("thumb_cmc_abd", 0.7), ("thumb_cmc_flex", 0.2), ("thumb_mcp_flex", 0.3), ("thumb_ip_flex", 0.6))):
        self.side, self.obj, self.shape = side, obj, shape
        self.thumb_vec = tuple((str(j), float(w)) for j, w in thumb_vec)
        self.grip, self.grip_thumb, self.F_finger, self.F_thumb = grip, grip_thumb, tuple(F_finger), tuple(F_thumb)
        self.rate, self.lose_s, self.log_every, self.fingers, self.little_follow = rate, lose_s, log_every, tuple(fingers), little_follow
        self.claims = (f"{side}_hand",)

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        self.names = hand_actuators(ctx, s)
        self.q = commanded(ctx, self.names)
        self.t0 = ctx.t
        self.lost_since = None
        self.n = 0
        self.F_hist = []

    def _forces(self, ctx: SkillContext) -> dict:
        from .reach import finger_of_link
        out = {f: 0.0 for f in ("thumb",) + LONG + ("palm",)}
        for ln, F in hand_forces(ctx, self.side, self.obj).items():
            f = finger_of_link(self.side, ln)
            if f in out:
                out[f] += F
        return out

    def step(self, ctx: SkillContext) -> Status:
        s, t, dt = self.side, ctx.t, ctx.dt
        Fd = self._forces(ctx)
        lo, hi = self.F_finger
        for f in self.fingers + (("little",) if self.little_follow else ()):
            kc, km = f"{s}_{f}_curl", f"{s}_{f}_mcp_flex"
            F = Fd[f]
            d = self.rate * dt if F < lo else (-0.5 * self.rate * dt if F > hi else 0.0)
            if f == "little" and F < 0.05:
                d = 0.3 * self.rate * dt            # the little finger curls in round the slab, lightly
            self.q[kc] += d
            self.q[km] += 0.33 * d
        tl, th = self.F_thumb
        dthumb = self.rate * dt if Fd["thumb"] < tl else (-0.5 * self.rate * dt if Fd["thumb"] > th else 0.0)
        for j, w in self.thumb_vec:
            self.q[f"{s}_{j}"] += w * dthumb
        self.q = self.shape._clip(self.q)
        write(ctx, self.q)
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)
        tot = sum(Fd.values())
        self.F_hist.append(tot)
        lost = tot < 0.2
        self.lost_since = (t if self.lost_since is None else self.lost_since) if lost else None
        self.n += 1
        if self.n % self.log_every == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", segs={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     total_N=round(tot, 2), tilt=round(ctx.scene.obj(self.obj).tilt_deg, 1))
        if self.lost_since is not None and t - self.lost_since >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost")
            return Status.FAILED
        return Status.RUNNING


class SlabPlace(Skill):
    """Set the held slab down the way it was picked up, reversed: carry it over the spot tilted `tilt_deg` about its
    long axis with the free long edge (the one away from the fingers) lowest, lower until that edge touches the
    support, then roll it flat about that edge (object track: rotation about the contact edge) while the long fingers
    open (they slide out from under), until it lies flat (tilt < flat_deg) and is supported; DONE then (the hand is
    open; SlabRelease withdraws it). Claims the arm and the hand."""
    name = "slab_place"

    def __init__(self, side: str, obj: str, shape: SlabShape, spot_xy, *, yaw_deg: float | None = None,
                 tilt_deg: float = 30.0, clear: float = 0.02, T: float | None = None, down_T: float = 0.8,
                 roll_T: float = 1.0, support_N: float = 0.3, flat_deg: float = 4.0, stiff_arm: float = 0.9,
                 timeout_s: float = 10.0, seek_down_mm_s: float = 10.0, seek_down_max_mm: float = 30.0,
                 open_from: float = 0.3):
        self.side, self.obj, self.shape, self.spot_xy, self.yaw_deg = side, obj, shape, spot_xy, yaw_deg
        self.tilt_deg, self.clear, self.T, self.down_T, self.roll_T = tilt_deg, clear, T, down_T, roll_T
        self.support_N, self.flat_deg, self.stiff_arm, self.timeout_s = support_N, flat_deg, stiff_arm, timeout_s
        self.seek_down_mm_s, self.seek_down_max_mm, self.open_from = seek_down_mm_s, seek_down_max_mm, open_from
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def _free_edge(self, ctx: SkillContext):
        """(sign, R_now): which long side (+y = +1 / -y = -1 of the slab frame) is away from the fingers: the side
        opposite the long fingers' contact centroid."""
        o = ctx.scene.obj(self.obj)
        pts = []
        pre = hand_link(self.side)
        for c in ctx.obs["contacts"]:
            if (c["a"] == self.obj and c["b"].startswith(pre)) or (c["b"] == self.obj and c["a"].startswith(pre)):
                ln = c["b"] if c["a"] == self.obj else c["a"]
                if "Thumb" not in ln:
                    pts.append(np.asarray(c["point"], float))
        if not pts:
            return -1.0
        yl = float(o.to_local(np.mean(pts, axis=0))[1])
        return -1.0 if yl > 0 else 1.0

    def start(self, ctx: SkillContext) -> None:
        from .transport import relax_table_keep_out
        from .reach import keep_outs
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.capture(ctx, self.obj)
        drv.trunk = False
        drv.keep_out = keep_outs(ctx, s, exclude=(self.obj,))
        relax_table_keep_out(drv, -0.001, 0.002)
        drv.q_nom = None
        o = ctx.scene.obj(self.obj)
        d = self.shape.dims
        xy = np.asarray(self.spot_xy(ctx) if callable(self.spot_xy) else self.spot_xy, float)[:2]
        z_s = float(ctx.scene.support_z(xy))
        # goal frame: the slab flat at the spot with the asked heading (default: its heading now), then tilted
        # tilt_deg about its long axis so the free edge is lowest
        R_now = o.R
        x_now = R_now[:, 0].copy()
        x_now[2] = 0.0
        x_now /= max(float(np.linalg.norm(x_now)), 1e-9)
        if self.yaw_deg is not None:
            a = math.radians(self.yaw_deg)
            x_now = np.array([math.cos(a), math.sin(a), 0.0])
        R_flat = np.c_[x_now, np.cross([0, 0, 1.0], x_now), [0, 0, 1.0]]
        self.sgn = self._free_edge(ctx)
        th = math.radians(self.tilt_deg) * (1.0 if self.sgn < 0 else -1.0)
        # rotating about the slab's x by +th lifts its -y edge? (+th about x: +y side goes up) -> free edge (sgn) down
        Rx = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
        R_tilt = R_flat @ Rx
        # pivot: the free bottom edge line, centre at the spot; the slab frame origin placed so that edge is at
        # (xy, z_s + clear)
        e_local = np.array([0.0, self.sgn * d["W"] / 2, 0.0])
        self.edge_local = e_local
        p_edge = np.array([xy[0], xy[1], z_s + self.clear])
        p_tilt = p_edge - R_tilt @ e_local
        self.R_flat, self.R_tilt, self.xy, self.z_s = R_flat, R_tilt, xy, z_s
        dist = float(np.linalg.norm(p_tilt - tr.p_end))
        T = float(self.T) if self.T else max(0.8, M.reach_duration(dist) * 0.9)
        T = max(T, 1.875 * dist / 0.4)
        self.t_over = tr.add(ctx.t, T, p=p_tilt, R=R_tilt, label="slab_place_over")
        p_down = p_tilt - np.array([0.0, 0.0, self.clear + 0.004])
        self.t_down_end = tr.add(self.t_over - 0.2, self.down_T, p=p_down, R=R_tilt, label="slab_place_down")
        self.t_expected_end = self.t_down_end + self.roll_T + 0.6
        self.phase = "down"
        self.t_touch = None
        self.extra_down = 0.0
        self.names = hand_actuators(ctx, s)
        self.q_hold = commanded(ctx, self.names)
        self.q_open = self.shape.at(-0.6)
        self.t0 = ctx.t
        self.flat_since = None
        self.g0 = ctx.cmd.grip.copy()
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="plan", free_edge=self.sgn, T=round(T, 2),
                 spot=[round(float(v), 3) for v in xy])

    def step(self, ctx: SkillContext) -> Status:
        from .transport import support_force_ext
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        Fs = support_force_ext(ctx, self.obj)
        if self.phase == "down":
            write(ctx, self.q_hold)
            if Fs >= self.support_N and t >= self.t_over - 0.2:
                self.phase, self.t_touch = "roll", t
                drv.int_mask_p = np.zeros(3)                  # the support holds the edge: stop chasing position
                drv.int_rot = False
                # roll flat about the touching edge: the object track rotates about the edge line (world)
                p_o, R_o = obj_pose(ctx, self.obj)
                p_e = p_o + R_o @ self.edge_local
                tr = drv.track
                p_end, R_end = tr.p_end, tr.R_end
                dR = self.R_flat @ R_end.T
                p_flat = p_e + dR @ (p_end - p_e)
                p_flat[2] = min(p_flat[2], self.z_s - 0.002)     # press it onto the table a little
                tr.add(t, self.roll_T, p=p_flat, R=self.R_flat, label="slab_roll")
                self.t_roll_end = t + self.roll_T
                self.t_expected_end = self.t_roll_end + 0.4
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch", F=round(Fs, 2), tilt=round(o.tilt_deg, 1))
            elif t > self.t_down_end + 0.2 and self.extra_down < self.seek_down_max_mm * 1e-3:
                d = self.seek_down_mm_s * 1e-3 * ctx.dt
                drv.track.add_delta(t, ctx.dt, dp=np.array([0.0, 0.0, -d]), label="seek_down")
                self.extra_down += d
        if self.phase == "roll":
            u = (t - self.t_touch) / self.roll_T
            w = M.minjerk((u - self.open_from) / max(1.0 - self.open_from, 1e-3))
            write(ctx, blend(self.q_hold, self.q_open, w))
            for c in GRIPS:
                if c.startswith(s + "_"):
                    i = GRIPS.index(c)
                    ctx.cmd.grip[i] = self.g0[i] + w * (min(0.05, self.g0[i]) - self.g0[i])
            flat = o.tilt_deg < self.flat_deg and Fs >= self.support_N
            self.flat_since = (t if self.flat_since is None else self.flat_since) if flat else None
            if u >= 1.0 and self.flat_since is not None and t - self.flat_since >= 0.15:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="placed", tilt=round(o.tilt_deg, 2),
                         xy_err_mm=round(float(np.linalg.norm(o.pos[:2] - self.xy)) * 1e3, 1))
                return Status.DONE
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING


def slab_edge_point(o, d: dict, sgn: float, R=None, p=None) -> np.ndarray:
    """World point of the rounded bottom long edge on the slab's sgn side (+1 = +y, -1 = -y), at mid-length: the
    lowest point of that edge for a slab rolled about its long axis (edge radius d["r"], frame origin at the bottom
    face centre). R / p: a pose to evaluate at (default: the object's pose now)."""
    R = o.R if R is None else np.asarray(R, float)
    p = o.pos if p is None else np.asarray(p, float)
    r = min(float(d["r"]), 0.5 * float(d["H"]), 0.5 * float(d["W"]))
    e_in = np.array([0.0, sgn * (0.5 * float(d["W"]) - r), r])
    return np.asarray(p, float) + R @ e_in - np.array([0.0, 0.0, r])


def _rot_axis(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    from .reach import ex
    return ex(a * ang)


class SlabSetDown(SlabPlace):
    """Opt-in set-down of a held slab (SlabPlace is unchanged). People put a remote / phone down with the
    least re-orientation of the hand: the slab keeps the roll and heading it has in the grip (a turn of at most
    max_turn_deg toward yaw_deg), the long edge that is lowest NOW goes down first (edge="low"; "free" = SlabPlace's
    edge away from the fingers), it is lowered at a blended speed, and touch-down is read from the observations
    (whichever comes first):
      "object": the support carries >= support_N of the slab (contacts of the slab with non-body entities);
      "hand":   a hand link touches the support with >= hand_N (the fingers on the low side reach the table before the
                slab's edge does: tv_remote's lateral pinch, hmtv_r4a);
      "stall":  the descent stopped (|v_z| < stall_v for stall_s) while the arm cannot follow its command (IK residual
                or command-minus-measured >= stall_mm), e.g. a keep-out binds.
    Then it unloads: the slab is rolled flat about the touch-down contacts (pivot="contact"; "edge": the low edge's
    axis put on the support), press_mm into the support, the digits still on their force goals (force_hold) and the
    object integrals on until it lands; the roll stops once it lies flat. hand_touch="ease": after a "hand" touch the
    hand stays and the digits ease to ease_F instead. The hand opens only when the support carries the slab (flat,
    still) or settle_s after the roll (open_mode "relax": each digit eases off along its closing direction while the
    press comes off and the hand rises lift_mm). DONE "placed" / "placed_open" (never a stall); SlabRelease withdraws.
    Limits: tv_remote's lateral pinch flops out at 15-25 deg.
    spot_xy = where the slab's frame origin (bottom-face centre) ends up flat (SlabPlace: where the free edge lands).
    Claims the arm and the hand."""
    name = "slab_set_down"

    def __init__(self, side: str, obj: str, shape: SlabShape, spot_xy, *, yaw_deg: float | None = None,
                 max_turn_deg: float = 10.0, edge: str = "low", tilt_deg: float | None = None, tilt_lo: float = 0.0,
                 tilt_hi: float = 30.0, clear: float = 0.02, T: float | None = None, down_T: float = 0.7,
                 overlap: float = 0.25, press_mm: float = 3.0, support_N: float = 0.3, hand_N: float = 0.5,
                 stall_mm: float = 3.0, stall_v: float = 0.004, stall_s: float = 0.12, seek_mm_s: float = 15.0,
                 seek_max_mm: float = 25.0, roll_T: float = 0.8, open_from: float = 1.0, open_T: float = 0.3,
                 flat_deg: float = 6.0, near_mm: float = 2.0, settle_s: float = 0.6, stiff_arm: float = 0.9,
                 unload_hand_margin: float | None = -0.003, force_hold="auto", pivot: str = "contact",
                 open_mode: str = "relax", relax: float = 0.35, lift_mm: float = 10.0, hand_touch: str = "roll",
                 ease_F=(0.6, 0.3), timeout_s: float = 8.0):
        super().__init__(side, obj, shape, spot_xy, yaw_deg=yaw_deg, clear=clear, T=T, down_T=down_T, roll_T=roll_T,
                         support_N=support_N, flat_deg=flat_deg, stiff_arm=stiff_arm, timeout_s=timeout_s,
                         open_from=open_from)
        self.max_turn_deg, self.edge, self.tilt_req, self.tilt_lo, self.tilt_hi = max_turn_deg, edge, tilt_deg, tilt_lo, tilt_hi
        self.overlap, self.press_mm, self.hand_N = overlap, press_mm, hand_N
        self.stall_mm, self.stall_v, self.stall_s = stall_mm, stall_v, stall_s
        self.seek_mm_s, self.seek_max_mm, self.near_mm, self.settle_s = seek_mm_s, seek_max_mm, near_mm, settle_s
        self.unload_hand_margin, self.open_T = unload_hand_margin, open_T
        # force_hold: SlabForceHold arguments ({} = the grasp's own digit force loops and goals): the digits keep their
        # force goals through the transport, the descent and the roll instead of SlabPlace's fixed finger targets (the
        # pinched remote slid out 4 cm over the table on fixed targets, hmpp_b1 9.65 s). None = fixed targets;
        # "auto" = {} when the grasp left its digit force loops on the blackboard (SlabPinch / SlabForceHold), else None.
        self.force_hold = force_hold
        self.pivot = pivot          # "contact": roll flat about the touch-down contacts; "edge": about the low edge's axis
        # open_mode "relax": the digits ease off along their closing directions by `relax` rad (see _relaxed) while the
        # press is taken off and the hand rises lift_mm; "shape": SlabPlace's SlabShape.at(-0.6)
        self.open_mode, self.relax, self.lift_mm = open_mode, relax, lift_mm
        self.hand_touch, self.ease_F = hand_touch, tuple(ease_F)    # see _touch ("roll" | "ease"); (finger, thumb) N

    def _skip(self, ctx: SkillContext) -> set:
        """The slab and its own parts (a remote's button): contacts with them are not the support."""
        sk = {self.obj}
        for k, c in ((ctx.info.get("constants") or {}).get("objects") or {}).items():
            if c.get("parent") == self.obj:
                sk.add(c.get("entity", k))
        return sk

    def _hand_support_N(self, ctx: SkillContext) -> float:
        skip = self._skip(ctx)
        return float(sum(F for (b, F) in _hand_other(ctx, self.side, skip)))

    def start(self, ctx: SkillContext) -> None:
        from .transport import relax_table_keep_out
        from .reach import keep_outs
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.capture(ctx, self.obj)
        drv.trunk = False
        drv.keep_out = keep_outs(ctx, s, exclude=(self.obj,))
        relax_table_keep_out(drv, -0.001, 0.002)
        drv.q_nom = None
        o = ctx.scene.obj(self.obj)
        d = self.shape.dims
        xy = np.asarray(self.spot_xy(ctx) if callable(self.spot_xy) else self.spot_xy, float)[:2]
        z_s = float(ctx.scene.support_z(xy))
        R_now = o.R
        # heading: the one it has now, turned toward yaw_deg by at most max_turn_deg
        x_now = R_now[:, 0].copy()
        x_now[2] = 0.0
        x_now /= max(float(np.linalg.norm(x_now)), 1e-9)
        a_now = math.atan2(x_now[1], x_now[0])
        a = a_now
        if self.yaw_deg is not None:
            da = (math.radians(self.yaw_deg) - a_now + math.pi) % (2 * math.pi) - math.pi
            lim = math.radians(self.max_turn_deg)
            a = a_now + max(-lim, min(lim, da))
        x_h = np.array([math.cos(a), math.sin(a), 0.0])
        R_flat = np.c_[x_h, np.cross([0, 0, 1.0], x_h), [0, 0, 1.0]]
        # which long edge goes down first, and the roll it is carried at
        if self.edge == "free":
            self.sgn = self._free_edge(ctx)
        else:
            self.sgn = 1.0 if float(R_now[2, 1]) < 0 else -1.0
        roll = math.degrees(math.asin(max(-1.0, min(1.0, abs(float(R_now[2, 1]))))))
        tilt = float(self.tilt_req) if self.tilt_req is not None else float(min(self.tilt_hi, max(self.tilt_lo, roll)))
        self.tilt_deg = tilt
        # the flat goal (frame origin at the spot, on the support), then rolled `tilt` about its sgn edge (on the support)
        p_flat = np.array([xy[0], xy[1], z_s])
        r_e = min(float(d["r"]), 0.5 * float(d["H"]), 0.5 * float(d["W"]))
        c = slab_edge_point(o, d, self.sgn, R=R_flat, p=p_flat) + np.array([0.0, 0.0, r_e])   # the edge's axis
        th = math.radians(tilt) * (1.0 if self.sgn < 0 else -1.0)
        Rw = _rot_axis(x_h, th)                     # +th about x lifts the +y side: the sgn edge stays lowest
        R_tilt = Rw @ R_flat
        p_tilt = c + Rw @ (p_flat - c)              # rolled about the rounded edge's axis: its lowest point stays put
        self.R_flat, self.R_tilt, self.xy, self.z_s = R_flat, R_tilt, xy, z_s
        p_over = p_tilt + np.array([0.0, 0.0, self.clear])
        dist = float(np.linalg.norm(p_over - tr.p_end))
        T = float(self.T) if self.T else max(0.8, M.reach_duration(dist) * 0.9)
        T = max(T, 1.875 * dist / 0.4)
        self.t_over = tr.add(ctx.t, T, p=p_over, R=R_tilt, label="setdown_over")
        self.t_down0 = self.t_over - min(self.overlap, 0.5 * T)
        p_down = p_tilt - np.array([0.0, 0.0, 1e-3 * self.press_mm])
        self.t_down_end = tr.add(self.t_down0, self.down_T, p=p_down, R=R_tilt, label="setdown_down")
        self.t_expected_end = self.t_down_end + self.roll_T + 0.4
        self.phase = "down"
        self.t_touch = None
        self.extra_down = 0.0
        self.stall_since = None
        self.names = hand_actuators(ctx, s)
        self.q_hold = commanded(ctx, self.names)
        self.q_open = self.shape.at(-0.6)
        self.t0 = ctx.t
        self.flat_since = None
        self.t_open = None
        self.hold = None
        fh = self.force_hold
        if isinstance(fh, str):
            fh = {} if ctx.blackboard.get(f"digit_force_{self.obj}") is not None else None
        if fh is not None:
            self.hold = SlabForceHold(s, self.obj, self.shape, **{"lose_s": 1e9, **fh})
            self.hold.start(ctx)
        self.g0 = ctx.cmd.grip.copy()
        turn = math.degrees((a - a_now + math.pi) % (2 * math.pi) - math.pi)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="plan", edge=self.sgn, roll_deg=round(roll, 1),
                 tilt_deg=round(tilt, 1), turn_deg=round(turn, 1), T=round(T, 2),
                 spot=[round(float(v), 3) for v in xy])

    def _support_takes(self, ctx: SkillContext) -> None:
        """The support carries the slab: stop chasing its measured pose (SlabPlace's rule at the touch)."""
        drv = ArmDriver.of(ctx, self.side)
        drv.int_mask_p = np.zeros(3)
        drv.int_rot = False
        self.loaded_t = ctx.t

    def _freeze(self, ctx: SkillContext) -> None:
        """The slab is down: the roll stops where it is (decelerating over 0.16 s), so the hand does not push it along
        the support (hmpp_e1: the thumb swept on and slid the flat remote 2.6 cm)."""
        t = ctx.t
        drv = ArmDriver.of(ctx, self.side)
        p, R = drv.track.at(t)
        v, w = drv.track.vel(t), drv.track.omega(t)
        from .reach import ex
        tr = M.PoseTrack(p, R)
        tr.add(t, 0.16, p=p + 0.08 * v, R=ex(0.08 * w) @ R, label="setdown_stop")
        drv.track = tr
        self.frozen = True

    def _relaxed(self, q: dict) -> dict:
        """The hold posture with every digit eased off the slab along its own closing direction (long fingers: curl and
        MCP flexion; thumb: the DigitForce thumb vector), abduction / opposition unchanged: the digits leave the
        faces they press without sweeping over the slab (SlabShape.at(-0.6) put the index on the remote's top face
        and the thumb at 8.9 N on it, hmpp_e1 11.2 s)."""
        s, out = self.side, dict(q)
        a = float(self.relax)
        for f in LONG:
            for j, k in (("curl", 1.0), ("mcp_flex", 0.4)):
                n = f"{s}_{f}_{j}"
                if n in out:
                    out[n] = out[n] - k * a
        for j, k in (("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)):
            n = f"{s}_{j}"
            if n in out:
                out[n] = out[n] - k * a
        return self.shape._clip(out)

    def _support_points(self, ctx: SkillContext, kind: str):
        """Mean world point of the touch-down contacts: the slab's with the support ("object") or the hand's ("hand")."""
        skip = self._skip(ctx)
        body = set(ctx.info["link_names"])
        pre = hand_link(self.side)
        pts = []
        for c in ctx.obs["contacts"]:
            for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
                if b in body or b in skip or float(c["force"]) <= 0.0:
                    continue
                if (kind == "object" and a in skip) or (kind == "hand" and a.startswith(pre)):
                    pts.append(np.asarray(c["point"], float))
        return np.mean(pts, axis=0) if pts else None

    def _hand_hold(self, ctx: SkillContext) -> None:
        if self.hold is None:
            write(ctx, self.q_hold)
        else:
            self.hold.step(ctx)

    def _gap(self, o) -> float:
        """Height of the slab's lowest point above the support (m), from its pose and dims."""
        d = self.shape.dims
        return min(float(slab_edge_point(o, d, sg)[2]) for sg in (-1.0, 1.0)) - self.z_s

    def _touch(self, ctx: SkillContext, kind: str, Fs: float, Fh: float) -> None:
        from .reach import level
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        o = ctx.scene.obj(self.obj)
        self.phase, self.t_touch, self.touch_kind = "unload", t, kind
        self.loaded_t, self.frozen = None, False
        if kind == "object":
            self._support_takes(ctx)
        else:
            drv.int_mask_p = np.array([1.0, 1.0, 0.0])     # the fingers on the support stop it, not a slip in the hand
        # (hand / stall touch: the slab is still in the air; the object integrals keep its attitude until it lands:
        # without them the remote pitched 5 deg about its front corner and slid 2.6 cm, hmpp_e1)
        if self.unload_hand_margin is not None:
            from .transport import relax_table_keep_out
            # the fingertips under the low edge may press the table a little (pads ~1.7 N/mm) as it rolls flat
            import dataclasses
            drv.keep_out = [dataclasses.replace(k, margin=float(self.unload_hand_margin))
                            if getattr(k, "name", "") == "table_hand" and dataclasses.is_dataclass(k) else k
                            for k in (drv.keep_out or [])]
        # roll flat about where the held system touches the support: the slab's contacts with it ("object"), or the
        # fingertips' ("hand": rolled about them, the slab's low edge comes down past the finger pads, which hang 1 mm
        # below its bottom face when flat but ~6 mm below its low edge at 30 deg), else the lowest long edge's axis
        # put on the support; it ends press_mm into the support
        p_o, R_o = obj_pose(ctx, self.obj)
        sg = 1.0 if float(R_o[2, 1]) < 0 else -1.0
        d = self.shape.dims
        r_e = min(float(d["r"]), 0.5 * float(d["H"]), 0.5 * float(d["W"]))
        c = slab_edge_point(o, d, sg, R=R_o, p=p_o) + np.array([0.0, 0.0, r_e])     # the edge's axis
        c[2] = self.z_s + r_e
        pts = self._support_points(ctx, kind)
        if self.pivot == "contact" and pts is not None:
            c = pts
        self.pivot_at = c
        R_end = level(R_o)
        dR = R_end @ R_o.T
        p_end = c + dR @ (p_o - c)
        p_end[2] = self.z_s - 1e-3 * self.press_mm
        if kind != "object" and self.hand_touch == "ease" and self.hold is not None:
            # "ease": the fingertips reached the support first; the hand stays where it is (pressing a little) and the
            # thumb / fingers ease their force goals, so the slab slides down the finger pads onto its low edge and
            # lies down against them (they stay on its low face), instead of being rolled about the fingertips
            df = self.hold.df
            df.set_goal("thumb", self.ease_F[1])
            for f in self.hold.fingers:
                df.set_goal(f, self.ease_F[0])
            drv.track.add(t, self.roll_T, p=drv.track.p_end - np.array([0.0, 0.0, 1e-3 * self.press_mm]),
                          label="setdown_ease")
        else:
            drv.track.add(t, self.roll_T, p=p_end, R=R_end, label="setdown_roll")
        self.t_expected_end = t + self.roll_T + 0.4
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch", kind=kind, F=round(Fs, 2), F_hand=round(Fh, 2),
                 gap_mm=round(self._gap(o) * 1e3, 1), tilt=round(o.tilt_deg, 1), edge=sg,
                 pivot=[round(float(v), 4) for v in c])

    def step(self, ctx: SkillContext) -> Status:
        from .transport import support_force_ext
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        Fs = support_force_ext(ctx, self.obj)
        if self.phase == "down":
            self._hand_hold(ctx)
            Fh = self._hand_support_N(ctx) if t >= self.t_down0 else 0.0
            # stall: the descent stopped while the arm cannot follow (IK residual, or the command below the slab)
            stalled = False
            if t >= self.t_down0 + 0.2:
                pd, _ = drv.track.at(t)
                e_z = float(pd[2] + drv.off_p[2] - o.pos[2])
                ik_m = float(getattr(drv.ik, "pos_err_m", 0.0) or 0.0)
                slow = abs(float(o.vel[2])) < self.stall_v
                if slow and (ik_m >= 1e-3 * self.stall_mm or e_z <= -1e-3 * self.stall_mm):
                    self.stall_since = t if self.stall_since is None else self.stall_since
                    stalled = t - self.stall_since >= self.stall_s
                else:
                    self.stall_since = None
            if t >= self.t_down0 and Fs >= self.support_N:
                self._touch(ctx, "object", Fs, Fh)
            elif t >= self.t_down0 and Fh >= self.hand_N:
                self._touch(ctx, "hand", Fs, Fh)
            elif stalled:
                self._touch(ctx, "stall", Fs, Fh)
            elif t > self.t_down_end + 0.1:
                if self.extra_down < self.seek_max_mm * 1e-3:
                    dz = min(self.seek_mm_s * 1e-3 * ctx.dt, self.seek_max_mm * 1e-3 - self.extra_down)
                    drv.track.add_delta(t, ctx.dt, dp=np.array([0.0, 0.0, -dz]), label="setdown_seek")
                    self.extra_down += dz
                elif t > self.t_down_end + 0.1 + self.seek_max_mm / max(self.seek_mm_s, 1e-6) + 0.3:
                    self._touch(ctx, "seek_end", Fs, Fh)
        if self.phase == "unload":
            # the hand keeps its hold while it rolls the slab flat (a slab let go on its edge flops and slides out of
            # reach of the "held until set down" reading: hmpp_a2 opened at 35 % of the roll, 13 frames unheld); it
            # opens (from open_from of the roll, default 1.0 = after it) only when the slab is flat, supported and still,
            # or settle_s after the roll in any case
            u = (t - self.t_touch) / self.roll_T
            if self.loaded_t is None and Fs >= self.support_N:
                self._support_takes(ctx)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="landed", tilt=round(o.tilt_deg, 1),
                         F=round(Fs, 2), s=round(t - self.t_touch, 3))
            if (not self.frozen and u < 1.0 and o.tilt_deg < self.flat_deg and Fs >= self.support_N
                    and self.t_open is None):
                self._freeze(ctx)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="down", tilt=round(o.tilt_deg, 1), u=round(u, 2))
            ls = getattr(self, "load_since", None)
            if self.t_open is None and (ls is not None and t - ls >= 0.1 and u >= self.open_from
                                        or t - self.t_touch >= self.roll_T + self.settle_s):
                self.t_open = t
                self.q_hold = commanded(ctx, self.names)
                self.g0 = ctx.cmd.grip.copy()
                # unload the press while the hand opens (the thumb would otherwise push the slab into the table), then
                # lift off: the digits ease first, the rise follows half an opening later
                self.q_rel = self._relaxed(self.q_hold) if self.open_mode == "relax" else self.q_open
                drv.track.add(t, self.open_T, p=drv.track.p_end + np.array([0.0, 0.0, 1e-3 * self.press_mm]),
                              label="setdown_unpress")
                if self.lift_mm:
                    drv.track.add(t + 0.5 * self.open_T, self.open_T,
                                  p=drv.track.p_end + np.array([0.0, 0.0, 1e-3 * self.lift_mm]), label="setdown_lift")
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="open", tilt=round(o.tilt_deg, 1),
                         F=round(Fs, 2), gap_mm=round(self._gap(o) * 1e3, 1))
            if self.t_open is None:
                self._hand_hold(ctx)
            w = 0.0 if self.t_open is None else M.minjerk((t - self.t_open) / max(self.open_T, 1e-3))
            if self.t_open is not None:
                write(ctx, blend(self.q_hold, self.q_rel, w))
            for c in (GRIPS if self.t_open is not None or self.hold is None else ()):
                if c.startswith(s + "_"):
                    i = GRIPS.index(c)
                    ctx.cmd.grip[i] = self.g0[i] + w * (min(0.05, self.g0[i]) - self.g0[i])
            gap = self._gap(o)
            # the hand opens only once the support carries the slab (flat, loaded, still); placed also counts a hair gap
            loaded = o.tilt_deg < self.flat_deg and Fs >= self.support_N
            flat = o.tilt_deg < self.flat_deg and (Fs >= self.support_N or gap <= 1e-3 * self.near_mm)
            still = float(np.linalg.norm(o.vel[:3])) < 0.02
            self.load_since = (t if getattr(self, "load_since", None) is None else self.load_since) if (loaded and still) else None
            self.flat_since = (t if self.flat_since is None else self.flat_since) if (flat and still) else None
            if (u >= 1.0 and self.flat_since is not None and t - self.flat_since >= 0.15 and self.t_open is not None
                    and t - self.t_open >= self.open_T):
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="placed", kind=self.touch_kind,
                         tilt=round(o.tilt_deg, 2), gap_mm=round(gap * 1e3, 1),
                         xy_err_mm=round(float(np.linalg.norm(o.pos[:2] - self.xy)) * 1e3, 1))
                return Status.DONE
            if t - self.t_touch >= self.roll_T + self.settle_s + self.open_T:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="placed_open", kind=self.touch_kind,
                         tilt=round(o.tilt_deg, 2), gap_mm=round(gap * 1e3, 1), F=round(Fs, 2),
                         xy_err_mm=round(float(np.linalg.norm(o.pos[:2] - self.xy)) * 1e3, 1))
                return Status.DONE
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING


def _hand_other(ctx: SkillContext, side: str, skip: set) -> list:
    """[(entity, N)] contacts of the side's hand links with non-body entities not in `skip` (the support under a held
    object, when the fingers reach it first)."""
    pre = hand_link(side)
    body = set(ctx.info["link_names"])
    out = []
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b not in body and b not in skip:
                out.append((b, float(c["force"])))
    return out


class SlabRelease(Skill):
    """Open the hand fully (thumb lifted off the top face) and withdraw up and back toward the body, once no digit
    touches the slab (or after T + 0.5 s). DONE when withdrawn and free for 0.2 s."""
    name = "slab_release"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, T: float = 0.4, up: float = 0.06, back: float = 0.05,
                 back_T: float = 0.7, timeout_s: float = 4.0):
        self.side, self.obj, self.shape, self.T, self.up, self.back, self.back_T = side, obj, shape, T, up, back, back_T
        self.timeout_s = timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        self.names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.names)
        self.q1 = self.shape.at(-1.0)
        self.t0 = ctx.t
        self.free_since = None
        self.t_back = None

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        u = min(1.0, (t - self.t0) / self.T)
        write(ctx, blend(self.q0, self.q1, M.minjerk(u)))
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, 0.05)
        touching = bool(hand_forces(ctx, s, self.obj))
        self.free_since = None if touching else (t if self.free_since is None else self.free_since)
        if self.t_back is None and ((self.free_since is not None and t - self.free_since > 0.1 and u >= 0.5)
                                    or t - self.t0 > self.T + 0.5):
            tr = drv.track
            p0 = tr.p_end
            self.t_back = tr.add(t, self.back_T, p=p0 + np.array([0.0, -self.back, self.up]), label="slab_back")
            self.t_expected_end = self.t_back
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        if self.t_back is not None and t >= self.t_back and self.free_since is not None and t - self.free_since >= 0.2:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="released")
            return Status.DONE
        return Status.RUNNING


# ---- edge strategy: slide the slab to the table edge, then fingers under the overhang ----------------
def table_edge(ctx: SkillContext, p, toward) -> tuple[np.ndarray, np.ndarray]:
    """(a point on, the outward horizontal normal of) the table polygon edge nearest to `p` among the edges whose
    outward normal faces `toward` (e.g. the shoulder); falls back to the nearest edge."""
    poly = np.asarray(getattr(ctx.scene, "table_poly", []), float)
    p = np.asarray(p, float)[:2]
    tw = np.asarray(toward, float)[:2]
    if len(poly) < 3:
        return np.array([p[0], 0.0]), np.array([0.0, -1.0])
    c = poly.mean(axis=0)
    best, best_any = None, None
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = np.array([e[1], -e[0]]) / max(float(np.linalg.norm(e)), 1e-9)
        if float(n @ (c - a)) > 0:
            n = -n                                    # outward
        u = float(np.clip((p - a) @ e / max(float(e @ e), 1e-12), 0.0, 1.0))
        q = a + u * e
        d = float(np.linalg.norm(p - q))
        if best_any is None or d < best_any[0]:
            best_any = (d, q, n)
        if float(n @ (tw - q)) > 0 and (best is None or d < best[0]):
            best = (d, q, n)
    d, q, n = best if best is not None else best_any
    return q, n


def edge_overhang(ctx: SkillContext, shape: "SlabShape", obj: str, edge_p, edge_n, x_local: float | None = None) -> float:
    """How far (m) the slab's near side (design frame +y, at x_local along it; default the shape's thumb_x) sticks out
    past the table edge along its outward normal."""
    o = ctx.scene.obj(obj)
    Rw = o.R @ shape.flip(o)
    xl = shape.thumb_x if x_local is None else float(x_local)
    pt = np.asarray(o.pos, float) + Rw @ np.array([xl, shape.dims["W"] / 2, 0.0])
    return float((pt[:2] - np.asarray(edge_p, float)[:2]) @ np.asarray(edge_n, float)[:2])


class SlabSlide(SlabPinch):
    """Slide a slab lying flat to the nearest table edge (the declared first half of the edge
    strategy): SlabPinch's guarded seek puts the fingertips on the table beside the far side face (the reach used the
    lateral pinch shape); then, instead of closing, each long finger presses F_push on the far face and the hand moves
    horizontally along the edge's outward normal until the slab's near side (at the shape's thumb_x) overhangs the edge
    by `overhang`. The no-push abort (slide_fail_m) applies until the touch; the slide itself is the declared push.
    DONE at the overhang; FAILED if the slab tips over tilt_fail_deg or stops following."""
    name = "slab_slide"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, overhang: float = 0.018, slide_mm_s: float = 90.0,
                 F_push: float = 1.0, slide_max: float = 0.35, toward=None, tilt_fail_deg: float = 20.0,
                 extra: float = 0.012, **kw):
        kw.setdefault("thumb_seek_cap", True)
        kw.setdefault("slide_fail_m", 0.015)
        super().__init__(side, obj, shape, **kw)
        self.overhang, self.slide_mm_s, self.F_push, self.slide_max = overhang, slide_mm_s, F_push, slide_max
        self.toward, self.tilt_fail_deg, self.extra = toward, tilt_fail_deg, extra

    def _to_close(self, ctx, Fd, Ftab, drv, thumb_extra: bool = True):
        s, t = self.side, ctx.t
        for f in self.fingers:
            self.df.set_goal(f, self.F_push)
        self.df.set_goal("thumb", None)
        o = ctx.scene.obj(self.obj)
        toward = self.toward if self.toward is not None else getattr(self.shape, "shoulder", o.pos)
        self.edge_p, self.edge_n = table_edge(ctx, o.pos, toward)
        ov = edge_overhang(ctx, self.shape, self.obj, self.edge_p, self.edge_n)
        dist = float(np.clip(self.overhang - ov + self.extra, 0.0, self.slide_max))
        T = max(0.6, 1.875 * dist / max(self.slide_mm_s * 1e-3, 1e-3))
        n3 = np.array([self.edge_n[0], self.edge_n[1], 0.0])
        self.t_slide_end = drv.track.add_delta(t, T, dp=n3 * dist, label="slide")
        self.slide_fail_m = 1e9                       # the declared slide
        self.xy_slide0 = np.asarray(o.pos[:2], float).copy()
        self.phase, self.t_phase = "slide", t
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="slide", dist_mm=round(dist * 1e3, 1), T=round(T, 2),
                 overhang_mm=round(ov * 1e3, 1), edge=[round(float(v), 3) for v in self.edge_p], n=[round(float(v), 3) for v in self.edge_n])

    def _close_step(self, ctx, Fd, Ftab, drv, o, moved):
        s, t, dt = self.side, ctx.t, ctx.dt
        self._ret = None
        self.q = self.df.targets(ctx, Fd, self.q)
        write(ctx, self.shape._clip(self.q))
        lo, hi = self.table_N
        if Ftab > hi:
            drv.seek -= 5e-3 * dt
        elif Ftab < lo:
            drv.seek = min(self.seek_max + 0.02, drv.seek + 3e-3 * dt)
        ov = edge_overhang(ctx, self.shape, self.obj, self.edge_p, self.edge_n)
        if int(ctx.obs.get("frame", 0)) % 12 == 0:
            ctx.mark(skill=self.name, side=s, event="trace", ov_mm=round(ov * 1e3, 1), F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                     tilt=round(o.tilt_deg, 1), tab=round(Ftab, 2))
        if o.tilt_deg > self.tilt_fail_deg:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="slide_tipped", tilt=round(o.tilt_deg, 1), ov_mm=round(ov * 1e3, 1))
            self._ret = Status.FAILED
            return
        if ov >= self.overhang:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="slid", ov_mm=round(ov * 1e3, 1),
                     moved_mm=round(float(np.linalg.norm(o.pos[:2] - self.xy_slide0)) * 1e3, 1), tilt=round(o.tilt_deg, 1))
            drv.update(ctx)
            self._ret = Status.DONE
            return
        if t > self.t_slide_end + 1.0:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="slide_short", ov_mm=round(ov * 1e3, 1))
            self._ret = Status.FAILED


class EdgeGrasp(Skill):
    """Take a slab that overhangs a table edge (the second half of the edge strategy): the hand
    leaves the slab upward, goes over to `out` m outside the near edge (the shape: SlabShape mode "edge", fingers
    curled under, thumb over the top, palm facing the near side face), comes down there (the fingertips pass outside
    the near face, below the table top beyond the table edge), moves in under the overhang, then closes: the long
    fingers press up on the bottom face to F_finger (per-digit force loops), the thumb anvil presses thumb_press rad
    down onto the top face. DONE when the thumb touches above thumb_z_frac x H and >= 2 fingers below finger_z_frac x H
    (each >= contact_N) for hold_s; FAILED if the slab moves > push_max_m before that (no pushing around) or times out.
    Claims the arm and the hand."""
    name = "edge_grasp"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, out: float = 0.04, up: float = 0.06, T_up: float = 0.5,
                 T_over: float = 0.9, T_down: float = 0.6, T_in: float = 0.6, F_finger: float = 1.0,
                 thumb_press: float = 0.04, close_max_s: float = 2.0, hold_s: float = 0.2, thumb_z_frac: float = 0.6,
                 finger_z_frac: float = 0.35, push_max_m: float = 0.015, contact_N: float = 0.3, grip: float = 0.3,
                 grip_thumb: float = 0.3, stiff_arm: float = 1.0, k_i: float = 0.5, max_rate: float = 0.8,
                 fingers=("index", "middle", "ring"), hand_margin: float = 0.002,
                 thumb_vec=(("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)),
                 T_open: float = 0.35):
        self.side, self.obj, self.shape = side, obj, shape
        self.out, self.up, self.T_up, self.T_over, self.T_down, self.T_in = out, up, T_up, T_over, T_down, T_in
        self.T_open = T_open
        self.F_finger, self.thumb_press, self.close_max_s, self.hold_s = F_finger, thumb_press, close_max_s, hold_s
        self.thumb_z_frac, self.finger_z_frac, self.push_max_m, self.contact_N = thumb_z_frac, finger_z_frac, push_max_m, contact_N
        self.grip, self.grip_thumb, self.stiff_arm, self.k_i, self.max_rate = grip, grip_thumb, stiff_arm, k_i, max_rate
        self.fingers, self.hand_margin = tuple(fingers), hand_margin
        self.thumb_vec = tuple(tuple(x) for x in thumb_vec)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        import dataclasses
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx, rebase=True)
        ko = []
        for k in (drv.keep_out or []):          # the fingers may pass below the table top beyond its edge
            if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
                ko.append(dataclasses.replace(k, links=("forearm",)))
                ko.append(dataclasses.replace(k, links=("hand",), margin=float(self.hand_margin), name="table_hand"))
            else:
                ko.append(k)
        drv.keep_out = ko
        o = ctx.scene.obj(self.obj)
        G = self.shape.wrist_for(o)
        Rw = o.R @ self.shape.flip(o)
        d_out = Rw @ np.array([0.0, self.out, 0.0])
        d_out[2] = 0.0
        p0 = np.asarray(tr.at(t)[0], float)
        w1 = p0 + np.array([0.0, 0.0, self.up])
        w3 = np.asarray(G.p, float) + d_out
        w2 = w3 + np.array([0.0, 0.0, max(self.up, float(p0[2] + self.up - w3[2]))])
        t = t + self.T_open                          # the hand opens in place first (it held the slab for the slide)
        t1 = tr.add(t, self.T_up, p=w1, label="edge_up")
        t2 = tr.add(t1 - 0.15, self.T_over, p=w2, R=G.R, label="edge_over")
        t3 = tr.add(t2 - 0.1, self.T_down, p=w3, label="edge_down")
        t4 = tr.add(t3, self.T_in, p=np.asarray(G.p, float), label="edge_in")
        self.t_marks = (t, t1, t2, t3, t4)
        self.t_open0 = t - self.T_open
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.q_open = self.shape.at(-1.0)
        self.q_pre = self.shape.at(0.0)
        self.q = dict(self.q_pre)
        self.df = DigitForce(ctx, s, thumb_vec=self.thumb_vec, k_i=self.k_i)
        self.df.max_rate = self.max_rate
        self.phase, self.t_phase = "move", t
        self.ok_since = None
        self.xy0 = None
        self.t_expected_end = t4 + 1.0
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="plan", T=round(t4 - t, 2),
                 out=[round(float(v), 3) for v in w3], grasp=[round(float(v), 3) for v in G.p])

    def step(self, ctx: SkillContext) -> Status:
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        Fd = digit_forces(ctx, s, self.obj)
        t0, t1, t2, t3, t4 = self.t_marks
        if self.phase == "move":
            if t < t0:                                  # open in place (the fingers leave the far face)
                u = M.minjerk((t - self.t_open0) / max(self.T_open, 1e-3))
                q = blend(self.q_from, self.q_open, u)
            elif t < t1:                                # leaving upward, still open
                q = dict(self.q_open)
            else:                                       # the edge shape while going over, down and in (an open hand
                u = M.minjerk((t - t1) / max(t2 - t1, 1e-3))      # reaches further and came down on the slab: F_edge2)
                q = blend(self.q_open, self.q_pre, u)
            write(ctx, self.shape._clip(q))
            if t >= t3 and self.xy0 is None:
                self.xy0 = np.asarray(o.pos[:2], float).copy()
            if t >= t4:
                self.q = commanded(ctx, self.names)
                self.df.init_from(ctx, self.q)
                for f in self.fingers:
                    self.df.set_goal(f, self.F_finger)
                self.df.set_goal("thumb", None)
                for j, w in self.thumb_vec:
                    self.q[f"{s}_{j}"] += w * self.thumb_press
                self.phase, self.t_phase = "close", t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="in", F={k: round(v, 2) for k, v in Fd.items() if v > 0})
        else:
            self.q = self.df.targets(ctx, Fd, self.q)
            write(ctx, self.shape._clip(self.q))
            loc = digit_contacts_local(ctx, s, self.obj)
            H = self.shape.dims["H"]
            cN = self.contact_N
            th_ok = any(p[2] >= self.thumb_z_frac * H and F >= cN for p, F in loc.get("thumb", []))
            n_low = sum(1 for f in self.fingers if any(p[2] <= self.finger_z_frac * H and F >= cN for p, F in loc.get(f, [])))
            ok = th_ok and n_low >= 2
            self.ok_since = (t if self.ok_since is None else self.ok_since) if ok else None
            if int(ctx.obs.get("frame", 0)) % 6 == 0:
                ctx.mark(skill=self.name, side=s, event="trace", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                         z_mm={f: [round(1e3 * float(p[2]), 1) for p, F_ in v] for f, v in loc.items()}, tilt=round(o.tilt_deg, 1))
            if self.ok_since is not None and t - self.ok_since >= self.hold_s:
                p_h, R_h = link_pose(ctx, hand_link(s))
                p_o, R_o = obj_pose(ctx, self.obj)
                ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
                ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[s].measured(ctx.obs)
                ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
                ctx.blackboard[f"digit_force_{self.obj}"] = self.df
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                         tilt=round(o.tilt_deg, 1))
                drv.update(ctx)
                return Status.DONE
            if t - self.t_phase > self.close_max_s:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                         z_mm={f: [round(1e3 * float(p[2]), 1) for p, F_ in v] for f, v in loc.items()})
                return Status.FAILED
        if self.xy0 is not None:
            mv = float(np.linalg.norm(o.pos[:2] - self.xy0))
            if mv > self.push_max_m:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="slab_lost", moved_mm=round(mv * 1e3, 1), tilt=round(o.tilt_deg, 1))
                return Status.FAILED
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING


class SlabCaliper(Skill):
    """The two-sided caliper closure of a slab lying flat (opt-in, flat family closure="caliper"), the
    fix for the lateral pinch's one-sided close (the thumb landed first on the near top edge and
    pressed 3-4 N while every finger stayed under 0.05 N, and light slabs slid 16-27 mm into the no-push abort).
    Shape: SlabShape(mode="caliper"): the thumb pad beside the near SIDE face, the finger pads beside the far one, all
    at one height, each caliper_gap outside its face.
    seek     down from the reach by seek_depth (the reach's `up`) to the design height; it stops early when the
             fingertips touch the table (>= 0.5 N) or any digit lands on the slab (>= top_N: logged "landed");
    approach the thumb pad moves along the near face's normal (ThumbIK line on the private model) and the long fingers
             close (curl + MCP) at matched speeds; a digit stops where it touches (>= touch_N), the others go on;
    close    equal and opposite force goals that ramp together (minimum jerk over ramp_T): each finger to F_finger, the
             thumb to F_thumb (default: the fingers' sum); per-digit force loops (DigitForce, the thumb on its line);
             the arm is compliant ACROSS the slab: the wrist shifts along the opposition axis by k_arm m per N s of
             (thumb force - the fingers' sum), so neither side pushes the slab over the table;
    DONE     the thumb in contact on the near half and >= 2 fingers on the far half, each >= contact_N, the ramp
             finished, for hold_s; then (unload) the seek wound back until the hand no longer presses down. The grasp
             facts and the DigitForce (with the thumb line) go to the blackboard as SlabPinch leaves them.
    FAILED   the slab moved > slide_fail_m from slide_xy0 (no pushing around) or tilted > 30 deg before the grip, or
             no grip close_max_s after the approach began."""
    name = "slab_caliper"

    def __init__(self, side: str, obj: str, shape: SlabShape, *, seek_depth: float = 0.015, seek_extra: float = 0.004,
                 seek_mm_s: float = 20.0, F_finger: float = 0.7, F_thumb: float | None = None, ramp_T: float = 1.0,
                 k_i: float = 0.6, max_rate: float = 0.8, k_line: float = 0.004, k_arm: float = 0.015,
                 arm_max: float = 0.02, v_line: float = 0.03, v_finger: float = 0.6, touch_N: float = 0.1,
                 approach_max_s: float = 1.2, table_margin: float = 0.003, table_N_max: float = 2.0,
                 close_max_s: float = 2.5, hold_s: float = 0.2, slide_fail_m: float = 0.015, slide_xy0=None,
                 contact_N: float = 0.25, fingers=("index", "middle", "ring"), top_N: float = 0.4,
                 grip: float = 0.3, grip_thumb: float = 0.3, stiff_arm: float = 1.0, unload: bool = True,
                 unload_mm_s: float = 40.0, unload_tol: float = 0.002, unload_max_s: float = 0.5,
                 unload_rise: float = 0.003, line_depths=(-0.004, 0.0, 0.004, 0.008, 0.012, 0.016, 0.020, 0.024),
                 mcp_frac: float = 0.6, timeout_s: float = 8.0, line_rate: float = 0.02, thumb_mode: str = "vec",
                 v_thumb: float = 0.6, done_u: float = 0.7, thumb_hold: str = "force", anvil_press: float = 0.0):
        self.side, self.obj, self.shape = side, obj, shape
        self.line_rate = float(line_rate)        # m/s cap on the thumb line's force-loop depth change
        # thumb_mode "vec" (default): the thumb closes along DigitForce's joint vector (flexion) and its force loop acts
        # there; "line": along a ThumbIK pressing line (the pad moved along the pressed face's normal); the line along
        # the diag edge normal missed by 37-41 mm on the remote and the thumb never closed
        self.thumb_mode, self.v_thumb = str(thumb_mode), float(v_thumb)
        self.done_u = float(done_u)          # the ramp fraction from which an opposed grip counts for DONE (the hold finishes it)
        # thumb_hold (opt-in): "force" (default) keeps the thumb's force loop through the unload and the hold; "anvil"
        # freezes the thumb's command once grasped (pressing anvil_press rad further along its vector), so the fingers'
        # loops squeeze against a fixed thumb as in SlabPinch. With every digit on a loop around its MEASURED posture the
        # free slab chattered at ~20 Hz once the table let go (thumb 0.7 <-> 3 N frame to frame) and slid
        # out; the anvil anchors the grip
        self.thumb_hold, self.anvil_press = str(thumb_hold), float(anvil_press)
        self.seek_depth, self.seek_extra, self.seek_mm_s = float(seek_depth), float(seek_extra), float(seek_mm_s)
        self.F_finger, self.F_thumb, self.ramp_T = float(F_finger), F_thumb, float(ramp_T)
        self.k_i, self.max_rate, self.k_line, self.k_arm, self.arm_max = k_i, max_rate, k_line, k_arm, arm_max
        self.v_line, self.v_finger, self.touch_N, self.approach_max_s = v_line, v_finger, touch_N, approach_max_s
        self.table_margin, self.table_N_max, self.close_max_s, self.hold_s = table_margin, table_N_max, close_max_s, hold_s
        self.slide_fail_m, self.slide_xy0, self.contact_N = slide_fail_m, slide_xy0, float(contact_N)
        self.fingers = tuple(fingers)
        self.top_N, self.grip, self.grip_thumb, self.stiff_arm = top_N, grip, grip_thumb, stiff_arm
        self.unload, self.unload_mm_s, self.unload_tol, self.unload_max_s = unload, unload_mm_s, unload_tol, unload_max_s
        self.unload_rise, self.line_depths, self.mcp_frac = unload_rise, tuple(line_depths), mcp_frac
        self.timeout_s = timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def _F_thumb(self) -> float:
        return float(self.F_thumb) if self.F_thumb is not None else self.F_finger * len(self.fingers)

    def start(self, ctx: SkillContext) -> None:
        import dataclasses
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        drv.seek_dir = np.array([0.0, 0.0, -1.0])
        ko = []
        for k in (drv.keep_out or []):          # fingers free to touch the table, the palm keeps table_margin
            if getattr(k, "name", "") == "table" and dataclasses.is_dataclass(k):
                ko.append(dataclasses.replace(k, links=("forearm",)))
                ko.append(dataclasses.replace(k, links=("hand",), margin=float(self.table_margin), name="table_hand"))
            else:
                ko.append(k)
        drv.keep_out = ko
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.q = dict(self.shape.at(0.0))
        self.df = DigitForce(ctx, s, thumb_vec=(("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)),
                             k_i=self.k_i, mcp_frac=self.mcp_frac)
        self.df.max_rate = self.max_rate
        self.df.k_i_line = self.k_line
        self.df.line_exact, self.df.line_rate = True, self.line_rate
        o = ctx.scene.obj(self.obj)
        Rd = o.R @ self.shape.flip(o)            # the design frame (near side +y) in the world
        a = Rd[:, 1].copy()
        a[2] = 0.0
        self.axis = a / max(float(np.linalg.norm(a)), 1e-9)      # opposition axis, toward the near side (thumb)
        # the thumb's pressing direction: the near side face's normal (a "caliper" shape), or the near top edge's
        # normal at the design's thumb_angle (a "diag" shape: the pad comes onto the rounded edge, the diagonal opposition)
        if self.shape.mode == "diag":
            ang = math.radians(self.shape.thumb_angle)
            self.n_thumb = Rd @ np.array([0.0, math.cos(ang), math.sin(ang)])
        else:
            self.n_thumb = self.axis.copy()
        self.xy0 = (np.asarray(self.slide_xy0, float)[:2].copy() if self.slide_xy0 is not None
                    else np.asarray(o.pos[:2], float).copy())
        self.t0 = self.t_phase = ctx.t
        self.phase, self.ok_since, self.y_off, self.landed = "seek", None, 0.0, False
        self.t_expected_end = max(tr.t_end, ctx.t) + 2.0
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.grip_thumb if c.endswith("_thumb") else self.grip)

    def _mark(self, ctx, event, **kw):
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event=event, **kw)

    def _opposed(self, ctx) -> tuple:
        """(thumb on the near half >= contact_N, number of fingers on the far half >= contact_N) from the measured
        contacts in the design frame."""
        o = ctx.scene.obj(self.obj)
        F = self.shape.flip(o)
        loc = digit_contacts_local(ctx, self.side, self.obj)
        cN = self.contact_N
        th = any((F.T @ np.asarray(p))[1] > 0.0 and Fc >= cN for p, Fc in loc.get("thumb", []))
        n = sum(1 for f in self.fingers if any((F.T @ np.asarray(p))[1] < 0.0 and Fc >= cN for p, Fc in loc.get(f, [])))
        return th, n, loc

    def step(self, ctx: SkillContext) -> Status:
        s, t, dt = self.side, ctx.t, ctx.dt
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        o = ctx.scene.obj(self.obj)
        moved = float(np.linalg.norm(o.pos[:2] - self.xy0))
        if self.phase != "unload" and (moved > self.slide_fail_m or o.tilt_deg > 30.0):
            self._mark(ctx, "slab_lost", tilt=round(o.tilt_deg, 1), moved_mm=round(moved * 1e3, 1), phase=self.phase)
            return Status.FAILED
        if t - self.t0 > self.timeout_s:
            self._mark(ctx, "timeout", phase=self.phase)
            return Status.FAILED
        Fd = digit_forces(ctx, s, self.obj)
        Ftab = _table_force(ctx, s)
        Fdig = sum(Fd[f] for f in ("thumb",) + LONG)
        if self.phase == "seek":
            drv.homing = Fdig < 0.1 and Ftab < 0.3
            write(ctx, blend(self.q_from, self.q, M.minjerk((t - self.t0) / 0.25)))
            track_done = t >= drv.track.t_end - 0.05
            if track_done:
                drv.seek = min(self.seek_depth + self.seek_extra, drv.seek + self.seek_mm_s * 1e-3 * dt)
            landed = Fdig >= self.top_N
            if landed or Ftab >= 0.5 or (track_done and drv.seek >= self.seek_depth - 1e-6):
                self.landed = bool(landed)
                drv.homing = False
                self.q = dict(commanded(ctx, self.names))
                self.q0 = dict(self.q)
                err = (self.df.thumb_line(ctx, self.q, self.obj, depths=self.line_depths, n_world=self.n_thumb)
                       if self.thumb_mode == "line" else 0.0)
                self.depth, self.off_f = 0.0, {f: 0.0 for f in self.fingers}
                self.touched = {f: False for f in ("thumb",) + self.fingers}
                self.phase, self.t_phase = "approach", t
                self._mark(ctx, "touch" if not landed else "landed", table_N=round(Ftab, 2),
                           seek_mm=round(drv.seek * 1e3, 1), F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                           line_err_mm=round(err * 1e3, 1))
        elif self.phase == "approach":
            for f in ("thumb",) + self.fingers:
                self.touched[f] = self.touched[f] or Fd.get(f, 0.0) >= self.touch_N
            q = dict(self.q0)
            if self.thumb_mode == "line":
                ds, sols, names = self.df.line
                if not self.touched["thumb"]:
                    self.depth = min(float(ds[-1]), self.depth + self.v_line * dt)
                for i, n in enumerate(names):
                    q[n] = float(np.interp(self.depth, ds, sols[:, i]))
            else:                                 # the thumb flexes along its joint vector (DigitForce.thumb_vec)
                if not self.touched["thumb"]:
                    self.depth = min(self.df.off_hi, self.depth + self.v_thumb * dt)
                for j, w in self.df.thumb_vec:
                    q[f"{s}_{j}"] = self.q0[f"{s}_{j}"] + w * self.depth
            for f in self.fingers:
                if not self.touched[f]:
                    self.off_f[f] = min(self.df.off_hi, self.off_f[f] + self.v_finger * dt)
            for f in self.fingers:
                q[f"{s}_{f}_curl"] = self.q0[f"{s}_{f}_curl"] + self.off_f[f]
                q[f"{s}_{f}_mcp_flex"] = self.q0[f"{s}_{f}_mcp_flex"] + self.mcp_frac * self.off_f[f]
            self.q = q
            write(ctx, self.shape._clip(self.q))
            n_t = sum(1 for f in self.fingers if self.touched[f])
            if (self.touched["thumb"] and n_t >= 2) or t - self.t_phase > self.approach_max_s:
                self.df.init_from(ctx, self.q)
                if self.thumb_mode == "line":
                    self.df.off["thumb"] = self.depth
                self.phase, self.t_phase = "close", t
                self._mark(ctx, "closing", F={k: round(v, 2) for k, v in Fd.items() if v > 0},
                           depth_mm=round(self.depth * 1e3, 1), fingers_touched=n_t,
                           thumb_touched=bool(self.touched["thumb"]), moved_mm=round(moved * 1e3, 1))
        elif self.phase == "close":
            u = M.minjerk(min(1.0, (t - self.t_phase) / self.ramp_T))
            for f in self.fingers:
                self.df.set_goal(f, self.F_finger * u)
            self.df.set_goal("thumb", self._F_thumb() * u)
            self.q = self.df.targets(ctx, Fd, self.q)
            write(ctx, self.shape._clip(self.q))
            imb = Fd["thumb"] - sum(Fd[f] for f in self.fingers)
            self.y_off = float(np.clip(self.y_off + self.k_arm * imb * dt, -self.arm_max, self.arm_max))
            drv.press = self.y_off * self.axis
            if Ftab > self.table_N_max:
                drv.seek -= 5e-3 * dt
            th, n_f, loc = self._opposed(ctx)
            ok = th and n_f >= 2 and u >= self.done_u
            self.ok_since = (t if self.ok_since is None else self.ok_since) if ok else None
            if int(ctx.obs.get("frame", 0)) % 6 == 0:
                self._mark(ctx, "trace", F={k: round(v, 2) for k, v in Fd.items() if v > 0}, u=round(u, 2),
                           y_off_mm=round(self.y_off * 1e3, 1), tab=round(Ftab, 2), moved_mm=round(moved * 1e3, 1))
            if self.ok_since is not None and t - self.ok_since >= self.hold_s:
                self._grasped(ctx, Fd, o, moved)
                if not self.unload:
                    drv.update(ctx)
                    return Status.DONE
                self.phase, self.t_phase, self.z_unload = "unload", t, float(o.pos[2])
            elif t - self.t_phase > self.close_max_s:
                self._mark(ctx, "no_grasp", F={k: round(v, 2) for k, v in Fd.items() if v > 0}, thumb_ok=bool(th),
                           fingers_ok=n_f)
                return Status.FAILED
        elif self.phase == "unload":
            self.q = self.df.targets(ctx, Fd, self.q)
            write(ctx, self.shape._clip(self.q))
            pm, _ = link_pose(ctx, hand_link(s))
            pc = drv.wrist_cmd[0] if drv.wrist_cmd is not None else pm
            gap = float(pm[2] - pc[2])
            risen = float(o.pos[2]) - self.z_unload
            if gap > self.unload_tol and risen < self.unload_rise and t - self.t_phase < self.unload_max_s:
                drv.seek = max(drv.seek - self.unload_mm_s * 1e-3 * dt, -0.02)
            else:
                self._mark(ctx, "unloaded", gap_mm=round(gap * 1e3, 1), risen_mm=round(risen * 1e3, 1),
                           seek_mm=round(drv.seek * 1e3, 1), table_N=round(Ftab, 2), s=round(t - self.t_phase, 2))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)
        return Status.RUNNING

    def _grasped(self, ctx, Fd, o, moved) -> None:
        s = self.side
        p_h, R_h = link_pose(ctx, hand_link(s))
        p_o, R_o = obj_pose(ctx, self.obj)
        ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
        ctx.blackboard[f"q_contact_{self.obj}"] = ctx.hands[s].measured(ctx.obs)
        ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
        ctx.blackboard[f"digit_force_{self.obj}"] = self.df
        if self.thumb_hold == "anvil":
            self.df.set_goal("thumb", None)
            for j, w in self.df.thumb_vec:
                k = f"{s}_{j}"
                if k in self.q:
                    self.q[k] += w * self.anvil_press
            write(ctx, self.shape._clip(self.q))
        self._mark(ctx, "grasped", F={k: round(v, 2) for k, v in Fd.items() if v > 0}, tilt=round(o.tilt_deg, 1),
                   moved_mm=round(moved * 1e3, 1), y_off_mm=round(self.y_off * 1e3, 1), landed=self.landed)
