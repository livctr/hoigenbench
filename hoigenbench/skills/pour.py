"""Pour from a held container into a target, closed-loop on the fill level.

    Pour(side, src="bottle", dst="cup", fill=0.75, mouth_offset=(0.01, 0.04), tilt_max_deg=120)

The SOURCE object's frame is controlled (the pivot is its mouth, not the wrist): the grasp transform, captured from
the commanded wrist at start, maps the object pose to the wrist pose each tick (kin.solve, trunk allowed, `ik_kw`
forwarded). theta is the tilt from VERTICAL (a source hanging tilted in the hand is brought upright during the
approach). Phases, one blended object-frame trajectory (no stop between them):
1. carry the mouth over, then down to `mouth_offset` (m inward from the far rim edge toward the source side, m above
   the rim), tilting during the carry to no more than theta_first - carry_tilt_margin_deg; theta_first, the tilt at
   which the free surface reaches the mouth lip, comes from the source's interior profile and particle count
   (`first_flow_deg`);
2. once the measured mouth is within `arrive_mm` of its pose, tilt on at `rate_deg_s` until a stream starts (the
   source losing particles near the flow angle), then keep a slow tilt (`rate_hold_deg_s`) that sustains the stream
   as the level drops; the target's fill fraction is watched every tick with the in-flight particles counted, and the
   tilt-back starts `lead_s` x the fill rate before the target so the in-flight water lands at `fill`;
3. tilt back upright over `back_T` (1.5 s), lift the mouth clear of the rim, DONE (blackboard["poured"] = True).
Closed loop on what a policy measures: the mouth position and the tilt in the pour plane (integrals, clipped), the
source sliding / turning in the hand (folded into the grasp transform from the measured hand frame), the target's
rim (the pour pose follows it). Spill guard (after the stream starts): particles landing outside both containers
lower the tilt rate and pull the mouth inward, at most `spill_max` in total. The grip is the holder's (grasp.Hold in
the hand lane; it reads blackboard["a_planned_<src>"]). The pour direction is horizontal from the source to the
target, whichever way the hand holds the source: the same skill for a bottle in a wrap, a jug by its handle or a cup
in a pinch.
"""
from __future__ import annotations

import math

import numpy as np

from . import _b2util as U
from .context import Skill, SkillContext, Status


def first_flow_deg(profile, mouth_z: float, volume: float, n_samples: int = 6000, seed: int = 0) -> float:
    """Tilt (deg from upright, about a horizontal axis) at which a container with interior `profile` ([[z, r], ...],
    container frame) holding `volume` m^3 starts to pour from a mouth at height mouth_z: the free surface is a
    horizontal plane through the lowest point of the mouth lip; the tilt is the one at which the interior volume
    below that plane equals the water volume (bisection on sampled interior points)."""
    P = np.asarray(profile, float)
    z0, z1 = float(P[0, 0]), float(P[-1, 0])
    r_max = float(P[:, 1].max())
    rng = np.random.default_rng(seed)
    pts = np.c_[rng.uniform(-r_max, r_max, n_samples), rng.uniform(-r_max, r_max, n_samples), rng.uniform(z0, z1, n_samples)]
    r_at = np.interp(pts[:, 2], P[:, 0], P[:, 1])
    inside = np.hypot(pts[:, 0], pts[:, 1]) <= r_at
    pts = pts[inside]
    V_box = (2 * r_max) ** 2 * (z1 - z0)
    v_each = V_box / n_samples
    if volume <= 0 or len(pts) == 0:
        return 90.0
    r_mouth = float(np.interp(mouth_z, P[:, 0], P[:, 1]))

    def below(theta: float) -> float:
        # tilt about +y by theta: a point (x, z) -> world height z' = z cos - x sin; the mouth lip's lowest point is
        # at x = +r_mouth (the side that goes down)
        c, s = math.cos(theta), math.sin(theta)
        h = pts[:, 2] * c - pts[:, 0] * s
        h_lip = mouth_z * c - r_mouth * s
        return float((h <= h_lip).sum() * v_each)

    lo, hi = 0.0, math.radians(179.0)
    if below(lo) <= volume:
        return 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if below(mid) > volume:
            lo = mid
        else:
            hi = mid
    return math.degrees(0.5 * (lo + hi))


class Pour(Skill):
    name = "pour"

    def __init__(self, side: str, src: str, dst: str, fill: float = 0.75, *, mouth_offset=(0.01, 0.04),
                 tilt_max_deg: float = 120.0, rate_deg_s: float = 25.0, rate_hold_deg_s: float = 6.0,
                 lead_s: float = 0.3, trunk: bool = True, carry_T: float | None = None, approach_margin_deg: float = 8.0,
                 spill_step: float = 0.01, back_T: float = 1.5, ik_kw: dict | None = None,
                 stream_shift: float = 0.02, stream_from_deg: float = 95.0, timeout_s: float = 25.0,
                 ki: float = 1.5, off_max: float = 0.03, ki_tilt: float = 1.5, tilt_off_max_deg: float = 15.0,
                 lower_mouth: float = 0.0, lower_from_deg: float = 95.0, carry_tilt_margin_deg: float = 30.0,
                 arrive_mm: float = 20.0, approach_up: float = 0.06, spill_max: float = 0.015,
                 max_joint_rate: float | None = None, v_max_open: float | None = None, int_gate_m: float | None = 0.08,
                 recapture: bool = False, flow_near_deg: float | None = None, spill_after_flow: bool = False,
                 retreat_at: float | None = None,
                 v3: bool = False, carry_tilt_deg: float = 50.0, pour_az_deg: float | None = None,
                 heading_deg: float = 0.0, clear_m: float = 0.012, clear_rim_m: float = 0.006,
                 foot_margin_m: float = 0.004, pour_above: float | None = None, flow_rate: float | None = 70.0,
                 flow_k: float = 0.1, flow_taper: float = 0.2, flow_min_frac: float = 0.4, near_deg: float = 12.0,
                 near_rate_deg_s: float = 6.0, back_rate_max_deg_s: float = 4.0, cut_deg_s: float = 40.0,
                 cut_margin_deg: float = 12.0, cut_hold_s: float = 0.4, back_retreat_m: float = 0.06,
                 back_up_m: float = 0.03, flow_window_s: float = 0.5, spill_dir: bool = True,
                 hand_r_m: float = 0.008, avoid_other_hand: bool = True, contact_lift_m: float = 0.02,
                 clear_hand_m: float = 0.006,
                 back_dir: str = "source", follow_dead_m: float = 0.008, keep_outs: bool = True,
                 high_aim_back: float = 0.3, high_aim_max_m: float = 0.01, high_flow_min: float = 0.55,
                 heading_palm_up: float = 1.0,
                 upper_margin_m: float = 0.004, keep_out_names=("body_upper", "table"),
                 pour_az_auto: dict | None = None):
        self.side, self.src, self.dst, self.fill = side, src, dst, float(fill)
        # `v3=True`: one coupled object-frame motion from wherever the held source is (e.g. tilted
        # 50 deg for the other hand's unscrew) to the pour and back, built on what went wrong on the body and the rig:
        # * clearance: every tick the source's outline (base disc, shoulder ring, mouth lip) is kept clear_m over the
        #   support and clear_rim_m over the target's rim inside its footprint (outer radius + foot_margin_m), by raising
        #   the commanded mouth (looking 0.25 s ahead). The pour rig's tilt-back pivoted the bottle about its mouth 3 cm over
        #   the rim: the base swung through the cup and knocked water out of it (6 -> 176 particles outside
        #   in 0.3 s, the fill fell 0.73 -> 0.63); an approach with the tilt lagging the mouth put the bottle's base through
        #   the cup (on the rig, every particle missed);
        # * the carry turns the source from its start orientation straight (slerp) to carry_tilt_deg toward the pour
        #   direction (a 50-deg presented bottle is not stood up first), heading_deg turns it about its own axis (where the
        #   palm ends up relative to the pour: the arm's comfort, see validation/adl_left_harness pourscan), pour_az_deg
        #   fixes the pour direction (world azimuth of u; None: from the source to the target);
        # * the tilt runs at rate_deg_s up to near_deg short of the first-flow angle, then near_rate_deg_s until the stream
        #   starts, then the tilt is servoed on the measured outflow (particles / s leaving the source, flow_window_s
        #   slope): flow_rate, tapered to flow_min_frac of it over the last flow_taper of the fill (people slow down near
        #   the mark), rate limits +rate_hold_deg_s / -back_rate_max_deg_s;
        # * the stop cuts the stream (cut_deg_s down to cut_margin_deg under the angle the stream started at) with the
        #   mouth held over the target for cut_hold_s, then tilts back to upright over back_T while the mouth retreats
        #   back_retreat_m toward the source and back_up_m up (the clearance rule adds what the swing needs);
        # * spill_dir: the spill guard shifts the mouth toward the far side when the landed spill is on the near side
        #   of the target, and toward the source when it is on the far side.
        # beyond ~95 deg the stream leaves the neck with a horizontal component back toward the source and lands
        # over the near rim (rig: 9-18 % spilled at 115 deg with a fixed mouth, 0.3 % at 100): the mouth moves
        # toward the far rim by stream_shift per 20 deg of tilt past stream_from_deg
        self.stream_shift, self.stream_from_deg = stream_shift, stream_from_deg
        self.ik_kw = dict(ik_kw or {})                 # forwarded to every Kin.solve (e.g. {"w_center": 3e-4})
        # closed loop on the MEASURED source: a held bottle hangs 10-25 deg in a palm-less wrap and slips a few
        # mm/s, so the commanded object pose is not where the bottle is; the measured mouth position error and the
        # measured tilt error in the pour plane are integrated (ki /s, clipped) into the command (no stop-go)
        self.ki, self.off_max, self.ki_tilt, self.tilt_off_max = ki, off_max, ki_tilt, math.radians(tilt_off_max_deg)
        # lower_mouth (m): past lower_from_deg the mouth comes down toward the rim by up to this much (spill vs speed
        # trade-off: a lower mouth shortens the stream's fall, which scattered over the near rim on the rig)
        self.lower_mouth, self.lower_from_deg = lower_mouth, lower_from_deg
        # an open source is carried to the target tipped no further than theta_first - carry_tilt_margin_deg and is
        # tipped on only once its mouth is within arrive_mm of the pour pose (measured): on the body the arm lagged the
        # approach by 5-10 cm and a source pre-tilted to theta_first - 8 during the carry poured 76 of 900 particles
        # beside the cup (seed 1); the tilt-back takes back_T = 1.5 s (0.6 s turned the
        # bottle 127 deg in the palm-less hold and dropped it)
        self.carry_tilt_margin, self.arrive_mm = carry_tilt_margin_deg, arrive_mm
        self.approach_up, self.spill_max = approach_up, spill_max
        # an open, full container moves gently: joint targets change at most max_joint_rate rad/s (the IK with range
        # centering and the trunk took a different posture than the previous skill's and jerked the bottle at the
        # hand-over: the mouth 51 mm off its track 0.3 s in, water sloshed out at 8-20 deg of tilt), and the carry's
        # minimum-jerk peak speed stays under v_max_open m/s
        self.max_joint_rate, self.v_max_open = max_joint_rate, v_max_open
        self.q_prev: dict = {}
        # DEFAULTS = the configuration measured best on the body (fill 0.763, 15 % outside).
        # The options below were added afterwards and are OFF by default: with all of them on (off_max 0.10,
        # tilt_off_max 30, int_gate_m None, recapture, flow_near_deg 25, spill_after_flow, max_joint_rate 1.0,
        # v_max_open 0.2, retreat_at 0.5 x back_T) both body runs missed the cup (final_none: ~85 % outside).
        # Untested one by one; the suspected culprit is the in-hand recapture and the ungated integral correcting the
        # same error twice.
        self.int_gate_m, self.recapture, self.flow_near_deg = int_gate_m, recapture, flow_near_deg
        self.spill_after_flow, self.retreat_at = spill_after_flow, retreat_at
        self.mouth_offset, self.tilt_max, self.rate, self.rate_hold = mouth_offset, tilt_max_deg, rate_deg_s, rate_hold_deg_s
        self.lead_s, self.trunk, self.carry_T, self.margin = lead_s, trunk, carry_T, approach_margin_deg
        self.spill_step, self.back_T, self.timeout_s = spill_step, back_T, timeout_s
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.v3, self.carry_tilt, self.pour_az, self.heading = v3, carry_tilt_deg, pour_az_deg, heading_deg
        self.clear_m, self.clear_rim_m, self.foot_margin = clear_m, clear_rim_m, foot_margin_m
        self.pour_above, self.flow_rate, self.flow_k, self.flow_taper = pour_above, flow_rate, flow_k, flow_taper
        self.flow_min_frac, self.near_deg, self.near_rate, self.back_rate_max = flow_min_frac, near_deg, near_rate_deg_s, back_rate_max_deg_s
        self.cut_rate, self.cut_margin, self.cut_hold = cut_deg_s, cut_margin_deg, cut_hold_s
        self.back_retreat, self.back_up, self.flow_window, self.spill_dir = back_retreat_m, back_up_m, flow_window_s, spill_dir
        # the other hand steadying the target is an obstacle too (a body pour from the post-cup-grasp snapshot drove the
        # bottle's body into the right thumb on the cup's near side: the cup tilted 7 deg and was dragged 11 cm, the
        # rim-following pour pose chased it); contact of the source with the target or the other hand lifts the mouth
        # (contact_lift_m, held while the contact lasts) and freezes the rim-following
        self.hand_r, self.avoid_other_hand, self.contact_lift = hand_r_m, avoid_other_hand, contact_lift_m
        self.clear_hand = clear_hand_m          # clearance over the other hand's finger points (sphere hand_r_m)
        # back_dir: where the mouth retreats during the tilt-back: "source" = straight back along -u (the side the source
        # came from), "shoulder" = halfway between -u and the holding shoulder (the arm folds in instead of ending
        # stretched out: r3s_v3b ended 35 mm out of reach with the upright bottle held over the table at -u);
        # follow_dead_m: the pour pose follows the target only beyond this displacement (a hand-steadied cup jitters a
        # few mm; following it walked the mouth into the steadying hand)
        self.back_dir, self.follow_dead = back_dir, follow_dead_m
        # when the mouth has to stay higher than pour_above (lifted over the other hand's fingers / by a contact), the
        # stream falls further, travels further toward the far rim and splashes more (rig, mouth 4.5 cm: 6 out at
        # 70 /s, 3 at 40 /s, 0 at 40 /s aimed 1 cm nearer; 6 cm: 8 out): aim back toward the source by high_aim_back x
        # the extra height (at most high_aim_max_m) and scale the outflow target by (pour_above + 1 cm) / height (not
        # below high_flow_min)
        self.high_aim_back, self.high_aim_max, self.high_flow_min = high_aim_back, high_aim_max_m, high_flow_min
        self.heading_palm_up = heading_palm_up
        # pour_az_auto (None = off, every earlier run unchanged): the pour direction chosen at the start from the
        # MEASURED other hand on the target. On shifted starts the right hand steadies the cup at another angle and its
        # thumb / fingers stood under the source's planned pour poses: the clearance rule then held the mouth 11-17 mm
        # (median through the stream) above its pour height and the higher, longer stream splashed out (14, 19 and 228
        # particles out on three shifted starts, the last with a thumb touch; the official start and another shifted
        # start: median 0 mm, 0 out). Keys: offsets_deg (candidates relative to pour_az_deg / the source-to-target
        # direction, default [-40, -20, 0, 20, 40]), tol_m (a candidate whose predicted lift is <= tol counts as clear,
        # default 0.003; the nominal direction is kept whenever it is clear, so a start without the problem is
        # unchanged), thetas (pour tilts checked, default first flow, +10, tilt_max - 5). The predicted lift is
        # _clear_lift of the source outline at the candidate's pour poses over the other hand's measured links (the same
        # rule the pour then runs every tick); the heading scan runs after the choice, for the chosen direction.
        # RESULT (NOT USED): it chose -40 deg on both starts tried (predicted lift at the nominal 23 / 27 mm vs 10 / 13
        # mm at -40: the start-time prediction does not separate the official start, stream median 0 mm, from a shifted
        # start, 11 mm), and at -40 the left arm could not reach the pour poses (IK residual 30-99 mm through the
        # stream): 413 of 900 out, 47.4 / 45.3. A version would need the heading scan's reachability in the choice.
        self.pour_az_auto = dict(pour_az_auto) if pour_az_auto is not None else None
        # keep_outs: the pour's per-tick solves carry the arm's keep-outs (reach.keep_outs: table, the other arm, the
        # trunk for forearm / hand, the upper arm vs the chest with upper_margin_m): without them the arm-only pour drove
        # the LEFT UPPER ARM 17 mm into the chest at 152 N (at 36 s: M7's self-penetration,
        # and the trunk push moved the right hand on the cup: X5 tilt 11 deg)
        # keep_out_names: which of them (None = all). With all of them (the other arm, the trunk "body" for the forearm /
        # hand, the target objects) the pour's posture drifted mid-stream and the bottle unseated from the palm
        # (palm 2 N -> 0 at 16 s, cyl 43-63 % over the run); the documented problem is the upper arm in the
        # chest, so the default is the chest guard and the table
        self.use_keep_outs, self.upper_margin, self.keep_out_names = keep_outs, upper_margin_m, keep_out_names
        self.ko = None

    def _ikw(self) -> dict:
        """ik_kw plus the keep-outs built at start (unless ik_kw brings its own)."""
        if self.ko is None or "keep_out" in self.ik_kw:
            return self.ik_kw
        return {**self.ik_kw, "keep_out": self.ko}

    # -- geometry --------------------------------------------------------------------------------------------------
    def _consts(self, ctx: SkillContext, name: str) -> dict:
        objs = ctx.scene.constants.get("objects") or {}
        return objs.get(name) or next((c for c in objs.values() if c.get("entity") == name), {})

    def mouth_local(self, ctx: SkillContext) -> np.ndarray:
        c = self._consts(ctx, self.src)
        z = float(c.get("mouth_z", ctx.scene.obj(self.src).height))
        return np.array([0.0, 0.0, z])

    def src_pose_for(self, theta: float, mouth_world: np.ndarray, hang: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Source base pose with the mouth at mouth_world and the body tilted by theta (rad) from vertical toward the
        target (`hang` in [0, 1]: the share of the initial in-hand hang still applied)."""
        R = U.rot_about(self.w_axis, theta) @ self.R_up
        if hang > 0.0 and getattr(self, "w_hang", None) is not None:
            R = U.rot_about(self.w_axis, theta) @ U.ex(hang * self.w_hang) @ self.R_up
        return mouth_world - R @ self.m_loc, R

    def measured_tilt(self, R_s) -> float:
        """The source's measured tilt (rad) from vertical in the pour plane (+ = mouth toward the target)."""
        a = np.asarray(R_s)[:, 2]
        return math.atan2(float(a @ self.u), float(a[2]))

    def predicted_fill(self, ctx: SkillContext) -> tuple[float, int]:
        """(fill fraction of dst with in-flight particles counted, in-flight count)."""
        f = ctx.scene.fill_fraction(self.dst)
        P = ctx.scene.particles
        inflight = 0
        if P is not None and len(P):
            d = ctx.scene.obj(self.dst)
            rel = np.asarray(P, float) - np.asarray(d.base)
            rz = rel @ self.dst_axis
            rr = np.linalg.norm(rel - np.outer(rz, self.dst_axis), axis=1)
            m_w = self.mouth_now
            h_mouth = float((m_w - np.asarray(d.base)) @ self.dst_axis)
            inflight = int(((rz > self.rim_h) & (rz < h_mouth + 0.01) & (rr <= self.r_rim * 0.95)).sum())
        return f + inflight * self.v_p / max(self.V_dst, 1e-9), inflight

    # -- lifecycle -------------------------------------------------------------------------------------------------
    def start(self, ctx: SkillContext) -> None:
        U.claim_arm(ctx, self.side, self)
        bb = ctx.blackboard
        sc = ctx.scene
        if self.use_keep_outs and "keep_out" not in self.ik_kw:
            try:
                from .reach import keep_outs
                import dataclasses
                ko = keep_outs(ctx, self.side, exclude=(self.src,))
                if ko and self.keep_out_names is not None:
                    ko = [k for k in ko if getattr(k, "name", "") in tuple(self.keep_out_names)]
                if ko:
                    ko = [dataclasses.replace(k, margin=max(float(getattr(k, "margin", 0.0) or 0.0), self.upper_margin))
                          if getattr(k, "name", "") == "body_upper" and dataclasses.is_dataclass(k) else k for k in ko]
                self.ko = ko
            except Exception:                                   # a kinematics layer without keep-outs (rig, fakes)
                self.ko = None
        self.p_rel, self.R_rel = U.grasp_transform_cmd(ctx, self.side, self.src)      # continuous with the command
        # in-hand slip: the source's pose in the MEASURED hand frame at the start; a change of it (the bottle turning or
        # sliding in a palm-less wrap: 25 deg / 30 mm in 0.7 s on the body, seed 1) is folded into the grasp
        # transform (sag of the arm is not: it moves hand and source together)
        self.p_in0, self.R_in0 = U.grasp_transform(ctx, self.side, self.src)
        self.p_rel0, self.R_rel0 = self.p_rel.copy(), self.R_rel.copy()
        src, dst = sc.obj(self.src), sc.obj(self.dst)
        cs, cd, cp = self._consts(ctx, self.src), self._consts(ctx, self.dst), sc.constants.get("particles") or {}
        self.v_p = float(cp.get("v_p", 2.8e-7))
        self.N = int(cp.get("N", 0))
        self.rim_h = float(cd.get("rim_z", dst.height))
        self.r_rim = float(np.asarray(cd.get("interior_profile", [[0, dst.radius_at(dst.height)]]))[-1][1])
        self.V_dst = float(cd.get("V_cup", cd.get("V_interior", 1e-4)))
        self.dst_axis = U.unit(dst.axis)
        self.m_loc = self.mouth_local(ctx)
        p_s, R_s = U.object_pose(ctx, self.src)
        # theta is the tilt from VERTICAL: R_up = the source upright with its current heading; a source that hangs
        # tilted in the hand is brought upright during the approach (w_hang fades out), then tipped
        from .reach import level
        self.R_up = level(R_s)
        self.w_hang = U.rv(R_s @ self.R_up.T)
        # pour direction: horizontal from the source to the target; tilt axis perpendicular, horizontal
        rim_c = np.asarray(dst.base) + self.dst_axis * self.rim_h
        u = rim_c - p_s
        u[2] = 0.0
        self.u = U.unit(u)
        self.w_axis = U.unit(np.cross([0.0, 0.0, 1.0], self.u))        # positive rotation tips the mouth toward dst
        # first-flow angle from the source's fill
        n_in = sc.particles_inside(self.src)
        prof = cs.get("interior_profile")
        self.theta_first = first_flow_deg(prof, float(cs.get("mouth_z", src.height)), n_in * self.v_p) if prof else 60.0
        theta1 = max(10.0, self.theta_first - self.margin)
        # mouth target: inward from the far rim toward the source by mouth_offset[0], above the rim by [1]
        far = rim_c + self.u * self.r_rim
        self.mouth_now = p_s + R_s @ self.m_loc
        # the mouth pose: the first of a few candidates (inward offset, height) whose pour pose at theta_first +
        # 20 deg the arm reaches with joint margins (the pour de-risk found wrist flexion / deviation at their
        # walls for most mouth poses): a kinematics layer without `reachable` keeps the first candidate
        cands = [(self.mouth_offset[0], self.mouth_offset[1]), (self.mouth_offset[0] + 0.01, self.mouth_offset[1]),
                 (self.mouth_offset[0], self.mouth_offset[1] + 0.02), (self.mouth_offset[0] + 0.02, self.mouth_offset[1] + 0.02)]
        self.mouth_goal = None
        for dx, dz in cands:
            m = far - self.u * (self.r_rim * 0.5 + dx) + np.array([0, 0, dz])
            if self.mouth_goal is None:
                self.mouth_goal = m
            try:
                from .kin import Pose
                p_t, R_t = self.src_pose_for(math.radians(min(self.theta_first + 20.0, self.tilt_max)), m)
                p_h, R_h = U.wrist_from_object(p_t, R_t, self.p_rel, self.R_rel)
                sol = ctx.kin.reachable(self.side, Pose(p_h, R_h), trunk=self.trunk, **self._ikw())
                if sol.ok:
                    self.mouth_goal = m
                    break
            except (NotImplementedError, AttributeError, TypeError):
                break
        # one blended object track: mouth to the goal while tilting to theta1
        d = float(np.linalg.norm(self.mouth_goal - self.mouth_now))
        T = self.carry_T if self.carry_T is not None else max(0.8, 0.7 + 2.4 * d)
        if self.v_max_open:
            T = max(T, 1.875 * d / self.v_max_open)
        self.theta = U.ScalarTrack(0.0)
        self.theta.add(ctx.t + 0.3 * T, 0.8 * T, min(theta1, max(10.0, self.theta_first - self.carry_tilt_margin)))
        self.theta1 = theta1
        self.mouth = U.PoseTrack(self.mouth_now, np.eye(3))
        # over, then down: the mouth goes to a point `approach_up` above its pour pose and descends over the last part
        # (overlapping segments, no stop); a straight line swung the tilting body low past the cup and knocked it
        # 51 mm on the body (seed 0), after which every particle missed
        up = np.array([0.0, 0.0, self.approach_up])
        self.mouth.add(ctx.t, 0.75 * T, p=self.mouth_goal + up)
        self.t_carry_end = self.mouth.add(ctx.t + 0.55 * T, 0.45 * T, p=self.mouth_goal)
        self.rim0 = rim_c.copy()
        self.spill_shift = 0.0
        self.hang = U.ScalarTrack(1.0)
        self.hang.add(ctx.t, 0.8 * T, 0.0)
        self.off_p = np.zeros(3)
        self.off_th = 0.0
        self.t_start = ctx.t
        self.phase, self.t_phase = "approach", ctx.t
        self.n_src0 = n_in
        self.n_src_tilt = None
        self.n_out0 = self._outside(ctx)
        self.f_hist: list[tuple[float, float]] = []
        self.f_settled: list[tuple[float, float]] = []
        self.spills = 0
        self.theta_cmd = 0.0
        self.t_flow = None
        ctx.cmd.stiff(f"{self.side}_arm", 1.1)
        if self.v3:
            self._start_v3(ctx, p_s, R_s, rim_c, far)
        ctx.mark(skill=self.name, event="start", theta_first=self.theta_first, n_src=n_in, fill0=sc.fill_fraction(self.dst),
                 **({"v3": True, "u": np.round(self.u, 3).tolist(), "mouth_goal": np.round(self.mouth_goal, 4).tolist(),
                     "T_carry": round(self.T_carry, 2)} if self.v3 else {}))

    # -- v3 ----------------------------------------------------------------------------------------------------------
    def _start_v3(self, ctx: SkillContext, p_s, R_s, rim_c, far) -> None:
        sc = ctx.scene
        if self.pour_az_auto is not None and self.avoid_other_hand:
            self.pour_az = self._choose_az(ctx, R_s, rim_c)
        if self.pour_az is not None:
            a = math.radians(float(self.pour_az))
            self.u = np.array([math.cos(a), math.sin(a), 0.0])
            self.w_axis = U.unit(np.cross([0.0, 0.0, 1.0], self.u))
            far = rim_c + self.u * self.r_rim
        from .reach import level
        above = self.mouth_offset[1] if self.pour_above is None else self.pour_above
        self.mouth_goal = far - self.u * (self.r_rim * 0.5 + self.mouth_offset[0]) + np.array([0.0, 0.0, 0.0])
        self.mouth_goal[2] = rim_c[2] + above
        # heading_deg turns the source about its OWN axis: R_up = level(R_s) Rz_local(psi); "auto": the turn whose pour
        # poses (carry tilt, first flow + 10, tilt_max - 5) the arm reaches farthest from its joint stops
        if self.heading == "auto":
            self.heading, self.heading_report = self._best_heading(ctx, level(R_s))
        self.R_up = level(R_s) @ U.rot_about(np.array([0.0, 0, 1]), math.radians(float(self.heading)))
        # source outline for the clearance rule (source frame): base disc rim, shoulder ring, mouth lip
        cs = self._consts(ctx, self.src)
        src = sc.obj(self.src)
        r_b = float(cs.get("radius", src.radius_at(0.0)))
        z_sh = float(cs.get("shoulder_z", 0.75 * src.height))
        z_m = float(self.m_loc[2])
        r_m = float(cs.get("neck_radius", cs.get("mouth_radius", 0.5 * r_b)))
        ang = np.radians(np.arange(0, 360, 30))
        ring = lambda r, z: np.c_[r * np.cos(ang), r * np.sin(ang), np.full(len(ang), z)]
        rings = [ring(r_b, z_) for z_ in np.linspace(0.0, z_sh, 4)]
        prof = np.asarray(cs.get("interior_profile") or [[0.0, r_b], [z_m, r_m]], float)
        z_mid = 0.5 * (z_sh + z_m)
        r_mid = float(np.interp(z_mid, prof[:, 0], prof[:, 1])) + 0.0015
        rings += [ring(max(r_mid, r_m), z_mid), ring(r_m, z_m)]
        self.outline = np.vstack(rings + [[[0.0, 0.0, 0.0]]])
        self.other = {"L": "R", "R": "L"}.get(self.side)
        cd = self._consts(ctx, self.dst)
        self.r_dst_out = float(cd.get("outer_radius", sc.obj(self.dst).radius_at(self.rim_h)))
        self.z_support = float(sc.table_z)
        # carry: orientation slerp from the measured source to carry_tilt toward u (theta measured from vertical in the
        # pour plane from here on), mouth to a point approach_up over the pour pose; the clearance rule adds height
        th_pre = min(float(self.carry_tilt), max(10.0, self.theta_first - self.carry_tilt_margin))
        self.R_pre = U.rot_about(self.w_axis, math.radians(th_pre)) @ self.R_up
        d = float(np.linalg.norm(self.mouth_goal + np.array([0, 0, self.approach_up]) - self.mouth_now))
        ang_pre = math.degrees(float(np.linalg.norm(U.rv(self.R_pre @ R_s.T))))
        T = self.carry_T if self.carry_T is not None else max(1.0, 0.8 + 2.4 * d + ang_pre / 90.0)
        if self.v_max_open:
            T = max(T, 1.875 * d / self.v_max_open)
        self.T_carry = T
        self.ori = U.PoseTrack(np.zeros(3), R_s)
        self.ori.add(ctx.t, T, R=self.R_pre)
        self.mouth = U.PoseTrack(self.mouth_now, np.eye(3))
        self.t_carry_end = self.mouth.add(ctx.t, T, p=self.mouth_goal + np.array([0.0, 0.0, self.approach_up]))
        self.theta_cmd = th_pre
        self.th_pre = th_pre
        self.dz_lift = 0.0
        self.n_hist: list[tuple[float, int]] = []
        self.q_flow = 0.0
        self.theta_flow = None
        self.t_cut_end = None
        self.descend_T = 0.8
        self.rim_start = rim_c.copy()
        self._obs_now = self._obstacles(ctx) if self.avoid_other_hand else None

    def _choose_az(self, ctx: SkillContext, R_s, rim_c) -> float:
        """pour_az_auto: the pour direction (deg, world) among nominal + offsets whose pour poses need the least lift of
        the source outline over the support, the target's rim and the other hand's measured links; the nominal one
        whenever its lift is <= tol_m. Same outline and rule as _start_v3 / _clear_lift (the outline is symmetric about
        the source axis, so the heading, chosen afterwards, does not change it)."""
        from .reach import level
        cfg = self.pour_az_auto or {}
        sc = ctx.scene
        cs = self._consts(ctx, self.src)
        src = sc.obj(self.src)
        r_b = float(cs.get("radius", src.radius_at(0.0)))
        z_sh = float(cs.get("shoulder_z", 0.75 * src.height))
        z_m = float(self.m_loc[2])
        r_m = float(cs.get("neck_radius", cs.get("mouth_radius", 0.5 * r_b)))
        ang = np.radians(np.arange(0, 360, 30))
        ring = lambda r, z: np.c_[r * np.cos(ang), r * np.sin(ang), np.full(len(ang), z)]
        rings = [ring(r_b, z_) for z_ in np.linspace(0.0, z_sh, 4)]
        prof = np.asarray(cs.get("interior_profile") or [[0.0, r_b], [z_m, r_m]], float)
        z_mid = 0.5 * (z_sh + z_m)
        r_mid = float(np.interp(z_mid, prof[:, 0], prof[:, 1])) + 0.0015
        rings += [ring(max(r_mid, r_m), z_mid), ring(r_m, z_m)]
        self.outline = np.vstack(rings + [[[0.0, 0.0, 0.0]]])
        self.other = {"L": "R", "R": "L"}.get(self.side)
        cd = self._consts(ctx, self.dst)
        self.r_dst_out = float(cd.get("outer_radius", sc.obj(self.dst).radius_at(self.rim_h)))
        self.z_support = float(sc.table_z)
        self._obs_now = self._obstacles(ctx)
        az0 = float(self.pour_az) if self.pour_az is not None else math.degrees(math.atan2(self.u[1], self.u[0]))
        offs = [float(x) for x in cfg.get("offsets_deg", (-40.0, -20.0, 0.0, 20.0, 40.0))]
        if 0.0 not in offs:
            offs.append(0.0)
        tol = float(cfg.get("tol_m", 0.003))
        thetas = cfg.get("thetas") or (self.theta_first, self.theta_first + 10.0, self.tilt_max - 5.0)
        above = self.mouth_offset[1] if self.pour_above is None else self.pour_above
        R_lev = level(R_s)
        rows, best = [], None
        for off in offs:
            a = math.radians(az0 + off)
            u = np.array([math.cos(a), math.sin(a), 0.0])
            w = U.unit(np.cross([0.0, 0.0, 1.0], u))
            m = rim_c + u * self.r_rim - u * (self.r_rim * 0.5 + self.mouth_offset[0])
            m[2] = rim_c[2] + above
            lift = max(self._clear_lift(ctx, U.rot_about(w, math.radians(float(th))) @ R_lev, m) for th in thetas)
            rows.append({"az": round(az0 + off, 1), "lift_mm": round(1e3 * lift, 1)})
            key = (max(0.0, lift - tol), abs(off))
            if best is None or key < best[0]:
                best = (key, az0 + off)
        ctx.mark(skill=self.name, event="pour_az", chosen=round(best[1], 1), nominal=round(az0, 1),
                 n_obstacles=int(len(self._obs_now)), rows=rows)
        return float(best[1])

    def _best_heading(self, ctx: SkillContext, R_lev, step_deg: float = 30.0) -> tuple[float, list]:
        """Plan-time scan of the source's turn about its own axis (the palm's place relative to the pour direction):
        continuation IK through three pour poses per candidate, cost = forearm / wrist (and any `center_joints`)
        distance from mid-range squared + joints within 10 deg of a stop + trunk lean / 10 deg, unreachable last."""
        from .kin import Pose
        info = ctx.info
        J = list(info["joint_names"])
        rng = np.asarray(info["joint_ranges"], float)
        cj = tuple(self.ik_kw.get("center_joints", ("forearm_pron", "wrist_flex", "wrist_dev")))
        thetas = (min(float(self.carry_tilt), self.theta_first - self.carry_tilt_margin), self.theta_first + 10.0,
                  self.tilt_max - 5.0)
        t_save = ctx.cmd.targets.copy()
        rows, best = [], None
        kw = dict(self._ikw())
        kw.setdefault("margin_deg", 4.0)
        try:
            for psi in np.arange(-180.0, 180.0, step_deg):
                ctx.cmd.targets[:] = t_save
                R_up = R_lev @ U.rot_about(np.array([0.0, 0, 1]), math.radians(float(psi)))
                cost, ok_all, worst = 0.0, True, 1e9
                for th in thetas:
                    R_b = U.rot_about(self.w_axis, math.radians(th)) @ R_up
                    m = self.mouth_goal.copy()
                    p_b = m - R_b @ self.m_loc
                    p_h, R_h = U.wrist_from_object(p_b, R_b, self.p_rel, self.R_rel)
                    ctx.kin.set_commanded(ctx.cmd.targets)
                    try:
                        sol = ctx.kin.reachable(self.side, Pose(p_h, R_h), trunk=self.trunk, iters=100, **kw)
                    except TypeError:
                        sol = ctx.kin.reachable(self.side, Pose(p_h, R_h), trunk=self.trunk)
                    c = 0.0
                    for k_, v in (sol.targets or {}).items():
                        if k_ not in J or not k_.startswith(self.side + "_"):
                            continue
                        lo, hi = rng[J.index(k_)]
                        if k_.split("_", 1)[1] in cj:
                            c += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
                        if not k_.endswith(("clav_elev", "clav_prot")):
                            mm = math.degrees(min(v - lo, hi - v))
                            worst = min(worst, mm)
                            c += max(0.0, 10.0 - mm) / 10.0
                    c += sum(abs(x) for x in (getattr(sol, "lean_deg", {}) or {}).values()) / 10.0
                    if self.heading_palm_up and th > self.theta_first:
                        # a steeply tipped source should rest in the palm, not hang from the fingers (cup +-1 cm full
                        # runs r3f_k6 s1 / s12: palm 0 N through the stream, rubric cyl 0-16 % there): reward the palm
                        # under the source's axis at the high pour poses
                        n = -(R_b @ self.R_rel.T)[:, 2]
                        ax_ = R_b[:, 2]
                        n = n - ax_ * float(n @ ax_)
                        c -= self.heading_palm_up * float(n[2] / max(float(np.linalg.norm(n)), 1e-9))
                    if not sol.ok:
                        ok_all = False
                        c += 10.0 + getattr(sol, "pos_err_m", 0.0) * 1e2
                    cost = max(cost, c)
                    for k_, v in (sol.targets or {}).items():
                        i = ctx.cmd.index.get(k_)
                        if i is not None:
                            ctx.cmd.targets[i] = v
                rows.append({"psi": float(psi), "cost": round(cost, 3), "ok": ok_all, "worst_margin": round(worst, 1)})
                key = (not ok_all, cost)
                if best is None or key < best[0]:
                    best = (key, float(psi))
        finally:
            ctx.cmd.targets[:] = t_save
            ctx.kin.set_commanded(ctx.cmd.targets)
        ctx.mark(skill=self.name, event="heading", chosen=best[1] if best else 0.0, rows=rows)
        return (best[1] if best else 0.0), rows

    def _obstacles(self, ctx: SkillContext) -> np.ndarray:
        """(k, 3) positions of the OTHER hand's links within 12 cm of the target's axis (a hand steadying the cup:
        its thumb and fingers stand round the rim), as the policy observes them, refreshed every tick."""
        if not self.other or "link_pos" not in ctx.obs:
            return np.zeros((0, 3))
        if getattr(self, "_obs_idx", None) is None:
            pre = {"L": "LeftHand", "R": "RightHand"}[self.other]
            names = ctx.info["link_names"]
            par = ctx.info.get("link_parents") or [None] * len(names)
            self._obs_idx = [i for i, n in enumerate(names) if n.startswith(pre)]
            # finger segments: (child, parent) pairs inside the hand (midpoints), and the leaf links (fingertips,
            # extrapolated one segment length beyond the last joint: a link origin is its proximal joint, so a distal
            # link's origin is ~2.5 cm short of the fingertip: r3s_v3c_a, the right thumb tip hit the bottle 4.3 cm from
            # the RightHandThumb3 origin)
            idx = {n: i for i, n in enumerate(names)}
            pairs, leaves = [], []
            for i in self._obs_idx:
                pn = par[i] if isinstance(par[i], str) else (names[par[i]] if isinstance(par[i], int) and par[i] >= 0 else None)
                if pn is not None and pn in idx and pn.startswith(pre):
                    pairs.append((i, idx[pn]))
            has_child = {j for _, j in pairs}
            leaves = [(i, j) for i, j in pairs if i not in has_child]
            self._obs_pairs, self._obs_leaves = pairs, leaves
        L = np.asarray(ctx.obs["link_pos"], float)
        pts = [L[self._obs_idx]]
        if self._obs_pairs:
            a_ = np.array([i for i, _ in self._obs_pairs]); b_ = np.array([j for _, j in self._obs_pairs])
            pts.append(0.5 * (L[a_] + L[b_]))
        if self._obs_leaves:
            a_ = np.array([i for i, _ in self._obs_leaves]); b_ = np.array([j for _, j in self._obs_leaves])
            # the distal phalanx is ~0.8 of the middle one: points at 0.4 and 0.75 of the last segment's length past
            # the last joint (1.0 put the right thumb tip above the rim and held the mouth 2-4 cm higher than its goal
            # through the whole stream in r3f_k2_nom: 32 of 900 splashed out vs 0-1 at 2.5-2.8 cm)
            pts.append(L[a_] + 0.4 * (L[a_] - L[b_]))
            pts.append(L[a_] + 0.75 * (L[a_] - L[b_]))
        P = np.vstack(pts)
        d = ctx.scene.obj(self.dst)
        rel = P - np.asarray(d.base, float)
        near = np.hypot(rel[:, 0], rel[:, 1]) < 0.12
        return P[near]

    def _clear_lift(self, ctx: SkillContext, R, m) -> float:
        """How far the mouth must rise so that the source's outline at (R, mouth m) clears the support by clear_m, the
        target's rim by clear_rim_m inside its footprint, and the other hand's links near the target (spheres of
        hand_r_m + clear_rim_m) from above."""
        P = m + (self.outline - self.m_loc) @ np.asarray(R).T
        d = ctx.scene.obj(self.dst)
        ax = self.dst_axis
        rel = P - np.asarray(d.base, float)
        rz = rel @ ax
        rr = np.linalg.norm(rel - np.outer(rz, ax), axis=1)
        rim_w = float((np.asarray(d.base, float) + ax * self.rim_h)[2])
        inside = rr <= self.r_dst_out + self.foot_margin
        floor = np.where(inside, rim_w + self.clear_rim_m, self.z_support + self.clear_m)
        need = float(np.max(floor - P[:, 2]))
        O = getattr(self, "_obs_now", None)
        if O is not None and len(O):
            dh = np.linalg.norm(P[:, None, :2] - O[None, :, :2], axis=2)          # (n_outline, k)
            rad = self.hand_r + self.clear_hand
            over = dh < rad
            if over.any():
                # lift so the outline point passes over the sphere (vertical clearance where it is horizontally inside)
                zreq = O[None, :, 2] + np.sqrt(np.clip(rad ** 2 - dh ** 2, 0.0, None)) + 0.0
                need = max(need, float(np.max(np.where(over, zreq - P[:, None, 2], -1.0))))
        return float(max(0.0, need))

    def _flow(self, t: float, n_src: int) -> float:
        """Measured outflow (particles / s leaving the source): the slope of the source count over flow_window_s."""
        self.n_hist.append((t, n_src))
        while self.n_hist and self.n_hist[0][0] < t - self.flow_window:
            self.n_hist.pop(0)
        if len(self.n_hist) < 3 or self.n_hist[-1][0] - self.n_hist[0][0] < 0.5 * self.flow_window:
            return 0.0
        tt = np.array([a for a, _ in self.n_hist])
        nn = np.array([b for _, b in self.n_hist], float)
        return float(-np.polyfit(tt - tt[0], nn, 1)[0])

    def _step_v3(self, ctx: SkillContext, p_s, R_s, f_pred: float, inflight: int, n_src: int) -> Status | None:
        t, dt = ctx.t, ctx.dt
        self.q_flow = self._flow(t, n_src)
        if self.phase == "approach":
            if t >= self.t_carry_end:
                self.phase, self.t_phase = "tilt", t
                # the mouth comes down from approach_up to the pour pose while the tilt rises (the clearance rule keeps
                # the body clear meanwhile)
                self.mouth.add(t, self.descend_T, p=self.mouth_goal)
                self.n_src_tilt = n_src
        elif self.phase == "tilt":
            flowing = n_src < self.n_src0 - max(3, 0.005 * self.N)
            if flowing and self.t_flow is None:
                self.t_flow = t
                self.theta_flow = self.theta_cmd
                ctx.mark(skill=self.name, event="flow", theta=self.theta_cmd, mouth_over_rim_mm=round(
                    1e3 * float(self.mouth_now[2] - (np.asarray(ctx.scene.obj(self.dst).base)[2] + self.rim_h)), 1))
            if self.t_flow is None:
                m_goal, _ = self.mouth.at(t)
                lag = float(np.linalg.norm(m_goal - self.mouth_now)) * 1e3 > self.arrive_mm and t < self.t_carry_end + 2.0
                rate = self.rate if self.theta_cmd < self.theta_first - self.near_deg else self.near_rate
                if lag and self.theta_cmd >= self.theta_first - self.near_deg:
                    rate = 0.0                 # not over the target yet (the arm lags): hold short of the flow angle
                self.theta_cmd = min(self.tilt_max, self.theta_cmd + rate * dt)
            else:
                # servo the tilt on the measured outflow, slowing near the mark
                rem = (self.fill - f_pred) / max(self.flow_taper, 1e-3)
                q_star = (self.flow_rate or 60.0) * float(np.clip(rem, self.flow_min_frac, 1.0))
                above = self.mouth_goal[2] - (float(np.asarray(ctx.scene.obj(self.dst).base)[2]) + self.rim_h)
                h_now = float(self.mouth_now[2] - (float(np.asarray(ctx.scene.obj(self.dst).base)[2]) + self.rim_h))
                if h_now > above + 0.005:
                    q_star *= float(np.clip((above + 0.01) / max(h_now, 1e-3), self.high_flow_min, 1.0))
                rate = float(np.clip(self.flow_k * (q_star - self.q_flow), -self.back_rate_max, self.rate_hold))
                self.theta_cmd = float(np.clip(self.theta_cmd + rate * dt, self.theta_first - 20.0, self.tilt_max))
            hist = [(a, b) for a, b in self.f_settled if a >= t - 0.3]
            df = (hist[-1][1] - hist[0][1]) / max(hist[-1][0] - hist[0][0], 1e-3) if len(hist) > 2 else 0.0
            if (f_pred + max(df, 0.0) * self.lead_s >= self.fill or (self.t_flow is not None and n_src <= 2)
                    or t - self.t_start > self.timeout_s):
                self.phase, self.t_phase = "cut", t
                th_cut = max(0.0, min(self.theta_cmd, (self.theta_flow or self.theta_first) - self.cut_margin))
                self.theta_back = U.ScalarTrack(self.theta_cmd)
                T_cut = max(0.15, (self.theta_cmd - th_cut) / max(self.cut_rate, 1.0) * 1.875)
                self.t_cut_end = self.theta_back.add(t, T_cut, th_cut)
                t_b = self.t_cut_end + self.cut_hold
                self.theta_back.add(t_b, self.back_T, 0.0)
                d_back = -self.u
                if self.back_dir == "shoulder":
                    try:
                        sh = np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index(
                            {"L": "LeftArm", "R": "RightArm"}[self.side])], float)
                        v = sh - self.mouth_goal
                        v[2] = 0.0
                        d_back = U.unit(-self.u + U.unit(v))
                    except (ValueError, KeyError, IndexError):
                        pass
                back = self.mouth_goal + d_back * self.back_retreat + np.array([0.0, 0.0, self.back_up])
                # the retreat ends high enough for the UPRIGHT source to clear the support (+2 cm), so the tilt-back path
                # itself is clear and the clearance rule only trims transients (with the end 6 cm too low the rule's rise
                # lag let the base hit the table at the end of the tilt-back: the bottle slid 37 mm in the hand,
                # seed 1)
                back[2] = max(float(back[2]), self.z_support + float(self.m_loc[2]) + self.clear_m + 0.02)
                self.mouth.add(t_b, self.back_T, p=back)
                self.t_back_end = t_b + self.back_T
                ctx.mark(skill=self.name, event="stop", f_pred=f_pred, inflight=inflight, theta=self.theta_cmd, df=df,
                         q_flow=round(self.q_flow, 1), th_cut=round(th_cut, 1))
            self._spill_guard(ctx)
        elif self.phase == "cut":
            self.theta_cmd = self.theta_back.at(t)
            if t >= self.t_back_end + 0.3:
                ctx.blackboard["poured"] = True
                ctx.mark(skill=self.name, event="done", fill=ctx.scene.fill_fraction(self.dst), outside=self._outside(ctx))
                return Status.DONE
        self._obs_now = self._obstacles(ctx) if self.avoid_other_hand else None
        # contact of the source with the target or the other hand (what the policy's contact list shows)
        pre = {"L": "LeftHand", "R": "RightHand"}.get(self.other or "", "@")
        touch = 0.0
        for c in ctx.obs.get("contacts", []):
            for a_, b_ in ((c["a"], c["b"]), (c["b"], c["a"])):
                if a_ == self.src and (b_ == self.dst or b_.startswith(pre)):
                    touch += float(c["force"])
        if touch > 0.3:
            self._t_touch = t
            if not getattr(self, "_touch_logged", False):
                self._touch_logged = True
                ctx.mark(skill=self.name, event="touch", F=round(touch, 2), phase=self.phase)
        touching = t - getattr(self, "_t_touch", -1e9) < 0.5
        self.dz_touch = min(self.contact_lift, getattr(self, "dz_touch", 0.0) + 0.1 * dt) if touching else \
            max(0.0, getattr(self, "dz_touch", 0.0) - 0.02 * dt)
        # the target moved: the pour pose follows its rim (blended), except while tilting back or touching it (a dragged
        # target must not be chased)
        d_c = ctx.scene.obj(self.dst)
        rim_now = np.asarray(d_c.base) + U.unit(d_c.axis) * self.rim_h
        drim = rim_now - self.rim0
        drim[2] = 0.0
        if float(np.linalg.norm(drim)) > self.follow_dead and self.phase in ("approach", "tilt") and not touching \
                and float(np.linalg.norm(rim_now[:2] - self.rim_start[:2])) < 0.03:
            self.mouth.shift_goal(drim, t, 0.4)
            self.mouth_goal = self.mouth_goal + drim
            self.rim0 = self.rim0 + drim
        m_t, _ = self.mouth.at(t)
        if self.phase == "approach":
            R_t = self.ori.at(t)[1]
        else:
            R_t = U.rot_about(self.w_axis, math.radians(self.theta_cmd)) @ self.R_up
        # clearance: now and 0.25 s ahead (tilt extrapolated), rise fast, sink slowly
        th_dot = (self.theta_cmd - getattr(self, "_th_prev", self.theta_cmd)) / max(dt, 1e-6)
        self._th_prev = self.theta_cmd
        lifts = [self._clear_lift(ctx, R_t, m_t)]
        for la in (0.15, 0.3):
            if self.phase == "approach":
                R_a = self.ori.at(t + la)[1]
            else:
                # the planned tilt where there is one (cut / tilt-back), else extrapolated within the pour's range (an
                # extrapolation past upright tipped the model bottle the other way, over the target, and asked for a
                # 6 cm jump of the mouth that flung the last water out on the rig)
                th_a = (self.theta_back.at(t + la) if self.phase == "cut" else
                        float(np.clip(self.theta_cmd + la * th_dot, min(self.theta_cmd, self.th_pre), self.tilt_max)))
                R_a = U.rot_about(self.w_axis, math.radians(th_a)) @ self.R_up
            lifts.append(self._clear_lift(ctx, R_a, self.mouth.at(t + la)[0]))
        need = max(lifts)
        # the look-ahead lets the rise be smooth: up with a 0.1 s lag, down with 0.3 s
        k = min(1.0, dt / (0.1 if need > self.dz_lift else 0.3))
        self.dz_lift += k * (need - self.dz_lift)
        extra = self.dz_lift + getattr(self, "dz_touch", 0.0)
        m_t = m_t + np.array([0.0, 0.0, extra])
        if self.phase == "tilt" and self.high_aim_back:
            m_t = m_t - self.u * min(self.high_aim_max, self.high_aim_back * max(0.0, extra - 0.003))
        # closed loop on the measured mouth and tilt (as v2: integrals, gated, clipped)
        e_p = m_t - self.mouth_now
        if self.int_gate_m is None or float(np.linalg.norm(e_p)) < self.int_gate_m:
            self.off_p = U.clip_norm(self.off_p + self.ki * dt * U.clip_norm(e_p, 0.05), self.off_max)
        if self.phase != "approach":
            e_th = math.radians(self.theta_cmd) - self.measured_tilt(R_s)
            self.off_th = float(np.clip(self.off_th + self.ki_tilt * dt * e_th, -self.tilt_off_max, self.tilt_off_max))
            R_cmd = U.rot_about(self.w_axis, math.radians(self.theta_cmd) + self.off_th) @ self.R_up
        else:
            R_cmd = R_t
        p_t = m_t + self.off_p - R_cmd @ self.m_loc
        self._cmd_pose = (p_t, R_cmd, m_t)
        if t - getattr(self, "_t_trace", -1e9) >= 0.2:            # a 5 Hz trace in the plan log (diagnostics)
            self._t_trace = t
            d_c = ctx.scene.obj(self.dst)
            ctx.mark(skill=self.name, event="trace", phase=self.phase, theta=round(self.theta_cmd, 1),
                     tilt=round(math.degrees(self.measured_tilt(R_s)), 1), off_th=round(math.degrees(self.off_th), 1),
                     mouth=np.round(self.mouth_now, 4).tolist(), mouth_cmd=np.round(m_t, 4).tolist(),
                     off_p_mm=np.round(1e3 * self.off_p, 1).tolist(), dz_lift_mm=round(1e3 * self.dz_lift, 1),
                     q=round(self.q_flow, 1), f_pred=round(f_pred, 3), n_src=n_src,
                     ik_mm=round(1e3 * float(getattr(self, "_last_ik_pos", 0.0)), 1),
                     ik_deg=round(math.degrees(float(getattr(self, "_last_ik_rot", 0.0))), 1),
                     ko_viol_mm=round(1e3 * float(getattr(self, "_last_ko_viol", 0.0)), 1),
                     cup=np.round(np.asarray(d_c.base, float), 4).tolist(), out=self._outside(ctx))
        return None

    def _spill_guard(self, ctx: SkillContext) -> None:
        out = self._outside(ctx)
        if self.t_flow is None:
            self.n_out0 = max(self.n_out0, out)          # what left before the stream is not the stream's
            return
        if getattr(self, "_in_src_at_flow", None) is None and hasattr(ctx.scene, "_inside"):
            # only particles that were still in the source when the stream started can be the stream's spill (a few
            # knocked out during the carry landed after the flow began and sent the guard the wrong way: r3s_v3c_a)
            self._in_src_at_flow = ctx.scene._inside(self.src).copy()
            self.n_out0 = out
        if out <= self.n_out0 + 2:
            return
        self.n_out0 = out
        self.spills += 1
        self.rate_hold = max(2.0, 0.8 * self.rate_hold)
        step = min(self.spill_step, max(0.0, self.spill_max - self.spill_shift))
        sgn = -1.0
        if self.spill_dir:
            P = ctx.scene.particles
            if P is not None and len(P):
                d = ctx.scene.obj(self.dst)
                rel = np.asarray(P, float)[:, :2] - np.asarray(d.base, float)[:2]
                low = np.asarray(P, float)[:, 2] < float(np.asarray(d.base)[2]) + self.rim_h - 0.01
                outm = low & ~ctx.scene._inside(self.src) & ~ctx.scene._inside(self.dst) if hasattr(ctx.scene, "_inside") else low
                m0 = getattr(self, "_in_src_at_flow", None)
                if m0 is not None and len(m0) == len(outm):
                    outm = outm & m0
                if outm.any():
                    sgn = 1.0 if float(np.mean(rel[outm] @ self.u[:2])) < 0.0 else -1.0
        if step > 0:
            self.spill_shift += step
            self.mouth_goal = self.mouth_goal + sgn * self.u * step
            self.mouth.shift_goal(sgn * self.u * step, ctx.t, 0.4)
        ctx.mark(skill=self.name, event="spill", outside=out, dir=sgn)

    def _command(self, ctx: SkillContext, p_t, R_t, m_t, f_pred, inflight, R_s) -> Status:
        """Map the commanded source pose to the wrist, solve, apply (v3)."""
        p_h, R_h = U.wrist_from_object(p_t, R_t, self.p_rel, self.R_rel)
        sol = U.solve_arm(ctx, self.side, p_h, R_h, trunk=self.trunk, **self._ikw())
        self._last_ik_pos = float(getattr(sol, "pos_err_m", 0.0))
        self._last_ik_rot = float(getattr(sol, "rot_err_rad", 0.0))
        self._last_ko_viol = float(getattr(sol, "keepout_violation_m", 0.0))
        tg = dict(sol.targets)
        if self.max_joint_rate:
            dq_max = self.max_joint_rate * ctx.dt
            for k_, v in sol.targets.items():
                i = ctx.cmd.index.get(k_)
                prev = self.q_prev.get(k_, float(ctx.cmd.targets[i]) if i is not None else v)
                tg[k_] = prev + float(np.clip(v - prev, -dq_max, dq_max))
            self.q_prev = tg
        U.apply_targets(ctx, tg)
        from .pinch import sync_driver
        sync_driver(ctx, self.side, p_h, R_h, sol)
        # anticipation for the holder's regulator: planned acceleration of the source's base (mouth track only)
        h = 1.0 / 60.0
        pts = [self.mouth.at(ctx.t + k * h)[0] for k in (-1, 0, 1)]
        ctx.blackboard[f"a_planned_{self.src}"] = (pts[2] - 2 * pts[1] + pts[0]) / (h * h)
        ctx.blackboard["pour_state"] = {"phase": self.phase, "theta": self.theta_cmd, "f_pred": f_pred, "inflight": inflight,
                                        "tilt_meas": math.degrees(self.measured_tilt(R_s)), "off_th": math.degrees(self.off_th),
                                        "off_p_mm": (1e3 * self.off_p).round(1).tolist(), "ik_err_mm": 1e3 * float(getattr(sol, "pos_err_m", 0.0)),
                                        "mouth_err_mm": 1e3 * float(np.linalg.norm(m_t - self.mouth_now)),
                                        "q_flow": round(float(getattr(self, "q_flow", 0.0)), 1),
                                        "dz_lift_mm": round(1e3 * float(getattr(self, "dz_lift", 0.0)), 1)}
        return Status.RUNNING

    def _outside(self, ctx: SkillContext) -> int:
        """Particles that have LANDED outside both containers: below the target's rim height, not inside either
        (the stream in flight above the rim is not a spill)."""
        P = ctx.scene.particles
        if P is None or not len(P):
            return 0
        d = ctx.scene.obj(self.dst)
        rim_w = float((np.asarray(d.base) + self.dst_axis * self.rim_h)[2])
        low = np.asarray(P, float)[:, 2] < rim_w - 0.01
        return int(low.sum() - (ctx.scene._inside(self.src) & low).sum() - (ctx.scene._inside(self.dst) & low).sum()) \
            if hasattr(ctx.scene, "_inside") else int(self.N - ctx.scene.particles_inside(self.src) - ctx.scene.particles_inside(self.dst))

    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t
        sc = ctx.scene
        p_s, R_s = U.object_pose(ctx, self.src)
        self.mouth_now = p_s + R_s @ self.m_loc
        f_pred, inflight = self.predicted_fill(ctx)
        self.f_hist.append((t, f_pred))
        self.f_settled.append((t, sc.fill_fraction(self.dst)))
        n_src = sc.particles_inside(self.src)
        if self.v3:
            st = self._step_v3(ctx, p_s, R_s, f_pred, inflight, n_src)
            if st is not None:
                return st
            p_t, R_cmd, m_t = self._cmd_pose
            return self._command(ctx, p_t, R_cmd, m_t, f_pred, inflight, R_s)
        if self.phase == "approach":
            self.theta_cmd = self.theta.at(t)
            if t >= self.t_carry_end:
                self.phase, self.t_phase = "tilt", t
        elif self.phase == "tilt":
            if self.n_src_tilt is None:
                self.n_src_tilt = n_src             # what sloshed out during the carry is not a stream
            # a stream: the source loses particles in the tilt phase near (>= theta_first - 25) the flow angle
            if self.flow_near_deg is not None:
                flowing = (n_src < self.n_src_tilt - max(3, 0.01 * self.N)
                           and self.theta_cmd >= self.theta_first - self.flow_near_deg) or self.t_flow is not None
            else:
                flowing = n_src < self.n_src0 - max(3, 0.01 * self.N)
            if flowing and self.t_flow is None:
                self.t_flow = t
                ctx.mark(skill=self.name, event="flow", theta=self.theta_cmd)
            rate = self.rate_hold if flowing else self.rate
            # not yet over the target (the arm lags): hold the tilt below the flow angle until the mouth arrives
            m_goal, _ = self.mouth.at(t)
            far = (not flowing and float(np.linalg.norm(m_goal + self.off_p * 0 - self.mouth_now)) * 1e3 > self.arrive_mm
                   and t < self.t_carry_end + 2.0)
            if far:
                rate = 0.0 if self.theta_cmd >= self.theta1 - 1e-6 else min(rate, self.rate)
                self.theta_cmd = min(self.theta1, self.theta_cmd + rate * ctx.dt)
            else:
                self.theta_cmd = min(self.tilt_max, self.theta_cmd + rate * ctx.dt)
            # the settled fill's rate over the last 0.3 s (the in-flight water is already in f_pred); the lead covers
            # the stream that still leaves the source while it tilts back
            hist = [(a, b) for a, b in self.f_settled if a >= t - 0.3]
            df = (hist[-1][1] - hist[0][1]) / max(hist[-1][0] - hist[0][0], 1e-3) if len(hist) > 2 else 0.0
            if f_pred + max(df, 0.0) * self.lead_s >= self.fill or (self.t_flow is not None and n_src <= 2):
                self.phase, self.t_phase = "back", t
                self.theta_back = U.ScalarTrack(self.theta_cmd)
                self.theta_back.add(t, self.back_T, 0.0)
                # the mouth stays over the target while the stream still runs (theta above the flow angle for the first
                # ~0.4 s of the tilt-back), then lifts clear: retreating at once put the tail of the stream on the near
                # rim (v3 seed 0: 33 particles outside during the tilt-back)
                self.mouth.add(t + (0.2 if self.retreat_at is None else self.retreat_at), 0.6,
                               p=self.mouth_goal + np.array([0, 0, 0.03]) - self.u * 0.02)
                ctx.mark(skill=self.name, event="stop", f_pred=f_pred, inflight=inflight, theta=self.theta_cmd, df=df)
            # spill guard
            out = self._outside(ctx)
            if self.spill_after_flow and self.t_flow is None:
                self.n_out0 = max(self.n_out0, out)   # slosh before the stream (carry): not the stream's spill; it
                                                      # must not slow the tilt (it held the tilt at 5 deg/s for 9 s)
            elif out > self.n_out0 + 2:
                self.n_out0 = out
                self.spills += 1
                self.rate = max(5.0, 0.7 * self.rate)
                # the inward shift is bounded (spill_max in total): unbounded, 30 spill events walked the mouth 30 cm
                # away from the cup and every later particle missed (seed 0)
                step = min(self.spill_step, max(0.0, self.spill_max - self.spill_shift))
                if step > 0:
                    self.spill_shift += step
                    self.mouth_goal = self.mouth_goal - self.u * step
                    self.mouth.shift_goal(-self.u * step, t, 0.4)
                ctx.mark(skill=self.name, event="spill", outside=out)
        elif self.phase == "back":
            self.theta_cmd = self.theta_back.at(t)
            if t >= self.theta_back.t_end + 0.3:
                ctx.blackboard["poured"] = True
                ctx.mark(skill=self.name, event="done", fill=sc.fill_fraction(self.dst), outside=self._outside(ctx))
                return Status.DONE
        # the target moved (bumped, or steadied by the other hand): the pour pose follows its rim (blended shift)
        d_c = sc.obj(self.dst)
        rim_now = np.asarray(d_c.base) + U.unit(d_c.axis) * self.rim_h
        drim = rim_now - self.rim0
        drim[2] = 0.0
        if float(np.linalg.norm(drim)) > 0.004 and self.phase != "back":
            self.mouth.shift_goal(drim, t, 0.4)
            self.mouth_goal = self.mouth_goal + drim
            self.rim0 = self.rim0 + drim
        m_t, _ = self.mouth.at(t)
        m_t = m_t + self.u * (self.stream_shift * max(0.0, self.theta_cmd - self.stream_from_deg) / 20.0)
        if self.lower_mouth:
            m_t = m_t - np.array([0.0, 0.0, self.lower_mouth * min(1.0, max(0.0, self.theta_cmd - self.lower_from_deg) / 15.0)])
        hang = self.hang.at(t)
        # closed loop on the measured mouth position and tilt (integrals, no stop-go)
        if self.ki > 0 or self.ki_tilt > 0:
            e_p = m_t - self.mouth_now
            # every tick (an 8 cm gate here left a steady 73-81 mm mouth error un-integrated: v3 seed 0, 10 % of the
            # stream beside the cup); the error's contribution is clipped instead
            if self.int_gate_m is not None:
                if float(np.linalg.norm(e_p)) < self.int_gate_m:
                    self.off_p = U.clip_norm(self.off_p + self.ki * ctx.dt * e_p, self.off_max)
            else:
                self.off_p = U.clip_norm(self.off_p + self.ki * ctx.dt * U.clip_norm(e_p, 0.05), self.off_max)
            if hang < 0.05:                       # once the commanded pose is upright-based (the hang faded out)
                e_th = math.radians(self.theta_cmd) - self.measured_tilt(R_s)
                self.off_th = float(np.clip(self.off_th + self.ki_tilt * ctx.dt * e_th, -self.tilt_off_max, self.tilt_off_max))
        p_in, R_in = U.grasp_transform(ctx, self.side, self.src)
        dR_in = R_in @ self.R_in0.T
        if self.recapture and (float(np.linalg.norm(p_in - self.p_in0)) > 0.008
                               or float(np.linalg.norm(U.rv(dR_in))) > math.radians(6.0)):
            # blend the grasp transform toward the measured in-hand pose (1 /s): no jump in the command
            k = min(1.0, 1.0 * ctx.dt)
            tgt_p = self.p_rel0 + (p_in - self.p_in0)
            tgt_R = dR_in @ self.R_rel0
            self.p_rel = self.p_rel + k * (tgt_p - self.p_rel)
            self.R_rel = U.ex(k * U.rv(tgt_R @ self.R_rel.T)) @ self.R_rel
        p_t, R_t = self.src_pose_for(math.radians(self.theta_cmd) + self.off_th, m_t + self.off_p, hang)
        p_h, R_h = U.wrist_from_object(p_t, R_t, self.p_rel, self.R_rel)
        sol = U.solve_arm(ctx, self.side, p_h, R_h, trunk=self.trunk, **self._ikw())
        tg = dict(sol.targets)
        if self.max_joint_rate:
            dq_max = self.max_joint_rate * ctx.dt
            for k_, v in sol.targets.items():
                i = ctx.cmd.index.get(k_)
                prev = self.q_prev.get(k_, float(ctx.cmd.targets[i]) if i is not None else v)
                tg[k_] = prev + float(np.clip(v - prev, -dq_max, dq_max))
            self.q_prev = tg
        U.apply_targets(ctx, tg)
        from .pinch import sync_driver
        sync_driver(ctx, self.side, p_h, R_h, sol)
        # anticipation for the holder's regulator: planned acceleration of the source's base
        h = 1.0 / 60.0
        pts = [self.src_pose_for(math.radians(self.theta_cmd), self.mouth.at(t + k * h)[0])[0] for k in (-1, 0, 1)]
        ctx.blackboard[f"a_planned_{self.src}"] = (pts[2] - 2 * pts[1] + pts[0]) / (h * h)
        ctx.blackboard["pour_state"] = {"phase": self.phase, "theta": self.theta_cmd, "f_pred": f_pred, "inflight": inflight,
                                        "tilt_meas": math.degrees(self.measured_tilt(R_s)), "off_th": math.degrees(self.off_th),
                                        "off_p_mm": (1e3 * self.off_p).round(1).tolist(), "ik_err_mm": 1e3 * float(getattr(sol, "pos_err_m", 0.0)),
                                        "mouth_err_mm": 1e3 * float(np.linalg.norm(m_t - self.mouth_now))}
        return Status.RUNNING


# ---- recipe (opt-in: Pour's defaults above are unchanged) ----------------------------------------------------------
# In both of the model under test's drink_water sessions the default Pour (the first behaviour, trunk allowed) knocked
# the bottle over within 2 s. The working pour is the v3 pour, final
# arguments of the drink_water chain (agents/adl/plans/bottle_pour.py: an official 94.1 at task version 2).
# Pour.recipe("bottle_to_cup", ...) builds exactly those arguments. Its preconditions (what the chain does before it;
# the recipe does not check them all):
#   * the source is held by grasp.Hold in the "<side>_hand" lane and the arm is free (Present / Lift steps over);
#   * the cap is off and away from the pour path;
#   * the target stands still on the table, held by the other hand: transport.steady_reach + Stabilise.recipe, and the
#     pour waits for blackboard["stabilised_<dst>"] held 0.2 s (events.held_for(lambda c: c.blackboard.get(...), 0.2));
#   * the steadying step has guard_trunk=True (the pour is arm-only: trunk False here; a leaning trunk dragged the cup);
#   * the pour direction: pour_az_deg is the world azimuth from the source toward the target (0 = toward +x, the
#     subject's right: a LEFT-hand pour into a cup on the right, the validated case); the recipe sets 180 for the right
#     hand (untested). The bottle's height over the rim, the mouth offset and the clearances are the skill's own
#     (mouth_offset [0.02, 0.025]: 2 cm in from the far rim, 2.5 cm above it; clear_rim_m 0.01 over the rim inside its
#     footprint + 8 mm; approach 8 cm above the pour pose).
# Pour sets blackboard["poured"] = True when done; Stabilise(release_flag="poured") lets go on it.
POUR_RECIPES = {
    "bottle_to_cup": {
        "v3": True, "trunk": False, "pour_az_deg": 0.0, "heading_deg": "auto", "back_retreat_m": 0.1, "near_deg": -3,
        "flow_rate": 90, "mouth_offset": [0.02, 0.025], "rate_deg_s": 22, "rate_hold_deg_s": 5, "tilt_max_deg": 115,
        "timeout_s": 45, "clear_rim_m": 0.01, "foot_margin_m": 0.008, "back_dir": "shoulder", "approach_up": 0.08,
        "spill_step": 0.004, "spill_max": 0.008,
        "ik_kw": {"w_center": 3e-4,
                  "center_joints": ["forearm_pron", "wrist_flex", "wrist_dev", "shoulder_rot", "clav_elev"]},
    },
}


def _pour_recipe(cls, side: str, src: str, dst: str, fill: float = 0.75, name: str = "bottle_to_cup", **overrides):
    """Pour with a named recipe's arguments (POUR_RECIPES); `overrides` replace any of them."""
    import copy
    if name not in POUR_RECIPES:
        raise ValueError(f"Pour recipe {name!r}: one of {sorted(POUR_RECIPES)}")
    kw = copy.deepcopy(POUR_RECIPES[name])
    if side == "R" and "pour_az_deg" not in overrides:
        kw["pour_az_deg"] = 180.0
    kw.update(overrides)
    return cls(side, src, dst, fill=fill, **kw)


Pour.recipe = classmethod(_pour_recipe)
