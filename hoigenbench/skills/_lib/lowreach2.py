"""Two-hand (or one-hand) squat / hip-hinge low reach with keep-outs and palm vias (opt-in).

Extends standing.LowPosturePlanner / LowReach / Rise (hoigenbench/skills/standing.py, unchanged) for:
  * BOTH palms to their targets in one whole-body posture (feet planted, COM at the balance controller's reference,
    symmetric legs; spinal twist / side bend and extra arm joints optional), e.g. two hands holding a cloth edge low;
  * keep-outs: the arms / hands / trunk / head stay `ko_margin` clear of world capsules (`obst`, e.g. rungs, a tub rim,
    or a virtual no-go such as a hanging cloth) and of real scene geoms (`scene_geoms`, mj_geomDistance against the
    trunk's mesh hulls, which the capsule test does not see);
  * palm vias: the palms go through listed intermediate points (over a rim, back over a rung) instead of straight from
    where they hang;
  * an arm-only end correction (iterated: corr_iters) from the MEASURED posture (a whole-body re-plan from the measured
    pose moved hips / knees and pushed the palms further off).
Needs `body: {..., stance: standing, balance: v2}`. Evidence (hang_wet_shirt layout:
both palms 0.72 m high in front of an airer's end rung held 3 s, stance kept, 0 N on the airer, palm errors 2 / 16 mm).

    from hoigenbench.skills._lib import lowreach2 as LR2
    obst = LR2.capsules_from_geoms(ctx, ["rack_rung2", "rack_rung3", "rack_rail0", "rack_rail1"])
    down = LR2.LowReach2({"R": (0.36, -0.03, 0.72), "L": (0.0, -0.03, 0.72)}, obst=obst,
                         scene_geoms=("rack_rung3", "rack_rail0", "rack_rail1"), corr_iters=3, corr_period=0.6)
    ... (hold / grasp / release: the hand lanes are free; LowReach2 claims legs, trunk and both arms) ...
    up = LR2.Rise2()                    # back along the stored path (reverse = back up through the vias)

One hand with a via over a rim (fill_bathtub-type reach): LowReach2({"R": target}, via=[{"R": over_rim}], obst=...).
"""
from __future__ import annotations

import math

import numpy as np

from .. import standing as SS

SPINE_TWIST_LAT = ("Spine1_rot", "Spine2_rot", "Chest_rot", "Spine1_lat", "Spine2_lat", "Chest_lat")
KO_BODIES = ("RightArm", "RightForeArm", "RightHand", "LeftArm", "LeftForeArm", "LeftHand", "Chest", "Spine2", "Spine1",
             "Hips", "Head", "Neck")
ARM_PREFIX = ("R_shoulder", "R_elbow", "R_forearm", "R_wrist", "R_clav", "L_shoulder", "L_elbow", "L_forearm",
              "L_wrist", "L_clav")
RISE2_LEAN_MM = 10.0     # chosen: Rise2's forward lean; 10 mm kept the stance (margin >= 42 mm) after two-hand
                         # reaches to 0.72 m; standing's 25 mm is standing.RISE_LEAN_MM


def seg_dist(P0, P1, Q0, Q1):
    """Closest distances between the segments of row-paired arrays P (n, 3) and Q (n, 3)."""
    d1, d2, r = P1 - P0, Q1 - Q0, P0 - Q0
    a = np.einsum("ij,ij->i", d1, d1) + 1e-12
    e = np.einsum("ij,ij->i", d2, d2) + 1e-12
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    t = (b * s + f) / e
    t2 = np.clip(t, 0, 1)
    s = np.where(t != t2, np.clip((b * t2 - c) / a, 0, 1), s)
    return np.linalg.norm(P0 + d1 * s[:, None] - (Q0 + d2 * t2[:, None]), axis=1)


def capsules_from_geoms(ctx, names, box_scale: float = 1.2) -> list:
    """World capsules (p0, p1, r) for scene geoms by name, at the current state (ctx.obs mj_qpos): cylinders and
    capsules as they are; a box as a capsule along its longest axis with radius box_scale x its larger cross half-size."""
    import mujoco
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"])
    m, d = kin.m, kin.d
    out = []
    for n in names:
        g = m.geom(n).id
        c, R, sz, ty = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3), m.geom_size[g], int(m.geom_type[g])
        if ty in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            ax, h, r = R[:, 2], float(sz[1]), float(sz[0])
        elif ty == int(mujoco.mjtGeom.mjGEOM_BOX):
            k = int(np.argmax(sz))
            ax, h = R[:, k], float(sz[k])
            r = box_scale * float(max(sz[j] for j in range(3) if j != k))
        elif ty == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            ax, h, r = R[:, 2], 0.0, float(sz[0])
        else:
            raise ValueError(f"capsules_from_geoms: geom {n} type {ty} not supported (use scene_geoms)")
        out.append((c - ax * h, c + ax * h, r))
    return out


class KeepOutMixin:
    """Smooth keep-out for a LowPosturePlanner: the capsule / sphere colliders of `prefixes` bodies vs world capsules
    `obst` [(p0, p1, r)] (closed-form segment distance), and the mesh colliders of those bodies vs real scene geoms
    `scene_geoms` (mj_geomDistance, distmax 0.10 m). Residual: w x max(0, margin - clearance), the worst pair per
    obstacle."""

    def keepout_init(self, obst, prefixes, w=300.0, margin=0.008, scene_geoms=(), scene_all=False):
        m = self.m
        self.ko_sg_all = bool(scene_all)     # True: scene_geoms vs every listed body collider (capsules too), not only
                                             # the meshes (for walls / plates a capsule stand-in cannot model)
        self.ko_obst = [(np.asarray(a, float), np.asarray(b, float), float(r)) for a, b, r in obst]
        pre = tuple(prefixes)
        self.ko_g = [g for g in range(m.ngeom) if int(m.geom_type[g]) in (2, 3) and m.geom_contype[g]
                     and m.body(int(m.geom_bodyid[g])).name.startswith(pre)]
        self.ko_mg = [g for g in range(m.ngeom) if int(m.geom_type[g]) == 7 and m.geom_contype[g]
                      and m.body(int(m.geom_bodyid[g])).name.startswith(pre)]
        self.ko_sg = [m.geom(g).id if isinstance(g, str) else int(g) for g in scene_geoms]
        self.ko_w, self.ko_margin = float(w), float(margin)
        self.ko_r = np.array([m.geom_size[g][0] for g in self.ko_g])
        self.ko_h = np.array([m.geom_size[g][1] if int(m.geom_type[g]) == 3 else 0.0 for g in self.ko_g])
        self.ko_names = [m.geom(g).name for g in self.ko_g]

    def keepout_clear(self) -> np.ndarray:
        """Per obstacle (columns: obst..., then scene_geoms...) the clearance (m) of each capsule collider (rows; the
        scene-geom columns carry the mesh minimum in row 0, 1.0 elsewhere)."""
        d = self.d
        n = len(self.ko_g)
        cols = []
        if self.ko_obst and n:
            c = d.geom_xpos[self.ko_g]
            ax = d.geom_xmat[self.ko_g].reshape(-1, 3, 3)[:, :, 2]
            P0, P1 = c - ax * self.ko_h[:, None], c + ax * self.ko_h[:, None]
            for a, b, r in self.ko_obst:
                cols.append(seg_dist(P0, P1, np.repeat(a[None], n, 0), np.repeat(b[None], n, 0)) - self.ko_r - r)
        C = np.stack(cols, 1) if cols else np.zeros((max(n, 1), 0))
        if self.ko_sg:
            import mujoco
            ft = np.zeros(6)
            S = np.full((C.shape[0], len(self.ko_sg)), 1.0)
            gl = self.ko_mg + (self.ko_g if self.ko_sg_all else [])
            for k, sg in enumerate(self.ko_sg):
                S[0, k] = min([mujoco.mj_geomDistance(self.m, d, int(g), sg, 0.10, ft) for g in gl] or [1.0])
            C = np.concatenate([C, S], 1)
        return C

    def keepout_residual(self) -> list:
        if not self.ko_obst and not self.ko_sg:
            return []
        return list(self.ko_w * np.maximum(0.0, self.ko_margin - self.keepout_clear()).max(axis=0))

    def penetration(self):                       # the base planner's mj_collision term is off in these planners (w = 0)
        if self.clear and float(self.clear.get("w", 0.0)) > 0.0:
            return super().penetration()
        return 0.0, 0.0


class OneHandKO(KeepOutMixin, SS.LowPosturePlanner):
    """The standing one-hand planner plus keep-outs."""

    def __init__(self, ctx, side="R", mode="mixed", obst=(), ko_bodies=KO_BODIES, ko_w=300.0, ko_margin=0.008,
                 scene_geoms=(), arm_dofs=(), spine_dofs=(), scene_all=False):
        cl = {"w": 0.0, "self": False, "scene": False, "arm_dofs": tuple(arm_dofs), "spine_dofs": tuple(spine_dofs)}
        super().__init__(ctx, side, mode, clear=cl)
        self.keepout_init(obst, ko_bodies, ko_w, ko_margin, scene_geoms, scene_all)

    def palms(self) -> dict:
        return {self.side: self.palm()}

    def arm_idx(self) -> list:
        return [9, 10, 11] + [self.i_more + k for k, n in enumerate(self.names_more) if n.startswith(self.side + "_")]

    def residual(self, x, target, com_ap, w_hand=30.0, w_reg=0.05, x_nom=None):
        (t,) = target
        return np.r_[super().residual(x, t, com_ap, w_hand, w_reg, x_nom), self.keepout_residual()]


class TwoHandKO(KeepOutMixin, SS.LowPosturePlanner):
    """Both palms (R = the base planner's reaching arm, L = extra joints appended through the base planner's names_more) to
    their targets, plus keep-outs; optional soft M/L COM term (w_ml, reference = the start) and hand-orientation terms
    (orient {"R"/"L": {"w", "fingers": world dir, "normal": world palm normal}}; untested)."""

    def __init__(self, ctx, mode="mixed", obst=(), ko_bodies=KO_BODIES, ko_w=300.0, ko_margin=0.008, scene_geoms=(),
                 arm_dofs=(), spine_dofs=(), w_ml=0.0, orient=None, scene_all=False):
        self.arm2 = [f"L_{j}" for j in SS.LOW_ARM] + [f"L_{j}" for j in arm_dofs]
        cl = {"w": 0.0, "self": False, "scene": False, "arm_dofs": tuple(arm_dofs),
              "spine_dofs": tuple(self.arm2) + tuple(spine_dofs)}
        super().__init__(ctx, "R", mode, clear=cl)
        m = self.m
        self.hand2 = m.body("LeftHand").id
        self.w_ml = float(w_ml)
        self.anchor_x = float(self.anchor[0])
        self.ml_ref = float(self.d.subtree_com[self.hips][0] - self.anchor_x)
        self.orient = orient
        self.keepout_init(obst, ko_bodies, ko_w, ko_margin, scene_geoms, scene_all)

    def palm2(self) -> np.ndarray:
        return self.d.xpos[self.hand2] + self.d.xmat[self.hand2].reshape(3, 3) @ SS.PALM_LOCAL["L"]

    def palms(self) -> dict:
        return {"R": self.palm(), "L": self.palm2()}

    def com_ml(self) -> float:
        return float(self.d.subtree_com[self.hips][0] - self.anchor_x)

    def hand_axes(self, side):
        b = self.hand if side == "R" else self.hand2
        R = self.d.xmat[b].reshape(3, 3)
        return R[:, 0] * (-1.0 if side == "R" else 1.0), -R[:, 2]          # fingers, palm normal

    def arm_idx(self) -> list:
        n_r = len([n for n in self.names_more if n.startswith("R_")])
        return [9, 10, 11] + [self.i_more + k for k in range(n_r + len(self.arm2))]

    def residual(self, x, target, com_ap, w_hand=30.0, w_reg=0.05, x_nom=None):
        tR, tL = target
        r = list(super().residual(x, tR, com_ap, w_hand, w_reg, x_nom))
        r += list(w_hand * (self.palm2() - np.asarray(tL, float)))
        if self.w_ml:
            r.append(self.w_ml * (self.com_ml() - self.ml_ref))
        if self.orient:
            for s in ("R", "L"):
                o = self.orient.get(s)
                if not o:
                    continue
                f, nrm = self.hand_axes(s)
                if o.get("fingers") is not None:
                    r += list(o["w"] * (f - np.asarray(o["fingers"], float)))
                if o.get("normal") is not None:
                    r += list(o["w"] * (nrm - np.asarray(o["normal"], float)))
        return np.r_[r, self.keepout_residual()]


def solve(pl, targets: tuple, com_ap: float, x_init=None, w_hand=30.0, free=None) -> dict:
    """least_squares on the planner's residual; `free` = indices left free (the others frozen at the start: the
    arm-only correction)."""
    from scipy.optimize import least_squares
    lo, hi = pl.bounds()
    x0 = np.clip(pl.x0() if x_init is None else np.asarray(x_init, float), lo + 1e-6, hi - 1e-6)
    if free is not None:
        fz = [i for i in range(len(x0)) if i not in set(free)]
        lo, hi = lo.copy(), hi.copy()
        lo[fz], hi[fz] = x0[fz] - 1e-7, x0[fz] + 1e-7
    sol = least_squares(pl.residual, x0, bounds=(lo, hi), args=(targets, com_ap, w_hand), xtol=1e-10, ftol=1e-10,
                        max_nfev=600 if free is None else 300)
    pl.apply(sol.x)
    sides = list(pl.palms())
    pal = pl.palms()
    feet_err = max(float(np.linalg.norm(pl.d.xpos[b] - p0)) for b, p0, _ in pl.feet.values())
    cl = pl.keepout_clear() if (pl.ko_obst or pl.ko_sg) else np.array([[1.0]])
    return {"x": sol.x, "targets": pl.targets(sol.x), "palms": pal, "com_ap": pl.com_ap(), "feet_err_m": feet_err,
            "err_m": {s: float(np.linalg.norm(pal[s] - np.asarray(t, float))) for s, t in zip(sides, targets)},
            "clear_min_m": float(cl.min())}


class LowReach2(SS.LowReach):
    """Squat / hip hinge so that the palm centres reach `targets` ({"R": xyz, "L": xyz}, or one side alone) through
    the palm vias `via` (list of dicts with the same keys), feet planted, COM at the balance controller's reference,
    the arms / trunk kept out of `obst` / `scene_geoms`. Plans n_way postures along the palm polyline (each warm-started
    from the last), then one minimum-jerk sweep through them paced by joint-space arc length (as LowReach), then
    corr_iters arm-only corrections from the measured posture corr_period s apart (each corr_gain x the measured
    shortfall, clipped to corr_clip rad per joint: gain 1 / 0.6 s oscillated, 30 -> 137 mm in seed 3), DONE settle s
    after the last. The path is left for Rise2 (blackboard low_reach_path). T: the sweep's
    duration (default 1.6 s + 1.5 s/m of the longest palm polyline, LowReach's rule). Claims legs, trunk and the arms used;
    the hand lanes stay free (grasp / pinch / release run alongside)."""

    def __init__(self, targets: dict, via=(), T=None, n_way=12, settle=0.6, com_ap=None, mode="mixed", obst=(),
                 scene_geoms=(), ko_margin=0.008, ko_bodies=KO_BODIES, arm_dofs=("shoulder_rot",),
                 spine_dofs=SPINE_TWIST_LAT, w_ml=30.0, orient=None, correct=True, corr_iters=4,
                 corr_period=0.8, corr_clip=0.25, corr_gain=0.6, name="low_reach2", scene_all=False):
        self.sides = tuple(s for s in ("R", "L") if s in targets)
        if not self.sides:
            raise ValueError("LowReach2: targets needs 'R' and / or 'L'")
        super().__init__(self.sides[0], None, T, n_way, settle, com_ap, False, correct, name, corr_iters=corr_iters,
                         corr_clip=corr_clip, corr_period=corr_period, corr_mode="joint", corr_gain=corr_gain)
        self.targets2 = {s: np.asarray(targets[s], float) for s in self.sides}
        self.via = [{s: np.asarray(v[s], float) for s in self.sides} for v in via]
        self.mode, self.obst, self.scene_geoms = mode, list(obst), tuple(scene_geoms)
        self.pkw = dict(ko_margin=float(ko_margin), ko_bodies=tuple(ko_bodies), arm_dofs=tuple(arm_dofs),
                        spine_dofs=tuple(spine_dofs), scene_all=bool(scene_all))
        self.w_ml, self.orient = float(w_ml), orient
        self.claims = ("legs", "trunk") + tuple(f"{s}_arm" for s in self.sides)
        self.target = self.targets2[self.sides[0]]      # the base step(): corrections run when a target is set

    def planner(self, ctx):
        if len(self.sides) == 2:
            return TwoHandKO(ctx, self.mode, self.obst, scene_geoms=self.scene_geoms, w_ml=self.w_ml,
                             orient=self.orient, **self.pkw)
        return OneHandKO(ctx, self.sides[0], self.mode, self.obst, scene_geoms=self.scene_geoms, **self.pkw)

    def _com(self, ctx, pl) -> float:
        ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
        return float(self.com_ap_req) if self.com_ap_req is not None else (float(ref[0]) if ref is not None
                                                                           else pl.com_ap())

    def start(self, ctx):
        pl = self.planner(ctx)
        com_ap = self._com(ctx, pl)
        knots = [{s: v.copy() for s, v in pl.palms().items()}] + self.via + [self.targets2]
        seg = [max(float(np.linalg.norm(b[s] - a[s])) for s in self.sides) for a, b in zip(knots, knots[1:])]
        L = float(sum(seg))
        x = pl.x0()
        self.path, self.info_rows = [], []
        for k in range(1, self.n_way + 1):
            u, i = k / self.n_way * L, 0
            while i < len(seg) - 1 and u > seg[i]:
                u -= seg[i]
                i += 1
            a = min(u / max(seg[i], 1e-9), 1.0)
            tg = tuple((1 - a) * knots[i][s] + a * knots[i + 1][s] for s in self.sides)
            r = solve(pl, tg, com_ap, x_init=x)
            x = r["x"]
            self.path.append(r["targets"])
            self.info_rows.append({**{f"err{s}_mm": round(1e3 * r["err_m"][s], 1) for s in self.sides},
                                   "feet_mm": round(1e3 * r["feet_err_m"], 1), "com_ap": round(r["com_ap"], 4),
                                   "clear_mm": round(1e3 * r["clear_min_m"], 1)})
        self._x_final = x
        self.q_start = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.path[0]}
        self.path = [self.q_start] + self.path
        self.T_run = float(self.T) if self.T else 1.6 + 1.5 * L
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T_run
        self.final = self.info_rows[-1]
        ctx.blackboard["low_reach_path"] = self.path
        ctx.blackboard["low_reach_T"] = self.T_run
        self._s = None
        ctx.mark(skill=self.name, event="low_reach2_plan", com_ap=round(com_ap, 4), rows=self.info_rows,
                 targets={s: v.round(3).tolist() for s, v in self.targets2.items()}, T=round(self.T_run, 2))

    def _correction(self, ctx, q_cmd: dict) -> dict:
        """Arm-only: re-solve the arms (legs, root, trunk frozen at the measured posture) so the MEASURED palms reach
        their targets; returns the change from the measured arm joints, each clipped to corr_clip."""
        try:
            pl = self.planner(ctx)
            e0 = {s: float(np.linalg.norm(p - self.targets2[s])) for s, p in pl.palms().items()}
            r = solve(pl, tuple(self.targets2[s] for s in self.sides), self._com(ctx, pl), free=pl.arm_idx())
            meas = {n: float(pl.q0[pl.qa[n]]) for n in r["targets"]}
            dq = {n: float(np.clip(self.corr_gain * (r["targets"][n] - meas[n]), -self.corr_clip, self.corr_clip))
                  for n in r["targets"] if n in q_cmd and n.startswith(ARM_PREFIX)}
            ctx.mark(skill=self.name, event="low_reach2_correct", err_mm={s: round(1e3 * v, 1) for s, v in e0.items()},
                     dq_deg={k: round(math.degrees(v), 1) for k, v in dq.items() if abs(v) > 0.01})
            return dq
        except Exception as ex_:                                # noqa: BLE001 (no correction rather than no reach)
            ctx.mark(skill=self.name, event="low_reach2_correct", error=repr(ex_)[:160])
            return {}

    def _correction_palm(self, ctx, q_cmd: dict) -> dict:      # corr_mode "palm" is not used here
        return self._correction(ctx, q_cmd)


class Rise2(SS.Rise):
    """standing.Rise after a LowReach2: back along the stored path (so back up through the vias), claiming both arms; the
    forward lean over the second half of the rise is RISE2_LEAN_MM (10 mm) by default."""

    def __init__(self, T=None, settle=0.6, lean_mm: float = RISE2_LEAN_MM, sides=("R", "L"), name="rise2"):
        super().__init__("R", T, settle, False, lean_mm, name)
        self.claims = ("legs", "trunk") + tuple(f"{s}_arm" for s in sides)
