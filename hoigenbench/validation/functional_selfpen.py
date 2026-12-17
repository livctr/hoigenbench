"""Functional realism, group 3: raw self-penetration in natural cross-body reaches (hoigenbench.validation.functional).

Poses (collision-aware IK on the model: the arm links not meant to touch the trunk are kept 5 mm off its colliders, as
a person keeps the elbow forward and the arm clear of the side; a forearm laid across the belly at most 8 mm into them
(a light contact; press: 18 mm); the hand's depth is set by its target; then driven by the PD at default stiffness, 1.5 s
minimum-jerk, 1 s hold; contacts on), reached via the arm(s) lifted in front of the body first (`via_front`):
* hand on chest:          the right middle knuckle 15 mm off the sternum skin, the wrist 8 cm to its right (palm flat);
* hand to opposite shoulder: the right middle knuckle 15 mm off the front of the left shoulder's skin;
* forearm across belly:   the right elbow at the right flank and the wrist past the midline, 30 mm off the belly skin;
* arms crossed:           each hand's knuckle 15 mm off the opposite upper arm's lateral skin.
The 15 / 30 mm put the palm / forearm skin at or slightly into the trunk's skin (a natural light contact).
* press chest / press belly: the same hand-on-chest / forearm-across-belly targets 10 mm deeper: the tissue response
  (overlap, force) against the chest (15 mm) and belly (20 mm) references.
Overlaps count only geom pairs that can collide (functional.Rig.can_collide: a stand-in that collides through explicit
pairs alone is skipped against geoms it has no pair with), and each overlap is judged against the region it touches
(belly / lower trunk for Hips / Spine1 / Spine2, chest / shoulder for Chest or another arm).

Measured, over the hold: the raw overlap of every collider pair between the arm(s) and the trunk (Hips, Spine1,
Spine2, Chest) and between the two arms, by mj_geomDistance with no allowance subtracted (body pair, mm), the
self-collision allowance granted to that pair (its negative pair margin), the contact force on it, the depth the
benchmark logs for it (sim/contacts.py), and a skin-to-skin depth: the subject's skin posed rigidly with the links
(each vertex with its owning link; no skinning blend, so vertices within 12 cm of the reaching arm's shoulder joint
are left out), the deepest arm vertex inside the trunk's skin surface (signed distance by colliders.SkinSDF).

The IK starts from fixed seeds (the commanded via-front posture and two generic reach postures, SEEDS), not from
wherever the simulated arm settled; in the hand poses a solution must keep the non-touching links' skin within
CLEAR_SKIN_MM of the trunk's skin (the colliders are carved under the arm), and the lowest residual among those is
used (forearm poses: the lowest residual).

Also: a straight arm lowered from overhead in front of the body (abduction 10 deg, shoulder flexion 165 -> 60) must
not jam on the chest colliders (2026-11-13: SMPL-X v3 stopped at 79 deg with 600 N on Chest_c5).
"""
from __future__ import annotations


import mujoco
import numpy as np

from hoigenbench.validation.functional import HAND, TRUNK, Rig, check, ik

G = "Self-contact, raw overlap"
ARM_JOINTS = ["clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
              "wrist_flex", "wrist_dev"]
SIDE = {"R": "Right", "L": "Left"}


# ---- posed skin (rigid per link) -----------------------------------------------------------------------------------------
class PosedSkin:
    """The subject's skin (colliders.skin, T-pose, native frame) carried rigidly by the MuJoCo links: at qpos0 (the
    T-pose) the native-to-world transform is fitted to the link origins (Kabsch), each vertex is stored in its owner
    link's frame; pose() returns the vertices for the current state."""

    def __init__(self, rig: Rig):
        from hoigenbench.sim import colliders as C
        m = rig.m
        sk = C.skin(rig.sc.constants["subject"])
        self.F = sk["F"]
        owner = np.asarray(sk["owner"]).astype(str)
        names = {m.body(b).name: b for b in range(m.nbody)}
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        d.qpos[rig.sc.root_qadr:rig.sc.root_qadr + 7] = rig.d.qpos[rig.sc.root_qadr:rig.sc.root_qadr + 7]
        mujoco.mj_kinematics(m, d)
        A, B = [], []
        for j, p in sk["origin"].items():
            if j in names and j in owner:
                A.append(p)
                B.append(d.xpos[names[j]])
        A, B = np.array(A), np.array(B)
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        self.fit_rms_mm = float(np.sqrt(np.mean(np.sum((A @ R.T + (cb - ca @ R.T) - B) ** 2, axis=1))) * 1e3)
        Vw = sk["V"] @ R.T + (cb - ca @ R.T)
        self.body = np.full(len(Vw), -1)
        self.local = np.zeros_like(Vw)
        for i, o in enumerate(owner):
            b = names.get(o)
            if b is None and o:
                b = names.get(o.rstrip("0123456789") + "1") or names.get(o[:o.find("Hand") + 4] if "Hand" in o else o)
            if b is None:
                continue
            self.body[i] = b
            Rb = d.xmat[b].reshape(3, 3)
            self.local[i] = Rb.T @ (Vw[i] - d.xpos[b])
        self.owner = owner

    def pose(self, data) -> np.ndarray:
        V = np.full(self.local.shape, np.nan)
        ok = self.body >= 0
        R = data.xmat[self.body[ok]].reshape(-1, 3, 3)
        V[ok] = np.einsum("nij,nj->ni", R, self.local[ok]) + data.xpos[self.body[ok]]
        return V

    def ids(self, links) -> np.ndarray:
        return np.nonzero(np.isin(self.owner, list(links)))[0]

    def submesh_faces(self, links) -> np.ndarray:
        """Faces whose three vertices all belong to `links`."""
        keep = np.isin(self.owner, list(links))
        return self.F[keep[self.F].all(axis=1)]


def skin_depth(ps: PosedSkin, data, arm_links, trunk_links, exclude_near=None, radius: float = 0.12,
               boundary: float = 0.05) -> dict:
    """Deepest arm-skin vertex inside the trunk's skin (mm, >= 0) and how many vertices are inside. The trunk's skin
    is an open patch (holes at the neck, shoulders and hips) and the sign of a distance near a hole is unreliable, so
    arm vertices whose nearest trunk vertex lies within `boundary` of the patch's rim are left out, as are vertices
    within `radius` of the reaching arm's shoulder joint (no skinning blend there)."""
    from scipy.spatial import cKDTree
    from hoigenbench.sim.colliders import SkinSDF
    V = ps.pose(data)
    Ft = ps.submesh_faces(trunk_links)
    ai = ps.ids(arm_links)
    P = V[ai]
    if exclude_near is not None:
        P = P[np.linalg.norm(P - exclude_near, axis=1) > radius]
    if len(P) == 0 or len(Ft) == 0:
        return {"depth_mm": None, "n_inside": 0}
    e = np.sort(np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(uniq[cnt == 1])
    tv = np.unique(Ft)
    tree = cKDTree(V[tv])
    _, nn = tree.query(P)
    if len(rim):
        drim, _ = cKDTree(V[rim]).query(V[tv[nn]])
        P = P[drim > boundary]
    if len(P) == 0:
        return {"depth_mm": 0.0, "n_inside": 0, "n_checked": 0}
    sdf = SkinSDF(V, Ft)(P)
    return {"depth_mm": round(float(max(0.0, -sdf.min())) * 1e3, 1), "n_inside": int((sdf < 0).sum()),
            "n_checked": int(len(P))}


# ---- targets from the posed skin -------------------------------------------------------------------------------------------
def front_point(V, ids, centre, radius, axis=1) -> np.ndarray:
    """The skin vertex among ids within radius of centre that is furthest along +axis (front = +y)."""
    P = V[ids]
    P = P[np.linalg.norm(P - centre, axis=1) < radius]
    if len(P) == 0:
        return centre
    return P[np.argmax(P[:, axis])]


def lateral_point(V, ids, centre, radius, sign) -> np.ndarray:
    P = V[ids]
    P = P[np.linalg.norm(P - centre, axis=1) < radius]
    return P[np.argmax(sign * P[:, 0])] if len(P) else centre


def plan(rig: Rig, ps: PosedSkin, pose: str) -> tuple[dict, dict]:
    """IK targets {body: point} per side for a named pose, at the current (start) state."""
    V = ps.pose(rig.d)
    bp = rig.body_pos
    out: dict = {}
    if pose in ("hand_on_chest", "press_chest"):
        c = bp("Chest") + np.array([0.0, 0.0, 0.06])
        P = front_point(V, ps.ids(["Chest"]), c, 0.10)
        dy = 0.015 if pose == "hand_on_chest" else 0.005          # press: 10 mm deeper into the chest
        out["R"] = {"RightHandMiddle2": P + [0.0, dy, 0.0], "RightHand": P + [0.08, dy + 0.005, -0.03]}
    elif pose == "hand_to_opposite_shoulder":
        P = front_point(V, ps.ids(["LeftShoulder", "LeftArm"]), bp("LeftArm"), 0.07)
        out["R"] = {"RightHandMiddle2": P + [0.0, 0.015, 0.0]}
    elif pose in ("forearm_across_belly", "press_belly"):
        z = float(bp("Spine1")[2]) + 0.02
        P = front_point(V, ps.ids(["Spine1", "Spine2", "Hips"]), np.array([0.0, bp("Spine1")[1], z]), 0.12)
        y = float(P[1]) + (0.03 if pose == "forearm_across_belly" else 0.02)    # press: 10 mm deeper
        out["R"] = {"RightForeArm": np.array([0.13, y - 0.02, z + 0.01]), "RightHand": np.array([-0.10, y, z])}
    elif pose == "arms_crossed":
        for s, o, sg in (("R", "Left", -1), ("L", "Right", 1)):
            mid = 0.5 * (bp(f"{o}Arm") + bp(f"{o}ForeArm"))
            P = lateral_point(V, ps.ids([f"{o}Arm"]), mid, 0.08, sg)
            out[s] = {f"{SIDE[s]}HandMiddle2": P + [sg * 0.015, 0.01, 0.0]}
    else:
        raise KeyError(pose)
    info = {s: {b: np.round(p, 4).tolist() for b, p in t.items()} for s, t in out.items()}
    return out, info


POSES = ("hand_on_chest", "hand_to_opposite_shoulder", "forearm_across_belly", "arms_crossed", "press_chest",
         "press_belly")
PRESS = ("press_chest", "press_belly")
# the links each pose means to touch the trunk with (kept out of the IK's non-penetration term)
TOUCHING = {"hand_on_chest": ("Hand",), "press_chest": ("Hand",), "hand_to_opposite_shoulder": ("Hand",),
            "forearm_across_belly": ("ForeArm", "Hand"), "press_belly": ("ForeArm", "Hand"), "arms_crossed": ("Hand",)}


def region_ref(pair: str) -> str:
    """The tissue reference of the region a pair touches: the chest / shoulder (Chest, or another arm) or the belly /
    lower trunk (Hips, Spine1, Spine2)."""
    other = pair.split("-")[1] if "-" in pair else ""
    return "selfpen_belly_mm" if other in ("Hips", "Spine1", "Spine2") else "selfpen_chest_mm"


def _geoms(rig: Rig, links) -> np.ndarray:
    return rig.body_geoms(list(links))


FRONT = {"shoulder_flex": 55.0, "shoulder_abd": 25.0, "shoulder_rot": 10.0, "elbow_flex": 100.0, "forearm_pron": 40.0,
         "wrist_flex": 0.0, "wrist_dev": 0.0}
# extra IK seeds (deg): the hand brought in toward the body with the elbow out (palm on the chest / opposite side), and
# the forearm laid across the front low (elbow at the side); generic postures, the same for every subject
SEEDS = [{"shoulder_flex": 35.0, "shoulder_abd": 45.0, "shoulder_rot": 65.0, "elbow_flex": 130.0, "forearm_pron": -45.0},
         {"shoulder_flex": 15.0, "shoulder_abd": 0.0, "shoulder_rot": 60.0, "elbow_flex": 85.0, "forearm_pron": 70.0}]
CLEAR_SKIN_MM = 5.0


def _clear_skin_depth(rig: Rig, ps: PosedSkin, sol: dict, side: str, clear_links) -> float | None:
    """Deepest skin vertex of the non-touching arm links (upper arm; the forearm unless it touches) inside the trunk's
    skin, with the arm posed kinematically at an IK solution (mm; None if there is nothing to check)."""
    if not clear_links:
        return None
    import math as _m
    d = mujoco.MjData(rig.m)
    d.qpos[:] = rig.d.qpos
    for j, v in sol.items():
        d.qpos[rig.sc.joint_qadr[rig.jidx[j]]] = _m.radians(v)
    mujoco.mj_kinematics(rig.m, d)
    r = skin_depth(ps, d, list(clear_links), TRUNK, exclude_near=d.xpos[rig.m.body(f"{SIDE[side]}Arm").id])
    return r.get("depth_mm")


def via_front(rig: Rig, sides) -> None:
    """Fingers opened, then the arm(s) brought up in front of the body (shoulder flexion 55, abduction 25, elbow 100):
    a person reaching across the body lifts the hand forward first; a straight joint-space move from the hands on the
    thighs sweeps the forearm through the belly and jams it there (2026-11-13: 266 N on Spine1, the knuckle 33 cm
    short of the shoulder)."""
    from hoigenbench.validation.functional_motion import open_hands
    rig.move(open_hands(tuple(sides)), 0.3, hold=0.1)
    rig.move({f"{sd}_{k}": v for sd in sides for k, v in FRONT.items()}, 1.0, hold=0.3)


def measure_pose(rig: Rig, ps: PosedSkin, pose: str, T: float = 1.5, hold: float = 1.0) -> dict:
    rig.reset()
    targets, tinfo = plan(rig, ps, pose)
    via_front(rig, list(targets))
    targets, tinfo = plan(rig, ps, pose)           # the trunk may have moved: targets from the current skin
    sols, resid, seeds = {}, {}, {}
    trunk_g = _geoms(rig, TRUNK)
    touch_cl = -0.018 if pose in PRESS else -0.008     # a touching forearm: a light contact (press: 10 mm deeper)
    for s, tg in targets.items():
        joints = [f"{s}_{j}" for j in ARM_JOINTS]
        clear = [f"{SIDE[s]}{k}" for k in ("Arm", "ForeArm") if k not in TOUCHING[pose]]
        avoid = [(_geoms(rig, clear), trunk_g, 0.005)] if clear else []
        if "ForeArm" in TOUCHING[pose]:
            avoid.append((_geoms(rig, [f"{SIDE[s]}ForeArm"]), trunk_g, touch_cl))
        # Fixed IK seeds, not the simulated arm state: the commanded via-front posture (FRONT; the clavicles at their
        # start targets) and two generic reach postures (SEEDS). Each seed's solution is checked on the posed skin:
        # the links not meant to touch (the upper arm; the forearm unless it is the touching part) must stay within
        # CLEAR_SKIN_MM of the trunk's skin, the rule the IK applies to the colliders, which are carved under the arm
        # and so cannot enforce it at the flank (hand poses only). Among the solutions that keep it, the lowest
        # residual wins; if none does, the lowest residual (recorded). 2026-11-13: with the wrist-clear forearm the unseeded IK landed at
        # shoulder flexion -21 / abduction -8 / wrist flexion 42 (residual 20.7 mm, the upper arm's skin 33 mm into
        # the flank) instead of 31 / 45 / -1 (22.3 mm): a harness posture, not a contact change.
        base = {j: round(rig.target(j), 3) for j in joints if rig.has(j)}
        cand = []
        for si, extra in enumerate([{}] + SEEDS):
            seed = {**base, **{f"{s}_{k}": v for k, v in extra.items() if f"{s}_{k}" in base}}
            sol, r = ik(rig, tg, joints, avoid=avoid or None, q_init=seed)
            cd = _clear_skin_depth(rig, ps, sol, s, clear)
            cand.append({"seed_index": si, "seed": seed, "sol": sol, "resid_mm": round(r * 1e3, 1),
                         "clear_skin_depth_mm": cd})
        # the skin rule applies to the hand poses only: with the forearm laid across the belly the elbow is at the
        # flank by design (and a rigidly posed skin has no skinning blend there), so those take the lowest residual
        rule = "ForeArm" not in TOUCHING[pose]
        okc = [c for c in cand if not rule or c["clear_skin_depth_mm"] is None
               or c["clear_skin_depth_mm"] <= CLEAR_SKIN_MM]
        best = min(okc or cand, key=lambda c: c["resid_mm"])
        sols.update(best["sol"])
        seeds[s] = {"chosen": best["seed_index"], "clear_rule_applied": rule, "clear_rule_met": bool(okc),
                    "candidates": [{k: c[k] for k in ("seed_index", "resid_mm", "clear_skin_depth_mm")} for c in cand],
                    "seed_deg": best["seed"]}
        resid[s] = best["resid_mm"]
    sides = list(targets)
    arms = {s: [f"{SIDE[s]}{k}" for k in ("Arm", "ForeArm")] + HAND[SIDE[s]] for s in ("R", "L")}
    pairs = []
    for s in sides:
        for a in [f"{SIDE[s]}Arm", f"{SIDE[s]}ForeArm", f"{SIDE[s]}Hand"]:
            for t in TRUNK:
                pairs.append((a, t))
    if pose == "arms_crossed":
        for a in ("RightArm", "RightForeArm", "RightHand"):
            for b in ("LeftArm", "LeftForeArm", "LeftHand"):
                pairs.append((a, b))
    gs = {}
    for a, b in pairs:
        ga = _geoms(rig, [a] + ([x for x in HAND[a[:-4]] if x != a] if a.endswith("Hand") else []))
        gs[(a, b)] = (ga, _geoms(rig, [b] + ([x for x in HAND[b[:-4]] if x != b] if b.endswith("Hand") else [])))
    peak = {k: 0.0 for k in pairs}

    rig.move(sols, T)
    nh = int(round(hold / rig.dt / 25))
    for _ in range(nh):
        rig.step(25)
        for k, (ga, gb) in gs.items():
            ov, _ = rig.geom_overlap(ga, gb, 0.1)
            peak[k] = max(peak[k], ov)
    rows = []
    for (a, b), (ga, gb) in gs.items():
        ov, gp = rig.geom_overlap(ga, gb, 0.1)
        ea = [a] + (HAND[a[:-4]][1:] if a.endswith("Hand") else [])
        eb = [b] + (HAND[b[:-4]][1:] if b.endswith("Hand") else [])
        c = rig.contacts(ea, eb)
        lg = rig.logged(ea, eb)
        rows.append({"pair": f"{a}-{b}", "raw_overlap_mm": round(ov, 1), "peak_raw_overlap_mm": round(peak[(a, b)], 1),
                     "allowance_mm": round(rig.geom_pair_allowance(*gp), 1), "force_N": round(c["F"], 1),
                     "logged_mm": round(lg["logged_mm"], 1),
                     "geoms": [rig.m.geom(gp[0]).name, rig.m.geom(gp[1]).name] if gp[0] >= 0 else None})
    rows.sort(key=lambda r: -r["peak_raw_overlap_mm"])
    worst = rows[0]
    unres = max([r["peak_raw_overlap_mm"] for r in rows if r["force_N"] < 0.5] or [0.0])
    skin = {}
    for s in sides:
        sh = rig.body_pos(f"{SIDE[s]}Arm")
        skin[s] = skin_depth(ps, rig.d, arms[s], TRUNK, exclude_near=sh)
    if pose == "arms_crossed":
        Vd = skin_depth(ps, rig.d, arms["R"], [f"Left{k}" for k in ("Arm", "ForeArm")],
                        exclude_near=rig.body_pos("RightArm"))
        skin["R_vs_left_arm"] = Vd
    reached = {}
    for s, tg in targets.items():
        for b, p in tg.items():
            reached[b] = round(float(np.linalg.norm(rig.body_pos(b) - p)) * 1e3, 1)
    return {"targets": tinfo, "ik_seed_deg": seeds, "ik_residual_mm": resid, "target_error_mm": reached,
            "joints": {j: round(rig.q(j), 1) for j in sols}, "pairs": rows[:12], "worst": worst,
            "max_unresisted_overlap_mm": round(unres, 1), "skin": skin,
            "skin_depth_mm": max([v.get("depth_mm") or 0.0 for v in skin.values()])}


def arm_lowering(rig: Rig, target: float = 60.0) -> dict:
    rig.reset()
    rig.move({"R_shoulder_flex": 165.0, "R_shoulder_abd": 10.0, "R_shoulder_rot": 0.0, "R_elbow_flex": 130.0,
              "R_forearm_pron": 70.0, "R_wrist_flex": 0.0, "R_wrist_dev": 0.0}, 1.5, hold=0.3)
    rig.move({"R_elbow_flex": 0.0}, 1.0, hold=0.3)
    rig.move({"R_shoulder_flex": target}, 2.0, hold=0.5)
    ga, gb = rig.body_geoms(["RightArm"]), rig.body_geoms(["Chest", "Spine2"])
    ov, gp = rig.geom_overlap(ga, gb)
    return {"target_deg": target, "flex_deg": round(rig.q("R_shoulder_flex"), 1),
            "shortfall_deg": round(rig.q("R_shoulder_flex") - target, 1),
            "arm_trunk_N": round(rig.contacts(["RightArm"], ["Chest", "Spine2", "Spine1"])["F"], 1),
            "raw_overlap_mm": round(ov, 1),
            "geoms": [rig.m.geom(gp[0]).name, rig.m.geom(gp[1]).name] if gp[0] >= 0 else None,
            "hand_z": round(float(rig.body_pos("RightHand")[2]), 3)}


def run(variant: str = "smplx_v3", poses=POSES) -> dict:
    from hoigenbench.validation.functional import Ref
    rig = Rig(variant)
    ps = PosedSkin(rig)
    res = {"meta": rig.meta(), "skin_fit_rms_mm": round(ps.fit_rms_mm, 2), "poses": {}, "checks": []}
    C = res["checks"]
    for pose in poses:
        r = measure_pose(rig, ps, pose)
        res["poses"][pose] = r
        w = r["worst"]
        lbl = pose.replace("_", " ")
        region = region_ref(w["pair"])
        press = pose in PRESS
        C.append(check(f"selfpen.{pose}.raw_overlap", G,
                       (f"{lbl} (10 mm into the skin): the tissue gives like the body's" if press else
                        f"{lbl}: colliders overlap no more than tissue compresses"),
                       f"deepest raw collider overlap, arm vs trunk{' / other arm' if pose == 'arms_crossed' else ''} "
                       f"(no allowance subtracted; judged against the region touched: {w['pair']})",
                       w["peak_raw_overlap_mm"], "mm", region, "selfcol",
                       {"pair": w["pair"], "geoms": w["geoms"], "allowance_mm": w["allowance_mm"],
                        "force_N": w["force_N"], "logged_mm": w["logged_mm"], "target_error_mm": r["target_error_mm"]}))
        C.append(check(f"selfpen.{pose}.force", G, f"{lbl}: contact force on the deepest pair",
                       "normal force on the deepest-overlapping pair (reported: no human reference for the force at "
                       "this depth)", w["force_N"], "N", Ref(None, None, "N", "reported only", "no source [U]"),
                       "selfcol", {"pair": w["pair"]}))
        reach = max(r["target_error_mm"].values()) if r["target_error_mm"] else None
        C.append(check(f"selfpen.{pose}.reach", G, f"{lbl}: the reach gets there",
                       "largest distance of an IK target body (knuckle / wrist / elbow) from its target after the move "
                       "(a person reaches these poses; the overlap rows measure where the arm stops)", reach, "mm",
                       Ref(None, None, "mm", "distance left to the skin target: reported only (the IK keeps the "
                           "non-touching arm links 5 mm off the trunk, so a target it cannot reach that way is "
                           "missed)", "no reference (planner-limited)"), "selfcol",
                       {"target_error_mm": r["target_error_mm"], "ik_residual_mm": r["ik_residual_mm"]}))
        C.append(check(f"selfpen.{pose}.unresisted", G, f"{lbl}: overlapping colliders push back",
                       "deepest raw overlap on a pair carrying < 0.5 N (an allowance hides it)",
                       r["max_unresisted_overlap_mm"], "mm", "selfpen_unresisted_mm", "selfcol"))
        C.append(check(f"selfpen.{pose}.skin_depth", G, f"{lbl}: skin-to-skin depth is tissue-like",
                       "deepest arm skin vertex inside the trunk skin (skin posed rigidly with the links)",
                       r["skin_depth_mm"], "mm", region, "selfcol", r["skin"]))
    lo = arm_lowering(rig)
    res["arm_lowering"] = lo
    C.append(check("selfpen.arm_lowering.blocked", G, "A straight arm lowered in front of the body is not stopped by "
                   "the chest", "shoulder flexion reached minus the 60 deg target (abd 10, from overhead)",
                   lo["shortfall_deg"], "deg",
                   Ref(None, 3.0, "deg", "the arm reaches its target (within 3 deg): nothing in front of the chest "
                       "blocks it", "design target (people lower the arm in front of the body freely)",
                       kind="design", warn=(None, 6.0)), "selfcol", lo))
    return res


if __name__ == "__main__":
    import json
    import sys
    r = run(sys.argv[1] if len(sys.argv) > 1 else "smplx_v3")
    for c in r["checks"]:
        print(c["verdict"], c["id"], c["value"], c["unit"])
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}, indent=1, default=str)[:6000])
