"""Functional realism, group 4: sitting out of sample and the seat-tissue scope (hoigenbench.validation.functional).

Seated load split (where the body's weight reaches the chair and the floor; classification as in
hoigenbench.validation.seat_load: buttocks = the pelvis link on the seat pan, thighs = thigh links on the pan, feet =
floor, backrest = the back geom or trunk links), in % of body weight, after a 3 s settle:
* drink_water's 0.40 m seat (the calibration point: seat tissue and start sink were tuned here on SMPL-X neutral);
* a 0.36 m seat (out of sample: the pose solver re-poses the body for it), against Drummond 1982's balanced upright
  sitting (41 / 42 % on the seat, 17 % feet derived);
* a 0.44 m seat, above SMPL-X neutral's 42.5 cm popliteal height: reported only (Drummond's posture does not apply);
* the posterior pelvic tilt at the settled 0.40 m start vs standing (the T-pose pelvis), against Endo 2012 (+18.3 deg);
* a forward lean of the spine (+15 deg over Spine1 / Spine2 / Chest, both arms lifted to the free pose so that they
  do not brace on the thighs; compared with the same arms-free posture upright): buttocks' share must fall and the
  feet's rise. (The same lean commanded at the hips is reported too: it lifts the legs instead.)

Seat-tissue scope: the pelvis' and thighs' soft tissue (contact_model.SEAT_TISSUE_V3, solref 0.05) and
its logging allowance belong to the seat pan alone. Measured on contacts the benchmark actually makes:
* the pelvis pushed into the backrest (the settled body shifted 5 cm back, 2 s settle);
* the thigh driven up into the table's underside (right arm lifted off the thigh, hip flexion target 132 deg; on
  SMPL-X v3 the knee end of the shin meets the underside first, at hip flexion 102.5 deg, so no thigh contact occurs
  and the check reads "not measured");
* the 0.2 kg cup resting on the exposed thigh (dropped 10 cm);
for each: the solref MuJoCo combined for those contacts (must not be the tissue's), and raw minus logged depth (the
log must record the full depth).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.validation.functional import Rig, check

G = "Sitting, out of sample"
GT = "Seat tissue scope"
DRUMMOND = {"buttocks": 41.0, "thighs": 42.0, "feet": 18.0}


def split(rig: Rig) -> dict:
    """Seated load split now (classification of hoigenbench.validation.seat_load.measure)."""
    import mujoco
    m, d = rig.m, rig.d
    hips = m.body("Hips").id
    human = set()
    for b in range(m.nbody):
        a = b
        while a > 0 and a != hips:
            a = m.body_parentid[a]
        if a == hips:
            human.add(b)
    seat_g = {m.geom("chair_seat").id} if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "chair_seat") >= 0 else set()
    out = {"buttocks": 0.0, "thighs": 0.0, "backrest": 0.0, "feet": 0.0, "hands_on_thighs": 0.0, "other": 0.0}
    sink = {"buttocks": 0.0, "thighs": 0.0}
    f6 = np.zeros(6)
    E, ge = rig.sc.entities, rig.sc.geom_entity
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        mujoco.mj_contactForce(m, d, i, f6)
        fn = float(f6[0])
        h1, h2 = b1 in human, b2 in human
        if h1 and h2:
            n1, n2 = m.body(b1).name, m.body(b2).name
            if ("Hand" in n1 and n2.endswith("Leg")) or ("Hand" in n2 and n1.endswith("Leg")):
                out["hands_on_thighs"] += fn
            continue
        if not (h1 or h2):
            continue
        hb, og = (b1, c.geom2) if h1 else (b2, c.geom1)
        hn = m.body(hb).name
        on = E[ge[og]] if ge[og] >= 0 else m.body(m.geom_bodyid[og]).name
        if on == "floor":
            out["feet" if hn.endswith(("Foot", "ToeBase")) else "other"] += fn
        elif on == "chair":
            if og in seat_g and hn == "Hips":
                out["buttocks"] += fn
                sink["buttocks"] = max(sink["buttocks"], -float(c.dist))
            elif og in seat_g and hn.endswith("Leg"):
                out["thighs"] += fn
                sink["thighs"] = max(sink["thighs"], -float(c.dist))
            elif og not in seat_g and not hn.endswith("Leg"):
                out["backrest"] += fn
            else:
                out["other"] += fn
        else:
            out["other"] += fn
    W = float(sum(m.body_mass[b] for b in human)) * 9.81
    pct = {k: round(100 * v / W, 1) for k, v in out.items()}
    return {"N": {k: round(v, 1) for k, v in out.items()}, "pct": pct, "body_weight_N": round(W, 1),
            "supports_pct": round(sum(pct[k] for k in ("buttocks", "thighs", "backrest", "feet", "other")), 1),
            "sink_mm": {k: round(v * 1e3, 1) for k, v in sink.items()}}


def pelvis_tilt(rig: Rig) -> float:
    """Posterior pelvic tilt (deg) relative to the standing pelvis: the pitch of the Hips link's up axis (local z)
    backwards (-y; the subject faces +y). The standing reference is body.WORLD_FROM_NATIVE (the T-pose orientation,
    up axis vertical), the frame the pose solver tilts from (poses.py `pelvis(tilt)`); the model's qpos0 is the posed
    start, not the T-pose, so it is not the reference."""
    u = rig.body_mat("Hips")[:, 2]
    return float(np.degrees(np.arctan2(-u[1], u[2])))


def settled_split(variant: str, seat: float | None = None, seconds: float = 3.0) -> dict:
    rig = Rig(variant, seat=seat)
    rig.reset()
    rig.run(seconds)
    s = split(rig)
    s["pelvis_tilt_settled_deg"] = round(pelvis_tilt(rig), 1)
    s["seat_height_m"] = seat if seat is not None else rig.sc.constants["chair"]["z_seat"]
    s["pose"] = {k: rig.sc.pose_info.get(k) for k in ("hip_flexion_deg", "pelvis_tilt_deg")}
    s["hip_flex_deg"] = round(rig.q("R_hip_flex"), 1)
    return s


def lean_split(variant: str, spine_deg: float = 15.0) -> dict:
    """Forward lean by spine flexion (Spine1 / Spine2 / Chest +spine_deg/3 each), arms free. (A lean commanded at the
    hips lifts the legs instead: +12 deg of hip flexion on SMPL-X v3 took the feet off the floor, 0 N, and put 73 % on
    the buttocks: the free pelvis does not tip forward on the seat tissue while the legs are lighter to rotate.)"""
    from hoigenbench.validation.functional_motion import chest_pitch, free_arms
    rig = Rig(variant)
    rig.reset()
    rig.move(free_arms(("R", "L")), 1.0, hold=1.5)
    up = split(rig)
    p0 = chest_pitch(rig)
    rig.move({a: rig.target(a) + spine_deg / 3 for a in ("Spine1_flex", "Spine2_flex", "Chest_flex")}, 1.0, hold=2.0)
    lean = split(rig)
    return {"spine_deg": spine_deg, "chest_pitch_change_deg": round(chest_pitch(rig) - p0, 1),
            "arms_free_upright": up, "lean": lean,
            "delta_pct": {k: round(lean["pct"][k] - up["pct"][k], 1) for k in ("buttocks", "thighs", "feet")}}


def hip_lean_split(variant: str, hip_deg: float = 12.0) -> dict:
    """The same lean commanded at the hips (reported: which segment rotates)."""
    from hoigenbench.validation.functional_motion import chest_pitch, free_arms
    rig = Rig(variant)
    rig.reset()
    rig.move(free_arms(("R", "L")), 1.0, hold=1.5)
    up = split(rig)
    p0 = chest_pitch(rig)
    rig.move({"R_hip_flex": rig.target("R_hip_flex") + hip_deg, "L_hip_flex": rig.target("L_hip_flex") + hip_deg}, 1.0,
             hold=2.0)
    lean = split(rig)
    return {"hip_deg": hip_deg, "chest_pitch_change_deg": round(chest_pitch(rig) - p0, 1),
            "foot_z_change_mm": None, "lean": lean,
            "delta_pct": {k: round(lean["pct"][k] - up["pct"][k], 1) for k in ("buttocks", "thighs", "feet")}}


def model_scope(rig: Rig) -> dict:
    """Static: geoms and explicit pairs carrying the seat tissue's solref, and how many of them touch anything but the
    seat pan (pairs whose other geom is not chair_seat; tissue geoms collide with everything)."""
    import mujoco
    m = rig.m
    tsr = _tissue_solref()
    seat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "chair_seat")
    g_soft = [g for g in range(m.ngeom) if abs(float(m.geom_solref[g, 0]) - tsr) < 1e-9
              and (m.geom_contype[g] or m.geom_conaffinity[g])]
    p_soft = [p for p in range(m.npair) if abs(float(m.pair_solref[p, 0]) - tsr) < 1e-9]
    p_off = [p for p in p_soft if seat not in (int(m.pair_geom1[p]), int(m.pair_geom2[p]))]
    return {"colliding_geoms_with_tissue_solref": len(g_soft), "tissue_pairs": len(p_soft),
            "tissue_pairs_not_on_seat_pan": len(p_off),
            "geom_names": [m.geom(g).name for g in g_soft[:8]]}


# ---- tissue scope -----------------------------------------------------------------------------------------------------
def _tissue_solref() -> float:
    from hoigenbench.sim.contact_model import SEAT_TISSUE_V3
    return float(SEAT_TISSUE_V3["solref"].split()[0])


def _scope(rig: Rig, ents_a, ents_b, geom_filter=None, seconds: float = 2.0, every: int = 10,
           split_geom: str | None = None) -> dict:
    """Over `seconds`: max raw depth, max (raw - logged) of these pairs, the contacts carrying the tissue solref.
    split_geom: a geom of an entity in ents_b logged as its own entity (e.g. chair_back apart from the seat pan), so
    the benchmark's own ContactAggregator reports that geom's depth alone."""
    import mujoco
    from hoigenbench.sim.contacts import ContactAggregator
    m, d = rig.m, rig.d
    tsr = _tissue_solref()
    ents = list(rig.sc.entities)
    ge = np.asarray(rig.sc.geom_entity).copy()
    eb = list(ents_b)
    if split_geom is not None:
        ents.append(split_geom)
        ge[m.geom(split_geom).id] = len(ents) - 1
        eb = [split_geom]
    agg = ContactAggregator(m, ge, rig.sc.geom_group, ents)
    A = {ents.index(e) for e in ents_a}
    B = {ents.index(e) for e in eb}
    raw = gap = Fmax = 0.0
    n_soft = n_all = 0
    for _ in range(int(seconds / rig.dt / every)):
        rig.step(every)
        for i in range(d.ncon):
            c = d.contact[i]
            ea, eb_ = ge[c.geom1], ge[c.geom2]
            if not ((ea in A and eb_ in B) or (ea in B and eb_ in A)) or c.efc_address < 0:
                continue
            if geom_filter is not None and not geom_filter(c):
                continue
            n_all += 1
            n_soft += int(abs(float(c.solref[0]) - tsr) < 1e-6)
            Fmax = max(Fmax, float(d.efc_force[c.efc_address]))
        agg.begin()
        agg.add_step(m, d)
        tc = agg.finish()
        for k in range(len(tc)):
            a, b = int(tc.a[k]), int(tc.b[k])
            if (a in A and b in B) or (a in B and b in A):
                raw = max(raw, float(tc.depth_raw[k]) * 1e3)
                gap = max(gap, float(tc.depth_raw[k] - tc.depth[k]) * 1e3)
    return {"max_raw_mm": round(raw, 2), "max_unlogged_mm": round(gap, 2), "max_contact_force_N": round(Fmax, 1),
            "contacts_seen": n_all, "contacts_with_tissue_solref": n_soft}


def pelvis_backrest(rig: Rig) -> dict:
    import mujoco
    m, d = rig.m, rig.d
    rig.reset()
    d.qpos[rig.sc.root_qadr + 1] -= 0.05
    mujoco.mj_forward(m, d)
    r = _scope(rig, ["Hips", "RightLeg", "LeftLeg"], ["chair"], split_geom="chair_back")
    r["root_shift_mm"] = round(float(d.qpos[rig.sc.root_qadr + 1] - rig.qpos0[rig.sc.root_qadr + 1]) * 1e3, 1)
    return r


def thigh_table(rig: Rig) -> dict:
    from hoigenbench.validation.functional_motion import FREE_ARM
    rig.reset()
    rig.move(FREE_ARM, 1.0, hold=0.3)
    rig.set_target("R_hip_flex", 132.0)
    rig.set_target("R_knee_flex", 90.0)
    r = _scope(rig, ["RightLeg"], ["table"], seconds=2.5)
    r["hip_flex_deg"] = round(rig.q("R_hip_flex"), 1)
    return r


def cup_on_thigh(rig: Rig) -> dict:
    from hoigenbench.validation.functional_support import drop
    r = drop(rig, "thigh", T=1.0)
    if "error" in r:
        return r
    s = _scope(rig, ["cup"], ["RightLeg"], seconds=0.5)
    return {"drop": {k: r.get(k) for k in ("peak_force_N", "max_raw_depth_mm", "rest_raw_depth_mm",
                                           "separations_after_touch", "still_on_target")}, **s}


def run(variant: str = "smplx_v3") -> dict:
    res = {"checks": []}
    C = res["checks"]
    base = settled_split(variant)
    res["seat_040"] = base
    lo = settled_split(variant, seat=0.36)
    res["seat_036"] = lo
    hi = settled_split(variant, seat=0.44)
    res["seat_044"] = hi
    from hoigenbench.validation.functional import Ref
    for k in ("buttocks", "thighs", "feet"):
        C.append(check(f"seat.split_040.{k}", G, f"Seated load on the {k} at drink_water's 0.40 m seat (calibrated)",
                       f"{k} share of body weight after a 3 s settle (seat tissue tuned here on SMPL-X neutral)",
                       base["pct"][k], "% BW", f"seat_{k}_pct", "tissue", {"N": base["N"][k]}))
        C.append(check(f"seat.split_036.{k}", G, f"Seated load on the {k} at a 0.36 m seat (out of sample)",
                       f"{k} share of body weight after a 3 s settle at a 0.36 m seat", lo["pct"][k], "% BW",
                       f"seat_{k}_pct", "tissue", {"N": lo["N"][k], "pose": lo["pose"]}))
        C.append(check(f"seat.split_044.{k}", G, f"Seated load on the {k} at a 0.44 m seat (above popliteal height)",
                       f"{k} share of body weight at a 0.44 m seat: above SMPL-X neutral's 42.5 cm popliteal height, "
                       "where Drummond's posture (feet supported, thighs level) does not apply: reported only",
                       hi["pct"][k], "% BW", Ref(None, None, "% BW", "no reference above popliteal height (reported "
                                                 "only)", "Drummond 1982 does not apply"), "tissue",
                       {"N": hi["N"][k], "pose": hi["pose"]}))
    C.append(check("seat.posture.pelvis_tilt", G, "The seated pelvis tilts back from standing as people's do",
                   "posterior pelvic tilt at the settled 0.40 m start relative to the standing (T-pose) pelvis",
                   base["pelvis_tilt_settled_deg"], "deg", "sit_pelvis_tilt_deg", "tissue",
                   {"pose_solver_tilt_deg": base["pose"].get("pelvis_tilt_deg"),
                    "definition": "Hips up-axis pitch backwards minus its T-pose pitch; Endo 2012: radiographic "
                                  "pelvic tilt, sitting minus standing"}))
    ln = lean_split(variant)
    res["lean"] = ln
    res["hip_lean"] = hip_lean_split(variant)
    from hoigenbench.validation.functional import Ref
    C.append(check("seat.lean.buttocks_shift", G, "Leaning forward moves load off the buttocks",
                   "change of the buttocks' share, 15 deg forward lean of the spine (arms free, vs upright)",
                   ln["delta_pct"]["buttocks"], "points",
                   Ref(None, -2.0, "points", "a forward lean unloads the ischia (direction only; magnitudes await the "
                       "references verifier)", "expectation (Drummond 1982 posture series to be confirmed)",
                       warn=(None, 0.0)), "tissue", ln["delta_pct"]))
    C.append(check("seat.lean.feet_shift", G, "Leaning forward moves load onto the feet",
                   "change of the feet's share, 15 deg forward lean of the spine (arms free, vs upright)",
                   ln["delta_pct"]["feet"], "points",
                   Ref(1.0, None, "points", "a forward lean loads the feet (direction only)", "expectation",
                       warn=(0.0, None)), "tissue", ln["delta_pct"]))
    rig = Rig(variant, objects=("cup",))
    res["meta"] = rig.meta()
    ms = model_scope(rig)
    res["model_scope"] = ms
    C.append(check("seat.scope.model", GT, "Seat tissue is restricted to the seat pan in the compiled model",
                   "colliding geoms with the tissue solref (they would meet everything) + tissue pairs whose other "
                   "geom is not the seat pan", ms["colliding_geoms_with_tissue_solref"] + ms["tissue_pairs_not_on_seat_pan"],
                   "geoms + pairs", "tissue_scope_solref", "tissue", ms))
    pb = pelvis_backrest(rig)
    tt = thigh_table(rig)
    ct = cup_on_thigh(rig)
    res["scope"] = {"pelvis_backrest": pb, "thigh_table": tt, "cup_on_thigh": ct}
    for name, r, lbl in (("pelvis_backrest", pb, "the pelvis against the backrest"),
                         ("thigh_table", tt, "the thigh against the table's underside"),
                         ("cup_on_thigh", ct, "the cup resting on the thigh")):
        seen = r.get("contacts_seen", 0)
        nm = None if seen else "no such contact occurred"
        C.append(check(f"seat.scope.{name}.solref", GT, f"Seat tissue is not applied to {lbl}",
                       "contacts (sampled every 20 ms) that carry the seat tissue's solref", r.get(
                           "contacts_with_tissue_solref"), "contacts", "tissue_scope_solref", "tissue", r,
                       not_measured=nm))
        if name != "cup_on_thigh":
            C.append(check(f"seat.scope.{name}.logged", GT, f"The log records the full depth of {lbl}",
                           "max (raw - logged) depth of those contacts", r.get("max_unlogged_mm"), "mm",
                           "tissue_scope_logged_mm", "tissue", r, not_measured=nm))
    if "drop" in ct:
        C.append(check("seat.scope.cup_on_thigh.rest_depth", GT, "A cup resting on the thigh sinks like on skin",
                       "raw depth of the cup in the thigh at rest", ct["drop"]["rest_raw_depth_mm"], "mm",
                       "drop_rest_depth_thigh_mm", "tissue", ct,
                       not_measured=None if ct["drop"]["still_on_target"] else "the cup slid off the thigh"))
    return res


if __name__ == "__main__":
    import json
    import sys
    r = run(sys.argv[1] if len(sys.argv) > 1 else "smplx_v3")
    for c in r["checks"]:
        print(c["verdict"], c["id"], c["value"], c["unit"], c.get("not_measured", ""))
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}, indent=1, default=str)[:5000])
