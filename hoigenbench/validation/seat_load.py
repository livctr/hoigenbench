"""Seated load split at drink_water's start: how the body's weight reaches the chair and the floor.

    .venv/bin/python -m hoigenbench.validation.seat_load [--subject smplx/v1_1/neutral] [--seconds 3]
    # -> results/body_v3/smplx/seat_load.json (evidence page, Q1)

drink_water's scene without its objects (table, chair, the subject in task.yaml's initial pose), settled for
`seconds` holding the initial PD targets with the benchmark's physics step. Then the contact normal forces, summed by
where they act: buttocks (the pelvis link on the seat pan), thighs (thigh links on the pan), backrest, feet (floor),
hands (resting on the thighs: arm weight passed to the legs, not a support of the body), anything else; in N and in
% of body weight (model mass x g).

Soft tissue: under contact v3 the pelvis and thighs sit on soft tissue (hoigenbench.sim.contact_model.SEAT_TISSUE_V3);
sink_mm reports how deep the buttocks / thighs / feet stand in the pan / floor after the settle.

Reference (seated pressure mapping, balanced upright sitting, feet supported): Drummond et al. 1982, J Bone Joint Surg
Am 64:1034-1039: about 83 % of body weight on the seat, ~18 % under each ischial tuberosity, 21 % under each thigh, 5 %
at the sacrum / coccyx. The pelvis link carries the ischial and sacral regions here, so its share compares with ~41 %,
the thighs' with ~42 %; the feet's ~17 % is derived (100 - seat), not reported.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "body_v3" / "smplx" / "seat_load.json"
REFERENCE = {"source": "Drummond et al. 1982, J Bone Joint Surg Am 64:1034 (pressure mapping, balanced sitting, feet "
                       "supported)",
             "pct_body_weight": {"seat (buttocks + thighs)": 83.0, "buttocks (ischial tuberosities + sacrum/coccyx)": 41.0,
                                 "thighs": 42.0, "feet (derived: 100 - seat; not reported by Drummond)": 17.0}}


def _tissue() -> dict:
    from hoigenbench.sim import contact_model as cm
    return {"links": list(cm.SEAT_TISSUE_LINKS), **cm.SEAT_TISSUE_V3,
            "buttocks": getattr(cm, "SEAT_TISSUE_BUTTOCKS_V3", None), "start_sink_m": cm.SEAT_SINK_M,
            "sink_reference": "healthy adults: ischial soft-tissue compression 21.4 mm (16.5 mm non-obese; Al-Dirini et "
                              "al. 2015), 17.7 +- 4.8 mm muscle + 4.3 mm fat (Al-Dirini 2017); Sonenblum's 39.1 -> "
                              "16.2 mm is a wheelchair-user cohort"}


def measure(subject: dict | None = None, seconds: float = 3.0, seat: float | None = None) -> dict:
    import mujoco
    from hoigenbench.sim.env import physics_step, settle
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    ov: dict = {"scene": {"objects": []}}
    if subject:
        ov["subject"] = dict(subject)
    if seat is not None:
        furn = copy.deepcopy(task.spec["scene"]["furniture"])
        for it in furn:
            if it.get("type") == "chair":
                it["params"] = {**it.get("params", {}), "seat_height": float(seat)}
        ov["scene"]["furniture"] = furn
    sc = build_scene(task, overrides=ov)
    m = sc.model
    q, v, c = settle(sc, seconds)
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, c
    # one benchmark physics step (root gravity compensation cancelled, as in every run), then read its contact forces;
    # a bare mj_forward would leave the links' gravcomp on the free root and under-report the supports (~58 %)
    physics_step(m, d, sc.root_dof, sc.hooks, 1)
    hips = m.body("Hips").id
    chair = next((f for f in sc.spec.get("scene", {}).get("furniture", []) if f.get("type") == "chair"), {})
    seat_h = (chair.get("params") or {}).get("seat_height")
    human = set()
    for b in range(m.nbody):
        a = b
        while a > 0 and a != hips:
            a = m.body_parentid[a]
        if a == hips:
            human.add(b)
    ent = {g: (sc.geom_entity[g] if hasattr(sc, "geom_entity") else None) for g in range(m.ngeom)}
    names = list(getattr(sc, "entities", []) or [])
    f6 = np.zeros(6)
    out = {"buttocks": 0.0, "thighs": 0.0, "backrest": 0.0, "feet": 0.0, "hands_on_thighs": 0.0, "other_support": 0.0}
    sink = {"buttocks": 0.0, "thighs": 0.0, "feet": 0.0}

    def what(g):
        e = ent.get(g)
        if e is not None and 0 <= int(e) < len(names):
            return names[int(e)]
        return m.body(m.geom_bodyid[g]).name
    for i in range(d.ncon):
        con = d.contact[i]
        b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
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
        hb, og = (b1, con.geom2) if h1 else (b2, con.geom1)
        hn, on = m.body(hb).name, what(og)
        if "floor" in on:
            out["feet" if hn.endswith(("Foot", "ToeBase")) else "other_support"] += fn
            if hn.endswith(("Foot", "ToeBase")):
                sink["feet"] = max(sink["feet"], -float(con.dist))
        elif "chair" in on:
            z = float(con.pos[2])
            seat_z = float(seat_h or 0.0)
            if hn.startswith(("Spine", "Chest")) or (seat_z and z > seat_z + 0.08 and not hn.endswith("Leg")):
                out["backrest"] += fn
            elif hn == "Hips":
                out["buttocks"] += fn
                sink["buttocks"] = max(sink["buttocks"], -float(con.dist))
            elif hn.endswith("Leg"):
                out["thighs"] += fn
                sink["thighs"] = max(sink["thighs"], -float(con.dist))
            else:
                out["other_support"] += fn
        else:
            out["other_support"] += fn
    W = float(sum(m.body_mass[b] for b in human)) * 9.81
    res = {"subject": {k: sc.constants["subject"].get(k) for k in ("set", "version", "id", "mass_kg")},
           "seat_height_m": seat_h,
           "pose": {k: sc.pose_info.get(k) for k in ("hip_flexion_deg", "pelvis_tilt_deg")},
           "settle_s": seconds, "body_weight_N": round(W, 1),
           "sink_mm": {k: round(v_ * 1000, 1) for k, v_ in sink.items()},
           "root_drift_mm": round(float(np.linalg.norm(q[sc.root_qadr:sc.root_qadr + 3]
                                                       - sc.pose_qpos[sc.root_qadr:sc.root_qadr + 3])) * 1000, 2),
           "final_joint_speed_max": round(float(np.abs(v).max()), 5),
           "seat_tissue": _tissue(),
           "N": {k: round(v_, 1) for k, v_ in out.items()},
           "pct_body_weight": {k: round(100 * v_ / W, 1) for k, v_ in out.items()},
           "reference": REFERENCE,
           "note": "hands_on_thighs is arm weight resting on the legs (internal); supports = buttocks + thighs + "
                   "backrest + feet (+ other)."}
    res["supports_pct"] = round(sum(res["pct_body_weight"][k] for k in ("buttocks", "thighs", "backrest", "feet",
                                                                        "other_support")), 1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.validation.seat_load", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="smplx/v1_1/neutral")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--seat", type=float, default=None, help="seat height (default: task.yaml's)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    subj = dict(zip(("set", "version", "id"), a.subject.split("/")))
    r = measure(subj, a.seconds, a.seat)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps(r, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
