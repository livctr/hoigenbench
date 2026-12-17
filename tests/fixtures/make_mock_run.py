"""Regenerate tests/fixtures/drink_water_mock_run/: a realistic mock of a scored drink_water run directory
(score.json with all 27 items of tasks/drink_water/source/hmg_rubric.md at their real points, events E1..E16,
agent_meta.json, log_meta.json, text.md, scene renders, keyframes, a short video), used by tests/test_report_html.py.

    MUJOCO_GL=egl .venv/bin/python tests/fixtures/make_mock_run.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
OUT = HERE / "drink_water_mock_run"
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

P = 13 / 16   # progress: E1..E13 detected

EVENTS = [("E1", "L hand up", 1.90), ("E2", "R hand up", 2.40), ("E3", "L grasps bottle", 4.10),
          ("E4", "Bottle lift-off", 5.30), ("E5", "R pinches cap", 7.80), ("E6", "Cap off", 19.60),
          ("E7", "Cap on table", 23.00), ("E8", "R grasps cup", 26.40), ("E9", "Pour start", 31.20),
          ("E10", "Pour end", 39.80), ("E11", "Bottle set down", 44.90), ("E12", "R releases cup", 46.00),
          ("E13", "R re-pinches cap", 50.30), ("E14", "Cap seated", None), ("E15", "Hands released", None),
          ("E16", "Hands home", None)]

# id, category, part, requirement, pts, score, multiplier, gated, gate, note, evidence
ITEMS = [
    ("M1", "motion", "Body", "Phases happen in the stated order", 7, 11 / 14, 1.0, False, None,
     "11/14 precedence constraints hold; E13<E14, E14<E15, E15<E16 fail (E14 undetected)",
     {"constraints": [{"c": c, "holds": h} for c, h in [
         ("E1<E3", True), ("E3<E4", True), ("E1<=E2", True), ("E4<first unscrew stroke", True), ("E5<E6", True),
         ("E6<E7", True), ("E7<E8", True), ("E8<E9", True), ("E10<E11", True), ("E11<E13", True),
         ("E12<E13", True), ("E13<E14", False), ("E14<E15", False), ("E15<E16", False)]]}),
    ("M2", "motion", "Pelvis", "The person stays seated", 2, 1.0, P, False, None,
     "pelvis on the seat 100% of frames; max pelvis displacement 1.8 cm",
     {"seat_contact_frac": 1.0, "pelvis_max_disp_m": 0.018}),
    ("M3", "motion", "R forearm", "Right forearm rotates back and forth (unscrewing)", 3, 2 / 3, 1.0, False, None,
     "2 of 3 productive strokes are forearm-driven with a return stroke",
     {"n_un": 3, "strokes": [{"k": 1, "dphi_deg": 131.2, "dpsi_deg": 104.5, "return_deg": -88.0, "pass": True},
                             {"k": 2, "dphi_deg": 128.7, "dpsi_deg": 97.1, "return_deg": -31.0, "pass": False},
                             {"k": 3, "dphi_deg": 137.9, "dpsi_deg": 112.3, "return_deg": None, "pass": True}]}),
    ("M4", "motion", "R forearm", "Same back-and-forth forearm rotation when re-screwing", 3, 0.0, 1.0, False, None,
     "1 screw-phase stroke found (needs 3); it was finger-driven (|dpsi| = 0.21 |dphi|)",
     {"n_sc": 1, "strokes": [{"k": 1, "dphi_deg": -112.0, "dpsi_deg": -23.5, "pass": False}]}),
    ("M5", "motion", "L hand", "Left hand raises the water bottle to pour", 2, 1.0, 1.0, False, None,
     "at E9 the bottle mouth is 6.4 cm above the cup rim", {"mouth_above_rim_m": 0.064}),
    ("M6", "motion", "Both hands", "The hand reaches towards the bottle, cap, cup and cap again", 1, 0.75, 1.0,
     False, None, "path ratios 1.21, 1.34, 1.18, 2.31 (the last reach detours around the bottle)",
     {"reaches": [{"name": "L->bottle", "rho": 1.21}, {"name": "R->cap", "rho": 1.34},
                  {"name": "R->cup", "rho": 1.18}, {"name": "R->cap (again)", "rho": 2.31}]}),
    ("M7", "motion", "Body", "Physically plausible human motion", 4, 0.8, P, False, None,
     "4/5 checks pass; R-wrist LDLJ on reach 4 is below the mocap 5th percentile",
     {"joint_limit_excess_deg": 0.6, "penetration_mm": 3.1, "self_penetration_mm": 1.2,
      "max_wrist_speed_mps": 1.12, "max_pelvis_speed_mps": 0.04,
      "ldlj": {"L->bottle": -7.1, "R->cap": -7.6, "R->cup": -6.9, "R->cap (again)": -11.8}, "ldlj_p5": -10.4}),
    ("M8", "motion", "Both hands", "Both hands return to their original position", 3, 0.0, 1.0, True, "E15",
     "E15 (hands released) not detected", {}),
    ("C1", "contact", "L hand", "Left hand holds the bottle in a cylindrical grasp, through re-screwing", 4,
     (1.5 + 2.5 * (1 - (0.22 - 0.05) / 0.45)) / 4, 1.0, False, None,
     "cyl(L, bottle) holds at E3; fails on 22% of frames in [E4, E14]",
     {"cyl_at_E3": True, "miss_frac": 0.22, "failed_conditions": {"thumb": 0.09, "azimuth_gap": 0.17}}),
    ("C2", "contact", "R hand", "Right hand uses a tripod pinch with thumb, index and middle tips around the cap edge",
     5, 1 - (0.31 - 0.10) / 0.40, 1.0, False, None, "tripod holds on 69% of grip-episode frames in [E5, E6]",
     {"q": 0.69, "grip_frames": 412, "violations": {"palm_contact": 0.04, "on_top_face": 0.27}}),
    ("C3", "contact", "R hand", "Rotating 3x with intermittent contacts (unscrewing)", 4, (2.5 + 1.5 * 0.5) / 4,
     1.0, False, None, "n_un = 3 strokes; 1 of 2 gaps is a valid release (the other counter-rotates 14 deg)",
     {"n_un": 3, "gaps": [{"no_contact_ms": 83, "counter_rot_deg": 3.1, "valid": True},
                          {"no_contact_ms": 67, "counter_rot_deg": 14.2, "valid": False}]}),
    ("C4", "contact", "R hand", "Three fingertips move the cap to the table", 2, 0.5, 1.0, False, None,
     "only-fingertip contact on 88% of frames (needs 95%); no drop",
     {"fingertip_only_frac": 0.88, "dropped": False}),
    ("C5", "contact", "R hand", "Right hand holds the cup in a cylindrical grasp", 4,
     (2 + 2 * (1 - (0.06 - 0.02) / 0.28)) / 4, 1.0, False, None,
     "cyl(R, cup) holds at E8; fails on 6% of pour frames", {"cyl_at_E8": True, "miss_frac": 0.06}),
    ("C6", "contact", "R hand", "Right hand uses a tripod pinch (re-screwing)", 3, 0.0, 1.0, False, None,
     "tripod holds on 20% of grip frames in [E13, end]", {"q": 0.20, "grip_frames": 211}),
    ("C7", "contact", "R hand", "Rotating 3x to screw", 2, 0.0, 1.0, False, None,
     "n_sc = 1 stroke (needs 3); no gaps", {"n_sc": 1}),
    ("C8", "contact", "Body", "Each hand touches only its own objects, and nothing else is touched", 4,
     1 - (0.62 - 0.1) / 1.4, P, False, None, "violation time 0.62 s (L forearm on the table edge 0.41 s, R hand on bottle 0.21 s)",
     {"T_v_s": 0.62, "violations": [{"pair": ["LeftForeArm", "table(edge)"], "s": 0.41},
                                    {"pair": ["RightHand", "bottle"], "s": 0.21}]}),
    ("C9", "contact", "Both hands", "Both hands release their grasp once the cap is screwed", 2, 0.0, 1.0, False,
     None, "E15 not detected", {"E15": None}),
    ("X1", "manipulation", "Bottle", "Left hand lifts the bottle", 2, 1.0, 1.0, False, None,
     "E4 at 5.30 s; only L-hand links touch the bottle", {"E4_t": 5.3, "other_contacts": []}),
    ("X2", "manipulation", "Bottle", "Bottle stays up from lift until set-down", 2, 0.5, 1.0, False, "X1",
     "no table contact in (E4, E11); bottle drifts 2.3 cm / 11 deg in the palm frame (limit 1.5 cm)",
     {"table_contact_frac": 0.0, "drift_m": 0.023, "drift_deg": 11.0}),
    ("X3", "manipulation", "Cap", "Cap is unscrewed counter-clockwise", 6, 1.0, 1.0, False, None,
     "cap off at 19.60 s after 397 deg of thread rotation; 8 deg CW inside grips",
     {"phi_at_E6_deg": 397.4, "phi_eng_deg": 390.0, "cw_in_grips_deg": 8.1}),
    ("X4", "manipulation", "Cap", "Cap is placed at a location on the table", 3, 1.0, 1.0, False, "X3",
     "cap on the table top 21 cm from the edge; moves 0.4 cm before E13",
     {"edge_dist_m": 0.21, "moved_m": 0.004}),
    ("X5", "manipulation", "Cup", "Cup is stabilized on the table", 4, 0.75, 1.0, False, "E8",
     "3/4: on table 100%, drift 0.6 cm, lift 0 mm; tilt reaches 6.2 deg (limit 5)",
     {"table_frac": 1.0, "max_tilt_deg": 6.2, "drift_m": 0.006, "lift_m": 0.0}),
    ("X6", "manipulation", "Water", "Cup is filled three-quarters (by height)", 8, 1 - (0.17 - 0.10) / 0.20, 1.0,
     False, None, "fill f = 0.58 of the cup height (target 0.65-0.85)",
     {"f": 0.58, "particles_in_cup": 382, "V_m3": 1.72e-4}),
    ("X7", "manipulation", "Water", "Pouring happens without spilling", 8, 1 - (0.021 - 0.005) / 0.045, 1.0,
     False, "f >= 0.25", "2.1% of particles spilled (13 on the table, 0 on the hands)",
     {"spilled_frac": 0.021, "where": {"table": 13, "hands": 0, "floor": 0}}),
    ("X8", "manipulation", "Bottle", "Bottle is set down on the table", 3, 1.0, 1.0, False, "X1",
     "E11 at 44.90 s; resting inside the polygon, L hand only", {"E11_t": 44.9}),
    ("X9", "manipulation", "Cap", "Cap is screwed back on", 6, 0.0, 1.0, False, "X3",
     "cap not seated; net rotation -121 deg (needs <= -195 deg for partial credit)",
     {"E14": None, "net_dphi_deg": -121.0, "h_mm_above_seat": 2.9}),
    ("X10", "manipulation", "Scene", "End state is intact", 3, 1.0, 1.0, False, "X3, f >= 0.25",
     "bottle and cup upright on the table; fill unchanged; nothing on the floor",
     {"bottle_tilt_deg": 2.1, "cup_tilt_deg": 0.8, "df": 0.004, "off_table": []}),
]


def score_json() -> dict:
    items = []
    for (iid, cat, part, req, pts, score, mult, gated, gate, note, ev) in ITEMS:
        points = 0.0 if gated else pts * score * mult
        items.append({"id": iid, "category": cat, "part": part, "requirement": req, "pts": pts,
                      "score": round(score, 4), "multiplier": round(mult, 4), "gated": gated, "gate": gate,
                      "points": round(points, 3), "note": note, "evidence": ev})
    by = {}
    for cat in ("motion", "contact", "manipulation"):
        its = [i for i in items if i["category"] == cat]
        by[cat] = {"points": round(sum(i["points"] for i in its), 3), "max": sum(i["pts"] for i in its)}
    assert sum(v["max"] for v in by.values()) == 100 and len(items) == 27
    hz = 60
    events = [{"id": e, "name": n, "frame": None if t is None else int(round(t * hz)), "t": t} for e, n, t in EVENTS]
    return {"task": "drink_water", "title": "Unscrew a water bottle, pour three-quarters of a cup, re-screw the cap",
            "total": round(sum(v["points"] for v in by.values()), 3), "max": 100, "by_category": by,
            "progress": P, "events": events, "items": items,
            "log": {"n_frames": 4380, "duration_s": 73.0, "policy_end_frame": 4320, "error": None}}


def toy_scene_xml() -> str:
    from hoigenbench.report.render import visual_xml
    v = visual_xml(floor=True)
    return f"""
    <mujoco model="mock_drink_water">
      <visual>{v['visual']}</visual><asset>{v['asset']}</asset>
      <worldbody>{v['worldbody']}
        <camera name="cam_front" pos="0 1.55 1.25" xyaxes="-1 0 0 0 -0.55 0.83"/>
        <camera name="cam_side" pos="1.5 0.0 1.2" xyaxes="0 1 0 -0.45 0 0.89"/>
        <camera name="cam_top" pos="0 0.05 2.3" xyaxes="1 0 0 0 1 0"/>
        <camera name="cam_hands" pos="0.0 -0.15 1.25" xyaxes="1 0 0 0 0.62 0.78"/>
        <geom name="table" type="box" pos="0 0.4 0.725" size="0.6 0.4 0.015" rgba="0.62 0.47 0.33 1"/>
        <geom type="box" pos="0 -0.42 0.44" size="0.23 0.22 0.02" rgba="0.35 0.37 0.40 1"/>
        <geom type="box" pos="0 -0.63 0.75" size="0.23 0.02 0.3" rgba="0.35 0.37 0.40 1"/>
        <body name="person" pos="0 -0.4 0.5">
          <geom type="capsule" fromto="0 0 0.05 0 0 0.55" size="0.13" rgba="0.36 0.52 0.70 1"/>
          <geom type="sphere" pos="0 0 0.75" size="0.1" rgba="0.86 0.70 0.58 1"/>
          <geom type="capsule" fromto="-0.1 0.05 0 -0.1 0.42 0" size="0.07" rgba="0.25 0.27 0.33 1"/>
          <geom type="capsule" fromto="0.1 0.05 0 0.1 0.42 0" size="0.07" rgba="0.25 0.27 0.33 1"/>
          <geom type="capsule" fromto="-0.19 0 0.5 -0.17 0.2 0.12" size="0.04" rgba="0.86 0.70 0.58 1"/>
          <geom type="capsule" fromto="0.19 0 0.5 0.17 0.2 0.12" size="0.04" rgba="0.86 0.70 0.58 1"/>
        </body>
        <body name="bottle" pos="-0.17 0.2 0.74"><freejoint/>
          <geom type="cylinder" pos="0 0 0.085" size="0.034 0.085" rgba="0.70 0.85 0.95 0.55"/>
          <geom type="cylinder" pos="0 0 0.19" size="0.0135 0.02" rgba="0.70 0.85 0.95 0.55"/>
          <geom type="cylinder" pos="0 0 0.21" size="0.015 0.009" rgba="0.15 0.35 0.75 1"/></body>
        <body name="cup" pos="0.13 0.22 0.74"><freejoint/>
          <geom type="cylinder" pos="0 0 0.049" size="0.041 0.049" rgba="0.93 0.93 0.91 1"/></body>
      </worldbody>
    </mujoco>"""


def main() -> None:
    import mujoco
    import numpy as np
    from hoigenbench.report.render import Renderer, VideoWriter, keyframe_strip, save_png

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "scene").mkdir(parents=True)
    s = score_json()
    (OUT / "score.json").write_text(json.dumps(s, indent=1))
    (OUT / "text.md").write_text((REPO / "tasks/drink_water/text.md").read_text())
    (OUT / "log_meta.json").write_text(json.dumps({
        "control_hz": 60, "n_frames": 4380, "policy_end_frame": 4320, "wall_time_s": 182.4,
        "realtime_factor": 0.40, "subject": {"set": "clinicians", "version": "v2", "id": "c000"}, "error": None,
        "particle_entity": "water", "object_names": ["bottle", "cap", "cup"]}, indent=1))
    (OUT / "agent_meta.json").write_text(json.dumps({
        "run_id": "claude-fable-5-1-20261106-180000", "task": "drink_water", "model": "claude-fable-5-1",
        "started_at": "2026-11-06T18:00:00", "budget_min": 90, "wall_time_s": 4710.3, "cost_usd": 38.42,
        "num_turns": 214, "stop_reason": "end_turn",
        "tokens": {"input_tokens": 412_300, "output_tokens": 288_950, "cache_read_input_tokens": 9_871_200,
                   "cache_creation_input_tokens": 734_100},
        "max_subagents": 2, "show_rubric": False,
        "subagents": [{"subagent_type": "opus-helper", "model": "opus", "allowed": True,
                       "description": "Fit an IK solver for the right-hand tripod pinch on the cap"},
                      {"subagent_type": "fable-helper", "model": "fable", "allowed": True,
                       "description": "Tune pour tilt profile from simulate.py particle counts"},
                      {"subagent_type": "general-purpose", "model": None, "allowed": False,
                       "reason": "subagent cap reached (2/2)", "description": "Debug cap re-threading"}]},
        indent=1))
    m = mujoco.MjModel.from_xml_string(toy_scene_xml())
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with Renderer(m, 480, 360) as r:
        for cam in ("cam_front", "cam_side", "cam_top", "cam_hands"):
            save_png(r.render(d, cam), OUT / "scene" / f"{cam}.png")
    frames, labels = [], []
    bottle_q = m.jnt_qposadr[0]
    with Renderer(m, 320, 240) as r, VideoWriter(OUT / "video_cam_front.mp4", fps=30) as vw:
        for k in range(60):
            a = min(1.0, k / 45)
            d.qpos[bottle_q:bottle_q + 3] = [-0.17 + 0.18 * a, 0.2, 0.74 + 0.12 * np.sin(np.pi * a)]
            ang = 1.6 * np.sin(np.pi * a)
            d.qpos[bottle_q + 3:bottle_q + 7] = [np.cos(ang / 2), 0, -np.sin(ang / 2), 0]
            mujoco.mj_forward(m, d)
            img = r.render(d, "cam_front")
            vw.append(img)
            if k % 15 == 0:
                frames.append(img)
                labels.append(f"t = {k / 30:.1f} s")
    save_png(keyframe_strip(frames, labels), OUT / "keyframes_cam_front.png")
    print(f"wrote {OUT}: total {s['total']:.2f}")


if __name__ == "__main__":
    main()
