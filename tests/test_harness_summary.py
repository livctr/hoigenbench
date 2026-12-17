"""tools/hgb_summary.py (the simulate.py summary) on a synthetic log that follows hoigenbench/log.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "hoigenbench/agents/workspace/tools"))

from hgb_summary import episodes, fill_height, format_summary, inside_profile, summarize, tilt_deg  # noqa: E402

from hoigenbench.log import Log  # noqa: E402

HZ = 60
Z = 0.74
PROFILE = [[0.003, 0.03], [0.17, 0.03], [0.20, 0.01]]
CUP = [[0.003, 0.032], [0.098, 0.038]]


def quat_tilt(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), np.sin(a), 0, 0])


def synthetic_log(tmp_path) -> Log:
    T, N = 6 * HZ, 50
    t = np.arange(T) / HZ
    links = ["Hips", "LeftHand", "RightHand", "RightHandIndex4"]
    objs = ["bottle", "cap", "cup"]
    ents = links + objs + ["table", "chair", "floor", "water"]
    link_pos = np.zeros((T, 4, 3), np.float32)
    link_pos[:, 1] = [-0.2, -0.1, 0.6]
    link_pos[:, 1, 2] += np.clip(t - 1, 0, 1) * 0.3             # L wrist above the table after ~1.5 s
    link_pos[:, 2] = [0.2, -0.1, 0.6]
    obj_pos = np.zeros((T, 3, 3), np.float32)
    obj_pos[:, 0] = [-0.17, 0.2, Z]
    obj_pos[:, 0, 2] += np.clip(t - 2, 0, 1) * 0.1              # bottle lifted after 2 s
    obj_pos[:, 1] = [-0.17, 0.2, Z + 0.188]
    obj_pos[:, 2] = [0.13, 0.22, Z]
    obj_quat = np.tile([1, 0, 0, 0], (T, 3, 1)).astype(np.float32)
    obj_quat[4 * HZ:, 0] = quat_tilt(100)                       # bottle tipped at 4 s
    parts = np.zeros((T, N, 3), np.float32)
    parts[:] = obj_pos[:, :1] + np.array([0, 0, 0.05])          # inside the bottle
    parts[5 * HZ:, :20] = [0.13, 0.22, Z + 0.02]                # 20 in the cup at 5 s
    parts[5 * HZ:, 20:25] = [0.4, 0.4, Z + 0.004]               # 5 on the table
    # contacts: L hand with bottle 1.8-6 s (with a 1-frame gap), bottle-table 0-2 s, R index - cap 3-3.5 s
    fr, a, b, f = [], [], [], []
    for k in range(T):
        if 1.8 * HZ <= k and k != 3 * HZ:
            fr.append(k); a.append(ents.index("LeftHand")); b.append(ents.index("bottle")); f.append(4.0)
        if k < 2 * HZ:
            fr.append(k); a.append(ents.index("bottle")); b.append(ents.index("table")); f.append(6.0)
        if 3 * HZ <= k < 3.5 * HZ:
            fr.append(k); a.append(ents.index("RightHandIndex4")); b.append(ents.index("cap")); f.append(1.2)
        fr.append(k); a.append(ents.index("Hips")); b.append(ents.index("chair")); f.append(400.0)
    K = len(fr)
    stiff = np.ones((T, 6), np.float32)
    stiff[3 * HZ:5 * HZ, 1] = 1.4                               # R_arm stiffened while twisting
    grip = np.ones((T, 10), np.float32)
    grip[:, 5:] = 0.5                                           # left fingers at half effort throughout
    arrays = {"t": t, "qpos": np.zeros((T, 3), np.float32), "root_pos": np.zeros((T, 3), np.float32),
              "root_quat": np.tile([1, 0, 0, 0], (T, 1)).astype(np.float32), "link_pos": link_pos,
              "link_quat": np.tile([1, 0, 0, 0], (T, 4, 1)).astype(np.float32), "obj_pos": obj_pos,
              "obj_quat": obj_quat, "particles": parts,
              "contact_frame": np.array(fr, np.int32), "contact_a": np.array(a, np.int16),
              "contact_b": np.array(b, np.int16), "contact_force": np.array(f, np.float32),
              "contact_point": np.zeros((K, 3), np.float32), "contact_normal": np.zeros((K, 3), np.float32),
              "contact_depth": np.zeros(K, np.float32), "stiffness": stiff, "grip": grip,
              "extra/cap_thread_engaged": (t < 4.5), "extra/cap_thread_angle": np.clip(t - 3, 0, 1.5) * 4.5,
              "extra/cap_thread_h": 0.188 + 0.0032 * np.clip(t - 3, 0, 1.5) * 4.5 / (2 * np.pi)}
    meta = {"control_hz": HZ, "joint_names": ["a", "b", "c"], "link_names": links, "link_parents": [-1, 0, 0, 2],
            "object_names": objs, "entity_names": ents, "particle_entity": "water", "policy_end_frame": T - HZ,
            "n_frames": T, "wall_time_s": 12.0, "realtime_factor": 0.5, "error": None,
            "stiffness_groups": ["trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs"],
            "grip_channels": ["R_thumb", "R_index", "R_middle", "R_ring", "R_little", "L_thumb", "L_index", "L_middle",
                              "L_ring", "L_little"], "body": {"hand": "v2", "pads": "on"}}
    consts = {"task": "drink_water", "table": {"z_top": Z},
              "objects": {"bottle": {"interior_profile": PROFILE}, "cap": {},
                          "cup": {"interior_profile": CUP, "inner_height": 0.095}},
              "particles": {"entity": "water", "N": N, "v_p": 4.5e-7, "start_container": "bottle"}}
    log = Log(arrays, meta, consts)
    log.save(tmp_path / "run")
    return Log.load(tmp_path / "run")


def test_geometry():
    assert abs(tilt_deg(quat_tilt(30)) - 30) < 1e-6
    p = np.array([[0, 0, 0.05], [0.05, 0, 0.05], [0, 0, 0.19], [0, 0, 0.25]])
    m = inside_profile(p, np.zeros(3), np.array([1, 0, 0, 0.]), PROFILE)
    assert m.tolist() == [True, False, True, False]
    h = fill_height(np.pi * 0.03 ** 2 * 0.05, [[0, 0.03], [0.2, 0.03]])
    assert abs(h - 0.05) < 1e-3
    assert episodes(np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1], bool)) == [(1, 6), (10, 11)]


def test_summary(tmp_path):
    log = synthetic_log(tmp_path)
    S = summarize(log, log.constants, every=1.0)
    ms = S["milestones"]
    assert abs(ms["Left wrist first above table top"] - 1.47) < 0.05
    assert ms["Right wrist first above table top"] is None
    assert abs(ms["bottle lifted (base > 2 cm above table, no table contact)"] - 2.2) < 0.05
    assert abs(ms["cap thread disengaged (cap free)"] - 4.5) < 0.02
    rows = S["particles"]["rows"]
    assert rows[0]["bottle"] == 50 and rows[-1]["cup"] == 20 and rows[-1]["on/above table"] == 30   # 5 spilled + 25 left where the tipped bottle was
    assert 0.0 < S["particles"]["cup_fill_fraction_final"] < 1.0
    lh = next(c for c in S["contacts"]["objects"] if c["a"] == "LeftHand" and c["b"] == "bottle")
    assert lh["episodes"] == 1 and abs(lh["first_s"] - 1.8) < 0.02      # the 1-frame gap is merged
    assert not any(c["a"] == "Hips" for c in S["contacts"]["other"])       # seat contact is not "other"
    assert S["objects"]["bottle"]["final_tilt"] > 90
    # per-hand contacts per link, max force over each interval
    L, R = S["hands"]["Left"], S["hands"]["Right"]
    assert L["links"] == ["LeftHand"] and R["links"] == ["RightHandIndex4"]
    assert L["rows"][2]["LeftHand"] == {"bottle": 4.0} and not L["rows"][1]          # touching from 1.8 s
    assert R["rows"][2] == {} and R["rows"][5] == {}                                 # touching 3.0..3.5 s
    assert R["rows"][3]["RightHandIndex4"] == R["rows"][4]["RightHandIndex4"] == {"cap": 1.2}
    assert abs(R["time_s"]["RightHandIndex4"]["cap"] - 0.5) < 0.02
    # channels: only the varied ones, sampled
    Ch = S["channels"]
    assert Ch["varied"] == ["R_arm", "L_thumb", "L_index", "L_middle", "L_ring", "L_little"]
    assert Ch["rows"][3][0] == 1.4 and Ch["rows"][5][0] == 1.0 and Ch["rows"][0][1] == 0.5
    text = format_summary(S)
    for s in ("RUN", "body: hand v2, pads on", "OBJECTS", "EXTRA", "PARTICLES", "WRISTS", "RIGHT HAND CONTACTS",
              "LEFT HAND CONTACTS", "Index4", "palm", "cap 1.2", "bot 4", "bot = bottle", "CHANNELS", "R_arm",
              "CONTACTS WITH OBJECTS", "MILESTONES", "FINAL STATE", "R.Index4", "L.palm"):
        assert s in text, s
    assert len(text.splitlines()) < 140


def test_summary_channels_default(tmp_path):
    log = synthetic_log(tmp_path)
    log.arrays["stiffness"][:] = 1.0
    log.arrays["grip"][:] = 1.0
    text = format_summary(summarize(log, log.constants))
    assert "CHANNELS stiffness and grip at their defaults (1.0) throughout" in text
