"""tools/contacts.py (contact snapshots, co-contact tables, close-ups from a log) and the hand virtual cameras."""
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent / "hoigenbench/agents/workspace/tools"))

from contacts import (Contacts, cocontact_text, hand_part, height_angle, link_label, pct,  # noqa: E402
                      snapshot_text, state_from_log)

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.report.render import VIRTUAL_CAMS, Renderer, hand_camera, hand_frame  # noqa: E402

ENTS = ["LeftHand", "LeftHandThumb3", "LeftHandIndex4", "RightHand", "table", "bottle", "cap", "water"]
E = {n: i for i, n in enumerate(ENTS)}
T = 10
R_B = 0.034


def synth_log() -> Log:
    """An upright bottle at the origin, held by the left palm on its left side (every frame) and the thumb on its
    near side (frames 0-2); the index presses below the threshold; the thumb also presses on the index; the cap is
    threaded on the bottle (constraint force 1 N); water touches the palm (ignored)."""
    recs = []                                              # (frame, a, b, force, point)

    def add(k, a, b, f, p=(0, 0, 0)):
        a, b = E[a], E[b]
        recs.append((k, min(a, b), max(a, b), f, p))

    for k in range(T):
        add(k, "LeftHand", "bottle", 20.0, (-R_B, 0.0, 0.06))          # left side: 180 deg
        add(k, "LeftHandIndex4", "bottle", 0.3, (R_B, 0.0, 0.08))      # below 0.5 N
        add(k, "bottle", "table", 2.7, (0, 0, 0))
        add(k, "bottle", "cap", 1.0, (0, 0, 0.18))
        add(k, "LeftHand", "water", 3.0, (0, 0, 0.05))
        if k < 3:
            add(k, "LeftHandThumb3", "bottle", 4.0, (0.0, -R_B, 0.10))  # near side: 270 deg
            add(k, "LeftHandThumb3", "LeftHandIndex4", 6.0)
    fr, a, b, f, p = (np.array(x) for x in zip(*recs))
    arrays = {
        "t": np.arange(T) / 60.0,
        "obj_pos": np.zeros((T, 2, 3), np.float32), "obj_quat": np.tile([1.0, 0, 0, 0], (T, 2, 1)).astype(np.float32),
        "contact_frame": fr.astype(np.int32), "contact_a": a.astype(np.int16), "contact_b": b.astype(np.int16),
        "contact_force": f.astype(np.float32), "contact_point": p.astype(np.float32),
        "extra/cap_thread_engaged": np.ones(T, bool),
    }
    arrays["obj_pos"][:, 1] = (0, 0, 0.184)
    meta = {"control_hz": 60, "entity_names": ENTS, "object_names": ["bottle", "cap"], "particle_entity": "water",
            "joint_names": [], "link_names": []}
    consts = {"objects": {"bottle": {"entity": "bottle"}, "cap": {"entity": "cap", "parent": "bottle"}}}
    return Log(arrays, meta, consts)


def test_names():
    assert hand_part("LeftHandThumb2") == ("left", "thumb")
    assert hand_part("RightHand") == ("right", "palm")
    assert hand_part("RightHandPinky4") == ("right", "little")
    assert hand_part("RightForeArm") is None and hand_part("bottle") is None
    assert link_label("LeftHand") == "palm" and link_label("RightHandIndex4") == "Index4"
    assert pct(0.0) == "0%" and pct(0.003) == "<1%" and pct(0.3) == "30%"


def test_height_angle_upright_and_tilted():
    I = np.array([[1.0, 0, 0, 0]] * 4)
    pts = np.array([[R_B, 0, 0.05], [0, R_B, 0.05], [-R_B, 0, 0.05], [0, -R_B, 0.05]])
    h, r, ang = height_angle(pts, np.zeros((4, 3)), I)
    np.testing.assert_allclose(h, 0.05, atol=1e-9)
    np.testing.assert_allclose(r, R_B, atol=1e-9)
    np.testing.assert_allclose(ang, [0, 90, 180, 270], atol=1e-6)
    # tilted 90 deg toward +x (axis = +x): height along +x, the fallback frame from +y
    q = np.array([[np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]])
    h, r, ang = height_angle(np.array([[0.1, 0.02, 0.0]]), np.zeros((1, 3)), q)
    np.testing.assert_allclose([h[0], r[0], ang[0]], [0.1, 0.02, 90.0], atol=1e-6)


def test_snapshot_lists_links_location_and_missing_parts():
    log = synth_log()
    txt = snapshot_text(log, [0.075], window=0.2)         # all 10 frames
    assert "frames 0-9" in txt
    left = next(line for line in txt.splitlines() if line.strip().startswith("left hand: palm"))
    assert "palm 20.0 N, h 6.0 cm, r 3.4 cm, 180 deg (10/10 fr)" in left
    assert "Thumb3 4.0 N, h 10.0 cm, r 3.4 cm, 270 deg (3/10 fr)" in left
    assert "Index4" not in left                             # 0.3 N is below the threshold
    assert "not touching: index, middle, ring, little" in txt
    assert "right hand: no contact" in txt
    assert "table 2.7 N (10/10 fr)" in txt
    assert "cap (thread engaged: constraint force) 1.0 N" in txt
    assert "left hand, non-object contacts: Thumb3-Index4 6.0 N (3/10 fr)" in txt
    assert "water" not in txt.split("):", 1)[1]             # the legend may mention it; the body does not


def test_snapshot_window_and_past_end():
    log = synth_log()
    txt = snapshot_text(log, [0.1], window=0.01)            # one frame, k = 6: no thumb
    assert "frames 6-6" in txt and "Thumb3" not in txt.split("non-object")[0]
    assert "past the log's end" in snapshot_text(log, [5.0])


def test_cocontact_sets_and_parts():
    log = synth_log()
    txt = cocontact_text(log, 0.0, 1.0, "bottle", "left")
    assert "10 frames" in txt
    assert "sets: palm 70% | palm+thumb 30%" in txt
    assert "each part: palm 100% | thumb 30% | index 0% | middle 0% | ring 0% | little 0%" in txt
    # no filter: only combinations with contact are listed; an unknown object is a KeyError naming the objects
    txt = cocontact_text(log, 0.0, 1.0)
    assert "bottle, left hand" in txt and "right hand" not in txt and "cap," not in txt
    with pytest.raises(KeyError, match="bottle"):
        cocontact_text(log, 0.0, 1.0, "mug")


def test_contacts_cached_on_log():
    log = synth_log()
    assert Contacts.of(log) is Contacts.of(log)


# ---- virtual hand cameras and the state from a log ---------------------------------------------------------------
def toy_hand_model() -> mujoco.MjModel:
    """A left 'hand' palm down above a table: wrist at the origin, fingers along +y, thumb side +x, pads below."""
    def body(name, pos, size=0.008):
        return f'<body name="{name}" pos="{pos}"><geom type="sphere" size="{size}" rgba=".9 .7 .6 1"/></body>'
    xml = f"""
    <mujoco>
      <worldbody>
        <light pos="0 0 2" dir="0 0 -1"/>
        <geom name="table" type="box" size="0.5 0.5 0.01" pos="0 0 0.69" rgba=".5 .4 .3 1"/>
        <body name="Hips" pos="0 -0.4 0.5"><freejoint name="Hips"/><geom type="box" size=".1 .1 .1"/>
          <body name="Arm" pos="0 0 0.1"><joint name="j1" type="hinge" axis="0 0 1"/><geom type="sphere" size=".02"/>
          </body>
        </body>
        <body name="LeftHand" pos="0 0 0.8">
          <geom type="box" size="0.04 0.045 0.012" pos="0 0.045 0" rgba=".9 .7 .6 1"/>
          {body("LeftHandMiddle2", "0 0.09 0")}{body("LeftHandIndex2", "0.025 0.088 0")}
          {body("LeftHandPinky2", "-0.03 0.08 0")}{body("LeftHand_pad_thenar", "0.02 0.03 -0.015")}
          {body("LeftHand_pad_hypothenar", "-0.02 0.03 -0.015")}
        </body>
        <body name="bottle" pos="0.3 0 0.7"><freejoint/><geom type="cylinder" size="0.034 0.08" pos="0 0 0.08"/></body>
      </worldbody>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def test_hand_frame_and_camera():
    m = toy_hand_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c, f, l, n = hand_frame(m, d, "left")
    np.testing.assert_allclose(f, [0, 1, 0], atol=1e-6)
    assert l[0] > 0.99                                      # thumb side +x
    np.testing.assert_allclose(n, [0, 0, -1], atol=1e-6)   # palm down, toward the pads
    cam = hand_camera(m, d, "left", min_up=0.1)
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.asarray(cam.lookat) - cam.distance * fwd
    assert pos[2] >= cam.lookat[2] + 0.1 * cam.distance - 1e-6   # raised: not under the table
    assert pos[0] > cam.lookat[0] and pos[1] > cam.lookat[1]     # from the thumb side and the fingertips
    assert hand_frame(m, d, "right") is None
    with pytest.raises(KeyError):
        hand_camera(m, d, "right")


def test_render_virtual_camera():
    m = toy_hand_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert VIRTUAL_CAMS == ("hand_left", "hand_right")
    with Renderer(m, 160, 120) as r:
        img = r.render(d, "hand_left")
        free = r.render(d, None)
        assert img.shape == (120, 160, 3) and img.std() > 5
        assert not np.array_equal(img, free)
        with pytest.raises(KeyError):
            r.render(d, "hand_right")


def test_state_from_log():
    m = toy_hand_model()
    d = mujoco.MjData(m)
    q = np.array([0.0, 0.7071, 0.0, 0.7071])
    log = Log({"t": np.array([0.0, 1 / 60]), "qpos": np.array([[0.1], [0.4]]),
               "root_pos": np.array([[0, 0, 0.5], [0.1, -0.3, 0.55]]), "root_quat": np.array([[1.0, 0, 0, 0], q]),
               "obj_pos": np.array([[[0.3, 0, 0.7]], [[0.2, 0.1, 0.9]]]),
               "obj_quat": np.array([[[1.0, 0, 0, 0]], [q]])},
              {"joint_names": ["j1"], "object_names": ["bottle"], "control_hz": 60}, {})
    state_from_log(m, d, log, 1)
    j1 = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j1")]
    assert d.qpos[j1] == pytest.approx(0.4)
    np.testing.assert_allclose(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Hips")], [0.1, -0.3, 0.55])
    np.testing.assert_allclose(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bottle")], [0.2, 0.1, 0.9])
