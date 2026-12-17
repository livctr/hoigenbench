"""Generic screw thread (2026-11-14): hoigenbench/sim/objects/thread.py and its rigs
(hoigenbench/validation/thread_rig.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hoigenbench.sim.objects import thread as T


def test_presets_and_spec():
    assert T.THREADS["E26"]["pitch"] == pytest.approx(0.0254 / 7)
    assert T.THREADS["M4"]["pitch"] == 0.0007 and T.THREADS["#8-32"]["pitch"] == pytest.approx(0.0254 / 32)
    assert T.THREADS["GPI-28-410"]["pitch"] == pytest.approx(0.0254 / 6) and T.THREADS["GPI-28-410"]["turns"] == 1.5
    assert T.THREADS["GPI-20-400"]["pitch"] == pytest.approx(0.0254 / 8)
    s = T.ThreadSpec(name="sock", base="lamp", parts=["b1", "b2"], preset="E26", engaged=None, pitch=0.004)
    tp = T.build(s)
    assert tp.info["pitch"] == 0.004 and tp.info["h_start"] == pytest.approx(0.004 * T.THREADS["E26"]["turns"])
    assert 'name="lamp_sock_weld_b1"' in tp.equality_xml and 'name="lamp_sock_weld_b2"' in tp.equality_xml
    assert set(tp.init_qpos) == {"sock_hinge", "sock_slide"}
    assert T.build(T.ThreadSpec(name="s", base="L", parts=["b"], preset="E26", engaged="b")).init_qpos == {}
    with pytest.raises(ValueError):
        T.build(T.ThreadSpec(name="s", base="L", parts=["b"], preset="E26", engaged="c"))
    with pytest.raises(ValueError):
        T.build(T.ThreadSpec(name="s", base="L", parts=["b"]))
    assert 'axis="0 0 -1"' in T.build(T.ThreadSpec(name="s", base="L", parts=["b"], preset="M4", hand="left")).follower_xml


@pytest.mark.parametrize("kind", ["bulb", "jar", "screw"])
def test_a_part_resting_on_the_thread_start_does_not_catch(kind):
    from hoigenbench.validation import thread_rig as R
    r = R.rest(kind, T=1.0)
    assert r["engaged_after"] is None
    assert abs(r["h_mm"] - r["h_start_mm"]) < 0.3 and abs(r["yaw_drift_deg"]) < 0.5


def test_jar_lid_screws_in_seats_and_unscrews():
    from hoigenbench.validation import thread_rig as R
    s = R.screw_in("jar")
    assert s["caught_at_s"] is not None and s["seated"] and abs(s["final_phi_deg"]) < 1.0
    assert s["part_turns_engaged"] == pytest.approx(T.THREADS["GPI-70-400"]["turns"], abs=0.05)
    assert s["torque_near_seat_max"] > 0.6 * T.THREADS["GPI-70-400"]["seat_torque"]
    u = R.unscrew("jar")
    assert u["released_at_s"] is not None
    assert u["breakaway_peak"] == pytest.approx(T.THREADS["GPI-70-400"]["seat_torque"], rel=0.35)


def test_snapshot_roundtrip_and_audit():
    import mujoco
    from types import SimpleNamespace
    from hoigenbench.skills.audit import audit_run
    from hoigenbench.validation import thread_rig as R
    rig = R.Rig("bulb", engaged=True, hand_on=False)
    th = rig.thread
    rig.step(50)
    st = th.get_state(rig.m, rig.d)
    q, v = rig.d.qpos.copy(), rig.d.qvel.copy()
    rig.step(100)
    a = rig.d.qpos.copy()
    rig.d.qpos[:], rig.d.qvel[:] = q, v
    th.set_state(rig.m, rig.d, st)
    mujoco.mj_forward(rig.m, rig.d)
    rig.step(100)
    assert np.allclose(rig.d.qpos, a, atol=1e-5)        # MuJoCo's warmstart is not restored here: ~1e-7 noise
    assert th.state(rig.m, rig.d)["engaged"] == "part"
    info = {"object_names": ["base", "part"], "constants": {"objects": {}}}
    env = SimpleNamespace(hooks=[rig.thread], data=rig.d, assist=None, info=info, model=rig.m)
    rep = audit_run(rig.m, env=env, info=info)
    eq = [i for i in rep["items"] if i["kind"] == "equality"]
    hk = [i for i in rep["items"] if i["kind"] == "hook"]
    assert eq and all(i["verdict"] == "allowed" for i in eq), eq
    assert hk and all(i["verdict"] == "allowed" for i in hk), hk


def test_in_a_scene_through_env():
    """A test-only base builder (a static socket on the table, E26) with a catalog A19 bulb seated in it at the start, built
    by build_scene and run by Env: the follower and welds compile, the bulb starts on the seat, the extra signals log,
    and the constants carry the thread's info."""
    import copy
    from hoigenbench.sim.objects import base as OB
    from hoigenbench.sim.objects.base import ObjectParts
    from hoigenbench.sim.env import Env
    from hoigenbench.tasks import load_task

    @OB.register("thread_test_socket")
    def _socket(name, params, ctx):
        pos = np.asarray(ctx.pos, float)
        spec = T.ThreadSpec(name=f"{name}_thr", base=name, parts=list(params["parts"]), seat_pos=(0, 0, 0.03),
                            preset="E26", engaged=params.get("engaged"), toggle_geoms=[f"{name}_ledge", f"{name}_bore"])
        tp = T.build(spec)
        h0 = tp.info["h_start"]
        g = [f'<geom name="{name}_post" type="cylinder" size="0.02 0.014" pos="0 0 0.014"/>']
        g += T.ledge_ring_geoms(f"{name}_ledge", 0.0118, 0.0141, 0.03 + h0)
        xml = f'<body name="{name}" pos="{" ".join(map(str, pos))}">{"".join(g)}{tp.follower_xml}</body>'
        return ObjectParts(name=name, worldbody=xml, equality=tp.equality_xml, hooks=tp.hooks,
                           entities={name: [name]}, constants={name: {"entity": name, "thread": tp.info}},
                           init_qpos=tp.init_qpos)

    task = load_task("drink_water")
    spec = copy.deepcopy(task.spec)
    spec["scene"]["objects"] = [
        {"name": "sock", "type": "thread_test_socket", "on_table": [0.1, 0.25], "params": {"parts": ["bulb"],
                                                                                         "engaged": "bulb"}},
        {"name": "bulb", "type": "grasp_object", "on_table": [0.25, 0.25], "params": {"catalog": "light_bulb_a19"}}]
    spec["physics"] = {"noslip_iterations": 10}             # no water: CG's default iterations
    t2 = copy.copy(task)
    t2.spec = spec
    env = Env(t2)
    env.reset()
    th = next(h for h in env.hooks if isinstance(h, T.ThreadHook))
    st = th.state(env.model, env.data)
    assert st["engaged"] == "bulb" and abs(st["bulb"]["h"]) < 1e-3 and st["bulb"]["offset"] < 1e-3
    obs = env.step({"targets": np.asarray(env.info["init_targets"])})
    ex = obs.get("extra") or {}
    assert ex.get("sock_thr_thread_engaged") == 1.0 and ex.get("sock_thr_thread_part") == 0.0
    assert env.info["constants"]["objects"]["sock"]["thread"]["pitch"] == pytest.approx(0.0254 / 7)
    OB.REGISTRY.pop("thread_test_socket", None)


def test_light_part_must_declare_the_inertia_floor():
    """Nothing is changed at run time: a part below INERTIA_MIN is refused at bind; floor_part_inertia in the part's
    builder declares the floor in its MJCF (mass and centre of mass kept)."""
    import mujoco
    from hoigenbench.sim.objects.base import BuildContext
    from hoigenbench.sim.objects.grasp_object import build_grasp_object
    cap = build_grasp_object("cap", {"catalog": "screw_cap_28mm"}, BuildContext(pos=np.array([0.0, 0.0, 0.1])))
    tp = T.build(T.ThreadSpec(name="t", base="base", parts=["cap"], preset="GPI-28-400"))

    def model(part):
        xml = (f'<mujoco><worldbody><body name="base">{tp.follower_xml}</body>{part.worldbody}</worldbody>'
               f'<equality>{tp.equality_xml}</equality></mujoco>')
        m = mujoco.MjModel.from_xml_string(xml)
        return m, mujoco.MjData(m)
    m, d = model(cap)
    with pytest.raises(ValueError):
        tp.hooks[0].bind(m, d)
    fl, rep = T.floor_part_inertia(cap, "cap")
    assert rep["floored"] and min(rep["inertia"]) >= T.INERTIA_MIN
    m, d = model(fl)
    tp.hooks[0].bind(m, d)
    b = m.body("cap").id
    assert m.body_mass[b] == pytest.approx(0.003) and np.min(m.body_inertia[b]) >= T.INERTIA_MIN * (1 - 1e-9)
