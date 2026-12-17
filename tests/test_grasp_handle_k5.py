"""The faucet lever's frame and fixture fix, the family's reach_kw pass-through."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from hoigenbench.grasp.families import handle as H
from test_grasp_handle_fixtures import rig, run


def test_faucet_v2_lifts_and_holds_by_friction():
    m, d, parts, c = rig("lever", {"variant": "faucet", "faucet_v2": True})
    ja = m.jnt_qposadr[m.joint(c["joint"]["name"]).id]
    dof = m.jnt_dofadr[m.joint(c["joint"]["name"]).id]
    b = m.body("fx").id
    d.qpos[ja] = 0.3
    mujoco.mj_forward(m, d)
    assert d.xmat[b].reshape(3, 3)[2, 2] > 0.2              # + q lifts the free end (grip axis tilts up)
    assert d.ncon == 0                                      # the hub clears the post (v1: 4 mm into it)
    d.qpos[ja] = math.radians(15.0)
    mujoco.mj_forward(m, d)
    q = run(m, d, parts, 1.0)
    assert abs(q[-1] - math.radians(15.0)) < math.radians(0.5)   # held by the cartridge friction (0.30 N m)
    d.qpos[ja], d.qvel[:] = 0.0, 0.0
    mujoco.mj_forward(m, d)
    for _ in range(250):                                    # 0.5 N m > friction: it lifts to the stop
        d.qfrc_applied[dof] = 0.5
        mujoco.mj_step(m, d)
    assert math.degrees(d.qpos[ja]) > 20.0


def test_faucet_default_xml_unchanged_axis():
    _, _, _, c = rig("lever", {"variant": "faucet"})
    assert c["joint"]["axis_world"][0] > 0.5                 # legacy axis kept by default (task scenes XML-identical)


def test_degenerate_out_frame_is_finite():
    _, _, _, c = rig("lever", {"variant": "faucet", "faucet_v2": True})
    h = c["handle"]
    assert H._out_along_bar(h)
    assert not H._out_along_bar({"axis_local": [0, 0, 1], "out_local": [0, -1, 0]})
    z = np.array([0.0, -1.0, 0.0])
    for mode, want in (("up", [0, 0, 1]), ("side+", [1, 0, 0]), ("side-", [-1, 0, 0])):
        v = H._degenerate_out(z, c, mode)
        assert np.allclose(v, want, atol=1e-9)


def test_reach_kw_default_off_and_r2s_copy():
    assert H._reach_kw(dict(H.TUNE, reach_kw=None)) == {}
    assert H._reach_kw(H.TUNE)["track_scope"] == "grasp"            # 2.1 default: R2s_g
    kw = H._reach_kw(dict(H.TUNE, reach_kw="R2s"))
    assert kw["feasible"] == "project" and kw["track_scope"] == {"homing_aw": "grasp"}
    kw["track"]["ik_cont"] = 1.0
    assert H.R2S_REACH_KW["track"]["ik_cont"] == 0.003       # a copy, the module constant untouched
