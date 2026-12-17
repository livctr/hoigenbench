"""threaded_bottle `neck_version: 2` (lead-ins, a jam-free thread start) and `smooth_walls` (bottle and cup), both off by
default.

Fast checks: the options off change nothing; v2's geometry; a dropped cap self-centres; a held cap pressed while
turning catches without jamming (0.3-5 N); a held cap lowered off-axis catches. Heavy checks (the full 900-particle
fill): the existing thread cycle, rest and pour tests re-run with the options on (numbers to results/objects/bottle_v2/).
Rigs: hoigenbench/validation/adl_derisk_thread.py (scripted xfrc / kinematic stand-ins for a hand, as in the de-risk).
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.sim.objects import bottle as B
from hoigenbench.sim.objects._standalone import TABLE_Z, Standalone, build_parts

OUT = Path(__file__).resolve().parent.parent / "results" / "objects" / "bottle_v2"
V2 = {"neck_version": 2, "smooth_walls": True}
# Neck v2 is retired (drink_water and the grasp catalog use neck v3). Its catch window was tuned on MuJoCo 3.14's contact
# generation; from 3.15 the rib's capsules get multi-point contacts on the neck mesh (single-shot multiccd for capsules,
# 3.15 #8; numerics 4.0 #27) and two v2 catch cases no longer catch. Neck v3's catch is checked on every engine in
# tests/test_objects_bottle_v3.py.
_MJ = tuple(int(x) for x in mujoco.__version__.split(".")[:2])
V2_CATCH_RETIRED = pytest.mark.skipif(_MJ >= (3, 15), reason="neck v2 (retired) catch tuning is MuJoCo-3.14-specific: "
                                      "multiccd capsule contacts from 3.15; neck v3 is tested in test_objects_bottle_v3")


def _parts(params, typ="threaded_bottle", name="bottle"):
    (p,) = build_parts([(typ, name, params, [0.0, 0.2, TABLE_Z], None)])
    return p


def _blob(p):
    return (p.worldbody, p.contact, p.equality, p.assets, json.dumps(p.constants, sort_keys=True, default=str),
            json.dumps(p.init_qpos, sort_keys=True, default=str))


# ---- options off: unchanged --------------------------------------------------------------------------------------

@pytest.mark.parametrize("base", [{}, {"fill_count": 0, "engaged": False}])
def test_options_off_unchanged(base):
    """neck_version 1 / smooth_walls false are the defaults: same fragments as omitting them, and no v2 features."""
    a = _parts(base)
    b = _parts({**base, "neck_version": 1, "smooth_walls": False})
    assert _blob(a) == _blob(b)
    assert a.assets == "" and 'type="mesh"' not in a.worldbody
    assert len([1 for s in a.worldbody.split("<geom") if 'name="cap_lip_' in s]) == 8
    c0, c1 = _parts({}, "cup", "cup"), _parts({"smooth_walls": False}, "cup", "cup")
    assert _blob(c0) == _blob(c1) and c0.assets == ""
    with pytest.raises(ValueError):
        B.bottle_dims({"neck_version": 4})       # 3 exists since 2026-11-14 (tests/test_objects_bottle_v3.py)


# ---- neck v2 geometry --------------------------------------------------------------------------------------------

def test_v2_geometry():
    d = B.bottle_dims({"neck_version": 2})
    v2 = d["v2"]
    # rib (lip): clears the neck, its centre line sits inside the thread crest, its outside reaches the skirt
    rc = d["lip_in"] + v2["lip_tube"]
    assert d["neck_out"] < d["lip_in"] < d["thread_r"] < d["skirt_in"]
    assert rc / math.cos(math.pi / v2["lip_segments"]) < d["thread_r"]
    assert rc + v2["lip_tube"] <= d["skirt_in"] + 1e-9
    # the free cap rests at h_free - 0.3 mm as in v1 (the hook's window is unchanged)
    assert d["cap_rest_z"] == pytest.approx(d["h_free"] - 0.0003, abs=1e-9)
    assert d["z_thread_top"] == pytest.approx(d["cap_rest_z"] + v2["lip_raise"], abs=1e-9)
    # lead-in reach: the skirt (with its chamfer) meets the neck's chamfer from >= 3 mm off; once over the neck
    # (<= skirt_in - neck_out off) the rib reaches the neck's chamfer
    assert d["skirt_in"] + v2["skirt_chamfer"] - (d["neck_out"] - v2["neck_chamfer"]) >= 0.003
    assert rc - (d["neck_out"] - v2["neck_chamfer"]) > d["skirt_in"] - d["neck_out"]
    p = _parts({"neck_version": 2, "engaged": False, "fill_count": 0})
    sim = Standalone([p])
    m = sim.model
    hook = sim.hooks[0]
    # the mesh proxy is placed where its vertices say (the compiler's recentring is accounted for)
    gid = m.geom("bottle_neckproxy").id
    mid = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[gid])
    zs = (v @ R.reshape(3, 3).T)[:, 2] + m.geom_pos[gid][2]
    assert zs.max() == pytest.approx(d["mouth_z"], abs=2e-6)
    assert zs.min() == pytest.approx(d["z_neck"] - 0.001, abs=2e-6)
    # pairs: the thread proxy meets the rib only, without friction; the neck proxy meets every cap shell geom
    pr = [(m.geom(m.pair_geom1[i]).name, m.geom(m.pair_geom2[i]).name, int(m.pair_dim[i])) for i in range(m.npair)]
    tp = [x for x in pr if x[0] == "bottle_threadproxy"]
    assert tp and all("_lip_" in x[1] and x[2] == 1 for x in tp)
    assert all(x[2] == 3 for x in pr if x[0] == "bottle_neckproxy")
    # engaged: proxies parked; free: in place
    hook._set_engaged(m, sim.data, True)
    assert m.geom_pos[gid][2] < -0.3
    hook._set_engaged(m, sim.data, False)
    assert m.geom_pos[gid][2] == pytest.approx(hook.proxy_ids[0][1][2])


# ---- neck v2 behaviour (no water, the task's bottle, the de-risk rigs) ------------------------------------------

@pytest.fixture
def derisk_v2(monkeypatch):
    import hoigenbench.validation.adl_derisk_thread as A

    def make_sim(engaged, grippers=(), extra_world="", actuator=""):
        params = {**A.task_bottle_params(), "fill_as_mass": True, "engaged": bool(engaged), **V2}
        parts = build_parts([("threaded_bottle", "bottle", params, A.BOTTLE_XYZ, None)])
        return A.PadSim(parts, grippers=list(grippers), option=A.OPTION, extra_world=extra_world, actuator=actuator)
    monkeypatch.setattr(A, "make_sim", make_sim)
    return A


@V2_CATCH_RETIRED
@pytest.mark.parametrize("off_mm,tilt_deg", [(0, 0), (2, 10), (3, 0), (3, 10), (4, 5)])
def test_v2_dropped_cap_self_centres(derisk_v2, off_mm, tilt_deg):
    """Set down at (offset, tilt) and let go: it settles on (or, tilted <= 8 deg, next to) the thread start; a CW turn
    (0.3 N push) catches. (2 mm, 10 deg) settles at 7 deg / dh +1.4 mm, just out of the hook's window: the turn levels
    it and it catches.)"""
    A = derisk_v2
    rig = A.Rig(A.make_sim(engaged=False))
    st = A.set_down(rig, off_mm, tilt_deg)
    assert st["offset_mm"] < 0.6 and st["tilt_deg"] < 8.0 and -0.5 < st["dh_mm"] < 1.6, st
    r = A.impedance_turn(rig, push_N=0.3)
    assert r["caught_at_deg"] is not None and r["caught_at_deg"] < 12.0, r


@pytest.mark.parametrize("push", [0.3, 1.0, 2.0, 5.0])
def test_v2_press_while_turning_no_jam(derisk_v2, push):
    """v1 jammed at 1-2 N (the rib sank past the thread start); v2 catches with the rib on the thread start."""
    A = derisk_v2
    rig = A.Rig(A.make_sim(engaged=False))
    rig.sim.step(150)
    r = A.impedance_turn(rig, push_N=push, deg=40.0)
    assert r["caught_at_deg"] is not None and r["caught_at_deg"] < 15.0, r
    s = rig.state()
    # engaged and on the helix (h follows the thread from the catch on; a jammed v1 cap sat at dh -1.1 to -3 mm, free)
    assert s["engaged"] and abs(s["dh_mm"] - (1e3 * (rig.hook.h_seat - rig.h_free) + 1e3 * rig.hook.k * math.radians(s["phi_deg"]))) < 0.3, s


@V2_CATCH_RETIRED
@pytest.mark.parametrize("off_mm,tilt_deg,push", [(3.0, 0.0, 1.0), (2.0, 5.0, 0.3), (1.0, 5.0, 2.0)])
def test_v2_held_cap_lowered_while_turning(derisk_v2, off_mm, tilt_deg, push):
    """The de-risk's A1.3 'feel for the thread' (held at 100 N/m laterally, lowered at 2 cm/s while turning CW): v1
    never caught from 3 mm (0/9); v2 catches and screws down (2 s; the rig's 0.08 N m after the catch)."""
    A = derisk_v2
    r = A.feel_for_thread(off_mm=off_mm, tilt_deg=tilt_deg, K_lat=100.0, push_N=push)
    assert r["caught"] is not None and r["end"]["engaged"], r["end"]
    assert r["end"]["dh_mm"] < -0.8, r["end"]


# ---- smooth walls -----------------------------------------------------------------------------------------------

def test_smooth_walls_colliders():
    """The hand meets one hull per surface, which never meets the water; the box shells meet the water only."""
    p = _parts(dict(V2))
    c = _parts({"smooth_walls": True}, "cup", "cup")
    sim = Standalone([p, c])
    m = sim.model
    names = [m.geom(i).name for i in range(m.ngeom)]
    water = [i for i, n in enumerate(names) if n.startswith("water")]
    w_ct, w_ca = int(m.geom_contype[water[0]]), int(m.geom_conaffinity[water[0]])
    for g in ("bottle_body_0", "cup_hull", "cap_core_0", "cap_engaged_core_0"):
        gid = m.geom(g).id
        assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[gid] == 3
        assert not (m.geom_contype[gid] & w_ca) and not (w_ct & m.geom_conaffinity[gid]), g
    for i, n in enumerate(names):            # every other bottle/cup collider the hand (bit 1) meets is a primitive
        if n.startswith(("bottle", "cup")) and (m.geom_conaffinity[i] & 1 or m.geom_contype[i] & 1):
            assert n in ("bottle_body_0", "cup_hull", "bottle_neck_ring", "bottle_neck_core") or "_foot_" in n, n
    assert not any(n.startswith(("bottle_body_", "cap_core_")) and n[-1] != "0" for n in names)
    assert "cup_back" not in names
    for n in ("bottle_wall_00", "bottle_shoulder1_00", "cup_wall_00"):
        g = m.geom(n).id
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 2, n


# ---- heavy: the full fill ---------------------------------------------------------------------------------------

def _with_params(monkeypatch, module, params_by_type):
    orig = module.build_parts
    monkeypatch.setattr(module, "build_parts", lambda specs: orig(
        [(t, n, {**p, **params_by_type.get(t, {})}, pos, q) for t, n, p, pos, q in specs]))
    OUT.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module, "OUT", OUT)


def test_v2_thread_cycle_with_water(monkeypatch):
    """test_objects_thread's cycle (unscrew in 3 strokes, lift off, put back, re-screw, seat, loads, upside down: no
    leaks) with neck v2 + smooth walls; numbers in results/objects/bottle_v2/thread.json."""
    import test_objects_thread as T
    _with_params(monkeypatch, T, {"threaded_bottle": V2})
    T.test_unscrew_lift_rescrew_seat()


def test_v2_rest_with_water(monkeypatch):
    import test_objects_bottle as TB
    _with_params(monkeypatch, TB, {"threaded_bottle": V2, "cup": {"smooth_walls": True}})
    TB.test_rest_3s()


def test_v2_pour_with_water(monkeypatch):
    import test_objects_pour as TP
    _with_params(monkeypatch, TP, {"threaded_bottle": V2, "cup": {"smooth_walls": True}})
    TP.test_pour_three_quarters()
