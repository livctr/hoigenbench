"""The flat family (hoigenbench/grasp/families/flat.py) and its opt-in skill arguments in skills/slab.py: fast
checks only (no simulation). The bench trials live in results/grasp/bench/F_* (summary: results/grasp/flat/)."""
from __future__ import annotations

import inspect

import numpy as np
import pytest


def _slab(L, W, H, pose="flat", feix=(16,)):
    return {"name": "slab", "mass": 0.1, "support": {"pose": pose}, "grasps": [{"feix": f} for f in feix],
            "parts": [{"name": "body", "primitive": "box", "size": [L / 2, W / 2, H / 2], "pos": [0, 0, H / 2]}]}


def test_family_contract():
    from hoigenbench.grasp import api
    from hoigenbench.grasp.families import flat as F
    assert api.check_family(F) == []
    assert F.FAMILY == "flat" and F.GRASP_TYPES == [16, 22]
    assert isinstance(F.TUNE, dict) and "pinch_kw" in F.TUNE


def test_mode_by_geometry():
    from hoigenbench.grasp.families import flat as F
    assert F.mode(_slab(0.170, 0.047, 0.022)) == "lateral"          # the remote
    assert F.mode(_slab(0.0889, 0.0635, 0.017)) == "lateral"        # a deck of cards
    assert F.mode(_slab(0.1476, 0.0716, 0.0078)) == "edge"          # a phone: too thin and too wide for the design
    assert F.mode(_slab(0.235, 0.160, 0.028)) == "edge"             # a book: wider than the span
    assert F.mode(_slab(0.0856, 0.054, 0.0008)) == "edge"           # a card: no side face to press
    assert F.mode(_slab(0.170, 0.047, 0.022, pose="upright")) is None
    assert F.mode(_slab(0.140, 0.010, 0.008)) is None               # a rod (the precision family)
    assert F.mode(_slab(0.050, 0.040, 0.010)) is None               # small (the precision family)
    assert F.mode(_slab(0.170, 0.047, 0.050)) is None               # too thick to be flat


def test_applicable():
    from hoigenbench.grasp.families import flat as F
    remote = _slab(0.170, 0.047, 0.022)
    assert F.applicable(remote) == pytest.approx(0.8)
    assert F.applicable(_slab(0.170, 0.047, 0.022, feix=(5,))) == pytest.approx(0.6)
    assert F.applicable(remote, "press_while_held") < F.applicable(remote)
    assert F.applicable(_slab(0.235, 0.160, 0.028)) == 0.0           # edge mode: not implemented


def test_catalog_flat_entries():
    from hoigenbench.grasp import api
    from hoigenbench.grasp.families import flat as F
    objs = {o["name"]: o for o in api.catalog_objects()}
    for name in ("tv_remote", "deck_of_cards"):
        if name in objs:
            assert F.applicable(objs[name]) > 0.0, name
    # v0.2 declines what v0.1 benched and failed (phone: too thin; wallet: too wide) and the edge-mode objects
    for name in ("phone", "wallet_bifold", "book_hardcover", "laptop_13in", "cutting_board", "dinner_plate", "card_id1"):
        if name in objs:
            assert F.applicable(objs[name]) == 0.0, name


def test_finger_yaw_choice():
    """_finger_yaw turns the fingers toward the reach direction, never past phi_max, 0 at the nominal start."""
    from hoigenbench.grasp.families.flat import _finger_yaw

    class O:
        def __init__(self, yaw_deg):
            a = np.radians(yaw_deg)
            self.R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
            self.pos = np.array([0.13, 0.22, 0.74])
    sh = np.array([0.13, -0.36, 1.0])                      # shoulder straight behind: reach direction +y
    assert _finger_yaw(O(180.0), sh, 30.0) == pytest.approx(0.0)
    assert abs(_finger_yaw(O(200.0), sh, 30.0)) == pytest.approx(20.0)
    assert abs(_finger_yaw(O(225.0), sh, 30.0)) == pytest.approx(30.0)
    assert _finger_yaw(O(200.0), sh, 30.0) == -_finger_yaw(O(160.0), sh, 30.0)


def test_slab_opt_in_defaults_unchanged():
    """skills/slab.py arguments added later are opt-in: defaults keep the behaviour the tv_remote runs used."""
    from hoigenbench.skills.slab import DigitForce, SlabForceHold, SlabPinch
    p = inspect.signature(SlabPinch.__init__).parameters
    for k in ("thumb_seek_cap", "thumb_first", "unload", "thumb_place"):
        assert p[k].default is False, k
    assert p["close_mcp_frac"].default is None and p["close_curl_frac"].default is None
    assert p["slide_xy0"].default is None and p["contact_N"].default == 0.3 and p["slide_fail_m"].default == 0.03
    h = inspect.signature(SlabForceHold.__init__).parameters
    assert h["rest_ok"].default is False and h["cage_lift_m"].default is None
    df = DigitForce.__new__(DigitForce)
    DigitForce.__init__(df, None, "R", thumb_vec=(("thumb_cmc_flex", 1.0),))
    assert df.curl_frac == 1.0 and df.mcp_frac == 0.3


def test_grip_goals_scale_with_load():
    """grip_mode "load": the total pad force is sf x m (g + a) / mu, split half thumb / half over three fingers."""
    from hoigenbench.grasp.families import flat as F
    remote = dict(_slab(0.170, 0.047, 0.022), mass=0.09)
    g = F.grip_goals(remote)
    L = 0.09 * (9.81 + F.TUNE["grip_a"])
    assert g["L_N"] == pytest.approx(L)
    assert g["N_total"] == pytest.approx(F.TUNE["grip_sf"] * L / F.TUNE["grip_mu"])
    assert g["F_finger"] == pytest.approx(g["N_total"] / 6.0)
    heavy = F.grip_goals(dict(remote, mass=0.18))
    assert heavy["F_finger"] == pytest.approx(2.0 * g["F_finger"])
    light = F.grip_goals(dict(remote, mass=0.005))
    assert light["F_finger"] == pytest.approx(F.TUNE["grip_floor_N"])


def test_family_defaults_no_push():
    from hoigenbench.grasp.families import flat as F
    assert F.TUNE["push_max_m"] == pytest.approx(0.015)
    assert F.TUNE["grip_mode"] in ("fixed", "load")
