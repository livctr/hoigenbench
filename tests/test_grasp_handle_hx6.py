"""2026-11-16: bw_lever_stations="auto" on door levers only (handle 2.3) and
lt_fd_trunk=False in the faucet tip recipe (handle_tip 0.3). No simulation."""
from hoigenbench.grasp.families import handle as H
from hoigenbench.grasp.families import handle_tip as HT


def _fx(cls, variant=None):
    c = {"kind": "fixture", "fixture": cls}
    if variant is not None:
        c["joint"] = {"variant": variant}
    return c


def test_lever_stations_auto_needs_rot_frac():
    T = H._tune(None)                                                    # rot_frac None: the 2.2 path on every lever
    assert H.lever_stations(_fx("lever", "door"), T) is None
    assert H.lever_stations(_fx("lever", "door"), H._tune({"bw_lever_stations_when": "always"})) == (0.012, 0.024)


def test_lever_stations_auto_is_door_lever_only():
    T = H._tune({"actuate_rot_frac": 0.5})
    assert H.VERSION in ("2.5", "2.6", "2.7", "2.8")
    assert H.lever_stations(_fx("lever", "door"), T) == (0.012, 0.024)
    assert H.lever_stations(_fx("lever"), T) == (0.012, 0.024)          # room_door's lever has no variant key
    assert H.lever_stations(_fx("lever", "faucet"), T) is None          # faucet levers keep `stations`
    for cls in ("drawer", "cabinet_door", "knob", "latch_lever", "faucet_lever"):
        assert H.lever_stations(_fx(cls), T) is None, cls
    assert H.lever_stations(None, T) is None                             # free vessels


def test_lever_stations_overrides():
    door, fau = _fx("lever", "door"), _fx("lever", "faucet")
    rf = {"actuate_rot_frac": 0.5}
    assert H.lever_stations(door, H._tune({**rf, "bw_lever_stations": None})) is None      # 2.2's path
    assert H.lever_stations(door, H._tune({**rf, "bw_lever_stations": ()})) is None
    assert H.lever_stations(fau, H._tune({"bw_lever_stations": [0.0, 0.012]})) == (0.0, 0.012)   # explicit: every lever
    assert H.lever_stations(door, H._tune({**rf, "bw_lever_stations_auto": [0.006]})) == (0.006,)
    assert H.lever_stations(_fx("drawer"), H._tune({"bw_lever_stations": [0.012]})) is None


def test_faucet_tip_recipe_and_trunk_default():
    assert HT.VERSION == "0.3"
    assert HT.LT_TUNE["lt_fd_trunk"] is False
    assert HT.FAUCET_TIP_RECIPE == {"lever_grasp": "tip", "lt_force_drive": True, "lt_fd_trunk": False}
    a = HT.LeverTipForceActuate("R", "faucet", 0.4, HT.tune_lt({"lt_force_drive": True}), trunk=False)
    assert "trunk" not in a.claims
