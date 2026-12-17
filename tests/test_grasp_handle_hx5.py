"""actuate_fresh_capture default for the drawer class only (2026-11-15). No simulation."""
from types import SimpleNamespace

from hoigenbench.grasp.families import handle as H


def test_fresh_capture_default_is_drawer_only():
    T = H._tune(None)
    assert H._fresh_on(T, {"kind": "fixture", "fixture": "drawer"})
    for fx in ("cabinet_door", "lever", "knob"):
        assert not H._fresh_on(T, {"kind": "fixture", "fixture": fx})
    assert not H._fresh_on(T, None)                       # a free vessel (no fixture constants): off, as before


def test_fresh_capture_overrides():
    door = {"kind": "fixture", "fixture": "cabinet_door"}
    drawer = {"kind": "fixture", "fixture": "drawer"}
    assert H._fresh_on(H._tune({"actuate_fresh_capture": True}), door)
    assert not H._fresh_on(H._tune({"actuate_fresh_capture": False}), drawer)
    assert H._fresh_on(H._tune({"actuate_fresh_capture_fixtures": ("cabinet_door",)}), door)
    assert not H._fresh_on(H._tune({"actuate_fresh_capture_fixtures": ()}), drawer)


def test_grasp_steps_transport_only_for_drawer(monkeypatch):
    calls = {}

    def fake_inner(obj, name, side, ctx, tune=None):
        return SimpleNamespace(transport=None, meta={})

    monkeypatch.setattr(H, "_grasp_steps", fake_inner)
    for fx, want in (("drawer", True), ("cabinet_door", False), ("lever", False)):
        monkeypatch.setattr(H, "fixture_const", lambda ctx, name, fx=fx: {"kind": "fixture", "fixture": fx})
        gs = H.grasp_steps({}, "h", "R", None)
        calls[fx] = gs.transport is not None
        assert calls[fx] is want, (fx, calls)


def test_hx5_lever_and_tip_opt_ins_are_off_by_default():
    from hoigenbench.grasp.families import handle_tip as HT
    # 2026-11-16: both became defaults (handle 2.3: "auto" on door levers; handle_tip 0.3)
    assert H.TUNE["bw_lever_stations"] == "auto"
    assert HT.LT_TUNE["lt_fd_trunk"] is False
    a = HT.LeverTipForceActuate("L", "faucet", 0.4, HT.tune_lt({"lt_force_drive": True}), trunk=False)
    assert a.trunk is False and "trunk" not in a.claims
    b = HT.LeverTipForceActuate("L", "faucet", 0.4, HT.tune_lt({"lt_force_drive": True}))
    assert b.trunk is True and "trunk" in b.claims


def test_lowreach_plan_clear_is_opt_in():
    import inspect
    from hoigenbench.skills import standing as SS
    assert inspect.signature(SS.LowReach.__init__).parameters["plan_clear"].default is None
    assert inspect.signature(SS.LowPosturePlanner.__init__).parameters["clear"].default is None
    assert SS.LowReach("R", [0.0, 0.0, 0.5]).plan_clear is None
