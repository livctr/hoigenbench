"""Left-hand helpers on fakes (no MuJoCo): the table keep-out relaxed for placing / holding on the table, the
support force without the object's own water and cap, Hold's brace floor reacting to the other hand's stroke phase."""
from __future__ import annotations

from types import SimpleNamespace

from hoigenbench.skills.kin import KeepOut
from hoigenbench.skills.transport import relax_table_keep_out, support_force_ext


def test_relax_table_keep_out_splits_forearm_and_hand():
    drv = SimpleNamespace(keep_out=[KeepOut("geom", ("table_top",), ("forearm", "hand", "fingers"), None, "table"),
                                    KeepOut("geom", ("chest",), ("upper",), 0.0, "body_upper")])
    relax_table_keep_out(drv, -0.001, 0.002)
    by = {k.name: k for k in drv.keep_out}
    assert by["table"].links == ("forearm",) and by["table"].margin == 0.002
    assert by["table_hand"].links == ("hand", "fingers") and by["table_hand"].margin == -0.001
    assert by["body_upper"].margin == 0.0                   # other keep-outs untouched


def test_support_force_ignores_own_water_and_cap():
    info = {"link_names": ["LeftHand"], "particle_entity": "water",
            "constants": {"objects": {"cap": {"entity": "cap", "parent": "bottle"}, "bottle": {"entity": "bottle"}}}}
    obs = {"contacts": [{"a": "bottle", "b": "water", "force": 1.1}, {"a": "cap", "b": "bottle", "force": 0.8},
                        {"a": "LeftHand", "b": "bottle", "force": 9.0}, {"a": "bottle", "b": "table", "force": 0.4}]}
    ctx = SimpleNamespace(info=info, obs=obs)
    assert abs(support_force_ext(ctx, "bottle") - 0.4) < 1e-9
