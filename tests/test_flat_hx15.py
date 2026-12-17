"""The caliper hold opt-ins stay off by default. Cheap: no simulation."""
import inspect

from hoigenbench.grasp.families import flat
from hoigenbench.skills.slab import SlabCaliper


def test_caliper_hold_opt_ins_default_off():
    assert flat.TUNE["closure"] is None
    assert flat.TUNE["caliper_thumb_hold"] == "force"
    assert flat.TUNE["transport_kw"] == {}
    p = inspect.signature(SlabCaliper.__init__).parameters
    assert p["thumb_hold"].default == "force"
    assert p["anvil_press"].default == 0.0
    assert p["unload_rise"].default == 0.003 and p["unload_max_s"].default == 0.5
