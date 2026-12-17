"""Task-scene stand-in for the stroke bench's bench_scene module (constants only; NO env access: ENV is None, so every
bench read-back in the copied plans is skipped). Values = the cabinet_knob v3 builders' (a18_knob DRIVER / COMBO_D)."""
from hoigenbench.sim.objects import a18_knob as AK
TOOL, TARGET, ENV = "driver", "cab", None
HH_CAB = AK.HEAD_BASE + AK.COMBO_D
HH = AK.HEAD_BASE + 0.0020
DRV = dict(AK.DRIVER, handle_r=0.019, m_handle=0.08)
DRIVER_HC = -(DRV["tip_l"] + DRV["shaft_l"] + DRV["handle_l"] / 2 + 0.002)
def hc_z():
    return DRIVER_HC
def handle_geom():
    return "driver_handle"
