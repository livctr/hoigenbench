"""motiongen: pure checks, no simulation, no GPU."""
import numpy as np

from hoigenbench.motiongen import controller as C
from hoigenbench.motiongen.handrig import euler_zyx, rot_zyx
from hoigenbench.motiongen.verify import wilson


def test_euler_roundtrip():
    rng = np.random.default_rng(0)
    e = rng.uniform([-3, -1.4, -3], [3, 1.4, 3], (50, 3))
    R = rot_zyx(e)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(rot_zyx(euler_zyx(R)), R, atol=1e-9)


def test_unit_mapping_roundtrip():
    x = C.from_unit(np.full(len(C.PNAMES), 0.37))
    assert np.allclose(C.to_unit(x), 0.37)
    assert np.allclose(C.from_unit(C.to_unit(C.PRIOR)), C.PRIOR)


def test_to_tune_keys_are_power_tune_keys():
    from hoigenbench.grasp.families import power
    prior = C.Prior({"tilts": [15.0], "meta": {"h": 0.048},
                     "shapes": {"15.0": {"recipe": {"squeeze": 0.08, "thumb_squeeze": 0.5}, "efforts": {}}}})
    t = C.to_tune(C.to_unit(C.PRIOR), prior, "R")
    for k in t:
        assert k.startswith("_") or k in power.TUNE, k
    assert t["h"] == 0.048 and t["tilt_deg"] == 15.0 and t["standoff"] == 0.02
    assert abs(t["shape_kw"]["thumb_squeeze"] - 0.5) < 1e-9          # sq_f = sq_t = 1 keeps the shape's recipe


def test_wilson():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.278) < 1e-3
