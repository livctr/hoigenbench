"""The robust grasp-shape solver on the solve store's miss path. least_squares from _tri_core's fixed seeds stalls on the tripod residual's kinks and steps, and
where it stalls depends on the last bits of the forward kinematics (1e-12 m moved the SMPL-X contact shape 20-50 deg;
MuJoCo 4.0.1 vs 3.14: cost 2.55 vs 1.78, cap pinch 0/4). On a store miss _tri_core runs a comparison-only search
(grasps._rs_min) that lands in the same minimum under FK noise and on both engines; recorded keys are untouched (the
miss-path blocks do not enter the store fingerprint)."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

from hoigenbench.skills import solve_store as SS

sys.path.insert(0, str(Path(__file__).parent))
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}


def test_hashed_source_drops_only_miss_path_blocks():
    src = (b"a = 1\n# <solve-store: miss path>\nb = 2\n# </solve-store: miss path>\n"
           b"def f():\n    x = 1\n    # <solve-store: miss path>\n    if y:\n        x = 2\n"
           b"    # </solve-store: miss path>\n    return x\n")
    assert SS._hashed_source(src) == b"a = 1\ndef f():\n    x = 1\n    return x\n"
    assert SS._hashed_source(b"a = 1\n") == b"a = 1\n"
    with pytest.raises(ValueError):
        SS._hashed_source(b"# <solve-store: miss path>\nb = 2\n")


def test_robust_flag_only_on_the_miss_path(monkeypatch, tmp_path):
    fps = lambda: ("solver", "hand")                                       # noqa: E731
    probe = lambda: SS.robust_live()                                       # noqa: E731
    monkeypatch.setattr(SS, "STORE_FILE", tmp_path / "none.json")
    monkeypatch.delenv("HGB_SOLVE_STORE_FILE", raising=False)
    for env, mode, want in ((None, "use", True), ("lsq", "use", False), (None, "off", False), ("robust", "off", True)):
        if env is None:
            monkeypatch.delenv("HGB_SHAPE_SOLVER", raising=False)
        else:
            monkeypatch.setenv("HGB_SHAPE_SOLVER", env)
        SS.set_mode(mode)
        assert SS.frozen("t.x", probe, ((1.0,), ()), fps) is want, (env, mode)
    monkeypatch.delenv("HGB_SHAPE_SOLVER", raising=False)
    SS.set_mode("record", str(tmp_path / "rec.json"))
    assert SS.frozen("t.x", probe, ((1.0,), ()), fps) is False               # recordings: the plain solver
    SS.set_mode("use")
    assert not SS.robust_live()


@pytest.fixture()
def grasps_smplx():
    from fixtures.drink_water_v1 import smplx_available
    if not smplx_available():
        pytest.skip("SMPL-X neutral body not installed")
    from hoigenbench.agents.reference import grasps as G
    G.set_subject(SMPLX)
    yield G
    G.clear_caches()
    SS.set_mode("use")


def test_recorded_keys_unchanged(grasps_smplx):
    """The reference module's fingerprint ignores the robust blocks: the SMPL-X store entries still verify."""
    G = grasps_smplx
    raw = json.loads(SS.STORE_FILE.read_text())["entries"]
    assert len(SS.rekey(raw, SS.module_fingerprint(G), "-", [G._hand_fingerprint()])) >= 52


def test_robust_tri_core_same_minimum_under_fk_noise(grasps_smplx, monkeypatch):
    G = grasps_smplx
    raw = json.loads(SS.STORE_FILE.read_text())["entries"]
    store = {e["args"]: SS._dec(e["value"]) for e in
             SS.rekey(raw, SS.module_fingerprint(G), "-", [G._hand_fingerprint()]).values() if e["ns"] == "grasps.tri_core"}
    rec = store["(('0.0152', '0.016', '28.4', '12.0'), ())"]
    monkeypatch.setenv("HGB_SHAPE_SOLVER", "robust")
    SS.set_mode("off")
    tri0 = G._tri_fk
    out = []
    for eps, seed in ((0.0, 0), (1e-12, 1), (1e-9, 2)):
        rng = np.random.default_rng(seed)
        nz = {}

        def noisy(x, eps=eps, rng=rng, nz=nz):
            P, N, L = tri0(x)
            if not nz:
                nz.update(P=rng.standard_normal(P.shape), N=rng.standard_normal(N.shape),
                          L={k: rng.standard_normal(3) for k in sorted(L)})
            return P + eps * nz["P"], N + eps * nz["N"], {k: v + eps * nz["L"][k] for k, v in L.items()}
        monkeypatch.setattr(G, "_tri_fk", noisy if eps else tri0)
        G._tri_core.cache_clear()
        out.append(G._tri_core(0.0152, 0.016, 28.4, 12.0))
    monkeypatch.setattr(G, "_tri_fk", tri0)
    q = np.array([[v["q"][k] for k in G.TRI_JOINTS] for v in out])
    assert np.degrees(np.abs(q - q[0]).max()) < 1.0                       # the same minimum (lsq: 20-50 deg)
    for v in out:
        assert v["cost"] < rec["cost"]                                     # better than the 3.14 recording (1.78)
        assert min(v["facing"]) >= min(rec["facing"]) - 0.02 and v["gap"] <= max(rec["gap"], G.TRI_GAP_MAX) + 0.5
        ok, why = G.thumb_comfort({k: x for k, x in v["q"].items() if k.startswith("thumb")}, gtype=14)
        assert ok, why
