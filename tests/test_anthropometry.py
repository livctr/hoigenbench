"""Anthropometry against ANSUR II / de Leva (hoigenbench.validation.anthropometry): the verdict rules on synthetic
measures (no SMPL-X files needed), and the SMPL-X neutral body's measures (skipped without its model files or
generated outputs)."""
import sys
from pathlib import Path

import pytest

from hoigenbench.validation import anthropometry as A

sys.path.insert(0, str(Path(__file__).parent))


def test_reference_tables_are_consistent():
    for k, ref in A.ANSUR2.items():
        for sex in ("male", "female"):
            mean, sd, p5, p50, p95 = ref[sex]
            assert sd > 0 and p5 < p50 < p95 and p5 < mean < p95, (k, sex)
    assert set(A.MASS_PCT) == set(A.MASS_LINKS)


def test_verdict_rules():
    meas = {"stature": {"value_mm": 1725.0, "how": ""}, "handlength": {"value_mm": 240.0, "how": ""},
            "handbreadth": {"value_mm": 99.0, "how": ""}, "stature_m": 1.741,
            "segments": {"upper_arm": {"value_mm": 281.7, "how": ""}, "shank": {"value_mm": 380.0, "how": ""}},
            "mass_pct": {"head + neck": 7.0, "pelvis alone": 20.7, "hand": 0.5}}
    c = A.compare(meas)
    v = {r["measure"]: r["verdict"] for r in c["ansur"]}
    assert v == {"stature": "ok", "handlength": "fail", "handbreadth": "warn"}
    s = {r["segment"]: r["verdict"] for r in c["segments"]}
    assert s == {"upper_arm": "ok", "shank": "fail"}                        # 380 vs 432-434 mm: -12 %
    m = {r["segment"]: r["verdict"] for r in c["mass"]}
    assert m == {"head + neck": "ok", "pelvis alone": "fail", "hand": "warn"}


def test_smplx_neutral_measures(tmp_path):
    from fixtures.drink_water_v1 import smplx_available
    if not smplx_available():
        pytest.skip("SMPL-X neutral not available (hgb smplx install <zip>)")
    r = A.run("smplx/v1_1/neutral", tmp_path / "a.json")
    by = {x["measure"]: x for x in r["comparison"]["ansur"]}
    assert 1700 < by["stature"]["value"] < 1750 and by["stature"]["verdict"] == "ok"
    assert by["handlength"]["verdict"] == "ok" and by["footlength"]["verdict"] == "ok"
    mass = {x["segment"]: x for x in r["comparison"]["mass"]}
    assert mass["pelvis alone"]["verdict"] == "fail"                      # the known gap, reported not hidden
    assert (tmp_path / "a.json").exists()
