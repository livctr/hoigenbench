"""Functional-realism suite infrastructure (hoigenbench.validation.functional): references, verdicts, check rows and
the evidence JSON for tools/build_viewer_site.py. No simulation: runs in well under a second."""
import json
import math

import pytest

from hoigenbench.validation import functional as F


def test_every_reference_is_well_formed():
    """Each human reference has a unit, a description, a source, an ok band inside its warn band, and a kind; the
    unverified ones are flagged (the references verifier's numbers replace them)."""
    for key, r in F.REFS.items():
        assert r.unit is not None and r.text and r.source, key
        assert r.kind in ("human", "design"), key
        if r.lo is not None and r.hi is not None:
            assert r.lo <= r.hi, key
        lo, hi = r.band()
        wl, wh = r.warn_band()
        assert wl <= lo and wh >= hi, key


def test_verdicts():
    r = F.Ref(10, 20, "x", "t", "s", warn=(5, 30))
    assert F.verdict(15, r) == "ok" and F.verdict(10, r) == "ok" and F.verdict(20, r) == "ok"
    assert F.verdict(7, r) == "warn" and F.verdict(25, r) == "warn"
    assert F.verdict(1, r) == "fail" and F.verdict(31, r) == "fail" and F.verdict(None, r) == "fail"
    one = F.Ref(110, None, "deg", "t", "s")
    assert F.verdict(117, one) == "ok" and F.verdict(1e9, one) == "ok"
    assert F.verdict(90, one) == "warn" and F.verdict(80, one) == "fail"     # default warn band: 25 % beyond the bound
    assert F.verdict(85, F.Ref(None, None, "N", "t", "s")) == "info"
    c = F.check("x.y", "g", "claim", "measure", None, "N", "forearm_rest_N", "gravcomp", not_measured="no contact")
    assert c["verdict"] == "info" and c["not_measured"] == "no contact"


def test_torsion_band_follows_du_bois():
    for Fn in (1.0, 2.0, 5.0, 10.0, 20.0):
        r = F.ref_band_at("torsion", Fn)
        mid = 6.74 * Fn ** -0.24
        assert r.lo < mid < r.hi and math.isclose(r.hi - mid, 1.31 * Fn ** -0.24)


def test_variant_suffixes():
    v = F.variant_spec("smplx_v3+dynamics=v3+limits=stiff")
    assert v["body"] == {"preset": "v3", "dynamics": "v3", "limits": "stiff"} and v["subject"] == F.SMPLX
    assert F.VARIANTS["smplx_v3"]["body"] == {"preset": "v3"}       # the registry is not mutated


def test_evidence_rows(tmp_path):
    """The evidence JSON carries one row per check id in the page's row schema, the SMPL-X v3 value as `ours`, c000
    beside it, the verdict of SMPL-X v3 and a note naming the owner of a gap."""
    rows = {
        "smplx_v3": [F.check("motion.a", "Free movement", "c", "m", 2500.0, "deg/s", "finger_mcp_peak_speed", "dynamics"),
                     F.check("motion.b", "Free movement", "c", "m", 0.15, "s", "elbow_t90", "dynamics")],
        "c000_v3": [F.check("motion.a", "Free movement", "c", "m", 2400.0, "deg/s", "finger_mcp_peak_speed", "dynamics")],
    }
    for v, cs in rows.items():
        F.write("motion", v, {"meta": {"variant": v}, "checks": cs}, tmp_path)
    ev = F.evidence(tmp_path)
    assert json.loads((tmp_path / "evidence_functional.json").read_text())["rows"] == json.loads(json.dumps(
        ev["rows"], default=F._json_default))
    a = next(r for r in ev["rows"] if r["id"] == "motion.a")
    b = next(r for r in ev["rows"] if r["id"] == "motion.b")
    for k in ("question", "group", "claim", "measure", "ours", "reference", "source", "verdict", "note", "c000",
              "replay"):
        assert k in a
    assert a["verdict"] == "fail" and "owner" in a["note"] and a["c000"].startswith("2400")
    assert b["verdict"] == "ok" and b["c000"] == "not measured"
    assert ev["tally"]["fail"] == 1 and ev["tally"]["ok"] == 1
    assert (tmp_path / "summary.md").exists()


@pytest.mark.parametrize("group", F.GROUPS)
def test_group_modules_import(group):
    import importlib
    mod = importlib.import_module(f"hoigenbench.validation.functional_{group}")
    assert callable(mod.run)
