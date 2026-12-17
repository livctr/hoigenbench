"""The shareable replay / evidence site and the SMPL-X licence: SMPL-X bundles are primitives only (human meshes
redacted at recording), check_no_mesh catches any SMPL-X mesh or skin payload, and tools/build_viewer_site.py labels
the SMPL-X runs and the SOMA-X c000 "before" runs, pairs them for side-by-side, and refuses a site that fails the
check. No SMPL-X model files needed (tiny stand-in models; subjects are just labels here)."""
import importlib.util
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hoigenbench.viz.replay import check_no_mesh, record_trajectory, redact_human_meshes, save_run

ROOT = Path(__file__).resolve().parents[1]
SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
C000 = {"set": "clinicians", "version": "v2", "id": "c000"}
XML = """<mujoco><asset><mesh name="hull" vertex="0 0 0 0.05 0 0 0 0.05 0 0 0 0.05"/>
  <mesh name="chairmesh" vertex="0 0 0 0.3 0 0 0 0.3 0 0 0 0.3"/></asset><worldbody>
  <geom name="floor" type="plane" size="1 1 0.1"/>
  <geom name="chair" type="mesh" mesh="chairmesh" pos="1 0 0"/>
  <body name="Hips" pos="0 0 0.5"><freejoint name="Hips"/><geom name="Hips_hull" type="mesh" mesh="hull" mass="1"/>
    <body name="Spine1" pos="0 0 0.1"><joint name="Spine1_flex" type="hinge" axis="1 0 0" range="-0.3 0.3"/>
      <geom name="Spine1_c" type="capsule" size="0.03 0.05" mass="1"/></body></body>
</worldbody></mujoco>"""


def _bundle(subject, name="rom", group="Body checks"):
    m = mujoco.MjModel.from_xml_string(XML)
    T = 4
    traj = {"time": np.arange(T) * 0.02, "qpos": np.tile(m.qpos0, (T, 1)), "qvel": np.zeros((T, m.nv)),
            "ctrl": np.zeros((T, m.nu))}
    from hoigenbench.sim.body import BODY_PRESETS
    return record_trajectory(m, traj, name, name, subject=subject, group=group, body=dict(BODY_PRESETS["v3"]),
                             log=None)


def test_smplx_bundle_is_primitives_only(tmp_path):
    b = _bundle(SMPLX)["meta"]
    assert b["primitives_only"] and b["dropped_human_meshes"] == 1 and "licence" in b
    t = {g["n"]: g["t"] for g in b["geoms"]}
    assert t["Hips_hull"] == "redacted" and t["Spine1_c"] == "capsule"
    assert t["chair"] == "mesh" and len(b["meshes"]) == 1          # furniture (not SMPL-X) keeps its mesh
    assert all("m" not in g for g in b["geoms"] if g["g"] in ("body", "hand", "pad"))
    c = _bundle(C000)["meta"]                                       # SOMA-X (Apache-2.0): hulls kept
    assert not c["primitives_only"] and len(c["meshes"]) == 2
    u = _bundle(None)["meta"]                                       # unknown subject: redacted
    assert u["primitives_only"] and u["dropped_human_meshes"] == 1
    d = save_run(_bundle(SMPLX), tmp_path / "data" / "smplx_v3")
    assert check_no_mesh(d) == [] and check_no_mesh(tmp_path) == []


def test_redaction_keeps_geom_indices():
    geoms = [{"n": "a", "g": "body", "t": "mesh", "m": 0}, {"n": "b", "g": "furniture", "t": "mesh", "m": 1},
             {"n": "c", "g": "hand", "t": "capsule"}]
    out, meshes, n = redact_human_meshes(geoms, [{"name": "h"}, {"name": "f"}])
    assert n == 1 and [g["n"] for g in out] == ["a", "b", "c"] and out[0]["t"] == "redacted"
    assert out[1]["m"] == 0 and meshes == [{"name": "f"}]


def test_check_no_mesh_flags_leaks(tmp_path):
    bad = tmp_path / "data" / "x" / "rom"
    bad.mkdir(parents=True)
    meta = {"subject": SMPLX, "geoms": [{"n": "Hips_hull", "g": "body", "t": "mesh", "m": 0}],
            "meshes": [{"name": "Hips", "v": [0.0] * 9, "f": [0, 1, 2]}]}
    (bad / "bundle.json").write_text(json.dumps(meta))
    (tmp_path / "geometry_tpose.json").write_text("{}")
    (tmp_path / "evidence.json").write_text(json.dumps({"sections": [{"skin": {"vertices": [1, 2, 3]}}]}))
    probs = check_no_mesh(tmp_path)
    assert any("human mesh" in p for p in probs) and any("geometry file" in p for p in probs)
    assert any("skin" in p for p in probs)
    meta["subject"] = C000                                          # the same mesh on a SOMA-X subject is fine
    (bad / "bundle.json").write_text(json.dumps(meta))
    assert not any("human mesh" in p for p in check_no_mesh(bad))


def _builder(monkeypatch, res: Path):
    spec = importlib.util.spec_from_file_location("bvs_test", ROOT / "tools" / "build_viewer_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RES", res)
    monkeypatch.setattr(mod, "SMPLX", res / "smplx")
    return mod


def test_site_labels_pairs_and_licence_gate(tmp_path, monkeypatch):
    res = tmp_path / "results" / "body_v3"
    save_run(_bundle(C000), res / "viewer" / "data" / "v2")
    save_run(_bundle(SMPLX), res / "smplx" / "viewer" / "data" / "smplx_v3")
    save_run(_bundle(SMPLX, "cup_of_water_s0", "Cup of water"), res / "smplx" / "grasp2" / "viewer" / "v3p_ns10")
    save_run(_bundle(C000, "cup_of_water_s0", "Cup of water"), res / "cup" / "viewer" / "v2_ns10")
    mod = _builder(monkeypatch, res)
    site = tmp_path / "site"
    assert mod.main(["--out", str(site), "--c000-cup-variants", "v2_ns10", "--cup-variants", "v3p_ns10"]) == 0
    idx = json.loads((site / "data" / "index.json").read_text())
    v = idx["variants"]
    assert list(v)[:2] == ["smplx_v3", "smplx_v3p_ns10"] and idx["prefer"][0] == "smplx_v3"
    assert v["smplx_v3"]["label"] == "SMPL-X neutral, body v3" and v["c000_v2"]["label"] == "SOMA-X c000, body v3"
    assert v["smplx_v3"]["compare"][0] == "c000_v2" and v["smplx_v3p_ns10"]["compare"][0] == "c000_v2_ns10"
    assert idx["start"] == {"name": "cup_of_water_s0", "variant": "smplx_v3p_ns10"}
    assert v["smplx_v3p_ns10"]["label"] == "SMPL-X neutral, body v3, noslip 10"
    ev = json.loads((site / "evidence.json").read_text())
    # the argument: Q1 / Q2 claim rows; with no SMPL-X evidence inputs here every SMPL-X measurement shows as
    # "pending" (never dropped); every row says what kind of claim it is (calibrated / validated / derived /
    # descriptive) and carries its references with a verification level; the closing lists the known gaps, what is
    # not modelled and what is not measured yet
    assert [q["id"] for q in ev["questions"]] == ["q1", "q2"]
    assert set(ev["kinds"]) == {"calibrated", "validated", "derived", "descriptive"}
    for q in ev["questions"]:
        assert q["rows"] and all(r["verdict"] in ("ok", "warn", "fail", "gap", "info", "pending") for r in q["rows"])
        assert all({"claim", "ours", "reference", "source", "verdict", "kind", "refs"} <= set(r) for r in q["rows"])
        assert all(r["kind"] in ev["kinds"] for r in q["rows"])
        assert all(x["level"] in ("exact", "close", "secondary", "unverified", "n/a") for r in q["rows"]
                   for x in r["refs"])
    q1 = ev["questions"][0]["rows"]
    assert any(r["verdict"] == "pending" and r["ours"] == "not measured yet" for r in q1)
    assert any(r["kind"] == "calibrated" for r in q1)                              # calibrations labelled as such
    assert ev["closing"]["items"] and ev["closing"]["pending"] and ev["closing"]["gaps"]
    assert all({"n", "area", "gap", "source"} <= set(g) for g in ev["closing"]["gaps"])
    assert not list(site.rglob("*.bin"))                            # published as gzip + base64 text
    # a leaked SMPL-X mesh (bypassing the recorder's redaction) fails the build
    leak = res / "smplx" / "viewer" / "data" / "smplx_v3" / "rom" / "bundle.json"
    meta = json.loads(leak.read_text())
    meta["meshes"] = [{"name": "Hips", "v": [0.0] * 9, "f": [0, 1, 2]}]
    next(g for g in meta["geoms"] if g["n"] == "Hips_hull").update(t="mesh", m=0)
    leak.write_text(json.dumps(meta))
    shutil.rmtree(site)
    assert mod.main(["--out", str(site), "--c000-cup-variants", "v2_ns10", "--cup-variants", "v3p_ns10"]) == 1


def test_view_falls_back_to_c000(monkeypatch):
    """hgb view's World: an SMPL-X subject that cannot be built falls back to clinicians/v2/c000 with a note."""
    from hoigenbench.viz import FALLBACK_SUBJECT, VIEW_SUBJECT, live, parse_subject
    import hoigenbench.viz.world as W
    built = []

    class Fake:
        def __init__(self, body=None, table=False, task=None, subject=None):
            built.append(subject)
            if subject and subject.get("set") == "smplx":
                raise FileNotFoundError("SMPL-X model file not found: hgb smplx install <zip>")

    monkeypatch.setattr(W, "World", Fake)
    notes = []
    live.make_world({}, dict(VIEW_SUBJECT), log=notes.append)
    assert built == [VIEW_SUBJECT, FALLBACK_SUBJECT] and "note" in notes[0] and "clinicians/v2/c000" in notes[0]
    assert parse_subject("smplx/v1_1/neutral") == VIEW_SUBJECT
    with pytest.raises(ValueError):
        parse_subject("smplx/neutral")
    def missing(**kw):
        raise FileNotFoundError("no body.xml")

    monkeypatch.setattr(W, "World", missing)
    with pytest.raises(FileNotFoundError):                         # a SOMA-X subject's error is not swallowed
        live.make_world({}, dict(FALLBACK_SUBJECT), log=notes.append)


def test_view_defaults():
    import argparse
    from hoigenbench.viz import add_view_args
    p = argparse.ArgumentParser()
    add_view_args(p)
    a = p.parse_args([])
    assert a.preset == "v3" and a.subject == "smplx/v1_1/neutral"
    a = p.parse_args(["--subject", "clinicians/v2/c000", "--preset", "v2"])
    assert a.preset == "v2" and a.subject == "clinicians/v2/c000"


def test_argument_rows_from_inputs(tmp_path, monkeypatch):
    """Claim rows are data-driven: an anthropometry result and a pad probe result turn pending rows into verdicts."""
    res = tmp_path / "results" / "body_v3"
    mod = _builder(monkeypatch, res)
    from hoigenbench.validation import anthropometry as A
    meas = {"stature": {"value_mm": 1725.0, "how": "x"}, "sittingheight": {"value_mm": 957.0, "how": "x"},
            "sitting_ratio": {"value": 0.555, "how": "x"}, "handlength": {"value_mm": 192.5, "how": "x"},
            "stature_m": 1.725, "segments": {"thigh": {"value_mm": 374.0, "how": "x"}},
            "mass_pct": {"pelvis alone": 20.7, "thigh": 11.4}}
    (res / "smplx").mkdir(parents=True)
    (res / "smplx" / "anthropometry.json").write_text(json.dumps({"comparison": A.compare(meas)}))
    rows = mod.q1_rows({"variants": {}})
    by = {r["claim"]: r for r in rows}
    assert by["Stature is in the adult range"]["verdict"] == "ok"
    assert by["Sitting height / stature is in the adult range"]["verdict"] == "warn"
    pel = by["Pelvis alone: share of body mass"]
    assert pel["verdict"] == "fail" and "20.8 cm" in pel["note"]               # the known gap, explained in the row
    assert by["Thigh length (joint centres) matches the literature"]["verdict"] == "ok"
