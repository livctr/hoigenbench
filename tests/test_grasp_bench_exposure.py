"""Exposure of the grasp library to the model under test: skills "v2" = v1 + hoigenbench.grasp
(sanitized code, a geometry-only catalog, the model-facing API.md); the grasp package and the authoring kit never
reach a workspace otherwise. File copies only, no simulation."""
from __future__ import annotations

import yaml

from hoigenbench.agents import claude_code as C


def test_solution_dirs_exclude_grasp_and_taskkit():
    assert "grasp" in C.SOLUTION_DIRS and "taskkit" in C.SOLUTION_DIRS
    assert "v2" in C.SKILLS_VERSIONS and "hoigenbench.grasp" in C.SKILLS_ALLOWED_PREFIXES


def test_vendor_v2_has_the_grasp_library(tmp_path):
    r = C._vendor_skills(tmp_path, "v2")
    files = set(r["files"])
    for f in ("grasp/api.py", "grasp/bench.py", "grasp/select.py", "grasp/policy.py", "grasp/families/legacy.py",
              "grasp/catalog.yaml", "grasp/API.md", "skills/grasp.py", "harness/runner.py"):
        assert f in files, f
    lib = tmp_path / "hoigenbench"
    cat = yaml.safe_load((lib / "grasp" / "catalog.yaml").read_text())
    assert cat["objects"] and all(set(o) <= set(C.GRASP_CATALOG_FIELDS) for o in cat["objects"])
    text = "".join((lib / f).read_text() for f in files if f.startswith("grasp/"))
    assert not [w for w in C.SKILLS_FORBIDDEN if w in text]
    assert '"""' not in (lib / "grasp" / "api.py").read_text().split("\n", 3)[0]      # docstrings stripped


def test_vendor_v1_unchanged(tmp_path):
    r = C._vendor_skills(tmp_path, "v1")
    assert not any(f.startswith("grasp/") for f in r["files"]) and not (tmp_path / "hoigenbench" / "grasp").exists()
