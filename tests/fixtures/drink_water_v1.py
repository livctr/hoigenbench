"""drink_water task version 1 (2026-11-06 .. 11-13): SOMA-X clinicians/v2/c000 on body v2 (hand v2, pads, stiff
limits), seat 0.40 m. Version 2 (task.yaml since 2026-11-13) is the SMPL-X neutral body on body v3, seat 0.41 m.

Tests that check c000- or body-v2-specific numbers, or use drink_water as a convenient scene for sim / hand / harness
mechanics calibrated on c000, pin version 1 with `task_v1()` instead of `load_task("drink_water")`. An override's
`body:` merges into the version-1 block as it used to merge into task.yaml's (a preset replaces it).

    sys.path.insert(0, str(Path(__file__).parent)); from fixtures.drink_water_v1 import task_v1
"""
from __future__ import annotations

import copy

import pytest

from hoigenbench.tasks import Task
from hoigenbench.tasks import load_task as _load_task     # bound here: tests may monkeypatch hoigenbench.tasks.load_task

C000 = {"set": "clinicians", "version": "v2", "id": "c000"}
BODY_V2 = {"hand": "v2", "pads": "on", "limits": "stiff"}
SEAT_V1 = 0.40
SMPLX_NEUTRAL = {"set": "smplx", "version": "v1_1", "id": "neutral"}


def spec_v1(spec: dict) -> dict:
    """A drink_water task.yaml spec turned into version 1's (subject, body, seat, version)."""
    s = copy.deepcopy(spec)
    s["version"] = 1
    s["subject"] = dict(C000)
    s["body"] = dict(BODY_V2)
    for f in s.get("scene", {}).get("furniture", []):
        if f.get("type") == "chair":
            f["params"] = {**f.get("params", {}), "seat_height": SEAT_V1}
    return s


def task_v1():
    """drink_water as of task version 1 (a hoigenbench.tasks.Task)."""
    t = _load_task("drink_water")
    return Task(t.id, t.dir, spec_v1(t.spec))


def smplx_available() -> bool:
    """The SMPL-X neutral subject can be built (the user's model files) or is built already (generated files)."""
    from hoigenbench.sim import smplx_body as S
    if S.model_file("neutral").exists():
        return True
    st = S.status()["subjects"].get("neutral", {})
    return bool(st.get("built")) and st.get("generator") == S.GENERATOR_VERSION


needs_smplx = pytest.mark.skipif(not smplx_available(),
                                 reason="drink_water (task version 2) runs the SMPL-X neutral body: install the SMPL-X "
                                        "model files (`hgb smplx install <zip>`)")
