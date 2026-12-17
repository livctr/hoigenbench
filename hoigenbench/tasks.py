"""Task registry: the benchmark's scenarios live in tasks/<id>/ and are listed in tasks/catalog.yaml.

A scenario is a folder with task.yaml (scene + episode + subject), text.md (what the model under test is told) and
rubric.py (build_rubric() -> hoigenbench.rubric.Rubric worth 100 points). See tasks/README.md.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO / "tasks"


@dataclass
class Task:
    id: str
    dir: Path
    spec: dict[str, Any] = field(repr=False)

    @property
    def title(self) -> str:
        return self.spec.get("title", self.id)

    @property
    def status(self) -> str:
        return self.spec.get("status", "stub")

    @property
    def implemented(self) -> bool:
        return self.status == "implemented"

    @property
    def episode(self) -> dict[str, Any]:
        ep = {"duration_s": 120.0, "settle_s": 1.0, "control_hz": 60, "sim_dt": 0.002}
        ep.update(self.spec.get("episode", {}))
        return ep

    @property
    def scene(self) -> dict[str, Any]:
        return self.spec.get("scene", {})

    @property
    def subject(self) -> dict[str, str]:
        return self.spec.get("subject", {"set": "clinicians", "version": "v2", "id": "c000"})

    @cached_property
    def text(self) -> str:
        p = self.dir / self.spec.get("text", "text.md")
        return p.read_text() if p.exists() else ""

    def load_rubric(self):
        """Import tasks/<id>/rubric.py and return its build_rubric()."""
        p = self.dir / self.spec.get("rubric", "rubric.py")
        mod_name = f"hgb_task_{self.id}_rubric"
        spec = importlib.util.spec_from_file_location(mod_name, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.build_rubric()


def load_task(task_id: str) -> Task:
    d = TASKS_DIR / task_id
    spec = yaml.safe_load((d / "task.yaml").read_text())
    assert spec["id"] == task_id, f"{d}/task.yaml has id {spec['id']!r}"
    return Task(task_id, d, spec)


def catalog() -> dict[str, Any]:
    return yaml.safe_load((TASKS_DIR / "catalog.yaml").read_text())


def list_tasks(status: str | None = None) -> list[Task]:
    out = [load_task(s["id"]) for s in catalog()["scenarios"]]
    return [t for t in out if status is None or t.status == status]
