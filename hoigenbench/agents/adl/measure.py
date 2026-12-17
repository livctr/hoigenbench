"""Generality measurement: task-specific vs generic lines, and library coverage.

    .venv/bin/python -m hoigenbench.agents.adl.measure

Counts non-blank, non-comment lines in hoigenbench/skills (generic) and hoigenbench/agents/adl/plans (task-specific),
checks that no skills module names a task id (grep for the ids in tasks/catalog.yaml), and estimates which of the
100 library tasks (tasks/adl_library.csv, with tasks/adl_triage.csv once present) are covered by the implemented
skills and object types: a task counts as covered when every entry of its triaged skill list is in SKILLS_DONE and
every object mechanism is in OBJECTS_DONE. Descriptive numbers, printed as a table for the report.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
# Status 2026-11-14, by evidence level. "implemented" = code in hoigenbench/skills that ran in a
# whole-plan run or a harness; "shown" = succeeded on seeds in a harness or a plan run.
SKILLS_SHOWN: set[str] = {"reach", "wrap grasp", "lift", "carry", "place", "stabilize", "regrasp"}      # bottle 6/6, cup stabilise 5/6
SKILLS_IMPLEMENTED: set[str] = SKILLS_SHOWN | {"tripod", "pinch", "unscrew", "screw", "pour"}         # pinch lands 5/5, carry fails; strokes/pour on rigs only
SKILLS_DONE: set[str] = SKILLS_SHOWN            # the coverage count uses the shown set; the implemented set is reported too
OBJECTS_DONE: set[str] = {"rigid", "thread", "liquid"}     # mechanisms of the triage's `mechanisms` column


def code_lines(path: Path) -> int:
    n = 0
    for f in sorted(path.rglob("*.py")):
        for line in f.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                n += 1
    return n


def task_ids() -> list[str]:
    import yaml
    cat = yaml.safe_load((REPO / "tasks" / "catalog.yaml").read_text())
    ids = []
    for item in (cat.get("tasks") or cat.get("scenarios") or []):
        ids.append(item["id"] if isinstance(item, dict) else str(item))
    return ids


def skills_mention_tasks() -> list[tuple[str, str]]:
    hits = []
    for f in (REPO / "hoigenbench" / "skills").glob("*.py"):
        text = f.read_text()
        for tid in task_ids():
            if re.search(rf"\b{re.escape(tid)}\b", text):
                hits.append((f.name, tid))
    return hits


def coverage() -> dict:
    """Tasks of the triage whose skill list is inside a skill set and whose mechanisms are inside OBJECTS_DONE, for
    the shown set and the implemented set; plus the tasks that need exactly one more skill (the next step)."""
    rows = list(csv.DictReader((REPO / "tasks" / "adl_library.csv").open()))
    tri = REPO / "tasks" / "adl_triage.csv"
    out = {"n_tasks": len(rows), "triage_present": tri.exists()}
    if not tri.exists():
        return out
    trows = list(csv.DictReader(tri.open()))
    mech_ok = {o.lower() for o in OBJECTS_DONE}
    for label, S in (("shown", SKILLS_SHOWN), ("implemented", SKILLS_IMPLEMENTED)):
        cov, one_more = [], Counter()
        for r in trows:
            skills = {s.strip().lower() for s in re.split(r"[;,]", r.get("skills", "")) if s.strip()}
            mechs = {s.strip().lower() for s in re.split(r"[;,]", r.get("mechanisms", "")) if s.strip()}
            if not mechs <= mech_ok:
                continue
            missing = skills - S
            if not missing:
                cov.append(r.get("id"))
            elif len(missing) == 1:
                one_more[next(iter(missing))] += 1
        out[label] = {"covered": cov, "n": len(cov), "one_skill_short": dict(one_more.most_common(6))}
    return out


def main() -> None:
    gen = code_lines(REPO / "hoigenbench" / "skills")
    spec = code_lines(REPO / "hoigenbench" / "agents" / "adl" / "plans")
    print(f"generic (hoigenbench/skills, incl. grip.py): {gen} lines; task-specific (agents/adl/plans): {spec} lines")
    print("skills naming a task id:", skills_mention_tasks() or "none")
    cov = coverage()
    print(f"coverage over the {cov['n_tasks']} library tasks (triage skills + mechanisms within rigid / thread / liquid):")
    for k in ("shown", "implemented"):
        if k in cov:
            print(f"  skills {k}: {cov[k]['n']} tasks {cov[k]['covered']}; one skill short: {cov[k]['one_skill_short']}")


if __name__ == "__main__":
    main()
