"""open_book perturbed starts (source/perturbation.yaml): the book and its bookmark move together (the bookmark is placed
by the book's own layout from params.book_pos / book_yaw_deg), so the generic single-object overrides do not apply.

    from hoigenbench.taskkit.perturb import overrides
    ov = overrides("open_book", "s3")       # uses this module's overrides()
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def protocol() -> dict:
    return yaml.safe_load((HERE / "source" / "perturbation.yaml").read_text())


def start_ids(which: str = "scoring") -> list[str]:
    return [s["id"] for s in protocol()[which]]


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    book = next(o for o in objs if o["type"] == "a4_book")
    bm = next(o for o in objs if o["type"] == "a4_bookmark")
    x, y = book["on_table"]
    book["on_table"] = [round(x + float(s["dx"]), 4), round(y + float(s["dy"]), 4)]
    book["yaw_deg"] = round(float(book.get("yaw_deg", 0.0)) + float(s["dyaw_deg"]), 2)
    z = float(bm["params"]["book_pos"][2])
    bm["params"]["book_pos"] = [book["on_table"][0], book["on_table"][1], z]
    bm["params"]["book_yaw_deg"] = book["yaw_deg"]
    bm["pos"] = [book["on_table"][0], book["on_table"][1], z]
    return {"objects": objs}
