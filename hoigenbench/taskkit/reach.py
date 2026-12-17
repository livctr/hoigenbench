"""Reach classes for a task's declared contacts: tasks/<slug>/source/reach.yaml through
hoigenbench/validation/seated_reach.py (kinematics only: the seated SMPL-X neutral, body v3, drink_water's chair).

reach.yaml:

    contacts:                      # seated_reach.Contact fields (world frame, metres)
      - {cid: grasp_glass, side: R, kind: power, p: [0.13, 0.22, 0.79], n: [0, 1, 0], t: [0, 0, 1], r: 0.03}
      - {cid: press_button, side: R, kind: press, p: [0.10, 0.30, 0.76], n: [0, 0, -1], f: [0, 1, 0]}
      - {cid: far_shelf, side: R, kind: pinch, p: [...], n: [...], f: [...], decided: "class C accepted: text.md
         adaptation 2 (the lean is accepted)"}         # a C / D contact passes taskcheck only with a decision
    boxes:                         # extra keep-outs [lo, hi] (world); the task's table / counter / sink are added
      - {name: shelf, lo: [-0.3, 0.45, 0.74], hi: [0.3, 0.75, 1.10]}

kind: power | hook | pinch | press | palm; n = the palm normal (palm -> object); t = a handle's axis toward the thumb
end (power / hook); f = the finger direction (pinch / press / palm); r = handle radius; free = the free rotation angles
(deg); touch = box-name prefixes this contact touches. Classes: A arm only, B moderate lean, C larger lean, C* only at the
joint margins, D unreachable (seated_reach docstring).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def _boxes(spec: dict, extra: list) -> list:
    from hoigenbench.validation import seated_reach as SR
    out = []
    for it in (spec.get("scene") or {}).get("furniture") or []:
        p = it.get("params") or {}
        x0 = float((it.get("pos") or [0, 0, 0])[0])
        y0 = float((it.get("pos") or [0, 0, 0])[1])
        if it.get("type") == "table":
            w, d = float(p.get("width", 1.2)), float(p.get("depth", 0.8))
            out += SR.table(it["name"], x0 - w / 2, x0 + w / 2, y0, y0 + d, float(p.get("height", 0.74)),
                            float(p.get("top_thickness", 0.03)))
        elif it.get("type") in ("counter", "sink_counter"):
            w, d, h = float(p.get("width", 1.2)), float(p.get("depth", 0.61)), float(p.get("height", 0.91))
            if it.get("type") == "sink_counter":
                bx0, bx1, by0, by1 = (float(v) for v in p.get("basin", (-0.25, 0.25, 0.08, 0.48)))
                out += SR.sink_counter(it["name"], x0 - w / 2, x0 + w / 2, y0, y0 + d, h, basin=(x0 + bx0, x0 + bx1,
                                       y0 + by0, y0 + by1), depth=float(p.get("basin_depth", 0.20)), faucet=None)
            else:
                out.append(SR.B(it["name"], x0 - w / 2, x0 + w / 2, y0, y0 + d, 0.0, h))
        elif it.get("type") == "bed":
            w, L, h = float(p.get("width", 0.99)), float(p.get("length", 1.91)), float(p.get("height", 0.55))
            out.append(SR.B(it["name"], x0 - L / 2, x0 + L / 2, y0, y0 + w, 0.0, h))
    for b in extra or []:
        out.append(SR.B(b["name"], b["lo"][0], b["hi"][0], b["lo"][1], b["hi"][1], b["lo"][2], b["hi"][2]))
    return out


def classify(slug: str, out: Path | None = None) -> dict:
    """Solve every contact of tasks/<slug>/source/reach.yaml; returns {contacts: [...records], body, seconds} and
    writes results/authoring/taskcheck/<slug>_reach.json."""
    from hoigenbench.skills.kin import TRUNK
    from hoigenbench.validation import seated_reach as SR
    t0 = time.time()
    d = REPO / "tasks" / slug
    ry = yaml.safe_load((d / "source" / "reach.yaml").read_text()) or {}
    spec = yaml.safe_load((d / "task.yaml").read_text())
    boxes = _boxes(spec, ry.get("boxes") or [])
    env, kin = SR.build_kin()
    q_start = kin.d.qpos.copy()
    trunk_q0 = kin.get(list(TRUNK))
    hp = SR.hand_points(kin)
    base_ko = {s: kin.default_keep_outs(None, s, table=False, objects=False) for s in ("R", "L")}
    recs = []
    for c in ry.get("contacts") or []:
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items() if k in
              ("cid", "side", "kind", "p", "n", "t", "f", "r", "free", "touch", "required", "pair", "alt", "note")}
        con = SR.Contact(**kw)
        r = SR.solve_contact(kin, hp, con, boxes, base_ko, q_start, trunk_q0)
        r.pop("_qpos", None)
        if c.get("decided"):
            r["decided"] = c["decided"]
        recs.append(r)
        kin.d.qpos[:] = q_start
        kin._fk()
    res = {"slug": slug, "date": time.strftime("%Y-%m-%d %H:%M"), "contacts": recs,
           "boxes": [{"name": b.name, "lo": list(b.lo), "hi": list(b.hi)} for b in boxes],
           "seconds": round(time.time() - t0, 1)}
    out = out or (REPO / "results" / "authoring" / "taskcheck" / f"{slug}_reach.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return res
