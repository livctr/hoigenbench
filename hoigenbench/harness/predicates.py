"""Success predicates and search objectives, evaluated on one run's result.

A result is {"run": {...}, "audit": {...}, "metrics": {...}, ...}. Paths are dotted keys into `metrics`
(e.g. objects.cap.end_tilt_deg, grip.cap.slip_held.pos_mm_max, smoothness.reach.ldlj); a path that starts with "run."
or "audit." reads those sections instead.

Success items (all must hold):
    {steps: [reach, grasp] | all, status: done | [done, skipped]}      every listed step ended so (default done)
    {metric: <path>, lt|le|gt|ge|eq|ne: <value>}                      a comparison (a missing value fails)
    {metric: <path>, in: [v1, v2]}
    {no_error: true}                                                  the policy raised nothing, the sim stayed stable
    {audit_ok: true}                                                  the classified no-glue audit passed
    {all: [...]}, {any: [...]}, {not: item}

Objective (search.py maximises the mean over the tuned seeds of the per-run score):
    terms: [{success: 100}, {metric: <path>, w: -1.0, clip: [lo, hi], missing: <value>}]
A missing metric counts as `missing` (default: the clip bound that is worst for the term's sign, else 0).
"""
from __future__ import annotations

from .metrics import get

OPS = {"lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
       "eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "in": lambda a, b: a in b}
SYM = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!=", "in": "in"}


def lookup(res: dict, path: str):
    if path.startswith("run.") or path.startswith("audit."):
        return get(res, path)
    return get(res.get("metrics") or {}, path)


def _one(item, res: dict) -> tuple[bool, str]:
    if not isinstance(item, dict):
        raise ValueError(f"success item must be a mapping: {item!r}")
    if "steps" in item:
        steps = (res.get("metrics") or {}).get("steps") or {}
        names = list(steps) if item["steps"] == "all" else list(item["steps"])
        sts = item.get("status", "done")
        sts = [sts] if isinstance(sts, str) else list(sts)
        ok = bool(names) and all((steps.get(n) or {}).get("status") in sts for n in names)
        return ok, f"steps {item['steps'] if item['steps'] == 'all' else ','.join(names)} {'/'.join(sts)}"
    if "metric" in item:
        ops = [k for k in item if k in OPS]
        if len(ops) != 1:
            raise ValueError(f"success item {item}: give exactly one of {sorted(OPS)}")
        op = ops[0]
        v = lookup(res, item["metric"])
        label = f"{item['metric']} {SYM[op]} {item[op]}"
        if v is None:
            return False, label
        try:
            return bool(OPS[op](v, item[op])), label
        except TypeError:
            return False, label
    if "no_error" in item:
        ok = (res.get("run") or {}).get("error") is None
        return ok == bool(item["no_error"]), "no error"
    if "audit_ok" in item:
        a = (res.get("audit") or {}).get("ok")
        return (a is True) == bool(item["audit_ok"]), "audit ok"
    if "all" in item:
        parts = [_one(x, res) for x in item["all"]]
        return all(p[0] for p in parts), "all(" + "; ".join(p[1] for p in parts) + ")"
    if "any" in item:
        parts = [_one(x, res) for x in item["any"]]
        return any(p[0] for p in parts), "any(" + "; ".join(p[1] for p in parts) + ")"
    if "not" in item:
        ok, lab = _one(item["not"], res)
        return not ok, f"not({lab})"
    raise ValueError(f"unknown success item {item!r}")


def evaluate(items: list, res: dict) -> tuple[bool, dict]:
    crit = {}
    for it in items or []:
        ok, label = _one(it, res)
        k, n = label, 2
        while k in crit:
            k, n = f"{label} #{n}", n + 1
        crit[k] = bool(ok)
    return (all(crit.values()) if crit else False), crit


def score(objective: dict, res: dict) -> float:
    terms = (objective or {}).get("terms") or [{"success": 100.0}]
    s = 0.0
    for tm in terms:
        if "success" in tm:
            s += float(tm["success"]) * (1.0 if res.get("success") else 0.0)
            continue
        w = float(tm.get("w", 1.0))
        lo, hi = (tm.get("clip") or [None, None])
        v = lookup(res, tm["metric"])
        if v is None or isinstance(v, (dict, list, str)):
            v = tm.get("missing", (lo if w > 0 else hi) if (lo is not None or hi is not None) else 0.0)
            v = 0.0 if v is None else v
        v = float(v)
        if lo is not None:
            v = max(float(lo), v)
        if hi is not None:
            v = min(float(hi), v)
        s += w * v
    return s
