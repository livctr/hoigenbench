"""Family selection: which family planner grasps an object for an intent, from the families' own applicable() scores.

    rank(obj, intent)  -> [(family, score), ...] best first (families whose applicable() > 0; errors reported, not raised)
    choose(obj, intent, exclude=("legacy",)) -> the best family name, or None
    coverage(objects)  -> per object: the ranking, the catalog's primary family, and whether they agree

Pure functions of the catalog entry (no simulator), so a task plan (or the model under test) can call them. The
catalog's `family` is the human-judged primary family; applicable() is each planner's own claim. The bench
scores every family with applicable() > 0, so a disagreement is settled by measurement, not by the selector.
"""
from __future__ import annotations

from . import api


def rank(obj: dict, intent: str = "lift-hold-place", families: list[str] | None = None,
         include_legacy: bool = True) -> list[tuple[str, float]]:
    fams = api.available_families()
    out = []
    for n, mod in fams.items():
        if families is not None and n not in families:
            continue
        if n == "legacy" and not include_legacy:
            continue
        if isinstance(mod, str):
            continue
        try:
            s = float(mod.applicable(obj, api.norm_intent(intent)))
        except Exception:                                   # noqa: BLE001  (a planner bug must not hide the others)
            continue
        if s > 0:
            out.append((n, round(s, 3)))
    return sorted(out, key=lambda x: -x[1])


def choose(obj: dict, intent: str = "lift-hold-place", exclude: tuple = ("legacy",)) -> str | None:
    r = [x for x in rank(obj, intent) if x[0] not in exclude]
    if r:
        return r[0][0]
    r = rank(obj, intent)
    return r[0][0] if r else None


def coverage(objects: list[dict] | None = None, intent: str | None = None) -> list[dict]:
    """One row per catalog object: name, kind, benchable, catalog family, ranking (per intent: the entry's first intent
    unless given), chosen family, agreement."""
    objs = objects if objects is not None else api.catalog_objects()
    rows = []
    for o in objs:
        it = intent or (api.intents(o)[0] if api.intents(o) else "lift-hold-place")
        r = rank(o, it) if api.is_benchable(o) else []
        ch = next((n for n, _ in r if n != "legacy"), None)
        fam = api.entry_family(o)
        rows.append({"object": o.get("name"), "kind": o.get("kind", "free"), "benchable": api.is_benchable(o),
                     "intent": it, "catalog_family": fam, "ranking": r, "chosen": ch,
                     "agrees": (ch == fam) if (ch and fam) else None})
    return rows


def grasp_steps(obj: dict, name: str, side: str, ctx, intent: str = "lift-hold-place", family: str | None = None,
                tune: dict | None = None, exclude: tuple = ("legacy",), prefix: str | None = None):
    """For a task plan: the chosen family's GraspSteps for `obj` (catalog entry) named `name` in the scene, with its
    TUNE (+ `tune` overrides). Returns (family name, GraspSteps). The plan appends its own steps after
    `gs.grasped(side)`, ends the hold with ctx.blackboard[api.release_key(name)] = True, then gs.release(after).
    Opt-ins: prefix = gs.renamed(prefix): step names prefixed, the hold ends on api.release_key(name, prefix);
    tune["container_keep_outs"] = "geom" / names: ctx.kin.set_container_keep_outs(value, side) before planning
    (open containers as their own collision geoms for every later keep-out of this side; "capsule" restores)."""
    fam = family or choose(obj, intent, exclude=exclude)
    if fam is None:
        raise ValueError(f"no grasp family applies to {obj.get('name')} for {intent!r}")
    mod = api.load_family(fam)
    ck = (tune or {}).get("container_keep_outs")
    if ck is not None and hasattr(getattr(ctx, "kin", None), "set_container_keep_outs"):
        ctx.kin.set_container_keep_outs(ck, side)
    gs = mod.grasp_steps(obj, name, side, ctx, api.family_tune(mod, tune))
    return fam, (gs.renamed(prefix) if prefix else gs)
