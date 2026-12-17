"""The family's own plan for one bench start, exported for the GPU search (run in the repo venv, CPU only).

    python -m hoigenbench.motiongen.prior --object drinking_glass --side R --seed 0 --out <dir>
    -> <dir>/<object>_<side>_<seed>/scene.xml (the bench scene, compiled; it embeds the SMPL-X body: keep it local) and
       prior.json: the object view the policy sees (base, axis, radius, height, profile), the power family's palm
       height h, its default palm azimuth, the shoulder, and for each knuckle tilt of TILTS the wrap HandShape the
       family builds (HandModel.shape("wrap"): T_obj = the hand link in the object frame at azimuth 0, q_open / q_pre
       / q_closed / q_squeezed, the closure recipe, efforts, channels, approach direction, actuator ranges).

The search (motiongen.search) perturbs these through the parameters the family's TUNE already exposes (az_offset, h,
standoff, approach_v_max, aperture_extra, tilt_deg, the closure recipe via shape_kw, close_T / efforts via grasp_kw), so
a candidate found on the hand rig is verified on the bench unchanged as `hgb grasptest --family power --tune ...`.
Everything here is computed from what the policy sees (info / the first obs), as the family itself does.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TILTS = (5.0, 10.0, 15.0, 20.0, 25.0)


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    return repr(o)


def shape_record(shape) -> dict:
    pos, R = shape.T_obj
    return {"T_obj_pos": np.asarray(pos, float), "T_obj_R": np.asarray(R, float), "q_open": shape.q_open,
            "q_pre": shape.q_pre, "q_closed": shape.q_closed, "q_squeezed": shape.q_squeezed,
            "recipe": {k: shape.options.get(k) for k in ("fingers_by", "squeeze_from", "thumb_from", "thumb_squeeze_from",
                                                          "squeeze", "thumb_squeeze", "index_squeeze", "h", "tilt_deg")},
            "efforts": shape.efforts, "channels": list(shape.channels), "idle": list(shape.idle),
            "approach_dir_local": np.asarray(shape.approach_dir_local, float), "lo": shape.lo, "hi": shape.hi,
            "shoulder_az_offset": shape.shoulder_az_offset}


def export(obj: str, side: str, seed: int, out: Path, family: str = "power") -> Path:
    from hoigenbench.grasp import api, bench
    from hoigenbench.skills.executor import Plan, PlanExecutor
    entry = bench.resolve_entry(obj)
    work = Path(out) / f"{obj}_{side}_{seed}"
    work.mkdir(parents=True, exist_ok=True)
    phys = api.bench_physics(entry) or None
    task, env, pl, used = bench.make_env(entry, side, seed, work, physics=phys)
    obs = env.reset()
    info = env.info
    ex = PlanExecutor(info, Plan())
    ctx = ex.ctx
    ctx.obs = obs
    ctx.scene.update(obs)
    fam = api.load_family(family)
    name = entry["name"]
    ob = ctx.scene.obj(name)
    shapes, goals = {}, {}
    meta = None
    for t in TILTS:
        tune = api.family_tune(fam, {"tilt_deg": t})
        try:
            gs = fam.grasp_steps(entry, name, side, ctx, tune)
        except Exception as e:                              # noqa: BLE001  (a tilt the planner cannot solve)
            shapes[str(t)] = {"error": f"{type(e).__name__}: {e}"}
            continue
        sh = gs.shape
        shapes[str(t)] = shape_record(sh)
        P = sh.wrist_for(ob, region=(gs.meta.get("h"), None))
        goals[str(t)] = {"p": P.p, "R": P.R, "az": (P.meta or {}).get("az"), "h": (P.meta or {}).get("h")}
        if meta is None or t == 15.0:
            meta = gs.meta
    links = list(info["link_names"])
    sh_link = "RightArm" if side == "R" else "LeftArm"
    rec = {"object": name, "side": side, "seed": seed, "family": family, "family_version": api.family_version(fam),
           "tune": api.family_tune(fam), "placement": pl, "build": used, "physics": phys,
           "obj_view": {"base": np.asarray(ob.base, float), "axis": np.asarray(ob.axis, float),
                        "radius": getattr(ob, "radius", None), "height": getattr(ob, "height", None),
                        "profile": np.asarray(ob.profile, float), "mass": getattr(ob, "mass", None),
                        "pos": np.asarray(ob.pos, float), "quat": np.asarray(ob.quat, float)},
           "shoulder": np.asarray(obs["link_pos"][links.index(sh_link)], float),
           "meta": meta, "shapes": shapes, "goals": goals, "tilts": list(TILTS),
           "actuator_names": list(info["actuator_names"]), "grip_channels": list(info.get("grip_channels") or [])}
    (work / "prior.json").write_text(json.dumps(rec, indent=1, default=_js))
    return work


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    ap.add_argument("--side", default="R")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", default="power")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    w = export(a.object, a.side, a.seed, Path(a.out), a.family)
    print(w)


if __name__ == "__main__":
    main()
