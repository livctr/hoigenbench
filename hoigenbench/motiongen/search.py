"""Batched evaluation and CEM search of the wrap parameters on the HandRig (GPU or CPU backend).

    python -m hoigenbench.motiongen.search --scene <dir with scene.xml + prior.json> --backend gpu \
        --pop 256 --iters 8 --seeds 1-8 --out results/gpu_motion/<run>
    python -m hoigenbench.motiongen.search --scene <dir> --backend cpu --eval prior --seeds 1-8   # one candidate, CPU

Output: <out>/cem.json (every iteration: mean, std, elite scores, best candidates with their rig metrics and the
`hgb grasptest --tune` JSON of each), <out>/top.json (the top candidates for bench verification).
The objective is the rig's stage score (contact 1, lifted 1, held 2, shaken 4) minus the human-likeness penalties of
controller.WrapController.result (grip / load outside the chosen 1.2-3.0 band, push before the lift, slip in the
hand, thumb outside its power window, hand-table force), averaged over the tuning starts (bench seeds 1-8 placements).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .controller import PNAMES, PRIOR, Prior, WrapController, from_unit, to_tune, to_unit
from .handrig import HandRig


def make_starts(obj_name: str, side: str, seeds) -> list[dict]:
    from hoigenbench.grasp import api
    entry = api.catalog_object(obj_name)
    return [api.placement(entry, side, int(s)) for s in seeds]


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def initial_qpos(rig: HandRig, C: WrapController) -> np.ndarray:
    q0 = rig.qpos_at(*rig.src_hand_pose)
    Q = np.tile(q0, (C.W, 1))
    base_R = C.R_c @ C.R_loc.T
    Q[:, rig.base_qadr] = rig.base_targets(C.p_start, base_R)
    oa = rig.obj_qadr
    Q[:, oa:oa + 2] = C.obj_base0[:, :2]
    yaw = np.radians(C.obj_yaw0)
    q_src = rig.src_qpos_obj[3:7]
    qy = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
    # q = q_yaw * q_src (yaw about world z on top of the nominal rest pose)
    w1, x1, y1, z1 = qy.T
    w2, x2, y2, z2 = q_src
    Q[:, oa + 3:oa + 7] = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
    return Q


def make_backend(kind: str, rig: HandRig, W: int, **kw):
    from . import rollout
    if kind == "gpu":
        kw.pop("noslip", None)
        return rollout.WarpBatch(rig, W, **kw)
    return rollout.CpuBatch(rig, W, noslip=kw.get("noslip", True))      # CPU: the scene's own solver (CG)


def evaluate(backend, rig: HandRig, prior: Prior, theta_unit: np.ndarray, starts: list[dict], nsub: int = 8,
             log_every: int = 0) -> tuple[np.ndarray, dict, dict]:
    """(candidate scores (N,), per-world metrics {k: (N, K)}, timing)."""
    C = WrapController(rig, prior, theta_unit, starts, dt=nsub * rig.model.opt.timestep)
    assert C.W == backend.W, (C.W, backend.W)
    Q = initial_qpos(rig, C)
    ctrl0 = np.tile(rig.init_ctrl(), (C.W, 1))
    ctrl0[:, rig.base_act] = Q[:, rig.base_qadr]
    backend.reset(Q, ctrl0)
    t0 = time.perf_counter()
    t_ctrl = 0.0
    s = backend.state()
    for k in range(C.n_ticks):
        tc = time.perf_counter()
        ctrl, grip = C.act(s)
        t_ctrl += time.perf_counter() - tc
        backend.tick(ctrl, grip, nsub)
        s = backend.state()
        if log_every and k % log_every == 0:
            print(f"  tick {k}/{C.n_ticks} phases {np.bincount(C.phase, minlength=8).tolist()}", flush=True)
        if (C.phase == 7).all():
            break
    wall = time.perf_counter() - t0
    sc, m = C.candidate_scores()
    steps = (k + 1) * nsub
    timing = {"wall_s": wall, "ctrl_s": t_ctrl, "ticks": k + 1, "world_steps": steps * C.W,
              "world_steps_per_s": steps * C.W / wall, "sim_s": steps * rig.model.opt.timestep}
    return sc, m, timing


def cem(backend_kind: str, rig: HandRig, prior: Prior, starts: list[dict], pop: int, iters: int, elite_frac: float,
        out: Path, seed: int = 0, init_std: float = 0.25, log=None, **bkw) -> dict:
    log = log or (lambda *a: print(*a, flush=True))
    rng = np.random.default_rng(seed)
    P = len(PNAMES)
    mu = to_unit(PRIOR)
    std = np.full(P, init_std)
    K = len(starts)
    B = make_backend(backend_kind, rig, pop * K, **bkw)
    hist = []
    best = []
    n_el = max(2, int(round(elite_frac * pop)))
    for it in range(iters):
        X = np.clip(mu + std * rng.standard_normal((pop, P)), 0.0, 1.0)
        X[0] = mu                                         # keep the current mean in the population
        if it == 0:
            X[1] = to_unit(PRIOR)
        sc, m, tm = evaluate(B, rig, prior, X, starts)
        order = np.argsort(-sc)
        el = X[order[:n_el]]
        mu = 0.7 * el.mean(axis=0) + 0.3 * mu             # smoothed update
        std = np.maximum(0.7 * el.std(axis=0) + 0.3 * std, 0.03)
        rates = {k: float(m[k].mean()) for k in ("contact_ok", "lifted", "held", "shaken")}
        top = []
        for j in order[:5]:
            top.append({"score": float(sc[j]), "theta_unit": X[j].tolist(),
                        "theta": dict(zip(PNAMES, np.round(from_unit(X[j]), 4).tolist())),
                        "shaken": float(m["shaken"][j].mean()), "held": float(m["held"][j].mean()),
                        "grip_load_med": float(np.nanmedian(m["grip_load"][j])) if np.isfinite(m["grip_load"][j]).any() else None,
                        "pushed_mm": float(m["pushed_mm"][j].mean()), "slip_mm": float(m["slip_mm"][j].mean()),
                        "thumb_out_deg": float(m["thumb_out_deg"][j].mean()), "tune": to_tune(X[j], prior, rig.side)})
        rec = {"iter": it, "score_mean": float(sc.mean()), "score_best": float(sc[order[0]]),
               "elite_mean": float(sc[order[:n_el]].mean()), "rates_population": rates,
               "prior_score": float(sc[1]) if it == 0 else None, "mu": mu.tolist(), "std": std.tolist(),
               "timing": tm, "top": top}
        hist.append(rec)
        best += top
        log(f"iter {it}: best {rec['score_best']:.2f} elite {rec['elite_mean']:.2f} mean {rec['score_mean']:.2f} "
            f"pop shaken {rates['shaken']:.2f} held {rates['held']:.2f} | {tm['world_steps_per_s']:,.0f} world-steps/s "
            f"wall {tm['wall_s']:.1f}s (ctrl {tm['ctrl_s']:.1f}s)" + (f" | prior {rec['prior_score']:.2f}" if it == 0 else ""))
        out.mkdir(parents=True, exist_ok=True)
        (out / "cem.json").write_text(json.dumps({"history": hist, "params": PNAMES, "starts": starts}, indent=1))
    best.sort(key=lambda r: -r["score"])
    # the final mean as a candidate too
    (out / "top.json").write_text(json.dumps({"final_mu": mu.tolist(), "final_tune": to_tune(mu, prior, rig.side),
                                              "final_theta": dict(zip(PNAMES, np.round(from_unit(mu), 4).tolist())),
                                              "best": best[:10]}, indent=1))
    return {"history": hist, "best": best[:10], "mu": mu}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="dir with scene.xml + prior.json (motiongen.prior)")
    ap.add_argument("--backend", default="gpu", choices=("gpu", "cpu"))
    ap.add_argument("--seeds", default="1-8")
    ap.add_argument("--pop", type=int, default=128)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--elite", type=float, default=0.1)
    ap.add_argument("--eval", default=None, help="'prior' or a JSON list of unit vectors: evaluate only")
    ap.add_argument("--noslip", type=int, default=1, help="CPU backend: keep the scene's noslip (1) or drop it (0)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solver", default="newton", help="GPU backend solver (newton: the batch waits for its slowest "
                    "world, and CG's 100 iterations cost 5.5x Newton's; the CPU bench's CG is the verifier)")
    ap.add_argument("--iterations", type=int, default=20)
    a = ap.parse_args(argv)
    sd = Path(a.scene)
    prior = Prior.load(sd / "prior.json")
    rig = HandRig.from_scene(str(sd / "scene.xml"), side=prior.d["side"], keep_noslip=bool(a.noslip))
    starts = make_starts(prior.d["object"], prior.d["side"], parse_seeds(a.seeds))
    if a.eval:
        if a.eval == "prior":
            X = np.atleast_2d(to_unit(PRIOR))
        elif a.eval.endswith(".json"):
            X = np.atleast_2d(np.array(json.loads(Path(a.eval).read_text())))
        else:
            X = np.atleast_2d(np.array(json.loads(a.eval)))
        B = make_backend(a.backend, rig, X.shape[0] * len(starts), noslip=bool(a.noslip), solver=a.solver,
                         iterations=a.iterations)
        sc, m, tm = evaluate(B, rig, prior, X, starts, log_every=60)
        res = {"scores": sc.tolist(), "timing": tm, "metrics": {k: np.asarray(v).tolist() for k, v in m.items()}}
        print(json.dumps({"scores": res["scores"], "timing": tm,
                          **{k: res["metrics"][k] for k in ("contact_ok", "lifted", "held", "shaken", "grip_load",
                                                            "pushed_mm", "slip_mm", "z_lift", "z_hold", "z_end",
                                                            "t_contact", "palm_N", "thumb_out_deg")}}, default=str))
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            tag = a.backend + ("" if a.backend == "gpu" else f"_noslip{int(bool(a.noslip))}")
            res["theta_unit"] = X.tolist()
            res["seeds"] = parse_seeds(a.seeds)
            (Path(a.out) / f"eval_{tag}.json").write_text(json.dumps(res, default=str))
        return
    out = Path(a.out or f"results/gpu_motion/{prior.d['object']}_{a.backend}")
    cem(a.backend, rig, prior, starts, a.pop, a.iters, a.elite, out, seed=a.seed, noslip=bool(a.noslip),
        solver=a.solver, iterations=a.iterations)


if __name__ == "__main__":
    main()
