"""search.py: stage-level automated parameter search on exact-resume trials (2026-12-03). DEV ONLY.

    .venv/bin/python tools/search.py SPEC.yaml [--out DIR] [--slots 6] [--dry] [--continue] [--rescore]
    .venv/bin/python tools/search.py SPEC.yaml --make-ckpt 2.0 4.0     # the base run (fixed env, knob defaults) + checkpoints

Each trial = reference/run_ref.py --resume-from <ckpt> (exact resume, hoigenbench/exact_resume.py) with the trial's
knob values, stopped early once the stage under test is decided (--stop-after / --stop-on-fail, hoigenbench/
early_stop.py) or at the time limit. Trials run in parallel, --slots at a time (nice 10,
single-threaded BLAS). Methods: Latin hypercube (or random / grid) start that includes the defaults, optional successive
halving of that start over shorter horizons, then cross-entropy (CEM, elitist) generations. Output in --out (default
<spec dir>/<spec stem>): results.jsonl (one record per trial: knobs, objective, feasible, valid, raw measurements),
table.md (ranked), best.json; prints the best knobs and an env line.

Knob delivery (spec `knobs:` entries): `env: VAR` sets that env var (plans that read os.environ,
e.g. lamp_bulb LB_FT); `json_env: VAR, key: K` merges K into the JSON object in env var VAR (sharpen_pencil SN); neither:
the knob goes into $HGB_KNOBS (JSON), read by reference/_lib/knobs.py `knob(name, default)`.

Objective (spec `objective:`): stage targets' result (pass / fail / undecided weights), events fired by the stop time,
weighted score items, the score total, log metrics (object tilt / displacement / contact force, with optional hard
`max`), an optional python hook, and the MOTION BAR from tools/trunk_rate.py, tools/trunk_episodes.py (arm-trunk and
hand / forearm-thigh pairs, body-on-furniture impacts) and tools/joint_ranges.py over the trial's live window
[checkpoint t, end]. motion.mode "constraint" (default) makes a motion-bar violation infeasible whatever the score;
"penalty" subtracts w_violation per violation; caveats always cost w_caveat. Ranking: feasible first, then objective.

Validity guard: every trial's summary.json `resume` is read: replay_exact, live_check and env_obs_mismatch == [] (the
restored state = the recorded one). A trial whose knob changed an action BEFORE the checkpoint is invalid (never ranked)
and, with `fallback: auto` (default; or a list of ckpt jsons), re-run from the latest checkpoint at or before its first
mismatching frame; later trials then start there. Sim sources: a checkpoint restores exactly only under the simulator
sources it was taken with (Env.scene_hash includes their hash; otherwise Env.restore maps joints by name, approximate):
the search refuses a stale checkpoint (`on_source_change: remake` re-makes it first) and aborts if hoigenbench/sim/
changes during the search.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")
TOOLS = ROOT / "tools"
RUN_REF = ROOT / "reference" / "run_ref.py"

MOTION_DEFAULTS = {"mode": "constraint", "trunk_reject": 60.0, "trunk_caveat": 40.0, "pair_peak": 70.0, "pair_50_s": 0.1,
                   "impact_peak": 70.0, "impact_short_s": 0.5, "impact_median_frac": 0.4, "joint_adl_s": 1.0,
                   "joint_min_s": 0.2, "stop_caveat_s": 1.0, "w_violation": 50.0, "w_caveat": 2.0, "w_stop": 0.0}
STAGE_DEFAULTS = {"pass": 100.0, "fail": -50.0, "undecided": -25.0}


# ---------------------------------------------------------------------------------------------------------------- spec
def load_spec(path: Path) -> dict:
    txt = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        import yaml
        spec = yaml.safe_load(txt)
    else:
        spec = json.loads(txt)
    for k in ("slug", "plan", "knobs"):
        if k not in spec:
            raise SystemExit(f"spec {path}: missing '{k}'")
    base = path.parent

    def rp(p):
        if p is None:
            return None
        q = Path(p)
        if q.is_absolute():
            return q
        for cand in (ROOT / q, base / q):
            if cand.exists():
                return cand.resolve()
        return (ROOT / q).resolve()
    spec["plan"] = str(rp(spec["plan"]))
    if spec.get("ckpt"):
        spec["ckpt"] = str(rp(spec["ckpt"]))
    fb = spec.get("fallback", "auto")
    if isinstance(fb, list):
        spec["fallback"] = [str(rp(x)) for x in fb]
    obj = spec.setdefault("objective", {})
    if obj.get("python"):
        f, _, fn = str(obj["python"]).partition(":")
        obj["python"] = f"{rp(f)}:{fn or 'objective'}"
    stop = spec.setdefault("stop", {})
    stop.setdefault("after", [])
    stop.setdefault("pad_s", 0.5)
    stop.setdefault("on_fail", True)
    stop.setdefault("timeout_s", 1800)
    for k in spec["knobs"]:
        k.setdefault("type", "choice" if "values" in k else "float")
        if k["type"] == "choice":
            k.setdefault("default", k["values"][0])
        else:
            if "low" not in k or "high" not in k:
                raise SystemExit(f"knob {k['name']}: low / high needed")
            k.setdefault("default", 0.5 * (k["low"] + k["high"]))
    return spec


def sim_source_hash() -> str:
    """The simulator's source hash as hoigenbench/sim/env.py _source_hash() computes it (recomputed on each call: an
    edit of any hoigenbench/sim/ file invalidates every checkpoint)."""
    import hashlib

    import mujoco
    h = hashlib.sha1()
    h.update(f"mujoco {mujoco.__version__}".encode())
    root = ROOT / "hoigenbench" / "sim"
    for f in sorted(root.rglob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def ckpt_source_hash(ckpt_json) -> str | None:
    ck = ckpt_meta(ckpt_json)
    z = np.load(Path(ckpt_json).parent / ck["env_snapshot"], allow_pickle=False)
    return json.loads(str(z["meta"])).get("source_hash")


def preflight(spec, args, out: Path) -> None:
    """A checkpoint taken with other simulator sources cannot be restored EXACTLY: Env.scene_hash includes the source
    hash, so Env.restore takes its mapped path (joints by name + mj_forward; HGB_SNAPSHOT_ALLOW_SOURCE_CHANGE=1 only
    permits that approximate restore; measured: env_obs_mismatch link_pos / obj_pos / ..., scores off). on_source_change:
    abort (default) or remake = a new base run (spec env + knob defaults) with checkpoints at the same times, cut just after
    the last one, in <out>/base_<hash>/; the spec's ckpt then points there."""
    old, now = ckpt_source_hash(spec["ckpt"]), sim_source_hash()
    if old == now:
        return
    sys.path.insert(0, str(ROOT))
    from hoigenbench import exact_resume as xr
    ck = ckpt_meta(spec["ckpt"])
    if ck.get("sim_files"):
        cur = xr.sim_files()
        changed = sorted(k for k in set(ck["sim_files"]) | set(cur) if ck["sim_files"].get(k) != cur.get(k))
        if changed and all(k.startswith("objects/") for k in changed):
            print(f"NOTE sim sources changed since the checkpoint, only sim/objects ({changed}): exact_resume's guard checks "
                  f"each trial (scene hooks, compiled model) and refuses it if the edit reaches this scene", flush=True)
            return
    snap = Path(spec["ckpt"]).with_suffix(".npz")
    newer = [str(f.relative_to(ROOT)) for f in sorted((ROOT / "hoigenbench" / "sim").rglob("*.py"))
             if f.stat().st_mtime > snap.stat().st_mtime]
    msg = (f"checkpoint {spec['ckpt']} was taken with other simulator sources (hash {str(old)[:10]} -> {now[:10]}); "
           f"sim files newer than it: {newer or '(none newer: an older file came back)'}")
    if spec.get("on_source_change", "abort") != "remake":
        raise SystemExit(f"{msg}. An exact resume needs the same sources: re-make the checkpoint (--make-ckpt, or "
                         f"on_source_change: remake in the spec).")
    cks = sorted(Path(spec["ckpt"]).parent.glob("ckpt_*.json")) if spec.get("fallback", "auto") == "auto" else \
        [Path(spec["ckpt"])] + [Path(c) for c in (spec.get("fallback") or [])]
    times = sorted({float(ckpt_meta(c)["t_asked"]) for c in cks})
    d = out / f"base_{now[:10]}"
    want = d / "ckpt" / Path(spec["ckpt"]).name
    if not want.exists() or ckpt_source_hash(want) != now:
        print(f"WARNING {msg}; on_source_change remake: base run with checkpoints {times} -> {d}", flush=True)
        cmd = trial_cmd(spec, args, d, None, max(times) + 0.5, snapshot=times)
        d.mkdir(parents=True, exist_ok=True)
        rc, wall = run_cmd(cmd, knob_env(spec, defaults(spec)), out / f"base_{now[:10]}.log", spec["stop"]["timeout_s"] * 3)
        print(f"  base run rc {rc}, {wall:.0f} s", flush=True)
        if not want.exists():
            raise SystemExit(f"remake failed: {want} not written (see {out}/base_{now[:10]}.log)")
    spec["ckpt"] = str(want)
    if isinstance(spec.get("fallback"), list):
        spec["fallback"] = [str(d / "ckpt" / Path(c).name) for c in spec["fallback"]]


def ckpt_meta(path) -> dict:
    d = json.loads(Path(path).read_text())
    d["_path"] = str(path)
    return d


# ---------------------------------------------------------------------------------------------------------- sampling
def num_knobs(spec):
    return [k for k in spec["knobs"] if k["type"] != "choice"]


def to_u(k, v) -> float:
    lo, hi = float(k["low"]), float(k["high"])
    if k.get("log") and lo > 0:
        return (math.log(float(v)) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (float(v) - lo) / (hi - lo) if hi > lo else 0.5


def from_u(k, u):
    u = float(np.clip(u, 0.0, 1.0))
    lo, hi = float(k["low"]), float(k["high"])
    v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if (k.get("log") and lo > 0) else lo + u * (hi - lo)
    if k["type"] == "int":
        return int(round(v))
    r = k.get("round")
    return round(v, int(r)) if r is not None else round(v, 6)


def defaults(spec) -> dict:
    return {k["name"]: k["default"] for k in spec["knobs"]}


def key_of(knobs: dict) -> str:
    return json.dumps({k: knobs[k] for k in sorted(knobs)}, sort_keys=True)


def sample_init(spec, n, method, rng) -> list[dict]:
    ks = spec["knobs"]
    nk = num_knobs(spec)
    out = []
    if method == "grid":
        axes = []
        for k in ks:
            if k["type"] == "choice":
                axes.append(list(k["values"]))
            else:
                m = int(k.get("grid", max(2, round(n ** (1.0 / max(1, len(nk)))))))
                axes.append(sorted({from_u(k, u) for u in np.linspace(0, 1, m)}))
        import itertools
        for combo in itertools.product(*axes):
            out.append({k["name"]: v for k, v in zip(ks, combo)})
        return out
    if method == "lhs":
        U = np.zeros((n, len(nk)))
        for j in range(len(nk)):
            U[:, j] = (rng.permutation(n) + rng.random(n)) / n
    else:
        U = rng.random((n, len(nk)))
    ch = {}
    for k in ks:
        if k["type"] == "choice":
            vals = list(k["values"])
            seq = [vals[i % len(vals)] for i in range(n)]
            rng.shuffle(seq)
            ch[k["name"]] = seq
    for i in range(n):
        d, j = {}, 0
        for k in ks:
            if k["type"] == "choice":
                d[k["name"]] = ch[k["name"]][i]
            else:
                d[k["name"]] = from_u(k, U[i, j])
                j += 1
        out.append(d)
    return out


def sample_cem(spec, pool: list[dict], n, cfg, rng, state, seen: set) -> list[dict]:
    """Elitist cross-entropy: Gaussian over the normalised numeric knobs and a smoothed categorical per choice knob, fitted
    to the best max(2, elite x valid) trials so far (feasible first, then objective)."""
    ranked = sorted(pool, key=rank_key, reverse=True)
    ne = max(2, int(math.ceil(float(cfg.get("elite", 0.34)) * len(ranked))))
    el = ranked[:ne]
    nk = num_knobs(spec)
    smooth, smin = float(cfg.get("smooth", 0.7)), float(cfg.get("sigma_min", 0.03))
    if nk:
        U = np.array([[to_u(k, r["knobs"][k["name"]]) for k in nk] for r in el])
        mu = U.mean(0)
        sd = U.std(0) if len(U) > 1 else np.full(len(nk), 0.2)
        prev = state.get("sigma")
        sd = sd if prev is None else smooth * sd + (1 - smooth) * prev
        sd = np.maximum(sd, smin)
        if prev is None:
            sd = np.maximum(sd, float(cfg.get("sigma0", 0.15)))
        state["sigma"], state["mu"] = sd, mu
    probs = {}
    for k in spec["knobs"]:
        if k["type"] == "choice":
            vals = list(k["values"])
            c = np.array([sum(1 for r in el if r["knobs"][k["name"]] == v) for v in vals], float) + 0.5
            probs[k["name"]] = (vals, c / c.sum())
    out, tries = [], 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        d = {}
        if nk:
            u = rng.normal(state["mu"], state["sigma"])
            for k, x in zip(nk, u):
                d[k["name"]] = from_u(k, x)
        for name, (vals, p) in probs.items():
            d[name] = vals[int(rng.choice(len(vals), p=p))]
        d = {k["name"]: d[k["name"]] for k in spec["knobs"]}
        kk = key_of(d)
        if kk in seen:
            continue
        seen.add(kk)
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------------------- trials
def knob_env(spec, knobs: dict) -> dict:
    env = {str(k): str(v) for k, v in (spec.get("env") or {}).items()}
    hk, js = dict(spec.get("fixed_knobs") or {}), {}
    for k in spec["knobs"]:
        v = knobs[k["name"]]
        if k.get("env"):
            env[k["env"]] = str(v)
        elif k.get("json_env"):
            js.setdefault(k["json_env"], {})[k.get("key", k["name"])] = v
        else:
            hk[k["name"]] = v
    for var, d in js.items():
        base = json.loads(env.get(var) or os.environ.get(var) or "{}")
        base.update(d)
        env[var] = json.dumps(base)
    if hk:
        env["HGB_KNOBS"] = json.dumps(hk)
    return env


def trial_cmd(spec, args, out_dir: Path, ckpt: str | None, horizon: float | None, snapshot=None) -> list[str]:
    cmd = ["nice", "-n", str(args.nice), PY, str(RUN_REF),
           spec["slug"], spec["plan"], str(out_dir)]
    if spec.get("start"):
        cmd += ["--start", str(spec["start"])]
    if ckpt:
        cmd += ["--resume-from", ckpt]
    st = spec["stop"]
    if ckpt and st.get("after"):
        cmd += ["--stop-after", *[str(x) for x in st["after"]], "--stop-pad", str(st["pad_s"])]
    if ckpt and st.get("on_fail"):
        cmd += ["--stop-on-fail"]
    if horizon is not None:
        cmd += ["--max-seconds", f"{float(horizon):.3f}"]
    if snapshot:
        cmd += ["--snapshot-at", *[str(x) for x in snapshot]]
    return cmd


def run_cmd(cmd, env_add, log_path: Path, timeout):
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    env.update(env_add)
    t0 = time.time()
    with open(log_path, "w") as f:
        f.write("# env " + json.dumps(env_add) + "\n# cmd " + " ".join(cmd) + "\n")
        f.flush()
        try:
            p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=str(ROOT))
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, time.time() - t0


# ------------------------------------------------------------------------------------------------------- measurements
_EP = re.compile(r"^(.+?)\s+(-?[\d.]+)-\s*(-?[\d.]+) peak\s+([\d.]+) N, >50 N ([\d.]+) s(?:, median\s+([\d.]+) N)?")


def _tool(args, timeout=300):
    try:
        return subprocess.run([PY, *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT)).stdout
    except Exception as e:                                   # noqa: BLE001
        return f"ERROR {e!r}"


def _episodes(txt, first_section):
    sec, out = first_section, []
    for ln in txt.splitlines():
        if ln.startswith("-- "):
            h = ln[3:]
            sec = ("sum" if h.startswith("limb vs whole trunk") else "legs" if h.startswith("leg pairs") else
                   "furn_body" if h.startswith("body links vs fixed") else "furn_hand" if h.startswith("hand vs fixed")
                   else "info")
            continue
        m = _EP.match(ln)
        if m:
            out.append({"sec": sec, "pair": m.group(1).strip(), "t0": float(m.group(2)), "t1": float(m.group(3)),
                        "peak": float(m.group(4)), "s50": float(m.group(5)),
                        "median": None if m.group(6) is None else float(m.group(6))})
    return out


def motion_raw(run: Path, t0: float, t1: float, need_furniture=True) -> dict:
    """Raw motion-bar measurements of `run` restricted to [t0, t1] (episodes overlapping the window)."""
    raw = {"window": [round(t0, 3), round(t1, 3)]}
    tr = _tool([TOOLS / "trunk_rate.py", run, f"{t0:.3f}", f"{t1:.3f}"])
    m = re.search(r"trunk Chest/Hips peak ([\d.]+) deg/s at ([\d.]+) s; time > 40: ([\d.]+) s, > 60: ([\d.]+) s", tr)
    raw["trunk"] = ({"peak": float(m.group(1)), "t": float(m.group(2)), "s40": float(m.group(3)), "s60": float(m.group(4))}
                    if m else {"error": tr.strip()[-300:]})
    mn = MOTION_DEFAULTS["joint_min_s"]
    jr = _tool([TOOLS / "joint_ranges.py", run, f"{mn}", f"{t0:.3f}", f"{t1:.3f}"])
    rows = []
    for ln in jr.splitlines()[1:]:
        p = ln.split()
        if len(p) >= 7:
            try:
                rows.append({"joint": p[0], "t0": float(p[1]), "t1": float(p[2]), "dur": float(p[3]), "min": float(p[4]),
                             "max": float(p[5]), "margin": float(p[6]), "why": " ".join(p[7:])})
            except ValueError:
                pass
    raw["joints"] = rows
    te = _tool([TOOLS / "trunk_episodes.py", run, "--sum-trunk", "--legs"])
    eps = _episodes(te, "pair")
    if need_furniture and (run / "scene.xml").exists():
        eps += _episodes(_tool([TOOLS / "trunk_episodes.py", run, "--furniture"]), "info")
    raw["episodes"] = [e for e in eps if e["t1"] >= t0 - 1e-6 and e["t0"] <= t1 + 1e-6]
    return raw


def motion_judge(raw: dict, cfg: dict) -> tuple[list, list, float]:
    """(violations, caveats, extra penalty) of the motion bar."""
    c = dict(MOTION_DEFAULTS, **(cfg or {}))
    viol, cav = [], []
    tr = raw.get("trunk") or {}
    if "peak" in tr:
        if tr["peak"] > c["trunk_reject"]:
            viol.append(f"trunk {tr['peak']:.0f} deg/s at {tr['t']:.2f}")
        elif tr["peak"] > c["trunk_caveat"]:
            cav.append(f"trunk {tr['peak']:.0f} deg/s")
    else:
        cav.append("trunk_rate failed")
    for e in raw.get("episodes", []):
        s, p = e["sec"], e["pair"]
        counted = (s == "pair" or (s == "sum" and "arm|trunk" in p) or
                   (s == "legs" and ("hand|" in p or "forearm|" in p)))
        if counted and (e["peak"] > c["pair_peak"] or e["s50"] > c["pair_50_s"]):
            viol.append(f"{p} {e['peak']:.0f} N ({e['s50']:.2f} s>50) at {e['t0']:.2f}")
        if s in ("furn_body", "furn_hand") and e["peak"] > c["impact_peak"]:
            dur = e["t1"] - e["t0"]
            med = e["median"] if e["median"] is not None else e["peak"]
            if dur < c["impact_short_s"] or med < c["impact_median_frac"] * e["peak"]:
                viol.append(f"impact {p} {e['peak']:.0f} N in {dur:.2f} s at {e['t0']:.2f}")
    pen = 0.0
    for r in raw.get("joints", []):
        if "ADL" in r["why"]:
            (viol if r["dur"] >= c["joint_adl_s"] else cav).append(f"{r['joint']} {r['why']} {r['dur']:.1f} s")
        elif r["dur"] >= c["stop_caveat_s"]:
            pen += c["w_stop"] * r["dur"]
    return viol, cav, pen


def _ents(run: Path):
    m = json.loads((run / "log_meta.json").read_text())
    return m


def log_metrics(run: Path, specs: list, t0: float, t1: float) -> dict:
    """Generic log metrics over [t0, t1]: obj_tilt_max (deg, vs the window start), obj_disp_max / obj_end_disp (m),
    obj_end_z (m), contact_peak (N, summed per frame over entity pairs matching a / b), contact_time (s above thr)."""
    if not specs:
        return {}
    z = np.load(run / "log.npz", allow_pickle=True)
    meta = _ents(run)
    t = z["t"]
    i0, i1 = int(np.searchsorted(t, t0)), int(np.searchsorted(t, t1, "right"))
    i1 = max(i1, i0 + 1)
    out = {}
    for s in specs:
        kind, nm = s["kind"], s.get("name") or f"{s['kind']}:{s.get('body', '')}{s.get('a', '')}{s.get('b', '')}"
        try:
            if kind.startswith("obj_"):
                j = list(meta["object_names"]).index(s["body"])
                P = z["obj_pos"][i0:i1, j].astype(float)
                if kind == "obj_tilt_max":
                    Q = z["obj_quat"][i0:i1, j].astype(float)       # w x y z
                    w, x, y, zz = Q.T
                    up = np.stack([2 * (x * zz + w * y), 2 * (y * zz - w * x), 1 - 2 * (x * x + y * y)], 1)
                    ref = up[0] if s.get("ref", "start") == "start" else np.array([0, 0, 1.0])
                    v = float(np.degrees(np.arccos(np.clip(up @ ref, -1, 1))).max())
                elif kind == "obj_disp_max":
                    v = float(np.linalg.norm(P - P[0], axis=1).max())
                elif kind == "obj_end_disp":
                    v = float(np.linalg.norm(P[-1] - P[0]))
                elif kind == "obj_end_z":
                    v = float(P[-1, 2])
                else:
                    raise ValueError(kind)
            elif kind in ("contact_peak", "contact_time"):
                E = meta["entity_names"]
                A = {i for i, n in enumerate(E) if fnmatch.fnmatchcase(n, s["a"])}
                B = {i for i, n in enumerate(E) if fnmatch.fnmatchcase(n, s["b"])}
                cf, ca, cb, F = z["contact_frame"], z["contact_a"], z["contact_b"], z["contact_force"]
                sel = (cf >= i0) & (cf < i1)
                f = np.zeros(len(t))
                for fr, a, b, ff in zip(cf[sel], ca[sel], cb[sel], F[sel]):
                    if (a in A and b in B) or (a in B and b in A):
                        f[fr] += float(ff)
                if kind == "contact_peak":
                    v = float(f.max())
                else:
                    v = float((f > float(s.get("thr", 20.0))).sum() * np.median(np.diff(t)))
            else:
                raise ValueError(f"unknown metric kind {kind}")
        except Exception as e:                               # noqa: BLE001
            out[nm] = {"error": repr(e)}
            continue
        out[nm] = v
    return out


def measure(spec, run: Path, t_win0: float) -> dict:
    """Every raw measurement the objective needs from a finished trial directory."""
    raw = {"ok": False}
    try:
        summ = json.loads((run / "summary.json").read_text())
    except Exception as e:                                   # noqa: BLE001
        raw["error"] = f"no summary.json ({e!r})"
        return raw
    sc = json.loads((run / "score.json").read_text())
    raw.update(ok=True, total=summ.get("total"), audit_ok=summ.get("audit_ok"), run_error=summ.get("error"),
               resume=summ.get("resume"), stop=summ.get("stop"))
    raw["events"] = {e["id"]: e.get("t") for e in sc.get("events", [])}
    raw["items"] = {it["id"]: it.get("points") for it in sc.get("items", [])}
    try:
        m = json.loads((run / "log_meta.json").read_text())
        z = np.load(run / "log.npz", allow_pickle=True)
        t1 = float(z["t"][-1])
        raw["t_end"] = t1
        raw["n_frames"] = int(m.get("n_frames", 0))
        raw["wall_run_s"] = m.get("wall_time_s")
    except Exception as e:                                   # noqa: BLE001
        raw["error"] = f"log: {e!r}"
        return raw
    ob = spec.get("objective", {})
    mo = dict(MOTION_DEFAULTS, **(ob.get("motion") or {}))
    if mo["mode"] != "off":
        raw["motion"] = motion_raw(run, t_win0, t1)
    raw["metrics"] = log_metrics(run, ob.get("metrics") or [], t_win0, t1)
    if ob.get("python"):
        f, _, fn = ob["python"].partition(":")
        import importlib.util
        sp = importlib.util.spec_from_file_location("search_obj", f)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        try:
            raw["python"] = getattr(mod, fn)(run, raw)
        except Exception as e:                               # noqa: BLE001
            raw["python"] = {"error": repr(e)}
    return raw


def score(spec, rec: dict) -> dict:
    """Objective from the raw measurements (pure: --rescore re-applies an edited objective without new sims)."""
    raw, ob = rec.get("raw") or {}, spec.get("objective", {})
    res = {"objective": None, "feasible": False, "parts": {}, "violations": [], "caveats": []}
    if not raw.get("ok"):
        res["violations"] = [raw.get("error", "trial failed")]
        return res
    parts = {}
    stw = dict(STAGE_DEFAULTS, **(ob.get("stage") or {}))
    tg = ((raw.get("stop") or {}).get("targets") or {})
    stat = {n: (tg.get(n) or {}).get("status", "undecided") for n in spec["stop"].get("after", [])}
    if stat:
        parts["stage"] = sum(stw.get(s, stw["undecided"]) for s in stat.values()) / len(stat)
    ff = (raw.get("stop") or {}).get("first_fail")
    if ff and ob.get("fail_anywhere") is not None:
        parts["fail_anywhere"] = float(ob["fail_anywhere"])
    t_end = raw.get("t_end", 1e9)
    ev = raw.get("events", {})
    parts["events"] = sum(float(w) for e, w in (ob.get("events") or {}).items()
                          if ev.get(e) is not None and ev[e] <= t_end + 1e-6)
    it = raw.get("items", {})
    parts["items"] = sum(float(w) * float(it.get(i) or 0.0) for i, w in (ob.get("items") or {}).items())
    if ob.get("total"):
        parts["total"] = float(ob["total"]) * float(raw.get("total") or 0.0)
    viol, cav = [], []
    mv = 0.0
    for s in ob.get("metrics") or []:
        nm = s.get("name") or f"{s['kind']}:{s.get('body', '')}{s.get('a', '')}{s.get('b', '')}"
        v = (raw.get("metrics") or {}).get(nm)
        if not isinstance(v, (int, float)):
            cav.append(f"metric {nm} missing ({v})")
            continue
        if s.get("max") is not None and v > float(s["max"]):
            viol.append(f"{nm} {v:.4g} > max {s['max']}")
        if s.get("min") is not None and v < float(s["min"]):
            viol.append(f"{nm} {v:.4g} < min {s['min']}")
        vv = min(v, float(s["cap"])) if s.get("cap") is not None else v
        mv += float(s.get("w", 0.0)) * vv
    parts["metrics"] = mv
    py = raw.get("python")
    if isinstance(py, (int, float)):
        parts["python"] = float(py)
    elif isinstance(py, dict):
        pw = ob.get("python_w") or {}
        parts["python"] = sum(float(pw.get(k, 0.0)) * float(v) for k, v in py.items() if isinstance(v, (int, float)))
    mo = dict(MOTION_DEFAULTS, **(ob.get("motion") or {}))
    if mo["mode"] != "off" and raw.get("motion"):
        mvi, mca, pen = motion_judge(raw["motion"], mo)
        parts["motion"] = -mo["w_caveat"] * len(mca) - pen - (mo["w_violation"] * len(mvi) if mo["mode"] == "penalty" else 0.0)
        cav += mca
        if mo["mode"] == "constraint":
            viol += [f"MOTION {v}" for v in mvi]
        else:
            cav += [f"motion {v}" for v in mvi]
    if ob.get("require_pass") and any(s != "pass" for s in stat.values()):
        viol.append("stage not passed: " + ", ".join(f"{n} {s}" for n, s in stat.items()))
    if ob.get("audit", True) and raw.get("audit_ok") is False:
        viol.append("audit not OK")
    res.update(objective=round(sum(parts.values()), 4), parts={k: round(v, 3) for k, v in parts.items()},
               violations=viol, caveats=cav, stage=stat)
    res["feasible"] = bool(rec.get("valid")) and not viol
    return res


def rank_key(r):
    """valid, then feasible, then objective; ties go to the EARLIER trial (trial 0 = the defaults)."""
    return (bool(r.get("valid")), bool(r.get("feasible")), r["objective"] if r.get("objective") is not None else -1e18,
            -int(r.get("id", 0)))


def _r(x, n=2):
    return round(float(x), n) if isinstance(x, (int, float)) else x


# ------------------------------------------------------------------------------------------------------------- driver
class Search:
    def __init__(self, spec, args, out: Path):
        self.spec, self.args, self.out = spec, args, out
        self.lock = threading.Lock()
        self.recs: list[dict] = []
        self.next_id = 0
        self.ckpt = spec.get("ckpt")
        self.seen: set = set()
        self.cem_state: dict = {}
        self.rng = np.random.default_rng(int((spec.get("search") or {}).get("seed", 0)))
        self.abort = None
        (out / "trials").mkdir(parents=True, exist_ok=True)

    # -- bookkeeping
    def _id(self):
        with self.lock:
            i = self.next_id
            self.next_id += 1
            return i

    def save(self, rec):
        with self.lock:
            self.recs.append(rec)
            with open(self.out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    def fallbacks(self, frame_limit: int) -> list[str]:
        fb = self.spec.get("fallback", "auto")
        if fb in (None, "none", False):
            return []
        cands = fb if isinstance(fb, list) else sorted(str(p) for p in Path(self.ckpt).parent.glob("ckpt_*.json"))
        metas = [ckpt_meta(c) for c in cands]
        ok = [m for m in metas if int(m["frame"]) <= frame_limit]
        return [m["_path"] for m in sorted(ok, key=lambda m: -int(m["frame"]))]

    # -- one trial
    def trial(self, knobs: dict, phase: str, horizon: float | None, ckpt: str | None = None, parent=None) -> dict:
        ckpt = ckpt or self.ckpt
        tid = self._id()
        d = self.out / "trials" / f"t{tid:03d}"
        ck = ckpt_meta(ckpt)
        hz = horizon if horizon is not None else self.spec["stop"].get("max_seconds")
        cmd = trial_cmd(self.spec, self.args, d, ckpt, hz)
        env = knob_env(self.spec, knobs)
        d.mkdir(parents=True, exist_ok=True)
        rc, wall = run_cmd(cmd, env, d.parent / f"t{tid:03d}.log", self.spec["stop"]["timeout_s"])
        rec = {"id": tid, "phase": phase, "knobs": knobs, "horizon": hz, "ckpt": ckpt, "ckpt_t": float(ck["t"]),
               "ckpt_frame": int(ck["frame"]), "rc": rc, "wall_s": round(wall, 1), "dir": str(d), "parent": parent,
               "sim_src": sim_source_hash()[:10]}
        try:
            txt = (d.parent / f"t{tid:03d}.log").read_text()
            if "simulator's sources changed" in txt or "exact resume refused" in txt:
                rec["error_kind"] = "source_changed"
                self.abort = ("the simulator's sources changed during the search (a hoigenbench/sim/ file was edited); "
                              "re-make the checkpoint (on_source_change: remake) and start a new --out")
        except OSError:
            pass
        raw = measure(self.spec, d, float(ck["t"]))
        rec["raw"] = raw
        rs = raw.get("resume") or {}
        rec["replay_exact"] = rs.get("replay_exact")
        rec["first_mismatch"] = rs.get("first_mismatch")
        rec["env_obs_mismatch"] = rs.get("env_obs_mismatch")
        rec["valid"] = (bool(raw.get("ok")) and rs.get("replay_exact") is True and rs.get("live_check") is True
                        and rs.get("env_obs_mismatch") == [])
        if raw.get("ok") and rs.get("env_obs_mismatch"):
            rec["invalid_why"] = f"restore inexact: restored obs differ from the recorded ones in {rs['env_obs_mismatch']}"
        elif raw.get("ok") and rs.get("replay_exact") is False:
            rec["invalid_why"] = f"replay inexact from {rs.get('first_mismatch')}"
        elif raw.get("ok") and rs.get("live_check") is not True:
            rec["invalid_why"] = f"live_check {rs.get('live_check')}"
        rec.update(score(self.spec, rec))
        if not self.spec.get("keep_scene", False):
            try:
                (d / "scene.xml").unlink()
            except OSError:
                pass
        self.save(rec)
        self.say(rec)
        if raw.get("ok") and rs.get("replay_exact") is False:
            fm = rec["first_mismatch"] or {}
            fbs = [c for c in self.fallbacks(int(fm.get("frame", 0))) if c != ckpt]
            if fbs:
                with self.lock:
                    moved = self.ckpt != fbs[0] and ckpt_meta(fbs[0])["frame"] < ckpt_meta(self.ckpt)["frame"]
                    if moved:
                        self.ckpt = fbs[0]
                print(f"  t{tid:03d} INVALID (replay inexact from frame {fm.get('frame')} t {fm.get('t')}): re-run from "
                      f"{Path(fbs[0]).name}" + (" (later trials start there too)" if moved else ""), flush=True)
                return self.trial(knobs, phase, horizon, fbs[0], parent=tid)
            print(f"  t{tid:03d} INVALID (replay inexact, frame {fm.get('frame')}) and no earlier checkpoint: discarded",
                  flush=True)
        return rec

    def say(self, r):
        st = ",".join(f"{k}:{v}" for k, v in (r.get("stage") or {}).items())
        kv = " ".join(f"{k}={v}" for k, v in r["knobs"].items())
        stop = (r["raw"].get("stop") or {})
        print(f"t{r['id']:03d} {r['phase']:<7} {kv} | obj {r.get('objective')} feas {int(bool(r.get('feasible')))} "
              f"valid {int(bool(r.get('valid')))} | {st} stop {stop.get('reason')}@{_r(stop.get('t_stop'))} | "
              f"viol {len(r.get('violations') or [])} | {r['wall_s']} s", flush=True)

    def batch(self, pts, phase, horizon=None):
        if self.abort:
            raise SystemExit(f"search aborted: {self.abort}")
        with ThreadPoolExecutor(max_workers=self.args.slots) as ex:
            futs = [ex.submit(self.trial, p, phase, horizon) for p in pts]
            res = [f.result() for f in futs]
        if self.abort:
            self.table()
            raise SystemExit(f"search aborted after {phase}: {self.abort}")
        return res

    def final_pool(self):
        fin = [r for r in self.recs if r.get("horizon") == self.spec["stop"].get("max_seconds") and r.get("valid")]
        return fin

    # -- methods
    def run(self):
        sp, cfg = self.spec, dict(self.spec.get("search") or {})
        n0 = int(cfg.get("n_init", 2 * self.args.slots))       # batches run in lock step: use multiples of --slots
        meth = cfg.get("method", "lhs")
        if not any(r["phase"] == "init" or r["phase"].startswith("rung") for r in self.recs):
            pts = sample_init(sp, n0, meth, self.rng)
            if cfg.get("include_default", True):
                d0 = defaults(sp)
                pts = [d0] + [p for p in pts if key_of(p) != key_of(d0)][: max(0, n0 - 1) if meth != "grid" else None]
            for p in pts:
                self.seen.add(key_of(p))
            hv = cfg.get("halving")
            if hv and hv.get("rungs"):
                eta = float(hv.get("eta", 2))
                surv = pts
                for i, h in enumerate(hv["rungs"]):
                    rs = self.batch(surv, f"rung{i}", float(h))
                    # complete = the run stopped by itself before the rung horizon (decided + pad, failed, plan end)
                    done_full = [r for r in rs if (r["raw"].get("stop") or {}).get("reason") == "plan_end" or (
                        (r["raw"].get("stop") or {}).get("reason") in ("decided", "failed")
                        and (r["raw"].get("stop") or {}).get("t_stop") is not None)]
                    open_ = [r for r in rs if r not in done_full]
                    keep = sorted(open_, key=rank_key, reverse=True)[: max(1, int(math.ceil(len(open_) / eta)))]
                    keep_ids = {r["id"] for r in keep}
                    # a trial already decided within the short horizon is complete: count it at the final horizon
                    for r in done_full:
                        r2 = dict(r, horizon=sp["stop"].get("max_seconds"), phase=f"rung{i}+", promoted_from=r["id"])
                        self.save(r2)
                    surv = [r["knobs"] for r in keep if r not in done_full and r["id"] in keep_ids]
                    print(f"-- rung {i} (horizon {h}): kept {len(surv)} of {len(rs)} (+{len(done_full)} complete)",
                          flush=True)
                if surv:
                    self.batch(surv, "init")
            else:
                self.batch(pts, "init")
        else:
            for r in self.recs:
                self.seen.add(key_of(r["knobs"]))
        cc = dict(cfg.get("cem") or {})
        iters, pop = int(cc.get("iters", 2)), int(cc.get("pop", self.args.slots))
        done_g = max([int(r["phase"][3:]) for r in self.recs if r["phase"].startswith("cem")] or [0])
        for g in range(done_g + 1, iters + 1):
            pool = self.final_pool()
            if len(pool) < 2:
                print("-- CEM skipped: fewer than 2 valid trials", flush=True)
                break
            pts = sample_cem(sp, pool, pop, cc, self.rng, self.cem_state, self.seen)
            if not pts:
                print("-- CEM: no new points (converged on a grid)", flush=True)
                break
            mu = self.cem_state.get("mu")
            print(f"-- CEM gen {g}: {len(pts)} trials; mean " + (", ".join(
                f"{k['name']}={from_u(k, u)}" for k, u in zip(num_knobs(sp), mu)) if mu is not None else "-"), flush=True)
            self.batch(pts, f"cem{g}")

    # -- report
    def table(self):
        sp = self.spec
        pool = [r for r in self.recs if r.get("horizon") == sp["stop"].get("max_seconds")]
        ranked = sorted(pool, key=rank_key, reverse=True)
        names = [k["name"] for k in sp["knobs"]]
        L = [f"# search {sp['slug']} {Path(sp['plan']).name} ({len(self.recs)} trial records, {len(pool)} at the full "
             f"horizon)", "", "| rank | id | phase | " + " | ".join(names) +
             " | objective | feasible | valid | stage | events | t_stop | violations / caveats | wall s |",
             "|" + "---|" * (len(names) + 11)]
        for i, r in enumerate(ranked):
            ev = ",".join(e for e, t in (r["raw"].get("events") or {}).items() if t is not None)
            st = ",".join(f"{k}:{v}" for k, v in (r.get("stage") or {}).items())
            vc = "; ".join((r.get("violations") or [])[:3] + [f"(c) {c}" for c in (r.get("caveats") or [])[:2]])
            L.append(f"| {i + 1} | t{r['id']:03d} | {r['phase']} | " + " | ".join(str(r["knobs"][n]) for n in names) +
                     f" | {r.get('objective')} | {int(bool(r.get('feasible')))} | {int(bool(r.get('valid')))} | {st} | {ev} | "
                     f"{_r((r['raw'].get('stop') or {}).get('t_stop'))} | {vc} | {r.get('wall_s')} |")
        inv = [r for r in self.recs if not r.get("valid")]
        if inv:
            L += ["", f"Invalid (not ranked): " + "; ".join(
                f"t{r['id']:03d} ({r.get('invalid_why') or r.get('error_kind') or (r.get('raw') or {}).get('error')})"
                for r in inv)]
        srcs = sorted({r.get("sim_src") for r in self.recs if r.get("sim_src")})
        if len(srcs) > 1:
            L += ["", f"WARNING: trials ran under {len(srcs)} simulator source hashes {srcs} (hoigenbench/sim/ edited during "
                      f"the search)."]
        walls = [r["wall_s"] for r in self.recs if r.get("rc") == 0 and "promoted_from" not in r]
        if walls:
            L += ["", f"Trials: {len(walls)} run, wall median {np.median(walls):.1f} s, mean {np.mean(walls):.1f} s."]
        (self.out / "table.md").write_text("\n".join(L) + "\n")
        if ranked:
            b = ranked[0]
            best = {"knobs": b["knobs"], "objective": b.get("objective"), "feasible": b.get("feasible"),
                    "valid": b.get("valid"), "id": b["id"], "dir": b["dir"], "env": knob_env(sp, b["knobs"]),
                    "parts": b.get("parts"), "violations": b.get("violations"), "caveats": b.get("caveats")}
            (self.out / "best.json").write_text(json.dumps(best, indent=1, default=str))
            print("\n".join(L[:min(len(L), 4 + 12)]))
            env = " ".join(f"{k}={json.dumps(v) if not v.replace('.', '', 1).replace('-', '', 1).isdigit() else v}"
                           for k, v in best["env"].items())
            print(f"\nBEST t{b['id']:03d} obj {b.get('objective')} feasible {b.get('feasible')}: {b['knobs']}\nENV {env}")
        return ranked


def make_ckpt(spec, args, out: Path, times):
    d = out / "base"
    cmd = trial_cmd(spec, args, d, None, spec.get("base_max_seconds"), snapshot=times)
    env = knob_env(spec, defaults(spec))
    d.mkdir(parents=True, exist_ok=True)
    rc, wall = run_cmd(cmd, env, out / "base.log", spec["stop"]["timeout_s"] * 3)
    print(f"base run rc {rc} wall {wall:.1f} s -> {d}")
    print((out / "base.log").read_text().splitlines()[-1][:600])
    for p in sorted((d / "ckpt").glob("ckpt_*.json")):
        print("  checkpoint", p)
    plj = d / "plan_log.json"
    if plj.exists():
        sys.path.insert(0, str(ROOT / "reference"))
        try:
            from _lib import stageplan as SP
            stt = SP.stage_times(str(plj))
            if stt:
                print("  stage entry times:", stt)
        except Exception:                                    # noqa: BLE001
            pass
        steps = json.loads(plj.read_text()).get("steps", {})
        for n, s in steps.items():
            print(f"  step {n:<16} {s.get('status'):<8} {s.get('t_start')} -> {s.get('t_end')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slots", type=int, default=6)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--dry", action="store_true", help="print the first trials' knobs, env and commands; run nothing")
    ap.add_argument("--continue", dest="cont", action="store_true", help="load results.jsonl and go on")
    ap.add_argument("--rescore", action="store_true", help="re-apply the spec's objective to results.jsonl; no sims")
    ap.add_argument("--make-ckpt", type=float, nargs="+", default=None, help="base run with checkpoints at these t")
    a = ap.parse_args(argv)
    sp_path = Path(a.spec).resolve()
    spec = load_spec(sp_path)
    out = Path(a.out).resolve() if a.out else sp_path.parent / sp_path.stem
    out.mkdir(parents=True, exist_ok=True)
    if a.make_ckpt:
        return make_ckpt(spec, a, out, a.make_ckpt)
    if not spec.get("ckpt"):
        raise SystemExit("spec needs ckpt: (make one with --make-ckpt T ..)")
    if spec.get("allow_source_change"):
        raise SystemExit("allow_source_change is not supported: a restore across a sim source change is approximate "
                         "(Env.restore's mapped path). Use on_source_change: remake.")
    if not a.rescore and not a.dry:
        preflight(spec, a, out)
    s = Search(spec, a, out)
    if a.dry:
        cfg = spec.get("search") or {}
        pts = [defaults(spec)] + sample_init(spec, int(cfg.get("n_init", 2 * a.slots)), cfg.get("method", "lhs"), s.rng)
        for p in pts[:4]:
            print(p, knob_env(spec, p))
        print(" ".join(trial_cmd(spec, a, out / "trials" / "tXXX", s.ckpt, spec["stop"].get("max_seconds"))))
        return 0
    if a.cont or a.rescore:
        rp = out / "results.jsonl"
        if rp.exists():
            s.recs = [json.loads(ln) for ln in rp.read_text().splitlines() if ln.strip()]
            s.next_id = 1 + max([r["id"] for r in s.recs] or [-1])
            fbs = [r["ckpt"] for r in s.recs if r.get("parent") is not None]
            if fbs:
                s.ckpt = min(fbs, key=lambda c: ckpt_meta(c)["frame"])
    if a.rescore:
        for r in s.recs:
            r.update(score(spec, r))
        (out / "results.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in s.recs))
        s.table()
        return 0
    if not a.cont and (out / "results.jsonl").exists():
        raise SystemExit(f"{out}/results.jsonl exists: use --continue, --rescore or another --out")
    (out / "spec.used.json").write_text(json.dumps(spec, indent=1, default=str))
    t0 = time.time()
    s.run()
    print(f"-- search done: {len(s.recs)} records in {(time.time() - t0) / 60:.1f} min")
    s.table()
    return 0


if __name__ == "__main__":
    sys.exit(main())
