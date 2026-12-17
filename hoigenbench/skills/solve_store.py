"""Frozen solutions of the skill library's plan-time optimisers (introduced with the MuJoCo 4.0.1 upgrade).

Why. The grasp-shape IKs (hoigenbench/agents/reference/grasps.py: the tripod contact / preload / rolled-open solves and
the pad-grasp solve) and the slab grasp design (skills/slab.py SlabShape) are least-squares solves from fixed seeds over
landscapes with many local minima; which minimum a solve reaches depends on the last bits of MuJoCo's forward
kinematics. MuJoCo 4.0.1's FK of the same compiled model differs from 3.14's by ~1e-14 m, and the solves land elsewhere:
the SMPL-X tripod contact shape's cost goes 2.90 -> 18.99 and the 3 g cap pinch skill spec 4/4 -> 0/4; with 3.14's
solutions injected, 4.0.1 pinches again (97.45 vs 97.15).
A shape is design data, not physics, so it is frozen: solved once on the reference engine, stored with the code, and
returned on any engine (the same holds for another CPU or BLAS build: the same chaos).

Modes (environment variable HGB_SOLVE_STORE, or set_mode()):
  "off"            no store: every solve runs live, exactly as before this module (the default before the 4.0.1 flip).
  "use"            (the default since the 4.0.1 flip) a stored solution is returned on a key hit; a miss is solved live (and not stored). With the
                   reference engine's recording shipped in STORE_FILE, "use" is bit-identical on that engine.
  "record:<path>"  every solve runs live; its value is returned and written to <path> at exit (merged with what the
                   file holds). `python -m hoigenbench.skills.solve_store merge <recording...>` adds recordings to
                   STORE_FILE (or to --out).
Store misses: a miss in mode "use" is solved live on the robust path (robust_live(); the tripod
contact shape then uses a comparison-only search that lands in the same minimum on any engine: grasps._rs_min), unless
HGB_SHAPE_SOLVER=lsq; HGB_SHAPE_SOLVER=robust applies it in mode "off" too. Code inside "# <solve-store: miss path>"
blocks does not enter the solver fingerprint (it never runs where a recorded value exists). write_for() ships the store
to a copy of the solver module (the model's workspace: re-keyed for the copy's fingerprint, values unchanged).
Keys: (namespace, the solver's fingerprint, the arguments, the hand fingerprint). The solver fingerprint (supplied by
the caller) hashes the solver's module source and its module constants, so an edit drops the stored entries (re-record);
the hand fingerprint hashes the hand's forward kinematics at a reference posture rounded to 0.1 um, so another subject
or a changed hand misses instead of returning a stale shape (engine noise is 1e-14 m: a rounding-boundary crossing is
~1e-6 likely per key). A miss is never an error.
Values are stored as exact JSON (floats by repr; numpy arrays, tuples and dicts tagged), so a hit returns the recorded
value bit for bit.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STORE_FILE = Path(__file__).resolve().parent / "solve_store.json"
FORMAT = 1

_mode: str | None = None          # resolved lazily from the environment
_store: dict | None = None        # the shipped store (mode "use")
_recording: dict = {}             # this process's solves (mode "record")
_record_path: str | None = None
_stats = {"hit": 0, "miss": 0, "live": 0}


def mode() -> str:
    """"off" | "use" | "record" (the environment variable HGB_SOLVE_STORE, read once; set_mode() overrides)."""
    global _mode, _record_path
    if _mode is None:
        m = os.environ.get("HGB_SOLVE_STORE", "use").strip() or "use"
        if m.startswith("record:"):
            _record_path = m.split(":", 1)[1]
            m = "record"
            atexit.register(_flush)
        if m not in ("off", "use", "record"):
            raise ValueError(f"HGB_SOLVE_STORE={m!r}: use off, use or record:<path>")
        _mode = m
        if m != "off" and os.environ.get("HGB_SOLVE_STORE_STATS"):
            atexit.register(lambda: print(f"[solve_store] {m}: hits {_stats['hit']} misses {_stats['miss']} "
                                          f"live {_stats['live']}", file=__import__("sys").stderr, flush=True))
    return _mode


def set_mode(m: str, path: str | None = None) -> None:
    """Switch the mode in this process ("off", "use", "record" with a path); clears the loaded store."""
    global _mode, _store, _record_path
    if m == "record":
        if not path:
            raise ValueError("record needs a path")
        if _record_path is None:
            atexit.register(_flush)
        _record_path = path
    _mode, _store = m, None


def stats() -> dict:
    return dict(_stats, mode=mode(), keys=len(_load()) if mode() == "use" else len(_recording),
                file=str(store_file()))


# ---- exact JSON ------------------------------------------------------------------------------------------------------
def _enc(v):
    if isinstance(v, np.ndarray):
        return {"__nd__": list(v.shape), "dtype": str(v.dtype), "v": [_enc(x) for x in v.ravel().tolist()]}
    if isinstance(v, (np.floating,)):
        return {"__f__": repr(float(v))}
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, float):
        return {"__f__": repr(v)}
    if isinstance(v, tuple):
        return {"__t__": [_enc(x) for x in v]}
    if isinstance(v, list):
        return [_enc(x) for x in v]
    if isinstance(v, dict):
        return {"__d__": [[_enc(k), _enc(x)] for k, x in v.items()]}
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    raise TypeError(f"solve_store: cannot store {type(v).__name__}")


def _dec(v):
    if isinstance(v, list):
        return [_dec(x) for x in v]
    if isinstance(v, dict):
        if "__f__" in v:
            return float(v["__f__"])
        if "__nd__" in v:
            return np.array([_dec(x) for x in v["v"]], dtype=v["dtype"]).reshape(v["__nd__"])
        if "__t__" in v:
            return tuple(_dec(x) for x in v["__t__"])
        if "__d__" in v:
            return {_dec(k): _dec(x) for k, x in v["__d__"]}
    return v


# ---- keys ------------------------------------------------------------------------------------------------------------
def digest(*parts) -> str:
    """sha1 of the parts' repr (strings, numbers, tuples, sorted dict items)."""
    h = hashlib.sha1()
    for p in parts:
        h.update(repr(p).encode())
        h.update(b"\x00")
    return h.hexdigest()


def module_fingerprint(mod) -> str:
    """Hash of a module's source and of its module-level UPPER_CASE constants (numbers, strings, tuples, lists, dicts:
    a constant edited at run time, e.g. grasps.TRI_AXIS_TILT, changes the key)."""
    src = _hashed_source(Path(mod.__file__).read_bytes())
    consts = []
    for k in sorted(vars(mod)):
        if k.isupper() and not k.startswith("_"):
            v = vars(mod)[k]
            if isinstance(v, (int, float, str, tuple, list, dict, bool)) or v is None:
                consts.append((k, _canon(v)))
    return digest(hashlib.sha1(src).hexdigest(), consts)


MISS_OPEN, MISS_CLOSE = "# <solve-store: miss path>", "# </solve-store: miss path>"


def _hashed_source(src: bytes) -> bytes:
    """The source without its miss-path blocks: whole lines from a MISS_OPEN line through the next
    MISS_CLOSE line (stripped comparisons). Code there runs only when the store has no value for the call (the robust
    shape solver), so it cannot make a recorded value stale and does not enter the fingerprint; the module with its
    blocks removed must equal the source the store was recorded on, byte for byte. A source without the markers (e.g.
    a generated copy without comments) is hashed whole."""
    if MISS_OPEN.encode() not in src:
        return src
    out, skip = [], False
    for line in src.decode().splitlines(keepends=True):
        t = line.strip()
        if not skip and t == MISS_OPEN:
            skip = True
        elif skip and t == MISS_CLOSE:
            skip = False
        elif not skip:
            out.append(line)
    if skip:
        raise ValueError("solve_store: unclosed miss-path block")
    return "".join(out).encode()


def hand_fingerprint(points) -> str:
    """Hash of hand points / normals (any nested arrays) rounded to 0.1 um (1e-7)."""
    a = np.concatenate([np.asarray(p, float).ravel() for p in points]) if isinstance(points, (list, tuple)) else \
        np.asarray(points, float).ravel()
    return digest(np.round(a, 7).tolist())


def _canon(v):
    if isinstance(v, dict):
        return tuple(sorted((repr(k), _canon(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_canon(x) for x in v)
    if isinstance(v, float):
        return repr(v)
    return v


def make_key(namespace: str, solver_fp: str, args, hand_fp: str) -> str:
    return f"{namespace}:{digest(solver_fp, _canon(args), hand_fp)}"


# ---- store -----------------------------------------------------------------------------------------------------------
def store_file() -> Path:
    """The store file mode "use" reads: HGB_SOLVE_STORE_FILE if set (measurements, e.g. a workspace store
    tried on the repo), else STORE_FILE (next to this module: in a workspace or a frozen library, its own copy)."""
    p = os.environ.get("HGB_SOLVE_STORE_FILE", "").strip()
    return Path(p) if p else STORE_FILE


def _load() -> dict:
    global _store
    if _store is None:
        _store = {}
        sf = store_file()
        if sf.exists():
            raw = json.loads(sf.read_text())
            if raw.get("format") == FORMAT:
                _store = raw.get("entries", {})
    return _store


# ---- re-keying: the same recorded values under another module's fingerprint --------------------------------------
def _key_of(namespace: str, solver_fp: str, args_repr: str, hand_fp: str) -> str:
    """make_key from an entry's stored argument repr (frozen() stores repr(_canon(args)), the exact digest input)."""
    h = hashlib.sha1()
    for p in (repr(solver_fp), args_repr, repr(hand_fp)):
        h.update(p.encode())
        h.update(b"\x00")
    return f"{namespace}:{h.hexdigest()}"


def rekey(entries: dict, solver_from: str, solver_to: str, hand_fps) -> dict:
    """The entries recorded under solver fingerprint `solver_from` (key = (namespace, solver_from, the entry's
    arguments, one of hand_fps), checked digest for digest) under `solver_to` instead, values unchanged. An entry that
    does not verify (another fingerprint, a constant edited at run time, an unknown hand) is left out, never guessed."""
    out = {}
    for key, e in entries.items():
        if len(e.get("args", "")) >= 400:            # truncated on record: cannot be verified
            continue
        for hf in hand_fps:
            if _key_of(e["ns"], solver_from, e["args"], hf) == key:
                out[_key_of(e["ns"], solver_to, e["args"], hf)] = e
                break
    return out


def write_for(impl_path, dst, ref_mod, subjects=(None,)) -> dict:
    """Ship the store to a copy of a frozen-solve module, e.g. the generated grasp implementation of a workspace (its
    source differs, so its fingerprint and keys differ): every entry recorded for `ref_mod` (the reference module) is
    re-keyed for the module at impl_path (loaded here once: its own fingerprint, the hand fingerprints of `subjects`
    computed by it), values unchanged, and written to dst (the store file next to the copy's solve_store.py).
    Returns {"entries", "of", "subjects", "file"}. The copy then returns the reference engine's recorded values for the
    same calls, on any engine; any other call misses and is solved live."""
    import importlib.util
    import sys
    name = "hoigenbench._ss_impl_" + hashlib.sha1(str(impl_path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, str(impl_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        to_fp = module_fingerprint(mod)
        hand = []
        for s in subjects:
            mod.set_subject(s)
            hand.append(mod._hand_fingerprint())
    finally:
        sys.modules.pop(name, None)
    raw = json.loads(STORE_FILE.read_text()) if STORE_FILE.exists() else {"entries": {}}
    ent = rekey(raw.get("entries", {}), module_fingerprint(ref_mod), to_fp, hand)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps({"format": FORMAT, "engine": raw.get("engine"), "entries": ent}, sort_keys=True))
    return {"entries": len(ent), "of": len(raw.get("entries", {})), "subjects": [repr(s) for s in subjects],
            "file": str(dst)}


_robust_depth = 0


def shape_solver() -> str:
    """HGB_SHAPE_SOLVER: "" (default: the robust solver on a store miss in mode "use", the recorded
    least-squares solver everywhere else), "robust" (also in mode "off": measurements) or "lsq" (never robust: the
    behaviour before the robust solver)."""
    v = os.environ.get("HGB_SHAPE_SOLVER", "").strip()
    if v not in ("", "robust", "lsq"):
        raise ValueError(f"HGB_SHAPE_SOLVER={v!r}: use robust or lsq (or leave it unset)")
    return v


def robust_live() -> bool:
    """True while a frozen solve runs live on the robust path (its solver reads this: grasps._tri_core)."""
    return _robust_depth > 0


def _live(solve, robust: bool):
    global _robust_depth
    if not robust:
        return solve()
    _robust_depth += 1
    try:
        return solve()
    finally:
        _robust_depth -= 1


def frozen(namespace: str, solve, args, fingerprints) -> object:
    """The value of solve() under the current mode. args: the solve's arguments (hashable reprs); fingerprints():
    (solver fingerprint, hand fingerprint), called only when the store is on (never in mode "off"). A miss in mode
    "use" is solved live on the robust path (robust_live() true; HGB_SHAPE_SOLVER=lsq: the plain solver); mode
    "record" always solves with the plain solver (the values the fingerprint stands for)."""
    m = mode()
    if m == "off":
        return _live(solve, shape_solver() == "robust")
    solver_fp, hand_fp = fingerprints()
    key = make_key(namespace, solver_fp, args, hand_fp)
    if m == "use":
        ent = _load().get(key)
        if ent is not None:
            _stats["hit"] += 1
            return _dec(ent["value"])
        _stats["miss"] += 1
        return _live(solve, shape_solver() != "lsq")
    _stats["live"] += 1
    value = solve()
    _recording[key] = {"ns": namespace, "args": repr(_canon(args))[:400], "value": _enc(value)}
    return value


def _flush() -> None:
    if not _record_path:
        return
    p = Path(_record_path)
    old = {}
    if p.exists():
        try:
            old = json.loads(p.read_text()).get("entries", {})
        except Exception:                            # noqa: BLE001
            old = {}
    old.update(_recording)
    import mujoco
    p.write_text(json.dumps({"format": FORMAT, "engine": f"mujoco {mujoco.__version__}", "entries": old}))


def merge(recordings: list[str], out: str | None = None) -> dict:
    """Add the entries of recording files to the store file (out, default STORE_FILE). A key recorded twice with
    different values is reported and the first value kept (it must not happen on one engine: solves are deterministic)."""
    dst = Path(out) if out else STORE_FILE
    base = json.loads(dst.read_text()) if dst.exists() else {"format": FORMAT, "entries": {}}
    ent = base.setdefault("entries", {})
    engines = set(filter(None, [base.get("engine")]))
    added, clash = 0, []
    for r in recordings:
        if not Path(r).exists():                     # a recording that was never written (no frozen solve ran)
            continue
        raw = json.loads(Path(r).read_text())
        engines.add(raw.get("engine"))
        for k, v in raw.get("entries", {}).items():
            if k in ent:
                if ent[k]["value"] != v["value"]:
                    clash.append(k)
                continue
            ent[k] = v
            added += 1
    if len(engines) > 1:
        raise ValueError(f"solve_store.merge: recordings from several engines {sorted(engines)}: record on one")
    base["engine"] = next(iter(engines)) if engines else None
    base["format"] = FORMAT
    dst.write_text(json.dumps(base, sort_keys=True))
    return {"added": added, "total": len(ent), "clashes": clash, "file": str(dst)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="merge solve-store recordings into the shipped store")
    ap.add_argument("cmd", choices=["merge", "stats"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "merge":
        print(json.dumps(merge(a.files, a.out), indent=1))
    else:
        raw = json.loads(Path(a.files[0] if a.files else STORE_FILE).read_text())
        from collections import Counter
        print(raw.get("engine"), Counter(v["ns"] for v in raw["entries"].values()))
