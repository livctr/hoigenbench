"""The solve store reaches the model's workspace: the frozen grasp-shape solves recorded for the
reference grasps.py are re-keyed (solve_store.rekey / write_for) for the workspace's generated _grasp_impl.py, whose
source (and so fingerprint) differs, so the workspace and the official run (its pinned copy) return the recorded
shapes bit for bit for the same calls, on any engine. Without the shipped file every such call missed and was solved
live (4.0.1's chaotic minima; cap pinch 0/4)."""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest

from hoigenbench.skills import solve_store as SS

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import smplx_available  # noqa: E402

SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}

REPLAY = r'''
import ast, json, sys
from hoigenbench.skills import solve_store as SS
from hoigenbench import grasping as g
M = g._G
FN = {"grasps.tri_core": "_tri_core", "grasps.tripod_preload": "tripod_preload",
      "grasps.tripod_roll_open": "tripod_roll_open", "grasps.pad_solve": "pad_solve"}
def dec(v):
    if isinstance(v, tuple):
        return tuple(dec(x) for x in v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v
calls = json.load(open(sys.argv[1]))
n = hit = exact = 0
for c in calls:
    M.set_subject(c["subject"])
    a, kw = ast.literal_eval(c["args"])
    b = dict(SS._stats)
    val = getattr(M, FN[c["ns"]])(*dec(a), **{k: dec(v) for k, v in kw})
    n += 1
    hit += SS._stats["miss"] == b["miss"]
    exact += SS._enc(val) == c["value"]
print(json.dumps({"module": M.__name__, "n": n, "hit": hit, "exact": exact}))
'''


def test_rekey_round_trip():
    ent = {}
    for ns, args, val in (("grasps.a", ((0.0152, 0.008), ()), 1.5), ("grasps.b", ((9, 0.016), (("k", "pad"),)), 2.5)):
        key = SS.make_key(ns, "FROM", args, "HAND")
        ent[key] = {"ns": ns, "args": repr(SS._canon(args))[:400], "value": SS._enc(val)}
    ent["grasps.c:0"] = {"ns": "grasps.c", "args": "((1.0,), ())", "value": SS._enc(3.0)}     # does not verify
    out = SS.rekey(ent, "FROM", "TO", ["OTHER", "HAND"])
    assert len(out) == 2
    assert SS.make_key("grasps.a", "TO", ((0.0152, 0.008), ()), "HAND") in out
    assert SS.make_key("grasps.b", "TO", ((9, 0.016), (("k", "pad"),)), "HAND") in out
    assert SS.rekey(ent, "FROM", "TO", ["OTHER"]) == {}


def test_workspace_and_pinned_copy_hit_the_store(tmp_path_factory):
    if not smplx_available():
        pytest.skip("the store's SMPL-X entries need the SMPL-X neutral body")
    from hoigenbench.agents.claude_code import _tool_env, prepare_run
    from hoigenbench.agents.reference import grasps as G
    root = tmp_path_factory.mktemp("ss_ws")
    ctx = prepare_run("drink_water", out_root=root / "results", runs_root=root / "runs", run_id="ss", build_scene=False,
                      skills="v2")
    lib = ctx.ws / "lib" / "hoigenbench"
    store = lib / "skills" / "solve_store.json"
    if not store.exists():          # the runner without the workspace-store render patch
        SS.write_for(lib / "_grasp_impl.py", store, G, subjects=[SMPLX])
    frozen = ctx.run_dir / "skills_lib" / "skills" / "solve_store.json"
    if not frozen.exists():
        frozen.write_bytes(store.read_bytes())
    G.set_subject(SMPLX)
    raw = json.loads(SS.STORE_FILE.read_text())["entries"]
    mine = SS.rekey(raw, SS.module_fingerprint(G), "-", [G._hand_fingerprint()])     # the SMPL-X entries, verified
    assert len(mine) >= 50
    calls = [{"ns": e["ns"], "args": e["args"], "value": e["value"], "subject": SMPLX} for e in mine.values()]
    cf = root / "calls.json"
    cf.write_text(json.dumps(calls))
    (root / "replay.py").write_text(REPLAY)
    env = _tool_env(ctx)
    env.pop("PYTHONPATH", None)
    env.pop("HGB_SOLVE_STORE", None)
    env.pop("HGB_SOLVE_STORE_FILE", None)
    r = subprocess.run([str(ctx.ws / ".venv/bin/python"), str(root / "replay.py"), str(cf)], capture_output=True,
                       text=True, cwd=ctx.ws, env=env, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    ws = json.loads(r.stdout.strip().splitlines()[-1])
    assert ws == {"module": "hoigenbench._grasp_impl", "n": len(calls), "hit": len(calls), "exact": len(calls)}
    # the official run: the pinned copy of the same file (another path and module name) + the frozen library's store
    env2 = {k: v for k, v in os.environ.items() if k not in ("HGB_SOLVE_STORE", "PYTHONPATH")}
    env2.update(HGB_GRASP_IMPL=str(ctx.run_dir / "grasp_impl.py"), HGB_SOLVE_STORE_FILE=str(frozen))
    r = subprocess.run([sys.executable, str(root / "replay.py"), str(cf)], capture_output=True, text=True, env=env2,
                       timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    off = json.loads(r.stdout.strip().splitlines()[-1])
    assert off == {"module": "hoigenbench._grasp_impl_pinned", "n": len(calls), "hit": len(calls), "exact": len(calls)}
