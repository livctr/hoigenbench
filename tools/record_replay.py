"""Re-run an installed reference plan exactly as reference/run_ref.py does, and also record every body's world
pose and every flex vertex at a fixed frame stride, for the results site (tools/build_bench_site.py).

    python tools/record_replay.py <slug> <plan.py> <out_dir> [--rec-dir D] [--fps 15] [--max-frames 2400]
    e.g. python tools/record_replay.py peel_carrot reference/peel_carrot/plan.py runs/peel_carrot

The recorder wraps Env.step and only READS env.data after each step (no physics change), so the run's log.npz is the
same as a plain run_ref.py run's (byte-identical to the published log on the platform the official runs were made on).
Writes replay_full.npz next to the run (<out_dir>/replay_full.npz) or into --rec-dir: frame (K,), t (K,),
xpos (K, nbody, 3), xquat (K, nbody, 4), flexvert (K, nflexvert, 3), stride. build_bench_site.py reads
<runs>/<slug>/replay_full.npz and uses it only when its link poses match that run's log.
"""
from __future__ import annotations

import argparse
import math
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("plan")
    ap.add_argument("out")
    ap.add_argument("--rec-dir", default=None, help="where to write replay_full.npz (default: <out>)")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--max-frames", type=int, default=2400)
    a = ap.parse_args(argv)
    import hoigenbench.sim.env as E

    rec = {"frame": [], "t": [], "xpos": [], "xquat": [], "flexvert": []}
    stride = {}
    orig = E.Env.step

    def step(self, action):
        o = orig(self, action)
        if "k" not in stride:
            n = self.duration_s * self.control_hz
            stride["k"] = max(int(round(self.control_hz / a.fps)), int(math.ceil(n / a.max_frames)))
        if self.frame % stride["k"] == 0:
            d = self.data
            rec["frame"].append(int(self.frame))
            rec["t"].append(float(d.time))
            rec["xpos"].append(d.xpos.astype(np.float32))
            rec["xquat"].append(d.xquat.astype(np.float32))
            rec["flexvert"].append(d.flexvert_xpos.astype(np.float32) if self.model.nflexvert else np.zeros((0, 3), np.float32))
        return o

    E.Env.step = step
    sys.argv = ["run_ref.py", a.slug, a.plan, a.out]
    code = 0
    try:
        runpy.run_path(str(ROOT / "reference/run_ref.py"), run_name="__main__")
    except SystemExit as e:
        code = int(e.code or 0)
    rec_dir = Path(a.rec_dir or a.out)
    rec_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rec_dir / "replay_full.npz", **{k: np.asarray(v) for k, v in rec.items()},
                        stride=np.int64(stride.get("k", 0)))
    print(f"recorded {len(rec['frame'])} frames (stride {stride.get('k')}) -> {rec_dir / 'replay_full.npz'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
