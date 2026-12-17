#!/usr/bin/env python
"""Print the initial state of the task's scene: info/obs keys and shapes, the body (hand, pads, actuators, channels),
key link and object positions, and the distances between the hands and the objects.

    python tools/scene_info.py [--links all]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS / "lib"))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

KEY_LINKS = ["Hips", "Chest", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumb3",
             "LeftHandIndex4", "LeftHandMiddle4", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
             "RightHandThumb3", "RightHandIndex4", "RightHandMiddle4", "LeftLeg", "RightLeg"]


def describe(v) -> str:
    a = np.asarray(v) if not isinstance(v, (dict, list, str)) else None
    if a is not None and a.ndim:
        return f"array {a.shape} {a.dtype}"
    if isinstance(v, dict):
        return f"dict with {len(v)} keys: {', '.join(list(map(str, v))[:12])}"
    if isinstance(v, list):
        return f"list[{len(v)}]" + (f" e.g. {v[0]!r}" if v else "")
    return repr(v)[:80]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", default="key", help="'key' or 'all'")
    a = ap.parse_args(argv)
    from hoigenbench.sim.env import Env
    from hoigenbench.tasks import load_task

    constants = json.loads((WS / "scene" / "constants.json").read_text())
    env = Env(load_task(constants["task"]))
    obs = env.reset()
    info = getattr(env, "info", None)
    if callable(info):
        info = info()
    if info is None and hasattr(env, "policy_info"):
        info = env.policy_info()
    if isinstance(info, dict):
        print("INFO")
        for k, v in info.items():
            print(f"  {k:18s} {describe(v)}")
    print("OBS")
    for k, v in obs.items():
        print(f"  {k:18s} {describe(v)}")
    info = info or {}
    if info.get("body"):
        b = info["body"]
        kinds = info.get("actuator_kinds") or []
        extra = "".join(f", {k} {b[k]}" for k in ("limits", "colliders", "contact", "selfcol") if b.get(k))
        print(f"\nBODY hand {b.get('hand')}, pads {b.get('pads')}{extra}, strength {b.get('strength')}; "
              f"{len(info.get('actuator_names', []))} actuators ({kinds.count('joint')} joint, {kinds.count('tendon')} "
              f"tendon), {len(info.get('joint_names', []))} hinges in qpos")
    if info.get("stiffness_groups"):
        g = info["stiffness_groups"]
        print(f"STIFFNESS groups {g['names']} range {g['range']} default {g['default']}")
    if info.get("grip_channels"):
        g = info["grip_channels"]
        print(f"GRIP channels {g['names']} range {g['range']} default {g['default']}")
    names = info.get("link_names") or getattr(env, "link_names", None)
    onames = info.get("object_names") or getattr(env, "object_names", None)
    z = constants.get("table", {}).get("z_top")
    print(f"\nTABLE top z = {z} m; world: +x = person's right, +y = away from the person, +z up")
    if names is not None:
        print("\nLINKS (world position, m)")
        for i, n in enumerate(names):
            if a.links == "all" or n in KEY_LINKS:
                p = obs["link_pos"][i]
                print(f"  {n:18s} {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}")
    if onames is not None:
        print("\nOBJECTS (world position of the frame, m)")
        for i, n in enumerate(onames):
            p = obs["obj_pos"][i]
            print(f"  {n:18s} {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}")
        if names is not None:
            print("\nDISTANCES hand link -> object frame (m)")
            for h in ("LeftHand", "RightHand"):
                if h in names:
                    ph = obs["link_pos"][names.index(h)]
                    print(f"  {h:10s} " + "  ".join(f"{n}: {np.linalg.norm(obs['obj_pos'][i] - ph):.3f}"
                                                   for i, n in enumerate(onames)))
    if "particles" in obs:
        print(f"\nPARTICLES {np.asarray(obs['particles']).shape}")
    if obs.get("extra"):
        print("EXTRA " + ", ".join(f"{k} = {v}" for k, v in obs["extra"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
