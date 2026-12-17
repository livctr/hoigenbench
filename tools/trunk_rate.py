"""trunk_rate.py <run_dir> [t0 t1]: trunk-rate check for any task.

Chest-vs-Hips rotation rate (3-frame mean) and left / right wrist peak speeds.
Bar: trunk > 60 deg/s rejects, 40-60 deg/s is a caveat.
"""
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rr

r = sys.argv[1]
d = np.load(f"{r}/log.npz", allow_pickle=True)
m = json.load(open(f"{r}/log_meta.json"))
ln = list(m["link_names"])
t = d["t"]
Q = d["link_quat"]
a, b = 0, len(t)
if len(sys.argv) >= 4:
    a, b = np.searchsorted(t, float(sys.argv[2])), np.searchsorted(t, float(sys.argv[3]))


def rot(name):
    q = Q[:, ln.index(name)]
    return Rr.from_quat(np.c_[q[:, 1:], q[:, :1]])


rel = rot("Hips").inv() * rot("Chest")
w = np.degrees((rel[1:] * rel[:-1].inv()).magnitude() / np.diff(t))
w3 = np.convolve(w, np.ones(3) / 3, "same")[a:b]
dt = float(np.mean(np.diff(t)))
k = int(np.argmax(w3))
print(f"trunk Chest/Hips peak {w3[k]:.1f} deg/s at {t[a + k]:.2f} s; time > 40: {np.sum(w3 > 40) * dt:.2f} s, > 60: {np.sum(w3 > 60) * dt:.2f} s")
for n in ("RightHand", "LeftHand"):
    p = d["link_pos"][:, ln.index(n)]
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t)
    v3 = np.convolve(v, np.ones(3) / 3, "same")
    lo = max(a, 100)  # skip the settling frames at the start
    if lo >= b - 1:
        continue
    j = int(np.argmax(v3[lo:b])) + lo
    print(f"{n} peak {v3[j]:.2f} m/s at {t[j]:.2f} s")
