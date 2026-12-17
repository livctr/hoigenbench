"""grip_log.py <run dir> <object> <R|L> [t0 t1 [dt]]: per time step, the hand's commanded grip effort (thumb / index /
middle) next to the measured pad forces on the object (thumb N, long fingers N, other contacts N) and the object's
height. First check when a pinch closes but slips or never reads "held": effort 0.1 = the hand was left relaxed by the
executor / Home and the grasp step never set its efforts (docs/PRIMITIVES.md). 2026-11-24."""
import json
import sys

import numpy as np

run, obj, side = sys.argv[1], sys.argv[2], sys.argv[3]
L = np.load(f"{run}/log.npz", allow_pickle=True)
M = json.load(open(f"{run}/log_meta.json"))
on = M.get("object_names") or M.get("objects") or M.get("obj_names")
T, g = L["t"], L["grip"]
t0, t1 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (float(T[0]), float(T[-1]))
dt = float(sys.argv[6]) if len(sys.argv) > 6 else 0.25
o = 0 if side == "R" else 5
hand = "RightHand" if side == "R" else "LeftHand"
cf, cF = L["contact_frame"], L["contact_force"]
en = M["entity_names"]                                   # contact_a / contact_b are indices into entity_names
ca, cb = ([en[int(x)] for x in L[k]] for k in ("contact_a", "contact_b"))
ca, cb = np.array(ca), np.array(cb)
print("t      effort th/ix/mid   thumb_N fingers_N other_N  z_mm")
for t in np.arange(t0, t1 + 1e-9, dt):
    i = int(np.argmin(abs(T - t)))
    th = fi = ot = 0.0
    for a, b, f in zip(ca[cf == i], cb[cf == i], cF[cf == i]):
        a, b = str(a), str(b)
        if obj != a.split("/")[0] and obj != b.split("/")[0]:
            continue
        k = a if obj == b.split("/")[0] else b
        n = float(np.linalg.norm(f))
        if hand in k and "Thumb" in k:
            th += n
        elif hand in k:
            fi += n
        else:
            ot += n
    z = L["obj_pos"][i, on.index(obj), 2] * 1e3 if obj in on else float("nan")
    print(f"{T[i]:6.2f} {g[i, o]:.2f}/{g[i, o + 1]:.2f}/{g[i, o + 2]:.2f}      {th:6.2f}  {fi:6.2f}  {ot:6.2f}  {z:7.1f}")
