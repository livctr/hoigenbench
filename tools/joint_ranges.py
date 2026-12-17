"""Joint-range check for new claims (2026-12-02). python tools/joint_ranges.py <run> [min_s=1.0] [t0 t1]
Flags, per joint, episodes > min_s where the joint is within 10 deg of a model stop OR past its ADL range
(Ryu 1991 wrist 54 flex / 60 ext / 17 rad / 40 uln; Morrey 1981 elbow 30-130, supination 50; pronation ~70).
Thumb IP: also within 5 deg of the hyperextension stop. Clavicle not judged (narrow range)."""
import json, sys
import numpy as np
run = sys.argv[1]
min_s = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
d = np.load(f"{run}/log.npz"); m = json.load(open(f"{run}/log_meta.json"))
names = m["joint_names"]; rng = np.degrees(np.asarray(m["joint_ranges"], float))
t = d["t"]; q = np.degrees(d["qpos"][:, :len(names)])
end = int(m.get("policy_end_frame") or len(t))
t, q = t[:end], q[:end]
if len(sys.argv) > 4:
    sel = (t >= float(sys.argv[3])) & (t <= float(sys.argv[4])); t, q = t[sel], q[sel]
ADL = {"wrist_flex": (-60, 54), "wrist_dev": (-17, 40), "forearm_pron": (-50, 70.5), "elbow_flex": (30, 130)}
SUF = ("clav_elev", "clav_prot")
rows = []
dt = float(np.median(np.diff(t)))
for i, n in enumerate(names):
    if not (n.startswith("R_") or n.startswith("L_")):
        continue
    suf = n[2:]
    if suf in SUF or not (suf.split("_")[0] in ("shoulder", "elbow", "forearm", "wrist", "thumb")):
        continue
    lo, hi = rng[i]
    x = q[:, i]
    mlo, mhi = x - lo, hi - x
    bad = (np.minimum(mlo, mhi) < 10.0)
    a, b = ADL.get(suf, (-1e9, 1e9))
    bad |= (x < a) | (x > b)
    # merge episodes (gaps < 0.15 s)
    idx = np.nonzero(bad)[0]
    if len(idx) == 0:
        continue
    eps, s, p = [], idx[0], idx[0]
    for k in idx[1:]:
        if t[k] - t[p] > 0.15:
            eps.append((s, p)); s = k
        p = k
    eps.append((s, p))
    for s, e in eps:
        dur = t[e] - t[s] + dt
        if dur < min_s:
            continue
        seg = x[s:e + 1]
        mar = float(np.min(np.minimum(seg - lo, hi - seg)))
        why = []
        if mar < 10: why.append(f"stop {mar:.1f}")
        if seg.max() > b: why.append(f">ADL {b}")
        if seg.min() < a: why.append(f"<ADL {a}")
        rows.append((n, t[s], t[e], dur, seg.min(), seg.max(), mar, ",".join(why)))
rows.sort(key=lambda r: (r[0], r[1]))
print(f"{'joint':<18}{'t0':>7}{'t1':>7}{'dur':>6}{'min':>7}{'max':>7}{'margin':>7}  why")
for r in rows:
    print(f"{r[0]:<18}{r[1]:7.2f}{r[2]:7.2f}{r[3]:6.2f}{r[4]:7.1f}{r[5]:7.1f}{r[6]:7.1f}  {r[7]}")
