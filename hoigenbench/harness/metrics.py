"""Standard metrics of one skill-test run, from the official log (log.npz) and the executor's step record.

Every number is measured in the run (descriptive). Conventions:
* contacts: the log's per-tick contact list (normal force, N, averaged over the tick's physics steps); a link "is on"
  when its force exceeds 0.5 N (the log's CONTACT_THRESHOLD_N). Hand segments: palm = the hand link, thumb / index /
  middle / ring / little = that finger's links (skills.reach.finger_of_link).
* holding hand of an object = the side whose links press it the most over the run.
* held window = frames where the holding hand presses the object (>= 0.5 N), nothing else supports it (no contact
  with furniture or another object > 0.05 N) and it is > 2 mm above its start: grip / load and slip are measured
  there (the longest such run for slip).
* grip / load = (sum of the holding hand's normal forces on the object) / (m g); a classic two-digit pinch's GF/LF is
  half this sum. Mass = the object's own plus its fill (no-water mode's fill_as_mass, or the particles it starts with).
* slip / drift in the hand = the object's pose in the hand-link frame relative to its pose at the window's start
  (max over the window: position mm, rotation deg).
* smoothness per step (hand link of the step's side, between the step's start and end): LDLJ = -ln(T^3 / v_peak^2 *
  int |jerk|^2) on the 60 Hz positions (the earlier ADL harnesses' definition), speed peaks (local maxima >= 0.03 m/s
  with >= 0.02 m/s prominence on a 5-sample moving average), path ratio = path length / straight distance, stops
  (speed < 0.01 m/s for >= 0.15 s).
* self-penetration = the deepest logged contact between two non-adjacent body links (contact_depth).
* joint-range margins = per group, the smallest distance (deg) of any joint to an end of its range over the policy
  window, and the share of frames with a joint within 6 deg of an end (20 % of the range for ranges under 30 deg).
"""
from __future__ import annotations

import math

import numpy as np

ON_N = 0.5
SUPPORT_N = 0.05
NEAR_LIMIT_DEG = 6.0
SEGMENTS = ("palm", "thumb", "index", "middle", "ring", "little")
SIDE_NAME = {"L": "Left", "R": "Right"}
TRUNK = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot", "Chest_flex",
         "Chest_lat", "Chest_rot")
ARM = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
       "wrist_flex", "wrist_dev")
THUMB = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
FURNITURE = ("table", "chair", "floor")


# ---- small helpers ----------------------------------------------------------------------------------------------
def quat_mats(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def r(x, n=2):
    return None if x is None else round(float(x), n)


def speed_profile(t, p, k: int = 5):
    v = np.gradient(p, t, axis=0)
    s = np.linalg.norm(v, axis=1)
    if k > 1 and len(s) > k:
        s = np.convolve(s, np.ones(k) / k, mode="same")
    return s


def n_peaks(s, min_v: float = 0.03, prom: float = 0.02) -> int:
    n = 0
    for i in range(1, len(s) - 1):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] >= min_v:
            left, right = s[:i][::-1], s[i + 1:]
            lmin = min(left[:np.argmax(left > s[i])] if np.any(left > s[i]) else left, default=0.0)
            rmin = min(right[:np.argmax(right > s[i])] if np.any(right > s[i]) else right, default=0.0)
            if s[i] - max(lmin, rmin) >= prom:
                n += 1
    return n


def ldlj(t, p) -> float | None:
    if len(t) < 10:
        return None
    dt = float(np.median(np.diff(t)))
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    vp = float(np.max(np.linalg.norm(v, axis=1)))
    T = float(t[-1] - t[0])
    if vp < 1e-6 or T <= 0:
        return None
    return float(-math.log(T ** 3 / vp ** 2 * float(np.sum(np.linalg.norm(j, axis=1) ** 2) * dt)))


def stops(t, s, thr: float = 0.01, min_s: float = 0.15) -> list:
    out, t0 = [], None
    for ti, si in zip(t, s):
        if si < thr:
            t0 = ti if t0 is None else t0
        else:
            if t0 is not None and ti - t0 >= min_s:
                out.append([round(float(t0), 2), round(float(ti - t0), 2)])
            t0 = None
    return out


def motion(t, p, a, b) -> dict:
    if a is None or b is None or b <= a:
        return {}
    m = (t >= a) & (t <= b)
    if m.sum() < 10:
        return {}
    s = speed_profile(t[m], p[m])
    L = ldlj(t[m], p[m])
    path = float(np.sum(np.linalg.norm(np.diff(p[m], axis=0), axis=1)))
    straight = float(np.linalg.norm(p[m][-1] - p[m][0]))
    return {"t0": r(a), "T": r(b - a), "peak_mps": r(s.max(), 3), "n_peaks": n_peaks(s), "ldlj": r(L),
            "path_m": r(path, 3), "straight_m": r(straight, 3),
            "path_ratio": r(path / straight) if straight > 0.01 else None, "stops": stops(t[m], s)}


def longest_run(mask: np.ndarray) -> tuple[int, int] | None:
    best, cur = None, None
    for i, v in enumerate(mask):
        if v:
            cur = (cur[0], i) if cur else (i, i)
            if best is None or cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    return best


def _object_mass(constants: dict, name: str) -> float:
    oc = (constants.get("objects") or {}).get(name) or {}
    m = float(oc.get("mass") or 0.0)
    if oc.get("fill_as_mass"):
        m += float(oc["fill_as_mass"])
    pt = constants.get("particles") or {}
    if pt.get("in_scene", True) and pt.get("start_container") == name and pt.get("N"):
        m += float(pt["N"]) * float(pt.get("mass_each") or 0.0)
    return m


# ---- the metrics ------------------------------------------------------------------------------------------------
def compute(log, steps: dict, step_sides: dict, focus: list | None = None, goals: dict | None = None,
            events: list | None = None) -> dict:
    """steps: executor summary {name: {status, t_start, t_end, retries}}; step_sides: {name: "L" | "R" | None}."""
    from hoigenbench.skills.reach import finger_of_link
    t = np.asarray(log.t, float)
    T = len(t)
    meta = log.meta
    names = meta["entity_names"]
    links = list(meta["link_names"])
    objects = list(meta["object_names"])
    focus = [o for o in (focus or objects) if o in objects]
    end_f = min(T - 1, max(0, int(meta.get("policy_end_frame", T) or T) - int(meta.get("start_frame", 0) or 0)))
    out: dict = {"t_start": r(t[0], 3), "t_policy_end": r(t[end_f], 3), "t_end": r(t[-1], 3)}

    # steps
    out["steps"] = {k: {"status": v.get("status"), "t_start": r(v.get("t_start"), 3), "t_end": r(v.get("t_end"), 3),
                        "retries": v.get("retries", 0)} for k, v in steps.items()}
    fails = [e for e in (events or []) if e.get("event") == "failed" and e.get("step")]
    out["fail"] = None if not fails else {"step": fails[0]["step"], "t": r(fails[0].get("t"), 3),
                                          "note": str(fails[0].get("note", ""))[:300]}
    out["n_failures"] = len(fails)
    marks = {}
    for e in events or []:                    # first time of every skill event ("skill:event"), e.g. stabilise:hold
        if e.get("skill") and e.get("event"):
            marks.setdefault(f"{e['skill']}:{e['event']}", r(e.get("t"), 3))
    out["marks"] = marks

    hand_links = {s: [l for l in links if l.startswith(SIDE_NAME[s] + "Hand")] for s in ("L", "R")}
    body_links = set(links)
    support_ents = [n for n in names if n in FURNITURE]
    z_table = (log.constants.get("table") or {}).get("z_top")

    def frame_of(tt):
        return None if tt is None else int(np.clip(np.searchsorted(t, float(tt) - 1e-9), 0, T - 1))

    # objects
    out["objects"], out["contacts"], out["grip"] = {}, {}, {}
    for o in focus:
        p, q = log.obj_pose(o)
        p = np.asarray(p, float)
        R = quat_mats(q)
        tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
        oc = log.constants.get("objects") or {}
        par = lambda n: (oc.get(n) or {}).get("parent")
        others = [n for n in objects if n != o and n in names and par(n) != o and par(o) != n]   # not its own parts
        sup = log.force(o, support_ents + others) if (support_ents or others) else np.zeros(T)
        hand_F = {s: log.force(hand_links[s], o) for s in ("L", "R")}
        oth = [l for l in links if not any(l.startswith(SIDE_NAME[s] + "Hand") for s in ("L", "R"))]
        od = {"start_xyz": [r(x, 4) for x in p[0]], "end_xyz": [r(x, 4) for x in p[-1]],
              "moved_mm": r(1e3 * np.linalg.norm(p[-1, :2] - p[0, :2]), 1),
              "lift_max_mm": r(1e3 * (p[:, 2].max() - p[0, 2]), 1), "tilt_max_deg": r(tilt.max(), 1),
              "end_tilt_deg": r(tilt[-1], 1),
              # resting on the table: a support contact, or (light objects whose weight is under the log's 0.05 N
              # contact floor, e.g. a 3 g cap) the base within 3 mm of the table top and no hand on it
              "end_on_support": bool(sup[-1] > SUPPORT_N or (z_table is not None and abs(p[-1, 2] - z_table) < 0.003
                                                             and hand_F["L"][-1] + hand_F["R"][-1] < ON_N)),
              "end_z_over_table_mm": r(1e3 * (p[-1, 2] - z_table), 1) if z_table is not None else None,
              "end_hand_N": r(hand_F["L"][-1] + hand_F["R"][-1], 2), "toppled": bool(tilt.max() > 45.0),
              "other_body_max_N": r(log.force(oth, o).max(), 2) if oth else 0.0,
              "mass_kg": r(_object_mass(log.constants, o), 4)}
        if goals and o in goals:
            g = np.asarray(goals[o], float)[:2]
            od["goal_xy"] = [r(x, 4) for x in g]
            od["goal_err_mm"] = r(1e3 * np.linalg.norm(p[-1, :2] - g), 1)
        out["objects"][o] = od
        side = "L" if hand_F["L"].sum() > hand_F["R"].sum() else "R"
        if hand_F[side].max() <= ON_N:
            continue
        od["holder"] = side
        on = hand_F[side] > ON_N
        # per segment / link over the frames the holder touches the object
        per_link = {l: log.force(l, o) for l in hand_links[side]}
        seg = {s: np.zeros(T) for s in SEGMENTS}
        for l, F in per_link.items():
            sg = finger_of_link(side, l)
            if sg in seg:
                seg[sg] += F
        cs = {"side": side, "contact_frac": r(on.mean(), 3), "first_t": r(t[np.argmax(on)], 3),
              "segments": {}, "links_on_frac": {}}
        for s, F in seg.items():
            Fo = F[on]
            cs["segments"][s] = {"on_frac": r((Fo > ON_N).mean(), 3), "med_N": r(np.median(Fo), 2),
                                 "max_N": r(F.max(), 2)}
        for l, F in per_link.items():
            fr = float((F[on] > ON_N).mean())
            if fr > 0.02:
                cs["links_on_frac"][l] = r(fr, 3)
        cs["all_on_frac"] = r(np.mean(np.all([seg[s][on] > ON_N for s in SEGMENTS], axis=0)), 3) if on.any() else 0.0
        out["contacts"][o] = cs
        # grip / load and slip over the held window
        held = on & (sup <= SUPPORT_N) & (p[:, 2] > p[0, 2] + 0.002)      # off its support and above its start
        hp, hq = log.link_pose(SIDE_NAME[side] + "Hand")
        hp = np.asarray(hp, float)
        hR = quat_mats(hq)
        g = {"held_frac": r(held.mean(), 3), "held_s": r(held.sum() / log.hz, 2)}
        m_o = _object_mass(log.constants, o)
        if held.sum() >= 3 and m_o > 0:
            ratio = hand_F[side][held] / (m_o * 9.81)
            g.update({"normal_sum_med_N": r(np.median(hand_F[side][held]), 2),
                      "normal_sum_max_N": r(hand_F[side][held].max(), 2),
                      "grip_load_med": r(np.median(ratio), 2), "grip_load_max": r(ratio.max(), 2)})
        for key, mask in (("held", held), ("contact", on)):
            run = longest_run(mask)
            if run is None or run[1] - run[0] < 3:
                continue
            a, b = run
            rel_p = np.einsum("tji,tj->ti", hR[a:b + 1], p[a:b + 1] - hp[a:b + 1])
            rel_R = np.einsum("tji,tjk->tik", hR[a:b + 1], R[a:b + 1])
            dR = np.einsum("ji,tjk->tik", rel_R[0], rel_R)
            ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            g[f"slip_{key}"] = {"from_t": r(t[a], 3), "T": r(t[b] - t[a], 2),
                                "pos_mm_max": r(1e3 * np.linalg.norm(rel_p - rel_p[0], axis=1).max(), 1),
                                "rot_deg_max": r(ang.max(), 1),
                                "pos_mm_end": r(1e3 * np.linalg.norm(rel_p[-1] - rel_p[0]), 1)}
        out["grip"][o] = g

    # non-object contacts per side
    nc = {}
    for s in ("L", "R"):
        fa = SIDE_NAME[s] + "ForeArm"
        hl = hand_links[s]
        d = {"hand_table_max_N": r(log.force(hl, "table").max(), 2) if "table" in names else 0.0,
             "hand_table_frac": r((log.force(hl, "table") > SUPPORT_N).mean(), 3) if "table" in names else 0.0}
        if fa in names and "table" in names:
            d["forearm_table_max_N"] = r(log.force(fa, "table").max(), 2)
        nc[s] = d
    out["non_object_contacts"] = nc

    # self-penetration (logged contact depth between non-adjacent body links)
    out["self_penetration"] = self_penetration(log)

    # joint-range margins over the policy window
    out["joint_margins"] = joint_margins(log, end_f)

    # smoothness per step (hand link of the step's side)
    sm = {}
    for name, st in steps.items():
        side = step_sides.get(name)
        if side not in ("L", "R") or st.get("t_start") is None:
            continue
        hp, _ = log.link_pose(SIDE_NAME[side] + "Hand")
        b = st.get("t_end") if st.get("t_end") is not None else float(t[end_f])
        mo = motion(t, np.asarray(hp, float), float(st["t_start"]), float(b))
        if mo:
            sm[name] = mo
    out["smoothness"] = sm
    # hand speed over the policy window (a speed-cap style check)
    out["hand_speed_max_mps"] = {s: r(speed_profile(t[:end_f + 1], np.asarray(log.link_pose(SIDE_NAME[s] + "Hand")[0], float)[:end_f + 1], 1).max(), 3)
                                 for s in ("L", "R")} if end_f > 3 else {}
    return out


def self_penetration(log) -> dict:
    A = log.arrays
    if "contact_depth" not in A or len(A["contact_depth"]) == 0:
        return {"depth_mm": 0.0, "pair": None, "t": None}
    names = log.meta["entity_names"]
    links = log.meta["link_names"]
    parents = log.meta.get("link_parents") or []
    adj = {frozenset((links[i], links[int(p)])) for i, p in enumerate(parents) if p is not None and int(p) >= 0}
    li = {names.index(l) for l in links if l in names}
    ca, cb = A["contact_a"].astype(int), A["contact_b"].astype(int)
    dep = A["contact_depth"].astype(float)
    mask = np.array([a in li and b in li and frozenset((names[a], names[b])) not in adj for a, b in zip(ca, cb)],
                    dtype=bool) if len(ca) else np.zeros(0, bool)
    if not mask.any():
        return {"depth_mm": 0.0, "pair": None, "t": None}
    k = np.nonzero(mask)[0][int(np.argmax(dep[mask]))]
    fr = int(A["contact_frame"][k])
    return {"depth_mm": r(1e3 * dep[k], 1), "pair": f"{names[ca[k]]}-{names[cb[k]]}",
            "t": r(log.t[min(fr, log.T - 1)], 3)}


def joint_margins(log, end_f: int) -> dict:
    J = list(log.meta["joint_names"])
    rng = np.degrees(np.asarray(log.meta["joint_ranges"], float))
    q = np.degrees(np.asarray(log["qpos"], float))[:end_f + 1]
    groups = {"trunk": [j for j in TRUNK if j in J]}
    for s in ("L", "R"):
        groups[f"{s}_arm"] = [f"{s}_{j}" for j in ARM if f"{s}_{j}" in J]
        groups[f"{s}_thumb"] = [f"{s}_{j}" for j in THUMB if f"{s}_{j}" in J]
    out = {}
    for g, js in groups.items():
        idx = [J.index(j) for j in js if rng[J.index(j), 1] > rng[J.index(j), 0]]
        if not idx or len(q) == 0:
            continue
        m = np.minimum(q[:, idx] - rng[idx, 0], rng[idx, 1] - q[:, idx])
        k = int(np.argmin(m.min(axis=0)))
        near = np.minimum(NEAR_LIMIT_DEG, 0.2 * (rng[idx, 1] - rng[idx, 0]))   # small ranges (Spine1_rot +-5 deg)
        out[g] = {"min_margin_deg": r(m.min(), 1), "joint": J[idx[k]],
                  "near_limit_frac": r(np.any(m < near[None, :], axis=1).mean(), 3)}
    return out


def get(d: dict, path: str, default=None):
    """d['a']['b']... for 'a.b...' (list indices allowed)."""
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and k.lstrip("-").isdigit() and -len(cur) <= int(k) < len(cur):
            cur = cur[int(k)]
        else:
            return default
    return cur
