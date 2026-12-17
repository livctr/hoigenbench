"""Compact, model-readable summary of a hoigenbench episode log (used by tools/simulate.py).

Everything here is measured from the log (lib/hoigenbench/log.py) and the scene constants; none of it is the
benchmark's scoring rubric. `summarize(log, constants)` -> dict; `format_summary(summary)` -> text.

Sections: run status; object poses and tilts; object mechanisms (the cap thread); particles per container; wrist
heights; each hand's contacts per link over time; the stiffness and grip channels over time; contacts with objects
and other contacts; milestones; the final state.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

TOUCH_N = 0.5          # contact threshold (N)
CELL = 11              # width of a hand-contact cell
SEAT_LINKS = ("Hips", "LeftLeg", "RightLeg", "LeftShin", "RightShin", "LeftFoot", "RightFoot",
              "LeftToeBase", "RightToeBase")


# ---- geometry -------------------------------------------------------------------------------------------------
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz -> (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def tilt_deg(q: np.ndarray) -> np.ndarray:
    """Angle between the frame's local +z and world +z (deg)."""
    R = quat_to_mat(q)
    return np.degrees(np.arccos(np.clip(R[..., 2, 2], -1.0, 1.0)))


def inside_profile(p_world: np.ndarray, pos: np.ndarray, quat: np.ndarray, profile) -> np.ndarray:
    """(N,) bool: points inside an axisymmetric interior [[z, r], ...] given in the container frame."""
    if not profile or len(p_world) == 0:
        return np.zeros(len(p_world), dtype=bool)
    prof = np.asarray(sorted(profile), dtype=np.float64)
    R = quat_to_mat(quat)
    loc = (np.asarray(p_world, dtype=np.float64) - pos) @ R
    z, rho = loc[:, 2], np.hypot(loc[:, 0], loc[:, 1])
    r = np.interp(z, prof[:, 0], prof[:, 1])
    return (z >= prof[0, 0]) & (z <= prof[-1, 0]) & (rho <= r)


def fill_height(volume: float, profile) -> float:
    """Height h above the profile's bottom such that the interior volume below h equals `volume`."""
    prof = np.asarray(sorted(profile), dtype=np.float64)
    zs = np.linspace(prof[0, 0], prof[-1, 0], 400)
    area = math.pi * np.interp(zs, prof[:, 0], prof[:, 1]) ** 2
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (area[1:] + area[:-1]) * np.diff(zs))])
    if volume >= cum[-1]:
        return float(zs[-1] - zs[0]) * float(volume / max(cum[-1], 1e-12))
    return float(np.interp(volume, cum, zs) - zs[0])


# ---- contacts -------------------------------------------------------------------------------------------------
def short(name: str) -> str:
    for side, s in (("Left", "L."), ("Right", "R.")):
        if name.startswith(side + "Hand"):
            rest = name[len(side) + 4:]
            return s + (rest or "palm")
        if name.startswith(side):
            return s + name[len(side):]
    return name


def hand_link_label(link: str) -> str:
    """'RightHandIndex4' -> 'Index4', 'RightHand' -> 'palm'."""
    for side in ("Left", "Right"):
        if link.startswith(side + "Hand"):
            return link[len(side) + 4:] or "palm"
    return link


def abbreviations(names) -> dict[str, str]:
    """Short unique labels for contact partners: body links via short(), other entities as 3+ letter prefixes."""
    out: dict[str, str] = {}
    plain = sorted(n for n in names if not n.startswith(("Left", "Right")) and n != "Hips")
    for n in names:
        if n not in plain:
            out[n] = short(n)
    for n in plain:
        k = 3
        while any(o != n and o[:k] == n[:k] for o in plain) and k < len(n):
            k += 1
        out[n] = n[:k]
    return out


def episodes(mask: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """[start, end) frame intervals of True, merging gaps of <= max_gap frames."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    out, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            out.append((int(s), int(prev) + 1))
            s = i
        prev = i
    out.append((int(s), int(prev) + 1))
    return out


def contact_pairs(log) -> dict[tuple[str, str], np.ndarray]:
    """(name_a, name_b) -> (T,) force per frame, for every pair with any record."""
    names = log.meta["entity_names"]
    ca = log.arrays["contact_a"].astype(np.int64)
    cb = log.arrays["contact_b"].astype(np.int64)
    fr = log.arrays["contact_frame"].astype(np.int64)
    f = log.arrays["contact_force"].astype(np.float64)
    out: dict[tuple[str, str], np.ndarray] = {}
    if not len(ca):
        return out
    keys = ca * 100000 + cb
    for k in np.unique(keys):
        m = keys == k
        arr = np.zeros(log.T)
        np.add.at(arr, fr[m], f[m])
        out[(names[int(k // 100000)], names[int(k % 100000)])] = arr
    return out


# ---- the summary ----------------------------------------------------------------------------------------------
def summarize(log, constants: dict, every: float = 1.0) -> dict[str, Any]:
    hz = float(log.meta.get("control_hz", 60))
    T = log.T
    t = log.t
    objs = constants.get("objects", {})
    z_top = float((constants.get("table") or {}).get("z_top", 0.74))
    step = max(1, int(round(every * hz)))
    sample = list(range(0, T, step))
    if T and sample[-1] != T - 1:
        sample.append(T - 1)
    pe = log.meta.get("policy_end_frame")
    S: dict[str, Any] = {
        "run": {"frames": T, "sim_s": float(t[-1]) if T else 0.0, "policy_end_s": None if pe is None else pe / hz,
                "wall_s": log.meta.get("wall_time_s"), "realtime_factor": log.meta.get("realtime_factor"),
                "physics_realtime_factor": log.meta.get("physics_realtime_factor"),
                "error": log.meta.get("error"), "body": log.meta.get("body"), "max_seconds": None},
        "t": [float(t[i]) for i in sample], "z_table": z_top}

    # objects
    on = log.meta.get("object_names", [])
    objects = {}
    for i, n in enumerate(on):
        p, q = log.arrays["obj_pos"][:, i].astype(np.float64), log.arrays["obj_quat"][:, i]
        tl = tilt_deg(q)
        objects[n] = {"pos": [p[k].round(4).tolist() for k in sample], "tilt": [float(tl[k]) for k in sample],
                      "final_pos": p[-1].round(4).tolist(), "final_tilt": float(tl[-1]),
                      "max_z": float(p[:, 2].max()), "moved_m": float(np.linalg.norm(p[-1] - p[0])),
                      "max_tilt": float(tl.max())}
    S["objects"] = objects

    # thread / extras
    extra = {k[len("extra/"):]: v for k, v in log.arrays.items() if k.startswith("extra/")}
    S["extra"] = {k: [np.asarray(v[i]).tolist() for i in sample] for k, v in extra.items() if np.asarray(v).ndim == 1}
    S["extra_final"] = {k: np.asarray(v[-1]).tolist() for k, v in extra.items() if np.asarray(v).ndim == 1}

    # particles per container
    if "particles" in log.arrays and constants.get("particles"):
        P = log.arrays["particles"]
        conts = [n for n in on if objs.get(n, {}).get("interior_profile")]
        rows = []
        for k in sample:
            row = {}
            used = np.zeros(P.shape[1], dtype=bool)
            for c in conts:
                i = on.index(c)
                m = inside_profile(P[k], log.arrays["obj_pos"][k, i], log.arrays["obj_quat"][k, i],
                                   objs[c]["interior_profile"])
                row[c] = int(m.sum())
                used |= m
            rest = P[k][~used]
            row["on/above table"] = int((rest[:, 2] >= z_top - 0.005).sum())
            row["below table"] = int((rest[:, 2] < z_top - 0.005).sum())
            rows.append(row)
        S["particles"] = {"N": int(P.shape[1]), "rows": rows}
        cup = next((c for c in conts if c == "cup"), None)
        vp = constants["particles"].get("v_p")
        if cup and vp and objs[cup].get("inner_height"):
            n_cup = rows[-1][cup]
            h = fill_height(n_cup * float(vp), objs[cup]["interior_profile"])
            S["particles"]["cup_fill_fraction_final"] = h / float(objs[cup]["inner_height"])

    # wrists
    ln = log.meta.get("link_names", [])
    wr = {}
    for side in ("Left", "Right"):
        if side + "Hand" in ln:
            p = log.arrays["link_pos"][:, ln.index(side + "Hand")].astype(np.float64)
            above = np.flatnonzero(p[:, 2] > z_top)
            wr[side] = {"z_rel_table": [float(p[k, 2] - z_top) for k in sample],
                        "first_above_table_s": float(t[above[0]]) if len(above) else None,
                        "final_dist_from_start_m": float(np.linalg.norm(p[-1] - p[0])),
                        "max_speed_mps": float(np.linalg.norm(np.diff(p, axis=0), axis=1).max() * hz) if T > 1 else 0.0}
    S["wrists"] = wr

    # contacts
    pairs = contact_pairs(log)
    pent = (constants.get("particles") or {}).get("entity") or log.meta.get("particle_entity")
    obj_set = set(on) | ({pent} if pent else set())
    obj_rows, other_rows, seat = [], [], 0.0
    for (a, b), f in pairs.items():
        mask = f > TOUCH_N
        if not mask.any():
            continue
        eps = episodes(mask)
        row = {"a": a, "b": b, "time_s": float(mask.sum() / hz), "first_s": float(t[eps[0][0]]),
               "last_s": float(t[eps[-1][1] - 1]), "episodes": len(eps), "max_N": float(f.max())}
        if a in obj_set or b in obj_set:
            obj_rows.append(row)
        elif (a in SEAT_LINKS and b in ("chair", "floor")) or (b in SEAT_LINKS and a in ("chair", "floor")):
            seat += row["time_s"]
        else:
            other_rows.append(row)
    obj_rows.sort(key=lambda r: (r["first_s"], r["a"], r["b"]))
    other_rows.sort(key=lambda r: -r["time_s"])
    S["contacts"] = {"objects": obj_rows, "other": other_rows}

    # each hand's contacts per link: max force over each interval (previous sample, this sample]
    hands = {}
    for side in ("Right", "Left"):
        pre = side + "Hand"
        per: dict[str, dict[str, np.ndarray]] = {}
        for (a, b), f in pairs.items():
            for x, y in ((a, b), (b, a)):
                if x.startswith(pre) and not y.startswith(pre) and (f > TOUCH_N).any():
                    per.setdefault(x, {})[y] = f
        if not per:
            continue
        order = {n: i for i, n in enumerate(ln)}
        links = sorted(per, key=lambda n: order.get(n, 10 ** 6))
        rows = []
        for j, k in enumerate(sample):
            k0 = sample[j - 1] + 1 if j else 0
            row = {}
            for lk in links:
                cell = {e: round(float(f[k0:k + 1].max()), 1) for e, f in per[lk].items() if f[k0:k + 1].max() > TOUCH_N}
                if cell:
                    row[lk] = cell
            rows.append(row)
        hands[side] = {"links": links, "rows": rows,
                       "time_s": {lk: {e: float((f > TOUCH_N).sum() / hz) for e, f in per[lk].items()} for lk in links}}
    S["hands"] = hands

    # channels (body v2): stiffness per group, grip effort per finger
    ch = {}
    for key, names_key in (("stiffness", "stiffness_groups"), ("grip", "grip_channels")):
        arr, names = log.arrays.get(key), log.meta.get(names_key)
        if arr is None or not names or np.ndim(arr) != 2 or arr.shape[1] != len(names):
            continue
        for i, n in enumerate(names):
            ch[n] = np.asarray(arr[:, i], dtype=np.float64)
    if ch:
        varied = [n for n, v in ch.items() if np.abs(v - 1.0).max() > 1e-6]
        S["channels"] = {"names": list(ch), "varied": varied,
                         "rows": [[round(float(ch[n][k]), 3) for n in varied] for k in sample],
                         "final": {n: round(float(v[-1]), 3) for n, v in ch.items()}}

    # milestones measurable from the log (simple, text-level measurements)
    ms: dict[str, Any] = {}
    for side in ("Left", "Right"):
        if side in wr:
            ms[f"{side} wrist first above table top"] = wr[side]["first_above_table_s"]
    if "bottle" in on:
        i = on.index("bottle")
        bz = log.arrays["obj_pos"][:, i, 2]
        ft = pairs.get(("bottle", "table"), pairs.get(("table", "bottle"), np.zeros(T)))
        lifted = np.flatnonzero((bz > z_top + 0.02) & (ft <= TOUCH_N))
        ms["bottle lifted (base > 2 cm above table, no table contact)"] = float(t[lifted[0]]) if len(lifted) else None
    for k, v in extra.items():
        if k.endswith("thread_engaged"):
            off = np.flatnonzero(~np.asarray(v).astype(bool))
            ms["cap thread disengaged (cap free)"] = float(t[off[0]]) if len(off) else None
        if k.endswith("thread_angle"):
            ms["cap thread angle max (deg)"] = float(np.degrees(np.max(v)))
    if "particles" in S:
        rows, N = S["particles"]["rows"], S["particles"]["N"]
        start = next((c for c in rows[0] if rows[0][c] > 0.9 * N), None)
        if start:
            left = [r[start] for r in rows]
            out_i = next((j for j, n in enumerate(left) if n < left[0] - max(1, 0.005 * N)), None)
            ms[f"first particles leave the {start} (table resolution)"] = None if out_i is None else S["t"][out_i]
    S["milestones"] = ms
    return S


def _f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, (float, int)) else str(x))


def format_summary(S: dict) -> str:
    L = []
    r = S["run"]
    pe, cut = r["policy_end_s"], r.get("max_seconds")
    if pe is None:
        end = ""
    elif r.get("error"):
        end = f", policy stopped by an error at {pe:.2f} s"
    elif cut is not None and pe >= float(cut) - 1e-6:
        end = f", policy phase cut at {pe:.2f} s (--seconds)"
    else:
        end = f", policy phase ended at {pe:.2f} s"
    wall, rtf, prt = r["wall_s"], r["realtime_factor"], r.get("physics_realtime_factor")
    L.append(f"RUN  {r['frames']} frames, {r['sim_s']:.2f} s simulated (incl. the final hold){end}"
             + ("" if wall is None else f", wall {wall:.1f} s")
             + ("" if rtf is None else f", {rtf:.2f}x real time")
             + ("" if not prt else f" ({prt:.2f}x for the physics alone)"))
    if r.get("body"):
        b = r["body"]
        extra = "".join(f", {k} {b[k]}" for k in ("limits", "colliders", "contact", "selfcol") if b.get(k))
        L.append(f"body: hand {b.get('hand')}, pads {b.get('pads')}{extra}")
    if r.get("error"):
        L.append(f"ERROR in policy: {str(r['error'])[-1500:]}")
    z = S["z_table"]
    L.append(f"\nOBJECTS (world frame, cm; tilt = deg of local +z from vertical; table top z = {z * 100:.1f} cm)")
    hdr = "   t(s) " + "".join(f"| {n:^29s}" for n in S["objects"])
    L.append(hdr)
    for j, tt in enumerate(S["t"]):
        cells = []
        for n, o in S["objects"].items():
            x, y, zz = (100 * np.asarray(o["pos"][j])).tolist()
            cells.append(f"| {x:6.1f} {y:6.1f} {zz:6.1f} t{o['tilt'][j]:5.1f} ")
        L.append(f"{tt:7.2f} " + "".join(cells))
    if S.get("extra"):
        keys = list(S["extra"])
        L.append("\nEXTRA (object mechanisms; angles in deg for *_angle, mm for *_h)")
        L.append("   t(s) " + "".join(f"| {k[:22]:>22s} " for k in keys))
        for j, tt in enumerate(S["t"]):
            cells = []
            for k in keys:
                v = S["extra"][k][j]
                if k.endswith("_angle"):
                    v = f"{math.degrees(float(v)):.1f}"
                elif k.endswith("_h"):
                    v = f"{1000 * float(v):.2f}"
                elif isinstance(v, (bool, int)) and k.endswith("engaged"):
                    v = str(bool(v))
                elif isinstance(v, float):
                    v = f"{v:.4g}"
                cells.append(f"| {str(v):>22s} ")
            L.append(f"{tt:7.2f} " + "".join(cells))
    if S.get("particles"):
        Pp = S["particles"]
        cols = list(Pp["rows"][0])
        L.append(f"\nPARTICLES (N = {Pp['N']}; counts inside each container's interior, the rest by height)")
        L.append("   t(s) " + "".join(f"| {c:>14s} " for c in cols))
        for j, tt in enumerate(S["t"]):
            L.append(f"{tt:7.2f} " + "".join(f"| {Pp['rows'][j][c]:14d} " for c in cols))
        if "cup_fill_fraction_final" in Pp:
            L.append(f"cup fill at the end: {Pp['cup_fill_fraction_final']:.2f} of the cup's inner height")
    if S.get("wrists"):
        L.append("\nWRISTS (Hand link height above the table top, cm)")
        L.append("   t(s) " + "".join(f"| {s:>8s} " for s in S["wrists"]))
        for j, tt in enumerate(S["t"]):
            L.append(f"{tt:7.2f} " + "".join(f"| {100 * w['z_rel_table'][j]:8.1f} " for w in S["wrists"].values()))
        for s, w in S["wrists"].items():
            L.append(f"{s}: first above table {_f(w['first_above_table_s'])} s, max speed {w['max_speed_mps']:.2f} m/s,"
                     f" end {100 * w['final_dist_from_start_m']:.1f} cm from start")
    for side, H in (S.get("hands") or {}).items():
        partners = sorted({e for row in H["rows"] for cell in row.values() for e in cell})
        ab = abbreviations(partners)
        legend = ", ".join(f"{ab[e]} = {e}" for e in partners if ab[e] != e)
        L.append(f"\n{side.upper()} HAND CONTACTS per link (max force in N over each interval ending at t, > {TOUCH_N} N; "
                 f"rows without contact omitted{'; ' + legend if legend else ''})")
        labels = [hand_link_label(lk) for lk in H["links"]]
        L.append("   t(s) " + "".join(f"| {lb:<{CELL}s}" for lb in labels))
        for j, tt in enumerate(S["t"]):
            row = H["rows"][j]
            if not row:
                continue
            cells = []
            for lk in H["links"]:
                c = row.get(lk, {})
                txt = "+".join(f"{ab[e]} {v:.3g}" for e, v in sorted(c.items(), key=lambda kv: -kv[1]))
                cells.append(f"| {txt[:CELL]:<{CELL}s}")
            L.append(f"{tt:7.2f} " + "".join(cells))
        tot = "; ".join(f"{hand_link_label(lk)}: " + ", ".join(f"{ab.get(e, e)} {s_:.1f} s" for e, s_ in d.items() if s_ > 0)
                        for lk, d in H["time_s"].items())
        L.append(f"time touching: {tot}")
    if S.get("channels"):
        Ch = S["channels"]
        if not Ch["varied"]:
            L.append("\nCHANNELS stiffness and grip at their defaults (1.0) throughout")
        else:
            L.append("\nCHANNELS (stiffness per group, grip effort per finger; rows where a value changed; channels not "
                     "listed stayed at 1.0)")
            w = max(6, *(len(n) for n in Ch["varied"]))
            L.append("   t(s) " + "".join(f"| {n:>{w}s} " for n in Ch["varied"]))
            prev = None
            for j, tt in enumerate(S["t"]):
                row = Ch["rows"][j]
                if row != prev or j == len(S["t"]) - 1:
                    L.append(f"{tt:7.2f} " + "".join(f"| {v:>{w}.2f} " for v in row))
                prev = row
    C = S["contacts"]
    L.append("\nCONTACTS WITH OBJECTS (> 0.5 N; time touching, first..last, number of episodes, max force)")
    if not C["objects"]:
        L.append("  none")
    for c in C["objects"]:
        L.append(f"  {short(c['a']):>14s} - {short(c['b']):<14s} {c['time_s']:6.2f} s  {c['first_s']:6.2f}..{c['last_s']:6.2f}"
                 f"  x{c['episodes']:<3d} max {c['max_N']:6.1f} N")
    if C["other"]:
        L.append("OTHER CONTACTS (body with table/chair/floor/itself, excluding seat and feet)")
        for c in C["other"][:25]:
            L.append(f"  {short(c['a']):>14s} - {short(c['b']):<14s} {c['time_s']:6.2f} s  {c['first_s']:6.2f}..{c['last_s']:6.2f}"
                     f"  x{c['episodes']:<3d} max {c['max_N']:6.1f} N")
        if len(C["other"]) > 25:
            L.append(f"  ... {len(C['other']) - 25} more pairs")
    L.append("\nMILESTONES (measured by this tool, not the hidden rubric)")
    for k, v in S["milestones"].items():
        L.append(f"  {k}: {_f(v)}")
    L.append("\nFINAL STATE")
    for n, o in S["objects"].items():
        x, y, zz = (100 * np.asarray(o["final_pos"])).tolist()
        L.append(f"  {n:8s} pos ({x:.1f}, {y:.1f}, {zz:.1f}) cm, tilt {o['final_tilt']:.1f} deg, moved {100 * o['moved_m']:.1f} cm,"
                 f" max z {100 * o['max_z']:.1f} cm")
    if S.get("extra_final"):
        def fmt(k, v):
            if k.endswith("_angle"):
                return f"{k} = {math.degrees(float(v)):.1f} deg"
            if k.endswith("_h"):
                return f"{k} = {1000 * float(v):.2f} mm"
            return f"{k} = {v}"
        L.append("  " + ", ".join(fmt(k, v) for k, v in S["extra_final"].items()))
    return "\n".join(L)
