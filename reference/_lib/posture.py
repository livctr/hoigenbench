"""posture: plan-time naturalness for arm postures: cost, review-style sustained flags, a natural IK wrapper, a hold chooser

STATUS (2026-12-03): opt-in, no plan imports it. Plan time only (re-plans of the flagged stages of
fridge_note, peel_banana, produce_to_crisper, sharpen_pencil).

    from _lib import posture as PO
    PO.posture_cost(q, ctx, "R")                 # q = {joint: rad} (or None = the private model as it is); 0 = natural
    PO.posture_terms(q, ctx, "R")                # per item: ADL excess, stop deficit, shoulder elevation (deg)
    PO.posture_flags(Q, t, names, ctx=ctx)       # sustained (> min_s) episodes, the review way (tools/joint_ranges.py + elevation)
    PO.run_flags(run_dir, t0, t1)                # the same on an official run's log.npz
    r = PO.natural_solve(ctx, "R", [goal, ...], hand_q=hq, keep_out=ko)    # kin.solve + ADL comfort, best candidate
    r = PO.choose_hold(ctx, "R", {"label": Pose, ...})                    # ranked table: posture cost + reach error
    goals = PO.spin(goal, point, axis, range(-90, 91, 15))               # wrist goals rotated about an object axis

The table (tools/joint_ranges.py): Ryu 1991 wrist (54 flex / 60 ext / 17 radial / 40 ulnar),
Morrey 1981 elbow 30-130 and supination 50, pronation up to ~70; 10 deg to a model stop; plus, new here,
the humerothoracic elevation of the upper arm (Arm -> ForeArm vs the chest's down axis) above 90 deg = the elbow at or
above shoulder height (ELEV_DEG). Elbow extension (< 30) is not judged while the upper arm hangs (elevation < HANG_DEG 40):
tools/joint_ranges.py flags every official start's resting arm; the elbow flags that matter are raised arms. Clavicle not judged (narrow range; armplan keeps its own window).
Cost = sum ((excess deg) / 10)^2 over the items, so 10 deg past a bound costs 1.0; 0 inside every zone.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from hoigenbench.skills.kin import Kin, Pose

ADL_DEG = {"wrist_flex": (-60.0, 54.0), "wrist_dev": (-17.0, 40.0), "forearm_pron": (-50.0, 70.5), "elbow_flex": (30.0, 130.0)}
STOP_DEG = 10.0            # a judged joint within this of a model stop is flagged
ELEV_DEG = 90.0            # humerothoracic elevation above which the arm is "held at or above shoulder height"
HANG_DEG = 40.0            # elbow extension (< 30) is not judged while the upper arm hangs (elevation below this): a
                           # relaxed arm at the side is straight (every official start; the rule is "at shoulder height")
JUDGED = ("shoulder", "elbow", "forearm", "wrist", "thumb")
MIN_S, GAP_S = 1.0, 0.15   # episodes longer than 1 s, merged over gaps < 0.15 s
SCALE = 10.0               # deg per unit of cost
# kin.solve comfort zones (deg) for the natural IK: the ADL table pulled in by 5-8 deg so a solution has margin
COMFORT_ADL = {"joints": ("forearm_pron", "wrist_flex", "wrist_dev", "elbow_flex"), "w": 2e-3, "frac": 0.2,
               "zone_deg": {"wrist_flex": (-50.0, 46.0), "wrist_dev": (-12.0, 32.0), "forearm_pron": (-42.0, 62.0),
                            "elbow_flex": (38.0, 122.0)}}
_SN = {"R": "Right", "L": "Left"}


def judged(name: str) -> bool:
    if not name[:2] in ("R_", "L_"):
        return False
    suf = name[2:]
    return suf not in ("clav_elev", "clav_prot") and suf.split("_")[0] in JUDGED


def _kin(ctx):
    k = getattr(ctx, "_posture_kin", None)
    if k is None:
        k = ctx._posture_kin = Kin(ctx.info)
    return k


def elevation_deg(d, m, side: str) -> float:
    """Humerothoracic elevation (deg, 0 = arm along the thorax) from MjData d."""
    S = _SN[side]
    v = d.xpos[m.body(f"{S}ForeArm").id] - d.xpos[m.body(f"{S}Arm").id]
    down = -d.xmat[m.body("Chest").id].reshape(3, 3)[:, 2]
    return math.degrees(math.acos(float(np.clip(v @ down / max(np.linalg.norm(v), 1e-9), -1.0, 1.0))))


def item_excess(suf: str, x: float, lo: float, hi: float) -> tuple[float, float]:
    """(ADL excess deg, stop deficit deg) of one judged joint at x deg with model stops lo / hi deg."""
    a, b = ADL_DEG.get(suf, (-1e9, 1e9))
    return max(0.0, a - x, x - b), max(0.0, STOP_DEG - min(x - lo, hi - x))


def _set(ctx, q, side):
    """Private Kin at the ctx's measured state with posture q ({joint: rad}) applied (None: leave it)."""
    k = _kin(ctx)
    k.sync(ctx.obs["mj_qpos"])
    tg = np.asarray(getattr(getattr(ctx, "cmd", None), "targets", None) if getattr(ctx, "cmd", None) is not None else ctx.obs["targets"], float)
    k.set_commanded(tg if np.any(tg) else ctx.obs["targets"])
    if q:
        k.set_commanded(dict(q))
    return k


def posture_terms(q=None, ctx=None, side=None, *, kin=None, names=None) -> dict:
    """Per judged joint of `side` (both sides when None): {name: {"deg", "adl", "stop"}} + {"<S>_elev": {"deg", "adl"}}.
    q: {joint: rad} applied on the planner's private Kin (ctx) over the commanded posture, or kin= a Kin already at
    the posture (kin.solve leaves its model at the solution)."""
    k = kin if kin is not None else _set(ctx, q, side)
    sides = (side,) if side else ("R", "L")
    out = {}
    elev = {s: elevation_deg(k.d, k.m, s) for s in sides}
    for nm in (names or k.actuator_names):
        if not judged(nm) or nm[0] not in sides:
            continue
        i = k.index.get(nm)
        if i is None or k.qadr[i] < 0:
            continue
        x = math.degrees(float(k.d.qpos[k.qadr[i]]))
        lo, hi = math.degrees(k.jlo[i]), math.degrees(k.jhi[i])
        ex, st = item_excess(nm[2:], x, lo, hi)
        if nm[2:] == "elbow_flex" and x < ADL_DEG["elbow_flex"][0] and elev[nm[0]] < HANG_DEG:
            ex = 0.0                                       # hanging arm: a straight elbow is the relaxed posture
        out[nm] = {"deg": round(x, 1), "adl": round(ex, 1), "stop": round(st, 1)}
    for s in sides:
        e = elev[s]
        out[f"{s}_elev"] = {"deg": round(e, 1), "adl": round(max(0.0, e - ELEV_DEG), 1), "stop": 0.0}
    return out


def cost_of(terms: dict, w_stop: float = 1.0, w_thumb: float = 0.5) -> float:
    c = 0.0
    for nm, v in terms.items():
        w = w_thumb if "_thumb_" in nm else 1.0
        c += w * ((v["adl"] / SCALE) ** 2 + w_stop * (v["stop"] / SCALE) ** 2)
    return float(c)


def posture_cost(q=None, ctx=None, side=None, *, kin=None, w_stop=1.0, w_thumb=0.5) -> float:
    """0 inside every zone; ((deg past the ADL bound or into the 10 deg stop band, or elevation past 90) / 10)^2 summed."""
    return cost_of(posture_terms(q, ctx, side, kin=kin), w_stop, w_thumb)


def flags_of(terms: dict) -> list[str]:
    """Short text of the items out of their zone in one posture."""
    out = []
    for nm, v in terms.items():
        if v["adl"] > 0:
            out.append(f"{nm} {v['deg']} (>ADL {v['adl']})")
        elif v["stop"] > 0:
            out.append(f"{nm} {v['deg']} (stop {STOP_DEG - v['stop']:.1f})")
    return out


def _episodes(bad, t, min_s, gap_s=GAP_S):
    idx = np.nonzero(bad)[0]
    if len(idx) == 0:
        return []
    eps, s, p = [], idx[0], idx[0]
    for k in idx[1:]:
        if t[k] - t[p] > gap_s:
            eps.append((s, p))
            s = k
        p = k
    eps.append((s, p))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    return [(s, e) for s, e in eps if t[e] - t[s] + dt >= min_s]


def posture_flags(path, t, names=None, *, ctx=None, ranges=None, elev=None, min_s=MIN_S, sides=("R", "L")) -> list[dict]:
    """Sustained flags of a joint path, the review way: per judged joint, episodes > min_s within STOP_DEG of a stop or
    past the ADL table; per side, episodes with the elevation > ELEV_DEG.
    path: (N, nj) rad with `names`, or a list of {joint: rad} (names = their keys); t: (N,) s.
    ranges: {name: (lo, hi) rad} (default: the ctx's model stops). elev: {side: (N,) deg} (default: FK on ctx when
    given, else not judged). Returns [{"item", "t0", "t1", "dur", "min", "max", "margin", "why"}]."""
    if isinstance(path, (list, tuple)) and path and isinstance(path[0], dict):
        names = names or sorted({n for d in path for n in d})
        Q = np.array([[d.get(n, np.nan) for n in names] for d in path], float)
        for j in range(Q.shape[1]):                        # knots carry only what changes: hold the last value
            col = Q[:, j]
            for i in range(1, len(col)):
                if np.isnan(col[i]):
                    col[i] = col[i - 1]
    else:
        Q = np.asarray(path, float)
    t = np.asarray(t, float)
    k = _kin(ctx) if ctx is not None else None
    if ranges is None and k is not None:
        ranges = {n: (k.jlo[k.index[n]], k.jhi[k.index[n]]) for n in names if n in k.index}
    rows = []
    if elev is None and k is not None:
        elev = {s: [] for s in sides}
        k.sync(ctx.obs["mj_qpos"])
        for row in Q:
            k.set_commanded({n: float(v) for n, v in zip(names, row) if not np.isnan(v)})
            for s in sides:
                elev[s].append(elevation_deg(k.d, k.m, s))
        k.sync(ctx.obs["mj_qpos"])
    for j, nm in enumerate(names):
        if not judged(nm) or nm[0] not in sides or np.all(np.isnan(Q[:, j])):
            continue
        x = np.degrees(Q[:, j])
        lo, hi = np.degrees(ranges[nm]) if ranges and nm in ranges else (-1e9, 1e9)
        a, b = ADL_DEG.get(nm[2:], (-1e9, 1e9))
        low = x < a
        if nm[2:] == "elbow_flex" and elev and nm[0] in elev:
            low &= np.asarray(elev[nm[0]], float) >= HANG_DEG          # hanging arm: straight elbow not judged
        bad = (np.minimum(x - lo, hi - x) < STOP_DEG) | low | (x > b)
        for s, e in _episodes(bad, t, min_s):
            seg = x[s:e + 1]
            mar = float(np.min(np.minimum(seg - lo, hi - seg)))
            why = ([f"stop {mar:.1f}"] if mar < STOP_DEG else []) + ([f">ADL {b:g}"] if seg.max() > b else []) \
                + ([f"<ADL {a:g}"] if np.any(low[s:e + 1]) else [])
            rows.append({"item": nm, "t0": round(float(t[s]), 2), "t1": round(float(t[e]), 2),
                         "dur": round(float(t[e] - t[s]), 2), "min": round(float(seg.min()), 1),
                         "max": round(float(seg.max()), 1), "margin": round(mar, 1), "why": ",".join(why)})
    for s, e_ in (elev or {}).items():
        e_ = np.asarray(e_, float)
        for s0, s1 in _episodes(e_ > ELEV_DEG, t, min_s):
            seg = e_[s0:s1 + 1]
            rows.append({"item": f"{s}_elev", "t0": round(float(t[s0]), 2), "t1": round(float(t[s1]), 2),
                         "dur": round(float(t[s1] - t[s0]), 2), "min": round(float(seg.min()), 1),
                         "max": round(float(seg.max()), 1), "margin": None, "why": f">elev {ELEV_DEG:g}"})
    rows.sort(key=lambda r: (r["item"], r["t0"]))
    return rows


def run_flags(run: str, t0=None, t1=None, min_s=MIN_S) -> list[dict]:
    """posture_flags on a run's log.npz (qpos, model stops from log_meta, elevation from the logged link poses)."""
    d = np.load(f"{run}/log.npz")
    m = json.load(open(f"{run}/log_meta.json"))
    names, rng = list(m["joint_names"]), np.asarray(m["joint_ranges"], float)
    end = int(m.get("policy_end_frame") or len(d["t"]))
    t, Q = d["t"][:end], d["qpos"][:end, :len(names)]
    ln = list(m["link_names"])
    sel = np.ones(len(t), bool)
    if t0 is not None:
        sel &= t >= t0
    if t1 is not None:
        sel &= t <= t1
    lp, lq = d["link_pos"][:end][sel], d["link_quat"][:end][sel]
    elev = {}
    for s in ("R", "L"):
        S = _SN[s]
        v = lp[:, ln.index(f"{S}ForeArm")] - lp[:, ln.index(f"{S}Arm")]
        qc = lq[:, ln.index("Chest")]                       # (w, x, y, z): the chest's z axis in world
        w, x, y, z = qc.T
        zax = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
        elev[s] = np.degrees(np.arccos(np.clip(np.sum(v * -zax, 1) / np.linalg.norm(v, axis=1), -1, 1)))
    return posture_flags(Q[sel], t[sel], names, ranges={n: tuple(r) for n, r in zip(names, rng)}, elev=elev, min_s=min_s)


def flag_table(rows, tag="") -> str:
    L = [f"{tag}{'item':<18}{'t0':>7}{'t1':>7}{'dur':>6}{'min':>7}{'max':>7}  why"]
    for r in rows:
        L.append(f"{tag}{r['item']:<18}{r['t0']:7.2f}{r['t1']:7.2f}{r['dur']:6.2f}{r['min']:7.1f}{r['max']:7.1f}  {r['why']}")
    return "\n".join(L)


# ---- candidate wrist goals -------------------------------------------------------------------------------------
def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def spin(goal: Pose, point, axis, degs) -> dict:
    """{deg: Pose}: the wrist goal rotated rigidly about the line (point, axis), e.g. a held cylinder's axis or the
    contact normal at a fingertip (the grasp stays the same relative to the object; the object turns with it when
    held, which the caller must allow)."""
    point = np.asarray(point, float)
    out = {}
    for dg in degs:
        Rr = _rot(axis, math.radians(dg))
        out[float(dg)] = Pose(point + Rr @ (np.asarray(goal.p, float) - point), Rr @ np.asarray(goal.R, float))
    return out


def shift(goal: Pose, offsets) -> dict:
    """{tuple(dp): Pose}: the wrist goal translated (e.g. hold heights / distances in front of the body)."""
    return {tuple(np.round(np.asarray(dp, float), 3)): Pose(np.asarray(goal.p, float) + np.asarray(dp, float),
                                                             np.asarray(goal.R, float)) for dp in offsets}


# ---- natural IK ------------------------------------------------------------------------------------------------
@dataclass
class NatResult:
    key: object                 # the chosen candidate's key (index for a list)
    goal: Pose
    q: dict                     # the solution's targets ({joint: rad}, arm [+ trunk] [+ hand])
    cost: float                 # posture_cost at the solution
    err_mm: float               # position residual (final, by FK)
    rot_deg: float
    ok: bool                    # within tol_mm / tol_deg and no keep-out penetration
    flags: list                 # flags_of(terms) at the solution
    terms: dict
    rows: list = field(default_factory=list)     # every candidate: dict(key, cost, err_mm, rot_deg, ok, score, flags)
    sol: object = None          # the kin IKSolution (backend "kin") or armplan goal report row (backend "armplan")

    def table(self, tag="") -> str:
        L = [f"[posture {tag}] chosen {self.key}: cost {self.cost:.2f} err {self.err_mm:.1f} mm / {self.rot_deg:.1f} deg "
             f"ok {self.ok} | {'; '.join(self.flags) or 'natural'}"]
        for r in sorted(self.rows, key=lambda r: r["score"]):
            L.append(f"   {str(r['key']):<26} score {r['score']:8.2f} cost {r['cost']:6.2f} err {r['err_mm']:6.1f} mm "
                     f"{r['rot_deg']:5.1f} deg ok {int(r['ok'])} {r.get('mode', '')} | {'; '.join(r['flags'][:4])}")
        return "\n".join(L)


def _score(cost, err_mm, rot_deg, pen_m, tol_mm, tol_deg, w_reach):
    return cost + w_reach * (max(0.0, err_mm - tol_mm) + 0.5 * max(0.0, rot_deg - tol_deg)) + 1e3 * max(0.0, pen_m - 0.001)


def natural_solve(ctx, side, goals, *, hand_q=None, keep_out=None, tol_mm=3.0, tol_deg=5.0, w_reach=2.0,
                  comfort=None, modes=("adl", "plain"), backend="kin", verbose=False, **solve_kw) -> NatResult:
    """Solve every candidate wrist goal (a list or {key: Pose}) and return the most natural one that reaches.

    backend "kin": ctx.kin.solve(side, goal, hand_q=, keep_out=, err="final", comfort=COMFORT_ADL (or `comfort`),
    **solve_kw) and, per `modes`, the plain solve too (the comfort pass only uses the arm's redundancy: elbow swivel,
    clavicle, trunk when solved; it can still lose); the private model is re-synced afterwards.
    backend "armplan": armplan.plan_path(ctx, side, [goal], goals_only=True, posture="adl", hand_q=hand_q, **solve_kw)
    (exact geom clearances, ADL hinges inside its LM; keep_out is ignored, pass allow= / held= etc.).
    score = posture_cost + w_reach x (mm past tol_mm + 0.5 x deg past tol_deg) + penetration penalty.
    The result carries the posture flags of the chosen solution (and of every candidate in .rows)."""
    items = list(goals.items()) if isinstance(goals, dict) else list(enumerate(goals))
    k = ctx.kin
    rows, best = [], None
    for key, g in items:
        tries = []
        if backend == "armplan":
            from . import armplan as AP
            res = AP.plan_path(ctx, side, [g], goals_only=True, hand_q=hand_q, **dict({"posture": "adl"}, **solve_kw))
            row = res.report["goals"][0]
            kk = _set(ctx, res.goals_q[0], side)
            terms = posture_terms(None, None, side, kin=kk)
            tries.append(("armplan", res.goals_q[0], row["err_mm"], row["rot_deg"], max(0.0, -row["slack_mm"]) / 1e3, terms, row))
        else:
            for mode in modes:
                cf = (comfort or COMFORT_ADL) if mode == "adl" else False
                k.sync(ctx.obs["mj_qpos"])
                sol = k.solve(side, g, hand_q=hand_q, keep_out=keep_out, err="final", comfort=cf, **solve_kw)
                terms = posture_terms(None, None, side, kin=k)
                tries.append((mode, dict(sol.targets), 1e3 * float(sol.pos_err_true_m), math.degrees(float(sol.rot_err_true_rad)),
                              float(sol.penetration_m), terms, sol))
            k.sync(ctx.obs["mj_qpos"])
        for mode, q, e, r, pen, terms, sol in tries:
            c = cost_of(terms)
            sc = _score(c, e, r, pen, tol_mm, tol_deg, w_reach)
            ok = e <= tol_mm and r <= tol_deg and pen <= 0.001
            row = dict(key=key, mode=mode, cost=round(c, 3), err_mm=round(e, 2), rot_deg=round(r, 2), ok=ok,
                       score=round(sc, 3), flags=flags_of(terms))
            rows.append(row)
            if best is None or sc < best[0]:
                best = (sc, key, g, q, c, e, r, ok, terms, sol)
    sc, key, g, q, c, e, r, ok, terms, sol = best
    out = NatResult(key, g, q, c, e, r, ok, flags_of(terms), terms, rows, sol)
    if verbose:
        print(out.table(side), flush=True)
    return out


def choose_hold(ctx, side, cands, *, verbose=True, **kw) -> NatResult:
    """Rank candidate holds ({label: wrist Pose} or a list) by posture cost and reach error (natural_solve's score);
    returns the NatResult whose .rows is the ranked table (print .table()). Build candidates with spin() / shift(), or
    from a grasp planner's alternatives (e.g. finehand frames at several rotations about the object's axis)."""
    return natural_solve(ctx, side, cands, verbose=verbose, **kw)
