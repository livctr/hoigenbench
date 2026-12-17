"""Rubric primitives and check factories for new tasks, on top of hoigenbench.rubric.

Pure functions of the episode log (ctx = hoigenbench.rubric.Context): no simulator, no skills. Every per-frame signal is
memoised in ctx, so items may call the same primitive freely. The patterns are tasks/tv_remote/rubric.py's, made
generic; docs/AUTHORING.md section 8 shows them in use and tasks/_template/rubric.py is a complete rubric built on them.

    from hoigenbench.taskkit import rubric as K

Scene access      obj_const, obj_entities, obj_pose, link_pose, hand, table_top, body_links, support_entities
Contacts          touching(ctx, a, b), contact_normals, body_touching, force
Predicates        grasped_by(side, obj) (thumb or palm opposing >= 2 long fingers across the object), lifted(obj, dz),
                  held_lifted, only_hand_touches, Region / in_region, placed(obj, region, upright, still, released),
                  joint_q / opened / closed (fixtures' extra/<name>_q), presses(obj) (re-checked button closures),
                  poured(src, dst) (particles), released(side, obj, after), home_mask(side), onset(side)
Events            ev(mask_fn, after=..., hold_s=...) -> a detector; Event chains: after="E2" (strictly later frames)
Gates             gate_event("E3"), gate_item("X1"), gate_all(...)
Check factories   check_order, check_seated, check_standing, check_event, check_predicate, check_idle_hand,
                  check_home, check_time_band, check_path_ratio, check_force_cap, check_allowed_contacts,
                  check_plausibility, check_smoothness, check_joint_margin, check_grip_band, check_count,
                  check_end_state                    -> each returns check(ctx) -> ItemResult(score, evidence, note)

Thresholds: every default below is labelled like a rubric constant (calibrated / derived / chosen / placeholder); a
task that keeps a default inherits its label and must list it in its rubric.md threshold table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from hoigenbench.log import CONTACT_THRESHOLD_N
from hoigenbench.rubric import ItemResult
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import LONG_FINGERS, SOMA, HandMap
from hoigenbench.rubric.containers import Profile
from hoigenbench.rubric.grasp import Predicate

DEG = np.pi / 180
G = 9.81

# ---- defaults (labelled; a task that keeps one lists it in its rubric.md threshold table) --------------------------
OBJ_TOUCH_N = 0.01           # chosen (drink_water CHOICE 10): object-object / object-furniture contact threshold
BODY_TOUCH_N = CONTACT_THRESHOLD_N   # chosen (hmg_rubric section 0): a body link touches something at > 0.5 N
HOLD_S = 0.2                 # chosen (drink_water / tv_remote): a grasp "held" for >= 0.2 s
LIFT_M = 0.03                # chosen (drink_water E4, tv_remote E3): lifted = >= 3 cm over its start, off its support
OPPOSE_DEG = 90.0            # chosen: the opposing contact's normal and the fingers' mean normal >= 90 deg apart
HOME_M, HOME_ANG = 0.05, 30 * DEG      # chosen (drink_water / tv_remote E9)
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1   # chosen (drink_water M6)
TOP_NZ = np.cos(45 * DEG)    # chosen (tv_remote C5): a "top" contact has its outward normal within 45 deg of up
STILL_V, STILL_W, STILL_S = 0.01, 0.1, 0.5   # chosen (hmg_rubric section 0 "stationary")
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0   # placeholder (drink_water CHOICE 7)
PATH_FULL, PATH_ZERO = 1.6, 2.5        # chosen (drink_water CHOICE 6, tv_remote M6)
JOINT_EXCESS = 2 * DEG       # chosen (drink_water M7)
PEN_M, SELF_PEN_M = 0.005, 0.005       # chosen (drink_water M7)
WRIST_V, PELVIS_V = 2.0, 0.3           # chosen (drink_water M7)


# =====================================================================================================================
# scene access
# =====================================================================================================================
def hand(side: str) -> HandMap:
    return SOMA.hand(side)


def other(side: str) -> str:
    return "L" if side in ("R", "Right") else "R"


def obj_const(ctx, name: str) -> dict:
    """constants["objects"][name] (KeyError with the known names if absent)."""
    objs = ctx.C.get("objects") or {}
    if name not in objs:
        raise KeyError(f"object {name!r} not in constants; known: {sorted(objs)}")
    return objs[name]


def obj_entities(ctx, name: str, parts: bool = True) -> list[str]:
    """The log entities of object `name`: its entity, plus (parts=True) its declared parts that are log entities
    (a remote's button). A fixture's `parts` (moving part + mount) are included too: pass parts=False for the handle
    alone."""
    c = (ctx.C.get("objects") or {}).get(name, {})
    out = [c.get("entity", name)]
    if parts:
        names = set(ctx.log.meta["entity_names"])
        for p in c.get("parts") or []:
            if isinstance(p, str) and p in names and p not in out:
                out.append(p)
    return out


def obj_pose(ctx, name: str):
    return ctx.memo(("K.pose", name), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(name)))


def link_pose(ctx, link: str):
    return ctx.memo(("K.lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def table_top(ctx) -> float | None:
    t = ctx.C.get("table")
    return None if not t else float(t["z_top"])


def body_links(ctx) -> list[str]:
    return ctx.memo("K.body", lambda: HY.body_entities(ctx.log))


def support_entities(ctx) -> list[str]:
    """Furniture + floor: every log entity that is not a body link, not a logged object or one of its parts, and not
    the particle aggregate."""
    def build():
        names = ctx.log.meta["entity_names"]
        body = set(body_links(ctx))
        objs = set(ctx.log.meta.get("object_names") or [])
        parts = set()
        for o, c in (ctx.C.get("objects") or {}).items():
            parts.add(c.get("entity", o))
            parts.update(p for p in (c.get("parts") or []) if isinstance(p, str))
        pe = ctx.log.meta.get("particle_entity")
        return [n for n in names if n not in body and n not in objs and n not in parts and n != pe]
    return ctx.memo("K.supports", build)


def _as_list(x) -> list[str]:
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


# =====================================================================================================================
# contacts
# =====================================================================================================================
def touching(ctx, a, b=None, threshold: float | None = None) -> np.ndarray:
    """(T,) cleaned contact episodes between entity sets a and b. Default threshold: 0.5 N if either side has a body
    link, else 0.01 N (object-object / object-furniture)."""
    if threshold is None:
        body = set(body_links(ctx))
        has_body = any(n in body for n in _as_list(a)) or any(n in body for n in _as_list(b))
        threshold = BODY_TOUCH_N if has_body else OBJ_TOUCH_N
    return ctx.ct.c(a, b, threshold=threshold)


def force(ctx, a, b=None) -> np.ndarray:
    """(T,) summed normal force (N) between entity sets a and b."""
    return ctx.ct.force(a, b)


def contact_normals(ctx, link: str, ents) -> np.ndarray:
    """(T, 3) force-weighted mean contact normal pointing from `link` into `ents` (NaN where no record)."""
    key = ("K.normals", link, tuple(_as_list(ents)))

    def build():
        ct = ctx.ct
        out = np.full((ctx.T, 3), np.nan)
        idx = ct.records(link, ents)
        if len(idx) == 0 or link not in ct.index:
            return out
        n = ct.outward_normal(idx, link)
        w = np.maximum(ct.force_[idx], 1e-9)
        f = ct.frame[idx]
        W = np.bincount(f, weights=w, minlength=ctx.T)[:ctx.T]
        num = np.stack([np.bincount(f, weights=w * n[:, k], minlength=ctx.T)[:ctx.T] for k in range(3)], -1)
        has = W > 0
        v = num[has] / W[has, None]
        out[has] = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        return out
    return ctx.memo(key, build)


def body_touching(ctx, ents, f: int) -> list[str]:
    """Body links touching any of `ents` at frame f (cleaned episodes, > 0.5 N)."""
    return [l for l in body_links(ctx) if touching(ctx, l, ents)[f]]


# =====================================================================================================================
# predicates
# =====================================================================================================================
def _mean_normal(ctx, links: Sequence[str], ents, masks: np.ndarray) -> np.ndarray:
    """(T, 3) unit mean of the contact normals of the links that touch (masks (T, L)); NaN where none touches."""
    acc = np.zeros((ctx.T, 3))
    for j, l in enumerate(links):
        n = contact_normals(ctx, l, ents)
        ok = masks[:, j] & np.isfinite(n[:, 0])
        acc[ok] += n[ok]
    nrm = np.linalg.norm(acc, axis=-1)
    out = np.full((ctx.T, 3), np.nan)
    good = nrm > 1e-9
    out[good] = acc[good] / nrm[good, None]
    return out


def grasped_by(ctx, side: str, obj: str, *, min_fingers: int = 2, opposer: str = "thumb",
               oppose_deg: float = OPPOSE_DEG, ents: Sequence[str] | None = None) -> Predicate:
    """grasp(H, O), generic: (1) the opposer touches O (opposer "thumb": a thumb link; "palm": the palm; "thumb_or_palm":
    either); (2) >= min_fingers of {index, middle, ring, little} touch O with any phalanx; (3) opposition: the
    opposer's contact normal (into O) and the fingers' mean normal are >= oppose_deg apart (forces from opposite sides:
    a pinch, a wrap, a slab grip; a palm pushing from one side with the fingers beside it fails). Contacts are cleaned
    episodes at > 0.5 N; normals from the logged records. `ents` defaults to obj_entities(obj) (case + parts)."""
    ents = list(ents) if ents is not None else obj_entities(ctx, obj)
    key = ("K.grasp", side, tuple(ents), min_fingers, opposer, oppose_deg)

    def build():
        H = hand(side)
        thumb_links = list(H.fingers["thumb"])
        fl = [l for f in LONG_FINGERS for l in H.fingers[f]]
        mf = np.stack([touching(ctx, l, ents) for l in fl], axis=1)
        nf = np.zeros(ctx.T, int)
        for f in LONG_FINGERS:
            cols = [fl.index(l) for l in H.fingers[f]]
            nf += mf[:, cols].any(axis=1)
        fingers = nf >= min_fingers
        n_f = _mean_normal(ctx, fl, ents, mf)
        mt = np.stack([touching(ctx, l, ents) for l in thumb_links], axis=1)
        mp = touching(ctx, H.palm, ents)[:, None]
        cos_lim = np.cos(oppose_deg * DEG)
        parts, labels = {}, {}
        opp_ok = np.zeros(ctx.T, bool)
        opp_touch = np.zeros(ctx.T, bool)
        cand = []
        if opposer in ("thumb", "thumb_or_palm"):
            cand.append((thumb_links, mt))
        if opposer in ("palm", "thumb_or_palm"):
            cand.append(([H.palm], mp))
        if not cand:
            raise ValueError(f"opposer must be thumb | palm | thumb_or_palm, not {opposer!r}")
        for links, m in cand:
            t = m.any(axis=1)
            n_o = _mean_normal(ctx, links, ents, m)
            with np.errstate(invalid="ignore"):
                c = np.sum(n_o * n_f, axis=-1)
            opp_touch |= t
            opp_ok |= t & np.nan_to_num(c <= cos_lim + 1e-9, nan=False)
        parts["opposer"] = opp_touch
        labels["opposer"] = f"{'thumb' if opposer == 'thumb' else opposer.replace('_', ' ')} not touching"
        parts["fingers"] = fingers
        labels["fingers"] = f"fewer than {min_fingers} long fingers touching"
        parts["opposition"] = opp_ok | ~(opp_touch & fingers)      # judged only when both touch
        labels["opposition"] = f"no opposition (normals < {oppose_deg:.0f} deg apart: pushing from one side)"
        holds = opp_touch & fingers & opp_ok
        p = Predicate(f"grasp({side}, {obj})", holds, parts, labels)
        p.n_fingers = nf
        return p
    return ctx.memo(key, build)


def lifted(ctx, obj: str, dz: float = LIFT_M, supports: Sequence[str] | None = None, ref_frame: int = 0) -> np.ndarray:
    """(T,) the object's frame is >= dz above its height at ref_frame and none of its entities touches a support
    (default: support_entities(): furniture + floor) at > 0.01 N."""
    sup = tuple(supports) if supports is not None else tuple(support_entities(ctx))
    key = ("K.lifted", obj, dz, sup, ref_frame)

    def build():
        p, _ = obj_pose(ctx, obj)
        ents = obj_entities(ctx, obj)
        on = touching(ctx, ents, list(sup), threshold=OBJ_TOUCH_N) if sup else np.zeros(ctx.T, bool)
        return ~on & (p[:, 2] >= p[ref_frame, 2] + dz)
    return ctx.memo(key, build)


def only_hand_touches(ctx, side: str, obj: str) -> np.ndarray:
    """(T,) no body link outside hand `side` touches the object."""
    def build():
        ents = obj_entities(ctx, obj)
        H = set(hand(side).links)
        others = [l for l in body_links(ctx) if l not in H]
        return ~touching(ctx, others, ents)
    return ctx.memo(("K.only_hand", side, obj), build)


def held_lifted(ctx, side: str, obj: str, dz: float = LIFT_M, **grasp_kw) -> Predicate:
    """grasped_by(side, obj) & lifted(obj, dz) & only_hand_touches(side, obj): "the named hand alone holds it up"."""
    key = ("K.held_lifted", side, obj, dz, tuple(sorted(grasp_kw.items())))

    def build():
        g = grasped_by(ctx, side, obj, **grasp_kw)
        lf = lifted(ctx, obj, dz)
        oh = only_hand_touches(ctx, side, obj)
        parts = dict(g.parts)
        labels = dict(g.labels)
        parts["lifted"], labels["lifted"] = lf, f"not lifted {dz * 100:.0f} cm off its support"
        parts["alone"], labels["alone"] = oh, "touched by another body part"
        return Predicate(f"held_lifted({side}, {obj})", g.holds & lf & oh, parts, labels)
    return ctx.memo(key, build)


@dataclass
class Region:
    """A goal region for an object's reference point. kind "polygon": world xy polygon + z range; kind "box": an
    axis-aligned box [lo, hi] in the frame of object `rel` (None = world). `point`: the object-frame point tested
    (default its frame origin, i.e. the base centre for most builders)."""
    kind: str = "box"
    lo: Sequence[float] | None = None
    hi: Sequence[float] | None = None
    polygon: Sequence[Sequence[float]] | None = None
    z: Sequence[float] = (-np.inf, np.inf)
    rel: str | None = None
    point: Sequence[float] = (0.0, 0.0, 0.0)
    name: str = "region"

    def key(self):
        return (self.kind, None if self.lo is None else tuple(self.lo), None if self.hi is None else tuple(self.hi),
                None if self.polygon is None else tuple(map(tuple, self.polygon)), tuple(self.z), self.rel,
                tuple(self.point), self.name)


def in_region(ctx, obj: str, region: Region) -> np.ndarray:
    def build():
        p, q = obj_pose(ctx, obj)
        pt = p + S.qrot(q, np.broadcast_to(np.asarray(region.point, float), p.shape))
        if region.kind == "polygon":
            m = S.point_in_polygon(pt[:, :2], np.asarray(region.polygon, float))
            return m & (pt[:, 2] >= region.z[0]) & (pt[:, 2] <= region.z[1])
        if region.kind != "box":
            raise ValueError(f"region kind must be box | polygon, not {region.kind!r}")
        if region.rel is not None:
            rp, rq = obj_pose(ctx, region.rel)
            pt = S.qinvrot(rq, pt - rp)
        lo, hi = np.asarray(region.lo, float), np.asarray(region.hi, float)
        return np.all((pt >= lo) & (pt <= hi), axis=-1)
    return ctx.memo(("K.in_region", obj, region.key()), build)


def tilt(ctx, obj: str, up_local=(0.0, 0.0, 1.0)) -> np.ndarray:
    return ctx.memo(("K.tilt", obj, tuple(up_local)), lambda: S.tilt(obj_pose(ctx, obj)[1], np.asarray(up_local, float)))


def still(ctx, obj: str, v_max: float = STILL_V, w_max: float = STILL_W, hold_s: float = STILL_S) -> np.ndarray:
    def build():
        p, q = obj_pose(ctx, obj)
        return B.stationary(p, q, ctx.hz, v_max, w_max, hold_s)
    return ctx.memo(("K.still", obj, v_max, w_max, hold_s), build)


def placed(ctx, obj: str, region: Region | None = None, *, upright_deg: float | None = None,
           up_local=(0.0, 0.0, 1.0), stationary: bool = True, support: Sequence[str] | str | None = None,
           hands_off: bool = False) -> np.ndarray:
    """(T,) the object is in `region` (if given), tilted <= upright_deg (if given), stationary (forward-looking 0.5 s),
    touching `support` (an entity or list; if given) at > 0.01 N, and (hands_off) touched by no body link."""
    sup = tuple(_as_list(support))
    key = ("K.placed", obj, None if region is None else region.key(), upright_deg, tuple(up_local), stationary, sup,
           hands_off)

    def build():
        m = np.ones(ctx.T, bool)
        if region is not None:
            m &= in_region(ctx, obj, region)
        if upright_deg is not None:
            m &= tilt(ctx, obj, up_local) <= upright_deg * DEG
        if stationary:
            m &= still(ctx, obj)
        ents = obj_entities(ctx, obj)
        if sup:
            m &= touching(ctx, ents, list(sup), threshold=OBJ_TOUCH_N)
        if hands_off:
            m &= ~touching(ctx, body_links(ctx), ents)
        return m
    return ctx.memo(key, build)


def extra(ctx, key: str) -> np.ndarray | None:
    """(T,) first column of log array extra/<key> (None if absent)."""
    a = ctx.log.arrays.get(f"extra/{key}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1)[:, 0]


def joint_q(ctx, name: str, key: str | None = None) -> np.ndarray:
    """(T,) a fixture's joint displacement (extra/<name>_q: m for a slide, rad for a hinge; fixtures.py)."""
    q = extra(ctx, key or f"{name}_q")
    if q is None:
        raise KeyError(f"no extra/{key or name + '_q'} in the log (fixture {name!r})")
    return q


def _q_closed(ctx, name: str, q_closed: float | None) -> float:
    if q_closed is not None:
        return float(q_closed)
    j = (obj_const(ctx, name).get("joint") or {})
    return float(j.get("q_closed", 0.0))


def opened(ctx, name: str, q_open: float, *, q_closed: float | None = None, key: str | None = None) -> np.ndarray:
    """(T,) the fixture is open at least |q_open - q_closed| from closed (in the direction of q_open)."""
    qc = _q_closed(ctx, name, q_closed)
    q = joint_q(ctx, name, key)
    s = np.sign(q_open - qc) or 1.0
    return s * (q - qc) >= abs(q_open - qc)


def closed(ctx, name: str, tol: float, *, q_closed: float | None = None, key: str | None = None) -> np.ndarray:
    qc = _q_closed(ctx, name, q_closed)
    return np.abs(joint_q(ctx, name, key) - qc) <= tol


def onset(ctx, side: str, start: int | None = 0, before: int | None = None, v: float = ONSET_V,
          sustain_s: float = ONSET_SUSTAIN_S) -> int | None:
    """First frame >= start where the wrist moves faster than v for >= sustain_s."""
    if start is None:
        return None
    p = link_pose(ctx, hand(side).palm)[0]
    return B.onset(B.lin_speed(p, ctx.hz), ctx.hz, v, start, before, sustain_s)


def home_mask(ctx, side: str, pos_tol: float = HOME_M, ang_tol: float = HOME_ANG, ref_frame: int = 0) -> np.ndarray:
    """(T,) the wrist within pos_tol and ang_tol of its pose at ref_frame, stationary."""
    def build():
        p, q = link_pose(ctx, hand(side).palm)
        d = np.linalg.norm(p - p[ref_frame], axis=-1)
        a = S.qdist(np.broadcast_to(q[ref_frame], q.shape), q)
        return (d <= pos_tol) & (a <= ang_tol) & B.stationary(p, q, ctx.hz)
    return ctx.memo(("K.home", side, pos_tol, ang_tol, ref_frame), build)


def released(ctx, side: str, obj: str, after: int | None, hold_s: float = HOLD_S) -> int | None:
    """First frame > after from which hand `side` does not touch the object for >= hold_s (None if after is None)."""
    if after is None:
        return None
    m = ~touching(ctx, hand(side).links, obj_entities(ctx, obj))
    return B.first_held(m, ctx.hz, hold_s, after + 1)


# ---- buttons: a press re-checked from the log (tv_remote's presses(), generic) --------------------------------------
def press_frames(ctx, obj: str, button: dict | None = None) -> tuple[list[int], str]:
    """Closure frames of the button of `obj`: extra/<obj>_presses increments, else extra/<obj>_button_closed rising
    edges, else extra/<obj>_button_depth crossing button['S2'] with release hysteresis button['release']."""
    pc = extra(ctx, f"{obj}_presses")
    if pc is not None:
        return [int(f) for f in np.flatnonzero(np.diff(pc) > 0.5) + 1], "presses counter"
    cl = extra(ctx, f"{obj}_button_closed")
    if cl is not None:
        b = cl > 0.5
        return [int(f) for f in np.flatnonzero(b[1:] & ~b[:-1]) + 1], "closed flag"
    dp = extra(ctx, f"{obj}_button_depth")
    btn = button or (obj_const(ctx, obj).get("button") or {})
    if dp is None or "S2" not in btn:
        return [], "no button signal in the log"
    s2, srel = float(btn["S2"]), float(btn.get("release", 0.5 * float(btn["S2"])))
    out, cl_ = [], False
    for f, q in enumerate(dp):
        if not cl_ and q >= s2:
            cl_ = True
            out.append(f)
        elif cl_ and q < srel:
            cl_ = False
    return out, "depression"


def presses(ctx, obj: str, side: str, *, button_entity: str | None = None, window_s: float = 0.15,
            require: Callable[[Any], np.ndarray] | None = None, require_label: str = "precondition not met") -> list[dict]:
    """Every press of obj's button, re-checked: the body links and other entities touching the button in the
    window_s before the closure (chosen 0.15 s, tv_remote), the presser = the `side` hand's link with the largest summed
    force; valid = a `side`-hand presser, nothing else on the button, and require(ctx)[frame] (e.g. the object held
    and lifted). Returns [{frame, t, presser, others, valid, why}]."""
    key = ("K.presses", obj, side, button_entity, window_s, None if require is None else id(require))

    def build():
        ct = ctx.ct
        btn = button_entity or (obj_const(ctx, obj).get("button") or {}).get("entity") or f"{obj}_button"
        frames, _ = press_frames(ctx, obj)
        body = set(body_links(ctx))
        H = set(hand(side).links)
        ents = [e for e in ctx.log.meta["entity_names"] if e != btn and e not in obj_entities(ctx, obj)]
        req = require(ctx) if require is not None else np.ones(ctx.T, bool)
        nw = max(1, B.n_frames(window_s, ctx.hz))
        out = []
        for f in frames:
            lo = max(0, f - nw)
            who = {}
            for e in ents:
                F = ct.force(e, btn)[lo:f + 1]
                if (F > (BODY_TOUCH_N if e in body else OBJ_TOUCH_N)).any():
                    who[e] = float(F.sum())
            mine = {k: v for k, v in who.items() if k in H}
            others = [k for k in who if k not in H]
            presser = max(mine, key=mine.get) if mine else None
            why = []
            if presser is None:
                why.append(f"no {side}-hand link on the button")
            if others:
                why.append("also on the button: " + ", ".join(others))
            if not req[f]:
                why.append(require_label)
            out.append({"frame": int(f), "t": float(ctx.t[f]), "presser": presser, "others": others,
                        "valid": not why, "why": why})
        return out
    return ctx.memo(key, build)


# ---- pouring (particles) -----------------------------------------------------------------------------------------
def poured(ctx, src: str, dst: str, *, margin: float = 0.0) -> dict:
    """Particle bookkeeping for a pour: per frame the fraction of all particles inside src's and dst's interiors
    (constants objects[*].interior_profile, containers.Profile) and elsewhere ("out"). The rubric decides what a valid
    pour is (gate it on the action: src held by the hand and tilted while particles leave it)."""
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or P.size == 0:
            raise KeyError("no particles in the log")
        P = np.asarray(P, np.float64)
        N = P.shape[1]
        out = {"N": N}
        for k, name in (("src", src), ("dst", dst)):
            prof = Profile(obj_const(ctx, name)["interior_profile"])
            p, q = obj_pose(ctx, name)
            out[f"in_{k}"] = prof.inside(P, p, q, margin).mean(axis=1)
        out["out"] = 1.0 - out["in_src"] - out["in_dst"]
        return out
    return ctx.memo(("K.poured", src, dst, margin), build)


# =====================================================================================================================
# events and gates
# =====================================================================================================================
def _start(ctx, after) -> int | None:
    """Search start for `after`: None -> 0; an event id -> its frame + 1 (strictly later; None if undetected); an int ->
    that frame; a callable(ctx) -> its frame (+0)."""
    if after is None:
        return 0
    if isinstance(after, str):
        return B.after(ctx.event(after))
    if callable(after):
        return after(ctx)
    return int(after)


def ev(mask_fn: Callable[[Any], np.ndarray], after=None, hold_s: float = 0.0, before=None) -> Callable[[Any], int | None]:
    """An event detector: the first frame (after `after`, before `before`) from which mask_fn(ctx) holds for >= hold_s
    (hold_s 0: the first frame it holds). after / before: None, an event id ("E2": strictly after / before it), a frame,
    or a callable(ctx) -> frame."""
    def detect(ctx):
        s = _start(ctx, after)
        if s is None:
            return None
        b = None
        if before is not None:
            b = ctx.event(before) if isinstance(before, str) else (before(ctx) if callable(before) else int(before))
            if b is None:
                b = None
        m = mask_fn(ctx)
        return B.first_held(m, ctx.hz, hold_s, s, b) if hold_s > 0 else B.first_true(m, s, b)
    return detect


def gate_event(eid: str, what: str = ""):
    """Gate: event `eid` detected. Use with Item(..., gate=gate_event("E3", "remote lifted"), gate_label="E3")."""
    def gate(ctx):
        return ctx.event(eid) is not None, f"{eid}{' (' + what + ')' if what else ''} not detected"
    gate.__name__ = f"gate_{eid}"
    return gate


def gate_item(iid: str, min_score: float = 1.0, what: str = ""):
    def gate(ctx):
        return ctx.item(iid).score >= min_score, f"{iid}{' (' + what + ')' if what else ''} not passed"
    gate.__name__ = f"gate_{iid}"
    return gate


def gate_all(*gates):
    def gate(ctx):
        for g in gates:
            r = g(ctx)
            ok, why = (r if isinstance(r, tuple) else (bool(r), ""))
            if not ok:
                return False, why
        return True, ""
    return gate


# =====================================================================================================================
# scoring helpers
# =====================================================================================================================
def band(x: float, lo0: float, lo1: float, hi1: float, hi0: float) -> float:
    """Trapezoid: 0 at <= lo0, 1 on [lo1, hi1], 0 at >= hi0, linear between (NaN -> 0)."""
    if x is None or not np.isfinite(x):
        return 0.0
    if x < lo1:
        return float(np.clip((x - lo0) / max(lo1 - lo0, 1e-12), 0, 1)) if lo1 > lo0 else float(x >= lo1)
    if x > hi1:
        return float(np.clip((hi0 - x) / max(hi0 - hi1, 1e-12), 0, 1)) if hi0 > hi1 else float(x <= hi1)
    return 1.0


def _frame_of(ctx, at) -> int | None:
    if at is None:
        return None
    if isinstance(at, str):
        return ctx.event(at)
    if callable(at):
        return at(ctx)
    return int(at)


# =====================================================================================================================
# check factories: each returns check(ctx) -> ItemResult
# =====================================================================================================================
def check_order(constraints: Sequence[tuple[str, str, str]]):
    """Fraction of precedence constraints (a, "<" | "<=", b) that hold (undetected = infinity fails): M1."""
    def check(ctx):
        E = ctx.events
        out, fail = [], []
        for a, op, b in constraints:
            ok = B.ev_le(E[a], E[b]) if op == "<=" else B.ev_lt(E[a], E[b])
            out.append({"c": f"{a}{op}{b}", "holds": ok})
            if not ok:
                miss = [x for x in (a, b) if E[x] is None]
                fail.append(f"{a}{op}{b}" + (f" ({'/'.join(miss)} undetected)" if miss else ""))
        n = sum(o["holds"] for o in out)
        note = f"{n}/{len(out)} precedence constraints hold" + (
            f"; failing: {', '.join(fail[:4])}{' ...' if len(fail) > 4 else ''}" if fail else "") + "."
        return ItemResult(n / max(len(out), 1), {"constraints": out}, note)
    return check


def check_seated(seat: str = "chair", min_frac: float = 0.98, max_disp: float = 0.10):
    """The person stays seated (M2): pelvis on the seat >= min_frac of frames (chosen 98 %) and the pelvis within
    max_disp of its start (chosen 10 cm). Use with multiplier="progress"."""
    def check(ctx):
        frac = B.frac(touching(ctx, SOMA.pelvis, seat))
        p = np.asarray(ctx.log.arrays["root_pos"], np.float64)
        disp = float(np.linalg.norm(p - p[0], axis=-1).max())
        a, b = frac >= min_frac, disp <= max_disp
        return ItemResult((a + b) / 2, {"seat_contact_frac": frac, "pelvis_max_disp_m": disp},
                          f"Pelvis on the seat {frac:.0%} of frames (needs {min_frac:.0%}); max pelvis displacement "
                          f"{disp * 100:.1f} cm (limit {max_disp * 100:.0f} cm).")
    return check


def check_standing(floor: str = "floor", min_frac: float = 0.98, max_disp: float = 0.15, feet_still_m: float = 0.03):
    """The person stays standing in place: both feet on the floor >= min_frac of frames (chosen 98 %), each foot within
    feet_still_m of its start (chosen 3 cm: no stepping), the pelvis within max_disp (chosen 15 cm: a lean, not a
    walk). Use with multiplier="progress"."""
    def check(ctx):
        legs = SOMA.legs
        feet = {s: [legs[s][2], legs[s][3]] for s in ("L", "R")}
        on = np.ones(ctx.T, bool)
        moved = 0.0
        for s, links in feet.items():
            on &= touching(ctx, links, floor)
            p = link_pose(ctx, links[0])[0]
            moved = max(moved, float(np.linalg.norm(p[:, :2] - p[0, :2], axis=-1).max()))
        frac = B.frac(on)
        p = np.asarray(ctx.log.arrays["root_pos"], np.float64)
        disp = float(np.linalg.norm(p - p[0], axis=-1).max())
        checks = [frac >= min_frac, moved <= feet_still_m, disp <= max_disp]
        return ItemResult(sum(checks) / 3, {"feet_on_floor_frac": frac, "foot_max_move_m": moved,
                                            "pelvis_max_disp_m": disp},
                          f"Both feet on the floor {frac:.0%} of frames (needs {min_frac:.0%}); feet moved up to "
                          f"{moved * 100:.1f} cm (limit {feet_still_m * 100:.0f}); pelvis displacement {disp * 100:.1f} cm "
                          f"(limit {max_disp * 100:.0f}).")
    return check


def check_event(eid: str, done: str, missing: str):
    """Binary: event detected. done / missing: note templates; done may use {t}."""
    def check(ctx):
        f = ctx.event(eid)
        return ItemResult(float(f is not None), {eid: f},
                          done.format(t=ctx.fmt_t(f)) if f is not None else missing)
    return check


def check_predicate(pred: Callable[[Any], Predicate | np.ndarray], a: str, b: str | None, *, at: str | None = None,
                    w_at: float = 2 / 7, full_miss: float = 0.05, zero_miss: float = 0.50, what: str = "the grasp"):
    """A contact predicate kept over a phase (tv_remote C1): w_at for holding at event `at` (if given), the rest
    ramp(miss; full_miss -> zero_miss) with miss = the fraction of [a, b] where it fails (b None: to the end; chosen
    5 % / 50 %)."""
    def check(ctx):
        p = pred(ctx)
        holds = p.holds if isinstance(p, Predicate) else np.asarray(p, bool)
        fa = ctx.event(at) if at else None
        s_at = 1.0 if at is None else float(fa is not None and bool(holds[fa]))
        sl = ctx.window(a, b)
        if sl is None:
            return ItemResult((w_at * s_at) if at else 0.0, {"at": fa},
                              f"{what.capitalize()}: the phase [{a}, {b}] never started ({a} not detected).")
        miss = 1.0 - float(holds[sl].mean())
        r = B.ramp(miss, full_miss, zero_miss)
        score = w_at * s_at + (1 - w_at) * r if at else r
        worst = p.worst(sl) if isinstance(p, Predicate) else ""
        note = (f"{what.capitalize()} {'held' if s_at else 'not held'} at {at}; " if at else f"{what.capitalize()}: ") + \
            f"fails on {miss:.0%} of frames in [{a}, {b or 'end'}] (full credit <= {full_miss:.0%}, 0 at " \
            f"{zero_miss:.0%})" + (f"; most often: {worst}" if worst and miss > 0 else "") + "."
        return ItemResult(score, {"miss_frac": miss, "held_at": s_at}, note)
    return check


def check_idle_hand(side: str, full: float = 0.05, zero: float = 0.15, may_touch: Sequence[str] = ()):
    """The idle hand stays where it was (tv_remote M4): ramp(max wrist displacement; full -> zero, chosen 5 / 15 cm),
    x 0 if it touches anything that is not the body or in may_touch. Gate it on an event doing nothing cannot fire."""
    def check(ctx):
        H = hand(side)
        p, _ = link_pose(ctx, H.palm)
        d = float(np.linalg.norm(p - p[0], axis=-1).max())
        body = set(body_links(ctx))
        touched = set()
        for pr in ctx.ct.pairs(H.links):
            a, b = ctx.ct.pair_names(pr)
            o = b if a in H.links else a
            if o in body or o in may_touch:
                continue
            if (ctx.ct.force_[ctx.ct.pair_records(pr)] > BODY_TOUCH_N).any():
                touched.add(o)
        s = B.ramp(d, full, zero) * (0.0 if touched else 1.0)
        return ItemResult(s, {"max_disp_m": d, "touched": sorted(touched)},
                          f"The {'left' if side == 'L' else 'right'} wrist moved at most {d * 100:.1f} cm from its start "
                          f"(full credit <= {full * 100:.0f} cm, 0 at {zero * 100:.0f})" +
                          (f"; it touched {', '.join(sorted(touched))}." if touched else "; it touched nothing but the body."))
    return check


def check_home(side: str, full: float = 0.05, zero: float = 0.20, ang: float = HOME_ANG):
    """The hand returns (tv_remote M8): ramp(end distance of the wrist from its t = 0 position; full -> zero, chosen
    5 / 20 cm), halved if the end orientation is > ang off. Gate it on the release event."""
    def check(ctx):
        p, q = link_pose(ctx, hand(side).palm)
        d = float(np.linalg.norm(p[-1] - p[0]))
        a = float(S.qdist(q[0], q[-1]))
        s = B.ramp(d, full, zero) * (0.5 if a > ang else 1.0)
        return ItemResult(s, {"dist_m": d, "angle_deg": np.degrees(a)},
                          f"At episode end the {'left' if side == 'L' else 'right'} wrist is {d * 100:.1f} cm / "
                          f"{np.degrees(a):.0f} deg from its start (full credit <= {full * 100:.0f} cm and "
                          f"{np.degrees(ang):.0f} deg).")
    return check


def check_time_band(start, end: str, full: float, zero: float, what: str = "the whole action"):
    """Duration from `start` to event `end`: ramp(T; full -> zero). start: an event id, or ("onset", side[, before_event])
    = the wrist's movement onset (> 5 cm/s for 0.1 s) before that event. Not timed (score 0) if either is missing."""
    def check(ctx):
        fe = ctx.event(end)
        if isinstance(start, tuple) and start[0] == "onset":
            before = ctx.event(start[2]) if len(start) > 2 else None
            fs = onset(ctx, start[1], 0, before)
        else:
            fs = _frame_of(ctx, start)
        if fe is None or fs is None:
            return ItemResult(0.0, {"start": fs, "end": fe},
                              f"Not timed: {'the end event ' + end + ' was not detected' if fe is None else 'no start detected'}.")
        dur = float(ctx.t[fe] - ctx.t[fs])
        return ItemResult(B.ramp(dur, full, zero), {"duration_s": dur, "start_t": float(ctx.t[fs])},
                          f"{what.capitalize()} took {dur:.1f} s (from {ctx.t[fs]:.2f} s to {end}; full credit <= "
                          f"{full:.0f} s, 0 at {zero:.0f} s).")
    return check


def check_path_ratio(side: str, end: str, start=("onset",), full: float = PATH_FULL, zero: float = PATH_ZERO,
                     what: str = "the reach"):
    """Reach straightness (tv_remote M6): rho = wrist path / straight line from the movement onset (before `end`) to
    event `end`; ramp(rho; full -> zero) (chosen 1.6 / 2.5)."""
    def check(ctx):
        fe = ctx.event(end)
        fs = onset(ctx, side, 0, fe) if start[0] == "onset" else _frame_of(ctx, start)
        if fe is None or fs is None or fe <= fs:
            return ItemResult(0.0, {}, f"No {what} detected (movement onset or {end} missing).")
        p = link_pose(ctx, hand(side).palm)[0][fs:fe + 1]
        rho = S.straightness(p)
        return ItemResult(B.ramp(rho, full, zero), {"rho": rho, "path_m": S.path_length(p)},
                          f"{what.capitalize()}: path / straight line = {rho:.2f} (full credit <= {full}, 0 at {zero}).")
    return check


def check_force_cap(a, b, at, full: float, zero: float, window_s: float = 0.3, what: str = "force"):
    """Peak force between entity sets a and b within +-window_s of frame `at` (event id / callable / int):
    ramp(peak; full -> zero). With at=("window", ev_a, ev_b): the peak over that event window instead."""
    def check(ctx):
        F = force(ctx, a, b)
        if isinstance(at, tuple) and at[0] == "window":
            sl = ctx.window(at[1], at[2])
            if sl is None:
                return ItemResult(0.0, {}, f"No {what} to judge ({at[1]} not detected).")
            seg, where = F[sl], f"between {at[1]} and {at[2]}"
        else:
            f = _frame_of(ctx, at)
            if f is None:
                return ItemResult(0.0, {}, f"No {what} to judge (its event was not detected).")
            nw = B.n_frames(window_s, ctx.hz)
            seg, where = F[max(0, f - nw):f + nw + 1], f"within {window_s:.1f} s of {ctx.fmt_t(f)}"
        pk = float(seg.max()) if seg.size else 0.0
        return ItemResult(B.ramp(pk, full, zero), {"peak_N": pk},
                          f"Peak {what} {where}: {pk:.1f} N (full credit <= {full:g} N, 0 at {zero:g} N).")
    return check


# ---- allowed contacts ---------------------------------------------------------------------------------------------
def body_group(name: str) -> list[str]:
    """Body link groups for allowed-contact specs: R_hand / L_hand / hands, R_forearm / L_forearm / forearms,
    R_arm / L_arm (shoulder, upper arm, forearm), pelvis, torso, head, legs (thighs, shins, feet, toes), feet;
    anything else is taken as a link name."""
    if name in ("R_hand", "L_hand"):
        return hand(name[0]).links
    if name == "hands":
        return hand("R").links + hand("L").links
    if name in ("R_forearm", "L_forearm"):
        return [hand(name[0]).forearm]
    if name == "forearms":
        return [hand("R").forearm, hand("L").forearm]
    if name in ("R_arm", "L_arm"):
        return SOMA.arm_links(name[0])
    if name == "pelvis":
        return [SOMA.pelvis]
    if name == "torso":
        return list(SOMA.torso)
    if name == "head":
        return list(SOMA.head)
    if name == "legs":
        return SOMA.leg_links()
    if name == "feet":
        return [SOMA.legs[s][k] for s in ("L", "R") for k in (2, 3)]
    return [name]


ALLOWED_SEATED = {"pelvis": ["chair"], "legs": ["chair", "floor"], "torso": ["chair"], "forearms": ["table:top"]}
ALLOWED_STANDING = {"feet": ["floor"]}


def allowed_contact_violations(ctx, allowed: dict[str, Sequence[str]], min_force: float = BODY_TOUCH_N):
    """(viol (T,) bool, per-pair frame counts) for body-vs-non-body contacts not in `allowed`. allowed: {group or link:
    [entity, "entity:top", ...]}; "<entity>:top" allows only contacts whose normal out of that entity points up
    (within 45 deg: a table top, not its edge or underside). Body-body contacts are not judged here."""
    key = ("K.allowed", tuple((k, tuple(v)) for k, v in sorted(allowed.items())), min_force)

    def build():
        ct = ctx.ct
        body = set(body_links(ctx))
        rules: dict[str, dict[str, bool]] = {}          # link -> entity -> top_only
        for grp, ents in allowed.items():
            for l in body_group(grp):
                d = rules.setdefault(l, {})
                for e in ents:
                    en, top = (e[:-4], True) if e.endswith(":top") else (e, False)
                    d[en] = d.get(en, True) and top if en in d else top
        viol = np.zeros(ctx.T, bool)
        per = {}
        for p in range(len(ct.pair_lo)):
            a, b = ct.pair_names(p)
            if (a in body) == (b in body):
                continue
            link, oth = (a, b) if a in body else (b, a)
            rule = rules.get(link, {})
            idx = ct.pair_records(p)
            idx = idx[ct.force_[idx] > min_force]
            if len(idx) == 0:
                continue
            if oth in rule:
                if not rule[oth]:
                    continue
                n_out = ct.outward_normal(idx, oth)
                idx = idx[n_out[:, 2] < TOP_NZ]
                kind = f"{link}-{oth} edge/side"
            else:
                kind = f"{link}-{oth}"
            if len(idx) == 0:
                continue
            m = np.zeros(ctx.T, bool)
            m[ct.frame[idx]] = True
            m = B.clean_episodes(m, ctx.hz)
            if m.any():
                per[kind] = per.get(kind, 0) + int(m.sum())
                viol |= m
        return viol, per
    return ctx.memo(key, build)


def check_allowed_contacts(allowed: dict[str, Sequence[str]], full_s: float = 0.1, zero_s: float = 1.5):
    """Only allowed contacts (tv_remote C5): ramp(disallowed-contact time; full_s -> zero_s, chosen 0.1 / 1.5 s). Start
    from ALLOWED_SEATED / ALLOWED_STANDING and add the acting hand's objects. Use with multiplier="progress"."""
    def check(ctx):
        viol, per = allowed_contact_violations(ctx, allowed)
        Tv = float(viol.sum() / ctx.hz)
        top = sorted(per.items(), key=lambda kv: -kv[1])[:4]
        return ItemResult(B.ramp(Tv, full_s, zero_s), {"T_v_s": Tv, "pairs_s": {k: v / ctx.hz for k, v in per.items()}},
                          f"Disallowed-contact time {Tv:.2f} s (full credit <= {full_s} s, 0 at {zero_s} s)" +
                          (": " + ", ".join(f"{k} {v / ctx.hz:.2f} s" for k, v in top) + "." if top else "."))
    return check


# ---- hygiene ----------------------------------------------------------------------------------------------------
def ldlj(ctx, side: str, lo: int | None, hi: int | None, cutoff_hz: float = LDLJ_CUTOFF_HZ) -> float | None:
    """LDLJ of the wrist over frames [lo, hi] (Balasubramanian et al. 2015; higher = smoother)."""
    if lo is None or hi is None or hi <= lo:
        return None
    v, j = ctx.memo(("K.ldlj_deriv", side, cutoff_hz),
                    lambda: HY.filtered_derivatives(link_pose(ctx, hand(side).palm)[0], ctx.hz, cutoff_hz))
    return HY.ldlj(v, j, ctx.hz, lo, hi)


def _segment(ctx, side, seg):
    """seg: (start, end) with start an event id, ("onset", before_event) or a frame; end an event id or frame."""
    a, b = seg
    fb = _frame_of(ctx, b)
    if isinstance(a, tuple) and a[0] == "onset":
        fa = onset(ctx, side, 0, fb)
    else:
        fa = _frame_of(ctx, a)
    return fa, fb


def check_plausibility(objects: Sequence[str] = (), furniture: Sequence[str] | None = None,
                       reach: tuple | None = None, joint_excess: float = JOINT_EXCESS, pen_m: float = PEN_M,
                       self_pen_m: float = SELF_PEN_M, wrist_v: float = WRIST_V, pelvis_v: float = PELVIS_V,
                       ldlj_min: float = LDLJ_MIN):
    """Physically plausible motion (tv_remote M7), 5 checks of equal weight: joint limits (+2 deg), penetration into the
    objects and furniture (<= 5 mm), self-penetration (<= 5 mm), speed caps (wrists <= 2 m/s, pelvis <= 0.3 m/s),
    smoothness of the reach (LDLJ >= -9, placeholder). reach = (side, ("onset", "E2"), "E2"): the segment. Use with
    multiplier="progress"."""
    def check(ctx):
        log, ct, hz = ctx.log, ctx.ct, ctx.hz
        body = body_links(ctx)
        jl = HY.joint_limit_excess(log)
        a = jl["max_excess_rad"] <= joint_excess
        ents = [e for o in objects for e in obj_entities(ctx, o)] + list(furniture if furniture is not None
                                                                         else support_entities(ctx))
        pen = HY.max_depth(ct, body, ents)
        b = pen["depth"] <= pen_m
        sp = HY.self_penetration(ct, log)
        c = sp["depth"] <= self_pen_m
        vl, _ = HY.max_speed(link_pose(ctx, hand("L").palm)[0], hz)
        vr, _ = HY.max_speed(link_pose(ctx, hand("R").palm)[0], hz)
        vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
        d = max(vl, vr) <= wrist_v and vp <= pelvis_v
        ld = None
        if reach is not None:
            fa, fb = _segment(ctx, reach[0], (reach[1], reach[2]))
            ld = ldlj(ctx, reach[0], fa, fb)
        e = ld is not None and np.isfinite(ld) and ld >= ldlj_min
        checks = {"joint limits": a, "penetration": b, "self-penetration": c, "speed caps": d, "smoothness": e}
        if reach is None:
            checks.pop("smoothness")
        fails = [k for k, v in checks.items() if not v]
        detail = {"joint limits": f"{np.degrees(jl['max_excess_rad']):.1f} deg over at {jl['joint']}",
                  "penetration": f"{pen['depth'] * 1000:.1f} mm ({pen['pair']})",
                  "self-penetration": f"{sp['depth'] * 1000:.1f} mm ({sp['pair']})",
                  "speed caps": f"wrist {max(vl, vr):.2f} m/s, pelvis {vp:.2f} m/s",
                  "smoothness": f"LDLJ {ld:.1f} (min {ldlj_min})" if ld is not None else "no reach detected"}
        n = len(checks)
        note = f"{sum(checks.values())}/{n} plausibility checks pass" + \
            ("; failing: " + "; ".join(f"{k} {detail[k]}" for k in fails) + "." if fails else ".")
        return ItemResult(sum(checks.values()) / n, {"checks": checks, "joint_limit": jl, "penetration": pen,
                                                     "self_penetration": sp, "ldlj": ld}, note)
    return check


def check_smoothness(side: str, seg: tuple, full: float = -6.0, zero: float = -12.0, what: str = "the reach"):
    """A separate smoothness item: ramp over LDLJ (higher = smoother) from zero (score 0) to full (score 1) over the
    wrist segment seg = (start, end) (see _segment). Defaults placeholder: -6 / -12 (a single minimum-jerk reach is
    -5.3; drink_water's placeholder limit is -9)."""
    def check(ctx):
        fa, fb = _segment(ctx, side, seg)
        ld = ldlj(ctx, side, fa, fb)
        if ld is None or not np.isfinite(ld):
            return ItemResult(0.0, {"ldlj": None}, f"No {what} to judge for smoothness.")
        s = float(np.clip((ld - zero) / (full - zero), 0, 1))
        return ItemResult(s, {"ldlj": ld}, f"{what.capitalize()}: LDLJ {ld:.1f} (full credit >= {full}, 0 at {zero}; "
                                           f"a single minimum-jerk reach is -5.3).")
    return check


def joint_margin(ctx, joints: Sequence[str] | None = None) -> dict:
    """Smallest distance (rad) of any (or the listed) limited hinge from its range ends over the log (< 0 = beyond)."""
    q = np.asarray(ctx.log.arrays["qpos"], np.float64)
    rng = np.asarray(ctx.log.meta.get("joint_ranges") or [], np.float64).reshape(-1, 2)[: q.shape[1]]
    names = list(ctx.log.meta.get("joint_names") or [])
    lim = rng[:, 1] > rng[:, 0]
    if joints is not None:
        sel = np.array([n in set(joints) for n in names[: q.shape[1]]])
        lim &= sel
    if not lim.any():
        return {"min_margin_rad": np.inf, "joint": None, "frame": None}
    m = np.minimum(q - rng[:, 0], rng[:, 1] - q)
    m = np.where(lim[None, :], m, np.inf)
    f, j = np.unravel_index(int(np.argmin(m)), m.shape)
    return {"min_margin_rad": float(m[f, j]), "joint": names[j] if j < len(names) else int(j), "frame": int(f)}


def check_joint_margin(full_deg: float = 5.0, zero_deg: float = 0.0, joints: Sequence[str] | None = None):
    """Comfortable joint use: ramp over the smallest joint margin from zero_deg (score 0) up to full_deg (score 1)
    (chosen 5 / 0 deg). joints: restrict to these joint names (e.g. the acting arm)."""
    def check(ctx):
        r = joint_margin(ctx, joints)
        m = np.degrees(r["min_margin_rad"])
        s = float(np.clip((m - zero_deg) / max(full_deg - zero_deg, 1e-9), 0, 1)) if np.isfinite(m) else 1.0
        return ItemResult(s, r, f"Smallest joint margin {m:.1f} deg at {r['joint']} (full credit >= {full_deg} deg, "
                                f"0 at {zero_deg} deg).")
    return check


def grip_load(ctx, side: str, obj: str, mass: float | None = None, dz: float = LIFT_M) -> dict:
    """Grip / load while the hand alone holds the object up: the SUM of the normal forces of all hand-object contacts
    divided by the load m |a - g| (a = the object's acceleration from its logged track), median over those frames
    (the grasp harness's grip-load v2 'dyn_median', hoigenbench/grasp/metrics.py: the sum over palm + thumb + fingers; the static
    hold is the special case a = 0). mass defaults to constants objects[obj].mass."""
    m = float(mass if mass is not None else obj_const(ctx, obj)["mass"])
    sel = held_lifted(ctx, side, obj, dz).holds
    if not sel.any():
        return {"ratio": None, "n_frames": 0, "mass_kg": m}
    p, _ = obj_pose(ctx, obj)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -G]), axis=-1)
    F = force(ctx, hand(side).links, obj_entities(ctx, obj))
    r = F[sel] / np.maximum(load[sel], 1e-6)
    return {"ratio": float(np.median(r)), "p95": float(np.percentile(r, 95)), "n_frames": int(sel.sum()), "mass_kg": m}


def check_grip_band(side: str, obj: str, band_: tuple[float, float, float, float], mass: float | None = None):
    """Grip in the human range: band(grip/load; lo0, lo1, hi1, hi0) (trapezoid; the band must be sourced by the task:
    hoigenbench/grasp/metrics.py gives the definition and the derived bands). 0 if the object is never held up."""
    def check(ctx):
        g = grip_load(ctx, side, obj, mass)
        if g["ratio"] is None:
            return ItemResult(0.0, g, "The hand never held the object up alone: grip / load not measured.")
        s = band(g["ratio"], *band_)
        return ItemResult(s, g, f"Grip / load {g['ratio']:.1f} (sum of hand normal forces / m|a - g|, median over "
                                f"{g['n_frames']} held frames; full credit {band_[1]:g}-{band_[2]:g}, 0 below "
                                f"{band_[0]:g} or above {band_[3]:g}).")
    return check


def check_count(count_fn: Callable[[Any], int], full: int = 1, half: int = 2, what: str = "presses"):
    """A count the text fixes ("once"): full credit at `full`, half at `half`, else 0 (tv_remote C3)."""
    def check(ctx):
        n = int(count_fn(ctx))
        s = 1.0 if n == full else (0.5 if n == half else 0.0)
        return ItemResult(s, {"n": n}, f"{n} {what} (full credit {full}, half {half}).")
    return check


def check_end_state(checks: dict[str, Callable[[Any, int], bool]], frame: int = -1):
    """End state (tv_remote X6): equal-weight boolean checks fn(ctx, f) at the last frame (or `frame`)."""
    def check(ctx):
        f = ctx.T - 1 if frame < 0 else frame
        res = {k: bool(fn(ctx, f)) for k, fn in checks.items()}
        fails = [k for k, v in res.items() if not v]
        return ItemResult(sum(res.values()) / max(len(res), 1), {"checks": res},
                          f"{sum(res.values())}/{len(res)} end-state checks pass" +
                          (f"; failing: {', '.join(fails)}." if fails else "."))
    return check


# =====================================================================================================================
# whole-body / standing: the standing body's logged balance state (hoigenbench/sim/stance.py obs extra)
# =====================================================================================================================
LOST_NAMES = ("", "step_forward", "step_back", "step_side", "foot_lifted", "fell")   # stance.Balance.LOST_NAMES


def stance(ctx) -> dict:
    """The standing body's balance per frame: margin (m inside the functional base of support, < 0 outside; NaN if not
    logged), lost (0 standing, else an index into LOST_NAMES), loads (T, 2) vertical foot loads R, L (N)."""
    def build():
        T = ctx.T
        m = extra(ctx, "stance_margin")
        lo = extra(ctx, "stance_lost")
        ld = ctx.log.arrays.get("extra/stance_loads")
        loads = np.asarray(ld, np.float64).reshape(T, -1)[:, :2] if ld is not None else np.full((T, 2), np.nan)
        return {"margin": m if m is not None else np.full(T, np.nan),
                "lost": (lo if lo is not None else np.zeros(T)).astype(int), "loads": loads,
                "logged": m is not None}
    return ctx.memo("K.stance", build)


def check_stance(min_margin_full: float = 0.03, min_margin_zero: float = 0.0):
    """The person keeps a stable stance: 0 if the stance is ever lost (a step or a fall: stance.py), else
    ramp over the smallest functional-base margin from min_margin_zero (score 0) to min_margin_full (score 1) (chosen
    3 cm / 0). Use with multiplier="progress" (doing nothing keeps the stance)."""
    def check(ctx):
        st = stance(ctx)
        if not st["logged"]:
            return ItemResult(0.0, {}, "No stance state in the log (not a standing-body task?).")
        lost = st["lost"]
        if lost.any():
            f = int(np.flatnonzero(lost)[0])
            return ItemResult(0.0, {"lost_frame": f, "kind": LOST_NAMES[int(lost[f])]},
                              f"Stance lost at {ctx.fmt_t(f)} ({LOST_NAMES[int(lost[f])].replace('_', ' ')}).")
        mm = float(np.nanmin(st["margin"])) if np.isfinite(st["margin"]).any() else float("nan")
        s = float(np.clip((mm - min_margin_zero) / max(min_margin_full - min_margin_zero, 1e-9), 0, 1)) \
            if np.isfinite(mm) else 0.0
        return ItemResult(s, {"min_margin_m": mm}, f"Stance kept; smallest margin inside the base of support "
                                                   f"{mm * 100:.1f} cm (full credit >= {min_margin_full * 100:.0f} cm).")
    return check


def peak_body_force(ctx, ents, links: Sequence[str] | None = None) -> dict:
    """Peak summed normal force between body links (default all) and entity set `ents` (furniture, a door), with the
    frame and the link that carried most of it."""
    links = list(links) if links is not None else body_links(ctx)
    F = force(ctx, links, ents)
    if not F.size or F.max() <= 0:
        return {"peak_N": 0.0, "frame": None, "link": None}
    f = int(np.argmax(F))
    per = {l: float(force(ctx, l, ents)[f]) for l in links}
    return {"peak_N": float(F[f]), "frame": f, "link": max(per, key=per.get)}


SETTLE_XY_M = 0.01           # chosen (as tv_remote CHOICE TV-2): touchdown frames within 1 cm of the set-down spot


def carry_touch_frac(ctx, obj: str, a, b, supports: Sequence[str] | None = None,
                     settle_xy: float = SETTLE_XY_M) -> float | None:
    """Fraction of the frames in the open window (a, b) on which the object touches a support (default: furniture +
    floor), NOT counting its final touchdown: the trailing touch run that reaches b, on frames where the object is
    within settle_xy of its position at b (a set-down touches before it is still, and "placed" events wait for
    stillness; a drag along the support up to the set-down still counts). b must be detected (an event id or a frame);
    if it is not, nothing is excluded. None if the window is empty. (As decided for tv_remote.)"""
    sl = ctx.window(a, b, a_open=True, b_open=True)
    if sl is None:
        return None
    sup = list(supports) if supports is not None else support_entities(ctx)
    touch = touching(ctx, obj_entities(ctx, obj), sup, threshold=OBJ_TOUCH_N)[sl].copy()
    fb = ctx.event(b) if isinstance(b, str) else b
    if fb is not None and touch.size and touch[-1]:
        s0, _ = B.runs(touch)
        p, _ = obj_pose(ctx, obj)
        idx = np.arange(sl.start, sl.stop)
        near = np.linalg.norm(p[idx, :2] - p[fb, :2], axis=-1) <= settle_xy
        touch &= ~((np.arange(touch.size) >= s0[-1]) & near)
    return B.frac(touch)
