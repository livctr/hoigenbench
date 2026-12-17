#!/usr/bin/env python
"""Time-resolved hand-object contacts of a run (sim_runs/<name>/), measured from its log: raw sensor facts.

    python tools/contacts.py sim_runs/t1 --at 6.3,7.0               # who touches each object at those instants
    python tools/contacts.py sim_runs/t1 --at 6.3 --window 0.3      # averaged over 0.3 s around the instant
    python tools/contacts.py sim_runs/t1 --from 5 --to 9            # which hand parts touch each object together
    python tools/contacts.py sim_runs/t1 --from 5 --to 9 --object bottle --side left
    python tools/contacts.py sim_runs/t1 --at 6.3,12 --images       # + close-ups of both hands at those instants

--at: for each instant, each object (bottle, cap, cup; not the water), each hand: the links pressing on it with their
mean force, where on the object they press (height above the object's base along its axis, distance from the axis,
angle around the axis),
the share of the window's frames they touched, and the hand parts not touching it; then each object's other
contacts (e.g. the table) and each hand's contacts with anything that is not an object (itself, the other hand, the
table, the body).
--from/--to: frame by frame, the set of hand parts (palm, thumb, index, middle, ring, little) touching each object;
the most common sets with their share of frames, and each part's share.
--images: renders the virtual cameras hand_left and hand_right (close-ups that follow each hand) at the --at instants
from the logged state into sim_runs/<name>/closeups_<times>.jpg (open it with Read). No re-simulation.

A link touches when its contact force exceeds 0.5 N (the summary's threshold); a part touches when any of its links
does. Fingertip and palm pads count as the link they sit on. The cap entity covers the cap while threaded too; while
the thread is engaged, the bottle-cap "contact" is the thread constraint's force (marked "thread").
Importable: snapshot_text(log, times, window), cocontact_text(log, t0, t1, obj, side), render_closeups(...).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parent.parent
if (WS / "lib").is_dir():
    sys.path.insert(0, str(WS / "lib"))
os.environ.setdefault("MUJOCO_GL", "egl")

TOUCH_N = 0.5
PARTS = ("palm", "thumb", "index", "middle", "ring", "little")
SIDES = ("left", "right")
_FINGER = {"Thumb": "thumb", "Index": "index", "Middle": "middle", "Ring": "ring", "Pinky": "little"}
ANGLE_NOTE = ("angle = around the object's axis, 0 deg = the subject's right (+x), 90 = away from the subject (+y), "
              "180 = left, 270 = toward the subject (world directions projected onto the plane across the axis)")


# ---- names ----------------------------------------------------------------------------------------------------
def hand_part(entity: str) -> tuple[str, str] | None:
    """'LeftHandThumb2' -> ('left', 'thumb'); 'RightHand' -> ('right', 'palm'); None for anything else."""
    for side in ("Left", "Right"):
        pre = side + "Hand"
        if entity.startswith(pre):
            rest = entity[len(pre):]
            for k, part in _FINGER.items():
                if rest.startswith(k):
                    return side.lower(), part
            return side.lower(), "palm"
    return None


def link_label(entity: str) -> str:
    """'LeftHandThumb3' -> 'Thumb3', 'LeftHand' -> 'palm'; other entities unchanged ('LeftForeArm' -> 'L.ForeArm')."""
    for side, s in (("Left", "L."), ("Right", "R.")):
        if entity.startswith(side + "Hand"):
            return entity[len(side) + 4:] or "palm"
        if entity.startswith(side):
            return s + entity[len(side):]
    return entity


def object_entities(log) -> list[tuple[str, str]]:
    """[(object name, entity name)] for the logged objects, without the particle aggregate (water)."""
    ents = set(log.meta.get("entity_names") or [])
    objs = log.constants.get("objects") or {}
    if isinstance(objs, str):
        import ast
        objs = ast.literal_eval(objs)
    out = []
    for name in log.meta.get("object_names") or []:
        ent = (objs.get(name) or {}).get("entity", name)
        if ent in ents and ent != log.meta.get("particle_entity"):
            out.append((name, ent))
    return out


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


def height_angle(points: np.ndarray, pos: np.ndarray, quat: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Height (m) along the object's local +z above its frame origin, distance (m) from that axis, and the angle (deg,
    [0, 360)) around it measured from world +x projected across the axis, toward world +y (from +y when the axis is
    near +-x)."""
    R = quat_to_mat(quat)                                   # (K, 3, 3)
    d = np.asarray(points, np.float64) - np.asarray(pos, np.float64)
    u = R[..., :, 2]
    h = np.einsum("ki,ki->k", d, u)
    ex, ey = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    near_x = np.abs(u[:, 0]) > 0.95
    e0 = ex - u * u[:, :1]
    e90 = np.cross(u, e0)
    if near_x.any():                                        # axis ~ +-x: build the frame from +y instead
        e90y = ey - u * u[:, 1:2]
        e0[near_x] = np.cross(e90y[near_x], u[near_x])
        e90[near_x] = e90y[near_x]
    e0 /= np.linalg.norm(e0, axis=1, keepdims=True)
    e90 /= np.linalg.norm(e90, axis=1, keepdims=True)
    ang = np.degrees(np.arctan2(np.einsum("ki,ki->k", d, e90), np.einsum("ki,ki->k", d, e0))) % 360.0
    r = np.linalg.norm(d - u * h[:, None], axis=1)
    return h, r, ang


def circ_mean_deg(a: np.ndarray, w: np.ndarray | None = None) -> float:
    r = np.radians(a)
    w = np.ones_like(r) if w is None else w
    return float(np.degrees(np.arctan2((w * np.sin(r)).sum(), (w * np.cos(r)).sum())) % 360.0)


# ---- the contact index ------------------------------------------------------------------------------------------
class Contacts:
    """Contact records of a log, split into hand-object, object-other and hand-other records (cached on the log)."""

    def __init__(self, log):
        self.log = log
        names = list(log.meta["entity_names"])
        self.names = names
        self.t = np.asarray(log.arrays["t"], np.float64)
        fr = log.arrays["contact_frame"].astype(np.int64)
        a = log.arrays["contact_a"].astype(np.int64)
        b = log.arrays["contact_b"].astype(np.int64)
        f = log.arrays["contact_force"].astype(np.float64)
        pt = log.arrays["contact_point"].astype(np.float64) if "contact_point" in log.arrays \
            else np.full((len(fr), 3), np.nan)
        self.objs = object_entities(log)
        obj_ent = {e: i for i, (_, e) in enumerate(self.objs)}
        oi = {n: i for i, n in enumerate(log.meta.get("object_names") or [])}
        part = [hand_part(n) for n in names]
        is_obj = np.array([n in obj_ent for n in names] + [False])
        is_hand = np.array([p is not None for p in part] + [False])
        water = log.meta.get("particle_entity")
        is_water = np.array([n == water for n in names] + [False])
        self.part = part
        # hand <-> object: (frame, hand entity, object slot, force, point)
        ho = (is_hand[a] & is_obj[b]) | (is_hand[b] & is_obj[a])
        hand_e = np.where(is_hand[a], a, b)[ho]
        obj_e = np.where(is_hand[a], b, a)[ho]
        self.ho = {"frame": fr[ho], "hand": hand_e, "obj": np.array([obj_ent[names[e]] for e in obj_e], np.int64),
                   "force": f[ho], "point": pt[ho]}
        self.obj_pose_idx = [oi.get(n, -1) for n, _ in self.objs]
        # object <-> anything that is not a hand or water (table, other objects, floor, the body)
        oo = (is_obj[a] | is_obj[b]) & ~ho & ~is_water[a] & ~is_water[b]
        self.oo = {"frame": fr[oo], "a": a[oo], "b": b[oo], "force": f[oo]}
        # hand <-> anything that is not an object or water (the same hand, the other hand, the table, the body)
        hx = (is_hand[a] | is_hand[b]) & ~ho & ~is_water[a] & ~is_water[b]
        self.hx = {"frame": fr[hx], "a": a[hx], "b": b[hx], "force": f[hx]}
        # threaded objects (a cap on its parent): {frozenset of the two entities: (T,) engaged}
        self.thread: dict[frozenset, np.ndarray] = {}
        objs = log.constants.get("objects") or {}
        if isinstance(objs, str):
            import ast
            objs = ast.literal_eval(objs)
        ent_of = dict(self.objs)
        for name, ent in self.objs:
            parent = (objs.get(name) or {}).get("parent")
            key = f"extra/{name}_thread_engaged"
            if parent in ent_of and key in log.arrays:
                self.thread[frozenset((ent, ent_of[parent]))] = np.asarray(log.arrays[key]).astype(bool)

    @classmethod
    def of(cls, log) -> "Contacts":
        c = getattr(log, "_hgb_contacts", None)
        if c is None:
            c = cls(log)
            try:
                log._hgb_contacts = c
            except Exception:
                pass
        return c

    def frames(self, t0: float, t1: float) -> tuple[int, int]:
        """[k0, k1) frames with t0 <= t <= t1 (at least the frame nearest t0)."""
        k0 = int(np.searchsorted(self.t, t0 - 1e-9, side="left"))
        k1 = int(np.searchsorted(self.t, t1 + 1e-9, side="right"))
        if k1 <= k0:
            k0 = int(np.clip(np.argmin(np.abs(self.t - t0)), 0, len(self.t) - 1))
            k1 = k0 + 1
        return max(0, min(k0, len(self.t) - 1)), max(1, min(k1, len(self.t)))

    def object_slot(self, obj: str) -> int:
        for i, (n, e) in enumerate(self.objs):
            if obj in (n, e):
                return i
        raise KeyError(f"no object {obj!r}; objects: {[n for n, _ in self.objs]}")

    def part_masks(self, k0: int, k1: int, slot: int, side: str) -> dict[str, np.ndarray]:
        """{part: (k1-k0,) bool}: the part presses on the object (> TOUCH_N) in each frame."""
        H = self.ho
        m = (H["frame"] >= k0) & (H["frame"] < k1) & (H["obj"] == slot) & (H["force"] > TOUCH_N)
        out = {p: np.zeros(k1 - k0, bool) for p in PARTS}
        for k, e in zip(H["frame"][m], H["hand"][m]):
            s, p = self.part[e]
            if s == side:
                out[p][k - k0] = True
        return out


# ---- --at: snapshots ------------------------------------------------------------------------------------------
def _fmt_pairs(items: list[tuple[str, float, int]], n: int) -> str:
    return "; ".join(f"{lab} {f:.1f} N ({c}/{n} fr)" for lab, f, c in items)


def snapshot_text(log, times, window: float = 0.1) -> str:
    """Who touches each object around each instant (mean over `window` s centred on it). See the module doc."""
    C = Contacts.of(log)
    if not C.objs:
        return "no objects in this log"
    L = [f"Contacts per instant (mean over {window:g} s around it; a link touches when it presses > {TOUCH_N} N; "
         f"h = height above the object's base along its axis, r = distance from the axis; {ANGLE_NOTE}):"]
    objs = log.constants.get("objects") or {}
    for t in times:
        k0, k1 = C.frames(float(t) - window / 2, float(t) + window / 2)
        n = k1 - k0
        L.append(f"t = {float(t):.2f} s (frames {k0}-{k1 - 1}, t {C.t[k0]:.2f}-{C.t[k1 - 1]:.2f} s)")
        if float(t) > C.t[-1] + 1e-6:
            L.append(f"  (past the log's end at {C.t[-1]:.2f} s: the last frames)")
        H = C.ho
        inwin = (H["frame"] >= k0) & (H["frame"] < k1) & (H["force"] > TOUCH_N)
        for slot, (oname, ent) in enumerate(C.objs):
            L.append(f"  {oname}:")
            pi = C.obj_pose_idx[slot]
            m = inwin & (H["obj"] == slot)
            for side in SIDES:
                rows = []
                touched = set()
                es = [e for e in np.unique(H["hand"][m]) if C.part[e][0] == side]
                for e in sorted(es, key=lambda e: (PARTS.index(C.part[e][1]), C.names[e])):
                    me = m & (H["hand"] == e)
                    fr, f, p = H["frame"][me], H["force"][me], H["point"][me]
                    touched.add(C.part[e][1])
                    loc = ""
                    if pi >= 0 and np.isfinite(p).all():
                        h, r, ang = height_angle(p, log.arrays["obj_pos"][fr, pi], log.arrays["obj_quat"][fr, pi])
                        loc = (f", h {100 * np.average(h, weights=f):.1f} cm, r {100 * np.average(r, weights=f):.1f} cm"
                               f", {circ_mean_deg(ang, f):.0f} deg")
                    rows.append(f"{link_label(C.names[e])} {f.mean():.1f} N{loc} ({len(np.unique(fr))}/{n} fr)")
                if rows:
                    missing = [p for p in PARTS if p not in touched]
                    L.append(f"    {side} hand: " + " | ".join(rows))
                    L.append(f"      not touching: {', '.join(missing) if missing else '-'}")
                else:
                    L.append(f"    {side} hand: no contact")
            # the object's other contacts (support, other objects, the body)
            O = C.oo
            mo = (O["frame"] >= k0) & (O["frame"] < k1) & (O["force"] > TOUCH_N) & \
                 ((O["a"] == C.names.index(ent)) | (O["b"] == C.names.index(ent)))
            other = []
            for e in np.unique(np.where(O["a"][mo] == C.names.index(ent), O["b"][mo], O["a"][mo])):
                me = mo & ((O["a"] == e) | (O["b"] == e))
                lab = link_label(C.names[e])
                eng = C.thread.get(frozenset((ent, C.names[e])))
                if eng is not None and eng[k0:k1].any():
                    lab += " (thread engaged: constraint force)"
                other.append((lab, float(O["force"][me].mean()), len(np.unique(O["frame"][me]))))
            other.sort(key=lambda x: -x[1])
            L.append(f"    other contacts: {_fmt_pairs(other, n) if other else 'none'}")
        # each hand's contacts with non-objects (itself, the other hand, the table, the body)
        X = C.hx
        mx = (X["frame"] >= k0) & (X["frame"] < k1) & (X["force"] > TOUCH_N)
        for side in SIDES:
            items: dict[tuple[str, str], list] = {}
            for fr, a, b, f in zip(X["frame"][mx], X["a"][mx], X["b"][mx], X["force"][mx]):
                pa, pb = C.part[a], C.part[b]
                if not ((pa and pa[0] == side) or (pb and pb[0] == side)):
                    continue
                if not (pa and pa[0] == side):
                    a, b = b, a
                key = (link_label(C.names[a]), short_other(C.names[b], side))
                items.setdefault(key, [[], set()])
                items[key][0].append(f)
                items[key][1].add(fr)
            rows = sorted(((f"{x}-{y}", float(np.mean(v[0])), len(v[1])) for (x, y), v in items.items()),
                          key=lambda r: -r[1])
            if rows:
                L.append(f"  {side} hand, non-object contacts: {_fmt_pairs(rows[:8], n)}"
                         + (f" (+{len(rows) - 8} more)" if len(rows) > 8 else ""))
    return "\n".join(L)


def short_other(entity: str, side: str) -> str:
    """Partner label from one hand's point of view: its own links unprefixed, the other hand's 'R.Index2'."""
    p = hand_part(entity)
    if p and p[0] == side:
        return link_label(entity)
    if p:
        return ("L." if p[0] == "left" else "R.") + link_label(entity)
    return link_label(entity)


# ---- --from/--to: co-contact table --------------------------------------------------------------------------------
def pct(x: float) -> str:
    """A share as a percentage; '<1%' for small non-zero shares."""
    return "<1%" if 0 < x < 0.005 else f"{x:.0%}"


def cocontact_text(log, t0: float, t1: float, obj: str | None = None, side: str | None = None, top: int = 6) -> str:
    """Frame by frame, the set of hand parts touching each object between t0 and t1. See the module doc."""
    C = Contacts.of(log)
    k0, k1 = C.frames(t0, t1)
    n = k1 - k0
    slots = [C.object_slot(obj)] if obj else range(len(C.objs))
    sides = [side.lower()] if side else list(SIDES)
    L = [f"Hand parts touching each object together, {C.t[k0]:.2f}-{C.t[k1 - 1]:.2f} s ({n} frames; a part touches "
         f"when any of its links presses > {TOUCH_N} N):"]
    for slot in slots:
        for sd in sides:
            masks = C.part_masks(k0, k1, slot, sd)
            anyc = np.zeros(n, bool)
            for v in masks.values():
                anyc |= v
            if not anyc.any() and not (obj and side):
                continue
            sets = Counter("+".join(p for p in PARTS if masks[p][j]) or "none" for j in range(n))
            L.append(f"  {C.objs[slot][0]}, {sd} hand (touching in {pct(anyc.mean())} of frames):")
            common = sets.most_common(top)
            rest = n - sum(c for _, c in common)
            L.append("    sets: " + " | ".join(f"{s} {pct(c / n)}" for s, c in common)
                     + (f" | {len(sets) - len(common)} other sets {pct(rest / n)}" if rest else ""))
            L.append("    each part: " + " | ".join(f"{p} {pct(masks[p].mean())}" for p in PARTS))
    if len(L) == 1:
        L.append("  no hand-object contact in this window")
    return "\n".join(L)


# ---- --images: close-ups from the logged state ------------------------------------------------------------------
def state_from_log(model, data, log, k: int) -> None:
    """Set `data` to frame k of the log (body joints, pelvis, objects, particles, thread) and run mj_forward.
    Joints the log does not record (pads) keep the model's 'init' keyframe values."""
    import mujoco
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    A, M = log.arrays, log.meta
    adr = lambda name: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
    jid = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    for i, name in enumerate(M["joint_names"]):
        if jid(name) >= 0:
            data.qpos[adr(name)] = A["qpos"][k, i]
    if jid("Hips") >= 0 and model.jnt_type[jid("Hips")] == mujoco.mjtJoint.mjJNT_FREE:
        a = adr("Hips")
        data.qpos[a:a + 3], data.qpos[a + 3:a + 7] = A["root_pos"][k], A["root_quat"][k]
    for i, name in enumerate(M.get("object_names") or []):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            continue
        j = model.body_jntadr[b]
        if j >= 0 and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = model.jnt_qposadr[j]
            data.qpos[a:a + 3], data.qpos[a + 3:a + 7] = A["obj_pos"][k, i], A["obj_quat"][k, i]
    pe = M.get("particle_entity")
    if pe and "particles" in A:
        P = A["particles"][k]
        for i in range(len(P)):
            j = jid(f"{pe}_p{i:03d}")
            if j < 0:
                break
            a = model.jnt_qposadr[j]
            data.qpos[a:a + 3] = P[i]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def render_closeups(run_dir: str | Path, log, times, cams=("hand_left", "hand_right"), size=(480, 360),
                    out: str | Path | None = None) -> Path:
    """A labelled JPEG strip of `cams` (virtual hand cameras or scene cameras) at `times`, rendered from the
    logged state with the run's scene.xml. Returns its path (default run_dir/closeups_<times>.jpg)."""
    import mujoco
    from PIL import Image
    from hoigenbench.report.render import Renderer, keyframe_strip
    run_dir = Path(run_dir)
    model = mujoco.MjModel.from_xml_path(str(run_dir / "scene.xml"))
    data = mujoco.MjData(model)
    C = Contacts.of(log)
    imgs, labels = [], []
    with Renderer(model, size[0], size[1]) as r:
        for t in times:
            k = int(np.clip(np.argmin(np.abs(C.t - float(t))), 0, len(C.t) - 1))
            state_from_log(model, data, log, k)
            for cam in cams:
                imgs.append(r.render(data, cam))
                labels.append(f"t = {C.t[k]:.2f} s  {cam}")
    strip = keyframe_strip(imgs, labels, ncols=len(cams), max_width=len(cams) * size[0] + 12)
    tag = "_".join(f"{float(t):g}" for t in times)[:60]
    path = Path(out) if out else run_dir / f"closeups_{tag}.jpg"
    Image.fromarray(strip).convert("RGB").save(path, "JPEG", quality=80)
    return path


# ---- cli --------------------------------------------------------------------------------------------------------
def load_log(run: Path):
    """(run dir, Log) for a run dir or its log.npz; a relative path missing from the cwd is tried under the workspace."""
    from hoigenbench.log import Log
    run = run.parent if run.suffix == ".npz" else run
    if not run.is_absolute() and not run.exists() and (WS / run).exists():
        run = WS / run
    return run, Log.load(run)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a run directory (sim_runs/<name>) or its log.npz")
    ap.add_argument("--at", default="", help="comma-separated instants (s): contact snapshots")
    ap.add_argument("--window", type=float, default=0.1, help="snapshot window (s) centred on each instant")
    ap.add_argument("--from", dest="t0", type=float, default=None, help="co-contact table start (s)")
    ap.add_argument("--to", dest="t1", type=float, default=None, help="co-contact table end (s)")
    ap.add_argument("--object", default=None, help="co-contact table: one object (bottle, cap, cup)")
    ap.add_argument("--side", default=None, choices=SIDES, help="co-contact table: one hand")
    ap.add_argument("--images", action="store_true", help="render hand close-ups at the --at instants")
    ap.add_argument("--cams", default="hand_left,hand_right", help="cameras for --images (virtual or scene cameras)")
    a = ap.parse_args(argv)
    times = [float(x) for x in a.at.split(",") if x.strip()]
    if not times and a.t0 is None and a.t1 is None:
        ap.error("give --at and/or --from/--to")
    try:
        run, log = load_log(Path(a.run))
    except FileNotFoundError as e:
        print(f"no log at {a.run}: {e}")
        return 2
    out = []
    if times:
        out.append(snapshot_text(log, times, a.window))
    if a.t0 is not None or a.t1 is not None:
        t0 = 0.0 if a.t0 is None else a.t0
        t1 = float(log.arrays["t"][-1]) if a.t1 is None else a.t1
        try:
            out.append(cocontact_text(log, t0, t1, a.object, a.side))
        except KeyError as e:
            print(e.args[0])
            return 2
    print("\n\n".join(out))
    if a.images:
        if not times:
            print("--images needs --at")
            return 2
        cams = [c.strip() for c in a.cams.split(",") if c.strip()]
        p = render_closeups(run, log, times, cams)
        try:
            p = p.relative_to(WS)
        except ValueError:
            pass
        print(f"close-ups: {p}  (open with Read)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
