"""Assisted manipulation: a development / analysis mode, never the official run.

The body still has to reach the objects and form a grasp with its own fingers. Once it holds one, the assist makes
the grasp perfect:
- a held bottle is welded to the holding hand at the hand->object pose captured at the moment of grasping
  (a weld between the hand's palm body and the object: the grip forces stay inside hand + object and the arm carries
  the object's weight, as a real arm does; a world-anchored holder pushed the hand around, 2-15 cm);
- a free cap is carried by the pinch itself (3 g: any constraint on it destabilised the solver);
- a held cap on the thread turns with the hand: a speed-controlled torque makes the cap's twist rate about the bottle
  axis follow the hand's (the forearm's rotation unscrews / screws it);
- a held free cap brought close to the neck is guided onto the thread start, then turned the same way.
Grasps are judged per tick from the Env's contact summary (hand link -> object force >= 0.5 N, the rubric's
threshold): `cyl` = palm + thumb + >= 2 long fingers; `pinch` = thumb tip + index or middle tip. These are looser than
the rubric's grasp predicates on purpose: the assist enables manipulation, the rubric still judges the grasp. Once
held, the object is kept while the hand still closes on it (thumb + any long finger, >= 0.2 N; the palm force of a
power grasp flickers at large tilts) and let go after 6 ticks without that: the hand opened.

Enabled by the task override `{"assist": true}` (or a dict of ASSIST_DEFAULTS keys). Logged per frame as
extra/assist_<object> (0 = not held, 1 = left hand, 2 = right hand; cap: + 10 * mode) and in the log meta.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import mujoco
import numpy as np

from .objects._geom import quat_conj, quat_mul, quat_to_mat, twist_angle_z
from .objects.base import Hook

# holder body, held object, weld solref (shared with the object-level oracle, so snapshots interchange)
HOLDERS = {"bottle": ("assist_bottle", "0.01 1"), "cap": ("assist_cap", "0.02 1")}
# hand -> object welds: compliant enough that the weld and the palm contact cannot ring against each other (at
# solref 0.01 / solimp 0.999 the left palm-bottle contact pumped 0 <-> 1000+ N after the step change in load at
# cap-off, shaking water out through the wall; integration lead_w21). Static sag of a held bottle < 1 mm.
HAND_WELD_SOLREF = "0.02 1"
HAND_WELD_SOLIMP = "0.95 0.99 0.001"
ASSIST_DEFAULTS = {
    "touch_N": 0.5,              # hand link -> object force that counts as touching (the rubric's hand threshold)
    "keep_N": 0.2,               # once held: kept while thumb + any long finger touch at >= this
    "cyl_fingers": 2,            # long fingers needed with palm + thumb
    "on_ticks": 3,               # grasp condition true this many ticks in a row -> held
    "off_ticks": 6,              # false this many ticks in a row -> released (0.1 s)
    "tau_max": 0.4,              # N m, cap assist torque limit
    "turn_k_angle": 0.3,         # N m / rad: thread mode also tracks the hand's twist ANGLE since the take (a held
                                 # grip does not slip; the rate-only loop let the cap lag ~15 % behind the hand)
    "turn_slip_max": 0.5,        # rad, clamp on the tracked angle error (no wind-up)
    "turn_track": "hand",        # "tips": thread mode tracks the mean twist of the thumb / index / middle distal links
                                 # (hand twist + in-hand roll of the pads, grasps.tripod_roll) instead of the hand body
    "capture_radius": 0.012,     # m, free cap axis offset from the neck axis that triggers guiding it onto the thread
    "capture_dh": 0.015,         # m, |h - h_free| window for that
    "capture_tilt_deg": 25.0,
    "guide_s": 0.25,             # s, guiding the cap onto the thread start
    "liftoff_dh": 0.018,         # m above h_free: a freed cap is slid along the neck axis until clear of the lip
    "liftoff_rate": 0.02,        # m/s: ... and at least this fast after liftoff_grace s, even if the hand stalls; the
    "liftoff_ratchet": True,
    "liftoff_grace": 0.3,        # slide height never goes back down (a stalled lift-off, then the carry's descent pulled
                                 # the cap back onto the lip while the fingers dragged it sideways: 597 N, the bottle
                                 # knocked out of the left hand; fork B, grasps/B/thumb w_n5_full)
    "rearm_dist": 0.05,          # m: a cap still held re-arms the neck capture only this far from the thread start
    "palm_preload": 0.0,         # m (opt-in; 0 = off): a held bottle's weld target sits this much deeper into the palm
                                 # than where it was caught, so the compliant weld keeps pressing it onto the palm.
                                 # 0.002 kept the palm on 100% of 10.8-40 s in no-water runs (off: 19%), but with water
                                 # the palm was lost by 9 s and E4 failed (fork B, results/assist_dev/grasps/B) -> off
    "bottle_palm_N": 0.0,        # N (opt-in; 0 = off): the bottle is caught only once the palm presses it this hard
                                 # (at 0.5 N the catch froze a hypothenar-edge touch, -0.01 mm; fork B)
    "palm_creep": 0.004,         # m/s: while a held bottle is off the table and does not touch the palm (< 0.2 mm), its
    "palm_creep_max": 0.010,     # weld target creeps toward the palm at this rate, at most this far in total: the catch
    "creep_lifted": True,        # happens on the table, where the closing fingers press the bottle into the table and its
                                 # friction holds it 6-9 mm off the palm (fork A); frozen there, cyl(L, bottle) lost the
                                 # palm on 91% of [E4, E14]. Re-seated after lift-off: 99.6-100% (fork B, grasps/B/lib)
    "bottle_keep_palm": False,   # (opt-in) the held bottle is also kept by palm + (thumb or a finger), not only thumb +
                                 # finger. Did not prevent the w_n5 cap-off drop (all contacts lost at once; fork B)
    "thumb_relief": 0.0,         # m (opt-in; 0 = off): after lift-off, the bottle weld target also moves this far away from
    "thumb_relief_rate": 0.004,  # the thumb contact (perpendicular to the palm normal), at this rate (m/s): the bottle,
                                 # caught where the closing thumb was bent back against it, held the thumb CMC / MCP past
                                 # their limits for the whole hold (fork B, grasps/B/thumb)
}
MODES = {"none": 0, "follow": 1, "thread": 2, "guide": 3, "start": 4, "liftoff": 5}


def add_holders(scene):
    """`scene` with the holders and their (inactive) welds appended: bodies, geoms, joints, actuators and the existing
    equalities keep their ids, so every index in the Scene stays valid. Idempotent."""
    if "assist_bottle" in scene.xml:
        return scene
    bodies = "".join(f'<body name="{h}" mocap="true" pos="0 0 -1"/>' for h, _ in HOLDERS.values())
    welds = "".join(f'<weld name="{h}_weld" body1="{h}" body2="{obj}" relpose="0 0 0 1 0 0 0" solref="{sr}" '
                    f'solimp="0.99 0.999 0.001" active="false"/>' for obj, (h, sr) in HOLDERS.items())
    welds += "".join(f'<weld name="assist_{s}_{obj}" body1="{side}Hand" body2="{obj}" relpose="0 0 0 1 0 0 0" '
                     f'solref="{HAND_WELD_SOLREF}" solimp="{HAND_WELD_SOLIMP}" active="false"/>'
                     for s, side in (("L", "Left"), ("R", "Right")) for obj in HOLDERS)
    xml = scene.xml
    i = xml.rindex("</worldbody>")
    xml = xml[:i] + bodies + xml[i:]
    i = xml.rindex("</equality>")
    xml = xml[:i] + welds + xml[i:]
    model = mujoco.MjModel.from_xml_string(xml)
    m0 = scene.model
    assert (model.ngeom, model.njnt, model.nq, model.nv, model.nu) == (m0.ngeom, m0.njnt, m0.nq, m0.nv, m0.nu)
    assert all(model.body(i).name == m0.body(i).name for i in range(m0.nbody))
    settled = scene.initial_state()                # the holders change nothing physical: reuse the settled state
    return dataclasses.replace(scene, xml=xml, model=model, _settled=settled)


def _pose_mul(p1, q1, p2, q2):
    return p1 + quat_to_mat(q1) @ p2, quat_mul(q1, q2)


def _pose_inv(p, q):
    qi = quat_conj(q)
    return -(quat_to_mat(qi) @ p), qi


@dataclasses.dataclass
class Held:
    owner: str | None = None           # "L" | "R"
    mode: str = "none"
    on: int = 0                        # consecutive ticks the grasp condition held / failed
    off: int = 0
    side_on: str | None = None
    off_p: np.ndarray | None = None    # hand -> object offset (follow mode)
    off_q: np.ndarray | None = None
    guide_t: float = 0.0
    guide_from: tuple | None = None
    yaw: float = 0.0                   # start mode: the cap's commanded yaw on the thread start
    cw: float = 0.0                    # start mode: CW hand twist accumulated (rad)
    slip: float = 0.0                  # thread mode: hand twist minus cap twist since the take (rad)


class Assist(Hook):
    """Grasp bookkeeping per tick (update, from Env.step) and holder / torque control per physics step."""

    def __init__(self, scene, cfg: dict | bool):
        self.cfg = {**ASSIST_DEFAULTS, **(cfg if isinstance(cfg, dict) else {})}
        self.scene = scene
        from ..rubric.anatomy import soma_hand
        from .objects.bottle import ThreadHook
        self.thread = next(h for h in scene.hooks if isinstance(h, ThreadHook))
        ent = {n: i for i, n in enumerate(scene.entities)}
        self.e_obj = {"bottle": ent["bottle"], "cap": ent["cap"]}
        self.hands = {}
        for s in ("L", "R"):
            h = soma_hand(s)
            self.hands[s] = {"palm": ent[h.palm], "body": h.palm,
                             "thumb": [ent[l] for l in h.fingers["thumb"]],
                             "fingers": [[ent[l] for l in h.fingers[f]] for f in ("index", "middle", "ring", "little")],
                             "tips": {f: ent[h.distal(f)] for f in ("thumb", "index", "middle")}}
        C = scene.constants["objects"]["cap"]
        self.h_free, self.h_seat = C["h_free"], C["h_seat"]

    # ---- setup
    def bind(self, m, d) -> None:
        self.m, self.d = m, d
        self.dt = float(m.opt.timestep)
        self.b = {k: m.body(k).id for k in ("bottle", "cap", "cap_engaged")}
        self.b_hand = {s: m.body(self.hands[s]["body"]).id for s in ("L", "R")}
        self.b_tips = {s: [m.body(f'{self.hands[s]["body"]}{n}').id for n in ("Thumb3", "Index4", "Middle4")]
                       for s in ("L", "R")}
        self._tip_az: dict[str, np.ndarray] = {}
        self.b_table = m.body("table").id
        self.thumb_bodies = {s: {i for i in range(m.nbody) if m.body(i).name.startswith(self.hands[s]["body"] + "Thumb")}
                             for s in ("L", "R")}
        # the palm link's bodies: the hand body + its pad bodies (<Hand>_pad_*: thenar, hypothenar, ...)
        self.palm_bodies = {s: {self.b_hand[s]} | {i for i in range(m.nbody)
                                                  if m.body(i).name.startswith(self.hands[s]["body"] + "_pad")}
                            for s in ("L", "R")}
        self.holder = {obj: (m.body(h).mocapid[0], m.equality(f"{h}_weld").id) for obj, (h, _) in HOLDERS.items()}
        self.hand_weld = {(s, obj): m.equality(f"assist_{s}_{obj}").id for s in ("L", "R") for obj in HOLDERS}

    def reset(self, m, d) -> None:
        self.held = {"bottle": Held(), "cap": Held()}
        # the neck capture is armed only once the free cap has been away from the thread start (a cap the thread just
        # let go of is still sitting there: without this it was guided straight back on)
        self.neck_armed = False
        for mid, eq in self.holder.values():
            d.eq_active[eq] = 0
            m.eq_data[eq, 3:6] = 0.0
            m.eq_data[eq, 6:10] = [1, 0, 0, 0]
        for eq in self.hand_weld.values():
            d.eq_active[eq] = 0

    # ---- per tick: who holds what (called by Env.step with the tick's contacts)
    def update(self, tc) -> None:
        thr, keep_thr = self.cfg["touch_N"], self.cfg["keep_N"]
        touch: dict[tuple[int, int], bool] = {}
        light: dict[tuple[int, int], bool] = {}
        for a, b, f in zip(tc.a, tc.b, tc.force):
            if f >= keep_thr:
                light[(int(a), int(b))] = light[(int(b), int(a))] = True
            if f >= thr:
                touch[(int(a), int(b))] = touch[(int(b), int(a))] = True

        def t(link, obj):
            return touch.get((link, obj), False)

        def tl(link, obj):
            return light.get((link, obj), False)

        palmN = {}
        if self.cfg["bottle_palm_N"] > 0:
            eb = self.e_obj["bottle"]
            for s in ("L", "R"):
                ep = self.hands[s]["palm"]
                palmN[s] = float(sum(f for a, b, f in zip(tc.a, tc.b, tc.force) if {int(a), int(b)} == {ep, eb}))
        for obj in ("bottle", "cap"):
            e = self.e_obj[obj]
            grip = {s: self._grip(self.hands[s], e, t, "cyl" if obj == "bottle" else "pinch") for s in ("L", "R")}
            if obj == "bottle" and palmN:
                grip = {s: g and palmN[s] >= self.cfg["bottle_palm_N"] for s, g in grip.items()}
            h = self.held[obj]
            if h.owner is None:
                s = next((s for s in ("L", "R") if grip[s]), None)
                h.on = h.on + 1 if s is not None and s == h.side_on else (1 if s is not None else 0)
                h.side_on = s
                if s is not None and h.on >= self.cfg["on_ticks"]:
                    self._take(obj, s)
            else:
                H = self.hands[h.owner]
                th_ = any(tl(l, e) for l in H["thumb"])
                fi_ = any(tl(l, e) for f in H["fingers"] for l in f)
                keep = th_ and fi_
                if obj == "bottle" and self.cfg["bottle_keep_palm"]:
                    # a seated bottle is also kept by the palm plus the thumb or a finger: at the cap-off load step a
                    # light finger grip lost its last finger contact for 0.1 s and the bottle was dropped (thumb w_n5)
                    keep = keep or (tl(H["palm"], e) and (th_ or fi_))
                if h.mode == "liftoff":                # sliding off the neck: kept while the hand is near
                    d = self.d
                    keep = keep or float(np.linalg.norm(d.xpos[self.b_hand[h.owner]] - d.xpos[self.b["cap"]])) < 0.04
                h.off = 0 if keep else h.off + 1
                if h.off >= self.cfg["off_ticks"]:
                    self._drop(obj)

    def _grip(self, H, e, t, kind) -> bool:
        if kind == "cyl":
            nf = sum(any(t(l, e) for l in f) for f in H["fingers"])
            return t(H["palm"], e) and any(t(l, e) for l in H["thumb"]) and nf >= self.cfg["cyl_fingers"]
        tips = H["tips"]
        return t(tips["thumb"], e) and (t(tips["index"], e) or t(tips["middle"], e))

    def _take(self, obj, side) -> None:
        if obj == "cap":
            self._tip_az.pop(side, None)
        h = self.held[obj]
        h.owner, h.off, h.on = side, 0, 0
        if obj == "cap" and self.thread.engaged:
            h.mode = "thread"
            h.slip = 0.0
        elif obj == "cap" and self.neck_armed and self._near_neck():
            self._start_guide()
        else:
            self._follow(obj, side)

    def _follow(self, obj, side) -> None:
        h = self.held[obj]
        m, d = self.m, self.d
        if obj == "cap":
            # the free 3 g cap is carried by the pinch itself, no weld: any constraint on it closed a stiff loop
            # fingers - cap - palm (or - neck - bottle - other hand) that the solver could not resolve (kN spikes on
            # the bottle, runaways; integration w9, w12-w16, lead_w17-w19)
            d.eq_active[self.holder["cap"][1]] = 0
            for s_ in ("L", "R"):
                d.eq_active[self.hand_weld[(s_, "cap")]] = 0
            h.mode = "follow"
            return
        bo, bh = self.b[obj], self.b_hand[side]
        h.off_p, h.off_q = _pose_mul(*_pose_inv(d.xpos[bh], d.xquat[bh]), d.xpos[bo], d.xquat[bo])
        n, depth = self._palm_dir(self.palm_bodies[side], bo)
        pre = self.cfg["palm_preload"] - depth       # idempotent: a re-take of an already pressed bottle adds no more
        if n is not None and pre > 0:
            # preload toward the palm (radially, from the bottle's axis toward the palm contact), in the hand frame
            h.off_p = h.off_p + quat_to_mat(d.xquat[bh]).T @ (pre * n)
        d.eq_active[self.holder[obj][1]] = 0
        eq = self.hand_weld[(side, obj)]
        m.eq_data[eq, 0:3] = 0.0
        m.eq_data[eq, 3:6] = h.off_p                  # relpose = the object's pose in the hand frame
        m.eq_data[eq, 6:10] = h.off_q
        d.eq_active[eq] = 1
        h.mode = "follow"

    def _palm_dir(self, palm, bo):
        """World unit vector from the object's axis toward its contact with the palm bodies `palm`, perpendicular to
        the axis (None if the palm does not touch it), and the deepest palm penetration (m, >= 0)."""
        m, d = self.m, self.d
        pts, depth = [], 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == bo and b2 in palm) or (b2 == bo and b1 in palm):
                pts.append(np.array(c.pos))
                depth = max(depth, -float(c.dist))
        if not pts:
            return None, depth
        ax = quat_to_mat(d.xquat[bo])[:, 2]
        v = np.mean(pts, axis=0) - d.xpos[bo]
        v = v - ax * float(ax @ v)
        nv = float(np.linalg.norm(v))
        return (v / nv if nv > 1e-6 else None), depth

    def _drop(self, obj) -> None:
        if obj == "cap":
            self._tip_az.clear()
        self.d.eq_active[self.holder[obj][1]] = 0
        for s in ("L", "R"):
            self.d.eq_active[self.hand_weld[(s, obj)]] = 0
        self.held[obj] = Held()

    # ---- geometry
    def _cap_rel(self):
        d = self.d
        pb, qb = d.xpos[self.b["bottle"]], d.xquat[self.b["bottle"]]
        pc, qc = d.xpos[self.b["cap"]], d.xquat[self.b["cap"]]
        return quat_to_mat(qb).T @ (pc - pb), quat_mul(quat_conj(qb), qc)

    def _near_neck(self) -> bool:
        p, q = self._cap_rel()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, quat_to_mat(q)[2, 2]))))
        return (math.hypot(p[0], p[1]) <= self.cfg["capture_radius"] and abs(p[2] - self.h_free) <= self.cfg["capture_dh"]
                and tilt <= self.cfg["capture_tilt_deg"])

    def _start_liftoff(self) -> None:
        """The cap the thread just let go of is slid off along the neck axis by the mocap holder (aligned, its yaw
        kept), up to where the fingers' grip from the moment of release would put it (hand pose x that offset, the
        axial part only), so it cannot jam on the neck lip when the pull is off-axis. Once `liftoff_dh` above the
        thread start it is released to the fingers (no constraint: see _follow)."""
        d, m = self.d, self.m
        h = self.held["cap"]
        mid, eq = self.holder["cap"]
        b, bh = self.b["cap"], self.b_hand[h.owner]
        d.mocap_pos[mid], d.mocap_quat[mid] = d.xpos[b], d.xquat[b]
        m.eq_data[eq, 3:6] = 0.0
        m.eq_data[eq, 6:10] = [1, 0, 0, 0]
        d.eq_active[eq] = 1
        p, q = self._cap_rel()
        h.mode, h.yaw, h.guide_t = "liftoff", twist_angle_z(q), float(p[2])
        h.lift_t0, h.lift_h0 = float(d.time), float(p[2])
        h.off_p, h.off_q = _pose_mul(*_pose_inv(d.xpos[bh], d.xquat[bh]), d.xpos[b], d.xquat[b])

    def _liftoff_step(self) -> None:
        d = self.d
        h = self.held["cap"]
        mid, eq = self.holder["cap"]
        bh = self.b_hand[h.owner]
        p_grip, _ = _pose_mul(d.xpos[bh], d.xquat[bh], h.off_p, h.off_q)
        pb, qb = d.xpos[self.b["bottle"]], d.xquat[self.b["bottle"]]
        # the hand's axial lift, a minimum rise rate after the grace period, and a ratchet (never back down the neck)
        t_up = float(d.time) - getattr(h, "lift_t0", float(d.time)) - self.cfg["liftoff_grace"]
        h_auto = getattr(h, "lift_h0", h.guide_t) + self.cfg["liftoff_rate"] * max(0.0, t_up)
        hz = max(h.guide_t, h_auto, float((quat_to_mat(qb).T @ (p_grip - pb))[2]))
        hz = min(hz, self.h_free + self.cfg["liftoff_dh"] + 0.004)
        if self.cfg["liftoff_ratchet"]:
            h.guide_t = hz
        d.mocap_pos[mid] = pb + quat_to_mat(qb) @ np.array([0.0, 0.0, hz])
        d.mocap_quat[mid] = quat_mul(qb, np.r_[math.cos(h.yaw / 2), 0.0, 0.0, math.sin(h.yaw / 2)])
        if self._cap_rel()[0][2] >= self.h_free + self.cfg["liftoff_dh"]:
            self._follow("cap", h.owner)                # clear of the lip: the fingers carry it

    def _axis(self):
        return self.d.xmat[self.b["bottle"]].reshape(3, 3)[:, 2].copy()

    def _tips_on_cap(self, side) -> int:
        """Number of the thumb / index / middle distal links (or bodies parented to them, e.g. pads) touching the cap."""
        m, d = self.m, self.d
        caps = {self.b["cap"], self.b["cap_engaged"]}
        tips = set(self.b_tips[side])
        on = set()
        for i in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
            for a, b in ((b1, b2), (b2, b1)):
                if b in caps:
                    a = a if a in tips else int(m.body_parentid[a])
                    if a in tips:
                        on.add(a)
        return len(on)

    def _tip_twist_rate(self, side) -> float:
        """Mean rate (rad/s) of the thumb / index / middle distal links about the bottle axis, relative to the bottle:
        the hand's twist plus any in-hand roll of the pads (first call after a take: the hand body's rate)."""
        d = self.d
        R, c = d.xmat[self.b["bottle"]].reshape(3, 3), d.xpos[self.b["bottle"]]
        az = np.array([math.atan2(*(R.T @ (d.xpos[b] - c))[[1, 0]]) for b in self.b_tips[side]])
        prev = self._tip_az.get(side)
        self._tip_az[side] = az
        if prev is None:
            return self._twist_rate(self.b_hand[side])
        return float(np.mean(np.angle(np.exp(1j * (az - prev))))) / self.dt

    def _twist_rate(self, body) -> float:
        """Angular velocity of `body` about the bottle axis, relative to the bottle."""
        m, d = self.m, self.d
        w, wb = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, w, 0)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.b["bottle"], wb, 0)
        return float((w[:3] - wb[:3]) @ self._axis())

    # ---- per physics step
    def _creep(self) -> None:
        h = self.held["bottle"]
        if h.owner is None or h.mode != "follow":
            return
        m, d = self.m, self.d
        bo, bh = self.b["bottle"], self.b_hand[h.owner]
        if self.cfg["creep_lifted"]:
            tb = self.b_table
            for i in range(d.ncon):
                c = d.contact[i]
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 == bo and b2 == tb) or (b2 == bo and b1 == tb):
                    return
        if self.cfg["thumb_relief"] > 0 and getattr(h, "relief", 0.0) < self.cfg["thumb_relief"]:
            r = self._thumb_relief_dir(h.owner, bo)
            if r is not None:
                st = min(self.cfg["thumb_relief_rate"] * self.dt, self.cfg["thumb_relief"] - getattr(h, "relief", 0.0))
                h.relief = getattr(h, "relief", 0.0) + st
                h.off_p = h.off_p + quat_to_mat(d.xquat[bh]).T @ (st * r)
                m.eq_data[self.hand_weld[(h.owner, "bottle")], 3:6] = h.off_p
        n, depth = self._palm_dir(self.palm_bodies[h.owner], bo)
        if depth >= 2e-4:
            return
        if n is None:       # no palm contact: toward the palm pads' centre, radially from the bottle's axis
            c = np.mean([d.xpos[b] for b in self.palm_bodies[h.owner]], axis=0)
            ax = quat_to_mat(d.xquat[bo])[:, 2]
            v = c - d.xpos[bo]
            v = v - ax * float(ax @ v)
            n = v / max(float(np.linalg.norm(v)), 1e-9)
        step = self.cfg["palm_creep"] * self.dt
        if getattr(h, "creep", 0.0) + step > self.cfg["palm_creep_max"]:
            return
        h.creep = getattr(h, "creep", 0.0) + step
        h.off_p = h.off_p + quat_to_mat(d.xquat[bh]).T @ (step * n)
        m.eq_data[self.hand_weld[(h.owner, "bottle")], 3:6] = h.off_p

    def _thumb_relief_dir(self, side, bo):
        """World unit vector moving the bottle away from its thumb contacts, perpendicular to the palm direction (so the
        palm stays seated); None without a thumb contact."""
        m, d = self.m, self.d
        th = self.thumb_bodies[side]
        pts = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == bo and b2 in th) or (b2 == bo and b1 in th):
                pts.append(np.array(c.pos))
        if not pts:
            return None
        ax = quat_to_mat(d.xquat[bo])[:, 2]
        v = np.mean(pts, axis=0) - d.xpos[bo]
        v = v - ax * float(ax @ v)
        n_p, _ = self._palm_dir(self.palm_bodies[side], bo)
        if n_p is None:
            c = np.mean([d.xpos[b] for b in self.palm_bodies[side]], axis=0) - d.xpos[bo]
            n_p = c - ax * float(ax @ c)
            n_p = n_p / max(float(np.linalg.norm(n_p)), 1e-9)
        r = -(v - n_p * float(n_p @ v))
        nr = float(np.linalg.norm(r))
        return r / nr if nr > 1e-6 else None

    def before_step(self, m, d) -> None:
        if self.cfg["palm_creep"] > 0 or self.cfg["thumb_relief"] > 0:
            self._creep()
        d.xfrc_applied[self.b["cap"]] = 0.0
        d.xfrc_applied[self.b["cap_engaged"]] = 0.0
        if self.thread.engaged:
            self.neck_armed = False
        elif not self.neck_armed and not self._near_neck():
            # re-arm once the hand has let go of the cap away from the neck, or has carried it well away (right after
            # a lift-off the held cap is just outside the window, and a jolt brought it back: guided on again and
            # dropped, integration w13)
            p, _ = self._cap_rel()
            far = float(np.linalg.norm(p - np.array([0.0, 0.0, self.h_free]))) > self.cfg["rearm_dist"]
            if far or self.held["cap"].owner is None:
                self.neck_armed = True
        for obj in ("bottle", "cap"):
            h = self.held[obj]
            if h.owner is None:
                continue
            if obj == "cap":
                if h.mode == "follow" and self.neck_armed and self._near_neck():
                    self._start_guide()
                elif h.mode == "thread" and not self.thread.engaged:
                    # the thread let go (unscrewed): slid off along the neck axis, then left to the fingers
                    self._start_liftoff()
            if h.mode == "guide":
                self._guide_step()
            elif h.mode == "start":
                self._start_step()
            elif h.mode == "liftoff":
                self._liftoff_step()

            elif h.mode == "thread":
                self._turn_step(h.owner)

    def _start_guide(self) -> None:
        """Hand the cap from the hand weld to the mocap holder, which then moves it onto the thread start."""
        d, m = self.d, self.m
        h = self.held["cap"]
        mid, eq = self.holder["cap"]
        d.eq_active[self.hand_weld[(h.owner, "cap")]] = 0
        b = self.b["cap"]
        d.mocap_pos[mid], d.mocap_quat[mid] = d.xpos[b], d.xquat[b]
        m.eq_data[eq, 3:6] = 0.0
        m.eq_data[eq, 6:10] = [1, 0, 0, 0]
        d.eq_active[eq] = 1
        h.mode, h.guide_t = "guide", 0.0
        h.guide_from = (d.xpos[b].copy(), d.xquat[b].copy())

    def _start_step(self) -> None:
        """The cap sits on the thread start, held there (centred, axis aligned) by the mocap holder, and turns with
        the hand: the holder's yaw follows the hand's twist rate about the bottle axis. A CW turn of 8 deg catches the
        thread (ThreadHook); then the holder lets go and the thread mode takes over. (First version: holder released
        and a speed-controlled torque on the loose cap, tuned for a free cap; against finger and neck friction it
        gave ~0.4 mN m and the thread never caught.)"""
        d = self.d
        h = self.held["cap"]
        mid, eq = self.holder["cap"]
        if self.thread.engaged:
            d.eq_active[eq] = 0
            h.mode = "thread"
            h.slip = 0.0
            return
        rate = self._twist_rate(self.b_hand[h.owner])
        h.yaw += rate * self.dt
        h.cw = max(0.0, h.cw - rate * self.dt)
        pb, qb = d.xpos[self.b["bottle"]], d.xquat[self.b["bottle"]]
        d.mocap_quat[mid] = quat_mul(qb, np.r_[math.cos(h.yaw / 2), 0.0, 0.0, math.sin(h.yaw / 2)])
        d.mocap_pos[mid] = pb + quat_to_mat(qb) @ np.array([0.0, 0.0, self.h_free + 0.0005])
        th = self.thread
        if h.cw >= th.CATCH_ANGLE and self._near_neck():
            # the hand turned the cap CW on the thread start: engage, even if the fingers keep the cap a few mm off
            # the thread's own (strict) catch window; the thread's relpose blend eases it into place (0.25 s)
            p_rel, q_rel = self._cap_rel()
            th.acc_cw = max(th.acc_cw, th.CATCH_ANGLE)
            th._engage(self.m, d, p_rel, q_rel)
            d.eq_active[eq] = 0
            h.mode = "thread"
            h.slip = 0.0

    def _guide_step(self) -> None:
        """Move the held cap onto the thread start (axis aligned, keeping its yaw); then start mode."""
        d = self.d
        h = self.held["cap"]
        mid, eq = self.holder["cap"]
        h.guide_t += self.dt
        s = min(1.0, h.guide_t / self.cfg["guide_s"])
        s = s * s * (3 - 2 * s)
        pb, qb = d.xpos[self.b["bottle"]], d.xquat[self.b["bottle"]]
        _, q_rel = self._cap_rel()
        yaw = twist_angle_z(q_rel)
        q_goal = quat_mul(qb, np.r_[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        p_goal = pb + quat_to_mat(qb) @ np.array([0.0, 0.0, self.h_free + 0.0005])
        p0, q0 = h.guide_from
        d.mocap_pos[mid] = p0 + (p_goal - p0) * s
        qq = q0 + (q_goal * np.sign(float(q0 @ q_goal) or 1.0) - q0) * s
        d.mocap_quat[mid] = qq / np.linalg.norm(qq)
        if s >= 1.0:
            h.mode, h.yaw, h.cw = "start", yaw, 0.0

    def _turn_step(self, side) -> None:
        engaged = bool(self.thread.engaged)
        if self.cfg["turn_track"] == "tips":
            if self._tips_on_cap(side) == 3:
                target = self._tip_twist_rate(side)
            else:                      # the grip is opening: don't follow the pads back; hold the cap still
                target = 0.0
                self._tip_az.pop(side, None)
                self.held["cap"].slip = 0.0
        else:
            target = self._twist_rate(self.b_hand[side])
        body = self.b["cap_engaged"] if engaged else self.b["cap"]
        I_eff = 1.0e-5 + (3.3e-4 if engaged else 0.0)
        k = 0.15 * I_eff / self.dt
        rate = self._twist_rate(self.b["cap"])
        # feedforward: the thread's friction at its current angle (breakaway near the seat, running beyond), so a
        # slow twist also breaks a seated cap free (tau_run alone left a 1-2 rad/s twist stalled at breakaway)
        th = self.thread
        ff = (th._friction(float(self.d.qpos[th.qh])) * float(np.sign(target))
              if engaged and abs(target) > 0.05 else 0.0)
        h = self.held["cap"]
        h.slip = float(np.clip(h.slip + (target - rate) * self.dt, -self.cfg["turn_slip_max"], self.cfg["turn_slip_max"]))
        tau = float(np.clip(k * (target - rate) + self.cfg["turn_k_angle"] * h.slip + ff,
                            -self.cfg["tau_max"], self.cfg["tau_max"]))
        self.d.xfrc_applied[body, 3:] = tau * self._axis()

    # ---- logging / snapshots
    def extra(self, m, d) -> dict[str, Any]:
        code = {None: 0, "L": 1, "R": 2}
        return {"assist_bottle": float(code[self.held["bottle"].owner]),
                "assist_cap": float(code[self.held["cap"].owner] + 10 * MODES[self.held["cap"].mode])}

    def get_state(self, m, d) -> dict[str, Any]:
        out = {"_neck_armed": bool(self.neck_armed)}
        for k, h in self.held.items():
            out[k] = {"owner": h.owner, "mode": h.mode, "on": h.on, "off": h.off, "side_on": h.side_on,
                      "off_p": None if h.off_p is None else np.asarray(h.off_p, float).tolist(),
                      "off_q": None if h.off_q is None else np.asarray(h.off_q, float).tolist(),
                      "guide_t": float(h.guide_t), "yaw": float(h.yaw), "cw": float(h.cw), "slip": float(h.slip),
                      "guide_from": None if h.guide_from is None else [np.asarray(x, float).tolist()
                                                                       for x in h.guide_from]}
        return out

    def set_state(self, m, d, state: dict[str, Any]) -> None:
        self.neck_armed = bool(state.get("_neck_armed", False))
        for k, s in state.items():
            if k.startswith("_"):
                continue
            self.held[k] = Held(owner=s["owner"], mode=s["mode"], on=s["on"], off=s["off"], side_on=s["side_on"],
                                off_p=None if s["off_p"] is None else np.array(s["off_p"]),
                                off_q=None if s["off_q"] is None else np.array(s["off_q"]),
                                guide_t=s["guide_t"], yaw=float(s.get("yaw", 0.0)), cw=float(s.get("cw", 0.0)), slip=float(s.get("slip", 0.0)),
                                guide_from=None if s["guide_from"] is None else tuple(np.array(x)
                                                                                      for x in s["guide_from"]))
            h = self.held[k]
            if h.mode == "follow" and h.owner is not None:      # the hand weld's relpose is a model field
                eq = self.hand_weld[(h.owner, k)]
                m.eq_data[eq, 0:3] = 0.0
                m.eq_data[eq, 3:6] = h.off_p
                m.eq_data[eq, 6:10] = h.off_q
