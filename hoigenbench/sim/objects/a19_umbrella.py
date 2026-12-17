"""A small manual stick umbrella (2026-12-10, task close_umbrella / ADL-088): type `a19_umbrella`.

    - {name: umbrella, type: a19_umbrella, on_table: [x, y], yaw_deg: 0, params: {pose: lying_open}}

ONE object, all rigid, every coupling object-internal (names start with `<name>_`):
  * shaft + handle (the free body `<name>`; frame: origin at the handle's foot, z = the shaft axis toward the tip);
  * the runner `<name>_runner` on a slide along the shaft (q = travel from the open stop, m, + = toward the handle),
    held at the open stop by a TOP CATCH: a one-way detent on the slide's own position, F = -Fc sin(pi q / w) on
    [0, w] (Fc = 8 N, w = 10 mm: a pull past ~8 N releases it; pushed back up it clicks in). The law acts through the
    joint's spring reference (the a4_toaster / remote.py pattern: CatchHook reads and writes only its own joint);
  * 8 ribs hinged at the top notch and 8 stretchers hinged at the runner, each rib-stretcher loop closed by an
    object-internal `<connect>` (`<name>_loop<i>`): a real 1-DOF linkage, the ribs fold as the runner slides;
  * CANOPY STAND-IN: 8 rigid gores ("petals"), one per rib, hinged about the rib's own axis
    with a weak spring that stands them out radially (the loose fold of a collapsed panel). They do NOT span the gaps
    between open ribs (no cloth): open, the umbrella is a skeleton with fins. Collapsed, the standing gores bulge
    to ~7 cm (not wrapped); a hand laying them over (tangent, either sense) brings them inside ~5 cm, and they spring
    back unless the strap holds them. Winding loose cloth is NOT modelled;
  * the STRAP: a limp chain of `strap_links` thin plates hinged about axes parallel to rib 0 (it bends only round the
    bundle), its root on rib `strap_rib` (2: a lower rib of the lying umbrella, so it hangs outside the rib cage); vertex k = the start of link k, the last vertex = the tip. A SNAP: the male half at
    the tip, the female half `female_at` m from the root. SnapHook engages the object-internal connect
    `<name>_snap` (male site to female site) when the halves are within `snap_capture` (5 mm) AND something that is
    not the umbrella presses the male or the female link with >= `snap_close_N` (15 N, summed contact normal force):
    contact-driven, never by a flag or a timer. Engaged, it opens again when the connect carries more than
    `snap_open_N` (12 N) for 20 ms (pulled apart); the strap stays one piece either way (the breakaway
    / detent rule: driven only by contact forces, parts staying connected; eq_active precedent: bottle thread).
Collision: ribs, stretchers and gores do not collide with each other or with the shaft / runner (their joints and the
linkage keep them apart; laid-over gores overlap instead of stacking: stand-in); the strap collides with the ribs, gores, shaft and runner,
the hands, the table; not with the stretchers (inside the canopy in a real umbrella) and not with itself (the overlapped end lies in the root's plane).

Dimensions (estimates for a small manual stick umbrella, retail class: 8 ribs, rib ~42 cm (16.5 in), 0.25-0.35 kg; not
verified against one product page this session): shaft foot-to-notch 0.58 m (0.52 left the closed runner 8 cm above
the handle: no room for the sliding hand next to the holding hand), rib 0.42 m, rib / stretcher joint 0.17 m from each
hinge, open rib angle 70 deg and closed 3 deg from the shaft, runner travel 0.2134 m (derived from the linkage, in
constants.runner_travel), runner tube 57 mm x 24 mm, handle 0.10 m x 28 mm, strap 0.20 m x 20 mm sewn 0.30 m down rib 2,
snap 15 N to close.
Lessons built in (from body runs): (1) the strap must hang OUTSIDE the rib cage (a lower rib + a root range): there is no
canopy surface, and a strap inside jams the closing ribs; it does not collide with the stretchers for the same reason.
(2) Closed ribs (3 deg) cover the runner: a hand on the runner fits until ~10 deg (E3 needs <= 15 deg); the last
degrees close by squeezing the bundle from outside. (3) The closing ribs sweep a 0.47 m sphere about the notch: the
holder must keep the head, the table and the other forearm out of it.

Logged (hook extras): extra/<name>_runner (m), extra/<name>_ribs (8 angles from the shaft, rad), extra/canopy_verts
(96 x 3: the gore plates' corners, world), extra/strap_verts ((links + 1) x 3), extra/<name>_snap (0 / 1),
extra/<name>_snap_press (N). Entities: <name> (shaft + handle), <name>_runner, <name>_canopy (ribs, stretchers,
gores), <name>_strap. Logged object frames: <name> and <name>_runner (the runner body; a pinch planner reads its pose). Constants: runner_travel, male_snap / female_snap (strap vertex indices), the linkage and laws.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
        'contype="16" conaffinity="17"')
LINK = ('condim="3" friction="0.8 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" '
        'contype="0" conaffinity="33"')             # ribs / stretchers / gores: hands + table (1), strap (32); not each other
STRETCH = ('condim="3" friction="0.8 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" '
           'contype="0" conaffinity="1"')           # stretchers: hands + table only. NOT the strap: with no canopy surface the
                                                    # strap's root got between rib and stretcher and jammed the closing (26 N)
STRAP = ('condim="3" friction="0.8 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001" '
         'contype="32" conaffinity="17"')           # collides with LINK (bit 32), PROP, hands, table; not itself
DEFAULTS = {
    "shaft_length": 0.58, "shaft_r": 0.005, "tip_len": 0.03,   # 0.52 left the closed runner 8 cm above the handle: no room for two hands
    "handle_len": 0.10, "handle_r": 0.014,
    "ribs": 8, "rib_length": 0.42, "rib_r": 0.0025, "rib_mass": 0.006,
    "link_a": 0.17, "link_b": 0.17, "stretcher_mass": 0.003,
    "notch_r": 0.008, "runner_r": 0.012, "runner_hl": 0.0285, "runner_zc": 0.0165, "runner_mass": 0.02,   # a 57 mm runner tube,
    # its body frame at the tube's centre, the stretcher hinges runner_zc above it (12 mm below the tube's top)
    "open_rib_deg": 70.0, "closed_rib_deg": 3.0,
    "catch_N": 8.0, "catch_w": 0.010, "runner_friction": 1.0, "runner_damping": 2.0,
    "petal_w": 0.045, "petal_from": 0.10, "petal_mass": 0.008, "petal_k": 0.0005, "petal_damping": 0.0006,
    "petal_friction": 0.002,            # dry friction of the gore hinge (N m). A gore stays where it is pushed (a cloth
                                        # fold has no stand-up spring: the first version's k 0.004 N m/rad, friction 0, stood every gore back up within
                                        # ~0.3 s wherever no digit covered it, so one hand could never hold 8 gores laid); gravity on a
                                        # gore (~0.0012 N m) stays below it, so the gores neither fall over nor stand up by themselves
    "petal_range_deg": 95.0,
    "strap_len": 0.30, "strap_w": 0.02, "strap_links": 15, "strap_mass": 0.006, "strap_at": 0.30,
    # 0.30 m (was 0.20: a 0.20 m strap cannot make 0.75 turn round the laid rigid gores, girth 0.25-0.29 m in the rig)
    "strap_damping": 2e-4,              # strap hinge damping (N m s / rad)
    "strap_q0": None,                   # initial hinge angles of the strap links (rad; None = straight): the strap starts in its
                                        # hanging rest shape instead of falling at t 0 (the fall rocked the lying umbrella > 2 mm)
    "patch_len": 0.06,                  # the fastener's receiving zone along the strap, from female_at to female_at + patch_len,
                                        # one closing position per `patch_pitch` (0 = a single position at female_at: the original snap)
    "patch_pitch": 0.01,
    "strap_rib": 2,                     # the rib the strap is sewn at: a LOWER rib of the lying / held umbrella, so the strap hangs
                                        # outside the rib cage (no canopy surface keeps it out: inside, it jams the closing ribs)
    "female_at": 0.02, "snap_close_N": 15.0, "snap_open_N": 12.0, "snap_capture": 0.005,
    "fastener": "snap",                 # task v8, opt-in: "velcro" = a hook-and-loop tab (VelcroLaw in SnapHook): engages when
                                        # the tip link lies within snap_capture of the receiving zone AND the measured normal contact force
                                        # between the tip link and the patch links (a tip-vs-patch collision pair, added only in this mode)
                                        # is >= snap_close_N for velcro_debounce_s; engaged, the tip is held where it lies (a weld at the
                                        # current relative pose); it peels above snap_open_N. Default "snap" = the original stud, unchanged
    "velcro_debounce_s": 0.05,
    "female_root": False,               # opt-in: allow the receiving zone to start AT the root (vertex 0, female_at 0); default: vertex >= 1
    # all opt-in (defaults = the strap sewn on the rib):
    "strap_on": "rib",                  # "rib" | "gore": the root on the OUTER EDGE of gore `strap_rib` at station `strap_at` (sewn to the
                                        # outside of the canopy, as on a real umbrella: it rides on the laid gore's edge = the surface of
                                        # the closed bundle, instead of on the rib 12-35 mm inside it, where the gores swallowed it)
    "strap_root_range": None,           # [lo, hi] rad of the root hinge (None: rib -2.97..0.52; gore -4.6..1.45 = anywhere but folded
                                        # through its own gore)
    "strap_k": 0.0,                     # strap hinge stiffness (N m / rad; 0 = limp)
    "mass": 0.31,
    "pose": "upright",                  # "upright" (shaft along the placement z) | "lying_open" (foot + two rib tips
                                        # on the table, shaft toward +y of the placement yaw)
    "start_travel": 0.0,                # runner travel at the start (0 = open on the catch)
}


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qaxis(axis, ang):
    a = np.asarray(axis, float)
    return np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * a / np.linalg.norm(a)])


def linkage(p: dict) -> dict:
    """The rib-stretcher triangle. d(theta) = axial distance notch hinge -> runner hinge at rib angle theta."""
    a, b, rt, rr = (float(p[k]) for k in ("link_a", "link_b", "notch_r", "runner_r"))

    def d_of(th):
        return a * math.cos(th) + math.sqrt(b * b - (rt + a * math.sin(th) - rr) ** 2)
    th_o, th_c = math.radians(p["open_rib_deg"]), math.radians(p["closed_rib_deg"])
    d_o, d_c = d_of(th_o), d_of(th_c)

    def th_of(q):                       # q = travel from the open stop
        lo, hi = th_c, th_o
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if d_of(mid) - d_o > q:     # d decreases with theta
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def psi_of(th):                     # stretcher angle from +z toward the radial direction
        return math.atan2(rt + a * math.sin(th) - rr, d_of(th) - a * math.cos(th))
    return {"d_open": d_o, "d_closed": d_c, "travel": d_c - d_o, "th_of": th_of, "psi_of": psi_of, "d_of": d_of}


class CatchHook(Hook):
    """Top catch (one-way detent on the runner slide) + the logged linkage state and canopy vertices."""

    def __init__(self, name, joint, Fc, w, rib_joints, petal_bodies, petal_pts):
        self.name, self.joint, self.Fc, self.w = name, joint, float(Fc), float(w)
        self.rib_joints, self.petal_bodies, self.petal_pts = rib_joints, petal_bodies, np.asarray(petal_pts, float)

    def bind(self, model, data) -> None:
        import mujoco
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
        self.qadr, self.k = int(model.jnt_qposadr[jid]), float(model.jnt_stiffness[jid])
        self.radr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
                     for j in self.rib_joints]
        self.pb = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.petal_bodies]

    def force(self, q: float) -> float:
        return -self.Fc * math.sin(math.pi * q / self.w) if 0.0 < q < self.w else 0.0

    def _apply(self, model, data) -> None:
        q = float(data.qpos[self.qadr])
        model.qpos_spring[self.qadr] = q + self.force(q) / self.k

    def reset(self, model, data) -> None:
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._apply(model, data)

    def set_state(self, model, data, state) -> None:
        self._apply(model, data)

    def extra(self, model, data) -> dict[str, Any]:
        V = np.concatenate([data.xpos[b] + self.petal_pts @ data.xmat[b].reshape(3, 3).T for b in self.pb])
        return {f"{self.name}_runner": float(data.qpos[self.qadr]),
                f"{self.name}_ribs": np.array([data.qpos[a] for a in self.radr], np.float32),
                "canopy_verts": V.astype(np.float32)}


class SnapHook(Hook):
    """The strap's snap: a contact-driven detent on the object-internal connect <name>_snap (module docstring)."""

    def __init__(self, name, links, male_link, female_links, close_N, open_N, capture, n_pos=1, velcro=False, debounce_s=0.05):
        self.name, self.links, self.ml, self.fls = name, links, male_link, list(female_links)
        self.close_N, self.open_N, self.capture = float(close_N), float(open_N), float(capture)
        self.n_pos = int(n_pos)                     # closing positions (receiving sites <name>_snap_f, _f1, ...; one connect each)
        self.velcro, self.debounce_s = bool(velcro), float(debounce_s)   # hook-and-loop law (module DEFAULTS "fastener")
        self.engaged, self.over, self.press, self.at = False, 0, 0.0, 0
        self.cnt, self.anchor, self.pen = 0, None, np.zeros(3)

    def bind(self, model, data) -> None:
        import mujoco
        nid = lambda t, n: mujoco.mj_name2id(model, t, n)
        sfx = lambda k: "" if k == 0 else str(k)
        self.eqs = [nid(mujoco.mjtObj.mjOBJ_EQUALITY, f"{self.name}_snap{sfx(k)}") for k in range(self.n_pos)]
        self.sfs = [nid(mujoco.mjtObj.mjOBJ_SITE, f"{self.name}_snap_f{sfx(k)}") for k in range(self.n_pos)]
        self.sm = nid(mujoco.mjtObj.mjOBJ_SITE, f"{self.name}_snap_m")
        self.eq = self.eqs[0]
        self.lb = [nid(mujoco.mjtObj.mjOBJ_BODY, b) for b in self.links]
        self.sv = nid(mujoco.mjtObj.mjOBJ_SITE, f"{self.name}_strap_tip")
        self.pressed = {nid(mujoco.mjtObj.mjOBJ_BODY, b) for b in [self.ml, *self.fls]}
        root = nid(mujoco.mjtObj.mjOBJ_BODY, self.name)
        self.own = {b for b in range(model.nbody) if int(model.body_rootid[b]) == root}
        if self.velcro:                             # one tip-to-patch-link weld each; its relative pose is set at engagement
            self.tipb = nid(mujoco.mjtObj.mjOBJ_BODY, self.ml)
            self.patchb = [nid(mujoco.mjtObj.mjOBJ_BODY, b) for b in self.fls]
            self.veqs = [nid(mujoco.mjtObj.mjOBJ_EQUALITY, f"{self.name}_vel{k}") for k in range(len(self.fls))]
            self.nde = max(1, int(round(self.debounce_s / float(model.opt.timestep))))
            self.pairs = [nid(mujoco.mjtObj.mjOBJ_PAIR, f"{self.name}_velp{k}") for k in range(len(self.fls))]

    def _pairs_on(self, model, on: bool) -> None:
        """Fastened, the tip-vs-patch contact pair is switched off (pair gap): the weld holds the layers where they lie and a
        resting penetration must not fight it; unfastened (peeled), the pair collides again."""
        for k in self.pairs:
            model.pair_gap[k] = 0.0 if on else 1e3

    def reset(self, model, data) -> None:
        self.engaged, self.over, self.press, self.at = False, 0, 0.0, 0
        self.cnt, self.anchor = 0, None
        for e in self.eqs + (self.veqs if self.velcro else []):
            data.eq_active[e] = 0
        if self.velcro:
            self._pairs_on(model, True)

    def _iface(self, model, data):
        """Velcro: the summed normal force of the tip link's contacts with the patch links (the tip-vs-patch pair), and the patch
        link carrying most of it."""
        import mujoco
        f6, per = np.zeros(6), np.zeros(len(self.patchb))
        gb = model.geom_bodyid
        self.pen = np.zeros(3)                      # the deepest tip-patch penetration (m, along the normal patch -> tip)
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = int(gb[c.geom1]), int(gb[c.geom2])
            o = b2 if b1 == self.tipb else (b1 if b2 == self.tipb else -1)
            if o >= 0 and o in self.patchb:
                mujoco.mj_contactForce(model, data, i, f6)
                per[self.patchb.index(o)] += abs(float(f6[0]))
                n = np.asarray(c.frame[:3], float) * (-1.0 if b1 == self.tipb else 1.0)
                if -float(c.dist) > float(np.linalg.norm(self.pen)):
                    self.pen = n * max(0.0, -float(c.dist))
        return float(per.sum()), int(np.argmax(per))

    def _set_anchor(self, model, data) -> None:
        e = self.veqs[self.at]
        model.eq_data[e, 0:3] = 0.0
        model.eq_data[e, 3:10] = self.anchor                  # weld relpose: patch link in the tip link's frame (pos, quat wxyz)
        self._pairs_on(model, False)
        data.eq_active[e] = 1
        self.eq = e

    def _press(self, model, data) -> float:
        import mujoco
        tot, f6 = 0.0, np.zeros(6)
        gb = model.geom_bodyid
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = int(gb[c.geom1]), int(gb[c.geom2])
            if (b1 in self.pressed and b2 not in self.own) or (b2 in self.pressed and b1 not in self.own):
                mujoco.mj_contactForce(model, data, i, f6)
                tot += abs(float(f6[0]))
        return tot

    def before_step(self, model, data) -> None:
        if self.velcro and not self.engaged:
            d = float(np.min(np.linalg.norm(data.site_xpos[self.sfs] - data.site_xpos[self.sm], axis=1)))
            self.press, k = self._iface(model, data) if d <= self.capture else (0.0, 0)
            self.cnt = self.cnt + 1 if (d <= self.capture and self.press >= self.close_N) else 0
            if self.cnt >= self.nde:                           # pressed together for the debounce: the hooks catch, where it lies
                import mujoco
                b, t = self.patchb[k], self.tipb
                R1, R2 = data.xmat[t].reshape(3, 3), data.xmat[b].reshape(3, 3)
                qr = np.zeros(4)
                mujoco.mju_mat2Quat(qr, (R1.T @ R2).ravel())
                # locked where it lies: a weld at the present relative pose (the contact pair is then off)
                self.anchor = np.concatenate([R1.T @ (data.xpos[b] - data.xpos[t]), qr]).astype(float)
                self.engaged, self.over, self.at, self.cnt = True, 0, k, 0
                self._set_anchor(model, data)
            return
        if not self.engaged:
            dd = np.linalg.norm(data.site_xpos[self.sfs] - data.site_xpos[self.sm], axis=1)
            k = int(np.argmin(dd))
            d = float(dd[k])
            self.press = self._press(model, data) if d <= self.capture else 0.0
            if d <= self.capture and self.press >= self.close_N:
                self.engaged, self.over, self.at = True, 0, k
                self.eq = self.eqs[k]
                data.eq_active[self.eq] = 1
        else:
            rows = np.flatnonzero((data.efc_type[:data.nefc] == 0) & (data.efc_id[:data.nefc] == self.eq))
            rows = rows[:3] if self.velcro else rows             # velcro weld: the translational rows (N), not the torque rows
            pull = float(np.linalg.norm(data.efc_force[rows])) if rows.size else 0.0
            self.over = self.over + 1 if pull > self.open_N else 0
            if self.over >= 10:                               # 20 ms above the opening force: pulled apart
                self.engaged, self.over = False, 0
                data.eq_active[self.eq] = 0
                if self.velcro:
                    self._pairs_on(model, True)

    def extra(self, model, data) -> dict[str, Any]:
        V = np.vstack([data.xpos[b] for b in self.lb] + [data.site_xpos[self.sv]])
        return {"strap_verts": V.astype(np.float32), f"{self.name}_snap": float(self.engaged),
                f"{self.name}_snap_press": float(self.press)}

    def get_state(self, model, data) -> dict[str, Any]:
        st = {"engaged": bool(self.engaged), "over": int(self.over), "at": int(self.at)}
        if self.velcro:
            st.update(cnt=int(self.cnt), anchor=None if self.anchor is None else [float(x) for x in self.anchor])
        return st

    def set_state(self, model, data, state) -> None:
        self.engaged, self.over = bool(state.get("engaged", False)), int(state.get("over", 0))
        self.at = int(state.get("at", 0))
        if self.velcro:
            self.cnt = int(state.get("cnt", 0))
            self.anchor = None if state.get("anchor") is None else np.asarray(state["anchor"], float)
            for e in self.veqs:
                data.eq_active[e] = 0
            self._pairs_on(model, True)
            if self.engaged:
                self._set_anchor(model, data)
            return
        self.eq = self.eqs[self.at]
        for e in self.eqs:
            data.eq_active[e] = 1 if (self.engaged and e == self.eq) else 0


@register("a19_umbrella")
def build_a19_umbrella(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    lk = linkage(p)
    L, n = float(p["shaft_length"]), int(p["ribs"])
    a, b, rt, rr, Lr = (float(p[k]) for k in ("link_a", "link_b", "notch_r", "runner_r", "rib_length"))
    q0 = float(np.clip(p["start_travel"], 0.0, lk["travel"]))
    th0 = lk["th_of"](q0)
    psi0, d0 = lk["psi_of"](th0), lk["d_open"] + q0
    th_o = math.radians(p["open_rib_deg"])
    hr, hl = float(p["handle_r"]), float(p["handle_len"])
    # ---- placement
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else np.array([1.0, 0, 0, 0])
    az0 = 0.0
    if p["pose"] == "lying_open":
        az0 = math.pi / n                                   # two ribs straddle the body's +y (down) side
        rho, s_tip = rt + Lr * math.sin(th_o), L - Lr * math.cos(th_o)
        beta = math.atan2(rho * math.cos(math.pi / n) + float(p["rib_r"]) - hr, s_tip - hr)
        q = _qmul(q, _qaxis([1, 0, 0], beta - math.pi / 2))
        o[2] += hr * (1 - math.sin(beta)) + 0.002         # the foot sphere just above the top
    # ---- shaft + handle
    own_mass = float(p["mass"]) - float(p["runner_mass"]) - n * (float(p["rib_mass"]) + float(p["stretcher_mass"])
                                                              + float(p["petal_mass"])) - float(p["strap_mass"])
    root = (f'<freejoint name="{name}_free"/>\n'
            f'  <geom name="{name}_handle" type="capsule" fromto="0 0 {hr:.6g} 0 0 {hl - hr:.6g}" size="{hr:.6g}" '
            f'mass="{own_mass * 0.6:.6g}" rgba="0.15 0.15 0.15 1" {PROP}/>\n'
            f'  <geom name="{name}_shaft" type="capsule" fromto="0 0 {hl - hr:.6g} 0 0 {L + float(p["tip_len"]):.6g}" '
            f'size="{float(p["shaft_r"]):.6g}" mass="{own_mass * 0.4:.6g}" rgba="0.75 0.75 0.78 1" {PROP}/>')
    # ---- runner + stretchers
    kq = 400.0                                               # chosen: the carrier stiffness of the catch law
    zc = float(p["runner_zc"])
    run = (f'<body name="{name}_runner" pos="0 0 {L - d0 - zc:.6g}">\n'
           f'    <joint name="{name}_slide" type="slide" axis="0 0 -1" ref="{q0:.6g}" range="0 {lk["travel"]:.6g}" '
           f'limited="true" stiffness="{kq:g}" springref="{q0:.6g}" damping="{float(p["runner_damping"]):.6g}" '
           f'frictionloss="{float(p["runner_friction"]):.6g}" armature="0.05" solreflimit="0.004 1" '
           f'solimplimit="0.95 0.99 0.001"/>\n'
           f'    <geom name="{name}_runner_g" type="cylinder" size="{rr:.6g} {float(p["runner_hl"]):.6g}" '
           f'mass="{float(p["runner_mass"]):.6g}" rgba="0.1 0.1 0.1 1" {PROP}/>')
    ribs, eq, excl = "", "", f'<exclude body1="{name}" body2="{name}_runner"/>\n'
    rib_joints, petal_bodies, canopy, strap_links = [], [], [], []
    pw, pf, prange = float(p["petal_w"]), float(p["petal_from"]), math.radians(p["petal_range_deg"])
    seg = np.linspace(pf, Lr, 4)
    boxes = []                                               # (centre, half) in the petal frame (= the rib frame)
    for s1, s2 in zip(seg[:-1], seg[1:]):
        w = pw * 0.5 * (s1 + s2) / Lr
        boxes.append(((0.006 + w / 2, 0.0, -0.5 * (s1 + s2)), (w / 2, 0.0008, 0.5 * (s2 - s1))))
    petal_pts = np.array([[c[0] + sx * h[0], 0.0, c[2] + sz * h[2]] for c, h in boxes for sx in (-1, 1) for sz in (-1, 1)])
    N = int(p["strap_links"])
    ll, sw = float(p["strap_len"]) / N, float(p["strap_w"])
    fem = int(round(float(p["female_at"]) / ll)) if p.get("female_root") else max(1, int(round(float(p["female_at"]) / ll)))
    n_pos = 1 if float(p["patch_len"]) <= 0 else int(round(float(p["patch_len"]) / float(p["patch_pitch"]))) + 1
    # closing positions: arc lengths from the root; position 0 = the vertex `fem` (the single snap when patch_len = 0)
    arcs = [fem * ll + k * float(p["patch_pitch"]) for k in range(n_pos)]
    fsite = {}                                               # link index -> site xml
    for k, a_ in enumerate(arcs):
        j = min(max(int(math.ceil(a_ / ll - 1e-9)) - 1, 0), N - 2)
        fsite[j] = fsite.get(j, "") + (f'<site name="{name}_snap_f{"" if k == 0 else k}" pos="0 {a_ - j * ll:.6g} 0" size="0.004" '
                                         f'rgba="0.8 0.8 0.2 1"/>')
    fem_hi = int(math.floor(arcs[-1] / ll + 1e-9))           # the last strap vertex on the receiving zone
    q0s = [float(x) for x in (p["strap_q0"] or [0.0] * N)]
    for i in range(n):
        az = az0 + 2 * math.pi * i / n
        qz = _qaxis([0, 0, 1], az)
        er = np.array([math.cos(az), math.sin(az), 0.0])
        sn, rn, pn = f"{name}_str{i}", f"{name}_rib{i}", f"{name}_petal{i}"
        run += (f'\n    <body name="{sn}" pos="{_f(rr * er[0], rr * er[1], zc)}" quat="{_f(*_qmul(qz, _qaxis([0, 1, 0], psi0)))}">\n'
                f'      <joint name="{sn}_h" type="hinge" axis="0 1 0" ref="{psi0:.6g}" damping="0.0005" armature="5e-5"/>\n'
                f'      <geom name="{sn}_g" type="capsule" fromto="0 0 0 0 0 {b:.6g}" size="0.002" '
                f'mass="{float(p["stretcher_mass"]):.6g}" rgba="0.6 0.6 0.62 1" {STRETCH}/>\n    </body>')
        pet = "".join(f'\n      <geom name="{pn}_g{k}" type="box" pos="{_f(*c)}" size="{_f(*h)}" '
                      f'mass="{float(p["petal_mass"]) / 3:.6g}" rgba="0.1 0.25 0.6 1" {LINK}/>' for k, (c, h) in enumerate(boxes))
        strap = ""
        on_gore = str(p["strap_on"]) == "gore"
        if i == int(p["strap_rib"]):
            sx = 0.0035
            rr_ = p["strap_root_range"] or ([-4.6, 1.45] if on_gore else [-2.97, 0.52])
            if on_gore:                                          # the outer edge of the gore box that spans the station
                sa = float(p["strap_at"])
                c_, h_ = next(((c, h) for c, h in boxes if abs(-c[2] - sa) <= h[2] + 1e-9), boxes[-1])
                sx = c_[0] + h_[0] + 0.001
            root_rng = f' range="{float(rr_[0]):.6g} {float(rr_[1]):.6g}" limited="true"'      # rib: the first link stays on the outer side of its rib
            sk = f' stiffness="{float(p["strap_k"]):.6g}"' if float(p["strap_k"]) > 0 else ""
            for k in reversed(range(N)):
                bn = f"{name}_strap{k}"
                site = fsite.get(k, "")
                if k == N - 1:
                    site += (f'<site name="{name}_snap_m" pos="0 {ll:.6g} 0" size="0.004" rgba="0.8 0.2 0.2 1"/>'
                             f'<site name="{name}_strap_tip" pos="0 {ll:.6g} 0" size="0.001"/>')
                pos = f"{sx:.6g} 0 {-float(p['strap_at']):.6g}" if k == 0 else f"0 {ll:.6g} 0"
                strap = (f'\n      <body name="{bn}" pos="{pos}" quat="{_f(*_qaxis([0, 0, 1], q0s[k]))}">\n'
                         f'        <joint name="{bn}_h" type="hinge" axis="0 0 1" ref="{q0s[k]:.6g}" damping="{float(p["strap_damping"]):.6g}" armature="1e-5"{root_rng if k == 0 else sk}/>\n'
                         f'        <geom name="{bn}_g" type="box" pos="0 {ll / 2:.6g} 0" size="0.0006 {ll / 2 - 0.0005:.6g} {sw / 2:.6g}" '
                         f'mass="{float(p["strap_mass"]) / N:.6g}" rgba="0.05 0.05 0.05 1" {STRAP}/>{site}{strap}\n      </body>')
            strap_links = [f"{name}_strap{k}" for k in range(N)]
            excl += "".join(f'<exclude body1="{name}_strap{k}" body2="{b2}"/>\n' for k in (0, 1) for b2 in (rn, pn))
        ribs += (f'\n  <body name="{rn}" pos="{_f(rt * er[0], rt * er[1], L)}" quat="{_f(*_qmul(qz, _qaxis([0, -1, 0], th0)))}">\n'
                 f'    <joint name="{rn}_h" type="hinge" axis="0 -1 0" ref="{th0:.6g}" damping="0.001" armature="1e-4" limited="true" '
                 f'range="{math.radians(p["closed_rib_deg"] - 1.0):.6g} {th_o + 0.05:.6g}"/>\n'
                 f'    <geom name="{rn}_g" type="capsule" fromto="0 0 0 0 0 {-Lr:.6g}" size="{float(p["rib_r"]):.6g}" '
                 f'mass="{float(p["rib_mass"]):.6g}" rgba="0.6 0.6 0.62 1" {LINK}/>\n'
                 f'    <body name="{pn}" pos="0 0 0">\n'
                 f'      <joint name="{pn}_h" type="hinge" axis="0 0 1" range="{-prange:.6g} {prange:.6g}" limited="true" '
                 f'stiffness="{float(p["petal_k"]):.6g}" springref="0" '
                 f'damping="{float(p["petal_damping"]):.6g}" frictionloss="{float(p["petal_friction"]):.6g}" armature="2e-5"/>{pet}{strap if on_gore else ""}\n    </body>{"" if on_gore else strap}\n  </body>')
        eq += (f'<connect name="{name}_loop{i}" body1="{rn}" body2="{sn}" anchor="0 0 {-a:.6g}" solref="0.004 1" '
               f'solimp="0.95 0.99 0.001"/>\n')
        for part in (rn, pn, sn):
            excl += f'<exclude body1="{name}" body2="{part}"/>\n'
            if part != sn:
                excl += f'<exclude body1="{name}_runner" body2="{part}"/>\n'
        rib_joints.append(f"{rn}_h")
        petal_bodies.append(pn)
        canopy += [rn, pn, sn]
    for k in range(n_pos):
        sfx = "" if k == 0 else str(k)
        eq += (f'<connect name="{name}_snap{sfx}" site1="{name}_snap_m" site2="{name}_snap_f{sfx}" active="false" solref="0.006 1" '
               f'solimp="0.95 0.99 0.001"/>\n')
    velcro = str(p["fastener"]) == "velcro"
    if velcro:                                               # tip-vs-patch collision pair + one lock weld per patch link
        tl = f"{name}_strap{N - 1}"
        for k, j in enumerate(sorted(fsite)):
            excl += (f'<pair name="{name}_velp{k}" geom1="{tl}_g" geom2="{name}_strap{j}_g" condim="3" friction="0.8 0.8 0.005 0.0001 0.0001" '
                     f'solref="0.004 1" solimp="0.95 0.99 0.001"/>\n')
            eq += (f'<weld name="{name}_vel{k}" body1="{tl}" body2="{name}_strap{j}" active="false" '
                   f'solref="0.006 1" solimp="0.95 0.99 0.001"/>\n')
    xml = f'<body name="{name}" pos="{_f(*o)}" quat="{_f(*q)}">\n  {root}\n  {run}\n  </body>{ribs}\n</body>'
    const = {"entity": name, "kind": "umbrella", "parts": [f"{name}_runner", f"{name}_canopy", f"{name}_strap"],
             "mass": float(p["mass"]), "shaft_length": L, "handle": {"z": [0.0, hl], "r": hr},
             "ribs": n, "rib_length": Lr, "rib_az0": az0, "link_a": a, "link_b": b, "notch_r": rt, "runner_r": rr,
             "runner_travel": lk["travel"], "runner_open_z": L - lk["d_open"], "runner_closed_z": L - lk["d_closed"],
             "runner_half_len": float(p["runner_hl"]), "open_rib_deg": float(p["open_rib_deg"]),
             "closed_rib_deg": float(p["closed_rib_deg"]),
             "catch": {"law": "F = -Fc sin(pi q / w) on (0, w); 0 elsewhere", "Fc_N": float(p["catch_N"]),
                       "w_m": float(p["catch_w"]), "friction_N": float(p["runner_friction"])},
             "petal": {"w_hem": pw, "from": pf, "k_Nm_rad": float(p["petal_k"]), "friction_Nm": float(p["petal_friction"]), "range_deg": float(p["petal_range_deg"]),
                       "n_verts_each": int(len(petal_pts))},
             "strap": {"length": float(p["strap_len"]), "width": sw, "links": N, "link_len": ll, "root_rib": int(p["strap_rib"]),
                       "root_station": float(p["strap_at"]), "n_verts": N + 1, "root_on": str(p["strap_on"])},
             "male_snap": N, "female_snap": fem, "patch_verts": [fem, fem_hi],
             "patch": {"from_m": arcs[0], "to_m": arcs[-1], "positions": n_pos, "pitch_m": float(p["patch_pitch"])},
             "snap": {"close_N": float(p["snap_close_N"]), "open_N": float(p["snap_open_N"]),
                      "capture_m": float(p["snap_capture"]), "equality": f"{name}_snap", "fastener": str(p["fastener"]),
                      "debounce_s": float(p["velcro_debounce_s"]) if velcro else 0.0},
             "extra_keys": [f"{name}_runner", f"{name}_ribs", "canopy_verts", "strap_verts", f"{name}_snap"],
             "refs": ["youth / small manual stick umbrella, retail class (8 ribs, ~42 cm rib, 0.25-0.35 kg): estimates",
                      "catch 8 N, snap 15 N close / 12 N open: estimates (task.yaml v1 top_catch_N / snap_close_N)"]}
    out = ObjectParts(name=name, worldbody=xml, equality=eq, contact=excl,
                      entities={name: [name], f"{name}_runner": [f"{name}_runner"], f"{name}_canopy": canopy,
                                f"{name}_strap": strap_links},
                      constants={name: const},
                      hooks=[CatchHook(name, f"{name}_slide", p["catch_N"], p["catch_w"], rib_joints, petal_bodies, petal_pts),
                             SnapHook(name, strap_links, f"{name}_strap{N - 1}", [f"{name}_strap{j}" for j in sorted(fsite)],
                                      p["snap_close_N"], p["snap_open_N"], p["snap_capture"], n_pos=n_pos,
                                      velcro=velcro, debounce_s=p["velcro_debounce_s"])])
    out.object_frames = {name: name, f"{name}_runner": f"{name}_runner"}     # the runner's pose is logged too (z = shaft)
    out.constants[f"{name}_runner"] = {"entity": f"{name}_runner", "kind": "umbrella_runner", "part_of": name,
                                       "half": [rr, rr, float(p["runner_hl"])], "hinge_z": zc, "mass": float(p["runner_mass"])}
    return out
