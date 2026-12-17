"""unwrap_bandage (ADL-060) objects: `s8_bandage_kit`, one builder for the bandage box, its flap, one wrapped bandage
(wrapper, strip, two release-liner tabs). 2026-11-22. Logged objects (rubric names): `box` (the
item's own name), `wrapper`, `bandage` (the strip's pad = its frame), `tab_1` (covers the strip's -x adhesive end),
`tab_2` (the +x end); extra `box_flap_q` (rad, 0 = closed) and `bandage_verts` (6 x 3, the strip's centre line:
0 = -x end, 1 = -x adhesive middle, 2 / 3 = the pad's edges, 4 = +x adhesive middle, 5 = +x end).

BOX (free, 50 g with contents: catalog bandage_box): 66 x 45 x 96 mm standing upright (the 96 x 66 x 45 catalog box on
its end, as Band-Aid boxes stand, flap on top; text.md adaptation), 1.5 mm walls. The other bandages are one rigid
filler block (15 mm thick, up to 75 mm: the top 14 mm of our wrapper stands free for a pinch) leaning back 6 deg like ours, its front face flush with the wrapper's back. The flap (`box_flap`, 1.1 g: 66 x 48 mm of ~350 g/m2 paperboard,
derived) is on a fold hinge at the top back edge (axis -x, q > 0 lifts the front edge; range 0..3.3 rad; dry friction
0.003 N m holds it where it is put, chosen: a paperboard fold) with a 3 mm front lip past the front wall (the tuck
edge a fingertip lifts). Props' contact (a4_props PROP).

WRAPPER (`wrapper` = the back sheet, frame at its centre: x = long axis, z = toward the front sheet): two paper sheets
88 x 40 mm (estimate; 0.3 g each = 88 x 40 mm x ~80 g/m2 paper, derived), 0.6 mm colliders. It stands in the box on its
-x end, leaning back 6 deg on the filler, its top 6 mm above the filler (fingers pinch it there). The front sheet
(`wrapper_front`) is on a fold hinge along the bottom (-x) end (the wrapper's sealed fold: the sheets stay connected;
range 0..3.0 rad, q > 0 opens it outward) and stands 3 mm past the back sheet's top (the pull edge). The PEEL SEAL is
adhesion as a constant material property (audit adhesion_verdict): two jointless patch bodies (`wrapper_sealL`,
`wrapper_sealR`) on the front sheet, each a row of 10 hidden spheres (r 0.95 mm, bridging the 1.9 mm between the
sheets) along a side edge (y = +-18 mm, x = -40 .. +32 mm: the top 12 mm is unsealed, as the real wrapper's pull end),
meeting ONLY the back sheet by explicit object-internal pairs (contype 0 / conaffinity 0), each with a constant-bias
adhesion actuator. Strength (derived): EN 868-5 minimum seal strength for peelable sterile-barrier pouches
1.2 N / 15 mm = 80 N/m; a 90 deg peel across both 4 mm side seals needs F = P x 2 x 4 mm = 0.64 N; the rigid front sheet
lifted at its top edge (lever 91 mm from the fold) against the seal's centroid (lever 40 mm) needs s = F x 91 / 40 =
1.46 N in all, 0.73 N per side. A bottom rail on the back sheet (1.9 mm, part of the back sheet) holds the strip's
lower tab.

STRIP (`bandage`): Band-Aid regular 19 x 76 mm (pack label), 0.4 g (estimate), three rigid parts: the pad 25 mm
(`bandage`, 0.15 g, a 1.6 mm collider: fabric + absorbent pad) and two adhesive ends 25.5 mm (`bandage_m`,
`bandage_p`, 0.125 g each, 1.0 mm colliders) on hinges at the pad's edges (bending: stiffness 5e-5 N m / rad, chosen
so a 25 mm end droops ~0.3 rad when held at the pad, a floppy fabric strip; damping 2e-6, armature 1e-7, range +-3.1).
Each end carries the ADHESIVE as a jointless patch body (`bandage_m_adh`, `bandage_p_adh`): 8 hidden spheres
(r 0.5 mm) on the skin side, conaffinity LINER_BIT (4096): they meet only geoms whose contype has that bit = the tabs
and the strip's own parts (so a strip folded onto itself sticks: X5), never the body, the wrapper or furniture. Strength
(derived as a19_note's rigid strips): release force of a silicone release liner P = 10 N/m (0.25 N / 25 mm; FINAT FTM 10
low-speed release values for silicone liners span ~0.05-1 N / 25 mm: an order-of-magnitude range, the Band-Aid
liner's own value was not found); a tab lifted at its outer end turns about its inner edge (lever w = 29.5 mm) against
the bond's centroid (c = 13.25 mm): s = P b w / c = 10 x 0.019 x 0.0295 / 0.01325 = 0.42 N per end (the 90 deg peel
force F = P b = 0.19 N). margin 0, gap 0.5 mm (a19_note's convention: adheres within the gap, pushes on penetration).

TABS (`tab_1`, `tab_2`, FREE): release liners 29.5 x 19 mm, 0.05 g (estimate), 0.6 mm stand-in (S8 probe: the 30 %
penetration budget needs >= 0.6 mm at sim_dt 0.00025 + Newton), each under one adhesive end and 4 mm past the strip's
end (the grab edge; on the real strip the tabs' grab edges meet over the pad: stand-in, text.md adaptation). They are
held only by the strip's adhesion: "peeled off" is real separation.

Light parts (sheets, strip, tabs) use S8's light-part contact (solref 1 ms, solimp 0.99 0.999, priority 1, solmix 1000)
and need the task's per-task numerics (sim_dt 0.00025, Newton).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv

PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
        'contype="16" conaffinity="17"')
LIGHT = 'condim="4" friction="0.5 0.005 0.0001" solref="0.001 1" solimp="0.99 0.999 0.001" solmix="1000" priority="1"'
LINER_BIT = 4096

KIT = {
    "box": [0.066, 0.045, 0.096], "wall": 0.0015, "mass": 0.050, "filler_d": 0.020, "filler_h": 0.075,
    "flap_mass": 0.0011, "flap_t": 0.001, "lip": 0.003, "flap_friction": 0.003, "flap_damping": 0.001,
    "wrap": [0.088, 0.040], "sheet_t": 0.0006, "sheet_mass": 0.0003, "pull": 0.003, "lean_deg": 6.0,
    "seal_P": 80.0, "seal_w": 0.004, "seal_x": [-0.040, 0.032], "seal_n": 10, "seal_gap": 0.0005,
    "strip": [0.076, 0.019], "pad_l": 0.025, "pad_t": 0.0016, "end_t": 0.0010, "pad_mass": 0.00015,
    "end_mass": 0.000125, "bend_k": 5e-5, "bend_c": 2e-6,
    "tab_t": 0.0006, "tab_mass": 0.00005, "tab_over": 0.004, "liner_P": 10.0, "liner_gap": 0.0005,
    "clear": 0.0003,
    # start offsets (z_w, m): the tabs start 20 um INTO the strip ends (as S8 peel_probe) so the tab-strip contact exists
    # at step 0; starting at 0 mm the 0.42 N adhesion (8400 m/s2 on 0.05 g) shot the tabs through the strip ends and
    # kicked the wrapper over (settle rig: 1.24 mm through at 0, <= 16 um drift at 20 um).
    "settle_dz": {"pad": 0.0, "tab": 2e-5}, "_fixed_wrapper": False,
    # 2026-11-30, opt-in: the sealed side bands as paper walls between the sheets (see the docstring)
    "seal_wall": False, "seal_wall_clear": 0.0003,
    # OPT-IN (2026-12-10): seal_release 1 = each seal segment (patch sphere), once peeled (out of
    # contact with the back sheet for SEAL_RELEASE_S after it had touched), never re-bonds, and a side's adhesion scales
    # with its still-bonded length (EN 868-5 strength is per unit length). A peeled peelable heat seal does not re-stick.
    # -1 = log only (extra/wrapper_seal_n, contacts per side; nothing changed). 0 (default) = old behaviour, no hook:
    # the constant-bias adhesion re-acts on any sphere that touches again, with the side's whole strength on it.
    "seal_release": 0,
    # OPT-IN (2026-12-11): front_h = the front panel's height (m), lower than the box (a dispenser box whose
    # perforated front top is torn away: the wrappers' tops stand free in front); None (default) = a full front wall, as before.
    "front_h": None,
}
SEAL_RELEASE_S = 0.02     # debounce: a side must stay out of contact this long before it counts as peeled
SEAL_REFS = ["EN 868-5 (packaging for terminally sterilized medical devices, heat-sealable pouches): minimum seal "
             "strength 1.2 N / 15 mm",
             "derivation: s = P x 2 w_seal x (top-edge lever 91 mm / seal-centroid lever 40 mm), s8_bandage.py docstring"]
LINER_REFS = ["FINAT FTM 10 (release force, low speed): silicone release liners ~0.05-1 N / 25 mm (order of magnitude; "
              "the bandage liner's own value not found); P = 10 N/m = 0.25 N / 25 mm chosen inside it",
              "derivation as a19_note / e6_yogurt rigid strips: s = P b w / c, s8_bandage.py docstring"]


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat2q(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def _box_inertia(m, hx, hy, hz):
    return (m * (hy * hy + hz * hz) / 3, m * (hx * hx + hz * hz) / 3, m * (hx * hx + hy * hy) / 3)


class BandageLog(Hook):
    """Read-only: the flap angle and the strip's six centre-line landmarks (logged extra)."""

    def __init__(self, box: str, pts: dict):
        self.box, self.pts = box, pts

    def bind(self, model, data) -> None:
        import mujoco
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.box}_flap_hinge")
        self.qa = int(model.jnt_qposadr[j])
        jw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrapper_fold")      # wrapper_fold_q
        self.qw = int(model.jnt_qposadr[jw]) if jw >= 0 else None
        self.ids = [(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b), np.asarray(p, float))
                    for b, p in self.pts]

    def extra(self, model, data) -> dict[str, Any]:
        V = np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ p for b, p in self.ids], np.float32)
        out = {"box_flap_q": float(data.qpos[self.qa]), "bandage_verts": V.reshape(-1)}
        if self.qw is not None:
            out["wrapper_fold_q"] = float(data.qpos[self.qw])
        return out


class SealRelease(Hook):
    """OPT-IN (seal_release 1 / -1): per seal SEGMENT (one patch sphere = 1/n of a side band). A segment that touched the
    back sheet and then has no contact for SEAL_RELEASE_S is peeled for good (mode 1): its explicit pair gets margin -1 m
    (never detected again) and the side's adhesion bias becomes strength x (bonded segments / n), i.e. EN 868-5's force
    per unit seal LENGTH acts only on the still-sealed length. Old model: the side's whole constant force moved onto the
    last touching sphere (1 sphere 4 mm from the fold carried 0.365 N, 1.46 N mm closing torque vs ~0.035 N mm
    of gravity, and zipped the opened sheet shut). Mode -1 logs only. Reads only the wrapper's own seal contacts and
    changes only its own seal pairs / actuators. Logged: extra/wrapper_seal_n (2,) touching, extra/wrapper_seal_rel (2,)
    peeled segments per side."""

    def __init__(self, mode: int):
        self.mode = int(mode)

    def bind(self, model, data) -> None:
        import mujoco
        self.gk, self.act, self.b0, self.pairs = {}, [], [], {}
        for k, sd in enumerate(("L", "R")):
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wrapper_seal{sd}")
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) == b:
                    self.gk[g] = k
            a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"wrapper_seal{sd}_adhesive")
            self.act.append(a)
            self.b0.append(float(model.actuator_biasprm[a, 0]))
        self.gl = sorted(self.gk)
        for g in self.gl:
            self.pairs[g] = [i for i in range(model.npair) if int(model.pair_geom1[i]) == g or int(model.pair_geom2[i]) == g]
        self.pm = {i: float(model.pair_margin[i]) for ps in self.pairs.values() for i in ps}
        self.ns = [sum(1 for g in self.gl if self.gk[g] == k) for k in range(2)]
        self._clear()

    def _clear(self) -> None:
        self.armed = {g: False for g in self.gl}
        self.rel = {g: False for g in self.gl}
        self.t_off = {g: None for g in self.gl}
        self.n = [0, 0]

    def _apply(self, model) -> None:
        if self.mode != 1:
            return
        for g in self.gl:
            for i in self.pairs[g]:
                model.pair_margin[i] = -1.0 if self.rel[g] else self.pm[i]
        for k in range(2):
            nb = sum(1 for g in self.gl if self.gk[g] == k and not self.rel[g])
            model.actuator_biasprm[self.act[k], 0] = self.b0[k] * nb / max(self.ns[k], 1)

    def reset(self, model, data) -> None:
        self._clear()
        self._apply(model)

    def before_step(self, model, data) -> None:
        on = set()
        for i in range(data.ncon):
            c = data.contact[i]
            for gg in (int(c.geom1), int(c.geom2)):
                if gg in self.gk:
                    on.add(gg)
        self.n = [sum(1 for g in on if self.gk[g] == k) for k in range(2)]
        t, ch = float(data.time), False
        for g in self.gl:
            if self.rel[g]:
                continue
            if g in on:
                self.armed[g], self.t_off[g] = True, None
            elif self.armed[g]:
                if self.t_off[g] is None:
                    self.t_off[g] = t
                elif t - self.t_off[g] >= SEAL_RELEASE_S:
                    self.rel[g], ch = True, True
        if ch:
            self._apply(model)

    def extra(self, model, data) -> dict[str, Any]:
        return {"wrapper_seal_n": np.array([float(v) for v in self.n]),
                "wrapper_seal_rel": np.array([float(sum(1 for g in self.gl if self.gk[g] == k and self.rel[g]))
                                              for k in range(2)])}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"armed": [bool(self.armed[g]) for g in self.gl], "rel": [bool(self.rel[g]) for g in self.gl],
                "t_off": [None if self.t_off[g] is None else float(self.t_off[g]) for g in self.gl]}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        if len(state.get("rel") or []) == len(self.gl):
            for j, g in enumerate(self.gl):
                self.armed[g], self.rel[g] = bool(state["armed"][j]), bool(state["rel"][j])
                v = state["t_off"][j]
                self.t_off[g] = None if v is None else float(v)
        self._apply(model)


@register("s8_bandage_kit")
def build_bandage_kit(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**KIT, **{k: v for k, v in (params or {}).items() if k in KIT}}
    P0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    Q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    R0 = _R(Q0)
    X, Y, H = d["box"]
    w = d["wall"]
    HF = H if d["front_h"] is None else float(d["front_h"])           # OPT-IN: front panel height (a dispenser cut-out)
    W = lambda p: P0 + R0 @ np.asarray(p, float)                      # box frame (bottom centre) -> world
    # ---------------- box + flap
    fm = d["flap_mass"]
    yf0 = Y / 2 - w - d["filler_d"]                                   # the filler's front face (box y)
    parts_b = [("floor", (X / 2, Y / 2, w / 2), (0, 0, w / 2)),
               ("front", (X / 2, w / 2, HF / 2), (0, -Y / 2 + w / 2, HF / 2)),
               ("back", (X / 2, w / 2, H / 2), (0, Y / 2 - w / 2, H / 2)),
               ("left", (w / 2, Y / 2 - w, H / 2), (-X / 2 + w / 2, 0, H / 2)),
               ("right", (w / 2, Y / 2 - w, H / 2), (X / 2 - w / 2, 0, H / 2)),
]
    bm = d["mass"] - fm
    Ib = _box_inertia(bm, X / 2, Y / 2, H / 2)
    rgba_b = "0.92 0.92 0.95 1"
    bx = "".join(f'<geom name="{name}_{n}" type="box" size="{fv(s)}" pos="{fv(p)}" mass="0" {PROP} '
                 f'rgba="{"0.97 0.97 0.92 1" if n == "filler" else rgba_b}"/>' for n, s, p in parts_b)
    fl = Y + d["lip"]
    ft = d["flap_t"]
    flap = (f'<body name="{name}_flap" pos="0 {f(Y / 2)} {f(H)}">'
            f'<joint name="{name}_flap_hinge" type="hinge" axis="-1 0 0" range="0 3.3" limited="true" '
            f'frictionloss="{f(d["flap_friction"])}" damping="{f(d["flap_damping"])}" armature="1e-5"/>'
            f'<inertial pos="0 {f(-fl / 2)} {f(ft / 2)}" mass="{f(fm)}" diaginertia="{fv(_box_inertia(fm, X / 2, fl / 2, ft / 2))}"/>'
            f'<geom name="{name}_flapg" type="box" size="{f(X / 2)} {f(fl / 2)} {f(ft / 2)}" pos="0 {f(-fl / 2)} {f(ft / 2)}" '
            f'mass="0" {PROP} rgba="0.85 0.35 0.30 1"/></body>')
    # ---------------- wrapper pose in the box frame: x_w up (leaning back), z_w toward the front, y_w = -x_box
    a = math.radians(d["lean_deg"])
    s_, c_ = math.sin(a), math.cos(a)
    Rbw = np.array([[0, -1, 0], [s_, 0, -c_], [c_, 0, s_]], float)    # columns x_w, y_w, z_w in the box frame
    L, Wd = d["wrap"]
    st = d["sheet_t"]
    gap_in = st / 2 + d["end_t"] + d["tab_t"] + d["clear"]           # back sheet's top face .. front sheet's inner face
    zf_in = st / 2 + gap_in                                           # front sheet inner face (z_w)
    oz = w + (L / 2) * c_ + (st / 2) * s_ + 1e-4
    ez = w + d["filler_h"] * 0.6
    oy = yf0 - (st / 2 + 2e-5 + s_ * (ez - oz)) / c_
    ob = np.array([0.0, oy, oz])
    Rw = R0 @ Rbw
    Qw = _mat2q(Rw)
    # the filler (the other wrappers, leaning back like ours): a block whose front face is the wrapper's back-face
    # plane (20 um off), from 2 mm above the wrapper's bottom up to filler_h above the floor (face-face rest)
    fd = d["filler_d"] * 0.75
    x0 = -L / 2 + 0.002
    x1 = (w + d["filler_h"] - oz) / c_
    fc = ob + Rbw @ np.array([(x0 + x1) / 2, 0.0, -(st / 2 + 2e-5 + fd / 2)])
    bx += (f'<geom name="{name}_filler" type="box" size="{f((x1 - x0) / 2)} {f(X / 2 - w - 0.0005)} {f(fd / 2)}" '
           f'pos="{fv(fc)}" quat="{fv(_mat2q(Rbw))}" mass="0" {PROP} rgba="0.97 0.97 0.92 1"/>')
    Pw = W(ob)
    xml_box = (f'<body name="{name}" pos="{fv(P0)}" quat="{fv(Q0)}"><freejoint name="{name}_free"/>'
               f'<inertial pos="0 0 {f(H / 2)}" mass="{f(bm)}" diaginertia="{fv(Ib)}"/>{bx}{flap}</body>')
    Ww = lambda p: Pw + Rw @ np.asarray(p, float)                     # wrapper frame -> world
    sm = d["sheet_mass"]
    rail_h = gap_in
    zc_seal = st / 2 + gap_in / 2                                     # hinge line / seal sphere centres (z_w)
    rs = gap_in / 2
    sx = np.linspace(d["seal_x"][0], d["seal_x"][1], int(d["seal_n"]))
    ys = Wd / 2 - d["seal_w"] / 2
    lever_top = (L + d["pull"])
    lever_c = float(np.mean(sx)) + L / 2
    F_seal = d["seal_P"] * 2 * d["seal_w"]
    s_seal = F_seal * lever_top / lever_c
    seal_g = d["seal_gap"]
    fl_front = L + d["pull"]
    seal_xml, seal_pairs, seal_specs, acts, ctrl = [], [], [], [], {}
    for side, sy in (("L", ys), ("R", -ys)):
        bn = f"wrapper_seal{side}"
        gn = [f"{bn}{k}" for k in range(len(sx))]
        seal_xml.append(f'<body name="{bn}"><inertial pos="{f(L / 2)} {f(sy)} 0" mass="1e-7" diaginertia="1e-12 1e-12 1e-12"/>'
                        + "".join(f'<geom name="{g}" type="sphere" size="{f(rs)}" pos="{f(x + L / 2)} {f(sy)} 0" '
                                  f'mass="0" contype="0" conaffinity="0" margin="0" gap="{f(seal_g)}" {LIGHT} '
                                  f'rgba="0 0 0 0" group="3"/>' for g, x in zip(gn, sx)) + '</body>')
        seal_pairs += [f'<pair geom1="{g}" geom2="wrapper_back" condim="3" friction="0.5 0.5 0.005 0.0001 0.0001" '
                       f'solref="0.001 1" solimp="0.99 0.999 0.001" margin="0" gap="{f(seal_g)}"/>' for g in gn]
        an = f"wrapper_seal{side}_adhesive"
        acts.append(f'<general name="{an}" body="{bn}" gainprm="0" biastype="affine" biasprm="{f(s_seal / 2)} 0 0" '
                    f'ctrlrange="0 1" ctrllimited="true"/>')
        ctrl[an] = 0.0
        seal_specs.append({"actuator": an, "strength": float(f(s_seal / 2)), "margin": 0.0, "gap": seal_g,
                           "patch_geoms": gn,
                           "patch": {"pos": [round(float(np.mean(sx)), 9), round(float(sy), 9), round(zc_seal, 9)],
                                     "size": [round(float((sx[-1] - sx[0]) / 2 + rs), 9), round(rs, 9), round(rs, 9)]},
                           "peel_N_per_m": d["seal_P"], "seal_width_m": d["seal_w"],
                           "peel_force_N": round(F_seal, 4), "refs": list(SEAL_REFS)})
    wall_xml = ""
    if d["seal_wall"]:
        # a closed peel seal leaves no gap between the sheets along its bands, so the strip / tabs cannot
        # leave sideways (v3: the seal spheres met only the back sheet and the strip slid out through the "sealed"
        # edge). One paper wall per band on the front sheet (moves with it: an opened sheet frees the
        # strip): the seal spheres' span along x, the band's 4 mm across, from the front sheet's inner face to
        # seal_wall_clear above the back sheet (the seal spheres keep the sheet-sheet contact; the wall never props the
        # sheet). Visible, massless, the sheets' own contact (LIGHT, contype 16): it meets the strip and the tabs (and the
        # hand once the sheet is open); never the back sheet (parent-child bodies: MuJoCo filters the contact). No pair,
        # no adhesion (the seal's adhesion actuators act on the seal patch bodies only).
        wc = d["seal_wall_clear"]
        hz = (gap_in - wc) / 2
        x0w, x1w = sx[0] - rs + L / 2, sx[-1] + rs + L / 2
        for side, sy in (("L", ys), ("R", -ys)):
            wall_xml += (f'<geom name="wrapper_wall{side}" type="box" size="{f((x1w - x0w) / 2)} {f(d["seal_w"] / 2)} {f(hz)}" '
                         f'pos="{f((x0w + x1w) / 2)} {f(sy)} {f(gap_in / 2 - hz)}" mass="0" {LIGHT} contype="16" '
                         f'conaffinity="17" rgba="0.93 0.93 0.95 1"/>')
    Is = _box_inertia(sm, fl_front / 2, Wd / 2, st / 2)
    front = (f'<body name="wrapper_front" pos="{f(-L / 2)} 0 {f(zc_seal)}">'
             f'<joint name="wrapper_fold" type="hinge" axis="0 -1 0" range="0 3.0" limited="true" frictionloss="1e-5" '
             f'damping="1e-5" armature="1e-7"/>'
             f'<inertial pos="{f(fl_front / 2)} 0 {f(zf_in + st / 2 - zc_seal)}" mass="{f(sm)}" diaginertia="{fv(Is)}"/>'
             f'<geom name="wrapper_frontg" type="box" size="{f(fl_front / 2)} {f(Wd / 2)} {f(st / 2)}" '
             f'pos="{f(fl_front / 2)} 0 {f(zf_in + st / 2 - zc_seal)}" mass="0" {LIGHT} contype="16" conaffinity="17" '
             f'rgba="0.95 0.95 0.97 0.85"/>' + "".join(seal_xml) + wall_xml + '</body>')
    Iw = _box_inertia(sm, L / 2, Wd / 2, st / 2)
    xml_wrap = (f'<body name="wrapper" pos="{fv(Pw)}" quat="{fv(Qw)}">{"" if d["_fixed_wrapper"] else '<freejoint name="wrapper_free"/>'}'
                f'<inertial pos="0 0 0" mass="{f(sm)}" diaginertia="{fv(Iw)}"/>'
                f'<geom name="wrapper_back" type="box" size="{f(L / 2)} {f(Wd / 2)} {f(st / 2)}" mass="0" {LIGHT} '
                f'contype="16" conaffinity="17" rgba="0.95 0.95 0.97 1"/>'
                f'<geom name="wrapper_rail" type="box" size="0.001 {f(Wd / 2)} {f(rail_h / 2)}" '
                f'pos="{f(-L / 2 + 0.001)} 0 {f(st / 2 + rail_h / 2)}" mass="0" {LIGHT} contype="16" conaffinity="17" '
                f'rgba="0.9 0.9 0.92 1"/>{front}</body>')
    # ---------------- strip (pad + two ends) in the wrapper frame
    SL, SW = d["strip"]
    pl, pt, et = d["pad_l"], d["pad_t"], d["end_t"]
    el = (SL - pl) / 2
    z_back = st / 2
    z_pad = z_back + pt / 2                                            # pad centre (z_w)
    z_mid = z_back + d["tab_t"] + et / 2                               # end segments' mid-plane (z_w)
    Ip = _box_inertia(d["pad_mass"], pl / 2, SW / 2, pt / 2)
    Ie = _box_inertia(d["end_mass"], el / 2, SW / 2, et / 2)
    BITS_S = f'contype="{16 | LINER_BIT}" conaffinity="17"'
    rp = et / 2
    px = np.array([0.0035, 0.010, 0.0165, 0.023]) * (el / 0.0255)
    py = (-0.0055, 0.0055)
    w_lift = el + d["tab_over"]
    c_bond = float(np.mean(px))
    s_liner = d["liner_P"] * SW * w_lift / c_bond
    strip_specs = []
    ends_xml = ""
    for tag, sg in (("m", -1), ("p", 1)):
        bn = f"bandage_{tag}"
        an = f"{bn}_adhesive"
        gn = [f"{bn}_adh{k}" for k in range(len(px) * len(py))]
        spots = [(sg * x, y) for y in py for x in px]
        ends_xml += (f'<body name="{bn}" pos="{f(sg * pl / 2)} 0 {f(z_mid - z_pad)}">'
                     f'<joint name="{bn}_bend" type="hinge" axis="0 1 0" range="-3.1 3.1" limited="true" '
                     f'stiffness="{f(d["bend_k"])}" damping="{f(d["bend_c"])}" armature="1e-7"/>'
                     f'<inertial pos="{f(sg * el / 2)} 0 0" mass="{f(d["end_mass"])}" diaginertia="{fv(Ie)}"/>'
                     f'<geom name="{bn}g" type="box" size="{f(el / 2)} {f(SW / 2)} {f(et / 2)}" pos="{f(sg * el / 2)} 0 0" '
                     f'mass="0" {LIGHT} {BITS_S} rgba="0.86 0.68 0.55 1"/>'
                     f'<body name="{bn}_adh"><inertial pos="{f(sg * c_bond)} 0 0" mass="1e-7" diaginertia="1e-12 1e-12 1e-12"/>'
                     + "".join(f'<geom name="{g}" type="sphere" size="{f(rp)}" pos="{f(x)} {f(y)} 0" mass="0" '
                               f'contype="0" conaffinity="{LINER_BIT}" margin="0" gap="{f(d["liner_gap"])}" {LIGHT} '
                               f'rgba="0 0 0 0" group="3"/>' for g, (x, y) in zip(gn, spots))
                     + '</body></body>')
        acts.append(f'<general name="{an}" body="{bn}_adh" gainprm="0" biastype="affine" biasprm="{f(s_liner)} 0 0" '
                    f'ctrlrange="0 1" ctrllimited="true"/>')
        ctrl[an] = 0.0
        xs_pad = [sg * pl / 2 + sg * x for x in px]                    # patch in the pad (root) frame
        strip_specs.append({"actuator": an, "strength": float(f(s_liner)), "margin": 0.0, "gap": d["liner_gap"],
                            "patch_geoms": gn,
                            "patch": {"pos": [round(float(np.mean(xs_pad)), 9), 0.0, round(z_mid - z_pad, 9)],
                                      "size": [round(float((px[-1] - px[0]) / 2 + rp), 9), round(py[1] + rp, 9),
                                               round(rp, 9)]},
                            "peel_N_per_m": d["liner_P"], "lift_lever_m": round(w_lift, 6), "bond_lever_m": round(c_bond, 6),
                            "peel_force_90deg_N": round(d["liner_P"] * SW, 4), "refs": list(LINER_REFS)})
    Pp = Ww((0, 0, z_pad + d["settle_dz"]["pad"]))
    xml_strip = (f'<body name="bandage" pos="{fv(Pp)}" quat="{fv(Qw)}"><freejoint name="bandage_free"/>'
                 f'<inertial pos="0 0 0" mass="{f(d["pad_mass"])}" diaginertia="{fv(Ip)}"/>'
                 f'<geom name="bandage_padg" type="box" size="{f(pl / 2)} {f(SW / 2)} {f(pt / 2)}" mass="0" {LIGHT} '
                 f'{BITS_S} rgba="0.80 0.62 0.50 1"/>{ends_xml}</body>')
    # ---------------- tabs
    tl = el + d["tab_over"]
    tt = d["tab_t"]
    It = _box_inertia(d["tab_mass"], tl / 2, SW / 2, tt / 2)
    xml_tabs = ""
    for tn, sg in (("tab_1", -1), ("tab_2", 1)):
        pc = Ww((sg * (pl / 2 + tl / 2), 0, z_back + tt / 2 + d["settle_dz"]["tab"]))
        xml_tabs += (f'<body name="{tn}" pos="{fv(pc)}" quat="{fv(Qw)}"><freejoint name="{tn}_free"/>'
                     f'<inertial pos="0 0 0" mass="{f(d["tab_mass"])}" diaginertia="{fv(It)}"/>'
                     f'<geom name="{tn}g" type="box" size="{f(tl / 2)} {f(SW / 2)} {f(tt / 2)}" mass="0" {LIGHT} '
                     f'contype="{16 | LINER_BIT}" conaffinity="17" rgba="0.99 0.99 1 1"/></body>')
    pts = [("bandage_m", (-el, 0, 0)), ("bandage_m", (-el / 2, 0, 0)), ("bandage", (-pl / 2, 0, z_mid - z_pad)),
           ("bandage", (pl / 2, 0, z_mid - z_pad)), ("bandage_p", (el / 2, 0, 0)), ("bandage_p", (el, 0, 0))]
    const = {
        name: {"entity": name, "kind": "bandage_box", "catalog": "bandage_box", "size": [X, Y, H], "mass": d["mass"],
               "joint": f"{name}_flap_hinge", "closed_q": 0.0, "parts": [f"{name}_flap"],
               "flap_hinge_local": [0.0, Y / 2, H], "flap_axis_local": [-1, 0, 0]},
        "wrapper": {"entity": "wrapper", "kind": "bandage_wrapper", "size": [L, Wd], "mass": 2 * sm,
                    "parts": ["wrapper_front", "wrapper_sealL", "wrapper_sealR"], "joint": "wrapper_fold",
                    "adhesion": seal_specs, "pull_edge": d["pull"]},
        "bandage": {"entity": "bandage", "kind": "adhesive_strip", "size": [SL, SW], "pad_length": pl,
                    "mass": d["pad_mass"] + 2 * d["end_mass"],
                    "parts": ["bandage_m", "bandage_p", "bandage_m_adh", "bandage_p_adh"], "adhesion": strip_specs,
                    "landmarks": "extra/bandage_verts (6 x 3): 0 = -x end, 1 = -x adhesive middle, 2 / 3 = pad edges, "
                                 "4 = +x adhesive middle, 5 = +x end", "liner_bit": LINER_BIT},
        "tab_1": {"entity": "tab_1", "kind": "release_liner", "size": [tl, SW, tt], "mass": d["tab_mass"], "covers": "-x end"},
        "tab_2": {"entity": "tab_2", "kind": "release_liner", "size": [tl, SW, tt], "mass": d["tab_mass"], "covers": "+x end"},
    }
    parts = ObjectParts(
        name=name, worldbody=xml_box + xml_wrap + xml_strip + xml_tabs, contact="".join(seal_pairs),
        entities={name: [name, f"{name}_flap"], "wrapper": ["wrapper", "wrapper_front", "wrapper_sealL", "wrapper_sealR"],
                  "bandage": ["bandage", "bandage_m", "bandage_p", "bandage_m_adh", "bandage_p_adh"],
                  "tab_1": ["tab_1"], "tab_2": ["tab_2"]},
        object_frames={name: name, "wrapper": "wrapper", "bandage": "bandage", "tab_1": "tab_1", "tab_2": "tab_2"},
        constants=const, hooks=[BandageLog(name, pts)]
        + ([SealRelease(int(d["seal_release"]))] if int(d.get("seal_release", 0) or 0) != 0 else []))
    parts.actuator = "".join(acts)
    parts.actuator_ctrl = ctrl
    return parts
