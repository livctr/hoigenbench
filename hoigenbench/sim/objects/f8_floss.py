"""Floss dispenser with a cuttable floss strand on the shared stress-driven fracture law (2026-11-22).

`f8_floss_dispenser` = the task's `a4_hinged` dispenser (v2 thin flip cap) + the floss of the floss-cut rigs
(tasks/floss_cut/source/feasibility.md):
  * floss = f8_strand.strand_chain (1 cm rigid bead cells, PTFE tape stand-in r 0.6 mm, REAL mass 1.31 mg / cell = the floss
    tape's 131 tex, `linear_density`; earlier it was 18.1 mg = 14x too heavy) with the
    opt-in LIMP bond (lig_ring 0.1) on _f7_fracture.FractureHook: it parts only where the cutter's contact pressure on its
    fibers exceeds the sourced PTFE strength (25 MPa, Roechling Fibracon PTFE TDS, ASTM D4894);
  * the floss's own stiff contact impedance (beads, tip capsule, fibers: solref 0.5 ms, solimp 0.99 0.999; priority 3 / 2;
    d 0.95 lets pads pass through a 0.018 g cell) and a numerical floor on the bead balls' rotational armature
    (1e-8 kg m^2) (a free chain of 0.02 g beads spins up without it) and a BENDING damping on every intact bond's
    ball (`bend_damping`, 2e-4 N m s / rad per 1 cm joint: a NUMERICAL REGULARISER of the 1 cm bead discretisation, ~1700x
    the material value (<= 1.2e-7: Kawabata 2HB / PTFE tan delta), standing in for the real tape's FLAT contact in a
    pinch (a one-bead POINT pinch on rigid 1 cm cells rattles / creeps); 2026-11-22; a sweep at REAL mass
    (feasibility notes): without it the 2 cm tail slips out of the pinch before the cut; 1e-4 cuts but drops the
    piece; 2e-4 is the smallest value that cut AND held to the rig's end on both plans; the clamped-piece drape reaches the
    undamped chain's rest shape): the post-cut
    loss of the piece in earlier rigs is a WHIP of the near-undamped limp chain (rig floor 1e-6): after the cut the hand
    decelerates, the free cut end flails at 3-33 m/s and rattles the pinched bead out of the pads; with 1e-4 the piece
    stays in the pinch to the end. The hook zeroes it on a separated interface (no force across the cut);
  * spool stand-in: the strand's root rides a slide on the FEED line through the exit (frictionloss = the pay-out drag),
    the stored floss lies straight behind the exit on that line in a hidden duct (contype 64: meets floss beads only) that
    carries its weight; the pull is then an axial slide with no corner (a 90 deg corner at the exit cogs 1 cm cells);
  * the spool housing shields the stored floss: `FlossSpool` (Hook) reads the spool slide and lets a bead meet the world
    (conaffinity 64 -> 65, and shows it) only once it has passed the exit; stored beads meet only their duct and are not
    drawn. It writes nothing but those beads' collision bits and rgba alpha; it never moves anything;
  * cutter = a steel tab at the task's cutter_local (blade geom: contype 32, meets fibers only), edge 20 um (W).
Logged: extra/floss_verts ((n_cells + 1) x 3: interface anchors, the last = the free end; a vertex still behind the exit is
reported AT the exit), extra/floss_paid (spool travel, m), the hook's extra/floss_cut_*.
Params: a4_hinged's params + `floss` {length 0.80, spacing 0.01, radius 0.0006, linear_density 1.31e-4 (kg/m; `density`
is a legacy override of the bead density), tail_out 0.02,
payout_force_N 0.3, feed_dir [0.25, 0, 0.37] (item frame: the plan's pull line), sigma 2.5e7, kappa 2.2e10,
lig_ring 0.1, edge_width 2e-5, cut_dir_deg 70, duct_gap 0.002, duct_solref 0.002, duct_mu 0.05,
bend_damping 2e-4, bend_friction 0 (opt-in), slot_len 0.006, slot_gap 0.0002, anvil {on, x0_gap, x1_gap, mu}}.
KNOWN LIMITS (feasibility notes): the 2 cm tail starts straight along the feed line, so with the cap closed it
pokes through the cap plate (visual only: beads do not meet dispenser geoms); the hidden duct extends store length behind
the exit (through the table at rest: its beads meet nothing but the duct); paid-out beads meet the anvil but no other
dispenser geom (they pass through the deck / cap).
Thumb anvil: floss-side copies of the deck top and the near wall between the exit and the cutter, where the holding
thumb pins the floss before the cut (constants floss.anvil_local, thumb_pin_local).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ._f7_fracture import Blade, FractureHook
from .a4_props import build_a4_hinged
from .base import BuildContext, Hook, ObjectParts, register
from .f8_strand import strand_chain

AFF_IN, AFF_OUT = 64, 65      # stored bead: duct only; paid-out bead: duct + body / furniture (bit 1)
# kg/m, sourced: expanded-PTFE dental floss tape, US 5,518,012 (W. L. Gore, "Expanded PTFE floss material", 1996) worked
# examples 1 / 3 / 4: 131 / 137 / 128 tex at 1.0-1.2 mm x 69-91 um, 1.34-1.67 g/cc (Example 1 taken; the claimed range is
# 80-450 tex). Cross-check: the task's 1.4 mm x 60 um tape at virgin PTFE 2.17 g/cc (Roechling TDS) = 182 tex.
LIN_FLOSS = 1.31e-4
TIP_MASS = 1e-8              # kg, the tip capsule's own mass (< 1 % of a real 1.3 mg cell; the bead carries the cell mass)


def _fv(v) -> str:
    return " ".join(f"{float(x):.7g}" for x in np.ravel(v))


def _quat_x_to(u: np.ndarray) -> np.ndarray:
    """wxyz of the shortest rotation taking +x to unit u."""
    x = np.array([1.0, 0.0, 0.0])
    c = float(np.dot(x, u))
    ax = np.cross(x, u)
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 0, 0, 1.0])
    th = math.atan2(s, c)
    return np.concatenate([[math.cos(th / 2)], math.sin(th / 2) * ax / s])


class FlossSpool(Hook):
    """Spool housing + vertex log. Reads the spool slide and the cell frames; writes only the beads' collision bits
    and rgba alpha (a stored bead meets nothing but its duct)."""

    def __init__(self, name: str, bodies: list[str], spool: str, pitch: float, store: float, exit_local, tip_geom: str,
                 balls: list[str] | None = None, bend_friction: float = 0.0, frac=None):
        self.name, self.bodies, self.spool, self.pitch, self.store = name, bodies, spool, pitch, store
        self.balls, self.bend_friction, self.frac = list(balls or []), float(bend_friction), frac
        self.exit_local = np.asarray(exit_local, float)
        self.tip_geom = tip_geom

    def bind(self, model, data) -> None:
        self.base = model.body(self.name).id
        self.qa = int(model.jnt_qposadr[model.joint(self.spool).id])
        self.cells = [model.body(b).id for b in self.bodies[1:]]
        self.beads = [model.geom(f"{b}_bead").id for b in self.bodies[1:]]
        self.tipg = model.geom(self.tip_geom).id if self.tip_geom else -1
        self.alpha = [float(model.geom_rgba[g, 3]) for g in self.beads]
        self.n = len(self.cells)
        # MuJoCo's broadphase filters body pairs by the per-body OR of the geoms' bits, fixed at compile time (beads
        # compiled as stored = 64): include bit 1 so a paid-out bead (geom bits 65) can meet the body (the geom bits gate)
        for b in self.cells:
            model.body_conaffinity[b] |= AFF_OUT
        # opt-in `bend_friction` (N m): the floss's bending HYSTERESIS as a dry friction moment on each intact bond's
        # ball dofs (Kawabata pure-bending 2HB form, rate-independent); zeroed on a separated interface (no moment across
        # the cut). Written here (bind / before_step) because it is a per-dof model field, only on the floss's own joints.
        self.ball_dofs = [[int(model.jnt_dofadr[model.joint(j).id]) + i for i in range(3)] for j in self.balls]
        self._fric_set(model)

    def _gate(self, model, data) -> None:
        q = float(data.qpos[self.qa])
        for k, g in enumerate(self.beads):
            out = (k + 0.5) * self.pitch + q > self.store
            model.geom_conaffinity[g] = AFF_OUT if out else AFF_IN
            model.geom_rgba[g, 3] = self.alpha[k] if out else 0.0
        if self.tipg >= 0:
            model.geom_conaffinity[self.tipg] = AFF_OUT if self.n * self.pitch + q - self.pitch > self.store else AFF_IN

    def _fric_set(self, model) -> None:
        if self.bend_friction <= 0.0:
            return
        sep = tuple(getattr(self.frac, "sep", [])) if self.frac is not None else ()
        if sep == getattr(self, "_sep_last", None):
            return
        self._sep_last = sep
        for k, dofs in enumerate(self.ball_dofs):
            v = 0.0 if (k < len(sep) and sep[k]) else self.bend_friction
            for i in dofs:
                model.dof_frictionloss[i] = v

    def reset(self, model, data) -> None:
        self._gate(model, data)
        self._sep_last = None
        self._fric_set(model)

    def before_step(self, model, data) -> None:
        self._gate(model, data)
        self._fric_set(model)

    def extra(self, model, data) -> dict[str, Any]:
        q = float(data.qpos[self.qa])
        ex = data.xpos[self.base] + data.xmat[self.base].reshape(3, 3) @ self.exit_local
        V = np.zeros((self.n + 1, 3))
        for k, b in enumerate(self.cells):
            V[k] = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array([k * self.pitch, 0.0, 0.0])
            if k * self.pitch + q < self.store:
                V[k] = ex
        b = self.cells[-1]
        V[self.n] = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array([self.n * self.pitch, 0.0, 0.0])
        return {"floss_verts": V.reshape(-1), "floss_paid": q}

    def get_state(self, model, data) -> dict[str, Any]:
        return {}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self._gate(model, data)


@register("f8_floss_dispenser")
def build_f8_floss_dispenser(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = dict(params)
    fl = dict(p.pop("floss", None) or {})
    out = build_a4_hinged(name, p, ctx)
    c: dict[str, Any] = out.constants[name]
    exit_l = np.asarray(c["exit_local"], float)
    cut_l = np.asarray(c["cutter_local"], float)
    L, pitch = float(fl.get("length", 0.80)), float(fl.get("spacing", 0.01))
    N = int(round(L / pitch))
    R = float(fl.get("radius", 0.0006))
    # 2026-11-22: the strand's MASS PER LENGTH is the real floss's. `linear_density`
    # (kg/m) sets the round stand-in's bead density (the contact radius R stays); the old `density` 1600 on the round
    # r 0.6 mm section gave 1.81e-5 kg per 1 cm cell, ~14x the tape. `density` stays as an explicit legacy override.
    lin = float(fl.get("linear_density", LIN_FLOSS))
    dens = float(fl["density"]) if "density" in fl else lin / (math.pi * R * R)
    tail = float(fl.get("tail_out", 0.02))
    pay = float(fl.get("payout_force_N", 0.3))
    sigma, kappa = float(fl.get("sigma", 2.5e7)), float(fl.get("kappa", 2.2e10))
    ring = float(fl.get("lig_ring", 0.1))
    W = float(fl.get("edge_width", 2e-5))
    U = np.asarray(fl.get("feed_dir", [0.25, 0.0, 0.37]), float)
    U = U / np.linalg.norm(U)
    store = L - tail
    q = _quat_x_to(U)
    root = exit_l - store * U
    pre = f"{name}_fl"
    tip = f"{name}_fl_tip"
    tipcap = f"{name}_fl_tipcap"
    TIPG = (f'<geom name="{tipcap}" type="capsule" fromto="{(N - 1) * pitch + 0.0015:.6g} 0 0 {N * pitch - R:.6g} 0 0" '
            f'size="{R}" mass="{TIP_MASS:.3g}" condim="4" friction="1 0.01 0.001" solref="0.0005 1" solimp="0.99 0.999 0.001" '
            f'priority="3" solmix="10" contype="0" conaffinity="{AFF_IN}" rgba="0.95 0.95 0.9 1"/>')
    sx, ifs, bodies, info = strand_chain(pre, tip, name, root, q, length=L, radius=R, n_cells=N, density=dens, sigma=sigma,
                                         kappa=kappa, rgba=(0.95, 0.95, 0.9, 1), fiber_solref=0.0005, lig_ring=ring,
                                         fiber_r_frac=1.0 - ring - 0.02, bead_aff=AFF_IN, tip_geoms=TIPG)
    # the floss's own stiff contact impedance (beads priority 3, fibers 2: theirs win against skin / blade)
    sx = re.sub(r'(<geom name="[^"]*_bead"[^>]*?)solref="[^"]*" solimp="[^"]*"', r'\1solref="0.0005 1" solimp="0.99 0.999 0.001" priority="3"', sx)
    sx = re.sub(r'(<geom name="[^"]*_f\d"[^>]*?)solimp="[^"]*"', r'\1solimp="0.99 0.999 0.001"', sx)

    bend_c = float(fl.get("bend_damping", 2e-4))

    def _floor(mt):                                  # rotational armature floor + bending damping on the bead balls
        s = mt.group(0)
        a = max(float(re.search(r'armature="([^"]*)"', s).group(1)), 1e-8)
        d = max(float(re.search(r'damping="([^"]*)"', s).group(1)), bend_c)
        s = re.sub(r'armature="[^"]*"', f'armature="{a:.6g}"', s)
        return re.sub(r'damping="[^"]*"', f'damping="{d:.6g}"', s)
    sx = re.sub(r'<joint name="[^"]*_b" type="ball"[^>]*/>', _floor, sx)
    i0 = sx.index(">") + 1
    spool = f"{name}_spool"
    sx = sx[:i0] + (f'<joint name="{spool}" type="slide" axis="1 0 0" range="0 {store - 0.01:.4g}" frictionloss="{pay}" '
                    f'damping="0.01" armature="1e-4"/><inertial pos="0 0 0" mass="2e-5" diaginertia="1e-10 1e-10 1e-10"/>') + sx[i0:]
    # hidden straight feed duct behind the exit on the feed line (4 walls; meets floss beads only)
    gap = R + float(fl.get("duct_gap", 0.002))
    dsol, dmu = float(fl.get("duct_solref", 0.002)), float(fl.get("duct_mu", 0.05))
    Rq = np.array([[1 - 2 * (q[2] ** 2 + q[3] ** 2), 2 * (q[1] * q[2] - q[0] * q[3]), 2 * (q[1] * q[3] + q[0] * q[2])],
                   [2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[1] ** 2 + q[3] ** 2), 2 * (q[2] * q[3] - q[0] * q[1])],
                   [2 * (q[1] * q[3] - q[0] * q[2]), 2 * (q[2] * q[3] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)]])
    duct = ""
    for i, (sz, p_) in enumerate([([store / 2, 0.001, gap + 0.002], [0, gap + 0.001, 0]),
                                  ([store / 2, 0.001, gap + 0.002], [0, -gap - 0.001, 0]),
                                  ([store / 2, gap + 0.002, 0.001], [0, 0, gap + 0.001]),
                                  ([store / 2, gap + 0.002, 0.001], [0, 0, -gap - 0.001])]):
        cpos = exit_l - U * (store / 2 + 0.003) + Rq @ np.array(p_)
        duct += (f'<geom name="{name}_duct{i}" type="box" size="{_fv(sz)}" pos="{_fv(cpos)}" quat="{_fv(q)}" contype="64" '
                 f'conaffinity="0" condim="3" friction="{dmu} 0.005 0.0001" priority="4" solref="{dsol} 1" group="3" '
                 f'rgba="0.5 0.5 0.5 0.0" mass="0"/>')
    # the exit SLOT: the duct's last `slot_len` before its mouth is narrow ACROSS the floss's sweep plane (item y,
    # clearance slot_gap per side; the z walls keep the duct's clearance, so the floss can still bend down onto the deck
    # at the exit). It fixes the floss's lateral place at the exit, as the dispenser's exit slot does (in the
    # 2 mm duct the floss wandered 2 mm across and slid off the thumb).
    sl_len, sl_gap = float(fl.get("slot_len", 0.006)), R + float(fl.get("slot_gap", 0.0002))
    if sl_len > 0:
        for i, sg in enumerate((1.0, -1.0)):
            cpos = exit_l - U * (0.003 + sl_len / 2) + Rq @ np.array([0.0, sg * (sl_gap + 0.0005), 0.0])
            duct += (f'<geom name="{name}_slot{i}" type="box" size="{sl_len / 2:.5g} 0.0005 {gap + 0.002:.5g}" pos="{_fv(cpos)}" '
                     f'quat="{_fv(q)}" contype="64" conaffinity="0" condim="3" friction="{dmu} 0.005 0.0001" priority="4" '
                     f'solref="{dsol} 1" group="3" rgba="0.5 0.5 0.5 0.0" mass="0"/>')
    # hidden tail rest (contype 64: meets floss beads only) under the tail out of the exit, on its gravity side at rest
    # (the strand's bond holds its straight compiled shape against gravity only to ~10 deg over 2 cm: the taskcheck null
    # run without it drooped the tail 9.4 deg); the stand-in for the deck / cap the real tail lies on
    zw = np.array([0.0, 0.0, 1.0])
    nd = -(zw - float(zw @ U) * U)
    if np.linalg.norm(nd) > 1e-6:
        nd = nd / np.linalg.norm(nd)
        yax = np.cross(-nd, U)
        Rl = np.stack([U, yax, -nd], 1)
        ql = np.zeros(4)
        import mujoco as _mj
        _mj.mju_mat2Quat(ql, Rl.reshape(-1))
        lc = exit_l + U * (tail / 2) + nd * (R + 0.0002 + 0.0005)
        duct += (f'<geom name="{name}_tailrest" type="box" size="{tail / 2 + 0.004:.5g} 0.003 0.0005" pos="{_fv(lc)}" '
                 f'quat="{_fv(ql)}" contype="64" conaffinity="0" condim="3" friction="0.3 0.005 0.0001" priority="4" '
                 f'solref="{dsol} 1" group="3" rgba="0.5 0.5 0.5 0.0" mass="0"/>')
    # 2026-11-22: the THUMB ANVIL, where the holding hand's thumb pins the floss before the cut (the human strategy of
    # the rigs: pin the floss at the dispenser so the pull loads the cutter, not the spool). With the cap open
    # the floss leaves the exit and is pressed flat by the thumb onto the deck top, into the corner with the near block's
    # far wall, between the exit and the cutter (x from exit + 1 mm to cutter - 3 mm). The anvil is the floss-side copy of
    # those two real surfaces (deck top strip + wall strip above the deck; contype 64 like the duct: they meet floss beads
    # only, since the dispenser's own PROP geoms (contype 16) never meet the beads); the wall copy sits 0.2 mm inside the
    # real wall so the floss on the exit line (y 0.0075, r 0.6 mm) clears it at rest. Params floss.anvil {on, x0_gap,
    # x1_gap}; constants anvil_local (box centre / half sizes) and thumb_pin_local (the point on top of the pinned floss).
    an = dict(fl.get("anvil", {}) or {})
    deck = next((pp for pp in p["base"]["parts"] if pp.get("name") == "deck"), None)
    blk = next((pp for pp in p["base"]["parts"] if pp.get("name") == "body"), None)
    anvil_c = None
    if bool(an.get("on", True)) and deck is not None and blk is not None:
        zd = float(deck["pos"][2]) + float(deck["size"][2])             # deck top (0.010)
        ye = float(deck["pos"][1]) - float(deck["size"][1])             # deck near edge = the near block's far wall (0.007)
        zb = float(blk["pos"][2]) + float(blk["size"][2])               # near block top (0.015)
        ax0 = float(exit_l[0]) + float(an.get("x0_gap", 0.001))
        ax1 = float(cut_l[0]) - float(an.get("x1_gap", 0.003))
        axc, axh = 0.5 * (ax0 + ax1), 0.5 * (ax1 - ax0)
        yw = float(exit_l[1]) - R - 0.0001                              # wall copy face (0.0068)
        AV = (f'contype="64" conaffinity="0" condim="3" friction="{float(an.get("mu", 0.2))} 0.005 0.0001" priority="4" '
              f'solref="0.0005 1" solimp="0.99 0.999 0.001" group="3" rgba="0.5 0.5 0.6 0.0" mass="0"')
        # 5 mm / 4 mm deep (inside the deck / the near block): a pressed 0.018 g bead cannot be pushed through (a
        # 1 mm plate let the thumb push the floss through it)
        duct += (f'<geom name="{name}_anvil" type="box" size="{axh:.5g} 0.004 0.0025" pos="{axc:.5g} {ye + 0.004:.5g} '
                 f'{zd - 0.0025:.5g}" {AV}/>'
                 f'<geom name="{name}_anvil_wall" type="box" size="{axh:.5g} 0.002 {0.5 * (zb - zd):.5g}" '
                 f'pos="{axc:.5g} {yw - 0.002:.5g} {0.5 * (zb + zd):.5g}" {AV}/>')
        anvil_c = {"deck": {"center": [axc, ye + 0.004, zd - 0.0025], "half": [axh, 0.004, 0.0025]},
                   "wall": {"center": [axc, yw - 0.002, 0.5 * (zb + zd)], "half": [axh, 0.002, 0.5 * (zb - zd)]},
                   "thumb_pin_local": [axc, float(exit_l[1]), zd + 2 * R], "press_dir_local": [0.0, 0.0, -1.0],
                   "x_range": [ax0, ax1]}
    # the cutter: a steel tab (blade geom, meets fibers only) at cutter_local, cutting direction cut_dir_deg in x-z
    cda = math.radians(float(fl.get("cut_dir_deg", 70.0)))
    cdir = np.array([math.cos(cda), 0.0, math.sin(cda)])
    bq = np.array([math.cos(-cda / 2), 0, math.sin(-cda / 2), 0])
    blade = (f'<geom name="{name}_cutter" type="box" size="0.0015 0.006 0.00015" pos="{_fv(cut_l - 0.0015 * cdir)}" '
             f'quat="{_fv(bq)}" mass="0.0005" contype="32" conaffinity="0" condim="3" friction="0.6 0.005 0.0001" '
             f'solref="0.002 1" rgba="0.75 0.75 0.8 1"/>')
    i = out.worldbody.rindex("</body>")
    # the floss's own group: a fixed body `floss` (the audit groups objects by body subtree, rules 3f / hidden colliders)
    # holding the hidden duct + tail rest (they touch only the floss) and the strand; the cutter stays the dispenser's
    # (a blade on another object: a tool)
    out.worldbody = out.worldbody[:i] + blade + f'<body name="floss">{duct}{sx}</body>' + out.worldbody[i:]
    hook = FractureHook("floss", ifs, [Blade(body=name, geoms=[f"{name}_cutter"], p0=(cut_l - [0, 0.006, 0]).tolist(),
                                             p1=(cut_l + [0, 0.006, 0]).tolist(), cut_dir=cdir.tolist(), edge_width=W)],
                        kappa=kappa, delta=float(fl.get("width", 0.0014)) / 4)
    spool_hook = FlossSpool(name, bodies, spool, pitch, store, exit_l, tipcap, balls=[i_.ball for i_ in ifs],
                            bend_friction=float(fl.get("bend_friction", 0.0)), frac=hook)
    out.hooks = list(out.hooks) + [spool_hook, hook]
    out.entities["floss"] = bodies[1:]
    # `floss` FIRST among the logged objects (the audit's grouping claims body subtrees in object order; the floss tree
    # hangs inside the dispenser's); frame = the root body (spool end: still at rest; every cell frame is the strand
    # frame, origin at the root, so a tail cell's frame swings)
    out.object_frames = {"floss": "floss", **{k: v for k, v in out.object_frames.items() if k != "floss"}}
    out.constants["floss"] = {
        "builder": "f8_floss_dispenser", "dispenser": name, "length": L, "spacing": pitch, "n_verts": N + 1,
        "radius": R, "tail_out": tail, "bend_damping": bend_c, "bend_friction": float(fl.get("bend_friction", 0.0)), "payout_force_N": pay, "feed_dir_local": U.tolist(), "store_m": store,
        "cell_mass_kg": info["cell_mass"], "linear_density_kg_m": lin, "spool_joint": spool, "cell_bodies": bodies[1:], "anvil_local": anvil_c,
        "fracture": {"model": "bonded strand lattice, blade-pressure criterion (_f7_fracture.py, f8_strand.py, f8_floss.py)",
                     "n_cells": N, "pitch": pitch, "cell_bodies": list(bodies),
                     "interfaces": [i_.key for i_ in ifs], "n_ligaments": [4] * len(ifs), "lig_pitch": float(fl.get("width", 0.0014)) / 4,
                     "sigma_ptfe_Pa": sigma, "kappa_N_m3": kappa, "cut_dir_local": cdir.tolist(),
                     "blades": [{"body": name, "geoms": [f"{name}_cutter"], "edge_width": W}],
                     "log_keys": ["floss_cut_intact", "floss_cut_sep", "floss_cut_p", "floss_cut_F", "floss_verts", "floss_paid"],
                     "labels": {"sigma_ptfe": "sourced: Roechling Fibracon PTFE virgin technical data sheet (ASTM D4894), "
                                              "tensile strength 25 N/mm2 (tasks/floss_cut/source/feasibility.md)",
                                "edge_width": "chosen (sharp steel tab)", "kappa": "chosen (numerical; not in the criterion)",
                                "pitch": "chosen"}},
        "labels": {"sigma": "sourced: Roechling Fibracon PTFE virgin TDS (ASTM D4894) 25 N/mm2 (tasks/floss_cut/source/feasibility.md)",
                   "radius": "estimate (PTFE tape 1.4 mm x 60 um, round stand-in)",
                   "linear_density": "sourced: ePTFE dental floss 131 tex (US 5,518,012 Example 1; Examples 1/3/4 128-137 "
                                     "tex); sets the round bead's density (an earlier density of 1600 on r 0.6 mm was "
                                     "14x too heavy)",
                   "payout_force_N": "estimate", "kappa": "chosen (numerical)", "edge_width": "chosen (sharp tab)",
                   "bend_damping": "chosen: NUMERICAL regulariser of the 1 cm bead discretisation, ~1700x the material "
                                   "value (sourced bending losses <= 1.2e-7 N m s/rad per bond: Kawabata 2HB, PTFE tan delta"
                                   "), standing in for the tape's flat contact in a pinch vs the beads' point pinch; "
                                   "smallest value of the real-mass sweep that cut and held on both rig plans "
                                   "(2026-11-22; tasks/floss_cut/source/feasibility.md)",
                   "bend_friction": "opt-in, default 0: sourced FORM of the floss's bending hysteresis (Kawabata KES-FB2 "
                                    "2HB 0.02-0.12 gf cm/cm on the 0.14 cm tape -> HB <= 8.2e-7 N m per bond)",
                   "feed_dir": "chosen: the plan's pull line (spool stand-in)",
                   "anvil": "chosen: where the holding thumb pins the floss, deck top + near wall between exit and "
                            "cutter (floss-side copies of the real surfaces)"}}
    c["builder"] = "f8_floss_dispenser"
    return out
