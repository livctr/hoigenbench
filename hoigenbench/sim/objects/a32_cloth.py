"""`a32_cloth`: a cloth flex (`cloth_graded`, or `a4_cloth` when the task needs its hanging loop) with two
build-time object parameters the base builders lack. 2026-11-15 (from a cloth screen of rigs).
cloth_graded.py and a4_flex.py are not edited: this module calls their builders and post-processes the parts.

**gamma (vertex damping, 1/s; default 1.0, chosen).** Each vertex body's three slide dofs get damping
c_k = gamma x m_k (N s/m), m_k = the vertex body's own mass, so every vertex feels -gamma m_k v_k. It stands in for
the air drag and internal friction that an edge-only flex under the body's standard solver lacks: without it a draped
towel kicked 0.1 m/s still swings at 2.5 cm/s after 8 s (screen runs); with gamma 1/s it is still (v60
0.004 m/s at 8 s). Check (estimate): at 0.5 m/s it decelerates the cloth by ~5 % of g
against ~2 % from quadratic air drag on a flat 140 g towel (0.5 rho Cd A v^2, Cd ~1.2, A 0.15 m^2), and its terminal
velocity g / gamma = 9.8 m/s is above the real flat-towel value (~3.6 m/s), so it never exceeds real drag above
~1.4 m/s. One value for every cloth task unless a rig justifies another; never changed during an episode.
Implementation: MuJoCo 4.0.1's compiler refuses `damping` on a flex vertex body's joints ("flex vertex/node body ...
cannot have joint damping; use flex elasticity or edge damping instead"; edge damping damps stretch only, and the
elasticity route needs the unvalidated deformable mode), so the hook writes model.dof_damping for the cloth's OWN vertex
dofs once at bind (after compile, before reset; the same on every bind), which is exactly how the screen's rigs applied
it. It touches no other dof and changes nothing during the episode.

**cloth_contact (bool; default false).** The base builders give the flex contype 16 / conaffinity 1, and 16 & 1 = 0,
so a cloth never touches itself or another cloth (selfcollide does nothing; a half fold's top layer fell
through the bottom one, stack 22.5 -> 2.0 mm). true sets conaffinity 17 (= 16 | 1): the flex then also
collides with itself (selfcollide "auto" is forced) and with other cloth, and with nothing else it did not touch
before (the half fold holds, ratio 0.536). Cost ~3.5x (47 vs 13.6 ms/step on a 0.46 x 0.28 m towel) and a
4-layer throw overflowed a 400 MB arena (fold_blanket), so use it only where the rubric depends on folds or
layers.

Params: every key of the base builder, plus
  base            "cloth_graded" (default) | "a4_cloth"
  gamma           1.0 (1/s; chosen)
  cloth_contact   false
  edge_solimp     None (default: the base's inextensible edges, XML unchanged) | [d0, d1, width_m] (2026-11-26;
                  base a4_cloth only: cloth_graded has its own `edge_solimp` key and is passed through).
                  The edge constraint's impedance, as ts1_folded_cloth's: a soft start that locks, for
                  KNITS. Edge stiffness scales with the vertex mass, so the value is set per cloth from a strip pull
                  against a sourced fabric range. Do not use it for wovens or films.
Constants: the base's, plus a32 = {gamma, cloth_contact, contype, conaffinity, damping_rule}.
Logged frame (base a4_cloth only; cloth_graded has its own): `<name>` = the vertex body at the grid centre
(regions["centre"]), so that the cloth is a logged object: the audit then groups its vertex bodies (flexcomp names
them <name>_<k>) as one object, and taskcheck's rest check covers it.
"""
from __future__ import annotations

from typing import Any

from .base import BuildContext, Hook, ObjectParts, register

BASES = ("cloth_graded", "a4_cloth")
GAMMA_DEFAULT = 1.0                       # 1/s, chosen (cloth screen)
BITS_OFF = 'contype="16" conaffinity="1"'
BITS_ON = 'contype="16" conaffinity="17"'


class VertexDampingHook(Hook):
    """Sets dof_damping = gamma x m_k on the slide dofs of flex `name`'s own vertex bodies (once, at bind)."""

    def __init__(self, name: str, gamma: float):
        self.name, self.gamma = name, float(gamma)
        self.dofs: list[int] = []

    def bind(self, model, data) -> None:
        import mujoco
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, self.name)
        if fid < 0:
            raise KeyError(f"a32_cloth: flex {self.name!r} not in the model")
        va, vn = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
        self.dofs = []
        for b in {int(x) for x in model.flex_vertbodyid[va:va + vn] if int(x) > 0}:
            da, dn = int(model.body_dofadr[b]), int(model.body_dofnum[b])
            if dn != 3:
                raise ValueError(f"a32_cloth {self.name!r}: vertex body {b} has {dn} dofs, expected 3 slide joints")
            for j in range(da, da + dn):
                model.dof_damping[j] = self.gamma * float(model.body_mass[b])
                self.dofs.append(j)


@register("a32_cloth")
def build_a32_cloth(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = dict(params or {})
    base = str(p.pop("base", "cloth_graded"))
    gamma = float(p.pop("gamma", GAMMA_DEFAULT))
    cc = bool(p.pop("cloth_contact", False))
    if base not in BASES:
        raise ValueError(f"a32_cloth base must be one of {BASES}, not {base!r}")
    if gamma < 0:
        raise ValueError("a32_cloth gamma must be >= 0")
    if cc:
        p["selfcollide"] = "auto"
    es = p.pop("edge_solimp", None) if base == "a4_cloth" else None
    if base == "cloth_graded":
        from .cloth_graded import build_cloth_graded as fn
    else:
        from .a4_flex import build_a4_cloth as fn
    parts = fn(name, p, ctx)
    if es is not None:                                     # extensible (knit) edges, opt-in, base a4_cloth
        from .a4_flex import EDGE
        d0, d1, w = (float(v) for v in es)
        if not (0.0 < d0 <= d1 < 1.0 and w > 0.0):
            raise ValueError("a32_cloth edge_solimp must be [d0, d1, width] with 0 < d0 <= d1 < 1, width > 0")
        if parts.worldbody.count(EDGE) != 1:
            raise RuntimeError("a32_cloth: expected one a4_flex EDGE string in the flex XML")
        parts.worldbody = parts.worldbody.replace(EDGE, f'equality="true" solref="0.004 1" solimp="{d0:g} {d1:g} {w:g}"')
    field = "deformable" if base == "cloth_graded" else "worldbody"
    xml = getattr(parts, field)
    if xml.count(BITS_OFF) != 1:
        raise RuntimeError(f"a32_cloth: expected one '{BITS_OFF}' in the {base} flex, found {xml.count(BITS_OFF)}")
    if cc:
        setattr(parts, field, xml.replace(BITS_OFF, BITS_ON))
    if base == "a4_cloth" and name not in parts.object_frames:
        centre = int(parts.constants[name]["regions"]["centre"][0])
        parts.object_frames[name] = f"{name}_{centre}"
    if gamma > 0:
        parts.hooks.append(VertexDampingHook(name, gamma))
    c: dict[str, Any] = parts.constants.setdefault(name, {})
    c["builder"] = "a32_cloth"
    c["base_builder"] = base
    c["a32"] = {"gamma": gamma, "cloth_contact": cc, "contype": 16, "conaffinity": 17 if cc else 1,
                "damping_rule": "dof_damping = gamma * vertex body mass on the cloth's own slide dofs (set at bind)",
                "source": "cloth parameter screen (gamma: chosen; cloth contact)"}
    if cc:
        c["selfcollide"] = "auto"
    if es is not None:
        c["edge_solimp"] = [float(v) for v in es]
    return parts
