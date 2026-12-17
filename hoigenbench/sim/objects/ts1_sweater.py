"""`ts1_folded_cloth`: a folded garment stack (2026-11-22; take_out_sweater). NEW builder: a4_flex.py
and a32_cloth.py are not edited; this module calls a32_cloth (base a4_cloth, shape "folds") and adds the grid topology
to the constants.

Why a new type:
- a32_cloth on a4_cloth is the only cloth builder with cloth-cloth contact (`cloth_contact`, conaffinity 17), which a
  folded stack needs (without it the layers fall through each other: A32 F3).
- its constants carry no triangle list, and hoigenbench/taskkit/cloth.py (footprint, faces) needs "faces" or "grid".
  This builder adds topology "grid", grid [nx, ny] and the faces (a4_flex.grid_tris order, k = ix * ny + iy).

Folding (a4_flex.fold, unchanged). A second crease through a two-layer stack CROSSES the layers there (fold() keeps every
crease row in place, so the outer layer's crease strip passes through the inner one's): with cloth contact on, the
4-layer 0.60 x 0.64 double fold blows up on the first steps (a rig run: vertices 6 cm below the drawer floor in 0.1 s).
A letter fold avoids it when each flap ends one cell short of the far crease (both creases then lie on bare cells):
the default here, a 25 x 8 cell sheet (1/30 m x 4 cm cells, 0.833 x 0.32 m) folded at cells 8 and 17 = a 0.30 x 0.32 m
three-layer stack whose two long sides are creases (rig runs: rests, 2.6 mm RMS settle).

Layer thickness: flex radius 3 mm (a 6 mm bulky knit layer; estimate, a sweater knit is ~1-6 mm thick) with the layers
6.5 mm apart (fold_lift), so the 3-layer stack is ~2 cm thick (a folded sweater is 2-5 cm: estimate). The rig needs it:
a finger (rig: a 0.6 mm plate, a fingernail stand-in) slides under the stack's crease only when the contact normal at its
tip is steeper than the skin friction cone (atan 1.0 = 45 deg); with a 1.5 mm radius the tip meets the crease vertex at
~39 deg, the vertex sticks to the tip and the crease buckles up (runs t1, t2, u1, u2); at 3 mm it is ~55 deg and both
sides slide on (run u3: 16 vertices on each plate, stack RMS change 5.7 mm).

Params: every a32_cloth / a4_cloth key (defaults below are the take_out_sweater sweater's), plus
  edge_solimp   None (default: a4_flex's inextensible edges, the XML is unchanged) | [d0, d1, width_m]: the edge
                constraint's impedance (2026-11-26). A knit stretches; a4_flex's edges (0.99 0.999
                0.001) measure 7.7 kN/m per unit strain in a strip pull, 7-160x a weft knit's initial modulus
                (48-1131 N/m, Kim, Inui & Takatera, KES tensile at 0-2.5 %), and the flat stack then acts as a slab
                (no buckling under a 45 N edge push). [0.7, 0.99, 0.007] measures 130 N/m at <= 1 % and 17 % at 490 N/m
                (cotton jersey ~21 % at 500 gf/cm, Ramaiah): a soft start that locks, like a knit. Opt-in, this
                builder only.
  self_friction None (default: the XML is unchanged) | mu: CLOTH-ON-CLOTH sliding friction
                (2026-11-26). MuJoCo gives a flex ONE friction triple (mjModel.flex_friction, nflex x 3) and
                <contact><pair> names geoms only, so the only engine route to a separate self-contact value is the
                contact PRIORITY rule (mj_contactParam: the higher priority side's friction / solref / solimp / condim
                are copied; equal priority = max friction). With self_friction set: the flex friction becomes mu and
                its priority drops 1 -> -1, so (a) cloth on cloth = mu, (b) skin (priority 1) on cloth = the skin's
                value as before (was max(skin, 0.3) = the skin's), (c) cloth on a priority-0 geom = THAT GEOM's
                friction. `support_geoms` (geom names) then get `friction` (the cloth-on-support value, 0.3 here) as
                their sliding friction at bind; they must be priority 0, so skin on them is still the skin's value
                and a rigid priority-0 pair keeps max(a, b). A priority-0 geom that is NOT listed meets the cloth
                with its own friction (1.0 for furniture). Needs `support_geoms`.
  support_geoms []: see self_friction.
Constants: a32_cloth's, plus topology "grid", grid, faces, arena_mb (param `arena_mb`, default 512: read by scene.py's
opt-in arena rule; with cloth contact next to the body the default arena overflowed), ts1 {...}.
"""
from __future__ import annotations

from .a32_cloth import build_a32_cloth
from .a4_flex import EDGE, cloth_params, grid_tris
from .base import BuildContext, Hook, ObjectParts, register

ARENA_MB = 512                                         # MB of MuJoCo arena the scene needs (scene.py opt-in)
CW = 1.0 / 30                                          # m, cell across (25 cells: 8 + 9 + 8)
DEFAULTS = {"base": "a4_cloth", "gamma": 1.0, "cloth_contact": True, "kind": "sweater", "size": [25 * CW, 0.32],
            "count": [26, 9], "mass": 0.35, "friction": 0.3, "shape": "folds", "radius": 0.003, "fold_lift": 0.0065,
            "folds": [{"p": [-0.15, 0.0], "d": [0, 1], "angle_deg": 180}, {"p": [0.15, 0.0], "d": [0, -1], "angle_deg": 180}],
            "rgba": [0.55, 0.35, 0.60, 1.0]}


class SupportFrictionHook(Hook):
    """Sets the sliding friction of the named priority-0 geoms to the cloth-on-support value (once, at
    bind; never changed during an episode). The cloth flex has priority -1, so these geoms' friction is what the cloth
    feels on them; skin (priority 1) still wins against them."""

    def __init__(self, name: str, geoms: list[str], mu: float):
        self.name, self.geoms, self.mu = name, list(geoms), float(mu)

    def bind(self, model, data) -> None:
        import mujoco
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, self.name)
        if fid < 0 or int(model.flex_priority[fid]) != -1:
            raise RuntimeError(f"ts1_folded_cloth {self.name!r}: flex missing or its priority is not -1")
        for g in self.geoms:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gid < 0:
                raise KeyError(f"ts1_folded_cloth {self.name!r}: support geom {g!r} not in the model")
            if int(model.geom_priority[gid]) != 0:
                raise ValueError(f"ts1_folded_cloth {self.name!r}: support geom {g!r} must have priority 0")
            model.geom_friction[gid, 0] = self.mu


PRIO = 'priority="1"'


@register("ts1_folded_cloth")
def build_ts1_folded_cloth(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    es = p.get("edge_solimp")
    sf, sg = p.get("self_friction"), list(p.get("support_geoms") or [])
    parts = build_a32_cloth(name, {k: v for k, v in p.items()
                                   if k not in ("arena_mb", "edge_solimp", "self_friction", "support_geoms")}, ctx)
    c = parts.constants[name]
    if sf is None and sg:
        raise ValueError("ts1_folded_cloth support_geoms needs self_friction")
    if sf is not None:                                     # cloth-on-cloth friction of its own, opt-in
        sf, mu = float(sf), float(p["friction"])
        if not (sf > 0.0 and sg and p.get("cloth_contact")):
            raise ValueError("ts1_folded_cloth self_friction needs a value > 0, cloth_contact and support_geoms")
        old = f'friction="{mu:g} 0.005 0.0001"'
        if parts.worldbody.count(PRIO) != 1 or parts.worldbody.count(old) != 1:
            raise RuntimeError("ts1_folded_cloth: expected one priority and one friction string in the flex XML")
        parts.worldbody = parts.worldbody.replace(PRIO, 'priority="-1"').replace(old, f'friction="{sf:g} 0.005 0.0001"')
        parts.hooks.append(SupportFrictionHook(name, sg, mu))
        c["self_friction"] = {"cloth_cloth": sf, "cloth_support": mu, "support_geoms": sg, "flex_priority": -1,
                              "rule": "flex friction = cloth_cloth, priority -1; listed priority-0 geoms get "
                                      "cloth_support at bind; skin (priority 1) keeps its own value on both"}
    if es is not None:                                     # extensible (knit) edges, opt-in
        d0, d1, w = (float(v) for v in es)
        if not (0.0 < d0 <= d1 < 1.0 and w > 0.0):
            raise ValueError("ts1_folded_cloth edge_solimp must be [d0, d1, width] with 0 < d0 <= d1 < 1, width > 0")
        if parts.worldbody.count(EDGE) != 1:
            raise RuntimeError("ts1_folded_cloth: expected one a4_flex EDGE string in the flex XML")
        parts.worldbody = parts.worldbody.replace(EDGE, f'equality="true" solref="0.004 1" solimp="{d0:g} {d1:g} {w:g}"')
        c["edge_solimp"] = [d0, d1, w]
    q = cloth_params({k: v for k, v in p.items() if k not in ("base", "gamma", "cloth_contact", "edge_solimp",
                                                           "self_friction", "support_geoms")})
    nx, ny = q["count"]
    c["builder"] = "ts1_folded_cloth"
    c["arena_mb"] = float(p.get("arena_mb", ARENA_MB))     # scene.py opt-in: cloth contact overflows the default arena
    c["topology"] = "grid"
    c["grid"] = [nx, ny]
    c["faces"] = grid_tris(nx, ny).tolist()
    c["ts1"] = {"stack_size": [0.30, 0.32] if p.get("folds") == DEFAULTS["folds"] else None,
                "layers": 1 + len(p.get("folds") or []),
                "note": "letter fold, both long sides creases; each flap one cell short of the far crease (fold() "
                        "crosses layers at a crease that a flap edge reaches)"}
    return parts
