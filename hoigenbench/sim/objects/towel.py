"""`towel`: a square cloth lying flat on the table (MuJoCo 2D flex; needs MuJoCo >= 3.16 for table contact).

Prototype (MuJoCo upgrade study). A `flexcomp type="grid" dim="2"` of
count x count vertices (one body + 3 slide joints per vertex, no pinned vertex), inextensible edges (`<edge
equality="true"/>`, the only 2D cloth model that runs under body v3's implicitfast + noslip: continuum `elasticity`
needs integrator discrete or Euler, and discrete rejects noslip). No bending stiffness (a towel drapes; paper or a
stiff garment would need it). Frame = the centre of the cloth on the table top; `ctx.pos` is that point.

Contact: contype 16 / conaffinity 1 (meets the default-bitmask geoms: hands, pads, table, floor, furniture; not the
water, the bottle or the cup). priority 1, the skin's: against the skin the parameters mix, so the skin's own friction
applies (MuJoCo takes the larger friction; contact v3 has no cloth material factor, and a factor < 1 would need
explicit pairs, which flexes do not support); against the table, floor and furniture (priority 0) the cloth's own
`friction` applies (default 0.3: cotton on a wooden top, unverified). Skin friction above cloth-table friction is what
lets a pad drag cloth into a fold. condim 3. selfcollide none (prototype; folding tasks need self-collision, cost not
measured here). Contact and edge impedance are stiff (`contact_solref` / `contact_solimp`, `edge_solref` /
`edge_solimp`): MuJoCo's soft constraints scale with the effective mass, ~0.14 g per vertex here.

Constants: size, count, mass, radius, corner vertex names. Logged object frames: `towel` = the near right corner vertex
(+x, -y: the right hand's), `towel_c1` near left, `towel_c2` far right, `towel_c3` far left.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register

DEFAULTS: dict[str, Any] = {"size": 0.30, "count": 21, "mass": 0.06, "radius": 0.0015, "friction": 0.3,
                            "solref": None, "rgba": (0.85, 0.88, 0.95, 1.0), "priority": 1, "selfcollide": "none",
                            # contact impedance: MuJoCo's soft contacts scale with the effective mass, which for a
                            # 0.14 g cloth vertex makes the default (0.02 1 / 0.9 0.95) a near-zero force (a fingertip
                            # sank 2.3 mm through the cloth at 0.02 N); 2 dt and d 0.99-0.999 give ~1 N at ~0.6 mm
                            "contact_solref": (0.004, 1.0), "contact_solimp": (0.99, 0.999, 0.001),
                            # edge equality (inextensibility): same mass scaling; with the default impedance a 30 cm
                            # towel hanging from a pinch stretched ~1 cm per edge (estimate); the edge does not
                            # inherit the <equality> default (MuJoCo 4.0 modelling guide), so it is set here
                            "edge_solref": (0.004, 1.0), "edge_solimp": (0.99, 0.999, 0.001)}


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


@register("towel")
def build_towel(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    n, L, r = int(p["count"]), float(p["size"]), float(p["radius"])
    sp = L / (n - 1)
    top = float(ctx.table_top_z if ctx.table_top_z is not None else 0.74)
    c = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    c[2] = top + r + 0.0005                      # resting on the top (0.5 mm gap: the first step settles it)
    esr = p.get("solref") or p["edge_solref"]           # "solref": the older name of edge_solref
    edge = f'<edge equality="true" solref="{_f(*esr)}" solimp="{_f(*p["edge_solimp"])}"/>'
    xml = (f'<flexcomp name="{name}" type="grid" dim="2" count="{n} {n} 1" spacing="{_f(sp, sp, sp)}" '
           f'pos="{_f(*c)}" radius="{_f(r)}" mass="{_f(p["mass"])}" rgba="{_f(*p["rgba"])}">{edge}'
           f'<contact condim="3" friction="{_f(p["friction"], 0.005, 0.0001)}" priority="{int(p["priority"])}" '
           f'solref="{_f(*p["contact_solref"])}" solimp="{_f(*p["contact_solimp"])}" '
           f'contype="16" conaffinity="1" selfcollide="{p["selfcollide"]}"/></flexcomp>')
    # MuJoCo orders a flexcomp grid with x outermost, from the minimum corner: vertex k = ix * n + iy (3.14 and 4.0.1)
    corners = {name: (n - 1) * n, f"{name}_c1": 0, f"{name}_c2": n * n - 1, f"{name}_c3": n - 1}
    frames = {k: f"{name}_{v}" for k, v in corners.items()}
    verts = [f"{name}_{i}" for i in range(n * n)]
    constants = {name: {"entity": name, "kind": "cloth", "size": L, "count": n, "mass": float(p["mass"]),
                        "radius": r, "friction": float(p["friction"]), "corners": frames, "flex": name}}
    return ObjectParts(name=name, worldbody=xml, entities={name: verts}, object_frames=frames, constants=constants)
