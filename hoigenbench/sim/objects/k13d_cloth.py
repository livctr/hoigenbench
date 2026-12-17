"""`k13d_woven_cloth`: a foldable woven cloth (2026-12-08). NEW builder, opt-in: a32_cloth.py and
cloth_graded.py are not edited; this module calls a32_cloth (base cloth_graded) and adds the arena size to the constants.

Why a new type: a fold needs three things at once and no existing type gives all three:
- cloth-cloth contact (a32_cloth `cloth_contact`: without it the layers fall through each other);
- in-plane shear (cloth_graded `shear: "woven"`: with the default shear-rigid mesh a lifted flap stands as a stiff
  arch and drags the layer under it: lower layer dragged 4-9 cm on every fold);
- a larger MuJoCo arena (scene.py reads constants[<name>]["arena_mb"]; with cloth contact next to the body the default
  63 MB overflows in the carry). Only ts1_folded_cloth set it, and that type is a4_cloth-based (rigid).

Params: every a32_cloth / cloth_graded key; defaults here: base cloth_graded, cloth_contact true, shear "woven"
(shear_stiffness: cloth_graded's sourced terry value), gamma 1/s, selfcollide "auto", refine [] (a uniform mesh of
`coarse` m), plus
  arena_mb   1500 (MB; the rig value for the same towel; chosen)
Constants: a32_cloth's / cloth_graded's (faces, rest_size, landmarks c00 c10 c01 c11 hem_*), plus builder, arena_mb.
"""
from __future__ import annotations

from .a32_cloth import build_a32_cloth
from .base import BuildContext, ObjectParts, register

ARENA_MB = 1500
DEFAULTS = {"base": "cloth_graded", "gamma": 1.0, "cloth_contact": True, "shear": "woven", "selfcollide": "auto",
            "refine": []}


@register("k13d_woven_cloth")
def build_k13d_woven_cloth(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DEFAULTS, **(params or {})}
    arena = float(p.pop("arena_mb", ARENA_MB))
    if p["base"] != "cloth_graded":
        raise ValueError("k13d_woven_cloth: base must be cloth_graded (the woven shear mode lives there)")
    parts = build_a32_cloth(name, p, ctx)
    c = parts.constants[name]
    c["builder"] = "k13d_woven_cloth"
    c["arena_mb"] = arena
    return parts
