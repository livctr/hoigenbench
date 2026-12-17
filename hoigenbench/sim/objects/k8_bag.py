"""k8_lip_bag: a flat plastic bag whose back panel runs `lip` m past the front panel's open edge (a "lip" bag, as bread,
produce and wicket bags are made), MuJoCo >= 4.0.1 2D flex (2026-11-21).

Why (tasks/scoop_litter/source/feasibility.md): a4_bag's envelope has both panels ending at the same
edge, and its film has no film-film contact (contype 16 / conaffinity 1), so the two panels of a flat bag lie in one
plane and every pad that touches the mouth touches both: no hand can take one panel and open the bag. Film self-contact
costs 185-205 ms/step on a 9 x 13 bag (18 000 contacts at 50 iterations) and real hands open bags by skin
adhesion, which the audit forbids on the hand. A lip bag exposes ONE layer at the mouth: a gather pinch on the lip
lifts the back panel alone and the front panel hangs away from it, so the mouth opens by gravity, by contact only.

Geometry (bag frame, as a4_bag envelope): x across (-W/2 .. W/2), y from the bottom seam (0) to the back panel's edge
(L); back panel at z 0, front panel at z = 2 mm, ending at y = L - lip; the side seams (ix = 0, nx - 1, y <= L - lip)
and the bottom seam (iy = 0) are shared vertices; above the side seams the lip's sides are free. Rows are uniform
(dy = L / (ny - 1)); `lip` is rounded to whole rows. Contact, edge and mass parameters are a4_bag's (a4_flex._flex_xml).
Regions: rim_back (the lip's free edge), rim_front (the front panel's open edge), rim (both), lip (the back panel's
rows above the front edge), bottom, back, front. object_frame: always on (the back panel's centre vertex body), so the
audit attributes every vertex body to the bag. Logged: extra/<name>_verts (VertsHook).
"""
from __future__ import annotations

import numpy as np

from .a4_flex import VertsHook, _check_version, _flex_xml, _pose, _rot, bag_params, grid_tris
from .base import BuildContext, ObjectParts, register


def lip_bag_points(p: dict) -> tuple[np.ndarray, np.ndarray, dict, int]:
    (W, L), (nx, ny) = p["size"], p["count"]
    g = 0.002
    dy = L / (ny - 1)
    n_lip = max(1, int(round(float(p.get("lip", 0.03)) / dy)))
    jf = ny - 1 - n_lip                                  # the front panel's top row
    xs, ys = np.linspace(-W / 2, W / 2, nx), np.linspace(0, L, ny)
    pts = [[x, y, 0.0] for x in xs for y in ys]          # back: k = ix * ny + iy
    idx_front = {}
    for i in range(nx):
        for j in range(jf + 1):
            if i in (0, nx - 1) or j == 0:
                idx_front[(i, j)] = i * ny + j           # seams: shared with the back panel
            else:
                idx_front[(i, j)] = len(pts)
                pts.append([xs[i], ys[j], g])
    tb = grid_tris(nx, ny)
    tf = []
    for i in range(nx - 1):
        for j in range(jf):
            a, b = idx_front[(i, j)], idx_front[(i + 1, j)]
            c, d = idx_front[(i + 1, j + 1)], idx_front[(i, j + 1)]
            tf += [(a, c, b), (a, d, c)]
    tris = np.vstack([tb, np.array(tf, int)])
    rim_back = [i * ny + ny - 1 for i in range(nx)]
    rim_front = [idx_front[(i, jf)] for i in range(nx)]
    regions = {"rim_back": rim_back, "rim_front": rim_front, "rim": sorted(set(rim_back + rim_front)),
               "lip": sorted(i * ny + j for i in range(nx) for j in range(jf + 1, ny)),
               "bottom": [i * ny for i in range(nx)], "back": list(range(nx * ny)),
               "front": sorted(set(idx_front.values()))}
    return np.array(pts, float), tris, regions, n_lip


@register("k8_lip_bag")
def build_k8_lip_bag(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    _check_version("k8_lip_bag")
    p = bag_params({**params, "style": "envelope"})
    pts, tris, regions, n_lip = lip_bag_points({**p, "lip": params.get("lip", 0.03)})
    o, q = _pose(ctx, params)
    pw = o + _rot(q, pts) + np.array([0, 0, float(p["radius"])])
    nx, ny = p["count"]
    const = {"entity": name, "kind": params.get("kind", "bag"), "flex": name, "style": "lip_envelope",
             "size": p["size"], "count": p["count"], "lip": n_lip * p["size"][1] / (ny - 1), "mass": float(p["mass"]),
             "regions": regions, "rest_points": pts.tolist(), "parts": []}
    return ObjectParts(name=name, worldbody=_flex_xml(name, pw, tris, p), entities={name: []},
                       constants={name: const}, hooks=[VertsHook(name)],
                       object_frames={name: f"{name}_{(nx // 2) * ny + ny // 2}"})
