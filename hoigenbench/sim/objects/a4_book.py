"""`a4_book`: a hardcover book whose page block bends, with a bookmark between two of its leaf groups
(tasks/open_book, ADL-029).

The pages are the deformable here. MuJoCo 3.14 has no working thin-shell model next to body v3's solver (2D flex falls
through the table on 3.14; on 4.0.1 it runs but has no bending stiffness), so
the page block is discretised the way a cable is: each group of leaves is a chain of rigid segments joined by elastic
hinges whose stiffness is the group's paper bending stiffness (a 1D plate model across the page width; bending along
the spine is not represented). The covers are 2 mm greyboard and are rigid boards.

Structure (book frame: origin at the centre of the closed book's bottom face, +x from the spine to the fore-edge, +y
from the tail to the head, +z up; the scene's yaw turns it). The root free body `<name>` is the spine: a 2 mm board
along the spine edge. Every other element is a child of the spine on its own hinge, all on ONE axis along y at the
spine edge of the page block and the closed book's mid-height (a hardcover's flexible spine lets each half lie flat;
one shared axis keeps the opened stack in the right order: the front cover lands at the bottom of the left stack).
Elements, top to bottom: e0 the front board, e1..eN the leaf groups (e1 = the first pages); the back board is rigid
with the spine.
Each leaf group has `segments` rigid segments across its width; segment s+1 hangs on segment s by an elastic hinge
(stiffness k_bend, spring reference 0 = flat, damping d_bend). Children never collide with their parent (MuJoCo's
parent filter), so the spine board does not touch the elements and a segment does not touch its own neighbour; every
other pair of the book's geoms collides (contype 16 / conaffinity 17: also the body, furniture and other props).

The bookmark is a separate free body (`<bookmark>` object: tasks/open_book's task.yaml names it), a thin card lying
between leaf group e_k and e_(k+1) (k = `bookmark_after`), sticking out of the fore-edge; it is held only by friction
under the weight of the groups above it.

Numbers (V = number seen at the source):
  trim 152.4 x 228.6 mm (6 x 9 in, the catalog's book_hardcover; standard trim size) with 200 leaves (400 pages):
      leaf caliper 0.12 mm (estimate between Holmen BOOK 80 g/m2 123-154 um and BOOK Fine 70 g/m2 95 um, V), 80 g/m2
      (V for the grade) -> page block 24 mm, 0.557 kg (derived), split into N = 8 groups of 25 leaves (chosen).
  boards 2.0 mm greyboard, 1260 g/m2 (Eska datasheet, V), 158 x 235 mm (3 mm squares, estimate) -> 0.047 kg each
      + 5 g covering (estimate); spine board 2 mm, 0.010 kg (estimate). Book total ~0.67 kg (catalog 0.65 kg).
  paper bending stiffness per unit width D = 0.22 mN m across the grain (derived from 80 g/m2 office paper, ISO
      2493-1 bending resistance 65 mN CD, Mondi MMBLOOM datasheet V; the conversion is an estimate); a group of n
      leaves that slide on each other bends with n D (estimate: no glue between leaves). Hinge stiffness of a segment
      joint k_bend = n D L / a, with L the leaf length along the spine and a the segment length (the discrete beam).
  paper-paper friction 0.7 (Alarcon et al. 2016 PRL 116:015502 Fig. 3, kinetic 0.73, V; static not found, estimate);
      skin-paper friction is the skin's own (contact v3 priority 1); the table's 1.0 wins against the book (max rule).
  binding: spine hinges frictionloss 0.004 N m and damping 0.002 N m s (estimates: a sewn binding holds a page group
      where it is put but does not resist a finger), range -5..185 deg (open flat = 180), the elastic hinges damping
      0.0005 N m s (estimate). The back board is rigid with the spine (a jointless child body): the book opens from its
      front, lying on its back; a free spine that bisects the two halves was tried first and threw the lower half over
      when the upper half landed (rig 2026-11-14), so it was dropped.
  bookmark 51 x 152 mm (2 x 6 in, a common size, estimate), 0.4 mm (estimate; 255-315 g/m2 card is 0.28-0.37 mm,
      ALGRO datasheet V), 2.0 g (255 g/m2 x area, derived), lying across the page and sticking out 35 mm past the
      fore-edge (estimate; see a4_bookmark for why the fore-edge and not the head).

Logged: object frame `<name>` (the spine body: its z is the book's up when closed), entities `<name>_spine`,
`<name>_front`, `<name>_g1`..`<name>_gN`, `<name>_back` (each element's bodies); the hook writes per frame
extra/<name>_hinge (N + 1 spine-hinge angles, rad, e0..eN; 0 = closed, pi = turned over to the left) and
extra/<name>_bend (N x (segments - 1) elastic-hinge angles, rad). Constants: kind "book", trim, thickness, n_groups,
leaves_per_group, elements (names / entities in e-order), bookmark_after, axis (origin + direction in the book frame),
k_bend, D_paper, mass.

params: n_groups (8), segments (2), leaves (200), caliper, trim [W, L], board [W, L, t], bookmark_after (5),
frictionloss, damping, friction. `on_table` puts the closed book's bottom face on the table.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register

DEFAULTS = {
    "trim": [0.1524, 0.2286],          # V-standard: 6 x 9 in trim (x = width spine->fore-edge, y = length)
    "leaves": 200,                     # estimate: 400 pages (the catalog's ~400-page book)
    "caliper": 0.00012,                # estimate (Holmen book papers 95-154 um, V)
    "gsm": 80.0,                       # V-grade: 80 g/m2 book paper
    "n_groups": 8,                     # chosen
    "segments": 2,                     # chosen: rigid segments per leaf group across its width
    "board": [0.158, 0.235, 0.002],    # V (2 mm greyboard, Eska) / estimate (3 mm squares)
    "board_gsm": 1260.0,               # V: Eska 2.0 mm greyboard
    "cover_extra_kg": 0.005,           # estimate: covering cloth / paper per board
    "spine_mass": 0.010,               # estimate
    "D_paper": 0.22e-3,                # derived/estimate: N m (per unit width), across the grain
    "friction": 0.7,                   # V-cit kinetic 0.73 (Alarcon 2016); static estimate
    "frictionloss": 0.004,             # estimate: binding friction per spine hinge (N m)
    "damping": 0.002,                  # estimate: N m s
    "bend_damping": 0.0005,            # estimate: N m s
    "bookmark_after": 5,               # chosen: between group 5 and 6 (page 250 of 400)
    "open_limit_deg": 185.0,           # estimate: an element turns from 0 (closed) to at most 185 deg (open flat = 180)
}
CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
BITS = 'contype="16" conaffinity="17"'
PAPER_RGBA = "0.96 0.94 0.88 1"
BOARD_RGBA = "0.20 0.28 0.45 1"


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def book_params(params: dict | None) -> dict:
    p = dict(DEFAULTS)
    p.update(params or {})
    return p


def layout(p: dict, bookmark_t: float = 0.0) -> dict:
    """Element heights (book frame, closed). bookmark_t: the gap the bookmark leaves under the groups above it."""
    Wp, Lp = p["trim"]
    Wb, Lb, tb = p["board"]
    N = int(p["n_groups"])
    n_leaf = int(p["leaves"]) // N
    tg = n_leaf * float(p["caliper"])
    k = int(p["bookmark_after"])
    z = tb                                            # top of the back board
    groups_bottom_up = []
    for j in range(N, 0, -1):                         # e_N (last pages) at the bottom ... e_1 on top
        groups_bottom_up.append((j, z, z + tg))
        z += tg
        if j == k:                                    # opt-in (a page clip): the clip's upper leg over group k
            z += float(p.get("clip_upper_t", 0.0))
        if j == k + 1:                                # the bookmark lies on top of group k + 1, under group k
            z += bookmark_t
    front = (z, z + tb)
    H = z + tb
    return {"Wp": Wp, "Lp": Lp, "Wb": Wb, "Lb": Lb, "tb": tb, "N": N, "n_leaf": n_leaf, "tg": tg, "k": k,
            "groups": {j: (z0, z1) for j, z0, z1 in groups_bottom_up}, "front": front, "back": (0.0, tb), "H": H,
            "x_s": -Wp / 2, "z_s": H / 2, "bm_z": groups_bottom_up[N - (k + 1)][2] if k < N else None}


class BookHook(Hook):
    def __init__(self, name: str, hinge_joints: list[str], bend_joints: list[str]):
        self.name, self.hj, self.bj = name, hinge_joints, bend_joints

    def bind(self, model, data) -> None:
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.h_adr = np.array([model.jnt_qposadr[jid(n)] for n in self.hj], int)
        self.b_adr = np.array([model.jnt_qposadr[jid(n)] for n in self.bj], int)

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_hinge": np.array(data.qpos[self.h_adr], np.float64),
                f"{self.name}_bend": np.array(data.qpos[self.b_adr], np.float64)}


@register("a4_book")
def build_a4_book(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = book_params(params)
    bm_t = float(p.get("bookmark_thickness", 0.0004))
    L = layout(p, bm_t)
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    Wp, Lp, Wb, Lb, tb, N, S = L["Wp"], L["Lp"], L["Wb"], L["Lb"], L["tb"], L["N"], int(p["segments"])
    x_s, z_s = L["x_s"], L["z_s"]
    seg_w = Wp / S
    m_board = float(p["board_gsm"]) / 1000 * Wb * Lb + float(p["cover_extra_kg"])
    m_group = float(p["gsm"]) / 1000 * Wp * Lp * L["n_leaf"]
    D_group = L["n_leaf"] * float(p["D_paper"])
    k_bend = D_group * Lp / seg_w
    common = f'{CONTACT} {BITS} friction="{float(p["friction"]):.6g} 0.01 0.001" group="0"'
    lim = float(p["open_limit_deg"]) * np.pi / 180
    jcommon = (f'type="hinge" axis="0 -1 0" range="-0.0873 {lim:.6g}" limited="true" '
               f'frictionloss="{float(p["frictionloss"]):.6g}" damping="{float(p["damping"]):.6g}"')
    hinge_joints, bend_joints, entities, elements = [], [], {}, []

    def board(ename, z0, z1, jn):
        bn = f"{name}_{ename}"
        zc = (z0 + z1) / 2 - z_s
        entities[bn] = [bn]
        elements.append({"element": ename, "entity": bn, "z": [z0, z1]})
        if jn is None:                                # the back board: a jointless child of the spine (rigid with it;
            jline = ""                                # a separate body, so the leaf groups, its siblings, collide with it)
        else:
            hinge_joints.append(jn)
            jline = f'  <joint name="{jn}" {jcommon}/>\n'
        return (f'<body name="{bn}" pos="{_f(x_s, 0, z_s)}">\n' + jline +
                f'  <geom name="{bn}_g" type="box" size="{_f(Wb / 2, Lb / 2, tb / 2)}" pos="{_f(Wb / 2, 0, zc)}" '
                f'mass="{m_board:.6g}" {common} rgba="{BOARD_RGBA}"/>\n</body>')

    def group(j, z0, z1):
        gn = f"{name}_g{j}"
        zc = (z0 + z1) / 2 - z_s
        tg = z1 - z0
        jn = f"{name}_hinge_g{j}"
        hinge_joints.append(jn)
        bodies = []
        xml = ""
        close = ""
        for s in range(S):
            bn = f"{gn}_s{s}"
            bodies.append(bn)
            if s == 0:
                head = f'<body name="{bn}" pos="{_f(x_s, 0, z_s)}">\n  <joint name="{jn}" {jcommon}/>\n'
                gx = seg_w / 2
            else:
                bj = f"{gn}_bend{s}"
                bend_joints.append(bj)
                head = (f'<body name="{bn}" pos="{_f(seg_w if s > 1 else seg_w, 0, 0 if s > 1 else zc)}">\n'
                        f'  <joint name="{bj}" type="hinge" axis="0 -1 0" range="-1.6 1.6" limited="true" '
                        f'stiffness="{k_bend:.6g}" springref="0" damping="{float(p["bend_damping"]):.6g}"/>\n')
                gx = seg_w / 2
            gz = zc if s == 0 else 0.0
            xml += head + (f'  <geom name="{bn}_g" type="box" size="{_f(seg_w / 2 - 0.0002, Lp / 2, tg / 2)}" '
                           f'pos="{_f(gx, 0, gz)}" mass="{m_group / S:.6g}" {common} rgba="{PAPER_RGBA}"/>\n')
            close += "</body>\n"
        entities[gn] = bodies
        elements.append({"element": f"g{j}", "entity": gn, "z": [z0, z1], "leaves": L["n_leaf"],
                         "pages": [2 * L["n_leaf"] * (j - 1) + 1, 2 * L["n_leaf"] * j]})
        return xml + close

    parts = [board("front", *L["front"], f"{name}_hinge_front")]
    for j in range(1, N + 1):
        parts.append(group(j, *L["groups"][j]))
    parts.append(board("back", *L["back"], None))
    spine_h = L["H"]
    spine = (f'<geom name="{name}_spine_g" type="box" size="{_f(tb / 2, Lb / 2, spine_h / 2)}" '
             f'pos="{_f(-tb / 2, 0, 0)}" mass="{float(p["spine_mass"]):.6g}" {common} rgba="{BOARD_RGBA}"/>')
    # root = the spine body, its frame at the hinge axis (x_s, 0, z_s) of the book frame
    root_pos = pos + _rot(quat, np.array([x_s, 0.0, z_s]))
    xml = (f'<body name="{name}" pos="{_f(*root_pos)}" quat="{_f(*quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n  {spine}\n'
           + "".join(_reparent(x, x_s, z_s) for x in parts) + "</body>")
    entities[f"{name}_spine"] = [name]
    total = 2 * m_board + N * m_group + float(p["spine_mass"])
    const = {
        "entity": f"{name}_spine", "kind": "book", "trim": [Wp, Lp], "board": [Wb, Lb, tb], "thickness": L["H"],
        "n_groups": N, "leaves_per_group": L["n_leaf"], "segments": S, "caliper": float(p["caliper"]),
        "elements": elements, "hinge_order": "e0 = front board, e1..eN = leaf groups (e1 first pages); the back board is rigid with the spine",
        "bookmark_after": L["k"], "bookmark_gap_z": L["bm_z"], "bookmark_thickness": bm_t,
        "axis": {"origin_book": [x_s, 0.0, z_s], "dir_book": [0.0, -1.0, 0.0],
                 "note": "object frame <name> = the spine body, located ON the axis; angle + = turned toward -x"},
        "k_bend_Nm_per_rad": k_bend, "D_paper_Nm": float(p["D_paper"]), "D_group_Nm": D_group,
        "mass": total, "mass_parts": {"board": m_board, "group": m_group, "spine": float(p["spine_mass"])},
        "frame_offset_book": [x_s, 0.0, z_s],
        "aabb": [[-Wp / 2 - tb - x_s, -Lb / 2, -z_s], [Wb - Wp / 2 - x_s, Lb / 2, L["H"] - z_s]],
        "up_axis": [0, 0, 1],
        "parts": [e for e in entities if e != f"{name}_spine"],
    }
    return ObjectParts(name=name, worldbody=xml, entities=entities, object_frames={name: name},
                       constants={name: const}, hooks=[BookHook(name, hinge_joints, bend_joints)])


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ v


def _reparent(xml: str, x_s: float, z_s: float) -> str:
    """Element bodies were written with pos = the axis point in the book frame; inside the spine body (whose frame is
    the axis point) they sit at the origin."""
    return xml.replace(f'pos="{_f(x_s, 0, z_s)}"', 'pos="0 0 0"')


# ---- the bookmark ---------------------------------------------------------------------------------------------------
BM_DEFAULTS = {"size": [0.152, 0.051, 0.0004], "mass": 0.0020, "protrude": 0.035, "y_centre": 0.03,
               "friction": 0.7, "rgba": [0.75, 0.15, 0.15, 1.0]}


@register("a4_bookmark")
def build_a4_bookmark(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """`a4_bookmark`: a thin card lying inside an `a4_book` (params.book = the book's task-object params, params.book_pos
    / book_yaw_deg = where the book is: the bookmark is placed by the book's own layout). A free body, held only by
    friction between the leaf groups (no attachment). It lies across the page, from 35 mm beside the gutter to
    `protrude` (35 mm) past the FORE-EDGE, `y_centre` (30 mm) toward the head from the page's middle: the page model
    bends only across the width (a1d plate per leaf group), so a bookmark sticking out of the head cannot lever a leaf
    group open (lifting at the head pitches the whole book: rig 2026-11-14), while one sticking out of the fore-edge
    turns the groups above it about the spine like the page itself (tasks/open_book text.md, adaptation 2).
    Numbers: see a4_book's docstring (bookmark row); size [x along the page width, y, thickness]."""
    p = dict(BM_DEFAULTS)
    p.update(params or {})
    if p.get("clip"):
        return _build_clip(name, p, ctx)
    bp = book_params(p.get("book"))
    L = layout(bp, float(p["size"][2]))
    sx, sy, sz = (float(v) for v in p["size"])
    book_pos = np.asarray(p.get("book_pos", [0, 0, 0]), float)
    yaw = np.radians(float(p.get("book_yaw_deg", 0.0)))
    q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    local = np.array([L["x_s"] + L["Wp"] + float(p["protrude"]) - sx / 2, float(p["y_centre"]), L["bm_z"] + sz / 2])
    wpos = book_pos + _rot(q, local)
    common = f'{CONTACT} {BITS} friction="{float(p["friction"]):.6g} 0.01 0.001" group="0"'
    xml = (f'<body name="{name}" pos="{_f(*wpos)}" quat="{_f(*q)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <geom name="{name}_g" type="box" size="{_f(sx / 2, sy / 2, sz / 2)}" mass="{float(p["mass"]):.6g}" '
           f'{common} rgba="{_f(*p["rgba"])}"/>\n</body>')
    const = {"entity": name, "kind": "bookmark", "size": [sx, sy, sz], "mass": float(p["mass"]),
             "aabb": [[-sx / 2, -sy / 2, -sz / 2], [sx / 2, sy / 2, sz / 2]], "up_axis": [0, 0, 1],
             "protrude": float(p["protrude"]), "protrudes_from": "fore-edge", "parts": []}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})


CLIP_DEFAULTS = {"leg_t": 0.001, "leg_len": 0.015, "tab_w": 0.025, "protrude": 0.030, "tab_h": 0.006, "mass": 0.008,
                 "rgba": [0.85, 0.20, 0.15, 1.0]}


def _build_clip(name: str, p: dict, ctx: BuildContext) -> ObjectParts:
    """Opt-in (2026-12-06, open_book v2): `params.clip` = a rigid page-clip bookmark instead
    of the card. A U clip (two `leg_t` legs, `leg_len` into the page) straddles the fore-edge of leaf group k (the
    bookmarked leaf, `bookmark_after`), its bridge passes the cover board's overhang, and a rigid tab (`tab_w` wide in
    y, `tab_h` tall, bottom at the lower leg) sticks out to `protrude` past the page fore-edge. One free rigid body
    (no spring modelled: the legs touch the group with zero clearance; it is held by friction and the groups' weight).
    The book must be built with bookmark_thickness = clip_upper_t = leg_t (both gaps of the clip's legs). Numbers:
    plastic / metal page clips sold as bookmarks, 5-12 g, 20-30 mm tabs (estimate from shop listings). The body frame
    is the tab's centre (axes of the book)."""
    c = dict(CLIP_DEFAULTS)
    c.update(p["clip"] if isinstance(p["clip"], dict) else {})
    bp = book_params(p.get("book"))
    lt, ll, tw, pr, th, m = (float(c[k]) for k in ("leg_t", "leg_len", "tab_w", "protrude", "tab_h", "mass"))
    L = layout(bp, lt)
    k = L["k"]
    z0, z1 = L["groups"][k]
    xf = L["x_s"] + L["Wp"]                                   # page fore-edge (book frame)
    xt0 = L["x_s"] + L["Wb"] + 0.0015                         # tab starts 1.5 mm past the cover boards' edge
    xt1 = xf + pr
    zl, zu = z0 - lt, z1 + lt
    yc = float(p["y_centre"])
    xc, zc = (xt0 + xt1) / 2, zl + th / 2
    parts = [  # (geom, x0, x1, z0, z1, mass fraction)
        ("tab", xt0, xt1, zl, zl + th, 0.60), ("bridge", xf, xt0, zl, zu, 0.10),
        ("leg_lo", xf - ll, xf, zl, z0, 0.15), ("leg_up", xf - ll, xf, z1, zu, 0.15)]
    book_pos = np.asarray(p.get("book_pos", [0, 0, 0]), float)
    yaw = np.radians(float(p.get("book_yaw_deg", 0.0)))
    q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    wpos = book_pos + _rot(q, np.array([xc, yc, zc]))
    common = f'{CONTACT} {BITS} friction="{float(p["friction"]):.6g} 0.01 0.001" group="0"'
    xml = f'<body name="{name}" pos="{_f(*wpos)}" quat="{_f(*q)}">\n  <freejoint name="{name}_free"/>\n'
    for gn, a0, a1, b0, b1, fr in parts:
        xml += (f'  <geom name="{name}_{gn}" type="box" size="{_f((a1 - a0) / 2, tw / 2, (b1 - b0) / 2)}" '
                f'pos="{_f((a0 + a1) / 2 - xc, 0, (b0 + b1) / 2 - zc)}" mass="{m * fr:.6g}" {common} '
                f'rgba="{_f(*c["rgba"])}"/>\n')
    xml += "</body>"
    lo = [xf - ll - xc, -tw / 2, zl - zc]
    hi = [xt1 - xc, tw / 2, zu - zc if zu - zc > th / 2 else th / 2]
    const = {"entity": name, "kind": "bookmark", "variant": "page_clip", "size": [hi[0] - lo[0], tw, hi[2] - lo[2]],
             "mass": m, "aabb": [lo, hi], "up_axis": [0, 0, 1], "protrude": pr, "protrudes_from": "fore-edge",
             "tab_half": [(xt1 - xt0) / 2, tw / 2, th / 2], "tab_centre": [0.0, 0.0, 0.0],
             "leg": {"t": lt, "len": ll, "x_in": xf - ll - xc, "x_edge": xf - xc}, "parts": []}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})
