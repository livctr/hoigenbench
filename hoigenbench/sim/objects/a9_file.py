"""Desktop file drawer with hanging folders (ADL-082 file_bill). New file; scene.py discovers it.
Unique type name `a9_file_drawer`. No existing builder changes: it CALLS the fixtures' drawer builder (fixtures.build_drawer,
unchanged) and adds the folders as extra geoms of the drawer's moving body.

    - name: file_drawer
      type: a9_file_drawer
      on_table: [0.14, 0.30]
      yaw_deg: 0
      params: {}

Frame and constants: as the fixtures' drawer (fixtures.py docstring): the mount frame's origin on the table top under the middle
of the carcass' front face, x right, y into the carcass, z up; the slide axis -y (out toward the subject); the joint
displacement in obs extra `<name>_q`; the bar pull is the logged object `<name>`. Added: the drawer box (the moving
body) is logged as object `<name>_drawer` (it only translates along the slide), and constants[<name>]["folders"]
lists the hanging folders: for each one its label, tab colour and its POCKET (the space between its front and back
sheets) as an axis-aligned box `lo` / `hi` in the MOUNT frame at q = 0 (a rubric subtracts q * axis_world).

Parts (all visible, all colliding: no hidden colliders):
  * the fixtures' drawer unit (carcass static on the table; a drawer box on a ball-bearing slide, 6 N Coulomb friction, bar
    pull) made taller for letter hanging folders.
  * FOLDERS: each a rigid pocket: a front and a back sheet (2 mm collision plates) joined at the bottom by a strip,
    open at the top (the mouth) and at the sides, hanging just below the drawer box's top edges, and a coloured label
    tab standing up from the back sheet's top edge (tabs staggered left to right, as a real set is cut). They are
    fixed geoms of the drawer box (a RIGID STAND-IN: real hanging folders swing on their rods and their card sheets
    flex; text.md of the task says so). Contacts between the folders and the drawer box are filtered by MuJoCo's
    same-body rule; the folders collide with the body, the bill and the carcass.

Numbers (labels: [V] read on the source, [V-cit] seen in a secondary source / search summary, [D] derived,
[E] estimate, [C] chosen):
  carcass 0.40 m wide, 0.40 m deep, 0.30 m tall: a desktop file box for letter hanging folders [E: letter hanging
    folders hang on rails 12.25-12.5 in (311-318 mm) apart and are 9.5 in (241 mm) tall (Pendaflex / Smead listings)
    [V-cit]; desktop file boxes ~0.27-0.32 m tall [E]]; the drawer box's inner width 0.32 m [D from the fixture drawer's slide and
    panel sizes]
  folder sheets 0.30 m wide x 0.20 m deep below the mouth [C: shorter than a letter folder's 241 mm so the folders
    clear the box floor in this 0.30 m unit; a #10 envelope / tri-folded letter is 93-105 mm tall]; mouth 10 mm
    between the sheets [E: a hanging folder's flat-bottom expansion is 0-25 mm; 10 mm is a lightly used folder]
  folder pitch 35 mm [E: packed folders with some play]; tab 50 x 16 mm [E: Pendaflex tabs 2 in wide [V-cit]]
  sheet collision thickness 2 mm (real folder stock 11 pt = 0.28 mm) [C: thin plates need ~1-2 mm in MuJoCo]
  the folders' mass 0.03 kg each [E: an 11 pt letter folder ~25-35 g], added to the drawer box's mass
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv
from . import fixtures as FX

# the folder sheets squeeze a 4.5 g rigid bill: stiff faces that dominate the mix (a7_desk STIFF_CONTACT) [C]
STIFF_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.99 0.999 0.001" solmix="100" '
                 'contype="16" conaffinity="17" group="0"')
FOLDER_RGBA = "0.42 0.55 0.36 1"      # the usual green hanging folder
TAB_COLOURS = {"red": "0.85 0.20 0.18 1", "blue": "0.20 0.40 0.85 1", "yellow": "0.95 0.80 0.15 1",
               "white": "0.95 0.95 0.95 1", "orange": "0.95 0.55 0.15 1"}

FILE_DEFAULTS: dict[str, Any] = {
    # the fixtures' drawer, taller for hanging folders (every other number the fixture's: slide friction 6 N, damping, bar pull)
    "width": 0.40, "depth": 0.40, "height": 0.30, "travel": 0.30, "pull_height": 0.65,
    # folders
    "labels": ["Insurance", "Bills", "Taxes", "Receipts"],
    "tabs": ["red", "blue", "yellow", "white"],
    "y_first": 0.05,          # m, the first folder's front sheet behind the drawer front's inner face [C]
    "pitch": 0.035,           # m [E]
    "mouth": 0.010,           # m, between the sheets [E]
    "sheet": 0.002,           # m, collision thickness [C]
    "sheet_w": 0.30,          # m, folder width [C, fits the 0.32 m box]
    "sheet_h": 0.20,          # m, depth below the mouth [C]
    "top_below_box": 0.02,    # m, the mouth this far below the drawer box's top edge (the tabs clear the carcass) [C]
    "tab_w": 0.05, "tab_h": 0.016,   # m [E]
    "folder_mass": 0.03,      # kg each [E]
}
DRAWER_KEYS = {"width", "depth", "height", "travel", "pull_height", "panel", "front_thickness", "front_gap",
               "slide_clear", "frictionloss", "damping", "contents_kg", "soft_close", "pull", "handle_dz",
               "bar_length", "bar_radius", "bar_centres", "bar_off", "post_radius", "pull_mass"}


@register("a9_file_drawer")
def build_a9_file_drawer(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**FILE_DEFAULTS, **(params or {})}
    dp = {k: v for k, v in d.items() if k in DRAWER_KEYS}
    parts = FX.build_drawer(name, dp, ctx)
    dd = {**FX.DRAWER, **dp}
    W, D, H, t = dd["width"], dd["depth"], dd["height"], dd["panel"]
    zc = H / 2
    bh = (H - 2 * t - 0.01) / 2                       # the drawer box's half height (fixtures.build_drawer)
    z_top = bh - d["top_below_box"]                   # the folders' mouth, moving-body frame (origin at zc)
    ts, g, hw, hs = d["sheet"], d["mouth"], d["sheet_w"] / 2, d["sheet_h"]
    n = len(d["labels"])
    geoms, folders = [], []
    for k in range(n):
        y0 = d["y_first"] + k * d["pitch"]            # front face of the front sheet
        yb = y0 + ts + g                              # front face of the back sheet
        m_each = d["folder_mass"] / 4
        nm = f"{name}_f{k}"
        geoms.append(f'<geom name="{nm}_front" type="box" pos="{fv((0, y0 + ts / 2, z_top - hs / 2))}" '
                     f'size="{fv((hw, ts / 2, hs / 2))}" rgba="{FOLDER_RGBA}" {STIFF_CONTACT} mass="{f(m_each)}"/>')
        geoms.append(f'<geom name="{nm}_back" type="box" pos="{fv((0, yb + ts / 2, z_top - hs / 2))}" '
                     f'size="{fv((hw, ts / 2, hs / 2))}" rgba="{FOLDER_RGBA}" {STIFF_CONTACT} mass="{f(m_each)}"/>')
        geoms.append(f'<geom name="{nm}_bottom" type="box" pos="{fv((0, y0 + (2 * ts + g) / 2, z_top - hs - ts / 2))}" '
                     f'size="{fv((hw, (2 * ts + g) / 2, ts / 2))}" rgba="{FOLDER_RGBA}" {STIFF_CONTACT} '
                     f'mass="{f(m_each)}"/>')
        xt = -hw + d["tab_w"] / 2 + 0.01 + k * (2 * hw - d["tab_w"] - 0.02) / max(n - 1, 1)
        colour = d["tabs"][k]
        geoms.append(f'<geom name="{nm}_tab" type="box" pos="{fv((xt, yb + ts / 2, z_top + d["tab_h"] / 2))}" '
                     f'size="{fv((d["tab_w"] / 2, ts / 2, d["tab_h"] / 2))}" rgba="{TAB_COLOURS.get(colour, colour)}" '
                     f'{STIFF_CONTACT} mass="{f(m_each)}"/>')
        # the pocket in the MOUNT frame at q = 0 (z from the table top): x across the folder, y between the sheets,
        # z from the bottom strip's top face to the mouth
        folders.append({"label": d["labels"][k], "tab": colour, "index": k,
                        "lo": [-hw, y0 + ts, zc + z_top - hs], "hi": [hw, yb, zc + z_top],
                        "tab_centre": [xt, yb + ts / 2, zc + z_top + d["tab_h"] / 2]})
    # insert the folders into the drawer's moving body, before its handle body
    key = f'<body name="{name}" pos='
    wb = parts.worldbody
    i = wb.index(key)
    parts.worldbody = wb[:i] + "".join(geoms) + wb[i:]
    c = parts.constants[name]
    c["folders"] = folders
    c["moving"]["mass"] = float(c["moving"]["mass"]) + d["folder_mass"] * n
    c["a9"] = {"type": "a9_file_drawer", "box_inner": {"x": [-(W / 2 - t - dd["slide_clear"] - 0.012),
                                                             W / 2 - t - dd["slide_clear"] - 0.012],
                                                       "y": [0.0, D - t - 0.02 - 0.012],
                                                       "z": [zc - bh + 0.006, zc + bh]},
               "params": {k: v for k, v in d.items() if k not in DRAWER_KEYS}}
    c["refs"] = list(c.get("refs", [])) + [
        "Pendaflex / Smead letter hanging folders: 9.5 in tall, rods for 12.25-12.5 in rails, 2 in tabs [V-cit]",
        "folder pocket, pitch, sheet thickness: estimates / chosen (a9_file.py docstring)"]
    parts.object_frames[f"{name}_drawer"] = f"{name}_drawer"
    return parts
