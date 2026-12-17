"""Seated task variants: a kinematic reach check of each variant's contact points.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 \
        .venv/bin/python -m hoigenbench.validation.seated_reach [--only ADL-053 ADL-085] [--out PATH] [--workdir DIR]
        [--maps | --maps-only]     (side-wall and table reach maps, ~15 min)

What it answers, per contact point of each of the 21 accepted seated variants:
can the stock SMPL-X neutral body (betas 0, `body: {preset: v3}`), seated exactly as in drink_water (chair 0.40 m at
y = -0.32, the solved seated pose), put the named hand's part on that point with a plausible hand orientation, with the
arm clear of the fixtures and of its own trunk / thighs, and with every arm joint inside its range by the library's
margin (kin.solve margin_deg = 6, i.e. min(6 deg, 10 % of the range); range centering w_center = 3e-4 as the library's
plans use)? Classes:
  A  arm only (no trunk motion);
  B  a moderate lean: Spine1/Spine2/Chest summed flexion <= 20 deg, |summed rotation| <= 15 deg, |summed side bend| <=
     10 deg (thresholds chosen here; 20 deg is the upper edge of RULA's lowest flexed-trunk band, McAtamney & Corlett
     1993, Appl Ergon 24:91-99: the band edges 0-20 / 20-60 / > 60 deg verified from a worksheet summary, the scores
     per band not checked);
  C  reachable only with a larger lean (or only with joints closer than the margin to their limits: "C*");
  D  not reachable even with the full trunk range.
Hand parts (hand-link frame, measured on the model at its seated start): "power" = the axis of a handle of radius r
held across the palm (palm-pad centre, 15 mm distal, r + 4 mm palmar); "hook" = a handle in the curled long fingers
(middle phalanges); "pinch" = the midpoint of the thumb and index tips of the resting hand; "press" = the index tip
with the index extended; "palm" = the palm-pad surface (a flat push, or a cloth pad held under the palm).
Orientation: each contact names a base orientation (palm normal and finger or thumb direction) and the free rotation
a person has there (about a handle's axis, about the palm normal of a pinch, about a pointing finger), sampled with
+-20 / +-40 deg tilts; the best candidate wins (ok first, then least lean and largest margin; see choose()).
Robust search (2026-11-15): a class must not depend on which local minimum one damped-least-squares path
falls into (MuJoCo 4.0.1's FK differs from 3.14's by ~1e-4 deg in the seated pose and flipped B -> D). When the
single-start pass finds no ok candidate, the leaders are re-solved from every arm start (kin.SEEDS + N_LHS_STARTS fixed
Latin-hypercube points over the arm's ranges); for a required contact the two searches that decide B also sweep every
candidate from each kin.SEEDS start; and each class is warm-started from the stricter classes' solutions (which are
points of the looser class), so the classes are monotone: trunk_moderate / trunk_free / margin1 are never worse (by
_key) than arm_only, and trunk_free never worse than trunk_moderate. Deterministic (fixed starts, no run-time RNG).
Not a global optimiser: a contact whose ok postures are a sliver (a few of hundreds of candidate x start pairs) can
still differ between engines; optional contacts (no sweep) more so. See choose().
Alternatives (Contact.alt: two ways to do the same thing) count with their best member; optional contacts
(required=False) are reported but do not set the class. Simultaneous contacts (Contact.pair): when one hand leans and
the other reached arm-only, the other is re-solved from the leaned posture (one trunk carries both arms).

Kinematics only: nothing is stepped, no fixture builder is needed. The scene is drink_water's chair with no table and no
objects (the solved seated pose is identical to drink_water's to 0.1 mm: checked when this was written); every table,
counter, wall, cabinet and bin is an analytic box keep-out (kin.KeepOut "box"). Fixture boxes the hand is touching
keep only the upper arm and forearm out (the hand and fingers may meet them). Not modelled: grasp closure, forces,
the held object's own extent beyond the stated hand part, dynamics, balance, speed. Descriptive.
Output: JSON (default results/adl_triage/seated_drafts/_reach/seated_reach.json): numbers of the scene and the
solves only (no mesh or vertex data).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "results" / "adl_triage" / "seated_drafts" / "_reach" / "seated_reach.json"
CHAIR = {"name": "chair", "type": "chair", "params": {"seat_height": 0.40, "seat_depth": 0.45, "seat_width": 0.46,
                                                     "back": True}, "pos": [0.0, -0.32, 0.0]}
MARGIN_DEG = 6.0
MODERATE = {"flex": 20.0, "rot": 15.0, "lat": 10.0}       # summed over Spine1 / Spine2 / Chest (deg)
# per-joint caps whose sums equal MODERATE (shared roughly by range), for the bounded-lean retry
MOD_CAPS = {"Spine1_flex": 8.0, "Spine2_flex": 6.0, "Chest_flex": 6.0, "Spine1_rot": 4.0, "Spine2_rot": 6.0,
            "Chest_rot": 5.0, "Spine1_lat": 3.0, "Spine2_lat": 4.0, "Chest_lat": 3.0}
TILT_DEG = 20.0
N_LHS_STARTS = 8         # extra arm starts (shoulder .. wrist), a Latin hypercube over the inner 80 % of the
                         # margin-limited ranges, drawn once from a fixed seed (choose(), pass 3)
TOP_CANDIDATES = 3       # candidates (best by _key after the single-start pass) that get every start
LHS_SEED = 20261115
W_CENTER = 3e-4          # Kin range centering of forearm pronation and wrist (the library's choice: plans/bottle_pour.py
                         # POUR_IK, skills/transport.py); below w_trunk (3e-3), so it does not buy wrist margin with lean


# ---- geometry --------------------------------------------------------------------------------------------------------
@dataclass
class Box:
    name: str
    lo: tuple
    hi: tuple

    @property
    def c(self):
        return (np.asarray(self.lo, float) + np.asarray(self.hi, float)) / 2

    @property
    def h(self):
        return (np.asarray(self.hi, float) - np.asarray(self.lo, float)) / 2


def B(name, x0, x1, y0, y1, z0, z1) -> Box:
    return Box(name, (min(x0, x1), min(y0, y1), min(z0, z1)), (max(x0, x1), max(y0, y1), max(z0, z1)))


def table(name="table", x0=-0.6, x1=0.6, y0=0.0, y1=0.8, z_top=0.74, t=0.03, leg=0.05, inset=0.04) -> list[Box]:
    """drink_water's table (furniture.build_table): top slab + four square legs."""
    out = [B(f"{name}_top", x0, x1, y0, y1, z_top - t, z_top)]
    for k, (sx, sy) in enumerate([(x0 + inset, y0 + inset), (x1 - inset - leg, y0 + inset),
                                  (x1 - inset - leg, y1 - inset - leg), (x0 + inset, y1 - inset - leg)]):
        out.append(B(f"{name}_leg{k}", sx, sx + leg, sy, sy + leg, 0.0, z_top - t))
    return out


def open_box(name, x0, x1, y0, y1, z0, z1, wall=0.012, open_faces=("top",), bottom=True) -> list[Box]:
    """A box-shaped container / carcass as wall slabs; `open_faces` from top, front (-y), back, left (-x), right."""
    w = wall
    out = []
    if bottom:
        out.append(B(f"{name}_bottom", x0, x1, y0, y1, z0, z0 + w))
    if "top" not in open_faces:
        out.append(B(f"{name}_top", x0, x1, y0, y1, z1 - w, z1))
    if "front" not in open_faces:
        out.append(B(f"{name}_front", x0, x1, y0, y0 + w, z0, z1))
    if "back" not in open_faces:
        out.append(B(f"{name}_back", x0, x1, y1 - w, y1, z0, z1))
    if "left" not in open_faces:
        out.append(B(f"{name}_left", x0, x0 + w, y0, y1, z0, z1))
    if "right" not in open_faces:
        out.append(B(f"{name}_right", x1 - w, x1, y0, y1, z0, z1))
    return out


def sink_counter(name="sink", x0=-0.6, x1=0.6, y0=0.0, y1=0.6, z_top=0.74, t=0.03, basin=(-0.20, 0.20, 0.06, 0.38),
                 depth=0.15, wall=0.01, faucet=(0.0, 0.45), spout_to_y=0.26, spout_z=1.00, column_top=1.02) -> list[Box]:
    """Roll-under sink counter: a counter slab with a basin hole (four slab pieces), the basin shell (walls + bottom,
    `depth` below the top), a faucet column at `faucet` (x, y) and a spout arching forward to y = spout_to_y."""
    bx0, bx1, by0, by1 = basin
    zt, zu = z_top, z_top - t
    out = [B(f"{name}_slab_front", x0, x1, y0, by0, zu, zt), B(f"{name}_slab_back", x0, x1, by1, y1, zu, zt),
           B(f"{name}_slab_left", x0, bx0, by0, by1, zu, zt), B(f"{name}_slab_right", bx1, x1, by0, by1, zu, zt)]
    zb = zt - depth
    out += [B(f"{name}_basin_front", bx0, bx1, by0, by0 + wall, zb, zt), B(f"{name}_basin_back", bx0, bx1, by1 - wall, by1, zb, zt),
            B(f"{name}_basin_left", bx0, bx0 + wall, by0, by1, zb, zt), B(f"{name}_basin_right", bx1 - wall, bx1, by0, by1, zb, zt),
            B(f"{name}_basin_bottom", bx0, bx1, by0, by1, zb - wall, zb)]
    if faucet is not None:
        fx, fy = faucet
        out.append(B(f"{name}_faucet_col", fx - 0.025, fx + 0.025, fy - 0.025, fy + 0.025, zt, column_top))
        out.append(B(f"{name}_faucet_spout", fx - 0.014, fx + 0.014, spout_to_y - 0.014, fy, spout_z - 0.014, spout_z + 0.014))
    return out


def side_wall(name="wall", x=0.45, y0=-0.9, y1=0.9) -> list[Box]:
    return [B(name, x, x + 0.12, y0, y1, 0.0, 2.2)]


# ---- contacts --------------------------------------------------------------------------------------------------------
@dataclass
class Contact:
    cid: str
    side: str                    # "R" | "L"
    kind: str                    # power | hook | pinch | press | palm
    p: tuple                     # world point the hand part goes to (m)
    n: tuple                     # palm normal: the direction the palm faces (palm -> object)
    t: tuple | None = None       # power / hook: handle axis, toward the thumb end of the fist
    f: tuple | None = None       # pinch / press / palm: finger direction
    r: float = 0.015             # handle radius (power / hook)
    free: tuple = (-60, -30, 0, 30, 60)      # deg about the free axis (power/hook: t; pinch/palm: n; press: f)
    touch: tuple = ()            # fixture-box name prefixes this contact touches (only upper arm + forearm kept out)
    required: bool = True
    pair: str | None = None      # cid of a contact of the other hand that must hold at the same time (shared trunk)
    alt: str | None = None       # contacts sharing an alt id are alternatives: the group counts with its best member
    note: str = ""


@dataclass
class Variant:
    vid: str
    name: str
    family: str
    boxes: list
    contacts: list
    note: str = ""


def _u(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _rot(axis, deg):
    from hoigenbench.skills.kin import expmap
    return expmap(_u(axis) * math.radians(deg))


def hand_frame(side, n, f) -> np.ndarray:
    """Hand-link rotation from the palm normal n (palm faces n) and finger direction f (kin.py: palm normal -z, thumb -y,
    fingers -x right / +x left)."""
    n = _u(n)
    f = np.asarray(f, float)
    f = _u(f - (f @ n) * n)
    x = -f if side == "R" else f
    z = -n
    return np.c_[x, np.cross(z, x), z]


def finger_dir(side, n, t):
    """Finger direction of a power / hook grip whose fist has its thumb end toward t and its palm facing n."""
    n, t = _u(n), _u(t)
    t = _u(t - (t @ n) * n)
    return np.cross(n, t) if side == "R" else np.cross(t, n)


def candidates(c: Contact) -> list[tuple[np.ndarray, dict]]:
    """Hand-link rotations for a contact: the base orientation turned about the free axis by each angle in c.free, each
    also tilted by +-20 and +-40 deg about the two hand axes that are not (nearly) the free axis (an oblique grip of a
    handle, a hand pitched or yawed at a button); the untilted ones are tried first (choose)."""
    if c.kind in ("power", "hook"):
        f = finger_dir(c.side, c.n, c.t)
        free_axis = _u(c.t)
    else:
        f = np.asarray(c.f, float)
        free_axis = _u(f) if c.kind == "press" else _u(c.n)
    R0 = hand_frame(c.side, c.n, f)
    out = []
    for a in c.free:
        Ra = _rot(free_axis, a) @ R0
        ax_h = [Ra[:, 0], Ra[:, 1], Ra[:, 2]]
        k = int(np.argmax([abs(v @ free_axis) for v in ax_h]))
        others = [ax_h[j] for j in range(3) if j != k]
        out.append((Ra, {"free_deg": a, "tilt": None}))
        for tilt in (TILT_DEG, 2 * TILT_DEG):
            for j, e in enumerate(others):
                for sg in (+1, -1):
                    out.append((_rot(e, sg * tilt) @ Ra, {"free_deg": a, "tilt": f"{'ab'[j]}{'+' if sg > 0 else '-'}{tilt:.0f}"}))
    return out


# ---- the 21 variants ---------------------------------------------------------------------------------------------------
# World frame (CONTRACT.md 3): z up, origin on the floor under the midpoint of drink_water's table near edge, +y away from
# the subject, +x to the subject's right. Chair centre (0, -0.32), seat 0.40 m, seat front y = -0.095. Seated body
# (measured here): shoulder centres (+-0.158, -0.382, 1.007), thigh top 0.589 m, knees 0.102 m past the table edge.
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
NX, NY, NZ = (-1, 0, 0), (0, -1, 0), (0, 0, -1)


def variants() -> list[Variant]:
    V = []
    T = table()                                    # drink_water's table, top 0.74 m
    T_narrow = table(x1=0.30)                      # the same table ending 0.15 m short of a side wall at x = 0.45
    SINK = sink_counter()                          # roll-under sink counter (replaces the table)
    W = side_wall()

    # ---------------- F1 table-top --------------------------------------------------------------------------------
    bin26 = open_box("kibble_bin", 0.12, 0.34, 0.10, 0.30, 0.74, 1.00, open_faces=("top",))
    V.append(Variant("ADL-026", "Fill the dog's food bowl (seated variant: kibble canister and bowl on the table)", "table-top",
                     T + bin26, [
        Contact("lid_tab", "R", "pinch", (0.23, 0.090, 1.005), n=Y, f=Z, free=(-45, 0, 45), touch=("kibble_bin",),
                note="lift the lid by its front tab (lid hinged at the back top edge)"),
        Contact("lid_80deg", "R", "palm", (0.23, 0.262, 1.17), n=Y, f=Z, free=(-45, 0, 45), touch=("kibble_bin",),
                note="the open lid (stay at 80 deg): push it closed at its outer face near the top"),
        Contact("scoop_in_bin", "R", "power", (0.23, 0.17, 0.95), n=Y, t=Z, r=0.012, free=(-90, -45, 0, 45), touch=("kibble_bin",),
                note="scoop handle standing up from the kibble (scoop bowl 0.10 below the hand)"),
        Contact("scoop_over_bowl", "R", "power", (-0.04, 0.10, 0.90), n=NZ, t=NX, r=0.012, free=(-60, -30, 0, 30, 60),
                note="scoop level over the bowl at (-0.14, 0.14): handle pointing toward the bowl"),
        Contact("scoop_tipped", "R", "power", (-0.04, 0.10, 0.90), n=Y, t=NX, r=0.012, free=(-30, 0, 30, 60),
                note="scoop rolled ~90 deg about its handle to tip the kibble out"),
    ]))
    pot = open_box("plant_pot", -0.13, 0.03, 0.20, 0.36, 0.74, 0.89, open_faces=("top",))
    V.append(Variant("ADL-028", "Water a houseplant (seated variant: plant and watering can on the table)", "table-top",
                     T + pot, [
        Contact("can_handle", "R", "power", (0.28, 0.10, 1.00), n=NZ, t=NX, r=0.012, free=(-60, -30, 0, 30, 60),
                note="top handle of a 1.5 L can standing at (0.28, 0.10), spout toward the pot"),
        Contact("can_pouring", "R", "power", (0.26, 0.24, 1.04), n=(0.574, 0, -0.819), t=(-0.819, 0, -0.574), r=0.012,
                free=(-60, -30, 0, 30, 60), note="can lifted and tilted ~35 deg, spout tip over the soil (0.0, 0.28, 0.92)"),
    ]))
    lidbin55 = open_box("scrap_bin", 0.20, 0.40, 0.12, 0.32, 0.74, 0.99, open_faces=("top",))
    V.append(Variant("ADL-055", "Scrape leftovers into the trash (seated variant: countertop scrap bin with a hinged lid on the table)",
                     "table-top", T + lidbin55, [
        Contact("lid_tab", "R", "pinch", (0.30, 0.110, 0.995), n=Y, f=Z, free=(-45, 0, 45), touch=("scrap_bin",)),
        Contact("plate_over_bin_L", "L", "pinch", (0.16, 0.12, 1.07), n=NZ, f=X, free=(-45, 0, 45), pair="fork_scrape_R",
                note="left hand pinches the plate rim, plate tilted ~30 deg over the open bin"),
        Contact("fork_scrape_R", "R", "power", (0.30, 0.06, 1.15), n=_u((0, 0.5, -1)), t=_u((-0.3, 0.9, -0.3)), r=0.006,
                free=(-60, -30, 0, 30), note="fork held 0.12 m above the tines, tines on the plate"),
        Contact("plate_to_sink_area", "L", "pinch", (-0.24, 0.10, 0.765), n=NZ, f=X, free=(-45, 0, 45),
                note="plate set down at the left end of the table (the 'by the sink' area)"),
    ]))
    rack = [B("shoe_rack_board", -0.18, 0.18, 0.13, 0.45, 0.74, 0.79)]
    V.append(Variant("ADL-071", "Put shoes on the shoe rack (seated variant: shoes and a one-tier rack on the table; = tasks/adl_probe_071)",
                     "table-top", T + rack, [
        Contact("shoe_R_heel", "R", "power", (0.27, 0.06, 0.84), n=_u((-0.5, 0.5, 0)), t=Z, r=0.042, free=(-60, -30, 0, 30, 60),
                note="boot reading (071b): wrap round the 84 mm shaft"),
        Contact("shoe_R_on_rack", "R", "power", (0.07, 0.24, 0.89), n=_u((-0.5, 0.5, 0)), t=Z, r=0.042, free=(-60, -30, 0, 30, 60),
                touch=("shoe_rack",)),
        Contact("shoe_L_on_rack", "L", "power", (-0.07, 0.24, 0.89), n=_u((0.5, 0.5, 0)), t=Z, r=0.042, free=(-60, -30, 0, 30, 60),
                touch=("shoe_rack",)),
    ]))
    tbin = open_box("toy_bin", -0.05, 0.35, 0.06, 0.31, 0.74, 0.94, open_faces=("top",))
    V.append(Variant("ADL-073", "Put toys into a lidded toy bin (seated variant: toys and a lidded storage box on the table)",
                     "table-top", T + tbin, [
        Contact("lid_tab", "R", "pinch", (0.15, 0.050, 0.945), n=Y, f=Z, free=(-45, 0, 45), touch=("toy_bin",)),
        Contact("lid_open_mid", "R", "palm", (0.15, 0.300, 1.063), n=Y, f=Z, free=(-45, 0, 45), touch=("toy_bin",),
                note="lid (0.25 deep, hinged at the back top edge y 0.31) at 80 deg: push it closed at its middle"),
        Contact("drop_over_bin", "R", "power", (0.15, 0.17, 1.01), n=NZ, t=NX, r=0.03, free=(-60, -30, 0, 30, 60),
                note="toy held over the opening"),
        Contact("plush_left", "L", "power", (-0.30, 0.15, 0.82), n=NZ, t=X, r=0.05, free=(-60, -30, 0, 30, 60)),
    ]))
    lbox = (open_box("litter_box", -0.25, 0.25, 0.12, 0.52, 0.74, 1.14, open_faces=("front",))
            + [B("litter_box_front_l", -0.25, -0.10, 0.12, 0.132, 0.74, 1.14), B("litter_box_front_r", 0.10, 0.25, 0.12, 0.132, 0.74, 1.14),
               B("litter_box_front_top", -0.10, 0.10, 0.12, 0.132, 0.96, 1.14), B("litter_box_front_sill", -0.10, 0.10, 0.12, 0.132, 0.74, 0.79)])
    V.append(Variant("ADL-091", "Scoop the litter box (seated variant: hooded box on the table; clumps into a lidded caddy, no bag)",
                     "table-top", T + lbox, [
        Contact("flap_lift", "R", "pinch", (0.0, 0.105, 0.80), n=Y, f=NZ, free=(-45, 0, 45), touch=("litter_box",),
                note="door flap (0.20 x 0.17 opening, hinged at its top) lifted from its bottom edge"),
        Contact("scoop_front", "R", "power", (0.0, 0.06, 0.90), n=_u((0, 0.3, -1)), t=NX, r=0.012, free=(-60, -30, 0, 30, 60),
                touch=("litter_box",), note="scoop blade in the litter 0.15 m inside, hand outside the flap"),
        Contact("scoop_back", "R", "power", (0.0, 0.22, 0.88), n=_u((0, 0.3, -1)), t=NX, r=0.012, free=(-60, -30, 0, 30, 60),
                touch=("litter_box",), note="scoop blade at the back of the litter (y 0.48), hand through the opening"),
        Contact("caddy_drop", "R", "power", (0.40, 0.12, 1.04), n=NZ, t=NX, r=0.012, free=(-60, -30, 0, 30, 60)),
    ]))
    V.append(Variant("ADL-098", "Open a laptop and plug in its charger (seated as written; cable end on the desk, not the floor)",
                     "table-top", T, [
        Contact("lid_lip", "R", "pinch", (0.0, 0.062, 0.768), n=NZ, f=Y, free=(-45, 0, 45), note="laptop 0.32 x 0.22 at (0, 0.18)"),
        Contact("base_hold_L", "L", "palm", (-0.10, 0.10, 0.78), n=NZ, f=Y, free=(-45, 0, 45), pair="lid_110deg"),
        Contact("lid_110deg", "R", "press", (0.0, 0.355, 0.965), n=NZ, f=_u((0, 1, -0.3)), free=(-45, 0, 45),
                note="the lid's top edge at 110 deg (hinge at y 0.29)"),
        Contact("plug_pick_L", "L", "pinch", (-0.36, 0.14, 0.765), n=NZ, f=Y, free=(-45, 0, 45)),
        Contact("plug_insert_L", "L", "pinch", (-0.19, 0.20, 0.77), n=_u((0.3, 0, -1)), f=X, free=(-45, 0, 45), alt="plug_insert",
                note="port on the laptop's left side; plug pushed along +x, held pointing along the fingers"),
        Contact("plug_insert_L_side", "L", "pinch", (-0.21, 0.20, 0.775), n=NZ, f=Y, free=(-45, 0, 45), alt="plug_insert",
                note="the same plug held across the pinch (pointing +x out of the thumb-index pinch), fingers forward"),
    ]))
    # ---------------- F4 table-top shelf / cabinet ------------------------------------------------------------------
    hutch = (open_box("hutch", -0.30, 0.30, 0.20, 0.44, 0.74, 1.24, open_faces=("front",), wall=0.018)
             + [B("hutch_mid", -0.30, 0.30, 0.20, 0.44, 0.98, 1.00)])
    def duster(cid, side, p, required=True, note=""):
        """the duster at the shelf front, two grips (alternatives): the head beyond the little finger pointing forward-
        down (a reverse grip, hand above the board), or beyond the thumb along the forearm (a forward, oblique grip)"""
        nn = NX if side == "R" else X
        return [Contact(f"{cid}_rev", side, "power", p, n=nn, t=_u((0, -0.5, 0.85)), r=0.012, free=(-60, -30, 0, 30, 60),
                        touch=("hutch",), alt=cid, required=required, note=note or "duster head on the board ahead, reverse grip"),
                Contact(f"{cid}_fwd", side, "power", p, n=nn, t=_u((0, 0.97, -0.24)), r=0.012, free=(-90, -60, -30, 0, 30, 60, 90),
                        touch=("hutch",), alt=cid, required=required, note="the same, forward grip")]
    V.append(Variant("ADL-066", "Dust a bookshelf (seated variant: a two-tier tabletop bookshelf on the table)", "shelf",
                     T + hutch, [
        Contact("duster_in_holder", "R", "power", (0.43, 0.10, 0.92), n=_u((-0.5, 1, 0)), t=Z, r=0.012, free=(-60, -30, 0, 30, 60)),
        *duster("low_shelf_right", "R", (0.22, 0.14, 0.86)),
        *duster("low_shelf_mid", "R", (0.0, 0.13, 0.86)),
        *duster("low_shelf_left_L", "L", (-0.22, 0.14, 0.86), note="left part dusted with the left hand (a person switches hands)"),
        *duster("low_shelf_left_R", "R", (-0.22, 0.14, 0.86), required=False, note="the same with the right hand across the midline"),
        *duster("up_shelf_right", "R", (0.22, 0.14, 1.08)),
        *duster("up_shelf_left_L", "L", (-0.22, 0.14, 1.08)),
    ]))
    V.append(Variant("ADL-072", "Shelve a book on the bookshelf (seated variant: two-tier tabletop bookshelf, book on the table)",
                     "shelf", T + hutch, [
        Contact("book_flat", "R", "pinch", (0.16, 0.06, 0.76), n=NZ, f=Y, free=(-45, 0, 45), note="hardcover 0.24 x 0.16 x 0.03 lying flat"),
        Contact("book_at_gap", "R", "pinch", (0.02, 0.16, 1.13), n=NX, f=Y, free=(-45, 0, 45), touch=("hutch",),
                note="book upright, half into the gap on the upper board (x 0), hand on its spine end"),
        Contact("spine_push", "R", "press", (0.02, 0.205, 1.09), n=NX, f=Y, free=(-45, 0, 45), touch=("hutch",),
                note="spine pushed flush with the neighbours"),
    ]))
    cab36 = open_box("cabinet", 0.18, 0.56, 0.15, 0.45, 0.74, 1.14, open_faces=("front",)) + [B("cabinet_shelf", 0.18, 0.56, 0.15, 0.45, 0.935, 0.95)]
    V.append(Variant("ADL-036", "Refill the hand soap dispenser (seated variant: dispenser on the table; refill in a tabletop cabinet, not under the sink)",
                     "cabinet", T + cab36, [
        Contact("door_knob", "R", "pinch", (0.215, 0.130, 0.98), n=Y, f=Z, free=(-90, -45, 0, 45, 90), touch=("cabinet",),
                note="door hinged on its right edge (x 0.56)"),
        Contact("door_open_90", "R", "pinch", (0.548, -0.215, 0.98), n=X, f=NY, free=(-90, -45, 0, 45, 90),
                note="the door at 90 deg lies in the plane x 0.56 from y 0.15 to -0.23: pulled shut by its free edge"),
        Contact("refill_inside", "R", "power", (0.34, 0.26, 0.84), n=Y, t=Z, r=0.03, free=(-90, -60, -30, 0, 30), touch=("cabinet",),
                note="refill bottle (r 0.03, 0.18 tall) on the cabinet floor"),
        Contact("dispenser_hold_L", "L", "power", (-0.06, 0.10, 0.84), n=_u((0.6, 0.8, 0)), t=Z, r=0.035, free=(-60, -30, 0, 30, 60),
                pair="pump_unscrew_R"),
        Contact("pump_unscrew_R", "R", "pinch", (-0.06, 0.13, 0.95), n=NZ, f=Y, free=(-90, -45, 0, 45, 90)),
        Contact("refill_pour_R", "R", "power", (0.04, 0.10, 1.00), n=Y, t=(-0.94, 0, -0.34), r=0.03,
                free=(-60, -30, 0, 30, 60), note="refill inverted ~110 deg over the dispenser mouth"),
    ]))
    cab84 = (open_box("cabinet", -0.05, 0.25, 0.20, 0.45, 0.74, 1.10, open_faces=("front",))
             + [B("cabinet_drawer_front", -0.05, 0.25, 0.188, 0.20, 0.74, 0.86)])
    V.append(Variant("ADL-084", "Tighten a loose cabinet knob (seated variant: a small cabinet with a door and a drawer on the table)",
                     "cabinet", T + cab84, [
        Contact("drawer_pull", "R", "hook", (0.10, 0.170, 0.80), n=Y, t=NX, r=0.008, free=(-60, -30, 0, 30, 60), touch=("cabinet",)),
        Contact("screwdriver_in_drawer", "R", "power", (0.12, 0.10, 0.785), n=NZ, t=NX, r=0.014, free=(-60, -30, 0, 30, 60),
                note="drawer pulled out 0.15 m; screwdriver lying across it"),
        Contact("door_knob_closed", "R", "pinch", (-0.02, 0.180, 0.98), n=Y, f=Z, free=(-90, -45, 0, 45, 90), touch=("cabinet",),
                note="door hinged on its left edge (x -0.05), 0.30 wide"),
        Contact("knob_hold_L", "L", "pinch", (-0.085, -0.07, 0.98), n=X, f=Y, free=(-60, -30, 0, 30, 60), pair="screwdriver_at_screw_R",
                note="door at 90 deg lies in the plane x -0.05 from y 0.20 to -0.10; the knob on its outer (-x) face"),
        Contact("screwdriver_at_screw_R", "R", "power", (0.10, -0.07, 0.98), n=NZ, t=NX, r=0.014, free=(-90, -45, 0, 45, 90),
                note="screwdriver tip on the screw head on the inner (+x) face, handle along +x"),
    ]))
    # ---------------- F2 roll-under sink -----------------------------------------------------------------------------
    V.append(Variant("ADL-053", "Fill an electric kettle and switch it on (seated variant: roll-under sink counter; kettle base on the counter right of the basin)",
                     "sink", SINK, [
        Contact("kettle_handle", "R", "power", (0.38, 0.065, 0.88), n=_u((-0.4, 1, 0)), t=Z, r=0.013, free=(-90, -60, -30, 0, 30),
                note="1.7 L jug kettle on its base at (0.38, 0.18), right of the basin, handle toward the person"),
        Contact("lid_button", "R", "press", (0.38, 0.08, 0.99), n=Y, f=NZ, free=(-90, -45, 0, 45, 90), required=False,
                note="lid-release button on top of the handle (the thumb would press it; index used as the proxy)"),
        Contact("kettle_under_spout", "R", "power", (0.0, 0.14, 0.86), n=_u((-0.4, 1, 0)), t=Z, r=0.013, free=(-90, -60, -30, 0, 30),
                touch=("sink_basin",), note="kettle mouth under the spout outlet (0, 0.26, 0.98): kettle axis at y 0.26"),
        Contact("lever_back_top", "L", "pinch", (0.0, 0.37, 1.04), n=NZ, f=Y, free=(-45, 0, 45), touch=("sink_faucet",), pair="kettle_under_spout",
                note="single lever on top of the faucet column, tip 0.08 forward of it; lifted to open"),
        Contact("lever_side", "L", "pinch", (-0.10, 0.42, 0.88), n=X, f=Y, free=(-45, 0, 45), touch=("sink_faucet",), required=False,
                pair="kettle_under_spout", note="alternative: lever on the left side of the column"),
        Contact("lever_back_top_R", "R", "pinch", (0.0, 0.37, 1.04), n=NZ, f=Y, free=(-45, 0, 45), touch=("sink_faucet",), required=False),
        Contact("switch_on_base", "R", "press", (0.38, 0.07, 0.775), n=NZ, f=Y, free=(-90, -45, 0, 45, 90),
                note="power rocker at the foot of the handle (kettle back on its base)"),
    ]))
    V.append(Variant("ADL-090", "Refill the pet's water bowl (seated variant: roll-under sink; bowl on a mat on the counter, not the floor)",
                     "sink", SINK, [
        Contact("bowl_rim_L", "L", "pinch", (-0.10, 0.20, 0.80), n=X, f=Y, free=(-45, 0, 45), touch=("sink_basin",), pair="bowl_rim_R",
                note="bowl (dia 0.20) held with both hands under the spout"),
        Contact("bowl_rim_R", "R", "pinch", (0.10, 0.20, 0.80), n=NX, f=Y, free=(-45, 0, 45), touch=("sink_basin",)),
        Contact("lever_back_top_R", "R", "pinch", (0.0, 0.37, 1.04), n=NZ, f=Y, free=(-45, 0, 45), touch=("sink_faucet",),
                note="the lever is worked before and after the fill (one hand off the bowl)"),
        Contact("bowl_on_mat_R", "R", "pinch", (-0.25, 0.16, 0.78), n=NX, f=Y, free=(-45, 0, 45), pair="bowl_on_mat_L"),
        Contact("bowl_on_mat_L", "L", "pinch", (-0.45, 0.16, 0.78), n=X, f=Y, free=(-45, 0, 45)),
    ]))
    V.append(Variant("ADL-012", "Hand-wash a mug (seated variant: roll-under sink; soap bottle and sponge on the counter beside the basin)",
                     "sink", SINK + open_box("dish_rack", -0.58, -0.32, 0.12, 0.40, 0.74, 0.86, open_faces=("top",)), [
        Contact("lever_back_top_R", "R", "pinch", (0.0, 0.37, 1.04), n=NZ, f=Y, free=(-45, 0, 45), touch=("sink_faucet",)),
        Contact("mug_in_basin_L", "L", "power", (-0.05, 0.20, 0.66), n=_u((0.6, 0.8, 0)), t=Z, r=0.04, free=(-60, -30, 0, 30, 60),
                touch=("sink_basin",), alt="mug_pick", note="mug (r 0.04, 0.10 tall) standing on the basin floor (0.59): wrap"),
        Contact("mug_rim_L", "L", "pinch", (-0.05, 0.17, 0.70), n=NZ, f=Y, free=(-60, -30, 0, 30, 60), touch=("sink_basin",), alt="mug_pick",
                note="the same mug picked by its rim from above"),
        Contact("mug_held_L", "L", "power", (-0.05, 0.18, 0.84), n=_u((0.6, 0.8, 0)), t=Z, r=0.04, free=(-60, -30, 0, 30, 60),
                touch=("sink_basin",), pair="sponge_in_mug_R", note="mug held over the basin while scrubbed"),
        Contact("sponge_in_mug_R", "R", "pinch", (-0.04, 0.20, 0.90), n=NZ, f=Y, free=(-90, -45, 0, 45, 90), touch=("sink_basin",),
                note="sponge pad pushed into the mug"),
        Contact("soap_bottle_R", "R", "power", (0.27, 0.13, 0.82), n=_u((-0.3, 1, 0)), t=Z, r=0.03, free=(-60, -30, 0, 30, 60),
                note="soap bottle on the counter right of the basin (the sponge in front of it at (0.29, 0.03))"),
        Contact("sponge_on_ledge_R", "R", "pinch", (0.29, 0.03, 0.765), n=NZ, f=Y, free=(-45, 0, 45)),
        Contact("mug_to_rack_L", "L", "power", (-0.42, 0.20, 0.91), n=Y, t=Z, r=0.04, free=(-90, -60, -30, 0, 30, 60, 90),
                touch=("dish_rack",), note="mug (upside down) set into the rack on the left, held round its body"),
    ]))
    V.append(Variant("ADL-089", "Fill a water bottle and pack it in a backpack (seated variant: roll-under sink; backpack on the counter; rigid pocket)",
                     "sink", SINK + [B("backpack", -0.58, -0.32, 0.20, 0.40, 0.74, 1.16)], [
        Contact("bottle_in_rack_R", "R", "power", (0.40, 0.20, 0.86), n=_u((0, 1, 0)), t=Z, r=0.035, free=(-90, -60, -30, 0, 30)),
        Contact("bottle_hold_L", "L", "power", (-0.04, 0.12, 0.86), n=_u((0.6, 0.8, 0)), t=Z, r=0.035, free=(-60, -30, 0, 30, 60),
                pair="lid_unscrew_R"),
        Contact("lid_unscrew_R", "R", "pinch", (-0.04, 0.14, 0.97), n=NZ, f=Y, free=(-90, -45, 0, 45, 90)),
        Contact("bottle_under_spout_L", "L", "power", (-0.03, 0.22, 0.75), n=_u((0.6, 0.8, 0)), t=Z, r=0.035, free=(-60, -30, 0, 30, 60),
                touch=("sink_basin",), pair="lever_back_top_R", note="bottle mouth under the outlet (0, 0.26, 0.98)"),
        Contact("lever_back_top_R", "R", "pinch", (0.0, 0.37, 1.04), n=NZ, f=Y, free=(-45, 0, 45), touch=("sink_faucet",)),
        Contact("pocket_insert_L", "L", "power", (-0.30, 0.15, 0.96), n=_u((-0.3, 1, 0)), t=Z, r=0.035, free=(-60, -30, 0, 30, 60),
                touch=("backpack",), note="bottle lowered into the side pocket on the backpack's right face (x -0.32), pocket top 0.92"),
    ]))
    LAV = sink_counter(basin=(-0.20, 0.20, 0.06, 0.34), faucet=(0.0, 0.40), spout_to_y=0.31, spout_z=0.83, column_top=0.86)
    V.append(Variant("ADL-004", "Fill a wash basin with warm water (seated variant: roll-under lavatory with a two-handle faucet)",
                     "sink", LAV + [B("lav_handle_post_L", -0.13, -0.09, 0.38, 0.42, 0.74, 0.80), B("lav_handle_post_R", 0.09, 0.13, 0.38, 0.42, 0.74, 0.80)], [
        Contact("hot_closed_L", "L", "pinch", (-0.11, 0.335, 0.815), n=NZ, f=Y, free=(-45, 0, 45), touch=("lav_handle", "sink_faucet"),
                pair="cold_closed_R", note="lever handles (0.065 long) on posts at (+-0.11, 0.40), pointing forward when closed"),
        Contact("cold_closed_R", "R", "pinch", (0.11, 0.335, 0.815), n=NZ, f=Y, free=(-45, 0, 45), touch=("lav_handle", "sink_faucet")),
        Contact("hot_open_L", "L", "pinch", (-0.175, 0.40, 0.815), n=NZ, f=Y, free=(-45, 0, 45), touch=("lav_handle", "sink_faucet"),
                pair="cold_open_R", note="each lever turned 90 deg outward (a quarter-turn valve)"),
        Contact("cold_open_R", "R", "pinch", (0.175, 0.40, 0.815), n=NZ, f=Y, free=(-45, 0, 45), touch=("lav_handle", "sink_faucet")),
    ]))
    # ---------------- F3 side wall -----------------------------------------------------------------------------------
    tp = [B("tp_arm_front", 0.315, 0.45, 0.025, 0.035, 0.64, 0.72), B("tp_arm_back", 0.315, 0.45, 0.175, 0.185, 0.64, 0.72),
          B("tp_shelf", 0.32, 0.45, -0.05, 0.20, 0.90, 0.92)]
    V.append(Variant("ADL-006", "Replace the toilet paper roll (seated variant: seated on the 0.40 m seat as on a toilet; holder on the side wall at the ADA position)",
                     "wall", W + tp, [
        Contact("old_tube_pinch", "R", "pinch", (0.343, 0.105, 0.68), n=X, f=Y, free=(-90, -45, 0, 45, 90), touch=("tp_", "wall"),
                alt="old_tube", note="empty tube (r 0.022) on the spindle (axis along y at x 0.365, z 0.68): gripped on its exposed medial side and pushed toward the back arm"),
        Contact("old_tube_wrap", "R", "power", (0.365, 0.105, 0.68), n=NZ, t=Y, r=0.022, free=(-90, -60, -30, 0, 30), touch=("tp_", "wall"),
                alt="old_tube", note="the same tube wrapped from above, fingers toward the wall"),
        Contact("new_roll_on_shelf", "R", "palm", (0.318, 0.075, 0.985), n=X, f=Y, free=(-90, -45, 0, 45, 90), touch=("tp_shelf", "wall"),
                alt="new_roll", note="new roll (r 0.06, axis along y) on the wall shelf: palm on its medial face"),
        Contact("new_roll_on_shelf_top", "R", "power", (0.385, 0.075, 0.985), n=NZ, t=Y, r=0.06, free=(-60, -30, 0, 30), touch=("tp_shelf", "wall"),
                alt="new_roll", note="the same roll wrapped from above"),
        Contact("roll_onto_spindle_L", "L", "power", (0.02, 0.02, 0.90), n=X, t=Z, r=0.06, free=(-60, -30, 0, 30, 60),
                note="handover at the midline: the left hand holds the new roll while the right threads the spindle"),
        Contact("roll_into_holder", "R", "palm", (0.300, 0.105, 0.68), n=X, f=Y, free=(-90, -45, 0, 45, 90), touch=("tp_", "wall"),
                note="roll on its spindle pushed between the arms: palm on the roll's medial face"),
    ]))
    V.append(Variant("ADL-085", "Reset a tripped GFCI outlet (seated variant: outlet on the wall beside the chair at 0.85 m)",
                     "wall", W + [B("outlet", 0.425, 0.45, 0.015, 0.085, 0.79, 0.91)], [
        Contact("reset_button", "R", "press", (0.420, 0.05, 0.85), n=NZ, f=X, free=(-90, -45, 0, 45, 90), touch=("outlet", "wall")),
        Contact("reset_button_at_0.40m", "R", "press", (0.420, 0.05, 0.40), n=NZ, f=X, free=(-90, -45, 0, 45, 90), touch=("outlet", "wall"),
                required=False, note="context: the same outlet at a common 0.40 m receptacle height"),
    ]))
    win = [B("window_sash_upper", 0.455, 0.475, -0.20, 0.40, 1.05, 1.50), B("window_sill", 0.40, 0.45, -0.20, 0.40, 0.58, 0.60)]
    V.append(Variant("ADL-087", "Close and lock a window (seated variant: a low double-hung window in the wall beside the chair)",
                     "wall", W + win + [B("window_sash_lower", 0.425, 0.445, -0.20, 0.40, 0.75, 1.20)], [
        Contact("sash_top_rail", "R", "palm", (0.43, 0.10, 1.215), n=NZ, f=X, free=(-60, -30, 0, 30, 60), touch=("window", "wall"),
                note="lower sash raised 0.15 m: push down on its top rail"),
        Contact("sash_top_rail_closed", "R", "palm", (0.43, 0.10, 1.065), n=NZ, f=X, free=(-60, -30, 0, 30, 60), touch=("window", "wall")),
        Contact("bottom_rail_lift", "R", "hook", (0.415, 0.10, 0.775), n=X, t=NY, r=0.008, free=(-60, -30, 0, 30, 60), touch=("window", "wall"),
                required=False, note="alternative: pull the sash down by its bottom-rail lift"),
        Contact("sash_lock", "R", "pinch", (0.415, 0.05, 1.075), n=NZ, f=X, free=(-60, -30, 0, 30, 60), touch=("window", "wall"),
                note="cam lock on the meeting rail (sash closed), turned ~180 deg about a vertical axis"),
    ]))
    # recessed mirrored medicine cabinet (shared by 059 and 063): opening in the wall plane x 0.45, y -0.16..0.20,
    # z 0.80..1.28, interior 0.12 deep (x 0.45..0.57), one shelf at 1.06 m (usable shelf <= 44 in: 1991 ADAAG 4.23.9),
    # a mirrored door flush with the wall, hinged on its far edge (y 0.20), a pull near its near edge
    W_cut = [B("wall_lo", 0.45, 0.57, -0.9, 0.9, 0.0, 0.80), B("wall_hi", 0.45, 0.57, -0.9, 0.9, 1.28, 2.2),
             B("wall_back", 0.45, 0.57, -0.9, -0.16, 0.80, 1.28), B("wall_front", 0.45, 0.57, 0.20, 0.9, 0.80, 1.28),
             B("medcab_back", 0.57, 0.60, -0.16, 0.20, 0.80, 1.28), B("medcab_shelf", 0.45, 0.57, -0.16, 0.20, 1.055, 1.065)]
    V.append(Variant("ADL-063", "Clean a mirror (seated variant: the mirrored door of a recessed medicine cabinet beside the chair; spray and folded cloth inside it)",
                     "wall", W_cut, [
        Contact("door_pull", "R", "pinch", (0.435, -0.13, 1.04), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall", "medcab"),
                note="pull near the door's near edge (door closed, flush with the wall)"),
        Contact("door_open_90", "R", "pinch", (0.105, 0.19, 1.04), n=Y, f=NX, free=(-90, -45, 0, 45, 90),
                note="the open door (90 deg) lies in the plane y 0.20 from x 0.45 to 0.09: pulled shut by its free edge"),
        Contact("spray_on_bottom", "R", "power", (0.50, 0.02, 0.90), n=Y, t=Z, r=0.03, free=(-60, -30, 0, 30, 60), touch=("wall", "medcab"),
                note="spray bottle (r 0.03, 0.24 tall) standing on the cabinet floor (0.80)"),
        Contact("cloth_on_shelf", "R", "pinch", (0.50, 0.0, 1.075), n=NZ, f=X, free=(-60, -30, 0, 30, 60), touch=("wall", "medcab")),
        Contact("mirror_low_near", "R", "palm", (0.425, -0.14, 0.84), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall", "medcab")),
        Contact("mirror_low_far", "R", "palm", (0.425, 0.18, 0.84), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall", "medcab")),
        Contact("mirror_high_near", "R", "palm", (0.425, -0.14, 1.24), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall", "medcab")),
        Contact("mirror_high_far", "R", "palm", (0.425, 0.18, 1.24), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall", "medcab")),
    ]))
    V.append(Variant("ADL-059", "Pour liquid medicine into a dosing cup (seated variant: recessed medicine cabinet in the wall beside the chair; pour at the table)",
                     "wall", W_cut + T_narrow, [
        Contact("door_pull", "R", "pinch", (0.435, -0.13, 1.04), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall", "medcab")),
        Contact("bottle_on_bottom", "R", "power", (0.50, 0.03, 0.86), n=Y, t=Z, r=0.025, free=(-60, -30, 0, 30, 60), touch=("wall", "medcab"),
                note="bottle (r 0.025, 0.11 tall) on the cabinet floor (0.80 m)"),
        Contact("bottle_hold_L", "L", "power", (-0.02, 0.10, 0.86), n=_u((0.6, 0.8, 0)), t=Z, r=0.025, free=(-60, -30, 0, 30, 60),
                pair="cap_push_turn_R"),
        Contact("cap_push_turn_R", "R", "pinch", (-0.02, 0.12, 0.94), n=NZ, f=Y, free=(-90, -45, 0, 45, 90)),
        Contact("pour_R", "R", "power", (0.12, 0.13, 0.86), n=Y, t=(-0.985, 0, -0.17), r=0.025, free=(-60, -30, 0, 30, 60),
                note="bottle tilted ~100 deg, mouth over the dosing cup at (0.03, 0.15, 0.78)"),
        Contact("door_open_90", "R", "pinch", (0.105, 0.19, 1.04), n=Y, f=NX, free=(-90, -45, 0, 45, 90),
                note="the open door: pulled shut by its free edge"),
    ]))
    return V


# ---- solving ---------------------------------------------------------------------------------------------------------
ERR_MODE = "final"          # Kin.solve's err mode for this checker ("legacy" reproduces results before 2026-11-16)


def build_kin(workdir=None):
    from hoigenbench.sim.env import Env
    from hoigenbench.skills.kin import Kin
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        env = Env(task, overrides={"scene": {"furniture": [CHAIR], "objects": []}}, workdir=workdir)
    kin = Kin(env.info)
    # 2026-11-16: a checker judges the error at the returned posture (Kin.solve err="final";
    # the legacy value is measured before the solver's last step and under-reports an unsettled solve). Results
    # written before 2026-11-16 03:00 used the legacy value.
    kin.solve_defaults["err"] = ERR_MODE
    return env, kin


def hand_points(kin) -> dict:
    """{side: {kind: local point (hand-link frame)}} measured on the model at its seated start (relaxed hand), the press
    point with the index extended."""
    from hoigenbench.skills.kin import SIDE
    out = {}
    q0 = kin.d.qpos.copy()
    for s in ("R", "L"):
        S = SIDE[s]
        H = kin.wrist(s)
        loc = lambda p: H.R.T @ (np.asarray(p) - H.p)
        bp = lambda b: loc(kin.d.xpos[kin.m.body(b).id])
        fsign = -1.0 if s == "R" else 1.0               # fingers along -x (R) / +x (L)
        palm = (bp(f"{S}Hand_pad_thenar") + bp(f"{S}Hand_pad_hypothenar")) / 2 + np.array([0, 0, -0.010])
        hook = np.mean([bp(f"{S}Hand{f}2") for f in ("Index", "Middle", "Ring")], axis=0) + np.array([0, 0, -0.012])
        pinch = (loc(kin.site(f"{S}HandThumbEnd")) + loc(kin.site(f"{S}HandIndexEnd"))) / 2
        kin.set_commanded({f"{s}_index_mcp_flex": 0.0, f"{s}_index_curl": 0.0})
        H2 = kin.wrist(s)
        press = H2.R.T @ (kin.site(f"{S}HandIndexEnd") - H2.p)
        kin.d.qpos[:] = q0
        kin._fk()
        out[s] = {"palm": palm, "hook": hook, "pinch": pinch, "press": press, "fsign": fsign}
    return out


def local_point(hp, c: Contact) -> np.ndarray:
    P = hp[c.side]
    if c.kind == "power":
        return P["palm"] + np.array([P["fsign"] * 0.015, 0.0, -(c.r + 0.004)])
    if c.kind == "hook":
        return P["hook"] + np.array([0.0, 0.0, -c.r])
    return P[c.kind]


def lean_totals(lean: dict) -> dict:
    tot = {"flex": 0.0, "rot": 0.0, "lat": 0.0}
    for k, v in (lean or {}).items():
        tot[k.split("_")[-1]] += float(v)
    return {k: round(v, 1) for k, v in tot.items()}


def moderate(tot: dict) -> bool:
    return tot["flex"] <= MODERATE["flex"] and abs(tot["rot"]) <= MODERATE["rot"] and abs(tot["lat"]) <= MODERATE["lat"]


def fixture_keepouts(boxes, touch) -> list:
    from hoigenbench.skills.kin import KeepOut
    out = []
    for b in boxes:
        touched = any(b.name.startswith(p) for p in touch)
        links = ("upper", "forearm") if touched else ("upper", "forearm", "hand", "fingers")
        out.append(KeepOut("box", (b.c, b.h), links, None, b.name))
    return out


def _summ(sol, names_arm) -> dict:
    marg = {k: v for k, v in sol.margins.items() if k in names_arm and "_clav_" not in k}
    clav = {k: v for k, v in sol.margins.items() if k in names_arm and "_clav_" in k}
    jmin = min(marg, key=marg.get) if marg else None
    tm = sol.tendon_margins or {}
    tmin = min(tm, key=tm.get) if tm else None
    return {"ok": bool(sol.ok), "pos_err_mm": round(sol.pos_err_m * 1e3, 1), "rot_err_deg": round(math.degrees(sol.rot_err_rad), 1),
            "lean_deg": lean_totals(sol.lean_deg), "min_margin_deg": None if jmin is None else round(marg[jmin], 1),
            "min_margin_joint": jmin, "clav_min_margin_deg": round(min(clav.values()), 1) if clav else None,
            "arm_margins_deg": {k.split("_", 1)[1]: round(v, 1) for k, v in marg.items()}, "coupled_min_deg": None if tmin is None else round(tm[tmin], 1), "coupled_min": tmin,
            "keepout_intrusion_mm": round(sol.keepout_violation_m * 1e3, 1), "penetration_mm": round(sol.penetration_m * 1e3, 1),
            "note": sol.note}


def _key(s) -> tuple:
    lean = sum(abs(v) for v in s.lean_deg.values())
    return (0 if s.ok else 1, round(s.keepout_violation_m * 1e3, 0),
            s.pos_err_m * 1e3 + math.degrees(s.rot_err_rad) if not s.ok else 0.0,
            lean - 0.5 * min(min(s.margins.values()), 12.0))


def _lhs_unit(n: int, dim: int) -> np.ndarray:
    """n Latin-hypercube points in [0.1, 0.9]^dim from a fixed seed (doubles only: the PCG64 stream is stable)."""
    rng = np.random.default_rng(LHS_SEED)
    perm = np.argsort(rng.random((dim, n)), axis=1).T
    return 0.1 + 0.8 * (perm + rng.random((n, dim))) / n


def arm_starts(kin, side, q_base) -> list[np.ndarray]:
    """Start postures for the multi-start pass: q_base with the 7 distal arm joints (shoulder flex .. wrist dev; the
    clavicle, trunk, other arm and hand kept) set to each of kin.SEEDS (as kin.solve's restarts set them) and to
    N_LHS_STARTS Latin-hypercube points over their margin-limited ranges."""
    from hoigenbench.skills.kin import ARM, SEEDS
    names = [f"{side}_{j}" for j in ARM[2:]]
    ids, _, _, lo_m, hi_m = kin._limits(names, MARGIN_DEG)
    qa = kin.qadr[ids]
    out = []
    for sd in SEEDS:
        q = q_base.copy()
        q[qa] = np.radians(sd)
        out.append(q)
    for u in _lhs_unit(N_LHS_STARTS, len(names)):
        q = q_base.copy()
        q[qa] = lo_m + u * (hi_m - lo_m)
        out.append(q)
    return out


def _with_arm(kin, side, q_base, q_src) -> np.ndarray:
    """q_base with the side's arm joints (clavicle .. wrist) taken from q_src (a warm start; trunk kept at q_base, so
    kin.solve still measures the lean from the seated start)."""
    from hoigenbench.skills.kin import arm_joints
    q = q_base.copy()
    qa = kin.qadr[[kin.index[n] for n in arm_joints(side)]]
    q[qa] = q_src[qa]
    return q


def choose(kin, side, goals, cands, warm=(), sweep=False, good=None, light=False, **kw):
    """Robust candidate choice from the model's current pose (restored afterwards). Returns (index, IKSolution).
    `good(s)` ends the search (default: s.ok; an ok solution is a proof of reach, so the later passes only run when
    nothing good was found and A contacts cost what they did); otherwise the best by _key is returned.

    Pass 1 (the cheap pass, unchanged): the untilted candidates from the start pose, the tilted ones only if none is good.
    Pass 2 (warm): each warm (index, IKSolution) of a stricter class (arm only before a trunk class, ...) is itself a
    point of this class, so it competes as a result (monotone classes), and its arm posture is a start for its own
    candidate and for the pass-1 leaders.
    Pass 3 (multi-start): the TOP_CANDIDATES best candidates from every arm_starts() posture (kin.SEEDS, as the
    original single restart had, plus the Latin-hypercube points); light=True: the original restart only (the best candidate x kin.SEEDS).
    Pass 4 (sweep; sweep=True, and only while nothing is even ok): every other candidate from each kin.SEEDS posture. The leaders of pass 1 are
    themselves chosen by chaotic residuals: on 4.0.1 cans_in_pantry place_right is ok for one tilt only (4 of 432
    candidate x start pairs) and that tilt was not a leader."""
    good = good or (lambda s: s.ok)
    q_base = kin.d.qpos.copy()
    per = {}                                         # candidate index -> best key
    best, hit = None, None                           # (key, index, solution): overall / good ones

    def take(i, s):
        nonlocal best, hit
        k = _key(s)
        if i not in per or k < per[i]:
            per[i] = k
        if best is None or k < best[0]:
            best = (k, i, s)
        if good(s) and (hit is None or k < hit[0]):
            hit = (k, i, s)
        return good(s)

    def run(i, q0):
        kin.d.qpos[:] = q0
        kin._fk()
        return take(i, kin.reachable(side, goals[i], restarts=False, **kw))

    try:
        untilted = [i for i, (_, m) in enumerate(cands) if m["tilt"] is None]
        tilted = [i for i in range(len(cands)) if i not in untilted]
        found = False
        for group in (untilted, tilted):
            for i in group:
                found = run(i, q_base) or found
            if found:
                return hit[1], hit[2]
        for wi, ws in warm:
            if take(wi, ws):
                return hit[1], hit[2]
        leaders = sorted(per, key=per.get)[:TOP_CANDIDATES]
        for wi, ws in warm:
            q0 = _with_arm(kin, side, q_base, ws.qpos)
            for i in dict.fromkeys([wi] + leaders):
                if run(i, q0):
                    return hit[1], hit[2]
        starts = arm_starts(kin, side, q_base)
        if light:
            from hoigenbench.skills.kin import SEEDS
            starts, leaders, sweep = starts[:len(SEEDS)], leaders[:1], False
        for q0 in starts:
            for i in leaders:
                if run(i, q0):
                    return hit[1], hit[2]
        if sweep and not best[2].ok:
            from hoigenbench.skills.kin import SEEDS
            for q0 in starts[:len(SEEDS)]:
                for i in range(len(cands)):
                    if i not in leaders and run(i, q0):
                        return hit[1], hit[2]
        return best[1], best[2]
    finally:
        kin.d.qpos[:] = q_base
        kin._fk()


def solve_contact(kin, hp, c: Contact, boxes, base_ko, q_start, trunk_q0, from_qpos=None) -> dict:
    """Classes A / B / C / C* / D of one contact (module docstring). Required contacts (they set the task's class)
    get the sweep in the two searches that decide B (trunk_free, trunk_moderate); optional ones only passes 1-3; the
    margin1 search (C* vs D, both failing) is the original (light) one."""
    from hoigenbench.skills.kin import Pose, arm_joints
    cands = candidates(c)
    loc = local_point(hp, c)
    goals = [Pose(np.asarray(c.p, float) - R @ loc, R) for R, _ in cands]
    ko = base_ko[c.side] + fixture_keepouts(boxes, c.touch)
    hq = {f"{c.side}_index_mcp_flex": 0.0, f"{c.side}_index_curl": 0.0} if c.kind == "press" else None
    arm = set(arm_joints(c.side))
    kin.d.qpos[:] = q_start if from_qpos is None else from_qpos
    kin._fk()
    rec = {"cid": c.cid, "side": c.side, "kind": c.kind, "p": [round(float(v), 3) for v in c.p], "required": c.required,
           "touch": list(c.touch), "note": c.note, "n_candidates": len(goals),
           "shoulder_dist_m": round(float(np.linalg.norm(np.asarray(c.p) - kin.shoulder(c.side))), 3)}
    kw = dict(keep_out=ko, margin_deg=MARGIN_DEG, hand_q=hq, w_center=W_CENTER)
    i0, s0 = choose(kin, c.side, goals, cands, trunk=False, **kw)
    rec["arm_only"] = _summ(s0, arm) | {"cand": cands[i0][1]}
    if from_qpos is not None:                       # the other hand's trunk is fixed: arm only
        rec["class"] = "A" if s0.ok else "D"
        rec["with_pair_trunk"] = True
        return rec
    if s0.ok:
        rec["class"] = "A"
        return rec
    sweep = bool(c.required)
    is_b = lambda s: s.ok and moderate(lean_totals(s.lean_deg))
    # trunk_mode "always": kin's "auto" would first re-solve the arm alone from the same start, i.e. repeat arm_only's
    # pass 1 exactly (not ok, or the class would be A); arm_only's best is a warm entry instead
    i1, s1 = choose(kin, c.side, goals, cands, trunk=True, trunk_mode="always", warm=[(i0, s0)], sweep=sweep, good=is_b,
                    **kw)
    rec["trunk_free"] = _summ(s1, arm) | {"cand": cands[i1][1]}
    if is_b(s1):
        rec["class"], rec["solution"] = "B", "trunk_free"
        rec["_qpos"] = s1.qpos
        return rec
    bounds = {j: (trunk_q0[j] - math.radians(v), trunk_q0[j] + math.radians(v)) for j, v in MOD_CAPS.items()}
    i2, s2 = choose(kin, c.side, goals, cands, trunk=True, trunk_mode="always", trunk_bounds=bounds,
                    warm=[(i0, s0), (i1, s1)] if s1.ok else [(i0, s0)], sweep=sweep, good=is_b, **kw)
    rec["trunk_moderate"] = _summ(s2, arm) | {"cand": cands[i2][1]}
    if _key(s2) < _key(s1):                         # the moderate box lies inside the full trunk range (monotone)
        i1, s1 = i2, s2
        rec["trunk_free"] = rec["trunk_moderate"] | {"from": "trunk_moderate"}
    if is_b(s2):
        rec["class"], rec["solution"] = "B", "trunk_moderate"
        rec["_qpos"] = s2.qpos
        return rec
    if s1.ok:
        rec["class"], rec["solution"] = "C", "trunk_free"
        rec["_qpos"] = s1.qpos
        return rec
    # C* vs D (both fail without a decision): the original search (pass 1 + its seed restarts on the best candidate) + the warm
    # entries, no wider multi-start
    i3, s3 = choose(kin, c.side, goals, cands, trunk=True, keep_out=ko, margin_deg=1.0, hand_q=hq, w_center=W_CENTER,
                    warm=[(i0, s0), (i1, s1), (i2, s2)], light=True)
    rec["trunk_free_margin1"] = _summ(s3, arm) | {"cand": cands[i3][1]}
    if s3.ok:
        rec["class"], rec["solution"] = "C*", "trunk_free_margin1"
        rec["_qpos"] = s3.qpos
    else:
        rec["class"] = "D"
        rec["shortfall_mm"] = min(rec[k]["pos_err_mm"] for k in ("arm_only", "trunk_free", "trunk_moderate", "trunk_free_margin1"))
    return rec


def body_clearance(kin, boxes) -> dict:
    """Min distance (m) from the seated body's collision geoms to each fixture box at the start pose (< 0: inside)."""
    from hoigenbench.skills.kin import _point_box
    m, d = kin.m, kin.d
    subj = set()
    for b in range(m.nbody):
        nm = m.body(b).name
        if nm not in ("world", "chair") and not nm.startswith("table"):
            subj.add(b)
    out = {}
    geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in subj and (int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))]
    for bx in boxes:
        best = (np.inf, None)
        for g in geoms:
            t = int(m.geom_type[g])
            c = d.geom_xpos[g]
            if t == kin.mj.mjtGeom.mjGEOM_CAPSULE:
                r, hl = float(m.geom_size[g, 0]), float(m.geom_size[g, 1])
            elif t == kin.mj.mjtGeom.mjGEOM_SPHERE:
                r, hl = float(m.geom_size[g, 0]), 0.0
            else:
                r, hl = float(m.geom_rbound[g]), 0.0
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * hl
            for s in np.linspace(-1, 1, 9):
                dist, _ = _point_box(c + s * ax, bx.c, bx.h, np.eye(3))
                if dist - r < best[0]:
                    best = (dist - r, m.body(int(m.geom_bodyid[g])).name)
        out[bx.name] = {"clearance_mm": round(best[0] * 1e3, 1), "body": best[1]}
    return out


def reach_maps(kin, hp, base_ko, q_start, trunk_q0) -> dict:
    """Class grids (A/B/C/C*/D) for generic contacts, to place fixtures: (1) a side wall at x = 0.45 m (the ADA 604.2
    water-closet-to-wall distance) and at 0.55 m: the right palm flat on the wall (palm +x) and the right index pressing
    into it, over y (forward) x z (height); (2) over drink_water's table: the right hand's palm-down power grip of a
    0.015 m handle (thumb toward -x), over x, y (forward) and z."""
    out = {"side_wall": {}, "table_power_R": {}}
    ys, zs = (-0.30, -0.15, 0.0, 0.15, 0.30), (0.50, 0.70, 0.90, 1.10, 1.30)
    for wx in (0.45, 0.55):
        boxes = side_wall(x=wx)
        for kind in ("palm", "press"):
            grid = {}
            for z in zs:
                for y in ys:
                    if kind == "palm":
                        c = Contact("map", "R", "palm", (wx - 0.02, y, z), n=X, f=Z, free=(-90, -45, 0, 45, 90), touch=("wall",))
                    else:
                        c = Contact("map", "R", "press", (wx - 0.004, y, z), n=NZ, f=X, free=(-90, -45, 0, 45, 90), touch=("wall",))
                    r = solve_contact(kin, hp, c, boxes, base_ko, q_start, trunk_q0)
                    best = r.get(r.get("solution", "arm_only"), r["arm_only"])
                    grid[f"{y:+.2f},{z:.2f}"] = {"class": r["class"], "lean": best["lean_deg"]}
            out["side_wall"][f"x{wx:.2f}_{kind}"] = grid
            print(f"side wall x {wx:.2f} {kind}: rows z (high to low), columns y {ys}")
            for z in reversed(zs):
                print(f"  z {z:.2f}: " + " ".join(f"{grid[f'{y:+.2f},{z:.2f}']['class']:>2s}" for y in ys))
            sys.stdout.flush()
    T = table()
    xs, ys2, zs2 = (-0.25, 0.0, 0.25), (0.05, 0.15, 0.25, 0.35, 0.45), (0.80, 0.95, 1.10)
    for x in xs:
        grid = {}
        for z in zs2:
            for y in ys2:
                c = Contact("map", "R", "power", (x, y, z), n=NZ, t=NX, r=0.015, free=(-60, -30, 0, 30, 60))
                r = solve_contact(kin, hp, c, T, base_ko, q_start, trunk_q0)
                best = r.get(r.get("solution", "arm_only"), r["arm_only"])
                grid[f"{y:.2f},{z:.2f}"] = {"class": r["class"], "lean": best["lean_deg"]}
        out["table_power_R"][f"x{x:+.2f}"] = grid
        print(f"table, right palm-down power grip, x {x:+.2f}: rows z (high to low), columns y {ys2}")
        for z in reversed(zs2):
            print(f"  z {z:.2f}: " + " ".join(f"{grid[f'{y:.2f},{z:.2f}']['class']:>2s}" for y in ys2))
        sys.stdout.flush()
    return out


RANK = {"A": 0, "B": 1, "C": 2, "C*": 3, "D": 4}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.validation.seated_reach")
    ap.add_argument("--only", nargs="*", default=None, help="variant ids (e.g. ADL-053)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--workdir", default=None, help="where the scene XML is written (default: the Env default)")
    ap.add_argument("--maps", action="store_true", help="also compute the side-wall and table reach maps")
    ap.add_argument("--maps-only", action="store_true", help="only the reach maps (written next to --out as *_maps.json)")
    a = ap.parse_args(argv)
    from hoigenbench.skills.kin import TRUNK
    t0 = time.time()
    env, kin = build_kin(a.workdir)
    q_start = kin.d.qpos.copy()
    trunk_q0 = kin.get(list(TRUNK))
    hp = hand_points(kin)
    base_ko = {s: kin.default_keep_outs(None, s, table=False, objects=False) for s in ("R", "L")}
    body = {"shoulder_R": np.round(kin.shoulder("R"), 3).tolist(), "shoulder_L": np.round(kin.shoulder("L"), 3).tolist(),
            "trunk_start_deg": {k: round(math.degrees(v), 1) for k, v in trunk_q0.items()},
            "hand_points_R_mm": {k: (np.round(np.asarray(v) * 1e3, 1).tolist() if k != "fsign" else v) for k, v in hp["R"].items()}}
    res = {"what": "seated variants: kinematic reach check (hoigenbench/validation/seated_reach.py)", "date": time.strftime("%Y-%m-%d %H:%M"),
           "margin_deg": MARGIN_DEG, "w_center": W_CENTER, "moderate_lean_deg": MODERATE, "moderate_caps_deg": MOD_CAPS, "tilt_deg": TILT_DEG,
           "body": body, "variants": []}
    if a.maps or a.maps_only:
        res["maps"] = reach_maps(kin, hp, base_ko, q_start, trunk_q0)
        if a.maps_only:
            out = Path(a.out).with_name(Path(a.out).stem + "_maps.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            print(f"wrote {out}")
            return 0
    for v in variants():
        if a.only and v.vid not in a.only:
            continue
        tv = time.time()
        recs = {}
        for c in v.contacts:
            recs[c.cid] = solve_contact(kin, hp, c, v.boxes, base_ko, q_start, trunk_q0)
        # simultaneous pairs (one trunk carries both arms): when one hand needs a lean and the other reached arm-only,
        # the other is re-solved arm-only from the first one's leaned posture
        for c in v.contacts:
            if not (c.pair and c.pair in recs):
                continue
            a_, b_ = recs[c.cid], recs[c.pair]
            ca, cb = c, next(x for x in v.contacts if x.cid == c.pair)
            if "_qpos" in a_ and "_qpos" in b_:
                a_["pair_note"] = b_["pair_note"] = "both hands lean independently: trunk postures not reconciled"
            for first, second, cs in ((a_, b_, cb), (b_, a_, ca)):
                if "_qpos" in first and second["class"] == "A":
                    r2 = solve_contact(kin, hp, cs, v.boxes, base_ko, q_start, trunk_q0, from_qpos=first["_qpos"])
                    second["with_pair_trunk_of"] = first["cid"]
                    second["with_pair_trunk_class"] = r2["class"]
                    second["with_pair_trunk_margin"] = r2["arm_only"]
        kin.d.qpos[:] = q_start
        kin._fk()
        for r in recs.values():
            r.pop("_qpos", None)
        req = []
        groups = {}
        for c in v.contacts:
            r = recs[c.cid]
            r["alt"] = c.alt
            if not c.required:
                continue
            if c.alt:
                groups.setdefault(c.alt, []).append(r)
            else:
                req.append(r)
        req += [min(g, key=lambda r: RANK[r["class"]]) for g in groups.values()]
        worst = max(req, key=lambda r: RANK[r["class"]]) if req else None
        pair_flags = [r["cid"] for r in recs.values() if r.get("with_pair_trunk_class") not in (None, "A")]
        rv = {"vid": v.vid, "name": v.name, "family": v.family, "note": v.note,
              "class": worst["class"] if worst else None, "worst_contact": worst["cid"] if worst else None,
              "pair_conflicts": pair_flags,
              "fixtures": [{"name": b.name, "lo": [round(x, 3) for x in b.lo], "hi": [round(x, 3) for x in b.hi]} for b in v.boxes],
              "body_clearance": body_clearance(kin, v.boxes),
              "contacts": list(recs.values()), "seconds": round(time.time() - tv, 1)}
        res["variants"].append(rv)
        print(f"{v.vid} {rv['class']:2s} (worst {rv['worst_contact']}) {rv['seconds']:.0f} s  {v.name}")
        for r in recs.values():
            best = r.get(r.get("solution", "arm_only"), r["arm_only"])
            extra = f" pair-trunk {r['with_pair_trunk_class']}" if r.get("with_pair_trunk_class") else ""
            print(f"    {r['cid']:24s} {r['side']} {r['kind']:5s} {r['class']:2s} {'' if r['required'] else '(opt)':5s} "
                  f"d_sh {r['shoulder_dist_m']:.2f} lean {best['lean_deg']} margin {best['min_margin_deg']} ({best['min_margin_joint']}) "
                  f"coupled {best['coupled_min_deg']} err {best['pos_err_mm']} mm/{best['rot_err_deg']} deg "
                  f"ko {best['keepout_intrusion_mm']}/{best['penetration_mm']} mm{extra}")
        bc = {k: v2["clearance_mm"] for k, v2 in rv["body_clearance"].items() if v2["clearance_mm"] < 20}
        if bc:
            print(f"    body clearance < 20 mm: {bc}")
        sys.stdout.flush()
    res["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {out} ({res['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
