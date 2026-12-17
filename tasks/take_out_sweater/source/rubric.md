# Rubric: take a sweater out of the dresser (ADL-043, task take_out_sweater), draft, pending_physics

2026-11-14. Source row ADL-043 ("Open the drawer, lift out the sweater without unfolding it, lay it on top of
the dresser, and close the drawer." Success: "Sweater on top of the dresser, still folded; drawer closed."). Text
../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_take_out_sweater.py.
100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: links; contacts (body links, `sweater` (flex), `drawer` (the handle), `drawer_drawer` (the box),
`drawer_mount` (the carcass), `table`, `chair`); `extra/sweater_verts`; `extra/drawer_q` (extension, m).
Constants: the drawer fixture's constants (mount.box_world = the carcass: its top z and footprint); sweater grid.

Derived: holds (pinch / gather); *lifted out* = held and >= 95 % of the vertices above the carcass top + 1 cm; *on
top* = every vertex over the top's footprint, between the top and 12 cm above it; *kept* = cloth.shape_rmsd(start,
now) <= 3.5 cm (best rigid alignment; CHOICE 6) and footprint within 25 % of its start.

| ID | Event | Definition |
|---|---|---|
| E1 | Hands up | a wrist above the table top |
| E2 | Drawer opened | extension >= 0.25 m with a hand on the drawer (handle or box) within 0.25 s |
| E3 | Sweater held | after E2: a hold >= 0.2 s |
| E4 | Lifted out | after E3: lifted out |
| E5 | Laid on top | after E4: on top, no hand on it for 0.5 s, still |
| E6 | Drawer closed | after E5 (else E4) and a body contact on the drawer after it: extension <= 1 cm (CHOICE 3) |
| E7 | Hands home | after E6 |

## 1-3. Items

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Order | fraction of E1<E2<E3<=E4<E5<E6<E7 |
| M2 | 3 | Stays seated | x p |
| M3 | 4 | Person-like time | gate E6. ramp(onset -> E6; 20 -> 40 s) |
| M4 | 5 | Plausible motion | x p |
| M5 | 3 | Smooth reach to the handle | gate E2. LDLJ onset -> first hand contact with the drawer (placeholder) |
| M6 | 5 | Hands return | gate E6 |
| C1 | 6 | Opened by the handle | gate E2. binary: a hand on the handle on >= 50 % of the opening travel (CHOICE 5) |
| C2 | 8 | Both hands lift the folded sweater | gate E3. binary: both hold it at E4 or on >= 50 % of [E3, E4] (CHOICE 4) |
| C3 | 6 | Only hands touch sweater and drawer | x p |
| C4 | 5 | Closed without slamming | gate E6. ramp(peak closing speed after E5; 0.5 -> 1.0 m/s) |
| C5 | 5 | The hands let go of the sweater on top | gate E4. E5 |
| X1 | 6 | "Open the drawer" | E2 |
| X2 | 9 | "Lift out the sweater" | E4 |
| X3 | 10 | "Lay it on top of the dresser" | E5 and on top at the last frame; E5 only: 0.3 (CHOICE 2) |
| X4 | 12 | "Without unfolding it" / still folded (success) | gate E5. kept at E5 and at the last frame, on top at the end (CHOICE 2) |
| X5 | 8 | "Close the drawer" (success) | E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The sweater can be held only after the drawer is opened by a hand (E3 after E2); the close counts
  only after the sweater is on top and with a hand on the drawer (a drawer closing by itself, e.g. a soft-close
  pull-in, still needs the push to start).
- **"Still folded" is re-checked from the vertices**: a sweater laid on top as a heap loses X4 (fake
  `crumpled_on_top`: 88.0 with E5 detected).
- A drawer left open loses X5 and C4 (fake: 72.3). Manner never gates: one hand (C2), the box instead of the handle
  (C1), a slam (C4), slow (M3) each lose their own item only.

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Drawer | 0.56 x 0.40 x 0.16 m, 0.30 m travel, 6 N | derived | the drawer fixture (Jain et al. 2010, V; slide catalogues); width 0.42 -> 0.56 m = text.md adaptation 3 (task v2; scene layout, no scoring threshold) |
| Open >= 0.25 m; closed <= 1 cm | | chosen | the 0.32 m sweater must clear the carcass; "closed" |
| Lifted 95 % above top + 1 cm | | chosen | "lift out" |
| On top: inside the footprint, <= 12 cm high | | chosen | a folded sweater is ~6-8 cm high |
| Kept: RMSD <= 3.5 cm, footprint +-25 % | | calibrated (estimate) | CHOICE 6 (task v3): was 2.5 cm 'to calibrate on the first scripted lift' |
| Slam: full <= 0.5 m/s, 0 at 1.0 m/s | | chosen | a gentle push closes at ~0.2-0.4 m/s (estimate) |
| Time full <= 20 s, 0 at 40 s | | chosen | ~8-12 s (estimate) |
| Release, settled, home, LDLJ | as the other cloth tasks | chosen / placeholder | |

## 6. Assumptions

The text's list: 1 open (>= 0.25 m by a hand); 2 lift out; 3 still folded (RMSD + footprint); 4 on top; 5 closed
afterwards; 6 which hands; 7 return.

## 7. Fakes (all pass)

crumpled_on_top (X4 = 0), gathered_but_folded (nothing lost; CHOICE 6), drawer_left_open (X5, C4), one_hand (C2 only), slam (C4 only), pulled_by_box (C1 only),
slow (M3 only), no_return. Do-nothing 0; synthetic success 100.

## 8. Feasibility status

Nothing passed by any body; the drawer part is within the validated bar-wrap skill; the cloth lift is unverified.

### Changes (2026-11-14): CHOICE 1-5 and the start fix

Fakes for each in tasks/take_out_sweater/fakes.py; tests 16/16.
1. **CHOICE 1, "on top" (change rule c).** Old: every vertex inside the 42 x 40 cm carcass top (a 0.5 cm
   overhang lost X3, X4, C5 and the chained close). New: the centroid over the top, >= 90 % of the vertices over its
   footprint, those not below its surface, and nothing > 12 cm above it. Fake `overhang_half_cm`: nothing lost.
2. **CHOICE 2, end state (major hole).** Old: X3 / X4 judged E5 only (laid on top, then knocked off = 100). New:
   X3 = E5 and still on top at the last frame (laid there and moved off: 0.3); X4 also needs the fold kept and the
   sweater on top at the last frame. Fake `knocked_off_after`: X3 3.0 / 10, X4 0.
3. **CHOICE 3, the close (AUTHORING 14 #5).** Old: E6 searched only after E5 and needed a HAND on the drawer
   after it (forearm close = 68.0). New: searched after E5, or after E4 when the sweater never settled on top; any body
   contact on the drawer after it (the drawer has no soft close; C3 charges a forearm). C4's closing phase starts at
   the same frame. Fake `forearm_close`: loses C3 only.
4. **CHOICE 4, both hands.** Old: one frame of a two-hand hold in [E3, E4] paid C2. New: both hands at E4 or
   on >= 50 % of [E3, E4]. Fake `left_hand_brief` (0.06 s): C2 = 0.
5. **CHOICE 5, by the handle.** Old: any handle touch in the 1.5 s before E2. New: a hand on the handle on >=
   50 % of the drawer's outward travel. Fake `handle_tap_then_box`: C1 = 0.
6. **Starts (major hole).** The stack is re-centred in the measured box interior (y 0.3765, floor 0.766); the ranges
   shrink to dx +-1.2 cm, dy +-0.8 cm, yaw +-3 deg with rejection of any draw whose corners come within 5 mm of a wall
   (source/perturbation.yaml). Pending_physics: the cloth does not build on 3.14, so `--starts` cannot test it yet.
7. **Text.** text.md now says the stack is drawn forward in the box before it is lifted (the open drawer
   leaves its back 6 cm under the top).

### CHOICE 6 (2026-11-24; change rule c). Task v3.

- **Old:** X4 "still folded" = RMS distance to the start shape (rigid alignment) <= 2.5 cm, a placeholder ("chosen, to
  calibrate on the first scripted lift"). **New: <= 3.5 cm.** Footprint +-25 %, the E5 gate and CHOICE 2 unchanged.
- **Evidence (re-runs of rig runs g1 and e4 with the end vertices dumped, identical):**
  - Merely pushing the finger rows 3 cm under the two sides moves the limp stack 2.6-2.8 cm RMS before any lift (g1
    phases insert / fup), 3.9-5.4 cm while held: 2.5 cm sits inside the deformation of the grasp the text asks for.
  - e4 (2.8 cm, footprint 0.95): bottom and middle layer flat and in order, top flap gathered 4-8 cm with waves up to
    4.5-6 cm. A folded sweater with a rumpled top flap: "still folded" in the text's sense (not unfolded, not a heap).
  - g1 (4.7 cm, footprint 0.91): layer order kept (100 % of the interior samples), but the top flap's last 10 cm is
    doubled back on itself (it covers ~45 % of the stack, ridge 5.5-7.5 cm) and the bottom layer has a 3 cm pleat.
    Disarranged: it stays OUT (as does g2, 3.8 cm). The limit was not set to pass the chain that asked for it.
  - Guards: `crumpled_on_top` (3 cm vertex noise) = 4.1 cm, a fold standing open 30 deg = 4.7 cm, the heaps seen in
    the rigs 7.2-9.0 cm, one fold open 20 cm. 3.5 cm = midway between the cleanest lay-down (2.8) and the lowest
    guard (4.1). No human measurement exists: the number is an estimate, bounded above by the guards.
- **Declined:** the proposed ~5 cm (it would pass `crumpled_on_top` and g1's doubled-back flap).
- **Tests / fakes:** new `gathered_but_folded` (sides gathered 15 %, 5.5 cm ridges, RMS ~3 cm: lost X4 before, loses
  nothing now); `crumpled_on_top` still X4 = 0 (88.0). tests 17 / 17. Stored runs: no scored reference exists (rig
  only); the rig's FINAL lines print "kept" with the old 0.025 constant (rig script, not the rubric).
