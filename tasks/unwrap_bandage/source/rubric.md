# unwrap_bandage (ADL-060 "Unwrap an adhesive bandage"): rubric specification

2026-11-15. STATUS pending_physics (task.yaml header). Implementation:
tasks/unwrap_bandage/rubric.py; fakes: tasks/unwrap_bandage/fakes.py; tests: tests/test_rubric_unwrap_bandage.py.

ADL text: "Open the box flap, take out one bandage, tear open the wrapper, and peel off both backing tabs without
letting the bandage stick to itself." Success: "Bandage fully unwrapped with backing removed and not stuck to itself."

## 0. Primitives

- **Logged (planned):** object `box` (built today), extra/box_flap_q (rad, 0 = closed); objects wrapper, bandage (the
  pad's frame), tab_1 (covers landmarks 0-1), tab_2 (landmarks 4-5); extra/bandage_verts (6 centre-line landmarks:
  0 = -x end, 1 = -x adhesive middle, 2 / 3 = the pad's edges, 4 = +x adhesive middle, 5 = +x end); contacts.
- **Derived:** tab off (tab-pad distance >= 3 cm, no tab-strip contact, 0.2 s, a hand on the tab within 1 s before);
  stuck (two landmarks >= 2 apart within 3 mm); span (landmark 5 - landmark 0).
- **Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | box opened | after E1: flap >= 60 deg, a hand on the box |
| E3 | bandage taken out | after E2: the wrapper lifted >= 3 cm and wholly outside the box (CHOICE UB-2), a hand on it, 0.2 s |
| E4 | wrapper opened | after E3: pad >= 86 mm from the wrapper's frame (clear of the wrapper; CHOICE UB-1), a hand on the bandage, and the front sheet turned >= 5 deg about its fold at some time up to then (extra/wrapper_fold_q; CHOICE UB-3) |
| E5 | first tab off | after E4: the first tab off |
| E6 | both tabs off | the second tab off |
| E7 | hands home | after E6: both wrists home, hands off, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | order | E1<E2<E3<E4<E5<=E6<E7 |
| M2 | 2 | seated | K.check_seated (x progress) |
| M3 | 4 | time | E1 -> E7 full <= 40 s, 0 at 75 s |
| M4 | 3 | reach for the box | path ratio of the hand on the box to E2 |
| M5 | 6 | plausible motion | K.check_plausibility (x progress) |
| M6 / M7 | 3 / 3 | hands home | K.check_home, gated E6 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | fingertip pinch on the tabs | share of the hand force on the tabs (up to each tab's E5 / E6 frame) from thumb / index / middle tips: full >= 80 %, 0 at 40 %; gated E5 |
| C2 | 5 | box not knocked | box displacement with no hand on it, from E3: full <= 1 cm, 0 at 5 cm; gated E3 |
| C3 | 7 | grip on the light wrapper | the light-object ABSOLUTE band on the summed hand normal force while one hand alone holds it up (median): 0.5 / 1 / 5 / 15 N; gated E4 |
| C4 | 5 | nothing else touched | allowed contacts (x progress); forearms may touch the light parts (hole 11) |
| C5 | 7 | fingers off the exposed adhesive | share of hand-strip contact frames after a tab is off with the contact nearest that tab's landmarks: full <= 10 %, 0 at 50 %; gated E6 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 4 | box opened | E2 |
| X2 | 5 | one bandage taken out | E3 |
| X3 | 8 | wrapper opened, bandage out | E4 |
| X4 | 14 | both tabs off (success, part 1) | tabs off / 2 |
| X5 | 10 | not stuck to itself (success, part 2) | never stuck after E6 and end span >= 85 % of 76 mm; gated E6 |
| X6 | 4 | end state | last frame: both tabs >= 3 cm from the pad, no hand on the strip, the strip moved < 5 mm over the last 0.5 s; gated E6 |

## 4. Gating and anti-exploit

1. touch-only (hole 1): tab removal needs the tab away from the pad and a hand on it; C-items gated on E3 / E4 / E5 / E6.
2. force sums (hole 2): no push / pull item; C3 is a grip (magnitudes are right there).
3. repeats (hole 3): no count item; each tab counts once.
4. release tap (hole 4): the end state reads the strip's motion over 0.5 s, not a release frame.
5. outcome gated on manner (hole 5): pinch, grip, adhesive handling and the box are manner (`palm_peel`, `squeeze`,
   `adhesive_touched`, `box_knocked`).
6. starts interpenetrate (hole 6): one object (perturbation.yaml).
7. goal by an object nobody carries (hole 7): a tab counts only with a hand on it in the second before
   (`tab_contactless`).
8. free points (hole 8): C-items gated, X5 / X6 / homes on E6.
9. end state held (hole 9): X6 needs no hand on the strip (`strip_kept`).
10. carrying as pushing (hole 10): C2 counts the box's motion only with no hand on it.
11. limp material on the arms (hole 11): forearms allowed on the planned light parts.
13. handover (hole 13): every event takes either hand (`hands_swapped`).
20. empty window (hole 20): C1 returns 0 with no hand force on a tab; C3 0 with no held frames; C5 is gated on E6
    (which needs hands on both tabs).
Holes 12, 14-19, 21, 22 do not apply.
Today's physics: `box_closed_today` scores 1.5.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S / REST_S / CARRY_S | 0.2 / 0.5 / 1.0 s | chosen | as drink_water / tv_remote |
| FLAP_OPEN | 60 deg | chosen | open enough to reach in |
| OUT_D | 86 mm | derived (CHOICE UB-1; was 4 cm, chosen) | the wrapper's half-length 47.5 mm (~60 x 95 mm wrapper [E]) + the strip's half-length 38 mm: the strip is clear of the wrapper whichever way it is drawn out |
| FOLD_OPEN | 5 deg | chosen (UB-3) | the wrapper opened: the seal holds only within 0.5 mm, 5 deg puts the 93 mm front sheet's top ~8 mm off; far below a draw-out opening (rig 44 deg) |
| TAB_D | 3 cm | chosen | a ~38 mm tab peeled clear |
| STUCK_D, SPAN_MIN | 3 mm, 85 % | chosen | a fold onto itself; laid open |
| STRIP_L | 76 mm | derived | Band-Aid regular 3/4 x 3 in (U) |
| TIPS_FULL / ZERO | 80 / 40 % | chosen | a fingertip pinch |
| BOX_FULL / ZERO | 1 / 5 cm | chosen | not knocked |
| GRIP_ABS | 0.5 / 1 / 5 / 15 N | chosen (light-object rule) | object < 25 g: absolute band; ~1 N minimum grip (estimate) |
| ADH_FULL / ZERO | 10 / 50 % | chosen | fingers off the exposed adhesive |
| TIME_FULL / ZERO | 40 / 75 s | estimate / chosen | ~20 s by phases |

## 6. Assumptions from ambiguous text

The same six readings as text.md "Ambiguities and readings".

## 7. Lessons applied, and the fakes

Recurring holes above; either hand. Fakes: success 100 (planned physics), do-nothing 0, 14 EXPLOITS (incl.
`half_out`).

## 8. Feasibility status

pending_physics: adhesion on a film and 0.05 g free tabs are not available. Reach and rest: source/feasibility.md.

## 9. Changes (numbered CHOICEs)

- **CHOICE UB-1 (2026-11-15; minor, AUTHORING 14 hole 1 class).**
  - Old: E4 ("wrapper opened, bandage out", and X3's 8 points) fired once the pad was 4 cm from the wrapper's frame.
    For a strip drawn out lengthwise from a ~95 mm wrapper, that leaves 45 of its 76 mm (60 %) still inside.
  - New: OUT_D = 86 mm, the wrapper's half-length (47.5 mm) plus the strip's half-length (38 mm), so the strip is clear
    of the wrapper whichever way it is drawn out. It must be re-derived from the built wrapper's size.
  - Evidence (fakes, before -> after): `half_out` (the strip drawn 45 mm out lengthwise and held there, 60 % inside)
    100.00 -> 23.91 (X3 8 -> 0; the chain after E4 needs E4). Success, `swap` and `slow` 100 unchanged; `not_out`
    23.91 unchanged. `--qa --no-sim` READY, 14/14 exploits, 18 tests.
    Stored body runs: none (pending_physics).
- Notes for the build (not changed then):
  1. E3 "taken out" is a 3 cm lift. The planned wrapper "standing in the box" (60 mm tall at a 30 mm centre height) does
     not fit the 45 mm box with its flap shut. When the box is built, settle the wrapper's pose and read "taken out" as
     the wrapper's lowest point above the box's rim.
  2. X5 reads 6 landmarks. An end folded back by 5 mm or less passes both the 3 mm pair test (adjacent landmarks are
     not compared) and the 85 % span (a 5 mm fold leaves 66 of 76 mm). Log more landmarks (e.g. every 4 mm) when the
     strip is built.

- **CHOICE UB-2 (2026-11-25; task v3): E3 "taken out" also needs the wrapper wholly outside the box.** A correction
  (the event now measures what its text says), not a loosening; it is build note 1 above, carried out.
  - Old: wrapper frame >= 3 cm above its start, off the furniture, a hand on it, 0.2 s. The built wrapper is 88 mm long
    and stands 45 mm above the box floor, so at a 3 cm lift its lower end is still ~31 mm inside the 96 mm box.
  - New: the same AND no sampled point of the wrapper sheet (5 x 3 grid over its 88 x 40 mm) inside the box's walls
    below the rim, read in the box's frame (so a tipped or carried box is judged alike). The grid is chosen (no source).
  - Evidence (measured): a re-score of a run (the wrapper is raised and falls back) 22.88 -> 10.70: E3 at
    12.32 s -> none; X2 5 -> 0, C2 5 -> 0 (gated on E3), M1 down.
    New fake `lifted_dropped_back` (3.5 cm for 0.5 s, dropped back): no E3. The fakes now
    carry the built kit's box / wrapper sizes. taskcheck --qa READY, 15/15 exploits, 19 tests.
  - A wrapper-top rule (>= 10 mm above the rim) was rejected at the same time.
- **CHOICE UB-3 (2026-11-30; task v4): scene + E4 gate.**
  - Scene (s8_bandage KIT keys from task.yaml, builder opt-in): `pull` 3 -> 5 mm (the front sheet's free pull edge past
    the back sheet; bandage wrappers' pull-apart tabs are "usually about 3-5 millimeters", US 9,101,510 B2; the proposed
    10 mm stands 3.3 mm above the rim and props the closed flap open at reset, measured). `seal_wall`: the sealed side
    bands are paper walls between the sheets on the front sheet, so the strip cannot leave a closed wrapper sideways.
  - E4 also needs the front sheet >= 5 deg about its fold at some time up to E4 (FOLD_OPEN, chosen); a log without
    extra/wrapper_fold_q (pre-v4) gets no E4. A tightening (closes a false positive), not a loosening.
  - Evidence (measured): v3 rig, a 0.02 N sideways push (5x the strip's weight) on
    the pad of a closed wrapper: the strip leaves through the seal (fold 0 deg); v4: held at 6.5-7.5 mm off-centre up to
    1 N. New fake `strip_out_sideways` (strip out, fold 0): no E4-E6, X3 / X4 0. Success / swap / slow unchanged.
