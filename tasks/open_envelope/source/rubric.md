# open_envelope (ADL-022 "Open an envelope and remove the letter"): rubric specification

2026-11-15. STATUS pending_physics (task.yaml header). Implementation:
tasks/open_envelope/rubric.py; fakes: tasks/open_envelope/fakes.py; tests: tests/test_rubric_open_envelope.py.

ADL text: "Take the letter opener, slide it under the flap and slit the top edge, pull out the letter, and unfold it
flat on the desk." Success: "Envelope slit along the top; letter out and unfolded on the desk."

## 0. Primitives

- **Logged:** objects `envelope` (frame: +x along the long edge, +y = the top edge, origin at the bottom face) and
  `opener` (catalog letter_opener: blade box, tip at local +x 0.115 m; handle at local x < -0.022 m); contacts; under
  the planned physics also the entity `letter` and extra/letter_verts (12 landmarks, a 3 x 4 grid, index 3 v + u,
  v = 0 / 1/3 / 2/3 / 1 along the 279.4 mm length).
- **Constants:** the envelope's dims (size: length, width, thickness), the opener's blade part, the desk height.
- **Derived:** blade points (the tip and 4 points 1-4 cm behind it) in the envelope's frame; in_band (between the
  faces, within 15 mm of the top edge); slit frames (in band, opener-envelope contact, the opener grasped, after E2);
  slit cover (the share of the edge's 1 cm bins a blade point has passed on slit frames, running maximum); letter out
  (no landmark in the footprint within 2 cm of the plane); letter flat (span v3-v0 >= 95 % of the length, every
  landmark within 8 mm of the desk top).
- **Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the desk top |
| E2 | opener taken | lifted >= 3 cm, a hand on it, 0.2 s |
| E3 | blade under the flap | the first slit frame |
| E4 | envelope slit | after E3: slit cover >= 85 % (v3: with the fracture readout, the bins are tallied on in-band held frames after E3 and the cover is capped by the cut share of the fold) |
| E5 | letter out | after E4: letter out, a hand on the letter |
| E6 | letter unfolded flat | after E5: letter flat, no hand 0.5 s, still (< 1 cm/s); a hand on it within 1 s before |
| E7 | hands home | after E6: both wrists home, hands off, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | order | E1<E2<E3<=E4<E5<E6<E7 |
| M2 | 2 | seated | K.check_seated (x progress) |
| M3 | 4 | time | E1 -> E7 full <= 40 s, 0 at 75 s |
| M4 | 3 | reach for the opener | path ratio of the opener hand to E2 |
| M5 | 6 | plausible motion | K.check_plausibility (x progress) |
| M6 / M7 | 3 / 3 | hands home | K.check_home, gated E6 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | envelope steadied | share of the slit frames (to E5; CHOICE OE-Q1) with the other hand on the envelope: full >= 70 %, 0 at 20 %; gated E4 |
| C2 | 7 | held by the handle | share of the hand-opener force at local x <= -0.02 m while slitting: full >= 90 %, 0 at 50 %; gated E3 |
| C3 | 5 | not forced | peak NET opener force on the envelope while slitting (slit frames to E5; CHOICE OE-Q1): full <= 10 N, 0 at 25 N; gated E4 |
| C4 | 5 | nothing else touched | allowed contacts (x progress); forearms may touch the letter and envelope (hole 11) |
| C5 | 7 | grip in the human range | K.check_grip_band on the opener, band 2 / 4.5 / 6.2 / 12; gated E3 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 4 | take the opener | E2 |
| X2 | 5 | under the flap | E3 |
| X3 | 14 | slit the top edge (success, part 1) | slit cover / 0.85, capped at 1 |
| X4 | 8 | letter out | E5 |
| X5 | 10 | unfolded flat on the desk (success, part 2) | E6 |
| X6 | 4 | end state | last frame: letter flat, hands off the envelope, opener and letter; gated E6 |

## 4. Gating and anti-exploit

1. touch-only (hole 1): the slit needs the blade between the faces with contact and a grasped opener; C2 / C5 are
   gated on E3, C1 / C3 on E4.
2. force sums (hole 2): C3 takes the NET force vector (`forced`).
3. repeats (hole 3): the slit is tallied in bins, each once (`corner_wiggle`).
4. release tap (hole 4): E6 takes the first frame of a 0.5 s no-hand stretch (`tap_after`).
5. outcome gated on manner (hole 5): steadying, handle grip and grip force never gate (`no_steady`, `blade_grip`,
   `squeeze`); the opener itself is named by the ADL, so it gates the slit (`torn_by_hand`).
6. starts interpenetrate (hole 6): gaps checked before acceptance (perturbation.yaml, gaps in its comments).
7. goal by an object nobody carries (hole 7): E5 needs a hand on the letter; E6 a hand within 1 s before
   (`letter_contactless`).
8. free points (hole 8): C-items gated on E3 / E4, X6 / homes on E6.
9. end state held (hole 9): E6 needs no hand 0.5 s (`letter_kept`).
10. carrying as pushing (hole 10): none (no "stays put" item).
11. limp material on the arms (hole 11): forearms allowed on the letter and the envelope.
13. handover (hole 13): the opener hand = the hand that grasps it on more frames; C1 picks the other hand per frame.
20. empty window (hole 20): C1 / C2 / C3 return 0 when there are no slit frames (and are gated anyway).
Holes 12, 14-19, 21, 22 do not apply (no taut-cloth band, no speed band, no part moved through another, no blades
closing, no fall check, no opening rim, no parked-object item, no set-down force window, no particles).
Today's physics: `rigid_closed_today` (the blade rides on top of the closed plate) scores 18.4 with no slit. Either
hand: `left_hand_slits`.

### CHOICE OE-Q1 (2026-11-16; AUTHORING 14 hole 24)

- Old: C1 / C2 / C3 read the slit frames only up to E4, which fires at 85 % slit cover. The blade goes on to the end of
  the edge (to 9.98 s, E4 at 8.80 s in the success fake), so a forced push in the last part of the slit was never read.
- New: the slit frames are read up to the letter out (E5); the slit frames themselves (the blade in the top-edge band,
  touching the envelope, the opener held) end when the slitting does. Thresholds unchanged.
- Fake `forced_end_of_slit` (25 N 0.5-0.65 s after E4, still slitting): 100.00 -> 95.00 (C3 5 -> 0). Success and the
  other fakes unchanged.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S / REST_S / CARRY_S | 0.2 / 0.5 / 1.0 s | chosen | as drink_water / tv_remote; set down, not dropped |
| EDGE_BAND, BIN_M | 15 mm, 1 cm | chosen | "at the top edge"; tally resolution |
| SLIT_FULL | 85 % | derived / chosen | a 215.9 mm-wide letter through a 241 mm edge needs ~0.9; paper bends |
| OUT_Z | 2 cm | chosen | off the envelope's plane = not inside |
| FLAT_SPAN, FLAT_Z | 95 %, 8 mm | chosen | unfolded (folded = 33 %), lying on the desk |
| LETTER_L | 279.4 mm | derived | US letter (ANSI/ASME Y14.1) |
| LETTER_STILL | 1 cm/s | chosen | at rest |
| STEADY_FULL / ZERO | 70 / 20 % | chosen | steadying hand |
| HANDLE_X | -0.02 m | derived | catalog letter_opener handle capsule x -0.108..-0.022 |
| HANDLE_FULL / ZERO | 90 / 50 % | chosen | held by the handle |
| PUSH_FULL / ZERO | 10 / 25 N | chosen | no sourced slitting force found (estimate: a few N) |
| GRIP_BAND | 2 / 4.5 / 6.2 / 12 | derived / chosen | the grip-load v2 band 4.5-6.2 (AUTHORING 7.4); 40 g is above the 25 g light limit |
| TIME_FULL / ZERO | 40 / 75 s | estimate / chosen | ~25-30 s by phases |

## 6. Assumptions from ambiguous text

The same six readings as text.md "Ambiguities and readings".

## 7. Lessons applied, and the fakes

Recurring holes above; either hand; net force. Fakes: success 100 (planned physics), do-nothing 0, 15 EXPLOITS.

## 8. Feasibility status

pending_physics: no body can slit today's closed stand-in. Reach and rest: source/feasibility.md.
