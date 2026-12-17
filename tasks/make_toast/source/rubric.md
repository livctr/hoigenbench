# make_toast rubric - CURRENT: v2 rubric (task v3 scene), read this header first

**v2 (2026-12-07)**: the bread bag and clip are dropped.
Two slices lean 18 deg on the cut face of the rest of the loaf (rigid, 218 g) on a bread board; slice1 in front, 5 cm
right (free end). The toaster faces the person (yaw 180: slots left-right, lever on its left end); task v3 moves
it to on_table [0.35, 0.20] (8 cm right of v2) so the pinching hand clears the lever knob. Events: E1 (reach onset),
E4 slice held and lifted >= 3 cm from its start, E5 slice upright in a slot, released, still, E6 lever down >= 70 mm and
latched with no hand on it, E8 both hands home after E6. Items (100): M1 order 5, M2 seated 2, M3 time 4, M4 plausible 5,
M5 reach path 2, M6 smooth carry 3, M7 hands home 4; C3 allowed contacts 6, C4 gentle grip 6, C5 lever force 6, C7
carried not dragged 6, C8 thumb-finger take 6; X3 one slice taken 8, X4 slice in a slot 12, X5 pressed + latched with
the slice in 18, X7 end state 7. Removed with the bag: E2, E3, E7, C1, C2, C6, X1, X2, X6 and the bag /
clip signals below. Code: ../rubric.py (authoritative weights); fakes ../fakes.py.

Everything below is the v1 (bag + clip) text, kept for history only.

---

# Rubric: make toast (ADL-008, task make_toast), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-008 ("Untwist the tie, open the bag, take out
one slice, place it in a toaster slot, press the lever down, then close and re-tie the bag." Success: "Slice in the
toaster with the lever down; bread bag re-tied."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests:
tests/test_rubric_make_toast.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. The bread bag is PLANNED (a4_bag envelope on MuJoCo 4.0.1);
the toaster (new builder a4_toaster), the slices and the clip are built on 3.14.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; objects `toaster` (the carriage + lever knob: its frame moves down with the
lever), `slice1`, `slice2` (slice2 on top), `bread_clip`; entities `toaster`, `toaster_mount` (housing), the slices,
`bread_clip`, `bread_bag` (flex), `table`, `chair`, `floor`; `extra/toaster_lever_q` (m down), `extra/toaster_latched`
(0 / 1); the bag's vertices `extra/bread_bag_verts`. Contacts as drink_water (0.5 N body, 0.01 N objects).

**Scene constants**: the toaster's `slots` (box_local: x +-0.0675, y +-0.035 +- 0.018, z 0.01-0.26), `size` (top
0.19 m), `mount_pos` / `mount_quat`, `joint` (travel 0.09, q_catch 0.084, q_hold 0.082), `knob`; the bag's `regions`
(rim = the open top of both panels); the clip's slot centre (0, -0.004, 0.0006) in its frame (catalog.d/A4.yaml).

**Derived signals**: `rim_radius` (mean distance of the rim vertices from their centroid); `clip_on` = >= 3 bag vertices
within 12 mm of the clip's slot centre AND rim_radius <= 3 cm; `out_of_bag(s)` = the slice's centre outside the convex
hull of the bag's vertices (scipy Delaunay; on frames a hand holds the slice, and the last frame); `held(s)` = kit
grasped_by with >= 1 finger opposing the thumb; `in_slot(s)` = the slice's centre in a slot box AND its thickness axis
within 20 deg of the slot's width axis; `lowered(s)` = its centre >= 3 cm below the toaster's top; `lever_drop` = the
carriage's downward travel from its LOGGED POSE.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | R or L wrist z > table top |
| E2 | Clip off | clip_on at t = 0; the first frame it is off had a hand on the clip within 0.5 s (CHOICE 1) |
| E3 | Bag opened | after E2: rim_radius >= 5 cm with a hand on the bag within 0.5 s |
| E4 | Slice taken out | after E3: a slice held by a hand with its centre outside the bag's hull |
| E5 | Slice in a slot | after E4: the taken slice in a slot, upright, no hand on it, still for the next 0.5 s |
| E6 | Lever down and latched | after E5: lever_drop >= 70 mm, latched flag, logged travel within 5 mm of lever_drop, no hand on the lever, the slice in the slot and lowered, for 1 s; the down-run began after E5 with a hand on the lever within 1 s before (CHOICE 2) |
| E7 | Bag closed again | after E4: clip_on with no hand on the clip for 1 s, a hand on the clip since E4 |
| E8 | Hands home | after E6 and E7: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of 8: E1<E2, E2<E3, E3<E4, E4<E5, E5<E6, E4<E7, E6<E8, E7<E8 |
| M2 | 2 | The person stays seated | x p. kit check_seated |
| M3 | 4 | Person-like time | ramp(R onset -> E7; 30 s -> 60 s) |
| M4 | 5 | Physically plausible motion | x p. kit check_plausibility (toaster, housing, clip, bag, slices; reach LDLJ to E2) |
| M5 | 2 | the right hand reaches to the clip | kit path ratio, R onset -> E2 |
| M6 | 3 | the slice carried "in one smooth movement" | kit smoothness of the carrying wrist over [E4, E5] |
| M7 | 4 | both hands "return to the lap" | Gate E7. mean of kit check_home R and L |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 4 | the clip pinched "between thumb and index finger" | a thumb-finger grasp on the clip in the 1 s up to E2 |
| C2 | 4 | the left hand "holding the bag" | the other hand (not the slice hand) on the bag on >= 50 % of [E3, E4] -> 1, else 0.5 (CHOICE 3) |
| C3 | 6 | only the hands touch the bag, bread, clip and toaster | x p. kit allowed contacts (hands -> bag, clip, toaster, housing, slices, table top; seated defaults) |
| C4 | 4 | the slice held gently | peak grip force of the slice hand on the slice in [E4, E5]: ramp(3 N -> 8 N) (CHOICE 4) |
| C5 | 4 | the lever pressed with person-like force | peak hand force on the lever in [E5, E6]: ramp(20 N -> 40 N) |
| C6 | 4 | the clip put back with thumb and finger | a thumb-finger grasp on the clip in the 2 s up to E7 |
| C7 | 4 | the slice carried, not dragged | kit carry_touch_frac(slice, E4, E5): ramp(2 % -> 20 %) |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 4 | "untwist the tie" (the clip off) | binary: E2 |
| X2 | 4 | "open the bag" | binary: E3 |
| X3 | 6 | "take out one slice" | binary: E4 |
| X4 | 8 | "place it in a toaster slot" | binary: E5 |
| X5 | 12 | **success**: "slice in the toaster with the lever down" | binary: E6 |
| X6 | 8 | **success**: "bread bag re-tied" (gathered + clipped) | binary: E7 |
| X7 | 3 | end state: slice down and latched (pose), bag clipped shut, the other slice in the bag, hands off | Gate E6. 1/4 each at the last frame |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test; also the real 3.14 null run without the bag: bag signals raise, events undetected).
  Hygiene items (M2, M4, C3) x p; return and end state gated (M7: E7; X7: E6).
- **The latch is re-checked from the carriage's pose** (CHOICE 2): an unlatched lever springs back up when let go
  (rig), so "down >= 70 mm with no hand for 1 s" is the latch, independent of the flag; the flag must agree and the
  logged travel must match the pose within 5 mm (test `test_latch_needs_the_lever_pose`). Fakes: `latch_flag_faked`
  (flag, no motion), `lever_held_down` (down by hand, not latched), `lever_latched_before_slice` (the run must start
  after E5, the slice must be lowered with it).
- **Each event is gated on its action**: E2's first off-frame needs a hand on the clip (`clip_slides_off_by_itself`);
  E3 a hand on the bag; E4 a thumb-finger hold on the slice outside the bag (`slice_pushed_out`), after E3
  (`bag_never_opened`); E5 upright in a slot, released (`slice_laid_flat_on_toaster`, `slice_held_in_slot`); E7 the clip
  on the gathered neck, put there by hand (`bag_left_open`, `clip_beside_the_neck`).
- Chains: X5 / X6 are the success criterion; X3 / X4 / X5 need the slice out; X6 stands on E4 only (a run that never
  toasts can still close the bag). Manner items (C1, C2, C4, C5, C6, C7, M3, M5, M6) score whenever their action
  happened (fakes `no_hand_holds_the_bag`, `crushing_grip`, `lever_hammered`, `slow`).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Clip on the neck | >= 3 vertices within 12 mm of the slot centre | chosen | the clip's half size 11 mm (Kwik Lok 22.2 x 21.4 mm, V) |
| Gathered / opened rim | <= 3 cm / >= 5 cm mean radius | chosen | |
| Hand recency | 0.5 s (bag, clip); 1 s (lever) | chosen | as open_book CHOICE 3 |
| Hull test start | slice moved >= 3 cm | chosen | speed |
| Upright | 20 deg | chosen | slots 36 mm wide for a 12.7 mm slice |
| Latched depth | >= 70 mm (pose) | calibrated | rig: latched rest 77.8 mm; presses <= 13 N stop <= 78.9 mm and return to 0 when let go |
| Log / pose agreement | 5 mm | chosen | |
| Lowered | centre >= 3 cm below the top | derived | the slice centre 194 mm (up) / 116 mm (latched) above the toaster's base, top 190 mm |
| Holds | 1 s (latched, closed), 0.5 s still | chosen | |
| Time band M3 | 30 s full, 0 at 60 s | estimate / chosen | ~15-20 s for the sequence (estimate; no timed study found) |
| Lever force C5 | 20 N full, 0 at 40 N | chosen | latches at ~14 N (rig); "8-15 N to latch" (estimate) |
| Slice grip C4 | 3 N full, 0 at 8 N | chosen | CHOICE 4: the 1.2-3x weight band (0.3-0.8 N for 27 g) is below the 0.5 N per-contact threshold |
| Carry touch C7 | 2 % full, 0 at 20 % | chosen | kit carry_touch_frac |
| Toaster (scene) | spring 4 N + 80 N/m, detent 4 N over 74-84 mm, latch 3000 N/m below 82 mm, damping 6 N s/m, friction 0.5 N, travel 90 mm | estimate | 8-15 N, 80-110 mm (estimates); IEC TS 62835 clauses (values unseen) |
| Slice (scene) | 121 x 108 x 12.7 mm, 27.3 g | V | Cook's Country (Freihofer's), USDA FDC 325871 |
| Bag (scene) | 0.30 x 0.457 m, 4 g, friction 0.2 | V / estimate | Interplas BR-HI1218L (8 x 4 x 18 in, 0.65 mil, 1000 bags 3.99 kg); slip-treated film 0.2 (estimate) |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. The clip off by hand (CHOICE 1). 2. Opened by a hand; the other hand holding the bag full (CHOICE 3). 3. A slice out
of the bag's hull in a thumb-finger hold. 4. Upright in a slot, released, still. 5. Pressed and latched, re-checked
from the pose (CHOICE 2). 6. Gathered and clipped by hand. 7. Gentle grip (CHOICE 4), person-like lever force.
8. Return: kit home.

CHOICE 1: the clip's first off-frame must have a hand on it (a clip slid off by itself and picked up later never
counts). CHOICE 2: the latch from the pose, the flag only as a cross-check. CHOICE 3: holding the bag with the other
hand is the text's manner; one-handed half. CHOICE 4: an absolute grip cap for a 27 g slice.

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | source/reach.yaml through taskcheck; the toaster rig (make_toast_rig.json) before the items |
| Mechanism state re-checked | E6 from the carriage pose; the flag and the logged travel cross-checked |
| Gate events on their action | E2 first off-frame; E4 hold + hull; E5 released; E7 put back by hand |
| One start is not a benchmark | perturbation.yaml: the bag group +-2 cm, +-10 deg, 8 + 8 fixed starts (seed 8) |

Fakes (tests run them all): clip slides off by itself; bag never opened; slice pushed out; slice laid flat on the
toaster; slice held in the slot; latch flag faked; lever held down; lever latched before the slice; bag left open; clip
beside the neck; no hand holds the bag (C2); crushing grip (C4); lever hammered (C5); slow (M3); no return (M7).

## 8. Feasibility status (items nobody can pass yet)

Pending_physics: no bag before the flip; every item from E2 on is unpassed and untested on a body. Risks
(feasibility.md): the bag's closed initial shape around the slices is not a builder option yet; drawing a slice out
through a 0.30 m film mouth with the coarse 265-vertex mesh; the clip (0.8 g, 1.2 mm) is hard to pinch; a clip may not
hold a film neck (the chip_bag_clip 4.0.1 rig: a rigid clip squeezed that film out).
