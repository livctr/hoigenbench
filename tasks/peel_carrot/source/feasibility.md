# peel_carrot: feasibility (2026-11-14)

## 1. Reach (seated_reach)

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| Power grip on the peeler handle on the table, right of the board | R power, handle along x | (0.366, 0.20, 0.751) since the peeler moved 3 cm right (was 0.34: B, trunk flexion ~12 deg) | taskcheck reach |
| Thumb on top, fingers under the carrot's crown | L pinch | (0.0, 0.165, 0.77) | A |
| Stroke start: hand on the handle across the carrot, blade 4 cm past the crown | R power, paired with L | (0.075, 0.19, 0.795) | A |
| Stroke end: blade near the tip | R power, paired with L | (0.075, 0.31, 0.79) | B |

**Layout history.** The first layout put the carrot across the board (crown on the left), with strokes to the right
and the handle along the table's depth. Both stroke contacts were class D: a power grasp with the handle pointing
away needs the forearm across the body. The carrot was turned to point away from the person, so the handle runs
left-right and the power grasp has the forearm forward.

## 2. Mechanism rig

**Setup.** The real builders and the body v3 solver.
- The carrot is fixed; the left hand holds it in the task.
- The peeler is on a rig mount: a slide along the carrot and a vertical slide, standing in for the right hand.
- The handle is held across the carrot and rolled by 0 or +-20 deg about its own axis.
- A push of 6.35 N (4 N plus the mount's and peeler's weight) presses the blade on the carrot's top line while a
  velocity servo draws it 9 cm along the carrot at 0.1 m/s.

| handle roll | frames with blade contact | median blade force | median swivel angle | median drag |
|---|---|---|---|---|
| 0 deg | 99.5 % | 6.4 N | 2.8 deg | 3.2 N |
| +20 deg | 12 % | 0 N | -13.0 deg | 3.1 N |
| -20 deg | 5 % | 0 N | 8.7 deg | 3.1 N |

**Readings.**
- **Handle level.** The blade keeps contact over the whole stroke at 6.4 N and swivels slightly to follow the round
  carrot.
- **Handle rolled 20 deg.** The swivel turns against the roll (-13 / +9 deg), but a frame rail touches the carrot
  first. The rails stand 8 mm either side of the blade, 3 mm above it, so the geometric limit is atan(3 / 8) = 20 deg.
  The blade then carries almost no load (5-12 % of frames).
- **So the peeler must be held within about 15 deg of level about its own axis.** This is how the real tool is used:
  the frame rides parallel to the surface. Stated as a feasibility constraint, not an item.
- The drag of ~3 N is the friction of the blade and rails under the push (mu 0.4 x 6.35 N = 2.5 N, plus the rails).
- **Rig history.**
  - v1 hung the rails level with the blade, and they touched first (0 % blade contact). The blade now stands 3 mm
    proud of the frame, as in real peelers.
  - v2's rig XML lacked the scenes' `angle="radian"` compiler, so the swivel range read as +-0.6 deg. The table above
    is v3, with the scene compiler. The task scene was always radian.

## 3. Scene and audit

- The scene builds and the audit after reset is clean: three free objects; the peeler's swivel is a plain hinge of
  the object.
- All objects rest still over 3 s (scene check and taskcheck).

## 4. Physics notes: what the simulator cannot do

- **No material removal.** The carrot is rigid and keeps its skin. No peelings form, and nothing changes with the
  strokes. "Most of the skin removed" is a proxy, coverage by peeling strokes (rubric.md section 0). "Peelings on the
  board" is not scored.
- **The blade rides on the surface rather than biting about 1 mm into it.** The stroke force and the drag are those
  of a blade sliding on a stiff surface, not of cutting the skin (U).

## 5. Items nobody has passed yet

All items from E2 on. The risks are in rubric.md section 8: the blade pressed flat on a small round carrot, the
left-hand turns between strokes, and the class-B pickup.
