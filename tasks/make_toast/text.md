## Scene

A person is seated at a table, hands resting on their lap underneath the table. On the table in front of them, a
little to their left, stands a wooden bread board with the rest of a sliced white loaf on it, its cut face toward the
person; two cut slices stand on their long edges in front of it, leaning back against the loaf's cut face, the front
slice set a little to the right so its right end is free. To the right stands a two-slot pop-up toaster with its slots
running left-right and its lever on its right end, away from the bread; the lever is up, the slots are empty.

## Motion and interaction

The person lifts the right hand from under the table and takes the front slice near its free end between thumb and
index finger, lifts it off the board, carries it in one smooth movement to the toaster, straightening it upright on
the way, and lowers it into the nearer slot, standing on its long edge, then lets go. The right index finger presses
the toaster's lever down until it clicks and stays down; the slice goes down into the toaster with it. The hand then
returns to the lap. The other slice stays leaning on the loaf.

## Adaptations from the ADL

1. **A plastic bread clip instead of the twist tie; the physics gap** (class: material / stand-in). A twist tie holds
   by plastic bending of its wire, which MuJoCo 4.0's 1D flexes do not model ("1D flexes do not support plasticity");
   the bag is closed with a Kwik Lok type bread clip (a real closure of the same class), a small rigid object. The bag
   is a 2D flex film that cannot stretch, has no bending stiffness and cannot be tied: "closed" is its open end
   gathered into a neck with the clip on it.
2. **Seated at the dining table, the toaster near** (class: posture / layout). The ADL's counter is replaced by
   drink_water's 0.74 m table and chair (triage seated variant "yes"); the toaster stands 27 cm onto the table, turned
   with its lever toward the person, not against a backsplash, where its slots would be out of seated reach.
3. **Rigid bread slices** (class: stand-in). The slices are light rigid slabs (121 x 108 x 12.7 mm, 27.3 g): putting a
   slice in a slot is the point, not the crumb; a real slice squashes under a hard pinch (the grip is capped instead).
4. **Two slices, a short bag** (class: shortened). The loaf is shortened to two stacked slices near the bag's open end
   (a gusseted bag laid flat, 0.30 x 0.457 m), so a slice can be reached through the opening from the seat.
5. **No toasting** (class: shortened). The lever's latch holds for the rest of the episode; the toast cycle (2-3
   minutes) and the pop-up are not modelled.

6. **No bread bag and clip; the slices start out of the bag** (class: shortened / stand-in; 2026-12-07,
   task v2). The bag's clipped neck cannot be modelled (a rig test: the 2D flex film
   cannot be gathered through a clip slot), so the clip-off, bag-open, bag-close and clip-on steps and their items are
   dropped; the toast steps are kept. The slices lean on the rest of the loaf on a bread board, as cut slices are left
   after slicing a loaf on a board (a common household setting; the loaf is a rigid stand-in of 8 slices' length,
   catalog.d/A4.yaml bread_loaf_rest_rigid). The toaster is turned to face the person the usual way (slots left-right,
   lever on its left end) and stands 7 cm nearer than in v1 (seated reach to the slot, measured).
   Adaptations 1 and 4 (the clip and the short bag) no longer apply. v3 (2026-12-07): the toaster
   stands 3 cm further right (centre (0.30, 0.20)) and the board, loaf and slices 5 cm further left, so the hand pinching
   the slice's free end clears the toaster's lever knob (16 cm apart; a little finger hit the knob at v2).
   v4 (2026-12-07): the lever knob sticks 45 mm out of the end wall (was 30) and starts 5 mm
   below the housing top (was 30 mm), like a real toaster lever pressed from above; the fingers no longer land on the housing.
   v5 (2026-12-07): the toaster is turned the other way, its lever on the RIGHT end (real toasters
   have it on either end), the knob beside the right shoulder line (x 0.42 m) and 4 mm off the end wall; the chair is 8 cm nearer
   the table (y -0.24 m). At v4 the knob sat in front of the chest, ~0.65 m from the shoulder, and pressing it needed a sharply
   flexed wrist; now the index finger presses it down with a near-neutral wrist and a slight forward bend of the trunk.
   v6 (2026-12-07): the toaster is turned back to yaw 180 (lever on its LEFT end, toward the
   midline) and set near the table's front edge, centre (0.34, 0.095), so the knob (0.17, 0.095) is straight in front of the right
   shoulder ~0.39 m out. At v5 the knob was lateral to the shoulder and the press needed 54-78 deg shoulder abduction (a winged
   elbow); now the press is shoulder and elbow flexion with the elbow low. The bread, board and slot are unchanged.

## Ambiguities and readings

1. **"Untwist the tie"** (v1 only; dropped in v2). v2: the slice taken between a thumb and a finger earns the manner item.
2. **"Open the bag"** (v1 only; dropped in v2).
3. **"Take out one slice"** (v2): a slice held between a thumb and a finger has its centre moved at least 3 cm from
   its start. Either slice counts; the text takes the front one.
4. **"Place it in a toaster slot"**: the slice's centre is inside a slot, it stands upright (its faces within 20
   degrees of the slot's walls), no hand touches it, and it is still. Either slot counts.
5. **"Press the lever down"**: the lever is pressed by a hand and stays down on its own because it latched: the
   lever's own position is at least 70 mm down with no hand on it for 1 s, with the slice in the slot and lowered with
   it. A lever held down by hand, or pressed before the slice is in, does not count.
6. **"Close and re-tie the bag"** (v1 only; dropped in v2).
7. **Force**: the slice is held gently (full credit up to 3 N of total grip, none at 8 N) and the lever is pressed with
   a person's force (full credit up to 20 N, none at 40 N; it latches at about 14 N).
8. **"Return to the lap"**: each wrist ends within 5 cm and 30 degrees of where it started.
9. **"The other slice stays"** (v2): at the end it is within 5 cm of its start and no hand holds it.
