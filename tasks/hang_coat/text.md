## Scene

A person stands in an entryway facing the wall, about an arm's length from it, arms hanging at their sides. On the wall
in front of them, at about chin height (1.45 m above the floor), a wooden rail carries three empty coat hooks 20 cm
apart; each hook sticks out 7 cm from the rail and turns up at its tip. Between the person and the wall, about a
forearm's length in front of them, stands a solid wooden hall partition, chest high (its top 1.30 m above the floor,
0.72 m wide; its far face 11 cm in front of the rail, so the hook tips end 4 cm behind its far top edge), with a ledge along its top that overhangs toward the person (8 cm deep, 16 cm tall). A jacket is draped
over the partition where it was dropped: its collar side hangs about 17 cm down the ledge's face on the person's side,
the rest of it hangs down the far side, toward the wall. A short fabric loop is sewn to the middle of the collar's edge;
it hangs open below the collar edge, just under the ledge, at about waist-to-chest height. The jacket is soft: it drapes
and folds but has no stiffness of its own.

## Motion and interaction

The person reaches with both hands to the hanging loop and takes its tape between the thumb and index finger of each
hand, one hand on each side of the loop's lowest point, the fingertips pointing toward each other. Holding the loop
with both hands, they draw it a little toward themselves, raise it in front of the ledge and carry it up and over the
top of the partition toward the wall; the collar side of the jacket turns over the top with it and the jacket comes
off the partition, hanging from the hands by its collar and loop, without being dragged across the partition. They
raise the jacket to the middle hook (any of the three would do: they are all empty), pass the loop over the hook from
above and in front so that the hook goes through the loop, and lower the jacket until it hangs from the hook by its
loop, the loop's top resting on the hook and the collar below it. Both hands let go. The jacket hangs open from the
hook on its own: the hook carries it; at most its edge grazes the partition's far top edge (less than a quarter of
its weight on the partition), and it is clear of the floor. Both
hands return to the sides. The person keeps both feet in place throughout.

## Adaptations from the ADL

1. **The coat is one cloth panel with a collar band and a hanging loop** (class: stand-in / material). A real coat
   has sleeves, a body sewn into a tube and a stand-up collar; here it is a single 0.60 x 0.80 m panel with the
   coat's mass (1.05 kg, an outer jacket size L), whose top 10 cm is the collar band, with a loop over the middle of
   its top edge: an open tape strip 1 cm wide of 13 vertices 1.1 cm apart (about 16 cm of tape including its two ends),
   tied to two collar-edge vertices 10 cm apart and arching 5 cm (so a hook passes through it). A real hanger tape is
   ~6-8 cm long; the 5 cm grid sets the 10 cm span. Pinched between thumb and index on both sides of its apex (about
   3.3 cm in from each end), the tape between the pinches leaves an opening of at most ~2.6 cm.
2. **The coat is a MuJoCo 4.0.1 2D flex with no bending stiffness** (class: material). It is inextensible (edge
   equality) with NO bending stiffness and no stretch: it drapes and folds but does not keep a shape, the collar does
   not stand up, and the loop is limp (it hangs below the collar edge until a hand raises it). Each vertex carries a
   light velocity damping (1/s: it stands in for the air drag and internal friction this cloth model lacks; it never
   exceeds real air drag above ~1.4 m/s), so the coat stops swinging after a few seconds as a real one does. The
   coat starts at rest.
3. **The coat starts draped over a chest-high hall partition in front of the person, not over the back of a chair**
   (class: layout / start pose; v3, 2026-12-12; it replaces v2's console table,
   whose collar pinch the standing body could not reach: the pads had to come from behind the body). The ADL's
   start is a coat "draped over the back of a chair"; a coat thrown over a partition / banister is the same kind of
   start (a fold over a top edge, the collar side toward the person), and the goal (the coat hanging from a hook by
   its loop) and the motor demand (take the coat by its collar loop, lift it off its support without dragging it, pass
   the loop over the hook) are kept. Two things differ from a chair back, both forced by the cloth model, which meets
   solid boxes only at its vertices (5 cm apart): (a) the support is SOLID with a flat far face down to the floor and
   a ledge on the person's side that covers the whole collar flap: any underside that hanging cloth can swing beneath
   catches the cloth when it is drawn up (measured: a 4 cm rail on posts locked the coat at 129-165 N, a 20 cm board
   at 100-213 N); (b) the loop hangs free under the ledge (5.6 cm of space behind it) so that a finger can go behind
   its tape. The partition's height, 1.30 m (51 in; v5; 1.35 m = a 53 in cubicle panel in v3-v4), is inside the 1.0-1.4 m
   range of room dividers and half walls and just under the 53 in office cubicle panel (vendor catalogues list 42, 53-54
   and 65 in panels, e.g. officefurniture2go.com, "what panel heights are available for cubicles"; vendor pages, not a
   standard; the exact value is an estimate); its ledge is 16 cm tall and the collar side 5 cm shorter, which keeps
   the hanging loop at 1.07-1.12 m, where both hands reach it with the trunk upright.
4. **Standing still: no steps, the partition and the hooks within reach** (class: layout / posture). The body has a
   static standing stance (feet planted); a person would step up to the hooks. The partition's near face is 0.41 m in
   front of the heels and the hook rail 0.62 m in front of the heels (0.11 m beyond the partition's far face).
5. **Hook height 1.45 m (57 in), hooks 20 cm apart** (class: layout; v5; 1.52 m and 15 cm in v1-v4). Hook-height
   guides give 54-66 in for adults and 54-60 in for entryways and mudrooms (homedecorbliss.com "How High To Hang Entryway
   Hooks", hunker.com "The Height On A Wall To Hang A Coat Rack": blogs, U), 60 in as the usual default; 1.45 m sits in
   the entryway band and lets the standing body lift the loop over a hook at chin height without shrugging the shoulders
   (at 1.52 m the arms rose with the clavicles elevated 20-35 deg for 12 s). Spacing guides give 8-12 in between
   hooks; 8 in keeps the hands clear of the neighbouring hooks. The 2010 ADA reach range maximum (48 in = 1.22 m, V) is for accessible facilities; the triage's ~1.7 m
   is above the standing body's comfortable reach. All three hooks are empty (the ADL's "an empty hook": the occupied
   hooks of a real entryway are not modelled).

## Ambiguities and readings

1. **"Pick up the coat by the collar"**: the hand that lifts the coat holds it by the collar band (the top 10 cm) at
   the moment of the pick-up; a pinch (thumb and a finger on opposite faces) of the band earns full credit, a handful
   of the collar half, a grip elsewhere none. A hold on the loop's tape with the collar edge resting on the fingers
   counts as a handful of the collar. Either hand may do it.
2. **"Picked up"**: a hand holds the coat (a pinch or a handful), the hands carry it (its starting support, the
   partition's top, carries less than a quarter of its weight: a hem dragged over the top while it is carried across is
   still a carried coat; v5; v1-v4: no part of the coat on the top) and it is off the floor.
3. **"Find the hanging loop"**: a hand touches the loop (a contact within 2 cm of a loop vertex) after the pick-up.
   Hooking the loop without a hand ever touching it still hangs the coat but does not earn this item.
4. **"Hook it" / "hanging from a hook by its loop"**: the loop and the collar edge between its two ends form a closed
   curve; it winds at least 0.75 turn round a hook's shank axis, the loop lies along the shank (between the rail and the
   tip), the loop's arch is above the shank and both of its ends on the collar edge are below it (the loop carries the
   coat). A coat laid over the hook by its collar, even with the loop dangling round the shank, is not hung by its loop.
   It counts only while the partition carries no more than a graze (reading 6): a hooked coat lying on the partition's
   top is not hung.
5. **"An empty hook"**: any of the three hooks.
6. **"Hanging" at the end**: no hand on the coat for 0.5 s and the coat still (every vertex slower than 5 cm/s: a limp
   coat sways after the release); hanging open (its vertical extent at least 75 % of its length for full credit), not
   bunched on the hook; carried by the hook: no more than a graze on the partition's top (the partition's contact force
   on the coat < 25 % of its weight and < 15 % of the partition + hook load, 0.2 s mean; a few hem
   vertices touching the top edge with a fraction of a newton is a graze, a coat lying on the top is not hung) and
   nothing on the floor. Touching the wall behind
   the hook is allowed.
7. **Carrying**: the coat is held by its collar or loop from the partition to the hook and is not dragged on the floor.
8. **"Return"**: both wrists end within 10 cm and 45 degrees of where they started (arms hanging again).
9. **Standing**: both feet stay planted (no step) and the stance is kept throughout.
