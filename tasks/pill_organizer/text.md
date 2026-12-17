# Fill a weekly pill organizer (ADL-014)

## Scene
You sit on a chair at a table (0.74 m high), hands resting on your thighs under the table. On the table in front of you,
a little to the left, lies a 7-day pill organizer (18 cm long, 4 cm deep, 2.2 cm tall): seven compartments in a row, one
per day, Sunday at the left end and Saturday at the right end, each with its own small lid hinged along the back edge
and a small tab at its front edge. All seven lids are closed and all compartments are empty. Today is **Wednesday**:
the fourth compartment from the left, in the middle of the row.

To the right of the organizer stands a small pill bottle (48 mm across, 10 cm tall with its cap) holding 12 round
tablets (9 mm across). The bottle has a child-resistant "push down and turn" cap: its outer cap spins freely unless you
push it down (about 9-11 N, a firm press) while you turn it; then it unscrews like an ordinary cap (about 1.1 turns
counter-clockwise seen from above). It closes the same way: pushed down and turned clockwise until it is tight.

## Motion and interaction
1. Open the bottle: one hand holds the bottle still on the table; the other pushes the cap down (palm or fingertips on
   its top) and, keeping it pressed, turns it counter-clockwise until it comes off the thread. Set the cap down on the
   table.
2. Open Wednesday's compartment: lift its lid by the tab with a fingertip until it stands open (about 60 deg or more).
   You may do this before or after step 3.
3. Shake out one tablet: pick the bottle up by its body and tilt it slowly, mouth down, until a single tablet comes out.
   Either let it drop straight into Wednesday's compartment from just above it, or let it fall into your other palm and
   then drop it into the compartment from just above. If more than one comes out, put the extra back into the bottle.
4. Put the bottle down upright and close Wednesday's lid by pressing it down with a fingertip until it lies flat.
5. Close the bottle: hold it still with one hand and, with the other, set the cap on its neck, push it down and turn it
   clockwise until it is tight. Leave the bottle standing upright on the table.
6. Return both hands to your thighs.

Either hand may do any step. Touch the bottle, cap, organizer and tablets with your hands only; leave the other
compartments empty and closed, and do not push the organizer across the table.

## Adaptations from the ADL
1. Posture: seated at the drink_water table instead of standing at a kitchen counter (triage seated_variant yes; the
   same bimanual hand work, and the body, chair and calibrations carry over). The coffee maker is not modelled.
2. Today is fixed as Wednesday (the middle compartment), so every run has the same target and the target is within
   comfortable seated reach. The ADL's "today's compartment" is otherwise unchanged.
3. The lids hold their position by hinge friction and close flat; the small snap a real lid clicks into is not modelled
   (closed = within 5 deg of flat).
4. **The tablets.** The 12 tablets are particle-class spheres (radius 4.5 mm, 0.35 g each) with friction (mu 0.4, the
   sliding friction of coated tablets on polymer and on each other; sources in
   task.yaml), not rigid tablet-shaped bodies. A free rigid body cannot sit inside the threaded bottle, whose
   body collider is a solid prism (only particle-class bodies live inside its shells), and a 0.35 g part held in a
   fingertip pinch sinks about 0.46 mm into the fingers at 1 N (estimate; the light-part budget is 0.3 mm), a known
   limit. A sphere also rolls where a flat tablet would slide. So catching a tablet on the palm or putting an extra back
   by hand is not reliable; shaking a single tablet straight into the compartment is (source/feasibility.md "Rig
   (2026-11-21)").
5. **Recap detection (v3).** A child-resistant cap needs a push while it is turned on, and under that push its
   lugs sit low in the thread's play: the cap's height already reads "seated" with 110-140 deg of the turn still to go.
   "Seated after >= 90 % of the turn" is therefore checked at the first frame where the cap is seated by height AND its
   thread is engaged within 10 % of the turn from the seat (the simulated thread's own angle) AND the net clockwise turn
   since the tablet came out is >= 90 % of the thread's turn; the cap must stay seated and threaded for 1 s after that
   and at the end. A cap pressed on, rocked, spun off the thread, under-turned or backed off still fails.

## Ambiguities and readings
1. "Push down and turn": the outer cap must be pressed down while it turns, both to open and to close (reading as
   liquid_medicine). A cap turned without the press, wiggled, or pulled straight off does not count.
2. "Shake out one pill": tilting the bottle with a hand until tablets leave it, with or without a small shake; tablets
   may go straight into the compartment or onto the other palm first. Pouring from an upright bottle is not possible.
3. "Today's compartment": Wednesday, the fourth from the left (compartment 3 counting Sunday as 0).
4. "Exactly one pill": at the end, exactly one tablet from the bottle rests in Wednesday's compartment with no hand on
   it. Two tablets earn a small partial credit (a double dose); none or three or more earn nothing.
5. "Drop the pill in": the tablet must be carried in: a hand touches it, or the bottle is held tilted over the
   compartment, in the 0.3 s before it enters. A tablet thrown or rolled in from afar does not count.
6. "Close the compartment": the lid within 5 deg of flat with no hand on it at the end.
7. "Recap the bottle": the cap pushed and turned back on until seated, after the tablet came out.
8. Order: opening the lid may come before or after shaking out the tablet; recapping may come before or after closing
   the lid.
