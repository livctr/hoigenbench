## Scene

A person sits at a table (drink_water's table and chair) with a box of adhesive bandages standing in front of them,
its top flap closed. Both hands rest on the lap.

## Motion and interaction

Lift the box's flap open and take out one wrapped bandage. Hold the wrapper in both hands and tear (or peel) it open,
then pull the bandage out. Pinch one backing tab and peel it off the adhesive; then hold the bandage by its pad and
peel off the other tab. Do not let the sticky ends fold onto each other or onto the pad. Lay the bandage down and
return both hands to the lap. Either hand may do each step.

## Adaptations from the ADL

1. **Seated at the dining table** instead of standing at the bathroom vanity (triage seated variant). Why: the
   validated body; opening the box, the wrapper and peeling the tabs are hand work in front of the chest, unchanged.
2. **The bandage is laid down at the end.** The ADL stops with the bandage unwrapped (to be applied next); laying it
   down lets the hands return, and its state is read once it is released.
3. **The bandage as rigid parts with constant adhesion (v2 scene; hoigenbench/sim/objects/s8_bandage.py).**
   The box stands upright (66 x 45 x 96 mm, flap on top, as bandage boxes stand on a shelf; one wrapper leans on the
   others, its top end free for a pinch). The wrapper is two paper sheets joined by a fold along the bottom end, held
   shut by a peel seal along both long edges (constant, sourced adhesion: EN 868-5's 1.2 N / 15 mm; the sealed bands
   close the gap between the sheets, so the strip leaves only through the opened top), with a 5 mm pull edge on the
   front sheet (task v4; bandage wrappers' pull-apart tabs are about 3-5 mm). The strip is three rigid parts (adhesive end, pad, adhesive end) on bending hinges; its
   adhesive ends hold the two FREE 0.05 g tabs by constant adhesion (a silicone liner's release force), so a peeled tab
   really separates. Stand-ins: each tab's grab edge sticks out 4 mm past the strip's end (on a real strip the grab
   edges meet over the pad); rigid sheets peel by turning about their fold or inner edge; light parts use per-task
   numerics (sim_dt 0.25 ms, Newton). The functional goal and the motor demand (pinch, peel, two-hand hold) are
   unchanged.
4. **v5 (2026-12-11): a longer pull edge and a seal that stays peeled.** The wrapper is
   82 mm with an 11 mm pull edge on the front sheet (the front sheet's top is unchanged at 93 mm), the strip 72 x 19 mm (tab grab edges 2 mm),
   and a peeled seal segment does not re-bond. 11 mm is chosen (cited existing wrappers: 3-5 mm) so a fingertip can hook
   the edge. The person may tip the opened wrapper so the strip slides out into the other hand, as people do.

## Ambiguities and readings

1. Either hand opens the box and takes the bandage; both hands open the wrapper and peel the tabs, in either order.
2. "Open the box flap" = the flap at 60 deg or more with a hand on the box; "take out one bandage" = the wrapper lifted
   at least 3 cm from where it stood AND wholly outside the box (no part of it between the box's walls below the
   rim), a hand on it, for 0.2 s.
3. "Tear open the wrapper" = the bandage out of it: its pad at least 86 mm from the wrapper's centre (clear of the
   wrapper, whichever way it is drawn out), a hand on the bandage (tearing and peeling the wrapper both count), with
   the wrapper's front sheet opened at least 5 deg about its fold by then (task v4).
4. "Peel off a backing tab" = the tab at least 3 cm from the pad and no longer touching the strip for 0.2 s, a hand on
   the tab in the second before it came off.
5. "Not stuck to itself" = after both tabs are off, no two points of the strip two or more landmarks apart ever come
   within 3 mm (a fold onto itself), and at the end the strip spans at least 85 % of its 76 mm length.
6. Where the bandage goes is not stated (adaptation 2): anywhere at rest, released. "Original position" = each wrist's
   pose at the start.
