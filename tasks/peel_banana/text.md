## Scene

A person sits at a dining table (drink_water's table and chair). A ripe banana lies on the table left of centre, its
stem pointing to the right. An empty dinner plate stands right of centre. Both hands rest on the lap.

The banana is a peelable stand-in (hoigenbench/sim/objects/a10_banana.py): a straight banana of a medium banana's size
and mass (USDA: 118 g edible, 36 % peel) with a ridged, six-sided peel 3 mm thick. The peel splits into three strips
along its ridges. Each strip is two stiff links joined by hinges that resist like a peel: a strip comes away from the
flesh when it is pulled with about 1 N and then stays bent back. The strip that carries the stem starts with the stem's
snap: it needs about 5 N on the stem before the peel splits. The flesh sits loose inside the closed peel.

## Motion and interaction

Take the banana from the table and hold it upright, stem up, in one hand. With the other hand bend and pull the stem
outward until the peel splits, then pull that strip down along the banana. Pinch the top end of each of the other two
strips and pull them down too, so the banana is fully peeled and the strips hang from the base. Lift the peeled banana
out of the peel and lay it on the plate without squeezing it. Put the peel down beside the plate, then return both
hands to the lap. Either hand may hold and the other peel.

## Adaptations from the ADL

1. **Seated at the dining table** instead of standing at the kitchen counter (the triage's seated variant). Why: the
   seated body is the validated one; the motor demand (take, snap, peel, place) is unchanged.
2. **The banana lies on the table; the fruit bowl is dropped.** Why: no fruit-bowl builder of the right size exists
   (the catalog bowl is 159 mm, shorter than the banana); the reach-and-take from the table keeps the pick-up, only
   the bowl's rim is lost.
3. **Rigid peel strips on peel-law hinges (M2) instead of a tearing skin**, and the stem snap as the onset of the
   stem's strip. Why: MuJoCo cannot tear.
   The strips stay attached at the base, as a real peel does; the snap and peel forces are estimates (no published
   value found; source/feasibility.md section 3).
4. **A straight, six-sided banana** instead of a curved, round one. Why: convex collision shapes; a curved peel would
   need many more links. Size and mass are a medium banana's.
5. **No pulp-to-peel attachment at the base (M3).** The flesh sits loose in the peel and lifts out with no force. Why:
   a second joint would be a weld-like attachment; the real base attachment is weak.

6. **Peeled down to the fist (v4).** The strips split from the peel 50 mm above the blossom end (was 25 mm), so
   the holding hand wraps the unpeeled base below the strips, as people hold a banana while peeling it. Total length and
   masses unchanged.

7. **The banana lies nearer the person (v5).** It starts 12 cm from the table's near edge (was 22 cm), still
   left of centre, so the hand takes it with a bent elbow, as when the fruit is set down in front of you.
   The unpeeled base is also longer (65 mm, links 52 mm, total length unchanged) so a whole fist fits below the strips.
8. **A peel strip comes down as one band (v6).** Once the stem has split the peel, the stem's strip peels on down
   like the other two (it no longer needs the snap force again), its top piece stops bending at ~100 deg, and a peeled
   piece keeps its bent shape instead of falling back onto the fruit (the peel's own bending stiffness).

## Ambiguities and readings

1. Either hand takes, holds and peels; the roles may switch.
2. "Snap the stem to split the peel" = the stem's strip gives way past its snap force with a hand on that strip.
3. "Pull the peel down in strips" = each strip's lower hinge opened at least 90 deg with a hand on that strip's end
   for at least half of its opening (the holding hand on the lower links does not count).
4. "Fully peeled" = all three strips pulled down.
5. "Intact" = the hands never press the flesh harder than a crush bound (a peak of the summed hand force).
6. "On the plate" = the flesh rests on the plate, released, carried there by a hand and set down (not tossed).
7. "The peel beside it" = the peel released and resting on the table or the plate, some part of it (its base or a
   strip where it rests) within 12 cm of the plate's rim, not on the flesh.
8. Peeling in the hand (not on the table) is the common manner; it is scored as manner (C3) and never gates.
9. "Original position" = each wrist's pose at the start.
