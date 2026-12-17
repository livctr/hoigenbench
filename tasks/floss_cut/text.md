## Scene

A person sits at a table (drink_water's table and chair; the table stands in for the bathroom vanity). A dental floss
dispenser lies on its back on the table in front of them, its lid closed, the lid end pointing away. A short tail of
floss rests under the lid. Both hands rest on the lap.

## Motion and interaction

Hold the dispenser with one hand. With the other hand flip the lid open with a fingertip or the thumb, pinch the end
of the floss between the thumb and a finger, and draw out about 45 cm in one smooth pull. Then drag the floss down
across the cutter beside the exit so that it is cut, keeping the length in the pulling hand. Close the lid with the
holding hand's thumb, let go of the dispenser and return that hand to the lap. Keep holding the cut floss. Either hand
may pull.

## Adaptations from the ADL

1. **Seated at the table** instead of standing at the bathroom sink (triage seated variant). Why: the validated seated
   body; the dispenser's handling is unchanged. (class: posture)
2. **The lid is held by hinge friction, not a snap.** Why: no snap / detent mechanism is needed for the task; "closed"
   is read from the lid angle (<= 5 deg). (class: stand-in)
3. **PENDING_PHYSICS: the floss and the cut.** The floss must pay out from the spool and part on the cutter blade,
   which needs a cord fed through a channel and separation physics (MuJoCo 4.0.1 runs a limp 1D strand but cannot cut
   it; emulated cutting with welds or hooks is not allowed). Today the dispenser and its hinged lid build;
   the strand is planned (0.8 m modelled, the rest of the spool not) and the rubric is written for it. On today's
   physics the strand would drag over the blade without parting. (class: material)

## Ambiguities and readings

1. **Which hand**: either hand pulls; the other holds the dispenser.
2. **"Flip open the lid"**: the lid at least 60 deg open with a hand on it in the half second before; flipping it with a
   digit tip is the common manner and is scored separately.
3. **"About 45 cm"**: at least 35 cm drawn out counts as pulled out; the cut length earns full credit from 35 to 60 cm.
4. **"Drag it across the built-in cutter to cut it"**: the floss parts with its dispenser-side end within 2 cm of the
   cutter, a hand on the floss; a strand torn elsewhere is not cut on the cutter.
5. **"Close the lid"**: at most 5 deg for 0.2 s after the cut, a hand on the lid in the half second before.
6. **"Cut and held"**: a hand keeps the cut length on at least 80 % of the frames after the cut and at the end; no
   return of the pulling hand is asked.
