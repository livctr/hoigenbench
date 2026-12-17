## Scene

A person sits at a table (drink_water's table and chair; the table stands in for the closet floor or a bench). A
sneaker stands on the table in front of them, toe pointing away. Its lace is threaded through the eyelets and both
free ends lie loose and untied on the table, one each side of the heel. Both hands rest on the lap.

## Motion and interaction

Take one lace end in each hand, lift them and cross them over the shoe's throat, tuck one end under the other and
pull both ends outward so the half knot sits snug on the shoe. Make a loop with one end and hold it at its base, wrap
the other end round the loop, push it through the gap as a second loop and pull both loops tight to make a bow. Let
go of the laces. Then pick the shoe up by its heel, hold it at least 10 cm above the table for about two seconds (the
bow must stay tied), set it back down upright and return the hand to the lap. Either hand may make the first loop and
either hand may lift the shoe; both hands are needed for the knot.

## Adaptations from the ADL

1. **The shoe on the table, seated** instead of on the closet floor (triage seated variant "relocate: shoe on the
   table"). Why: the validated body is seated and cannot reach the floor; tying the laces of a shoe set on a raised
   surface is a common way to do it. (class: posture / layout)
2. **The success test is part of the task.** "A bow that holds when the shoe is lifted" is shown by the person: after
   tying, they lift the shoe by its heel, hold it up for 1.5-2 s with no hand on the laces, and set it down. Why: a
   benchmark cannot lift the shoe for them (no scripted object motion). (class: shortening / protocol)
3. **The shoe is a rigid stand-in** (the repo's `shoe`: EU 43 low sneaker, 0.32 kg, no flexible upper, no tongue).
   Why: the upper's softness is not what the task trains; the lace and its knot are. The eyelets are planned rigid
   rings on the throat. (class: stand-in)
4. **PENDING_PHYSICS: the lace and its knot.** Tying needs a thin cord (4 mm, ~6 g/m) that bends freely, runs through
   eyelet rings, is pinched between finger pads, and wraps round itself with enough cord-cord friction under tension
   that a half knot and a bow hold. MuJoCo 4.0.1 runs a limp 1D flex cord under the body's solver, but cord-cord
   self-contact that holds a knot, a 4 mm sub-gram-per-vertex cord between finger pads, and the eyelet threading are
   not built or validated (light sub-gram parts under large force stay pending_physics). Today the table,
   chair and shoe build; the lace is planned (1.0 m modelled: the two free ends and the top 3 eyelet pairs' lacing) and
   the rubric is written for it. Without cord friction a tied bow would slide apart when the shoe is lifted, and the
   rubric would score that as not holding. (class: material)

## Ambiguities and readings

1. **Which hand**: either hand for every step; both hands must work the laces (the ADL is bimanual), scored as a
   manner item.
2. **The bow method**: the ADL describes the one-loop method (loop, wrap, pull through). Tying with two loops crossed
   ("bunny ears") is just as common; any method counts, because the bow is judged by its geometry: both loops at the
   knot and one end wound round the other's loop neck.
3. **"Cross the laces, tuck one under to make a knot"**: the two free ends wrapped once round each other (a twist of at
   least 0.7 of a full wrap, measured from the lace's geometry), snug on the shoe (the knot's centre within 3.5 cm of
   the top eyelets), for 0.3 s.
4. **"Pull through to make a bow"**: both loops (each at least 8 cm of lace reaching at least 3 cm out) meet at the
   knot, the half knot is kept, and one end is wound at least 0.75 turn round the other loop's neck, for 0.3 s. A
   granny bow counts (it is a bow and it holds); a reef knot with no loops does not.
5. **"Holds when the shoe is lifted"**: the person lifts the shoe at least 8 cm with a hand on the shoe and no hand on
   the laces, and the bow is still there on every frame for 1.5 s. Then the shoe is set down upright, arriving in the
   hand (not dropped).
6. **Tightness**: no tension is measured; a bow that is too loose falls apart when the shoe is lifted (planned
   physics) and loses the success item.
