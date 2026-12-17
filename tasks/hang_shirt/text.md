## Scene

A person stands at a counter (it stands in for the bed). A button-up shirt lies flat and unbuttoned on the counter, on
its back, collar to the left. An empty plastic hanger hangs on a closet rod above the counter's right end, about head
height (1.68 m). Both hands hang at the sides.

## Motion and interaction

Reach up and lift the hanger off the rod by its neck. With the other hand pick the shirt up by its collar and hold it
in front of you. Slide one arm of the hanger into one shoulder of the shirt, then the other arm into the other
shoulder, so the shirt sits on the hanger. Fasten the top button with the fingertips. Hang the hanger back on the rod
with the shirt on it, let go and lower both hands. Either hand may hold the hanger.

## Adaptations from the ADL

1. **A counter instead of the bed** (standing, 0.91 m). Why: a 0.55 m bed top is below the standing body's
   comfortable reach (SB); the shirt lies flat on it all the same. (class: posture)
2. **The closet rod has no wall or closet around it** (a fixed rod at 1.68 m). Why: the walls play no part; the rod's
   height and size are kept. (class: layout)
3. **PENDING_PHYSICS: the shirt and its button.** The shirt is a garment of limp cloth (two fronts, a back, sleeves, a
   collar), and the top button needs a button and a buttonhole slit far finer than the cloth mesh. MuJoCo 4.0.1 runs
   rectangular cloth under the body's solver, but there is no garment builder and no button / buttonhole model. Today
   the counter, the rod and the hanger build; the shirt is planned (cloth_shirt, with a refined collar band and
   a button / slit pair) and the rubric is written for it. (class: material)

## Ambiguities and readings

1. **Which hand**: either hand takes the hanger; the other handles the shirt.
2. **"Slide it into one shoulder and then the other"**: a hanger arm's tip lies between the shirt's front and back
   within 7 cm of that shoulder seam; first one shoulder, then both.
3. **"Fasten the top button"**: the button within 6 mm of its hole (it is through it), still fastened at the end;
   fastening it before or after the hanger goes in both count.
4. **"Hang the shirt back on the rod"**: the hanger's hook on the rod, both arms still inside the shoulders, the shirt
   clear of the counter, hands off for half a second, and a hand had the hanger in the second before.
5. **End**: both hands back at their starting positions.
