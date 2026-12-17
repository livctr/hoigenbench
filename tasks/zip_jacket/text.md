# Zip up a jacket (ADL-044)

## Scene
You sit on a chair at a table (0.74 m high), hands resting on your thighs under the table. On the table in front of
you lies a small jacket, open and face-up, turned sideways: its collar to your right, its hem to your left. Its
separating zipper runs across the table about 22 cm in from the edge: on the near front (the wearer's left) the
zipper's box sits at the hem, on your left, with the slider resting on it and its pull tab lying flat; on the far
front (the wearer's right) the zipper's pin sits at the hem. The two rows of teeth lie about 7 cm apart, as the jacket
was laid down open.

## Motion and interaction
1. Bring the two bottom ends of the zipper together, lifting them a few centimetres off the table: hold the box (with
   the slider resting on it) with one hand and, with the other, pick up the pin by its end and push it down through
   the slider into the box until it seats.
2. Hold the bottom of the zipper steady (the box and the pin, between thumb and finger, a little off the table) with
   one hand.
3. With the other hand take the slider's pull tab between thumb and index finger and pull the slider up along the
   zipper to the collar in one smooth stroke, keeping the jacket where it lies; the two rows of teeth join behind it.
4. Let go of the zipper and the jacket, and return both hands to where they started.

Either hand may do each step. Move smoothly, at a person's pace (about 8-10 s).

## Adaptations from the ADL
1. Seated at a table instead of standing at a bed: the jacket lies open and face-up on the table in front of the
   person (triage seated variant "relocate": the jacket on the table) (class: posture).
2. A small jacket (child's size, a 40 cm zipper) lying sideways on the table (collar to the right), so that the whole
   zipper lies within a seated person's reach (with the zipper running away from the person its collar end needed a
   31-46 deg lean: source/feasibility.md section 1) (class: layout).
3. STATUS pending_physics: the zipper's teeth interlocking as the slider passes has no honest simulation model yet (a
   planned mechanism, not built yet), and the jacket's front panels are cloth (cloth_graded,
   MuJoCo 4.0.1) with no rig yet. The scene builds the table and chair only; the jacket and the zipper are written as
   planned objects with the physics they need (task.yaml pending_objects; source/feasibility.md) (class: pending
   physics).
4. The zipper is modelled with 41 tooth pairs at a 1 cm pitch (a real #5 zipper has ~160 pairs at ~2.5 mm): the
   joined length is counted per modelled pair (class: nearest supported material model).

## Ambiguities and readings
1. **Which hand**: either hand inserts the pin, holds the bottom and pulls the slider, and the hands may swap (the ADL
   names no hand). A right-handed person usually holds the bottom with the left hand and pulls with the right.
2. **"Insert the zipper pin into the slider box"**: the pin's end is seated in the box's cavity (through the slider),
   put there while a hand held the pin; a pin that stops short is not inserted.
3. **"Hold the bottom of the zipper steady"**: the other hand is on the box, the pin, or the tapes or jacket within
   5 cm of the box for most of the first quarter of the pull (where a slider would otherwise pull the pin out). It is
   scored as manner and never blocks the zipping events.
4. **"Pull the slider up to the collar"**: the slider ends within the top 5 % of the zipper with at least 95 % of the
   teeth joined, pulled by a hand holding the slider (pushing it with an open palm does not count as pulling).
5. **"Engaged and closed all the way"**: the pin stays seated and the teeth stay joined after the hands let go.
6. **The jacket stays where it lies**: the hem and the collar move less than 5 cm (full credit); dragging the jacket
   along with the slider costs a manipulation item.
7. **End of the task**: the zipped jacket is let go of and the hands return (the episode's end state, not in the ADL
   text).
