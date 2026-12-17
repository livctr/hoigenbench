## Scene

A person stands at a kitchen counter, close to it, facing it, both arms hanging at their sides. Just to their right
stands a refrigerator, its front flush with the counter, its fresh-food door closed (hinged on the far right side,
the vertical handle bar near its left edge, in front of the person's right hand). Behind the door, at the bottom of the
fresh-food compartment at about hip height, are two crisper drawers; the left one is nearer. On the counter in front
of the person lie a small head of lettuce and two apples.

## Motion and interaction

The person takes the handle with the right hand and pulls the door open, past the magnetic seal, until it stands well
open (about 20-35 degrees or more, so that the crisper drawer can slide out past the door shelves and the door stays open); the arm follows
the handle to about 30 degrees, so the door is let swing on or pushed further by its edge; it stays where it is left. The right hand takes the left crisper drawer by the lip on its front and pulls it out toward the person, at
least 15 cm. One at a time, the right hand picks up the lettuce and each apple from the counter (a power grasp: the
fingers around one side, the thumb opposite; the small head of lettuce fits one hand, and may also be taken between
the two hands), carries it to the open drawer and lowers it into the drawer's front
half, letting go once it rests on the drawer's floor. Then the hand pushes the drawer back in, all the way, with the
produce inside, and pushes the door closed; the door swings shut and its seal pulls it closed. The arm hangs at the
side again. The person keeps their balance throughout, without stepping, and leans on nothing (a hand may rest briefly
on the counter top).

## Adaptations from the ADL

1. **A bottom-freezer refrigerator** (class: real product). Its crisper drawers sit at 0.79-0.99 m; in a top-freezer
   refrigerator they are at ~0.3 m, below a standing body's reach (measured: ~0.55 m with a hip-and-knee bend, which no skill
   does yet). Numbers in hoigenbench/sim/objects/refrigerator.py.
2. **The bag of apples is two loose apples; the lettuce is rigid** (class: stand-in / shortened). The apples' mesh bag
   is film (deformable, not modelled on MuJoCo 3.14); the lettuce's give is not the point of the task. The apples are
   slightly flattened ellipsoids (a sphere rolls off the counter at rest); catalog.d/A6.yaml.
   Task v4: the lettuce is a small head, 105 mm across, 0.18 kg (Little Gem / small butterhead class, catalog
   lettuce_small_rigid): a 152 mm iceberg head needs two hands, and their set-down over the crisper is out of reach.
   Task v5: the same head at a loose butterhead's mass, 0.11 kg (catalog lettuce_small_light); the episode is 80 s.
   Task v7: the episode is 90 s (room for unhurried door, drawer and trunk moves; the time item still scores onset -> goal).
3. **No stepping** (class: posture). The person stands at the counter's end next to the refrigerator so that the
   produce, the handle and the crisper's front are all within reach; the stance and the produce's spots come from the
   standing IK reach check (source/feasibility.md 1).
4. **The left crisper only** (class: layout). The right one is out of reach without a step.

4a. **Half-width door bins** (class: layout, v9). The door's three bins are 0.30 m wide clip-in bins on its hinge half (the
   width of a French-door refrigerator's door bin), so that the arm working in the crisper at a 30-35 degree opening
   passes the door's free half without meeting them. The bins hold nothing in this task.

4b. **The lettuce lies nearer the fridge** (class: layout, v10). The head lies at the counter's front, 6 cm further right
   and 2.5 cm nearer the person than before (0.18, 0.075), so that its one-hand carry round the fridge's front-left corner
   is short. The apples' spots are unchanged.

5. **Status pending_physics** (gap, not an adaptation): opening the refrigerator door breaks its magnetic seal with a
   brief 40-48 N pull that then gives way suddenly; the standing body cannot yet keep its balance through that release
   (measured). Everything else in the task is within its reach; the seal is not weakened.

## Ambiguities and readings

1. **"Open the fridge door"**: opened by the person (a body contact when it leaves its seal) to at least 20 degrees (v8; was 45), the
   angle at which the crisper clears the door shelves (fridge rig); pulling it by its handle is the expected manner.
2. **"Pull out the crisper drawer"**: the left crisper pulled out at least 15 cm by the person; by its lip = manner.
3. **"Place the apples and lettuce inside"**: each item's lowest point inside the drawer's interior, resting on it,
   untouched; any order, either hand; letting an item drop the last few centimetres onto the drawer floor is allowed (let go at most 8 cm above where it
   comes to rest, carried there by the body: a toss or an item that moves untouched does not count); an item may rest
   on another item inside the drawer.
4. **"Push the drawer in"**: within 1 cm of closed, with every item still inside.
5. **"Close the door"**: within 1 degree of closed, the drawer shut.
6. **Grasp and force**: each item lifted in a grasp with the thumb opposite the fingers, held firmly but not crushed.
7. **Balance and leaning**: standing, feet planted, the stance never lost; no leaning on the counter or the
   refrigerator (a hand may rest on the counter top).
8. **"The arm hangs again"**: the right wrist ends within 10 cm and 45 degrees of where it hung at the start.
