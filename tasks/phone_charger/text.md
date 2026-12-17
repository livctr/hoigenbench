## Scene

A person is seated at a table (the bedside nightstand). A smartphone lies face up on the table in front of them, a
little left of centre, with its charging port (on its bottom edge) facing right. To the right of it, on the table,
lies the plug end of a charging cable, its tip pointing toward the phone; the cable runs back across the table and over
its back edge to a wall outlet behind the table, where it is already plugged in. The person's hands rest on their lap.

## Motion and interaction

The person reaches with the left hand and rests it on the phone to steady it, fingers on its face or edges. The right
hand picks up the cable's plug with the fingertips (a pinch: the thumb on one face of the plug's housing, the index and
middle fingers on the other), lifts it, turns it so that its metal tip lines up with the phone's port, brings it to
the port along the port's direction and pushes it straight in until it is fully seated (the plug's housing against the
phone's edge). The right hand lets go; the plug stays in the port. Both hands return to their original positions on the
lap; the phone stays where it was.

## Adaptations from the ADL

1. drink_water's 0.74 m table stands in for the nightstand, and the person is seated at it (triage seated variant:
   yes). (class: posture / layout)
2. The cable's plug lies on the table near the phone instead of hanging over the nightstand's edge; the cable still
   runs over the table's back edge to the outlet. A plug dangling below a seated person's table top is a low,
   unstable pick-up that adds nothing to the insertion. (class: layout)
3. The phone's USB-C port is 0.6 mm looser per side than the real receptacle (9.45 x 3.6 mm instead of 8.34 x 2.56 mm)
   with a 1 mm lead-in: a real 0.05-0.1 mm fit is below what finger contacts resolve in this simulator. The plug's
   size, its 6.65 mm insertion depth and the straight push are kept. (class: material)
4. PENDING PHYSICS: the cable is a limp cord (a 1D flex with inextensible edges); its stiffness against bending, which
   makes a real cable spring back, is not modelled. It needs MuJoCo >= 4.0.1. (class: material)

## Ambiguities and readings

1. **Which hand**: the right hand handles the plug; the left hand steadies the phone.
2. **"Pick up the cable's plug"**: the right hand holds the plug in a grasp (the thumb opposing at least one finger
   across the housing) and lifts it off the table by at least 1 cm.
3. **"Orient it"**: before the tip enters the port, its axis is within 10 deg of the port's direction and its flat
   width lies along the port's width (within 15 deg; either way up: USB-C is reversible).
4. **"Insert it ... fully seated"**: the plug's tip is at least 90 % of its 6.65 mm insertion depth inside the port,
   within 1 mm of the port's axis and 5 deg of its direction, while the right hand holds the plug.
5. **"While steadying the phone"**: the left hand touches the phone while the plug goes in (manner: the plug counts
   as seated without it). The phone should not be pushed across the table (moved at most 1 cm).
6. **How hard**: a straight push; the peak force between the plug and the phone up to 20 N earns full credit (the
   USB-C insertion force is 5-20 N), none at 40 N.
7. **"Stays in"**: after the right hand lets go, the plug stays seated to the end of the episode.
8. **"Original positions"**: each wrist's pose at the start (position and orientation), as in drink_water.
