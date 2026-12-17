## Scene

A person is seated at a desk (a table). In front of them, a little right of centre and close to the desk's edge, lies a
closed 13-inch laptop. Its charging port is on its left side. To the left of the laptop, on the desk, lies the plug end
of the laptop's charging cable, its tip pointing toward the port; the cable runs back across the desk and over its back
edge to a wall outlet behind the desk, where it is plugged in. The person's hands rest on their lap.

## Motion and interaction

The person reaches with the right hand to the front edge of the laptop's lid, puts a fingertip under the lid's front
edge and lifts it, then pushes the lid on back until it stands open at about 110 degrees (a little past upright) and
lets go; the lid stays there and the laptop's base stays flat on the desk. The left hand picks up the cable's plug with
the fingertips (a pinch: the thumb on one side of the plug's housing, the index and middle fingers on the other), turns
it so that its metal tip lines up with the port on the laptop's left side, brings it to the port along the port's
direction and pushes it straight in until it is fully seated. The left hand lets go; the plug stays in. Both hands
return to their original positions on the lap.

## Adaptations from the ADL

1. The person is seated at drink_water's 0.74 m table, and the cable's plug lies on the desk instead of on the floor by
   the outlet: the triage's seated relocation of ADL-098 (tasks/adl_triage.csv: "cable end on the desk, not the
   floor"). A floor pick-up is out of a seated person's reach. (class: posture / layout)
2. The laptop's USB-C port is 0.6 mm looser per side than a real receptacle (9.45 x 3.6 mm instead of 8.34 x 2.56 mm),
   with a 1 mm lead-in, and sits in the middle of the left side instead of near its back: a real 0.05-0.1 mm fit is
   below what finger contacts resolve in this simulator. (class: material)
3. The lid overhangs the base's front edge by 3 mm so a fingertip can lift it (real laptops have a notch or a lip
   there). (class: stand-in)
4. PENDING PHYSICS: the cable is a limp cord (a 1D flex with inextensible edges); its stiffness against bending is not
   modelled. It needs MuJoCo >= 4.0.1. The lid half of the task runs now. (class: material)

## Ambiguities and readings

1. **Which hand**: the right hand opens the lid; the left hand handles the plug (the port is on the left side). The
   lid counts whichever hand opens it; the plug's insertion is scored for the left hand.
2. **"Lift the laptop lid to about 110 degrees"**: at the end the lid stands between 100 and 120 deg from closed (full
   credit), with partial credit down to 80 deg and up to the hinge's 135 deg stop; it got there by a hand on the lid.
3. **"Lift the lid"**: the hand's first contact that moves the lid is on its front edge (within 4 cm of it), and the
   base stays flat on the desk (it lifts less than 5 mm and slides less than 1 cm).
4. **"Pick up the charger cable"**: the left hand holds the plug in a grasp (the thumb opposing at least one finger
   across the housing) and lifts it off the desk by at least 1 cm.
5. **"Plug it into the laptop's charging port"**: the plug's tip is at least 90 % of its 6.65 mm insertion depth
   inside the port, within 1 mm of the port's axis and 5 deg of its direction, while the left hand holds it, after it
   was lined up at the port's mouth (axis within 10 deg, its width along the port's width within 15 deg).
6. **How hard**: the peak force between the plug and the laptop up to 20 N earns full credit (USB-C plugs insert at
   5-20 N), none at 40 N. The lid is not thrown open: its swing is slower than 180 deg/s when it comes to rest.
7. **"Stays in"**: after the left hand lets go, the plug stays seated to the end of the episode.
8. **"Original positions"**: each wrist's pose at the start (position and orientation), as in drink_water.
