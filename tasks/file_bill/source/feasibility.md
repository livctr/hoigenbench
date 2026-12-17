# Feasibility: file_bill (ADL-082)

## Reach (source/reach.yaml; taskcheck)

Seated SMPL-X neutral, body v3, drink_water's chair (hoigenbench/validation/seated_reach.py through taskkit/reach.py),
keep-outs: the carcass, and the drawer front and box at q = 0.15 m.

| contact | hand, kind | class | note |
|---|---|---|---|
| bar_closed_R | R hook, palm down over the bar | B | the closed drawer's bar (0.14, 0.253, 0.934) |
| bar_closed_L | L hook | D (not required) | 102 mm short across the body |
| bar_open_R | R hook, palm down, drawer out 0.15 m | A | |
| push_front_R | R palm on the open front | C (not required) | closing by the bar (bar_open_R) is A |
| pinch_bill_start_L / _R | L / R pinch of the overhanging near edge | A / A | |
| bill_into_folder_L | L pinch at the bill's top edge, the bill 60 % into the Bills mouth (0.10, 0.242, 1.045), palm forward-down | A | |
| bill_into_folder_R | R, the same at x 0.14 | A (not required) | |
| bill_into_folder_L_palm_back | L, palm toward the subject, fingertips down | B (not required) | |

Layout probe (2026-11-14, 32 variants): with the palm facing away from
the subject (fingertips down) the insertion is C (left) / D (right, 6 mm short); palm toward the subject B; palm
forward-down A. Insertions with the hand at the mouth's height (z 1.00, 0.98) are D: the probe's keep-out box is the
whole drawer box (its open top is not modelled), so only pinches above the box top (1.02) are meaningful; the bill is
93 mm tall, so a pinch at its top edge stays above the box until the bill is ~75 % in.

## Mechanism (an authoring rig)

The rig sets joint states and pushes the drawer box with an applied force (a RIG, not the task):
- the drawer starts to move at a pull of 6.7 N (ramp 0 -> 15 N over 4 s; the drawer's 6 N slide friction, Jain et al. 2010
  median 5-7.5 N);
- the bill placed upright 3 cm above the mouth of each of the four folders (drawer out 0.25 m) and released falls into
  that pocket and stands on its bottom, upright (4 / 4; centre 46.5 mm above the pocket floor = half its height);
- with the bill in the Bills folder, a 15 N push closes the drawer in 1.0 s (q 0.25 -> 0.002); the bill stays in its
  pocket (tilt 5 deg, centre inside).

## Physics notes

- The bill is a rigid 1 mm plate (4.5 g) and the folders are rigid pockets fixed in the drawer box (text.md adaptations
  1-2); paper bending and folders swinging on their rods are not modelled. The folder sheets take stiff contact
  parameters (solimp 0.99 0.999, solmix 100: the lesson for light plates).
- The bill's near edge overhangs the desk by 20 mm (text.md adaptation 3) so a pinch can get under it.
- 4.5 g: no grip / load item (not rated under 0.1 kg).
- The drawer unit is 0.30 m tall (top 1.04 m), the folder mouths at 1.00 m: the insertion happens at about shoulder
  height of the seated body, class A only with the palm forward-down.

## Items no body has passed yet

All of them: no policy has attempted this task. Hard parts: the edge pinch of a rigid 1 mm plate at a 20 mm overhang,
turning the bill to hang edge-down from the pinch, aiming it into a 10 mm mouth at shoulder height, and the overhand
bar pull of a drawer standing on the desk (a bar wrap opened a desktop drawer 20/20 in an earlier grasp test).
