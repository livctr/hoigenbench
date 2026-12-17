## Scene

A person sits on a chair at a table; their hands rest on their lap under the table. On the table (v3: right of the midline, turned 15 deg toward them) stands a
small wall cabinet (0.28 m wide, 0.30 m tall) with one door hinged on its left edge. A round metal knob near the door's
right edge is loose: it is held on by a small machine screw (M4, slotted pan head) that comes through the door from the
inside and has backed out about one and a half turns, so the knob wobbles on it (about 1 mm of play). To the right of the
cabinet stands a desktop drawer unit (the kitchen junk drawer) turned to face the person's midline, with a round knob
pull; in its drawer a Phillips screwdriver (red 38 mm handle) rests on a raised two-post holder, handle toward the front (v5).

## Motion and interaction

The person pulls the drawer out and takes the screwdriver by its handle. With the other hand they pull the cabinet
door open by its knob (about a right angle). Holding the knob from the front with that hand, they put the screwdriver's
blade into the slot of the screw head on the inside of the door and turn it clockwise, in a few wrist turns, until the
screw stops: the knob is drawn tight against the door and no longer wobbles. They put the screwdriver back in the drawer
(or down on the table), swing the cabinet door back by its knob and push it shut, push the drawer shut, and both
hands return to the lap. Either hand may play each role.

## Adaptations from the ADL

1. Seated at a table instead of standing at the kitchen counter: the cabinet is a small wall-cabinet stand-in on the
   table and the junk drawer a desktop drawer unit, both within seated reach (the triage's relocation)
   (class: posture).
2. The loose knob is an M4 machine screw in a tapped zinc knob on the generic screw thread (thread.py, M4 preset
   unchanged), started 1.5 turns loose; the parts are rigid, so the screw stops where the knob meets the door (the
   rubric's "tight", 30 deg before the thread's nominal seat) instead of building preload elastically
   (authoring rig: it stalls there at 0.25-0.29 N m) (class: stand-in).
3. The screw's slot is modelled 1.6 mm wide instead of ISO 1580's 1.2 mm so that the 1.0 mm blade enters with 0.3 mm a
   side (contact numerics) (class: stand-in).
4. The cabinet door has a plain hinge with friction and a stop, no magnetic catch (it stays where it is put) (class:
   stand-in).

5. (v2, 2026-12-08) The knob screw has a combination (slot + cross) pan head and the
   screwdriver is a cushion-grip Phillips (cross) driver with a 38 mm handle, the common knob-screw product and a common
   household driver (a slotted 180-deg head cannot be re-entered inside one forearm stroke). Contact numerics of the
   loose parts: the screw declares 35 g and the knob a principal inertia of 3e-4 kg m^2 (numerical floors like thread.py's
   part inertia floor: MuJoCo's contact / constraint rows scale with the light body's mass and inertia, so at 3.5 g the
   driver's wall contact shoves the screw and a held 35 g knob still turns with it), and the screw's contacts use a
   torsional friction of 1.7 mm (pan head on wood, mu 0.5 x ~3.3 mm effective radius) instead of the generic 10 mm, which
   made the head-on-door friction alone 0.06 N m at a 6 N push (3x the thread's running torque) (class: stand-in).

6. (v3, 2026-12-09) Layout for one seated person's reach (premise unchanged: fetch the driver
   from the drawer, open the cabinet, tighten, close both): the cabinet stands right of the midline (on_table (0.275, 0.234),
   turned 15 deg toward the person; door still starts CLOSED, E3 at 45 deg kept); the drawer unit is a narrow one (0.17 m
   wide (v4: 0.155), 0.36 m deep) standing right of the cabinet, clear of the door's swing (its right edge 1.5 cm over the table's
   edge; v4: flush); the screwdriver no longer lies on the box floor but rests in an organizer insert, a raised holder (two saddle
   posts + an end stop, 8.5 cm above the box floor) with the handle toward the front, so a hand can close round the
   handle (fixtures.py drawer opt-in param `insert`) (class: layout / holder).

7. (v4, 2026-12-10) The drawer unit is 0.155 m wide instead of 0.17 (x 0.445-0.600: it now
   stands fully on the table, flush with its right edge; left edge, depth, height and pull unchanged), and the holder sits
   against the box's left side (the side panel is the holder's left wall), so the driver lies 2.1 cm further left
   (x 0.5087) (class: layout / holder).
8. (v5, 2026-12-10) The drawer unit is turned to face the person's midline (yaw -90: front at
   x 0.50, the box x 0.50-0.70 and y -0.085-0.225; 0.31 m wide, 0.20 m deep, 0.20 m tall) and its bar pull is replaced by a
   round knob (IKEA ENERYDA, 35 x 35 mm; the drawer builder's `pull: knob` option) at 35 % of the front's height. The
   screwdriver lies on a two-post holder (a saddle under the handle's butt end, a post and two lips round the shaft near the tip),
   turned 35 deg, so that the drawer pulled 0.25 m out brings the handle to about (0.35, 0.04, 0.87). The table is 1.42 m
   wide (was 1.2) so the deeper unit stands on it. Why: with the front facing the person every reachable pull left the
   handle either too far forward for a right-hand power grasp or the pull out of reach; a side-facing
   drawer pulled toward the midline puts the handle where a right hand closes round it. The unit's far edge stays clear
   of the cabinet's yaw-15 front face over the whole pull (an earlier placement jammed on it at 7 cm). Real: junk drawers
   in a side cabinet, round knob pulls (ENERYDA). Premise unchanged (drawer opened, screwdriver taken from it, door opened,
   knob tightened, both closed) (class: layout / handle / holder).
9. (v6, 2026-12-11) The knob starts 0.45 turn loose (162 deg out of its seat; was 1.5 turns:
   builder param `loose_turns`, default unchanged), so two ratchet strokes of the screwdriver tighten it; the axial play at the
   start is ~0.26 mm (was ~1 mm). Real: a knob is usually noticed and tightened when it starts to wiggle. The tight criterion
   (<= 35 deg of the seat) is unchanged. Rubric: "a hand grasps the screwdriver" (E2, E4, the turning window) accepts the
   palm as the opposer of the fingers as well as the thumb (grasped_by opposer "thumb_or_palm"; also C2's handle grip, whose
   note already read "thumb or palm and two fingers"): a power grip on a handle is
   fingers against the palm; a palm pushing from one side with the fingers beside it still fails the opposition check.
   Premise unchanged (class: start state / grasp reading).
10. (v7, 2026-12-11) A shallow desk tool tray (an organizer / pen tray, 0.19 x 0.29 m, 4 cm walls, one
   compartment; such trays are sold for desks and drawer tops, typically 20-35 cm long and 3-6 cm deep) sits on the drawer unit's top,
   outside the door's swing and clear of the drawer's pull, so the screwdriver can be put down where the right hand ends the
   strokes and stays put (on the bare top a released power-wrapped driver rolled off). The rubric's "screwdriver put down" (M7)
   accepts the tray as a support. Premise unchanged (class: layout / a common holder).
11. (v8, 2026-12-11) "Put down, not dropped" (M7) is judged on the set-down itself, not
   only the end state: after the last hand contact the screwdriver's centre of mass may fall at most 1.5 cm and move at most 2 cm
   (over 2 s). A tool let go in the air, tossed, or tumbling across the tray fails this check even when the tray's walls catch it.

12. (v9, 2026-12-11) The desk tool tray has a thin non-slip liner on its floor (1 mm, the kind of rubber /
   foam liner sold for drawers and desk organizers). A round-handled screwdriver laid in it stays where it is put instead of
   rolling slowly across the tray (the simulator gives the bare floor no rolling resistance). Nothing else changes.
13. (v10, 2026-12-11) The cabinet door hangs on friction-hold hinges: it stays at whatever angle a
   hand leaves it (like a concealed cabinet hinge with a friction / soft-close damper, or a constant-torque positioning hinge),
   instead of swinging freely at the lightest touch. Opening or closing it takes a few newtons at the knob. Nothing else changes.
14. (v11, 2026-12-11) The screwdriver is put down on a small desk-height side table (0.74 m, an
   L-desk return / desk-side table) standing just in front of the desk's right corner, beside the chair: a lipped tool tray with
   a non-slip liner is fixed to its top. On the drawer unit's top (0.94 m) the seated person had to lift the hand above the
   shoulder with the elbow out to put the tool away; at the side table the tool is set down with a bent elbow, hand well below
   the shoulder, as people do. The old tray on the drawer unit stays but is not needed. Nothing else changes.

## Ambiguities and readings

1. **"Turn the screw until tight"**: the screw turned in until the knob meets the door (thread angle <= 35 deg from the
   seat: the play is gone) by the screwdriver: on at least half of the frames the screw turns tighter, the blade
   touches the screw and a hand grasps the screwdriver, and both in the second before. Turning the head with the
   fingers does not count (the ADL names the screwdriver).
2. **"Hold the knob from the front"**: the hand that does not hold the screwdriver touches the knob while the screw
   turns; scored as a manner item. (Without it the knob turns with the screw and nothing tightens.)
3. **"Open the cabinet"**: the door open at least 45 deg, moved by the body (the door, the knob or the screw).
4. **"Take the screwdriver from the drawer"**: the drawer pulled out at least 12 cm, the screwdriver grasped and lifted
   3 cm off the drawer. Where it ends is free (back in the drawer or on the table), as long as it is put down, not
   dropped.
5. **"Cabinet and drawer closed"**: the door within 2 deg and the drawer within 1 cm of shut, each moved by the body,
   after the knob is tight (the drawer after the screwdriver is out).
6. **which hand**: the ADL names none, so every role accepts either hand and no hand preference is scored.
7. **"original position"** of the hands (not in the ADL text; the lap rest of every seated task): each wrist within 5 cm
   and 30 deg of its pose at the start.
