## Scene

A person sits at a bathroom vanity counter with both hands resting on their lap under the counter.

- **The mirror.** A framed wall mirror stands at the back of the counter, its glass facing the person: 22 cm wide and
  28 cm tall, from 10 cm above the counter, 21 cm in front of the counter's near edge. It is to be cleaned.
- **The cabinet.** A small closed cabinet stands on the counter to the right of the mirror. Its door is hinged on its
  right edge and has a vertical bar handle near its left edge; a magnetic catch holds it shut.
- **In the cabinet.** A spray bottle of glass cleaner stands on the cabinet floor at the right, its nozzle pointing
  away from the person. Squeezing the trigger fully once gives one spray. A folded microfibre cloth (a square pad
  about 15 cm across) stands on its edge near the cabinet's left wall.

## Motion and interaction

1. **Open.** One hand reaches for the cabinet's handle and pulls the door open, wide enough to reach in.
2. **Spray bottle.** A hand takes the spray bottle out: a power grasp around the bottle, then lifted clear of the
   cabinet. Holding it upright in front of the mirror, with the index (or middle) finger of the holding hand on the
   trigger, the person points the nozzle at the glass and squeezes the trigger once or a few times to spray it. Then
   they set the bottle down on the counter (or keep it in the other hand).
3. **Cloth.** A hand takes the folded cloth out of the cabinet, for example pinching its top edge between the thumb
   and fingers, and settles it flat in the hand (it may be laid on the counter and taken again).
4. **Wipe.** Holding the cloth flat against the glass under the palm and fingers and pressing gently, the person wipes
   the mirror in overlapping strokes, going over every part of the glass at least twice, until it is clean.
5. **Return.** The cloth goes back into the cabinet (folded flat or standing), and the spray bottle goes back upright
   on the cabinet floor; each is let go inside.
6. **Close.** A hand (or the forearm) pushes the door shut until it closes.
7. Both hands return to their positions on the lap. Either hand may do any step, and the hands may pass an item from
   one to the other; the free hand may rest or help.

## Adaptations from the ADL

1. **Seated relocation.** The ADL is done standing at a bathroom sink with the items in the cabinet under the sink.
   Here the person is seated at drink_water's 0.74 m table, the mirror stands at the back of the counter and the
   cabinet stands on the counter beside it (tasks/adl_triage.csv ADL-063: "relocate-approved: mirror panel within
   seated reach; cabinet; chair"). A floor-level cabinet is out of seated reach (class: posture).
2. **A small mirror, close.** The glass is 22 x 28 cm (v4; was 36 cm wide), the part of a bathroom mirror a seated person reaches with a
   cloth, and its face is 21 cm onto the counter (a real vanity counter is 43-56 cm deep and a standing person leans
   over it). The mirror is a fixed panel (class: layout).
3. **The cloth is a rigid folded pad.** Cloth is not simulated in this task: the folded microfibre
   cloth is a rigid 15 x 15 x 1 cm, 27 g pad. It is stored standing on its edge (file-folded) so that it can be pinched
   from above; a soft folded cloth lying flat is grabbed by squeezing it, which a rigid pad does not allow (class:
   stand-in).
4. **No liquid.** The cleaner and the "streaks" are not simulated (class: material).
   - A spray counts when the trigger is squeezed through its stroke by a finger of the hand holding the bottle up, with
     the nozzle's centre line meeting the glass within 0.6 m (computed from the bottle's pose).
   - "Wipe until streak-free" is scored as a measured proxy: at least 90 % of the glass wiped at least twice by the
     cloth held flat, pressed with at least 1 N and moving, after the spray.
5. **The spray trigger** is wipe_spill's real sprung lever: about 8 N to start and 20 N at full travel, 40 mm from
   its pivot (US 8,322,631); the bottle is a 500 mL trigger sprayer, 0.55 kg (class: mechanism).

## Ambiguities and readings

1. **Which hand**: either hand may do any step, and an item may pass between the hands (AUTHORING 14.1: the ADL names
   no hand). The trigger must be squeezed by the hand holding the bottle.
2. **"Take out the spray and cloth"**: each item leaves the cabinet with a hand (or other body part) on it; in either
   order, before it is used.
3. **"Spray the mirror"**: at least one full trigger stroke with the bottle held up (2 cm or more above where it stood,
   touching no furniture) and the spray's centre line hitting the glass within 0.6 m. One to four sprays get full
   credit, eight or more none (soaking).
4. **How the bottle is held when spraying**: upright enough for the dip tube, within 45 deg of vertical for full
   credit; a stroke tilted beyond 60 deg does not count. Spraying a vertical mirror needs little tilt.
5. **"Wipe it in overlapping strokes until streak-free"**: every part of the glass covered at least twice by the
   cloth's face (two passes) over 90 % of the glass, the cloth held, pressed (>= 1 N), flat on the glass (its face
   within 30 deg of the glass) and moving, counted from the first spray. Wiping with no spray at all is a dry wipe and
   earns half of that item.
6. **The cloth, not the hand**: the bare hand should stay off the glass; fingertips at the cloth's edge brushing it
   for up to 5 % of the wiping time are allowed.
11. **The bottle between the take-out and the spray**: it may be set down on the counter (for example while the cloth
    is taken out) and picked up again; it should not be dragged or slid along without a hand holding it.
7. **Wiping pressure**: gentle; full credit up to a median of 15 N (a chosen limit, no data).
8. **"Return the items"**: the bottle stands upright inside the cabinet and the cloth lies or stands inside it, each
   carried in and let go (no hand on it), and still there at the end.
9. **Closing the cabinet**: not in the ADL's text but its natural end ("cabinet closed" at the start); scored as the
   end state. The door may be closed by the hand or pushed shut with the forearm.
10. **"Original position"**: both wrists' starting poses on the lap.
