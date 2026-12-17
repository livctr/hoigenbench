## Scene

A person sits at a kitchen counter with both hands resting on their lap under the counter.

- **The spill.** A small spill, a wet patch about 12 cm across, lies on the counter in front of them.
- **Spray bottle.** A spray bottle of cleaner stands on the counter to the right of the spill, its nozzle pointing away
  from the person. Squeezing the trigger fully once gives one spray.
- **Towels.** Further right stands a pop-up paper towel dispenser. The next folded paper towel stands half out of its
  top slot.
- **Trash can.** A small open trash can stands on the floor to the right of the chair.

## Motion and interaction

1. **Spray.** The person lifts the right hand from the lap and picks up the spray bottle: a power grasp around its
   body below the head, with the index finger on the trigger. They lift it, point the nozzle at the spill, and
   squeeze the trigger once or twice to spray the spill area. Then they set the bottle back down upright on the
   counter and let go.
2. **Towel.** The right hand takes the folded paper towel from the dispenser between the thumb and fingers and pulls
   it out.
3. **Wipe.** The right hand lays the towel flat on the spill. Holding it under the fingers or the palm and pressing
   gently, the person wipes back and forth over the whole spill until it is dry, going over every part at least
   twice.
4. **Discard.** The right hand lifts the used towel, carries it to the trash can beside the chair, and drops it in.
5. The right hand returns to its original position on the lap. The left hand may rest or help; it is not needed.

## Adaptations from the ADL

1. **No tearing.** The ADL tears a paper towel off a roll; the simulator cannot tear. A pop-up dispenser of folded
   paper towels, a real product of the same class, presents the next towel to be pulled out. The towel is a rigid
   folded pad (cloth is not yet simulated). This reading change dates from 2026-11-14 (class:
   stand-in).
2. **No liquid.** The spray and the spill are not simulated as liquid.
   - The spill is a marked patch on the counter.
   - A spray counts when the trigger is squeezed through its stroke while the bottle is held up with the spill inside
     the spray cone (20 deg, 0.6 m reach). The cone is computed from the bottle's pose.
   - "Wipe until dry" is scored as a measured proxy: at least 90 % of the patch wiped at least twice by the towel,
     pressed with at least 1 N and moving (class: material).
3. **The trigger** is a real sprung lever. It needs about 8 N to start and 20 N at full travel, measured 40 mm from
   its pivot; 20 N is from a trigger-sprayer patent's measurement (class: mechanism).
4. **Layout** (class: layout):
   - The ADL's "spray bottle at the back of the counter by the sink" and "trash can at the end of the counter" are
     brought within seated reach: the bottle 30 cm onto the counter, the can on the floor beside the chair
     (tasks/adl_triage.csv: "trash can beside the chair").
   - The counter is drink_water's 0.74 m table.
5. **The bottle is set back down** after spraying. The ADL does not say so; it is the natural end, scored as end
   state (class: layout).

## Ambiguities and readings

1. **Which hand**: the right hand does every step. The left hand may rest or help; it is not scored.
2. **"Spray the spill area"**: at least one full trigger stroke made by a finger of the hand holding the bottle, with
   the bottle lifted and the spill centre inside the spray cone. One to four sprays get full credit; eight or more get
   none (soaking).
3. **How the bottle is held when spraying**: tilted no more than 45 deg from upright for full credit. Aiming down at
   a spill about 30 cm away needs about 40 deg. A stroke tilted beyond 60 deg does not count, because the dip tube
   would draw air.
4. **"Wipe until dry"**: every part of the spill wiped at least twice (two passes), over 90 % of it, with the towel
   pressed (>= 1 N) and moving.
5. **The towel, not the hand**: the bare hand should not touch the spill.
6. **"Drop the used towel in the trash can"**: the towel ends inside the can, released.
7. **Wiping pressure**: gentle. Full credit up to a median of 15 N; this is a chosen limit with no data.
8. **"Original position"**: the right wrist's starting pose on the lap.
