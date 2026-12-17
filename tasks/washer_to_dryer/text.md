## Scene

A person stands in front of a front-loading washer (on the left) and a dryer (on the right), side by side on pedestals,
both arms hanging. Both doors are closed; the washer's door opens to the left, the dryer's to the right. Four wet
garments lie in the washer's drum.

## Motion and interaction

The person opens the washer's door with the left hand and the dryer's door with the right hand, pulling each by its
handle until it stands wide open. Reaching through the washer's porthole, a hand takes the garments one at a time
(fingers gathering the wet cloth; the left hand is the nearer one and may pass each garment to the right hand), draws
each out and puts it into the dryer's drum (placing it, or tossing it the last bit). When the washer is empty, the right hand pushes the dryer's door shut until it latches. The washer's door is
left open to air the drum. The arms hang at the sides again. The person keeps their balance throughout and leans on
nothing heavily.

## Adaptations from the ADL

1. **Machines on 15-inch pedestals** (class: real product). The portholes are at ~0.93 m instead of ~0.55 m, within a
   standing body's reach (the static stance cannot crouch); pedestals are sold for these machines.
2. **Four garments** (class: shortened). A load is more; the motion per garment is the same.
3. **Doors hinged on their outer edges, machines 0.22 m apart, the person 0.30 m in front** (class: layout).
   Front-loader doors are reversible; opening away from the space between the machines, with the machines 0.10 m
   further apart each than side by side, keeps both doors' swing clear of the torso (>= 58 mm) while the handles and the
   portholes are within the near hand's reach (2026-11-15: standing IK and door-sweep check, source/feasibility.md).
   Each door is opened by the hand on its side (the opposite hand, hanging, would be in the door's swing).
4. **Status pending_physics** (gap): the garments are cloth (MuJoCo 4 flex, not flipped); reaching to a
   drum's back (0.55 m deep) also needs a forward lean the static stance only partly gives (task.yaml `pending`). The
   machines and doors build today.

## Ambiguities and readings

1. **"Open both doors"**: each door opened by the person to at least 55 degrees (wide enough to reach through the
   porthole from the hinge's far side; task v2, as in load_washer: from the fixed standing place a door
   swung wider cannot be reached again to close it); by their handles = manner.
2. **"Move all the clothes from the washer to the dryer"**: every garment taken out of the washer with a hand on it and
   resting inside the dryer's drum (its centre inside, and at least 90 % of its cloth when that is logged); placing or
   tossing the last bit both count.
3. **"Close the dryer door"**: latched (within 1 degree) with every garment inside.
4. **"Leave the washer door ajar"**: not latched (at least 5 degrees open) at the end; how far is free.
5. **Manner**: the garments taken with the fingers (not swept out with the forearm); the doors worked with person-like
   forces; no heavy leaning on the machines (a hand may rest on a machine's top).
6. **Balance**: standing, feet in place, the stance never lost. **"The arms hang again"**: the right wrist ends within
   10 cm and 45 degrees of where it hung at the start.
