## Scene

A person stands in a bathroom facing the long side of a bathtub, near its middle, arms hanging at their sides. The tub
is about 1.5 m long, with a rim about 38 cm high and walls at both ends. A plastic shower curtain liner hangs from
rings on a rod mounted just inside the tub's front wall, so the liner hangs inside the tub. The curtain is bunched at the
left end of the rod. The curtain's free vertical edge, the leading edge, is the one nearest the person.

## Motion and interaction

The person reaches with the left hand and grasps the curtain's leading edge at about chest height (between the thumb
and the fingers, or gathered in the hand), and draws the curtain to the right along the rod, the rings sliding. Near
the middle of the tub the right hand takes over the leading edge and carries on drawing it to the right until the
leading edge reaches the far (right) end wall, so the curtain spans the whole length of the tub. The person keeps the
drawn edge inside the line of the rim, so the bottom hem hangs inside the tub along its length (if part of the liner
catches on the rim, they push it in). The person lets go and returns both hands to their sides.

## Adaptations from the ADL

1. The curtain is simulated as MuJoCo 4.0.1 edge-equality flex cloth (inextensible, no bending) attached to sliding
   ring bodies; a real PEVA liner is a film with some bending stiffness, which is not modelled (class: material).
2. The person stands at the middle of the tub and hands the leading edge from the left hand to the right hand instead
   of walking along the tub; the standing body does not step (class: layout).
3. A coarse 5 cm cloth grid, refined to 2 cm around the grasp zone at chest height (1522 vertices), for the 1.83 m
   curtain - the cloth vertex budget (class: stand-in).
4. v3: the rod is mounted 3 cm inside the front wall's inner face, so the liner hangs inside the tub
   from the start, as a liner is normally installed; the v2 scene hung it over the rim's middle, outside the tub, and asked
   for a lean-and-push tuck of the hem. The person stands 8 cm right of the tub's middle and the bunched curtain is 0.27 m
   wide, so both the first grasp and the far wall are within the arms' reach from one stance (class: layout).

## Ambiguities and readings

1. **"Grasp the leading edge"**: a hand holds the curtain (pinch or handful) within 10 cm of its leading edge.
2. **"To the far wall"**: the leading edge (the mean of its column) ends within 10 cm of the far end wall.
3. **"The bottom hem hangs inside the tub"**: from the moment the curtain spans the tub, at least 80 % of the hem lies
   inside the tub, below the rim and behind the inner face of its front wall, and it still does at the end. How it gets
   or stays there (keeping the edge inside the rim while drawing, pushing a caught part in) is free.
4. **"Spans the tub"**: at least 90 % of the tub's long side, from the rim up to 1.9 m, is covered by curtain.
5. **Handover**: drawing with one hand all the way, or with both, is free; the handover is the common way and is not
   scored by itself.
6. **End state**: spanning the tub, hem inside, released, still.
7. **"Return"**: each wrist ends within 5 cm and 30 deg of its start.
