## Scene

A person stands facing a bedroom window, close to the curtains (the toes a few centimetres in front of the hanging
fabric), arms hanging at their sides. The window is about 90 cm wide and 1.1 m tall. Two fabric curtain panels hang
from rings on a curtain rod about 2.15 m above the floor. Both panels are pushed open to the sides of the window,
bunched in folds, so the window is uncovered. Each panel's inner edge, the leading edge, hangs at the side of the
window frame.

## Motion and interaction

The person raises both hands and grasps the leading edge of each panel high up, near its top, at about the height of
the raised hand (roughly 25 cm below the rod): the left hand takes the left panel's leading edge and the right hand
the right panel's, holding the fabric between the thumb and the fingers or gathered in the hand. Holding the edges, the person draws both panels across the window at the same time, the
rings sliding along the rod, until the two leading edges meet in the middle of the window. The panels hang flat and
cover the whole window. The person lets go of the curtains and lowers both hands back to their sides.

## Adaptations from the ADL

1. The curtain fabric is simulated as MuJoCo 4.0.1 edge-equality flex cloth: inextensible, no bending stiffness;
   each panel's top edge is attached to its rings, which slide on the rod (class: material).
2. Panels of 0.75 m x 1.60 m (63 in long) on a 0.90 m window, coarse 5 cm cloth grid - the vertex budget of the
   cloth model (class: stand-in, same material class).
3. The person stands still in front of the window (no steps): the leading edges start at the window's sides, within
   standing reach (class: layout). The person stands close to the curtains (heels 0.30 m in front of the curtain
   plane): from half a metre away the raised hand does not reach the high grasp of adaptation 4 (an IK reach check,
   source/feasibility.md "Conversion to a draft") (class: layout).
4. The leading edge is grasped near its top, about 25 cm below the rod, not at chest height - the simulated fabric
   has no bending stiffness, so a pull at chest height drags the fabric below the rings without sliding them (1.8 of
   45 cm of ring travel); a pull near the top slides them (class: manner).
5. A long rod has a centre bracket, which stops each panel's leading ring at the middle of the window (class:
   layout).

## Ambiguities and readings

1. **"Grasp the leading edge"**: the hand holds the panel (a pinch or a handful) within 10 cm of its leading edge.
   Pushing the fabric along with an open hand does not count as closing it.
2. **"Each panel"**: both panels are closed; one hand per panel at the same time is the common way and earns the
   two-handed item; one hand closing both in turn loses only that item.
3. **"Meet in the middle"**: both leading edges end within 5 cm of the window's centre line and at most 3 cm apart
   (an overlap is fine).
4. **"Cover the window"**: at least 95 % of the window opening is covered by curtain fabric hanging in front of it.
5. **"Slide it across the rod"**: the rings slide along the rod; a pull of up to 20 N is full credit (a curtain on
   rings slides with a few newtons).
6. **End state**: both panels closed, covering the window, released, hanging still.
7. **"Back to their sides"**: each wrist ends within 5 cm and 30 deg of its start.
