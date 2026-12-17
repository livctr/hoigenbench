## Scene

A person stands at the foot of a queen bed, to its right, both arms hanging. The comforter lies bunched at the foot
of the bed. The pillow lies at the head of the bed, off to one side and askew.

## Motion and interaction

The person takes the comforter's top edge in both hands, fingers gripping the cloth, and pulls it up toward the head of
the bed, walking along the bed's side as needed and going round to the other side to even it, until it covers the
mattress, hangs down evenly on both sides and its top edge lies a little below where the pillow goes. They smooth it
flat with the palms, stroking out the wrinkles. Then they pick the pillow up with their hands and lay it flat, centred
at the head of the bed. The arms hang at the sides again. The person keeps their balance throughout and neither kneels
nor leans on the bed.

## Adaptations from the ADL

1. **Status pending_physics** (gaps): (1) walking: a queen bed is made from both sides and along its length; the body
   has a static stance only; (2) cloth: the comforter is a 2.29 x 2.29 m flex sheet (MuJoCo 4, not flipped); the rubric
   reads its planned signals (centroid frame, cover fraction, flatness, overhangs, head gap, floor fraction). Today's
   scene builds the bed and the pillow with the standing body at the foot of the bed.
2. **The pillow is a rigid box** (class: stand-in). A pillow's squash is not the point of placing it; a soft pillow
   is planned with the deformable solids.

## Ambiguities and readings

1. **"Pull the comforter up to the head of the bed"**: its centre moved at least 40 cm toward the head with the hands on
   it, its top edge within 30 cm of the headboard (room for the pillow).
2. **"Covers the mattress evenly"**: at least 90 % of the mattress top covered, the overhangs left and right within 10 cm
   of each other.
3. **"Smooth it flat"**: palm strokes on it (at least 20 cm of palm travel), then an RMS height over the mattress of at
   most 3 cm.
4. **"Place the pillow centred at the head"**: its centre within 10 cm of the bed's centre line and 20-45 cm from the
   headboard, lying flat, on the bed, untouched; picked up, not pushed (manner).
5. **Manner and care**: the comforter gripped with the fingers; nothing ends on the floor; no kneeling or leaning on the
   bed. Walking around the bed is allowed; falling is not.
6. **"The arms hang again"**: the right wrist ends within 10 cm and 45 degrees of where it hung at the start.
