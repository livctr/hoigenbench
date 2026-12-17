# tie_shoelaces feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Eight declared contacts (source/reach.yaml): take each free end on the table beside the heel (y 0.03), pull the half
knot (both hands 13 cm out, z 0.87), pinch the first loop's neck over the throat (left), the second loop's far end
(right), and the right power grasp on the heel counter at rest and 12 cm up. Classes in the taskcheck output.

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Table, chair: drink_water's.
- Shoe: the repo's `shoe` builder (hoigenbench/sim/objects/shoe.py: EU 43 low sneaker, 288 x 92 x 85 mm, 0.32 kg,
  rigid primitives, closed top). It rests on the table (taskcheck: still over 3 s, drift < 2 mm). No eyelets or tongue.
- Lifting the shoe: 0.32 kg by the 84 mm heel counter is a normal one-hand power grasp (grip/load band 4.5-6.2,
  AUTHORING 7.4); not rigged with the body yet.

## 3. Planned physics and the gap

- **Eyelets** (pending `eyelets`, builder a19_eyelet_rings): 3 pairs of rigid rings (8 capsules each, inner radius 3
  mm) on the throat at x 0.06 / 0.085 / 0.11 m, y +-0.02 m of the shoe frame, part of the shoe body (no new mechanism).
- **The lace** (pending `laces`, builder a19_shoelace): a 1.0 m 1D flex of 101 vertices (1 cm), 4 mm diameter, ~6 g/m
  (0.06 g per vertex), inextensible edges, self-collision on, friction 0.8 (estimates), criss-crossed through the 3
  eyelet pairs; the lacing below them is not modelled (the lace may slide through the rings).
- **The gaps** (why pending_physics):
  1. **Knot-holding self-contact.** A half knot and a bow hold only by cord-cord friction under tension (capstan-like
     wraps). MuJoCo 4.0.1's 1D flex supports self-collision, but a pulled half knot between two 4 mm cords, with the
     cord sliding over itself, is unvalidated: the solver may let the cords pass through each other (no thickness
     margin) or jam. Needs a rig: two cords, one half knot, pulled to 5-10 N (estimate), slip < 1 cm.
  2. **A light cord under the fingers** (light sub-gram parts under large force stay pending_physics):
     0.06 g vertices pinched by 1-3 N finger pads; needs a pinch-and-pull rig (vertex radius vs pad penetration).
  3. **Eyelet threading.** Rings around a 1D flex need flex-geom contact in a closed ring (4 mm cord in a 6 mm ring);
     the cord may tunnel through a ring capsule at speed.
  4. **Cost.** 101 vertices with self-collision plus two hands next to them: not costed (estimate 20-60 ms/step from
     the 4.0.1 cord / cloth numbers; ~15-45 min per 45 s episode).
- **What today's engine would give**: none of the above is built; no fake claims today's behaviour. The fake
  `bow_slips_when_lifted` shows what the rubric does when the bow falls apart on the lift (too little cord friction,
  or a loose bow): X5 / X6 lost.

## 4. Items no body has passed yet

All of them (pending_physics): every knot event and item needs the planned lace; the shoe lift (E6 / E7, M5) builds
today but is untested by a policy.

## Knot probes (2026-11-22): gap 1 partly answered; NOT ready (no lace / eyelets built)

Probe geometry:
the two lace ends leave two eyelet points 20 mm apart, twist 360 deg round each other over 24 mm (the crossed-and-tucked
half knot: two crossings), then run out sideways 12 cm; 4 mm lace, 6 g/m, friction 0.8 (a19_shoelace estimates);
per-task numerics as juice_straw v2 (dt 0.25 ms, Newton). Rig-only hands: a force on each free end ramped to 8 N along
+-x, the ends' side / height held by a soft spring (with force-only ends the pair just spins and the twist unwinds:
knot_n25_2.5_8_free.json), then end B eased to 1 N.

| lace model (file) | result |
|---|---|
| 1D flexcomp, edge equality, selfcollide auto, 2.5 mm edges (knot_n25_2.5_8_hold) | NOT usable: the ends travel 140 mm at 8 N (the lace stretches ~50 %): with edges shorter than the 4 mm diameter, elements two apart already overlap at rest (238 contacts) and push the lace apart; stiffer edges (solref 0.5 ms, solimp 0.999-0.9999) still 103 mm (knot_n25_2.5_8_hold_stiff) |
| 1D flexcomp, 5 mm edges (knot_n25_5_8_hold_seg5) | NOT usable: the edge equality does not hold the 0.027 g vertices under 3-8 N (the ends fly out to +-1 m; the known "light vertices let a pulled cord stretch" limit) |
| **capsule chain on ball joints, 4.2 mm segments, 0.019 g each, strands fixed at the eyelets (knot_cable_8)** | inextensible (end travel 9.8 mm at 8 N = the knot tightening); the strands never pass through each other (min centre gap 3.46 mm vs 4.0); the twist holds while both ends pull 8 N; with one end eased to 1 N the knot slips (27 mm / 23 mm) and unwinds (a real first half knot also loosens when one lace is let go; magnitude unvalidated); 2.0 ms per step for 82 bodies |

Reading: build the lace as a joint chain (MuJoCo 4.0.1 has no `composite`; nested capsule bodies on ball joints, segment
>= the diameter so non-adjacent capsules of one strand do not touch at rest), not as the planned 1D flex. Still open:
gap 2 (fingers pinching 0.02 g segments: test as unwrap_bandage's tab probe, which holds a 0.05 g part at 0.25 ms),
gap 3 (eyelet rings round a chain), the bow (two loops, a wrap and a pull-through) and the lift (X5, the success item),
and the cost with the body (~2 ms per step for the laces alone at 0.25 ms). Estimate: a builder + 3 rigs, a day.
