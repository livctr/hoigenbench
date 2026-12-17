# Feasibility: staple a stack of papers (ADL-030, staple_papers)

## Reach

source/reach.yaml lists the four contacts the text implies; `hgb taskcheck` classified them (seated_reach):

| contact | hand | kind | point | class |
|---|---|---|---|---|
| pinch_stack_start | R | pinch (thumb on top of the 25 mm overhang) | (0.12, -0.012, 0.741) | A |
| hold_stack_in_throat | R | pinch (the stack's bottom-right region, corner on the anvil) | (0.01, 0.06, 0.76) | A |
| press_stapler_head | L | press (palm on the arm over the head) | (-0.10, 0.2635, 0.802) | A |
| setdown_stack | R | pinch (laying the stack down right of the stapler) | (0.12, 0.03, 0.742) | A |

The layout came from the reach: half-letter sheets (a letter stack in the throat would overhang the desk's front edge)
and the stapler left of the midline with its head toward the subject (the stack's top-left corner leads into the throat
when the stack is pushed away from the body).

## Mechanism rig

A stapler rig (standalone objects scene, no body; forces by xfrc on the arm at the point over
the head; a RIG, not a demo):
- rest 1 s: arm at 0.0 deg (open stop), base drift 0 mm;
- empty stroke (load ramped 0 -> 6 N over 3 s): the arm starts to close at 1.0 N (0.24 deg) and closes onto the anvil at
  ~2.7 N (the spring's 0.30 -> 0.59 N m less the arm's weight moment);
- stack corner in the throat, far end held (soft weld standing in for the hand): head-on-stack force 6.8 / 14.2 / 21.7 /
  29.1 / 36.5 / 43.8 / 51.2 / 53.2 N at 10 / 18 / 26 / 34 / 42 / 50 / 58 / 60 N applied; the stack does not move
  (0.06 mm); base tilt <= 0.003 deg; on release the arm is back at 0 deg within 0.1 s;
- the same with the far end only resting on a block (no hand): the corner creeps 12 mm out of the throat during the
  press (the head's arc drags it): holding the stack matters (text step 2, C4).
- Two builder lessons: (1) MuJoCo's parent-child filter drops the head-anvil contact (the arm is the base's child), so
  an explicit object-internal pair restores it and the joint stop lies 2 mm past the anvil; (2) the 11 g stack's
  contacts sank ~1 mm under a 35 N press with the props' solimp (an earlier lesson), so the head and anvil take solimp
  0.99 0.999 with solmix 100 (head force then tracks the press as above).

## Physics notes

- The staple is not simulated (no legs, no clinch, no binding): "stapled" is the head-on-stack force at the drive
  threshold, re-checked from contacts and poses (text adaptation 2). After the staple the stack is still one rigid
  body, so "the stack holds together" is not testable here.
- Paper is a rigid 1 mm plate (real 5 x 0.1 mm); squaring loose sheets is not modelled (adaptation 1).
- The drive threshold assumes a reduced-effort desk stapler (33 N); a conventional one needs 67-133 N.
- Object-on-table friction: support_friction on (P's sourced values).

## Items no body has passed yet

All of them. Open questions for a policy: the pinch of a 1 mm rigid plate at a 25 mm overhang (the flat / precision
families have not benched such an object); a 33 N one-hand press at table height by the seated body (the body's
downward press capacity at this posture is not validated); holding the stack still while the other hand presses.
