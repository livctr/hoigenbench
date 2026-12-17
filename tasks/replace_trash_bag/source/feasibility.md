# Feasibility: replace_trash_bag (ADL-016), PENDING_PHYSICS

2026-11-14. Built on MuJoCo 3.14 today: the counter (taskkit `counter`, top 0.91 m, its right end at
x = -0.30) and the 13-gal step can (a4_hinged, free base 9.8 kg, hinged lid 0.8 kg). Pending: the full bag, its trash
and the new bag (a4_bag open_box, MuJoCo 4.0.1). Body v3, standing (stance standing, sway off, heels at (0, -0.30)).

## 1. Reach (standing: the kit's reach check is seated-only)

taskcheck skips reach for standing tasks. The contacts the text implies, with their heights, for the standing reach
check (validation/standing_tasks.py reach_check); the standing envelope at authoring: counter objects 0.05-0.30 m
in from the edge in front of the working shoulder; lowest hand ~0.55 m with a hip + knee bend (no skill yet); forces
<= ~20 N fore-aft without a lean, ~25-30 N pull with a lean, ~30 N sideways. Shoulders (+-0.158, -0.207, 1.385).

| contact | hand, kind | point (world) | height | note |
|---|---|---|---|---|
| lid lip (closed) | R hook / pinch | (0.0, -0.006, 0.64) | 0.64 m | 0.20 m ahead of the shoulders' plane; below the arms-down palm (~0.75 m): a small knee bend |
| lid at the 70-100 deg stop (release) | R | (0.0, 0.30-0.43, 0.97-1.00) | ~1.0 m | arm forward, chest height |
| full bag rim, left / right sides | L / R pinch | (+-0.24, 0.18, 0.55-0.65) | 0.55-0.65 m | at the arms-down limit; a knee bend (0.55-0.6 m feasible with a bend, no skill) |
| full bag lifted clear (rim) | both | (+-0.24, 0.18, 1.40) | 1.40 m | the bag's 0.75 m walls; hands at shoulder height, load 12.5 N |
| full bag set down, neck gathered | both | (0.52, 0.15, 0.70-0.75) | 0.7 m | 0.36 m right of the right shoulder: a lateral lean |
| new bag packet on the counter | L pinch | (-0.42, 0.10, 0.92) | 0.92 m | 0.26 m left of the left shoulder, 0.31 m ahead: a lean (outside the envelope's "in front of the shoulder" band) |
| new bag held open over the can (rim) | both | (+-0.24, 0.18, 0.95) | 0.95 m | |
| new bag rim pulled over the edge | both | (+-0.24, 0.0-0.36, 0.55-0.65) | 0.55-0.65 m | at the arms-down limit, as the full bag |
| lid front, pushed closed | R palm | (0.0, 0.05-0.43, 0.65-1.0) | 0.65-1.0 m | |

Open decisions: the two low contacts (0.55-0.65 m) and the two lateral ones (the set-aside spot, the
counter packet) need a knee bend or a lean that no standing skill does yet. The scene keeps them inside the measured
envelope (lowest ~0.55 m, sideways forces <= 30 N); moving the packet nearer (x -0.30) would collide with the can.

## 2. Mechanism rig: the step can

MuJoCo 3.14 standalone, the task's can params on a floor, body v3's solver.

- **Lift force** at the lip to hold the lid: 3.9 N at 0 deg, 3.7 N at 60, 3.6 N at 70 (gravity torque 1.42 N m closed);
  past vertical (90 deg) it rests on the stop by its weight (0.29 N m at 100 deg). Inside the standing envelope's hand forces.
- **Closed, 2 s**: lid -0.05 deg, can drift 0.004 mm. **Open at the stop, 2 s**: 100.02 deg (stays open).
- **Soft close**: let go at 85 deg it closes in 5.0 s, peak 41 deg/s (the C5 band's full credit is <= 90 deg/s).
- The can (free base) does not move or tilt in any case (0.005 mm, 0 deg). Audit after reset: OK (taskcheck).

## 3. Planned physics and its gaps

The bags: a4_bag open_box 9 x 13 (365 vertices each), 0.48 x 0.37 x 0.75 m, 22 g, vertex radius 1 mm, selfcollide
auto, edge equality (inextensible, no bending). Standalone on MuJoCo 4.0.1 with body v3's solver:

- **The lining stays** (the E7 end state): the liner in the lining shape inside the can's walls, empty, no hand, 3 s:
  rim over the edge 100 % at the start and the end, rim height 0.549 -> 0.548 m, mean vertex motion 1.7 mm (max 5.5),
  11 ms/step. Found (2026-11-14): an open_box standing alone collapses: the can holds it.
- Not checked yet: lifting a 1.27 kg filled bag by its film rim (the edge equality must carry 12.5 N through ~6 vertex
  pinches), gathering the rim into a neck by hand, and shaking a folded film open.

Gaps (text.md adaptations 1, 3): no stretch (the new bag is sized to pass over the rim, a real 24 in liner stretches);
no knot (no film self-friction or plasticity: "tied" = a gathered neck that stays, since nothing springs it open: easier
than real); no bending (the bag hangs limp). Builder options still to write: `lining` (the
initial full bag in the can, top folded over the rim) and `folded` (the new bag's packet); the fakes use approximate
maps of the open-box points onto those shapes. The trash (three rigid blocks, 1.25 kg) is a planned set, not built.

Cost: two 365-vertex bags, ~11 ms/step each at rest standalone (the lining), more with self-contacts and hands
(3-5x with a hand on cloth), plus the standing body (~15-20 ms/step): ~50-150 ms/step, a 90 s episode (45 000 steps)
~40 min to ~2 h of CPU per run.

## 4. Items no body can pass yet

All of them (pending_physics). Beyond the missing bags: the low (0.55-0.65 m) and lateral contacts of section 1 need
standing skills (a knee bend, a lateral lean) that do not exist yet; C1's lip hook at 0.64 m likewise.

## 5. taskcheck

`hgb taskcheck replace_trash_bag --starts`: run at authoring. Reach is skipped
(standing; section 1 lists the contacts).
