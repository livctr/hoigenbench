# open_sliding_door: feasibility (DRAFT)

## 1. Reach (CHOICE 7: the standing IK reach check on the new stance and on every perturbed start)

Tool: hoigenbench/validation/standing_tasks.py ReachChecker (legs fixed, root = the settled pelvis; class A = arm
only reached, B = with the trunk inside the checker's trunk box, D = neither; tolerance 5 mm / 5 deg, no keep-out penetration).
Targets: the vertical pull handle as a wrap of the 12.5 mm bar (base z 0.88 m, h 0.10) at 0 cm (closed)
and 60 cm open; the latch tab (-0.889, -0.057, 1.12) as the checker's palm-down lever goal (left hand) and as a right-hand wrap
goal with the palm at the tab (both stricter than the fingertip flick the latch needs).

**The original stance, heels (-0.713, -0.393)**: the
closed handle is D for the right hand (63-71 mm short), the latch D for it under the lever goal; 30-70 cm open are A.
Moving the heels left alone does not help (x -0.793 / -0.833: closed handle still D, 31-52 mm): the handle is too
close to the chest for a crossing reach. Stepping back does (y -0.46: closed handle A).

**New stance, heels (-0.793, -0.46)** (task.yaml), yaw of the perturbed starts about the closed handle (perturbation.yaml
`yaw_pivot_local`; about the unit's centre the 5 deg yaw moved the handle up to 7.5 cm and the closed handle was D on 5
of 17 starts: reach_starts_feet-0.793_-0.46_origin_pivot.json):

| contact | hand | official + 16 starts (reach_starts_feet-0.793_-0.46_handle_pivot.json) |
|---|---|---|
| pull handle, closed | R | 16 A, 1 B (s8) |
| pull handle, 60 cm open | R | 15 A, 2 B (s5, h4) |
| latch tab (lever goal) | L | 16 A, 1 D (h5: 5.3 mm arm / 3.3 mm trunk, misses the tolerance) |
| latch tab (wrap goal, palm at the tab) | R | 5 A, 9 B, 3 D (s6, h1, h7: 23-31 mm) (reach_starts_latch_R_wrap.json) |

Hence CHOICE 7 (text + rubric): either hand flips the latch (C1 full for one hand, either); the right hand slides the
door. The COM shift of every A / B posture is <= 23 mm with >= 74 mm of forward margin left (the stance monitor). Not
modelled by the checker: the door leaf and frame as keep-outs, an ankle lean. Force: the 20-28 N roll is inside the stance's
sideways limit (20-25 N held 3 s both ways, 30 N 0.5 s); a 2 s slide needs ~63 N peak, so a body must slide it slowly
(>= 3-4 s) to stay inside it. --starts 16/16 on the new stance.

## 2. Mechanism rig (standalone)

- Locked (latch at 0 deg): a 150 N pull moves the panel 4 mm (play); also at 5 / 10 / 15 deg it holds 30 N.
- Release: from 20 deg it slides (geometric release 19.6 deg); a first version released at 5 deg because the
  tooth cammed the lever open under the pull (8 mm overlap); the tooth now overlaps the keeper by 13 mm.
- Slide: unlocked, a pull ramping at 20 N/s starts the panel at ~28 N (20 N Coulomb + ramp lag), 60 N carries it 0.53 m
  in 3 s. The tab stays where it is put (45 deg held).
- A first pocket was too short: a tab flipped to 60 deg drove the hook into the jamb (fixed: pocket to z - 65 mm).

## 3. Physics notes and risks

- **Sideways force vs the stance** (measured): 30 N held toward the right (the opening direction here), 30 N
  toward the left lost after 3 s, 60 N lost either way. The door needs ~20-30 N: at the edge of what the stance holds.
- Rolling resistance is an estimate (a clean door); spec-sheet maxima are 4x higher.

## 4. Items no body has passed yet

All. Most at risk: the slide's sideways force with the stance kept (M2, X2), the arm's sweep at the reach edge.

## 5. Re-check: the 57 mm bar and either hand sliding (rubric CHOICE 8, 2026-11-16)

Tool: plan-time IK on the policy's private model (`ctx.kin.solve`; keep-outs with the frame as its own geoms; trunk =
the checker's trunk box), with the real hand postures and orientations of a plan's probes, plus FK clearances of the hand's
collision geoms to the glass face, the left jamb / wall face and the bar. A pose counts when the IK is within 5 mm /
5 deg, keep-outs <= 2 mm, the hand >= 0 mm in front of the glass and the jamb / wall, and the bar overlap <= 4 mm for
a push (<= 30 mm for a grasp shape, which closes past contact). Class A = arm only, B = with the trunk box, D =
neither.

| route (hand pose) | closed bar (q 0): official / 16 starts | further along the slide |
|---|---|---|
| R wrap round the bar (the hand layer's wrap for a 12 mm bar, tilted 20-40 deg) | A (glass +10 mm) / 16 A | q 0.3: A / 13 A, 3 D; q 0.6: A / 12 A, 4 D (h2, h7, h8, s8: 21-63 mm or no clear pose) |
| R hook (a plan's hook, fingers behind the bar) | A (glass +22 mm) | official A at q 0.1 / 0.3 / 0.5 / 0.6 (glass +38-47 mm) |
| R backhand push (back of a loose fist on the bar's left side) | B / 12 B, 4 D (h1, h5, s6, s7) | q 0.06: B / 8 A, 6 B, 2 D; q 0.1-0.6 official A; q 0.6: 7 A, 8 B, 1 D |
| R palm-down edge push | D (official, bar overlap <= 4 mm) | A at 0.2, B at 0.35, D at 0.5-0.6: not a route |
| L palm on the bar's left side (fingers forward, knuckles 3-6 cm in front of the bar axis) | A / 16 A | q 0.05: A / 12 A, 1 B, 3 D (h5, h6, s7); D from q 0.1 |
| L wrap round the bar | A / 16 A | q 0.1: A / 16 A; q 0.2: A / 12 A, 1 B, 3 D (h7, h8, s8); q 0.3 D |

- **The builder's 35 mm bar, same check** (official, h2, h7, h8, s8): the right wrap is D at every q. No pose keeps
  the fingers out of the glass, as a plan found. The 57 mm bar is the change that makes the text's grasp reachable.
- **The closed bar is reached on 17/17 starts** by the right wrap, the left wrap and the left palm, so the slide can
  start with either hand. The right backhand is a fallback (B, 4 D).
- **Not checked: the approach paths.** The left palm's straight approach from 12 cm in front is out of reach (18-74 mm
  short). It has to come from the left or from above, from the latch. A contact guard for reaches near the frame
  is still a planning gap.
- **The far end of the slide on the most negatively yawed starts** (h7, h8, s8, -3.8 to -4.8 deg; h2 at 0.6 m): the
  right wrap fails these filters past ~0.3 m, and with the 35 mm bar it fails too. The standing IK check (section 1, without the
  glass and jamb filters) had 60 cm at 15 A + 2 B. A slide that lets go at ~0.45-0.5 m and lets the panel roll (a
  coast) avoids it.
- **Physics:** no episode has run on the new bar. Force and stance are as in section 3.
