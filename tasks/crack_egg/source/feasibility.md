# crack_egg: feasibility (2026-11-15; pending_physics)

## 1. Reach (source/reach.yaml; taskcheck)

| contact | side | kind | class |
|---|---|---|---|
| open_lid | L | pinch | A |
| take_egg | R | pinch | B |
| tap_grip | R | pinch | A |
| split_R | R | pinch | A |
| split_L | L | pinch | B |
| aside_R | R | pinch | A |
| aside_L | L | pinch | A |
| close_lid | L | press | A |

All class A / B (reach.classify, 2026-11-15 ~22:15; re-run by taskcheck).

## 2. Why pending_physics (the gap)

The ADL's core is a fracture: the shell cracks on the rim and the thumbs pull it apart so the contents pour out.
MuJoCo 4.0.1 has no fracture; emulated breaking with welds or hooks is not allowed. An earlier design
(fidelity M-) proposed two halves on a membrane hinge held by an M1 latch that "weakens" after an
impact above a sourced force. That latch is triggered by the contact force on the shell, not by the load its own
joint carries (condition 2 of the M1 / M2 reuse rule, 2026-11-14), and it would emulate the
crack itself; cracking an egg is a fracture the M1 / M2 laws cannot honestly cover, so it was not used.
Today: the carton (catalog egg_carton, 300 x 104 x 70 mm, 0.72 kg) is one closed rigid body with the eggs inside; there
is no egg object and the lid does not open.

Planned physics (what the rubric expects, task.yaml pending_objects):
- the carton on a fold hinge (a passive revolute with friction: a builder, no new physics), logged as the object
  `carton` (the tray) and extra/carton_lid_q (rad, 0 = closed);
- a large egg (catalog egg_large, 57 x 43 mm, 57 g) in the front-right cell whose shell fractures on an impact above
  its sourced strength into halves egg_a / egg_b (+ fragments egg_f<k>), logged as objects (their frames coincide
  until the split), the ~51 g contents as log particles.
The rubric reads only these, the bowl's frame and contacts, so it runs on that scene unchanged.

## 3. Light-part check

A planned shell half is ~3 g (estimate); light-part analysis: OK at d >= 0.999 if the modelled wall is >= 1 mm (a real
0.4 mm wall fails the 30 % rule at ~35 N). The whole egg (57 g) is above the ~25 g light-object limit, so C3 uses the
grip / load ratio band.

## 4. Sources

Egg 57 g / 57 x 43 mm and the bowl (YCB 159 mm, 147 g): the catalog. No sourced tap speed, split height or shell
breaking force was used: C1 / C2 / C5 bands are chosen (rubric.md s.5). The 80 % contents threshold is chosen (some
white stays in the shell).

## 5. Items nobody has passed yet

All (no policy, and no egg exists on today's scene).

## Rig, first pass (2026-11-21; NOT ready for L1)

Design (hoigenbench/sim/objects/e6_egg.py, new; no shared file edited): `e6_egg_carton` = tray (free, logged `carton`)
+ lid on a fold hinge (frictionloss 0.02 N m, range 0-150 deg, HingeHook -> extra/carton_lid_q, 12 mm front tab) + 11
rigid eggs + the crackable egg in the front-right cell; `e6_egg_bowl` = e6_bowl + the catalog dims the rubric reads.
The egg: two hollow tile halves egg_a (free root) / egg_b on a membrane hinge at the top of the equator (frictionloss
0.004 N m, 0-170 deg; "egg halves stay hinged"), frames coincident at the egg centre; the crack = fragment egg_f1 (A's
three bottom equator tiles) on its own hinge with _a5_breakaway's M1 law used as is (peak = F_CRACK 20 N x 4.9 mm;
F_CRACK inside the sourced concentrated-load band 14.6-26.3 N: Koprivica et al. 2021 doi 10.5937/jpea25-32280 [V] and
the puncture values it cites; plate compression 32-57 N, Benavides-Reyes 2021 [V]). The lock: an internal arm on the
fragment ends in a tooth in front of a lug on egg_b; parting intact halves loads the fragment OUTWARD (into its limit),
so no pull opens an intact egg; only an inward push on the fragment beyond the peak (rim tap) lifts the tooth.
Contents: 60 frictionless white spheres r 3 mm + a yolk sphere r 12 mm (lumped), settled and cached.
Evidence so far: builds and compiles with the bowl (411 geoms, 13 ms/step); 1 s null in the carton: egg still, no crack,
lid shut. Lock diagnostic (a known torque on egg_b's hinge, diagnostic only): holds 0.2 N m (split 0.017 rad), crack
hinge unmoved. Open: the authoring rig (law / hold / pull / tap / press / split, contact-only
pads + capped PD on egg_a) runs, but `law` is not valid yet (the up-pushing pad slips on the PD-held egg and knocks
egg_b open at ~2-5 N); tap / hold / pull / split not run. task.yaml NOT switched yet.

## Rig, second pass (2026-11-21; still NOT ready for L1)

Rig rewritten. Contact only on
egg_b / egg_f1 / lid / contents (mech_force_max 0 in every run). Stand-ins: capped PD on egg_a (now applied at the egg
frame's origin, not egg_a's CoM, which sits 12 mm toward A's tip and tilted the egg 5-11 deg under any push; wn 150 /
350, a one-shot level trim), skin pads A / B / D, pad C (0.15 kg [E: a wrist flick's effective hand mass, Dempster hand
0.45 kg / 3]) on top of the egg as the fingers behind it, a 2 mm probe P (the source's puncture test).
Egg change (hoigenbench/sim/objects/e6_egg.py): the tooth / lug lock overlapped
only 0.6 mm; a 0.5 m/s tap pressed the lug past it (the box contact then resolved along z) and an INTACT egg opened
47 deg. Now 1.55 mm overlap, 0.5 mm play (the tooth swings ~0.4 mm toward the lug while it lifts: no jam); release at
a fragment turn >= ~0.15 rad (0.73 mm at the tap point). Contents re-settled (cache key v2).

| test | result |
|---|---|
| law10 / law15 / law25 (probe up at x -2.5 mm, anvil on top) | 10 N: crack_x 0.022 rad, 15 N: 0.034 (< 0.04 peak), no crack; 25 N cap: cracks when the probe force reaches 17.7 N (sourced band 14.6-26.3 N). Run before the lock change (the law is unchanged by it): re-run to be clean |
| hold3 / hold10 (pinch across the split 2 s; finger under the fragment vs anvil 2 s) | no crack, split <= 1.37 deg; the finger puts 2.8 / 5.4 N on the fragment (the rest on B's edge), crack_x <= 0.012 |
| pull5 (new lock) / pull10 (old lock) (A pinched by C/D 10 N, B pinched at F, pulled 10 mm + swung 40 deg) | intact egg stays shut: split max 1.3 / 0.88 deg, crack_x <= 0.0003, the pads slip |
| tap03_ft8, tap05_ft2, tap05_ft8, tap08_ft2, tap08_ft8 (C on top, aim egg x -3.5 mm) | 0.3 m/s: peak 6.4 N, no crack; 0.5 m/s: 12.0 N, no crack; 0.8 m/s: 29.1 N, CRACK (B opens 13-22 deg on the impact). Only the C1 full-credit limit speed cracks it: the sim's softest-allowed contact (timeconst 4 ms = 2 dt) and loose contents spread the impulse. F_CRACK not lowered |
| press10 / press25 | NOT achieved: the bowl's rim is a 35-deg tilted box; its top-face normal pushes the egg outward and the stand-in slides off at ~2 N (identical 10 / 25 N runs). An end-stop pad D version missed the rim (not debugged) |
| split08 (tap 0.8 m/s, B pinched at x +12 mm, FS 12 N, A turned 75 deg) | contents 57 / 61 = 93.4 % in the bowl by the rubric's reading (yolk in), BUT B reaches only 70.5 deg (sep 24.8 mm < SPLIT_D 30 mm: E5 would not fire); OPEN 200 target gave 59.5 deg (pads lose B) |
| seq | written, never run |

Open: B's opening to >= ~90 deg by contact (pad grip on B, or a thumb pad pushing B's rim from inside the crack);
press; seq; task.yaml switch + taskcheck.

## Rig, final (build, rig, split + sequence; 2026-11-21)

Supersedes the two sections above (kept as history). Scene switched: task.yaml v2 uses `e6_egg_carton` +
`e6_egg_bowl` (pending_objects dropped; status left for review); text.md adaptation 2 rewritten for the built egg. No rubric
change needed (the split's 3 cm is reached at ~106 deg, a normal opening; see gap 1 for the tap speed).
The rig (task physics: dt 2 ms, CG 300, noslip 10; no body). Only contact acts on egg_b, egg_f1, the lid and the contents: `mech_force_max` = 0 in
every run (the max |xfrc_applied| on those bodies and |qfrc_applied| on their dofs). Stand-ins: a capped PD wrench on
egg_a (the grasp stand-in, cap 15 N / 0.3 N m, peak used 3.95 N); force-capped skin pads A / B / C / D on slide servos;
the 2 mm probe P; NEW thumb pad T (skin capsule r 7 mm, 22 mm wide, cap 6 N). Results:

| run | result |
|---|---|
| law10 / law15 / law25 (re-run on the current egg, after the lock fix) | 10 N: crack_x 0.019 rad, 15 N: 0.030 (peak 0.04): no crack; 25 N cap: cracks at a probe force of 19.9 N (sourced band 14.6-26.3 N) |
| hold10 / pull10 (re-run) | no crack; intact egg shut (split max 1.37 / 1.44 deg; fragment 5.4 N under the finger) |
| tap05 (re-run) / seq3 tap | 0.5 m/s: rim 12.0 N, no crack; 0.8 m/s: rim 21.6 N, cracks (fragment 14.6 N when the crack ran), B opens 19 deg |
| thumb_intact (0.3 m/s tap, no crack, then the same thumb sweep) | B stays at 0.8 deg, halves 0.3 mm apart, 0 contents out: the thumb cannot open an intact egg |
| splitT3 / splitT4 (split only, T at 22 / 28 mm from the hinge) | B 98.5 / 105.9 deg, halves' frames 32.6 / 34.3 mm apart, contents 57 / 61 = 93.4 % in the bowl, yolk in |
| **seq3 (the whole task, 37 s)** | lid opened to 116.9 deg by pad A under the tab (E2 >= 60); egg drawn 90 mm up out of its cell (E3); tap 0.8 m/s cracks it (E4); thumb split over the bowl: B 105.8 deg, frames 34.3 mm apart (E5 >= 30 mm) at 58.8 mm over the rim (C2 full <= 10 cm); contents 53 / 61 = 86.9 % in the bowl by the rubric's reading, yolk in (E6 >= 80 %); T leaves B's cup, the shell is carried 0.25 m aside, set down and released: both halves still and outside the bowl (E7), no shell piece in the bowl (X6); pad A comes down behind the open lid and pushes its outer face shut: -0.16 deg, released (E8 <= 10 deg). Carton moved 0.1 mm, bowl 2.5 mm (C5 full <= 1 cm). Pad-shell penetration <= 1.0 mm. Deterministic (seq2 = seq3) |

The split manner (SPLITM=thumb, OPEN1=0): no side pinch. The thumb pad goes into the crack along the wedge's bisector
(it pushes B from 19 to ~32 deg on entry) to 28 mm from the membrane hinge, then sweeps about the hinge (40 deg/s to
160 deg), pushing half B open from inside its cup; the PD hand then turns egg_a 75 deg, opening down, while T holds B.
T needs ~0.3 N (4.8 mN m about the hinge: the membrane's 4 mN m frictionloss + B's weight). Why the second pass's side pinch stopped
at 60-70 deg (B-hinge torque log, DIAG=1): pad A's approach path hit B and shut it (21.7 -> 3 deg) before the pinch,
and slide-only pads cannot turn with B, so their contact patches' torsional friction resists B's rotation.

taskcheck `hgb taskcheck crack_egg --write-rest --starts` (14:09): READY. The audit is OK, with hook:allowed 3: lid
HingeHook, egg_split HingeHook, egg BreakawayHook. The new joints (carton_lid_hinge, egg_b_hinge, egg_f1_hinge) are
object-internal. 5 objects rest still for 3 s; rest_log rewritten; null run 0; synthetic success 100; 19 / 19 exploit
fakes; 16 / 16 starts build, audit clean, rest still; reach: take_egg B, the other 7 A; 23 rubric tests pass.

Honest gaps:
1. Tap speed: the sim egg cracks at 0.8 m/s, not at 0.5 m/s (12 N), with a 0.15 kg hand pad. The softest stable
   contact (timeconst 4 ms = 2 dt) and the loose contents spread the impulse. 0.8 m/s is C1's full-credit limit: full
   credit is reachable, with no margin. F_CRACK was not lowered. With the real body, the arm behind the grip may give
   more force at a given speed. That shows at L3. No sourced tap speed exists for a rubric change.
2. Slow press on the rim: not shown (the stand-in slides on the 35-deg tilted rim box). The law run shows the threshold,
   and the rubric's E4 speed gate (and its pressed_not_tapped fake) handles a press.
3. Stand-ins: the egg grasp is a PD wrench (accepted). The thumb is a pad on slide joints (no rotation), so its path is
   a sweep about the hinge. A body plan for L3 needs one hand holding egg_a and the other hand's thumb pushing into the
   crack and swinging B open about 100 deg (forearm rotation), as here.
