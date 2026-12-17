# pill_organizer (ADL-014): feasibility

2026-11-15. Status pending_physics (text.md adaptation 4; s.3 below). Scene: the a14_pill_organizer builder (via
a28_pill_organizer, which only logs the lid frames) and a14_cr_bottle at vial size with 12 tablet stand-ins.

## 1. Reach (source/reach.yaml; seated_reach via taskcheck)

The contacts are within 0.16 m of the midline at y 0.18-0.23 m, the region of drink_water's and liquid_medicine's class
A / B contacts (the bottle stands where liquid_medicine's bottle stands after its take-out, 9 cm further right). The
classes come from taskcheck's reach check. The shake pose holds the
bottle 4.5 cm above the organizer's top at x 0.0; no contact goes below the table top or behind y 0.23.

## 2. Mechanism rigs (dispense rig)

Validation only (kinematic vise on the bottle, wrenches standing in for a fingertip); none of it is in the task.

- **Rest (A):** every logged object drifts 0.0 mm over 2 s; the seven lids' pose-derived angles 0.0 deg, matching
  extra/organizer_lid<k>_q.
- **Lid (B, E):** set open to 100 deg, the lid stays at 100.0 deg after 1 s (hinge friction 0.004 N m holds it, as
  designed). A 0.01 N m closing torque on the lid for 1 s (about 0.5 N at the tab's 2 cm) shuts it to 0.01 deg, and the
  tablets that fell in stay inside (3 of 3 trials that put tablets in). A 0.3 N downward wrench at the lid's centre of
  mass from 100 deg opened it further (the lid leans past vertical): closing needs a push toward the front, as text.md
  step 4 says.
- **Cap (C):** liquid_medicine's push-and-turn rig drive (14 N push + 0.25 N m CCW on the shell, speed-capped) unscrews this
  vial-size cap in 0.86 s; no tablet leaves the bottle meanwhile.
- **Shake out (D):** the bottle carried kinematically (min-jerk, 2 s) to the +x side of compartment 3, then tilted about
  its mouth (the mouth moving to 3 cm over the compartment's rim by 100 deg of tilt) at RATE until the first tablet
  leaves the interior, then tilted back at BACK:

  | RATE / BACK (deg/s) | first exit at | tablets out | in compartment 3 | elsewhere |
  |---|---|---|---|---|
  | 30 / 90 | 102.5 deg | 2 | 2 | 0 |
  | 60 / 90 | 29.4 deg (the fast start sloshes them out) | 2 | 0 | 2 (table, floor) |
  | 15 / 180 | 125.6 deg | 3 | 1 | 2 (table, chair height) |
  | 20 / 180 | 110.7 deg | **1** | **1** | 0 |
  | 30 / 180 | 102.5 deg | 2 | 2 | 0 |

  Exactly one tablet out and in: 1 of 5 (Wilson 95 % 4-62 %). Several out at once is common with these frictionless
  spheres, which slide together; real tablets (friction 0.3-0.5 against each other and the bottle) come out more one by
  one, and people catch the extra on the palm and return it (the reading the pending physics blocks). The straight
  shake is the reading that works today.

## 3. Physics notes: the pending physics

- **Tablets.** Today: 12 particle-class spheres (particles.py bits contype 2 / conaffinity 3, priority 2, friction 0,
  solref 0.004 1), 0.35 g each (catalog pill_tablet's mass via v_p 3.5e-7 m3 x 1000 kg/m3), radius 4.5 mm. They collide
  with the bottle's shells, the organizer, the table and the hand, but cannot be held by friction. Planned: frictional
  rigid tablets (catalog pill_tablet capsules; friction 0.3-0.5, estimate) as a20_kibble's rigid pieces are built
  (logged in log["particles"], so the rubric reads them unchanged).
- **Why they cannot be rigid today:** under a 1 N fingertip pinch with the prop contact
  (solref 0.004, solimp d up to 0.99) a 0.35 g part penetrates r = F (1 - d) / d x tc^2 / m = 1 x 0.0101 x 1.6e-5 /
  3.5e-4 = 0.46 mm, above the 0.3 mm light-part budget (the steady estimate is optimistic for a held part). The
  planned fix is a smaller dt or an absolute contact stiffness for light parts, a physics-config change
  for the whole benchmark.
- **The bottle.** threaded_bottle's body collider is a solid prism; only particle-class bodies live inside its shells. A
  bottle variant with a hull-free interior (shell walls only) is needed for rigid tablets.
- **No snap on the lids:** they hold by hinge friction (adaptation 3).

## 4. Items no body has passed yet

All of them: no policy has run this task. The cap items (X1, X6, C1, C2) share liquid_medicine's mechanism, which no
body has passed there either. X4 (exactly one tablet) is the hardest: the rig's straight shake gave one tablet in 1 of
5 tilts.

## Tablet-friction evidence (2026-11-21; NOT an L1 claim)

Question (light-part contact): the straight-shake reading (text.md reading 2, s.2)
never puts a finger force on a tablet, so the light-part budget (0.46 mm at a 1 N pinch) does not bind on the
success path. Does giving the particle-class tablets FRICTION make "exactly one tablet" reliable?

Rig: the s.2 dispense rig unchanged (kinematic vise on the bottle, the D phase: tilt at RATE until the first tablet leaves
the interior, then back upright at BACK), with the 12 tablet spheres switched to condim 3 + friction MU at run time
(the rig patches particles.PARTICLE_DEFAULTS; no library edit).
Counts: out = left the bottle, comp3 = at rest in Wednesday's compartment
(the X4 reading), after the 0.01 N m lid close.

| MU | BACK deg/s | RATE deg/s -> (out, comp3) | comp3 == 1 | out == 1 and comp3 == 1 |
|---|---|---|---|---|
| 0 (task today) | 90 / 180 | 30:90 (2,2), 60:90 (2,0), 15:180 (3,1), 20:180 (1,1), 30:180 (2,2) | 2 / 5 | 1 / 5 |
| 0 | 360 / 720 | 10 (2,2), 15 (2,0), 20 (1,1), 25 (1,0), 15:720 (11,2) | 1 / 5 | 1 / 5 |
| 0.3 | 90 / 180 | 30:90 (6,0), 60:90 (2,2), 15 (3,3), 20 (1,0), 30 (6,1) | 1 / 5 | 0 / 5 |
| 0.3 | 360 | 15 (2,1), 20 (1,0), 25 (7,2) | 1 / 3 | 0 / 3 |
| 0.4 | 90 / 180 | 30:90 (5,5), 60:90 (2,2), 15 (1,1), 20 (2,2), 30 (4,3) | 1 / 5 | 1 / 5 |
| **0.4** | **360** | 10 (1,0), 12 (3,2), 15 (1,1), 18 (1,1), 20 (1,1), 22 (3,1), 25 (1,1), 30 (3,1) | **6 / 8** | **4 / 8** |
| 0.4 | 720 | 15 (2,1) | 1 / 1 | 0 / 1 |

Reading:
- Friction alone does not help (MU 0.3 / 0.4 at the old 90-180 deg/s tilt-back: the frictional tablets hold until
  121-134 deg and then avalanche). Friction PLUS a quick tilt-back the moment the first tablet leaves (360 deg/s, a
  wrist flick) gives exactly one tablet in the compartment in 6 of 8 tilt rates, against 1-2 of 5 for the frictionless
  spheres under any tilt-back. The 10 deg/s miss put the tablet on the open lid (lid 120 deg).
- The surplus tablets (out 3, comp3 1) land on the organizer top / table: X4 still passes (it reads compartment 3 only).
- MU 0.4 is an estimate (the planned 0.3-0.5); I found no measured tablet-on-HDPE value (a web-search summary
  gave die-wall friction <= 0.22 for lubricated tablet powders on steel, attributed to Chem Pharm Bull 30(2):684; I did
  not read the paper, and it is no source for coated tablets on plastic). The mu 0.3 runs are worse, so the result is sensitive to MU: a cited value is needed before use.
- Not done: the hand rigs (cap push-turn by contact, the shake by a hand, lid open / close by a fingertip). The cap
  shares liquid_medicine's mechanism (reference/liquid_medicine/pushturn.py presses + turns it with the body).
- Library: the threaded bottle has `particle_friction` but no condim switch (condim 1 ignores friction), so this needs a
  new opt-in `particle_condim` in hoigenbench/sim/objects/bottle.py (default 1 = bit-identical; drink_water uses the
  builder, so taskcheck --core + refcheck after the edit).

## Rig (2026-11-21): every success-gating interaction by contact or by the tablets' own physics

Scene v2: the tablets are frictional particle-class spheres, `particle_friction: 0.4, particle_condim: 3`
(bottle.py opt-in; the value and its sources are in task.yaml). The rubric is
unchanged.

### Cap: push-and-turn off, lift away, back on, push-and-turn until seated (cap rig; runs cap3, cap4, capv1-6)
Stand-in hands (rig kit; skin contact, mu 1; nothing welded):
- holder: two vertical pads pinch the bottle body, 12 N each;
- cap hand: a palm disc (r 14 mm) on the shell's top plus two finger pads on the shell's side, on an x/y/z carrier with
  a yaw hinge:
  - the z servo is capped at `press`, which is the push;
  - the yaw servo is capped at 0.3-0.35 N m;
  - the cap only turns through pad friction.

The ThreadHook is stepped as physics_step does it (before_step and after_step).

Each stroke:
- press;
- close the finger pads;
- turn by `stroke`;
- relax the twist by 6 deg while still pressed;
- open the pads, lift 4 mm, turn back in the air.

The relax step is needed. Without it, a 1 deg follow-through on release lands the shell's lugs on top of the inner
lugs (push 1.06 mm instead of 2.5), and each later stroke loses 60 deg (cap2 log).

| run | press N | pinch N | stroke deg | off: strokes | lifted off | on: strokes | seated (rubric seated_mask numbers) |
|---|---|---|---|---|---|---|---|
| cap4 (nominal) | 14 | 6 | 75 | 6 | yes (cap 117 mm vs h_free 92.5) | 6 | yes, z 88.99 vs h_seat 89.00, thread 0.0 deg |
| capv1 | 12 | 5 | 60 | 8 | yes | 8 | yes |
| capv2 | 14 | 6 | 90 | 5 | yes | 5 | yes |
| capv3 | 16 | 4 (tau 0.3) | 75 | 6 | yes | 6 | yes |
| capv4 (holder 3 mm off) | 14 | 6 | 75 | 6 | yes | 6 | yes (bottle slid 2.6 mm as the holder closed) |
| capv5 | 12 | 6 | 75 | 6 | yes | 6 | yes |
| capv6 | 14 | 8 | 100 | 5 | yes | 5 | yes |

- The shell's push peaks at 2.54-2.56 mm, the full travel (lugs engage from 1.0 mm). The bottle stays upright (tilt
  0.0 deg).
- Re-catch: the free cap, lowered onto the neck and pressed, catches on the first CW stroke.

### Lid 3: opened by a fingertip under the tab, closed by the fingertip on its outer face (lid rig; runs lid1, lidv1-6)
The fingertip is a skin cylinder, r 2.5 mm, on an x/y/z carrier capped at 2-4 N.
- Open: it goes under the tab's 3 mm overhang, lifts, and follows the underside to `qend`. The lid stays open by hinge
  friction.
- Close: it goes behind the lid near the top edge, follows the outer face down to flat, presses lightly and lifts away.

| run | open: max / held deg | end deg | closed (<= 5) | max finger-lid N | organizer moved mm |
|---|---|---|---|---|---|
| lid1 (nominal) | 101.2 / 101.2 | -0.01 | yes | 1.05 | 0.03 |
| lidv1 dx +3 mm | 101.2 / 101.2 | -0.01 | yes | 1.05 | 0.02 |
| lidv2 dx -3 mm | 101.2 / 101.2 | -0.02 | yes | 1.05 | 0.02 |
| lidv3 dy -1 mm, cap 2 N | 99.8 / 99.8 | -0.01 | yes | 1.16 | 0.03 |
| lidv4 qend 90, 1.0 s arc | 91.2 / 91.2 | -0.01 | yes | 0.97 | 0.02 |
| lidv5 qend 115 | 116.2 / 116.2 | -0.01 | yes | 1.95 | 0.05 |
| lidv6 dx 2, dy 1, cap 4 N | 102.5 / 102.5 | -0.01 | yes | 0.78 | 0.60 |

The other six lids stay at 0.0 deg in every run.

### Shake out exactly one tablet (shake rig; runs s10_*, s11_*; also s1-s9, which led to the strategy)
- The rig is the same validation stand-in as s.2's: a kinematic vise carries the bottle. The bottle plus tablets weigh
  24 g, and holding one in a hand is shown in drink_water and liquid_medicine.
- The cap is unscrewed by the push-and-turn drive, then set aside. The lid is opened to 100 deg by a rig set.
- Path:
  - lift straight up, then go across to 4 cm over the organizer, in front of compartment 3;
  - tilt toward the OPEN lid (+y). The mouth moves across in the first 60 deg of tilt, then descends to `mouth` mm over
    the organizer's top, `my` mm in front of the compartment centre;
  - at `th` deg, shake along the bottle's axis (amplitude `amp`, `f` Hz) while the tilt creeps at `creep` deg/s;
  - at the first tablet past the mouth plane, flick back upright at `back` deg/s;
  - then push the lid shut.
- Read: tablets in compartment 3 after the lid is shut (the X4 reading). A contact monitor reads bottle-organizer
  contacts, and the organizer's drift is logged.

| mu | variants (th, creep, amp, f, mouth, my, mx, back) | comp3 == 1 | out == 1 |
|---|---|---|---|
| 0.4 (task) | 10: th 90-100, creep 2-4, amp 3-5 mm, f 3.5-4.5 Hz, mouth 25-30 mm, my -4..-8, mx -3..+3 (aim error), back 240-360 | **8 / 10** | 7 / 10 |
| 0.3 | 5 | 5 / 5 | 4 / 5 |
| 0.5 | 5 | 5 / 5 | 5 / 5 |

- At mu 0.4 both misses had 2 in the compartment, not 0. Both were th 100 runs whose first exit came late (123-125 deg,
  at the bed's avalanche). With th 90-98: 6 / 6.
- Every run had 0 bottle-organizer contacts, the organizer moved 0.0 mm, and the lid ended at 0.01 deg.
- Path of the tablet (trace): it leaves at 0.5-0.9 m/s, hits the open lid, and comes to rest on the compartment floor
  (z 6.5 mm). It enters under 1.0 m/s, so C6 gives full credit.
- Surplus tablets (out 2-3) land on the table, not in other compartments.
- Why a shake-feed, not a slow tilt:
  - the frictional bed holds at the shoulder until about 120-137 deg, then avalanches (2-6 out; the tablet-friction table, s2, s5);
  - a gentle axial shake below that angle feeds tablets into the neck one at a time;
  - in s6-s11, 55 of the 72 shake-triggered exits put exactly one tablet out (76 %).
- Why toward the lid, not along the organizer (-x, the s.2 direction): a single tablet leaving the neck at 0.5-0.9 m/s
  flies 40-70 mm. It overshoots the 24 mm compartment, rolls along the closed lids and leaves the table: s9, 0 of 12
  once the bottle no longer touched the organizer.
- **The s.2 rig's fault:** the kinematic bottle clipped the organizer and shoved it 23-33 mm, on the diagonal carry and on
  the tilt path (s7 contact monitor). Treat the landing columns of s.2 and of the tablet-friction table with care. The counts out of
  the bottle stand.

### What is not shown
- No body runs (L1 is a rig claim).
- The shake rig carries the bottle kinematically. Cap and lid are by contact.
- X6 (recap) and X5 (lid closed) are rigged above. They are not success items.
- An extra tablet cannot be put back by hand: pinch light-part limit, rolling spheres.

### Scene, checks
- task.yaml v2 (bottle params, header); text.md adaptation 4 rewritten.
- `hgb taskcheck pill_organizer --write-rest --starts`: run.
