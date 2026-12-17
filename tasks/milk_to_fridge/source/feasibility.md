# milk_to_fridge: feasibility (DRAFT)

## 1. Reach (the standing IK reach check, replacing the earlier sphere screen)

Tool and limits as produce_to_crisper feasibility.md 1 (also run along the handle arc).

At the original stance (heels (0.20, -0.28)) the handle bar (0.19 m in front of the ankles) and the carton in the tote
at (0.15, 0.14) were D. **New layout: heels (0.20, -0.36), tote (0.20, 0.13), carton (0.28, 0.12).**

| contact (right hand) | class |
|---|---|
| door handle, wrist 7 cm in front of the bar, door 0 / 10 / 20 / 30 deg | A / A / A / B (D from 40 deg) |
| carton in the tote at (0.28, 0.10), wrap 10 cm up / lifted 22 cm | A / A ((0.15, 0.14) D / D; (0.22, 0.12) A / D) |
| carton into the lowest door bin, door 25 / 30 deg, free-edge quarter and middle | A / A |
| same, door 40 deg | B (free-edge quarter) / A (middle) |

Reading: E1 (25 deg) is inside the handle's A-B arc; the carton is grasped near its top inside the tote (the tote's walls
reach the carton's shoulder: a grasp at 10 cm up is inside the tote) and set into the bin's free-edge half.
Checked at the official spots only. Not modelled: the refrigerator cabinet / door leaf as keep-outs.

## 2. Mechanism rig (standalone refrigerator)

- Door: a pull on the handle ramping at 40 N/s opens it at **48 N** (the gasket model's static 40 N + friction +
  ramp lag), then it coasts. Released at 5 / 10 deg it closes itself; at 15 / 25 / 45 / 90 deg it stays (the cam
  hinge's friction 1.0 N m beats the self-close cam beyond ~13 deg).
- Crisper: blocked by the door's bins when the door is closed (2 cm of travel); opens fully at 6.4 N with the door at
  45 or 90 deg.
- Builder fixes found by the rig (before any rubric number): the bins first overlapped the cabinet's side wall by
  1 mm (the door sprang open at 2 deg) and their free end swung into the opposite wall on opening (geometry: the bins
  now stop 75 mm short of the free edge).
- Scene (hgb taskcheck): builds, audit clean (3 mechanism hooks allowed), objects still 3 s, the real null run 0.

## 2b. Status pending_physics

Measured on the standing body with force pulses at a 1.0 m grip: a 48 N pull for
0.2 s is lost (step back after the release, also with a 20 mm lean back); 48 N for 0.5 s lost; 40 N for 0.5 s and 30 N
for 1.0 s with a lean back lost at the release. The gasket's breakaway with its sudden release is outside the standing
envelope today; the gap is the balance controller's missing feed-forward (anticipatory postural adjustment), not the
task. The gasket stays at its sourced value.

## 3. Physics notes and risks

- **Gasket force vs the standing body's pull.** Measured: a sustained fore-aft hand force of 20 N held without a
  lean, ~25-30 N with a lean back, 40 N lost (no anticipatory term in the balance controller). The door needs ~40-48 N
  for a brief breakaway (the gasket force collapses within a few mm). A short peak may pass; a slow pull at 40 N will
  likely trip the stance. The sourced range (patents: 40-70 N) is kept; if no plan passes, this is a body gap
  (anticipatory postural adjustment), not a reason to weaken the gasket.
- The carton is 1.99 kg: preset v3's arm is 2.3-13x stiffer than people's (roadmap section 6, "heavy holds too easy").
- The door's bins are rigid open boxes; real bins flex.

## 4. Items no body has passed yet

All: no standing policy exists. Most at risk: the door breakaway with the stance kept (E1, M2), carrying a 2 kg carton
one-handed to the bin at class B (E4), and the push to close (E6) with the carton riding in the bin.

## Rig, 2026-11-21: every success-gating interaction rigged, no glue

**Scene changes (task.yaml version 2, `hgb taskcheck milk_to_fridge --write-rest --starts` READY):**
(1) `balance: v2` declared (required of every standing
task since 2026-11-14); (2) the door bins re-spaced, `bin_floors` 0.90 / 1.30 / 1.52 m (builder default 0.90 / 1.18 / 1.44, bin0
unchanged). **Why (2):** with the default the gap from bin0's lip top (0.98 m) to bin1's underside (1.174 m) is 0.194 m,
less than the 0.25 m carton, and bin0 is only 0.104 m deep for the 0.095 m carton (no room to tip it in): no upright
carton can enter bin0 at all. Rig proof: run m_ref_oldbins (same program, old bins: the
carton's top meets bin1, it falls to the floor). The new pitch is derived (carton 0.25 + lip 0.08 + ~3 cm above and
below = 0.39 -> 0.40 m); real doors' lowest bin is the gallon bin with the most headroom and bin heights are adjustable.
The rubric reads the bins from the builder's constants, so no rubric change.

**Rig** (`milk`): the task's own builders and params (counter 0.91, refrigerator
with its gasket / cam / friction hooks, tote, carton), the task's physics (dt 2 ms, noslip 10), no body, no xfrc on any
task object. Rig-only hands: H = one skin pad (r 8 mm) on force-capped x/y/z servos (70 N); G = two skin pads
(friction 0.7, squeeze 25 N each; grip / load 2.6) on x/y/z/yaw servos. Checks mirror the rubric's events.

| run | E1 door >= 25 | E2 grasp | E3 out of tote | E4 in bin0 | E5 released | E6 closed | end |
|---|---|---|---|---|---|---|---|
| m_ref (bx -0.45) | 3.54 s (pull 63.6 N at 2 deg) | 10.07 | 10.33 | 18.02 | 18.22 | 24.22 | bin0, tilt 0.0, door 0.0 deg |
| m_ref_mu5 (friction 0.5, 30 N) | yes | yes | yes | yes | yes | yes | bin0, tilt 7.1 |
| m_task / m_t_bx42 / m_final(_mu5) | all six | | | | | | bin0, tilt 0-7.2 |
| m_ref_oldbins (default bins) | yes | yes | yes | **no** | no | (closes empty) | carton on the floor |

Program: hook behind the handle bar, pull along the arc to 30 deg (breakaway 63.6 N servo force at 2 deg; the section 2 rig
48 N), slide off; the door stays at 29.5 deg (hinge friction). G grasps the carton in the tote 11 cm up, lifts its base
over the rim, carries it beside bin0's open side, slides it in with the base 2 cm over the lip (the carton's yaw and
path follow the door's measured angle: 4.5 mm clearance per side), lowers it 1 cm above the floor, opens, withdraws.
H then closes the door by the outer face 2 cm from the free edge (stand-in for fingers round the edge); the cam and
gasket pull it shut. Carton never touches the floor, tote never tilts, max carton tilt after release 3.7-7.2 deg,
carton contacts other than the hand during the carry 0.29 s (the door / bin on entry).

**Reach (standing ReachChecker, heels (0.20, -0.36), right hand):** the carton beside bin0 / over bin0 with the base 2 cm over the lip / set in bin0
at door-frame x -0.45 (bin0's free-edge half): **A / A / A at 25 and 30 deg** (at x -0.55 the over-the-lip pose is D by
12 mm; at -0.60 all D; -0.40 to -0.50 all A). Closing grip at the free edge: A from 50 deg down to 10 deg. The section 1 table
above covers the handle (A at 0-20 deg, B at 30) and the tote.

**Balance (body):** the fridge study (standing body v2): at
this stance with v2, the body pulls this door open (gasket untouched, breakaway 51-61 N) and keeps the stance 16 / 16,
no lean. The 2 kg carton at bin0 shifts the static COP by ~6 mm fore-aft / ~15 mm sideways (19.5 N at ~0.2 / 0.53 m
from the ankles, derived, not run). The section 2b / 3 blocker (v1, no feed-forward) is resolved by v2.

**Not shown:** a body run of the whole chain (no standing policy yet); the rig's hands are pads, not the hand model.
Body v4 (shoulder) will need the reach rows re-run.

## v4 reach re-check, 2026-11-21

Body v4 (shoulder SC pivot + legs v4), heels (0.20, -0.36). The reach rows of
section 1 and of the rig section above, re-run on v4. **Every contact the
reference rig uses (rig_m_ref: bx -0.45, door left at 29.5 deg) keeps its class:** carton in the tote (0.28, 0.12) and
lifted 22 cm A; carton entering / over / set in bin0 at x -0.45, door 25 and 30 deg A; handle 0-20 deg A, 30 deg B;
free-edge close grip 10-52 deg A. Changes v3 -> v4: close grip 55 deg A -> B, 58 deg B -> D (not used: the door is
left at 29.5 deg); carton set in bin0 at x -0.55 / 30 deg B -> D (not used; x -0.55 was already D over the lip). No
class got worse on a used contact, so the L1 rig evidence stands on v4.

## v4 (2026-11-24): door bins 1 / 2 raised 4 cm (rule c)

`bin_floors` 0.90 / 1.34 / 1.56 m (v2-v3: 0.90 / 1.30 / 1.52; bin0 unchanged). The rig section's pitch (carton + lip + ~3 cm above
and below) was set with pad hands that hold the carton's side and left no room for a hand; the tote's 0.20 m walls
cover the carton's 0.20 m body, so a hand can only hold it by its top and carries it from above. Opening from bin0's
lip top (0.98) to bin1's underside: 0.314 -> 0.354 m = carton 0.25 + 0.045 (bare hand plus object, X + 45 mm clearance:
MIL-STD-1472D, in FAA HFDS 2003 Exhibit 4.4.3.3) + the earlier 0.03 below and above. Measured on the body:
the hand's highest link origin is 0.046-0.068 m over the carton's top in the gable
pinch. Not sourced: real doors' vertical bin spacing (none found published; bins are adjustable). Not changed: bin depth
0.11 m (real gallon bins are 0.14-0.20 m deep by parts listings; a deeper bin is a separate question), the door angle,
the rubric (the bin boxes come from the builder's constants). The rig and reach rows above were made on the v2 bins:
bin0, its lip and its entry poses are unchanged; the carry now has 4 cm more headroom. No body run of the whole chain yet.
