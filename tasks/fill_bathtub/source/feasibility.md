# fill_bathtub: feasibility (status pending_physics)

## 1. Missing capabilities

1. **Posture.** The drain is 0.05 m above the tub floor, 0.38 m below the rim (0.43 m): from standing at the apron the
   right palm would need to reach ~1.3 m below the shoulder (class D, a reach-sphere probe). People
   kneel or sit on the rim. The body has a seated stance (chair) and a standing stance only; a kneeling stance (knees and
   shins on the floor, the trunk upright, the balance in the body) and its transitions are needed. Sitting on the rim
   is possible in principle with the seated stance on a 0.43 m "chair" without a back, but reaching the drain from there
   is still a deep forward bend (the standing stoop is lost at 29-45 deg hip flexion).
2. **Water.** ~147 L for 15 cm over 0.98 m2 of tub floor. Particle water (drink_water: 0.65 g per particle) would need
   ~2 x 10^5 particles: not feasible. The rubric uses its own plant model (rubric.py `water()`: inflow 18 L/min above
   the lever's on angle, temperature linear in the angle from 15 C to 49 C, outflow 30 L/min while the stopper is up,
   level = volume / area). This is a model of the plumbing, not contact physics: **an open decision** (accept a
   computed level for bath-scale water, or keep the task pending until a fluid model exists; the earlier
   deformable-material notes cover small volumes only).
3. **Stopper bayonet.** Planned: a pin on the stem resting on a ledge, a slot at 90 deg (turn to release, push down).

## 2. Mechanism rigs

Not rigged yet (pending). Scene: builds, audit clean (hgb taskcheck).

## 3. Items no body has passed yet

All; the task cannot be attempted until the kneeling stance exists and the water model is decided.

## Rig (2026-11-21): mechanisms rigged by contact; reach NOT shown (posture blocker stands)

**Mechanism rig (all success-gating interactions, contact only).** The task's bathtub built with its own builder and params (stopper slide +
turn, faucet lever, BathWaterHook), the task's physics (dt 0.002, noslip 10), no body; two fingertip pads (spheres r 7 mm,
skin contact) on weightless x/y/z carriers with position servos capped at 6 N per axis; pad paths from the fixtures'
constants (knob axis, lever pivot) and the commanded angle, never from the measured joint angles. One 720 s episode in sim
time (nothing sped up). Audit: qfrc_applied / xfrc_applied on the stopper and lever dofs/bodies 0.0 every step (read
after the hooks), peak pad-mechanism contact 7.1 N (stopper) / 6.8 N (lever).
- Stopper: thumb-index pinch (6 N squeeze), pads orbit 90 deg -> knob turned 135.9 deg (rigid pads roll on the 9 mm knob:
  1.5x the orbit), the stopper did not move vertically (12.0 mm open); released; one pad pushed it down: seated at
  8.13 s (slide -0.14 mm, within the 1 mm seat), stays seated after the pad leaves and to 720 s (-0.14 mm).
- Faucet on: one pad on the lever's trailing face swept 0 -> 178 deg (2.5 s): lever 178.4 deg, held there by its
  cartridge friction for 473 s with no contact. E2 (on) 13.17 s; inflow 39.02 C (warm band 37-41 = lever 166-191 deg).
- Plant (BathWaterHook): 13 cm at 437.5 s, the pad came back at 14.5 cm (486.4 s) and swept the lever to 0 (-0.07 deg):
  off (E5) at 490.15 s with 14.61 cm; end 720 s: 14.61 cm, 38.96 C, 143.1 L, lever -0.07 deg, stopper seated. The
  rubric's own model (water(), recomputed from the 60 Hz joint series) equals the hook's level within 0.001 mm.
  Rubric-model events: E1 8.13, E2 13.17, E3 (warm) yes, E4 437.48, E5 490.15 s; X1 seated, X2 14.61 cm (13-17 full),
  X3 38.96 C (37-41 full), X4 off, X5 off between 13 and 15 cm (full by reading 3 / section 9).
- Control (plug=0): stopper left open, faucet on for 108 s: level 0.0 cm (drain 30 > inflow 18 L/min).

**Reach (standing body v4, balance v2): class D for the stopper and the faucet.** A reach probe
(ReachChecker in a standing env WITH the tub as scene keep-outs; LowReach + Rise with the tub, body-tub
contacts logged).
- Kinematic (legs fixed, trunk box): stopper knob D (744-818 mm short with the trunk); faucet D at off (lever grip
  159-234 mm short) and at warm (54-141 mm), feet x -0.72 / -0.58 / -0.48 (toes 2.5 cm behind the apron).
- Dynamic LowReach with the tub: 9 / 9 trials to the stopper, the faucet and 0.30-0.40 m end-wall points lost
  (step_back) or stuck: at feet x -0.72 the head strikes the alcove's end wall at 1.03 s (control without the tub: same
  target kept, margin 32 mm); at x -0.48 the free arm (or the reaching hand) runs into the apron / rim (19-180 N) and
  the stance is lost; with other_arm off the one kept trial stops at the rim (palm 288 mm short). LowReach plans the
  palm straight from where it hangs, with no via over the rim. Free-space floor anyway: palm 0.12 m in 5 / 6, 0.06 m in
  0 / 6 (balance v2); the knob top is at 0.088 m (open), 0.38 m behind the apron.
- ADA 2010 s.607.5 places tub controls (other than drain stoppers) on the end wall between the rim and the grab bar and
  between the open side and the tub's centreline: the lever at y 0.19 (outer half) improves the warm-position wrist
  point to B (2.8 mm) but the off grip stays D (109 mm short).

**Options (a proposal; not implemented then).** (A) a kneeling stance (the ADL as
written, the better long-term path: kneeling shoulders ~1.0 m high put the faucet in arm's reach and the drain in reach
with the forearm on the rim, which C4 allows). (B) a documented adaptation for the standing body: faucet at the ADA
607.5 offset; a trip-lever (overflow-plate) drain control ~0.10 m below the rim instead of the lift-and-turn stopper
(functional goal kept: plug, fill ~15 cm warm, shut off) -- it still needs a LowReach option with a via over the rim
(skills work), so it does not give L1 today either. (C) sitting on the rim (text.md allows): no backless seated stance
on a 4 cm rim exists. The bayonet (s.1.3) is not built: it matters only if the stopper stays (option A); design as
planned (a pin on the turned stopper body on a ledge with its own contype bit, slot at 90 deg).

## Rig (2026-11-21): option B designed; faucet reach A from standing; drain control still D; trip-lever rig NOT working yet

- **Builder (opt-in, default bit-identical: XML + constants compared):** hoigenbench/sim/objects/bathtub.py params
  `faucet_y` (None = W/2) and `drain: overflow_lever` (`_overflow_lever`: overflow plate on the left end wall 0.06 m below
  the rim, centred over the drain; trip lever 45 mm, hinge about y, -20 -> +20 deg, up = closed; hidden plunger coupled by
  the object's own joint equality slide = lift (1 - q / travel); entity tub_stopper = plunger + lever).
  Sources: overflow height Kohler K-7160-TF spec (14 in bath = 11-1/2 in, 16 in = 14 in
  drain-to-overflow) [V] -> 2-2.5 in below the bath height [E derived]; lever length / travel / force [E/U, no datasheet found].
- **Faucet (sourced placement):** ADA 2010 s.607.5 zone (end wall, open side .. centreline) y 0.12; height 36 in above
  the tub floor (z 0.964; reported tub/shower valve heights 28-36 in, Moen manual 32 in [V], installers 33-36 in [U]; chosen
  at the top for a standing user); arc = Moen Posi-Temp 270 deg CCW, off at 6 o'clock, max hot at 9 o'clock [V]
  (warm 37-41 C = 185-214 deg). Reach (SIDE=L, feet (-0.55, -0.25), tub in the scene):
  lever grasp r 0.07 at 90 / 135 / 180 / 199 deg class A (0.1-3.6 mm); the ON push at off (wrist point, fingertips on
  the front face) A; grasp at 0 / 45 deg D by 3.8 / 8.5 mm (a horizontal-lever hand frame on a hanging lever; the push
  variant at 45 deg A). The OFF return below the 30-deg on angle (grasp at 45 deg) is the open point. At 32 in (z 0.863)
  the off grip was D 14 mm. Right hand: D (previous section).
- **Drain control: still D.** The trip lever sits at (-0.67, 0.38, 0.355): the previous section's kinematic checks there 508-562 mm short
  and LowReach 4/4 lost or stuck at the rim. Option B does not remove the posture blocker;
  it still needs a LowReach via over the rim (skills) or a kneeling stance (A).
- **Rig (contact only, mech qfrc / xfrc 0.0):** faucet: one pad swept the lever to 199.3 deg, inflow
  39.0 C, lever held by friction (t3). Trip lever: NOT working: t1 jammed (lever capsule inside the plate), t2 moved
  19.7 deg then the cylinder hub's edge hit the plate (slide 2.9 mm, not seated), t3 (spherical hub) moved 3.5 deg, the
  pad stalls at 10-12 N contact (cause not found), and the plunger's weight creeps the lever 15.7 deg by 720 s (equality
  soft ~3 mm; hinge friction 0.03 N m vs 0.025 N m load). Next: find the stall (print contacts in trip_up), raise the
  hinge friction or lighten the plunger, stiffer equality solref.
- task.yaml unchanged (restored); no taskcheck re-run (no scene change).

## v2 (2026-11-22): standing + trip-lever drain, rigged by the harness body, re-run by review
- Scene = task.yaml v2 (standing, balance v2, feet (-0.47, -0.25), overflow_lever trip_len 0.022, plate r 0.042, faucet
  y 0.26 / z 0.80 / 270 deg, solver iterations 300). Body = the v4 default.
- The chain: right palm propped on the rim, left index + middle crosswise under the trip lever
  (the RimReach + RimRise(resume) skills), lift -> plunger seated by the linkage; left index pushes the faucet
  lever round its hub to 203 deg (warm) and later back to off; both wrists home; one stance, contact only.
- Review re-ran it as a Policy through the official runner on the implemented scene: c1 dev flow (180 L/min) 94.58,
  E1-E6 at the chain's times, audit OK, qfrc / xfrc on the tub 0, plunger
  contacts 0 (non-colliding: moved only by the linkage); F2: a run at the official flow.
- L3 risks: the faucet push is open-loop (ON warm 2/3, OFF 2/3 seeds with 1.5-2 cm feet jitter): an L3 plan needs
  lever-angle feedback (extra tub_faucet_q); M3 (onset -> on 23 s vs 10-20 s) needs the drain release blended into the
  faucet approach; M6 self-penetration Chest-LeftArm 8.9 mm and LDLJ -14.3 in c1.
