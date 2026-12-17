# wash_basin (ADL-004): feasibility (2026-11-15)

## 1. Reach (source/reach.yaml; validation/seated_reach.py through `hgb taskcheck`)

The faucet rig found the levers of the first layout (deck plate at y 0.40, lever ends at y 0.335) about 0.75 m from the right
shoulder, beyond the ~0.65 m AUTHORING keeps objects within. The layout was changed (text.md adaptation 2): a shallow
sink bowl at the front (y 0.05-0.31) and the deck plate at y 0.33, so the grip points on the closed levers are at
(-/+0.051, 0.278, 0.797).

Probe at this mount (seated SMPL-X neutral, body v3):

| contact | hand | class |
|---|---|---|
| pinch near the end of the closed hot lever (paired with the cold one) | L | A |
| pinch near the end of the closed cold lever (paired) | R | A |
| pinch on the fully open hot lever (pointing left) | L | B (trunk free) |
| pinch on the fully open cold lever | R | B (trunk free) |
| a fist around the closed lever (thumb toward the person) | L / R | D (not required) |
| a palm pushing the closed lever's side | L / R | D (not required) |

The required contacts are the pinches (text.md: "the thumb and fingers pinch it, or the fingers curl around it, or the
fingers rest against its inner side"); the fist and the palm push are not required. taskcheck classifies them too. Crossed hands (right on hot) are allowed by the rubric (C1 only) and
not checked. The basin need not be touched.

## 2. Mechanism rigs

**The faucet's law rig** (faucet alone, 6 mm particles): released flow = the
law within 1 % in 8 cases; nothing inside the 5 deg dead band; labels exact (49 / 15 / 32.0 / 25.6 / 38.4 C); each valve
holds 0.25 N m, turns at 0.40 N m, stays where it is left. The rig is valid unchanged for this task: the mount moved
(a rigid translation) and the particle radius changed, which the next rig covers.

**Fill rig at the task's numbers** (the task's sink,
faucet at (0, 0.33) with 900 particles of 8 mm, v_p 3.46 mL, the wash basin; valve angles set by a test device, no body):

| case | valves | result |
|---|---|---|
| A, task-like fill | hot 70 / cold 55 deg until 548 released, closed, 3 s settle | 64.26 mL/s released vs 64.26 law, 0 waits, 548 / 548 in the basin, 0 outside, fill 66.6 % of the brim, mean label 34.22 C = law 34.22 C, basin moved 0.02 mm, 3.7 ms / step (no body) |
| B, top rate | both full open 10 s | 94.8 vs 95.0 mL/s, 0 waits (the 8 mm stream clears the 11 mm bore), 274 / 274 in the basin, 32.0 C, 2.4 ms / step |
| C, overflow | both full open until the supply is empty (32.8 s), 4 s settle | 95.0 mL/s, 0 waits; 841 in the basin (102 % of the nominal brim: brim-full), 59 ran over into the sink (10.8 % of the 2/3 amount: X3 = 0, X6 partial); 5.9 ms / step at the full-basin contact load (no body) |

**v_p in the basin** (particles.calibrate_v_p_in):
3.49 / 3.46 / 3.44 mL per 8 mm particle at 450 / 600 / 750 particles (bed height 60 / 77 / 92 mm of 100); 3.46 mL
(the 600 value, nearest the 548-particle target) is used.

## 3. Physics notes

- Water is the particle emitter (faucet_emitter, 2026-11-14; two-valve variant
  2026-11-15). Particles are 8 mm, not the usual 6 mm, to keep 2/3 of the basin at ~550 particles (text.md
  adaptation 3); the emitter, bore and release rule are unchanged; v_p is calibrated in this basin.
- The temperature is a computed label (no heat transfer). The rubric rebuilds it from the lever poses, not from the
  hook's extras.
- Nothing wets; splashes on the skin are not modelled. Particles meeting a hand push it (contact) like any body.
- The wash basin is a free body (0.30 kg, polypropylene: support friction 0.25 on the sink, contact_model.SUPPORT_MU);
  the stream's impact moved it 0.02 mm in rig A.
- Audit after `env.reset()` with the body: OK (one object-mechanism hook, allowed; no welds, mocap or xfrc).
- Cost: 2.4-3.7 ms per physics step without the body at full / partial flow; a 60 s episode is 30 000 steps.

## 4. Items no body has passed yet

All of them: no policy has run this task. The hardest expected parts:
- **C2 / M5**: taking hold of both small levers (7 mm radius) at the same time and turning them within 0.5 s of each
  other: a bimanual, mirror-symmetric fingertip task at the A / B reach boundary.
- **X3**: stopping at about 2/3: the policy must watch the particles (observable) and close both levers in time; at the
  fill rig's rate (64 mL/s) the full-credit band (55-78 % of the brim) is ~10 s wide.
- **C4**: the levers need ~5-8 N at the grip; the body's fingertip forces in a pinch at this reach are not yet validated
  for this lever.
