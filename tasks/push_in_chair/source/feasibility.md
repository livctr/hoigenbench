# push_in_chair: feasibility (DRAFT)

## 1. Reach (the standing IK reach check, replacing a sphere screen)

Tool: hoigenbench/validation/standing_tasks.py ReachChecker.
Heels (-0.50, -0.65); an overhand grip of the top rail's near end
(the checker's horizontal-handle "lever" target: palm down, fingers forward over the rail) at 0.95 m.

| contact (right hand on the rail's near end) | class | IK |
|---|---|---|
| start (chair 10 deg, 25 cm out), (-0.24, -0.72) | A | tilt 20 deg, COM shift -11 mm |
| half way, (-0.22, -0.555) | A | tilt 0 |
| end (squared, pushed in), (-0.20, -0.39) | A | tilt 0 |
| from behind the chair instead (the sphere screen) | C after ~5 cm | why adaptation 1 |

Not modelled: the chair itself as a keep-out (the hand is on its rail), the push force on the balance (~20 N
fore-aft without a lean, ~40 N push with an anticipatory lean; the rig needs ~20-24 N forward + ~30 N down).

## 2. Rig (standalone chair on the floor)

- A purely horizontal push on the top rail TIPS the chair forward before it slides: 15 N at the rail's end -> tipped
  (90 deg); tipping threshold ~13 N < sliding ~16 N (mu 0.3, 5.5 kg).
- Pressing down 30 N while pushing: 15 N forward holds still, 20 N slides it 0.21 m in 1.5 s with 0.5 deg tilt (but
  turns it 45 deg: a push at one end of the rail is off-centre), 25 N tips it again.
- So the chair can be slid in a window of forward force (~18-24 N with ~30 N down) and must be steered by the grip.
  This is the real problem of pushing a light, tall chair by its back; the rubric scores the outcome and the upright
  slide (C3, X4), not the downward press.
- Pad-floor friction: first as explicit contact pairs, which the classified audit rejects (an object coupled to the
  world); now the pads' own mu via MuJoCo geom priority (same physics, rig unchanged). The chair's seat geom is not
  named *_seat (scene.py gives those the seated body's tissue pairs, which the audit also rejected).

## 3. Physics notes and risks

- Forces: ~20-25 N forward + ~30 N down at 0.95 m. The stance: 20 N fore-aft held without a lean, 40 N with an anticipatory
  lean; the downward press loads the stance less.
- Pad friction is an estimate (no measured felt-on-wood value found).

## 4. Items no body has passed yet

All. Most at risk: sliding without tipping (the narrow force window) and steering square with one hand at the rail's
end (X1, X2, C3).
