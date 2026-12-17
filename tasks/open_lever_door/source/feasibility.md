# open_lever_door: feasibility (DRAFT)

## 1. Reach (the standing IK reach check, replacing a sphere screen)

Tool: hoigenbench/validation/standing_tasks.py ReachChecker.
Heels (0.09, -0.38); the lever grip as the checker's overhand
horizontal-handle target; the push face as a wrist point 5 cm behind the palm contact. A = arm only, B = with the trunk.

| contact (right hand) | class | note |
|---|---|---|
| lever grip at rest (0.914 m) / pressed 40 deg | A / A | |
| grip pressed, door 5 / 10 / 15 deg | A / A / B | B: trunk lean ~10 deg in all, COM +21 mm, forward margin 77 mm |
| push face at 1.20 m, 0.70-0.79 m from the hinge, door 5-20 deg | A | |
| same, door 25 deg | A (0.70 m) / B (0.79 m) | |

Reading: as the sphere screen concluded: the pressed lever can be held while the door opens ~10-15 deg and the face pushed to
~25 deg; beyond that the door must swing on (adaptation 1). Not modelled: the door leaf as a keep-out, the push's effect
on the balance (~20 N forward without a lean; the rig swings the door open with 10 N for 0.3 s).

## 2. Mechanism rig (standalone door, rig loads by xfrc)

- Latch holds: pushes of 20 / 60 / 150 N at the latch edge with the lever free move the door 0.16-0.19 deg (play).
- Release: a 20 N push with the lever under a constant torque: <= 0.8 N m (lever <= 11 deg) stays latched; >= 1.0
  N m (lever to its 40 deg stop) opens. Geometric release angle 26.8 deg (constants latch.release_deg).
- The latch contact needed a lubricated-steel friction (mu 0.2, estimate): at the props' default mu 1.0 a 20 N push
  locked the tongue against a 1.4 N m lever torque (first rig run).
- Coast (lever at its stop, a push at the latch edge for 0.3 s, then nothing): 5 N -> 27 deg; 10 N -> 94 deg (at the
  stop); 15 N -> 90 deg after a bounce; 20 N -> 79 deg (bounced off the stop); 30 N -> 81 deg. A gentle push opens it
  fully; a hard one bounces back from the stop.
- The lever springs back to 0 within 0.15 s when let go.
- Scene: builds, the classified audit is clean after reset, objects still over 2 s with null actions, the stance holds
  (margin 54 mm at rest).

## 3. Physics notes

- Static stance only: no stepping, so the door cannot be followed through 90 deg (adaptation 1).
- Hinge friction 0.4 N m is derived from pin / knuckle friction (room_door.py); no measured interior-door value was
  found. A stiffer hinge needs a harder push (still well inside the C4 band up to ~1.5 N m).
- The door stop is a joint limit with the fixtures' stiff stop parameters; real rubber stops absorb more (a bounce of
  ~15 deg after a 20 N push here).

## 4. Items no body has passed yet

All of them: no standing policy exists for this task. Most at risk: C1 / E2 (the pressed lever is class A-B), the push
that both unlatches and swings the door while the stance holds (M2, X2), X3 (the lever must be let go cleanly).
