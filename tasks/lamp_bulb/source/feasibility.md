# Feasibility: lamp_bulb (ADL-083), 2026-11-14 (later that day: status draft, the thread landed)

## 1. Reach (taskkit.reach on source/reach.yaml)

| contact (group) | point (m) | class | lean (flex / rot / lat) |
|---|---|---|---|
| shade rim, near side, pinched from above (shade on the lamp) | (0.08, 0.152, 1.075) | **A** | 0 |
| ... the same from the front / on the right side (alternatives) | | B / B | -13 (leaning back) / 3 |
| shade rim, set aside on the left (-0.22, 0.22) | (-0.22, 0.112, 0.927) | **B** | 11 / 11 / -9 |
| ... set aside right-back (0.40, 0.56) (alternative) | | C | 34 |
| old bulb's globe in the socket, from the front / from above | (0.08, 0.235, 1.018) / (0.08, 0.26, 1.045) | **A** / A | 0 |
| new bulb's globe in the carton | (0.30, 0.12, 0.835) | **A** | 0 |
| old bulb set down to the right of the lamp | (0.28, 0.24, 0.835) | **A** | 0 |

Task class B (the shade set aside on the left needs a moderate lean); no required group is C or D. The kit adds the
table; the lamp's base, harp wires and socket are keep-outs. The bulb contacts are the pinch point between thumb and
index tips; the globe's own extent and the grasp closure are not checked kinematically.

## 2. Scene check (hgb taskcheck lamp_bulb)

The scene builds (19 s), no import errors, the audit after env.reset() is OK (objects box, lamp, new_bulb, old_bulb,
shade; no welds, mocap, hidden colliders), all five objects rest still for 3 s (drift < 2 mm, turn < 2 deg: the shade
on the harp's washer and stud, the old bulb in the socket's bore, the new bulb in the carton), and the real null run
scores 0.

## 3. The E26 thread (closed 2026-11-14 by the generic thread; the original gap note follows)

- **Now**: hoigenbench/sim/objects/thread.py (v1, preset E26: pitch 1/7 in [V-cit], 2.75 turns,
  seat torque 0.30 N m, running 0.02 N m [estimates]) is built into table_lamp (params thread_parts / thread_engaged):
  one follower at the seat, a thread-start ledge 10.0 mm above it (r 11.8-14.1 mm, the bulb rig's geometry), the ledge,
  bore and socket shell toggled off while a bulb is engaged. The catalog A19 bulb's principal inertia (3.8e-5,
  3.8e-5, 1.4e-5 kg m^2) is above the thread's 1e-5 floor (no change to the bulb). The scene builds, the old bulb starts
  engaged at the seat (extra/lamp_socket_thread_engaged 1, part 0, angle 0 at both ends of the 3 s null run), audit OK,
  every object rests (taskcheck). A bulb rig: the free bulb rests on the start without
  catching; three 4 N fingertip pads turning at 90 deg/s and a 0.5 N press catch it in 0.11 s (8 deg) and seat it after
  2.75 turns; breakaway 0.28 / 0.30 N m at the seat.
- **No body has screwed a bulb yet**: the fingertip pads in that rig are a carrier, not the hand.

The original gap note (before the thread existed):

- **What a person does:** turns the bulb by its globe counter-clockwise ~2-3 turns in 4-6 fingertip strokes until it
  comes free (the thread's run-out), and the new one clockwise until it stops at the socket's bottom contact; a light
  axial push is needed for the thread to catch.
- **What the sim does today:** nothing holds a bulb in the socket but gravity and the 28 mm bore; a bulb is lifted out
  without turning and a new one drops in. The rubric therefore could not fire E5, E8, E9 (25 points stayed 0).
- **The planned model** (not glue; an object mechanism like the bottle's thread): bottle.ThreadHook's design specialised
  to a male screw base in a female socket, one thread per bulb: a follower body in the socket on a hinge + slide
  coupled by the pitch (3.63 mm per turn, E26's 7 threads per inch), phi_eng ~2.5 turns (estimate), a weld of the bulb
  to the follower while engaged, a catch window (coaxial within 2 mm and 10 deg, the base at the thread start, a CW
  turn of >= 8 deg under a light axial press, as neck v3), running and seating torques from a source (none found yet;
  the bottle's 0.06 / 0.12 N m are the placeholder), the seat as the hinge's lower limit ("snug"), and logging
  extra/<bulb>_thread_{engaged, angle, h}. The male-in-female geometry needs its own collision proxies (the socket's
  bore and a thread-start ledge that the bulb's base rests on while free).
- **Where:** hoigenbench/sim/objects/bottle.py's thread (or a generic `thread.py` that the bottle, this
  socket, ADL-084's screw and the jar tasks could share), with a catch rig.

## 4. Items no body has passed yet

All of them. Simulable now but unproven: lifting the 0.3 kg drum shade off the harp by its rim (a large thin object,
outside the four grasp families' size ranges: catalog lamp_shade), setting it down upright and putting it back over
the bulb onto the 8 mm stud (a placement within ~2 mm); picking a 45 g bulb from its carton by the globe. Not
simulable: the unscrew and screw (E5, E8, E9; X2, X4, C1 and parts of C4, X6).
