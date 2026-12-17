## 5. Objects and contacts (this task)

`scene/constants.json` holds the geometry of the remote and the TV (dimensions, mass, the button's and the infrared
window's positions in the remote's frame, the TV's receiver point and pointing limits). The builders' docstrings
document every mechanism and number: `lib/hoigenbench/sim/objects/remote.py` and `lib/hoigenbench/sim/objects/tv.py`.

**The remote** is a rigid case of 170 x 47 x 22 mm (rounded long edges, four small rubber feet), 90 g. Its frame: the
centre of the bottom face, +x = the front (the infrared end), +z = the top-face normal. The power button is a 10 mm
disc on the top face, centred across the width, 25 mm behind the front end, 1.5 mm proud, on a slide joint with
1.1 mm of travel. It pushes back like a rubber-dome key: 0.3 N at rest, rising to a 1.8 N peak at 55 % of the travel,
then it snaps through to 0.9 N (the click); the contact closes at 86 % of the travel; 2.5 N at the bottom stop. One
closure of the contact is one press, however long it is held; the button must come back up (above 40 % of the travel,
for 30 ms) before another press counts.

**The TV** is static. A press is received if, at that moment, (a) the remote's front axis (+x, at the infrared window)
points within 30 deg of the receiver (at the centre of the TV's bottom bezel), (b) the remote is within 30 deg of the
receiver's axis as seen from the receiver and within 7 m, and (c) nothing blocks the straight line from the infrared
window to the receiver (for example a hand over the front end, or the table). Each received press toggles the TV (a
second press turns it off again).

**Signals** in `obs["extra"]` every tick: `remote_button_depth` (m), `remote_button_closed` (0/1: the contact is
closed, what a person feels as the click), `remote_presses` (presses so far), `tv_on` (0/1), `tv_toggles`.

**Contacts** are reported per pair of entities in `obs["contacts"]` (above 0.05 N), e.g.
`{"a": "RightHandThumb3", "b": "remote_button", "force": 1.2, ...}`; the object entities are `remote` (the case),
`remote_button` and `tv`; the log keeps every pair above 0.001 N. There are no particles in this scene
(`--no-water` changes nothing here).

