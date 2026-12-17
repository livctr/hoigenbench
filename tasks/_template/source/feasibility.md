# Feasibility: TEMPLATE (move a glass onto the placemat)

## Reach

- source/reach.yaml lists the power grasp of the glass at its start ([0.13, 0.22], the drink_water cup spot) and on the
  placemat ([-0.06, 0.24]).
- `hgb taskcheck _template` classifies both with validation/seated_reach.py and writes
  results/authoring/taskcheck/_template_reach.json. The classes are in the taskcheck report.

## Mechanisms

None: the glass is one free rigid body, from the catalog's drinking_glass (its parts, mass and refs).

## Physics notes

- The glass is empty: no particles.
- Object-on-table friction is 1.0 (MuJoCo's max rule; agent P's support-friction option is off by default).

## Items no body has passed yet

All of them. No policy has run this template; it is a format example. A real task lists here what its pilot reference
has and has not passed.
