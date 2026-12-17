"""Task kit: what a task author needs to write a new hoigenbench task fast, uniformly and hard to
exploit. docs/AUTHORING.md is the procedure; this package is the tooling.

    hoigenbench.taskkit.rubric     rubric primitives + check factories on top of hoigenbench.rubric (pure log
                                   functions: no simulator, no skills; safe to import from any tasks/<slug>/rubric.py)
    hoigenbench.taskkit.fakes      fake-log generator: the task's real rest frame (source/rest_log) + a script API
                                   (reach, grasp, move, place, release, home, press, pour) + exploit transforms
    hoigenbench.taskkit.testing    one-call test helpers (structure, do-nothing, success, EXPLOITS table)
    hoigenbench.taskkit.scenes     scene templates (seated table, counter, sink, bed, floor) with sourced heights
    hoigenbench.taskkit.perturb    generic perturbed-start overrides from source/perturbation.yaml
    hoigenbench.taskkit.check      `hgb taskcheck <slug>` (builds the scene; needs the simulator)

Exposure: rubric.py is meant to travel with hoigenbench/rubric/ when a model under test is shown its rubric; the rest
is authoring code (not for the model under test's workspace).
"""
KIT_VERSION = "1"
