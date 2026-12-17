"""Skill test harness: run a skill sequence on perturbed copies of this scene and measure it (API.md section 10).

    python tools/skilltest.py run my_test.yaml [--tag t1] [--jobs 2] [--seeds 0,1,10] [--set h=0.05]
    python tools/skilltest.py search my_test.yaml [--tag s1] [--method cem] [--budget 12] [--params h,lift_dz]
    python tools/skilltest.py show my_test.yaml

A test spec (YAML) names the scene changes (objects kept, moved per seed), the tuned and held-out seeds, parameters
with their search ranges, the plan (skills from hoigenbench.skills with arguments), and what counts as success.
Start from tools/skilltest_example.yaml. Results: skill_runs/<spec name>/<tag>/ (report.md, summary.json, one folder
per seed with metrics.json, plan_log.json, log.npz for tools/contacts.py, keyframe PNGs to open with Read).
Each seed is a full simulation of this scene (same code as tools/simulate.py, so about as slow): keep --jobs within
the parallel limit in TASK.md. This is a development tool: the official run executes only policy.py.
"""
import sys

try:
    from hoigenbench.harness.__main__ import main
except ImportError:
    print("The skill library and its harness are not offered in this run (see TASK.md / API.md).")
    sys.exit(2)

if __name__ == "__main__":
    sys.exit(main())
