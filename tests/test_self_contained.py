"""The repo runs on its own: the subjects are vendored in hoigenbench/assets/people (the data root), the
drink_water scene builds without opening anything in a sibling repo, and no absolute home path is left in the
package."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from hoigenbench import assets
from hoigenbench.sim import body as B
from hoigenbench.sim import hand as H
from hoigenbench.tasks import REPO

sys.path.insert(0, str(Path(__file__).parent))
from fixtures.drink_water_v1 import needs_smplx, task_v1  # noqa: E402  (task version 1: c000, body v2)

PEOPLE = assets.ASSETS_DIR / "people"
PY_ENV = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}     # the interpreter's own files (its venv)
SUBJECT_FILES = ("body.xml", "subject.json", "identity.npz")
_opened: list[str] | None = None            # file opens recorded by the audit hook while not None


def _audit(event, args):
    if _opened is not None and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        _opened.append(os.fsdecode(args[0]))


sys.addaudithook(_audit)


def vendored_subjects() -> list[dict]:
    """The vendored subjects (not the locally generated SMPL-X ones, assets.GENERATED_SETS)."""
    return [{"set": d.parent.parent.name, "version": d.parent.name, "id": d.name}
            for d in sorted(PEOPLE.glob("*/*/*")) if d.is_dir() and d.parent.parent.name not in assets.GENERATED_SETS]


def test_default_data_root_is_vendored():
    assert assets.ASSETS_DIR.is_relative_to(REPO)
    assert assets.data_root() == B.data_root() == H.data_root() == assets.ASSETS_DIR
    subs = vendored_subjects()
    by_set = {(s["set"], s["version"]) for s in subs}
    assert by_set == {("clinicians", "v2")}
    assert len(subs) == 20
    for s in subs + [None]:                       # None: the default subject (clinicians/v2/c000)
        for d in (B.body_dir(s), H.subject_dir(s)):
            assert d.resolve().is_relative_to(REPO), d
            for f in SUBJECT_FILES:
                assert (d / f).is_file(), d / f


def test_vendored_files_match_checksums():
    sums = {}
    for line in (PEOPLE / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        sums[name] = h
    data = {p.relative_to(PEOPLE).as_posix() for p in PEOPLE.rglob("*")
            if p.is_file() and p.name not in ("SHA256SUMS", "README.md")
            and p.relative_to(PEOPLE).parts[0] not in assets.GENERATED_SETS}      # generated locally, gitignored
    assert data == set(sums)
    assert len(sums) == 20 * len(SUBJECT_FILES) + 2          # + manifest.json, spec.yaml
    for name, h in sums.items():
        assert hashlib.sha256((PEOPLE / name).read_bytes()).hexdigest() == h, name


def test_drink_water_scene_builds_from_vendored_data():
    """drink_water task version 1 (the vendored c000)."""
    global _opened
    from hoigenbench.sim.scene import build_scene
    _opened = []
    try:
        sc = build_scene(task_v1())
    finally:
        opened, _opened = _opened, None
    assert sc.model.nu > 0
    assert sc.body.path.resolve().is_relative_to(PEOPLE)
    assert sc.body.path.read_bytes() == (PEOPLE / "clinicians/v2/c000/body.xml").read_bytes()
    paths = [Path(p).resolve() for p in opened if p and not p.startswith(("<", "/proc", "/dev"))]
    outside = [p for p in paths if p.is_relative_to(REPO.parent) and not p.is_relative_to(REPO)
               and not any(p.is_relative_to(e) for e in PY_ENV)]
    assert not outside, outside                                # nothing read from a sibling repo
    assert any(p.is_relative_to(PEOPLE) for p in paths)


@needs_smplx
def test_drink_water_v2_scene_builds_inside_the_repo():
    """drink_water task version 2 (SMPL-X neutral, generated from the user's model files into the repo's gitignored
    assets): nothing read from a sibling repo either."""
    global _opened
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    _opened = []
    try:
        sc = build_scene(load_task("drink_water"), overrides={"scene": {"objects": []}})
    finally:
        opened, _opened = _opened, None
    assert sc.constants["subject"]["set"] == "smplx" and sc.body.options["colliders"] == "capsule"
    assert sc.body.path.resolve().is_relative_to(PEOPLE / "smplx")
    paths = [Path(p).resolve() for p in opened if p and not p.startswith(("<", "/proc", "/dev"))]
    outside = [p for p in paths if p.is_relative_to(REPO.parent) and not p.is_relative_to(REPO)
               and not any(p.is_relative_to(e) for e in PY_ENV)]
    assert not outside, outside


def test_no_home_paths_in_package():
    bad = [p for p in (REPO / "hoigenbench").rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and b"/home/" in p.read_bytes()]
    assert not bad, bad


def test_workspace_gets_the_vendored_body(tmp_path):
    """The model under test's workspace: only its subject, in the vendored package's own assets (its default root).
    drink_water task version 1 (c000; version 2's generated SMPL-X subject: test_harness_workspace)."""
    from hoigenbench.agents.claude_code import _vendor_package
    task = task_v1()
    ws = tmp_path / "ws"
    root = _vendor_package(ws, task, show_rubric=False)
    assert root == ws / "lib" / "hoigenbench" / "assets"
    s = task.subject
    rel = Path(s["set"]) / s["version"] / s["id"]
    assert [p.relative_to(root / "people") for p in (root / "people").glob("*/*/*")] == [rel]
    for f in SUBJECT_FILES:
        assert (root / "people" / rel / f).read_bytes() == (PEOPLE / rel / f).read_bytes()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ws / "lib")
    r = subprocess.run([sys.executable, "-c", "from hoigenbench.sim.body import body_dir; print(body_dir())"],
                       capture_output=True, text=True, cwd=ws, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert Path(r.stdout.strip()).resolve() == (root / "people" / rel).resolve()
