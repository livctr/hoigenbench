"""HTML report on the mock drink_water run in tests/fixtures/drink_water_mock_run (see make_mock_run.py)."""
import json
import re
import shutil
from pathlib import Path

import pytest

from hoigenbench.report.html import _md_to_html, build_benchmark_report, build_report

FIX = Path(__file__).parent / "fixtures" / "drink_water_mock_run"
IDS = [f"M{i}" for i in range(1, 9)] + [f"C{i}" for i in range(1, 10)] + [f"X{i}" for i in range(1, 11)]


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "results" / "run1" / "drink_water"
    shutil.copytree(FIX, d)
    return d


def test_fixture_is_consistent():
    s = json.loads((FIX / "score.json").read_text())
    assert [it["id"] for it in s["items"]] == IDS
    assert sum(it["pts"] for it in s["items"]) == 100
    by = s["by_category"]
    assert (by["motion"]["max"], by["contact"]["max"], by["manipulation"]["max"]) == (25, 30, 45)
    assert abs(sum(v["points"] for v in by.values()) - s["total"]) < 1e-6
    assert [e["id"] for e in s["events"]] == [f"E{i}" for i in range(1, 17)]


def test_build_report(run_dir):
    out = build_report(run_dir)
    assert out == run_dir / "report.html"
    page = out.read_text()
    assert out.stat().st_size < 8_000_000
    assert "<title>Drink-water HOI eval</title>" in page
    for iid in IDS:
        assert f'<td class="id">{iid}</td>' in page, iid
    for e in range(1, 17):
        assert f'<span class="eid">E{e}</span>' in page
    assert page.count("not detected") >= 3
    assert "61.3" in page and "14.5" in page and "15.4" in page and "31.4" in page
    # scene renders inlined, video linked by relative path, keyframes inlined
    assert page.count("data:image/") >= 5
    assert 'src="video_cam_front.mp4"' in page
    # no remote requests other than Google Fonts
    urls = set(re.findall(r'(?:src|href)="(https?://[^"]+)"', page))
    assert all("fonts.googleapis.com" in u or "fonts.gstatic.com" in u for u in urls), urls
    # theme tokens and dark palette in both scopes
    assert ':root:not([data-theme="light"])' in page and ':root[data-theme="dark"]' in page
    assert "gate not met" in page and "× 0.81" in page
    assert "claude-fable-5-1" in page and "$38.42" in page and "opus-helper" in page


def test_report_elsewhere_links_video_relatively(run_dir, tmp_path):
    out = build_report(run_dir, tmp_path / "pub" / "r.html")
    page = out.read_text()
    assert 'src="../results/run1/drink_water/video_cam_front.mp4"' in page


def test_report_minimal_run(tmp_path):
    d = tmp_path / "bare"
    d.mkdir()
    shutil.copy(FIX / "score.json", d / "score.json")
    page = build_report(d).read_text()
    assert "No video" in page and "No scene renders" in page
    # falls back to tasks/drink_water/text.md
    assert "cylindrical" in page


def test_report_missing_score(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path)


def test_benchmark_report(run_dir):
    build_report(run_dir)
    other = run_dir.parent / "write_hi"
    shutil.copytree(FIX, other)
    s = json.loads((other / "score.json").read_text())
    s["task"], s["total"] = "write_hi", 20.0
    (other / "score.json").write_text(json.dumps(s))
    out = build_benchmark_report(run_dir.parent)
    page = out.read_text()
    mean = (json.loads((run_dir / "score.json").read_text())["total"] + 20.0) / 2
    assert f"{mean:.1f}" in page
    assert "drink_water" in page and "write_hi" in page
    assert 'href="drink_water/report.html"' in page


def test_markdown_escapes():
    h = _md_to_html("## Head\n\nA <b>x</b> **bold** and `code`.\n\n- one\n- two")
    assert "&lt;b&gt;" in h and "<strong>bold</strong>" in h and "<code>code</code>" in h
    assert "<ul><li>one</li><li>two</li></ul>" in h
