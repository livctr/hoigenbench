"""tools/pierce_check.py geometry: segment x triangle crossings and point-triangle distance, no sim."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pierce_check as PC  # noqa: E402

A = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])       # two triangles in the z = 0 plane: a unit one and its neighbour
B = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
C = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])


def test_axis_through_a_triangle_is_one_crossing():
    n, d = PC.seg_tri(np.array([0.2, 0.2, -0.01]), np.array([0.2, 0.2, 0.02]), A, B, C)
    assert n == 1 and d == 0.0


def test_axis_above_the_sheet_does_not_cross_and_reports_its_height():
    n, d = PC.seg_tri(np.array([0.2, 0.2, 0.004]), np.array([0.6, 0.6, 0.010]), A, B, C)
    assert n == 0 and abs(d - 0.004) < 1e-9


def test_axis_past_the_edge_does_not_cross():
    n, d = PC.seg_tri(np.array([-0.3, 0.2, -0.01]), np.array([-0.3, 0.2, 0.02]), A, B, C)
    assert n == 0 and abs(d - 0.3) < 1e-4          # distance is sampled at 9 points of the axis


def test_point_triangle_distance_regions():
    P = np.array([0.25, 0.25, 0.5])
    assert np.allclose(PC.pt_tri(P, A[:1], B[:1], C[:1]), [0.5])                       # face
    assert np.allclose(PC.pt_tri(np.array([2.0, -1.0, 0.0]), A[:1], B[:1], C[:1]), [np.sqrt(2.0)])   # vertex B
    assert np.allclose(PC.pt_tri(np.array([0.5, -0.2, 0.0]), A[:1], B[:1], C[:1]), [0.2])            # edge AB
    assert np.allclose(PC.pt_tri(np.array([1.0, 1.0, 0.0]), A[:1], B[:1], C[:1]), [np.sqrt(0.5)])    # edge BC
