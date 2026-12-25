from __future__ import annotations

import numpy as np
import pytest

from chromaflow import geometry as geo


def test_strip_endpoints_and_physical_order():
    pts = geo.generate_geometry({"type": "strip", "length": 4.0}, 5)
    assert pts.shape == (5, 3)
    assert np.allclose(pts[0], [-2.0, 0, 0])
    assert np.allclose(pts[-1], [2.0, 0, 0])
    assert np.allclose(np.diff(pts[:, 0]), 1.0)
    assert np.allclose(pts[:, 1:], 0)


def test_point_template_requires_single_pixel():
    geo.validate_geometry({"type": "point"}, 1)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "point"}, 2)
    pts = geo.generate_geometry({"type": "point"}, 1)
    assert pts.shape == (1, 3) and np.all(pts == 0)


def test_matrix_row_major_and_serpentine_mapping():
    # 2 rows x 3 cols, width 2, height 1, start top-left
    pts = geo.generate_geometry({"type": "matrix", "rows": 2, "cols": 3, "width": 2.0,
                                 "height": 1.0, "start_corner": "top-left", "order": "row",
                                 "serpentine": False}, 6)
    # row 0: left -> right at top; row 1: left -> right at bottom
    assert np.allclose(pts[0], [-1.0, 0.5, 0])
    assert np.allclose(pts[1], [0.0, 0.5, 0])
    assert np.allclose(pts[2], [1.0, 0.5, 0])
    assert np.allclose(pts[3], [-1.0, -0.5, 0])
    assert np.allclose(pts[5], [1.0, -0.5, 0])

    serpentine = geo.generate_geometry({"type": "matrix", "rows": 2, "cols": 3, "width": 2.0,
                                        "height": 1.0, "start_corner": "top-left", "order": "row",
                                        "serpentine": True}, 6)
    assert np.allclose(serpentine[0], [-1.0, 0.5, 0])
    assert np.allclose(serpentine[2], [1.0, 0.5, 0])
    # next row goes right -> left so adjacent wire pixels are physically adjacent
    assert np.allclose(serpentine[3], [1.0, -0.5, 0])
    assert np.allclose(serpentine[4], [0.0, -0.5, 0])
    assert np.allclose(serpentine[5], [-1.0, -0.5, 0])


def test_matrix_start_corner_and_column_order():
    pts = geo.generate_geometry({"type": "matrix", "rows": 2, "cols": 2, "width": 2.0,
                                 "height": 1.0, "start_corner": "bottom-right", "order": "column",
                                 "serpentine": False}, 4)
    # column-major: first column at right (x=+0.5), starting at bottom (y=-0.5) upward
    assert np.allclose(pts[0], [1.0, -0.5, 0])  # width 2.0 -> half width 1.0
    assert np.allclose(pts[1], [1.0, 0.5, 0])
    assert np.allclose(pts[2], [-1.0, -0.5, 0])
    assert np.allclose(pts[3], [-1.0, 0.5, 0])


def test_matrix_cylinder_full_and_partial_wrap():
    # Full cylinder: columns evenly wrap 360° around Y, rows stay at their heights.
    geom = {"type": "matrix", "rows": 2, "cols": 6, "width": 1.0, "height": 2.0,
            "start_corner": "top-left", "order": "row", "serpentine": False,
            "shape": "cylinder", "radius": 3.0, "arc": 360.0}
    pts = geo.generate_geometry(geom, 12)
    radial = np.hypot(pts[:, 0], pts[:, 2])
    assert np.allclose(radial, 3.0)
    assert np.allclose(pts[:6, 1], 1.0)
    assert np.allclose(pts[6:, 1], -1.0)
    # 6 columns at -150..150 degrees; center front columns straddle +Z, seams at back.
    assert np.allclose(pts[0], [-1.5, 1.0, -3.0 * np.sqrt(3) / 2])
    assert np.allclose(pts[2], [-1.5, 1.0, 3.0 * np.sqrt(3) / 2])
    assert np.allclose(pts[3], [1.5, 1.0, 3.0 * np.sqrt(3) / 2])
    assert np.allclose(pts[5], [1.5, 1.0, -3.0 * np.sqrt(3) / 2])
    assert np.allclose(pts[0, [0, 2]] * [-1.0, 1.0], pts[5, [0, 2]])

    # Partial wrap: arc centered on front (+Z), endpoints at ±arc/2.
    partial = {"type": "matrix", "rows": 2, "cols": 3, "width": 1.0, "height": 1.0,
               "start_corner": "top-left", "order": "row", "serpentine": False,
               "shape": "cylinder", "radius": 2.0, "arc": 90.0}
    p = geo.generate_geometry(partial, 6)
    s = np.sqrt(2.0)
    assert np.allclose(p[0], [-s, 0.5, s])
    assert np.allclose(p[1], [0.0, 0.5, 2.0])
    assert np.allclose(p[2], [s, 0.5, s])
    assert np.allclose(p[3], [-s, -0.5, s])
    # top-right start flips column direction; serpentine does not alter wrap positions.
    flipped = dict(partial, start_corner="top-right")
    fp = geo.generate_geometry(flipped, 6)
    assert np.allclose(fp[0], [s, 0.5, s])
    assert np.allclose(fp[2], [-s, 0.5, s])

    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, shape="tube"), 12)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, arc=0), 12)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, arc=361), 12)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, radius=0), 12)


def test_matrix_dimension_mismatch_rejected():
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "matrix", "rows": 3, "cols": 3, "width": 1, "height": 1}, 8)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "matrix", "rows": 2, "cols": 2, "width": 1, "height": 1,
                               "serpentine": False}, 4)  # ok size
        geo.validate_geometry({"type": "matrix", "rows": 2, "cols": 2, "width": 0.0,
                               "height": 1}, 4)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "matrix", "rows": 2, "cols": 2, "width": 1, "height": 1,
                               "start_corner": "center"}, 4)


def test_ring_phase_axis_and_clockwise():
    pts = geo.generate_geometry({"type": "ring", "radius": 1.0, "axis": "y", "start_angle": 90,
                                 "clockwise": False}, 4)
    radii = np.linalg.norm(pts, axis=1)
    assert np.allclose(radii, 1.0)
    assert np.allclose(pts[:, 1], 0.0)
    assert np.allclose(pts[0], [0.0, 0.0, 1.0], atol=1e-9)
    assert np.allclose(pts[1], [-1.0, 0.0, 0.0], atol=1e-9)
    cw = geo.generate_geometry({"type": "ring", "radius": 1.0, "axis": "y", "start_angle": 0,
                                "clockwise": True}, 4)
    assert np.allclose(cw[1], [0.0, 0.0, -1.0], atol=1e-9)
    # axis x lies in the YZ plane
    px = geo.generate_geometry({"type": "ring", "radius": 2.0, "axis": "x"}, 3)
    assert np.allclose(px[:, 0], 0.0)
    assert np.allclose(np.linalg.norm(px, axis=1), 2.0)


def test_polyline_uniform_arc_spacing_and_degenerate():
    line = {"type": "polyline", "points": [[0, 0, 0], [3, 0, 0], [3, 4, 0]]}
    pts = geo.generate_geometry(line, 8)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert np.allclose(seg, 1.0)  # total length 7, 7 segments
    assert np.allclose(pts[0], [0, 0, 0])
    assert np.allclose(pts[-1], [3, 4, 0])
    with pytest.raises(geo.GeometryError):
        geo.generate_geometry({"type": "polyline", "points": [[1, 1, 1], [1, 1, 1]]}, 4)
    with pytest.raises(geo.GeometryError):
        geo.generate_geometry({"type": "polyline", "points": [[0, 0, 0]]}, 4)


def test_polyline_per_segment_led_counts():
    geom = {"type": "polyline", "points": [[0, 0, 0], [3, 0, 0], [3, 4, 0]], "counts": [3, 5]}
    norm = geo.validate_geometry(geom, 8)
    assert norm["counts"] == [3, 5]
    pts = geo.generate_geometry(geom, 8)
    # first segment includes both endpoints (3 LEDs across 3 m)
    assert np.allclose(pts[:3], [[0, 0, 0], [1.5, 0, 0], [3, 0, 0]])
    # later segments exclude the shared corner, end at their endpoint (5 LEDs over 4 m)
    assert np.allclose(pts[3:], [[3, 0.8, 0], [3, 1.6, 0], [3, 2.4, 0], [3, 3.2, 0], [3, 4.0, 0]])
    assert pts.shape == (8, 3)
    # optional counts: blank falls back to arc-length resampling
    plain = geo.validate_geometry({"type": "polyline", "points": [[0, 0, 0], [1, 0, 0]]}, 4)
    assert "counts" not in plain
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, counts=[3]), 8)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, counts=[2, 5]), 8)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry(dict(geom, counts=[0, 8]), 8)


def test_points_exact_count():
    pts = geo.generate_geometry({"type": "points", "points": [[0, 0, 0], [1, 2, 3]]}, 2)
    assert pts.tolist() == [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "points", "points": [[0, 0, 0]]}, 2)


def test_sphere_points_on_surface_start_top():
    pts = geo.generate_geometry({"type": "sphere", "radius": 2.0}, 10)
    assert np.allclose(np.linalg.norm(pts, axis=1), 2.0)
    assert pts[0, 1] > 1.5  # near top pole
    assert np.allclose(pts[0, [0, 2]], 0.0)


def test_euler_and_room_world_transforms_invert():
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    # 90 degrees yaw around Y maps +X to -Z
    room = geo.placement_local_to_room(pts, [1.0, 2.0, 3.0], [0.0, 90.0, 0.0])
    assert np.allclose(room[0], [1.0, 2.0, 2.0], atol=1e-9)
    assert np.allclose(room[1], [1.0, 4.0, 3.0], atol=1e-9)
    space = {"width": 5.0, "height": 3.0, "depth": 4.0, "origin": [10.0, 0.0, -5.0], "yaw": 90.0}
    world = geo.room_to_world(room, space)
    norm = geo.world_to_room_norm(world, space)
    expected = room / np.array([5.0, 3.0, 4.0])
    assert np.allclose(norm, expected, atol=1e-9)


def test_normalize_coords_degenerate_axis_is_half():
    pts = np.array([[0, 5, 1], [2, 5, 3], [1, 5, 2]], dtype=float)
    norm, bounds = geo.normalize_coords(pts)
    assert np.allclose(norm[:, 1], 0.5)
    assert norm[:, 0].min() == 0 and norm[:, 0].max() == 1
    # explicit degenerate bounds
    norm2, _ = geo.normalize_coords(np.zeros((3, 3)), (np.zeros(3), np.zeros(3)))
    assert np.all(norm2 == 0.5)


def test_placement_world_points_orders_wire_by_reverse():
    placement = {"id": "p", "fixture_id": "f", "space_id": "s", "position": [0, 0, 0],
                 "rotation": [0, 0, 0], "geometry": {"type": "strip", "length": 1.0}}
    space = {"id": "s", "width": 5, "height": 3, "depth": 4, "origin": [0, 0, 0], "yaw": 0}
    normal = geo.placement_world_points(placement, 4, space, reverse_wire=False)
    rev = geo.placement_world_points(placement, 4, space, reverse_wire=True)
    assert np.allclose(rev, normal[::-1])
    assert normal[0, 0] == -0.5 and normal[-1, 0] == 0.5


def test_coverage_sample_grid_and_center():
    placement = {"id": "p", "fixture_id": "f", "space_id": "s", "position": [0, 0, 0],
                 "rotation": [0, 0, 0], "geometry": {"type": "point"},
                 "coverage": {"center": [2.0, 2.5, 2.0], "size": [1.0, 0.0, 0.5]}}
    space = {"id": "s", "width": 5, "height": 3, "depth": 4, "origin": [0, 0, 0], "yaw": 0}
    samples = geo.coverage_sample_points(placement, space, grid=3)
    # 3 x 1 x 3 samples (zero-height axis collapses to center)
    assert samples.shape == (9, 3)
    assert samples[:, 1].tolist() == [2.5] * 9
    assert samples[:, 0].min() == pytest.approx(1.5) and samples[:, 0].max() == pytest.approx(2.5)
    center = geo.coverage_center_world(placement, space)
    assert center.shape == (1, 3)
    assert np.allclose(center[0], [2.0, 2.5, 2.0])


def test_invalid_geometry_params():
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "strip", "length": -1}, 4)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "nope"}, 4)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "strip", "length": float("nan")}, 4)
    with pytest.raises(geo.GeometryError):
        geo.validate_geometry({"type": "ring", "radius": 0}, 4)


def test_normalize_coords_uniform_preserves_aspect_ratio():
    # 4:2:1 room volume: long axis spans 0..1, shorter axes occupy a centred sub-range
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([4.0, 2.0, 1.0])
    pts = np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0], [2.0, 1.0, 0.5]])
    norm, bounds = geo.normalize_coords_uniform(pts, (lo, hi))
    assert np.allclose(bounds[0], lo) and np.allclose(bounds[1], hi)
    assert np.allclose(norm[0], [0.0, 0.25, 0.375])
    assert np.allclose(norm[1], [1.0, 0.75, 0.625])
    assert np.allclose(norm[2], [0.5, 0.5, 0.5])  # centre stays at 0.5
    # each axis' total span scales with its physical extent (aspect preserved)
    spans = norm.max(axis=0) - norm.min(axis=0)
    assert np.allclose(spans, [1.0, 0.5, 0.25])
    assert 0.0 <= norm.min() and norm.max() <= 1.0


def test_normalize_coords_uniform_degenerate_axes_and_bounds_fallback():
    pts = np.array([[1.0, 5.0, 2.0], [3.0, 5.0, 2.0]])
    norm, _ = geo.normalize_coords_uniform(pts)
    assert np.allclose(norm[:, 0], [0.0, 1.0])
    assert np.allclose(norm[:, 1], 0.5) and np.allclose(norm[:, 2], 0.5)
    norm2, _ = geo.normalize_coords_uniform(np.zeros((3, 3)), (np.zeros(3), np.zeros(3)))
    assert np.all(norm2 == 0.5)
    # old per-axis helper stays available and unchanged
    legacy, _ = geo.normalize_coords(pts)
    assert np.allclose(legacy[:, 0], [0.0, 1.0]) and np.allclose(legacy[:, 1], 0.5)
