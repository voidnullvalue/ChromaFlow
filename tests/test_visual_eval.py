"""Repeatable visual evaluation: layouts, pure metrics, images and CLI smoke."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chromaflow import visual_eval as ve

# --------------------------------------------------------------------------- layouts


def test_every_layout_builds_with_expected_fixtures_and_placements():
    expected = {
        "single-rgb": 1, "ambient-points": 4, "horizontal-strip": 1, "vertical-strip": 1,
        "ring": 1, "matrix": 1, "sparse-room": 6, "heterogeneous": 6,
    }
    for name, count in expected.items():
        layout = ve.build_layout(name)
        try:
            snap = layout.store.view()
            assert len(layout.fixtures) == count, name
            assert len(snap["placements"]) == count, name
            assert len(snap["fixtures"]) == count, name
            # every fixture is placed in the single room and is a member of the "all" group
            room = snap["spaces"]["room"]
            assert room["id"] == "room"
            for fi in layout.fixtures:
                pl = snap["placements"][f"pl-{fi.id}"]
                assert pl["space_id"] == "room"
                assert fi.world.shape == (fi.pixels, 3) and np.isfinite(fi.world).all()
        finally:
            layout.close()


def test_layout_specifics_roles_and_geometry():
    single = ve.build_layout("single-rgb")
    try:
        assert single.fixtures[0].kind == "point" and single.fixtures[0].pixels == 1
        assert single.store.get("fixtures", "emitter")["role"] == "emitter"
    finally:
        single.close()
    points = ve.build_layout("ambient-points")
    try:
        assert len(points.fixtures) == 4
        assert all(f.kind == "point" for f in points.fixtures)
        assert all(points.store.get("fixtures", f.id)["role"] == "wash" for f in points.fixtures)
        # four distinct world positions in the room
        centres = np.array([f.point_world for f in points.fixtures])
        assert len({tuple(np.round(c, 3)) for c in centres}) == 4
    finally:
        points.close()
    h = ve.build_layout("horizontal-strip")
    v = ve.build_layout("vertical-strip")
    ring = ve.build_layout("ring")
    matrix = ve.build_layout("matrix")
    try:
        assert h.fixtures[0].pixels == 48 and v.fixtures[0].pixels == 48
        # horizontal: x spans; vertical (rotated 90 deg around z): y spans
        assert np.ptp(h.fixtures[0].world[:, 0]) > np.ptp(h.fixtures[0].world[:, 1])
        assert np.ptp(v.fixtures[0].world[:, 1]) > np.ptp(v.fixtures[0].world[:, 0])
        assert ring.fixtures[0].kind == "ring" and ring.fixtures[0].pixels == 48
        assert ring.store.get("placements", "pl-ring")["geometry"]["type"] == "ring"
        assert matrix.fixtures[0].kind == "matrix" and matrix.fixtures[0].pixels == 256
        assert matrix.fixtures[0].rows == 16 and matrix.fixtures[0].cols == 16
    finally:
        for lay in (h, v, ring, matrix):
            lay.close()
    sparse = ve.build_layout("sparse-room")
    hetero = ve.build_layout("heterogeneous")
    try:
        assert len(sparse.fixtures) == 6 and len({f.kind for f in sparse.fixtures}) >= 3
        # spread across all three axes in the room
        pts = np.vstack([f.world for f in sparse.fixtures])
        assert np.ptp(pts[:, 0]) > 2.0 and np.ptp(pts[:, 1]) > 2.0 and np.ptp(pts[:, 2]) > 2.0
        kinds = {f.kind for f in hetero.fixtures}
        assert {"matrix", "strip", "point", "polyline"} <= kinds
    finally:
        sparse.close()
        hetero.close()


# --------------------------------------------------------------------------- pure metrics


def _linear(rgb_like):
    return np.asarray(rgb_like, dtype=float)


def _frames(arrays):
    """Wrap one fixture's list of (N,3) linear frames."""
    return {"f": [np.asarray(a, dtype=float) for a in arrays]}


def test_solid_frames_have_zero_spatial_and_temporal_contrast():
    frame = np.full((16, 3), fx_grey(0.5))
    frames = _frames([frame, frame, frame])
    assert ve.spatial_contrast(frames) == pytest.approx(0.0, abs=1e-9)
    assert ve.temporal_contrast(frames) == pytest.approx(0.0, abs=1e-9)
    assert ve.motion_delta(frames) == pytest.approx(0.0, abs=1e-9)


def fx_grey(level):
    """Linear value whose sRGB encoding is ``level``."""
    from chromaflow import effects as fx
    return fx.srgb_to_linear(np.array([level, level, level]))


def test_alternating_frames_have_high_discontinuity_score():
    lit = np.full((32, 3), fx_grey(0.9))
    dark = np.full((32, 3), fx_grey(0.05))
    alt = _frames([dark, lit, dark, lit, dark])
    smooth = _frames([np.full((32, 3), fx_grey(v)) for v in np.linspace(0.1, 0.9, 5)])
    assert ve.discontinuity_score(alt) > 3.0 * ve.discontinuity_score(smooth)
    assert ve.discontinuity_score(alt) > 4.0  # well above the smooth ramp
    assert ve.motion_delta(alt) > ve.motion_delta(smooth)


def test_grayscale_frames_have_zero_saturation_and_colour_has_positive():
    grey = _frames([np.tile(fx_grey(0.6), (10, 1))])
    assert ve.saturation(grey) == pytest.approx(0.0, abs=1e-9)
    from chromaflow import effects as fx
    red = np.tile(fx.hex_to_linear("#ff0000"), (10, 1))
    assert ve.saturation(_frames([red])) > 0.9


def test_clipped_array_reports_positive_clipping():
    from chromaflow import effects as fx
    hot = _frames([np.ones((20, 3))])
    assert ve.highlight_clipping(hot) > 0.99
    # 1.0 linear encodes to 1.0 sRGB (> 0.99); 0.9 sRGB (~0.787 linear) does not
    safe = _frames([np.tile(fx.srgb_to_linear(np.array([0.8, 0.8, 0.8])), (20, 1))])
    assert ve.highlight_clipping(safe) == 0.0


def test_motion_coherence_distinguishes_drift_from_flicker():
    # A broad bright bump sliding along a strip: successive differences are positively correlated.
    x = np.linspace(0.0, 1.0, 128, endpoint=False)
    def shift(k):
        v = 0.5 + 0.5 * np.cos(2.0 * np.pi * (x - k * 0.06))
        return np.stack([v] * 3, axis=1)
    drifting = _frames([shift(k) for k in range(5)])
    assert ve.motion_coherence(drifting) > 0.7
    # Global flicker: differences alternate sign -> non-positive correlation.
    flick = _frames([np.full((64, 3), 0.9 if i % 2 else 0.05) for i in range(5)])
    assert ve.motion_coherence(flick) <= 0.1


def test_fixture_coverage_counts_lit_fixtures_and_pixels():
    from chromaflow import effects as fx
    lit = fx.hex_to_linear("#ffffff")
    dark = np.zeros(3)
    frames = {
        "a": [np.tile(lit, (4, 1))],          # fully lit
        "b": [np.tile(dark, (4, 1))],          # fully dark
        "c": [np.array([lit, dark, dark, dark])],  # one of four lit
    }
    cov = ve.fixture_coverage(frames)
    assert cov["fixture_fraction"] == pytest.approx(2 / 3)
    assert cov["pixel_fraction"] == pytest.approx(5 / 12)


def test_render_ms_and_compute_metrics_keys():
    frames = _frames([np.ones((4, 3)) * 0.2, np.ones((4, 3)) * 0.4])
    m = ve.compute_metrics(frames, timings=[1.5, 2.5])
    assert m["render_ms"] == pytest.approx(2.0)
    for key in ("spatial_contrast", "temporal_contrast", "saturation", "highlight_clipping",
                "motion_delta", "discontinuity_score", "motion_coherence", "fixture_coverage",
                "pixel_coverage"):
        assert key in m


# --------------------------------------------------------------------------- rendering & CLI


def test_real_generators_render_on_heterogeneous_layout(tmp_path):
    layout = ve.build_layout("heterogeneous")
    try:
        times = [0.0, 0.25, 0.5, 0.75]
        for name in ("fire", "embers", "plasma", "aurora_curtains", "gradient"):
            timings: list[float] = []
            out = ve.render_frames(name, layout, times, timings=timings)
            frames = out["heterogeneous"]
            assert set(frames) == {f.id for f in layout.fixtures}
            for fi in layout.fixtures:
                assert len(frames[fi.id]) == len(times)
                for frame in frames[fi.id]:
                    assert frame.shape == (fi.pixels, 3)
                    assert np.isfinite(frame).all()
                    assert frame.min() >= -1e-9 and frame.max() <= 1.0 + 1e-9
            assert len(timings) == len(times)
            # an image can be drawn for the layout
            img = ve.render_layout_image(frames, layout, (240, 160), index=0)
            assert img.shape == (160, 240, 3) and img.dtype == np.uint8
    finally:
        layout.close()


def test_cli_smoke_writes_sheets_metrics_and_summary(tmp_path):
    out = tmp_path / "ve"
    cmd = [
        sys.executable, "-m", "chromaflow.visual_eval",
        "--out", str(out), "--effects", "gradient,plasma",
        "--layouts", "single-rgb,horizontal-strip", "--frames", "3", "--fps", "8", "--width", "120",
        "--no-audio",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert res.returncode == 0, res.stderr
    assert (out / "metrics.json").exists()
    assert (out / "summary.md").exists()
    for eff in ("gradient", "plasma"):
        for lay in ("single-rgb", "horizontal-strip"):
            img = out / eff / f"{lay}.png"
            assert img.exists() and img.stat().st_size > 0
    data = json.loads((out / "metrics.json").read_text())
    assert set(data["effects"]) == {"gradient", "plasma"}
    for eff in data["effects"].values():
        assert set(eff["layouts"]) == {"single-rgb", "horizontal-strip"}
        assert "spatial_contrast" in eff["layouts"]["horizontal-strip"]
    # single emitter role samples the coverage centre: a spatial gradient is one colour
    m = data["effects"]["gradient"]["layouts"]["single-rgb"]
    assert m["spatial_contrast"] == pytest.approx(0.0, abs=1e-9)


def test_audio_correlation_probe_reports_number_or_none():
    layout = ve.build_layout("horizontal-strip")
    try:
        times = [i / 8.0 for i in range(8)]
        corr = ve.audio_correlation("breathe", layout, times)  # not audio-reactive
        assert corr is None or -1.0 <= corr <= 1.0
        reactive = ve.audio_correlation("spectrum_bars", layout, times)
        assert reactive is None or -1.0 <= reactive <= 1.0
    finally:
        layout.close()
