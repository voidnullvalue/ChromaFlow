"""Repeatable visual evaluation of ChromaFlow effects on representative fixture layouts.

This module is both a library and a CLI (``python -m chromaflow.visual_eval``). It builds a
handful of stable, programmatically generated layouts in temporary SQLite stores, renders
effects through the real :class:`chromaflow.compositor.Compositor` path (so roles,
capabilities, coordinate modes and aspect-preserving normalisation are exercised end to end),
draws contact sheets, and computes a compact set of visual-quality metrics.

Everything here is deterministic for a given (effect, layout, times): layouts use fixed
geometry, seeds are fixed and renders are pure functions of time. Nothing is committed; pass
``--out DIR`` to keep the sheets and metrics.

Metrics are pure functions over ``dict[fixture_id, list[np.ndarray]]`` where each frame is a
``(N, 3)`` float array of **linear** RGB 0..1 as returned by the preview path; they convert to
sRGB internally where the definition calls for encoded values.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import effects as fx
from .audio import AudioAnalysis, AudioSnapshot, synth_block
from .compositor import Compositor
from .storage import Store

# --------------------------------------------------------------------------- luminance helpers

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=float)


def _to_srgb(rgb: np.ndarray) -> np.ndarray:
    return fx.linear_to_srgb(np.asarray(rgb, dtype=float))


def _luma(rgb: np.ndarray) -> np.ndarray:
    """sRGB-encoded luminance (Rec.709 weights) for linear RGB input -> (N,)."""
    return _to_srgb(rgb) @ _LUMA


# --------------------------------------------------------------------------- layouts


@dataclass
class FixtureInfo:
    """Geometry metadata kept alongside a layout for drawing contact sheets."""

    id: str
    name: str
    kind: str  # "strip" | "matrix" | "ring" | "point" | "polyline"
    pixels: int
    world: np.ndarray  # (N,3) world positions ordered by wire index
    rows: int = 1
    cols: int = 1
    # For single-emitter fixtures: drawing position (world) and size hint.
    point_world: np.ndarray | None = None


@dataclass
class Layout:
    """A tiny installation in a temporary store plus the Compositor that renders it."""

    name: str
    label: str
    store: Store
    compositor: Compositor
    fixtures: list[FixtureInfo] = field(default_factory=list)
    space_bounds: tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (np.zeros(3), np.ones(3)))
    meta: dict[str, Any] = field(default_factory=dict)

    def fixture_ids(self) -> list[str]:
        return [f.id for f in self.fixtures]

    def close(self) -> None:
        try:
            self.store.close()
        finally:
            shutil.rmtree(Path(self.store.db_path).parent, ignore_errors=True)


def _new_store() -> Store:
    tmp = tempfile.mkdtemp(prefix="chromaflow-ve-")
    # Layout stores hold only geometry; skipping preset seeding keeps layout builds instant.
    store = Store(Path(tmp) / "visual-eval.db", seed_presets=False)
    # Throwaway database: skip fsync so building a layout takes milliseconds on slow disks.
    try:
        store._conn.execute("PRAGMA synchronous=OFF")
    except Exception:  # noqa: BLE001 - only a speed-up
        pass
    return store


class _Builder:
    """Accumulates devices/fixtures/placements in a store and records drawing metadata."""

    def __init__(self, name: str, label: str, *, width: float, height: float, depth: float,
                 coordinate_mode: str = "group") -> None:
        self.store = _new_store()
        self.name = name
        self.label = label
        self.coordinate_mode = coordinate_mode
        self.store.put("spaces", {
            "id": "room", "name": "Room", "width": width, "height": height, "depth": depth,
        })
        self.fixtures: list[FixtureInfo] = []
        self._dev = 0
        self._bounds_lo = np.array([0.0, 0.0, 0.0])
        self._bounds_hi = np.array([width, height, depth])

    def _add_fixture(self, fid: str, name: str, profile: str, pixel_count: int, role: str,
                     position: list[float], geometry: dict[str, Any], *,
                     rotation: list[float] | None = None,
                     coverage: dict[str, Any] | None = None,
                     kind: str | None = None, rows: int = 1, cols: int = 1) -> FixtureInfo:
        did = f"dev-{self._dev}"
        self._dev += 1
        self.store.put("devices", {
            "id": did, "name": did, "protocol": "ddp", "host": "127.0.0.1",
            "port": 4000 + self._dev, "pixel_count": max(1, pixel_count), "output_enabled": False,
        })
        self.store.put("fixtures", {
            "id": fid, "name": name, "device_id": did, "profile": profile,
            "pixel_count": pixel_count, "role": role,
        })
        placement: dict[str, Any] = {
            "id": f"pl-{fid}", "fixture_id": fid, "space_id": "room",
            "position": [float(c) for c in position],
            "rotation": [float(c) for c in (rotation or [0.0, 0.0, 0.0])],
            "geometry": geometry,
        }
        if coverage:
            placement["coverage"] = coverage
        self.store.put("placements", placement)
        space = self.store.get("spaces", "room")
        fixture = self.store.get("fixtures", fid)
        from . import geometry as geo
        world = geo.placement_world_points(placement, pixel_count, space,
                                           reverse_wire=bool(fixture.get("reverse")))
        gtype = geometry.get("type", "strip")
        k = kind or {"point": "point", "matrix": "matrix", "ring": "ring",
                     "polyline": "polyline"}.get(gtype, "strip")
        info = FixtureInfo(
            id=fid, name=name, kind=k, pixels=pixel_count, world=world, rows=rows, cols=cols,
            point_world=world.mean(axis=0) if k == "point" else None,
        )
        self.fixtures.append(info)
        return info

    def finish(self) -> Layout:
        members = [{"fixture_id": f.id} for f in self.fixtures]
        self.store.put("groups", {"id": "all", "name": "All fixtures", "members": members})
        comp = Compositor(self.store)
        return Layout(
            name=self.name, label=self.label, store=self.store, compositor=comp,
            fixtures=list(self.fixtures),
            space_bounds=(self._bounds_lo, self._bounds_hi),
        )


def _build_single_rgb() -> Layout:
    """One placed point emitter (role emitter) in a small room."""
    b = _Builder("single-rgb", "Single RGB emitter", width=4.0, height=3.0, depth=4.0,
                 coordinate_mode="fixture")
    b._add_fixture(
        "emitter", "Emitter", "point-rgb", 1, "emitter", [2.0, 1.6, 2.0],
        {"type": "point"},
        coverage={"center": [2.0, 2.0, 2.0], "size": [1.5, 0.2, 1.5], "sampling": "center"},
        kind="point",
    )
    return b.finish()


def _build_ambient_points() -> Layout:
    """Four independently positioned ambient wash fixtures around a room."""
    b = _Builder("ambient-points", "Four ambient wash points", width=5.0, height=3.0, depth=4.0,
                 coordinate_mode="group")
    spots = [
        ("wash-a", "Wash A", [0.8, 2.6, 0.8]),
        ("wash-b", "Wash B", [4.2, 2.6, 0.8]),
        ("wash-c", "Wash C", [0.8, 2.6, 3.2]),
        ("wash-d", "Wash D", [4.2, 2.6, 3.2]),
    ]
    for fid, name, pos in spots:
        b._add_fixture(
            fid, name, "point-rgb", 1, "wash", pos, {"type": "point"},
            coverage={"center": [pos[0], 0.1, pos[2]], "size": [1.8, 0.1, 1.8], "sampling": "area"},
            kind="point",
        )
    return b.finish()


def _build_horizontal_strip() -> Layout:
    b = _Builder("horizontal-strip", "Horizontal 48-px strip", width=5.0, height=3.0, depth=4.0,
                 coordinate_mode="group")
    b._add_fixture(
        "strip-h", "Strip H", "pixel-rgb", 48, "addressable", [2.5, 1.5, 2.0],
        {"type": "strip", "length": 3.6}, kind="strip",
    )
    return b.finish()


def _build_vertical_strip() -> Layout:
    b = _Builder("vertical-strip", "Vertical 48-px strip", width=5.0, height=3.0, depth=4.0,
                 coordinate_mode="group")
    b._add_fixture(
        "strip-v", "Strip V", "pixel-rgb", 48, "addressable", [2.5, 1.5, 2.0],
        {"type": "strip", "length": 2.4}, rotation=[0.0, 0.0, 90.0], kind="strip",
    )
    return b.finish()


def _build_ring() -> Layout:
    b = _Builder("ring", "Ring of 48 px", width=5.0, height=3.0, depth=4.0,
                 coordinate_mode="group")
    b._add_fixture(
        "ring", "Ring", "pixel-rgb", 48, "addressable", [2.5, 1.8, 2.0],
        {"type": "ring", "radius": 1.1, "axis": "y", "start_angle": 0.0, "clockwise": False},
        kind="ring",
    )
    return b.finish()


def _build_matrix() -> Layout:
    b = _Builder("matrix", "Dense 16x16 matrix plane", width=5.0, height=3.0, depth=4.0,
                 coordinate_mode="group")
    b._add_fixture(
        "matrix", "Matrix", "pixel-rgb", 256, "matrix", [2.5, 1.5, 3.9],
        {"type": "matrix", "rows": 16, "cols": 16, "width": 2.4, "height": 2.4,
         "start_corner": "top-left", "order": "row", "serpentine": False, "shape": "plane"},
        kind="matrix", rows=16, cols=16,
    )
    return b.finish()


def _build_sparse_room() -> Layout:
    """Six mixed fixtures spread across x/y/z in a larger room."""
    b = _Builder("sparse-room", "Sparse 3D room (6 mixed fixtures)", width=6.0, height=3.5,
                 depth=5.0, coordinate_mode="world")
    b._add_fixture(
        "ceil-strip", "Ceiling strip", "pixel-rgb", 24, "addressable", [3.0, 3.4, 1.5],
        {"type": "strip", "length": 4.0}, kind="strip",
    )
    b._add_fixture(
        "floor-strip", "Floor strip", "pixel-rgb", 24, "addressable", [3.0, 0.1, 2.5],
        {"type": "strip", "length": 4.0}, kind="strip",
    )
    b._add_fixture(
        "back-wall", "Back wall", "pixel-rgb", 144, "matrix", [3.0, 1.8, 4.95],
        {"type": "matrix", "rows": 12, "cols": 12, "width": 3.0, "height": 2.6,
         "start_corner": "top-left", "order": "row", "serpentine": True, "shape": "plane"},
        kind="matrix", rows=12, cols=12,
    )
    b._add_fixture(
        "left-emitter", "Left emitter", "point-rgb", 1, "emitter", [0.4, 2.6, 2.5],
        {"type": "point"},
        coverage={"center": [0.4, 1.5, 2.5], "size": [0.6, 2.0, 2.0], "sampling": "center"},
        kind="point",
    )
    b._add_fixture(
        "right-wash", "Right wash", "point-rgb", 1, "wash", [5.6, 2.8, 2.5],
        {"type": "point"},
        coverage={"center": [5.7, 1.2, 2.5], "size": [0.5, 2.4, 2.4], "sampling": "area"},
        kind="point",
    )
    b._add_fixture(
        "floor-ring", "Floor ring", "pixel-rgb", 32, "addressable", [3.0, 0.2, 2.5],
        {"type": "ring", "radius": 0.9, "axis": "y", "start_angle": 0.0, "clockwise": False},
        kind="ring",
    )
    return b.finish()


def _build_heterogeneous() -> Layout:
    """Matrix + strips + emitters + wash points together in one room."""
    b = _Builder("heterogeneous", "Heterogeneous installation", width=6.0, height=3.2,
                 depth=4.5, coordinate_mode="group")
    b._add_fixture(
        "matrix", "Wall matrix", "pixel-rgb", 128, "matrix", [3.0, 1.8, 4.45],
        {"type": "matrix", "rows": 8, "cols": 16, "width": 3.2, "height": 1.6,
         "start_corner": "top-left", "order": "row", "serpentine": True, "shape": "plane"},
        kind="matrix", rows=8, cols=16,
    )
    b._add_fixture(
        "edge-strip", "Left edge strip", "pixel-rgb", 48, "addressable", [0.6, 1.6, 4.4],
        {"type": "strip", "length": 2.8}, rotation=[0.0, 0.0, 90.0], kind="strip",
    )
    b._add_fixture(
        "top-strip", "Top strip", "pixel-rgb", 48, "addressable", [3.0, 3.1, 1.0],
        {"type": "strip", "length": 4.0}, kind="strip",
    )
    b._add_fixture(
        "center-emitter", "Centre emitter", "point-rgb", 1, "emitter", [3.0, 2.2, 2.0],
        {"type": "point"}, kind="point",
    )
    b._add_fixture(
        "corner-wash", "Corner wash", "point-rgb", 1, "wash", [0.8, 2.9, 0.8],
        {"type": "point"},
        coverage={"center": [1.2, 0.3, 1.2], "size": [1.6, 0.3, 1.6], "sampling": "area"},
        kind="point",
    )
    b._add_fixture(
        "floor-poly", "Floor polyline", "pixel-rgb", 48, "addressable", [0.0, 0.05, 0.0],
        {"type": "polyline", "points": [[0.8, 0.0, 3.8], [3.0, 0.0, 0.6], [5.2, 0.0, 3.8]]},
        kind="polyline",
    )
    return b.finish()


_LAYOUT_BUILDERS: dict[str, tuple[str, Any]] = {
    "single-rgb": ("Single RGB emitter", _build_single_rgb),
    "ambient-points": ("Four ambient wash points", _build_ambient_points),
    "horizontal-strip": ("Horizontal 48-px strip", _build_horizontal_strip),
    "vertical-strip": ("Vertical 48-px strip", _build_vertical_strip),
    "ring": ("Ring of 48 px", _build_ring),
    "matrix": ("Dense 16x16 matrix plane", _build_matrix),
    "sparse-room": ("Sparse 3D room (6 mixed fixtures)", _build_sparse_room),
    "heterogeneous": ("Heterogeneous installation", _build_heterogeneous),
}
LAYOUT_NAMES: tuple[str, ...] = tuple(_LAYOUT_BUILDERS)

# Layouts used by the CLI when ``--layouts all`` (or the default): a balanced cross-section
# (the heterogeneous one includes matrix + strips + emitters + wash + polyline in one pass).
DEFAULT_LAYOUTS: tuple[str, ...] = ("heterogeneous", "matrix", "horizontal-strip", "sparse-room")
ALL_LAYOUTS: tuple[str, ...] = LAYOUT_NAMES


def build_layout(name: str) -> Layout:
    """Construct one named layout in a fresh temporary store."""
    if name not in _LAYOUT_BUILDERS:
        raise KeyError(f"unknown layout {name!r}; expected one of {LAYOUT_NAMES}")
    _label, builder = _LAYOUT_BUILDERS[name]
    return builder()


# Effects sampled by the CLI when ``--effects all`` is not passed. Kept short so a smoke run is
# fast; ``all`` runs every built-in preset.
DEFAULT_EFFECTS: tuple[str, ...] = (
    "gradient", "fire", "embers", "aurora_curtains", "plasma", "fireworks", "spectrum_bars",
)


# --------------------------------------------------------------------------- rendering


def _effect_doc(effect: str | dict[str, Any]) -> dict[str, Any]:
    """Resolve an effect id (generator, ``preset-...`` or built-in preset) to an effect dict."""
    if isinstance(effect, dict):
        return effect
    if effect in fx.GENERATORS:
        gen = fx.GENERATORS[effect]
        params = {s["name"]: s["default"] for s in gen.params}
        layer: dict[str, Any] = {"type": effect, "params": params}
        if gen.palette_default:
            layer["palette"] = fx.default_palette(gen.palette_default)
        return {"id": effect, "name": gen.label, "coordinate_mode": "group",
                "loop_duration": 10.0, "layers": [layer]}
    for preset in fx.preset_effects():
        if preset["id"] == effect or preset["name"] == effect:
            return preset
    raise KeyError(f"unknown effect {effect!r} (not a generator or built-in preset)")


def _render_one(layout: Layout, effect: dict[str, Any], t: float,
                audio: AudioSnapshot | None) -> dict[str, np.ndarray]:
    """Render one frame; returns fixture_id -> linear RGB (pixel_count, 3) bytes-order.

    Uses the public preview path (``pixels`` are sRGB bytes in 0..255), converts back to linear
    so the metric definitions can encode where they need to.
    """
    out = layout.compositor.render_effect_isolated(effect, None, float(t), audio)
    pixels = out.get("pixels", {})
    frames: dict[str, np.ndarray] = {}
    for fid, rows in pixels.items():
        arr = np.asarray(rows, dtype=float) / 255.0
        frames[fid] = fx.srgb_to_linear(arr)
    return frames


def render_frames(effect: str | dict[str, Any], layouts: list[Layout] | Layout,
                  times: list[float] | np.ndarray,
                  audio: AudioSnapshot | list[AudioSnapshot] | None = None,
                  *, timings: list[float] | None = None
                  ) -> dict[str, dict[str, list[np.ndarray]]]:
    """Render an effect on one or more layouts at the given times.

    Returns ``layout_name -> fixture_id -> list[frame]`` where each frame is ``(N, 3)`` linear
    RGB 0..1 ordered by fixture wire index. ``audio`` may be one snapshot reused for every
    frame or a list aligned with ``times``. ``timings`` (optional list) receives the per-frame
    render time in milliseconds (``render_effect_isolated`` incl. preview encoding).
    """
    effect_doc = _effect_doc(effect)
    single = isinstance(layouts, Layout)
    layouts_list = [layouts] if single else list(layouts)
    times_list = [float(t) for t in times]
    if isinstance(audio, (list, tuple)):
        audios = list(audio)
        if len(audios) != len(times_list):
            raise ValueError("audio list must match the number of times")
    else:
        audios = [audio] * len(times_list)
    result: dict[str, dict[str, list[np.ndarray]]] = {}
    for layout in layouts_list:
        per_fixture: dict[str, list[np.ndarray]] = {f.id: [] for f in layout.fixtures}
        for t, snap in zip(times_list, audios, strict=True):
            t0 = time.perf_counter()
            frame = _render_one(layout, effect_doc, t, snap)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if timings is not None:
                timings.append(dt_ms)
            for fid in per_fixture:
                arr = frame.get(fid)
                if arr is None:
                    arr = np.zeros((layout_fixture(layout, fid).pixels, 3))
                per_fixture[fid].append(arr)
        result[layout.name] = per_fixture
    return result


def layout_fixture(layout: Layout, fid: str) -> FixtureInfo:
    for f in layout.fixtures:
        if f.id == fid:
            return f
    raise KeyError(fid)


# --------------------------------------------------------------------------- metrics (pure)

_LIT_THRESHOLD = 0.08  # encoded luminance above which a pixel/fixture counts as "lit"


def _frames_per_fixture(frames: dict[str, list[np.ndarray]]) -> list[np.ndarray]:
    """Stack a fixture's frames to (T, N, 3); fixtures may have different pixel counts."""
    out = []
    for fid in sorted(frames):
        fl = frames[fid]
        if not fl:
            continue
        out.append((fid, np.stack([np.asarray(f, dtype=float) for f in fl], axis=0)))
    return out


def _stack_all(frames: dict[str, list[np.ndarray]]) -> np.ndarray:
    """(T, sum_N, 3) sRGB-encoded colours concatenating all fixtures (time count must match)."""
    series = _frames_per_fixture(frames)
    if not series:
        return np.zeros((0, 0, 3))
    return _to_srgb(np.concatenate([arr for _fid, arr in series], axis=1))


def spatial_contrast(frames: dict[str, list[np.ndarray]]) -> float:
    """Mean over frames of the per-frame luminance std (all fixture pixels pooled)."""
    arr = _stack_all(frames)
    if arr.size == 0:
        return 0.0
    lum = arr @ _LUMA  # already sRGB-encoded by _stack_all
    if lum.shape[1] < 2:
        return 0.0
    return float(np.mean(np.std(lum, axis=1)))


def temporal_contrast(frames: dict[str, list[np.ndarray]]) -> float:
    """Mean over pixels of the luminance std over time."""
    arr = _stack_all(frames)
    if arr.size == 0 or arr.shape[0] < 2:
        return 0.0
    lum = arr @ _LUMA
    return float(np.mean(np.std(lum, axis=0)))


def saturation(frames: dict[str, list[np.ndarray]]) -> float:
    """Mean HSV saturation of the sRGB-encoded pixels, weighted by sRGB luminance."""
    arr = _stack_all(frames)
    if arr.size == 0:
        return 0.0
    srgb = arr
    mx = srgb.max(axis=-1)
    mn = srgb.min(axis=-1)
    sat = np.where(mx > 1e-9, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    w = srgb @ _LUMA
    wsum = float(w.sum())
    if wsum <= 1e-12:
        return 0.0
    return float((sat * w).sum() / wsum)


def highlight_clipping(frames: dict[str, list[np.ndarray]]) -> float:
    """Fraction of sRGB-encoded pixels whose brightest channel exceeds 0.99."""
    arr = _stack_all(frames)
    if arr.size == 0:
        return 0.0
    return float((arr.max(axis=-1) > 0.99).mean())


def motion_delta(frames: dict[str, list[np.ndarray]]) -> float:
    """Mean absolute luminance difference between consecutive frames (all fixture pixels)."""
    arr = _stack_all(frames)
    if arr.size == 0 or arr.shape[0] < 2:
        return 0.0
    lum = arr @ _LUMA
    return float(np.abs(np.diff(lum, axis=0)).mean())


_DISCONTINUITY_FLOOR = 0.02  # luminance floor for the median-step denominator
_DISCONTINUITY_REF = 0.15  # a single-frame mean-luminance jump above which a step reads as a cut


def discontinuity_score(frames: dict[str, list[np.ndarray]]) -> float:
    """Largest single-step jump in mean luminance relative to the median step.

    The score is the larger of ``max_step / median_step`` (an isolated flash/seam among smooth
    frames) and ``max_step / _DISCONTINUITY_REF`` (every step is a big jump, as in a frame-to-frame
    flicker): a smooth animation stays near 1, a flash or alternating flicker scores well above it.
    """
    arr = _stack_all(frames)
    if arr.size == 0 or arr.shape[0] < 3:
        return 0.0
    lum = arr @ _LUMA
    mean_l = lum.mean(axis=1)
    steps = np.abs(np.diff(mean_l))
    med = float(np.median(steps))
    mx = float(np.max(steps))
    if mx <= 1e-12:
        return 0.0
    return float(max(mx / max(med, _DISCONTINUITY_FLOOR), mx / _DISCONTINUITY_REF))


def motion_coherence(frames: dict[str, list[np.ndarray]]) -> float:
    """Mean spatial correlation between successive frame differences (per fixture pooled).

    Moving structure has positively correlated frame-to-frame differences; flashing or random
    noise flicker has ~0 or negative correlation. Returns 0 when there are fewer than 2 frames.
    """
    arr = _stack_all(frames)
    if arr.size == 0 or arr.shape[0] < 3:
        return 0.0
    lum = arr @ _LUMA  # (T, N)
    diffs = np.diff(lum, axis=0)  # (T-1, N)
    corrs = []
    for i in range(len(diffs) - 1):
        a, b = diffs[i], diffs[i + 1]
        sa, sb = float(a.std()), float(b.std())
        if sa < 1e-9 or sb < 1e-9:
            continue
        c = float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))
        corrs.append(c)
    if not corrs:
        return 0.0
    return float(np.mean(corrs))


def fixture_coverage(frames: dict[str, list[np.ndarray]], threshold: float = _LIT_THRESHOLD
                     ) -> dict[str, float]:
    """Fraction of fixtures and of pixels that are lit above ``threshold`` (sRGB luminance).

    Returns ``{"fixture_fraction", "pixel_fraction"}``.
    """
    series = _frames_per_fixture(frames)
    if not series:
        return {"fixture_fraction": 0.0, "pixel_fraction": 0.0}
    lit_fixtures = 0
    lit_pixels = 0
    total_pixels = 0
    for _fid, arr in series:
        lum = _to_srgb(arr) @ _LUMA  # (T, N)
        any_lit = lum.max(axis=0) > threshold  # pixel lit in any frame
        if bool(any_lit.any()):
            lit_fixtures += 1
        lit_pixels += int(any_lit.sum())
        total_pixels += int(any_lit.size)
    return {
        "fixture_fraction": float(lit_fixtures / len(series)),
        "pixel_fraction": float(lit_pixels / max(total_pixels, 1)),
    }


def compute_metrics(frames: dict[str, list[np.ndarray]],
                    timings: list[float] | None = None) -> dict[str, Any]:
    """All pure metrics for one (effect, layout) render."""
    out: dict[str, Any] = {
        "spatial_contrast": spatial_contrast(frames),
        "temporal_contrast": temporal_contrast(frames),
        "saturation": saturation(frames),
        "highlight_clipping": highlight_clipping(frames),
        "motion_delta": motion_delta(frames),
        "discontinuity_score": discontinuity_score(frames),
        "motion_coherence": motion_coherence(frames),
    }
    cov = fixture_coverage(frames)
    out["fixture_coverage"] = cov["fixture_fraction"]
    out["pixel_coverage"] = cov["pixel_fraction"]
    out["render_ms"] = float(np.mean(timings)) if timings else 0.0
    return out


# --------------------------------------------------------------------------- audio correlation


def _pulse_snapshots(n_frames: int, fps: float) -> list[AudioSnapshot]:
    """A synthetic 120 BPM 'music' snapshot at each frame time (deterministic)."""
    sr = 44100
    block = 980  # ~22 ms blocks, as the analyzer consumes live blocks
    core = AudioAnalysis(sr)
    snaps: list[AudioSnapshot] = []
    total = max(1, int(round(n_frames / max(fps, 1e-3) * sr / block)))
    pos = 0
    for _ in range(total):
        snaps.append(core.process(synth_block("music", pos, block, sr, bpm=120.0)))
        pos += block
    idx = np.linspace(0, len(snaps) - 1, n_frames).round().astype(int)
    return [snaps[int(i)] for i in idx]


def audio_correlation(effect: str | dict[str, Any], layout: Layout,
                      times: list[float] | np.ndarray) -> float | None:
    """Pearson correlation between frame mean luminance and audio energy over ``times``.

    Renders the effect twice: once with a synthetic pulsing music snapshot at each time and once
    with silence. Correlates mean luminance (the audio render) against snapshot level. Returns
    ``None`` when there is no variation in either signal (cannot define a correlation).
    """
    times_list = [float(t) for t in times]
    if len(times_list) < 3:
        return None
    snaps = _pulse_snapshots(len(times_list), fps=8.0)
    effect_doc = _effect_doc(effect)
    lum = []
    energy = []
    for t, snap in zip(times_list, snaps, strict=True):
        frame = _render_one(layout, effect_doc, t, snap)
        mean_l = float(np.mean([_luma(v).mean() for v in frame.values() if len(v)]))
        lum.append(mean_l)
        energy.append(float(snap.level))
    lum_arr = np.asarray(lum)
    en_arr = np.asarray(energy)
    if lum_arr.std() < 1e-12 or en_arr.std() < 1e-12:
        return None
    return float(np.corrcoef(lum_arr, en_arr)[0, 1])


# --------------------------------------------------------------------------- drawing

_BG = (12, 12, 16)
_GRID = (24, 26, 34)
_LABEL = (210, 214, 224)
_MUTED = (130, 138, 152)


def _rgb_u8(linear_rgb: np.ndarray) -> tuple[int, int, int]:
    srgb = _to_srgb(np.asarray(linear_rgb, dtype=float))
    r, g, b = np.clip(np.rint(srgb * 255.0), 0, 255).astype(int)
    return int(r), int(g), int(b)


def _scale_up(rgb: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """Boost dark colours slightly for legibility on the sheet (never changes hue)."""
    if gain == 1.0:
        return rgb
    return np.clip(np.asarray(rgb, dtype=float) * gain, 0.0, 1.0)


def _draw_layout_canvas(layout: Layout, frame: dict[str, np.ndarray], width: int,
                        height: int) -> np.ndarray:
    """Render one frame into an (H, W, 3) uint8 canvas using Pillow ImageDraw.

    Geometry is projected top-down for room layouts (x right, z down, y used for a vertical
    hint) or drawn as an explicit shape: strips as polylines of coloured pixels, matrices as a
    2D grid, rings/polylines as point sequences, points as large soft squares.
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)

    lo, hi = layout.space_bounds
    extent = max(float(np.max(hi - lo)), 1e-6)
    # Top-down projection (x -> horizontal, z -> vertical). Pad for labels.
    pad = 10
    label_h = 14
    cw = width - 2 * pad
    ch = height - 2 * pad - label_h

    if not layout.fixtures:
        return np.asarray(img, dtype=np.uint8)

    def top_down(world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.atleast_2d(np.asarray(world, dtype=float))
        nx = (w[:, 0] - lo[0]) / extent
        nz = (w[:, 2] - lo[2]) / extent
        return pad + np.clip(nx, 0.0, 1.0) * cw, pad + np.clip(nz, 0.0, 1.0) * ch

    # Subtle grid for readability.
    for gx in range(0, 5):
        px = pad + gx / 4.0 * cw
        draw.line([(px, pad), (px, pad + ch)], fill=_GRID, width=1)
    for gz in range(0, 5):
        py = pad + gz / 4.0 * ch
        draw.line([(pad, py), (pad + cw, py)], fill=_GRID, width=1)

    pending_labels: list[tuple[float, float, str]] = []
    for fi in layout.fixtures:
        pixels = np.asarray(frame.get(fi.id, np.zeros((fi.pixels, 3))), dtype=float)
        if fi.kind == "matrix":
            # Draw the 2D matrix grid as a large readable rectangle centred on its projected spot.
            rows, cols = max(fi.rows, 1), max(fi.cols, 1)
            span_w = cw * 0.40
            cell_w = max(2.0, span_w / cols)
            cell_h = max(1.6, cell_w * 0.85)
            ox_arr, oy_arr = top_down(fi.world.mean(axis=0, keepdims=True))
            ox = min(max(float(ox_arr[0]) - cols * cell_w / 2.0, pad), pad + cw - cols * cell_w)
            oy = min(max(float(oy_arr[0]) - rows * cell_h / 2.0, pad), pad + ch - rows * cell_h)
            for idx in range(min(fi.pixels, rows * cols)):
                r_i, c_i = divmod(idx, cols)
                # Wiring may be serpentine; the grid still shows the coloured cells by wire index.
                x0 = ox + c_i * cell_w
                y0 = oy + r_i * cell_h
                color = _rgb_u8(_scale_up(pixels[idx], 1.15))
                draw.rectangle([x0, y0, x0 + cell_w - 0.6, y0 + cell_h - 0.6], fill=color)
            pending_labels.append((ox, oy + rows * cell_h + 2, fi.id))
        elif fi.kind == "point":
            world = fi.point_world if fi.point_world is not None else fi.world.mean(axis=0)
            px_arr, py_arr = top_down(world[None, :])
            x, y = float(px_arr[0]), float(py_arr[0])
            col = _rgb_u8(_scale_up(pixels[0], 1.15))
            sz = 22
            # Soft halo: concentric squares (ImageDraw has no alpha here) from dark to bright.
            halo = tuple(int(c * 0.28) for c in col)
            draw.rectangle([x - sz, y - sz, x + sz, y + sz], fill=halo)
            mid = tuple(int(c * 0.6) for c in col)
            draw.rectangle([x - sz * 0.6, y - sz * 0.6, x + sz * 0.6, y + sz * 0.6], fill=mid)
            draw.rectangle([x - 6, y - 6, x + 6, y + 6], fill=col)
            pending_labels.append((x - sz, y + sz + 2, fi.id))
        else:
            # Strips, rings, polylines: coloured pixel dots along the projected world shape.
            xs, ys = top_down(fi.world)
            npts = len(xs)
            radius = 3 if npts <= 60 else 2
            for i in range(npts):
                col = _rgb_u8(_scale_up(pixels[min(i, len(pixels) - 1)], 1.15))
                draw.ellipse([xs[i] - radius, ys[i] - radius, xs[i] + radius, ys[i] + radius],
                             fill=col)
            pending_labels.append((float(xs.mean()) - 12, float(ys.max()) + 3, fi.id))
    for ax, ay, text in pending_labels:
        ty = min(max(ay, pad + 2), pad + ch - 12)
        tx = min(max(ax, pad), pad + cw - 8 * len(text))
        draw.rectangle([tx - 1, ty - 1, tx + 6 * len(text) + 2, ty + 11], fill=_BG)
        draw.text((tx, ty), text, fill=_LABEL)
    return np.asarray(img, dtype=np.uint8)


def render_layout_image(frames_by_fixture: dict[str, list[np.ndarray]], layout: Layout,
                        out_size: tuple[int, int] = (480, 320),
                        index: int | None = None) -> np.ndarray:
    """Render one frame (or frame ``index``) of the given layout into an RGB uint8 image."""
    frame: dict[str, np.ndarray] = {}
    for fi in layout.fixtures:
        fl = frames_by_fixture.get(fi.id)
        if fl:
            k = 0 if index is None else max(0, min(len(fl) - 1, index))
            frame[fi.id] = fl[k]
    return _draw_layout_canvas(layout, frame, out_size[0], out_size[1])


def _write_image(path: Path, img: np.ndarray) -> None:
    """Write an RGB uint8 image as PNG (Pillow) or PPM (fallback when Pillow is missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
        return
    except Exception:  # noqa: BLE001 - Pillow absent or broken: fall back to PPM
        pass
    if path.suffix.lower() == ".png":
        ppm = path.with_suffix(".ppm")
    else:
        ppm = path
    h, w, _ = img.shape
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    ppm.write_bytes(header + img.tobytes())


def compose_contact_sheet(layouts: list[Layout], renders: dict[str, dict[str, list[np.ndarray]]],
                          size: tuple[int, int] = (480, 320),
                          frames: int | None = None) -> np.ndarray:
    """Assemble a grid: rows = layouts, columns = time frames, labelled."""
    n_layouts = len(layouts)
    n_frames = frames or max((len(v) for r in renders.values() for v in r.values()), default=1)
    cw, ch = size
    title_h = 20
    gap = 6
    sheet = np.full((title_h + n_layouts * (ch + gap), n_frames * (cw + gap), 3), _BG,
                    dtype=np.uint8)
    for r, layout in enumerate(layouts):
        render = renders.get(layout.name, {})
        y0 = title_h + r * (ch + gap)
        for c in range(n_frames):
            img = render_layout_image(render, layout, (cw, ch), index=c)
            x0 = c * (cw + gap)
            sheet[y0:y0 + ch, x0:x0 + cw] = img[:ch, :cw]
    # Labels via Pillow (optional): overlay the layout names on the left edge.
    try:
        from PIL import Image, ImageDraw
        pil = Image.fromarray(sheet)
        draw = ImageDraw.Draw(pil)
        for r, layout in enumerate(layouts):
            y0 = title_h + r * (ch + gap)
            draw.rectangle([0, y0 + ch - 16, 140, y0 + ch], fill=_BG)
            draw.text((4, y0 + ch - 14), layout.name, fill=_LABEL)
        sheet = np.asarray(pil, dtype=np.uint8)
    except Exception:  # noqa: BLE001
        pass
    return sheet


# --------------------------------------------------------------------------- CLI runner


def _times(frames: int, fps: float) -> list[float]:
    return [i / max(float(fps), 1e-6) for i in range(max(1, int(frames)))]


def evaluate(effects: list[str], layout_names: list[str], *, frames: int = 5, fps: float = 8.0,
             out_dir: str | Path | None = None, width: int = 160,
             include_audio: bool = True) -> dict[str, Any]:
    """Evaluate a list of effect ids across layouts; optionally write sheets + metrics."""
    times = _times(frames, fps)
    out_path = Path(out_dir) if out_dir else None
    summary: dict[str, Any] = {
        "frames": int(frames), "fps": float(fps), "width": int(width),
        "times": times, "effects": {},
    }
    layout_objs = {lname: build_layout(lname) for lname in layout_names}
    try:
        for eff in effects:
            effect_doc = _effect_doc(eff)
            eff_key = effect_doc.get("id", eff) if isinstance(effect_doc, dict) else eff
            result: dict[str, Any] = {"name": effect_doc.get("name", eff), "layouts": {}}
            for lname in layout_names:
                layout = layout_objs[lname]
                timings: list[float] = []
                renders = render_frames(effect_doc, layout, times, timings=timings)
                frames_for_layout = renders[layout.name]
                metrics = compute_metrics(frames_for_layout, timings)
                if include_audio:
                    corr = audio_correlation(effect_doc, layout, times)
                    metrics["audio_correlation"] = corr
                result["layouts"][lname] = metrics
                if out_path is not None:
                    sheet = compose_contact_sheet(
                        [layout], {layout.name: frames_for_layout}, (width, max(60, int(width * 0.62))),
                        frames=frames)
                    _write_image(out_path / eff_key / f"{lname}.png", sheet)
            summary["effects"][eff_key] = result
    finally:
        for layout in layout_objs.values():
            layout.close()
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_path / "summary.md").write_text(format_summary(summary), encoding="utf-8")
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Compact Markdown table of the key metrics across (effect, layout)."""
    lines = [
        "# ChromaFlow visual evaluation",
        "",
        f"{summary['frames']} frames at {summary['fps']} fps, width {summary['width']} px.",
        "",
        "| Effect | Layout | Spatial | Temporal | Saturation | Clip | Motion | Disc. | Coherence | Fixture | Pixels | ms/frame | Audio r |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for eff, data in summary["effects"].items():
        for lname, m in data["layouts"].items():
            corr = m.get("audio_correlation")
            corr_s = "–" if corr is None else f"{corr:.2f}"
            lines.append(
                f"| {eff} | {lname} | {m['spatial_contrast']:.3f} | {m['temporal_contrast']:.3f} | "
                f"{m['saturation']:.2f} | {m['highlight_clipping']:.3f} | {m['motion_delta']:.3f} | "
                f"{m['discontinuity_score']:.2f} | {m['motion_coherence']:.2f} | "
                f"{m['fixture_coverage']:.2f} | {m['pixel_coverage']:.2f} | "
                f"{m['render_ms']:.2f} | {corr_s} |"
            )
    lines.append("")
    return "\n".join(lines)


def _cli_effects(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return [p["id"] for p in fx.preset_effects()]
    return [e.strip() for e in value.split(",") if e.strip()]


def _cli_layouts(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(ALL_LAYOUTS)
    out = [x.strip() for x in value.split(",") if x.strip()]
    for name in out:
        if name not in _LAYOUT_BUILDERS:
            raise SystemExit(f"unknown layout {name!r}; expected one of {ALL_LAYOUTS}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chromaflow.visual_eval",
        description="Render ChromaFlow effects on fixed layouts and write contact sheets + metrics.")
    parser.add_argument("--out", default="visual_eval_out", help="output directory for sheets + metrics")
    parser.add_argument("--effects", default=",".join(DEFAULT_EFFECTS),
                        help="comma-separated generator/preset ids, or 'all' for every built-in preset")
    parser.add_argument("--presets", action="store_true", help="evaluate every built-in preset")
    parser.add_argument("--layouts", default=",".join(DEFAULT_LAYOUTS),
                        help="comma-separated layout names, or 'all'")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--no-audio", action="store_true", help="skip the audio-correlation probe")
    args = parser.parse_args(argv)

    if args.presets:
        effects = [p["id"] for p in fx.preset_effects()]
    else:
        effects = _cli_effects(args.effects)
    layouts = _cli_layouts(args.layouts)
    summary = evaluate(effects, layouts, frames=args.frames, fps=args.fps, out_dir=args.out,
                       width=args.width, include_audio=not args.no_audio)
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
