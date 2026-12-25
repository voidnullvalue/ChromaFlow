"""Scene compositing: targets, coordinate modes, overlap priority and encoding.

Deterministic rules:
  * Assignments are applied in (priority ascending, list order) sequence.
  * A later assignment replaces the color of every pixel it targets.
  * Pixels not targeted by any assignment render black for the device.
  * Effects return linear-light RGB; blending, brightness and calibration are
    linear until sRGB encoding in the device encoder.
  * Coordinate modes (all use one uniform physical scale per axis set, preserving aspect):
      - ``fixture``: each fixture is normalized against its own full world points,
        so every fixture fills its long axis regardless of which subset a group selects.
      - ``group``: normalized against the union of the room/world bounds of the rooms
        holding the group's fixtures (adding/removing a fixture does not change the scale
        or velocity). Falls back to the targeted points' bounds when nothing is placed.
      - ``world``: normalized against the union of all rooms' bounds, so effects flow
        continuously from room to room.
  * Fixture roles (see ``capabilities.py``) decide aggregation: only ``wash`` and
    ``projector`` average a projected coverage area; other single-emitter roles sample the
    coverage centre so spatial effects keep a distinct color.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import effects as fx
from . import geometry as geo
from .audio import SILENT, AudioSnapshot
from .capabilities import fixture_capabilities
from .media import MediaLibrary

BPP = {"RGB": 3, "RGBW": 4}


class CompositorError(ValueError):
    pass


@dataclass
class FixtureTarget:
    fixture_id: str
    wire_indices: np.ndarray  # selected wire pixel indices
    eval_world: np.ndarray  # (K,3) world sample points
    mode: str  # "per_pixel" | "aggregate"
    coords: np.ndarray | None = None  # normalized, filled by build_assignment


@dataclass
class AssignmentTargets:
    assignment_index: int
    effect: dict[str, Any]
    targets: list[FixtureTarget] = field(default_factory=list)
    coords: np.ndarray | None = None  # all targets' coords concatenated (shared cache, read-only)


class Compositor:
    def __init__(self, store, audio_provider: Callable[[], AudioSnapshot] | None = None,
                 media: MediaLibrary | None = None):
        self.store = store
        # Uploaded images / GIFs for ``image`` layers: ``<data-dir>/media`` next to the database.
        db_path = getattr(store, "db_path", None)
        self.media = media if media is not None else (
            MediaLibrary(Path(db_path).parent / "media") if db_path is not None else None)
        # Supplies the current audio snapshot when a caller does not pass one explicitly
        # (previews, ad-hoc renders). ``None`` means "no audio": effects see deterministic silence.
        self.audio_provider = audio_provider
        # key -> (dependency documents, value); see _memo
        self._cache: dict[tuple, tuple[tuple, Any]] = {}

    def current_audio(self, audio: AudioSnapshot | None = None) -> AudioSnapshot:
        """Explicit snapshot wins; otherwise ask the provider; otherwise deterministic silence."""
        if audio is not None:
            return audio
        if self.audio_provider is not None:
            try:
                return self.audio_provider()
            except Exception:  # noqa: BLE001 - audio must never break rendering
                return SILENT
        return SILENT

    def custom_palettes(self) -> dict[str, list[dict[str, Any]]]:
        """Stops of the stored custom palettes (id -> stops); cached until a palette document changes."""
        docs = tuple(self.store.view()["palettes"].values())
        return self._memo(("palettes",), docs, lambda: fx.custom_palette_map(docs))

    # ------------------------------------------------------------------ geometry helpers

    def _memo(self, key: tuple, deps: tuple, build: Callable[[], Any]) -> Any:
        """Cache ``build()`` for as long as every document in ``deps`` is the same object.

        Stored documents are replaced on edit and never mutated, so object identity is an exact
        validity check. (Keying on the store revision was not: a render or preview holding the
        previous view could store old geometry under the new revision, and it stuck.)
        """
        hit = self._cache.get(key)
        if hit is not None and len(hit[0]) == len(deps) and all(a is b for a, b in zip(hit[0], deps, strict=True)):
            return hit[1]
        value = build()
        if len(self._cache) >= 4096:  # entries of deleted entities; rebuilding is cheap
            self._cache.clear()
        self._cache[key] = (deps, value)
        return value

    def geometry_map(self, snapshot: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
        """fixture_id -> placement (read-only documents)."""
        snap = snapshot if snapshot is not None else self.store.view()
        return {p["fixture_id"]: p for p in snap["placements"].values()}

    def fixture_world_points(self, fixture: dict[str, Any], placement: dict[str, Any] | None,
                             space: dict[str, Any] | None) -> np.ndarray:
        """World points ordered by wire index (fixture.reverse already applied)."""
        def build() -> np.ndarray:
            if placement is not None and space is not None:
                return geo.placement_world_points(placement, fixture["pixel_count"], space,
                                                  reverse_wire=fixture["reverse"])
            pts = geo.unplaced_world_points(fixture["pixel_count"])
            if fixture["reverse"] and len(pts) > 1:
                pts = pts[::-1].copy()
            return pts

        return self._memo(("pts", fixture["id"]), (fixture, placement, space), build)

    def coverage_points(self, placement: dict[str, Any], space: dict[str, Any]) -> np.ndarray:
        return self._memo(("cov", placement["id"]), (placement, space),
                          lambda: geo.coverage_sample_points(placement, space))

    def coverage_center(self, placement: dict[str, Any], space: dict[str, Any]) -> np.ndarray:
        return self._memo(("covc", placement["id"]), (placement, space),
                          lambda: geo.coverage_center_world(placement, space))

    def space_bounds(self, space: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        return self._memo(("sbounds", space["id"]), (space,), lambda: geo.space_world_bounds(space))

    def world_bounds(self, spaces: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray] | None:
        """Union world bounds across all rooms for world-coordinate effects."""
        if not spaces:
            return None
        lows: list[np.ndarray] = []
        highs: list[np.ndarray] = []
        for sp in spaces.values():
            lo, hi = self.space_bounds(sp)
            lows.append(lo)
            highs.append(hi)
        return np.min(np.vstack(lows), axis=0), np.max(np.vstack(highs), axis=0)

    # ------------------------------------------------------------------ target building

    def _member_ranges(self, fixture: dict[str, Any], group: dict[str, Any]) -> np.ndarray:
        indices: set[int] = set()
        for m in group["members"]:
            if m["fixture_id"] != fixture["id"]:
                continue
            start = 0 if m.get("start") is None else int(m["start"])
            end = fixture["pixel_count"] if m.get("end") is None else int(m["end"])
            indices.update(range(start, end))
        return np.array(sorted(indices), dtype=int)

    def group_fixture_ids(self, group: dict[str, Any]) -> list[str]:
        seen: list[str] = []
        for m in group["members"]:
            if m["fixture_id"] not in seen:
                seen.append(m["fixture_id"])
        return seen

    def build_assignment(self, assignment: dict[str, Any], assignment_index: int,
                         fixtures: dict[str, dict[str, Any]], placements: dict[str, dict[str, Any]],
                         spaces: dict[str, dict[str, Any]], groups: dict[str, dict[str, Any]],
                         effects: dict[str, dict[str, Any]]) -> AssignmentTargets:
        group = groups.get(assignment["group_id"])
        effect = effects.get(assignment["effect_id"])
        if group is None:
            raise CompositorError(f"missing group {assignment['group_id']}")
        if effect is None:
            raise CompositorError(f"missing effect {assignment['effect_id']}")
        mode = effect.get("coordinate_mode", "group")
        ids = self.group_fixture_ids(group)
        used_places = [placements.get(fid) for fid in ids]
        # Everything the coordinates depend on (world mode uses the bounds of every room).
        deps = (group, *(fixtures.get(fid) for fid in ids), *used_places, *spaces.values())
        targets, coords = self._memo(
            ("asg", group["id"], mode), deps,
            lambda: self._build_targets(group, ids, mode, fixtures, placements, spaces))
        return AssignmentTargets(assignment_index=assignment_index, effect=effect, targets=targets,
                                 coords=coords)

    def _build_targets(self, group: dict[str, Any], ids: list[str], mode: str,
                       fixtures: dict[str, dict[str, Any]], placements: dict[str, dict[str, Any]],
                       spaces: dict[str, dict[str, Any]]) -> tuple[list[FixtureTarget], np.ndarray | None]:
        """Select pixels and compute normalised coordinates for one group in one coordinate mode."""
        targets: list[FixtureTarget] = []
        for fid in ids:
            fixture = fixtures.get(fid)
            if fixture is None:
                raise CompositorError(f"group {group['id']} references missing fixture {fid}")
            selected = self._member_ranges(fixture, group)
            if len(selected) == 0:
                continue
            placement = placements.get(fid)
            space = spaces.get(placement["space_id"]) if placement else None
            full_world = self.fixture_world_points(fixture, placement, space)
            caps = fixture_capabilities(fixture, placement)
            single = bool(caps["single_emitter"])
            cov = placement.get("coverage") if placement else None

            if single and cov and placement is not None and space is not None:
                center = self.coverage_center(placement, space)
                if len(center) == 0:
                    center = full_world[selected]
                if cov.get("sampling", "center") == "area" and caps["area_average"]:
                    # Only wash/projector roles intentionally average a projected zone.
                    eval_world = self.coverage_points(placement, space)
                    mode_fixture = "aggregate"
                    wire_indices = selected[:1]
                else:
                    # All other roles evaluate the effect at the coverage centre (one point).
                    eval_world = center if len(center) else full_world[selected]
                    mode_fixture = "per_pixel"
                    wire_indices = selected
            else:
                eval_world = full_world[selected]
                mode_fixture = "per_pixel"
                wire_indices = selected

            targets.append(FixtureTarget(
                fixture_id=fid,
                wire_indices=np.asarray(wire_indices, dtype=int),
                eval_world=np.asarray(eval_world, dtype=float),
                mode=mode_fixture,
            ))

        if not targets:
            return targets, None

        # All three modes normalize with one uniform physical scale (aspect preserved).
        if mode == "fixture":
            # Each fixture fills its own long axis; independent of group subset selection.
            for t in targets:
                fixture = fixtures[t.fixture_id]
                placement = placements.get(t.fixture_id)
                space = spaces.get(placement["space_id"]) if placement else None
                full = self.fixture_world_points(fixture, placement, space)
                if t.mode == "aggregate":
                    bounds = geo.points_bounds([t.eval_world])
                else:
                    bounds = geo.points_bounds([full])
                t.coords, _ = geo.normalize_coords_uniform(t.eval_world, bounds)
        elif mode == "world":
            # World mode normalizes across the installation's world range: all
            # rooms combined, so effects flow continuously from room to room.
            world = self.world_bounds(spaces)
            for t in targets:
                placement = placements.get(t.fixture_id)
                space = spaces.get(placement["space_id"]) if placement else None
                if world is not None and space is not None:
                    bounds = world
                elif space is not None:
                    bounds = self.space_bounds(space)
                else:
                    if t.mode == "aggregate":
                        bounds = geo.points_bounds([t.eval_world])
                    else:
                        full = self.fixture_world_points(fixtures[t.fixture_id], placement, space)
                        bounds = geo.points_bounds([full])
                t.coords, _ = geo.normalize_coords_uniform(t.eval_world, bounds)
        else:  # group
            # Group mode uses the union of the rooms containing targeted fixtures, not the
            # targeted points themselves, so adding/removing a fixture never rescales the group.
            room_spaces: dict[str, dict[str, Any]] = {}
            for t in targets:
                placement = placements.get(t.fixture_id)
                space = spaces.get(placement["space_id"]) if placement else None
                if space is not None:
                    room_spaces[space["id"]] = space
            if room_spaces:
                bounds = geo.world_bounds(room_spaces)
            else:
                bounds = geo.points_bounds([t.eval_world for t in targets])
            for t in targets:
                t.coords, _ = geo.normalize_coords_uniform(t.eval_world, bounds)
        coords = np.concatenate([t.coords for t in targets if t.coords is not None], axis=0)
        coords.setflags(write=False)
        return targets, coords

    # ------------------------------------------------------------------ render

    def render_effect_for_targets(self, target: AssignmentTargets, t: float,
                                  overrides: dict[str, dict[str, float]] | None = None,
                                  audio: AudioSnapshot | None = None
                                  ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Evaluate an assignment's effect and return linear colors per fixture."""
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if not target.targets or target.coords is None:
            return out
        colors = fx.render_effect(target.effect, target.coords, t, overrides, audio=self.current_audio(audio),
                                  palettes=self.custom_palettes(), media=self.media)
        offset = 0
        for tgt in target.targets:
            k = len(tgt.coords)
            chunk = colors[offset : offset + k]
            offset += k
            if tgt.mode == "aggregate":
                mean = chunk.mean(axis=0) if len(chunk) else np.zeros(3)
                out[tgt.fixture_id] = (tgt.wire_indices, mean.reshape(1, 3))
            else:
                out[tgt.fixture_id] = (tgt.wire_indices, chunk)
        return out

    def render_scene(self, scene: dict[str, Any], t: float,
                     overrides_by_assignment: dict[int, dict[str, dict[str, float]]] | None = None,
                     audio: AudioSnapshot | None = None
                     ) -> dict[str, np.ndarray]:
        """Render a full scene at time t. Returns fixture_id -> linear colors (N,3).

        Only fixtures targeted by at least one assignment are included. Each assignment's stored
        ``overrides`` apply first; ``overrides_by_assignment`` (live, runtime) win over them.
        """
        snap = self.store.view()
        fixtures = snap["fixtures"]
        placements = self.geometry_map(snap)
        spaces = snap["spaces"]
        groups = snap["groups"]
        effects = snap["effects"]
        audio = self.current_audio(audio)  # one snapshot shared by every assignment

        assignments = list(enumerate(scene.get("assignments", [])))
        # Stable sort by priority ascending (list order preserved for equal priorities).
        assignments.sort(key=lambda pair: (pair[1].get("priority", 0), pair[0]))

        colors_by_fixture: dict[str, np.ndarray] = {}
        for original_index, assignment in assignments:
            built = self.build_assignment(assignment, original_index, fixtures, placements, spaces,
                                          groups, effects)
            if not built.targets:
                continue
            overrides = {k: dict(v) for k, v in (assignment.get("overrides") or {}).items()}
            for layer_key, values in (overrides_by_assignment or {}).get(original_index, {}).items():
                overrides.setdefault(layer_key, {}).update(values)
            rendered = self.render_effect_for_targets(built, t, overrides, audio)
            brightness = float(assignment.get("brightness", 1.0))
            for fid, (wire_idx, cols) in rendered.items():
                fixture = fixtures[fid]
                buf = colors_by_fixture.get(fid)
                if buf is None:
                    buf = np.zeros((fixture["pixel_count"], 3), dtype=float)
                    colors_by_fixture[fid] = buf
                buf[wire_idx] = np.clip(cols * brightness, 0.0, 1.0)
        return colors_by_fixture

    def render_live_effect(self, effect: dict[str, Any], fixture_ids: list[str] | None, t: float,
                           audio: AudioSnapshot | None = None) -> dict[str, np.ndarray]:
        """Render an ad-hoc effect for a set of fixtures (or all placed fixtures) live."""
        snap = self.store.view()
        fixtures = snap["fixtures"]
        placements = self.geometry_map(snap)
        spaces = snap["spaces"]
        if fixture_ids is None:
            placed = {pl["fixture_id"] for pl in placements.values()}
            ids = [fid for fid in fixtures if fid in placed] or list(fixtures)
        else:
            ids = [fid for fid in fixture_ids if fid in fixtures]
        if not ids:
            return {}
        # The same group object while the target is unchanged keeps its coordinates cached.
        group = self._memo(("live", tuple(ids)), (), lambda: {
            "id": "__live__", "members": [{"fixture_id": fid} for fid in ids]})
        built = self.build_assignment(
            {"group_id": "__live__", "effect_id": "__live_effect__", "priority": 0, "brightness": 1.0},
            0, fixtures, placements, spaces, {"__live__": group}, {"__live_effect__": effect},
        )
        rendered = self.render_effect_for_targets(built, t, None, audio)
        colors: dict[str, np.ndarray] = {}
        for fid, (wire_idx, cols) in rendered.items():
            fixture = fixtures[fid]
            buf = colors.get(fid)
            if buf is None:
                buf = np.zeros((fixture["pixel_count"], 3), dtype=float)
                colors[fid] = buf
            buf[wire_idx] = np.clip(cols, 0.0, 1.0)
        return colors

    # ------------------------------------------------------------------ device encoding

    def encode_device_linear(self, device: dict[str, Any], lin: np.ndarray,
                             brightness: float = 1.0) -> np.ndarray:
        """Encode an RGB linear device buffer (pixel_count, 3) through calibration."""
        lin = np.asarray(lin, dtype=float)
        if lin.shape != (device["pixel_count"], 3):
            raise CompositorError(
                f"linear buffer shape {lin.shape} does not match device {device['id']}"
            )
        channels = BPP[device["channels"]]
        gain = max(0.0, float(brightness) * float(device.get("brightness_limit", 1.0)))
        lin = np.clip(lin * gain, 0.0, 1.0)
        # Per-channel RGB gains are linear-light trims applied before sRGB encoding.
        rgb_gains = np.asarray(device.get("rgb_gains") or [1.0, 1.0, 1.0], dtype=float)
        if rgb_gains.shape == (3,) and not np.allclose(rgb_gains, 1.0):
            lin = np.clip(lin * np.clip(rgb_gains, 0.0, 2.0), 0.0, 1.0)
        srgb = fx.linear_to_srgb(lin)
        gamma = float(device.get("gamma", 1.0))
        if abs(gamma - 1.0) > 1e-9:
            srgb = np.power(np.clip(srgb, 0.0, 1.0), gamma)
        order = device.get("channel_order", "RGB").upper()
        index = {"R": 0, "G": 1, "B": 2}
        reordered = srgb[:, [index[c] for c in order]]
        if channels == 3:
            out = np.clip(np.rint(reordered * 255.0), 0, 255).astype(np.uint8)
            return out
        if device.get("rgbw_mode", "extract") == "extract":
            extract = float(device.get("rgbw_extract", 1.0))
            extract = min(max(extract, 0.0), 1.0)
            white = reordered.min(axis=1) * extract
            rgb = reordered - white[:, None]
        else:
            white = np.zeros(len(reordered), dtype=float)
            rgb = reordered
        out = np.empty((device["pixel_count"], 4), dtype=np.uint8)
        out[:, :3] = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        out[:, 3] = np.clip(np.rint(white * 255.0), 0, 255).astype(np.uint8)
        return out

    def encode_device(self, device: dict[str, Any], fixture_colors: dict[str, np.ndarray],
                      brightness: float = 1.0) -> np.ndarray:
        """Encode fixture linear colors into a uint8 device buffer.

        Returns shape (pixel_count, channels) with RGB or RGBW bytes.
        """
        snap = self.store.view()
        fixtures = [f for f in snap["fixtures"].values() if f["device_id"] == device["id"]]
        lin = np.zeros((device["pixel_count"], 3), dtype=float)
        for fix in fixtures:
            cols = fixture_colors.get(fix["id"])
            if cols is None:
                continue
            start = fix["start_pixel"]
            end = start + fix["pixel_count"]
            if end > device["pixel_count"] or cols.shape != (fix["pixel_count"], 3):
                raise CompositorError(f"fixture {fix['id']} colors do not fit device {device['id']}")
            lin[start:end] = cols
        return self.encode_device_linear(device, lin, brightness)

    def preview_colors(self, fixture_colors: dict[str, np.ndarray],
                       brightness: float = 1.0) -> dict[str, list[int]]:
        """Per-fixture average commanded color as sRGB bytes (for GUI swatches)."""
        out: dict[str, list[int]] = {}
        for fid, cols in fixture_colors.items():
            if len(cols) == 0:
                continue
            avg = np.clip(cols.mean(axis=0) * float(brightness), 0.0, 1.0)
            srgb = fx.linear_to_srgb(avg)
            out[fid] = [int(round(float(c) * 255.0)) for c in srgb]
        return out

    def preview_fixture_samples(self, fixture_colors: dict[str, np.ndarray],
                                brightness: float = 1.0, max_pixels: int = 1024,
                                max_total: int = 4096) -> dict[str, list[list[int]]]:
        """Per-pixel sRGB bytes, bounded per fixture and in total."""
        out: dict[str, list[list[int]]] = {}
        total = 0
        for fid, cols in fixture_colors.items():
            if len(cols) == 0 or total >= max_total:
                continue
            take = min(len(cols), max_pixels, max_total - total)
            arr = np.clip(cols[:take] * float(brightness), 0.0, 1.0)
            srgb = fx.linear_to_srgb(arr)
            out[fid] = np.clip(np.rint(srgb * 255.0), 0, 255).astype(int).tolist()
            total += take
        return out

    def render_preview(self, scene: dict[str, Any], t: float,
                       master_brightness: float = 1.0,
                       audio: AudioSnapshot | None = None) -> dict[str, Any]:
        """Preview render that never touches transport/engine state or devices."""
        colors = self.render_scene(scene, t, None, audio)
        b = float(master_brightness) * float(scene.get("master_brightness", 1.0))
        return {
            "t": float(t),
            "fixtures": self.preview_colors(colors, b),
            "pixels": self.preview_fixture_samples(colors, b),
        }

    # ------------------------------------------------------------------ effect preview

    def render_effect_isolated(self, effect: dict[str, Any], group_ids: list[str] | None,
                               t: float = 0.0, audio: AudioSnapshot | None = None) -> dict[str, Any]:
        """Render one effect against a group (or all fixtures) without a scene."""
        snap = self.store.view()
        groups = snap["groups"]
        if group_ids:
            members = [groups[g] for g in group_ids if g in groups]
        else:
            members = [{"id": "__all__", "members": [{"fixture_id": f["id"]} for f in snap["fixtures"].values()]}]
        # The draft is always rendered inline; it never needs to exist in the store.
        return self._render_inline(effect, members, t, audio)

    def _render_inline(self, effect: dict[str, Any], groups: list[dict[str, Any]], t: float,
                       audio: AudioSnapshot | None = None) -> dict[str, Any]:
        audio = self.current_audio(audio)
        snap = self.store.view()
        fixtures = snap["fixtures"]
        placements = self.geometry_map(snap)
        spaces = snap["spaces"]
        colors_by_fixture: dict[str, np.ndarray] = {}
        for group in groups:
            built = self.build_assignment(
                {"group_id": group["id"], "effect_id": "__draft__", "priority": 0, "brightness": 1.0},
                0, fixtures, placements, spaces, {group["id"]: group}, {"__draft__": effect},
            )
            rendered = self.render_effect_for_targets(built, t, None, audio)
            for fid, (wire_idx, cols) in rendered.items():
                fixture = fixtures[fid]
                buf = colors_by_fixture.setdefault(fid, np.zeros((fixture["pixel_count"], 3)))
                buf[wire_idx] = np.clip(cols, 0.0, 1.0)
        return {"t": float(t), "fixtures": self.preview_colors(colors_by_fixture),
                "pixels": self.preview_fixture_samples(colors_by_fixture)}
