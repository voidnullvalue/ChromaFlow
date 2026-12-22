"""Playback engine: monotonic render loop, scenes, transitions, playlists, schedules.

The engine owns output timing. GUI/API requests never render or send frames;
they only mutate validated configuration and playback state. Frames are
computed for one monotonic timestamp shared by all effects and all devices.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from . import effects as fx
from .audio import SILENT, AudioAnalyzer, AudioSnapshot
from .compositor import Compositor
from .models import HEX_RE
from .storage import Conflict, NotFound, ValidationError
from .transport import Transport

_LOGGER = logging.getLogger("chromaflow.engine")


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, store, *, clock: Callable[[], float] | None = None,
                 send_enabled: bool = True, audio: AudioAnalyzer | None = None):
        self.store = store
        self.clock = clock or time.monotonic
        self.send_enabled = send_enabled
        # Audio analysis is lazy: nothing is captured until settings.audio.enabled is true.
        self.audio = audio if audio is not None else AudioAnalyzer()
        self._audio_rev = -1
        self.compositor = Compositor(store, audio_provider=self.audio.snapshot)
        self.transport = Transport(store)
        self.lock = threading.RLock()
        self._task: asyncio.Task | None = None

        # Playback state
        self.active_scene_id: str | None = None
        self.playlist_id: str | None = None
        self.playlist_index: int = 0
        self.playing: bool = False
        self.paused: bool = False
        self.blackout: bool = False
        self.scene_time_offset: float = 0.0
        self.resume_at: float = 0.0
        self.transition: dict[str, Any] | None = None
        self.last_linear: dict[str, np.ndarray] | None = None
        self.last_gain: float = 1.0
        self.last_buffers: dict[str, np.ndarray] = {}
        self.active_fixture_ids: list[str] = []
        self.active_device_ids: list[str] = []
        self.test_overrides: dict[str, dict[str, Any]] = {}
        # Runtime parameter overrides for the active scene: assignment index ->
        # layer index string -> {param: value}. Never persisted; cleared on scene change.
        self.live_param_overrides: dict[int, dict[str, dict[str, Any]]] = {}
        # Ad-hoc live effect (not persisted): plays one effect on chosen fixtures.
        self.live_effect: dict[str, Any] | None = None
        self.live_effect_fixture_ids: list[str] | None = None
        self.live_effect_brightness: float = 1.0
        self.live_effect_meta: dict[str, Any] = {}

        # Timers
        self._last_sent_at: dict[str, float] = {}
        self._last_keepalive_at: dict[str, float] = {}
        self._last_tick_at: float | None = None
        self._last_schedule_check: float | None = None
        self._fired_schedules: dict[str, str] = {}

        # Stats
        self.started_at = self.clock()
        self.tick_count = 0
        self.frames_rendered = 0
        self.overruns = 0
        self.stale_frames_skipped = 0
        self.last_loop_error: str | None = None
        self.last_loop_error_at: float | None = None
        self._frame_ms: deque[float] = deque(maxlen=120)
        self._render_window: deque[tuple[float, float]] = deque(maxlen=600)

        # Injectables for tests
        self.datetime_provider: Callable[[], datetime] | None = None

    # ------------------------------------------------------------------ time helpers

    def _elapsed(self, now: float) -> float:
        if not self.playing or self.paused:
            return self.scene_time_offset
        return self.scene_time_offset + max(0.0, now - self.resume_at)

    def _settings(self) -> dict[str, Any]:
        return self.store.get_settings()

    # ------------------------------------------------------------------ playback control

    def activate_scene(self, scene_id: str, *, transition: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            self._activate_scene_locked(scene_id, transition_override=transition, keep_playlist=False)
            return self.state()

    def _activate_scene_locked(self, scene_id: str, *, transition_override: dict[str, Any] | None = None,
                               keep_playlist: bool = False) -> None:
        snap = self.store.view()
        scene = snap["scenes"].get(scene_id)
        if scene is None:
            raise NotFound(f"scene {scene_id} not found")
        now = self.clock()
        had_active = bool((self.active_scene_id or self.live_effect is not None) and self.playing)
        from_colors: dict[str, np.ndarray] = {}
        prev_devices: set[str] = set(self.active_device_ids) if had_active else set()
        if had_active and self.last_linear:
            from_colors = {fid: arr.copy() for fid, arr in self.last_linear.items()}
        self.active_scene_id = scene_id
        self.playing = True
        self.paused = False
        self.scene_time_offset = 0.0
        self.resume_at = now
        self.last_linear = None
        self.transition = None
        self.live_effect = None
        self.live_effect_fixture_ids = None
        self.live_effect_brightness = 1.0
        self.live_effect_meta = {}
        self.live_param_overrides = {}
        if not keep_playlist:
            self.playlist_id = None
        trans = transition_override if transition_override is not None else scene.get("transition") or {}
        ttype = trans.get("type", "none")
        tdur = float(trans.get("duration", 0.0) or 0.0)
        if ttype != "none" and tdur > 0.0:
            self.transition = {
                "type": ttype,
                "start": now,
                "duration": tdur,
                "from": from_colors,
                "prev_devices": prev_devices,
                "scene_id": scene_id,
            }

    def pause(self) -> dict[str, Any]:
        with self.lock:
            if self.playing and not self.paused:
                self.scene_time_offset = self._elapsed(self.clock())
                self.paused = True
            return self.state()

    def resume(self) -> dict[str, Any]:
        with self.lock:
            if self.playing and self.paused:
                self.resume_at = self.clock()
                self.paused = False
            return self.state()

    def set_blackout(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            self.blackout = bool(enabled)
            return self.state()

    def stop_scene(self, mode: str | None = None) -> dict[str, Any]:
        with self.lock:
            self._stop_locked(self.clock(), mode_override=mode)
            return self.state()

    def _release_device(self, dev: dict[str, Any], last_buf: np.ndarray | None,
                        now: float, mode_override: str | None = None) -> None:
        mode = mode_override or dev.get("release_mode", "release")
        if mode == "release":
            return
        if mode == "black":
            if last_buf is not None and self.send_enabled:
                self.transport.send(dev, np.zeros_like(last_buf))
            return
        if mode == "terminate":
            if dev["protocol"] == "sacn":
                self.transport.terminate(dev)
            elif last_buf is not None and self.send_enabled:
                self.transport.send(dev, np.zeros_like(last_buf))
            return
        raise EngineError(f"unknown release mode {mode!r}")

    def _stop_locked(self, now: float, mode_override: str | None = None) -> None:
        snap = self.store.view()
        for did, buf in self.last_buffers.items():
            dev = snap["devices"].get(did)
            if dev is None or not dev.get("output_enabled", True):
                continue
            try:
                self._release_device(dev, buf, now, mode_override)
            except Exception as exc:  # noqa: BLE001 - stop must never fail hard
                _LOGGER.warning("release failed for device %s: %s", did, exc)
        self.active_scene_id = None
        self.playlist_id = None
        self.playlist_index = 0
        self.playing = False
        self.paused = False
        self.blackout = False
        self.scene_time_offset = 0.0
        self.transition = None
        self.last_linear = None
        self.last_buffers = {}
        self.active_fixture_ids = []
        self.active_device_ids = []
        self.live_param_overrides = {}
        self.live_effect = None
        self.live_effect_fixture_ids = None
        self.live_effect_brightness = 1.0
        self.live_effect_meta = {}
        self.test_overrides.clear()
        self._last_sent_at.clear()
        self._last_keepalive_at.clear()

    def release_all(self) -> dict[str, Any]:
        """Stop playback and release every controlled output."""
        return self.stop_scene(mode=None)

    def start_live_effect(self, effect: dict[str, Any], fixture_ids: list[str] | None = None,
                          *, brightness: float = 1.0, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Ad-hoc live playback of one effect (not added to scenes/groups/effects)."""
        with self.lock:
            now = self.clock()
            snap = self.store.view()
            if fixture_ids is not None:
                target_fids = set(fixture_ids)
            else:
                target_fids = {pl["fixture_id"] for pl in snap["placements"].values()} or set(snap["fixtures"])
            target_devs = {
                snap["fixtures"][fid]["device_id"] for fid in target_fids
                if fid in snap["fixtures"] and snap["fixtures"][fid]["device_id"] in snap["devices"]
            }
            # Switching targets: release devices no longer covered, keep shared devices seamless.
            for did in set(self.active_device_ids) - target_devs:
                dev = snap["devices"].get(did)
                if dev is not None and dev.get("output_enabled", True):
                    try:
                        self._release_device(dev, self.last_buffers.get(did), now)
                    except Exception:  # noqa: BLE001
                        pass
            self.live_effect = copy.deepcopy(effect)
            self.live_effect_fixture_ids = list(fixture_ids) if fixture_ids is not None else None
            self.live_effect_brightness = max(0.0, min(1.0, float(brightness)))
            self.live_effect_meta = dict(meta or {})
            self.active_scene_id = None
            self.playlist_id = None
            self.playlist_index = 0
            self.playing = True
            self.paused = False
            self.blackout = False
            self.scene_time_offset = 0.0
            self.resume_at = now
            self.last_linear = None
            self.transition = None
            self.live_param_overrides = {}
            self.test_overrides.clear()
            return self.state()

    # ------------------------------------------------------------------ playlists

    def play_playlist(self, playlist_id: str) -> dict[str, Any]:
        with self.lock:
            snap = self.store.view()
            pl = snap["playlists"].get(playlist_id)
            if pl is None:
                raise NotFound(f"playlist {playlist_id} not found")
            if not pl["items"]:
                raise ValidationError("playlist has no items")
            self._activate_scene_locked(pl["items"][0]["scene_id"], keep_playlist=True)
            self.playlist_id = playlist_id
            self.playlist_index = 0
            return self.state()

    def stop_playlist(self) -> dict[str, Any]:
        with self.lock:
            self.playlist_id = None
            return self.state()

    def _advance_playlist(self, now: float) -> None:
        if not self.playlist_id:
            return
        snap = self.store.view()
        pl = snap["playlists"].get(self.playlist_id)
        if pl is None or not pl["items"]:
            self.playlist_id = None
            return
        guard = 0
        while self.playlist_id and guard < 1000:
            guard += 1
            if not self.playing or not self.active_scene_id:
                return
            elapsed = self._elapsed(now)
            idx = min(self.playlist_index, len(pl["items"]) - 1)
            item = pl["items"][idx]
            if elapsed < float(item["duration_s"]):
                return
            nxt = idx + 1
            if nxt >= len(pl["items"]):
                if pl.get("loop", True):
                    nxt = 0
                else:
                    self.playlist_id = None
                    self._stop_locked(now)
                    return
            self.playlist_index = nxt
            self._activate_scene_locked(pl["items"][nxt]["scene_id"], keep_playlist=True)

    # ------------------------------------------------------------------ schedules

    def check_schedules(self, now_dt: datetime | None = None) -> list[str]:
        """Trigger scenes whose local day/time matches. Missed runs are not replayed."""
        with self.lock:
            if now_dt is None:
                if self.datetime_provider is not None:
                    now_dt = self.datetime_provider()
                else:
                    now_dt = datetime.now(ZoneInfo(self._settings().get("timezone", "UTC")))
            if now_dt.tzinfo is None:
                raise ValidationError("schedule check requires a timezone-aware datetime")
            snap = self.store.view()
            triggered: list[str] = []
            for sch in snap["schedules"].values():
                if not sch.get("enabled"):
                    continue
                if sch["scene_id"] not in snap["scenes"]:
                    continue
                try:
                    tz = ZoneInfo(sch.get("timezone") or self._settings().get("timezone", "UTC"))
                except Exception:  # noqa: BLE001
                    tz = ZoneInfo("UTC")
                local = now_dt.astimezone(tz)
                if sch["days"] and local.weekday() not in sch["days"]:
                    continue
                hhmm = local.strftime("%H:%M")
                if hhmm not in sch["times"]:
                    continue
                key = f"{sch['id']}|{local.date().isoformat()}|{hhmm}"
                if key in self._fired_schedules:
                    continue
                self._fired_schedules[key] = local.date().isoformat()
                try:
                    self._activate_scene_locked(sch["scene_id"])
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.warning("schedule %s could not activate scene: %s", sch["id"], exc)
                    continue
                triggered.append(sch["scene_id"])
            if len(self._fired_schedules) > 500:
                cutoff = (now_dt.date() - timedelta(days=2)).isoformat()
                self._fired_schedules = {k: v for k, v in self._fired_schedules.items() if v >= cutoff}
            return triggered

    # ------------------------------------------------------------------ explicit test playback

    def _device_controlled_by_scene(self, snap: dict[str, dict[str, dict[str, Any]]],
                                    scene_id: str, device_id: str) -> bool:
        scene = snap["scenes"].get(scene_id)
        if scene is None:
            return False
        for a in scene.get("assignments", []):
            grp = snap["groups"].get(a["group_id"])
            if grp is None:
                continue
            for m in grp["members"]:
                fix = snap["fixtures"].get(m["fixture_id"])
                if fix is not None and fix["device_id"] == device_id:
                    return True
        return False

    def start_test(self, device_id: str, *, mode: str = "fill", color: Any = "#ffffff",
                   pixel_index: int = 0, duration_s: float = 2.0) -> dict[str, Any]:
        """Bounded, explicit test playback to one idle device. Never automatic."""
        if mode not in ("fill", "pixel"):
            raise ValidationError("test mode must be 'fill' or 'pixel'")
        try:
            duration_s = float(duration_s)
        except (TypeError, ValueError) as exc:
            raise ValidationError("duration_s must be a number") from exc
        if not 0.1 <= duration_s <= 10.0:
            raise ValidationError("test duration must be between 0.1 and 10 seconds")
        if isinstance(color, str):
            if not HEX_RE.match(color):
                raise ValidationError("color must be #rrggbb")
            rgb = fx.hex_to_srgb(color)
        elif isinstance(color, (list, tuple)) and len(color) == 3:
            try:
                rgb = np.array([float(c) for c in color]) / 255.0
            except (TypeError, ValueError) as exc:
                raise ValidationError("color must be [r, g, b] 0..255") from exc
            if np.any(rgb < 0) or np.any(rgb > 1):
                raise ValidationError("color components must be 0..255")
        else:
            raise ValidationError("color must be #rrggbb or [r, g, b]")
        lin_color = fx.srgb_to_linear(rgb)
        with self.lock:
            snap = self.store.view()
            dev = snap["devices"].get(device_id)
            if dev is None:
                raise NotFound(f"device {device_id} not found")
            if not dev.get("output_enabled", True):
                raise EngineError("device output is disabled (released); enable output before testing")
            if self.live_effect is not None:
                raise Conflict("a live effect is running; stop it before test playback")
            if self.active_scene_id and self._device_controlled_by_scene(snap, self.active_scene_id, device_id):
                raise Conflict("device is active in the running scene; stop the scene before test playback")
            if mode == "pixel" and not (0 <= int(pixel_index) < dev["pixel_count"]):
                raise ValidationError("pixel_index out of range for device")
            lin = np.zeros((dev["pixel_count"], 3), dtype=float)
            if mode == "fill":
                lin[:] = lin_color
            else:
                lin[int(pixel_index)] = lin_color
            buf = self.compositor.encode_device_linear(dev, lin, 1.0)
            now = self.clock()
            self.test_overrides[device_id] = {
                "mode": mode,
                "color": color if isinstance(color, str) else [int(c) for c in (rgb * 255).round()],
                "pixel_index": int(pixel_index) if mode == "pixel" else None,
                "buffer": buf,
                "started": now,
                "until": now + duration_s,
                "last_sent": None,
            }
            return self.state()

    def stop_test(self, device_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            if device_id is None:
                self.test_overrides.clear()
            else:
                self.test_overrides.pop(device_id, None)
            return self.state()

    # ------------------------------------------------------------------ live effect parameters

    def set_effect_param(self, assignment_index: int, layer: int, param: str,
                         value: Any) -> dict[str, Any]:
        """Temporarily override one effect parameter of the active scene (not persisted)."""
        with self.lock:
            if not self.active_scene_id:
                raise EngineError("no active scene to adjust")
            snap = self.store.view()
            scene = snap["scenes"].get(self.active_scene_id)
            if scene is None:
                raise NotFound(f"active scene {self.active_scene_id} not found")
            assignments = list(scene.get("assignments", []))
            if not (0 <= int(assignment_index) < len(assignments)):
                raise ValidationError("assignment_index out of range for active scene")
            assignment = assignments[int(assignment_index)]
            effect = snap["effects"].get(assignment["effect_id"])
            if effect is None:
                raise ValidationError("assignment references missing effect")
            layers = effect.get("layers", [])
            if not (0 <= int(layer) < len(layers)):
                raise ValidationError("layer index out of range for effect")
            layer_obj = layers[int(layer)]
            gen = fx.GENERATORS.get(layer_obj["type"])
            if gen is None:
                raise ValidationError(f"unknown generator {layer_obj['type']!r}")
            if param not in {s["name"] for s in gen.params}:
                raise ValidationError(f"unknown parameter {param!r} for generator {layer_obj['type']!r}")
            # Validate and coerce through the generator's parameter schema.
            trial = dict(layer_obj.get("params", {}))
            trial[param] = value
            coerced = fx.validate_params(layer_obj["type"], trial)[param]
            bucket = self.live_param_overrides.setdefault(int(assignment_index), {})
            bucket.setdefault(str(int(layer)), {})[param] = coerced
            return self.state()

    def clear_effect_overrides(self, assignment_index: int | None = None) -> dict[str, Any]:
        with self.lock:
            if assignment_index is None:
                self.live_param_overrides = {}
            else:
                self.live_param_overrides.pop(int(assignment_index), None)
            return self.state()

    # ------------------------------------------------------------------ transitions

    def _blend_transition(self, from_c: dict[str, np.ndarray], new_c: dict[str, np.ndarray],
                          p: float, ttype: str) -> dict[str, np.ndarray]:
        p = min(max(p, 0.0), 1.0)
        out: dict[str, np.ndarray] = {}
        for fid in set(from_c) | set(new_c):
            old = from_c.get(fid)
            new = new_c.get(fid)
            if new is None:
                if old is None:
                    continue
                if ttype == "fade":
                    out[fid] = old * (1.0 - p)
                elif ttype == "crossfade":
                    out[fid] = old * (1.0 - p)
                elif ttype == "dissolve":
                    mask = self._dissolve_mask(fid, len(old), p)
                    out[fid] = old * (~mask)
                else:  # wipe
                    mask = self._wipe_mask(len(old), p)
                    out[fid] = old * (~mask)
                continue
            base = old if old is not None else np.zeros_like(new)
            if ttype == "fade":
                out[fid] = new * p
            elif ttype in ("crossfade", "normal"):
                out[fid] = base * (1.0 - p) + new * p
            elif ttype == "dissolve":
                mask = self._dissolve_mask(fid, len(new), p)
                out[fid] = np.where(mask, new, base)
            elif ttype == "wipe":
                mask = self._wipe_mask(len(new), p)
                out[fid] = np.where(mask, new, base)
            else:
                out[fid] = new
        return out

    @staticmethod
    def _dissolve_mask(fixture_id: str, n: int, p: float) -> np.ndarray:
        # Deterministic per-pixel threshold from the fixture id and index.
        seed = int.from_bytes(fixture_id.encode("utf-8")[:8].ljust(8, b"\0"), "big", signed=False) % 1_000_003
        n = max(n, 1)
        idx = np.arange(n, dtype=np.uint64)
        with np.errstate(over="ignore"):
            h = (idx * np.uint64(2654435761) + np.uint64(seed) * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
            h = (h ^ (h >> np.uint64(16))) * np.uint64(0x45D9F3B) & np.uint64(0xFFFFFFFF)
            h = (h ^ (h >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
        threshold = (h.astype(float) / 4294967295.0) <= p
        return threshold[:, None]

    @staticmethod
    def _wipe_mask(n: int, p: float) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 1), dtype=bool)
        frac = np.arange(n, dtype=float) / max(n - 1, 1)
        return (frac <= p)[:, None]

    # ------------------------------------------------------------------ encoding & sending

    def _encode_buffers(self, snapshot: dict[str, dict[str, Any]],
                        colors: dict[str, np.ndarray], gain: float) -> dict[str, np.ndarray]:
        fixtures = snapshot["fixtures"]
        devices = snapshot["devices"]
        by_device: dict[str, set[str]] = {}
        for fid in colors:
            fix = fixtures.get(fid)
            if fix is None:
                continue
            by_device.setdefault(fix["device_id"], set()).add(fid)
        out: dict[str, np.ndarray] = {}
        for did in by_device:
            dev = devices.get(did)
            if dev is None or not dev.get("output_enabled", True):
                continue
            try:
                out[did] = self.compositor.encode_device(dev, colors, gain)
            except Exception as exc:  # noqa: BLE001 - one bad device must not crash the loop
                _LOGGER.warning("encoding failed for device %s: %s", did, exc)
                self.last_loop_error = f"encoding {did}: {exc}"
        return out

    def _send_buffers(self, snapshot: dict[str, dict[str, Any]], bufs: dict[str, np.ndarray],
                      now: float, *, basis: str) -> list[str]:
        settings = self._settings()
        target_fps = float(settings.get("target_fps", 30.0))
        keepalive_hz = float(settings.get("keepalive_hz", 1.0))
        sent: list[str] = []
        for did, buf in bufs.items():
            dev = snapshot["devices"].get(did)
            if dev is None or not dev.get("output_enabled", True):
                continue
            if basis == "keepalive":
                rate = keepalive_hz
                last = self._last_keepalive_at.get(did)
                bag = self._last_keepalive_at
            else:
                rate = target_fps
                max_fps = float(dev.get("max_fps", 0.0) or 0.0)
                if max_fps > 0:
                    rate = min(rate, max_fps)
                last = self._last_sent_at.get(did)
                bag = self._last_sent_at
            if rate <= 0:
                continue
            if last is not None and (now - last) < (1.0 / rate) - 1e-9:
                if basis == "normal":
                    self.stale_frames_skipped += 1
                continue
            bag[did] = now
            if self.send_enabled:
                try:
                    ok = self.transport.send(dev, buf)
                except Exception as exc:  # noqa: BLE001 - isolate device failures from the loop
                    self.last_loop_error = f"send {did}: {exc}"
                    self.last_loop_error_at = time.time()
                    _LOGGER.warning("send failed for device %s: %s", did, exc)
                    continue
                if ok:
                    sent.append(did)
            else:
                sent.append(did)
        return sent

    # ------------------------------------------------------------------ audio

    def _audio_for_tick(self, settings: dict[str, Any]) -> AudioSnapshot:
        """Apply changed audio settings, then take the single snapshot shared by this frame."""
        try:
            rev = self.store.revision
            if rev != self._audio_rev:
                self._audio_rev = rev
                self.audio.apply_settings(settings.get("audio"))
            return self.audio.snapshot()
        except Exception as exc:  # noqa: BLE001 - audio problems must never stop the render loop
            _LOGGER.warning("audio snapshot failed: %s", exc)
            return SILENT

    # ------------------------------------------------------------------ tick / loop

    def tick(self, now: float | None = None) -> None:
        """Render and transmit one frame at monotonic time `now`."""
        with self.lock:
            now = float(self.clock() if now is None else now)
            perf0 = time.perf_counter()
            if self.send_enabled:
                self.transport.sync()
            snapshot = self.store.view()
            settings = self.store.get_settings()
            target_fps = max(1.0, float(settings.get("target_fps", 30.0)))
            audio_snap = self._audio_for_tick(settings)

            if self._last_tick_at is not None and now > self._last_tick_at:
                if (now - self._last_tick_at) > (1.5 / target_fps):
                    self.overruns += 1
            self._last_tick_at = now
            self.tick_count += 1

            self._advance_playlist(now)
            if self._last_schedule_check is None or (now - self._last_schedule_check) >= 1.0:
                self._last_schedule_check = now
                try:
                    self.check_schedules()
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.warning("schedule check failed: %s", exc)

            scene = snapshot["scenes"].get(self.active_scene_id) if self.active_scene_id else None
            if self.active_scene_id and scene is None:
                # Active scene was deleted; stop cleanly.
                self._stop_locked(now)

            live_running = self.live_effect is not None
            render_scene = not live_running and bool(self.active_scene_id and scene is not None)
            if self.playing and not self.paused and (live_running or render_scene):
                t = self._elapsed(now)
                prev_scene_buffers = dict(self.last_buffers)
                if live_running:
                    gain = float(settings.get("master_brightness", 1.0)) * float(self.live_effect_brightness)
                else:
                    assert scene is not None
                    gain = float(settings.get("master_brightness", 1.0)) * float(scene.get("master_brightness", 1.0))
                try:
                    if live_running:
                        new_colors = self.compositor.render_live_effect(
                            self.live_effect, self.live_effect_fixture_ids, t, audio_snap
                        )
                    else:
                        new_colors = self.compositor.render_scene(
                            scene, t, self.live_param_overrides or None, audio_snap
                        )
                except Exception as exc:  # noqa: BLE001 - rendering failure surfaces but loop survives
                    self.last_loop_error = f"render: {exc}"
                    self.last_loop_error_at = time.time()
                    _LOGGER.exception("scene render failed")
                    new_colors = {}
                dropped_devices: set[str] = set()
                if render_scene and self.transition is not None:
                    tr = self.transition
                    p = (now - tr["start"]) / max(tr["duration"], 1e-6)
                    if p >= 1.0:
                        colors = new_colors
                        new_devs = {
                            snapshot["fixtures"][fid]["device_id"] for fid in new_colors
                            if fid in snapshot["fixtures"]
                        }
                        dropped_devices = set(tr.get("prev_devices", set())) - new_devs
                        self.transition = None
                    else:
                        colors = self._blend_transition(tr["from"], new_colors, p, tr["type"])
                else:
                    colors = new_colors

                self.last_linear = {fid: arr.copy() for fid, arr in colors.items()}
                self.last_gain = gain
                bufs = self._encode_buffers(snapshot, colors, gain)
                self.last_buffers = bufs
                self.active_fixture_ids = sorted(colors.keys())
                self.active_device_ids = sorted(bufs.keys())
                self.frames_rendered += 1
                self._render_window.append((now, now))
                while self._render_window and now - self._render_window[0][0] > 2.0:
                    self._render_window.popleft()

                if self.blackout:
                    send_bufs = {did: np.zeros_like(b) for did, b in bufs.items()}
                else:
                    send_bufs = bufs
                self._send_buffers(snapshot, send_bufs, now, basis="normal")
                if dropped_devices:
                    for did in dropped_devices:
                        dev = snapshot["devices"].get(did)
                        if dev is None or not dev.get("output_enabled", True):
                            continue
                        try:
                            self._release_device(dev, prev_scene_buffers.get(did), now)
                        except Exception as exc:  # noqa: BLE001
                            _LOGGER.warning("release failed for %s: %s", did, exc)

            elif (self.active_scene_id or live_running) and self.paused and self.last_buffers:
                # Hold the last frame: optional keepalive so receivers do not time out.
                bufs = self.last_buffers
                if self.blackout:
                    bufs = {did: np.zeros_like(b) for did, b in bufs.items()}
                self._send_buffers(snapshot, bufs, now, basis="keepalive")

            # Explicit bounded test playback (never affects the active scene)
            for did in list(self.test_overrides):
                ov = self.test_overrides[did]
                dev = snapshot["devices"].get(did)
                if now >= ov["until"] or dev is None or not dev.get("output_enabled", True):
                    del self.test_overrides[did]
                    continue
                if did in self.active_device_ids and (self.active_scene_id or live_running):
                    continue
                buf = ov["buffer"]
                bpp = 3 if dev["channels"] == "RGB" else 4
                if buf.shape != (dev["pixel_count"], bpp):
                    del self.test_overrides[did]
                    continue
                last = ov.get("last_sent")
                if last is not None and (now - last) < 0.1 - 1e-9:
                    continue
                ov["last_sent"] = now
                if self.send_enabled:
                    self.transport.send(dev, buf)

            frame_ms = (time.perf_counter() - perf0) * 1000.0
            self._frame_ms.append(frame_ms)

    async def _loop(self) -> None:
        next_t = self.clock()
        while True:
            settings = self.store.get_settings()
            interval = 1.0 / max(1.0, float(settings.get("target_fps", 30.0)))
            next_t += interval
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - loop must survive
                self.last_loop_error = f"{type(exc).__name__}: {exc}"
                self.last_loop_error_at = time.time()
                _LOGGER.exception("engine loop error")
            delay = next_t - self.clock()
            if delay < 0:
                next_t = self.clock()
                await asyncio.sleep(0)
            else:
                await asyncio.sleep(delay)

    def start_loop(self) -> None:
        """Start the background loop in the running event loop and honor opt-in autoplay."""
        with self.lock:
            if self._task is not None and not self._task.done():
                return
            settings = self._settings()
            auto = settings.get("autoplay_scene_id")
            if auto and auto in self.store.view()["scenes"] and not self.active_scene_id:
                try:
                    self._activate_scene_locked(auto)
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.warning("autoplay failed: %s", exc)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._task = loop.create_task(self._loop(), name="chromaflow-engine")

    async def stop_loop(self) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        with self.lock:
            self._stop_locked(self.clock())
        try:
            self.audio.close()
        except Exception:  # noqa: BLE001
            pass
        self.transport.close()

    @property
    def loop_running(self) -> bool:
        return self._task is not None and not self._task.done()

    # ------------------------------------------------------------------ introspection

    def _measured_fps(self, now: float) -> float:
        if len(self._render_window) < 2:
            return 0.0
        span = self._render_window[-1][0] - self._render_window[0][0]
        if span <= 1e-6:
            return 0.0
        return (len(self._render_window) - 1) / span

    def state(self) -> dict[str, Any]:
        with self.lock:
            now = self.clock()
            settings = self._settings()
            snap = self.store.view()
            scene = snap["scenes"].get(self.active_scene_id) if self.active_scene_id else None
            elapsed = self._elapsed(now) if self.playing else 0.0
            master = float(settings.get("master_brightness", 1.0))
            if self.live_effect is not None:
                gain = master * self.live_effect_brightness
            else:
                gain = master * (float(scene.get("master_brightness", 1.0)) if scene else 1.0)
            live = None
            if self.live_effect is not None:
                live = {
                    "name": self.live_effect.get("name") or self.live_effect.get("id") or "Live effect",
                    "brightness": self.live_effect_brightness,
                    "fixture_ids": self.live_effect_fixture_ids,
                    "fixture_count": len(self.live_effect_fixture_ids) if self.live_effect_fixture_ids is not None else None,
                    "target": self.live_effect_meta,
                }
            preview: dict[str, list[int]] = {}
            if self.last_linear:
                try:
                    preview = self.compositor.preview_colors(self.last_linear, gain)
                except Exception:  # noqa: BLE001
                    preview = {}
            transition = None
            if self.transition is not None:
                tr = self.transition
                p = min(max((now - tr["start"]) / max(tr["duration"], 1e-6), 0.0), 1.0)
                transition = {"type": tr["type"], "progress": p, "scene_id": tr["scene_id"]}
            test = {
                did: {
                    "mode": ov["mode"],
                    "color": ov["color"],
                    "pixel_index": ov["pixel_index"],
                    "remaining_s": max(0.0, ov["until"] - now),
                }
                for did, ov in self.test_overrides.items()
            }
            return {
                "active_scene_id": self.active_scene_id,
                "live_effect": live,
                "playlist_id": self.playlist_id,
                "playlist_index": self.playlist_index,
                "playing": self.playing,
                "paused": self.paused,
                "blackout": self.blackout,
                "scene_time": elapsed,
                "master_brightness": master,
                "target_fps": float(settings.get("target_fps", 30.0)),
                "keepalive_hz": float(settings.get("keepalive_hz", 1.0)),
                "autoplay_scene_id": settings.get("autoplay_scene_id"),
                "transition": transition,
                "active_fixtures": list(self.active_fixture_ids),
                "active_devices": list(self.active_device_ids),
                "preview": preview,
                "test_overrides": test,
                "live_overrides": self.live_param_overrides,
                "loop_running": self.loop_running,
                "uptime_s": max(0.0, now - self.started_at),
                "last_loop_error": self.last_loop_error,
                "audio": self._audio_state(),
            }

    def _audio_state(self) -> dict[str, Any]:
        try:
            return self.audio.compact_status()
        except Exception as exc:  # noqa: BLE001
            return {"enabled": False, "state": "error", "last_error": str(exc)}

    def live_pixels(self, max_per_fixture: int = 128, max_total: int = 4096) -> dict[str, Any]:
        """Bounded per-pixel preview colors for the 3D view (no network output)."""
        with self.lock:
            if not self.last_linear:
                return {"fixtures": {}, "truncated": False, "t": self._elapsed(self.clock()) if self.playing else 0.0}
            out: dict[str, list[list[int]]] = {}
            truncated = False
            total = 0
            gain = self.last_gain
            for fid, cols in self.last_linear.items():
                if total >= max_total:
                    truncated = True
                    break
                n = min(len(cols), max_per_fixture, max_total - total)
                if n < len(cols):
                    truncated = True
                arr = np.clip(cols[:n] * gain, 0.0, 1.0)
                srgb = fx.linear_to_srgb(arr)
                out[fid] = np.clip(np.rint(srgb * 255.0), 0, 255).astype(int).tolist()
                total += n
            return {"fixtures": out, "truncated": truncated,
                    "t": self._elapsed(self.clock()) if self.playing else 0.0}

    def diagnostics(self) -> dict[str, Any]:
        with self.lock:
            now = self.clock()
            settings = self._settings()
            snap = self.store.view()
            links = self.transport.stats()
            target_fps = float(settings.get("target_fps", 30.0))
            devices: list[dict[str, Any]] = []
            for dev in snap["devices"].values():
                did = dev["id"]
                link = links.get(did)
                fixture_count = sum(1 for f in snap["fixtures"].values() if f["device_id"] == did)
                if not dev.get("output_enabled", True):
                    dstate = "released"
                elif did in self.test_overrides:
                    dstate = "testing"
                elif did in self.active_device_ids:
                    dstate = "active"
                else:
                    dstate = "idle"
                if link and link.get("state") == "error":
                    dstate = "error"
                devices.append({
                    "id": did,
                    "name": dev["name"],
                    "protocol": dev["protocol"],
                    "host": dev["host"],
                    "port": dev["port"],
                    "output_enabled": dev.get("output_enabled", True),
                    "fixture_count": fixture_count,
                    "state": dstate,
                    "active_in_scene": did in self.active_device_ids,
                    "transport": link,
                })
            schedules = []
            for sch in snap["schedules"].values():
                schedules.append({**sch, "scene_exists": sch["scene_id"] in snap["scenes"]})
            return {
                "engine": {
                    "target_fps": target_fps,
                    "measured_fps": round(self._measured_fps(now), 2),
                    "frame_ms_avg": round(float(np.mean(self._frame_ms)) if self._frame_ms else 0.0, 3),
                    "frame_ms_max": round(float(np.max(self._frame_ms)) if self._frame_ms else 0.0, 3),
                    "ticks": self.tick_count,
                    "frames_rendered": self.frames_rendered,
                    "overruns": self.overruns,
                    "stale_frames_skipped": self.stale_frames_skipped,
                    "loop_running": self.loop_running,
                    "last_loop_error": self.last_loop_error,
                    "last_loop_error_at": self.last_loop_error_at,
                    "uptime_s": round(max(0.0, now - self.started_at), 1),
                    "active_fixtures": len(self.active_fixture_ids),
                    "active_devices": len(self.active_device_ids),
                    "geometry_revision": self.store.revision,
                    "schedules": schedules,
                },
                "devices": devices,
                "audio": self.audio.status(arrays=False),
                "state": self.state(),
            }
