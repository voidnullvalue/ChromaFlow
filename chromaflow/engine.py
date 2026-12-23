"""Playback engine: monotonic render loop, scenes, transitions, playlists, schedules.

The engine owns output timing. GUI/API requests never render or send frames;
they only mutate validated configuration and playback state. Frames are
computed for one monotonic timestamp shared by all effects and all devices.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import random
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
from .models import HEX_RE, Transition
from .storage import Conflict, NotFound, ValidationError
from .transport import Transport

_LOGGER = logging.getLogger("chromaflow.engine")

LOG_REPEAT_S = 30.0  # a persistently failing frame path logs at most this often per problem


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, store, *, clock: Callable[[], float] | None = None,
                 send_enabled: bool = True, audio: AudioAnalyzer | None = None,
                 playlist_seed: int | None = None):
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
        self.playlist_index: int = 0  # index into the playlist's item list (not the shuffled position)
        # Playlist session: shuffled/sequential order per cycle, position in it, effective (jittered) timing.
        self._pl_seed = int(playlist_seed) if playlist_seed is not None else random.SystemRandom().getrandbits(32)
        self._pl_orders: dict[int, list[int]] = {}
        self._pl_cycle: int = 0
        self._pl_pos: int = 0
        self._pl_factor: float = 1.0
        self._pl_mode: str = "sequential"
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
        # Paused playback holds one frame; it is only re-rendered when this key changes.
        self._paused_at: float | None = None
        self._held_key: tuple[int, int] | None = None
        self._held_audio: AudioSnapshot | None = None
        self._param_epoch = 0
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
        self._next_due_at: dict[str, float] = {}  # per-device max_fps schedule
        self._last_payload: dict[str, np.ndarray] = {}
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
        self._render_window: deque[float] = deque(maxlen=600)
        self._log_times: dict[str, tuple[float, int]] = {}

        # Injectables for tests
        self.datetime_provider: Callable[[], datetime] | None = None

    # ------------------------------------------------------------------ time helpers

    def _elapsed(self, now: float) -> float:
        if not self.playing or self.paused:
            return self.scene_time_offset
        return self.scene_time_offset + max(0.0, now - self.resume_at)

    def _settings(self) -> dict[str, Any]:
        return self.store.get_settings()

    # ------------------------------------------------------------------ error reporting

    def _note_error(self, key: str, message: str, *, exc_info: bool = False) -> None:
        """Record a frame-path error for diagnostics and log it (rate limited)."""
        self.last_loop_error = message
        self.last_loop_error_at = time.time()
        self._log_limited(key, message, exc_info=exc_info)

    def _log_limited(self, key: str, message: str, *, exc_info: bool = False) -> None:
        """Log at most once per LOG_REPEAT_S per key, so a per-frame failure cannot flood the log."""
        now = time.monotonic()
        last, suppressed = self._log_times.get(key, (None, 0))
        if last is not None and now - last < LOG_REPEAT_S:
            self._log_times[key] = (last, suppressed + 1)
            return
        if len(self._log_times) >= 256:
            self._log_times.clear()
        self._log_times[key] = (now, 0)
        extra = f" ({suppressed} similar suppressed)" if suppressed else ""
        _LOGGER.warning("%s%s", message, extra, exc_info=exc_info)

    # ------------------------------------------------------------------ playback control

    def activate_scene(self, scene_id: str, *, transition: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            self._activate_scene_locked(scene_id, transition_override=transition, keep_playlist=False)
            return self.state()

    def _reset_playback_locked(self) -> None:
        """State shared by every start/stop: nothing from the previous show may leak into the next.

        ``last_linear`` deliberately survives until the next render: it is what the lights still show,
        so it seeds the next transition even when scenes are switched faster than the frame rate.
        """
        self.scene_time_offset = 0.0
        self.paused = False
        self._paused_at = None
        self._held_key = None
        self._held_audio = None
        self.transition = None
        self.live_effect = None
        self.live_effect_fixture_ids = None
        self.live_effect_brightness = 1.0
        self.live_effect_meta = {}
        self.live_param_overrides = {}

    def _activate_scene_locked(self, scene_id: str, *, transition_override: dict[str, Any] | None = None,
                               keep_playlist: bool = False, now: float | None = None) -> None:
        scene = self.store.view()["scenes"].get(scene_id)
        if scene is None:
            raise NotFound(f"scene {scene_id} not found")
        trans = scene.get("transition") or {}
        if transition_override is not None:
            try:
                trans = Transition.model_validate(transition_override).model_dump()
            except ValueError as exc:
                raise ValidationError(f"transition: {exc}") from exc
        now = self.clock() if now is None else now
        from_colors: dict[str, np.ndarray] = {}
        if self.playing and self.last_linear:
            from_colors = self.last_linear  # replaced, never mutated, by the render path
        self._reset_playback_locked()
        self.active_scene_id = scene_id
        self.playing = True
        self.resume_at = now
        if not keep_playlist:
            self.playlist_id = None
            self.playlist_index = 0
        ttype = trans.get("type", "none")
        tdur = float(trans.get("duration", 0.0) or 0.0)
        if ttype != "none" and tdur > 0.0:
            self.transition = {
                "type": ttype,
                "start": now,
                "duration": tdur,
                "from": from_colors,
                "scene_id": scene_id,
            }

    def pause(self) -> dict[str, Any]:
        with self.lock:
            if self.playing and not self.paused:
                now = self.clock()
                self.scene_time_offset = self._elapsed(now)
                self.paused = True
                self._paused_at = now
            return self.state()

    def resume(self) -> dict[str, Any]:
        with self.lock:
            if self.playing and self.paused:
                now = self.clock()
                if self.transition is not None and self._paused_at is not None:
                    # The transition froze with the scene; continue where it stopped.
                    self.transition["start"] += max(0.0, now - self._paused_at)
                self.resume_at = now
                self.paused = False
                self._paused_at = None
                self._held_audio = None
            return self.state()

    def _transition_progress(self, now: float) -> float:
        tr = self.transition
        if tr is None:
            return 1.0
        if self.paused and self._paused_at is not None:
            now = self._paused_at
        return min(max((now - tr["start"]) / max(tr["duration"], 1e-6), 0.0), 1.0)

    def set_blackout(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            self.blackout = bool(enabled)
            return self.state()

    def stop_scene(self, mode: str | None = None) -> dict[str, Any]:
        with self.lock:
            self._stop_locked(self.clock(), mode_override=mode)
            return self.state()

    def _stop_locked(self, now: float, mode_override: str | None = None) -> None:
        if self.send_enabled:
            # Disabled/deleted/re-addressed devices are released by sync(); everything else still
            # showing our output (scene, live effect or test playback) is released here.
            self.transport.sync()
            for did in self.transport.active_ids():
                self.transport.release(did, mode_override)
        self._reset_playback_locked()
        self.active_scene_id = None
        self.playlist_id = None
        self.playlist_index = 0
        self.playing = False
        self.blackout = False
        self.last_linear = None
        self.last_buffers = {}
        self.active_fixture_ids = []
        self.active_device_ids = []
        self.test_overrides.clear()
        self._last_sent_at.clear()
        self._next_due_at.clear()
        self._last_payload.clear()

    def _release_unowned(self) -> None:
        """Release every device we still drive that neither playback nor a test wants any more.

        One rule covers scene/live-effect switches, finished transitions, group/fixture edits while
        playing and expired test playback.
        """
        for did in self.transport.active_ids():
            if did in self.active_device_ids or did in self.test_overrides:
                continue
            self.transport.release(did)
            for timers in (self._last_sent_at, self._next_due_at, self._last_payload):
                timers.pop(did, None)

    def release_all(self) -> dict[str, Any]:
        """Stop playback and release every controlled output."""
        return self.stop_scene(mode=None)

    def start_live_effect(self, effect: dict[str, Any], fixture_ids: list[str] | None = None,
                          *, brightness: float = 1.0, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Ad-hoc live playback of one effect (not added to scenes/groups/effects)."""
        with self.lock:
            # Devices the new target no longer covers are released by the next tick
            # (_release_unowned); shared devices switch seamlessly.
            self._reset_playback_locked()
            self.live_effect = copy.deepcopy(effect)
            self.live_effect_fixture_ids = list(fixture_ids) if fixture_ids is not None else None
            self.live_effect_brightness = max(0.0, min(1.0, float(brightness)))
            self.live_effect_meta = dict(meta or {})
            self.active_scene_id = None
            self.playlist_id = None
            self.playlist_index = 0
            self.playing = True
            self.blackout = False
            self.resume_at = self.clock()
            self.test_overrides.clear()
            return self.state()

    # ------------------------------------------------------------------ playlists

    # Shuffle/jitter are deterministic per (seed, playlist, cycle[, position]): the same seed replays the
    # same show, and stepping back/forward over an item never re-rolls it. The seed is the playlist's own
    # ``seed`` when set, otherwise a per-engine session seed.
    PLAYLIST_MIN_ITEM_S = 0.1
    PLAYLIST_MAX_ITEM_S = 86400.0
    _PL_KEEP_CYCLES = 4

    def _pl_rng(self, pl: dict[str, Any], *tag: Any) -> random.Random:
        seed = pl.get("seed")
        seed = self._pl_seed if seed is None else int(seed)
        return random.Random(":".join(str(t) for t in (seed, pl.get("id", ""), *tag)))

    def _pl_order(self, pl: dict[str, Any], cycle: int) -> list[int]:
        """Item order of one cycle: identity, or a seeded permutation (every item exactly once)."""
        orders = self._pl_orders
        if cycle in orders:
            return orders[cycle]
        n = len(pl["items"])
        order = list(range(n))
        if pl.get("mode", "sequential") == "shuffle" and n > 1:
            self._pl_rng(pl, "order", cycle).shuffle(order)
            prev = orders.get(cycle - 1)
            if prev and order[0] == prev[-1]:  # no immediate repeat across the cycle boundary
                k = self._pl_rng(pl, "swap", cycle).randrange(1, n)
                order[0], order[k] = order[k], order[0]
        orders[cycle] = order
        for old in [c for c in orders if c < cycle - self._PL_KEEP_CYCLES]:
            del orders[old]
        return order

    def _pl_jitter(self, pl: dict[str, Any], cycle: int, pos: int) -> float:
        j = float(pl.get("jitter", 0.0) or 0.0)
        if j <= 0.0:
            return 1.0
        return 1.0 + self._pl_rng(pl, "jitter", cycle, pos).uniform(-j, j)

    def _pl_item_duration(self, pl: dict[str, Any], idx: int) -> float:
        base = float(pl["items"][idx]["duration_s"])
        return min(self.PLAYLIST_MAX_ITEM_S, max(self.PLAYLIST_MIN_ITEM_S, base * self._pl_factor))

    def _pl_enter(self, pl: dict[str, Any], cycle: int, pos: int, *, now: float | None = None) -> None:
        """Activate the item at (cycle, pos); raises NotFound when its scene vanished."""
        order = self._pl_order(pl, cycle)
        idx = order[pos]
        paused = self.paused
        self._activate_scene_locked(pl["items"][idx]["scene_id"], keep_playlist=True, now=now)
        self.playlist_id = pl["id"]
        self.playlist_index = idx
        self._pl_cycle, self._pl_pos = cycle, pos
        self._pl_mode = pl.get("mode", "sequential")
        self._pl_factor = self._pl_jitter(pl, cycle, pos)
        if paused:  # a manual next/prev keeps a paused show paused (on the first frame of the new item)
            self.paused = True
            self._paused_at = self.clock() if now is None else now

    def play_playlist(self, playlist_id: str) -> dict[str, Any]:
        with self.lock:
            snap = self.store.view()
            pl = snap["playlists"].get(playlist_id)
            if pl is None:
                raise NotFound(f"playlist {playlist_id} not found")
            if not pl["items"]:
                raise ValidationError("playlist has no items")
            self._pl_orders = {}
            self.paused = False  # a freshly started playlist always plays
            self._pl_enter(pl, 0, 0)
            return self.state()

    def stop_playlist(self) -> dict[str, Any]:
        with self.lock:
            self.playlist_id = None
            self.playlist_index = 0
            self._pl_orders = {}
            return self.state()

    def _pl_step(self, pl: dict[str, Any], delta: int) -> tuple[int, int] | None:
        """(cycle, pos) after moving ``delta`` (+1/-1) from the current item; None = playlist ends."""
        n = len(pl["items"])
        cycle, pos = self._pl_cycle, self._pl_pos
        if delta > 0:
            if pos + 1 < n:
                return cycle, pos + 1
            return (cycle + 1, 0) if pl.get("loop", True) else None
        if pos > 0:
            return cycle, pos - 1
        if cycle > 0 and (cycle - 1) in self._pl_orders:
            return cycle - 1, n - 1
        return (cycle, n - 1) if pl.get("loop", True) else (cycle, 0)

    def _pl_sync(self, pl: dict[str, Any]) -> None:
        """Re-seat the session after the playlist was edited while running (item count or mode changed)."""
        n = len(pl["items"])
        order = self._pl_orders.get(self._pl_cycle)
        if order is not None and len(order) == n and self._pl_mode == pl.get("mode", "sequential"):
            return
        current = self.playlist_index
        self._pl_orders = {}
        self._pl_cycle += 1  # new permutation; the item that is playing keeps playing
        order = self._pl_order(pl, self._pl_cycle)
        if current in order:
            if pl.get("mode", "sequential") == "shuffle":
                k = order.index(current)
                order[0], order[k] = order[k], order[0]
                self._pl_pos = 0
            else:
                self._pl_pos = order.index(current)
        else:
            self._pl_pos = 0
            self.playlist_index = order[0]
        self._pl_mode = pl.get("mode", "sequential")

    def _playlist_move(self, delta: int, now: float | None = None) -> bool:
        """Advance/step the running playlist. False when it ended (non-looping) or broke."""
        snap = self.store.view()
        pl = snap["playlists"].get(self.playlist_id)
        if pl is None or not pl["items"]:
            self.playlist_id = None
            return False
        self._pl_sync(pl)
        target = self._pl_step(pl, delta)
        if target is None:
            self._stop_locked(self.clock() if now is None else now)
            return False
        try:
            self._pl_enter(pl, *target, now=now)
        except NotFound as exc:
            self._note_error("playlist", f"playlist {self.playlist_id}: {exc}")
            self.playlist_id = None
            return False
        return True

    def next_playlist_item(self) -> dict[str, Any]:
        with self.lock:
            if not self.playlist_id:
                raise ValidationError("no playlist is running")
            self._playlist_move(+1)
            return self.state()

    def previous_playlist_item(self) -> dict[str, Any]:
        with self.lock:
            if not self.playlist_id:
                raise ValidationError("no playlist is running")
            self._playlist_move(-1)
            return self.state()

    def _advance_playlist(self, now: float) -> None:
        if not self.playlist_id:
            return
        snap = self.store.view()
        pl = snap["playlists"].get(self.playlist_id)
        if pl is None or not pl["items"]:
            self.playlist_id = None
            return
        if not self.playing or not self.active_scene_id:
            return
        self._pl_sync(pl)
        idx = min(self.playlist_index, len(pl["items"]) - 1)
        duration = self._pl_item_duration(pl, idx)
        elapsed = self._elapsed(now)
        if elapsed < duration:
            return
        if not self._playlist_move(+1, now):
            return
        # Carry the sub-tick overshoot so long playlists do not drift by a frame per item. After a
        # real stall (suspend, blocked host) start fresh instead of racing through missed items.
        overshoot = elapsed - duration
        if overshoot < min(1.0, self._pl_item_duration(pl, self.playlist_index)):
            self.scene_time_offset = overshoot

    # ------------------------------------------------------------------ schedules

    @staticmethod
    def _due_local_minutes(now_dt: datetime, tz: ZoneInfo) -> list[datetime]:
        """Local wall-clock minutes represented by this instant (naive).

        Normally just the current minute. In the first minute after clocks jump forward it also
        includes the wall times that were skipped, so a 02:30 schedule still runs that night.
        """
        local = now_dt.astimezone(tz).replace(tzinfo=None, second=0, microsecond=0)
        prev = (now_dt - timedelta(minutes=1)).astimezone(tz).replace(tzinfo=None, second=0, microsecond=0)
        gap = int((local - prev).total_seconds() // 60)
        if not 1 < gap <= 180:
            return [local]
        return [prev + timedelta(minutes=i) for i in range(1, gap + 1)]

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
            default_tz = self._settings().get("timezone", "UTC")
            triggered: list[str] = []
            for sch in snap["schedules"].values():
                if not sch.get("enabled"):
                    continue
                if sch["scene_id"] not in snap["scenes"]:
                    continue
                try:
                    tz = ZoneInfo(sch.get("timezone") or default_tz)
                except Exception:  # noqa: BLE001
                    tz = ZoneInfo("UTC")
                due = None
                for minute in self._due_local_minutes(now_dt, tz):
                    if sch["days"] and minute.weekday() not in sch["days"]:
                        continue
                    if minute.strftime("%H:%M") in sch["times"]:
                        due = minute
                if due is None:
                    continue
                # Keyed by local wall time, so the repeated hour at the end of DST fires once.
                key = f"{sch['id']}|{due.strftime('%Y-%m-%d|%H:%M')}"
                if key in self._fired_schedules:
                    continue
                self._fired_schedules[key] = due.date().isoformat()
                try:
                    self._activate_scene_locked(sch["scene_id"])
                except Exception as exc:  # noqa: BLE001
                    self._note_error(f"schedule {sch['id']}",
                                     f"schedule {sch['id']} could not activate scene: {exc}")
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
            if self.send_enabled:
                self._release_unowned()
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
            self._param_epoch += 1
            return self.state()

    def clear_effect_overrides(self, assignment_index: int | None = None) -> dict[str, Any]:
        with self.lock:
            if assignment_index is None:
                self.live_param_overrides = {}
            else:
                self.live_param_overrides.pop(int(assignment_index), None)
            self._param_epoch += 1
            return self.state()

    def clear_effect_param(self, assignment_index: int, layer: int, param: str) -> dict[str, Any]:
        """Drop one live override, returning that parameter to its stored value."""
        with self.lock:
            bucket = self.live_param_overrides.get(int(assignment_index), {})
            layer_bucket = bucket.get(str(int(layer)), {})
            layer_bucket.pop(param, None)
            if not layer_bucket:
                bucket.pop(str(int(layer)), None)
            if not bucket:
                self.live_param_overrides.pop(int(assignment_index), None)
            self._param_epoch += 1
            return self.state()

    def _overrides_for(self, scene: dict[str, Any], effects: dict[str, Any]) -> dict[int, Any] | None:
        """Live overrides that still fit the scene as it is stored *now*.

        The scene or its effects may have been edited since the override was set: an override whose
        assignment, layer or parameter no longer exists is dropped instead of failing every frame.
        """
        if not self.live_param_overrides:
            return None
        assignments = scene.get("assignments", [])
        for ai in list(self.live_param_overrides):
            layers = []
            if ai < len(assignments):
                layers = (effects.get(assignments[ai]["effect_id"]) or {}).get("layers", [])
            bucket = self.live_param_overrides[ai]
            for li in list(bucket):
                gen = fx.GENERATORS.get(layers[int(li)]["type"]) if int(li) < len(layers) else None
                names = {spec["name"] for spec in gen.params} if gen is not None else set()
                for name in [n for n in bucket[li] if n not in names]:
                    del bucket[li][name]
                if not bucket[li]:
                    del bucket[li]
            if not bucket:
                del self.live_param_overrides[ai]
        return self.live_param_overrides or None

    # ------------------------------------------------------------------ transitions

    def _blend_transition(self, from_c: dict[str, np.ndarray], new_c: dict[str, np.ndarray],
                          p: float, ttype: str) -> dict[str, np.ndarray]:
        p = min(max(p, 0.0), 1.0)
        out: dict[str, np.ndarray] = {}
        for fid in set(from_c) | set(new_c):
            old = from_c.get(fid)
            new = new_c.get(fid)
            if old is not None and new is not None and old.shape != new.shape:
                old = None  # the fixture was resized mid-transition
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
                self._note_error(f"encode {did}", f"encoding {did}: {exc}")
        return out

    def _send_due(self, dev: dict[str, Any], now: float, target_fps: float) -> bool:
        """Per-device ``max_fps`` limiter.

        Due times advance by whole periods, so the average rate is exact even though ticks jitter.
        Without a limit below the engine rate every tick is sent: the loop already paces them, and
        comparing jittered timestamps against the period would randomly drop frames.
        """
        did = dev["id"]
        max_fps = float(dev.get("max_fps", 0.0) or 0.0)
        if max_fps <= 0.0 or max_fps >= target_fps:
            self._next_due_at.pop(did, None)
            return True
        period = 1.0 / max_fps
        due = self._next_due_at.get(did)
        if due is None or due - now > period:  # first frame, or the limit was raised
            self._next_due_at[did] = now + period
            return True
        if now < due - 0.25 / target_fps:
            return False
        self._next_due_at[did] = due + period if due + period > now else now + period
        return True

    def _send_buffers(self, snapshot: dict[str, dict[str, Any]], bufs: dict[str, np.ndarray],
                      now: float, settings: dict[str, Any], *, held: bool) -> None:
        """Send this tick's frames. ``held`` (paused) sends only changes plus keepalives."""
        target_fps = max(1.0, float(settings.get("target_fps", 30.0)))
        keepalive_hz = float(settings.get("keepalive_hz", 1.0))
        for did, buf in bufs.items():
            dev = snapshot["devices"].get(did)
            if dev is None or not dev.get("output_enabled", True):
                continue
            if held:
                prev = self._last_payload.get(did)
                last = self._last_sent_at.get(did)
                changed = prev is None or not np.array_equal(prev, buf)
                keepalive = keepalive_hz > 0 and (last is None or now - last >= 1.0 / keepalive_hz - 1e-9)
                if not changed and not keepalive:
                    continue
            if not self._send_due(dev, now, target_fps):
                self.stale_frames_skipped += 1
                continue
            if self.send_enabled:
                try:
                    ok = self.transport.send(dev, buf)
                except Exception as exc:  # noqa: BLE001 - isolate device failures from the loop
                    self._note_error(f"send {did}", f"send {did}: {exc}")
                    continue
                if not ok:
                    continue
            self._last_sent_at[did] = now
            self._last_payload[did] = buf

    # ------------------------------------------------------------------ audio

    def _audio_for_tick(self) -> AudioSnapshot:
        """Apply changed audio settings, then take the single snapshot shared by this frame."""
        try:
            rev = self.store.revision
            if rev != self._audio_rev:
                # Revision first, settings second: a change landing in between is applied again on the
                # next tick. The other way round, old settings would be marked as current for good.
                self._audio_rev = rev
                self.audio.apply_settings(self._settings().get("audio"))
            return self.audio.snapshot()
        except Exception as exc:  # noqa: BLE001 - audio problems must never stop the render loop
            self._log_limited("audio", f"audio snapshot failed: {exc}")
            return SILENT

    # ------------------------------------------------------------------ tick / loop

    def _render_frame(self, snapshot: dict[str, dict[str, Any]], settings: dict[str, Any],
                      now: float, audio_snap: AudioSnapshot) -> None:
        """Render and encode the active scene / live effect into last_linear / last_buffers."""
        t = self._elapsed(now)
        scene = snapshot["scenes"].get(self.active_scene_id) if self.active_scene_id else None
        try:
            if self.live_effect is not None:
                source_gain = float(self.live_effect_brightness)
                colors = self.compositor.render_live_effect(
                    self.live_effect, self.live_effect_fixture_ids, t, audio_snap)
            else:
                assert scene is not None
                source_gain = float(scene.get("master_brightness", 1.0))
                colors = self.compositor.render_scene(
                    scene, t, self._overrides_for(scene, snapshot["effects"]), audio_snap)
            # Scene/live brightness is baked in before blending so a transition between scenes of
            # different brightness fades smoothly instead of re-scaling the outgoing look.
            if source_gain != 1.0:
                colors = {fid: arr * source_gain for fid, arr in colors.items()}
            if self.transition is not None:
                p = self._transition_progress(now)
                if p >= 1.0:
                    self.transition = None
                else:
                    colors = self._blend_transition(self.transition["from"], colors, p, self.transition["type"])
        except Exception as exc:  # noqa: BLE001 - rendering failure surfaces but loop survives
            self._note_error("render", f"render: {exc}", exc_info=True)
            # Hold the previous look: going dark (or releasing devices) on one bad frame is worse.
            colors = self.last_linear or {}

        gain = float(settings.get("master_brightness", 1.0))
        self.last_linear = colors
        self.last_gain = gain
        self.last_buffers = self._encode_buffers(snapshot, colors, gain)
        self.active_fixture_ids = sorted(colors)
        fixtures, devices = snapshot["fixtures"], snapshot["devices"]
        targets = {fixtures[fid]["device_id"] for fid in colors if fid in fixtures}
        self.active_device_ids = sorted(d for d in targets
                                        if d in devices and devices[d].get("output_enabled", True))
        self.frames_rendered += 1

    def _tick_tests(self, snapshot: dict[str, dict[str, Any]], now: float) -> None:
        """Explicit bounded test playback (never affects the active scene)."""
        for did in list(self.test_overrides):
            ov = self.test_overrides[did]
            dev = snapshot["devices"].get(did)
            if now >= ov["until"] or dev is None or not dev.get("output_enabled", True):
                del self.test_overrides[did]
                continue
            if did in self.active_device_ids:
                continue
            bpp = 3 if dev["channels"] == "RGB" else 4
            if ov["buffer"].shape != (dev["pixel_count"], bpp):
                del self.test_overrides[did]
                continue
            last = ov.get("last_sent")
            if last is not None and (now - last) < 0.1 - 1e-9:
                continue
            ov["last_sent"] = now
            if self.send_enabled:
                try:
                    self.transport.send(dev, ov["buffer"])
                except Exception as exc:  # noqa: BLE001
                    self._note_error(f"send {did}", f"test send {did}: {exc}")

    def tick(self, now: float | None = None) -> None:
        """Render and transmit one frame at monotonic time `now`."""
        with self.lock:
            now = float(self.clock() if now is None else now)
            perf0 = time.perf_counter()
            if self.send_enabled:
                for did in self.transport.sync():
                    self._last_payload.pop(did, None)
            revision = self.store.revision  # before reading anything it versions
            settings = self._settings()
            target_fps = max(1.0, float(settings.get("target_fps", 30.0)))
            audio_snap = self._audio_for_tick()

            if self._last_tick_at is not None and (now - self._last_tick_at) > (1.5 / target_fps):
                self.overruns += 1
            self._last_tick_at = now
            self.tick_count += 1

            self._advance_playlist(now)
            if self._last_schedule_check is None or (now - self._last_schedule_check) >= 1.0:
                self._last_schedule_check = now
                try:
                    self.check_schedules()
                except Exception as exc:  # noqa: BLE001
                    self._note_error("schedule", f"schedule check: {exc}")

            # One view for the whole frame, taken after playback state settled for this tick.
            snapshot = self.store.view()
            if self.active_scene_id and self.active_scene_id not in snapshot["scenes"]:
                self._stop_locked(now)  # the active scene was deleted; stop cleanly

            if self.playing and (self.live_effect is not None or self.active_scene_id):
                if self.paused:
                    # Hold the frame, but keep honouring edits, brightness and live parameters.
                    if self._held_audio is None:
                        self._held_audio = audio_snap
                    if self._held_key != (revision, self._param_epoch):
                        self._render_frame(snapshot, settings, now, self._held_audio)
                else:
                    self._render_frame(snapshot, settings, now, audio_snap)
                    self._render_window.append(now)
                self._held_key = (revision, self._param_epoch)
                bufs = self.last_buffers
                if self.blackout:
                    bufs = {did: np.zeros_like(b) for did, b in bufs.items()}
                self._send_buffers(snapshot, bufs, now, settings, held=self.paused)
            while self._render_window and now - self._render_window[0] > 2.0:
                self._render_window.popleft()

            self._tick_tests(snapshot, now)
            if self.send_enabled:
                self._release_unowned()

            self._frame_ms.append((time.perf_counter() - perf0) * 1000.0)

    async def _loop(self) -> None:
        next_t = self.clock()
        interval = 1.0 / 30.0
        while True:
            try:
                interval = 1.0 / max(1.0, float(self._settings().get("target_fps", 30.0)))
                self.tick()
            except Exception as exc:  # noqa: BLE001 - loop must survive
                self._note_error("loop", f"{type(exc).__name__}: {exc}", exc_info=True)
            next_t += interval
            delay = next_t - self.clock()
            if delay < 0:
                # Overrun: skip the missed frames, and still give API/WebSocket tasks a turn.
                next_t = self.clock()
                delay = 0.001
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
        # Each step runs even if an earlier one fails: outputs, audio and sockets must all go away.
        with self.lock:
            try:
                self._stop_locked(self.clock())
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("stopping playback failed: %s", exc)
            try:
                self.audio.close()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("closing audio failed: %s", exc)
            self._audio_rev = -1
            self.transport.close()

    @property
    def loop_running(self) -> bool:
        return self._task is not None and not self._task.done()

    # ------------------------------------------------------------------ introspection

    def _measured_fps(self, now: float) -> float:
        if len(self._render_window) < 2 or now - self._render_window[-1] > 2.0:
            return 0.0
        span = self._render_window[-1] - self._render_window[0]
        if span <= 1e-6:
            return 0.0
        return (len(self._render_window) - 1) / span

    def state(self) -> dict[str, Any]:
        with self.lock:
            now = self.clock()
            settings = self._settings()
            elapsed = self._elapsed(now) if self.playing else 0.0
            master = float(settings.get("master_brightness", 1.0))
            live = None
            if self.live_effect is not None:
                live = {
                    "name": self.live_effect.get("name") or self.live_effect.get("id") or "Live effect",
                    "brightness": self.live_effect_brightness,
                    "fixture_ids": None if self.live_effect_fixture_ids is None else list(self.live_effect_fixture_ids),
                    "fixture_count": len(self.live_effect_fixture_ids) if self.live_effect_fixture_ids is not None else None,
                    "target": self.live_effect_meta,
                }
            preview: dict[str, list[int]] = {}
            if self.last_linear:
                try:
                    preview = self.compositor.preview_colors(self.last_linear, master)
                except Exception:  # noqa: BLE001
                    preview = {}
            transition = None
            if self.transition is not None:
                tr = self.transition
                transition = {"type": tr["type"], "progress": self._transition_progress(now),
                              "scene_id": tr["scene_id"]}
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
                "playlist": self._playlist_state(),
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
                # Copied: the caller serialises this after the lock is released.
                "live_overrides": copy.deepcopy(self.live_param_overrides),
                "loop_running": self.loop_running,
                "uptime_s": max(0.0, now - self.started_at),
                "last_loop_error": self.last_loop_error,
                "audio": self._audio_state(),
            }

    def _playlist_state(self) -> dict[str, Any] | None:
        if not self.playlist_id:
            return None
        pl = self.store.view()["playlists"].get(self.playlist_id)
        if pl is None or not pl["items"]:
            return None
        n = len(pl["items"])
        order = self._pl_orders.get(self._pl_cycle) or list(range(n))
        idx = min(self.playlist_index, n - 1)
        return {
            "mode": pl.get("mode", "sequential"),
            "jitter": float(pl.get("jitter", 0.0) or 0.0),
            "cycle": self._pl_cycle,
            "position": self._pl_pos,
            "order": list(order),
            "item_duration_s": self._pl_item_duration(pl, idx),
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
