"""Optional MQTT control-plane integration.

Topics (prefix configurable, default ``chromaflow``):

  {prefix}/availability          retained "online"/"offline" (LWT)
  {prefix}/state                 retained JSON state snapshot
  {prefix}/scene/set             scene id, or "off" to stop
  {prefix}/playlist/set          playlist id, or "off" to stop playlist mode
  {prefix}/brightness/set        master brightness 0..100 (%)
  {prefix}/pause/set             "on"/"off"
  {prefix}/blackout/set          "on"/"off"
  {prefix}/release/set           any payload releases all outputs
  {prefix}/effect/param/set      JSON {"assignment":0,"layer":0,"param":"speed","value":0.5};
                                 {"value":null} clears that override; "clear" clears all
  {prefix}/effect/param/clear    any payload clears all live parameter overrides

Optional Home Assistant discovery (``mqtt.ha_discovery``, off by default) additionally publishes
retained configs under ``{ha_prefix}/{component}/{node}/{object}/config`` (default ha_prefix
``homeassistant``; node = sanitised client id) for: ``number`` master brightness, ``switch`` blackout,
``switch`` pause, ``select`` scene (options are scene names, plus "off"), ``button`` release outputs, and
the retained ``{prefix}/scene/active`` topic carrying the active scene's option label. Switching the flag
off (or disabling MQTT) publishes empty retained payloads on those topics so the entities disappear.

The bridge only subscribes to command topics and only publishes on state
topics, so state is never fed back into commands. Command handlers are
marshalled onto the asyncio event loop to run in sequence with the render
loop. MQTT is optional control plane only; pixel transport is always DDP or
E1.31/sACN.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from typing import Any

_LOGGER = logging.getLogger("chromaflow.mqtt")

SCENE_OFF = "off"


class MqttBridge:
    def __init__(self, engine, store):
        self.engine = engine
        self.store = store
        self.client = None
        self.connected = False
        self.last_error: str | None = None
        self.last_publish_at: float = 0.0
        self.published_count = 0
        self.commands_handled = 0
        self._signature: tuple | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()  # serialises start/stop; paho callbacks never take it
        self._prefix = "chromaflow"  # prefix the running client was started with
        self._last_fingerprint: str | None = None
        # Home Assistant discovery: topic -> payload currently retained on the broker (this session).
        self._ha_published: dict[str, str] = {}
        self._ha_key: tuple | None = None  # what the last reconcile was computed from
        self._ha_force = False
        self._ha_scene_label: str | None = None

    # ------------------------------------------------------------------ lifecycle

    def _signature_of(self, cfg: dict[str, Any]) -> tuple:
        return (
            bool(cfg.get("enabled")), cfg.get("host"), cfg.get("port"), cfg.get("username"),
            cfg.get("password"), cfg.get("topic_prefix"), cfg.get("client_id"),
        )

    def sync(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """(Re)start or stop the client to match the settings.

        May block for a few seconds while a client that is stuck connecting shuts down, so callers
        on the event loop must run it in a worker thread.
        """
        with self._lock:
            self._sync_locked(loop)

    def _sync_locked(self, loop: asyncio.AbstractEventLoop | None) -> None:
        cfg = self.store.get_settings().get("mqtt", {})
        sig = self._signature_of(cfg)
        if sig == self._signature:
            self._loop = loop or self._loop
            return
        self._teardown(clear_discovery=not (cfg.get("enabled") and cfg.get("ha_discovery")))
        self._signature = sig
        self._loop = loop or self._loop
        if not cfg.get("enabled"):
            return
        try:
            import paho.mqtt.client as mqtt
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"paho-mqtt unavailable: {exc}"
            return
        try:
            try:
                client = mqtt.Client(
                    mqtt.CallbackAPIVersion.VERSION2,
                    client_id=cfg.get("client_id") or "chromaflow",
                    clean_session=True,
                )
            except (AttributeError, TypeError):
                client = mqtt.Client(client_id=cfg.get("client_id") or "chromaflow", clean_session=True)
            if cfg.get("username"):
                client.username_pw_set(cfg["username"], cfg.get("password") or None)
            prefix = self._prefix = cfg.get("topic_prefix", "chromaflow").strip("/")
            client.will_set(f"{prefix}/availability", "offline", retain=True)
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            self.last_error = None  # before the network thread can report a refused connection
            client.connect_async(cfg.get("host", "127.0.0.1"), int(cfg.get("port", 1883)), keepalive=30)
            client.loop_start()
            self.client = client
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.client = None
            _LOGGER.warning("MQTT start failed: %s", exc)

    def _teardown(self, clear_discovery: bool = False) -> None:
        """Stop the client. ``clear_discovery`` removes our Home Assistant entities first (they are retained)."""
        client = self.client
        self.client = None
        connected = self.connected
        self.connected = False
        if client is None:
            return
        try:
            if connected and clear_discovery and self._ha_published:
                self._ha_clear(client)
        except Exception:  # noqa: BLE001
            pass
        if clear_discovery:
            self._ha_published = {}  # cleared above (or unreachable): nothing more we can do
        # else: keep what we published so the next connection can remove entries that are no longer wanted
        self._ha_key = None
        try:
            if connected:
                # The old prefix: settings may already name a new one.
                info = client.publish(f"{self._prefix}/availability", "offline", retain=True)
                info.wait_for_publish(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            client.disconnect()
        except Exception:  # noqa: BLE001
            pass
        try:
            client.loop_stop()
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT network thread did not stop cleanly: %s", exc)

    def close(self) -> None:
        with self._lock:
            self._teardown()
            self._signature = None

    # ------------------------------------------------------------------ paho callbacks

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:  # noqa: N802
        if client is not self.client and self.client is not None:
            return  # a replaced client connecting late
        try:
            prefix = self._prefix
            if getattr(reason_code, "is_failure", False) if hasattr(reason_code, "is_failure") else (reason_code != 0):
                self.last_error = f"connect refused: {reason_code}"
                self.connected = False
                return
            self.connected = True
            self.last_error = None
            client.publish(f"{prefix}/availability", "online", retain=True)
            client.subscribe([
                (f"{prefix}/scene/set", 1),
                (f"{prefix}/playlist/set", 1),
                (f"{prefix}/brightness/set", 1),
                (f"{prefix}/pause/set", 1),
                (f"{prefix}/blackout/set", 1),
                (f"{prefix}/release/set", 1),
                (f"{prefix}/effect/param/set", 1),
                (f"{prefix}/effect/param/clear", 1),
            ])
            self._last_fingerprint = None
            self.last_publish_at = 0.0
            self._ha_force = True  # retained configs are re-sent after every (re)connect
            self._ha_key = None
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    def _on_disconnect(self, client, userdata, *args) -> None:  # noqa: N802
        self.connected = False

    def _on_message(self, client, userdata, msg) -> None:  # noqa: N802
        try:
            prefix = self._prefix
            topic = msg.topic
            payload = msg.payload.decode("utf-8", errors="replace").strip()
            if not topic.startswith(prefix + "/"):
                return
            suffix = topic[len(prefix) + 1:]
            handler = {
                "scene/set": lambda p: self._cmd_scene(p),
                "playlist/set": lambda p: self._cmd_playlist(p),
                "brightness/set": lambda p: self._cmd_brightness(p),
                "pause/set": lambda p: self.engine.pause() if p.lower() in ("on", "1", "true") else self.engine.resume(),
                "blackout/set": lambda p: self.engine.set_blackout(p.lower() in ("on", "1", "true")),
                "release/set": lambda p: self.engine.release_all(),
                "effect/param/set": self._cmd_effect_param,
                "effect/param/clear": lambda p: self.engine.clear_effect_overrides(),
            }.get(suffix)
            if handler is None:
                return
            if suffix == "scene/set" and msg.retain:
                return
            if msg.retain:
                # Retained command messages are replayed on subscribe; ignore them so a
                # reconnect never unexpectedly starts playback.
                return
            self.commands_handled += 1

            def run() -> None:
                try:
                    handler(payload)
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"command {suffix} failed: {exc}"
                    _LOGGER.warning("MQTT command %s failed: %s", suffix, exc)

            loop = self._loop
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(run)
            else:
                run()
            self._last_fingerprint = None
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    # ------------------------------------------------------------------ commands

    def _cmd_scene(self, payload: str) -> None:
        if payload.lower() in ("off", "stop", "none", ""):
            self.engine.stop_scene()
            return
        scenes = self.store.view()["scenes"]
        if payload in scenes:
            self.engine.activate_scene(payload)
            return
        # Home Assistant's select sends the option label (the scene name).
        target = dict(self.scene_options()).get(payload)
        if target is None:
            low = payload.lower()
            matches = [sid for label, sid in self.scene_options() if label.lower() == low]
            target = matches[0] if len(matches) == 1 else None
        self.engine.activate_scene(target or payload)

    def scene_options(self) -> list[tuple[str, str]]:
        """(label, scene id) pairs: the scene name, with the id appended when names collide."""
        scenes = self.store.view()["scenes"]
        counts: dict[str, int] = {}
        for sc in scenes.values():
            counts[sc["name"]] = counts.get(sc["name"], 0) + 1
        out = [(sc["name"] if counts[sc["name"]] == 1 else f"{sc['name']} [{sid}]", sid) for sid, sc in scenes.items()]
        return sorted(out, key=lambda t: (t[0].lower(), t[1]))

    def _cmd_playlist(self, payload: str) -> None:
        if payload.lower() in ("off", "stop", "none", ""):
            self.engine.stop_playlist()
            return
        self.engine.play_playlist(payload)

    def _cmd_brightness(self, payload: str) -> None:
        try:
            pct = float(payload)
        except ValueError as exc:
            raise ValueError("brightness must be 0..100") from exc
        if not 0.0 <= pct <= 100.0:
            raise ValueError("brightness must be 0..100")
        self.store.set_settings({"master_brightness": round(pct / 100.0, 4)})

    def _cmd_effect_param(self, payload: str) -> None:
        if payload.strip().lower() == "clear":
            self.engine.clear_effect_overrides()
            return
        try:
            data = json.loads(payload)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("effect/param/set expects JSON with assignment, layer, param, value") from exc
        if not isinstance(data, dict) or "param" not in data:
            raise ValueError("effect/param/set expects JSON with assignment, layer, param, value")
        assignment = int(data.get("assignment", data.get("assignment_index", 0)))
        layer = int(data.get("layer", 0))
        param = str(data["param"])
        value = data.get("value")
        if value is None:
            self.engine.clear_effect_param(assignment, layer, param)
            return
        self.engine.set_effect_param(assignment, layer, param, value)

    # ------------------------------------------------------------------ publishing

    def publish_state(self, force: bool = False) -> None:
        client = self.client
        if client is None or not self.connected:
            return
        cfg = self.store.get_settings().get("mqtt") or {}
        try:
            self._reconcile_discovery(client, cfg)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"home assistant discovery: {exc}"
        hz = float(cfg.get("publish_hz", 1.0))
        now = time.monotonic()
        if not force and now - self.last_publish_at < 1.0 / max(hz, 0.1):
            return
        try:
            state = self.engine.state()
            state.pop("test_overrides", None)
            self._publish_active_scene(client, cfg, state)
            fingerprint = json.dumps(
                {k: v for k, v in state.items() if k not in ("scene_time", "uptime_s")},
                sort_keys=True, default=str,
            )
            if not force and fingerprint == self._last_fingerprint and now - self.last_publish_at < 5.0:
                return
            self._last_fingerprint = fingerprint
            client.publish(f"{self._prefix}/state", json.dumps(state, default=str), retain=True)
            self.published_count += 1
            self.last_publish_at = now
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)

    # ------------------------------------------------------------------ Home Assistant discovery

    @staticmethod
    def _node_id(cfg: dict[str, Any]) -> str:
        return re.sub(r"[^A-Za-z0-9_-]", "_", str(cfg.get("client_id") or "chromaflow")) or "chromaflow"

    def ha_configs(self, cfg: dict[str, Any]) -> dict[str, str]:
        """Desired retained discovery messages: topic -> JSON payload."""
        from . import __version__

        prefix = self._prefix
        ha = str(cfg.get("ha_discovery_prefix") or "homeassistant").strip("/")
        node = self._node_id(cfg)
        device = {"identifiers": [node], "name": "ChromaFlow", "manufacturer": "ChromaFlow",
                  "model": "Spatial lighting engine", "sw_version": __version__}
        common = {"availability_topic": f"{prefix}/availability", "payload_available": "online",
                  "payload_not_available": "offline", "device": device}
        state = f"{prefix}/state"

        def entity(component: str, obj: str, name: str, **fields: Any) -> tuple[str, str]:
            body = {"name": name, "unique_id": f"{node}_{obj}", "object_id": f"{node}_{obj}", **common, **fields}
            return f"{ha}/{component}/{node}/{obj}/config", json.dumps(body, sort_keys=True)

        options = [SCENE_OFF] + [label for label, _ in self.scene_options()]
        items = [
            entity("number", "master_brightness", "Master brightness", command_topic=f"{prefix}/brightness/set",
                   state_topic=state, value_template="{{ (value_json.master_brightness * 100) | round(0) | int }}",
                   min=0, max=100, step=1, unit_of_measurement="%", mode="slider", icon="mdi:brightness-6"),
            entity("switch", "blackout", "Blackout", command_topic=f"{prefix}/blackout/set", state_topic=state,
                   value_template="{{ 'on' if value_json.blackout else 'off' }}", payload_on="on",
                   payload_off="off", state_on="on", state_off="off", icon="mdi:lightbulb-off"),
            entity("switch", "paused", "Paused", command_topic=f"{prefix}/pause/set", state_topic=state,
                   value_template="{{ 'on' if value_json.paused else 'off' }}", payload_on="on",
                   payload_off="off", state_on="on", state_off="off", icon="mdi:pause"),
            entity("select", "scene", "Scene", command_topic=f"{prefix}/scene/set",
                   state_topic=f"{prefix}/scene/active", options=options, icon="mdi:palette"),
            entity("button", "release", "Release outputs", command_topic=f"{prefix}/release/set",
                   payload_press="release", icon="mdi:stop-circle-outline"),
        ]
        return dict(items)

    def _ha_clear(self, client) -> None:
        for topic in list(self._ha_published):
            client.publish(topic, "", retain=True)
        client.publish(f"{self._prefix}/scene/active", "", retain=True)
        self._ha_published = {}
        self._ha_scene_label = None

    def _reconcile_discovery(self, client, cfg: dict[str, Any]) -> None:
        """Make the broker's retained discovery messages match the settings (publish, update or remove)."""
        enabled = bool(cfg.get("enabled") and cfg.get("ha_discovery"))
        if not enabled and not self._ha_published:
            return
        desired = self.ha_configs(cfg) if enabled else {}
        key = (self._prefix, tuple(sorted(desired.items())))
        if key == self._ha_key and not self._ha_force:
            return
        for topic in [t for t in self._ha_published if t not in desired]:
            client.publish(topic, "", retain=True)
            del self._ha_published[topic]
        for topic, payload in desired.items():
            if self._ha_force or self._ha_published.get(topic) != payload:
                client.publish(topic, payload, retain=True)
                self._ha_published[topic] = payload
        if not enabled:
            client.publish(f"{self._prefix}/scene/active", "", retain=True)
            self._ha_scene_label = None
        self._ha_key = key
        self._ha_force = False
        if enabled:
            self._ha_scene_label = None  # republish the active scene right after the configs

    def _publish_active_scene(self, client, cfg: dict[str, Any], state: dict[str, Any]) -> None:
        if not (cfg.get("enabled") and cfg.get("ha_discovery")):
            return
        sid = state.get("active_scene_id")
        label = SCENE_OFF
        if sid:
            label = next((lb for lb, i in self.scene_options() if i == sid), SCENE_OFF)
        if label != self._ha_scene_label:
            client.publish(f"{self._prefix}/scene/active", label, retain=True)
            self._ha_scene_label = label

    def status(self) -> dict[str, Any]:
        cfg = self.store.get_settings().get("mqtt") or {}
        return {
            "enabled": bool(cfg.get("enabled")),
            "connected": self.connected,
            "last_error": self.last_error,
            "published_count": self.published_count,
            "commands_handled": self.commands_handled,
            "topic_prefix": cfg.get("topic_prefix"),
            "ha_discovery": bool(cfg.get("ha_discovery")),
            "ha_entities": len(self._ha_published),
        }
