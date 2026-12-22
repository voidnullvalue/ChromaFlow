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
import threading
import time
from typing import Any

_LOGGER = logging.getLogger("chromaflow.mqtt")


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
        self._teardown()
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

    def _teardown(self) -> None:
        client = self.client
        self.client = None
        connected = self.connected
        self.connected = False
        if client is None:
            return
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
        self.engine.activate_scene(payload)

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
        hz = float(cfg.get("publish_hz", 1.0))
        now = time.monotonic()
        if not force and now - self.last_publish_at < 1.0 / max(hz, 0.1):
            return
        try:
            state = self.engine.state()
            state.pop("test_overrides", None)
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

    def status(self) -> dict[str, Any]:
        cfg = self.store.get_settings().get("mqtt") or {}
        return {
            "enabled": bool(cfg.get("enabled")),
            "connected": self.connected,
            "last_error": self.last_error,
            "published_count": self.published_count,
            "commands_handled": self.commands_handled,
            "topic_prefix": cfg.get("topic_prefix"),
        }
