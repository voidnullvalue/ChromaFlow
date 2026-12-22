"""UDP transport for DDP and E1.31/sACN endpoints.

One link owns one device endpoint. Frames are sent without queues; if a
device is rate limited, the frame is skipped rather than buffered so stale
output never accumulates. UDP is one-way: a successful sendto() only proves
the kernel accepted the datagram, never that a receiver displayed it.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from typing import Any

import numpy as np

from .protocols.ddp import DDPFrameEncoder
from .protocols.sacn import (
    SACN_PORT,
    SACNFrameEncoder,
    make_cid,
    multicast_group,
)

_LOGGER = logging.getLogger("chromaflow.transport")

_CHANNELS = {"RGB": 3, "RGBW": 4}


def encode_channel_bytes(device: dict[str, Any], buf: np.ndarray) -> bytes:
    """Flatten a compositor-encoded (pixel_count, channels) buffer to bytes."""
    bpp = _CHANNELS[device["channels"]]
    arr = np.asarray(buf, dtype=np.uint8)
    if arr.shape != (device["pixel_count"], bpp):
        raise ValueError(
            f"buffer shape {arr.shape} does not match device {device['id']} "
            f"({device['pixel_count']} px, {device['channels']})"
        )
    return arr.tobytes()


class DeviceLink:
    def __init__(self, device: dict[str, Any]):
        self.device_id = device["id"]
        self.device = dict(device)
        self.protocol = device["protocol"]
        self.host = device["host"]
        self.port = int(device["port"])
        self.address: str | None = None
        self.resolve_error: str | None = None
        self.sock: socket.socket | None = None
        self._resolve_retry_at = 0.0
        self._attempt_at = 0.0
        self._resolve_thread: threading.Thread | None = None
        self._resolve_result: str | None = None
        self._resolve_failed: str | None = None

        self.packets_sent = 0
        self.bytes_sent = 0
        self.errors = 0
        self.consecutive_errors = 0
        self.last_error: str | None = None
        self.last_error_at: float | None = None
        self.last_ok_at: float | None = None
        self.last_send_at: float | None = None
        self.frames_skipped = 0
        self.frames_encoded = 0
        # True while the receiver is showing frames from this link (sent since the last release).
        self.active = False

        self.ddp: DDPFrameEncoder | None = None
        self.sacn: SACNFrameEncoder | None = None
        if self.protocol == "ddp":
            self.ddp = DDPFrameEncoder(
                channels=_CHANNELS[device["channels"]],
                payload_pixels=int(device["payload_pixels"]),
                base_offset_pixels=int(device["offset_pixels"]),
                destination_id=int(device["destination_id"]),
                push=bool(device["push"]),
            )
        else:
            self.sacn = SACNFrameEncoder(
                source_name=device["source_name"] or "ChromaFlow",
                start_universe=int(device["universe"]),
                universe_size=int(device["universe_size"]),
                channel_offset=int(device["channel_offset"]),
                priority=int(device["priority"]),
                cid=make_cid(f"{device['id']}|{device['source_name']}"),
            )

    # ------------------------------------------------------------------ socket

    def _resolve_worker(self) -> None:
        try:
            infos = socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_DGRAM)
            self._resolve_result = str(infos[0][4][0])
            self.resolve_error = None
            self._resolve_retry_at = 0.0
        except OSError as exc:
            msg = f"address resolution failed for {self.host}: {exc}"
            self.resolve_error = msg
            self._resolve_failed = msg
            self._resolve_retry_at = time.time() + 10.0
        finally:
            self._resolve_thread = None

    def open(self) -> None:
        if self.sock is not None:
            return
        now = time.time()
        if self._resolve_result is not None:
            self.address = self._resolve_result
            self._resolve_result = None
            self.resolve_error = None
        elif self._resolve_failed is not None:
            msg = self._resolve_failed
            self._resolve_failed = None
            self.resolve_error = msg
            self.address = None
            self._resolve_retry_at = now + 10.0
            # Do not flood diagnostics: record an unresolved host at most once per minute.
            if self.last_error != msg or self.last_error_at is None or (now - self.last_error_at) >= 60.0:
                self._record_error(msg)
            return
        elif self.address is None:
            if self.protocol == "sacn" and self.device.get("multicast", True):
                # Multicast destinations derive from the universe; the host is informational only.
                self.address = self.host
        if self.address is None:
            if self._resolve_thread is not None:
                return
            if now < self._resolve_retry_at:
                return
            try:
                ipaddress.IPv4Address(self.host)
                self.address = self.host
                self.resolve_error = None
            except ValueError:
                # Never block the render loop on DNS/mDNS: resolve on a daemon thread.
                self._resolve_thread = threading.Thread(
                    target=self._resolve_worker, name=f"resolve-{self.device_id}", daemon=True
                )
                self._resolve_thread.start()
                return
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            if self.protocol == "sacn" and self.device.get("multicast", True):
                try:
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 16)
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
                except OSError:
                    pass
            self.sock = sock
        except OSError as exc:
            self.resolve_error = f"socket creation failed: {exc}"
            self.sock = None
            self._resolve_retry_at = now + 10.0
            self._record_error(self.resolve_error)

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    # ------------------------------------------------------------------ send

    def destination_for(self, universe: int | None = None) -> tuple[str, int]:
        if self.protocol == "sacn" and universe is not None and self.device.get("multicast", True):
            return multicast_group(universe), SACN_PORT if self.device.get("port") is None else self.port
        return (self.address or self.host), self.port

    def _send_packets(self, packets: list[tuple[str, int, bytes]]) -> bool:
        now = time.time()
        if self.sock is None:
            if now >= self._resolve_retry_at:
                self.open()
            if self.sock is None:
                return False
        # After a send failure, retry at most once per second instead of flooding
        # the same unreachable endpoint at target FPS.
        if self.consecutive_errors > 0 and (now - self._attempt_at) < 1.0:
            self.frames_skipped += 1
            return False
        self._attempt_at = now
        ok = True
        for host, port, data in packets:
            try:
                n = self.sock.sendto(data, (host, port))
                self.packets_sent += 1
                self.bytes_sent += n
                self.last_ok_at = time.time()
                self.consecutive_errors = 0
                self.active = True
            except BlockingIOError:
                self.frames_skipped += 1
                ok = False
            except OSError as exc:
                self._record_error(f"{host}:{port}: {exc}")
                ok = False
        self.last_send_at = time.time()
        return ok

    def _record_error(self, message: str) -> None:
        self.errors += 1
        self.consecutive_errors += 1
        self.last_error = message
        self.last_error_at = time.time()
        if self.consecutive_errors == 1 or self.consecutive_errors % 100 == 0:
            _LOGGER.warning("device %s send error (%d in a row): %s",
                            self.device_id, self.consecutive_errors, message)

    def send_buffer(self, buf: np.ndarray) -> bool:
        """Encode and send a compositor buffer (uint8 pixel x channels)."""
        raw = encode_channel_bytes(self.device, buf)
        self.frames_encoded += 1
        if self.ddp is not None:
            packets = [(self.address or self.host, self.port, p) for p in self.ddp.encode(raw)]
            return self._send_packets(packets)
        assert self.sacn is not None
        encoded = self.sacn.encode(raw)
        packets = []
        for universe, pkt in encoded:
            host, port = self.destination_for(universe)
            packets.append((host, port, pkt))
        return self._send_packets(packets)

    def terminate(self) -> None:
        """Send sACN stream-termination packets (3 per universe); no-op for DDP."""
        if self.sacn is None:
            return
        packets = []
        for universe, pkt in self.sacn.termination_packets():
            host, port = self.destination_for(universe)
            packets.append((host, port, pkt))
        if packets:
            self._send_packets(packets)
        self.active = False

    def release(self, mode: str | None = None) -> bool:
        """Hand the receiver back per ``mode`` (default: the device's ``release_mode``).

        Only acts when this link has sent frames since the last release, so idle devices are never
        touched. ``release`` just stops sending; ``black`` sends one zero frame; ``terminate`` sends
        sACN stream termination (DDP has none, so it falls back to a zero frame).
        """
        if not self.active:
            return False
        mode = mode or self.device.get("release_mode", "release")
        if mode == "terminate" and self.sacn is not None:
            self.terminate()
        elif mode in ("black", "terminate"):
            shape = (int(self.device["pixel_count"]), _CHANNELS[self.device["channels"]])
            self.send_buffer(np.zeros(shape, dtype=np.uint8))
        elif mode != "release":
            raise ValueError(f"unknown release mode {mode!r}")
        self.active = False
        return True

    def stats(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "protocol": self.protocol,
            "destination": (f"{self.address or self.host}:{self.port}"),
            "multicast": bool(self.device.get("multicast", True)) if self.protocol == "sacn" else False,
            "packets_sent": self.packets_sent,
            "bytes_sent": self.bytes_sent,
            "frames_encoded": self.frames_encoded,
            "frames_skipped": self.frames_skipped,
            "errors": self.errors,
            "consecutive_errors": self.consecutive_errors,
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
            "last_ok_at": self.last_ok_at,
            "last_send_at": self.last_send_at,
            "resolve_error": self.resolve_error if self.sock is None else None,
            "state": "error" if ((self.sock is None and self.resolve_error) or (self.errors and self.consecutive_errors > 0)) else "ok",
        }


def _device_signature(device: dict[str, Any]) -> tuple:
    keys = (
        "protocol", "host", "port", "channels", "pixel_count", "offset_pixels", "payload_pixels",
        "destination_id", "push", "universe", "universe_size", "channel_offset", "priority",
        "multicast", "source_name",
    )
    return tuple(device.get(k) for k in keys)


def _device_footprint(device: dict[str, Any]) -> tuple:
    """What the receiver sees: when this changes, the old destination must be released."""
    keys = ("protocol", "host", "port", "channels", "pixel_count", "offset_pixels", "universe",
            "universe_size", "channel_offset", "multicast", "source_name")
    return tuple(device.get(k) for k in keys)


class Transport:
    """Owns the DeviceLink for every output-enabled device.

    Not thread-safe on its own: the engine serialises every call under ``Engine.lock``.
    """

    def __init__(self, store):
        self.store = store
        self.links: dict[str, DeviceLink] = {}
        self._signatures: dict[str, tuple] = {}
        self._seen_revision = -1

    def sync(self) -> set[str]:
        """Reconcile links with the stored devices. Returns ids whose link was dropped/replaced.

        A link that is still driving its receiver is released per policy *before* it is closed, so
        deleting, disabling or re-addressing a device while playing never leaves it stuck lit.
        """
        rev = self.store.revision
        if rev == self._seen_revision:
            return set()
        self._seen_revision = rev
        devices = self.store.view()["devices"]
        dropped: set[str] = set()
        for did in list(self.links):
            dev = devices.get(did)
            link = self.links[did]
            if dev is not None and self._signatures.get(did) == _device_signature(dev):
                if dev.get("output_enabled", True):
                    link.device = dict(dev)  # pick up release_mode and other non-wire fields
                    continue
            if (dev is None or not dev.get("output_enabled", True)
                    or _device_footprint(dev) != _device_footprint(link.device)):
                self._safe_release(link, dev.get("release_mode") if dev is not None else None)
            self._drop(did)
            dropped.add(did)
        for did, dev in devices.items():
            if not dev.get("output_enabled", True):
                continue
            if did not in self.links:
                link = DeviceLink(dev)
                link.open()
                self.links[did] = link
                self._signatures[did] = _device_signature(dev)
        return dropped

    def _drop(self, device_id: str) -> None:
        link = self.links.pop(device_id, None)
        self._signatures.pop(device_id, None)
        if link is not None:
            link.close()

    @staticmethod
    def _safe_release(link: DeviceLink, mode: str | None = None) -> bool:
        try:
            return link.release(mode)
        except Exception as exc:  # noqa: BLE001 - releasing must never block a config change or stop
            _LOGGER.warning("release failed for device %s: %s", link.device_id, exc)
            return False

    def active_ids(self) -> set[str]:
        """Devices currently showing ChromaFlow output (frames sent since their last release)."""
        return {did for did, link in self.links.items() if link.active}

    def release(self, device_id: str, mode: str | None = None) -> bool:
        link = self.links.get(device_id)
        return self._safe_release(link, mode) if link is not None else False

    def link(self, device_id: str) -> DeviceLink | None:
        self.sync()
        return self.links.get(device_id)

    def send(self, device: dict[str, Any], buf: np.ndarray) -> bool:
        if not device.get("output_enabled", True):
            return False
        self.sync()
        link = self.links.get(device["id"])
        if link is None:
            return False
        if np.shape(buf) != (link.device["pixel_count"], _CHANNELS[link.device["channels"]]):
            # The device was reconfigured after this frame was rendered: drop the stale frame.
            link.frames_skipped += 1
            return False
        return link.send_buffer(buf)

    def terminate(self, device: dict[str, Any]) -> None:
        link = self.links.get(device["id"])
        if link is not None:
            link.terminate()

    def stats(self) -> dict[str, Any]:
        return {did: link.stats() for did, link in self.links.items()}

    def close(self) -> None:
        for did in list(self.links):
            self._drop(did)
        self._seen_revision = -1  # a later sync() (engine restart) must reopen every link
