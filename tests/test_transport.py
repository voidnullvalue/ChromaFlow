from __future__ import annotations

import socket
import time

from chromaflow.transport import DeviceLink


def ddp_device(host: str = "nonexistent.invalid") -> dict:
    return {
        "id": "d", "protocol": "ddp", "host": host, "port": 4048,
        "channels": "RGB", "pixel_count": 1, "payload_pixels": 480,
        "offset_pixels": 0, "destination_id": 1, "push": True,
        "source_name": "test",
    }


def test_numeric_ip_opens_synchronously():
    link = DeviceLink(ddp_device("127.0.0.1"))
    link.open()
    assert link.sock is not None
    assert link.address == "127.0.0.1"
    assert link.resolve_error is None
    link.close()


def test_hostname_resolution_never_blocks_open(monkeypatch):
    def slow_fail(*args, **kwargs):
        time.sleep(0.25)
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("chromaflow.transport.socket.getaddrinfo", slow_fail)
    link = DeviceLink(ddp_device("nonexistent.invalid"))
    t0 = time.monotonic()
    link.open()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.15  # resolution happens on a background thread
    assert link.sock is None
    # Wait for the worker, then consume the failure without blocking or spamming.
    time.sleep(0.4)
    link.open()
    assert link.sock is None
    assert link.errors == 1
    assert "address resolution failed" in (link.last_error or "")
    link.close()
