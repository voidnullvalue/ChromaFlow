"""WLED discovery: mDNS (_wled._tcp) plus optional HTTP /json/info probe.

Discovery is strictly read-only: it never sends DDP/sACN frames. Imported or
discovered devices remain configured, inactive outputs until explicit use.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.request
from typing import Any


def _wled_get_json(host: str, path: str, timeout: float) -> dict[str, Any] | None:
    url = f"http://{host}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - local LAN host
            data = json.loads(resp.read(131072).decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def probe_wled_http(host: str, timeout: float = 1.5) -> dict[str, Any]:
    """Read WLED's HTTP management API (/json/info, /json/state, /json/cfg).

    Strictly read-only management-plane inspection; never sends DDP/sACN frames.
    """
    url = f"http://{host}/json/info"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - local LAN host
            data = json.loads(resp.read(65536).decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            return {"reachable": False, "error": "unexpected /json/info response"}
        state_raw = _wled_get_json(host, "/json/state", timeout)
        segs = None
        state_summary: dict[str, Any] | None = None
        if isinstance(state_raw, dict):
            seg_list = state_raw.get("seg")
            if isinstance(seg_list, list):
                segs = []
                for i, seg in enumerate(seg_list):
                    if not isinstance(seg, dict):
                        continue
                    segs.append({
                        "id": seg.get("id", i),
                        "name": seg.get("n"),
                        "start": seg.get("start"),
                        "stop": seg.get("stop"),
                        "reverse": bool(seg.get("rev", False)),
                        "grouping": seg.get("grp", 1),
                        "brightness": seg.get("bri"),
                        "color": seg.get("col"),
                        "on": seg.get("on"),
                    })
            state_summary = {
                "on": state_raw.get("on"),
                "brightness": state_raw.get("bri"),
                "transition": state_raw.get("transition"),
                "segment_count": len(segs) if segs is not None else None,
                "live": bool(state_raw.get("live", False)),
            }
        cfg_raw = _wled_get_json(host, "/json/cfg", timeout)
        hardware = None
        if isinstance(cfg_raw, dict):
            hw = cfg_raw.get("hw") if isinstance(cfg_raw.get("hw"), dict) else {}
            live_cfg = (cfg_raw.get("if") or {}).get("live") if isinstance(cfg_raw.get("if"), dict) else {}
            hardware = {
                "leds": hw.get("leds"),
                "matrix": hw.get("matrix"),
                "type": hw.get("type"),
                "live_enabled": live_cfg.get("en") if isinstance(live_cfg, dict) else None,
                "live_port": live_cfg.get("port") if isinstance(live_cfg, dict) else None,
                "live_timeout": live_cfg.get("timeout") if isinstance(live_cfg, dict) else None,
            }
        return {
            "reachable": True,
            "name": data.get("name"),
            "version": data.get("ver") or data.get("version"),
            "leds_count": data.get("leds", {}).get("count") if isinstance(data.get("leds"), dict) else data.get("leds_count"),
            "mac": data.get("mac"),
            "arch": data.get("arch"),
            "leds": data.get("leds"),
            "segments": segs,
            "state": state_summary,
            "hardware": hardware,
        }
    except Exception as exc:  # noqa: BLE001
        return {"reachable": False, "error": str(exc)}


def discover_wled(timeout: float = 2.5) -> dict[str, Any]:
    """Browse mDNS for _wled._tcp.local services and read their addresses."""
    devices: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        from zeroconf import ServiceBrowser, ServiceListener, Zeroconf
    except Exception as exc:  # noqa: BLE001
        return {"devices": [], "errors": [f"zeroconf unavailable: {exc}"], "timeout_s": timeout}

    class _Listener(ServiceListener):
        def __init__(self) -> None:
            self.found: list[Any] = []

        def add_service(self, zc, type_, name):  # noqa: N802
            info = zc.get_service_info(type_, name, timeout=1000)
            if info is not None:
                self.found.append((name, info))

        def update_service(self, zc, type_, name):  # noqa: N802
            self.add_service(zc, type_, name)

        def remove_service(self, zc, type_, name):  # noqa: N802
            pass

    zc = None
    try:
        zc = Zeroconf()
        listener = _Listener()
        ServiceBrowser(zc, "_wled._tcp.local.", listener)
        time.sleep(timeout)
        seen: set[str] = set()
        for name, info in listener.found:
            addrs = []
            for packed in info.addresses or []:
                try:
                    addrs.append(socket.inet_ntoa(packed))
                except OSError:
                    continue
            host = addrs[0] if addrs else None
            key = host or name
            if key in seen:
                continue
            seen.add(key)
            props = {}
            for k, v in (info.properties or {}).items():
                kk = k.decode("utf-8", "replace") if isinstance(k, bytes) else str(k)
                vv = v.decode("utf-8", "replace") if isinstance(v, bytes) else (str(v) if v is not None else "")
                props[kk] = vv
            entry = {
                "name": name.split(".")[0],
                "service_name": name,
                "host": host,
                "http_port": info.port or 80,
                "addresses": addrs,
                "properties": props,
            }
            if host:
                entry["info"] = probe_wled_http(host)
                if entry["info"].get("reachable"):
                    if entry["info"].get("name"):
                        entry["name"] = entry["info"]["name"]
                    leds = entry["info"].get("leds")
                    if isinstance(leds, dict) and isinstance(leds.get("count"), int):
                        entry["suggested_pixel_count"] = leds["count"]
                    if entry["info"].get("segments"):
                        entry["suggested_segments"] = entry["info"]["segments"]
            devices.append(entry)
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))
    finally:
        if zc is not None:
            try:
                zc.close()
            except Exception:  # noqa: BLE001
                pass
    devices.sort(key=lambda d: (d.get("name") or "").lower())
    return {"devices": devices, "errors": errors, "timeout_s": timeout}
