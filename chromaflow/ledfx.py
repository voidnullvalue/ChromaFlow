"""LedFx configuration import (dry-run first) and read-only inventory audit.

Import reads a user-provided LedFx config.json export. It never talks to
LedFx, never sends light output, never writes to the LedFx installation and
never carries credentials. Incompatible device types and ambiguous virtual
segments are reported explicitly rather than silently transformed.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .models import Device, Fixture, ValidationError

SUPPORTED_TYPES = {
    "ddp": "DDP output",
    "wled": "WLED (imported as DDP realtime; WLED must be in DDP mode)",
    "e131": "E1.31 / sACN",
    "e1_31": "E1.31 / sACN",
}


def _slug(value: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(value)).strip("-").lower()
    return s[:60] or "device"


def _load_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"LedFx config is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValidationError("LedFx config must be a JSON object")
        return data
    raise ValidationError("LedFx config must be a JSON object or string")


def _devices_list(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw = cfg.get("devices")
    if raw is None:
        return []
    if isinstance(raw, list):
        out = []
        for item in raw:
            if isinstance(item, dict):
                out.append(item)
        return out
    if isinstance(raw, dict):
        out = []
        for key, item in raw.items():
            if isinstance(item, dict):
                d = dict(item)
                d.setdefault("id", key)
                out.append(d)
        return out
    raise ValidationError("LedFx config 'devices' must be a list or object")


def _extract_segments(device_id: str, obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Find segment definitions in a device or virtual config, flexibly."""
    found: list[dict[str, Any]] = []
    sources = [obj]
    cfg = obj.get("config")
    if isinstance(cfg, dict):
        sources.append(cfg)
        if isinstance(cfg.get("virtuals"), dict):
            sources.extend(v for v in cfg["virtuals"].values() if isinstance(v, dict))
    if isinstance(obj.get("virtuals"), dict):
        sources.extend(v for v in obj["virtuals"].values() if isinstance(v, dict))
    for src in sources:
        segs = src.get("segments")
        if isinstance(segs, list):
            for seg in segs:
                if isinstance(seg, dict):
                    found.append(seg)
    return found


def _segment_range(seg: dict[str, Any], pixel_count: int) -> tuple[int, int, bool] | None:
    start = seg.get("start", seg.get("start_pixel"))
    end = seg.get("end", seg.get("stop", seg.get("end_pixel")))
    if start is None and end is None:
        return None
    try:
        start_i = int(start) if start is not None else 0
        end_i = int(end) if end is not None else pixel_count
    except (TypeError, ValueError):
        return None
    reverse = bool(seg.get("reverse", seg.get("reversed", False)))
    return start_i, end_i, reverse


def build_import_plan(store, raw: Any, *, overwrite: bool = False) -> dict[str, Any]:
    """Build a reviewable import plan. Reads only; never writes or transmits."""
    cfg = _load_json(raw)
    existing = store.view()
    existing_devices = existing["devices"]
    existing_fixtures = existing["fixtures"]

    plan_devices: list[dict[str, Any]] = []
    plan_fixtures: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    warnings: list[str] = []
    skipped: list[dict[str, Any]] = []

    endpoints = {
        (d["protocol"], d["host"].strip().lower(), int(d["port"])): d["id"]
        for d in existing_devices.values()
    }
    used_ids: set[str] = set(existing_devices.keys())

    def unique_id(base: str, taken: set[str]) -> str:
        if base not in taken:
            taken.add(base)
            return base
        n = 2
        while f"{base}-{n}" in taken:
            n += 1
        out = f"{base}-{n}"
        taken.add(out)
        return out

    for raw_dev in _devices_list(cfg):
        dev_id = str(raw_dev.get("id") or raw_dev.get("name") or "")
        dtype = str(raw_dev.get("type", "")).lower()
        dcfg = raw_dev.get("config") if isinstance(raw_dev.get("config"), dict) else {}
        name = str(dcfg.get("name") or raw_dev.get("name") or dev_id or dtype)
        if dtype not in SUPPORTED_TYPES:
            unsupported.append({
                "id": dev_id,
                "name": name,
                "type": dtype or "(missing)",
                "reason": "unsupported LedFx device type for ChromaFlow output import "
                          "(audio/virtual/dummy devices have no direct protocol mapping)",
            })
            continue
        try:
            pixel_count = int(dcfg.get("pixel_count", 0))
        except (TypeError, ValueError):
            pixel_count = 0
        if pixel_count <= 0:
            warnings.append(f"device {dev_id!r}: missing/invalid pixel_count; skipped")
            skipped.append({"id": dev_id, "reason": "missing pixel_count"})
            continue

        host = dcfg.get("ip_address") or dcfg.get("host") or dcfg.get("ip")
        if not host and dtype in ("e131", "e1_31") and str(dcfg.get("transmission", "")).lower() == "multicast":
            host = "239.255.0.1"  # placeholder; multicast destination is derived per universe
            warnings.append(
                f"device {dev_id!r}: multicast sACN without ip_address; destination is the per-universe "
                "sACN multicast group and the host value is unused"
            )
        if not host:
            warnings.append(f"device {dev_id!r}: no ip_address in config; manual entry required; skipped")
            skipped.append({"id": dev_id, "reason": "missing ip_address"})
            continue
        host = str(host).strip()

        base_id = _slug(f"ledfx-{raw_dev.get('id') or name}")
        if dev_id in existing_devices and not overwrite:
            skipped.append({"id": dev_id, "reason": "device id already exists (use overwrite to replace)"})
            warnings.append(f"device {dev_id!r}: already exists in ChromaFlow; skipped (overwrite not requested)")
            continue
        id_taken = set(existing_devices.keys()) if overwrite else used_ids
        final_id = unique_id(base_id, id_taken) if base_id in id_taken else base_id
        if final_id != base_id:
            warnings.append(f"device {dev_id!r}: id renamed to {final_id!r} to avoid collision")

        dev_payload: dict[str, Any] = {
            "id": final_id,
            "name": name,
            "host": host,
            "pixel_count": pixel_count,
            "channels": "RGB",
            "output_enabled": True,
            "release_mode": "release",
        }
        try:
            if dtype == "ddp":
                dev_payload.update({
                    "protocol": "ddp",
                    "port": int(dcfg.get("port", 4048)),
                    "destination_id": int(dcfg.get("destination_id", 1)),
                    "offset_pixels": 0,
                    "payload_pixels": 480,
                    "push": True,
                })
            elif dtype == "wled":
                dev_payload.update({"protocol": "ddp", "port": 4048, "destination_id": 1,
                                    "offset_pixels": 0, "payload_pixels": 480, "push": True})
                warnings.append(
                    f"device {dev_id!r}: WLED imported as DDP on port 4048. Enable WLED's "
                    "DDP realtime mode (Sync settings) and verify before activating; WLED's "
                    "HTTP API is not used for rendering."
                )
                if dcfg.get("rgbw") or dcfg.get("color_mode") == "RGBW":
                    dev_payload["channels"] = "RGBW"
                    warnings.append(f"device {dev_id!r}: RGBW indicated in config; verify receiver white handling")
            else:  # e131
                transmission = str(dcfg.get("transmission", "unicast")).lower()
                if transmission not in ("unicast", "multicast"):
                    warnings.append(
                        f"device {dev_id!r}: unknown transmission {transmission!r}; using unicast"
                    )
                    transmission = "unicast"
                multicast = transmission == "multicast"
                dev_payload.update({
                    "protocol": "sacn",
                    "port": int(dcfg.get("port", 5568)),
                    "universe": int(dcfg.get("universe", 1)),
                    "universe_size": int(dcfg.get("universe_size", 510)),
                    "channel_offset": int(dcfg.get("channel_offset", 0)),
                    "priority": int(dcfg.get("packet_priority", 100)),
                    "multicast": multicast,
                    "source_name": "ChromaFlow",
                    "release_mode": "terminate" if False else "release",
                })
            Device.model_validate(dev_payload)
        except Exception as exc:  # noqa: BLE001
            unsupported.append({"id": dev_id, "name": name, "type": dtype,
                                "reason": f"incompatible configuration: {exc}"})
            continue

        ep = (dev_payload["protocol"], host.lower(), int(dev_payload["port"]))
        if ep in endpoints:
            warnings.append(
                f"device {dev_id!r}: endpoint {dev_payload['protocol']} {host}:{dev_payload['port']} "
                f"already used by device {endpoints[ep]!r}; skipped to avoid competing streams"
            )
            skipped.append({"id": dev_id, "reason": "endpoint already configured"})
            continue
        endpoints[ep] = final_id
        if dev_payload["protocol"] == "sacn" and dev_payload["multicast"]:
            warnings.append(
                f"device {dev_id!r}: sACN multicast enabled; receivers must join universe "
                f"multicast group(s); multicast on Wi-Fi is lossy"
            )

        fixtures_here: list[dict[str, Any]] = []
        profile = "pixel-rgbw" if dev_payload["channels"] == "RGBW" else "pixel-rgb"

        def add_segment(seg_name: str, s: int, e: int, rev: bool, note: str) -> None:
            if s < 0 or e > pixel_count or s >= e:
                warnings.append(
                    f"device {dev_id!r}: segment {seg_name!r} [{s},{e}) out of range 0..{pixel_count}; skipped"
                )
                return
            for k in fixtures_here:
                ks, ke = k["start_pixel"], k["start_pixel"] + k["pixel_count"]
                if s < ke and ks < e:
                    warnings.append(
                        f"device {dev_id!r}: segment {seg_name!r} [{s},{e}) overlaps fixture "
                        f"{k['name']!r}; skipped (overlapping patches are rejected)"
                    )
                    return
            fixtures_here.append({
                "id": unique_id(_slug(f"ledfx-{final_id}-{seg_name}"), used_ids),
                "name": f"{name}: {seg_name}",
                "device_id": final_id,
                "profile": profile,
                "pixel_count": e - s,
                "start_pixel": s,
                "reverse": rev,
                "notes": note,
            })

        # Segments from device config / nested virtuals
        for i, seg in enumerate(_extract_segments(str(raw_dev.get("id") or final_id), raw_dev)):
            rng = _segment_range(seg, pixel_count)
            if rng is None:
                continue
            s, e, rev = rng
            seg_name = str(seg.get("name") or f"segment-{s}-{e}-{i}")
            add_segment(seg_name, s, e, rev, "Imported LedFx segment (unplaced until mapped in a space)")

        # Top-level virtuals: only import segments that name a concrete device in this export.
        virtuals = cfg.get("virtuals")
        if isinstance(virtuals, dict):
            for vid, vobj in virtuals.items():
                if not isinstance(vobj, dict):
                    continue
                vcfg = vobj.get("config") if isinstance(vobj.get("config"), dict) else {}
                target_device = vcfg.get("device_id") or vcfg.get("device") or vobj.get("device_id")
                vsegs = vcfg.get("segments") if isinstance(vcfg.get("segments"), list) else []
                if not vsegs:
                    continue
                if target_device is None:
                    warnings.append(
                        f"virtual {vid!r}: {len(vsegs)} segment range(s), but no explicit device_id field; "
                        "LedFx virtuals are audio-reactive mappings and were not imported automatically"
                    )
                    continue
                if str(target_device) not in {str(d.get("id")) for d in _devices_list(cfg)}:
                    warnings.append(
                        f"virtual {vid!r}: references device {target_device!r} not present in this export; skipped"
                    )
                    continue
                if str(target_device) != str(raw_dev.get("id")):
                    continue
                for i, seg in enumerate(vsegs):
                    if not isinstance(seg, dict):
                        continue
                    rng = _segment_range(seg, pixel_count)
                    if rng is None:
                        continue
                    s, e, rev = rng
                    add_segment(str(seg.get("name") or f"{vid}-{i}"), s, e, rev,
                                f"Imported from virtual {vid}")

        if not fixtures_here:
            # Default full-device fixture when no explicit segments were defined.
            fixtures_here.append({
                "id": unique_id(_slug(f"ledfx-{final_id}-all"), used_ids),
                "name": f"{name} (full output)",
                "device_id": final_id,
                "profile": profile,
                "pixel_count": pixel_count,
                "start_pixel": 0,
                "reverse": False,
                "notes": "Imported LedFx device output",
            })

        plan_devices.append(dev_payload)
        plan_fixtures.extend(fixtures_here)

    # auto_activate stays false: importing never starts output.
    return {
        "dry_run": True,
        "applied": False,
        "ledfx_version": cfg.get("configuration_version"),
        "devices": plan_devices,
        "fixtures": plan_fixtures,
        "unsupported": unsupported,
        "skipped": skipped,
        "warnings": warnings,
        "counts": {"devices": len(plan_devices), "fixtures": len(plan_fixtures),
                   "unsupported": len(unsupported), "skipped": len(skipped)},
        "transmits_output": False,
    }


def import_ledfx(store, raw: Any, *, dry_run: bool = True, confirm: bool = False,
                 overwrite: bool = False) -> dict[str, Any]:
    plan = build_import_plan(store, raw, overwrite=overwrite)
    plan["dry_run"] = bool(dry_run)
    if dry_run:
        return plan
    if not confirm:
        raise ValidationError("import requires confirm=true when dry_run is false")
    items: list[tuple[str, dict[str, Any]]] = []
    for d in plan["devices"]:
        items.append(("devices", d))
    for f in plan["fixtures"]:
        items.append(("fixtures", f))
    if items:
        counts = store.put_many(items)
        plan["applied"] = True
        plan["applied_counts"] = counts
    else:
        plan["applied"] = True
        plan["applied_counts"] = {}
    plan["transmits_output"] = False
    return plan


def audit_host() -> dict[str, Any]:
    """Read-only audit for an installed LedFx instance/config on this host."""
    checked: list[str] = []
    candidates: list[Path] = []
    env = os.environ.get("LEDFX_CONFIG")
    if env:
        candidates.append(Path(env))
    home = Path.home()
    candidates += [
        home / ".ledfx" / "config.json",
        home / ".config" / "ledfx" / "config.json",
        Path("/config/config.json"),
    ]
    found = None
    for p in candidates:
        checked.append(str(p))
        if p.is_file():
            found = p
            break
    report: dict[str, Any] = {
        "found": found is not None,
        "checked_paths": checked,
        "config_path": str(found) if found else None,
        "inventory": None,
        "note": None,
    }
    if found is None:
        report["note"] = (
            "No LedFx config.json found on this host. The actual LedFx installation/version and "
            "device inventory could not be audited here; provide the user's LedFx export for "
            "dry-run import. No receiver mappings are assumed."
        )
        return report
    try:
        cfg = json.loads(found.read_text(encoding="utf-8"))
        types: dict[str, int] = {}
        devs = []
        for d in _devices_list(cfg):
            dtype = str(d.get("type", "unknown"))
            types[dtype] = types.get(dtype, 0) + 1
            c = d.get("config") if isinstance(d.get("config"), dict) else {}
            devs.append({
                "id": d.get("id"),
                "type": dtype,
                "protocol": "e131" if dtype in ("e131", "e1_31") else ("ddp" if dtype in ("ddp", "wled") else None),
                "host": c.get("ip_address"),
                "pixel_count": c.get("pixel_count"),
            })
        report["inventory"] = {
            "configuration_version": cfg.get("configuration_version"),
            "devices": devs,
            "device_types": types,
            "virtual_count": len(cfg.get("virtuals") or {}) if isinstance(cfg.get("virtuals"), dict) else 0,
        }
    except Exception as exc:  # noqa: BLE001
        report["note"] = f"Found config but could not parse it: {exc}"
    return report
