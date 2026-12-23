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

from .ledfx_content import ContentPlanner
from .media import MediaLibrary
from .models import Device, ValidationError

SUPPORTED_TYPES = {
    "ddp": "DDP output",
    "wled": "WLED (imported as DDP realtime; WLED must be in DDP mode)",
    "e131": "E1.31 / sACN",
    "e1_31": "E1.31 / sACN",
}

# Names that indicate non-colour / hazardous outputs in LedFx inventories.
# These must never become ordinary RGB pixels driven by colour effects.
SPECIALIZED_RE = re.compile(
    r"(?:^|[^a-z])(motor|motors|laser|lasers|stepper|steppers|servo|servos|fan|fans|motion)(?:[^a-z]|$)",
    re.IGNORECASE,
)


def _is_specialized(*values: Any) -> bool:
    for v in values:
        if v and SPECIALIZED_RE.search(str(v)):
            return True
    return False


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


def _virtual_items(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    raw = cfg.get("virtuals")
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, dict):
        for vid, vobj in raw.items():
            if isinstance(vobj, dict):
                items.append((str(vid), vobj))
    elif isinstance(raw, list):
        # LedFx 2.x /api/config returns virtuals as a list; config.json uses a dict.
        for i, vobj in enumerate(raw):
            if not isinstance(vobj, dict):
                continue
            vcfg = vobj.get("config") if isinstance(vobj.get("config"), dict) else {}
            vid = str(vobj.get("id") or vcfg.get("name") or f"virtual-{i}")
            items.append((vid, vobj))
    return items


def _virtual_segments(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten virtual segment definitions into device-targeted ranges.

    Supports LedFx 2.x array segments ``[device_id, start, end, reverse]`` where
    ``end`` is inclusive (e.g. a 256-pixel device is ``0..255``), plus older
    object-style segments ``{"start": .., "end": ..}`` where ``end`` is exclusive.
    """
    out: list[dict[str, Any]] = []
    for vid, vobj in _virtual_items(cfg):
        raw_cfg = vobj.get("config")
        vcfg: dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
        vname = str(vcfg.get("name") or vid)
        raw_segs = vobj.get("segments")
        segs: list[Any]
        if isinstance(raw_segs, list):
            segs = raw_segs
        else:
            cfg_segs = vcfg.get("segments")
            segs = cfg_segs if isinstance(cfg_segs, list) else []
        base_target = vcfg.get("device_id") or vcfg.get("device") or vobj.get("device_id")
        for i, seg in enumerate(segs):
            if isinstance(seg, (list, tuple)) and len(seg) >= 3:
                try:
                    start = int(seg[1])
                    end_incl = int(seg[2])
                except (TypeError, ValueError):
                    continue
                target = str(seg[0]) if seg[0] is not None else (str(base_target) if base_target is not None else None)
                out.append({
                    "virtual_id": vid,
                    "virtual_name": vname,
                    "target": target,
                    "name": vname,
                    "start": start,
                    "end": end_incl + 1,
                    "reverse": bool(seg[3]) if len(seg) > 3 else False,
                    "index": i,
                })
            elif isinstance(seg, dict):
                target = seg.get("device_id") or seg.get("device")
                if target is None:
                    target = base_target
                start = seg.get("start", seg.get("start_pixel"))
                end = seg.get("end", seg.get("stop", seg.get("end_pixel")))
                if start is None and end is None:
                    continue
                try:
                    start_i = int(start) if start is not None else 0
                    end_i = int(end) if end is not None else None
                except (TypeError, ValueError):
                    continue
                out.append({
                    "virtual_id": vid,
                    "virtual_name": vname,
                    "target": str(target) if target is not None else None,
                    "name": str(seg.get("name") or vname),
                    "start": start_i,
                    "end": end_i,  # object style: exclusive; resolved later
                    "reverse": bool(seg.get("reverse", seg.get("reversed", False))),
                    "index": i,
                })
    return out


def _uploaded_media_names(store) -> list[str]:
    """Names of the media assets already uploaded next to this store (the API's media directory)."""
    try:
        return MediaLibrary(Path(store.db_path).parent / "media").names()
    except Exception:  # noqa: BLE001 - an unreadable/absent media dir just means "no uploads"
        return []


def build_import_plan(store, raw: Any, *, overwrite: bool = False,
                      meta: dict[str, Any] | None = None,
                      media_names: list[str] | None = None) -> dict[str, Any]:
    """Build a reviewable import plan. Reads only; never writes or transmits."""
    cfg = _load_json(raw)
    if media_names is None:
        media_names = _uploaded_media_names(store)
    existing = store.view()
    existing_devices = existing["devices"]

    plan_devices: list[dict[str, Any]] = []
    plan_fixtures: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    specialized: list[dict[str, Any]] = []
    warnings: list[str] = []
    skipped: list[dict[str, Any]] = []

    def _endpoint_keys(proto: str, host: str, port: int, multicast: bool = False,
                       universe: int = 1, universe_size: int = 510, channel_offset: int = 0,
                       pixel_count: int = 1, channels: int = 3) -> list[tuple[Any, ...]]:
        if proto == "sacn":
            size = int(universe_size)
            first = size - int(channel_offset)
            total = int(pixel_count) * int(channels)
            count = 1 if first <= 0 or total <= first else 1 + (total - first + size - 1) // size
            dest = "*" if multicast else host.lower()
            return [("sacn", dest, int(port), u) for u in range(int(universe), int(universe) + count)]
        return [("ddp", host.lower(), int(port))]

    def _device_endpoint_keys(d: dict[str, Any]) -> list[tuple[Any, ...]]:
        proto = str(d.get("protocol", "ddp"))
        port = int(d.get("port") or (5568 if proto == "sacn" else 4048))
        return _endpoint_keys(
            proto, str(d.get("host", "")), port,
            bool(d.get("multicast", True)), int(d.get("universe", 1) or 1),
            int(d.get("universe_size", 510) or 510), int(d.get("channel_offset", 0) or 0),
            int(d.get("pixel_count", 1) or 1), len(str(d.get("channels", "RGB"))),
        )

    endpoints: dict[tuple[Any, ...], str] = {}
    for d in existing_devices.values():
        for key in _device_endpoint_keys(d):
            endpoints[key] = d["id"]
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

    all_vsegs = _virtual_segments(cfg)
    vfix: dict[str, list[str]] = {}  # LedFx virtual id -> ChromaFlow fixture ids (new or already imported)
    dev_fix: dict[str, list[str]] = {}  # LedFx device id -> every fixture id on it
    excluded_vids: dict[str, str] = {}  # virtual id -> why it was not imported
    virtual_names = {vid: str((vobj.get("config") or {}).get("name") or vid) if isinstance(vobj.get("config"), dict)
                     else vid for vid, vobj in _virtual_items(cfg)}
    unchanged_devices: list[str] = []
    unchanged_fixtures: list[str] = []
    device_ids = {str(d.get("id") or d.get("name") or "") for d in _devices_list(cfg)}
    seen_vwarn: set[str] = set()
    for vs in all_vsegs:
        vid = str(vs.get("virtual_id"))
        if vs.get("target") is None:
            if vid not in seen_vwarn:
                seen_vwarn.add(vid)
                warnings.append(
                    f"virtual {vid!r}: segment range(s) have no explicit device_id field; "
                    "LedFx virtuals without a device target were not imported automatically"
                )
        elif str(vs["target"]) not in device_ids:
            if vid not in seen_vwarn:
                seen_vwarn.add(vid)
                warnings.append(
                    f"virtual {vid!r}: references device {vs['target']!r} not present in this export; skipped"
                )

    for raw_dev in _devices_list(cfg):
        raw_id = str(raw_dev.get("id") or raw_dev.get("name") or "")
        dev_id = raw_id
        dtype = str(raw_dev.get("type", "")).lower()
        raw_dev_cfg = raw_dev.get("config")
        dcfg: dict[str, Any] = raw_dev_cfg if isinstance(raw_dev_cfg, dict) else {}
        name = str(dcfg.get("name") or raw_dev.get("name") or dev_id or dtype)
        if dtype not in SUPPORTED_TYPES:
            unsupported.append({
                "id": dev_id,
                "name": name,
                "type": dtype or "(missing)",
                "reason": "unsupported LedFx device type for ChromaFlow output import "
                          "(audio/virtual-only/dummy devices have no direct protocol mapping)",
            })
            continue
        if _is_specialized(name, dcfg.get("icon_name")):
            specialized.append({
                "id": dev_id,
                "name": name,
                "type": dtype,
                "reason": "device name/icon indicates a non-colour or specialized output "
                          "(motor/laser/motion); excluded from generic colour import pending a verified profile",
            })
            continue
        if dtype == "wled":
            sync_mode = dcfg.get("sync_mode")
            if sync_mode is not None and str(sync_mode).strip().upper() != "DDP":
                unsupported.append({
                    "id": dev_id,
                    "name": name,
                    "type": dtype,
                    "reason": f"WLED sync_mode is {sync_mode!r}; ChromaFlow imports WLED as DDP realtime only",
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
        prior = existing_devices.get(base_id)  # an earlier import of this LedFx device?
        if prior is not None:
            final_id = base_id  # decided below, once the receiver endpoint is known
        else:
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
            "output_enabled": False,
            "release_mode": "release",
        }
        try:
            if dtype == "ddp":
                dev_payload.update({
                    "protocol": "ddp",
                    "port": int(dcfg.get("port", 4048)),
                    "destination_id": int(dcfg.get("destination_id", 1)),
                    "offset_pixels": 0,
                    "payload_pixels": 0,
                    "push": True,
                })
            elif dtype == "wled":
                dev_payload.update({"protocol": "ddp", "port": 4048, "destination_id": 1,
                                    "offset_pixels": 0, "payload_pixels": 0, "push": True})
                warnings.append(
                    f"device {dev_id!r}: WLED imported as DDP on port 4048. Enable WLED's "
                    "DDP realtime mode (Sync settings) and verify before activating; WLED's "
                    "HTTP API is not used for rendering."
                )
                if dcfg.get("rgbw_led") or dcfg.get("rgbw") or dcfg.get("color_mode") == "RGBW":
                    dev_payload["channels"] = "RGBW"
                    warnings.append(
                        f"device {dev_id!r}: RGBW indicated in config (rgbw_led); verify receiver white handling"
                    )
            else:  # e131
                channel_count = dcfg.get("channel_count")
                if channel_count is not None:
                    try:
                        cc = int(channel_count)
                    except (TypeError, ValueError):
                        cc = -1
                    if cc == pixel_count * 4:
                        dev_payload["channels"] = "RGBW"
                        warnings.append(
                            f"device {dev_id!r}: channel_count {cc} implies 4 channels/pixel (RGBW); verify white handling"
                        )
                    elif cc != pixel_count * 3:
                        raise ValueError(
                            f"channel_count {channel_count!r} does not match {pixel_count} RGB/RGBW pixels"
                        )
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
                    "release_mode": "release",
                })
            Device.model_validate(dev_payload)
        except Exception as exc:  # noqa: BLE001
            unsupported.append({"id": dev_id, "name": name, "type": dtype,
                                "reason": f"incompatible configuration: {exc}"})
            continue

        ep_keys = _endpoint_keys(
            dev_payload["protocol"], host, int(dev_payload["port"]),
            bool(dev_payload.get("multicast", False)), int(dev_payload.get("universe", 1) or 1),
            int(dev_payload.get("universe_size", 510) or 510),
            int(dev_payload.get("channel_offset", 0) or 0),
            int(dev_payload.get("pixel_count", 1) or 1), len(str(dev_payload.get("channels", "RGB"))),
        )
        reuse = False
        if prior is not None:
            if set(_device_endpoint_keys(prior)) == set(ep_keys) and int(prior["pixel_count"]) == pixel_count:
                reuse = True  # same receiver as an earlier import: idempotent, nothing to add
                unchanged_devices.append(final_id)
            else:
                id_taken = set(existing_devices.keys()) if overwrite else used_ids
                final_id = unique_id(base_id, id_taken)
                dev_payload["id"] = final_id
                warnings.append(f"device {dev_id!r}: id renamed to {final_id!r} to avoid collision")
        conflict = None if reuse else next((k for k in ep_keys if k in endpoints), None)
        if conflict is not None:
            detail = (f"sACN {host}:{dev_payload['port']} universe {conflict[3]}"
                      if conflict[0] == "sacn" else f"DDP {host}:{dev_payload['port']}")
            warnings.append(
                f"device {dev_id!r}: endpoint {detail} already used by device "
                f"{endpoints[conflict]!r}; skipped to avoid competing streams"
            )
            skipped.append({"id": dev_id, "reason": "endpoint already configured"})
            continue
        if not reuse:
            for k in ep_keys:
                endpoints[k] = final_id
        if not reuse and dev_payload["protocol"] == "sacn" and dev_payload["multicast"]:
            warnings.append(
                f"device {dev_id!r}: sACN multicast enabled; receivers must join universe "
                "multicast group(s); multicast on Wi-Fi is lossy"
            )
        if not reuse and dev_payload["protocol"] == "sacn":
            universe_start = int(dcfg.get("universe", 1))
            universe_end = dcfg.get("universe_end")
            try:
                ue = int(universe_end) if universe_end is not None else universe_start
            except (TypeError, ValueError):
                ue = universe_start
            if ue != universe_start:
                warnings.append(
                    f"device {dev_id!r}: LedFx spans universes {universe_start}–{ue}; ChromaFlow "
                    "starts at the configured universe and allocates additional universes from pixel_count "
                    "and universe_size; verify the slot range"
                )

        fixtures_here: list[dict[str, Any]] = []
        # Fixtures of an earlier import of this device are reused when a segment matches exactly.
        prior_fixtures = [f for f in existing["fixtures"].values() if f["device_id"] == final_id] if reuse else []
        mapped_here: list[str] = []  # every fixture id this device ends up with (reused or new)

        def add_segment(seg_name: str, s: int, e: int, rev: bool, note: str) -> str | None:
            if s < 0 or e > pixel_count or s >= e:
                warnings.append(
                    f"device {dev_id!r}: segment {seg_name!r} [{s},{e}) out of range 0..{pixel_count}; skipped"
                )
                return None
            for k in prior_fixtures:
                if k["start_pixel"] == s and k["pixel_count"] == e - s:
                    if k["id"] not in mapped_here:
                        mapped_here.append(k["id"])
                        unchanged_fixtures.append(k["id"])
                    return k["id"]
            for k in fixtures_here + prior_fixtures:
                ks, ke = k["start_pixel"], k["start_pixel"] + k["pixel_count"]
                if s < ke and ks < e:
                    warnings.append(
                        f"device {dev_id!r}: segment {seg_name!r} [{s},{e}) overlaps fixture "
                        f"{k['name']!r}; skipped (overlapping patches are rejected)"
                    )
                    return None
            one = (e - s) == 1
            if dev_payload["channels"] == "RGBW":
                prof = "point-rgbw" if one else "pixel-rgbw"
            else:
                prof = "point-rgb" if one else "pixel-rgb"
            fixture_name = name if seg_name.strip().lower() == name.strip().lower() else f"{name}: {seg_name}"
            fid = unique_id(_slug(f"ledfx-{final_id}-{seg_name}"), used_ids)
            fixtures_here.append({
                "id": fid,
                "name": fixture_name,
                "device_id": final_id,
                "profile": prof,
                "pixel_count": e - s,
                "start_pixel": s,
                "reverse": rev,
                "notes": note,
            })
            mapped_here.append(fid)
            return fid

        # Virtuals targeting this device. LedFx 2.x /api/config stores segments as
        # [device_id, start, inclusive_end, reverse]; older configs use object segments.
        my_vsegs = [vs for vs in all_vsegs if str(vs.get("target")) == raw_id]
        excluded_here: list[str] = []
        for vs in my_vsegs:
            vlabel = str(vs.get("virtual_name") or vs.get("name") or "")
            if _is_specialized(vlabel, vs.get("name")):
                s_i = int(vs.get("start") or 0)
                e_raw = vs.get("end")
                e_i = pixel_count if e_raw is None else int(e_raw)
                specialized.append({
                    "id": f"{dev_id}:{vs.get('virtual_id')}",
                    "device_id": dev_id,
                    "name": vlabel,
                    "type": dtype,
                    "channel_range": [s_i, max(s_i, e_i - 1)],
                    "reason": "LedFx virtual name indicates a motor/laser/motion output; excluded "
                              "from generic colour import (non-colour/specialized channel)",
                })
                excluded_here.append(vlabel)
                excluded_vids[str(vs.get("virtual_id"))] = (
                    "specialized (motor/laser/motion) output; excluded from colour import")
                continue
            s_i = int(vs.get("start") or 0)
            e_raw = vs.get("end")
            e_i = pixel_count if e_raw is None else int(e_raw)
            display_vname = str(vs.get("name") or vlabel)
            if display_vname.lower().startswith(name.lower() + " "):
                display_vname = display_vname[len(name) + 1:].strip() or display_vname
            fid = add_segment(display_vname, s_i, e_i, bool(vs.get("reverse")),
                              f"Imported from LedFx virtual {vs.get('virtual_id')}")
            if fid is not None and fid not in vfix.setdefault(str(vs.get("virtual_id")), []):
                vfix[str(vs.get("virtual_id"))].append(fid)

        if excluded_here:
            warnings.append(
                f"device {dev_id!r}: excluded {len(excluded_here)} specialized virtual(s) from generic "
                f"colour import: {', '.join(sorted(set(excluded_here)))}"
            )
        if not reuse and ("spooboola" in name.lower() or "spooboola" in dev_id.lower()):
            color_map = ", ".join(
                f"{f['name'].split(': ')[-1]}@{f['start_pixel']}" for f in sorted(
                    fixtures_here, key=lambda f: f["start_pixel"])
            )
            warnings.append(
                f"device {dev_id!r}: Spooboola colour outputs imported at {color_map} from LedFx "
                "virtual names (one DDP pixel per logical output); motor/laser virtuals excluded. "
                "Verify firmware/DDP layout and the RGBW-ball stream format before enabling."
            )

        if my_vsegs and not mapped_here:
            warnings.append(
                f"device {dev_id!r}: no colour fixtures remain after segment filtering; device skipped"
            )
            skipped.append({"id": dev_id, "reason": "no colour fixtures after specialized/segment filtering"})
            continue
        whole = next((f for f in prior_fixtures if f["start_pixel"] == 0 and f["pixel_count"] == pixel_count), None)
        if not my_vsegs and not mapped_here and whole is not None:
            mapped_here.append(whole["id"])
            unchanged_fixtures.append(whole["id"])
        if not my_vsegs and not mapped_here:
            # Default full-device fixture when no virtuals/segments were defined.
            one = pixel_count == 1
            if dev_payload["channels"] == "RGBW":
                prof = "point-rgbw" if one else "pixel-rgbw"
            else:
                prof = "point-rgb" if one else "pixel-rgb"
            all_id = unique_id(_slug(f"ledfx-{final_id}-all"), used_ids)
            mapped_here.append(all_id)
            fixtures_here.append({
                "id": all_id,
                "name": f"{name} (full output)",
                "device_id": final_id,
                "profile": prof,
                "pixel_count": pixel_count,
                "start_pixel": 0,
                "reverse": False,
                "notes": "Imported LedFx device output",
            })

        if not reuse:
            plan_devices.append(dev_payload)
        plan_fixtures.extend(fixtures_here)
        dev_fix[raw_id] = mapped_here

    if plan_devices:
        warnings.append(
            "Imported devices are created output-disabled. Stop/release the same endpoints in LedFx "
            "before enabling ChromaFlow output to avoid competing streams."
        )
    # auto_activate stays false: importing never starts output.
    planner = ContentPlanner(
        cfg, existing, store.get_settings(), vfix=vfix, dev_fix=dev_fix, virtual_names=virtual_names,
        excluded=excluded_vids, overwrite=overwrite, warnings=warnings, skipped=skipped, unsupported=unsupported,
        media_names=media_names)
    content = planner.run()
    docs = content["docs"]
    unchanged = content["unchanged"]
    updates = content["updates"]
    if unchanged_devices:
        unchanged["devices"] = unchanged_devices
    if unchanged_fixtures:
        unchanged["fixtures"] = sorted(set(unchanged_fixtures))
    placed = {pl["fixture_id"] for pl in existing["placements"].values()}
    group_docs = list(docs["groups"]) + [existing["groups"][g] for g in unchanged.get("groups", [])]
    in_groups = {m["fixture_id"] for g in group_docs for m in g["members"]}
    if any(r.get("status") in ("new", "update", "unchanged") for r in content["scene_report"]) and in_groups - placed:
        warnings.append(
            "Some imported fixtures are not placed in a Space yet: place them (Spaces view) before the imported "
            "scenes show anything on them. Scenes are stored inactive; nothing is activated by the import."
        )
    audio = content["audio"]
    plan_doc: dict[str, Any] = {
        "dry_run": True,
        "applied": False,
        "ledfx_version": meta.get("version") if meta else None,
        "configuration_version": cfg.get("configuration_version"),
        "source": meta.get("source") if meta else None,
        "devices": plan_devices,
        "fixtures": plan_fixtures,
        "groups": docs["groups"],
        "palettes": docs["palettes"],
        "effects": docs["effects"],
        "scenes": docs["scenes"],
        "playlists": docs["playlists"],
        "audio": audio,
        "scene_report": content["scene_report"],
        "playlist_report": content["playlist_report"],
        "effect_notes": content["effect_notes"],
        "unchanged": unchanged,
        "updates": updates,
        "unsupported": unsupported,
        "specialized": specialized,
        "skipped": skipped,
        "warnings": warnings,
        "counts": {
            "devices": len(plan_devices), "fixtures": len(plan_fixtures),
            "groups": len(docs["groups"]), "palettes": len(docs["palettes"]),
            "effects": len(docs["effects"]), "scenes": len(docs["scenes"]),
            "playlists": len(docs["playlists"]),
            "audio": 1 if audio and audio.get("status") in ("new", "update") else 0,
            "updated": sum(len(v) for v in updates.values()),
            "unchanged": sum(len(v) for v in unchanged.values()),
            "unsupported": len(unsupported), "specialized": len(specialized),
            "skipped": len(skipped),
        },
        "transmits_output": False,
        "errors": [],
    }
    # Safety net: the whole result must pass the same graph validation the store applies on write.
    try:
        _check_graph(store, plan_doc)
    except ValidationError as exc:
        plan_doc["errors"].append(str(exc))
    plan_doc["applicable"] = not plan_doc["errors"]
    return plan_doc


_APPLY_ORDER = ("devices", "fixtures", "groups", "palettes", "effects", "scenes", "playlists")


def _plan_items(plan: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(kind, doc) for kind in _APPLY_ORDER for doc in plan.get(kind, [])]


def _audio_patch(plan: dict[str, Any]) -> dict[str, Any] | None:
    audio = plan.get("audio")
    if audio and audio.get("status") in ("new", "update") and audio.get("settings"):
        return {"audio": audio["settings"]}
    return None


def _check_graph(store, plan: dict[str, Any]) -> None:
    from .models import validate_model

    data = store.snapshot()
    for kind, doc in _plan_items(plan):
        norm = validate_model(kind, doc)
        data[kind][norm["id"]] = norm
    store.validate_graph(data)


def import_ledfx(store, raw: Any, *, dry_run: bool = True, confirm: bool = False,
                 overwrite: bool = False, meta: dict[str, Any] | None = None,
                 media_names: list[str] | None = None) -> dict[str, Any]:
    """Plan (and with ``dry_run=False, confirm=True`` apply) a LedFx import. Never talks to LedFx.

    Applying writes every planned entity, and the audio settings subset, in one transaction: either all of it
    lands or none. It does not start output, activate a scene, change the playing scene, schedule or autoplay
    anything, and keeps audio capture disabled.
    """
    plan = build_import_plan(store, raw, overwrite=overwrite, meta=meta, media_names=media_names)
    plan["dry_run"] = bool(dry_run)
    if dry_run:
        return plan
    if not confirm:
        raise ValidationError("import requires confirm=true when dry_run is false")
    if plan["errors"]:
        raise ValidationError("import cannot be applied: " + "; ".join(plan["errors"]))
    items = _plan_items(plan)
    patch = _audio_patch(plan)
    if items or patch:
        counts = store.put_many(items, settings_patch=patch)
        plan["applied_counts"] = counts
    else:
        plan["applied_counts"] = {}
    if patch:
        plan["applied_counts"]["settings"] = 1
    plan["applied"] = True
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
            "virtual_count": len(cfg.get("virtuals")) if isinstance(cfg.get("virtuals"), (dict, list)) else 0,
        }
    except Exception as exc:  # noqa: BLE001
        report["note"] = f"Found config but could not parse it: {exc}"
    return report
