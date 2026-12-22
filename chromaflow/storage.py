"""SQLite persistence, schema migrations, validation and backup/restore.

Entities are stored as validated JSON documents. Every mutation validates the
whole graph before it is committed, and writes happen inside one SQLite
transaction.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import effects as fx
from . import geometry
from .models import (
    ENTITY_MODELS,
    PROFILES,
    Device,
    EngineSettings,
    Fixture,
    ValidationError,
    validate_model,
)

SCHEMA_VERSION = 1

MIGRATIONS: list[tuple[int, list[str]]] = [
    (1, [
        "CREATE TABLE IF NOT EXISTS entities ("
        " kind TEXT NOT NULL, id TEXT NOT NULL, json TEXT NOT NULL, updated_at REAL NOT NULL,"
        " PRIMARY KEY (kind, id))",
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    ]),
]

KINDS = tuple(ENTITY_MODELS.keys())


class NotFound(LookupError):
    pass


class Conflict(ValidationError):
    """Referential conflict, e.g. deleting an entity still in use."""


def _default_data() -> dict[str, dict[str, dict[str, Any]]]:
    return {kind: {} for kind in KINDS}


class Store:
    def __init__(self, db_path: str | os.PathLike[str], *, seed_presets: bool = True):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._data = _default_data()
        self._settings: dict[str, Any] = EngineSettings().model_dump()
        self._revision = 0
        self._migrate()
        self._load()
        if seed_presets and not self._data["effects"]:
            for preset in fx.preset_effects():
                self._data["effects"][preset["id"]] = validate_model("effects", preset)
            self._write_all()
        self._revision = 1

    # ------------------------------------------------------------------ setup

    def _migrate(self) -> None:
        cur = self._conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        row = cur.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        current = int(row["value"]) if row else 0
        for version, statements in MIGRATIONS:
            if version <= current:
                continue
            for stmt in statements:
                cur.execute(stmt)
            cur.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(version),),
            )
            self._conn.commit()
            current = version

    def _load(self) -> None:
        self._data = _default_data()
        for row in self._conn.execute("SELECT kind, id, json FROM entities"):
            if row["kind"] in self._data:
                self._data[row["kind"]][row["id"]] = json.loads(row["json"])
        row = self._conn.execute("SELECT value FROM meta WHERE key='settings'").fetchone()
        if row:
            try:
                self._settings = EngineSettings.model_validate(json.loads(row["value"])).model_dump()
            except Exception:  # noqa: BLE001 - corrupt settings fall back to safe defaults
                self._settings = EngineSettings().model_dump()

    @property
    def revision(self) -> int:
        return self._revision

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ reads

    def _check_kind(self, kind: str) -> None:
        if kind not in self._data:
            raise KeyError(kind)

    def list_entities(self, kind: str) -> list[dict[str, Any]]:
        self._check_kind(kind)
        with self._lock:
            return [copy.deepcopy(v) for v in self._data[kind].values()]

    def get(self, kind: str, entity_id: str) -> dict[str, Any]:
        self._check_kind(kind)
        with self._lock:
            try:
                return copy.deepcopy(self._data[kind][entity_id])
            except KeyError as exc:
                raise NotFound(f"{kind}/{entity_id} not found") from exc

    def snapshot(self) -> dict[str, dict[str, dict[str, Any]]]:
        with self._lock:
            return copy.deepcopy(self._data)

    def view(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Shallow-copied outer maps of read-only entity documents.

        Entity dictionaries are replaced on mutation, never edited in place,
        so a view is safe to read during a render while writes commit.
        """
        with self._lock:
            return {kind: dict(ents) for kind, ents in self._data.items()}

    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._settings)

    # ------------------------------------------------------------------ writes

    def _persist_entity(self, kind: str, entity: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO entities(kind, id, json, updated_at) VALUES(?,?,?,?) "
            "ON CONFLICT(kind, id) DO UPDATE SET json=excluded.json, updated_at=excluded.updated_at",
            (kind, entity["id"], json.dumps(entity, separators=(",", ":")), time.time()),
        )

    def put(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and upsert one entity. Returns the stored document."""
        if kind not in ENTITY_MODELS:
            raise ValidationError(f"unknown entity kind: {kind}")
        data = validate_model(kind, payload)
        eid = data["id"]
        with self._lock:
            old = self._data[kind].get(eid)
            self._data[kind][eid] = data
            try:
                self.validate_graph()
            except ValidationError:
                if old is None:
                    del self._data[kind][eid]
                else:
                    self._data[kind][eid] = old
                raise
            try:
                with self._conn:
                    self._persist_entity(kind, data)
            except Exception:
                if old is None:
                    self._data[kind].pop(eid, None)
                else:
                    self._data[kind][eid] = old
                raise
            self._revision += 1
            return copy.deepcopy(data)

    def put_many(self, items: list[tuple[str, dict[str, Any]]]) -> dict[str, int]:
        """Transactionally validate and upsert several entities (all-or-nothing)."""
        validated: list[tuple[str, dict[str, Any]]] = []
        seen: set[tuple[str, str]] = set()
        for kind, payload in items:
            if kind not in ENTITY_MODELS:
                raise ValidationError(f"unknown entity kind: {kind}")
            data = validate_model(kind, payload)
            key = (kind, data["id"])
            if key in seen:
                raise ValidationError(f"duplicate {kind}/{data['id']} in batch")
            seen.add(key)
            validated.append((kind, data))
        with self._lock:
            previous: list[tuple[str, str, dict[str, Any] | None]] = []
            for kind, data in validated:
                previous.append((kind, data["id"], self._data[kind].get(data["id"])))
                self._data[kind][data["id"]] = data
            try:
                self.validate_graph()
            except ValidationError:
                for kind, eid, old in reversed(previous):
                    if old is None:
                        self._data[kind].pop(eid, None)
                    else:
                        self._data[kind][eid] = old
                raise
            try:
                with self._conn:
                    for kind, data in validated:
                        self._persist_entity(kind, data)
            except Exception:
                for kind, eid, old in reversed(previous):
                    if old is None:
                        self._data[kind].pop(eid, None)
                    else:
                        self._data[kind][eid] = old
                raise
            self._revision += 1
        counts: dict[str, int] = {}
        for kind, _ in validated:
            counts[kind] = counts.get(kind, 0) + 1
        return counts

    def _references_to(self, kind: str, entity_id: str) -> list[str]:
        refs: list[str] = []

        def scan(rid: str, cond: bool) -> None:
            if cond:
                refs.append(rid)

        if kind == "devices":
            for f in self._data["fixtures"].values():
                scan(f"fixtures/{f['id']}", f["device_id"] == entity_id)
        elif kind == "fixtures":
            for p in self._data["placements"].values():
                scan(f"placements/{p['id']}", p["fixture_id"] == entity_id)
            for g in self._data["groups"].values():
                if any(m["fixture_id"] == entity_id for m in g["members"]):
                    refs.append(f"groups/{g['id']}")
        elif kind == "spaces":
            for p in self._data["placements"].values():
                scan(f"placements/{p['id']}", p["space_id"] == entity_id)
        elif kind == "groups":
            for s in self._data["scenes"].values():
                if any(a["group_id"] == entity_id for a in s["assignments"]):
                    refs.append(f"scenes/{s['id']}")
        elif kind == "effects":
            for s in self._data["scenes"].values():
                if any(a["effect_id"] == entity_id for a in s["assignments"]):
                    refs.append(f"scenes/{s['id']}")
        elif kind == "scenes":
            for p in self._data["playlists"].values():
                if any(i["scene_id"] == entity_id for i in p["items"]):
                    refs.append(f"playlists/{p['id']}")
            for s in self._data["schedules"].values():
                if s["scene_id"] == entity_id:
                    refs.append(f"schedules/{s['id']}")
            if self._settings.get("autoplay_scene_id") == entity_id:
                refs.append("settings.autoplay_scene_id")
        return refs

    def delete(self, kind: str, entity_id: str) -> None:
        self._check_kind(kind)
        with self._lock:
            if entity_id not in self._data[kind]:
                raise NotFound(f"{kind}/{entity_id} not found")
            refs = self._references_to(kind, entity_id)
            if refs:
                raise Conflict(
                    f"cannot delete {kind}/{entity_id}: still referenced by " + ", ".join(refs[:8])
                )
            old = self._data[kind].pop(entity_id)
            try:
                self.validate_graph()
            except ValidationError as exc:
                self._data[kind][entity_id] = old
                raise Conflict(f"cannot delete {kind}/{entity_id}: {exc}") from exc
            try:
                with self._conn:
                    self._conn.execute("DELETE FROM entities WHERE kind=? AND id=?", (kind, entity_id))
            except Exception:
                self._data[kind][entity_id] = old
                raise
            self._revision += 1

    def set_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        merged = dict(self._settings)
        merged.update(payload)
        try:
            model = EngineSettings.model_validate(merged)
        except Exception as exc:  # pydantic
            raise ValidationError(f"settings: {exc}") from exc
        data = model.model_dump()
        with self._lock:
            if data.get("autoplay_scene_id") and data["autoplay_scene_id"] not in self._data["scenes"]:
                raise ValidationError("autoplay_scene_id does not reference an existing scene")
            old = self._settings
            self._settings = data
            try:
                with self._conn:
                    self._conn.execute(
                        "INSERT INTO meta(key, value) VALUES('settings', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (json.dumps(data, separators=(",", ":")),),
                    )
            except Exception:
                self._settings = old
                raise
            self._revision += 1
            return copy.deepcopy(data)

    # ------------------------------------------------------------------ graph validation

    def validate_graph(self, data: dict[str, dict[str, dict[str, Any]]] | None = None) -> None:
        d = data if data is not None else self._data
        devices = d["devices"]
        fixtures = d["fixtures"]
        spaces = d["spaces"]
        placements = d["placements"]
        groups = d["groups"]
        scenes = d["scenes"]
        playlists = d["playlists"]
        schedules = d["schedules"]

        # Endpoint ownership: one ChromaFlow device owns a DDP host:port, or for
        # sACN each (host or multicast group, port, universe) pair. Receivers like
        # WLED expose several universes on one host:port, so disjoint universe
        # ranges are allowed; overlapping ranges would be competing streams.
        endpoints: dict[tuple[Any, ...], str] = {}
        for dev in devices.values():
            proto = dev["protocol"]
            host = dev["host"].strip().lower()
            port = int(dev["port"])
            if proto == "sacn":
                size = int(dev["universe_size"])
                offset = int(dev["channel_offset"])
                start = int(dev["universe"])
                total = int(dev["pixel_count"]) * len(dev["channels"])
                first = size - offset
                if first <= 0:
                    raise ValidationError(
                        f"device {dev['id']} has no DMX slots in its first universe "
                        f"(universe_size={size}, channel_offset={offset})"
                    )
                count = 1 if total <= first else 1 + (total - first + size - 1) // size
                dest = "*" if dev.get("multicast", True) else host
                keys = [("sacn", dest, port, u) for u in range(start, start + count)]
            else:
                keys = [("ddp", host, port)]
            for key in keys:
                if key in endpoints:
                    if proto == "sacn":
                        detail = f"sACN {host}:{port} universe {key[-1]}"
                    else:
                        detail = f"DDP {host}:{port}"
                    raise ValidationError(
                        f"devices {endpoints[key]!r} and {dev['id']!r} share the same endpoint {detail}"
                    )
                endpoints[key] = dev["id"]

        # Fixtures
        used: dict[str, list[tuple[int, int, str]]] = {}
        for fix in fixtures.values():
            dev = devices.get(fix["device_id"])
            if dev is None:
                raise ValidationError(f"fixture {fix['id']} references missing device {fix['device_id']}")
            profile = PROFILES[fix["profile"]]
            if profile["channels"] != dev["channels"]:
                raise ValidationError(
                    f"fixture {fix['id']} profile {fix['profile']} needs {profile['channels']} "
                    f"but device {dev['id']} is {dev['channels']}"
                )
            if profile["single_emitter"] and fix["pixel_count"] != 1:
                raise ValidationError(f"fixture {fix['id']} single-emitter profile requires pixel_count 1")
            start = fix["start_pixel"]
            end = start + fix["pixel_count"]
            if end > dev["pixel_count"]:
                raise ValidationError(
                    f"fixture {fix['id']} patch [{start},{end}) exceeds device {dev['id']} "
                    f"pixel count {dev['pixel_count']}"
                )
            for s, e, other in used.get(dev["id"], []):
                if start < e and s < end:
                    raise ValidationError(
                        f"fixture {fix['id']} patch [{start},{end}) overlaps fixture {other} "
                        f"[{s},{e}) on device {dev['id']}"
                    )
            used.setdefault(dev["id"], []).append((start, end, fix["id"]))

        # Placements
        placed: set[str] = set()
        for pl in placements.values():
            fix = fixtures.get(pl["fixture_id"])
            if fix is None:
                raise ValidationError(f"placement {pl['id']} references missing fixture {pl['fixture_id']}")
            if pl["space_id"] not in spaces:
                raise ValidationError(f"placement {pl['id']} references missing space {pl['space_id']}")
            if pl["fixture_id"] in placed:
                raise ValidationError(f"fixture {pl['fixture_id']} has more than one placement")
            placed.add(pl["fixture_id"])
            try:
                geometry.validate_geometry(pl["geometry"], fix["pixel_count"])
            except geometry.GeometryError as exc:
                raise ValidationError(f"placement {pl['id']}: {exc}") from exc
            if pl.get("coverage"):
                prof = PROFILES[fix["profile"]]
                if not prof["single_emitter"] or fix["pixel_count"] != 1:
                    raise ValidationError(
                        f"placement {pl['id']}: projected coverage is only valid for single-emitter "
                        "fixtures with one independently controllable color"
                    )

        # Groups
        for grp in groups.values():
            seen_members: set[str] = set()
            for m in grp["members"]:
                if m["fixture_id"] in seen_members:
                    raise ValidationError(
                        f"group {grp['id']} lists fixture {m['fixture_id']} more than once"
                    )
                seen_members.add(m["fixture_id"])
                fix = fixtures.get(m["fixture_id"])
                if fix is None:
                    raise ValidationError(f"group {grp['id']} references missing fixture {m['fixture_id']}")
                start = 0 if m.get("start") is None else int(m["start"])
                end = fix["pixel_count"] if m.get("end") is None else int(m["end"])
                if not (0 <= start < end <= fix["pixel_count"]):
                    raise ValidationError(
                        f"group {grp['id']} member range [{start},{end}) invalid for fixture "
                        f"{fix['id']} ({fix['pixel_count']} px)"
                    )

        # Scenes
        for sc in scenes.values():
            for a in sc["assignments"]:
                if a["group_id"] not in groups:
                    raise ValidationError(f"scene {sc['id']} references missing group {a['group_id']}")
                eff = d["effects"].get(a["effect_id"])
                if eff is None:
                    raise ValidationError(f"scene {sc['id']} references missing effect {a['effect_id']}")
                for lk, ov in (a.get("overrides") or {}).items():
                    if not str(lk).isdigit():
                        raise ValidationError(f"scene {sc['id']} override key {lk!r} must be a layer index")
                    li = int(lk)
                    if li < 0 or li >= len(eff["layers"]):
                        raise ValidationError(f"scene {sc['id']} override references layer {li} out of range")
                    layer = eff["layers"][li]
                    merged = dict(layer.get("params") or {})
                    merged.update(ov)
                    try:
                        fx.validate_params(layer["type"], merged)
                    except ValidationError as exc:
                        raise ValidationError(f"scene {sc['id']} override invalid: {exc}") from exc

        for pl in playlists.values():
            for item in pl["items"]:
                if item["scene_id"] not in scenes:
                    raise ValidationError(f"playlist {pl['id']} references missing scene {item['scene_id']}")
        for sch in schedules.values():
            if sch["scene_id"] not in scenes:
                raise ValidationError(f"schedule {sch['id']} references missing scene {sch['scene_id']}")
        auto = self._settings.get("autoplay_scene_id") if data is None else None
        if data is None and auto and auto not in scenes:
            raise ValidationError("settings.autoplay_scene_id references a missing scene")

        # Effects: validate generator payloads deeply
        for eff in d["effects"].values():
            try:
                fx.validate_effect(eff)
            except ValidationError as exc:
                raise ValidationError(f"effect {eff['id']}: {exc}") from exc

    # ------------------------------------------------------------------ bulk / backup

    def _write_all(self) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM entities")
                for kind, entities in self._data.items():
                    for entity in entities.values():
                        self._persist_entity(kind, entity)
            self._revision += 1

    def export_config(self) -> dict[str, Any]:
        with self._lock:
            settings = copy.deepcopy(self._settings)
            settings["api_token"] = ""
            if settings.get("mqtt"):
                settings["mqtt"]["password"] = ""
            return {
                "format": "chromaflow-export",
                "version": 1,
                "schema_version": SCHEMA_VERSION,
                "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "entities": copy.deepcopy(self._data),
                "settings": settings,
            }

    def import_config(self, payload: dict[str, Any], *, dry_run: bool = True) -> dict[str, Any]:
        """Validate an export/import payload. Applies only when dry_run is False."""
        if not isinstance(payload, dict) or payload.get("format") != "chromaflow-export":
            raise ValidationError("not a ChromaFlow export (format must be 'chromaflow-export')")
        if payload.get("version") != 1:
            raise ValidationError(f"unsupported export version {payload.get('version')!r}")
        raw_entities = payload.get("entities")
        if not isinstance(raw_entities, dict):
            raise ValidationError("export entities must be an object")
        data = _default_data()
        warnings: list[str] = []
        for kind in KINDS:
            items = raw_entities.get(kind, {})
            if isinstance(items, list):
                items = {str(item.get("id")): item for item in items if isinstance(item, dict)}
            if not isinstance(items, dict):
                raise ValidationError(f"export {kind} must be an object or list")
            for key, doc in items.items():
                if not isinstance(doc, dict):
                    raise ValidationError(f"export {kind}/{key} must be an object")
                d = dict(doc)
                d.setdefault("id", key)
                if d["id"] != key:
                    raise ValidationError(f"export {kind}/{key} id mismatch ({d['id']})")
                data[kind][key] = validate_model(kind, d)
        for kind in ("fixtures", "placements", "groups", "scenes", "playlists", "schedules"):
            pass
        self.validate_graph(data)
        settings_in = payload.get("settings")
        settings: dict[str, Any] | None = None
        if settings_in is not None:
            if not isinstance(settings_in, dict):
                raise ValidationError("export settings must be an object")
            merged = dict(self._settings)
            incoming = {k: v for k, v in settings_in.items() if k != "id"}
            # Never import credentials from an export; keep existing secrets.
            if "api_token" in incoming:
                incoming.pop("api_token")
            if isinstance(incoming.get("mqtt"), dict):
                mqtt_in = dict(incoming["mqtt"])
                mqtt_in.pop("password", None)
                merged_mqtt = dict(merged.get("mqtt", {}))
                merged_mqtt.update(mqtt_in)
                incoming["mqtt"] = merged_mqtt
            merged.update(incoming)
            try:
                settings = EngineSettings.model_validate(merged).model_dump()
            except Exception as exc:
                raise ValidationError(f"export settings: {exc}") from exc
            auto = settings.get("autoplay_scene_id")
            if auto and auto not in data["scenes"]:
                raise ValidationError(f"export settings autoplay_scene_id {auto!r} references a missing scene")
            if not settings.get("timezone"):
                settings["timezone"] = "UTC"
        report = {
            "dry_run": dry_run,
            "counts": {k: len(v) for k, v in data.items()},
            "warnings": warnings,
            "applied": False,
        }
        if dry_run:
            return report
        with self._lock:
            old_data = self._data
            old_settings = self._settings
            self._data = data
            if settings is not None:
                self._settings = settings
            try:
                with self._conn:
                    self._conn.execute("DELETE FROM entities")
                    for kind, ents in data.items():
                        for ent in ents.values():
                            self._persist_entity(kind, ent)
                    if settings is not None:
                        self._conn.execute(
                            "INSERT INTO meta(key, value) VALUES('settings', ?) "
                            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            (json.dumps(settings, separators=(",", ":")),),
                        )
            except Exception:
                self._data = old_data
                self._settings = old_settings
                raise
            self._revision += 1
        report["applied"] = True
        return report

    def backup_dir(self) -> Path:
        p = self.db_path.parent / "backups"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def backup(self) -> str:
        with self._lock:
            name = f"chromaflow-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.db"
            dest = self.backup_dir() / name
            target = sqlite3.connect(str(dest))
            try:
                self._conn.backup(target)
            finally:
                target.close()
            return name

    def list_backups(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.backup_dir().glob("chromaflow-backup-*.db"), reverse=True):
            st = p.stat()
            out.append({"name": p.name, "size": st.st_size, "modified": st.st_mtime})
        return out

    def restore(self, name: str) -> dict[str, Any]:
        if "/" in name or "\\" in name or not name.startswith("chromaflow-backup-") or not name.endswith(".db"):
            raise ValidationError("invalid backup name")
        path = self.backup_dir() / name
        if not path.is_file():
            raise NotFound(f"backup {name} not found")
        tmp = Store(path, seed_presets=False)
        try:
            tmp.validate_graph()
            new_data = tmp.snapshot()
            new_settings = tmp.get_settings()
        finally:
            tmp.close()
        with self._lock:
            old_data, old_settings = self._data, self._settings
            self._data, self._settings = new_data, new_settings
            try:
                with self._conn:
                    self._conn.execute("DELETE FROM entities")
                    for kind, ents in new_data.items():
                        for ent in ents.values():
                            self._persist_entity(kind, ent)
                    self._conn.execute(
                        "INSERT INTO meta(key, value) VALUES('settings', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (json.dumps(new_settings, separators=(",", ":")),),
                    )
            except Exception:
                self._data, self._settings = old_data, old_settings
                raise
            self._revision += 1
        return {"restored": name, "counts": {k: len(v) for k, v in new_data.items()}}

    def clear_entities(self) -> None:
        """Remove all entities and return to seeded presets (used by tests/demo reset)."""
        with self._lock:
            self._data = _default_data()
            self._settings = EngineSettings().model_dump()
            with self._conn:
                self._conn.execute("DELETE FROM entities")
                self._conn.execute("DELETE FROM meta WHERE key='settings'")
            self._revision += 1
