"""Planning for the non-device parts of a LedFx config: palettes, groups, effects, scenes, playlists, audio.

Called from :func:`chromaflow.ledfx.build_import_plan` after devices and fixtures have been planned. Like
the rest of the importer it only *reads* (the export and the ChromaFlow store view) and returns documents to
write; ``import_ledfx`` applies them in one transaction.

Idempotency rules (documented in README/USAGE):

* Every generated id lives in the ``ledfx-`` namespace and is derived from LedFx ids, so a repeat import
  finds its earlier results instead of creating duplicates.
* An existing document that is identical is reported as *unchanged*; one that differs is *updated* only when
  ``overwrite`` is set, otherwise it is skipped with a report entry (it may carry local edits).
* Documents outside that namespace are never read for update and never overwritten.
* Imported scenes and playlists are stored only: nothing is activated, scheduled or set as autoplay.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from typing import Any

from .ledfx_effects import (
    PaletteResolver,
    Unmapped,
    map_effect,
    normalize_type,
    parse_color,
    parse_css_gradient,
)
from .models import AudioSettings, ValidationError, validate_model

NAMESPACE = "ledfx-"
BLACK_EFFECT_ID = "ledfx-fx-black"
_AUDIO_KEYS = {
    "source": "source", "device": "device", "audio_device": "device", "gain": "gain",
    "sensitivity": "sensitivity", "decay": "decay", "beat_sensitivity": "beat_sensitivity", "agc": "agc",
}


def slug(value: Any, default: str = "item") -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(value)).strip("-").lower()
    return s[:60] or default


class _Ids:
    """Deterministic id allocation: a slug, plus a short hash when two raw ids share a slug."""

    def __init__(self) -> None:
        self.by_raw: dict[tuple[str, str], str] = {}
        self.used: dict[str, tuple[str, str]] = {}

    def alloc(self, prefix: str, raw: Any) -> str:
        key = (prefix, str(raw))
        if key in self.by_raw:
            return self.by_raw[key]
        cand = f"{prefix}{slug(raw)}"
        if cand in self.used and self.used[cand] != key:
            cand = f"{cand}-{hashlib.sha1(str(raw).encode()).hexdigest()[:6]}"
        self.by_raw[key] = cand
        self.used[cand] = key
        return cand


def _items(raw: Any, id_keys: tuple[str, ...] = ("id",)) -> list[tuple[str, Any]]:
    """(id, object) pairs from either a dict keyed by id or a list of objects carrying an id."""
    out: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            out.append((str(k), v))
    elif isinstance(raw, list):
        for i, v in enumerate(raw):
            if isinstance(v, dict):
                rid = next((v[k] for k in id_keys if v.get(k)), None) or v.get("name") or f"item-{i}"
                out.append((str(rid), v))
    return out


class ContentPlanner:
    def __init__(self, cfg: dict[str, Any], view: dict[str, dict[str, Any]], settings: dict[str, Any], *,
                 vfix: dict[str, list[str]], dev_fix: dict[str, list[str]], virtual_names: dict[str, str],
                 excluded: dict[str, str], overwrite: bool, warnings: list[str], skipped: list[dict[str, Any]],
                 unsupported: list[dict[str, Any]], media_names: Iterable[str] = ()):
        self.media_names = list(media_names)
        self.cfg, self.view, self.settings = cfg, view, settings
        self.vfix, self.dev_fix, self.virtual_names, self.excluded = vfix, dev_fix, virtual_names, excluded
        self.overwrite = overwrite
        self.warnings, self.skipped, self.unsupported = warnings, skipped, unsupported
        self.ids = _Ids()
        self.docs: dict[str, list[dict[str, Any]]] = {k: [] for k in ("palettes", "groups", "effects", "scenes", "playlists")}
        self.updates: dict[str, list[str]] = {}
        self.unchanged: dict[str, list[str]] = {}
        self.effect_notes: list[dict[str, Any]] = []
        self.scene_report: list[dict[str, Any]] = []
        self.playlist_report: list[dict[str, Any]] = []
        self.resolver = PaletteResolver()
        self._group_ids: dict[str, str | None] = {}
        self._planned_ids: dict[str, set[str]] = {k: set() for k in self.docs}
        self._available_scenes: dict[str, str] = {}  # LedFx scene id -> ChromaFlow scene id
        self._black_planned = False

    # ------------------------------------------------------------------ classification

    def _put(self, kind: str, doc: dict[str, Any], label: str) -> str | None:
        """Validate ``doc`` and record it as new / updated / unchanged / skipped. Returns the status."""
        try:
            norm = validate_model(kind, doc)
        except ValidationError as exc:
            self.unsupported.append({"id": label, "type": kind[:-1], "reason": f"does not validate in ChromaFlow: {exc}"})
            return None
        eid = norm["id"]
        existing = self.view.get(kind, {}).get(eid)
        self._planned_ids[kind].add(eid)
        if existing is None:
            self.docs[kind].append(norm)
            return "new"
        if existing == norm:
            self.unchanged.setdefault(kind, []).append(eid)
            return "unchanged"
        if self.overwrite:
            self.docs[kind].append(norm)
            self.updates.setdefault(kind, []).append(eid)
            return "update"
        self.skipped.append({"id": eid, "kind": kind,
                             "reason": "already exists with different content (edited locally, or LedFx changed); "
                                       "use overwrite to update it"})
        self.warnings.append(f"{kind[:-1]} {eid!r}: exists with different content; skipped (overwrite not requested)")
        return "conflict"

    # ------------------------------------------------------------------ palettes

    def plan_palettes(self) -> None:
        for sid, raw in _items(self.cfg.get("user_gradients"), ("id", "name")):
            name = raw.get("name", sid) if isinstance(raw, dict) else sid
            text = (raw.get("gradient") or raw.get("css") or raw.get("color")) if isinstance(raw, dict) else raw
            pid = self.ids.alloc("ledfx-gradient-", sid)
            try:
                colors, pos = parse_css_gradient(text)
            except ValueError as exc:
                self.unsupported.append({"id": sid, "type": "user_gradient", "reason": f"gradient not importable: {exc}"})
                self.warnings.append(f"user gradient {sid!r}: {exc}; not imported")
                continue
            doc = {"id": pid, "name": f"LedFx gradient: {name}"[:120], "colors": colors, "positions": pos,
                   "description": f"Imported from LedFx user_gradients[{sid!r}]"}
            if self._put("palettes", doc, sid) is not None:
                self.resolver.gradient_ids[sid] = pid
        for sid, raw in _items(self.cfg.get("user_colors"), ("id", "name")):
            text = raw.get("color", raw.get("value")) if isinstance(raw, dict) else raw
            color = parse_color(text)
            pid = self.ids.alloc("ledfx-color-", sid)
            if color is None:
                self.unsupported.append({"id": sid, "type": "user_color", "reason": f"colour {text!r} not understood"})
                self.warnings.append(f"user colour {sid!r}: value not understood; not imported")
                continue
            doc = {"id": pid, "name": f"LedFx colour: {sid}"[:120], "colors": [color],
                   "description": f"Imported from LedFx user_colors[{sid!r}]"}
            if self._put("palettes", doc, sid) is not None:
                self.resolver.color_ids[sid] = pid

    # ------------------------------------------------------------------ groups

    def group_for(self, vid: str) -> str | None:
        """ChromaFlow group id for a LedFx virtual (created on first use), or ``None`` with no fixtures."""
        if vid in self._group_ids:
            return self._group_ids[vid]
        fixtures = [] if vid in self.excluded else list(dict.fromkeys(self.vfix.get(vid) or self.dev_fix.get(vid) or []))
        gid: str | None = None
        if fixtures:
            gid = self.ids.alloc("ledfx-vg-", vid)
            doc = {"id": gid, "name": f"LedFx: {self.virtual_names.get(vid, vid)}"[:120],
                   "members": [{"fixture_id": f} for f in fixtures], "tags": ["ledfx"]}
            if self._put("groups", doc, vid) is None:
                gid = None
        self._group_ids[vid] = gid
        return gid

    def plan_groups(self) -> None:
        for vid in list(self.vfix):
            self.group_for(vid)

    def _why_no_group(self, vid: str) -> str:
        if vid in self.excluded:
            return self.excluded[vid]
        if vid in self.virtual_names or vid in self.vfix:
            return "none of its device outputs were imported (unsupported, skipped or not in this export)"
        return "no such virtual (or device) in this LedFx export"

    # ------------------------------------------------------------------ effects

    def _effect_doc(self, eid: str, name: str, mapped: Any, origin: str) -> dict[str, Any]:
        desc = f"Imported from LedFx {origin} (type {mapped.type!r})."
        if mapped.notes:
            desc += " Notes: " + "; ".join(mapped.notes) + "."
        if mapped.ignored:
            desc += " Settings not carried over: " + ", ".join(mapped.ignored) + "."
        return {"id": eid, "name": name[:120], "description": desc, "coordinate_mode": "group",
                "loop_duration": 10.0, "layers": mapped.layers}

    def _record_notes(self, eid: str, label: str, mapped: Any) -> None:
        if mapped.notes or mapped.ignored:
            self.effect_notes.append({"id": eid, "effect": label, "notes": list(mapped.notes),
                                      "ignored": list(mapped.ignored)})

    def _black_effect(self) -> str:
        if not self._black_planned:
            self._black_planned = True
            self._put("effects", {
                "id": BLACK_EFFECT_ID, "name": "LedFx: Black", "description": "Imported from LedFx 'force black' actions.",
                "layers": [{"type": "solid", "params": {"color": "#000000"}}]}, BLACK_EFFECT_ID)
        return BLACK_EFFECT_ID

    def plan_presets(self) -> None:
        for source in ("user_presets", "ledfx_presets", "custom_presets"):
            raw = self.cfg.get(source)
            if raw is None:
                continue
            if not isinstance(raw, dict):
                self.unsupported.append({"id": source, "type": "presets", "reason": "expected an object keyed by effect type"})
                continue
            tag = "builtin" if source == "ledfx_presets" else "user"
            for etype, presets in raw.items():
                if not isinstance(presets, dict):
                    self.unsupported.append({"id": f"{source}.{etype}", "type": "presets",
                                             "reason": "expected an object keyed by preset id"})
                    continue
                for pid, pobj in presets.items():
                    label = f"{source}.{etype}.{pid}"
                    pcfg = pobj.get("config") if isinstance(pobj, dict) and isinstance(pobj.get("config"), dict) else pobj
                    pname = pobj.get("name", pid) if isinstance(pobj, dict) else pid
                    try:
                        mapped = map_effect(etype, pcfg, self.resolver, self.media_names)
                    except Unmapped as exc:
                        self.skipped.append({"id": label, "reason": str(exc)})
                        self.warnings.append(f"preset {label!r}: {exc}; skipped")
                        continue
                    eid = self.ids.alloc(f"ledfx-{tag}-preset-", f"{normalize_type(etype)}-{pid}")
                    if mapped.brightness < 1.0:
                        mapped.notes.append("per-effect brightness is stored on scene assignments, not on the effect")
                    doc = self._effect_doc(eid, f"LedFx {tag} preset: {mapped.label} - {pname}", mapped, f"{source}[{etype}][{pid}]")
                    if self._put("effects", doc, label) is not None:
                        self._record_notes(eid, label, mapped)

    # ------------------------------------------------------------------ scenes

    def plan_scenes(self) -> None:
        for sid, sobj in _items(self.cfg.get("scenes")):
            if not isinstance(sobj, dict):
                self.unsupported.append({"id": sid, "type": "scene", "reason": "scene is not an object"})
                continue
            sname = str(sobj.get("name") or sid)
            report: dict[str, Any] = {"ledfx_id": sid, "name": sname, "assignments": 0, "ignored": 0,
                                      "skipped": [], "status": None}
            assignments: list[dict[str, Any]] = []
            seen_groups: set[str] = set()
            for vid, spec in _items(sobj.get("virtuals"), ("virtual_id", "id")):
                spec = spec if isinstance(spec, dict) else {}
                effect_obj = spec.get("effect") if isinstance(spec.get("effect"), dict) else {}
                etype = spec.get("type") or effect_obj.get("type")
                ecfg = spec.get("config") if isinstance(spec.get("config"), dict) else effect_obj.get("config")
                action = str(spec.get("action") or ("activate" if etype else "ignore")).strip().lower()
                if action == "ignore":
                    report["ignored"] += 1
                    continue
                gid = self.group_for(vid)
                if gid is None:
                    msg = f"scene {sname!r}: virtual {vid!r} not imported ({self._why_no_group(vid)}); assignment skipped"
                    report["skipped"].append(msg)
                    self.warnings.append(msg)
                    continue
                if gid in seen_groups:
                    msg = f"scene {sname!r}: virtual {vid!r} maps to a group already assigned in this scene; skipped"
                    report["skipped"].append(msg)
                    self.warnings.append(msg)
                    continue
                if action in ("forceblack", "force_black", "black", "stop"):
                    assignments.append({"group_id": gid, "effect_id": self._black_effect(), "priority": 0,
                                        "brightness": 1.0, "overrides": {}})
                    seen_groups.add(gid)
                    report["assignments"] += 1
                    continue
                if action not in ("activate", "start", "set"):
                    msg = f"scene {sname!r}: virtual {vid!r}: unknown action {action!r}; assignment skipped"
                    report["skipped"].append(msg)
                    self.warnings.append(msg)
                    continue
                try:
                    mapped = map_effect(etype, ecfg, self.resolver, self.media_names)
                except Unmapped as exc:
                    msg = f"scene {sname!r}: virtual {vid!r}: {exc}; assignment skipped"
                    report["skipped"].append(msg)
                    self.warnings.append(msg)
                    self.unsupported.append({"id": f"{sid}:{vid}", "type": str(etype or "(missing)"), "reason": str(exc)})
                    continue
                eid = self.ids.alloc("ledfx-fx-", f"{sid}--{vid}")
                vname = self.virtual_names.get(vid, vid)
                doc = self._effect_doc(eid, f"LedFx {mapped.label}: {sname} / {vname}", mapped,
                                       f"scene {sname!r}, virtual {vid!r}")
                status = self._put("effects", doc, f"{sid}:{vid}")
                if status is None:
                    report["skipped"].append(f"virtual {vid!r}: effect does not validate")
                    continue
                self._record_notes(eid, f"{sid}:{vid}", mapped)
                assignments.append({"group_id": gid, "effect_id": eid, "priority": 0,
                                    "brightness": mapped.brightness, "overrides": {}})
                seen_groups.add(gid)
                report["assignments"] += 1
            cid = self.ids.alloc("ledfx-scene-", sid)
            if not assignments:
                report["status"] = "skipped"
                self.skipped.append({"id": sid, "kind": "scenes", "reason": "no importable assignments"})
                self.warnings.append(f"scene {sname!r}: no importable assignments; scene not created")
                self.scene_report.append(report)
                continue
            doc = {"id": cid, "name": sname[:120], "assignments": assignments}
            status = self._put("scenes", doc, sid)
            report.update(id=cid, status=status or "invalid")
            if status is not None:
                self._available_scenes[sid] = cid
            self.scene_report.append(report)

    # ------------------------------------------------------------------ playlists

    def _playlist_jitter(self, pobj: dict[str, Any], pname: str) -> float:
        """LedFx ``timing.jitter`` ({enabled, factor}, a bare number or a flag) -> ChromaFlow jitter fraction 0..1."""
        timing = pobj.get("timing") if isinstance(pobj.get("timing"), dict) else {}
        raw = timing.get("jitter", pobj.get("jitter"))
        enabled: bool | None = None
        factor: Any = None
        if isinstance(raw, dict):
            enabled = bool(raw.get("enabled", True))
            factor = raw.get("factor", raw.get("amount"))
        elif isinstance(raw, bool):
            enabled = raw
        elif isinstance(raw, (int, float)):
            enabled, factor = raw > 0, raw
        flag = timing.get("jitter_enabled")
        if flag is not None:
            enabled = bool(flag) and enabled is not False
        if not enabled:
            return 0.0
        if isinstance(factor, bool) or not isinstance(factor, (int, float)):
            factor = 0.1  # LedFx's default factor when none is given
        if factor <= 0:
            return 0.0
        clamped = min(float(factor), 1.0)
        if clamped != float(factor):
            self.warnings.append(f"playlist {pname!r}: jitter factor {factor:g} clamped to 1")
        return round(clamped, 4)

    def plan_playlists(self) -> None:
        for pid, pobj in _items(self.cfg.get("playlists")):
            if not isinstance(pobj, dict):
                self.unsupported.append({"id": pid, "type": "playlist", "reason": "playlist is not an object"})
                continue
            pname = str(pobj.get("name") or pid)
            report: dict[str, Any] = {"ledfx_id": pid, "name": pname, "items": 0, "dropped": [], "status": None}
            raw_items = pobj.get("items")
            if raw_items is None:
                raw_items = pobj.get("scenes")
            if not isinstance(raw_items, list) or not raw_items:
                self.unsupported.append({"id": pid, "type": "playlist", "reason": "no scene list (items) found"})
                report["status"] = "unsupported"
                self.playlist_report.append(report)
                continue
            default_ms = pobj.get("default_duration_ms")
            default_s = float(default_ms) / 1000.0 if isinstance(default_ms, (int, float)) and default_ms > 0 else None
            items: list[dict[str, Any]] = []
            for it in raw_items:
                if isinstance(it, str):
                    sref, dur = it, None
                elif isinstance(it, dict):
                    sref = it.get("scene_id") or it.get("scene") or it.get("id")
                    if isinstance(it.get("duration_ms"), (int, float)):
                        dur = float(it["duration_ms"]) / 1000.0
                    elif isinstance(it.get("duration"), (int, float)):
                        dur = float(it["duration"])
                    else:
                        dur = None
                else:
                    report["dropped"].append(f"unrecognised item {it!r}")
                    continue
                cf = self._available_scenes.get(str(sref))
                if cf is None:
                    own = self.ids.alloc("ledfx-scene-", sref)
                    if own in self.view.get("scenes", {}):  # imported by an earlier run
                        cf = own
                if cf is None:
                    report["dropped"].append(f"scene {sref!r} was not imported")
                    continue
                if dur is None:
                    dur = default_s if default_s is not None else 10.0
                    if default_s is None:
                        report["dropped"].append(f"scene {sref!r} has no duration; 10 s used")
                if not 0.1 <= dur <= 86400:
                    clamped = min(max(dur, 0.1), 86400.0)
                    report["dropped"].append(f"scene {sref!r} duration {dur:g}s clamped to {clamped:g}s")
                    dur = clamped
                items.append({"scene_id": cf, "duration_s": dur})
            for msg in report["dropped"]:
                self.warnings.append(f"playlist {pname!r}: {msg}")
            mode = str(pobj.get("mode", "sequence")).lower()
            cf_mode = "sequential"
            if mode in ("shuffle", "random"):
                cf_mode = "shuffle"
            elif mode not in ("sequence", "sequential", "loop", ""):
                self.warnings.append(f"playlist {pname!r}: mode {mode!r} is not supported; imported as an ordered, looping list")
            jitter = self._playlist_jitter(pobj, pname)
            if not items:
                self.unsupported.append({"id": pid, "type": "playlist", "reason": "none of its scenes could be imported"})
                report["status"] = "unsupported"
                self.playlist_report.append(report)
                continue
            doc = {"id": self.ids.alloc("ledfx-playlist-", pid), "name": pname[:120], "items": items, "loop": True}
            if cf_mode != "sequential":
                doc["mode"] = cf_mode
            if jitter:
                doc["jitter"] = jitter
            status = self._put("playlists", doc, pid)
            report.update(id=doc["id"], items=len(items), status=status or "invalid")
            self.playlist_report.append(report)

    # ------------------------------------------------------------------ audio

    def plan_audio(self) -> dict[str, Any] | None:
        raw = self.cfg.get("audio")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            self.unsupported.append({"id": "audio", "type": "audio", "reason": "audio section is not an object"})
            return None
        current = dict(self.settings.get("audio") or {})
        patch: dict[str, Any] = {}
        ignored: list[str] = []
        for k, v in raw.items():
            dest = _AUDIO_KEYS.get(k)
            if dest is None or v is None:
                ignored.append(k)
                continue
            if dest == "device":
                patch["device"] = str(v)
                patch.setdefault("source", "device")
            else:
                patch[dest] = v
        patch["enabled"] = False  # importing never starts capture
        try:
            merged = AudioSettings.model_validate({**current, **patch}).model_dump()
        except Exception as exc:  # noqa: BLE001
            self.unsupported.append({"id": "audio", "type": "audio", "reason": f"settings not valid in ChromaFlow: {exc}"[:300]})
            self.warnings.append("audio settings: not valid in ChromaFlow; not imported")
            return {"status": "invalid", "patch": {}, "ignored": sorted(ignored)}
        changes = {k: merged[k] for k in patch if merged.get(k) != current.get(k)}
        report: dict[str, Any] = {"patch": changes, "ignored": sorted(ignored), "capture_enabled": False}
        if current.get("enabled"):
            report["status"] = "skipped"
            report["patch"] = {}
            self.warnings.append("audio settings: audio capture is currently enabled; not changing a running "
                                 "capture. Disable audio first, then import again")
            self.skipped.append({"id": "audio", "kind": "settings", "reason": "audio is currently enabled"})
        elif not changes:
            report["status"] = "unchanged"
            self.unchanged.setdefault("settings", []).append("audio")
        else:
            report["status"] = "update"
            report["settings"] = merged
            self.updates.setdefault("settings", []).append("audio")
        if ignored:
            self.warnings.append("audio settings: not carried over: " + ", ".join(sorted(ignored)))
        if "device" in changes or "device" in patch:
            self.warnings.append("audio device: LedFx device indices may not match this host's capture devices; "
                                 "verify the device in the Audio view. Capture stays disabled.")
        return report

    # ------------------------------------------------------------------ run

    def run(self) -> dict[str, Any]:
        self.plan_palettes()
        self.plan_groups()
        self.plan_presets()
        self.plan_scenes()
        self.plan_playlists()
        audio = self.plan_audio()
        return {"docs": self.docs, "updates": self.updates, "unchanged": self.unchanged,
                "effect_notes": self.effect_notes, "scene_report": self.scene_report,
                "playlist_report": self.playlist_report, "audio": audio}
