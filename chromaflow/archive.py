"""Portable ChromaFlow archive: configuration and/or media assets in one zip.

Layout (``format: chromaflow-archive``, ``version: 1``)::

    manifest.json        {"format", "version", "created_at", "has_config", "media": [{name, size, sha256}]}
    config.json          optional: the normal ``chromaflow-export`` JSON payload
    media/<asset-name>   one entry per uploaded image/GIF (flat; names follow the media-library rules)

The same container is used by the full export (``GET /api/config/export?media=true``) and by the media
companion of each config backup (``chromaflow-backup-*.media.zip``). Plain JSON exports/backups from
older versions keep working unchanged.

Reading is defensive because an archive may come from another machine: only the three entry shapes above
are accepted, names are validated with the strict media allow-list (no separators, ``..``, absolute paths,
drive letters or links), every entry is read with a hard byte cap regardless of what its header claims
(zip bombs), entry count and total size are limited, and nothing is ever extracted by path: assets are
validated in memory and only then written through the media library's atomic writer.
"""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, BinaryIO

from . import media as media_lib
from .media import MediaError, MediaLibrary
from .models import ValidationError

ARCHIVE_FORMAT = "chromaflow-archive"
ARCHIVE_VERSION = 1
MAX_CONFIG_BYTES = 32 * 1024 * 1024
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_MEMBERS = media_lib.MAX_ASSETS + 8  # assets + manifest + config + folder entry
# Uncompressed budget of a whole archive; images are already compressed so this also bounds the upload.
MAX_ARCHIVE_BYTES = media_lib.MAX_TOTAL_BYTES + MAX_CONFIG_BYTES + MAX_MANIFEST_BYTES
MEDIA_PREFIX = "media/"
MEDIA_SUFFIX = ".media.zip"


@dataclass
class Archive:
    manifest: dict[str, Any]
    config: dict[str, Any] | None = None
    media: dict[str, bytes] = field(default_factory=dict)


# --------------------------------------------------------------------------- writing


def write_archive(dest: BinaryIO, *, library: MediaLibrary | None,
                  config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write an archive to ``dest`` (seekable binary file) and return its manifest."""
    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, path, _size in (library.files() if library is not None else []):
            try:
                data = path.read_bytes()
            except OSError:
                continue  # vanished while exporting
            if len(data) > media_lib.MAX_UPLOAD_BYTES:
                continue  # cannot have been uploaded; never export something import would reject
            entries.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            zf.writestr(MEDIA_PREFIX + name, data, compress_type=zipfile.ZIP_STORED)  # already compressed
        manifest = {
            "format": ARCHIVE_FORMAT,
            "version": ARCHIVE_VERSION,
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "has_config": config is not None,
            "media": entries,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        if config is not None:
            zf.writestr("config.json", json.dumps(config, indent=2))
    return manifest


# --------------------------------------------------------------------------- reading


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    """Read one entry, never trusting its declared size."""
    if info.file_size > limit:
        raise ValidationError(f"archive entry {info.filename!r} is too large (limit {limit} bytes)")
    with zf.open(info) as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ValidationError(f"archive entry {info.filename!r} is larger than it declares (limit {limit} bytes)")
    return data


def _check_info(info: zipfile.ZipInfo) -> None:
    if info.flag_bits & 0x1:
        raise ValidationError(f"archive entry {info.filename!r} is encrypted")
    mode = info.external_attr >> 16
    if mode and stat.S_ISLNK(mode):
        raise ValidationError(f"archive entry {info.filename!r} is a symbolic link")


def read_archive(fh: BinaryIO) -> Archive:
    """Parse and verify an archive. Raises :class:`ValidationError` for anything unsafe or malformed."""
    try:
        return _read_archive(fh)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, OSError) as exc:
        raise ValidationError(f"archive is corrupt or uses an unsupported zip feature ({exc})") from exc


def _read_archive(fh: BinaryIO) -> Archive:
    try:
        zf = zipfile.ZipFile(fh)
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise ValidationError("not a valid ChromaFlow archive (unreadable zip file)") from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_MEMBERS:
            raise ValidationError(f"archive has too many entries ({len(infos)}; limit {MAX_MEMBERS})")
        if sum(i.file_size for i in infos) > MAX_ARCHIVE_BYTES:
            raise ValidationError("archive is too large when unpacked")
        seen: set[str] = set()
        manifest_info = config_info = None
        assets: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            name = info.filename
            _check_info(info)
            if name.endswith("/"):
                if name != MEDIA_PREFIX:
                    raise ValidationError(f"archive contains an unexpected folder {name!r}")
                continue
            key = name.lower()
            if key in seen:
                raise ValidationError(f"archive contains {name!r} twice")
            seen.add(key)
            if name == "manifest.json":
                manifest_info = info
            elif name == "config.json":
                config_info = info
            elif name.startswith(MEDIA_PREFIX):
                asset = name[len(MEDIA_PREFIX):]
                if not media_lib.valid_name(asset) or "/" in asset or "\\" in asset:
                    raise ValidationError(f"archive contains an invalid media name {name!r}")
                assets[asset] = info
            else:
                raise ValidationError(f"archive contains an unexpected entry {name!r}")
        if manifest_info is None:
            raise ValidationError("not a ChromaFlow archive (manifest.json is missing)")
        try:
            manifest = json.loads(_read_member(zf, manifest_info, MAX_MANIFEST_BYTES))
        except ValueError as exc:
            raise ValidationError("archive manifest.json is not valid JSON") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != ARCHIVE_FORMAT:
            raise ValidationError("not a ChromaFlow archive (manifest format must be 'chromaflow-archive')")
        if manifest.get("version") != ARCHIVE_VERSION:
            raise ValidationError(f"unsupported archive version {manifest.get('version')!r}")
        listed = manifest.get("media")
        if not isinstance(listed, list) or not all(isinstance(m, dict) and isinstance(m.get("name"), str) for m in listed):
            raise ValidationError("archive manifest media list is malformed")
        if {m["name"] for m in listed} != set(assets) or len(listed) != len(assets):
            raise ValidationError("archive media entries do not match its manifest")
        config = None
        if config_info is not None:
            try:
                config = json.loads(_read_member(zf, config_info, MAX_CONFIG_BYTES))
            except ValueError as exc:
                raise ValidationError("archive config.json is not valid JSON") from exc
            if not isinstance(config, dict):
                raise ValidationError("archive config.json must be an object")
        elif manifest.get("has_config"):
            raise ValidationError("archive manifest promises config.json but it is missing")
        data: dict[str, bytes] = {}
        total = 0
        for m in listed:
            name = m["name"]
            blob = _read_member(zf, assets[name], media_lib.MAX_UPLOAD_BYTES)
            total += len(blob)
            if total > media_lib.MAX_TOTAL_BYTES:
                raise ValidationError("archive media exceeds the media library size limit")
            if m.get("size") != len(blob) or m.get("sha256") != hashlib.sha256(blob).hexdigest():
                raise ValidationError(f"archive media {name!r} is corrupt (checksum mismatch)")
            data[name] = blob
    return Archive(manifest=manifest, config=config, media=data)


# --------------------------------------------------------------------------- applying media


def plan_media(library: MediaLibrary, assets: dict[str, bytes]) -> dict[str, Any]:
    """Validate every asset and the resulting library size. Writes nothing; raises on the first problem."""
    existing = {n: size for n, _, size in library.files()}
    lower = {n.lower(): n for n in existing}
    entries: list[dict[str, Any]] = []
    final = dict(existing)
    for name, blob in sorted(assets.items()):
        try:
            library.check_import(name, blob)
        except MediaError as exc:
            raise ValidationError(f"media asset rejected: {exc}") from exc
        clash = lower.get(name.lower())
        if clash is not None and clash != name:
            raise ValidationError(
                f"media asset {name!r} collides with the existing asset {clash!r} (names differ only by case)")
        final[name] = len(blob)
        entries.append({"name": name, "size": len(blob), "exists": name in existing})
    if len(final) > media_lib.MAX_ASSETS:
        raise ValidationError(f"media library would exceed {media_lib.MAX_ASSETS} assets")
    if sum(final.values()) > media_lib.MAX_TOTAL_BYTES:
        raise ValidationError("media library would exceed its total size limit")
    return {"assets": entries, "count": len(entries), "bytes": sum(e["size"] for e in entries)}


def apply_media(library: MediaLibrary, assets: dict[str, bytes]) -> dict[str, Any]:
    """Write validated assets (additive: existing assets that are not in the archive are kept)."""
    report: dict[str, Any] = {"new": [], "replaced": [], "unchanged": [], "failed": []}
    for name, blob in sorted(assets.items()):
        try:
            report[library.import_asset(name, blob)].append(name)
        except MediaError as exc:
            report["failed"].append({"name": name, "reason": str(exc)})
    return report


def archive_info(path) -> dict[str, Any] | None:
    """Cheap summary ``{"assets": n, "bytes": b}`` of a media archive on disk, or ``None`` if unreadable."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [i for i in zf.infolist() if i.filename.startswith(MEDIA_PREFIX) and not i.filename.endswith("/")]
            return {"assets": len(infos), "bytes": sum(i.file_size for i in infos)}
    except (zipfile.BadZipFile, OSError):
        return None


def referenced_assets(entities: dict[str, dict[str, Any]]) -> set[str]:
    """Uploaded-asset names used by ``image`` layers of the given effects (built-ins excluded)."""
    out: set[str] = set()
    for eff in entities.values():
        for layer in eff.get("layers", []) or []:
            if layer.get("type") == "image":
                asset = (layer.get("params") or {}).get("asset")
                if isinstance(asset, str) and asset and not media_lib.is_builtin(asset):
                    out.add(asset)
    return out
