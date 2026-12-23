"""Media-aware export / backup / restore: zip archive format, safe reading, limits, backward compatibility."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import zipfile

import pytest
from fastapi.testclient import TestClient

from chromaflow import archive, media
from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.models import ValidationError
from chromaflow.storage import Store

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

needs_pillow = pytest.mark.skipif(Image is None, reason="Pillow not installed")


def png(color=(255, 0, 0), size=(2, 2)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def gif():
    frames = [Image.new("RGB", (2, 2), c).convert("P", palette=Image.Palette.ADAPTIVE) for c in ((255, 0, 0), (0, 0, 255))]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=[100, 100], loop=0)
    return buf.getvalue()


def make_zip(entries, manifest=None, *, with_manifest=True, symlink=None):
    """Hand-built archive: ``entries`` maps member name -> bytes."""
    buf = io.BytesIO()
    media_items = {n[len("media/"):]: b for n, b in entries.items() if n.startswith("media/") and not n.endswith("/")}
    man = manifest or {"format": "chromaflow-archive", "version": 1, "has_config": "config.json" in entries,
                       "media": [{"name": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                                 for n, b in media_items.items()]}
    with zipfile.ZipFile(buf, "w") as zf:
        for name, blob in entries.items():
            zf.writestr(name, blob)
        if with_manifest:
            zf.writestr("manifest.json", json.dumps(man))
        if symlink:
            zi = zipfile.ZipInfo(symlink)
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(zi, "/etc/passwd")
    buf.seek(0)
    return buf


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "data" / "chromaflow.db")
    yield s
    s.close()


def image_effect(store, asset):
    store.put("effects", {"id": "img", "name": "img", "layers": [{"type": "image", "params": {"asset": asset}}]})


# --------------------------------------------------------------------------- reader safety


@pytest.mark.parametrize("name", [
    "media/../evil.png", "../evil.png", "/abs/evil.png", "media/sub/x.png", "media\\x.png", "media/.hidden.png",
    "media/x.exe", "other.txt", "media/C:evil.png", "media/ x.png",
])
def test_reader_rejects_unsafe_or_unexpected_entries(name):
    with pytest.raises(ValidationError):
        archive.read_archive(make_zip({name: b"data"}))


def test_reader_rejects_malformed_archives():
    with pytest.raises(ValidationError, match="unreadable"):
        archive.read_archive(io.BytesIO(b"not a zip"))
    with pytest.raises(ValidationError, match="manifest.json is missing"):
        archive.read_archive(make_zip({}, with_manifest=False))
    with pytest.raises(ValidationError, match="format"):
        archive.read_archive(make_zip({}, {"format": "other", "version": 1, "media": []}))
    with pytest.raises(ValidationError, match="version"):
        archive.read_archive(make_zip({}, {"format": "chromaflow-archive", "version": 9, "media": []}))
    with pytest.raises(ValidationError, match="do not match"):
        archive.read_archive(make_zip({"media/a.png": b"x"}, {"format": "chromaflow-archive", "version": 1, "media": []}))
    with pytest.raises(ValidationError, match="checksum"):
        archive.read_archive(make_zip({"media/a.png": b"x"}, {"format": "chromaflow-archive", "version": 1, "media": [
            {"name": "a.png", "size": 1, "sha256": "0" * 64}]}))
    with pytest.raises(ValidationError, match="promises config.json"):
        archive.read_archive(make_zip({}, {"format": "chromaflow-archive", "version": 1, "has_config": True, "media": []}))
    with pytest.raises(ValidationError, match="symbolic link"):
        archive.read_archive(make_zip({}, symlink="media/link.png"))
    with pytest.raises(ValidationError, match="not valid JSON"):
        archive.read_archive(make_zip({"config.json": b"{nope"}))
    with pytest.raises(ValidationError, match="must be an object"):
        archive.read_archive(make_zip({"config.json": b"[1]"}))


def test_reader_rejects_duplicate_and_case_colliding_names():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("media/a.png", b"1")
        zf.writestr("media/A.png", b"2")
        zf.writestr("manifest.json", "{}")
    buf.seek(0)
    with pytest.raises(ValidationError, match="twice"):
        archive.read_archive(buf)


def test_reader_enforces_size_and_count_limits(monkeypatch):
    monkeypatch.setattr(media, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(ValidationError, match="too large"):
        archive.read_archive(make_zip({"media/a.png": b"x" * 11}))
    monkeypatch.setattr(archive, "MAX_MEMBERS", 3)
    with pytest.raises(ValidationError, match="too many entries"):
        archive.read_archive(make_zip({f"media/{i}.png": b"x" for i in range(3)}))
    monkeypatch.setattr(archive, "MAX_MEMBERS", 100)
    monkeypatch.setattr(media, "MAX_TOTAL_BYTES", 5)
    monkeypatch.setattr(archive, "MAX_ARCHIVE_BYTES", 5 + archive.MAX_CONFIG_BYTES)
    with pytest.raises(ValidationError, match="size limit"):
        archive.read_archive(make_zip({"media/a.png": b"xxx", "media/b.png": b"xxx"}))


def test_reader_never_reads_more_than_the_limit_and_survives_forged_headers(monkeypatch):
    buf = make_zip({"media/a.png": b"x" * 50})
    with zipfile.ZipFile(buf) as zf:
        info = zf.getinfo("media/a.png")
        with pytest.raises(ValidationError, match="too large"):
            archive._read_member(zf, info, 20)  # declared size above the cap
        assert len(archive._read_member(zf, info, 50)) == 50
        info.file_size = 5  # forged header: zipfile truncates and fails the CRC instead of over-reading
        with pytest.raises(zipfile.BadZipFile):
            archive._read_member(zf, info, 20)
    # ... and read_archive reports that as a normal validation error
    forged = make_zip({"media/a.png": b"x" * 50}).getvalue().replace(b"x" * 50, b"y" * 50)  # CRC no longer matches
    with pytest.raises(ValidationError, match="corrupt"):
        archive.read_archive(io.BytesIO(forged))


# --------------------------------------------------------------------------- round trips


@needs_pillow
def test_archive_export_import_round_trip_moves_media(store, tmp_path):
    lib = store.media_library()
    lib.save("logo.png", png())
    lib.save("anim.gif", gif())
    image_effect(store, "logo.png")
    buf = io.BytesIO()
    manifest = store.export_archive(buf)
    assert sorted(m["name"] for m in manifest["media"]) == ["anim.gif", "logo.png"]
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
        assert set(zf.namelist()) == {"manifest.json", "config.json", "media/anim.gif", "media/logo.png"}
        cfg = json.loads(zf.read("config.json"))
        assert cfg["format"] == "chromaflow-export" and "img" in cfg["entities"]["effects"]
    # a second installation
    other = Store(tmp_path / "other" / "chromaflow.db")
    try:
        arch = archive.read_archive(io.BytesIO(buf.getvalue()))
        dry = other.import_archive(arch, dry_run=True)
        assert dry["dry_run"] and dry["media"]["count"] == 2 and not other.media_library().names()
        assert other.get_settings() is not None and "img" not in other.view()["effects"]
        report = other.import_archive(arch, dry_run=False)
        assert report["applied"] and sorted(report["media"]["new"]) == ["anim.gif", "logo.png"]
        assert other.media_library().names() == ["anim.gif", "logo.png"]
        assert (other.db_path.parent / "media" / "logo.png").read_bytes() == png()
        assert "img" in other.view()["effects"] and report["missing_media"] == []
        again = other.import_archive(arch, dry_run=False)
        assert sorted(again["media"]["unchanged"]) == ["anim.gif", "logo.png"]
    finally:
        other.close()


@needs_pillow
def test_archive_rejects_bad_images_and_changes_nothing(store, tmp_path):
    other = Store(tmp_path / "other" / "chromaflow.db")
    try:
        image_effect(store, "logo.png")
        store.media_library().save("logo.png", png())
        cfg = store.export_config()
        arch = archive.read_archive(make_zip({"config.json": json.dumps(cfg).encode(),
                                              "media/logo.png": b"this is not a png"}))
        with pytest.raises(ValidationError, match="media asset rejected"):
            other.import_archive(arch, dry_run=False)
        assert "img" not in other.view()["effects"] and other.media_library().names() == []
        wrong = archive.read_archive(make_zip({"media/logo.gif": png()}))  # PNG data under a .gif name
        with pytest.raises(ValidationError, match="extension says GIF"):
            other.import_archive(wrong, dry_run=False)
    finally:
        other.close()


def test_archive_import_respects_library_limits(store, monkeypatch):
    monkeypatch.setattr(media, "MAX_ASSETS", 2)
    monkeypatch.setattr(media, "pillow_available", lambda: False)
    magic = b"\x89PNG\r\n\x1a\n" + b"0" * 20
    arch = archive.read_archive(make_zip({f"media/{n}.png": magic for n in "abc"}))
    with pytest.raises(ValidationError, match="exceed 2 assets"):
        store.import_archive(arch, dry_run=False)
    assert store.media_library().names() == []
    monkeypatch.setattr(media, "MAX_ASSETS", 128)
    monkeypatch.setattr(media, "MAX_TOTAL_BYTES", 30)
    with pytest.raises(ValidationError, match="total size limit"):
        store.import_archive(arch, dry_run=False)


def test_archive_import_without_pillow_checks_magic_bytes(store, monkeypatch):
    monkeypatch.setattr(media, "pillow_available", lambda: False)
    ok = archive.read_archive(make_zip({"media/a.png": b"\x89PNG\r\n\x1a\nrest"}))
    assert store.import_archive(ok, dry_run=False)["media"]["new"] == ["a.png"]
    bad = archive.read_archive(make_zip({"media/b.png": b"GIF89a-not-a-png"}))
    with pytest.raises(ValidationError, match="extension says PNG"):
        store.import_archive(bad, dry_run=False)


@needs_pillow
def test_media_never_overwrites_a_symlink_or_case_variant(store):
    lib = store.media_library()
    lib.save("a.png", png())
    with pytest.raises(ValidationError, match="differ only by case"):
        archive.plan_media(lib, {"A.png": png()})
    outside = store.db_path.parent / "outside.png"
    outside.write_bytes(b"secret")
    (lib.directory / "link.png").symlink_to(outside)
    report = archive.apply_media(lib, {"link.png": png((0, 255, 0))})
    assert report["failed"] and outside.read_bytes() == b"secret"


# --------------------------------------------------------------------------- backup / restore


@needs_pillow
def test_backup_has_a_media_companion_and_restore_brings_assets_back(store):
    lib = store.media_library()
    lib.save("logo.png", png())
    image_effect(store, "logo.png")
    name = store.backup()
    zpath = store.backup_dir() / (name[:-3] + ".media.zip")
    assert zpath.is_file()
    info = store.list_backups()[0]
    assert info["name"] == name and info["media"]["assets"] == 1
    # lose the file and the effect, then restore
    (lib.directory / "logo.png").unlink()
    store.delete("effects", "img")
    result = store.restore(name)
    assert result["media"]["new"] == ["logo.png"] and "img" in store.view()["effects"]
    assert (lib.directory / "logo.png").read_bytes() == png()
    # a corrupt companion does not block the configuration restore
    zpath.write_bytes(b"corrupt")
    (lib.directory / "logo.png").unlink()
    result = store.restore(name)
    assert "not restored" in result["media"]["error"] and "img" in store.view()["effects"]


def test_backup_without_media_has_no_companion_and_old_backups_restore(store, tmp_path):
    name = store.backup()
    assert not list(store.backup_dir().glob("*.media.zip"))
    assert store.list_backups()[0]["media"] is None
    result = store.restore(name)
    assert result["media"] is None and result["restored"] == name


# --------------------------------------------------------------------------- plain JSON compatibility


def test_json_import_still_works_and_warns_about_missing_media(store, tmp_path):
    image_effect(store, "logo.png")
    store.media_library().directory.mkdir(parents=True, exist_ok=True)
    export = store.export_config()
    assert export["format"] == "chromaflow-export" and export["version"] == 1  # unchanged
    other = Store(tmp_path / "other" / "chromaflow.db")
    try:
        report = other.import_config(export, dry_run=True)
        assert report["missing_media"] == ["logo.png"]
        assert any("logo.png" in w for w in report["warnings"])
        assert other.import_config(export, dry_run=False)["applied"]
        builtin = {**export, "entities": {**export["entities"], "effects": {"img": {
            "id": "img", "name": "img", "layers": [{"type": "image", "params": {"asset": "builtin:color-bars"}}]}}}}
        assert other.import_config(builtin, dry_run=True)["missing_media"] == []
    finally:
        other.close()


# --------------------------------------------------------------------------- API


@needs_pillow
def test_api_export_zip_import_archive_backup_restore(store, tmp_path):
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        assert c.put("/api/media/logo.png", content=png(), headers={"content-type": "image/png"}).status_code == 200
        image_effect(store, "logo.png")
        # JSON export is unchanged
        assert c.get("/api/config/export").json()["format"] == "chromaflow-export"
        r = c.get("/api/config/export", params={"media": "true"})
        assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
        assert "attachment" in r.headers["content-disposition"]
        blob = r.content
        # dry run does not touch anything
        r = c.post("/api/config/import-archive?dry_run=true", content=blob)
        assert r.status_code == 200 and r.json()["media"]["count"] == 1 and r.json()["applied"] is False
        assert c.post("/api/config/import-archive?dry_run=false", content=blob).status_code == 400  # needs confirm
        (store.media_library().directory / "logo.png").unlink()
        r = c.post("/api/config/import-archive?dry_run=false&confirm=true", content=blob)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["applied"] and body["media"]["new"] == ["logo.png"]
        assert c.get("/api/media/logo.png/meta").status_code == 200
        assert c.post("/api/config/import-archive", content=b"garbage").status_code == 400
        evil = make_zip({"media/../x.png": b"1"}).getvalue()
        assert c.post("/api/config/import-archive?dry_run=false&confirm=true", content=evil).status_code == 400
        # backup + restore through the API
        b = c.post("/api/config/backup").json()
        assert b["backups"][0]["media"]["assets"] == 1
        c.delete("/api/media/logo.png")
        r = c.post("/api/config/restore", json={"name": b["name"]})
        assert r.status_code == 200 and r.json()["media"]["new"] == ["logo.png"]
        assert c.get("/api/media/logo.png/meta").status_code == 200


def test_api_rejects_an_oversized_archive(store, monkeypatch):
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    monkeypatch.setattr(archive, "MAX_ARCHIVE_BYTES", 100)
    with TestClient(app) as c:
        r = c.post("/api/config/import-archive", content=b"x" * 500)
        assert r.status_code == 400 and "too large" in r.json()["detail"]


@needs_pillow
def test_cli_export_zip_bundles_media(tmp_path, capsys):
    from chromaflow.__main__ import main as cli_main

    data = tmp_path / "cli"
    s = Store(data / "chromaflow.db")
    s.media_library().save("logo.png", png())
    s.close()
    out = tmp_path / "out.zip"
    assert cli_main(["export", str(out), "--data-dir", str(data)]) == 0
    arch = archive.read_archive(open(out, "rb"))
    assert list(arch.media) == ["logo.png"] and arch.config["format"] == "chromaflow-export"
    plain = tmp_path / "out.json"
    assert cli_main(["export", str(plain), "--data-dir", str(data)]) == 0
    assert json.loads(plain.read_text())["format"] == "chromaflow-export"
