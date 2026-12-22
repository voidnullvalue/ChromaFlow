"""Media subsystem (asset storage + API), the ``image`` generator and the ``game_of_life`` simulation."""

from __future__ import annotations

import io
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chromaflow import effects as fx
from chromaflow import effects_media, media, simulation
from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.storage import Store

try:
    from PIL import Image
except ImportError:  # pragma: no cover - Pillow is optional
    Image = None

needs_pillow = pytest.mark.skipif(Image is None, reason="Pillow not installed")

RED, GREEN, BLUE, WHITE, BLACK = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


# --------------------------------------------------------------------------- helpers


def png_bytes(rows, fmt="PNG", mode="RGB", **save):
    """Image bytes from rows of colour tuples (row 0 is the top)."""
    h, w = len(rows), len(rows[0])
    im = Image.new(mode, (w, h))
    for y, row in enumerate(rows):
        for x, c in enumerate(row):
            im.putpixel((x, y), c)
    buf = io.BytesIO()
    im.save(buf, fmt, **save)
    return buf.getvalue()


def gif_bytes(colors, durations_ms):
    frames = [Image.new("RGB", (2, 2), c).convert("P", palette=Image.Palette.ADAPTIVE) for c in colors]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=durations_ms, loop=0,
                   disposal=1)
    return buf.getvalue()


@pytest.fixture
def lib(tmp_path):
    media.DECODE_CACHE.clear()
    return media.MediaLibrary(tmp_path / "media")


def layer_effect(**params):
    return {"loop_duration": 10.0, "layers": [{"type": "image", "params": params}]}


def plane_points(plane="xy", n=8, fixed=0.5):
    """n x n points on a plane, as an (N,3) array; returned with the (u, v) grid used (v up)."""
    u, v = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    u, v = u.ravel(), v.ravel()
    cols = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (2, 1, 0), "auto": (0, 1, 2)}[plane]
    pts = np.full((n * n, 3), fixed)
    pts[:, cols[0]], pts[:, cols[1]] = u, v
    return pts, u, v


def render(library, effect, coords, t=0.0):
    return fx.render_effect(effect, coords, t, media=library)


def srgb8(rgb):
    return fx.linear_to_u8(np.asarray(rgb, dtype=float))


def put(library, name, rows, **kw):
    return library.save(name, png_bytes(rows, **kw))


# --------------------------------------------------------------------------- names


@pytest.mark.parametrize("name", ["a.png", "My Photo_1.jpeg", "x-y.z.GIF", "wall.webp", "A" * 60 + ".png"])
def test_valid_names(name):
    assert media.valid_name(name)


@pytest.mark.parametrize("name", [
    "", ".png", "a", "a.bmp", "a.svg", "../a.png", "a/b.png", "a\\b.png", ".hidden.png", "a..png.png",
    "a.png/", " a.png", "a.png ", "a\x00.png", "é.png", "x" * 70 + ".png", "builtin:neon-sign", "a.png.exe",
    "CON.png\n", None, 7, "-a.png", "a .png"])
def test_invalid_names(name):
    assert not media.valid_name(name)


def test_sanitize_name():
    assert media.sanitize_name("My Photo (1).PNG") == "My Photo _1.png"
    assert media.sanitize_name("../../etc/passwd.png") == "passwd.png"
    assert media.sanitize_name("C:\\Users\\me\\cat.jpg") == "cat.jpg"
    assert media.sanitize_name("ünïcode.gif") == "unicode.gif"
    assert media.sanitize_name(".hidden.webp") == "hidden.webp"
    assert media.sanitize_name("noext") == "" and media.sanitize_name("x.bmp") == "" and media.sanitize_name("") == ""
    assert media.sanitize_name("a" * 200 + ".png") and media.valid_name(media.sanitize_name("a" * 200 + ".png"))
    for raw in ("a b  c.png", "x..y.png", "-_-.png", "%2e%2e.png"):
        out = media.sanitize_name(raw)
        assert out == "" or media.valid_name(out)


# --------------------------------------------------------------------------- storage


@needs_pillow
def test_save_list_meta_delete_roundtrip(lib):
    meta = put(lib, "logo.png", [[RED, BLUE], [GREEN, WHITE]])
    assert meta["name"] == "logo.png" and meta["kind"] == "image" and meta["format"] == "PNG"
    assert (meta["width"], meta["height"], meta["frames"]) == (2, 2, 1)
    assert meta["size"] > 0 and meta["mtime"] > 0 and meta["builtin"] is False and meta["error"] is None
    assert not [p for p in os.listdir(lib.directory) if p.startswith(".")]  # temp file is gone
    names = [m["name"] for m in lib.list_assets()]
    assert "logo.png" in names and all(n.startswith("builtin:") for n in names if n != "logo.png")
    assert lib.list_assets(include_builtin=False)[0]["name"] == "logo.png"
    assert lib.meta("logo.png")["width"] == 2
    lib.delete("logo.png")
    assert lib.list_assets(include_builtin=False) == []
    with pytest.raises(media.MediaError) as exc:
        lib.delete("logo.png")
    assert exc.value.status == 404


@needs_pillow
def test_replace_updates_metadata_and_decoded_cache(lib):
    put(lib, "a.png", [[RED]])
    assert lib.load("a.png")[0].frames[0, 0, 0, :3].tolist() == list(RED)
    put(lib, "a.png", [[BLUE, BLUE]])
    dec = lib.load("a.png")[0]
    assert dec.frames[0, 0, 0, :3].tolist() == list(BLUE) and dec.width == 2
    assert lib.meta("a.png")["width"] == 2


@needs_pillow
def test_animated_meta(lib):
    meta = lib.save("blink.gif", gif_bytes([RED, GREEN, BLUE], [100, 200, 300]))
    assert meta["kind"] == "animation" and meta["frames"] == 3
    assert meta["duration"] == pytest.approx(0.6)
    dec = lib.load("blink.gif")[0]
    assert dec.count == 3 and dec.duration == pytest.approx(0.6)


@needs_pillow
def test_rejects_bad_uploads(lib):
    good = png_bytes([[RED]])
    cases = [
        ("a.png", b"", 400),  # empty
        ("a.png", b"not an image at all", 415),
        ("a.png", png_bytes([[RED, BLUE]] * 20)[:60], 400),  # truncated
        ("a.jpg", good, 415),  # extension says JPEG
        ("a.gif", good, 415),
        ("../a.png", good, 400),
        ("a.bmp", good, 400),
        ("a.png", png_bytes([[RED]], fmt="BMP"), 415),  # right extension, wrong content
        ("a.png", b"<svg xmlns='http://www.w3.org/2000/svg'/>", 415),
    ]
    for name, data, status in cases:
        with pytest.raises(media.MediaError) as exc:
            lib.save(name, data)
        assert 400 <= exc.value.status < 500, (name, exc.value)
        if status:
            assert exc.value.status == status, (name, exc.value)
    assert lib.list_assets(include_builtin=False) == []
    with pytest.raises(media.MediaError) as exc:
        lib.save("a.png", good, content_type="text/html")
    assert exc.value.status == 415
    with pytest.raises(media.MediaError) as exc:
        lib.save("a.png", good, content_type="image/jpeg")
    assert exc.value.status == 415
    assert lib.save("a.png", good, content_type="image/png; charset=binary")["name"] == "a.png"
    assert lib.save("b.png", good, content_type="application/octet-stream")["name"] == "b.png"


@needs_pillow
def test_size_pixel_frame_and_count_limits(lib, monkeypatch):
    good = png_bytes([[RED] * 8] * 8)
    monkeypatch.setattr(media, "MAX_UPLOAD_BYTES", len(good) - 1)
    with pytest.raises(media.MediaError) as exc:
        lib.save("a.png", good)
    assert exc.value.status == 413
    monkeypatch.setattr(media, "MAX_UPLOAD_BYTES", 10 * len(good))
    monkeypatch.setattr(media, "MAX_PIXELS", 63)
    with pytest.raises(media.MediaError) as exc:
        lib.save("a.png", good)
    assert exc.value.status == 413
    monkeypatch.setattr(media, "MAX_PIXELS", 10_000)
    monkeypatch.setattr(media, "MAX_FRAMES", 2)
    with pytest.raises(media.MediaError) as exc:
        lib.save("a.gif", gif_bytes([RED, GREEN, BLUE], [100] * 3))
    assert exc.value.status == 413
    monkeypatch.setattr(media, "MAX_FRAMES", 300)
    monkeypatch.setattr(media, "MAX_ASSETS", 2)
    lib.save("1.png", good)
    lib.save("2.png", good)
    with pytest.raises(media.MediaError) as exc:
        lib.save("3.png", good)
    assert exc.value.status == 413
    lib.save("2.png", good)  # replacing an existing asset is still allowed when full
    monkeypatch.setattr(media, "MAX_TOTAL_BYTES", 2 * len(good))
    with pytest.raises(media.MediaError):
        lib.save("2.png", good + b"\0" * 10)  # (also invalid) never partially stored
    assert sorted(os.listdir(lib.directory)) == ["1.png", "2.png"]


@needs_pillow
def test_large_images_are_downscaled_for_rendering(lib, monkeypatch):
    monkeypatch.setattr(media, "MAX_DECODE_SIDE", 16)
    lib.save("big.png", png_bytes([[RED] * 64] * 32))
    dec = lib.load("big.png")[0]
    assert dec.frames.shape[1:3] == (8, 16) and (dec.width, dec.height) == (64, 32)
    assert lib.meta("big.png")["width"] == 64  # metadata reports the real size


@needs_pillow
def test_path_traversal_and_symlinks_are_refused(lib, tmp_path):
    put(lib, "ok.png", [[RED]])
    secret = tmp_path / "secret.png"
    secret.write_bytes(png_bytes([[BLUE]]))
    os.symlink(secret, lib.directory / "link.png")
    os.mkdir(lib.directory / "dir.png")
    for bad in ["../secret.png", "..%2fsecret.png", "/etc/passwd.png", "a/../../secret.png", "link.png", "dir.png",
                "nope.png", "\x00.png"]:
        with pytest.raises(media.MediaError) as exc:
            lib.path_for(bad)
        assert exc.value.status in (400, 404)
        assert lib.load(bad)[0] is None
        with pytest.raises(media.MediaError):
            lib.delete(bad)
    assert [m["name"] for m in lib.list_assets(include_builtin=False)] == ["ok.png"]  # no link, no dir
    with pytest.raises(media.MediaError):  # a symlink at the target is never written through
        lib.save("link.png", png_bytes([[RED]]))
    assert secret.read_bytes() == png_bytes([[BLUE]])
    assert secret.exists()


@needs_pillow
def test_corrupt_stored_file_is_listed_with_an_error_and_loads_as_none(lib):
    lib.directory.mkdir(parents=True)
    (lib.directory / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\ngarbage")
    entry = lib.list_assets(include_builtin=False)[0]
    assert entry["kind"] == "invalid" and entry["error"] and entry["width"] is None
    dec, problem = lib.load("broken.png")
    assert dec is None and problem
    assert lib.load("broken.png")[1] == problem  # the failure is cached too
    lib.delete("broken.png")


def test_builtin_assets_need_no_pillow_or_files(lib, monkeypatch):
    monkeypatch.setattr(media, "_import_pillow", lambda: None)
    names = [m["name"] for m in lib.list_assets()]
    assert names == list(media.BUILTINS) and not lib.directory.exists()
    for name in names:
        meta = lib.meta(name)
        dec, problem = lib.load(name)
        assert problem is None and meta["builtin"] and meta["width"] == dec.width
        assert dec.frames.dtype == np.uint8 and dec.frames.shape[-1] == 4
        png = media.builtin_png(name)
        assert png.startswith(b"\x89PNG")
    assert lib.meta("builtin:plasma-loop")["kind"] == "animation" and lib.meta("builtin:plasma-loop")["frames"] == 16
    with pytest.raises(media.MediaError):
        lib.delete("builtin:neon-sign")


@needs_pillow
def test_builtin_png_is_a_valid_image():
    for name in media.BUILTINS:
        im = Image.open(io.BytesIO(media.builtin_png(name)))
        d = media.builtin_decoded(name)
        assert im.size == (d.width, d.height) and im.format == "PNG"
        assert np.array_equal(np.asarray(im.convert("RGBA")), d.frames[0])


def test_decode_cache_is_bounded_and_keyed_by_revision():
    cache = media._DecodeCache(max_bytes=1000, max_entries=3)
    arr = lambda n: media.Decoded(np.zeros((1, 1, n, 4), np.uint8), np.zeros(0), n, 1)  # noqa: E731
    for i in range(10):
        cache.put((f"p{i}", 1, 1), arr(40))  # 160 bytes each
    assert cache.stats()["entries"] <= 3 and cache.stats()["bytes"] <= 1000
    cache.put(("big", 1, 1), arr(200))  # 800 bytes evicts older ones but is kept
    assert cache.get(("big", 1, 1)) is not None and cache.stats()["bytes"] <= 1000 + 800
    cache.put(("x", 1, 1), "error text")
    cache.put(("x", 2, 2), arr(4))  # a new revision of the same path replaces the old entry
    assert cache.get(("x", 1, 1)) is None and cache.get(("x", 2, 2)) is not None
    cache.clear()
    assert cache.stats() == {"entries": 0, "bytes": 0}


@needs_pillow
def test_pillow_missing_is_reported_clearly(lib, monkeypatch):
    put(lib, "stored.png", [[RED]])
    lib = media.MediaLibrary(lib.directory)  # a fresh library: nothing about the file is cached yet
    monkeypatch.setattr(media, "_import_pillow", lambda: None)
    media.DECODE_CACHE.clear()
    assert media.pillow_available() is False and media.pillow_version() is None
    st = lib.status()
    assert st["pillow"] is False and "pip install" in st["error"] and "chromaflow[media]" in st["error"]
    with pytest.raises(media.MediaError) as exc:
        lib.save("new.png", b"whatever")
    assert exc.value.status == 503 and "Pillow" in str(exc.value)
    listed = {m["name"]: m for m in lib.list_assets()}
    assert listed["stored.png"]["kind"] == "unknown" and "Pillow" in listed["stored.png"]["error"]
    assert listed["stored.png"]["size"] > 0
    dec, problem = lib.load("stored.png")
    assert dec is None and "Pillow" in problem
    lib.delete("stored.png")  # housekeeping works without Pillow
    # an image layer degrades to the idle pattern (no exception) and a built-in one still renders
    pts, *_ = plane_points()
    idle = render(lib, layer_effect(asset="stored.png"), pts)
    assert np.isfinite(idle).all() and idle.max() < 0.2
    assert render(lib, layer_effect(asset="builtin:color-bars"), pts).max() > 0.5


# --------------------------------------------------------------------------- API


@pytest.fixture
def client(tmp_path):
    store = Store(tmp_path / "t.db")
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    media.DECODE_CACHE.clear()
    with TestClient(app) as c:
        c.app_state = app.state
        c.media_dir = tmp_path / "media"
        yield c
    store.close()


@needs_pillow
def test_api_upload_list_meta_raw_delete(client):
    data = png_bytes([[RED, BLUE], [GREEN, WHITE]])
    r = client.put("/api/media/logo.png", content=data, headers={"content-type": "image/png"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "logo.png" and body["width"] == 2 and body["height"] == 2 and body["used_by"] == []
    assert (client.media_dir / "logo.png").read_bytes() == data

    listing = client.get("/api/media").json()
    assert isinstance(listing, list)
    entry = next(m for m in listing if m["name"] == "logo.png")
    for key in ("name", "kind", "width", "height", "frames", "size", "mtime", "format", "builtin"):
        assert key in entry
    assert [m["name"] for m in listing if m["builtin"]] == list(media.BUILTINS)

    assert client.get("/api/media/logo.png/meta").json()["width"] == 2
    raw = client.get("/api/media/logo.png/raw")
    assert raw.status_code == 200 and raw.content == data and raw.headers["content-type"] == "image/png"
    assert raw.headers["x-content-type-options"] == "nosniff"
    builtin = client.get("/api/media/builtin:neon-sign/raw")
    assert builtin.status_code == 200 and builtin.content.startswith(b"\x89PNG")
    assert client.get("/api/media/builtin:neon-sign/meta").json()["builtin"] is True

    assert client.delete("/api/media/logo.png").json() == {"deleted": "logo.png"}
    assert client.get("/api/media/logo.png/meta").status_code == 404
    assert client.get("/api/media/logo.png/raw").status_code == 404
    assert client.delete("/api/media/logo.png").status_code == 404
    assert client.delete("/api/media/builtin:neon-sign").status_code == 400


@needs_pillow
def test_api_upload_errors(client, monkeypatch):
    png = png_bytes([[RED]])
    assert client.put("/api/media/a.png", content=b"junk").status_code == 415
    assert client.put("/api/media/a.gif", content=png).status_code == 415
    assert client.put("/api/media/a.png", content=png, headers={"content-type": "text/plain"}).status_code == 415
    assert client.put("/api/media/a.png", content=b"").status_code == 400
    assert client.put("/api/media/a.exe", content=png).status_code == 400
    assert client.put("/api/media/.hidden.png", content=png).status_code == 400
    assert client.put("/api/media/..%2Fa.png", content=png).status_code in (400, 404, 405)
    assert client.put("/api/media/a%2Fb.png", content=png).status_code in (400, 404, 405)
    assert client.get("/api/media/..%2f..%2fetc%2fpasswd/raw").status_code in (400, 404)
    assert client.get("/api/media/%2e%2e/meta").status_code in (400, 404)
    monkeypatch.setattr(media, "MAX_UPLOAD_BYTES", len(png) - 1)
    monkeypatch.setattr("chromaflow.api.MAX_UPLOAD_BYTES", len(png) - 1)
    r = client.put("/api/media/a.png", content=png)
    assert r.status_code == 413 and "too large" in r.json()["detail"]
    assert not client.media_dir.exists() or not [p for p in os.listdir(client.media_dir)]


def test_api_pillow_missing_gives_503_but_keeps_listing(client, monkeypatch):
    monkeypatch.setattr(media, "_import_pillow", lambda: None)
    r = client.put("/api/media/a.png", content=b"\x89PNG\r\n\x1a\n")
    assert r.status_code == 503 and "chromaflow[media]" in r.json()["detail"]
    st = client.get("/api/media/status").json()
    assert st["pillow"] is False and st["error"] and st["limits"]["max_upload_bytes"] > 0
    assert client.get("/api/media").status_code == 200
    assert len(st["builtin"]) == len(media.BUILTINS)


@needs_pillow
def test_api_status_reports_pillow_and_usage(client):
    st = client.get("/api/media/status").json()
    assert st["pillow"] is True and st["pillow_version"] and st["usage"] == {"assets": 0, "bytes": 0}
    assert set(st["extensions"]) >= {"png", "jpg", "jpeg", "webp", "gif"}


@needs_pillow
def test_api_media_follows_the_same_auth_rules(tmp_path):
    store = Store(tmp_path / "a.db")
    store.set_settings({"api_token": "s3cret"}) if hasattr(store, "set_settings") else None
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    png = png_bytes([[RED]])
    with TestClient(app, client=("203.0.113.9", 5555)) as remote:
        assert remote.get("/api/media").status_code == 403
        assert remote.put("/api/media/a.png", content=png).status_code == 403
        assert remote.delete("/api/media/a.png").status_code == 403
        assert remote.get("/api/media/builtin:neon-sign/raw").status_code == 403
        if hasattr(store, "set_settings"):
            h = {"X-API-Token": "s3cret"}
            assert remote.get("/api/media", headers=h).status_code == 200
            assert remote.put("/api/media/a.png", content=png, headers=h).status_code == 200
    store.close()


@needs_pillow
def test_api_effect_with_image_layer_previews_and_reports_usage(client):
    png = png_bytes([[RED, RED], [RED, RED]])
    assert client.put("/api/media/red.png", content=png).status_code == 200
    effect = {"id": "fx-img", "name": "Img", "loop_duration": 10.0,
              "layers": [{"type": "image", "params": {"asset": "red.png", "fit": "stretch"}}]}
    r = client.put("/api/effects/fx-img", json=effect)
    assert r.status_code == 200, r.text
    meta = client.get("/api/media/red.png/meta").json()
    assert meta["used_by"] == [{"id": "fx-img", "name": "Img"}]
    listed = next(m for m in client.get("/api/media").json() if m["name"] == "red.png")
    assert listed["used_by"] == meta["used_by"]
    bad = {**effect, "id": "fx-bad", "layers": [{"type": "image", "params": {"asset": "../x.png"}}]}
    r = client.put("/api/effects/fx-bad", json=bad)
    assert r.status_code == 400 and "asset" in r.json()["detail"]
    # deleting a used asset is allowed; the layer falls back to its idle pattern
    assert client.delete("/api/media/red.png").status_code == 200


def test_presets_seeded_in_new_db_include_media_and_life_presets(client):
    effects = {e["id"]: e for e in client.get("/api/effects").json()}
    for pid in MEDIA_PRESETS:
        assert pid in effects, pid


# --------------------------------------------------------------------------- image generator


@needs_pillow
def test_solid_image_fills_every_pixel(lib):
    put(lib, "red.png", [[RED] * 4] * 4)
    for plane in ("xy", "xz", "yz", "auto"):
        pts, *_ = plane_points(plane)
        out = render(lib, layer_effect(asset="red.png", plane=plane), pts)
        assert np.allclose(out, [1, 0, 0], atol=1e-6), plane


@needs_pillow
def test_two_colour_image_maps_left_right_on_each_plane(lib):
    put(lib, "lr.png", [[RED, BLUE]] * 2)  # left red, right blue
    for plane in ("xy", "xz", "yz"):
        pts, u, v = plane_points(plane)
        out = render(lib, layer_effect(asset="lr.png", plane=plane, sampling="nearest"), pts)
        left, right = u < 0.5, u > 0.5
        assert np.allclose(out[left], [1, 0, 0]), plane
        assert np.allclose(out[right], [0, 0, 1]), plane


@needs_pillow
def test_vertical_orientation_top_of_image_is_up_on_every_plane(lib):
    put(lib, "tb.png", [[RED, RED], [BLUE, BLUE]])  # top red, bottom blue
    for plane in ("xy", "xz", "yz"):
        pts, u, v = plane_points(plane)
        out = render(lib, layer_effect(asset="tb.png", plane=plane, sampling="nearest"), pts)
        assert np.allclose(out[v > 0.5], [1, 0, 0]), plane
        assert np.allclose(out[v < 0.5], [0, 0, 1]), plane


@needs_pillow
def test_plane_selection_ignores_the_unused_axis(lib):
    put(lib, "lr.png", [[RED, BLUE]] * 2)
    pts, u, v = plane_points("xy")
    a = render(lib, layer_effect(asset="lr.png", plane="xy"), pts)
    deeper = pts.copy()
    deeper[:, 2] = 0.9
    assert np.array_equal(a, render(lib, layer_effect(asset="lr.png", plane="xy"), deeper))
    # on the xz plane the same coordinates would read x/z instead, so the picture changes
    c = render(lib, layer_effect(asset="lr.png", plane="yz", sampling="nearest"), pts)  # across = z (constant)
    assert np.allclose(c, c[0])


@needs_pillow
def test_gradient_image_is_monotonic_and_smooth(lib):
    row = [(int(v), int(v), int(v)) for v in np.linspace(0, 255, 16)]
    put(lib, "ramp.png", [row, row])
    pts, u, v = plane_points("xy", n=16)
    out = render(lib, layer_effect(asset="ramp.png"), pts)
    grid = out[:, 0].reshape(16, 16)
    assert np.allclose(grid, grid[0])  # rows identical
    assert np.all(np.diff(grid[0]) > 0) and grid[0, 0] < 0.05 and grid[0, -1] > 0.9
    nearest = render(lib, layer_effect(asset="ramp.png", sampling="nearest"), pts)[:, 0].reshape(16, 16)
    assert len(np.unique(nearest[0])) == 16  # one distinct value per source column
    # bilinear interpolates between pixel centres in linear light: halfway between two columns
    mid = render(lib, layer_effect(asset="ramp.png"), np.array([[0.5, 0.5, 0.5]]))[0, 0]
    lo, hi = fx.srgb_to_linear(row[7][0] / 255), fx.srgb_to_linear(row[8][0] / 255)
    assert mid == pytest.approx((lo + hi) / 2, abs=1e-6)


@needs_pillow
def test_flips_and_rotation(lib):
    # distinct colour in each quadrant: TL red, TR green, BL blue, BR white
    put(lib, "q.png", [[RED, GREEN], [BLUE, WHITE]])
    probe = np.array([[0.25, 0.75, 0.5], [0.75, 0.75, 0.5], [0.25, 0.25, 0.5], [0.75, 0.25, 0.5]])  # TL TR BL BR

    def quad(**kw):
        out = render(lib, layer_effect(asset="q.png", plane="xy", sampling="nearest", **kw), probe)
        names = {RED: "R", GREEN: "G", BLUE: "B", WHITE: "W"}
        return "".join(names[tuple(int(x) for x in srgb8(c))] for c in out)

    assert quad() == "RGBW"
    assert quad(flip_h=True) == "GRWB"
    assert quad(flip_v=True) == "BWRG"
    assert quad(flip_h=True, flip_v=True) == "WBGR"
    assert quad(rotation="90") == "BRWG"  # clockwise: TL <- BL
    assert quad(rotation="180") == "WBGR"
    assert quad(rotation="270") == "GWRB"
    assert quad(rotation="90", flip_h=True) == "RBGW"


@needs_pillow
def test_fit_modes_with_a_wide_image(lib):
    put(lib, "wide.png", [[RED, RED, BLUE, BLUE]] * 1)  # 4:1
    pts, u, v = plane_points("xy", n=20)
    bg = "#102030"
    base = dict(asset="wide.png", sampling="nearest", background=bg, aspect=1.0)
    bgc = fx.hex_to_linear(bg)

    stretch = render(lib, layer_effect(fit="stretch", **base), pts)
    assert not np.any(np.all(np.isclose(stretch, bgc), axis=1))

    fit = render(lib, layer_effect(fit="fit", **base), pts)  # image 1 wide x 0.25 tall, centred
    is_bg = np.all(np.isclose(fit, bgc), axis=1)
    assert np.all(is_bg[(v < 0.3) | (v > 0.7)]) and not np.any(is_bg[(v > 0.4) & (v < 0.6)])
    inside = (v > 0.4) & (v < 0.6)
    assert np.allclose(fit[inside & (u < 0.45)], [1, 0, 0]) and np.allclose(fit[inside & (u > 0.55)], [0, 0, 1])

    fill = render(lib, layer_effect(fit="fill", **base), pts)  # cover: height fits, width is cropped
    assert not np.any(np.all(np.isclose(fill, bgc), axis=1))
    # the centre quarter-width of a 4:1 image is 1 px of each colour: red | blue seam is at x = 0.5
    assert np.allclose(fill[u < 0.45], [1, 0, 0]) and np.allclose(fill[u > 0.55], [0, 0, 1])

    tile = render(lib, layer_effect(fit="tile", tiles=2, **base), pts)  # each tile is 0.5 wide
    row = tile[(v > 0.45) & (v < 0.55)]
    cols = u[(v > 0.45) & (v < 0.55)]
    seg = lambda lo, hi: row[(cols > lo) & (cols < hi)]  # noqa: E731
    # tiles are centred on the plane: the seam of the middle tile sits at x = 0.5 (red left, blue right)
    assert np.allclose(seg(0.0, 0.2), [0, 0, 1]) and np.allclose(seg(0.3, 0.45), [1, 0, 0])
    assert np.allclose(seg(0.55, 0.7), [0, 0, 1]) and np.allclose(seg(0.8, 1.0), [1, 0, 0])


@needs_pillow
def test_target_aspect_keeps_pixels_square_in_fit_mode(lib):
    put(lib, "sq.png", [[RED] * 2] * 2)
    pts, u, v = plane_points("xy", n=20)
    out = render(lib, layer_effect(asset="sq.png", fit="fit", aspect=2.0, sampling="nearest",
                                   background="#000000"), pts)
    lit = out[:, 0] > 0.5
    # a square picture on a 2:1 target uses the middle half of the width and the full height
    assert lit[(u > 0.3) & (u < 0.7)].all() and not lit[(u < 0.2) | (u > 0.8)].any()


@needs_pillow
def test_zoom_offset_scroll_and_wrap(lib):
    put(lib, "lr.png", [[RED, BLUE]] * 2)
    pts, u, v = plane_points("xy", n=8)
    # zoom 2 magnifies about the centre: the red/blue seam stays at 0.5 but the area shrinks to 2x
    z = render(lib, layer_effect(asset="lr.png", zoom=0.5, sampling="nearest"), pts)  # zoomed OUT: picture smaller
    outside = (u < 0.2) | (u > 0.8)
    assert np.allclose(z[outside], 0.0)
    wrapped = render(lib, layer_effect(asset="lr.png", zoom=0.5, wrap=True, sampling="nearest"), pts)
    assert wrapped[outside].max() > 0.9  # repeats instead of leaving the background
    # scrolling right by half a picture swaps the colours when it wraps
    s0 = render(lib, layer_effect(asset="lr.png", wrap=True, scroll_x=0.5, sampling="nearest"), pts, t=0.0)
    s1 = render(lib, layer_effect(asset="lr.png", wrap=True, scroll_x=0.5, sampling="nearest"), pts, t=1.0)
    assert np.allclose(s0[u < 0.4], [1, 0, 0]) and np.allclose(s1[u < 0.4], [0, 0, 1])
    # offset equals the same displacement
    off = render(lib, layer_effect(asset="lr.png", wrap=True, offset_x=0.5, sampling="nearest"), pts)
    assert np.allclose(off, s1)
    up = render(lib, layer_effect(asset="lr.png", wrap=True, scroll_y=0.25), pts, t=2.0)
    assert np.isfinite(up).all()


@needs_pillow
def test_alpha_background_and_opacity(lib):
    im = Image.new("RGBA", (2, 1))
    im.putpixel((0, 0), (255, 255, 255, 255))
    im.putpixel((1, 0), (255, 255, 255, 0))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    lib.save("half.png", buf.getvalue())
    pts = np.array([[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]])
    out = render(lib, layer_effect(asset="half.png", sampling="nearest", background="#ff0000"), pts)
    assert np.allclose(out[0], [1, 1, 1]) and np.allclose(out[1], [1, 0, 0])  # transparent -> background
    faded = render(lib, layer_effect(asset="half.png", sampling="nearest", background="#000000", opacity=0.5), pts)
    assert np.allclose(faded[0], 0.5) and np.allclose(faded[1], 0.0)


@needs_pillow
def test_colour_adjustments(lib):
    put(lib, "c.png", [[(200, 100, 50)]])
    pt = np.array([[0.5, 0.5, 0.5]])
    base = render(lib, layer_effect(asset="c.png"), pt)[0]
    assert np.allclose(srgb8(base), (200, 100, 50), atol=1)
    assert np.allclose(render(lib, layer_effect(asset="c.png", brightness=0.0), pt), 0.0)
    assert render(lib, layer_effect(asset="c.png", brightness=0.5), pt)[0, 0] < base[0]
    grey = render(lib, layer_effect(asset="c.png", saturation=0.0), pt)[0]
    assert np.allclose(grey, grey[0], atol=1e-6)
    flat = render(lib, layer_effect(asset="c.png", contrast=0.0), pt)[0]
    assert np.allclose(flat, fx.srgb_to_linear(0.5), atol=1e-6)
    tinted = render(lib, layer_effect(asset="c.png", saturation=0.0, tint="#0000ff", tint_strength=1.0), pt)[0]
    assert tinted[2] > tinted[0] and tinted[0] < 1e-6
    # brightness -> palette
    put(lib, "w.png", [[WHITE, BLACK]])
    pal = [{"pos": 0.0, "color": "#ff0000"}, {"pos": 1.0, "color": "#0000ff"}]
    eff = {"loop_duration": 10, "layers": [{"type": "image", "palette": pal, "params": {
        "asset": "w.png", "palette_mode": "palette", "sampling": "nearest"}}]}
    out = render(lib, eff, np.array([[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]]))
    assert np.allclose(out[0], [0, 0, 1]) and np.allclose(out[1], [1, 0, 0])
    # hue -> palette: a pure green pixel takes the palette colour at hue 1/3
    put(lib, "g.png", [[GREEN]])
    eff = {"loop_duration": 10, "layers": [{"type": "image", "palette": pal, "params": {
        "asset": "g.png", "palette_mode": "hue"}}]}
    out = render(lib, eff, pt)[0]
    assert out[1] < 1e-6 and out[0] > 0.1 and out[2] > 0.1


@needs_pillow
def test_palette_param_selects_builtin_and_custom_palettes(lib):
    put(lib, "g.png", [[WHITE]])
    eff = {"loop_duration": 10, "layers": [{"type": "image", "params": {
        "asset": "g.png", "palette_mode": "palette", "palette": "mine"}}]}
    pt = np.array([[0.5, 0.5, 0.5]])
    custom = {"mine": [{"pos": 0.0, "color": "#000000"}, {"pos": 1.0, "color": "#00ff00"}]}
    out = fx.render_effect(eff, pt, 0.0, palettes=custom, media=lib)[0]
    assert np.allclose(out, [0, 1, 0], atol=1e-6)
    builtin = render(lib, {**eff, "layers": [{**eff["layers"][0], "params": {
        **eff["layers"][0]["params"], "palette": "fire"}}]}, pt)[0]
    assert np.allclose(builtin, [1, 1, 1], atol=1e-6)
    fx.validate_effect(eff, custom_palettes=["mine"])
    with pytest.raises(fx.ValidationError):
        fx.validate_effect(eff, custom_palettes=[])


@needs_pillow
def test_gif_frame_timing_loop_and_speed(lib):
    lib.save("blink.gif", gif_bytes([RED, GREEN, BLUE], [100, 200, 300]))
    pt = np.array([[0.5, 0.5, 0.5]])

    def colour(t, **kw):
        out = render(lib, layer_effect(asset="blink.gif", sampling="nearest", **kw), pt, t=t)[0]
        return {RED: "R", GREEN: "G", BLUE: "B"}[tuple(int(x) for x in srgb8(out))]

    assert [colour(t) for t in (0.0, 0.05, 0.11, 0.29, 0.31, 0.59, 0.61, 0.75, 1.0)] == list("RRGGBBRGB")
    assert [colour(t) for t in (0.45, 0.65)] == ["B", "R"]
    assert [colour(t, loop=False) for t in (0.0, 0.2, 0.59, 0.61, 50.0)] == list("RGBBB")
    assert [colour(t, speed=2.0) for t in (0.04, 0.06, 0.16, 0.31)] == list("RGBR")
    assert colour(0.5, speed=0.0) == "R"  # paused
    assert colour(0.3, speed=-1.0) == "B"  # plays backwards: -0.3 % 0.6 = 0.3 -> blue starts at 0.3
    assert colour(600.05) == "R" and colour(600.25) == "G"  # many loops later, still the right frame


@needs_pillow
def test_keyframed_speed_integrates_instead_of_lurching(lib):
    lib.save("blink.gif", gif_bytes([RED, GREEN, BLUE], [100, 100, 100]))
    eff = {"loop_duration": 10.0, "layers": [{"type": "image", "params": {"asset": "blink.gif", "sampling": "nearest"},
           "keyframes": {"speed": [{"t": 0, "value": 1.0, "easing": "linear"},
                                   {"t": 5, "value": 1.0, "easing": "linear"}]}}]}
    fx.validate_effect(eff)
    pt = np.array([[0.5, 0.5, 0.5]])
    plain = layer_effect(asset="blink.gif", sampling="nearest")
    for t in (0.05, 0.15, 0.25, 7.05):
        assert np.array_equal(render(lib, eff, pt, t), render(lib, plain, pt, t))


@needs_pillow
def test_deterministic_and_order_independent(lib):
    lib.save("blink.gif", gif_bytes([RED, GREEN, BLUE], [100, 200, 300]))
    pts, *_ = plane_points("xy", n=10)
    eff = layer_effect(asset="blink.gif", scroll_x=0.2, wrap=True, rotation="90", flip_h=True)
    a = [render(lib, eff, pts, t) for t in (0.0, 0.33, 7.7)]
    b = [render(lib, eff, pts, t) for t in (7.7, 0.33, 0.0)][::-1]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], a[2])
    cp = pts.copy()
    render(lib, eff, pts, 1.0)
    assert np.array_equal(cp, pts)  # inputs untouched


@needs_pillow
def test_missing_or_unreadable_asset_renders_a_deterministic_idle_pattern(lib):
    pts, *_ = plane_points("xy", n=6)
    outs = []
    with pytest.raises(fx.ValidationError):
        fx.validate_effect(layer_effect(asset="builtin:nope"))  # not a built-in, not a valid file name either
    for name in ("", "nope.png"):
        e = layer_effect(asset=name)
        o1, o2 = render(lib, e, pts, 1.5), render(lib, e, pts, 1.5)
        assert np.array_equal(o1, o2) and np.isfinite(o1).all()
        assert 0.0 < o1.max() < 0.2  # dim, visible, not black
        assert not np.array_equal(o1, render(lib, e, pts, 2.5))  # but alive
        outs.append(o1)
    assert np.array_equal(outs[0], outs[1])
    assert np.array_equal(render(None, layer_effect(asset="nope.png"), pts, 1.5), outs[0])  # no library at all
    lib.directory.mkdir(parents=True, exist_ok=True)
    (lib.directory / "bad.png").write_bytes(b"\x89PNG\r\n\x1a\nxxxx")
    assert np.array_equal(render(lib, layer_effect(asset="bad.png"), pts, 1.5), outs[0])
    eff = layer_effect(asset="nope.png", background="#ff0000")
    assert render(lib, eff, pts, 0.0)[:, 0].min() > 0.9  # idle sits on the background colour


def test_image_asset_name_validation():
    fx.validate_params("image", {"asset": "builtin:neon-sign"})
    fx.validate_params("image", {"asset": "My File.png"})
    fx.validate_params("image", {"asset": ""})
    for bad in ("../x.png", "a/b.png", "x.bmp", "builtin:", ".png", "a" * 65, "x.png\n"):
        with pytest.raises(fx.ValidationError):
            fx.validate_params("image", {"asset": bad})
    for key, bad in (("fit", "zoomed"), ("plane", "yx"), ("rotation", "45"), ("zoom", 0.0), ("tiles", 0),
                     ("aspect", 0.0), ("speed", 9), ("opacity", 1.5), ("tint", "red"), ("sampling", "cubic")):
        with pytest.raises(fx.ValidationError):
            fx.validate_params("image", {key: bad})
    with pytest.raises(fx.ValidationError):
        fx.validate_params("image", {"nope": 1})


@needs_pillow
def test_strips_and_single_points_sample_rows_and_columns(lib):
    put(lib, "rows.png", [[RED] * 3, [GREEN] * 3, [BLUE] * 3])
    xs = np.linspace(0, 1, 9)
    strip_x = np.stack([xs, np.full(9, 0.5), np.full(9, 0.5)], axis=1)  # along x at mid height
    out = render(lib, layer_effect(asset="rows.png", sampling="nearest"), strip_x)
    assert np.allclose(out, [0, 1, 0])  # the middle row
    strip_y = np.stack([np.full(9, 0.5), xs, np.full(9, 0.5)], axis=1)  # vertical strip: a column
    col = render(lib, layer_effect(asset="rows.png", sampling="nearest"), strip_y)
    assert np.allclose(col[:2], [0, 0, 1]) and np.allclose(col[-2:], [1, 0, 0])  # bottom blue .. top red
    strip_z = np.stack([np.full(9, 0.5), np.full(9, 0.5), xs], axis=1)  # depth strip: x/z plane
    assert np.isfinite(render(lib, layer_effect(asset="rows.png"), strip_z)).all()
    assert effects_media.plane_axes("auto", strip_x) == (0, 1)
    assert effects_media.plane_axes("auto", strip_y) == (0, 1)
    assert effects_media.plane_axes("auto", strip_z) == (0, 2)
    floor, *_ = plane_points("xz")
    assert effects_media.plane_axes("auto", floor) == (0, 2)
    side, *_ = plane_points("yz")
    assert effects_media.plane_axes("auto", side) == (2, 1)
    assert effects_media.plane_axes("auto", np.zeros((0, 3))) == (0, 1)
    one = render(lib, layer_effect(asset="rows.png"), np.array([[0.5, 0.5, 0.5]]))
    assert one.shape == (1, 3) and np.isfinite(one).all()
    assert render(lib, layer_effect(asset="rows.png"), np.zeros((0, 3))).shape == (0, 3)


@needs_pillow
def test_image_layers_work_with_transforms_blends_keyframes_and_opacity(lib):
    put(lib, "lr.png", [[RED, BLUE]] * 2)
    pts, u, v = plane_points("xy")
    eff = {"loop_duration": 10.0, "layers": [
        {"type": "solid", "params": {"color": "#00ff00"}},
        {"type": "image", "params": {"asset": "lr.png", "sampling": "nearest"}, "blend_mode": "add",
         "opacity": 0.5, "transform": {"flip_x": True},
         "keyframes": {"brightness": [{"t": 0, "value": 1.0}, {"t": 5, "value": 0.5}]}}]}
    fx.validate_effect(eff)
    out = render(lib, eff, pts, 0.0)
    assert np.allclose(out[u < 0.5], [0, 1, 0.5]) and np.allclose(out[u > 0.5], [0.5, 1, 0])  # flipped, half added
    later = render(lib, eff, pts, 5.0)
    assert later[u > 0.5][0, 0] < 0.5
    other = render(lib, layer_effect(asset="lr.png"), pts, 0.0)
    assert np.array_equal(other, render(lib, layer_effect(asset="lr.png"), pts, 0.0))  # no state leaked between layers


@needs_pillow
def test_two_libraries_do_not_share_decoded_assets(tmp_path):
    a, b = media.MediaLibrary(tmp_path / "a"), media.MediaLibrary(tmp_path / "b")
    put(a, "x.png", [[RED]])
    put(b, "x.png", [[BLUE]])
    pt = np.array([[0.5, 0.5, 0.5]])
    assert np.allclose(render(a, layer_effect(asset="x.png"), pt), [1, 0, 0])
    assert np.allclose(render(b, layer_effect(asset="x.png"), pt), [0, 0, 1])
    put(a, "x.png", [[GREEN]])  # replaced in place -> next frame shows the new file
    assert np.allclose(render(a, layer_effect(asset="x.png"), pt), [0, 1, 0])


@needs_pillow
def test_compositor_renders_image_layers_from_the_data_dir_media(tmp_path):
    from chromaflow.compositor import Compositor

    store = Store(tmp_path / "c.db")
    comp = Compositor(store)
    assert comp.media.directory == tmp_path / "media"
    put(comp.media, "red.png", [[RED]])
    store.put("devices", {"id": "d1", "name": "D", "protocol": "ddp", "host": "127.0.0.1", "port": 4048,
                          "pixel_count": 4})
    store.put("fixtures", {"id": "f1", "name": "S", "device_id": "d1", "profile": "pixel-rgb", "pixel_count": 4})
    store.put("spaces", {"id": "r", "name": "R", "width": 4, "height": 3, "depth": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "r", "position": [2, 2, 0.2],
                             "geometry": {"type": "strip", "length": 3}})
    store.put("groups", {"id": "g", "name": "All", "members": [{"fixture_id": "f1"}]})
    eff = {"id": "e", "name": "E", "loop_duration": 10.0, "coordinate_mode": "group",
           "layers": [{"type": "image", "params": {"asset": "red.png"}}]}
    store.put("effects", eff)
    result = comp.render_effect_isolated(store.view()["effects"]["e"], ["g"], 0.0)
    assert result  # preview rendered without error
    flat = str(result)
    assert flat
    store.close()


# --------------------------------------------------------------------------- simulation


def grid_from(rows):
    return np.array([[c == "#" for c in r] for r in rows])


def state_from(rows):
    alive = grid_from(rows)
    return simulation.State(alive, alive.astype(np.uint8), np.where(alive, 0, simulation.NEVER).astype(np.uint8))


def test_conway_rules_blinker_block_glider():
    b, s = simulation.rule_masks("3", "23")
    blinker = state_from([".....", "..#..", "..#..", "..#..", "....."])
    s1 = simulation.step(blinker, b, s, False)
    assert np.array_equal(s1.alive, grid_from([".....", ".....", ".###.", ".....", "....."]))
    assert np.array_equal(simulation.step(s1, b, s, False).alive, blinker.alive)  # period 2
    block = state_from(["....", ".##.", ".##.", "...."])
    assert np.array_equal(simulation.step(block, b, s, False).alive, block.alive)  # still life
    glider = state_from([".#....", "..#...", "###...", "......", "......", "......"])
    g = glider
    for _ in range(4):
        g = simulation.step(g, b, s, True)
    assert np.array_equal(g.alive, np.roll(np.roll(glider.alive, 1, axis=0), 1, axis=1))  # moved (+1, +1)
    # ages and death counters
    assert simulation.step(block, b, s, False).age[1, 1] == 2
    lone = state_from(["...", ".#.", "..."])
    dead = simulation.step(lone, b, s, False)
    assert not dead.alive.any() and dead.dead[1, 1] == 1 and dead.dead[0, 0] == simulation.NEVER or dead.dead[0, 0] > 0
    assert simulation.step(dead, b, s, False).dead[1, 1] == 2


def test_wrap_changes_edge_behaviour():
    b, s = simulation.rule_masks("3", "23")
    blinker_edge = state_from(["#....", "#....", "#....", ".....", "....."])
    flat = simulation.step(blinker_edge, b, s, False).alive
    torus = simulation.step(blinker_edge, b, s, True).alive
    assert not np.array_equal(flat, torus)
    assert torus[:, 4].any()  # the neighbours across the seam were counted


def test_highlife_and_seeds_differ_from_conway():
    cells = simulation.initial_state(make_key(seed=3, width=12, height=12, density_q=350))
    out = {}
    for name in simulation.RULES:
        _, bd, sv = simulation.RULES[name]
        b, s = simulation.rule_masks(bd, sv)
        state = cells
        for _ in range(3):
            state = simulation.step(state, b, s, True)
        out[name] = state.alive.tobytes()
    assert len(set(out.values())) == len(simulation.RULES)
    b, s = simulation.rule_masks("2", "")  # seeds: nothing ever survives
    two = simulation.step(state_from(["...", "##.", "..."]), b, s, False)
    assert not two.alive[1, 0] and not two.alive[1, 1]


def test_rule_parsing():
    assert simulation.parse_digits("23") == (2, 3) and simulation.parse_digits("2, 3/8") == (2, 3, 8)
    assert simulation.parse_digits("") == ()
    for bad in ("9", "a", "2-3", "B3"):
        with pytest.raises(ValueError):
            simulation.parse_digits(bad)
    assert simulation.rule_masks("3", "23") == (1 << 3, (1 << 2) | (1 << 3))
    with pytest.raises(fx.ValidationError):
        fx.validate_params("game_of_life", {"birth": "9"})
    with pytest.raises(fx.ValidationError):
        fx.validate_params("game_of_life", {"survive": "x"})
    assert fx.validate_params("game_of_life", {"survive": ""})["survive"] == ""


def make_key(**kw):
    base = dict(birth=1 << 3, survive=(1 << 2) | (1 << 3), seed=5, width=16, height=12, wrap=True, density_q=300)
    base.update(kw)
    return simulation.SimKey(**base)


def test_cache_matches_direct_evolution_in_any_order():
    key = make_key()
    direct = simulation.initial_state(key)
    states = [direct]
    for _ in range(40):
        states.append(simulation.step(states[-1], key.birth, key.survive, key.wrap))
    cache = simulation.LifeCache()
    for k in (40, 3, 17, 0, 40, 25, 26, 5):
        got = cache.state_at(key, k)
        assert np.array_equal(got.alive, states[k].alive) and np.array_equal(got.age, states[k].age)
        assert np.array_equal(got.dead, states[k].dead)
    assert not cache.state_at(key, 3).alive.flags.writeable  # shared states are read-only


def test_cache_is_incremental_and_deterministic_across_instances():
    key = make_key()
    c1, c2 = simulation.LifeCache(), simulation.LifeCache(max_entries=2, max_bytes=2048)
    c1.state_at(key, 50)
    base = c1.computed
    assert base == 50
    c1.state_at(key, 51)
    assert c1.computed == base + 1  # continues from the cached generation
    c1.state_at(key, 51)
    c1.state_at(key, 10)  # a checkpoint (or earlier) generation is reused or recomputed cheaply
    assert c1.computed <= base + 1 + 10
    assert np.array_equal(c1.state_at(key, 60).alive, c2.state_at(key, 60).alive)
    assert np.array_equal(simulation.initial_state(key).alive, simulation.initial_state(make_key()).alive)
    assert not np.array_equal(simulation.initial_state(key).alive, simulation.initial_state(make_key(seed=6)).alive)
    assert simulation.initial_state(make_key(density_q=0)).alive.sum() == 0
    assert simulation.initial_state(make_key(density_q=1000)).alive.all()


def test_cache_memory_is_bounded():
    cache = simulation.LifeCache(max_entries=20, max_bytes=64 * 1024)
    for seed in range(40):
        cache.state_at(make_key(seed=seed, width=64, height=64), 40)
    st = cache.stats()
    assert st["entries"] <= 20 and st["bytes"] <= 64 * 1024 + 64 * 64 * 3 * 2
    assert st["simulations"] <= 20
    # evicted simulations are simply recomputed, with the same answer
    again = cache.state_at(make_key(seed=0, width=64, height=64), 40)
    ref = simulation.LifeCache().state_at(make_key(seed=0, width=64, height=64), 40)
    assert np.array_equal(again.alive, ref.alive)
    cache.clear()
    assert cache.stats()["entries"] == 0 and cache.stats()["bytes"] == 0


def test_cache_is_thread_safe():
    cache = simulation.LifeCache(max_entries=64)
    key = make_key(seed=3, width=24, height=24)
    ref = simulation.LifeCache().state_at(key, 90).alive
    results, errors = [], []

    def work(offset):
        try:
            for k in (90, 10 + offset, 90, 45, 89 - offset):
                got = cache.state_at(key, k)
                if k == 90:
                    results.append(got.alive.copy())
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert not errors and len(results) == 16
    assert all(np.array_equal(r, ref) for r in results)


# --------------------------------------------------------------------------- game_of_life generator


def life_effect(**params):
    return {"loop_duration": 10.0, "layers": [{"type": "game_of_life", "params": params}]}


@pytest.fixture
def fresh_cache(monkeypatch):
    cache = simulation.LifeCache()
    monkeypatch.setattr(effects_media, "LIFE_CACHE", cache)
    return cache


def pin_board(monkeypatch, rows):
    """Replace the random starting board by ``rows`` (every simulation then starts from it)."""
    board = state_from(rows)
    monkeypatch.setattr(simulation, "initial_state", lambda key: board)


def test_life_is_deterministic_for_a_seed_and_t(fresh_cache):
    pts, *_ = plane_points("xy", n=12)
    eff = life_effect(seed=4, grid_w=16, grid_h=16)
    a = fx.render_effect(eff, pts, 12.3)
    fresh_cache.clear()
    b = fx.render_effect(eff, pts, 12.3)
    assert np.array_equal(a, b)
    # order independence: later time first, then earlier, equals fresh evaluation
    late = fx.render_effect(eff, pts, 40.0)
    early = fx.render_effect(eff, pts, 3.0)
    fresh_cache.clear()
    assert np.array_equal(early, fx.render_effect(eff, pts, 3.0))
    assert np.array_equal(late, fx.render_effect(eff, pts, 40.0))
    other = fx.render_effect(life_effect(seed=5, grid_w=16, grid_h=16), pts, 12.3)
    assert not np.array_equal(a, other)
    assert not np.array_equal(early, late)


def test_life_evolves_each_step_and_holds_between_steps(fresh_cache, monkeypatch):
    pin_board(monkeypatch, ["........", "........", "..###...", "........", "........", "........", "........", "........"])
    pts, u, v = plane_points("xy", n=16)
    eff = life_effect(grid_w=8, grid_h=8, step_seconds=1.0, trail=0.0, rule="conway", wrap=False)
    f0, f0b, f1, f2 = (fx.render_effect(eff, pts, t) for t in (0.1, 0.9, 1.5, 2.5))
    assert np.array_equal(f0, f0b)  # no trail, no change within a step
    assert not np.array_equal(f0, f1) and np.array_equal(f0, f2)  # blinker: period 2
    lit = f0[:, 1] > 0.5
    # the three cells are the third row from the top (v in [0.625, 0.75)) columns 2..4
    expect = (v >= 0.625) & (v < 0.75) & (u >= 0.25) & (u < 0.625)
    assert np.array_equal(lit, expect)


def test_life_still_life_is_stable_forever(fresh_cache, monkeypatch):
    pin_board(monkeypatch, ["....", ".##.", ".##.", "...."])
    pts, *_ = plane_points("xy", n=8)
    eff = life_effect(grid_w=4, grid_h=4, step_seconds=0.1, wrap=False, trail=0.9, restart_after=5000)
    frames = [fx.render_effect(eff, pts, t) for t in (1.0, 5.0, 100.0, 400.0)]
    assert all(np.array_equal(frames[0], f) for f in frames[1:])
    assert frames[0].max() > 0.5


def test_life_trails_fade_geometrically(fresh_cache, monkeypatch):
    pin_board(monkeypatch, ["...", ".#.", "..."])  # a lone cell dies at generation 1
    pt = np.array([[0.5, 0.5, 0.5]])
    base = dict(grid_w=3, grid_h=3, step_seconds=1.0, wrap=False, alive_color="#ffffff", dead_color="#000000",
                trail=0.5)
    alive = fx.render_effect(life_effect(**base), pt, 0.0)[0, 0]
    assert alive == pytest.approx(1.0)
    vals = [fx.render_effect(life_effect(**base), pt, t)[0, 0] for t in (1.0, 2.0, 3.0, 4.0, 1.5)]
    assert vals[0] == pytest.approx(0.5 ** 1.0) and vals[1] == pytest.approx(0.5 ** 2.0)
    assert vals[2] == pytest.approx(0.125) and vals[3] == pytest.approx(0.0625)
    assert vals[4] == pytest.approx(0.5 ** 1.5)  # smooth within a step
    none = fx.render_effect(life_effect(**{**base, "trail": 0.0}), pt, 2.0)[0, 0]
    assert none == 0.0


def test_life_outside_the_board_shows_the_background(fresh_cache, monkeypatch):
    pin_board(monkeypatch, ["##", "##"])
    pts = np.array([[0.5, 0.5, 0.5], [0.05, 0.5, 0.5], [0.5, 0.95, 0.5], [0.9, 0.9, 0.5]])
    eff = life_effect(grid_w=2, grid_h=2, scale=0.5, wrap=False, background="#0000ff", alive_color="#ffffff",
                      step_seconds=1.0, restart_after=100)
    out = fx.render_effect(eff, pts, 0.0)
    assert np.allclose(out[0], [1, 1, 1]) and np.allclose(out[1:], [0, 0, 1])
    moved = fx.render_effect({**eff, "layers": [{"type": "game_of_life", "params": {
        **eff["layers"][0]["params"], "center": [0.05, 0.5, 0.5]}}]}, pts, 0.0)
    assert np.allclose(moved[1], [1, 1, 1]) and np.allclose(moved[0], [0, 0, 1])
    assert np.allclose(moved[3], [0, 0, 1])


def test_life_planes_and_orientation(fresh_cache, monkeypatch):
    pin_board(monkeypatch, ["#...", "....", "....", "...."])  # only the top-left cell lives at t=0
    base = dict(grid_w=4, grid_h=4, step_seconds=30.0, wrap=False, alive_color="#ffffff", dead_color="#000000",
                trail=0.0, restart_after=100)
    for plane in ("xy", "xz", "yz"):
        pts, u, v = plane_points(plane, n=8)
        out = fx.render_effect(life_effect(plane=plane, **base), pts, 0.0)
        lit = out[:, 0] > 0.5
        assert np.array_equal(lit, (u < 0.25) & (v >= 0.75)), plane  # top-left = low across, high up
    pts, *_ = plane_points("xy", n=8)
    auto = fx.render_effect(life_effect(plane="auto", **base), pts, 0.0)
    assert np.array_equal(auto, fx.render_effect(life_effect(plane="xy", **base), pts, 0.0))


def test_life_gap_dims_borders_but_never_loses_grid_aligned_pixels(fresh_cache, monkeypatch):
    pin_board(monkeypatch, ["####", "####", "####", "####"])
    # pixels exactly on cell borders (0, 0.25, 0.5, ...) as a 5x5 grid of fixtures would have
    g = np.linspace(0.0, 1.0, 5)
    pts = np.array([[x, y, 0.5] for y in g for x in g])
    base = dict(grid_w=4, grid_h=4, step_seconds=30.0, wrap=False, alive_color="#ffffff", dead_color="#000000",
                trail=0.0, restart_after=100)
    plain = fx.render_effect(life_effect(gap=0.0, **base), pts, 0.0)
    gapped = fx.render_effect(life_effect(gap=0.5, **base), pts, 0.0)
    assert np.allclose(plain, 1.0)
    assert gapped.min() > 0.0 and gapped.max() <= 1.0 and gapped.min() < plain.min()
    centres = np.array([[0.125, 0.125, 0.5], [0.625, 0.375, 0.5]])
    assert np.allclose(fx.render_effect(life_effect(gap=0.8, **base), centres, 0.0), 1.0)


def test_life_epoch_restart_uses_a_fresh_board(fresh_cache):
    pts, *_ = plane_points("xy", n=12)
    eff = life_effect(seed=2, grid_w=12, grid_h=12, step_seconds=1.0, restart_after=20, trail=0.0)
    a = fx.render_effect(eff, pts, 0.0)
    again = fx.render_effect(eff, pts, 20.0)  # the start of epoch 1: a different seeded board
    same_epoch = fx.render_effect(eff, pts, 40.0)
    assert not np.array_equal(a, again) and not np.array_equal(again, same_epoch)
    assert np.array_equal(again, fx.render_effect(eff, pts, 20.5))  # still generation 0 of epoch 1
    assert fresh_cache.stats()["simulations"] >= 3


def test_life_adversarial_parameters_are_safe(fresh_cache):
    pts, *_ = plane_points("xy", n=6)
    cases = [
        life_effect(grid_w=2, grid_h=2, density=0.9),
        life_effect(grid_w=128, grid_h=128, step_seconds=0.05, restart_after=5000),
        life_effect(step_seconds=30.0, restart_after=20),
        life_effect(rule="seeds", density=0.9, wrap=False),
        life_effect(rule="custom", birth="", survive=""),
        life_effect(rule="custom", birth="012345678", survive="012345678"),
        life_effect(scale=4.0, gap=0.8, trail=0.98, brightness=0.0),
        life_effect(scale=0.1, square_cells=True, aspect=10.0),
        life_effect(color_mode="age"), life_effect(color_mode="position"),
    ]
    for eff in cases:
        for t in (0.0, 0.03, 1.0, 999.9, 1e6, 1e12, -5.0, float("nan")):
            out = fx.render_effect(eff, pts, t)
            assert out.shape == (36, 3) and np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1, (eff, t)
    started = time.perf_counter()
    fx.render_effect(cases[1], pts, 1e12)  # a huge t does not simulate a trillion steps
    assert time.perf_counter() - started < 5.0
    for t in (0.0, 1.0):
        assert fx.render_effect(life_effect(), np.zeros((0, 3)), t).shape == (0, 3)
        one = fx.render_effect(life_effect(), np.array([[0.4, 0.4, 0.4]]), t)
        assert one.shape == (1, 3) and np.isfinite(one).all()
    for bad in ({"grid_w": 1}, {"grid_w": 129}, {"grid_h": 0}, {"density": 0.0}, {"density": 1.0},
                {"step_seconds": 0.0}, {"restart_after": 5}, {"rule": "b3s23"}, {"trail": 1.0}, {"scale": 0.0},
                {"seed": -1}, {"alive_color": "green"}, {"birth": "x" * 13}):
        with pytest.raises(fx.ValidationError):
            fx.validate_params("game_of_life", bad)


def test_life_rule_presets_change_the_evolution(fresh_cache):
    pts, *_ = plane_points("xy", n=16)
    frames = {}
    for rule in ("conway", "highlife", "seeds", "day_night", "replicator", "maze"):
        frames[rule] = fx.render_effect(life_effect(rule=rule, grid_w=24, grid_h=24, seed=3, step_seconds=1.0,
                                                    trail=0.0), pts, 12.0)
    assert len({f.tobytes() for f in frames.values()}) == len(frames)
    custom = fx.render_effect(life_effect(rule="custom", birth="3", survive="23", grid_w=24, grid_h=24, seed=3,
                                          step_seconds=1.0, trail=0.0), pts, 12.0)
    assert np.array_equal(custom, frames["conway"])  # custom digits reproduce the preset


def test_life_cache_stays_bounded_in_use(monkeypatch):
    cache = simulation.LifeCache(max_entries=50, max_bytes=256 * 1024)
    monkeypatch.setattr(effects_media, "LIFE_CACHE", cache)
    pts, *_ = plane_points("xy", n=4)
    for seed in range(60):
        for t in (0.0, 5.0, 30.0):
            fx.render_effect(life_effect(seed=seed, grid_w=40, grid_h=40, step_seconds=0.5), pts, t)
    st = cache.stats()
    assert st["entries"] <= 50 and st["bytes"] <= 256 * 1024 + 40 * 40 * 3


def test_life_keyframed_step_seconds_does_not_lurch(fresh_cache):
    pts, *_ = plane_points("xy", n=8)
    plain = life_effect(seed=2, step_seconds=0.5)
    key = {"loop_duration": 10.0, "layers": [{"type": "game_of_life", "params": {"seed": 2, "step_seconds": 0.5},
           "keyframes": {"step_seconds": [{"t": 0, "value": 0.5}, {"t": 5, "value": 0.5}]}}]}
    fx.validate_effect(key)
    for t in (0.2, 3.3, 8.8):
        assert np.allclose(fx.render_effect(key, pts, t), fx.render_effect(plain, pts, t), atol=1e-9)


# --------------------------------------------------------------------------- catalog and presets

MEDIA_PRESETS = ("preset-neon-sign", "preset-gif-wall", "preset-pixel-marquee", "preset-retro-life",
                 "preset-life-bloom")


def test_catalog_lists_both_generators_with_schema():
    catalog = {g["type"]: g for g in fx.generator_catalog()}
    for gid in ("image", "game_of_life"):
        g = catalog[gid]
        assert len(g["description"]) > 80 and g["params"] and g["audio"] is False
        assert g["keyframe_params"]
        names = {p["name"] for p in g["params"]}
        assert set(g["keyframe_params"]) <= names
        for kp in g["keyframe_params"]:
            assert next(p for p in g["params"] if p["name"] == kp)["type"] in ("number", "int")
        for p in g["params"]:
            assert p["name"] and p["label"] and p["type"] in ("number", "int", "select", "bool", "color", "vec3",
                                                              "palette", "text")
            if "min" in p:
                assert p["min"] <= p["default"] <= p["max"]
    image = {p["name"]: p for p in catalog["image"]["params"]}
    for name in ("asset", "plane", "fit", "flip_h", "flip_v", "rotation", "brightness", "saturation", "contrast",
                 "tint", "tint_strength", "palette_mode", "palette", "scroll_x", "scroll_y", "speed", "loop",
                 "background", "opacity"):
        assert name in image, name
    assert image["palette"]["type"] == "palette" and image["asset"]["type"] == "text"
    assert {o["value"] for o in image["fit"]["options"]} == {"stretch", "fit", "fill", "tile"}
    assert {o["value"] for o in image["plane"]["options"]} == {"auto", "xy", "xz", "yz"}
    assert {o["value"] for o in image["rotation"]["options"]} == {"0", "90", "180", "270"}
    assert {o["value"] for o in image["palette_mode"]["options"]} == {"none", "palette", "hue"}
    life = {p["name"]: p for p in catalog["game_of_life"]["params"]}
    for name in ("grid_w", "grid_h", "seed", "rule", "birth", "survive", "step_seconds", "density", "wrap", "plane",
                 "center", "scale", "palette", "alive_color", "dead_color", "trail", "background"):
        assert name in life, name
    assert {"conway", "highlife", "seeds"} <= {o["value"] for o in life["rule"]["options"]}
    assert life["grid_w"]["max"] <= simulation.MAX_GRID and life["grid_w"]["min"] >= simulation.MIN_GRID


def test_existing_generator_ids_are_unchanged():
    for gid in ("solid", "gradient", "plasma", "number", "filter", "audio_energy", "melt", "concentric"):
        assert gid in fx.GENERATORS


def test_media_presets_validate_render_and_are_seeded():
    from chromaflow.models import Effect

    presets = {p["id"]: p for p in fx.preset_effects()}
    assert len(presets) == len(fx.preset_effects())
    pts, *_ = plane_points("xy", n=14)
    for pid in MEDIA_PRESETS:
        p = presets[pid]
        fx.validate_effect(p)
        Effect.model_validate(p)
        assert len(p["description"]) > 60 and 1 <= len(p["layers"]) <= 5
        assert {layer["type"] for layer in p["layers"]} & {"image", "game_of_life"}
        frames = [fx.render_effect(p, pts, t) for t in (0.4, 3.3, 9.9, 17.0, 29.0)]
        assert all(np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1 for f in frames)
        assert max(f.max() for f in frames) > 0.2 and max(f.std() for f in frames) > 0.02, pid
        assert np.array_equal(frames[1], fx.render_effect(p, pts, 3.3)), pid
        assert not np.array_equal(frames[0], frames[3]), pid  # they move
        # works on a strip, a single light and nothing, whatever the media library
        for coords in (np.stack([np.linspace(0, 1, 30), np.full(30, 0.5), np.full(30, 0.5)], 1),
                       np.array([[0.5, 0.5, 0.5]]), np.zeros((0, 3))):
            out = fx.render_effect(p, coords, 5.0)
            assert out.shape == (len(coords), 3) and np.isfinite(out).all()
    assert any(layer["type"] == "image" for pid in MEDIA_PRESETS for layer in presets[pid]["layers"])
    assert any(layer["type"] == "game_of_life" for pid in MEDIA_PRESETS for layer in presets[pid]["layers"])
    # every asset they use is built in, so a fresh install without Pillow or uploads shows them properly
    for pid in MEDIA_PRESETS:
        for layer in presets[pid]["layers"]:
            if layer["type"] == "image":
                assert media.is_builtin(layer["params"]["asset"])


def test_media_presets_are_stored_in_a_new_database(tmp_path):
    store = Store(tmp_path / "n.db")
    assert set(MEDIA_PRESETS) <= set(store.view()["effects"])
    store.close()


def test_audio_off_is_irrelevant_and_silent_audio_changes_nothing():
    from chromaflow.audio import SILENT

    pts, *_ = plane_points("xy", n=6)
    for eff in (layer_effect(asset="builtin:neon-sign"), life_effect()):
        assert not any(fx.GENERATORS[layer["type"]].audio for layer in eff["layers"])
        assert np.array_equal(fx.render_effect(eff, pts, 2.0), fx.render_effect(eff, pts, 2.0, audio=SILENT))
